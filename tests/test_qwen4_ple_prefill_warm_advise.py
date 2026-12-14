"""MTPLX_NGRAM_PREFILL_WARM: how the lookahead worker brings in a chunk's cold n-gram rows.

Pure Python + NumPy against one real on-disk file that holds the three planar
maps at the production row geometry, as the table does.  The methods under test
are compiled out of the shipped ``mtplx/models/qwen4_exp.py``, so these tests
cannot pass against a copy of them.
"""

from __future__ import annotations

import ast
import os
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from mtplx import ple_row_gather as row_gather

ROOT = Path(__file__).resolve().parents[1]
MODEL_TEXT = (ROOT / "mtplx" / "models" / "qwen4_exp.py").read_text("utf-8")

# Production geometry: 16 ngram heads a token, head_dim 160, q4/g32.
GEOMETRY = (("weight", 20, np.uint32, "U32"), ("scales", 5, np.uint16, "BF16"), ("biases", 5, np.uint16, "BF16"))
TABLE_ROWS = 60_000
NAMES = ("weight", "scales", "biases")


def _method(class_name: str, method_name: str):
    cls = next(
        n for n in ast.walk(ast.parse(MODEL_TEXT)) if isinstance(n, ast.ClassDef) and n.name == class_name
    )
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict = {"np": np, "os": os}
    exec(compile(module, "<qwen4_exp>", "exec"), namespace)
    return namespace[method_name]


def _body(name: str) -> str:
    return MODEL_TEXT.split(f"def {name}(", 1)[1].split("\n    def ", 1)[0]


class _Sidecar:
    """The state `prepare_rows_np`, `_warm` and `_submit_warm` read, over one real file."""

    _HOT_PATH_MAX_ROWS = 4096
    _use_segmented_gather = False
    _native_ssd = None  # This fixture owns ordinary NumPy memmaps.

    def __init__(self, tmp_path: Path, *, prefill_warm: str = "advise", pool: bool = True):
        rng = np.random.default_rng(20261112)
        path = tmp_path / "ngram-table.bin"
        arrays, offset, layout = [], 0, []
        for name, width, dtype, tag in GEOMETRY:
            data = rng.integers(0, np.iinfo(dtype).max, size=(TABLE_ROWS, width), dtype=dtype)
            arrays.append(data)
            layout.append((name, offset, width, dtype, tag))
            offset += data.nbytes
        with open(path, "wb") as handle:
            for data in arrays:
                handle.write(data.tobytes())
        self._maps, self._row_meta = {}, []
        for name, start, width, dtype, tag in layout:
            mm = np.memmap(path, mode="r", dtype=dtype, offset=start, shape=(TABLE_ROWS, width))
            self._maps[name] = (mm, tag)
            self._row_meta.append((start, width * np.dtype(dtype).itemsize))
        self._fd = os.open(str(path), os.O_RDONLY)
        self._pool = ThreadPoolExecutor(max_workers=4) if pool else None
        self._hot_cap_rows = 1000
        self.prefetch_batches = 0
        self.lookahead_batches = 0
        self.vectorized_gathers = 0
        self.pread_gathers = 0
        self.advised_gathers = 0
        self.prefill_warm = prefill_warm
        self.warm_calls = []
        warm = _method("_SidecarGather", "_warm")
        self._submit_warm = types.MethodType(_method("_SidecarGather", "_submit_warm"), self)

        def recorded_warm(this, rows, *, counted=True, only=None):
            this.warm_calls.append((len(rows), None if only is None else tuple(only)))
            return warm(this, rows, counted=counted, only=only)

        self._warm = types.MethodType(recorded_warm, self)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        os.close(self._fd)


@pytest.fixture
def make_sidecar(tmp_path):
    made = []

    def make(**kwargs):
        folder = tmp_path / f"table-{len(made)}"
        folder.mkdir()
        sidecar = _Sidecar(folder, **kwargs)
        made.append(sidecar)
        return sidecar

    yield make
    for sidecar in made:
        sidecar.close()


@pytest.fixture
def advice(monkeypatch):
    """Every ``advise_rows`` call (the real one runs), by map count and row count."""

    calls = []
    real = row_gather.advise_rows

    def recording(memmaps, rows):
        calls.append(([id(m) for m in memmaps], np.asarray(rows).copy()))
        return real(memmaps, rows)

    monkeypatch.setattr(row_gather, "advise_rows", recording)
    return calls


def _cold(monkeypatch, maps=("weight",)):
    monkeypatch.setattr(row_gather, "warm_decision", lambda memmaps, rows: ("pread", 0.5))
    monkeypatch.setattr(row_gather, "cold_map_names", lambda memmaps, rows: None if maps is None else list(maps))


def _chunk(seed: int = 7, tokens: int = 1024):
    rng = np.random.default_rng(seed)
    return rng.integers(0, TABLE_ROWS, size=tokens * 16, dtype=np.int64)


def _owner(sidecar, flat):
    uniq, inverse = np.unique(flat, return_inverse=True)
    return {name: np.ascontiguousarray(sidecar._maps[name][0][uniq])[inverse] for name in NAMES}


def _same_bytes(sidecar, flat, matrices):
    for name, expected in _owner(sidecar, flat).items():
        assert matrices[name].dtype == expected.dtype
        np.testing.assert_array_equal(matrices[name], expected)


prepare = _method("_SidecarGather", "prepare_rows_np")


def test_the_choice_defaults_to_the_kernel_and_reads_both_spellings(monkeypatch):
    monkeypatch.delenv(row_gather.PREFILL_WARM_ENV, raising=False)
    assert row_gather.prefill_warm_choice() == "advise"
    for raw, expected in (("", "advise"), (" Advise ", "advise"), ("pool", "pool"), ("POOL", "pool")):
        monkeypatch.setenv(row_gather.PREFILL_WARM_ENV, raw)
        assert row_gather.prefill_warm_choice() == expected


@pytest.mark.parametrize("raw", ["1", "on", "pread", "kernel"])
def test_an_unknown_choice_stops_the_load(monkeypatch, raw):
    monkeypatch.setenv(row_gather.PREFILL_WARM_ENV, raw)
    with pytest.raises(ValueError, match=row_gather.PREFILL_WARM_ENV):
        row_gather.prefill_warm_choice()


def test_the_sidecar_reads_the_choice_once_when_it_is_built():
    init = MODEL_TEXT.split("    def __init__(self, path: Path, entries", 1)[1].split("\n    def ", 1)[0]
    assert "self.prefill_warm = prefill_warm_choice()" in init
    assert "self.advised_gathers = 0" in init


def test_a_cold_chunk_is_asked_of_the_kernel_and_never_read_on_the_pool(make_sidecar, monkeypatch, advice):
    sidecar = make_sidecar()
    _cold(monkeypatch)
    flat = _chunk()
    record = {}
    unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True, record=record)
    assert unique == len(np.unique(flat))
    assert len(advice) == 1
    asked_maps, asked_rows = advice[0]
    assert asked_maps == [id(sidecar._maps["weight"][0])]  # only the cold map
    np.testing.assert_array_equal(asked_rows, np.unique(flat))
    assert sidecar.warm_calls == []
    assert (sidecar.advised_gathers, sidecar.pread_gathers, sidecar.lookahead_batches) == (1, 0, 0)
    assert record["path"] == "advise"
    _same_bytes(sidecar, flat, matrices)


def test_every_map_is_asked_when_residency_names_none(make_sidecar, monkeypatch, advice):
    sidecar = make_sidecar()
    _cold(monkeypatch, maps=None)
    flat = _chunk(seed=8)
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True)
    assert advice[0][0] == [id(sidecar._maps[name][0]) for name in NAMES]
    assert sidecar.warm_calls == []
    _same_bytes(sidecar, flat, matrices)


def test_the_first_chunk_keeps_the_pool(make_sidecar, monkeypatch, advice):
    sidecar = make_sidecar()
    _cold(monkeypatch)
    flat = _chunk(seed=9)
    record = {}
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True, record=record, warm="pool")
    assert advice == []
    assert sidecar.warm_calls == [(len(np.unique(flat)), ("weight",))]
    assert (sidecar.advised_gathers, sidecar.pread_gathers, sidecar.lookahead_batches) == (0, 1, 1)
    assert record["path"] == "pread"
    _same_bytes(sidecar, flat, matrices)


def test_the_pool_choice_restores_the_read_of_before(make_sidecar, monkeypatch, advice):
    sidecar = make_sidecar(prefill_warm="pool")
    _cold(monkeypatch)
    flat = _chunk(seed=10)
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True)
    assert advice == []
    assert sidecar.warm_calls == [(len(np.unique(flat)), ("weight",))]
    _same_bytes(sidecar, flat, matrices)


def test_a_refused_advice_is_read_on_the_pool_and_counted(make_sidecar, monkeypatch):
    sidecar = make_sidecar()
    _cold(monkeypatch)
    monkeypatch.setattr(row_gather, "advise_rows", lambda memmaps, rows: None)
    flat = _chunk(seed=11)
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True)
    assert sidecar.warm_calls == [(len(np.unique(flat)), ("weight",))]
    assert (sidecar.advised_gathers, sidecar.pread_gathers) == (0, 1)
    _same_bytes(sidecar, flat, matrices)


def test_a_resident_chunk_is_neither_asked_nor_read_first(make_sidecar, monkeypatch, advice):
    sidecar = make_sidecar()
    monkeypatch.setattr(row_gather, "warm_decision", lambda memmaps, rows: ("vectorized", 1.0))
    flat = _chunk(seed=12)
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True)
    assert advice == [] and sidecar.warm_calls == []
    assert (sidecar.vectorized_gathers, sidecar.advised_gathers, sidecar.pread_gathers) == (1, 0, 0)
    _same_bytes(sidecar, flat, matrices)


def test_prefetch_off_still_reads_nothing_first(make_sidecar, monkeypatch, advice):
    """MTPLX_NGRAM_PREFETCH=0 keeps its meaning: no warm of any kind."""

    sidecar = make_sidecar(pool=False)
    _cold(monkeypatch)
    flat = _chunk(seed=13)
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True)
    assert advice == [] and sidecar.warm_calls == []
    assert sidecar.pread_gathers == 1
    _same_bytes(sidecar, flat, matrices)


def test_the_lane_without_the_residency_probe_is_unchanged(make_sidecar, advice):
    sidecar = make_sidecar()
    flat = _chunk(seed=14)
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=False)
    assert advice == []
    assert sidecar.warm_calls == [(len(np.unique(flat)), None)]
    _same_bytes(sidecar, flat, matrices)


def test_the_real_advice_on_a_real_mapping_gives_the_same_bytes(make_sidecar, monkeypatch):
    sidecar = make_sidecar()
    _cold(monkeypatch, maps=None)
    flat = _chunk(seed=15)
    record = {}
    _unique, matrices = prepare(sidecar, flat, NAMES, vectorized=True, record=record)
    expected_path = "advise" if row_gather._Libc.get() is not None else "pread"
    assert record["path"] == expected_path
    _same_bytes(sidecar, flat, matrices)


def test_only_the_chunks_after_the_first_take_the_choice():
    early = _body("first_gather_early_prepare")
    assert 'warm="pool"' in early
    lookahead = _body("prefill_lookahead_prepare")
    assert "warm=warm," in lookahead
    wiring = MODEL_TEXT.split("prepare=lambda start, end: embedding.prefill_lookahead_prepare(", 1)[1]
    wiring = wiring.split("),", 1)[0]
    assert "warm" not in wiring  # the lookahead worker takes the sidecar's choice
