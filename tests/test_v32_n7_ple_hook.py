"""CPU-only tests for the v3.2 N7 Qwen4 PLE PlePinDecision hook.

Verifies that ``qwen4_exp`` (``Model.post_weight_load``, ``NGramTable.attach_sidecar``,
and ``_SidecarGather``) cleanly consumes a pre-load ``PlePinDecision`` (pin_metadata,
planar/interleaved layout, prewarm_cap_bytes) with full backwards compatibility when
``ple_pin_decision=None``, without touching GPU or loading weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pytest
from safetensors.numpy import save_file

import mlx.core as mx
import mtplx.ngram_row_layout as ngram_row_layout
import mtplx.ple_row_gather as ple_row_gather
from mtplx.models.qwen4_exp import Model, NGramTable


@dataclass(frozen=True)
class _FakePlePinDecision:
    """Matches the frozen ``ple_row_gather.PlePinDecision`` contract."""

    pin_metadata: bool
    reason: str
    source_identity: dict
    meta_bytes: int
    layout: Literal["planar", "interleaved"]
    interleaved_path: Path | None
    prewarm_cap_bytes: int


class _FakeNativeTable:
    """Pure-CPU stub standing in for ``PleSsdTable``."""

    def __init__(self, *, pin_metadata: bool, meta_bytes: int = 0) -> None:
        self.pin_metadata = bool(pin_metadata)
        self.closed = False
        self.hot_cache_slots = 0
        self._pinned_meta_bytes = int(meta_bytes) if pin_metadata else 0

    def stats(self) -> dict:
        return {
            "native_calls": 0,
            "cold_pread_rows": 0,
            "pinned_meta_bytes": self._pinned_meta_bytes,
            "hot_cache_hits": 0,
            "hot_cache_misses": 0,
        }

    def close(self) -> None:
        self.closed = True


class _LayerDict(dict):
    __getattr__ = dict.__getitem__


def _write_quantized_table(path: Path, *, rows: int = 128, w_cols: int = 20, m_cols: int = 5) -> dict:
    """Write a synthetic quantized n-gram safetensors file on CPU (no MLX/GPU)."""

    rng = np.random.default_rng(707)
    tensors = {
        "ngram.weight": rng.integers(0, 2**32, (rows, w_cols), dtype=np.uint32),
        "ngram.scales": rng.integers(0, 65536, (rows, m_cols), dtype=np.uint16).view(np.float16),
        "ngram.biases": rng.integers(0, 65536, (rows, m_cols), dtype=np.uint16).view(np.float16),
    }
    save_file(
        tensors,
        str(path),
        metadata={"ngram_bits": "4", "ngram_group_size": "32"},
    )
    return tensors


@pytest.fixture
def spy_native_open(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Intercept native PLE table opens so tests stay pure CPU and inspect kwargs."""

    calls: list[dict] = []
    monkeypatch.setenv("MTPLX_PLE_NATIVE_SSD", "1")
    monkeypatch.setenv("MTPLX_NGRAM_HOT_MB", "0")

    def _open_planar(path, entries, *, bits, group_size=32, pin_metadata=None, madvise_value=None, **kw):
        calls.append(
            {
                "kind": "planar",
                "path": Path(path),
                "bits": bits,
                "group_size": group_size,
                "pin_metadata": pin_metadata,
                "madvise_value": madvise_value,
            }
        )
        return _FakeNativeTable(pin_metadata=bool(pin_metadata))

    def _open_interleaved(
        cache, source, entries, *, bits, group_size=32, pin_metadata=None, madvise_value=None, **kw
    ):
        calls.append(
            {
                "kind": "interleaved",
                "path": Path(cache),
                "source": Path(source),
                "bits": bits,
                "group_size": group_size,
                "pin_metadata": pin_metadata,
                "madvise_value": madvise_value,
            }
        )
        return _FakeNativeTable(pin_metadata=bool(pin_metadata))

    monkeypatch.setattr(ple_row_gather, "open_native_ple_table", _open_planar)
    monkeypatch.setattr(ngram_row_layout, "open_native_rows", _open_interleaved)
    return calls


@pytest.mark.parametrize(
    ("decision_pin", "env_pin"),
    [
        (False, "1"),
        (True, "0"),
    ],
)
def test_attach_sidecar_honors_injected_pin_metadata_over_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
    decision_pin: bool,
    env_pin: str,
) -> None:
    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source)
    monkeypatch.setenv("MTPLX_PLE_PIN_META", env_pin)
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)

    decision = _FakePlePinDecision(
        pin_metadata=decision_pin,
        reason="test_scoped_policy",
        source_identity={"size": source.stat().st_size},
        meta_bytes=6 * 1024**3,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=0,
    )
    table = NGramTable(128, 160, sidecar=True)
    table.attach_sidecar(source, ple_pin_decision=decision)
    try:
        assert len(spy_native_open) == 1
        assert spy_native_open[0]["kind"] == "planar"
        assert spy_native_open[0]["pin_metadata"] is decision_pin
        assert table._sidecar.pin_metadata is decision_pin
        assert table._sidecar.row_layout == "planar"
        receipt = table.sidecar_receipt()
        assert receipt["pin_metadata"] is decision_pin
        assert receipt["ple_pin_decision"]["pin_metadata"] is decision_pin
        assert receipt["ple_pin_decision"]["reason"] == "test_scoped_policy"
        assert receipt["ple_pin_decision"]["meta_bytes"] == 6 * 1024**3
    finally:
        table.close()


def test_post_weight_load_propagates_ple_pin_decision_and_logs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spy_native_open: list[dict],
) -> None:
    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source)
    monkeypatch.setenv("MTPLX_PLE_PIN_META", "1")
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
    monkeypatch.setattr(
        mx,
        "load",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not load weights")),
    )

    decision = _FakePlePinDecision(
        pin_metadata=False,
        reason="scoped_128g_unpin",
        source_identity={},
        meta_bytes=int(5.96 * 1024**3),
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=0,
    )
    table = NGramTable(128, 160, sidecar=True)
    layer = _LayerDict(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=table)))
    Model.post_weight_load(SimpleNamespace(layers=[layer]), tmp_path, ple_pin_decision=decision)
    try:
        assert len(spy_native_open) == 1
        assert spy_native_open[0]["pin_metadata"] is False
        assert table._sidecar.ple_pin_decision is decision
        assert table._sidecar.pin_metadata is False
        out = capsys.readouterr().out
        assert "layout=planar" in out
        assert "pin_meta=off (5.96 GiB)" in out
    finally:
        table.close()


def test_layout_interleaved_and_planar_decisions_honored_bit_exact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
) -> None:
    source = tmp_path / "ngram-table.safetensors"
    tensors = _write_quantized_table(source, rows=64, w_cols=20, m_cols=5)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")

    # 1. Decision selects interleaved even with MTPLX_NGRAM_ROW_FILE unset.
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
    dec_interleaved = _FakePlePinDecision(
        pin_metadata=False,
        reason="interleaved_single_io",
        source_identity=ngram_row_layout.identity(source),
        meta_bytes=64 * 5 * 4,
        layout="interleaved",
        interleaved_path=interleaved,
        prewarm_cap_bytes=0,
    )
    t_inter = NGramTable(64, 160, sidecar=True)
    t_inter.attach_sidecar(source, ple_pin_decision=dec_interleaved)

    # 2. Decision forces planar even when MTPLX_NGRAM_ROW_FILE points to interleaved cache.
    monkeypatch.setenv("MTPLX_NGRAM_ROW_FILE", str(interleaved))
    dec_planar = _FakePlePinDecision(
        pin_metadata=True,
        reason="forced_planar",
        source_identity={},
        meta_bytes=64 * 5 * 4,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=0,
    )
    t_planar = NGramTable(64, 160, sidecar=True)
    t_planar.attach_sidecar(source, ple_pin_decision=dec_planar)
    try:
        assert t_inter._sidecar.row_layout == "interleaved"
        assert len(t_inter._sidecar._row_meta) == 1
        assert t_planar._sidecar.row_layout == "planar"
        assert len(t_planar._sidecar._row_meta) == 3

        assert len(spy_native_open) == 2
        assert spy_native_open[0]["kind"] == "interleaved"
        assert spy_native_open[0]["path"] == interleaved
        assert spy_native_open[0]["source"] == source
        assert spy_native_open[0]["pin_metadata"] is False
        assert spy_native_open[1]["kind"] == "planar"
        assert spy_native_open[1]["path"] == source
        assert spy_native_open[1]["pin_metadata"] is True

        # Bit-exact gather parity via CPU memmaps (disable native stub for _rows_matrices).
        t_inter._sidecar._native_ssd = None
        t_planar._sidecar._native_ssd = None
        ids = np.array([63, 0, 7, 7, 31], dtype=np.int64)
        names = ("weight", "scales", "biases")
        got_inter = t_inter._sidecar._rows_matrices(ids, names)
        got_planar = t_planar._sidecar._rows_matrices(ids, names)
        for name in names:
            assert got_inter[name].tobytes() == got_planar[name].tobytes()
            assert got_inter[name].tobytes() == tensors["ngram." + name][ids].tobytes()
    finally:
        t_inter.close()
        t_planar.close()


def test_invalid_layout_or_missing_interleaved_path_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
) -> None:
    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source, rows=32)
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")

    bad_missing = _FakePlePinDecision(
        pin_metadata=False,
        reason="bad",
        source_identity={},
        meta_bytes=0,
        layout="interleaved",
        interleaved_path=None,
        prewarm_cap_bytes=0,
    )
    with pytest.raises(ValueError, match="interleaved_path"):
        NGramTable(32, 160, sidecar=True).attach_sidecar(source, ple_pin_decision=bad_missing)

    bad_layout = _FakePlePinDecision(
        pin_metadata=False,
        reason="bad",
        source_identity={},
        meta_bytes=0,
        layout="striped",  # type: ignore[arg-type]
        interleaved_path=None,
        prewarm_cap_bytes=0,
    )
    with pytest.raises(ValueError, match="Unsupported PlePinDecision.layout"):
        NGramTable(32, 160, sidecar=True).attach_sidecar(source, ple_pin_decision=bad_layout)
    assert spy_native_open == []


def test_prewarm_cap_bytes_zero_partial_and_off_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
) -> None:
    # Build a >= 256 KiB table so 32 KiB (two 16 KiB pages) is strictly partial.
    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source, rows=2048, w_cols=32, m_cols=8)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    assert source.stat().st_size > 200 * 1024

    monkeypatch.setattr(ple_row_gather, "free_memory_bytes", lambda: (64 * 1024**3, "test"))
    monkeypatch.setattr(ple_row_gather, "prewarm_reservation", lambda: (0, "test"))
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "all")

    # 1. cap=0 skips prewarm completely even when MTPLX_NGRAM_PREWARM=all.
    t_zero = NGramTable(2048, 256, sidecar=True)
    t_zero.attach_sidecar(
        source,
        ple_pin_decision=_FakePlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * 1024**3,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=0,
        ),
    )

    # 2. cap=32 KiB caps planar small_maps_first prewarm strictly <= 32 KiB.
    cap = 2 * ple_row_gather.PAGE_SIZE
    t_planar = NGramTable(2048, 256, sidecar=True)
    t_planar.attach_sidecar(
        source,
        ple_pin_decision=_FakePlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * 1024**3,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=cap,
        ),
    )

    # 3. cap=32 KiB caps interleaved prefix prewarm to exact 32 KiB.
    t_inter = NGramTable(2048, 256, sidecar=True)
    t_inter.attach_sidecar(
        source,
        ple_pin_decision=_FakePlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * 1024**3,
            layout="interleaved",
            interleaved_path=interleaved,
            prewarm_cap_bytes=cap,
        ),
    )

    # 4. Explicit MTPLX_NGRAM_PREWARM=off still stays off when cap > 0.
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    t_off = NGramTable(2048, 256, sidecar=True)
    t_off.attach_sidecar(
        source,
        ple_pin_decision=_FakePlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * 1024**3,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=cap,
        ),
    )
    try:
        r_zero = t_zero._sidecar.prewarm_at_load
        assert r_zero["budget_bytes"] == 0
        assert r_zero["warmed_bytes"] == 0
        assert r_zero["skipped_reason"] == "ple_pin_decision_cap"
        assert r_zero["prewarm_cap_bytes"] == 0
        assert r_zero["enabled"] is False

        r_planar = t_planar._sidecar.prewarm_at_load
        assert r_planar["budget_bytes"] == cap
        assert 0 < r_planar["warmed_bytes"] <= cap
        assert r_planar["order"] == "small_maps_first"
        assert r_planar["prewarm_cap_bytes"] == cap
        assert r_planar["skipped_reason"] is None

        r_inter = t_inter._sidecar.prewarm_at_load
        assert r_inter["budget_bytes"] == cap
        assert r_inter["warmed_bytes"] == cap
        assert r_inter["order"] == "prefix"
        assert r_inter["prewarm_cap_bytes"] == cap
        assert r_inter["skipped_reason"] is None

        r_off = t_off._sidecar.prewarm_at_load
        assert r_off["budget_bytes"] == 0
        assert r_off["warmed_bytes"] == 0
        assert r_off["skipped_reason"] == "disabled"
    finally:
        for tbl in (t_zero, t_planar, t_inter, t_off):
            tbl.close()


def test_prewarm_cap_delegates_when_run_prewarm_supports_param(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
) -> None:
    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source, rows=64)
    seen: list[dict] = []

    def _future_run_prewarm(
        *,
        table_path,
        row_meta=(),
        fd=None,
        submit=None,
        order_override=None,
        map_extents=(),
        prewarm_cap_bytes=None,
    ) -> dict:
        seen.append({"table_path": Path(table_path), "prewarm_cap_bytes": prewarm_cap_bytes})
        return {
            "mode": "auto",
            "source": "default",
            "budget_bytes": int(prewarm_cap_bytes or 0),
            "warmed_bytes": int(prewarm_cap_bytes or 0),
            "bytes": int(prewarm_cap_bytes or 0),
            "table_bytes": source.stat().st_size,
            "free_bytes": 64 * 1024**3,
            "reserved_bytes": 0,
            "margin_bytes": ple_row_gather.AUTO_MARGIN_BYTES,
            "order": "small_maps_first",
            "seconds": 0.001,
            "gib_per_s": 1.0,
            "skipped_reason": None,
            "prewarm_cap_bytes": prewarm_cap_bytes,
        }

    monkeypatch.setattr(ple_row_gather, "run_prewarm", _future_run_prewarm)
    table = NGramTable(64, 160, sidecar=True)
    table.attach_sidecar(
        source,
        ple_pin_decision=_FakePlePinDecision(
            pin_metadata=False,
            reason="n2_run_prewarm_param",
            source_identity={},
            meta_bytes=0,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=4096,
        ),
    )
    try:
        assert len(seen) == 1
        assert seen[0]["table_path"] == source
        assert seen[0]["prewarm_cap_bytes"] == 4096
        assert table._sidecar.prewarm_at_load["prewarm_cap_bytes"] == 4096
    finally:
        table.close()


def test_backwards_compatible_when_ple_pin_decision_is_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
) -> None:
    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source, rows=32)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")

    monkeypatch.setenv("MTPLX_PLE_PIN_META", "0")
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
    t_planar = NGramTable(32, 160, sidecar=True)
    layer = _LayerDict(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=t_planar)))
    Model.post_weight_load(SimpleNamespace(layers=[layer]), tmp_path)

    monkeypatch.setenv("MTPLX_PLE_PIN_META", "1")
    monkeypatch.setenv("MTPLX_NGRAM_ROW_FILE", str(interleaved))
    t_inter = NGramTable(32, 160, sidecar=True)
    t_inter.attach_sidecar(source)
    try:
        assert t_planar._sidecar.ple_pin_decision is None
        assert t_planar._sidecar.row_layout == "planar"
        assert t_planar._sidecar.pin_metadata is False
        assert spy_native_open[0]["kind"] == "planar"
        assert spy_native_open[0]["pin_metadata"] is False

        assert t_inter._sidecar.ple_pin_decision is None
        assert t_inter._sidecar.row_layout == "interleaved"
        assert t_inter._sidecar.pin_metadata is True
        assert spy_native_open[1]["kind"] == "interleaved"
        assert spy_native_open[1]["pin_metadata"] is True
    finally:
        t_planar.close()
        t_inter.close()


def test_multishard_segmented_source_preserved_with_decision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
) -> None:
    s0 = tmp_path / "ngram-table-shard-000.safetensors"
    s1 = tmp_path / "ngram-table-shard-001.safetensors"
    _write_quantized_table(s0, rows=32)
    _write_quantized_table(s1, rows=32)
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")

    decision = _FakePlePinDecision(
        pin_metadata=False,
        reason="segmented_preserve",
        source_identity={},
        meta_bytes=0,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=0,
    )
    table = NGramTable(64, 160, sidecar=True)
    table.attach_sidecar([s0, s1], ple_pin_decision=decision)
    try:
        assert table._sidecar.row_layout == "segmented_sharded"
        assert table._sidecar._segmented_table is not None
        assert table._sidecar.ple_pin_decision is decision
        assert table._sidecar.pin_metadata is False
        assert spy_native_open == []
    finally:
        table.close()
