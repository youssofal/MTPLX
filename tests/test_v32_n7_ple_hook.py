"""CPU-only tests for the v3.2 N7 Qwen4 PLE PlePinDecision hook.

Verifies that ``qwen4_exp`` (``Model.post_weight_load``, ``NGramTable.attach_sidecar``,
and ``_SidecarGather``) cleanly consumes both explicit and active pre-load
``PlePinDecision`` objects (``pin_metadata``, ``planar``/``interleaved`` layout,
``prewarm_cap_bytes`` via shared ``ple_row_gather.run_prewarm``) and safely falls
back to planar on post-discovery auto-discovered cache corruption while keeping
explicit cache errors fatal, without touching GPU or loading model weights.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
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

GIB = 1024**3
TIGHTENED_MARGIN_BYTES = 16 * GIB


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

    @property
    def prewarm_tightened(self) -> bool:
        return int(self.prewarm_cap_bytes) >= 0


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


@pytest.fixture
def n2_policy_surface(monkeypatch: pytest.MonkeyPatch):
    """Provide the real N2 policy surface when merged, or a faithful contract shim."""

    if hasattr(ple_row_gather, "active_ple_pin_decision") and hasattr(ple_row_gather, "PlePinDecision"):
        ple_row_gather.clear_active_ple_pin_decision()
        try:
            yield SimpleNamespace(
                PlePinDecision=ple_row_gather.PlePinDecision,
                active=ple_row_gather.active_ple_pin_decision,
                set_active=ple_row_gather.set_active_ple_pin_decision,
                clear_active=ple_row_gather.clear_active_ple_pin_decision,
                is_real_n2=True,
            )
        finally:
            ple_row_gather.clear_active_ple_pin_decision()
        return

    state: dict[str, object] = {"active": None}

    def _set_active(decision):
        state["active"] = decision
        return decision

    def _get_active():
        return state["active"]

    def _clear_active():
        state["active"] = None

    def _n2_run_prewarm(
        *,
        table_path,
        row_meta=(),
        fd=None,
        submit=None,
        order_override=None,
        map_extents=(),
    ) -> dict:
        """Exact mirror of N2's ``ple_row_gather.run_prewarm`` signature & budget rules."""
        import time

        mode, source = ple_row_gather.prewarm_mode_setting()
        try:
            table_bytes = os.path.getsize(table_path)
        except OSError as error:
            receipt = ple_row_gather.prewarm_skipped(repr(error))
            receipt.update({"mode": "unknown", "source": source})
            return receipt
        free_bytes, free_source = ple_row_gather.free_memory_bytes()
        reserved_bytes, reserved_source = ple_row_gather.prewarm_reservation()
        active_policy = _get_active()
        tightened = active_policy is not None and active_policy.prewarm_tightened
        eff_margin = TIGHTENED_MARGIN_BYTES if tightened else ple_row_gather.AUTO_MARGIN_BYTES
        eff_cap = int(active_policy.prewarm_cap_bytes) if tightened else None
        plan = ple_row_gather.resolve_budget(
            mode,
            table_bytes=table_bytes,
            free_bytes=free_bytes,
            reserved_bytes=reserved_bytes,
            margin_bytes=eff_margin,
        )
        plan["cap_bytes"] = eff_cap
        if mode == "auto" and eff_cap is not None:
            plan["budget_bytes"] = min(int(plan["budget_bytes"]), eff_cap)
        plan.update(
            {
                "source": source,
                "free_source": free_source,
                "reserved_source": reserved_source,
                "path": str(table_path),
                "file_bytes": table_bytes,
                "prewarm_tightened": bool(tightened),
            }
        )
        budget = int(plan["budget_bytes"])
        if budget <= 0:
            reason = "disabled" if mode == "off" else "no_headroom"
            receipt = ple_row_gather.prewarm_skipped(reason)
            receipt.update(plan)
            receipt["order"] = "none"
            receipt["warmed_bytes"] = 0
            receipt["bytes"] = 0
            receipt["runs"] = 0
            return receipt

        started = time.perf_counter()
        order = "prefix"
        runs = 0
        if budget < table_bytes and fd is not None and len(tuple(map_extents)) > 1:
            plan_runs, maps_complete = ple_row_gather.plan_small_maps_first(map_extents, budget)
            order = "small_maps_first"
            runs = len(plan_runs)
            warmed = ple_row_gather.read_runs(fd, plan_runs, submit=submit)
            plan["maps_complete"] = int(maps_complete)
        else:
            warmed = ple_row_gather.prewarm_prefix(table_path, budget)
        elapsed = time.perf_counter() - started
        receipt = dict(plan)
        receipt.update(
            {
                "bytes": int(warmed),
                "warmed_bytes": int(warmed),
                "complete": bool(warmed >= table_bytes),
                "seconds": float(elapsed),
                "chunk_bytes": ple_row_gather.PREWARM_CHUNK_BYTES,
                "gib_per_s": (warmed / GIB) / elapsed if elapsed > 0 else None,
                "skipped_reason": None,
                "order": order,
                "runs": runs,
            }
        )
        return receipt

    monkeypatch.setattr(ple_row_gather, "PlePinDecision", _FakePlePinDecision, raising=False)
    monkeypatch.setattr(ple_row_gather, "active_ple_pin_decision", _get_active, raising=False)
    monkeypatch.setattr(ple_row_gather, "set_active_ple_pin_decision", _set_active, raising=False)
    monkeypatch.setattr(ple_row_gather, "clear_active_ple_pin_decision", _clear_active, raising=False)
    monkeypatch.setattr(ple_row_gather, "run_prewarm", _n2_run_prewarm)
    try:
        yield SimpleNamespace(
            PlePinDecision=_FakePlePinDecision,
            active=_get_active,
            set_active=_set_active,
            clear_active=_clear_active,
            is_real_n2=False,
        )
    finally:
        _clear_active()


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
        meta_bytes=6 * GIB,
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
        assert receipt["ple_pin_decision"]["meta_bytes"] == 6 * GIB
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
        meta_bytes=int(5.96 * GIB),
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


def test_post_weight_load_consumes_active_published_decision_without_kwarg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spy_native_open: list[dict],
    n2_policy_surface,
) -> None:
    """Catch #1: production ``post_weight_load(path)`` picks up N2's active decision."""

    model_dir = tmp_path / "pack"
    model_dir.mkdir()
    source = model_dir / "ngram-table.safetensors"
    tensors = _write_quantized_table(source, rows=64, w_cols=20, m_cols=5)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)

    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
    monkeypatch.delenv("MTPLX_PLE_PIN_META", raising=False)
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")

    active_decision = n2_policy_surface.PlePinDecision(
        pin_metadata=False,
        reason="scoped_auto_unpin(meta=5.960GiB>=4GiB,ram=128GiB<=128GiB)",
        source_identity=ngram_row_layout.identity(source.resolve()),
        meta_bytes=int(5.96 * GIB),
        layout="interleaved",
        interleaved_path=interleaved.resolve(),
        prewarm_cap_bytes=0,
    )
    n2_policy_surface.set_active(active_decision)

    # Exact production runtime.py call shape: post_weight_load(path) with NO ple_pin_decision kwarg.
    table = NGramTable(64, 160, sidecar=True)
    layer = _LayerDict(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=table)))
    Model.post_weight_load(SimpleNamespace(layers=[layer]), model_dir)

    # A different model directory whose source identity does NOT match must NOT inherit pack's cache.
    other_dir = tmp_path / "other-pack"
    other_dir.mkdir()
    other_source = other_dir / "ngram-table.safetensors"
    _write_quantized_table(other_source, rows=32, w_cols=20, m_cols=5)
    other_table = NGramTable(32, 160, sidecar=True)
    other_layer = _LayerDict(
        ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=other_table))
    )
    Model.post_weight_load(SimpleNamespace(layers=[other_layer]), other_dir)

    try:
        assert table._sidecar.ple_pin_decision is active_decision
        assert table._sidecar.row_layout == "interleaved"
        assert table._sidecar.pin_metadata is False
        assert spy_native_open[0]["kind"] == "interleaved"
        assert spy_native_open[0]["path"] == interleaved.resolve()
        assert spy_native_open[0]["source"] == source
        assert spy_native_open[0]["pin_metadata"] is False

        out = capsys.readouterr().out
        assert "layout=interleaved" in out
        assert "pin_meta=off (5.96 GiB)" in out

        # Bit-exact gather on the auto-discovered interleaved table.
        table._sidecar._native_ssd = None
        ids = np.array([0, 7, 63, 7], dtype=np.int64)
        got = table._sidecar._rows_matrices(ids, ("weight", "scales", "biases"))
        for name in ("weight", "scales", "biases"):
            assert got[name].tobytes() == tensors["ngram." + name][ids].tobytes()

        # Mismatched source_identity stays planar and does not adopt the unrelated decision.
        assert other_table._sidecar.ple_pin_decision is None
        assert other_table._sidecar.row_layout == "planar"
        assert spy_native_open[1]["kind"] == "planar"
        assert spy_native_open[1]["path"] == other_source
    finally:
        table.close()
        other_table.close()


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


def test_constrained_auto_prewarm_delegates_to_shared_run_prewarm_with_tightened_reserve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
    n2_policy_surface,
) -> None:
    """Catch #2: constrained auto prewarm honors N2's 16 GiB reserve & cap via shared run_prewarm."""

    model_dir = tmp_path / "flash-model"
    model_dir.mkdir()
    source = model_dir / "ngram-table.safetensors"
    _write_quantized_table(source, rows=2048, w_cols=32, m_cols=8)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    assert source.stat().st_size > 200 * 1024

    # Constrained auto prewarm case:
    # mode=auto, 20 GiB free, 8 GiB reserved, 30 GiB interleaved table, 5 GiB cap.
    # Tightened 16 GiB reserve leaves headroom = 20 - 8 - 16 = -4 GiB => budget MUST be 0!
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "auto")
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
    monkeypatch.setattr(ple_row_gather, "free_memory_bytes", lambda: (20 * GIB, "test"))
    monkeypatch.setattr(ple_row_gather, "prewarm_reservation", lambda: (8 * GIB, "test"))
    real_getsize = os.path.getsize
    monkeypatch.setattr(
        os.path,
        "getsize",
        lambda p: 30 * GIB if Path(p).resolve() == interleaved.resolve() else real_getsize(p),
    )
    read_calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        ple_row_gather,
        "prewarm_prefix",
        lambda path, budget, **_k: (read_calls.append(("prefix", int(budget))), 0)[1],
    )
    monkeypatch.setattr(
        ple_row_gather,
        "read_runs",
        lambda fd, runs, **_k: (read_calls.append(("runs", len(runs))), 0)[1],
    )

    constrained_dec = n2_policy_surface.PlePinDecision(
        pin_metadata=False,
        reason="scoped_auto_unpin",
        source_identity=ngram_row_layout.identity(source.resolve()),
        meta_bytes=6 * GIB,
        layout="interleaved",
        interleaved_path=interleaved.resolve(),
        prewarm_cap_bytes=5 * GIB,
    )

    # 1. Production call shape with active published decision.
    n2_policy_surface.set_active(constrained_dec)
    t_active = NGramTable(2048, 256, sidecar=True)
    layer = _LayerDict(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=t_active)))
    Model.post_weight_load(SimpleNamespace(layers=[layer]), model_dir)

    # 2. Direct explicit ple_pin_decision=... when no global active decision is published:
    #    must still delegate through shared run_prewarm (applying 16 GiB reserve) and restore None.
    n2_policy_surface.clear_active()
    t_direct = NGramTable(2048, 256, sidecar=True)
    t_direct.attach_sidecar(source, ple_pin_decision=constrained_dec)

    try:
        assert read_calls == []
        for tbl in (t_active, t_direct):
            rec = tbl._sidecar.prewarm_at_load
            assert rec["prewarm_tightened"] is True
            assert rec["margin_bytes"] == TIGHTENED_MARGIN_BYTES
            assert rec["cap_bytes"] == 5 * GIB
            assert rec["budget_bytes"] == 0
            assert rec["warmed_bytes"] == 0
            assert rec["skipped_reason"] == "no_headroom"
        assert n2_policy_surface.active() is None
    finally:
        t_active.close()
        t_direct.close()


def test_auto_prewarm_caps_when_headroom_exceeds_cap_and_off_stays_off(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
    n2_policy_surface,
) -> None:
    """Shared ``run_prewarm`` enforces positive cap in auto mode and honors ``off``."""

    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source, rows=2048, w_cols=32, m_cols=8)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    assert source.stat().st_size > 200 * 1024

    cap = 2 * ple_row_gather.PAGE_SIZE
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "auto")
    monkeypatch.setattr(ple_row_gather, "free_memory_bytes", lambda: (64 * GIB, "test"))
    monkeypatch.setattr(ple_row_gather, "prewarm_reservation", lambda: (0, "test"))

    t_zero = NGramTable(2048, 256, sidecar=True)
    t_zero.attach_sidecar(
        source,
        ple_pin_decision=n2_policy_surface.PlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * GIB,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=0,
        ),
    )

    t_planar = NGramTable(2048, 256, sidecar=True)
    t_planar.attach_sidecar(
        source,
        ple_pin_decision=n2_policy_surface.PlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * GIB,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=cap,
        ),
    )

    t_inter = NGramTable(2048, 256, sidecar=True)
    t_inter.attach_sidecar(
        source,
        ple_pin_decision=n2_policy_surface.PlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * GIB,
            layout="interleaved",
            interleaved_path=interleaved,
            prewarm_cap_bytes=cap,
        ),
    )

    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    t_off = NGramTable(2048, 256, sidecar=True)
    t_off.attach_sidecar(
        source,
        ple_pin_decision=n2_policy_surface.PlePinDecision(
            pin_metadata=False,
            reason="tight_ram",
            source_identity={},
            meta_bytes=6 * GIB,
            layout="planar",
            interleaved_path=None,
            prewarm_cap_bytes=cap,
        ),
    )
    try:
        r_zero = t_zero._sidecar.prewarm_at_load
        assert r_zero["margin_bytes"] == TIGHTENED_MARGIN_BYTES
        assert r_zero["cap_bytes"] == 0
        assert r_zero["budget_bytes"] == 0
        assert r_zero["warmed_bytes"] == 0
        assert r_zero["skipped_reason"] == "no_headroom"

        r_planar = t_planar._sidecar.prewarm_at_load
        assert r_planar["margin_bytes"] == TIGHTENED_MARGIN_BYTES
        assert r_planar["cap_bytes"] == cap
        assert r_planar["budget_bytes"] == cap
        assert 0 < r_planar["warmed_bytes"] <= cap
        assert r_planar["order"] == "small_maps_first"
        assert r_planar["skipped_reason"] is None

        r_inter = t_inter._sidecar.prewarm_at_load
        assert r_inter["margin_bytes"] == TIGHTENED_MARGIN_BYTES
        assert r_inter["cap_bytes"] == cap
        assert r_inter["budget_bytes"] == cap
        assert r_inter["warmed_bytes"] == cap
        assert r_inter["order"] == "prefix"
        assert r_inter["skipped_reason"] is None

        r_off = t_off._sidecar.prewarm_at_load
        assert r_off["budget_bytes"] == 0
        assert r_off["warmed_bytes"] == 0
        assert r_off["skipped_reason"] == "disabled"
    finally:
        for tbl in (t_zero, t_planar, t_inter, t_off):
            tbl.close()


def test_auto_discovered_truncated_interleaved_warns_and_falls_back_while_explicit_is_fatal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spy_native_open: list[dict],
    n2_policy_surface,
) -> None:
    """Catch #3: post-discovery invalid auto cache warns + falls back; explicit stays fatal."""

    model_dir = tmp_path / "pack-fallback"
    model_dir.mkdir()
    source = model_dir / "ngram-table.safetensors"
    tensors = _write_quantized_table(source, rows=64, w_cols=20, m_cols=5)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    valid_bytes = interleaved.read_bytes()

    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    monkeypatch.delenv("MTPLX_PLE_PIN_META", raising=False)

    # Decision published BEFORE the artifact is truncated (exact post-discovery race).
    dec = n2_policy_surface.PlePinDecision(
        pin_metadata=False,
        reason="scoped_auto_unpin",
        source_identity=ngram_row_layout.identity(source.resolve()),
        meta_bytes=64 * 5 * 4,
        layout="interleaved",
        interleaved_path=interleaved.resolve(),
        prewarm_cap_bytes=0,
    )

    # Shorten the cache by 1 byte after discovery.
    interleaved.write_bytes(valid_bytes[:-1])

    # 1. Auto-discovered (MTPLX_NGRAM_ROW_FILE unset, active published decision):
    #    must emit loud stderr warning and fall back cleanly to planar source.
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
    n2_policy_surface.set_active(dec)
    capsys.readouterr()
    t_auto = NGramTable(64, 160, sidecar=True)
    layer = _LayerDict(ple=SimpleNamespace(ple_embedding=SimpleNamespace(ngram_embedding=t_auto)))
    Model.post_weight_load(SimpleNamespace(layers=[layer]), model_dir)
    err_auto = capsys.readouterr().err

    # 2. Auto-discovered with os.open OSError after valid open_rows: also warns & falls back.
    interleaved.write_bytes(valid_bytes)
    real_open = os.open

    def _fail_interleaved_open(path_str, flags, *args, **kwargs):
        if Path(path_str).resolve() == interleaved.resolve():
            raise OSError("simulated open failure on auto-discovered cache")
        return real_open(path_str, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _fail_interleaved_open)
    capsys.readouterr()
    t_open_err = NGramTable(64, 160, sidecar=True)
    t_open_err.attach_sidecar(source)
    err_open = capsys.readouterr().err
    monkeypatch.setattr(os, "open", real_open)

    # Re-truncate for explicit fatal assertions.
    interleaved.write_bytes(valid_bytes[:-1])

    # 3. Explicit MTPLX_NGRAM_ROW_FILE (even with active decision set): MUST raise ValueError!
    monkeypatch.setenv("MTPLX_NGRAM_ROW_FILE", str(interleaved))
    capsys.readouterr()
    with pytest.raises(ValueError):
        NGramTable(64, 160, sidecar=True).attach_sidecar(source)
    assert capsys.readouterr().err == ""

    # 4. Explicit MTPLX_NGRAM_ROW_FILE with no active decision: MUST raise ValueError!
    n2_policy_surface.clear_active()
    with pytest.raises(ValueError):
        NGramTable(64, 160, sidecar=True).attach_sidecar(source)
    assert capsys.readouterr().err == ""

    # 5. Explicit ple_pin_decision kwarg with MTPLX_NGRAM_ROW_FILE unset: MUST raise ValueError!
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)
    with pytest.raises(ValueError):
        NGramTable(64, 160, sidecar=True).attach_sidecar(source, ple_pin_decision=dec)
    assert capsys.readouterr().err == ""

    try:
        assert "[qwen4_exp] bypassing invalid auto-discovered interleaved ngram cache" in err_auto
        assert t_auto._sidecar.row_layout == "planar"
        assert t_auto._sidecar.pin_metadata is False
        assert t_auto._sidecar.interleaved_bypass_warning is not None
        assert "interleaved_bypass_warning" in t_auto.sidecar_receipt()
        assert spy_native_open[0]["kind"] == "planar"
        assert spy_native_open[0]["path"] == source

        # Bit-exact rows served from the planar fallback!
        t_auto._sidecar._native_ssd = None
        ids = np.array([0, 15, 63], dtype=np.int64)
        got = t_auto._sidecar._rows_matrices(ids, ("weight", "scales", "biases"))
        for name in ("weight", "scales", "biases"):
            assert got[name].tobytes() == tensors["ngram." + name][ids].tobytes()

        assert "[qwen4_exp] bypassing invalid auto-discovered interleaved ngram cache" in err_open
        assert t_open_err._sidecar.row_layout == "planar"
        assert spy_native_open[1]["kind"] == "planar"
        assert spy_native_open[1]["path"] == source
        # Failed explicit paths must never reach native open.
        assert len(spy_native_open) == 2
    finally:
        t_auto.close()
        t_open_err.close()


def test_backwards_compatible_when_ple_pin_decision_is_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spy_native_open: list[dict],
    n2_policy_surface,
) -> None:
    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source, rows=32)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    n2_policy_surface.clear_active()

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


def test_keyword_decision_honors_layout_source_auto_vs_explicit_on_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    spy_native_open: list[dict],
) -> None:
    """Keyword-passed decisions with layout_source='auto' warn+fallback; 'explicit' raises."""

    source = tmp_path / "ngram-table.safetensors"
    _write_quantized_table(source, rows=32)
    interleaved = tmp_path / "ngram-rows.safetensors"
    ngram_row_layout.convert(source, interleaved)
    # Truncate by 1 byte after discovery to simulate late invalidation.
    raw = interleaved.read_bytes()
    interleaved.write_bytes(raw[:-1])
    monkeypatch.setenv("MTPLX_NGRAM_PREWARM", "off")
    monkeypatch.delenv("MTPLX_NGRAM_ROW_FILE", raising=False)

    auto_dec = SimpleNamespace(
        pin_metadata=False,
        reason="scoped_auto_unpin",
        source_identity=ngram_row_layout.identity(source.resolve()),
        meta_bytes=0,
        layout="interleaved",
        layout_source="auto",
        interleaved_path=interleaved,
        prewarm_cap_bytes=None,
    )
    t_auto = NGramTable(32, 160, sidecar=True)
    t_auto.attach_sidecar(source, ple_pin_decision=auto_dec)
    try:
        assert t_auto._sidecar.row_layout == "planar"
        assert t_auto._sidecar.interleaved_bypass_warning is not None
        assert "bypassing invalid auto-discovered" in capsys.readouterr().err
    finally:
        t_auto.close()

    explicit_dec = SimpleNamespace(
        pin_metadata=False,
        reason="explicit_override",
        source_identity=ngram_row_layout.identity(source.resolve()),
        meta_bytes=0,
        layout="interleaved",
        layout_source="explicit",
        interleaved_path=interleaved,
        prewarm_cap_bytes=None,
    )
    t_exp = NGramTable(32, 160, sidecar=True)
    with pytest.raises((OSError, ValueError)):
        t_exp.attach_sidecar(source, ple_pin_decision=explicit_dec)
