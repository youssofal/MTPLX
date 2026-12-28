"""CPU unit tests for Wave 1 N2: unified PLE pin policy, interleaved converter, and replay telemetry."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import shutil
import struct
import types

import numpy as np
import pytest
from safetensors.numpy import save_file

from mtplx import ngram_row_layout
from mtplx import ple_row_gather as prg
from mtplx import runtime as rt_mod
from mtplx.kernels import ple_fast_decode as pfd
from mtplx import qwen4_fixed_verify as qfv

GIB = 1024**3

# Exact verified source dimensions from installed BF16 packs (ASTRA_PLAN_R2/R3):
# - Flash-Next: 320,001,536 rows x [20 U32, 5 BF16, 5 BF16] => 5.960 GiB scales+biases
# - Qwen4-35B:  128,000,000 rows x [20 U32, 5 BF16, 5 BF16] => 2.384 GiB scales+biases
FLASH_NEXT_ROWS = 320_001_536
QWEN35B_ROWS = 128_000_000
FLASH_BARE_WEIGHTS = int(69.210 * GIB)
FLASH_OPT_WEIGHTS = int(77.335 * GIB)
QWEN35B_OPT_WEIGHTS = int(36.690 * GIB)


def _write_header_only_ngram_safetensors(
    path: Path,
    *,
    num_rows: int,
    w_cols: int = 20,
    m_cols: int = 5,
    quantized: bool = True,
    dtype_tag: str = "BF16",
) -> Path:
    """Write a ~300 B safetensors header describing a full-scale n-gram table without 30 GB payload."""
    w_bytes = num_rows * w_cols * 4
    hdr: dict = {
        "__metadata__": {
            "ngram_bits": "4" if quantized else "0",
            "ngram_group_size": "32",
        },
        "ngram.weight": {
            "dtype": "U32" if quantized else dtype_tag,
            "shape": [num_rows, w_cols],
            "data_offsets": [0, w_bytes],
        },
    }
    if quantized:
        m_bytes = num_rows * m_cols * 2
        hdr["ngram.scales"] = {
            "dtype": dtype_tag,
            "shape": [num_rows, m_cols],
            "data_offsets": [w_bytes, w_bytes + m_bytes],
        }
        hdr["ngram.biases"] = {
            "dtype": dtype_tag,
            "shape": [num_rows, m_cols],
            "data_offsets": [w_bytes + m_bytes, w_bytes + 2 * m_bytes],
        }
    encoded = json.dumps(hdr).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)))
        fh.write(encoded)
    return path


def _write_real_small_ngram_pack(
    model_dir: Path,
    *,
    rows: int = 96,
    w_cols: int = 20,
    m_cols: int = 5,
    seed: int = 449,
) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    tensors = {
        "ngram.weight": rng.integers(0, 2**32, (rows, w_cols), dtype=np.uint32),
        "ngram.scales": rng.integers(0, 65536, (rows, m_cols), dtype=np.uint16).view(np.float16),
        "ngram.biases": rng.integers(0, 65536, (rows, m_cols), dtype=np.uint16).view(np.float16),
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    src = model_dir / "ngram-table.safetensors"
    save_file(tensors, str(src), metadata={"ngram_bits": "4", "ngram_group_size": "32"})
    return src, tensors


@pytest.fixture(autouse=True)
def _clean_ple_policy_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    prg.clear_active_ple_pin_decision()
    ngram_row_layout.reset_interleaved_bypass_warnings()
    pfd.reset_ple_fast_decode_telemetry()
    qfv.reset_fixed_m4_ple_replay_telemetry()
    monkeypatch.delenv(prg.PIN_META_ENV, raising=False)
    monkeypatch.delenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, raising=False)
    monkeypatch.delenv("MTPLX_MEMORY_LIMIT_BYTES", raising=False)
    monkeypatch.setenv(ngram_row_layout.NGRAM_CACHE_DIR_ENV, str(tmp_path / "isolated-cache"))
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(500 * GIB, 100 * GIB, 400 * GIB),
    )
    yield
    prg.clear_active_ple_pin_decision()
    ngram_row_layout.reset_interleaved_bypass_warnings()
    pfd.reset_ple_fast_decode_telemetry()
    qfv.reset_fixed_m4_ple_replay_telemetry()


# ---------------------------------------------------------------------------
# 1. Header-only metadata sizing & all 6 Flash-Next decisions + 35B control
# ---------------------------------------------------------------------------


def test_header_only_metadata_sizing_reads_header_without_loading_weights(tmp_path: Path):
    fn_path = _write_header_only_ngram_safetensors(
        tmp_path / "flash-next" / "ngram-table.safetensors",
        num_rows=FLASH_NEXT_ROWS,
    )
    # File on disk is only a few hundred bytes: proves header-only inspection never reads 30 GB.
    assert fn_path.stat().st_size < 4096

    meta_bytes, ident = prg.read_ngram_header_meta_bytes(fn_path)
    expected_meta = FLASH_NEXT_ROWS * 5 * 2 * 2  # 6,400,030,720 B = 5.960493... GiB
    assert meta_bytes == expected_meta
    assert abs(meta_bytes / GIB - 5.9605) < 0.001
    assert ident["size"] == fn_path.stat().st_size
    assert len(ident["header_sha256"]) == 64

    # Directory input resolves the sidecar identically.
    dir_meta, dir_ident = prg.read_ngram_header_meta_bytes(fn_path.parent)
    assert dir_meta == expected_meta
    assert dir_ident == ident

    # Unquantized (bits=0) table has zero quant metadata bytes.
    raw_path = _write_header_only_ngram_safetensors(
        tmp_path / "raw" / "ngram-table.safetensors",
        num_rows=1024,
        quantized=False,
    )
    raw_meta, _ = prg.read_ngram_header_meta_bytes(raw_path)
    assert raw_meta == 0


@pytest.mark.parametrize(
    ("tier_name", "weights_bytes"),
    [
        ("bare_speed", FLASH_BARE_WEIGHTS),
        ("opt_speed", FLASH_OPT_WEIGHTS),
    ],
)
@pytest.mark.parametrize("limit_gib", [90, 96, 112])
def test_all_six_flash_next_decisions_scoped_auto_unpin_and_prewarm(
    tmp_path: Path,
    tier_name: str,
    weights_bytes: int,
    limit_gib: int,
):
    fn_path = _write_header_only_ngram_safetensors(
        tmp_path / tier_name / "ngram-table.safetensors",
        num_rows=FLASH_NEXT_ROWS,
    )
    expected_meta = FLASH_NEXT_ROWS * 5 * 2 * 2

    # Explicit opt-out (allow_scoped_auto_unpin=False): stays pinned ON,
    # while prewarm tightening STILL triggers (>= 0.55 * 128 GiB) with cap=0 (no double-spend).
    gated = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=weights_bytes,
        ngram_path=fn_path,
        allow_scoped_auto_unpin=False,
        memory_limit_bytes=limit_gib * GIB,
    )
    assert isinstance(gated, prg.PlePinDecision)
    assert gated.pin_metadata is True
    assert "g3_gated" in gated.reason
    assert gated.meta_bytes == expected_meta
    assert gated.pinned_bytes == expected_meta
    assert gated.layout == "planar"
    assert gated.interleaved_path is None
    assert gated.prewarm_tightened is True
    assert gated.prewarm_cap_bytes == 0

    # Active post-G3 default (allow_scoped_auto_unpin omitted -> True): unpins at ALL 3 limits (90/96/112)!
    unpinned = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=weights_bytes,
        ngram_path=fn_path,
        memory_limit_bytes=limit_gib * GIB,
    )
    assert unpinned.pin_metadata is False
    assert "scoped_auto_unpin" in unpinned.reason
    assert unpinned.meta_bytes == expected_meta
    assert unpinned.pinned_bytes == 0
    assert unpinned.layout == "planar"
    assert unpinned.interleaved_path is None
    assert unpinned.prewarm_tightened is True
    if limit_gib == 112:
        # 128 - 112 - 16 GiB tightened reserve == 0 GiB spare for UBC prewarm.
        assert unpinned.prewarm_cap_bytes == 0
    else:
        # Bounded at most to scales+biases (5.960 GiB), never flooding 24 GiB weights into UBC.
        assert unpinned.prewarm_cap_bytes == expected_meta


@pytest.mark.parametrize("limit_gib", [90, 96, 112])
def test_qwen35b_control_stays_pinned_and_prewarm_untouched(tmp_path: Path, limit_gib: int):
    q35_path = _write_header_only_ngram_safetensors(
        tmp_path / "qwen35b" / "ngram-table.safetensors",
        num_rows=QWEN35B_ROWS,
    )
    expected_meta = QWEN35B_ROWS * 5 * 2 * 2  # 2.384 GiB (< 4 GiB)

    dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=QWEN35B_OPT_WEIGHTS,
        ngram_path=q35_path,
        allow_scoped_auto_unpin=True,
        memory_limit_bytes=limit_gib * GIB,
    )
    assert dec.pin_metadata is True
    assert dec.reason == "default_pin_on"
    assert dec.meta_bytes == expected_meta
    assert dec.pinned_bytes == expected_meta
    assert dec.layout == "planar"
    assert dec.layout_source == "none"
    assert dec.prewarm_tightened is False
    assert dec.prewarm_cap_bytes is None
    assert dec.prewarm_cap_bytes == prg.PLE_PREWARM_CAP_UNBOUNDED


def test_metadata_scales_with_a_tight_engine_budget(tmp_path: Path):
    path = _write_header_only_ngram_safetensors(
        tmp_path / "ngram-table.safetensors", num_rows=QWEN35B_ROWS
    )
    args = {
        "total_ram_bytes": 48 * GIB,
        "model_weights_bytes": 21 * GIB,
        "ngram_path": path,
        "memory_limit_bytes": 40 * GIB,
    }
    decision = prg.resolve_ple_pin_policy(**args)
    assert decision.reason == "scoped_auto_unpin_budget"
    assert decision.pinned_bytes == 0
    assert prg.resolve_ple_pin_policy(**args, explicit_env=True).pin_metadata
    assert prg.resolve_ple_pin_policy(**args, allow_scoped_auto_unpin=False).pin_metadata
    args["model_weights_bytes"] = 12 * GIB
    assert prg.resolve_ple_pin_policy(**args).pin_metadata


def test_flash_next_on_192gb_mac_stays_pinned_even_when_scoped_unpin_enabled(tmp_path: Path):
    fn_path = _write_header_only_ngram_safetensors(
        tmp_path / "flash-192" / "ngram-table.safetensors",
        num_rows=FLASH_NEXT_ROWS,
    )
    dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=192 * GIB,
        model_weights_bytes=FLASH_BARE_WEIGHTS,
        ngram_path=fn_path,
        allow_scoped_auto_unpin=True,
    )
    # Scoped auto-unpin only targets <= 128 GiB Macs; 192 GiB keeps pin ON and prewarm untouched (39.1% < 55%).
    assert dec.pin_metadata is True
    assert dec.reason == "default_pin_on"
    assert dec.layout_source == "none"
    assert dec.prewarm_tightened is False
    assert dec.prewarm_cap_bytes is None
    assert dec.prewarm_cap_bytes == prg.PLE_PREWARM_CAP_UNBOUNDED


# ---------------------------------------------------------------------------
# 2. Small-Mac auto-off, explicit overrides, prewarm threshold, and unification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ram_gib", "expected"),
    [(8, False), (16, False), (24, False), (32, False), (36, True), (48, True), (64, True), (128, True)],
)
def test_small_mac_auto_off_and_runtime_unification(
    monkeypatch: pytest.MonkeyPatch,
    ram_gib: int,
    expected: bool,
):
    monkeypatch.setattr(rt_mod, "_detect_total_system_memory_bytes", lambda: ram_gib * GIB)
    dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=ram_gib * GIB,
        model_weights_bytes=0,
        ngram_path=None,
    )
    assert dec.pin_metadata is expected
    assert prg.pin_metadata_enabled(ram_gib * GIB) is expected
    assert rt_mod.pin_metadata_enabled() is expected
    assert rt_mod.pin_metadata_enabled(ram_gib * GIB) is expected
    if ram_gib <= 32:
        assert "small_mac_auto_off" in dec.reason


def test_explicit_env_and_arg_overrides_always_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fn_path = _write_header_only_ngram_safetensors(
        tmp_path / "flash" / "ngram-table.safetensors",
        num_rows=FLASH_NEXT_ROWS,
    )
    q35_path = _write_header_only_ngram_safetensors(
        tmp_path / "q35" / "ngram-table.safetensors",
        num_rows=QWEN35B_ROWS,
    )

    # Explicit MTPLX_PLE_PIN_META=1 forces pin ON even on 16 GiB Mac or Flash-Next scoped auto-unpin.
    monkeypatch.setenv(prg.PIN_META_ENV, "1")
    d_small = prg.resolve_ple_pin_policy(
        total_ram_bytes=16 * GIB,
        model_weights_bytes=8 * GIB,
        ngram_path=q35_path,
        allow_scoped_auto_unpin=True,
    )
    assert d_small.pin_metadata is True
    assert d_small.reason == "explicit_env_on"
    assert rt_mod.pin_metadata_enabled(16 * GIB) is True
    assert prg.pin_metadata_enabled(16 * GIB) is True

    d_fn = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=FLASH_BARE_WEIGHTS,
        ngram_path=fn_path,
        allow_scoped_auto_unpin=True,
    )
    assert d_fn.pin_metadata is True
    assert d_fn.reason == "explicit_env_on"

    # Explicit MTPLX_PLE_PIN_META=0 forces pin OFF even on 35B on 192 GiB Mac.
    monkeypatch.setenv(prg.PIN_META_ENV, "0")
    d_off = prg.resolve_ple_pin_policy(
        total_ram_bytes=192 * GIB,
        model_weights_bytes=QWEN35B_OPT_WEIGHTS,
        ngram_path=q35_path,
    )
    assert d_off.pin_metadata is False
    assert d_off.reason == "explicit_env_off"

    # Direct explicit_env parameter overrides environment variable cleanly.
    d_arg = prg.resolve_ple_pin_policy(
        total_ram_bytes=192 * GIB,
        model_weights_bytes=QWEN35B_OPT_WEIGHTS,
        ngram_path=q35_path,
        explicit_env="1",
    )
    assert d_arg.pin_metadata is True
    assert d_arg.reason == "explicit_env_on"

    # Invalid explicit value fails loudly.
    with pytest.raises(ValueError, match=prg.PIN_META_ENV):
        prg.resolve_ple_pin_policy(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=0,
            ngram_path=None,
            explicit_env="maybe",
        )


def test_prewarm_threshold_boundary_and_run_prewarm_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    ram = 100 * GIB
    # Exactly at 54.99% => untouched; exactly at 55.00% => tightened!
    q_path = _write_header_only_ngram_safetensors(
        tmp_path / "boundary" / "ngram-table.safetensors",
        num_rows=QWEN35B_ROWS,  # 2.384 GiB meta
    )
    meta_b, _ = prg.read_ngram_header_meta_bytes(q_path)
    exact_threshold = (ram * 55) // 100

    below = prg.resolve_ple_pin_policy(
        total_ram_bytes=ram,
        model_weights_bytes=exact_threshold - meta_b - 1,
        ngram_path=q_path,
    )
    assert below.prewarm_tightened is False
    assert below.prewarm_cap_bytes is None
    assert below.prewarm_cap_bytes == prg.PLE_PREWARM_CAP_UNBOUNDED

    at_boundary = prg.resolve_ple_pin_policy(
        total_ram_bytes=ram,
        model_weights_bytes=exact_threshold - meta_b,
        ngram_path=q_path,
    )
    assert at_boundary.prewarm_tightened is True
    assert at_boundary.prewarm_cap_bytes is not None
    assert at_boundary.prewarm_cap_bytes >= 0

    # Verify resolve_budget & run_prewarm honor tightened policy cap and 16 GiB margin in auto mode,
    # while explicit --ngram-prewarm all/bytes still override.
    tbl_file = tmp_path / "table.bin"
    tbl_file.write_bytes(b"x" * (64 * 1024))
    monkeypatch.setenv(prg.PREWARM_ENV, "auto")
    monkeypatch.setattr(prg, "free_memory_bytes", lambda: (40 * GIB, "mock"))
    prg.set_prewarm_reservation(20 * GIB, "mock")

    tight_dec = prg.PlePinDecision(
        pin_metadata=False,
        reason="scoped_auto_unpin",
        source_identity={},
        meta_bytes=16 * 1024,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=16 * 1024,
    )
    prg.set_active_ple_pin_decision(tight_dec)
    rec = prg.run_prewarm(table_path=tbl_file)
    assert rec["prewarm_tightened"] is True
    assert rec["margin_bytes"] == prg.PLE_PREWARM_TIGHTENED_MARGIN_BYTES
    assert rec["cap_bytes"] == 16 * 1024
    assert rec["budget_bytes"] == 16 * 1024
    assert rec["warmed_bytes"] == 16 * 1024

    # Explicit budget bypasses auto cap cleanly.
    res_all = prg.resolve_budget(
        "all",
        table_bytes=64 * 1024,
        free_bytes=40 * GIB,
        reserved_bytes=20 * GIB,
        margin_bytes=prg.PLE_PREWARM_TIGHTENED_MARGIN_BYTES,
        cap_bytes=16 * 1024,
    )
    assert res_all["budget_bytes"] == 64 * 1024


def test_runtime_preload_policy_propagates_to_both_resolvers_and_open_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    model_dir = tmp_path / "flash-pack"
    model_dir.mkdir()
    _write_header_only_ngram_safetensors(
        model_dir / "ngram-table.safetensors",
        num_rows=FLASH_NEXT_ROWS,
    )
    dec = rt_mod._apply_preload_ple_pin_policy(
        model_dir,
        total_memory_bytes=128 * GIB,
    )
    assert dec.pin_metadata is False
    assert rt_mod.pin_metadata_enabled() is False
    assert prg.pin_metadata_enabled() is False

    # Verify clear open logging records actual layout, pin_metadata, reason, and meta_bytes.
    info = prg.log_ple_table_open(
        layout="interleaved",
        pin_metadata=dec.pin_metadata,
        reason=dec.reason,
        meta_bytes=dec.meta_bytes,
        pinned_bytes=dec.pinned_bytes,
        path=model_dir / "ngram-table.safetensors",
    )
    out = capsys.readouterr().out
    assert "layout=interleaved" in out
    assert "pin_metadata=False" in out
    assert "scoped_auto_unpin" in out
    assert f"meta_bytes={dec.meta_bytes}" in out
    assert prg.last_opened_ple_info() == info
    assert prg.native_ple_ssd_stats()["last_opened"] == info


# ---------------------------------------------------------------------------
# 3. Interleaved converter, disk floor, lock guard, auto-discovery, bypass & errors
# ---------------------------------------------------------------------------


def test_optimize_ngram_for_model_dry_run_convert_reuse_and_auto_discovery(tmp_path: Path):
    model_dir = tmp_path / "model-pack"
    cache_dir = tmp_path / "external-cache"
    src, tensors = _write_real_small_ngram_pack(model_dir, rows=80)
    src_bytes_before = src.read_bytes()

    # Refuses placing cache inside model_dir.
    with pytest.raises(ValueError, match="outside model_dir"):
        ngram_row_layout.optimize_ngram_for_model(model_dir, output_dir=model_dir)
    with pytest.raises(ValueError, match="outside model_dir"):
        ngram_row_layout.optimize_ngram_for_model(model_dir, output_dir=model_dir / "sub")

    # Dry-run creates zero files or directories and reports exact plan.
    plan = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir, dry_run=True
    )
    assert plan["status"] == "dry_run"
    assert plan["dry_run"] is True
    assert plan["sufficient_disk_space"] is True
    assert plan["min_free_gib"] == ngram_row_layout.DEFAULT_MIN_FREE_GIB
    assert not cache_dir.exists()

    # Real conversion with progress callback.
    progress_calls: list[tuple[int, int]] = []
    receipt = ngram_row_layout.optimize_ngram_for_model(
        model_dir,
        output_dir=cache_dir,
        dry_run=False,
        chunk_rows=32,
        progress_cb=lambda done, total: progress_calls.append((done, total)),
    )
    assert receipt["status"] == "optimized"
    assert receipt["optimized"] is True
    assert receipt["reused"] is False
    assert receipt["all_rows_bit_exact"] is True
    assert progress_calls[-1] == (80, 80)
    out_path = Path(receipt["output"])
    assert out_path.is_file()
    assert out_path.parent == cache_dir.resolve()
    assert src.read_bytes() == src_bytes_before  # Original pack untouched!
    assert ngram_row_layout.MANIFEST_FILENAME == "ngram-cache-manifest.json"
    assert (cache_dir / ngram_row_layout.MANIFEST_FILENAME).is_file()
    # Zero leftover partial files.
    assert not list(cache_dir.glob("*.partial-*"))

    # Bit-exact verification through open_rows.
    h, start = ngram_row_layout.header(src)
    entries = {k.removeprefix("ngram."): (v, start) for k, v in h.items() if k != "__metadata__"}
    maps, (_off, stride) = ngram_row_layout.open_rows(out_path, src, entries)
    for name, (arr, _) in maps.items():
        assert arr.tobytes() == tensors["ngram." + name].tobytes()
        assert arr.strides[0] == stride

    # Re-running is idempotent and reuses the validated cache.
    reused = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir
    )
    assert reused["status"] == "already_optimized"
    assert reused["reused"] is True
    assert Path(reused["output"]) == out_path

    # Auto-discovery picks up the valid external cache automatically inside resolve_ple_pin_policy.
    dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
    )
    assert dec.layout == "interleaved"
    assert dec.layout_source == "auto"
    assert dec.interleaved_path == out_path.resolve()


def test_stale_and_truncated_interleaved_cache_visibly_warn_and_bypass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    model_dir = tmp_path / "model-bypass"
    cache_dir = tmp_path / "cache-bypass"
    src, _ = _write_real_small_ngram_pack(model_dir, rows=48)

    receipt = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir
    )
    cache_file = Path(receipt["output"])

    # Case 1: Truncated cache artifact -> auto-discovery warns visibly and bypasses to planar!
    orig_bytes = cache_file.read_bytes()
    cache_file.write_bytes(orig_bytes[:-16])
    capsys.readouterr()
    dec_trunc = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
    )
    err_trunc = capsys.readouterr().err
    assert dec_trunc.layout == "planar"
    assert dec_trunc.layout_source == "none"
    assert dec_trunc.interleaved_path is None
    assert "WARNING: bypassing invalid interleaved n-gram cache" in err_trunc
    assert "truncated" in err_trunc or "incomplete" in err_trunc
    assert len(ngram_row_layout.interleaved_bypass_warnings()) >= 1

    # Restore valid bytes, then mutate source mtime -> STALE cache visibly warns and bypasses!
    cache_file.write_bytes(orig_bytes)
    os.utime(src, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns + 10))
    ngram_row_layout.reset_interleaved_bypass_warnings()
    capsys.readouterr()
    dec_stale = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
    )
    err_stale = capsys.readouterr().err
    assert dec_stale.layout == "planar"
    assert dec_stale.layout_source == "none"
    assert dec_stale.interleaved_path is None
    assert "WARNING: bypassing invalid interleaved n-gram cache" in err_stale
    assert "stale" in err_stale

    # Re-running optimize_ngram_for_model atomically replaces the stale artifact.
    rebuilt = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir
    )
    assert rebuilt["status"] == "optimized"
    assert rebuilt["replacing_stale"] is True
    dec_fresh = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
    )
    assert dec_fresh.layout == "interleaved"
    assert dec_fresh.layout_source == "auto"
    assert dec_fresh.interleaved_path == Path(rebuilt["output"]).resolve()


def test_explicit_bad_interleaved_paths_fail_loudly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = tmp_path / "model-explicit"
    cache_dir = tmp_path / "cache-explicit"
    src, _ = _write_real_small_ngram_pack(model_dir, rows=32)

    # 1. Missing explicit path raises FileNotFoundError.
    missing = cache_dir / "does-not-exist.safetensors"
    monkeypatch.setenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, str(missing))
    with pytest.raises(FileNotFoundError, match="does not exist"):
        prg.resolve_ple_pin_policy(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=10 * GIB,
            ngram_path=src,
        )

    # 2. Truncated explicit file (including <8 byte corrupt file) raises ValueError.
    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"tiny")
    monkeypatch.setenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, str(corrupt))
    with pytest.raises(ValueError, match="Truncated"):
        prg.resolve_ple_pin_policy(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=10 * GIB,
            ngram_path=src,
        )

    # 3. Stale explicit file raises ValueError.
    receipt = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir
    )
    good_cache = Path(receipt["output"])
    # pin_metadata_enabled() (ngram_path=None) must still succeed while MTPLX_NGRAM_ROW_FILE is set.
    monkeypatch.setenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, str(good_cache))
    assert rt_mod.pin_metadata_enabled(128 * GIB) is True
    assert prg.pin_metadata_enabled(128 * GIB) is True
    os.utime(src, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns + 5))
    with pytest.raises(ValueError, match="stale"):
        prg.resolve_ple_pin_policy(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=10 * GIB,
            ngram_path=src,
        )


def test_disk_floor_lock_guard_cancellation_and_segmented_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = tmp_path / "model-guards"
    cache_dir = tmp_path / "cache-guards"
    src, _ = _write_real_small_ngram_pack(model_dir, rows=64)

    # 1. Disk floor check (60 GiB default): mock 50 GiB free -> dry_run reports blocked, real raises.
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * GIB, 50 * GIB, 50 * GIB),
    )
    dry = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir, dry_run=True, min_free_gib=60
    )
    assert dry["status"] == "dry_run_blocked"
    assert dry["sufficient_disk_space"] is False
    with pytest.raises(ngram_row_layout.NgramDiskSpaceError, match="Insufficient free disk space"):
        ngram_row_layout.optimize_ngram_for_model(
            model_dir, output_dir=cache_dir, dry_run=False, min_free_gib=60
        )
    assert not cache_dir.exists()

    # Restore generous free space for lock + cancellation tests.
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(500 * GIB, 100 * GIB, 400 * GIB),
    )

    # 2. Exclusive lock guard rejects concurrent conversion cleanly.
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_cache, _ = ngram_row_layout.cache_path_for_source(src, output_dir=cache_dir)
    lock_path = cache_dir / f".{expected_cache.name}.lock"
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ngram_row_layout.NgramOptimizationLockError, match="already running"):
            ngram_row_layout.optimize_ngram_for_model(
                model_dir, output_dir=cache_dir, min_free_gib=60
            )
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # 3. Cancellation cleans up owned .partial-* staging file without touching source.
    chunks_seen = 0

    def _cancel_after_one() -> bool:
        nonlocal chunks_seen
        chunks_seen += 1
        return chunks_seen > 1

    with pytest.raises(InterruptedError, match="cancelled"):
        ngram_row_layout.optimize_ngram_for_model(
            model_dir,
            output_dir=cache_dir,
            min_free_gib=60,
            chunk_rows=16,
            should_cancel=_cancel_after_one,
        )
    assert not list(cache_dir.glob("*.partial-*"))
    assert not expected_cache.exists()

    # 4. Segmented multi-shard source is preserved untouched and refuses explicit single-file override.
    seg_dir = tmp_path / "segmented-pack"
    seg_dir.mkdir()
    s0 = _write_header_only_ngram_safetensors(
        seg_dir / "ngram-table-shard-0000-of-0002.safetensors", num_rows=64
    )
    s1 = _write_header_only_ngram_safetensors(
        seg_dir / "ngram-table-shard-0001-of-0002.safetensors", num_rows=64
    )
    seg_res = ngram_row_layout.optimize_ngram_for_model(seg_dir, output_dir=cache_dir)
    assert seg_res["status"] == "skipped_segmented"
    assert seg_res["optimized"] is False
    assert seg_res["reason"] == "segmented_source_preserved"
    assert len(seg_res["sources"]) == 2
    assert s0.is_file() and s1.is_file()

    seg_dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=[s0, s1],
        cache_dir=cache_dir,
    )
    assert seg_dec.layout == "planar"
    assert seg_dec.interleaved_path is None
    assert seg_dec.meta_bytes == 128 * 5 * 2 * 2
    assert seg_dec.source_identity["kind"] == "segmented"

    with pytest.raises(ValueError, match="segmented"):
        prg.resolve_ple_pin_policy(
            total_ram_bytes=128 * GIB,
            model_weights_bytes=10 * GIB,
            ngram_path=[s0, s1],
            row_file_env=str(tmp_path / "any.safetensors"),
        )


# ---------------------------------------------------------------------------
# 4. Fixed-M4 PLE replay telemetry (all 3 Stage G3 configurations)
# ---------------------------------------------------------------------------


class _FakeNativePleSsd:
    """CPU-only mock matching mtplx._engine.PleSsdTable stats & gather contract."""

    def __init__(self, *, layout: str, pin_metadata: bool, pinned_meta_bytes: int):
        self.closed = False
        self.pin_metadata = pin_metadata
        self.pinned_meta_bytes = pinned_meta_bytes if pin_metadata else 0
        self.hot_cache_slots = 1024
        self._layout = layout
        self._stats = {
            "coalesced_pread_calls": 10,  # prefill baseline that delta must subtract!
            "weight_pread_calls": 10,
            "meta_pread_calls": 0,
            "cold_pread_rows": 100,
            "meta_cold_pread_rows": 0,
            "warm_mmap_rows": 500,
            "hot_cache_hits": 200,
            "hot_cache_misses": 100,
            "total_gather_us": 1500.0,
            "pin_metadata": pin_metadata,
            "pinned_meta_bytes": self.pinned_meta_bytes,
        }

    def stats(self) -> dict:
        return dict(self._stats)

    def gather_dequant_mlx_sync(self, flat_c: np.ndarray, _dt_str: str):
        n = int(flat_c.size)
        # Simulate Stage G3 IO differences per arm:
        # - planar+pin=1: 1 cold weight pread, 0 meta preads
        # - planar+pin=0: 1 cold weight pread + 2 meta preads
        # - interleaved+pin=0: 1 combined weight+meta pread, 0 meta preads
        cold = max(1, n // 4)
        self._stats["cold_pread_rows"] += cold
        self._stats["warm_mmap_rows"] += n - cold
        self._stats["hot_cache_hits"] += n - cold
        self._stats["hot_cache_misses"] += cold
        self._stats["weight_pread_calls"] += 1
        if not self.pin_metadata and self._layout == "planar":
            self._stats["meta_pread_calls"] += 2
            self._stats["meta_cold_pread_rows"] += cold * 2
            self._stats["coalesced_pread_calls"] += 3
        else:
            self._stats["coalesced_pread_calls"] += 1
        self._stats["total_gather_us"] += 42.5
        return np.zeros((n, 160), dtype=np.float32)


@pytest.mark.parametrize(
    ("layout", "pin_metadata", "expected_ssd_reads_per_call", "expected_meta_preads_per_call"),
    [
        ("planar", True, 1, 0),
        ("planar", False, 3, 2),
        ("interleaved", False, 1, 0),
    ],
)
def test_fixed_m4_and_fast_decode_ple_replay_telemetry_stage_g3_arms(
    layout: str,
    pin_metadata: bool,
    expected_ssd_reads_per_call: int,
    expected_meta_preads_per_call: int,
):
    pinned_bytes = 5_960_000_000 if pin_metadata else 0
    native = _FakeNativePleSsd(
        layout=layout, pin_metadata=pin_metadata, pinned_meta_bytes=pinned_bytes
    )
    sidecar = types.SimpleNamespace(
        bits=4,
        group_size=32,
        row_layout=layout,
        _native_ssd=native,
        _use_segmented_gather=False,
        _verify_revision_on_gather=False,
        _flat_hot=None,
        _maps={"scales": (None, "BF16")},
        native_gathers=0,
    )

    pfd.reset_ple_fast_decode_telemetry(sidecar)
    tel = qfv.FixedM4PleTelemetry(sidecar, fast_decode_path=True)
    qfv._LAST_FIXED_M4_TELEMETRY = tel

    def _rows_fn(ids_np: np.ndarray, _prev_np: np.ndarray):
        s = int(ids_np.shape[1])
        return np.arange(s * 16, dtype=np.int64).reshape(1, s, 16), np.zeros((1, 2), dtype=np.int64)

    aux = qfv._FixedM4SidecarAux(
        prompt_tail=(10, 11),
        rows=_rows_fn,
        gather=lambda flat: pfd.fast_sidecar_gather_rows(sidecar, flat),
        output_dim=16 * 160,
        prefetch=lambda flat: int(flat.size),
        telemetry=tel,
    )

    assert aux.prefetch([100, 101], [], 0) == 32
    for step in range(3):
        out = aux(None, [100 + step, 101 + step, 102 + step, 103 + step], [100], 0)
        assert out.shape == (1, 4, 16 * 160)

    # Check Fixed-M4 replay telemetry (baseline prefill counts excluded!).
    rep = aux.telemetry_snapshot()
    assert rep["replay_calls"] == 3
    assert rep["prefetch_calls"] == 1
    assert rep["prefetch_rows"] == 32
    assert rep["replay_rows"] == 3 * 64
    assert rep["fast_decode_path"] is True
    assert rep["layout"] == layout
    assert rep["pin_metadata"] is pin_metadata
    assert rep["pinned_meta_bytes"] == pinned_bytes
    assert rep["native_ssd_active"] is True
    assert rep["ssd_reads"] == 3 * expected_ssd_reads_per_call
    assert rep["weight_pread_calls"] == 3
    assert rep["meta_pread_calls"] == 3 * expected_meta_preads_per_call
    assert rep["cold_misses"] == 3 * 16
    assert rep["meta_cold_misses"] == (3 * 32 if expected_meta_preads_per_call else 0)
    assert rep["native_gather_us"] == pytest.approx(3 * 42.5)
    assert rep["total_wait_us"] > 0.0
    assert rep["gather_wait_us"] > 0.0
    assert rep["avg_wait_us"] == pytest.approx(rep["total_wait_us"] / 3.0)

    # Module-level snapshot matches active aux.
    global_rep = qfv.fixed_m4_ple_replay_telemetry()
    assert global_rep["layout"] == layout
    assert global_rep["ssd_reads"] == rep["ssd_reads"]
    assert global_rep["global_replay_calls"] == 3

    # Fast-decode telemetry independently captures exact direct native MLX path stats.
    fast_rep = pfd.ple_fast_decode_telemetry()
    assert fast_rep["calls"] == 3
    assert fast_rep["direct_native_mlx_calls"] == 3
    assert fast_rep["fallback_gather_calls"] == 0
    assert fast_rep["total_rows"] == 3 * 64
    assert fast_rep["layout"] == layout
    assert fast_rep["pin_metadata"] is pin_metadata
    assert fast_rep["ssd_reads"] == 3 * expected_ssd_reads_per_call
    assert fast_rep["cold_misses"] == 3 * 16
    assert fast_rep["total_wait_us"] > 0.0

    # Reset clears counters and re-baselines live SSD stats to 0.
    aux.reset_telemetry()
    after_reset = aux.telemetry_snapshot()
    assert after_reset["replay_calls"] == 0
    assert after_reset["ssd_reads"] == 0
    assert after_reset["cold_misses"] == 0


# ---------------------------------------------------------------------------
# 5. Round-1 review fixes: load-scoped post_load, fresh reload, provenance,
#    direct run_prewarm cap + 16 GiB reserve, unified preflight & manifest safety
# ---------------------------------------------------------------------------


def test_post_weight_load_receives_load_scoped_decision_and_keeps_legacy_hooks_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import sys

    model_dir = tmp_path / "qwen4-pack"
    cache_dir = tmp_path / "ext-cache"
    _write_real_small_ngram_pack(model_dir, rows=40)
    monkeypatch.setenv(ngram_row_layout.NGRAM_CACHE_DIR_ENV, str(cache_dir))
    built = ngram_row_layout.optimize_ngram_for_model(model_dir, output_dir=cache_dir)
    built_path = Path(built["output"]).resolve()

    seen_modern: list[tuple[Path, object]] = []
    seen_legacy: list[Path] = []

    class _ModernModel:
        def post_weight_load(self, path, *, ple_pin_decision=None):
            seen_modern.append((Path(path), ple_pin_decision))

    class _LegacyModel:
        def post_weight_load(self, path):
            seen_legacy.append(Path(path))

    # Exercise the real _load_base_model path with load_model stubbed (no MLX GPU load).
    fake_mlx_lm_utils = types.ModuleType("mlx_lm.utils")
    current_model: list[object] = [_ModernModel()]
    fake_mlx_lm_utils.load_model = lambda p, **_kw: (current_model[0], {})
    fake_mlx_lm = types.ModuleType("mlx_lm")
    fake_mlx_lm.utils = fake_mlx_lm_utils
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.utils", fake_mlx_lm_utils)
    monkeypatch.setattr(rt_mod, "_model_classes_for_config", lambda _cfg: (object, object))
    monkeypatch.setattr(rt_mod, "_load_tokenizer_resilient", lambda _p, _c: object())
    monkeypatch.setattr(rt_mod, "_detect_total_system_memory_bytes", lambda: 128 * GIB)

    # 1. REAL production runtime.load(...) end-to-end handoff -> _load_base_model -> post_weight_load!
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen4_exp"}), encoding="utf-8"
    )
    monkeypatch.setenv("MTPLX_NATIVE_ENGINE", "0")

    class _StopAfterPostLoad(RuntimeError):
        pass

    class _SentinelModernModel:
        def post_weight_load(self, path, *, ple_pin_decision=None):
            seen_modern.append((Path(path), ple_pin_decision))
            raise _StopAfterPostLoad("captured load-scoped decision")

    current_model[0] = _SentinelModernModel()
    with pytest.raises(_StopAfterPostLoad):
        rt_mod.load(model_dir, mtp=False)
    assert rt_mod._LOAD_SCOPED_PLE_PIN_DECISION.get() is None  # cleaned up even on exception!
    assert len(seen_modern) == 1
    assert seen_modern[0][0] == model_dir
    auto_seen = seen_modern[0][1]
    assert isinstance(auto_seen, prg.PlePinDecision)
    assert auto_seen.layout == "interleaved"
    assert auto_seen.layout_source == "auto"
    assert auto_seen.interleaved_path == built_path

    # 1b. Caller-supplied ple_pin_decision handed into runtime.load(..., ple_pin_decision=...)
    #     reaches post_weight_load verbatim!
    custom_dec = prg.PlePinDecision(
        pin_metadata=False,
        reason="caller_budgeted",
        source_identity=auto_seen.source_identity,
        meta_bytes=auto_seen.meta_bytes,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=0,
        layout_source="none",
    )
    seen_modern.clear()
    with pytest.raises(_StopAfterPostLoad):
        rt_mod.load(model_dir, mtp=False, ple_pin_decision=custom_dec)
    assert rt_mod._LOAD_SCOPED_PLE_PIN_DECISION.get() is None
    assert seen_modern == [(model_dir, custom_dec)]

    # 2. Direct _load_base_model(path, config) without a load scope does NOT pass stale global state.
    current_model[0] = _ModernModel()
    seen_modern.clear()
    rt_mod._load_base_model(model_dir, {"model_type": "qwen4_exp"})
    assert seen_modern == [(model_dir, None)]

    # 3. Direct keyword handoff to _load_base_model passes exact decision.
    seen_modern.clear()
    rt_mod._load_base_model(model_dir, {"model_type": "qwen4_exp"}, ple_pin_decision=auto_seen)
    assert seen_modern == [(model_dir, auto_seen)]

    # 4. Legacy post_weight_load(path) without ple_pin_decision stays 100% compatible through runtime.load().
    class _SentinelLegacyModel:
        def post_weight_load(self, path):
            seen_legacy.append(Path(path))
            raise _StopAfterPostLoad("captured legacy call")

    current_model[0] = _SentinelLegacyModel()
    with pytest.raises(_StopAfterPostLoad):
        rt_mod.load(model_dir, mtp=False)
    assert rt_mod._LOAD_SCOPED_PLE_PIN_DECISION.get() is None
    assert seen_legacy == [model_dir]


def test_runtime_preload_fresh_reload_picks_up_env_row_path_limit_and_cache_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = tmp_path / "reload-pack"
    cache_dir = tmp_path / "reload-cache"
    src, _ = _write_real_small_ngram_pack(model_dir, rows=48)
    monkeypatch.setenv(ngram_row_layout.NGRAM_CACHE_DIR_ENV, str(cache_dir))

    # Build auto cache + two distinct explicit caches for the same source.
    auto_receipt = ngram_row_layout.optimize_ngram_for_model(model_dir, output_dir=cache_dir)
    auto_cache = Path(auto_receipt["output"]).resolve()
    explicit_a = (tmp_path / "explicit-a" / "rows-a.safetensors").resolve()
    explicit_b = (tmp_path / "explicit-b" / "rows-b.safetensors").resolve()
    ngram_row_layout.optimize_ngram_for_model(src, output_path=explicit_a)
    ngram_row_layout.optimize_ngram_for_model(src, output_path=explicit_b)

    # 1. Valid auto cache -> interleaved/auto; truncate by 1 byte -> reload picks up planar/none!
    d1 = rt_mod._apply_preload_ple_pin_policy(model_dir, total_memory_bytes=128 * GIB)
    assert d1.layout == "interleaved"
    assert d1.layout_source == "auto"
    assert d1.interleaved_path == auto_cache

    orig_bytes = auto_cache.read_bytes()
    auto_cache.write_bytes(orig_bytes[:-1])
    d2 = rt_mod._apply_preload_ple_pin_policy(model_dir, total_memory_bytes=128 * GIB)
    assert d2.layout == "planar"
    assert d2.layout_source == "none"
    assert d2.interleaved_path is None
    assert prg.active_ple_pin_decision() == d2

    # 2. Explicit MTPLX_NGRAM_ROW_FILE change from A -> B updates active decision!
    monkeypatch.setenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, str(explicit_a))
    d3 = rt_mod._apply_preload_ple_pin_policy(model_dir, total_memory_bytes=128 * GIB)
    assert d3.layout == "interleaved"
    assert d3.layout_source == "explicit"
    assert d3.interleaved_path == explicit_a

    monkeypatch.setenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, str(explicit_b))
    d4 = rt_mod._apply_preload_ple_pin_policy(model_dir, total_memory_bytes=128 * GIB)
    assert d4.layout == "interleaved"
    assert d4.layout_source == "explicit"
    assert d4.interleaved_path == explicit_b

    # 3. Removing MTPLX_PLE_PIN_META=0 restores default pin_metadata=True on reload!
    monkeypatch.delenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, raising=False)
    monkeypatch.setenv(prg.PIN_META_ENV, "0")
    d5 = rt_mod._apply_preload_ple_pin_policy(model_dir, total_memory_bytes=128 * GIB)
    assert d5.pin_metadata is False
    assert d5.reason == "explicit_env_off"

    monkeypatch.delenv(prg.PIN_META_ENV, raising=False)
    d6 = rt_mod._apply_preload_ple_pin_policy(model_dir, total_memory_bytes=128 * GIB)
    assert d6.pin_metadata is True
    assert d6.reason == "default_pin_on"

    # 4. Changed memory_limit_bytes updates prewarm_cap_bytes on reload!
    fn_dir = tmp_path / "fn-reload"
    fn_dir.mkdir()
    _write_header_only_ngram_safetensors(
        fn_dir / "ngram-table.safetensors",
        num_rows=FLASH_NEXT_ROWS,
    )
    monkeypatch.setattr(rt_mod, "_model_weights_bytes_on_disk", lambda _p: FLASH_BARE_WEIGHTS)
    d_lim112 = rt_mod._apply_preload_ple_pin_policy(
        fn_dir,
        total_memory_bytes=128 * GIB,
        memory_limit_bytes=112 * GIB,
        allow_scoped_auto_unpin=True,
    )
    assert d_lim112.prewarm_cap_bytes == 0

    d_lim90 = rt_mod._apply_preload_ple_pin_policy(
        fn_dir,
        total_memory_bytes=128 * GIB,
        memory_limit_bytes=90 * GIB,
        allow_scoped_auto_unpin=True,
    )
    assert d_lim90.prewarm_cap_bytes == d_lim90.meta_bytes
    assert d_lim90.prewarm_cap_bytes > 0

    # 5. Failed explicit reload clears prior active decision instead of leaking stale state.
    monkeypatch.setenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, str(tmp_path / "missing.safetensors"))
    with pytest.raises(FileNotFoundError):
        rt_mod._apply_preload_ple_pin_policy(model_dir, total_memory_bytes=128 * GIB)
    assert prg.active_ple_pin_decision() is None


def test_layout_source_distinguishes_auto_vs_explicit_and_cap_none_vs_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    model_dir = tmp_path / "prov-pack"
    cache_dir = tmp_path / "prov-cache"
    src, _ = _write_real_small_ngram_pack(model_dir, rows=48)

    # Planar (no cache) -> layout_source="none".
    planar_dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
    )
    assert planar_dec.layout == "planar"
    assert planar_dec.layout_source == "none"
    assert planar_dec.prewarm_cap_bytes is None
    assert planar_dec.prewarm_tightened is False

    # Build cache -> auto-discovery marks layout_source="auto".
    built = ngram_row_layout.optimize_ngram_for_model(model_dir, output_dir=cache_dir)
    cache_file = Path(built["output"]).resolve()

    auto_dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
    )
    assert auto_dec.layout == "interleaved"
    assert auto_dec.layout_source == "auto"
    assert auto_dec.interleaved_path == cache_file

    # Same file via MTPLX_NGRAM_ROW_FILE or row_file_env -> layout_source="explicit".
    explicit_arg_dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
        row_file_env=cache_file,
    )
    assert explicit_arg_dec.layout == "interleaved"
    assert explicit_arg_dec.layout_source == "explicit"
    assert explicit_arg_dec.interleaved_path == cache_file
    assert auto_dec != explicit_arg_dec
    assert auto_dec.to_dict()["layout_source"] == "auto"
    assert explicit_arg_dec.to_dict()["layout_source"] == "explicit"

    monkeypatch.setenv(ngram_row_layout.NGRAM_ROW_FILE_ENV, str(cache_file))
    explicit_env_dec = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=10 * GIB,
        ngram_path=src,
        cache_dir=cache_dir,
    )
    assert explicit_env_dec.layout_source == "explicit"

    # PlePinDecision cleanly distinguishes None (unbounded) vs 0 (zero cap), and normalizes -1 -> None.
    dec_unbounded = prg.PlePinDecision(
        pin_metadata=True,
        reason="default_pin_on",
        source_identity={},
        meta_bytes=1024,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=None,
    )
    dec_zero = prg.PlePinDecision(
        pin_metadata=True,
        reason="default_pin_on",
        source_identity={},
        meta_bytes=1024,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=0,
    )
    dec_legacy_neg = prg.PlePinDecision(
        pin_metadata=True,
        reason="default_pin_on",
        source_identity={},
        meta_bytes=1024,
        layout="planar",
        interleaved_path=None,
        prewarm_cap_bytes=-1,
    )
    assert dec_unbounded.prewarm_cap_bytes is None
    assert dec_unbounded.prewarm_tightened is False
    assert dec_unbounded.to_dict()["prewarm_cap_bytes"] is None
    assert dec_zero.prewarm_cap_bytes == 0
    assert dec_zero.prewarm_tightened is True
    assert dec_zero.to_dict()["prewarm_cap_bytes"] == 0
    assert dec_legacy_neg.prewarm_cap_bytes is None
    assert dec_legacy_neg.prewarm_tightened is False
    assert dec_unbounded != dec_zero


def test_run_prewarm_direct_cap_enforces_16gib_reserve_and_distinguishes_none_vs_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    tbl_file = tmp_path / "table.bin"
    tbl_file.write_bytes(b"z" * (64 * 1024))
    monkeypatch.setenv(prg.PREWARM_ENV, "auto")
    prg.clear_active_ple_pin_decision()

    # Constrained case from R1 review: 20 GiB free, 8 GiB reserved.
    # Default margin (6 GiB) leaves 6 GiB headroom, while tightened margin (16 GiB) leaves -4 GiB -> 0!
    monkeypatch.setattr(prg, "free_memory_bytes", lambda: (20 * GIB, "mock"))
    prg.set_prewarm_reservation(8 * GIB, "mock")

    # 1. prewarm_cap_bytes=None (unbounded) -> uses 6 GiB reserve, warms entire 64 KiB table.
    rec_unbounded = prg.run_prewarm(table_path=tbl_file, prewarm_cap_bytes=None)
    assert rec_unbounded["prewarm_tightened"] is False
    assert rec_unbounded["margin_bytes"] == prg.AUTO_MARGIN_BYTES
    assert rec_unbounded["cap_bytes"] is None
    assert rec_unbounded["budget_bytes"] == 64 * 1024
    assert rec_unbounded["warmed_bytes"] == 64 * 1024

    # 2. prewarm_cap_bytes=5 GiB -> enforces 16 GiB reserve FIRST, giving 0 budget (NOT 5 GiB or 64 KiB)!
    rec_reserve_bound = prg.run_prewarm(table_path=tbl_file, prewarm_cap_bytes=5 * GIB)
    assert rec_reserve_bound["prewarm_tightened"] is True
    assert rec_reserve_bound["margin_bytes"] == prg.PLE_PREWARM_TIGHTENED_MARGIN_BYTES
    assert rec_reserve_bound["cap_bytes"] == 5 * GIB
    assert rec_reserve_bound["headroom_bytes"] == (20 - 8 - 16) * GIB
    assert rec_reserve_bound["budget_bytes"] == 0
    assert rec_reserve_bound["warmed_bytes"] == 0

    # 3. With ample headroom (40 GiB free, 8 GiB reserved -> 16 GiB headroom after 16 GiB reserve):
    monkeypatch.setattr(prg, "free_memory_bytes", lambda: (40 * GIB, "mock"))

    # 3a. prewarm_cap_bytes=0 -> zero cap strictly enforced (distinct from None!).
    rec_zero = prg.run_prewarm(table_path=tbl_file, prewarm_cap_bytes=0)
    assert rec_zero["prewarm_tightened"] is True
    assert rec_zero["margin_bytes"] == prg.PLE_PREWARM_TIGHTENED_MARGIN_BYTES
    assert rec_zero["cap_bytes"] == 0
    assert rec_zero["budget_bytes"] == 0
    assert rec_zero["warmed_bytes"] == 0

    # 3b. prewarm_cap_bytes=16 KiB -> caps auto prewarm at 16 KiB while keeping 16 GiB margin.
    rec_capped = prg.run_prewarm(table_path=tbl_file, prewarm_cap_bytes=16 * 1024)
    assert rec_capped["prewarm_tightened"] is True
    assert rec_capped["margin_bytes"] == prg.PLE_PREWARM_TIGHTENED_MARGIN_BYTES
    assert rec_capped["cap_bytes"] == 16 * 1024
    assert rec_capped["budget_bytes"] == 16 * 1024
    assert rec_capped["warmed_bytes"] == 16 * 1024

    # 4. Explicit MTPLX_NGRAM_PREWARM=all still honors explicit user request even with cap=0.
    monkeypatch.setenv(prg.PREWARM_ENV, "all")
    rec_explicit_all = prg.run_prewarm(table_path=tbl_file, prewarm_cap_bytes=0)
    assert rec_explicit_all["budget_bytes"] == 64 * 1024
    assert rec_explicit_all["warmed_bytes"] == 64 * 1024


def test_unified_file_and_dir_preflight_dry_run_floor_shards_and_in_pack_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    model_dir = tmp_path / "pack-unified"
    ext_dir = tmp_path / "ext-unified"
    src, _ = _write_real_small_ngram_pack(model_dir, rows=48)
    ext_file = ext_dir / "custom-rows.safetensors"

    # Spy on convert() to prove preflight/dry-run/rejection NEVER reach the writer.
    convert_calls: list[tuple[Path, Path]] = []
    real_convert = ngram_row_layout.convert

    def _guard_convert(source: Path, output: Path, **kwargs):
        convert_calls.append((Path(source), Path(output)))
        return real_convert(source, output, **kwargs)

    monkeypatch.setattr(ngram_row_layout, "convert", _guard_convert)

    # 1. File-mode --dry-run through main() NEVER calls convert() and writes nothing.
    dry_res = ngram_row_layout.main([str(src), "--out", str(ext_file), "--dry-run"])
    assert dry_res["status"] == "dry_run"
    assert dry_res["dry_run"] is True
    assert Path(dry_res["output"]) == ext_file.resolve()
    assert convert_calls == []
    assert not ext_dir.exists()
    capsys.readouterr()

    # 2. Low disk (50 GiB free) blocks file-mode --dry-run too, without calling convert().
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(100 * GIB, 50 * GIB, 50 * GIB),
    )
    blocked = ngram_row_layout.main([str(src), "--out", str(ext_file), "--dry-run"])
    assert blocked["status"] == "dry_run_blocked"
    assert blocked["sufficient_disk_space"] is False
    assert convert_calls == []
    capsys.readouterr()

    # Restore 400 GiB free for rejection & build checks.
    monkeypatch.setattr(
        shutil,
        "disk_usage",
        lambda _p: shutil._ntuple_diskusage(500 * GIB, 100 * GIB, 400 * GIB),
    )

    # 3. < 60 GiB floor is rejected consistently in both directory-mode and file-mode!
    for bad_floor in (0, 10, 59.9, -1, float("nan")):
        with pytest.raises(ValueError, match=">= 60 GiB|finite"):
            ngram_row_layout.optimize_ngram_for_model(
                model_dir, output_dir=ext_dir, dry_run=True, min_free_gib=bad_floor
            )
    with pytest.raises(ValueError, match=">= 60 GiB"):
        ngram_row_layout.main(
            [str(src), "--out", str(ext_file), "--dry-run", "--min-free-gib", "0"]
        )
    assert convert_calls == []

    # 4. Direct shard filenames are rejected in file-mode, optimize_ngram_for_model, and convert()!
    seg_dir = tmp_path / "seg-pack"
    seg_dir.mkdir()
    shard_0 = _write_header_only_ngram_safetensors(
        seg_dir / "ngram-table-shard-0000-of-0002.safetensors", num_rows=32
    )
    layer_shard = _write_header_only_ngram_safetensors(
        seg_dir / "ngram-table-layer-0-shard-0000-of-0002.safetensors", num_rows=32
    )
    multi_layer_dir = tmp_path / "multi-layer-pack"
    multi_layer_dir.mkdir()
    ml_0 = _write_header_only_ngram_safetensors(
        multi_layer_dir / "ngram-table-layer-0.safetensors", num_rows=32
    )
    _write_header_only_ngram_safetensors(
        multi_layer_dir / "ngram-table-layer-1.safetensors", num_rows=32
    )
    for bad_shard in (shard_0, layer_shard, ml_0):
        with pytest.raises(ValueError, match="Segmented n-gram shard"):
            ngram_row_layout.main(
                [str(bad_shard), "--out", str(ext_file), "--dry-run"]
            )
        with pytest.raises(ValueError, match="Segmented n-gram shard"):
            ngram_row_layout.optimize_ngram_for_model(
                bad_shard, output_path=ext_file, dry_run=True
            )
    with pytest.raises(ValueError, match="Segmented n-gram shard"):
        real_convert(shard_0, ext_file)
    assert convert_calls == []

    # 5. In-pack outputs are rejected consistently in BOTH file-mode and directory-mode!
    for bad_out in (
        model_dir / "rows.safetensors",
        model_dir / "nested" / "rows.safetensors",
        model_dir,
    ):
        with pytest.raises(ValueError, match="outside model_dir"):
            ngram_row_layout.main([str(src), "--out", str(bad_out), "--dry-run"])
    with pytest.raises(ValueError, match="outside model_dir"):
        ngram_row_layout.main([str(model_dir), "--out", str(model_dir / "rows.safetensors"), "--dry-run"])
    assert convert_calls == []

    # 6. File-mode real build writes ext_file once, reuses idempotently, and refuses clobbering unrelated files.
    built = ngram_row_layout.main([str(src), "--out", str(ext_file)])
    assert built["status"] == "optimized"
    assert Path(built["output"]) == ext_file.resolve()
    assert len(convert_calls) == 1
    capsys.readouterr()

    reused = ngram_row_layout.main([str(src), "--out", str(ext_file)])
    assert reused["status"] == "already_optimized"
    assert reused["reused"] is True
    assert len(convert_calls) == 1
    capsys.readouterr()

    unrelated = ext_dir / "unrelated.bin"
    unrelated.write_bytes(b"keep-me-intact")
    with pytest.raises(FileExistsError, match="already exists"):
        ngram_row_layout.main([str(src), "--out", str(unrelated)])
    assert unrelated.read_bytes() == b"keep-me-intact"


def test_custom_output_dir_preserves_unrelated_manifest_json_on_build_and_reuse(
    tmp_path: Path,
):
    model_dir = tmp_path / "pack-manifest"
    custom_dir = tmp_path / "custom-out"
    custom_dir.mkdir()
    _write_real_small_ngram_pack(model_dir, rows=48)

    unrelated_manifest = custom_dir / "manifest.json"
    unrelated_payload = json.dumps(
        {"repository": "example/dataset", "notes": "preserve me intact"},
        indent=2,
    )
    unrelated_manifest.write_text(unrelated_payload, encoding="utf-8")

    # Initial build writes dedicated ngram-cache-manifest.json and leaves manifest.json untouched.
    first = ngram_row_layout.optimize_ngram_for_model(model_dir, output_dir=custom_dir)
    assert first["status"] == "optimized"
    assert (custom_dir / "ngram-cache-manifest.json").is_file()
    assert unrelated_manifest.read_text(encoding="utf-8") == unrelated_payload

    # Cache reuse ALSO leaves unrelated manifest.json untouched.
    second = ngram_row_layout.optimize_ngram_for_model(model_dir, output_dir=custom_dir)
    assert second["status"] == "already_optimized"
    assert second["reused"] is True
    assert unrelated_manifest.read_text(encoding="utf-8") == unrelated_payload

    # Dedicated manifest records our cache entry cleanly.
    dedicated = json.loads((custom_dir / "ngram-cache-manifest.json").read_text(encoding="utf-8"))
    assert dedicated["format"] == ngram_row_layout.FORMAT
    assert len(dedicated["entries"]) == 1


def test_hf_snapshot_symlinks_reject_in_pack_output_and_shards(tmp_path: Path):
    blobs = tmp_path / "hub" / "blobs"
    snap = tmp_path / "hub" / "snapshots" / "rev1"
    blobs.mkdir(parents=True)
    snap.mkdir(parents=True)
    ext_cache = tmp_path / "ext-cache"
    ext_cache.mkdir()

    # Build a real small table inside blobs/ with hash-only filename (no .safetensors shard name).
    tmp_src_dir = tmp_path / "src-build"
    built_src, _ = _write_real_small_ngram_pack(tmp_src_dir, rows=48)
    blob_planar = blobs / "deadbeef0001"
    blob_shard = blobs / "deadbeef0002"
    blob_planar.write_bytes(built_src.read_bytes())
    blob_shard.write_bytes(built_src.read_bytes())

    link_planar = snap / "ngram-table.safetensors"
    link_planar.symlink_to(blob_planar)
    link_shard = snap / "ngram-table-shard-00001-of-00002.safetensors"
    link_shard.symlink_to(blob_shard)

    # 1. Symlinked planar table must reject output inside snapshot dir AND inside blobs dir (even on dry-run).
    with pytest.raises(ValueError, match="outside model_dir"):
        ngram_row_layout.optimize_ngram_for_model(
            link_planar, output_dir=snap, dry_run=True
        )
    with pytest.raises(ValueError, match="outside model_dir"):
        ngram_row_layout.optimize_ngram_for_model(
            link_planar, output_dir=blobs, dry_run=True
        )

    # 2. Symlinked shard pointing to opaque blob must still be rejected as segmented (both optimizer & direct convert).
    with pytest.raises(ValueError, match="Segmented"):
        ngram_row_layout.optimize_ngram_for_model(
            link_shard, output_dir=ext_cache, dry_run=True
        )
    with pytest.raises(ValueError, match="Segmented"):
        ngram_row_layout.convert(link_shard, ext_cache / "out.safetensors")

    # 3. External output for symlinked planar table succeeds cleanly using resolved blob identity.
    res = ngram_row_layout.optimize_ngram_for_model(
        link_planar, output_dir=ext_cache, dry_run=False
    )
    assert res["status"] == "optimized"
    assert Path(res["output"]).parent.resolve() == ext_cache.resolve()
