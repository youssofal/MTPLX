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
    monkeypatch.setenv(ngram_row_layout.NGRAM_CACHE_DIR_ENV, str(tmp_path / "isolated-cache"))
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

    # G3-gated default (allow_scoped_auto_unpin=False): stays pinned ON until Stage G3 passes,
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

    # Activated scoped auto-unpin (allow_scoped_auto_unpin=True): unpins at ALL 3 limits (90/96/112)!
    unpinned = prg.resolve_ple_pin_policy(
        total_ram_bytes=128 * GIB,
        model_weights_bytes=weights_bytes,
        ngram_path=fn_path,
        allow_scoped_auto_unpin=True,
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
    assert dec.prewarm_tightened is False
    assert dec.prewarm_cap_bytes == prg.PLE_PREWARM_CAP_UNBOUNDED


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
    assert dec.prewarm_tightened is False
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
    assert below.prewarm_cap_bytes == prg.PLE_PREWARM_CAP_UNBOUNDED

    at_boundary = prg.resolve_ple_pin_policy(
        total_ram_bytes=ram,
        model_weights_bytes=exact_threshold - meta_b,
        ngram_path=q_path,
    )
    assert at_boundary.prewarm_tightened is True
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
        allow_scoped_auto_unpin=True,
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
        model_dir, output_dir=cache_dir, dry_run=True, min_free_gib=0
    )
    assert plan["status"] == "dry_run"
    assert plan["dry_run"] is True
    assert plan["sufficient_disk_space"] is True
    assert not cache_dir.exists()

    # Real conversion with progress callback.
    progress_calls: list[tuple[int, int]] = []
    receipt = ngram_row_layout.optimize_ngram_for_model(
        model_dir,
        output_dir=cache_dir,
        dry_run=False,
        min_free_gib=0,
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
        model_dir, output_dir=cache_dir, min_free_gib=0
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
    assert dec.interleaved_path == out_path.resolve()


def test_stale_and_truncated_interleaved_cache_visibly_warn_and_bypass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    model_dir = tmp_path / "model-bypass"
    cache_dir = tmp_path / "cache-bypass"
    src, _ = _write_real_small_ngram_pack(model_dir, rows=48)

    receipt = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir, min_free_gib=0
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
    assert dec_stale.interleaved_path is None
    assert "WARNING: bypassing invalid interleaved n-gram cache" in err_stale
    assert "stale" in err_stale

    # Re-running optimize_ngram_for_model atomically replaces the stale artifact.
    rebuilt = ngram_row_layout.optimize_ngram_for_model(
        model_dir, output_dir=cache_dir, min_free_gib=0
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
        model_dir, output_dir=cache_dir, min_free_gib=0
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
