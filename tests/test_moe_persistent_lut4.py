# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only offline compiler / AIR / structural tests + GPU parity tests for OPT-C1-MOE-1D.

Run pure-CPU checks safely beside live GPU jobs:
  nice -n 10 pytest -q -rs -m "not gpu" tests/test_moe_persistent_lut4.py

Run full CPU + GPU parity/determinism/watchdog-safety/ReplaySite suite:
  pytest -q -rs -m "" tests/test_moe_persistent_lut4.py
"""

from __future__ import annotations

import base64
import logging
import math
import os
from pathlib import Path
import re
import subprocess
import time
from types import SimpleNamespace
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as _mgv
from mtplx.kernels import moe_persistent_m27 as _m27
from mtplx.kernels.nax_verify_qmm import smode_nax_verify_scope

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PERSISTENT_PATH = _REPO_ROOT / "mtplx" / "kernels" / "moe_persistent_m27.py"
_GROUPED_PATH = _REPO_ROOT / "mtplx" / "kernels" / "moe_grouped_verify.py"
_THIS_PATH = Path(__file__).resolve()

# Obfuscated disallowed external engine identifiers for clean-room scan (zero literals here).
_DISALLOWED_B64 = (
    "dXp1",
    "c3BsYXNo",
    "bWx4LXNlcnZl",
    "bWx4X3NlcnZl",
    "b21seA==",
    "bWx4ZmFzdA==",
)


def _compile_metal(source: str, std: str) -> tuple[int, str]:
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "metal",
            "-c",
            "-",
            "-o",
            "/dev/null",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _emit_metal_air(source: str, std: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-S",
            "-emit-llvm",
            "-x",
            "metal",
            "-",
            "-o",
            "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr.strip()


# ---------------------------------------------------------------------------
# Pure-CPU offline compiler, AIR, memory layout, forward-progress & wiring tests
# ---------------------------------------------------------------------------


def test_offline_metal4_compile_full_matrix() -> None:
    """Compile all 40 core variants: (bf16, fp16) x (g32, g64) x (lut4_down, aff8_down) x M in {4,6,8,12,16}."""

    compiled = 0
    for dt in (mx.bfloat16, mx.float16):
        for gs in (32, 64):
            for dm, db, dg in (("lut4_lm", 4, gs), ("affine", 8, 64)):
                for m in (4, 6, 8, 12, 16):
                    tu = _m27.persistent_lut4_standalone_metal(
                        rows=m,
                        hidden=2048,
                        inter=512,
                        num_experts=256,
                        top_k=8,
                        dtype=dt,
                        routed_mode="lut4_lm",
                        routed_bits=4,
                        routed_group=gs,
                        down_mode=dm,
                        down_bits=db,
                        down_group=dg,
                        routed_h32=True,
                        routed_down_h32=(dm == "lut4_lm"),
                        has_gu_signs=True,
                        has_dn_signs=(dm == "lut4_lm"),
                        gu_scale_dtype=mx.float16,
                        dn_scale_dtype=(mx.float16 if dm == "lut4_lm" else dt),
                        shared_bits=4 if m >= 6 else 8,
                        shared_group=64,
                        router_bits=8,
                        router_group=64,
                        shared_gate_bits=8,
                        shared_gate_group=64,
                        has_shared=True,
                        has_residual=True,
                        stream_hint=True,
                    )
                    rc, err = _compile_metal(tu, "metal4.0")
                    assert rc == 0, f"metal4.0 failed dt={dt} gs={gs} dm={dm} M={m}:\n{err}"
                    compiled += 1
    assert compiled == 40


def test_offline_metal4_edge_variants_and_metal41() -> None:
    """Compile M=2/3, no-shared, no-residual, no-h32, reverse mixed, Flash-Next, small H=64, and metal4.1."""

    edge_cases: list[tuple[str, str, dict[str, Any]]] = [
        ("m2_bf16", "metal4.0", dict(rows=2, dtype=mx.bfloat16, routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32)),
        ("m3_fp16", "metal4.0", dict(rows=3, dtype=mx.float16, routed_group=64, down_mode="affine", down_bits=8, down_group=64)),
        ("no_shared_no_res", "metal4.0", dict(rows=8, dtype=mx.bfloat16, has_shared=False, has_residual=False, norm_topk=False)),
        ("no_h32_bf16", "metal4.0", dict(rows=8, dtype=mx.bfloat16, routed_h32=False, routed_down_h32=False, has_gu_signs=False, has_dn_signs=False)),
        ("no_h32_fp16", "metal4.0", dict(rows=8, dtype=mx.float16, routed_h32=False, routed_down_h32=False, has_gu_signs=False, has_dn_signs=False)),
        ("no_signs_h32", "metal4.0", dict(rows=6, dtype=mx.bfloat16, routed_h32=True, routed_down_h32=True, has_gu_signs=False, has_dn_signs=False)),
        ("aff4_gu_lut4_dn", "metal4.0", dict(rows=8, dtype=mx.float16, routed_mode="affine", routed_bits=4, routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32, routed_h32=False, routed_down_h32=True)),
        ("bf16_scales", "metal4.0", dict(rows=8, dtype=mx.bfloat16, gu_scale_dtype=mx.bfloat16, dn_scale_dtype=mx.bfloat16)),
        ("router_q4_g32", "metal4.0", dict(rows=8, dtype=mx.bfloat16, router_bits=4, router_group=32, shared_bits=4, shared_group=32, shared_gate_bits=4, shared_gate_group=32)),
        ("flash_next_e512", "metal4.0", dict(rows=8, hidden=2560, inter=640, shared_inter=640, num_experts=512, top_k=10, dtype=mx.bfloat16)),
        ("small_h64_e32", "metal4.0", dict(rows=4, hidden=64, inter=64, shared_inter=64, num_experts=32, top_k=4, dtype=mx.bfloat16)),
        ("small_h192_e64", "metal4.0", dict(rows=12, hidden=192, inter=128, shared_inter=64, num_experts=64, top_k=4, dtype=mx.float16)),
        ("zero_idle_spins", "metal4.0", dict(rows=8, dtype=mx.bfloat16, max_idle_spins=0, stream_hint=False)),
        ("metal41_bf16_lm4", "metal4.1", dict(rows=8, dtype=mx.bfloat16, routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32, gu_scale_dtype=mx.float16, dn_scale_dtype=mx.float16)),
        ("metal41_fp16_mix8", "metal4.1", dict(rows=16, dtype=mx.float16, routed_group=64, down_mode="affine", down_bits=8, down_group=64)),
    ]
    for label, std, kwargs in edge_cases:
        tu = _m27.persistent_lut4_standalone_metal(**kwargs)
        rc, err = _compile_metal(tu, std)
        assert rc == 0, f"{label} ({std}) failed:\n{err}"


def test_offline_metal32_portable_compile_matrix() -> None:
    """Compile non-NAX portable fallback across (bf16, fp16) x (g32, g64) x (lut4_down, aff8_down)."""

    for dt in (mx.bfloat16, mx.float16):
        for gs in (32, 64):
            for dm, db, dg in (("lut4_lm", 4, gs), ("affine", 8, 64)):
                tu = _m27.persistent_lut4_standalone_metal(
                    rows=8,
                    hidden=2048,
                    inter=512,
                    num_experts=256,
                    top_k=8,
                    dtype=dt,
                    routed_group=gs,
                    down_mode=dm,
                    down_bits=db,
                    down_group=dg,
                    routed_h32=True,
                    routed_down_h32=(dm == "lut4_lm"),
                    gu_scale_dtype=mx.float16,
                    dn_scale_dtype=(mx.float16 if dm == "lut4_lm" else dt),
                )
                rc, err = _compile_metal(tu, "metal3.2")
                assert rc == 0, f"metal3.2 failed dt={dt} gs={gs} dm={dm}:\n{err}"


def test_air_readonly_input_guarantees_and_nontemporal_hints() -> None:
    """Verify every input buffer emits air.read, only packed_out emits air.read_write, and stream hints work."""

    for stream_hint in (True, False):
        tu = _m27.persistent_lut4_standalone_metal(
            rows=8,
            hidden=2048,
            inter=512,
            num_experts=256,
            top_k=8,
            dtype=mx.bfloat16,
            routed_group=32,
            down_mode="affine",
            down_bits=8,
            down_group=64,
            routed_h32=True,
            routed_down_h32=False,
            has_gu_signs=True,
            has_dn_signs=False,
            gu_scale_dtype=mx.float16,
            dn_scale_dtype=mx.bfloat16,
            has_shared=True,
            has_residual=True,
            stream_hint=stream_hint,
        )
        rc, air, err = _emit_metal_air(tu, "metal4.0")
        assert rc == 0, f"AIR emit failed (stream_hint={stream_hint}):\n{err}"

        buf_lines = [ln for ln in air.splitlines() if '!"air.buffer"' in ln]
        assert len(buf_lines) == 22, f"expected 22 buffer bindings, got {len(buf_lines)}"
        for ln in buf_lines:
            name_m = re.search(r'!"air\.arg_name",\s*!"([^"]+)"', ln)
            assert name_m is not None, ln
            arg_name = name_m.group(1)
            if arg_name == "packed_out":
                assert '!"air.read_write"' in ln, f"packed_out must be air.read_write: {ln}"
            else:
                assert '!"air.read"' in ln, f"input {arg_name} must be air.read: {ln}"
                assert '!"air.read_write"' not in ln and '!"air.write"' not in ln, ln

        nt_count = air.count("!nontemporal")
        if stream_hint:
            assert nt_count >= 8, f"expected >= 8 !nontemporal loads, got {nt_count}"
        else:
            assert nt_count == 0, f"expected 0 !nontemporal loads when disabled, got {nt_count}"

    # Verify zero const_cast writes in generated source (only read-only tensor<device T> ctor args).
    tu_ro = _m27.persistent_lut4_standalone_metal(rows=8, dtype=mx.bfloat16, routed_h32=False)
    for m_cc in re.finditer(r"const_cast<[^>]+>\(([^)]+)\)", tu_ro):
        assert m_cc.group(1).strip() == "flat_x", f"unexpected const_cast target: {m_cc.group(0)}"


def test_threadgroup_memory_thread_cap_and_buffer_slot_limits() -> None:
    """Enforce M1 <= 704 threads/TG, Apple <= 32 KiB TG SRAM (<= 18 KiB cap), and <= 31 buffer slots."""

    assert _m27.PERSISTENT_LUT4_THREADS == 128
    assert _m27.PERSISTENT_LUT4_THREADS <= 704
    for metal4 in (True, False):
        for has_lut4 in (True, False):
            tg_b = _m27.persistent_lut4_tg_memory_bytes(metal4=metal4, has_lut4=has_lut4)
            assert tg_b <= _m27.PERSISTENT_LUT4_MAX_TG_BYTES <= 32 * 1024
    assert _m27.persistent_lut4_tg_memory_bytes(metal4=True, has_lut4=True) == 9232
    assert _m27.persistent_lut4_tg_memory_bytes(metal4=False, has_lut4=True) == 6048

    # Worst-case buffer slot count across all flag combos <= 31 (Metal & ReplaySite kMaxSlots).
    for rm in ("lut4_lm", "affine"):
        for dm in ("lut4_lm", "affine"):
            if rm != "lut4_lm" and dm != "lut4_lm":
                continue
            in_n, out_n = _m27._plut_buffer_names(
                routed_mode=rm,
                down_mode=dm,
                has_gu_signs=(rm == "lut4_lm"),
                has_dn_signs=(dm == "lut4_lm"),
                has_shared=True,
                has_residual=True,
            )
            assert len(in_n) + len(out_n) <= 23 <= 31
            assert out_n == ["packed_out"]


def test_packed_layout_alignment_and_disjointness() -> None:
    """Verify every section inside packed_out is 128 B-aligned, non-overlapping, and uint32-sized."""

    for m in (2, 4, 6, 8, 12, 16):
        for tk in (1, 4, 8, 10, 16):
            if m * tk > 256:
                continue
            for has_shared in (False, True):
                for has_res in (False, True):
                    for need_xrot in (False, True):
                        lay = _m27.persistent_lut4_layout(
                            m, 2048, 512, 256, tk,
                            shared_inter=512 if has_shared else 0,
                            has_shared=has_shared,
                            has_residual=has_res,
                            hc_count=4,
                            need_xrot=need_xrot,
                        )
                        assert lay.out_off == 0
                        assert lay.out_u32 * 4 == lay.out_bytes
                        assert lay.total_u32 * 4 == lay.total_bytes
                        assert lay.total_bytes % 128 == 0
                        pairs = m * tk
                        dn_tiles = 2048 // 64
                        hc = 4 if has_res else 1
                        spans = [
                            ("out", lay.out_off, m * hc * 2048 * 2),
                            ("sync", lay.sync_off, (12 + 8) * 64),
                            ("gu_done", lay.gu_done_off, pairs * 4),
                            ("dn_cursor", lay.dn_cursor_off, pairs * 4),
                            ("col_done", lay.col_done_off, dn_tiles * 4),
                            ("logits", lay.logits_off, m * 256 * 2),
                            ("shared_logits", lay.shared_logits_off, m * 2 if has_shared else 16),
                            ("shared_factor", lay.shared_factor_off, m * 2 if has_shared else 16),
                            ("route_scores", lay.route_scores_off, pairs * 2),
                            ("expert_ids", lay.expert_ids_off, pairs * 4),
                            ("unique_experts", lay.unique_experts_off, pairs * 4),
                            ("pair_offsets", lay.pair_offsets_off, (pairs + 1) * 4),
                            ("pair_indices", lay.pair_indices_off, pairs * 4),
                            ("x_rot", lay.x_rot_off, m * 2048 * 2 if need_xrot else 16),
                            ("shared_h", lay.shared_h_off, m * 512 * 2 if has_shared else 16),
                            ("shared_y", lay.shared_y_off, m * 2048 * 2 if has_shared else 16),
                            ("h_grouped", lay.h_grouped_off, pairs * 512 * 2),
                            ("slot_buf", lay.slot_buf_off, dn_tiles * pairs * 64 * 4),
                        ]
                        prev_end = 0
                        for name, off, sz in spans:
                            assert off % 128 == 0, f"{name} offset {off} not 128B aligned"
                            assert off >= prev_end, f"{name} overlaps previous span ({off} < {prev_end})"
                            prev_end = off + sz
                        assert prev_end <= lay.total_bytes


def test_forward_progress_structural_invariants() -> None:
    """Assert zero unbounded cross-TG busy-spin loops and required acquire/release guards."""

    tu = _m27.persistent_lut4_standalone_metal(rows=8, dtype=mx.bfloat16)
    # No legacy grid barrier or per-group spin-wait helpers.
    assert "mtplx_grid_barrier" not in tu
    assert "mtplx_simd_wait_group" not in tu
    # Only while loop permitted is `while (bits != 0u)` clearing set bits via `bits &= (bits - 1u)`.
    whiles = re.findall(r"\bwhile\s*\([^)]*\)", tu)
    assert whiles == ["while (bits != 0u)"], f"unexpected while loop(s): {whiles}"
    # Bounded idle poll exits via TASK_EXIT.
    assert "for (uint32_t sp = 0u; sp <= MAX_IDLE_SPINS; ++sp)" in tu
    assert "if (kind == TASK_EXIT)" in tu
    # Shared-down combine early-fire guard (done >= 2u && gu_ready != 0u).
    assert "(done >= 2u)" in tu
    assert "mtplx_p_atomic_load_acq(&sync->gu_ready.value) != 0u" in tu
    # Apple11 guard around yield_simdgroup.
    assert "__metal_supports_family(1011)" in tu
    # Device-scope release/acquire primitives present.
    assert "thread_scope_device" in tu
    assert "mtplx_p_atomic_or_rel(&sync->dn_ready_mask" in tu


def test_gate_contracts_and_grouped_verify_wiring(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify S-Mode-only Apple10+ gate (B1), kill switch, fail-closed verdict, and loud declines (B3)."""

    monkeypatch.delenv(_m27.PERSISTENT_LUT4_ENV, raising=False)
    monkeypatch.delenv(_m27.PERSISTENT_LUT4_FORCE_M26_SYNC_ENV, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    _m27.reset_lut4_decline_counters()

    # B1: Lossless (outside smode_nax_verify_scope) stays strictly OFF on exact fused path.
    with smode_nax_verify_scope(False):
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=80) is False
        assert _m27.persistent_lut4_available(
            2048, 512, 256, 8, rows=8, nax_ok=True, metal_ok=True, gpu_cores=80
        ) is False
        # Core-count gate (Law 2c): default OFF on <=64 cores, default ON on >=65 cores.
        assert _m27.persistent_lut4_enabled(smode=True, nax_ok=True, metal_ok=True, gpu_cores=40) is False
        assert _m27.persistent_lut4_enabled(smode=True, nax_ok=True, metal_ok=True, gpu_cores=64) is False
        assert _m27.persistent_lut4_enabled(smode=True, nax_ok=True, metal_ok=True, gpu_cores=65) is True
        # Explicit smode=True (used by install() probe) allows checking hardware + kill switch.
        assert _m27.persistent_lut4_enabled(smode=True, nax_ok=True, metal_ok=True, gpu_cores=80) is True
        assert _m27.persistent_lut4_enabled(smode=True, nax_ok=False, metal_ok=True, gpu_cores=80) is False
        assert _m27.persistent_lut4_enabled(smode=True, nax_ok=True, metal_ok=False, gpu_cores=80) is False
        # Explicit override=1 stays OFF in Lossless outside smode scope.
        monkeypatch.setenv(_m27.PERSISTENT_LUT4_ENV, "1")
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=40) is False
        assert _m27.persistent_lut4_enabled(smode=True, nax_ok=True, metal_ok=True, gpu_cores=40) is True
        monkeypatch.delenv(_m27.PERSISTENT_LUT4_ENV, raising=False)

    # Active S-Mode turns the gate ON for >=65 cores (or explicit =1 override), unless kill-switched.
    with smode_nax_verify_scope(True):
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=40) is False
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=64) is False
        assert _m27.persistent_lut4_available(
            2048, 512, 256, 8, rows=8, nax_ok=True, metal_ok=True, gpu_cores=40
        ) is False
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=65) is True
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=80) is True
        assert _m27.persistent_lut4_enabled(nax_ok=False, metal_ok=True, gpu_cores=80) is False
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=False, gpu_cores=80) is False
        monkeypatch.setenv(_m27.PERSISTENT_LUT4_ENV, "1")
        assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=40) is True
        assert _m27.persistent_lut4_enabled(nax_ok=False, metal_ok=True, gpu_cores=40) is False
        for falsy in ("0", "off", "false", "no", "disabled"):
            monkeypatch.setenv(_m27.PERSISTENT_LUT4_ENV, falsy)
            assert _m27.persistent_lut4_enabled(nax_ok=True, metal_ok=True, gpu_cores=80) is False
            assert _m27.persistent_lut4_enabled(smode=True, nax_ok=True, metal_ok=True, gpu_cores=80) is False
        monkeypatch.delenv(_m27.PERSISTENT_LUT4_ENV, raising=False)

        # Supports g32 and g64 lut4_lm, mixed aff8 down, M=2..16 (incl. odd), FP16 scales on BF16.
        for dt in (mx.bfloat16, mx.float16):
            for gs in (32, 64):
                for m in range(2, 17):
                    assert _m27.persistent_lut4_available(
                        2048, 512, 256, 8, rows=m,
                        routed_mode="lut4_lm", routed_bits=4, routed_group=gs,
                        down_mode="lut4_lm", down_bits=4, down_group=gs,
                        dtype=dt, gu_scale_dtype=mx.float16, dn_scale_dtype=mx.float16,
                        nax_ok=True, metal_ok=True, gpu_cores=80,
                    ) is True
                    assert _m27.persistent_lut4_available(
                        2048, 512, 256, 8, rows=m,
                        routed_mode="lut4_lm", routed_bits=4, routed_group=gs,
                        down_mode="affine", down_bits=8, down_group=64,
                        routed_down_h32=False,
                        dtype=dt, gu_scale_dtype=mx.float16, dn_scale_dtype=dt,
                        nax_ok=True, metal_ok=True, gpu_cores=80,
                    ) is True

    # Rejects M=1, M=17, pure affine (legacy lane), and BF16 8b GU + 4b DN with explicit reasons.
    assert _m27.persistent_lut4_decline_reason(2048, 512, 256, 8, rows=1) == "rows_out_of_range"
    assert _m27.persistent_lut4_decline_reason(2048, 512, 256, 8, rows=17) == "rows_out_of_range"
    assert _m27.persistent_lut4_decline_reason(
        2048, 512, 256, 8, rows=8, routed_mode="affine", down_mode="affine", routed_h32=False
    ) == "no_lut4_branch"
    assert _m27.persistent_lut4_decline_reason(
        2048, 512, 256, 8, rows=8,
        routed_mode="affine", routed_bits=8, routed_group=64,
        down_mode="lut4_lm", down_bits=4, down_group=32,
        routed_h32=False, routed_down_h32=True, dtype=mx.bfloat16,
    ) == "bf16_mixed_8b_gu_4b_dn"
    assert _m27.lut4_decline_counters() == {}
    assert _m27.persistent_lut4_supported(
        2048, 512, 256, 8, rows=8,
        routed_mode="affine", routed_bits=8, routed_group=64,
        down_mode="lut4_lm", down_bits=4, down_group=32,
        routed_h32=False, routed_down_h32=True, dtype=mx.bfloat16,
        record_decline=True,
    ) is False
    assert _m27.lut4_decline_counters() == {"bf16_mixed_8b_gu_4b_dn": 1}
    _m27.reset_lut4_decline_counters()

    # Legacy affine M27 gate stays strictly default-OFF and fail-closed.
    monkeypatch.delenv(_m27.PERSISTENT_ENV, raising=False)
    assert _m27.persistent_moe_enabled() is False
    assert _m27.pipeline_forward_progress_verified() is False

    # Pure-CPU stub verifying moe_grouped_verify.forward B1 (S-Mode gate) + B3 (decline counters).
    class _StubArr:
        def __init__(self, shape: tuple[int, ...], dtype: Any) -> None:
            self.shape = shape
            self.dtype = dtype
            self.size = math.prod(shape)

        def reshape(self, *shape: int) -> "_StubArr":
            return _StubArr(shape, self.dtype)

    x_stub = _StubArr((1, 8, 2048), mx.bfloat16)
    h_stub = _StubArr((1, 8, 8192), mx.bfloat16)
    i_stub = _StubArr((1, 8, 4), mx.bfloat16)
    w_stub = _StubArr((1,), mx.uint32)
    s_f16 = _StubArr((1,), mx.float16)
    s_bf = _StubArr((1,), mx.bfloat16)
    sg_i8 = _StubArr((2048,), mx.int8)
    dn_i8 = _StubArr((512,), mx.int8)

    def _make_stub_blk(
        *,
        verdict: Any = True,
        has_shared: bool = True,
        routed_mode: str = "lut4_lm",
        routed_bits: int = 4,
        routed_group: int = 32,
        routed_h32: bool = True,
        hidden: int = 2048,
    ) -> Any:
        sh = SimpleNamespace(
            gu_weight=w_stub, gu_scales=s_bf, gu_biases=s_bf,
            down_proj=SimpleNamespace(weight=w_stub, scales=s_bf, biases=s_bf),
        )
        ns = SimpleNamespace(
            gate=SimpleNamespace(weight=w_stub, scales=s_bf, biases=s_bf),
            shared_expert_gate=SimpleNamespace(weight=w_stub, scales=s_bf, biases=s_bf),
            shared_expert=sh,
            switch_mlp=SimpleNamespace(
                gu_hadamard_in_signs=sg_i8,
                down_proj=SimpleNamespace(hadamard_in_signs=dn_i8),
            ),
            _mtplx_moe_grouped_geom=_mgv.GroupedMoeGeometry(
                hidden=hidden, num_experts=256, top_k=8, inter=512, shared_inter=512, hc_count=4, norm_topk_prob=True
            ),
            _mtplx_moe_grouped_packing=_mgv.GroupedMoePacking(
                routed_bits=routed_bits, routed_group=routed_group, shared_bits=8, shared_group=64,
                router_bits=8, router_group=64, shared_gate_bits=8, shared_gate_group=64,
                has_shared=has_shared, routed_mode=routed_mode, routed_down_mode="lut4_lm",
                routed_down_bits=4, routed_down_group=32,
                routed_h32=routed_h32, routed_down_h32=True,
            ),
        )
        if verdict is not ...:
            ns._mtplx_moe_persistent_lut4_ok = verdict
        return ns

    sentinel = _StubArr((1, 8, 8192), mx.bfloat16)
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(_mgv, "_tables_for_context", lambda dt, ctx: (s_bf, s_bf))
    monkeypatch.setattr(_mgv, "_cached_routed_views", lambda b, use_one_expert_view=True: ((w_stub, s_f16, None), (w_stub, s_f16, None)))
    monkeypatch.setattr(nax_detect, "gpu_family_fallback_forced", lambda: False)
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)
    monkeypatch.setattr(_mgv, "route_logits", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fell_through")))
    monkeypatch.setattr(_mgv, "_staged_nax", lambda: SimpleNamespace(min_rows=lambda: 99))
    monkeypatch.setattr(_m27, "forward_lut4_tensors", lambda *a, **kw: (captured.append(kw), sentinel)[1])

    blk = _make_stub_blk(verdict=True)
    # 40-core single-die host: active S-Mode stays default OFF with ZERO declines; =1 overrides.
    monkeypatch.setattr(_m27, "gpu_core_count", lambda: 40)
    with smode_nax_verify_scope(True), launch_cuts.capture_forward() as routes_40c:
        with pytest.raises(RuntimeError, match="fell_through"):
            _mgv.forward(blk, x_stub, h_stub, i_stub, down_mode="auto")
    assert len(captured) == 0
    assert "moe_persistent_lut4" not in routes_40c.used
    assert routes_40c.refused == set()
    assert _m27.lut4_decline_counters() == {}
    monkeypatch.setenv(_m27.PERSISTENT_LUT4_ENV, "1")
    with smode_nax_verify_scope(True), launch_cuts.capture_forward() as routes_40c_ovr:
        assert _mgv.forward(blk, x_stub, h_stub, i_stub, down_mode="auto") is sentinel
    assert "moe_persistent_lut4" in routes_40c_ovr.used
    captured.clear()
    monkeypatch.delenv(_m27.PERSISTENT_LUT4_ENV, raising=False)

    # 80-core dual-die host: Lossless stays OFF, active S-Mode engages by default.
    monkeypatch.setattr(_m27, "gpu_core_count", lambda: 80)
    # Lossless (default): skips persistent_lut4 cleanly with ZERO declines.
    with smode_nax_verify_scope(False), launch_cuts.capture_forward() as routes_ll:
        with pytest.raises(RuntimeError, match="fell_through"):
            _mgv.forward(blk, x_stub, h_stub, i_stub, down_mode="auto")
    assert len(captured) == 0
    assert "moe_persistent_lut4" not in routes_ll.used
    assert routes_ll.refused == set()
    assert _m27.lut4_decline_counters() == {}

    # Active S-Mode with passing verdict: engages persistent_lut4 with zero declines.
    with smode_nax_verify_scope(True), launch_cuts.capture_forward() as routes_sm:
        got = _mgv.forward(blk, x_stub, h_stub, i_stub, down_mode="auto")
    assert got is sentinel
    assert len(captured) == 1
    assert captured[0]["routed_mode"] == "lut4_lm"
    assert captured[0]["down_mode"] == "lut4_lm"
    assert captured[0]["gu_signs"] is sg_i8
    assert captured[0]["dn_signs"] is dn_i8
    assert "moe_persistent_lut4" in routes_sm.used
    assert _m27.lut4_decline_counters() == {}

    # force_persistent_lut4=True (used by install() probe) works outside S-Mode without shared swap.
    with smode_nax_verify_scope(False), launch_cuts.capture_forward() as routes_fp:
        got_fp = _mgv.forward(
            _make_stub_blk(verdict=False), x_stub, h_stub, i_stub,
            down_mode="auto", force_persistent_lut4=True,
        )
    assert got_fp is sentinel
    assert "moe_persistent_lut4" in routes_fp.used
    assert len(captured) == 2

    # Active S-Mode declines are loud (counter + launch_cuts.declined + warning log).
    with caplog.at_level(logging.WARNING, logger=_m27.__name__), smode_nax_verify_scope(True):
        for label, bad_blk, bad_x, expected_reason in (
            ("verdict_false", _make_stub_blk(verdict=False), x_stub, "install_verdict_not_ok"),
            ("verdict_missing", _make_stub_blk(verdict=...), x_stub, "install_verdict_not_ok"),
            ("unfused_shared", _make_stub_blk(verdict=True, has_shared=False), x_stub, "unfused_shared_expert"),
            (
                "mixed_bf16_8_4",
                _make_stub_blk(verdict=False, routed_mode="affine", routed_bits=8, routed_group=64, routed_h32=False),
                x_stub,
                "bf16_mixed_8b_gu_4b_dn",
            ),
            ("rows_17", _make_stub_blk(verdict=True), _StubArr((1, 17, 2048), mx.bfloat16), "rows_out_of_range"),
        ):
            with launch_cuts.capture_forward() as r_bad:
                with pytest.raises(RuntimeError, match="fell_through"):
                    _mgv.forward(bad_blk, bad_x, h_stub, i_stub, down_mode="auto")
            assert (_mgv.CUT, f"moe_persistent_lut4:{expected_reason}") in r_bad.refused, label
    counts = _m27.lut4_decline_counters()
    assert counts == {
        "install_verdict_not_ok": 2,
        "unfused_shared_expert": 1,
        "bf16_mixed_8b_gu_4b_dn": 1,
        "rows_out_of_range": 1,
    }, counts
    assert any("moe_persistent_lut4 declined" in rec.message for rec in caplog.records)

    # Single-row AR decode (M=1) and kill switch do NOT increment declines.
    _m27.reset_lut4_decline_counters()
    with smode_nax_verify_scope(True):
        with pytest.raises(RuntimeError, match="fell_through"):
            _mgv.forward(blk, _StubArr((1, 1, 2048), mx.bfloat16), h_stub, i_stub, down_mode="auto")
        monkeypatch.setenv(_m27.PERSISTENT_LUT4_ENV, "0")
        with pytest.raises(RuntimeError, match="fell_through"):
            _mgv.forward(_make_stub_blk(verdict=False), x_stub, h_stub, i_stub, down_mode="auto")
    assert _m27.lut4_decline_counters() == {}
    assert len(captured) == 2


def test_force_m26_sync_override_air_and_odd_widths_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify B2 force_m26_sync override emits Metal 4.0 fence/atomic AIR under Metal 4.1 + odd widths compile."""

    monkeypatch.delenv(_m27.PERSISTENT_LUT4_FORCE_M26_SYNC_ENV, raising=False)
    assert _m27.persistent_lut4_force_m26_sync() is False
    for truthy in ("1", "on", "true", "yes", "enabled"):
        monkeypatch.setenv(_m27.PERSISTENT_LUT4_FORCE_M26_SYNC_ENV, truthy)
        assert _m27.persistent_lut4_force_m26_sync() is True
    for falsy in ("", "0", "off", "false", "no"):
        monkeypatch.setenv(_m27.PERSISTENT_LUT4_FORCE_M26_SYNC_ENV, falsy)
        assert _m27.persistent_lut4_force_m26_sync() is False

    # Compare AIR call sites: metal4.1 + force_m26_sync=True must match metal4.0 sync primitive counts.
    tu_m40 = _m27.persistent_lut4_standalone_metal(rows=8, dtype=mx.bfloat16, force_m26_sync=False)
    tu_m41_def = _m27.persistent_lut4_standalone_metal(rows=8, dtype=mx.bfloat16, force_m26_sync=False)
    tu_m41_forced = _m27.persistent_lut4_standalone_metal(rows=8, dtype=mx.bfloat16, force_m26_sync=True)
    assert "#if !1 && defined(__HAVE_PARTIAL_ORDER_ATOMIC__)" in tu_m41_forced
    assert "#if !0 && defined(__HAVE_PARTIAL_ORDER_ATOMIC__)" in tu_m41_def

    def _count_air_calls(air: str, prefix: str) -> int:
        return sum(1 for ln in air.splitlines() if "call " in ln and f"@{prefix}" in ln)

    rc40, air40, err40 = _emit_metal_air(tu_m40, "metal4.0")
    rc41d, air41d, err41d = _emit_metal_air(tu_m41_def, "metal4.1")
    rc41f, air41f, err41f = _emit_metal_air(tu_m41_forced, "metal4.1")
    assert rc40 == 0, err40
    assert rc41d == 0, err41d
    assert rc41f == 0, err41f

    fences_40 = _count_air_calls(air40, "air.atomic.fence")
    fences_41d = _count_air_calls(air41d, "air.atomic.fence")
    fences_41f = _count_air_calls(air41f, "air.atomic.fence")
    adds_40 = _count_air_calls(air40, "air.atomic.global.add")
    adds_41f = _count_air_calls(air41f, "air.atomic.global.add")
    yields_41f = _count_air_calls(air41f, "air.yield")
    assert fences_40 >= 20, f"expected >=20 Metal 4.0 fences, got {fences_40}"
    assert fences_41d == 1, f"expected 1 Metal 4.1 default fence, got {fences_41d}"
    assert fences_41f == fences_40, f"forced m26 sync fence count {fences_41f} != metal4.0 {fences_40}"
    assert adds_41f == adds_40, f"forced m26 sync atomic add count {adds_41f} != metal4.0 {adds_40}"
    assert yields_41f == 0, f"forced m26 sync should emit 0 yields, got {yields_41f}"

    # Verify all odd production verify widths compile cleanly on 35B and Flash-Next shapes.
    for m in (3, 5, 7, 9, 11, 13, 15):
        tu_35b = _m27.persistent_lut4_standalone_metal(
            rows=m, hidden=2048, inter=512, shared_inter=512, num_experts=256, top_k=8,
            dtype=mx.bfloat16, force_m26_sync=(m % 4 == 1),
        )
        rc, err = _compile_metal(tu_35b, "metal4.1")
        assert rc == 0, f"35B M={m} failed:\n{err}"
    for m in (3, 5, 7, 9, 13, 15):
        tu_fn = _m27.persistent_lut4_standalone_metal(
            rows=m, hidden=2560, inter=640, shared_inter=640, num_experts=512, top_k=10,
            dtype=mx.float16, force_m26_sync=(m % 4 == 3),
        )
        rc, err = _compile_metal(tu_fn, "metal4.1")
        assert rc == 0, f"Flash-Next M={m} failed:\n{err}"

    # Kernel name suffix _m26sync is distinct when force_m26_sync=True.
    src_text = _PERSISTENT_PATH.read_text(encoding="utf-8")
    assert 'm26_t = "_m26sync" if force_m26_sync else ""' in src_text


def audit_persistent_lut4_sync_header(
    packed_u32: np.ndarray,
    layout: _m27.PersistentLut4Layout,
    *,
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    shared_inter: int = 0,
    has_shared: bool = True,
    need_xrot: bool = True,
) -> list[str]:
    """Validate every completion counter, mask bit, and CSR offset in ``packed_out`` (G3)."""

    issues: list[str] = []
    buf = np.asarray(packed_u32, dtype=np.uint32).reshape(-1)
    if buf.size < layout.total_u32:
        return [f"packed_out truncated: {buf.size} < {layout.total_u32}"]

    s_off = layout.sync_off // 4
    stride = _m27.CACHE_LINE_BYTES // 4  # 16 uint32 per 64 B PlutAtomicLine
    slot = lambda idx: int(buf[s_off + idx * stride])

    stage0_q = slot(0)
    rt_xr_done = slot(1)
    sgu_done = slot(2)
    gu_ready = slot(3)
    sdn_ready = slot(4)
    gu_q = slot(5)
    sdn_q = slot(6)
    num_unique = slot(7)
    valid_nu = slot(8)
    total_gu_tiles = slot(9)
    cmb_done = slot(10)
    all_done = slot(11)
    masks = [slot(12 + mw) for mw in range(_m27.PERSISTENT_LUT4_MASK_WORDS)]

    pairs = int(rows) * int(top_k)
    rt_tiles = int(num_experts) // _m27.PERSISTENT_LUT4_RT_BN
    xr_tiles = int(rows) if need_xrot else 0
    exp_rt_xr = rt_tiles + xr_tiles
    exp_sgu = (int(shared_inter) // _m27.PERSISTENT_LUT4_GU_BN) if has_shared else 0
    gu_col_tiles = int(inter) // _m27.PERSISTENT_LUT4_GU_BN
    dn_col_tiles = int(hidden) // _m27.PERSISTENT_LUT4_DN_BN

    if all_done != 1:
        issues.append(f"all_done={all_done} (expected 1)")
    if cmb_done != dn_col_tiles:
        issues.append(f"cmb_done={cmb_done} (expected {dn_col_tiles})")
    if rt_xr_done != exp_rt_xr:
        issues.append(f"rt_xr_done={rt_xr_done} (expected {exp_rt_xr})")
    if sgu_done != exp_sgu:
        issues.append(f"sgu_done={sgu_done} (expected {exp_sgu})")
    if stage0_q < exp_rt_xr + exp_sgu:
        issues.append(f"stage0_queue={stage0_q} < {exp_rt_xr + exp_sgu}")
    if gu_ready != 1:
        issues.append(f"gu_ready={gu_ready} (expected 1)")
    exp_sdn_ready = 1 if has_shared else 0
    if sdn_ready != exp_sdn_ready:
        issues.append(f"sdn_ready={sdn_ready} (expected {exp_sdn_ready})")
    if not (1 <= valid_nu <= pairs):
        issues.append(f"valid_nu={valid_nu} outside [1, {pairs}]")
        return issues
    if num_unique != valid_nu:
        issues.append(f"num_unique={num_unique} != valid_nu={valid_nu}")
    exp_tot_gu = valid_nu * gu_col_tiles
    if total_gu_tiles != exp_tot_gu:
        issues.append(f"total_gu_tiles={total_gu_tiles} (expected {exp_tot_gu})")
    if gu_q < exp_tot_gu:
        issues.append(f"gu_queue={gu_q} < {exp_tot_gu}")
    if has_shared and sdn_q < dn_col_tiles:
        issues.append(f"sdn_queue={sdn_q} < {dn_col_tiles}")
    for mw, mv in enumerate(masks):
        if mv != 0:
            issues.append(f"dn_ready_mask[{mw}]=0x{mv:08x} != 0")

    gu_done = buf[layout.gu_done_off // 4 : layout.gu_done_off // 4 + pairs]
    if not np.all(gu_done[:valid_nu] == gu_col_tiles):
        bad = np.where(gu_done[:valid_nu] != gu_col_tiles)[0][:4].tolist()
        issues.append(f"gu_done mismatch at groups {bad}: {gu_done[bad].tolist()} vs {gu_col_tiles}")
    if valid_nu < pairs and not np.all(gu_done[valid_nu:] == 0):
        issues.append("gu_done nonzero past valid_nu")

    dn_cur = buf[layout.dn_cursor_off // 4 : layout.dn_cursor_off // 4 + pairs]
    if not np.all(dn_cur[:valid_nu] >= dn_col_tiles):
        bad = np.where(dn_cur[:valid_nu] < dn_col_tiles)[0][:4].tolist()
        issues.append(f"dn_cursor short at groups {bad}: {dn_cur[bad].tolist()} < {dn_col_tiles}")
    if valid_nu < pairs and not np.all(dn_cur[valid_nu:] == 0):
        issues.append("dn_cursor nonzero past valid_nu")

    col_done = buf[layout.col_done_off // 4 : layout.col_done_off // 4 + dn_col_tiles]
    exp_col = valid_nu + (1 if has_shared else 0)
    if not np.all(col_done == exp_col):
        bad = np.where(col_done != exp_col)[0][:4].tolist()
        issues.append(f"col_done mismatch at tiles {bad}: {col_done[bad].tolist()} vs {exp_col}")

    poff = buf[layout.pair_offsets_off // 4 : layout.pair_offsets_off // 4 + valid_nu + 1]
    if int(poff[0]) != 0 or int(poff[valid_nu]) != pairs:
        issues.append(f"pair_offsets endpoints ({int(poff[0])}, {int(poff[valid_nu])}) != (0, {pairs})")
    elif np.any(poff[1:] <= poff[:-1]):
        issues.append("pair_offsets not strictly increasing")
    return issues


def test_sync_header_audit_and_stale_tile_detectors_cpu() -> None:
    """Pure-CPU proof that G3 done-flag audit catches skipped zero-fill/lost signals and bit-exact catches 1 stale slice/tile."""

    rows, h, inter, e, tk, si = 8, 256, 128, 64, 8, 128
    lay = _m27.persistent_lut4_layout(rows, h, inter, e, tk, shared_inter=si, has_shared=True, has_residual=True, hc_count=4)
    buf = np.zeros(lay.total_u32, dtype=np.uint32)
    s_off = lay.sync_off // 4
    st = _m27.CACHE_LINE_BYTES // 4
    nu = 16
    gu_ct = inter // 32
    dn_ct = h // 64
    rt_xr = (e // 16) + rows
    sgu_ct = si // 32
    buf[s_off + 0 * st] = rt_xr + sgu_ct
    buf[s_off + 1 * st] = rt_xr
    buf[s_off + 2 * st] = sgu_ct
    buf[s_off + 3 * st] = 1
    buf[s_off + 4 * st] = 1
    buf[s_off + 5 * st] = nu * gu_ct
    buf[s_off + 6 * st] = dn_ct
    buf[s_off + 7 * st] = nu
    buf[s_off + 8 * st] = nu
    buf[s_off + 9 * st] = nu * gu_ct
    buf[s_off + 10 * st] = dn_ct
    buf[s_off + 11 * st] = 1
    buf[lay.gu_done_off // 4 : lay.gu_done_off // 4 + nu] = gu_ct
    buf[lay.dn_cursor_off // 4 : lay.dn_cursor_off // 4 + nu] = dn_ct
    buf[lay.col_done_off // 4 : lay.col_done_off // 4 + dn_ct] = nu + 1
    buf[lay.pair_offsets_off // 4 : lay.pair_offsets_off // 4 + nu + 1] = np.arange(nu + 1, dtype=np.uint32) * 4

    kw = dict(rows=rows, hidden=h, inter=inter, num_experts=e, top_k=tk, shared_inter=si, has_shared=True, need_xrot=True)
    assert audit_persistent_lut4_sync_header(buf, lay, **kw) == []

    # Skipped zero-fill (all-1 dirty buffer) fails loudly.
    assert audit_persistent_lut4_sync_header(np.ones_like(buf), lay, **kw)

    # Every individual lost-signal / stale-flag mutation is caught.
    for desc, idx, val in (
        ("missing_all_done", s_off + 11 * st, 0),
        ("short_cmb_done", s_off + 10 * st, dn_ct - 1),
        ("leftover_mask", s_off + 12 * st, 1),
        ("short_rt_xr", s_off + 1 * st, rt_xr - 1),
        ("short_sgu", s_off + 2 * st, sgu_ct - 1),
        ("zero_valid_nu", s_off + 8 * st, 0),
        ("short_gu_done", lay.gu_done_off // 4 + 3, gu_ct - 1),
        ("short_col_done", lay.col_done_off // 4 + 1, nu),
        ("corrupt_poff", lay.pair_offsets_off // 4 + nu, rows * tk - 1),
    ):
        bad = buf.copy()
        bad[idx] = val
        assert audit_persistent_lut4_sync_header(bad, lay, **kw), f"missed {desc}"

    # Demonstrate why bit-exact uint16 comparison is required: 1 stale 32-value slice or
    # 1 late 64-col tile easily slips past cosine >= 0.9995 when hidden inside a residual.
    rng = np.random.default_rng(42)
    base_f = (rng.standard_normal((8, 4, 2048)) * 10.0).astype(np.float32)
    stale = base_f.copy()
    stale[0, 0, :32] = 0.0  # single stale 32-value slice
    late = base_f.copy()
    late[0, 0, 64:128] -= 1.0  # single 64-col tile missing one expert
    for cand in (stale, late):
        cos = float(np.dot(base_f.ravel(), cand.ravel()) / (np.linalg.norm(base_f) * np.linalg.norm(cand)))
        assert cos > 0.9995
        assert not np.array_equal(base_f.view(np.uint32), cand.view(np.uint32))


def test_clean_room_and_no_em_dash_hygiene() -> None:
    """Zero external engine names in owned files; zero em dashes in new/persistent code."""

    patterns = [
        re.compile(r"\b" + re.escape(base64.b64decode(b).decode("ascii")) + r"\b", re.IGNORECASE)
        for b in _DISALLOWED_B64
    ]
    for path in (_PERSISTENT_PATH, _THIS_PATH):
        assert "\u2014" not in path.read_text(encoding="utf-8"), f"em dash found in {path.name}"
    for path in (_PERSISTENT_PATH, _GROUPED_PATH, _THIS_PATH):
        text = path.read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            for rx in patterns:
                assert not rx.search(line), f"disallowed external name in {path.name}:{idx}"
    # Verify any added lines in moe_grouped_verify.py contain zero em dashes.
    diff = subprocess.run(
        ["git", "-C", str(_REPO_ROOT), "diff", "--", "mtplx/kernels/moe_grouped_verify.py"],
        text=True,
        capture_output=True,
        check=False,
    )
    if diff.returncode == 0:
        for line in diff.stdout.splitlines():
            if line.startswith("+") and not line.startswith("+++"):
                assert "\u2014" not in line, f"em dash in moe_grouped_verify.py diff: {line}"


# ---------------------------------------------------------------------------
# GPU parity, determinism, wait-free worker scaling & ReplaySite tests
# ---------------------------------------------------------------------------


def _pack_lut4_random(
    rng: np.random.Generator,
    experts: int,
    out_dim: int,
    in_dim: int,
    *,
    group_size: int,
    scale_dtype: Any,
    scale_std: float = 0.04,
) -> tuple[mx.array, mx.array]:
    codes = rng.integers(0, 16, size=(experts, out_dim, in_dim // 8, 8), dtype=np.uint32)
    packed = np.zeros((experts, out_dim, in_dim // 8), dtype=np.uint32)
    for nib in range(8):
        packed |= codes[..., nib] << np.uint32(4 * nib)
    scales = (np.abs(rng.standard_normal((experts, out_dim, in_dim // group_size))) * scale_std + 1e-3).astype(
        np.float32
    )
    return mx.array(packed), mx.array(scales).astype(scale_dtype)


def _pack_affine_random(
    rng: np.random.Generator,
    experts: int,
    out_dim: int,
    in_dim: int,
    *,
    bits: int,
    group_size: int,
    scale_dtype: Any,
    std: float = 0.05,
) -> tuple[mx.array, mx.array, mx.array]:
    w_f = mx.array((rng.standard_normal((experts, out_dim, in_dim)) * std).astype(np.float32)).astype(scale_dtype)
    return mx.quantize(w_f, group_size=group_size, bits=bits)


def _make_lut4_block(
    rng: np.random.Generator,
    *,
    hidden: int,
    inter: int,
    shared_inter: int,
    num_experts: int,
    top_k: int,
    dtype: Any,
    routed_group: int = 32,
    down_mode: str = "lut4_lm",
    down_bits: int = 4,
    down_group: int = 32,
    gu_scale_dtype: Optional[Any] = None,
    dn_scale_dtype: Optional[Any] = None,
    with_h32: bool = True,
    with_signs: bool = True,
    has_shared: bool = True,
    shared_bits: int = 8,
    shared_group: int = 64,
    router_bits: int = 8,
    router_group: int = 64,
    norm_topk_prob: bool = True,
) -> Any:
    g_sd = dtype if gu_scale_dtype is None else gu_scale_dtype
    d_sd = (g_sd if down_mode == "lut4_lm" else dtype) if dn_scale_dtype is None else dn_scale_dtype

    def _qlinear(out_d: int, in_d: int, bits: int, gs: int, std: float) -> Any:
        wf = mx.array((rng.standard_normal((out_d, in_d)) * std).astype(np.float32)).astype(dtype)
        w, s, b = mx.quantize(wf, group_size=gs, bits=bits)

        class _QL(SimpleNamespace):
            def __call__(self, xin: mx.array) -> mx.array:
                return mx.quantized_matmul(xin, w, s, b, transpose=True, group_size=gs, bits=bits)

        return _QL(weight=w, scales=s, biases=b, bits=bits, group_size=gs, mode="affine", bias=None)

    gate = _qlinear(num_experts, hidden, router_bits, router_group, 0.25)
    gu_w, gu_s = _pack_lut4_random(rng, num_experts, 2 * inter, hidden, group_size=routed_group, scale_dtype=g_sd)
    gu_signs = (
        mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(hidden,)))
        if (with_h32 and with_signs)
        else None
    )
    if down_mode == "lut4_lm":
        dn_w, dn_s = _pack_lut4_random(rng, num_experts, hidden, inter, group_size=down_group, scale_dtype=d_sd)
        dn_b = None
        dn_signs = (
            mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(inter,)))
            if (with_h32 and with_signs)
            else None
        )
    else:
        dn_w, dn_s, dn_b = _pack_affine_random(
            rng, num_experts, hidden, inter, bits=down_bits, group_size=down_group, scale_dtype=d_sd
        )
        dn_signs = None

    down_proj = SimpleNamespace(
        weight=None if down_mode == "lut4_lm" else dn_w,
        lut4_weight=dn_w if down_mode == "lut4_lm" else None,
        scales=dn_s,
        biases=dn_b,
        bits=down_bits,
        group_size=down_group,
        mode=down_mode,
        sign_mode="pre",
        hadamard_block=32 if (down_mode == "lut4_lm" and with_h32) else 0,
        hadamard_in_signs=dn_signs,
    )
    switch_mlp = SimpleNamespace(
        gu_weight=None,
        gu_lut4_weight=gu_w,
        gu_scales=gu_s,
        gu_biases=None,
        gate_proj=SimpleNamespace(lut4_weight=gu_w[:, :inter, :], scales=gu_s[:, :inter, :], biases=None),
        up_proj=SimpleNamespace(lut4_weight=gu_w[:, inter:, :], scales=gu_s[:, inter:, :], biases=None),
        down_proj=down_proj,
        bits=4,
        group_size=routed_group,
        mode="lut4_lm",
        sign_mode="pre",
        hadamard_block=32 if with_h32 else 0,
        gu_hadamard_in_signs=gu_signs,
    )

    if has_shared:
        sgate = _qlinear(1, hidden, router_bits, router_group, 0.2)
        sgu_f = mx.array((rng.standard_normal((2 * shared_inter, hidden)) * 0.05).astype(np.float32)).astype(dtype)
        sgu_w, sgu_s, sgu_b = mx.quantize(sgu_f, group_size=shared_group, bits=shared_bits)
        sdn = _qlinear(hidden, shared_inter, shared_bits, shared_group, 0.05)

        class _Sh(SimpleNamespace):
            def __call__(self, xin: mx.array) -> mx.array:
                go = mx.quantized_matmul(
                    xin, sgu_w, sgu_s, sgu_b, transpose=True, group_size=shared_group, bits=shared_bits
                )
                return sdn(nn.silu(go[..., :shared_inter]) * go[..., shared_inter:])

        shared_expert = _Sh(
            gu_weight=sgu_w,
            gu_scales=sgu_s,
            gu_biases=sgu_b,
            gate_proj=SimpleNamespace(
                bits=shared_bits, group_size=shared_group,
                weight=sgu_w[:shared_inter], scales=sgu_s[:shared_inter], biases=sgu_b[:shared_inter],
            ),
            up_proj=SimpleNamespace(
                bits=shared_bits, group_size=shared_group,
                weight=sgu_w[shared_inter:], scales=sgu_s[shared_inter:], biases=sgu_b[shared_inter:],
            ),
            down_proj=sdn,
            bits=shared_bits,
            group_size=shared_group,
            mode="affine",
            bias=None,
        )
    else:
        sgate = None
        shared_expert = None

    return SimpleNamespace(
        gate=gate,
        switch_mlp=switch_mlp,
        shared_expert=shared_expert,
        shared_expert_gate=sgate,
        num_experts=num_experts,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
    )


def _softmax_kl_f64(ref_logits: np.ndarray, got_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    g = got_logits.astype(np.float64)
    r = r - np.max(r, axis=-1, keepdims=True)
    g = g - np.max(g, axis=-1, keepdims=True)
    log_p = r - np.log(np.sum(np.exp(r), axis=-1, keepdims=True))
    log_q = g - np.log(np.sum(np.exp(g), axis=-1, keepdims=True))
    p = np.exp(log_p)
    return float(np.mean(np.sum(p * (log_p - log_q), axis=-1)))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("routed_group", [32, 64], ids=["g32", "g64"])
@pytest.mark.parametrize("down_cfg", [("lut4_lm", 4), ("affine", 8)], ids=["lut4_dn", "aff8_dn"])
def test_gpu_parity_matrix_vs_fp32_reference(
    dtype: Any,
    routed_group: int,
    down_cfg: tuple[str, int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parity vs independent FP32 reference across M in {2, 4, 6, 8, 12, 16} with real FP16 scales."""

    assert mx.metal.is_available(), "Metal GPU required"
    monkeypatch.delenv(_m27.PERSISTENT_LUT4_ENV, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    down_mode, down_bits = down_cfg
    down_group = routed_group if down_mode == "lut4_lm" else 64
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(20261208 + routed_group + down_bits + (1 if dtype == mx.float16 else 0))
        h_dim, i_dim, si_dim, e_cnt, tk, hc = 256, 128, 128, 64, 8, 4
        proj = rng.standard_normal((h_dim, 128)).astype(np.float32) * (1.0 / math.sqrt(h_dim))
        blk = _make_lut4_block(
            rng,
            hidden=h_dim, inter=i_dim, shared_inter=si_dim, num_experts=e_cnt, top_k=tk,
            dtype=dtype, routed_group=routed_group,
            down_mode=down_mode, down_bits=down_bits, down_group=down_group,
            gu_scale_dtype=mx.float16,
            dn_scale_dtype=(mx.float16 if down_mode == "lut4_lm" else dtype),
            shared_bits=4 if routed_group == 64 else 8,
        )
        for m in (2, 4, 6, 8, 12, 16):
            x = mx.array((rng.standard_normal((1, m, h_dim)) * 0.4).astype(np.float32)).astype(dtype)
            hyper = mx.array((rng.standard_normal((1, m, hc * h_dim)) * 0.2).astype(np.float32)).astype(dtype)
            inject = mx.array((rng.standard_normal((1, m, hc)) * 0.5).astype(np.float32)).astype(dtype)
            mx.eval(x, hyper, inject)

            ref = _mgv._lut4_block_reference(blk, x, hyper, inject)
            got = _m27.forward_lut4_tensors(
                x.reshape(m, h_dim),
                (blk.gate.weight, blk.gate.scales, blk.gate.biases),
                (blk.switch_mlp.gu_lut4_weight, blk.switch_mlp.gu_scales, None),
                (
                    blk.switch_mlp.down_proj.lut4_weight if down_mode == "lut4_lm" else blk.switch_mlp.down_proj.weight,
                    blk.switch_mlp.down_proj.scales,
                    blk.switch_mlp.down_proj.biases,
                ),
                num_experts=e_cnt,
                top_k=tk,
                inter=i_dim,
                routed_mode="lut4_lm",
                routed_bits=4,
                routed_group=routed_group,
                down_mode=down_mode,
                down_bits=down_bits,
                down_group=down_group,
                routed_h32=True,
                routed_down_h32=(down_mode == "lut4_lm"),
                gu_signs=blk.switch_mlp.gu_hadamard_in_signs,
                dn_signs=blk.switch_mlp.down_proj.hadamard_in_signs,
                sgate_pack=(blk.shared_expert_gate.weight, blk.shared_expert_gate.scales, blk.shared_expert_gate.biases),
                sgu_pack=(blk.shared_expert.gu_weight, blk.shared_expert.gu_scales, blk.shared_expert.gu_biases),
                sdn_pack=(blk.shared_expert.down_proj.weight, blk.shared_expert.down_proj.scales, blk.shared_expert.down_proj.biases),
                shared_inter=si_dim,
                shared_bits=blk.shared_expert.bits,
                shared_group=blk.shared_expert.group_size,
                router_bits=blk.gate.bits,
                router_group=blk.gate.group_size,
                shared_gate_bits=blk.shared_expert_gate.bits,
                shared_gate_group=blk.shared_expert_gate.group_size,
                hyper=hyper,
                inject=inject,
            )
            mx.eval(ref, got)
            err = _mgv._lut4_outputs_close(ref, got, dtype)
            assert err is None, f"{dtype} g{routed_group} {down_mode} M={m}: {err}"
            r_np = np.array(ref.astype(mx.float32)).reshape(m * hc, h_dim)
            g_np = np.array(got.astype(mx.float32)).reshape(m * hc, h_dim)
            kl = _softmax_kl_f64(r_np @ proj, g_np @ proj)
            assert kl <= 1e-4, f"{dtype} g{routed_group} {down_mode} M={m}: KL={kl:.3e} > 1e-4"
    finally:
        mx.set_default_device(prev)


@pytest.mark.gpu
def test_gpu_determinism_worker_counts_zero_spin_and_view1() -> None:
    """Bit-identical output across workers={1,2,7,40,160,320}, max_idle_spins=0, 5 repeats, and [:1] views."""

    assert mx.metal.is_available(), "Metal GPU required"
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(998877)
        h_dim, i_dim, si_dim, e_cnt, tk, hc, m = 256, 256, 128, 128, 8, 4, 8
        blk = _make_lut4_block(
            rng, hidden=h_dim, inter=i_dim, shared_inter=si_dim, num_experts=e_cnt, top_k=tk,
            dtype=mx.bfloat16, routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32,
            gu_scale_dtype=mx.float16, dn_scale_dtype=mx.float16,
        )
        x = mx.array((rng.standard_normal((1, m, h_dim)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        hyper = mx.array((rng.standard_normal((1, m, hc * h_dim)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
        inject = mx.array((rng.standard_normal((1, m, hc)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(x, hyper, inject)

        def _call(*, workers: int, max_idle_spins: int = 4096, view1: bool = False) -> np.ndarray:
            gu_w, gu_s = blk.switch_mlp.gu_lut4_weight, blk.switch_mlp.gu_scales
            dn_w, dn_s = blk.switch_mlp.down_proj.lut4_weight, blk.switch_mlp.down_proj.scales
            if view1:
                gu_w, gu_s = _mgv.one_expert_view(gu_w), _mgv.one_expert_view(gu_s)
                dn_w, dn_s = _mgv.one_expert_view(dn_w), _mgv.one_expert_view(dn_s)
            out = _m27.forward_lut4_tensors(
                x.reshape(m, h_dim),
                (blk.gate.weight, blk.gate.scales, blk.gate.biases),
                (gu_w, gu_s, None),
                (dn_w, dn_s, None),
                num_experts=e_cnt, top_k=tk, inter=i_dim,
                routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32,
                gu_signs=blk.switch_mlp.gu_hadamard_in_signs,
                dn_signs=blk.switch_mlp.down_proj.hadamard_in_signs,
                sgate_pack=(blk.shared_expert_gate.weight, blk.shared_expert_gate.scales, blk.shared_expert_gate.biases),
                sgu_pack=(blk.shared_expert.gu_weight, blk.shared_expert.gu_scales, blk.shared_expert.gu_biases),
                sdn_pack=(blk.shared_expert.down_proj.weight, blk.shared_expert.down_proj.scales, blk.shared_expert.down_proj.biases),
                shared_inter=si_dim,
                hyper=hyper, inject=inject,
                workers=workers, max_idle_spins=max_idle_spins,
            )
            mx.eval(out)
            return np.array(mx.view(out, mx.uint16))

        base = _call(workers=1)
        for rep in range(5):
            assert np.array_equal(base, _call(workers=160)), f"repeat {rep} drifted"
        for w in (2, 7, 40, 160, 320):
            assert np.array_equal(base, _call(workers=w)), f"workers={w} differed from workers=1"
        for w in (1, 8, 40, 160):
            assert np.array_equal(base, _call(workers=w, max_idle_spins=0)), f"zero-spin w={w} differed"
        assert np.array_equal(base, _call(workers=160, view1=True)), "[:1] view differed"
    finally:
        mx.set_default_device(prev)


@pytest.mark.gpu
def test_gpu_edge_flags_and_replaysite_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify no-shared/no-residual/no-h32/outlier-clamp, install(), and ReplaySite <=2L replay."""

    assert mx.metal.is_available(), "Metal GPU required"
    from mtplx.engine.runtime import engine as get_engine

    monkeypatch.setenv(_m27.PERSISTENT_LUT4_ENV, "1")
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(13579)
        h_dim, i_dim, si_dim, e_cnt, tk, hc = 256, 128, 128, 128, 8, 4

        # 1. No-shared, no-residual, norm_topk=False, no-h32, no-signs.
        blk_min = _make_lut4_block(
            rng, hidden=h_dim, inter=i_dim, shared_inter=0, num_experts=e_cnt, top_k=tk,
            dtype=mx.bfloat16, with_h32=False, with_signs=False, has_shared=False, norm_topk_prob=False,
        )
        xm = mx.array((rng.standard_normal((1, 6, h_dim)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(xm)
        ref_m = _mgv._lut4_block_reference(blk_min, xm, None, None)
        got_m = _m27.forward_lut4_tensors(
            xm.reshape(6, h_dim),
            (blk_min.gate.weight, blk_min.gate.scales, blk_min.gate.biases),
            (blk_min.switch_mlp.gu_lut4_weight, blk_min.switch_mlp.gu_scales, None),
            (blk_min.switch_mlp.down_proj.lut4_weight, blk_min.switch_mlp.down_proj.scales, None),
            num_experts=e_cnt, top_k=tk, inter=i_dim, norm_topk=False,
            routed_h32=False, routed_down_h32=False,
        )
        mx.eval(ref_m, got_m)
        assert _mgv._lut4_outputs_close(ref_m, got_m.reshape(1, 6, h_dim), mx.bfloat16) is None

        # 2. BF16 > 65504 outlier input stays finite (clamped to +-65504 on FP16 x_rot staging).
        x_big = mx.array(np.full((1, 4, h_dim), 1.0e5, dtype=np.float32)).astype(mx.bfloat16)
        mx.eval(x_big)
        out_big = _m27.forward_lut4_tensors(
            x_big.reshape(4, h_dim),
            (blk_min.gate.weight, blk_min.gate.scales, blk_min.gate.biases),
            (blk_min.switch_mlp.gu_lut4_weight, blk_min.switch_mlp.gu_scales, None),
            (blk_min.switch_mlp.down_proj.lut4_weight, blk_min.switch_mlp.down_proj.scales, None),
            num_experts=e_cnt, top_k=tk, inter=i_dim, routed_h32=False, routed_down_h32=False,
        )
        mx.eval(out_big)
        assert bool(mx.all(mx.isfinite(out_big)).item())

        # 3. install() + S-Mode gate + ReplaySite multi-input skipped-zero-fill proof (G6).
        blk = _make_lut4_block(
            rng, hidden=h_dim, inter=i_dim, shared_inter=si_dim, num_experts=e_cnt, top_k=tk,
            dtype=mx.bfloat16, routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32,
            gu_scale_dtype=mx.float16, dn_scale_dtype=mx.float16,
        )
        _m27.reset_lut4_decline_counters()
        rep = _mgv.install([blk], rows=(1, 4, 8, 16), down_mode="auto")
        assert rep["bound"] == 1, rep
        if nax_detect.nax_available():
            assert getattr(blk, "_mtplx_moe_persistent_lut4_ok", None) is True
            eng = get_engine()
            for m in (4, 8, 16):
                triplets = []
                for _ in range(3):
                    xr = mx.array((rng.standard_normal((1, m, h_dim)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
                    hr = mx.array((rng.standard_normal((1, m, hc * h_dim)) * 0.2).astype(np.float32)).astype(mx.bfloat16)
                    ir = mx.array((rng.standard_normal((1, m, hc)) * 0.5).astype(np.float32)).astype(mx.bfloat16)
                    mx.eval(xr, hr, ir)
                    triplets.append((xr, hr, ir))

                # Lossless (outside S-Mode) must NOT take moe_persistent_lut4 and must record 0 declines.
                with smode_nax_verify_scope(False), launch_cuts.capture_forward() as ll_routes:
                    ll_out = _mgv.forward(blk, *triplets[0], down_mode="auto")
                    mx.eval(ll_out)
                assert "moe_persistent_lut4" not in ll_routes.used
                assert _m27.lut4_decline_counters() == {}

                eagers: list[np.ndarray] = []
                for xr, hr, ir in triplets:
                    with smode_nax_verify_scope(True), launch_cuts.capture_forward() as routes:
                        eager = _mgv.forward(blk, xr, hr, ir, down_mode="auto")
                        mx.eval(eager)
                    assert "moe_persistent_lut4" in routes.used
                    eagers.append(np.array(mx.view(eager, mx.uint16)))
                assert not np.array_equal(eagers[0], eagers[1]), "distinct replay inputs must produce distinct outputs"
                assert not np.array_equal(eagers[1], eagers[2]), "distinct replay inputs must produce distinct outputs"
                assert _m27.lut4_decline_counters() == {}

                if eng is not None:
                    eng.record_begin()
                    with smode_nax_verify_scope(True):
                        rec = _mgv.forward(blk, *triplets[0], down_mode="auto")
                    mx.eval(rec)
                    tr = eng.record_end()
                    prog_ir = eng.build(tr, inputs=list(triplets[0]), outputs=[rec], name=f"plut4_m{m}")
                    step_names = [s.kernel_name for s in prog_ir.steps]
                    assert len(prog_ir.steps) == 2, f"M={m}: expected [fill, persistent] steps, got {step_names}"
                    plut_idx = next(
                        i for i, n in enumerate(step_names) if _m27.PERSISTENT_LUT4_KERNEL_PREFIX in n
                    )
                    assert plut_idx == 1, f"M={m}: zero-fill step must precede persistent kernel: {step_names}"
                    assert any(tok in step_names[0].lower() for tok in ("copy", "fill")), step_names
                    sealed = eng.seal(prog_ir)
                    # Replay across serving default, named, and passes barrier forms with 3 distinct inputs.
                    for b_form in (None, "named", "passes"):
                        sealed.barriers_form = b_form
                        for idx_t, (xr, hr, ir) in enumerate(triplets):
                            (replayed,) = eng.run(sealed, [xr, hr, ir])
                            mx.eval(replayed)
                            assert np.array_equal(
                                eagers[idx_t],
                                np.array(mx.view(replayed, mx.uint16)),
                            ), f"ReplaySite M={m} barriers={b_form!r} input#{idx_t} mismatch (possible skipped zero-fill)"
    finally:
        mx.set_default_device(prev)


def _dispatch_lut4_packed(
    blk: Any,
    x: mx.array,
    hyper: Optional[mx.array],
    inject: Optional[mx.array],
    *,
    workers: int,
    max_idle_spins: int = _m27.PERSISTENT_LUT4_DEFAULT_MAX_IDLE_SPINS,
    force_m26_sync: bool = False,
    column_max_rows: int = 2,
    stream: Any = None,
) -> tuple[mx.array, _m27.PersistentLut4Layout, dict[str, Any]]:
    """Call cached persistent LUT4 Metal kernel directly and return raw ``(packed_out, layout, meta)``."""

    flat_x = x.reshape(-1, int(x.shape[-1]))
    rows, hidden = int(flat_x.shape[0]), int(flat_x.shape[1])
    dtype = flat_x.dtype
    sw = blk.switch_mlp
    dn = sw.down_proj
    rm = str(sw.mode)
    rb = int(sw.bits)
    rg = int(sw.group_size)
    dm = str(dn.mode)
    db = int(dn.bits)
    dg = int(dn.group_size)
    gu_w = sw.gu_lut4_weight if rm == "lut4_lm" else sw.gu_weight
    dn_w = dn.lut4_weight if dm == "lut4_lm" else dn.weight
    inter = int(gu_w.shape[1]) // 2
    use_gu_h32 = bool(int(getattr(sw, "hadamard_block", 0)) == 32 and rm == "lut4_lm")
    use_dn_h32 = bool(int(getattr(dn, "hadamard_block", 0)) == 32 and dm == "lut4_lm")
    gu_signs = sw.gu_hadamard_in_signs if use_gu_h32 else None
    dn_signs = dn.hadamard_in_signs if use_dn_h32 else None
    has_shared = blk.shared_expert is not None and blk.shared_expert_gate is not None
    si = int(blk.shared_expert.gu_weight.shape[0]) // 2 if has_shared else 0
    sb = int(blk.shared_expert.bits) if has_shared else 8
    sg_sz = int(blk.shared_expert.group_size) if has_shared else 64
    sgb = int(blk.shared_expert_gate.bits) if has_shared else sb
    sgg = int(blk.shared_expert_gate.group_size) if has_shared else sg_sz
    has_res = hyper is not None and inject is not None
    hc = int(inject.shape[-1]) if has_res else 1

    kern, layout = _m27._persistent_lut4_kernel(
        rows, hidden, inter, int(blk.num_experts), int(blk.top_k), dtype,
        rm, rb, rg, dm, db, dg,
        use_gu_h32, use_dn_h32, gu_signs is not None, dn_signs is not None,
        sw.gu_scales.dtype, dn.scales.dtype,
        bool(blk.norm_topk_prob), int(blk.gate.bits), int(blk.gate.group_size),
        has_shared, si, sb, sg_sz, sgb, sgg, hc, has_res,
        int(column_max_rows), int(max_idle_spins), _m27.stream_weight_hint_enabled(),
        bool(force_m26_sync),
    )
    inputs: list[mx.array] = [flat_x, blk.gate.weight, blk.gate.scales, blk.gate.biases, gu_w, sw.gu_scales]
    if rm != "lut4_lm":
        inputs.append(sw.gu_biases)
    inputs.extend([dn_w, dn.scales])
    if dm != "lut4_lm":
        inputs.append(dn.biases)
    if gu_signs is not None:
        inputs.append(gu_signs)
    if dn_signs is not None:
        inputs.append(dn_signs)
    if has_shared:
        inputs.extend([
            blk.shared_expert_gate.weight, blk.shared_expert_gate.scales, blk.shared_expert_gate.biases,
            blk.shared_expert.gu_weight, blk.shared_expert.gu_scales, blk.shared_expert.gu_biases,
            blk.shared_expert.down_proj.weight, blk.shared_expert.down_proj.scales, blk.shared_expert.down_proj.biases,
        ])
    if has_res:
        assert hyper is not None and inject is not None
        inputs.extend([hyper, inject])

    call_kw: dict[str, Any] = dict(
        inputs=inputs,
        grid=(int(workers) * _m27.PERSISTENT_LUT4_THREADS, 1, 1),
        threadgroup=(_m27.PERSISTENT_LUT4_THREADS, 1, 1),
        output_shapes=[(layout.total_u32,)],
        output_dtypes=[mx.uint32],
        init_value=0.0,
    )
    if stream is not None:
        call_kw["stream"] = stream
    (packed_out,) = kern(**call_kw)
    is_bf16 = dtype == mx.bfloat16
    rgu_stage_bf16 = bool(is_bf16 and rm != "lut4_lm" and rb == 8)
    need_xrot = bool(use_gu_h32 or (is_bf16 and not rgu_stage_bf16))
    meta = dict(
        rows=rows, hidden=hidden, inter=inter, num_experts=int(blk.num_experts),
        top_k=int(blk.top_k), shared_inter=si, has_shared=has_shared, need_xrot=need_xrot,
    )
    return packed_out, layout, meta


def run_dual_die_contention_soak(
    *,
    dispatches: int = 20_000,
    widths: tuple[int, ...] = (4, 8, 16),
    workers: int = 256,
    dtype: Any = mx.bfloat16,
    hidden: int = 2048,
    inter: int = 512,
    num_experts: int = 256,
    top_k: int = 8,
    both_sync_modes: bool = True,
    with_contention: bool = True,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Run G5 bit-exact + done-flag contention soak (usable standalone or via ``MTPLX_SOAK=1``)."""

    assert mx.metal.is_available(), "Metal GPU required"
    rng = np.random.default_rng(seed)
    hc = 4
    blk = _make_lut4_block(
        rng, hidden=hidden, inter=inter, shared_inter=inter,
        num_experts=num_experts, top_k=top_k, dtype=dtype,
        routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32,
        gu_scale_dtype=mx.float16, dn_scale_dtype=mx.float16,
    )
    load_stream = mx.new_stream(mx.gpu) if with_contention else None
    load_a = mx.array((rng.standard_normal((512, 512)) * 0.05).astype(np.float32)).astype(dtype) if with_contention else None
    load_b = mx.array((rng.standard_normal((512, 512)) * 0.05).astype(np.float32)).astype(dtype) if with_contention else None
    if load_a is not None and load_b is not None:
        mx.eval(load_a, load_b)

    sync_modes = (False, True) if both_sync_modes else (False,)
    summary: dict[str, Any] = {
        "dispatches_per_cell": int(dispatches),
        "workers": int(workers),
        "shape": {"H": hidden, "I": inter, "E": num_experts, "K": top_k},
        "cells": [],
    }
    for m in widths:
        # Pool of 8 distinct zero-residual high-contrast inputs rotated across iterations to catch stale reads.
        pool: list[tuple[mx.array, mx.array, mx.array, np.ndarray]] = []
        for p_idx in range(8):
            row_scale = np.linspace(0.25, 1.75, m, dtype=np.float32)[:, None]
            x = mx.array((rng.standard_normal((1, m, hidden)).astype(np.float32) * row_scale)).astype(dtype)
            # Zero residual isolates MoE output so even 1 stale 32-value read or late 64-col tile flips bits.
            hyper = mx.zeros((1, m, hc * hidden), dtype=dtype)
            inject = mx.ones((1, m, hc), dtype=dtype)
            mx.eval(x, hyper, inject)
            ref_p, ref_lay, ref_meta = _dispatch_lut4_packed(
                blk, x, hyper, inject, workers=1, force_m26_sync=False, column_max_rows=2,
            )
            mx.eval(ref_p)
            ref_np = np.array(ref_p)
            ref_issues = audit_persistent_lut4_sync_header(ref_np, ref_lay, **ref_meta)
            assert not ref_issues, f"workers=1 M={m} pool={p_idx} sync issues: {ref_issues}"
            pool.append((x, hyper, inject, ref_np[: ref_lay.out_u32].copy()))

        for force_m26 in sync_modes:
            times_ms: list[float] = []
            for step in range(int(dispatches)):
                x, hyper, inject, ref_out_u32 = pool[step & 7]
                t0 = time.perf_counter()
                bg = (load_a @ load_b) if (load_a is not None and load_b is not None and load_stream is None) else None
                if load_stream is not None and load_a is not None and load_b is not None:
                    bg = mx.matmul(load_a, load_b, stream=load_stream)
                got_p, lay, meta = _dispatch_lut4_packed(
                    blk, x, hyper, inject, workers=workers, force_m26_sync=force_m26, column_max_rows=2,
                )
                if bg is not None:
                    mx.eval(got_p, bg)
                else:
                    mx.eval(got_p)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
                got_np = np.array(got_p)
                issues = audit_persistent_lut4_sync_header(got_np, lay, **meta)
                assert not issues, f"G5 M={m} m26={force_m26} step={step}: sync issues {issues}"
                if not np.array_equal(got_np[: lay.out_u32], ref_out_u32):
                    diff_idx = int(np.flatnonzero(got_np[: lay.out_u32] != ref_out_u32)[0])
                    raise AssertionError(
                        f"G5 bit mismatch M={m} m26={force_m26} step={step} u32_idx={diff_idx}: "
                        f"got=0x{int(got_np[diff_idx]):08x} ref=0x{int(ref_out_u32[diff_idx]):08x}"
                    )
            arr_t = np.asarray(times_ms, dtype=np.float64)
            summary["cells"].append({
                "rows": int(m),
                "force_m26_sync": bool(force_m26),
                "dispatches": int(dispatches),
                "median_ms": float(np.median(arr_t)),
                "p99_ms": float(np.percentile(arr_t, 99)),
                "worst_ms": float(np.max(arr_t)),
            })
    return summary


@pytest.mark.gpu
@pytest.mark.parametrize("shape_cfg", [
    ("35b", 2048, 512, 256, 8),
    ("flash_next", 2560, 640, 512, 10),
], ids=["35b_e256", "flash_next_e512"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("down_cfg", [("lut4_lm", 4, 32), ("affine", 8, 64)], ids=["lut4_dn", "aff8_dn"])
def test_gpu_real_shapes_scheduler_invariance_done_flags_and_m26_sync(
    shape_cfg: tuple[str, int, int, int, int],
    dtype: Any,
    down_cfg: tuple[str, int, int],
) -> None:
    """G2+G3+G4: bit-exact vs workers=1 + done-flag audit + macOS 26 sync parity across all M=2..16."""

    assert mx.metal.is_available(), "Metal GPU required"
    label, h_dim, i_dim, e_cnt, tk = shape_cfg
    down_mode, down_bits, down_group = down_cfg
    hc = 4
    soak_on = os.environ.get("MTPLX_SOAK", "").strip().lower() in ("1", "true", "yes", "on")
    fresh_iters = 200 if soak_on else 2
    max_w = 256 if _m27.gpu_core_count() >= 64 else 160
    worker_list = (2, 7, 80, 160, 256) if max_w == 256 else (2, 7, 80, 160)

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(7700 + e_cnt + down_bits + (1 if dtype == mx.float16 else 0))
        blk = _make_lut4_block(
            rng, hidden=h_dim, inter=i_dim, shared_inter=i_dim, num_experts=e_cnt, top_k=tk,
            dtype=dtype, routed_group=32, down_mode=down_mode, down_bits=down_bits, down_group=down_group,
            gu_scale_dtype=mx.float16, dn_scale_dtype=(mx.float16 if down_mode == "lut4_lm" else dtype),
        )
        for m in range(2, 17):
            # Zero residual isolates stale 32-value reads and late 64-col tile combines.
            row_scale = np.linspace(0.3, 1.8, m, dtype=np.float32)[:, None]
            x = mx.array((rng.standard_normal((1, m, h_dim)).astype(np.float32) * row_scale)).astype(dtype)
            hyper = mx.zeros((1, m, hc * h_dim), dtype=dtype)
            inject = mx.ones((1, m, hc), dtype=dtype)
            mx.eval(x, hyper, inject)

            ref_p, ref_lay, ref_meta = _dispatch_lut4_packed(
                blk, x, hyper, inject, workers=1, max_idle_spins=4096, force_m26_sync=False,
            )
            mx.eval(ref_p)
            ref_np = np.array(ref_p)
            assert not audit_persistent_lut4_sync_header(ref_np, ref_lay, **ref_meta), f"{label} M={m} ref sync fail"
            ref_bits = ref_np[: ref_lay.out_u32]

            for force_m26 in (False, True):
                for w in worker_list:
                    spins_set = (0, 4096) if w in (2, max_w) else (4096,)
                    for sp in spins_set:
                        got_p, lay, meta = _dispatch_lut4_packed(
                            blk, x, hyper, inject, workers=w, max_idle_spins=sp, force_m26_sync=force_m26,
                        )
                        mx.eval(got_p)
                        got_np = np.array(got_p)
                        issues = audit_persistent_lut4_sync_header(got_np, lay, **meta)
                        assert not issues, f"{label} {dtype} {down_mode} M={m} w={w} sp={sp} m26={force_m26}: {issues}"
                        assert np.array_equal(got_np[: lay.out_u32], ref_bits), (
                            f"{label} {dtype} {down_mode} M={m} w={w} sp={sp} m26={force_m26}: bit mismatch vs workers=1"
                        )

            for f_i in range(fresh_iters):
                xf = mx.array((rng.standard_normal((1, m, h_dim)) * 0.5).astype(np.float32)).astype(dtype)
                hf = mx.array((rng.standard_normal((1, m, hc * h_dim)) * 0.1).astype(np.float32)).astype(dtype)
                inf = mx.array((rng.standard_normal((1, m, hc)) * 0.5).astype(np.float32)).astype(dtype)
                mx.eval(xf, hf, inf)
                rp, rlay, rmeta = _dispatch_lut4_packed(blk, xf, hf, inf, workers=1, force_m26_sync=False)
                gp41, glay41, gmeta41 = _dispatch_lut4_packed(blk, xf, hf, inf, workers=max_w, force_m26_sync=False)
                gp26, glay26, gmeta26 = _dispatch_lut4_packed(blk, xf, hf, inf, workers=max_w, force_m26_sync=True)
                mx.eval(rp, gp41, gp26)
                r_np, g41_np, g26_np = np.array(rp), np.array(gp41), np.array(gp26)
                assert not audit_persistent_lut4_sync_header(r_np, rlay, **rmeta)
                assert not audit_persistent_lut4_sync_header(g41_np, glay41, **gmeta41)
                assert not audit_persistent_lut4_sync_header(g26_np, glay26, **gmeta26)
                assert np.array_equal(g41_np[: glay41.out_u32], r_np[: rlay.out_u32]), f"{label} M={m} fresh#{f_i} m41"
                assert np.array_equal(g26_np[: glay26.out_u32], r_np[: rlay.out_u32]), f"{label} M={m} fresh#{f_i} m26"
    finally:
        mx.set_default_device(prev)


@pytest.mark.gpu
def test_gpu_smode_q4_shared_swap_and_m26_env_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify S-Mode 4-bit shared-expert shadow swap + MTPLX_MOE_PERSISTENT_LUT4_FORCE_M26_SYNC on GPU."""

    assert mx.metal.is_available(), "Metal GPU required"
    monkeypatch.setenv(_m27.PERSISTENT_LUT4_ENV, "1")
    monkeypatch.delenv(_m27.PERSISTENT_LUT4_FORCE_M26_SYNC_ENV, raising=False)
    monkeypatch.delenv(nax_detect.FORCE_FALLBACK_ENV, raising=False)
    _m27.reset_lut4_decline_counters()

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(24680)
        h_dim, i_dim, si_dim, e_cnt, tk, hc = 256, 128, 128, 256, 8, 4
        blk = _make_lut4_block(
            rng, hidden=h_dim, inter=i_dim, shared_inter=si_dim, num_experts=e_cnt, top_k=tk,
            dtype=mx.bfloat16, routed_group=32, down_mode="lut4_lm", down_bits=4, down_group=32,
            gu_scale_dtype=mx.float16, dn_scale_dtype=mx.float16, shared_bits=8, shared_group=64,
        )
        # Attach S-Mode Q4 g64 shadow shared packs BEFORE install() to verify install() probes Q8 base cleanly.
        sgu_f = mx.array((rng.standard_normal((2 * si_dim, h_dim)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
        sdn_f = mx.array((rng.standard_normal((h_dim, si_dim)) * 0.05).astype(np.float32)).astype(mx.bfloat16)
        q4_gu = mx.quantize(sgu_f, group_size=64, bits=4)
        q4_dn = mx.quantize(sdn_f, group_size=64, bits=4)
        blk.shared_expert._mtplx_smode_q4_gu_pack = (q4_gu[0], q4_gu[1], q4_gu[2], 64)
        blk.shared_expert._mtplx_smode_q4_down_pack = (q4_dn[0], q4_dn[1], q4_dn[2], 64)

        rep = _mgv.install([blk], rows=(1, 4, 8), down_mode="auto")
        assert rep["bound"] == 1, rep
        if nax_detect.nax_available():
            assert blk._mtplx_moe_persistent_lut4_ok is True
            x = mx.array((rng.standard_normal((1, 8, h_dim)) * 0.4).astype(np.float32)).astype(mx.bfloat16)
            hyper = mx.zeros((1, 8, hc * h_dim), dtype=mx.bfloat16)
            inject = mx.ones((1, 8, hc), dtype=mx.bfloat16)
            mx.eval(x, hyper, inject)

            # Compare default Metal 4.1 sync vs env-forced macOS 26 sync under S-Mode with Q4 shared swap.
            with smode_nax_verify_scope(True), launch_cuts.capture_forward() as r41:
                out_41 = _mgv.forward(blk, x, hyper, inject, down_mode="auto")
                mx.eval(out_41)
            assert "moe_persistent_lut4" in r41.used

            monkeypatch.setenv(_m27.PERSISTENT_LUT4_FORCE_M26_SYNC_ENV, "1")
            with smode_nax_verify_scope(True), launch_cuts.capture_forward() as r26:
                out_26 = _mgv.forward(blk, x, hyper, inject, down_mode="auto")
                mx.eval(out_26)
            assert "moe_persistent_lut4" in r26.used
            assert np.array_equal(np.array(mx.view(out_41, mx.uint16)), np.array(mx.view(out_26, mx.uint16)))
            assert _m27.lut4_decline_counters() == {}

            # Verify output matches the Q4-shared FP32 reference (not the Q8 shared pack).
            q4_blk = _make_lut4_block(
                rng, hidden=h_dim, inter=i_dim, shared_inter=si_dim, num_experts=e_cnt, top_k=tk,
                dtype=mx.bfloat16, shared_bits=4, shared_group=64,
            )
            q4_blk.gate = blk.gate
            q4_blk.switch_mlp = blk.switch_mlp
            q4_blk.shared_expert_gate = blk.shared_expert_gate
            class _Q4Sh(SimpleNamespace):
                def __call__(self, xin: mx.array) -> mx.array:
                    go = mx.quantized_matmul(xin, *q4_gu, transpose=True, group_size=64, bits=4)
                    return mx.quantized_matmul(
                        nn.silu(go[..., :si_dim]) * go[..., si_dim:],
                        *q4_dn, transpose=True, group_size=64, bits=4,
                    )

            q4_blk.shared_expert = _Q4Sh(
                gu_weight=q4_gu[0], gu_scales=q4_gu[1], gu_biases=q4_gu[2],
                down_proj=SimpleNamespace(weight=q4_dn[0], scales=q4_dn[1], biases=q4_dn[2], bits=4, group_size=64),
                bits=4, group_size=64, mode="affine", bias=None,
            )
            ref_q4 = _mgv._lut4_block_reference(q4_blk, x, hyper, inject)
            mx.eval(ref_q4)
            assert _mgv._lut4_outputs_close(ref_q4, out_41, mx.bfloat16) is None
    finally:
        mx.set_default_device(prev)


@pytest.mark.gpu
def test_gpu_dual_die_contention_soak() -> None:
    """G5 contention soak: 32 dispatches by default (zero skip), 20,000 per M when MTPLX_SOAK=1."""

    assert mx.metal.is_available(), "Metal GPU required"
    soak_on = os.environ.get("MTPLX_SOAK", "").strip().lower() in ("1", "true", "yes", "on")
    dispatches = 20_000 if soak_on else 32
    workers = 256 if (soak_on or _m27.gpu_core_count() >= 64) else 160
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        res = run_dual_die_contention_soak(
            dispatches=dispatches,
            widths=(4, 8, 16),
            workers=workers,
            both_sync_modes=True,
            with_contention=True,
        )
        assert len(res["cells"]) == 6
    finally:
        mx.set_default_device(prev)
