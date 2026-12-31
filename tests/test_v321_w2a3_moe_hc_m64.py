"""CPU-only and offline Metal AIR verification for Stream A: M=1..64 MoE + HC kernels.

Covers all four kernel modules lifted past the M=16 cliff:
  1. mtplx.kernels.hc_verify_read (dense BF16/FP16 HC, M=1..64)
  2. mtplx.kernels.hc_verify_read_q8 (Q8/g64 HC, M=1..64)
  3. mtplx.kernels.moe_grouped_verify (exact lossless grouped MoE, Q4/Q8/lut4_lm, M=1..64, P<=640)
  4. mtplx.kernels.moe_staged_nax (staged NAX gate+up and down, M=2..64, P<=640)

Runs strictly on CPU (mx.set_default_device(mx.cpu)) plus offline
``xcrun -sdk macosx metal -Wall -Werror`` across macos-metal2.3, metal3.1, and metal4.0.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import re
import subprocess
import tempfile
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import qwen4_m4_stage3 as stage3_mod
from mtplx import runtime as runtime_mod
from mtplx.kernels import (
    hc_verify_read,
    hc_verify_read_q8,
    launch_cuts,
    moe_grouped_verify,
    moe_staged_nax,
)

M1_MAX_TG_THREADS = 704
MAX_TG_SRAM_BYTES = 24 * 1024
WIDTHS_FULL = (1, 8, 16, 24, 32, 48, 64)
WIDTHS_WIDE = (16, 24, 32, 48, 64)
WIDTHS_Q8_WIDE = (17, 24, 32, 48, 64)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    """Enforce CPU-only execution so zero GPU/Metal runtime loads ever occur."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _compile_metal_air(source: str, std: str, label: str) -> None:
    """Compile a Metal translation unit offline to AIR with -Wall -Werror."""
    with tempfile.TemporaryDirectory(prefix="mtplx_air_") as tmp:
        src_path = os.path.join(tmp, "kernel.metal")
        air_path = os.path.join(tmp, "kernel.air")
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(source)
        proc = subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                f"-std={std}",
                "-Wall",
                "-Werror",
                "-c",
                src_path,
                "-o",
                air_path,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Offline Metal compile failed [{label} @ {std}] (rc={proc.returncode}):\n"
                f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
            )
        assert os.path.getsize(air_path) > 0, f"Empty AIR output for {label} @ {std}"


def _compile_batch(units: list[tuple[str, str, str]]) -> int:
    """Compile a list of (label, std, source) units in parallel on CPU."""
    with ThreadPoolExecutor(max_workers=min(8, max(1, os.cpu_count() or 4))) as pool:
        futs = [pool.submit(_compile_metal_air, src, std, lbl) for lbl, std, src in units]
        for fut in futs:
            fut.result()
    return len(units)


def _assert_tg_bounds(source: str, threads: int, label: str) -> None:
    assert 1 <= int(threads) <= M1_MAX_TG_THREADS, (
        f"{label}: threads={threads} exceeds M1 limit {M1_MAX_TG_THREADS}"
    )
    m = re.search(r"max_total_threads_per_threadgroup\((\d+)\)", source)
    if m is not None:
        attr_t = int(m.group(1))
        assert attr_t <= M1_MAX_TG_THREADS, (
            f"{label}: max_total_threads_per_threadgroup({attr_t}) > {M1_MAX_TG_THREADS}"
        )


def _stds_for_dtype(dtype: Any) -> tuple[str, ...]:
    """Metal 2.3 supports FP16 (half) only; Metal 3.1+ supports both FP16 and BF16."""
    if dtype == mx.float16:
        return ("macos-metal2.3", "metal3.1", "metal4.0")
    return ("metal3.1", "metal4.0")


# ---------------------------------------------------------------------------
# 1. serves() / supported() / M<=16 untouched invariants across M=1..64
# ---------------------------------------------------------------------------


def test_hc_verify_read_serves_matrix_and_m16_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hc_verify_read.MAX_ROWS == 64
    assert hc_verify_read.EAGER_MAX_ROWS == 64
    assert hc_verify_read._COMPILED_WIDE_GEMV_MAX_ROWS == 64
    assert hc_verify_read._GEMV_WIDE_MAX_ROWS == 15

    # _NORM_SOURCE byte-exact contract (must remain untouched).
    norm_digest = hashlib.sha256(hc_verify_read._NORM_SOURCE.encode()).hexdigest()[:16]
    assert norm_digest == "dc3f6d0539842b48"

    # M <= 15 down_split_parts preserved; M >= 16 returns 0 (tiled matmul path).
    for m in range(2, 16):
        assert hc_verify_read.down_split_parts(4, 2048, 256, m) >= 0
    for m in (16, 24, 32, 48, 64):
        assert hc_verify_read.down_split_parts(4, 2048, 256, m) == 0

    hc, width, lowrank = 4, 2048, 256
    hcd = hc * width

    def _make_dense_hc(dtype: Any) -> nn.Module:
        mod = nn.Module()
        mod.hc_count = hc
        mod.hidden_size = width
        norm = nn.Module()
        norm.group_size = width
        norm.weight = mx.ones((width,), dtype=dtype)
        norm.eps = 1e-6
        mod.hc_norm = norm
        mod.input_mix_weight_down = nn.Linear(hcd, lowrank, bias=False)
        mod.input_mix_weight_up = nn.Linear(lowrank, hcd, bias=False)
        mod.block_inject_weight = nn.Linear(hcd, hc, bias=False)
        mod.set_dtype(dtype)
        return mod

    def _make_q8_hc(dtype: Any) -> nn.Module:
        mod = nn.Module()
        mod.hc_count = hc
        mod.hidden_size = width
        norm = nn.Module()
        norm.group_size = width
        norm.weight = mx.ones((width,), dtype=dtype)
        norm.eps = 1e-6
        mod.hc_norm = norm
        mod.input_mix_weight_down = nn.QuantizedLinear(hcd, lowrank, bias=False, group_size=64, bits=8, mode="affine")
        mod.input_mix_weight_up = nn.QuantizedLinear(lowrank, hcd, bias=False, group_size=64, bits=8, mode="affine")
        mod.block_inject_weight = nn.QuantizedLinear(hcd, hc, bias=False, group_size=64, bits=8, mode="affine")
        for proj in (mod.input_mix_weight_down, mod.input_mix_weight_up, mod.block_inject_weight):
            proj.scales = proj.scales.astype(dtype)
            proj.biases = proj.biases.astype(dtype)
        mod._q8_verify_pack = object()
        return mod

    saved_state = dict(hc_verify_read._STATE)
    saved_state["eager_rows"] = dict(hc_verify_read._STATE["eager_rows"])
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    try:
        for dtype in (mx.bfloat16, mx.float16):
            # Dense serves() across M=1..64 for COMPILED and EAGER_VERIFY
            hc_verify_read._STATE.update(
                installed=True,
                prequant_q8=False,
                q8_rows=None,
                q8_eager_rows=None,
                rows=WIDTHS_FULL,
                eager_rows={
                    hc_verify_read.EAGER_VERIFY: WIDTHS_FULL,
                    hc_verify_read.EAGER_PLAIN: (1,),
                },
                dtype=dtype,
                geometry=(hc, width, lowrank),
            )
            mod = _make_dense_hc(dtype)
            for ctx in (hc_verify_read.COMPILED, hc_verify_read.EAGER_VERIFY):
                for m in WIDTHS_FULL:
                    assert hc_verify_read.serves(mod, dtype, m, ctx) is True
                assert hc_verify_read.serves(mod, dtype, 65, ctx) is False
            for m in (1, 8, 15):
                assert hc_verify_read._engaged_dispatch_count(m, hc_verify_read.COMPILED) == 3
            for ours, launches in ((True, 3), (False, 5)):  # the kernels of ``plain_mixers`` (M5 and later), and the library's
                monkeypatch.setattr(hc_verify_read.plain_mixers, "serves", lambda *_, ours=ours: ours)
                for m in (16, 24, 32, 48, 64):
                    assert hc_verify_read._engaged_dispatch_count(m, hc_verify_read.COMPILED) == launches

            # Pre-quantized Q8 serves() across M=1..64 for COMPILED and EAGER_VERIFY
            hc_verify_read._STATE.update(
                installed=True,
                prequant_q8=True,
                q8_rows=WIDTHS_FULL,
                q8_eager_rows={
                    hc_verify_read.EAGER_VERIFY: WIDTHS_FULL,
                    hc_verify_read.EAGER_PLAIN: (1,),
                },
                rows=WIDTHS_FULL,
                eager_rows={
                    hc_verify_read.EAGER_VERIFY: WIDTHS_FULL,
                    hc_verify_read.EAGER_PLAIN: (1,),
                },
                dtype=dtype,
                geometry=(hc, width, lowrank),
            )
            qmod = _make_q8_hc(dtype)
            for ctx in (hc_verify_read.COMPILED, hc_verify_read.EAGER_VERIFY):
                for m in WIDTHS_FULL:
                    assert hc_verify_read.serves(qmod, dtype, m, ctx, q8=True) is True
                assert hc_verify_read.serves(qmod, dtype, 65, ctx, q8=True) is False
            for m in (17, 24, 32, 48, 64):
                assert hc_verify_read._engaged_dispatch_count(m, hc_verify_read.COMPILED) == 6
    finally:
        hc_verify_read._STATE.clear()
        hc_verify_read._STATE.update(saved_state)


def test_hc_verify_read_q8_supported_and_dispatch_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hc_verify_read_q8.MAX_ROWS == 64
    assert hc_verify_read_q8._SMALL_MAX_ROWS == 16
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.delenv(hc_verify_read_q8.ENV_2LAUNCH, raising=False)
    monkeypatch.delenv(hc_verify_read_q8.ENV_NAX, raising=False)

    for geom in ((4, 2048, 256), (4, 2560, 320)):
        for dtype in (mx.bfloat16, mx.float16):
            for m in WIDTHS_FULL:
                assert hc_verify_read_q8.hc_verify_q8_supported(*geom, m, dtype) is True
            assert hc_verify_read_q8.hc_verify_q8_supported(*geom, 0, dtype) is False
            assert hc_verify_read_q8.hc_verify_q8_supported(*geom, 65, dtype) is False

    # M <= 16 untouched on CPU (NAX off); M = 17..64 uses 6 launches with inject (5 without).
    assert hc_verify_read_q8.hc_verify_q8_dispatch_count(1) == 2
    assert hc_verify_read_q8.hc_verify_q8_dispatch_count(2) == 2
    for m in (3, 8, 16):
        assert hc_verify_read_q8.hc_verify_q8_dispatch_count(m) == 3
    for m in WIDTHS_Q8_WIDE:
        assert hc_verify_read_q8.hc_verify_q8_dispatch_count(m) == 6
        assert hc_verify_read_q8.hc_verify_q8_dispatch_count(m, has_inject=False) == 5
        assert hc_verify_read_q8._resolve_q8_route(m) == (False, False, False)


def test_moe_grouped_verify_supported_and_serves_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    assert moe_grouped_verify.MAX_ROWS == 64
    assert moe_grouped_verify.MAX_PAIRS == 640

    configs = [
        # (hidden, inter, num_experts, top_k, routed_mode, bits, gs, h32)
        (2048, 512, 256, 8, "affine", 4, 64, False),   # 35B Bare-Speed Q4/g64
        (2048, 512, 256, 8, "affine", 4, 32, False),   # 35B Opt-Speed Q4/g32
        (2048, 512, 256, 8, "affine", 8, 64, False),   # 35B Opt-Quality Q8/g64
        (2048, 512, 256, 8, "lut4_lm", 4, 32, True),   # 35B lut4_lm H32
        (2560, 768, 512, 10, "affine", 4, 64, False),  # Flash-Next Q4/g64 (P=640 @ M=64)
        (2560, 768, 512, 10, "affine", 8, 64, False),  # Flash-Next Q8/g64 (P=640 @ M=64)
        (2560, 768, 512, 10, "lut4_lm", 4, 32, True),  # Flash-Next lut4_lm
    ]
    for h, ni, e, tk, mode, b, gs, h32 in configs:
        for dtype in (mx.bfloat16, mx.float16):
            for m in WIDTHS_FULL:
                assert moe_grouped_verify.supported(
                    h,
                    ni,
                    e,
                    tk,
                    rows=m,
                    routed_bits=b,
                    routed_group=gs,
                    routed_mode=mode,
                    routed_h32=h32,
                    routed_down_h32=h32,
                    dtype=dtype,
                ) is True, f"Failed supported() for M={m}, E={e}, K={tk}, {mode} {b}b/g{gs} {dtype}"
            # M = 65 rejected
            assert moe_grouped_verify.supported(
                h, ni, e, tk, rows=65, routed_bits=b, routed_group=gs,
                routed_mode=mode, routed_h32=h32, routed_down_h32=h32, dtype=dtype,
            ) is False
            # P > 640 rejected (M=64, K=12 -> P=768)
            assert moe_grouped_verify.supported(
                h, ni, e, 12, rows=64, routed_bits=b, routed_group=gs,
                routed_mode=mode, routed_h32=h32, routed_down_h32=h32, dtype=dtype,
            ) is False

    # Verify serves() on bound block across M=1..64 (CPU-only with on_gpu stubbed).
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    for dtype in (mx.bfloat16, mx.float16):
        block = SimpleNamespace()
        setattr(block, moe_grouped_verify._ATTR, WIDTHS_FULL)
        setattr(block, moe_grouped_verify._DTYPE_ATTR, dtype)
        for m in WIDTHS_FULL:
            assert moe_grouped_verify.serves(block, rows=m, dtype=dtype) is True
        assert moe_grouped_verify.serves(block, rows=65, dtype=dtype) is False
        other = mx.float16 if dtype == mx.bfloat16 else mx.bfloat16
        assert moe_grouped_verify.serves(block, rows=24, dtype=other) is False

    # Verify _resolve_down_mode selects grouped for M > 16 while preserving M <= 16.
    geom = moe_grouped_verify.GroupedMoeGeometry(2048, 256, 8, 512, 512, 4, True)
    for packing in (
        moe_grouped_verify.BARE_SPEED,
        moe_grouped_verify.OPTIMIZED_SPEED,
        moe_grouped_verify.OPTIMIZED_QUALITY,
    ):
        assert moe_grouped_verify._resolve_down_mode("auto", 8, packing, geom, mx.bfloat16, True, gpu_cores=40) == "fused"
        assert moe_grouped_verify._resolve_down_mode("auto", 12, packing, geom, mx.bfloat16, True, gpu_cores=40) == "grouped"
        for m in (17, 24, 32, 48, 64):
            assert moe_grouped_verify._resolve_down_mode("auto", m, packing, geom, mx.bfloat16, True, gpu_cores=40) == "grouped"
            assert moe_grouped_verify._resolve_down_mode("auto", m, packing, geom, mx.bfloat16, True, gpu_cores=80) == "grouped"


def test_moe_staged_nax_serves_matrix_and_fused_down_caps() -> None:
    assert moe_staged_nax.MAX_ROWS == 128
    assert moe_staged_nax.MAX_PAIRS == 1280
    assert moe_staged_nax.DEFAULT_FUSED_DOWN_MAX_ROWS == 8
    assert moe_staged_nax.DOWN_FUSED_MAX_ROWS == 16
    assert moe_staged_nax.DOWN_FUSED_SLOT_MAX_PAIRS == 128
    assert moe_staged_nax.DOWN_FUSED_MAX_PAIRS == 256

    packings = [
        ("affine", 4, 64, "affine", 4, 64),
        ("affine", 4, 32, "affine", 4, 32),
        ("affine", 8, 64, "affine", 8, 64),
        ("lut4_lm", 4, 32, "lut4_lm", 4, 32),
    ]
    for rm, rb, rg, dm, db, dg in packings:
        for h, ni, tk in ((2048, 512, 8), (2560, 768, 10)):
            for dtype in (mx.bfloat16, mx.float16):
                for m in (2, 8, 16, 24, 32, 48, 64, 128):
                    assert moe_staged_nax.serves(
                        m, h, ni, tk,
                        routed_mode=rm, routed_bits=rb, routed_group=rg,
                        down_mode=dm, down_bits=db, down_group=dg,
                        dtype=dtype,
                    ) is True
                assert moe_staged_nax.serves(
                    129, h, ni, tk,
                    routed_mode=rm, routed_bits=rb, routed_group=rg,
                    down_mode=dm, down_bits=db, down_group=dg,
                    dtype=dtype,
                ) is False
                assert moe_staged_nax.serves(
                    128, h, ni, 12,
                    routed_mode=rm, routed_bits=rb, routed_group=rg,
                    down_mode=dm, down_bits=db, down_group=dg,
                    dtype=dtype,
                ) is False

    # Fixed 8 KiB TgGateUpNax and TgDownNax SRAM across M=16..64.
    assert moe_staged_nax.tg_memory_bytes("gate_up_glu", metal4=True) == 8192
    assert moe_staged_nax.tg_memory_bytes("gate_up_glu", metal4=True, mode="lut4_lm") == 9216
    assert moe_staged_nax.tg_memory_bytes("down", metal4=True) == 8192
    assert moe_staged_nax.tg_memory_bytes("down", metal4=True, mode="lut4_lm") == 9216

    # down_fused strictly capped at <= 16 rows and <= 256 pairs.
    with pytest.raises(ValueError, match="down_fused rows"):
        moe_staged_nax.tg_memory_bytes("down_fused", rows=24, top_k=8)
    with pytest.raises(ValueError, match=r"rows must be in \[2, 16\]"):
        moe_staged_nax.standalone_down_fused_metal(
            rows=24, hidden=2048, inter=512, top_k=8,
            mode="affine", bits=4, group_size=64,
        )


# ---------------------------------------------------------------------------
# 2. Offline Metal AIR Compilation (-Wall -Werror) across 2.3 / 3.1 / 4.0
# ---------------------------------------------------------------------------


def _wrap_hc_dense_metal(
    kind: str,
    rows: int,
    dtype: Any,
    *,
    hc: int = 4,
    width: int = 2048,
    lowrank: int = 256,
    inject: bool = True,
) -> tuple[str, int]:
    st = "bfloat" if dtype == mx.bfloat16 else "half"
    hdr = hc_verify_read._header(hc, width, lowrank, 1e-6) + hc_verify_read._COMMON
    if kind == "norm":
        hdr, body = hc_verify_read._norm_program(hc, width, lowrank, 1e-6, pending=True)
        params = [
            f"    const device {st}* x [[buffer(0)]]",
            f"    const device {st}* block_out [[buffer(1)]]",
            f"    const device {st}* inject [[buffer(2)]]",
            f"    const device {st}* gamma [[buffer(3)]]",
            f"    device {st}* written [[buffer(4)]]",
            f"    device {st}* normed [[buffer(5)]]",
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        ]
        threads = hc_verify_read._THREADS
    elif kind == "down_gate_inject":
        hdr += (
            f"constant constexpr int ROWS = {rows};\n"
            f"#define HC_HAS_INJECT {1 if inject else 0}\n"
        )
        params = [f"    const device {st}* down_raw [[buffer(0)]]"]
        slot = 1
        if inject:
            inj_space = "constant" if (rows * hc) < 8 else "device"
            params.append(f"    const {inj_space} {st}* inject_raw [[buffer({slot})]]")
            slot += 1
        params.append(f"    const device {st}* sigmoid [[buffer({slot})]]")
        slot += 1
        params.append(f"    device {st}* mix [[buffer({slot})]]")
        slot += 1
        if inject:
            params.append(f"    device {st}* inject [[buffer({slot})]]")
            slot += 1
        params.append("    uint3 thread_position_in_grid [[thread_position_in_grid]]")
        body = hc_verify_read._DOWN_GATE_INJECT_SOURCE
        threads = hc_verify_read._THREADS
    elif kind == "up_mix_from_raw":
        hdr += f"constant constexpr int ROWS = {rows};\n"
        params = [
            f"    const device {st}* up_raw [[buffer(0)]]",
            f"    const device {st}* normed [[buffer(1)]]",
            f"    const device {st}* sigmoid [[buffer(2)]]",
            f"    device {st}* mixed [[buffer(3)]]",
            "    uint3 thread_position_in_grid [[thread_position_in_grid]]",
        ]
        body = hc_verify_read._UP_MIX_FROM_RAW_SOURCE
        threads = hc_verify_read._THREADS
    else:
        raise ValueError(kind)
    full = (
        f"#include <metal_stdlib>\nusing namespace metal;\nusing T = {st};\n"
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        f"void mtplx_hc_dense_{kind}_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return full, threads


def _wrap_hc_q8_norm_fallback_metal(
    dtype: Any,
    *,
    hc: int = 4,
    hidden: int = 2048,
) -> tuple[str, int]:
    st = "bfloat" if dtype == mx.bfloat16 else "half"
    hcd = hc * hidden
    threads = hc_verify_read_q8._NORM_THREADS
    hdr = (
        hc_verify_read_q8._HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int HCD = {hcd};\n"
        + f"constant constexpr float NORM_EPS = {hc_verify_read_q8._eps_literal(1e-6)};\n"
        + "#define HC_NORM_PENDING 1\n"
        + "#define HC_NORM_REG_CACHE 1\n"
    )
    params = [
        f"    const device {st}* x [[buffer(0)]]",
        f"    const device {st}* block_out [[buffer(1)]]",
        f"    const device {st}* inject_in [[buffer(2)]]",
        f"    const device {st}* gamma [[buffer(3)]]",
        f"    device {st}* written [[buffer(4)]]",
        f"    device {st}* normed [[buffer(5)]]",
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
    ]
    full = (
        f"#include <metal_stdlib>\nusing namespace metal;\nusing T = {st};\n"
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        f"void mtplx_hc_q8_norm_fallback_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + hc_verify_read_q8._NORM_SOURCE
        + "\n}\n"
    )
    return full, threads


def test_offline_air_hc_dense_and_q8_all_metal_standards() -> None:
    units: list[tuple[str, str, str]] = []
    # Wide HC kernels (shared by dense M=16..64 and Q8/g64 M=17..64) across
    # both Qwen4-35B (4, 2048, 256) and Flash-Next (4, 2560, 320) geometries.
    hc_widths = (16, 17, 24, 32, 48, 64)
    for dtype in (mx.float16, mx.bfloat16):
        stds = _stds_for_dtype(dtype)
        dt_tag = "f16" if dtype == mx.float16 else "bf16"
        for hc, width, lowrank in ((4, 2048, 256), (4, 2560, 320)):
            g_tag = f"d{width}_r{lowrank}"
            src_n, threads_n = _wrap_hc_dense_metal(
                "norm", 16, dtype, hc=hc, width=width, lowrank=lowrank, inject=True
            )
            lbl_n = f"hc_wide_norm_{g_tag}_{dt_tag}"
            _assert_tg_bounds(src_n, threads_n, lbl_n)
            for std in stds:
                units.append((lbl_n, std, src_n))

            src_qn, threads_qn = _wrap_hc_q8_norm_fallback_metal(dtype, hc=hc, hidden=width)
            lbl_qn = f"hc_q8_norm_fb_{g_tag}_{dt_tag}"
            _assert_tg_bounds(src_qn, threads_qn, lbl_qn)
            for std in stds:
                units.append((lbl_qn, std, src_qn))

            for m in hc_widths:
                for kind, inj in (
                    ("down_gate_inject", True),
                    ("down_gate_inject", False),
                    ("up_mix_from_raw", True),
                ):
                    src, threads = _wrap_hc_dense_metal(
                        kind, m, dtype, hc=hc, width=width, lowrank=lowrank, inject=inj
                    )
                    lbl = f"hc_wide_{kind}_{g_tag}_m{m}_inj{int(inj)}_{dt_tag}"
                    _assert_tg_bounds(src, threads, lbl)
                    for std in stds:
                        units.append((lbl, std, src))
    compiled = _compile_batch(units)
    assert compiled == len(units) and compiled >= 180


def test_offline_air_moe_grouped_verify_all_metal_standards() -> None:
    units: list[tuple[str, str, str]] = []

    # 1. Wide schedule & direct bitmask CSR schedules (P=128..640)
    for pairs in (128, 192, 256, 384, 512, 640):
        for emit_ig in (True, False):
            src, threads = moe_grouped_verify.wide_direct_schedule_standalone_metal(
                pairs, num_experts=256, col_tiles_gu=16, col_tiles_dn=64, emit_indirect=emit_ig
            )
            lbl = f"wide_sched_p{pairs}_ig{int(emit_ig)}"
            _assert_tg_bounds(src, threads, lbl)
            for std in ("macos-metal2.3", "metal3.1", "metal4.0"):
                units.append((lbl, std, src))

    # 2. Standalone group_expert_pairs bitmask CSR (E=256 P=512, E=512 P=640)
    for pairs, experts in ((384, 256), (512, 256), (640, 512)):
        src = moe_grouped_verify.group_expert_pairs_standalone_metal(pairs, experts)
        lbl = f"group_pairs_p{pairs}_e{experts}"
        _assert_tg_bounds(src, 256, lbl)
        for std in ("macos-metal2.3", "metal3.1", "metal4.0"):
            units.append((lbl, std, src))

    # 3. Route tail grouped (E=256 K=8 and E=512 K=10 across M=16, 24, 32, 48, 64)
    for e, k in ((256, 8), (512, 10)):
        for m in WIDTHS_WIDE:
            for dtype in (mx.float16, mx.bfloat16):
                dt_tag = "f16" if dtype == mx.float16 else "bf16"
                for has_sh in (True, False):
                    src, threads = moe_grouped_verify.route_tail_grouped_standalone_metal(
                        m, e, k, has_shared=has_sh, dtype=dtype,
                        max_tg_threads=512, col_tiles_gu=16, col_tiles_dn=64,
                    )
                    lbl = f"route_tail_m{m}_e{e}_k{k}_sh{int(has_sh)}_{dt_tag}"
                    _assert_tg_bounds(src, threads, lbl)
                    for std in _stds_for_dtype(dtype):
                        units.append((lbl, std, src))

    # 4. Indirect grouped_routed_glu and grouped_routed_down (Q4, Q8, lut4_lm; BF16 & FP16)
    for m in WIDTHS_WIDE:
        for dtype in (mx.float16, mx.bfloat16):
            dt_tag = "f16" if dtype == mx.float16 else "bf16"
            for rmode, rb, rg, h32, signs in (
                ("affine", 4, 64, False, False),
                ("affine", 8, 64, False, False),
                ("lut4_lm", 4, 32, True, True),
            ):
                for sp in (True, False):
                    src_gu = moe_grouped_verify.grouped_routed_glu_standalone_metal(
                        m, 2048, 512, 8, rb, rg,
                        has_shared=False, single_pass_gu=sp, dtype=dtype,
                        routed_mode=rmode, routed_h32=h32, has_signs=signs,
                        use_indirect=True,
                    )
                    lbl_gu = f"grp_glu_m{m}_{rmode}_b{rb}g{rg}_sp{int(sp)}_{dt_tag}"
                    _assert_tg_bounds(src_gu, 128, lbl_gu)
                    for std in _stds_for_dtype(dtype):
                        units.append((lbl_gu, std, src_gu))
            # Down kernel is M-independent; compile for each packing x dtype
            if m == 64:
                for rmode, rb, rg, h32, signs in (
                    ("affine", 4, 64, False, False),
                    ("affine", 8, 64, False, False),
                    ("lut4_lm", 4, 32, True, True),
                ):
                    src_dn = moe_grouped_verify.grouped_routed_down_standalone_metal(
                        2048, 512, rb, rg, dtype=dtype,
                        routed_mode=rmode, routed_h32=h32, has_signs=signs,
                        use_indirect=True,
                    )
                    lbl_dn = f"grp_dn_{rmode}_b{rb}g{rg}_{dt_tag}"
                    _assert_tg_bounds(src_dn, 64, lbl_dn)
                    for std in _stds_for_dtype(dtype):
                        units.append((lbl_dn, std, src_dn))

    # 5. Precomputed shared reduce (exact_col_reduce True/False, shared_factor True/False)
    for m in WIDTHS_WIDE:
        for dtype in (mx.float16, mx.bfloat16):
            dt_tag = "f16" if dtype == mx.float16 else "bf16"
            for exact, fp32_db in ((True, False), (False, True)):
                src_r, threads = moe_grouped_verify.reduce_precomputed_standalone_metal(
                    m, 2048, 8, has_shared_y=True, has_shared_factor=True,
                    hc_count=4, has_residual=True, dtype=dtype,
                    down_buf_fp32=fp32_db, exact_col_reduce=exact,
                )
                lbl_r = f"reduce_pre_m{m}_ex{int(exact)}_f32{int(fp32_db)}_{dt_tag}"
                _assert_tg_bounds(src_r, threads, lbl_r)
                for std in _stds_for_dtype(dtype):
                    units.append((lbl_r, std, src_r))

    # 6. Pure-elementwise shared SwiGLU epilogue (M=24, 64; BF16 & FP16)
    for m in (24, 64):
        for dtype in (mx.float16, mx.bfloat16):
            st = "half" if dtype == mx.float16 else "bfloat"
            dt_tag = "f16" if dtype == mx.float16 else "bf16"
            si = 512
            body = moe_grouped_verify.specialize(
                f"""
    const uint idx = thread_position_in_grid.x;
    const uint total = {m * si}u;
    if (idx >= total) return;
    const uint r = idx / {si}u;
    const uint c = idx - r * {si}u;
    const size_t base = (size_t)r * {2 * si}u + c;
    const bfloat gv = gu_raw[base];
    const bfloat uv = gu_raw[base + {si}u];
    const float silu = float(silu_table[as_type<ushort>(gv)]);
    shared_h[idx] = bfloat(silu * float(uv));
    """,
                dtype,
            )
            src_epi = (
                f"{moe_grouped_verify.specialize(moe_grouped_verify._COMMON_HEADER, dtype)}\n"
                "[[kernel, max_total_threads_per_threadgroup(256)]]\n"
                "void mtplx_moe_sglu_epi_check(\n"
                f"    const device {st}* gu_raw [[buffer(0)]],\n"
                f"    const device {st}* silu_table [[buffer(1)]],\n"
                f"    device {st}* shared_h [[buffer(2)]],\n"
                "    uint3 thread_position_in_grid [[thread_position_in_grid]]\n"
                ") {\n"
                + body
                + "\n}\n"
            )
            lbl_epi = f"sglu_epi_m{m}_{dt_tag}"
            _assert_tg_bounds(src_epi, 256, lbl_epi)
            for std in _stds_for_dtype(dtype):
                units.append((lbl_epi, std, src_epi))

    compiled = _compile_batch(units)
    assert compiled == len(units) and compiled >= 200


def test_offline_air_moe_staged_nax_all_metal_standards() -> None:
    units: list[tuple[str, str, str]] = []

    # 1. Vectorized contiguous gather_x_grouped kernel (M=24, 32, 48, 64)
    for m in (24, 32, 48, 64):
        for tk in (8, 10):
            for dtype in (mx.float16, mx.bfloat16):
                dt_tag = "f16" if dtype == mx.float16 else "bf16"
                src = moe_staged_nax.standalone_gather_x_grouped_metal(
                    pairs=m * tk, hidden=2048, top_k=tk, x_dtype=dtype,
                )
                lbl = f"snax_gather_m{m}_k{tk}_{dt_tag}"
                _assert_tg_bounds(src, 128, lbl)
                for std in _stds_for_dtype(dtype):
                    units.append((lbl, std, src))

    # 2. moe_staged_nax_gate_up_glu (M=16, 24, 32, 48, 64; Q4, Q8, lut4_lm; BF16 & FP16; indirect)
    for m in WIDTHS_WIDE:
        for h, ni, tk in ((2048, 512, 8), (2560, 768, 10)):
            for dtype in (mx.float16, mx.bfloat16):
                dt_tag = "f16" if dtype == mx.float16 else "bf16"
                for mode, bits, gs, out_h32 in (
                    ("affine", 4, 64, False),
                    ("affine", 8, 64, False),
                    ("lut4_lm", 4, 32, True),
                ):
                    src = moe_staged_nax.standalone_gate_up_glu_metal(
                        rows=m, hidden=h, inter=ni, top_k=tk,
                        mode=mode, bits=bits, group_size=gs,
                        x_dtype=dtype, scale_dtype=dtype, out_dtype=dtype,
                        out_h32=out_h32, has_out_h32_signs=out_h32,
                        use_indirect=True,
                    )
                    lbl = f"snax_gu_m{m}_k{tk}_{mode}_b{bits}g{gs}_{dt_tag}"
                    _assert_tg_bounds(src, moe_staged_nax.MOE_THREADS, lbl)
                    for std in _stds_for_dtype(dtype):
                        units.append((lbl, std, src))

    # 3. moe_staged_nax_down (row-count independent r_off += 16u; Q4, Q8, lut4_lm; BF16 & FP16; indirect)
    for h, ni, tk in ((2048, 512, 8), (2560, 768, 10)):
        for dtype in (mx.float16, mx.bfloat16):
            dt_tag = "f16" if dtype == mx.float16 else "bf16"
            for mode, bits, gs in (
                ("affine", 4, 64),
                ("affine", 8, 64),
                ("lut4_lm", 4, 32),
            ):
                src = moe_staged_nax.standalone_down_metal(
                    hidden=h, inter=ni, top_k=tk,
                    mode=mode, bits=bits, group_size=gs,
                    h_dtype=dtype, scale_dtype=dtype, out_dtype=mx.float32,
                    accumulate="grouped_buf", use_indirect=True,
                )
                lbl = f"snax_dn_k{tk}_{mode}_b{bits}g{gs}_{dt_tag}"
                _assert_tg_bounds(src, moe_staged_nax.MOE_THREADS, lbl)
                for std in _stds_for_dtype(dtype):
                    units.append((lbl, std, src))

    compiled = _compile_batch(units)
    assert compiled == len(units) and compiled >= 200


# ---------------------------------------------------------------------------
# 3. CPU Reference Math, Grid-Stride Bitmask CSR & r_span=60 Chunking Proofs
# ---------------------------------------------------------------------------


def _simulate_bitmask_csr_metal(
    expert_ids: np.ndarray,
    num_experts: int,
    *,
    col_tiles_gu: int = 16,
    col_tiles_dn: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Exact bit-for-bit Python model of the Metal grid-stride bitmask CSR kernel.

    Mirrors both the E<=256 single-pass 256-thread bitmask CSR and the E>256
    CHUNK_E=128 multi-pass bitmask CSR, verifying every pair in 0..P-1.
    """
    flat = expert_ids.reshape(-1).astype(np.uint32)
    pairs = int(flat.size)
    words = (pairs + 31) // 32
    chunk_e = num_experts if num_experts <= 256 else 128
    assert num_experts % chunk_e == 0
    # Verify TG SRAM budget matches Metal static_assert (<= 24 KiB)
    tg_bytes = words * chunk_e * 4 + (8 * 2 * 4 if num_experts <= 256 else 4 * 2 * 4 + pairs * 4)
    assert tg_bytes <= MAX_TG_SRAM_BYTES

    unique_experts = np.zeros((pairs,), dtype=np.uint32)
    pair_offsets = np.full((pairs + 1,), pairs, dtype=np.uint32)
    pair_indices = np.zeros((pairs,), dtype=np.uint32)

    u_off = 0
    c_off = 0
    for e_base in range(0, num_experts, chunk_e):
        slots = np.zeros((words, chunk_e), dtype=np.uint32)
        # Grid-stride scatter across 256 threads
        for tid in range(256):
            for p in range(tid, pairs, 256):
                ex = int(flat[p])
                if e_base <= ex < e_base + chunk_e:
                    slots[p >> 5, ex - e_base] |= np.uint32(1 << (p & 31))
        for local_e in range(chunk_e):
            bits_col = slots[:, local_e]
            cnt = sum(int(int(w).bit_count()) for w in bits_col)
            if cnt > 0:
                unique_experts[u_off] = e_base + local_e
                pair_offsets[u_off] = c_off
                pos = c_off
                for w_idx in range(words):
                    b = int(bits_col[w_idx])
                    while b:
                        lsb = b & -b
                        bit = lsb.bit_length() - 1
                        pair_indices[pos] = (w_idx << 5) + bit
                        pos += 1
                        b &= b - 1
                assert pos == c_off + cnt
                u_off += 1
                c_off += cnt
    pair_offsets[pairs] = pairs
    indirect_grid = np.array(
        [col_tiles_gu, u_off, 1, col_tiles_dn, u_off, 1], dtype=np.uint32
    )
    return unique_experts, pair_offsets, pair_indices, u_off, indirect_grid


def test_grid_stride_bitmask_csr_p512_and_p640() -> None:
    rng = np.random.default_rng(20261220)
    for m, e, k in ((24, 256, 8), (32, 256, 8), (64, 256, 8), (48, 512, 10), (64, 512, 10)):
        pairs = m * k
        # Sample unique top-K experts per row (exact routing invariant)
        eids = np.stack([rng.choice(e, size=k, replace=False) for _ in range(m)], axis=0).astype(np.uint32)
        uexp, poff, pidx, nuniq, ig = _simulate_bitmask_csr_metal(eids, e, col_tiles_gu=16, col_tiles_dn=64)

        assert int(poff[pairs]) == pairs
        assert int(ig[0]) == 16 and int(ig[1]) == nuniq and int(ig[2]) == 1
        assert int(ig[3]) == 64 and int(ig[4]) == nuniq and int(ig[5]) == 1
        assert nuniq == len(np.unique(eids))
        # Verify zero dropped pairs above index 256 and exact sorted CSR reconstruction
        seen = set()
        flat = eids.reshape(-1)
        for g in range(nuniq):
            ex = int(uexp[g])
            beg, end = int(poff[g]), int(poff[g + 1])
            assert beg < end
            group_pairs = [int(pidx[i]) for i in range(beg, end)]
            assert group_pairs == sorted(group_pairs)
            for p in group_pairs:
                assert int(flat[p]) == ex
                seen.add(p)
        assert len(seen) == pairs
        assert max(seen) == pairs - 1
        # Unused tail slots are zeroed / clamped to P
        for z in range(nuniq, pairs):
            assert int(uexp[z]) == 0
            assert int(poff[z]) == pairs


def test_moe_staged_nax_rspan60_chunking_proof() -> None:
    """Verify r_span=60 at M=64 never exceeds 16-row TgGateUpNax (8 KiB)."""
    m, k, h = 64, 8, 64
    rng = np.random.default_rng(77)
    x = rng.standard_normal((m, h)).astype(np.float32)

    # Construct an expert routed to tokens 2 and 61 (r_span = 60 > 16!) plus 20 more rows (cnt = 22 > 16!)
    hot_rows = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 35, 37, 41, 43, 47, 51, 53, 57, 59, 60, 61]
    assert max(hot_rows) - min(hot_rows) + 1 == 60
    assert len(hot_rows) == 22

    # Build pair_indices where expert 0 owns hot_rows at slot 0
    eids = np.full((m, k), 1, dtype=np.uint32)
    for r in range(m):
        eids[r, :] = np.arange(1, k + 1, dtype=np.uint32)
    for r in hot_rows:
        eids[r, 0] = 0
    uexp, poff, pidx, nuniq, _ = _simulate_bitmask_csr_metal(eids, 256)
    assert int(uexp[0]) == 0
    beg, end = int(poff[0]), int(poff[1])
    cnt = end - beg
    assert cnt == 22

    # Mirror _gather_x_grouped + r_off += 16u chunking from moe_staged_nax.py
    x_grouped = x[pidx // k]
    reconstructed = []
    for r_off in range(0, cnt, 16):
        rcnt = min(16, cnt - r_off)
        assert rcnt <= 16  # Never overflows 16-row TgGateUpNax (8 KiB)
        tile_a = x_grouped[beg + r_off : beg + r_off + rcnt]
        reconstructed.append(tile_a)
    gathered_hot = np.concatenate(reconstructed, axis=0)
    expected_hot = x[np.array(hot_rows)]
    np.testing.assert_array_equal(gathered_hot, expected_hot)

    # Confirm emitted Metal source for M=64 uses grouped_x + r_off += 16u loop (no r_span overflow)
    src = moe_staged_nax.standalone_gate_up_glu_metal(
        rows=64, hidden=2048, inter=512, top_k=8,
        mode="affine", bits=8, group_size=64, x_dtype=mx.bfloat16,
    )
    assert "for (uint32_t r_off = 0u; r_off < cnt; r_off += 16u)" in src
    assert "r_span" not in src


def _cpu_emulate_hc_wide_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind exact stream-dtype CPU emulators of hc_verify_read's 3 wide Metal kernels.

    Mirrors ``_NORM_SOURCE``, ``_DOWN_GATE_INJECT_SOURCE``, and
    ``_UP_MIX_FROM_RAW_SOURCE`` operation-for-operation in stream dtype ``T``
    with the real ``hc_verify_read.sigmoid_table(dtype)`` so ``_run_verify_q8_wide``
    and ``read_rows`` execute end-to-end on CPU without GPU access.
    """

    def _norm_shim(hc: int, width: int, lowrank: int, eps: float, pending: bool):
        def _run(*, inputs, template, output_shapes, output_dtypes, **kw):
            x_2d, blk_2d, inj_2d, gamma = inputs
            rows = int(x_2d.shape[0])
            dtype = x_2d.dtype
            x_s = x_2d.reshape(rows, hc, width)
            if pending:
                prod = blk_2d.reshape(rows, 1, width) * inj_2d.reshape(rows, hc, 1)
                written_s = x_s + prod
                written = written_s.reshape(rows, hc * width)
            else:
                written_s = x_s
                written = x_2d
            unit = mx.fast.rms_norm(written_s, mx.ones((width,), dtype=dtype), eps)
            normed = (unit * gamma.reshape(1, hc, width)).reshape(rows, hc * width)
            return (written, normed) if pending else (normed,)

        return _run

    def _down_gate_shim(
        hc: int,
        width: int,
        lowrank: int,
        eps: float,
        rows: int,
        inject: bool,
        fused_di: bool = False,
    ):
        def _run(*, inputs, template, output_shapes, output_dtypes, **kw):
            dtype = inputs[0].dtype
            hc_t = mx.array(float(hc), dtype=dtype)
            two_t = mx.array(2.0, dtype=dtype)
            if inject and fused_di:
                down_inject_raw, sig = inputs
                down_raw = down_inject_raw[:, :lowrank]
                inject_raw = down_inject_raw[:, lowrank : lowrank + hc]
                fused = sig[: 1 << 16]
                d_scaled = down_raw / hc_t
                d_sig = fused[mx.view(d_scaled, mx.uint16).astype(mx.uint32)]
                mix = d_scaled * d_sig
                i_scaled = inject_raw / hc_t
                i_sig = fused[mx.view(i_scaled, mx.uint16).astype(mx.uint32)]
                inj_out = two_t * i_sig
                return (mix, inj_out)
            if inject:
                down_raw, inject_raw, sig = inputs
                fused = sig[: 1 << 16]
                d_scaled = down_raw / hc_t
                d_sig = fused[mx.view(d_scaled, mx.uint16).astype(mx.uint32)]
                mix = d_scaled * d_sig
                i_scaled = inject_raw / hc_t
                i_sig = fused[mx.view(i_scaled, mx.uint16).astype(mx.uint32)]
                inj_out = two_t * i_sig
                return (mix, inj_out)
            down_raw, sig = inputs
            fused = sig[: 1 << 16]
            d_scaled = down_raw / hc_t
            d_sig = fused[mx.view(d_scaled, mx.uint16).astype(mx.uint32)]
            return (d_scaled * d_sig,)

        return _run

    def _up_mix_shim(hc: int, width: int, lowrank: int, eps: float, rows: int):
        def _run(*, inputs, template, output_shapes, output_dtypes, **kw):
            up_raw, normed, sig = inputs
            dtype = up_raw.dtype
            standalone = sig[1 << 16 :]
            inv_hc = mx.array(1.0 / hc, dtype=dtype)
            zero = mx.array(0.0, dtype=dtype)
            up_g = up_raw.reshape(rows, hc, width)
            n_g = normed.reshape(rows, hc, width)
            total = None
            for s in range(hc):
                gate = standalone[mx.view(up_g[:, s, :], mx.uint16).astype(mx.uint32)]
                product = gate * n_g[:, s, :]
                lane_total = product + zero
                total = lane_total if s == 0 else (lane_total + total)
            assert total is not None
            return (total * inv_hc,)

        return _run

    monkeypatch.setattr(hc_verify_read, "_norm_kernel", _norm_shim)
    monkeypatch.setattr(hc_verify_read, "_down_gate_inject_kernel", _down_gate_shim)
    monkeypatch.setattr(hc_verify_read, "_up_mix_from_raw_kernel", _up_mix_shim)


def _stock_hc_q8_cpu(
    x: mx.array,
    norm_w: mx.array,
    w_down: tuple[mx.array, mx.array, mx.array],
    w_up: tuple[mx.array, mx.array, mx.array],
    w_inject: tuple[mx.array, mx.array, mx.array] | None,
    *,
    hc: int,
    width: int,
    eps: float = 1e-6,
    pending_block_out: mx.array | None = None,
    pending_inject: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array | None]:
    """Exact stock GatedResidual CPU math matching ``qwen4_exp.py:2490-2519``."""
    rows = int(x.shape[0])
    dtype = x.dtype
    hcd = hc * width
    if pending_block_out is not None and pending_inject is not None:
        written = (
            x.reshape(rows, hc, width)
            + pending_block_out.reshape(rows, 1, width) * pending_inject.reshape(rows, hc, 1)
        ).reshape(rows, hcd)
    else:
        written = x
    unit = mx.fast.rms_norm(written.reshape(rows, hc, width), mx.ones((width,), dtype=dtype), eps)
    normed = (unit * norm_w.reshape(1, hc, width)).reshape(1, rows, hcd)
    down_out = mx.quantized_matmul(
        normed, *w_down, transpose=True, group_size=64, bits=8, mode="affine"
    )
    mix = nn.silu(down_out / hc)
    up = mx.quantized_matmul(
        mix, *w_up, transpose=True, group_size=64, bits=8, mode="affine"
    )
    mixed = mx.mean(
        mx.sigmoid(up).reshape(1, rows, hc, width) * normed.reshape(1, rows, hc, width),
        axis=-2,
    ).reshape(rows, width)
    if w_inject is None:
        return mixed, written, None
    logits = mx.quantized_matmul(
        normed, *w_inject, transpose=True, group_size=64, bits=8, mode="affine"
    )
    inject = mx.compile(lambda lg: 2.0 * mx.sigmoid(lg / hc))(logits).reshape(rows, hc)
    return mixed, written, inject


def test_hc_dense_and_q8_cpu_math_exactness_m16_to_m64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify HC dense (M=16..64) and wide Q8/g64 (M=17..64) bit-exactness on CPU."""
    _cpu_emulate_hc_wide_kernels(monkeypatch)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    assert "#pragma clang fp contract(off)" in hc_verify_read._DOWN_GATE_INJECT_SOURCE
    assert "#pragma clang fp contract(off)" in hc_verify_read._UP_MIX_FROM_RAW_SOURCE
    assert not hasattr(hc_verify_read_q8, "_WIDE_DOWN_GATE_SOURCE")
    assert not hasattr(hc_verify_read_q8, "_WIDE_UP_MIX_SOURCE")

    hc, width, lowrank = 4, 128, 64
    hcd = hc * width
    eps = 1e-6

    for dtype in (mx.bfloat16, mx.float16):
        tbl = hc_verify_read.sigmoid_table(dtype)
        for rows in (16, 17, 24, 32, 48, 64):
            keys = mx.random.split(mx.random.key(9000 + rows), 7)
            x_body = (mx.random.normal((rows, hc, width - 8), key=keys[0]) * 0.5).astype(dtype)
            x = mx.concatenate(
                [mx.zeros((rows, hc, 8), dtype=dtype) * -1.0, x_body], axis=-1
            ).reshape(rows, hcd)
            norm_w = (1.0 + 0.1 * mx.random.normal((hcd,), key=keys[1])).astype(dtype)
            w_down = (mx.random.normal((lowrank, hcd), key=keys[2]) * 0.05).astype(dtype)
            w_up = (mx.random.normal((hcd, lowrank), key=keys[3]) * 0.05).astype(dtype)
            w_inject = (mx.random.normal((hc, hcd), key=keys[4]) * 0.05).astype(dtype)
            blk = (mx.random.normal((rows, width), key=keys[5]) * 0.3).astype(dtype)
            gates = mx.random.uniform(0.0, 2.0, (rows, hc), key=keys[6]).astype(dtype)

            # 1. Dense wide read_rows (M=16..64) bit-exact against stock
            unit = mx.fast.rms_norm(
                (x.reshape(rows, hc, width) + blk.reshape(rows, 1, width) * gates.reshape(rows, hc, 1)),
                mx.ones((width,), dtype=dtype),
                eps,
            )
            normed = (unit * norm_w.reshape(1, hc, width)).reshape(1, rows, hcd)
            ref_down = mx.matmul(normed, w_down.T)
            ref_mix_in = nn.silu(ref_down / hc)
            ref_inj = mx.compile(lambda lg: 2.0 * mx.sigmoid(lg / hc))(mx.matmul(normed, w_inject.T)).reshape(rows, hc)
            ref_up = mx.matmul(ref_mix_in, w_up.T)
            ref_mixed = mx.mean(
                mx.sigmoid(ref_up).reshape(1, rows, hc, width) * normed.reshape(1, rows, hc, width),
                axis=-2,
            ).reshape(rows, width)
            got_mixed, got_written, got_inj = hc_verify_read.read_rows(
                x, norm_w, w_down, w_up, w_inject, blk, gates,
                hc=hc, eps=eps, sigmoid=tbl,
            )
            mx.eval(ref_mixed, got_mixed, ref_inj, got_inj, got_written)
            assert bool(mx.array_equal(mx.view(ref_mixed, mx.uint16), mx.view(got_mixed, mx.uint16)).item())
            assert bool(mx.array_equal(mx.view(ref_inj, mx.uint16), mx.view(got_inj, mx.uint16)).item())

            # 2. Wide Q8/g64 (M=17..64) bit-exact against stock (with & without pending / inject)
            if rows >= 17:
                w_down_q = mx.quantize(w_down, group_size=64, bits=8)
                w_inj_q = mx.quantize(w_inject, group_size=64, bits=8)
                w_up_q = mx.quantize(w_up, group_size=64, bits=8)
                pack = (
                    mx.concatenate([w_down_q[0], w_inj_q[0]], axis=0),
                    mx.concatenate([w_down_q[1], w_inj_q[1]], axis=0),
                    mx.concatenate([w_down_q[2], w_inj_q[2]], axis=0),
                    w_up_q[0],
                    w_up_q[1],
                    w_up_q[2],
                )
                for p_blk, p_inj in ((None, None), (blk, gates)):
                    ref_m, ref_w, ref_i = _stock_hc_q8_cpu(
                        x, norm_w, w_down_q, w_up_q, w_inj_q,
                        hc=hc, width=width, eps=eps,
                        pending_block_out=p_blk, pending_inject=p_inj,
                    )
                    got_m, got_w, got_i = hc_verify_read_q8.hc_verify_read_q8(
                        x, norm_w, pack,
                        hc=hc, hidden=width, lowrank=lowrank, eps=eps,
                        pending_block_out=p_blk, pending_inject=p_inj,
                        sigmoid=tbl,
                    )
                    got_fm = hc_verify_read_q8.hc_final_mix_q8(
                        x, norm_w, pack,
                        hc=hc, hidden=width, lowrank=lowrank, eps=eps,
                        pending_block_out=p_blk, pending_inject=p_inj,
                        sigmoid=tbl,
                    )
                    mx.eval(ref_m, ref_w, ref_i, got_m, got_w, got_i, got_fm)
                    assert bool(mx.array_equal(mx.view(ref_m, mx.uint16), mx.view(got_m, mx.uint16)).item())
                    assert bool(mx.array_equal(mx.view(ref_w, mx.uint16), mx.view(got_w, mx.uint16)).item())
                    assert bool(mx.array_equal(mx.view(ref_i, mx.uint16), mx.view(got_i, mx.uint16)).item())
                    assert bool(mx.array_equal(mx.view(ref_m, mx.uint16), mx.view(got_fm, mx.uint16)).item())


def test_hc_q8_wide_rounding_reproducer_bit_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exact Stream-A R1 reproducer: [1, delta, -1, 0] cancels to 0 bit-for-bit across M=17..64.

    Covers delta = 2^-9 (BF16) and delta = 2^-12 (FP16) at rows 17, 24, 32, 48, 64,
    both (2048, 256) and (2560, 320) hidden/rank, with and without injection.
    """
    _cpu_emulate_hc_wide_kernels(monkeypatch)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)

    hc = 4
    eps = 1e-6
    for dtype, delta in ((mx.bfloat16, 2.0**-9), (mx.float16, 2.0**-12)):
        tbl = hc_verify_read.sigmoid_table(dtype)
        for width, lowrank in ((2048, 256), (2560, 320)):
            hcd = hc * width
            # Zero Q8/g64 projections (exact 0 weights, scales, biases).
            w_down_q = (
                mx.zeros((lowrank, hcd // 4), dtype=mx.uint32),
                mx.zeros((lowrank, hcd // 64), dtype=dtype),
                mx.zeros((lowrank, hcd // 64), dtype=dtype),
            )
            w_inj_q = (
                mx.zeros((hc, hcd // 4), dtype=mx.uint32),
                mx.zeros((hc, hcd // 64), dtype=dtype),
                mx.zeros((hc, hcd // 64), dtype=dtype),
            )
            w_up_q = (
                mx.zeros((hcd, lowrank // 4), dtype=mx.uint32),
                mx.zeros((hcd, lowrank // 64), dtype=dtype),
                mx.zeros((hcd, lowrank // 64), dtype=dtype),
            )
            pack_with_inj = (
                mx.concatenate([w_down_q[0], w_inj_q[0]], axis=0),
                mx.concatenate([w_down_q[1], w_inj_q[1]], axis=0),
                mx.concatenate([w_down_q[2], w_inj_q[2]], axis=0),
                w_up_q[0],
                w_up_q[1],
                w_up_q[2],
            )
            pack_no_inj = (
                w_down_q[0],
                w_down_q[1],
                w_down_q[2],
                w_up_q[0],
                w_up_q[1],
                w_up_q[2],
            )

            # All-one norm weights except column 0 across the 4 streams = [1, delta, -1, 0].
            nw_np = np.ones((hc, width), dtype=np.float32)
            nw_np[:, 0] = np.array([1.0, delta, -1.0, 0.0], dtype=np.float32)
            norm_w = mx.array(nw_np).astype(dtype).reshape(hcd)

            for rows in WIDTHS_Q8_WIDE:
                x = mx.ones((rows, hcd), dtype=dtype)

                # With injection
                ref_m, ref_w, ref_i = _stock_hc_q8_cpu(
                    x, norm_w, w_down_q, w_up_q, w_inj_q, hc=hc, width=width, eps=eps
                )
                got_m, got_w, got_i = hc_verify_read_q8.hc_verify_read_q8(
                    x, norm_w, pack_with_inj,
                    hc=hc, hidden=width, lowrank=lowrank, eps=eps, sigmoid=tbl,
                )
                # Without injection (final mixer)
                ref_fm, _, _ = _stock_hc_q8_cpu(
                    x, norm_w, w_down_q, w_up_q, None, hc=hc, width=width, eps=eps
                )
                got_fm = hc_verify_read_q8.hc_final_mix_q8(
                    x, norm_w, pack_no_inj,
                    hc=hc, hidden=width, lowrank=lowrank, eps=eps, sigmoid=tbl,
                )
                mx.eval(ref_m, ref_w, ref_i, got_m, got_w, got_i, ref_fm, got_fm)

                # Stock and wide path MUST both yield exact 0 at column 0 (never 2^-12 or 2^-15).
                assert bool(mx.all(ref_m[:, 0] == 0).item())
                assert bool(mx.all(got_m[:, 0] == 0).item())
                assert bool(mx.all(got_fm[:, 0] == 0).item())
                assert bool(mx.array_equal(mx.view(ref_m, mx.uint16), mx.view(got_m, mx.uint16)).item()), (
                    f"mixed bit diff for {dtype} ({width}/{lowrank}) M={rows}"
                )
                assert bool(mx.array_equal(mx.view(ref_w, mx.uint16), mx.view(got_w, mx.uint16)).item())
                assert bool(mx.array_equal(mx.view(ref_i, mx.uint16), mx.view(got_i, mx.uint16)).item()), (
                    f"inject bit diff for {dtype} ({width}/{lowrank}) M={rows}"
                )
                assert bool(mx.array_equal(mx.view(ref_fm, mx.uint16), mx.view(got_fm, mx.uint16)).item()), (
                    f"final_mix bit diff for {dtype} ({width}/{lowrank}) M={rows}"
                )


def test_hc_probe_case_q8_enforces_bit_equality_for_wide_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _probe_case_q8 rejects even a 1-ULP wide rounding drift (cannot pass via 2.5% RMS)."""
    hc, width, lowrank = 4, 128, 64
    hcd = hc * width
    dtype = mx.bfloat16

    mod = nn.Module()
    mod.hc_count = hc
    mod.hidden_size = width
    norm = nn.Module()
    norm.group_size = width
    norm.weight = mx.ones((hcd,), dtype=dtype)
    norm.eps = 1e-6
    mod.hc_norm = norm
    mod.input_mix_weight_down = nn.QuantizedLinear(hcd, lowrank, bias=False, group_size=64, bits=8, mode="affine")
    mod.input_mix_weight_up = nn.QuantizedLinear(lowrank, hcd, bias=False, group_size=64, bits=8, mode="affine")
    mod.block_inject_weight = nn.QuantizedLinear(hcd, hc, bias=False, group_size=64, bits=8, mode="affine")
    for proj in (mod.input_mix_weight_down, mod.input_mix_weight_up, mod.block_inject_weight):
        proj.scales = proj.scales.astype(dtype)
        proj.biases = proj.biases.astype(dtype)
    dummy_pack = (
        mx.zeros((lowrank + hc, hcd // 4), dtype=mx.uint32),
        mx.ones((lowrank + hc, hcd // 64), dtype=dtype),
        mx.zeros((lowrank + hc, hcd // 64), dtype=dtype),
        mx.zeros((hcd, lowrank // 4), dtype=mx.uint32),
        mx.ones((hcd, lowrank // 64), dtype=dtype),
        mx.zeros((hcd, lowrank // 64), dtype=dtype),
    )

    ref_mixed = mx.ones((1, 24, width), dtype=dtype)
    ref_written = mx.ones((1, 24, hcd), dtype=dtype)
    ref_inject = mx.ones((1, 24, hc), dtype=dtype)
    monkeypatch.setattr(
        hc_verify_read,
        "_stock_read",
        lambda module, ctx, x, blk, gates, pending: (ref_mixed, ref_written, ref_inject),
    )

    # Inject a tiny 2^-12 error on one element (well below 2.5% RMS, MUST fail bit-check).
    drifted_np = np.ones((24, width), dtype=np.float32)
    drifted_np[0, 0] = 1.0 + 2.0**-7  # 1 BF16 ULP
    drifted_mixed = mx.array(drifted_np).astype(dtype)
    monkeypatch.setattr(
        hc_verify_read_q8,
        "hc_verify_read_q8",
        lambda *a, **kw: (drifted_mixed, ref_written.reshape(24, hcd), ref_inject.reshape(24, hc)),
    )
    err = hc_verify_read._probe_case_q8(mod, dummy_pack, 24, False, seed=42)
    assert err is not None and "differs" in err

    # Exact match passes.
    monkeypatch.setattr(
        hc_verify_read_q8,
        "hc_verify_read_q8",
        lambda *a, **kw: (ref_mixed.reshape(24, width), ref_written.reshape(24, hcd), ref_inject.reshape(24, hc)),
    )
    assert hc_verify_read._probe_case_q8(mod, dummy_pack, 24, False, seed=42) is None


def test_moe_wide_router_shared_qmm_cpu_shapes_and_parity() -> None:
    """Verify M=24, 64 router + shared quantized_matmul paths execute cleanly on CPU."""
    h, e, si = 256, 64, 128
    for bits, gs in ((4, 64), (8, 64)):
        for dtype in (mx.bfloat16, mx.float16):
            for rows in (24, 64):
                keys = mx.random.split(mx.random.key(5000 + rows + bits), 5)
                x = (mx.random.normal((rows, h), key=keys[0]) * 0.2).astype(dtype)
                rw = mx.quantize((mx.random.normal((e, h), key=keys[1]) * 0.05).astype(dtype), group_size=gs, bits=bits)
                sgw = mx.quantize((mx.random.normal((1, h), key=keys[2]) * 0.05).astype(dtype), group_size=gs, bits=bits)
                sguw = mx.quantize((mx.random.normal((2 * si, h), key=keys[3]) * 0.05).astype(dtype), group_size=gs, bits=bits)

                geom = moe_grouped_verify.GroupedMoeGeometry(h, e, 8, 128, si, 4, True)
                packing = moe_grouped_verify.GroupedMoePacking(
                    routed_bits=bits, routed_group=gs,
                    shared_bits=bits, shared_group=gs,
                    router_bits=bits, router_group=gs,
                    shared_gate_bits=bits, shared_gate_group=gs,
                    has_shared=True,
                )
                logits, s_logits = moe_grouped_verify.route_logits(
                    x, rw, sgw, packing=packing, geom=geom,
                )
                ref_logits = mx.quantized_matmul(x, *rw, transpose=True, group_size=gs, bits=bits)
                ref_s_logits = mx.quantized_matmul(x, *sgw, transpose=True, group_size=gs, bits=bits).reshape(rows)
                mx.eval(logits, s_logits, ref_logits, ref_s_logits)
                assert tuple(logits.shape) == (rows, e) and logits.dtype == dtype
                assert tuple(s_logits.shape) == (rows,) and s_logits.dtype == dtype
                assert bool(mx.array_equal(mx.view(logits, mx.uint16), mx.view(ref_logits, mx.uint16)).item())
                assert bool(mx.array_equal(mx.view(s_logits, mx.uint16), mx.view(ref_s_logits, mx.uint16)).item())

                # Shared gate+up matmul shape check
                s_gu = mx.quantized_matmul(x, *sguw, transpose=True, group_size=gs, bits=bits)
                mx.eval(s_gu)
                assert tuple(s_gu.shape) == (rows, 2 * si) and s_gu.dtype == dtype


def test_wide_dispatch_routing_for_m17_to_m64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify M > 16 routes through wide indirect/tiled paths without GPU execution."""

    # 1. hc_verify_read.read_rows routes rows >= 16 to _tiled_m16_products
    seen_hc: list[int] = []

    def _fake_norm_kernel(hc, width, lowrank, eps, pending):
        def _run(*, inputs, output_shapes, output_dtypes, **kw):
            return tuple(mx.zeros(s, dtype=d) for s, d in zip(output_shapes, output_dtypes))

        return _run

    def _fake_tiled(normed, w_down, w_up, w_inject, sigmoid, *, hc, eps, fused_down_inject=True):
        seen_hc.append(int(normed.shape[0]))
        rows = int(normed.shape[0])
        width = int(normed.shape[1]) // hc
        return mx.zeros((rows, width), dtype=normed.dtype), mx.zeros((rows, hc), dtype=normed.dtype)

    monkeypatch.setattr(hc_verify_read, "_norm_kernel", _fake_norm_kernel)
    monkeypatch.setattr(hc_verify_read, "_tiled_m16_products", _fake_tiled)
    for m in (16, 24, 64):
        x = mx.zeros((m, 4 * 64), dtype=mx.bfloat16)
        mixed, written, inj = hc_verify_read.read_rows(
            x,
            mx.ones((64,), dtype=mx.bfloat16),
            mx.zeros((64, 256), dtype=mx.bfloat16),
            mx.zeros((256, 64), dtype=mx.bfloat16),
            mx.zeros((4, 256), dtype=mx.bfloat16),
            None,
            None,
            hc=4,
            eps=1e-6,
            sigmoid=mx.zeros((131072,), dtype=mx.bfloat16),
        )
        assert tuple(mixed.shape) == (m, 64)
        assert tuple(inj.shape) == (m, 4)
    assert seen_hc == [16, 24, 64]

    # 2. hc_verify_read_q8._run_verify_q8 routes rows > 16 to _run_verify_q8_wide
    seen_q8: list[int] = []

    def _fake_q8_wide(x_2d, gamma, pack, **kw):
        seen_q8.append(int(kw["rows"]))
        r = int(kw["rows"])
        return (
            mx.zeros((r, kw["hidden"]), dtype=kw["dtype"]),
            kw["hyper"],
            mx.zeros((r, kw["hc"]), dtype=kw["dtype"]),
        )

    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(hc_verify_read_q8, "_run_verify_q8_wide", _fake_q8_wide)
    dummy_pack = (
        mx.zeros((68, 64), dtype=mx.uint32),
        mx.ones((68, 4), dtype=mx.bfloat16),
        mx.zeros((68, 4), dtype=mx.bfloat16),
        mx.zeros((256, 16), dtype=mx.uint32),
        mx.ones((256, 1), dtype=mx.bfloat16),
        mx.zeros((256, 1), dtype=mx.bfloat16),
    )
    for m in (17, 24, 64):
        hyp = mx.zeros((1, m, 256), dtype=mx.bfloat16)
        mixed, stream, inj = hc_verify_read_q8._run_verify_q8(
            hyp,
            mx.ones((256,), dtype=mx.bfloat16),
            dummy_pack,
            hc=4,
            hidden=64,
            eps=1e-6,
            lowrank=64,
            pending_block_out=None,
            pending_inject=None,
            has_inject=True,
        )
        assert tuple(mixed.shape) == (m, 64)
    assert seen_q8 == [17, 24, 64]

    # 3. moe_grouped_verify.extend appends passing widths without clobbering existing ones
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    blk = SimpleNamespace()
    setattr(blk, moe_grouped_verify._ATTR, (1, 4, 8, 16))
    setattr(blk, moe_grouped_verify._DOWN_MODE_ATTR, "auto")
    setattr(blk, "_mtplx_moe_staged_nax_ok", True)
    layer = SimpleNamespace(mlp=blk)

    def _fake_install(layers, *, rows=(4,), down_mode="auto", proofs=None):
        for ly in layers:
            b = getattr(ly, "mlp", ly)
            setattr(b, moe_grouped_verify._ATTR, tuple(r for r in rows if r <= 64))
            setattr(b, "_mtplx_moe_staged_nax_ok", True)
        return {"bound": len(layers), "declined": {}}

    monkeypatch.setattr(moe_grouped_verify, "install", _fake_install)
    ext = moe_grouped_verify.extend([layer], rows=(16, 24, 32, 48, 64))
    assert ext["extended"] == 1
    assert getattr(blk, moe_grouped_verify._ATTR) == (1, 4, 8, 16, 24, 32, 48, 64)
    assert getattr(blk, "_mtplx_moe_staged_nax_ok") is True


def test_moe_grouped_verify_install_rejects_stock_mismatch_even_if_unsorted_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Class-A install() MUST reject a failed stock comparison even when unsorted gather matches."""
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(launch_cuts, "declined", lambda *a, **kw: None)
    monkeypatch.setattr(moe_grouped_verify, "_block_contract_reason", lambda *a, **kw: None)
    monkeypatch.setattr(
        moe_grouped_verify,
        "packing_of",
        lambda blk: moe_grouped_verify.BARE_SPEED,
    )
    monkeypatch.setattr(
        moe_grouped_verify,
        "geometry_of",
        lambda blk, layer=None: moe_grouped_verify.GroupedMoeGeometry(
            64, 16, 4, 32, 32, 4, True
        ),
    )
    monkeypatch.setattr(moe_grouped_verify, "_stream_dtype_of", lambda blk: mx.bfloat16)
    monkeypatch.setattr(moe_grouped_verify, "_prime_routed_views", lambda blk: None)
    monkeypatch.setattr(
        moe_grouped_verify,
        "_run_in_context",
        lambda ctx, fn, *args: fn(*args),
    )

    def _stock_ref(block, x, hyper, inject):
        return mx.ones_like(x)

    def _unsorted_ref(block, x, hyper, inject):
        m = int(x.shape[1])
        if m <= 16:
            return mx.ones_like(x)
        # Close to stock (passes _lut4_outputs_close), 1 BF16 ULP away from stock!
        arr = np.ones(x.shape, dtype=np.float32)
        arr[0, 0, 0] = 1.0 + 2.0**-7
        return mx.array(arr).astype(x.dtype)

    def _cand_forward(block, x, hyper=None, inject=None, **kw):
        # Matches unsorted bit-for-bit, fails stock at M > 16!
        return _unsorted_ref(block, x, hyper, inject)

    monkeypatch.setattr(moe_grouped_verify, "_stock_block_forward", _stock_ref)
    monkeypatch.setattr(moe_grouped_verify, "_stock_block_forward_unsorted", _unsorted_ref)
    monkeypatch.setattr(moe_grouped_verify, "forward", _cand_forward)

    # Mixed 16 + wide rows: only M=16 may pass; M=17..64 MUST be declined with diagnostic note.
    blk = SimpleNamespace(switch_mlp=None)
    layer = SimpleNamespace(mlp=blk)
    rep = moe_grouped_verify.install([layer], rows=(16, 17, 24, 32, 48, 64), down_mode="grouped")
    assert rep["bound"] == 1
    assert getattr(blk, moe_grouped_verify._ATTR) == (16,)
    assert rep["bound_rows"] == (16,)
    pdecl = rep.get("partial_rows_declined") or {}
    for m in (17, 24, 32, 48, 64):
        assert any(
            f"bit mismatch at M={m} (grouped)" in msg
            and "diagnostic: matches unsorted gather_qmm only, not stock" in msg
            for msg in pdecl
        ), f"Missing diagnostic failure for M={m}: {pdecl}"

    # Pure M > 16 rows where stock fails and unsorted matches: bound MUST be 0!
    blk2 = SimpleNamespace(switch_mlp=None)
    layer2 = SimpleNamespace(mlp=blk2)
    rep2 = moe_grouped_verify.install([layer2], rows=(17, 24, 32, 48, 64), down_mode="grouped")
    assert rep2["bound"] == 0
    assert getattr(blk2, moe_grouped_verify._ATTR) is None
    assert any(
        "diagnostic: matches unsorted gather_qmm only, not stock" in msg
        for msg in (rep2.get("declined") or {})
    )

    # extend() on an already-bound layer preserves (16,) and refuses to promote stock mismatches!
    ext_fail = moe_grouped_verify.extend([layer], rows=(17, 24), down_mode="grouped")
    assert ext_fail["extended"] == 0
    assert getattr(blk, moe_grouped_verify._ATTR) == (16,)
    assert any(
        "diagnostic: matches unsorted gather_qmm only, not stock" in msg
        for msg in (ext_fail.get("declined") or {})
    )


def test_runtime_and_stage3_accept_m17_to_m64(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify runtime.py and qwen4_m4_stage3.py bind, extend, and dispatch M=17, 24, 32, 48, 64."""
    assert stage3_mod.MOE_GROUPED_VERIFY_ROWS == tuple(range(1, 17))
    assert stage3_mod.MOE_GROUPED_VERIFY_MAX_ROWS == 64

    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED_DOWN", raising=False)
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(stage3_mod, "install_draft_row_layer", lambda text_m: {"bound": False})

    install_calls: list[tuple[int, tuple[int, ...], str]] = []
    extend_calls: list[tuple[int, tuple[int, ...], str]] = []

    def _fake_install(layers, *, rows=(4,), down_mode="auto", proofs=None):
        rows_t = tuple(int(r) for r in rows)
        install_calls.append((len(layers), rows_t, str(down_mode)))
        for ly in layers:
            b = getattr(ly, "mlp", ly)
            setattr(b, moe_grouped_verify._ATTR, rows_t)
            setattr(b, moe_grouped_verify._DTYPE_ATTR, mx.bfloat16)
            setattr(b, moe_grouped_verify._DOWN_MODE_ATTR, str(down_mode))
        return {
            "cut": moe_grouped_verify.CUT,
            "layers": len(layers),
            "bound": len(layers),
            "rows": rows_t,
            "bound_rows": rows_t,
            "down_mode": str(down_mode),
            "declined": {},
        }

    def _fake_extend(layers, *, rows=(), down_mode=None, proofs=None):
        rows_t = tuple(int(r) for r in rows)
        extend_calls.append((len(layers), rows_t, str(down_mode)))
        for ly in layers:
            b = getattr(ly, "mlp", ly)
            prev = tuple(getattr(b, moe_grouped_verify._ATTR, None) or ())
            setattr(b, moe_grouped_verify._ATTR, tuple(sorted(set(prev) | set(rows_t))))
        return {
            "cut": moe_grouped_verify.CUT,
            "layers": len(layers),
            "asked": rows_t,
            "extended": len(layers),
            "declined": {},
        }

    monkeypatch.setattr(moe_grouped_verify, "install", _fake_install)
    monkeypatch.setattr(moe_grouped_verify, "extend", _fake_extend)

    # 1. runtime.py: fast 1..16 boot install -> on-demand extend for 17, 24, 32, 48, 64
    layers = [SimpleNamespace(mlp=SimpleNamespace(switch_mlp=object())) for _ in range(2)]
    text_m = SimpleNamespace(model=SimpleNamespace(layers=layers))
    rt = SimpleNamespace(model=SimpleNamespace(language_model=text_m))

    rep = runtime_mod._install_qwen4_moe_grouped_verify(rt)
    assert rep is not None and rep["bound"] == 2
    assert install_calls == [(2, tuple(range(1, 17)), "auto")]

    ext = runtime_mod.extend_qwen4_moe_grouped_verify(rt, (17, 24, 32, 48, 64, 65))
    assert ext is not None and ext["extended"] == 2
    assert extend_calls == [(2, (17, 24, 32, 48, 64), "auto")]
    for ly in layers:
        for m in (17, 24, 32, 48, 64):
            assert moe_grouped_verify.serves(ly.mlp, m, mx.bfloat16) is True
        assert moe_grouped_verify.serves(ly.mlp, 65, mx.bfloat16) is False
    assert set((17, 24, 32, 48, 64)).issubset(set(rt.qwen4_moe_coalesced_report["bound_rows"]))

    # Repeat extend is an O(1) no-op (already_covered)
    ext_again = runtime_mod.extend_qwen4_moe_grouped_verify(rt, (17, 24, 32, 48, 64))
    assert ext_again is not None and ext_again.get("already_covered") is True
    assert len(extend_calls) == 1

    # Direct inner-model extend also works (for batching/server callers without runtime wrapper)
    ext_inner = runtime_mod.extend_qwen4_moe_grouped_verify(text_m.model, (32, 48))
    assert ext_inner is not None and ext_inner.get("already_covered") is True

    # Calling _install_qwen4_moe_grouped_verify on an already-bound runtime with new wide rows extends
    ext_via_install = runtime_mod._install_qwen4_moe_grouped_verify(rt, rows=(20, 40))
    assert ext_via_install is not None and len(extend_calls) == 2
    assert extend_calls[-1] == (2, (20, 40), "auto")
    assert {20, 40}.issubset(set(rt.qwen4_moe_coalesced_report["bound_rows"]))

    # Explicit wide rows at install time also accepted up to 64
    install_calls.clear()
    layers2 = [SimpleNamespace(mlp=SimpleNamespace(switch_mlp=object()))]
    rt2 = SimpleNamespace(
        model=SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=layers2)))
    )
    rep2 = runtime_mod._install_qwen4_moe_grouped_verify(rt2, rows=(1, 17, 24, 32, 48, 64, 65))
    assert rep2 is not None and install_calls == [(1, (1, 17, 24, 32, 48, 64), "auto")]

    # 2. qwen4_m4_stage3.py: all 4 lifted guards accept M = 17, 24, 32, 48, 64 and reject 65
    forward_seen: list[int] = []

    def _fake_forward(block, x, hyper=None, inject=None, **kw):
        rows = int(x.size // x.shape[-1])
        forward_seen.append(rows)
        if hyper is not None and inject is not None:
            return mx.zeros_like(hyper)
        return mx.zeros_like(x)

    monkeypatch.setattr(moe_grouped_verify, "forward", _fake_forward)
    monkeypatch.setattr(stage3_mod, "resolved_moe_grouped_down_mode", lambda *a, **kw: "grouped")

    # install_moe_grouped_verify extends already-bound layers cleanly without clobbering 1..16
    extend_calls.clear()
    s3_layer = SimpleNamespace(
        mlp=SimpleNamespace(
            _mtplx_moe_grouped_verify=tuple(range(1, 17)),
            _mtplx_moe_grouped_down_mode="auto",
            _mtplx_moe_grouped_dtype=mx.bfloat16,
        )
    )
    s3_rep = stage3_mod.install_moe_grouped_verify([s3_layer], rows=(17, 24, 32, 48, 64), down_mode="auto")
    assert s3_rep["extended"] == 1
    assert set((1, 16, 17, 24, 32, 48, 64)).issubset(set(s3_layer.mlp._mtplx_moe_grouped_verify))

    # 2a. _try_moe_grouped_verify_block (line 771)
    wide_rows = (17, 24, 32, 48, 64)
    blk = SimpleNamespace(
        _mtplx_moe_grouped_verify=wide_rows,
        _mtplx_moe_grouped_dtype=mx.bfloat16,
        _mtplx_moe_grouped_down_mode="auto",
    )
    for m in wide_rows:
        out = stage3_mod._try_moe_grouped_verify_block(blk, mx.zeros((1, m, 32), dtype=mx.bfloat16), m)
        assert out is not None and tuple(out.shape) == (1, m, 32)
    assert stage3_mod._try_moe_grouped_verify_block(blk, mx.zeros((1, 65, 32), dtype=mx.bfloat16), 65) is None
    assert forward_seen == list(wide_rows)

    # 2b. All 3 DecoderLayer subclasses (lines 824, 925, 1046)
    def _make_stub_layer(cls):
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.is_linear = False
        obj.mlp = SimpleNamespace(
            _mtplx_moe_grouped_verify=wide_rows,
            _mtplx_moe_grouped_dtype=mx.bfloat16,
            _mtplx_moe_grouped_down_mode="auto",
        )
        obj.attn_hyper_connection = lambda h, pending=None: (
            mx.zeros((h.shape[0], h.shape[1], 32), dtype=h.dtype),
            h,
            mx.ones((h.shape[0], h.shape[1], 4), dtype=h.dtype),
        )
        obj.self_attn = lambda mixed, cache: mixed
        obj.mlp_hyper_connection = lambda h, pending=None: (
            mx.zeros((h.shape[0], h.shape[1], 32), dtype=h.dtype),
            h,
            mx.ones((h.shape[0], h.shape[1], 4), dtype=h.dtype),
        )
        return obj

    for cls in (
        stage3_mod._M4RoutedDownResidualTailDecoderLayer,
        stage3_mod._DraftRowDecoderLayer,
        stage3_mod._M4PairedRoutedGluResidualTailDecoderLayer,
    ):
        forward_seen.clear()
        ly = _make_stub_layer(cls)
        for m in wide_rows:
            h = mx.zeros((1, m, 128), dtype=mx.bfloat16)
            out = cls.__call__(
                ly, h, input_ids=mx.zeros((1, m), dtype=mx.int32), ssm_mask=None, cache=None
            )
            assert tuple(out.shape) == (1, m, 128)
        assert forward_seen == list(wide_rows), f"{cls.__name__} did not route {wide_rows}: {forward_seen}"


def test_moe_staged_nax_per_width_eligibility_and_honest_decline_reporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #1 reproducer: failed wide staged-NAX probe on layer 0 at M=24 keeps M=8 staged,
    preserves subsequent M=32 staged, and surfaces staged_nax_declined everywhere."""
    geom = moe_grouped_verify.GroupedMoeGeometry(
        hidden=2048,
        num_experts=256,
        top_k=8,
        inter=512,
        shared_inter=512,
        hc_count=4,
        norm_topk_prob=True,
    )
    packing = moe_grouped_verify.BARE_SPEED
    dtype = mx.bfloat16

    def _make_bare_speed_block(layer_id: int) -> Any:
        # Tag rdown weight[0, 0, 0] with layer_id so real forward() routes unambiguously on CPU.
        tag_w = mx.full((1, 1, 1), layer_id, dtype=mx.uint32)
        dummy_s = mx.ones((1, 1, 1), dtype=dtype)
        dummy_b = mx.zeros((1, 1, 1), dtype=dtype)
        sdown_w = mx.zeros((geom.hidden, geom.shared_inter // 8), dtype=mx.uint32)
        sdown_s = mx.zeros((geom.hidden, geom.shared_inter // 64), dtype=dtype)
        sdown_b = mx.zeros((geom.hidden, geom.shared_inter // 64), dtype=dtype)
        gate = SimpleNamespace(weight=tag_w, scales=dummy_s, biases=dummy_b, mode="affine")
        sgate = SimpleNamespace(weight=tag_w, scales=dummy_s, biases=dummy_b, mode="affine")
        shared = SimpleNamespace(
            gu_weight=tag_w,
            gu_scales=dummy_s,
            gu_biases=dummy_b,
            down_proj=SimpleNamespace(weight=sdown_w, scales=sdown_s, biases=sdown_b),
        )
        sw = SimpleNamespace(
            gu_weight=tag_w,
            gu_scales=dummy_s,
            gu_biases=dummy_b,
            down_proj=SimpleNamespace(weight=tag_w, scales=dummy_s, biases=dummy_b),
        )
        return SimpleNamespace(
            layer_id=layer_id,
            gate=gate,
            shared_expert_gate=sgate,
            shared_expert=shared,
            switch_mlp=sw,
        )

    def _dummy_groups(rows: int) -> moe_grouped_verify.ExpertGroups:
        pairs = rows * geom.top_k
        return moe_grouped_verify.ExpertGroups(
            unique_experts=mx.zeros((pairs,), dtype=mx.uint32),
            pair_offsets=mx.zeros((pairs + 1,), dtype=mx.uint32),
            pair_indices=mx.zeros((pairs,), dtype=mx.uint32),
            num_unique=mx.array([1], dtype=mx.uint32),
            indirect_grid=mx.array([16, 1, 1, 32, 1, 1], dtype=mx.uint32),
        )

    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED", raising=False)
    monkeypatch.delenv("MTPLX_QWEN4_MOE_COALESCED_DOWN", raising=False)
    monkeypatch.delenv(moe_staged_nax.ENV_MOE_STAGED_NAX, raising=False)
    monkeypatch.delenv(moe_staged_nax.ENV_MOE_STAGED_NAX_MIN_ROWS, raising=False)
    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(stage3_mod, "install_draft_row_layer", lambda text_m: {"bound": False})
    monkeypatch.setattr(moe_grouped_verify, "_block_contract_reason", lambda *a, **kw: None)
    monkeypatch.setattr(moe_grouped_verify, "packing_of", lambda blk: packing)
    monkeypatch.setattr(moe_grouped_verify, "geometry_of", lambda blk, **kw: geom)
    monkeypatch.setattr(moe_grouped_verify, "_stream_dtype_of", lambda blk: dtype)
    monkeypatch.setattr(moe_grouped_verify, "_prime_routed_views", lambda blk: None)
    monkeypatch.setattr(
        moe_grouped_verify,
        "_cached_routed_views",
        lambda blk, **kw: (
            (blk.switch_mlp.gu_weight, blk.switch_mlp.gu_scales, blk.switch_mlp.gu_biases),
            (blk.switch_mlp.down_proj.weight, blk.switch_mlp.down_proj.scales, blk.switch_mlp.down_proj.biases),
        ),
    )
    monkeypatch.setattr(
        moe_grouped_verify,
        "_tables_for_context",
        lambda dt, ctx: (mx.zeros((1,), dtype=dt), mx.zeros((1,), dtype=dt)),
    )
    monkeypatch.setattr(moe_grouped_verify, "_run_in_context", lambda ctx, fn, *args: fn(*args))
    monkeypatch.setattr(moe_grouped_verify, "_stock_block_forward", lambda blk, x, h, i: mx.ones_like(x))
    monkeypatch.setattr(moe_staged_nax, "available", lambda: True)
    monkeypatch.setattr(moe_staged_nax, "enabled", lambda *, smode=False: True)
    monkeypatch.setattr(moe_staged_nax, "serves", lambda *a, **kw: True)

    # Leaf kernel stubs so real moe_grouped_verify.forward() executes its full dispatch tree on CPU.
    def _stub_route_logits(flat_x, *a, **kw):
        m = int(flat_x.shape[0])
        return mx.zeros((m, geom.num_experts), dtype=dtype), mx.zeros((m,), dtype=dtype)

    def _stub_route_logits_shared(flat_x, *a, **kw):
        m = int(flat_x.shape[0])
        return (
            mx.zeros((m, geom.num_experts), dtype=dtype),
            mx.zeros((m,), dtype=dtype),
            mx.zeros((m, geom.shared_inter), dtype=dtype),
        )

    def _stub_route_tail(logits, *a, **kw):
        m = int(logits.shape[0])
        return (
            mx.zeros((m, geom.top_k), dtype=mx.uint32),
            mx.ones((m, geom.top_k), dtype=dtype),
            mx.ones((m,), dtype=dtype),
            _dummy_groups(m),
        )

    def _stub_route_tail_with_shared(logits, *a, **kw):
        eids, scores, sf, grp = _stub_route_tail(logits, *a, **kw)
        m = int(logits.shape[0])
        return eids, scores, sf, grp, mx.zeros((m, geom.hidden), dtype=dtype)

    def _stub_folded_route(flat_x, *a, **kw):
        m = int(flat_x.shape[0])
        return (
            mx.zeros((m, geom.top_k, geom.inter), dtype=dtype),
            mx.zeros((m, geom.top_k), dtype=mx.uint32),
            mx.ones((m, geom.top_k), dtype=dtype),
            mx.zeros((m, geom.shared_inter), dtype=dtype),
            mx.ones((m,), dtype=dtype),
        )

    def _stub_grouped_glu(flat_x, *a, **kw):
        m = int(flat_x.shape[0])
        return mx.zeros((m, geom.top_k, geom.inter), dtype=dtype)

    def _stub_grouped_glu_shared(flat_x, *a, **kw):
        m = int(flat_x.shape[0])
        return mx.zeros((m, geom.top_k, geom.inter), dtype=dtype), mx.zeros((m, geom.shared_inter), dtype=dtype)

    def _stub_grouped_down(routed_h, *a, **kw):
        m = int(routed_h.shape[0])
        return mx.ones((m, geom.top_k, geom.hidden), dtype=dtype)

    def _stub_fused_down(routed_h, *a, **kw):
        m = int(routed_h.shape[0])
        return mx.ones((m, geom.hidden), dtype=dtype)

    def _stub_reduce(down_buf, *a, **kw):
        m = int(down_buf.shape[0])
        # Propagate staged NAX down_buf value when passed as float32 (detects layer 0 M=24 failure).
        if down_buf.dtype == mx.float32:
            return down_buf[:, 0, :].astype(dtype)
        return mx.ones((m, geom.hidden), dtype=dtype)

    fail_staged_targets: set[tuple[int, int]] = set()

    def _stub_snax_gu(x_in, *a, **kw):
        m = int(x_in.shape[0])
        return mx.zeros((m * geom.top_k, geom.inter), dtype=dtype)

    def _stub_snax_down_fused(h_grouped, rdown_w, *a, rows: int, **kw):
        lid = int(rdown_w[0, 0, 0].item())
        val = 5.0 if (lid, int(rows)) in fail_staged_targets else 1.0
        return mx.full((int(rows), geom.hidden), val, dtype=dtype)

    def _stub_snax_down(h_grouped, rdown_w, *a, rows: int, out_dtype=mx.float32, **kw):
        lid = int(rdown_w[0, 0, 0].item())
        val = 5.0 if (lid, int(rows)) in fail_staged_targets else 1.0
        return mx.full((int(rows), geom.top_k, geom.hidden), val, dtype=out_dtype)

    monkeypatch.setattr(moe_grouped_verify, "route_logits", _stub_route_logits)
    monkeypatch.setattr(moe_grouped_verify, "route_logits_shared", _stub_route_logits_shared)
    monkeypatch.setattr(moe_grouped_verify, "route_tail_grouped", _stub_route_tail)
    monkeypatch.setattr(moe_grouped_verify, "route_tail_grouped_with_shared_down", _stub_route_tail_with_shared)
    monkeypatch.setattr(moe_grouped_verify, "folded_route_glu_shared", _stub_folded_route)
    monkeypatch.setattr(moe_grouped_verify, "grouped_routed_glu", _stub_grouped_glu)
    monkeypatch.setattr(moe_grouped_verify, "grouped_routed_glu_shared", _stub_grouped_glu_shared)
    monkeypatch.setattr(moe_grouped_verify, "grouped_routed_down", _stub_grouped_down)
    monkeypatch.setattr(moe_grouped_verify, "fused_routed_down_shared", _stub_fused_down)
    monkeypatch.setattr(moe_grouped_verify, "reduce_shared_residual", _stub_reduce)
    monkeypatch.setattr(moe_grouped_verify, "reduce_precomputed_shared_residual", _stub_reduce)
    monkeypatch.setattr(moe_staged_nax, "moe_staged_nax_gate_up_glu", _stub_snax_gu)
    monkeypatch.setattr(moe_staged_nax, "moe_staged_nax_down_fused", _stub_snax_down_fused)
    monkeypatch.setattr(moe_staged_nax, "moe_staged_nax_down", _stub_snax_down)

    def _used_staged(blk: Any, m: int) -> bool:
        x = mx.ones((1, m, geom.hidden), dtype=dtype)
        with launch_cuts.capture_forward() as routes:
            out = moe_grouped_verify.forward(blk, x, down_mode="auto")
            mx.eval(out)
        assert moe_grouped_verify.CUT in routes.used
        return "moe_staged_nax" in routes.used

    saved_report = dict(moe_grouped_verify._REPORT)
    try:
        moe_grouped_verify.reset_state()
        blk0 = _make_bare_speed_block(0)
        blk1 = _make_bare_speed_block(1)
        layers = [SimpleNamespace(mlp=blk0), SimpleNamespace(mlp=blk1)]
        text_m = SimpleNamespace(model=SimpleNamespace(layers=layers))
        rt = SimpleNamespace(model=SimpleNamespace(language_model=text_m))

        # 1. Boot install across M=1..16: both blocks pass exact (1..16) and staged NAX (5..16).
        rep = runtime_mod._install_qwen4_moe_grouped_verify(rt)
        assert rep is not None and rep["bound"] == 2
        assert rep["bound_rows"] == tuple(range(1, 17))
        assert rep["staged_nax_rows"] == tuple(range(5, 17))
        assert not rep.get("staged_nax_declined")
        assert getattr(blk0, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset(range(5, 17))
        assert getattr(blk1, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset(range(5, 17))
        assert _used_staged(blk0, 8) is True
        assert _used_staged(blk1, 8) is True

        # 2. Force ONLY layer 0's staged NAX probe to fail at M=24 during extend().
        fail_staged_targets.add((0, 24))
        ext24 = runtime_mod.extend_qwen4_moe_grouped_verify(rt, (24,))
        assert ext24 is not None
        assert ext24["extended"] == 2
        assert ext24["declined"] == {}
        assert ext24["bound_rows"] == tuple(range(1, 17)) + (24,)
        assert ext24["staged_nax_rows"] == tuple(range(5, 17))
        # Honest staged-NAX decline surfaced in extend() return, _REPORT, AND runtime report!
        sdecl_ext = ext24["staged_nax_declined"]
        assert len(sdecl_ext) == 1 and sum(sdecl_ext.values()) == 1
        assert any("staged_nax mismatch at M=24:" in k for k in sdecl_ext), sdecl_ext
        assert moe_grouped_verify._REPORT["staged_nax_declined"] == sdecl_ext
        assert rt.qwen4_moe_coalesced_report["staged_nax_declined"] == sdecl_ext
        assert moe_grouped_verify._REPORT["staged_nax_rows"] == tuple(range(5, 17))
        assert rt.qwen4_moe_coalesced_report["staged_nax_rows"] == tuple(range(5, 17))
        # Layer 0 keeps narrow staged eligibility (M=5..16, incl. M=8) while M=24 runs exact.
        assert getattr(blk0, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset(range(5, 17))
        assert getattr(blk1, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset(range(5, 17)) | {24}
        assert _used_staged(blk0, 8) is True
        assert _used_staged(blk0, 24) is False
        assert _used_staged(blk1, 8) is True
        assert _used_staged(blk1, 24) is True

        # 3. Subsequent passing width M=32 is admitted independently on layer 0 without re-enabling M=24.
        ext32 = runtime_mod.extend_qwen4_moe_grouped_verify(rt, (32,))
        assert ext32 is not None
        assert ext32["extended"] == 2
        assert ext32["declined"] == {}
        assert ext32["staged_nax_declined"] == {}
        assert ext32["staged_nax_rows"] == tuple(range(5, 17)) + (32,)
        assert getattr(blk0, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset(range(5, 17)) | {32}
        assert getattr(blk1, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset(range(5, 17)) | {24, 32}
        # Prior M=24 staged rejection stays preserved in both _REPORT and runtime report!
        assert moe_grouped_verify._REPORT["staged_nax_declined"] == sdecl_ext
        assert rt.qwen4_moe_coalesced_report["staged_nax_declined"] == sdecl_ext
        assert _used_staged(blk0, 8) is True
        assert _used_staged(blk0, 24) is False
        assert _used_staged(blk0, 32) is True
        assert _used_staged(blk1, 8) is True
        assert _used_staged(blk1, 24) is True
        assert _used_staged(blk1, 32) is True

        # 4. Single-call install() with mixed pass/fail/pass widths isolates M=24 without disabling M=8 or M=32.
        blk_single = _make_bare_speed_block(0)
        rep_single = moe_grouped_verify.install([SimpleNamespace(mlp=blk_single)], rows=(1, 8, 24, 32), down_mode="auto")
        assert rep_single["bound"] == 1
        assert getattr(blk_single, moe_grouped_verify._STAGED_NAX_ROWS_ATTR) == frozenset({8, 32})
        assert any("staged_nax mismatch at M=24:" in k for k in rep_single["staged_nax_declined"])
        assert _used_staged(blk_single, 8) is True
        assert _used_staged(blk_single, 24) is False
        assert _used_staged(blk_single, 32) is True

        # 5. R3 polish: mutating caller's returned extend dict does not alias runtime last_extend,
        # and Stage 3 reuse preserves both staged_nax_rows and prior staged_nax_declined even after
        # another module (e.g. draft head) overwrote global _REPORT.
        saved_last_ext = dict(rt.qwen4_moe_coalesced_report["last_extend"])
        ext32["declined"]["synthetic_caller_mutation"] = 99
        ext32["staged_nax_declined"]["synthetic_caller_mutation"] = 99
        assert "synthetic_caller_mutation" not in rt.qwen4_moe_coalesced_report["last_extend"]["declined"]
        assert "synthetic_caller_mutation" not in rt.qwen4_moe_coalesced_report["last_extend"]["staged_nax_declined"]
        assert rt.qwen4_moe_coalesced_report["last_extend"] == saved_last_ext

        # Also check _install_qwen4_moe_grouped_verify extend path doesn't alias caller's dict
        ext_via_install = runtime_mod._install_qwen4_moe_grouped_verify(rt, rows=(8, 24, 32, 48))
        assert ext_via_install is rt.qwen4_moe_coalesced_report
        assert 48 in rt.qwen4_moe_coalesced_report["bound_rows"]

        # Overwrite global _REPORT (simulating a separate 1-layer draft head install), then reuse Stage 3
        moe_grouped_verify._REPORT.clear()
        moe_grouped_verify._REPORT.update({"cut": moe_grouped_verify.CUT, "layers": 1, "bound": 1})
        s3_reuse = stage3_mod.install_moe_grouped_verify(layers, rows=(8, 24, 32), down_mode="auto")
        assert s3_reuse["reused_existing_binding"] is True
        assert s3_reuse["staged_nax_rows"] == tuple(range(5, 17)) + (32, 48)
        assert s3_reuse.get("staged_nax_declined") == sdecl_ext
    finally:
        moe_grouped_verify.reset_state()
        moe_grouped_verify._REPORT.update(saved_report)


@pytest.mark.parametrize("bits", [4, 8], ids=["q4", "q8"])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
def test_decoder_layer_dispatches_moe_grouped_verify_m17_to_m64(monkeypatch, bits: int, dtype: mx.Dtype):
    """Production DecoderLayer dispatches moe_grouped_verify (NOT stock argsort+gather_qmm) at M=17..64."""
    from mtplx.models.qwen4_exp import DecoderLayer

    layer = DecoderLayer.__new__(DecoderLayer)
    # Bypass nn.Module.__init__; populate only what DecoderLayer.__call__ touches.
    layer._no_grad = set()
    layer._training = False
    layer.is_linear = False

    def _hc(h, pending=None):
        mixed = h[:, :, :8]
        inject = mx.ones((h.shape[0], h.shape[1], 1), dtype=dtype)
        return mixed, h, inject

    layer.attn_hyper_connection = _hc
    layer.self_attn = lambda mixed, cache: mx.zeros_like(mixed)
    layer.mlp_hyper_connection = _hc

    class _FailOnStockMlp:
        def __init__(self):
            self._mtplx_moe_grouped_verify = (1, 2, 4, 8, 16, 17, 24, 32, 48, 64)
            self._mtplx_moe_grouped_dtype = dtype
            self._mtplx_moe_grouped_down_mode = "auto"
            self._mtplx_moe_grouped_packing = SimpleNamespace(
                routed_bits=bits, routed_group=64, has_shared=True
            )

        def __call__(self, x):
            raise AssertionError(
                f"DecoderLayer bailed out to stock mlp/gather_qmm at shape={x.shape} bits={bits} dtype={dtype}"
            )

    layer.mlp = _FailOnStockMlp()

    dispatched: list[tuple[int, mx.Dtype, bool]] = []

    def _record_forward(block, x, hyper=None, inject=None, *, down_mode="auto"):
        rows = int(x.size // x.shape[-1])
        dispatched.append((rows, x.dtype, hyper is None))
        return mx.zeros_like(x if hyper is None else hyper)

    monkeypatch.setattr(launch_cuts, "on_gpu", lambda: True)
    monkeypatch.setattr(moe_grouped_verify, "forward", _record_forward)

    for m in (17, 24, 32, 48, 64):
        hidden = mx.ones((m, 1, 16), dtype=dtype)
        out = DecoderLayer.__call__(
            layer,
            hidden,
            input_ids=None,
            ssm_mask=None,
            cache=None,
            defer_combine=False,
        )
        assert out.shape == hidden.shape
        out_defer = DecoderLayer.__call__(
            layer,
            hidden,
            input_ids=None,
            ssm_mask=None,
            cache=None,
            defer_combine=True,
        )
        assert isinstance(out_defer, tuple) and len(out_defer) == 2

    expected = [
        item
        for m in (17, 24, 32, 48, 64)
        for item in ((m, dtype, False), (m, dtype, True))
    ]
    assert dispatched == expected


def test_batch_mtp_checks_the_draft_head_but_never_the_trunk_while_a_group_waits(monkeypatch):
    """The trunk's 40 expert layers take seconds at a new width: the idle server checks those (group_rehearsal)."""
    from mtplx.batching.qwen4_mtp import _Runner

    bm = object.__new__(_Runner)
    bm.has_mtp_head = True
    trunk_lm = SimpleNamespace(model=SimpleNamespace(layers=[]), mtp=SimpleNamespace(layers=[]))
    bm.lm = trunk_lm
    fake_rt = SimpleNamespace(
        model=trunk_lm,
        _mtplx_moe_grouped_down_mode="hybrid",
        _mtplx_moe_grouped_proofs="fake-proofs",
    )
    hc_calls: list[int] = []
    driver = SimpleNamespace(
        state=SimpleNamespace(runtime=fake_rt),
        _maybe_extend_hc_verify_width=lambda rows: hc_calls.append(int(rows)),
    )
    moe_calls: list[tuple[str, tuple[int, ...], Any, Any]] = []

    def _stub_extend(target, rows, *, down_mode=None, proofs=None):
        who = "trunk" if target is fake_rt else ("draft" if target is trunk_lm.mtp else "other")
        moe_calls.append((who, tuple(int(r) for r in rows), down_mode, proofs))
        return {"extended": 1}

    monkeypatch.setattr(runtime_mod, "extend_qwen4_moe_grouped_verify", _stub_extend)

    # 1. Bucketed AR widths (depth=0): hyper-connections only; draft untouched.
    for bucket in (24, 32, 48, 64):
        bm._maybe_extend_verify_widths(driver, bucket, 0)
    assert hc_calls == [24, 32, 48, 64]
    assert moe_calls == []

    # 2. Wide MTP (depth > 0): the draft head's one layer extends both B and B*depth!
    hc_calls.clear()
    moe_calls.clear()
    bm._maybe_extend_verify_widths(driver, 8, 2)   # trunk=24, draft=(8, 16)
    bm._maybe_extend_verify_widths(driver, 16, 1)  # trunk=32, draft=(16,)
    bm._maybe_extend_verify_widths(driver, 16, 3)  # trunk=64, draft=(16, 48)
    assert hc_calls == [24, 8, 16, 32, 16, 64, 16, 48]
    assert moe_calls == [
        ("draft", (8, 16), "hybrid", "fake-proofs"),
        ("draft", (16,), "hybrid", "fake-proofs"),
        ("draft", (16, 48), "hybrid", "fake-proofs"),
    ]
