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
            for m in (16, 24, 32, 48, 64):
                assert hc_verify_read._engaged_dispatch_count(m, hc_verify_read.COMPILED) == 6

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
                assert hc_verify_read._engaged_dispatch_count(m, hc_verify_read.COMPILED) == 5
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

    # M <= 16 untouched on CPU (NAX off); M = 17..64 strictly 5 launches.
    assert hc_verify_read_q8.hc_verify_q8_dispatch_count(1) == 2
    assert hc_verify_read_q8.hc_verify_q8_dispatch_count(2) == 2
    for m in (3, 8, 16):
        assert hc_verify_read_q8.hc_verify_q8_dispatch_count(m) == 3
    for m in WIDTHS_Q8_WIDE:
        assert hc_verify_read_q8.hc_verify_q8_dispatch_count(m) == 5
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
    assert moe_staged_nax.MAX_ROWS == 64
    assert moe_staged_nax.MAX_PAIRS == 640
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
                for m in (2, 8, 16, 24, 32, 48, 64):
                    assert moe_staged_nax.serves(
                        m, h, ni, tk,
                        routed_mode=rm, routed_bits=rb, routed_group=rg,
                        down_mode=dm, down_bits=db, down_group=dg,
                        dtype=dtype,
                    ) is True
                assert moe_staged_nax.serves(
                    65, h, ni, tk,
                    routed_mode=rm, routed_bits=rb, routed_group=rg,
                    down_mode=dm, down_bits=db, down_group=dg,
                    dtype=dtype,
                ) is False
                assert moe_staged_nax.serves(
                    64, h, ni, 12,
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


def _wrap_hc_q8_wide_metal(
    kind: str,
    rows: int,
    dtype: Any,
    *,
    hc: int = 4,
    hidden: int = 2048,
    lowrank: int = 256,
    has_inject: bool = True,
) -> tuple[str, int]:
    st = "bfloat" if dtype == mx.bfloat16 else "half"
    hcd = hc * hidden
    threads = 256
    if kind == "norm":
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
        body = hc_verify_read_q8._NORM_SOURCE
    elif kind == "wide_down_gate":
        n_total = lowrank + (hc if has_inject else 0)
        hdr = (
            hc_verify_read_q8._HEADER
            + f"constant constexpr int HC __attribute__((unused)) = {hc};\n"
            + f"constant constexpr int LOWRANK __attribute__((unused)) = {lowrank};\n"
            + f"constant constexpr int N_TOTAL = {n_total};\n"
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
            + f"#define HC_HAS_INJECT {1 if has_inject else 0}\n"
        )
        params = [
            f"    const device {st}* down_raw [[buffer(0)]]",
            f"    device {st}* small_out [[buffer(1)]]",
        ]
        if has_inject:
            params.append(f"    device {st}* inject_out [[buffer(2)]]")
        params.append("    uint3 thread_position_in_grid [[thread_position_in_grid]]")
        body = hc_verify_read_q8._WIDE_DOWN_GATE_SOURCE
    elif kind == "wide_up_mix":
        hdr = (
            hc_verify_read_q8._HEADER
            + f"constant constexpr int HC = {hc};\n"
            + f"constant constexpr int D = {hidden};\n"
            + f"constant constexpr int HCD = {hcd};\n"
            + f"constant constexpr int ROWS = {rows};\n"
            + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        )
        params = [
            f"    const device {st}* up_raw [[buffer(0)]]",
            f"    const device {st}* normed [[buffer(1)]]",
            f"    device {st}* mixed [[buffer(2)]]",
            "    uint3 thread_position_in_grid [[thread_position_in_grid]]",
        ]
        body = hc_verify_read_q8._WIDE_UP_MIX_SOURCE
    else:
        raise ValueError(kind)
    full = (
        f"#include <metal_stdlib>\nusing namespace metal;\nusing T = {st};\n"
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        f"void mtplx_hc_q8_{kind}_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return full, threads


def test_offline_air_hc_dense_and_q8_all_metal_standards() -> None:
    units: list[tuple[str, str, str]] = []
    for dtype in (mx.float16, mx.bfloat16):
        stds = _stds_for_dtype(dtype)
        dt_tag = "f16" if dtype == mx.float16 else "bf16"
        # Dense HC (M=16, 24, 32, 48, 64)
        for m in WIDTHS_WIDE:
            for kind, inj in (("norm", True), ("down_gate_inject", True), ("down_gate_inject", False), ("up_mix_from_raw", True)):
                src, threads = _wrap_hc_dense_metal(kind, m, dtype, inject=inj)
                lbl = f"hc_dense_{kind}_m{m}_inj{int(inj)}_{dt_tag}"
                _assert_tg_bounds(src, threads, lbl)
                for std in stds:
                    units.append((lbl, std, src))
        # Q8 HC wide (M=17, 24, 32, 48, 64)
        for m in WIDTHS_Q8_WIDE:
            for kind, inj in (("norm", True), ("wide_down_gate", True), ("wide_down_gate", False), ("wide_up_mix", True)):
                src, threads = _wrap_hc_q8_wide_metal(kind, m, dtype, has_inject=inj)
                lbl = f"hc_q8_{kind}_m{m}_inj{int(inj)}_{dt_tag}"
                _assert_tg_bounds(src, threads, lbl)
                for std in stds:
                    units.append((lbl, std, src))
    compiled = _compile_batch(units)
    assert compiled == len(units) and compiled >= 100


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


def test_hc_dense_and_q8_cpu_math_exactness_m16_to_m64() -> None:
    """Verify HC dense (BF16/FP16) and HC Q8/g64 (BF16/FP16) wide path math on CPU."""
    hc, width, lowrank = 4, 128, 64
    hcd = hc * width
    eps = 1e-6

    for dtype in (mx.bfloat16, mx.float16):
        for rows in (16, 24, 32, 48, 64):
            keys = mx.random.split(mx.random.key(9000 + rows), 6)
            x = (mx.random.normal((rows, hcd), key=keys[0]) * 0.5).astype(dtype)
            norm_w = (1.0 + 0.1 * mx.random.normal((width,), key=keys[1])).astype(dtype)
            w_down = (mx.random.normal((lowrank, hcd), key=keys[2]) * 0.05).astype(dtype)
            w_up = (mx.random.normal((hcd, lowrank), key=keys[3]) * 0.05).astype(dtype)
            w_inject = (mx.random.normal((hc, hcd), key=keys[4]) * 0.05).astype(dtype)

            # RMSNorm over per-stream width
            x_s = x.reshape(rows, hc, width)
            normed_s = mx.fast.rms_norm(x_s, norm_w, eps)
            normed = normed_s.reshape(rows, hcd)

            # Stock GatedResidual reference
            ref_down = mx.matmul(normed.reshape(1, rows, hcd), w_down.T).reshape(rows, lowrank)
            ref_mix_in = nn.silu(ref_down / float(hc))
            ref_inj_raw = mx.matmul(normed.reshape(1, rows, hcd), w_inject.T).reshape(rows, hc)
            ref_inject = (2.0 * mx.sigmoid(ref_inj_raw / float(hc))).astype(dtype)
            ref_up = mx.matmul(ref_mix_in.reshape(1, rows, lowrank), w_up.T).reshape(rows, hc, width)
            ref_mixed = mx.mean(mx.sigmoid(ref_up) * normed_s, axis=-2).astype(dtype)

            # Mirror _tiled_m16_products elementwise epilogues (same matmuls + FP32 sigmoid)
            got_down = mx.matmul(normed.reshape(1, rows, hcd), w_down.T).reshape(rows, lowrank)
            got_mix_in = (
                (got_down.astype(mx.float32) * (1.0 / hc))
                * mx.sigmoid(got_down.astype(mx.float32) * (1.0 / hc))
            ).astype(dtype)
            got_inj_raw = mx.matmul(normed.reshape(1, rows, hcd), w_inject.T).reshape(rows, hc)
            got_inject = (2.0 * mx.sigmoid(got_inj_raw.astype(mx.float32) * (1.0 / hc))).astype(dtype)
            got_up = mx.matmul(got_mix_in.reshape(1, rows, lowrank), w_up.T).reshape(rows, hc, width)
            got_mixed = (
                mx.sum(mx.sigmoid(got_up.astype(mx.float32)) * normed_s.astype(mx.float32), axis=-2)
                * (1.0 / hc)
            ).astype(dtype)
            mx.eval(ref_mixed, got_mixed, ref_inject, got_inject)

            np.testing.assert_allclose(
                np.asarray(got_mixed.astype(mx.float32)),
                np.asarray(ref_mixed.astype(mx.float32)),
                rtol=2e-2 if dtype == mx.bfloat16 else 5e-3,
                atol=2e-2 if dtype == mx.bfloat16 else 5e-3,
            )
            np.testing.assert_allclose(
                np.asarray(got_inject.astype(mx.float32)),
                np.asarray(ref_inject.astype(mx.float32)),
                rtol=2e-2 if dtype == mx.bfloat16 else 5e-3,
                atol=2e-2 if dtype == mx.bfloat16 else 5e-3,
            )

            # Q8/g64 packed [w_down; w_inject] quantized_matmul CPU parity (M = 17..64)
            if rows >= 24:
                w_down_q, w_down_s, w_down_b = mx.quantize(w_down, group_size=64, bits=8)
                w_inj_q, w_inj_s, w_inj_b = mx.quantize(w_inject, group_size=64, bits=8)
                w_up_q, w_up_s, w_up_b = mx.quantize(w_up, group_size=64, bits=8)
                w1_q = mx.concatenate([w_down_q, w_inj_q], axis=0)
                w1_s = mx.concatenate([w_down_s, w_inj_s], axis=0)
                w1_b = mx.concatenate([w_down_b, w_inj_b], axis=0)

                # Separate Q8 reference vs fused w1[:n_total] wide path
                q_ref_d = mx.quantized_matmul(normed, w_down_q, w_down_s, w_down_b, transpose=True, group_size=64, bits=8)
                q_ref_i = mx.quantized_matmul(normed, w_inj_q, w_inj_s, w_inj_b, transpose=True, group_size=64, bits=8)
                q_wide_1 = mx.quantized_matmul(normed, w1_q, w1_s, w1_b, transpose=True, group_size=64, bits=8)
                q_wide_nomix = mx.quantized_matmul(normed, w1_q[:lowrank], w1_s[:lowrank], w1_b[:lowrank], transpose=True, group_size=64, bits=8)
                mx.eval(q_ref_d, q_ref_i, q_wide_1, q_wide_nomix)
                assert bool(mx.array_equal(mx.view(q_wide_1[:, :lowrank], mx.uint16), mx.view(q_ref_d, mx.uint16)).item())
                assert bool(mx.array_equal(mx.view(q_wide_1[:, lowrank:], mx.uint16), mx.view(q_ref_i, mx.uint16)).item())
                assert bool(mx.array_equal(mx.view(q_wide_nomix, mx.uint16), mx.view(q_ref_d, mx.uint16)).item())

                q_up = mx.quantized_matmul(got_mix_in, w_up_q, w_up_s, w_up_b, transpose=True, group_size=64, bits=8)
                mx.eval(q_up)
                assert tuple(q_up.shape) == (rows, hcd) and q_up.dtype == dtype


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

    def _fake_tiled(normed, w_down, w_up, w_inject, sigmoid, *, hc, eps):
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
