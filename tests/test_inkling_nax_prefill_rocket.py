"""CPU verification, offline Metal 4.0 compilation, and GPU parity tests for Inkling 2 Mini NAX prefill upgrades.

Covers:
1. Offline Metal 4.0 (`xcrun -sdk macosx metal -std=metal4.0 -fsyntax-only` and `-c`) compilation of:
   - `prompt_experts.PRODUCT_WIDE` (NVFP4 & MXFP8, 2x2 & 2x4, BF16 & FP16, rounded & fused SwiGLU / SwiGLU+quant)
   - `prompt_experts.PRODUCT_WIDE_AFFINE` & `prompt_experts.PRODUCT_SIMD`
   - `expert_fusion.QUANTIZE_MID` (NVFP4, BF16 & FP16)
   - `prompt_loop_nax.CONTROLLER_FG_MIX_NAX` (BF16, FP16, FP32 weights x state)
2. Pure-CPU (`MLX_DEFAULT_DEVICE=cpu`) unit & contract checks:
   - Occupancy fix: `nvfp4_lut` absent from M5 NAX `PRODUCT_WIDE` & `PRODUCT_WIDE_AFFINE`, preserved on M1/M2 `PRODUCT_SIMD`,
     and register-direct branchless `half2` NVFP4 nibble decode bit-exact across all 4,096 `(scale, nibble)` pairs.
   - Wider NAX tiling `SGM=2, SGN=4` (`64x128`) selection in `prompt_experts.tiling()` and fused SwiGLU eligibility/rollback.
   - `prompt_loop_nax` eligibility, rollback switch (`MTPLX_INKLING_PROMPT_LOOP_NAX=0`), and hardware/geometry gates.
   - RAM-aware `_prefill_chunk_size` (24/32/36 GiB -> 2048, 48/64/128 GiB -> 4096, tight budget/headroom -> 2048,
     explicit env & request-local override respected 100%) and tail-coalescing (`2342` -> 1 chunk, `4096` -> 1 chunk,
     `18515` -> balanced chunks with zero tiny tail).
3. GPU parity tests (skipped when running under `MLX_DEFAULT_DEVICE=cpu` or without Metal):
   - `CONTROLLER_FG_MIX_NAX` vs `model.Controller` (`max_abs <= 1e-4`, BF16/FP16/FP32, rows = 40, 700, 2048, 2342, 4096).
   - `PRODUCT_WIDE` `SGM=2, SGN=4` (`64x128`) and fused-SwiGLU `gate_up` vs `Experts.stock` (NVFP4 & MXFP8, BF16 & FP16).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import mlx.core as mx
import numpy as np
import pytest


GIB = 1024**3


def _gpu_available_for_parity() -> bool:
    if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
        return False
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _xcrun_metal_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    res = subprocess.run(
        ["xcrun", "-sdk", "macosx", "-find", "metal"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _compile_metal4(source: str, *, include_dir: Path) -> None:
    """Compile Metal 4.0 shader offline with zero errors and zero warnings (both -fsyntax-only and -c AIR)."""
    with tempfile.NamedTemporaryFile(suffix=".metal", mode="w", delete=False) as handle:
        handle.write(source)
        src_path = Path(handle.name)
    air_path = src_path.with_suffix(".air")
    try:
        syntax = subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-std=metal4.0",
                "-I",
                str(include_dir),
                "-fsyntax-only",
                str(src_path),
            ],
            capture_output=True,
            text=True,
        )
        assert syntax.returncode == 0, f"Metal 4.0 syntax failed:\n{syntax.stderr}"
        assert syntax.stderr.strip() == "", f"Metal 4.0 syntax warnings:\n{syntax.stderr}"

        codegen = subprocess.run(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-std=metal4.0",
                "-I",
                str(include_dir),
                "-c",
                str(src_path),
                "-o",
                str(air_path),
            ],
            capture_output=True,
            text=True,
        )
        assert codegen.returncode == 0, f"Metal 4.0 AIR codegen failed:\n{codegen.stderr}"
        assert codegen.stderr.strip() == "", f"Metal 4.0 AIR codegen warnings:\n{codegen.stderr}"
    finally:
        src_path.unlink(missing_ok=True)
        air_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 1. Offline Metal 4.0 compilation checks (no GPU execution)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
def test_metal4_offline_compile_prompt_experts_and_quantize_mid():
    from mtplx.kernels.library_headers import text
    from mtplx.models.inkling import expert_fusion as EF
    from mtplx.models.inkling.fast import prompt_experts as PE

    hdr, why = text("tensor_tiles")
    assert hdr is not None, f"tensor_tiles header missing: {why}"
    mlx_inc = Path(mx.__file__).resolve().parent / "include"

    # PRODUCT_WIDE rounded & fused SwiGLU (NVFP4 & MXFP8, 2x2, 4x2 & 2x4, bf16 & half)
    for fp4 in (True, False):
        for sgm, sgn in ((2, 2), (4, 2), (2, 4)):
            for ot in ("bfloat16_t", "half"):
                src_rounded = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{hdr}
using namespace mlx::steel;
{PE.DECODE}
{PE.DECODE_PART}
#define PROMPT_ROWMAP 1
#define ROUNDED_SCALED {int(fp4)}
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN, typename O>
kernel void k_wide_rounded(
    const device T* x [[buffer(0)]],
    const device uint* rowmap [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    const device float* outer [[buffer(6)]],
    const device float* expert_outer [[buffer(7)]],
    device O* y [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT_WIDE.replace(PE._STORE, PE._STORE_ROUNDED)}
}}
template [[host_name("k_wide_rounded_inst")]] kernel void k_wide_rounded<bfloat16_t, bfloat16_t, {"true" if fp4 else "false"}, 2304, 2304, 128, {sgm}, {sgn}, {ot}>(
    const device bfloat16_t*, const device uint*, const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, const device float*, const device float*, device {ot}*,
    uint3, uint3, uint);
"""
                _compile_metal4(src_rounded, include_dir=mlx_inc)

                body = PE.PRODUCT_WIDE_SWIGLU_NVFP4 if fp4 else PE.PRODUCT_WIDE_SWIGLU_MXFP8
                m_out_t = "bfloat16_t" if ot == "bfloat16_t" else "float"
                out_ptr_t = ot if fp4 else m_out_t
                extra_tmpl = "" if fp4 else ", typename M_OUT"
                extra_inst = "" if fp4 else f", {m_out_t}"
                src_swiglu = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{hdr}
using namespace mlx::steel;
{PE.DECODE}
{PE.DECODE_PART}
#define PROMPT_ROWMAP 1
#define GATE_CAP 4.0f
#define UP_CAP 25.0f
{PE.SWIGLU_EPILOGUE_HEADER}
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN, typename O{extra_tmpl}>
kernel void k_wide_swiglu(
    const device T* x [[buffer(0)]],
    const device uint* rowmap [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    const device float* outer [[buffer(6)]],
    const device float* expert_outer [[buffer(7)]],
    device {out_ptr_t}* y [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{body}
}}
template [[host_name("k_wide_swiglu_inst")]] kernel void k_wide_swiglu<bfloat16_t, bfloat16_t, {"true" if fp4 else "false"}, 2304, 2304, 128, {sgm}, {sgn}, {ot}{extra_inst}>(
    const device bfloat16_t*, const device uint*, const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, const device float*, const device float*, device {out_ptr_t}*,
    uint3, uint3, uint, uint);
"""
                _compile_metal4(src_swiglu, include_dir=mlx_inc)

    # PRODUCT (narrow, unrounded + rounded)
    src_narrow = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{hdr}
using namespace mlx::steel;
{PE.DECODE}
#define PROMPT_ROWMAP 1
#define ROUNDED_SCALED 0
template <typename T, typename W, bool FP4, int K, int N, int E, typename O>
kernel void k_narrow_rounded(
    const device T* x [[buffer(0)]],
    const device uint* rowmap [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    device O* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT.replace(PE._STORE, PE._STORE_ROUNDED)}
}}
template [[host_name("k_narrow_rounded_inst")]] kernel void k_narrow_rounded<bfloat16_t, bfloat16_t, false, 2304, 2304, 128, bfloat16_t>(
    const device bfloat16_t*, const device uint*, const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, device bfloat16_t*, uint3, uint3, uint);
"""
    _compile_metal4(src_narrow, include_dir=mlx_inc)

    # Parallel 3-stage counting sort kernels (SORT_HIST, SORT_SCAN, SORT_SCATTER) + single-TG SORT
    src_sort = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
template <int E>
kernel void k_sort_hist(
    const device uint* experts [[buffer(0)]],
    device int* block_counts [[buffer(1)]],
    constant const int* experts_shape [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PE.SORT_HIST}
}}
template <int E, int BM>
kernel void k_sort_scan(
    const device int* block_counts [[buffer(0)]],
    device int* block_offsets [[buffer(1)]],
    device int* tiles [[buffer(2)]],
    device int* starts [[buffer(3)]],
    constant const int* block_counts_shape [[buffer(4)]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint3 threads_per_threadgroup [[threads_per_threadgroup]]
) {{
{PE.SORT_SCAN}
}}
template <int E, int TOP>
kernel void k_sort_scatter(
    const device uint* experts [[buffer(0)]],
    const device int* starts [[buffer(1)]],
    const device int* block_offsets [[buffer(2)]],
    device uint* order [[buffer(3)]],
    device uint* rows [[buffer(4)]],
    device uint* sorted_experts [[buffer(5)]],
    device uint* inverse [[buffer(6)]],
    constant const int* experts_shape [[buffer(7)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PE.SORT_SCATTER}
}}
template [[host_name("k_sort_hist_inst")]] kernel void k_sort_hist<128>(
    const device uint*, device int*, constant const int*, uint3, uint3);
template [[host_name("k_sort_scan_inst")]] kernel void k_sort_scan<128, 128>(
    const device int*, device int*, device int*, device int*, constant const int*, uint3, uint, uint, uint3);
template [[host_name("k_sort_scatter_inst")]] kernel void k_sort_scatter<128, 8>(
    const device uint*, const device int*, const device int*, device uint*, device uint*, device uint*, device uint*,
    constant const int*, uint3, uint3);
"""
    _compile_metal4(src_sort, include_dir=mlx_inc)

    # PRODUCT_WIDE_AFFINE
    src_affine = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{hdr}
using namespace mlx::steel;
{PE.DECODE}
{PE.DECODE_PART}
{PE.DECODE_AFFINE}
#define PROMPT_ROWMAP 0
#define ROUNDED_SCALED 0
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN, typename O>
kernel void k_wide_affine(
    const device T* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device T* s [[buffer(2)]],
    const device T* b [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    device O* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT_WIDE_AFFINE.replace(PE._STORE, PE._STORE_ROUNDED)}
}}
template [[host_name("k_wide_affine_inst")]] kernel void k_wide_affine<bfloat16_t, bfloat16_t, true, 2304, 2304, 1, 2, 2, bfloat16_t>(
    const device bfloat16_t*, const device uint8_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device int*, const device int*, device bfloat16_t*, uint3, uint3, uint);
"""
    _compile_metal4(src_affine, include_dir=mlx_inc)

    # PRODUCT_SIMD (M1-M4 path still compiles cleanly with nvfp4_lut)
    src_simd = f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#include "mlx/backend/metal/kernels/utils.h"
{PE.DECODE}
#define PROMPT_ROWMAP 1
#define SIMD_ROUNDED 1
#define ROUNDED_SCALED 1
template <typename T, bool FP4, int K, int N, int E, typename O>
kernel void k_simd(
    const device T* x [[buffer(0)]],
    const device uint* rowmap [[buffer(1)]],
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    const device float* outer [[buffer(6)]],
    const device float* expert_outer [[buffer(7)]],
    device O* y [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT_SIMD}
}}
template [[host_name("k_simd_inst")]] kernel void k_simd<bfloat16_t, true, 2304, 2304, 128, bfloat16_t>(
    const device bfloat16_t*, const device uint*, const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, const device float*, const device float*, device bfloat16_t*,
    uint3, uint3, uint);
"""
    _compile_metal4(src_simd, include_dir=mlx_inc)

    # QUANTIZE_MID (NVFP4 bf16 & half)
    for ot in ("bfloat16_t", "half"):
        src_qm = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{EF.HEADER}
constexpr constant int THREADS = {EF.THREADS};
#define FP4 1
#define OPERAND bfloat16_t
template <typename T, int W, int E>
kernel void k_qmid(
    const device T* raw [[buffer(0)]],
    device bfloat16_t* values [[buffer(1)]],
    device float* mid_outer [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{EF.QUANTIZE_MID}
}}
template [[host_name("k_qmid_inst")]] kernel void k_qmid<{ot}, 1152, 3>(
    const device {ot}*, device bfloat16_t*, device float*, uint3, uint3, uint, uint);
"""
        _compile_metal4(src_qm, include_dir=mlx_inc)


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
@pytest.mark.parametrize(
    "st,wt,mt",
    [
        ("bfloat16_t", "bfloat16_t", "bfloat16_t"),
        ("half", "half", "half"),
        ("float", "float", "float"),
        ("bfloat16_t", "float", "float"),
        ("float", "bfloat16_t", "float"),
        ("half", "float", "float"),
    ],
)
def test_metal4_offline_compile_prompt_loop_nax(st: str, wt: str, mt: str):
    from mtplx.kernels.library_headers import text
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    hdr, why = text("tensor_tiles")
    assert hdr is not None, f"tensor_tiles header missing: {why}"
    mlx_inc = Path(mx.__file__).resolve().parent / "include"

    src = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{hdr}
using namespace mlx::steel;
template <typename MT, int D, int NS, int SRC, int NM, int MSG>
kernel void k_fg_nax(
    const device {st}* state [[buffer(0)]],
    const device {wt}* fw [[buffer(1)]],
    const device {wt}* gw [[buffer(2)]],
    const device float* x [[buffer(3)]],
    const device float* msg [[buffer(4)]],
    device float* h [[buffer(5)]],
    constant const int* state_shape [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PLN.CONTROLLER_FG_MIX_NAX}
}}
template [[host_name("k_fg_nax_inst")]] kernel void k_fg_nax<{mt}, 2304, 3, 1, 4, 2>(
    const device {st}*, const device {wt}*, const device {wt}*, const device float*, const device float*,
    device float*, constant const int*, uint3, uint);
template <typename MT, int D, int NS, int NM>
kernel void k_fg_nax3(
    const device {st}* s0 [[buffer(0)]],
    const device {st}* s1 [[buffer(1)]],
    const device {st}* s2 [[buffer(2)]],
    const device {wt}* fw0 [[buffer(3)]],
    const device {wt}* fw1 [[buffer(4)]],
    const device {wt}* fw2 [[buffer(5)]],
    const device {wt}* gw0 [[buffer(6)]],
    const device {wt}* gw1 [[buffer(7)]],
    const device {wt}* gw2 [[buffer(8)]],
    const device float* x [[buffer(9)]],
    const device float* msg [[buffer(10)]],
    device float* h0 [[buffer(11)]],
    device float* h1 [[buffer(12)]],
    device float* h2 [[buffer(13)]],
    constant const int* s0_shape [[buffer(14)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PLN.CONTROLLER_FG_MIX_NAX_3}
}}
template [[host_name("k_fg_nax3_ns1")]] kernel void k_fg_nax3<{mt}, 2304, 1, 4>(
    const device {st}*, const device {st}*, const device {st}*,
    const device {wt}*, const device {wt}*, const device {wt}*,
    const device {wt}*, const device {wt}*, const device {wt}*,
    const device float*, const device float*,
    device float*, device float*, device float*,
    constant const int*, uint3, uint);
template [[host_name("k_fg_nax3_ns3")]] kernel void k_fg_nax3<{mt}, 2304, 3, 4>(
    const device {st}*, const device {st}*, const device {st}*,
    const device {wt}*, const device {wt}*, const device {wt}*,
    const device {wt}*, const device {wt}*, const device {wt}*,
    const device float*, const device float*,
    device float*, device float*, device float*,
    constant const int*, uint3, uint);
"""
    _compile_metal4(src, include_dir=mlx_inc)


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
def test_metal4_offline_compile_prompt_loop_norms_and_prompt_flash():
    from mtplx.kernels.library_headers import text
    from mtplx.models.inkling.fast import prompt_flash as PF
    from mtplx.models.inkling.fast import prompt_loop as PL

    mlx_inc = Path(mx.__file__).resolve().parent / "include"
    tpg = PL._threads(2304)
    eps_bits = PL._f32_bits(1e-6)

    # prompt_loop: CONTROLLER_INPUTS, CONTROLLER_INPUTS_3 (NS=1 & NS=3), INPUT_NORMS (PACKED=0 & 1)
    for ot in ("bfloat16_t", "half"):
        src_loop = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{PL._RMS}
template <typename M, int D, int NS, int SRC, int NM, int MSG, uint EPS, int TPG>
kernel void k_inputs(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device M* mixed [[buffer(2)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.CONTROLLER_INPUTS}
}}
template <typename M, int D, int NS, int NM, uint EPS, int TPG>
kernel void k_inputs3(
    const device float* x [[buffer(0)]],
    const device float* msg [[buffer(1)]],
    device M* m0 [[buffer(2)]],
    device M* m1 [[buffer(3)]],
    device M* m2 [[buffer(4)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.CONTROLLER_INPUTS_3}
}}
template <typename T, int D, int NS, bool PACKED, uint EPS, int TPG>
kernel void k_norms(
    const device float* h0 [[buffer(0)]],
    const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]],
    const device T* g0 [[buffer(3)]],
    const device T* g1 [[buffer(4)]],
    const device T* g2 [[buffer(5)]],
    device T* out0 [[buffer(6)]],
    device T* out1 [[buffer(7)]],
    device T* out2 [[buffer(8)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PL.INPUT_NORMS}
}}
template [[host_name("k_inputs_inst")]] kernel void k_inputs<{ot}, 2304, 1, 0, 4, 3, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device {ot}*, uint3, uint, uint);
template [[host_name("k_inputs3_ns1")]] kernel void k_inputs3<{ot}, 2304, 1, 4, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
template [[host_name("k_inputs3_ns3")]] kernel void k_inputs3<{ot}, 2304, 3, 4, {eps_bits}u, {tpg}>(
    const device float*, const device float*, device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
template [[host_name("k_norms_p0")]] kernel void k_norms<{ot}, 2304, 3, false, {eps_bits}u, {tpg}>(
    const device float*, const device float*, const device float*,
    const device {ot}*, const device {ot}*, const device {ot}*,
    device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
template [[host_name("k_norms_p1")]] kernel void k_norms<{ot}, 2304, 3, true, {eps_bits}u, {tpg}>(
    const device float*, const device float*, const device float*,
    const device {ot}*, const device {ot}*, const device {ot}*,
    device {ot}*, device {ot}*, device {ot}*, uint3, uint, uint);
"""
        _compile_metal4(src_loop, include_dir=mlx_inc)

    # prompt_flash: _SOURCE and _SOURCE_PASS (sliding WINDOW=1024 & global WINDOW=0, TG_M=3 & 6, gated & plain)
    hdr, why = text("tensor_tiles")
    assert hdr is not None, f"tensor_tiles header missing: {why}"
    for gated in (False, True):
        gate_row = (
            "#define INK_GATE_ROW const device T* gp = gate + (size_t(qrow[rp]) * size_t(HQ) + "
            "size_t(head)) * size_t(D) + size_t(fc);\n"
            if gated
            else "#define INK_GATE_ROW\n"
        )
        gate_arg = ", const device T* gate [[buffer(11)]]" if gated else ""
        gate_pass_arg = ", const device T* gate [[buffer(17)]]" if gated else ""
        gate_sig = ", const device bfloat16_t*" if gated else ""
        src_flash = f"""
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
{hdr}
{PF._HEADER}
{PF._RESULT_GATED if gated else PF._RESULT}
{gate_row}
template <typename T, int G, int TG_M, int HQ, int WINDOW, int EXTENT, uint SCALE, bool TGBAR>
kernel void k_flash(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* prof [[buffer(3)]],
    const device T* sink [[buffer(4)]],
    const device int* params [[buffer(5)]],
    device T* out [[buffer(6)]],
    constant const int64_t* q_strides [[buffer(7)]],
    constant const int64_t* k_strides [[buffer(8)]],
    constant const int64_t* v_strides [[buffer(9)]],
    constant const int64_t* prof_strides [[buffer(10)]],
    constant const int64_t* sink_strides [[buffer(12)]]{gate_arg},
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PF._SOURCE}
}}
template <typename T, int G, int TG_M, int HQ, int WINDOW, int EXTENT, uint SCALE, bool TGBAR, int PASS_MODE>
kernel void k_flash_pass(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* prof [[buffer(3)]],
    const device T* sink [[buffer(4)]],
    const device int* params [[buffer(5)]],
    const device float* in_acc [[buffer(6)]],
    const device float* in_max [[buffer(7)]],
    const device float* in_sum [[buffer(8)]],
    device T* out [[buffer(9)]],
    device float* out_acc [[buffer(10)]],
    device float* out_max [[buffer(11)]],
    device float* out_sum [[buffer(12)]],
    constant const int64_t* q_strides [[buffer(13)]],
    constant const int64_t* k_strides [[buffer(14)]],
    constant const int64_t* v_strides [[buffer(15)]],
    constant const int64_t* prof_strides [[buffer(16)]],
    constant const int64_t* sink_strides [[buffer(18)]]{gate_pass_arg},
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]
) {{
{PF._SOURCE_PASS}
}}
template [[host_name("k_flash_win_tg6")]] kernel void k_flash<bfloat16_t, 3, 6, 24, 1024, 1024, {PF.SCALE_BITS}u, true>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device int*, device bfloat16_t*,
    constant const int64_t*, constant const int64_t*, constant const int64_t*, constant const int64_t*,
    constant const int64_t*{gate_sig}, uint3, uint3);
template [[host_name("k_flash_glob_tg3")]] kernel void k_flash<bfloat16_t, 3, 3, 24, 0, 1024, {PF.SCALE_BITS}u, true>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device int*, device bfloat16_t*,
    constant const int64_t*, constant const int64_t*, constant const int64_t*, constant const int64_t*,
    constant const int64_t*{gate_sig}, uint3, uint3);
template [[host_name("k_flash_pass2")]] kernel void k_flash_pass<bfloat16_t, 3, 6, 24, 0, 1024, {PF.SCALE_BITS}u, true, 2>(
    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device bfloat16_t*, const device int*, const device float*, const device float*, const device float*,
    device bfloat16_t*, device float*, device float*, device float*,
    constant const int64_t*, constant const int64_t*, constant const int64_t*, constant const int64_t*,
    constant const int64_t*{gate_sig}, uint3, uint3);
"""
        _compile_metal4(src_flash, include_dir=mlx_inc)


# ---------------------------------------------------------------------------
# 2. Pure-CPU tests (occupancy fix, tiling, SwiGLU gates, loop_nax gates, chunking)
# ---------------------------------------------------------------------------


def test_product_wide_removes_tg_lut_and_half2_decode_is_bit_exact():
    from mtplx.models.inkling.fast import prompt_experts as PE

    # M5 NAX PRODUCT_WIDE must NOT allocate 2 KB threadgroup nvfp4_lut (occupancy regression);
    # M1/M2 PRODUCT_SIMD keeps nvfp4_lut strictly for non-NAX GPUs.
    assert "nvfp4_lut" not in PE.PRODUCT_WIDE
    assert "nvfp4_lut" not in PE.PRODUCT_WIDE_AFFINE
    assert "nvfp4_lut" not in PE.PRODUCT_WIDE_SWIGLU_NVFP4
    assert "nvfp4_lut" not in PE.PRODUCT_WIDE_SWIGLU_MXFP8
    assert "nvfp4_lut" in PE.PRODUCT_SIMD
    assert "as_type<half2>" in PE.DECODE_PART
    assert "mtplx_e2m1_table" in PE.DECODE

    mag = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

    def e2m1(code: int) -> float:
        v = mag[code & 7]
        return -v if (code & 8) else v

    def e4m3(code: int) -> float:
        m = code & 0x7F
        if m < 8:
            v = float(m) * 0.001953125
        else:
            bits = (((m >> 3) + 120) << 23) | ((m & 7) << 20)
            v = struct.unpack("<f", struct.pack("<I", bits))[0]
        return -v if (code & 0x80) else v

    for sc in range(256):
        s = np.float32(e4m3(sc))
        s16k = np.float32(s * np.float32(16384.0))
        for nib in range(16):
            ref = np.float32(s * np.float32(e2m1(nib)))
            hbits = ((nib & 7) << 9) | ((nib & 8) << 12)
            hval = np.frombuffer(struct.pack("<H", hbits), dtype=np.float16)[0]
            got = np.float32(s16k * np.float32(hval))
            assert struct.pack("<f", float(ref)) == struct.pack("<f", float(got)), (sc, nib)


    # Also verify branchless half2 MXFP8 E4M3 unpack is bit-exact across ALL 65,536 (e8m0, e4m3) pairs!
    def e8m0(code: int) -> np.float32:
        bits = 0x00400000 if code == 0 else (code << 23)
        return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]

    with np.errstate(over="ignore", invalid="ignore"):
        for sc in range(256):
            s_val = e8m0(sc)
            s_256 = np.float32(s_val * np.float32(256.0)) if sc < 247 else np.float32(0.0)
            for code in range(256):
                ref = np.float32(s_val * np.float32(e4m3(code)))
                hbits = ((code & 0x7F) << 7) | ((code & 0x80) << 8)
                hval = np.float32(np.frombuffer(struct.pack("<H", hbits), dtype=np.float16)[0])
                if sc < 247:
                    got = np.float32(s_256 * hval)
                else:
                    got = np.float32(s_val * np.float32(hval * np.float32(256.0)))
                if np.isnan(ref) and np.isnan(got):
                    continue
                assert struct.pack("<f", float(ref)) == struct.pack("<f", float(got)), (sc, code, ref, got)


def test_prompt_experts_tiling_selects_2x4_for_weight_reuse_and_respects_overrides(monkeypatch):
    from mtplx.models.inkling.fast import prompt_experts as PE

    monkeypatch.delenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", raising=False)
    # 512 rows x 8 = 4096 pairs across 128 experts (32 pairs/expert < 80) -> 2x2
    assert PE.tiling(512 * 8, 128, n_out=2304) == (64, (2, 2))
    # 2048/2335/4096 rows x 8 across 128 experts (>= 80 pairs/expert) -> 2x4 (64x128)
    assert PE.tiling(2048 * 8, 128, n_out=2304) == (64, (2, 4))
    assert PE.tiling(2335 * 8, 128, n_out=2304) == (64, (2, 4))
    assert PE.tiling(4096 * 8, 128, n_out=2304) == (64, (2, 4))
    # n_out=192 is not divisible by 32*4=128 -> falls back cleanly to 2x2
    assert PE.tiling(2048 * 8, 128, n_out=192) == (64, (2, 2))
    # Backward-compatible 2-argument call works identically with WIDE_PLAN
    assert PE.tiling(16384, 128) == (64, (2, 4))
    assert PE.tiling(4096, 128) == (64, (2, 2))
    # Explicit env overrides always win (including 4x2, 2x2, narrow)
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", "4x2")
    assert PE.tiling(2335 * 8, 128, n_out=2304) == (128, (4, 2))
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", "2x2")
    assert PE.tiling(4096 * 8, 128, n_out=2304) == (64, (2, 2))
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", "narrow")
    assert PE.tiling(4096 * 8, 128, n_out=2304) == (64, None)


def test_prompt_experts_parallel_sort_plan_and_algorithm_contract():
    from mtplx.models.inkling.fast import prompt_experts as PE

    # Tiny pair counts or >256 experts fall back to single-TG; prompt chunks take parallel 3-stage scatter
    assert PE.sort_pairs_plan(320, 128) == ("single", 1, 0)
    assert PE.sort_pairs_plan(18680, 512) == ("single", 1, 0)
    assert PE.sort_pairs_plan(4096, 128) == ("parallel", 16, 128)
    assert PE.sort_pairs_plan(18680, 128) == ("parallel", 73, 128)
    assert PE.sort_pairs_plan(32768, 128) == ("parallel", 128, 128)
    assert PE.sort_pairs_plan(2048, 40) == ("parallel", 8, 64)

    # Exact CPU reference simulation of the 3-stage parallel counting sort on skewed/empty/partial-block data
    rng = np.random.default_rng(42)
    for pairs, n_experts, bm in ((18680, 128, 128), (4099, 128, 64), (1025, 40, 128)):
        # Skewed routing with empty experts (only ~75% of experts receive tokens)
        active = rng.choice(n_experts, size=max(1, (n_experts * 3) // 4), replace=False)
        probs = rng.dirichlet(np.full(len(active), 0.7))
        experts = rng.choice(active, size=pairs, p=probs).astype(np.uint32)
        mode, n_blocks, scan_threads = PE.sort_pairs_plan(pairs, n_experts)
        assert mode == "parallel" and scan_threads <= 256

        # Stage 1 (SORT_HIST)
        block_counts = np.zeros((n_blocks, n_experts), dtype=np.int32)
        for b in range(n_blocks):
            lo = b * PE.SORT_BLOCK_PAIRS
            hi = min(pairs, lo + PE.SORT_BLOCK_PAIRS)
            np.add.at(block_counts[b], experts[lo:hi], 1)

        # Stage 2 (SORT_SCAN)
        block_offsets = np.zeros_like(block_counts)
        totals = np.zeros(n_experts, dtype=np.int32)
        for e in range(n_experts):
            running = 0
            for b in range(n_blocks):
                block_offsets[b, e] = running
                running += int(block_counts[b, e])
            totals[e] = running
        starts = np.zeros(n_experts + 1, dtype=np.int32)
        starts[1:] = np.cumsum(totals)
        tiles = np.zeros(n_experts + 1, dtype=np.int32)
        tiles[1:] = np.cumsum((totals + bm - 1) // bm)

        # Stage 3 (SORT_SCATTER)
        order = np.empty(pairs, dtype=np.uint32)
        rows = np.empty(pairs, dtype=np.uint32)
        sorted_experts = np.empty(pairs, dtype=np.uint32)
        inverse = np.empty(pairs, dtype=np.uint32)
        for b in range(n_blocks):
            cursor = (starts[:n_experts] + block_offsets[b]).astype(np.uint32).copy()
            lo = b * PE.SORT_BLOCK_PAIRS
            hi = min(pairs, lo + PE.SORT_BLOCK_PAIRS)
            for p in range(lo, hi):
                e = int(experts[p])
                at = int(cursor[e])
                cursor[e] += 1
                order[at] = p
                rows[at] = p // 8
                sorted_experts[at] = e
                inverse[p] = at

        assert np.array_equal(np.sort(order), np.arange(pairs, dtype=np.uint32))
        assert np.all(sorted_experts[1:] >= sorted_experts[:-1])
        assert np.array_equal(sorted_experts, experts[order])
        assert np.array_equal(rows, order // 8)
        assert np.array_equal(inverse[order], np.arange(pairs, dtype=np.uint32))
        assert starts[0] == 0 and starts[n_experts] == pairs
        assert np.array_equal(starts[1:] - starts[:-1], totals)
        assert np.array_equal(tiles[1:] - tiles[:-1], (totals + bm - 1) // bm)


def test_prompt_loop_threads_occupancy_and_flash_default_tgm(monkeypatch):
    from mtplx.models.inkling.fast import prompt_flash as PF
    from mtplx.models.inkling.fast import prompt_loop as PL
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    # All norm threadgroup sizes stay <= 256 (high occupancy, 1-barrier reduction, zero launch_limits probe)
    assert PL._threads(2304) == 192  # 6 simdgroups x 3 exact 128-elem chunks = 2304
    for width in (128, 256, 512, 768, 1024, 1536, 2048, 2304, 3072, 4096):
        tpg = PL._threads(width)
        assert 32 <= tpg <= 256 and tpg % 32 == 0
    assert "float4" in PL.CONTROLLER_INPUTS and "float4" in PL.CONTROLLER_INPUTS_3
    assert "if (NS == 1)" in PL.CONTROLLER_INPUTS_3

    # Verify prompt_loop_nax src/msg_idx bounds guard prevents NS=1 OOB regressions
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.delenv(PLN.ENV_SWITCH, raising=False)
        monkeypatch.setattr(PLN, "available", lambda: (True, None))
        st = mx.zeros((40, 64), dtype=mx.bfloat16)
        w = mx.zeros((2304, 64), dtype=mx.bfloat16)
        x_ns1 = mx.zeros((40, 1, 2304), dtype=mx.float32)
        msg = mx.zeros((40, 4, 2304), dtype=mx.float32)
        with pytest.raises(ValueError, match="out of range for NS=1"):
            PLN.controller_fg_mix_nax(st, w, w, x_ns1, 1, msg, 1)
        with pytest.raises(ValueError, match="out of range for NM=4"):
            PLN.controller_fg_mix_nax(st, w, w, x_ns1, 0, msg, 4)
        assert "threadgroup " not in PLN.CONTROLLER_FG_MIX_NAX_3
        assert "threadgroup_barrier" not in PLN.CONTROLLER_FG_MIX_NAX_3
    finally:
        mx.set_default_device(prev)

    # prompt_flash default_tg_m promotes 3 -> 6 on tensor units at >= 1024 rows and honors env override
    monkeypatch.delenv("MTPLX_INKLING_PROMPT_FLASH_TGM", raising=False)
    assert PF.default_tg_m(512, 3, launch_form="tensor") == 3
    assert PF.default_tg_m(1024, 3, launch_form="tensor") == 6
    assert PF.default_tg_m(2335, 3, launch_form="tensor") == 6
    assert PF.default_tg_m(4096, 3, launch_form="tensor") == 6
    assert PF.default_tg_m(2335, 3, launch_form="simd") == 3
    assert PF.default_tg_m(2335, 4, launch_form="tensor") == 3  # 6 % 4 != 0
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_FLASH_TGM", "3")
    assert PF.default_tg_m(2335, 3, launch_form="tensor") == 3
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_FLASH_TGM", "12")
    assert PF.default_tg_m(512, 3, launch_form="tensor") == 12


def test_prompt_experts_fused_swiglu_eligibility_and_rollback(monkeypatch):
    from mtplx.models.inkling.fast import prompt_experts as PE

    monkeypatch.delenv(PE.FUSED_SWIGLU_ENV, raising=False)
    assert PE.fused_swiglu_enabled() is True
    assert PE.fused_swiglu_eligible(2304, True, (2, 2)) is True
    assert PE.fused_swiglu_eligible(2304, True, (2, 4)) is True
    assert PE.fused_swiglu_eligible(2304, False, (2, 2)) is True
    assert PE.fused_swiglu_eligible(2304, False, (2, 4)) is True
    # Narrow tiling (wide=None) declined cleanly
    assert PE.fused_swiglu_eligible(2304, True, None) is False
    # Odd SGN declined for MXFP8 (requires 32-element block = 64 gate_up columns)
    assert PE.fused_swiglu_eligible(2304, False, (2, 3)) is False
    # Odd SGN still valid for NVFP4 (writes [pairs, N/2] without cross-simdgroup quant)
    assert PE.fused_swiglu_eligible(96 * 3, True, (2, 3)) is True
    # Non-divisible n_out declined
    assert PE.fused_swiglu_eligible(2300, True, (2, 4)) is False
    # Rollback switch disables both formats
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv(PE.FUSED_SWIGLU_ENV, off)
        assert PE.fused_swiglu_enabled() is False
        assert PE.fused_swiglu_eligible(2304, True, (2, 4)) is False
        assert PE.fused_swiglu_eligible(2304, False, (2, 4)) is False


def test_prompt_loop_nax_eligibility_and_rollback(monkeypatch):
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        monkeypatch.delenv(PLN.ENV_SWITCH, raising=False)
        assert PLN.enabled() is True
        # CPU device cleanly reports unavailable ("cpu")
        assert PLN.available() == (False, "cpu")
        # Rollback switch disables immediately
        monkeypatch.setenv(PLN.ENV_SWITCH, "0")
        assert PLN.enabled() is False
        assert PLN.available() == (False, "disabled")

        # Simulate NAX availability to verify all shape/dtype eligibility gates on CPU
        monkeypatch.delenv(PLN.ENV_SWITCH, raising=False)
        monkeypatch.setattr(PLN, "available", lambda: (True, None))
        for wt_dt in (mx.bfloat16, mx.float16, mx.float32):
            state = mx.zeros((40, 64), dtype=wt_dt)
            fw = mx.zeros((2304, 64), dtype=wt_dt)
            gw = mx.zeros((2304, 64), dtype=wt_dt)
            x = mx.zeros((40, 3, 2304), dtype=mx.float32)
            msg = mx.zeros((40, 4, 2304), dtype=mx.float32)
            assert PLN.eligible(state, fw, gw, x, msg) == (True, None)

        # Geometry & dtype refusals
        ok_state = mx.zeros((40, 64), dtype=mx.bfloat16)
        ok_w = mx.zeros((2304, 64), dtype=mx.bfloat16)
        ok_x = mx.zeros((40, 1, 2304), dtype=mx.float32)
        ok_m = mx.zeros((40, 4, 2304), dtype=mx.float32)
        assert PLN.eligible(mx.zeros((40, 32), dtype=mx.bfloat16), ok_w, ok_w, ok_x, ok_m) == (False, "rank")
        assert PLN.eligible(
            ok_state,
            mx.zeros((100, 64), dtype=mx.bfloat16),
            mx.zeros((100, 64), dtype=mx.bfloat16),
            mx.zeros((40, 1, 100), dtype=mx.float32),
            mx.zeros((40, 4, 100), dtype=mx.float32),
        ) == (False, "width")
        assert PLN.eligible(
            ok_state, ok_w, mx.zeros((2304, 64), dtype=mx.float32), ok_x, ok_m
        ) == (False, "weight_dtype")
        assert PLN.eligible(
            ok_state, ok_w, ok_w, mx.zeros((40, 1, 2304), dtype=mx.bfloat16), ok_m
        ) == (False, "stream_dtype")

        # Verify precision resolution never truncates FP32
        assert PLN._resolve_matmul_dtype(mx.bfloat16, mx.bfloat16, None) == mx.bfloat16
        assert PLN._resolve_matmul_dtype(mx.float16, mx.float16, None) == mx.float16
        assert PLN._resolve_matmul_dtype(mx.bfloat16, mx.float32, None) == mx.float32
        assert PLN._resolve_matmul_dtype(mx.float32, mx.bfloat16, None) == mx.float32
        assert PLN._resolve_matmul_dtype(mx.bfloat16, mx.bfloat16, mx.float32) == mx.float32
        assert "threadgroup " not in PLN.CONTROLLER_FG_MIX_NAX
        assert "threadgroup_barrier" not in PLN.CONTROLLER_FG_MIX_NAX
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize(
    "ram_gib,expected",
    [
        (24, 2048),
        (32, 2048),
        (36, 2048),
        (48, 4096),
        (64, 4096),
        (128, 4096),
    ],
)
def test_ram_aware_prefill_chunk_size_tiers(monkeypatch, ram_gib: int, expected: int):
    import mtplx.generation as gen
    import mtplx.memory_plan as mp
    import mtplx.nax_detect as nax_detect

    for key in (
        "MTPLX_PREFILL_CHUNK_SIZE",
        "MTPLX_PREFILL_CHUNK_SIZE_DENSE",
        "MTPLX_PREFILL_CHUNK_SIZE_REPAGE",
        "MTPLX_MEMORY_BUDGET",
        "MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS",
        "MTPLX_DENSE_KV_BYTES_PER_TOKEN",
        "MTPLX_DENSE_KV_BYTES_PER_TOKEN_DERIVED",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
    monkeypatch.setattr(mp, "detect_iogpu_wired_limit_bytes", lambda: None)
    monkeypatch.setattr(mp, "detect_total_ram_bytes", lambda: ram_gib * GIB)
    # Simulate an ~18 GiB loaded model so 48 GiB has ~18 GiB headroom (usable 36 GiB - 18 GiB).
    monkeypatch.setattr(mx, "get_active_memory", lambda: 18 * GIB)
    assert gen._prefill_chunk_size() == expected


def test_ram_aware_prefill_chunk_size_respects_budget_headroom_env_and_override(monkeypatch):
    import mtplx.generation as gen
    import mtplx.memory_plan as mp
    import mtplx.nax_detect as nax_detect

    for key in (
        "MTPLX_PREFILL_CHUNK_SIZE",
        "MTPLX_PREFILL_CHUNK_SIZE_DENSE",
        "MTPLX_PREFILL_CHUNK_SIZE_REPAGE",
        "MTPLX_MEMORY_BUDGET",
        "MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS",
        "MTPLX_DENSE_KV_BYTES_PER_TOKEN",
        "MTPLX_DENSE_KV_BYTES_PER_TOKEN_DERIVED",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(nax_detect, "gpu_architecture", lambda: "applegpu_g17s")
    monkeypatch.setattr(mp, "detect_iogpu_wired_limit_bytes", lambda: None)
    monkeypatch.setattr(mp, "detect_total_ram_bytes", lambda: 128 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 20 * GIB)
    assert gen._prefill_chunk_size() == 4096

    # Tight --memory-budget (e.g. 32G simulated on 128G Mac) strictly stays at 2048.
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "32G")
    assert gen._prefill_chunk_size() == 2048
    monkeypatch.delenv("MTPLX_MEMORY_BUDGET")

    # Stock 48 GiB Mac (default 75% envelope = 36 GiB usable, no host wired-limit leak):
    # - 35 GiB active leaves 1 GiB (< 4 GiB strict OOM floor) -> drops safely to 2048.
    # - 30 GiB active leaves 6 GiB (>= 4 GiB proportional floor) -> widens to 4096,
    #   and drops back to 2048 once estimated context KV consumes headroom below 4 GiB.
    monkeypatch.setattr(mp, "detect_total_ram_bytes", lambda: 48 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 35 * GIB)
    assert gen._prefill_chunk_size() == 2048
    monkeypatch.setattr(mx, "get_active_memory", lambda: 30 * GIB)
    assert gen._prefill_chunk_size() == 4096
    assert gen._prefill_chunk_size(context_tokens=65536) == 2048

    # Raised iogpu.wired_limit_mb on 48 GiB (capped by 6 GiB OS margin to 42 GiB usable):
    # proportional floor min(12 GiB, max(4 GiB, 0.35 * play)) keeps 4096 at 7 GiB free
    # and drops to 2048 below the strict 4 GiB floor (39 GiB active -> 3 GiB free).
    monkeypatch.setattr(mp, "detect_iogpu_wired_limit_bytes", lambda: 44 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 35 * GIB)
    assert gen._prefill_chunk_size() == 4096
    monkeypatch.setattr(mx, "get_active_memory", lambda: 39 * GIB)
    assert gen._prefill_chunk_size() == 2048
    monkeypatch.setattr(mp, "detect_iogpu_wired_limit_bytes", lambda: None)

    # Restored to 128 GiB with comfortable headroom -> explicit env override wins 100%.
    monkeypatch.setattr(mp, "detect_total_ram_bytes", lambda: 128 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 20 * GIB)
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "1536")
    assert gen._prefill_chunk_size() == 1536

    # Request-local admission override wins over everything.
    with gen.prefill_chunk_size_override(512):
        assert gen._prefill_chunk_size() == 512
    assert gen._prefill_chunk_size() == 1536


def test_prefill_tail_coalescing_eliminates_tiny_tails(monkeypatch):
    import mtplx.generation as gen
    import mtplx.memory_plan as mp

    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.delenv("MTPLX_PREFILL_TAIL_COALESCE", raising=False)
    monkeypatch.delenv("MTPLX_MEMORY_BUDGET", raising=False)
    monkeypatch.setattr(mp, "detect_iogpu_wired_limit_bytes", lambda: None)
    monkeypatch.setattr(mp, "detect_total_ram_bytes", lambda: 24 * GIB)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 14 * GIB)  # 4 GiB headroom on 24 GiB Mac

    # 2,342 tokens at chunk_size=2048 -> 1 single chunk (never 2048 + 294!)
    spans_2342 = gen._iter_prefill_chunk_spans(2342, chunk_size=2048)
    assert spans_2342 == [(0, 2342)]

    # 4,096 tokens at chunk_size=4096 -> 1 single chunk
    spans_4096 = gen._iter_prefill_chunk_spans(4096, chunk_size=4096)
    assert spans_4096 == [(0, 4096)]

    # 18,515 tokens at chunk_size=2048 -> 8 * 2048 + 2131 = 9 chunks (zero 83-token tiny tail!)
    spans_18515_2k = gen._iter_prefill_chunk_spans(18515, chunk_size=2048)
    lengths_2k = [end - start for start, end in spans_18515_2k]
    assert len(spans_18515_2k) == 9
    assert lengths_2k == [2048] * 8 + [2131]
    assert sum(lengths_2k) == 18515
    assert min(lengths_2k) >= 2048

    # 18,515 tokens at chunk_size=4096 -> 4 * 4096 + 2131 = 5 balanced chunks (zero tiny tail!)
    spans_18515_4k = gen._iter_prefill_chunk_spans(18515, chunk_size=4096)
    lengths_4k = [end - start for start, end in spans_18515_4k]
    assert len(spans_18515_4k) == 5
    assert lengths_4k == [4096] * 4 + [2131]
    assert sum(lengths_4k) == 18515

    # _iter_prefill_chunks mirrors the exact same tail-coalescing on auto 2048
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    chunks_2342 = gen._iter_prefill_chunks(list(range(2342)))
    assert [len(c) for c in chunks_2342] == [2342]

    # Explicit chunk caps MUST NOT be expanded by tail coalescing (P1-8):
    # 1. Request-local admission/caller override
    with gen.prefill_chunk_size_override(2048):
        assert gen._iter_prefill_chunk_spans(2342) == [(0, 2048), (2048, 2342)]
        assert [len(c) for c in gen._iter_prefill_chunks(list(range(2342)))] == [2048, 294]
    # 2. Explicit max_chunk_size parameter
    assert gen._iter_prefill_chunk_spans(2342, chunk_size=2048, max_chunk_size=2048) == [
        (0, 2048),
        (2048, 2342),
    ]
    # 3. Explicit numeric MTPLX_PREFILL_CHUNK_SIZE env pin
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "2048")
    assert gen._iter_prefill_chunk_spans(2342) == [(0, 2048), (2048, 2342)]
    assert [len(c) for c in gen._iter_prefill_chunks(list(range(2342)))] == [2048, 294]
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)

    # Never exceeds 4,096 even if chunk_size is 3,584 (int(3584 * 1.25) = 4480 > 4096)
    assert gen._iter_prefill_chunk_spans(4200, chunk_size=3584) == [(0, 3584), (3584, 4200)]

    # Ultra-low headroom refuses coalescing safely
    monkeypatch.setattr(mx, "get_active_memory", lambda: 23 * GIB)  # < 1 GiB remaining under any wired cap
    assert gen._iter_prefill_chunk_spans(2342, chunk_size=2048) == [(0, 2048), (2048, 2342)]

    # Rollback switch MTPLX_PREFILL_TAIL_COALESCE=0 restores strict slicing
    monkeypatch.setattr(mx, "get_active_memory", lambda: 14 * GIB)
    monkeypatch.setenv("MTPLX_PREFILL_TAIL_COALESCE", "0")
    assert gen._iter_prefill_chunk_spans(2342, chunk_size=2048) == [(0, 2048), (2048, 2342)]


def test_admission_prices_coalesced_chunk_width_and_honors_explicit_cap(monkeypatch):
    """P1-8: admission prices the actual coalesced span width when tail coalescing
    applies, and prices the exact capped width when an explicit cap forbids expanding."""
    from types import SimpleNamespace

    import mtplx.generation as gen
    import mtplx.server.openai as srv

    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.delenv("MTPLX_PREFILL_TAIL_COALESCE", raising=False)

    # 2,342 tokens at auto 2,048 coalesces body=2,341 into one 2,341-row span.
    assert gen.prefill_max_coalesced_chunk_rows(2342, 2048, explicit_cap=False) == 2341
    assert gen.prefill_max_coalesced_chunk_rows(2342, 2048, explicit_cap=True) == 2048

    state = SimpleNamespace(
        runtime=SimpleNamespace(
            prefill_working_bytes=lambda rows, **_kw: int(rows) * 1024 * 1024
        ),
        memory_plan=None,
    )
    geom = srv._AdmissionGeometry(
        live_bytes_per_token=32768,
        paged_bytes_per_token=32768,
        context_transient_bytes_per_token=0,
        flat_transient_bytes=0,
        weights_bytes=16 * GIB,
    )
    coalesced_bill = srv._prefill_forward_bill(
        state,
        new_tokens=2342,
        width=2048,
        prompt_tokens=2342,
        geometry=geom,
        explicit_cap=False,
    )
    capped_bill = srv._prefill_forward_bill(
        state,
        new_tokens=2342,
        width=2048,
        prompt_tokens=2342,
        geometry=geom,
        explicit_cap=True,
    )
    assert coalesced_bill["rows"] == 2341
    assert coalesced_bill["full_rows"] == 2341
    assert capped_bill["rows"] == 2048
    assert capped_bill["full_rows"] == 2048
    assert coalesced_bill["chunk_bytes"] > capped_bill["chunk_bytes"]


# ---------------------------------------------------------------------------
# 3. GPU parity tests (skipped on CPU; run by Coordinator on M5 Max GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _gpu_available_for_parity(), reason="GPU parity test requires Metal GPU")
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32], ids=["bf16", "fp16", "fp32"])
@pytest.mark.parametrize("rows", [40, 700, 2048, 2342, 4096])
def test_gpu_parity_controller_fg_mix_nax_vs_model_controller(dtype, rows: int):
    from mtplx.models.inkling import model as M
    from mtplx.models.inkling.fast import prompt_loop as PL
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    ok, why = PLN.available()
    if not ok:
        pytest.skip(f"prompt_loop_nax unavailable: {why}")

    ks = mx.random.split(mx.random.key(rows * 7 + (0 if dtype == mx.bfloat16 else 1 if dtype == mx.float16 else 2)), 6)
    down_dt = mx.bfloat16 if dtype == mx.float32 else dtype
    weights = {
        "c.down_weight": (mx.random.normal((64, 4608), key=ks[0]) * 0.02).astype(down_dt),
        "c.forget_weight": (mx.random.normal((2304, 64), key=ks[1]) * 0.2).astype(dtype),
        "c.gain_weight": (mx.random.normal((2304, 64), key=ks[2]) * 0.2).astype(dtype),
    }
    ctrl = M.Controller(weights, "c")
    x = mx.random.normal((rows, 3, 2304), key=ks[3]) * 2.0
    message = mx.random.normal((rows, 4, 2304), key=ks[4]) * 0.7

    src_idx, msg_idx = 1, 2
    want = ctrl(x[:, src_idx], message[:, msg_idx], 1e-6)
    mixed = PL.controller_inputs(x, src_idx, message, msg_idx, 1e-6, down_dt)
    (state,) = M.shared_linear(mixed, [ctrl.down], "controller_down")
    got = PLN.controller_fg_mix_nax(state, ctrl.forget, ctrl.gain, x, src_idx, message, msg_idx, dtype)
    mx.eval(want, got)

    assert got.shape == want.shape and got.dtype == mx.float32
    max_abs = float(mx.max(mx.abs(got - want)).item())
    mean_abs = float(mx.mean(mx.abs(got - want)).item())
    assert max_abs <= 1e-4, f"CONTROLLER_FG_MIX_NAX drift ({dtype}, rows={rows}): max_abs={max_abs}, mean_abs={mean_abs}"
    assert mean_abs <= 1e-6, f"CONTROLLER_FG_MIX_NAX mean drift ({dtype}, rows={rows}): mean_abs={mean_abs}"


def _synthetic_expert_block(mode: str, seed: int = 19):
    from mtplx.models.inkling import model as M

    fp4 = mode == "nvfp4"
    experts = 16
    keys = iter(mx.random.split(mx.random.key(seed), 16))
    rnd = lambda shape, lo, hi: mx.random.randint(lo, hi, shape, key=next(keys)).astype(mx.uint8)
    router = (mx.random.normal((128, 2304), key=next(keys)) * 0.02).astype(mx.bfloat16)
    bias = mx.concatenate(
        [mx.random.normal((experts,), key=next(keys)) * 0.01, mx.full((128 - experts,), -100.0)]
    ).astype(mx.float32)
    w = {"mlp.gate.weight": router, "mlp.gate.bias": bias}
    for stem, (out, k) in (("w13", (2304, 2304)), ("w2", (2304, 1152))):
        name = f"mlp.experts.{stem}_weight"
        if fp4:
            w[name] = rnd((experts, out, k // 2), 0, 256)
            w[name + "_scale"] = (
                rnd((experts, out, k // 16), 3, 9) * 8 + rnd((experts, out, k // 16), 0, 8)
            ).astype(mx.uint8)
            w[name + "_amax"] = mx.random.uniform(1, 10, (experts,), key=next(keys))
            w[name + "_outer_scale_denominator"] = mx.array([2688.0])
        else:
            w[name] = rnd((experts, out, k), 0, 256)
            w[name + "_scale"] = rnd((experts, out, k // 32), 118, 126)
    cfg = {"num_experts_per_tok": 8, "route_scale": 8.0, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0}
    return M.Experts(w, cfg, mode)


@pytest.mark.skipif(not _gpu_available_for_parity(), reason="GPU parity test requires Metal GPU")
@pytest.mark.parametrize("mode", ["nvfp4", "mxfp8"])
@pytest.mark.parametrize("stream_dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows", [64, 520, 2048, 2342])
@pytest.mark.parametrize("tiles", ["4x2", "2x4"])
def test_gpu_parity_prompt_experts_wide_and_fused_swiglu_vs_stock(
    monkeypatch, mode: str, stream_dtype, rows: int, tiles: str
):
    from mtplx.models.inkling import expert_fusion as EF
    from mtplx.models.inkling import model as M
    from mtplx.models.inkling.fast import prompt_experts as PE

    if not PE.available()[0]:
        pytest.skip("prompt_experts NAX unavailable on this GPU")

    monkeypatch.setenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", tiles)
    monkeypatch.setenv(PE.FUSED_SWIGLU_ENV, "1")
    block = _synthetic_expert_block(mode, seed=19 + rows)
    x = (mx.random.normal((1, rows, 2304), key=mx.random.key(rows + 3)) * 1.5).astype(stream_dtype)
    flat = x.reshape(-1, 2304)

    want = block.stock(x).reshape(rows, 2304)
    got_fused = EF.routed_sorted(block, flat, M.linear, fast=(mode == "mxfp8"))
    monkeypatch.setenv(PE.FUSED_SWIGLU_ENV, "0")
    got_unfused = EF.routed_sorted(block, flat, M.linear, fast=(mode == "mxfp8"))
    mx.eval(want, got_fused, got_unfused)

    # Fused SwiGLU epilogue must be BIT-IDENTICAL to unfused PRODUCT_WIDE + SWIGLU_ROUNDED!
    assert bool(mx.array_equal(got_fused.view(mx.uint16), got_unfused.view(mx.uint16)).item()), (
        f"Fused SwiGLU diverged from unfused PRODUCT_WIDE ({mode}, {stream_dtype}, rows={rows}, tiles={tiles})"
    )
    if mode == "nvfp4":
        # NVFP4 NAX matches stock within tight Class-C BF16/FP16 rounding (< 1e-3 rel RMS).
        gf, wf = got_fused.astype(mx.float32), want.astype(mx.float32)
        rel = float((mx.sqrt(mx.mean((gf - wf) ** 2)) / mx.maximum(mx.sqrt(mx.mean(wf ** 2)), 1e-6)).item())
        assert rel < 1e-3, f"NVFP4 {tiles} + fused SwiGLU diverged from stock ({stream_dtype}, rows={rows}): rel={rel}"
    else:
        # MXFP8 fast sorted path is held to the Class-C relative L1 bound vs stock one-row panel
        a32 = got_fused.astype(mx.float32)
        b32 = want.astype(mx.float32)
        finite = mx.isfinite(a32) & mx.isfinite(b32)
        a32 = mx.where(finite, a32, 0.0)
        b32 = mx.where(finite, b32, 0.0)
        rel_l1 = float((mx.sum(mx.abs(a32 - b32)) / mx.maximum(mx.sum(mx.abs(b32)), 1e-6)).item())
        assert rel_l1 < 4e-3, f"MXFP8 {tiles} + fused SwiGLU drift vs stock ({stream_dtype}, rows={rows}): {rel_l1}"


@pytest.mark.skipif(not _gpu_available_for_parity(), reason="GPU parity test requires Metal GPU")
@pytest.mark.parametrize("ns", [1, 3])
@pytest.mark.parametrize("rows", [40, 2048, 2335])
def test_gpu_parity_prompt_loop_inputs3_and_fg_mix_nax3(ns: int, rows: int):
    from mtplx.models.inkling import model as M
    from mtplx.models.inkling.fast import prompt_loop as PL
    from mtplx.models.inkling.fast import prompt_loop_nax as PLN

    ok, why = PLN.available()
    if not ok:
        pytest.skip(f"prompt_loop_nax unavailable: {why}")

    ks = mx.random.split(mx.random.key(rows * 13 + ns), 12)
    ctrls = []
    for i in range(3):
        w = {
            "c.down_weight": (mx.random.normal((64, 4608), key=ks[i]) * 0.02).astype(mx.bfloat16),
            "c.forget_weight": (mx.random.normal((2304, 64), key=ks[3 + i]) * 0.2).astype(mx.bfloat16),
            "c.gain_weight": (mx.random.normal((2304, 64), key=ks[6 + i]) * 0.2).astype(mx.bfloat16),
        }
        ctrls.append(M.Controller(w, "c"))
    x = mx.random.normal((rows, ns, 2304), key=ks[9]) * 2.0
    msg = mx.random.normal((rows, 4, 2304), key=ks[10]) * 0.7

    mixed3 = PL.controller_inputs_3(x, msg, 1e-6, mx.bfloat16)
    for i in range(3):
        src = 0 if ns == 1 else i
        ref_mix = mx.concatenate([M.norm(x[:, src], None, 1e-6), M.norm(msg[:, i], None, 1e-6)], axis=-1).astype(
            mx.bfloat16
        )
        single = PL.controller_inputs(x, src, msg, i, 1e-6, mx.bfloat16)
        mx.eval(mixed3[i], ref_mix, single)
        assert bool(mx.array_equal(mixed3[i].view(mx.uint16), ref_mix.view(mx.uint16)).item()), (ns, rows, i)
        assert bool(mx.array_equal(single.view(mx.uint16), ref_mix.view(mx.uint16)).item()), (ns, rows, i)

    states = [M.shared_linear(mixed3[i], [ctrls[i].down], "controller_down")[0] for i in range(3)]
    got3 = PLN.controller_fg_mix_nax_3(
        states, [c.forget for c in ctrls], [c.gain for c in ctrls], x, msg, mx.bfloat16
    )
    want3 = [ctrls[i](x[:, 0 if ns == 1 else i], msg[:, i], 1e-6) for i in range(3)]
    mx.eval(got3, want3)
    for i in range(3):
        max_abs = float(mx.max(mx.abs(got3[i] - want3[i])).item())
        mean_abs = float(mx.mean(mx.abs(got3[i] - want3[i])).item())
        assert max_abs <= 1e-4 and mean_abs <= 1e-6, (ns, rows, i, max_abs, mean_abs)


def test_auto_runtime_prefill_chunk_override_preserves_tail_coalescing():
    from mtplx import generation as G

    with G.prefill_chunk_size_override(2048, explicit=False):
        assert G._build_prefill_chunk_spans(2335, 2048, check_headroom=False) == [(0, 2335)]
        assert G._build_prefill_chunk_spans(18542, 2048, check_headroom=False)[-1] == (16384, 18542)
    with G.prefill_chunk_size_override(2048, explicit=True):
        assert G._build_prefill_chunk_spans(2335, 2048, check_headroom=False) == [(0, 2048), (2048, 2335)]

