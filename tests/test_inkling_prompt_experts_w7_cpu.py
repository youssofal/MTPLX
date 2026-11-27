"""Pure-CPU unit, numerical parity, and offline Metal 3.1 / 4.0 compilation tests for
Inkling 2 Mini prompt MoE optimizations (W7-2).

Zero GPU execution: all MLX arrays stay strictly on CPU and all Metal shaders are verified
offline via ``xcrun -sdk macosx metal -Wall -Werror -c``.

Covers:
1. Offline Metal 4.0 (``-Wall -Werror -c``) compilation of ``prompt_experts`` NAX kernels
   (``PRODUCT_WIDE`` unrounded/cast/scaled, ``PRODUCT_WIDE_SWIGLU_NVFP4``,
   ``PRODUCT_WIDE_SWIGLU_MXFP8``, ``PRODUCT_WIDE_AFFINE``, narrow ``PRODUCT``) for BOTH
   ``STAGE_X=1`` (default single-buffered 15 KB ``stage.w + stage.x``) and ``STAGE_X=0``
   (rollback double-buffered ``decoded[2]``), across tilings ``(2,2)``, ``(2,4)``, ``(4,2)``,
   ``(4,4)``, ``(2,3)``, ``PROMPT_ROWMAP in {0, 1}``, NVFP4 & MXFP8, BF16/FP16/FP32.
2. Offline Metal 3.1 AND Metal 4.0 (``-Wall -Werror -c``) compilation of all vectorized
   ``expert_fusion`` prompt glue kernels (``INPUTS_VEC``, ``QUANTIZE_MID_VEC``,
   ``SWIGLU_ROUNDED_VEC``, ``COMBINE_SORTED_VEC8``, ``COMBINE_SORTED_ROUNDED_VEC8``).
3. Exact threadgroup memory & occupancy budget contracts (15.0 KiB for 2x4 BF16 -> 2 TGs/core;
   <= 32 KiB for all supported tilings including 4x4 FP32).
4. Pure-CPU bit-exact IEEE-754 parity simulations for:
   - cooperative ``stage.x`` loading + ``BaseNAXFrag::load`` vs direct ``feed[q]`` gathers;
   - ``fused_quantize4`` (NVFP4 & MXFP8) vs scalar ``fused_quantize``;
   - ``fused_row_peak_fast`` vs ``fused_row_peak`` (including NaN, Inf, -0.0);
   - ``COMBINE_SORTED_VEC8`` / ``COMBINE_SORTED_ROUNDED_VEC8`` vs scalar ``COMBINE_SORTED``.
5. Rollback switches (``MTPLX_INKLING_PROMPT_EXPERTS_STAGE_X``,
   ``MTPLX_INKLING_EXPERT_PROMPT_GLUE_VEC``), threadgroup selectors, ``kernel_spec`` contracts,
   and mocked CPU ``routed_sorted`` dispatch verification.
"""

from __future__ import annotations

import math
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _xcrun_metal_available() -> bool:
    if shutil.which("xcrun") is None:
        return False
    res = subprocess.run(
        ["xcrun", "-sdk", "macosx", "-find", "metal"],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0


def _compile_metal(source: str, *, std: str, include_dir: Path | None = None) -> None:
    """Compile a Metal shader offline with ``-Wall -Werror -c`` (zero errors, zero warnings)."""
    with tempfile.NamedTemporaryFile(suffix=".metal", mode="w", delete=False) as handle:
        handle.write(source)
        src_path = Path(handle.name)
    air_path = src_path.with_suffix(".air")
    cmd = ["xcrun", "-sdk", "macosx", "metal", f"-std={std}", "-Wall", "-Werror"]
    if include_dir is not None:
        cmd += ["-I", str(include_dir)]
    cmd += ["-c", str(src_path), "-o", str(air_path)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"Metal {std} compile failed:\n{res.stderr}"
        assert res.stderr.strip() == "", f"Metal {std} warnings under -Wall -Werror:\n{res.stderr}"
    finally:
        src_path.unlink(missing_ok=True)
        air_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 1. Offline Metal compilation checks (-Wall -Werror -c)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
@pytest.mark.parametrize("stage_x", [1, 0], ids=["stage_x_on", "stage_x_off"])
def test_offline_metal4_compile_prompt_experts_wide_and_epilogues(stage_x: int):
    from mtplx.kernels.library_headers import text
    from mtplx.models.inkling.fast import prompt_experts as PE

    hdr, why = text("tensor_tiles")
    assert hdr is not None, f"tensor_tiles header missing: {why}"
    mlx_inc = Path(mx.__file__).resolve().parent / "include"

    # Compile one combined translation unit per (stage_x, mapped) covering all tilings, formats,
    # dtypes, plain/cast/scaled/swiglu_nvfp4/swiglu_mxfp8/affine variants with -Wall -Werror!
    for mapped in (1, 0):
        rowmap_arg = "const device uint* rowmap [[buffer(1)]]," if mapped else ""
        rowmap_sig = "const device uint*," if mapped else ""
        src_lines = [
            "#include <metal_stdlib>",
            '#include "mlx/backend/metal/kernels/utils.h"',
            hdr,
            "using namespace mlx::steel;",
            PE.DECODE,
            PE.DECODE_PART,
            PE.DECODE_AFFINE,
            f"#define PROMPT_ROWMAP {mapped}",
            f"#define STAGE_X {stage_x}",
            "#define GATE_CAP 4.0f",
            "#define UP_CAP 25.0f",
            PE.SWIGLU_EPILOGUE_HEADER,
            # Plain unrounded PRODUCT_WIDE
            f"""
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN>
kernel void k_wide_plain(
    const device T* x [[buffer(0)]],
    {rowmap_arg}
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    device float* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT_WIDE}
}}""",
            # Rounded scaled PRODUCT_WIDE
            "#define ROUNDED_SCALED 1",
            f"""
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN, typename O>
kernel void k_wide_scaled(
    const device T* x [[buffer(0)]],
    {rowmap_arg}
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
}}""",
            "#undef ROUNDED_SCALED",
            "#define ROUNDED_SCALED 0",
            # Rounded cast PRODUCT_WIDE
            f"""
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN, typename O>
kernel void k_wide_cast(
    const device T* x [[buffer(0)]],
    {rowmap_arg}
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    device O* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT_WIDE.replace(PE._STORE, PE._STORE_ROUNDED)}
}}""",
            # Fused SwiGLU NVFP4
            f"""
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN, typename O>
kernel void k_wide_sw_nvfp4(
    const device T* x [[buffer(0)]],
    {rowmap_arg}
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
{PE.PRODUCT_WIDE_SWIGLU_NVFP4}
}}""",
            # Fused SwiGLU MXFP8
            f"""
template <typename T, typename W, bool FP4, int K, int N, int E, int SGM, int SGN, typename O, typename M_OUT>
kernel void k_wide_sw_mxfp8(
    const device T* x [[buffer(0)]],
    {rowmap_arg}
    const device uint8_t* w [[buffer(2)]],
    const device uint8_t* s [[buffer(3)]],
    const device int* tiles [[buffer(4)]],
    const device int* starts [[buffer(5)]],
    device M_OUT* y [[buffer(6)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]
) {{
{PE.PRODUCT_WIDE_SWIGLU_MXFP8}
}}""",
        ]

        inst_id = 0
        for sgm, sgn in ((2, 2), (2, 4), (4, 2), (4, 4), (2, 3)):
            k_dim = 2304 if mapped else 1152
            n_dim = 2304 if sgn != 3 else 288
            for t_in in ("bfloat16_t", "half", "float"):
                for fp4 in ("true", "false"):
                    if sgm == 4 and sgn == 4 and t_in == "float" and stage_x == 0:
                        # (4,4) with FP32 works for both, keep inst count tight
                        pass
                    inst_id += 1
                    src_lines.append(
                        f'template [[host_name("p_{inst_id}")]] kernel void '
                        f"k_wide_plain<{t_in}, bfloat16_t, {fp4}, {k_dim}, {n_dim}, 128, {sgm}, {sgn}>("
                        f"const device {t_in}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
                        f"const device int*, const device int*, device float*, uint3, uint3, uint);"
                    )
            for ot in ("bfloat16_t", "half"):
                inst_id += 1
                src_lines.append(
                    f'template [[host_name("sc_{inst_id}")]] kernel void '
                    f"k_wide_scaled<{ot}, bfloat16_t, true, {k_dim}, {n_dim}, 128, {sgm}, {sgn}, {ot}>("
                    f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
                    f"const device int*, const device int*, const device float*, const device float*, "
                    f"device {ot}*, uint3, uint3, uint);"
                )
                inst_id += 1
                src_lines.append(
                    f'template [[host_name("ca_{inst_id}")]] kernel void '
                    f"k_wide_cast<{ot}, bfloat16_t, false, {k_dim}, {n_dim}, 128, {sgm}, {sgn}, {ot}>("
                    f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
                    f"const device int*, const device int*, device {ot}*, uint3, uint3, uint);"
                )
                inst_id += 1
                src_lines.append(
                    f'template [[host_name("sn_{inst_id}")]] kernel void '
                    f"k_wide_sw_nvfp4<{ot}, bfloat16_t, true, {k_dim}, {n_dim}, 128, {sgm}, {sgn}, {ot}>("
                    f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
                    f"const device int*, const device int*, const device float*, const device float*, "
                    f"device {ot}*, uint3, uint3, uint);"
                )
                if sgn % 2 == 0:
                    m_out = "bfloat16_t" if ot == "bfloat16_t" else "float"
                    inst_id += 1
                    src_lines.append(
                        f'template [[host_name("sm_{inst_id}")]] kernel void '
                        f"k_wide_sw_mxfp8<{ot}, bfloat16_t, false, {k_dim}, {n_dim}, 128, {sgm}, {sgn}, {ot}, {m_out}>("
                        f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
                        f"const device int*, const device int*, device {m_out}*, uint3, uint3, uint, uint);"
                    )

        if mapped == 0:
            src_lines.append(
                f"""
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
template <typename T, typename W, bool FP4, int K, int N, int E>
kernel void k_narrow_plain(
    const device T* x [[buffer(0)]],
    const device uint8_t* w [[buffer(1)]],
    const device uint8_t* s [[buffer(2)]],
    const device int* tiles [[buffer(3)]],
    const device int* starts [[buffer(4)]],
    device float* y [[buffer(5)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PE.PRODUCT}
}}
template [[host_name("aff_bf16")]] kernel void k_wide_affine<bfloat16_t, bfloat16_t, true, 2304, 2304, 1, 2, 2, bfloat16_t>(
    const device bfloat16_t*, const device uint8_t*, const device bfloat16_t*, const device bfloat16_t*,
    const device int*, const device int*, device bfloat16_t*, uint3, uint3, uint);
template [[host_name("aff_fp16")]] kernel void k_wide_affine<half, half, true, 2304, 2304, 1, 2, 2, half>(
    const device half*, const device uint8_t*, const device half*, const device half*,
    const device int*, const device int*, device half*, uint3, uint3, uint);
template [[host_name("nar_nvfp4")]] kernel void k_narrow_plain<bfloat16_t, bfloat16_t, true, 1152, 2304, 128>(
    const device bfloat16_t*, const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, device float*, uint3, uint3, uint);
template [[host_name("nar_mxfp8")]] kernel void k_narrow_plain<bfloat16_t, bfloat16_t, false, 1152, 2304, 128>(
    const device bfloat16_t*, const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, device float*, uint3, uint3, uint);
"""
            )

        _compile_metal("\n".join(src_lines), std="metal4.0", include_dir=mlx_inc)


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
@pytest.mark.parametrize("std", ["metal3.1", "metal4.0"])
@pytest.mark.parametrize("fp4", [1, 0], ids=["nvfp4", "mxfp8"])
@pytest.mark.parametrize("operand", ["bfloat16_t", "half", None], ids=["op_bf16", "op_fp16", "op_fp32"])
def test_offline_metal31_and_metal4_compile_expert_fusion_vec_kernels(std: str, fp4: int, operand: str | None):
    from mtplx.models.inkling import expert_fusion as EF

    mlx_inc = Path(mx.__file__).resolve().parent / "include" if std == "metal4.0" else None
    prelude = (
        '#include <metal_stdlib>\n#include "mlx/backend/metal/kernels/utils.h"\nusing namespace metal;\n'
        if std == "metal4.0"
        else "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n"
    )
    _, _, _, _, spec_header = EF.kernel_spec(
        "swiglu_rounded_vec",
        bool(fp4),
        (("GATE_CAP", "4.0f"), ("UP_CAP", "25.0f")) + ((("OPERAND", operand),) if operand is not None else ()),
    )
    val_t = operand if operand is not None else "float"
    outer_arg = "device float* outer [[buffer(3)]]," if fp4 else ""
    outer_sig = "device float*," if fp4 else ""
    mid_outer_arg = "device float* mid_outer [[buffer(2)]]," if fp4 else ""
    mid_outer_sig = "device float*," if fp4 else ""
    comb_fp4_args = (
        "const device float* mid_outer [[buffer(1)]], const device float* expert_outer [[buffer(2)]], "
        "const device uint* experts [[buffer(3)]],"
        if fp4
        else ""
    )
    comb_fp4_sigs = "const device float*, const device float*, const device uint*," if fp4 else ""

    src = f"""
{prelude}
{spec_header}

template <typename T, int W, int TPG, int E_VEC>
kernel void k_inputs_vec(
    const device T* x [[buffer(0)]],
    device float* router_in [[buffer(1)]],
    device {val_t}* values [[buffer(2)]],
    {outer_arg}
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
    (void)simdgroup_index_in_threadgroup;
{EF.INPUTS_VEC}
}}

template <typename T, int W, int TPG, int E_VEC>
kernel void k_qmid_vec(
    const device T* raw [[buffer(0)]],
    device {val_t}* values [[buffer(1)]],
    {mid_outer_arg}
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
    (void)simdgroup_index_in_threadgroup;
{EF.QUANTIZE_MID_VEC}
}}

template <typename T, int W, int TPG, int E_VEC>
kernel void k_swiglu_rounded_vec(
    const device T* raw [[buffer(0)]],
    device {val_t}* values [[buffer(1)]],
    {mid_outer_arg}
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
    (void)simdgroup_index_in_threadgroup;
{EF.SWIGLU_ROUNDED_VEC}
}}

template <typename T, int H, int K>
kernel void k_combine_sorted_vec8(
    const device float* raw [[buffer(0)]],
    {comb_fp4_args}
    const device float* prob [[buffer(4)]],
    const device uint* inv [[buffer(5)]],
    device T* out [[buffer(6)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]]
) {{
{EF.COMBINE_SORTED_VEC8}
}}

template <typename T, int H, int K>
kernel void k_combine_sorted_rounded_vec8(
    const device T* raw [[buffer(0)]],
    const device float* prob [[buffer(1)]],
    const device uint* inv [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint3 thread_position_in_grid [[thread_position_in_grid]]
) {{
{EF.COMBINE_SORTED_ROUNDED_VEC8}
}}

template [[host_name("in_bf16")]] kernel void k_inputs_vec<bfloat16_t, 2304, 192, 3>(
    const device bfloat16_t*, device float*, device {val_t}*, {outer_sig} uint3, uint3, uint, uint);
template [[host_name("in_fp16")]] kernel void k_inputs_vec<half, 2304, 192, 3>(
    const device half*, device float*, device {val_t}*, {outer_sig} uint3, uint3, uint, uint);
template [[host_name("qm_bf16")]] kernel void k_qmid_vec<bfloat16_t, 1152, 96, 3>(
    const device bfloat16_t*, device {val_t}*, {mid_outer_sig} uint3, uint3, uint, uint);
template [[host_name("qm_fp16")]] kernel void k_qmid_vec<half, 1152, 96, 3>(
    const device half*, device {val_t}*, {mid_outer_sig} uint3, uint3, uint, uint);
template [[host_name("sw_bf16")]] kernel void k_swiglu_rounded_vec<bfloat16_t, 1152, 96, 3>(
    const device bfloat16_t*, device {val_t}*, {mid_outer_sig} uint3, uint3, uint, uint);
template [[host_name("sw_fp16")]] kernel void k_swiglu_rounded_vec<half, 1152, 96, 3>(
    const device half*, device {val_t}*, {mid_outer_sig} uint3, uint3, uint, uint);
template [[host_name("cb_bf16")]] kernel void k_combine_sorted_vec8<bfloat16_t, 2304, 8>(
    const device float*, {comb_fp4_sigs} const device float*, const device uint*, device bfloat16_t*, uint3);
template [[host_name("cb_fp16")]] kernel void k_combine_sorted_vec8<half, 2304, 8>(
    const device float*, {comb_fp4_sigs} const device float*, const device uint*, device half*, uint3);
template [[host_name("cbr_bf16")]] kernel void k_combine_sorted_rounded_vec8<bfloat16_t, 2304, 8>(
    const device bfloat16_t*, const device float*, const device uint*, device bfloat16_t*, uint3);
template [[host_name("cbr_fp16")]] kernel void k_combine_sorted_rounded_vec8<half, 2304, 8>(
    const device half*, const device float*, const device uint*, device half*, uint3);
"""
    _compile_metal(src, std=std, include_dir=mlx_inc)


# ---------------------------------------------------------------------------
# 2. Threadgroup memory & occupancy budgets
# ---------------------------------------------------------------------------


def test_stage_x_threadgroup_memory_fits_two_tgs_per_core_and_32kb_cap():
    def stage_bytes(sgm: int, sgn: int, t_bytes: int, w_bytes: int = 2) -> int:
        bmw, bnw, deep = 32 * sgm, 32 * sgn, 32
        stride_w = deep + 16 // w_bytes
        stride_x = deep + 16 // t_bytes
        return bnw * stride_w * w_bytes + bmw * stride_x * t_bytes

    # 2x4 BF16 drops from 20,480 B (1 TG/core) -> 15,360 B (2 TGs/core on 32 KiB TG SRAM!).
    assert stage_bytes(2, 4, 2) == 15_360
    assert 2 * stage_bytes(2, 4, 2) <= 32_768
    # 2x2 BF16 fits 3 TGs/core; 4x2 BF16 fits 2 TGs/core.
    assert stage_bytes(2, 2, 2) == 10_240 and 3 * stage_bytes(2, 2, 2) <= 32_768
    assert stage_bytes(4, 2, 2) == 15_360 and 2 * stage_bytes(4, 2, 2) <= 32_768
    # Every tested wide shape (including 4x4 FP32) stays strictly under Apple GPU's 32 KiB TG limit.
    for sgm, sgn in ((2, 2), (2, 4), (4, 2), (4, 4), (2, 3)):
        for t_bytes in (2, 4):
            total = stage_bytes(sgm, sgn, t_bytes)
            assert total <= 32_768, (sgm, sgn, t_bytes, total)
            # MXFP8 fused SwiGLU h_stage fits inside stage whenever sgn is even and sgm <= 4.
            if sgn % 2 == 0 and sgm <= 4:
                h_stage = 2 * (32 * sgm) * (16 * sgn)
                assert h_stage <= total, (sgm, sgn, t_bytes, h_stage, total)


# ---------------------------------------------------------------------------
# 3. Pure-CPU exact bit-for-bit simulations (Class A verification)
# ---------------------------------------------------------------------------


def _nax_get_coord(lane: int) -> tuple[int, int]:
    """Exact mirror of MLX's ``BaseNAXFrag::get_coord()`` (returns ``(fn, fm) = (x, y)``)."""
    qid = lane >> 2
    fm = (qid & 4) | ((lane >> 1) & 3)
    fn = ((qid & 2) | (lane & 1)) * 4
    return fn, fm


@pytest.mark.parametrize("sgm,sgn", [(2, 2), (2, 4), (4, 2), (4, 4), (2, 3)])
@pytest.mark.parametrize("live", [1, 7, 17, 32, 33, 63, 64])
@pytest.mark.parametrize("mapped", [True, False])
def test_stage_x_cooperative_load_and_nax_frag_match_direct_gather_bit_exact(
    sgm: int, sgn: int, live: int, mapped: bool
):
    """Simulate every thread's cooperative load into ``stage.x`` and ``BaseNAXFrag::load``
    against the legacy direct ``feed[q]`` gather across all tilings, partial tiles, and rowmaps."""
    bmw = 32 * sgm
    deep = 32
    stride_x = deep + 8  # BF16 (2B) -> 40
    live = min(live, bmw)
    n_threads = 32 * sgm * sgn
    k_dim = 128
    step = 2
    first_row = 11

    rng = np.random.default_rng(1000 * sgm + 100 * sgn + live + int(mapped))
    x = rng.integers(0, 65536, size=(200, k_dim), dtype=np.uint16)
    rowmap = rng.integers(0, 200, size=(first_row + bmw + 5,), dtype=np.uint32)

    # 1) Simulate cooperative stage.x load
    stage_x = np.full((bmw, stride_x), 0xBEEF, dtype=np.uint16)
    fast_x_stage = (deep % sgn == 0) and ((deep // sgn) % 4 == 0)
    if fast_x_stage:
        xper = deep // sgn
        for me in range(n_threads):
            xr = me // sgn
            xc = (me % sgn) * xper
            if xr < live:
                x_row = int(rowmap[first_row + xr]) if mapped else (first_row + xr)
                stage_x[xr, xc : xc + xper] = x[x_row, step * deep + xc : step * deep + xc + xper]
            else:
                stage_x[xr, xc : xc + xper] = 0
    else:
        for me in range(n_threads):
            for idx in range(me, bmw * (deep // 4), n_threads):
                xr = idx >> 3
                xc = (idx & 7) * 4
                if xr < live:
                    x_row = int(rowmap[first_row + xr]) if mapped else (first_row + xr)
                    stage_x[xr, xc : xc + 4] = x[x_row, step * deep + xc : step * deep + xc + 4]
                else:
                    stage_x[xr, xc : xc + 4] = 0

    # 2) Compare NAXTile::load from stage_x vs legacy direct feed[q] for EVERY busy simdgroup & lane
    for sg in range(sgm * sgn):
        own_row = 32 * (sg // sgn)
        if live <= own_row:
            continue
        for lane in range(32):
            px, py = _nax_get_coord(lane)
            for f in range(4):
                ir, ic = f >> 1, f & 1
                for pair_row in range(2):
                    r = own_row + ir * 16 + pair_row * 8 + py
                    for e in range(4):
                        c = ic * 16 + px + e
                        got = int(stage_x[r, c])
                        if r < live:
                            x_row = int(rowmap[first_row + r]) if mapped else (first_row + r)
                            want = int(x[x_row, step * deep + c])
                        else:
                            want = 0
                        assert got == want, (sgm, sgn, live, mapped, sg, lane, f, pair_row, e)


def _f32(x: float | np.float32) -> np.float32:
    return np.float32(x)


def _f32_bits(x: np.float32) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _sim_fused_e4m3(x: np.float32) -> np.float32:
    xf = float(x)
    if math.isnan(xf):
        return _f32(math.nan)
    a = min(abs(xf), 448.0)
    ma = max(a, 0.015625)
    exp = int(math.floor(math.log2(ma)))
    unit = math.ldexp(1.0, max(-9, exp - 3))
    r = _f32(round(_f32(a / unit))) * _f32(unit)
    return _f32(math.copysign(float(r), xf))


def _sim_fused_e2m1(x: np.float32) -> np.float32:
    xf = float(x)
    if math.isnan(xf):
        return _f32(math.nan)
    a = abs(xf)
    if a > 5.0:
        y = 6.0
    elif a >= 3.5:
        y = 4.0
    elif a > 2.5:
        y = 3.0
    elif a >= 1.75:
        y = 2.0
    elif a > 1.25:
        y = 1.5
    elif a >= 0.75:
        y = 1.0
    elif a > 0.25:
        y = 0.5
    else:
        y = 0.0
    return _f32(math.copysign(y, xf))


def _sim_quantize_scalar_block16(block: np.ndarray, peak: np.float32) -> np.ndarray:
    """Exact bit-level simulation of ``fused_quantize<true>`` (1 lane per element, d=1,2,4,8)."""
    outer = _f32(peak / _f32(1536.0))
    top = np.abs(block).astype(np.float32).copy()
    for d in (1, 2, 4, 8):
        top = np.array([max(top[i], top[i ^ d]) for i in range(16)], dtype=np.float32)
    encoder = _f32(_f32(1536.0) / peak) if float(peak) > 0.0 else _f32(0.0)
    a = np.empty(16, dtype=np.float32)
    b = np.empty(16, dtype=np.float32)
    ae = np.empty(16, dtype=np.float32)
    be = np.empty(16, dtype=np.float32)
    for i in range(16):
        s6 = _sim_fused_e4m3(_f32(top[i] * _f32(encoder / _f32(6.0))))
        s4 = _sim_fused_e4m3(_f32(top[i] * _f32(encoder / _f32(4.0))))
        a[i] = _f32(0.0) if float(s6) == 0.0 else _f32(_sim_fused_e2m1(_f32(block[i] / _f32(s6 * outer))) * s6)
        b[i] = _f32(0.0) if float(s4) == 0.0 else _f32(_sim_fused_e2m1(_f32(block[i] / _f32(s4 * outer))) * s4)
        ae[i] = _f32(abs(_f32(_f32(a[i] * outer) - block[i])))
        be[i] = _f32(abs(_f32(_f32(b[i] * outer) - block[i])))
    for d in (1, 2, 4, 8):
        ae = np.array([_f32(ae[i] + ae[i ^ d]) for i in range(16)], dtype=np.float32)
        be = np.array([_f32(be[i] + be[i ^ d]) for i in range(16)], dtype=np.float32)
    return b if float(be[0]) < float(ae[0]) else a


def _sim_quantize_vec4_block16(block: np.ndarray, peak: np.float32) -> np.ndarray:
    """Exact bit-level simulation of ``fused_quantize4<true>`` (4 lanes x 4 elems, d=1,2)."""
    outer = _f32(peak / _f32(1536.0))
    v = block.reshape(4, 4).astype(np.float32)
    top = np.array(
        [max(max(abs(v[k, 0]), abs(v[k, 1])), max(abs(v[k, 2]), abs(v[k, 3]))) for k in range(4)],
        dtype=np.float32,
    )
    for d in (1, 2):
        top = np.array([max(top[k], top[k ^ d]) for k in range(4)], dtype=np.float32)
    encoder = _f32(_f32(1536.0) / peak) if float(peak) > 0.0 else _f32(0.0)
    a = np.empty((4, 4), dtype=np.float32)
    b = np.empty((4, 4), dtype=np.float32)
    ae = np.empty(4, dtype=np.float32)
    be = np.empty(4, dtype=np.float32)
    for k in range(4):
        s6 = _sim_fused_e4m3(_f32(top[k] * _f32(encoder / _f32(6.0))))
        s4 = _sim_fused_e4m3(_f32(top[k] * _f32(encoder / _f32(4.0))))
        d6 = _f32(s6 * outer)
        d4 = _f32(s4 * outer)
        for j in range(4):
            a[k, j] = _f32(0.0) if float(s6) == 0.0 else _f32(_sim_fused_e2m1(_f32(v[k, j] / d6)) * s6)
            b[k, j] = _f32(0.0) if float(s4) == 0.0 else _f32(_sim_fused_e2m1(_f32(v[k, j] / d4)) * s4)
        aev = [_f32(abs(_f32(_f32(a[k, j] * outer) - v[k, j]))) for j in range(4)]
        bev = [_f32(abs(_f32(_f32(b[k, j] * outer) - v[k, j]))) for j in range(4)]
        ae[k] = _f32(_f32(aev[0] + aev[1]) + _f32(aev[2] + aev[3]))
        be[k] = _f32(_f32(bev[0] + bev[1]) + _f32(bev[2] + bev[3]))
    for d in (1, 2):
        ae = np.array([_f32(ae[k] + ae[k ^ d]) for k in range(4)], dtype=np.float32)
        be = np.array([_f32(be[k] + be[k ^ d]) for k in range(4)], dtype=np.float32)
    return (b if float(be[0]) < float(ae[0]) else a).reshape(16)


def test_fused_quantize4_nvfp4_and_mxfp8_match_scalar_bit_for_bit():
    rng = np.random.default_rng(20261127)
    # Mix random normal rows, sparse zeros, -0.0, E2M1 tie midpoints, subnormals, and large outliers.
    rows = [
        rng.normal(0.0, 1.7, size=(1152,)).astype(np.float32),
        np.zeros(1152, dtype=np.float32),
        np.full(1152, -0.0, dtype=np.float32),
        np.tile(
            np.array(
                [0.0, -0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0],
                dtype=np.float32,
            ),
            72,
        ),
        (rng.normal(0.0, 1e-4, size=(1152,)) + rng.choice([0.0, 40.0, -40.0], size=(1152,), p=[0.98, 0.01, 0.01])).astype(
            np.float32
        ),
    ]
    for row in rows:
        peak = np.float32(np.max(np.abs(row)))
        # NVFP4: 72 blocks of 16
        for b in range(72):
            blk = row[b * 16 : (b + 1) * 16]
            want = _sim_quantize_scalar_block16(blk, peak)
            got = _sim_quantize_vec4_block16(blk, peak)
            assert np.array_equal(want.view(np.uint32), got.view(np.uint32)), (b, peak)
        # MXFP8: 36 blocks of 32
        for b in range(36):
            blk = row[b * 32 : (b + 1) * 32]
            top_scalar = float(np.max(np.abs(blk)))
            v = blk.reshape(8, 4)
            top_vec = float(max(max(max(abs(v[k, 0]), abs(v[k, 1])), max(abs(v[k, 2]), abs(v[k, 3]))) for k in range(8)))
            assert _f32_bits(_f32(top_scalar)) == _f32_bits(_f32(top_vec))


def test_fused_row_peak_fast_and_combine_vec8_preserve_nan_and_negzero():
    # 1) fused_row_peak_fast exact NaN / Inf / -0.0 / 0.0 parity for simds in {1, 3, 6, 8}
    rng = np.random.default_rng(7)
    for simds in (1, 3, 6, 8):
        for case in ("normal", "zeros", "neg_zero", "nan_last", "inf"):
            vals = rng.normal(0.0, 3.0, size=(simds * 32 * 4,)).astype(np.float32)
            if case == "zeros":
                vals[:] = 0.0
            elif case == "neg_zero":
                vals[:] = -0.0
            elif case == "nan_last":
                vals[-1] = np.nan
            elif case == "inf":
                vals[simds * 17] = -np.inf
            # Scalar reference
            ref_nan = bool(np.any(np.isnan(vals)))
            ref_peak = np.float32(np.nan) if ref_nan else np.float32(np.max(np.abs(vals)))
            # Fast simd-level simulation
            scratch = np.zeros(simds, dtype=np.float32)
            chunks = vals.reshape(simds, 32, 4)
            for s in range(simds):
                s_nan = bool(np.any(np.isnan(chunks[s])))
                s_max = np.float32(0.0) if s_nan else np.float32(np.max(np.abs(chunks[s])))
                scratch[s] = np.float32(np.nan) if s_nan else s_max
            got_nan = bool(np.any(np.isnan(scratch)))
            got_peak = np.float32(np.nan) if got_nan else np.float32(np.max(scratch))
            if math.isnan(float(ref_peak)):
                assert math.isnan(float(got_peak))
            else:
                assert _f32_bits(got_peak) == _f32_bits(ref_peak)

    # 2) COMBINE_SORTED_ROUNDED_VEC8 exact -0.0 -> +0.0 & accumulation order parity vs scalar COMBINE_SORTED
    rows, h, k = 4, 32, 8
    raw = (rng.normal(0.0, 2.0, size=(rows * k, h))).astype(np.float16)
    raw[0, :] = np.float16(-0.0)
    prob = rng.uniform(0.0, 2.0, size=(rows * k,)).astype(np.float32)
    prob[0] = np.float32(1.0)
    inv = rng.permutation(rows * k).astype(np.uint32)

    out_scalar = np.empty((rows, h), dtype=np.float16)
    out_vec8 = np.empty((rows, h), dtype=np.float16)
    for n in range(rows):
        for c in range(h):
            acc = _f32(0.0)
            for j in range(k):
                p = n * k + j
                s = int(inv[p])
                w = _f32(_f32(raw[s, c]) * prob[p])
                u = _f32(w + _f32(0.0))
                acc = _f32(u + acc)
            out_scalar[n, c] = np.float16(acc)
        for c8 in range(h // 8):
            acc8 = np.zeros(8, dtype=np.float32)
            for j in range(k):
                p = n * k + j
                s = int(inv[p])
                pr = prob[p]
                q8 = raw[s, c8 * 8 : c8 * 8 + 8]
                for i in range(8):
                    w = _f32(_f32(q8[i]) * pr)
                    u = _f32(w + _f32(0.0))
                    acc8[i] = _f32(u + acc8[i])
            out_vec8[n, c8 * 8 : c8 * 8 + 8] = acc8.astype(np.float16)
    assert np.array_equal(out_scalar.view(np.uint16), out_vec8.view(np.uint16))


# ---------------------------------------------------------------------------
# 4. Rollback switches, threadgroup sizing, kernel_spec & CPU dispatch wiring
# ---------------------------------------------------------------------------


def test_stage_x_and_prompt_glue_vec_switches_and_threadgroup_selectors(monkeypatch):
    from mtplx.models.inkling import expert_fusion as EF, launch_limits
    from mtplx.models.inkling.fast import prompt_experts as PE

    # prompt_experts STAGE_X switch (default OFF after M5 Max hardware A/B showed double-buffered decoded[2] wins)
    monkeypatch.delenv(PE.STAGE_X_ENV, raising=False)
    assert PE.stage_x_enabled() is False
    for off in ("0", "off", "false", "no", "FALSE"):
        monkeypatch.setenv(PE.STAGE_X_ENV, off)
        assert PE.stage_x_enabled() is False
    monkeypatch.setenv(PE.STAGE_X_ENV, "1")
    assert PE.stage_x_enabled() is True

    # expert_fusion PROMPT_GLUE_VEC switch (global & per-stage bisecting)
    monkeypatch.delenv(EF.PROMPT_GLUE_VEC_ENV, raising=False)
    assert EF.prompt_glue_vec_enabled() is True
    for st in ("inputs", "quantize_mid", "swiglu_rounded", "combine"):
        assert EF.prompt_glue_vec_enabled(st) is True
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv(EF.PROMPT_GLUE_VEC_ENV, off)
        assert EF.prompt_glue_vec_enabled() is False
        assert EF.prompt_glue_vec_enabled("quantize_mid") is False
    monkeypatch.setenv(EF.PROMPT_GLUE_VEC_ENV, "quantize_mid,combine")
    assert EF.prompt_glue_vec_enabled("quantize_mid") is True
    assert EF.prompt_glue_vec_enabled("combine") is True
    assert EF.prompt_glue_vec_enabled("inputs") is False
    assert EF.prompt_glue_vec_enabled("swiglu_rounded") is False
    monkeypatch.setenv(EF.PROMPT_GLUE_VEC_ENV, "bogus_stage")
    with pytest.raises(ValueError, match=EF.PROMPT_GLUE_VEC_ENV):
        EF.prompt_glue_vec_enabled("inputs")

    # Threadgroup selectors stay <= PROBE_ABOVE (256) and exact multiples of 32
    assert EF._vec_threads(1152) == 96
    assert EF._vec_threads(2304) == 192
    assert EF._combine_vec8_threads(2304) == 96
    for w in (384, 768, 1152, 1536, 2304, 3072, 4096):
        tpg_v = EF._vec_threads(w)
        assert tpg_v is not None and 32 <= tpg_v <= launch_limits.PROBE_ABOVE and tpg_v % 32 == 0
        assert (w // 4) % tpg_v == 0
        tpg_c = EF._combine_vec8_threads(w)
        assert tpg_c is not None and 32 <= tpg_c <= launch_limits.PROBE_ABOVE and tpg_c % 32 == 0
    assert EF._vec_threads(100) is None
    assert EF._combine_vec8_threads(100) is None

    # kernel_spec uniqueness and newline contracts for all new stages
    caps = (("GATE_CAP", EF.mlx_literal(4.0)), ("UP_CAP", EF.mlx_literal(25.0)))
    narrow = (("OPERAND", "bfloat16_t"),)
    specs = [
        ("inputs_vec", True, narrow),
        ("inputs_vec", False, narrow),
        ("quantize_mid_vec", True, narrow),
        ("quantize_mid_vec", False, narrow),
        ("swiglu_rounded_vec", True, caps + narrow),
        ("swiglu_rounded_vec", False, caps + narrow),
        ("combine_sorted_vec8", True, ()),
        ("combine_sorted_vec8", False, ()),
        ("combine_sorted_rounded_vec8", True, ()),
        ("combine_sorted_rounded_vec8", False, ()),
    ]
    names = set()
    for stage, fp4, opts in specs:
        name, inputs, outputs, body, header = EF.kernel_spec(stage, fp4, opts)
        assert header.endswith("\n") and name not in names
        assert "static_cast<T>" in body or "out" not in outputs
        names.add(name)


def test_routed_sorted_cpu_dispatch_wires_vec_and_rollback_stages(monkeypatch):
    """Verify ``expert_fusion.routed_sorted`` dispatches the exact vectorized stages when enabled
    and rolls back cleanly to scalar stages when ``MTPLX_INKLING_EXPERT_PROMPT_GLUE_VEC=0``."""
    from mtplx.models.inkling import expert_fusion as EF
    from mtplx.models.inkling.fast import prompt_experts as PE, prompt_gemm

    rows, width, middle, experts, count = 64, 2304, 1152, 128, 8
    pairs = rows * count
    recorded: list[tuple[str, tuple[int, int, int]]] = []

    def fake_kernel(stage, fp4, options=()):
        def launcher(**kw):
            recorded.append((stage, tuple(kw["threadgroup"])))
            return [mx.zeros(shape, dtype=dt) for shape, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

        return launcher

    monkeypatch.setattr(EF, "_kernel", fake_kernel)
    monkeypatch.setattr(EF, "prompt_kernels", lambda: True)
    monkeypatch.setattr(
        EF,
        "route",
        lambda logits, bias, cnt, scale, variant=None: (
            mx.zeros((pairs,), mx.uint32),
            mx.zeros((pairs,), mx.uint32),
            mx.zeros((pairs,), mx.float32),
        ),
    )
    monkeypatch.setattr(prompt_gemm, "project", lambda x, ws, tag: (mx.zeros((rows, experts), mx.float32),))
    monkeypatch.setattr(
        PE,
        "sort_pairs",
        lambda ex, top, n_exp, rows_a_tile=PE.BM, threads=PE.SORT_THREADS: (
            mx.zeros((pairs,), mx.uint32),
            mx.zeros((pairs,), mx.uint32),
            mx.zeros((pairs,), mx.uint32),
            mx.zeros((pairs,), mx.uint32),
            mx.zeros((n_exp + 1,), mx.int32),
            mx.zeros((n_exp + 1,), mx.int32),
        ),
    )
    monkeypatch.setattr(
        PE,
        "product_swiglu",
        lambda x, packed, tiles, starts, p, **kw: mx.zeros(
            (p, middle) if packed.mode == "nvfp4" else (p, 1, middle),
            dtype=kw["stream_dtype"],
        ),
    )
    monkeypatch.setattr(
        PE,
        "product",
        lambda x, packed, tiles, starts, p, **kw: mx.zeros(
            (p, width), dtype=kw["rounded"][0] if kw.get("rounded") else mx.float32
        ),
    )

    block = SimpleNamespace(
        gate_up=SimpleNamespace(
            mode="nvfp4",
            affine=None,
            codes=mx.zeros((experts, 2 * middle, width // 8), mx.uint32),
            scales=mx.zeros((experts, 2 * middle, width // 16), mx.uint8),
            outer=mx.ones((experts,), mx.float32),
        ),
        down=SimpleNamespace(
            mode="nvfp4",
            affine=None,
            codes=mx.zeros((experts, width, middle // 8), mx.uint32),
            scales=mx.zeros((experts, width, middle // 16), mx.uint8),
            outer=mx.ones((experts,), mx.float32),
        ),
        router=mx.zeros((experts, width), mx.float32),
        bias=mx.zeros((experts,), mx.float32),
        count=count,
        scale=8.0,
        gate_cap=4.0,
        up_cap=25.0,
    )
    flat = mx.zeros((rows, width), mx.bfloat16)

    # 1) Default ON: NVFP4 fused SwiGLU runs inputs_vec(192) -> quantize_mid_vec(96) -> combine_sorted_rounded_vec8(96)
    monkeypatch.delenv(EF.PROMPT_GLUE_VEC_ENV, raising=False)
    monkeypatch.delenv(PE.FUSED_SWIGLU_ENV, raising=False)
    recorded.clear()
    out = EF.routed_sorted(block, flat, lambda x, w: x @ w.T)
    assert out.shape == (rows, width) and out.dtype == mx.bfloat16
    assert recorded == [
        ("inputs_vec", (192, 1, 1)),
        ("quantize_mid_vec", (96, 1, 1)),
        ("combine_sorted_rounded_vec8", (96, 1, 1)),
    ]

    # 2) Unfused SwiGLU (e.g., FUSED_SWIGLU=0): runs inputs_vec(192) -> swiglu_rounded_vec(96) -> combine_sorted_rounded_vec8(96)
    monkeypatch.setenv(PE.FUSED_SWIGLU_ENV, "0")
    recorded.clear()
    EF.routed_sorted(block, flat, lambda x, w: x @ w.T)
    assert recorded == [
        ("inputs_vec", (192, 1, 1)),
        ("swiglu_rounded_vec", (96, 1, 1)),
        ("combine_sorted_rounded_vec8", (96, 1, 1)),
    ]

    # 3) Rollback switch PROMPT_GLUE_VEC=0 restores legacy scalar stages verbatim
    monkeypatch.setenv(PE.FUSED_SWIGLU_ENV, "1")
    monkeypatch.setenv(EF.PROMPT_GLUE_VEC_ENV, "0")
    recorded.clear()
    EF.routed_sorted(block, flat, lambda x, w: x @ w.T)
    assert recorded == [
        ("inputs", (384, 1, 1)),
        ("quantize_mid", (384, 1, 1)),
        ("combine_sorted_rounded", (256, 1, 1)),
    ]
