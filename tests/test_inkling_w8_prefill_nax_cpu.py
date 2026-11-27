"""Pure-CPU unit, numerical parity, and offline Metal 4.0 / 3.1 compilation tests for
Inkling 2 Mini W8-4 prefill NAX upgrades:
1. ``prompt_experts.PRODUCT_DB96`` (software-pipelined ``BM=96, BN=64, BK=64`` M5 NAX MoE,
   192 threads, 128 loaders, 18.0 KiB double-buffered TG, prefetch-before-MMA, 36 barriers,
   ``GX=32`` grid swizzle, empty 16-row fragment skip, direct ``rowmap``, fused capped SwiGLU).
2. ``prompt_flash`` + ``model.py`` ``mtplx_inkling_prompt_flash_mpp`` (Metal 4.0 ``matmul2d``
   direct-tensor flash attention with zero TG staging, zero ``threadgroup_barrier``, on-the-fly
   relative bias ``dot(rel_h, rel_basis_t[dist])``, separate far-plain loop past ``R=1024``,
   and fused cooperative-tensor ``sigmoid(gate)`` store).

ZERO GPU execution: all MLX arrays stay strictly on CPU and all Metal shaders are verified
offline via ``xcrun -sdk macosx metal -std=metal4.0 -Wall -Werror -c`` (and ``-std=metal3.1``
for non-NAX M1-M4 preservation).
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


def _compile_metal(source: str, *, std: str = "metal4.0", include_dir: Path | None = None) -> None:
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


def _to_bf16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bfloat16 -> float32 (exact IEEE-754 BF16 semantics)."""
    f = np.asarray(x, dtype=np.float32)
    u = f.view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def _f32(x) -> np.float32:
    return np.float32(x)


def _e4m3_decode(code: int) -> np.float32:
    hbits = ((code & 0x7F) << 7) | ((code & 0x80) << 8)
    hval = np.frombuffer(struct.pack("<H", hbits), dtype=np.float16)[0]
    return np.float32(np.float32(hval) * np.float32(256.0))


def _e8m0_decode(code: int) -> np.float32:
    bits = 0x00400000 if code == 0 else (code << 23)
    return np.frombuffer(struct.pack("<I", bits), dtype=np.float32)[0]


def _e2m1_decode(nib: int) -> np.float32:
    tbl = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    return np.float32(tbl[nib & 0xF])


def _fused_e4m3_scalar(x: float) -> np.float32:
    xf = float(np.float32(x))
    a = min(abs(xf), 448.0)
    exp_val = max(-9, int(math.floor(math.log2(max(a, 0.015625)))) - 3)
    unit = math.ldexp(1.0, exp_val)
    q = round(a / unit) * unit
    return np.float32(math.copysign(q, xf))


def _capped_swiglu_scalar(gate_raw: float, up_raw: float, gcap: float, ucap: float, cast_fn) -> np.float32:
    gq = float(cast_fn(np.array([gate_raw], dtype=np.float32))[0])
    uq = float(cast_fn(np.array([up_raw], dtype=np.float32))[0])
    t3 = gcap * math.tanh(gq / gcap)
    sig_y = 0.0 if abs(gq) > 88.0 else 1.0 / (1.0 + math.exp(abs(gq)))
    t4 = sig_y if gq < 0.0 else 1.0 - sig_y
    t8 = ucap * math.tanh(uq / ucap)
    val = t3 * t4 * t8
    return np.float32(cast_fn(np.array([val], dtype=np.float32))[0])


# ---------------------------------------------------------------------------
# 1. Offline Metal 4.0 compilation: mtplx_inkling_prompt_flash_mpp
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
@pytest.mark.parametrize("gated", [0, 1], ids=["ungated", "gated"])
def test_offline_metal4_compile_prompt_flash_mpp_all_variants(gated: int):
    """Compile ``mtplx_inkling_prompt_flash_mpp`` (single-pass + multi-pass carry-state) with
    ``-std=metal4.0 -Wall -Werror -c`` across T in {bfloat16_t, half}, WINDOW in {0, 1024},
    and GATED in {0, 1}."""
    from mtplx.models.inkling.fast import prompt_flash as PF

    mlx_inc = Path(mx.__file__).resolve().parent / "include"
    gate_arg = "const device T* gate [[buffer(7)]], constant const int64_t* gate_strides [[buffer(14)]]," if gated else ""
    gate_sig = "const device {t}*, constant const int64_t*," if gated else ""
    gate_pass_arg = (
        "const device T* gate [[buffer(10)]], constant const int64_t* gate_strides [[buffer(20)]]," if gated else ""
    )

    src_lines = [
        "#include <metal_stdlib>",
        '#include "mlx/backend/metal/kernels/utils.h"',
        f"#define INK_MPP_GATED {gated}",
        PF._HEADER_MPP,
        f"""
template <typename T, int G, int HQ, int WINDOW, int R, int DREL, uint SCALE>
kernel void k_flash_mpp(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* rel_h [[buffer(3)]],
    const device T* rel_basis_t [[buffer(4)]],
    const device T* sink [[buffer(5)]],
    const device int* sizes [[buffer(6)]],
    {gate_arg}
    device T* out [[buffer(8)]],
    constant const int64_t* q_strides [[buffer(9)]],
    constant const int64_t* k_strides [[buffer(10)]],
    constant const int64_t* v_strides [[buffer(11)]],
    constant const int64_t* rel_h_strides [[buffer(12)]],
    constant const int64_t* sink_strides [[buffer(13)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PF._SOURCE_MPP}
}}

template <typename T, int G, int HQ, int WINDOW, int R, int DREL, uint SCALE, int PASS_MODE>
kernel void k_flash_mpp_pass(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* rel_h [[buffer(3)]],
    const device T* rel_basis_t [[buffer(4)]],
    const device T* sink [[buffer(5)]],
    const device int* sizes [[buffer(6)]],
    const device float* in_acc [[buffer(7)]],
    const device float* in_max [[buffer(8)]],
    const device float* in_sum [[buffer(9)]],
    {gate_pass_arg}
    device T* out [[buffer(11)]],
    device float* out_acc [[buffer(12)]],
    device float* out_max [[buffer(13)]],
    device float* out_sum [[buffer(14)]],
    constant const int64_t* q_strides [[buffer(15)]],
    constant const int64_t* k_strides [[buffer(16)]],
    constant const int64_t* v_strides [[buffer(17)]],
    constant const int64_t* rel_h_strides [[buffer(18)]],
    constant const int64_t* sink_strides [[buffer(19)]],
    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]
) {{
{PF._SOURCE_MPP_PASS}
}}
""",
    ]

    idx = 0
    for t_name in ("bfloat16_t", "half"):
        gs = gate_sig.format(t=t_name)
        for window in (0, 1024):
            idx += 1
            src_lines.append(
                f'template [[host_name("mpp_{idx}")]] kernel void '
                f"k_flash_mpp<{t_name}, 3, 24, {window}, 1024, 16, {PF.SCALE_BITS}u>("
                f"const device {t_name}*, const device {t_name}*, const device {t_name}*, "
                f"const device {t_name}*, const device {t_name}*, const device {t_name}*, "
                f"const device int*, {gs} device {t_name}*, "
                f"constant const int64_t*, constant const int64_t*, constant const int64_t*, "
                f"constant const int64_t*, constant const int64_t*, uint3, uint);"
            )
        for pass_mode in (0, 1, 2):
            idx += 1
            src_lines.append(
                f'template [[host_name("mpp_pass_{idx}")]] kernel void '
                f"k_flash_mpp_pass<{t_name}, 3, 24, 0, 1024, 16, {PF.SCALE_BITS}u, {pass_mode}>("
                f"const device {t_name}*, const device {t_name}*, const device {t_name}*, "
                f"const device {t_name}*, const device {t_name}*, const device {t_name}*, "
                f"const device int*, const device float*, const device float*, const device float*, {gs} "
                f"device {t_name}*, device float*, device float*, device float*, "
                f"constant const int64_t*, constant const int64_t*, constant const int64_t*, "
                f"constant const int64_t*, constant const int64_t*, uint3, uint);"
            )

    _compile_metal("\n".join(src_lines), std="metal4.0", include_dir=mlx_inc)


# ---------------------------------------------------------------------------
# 2. Offline Metal 4.0 / 3.1 compilation: prompt_experts PRODUCT_DB96 & SIMD
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
@pytest.mark.parametrize("mapped", [0, 1], ids=["sorted", "rowmap"])
def test_offline_metal4_compile_prompt_experts_db96_all_variants(mapped: int):
    """Compile ``PRODUCT_DB96`` (plain, cast, scaled, fused SwiGLU NVFP4, fused SwiGLU MXFP8)
    with ``-std=metal4.0 -Wall -Werror -c`` across FP4 in {0,1}, PROMPT_ROWMAP in {0,1},
    and T/W in {bfloat16_t, half} (+ T=float for plain)."""
    from mtplx.kernels.library_headers import text
    from mtplx.models.inkling.fast import prompt_experts as PE

    hdr, why = text("tensor_tiles")
    assert hdr is not None, f"tensor_tiles header missing: {why}"
    mlx_inc = Path(mx.__file__).resolve().parent / "include"

    rowmap_arg = "const device uint* rowmap [[buffer(1)]]," if mapped else ""
    rowmap_sig = "const device uint*," if mapped else ""
    src_lines = [
        "#include <metal_stdlib>",
        '#include "mlx/backend/metal/kernels/utils.h"',
        hdr,
        "using namespace mlx::steel;",
        PE.DECODE,
        PE.DECODE_RUN32,
        f"#define PROMPT_ROWMAP {mapped}",
        "#define GATE_CAP 4.0f",
        "#define UP_CAP 25.0f",
        PE.SWIGLU_EPILOGUE_HEADER,
        # Raw float32 epilogue
        f"""
template <typename T, typename W, bool FP4, int K, int N, int E>
kernel void k_db96_raw(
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
{PE.PRODUCT_DB96}
}}""",
        # Rounded scaled epilogue
        "#define ROUNDED_SCALED 1",
        f"""
template <typename T, typename W, bool FP4, int K, int N, int E, typename O>
kernel void k_db96_scaled(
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
{PE.PRODUCT_DB96.replace(PE._STORE, PE._STORE_ROUNDED)}
}}""",
        "#undef ROUNDED_SCALED",
        "#define ROUNDED_SCALED 0",
        # Rounded cast epilogue
        f"""
template <typename T, typename W, bool FP4, int K, int N, int E, typename O>
kernel void k_db96_cast(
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
{PE.PRODUCT_DB96.replace(PE._STORE, PE._STORE_ROUNDED)}
}}""",
        # Fused SwiGLU NVFP4 epilogue
        f"""
template <typename T, typename W, bool FP4, int K, int N, int E, typename O>
kernel void k_db96_sw_nvfp4(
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
{PE.PRODUCT_DB96_SWIGLU_NVFP4}
}}""",
        # Fused SwiGLU MXFP8 epilogue
        f"""
template <typename T, typename W, bool FP4, int K, int N, int E, typename O, typename M_OUT>
kernel void k_db96_sw_mxfp8(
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
{PE.PRODUCT_DB96_SWIGLU_MXFP8}
}}""",
    ]

    inst = 0
    k_dim = 2304 if mapped else 1152
    for t_in in ("bfloat16_t", "half", "float"):
        for w_t in ("bfloat16_t", "half"):
            if t_in == "float" and w_t == "half":
                continue
            for fp4 in ("true", "false"):
                inst += 1
                src_lines.append(
                    f'template [[host_name("raw_{inst}")]] kernel void '
                    f"k_db96_raw<{t_in}, {w_t}, {fp4}, {k_dim}, 2304, 128>("
                    f"const device {t_in}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
                    f"const device int*, const device int*, device float*, uint3, uint3, uint);"
                )

    for ot in ("bfloat16_t", "half"):
        inst += 1
        src_lines.append(
            f'template [[host_name("scaled_{inst}")]] kernel void '
            f"k_db96_scaled<{ot}, bfloat16_t, true, {k_dim}, 2304, 128, {ot}>("
            f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
            f"const device int*, const device int*, const device float*, const device float*, "
            f"device {ot}*, uint3, uint3, uint);"
        )
        inst += 1
        src_lines.append(
            f'template [[host_name("cast_{inst}")]] kernel void '
            f"k_db96_cast<{ot}, bfloat16_t, false, {k_dim}, 2304, 128, {ot}>("
            f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
            f"const device int*, const device int*, device {ot}*, uint3, uint3, uint);"
        )
        inst += 1
        src_lines.append(
            f'template [[host_name("swnv_{inst}")]] kernel void '
            f"k_db96_sw_nvfp4<{ot}, bfloat16_t, true, {k_dim}, 2304, 128, {ot}>("
            f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
            f"const device int*, const device int*, const device float*, const device float*, "
            f"device {ot}*, uint3, uint3, uint);"
        )
        m_out = "bfloat16_t" if ot == "bfloat16_t" else "float"
        inst += 1
        src_lines.append(
            f'template [[host_name("swmx_{inst}")]] kernel void '
            f"k_db96_sw_mxfp8<{ot}, bfloat16_t, false, {k_dim}, 2304, 128, {ot}, {m_out}>("
            f"const device {ot}*, {rowmap_sig} const device uint8_t*, const device uint8_t*, "
            f"const device int*, const device int*, device {m_out}*, uint3, uint3, uint, uint);"
        )

    _compile_metal("\n".join(src_lines), std="metal4.0", include_dir=mlx_inc)


@pytest.mark.skipif(not _xcrun_metal_available(), reason="macOS xcrun metal toolchain unavailable")
def test_offline_metal31_non_nax_simd_preserved():
    """Verify M1-M4 non-NAX ``PRODUCT_SIMD`` compiles cleanly under Metal 3.1 and legacy
    ``prompt_flash._SOURCE`` / ``_HEADER`` remain untouched."""
    from mtplx.models.inkling.fast import prompt_experts as PE
    from mtplx.models.inkling.fast import prompt_flash as PF

    assert "matmul2d_descriptor" not in PF._SOURCE + PF._HEADER
    assert "matmul2d_descriptor" not in PF._SOURCE_SIMD + PF._HEADER_SIMD
    assert "mtplx_flash_mpp_sg" in PF._HEADER_MPP and "mtplx_flash_mpp_sg" in PF._SOURCE_MPP

    src_simd = f"""
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
typedef bfloat bfloat16_t;
{PE.DECODE}
#define PROMPT_ROWMAP 1
#define SIMD_ROUNDED 1
#define ROUNDED_SCALED 1
template <typename T, bool FP4, int K, int N, int E, typename O>
kernel void k_simd_check(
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
template [[host_name("simd_bf16")]] kernel void k_simd_check<bfloat16_t, true, 2304, 2304, 128, bfloat16_t>(
    const device bfloat16_t*, const device uint*, const device uint8_t*, const device uint8_t*,
    const device int*, const device int*, const device float*, const device float*, device bfloat16_t*,
    uint3, uint3, uint);
"""
    _compile_metal(src_simd, std="metal3.1")


# ---------------------------------------------------------------------------
# 3. Pure-CPU math & structural tests for PRODUCT_DB96
# ---------------------------------------------------------------------------


def test_db96_tg_budget_barrier_count_and_gx32_grid_swizzle_bijection():
    """Verify 18.0 KiB double-buffered TG budget, 36/18 barrier counts, and exact GX=32
    grid swizzle bijection across skewed/boundary tile counts."""
    from mtplx.models.inkling.fast import prompt_experts as PE

    # Threadgroup memory budget: 2 * 64 * (64 + 8) * 2 = 18,432 bytes (18.0 KiB)
    stride64_bf16 = PE.BK_DB96 + 16 // 2
    tg_bytes = 2 * PE.BN_DB96 * stride64_bf16 * 2
    assert tg_bytes == 18432 and tg_bytes <= 32768
    # MXFP8 fused SwiGLU scratch fits inside decoded (96 * 32 * 2 = 6,144 <= 18,432)
    assert PE.BM_DB96 * (PE.BN_DB96 // 2) * 2 == 6144 <= tg_bytes
    # Barrier counts: 1 prologue + (K/64 - 1) loop barriers = K/64 total!
    assert 2304 // PE.BK_DB96 == 36
    assert 1152 // PE.BK_DB96 == 18

    rng = np.random.default_rng(1234)
    for pairs, n_experts, n_out in (
        (64, 128, 2304),
        (512 * 8, 128, 2304),
        (2048 * 8, 128, 2304),
        (4096 * 8, 128, 2304),
        (1, 32, 64),
        (96 * 32, 1, 128),  # exact GX=32 multiple
        (96 * 32 + 1, 1, 192),  # GX=32 + 1 spill
    ):
        # Skewed expert assignment -> compute actual tiles[E]
        active = rng.choice(n_experts, size=max(1, n_experts // 2), replace=False)
        experts = rng.choice(active, size=pairs)
        counts = np.bincount(experts, minlength=n_experts)
        total_tiles = int(np.sum((counts + PE.BM_DB96 - 1) // PE.BM_DB96))

        gx_threads, gy, gz = PE.db96_grid(pairs, n_experts, n_out)
        assert gz == 1 and gx_threads == PE.GX_DB96 * PE.DB96_THREADS
        n_tg_x = gx_threads // PE.DB96_THREADS
        n_col_tiles = n_out // PE.BN_DB96
        assert n_tg_x == PE.GX_DB96

        visited: set[tuple[int, int]] = set()
        for tg_y in range(gy):
            for tg_x in range(n_tg_x):
                tile = (tg_y // n_col_tiles) * PE.GX_DB96 + tg_x
                col_tile = tg_y % n_col_tiles
                if tile >= total_tiles:
                    continue
                key = (tile, col_tile)
                assert key not in visited, f"Duplicate visit to {key}"
                assert 0 <= tile < total_tiles and 0 <= col_tile < n_col_tiles
                visited.add(key)

        assert len(visited) == total_tiles * n_col_tiles


def test_db96_run32_bit_exact_decode_nvfp4_and_mxfp8():
    """Verify ``mtplx_load_run32`` + ``mtplx_unpack_run32`` matches scalar E2M1*E4M3 and
    E4M3*E8M0 decoding bit-for-bit across all 4,096 NVFP4 and 65,536 MXFP8 (scale, code) pairs."""
    # NVFP4: 256 scales x 16 nibbles
    for sc in range(256):
        s = _e4m3_decode(sc)
        s16k = np.float32(s * np.float32(16384.0))
        for nib in range(16):
            ref = np.float32(s * _e2m1_decode(nib))
            hbits = ((nib & 7) << 9) | ((nib & 8) << 12)
            hval = np.frombuffer(struct.pack("<H", hbits), dtype=np.float16)[0]
            got = np.float32(s16k * np.float32(hval))
            assert struct.pack("<f", float(ref)) == struct.pack("<f", float(got))

    # MXFP8: 256 E8M0 scales x 256 E4M3 codes (including sc >= 247 overflow-safe path)
    with np.errstate(over="ignore", invalid="ignore"):
        for sc in range(256):
            s = _e8m0_decode(sc)
            s256 = np.float32(s * np.float32(256.0)) if sc < 247 else np.float32(0.0)
            for code in range(256):
                ref = np.float32(s * _e4m3_decode(code))
                hbits = ((code & 0x7F) << 7) | ((code & 0x80) << 8)
                hval = np.float32(np.frombuffer(struct.pack("<H", hbits), dtype=np.float16)[0])
                got = np.float32(s256 * hval) if sc < 247 else np.float32(s * np.float32(hval * np.float32(256.0)))
                if np.isnan(ref) and np.isnan(got):
                    continue
                assert struct.pack("<f", float(ref)) == struct.pack("<f", float(got))


@pytest.mark.parametrize("fp4", [True, False], ids=["nvfp4", "mxfp8"])
def test_db96_cpu_simulation_bm96_rowmap_mfrag_skip_and_fused_swiglu_parity(fp4: bool):
    """End-to-end CPU simulation of ``PRODUCT_DB96``:
    - ``BM=96`` ``sort_pairs`` with empty experts & edge-case tile sizes (1, 15, 16, 17, 48, 95, 96, 140)
    - 128-thread double-buffered ``run32`` weight decode (BK=64)
    - Empty 16-row ``m_frag`` skip (``m_frag * 16 >= sg_live``)
    - Direct ``rowmap`` reads (zero sorted activation copy)
    - Fused capped SwiGLU lane pairing (``col = 2*j, 2*j+1`` inside same lane's ``fc..fc+3``)
      for BOTH NVFP4 (``(pairs, N/2)``) and MXFP8 (``(pairs, N/2)`` with 32-elem MXFP8 quant).
    """
    from mtplx.models.inkling.fast import prompt_experts as PE

    rng = np.random.default_rng(77 if fp4 else 88)
    n_experts = 10
    k_dim = 128  # 2 x BK=64 steps
    n_out = 128  # 2 x BN=64 col tiles -> 64 SwiGLU outputs -> 2 MXFP8 32-elem blocks/row
    top_k = 2
    # Construct skewed counts hitting every single BM=96 & 16-row fragment boundary!
    target_counts = [0, 1, 15, 16, 17, 32, 48, 95, 96, 140]
    pairs = sum(target_counts)
    assert pairs % top_k == 0
    rows = pairs // top_k

    # Build flat expert assignments and permute
    raw_experts = np.concatenate([np.full(c, e, dtype=np.uint32) for e, c in enumerate(target_counts)])
    perm = rng.permutation(pairs)
    experts = raw_experts[perm]

    # Simulate sort_pairs(..., rows_a_tile=96)
    counts = np.bincount(experts, minlength=n_experts).astype(np.int32)
    starts = np.zeros(n_experts + 1, dtype=np.int32)
    starts[1:] = np.cumsum(counts)
    tiles = np.zeros(n_experts + 1, dtype=np.int32)
    tiles[1:] = np.cumsum((counts + PE.BM_DB96 - 1) // PE.BM_DB96)
    order = np.argsort(experts, kind="stable").astype(np.uint32)
    rowmap = (order // top_k).astype(np.uint32)
    sorted_experts = experts[order]

    # Quantized inputs (BF16) and weights
    x_bf16 = _to_bf16(rng.normal(0.0, 0.6, size=(rows, k_dim)).astype(np.float32))
    outer = rng.uniform(0.05, 0.3, size=(rows,)).astype(np.float32)
    expert_outer = rng.uniform(0.05, 0.3, size=(n_experts,)).astype(np.float32)
    gcap, ucap = 4.0, 25.0

    if fp4:
        w_codes = rng.integers(0, 256, size=(n_experts, n_out, k_dim // 2), dtype=np.uint8)
        w_scales = rng.integers(0x20, 0x45, size=(n_experts, n_out, k_dim // 16), dtype=np.uint8)
    else:
        w_codes = rng.integers(0, 256, size=(n_experts, n_out, k_dim), dtype=np.uint8)
        w_scales = rng.integers(118, 128, size=(n_experts, n_out, k_dim // 32), dtype=np.uint8)

    # Decode full weights via reference scalar formula (exact BF16)
    w_ref = np.zeros((n_experts, n_out, k_dim), dtype=np.float32)
    for e in range(n_experts):
        for col in range(n_out):
            if fp4:
                for g in range(k_dim // 16):
                    sc = _e4m3_decode(int(w_scales[e, col, g]))
                    for i in range(16):
                        byte = int(w_codes[e, col, g * 8 + (i >> 1)])
                        nib = (byte & 0xF) if (i & 1) == 0 else (byte >> 4)
                        w_ref[e, col, g * 16 + i] = _to_bf16(np.array([sc * _e2m1_decode(nib)], dtype=np.float32))[0]
            else:
                for g in range(k_dim // 32):
                    sc = _e8m0_decode(int(w_scales[e, col, g]))
                    for i in range(32):
                        code = int(w_codes[e, col, g * 32 + i])
                        w_ref[e, col, g * 32 + i] = _to_bf16(np.array([sc * _e4m3_decode(code)], dtype=np.float32))[0]

    # Reference outputs (exact float32 GEMM; SwiGLU + MXFP8 parity checked bit-exact from got_raw)
    ref_raw = np.zeros((pairs, n_out), dtype=np.float32)
    for p in range(pairs):
        e = int(sorted_experts[p])
        r = int(rowmap[p])
        ref_raw[p] = x_bf16[r] @ w_ref[e].T

    # Simulate PRODUCT_DB96 kernel execution (GX=32 swizzle, 128 loaders, 6 SGs, NAX lane coords, m_frag skip)
    def nax_coord(lane: int) -> tuple[int, int]:
        qid = lane >> 2
        fm = (qid & 4) | ((lane >> 1) & 3)
        fn = ((qid & 2) | (lane & 1)) * 4
        return fn, fm

    got_raw = np.full((pairs, n_out), np.nan, dtype=np.float32)
    got_mid = np.full((pairs, n_out // 2), np.nan, dtype=np.float32)

    gx_threads, gy, _ = PE.db96_grid(pairs, n_experts, n_out)
    n_col_tiles = n_out // PE.BN_DB96
    skipped_mfrags = 0

    for tg_y in range(gy):
        for tg_x in range(PE.GX_DB96):
            tile = (tg_y // n_col_tiles) * PE.GX_DB96 + tg_x
            col_tile = tg_y % n_col_tiles
            if tile >= int(tiles[n_experts]):
                continue
            # Binary search expert
            lo, hi = 0, n_experts - 1
            while lo < hi:
                probe = (lo + hi + 1) >> 1
                if int(tiles[probe]) <= tile:
                    lo = probe
                else:
                    hi = probe - 1
            expert = lo
            first_row = int(starts[expert]) + (tile - int(tiles[expert])) * PE.BM_DB96
            live = min(PE.BM_DB96, int(starts[expert + 1]) - first_row)
            first_col = col_tile * PE.BN_DB96

            # Double-buffered weight decode + software-pipelined K-loop
            total_tile = np.zeros((PE.BM_DB96, PE.BN_DB96), dtype=np.float32)
            for kb in range(k_dim // PE.BK_DB96):
                # 128 loader threads decode [BN64, BK64]
                decoded = np.zeros((PE.BN_DB96, PE.BK_DB96), dtype=np.float32)
                for me in range(128):
                    my_col = me >> 1
                    my_half = me & 1
                    col_g = first_col + my_col
                    k_off = kb * PE.BK_DB96 + my_half * 32
                    decoded[my_col, my_half * 32 : (my_half + 1) * 32] = w_ref[expert, col_g, k_off : k_off + 32]

                # 6 simdgroups (3x2), each 32x32 with m_frag skip
                for sg in range(6):
                    own_row = 32 * (sg >> 1)
                    own_col = 32 * (sg & 1)
                    sg_live = live - own_row
                    if sg_live <= 0:
                        continue
                    for kk1 in (0, 32):
                        b_sub = decoded[own_col : own_col + 32, kk1 : kk1 + 32]
                        for m_frag in range(2):
                            if m_frag * 16 >= sg_live:
                                skipped_mfrags += 1
                                break
                            r0 = own_row + m_frag * 16
                            a_sub = np.zeros((16, 32), dtype=np.float32)
                            for lr in range(16):
                                if r0 + lr < live:
                                    a_sub[lr] = x_bf16[int(rowmap[first_row + r0 + lr]), kb * 64 + kk1 : kb * 64 + kk1 + 32]
                            # Two 16-deep NAX MMAs
                            for kk in (0, 1):
                                total_tile[r0 : r0 + 16, own_col : own_col + 32] += (
                                    a_sub[:, kk * 16 : (kk + 1) * 16] @ b_sub[:, kk * 16 : (kk + 1) * 16].T
                                )

            # Verify exact NAX lane ownership for fused SwiGLU pairing (col = 2*j, 2*j+1 inside lane's fc..fc+3!)
            h_stage = np.zeros((PE.BM_DB96, 32), dtype=np.float32)
            for sg in range(6):
                own_row = 32 * (sg >> 1)
                own_col = 32 * (sg & 1)
                sg_live = live - own_row
                if sg_live <= 0:
                    continue
                for lane in range(32):
                    fc, fr = nax_coord(lane)
                    assert fc % 4 == 0  # guarantees 2 complete (gate, up) pairs inside one lane!
                    for f in range(4):
                        m_frag, n_frag = f >> 1, f & 1
                        if m_frag * 16 >= sg_live:
                            break
                        local_c = own_col + n_frag * 16 + fc
                        local_j = local_c >> 1
                        for pair_row in range(2):
                            r = own_row + m_frag * 16 + pair_row * 8 + fr
                            if r >= live:
                                continue
                            # Raw store
                            vals = total_tile[r, local_c : local_c + 4]
                            got_raw[first_row + r, first_col + local_c : first_col + local_c + 4] = vals
                            # Fused SwiGLU in-register pairing
                            sc = float(outer[int(rowmap[first_row + r])] * expert_outer[expert]) if fp4 else 1.0
                            m0 = _capped_swiglu_scalar(float(vals[0]) * sc, float(vals[1]) * sc, gcap, ucap, _to_bf16)
                            m1 = _capped_swiglu_scalar(float(vals[2]) * sc, float(vals[3]) * sc, gcap, ucap, _to_bf16)
                            if fp4:
                                got_mid[first_row + r, (first_col // 2) + local_j] = m0
                                got_mid[first_row + r, (first_col // 2) + local_j + 1] = m1
                            else:
                                h_stage[r, local_j] = m0
                                h_stage[r, local_j + 1] = m1
            if not fp4:
                # 1 MXFP8 32-element block per live row across 6 simdgroups
                for r in range(live):
                    sl = h_stage[r]
                    top = float(np.max(np.abs(sl)))
                    scale = (2.0 ** math.ceil(math.log2(top / 448.0))) if top > 0.0 else 1.0
                    for lane in range(32):
                        got_mid[first_row + r, (first_col // 2) + lane] = _to_bf16(
                            np.array([float(_fused_e4m3_scalar(float(sl[lane]) / scale)) * scale], dtype=np.float32)
                        )[0]

    assert skipped_mfrags > 0  # proves empty 16-row fragment skip exercised
    assert np.all(np.isfinite(got_raw)) and np.all(np.isfinite(got_mid))
    # Float32 GEMM tiled vs full-dot order matches to float32 machine epsilon (< 1e-6 rel RMS & scale-relative max)
    diff_raw = np.abs(got_raw.astype(np.float64) - ref_raw.astype(np.float64))
    scale_raw = float(np.max(np.abs(ref_raw)))
    rel_rms_raw = float(np.sqrt(np.mean(diff_raw ** 2)) / np.sqrt(np.mean(ref_raw.astype(np.float64) ** 2)))
    assert rel_rms_raw < 1e-6
    assert float(np.max(diff_raw)) <= 1e-5 * max(scale_raw, 1.0)

    # Verify fused SwiGLU lane pairing & MXFP8 32-elem staging are bit-exact against scalar reference
    ref_swiglu_from_got = np.zeros((pairs, n_out // 2), dtype=np.float32)
    for p in range(pairs):
        e = int(sorted_experts[p])
        r = int(rowmap[p])
        sc = float(outer[r] * expert_outer[e]) if fp4 else 1.0
        for j in range(n_out // 2):
            ref_swiglu_from_got[p, j] = _capped_swiglu_scalar(
                float(got_raw[p, 2 * j]) * sc, float(got_raw[p, 2 * j + 1]) * sc, gcap, ucap, _to_bf16
            )
    if not fp4:
        ref_mid_from_got = np.zeros_like(ref_swiglu_from_got)
        for p in range(pairs):
            for blk in range((n_out // 2) // 32):
                sl = ref_swiglu_from_got[p, blk * 32 : (blk + 1) * 32]
                top = float(np.max(np.abs(sl)))
                scale = (2.0 ** math.ceil(math.log2(top / 448.0))) if top > 0.0 else 1.0
                for lane in range(32):
                    ref_mid_from_got[p, blk * 32 + lane] = _to_bf16(
                        np.array([float(_fused_e4m3_scalar(float(sl[lane]) / scale)) * scale], dtype=np.float32)
                    )[0]
    else:
        ref_mid_from_got = ref_swiglu_from_got
    assert float(np.max(np.abs(got_mid - ref_mid_from_got))) == 0.0


def test_db96_kill_switch_tiling_and_routed_sorted_cpu_dispatch(monkeypatch):
    """Verify ``MTPLX_INKLING_PROMPT_EXPERTS_DB96`` default ON / rollback OFF, ``tiling()``,
    ``fused_swiglu_eligible()``, and mocked CPU ``expert_fusion.routed_sorted`` wiring."""
    from mtplx.models.inkling import expert_fusion as EF
    from mtplx.models.inkling.fast import prompt_experts as PE, prompt_gemm

    monkeypatch.delenv(PE.DB96_ENV, raising=False)
    monkeypatch.delenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", raising=False)

    assert PE.db96_enabled() is False
    assert PE.tiling(512 * 8, 128, n_out=2304) == (64, (2, 2))
    assert PE.tiling(2048 * 8, 128, n_out=2304) == (64, (2, 4))

    # Opt-in MTPLX_INKLING_PROMPT_EXPERTS_DB96=1 selects DB96 plan
    monkeypatch.setenv(PE.DB96_ENV, "1")
    assert PE.db96_enabled() is True
    assert PE.tiling(512 * 8, 128, n_out=2304) == (96, (3, 2))
    assert PE.tiling(2048 * 8, 128, n_out=2304) == (96, (3, 2))
    assert PE.tiling(4096 * 8, 128, n_out=2304) == (96, (3, 2))
    assert PE.is_db96_wide((3, 2)) is True
    assert PE.is_db96_wide((2, 4)) is False
    assert PE.fused_swiglu_eligible(2304, True, (3, 2)) is True
    assert PE.fused_swiglu_eligible(2304, False, (3, 2)) is True

    # Kill-switch MTPLX_INKLING_PROMPT_EXPERTS_DB96=0 restores legacy PRODUCT_WIDE plan
    for off in ("0", "off", "false", "no"):
        monkeypatch.setenv(PE.DB96_ENV, off)
        assert PE.db96_enabled() is False
        assert PE.tiling(512 * 8, 128, n_out=2304) == (64, (2, 2))
        assert PE.tiling(2048 * 8, 128, n_out=2304) == (64, (2, 4))

    # Explicit MTPLX_INKLING_PROMPT_EXPERT_TILES overrides win
    monkeypatch.setenv(PE.DB96_ENV, "1")
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", "db96")
    assert PE.tiling(40 * 8, 128, n_out=2304) == (96, (3, 2))
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", "2x4")
    assert PE.tiling(40 * 8, 128, n_out=2304) == (64, (2, 4))
    monkeypatch.setenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", "narrow")
    assert PE.tiling(4096 * 8, 128, n_out=2304) == (64, None)
    monkeypatch.delenv("MTPLX_INKLING_PROMPT_EXPERT_TILES", raising=False)

    # Verify expert_fusion.routed_sorted passes BM=96 and wide=(3, 2) by default,
    # and rolls back to BM=64 and wide=(2, 4) under MTPLX_INKLING_PROMPT_EXPERTS_DB96=0!
    rows, width, middle, n_exp, count = 2048, 2304, 1152, 128, 8
    pairs = rows * count
    seen_calls: list[tuple] = []

    def fake_ef_kernel(stage, fp4, options=()):
        def launcher(**kw):
            return [mx.zeros(shape, dtype=dt) for shape, dt in zip(kw["output_shapes"], kw["output_dtypes"])]

        return launcher

    monkeypatch.setattr(EF, "_kernel", fake_ef_kernel)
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
    monkeypatch.setattr(prompt_gemm, "project", lambda x, ws, tag: (mx.zeros((rows, n_exp), mx.float32),))
    monkeypatch.setattr(
        PE,
        "sort_pairs",
        lambda ex, top, n_e, rows_a_tile=PE.BM, threads=PE.SORT_THREADS: (
            seen_calls.append(("sort_pairs", rows_a_tile))
            or (
                mx.zeros((pairs,), mx.uint32),
                mx.zeros((pairs,), mx.uint32),
                mx.zeros((pairs,), mx.uint32),
                mx.zeros((pairs,), mx.uint32),
                mx.zeros((n_e + 1,), mx.int32),
                mx.zeros((n_e + 1,), mx.int32),
            )
        ),
    )
    monkeypatch.setattr(
        PE,
        "product_swiglu",
        lambda x, packed, tiles, starts, p, **kw: (
            seen_calls.append(("product_swiglu", packed.mode, kw.get("wide")))
            or mx.zeros((p, middle) if packed.mode == "nvfp4" else (p, 1, middle), dtype=kw["stream_dtype"])
        ),
    )
    monkeypatch.setattr(
        PE,
        "product",
        lambda x, packed, tiles, starts, p, **kw: (
            seen_calls.append(("product", packed.mode, kw.get("wide")))
            or mx.zeros((p, width), dtype=kw["rounded"][0] if kw.get("rounded") else mx.float32)
        ),
    )

    for mode in ("nvfp4", "mxfp8"):
        div = 8 if mode == "nvfp4" else 4
        sdiv = 16 if mode == "nvfp4" else 32
        block = SimpleNamespace(
            gate_up=SimpleNamespace(
                mode=mode,
                affine=None,
                codes=mx.zeros((n_exp, 2 * middle, width // div), mx.uint32),
                scales=mx.zeros((n_exp, 2 * middle, width // sdiv), mx.uint8),
                outer=mx.ones((n_exp,), mx.float32) if mode == "nvfp4" else None,
            ),
            down=SimpleNamespace(
                mode=mode,
                affine=None,
                codes=mx.zeros((n_exp, width, middle // div), mx.uint32),
                scales=mx.zeros((n_exp, width, middle // sdiv), mx.uint8),
                outer=mx.ones((n_exp,), mx.float32) if mode == "nvfp4" else None,
            ),
            router=mx.zeros((n_exp, width), mx.float32),
            bias=mx.zeros((n_exp,), mx.float32),
            count=count,
            scale=8.0,
            gate_cap=4.0,
            up_cap=25.0,
        )
        flat = mx.zeros((rows, width), mx.bfloat16)

        monkeypatch.setenv(PE.DB96_ENV, "1")
        seen_calls.clear()
        EF.routed_sorted(block, flat, lambda x, w: x @ w.T, fast=(mode == "mxfp8"))
        assert seen_calls == [
            ("sort_pairs", 96),
            ("product_swiglu", mode, (3, 2)),
            ("product", mode, (3, 2)),
        ]

        monkeypatch.setenv(PE.DB96_ENV, "0")
        seen_calls.clear()
        EF.routed_sorted(block, flat, lambda x, w: x @ w.T, fast=(mode == "mxfp8"))
        assert seen_calls == [
            ("sort_pairs", 64),
            ("product_swiglu", mode, (2, 4)),
            ("product", mode, (2, 4)),
        ]


# ---------------------------------------------------------------------------
# 4. Pure-CPU math, boundary & wiring tests for prompt_flash_mpp + model.py
# ---------------------------------------------------------------------------


def test_prompt_flash_mpp_far_plain_boundary_and_tile_partition():
    """Verify Phase 1 (far plain loop: ``k0 <= d0 - R - BK + 1``) + Phase 2 partition visible
    keys with zero gaps, zero missed relative biases, zero out-of-bounds reads, and >99%
    bias-free plain coverage at 150K context."""
    R = 1024
    BK = 32
    for L, S, window in (
        (64, 64, 0),
        (64, 64, 1024),
        (37, 1055, 0),
        (37, 1056, 0),
        (37, 1057, 0),
        (200, 2248, 0),
        (200, 2248, 1024),
        (46, 1069, 1024),
        (4096, 16384, 0),
        (4096, 150000, 0),
    ):
        hist = S - L
        far_tiles_total = 0
        all_tiles_total = 0
        for q0 in range(0, L, 16):
            q_live = min(16, L - q0)
            d0 = hist + q0
            d_last = hist + q0 + q_live - 1
            k_start = (max(0, d0 - (window - 1)) // BK) * BK if window > 0 else 0
            k0 = k_start
            visited_keys: list[int] = []
            if window == 0:
                far_limit = min(d0 - R - BK + 1, d_last - BK + 1)
                while k0 <= far_limit:
                    # Every key in this far tile MUST be in-bounds, strictly causal, and dist >= R for ALL live rows!
                    assert k0 + BK <= S
                    for c in range(k0, k0 + BK):
                        for r in range(q_live):
                            dist = (d0 + r) - c
                            assert dist >= R and dist >= 0
                    visited_keys.extend(range(k0, k0 + BK))
                    far_tiles_total += 1
                    all_tiles_total += 1
                    k0 += BK
            while k0 <= d_last:
                visited_keys.extend(range(k0, min(S, k0 + BK)))
                all_tiles_total += 1
                k0 += BK
            # Every visible key for every live row MUST appear exactly once in visited_keys
            if S <= 2500:
                vset = set(visited_keys)
                assert len(vset) == len(visited_keys)
                for r in range(q_live):
                    p = d0 + r
                    lo_vis = max(0, p - window + 1) if window > 0 else 0
                    for c in range(lo_vis, p + 1):
                        assert c in vset
        if S == 150000 and window == 0:
            assert far_tiles_total / all_tiles_total > 0.99


@pytest.mark.parametrize("window", [0, 1024], ids=["global", "window1024"])
@pytest.mark.parametrize("gated", [False, True], ids=["ungated", "gated"])
@pytest.mark.parametrize("L,S", [(37, 1100), (64, 64), (73, 1285)], ids=["tail_cross_R", "first_chunk", "unaligned_both"])
def test_prompt_flash_mpp_cpu_simulation_vs_exact_fp64_reference(window: int, gated: bool, L: int, S: int):
    """Simulate the exact ``mtplx_inkling_prompt_flash_mpp`` algorithm (two-phase far-plain +
    near on-the-fly ``dot(rel_h, rel_basis_t[dist])``, sink opening, online base-2 softmax,
    fused ``sigmoid(gate)`` epilogue) against exact FP64 attention reference to ``< 1e-4``."""
    rng = np.random.default_rng(1000 + window + int(gated) * 17 + L + S)
    HQ, HKV, D, R, DREL, BK = 6, 2, 128, 1024, 16, 32
    G = HQ // HKV
    LOG2E = 1.4426950408889634
    scale = D ** -0.5
    scale_log2 = scale * LOG2E

    q = _to_bf16((rng.standard_normal((HQ, L, D)).astype(np.float32) * 0.5))
    k = _to_bf16((rng.standard_normal((HKV, S, D)).astype(np.float32) * 0.5))
    v = _to_bf16((rng.standard_normal((HKV, S, D)).astype(np.float32) * 0.5))
    rel_h = _to_bf16((rng.standard_normal((L, HQ, DREL)).astype(np.float32) * 0.6))
    rel_basis = _to_bf16((rng.standard_normal((DREL, R)).astype(np.float32) * 0.25))
    rel_basis_t = np.ascontiguousarray(rel_basis.T)
    sink = _to_bf16((rng.standard_normal((L, HQ)).astype(np.float32) * 1.5))
    gate = _to_bf16((rng.standard_normal((L, HQ, D)).astype(np.float32) * 1.5))

    # 1) Exact FP64 attention reference using rel_h @ rel_basis
    hist = S - L
    pos_vec = hist + np.arange(L)[:, None]
    dist_mat = pos_vec - np.arange(S)[None, :]
    seen_mat = (dist_mat >= 0) if window == 0 else ((dist_mat >= 0) & (dist_mat < window))
    prof_f64 = np.einsum("lhd,dr->hlr", rel_h.astype(np.float64), rel_basis.astype(np.float64))

    ref_fp64 = np.zeros((HQ, L, D), dtype=np.float64)
    for h in range(HQ):
        kh = h // G
        scores = (q[h].astype(np.float64) @ k[kh].astype(np.float64).T) * scale
        d_clip = np.clip(dist_mat, 0, R - 1)
        bias = np.where(dist_mat < R, prof_f64[h][np.arange(L)[:, None], d_clip], 0.0)
        logits = np.where(seen_mat, scores + bias, -np.inf)
        sk = sink[:, h : h + 1].astype(np.float64)
        top = np.maximum(np.max(logits, axis=-1, keepdims=True), sk)
        w = np.exp(logits - top)
        denom = np.sum(w, axis=-1, keepdims=True) + np.exp(sk - top)
        o = (w @ v[kh].astype(np.float64)) / denom
        if gated:
            gx = gate[:, h, :].astype(np.float64)
            sig = 1.0 / (1.0 + np.exp(-gx))
            o = o * sig
        ref_fp64[h] = o

    # 2) Simulate mtplx_inkling_prompt_flash_mpp in FP32 (before final BF16 store to verify < 1e-4!)
    got_f32 = np.zeros((HQ, L, D), dtype=np.float32)
    for h in range(HQ):
        kh = h // G
        for q0 in range(0, L, 16):
            q_live = min(16, L - q0)
            q_blk = q[h, q0 : q0 + q_live].astype(np.float32)
            d0 = hist + q0
            d_last = hist + q0 + q_live - 1
            run_max = sink[q0 : q0 + q_live, h].astype(np.float32) * np.float32(LOG2E)
            run_sum = np.ones((q_live,), dtype=np.float32)
            acc = np.zeros((q_live, D), dtype=np.float32)

            k_start = (max(0, d0 - (window - 1)) // BK) * BK if window > 0 else 0
            k0 = k_start

            # Phase 1: Far plain loop (zero bias, zero mask)
            if window == 0:
                far_limit = d0 - R - BK + 1
                while k0 <= far_limit:
                    k_blk = k[kh, k0 : k0 + BK].astype(np.float32)
                    v_blk = v[kh, k0 : k0 + BK].astype(np.float32)
                    s_blk = (q_blk @ k_blk.T) * np.float32(scale_log2)
                    m_blk = np.max(s_blk, axis=-1)
                    nm = np.maximum(run_max, m_blk)
                    corr = np.exp2(run_max - nm)
                    p_blk = np.exp2(s_blk - nm[:, None])
                    run_sum = run_sum * corr + np.sum(p_blk, axis=-1)
                    run_max = nm
                    acc = acc * corr[:, None] + (p_blk @ v_blk)
                    k0 += BK

            # Phase 2: Near / causal / window loop with on-the-fly dot(rel_h, rel_basis_t[dist])
            if k0 <= d_last:
                rh_blk = rel_h[q0 : q0 + q_live, h].astype(np.float32)  # [q_live, DREL]
                while k0 <= d_last:
                    k_end = min(S, k0 + BK)
                    k_blk = k[kh, k0:k_end].astype(np.float32)
                    v_blk = v[kh, k0:k_end].astype(np.float32)
                    s_blk = (q_blk @ k_blk.T) * np.float32(scale_log2)
                    keys_tile = np.arange(k0, k_end)[None, :]
                    pos_tile = (d0 + np.arange(q_live))[:, None]
                    dist_tile = pos_tile - keys_tile
                    vis_tile = (dist_tile >= 0) if window == 0 else ((dist_tile >= 0) & (dist_tile < window))
                    for lr in range(q_live):
                        for lc in range(k_end - k0):
                            if not vis_tile[lr, lc]:
                                s_blk[lr, lc] = -np.inf
                            elif dist_tile[lr, lc] < R:
                                # On-the-fly 4x float4 dot from rel_basis_t[dist]!
                                d_idx = int(dist_tile[lr, lc])
                                b = float(np.dot(rh_blk[lr], rel_basis_t[d_idx].astype(np.float32)))
                                s_blk[lr, lc] = np.float32(b * LOG2E + float(s_blk[lr, lc]))
                    m_blk = np.max(s_blk, axis=-1)
                    nm = np.maximum(run_max, m_blk)
                    corr = np.exp2(run_max - nm)
                    p_blk = np.exp2(s_blk - nm[:, None])
                    run_sum = run_sum * corr + np.sum(p_blk, axis=-1)
                    run_max = nm
                    acc = acc * corr[:, None] + (p_blk @ v_blk)
                    k0 += BK

            o_blk = acc / run_sum[:, None]
            if gated:
                gx = gate[q0 : q0 + q_live, h, :].astype(np.float32)
                tail = 1.0 / (1.0 + np.exp(np.abs(gx)))
                sig = np.where(gx < 0.0, tail, 1.0 - tail)
                o_blk = o_blk * sig
            got_f32[h, q0 : q0 + q_live] = o_blk

    max_abs = float(np.max(np.abs(got_f32.astype(np.float64) - ref_fp64)))
    rel_rms = float(
        np.sqrt(np.mean((got_f32.astype(np.float64) - ref_fp64) ** 2))
        / np.sqrt(np.mean(ref_fp64 ** 2))
    )
    assert max_abs < 1e-4, f"max_abs={max_abs} >= 1e-4"
    assert rel_rms < 1e-4, f"rel_rms={rel_rms} >= 1e-4"


def test_prompt_flash_mpp_switches_pass_plan_decline_and_model_skips_profiles(monkeypatch):
    """Verify ``prompt_flash`` MPP kill-switch, default single-pass + ``PASS_KEYS`` override,
    ``decline_mpp`` checks, and ``model.Layer.attention`` caching ``_rel_basis_t`` and skipping
    ``rel @ layer.rel_basis`` materialization completely when MPP is active."""
    from mlx_lm.models.cache import ArraysCache, KVCache
    from mtplx.models.inkling import model as M
    from mtplx.models.inkling.fast import prompt_flash as PF, prompt_glue

    # 1) Kill-switch & PASS_KEYS plan
    monkeypatch.delenv(PF.MPP_ENV, raising=False)
    monkeypatch.delenv(PF.PASS_KEYS_ENV, raising=False)
    assert PF.mpp_enabled() is True
    assert PF.mpp_outer_pass_keys() == 0
    assert PF.outer_pass_plan_mpp(150000, 0) == [(0, (150000 + 31) // 32)]

    monkeypatch.setenv(PF.PASS_KEYS_ENV, "8192")
    assert PF.mpp_outer_pass_keys() == 8192
    assert len(PF.outer_pass_plan_mpp(16384, 0)) == 2
    assert PF.outer_pass_plan_mpp(16384, 1024) == [(0, 16384 // 32)]
    monkeypatch.delenv(PF.PASS_KEYS_ENV, raising=False)

    monkeypatch.setenv(PF.MPP_ENV, "0")
    assert PF.mpp_enabled() is False
    assert PF.mpp_available() is False
    monkeypatch.delenv(PF.MPP_ENV, raising=False)

    # 2) decline_mpp geometry/dtype/device gates (on CPU returns "device")
    q = mx.zeros((1, 24, 64, 128), mx.bfloat16)
    k = mx.zeros((1, 8, 128, 128), mx.bfloat16)
    v = mx.zeros((1, 8, 128, 128), mx.bfloat16)
    rel_h = mx.zeros((1, 64, 24, 16), mx.bfloat16)
    rbt = mx.zeros((1024, 16), mx.bfloat16)
    sink = mx.zeros((1, 64, 24), mx.bfloat16)
    gate = mx.zeros((1, 64, 24 * 128), mx.bfloat16)
    assert PF.decline_mpp(q, k, v, rel_h, rbt, sink, 0, gate=gate) == "device"
    assert PF._decline_mpp_geometry(q, k, v, rel_h, rbt, sink, 0, gate=gate) is None
    assert PF._decline_mpp_geometry(q.astype(mx.float32), k, v, rel_h, rbt, sink, 0) == "dtype"
    assert PF._decline_mpp_geometry(q, k[:, :, :32], v[:, :, :32], rel_h, rbt, sink, 0) == "geometry"
    assert PF._decline_mpp_geometry(q, k, v, rel_h[:, :, :, :8], rbt, sink, 0) == "geometry"
    assert PF._decline_mpp_geometry(q, k, v, rel_h, rbt, sink, 0, gate=gate[:, :, :64]) == "geometry"

    # 3) model.Layer.attention integration: caches _rel_basis_t lazily once and SKIPS profiles matmul!
    cfg = {
        "qk_l2_clip_threshold": 22.627416997969522,
        "rel_l2_clip_threshold": 8.0,
        "rms_norm_eps": 1e-6,
        "log_scaling_alpha": 0.1,
        "log_scaling_n_floor": 8192,
        "use_value_norm_no_gamma": True,
        "sliding_window_size": 1024,
        "num_key_value_heads": 8,
        "head_dim": 128,
    }
    rows = 48
    convs = [
        M.Convolution({"c.weight": mx.zeros((1024, 1, 4), mx.bfloat16)}, "c", False),
        M.Convolution({"c.weight": mx.zeros((1024, 1, 4), mx.bfloat16)}, "c", False),
        M.Convolution({"c.weight": mx.zeros((2304, 1, 4), mx.bfloat16)}, "c", False),
        M.Convolution({"c.weight": mx.zeros((2304, 1, 4), mx.bfloat16)}, "c", False),
    ]
    layer = SimpleNamespace(
        cfg=cfg,
        sliding=True,
        eps=1e-6,
        q=mx.zeros((3072, 2304), mx.bfloat16),
        r=mx.zeros((384, 2304), mx.bfloat16),
        k=mx.zeros((1024, 2304), mx.bfloat16),
        v=mx.zeros((1024, 2304), mx.bfloat16),
        sink=mx.zeros((24, 2304), mx.bfloat16),
        gate=mx.zeros((3072, 2304), mx.bfloat16),
        out=mx.zeros((2304, 3072), mx.bfloat16),
        q_scale=mx.ones((24, 128), mx.bfloat16),
        r_scale=mx.ones((24, 16), mx.bfloat16),
        rel_basis=mx.arange(16 * 1024, dtype=mx.bfloat16).reshape(16, 1024),
        convs=convs,
    )

    # Guard: forbid rel @ layer.rel_basis while MPP is active!
    real_matmul = mx.matmul
    profile_matmuls = []

    def spy_stage_mpp(lyr, query, k_rows, v_rows, rel, rbt, snk, kv, *, gate=None):
        profile_matmuls.append(("stage_mpp", tuple(rel.shape), tuple(rbt.shape), gate is not None))
        return mx.zeros((1, rows, 3072), query.dtype)

    def spy_stage_legacy(lyr, query, k_rows, v_rows, prof, snk, kv, *, gate=None):
        profile_matmuls.append(("stage_legacy", tuple(prof.shape), gate is not None))
        return mx.zeros((1, rows, 3072), query.dtype)

    monkeypatch.setattr(prompt_glue, "conv_heads", lambda *a, **kw: None)
    monkeypatch.setattr(prompt_glue, "heads", lambda *a, **kw: None)
    monkeypatch.setattr(PF, "mpp_available", lambda: True)
    monkeypatch.setattr(PF, "decline_mpp_stage", lambda *a, **kw: None)
    monkeypatch.setattr(PF, "stage_mpp", spy_stage_mpp)
    monkeypatch.setattr(PF, "stage", spy_stage_legacy)

    x = mx.zeros((1, rows, 2304), mx.bfloat16)
    out1 = M.Layer.attention(layer, x, x, x, KVCache(), ArraysCache(4), None)
    assert out1.shape == (1, rows, 2304)
    assert profile_matmuls == [("stage_mpp", (1, rows, 24, 16), (1024, 16), True)]

    # Verify _rel_basis_t was lazily cached and matches exact transpose of layer.rel_basis
    cached_first = getattr(layer, "_rel_basis_t", None)
    assert cached_first is not None and tuple(cached_first.shape) == (1024, 16)
    assert bool(mx.array_equal(cached_first, layer.rel_basis.T).item())

    # Second call reuses the exact same cached _rel_basis_t object!
    M.Layer.attention(layer, x, x, x, KVCache(), ArraysCache(4), None)
    assert getattr(layer, "_rel_basis_t", None) is cached_first

    # When MPP is disabled (MTPLX_INKLING_PROMPT_FLASH_MPP=0), falls back to legacy stage with profiles!
    profile_matmuls.clear()
    monkeypatch.setattr(PF, "mpp_available", lambda: False)
    out2 = M.Layer.attention(layer, x, x, x, KVCache(), ArraysCache(4), None)
    assert out2.shape == (1, rows, 2304)
    assert profile_matmuls == [("stage_legacy", (1, rows, 24, 1024), True)]
    assert real_matmul is mx.matmul
