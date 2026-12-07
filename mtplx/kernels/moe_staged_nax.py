# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room Apple Silicon hybrid staged NAX MoE verify kernels (Class C, M = 2..16).

Eliminates redundant inline Walsh-Hadamard rotations, per-row weight re-dequant,
and ``_CHUNK = 4`` expert-weight re-reads across speculative verify widths
``M = 2..16``:

1. ``fwht32_prerotate_rows``: zero-barrier, zero-threadgroup-memory block-32
   orthonormal Sylvester Walsh-Hadamard pre-rotation (``H_32 D_s / sqrt(32)``)
   run once per MoE layer.
2. ``moe_staged_nax_gate_up_glu``: fused ``gate + up + SwiGLU`` over CSR
   ``ExpertGroups`` (one tile per unique expert across all ``cnt in 1..M``),
   supporting ``lut4_lm`` (``4b/g32``), ``affine`` (``4b/g32|64``), and
   ``affine`` (``8b/g32|64``), emitting contiguous CSR-ordered ``[P, inter]``
   with optional inline ``out_h32`` rotation straight into ``down_proj``.
   - ``cnt <= column_max_rows`` (default ``2``): 1x-dequant SIMD column-dot
     with 64-byte cache-line coalesced streaming ``uint4`` loads (4 lanes/col).
   - ``cnt > column_max_rows``: double-buffered per-simdgroup staged
     ``half`` (or native ``bfloat`` for BF16 ``8b`` affine) Metal 4 NAX
     ``matmul2d(R, 32, 32)`` (``R = 8`` for ``cnt <= 8``, ``R = 16`` for
     ``9 <= cnt <= 16``) with register weight prefetch.
3. ``moe_staged_nax_down``: contiguous-read CSR down projection supporting
   ``lut4_lm`` (``4b/g32``), ``affine`` (``4b/g32|64``), and ``affine``
   (``8b/g32|64``, native ``bfloat`` staging for BF16 and ``half`` for FP16),
   including inline per-row-per-group ``g64`` symmetric INT8
   activation quantization (``int8_t x int8_t -> int32_t`` NAX
   ``matmul2d(R, 32, 64)`` with exact ``sum_x * fma(128.0f, sw, bw)``
   zero-point compensation). Supports both ``grouped_buf`` (``[M, K, H]``) and
   weighted ``atomic`` (``[M, H]``) accumulation.

All kernels keep ``threads <= 128`` (well under Apple7's 704-thread ceiling),
threadgroup memory strictly ``<= 18 KiB`` (enforced by Metal ``static_assert``),
zero C++ lambdas, zero dummy non-device pointers, zero-copy ``[:1]`` one-expert
view compatibility (64-bit expert offsets without axis-0 clamping), and clean
portable compilation under both ``-std=metal3.1`` and ``-std=metal4.0``.
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import moe_persistent_m27 as _m27

EXACTNESS_CLASS = "C"

ENV_MOE_STAGED_NAX = "MTPLX_MOE_STAGED_NAX"

MIN_ROWS = 2
DEFAULT_MIN_ROWS = 4
MAX_ROWS = 16
MIN_TOP_K = 1
MAX_TOP_K = 16
MAX_PAIRS = 256

MAX_TG_BYTES = 18 * 1024  # 18,432 B hard occupancy ceiling
MAX_M1_THREADS = 704
FWHT_THREADS = 128
MOE_THREADS = 64  # 2 simdgroups x 32 lanes = 64 output cols/TG
MOE_BN = 64
MOE_SG_N = 32

SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)
SUPPORTED_OUT_DTYPES = (mx.bfloat16, mx.float16, mx.float32)
SUPPORTED_SCORE_DTYPES = (mx.float32, mx.bfloat16, mx.float16)
SUPPORTED_MODES = ("lut4_lm", "affine")
SUPPORTED_ACCUMULATE = ("grouped_buf", "atomic")

#: Exact symmetric unit-Gaussian 4-bit Lloyd-Max magnitudes (bit-identical to
#: ``moe_grouped_verify.LM4_MAG_EXACT``).
LM4_MAG_EXACT: tuple[float, ...] = (
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)
LM4_LUT16_EXACT: tuple[float, ...] = LM4_MAG_EXACT + tuple(-v for v in LM4_MAG_EXACT)

INV_SQRT32_F32 = 0.17677669529663687

_FALSY = frozenset({"0", "off", "false", "no", "disabled"})


def _env_enabled(name: str, *, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in _FALSY


def _metal_type(dtype: Any) -> str:
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float16:
        return "half"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"moe_staged_nax: unsupported dtype {dtype!r}")


def _dtype_tag(dtype: Any) -> str:
    if dtype == mx.bfloat16:
        return "bf16"
    if dtype == mx.float16:
        return "fp16"
    if dtype == mx.float32:
        return "fp32"
    raise ValueError(f"moe_staged_nax: unsupported dtype {dtype!r}")


def _require_gpu(op_name: str) -> None:
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(
            f"moe_staged_nax.{op_name} requires the Metal GPU device "
            f"(default_device={mx.default_device()!r}, metal_available={mx.metal.is_available()})"
        )


def available() -> bool:
    """True when Metal GPU + Apple10/M5+ NAX are active and fallback is not forced."""

    if nax_detect.gpu_family_fallback_forced():
        return False
    return (
        mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and nax_detect.nax_available()
    )


def _smode_active() -> bool:
    try:
        from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

        if smode_nax_verify_active():
            return True
    except Exception:
        pass
    return False


def enabled(*, smode: bool = False) -> bool:
    """True when Class C staged NAX MoE kernels may run (active S-Mode only)."""

    if not available():
        return False
    raw = os.environ.get(ENV_MOE_STAGED_NAX, "").strip().lower()
    if raw in _FALSY:
        return False
    return bool(smode or _smode_active())


def _valid_gate_up_packing(mode: str, bits: int, group_size: int) -> bool:
    m = str(mode)
    b = int(bits)
    g = int(group_size)
    if m == "lut4_lm":
        return b == 4 and g == 32
    if m == "affine":
        return b in (4, 8) and g in (32, 64)
    return False


def _valid_down_packing(mode: str, bits: int, group_size: int) -> bool:
    m = str(mode)
    b = int(bits)
    g = int(group_size)
    if m == "lut4_lm":
        return b == 4 and g == 32
    if m == "affine":
        return b in (4, 8) and g in (32, 64)
    return False


def _valid_shared_packing(bits: int, group_size: int) -> bool:
    return int(bits) in (4, 8) and int(group_size) in (32, 64)


def serves_shared(
    shared_inter: int,
    *,
    shared_bits: int,
    shared_group: int,
) -> bool:
    """Return True iff fused shared-expert gate+up+SwiGLU serves this geometry and packing."""

    si = int(shared_inter)
    return si > 0 and (si % MOE_BN) == 0 and _valid_shared_packing(shared_bits, shared_group)


def serves(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    *,
    routed_mode: str,
    routed_bits: int,
    routed_group: int,
    down_mode: str,
    down_bits: int,
    down_group: int,
    dtype: Any,
) -> bool:
    """Return True iff staged NAX MoE kernels serve this exact geometry and packing."""

    if nax_detect.gpu_family_fallback_forced():
        return False
    m = int(rows)
    h = int(hidden)
    ni = int(inter)
    tk = int(top_k)
    if not (MIN_ROWS <= m <= MAX_ROWS):
        return False
    if not (MIN_TOP_K <= tk <= MAX_TOP_K):
        return False
    if m * tk > MAX_PAIRS:
        return False
    if h <= 0 or (h % MOE_BN) != 0:
        return False
    if ni <= 0 or (ni % MOE_BN) != 0:
        return False
    if dtype not in SUPPORTED_DTYPES:
        return False
    if not _valid_gate_up_packing(routed_mode, routed_bits, routed_group):
        return False
    if not _valid_down_packing(down_mode, down_bits, down_group):
        return False
    # 4-bit down stages BF16 activations in FP16; 8-bit BF16 gate_up SwiGLU outputs
    # can exceed half max (e.g. SiLU(256) * 256 = 65536 -> inf).
    if dtype == mx.bfloat16 and int(routed_bits) == 8 and int(down_bits) == 4:
        return False
    return True


def tg_memory_bytes(
    kernel: str,
    *,
    metal4: bool = True,
    out_h32: bool = False,
    accumulate: str = "grouped_buf",
    use_int8_nax: bool = False,
) -> int:
    """Return exact static threadgroup SRAM footprint in bytes for a kernel variant."""

    if kernel == "fwht32_prerotate":
        return 0
    if kernel in ("gate_up_glu", "gate_up_glu_shared"):
        if metal4:
            # half x[2][16*32] (2048) + TgGateUpSgScratch u[2] (2 * 4096 = 8192)
            # + uint32_t rows[16] (64)
            return 2048 + 8192 + 64
        return (2 * 2 * 32 * 4) if out_h32 else 0
    if kernel == "down":
        if not metal4:
            return 0
        scores_bytes = 64 if accumulate == "atomic" else 0
        if use_int8_nax:
            # int8_t xq[2][16*64] (2048) + int8_t wq[2][32*64] (4096)
            # + float sw[2][32] (256) + float off[2][32] (256)
            # + float sa[2][16] (128) + float sum_x[2][16] (128)
            # + uint32_t pair_idx[16] (64) + optional float scores[16] (64)
            return 2048 + 4096 + 256 + 256 + 128 + 128 + 64 + scores_bytes
        # half x[2][16*32] (2048) + half w[2][2][32*32] (8192)
        # + uint32_t pair_idx[16] (64) + optional float scores[16] (64)
        return 2048 + 8192 + 64 + scores_bytes
    raise ValueError(f"moe_staged_nax: unknown kernel name {kernel!r}")


# ---------------------------------------------------------------------------
# Pure-MLX CPU/GPU reference helper for FWHT-32
# ---------------------------------------------------------------------------


def fwht32_prerotate_rows_ref(
    x: mx.array,
    signs: Optional[mx.array] = None,
    *,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Exact pure-MLX float32 reference for ``fwht32_prerotate_rows`` (safe on CPU)."""

    if x.ndim != 2:
        raise ValueError(f"fwht32_prerotate_rows: expected 2D [M, K] input, got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"fwht32_prerotate_rows: K must be a positive multiple of 32, got {k}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported x.dtype {x.dtype!r}")
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if target_dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported out_dtype {target_dtype!r}")
    if signs is not None:
        if signs.ndim != 1 or int(signs.shape[0]) != k or signs.dtype != mx.int8:
            raise ValueError(
                f"fwht32_prerotate_rows: signs must be ({k},) int8, got {tuple(signs.shape)} {signs.dtype}"
            )
    if m == 0:
        return mx.zeros((0, k), dtype=target_dtype)
    y = x.astype(mx.float32)
    if signs is not None:
        y = y * signs.astype(mx.float32)
    nb = k // 32
    y = y.reshape(m, nb, 32)
    stride = 1
    while stride < 32:
        y = y.reshape(m, nb, 32 // (2 * stride), 2, stride)
        left = y[..., 0, :]
        right = y[..., 1, :]
        y = mx.stack([left + right, left - right], axis=-2).reshape(m, nb, 32)
        stride *= 2
    y = y.reshape(m, k) * (1.0 / math.sqrt(32.0))
    return y.astype(target_dtype)


# ---------------------------------------------------------------------------
# Shared Metal header primitives (zero lambdas, Metal 3.1 & Metal 4.0 clean)
# ---------------------------------------------------------------------------

_METAL_MPP_GUARD = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_HAS_METAL4_MPP 0
#endif

using namespace metal;
"""

_LM4_LUT_HDR = """
#ifndef MTPLX_LM4_LUT16_DEFINED
#define MTPLX_LM4_LUT16_DEFINED
constant half kLm4Lut16[16] = {
    0.12841796875h,  0.387939453125h,  0.65673828125h,  0.9423828125h,
    1.255859375h,    1.6181640625h,    2.068359375h,    2.732421875h,
   -0.12841796875h, -0.387939453125h, -0.65673828125h, -0.9423828125h,
   -1.255859375h,   -1.6181640625h,   -2.068359375h,   -2.732421875h
};
#endif
"""

_FWHT_HDR = """
#ifndef MTPLX_FWHT32_DEFINED
#define MTPLX_FWHT32_DEFINED
constant constexpr float kInvSqrt32 = 0.17677669529663687f;

inline float mtplx_fwht32_lane(float v, uint lane) {
  #pragma clang loop unroll(full)
  for (uint step = 0u; step < 5u; ++step) {
    const uint mask = 1u << step;
    const float peer = simd_shuffle_xor(v, ushort(mask));
    v = ((lane & mask) != 0u) ? (peer - v) : (v + peer);
  }
  return v * kInvSqrt32;
}
#endif
"""

_COMMON_MATH_HDR = """
inline bool mtplx_is_nan_f32(float x) {
  return (as_type<uint32_t>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool mtplx_is_finite_f32(float x) {
  return (as_type<uint32_t>(x) & 0x7F800000u) < 0x7F800000u;
}

inline float mtplx_quiet_nan_f32() {
  return as_type<float>(0x7FC00000u);
}

inline float mtplx_silu_f32(float g) {
  if (g < -88.0f) {
    return 0.0f;
  }
  return g / (1.0f + metal::precise::exp(-g));
}

inline float mtplx_reduce4_xor(float v) {
  v += simd_shuffle_xor(v, ushort(1u));
  v += simd_shuffle_xor(v, ushort(2u));
  return v;
}

inline half4 mtplx_load_half4(const device half* ptr) {
  return *reinterpret_cast<const device half4*>(ptr);
}

inline half4 mtplx_load_half4(const device bfloat* ptr) {
  const uint2 raw = *reinterpret_cast<const device uint2*>(ptr);
  return half4(float4(as_type<vec<bfloat, 4>>(raw)));
}

inline float2 mtplx_load_float2(const device half* ptr) {
  return float2(*reinterpret_cast<const device half2*>(ptr));
}

inline float2 mtplx_load_float2(const device bfloat* ptr) {
  const uint32_t raw = *reinterpret_cast<const device uint32_t*>(ptr);
  return float2(as_type<vec<bfloat, 2>>(raw));
}
"""

_LM4_UNPACK_AND_DOT_HDR = _LM4_LUT_HDR + """
inline void mtplx_unpack_lm4_32_half(uint4 p, half sc, threadgroup half* dst) {
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    d4[wi * 2u + 0u] = sc4 * half4(
        kLm4Lut16[(w >> 0u) & 15u],
        kLm4Lut16[(w >> 4u) & 15u],
        kLm4Lut16[(w >> 8u) & 15u],
        kLm4Lut16[(w >> 12u) & 15u]);
    d4[wi * 2u + 1u] = sc4 * half4(
        kLm4Lut16[(w >> 16u) & 15u],
        kLm4Lut16[(w >> 20u) & 15u],
        kLm4Lut16[(w >> 24u) & 15u],
        kLm4Lut16[(w >> 28u) & 15u]);
  }
}

template <typename XT>
inline float mtplx_dot_lm4_32_1r(uint4 p, const thread vec<XT, 4>* x0) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float d0 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 a0 = float4(x0[wi * 2u + 0u]);
    const float4 w0 = float4(
        float(kLm4Lut16[(w >> 0u) & 15u]),
        float(kLm4Lut16[(w >> 4u) & 15u]),
        float(kLm4Lut16[(w >> 8u) & 15u]),
        float(kLm4Lut16[(w >> 12u) & 15u]));
    d0 = fma(w0.x, a0.x, fma(w0.y, a0.y, fma(w0.z, a0.z, fma(w0.w, a0.w, d0))));
    const float4 a1 = float4(x0[wi * 2u + 1u]);
    const float4 w1 = float4(
        float(kLm4Lut16[(w >> 16u) & 15u]),
        float(kLm4Lut16[(w >> 20u) & 15u]),
        float(kLm4Lut16[(w >> 24u) & 15u]),
        float(kLm4Lut16[(w >> 28u) & 15u]));
    d0 = fma(w1.x, a1.x, fma(w1.y, a1.y, fma(w1.z, a1.z, fma(w1.w, a1.w, d0))));
  }
  return d0;
}

template <typename XT>
inline float2 mtplx_dot_lm4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float d0 = 0.0f;
  float d1 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 w0 = float4(
        float(kLm4Lut16[(w >> 0u) & 15u]),
        float(kLm4Lut16[(w >> 4u) & 15u]),
        float(kLm4Lut16[(w >> 8u) & 15u]),
        float(kLm4Lut16[(w >> 12u) & 15u]));
    const float4 a0 = float4(x0[wi * 2u + 0u]);
    const float4 b0 = float4(x1[wi * 2u + 0u]);
    d0 = fma(w0.x, a0.x, fma(w0.y, a0.y, fma(w0.z, a0.z, fma(w0.w, a0.w, d0))));
    d1 = fma(w0.x, b0.x, fma(w0.y, b0.y, fma(w0.z, b0.z, fma(w0.w, b0.w, d1))));
    const float4 w1 = float4(
        float(kLm4Lut16[(w >> 16u) & 15u]),
        float(kLm4Lut16[(w >> 20u) & 15u]),
        float(kLm4Lut16[(w >> 24u) & 15u]),
        float(kLm4Lut16[(w >> 28u) & 15u]));
    const float4 a1 = float4(x0[wi * 2u + 1u]);
    const float4 b1 = float4(x1[wi * 2u + 1u]);
    d0 = fma(w1.x, a1.x, fma(w1.y, a1.y, fma(w1.z, a1.z, fma(w1.w, a1.w, d0))));
    d1 = fma(w1.x, b1.x, fma(w1.y, b1.y, fma(w1.z, b1.z, fma(w1.w, b1.w, d1))));
  }
  return float2(d0, d1);
}
"""

_AFFINE_UNPACK_AND_DOT_HDR = """
inline void mtplx_unpack_aff4_32_half(uint4 p, half sc, half bi, threadgroup half* dst) {
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    d4[wi * 2u + 0u] = fma(half4(
        half((w >> 0u) & 15u),
        half((w >> 4u) & 15u),
        half((w >> 8u) & 15u),
        half((w >> 12u) & 15u)), sc4, bi4);
    d4[wi * 2u + 1u] = fma(half4(
        half((w >> 16u) & 15u),
        half((w >> 20u) & 15u),
        half((w >> 24u) & 15u),
        half((w >> 28u) & 15u)), sc4, bi4);
  }
}

inline void mtplx_unpack_aff8_32_half(uint4 p0, uint4 p1, half sc, half bi, threadgroup half* dst) {
  threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    const uint32_t w = ws[wi];
    d4[wi] = fma(half4(
        half((w >> 0u) & 255u),
        half((w >> 8u) & 255u),
        half((w >> 16u) & 255u),
        half((w >> 24u) & 255u)), sc4, bi4);
  }
}

// Single-round FP32 FMA -> bfloat4: avoids half 65504 overflow, subnormal scale
// underflow, and intermediate bfloat cancellation near zero.
inline void mtplx_unpack_aff8_32_bfloat(
    uint4 p0,
    uint4 p1,
    float sc,
    float bi,
    threadgroup bfloat* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const float4 sc4 = float4(sc);
  const float4 bi4 = float4(bi);
  const vec<bfloat, 4> v0 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.x)), sc4, bi4));
  const vec<bfloat, 4> v1 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.y)), sc4, bi4));
  const vec<bfloat, 4> v2 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.z)), sc4, bi4));
  const vec<bfloat, 4> v3 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.w)), sc4, bi4));
  const vec<bfloat, 4> v4 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.x)), sc4, bi4));
  const vec<bfloat, 4> v5 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.y)), sc4, bi4));
  const vec<bfloat, 4> v6 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.z)), sc4, bi4));
  const vec<bfloat, 4> v7 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.w)), sc4, bi4));
  d8[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  d8[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
  d8[2] = uint4(as_type<uint2>(v4), as_type<uint2>(v5));
  d8[3] = uint4(as_type<uint2>(v6), as_type<uint2>(v7));
}

template <typename XT>
inline float mtplx_dot_aff4_32_1r(uint4 p, const thread vec<XT, 4>* x0) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float d0 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 a0 = float4(x0[wi * 2u + 0u]);
    const float4 w0 = float4(
        float((w >> 0u) & 15u),
        float((w >> 4u) & 15u),
        float((w >> 8u) & 15u),
        float((w >> 12u) & 15u));
    d0 = fma(w0.x, a0.x, fma(w0.y, a0.y, fma(w0.z, a0.z, fma(w0.w, a0.w, d0))));
    const float4 a1 = float4(x0[wi * 2u + 1u]);
    const float4 w1 = float4(
        float((w >> 16u) & 15u),
        float((w >> 20u) & 15u),
        float((w >> 24u) & 15u),
        float((w >> 28u) & 15u));
    d0 = fma(w1.x, a1.x, fma(w1.y, a1.y, fma(w1.z, a1.z, fma(w1.w, a1.w, d0))));
  }
  return d0;
}

template <typename XT>
inline float2 mtplx_dot_aff4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float d0 = 0.0f;
  float d1 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 w0 = float4(
        float((w >> 0u) & 15u),
        float((w >> 4u) & 15u),
        float((w >> 8u) & 15u),
        float((w >> 12u) & 15u));
    const float4 a0 = float4(x0[wi * 2u + 0u]);
    const float4 b0 = float4(x1[wi * 2u + 0u]);
    d0 = fma(w0.x, a0.x, fma(w0.y, a0.y, fma(w0.z, a0.z, fma(w0.w, a0.w, d0))));
    d1 = fma(w0.x, b0.x, fma(w0.y, b0.y, fma(w0.z, b0.z, fma(w0.w, b0.w, d1))));
    const float4 w1 = float4(
        float((w >> 16u) & 15u),
        float((w >> 20u) & 15u),
        float((w >> 24u) & 15u),
        float((w >> 28u) & 15u));
    const float4 a1 = float4(x0[wi * 2u + 1u]);
    const float4 b1 = float4(x1[wi * 2u + 1u]);
    d0 = fma(w1.x, a1.x, fma(w1.y, a1.y, fma(w1.z, a1.z, fma(w1.w, a1.w, d0))));
    d1 = fma(w1.x, b1.x, fma(w1.y, b1.y, fma(w1.z, b1.z, fma(w1.w, b1.w, d1))));
  }
  return float2(d0, d1);
}

template <typename XT>
inline float mtplx_dot_aff8_32_1r(uint4 p0, uint4 p1, const thread vec<XT, 4>* x0) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float d0 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 a = float4(x0[wi]);
    const float4 q = float4(
        float((w >> 0u) & 255u),
        float((w >> 8u) & 255u),
        float((w >> 16u) & 255u),
        float((w >> 24u) & 255u));
    d0 = fma(q.x, a.x, fma(q.y, a.y, fma(q.z, a.z, fma(q.w, a.w, d0))));
  }
  return d0;
}

template <typename XT>
inline float2 mtplx_dot_aff8_32_2r(
    uint4 p0,
    uint4 p1,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float d0 = 0.0f;
  float d1 = 0.0f;
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    const uint32_t w = ws[wi];
    const float4 q = float4(
        float((w >> 0u) & 255u),
        float((w >> 8u) & 255u),
        float((w >> 16u) & 255u),
        float((w >> 24u) & 255u));
    const float4 a = float4(x0[wi]);
    const float4 b = float4(x1[wi]);
    d0 = fma(q.x, a.x, fma(q.y, a.y, fma(q.z, a.z, fma(q.w, a.w, d0))));
    d1 = fma(q.x, b.x, fma(q.y, b.y, fma(q.z, b.z, fma(q.w, b.w, d1))));
  }
  return float2(d0, d1);
}
"""

_X32_VEC_HDR = """
inline void mtplx_load_x32_vec4(const device half* ptr, thread half4* dst) {
  const device half4* p4 = reinterpret_cast<const device half4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 8u; ++i) {
    dst[i] = p4[i];
  }
}

inline void mtplx_load_x32_vec4(const device bfloat* ptr, thread vec<bfloat, 4>* dst) {
  const device uint2* p2 = reinterpret_cast<const device uint2*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 8u; ++i) {
    dst[i] = as_type<vec<bfloat, 4>>(p2[i]);
  }
}

template <typename XT>
inline float mtplx_sum_x32_vec4(const thread vec<XT, 4>* xv) {
  float s = 0.0f;
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 8u; ++i) {
    const float4 f = float4(xv[i]);
    s += (f.x + f.y) + (f.z + f.w);
  }
  return s;
}
"""


# ---------------------------------------------------------------------------
# 1. FWHT-32 Pre-Rotation Kernel (zero TG memory, zero barriers)
# ---------------------------------------------------------------------------


def _fwht32_sources(
    rows: int,
    k_dim: int,
    in_dtype: Any,
    out_dtype: Any,
    *,
    has_signs: bool,
) -> tuple[str, str]:
    _ = _metal_type(in_dtype)
    out_t = _metal_type(out_dtype)
    num_blocks = k_dim // 32
    sign_mul = "v *= float(signs[col]);" if has_signs else ""
    header = (
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup>\n"
        "using namespace metal;\n"
        + _FWHT_HDR
    )
    source = f"""
  const uint32_t blk = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint32_t row = threadgroup_position_in_grid.y;
  if (row >= {rows}u || blk >= {num_blocks}u) {{
    return;
  }}
  const uint lane = thread_index_in_simdgroup;
  const uint32_t col = blk * 32u + lane;
  const uint64_t off = uint64_t(row) * uint64_t({k_dim}u) + uint64_t(col);
  float v = float(x[off]);
  {sign_mul}
  v = mtplx_fwht32_lane(v, lane);
  out[off] = {out_t}(v);
"""
    return header, source


def standalone_fwht32_metal(
    rows: int,
    k_dim: int,
    in_dtype: Any = mx.bfloat16,
    out_dtype: Any = mx.bfloat16,
    *,
    has_signs: bool = True,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``fwht32_prerotate_rows``."""

    in_t = _metal_type(in_dtype)
    out_t = _metal_type(out_dtype)
    hdr, body = _fwht32_sources(int(rows), int(k_dim), in_dtype, out_dtype, has_signs=bool(has_signs))
    params = [f"    const device {in_t}* x [[buffer(0)]]"]
    slot = 1
    if has_signs:
        params.append(f"    const device int8_t* signs [[buffer({slot})]]")
        slot += 1
    params.append(f"    device {out_t}* out [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({FWHT_THREADS})]]\n"
        "void mtplx_fwht32_prerotate_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=64)
def _fwht32_kernel(
    rows: int,
    k_dim: int,
    in_dtype: Any,
    out_dtype: Any,
    has_signs: bool,
):
    header, source = _fwht32_sources(rows, k_dim, in_dtype, out_dtype, has_signs=has_signs)
    input_names = ["x", "signs"] if has_signs else ["x"]
    sg_tag = "_sg" if has_signs else ""
    name = (
        f"mtplx_fwht32_prerotate_m{rows}_k{k_dim}"
        f"_{_dtype_tag(in_dtype)}_{_dtype_tag(out_dtype)}{sg_tag}"
    )
    kern = mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )
    num_blocks = k_dim // 32
    gx_tgs = (num_blocks + 3) // 4
    return kern, (gx_tgs * FWHT_THREADS, rows, 1)


def fwht32_prerotate_rows(
    x: mx.array,
    signs: Optional[mx.array] = None,
    *,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Apply block-32 orthonormal Sylvester WHT ``H_32 D_s / sqrt(32)`` to ``[M, K]``.

    Runs as one zero-barrier, zero-TG-memory ``simd_shuffle_xor`` Metal kernel
    so ``gate_up`` consumes pre-rotated activations without redundant inline
    butterflies.
    """

    if x.ndim != 2:
        raise ValueError(f"fwht32_prerotate_rows: expected 2D [M, K] input, got {tuple(x.shape)}")
    m, k = int(x.shape[0]), int(x.shape[1])
    if k <= 0 or (k % 32) != 0:
        raise ValueError(f"fwht32_prerotate_rows: K must be a positive multiple of 32, got {k}")
    if x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported x.dtype {x.dtype!r}")
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if target_dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"fwht32_prerotate_rows: unsupported out_dtype {target_dtype!r}")
    has_signs = signs is not None
    if signs is not None:
        if signs.ndim != 1 or int(signs.shape[0]) != k or signs.dtype != mx.int8:
            raise ValueError(
                f"fwht32_prerotate_rows: signs must be ({k},) int8, got {tuple(signs.shape)} {signs.dtype}"
            )
    if m == 0:
        return mx.zeros((0, k), dtype=target_dtype)
    _require_gpu("fwht32_prerotate_rows")
    kern, grid = _fwht32_kernel(m, k, x.dtype, target_dtype, has_signs)
    inputs = [x, signs] if signs is not None else [x]
    (out,) = kern(
        inputs=inputs,
        grid=grid,
        threadgroup=(FWHT_THREADS, 1, 1),
        output_shapes=[(m, k)],
        output_dtypes=[target_dtype],
    )
    return out


# ---------------------------------------------------------------------------
# 2. Hybrid Staged NAX Gate + Up + SwiGLU Kernel
# ---------------------------------------------------------------------------


def _gate_up_glu_sources(
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    x_dtype: Any,
    scale_dtype: Any,
    out_dtype: Any,
    *,
    out_h32: bool,
    has_out_h32_signs: bool,
    column_max_rows: int,
    stream_hint: bool,
    shared_rows: Optional[int] = None,
    shared_inter: Optional[int] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_x_dtype: Optional[Any] = None,
    shared_scale_dtype: Optional[Any] = None,
) -> tuple[str, str]:
    is_lut4 = mode == "lut4_lm"
    routed_stage_bf16 = (not is_lut4) and bits == 8 and x_dtype == mx.bfloat16
    r_stage_t = "bfloat" if routed_stage_bf16 else "half"
    r_x_mem = "bf" if routed_stage_bf16 else "h"
    r_w_mem = "w_bf" if routed_stage_bf16 else "w"
    has_shared = shared_rows is not None
    x_t = _metal_type(x_dtype)
    sc_t = _metal_type(scale_dtype)
    out_t = _metal_type(out_dtype)
    packed_k = (hidden * bits) // 32
    num_groups = hidden // group_size
    k_mult_128 = (hidden % 128) == 0
    g_shift = 5 if group_size == 32 else 6
    use_h32 = bool(out_h32)
    use_signs = bool(use_h32 and has_out_h32_signs)

    bias_param_decl = "" if is_lut4 else f", const device {sc_t}* gu_biases"
    bias_param_call = "" if is_lut4 else ", gu_biases"
    sign_param_decl = ", const device int8_t* out_h32_signs" if use_signs else ""
    sign_param_call = ", out_h32_signs" if use_signs else ""

    if is_lut4:
        col_xsum_1r = ""
        col_xsum_2r = ""
        col_dot_1r = """
      const float sc_g = float(gu_scales[exp_s_off + col_g * uint64_t(NUM_GROUPS) + uint64_t(grp)]);
      const float sc_u = float(gu_scales[exp_s_off + col_u * uint64_t(NUM_GROUPS) + uint64_t(grp)]);
      ag[p] = fma(sc_g, mtplx_dot_lm4_32_1r(wg, x0), ag[p]);
      au[p] = fma(sc_u, mtplx_dot_lm4_32_1r(wu, x0), au[p]);"""
        col_dot_2r = """
      const float sc_g = float(gu_scales[exp_s_off + col_g * uint64_t(NUM_GROUPS) + uint64_t(grp)]);
      const float sc_u = float(gu_scales[exp_s_off + col_u * uint64_t(NUM_GROUPS) + uint64_t(grp)]);
      const float2 dg = mtplx_dot_lm4_32_2r(wg, x0, x1);
      const float2 du = mtplx_dot_lm4_32_2r(wu, x0, x1);
      ag0[p] = fma(sc_g, dg.x, ag0[p]);
      ag1[p] = fma(sc_g, dg.y, ag1[p]);
      au0[p] = fma(sc_u, du.x, au0[p]);
      au1[p] = fma(sc_u, du.y, au1[p]);"""
        nax_g_decl = "uint4 wg_cur; half sc_g_cur;"
        nax_u_decl = "uint4 wu_cur; half sc_u_cur;"
        nax_g_fetch = """
      const uint32_t grp_f = {kexpr} >> {g_shift}u;
      wg_cur = *reinterpret_cast<const device uint4*>(gw_row + ({kexpr} >> 3u));
      sc_g_cur = half(float(gs_row[grp_f]));"""
        nax_u_fetch = """
      const uint32_t grp_u = {kexpr} >> {g_shift}u;
      wu_cur = *reinterpret_cast<const device uint4*>(uw_row + ({kexpr} >> 3u));
      sc_u_cur = half(float(us_row[grp_u]));"""
        nax_g_unpack = "mtplx_unpack_lm4_32_half(wg_cur, sc_g_cur, &tg.u[sg].w[0][lane * 32u]);"
        nax_u_unpack = "mtplx_unpack_lm4_32_half(wu_cur, sc_u_cur, &tg.u[sg].w[1][lane * 32u]);"
        nax_b_ptrs = ""
    elif bits == 4:
        col_xsum_1r = "const float xs0 = mtplx_sum_x32_vec4(x0);"
        col_xsum_2r = (
            "const float xs0 = mtplx_sum_x32_vec4(x0);\n"
            "    const float xs1 = mtplx_sum_x32_vec4(x1);"
        )
        col_dot_1r = """
      const uint64_t sg_off = exp_s_off + col_g * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const uint64_t su_off = exp_s_off + col_u * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const float sc_g = float(gu_scales[sg_off]);
      const float bi_g = float(gu_biases[sg_off]);
      const float sc_u = float(gu_scales[su_off]);
      const float bi_u = float(gu_biases[su_off]);
      ag[p] = fma(sc_g, mtplx_dot_aff4_32_1r(wg, x0), fma(bi_g, xs0, ag[p]));
      au[p] = fma(sc_u, mtplx_dot_aff4_32_1r(wu, x0), fma(bi_u, xs0, au[p]));"""
        col_dot_2r = """
      const uint64_t sg_off = exp_s_off + col_g * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const uint64_t su_off = exp_s_off + col_u * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const float sc_g = float(gu_scales[sg_off]);
      const float bi_g = float(gu_biases[sg_off]);
      const float sc_u = float(gu_scales[su_off]);
      const float bi_u = float(gu_biases[su_off]);
      const float2 dg = mtplx_dot_aff4_32_2r(wg, x0, x1);
      const float2 du = mtplx_dot_aff4_32_2r(wu, x0, x1);
      ag0[p] = fma(sc_g, dg.x, fma(bi_g, xs0, ag0[p]));
      ag1[p] = fma(sc_g, dg.y, fma(bi_g, xs1, ag1[p]));
      au0[p] = fma(sc_u, du.x, fma(bi_u, xs0, au0[p]));
      au1[p] = fma(sc_u, du.y, fma(bi_u, xs1, au1[p]));"""
        nax_g_decl = "uint4 wg_cur; half sc_g_cur; half bi_g_cur;"
        nax_u_decl = "uint4 wu_cur; half sc_u_cur; half bi_u_cur;"
        nax_g_fetch = """
      const uint32_t grp_f = {kexpr} >> {g_shift}u;
      wg_cur = *reinterpret_cast<const device uint4*>(gw_row + ({kexpr} >> 3u));
      sc_g_cur = half(float(gs_row[grp_f]));
      bi_g_cur = half(float(gb_row[grp_f]));"""
        nax_u_fetch = """
      const uint32_t grp_u = {kexpr} >> {g_shift}u;
      wu_cur = *reinterpret_cast<const device uint4*>(uw_row + ({kexpr} >> 3u));
      sc_u_cur = half(float(us_row[grp_u]));
      bi_u_cur = half(float(ub_row[grp_u]));"""
        nax_g_unpack = "mtplx_unpack_aff4_32_half(wg_cur, sc_g_cur, bi_g_cur, &tg.u[sg].w[0][lane * 32u]);"
        nax_u_unpack = "mtplx_unpack_aff4_32_half(wu_cur, sc_u_cur, bi_u_cur, &tg.u[sg].w[1][lane * 32u]);"
        nax_b_ptrs = f"""
  const device {sc_t}* gb_row = gu_biases + exp_s_off + col_g * uint64_t(NUM_GROUPS);
  const device {sc_t}* ub_row = gu_biases + exp_s_off + col_u * uint64_t(NUM_GROUPS);"""
    else:
        col_xsum_1r = "const float xs0 = mtplx_sum_x32_vec4(x0);"
        col_xsum_2r = (
            "const float xs0 = mtplx_sum_x32_vec4(x0);\n"
            "    const float xs1 = mtplx_sum_x32_vec4(x1);"
        )
        col_dot_1r = """
      const uint64_t sg_off = exp_s_off + col_g * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const uint64_t su_off = exp_s_off + col_u * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const float sc_g = float(gu_scales[sg_off]);
      const float bi_g = float(gu_biases[sg_off]);
      const float sc_u = float(gu_scales[su_off]);
      const float bi_u = float(gu_biases[su_off]);
      ag[p] = fma(sc_g, mtplx_dot_aff8_32_1r(wg0, wg1, x0), fma(bi_g, xs0, ag[p]));
      au[p] = fma(sc_u, mtplx_dot_aff8_32_1r(wu0, wu1, x0), fma(bi_u, xs0, au[p]));"""
        col_dot_2r = """
      const uint64_t sg_off = exp_s_off + col_g * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const uint64_t su_off = exp_s_off + col_u * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const float sc_g = float(gu_scales[sg_off]);
      const float bi_g = float(gu_biases[sg_off]);
      const float sc_u = float(gu_scales[su_off]);
      const float bi_u = float(gu_biases[su_off]);
      const float2 dg = mtplx_dot_aff8_32_2r(wg0, wg1, x0, x1);
      const float2 du = mtplx_dot_aff8_32_2r(wu0, wu1, x0, x1);
      ag0[p] = fma(sc_g, dg.x, fma(bi_g, xs0, ag0[p]));
      ag1[p] = fma(sc_g, dg.y, fma(bi_g, xs1, ag1[p]));
      au0[p] = fma(sc_u, du.x, fma(bi_u, xs0, au0[p]));
      au1[p] = fma(sc_u, du.y, fma(bi_u, xs1, au1[p]));"""
        sc_nax_t = "float" if routed_stage_bf16 else "half"
        sc_cast = "float({expr})" if routed_stage_bf16 else "half(float({expr}))"
        unpack_fn = "mtplx_unpack_aff8_32_bfloat" if routed_stage_bf16 else "mtplx_unpack_aff8_32_half"
        nax_g_decl = f"uint4 wg_cur0; uint4 wg_cur1; {sc_nax_t} sc_g_cur; {sc_nax_t} bi_g_cur;"
        nax_u_decl = f"uint4 wu_cur0; uint4 wu_cur1; {sc_nax_t} sc_u_cur; {sc_nax_t} bi_u_cur;"
        nax_g_fetch = f"""
      const uint32_t grp_f = {{kexpr}} >> {{g_shift}}u;
      const device uint4* gwf = reinterpret_cast<const device uint4*>(gw_row + ({{kexpr}} >> 2u));
      wg_cur0 = gwf[0];
      wg_cur1 = gwf[1];
      sc_g_cur = {sc_cast.format(expr="gs_row[grp_f]")};
      bi_g_cur = {sc_cast.format(expr="gb_row[grp_f]")};"""
        nax_u_fetch = f"""
      const uint32_t grp_u = {{kexpr}} >> {{g_shift}}u;
      const device uint4* uwf = reinterpret_cast<const device uint4*>(uw_row + ({{kexpr}} >> 2u));
      wu_cur0 = uwf[0];
      wu_cur1 = uwf[1];
      sc_u_cur = {sc_cast.format(expr="us_row[grp_u]")};
      bi_u_cur = {sc_cast.format(expr="ub_row[grp_u]")};"""
        nax_g_unpack = f"{unpack_fn}(wg_cur0, wg_cur1, sc_g_cur, bi_g_cur, &tg.u[sg].{r_w_mem}[0][lane * 32u]);"
        nax_u_unpack = f"{unpack_fn}(wu_cur0, wu_cur1, sc_u_cur, bi_u_cur, &tg.u[sg].{r_w_mem}[1][lane * 32u]);"
        nax_b_ptrs = f"""
  const device {sc_t}* gb_row = gu_biases + exp_s_off + col_g * uint64_t(NUM_GROUPS);
  const device {sc_t}* ub_row = gu_biases + exp_s_off + col_u * uint64_t(NUM_GROUPS);"""

    # Full 64-byte cache-line streaming load when lanes cover complete 64 B lines.
    if bits == 4:
        if k_mult_128:
            col_load_wg = "const uint4 wg = mtplx_stream_load(reinterpret_cast<const device uint4*>(gu_w + exp_w_off + col_g * uint64_t(PACKED_K) + uint64_t(k >> 3u)));"
            col_load_wu = "const uint4 wu = mtplx_stream_load(reinterpret_cast<const device uint4*>(gu_w + exp_w_off + col_u * uint64_t(PACKED_K) + uint64_t(k >> 3u)));"
            col_guard_open = ""
            col_guard_close = ""
        else:
            col_load_wg = """const device uint4* wgp = reinterpret_cast<const device uint4*>(gu_w + exp_w_off + col_g * uint64_t(PACKED_K) + uint64_t(k >> 3u));
      const uint4 wg = (k0 + 128u <= HIDDEN) ? mtplx_stream_load(wgp) : *wgp;"""
            col_load_wu = """const device uint4* wup = reinterpret_cast<const device uint4*>(gu_w + exp_w_off + col_u * uint64_t(PACKED_K) + uint64_t(k >> 3u));
      const uint4 wu = (k0 + 128u <= HIDDEN) ? mtplx_stream_load(wup) : *wup;"""
            col_guard_open = "if (k < HIDDEN) {"
            col_guard_close = "}"
    else:
        # 8-bit: 32 B/lane; even a 64-elem tail spans 2 lanes = 64 B (1 full cache line).
        col_load_wg = """const device uint4* wgp = reinterpret_cast<const device uint4*>(gu_w + exp_w_off + col_g * uint64_t(PACKED_K) + uint64_t(k >> 2u));
      const uint4 wg0 = mtplx_stream_load(wgp);
      const uint4 wg1 = mtplx_stream_load(wgp + 1u);"""
        col_load_wu = """const device uint4* wup = reinterpret_cast<const device uint4*>(gu_w + exp_w_off + col_u * uint64_t(PACKED_K) + uint64_t(k >> 2u));
      const uint4 wu0 = mtplx_stream_load(wup);
      const uint4 wu1 = mtplx_stream_load(wup + 1u);"""
        col_guard_open = "" if k_mult_128 else "if (k < HIDDEN) {"
        col_guard_close = "" if k_mult_128 else "}"

    col_sign_mul = " * float(out_h32_signs[sg_col_base + lane])" if use_signs else ""
    if use_h32:
        col_tg_param = ", threadgroup float* h32_buf"
        col_tg_arg = ", &tg.u[sg].h32[0]"
        col_tg_arg_m31 = ", &tg.h32[sg][0]"
        col_store_1r = f"""
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      h32_buf[p * 8u + lane_col] = mtplx_silu_f32(ag[p]) * au[p];
    }}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float hv = h32_buf[lane]{col_sign_mul};
  hv = mtplx_fwht32_lane(hv, lane);
  out[uint64_t(pos0) * uint64_t(INTER) + uint64_t(sg_col_base + lane)] = {out_t}(hv);
  simdgroup_barrier(mem_flags::mem_threadgroup);"""
        col_store_2r = f"""
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t lc = p * 8u + lane_col;
      h32_buf[lc] = mtplx_silu_f32(ag0[p]) * au0[p];
      h32_buf[32u + lc] = mtplx_silu_f32(ag1[p]) * au1[p];
    }}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float hv0 = h32_buf[lane]{col_sign_mul};
  float hv1 = h32_buf[32u + lane]{col_sign_mul};
  hv0 = mtplx_fwht32_lane(hv0, lane);
  hv1 = mtplx_fwht32_lane(hv1, lane);
  out[uint64_t(pos0) * uint64_t(INTER) + uint64_t(sg_col_base + lane)] = {out_t}(hv0);
  out[uint64_t(pos1) * uint64_t(INTER) + uint64_t(sg_col_base + lane)] = {out_t}(hv1);
  simdgroup_barrier(mem_flags::mem_threadgroup);"""
        nax_epilogue = f"""
  simdgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {{
    if (acc_g.is_valid_element(i)) {{
      const auto coord = acc_g.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        tg.u[sg].h32[lr * 32u + lc] = mtplx_silu_f32(acc_g[i]) * acc_u[i];
      }}
    }}
  }}
  simdgroup_barrier(mem_flags::mem_threadgroup);
  {('const float sign_v = float(out_h32_signs[sg_col_base + lane]);' if use_signs else '')}
  for (uint32_t lr = 0u; lr < rcnt; ++lr) {{
    float hv = tg.u[sg].h32[lr * 32u + lane]{(' * sign_v' if use_signs else '')};
    hv = mtplx_fwht32_lane(hv, lane);
    out[uint64_t(beg + r_off + lr) * uint64_t(INTER) + uint64_t(sg_col_base + lane)] = {out_t}(hv);
  }}"""
        m31_tg_decl = """
  struct TgGateUpM31 {
    float h32[2][2 * 32];
  };
  static_assert(sizeof(TgGateUpM31) <= 18432u, "TG memory exceeds 18 KiB");
  threadgroup TgGateUpM31 tg;"""
    else:
        col_tg_param = ""
        col_tg_arg = ""
        col_tg_arg_m31 = ""
        col_store_1r = f"""
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      out[uint64_t(pos0) * uint64_t(INTER) + uint64_t(col)] = {out_t}(mtplx_silu_f32(ag[p]) * au[p]);
    }}
  }}"""
        col_store_2r = f"""
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      out[uint64_t(pos0) * uint64_t(INTER) + uint64_t(col)] = {out_t}(mtplx_silu_f32(ag0[p]) * au0[p]);
      out[uint64_t(pos1) * uint64_t(INTER) + uint64_t(col)] = {out_t}(mtplx_silu_f32(ag1[p]) * au1[p]);
    }}
  }}"""
        nax_epilogue = f"""
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {{
    if (acc_g.is_valid_element(i)) {{
      const auto coord = acc_g.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        const uint32_t col = sg_col_base + lc;
        out[uint64_t(beg + r_off + lr) * uint64_t(INTER) + uint64_t(col)] =
            {out_t}(mtplx_silu_f32(acc_g[i]) * acc_u[i]);
      }}
    }}
  }}"""
        m31_tg_decl = ""

    if has_shared:
        assert shared_rows is not None
        eff_si = inter if shared_inter is None else int(shared_inter)
        eff_sx_dtype = x_dtype if shared_x_dtype is None else shared_x_dtype
        eff_ssc_dtype = eff_sx_dtype if shared_scale_dtype is None else shared_scale_dtype
        sx_t = _metal_type(eff_sx_dtype)
        ssc_t = _metal_type(eff_ssc_dtype)
        s_bits = int(shared_bits)
        s_grp = int(shared_group)
        s_stage_bf16 = s_bits == 8 and eff_sx_dtype == mx.bfloat16
        s_stage_t = "bfloat" if s_stage_bf16 else "half"
        s_x_mem = "bf" if s_stage_bf16 else "h"
        s_w_mem = "w_bf" if s_stage_bf16 else "w"
        s_packed_k = (hidden * s_bits) // 32
        s_num_groups = hidden // s_grp
        s_g_shift = 5 if s_grp == 32 else 6
        s_tile_r = 8 if int(shared_rows) <= 8 else 16
        shared_consts = f"""constant constexpr uint32_t SHARED_ROWS = {int(shared_rows)}u;
constant constexpr uint32_t SHARED_INTER = {eff_si}u;
constant constexpr uint32_t SHARED_PACKED_K = {s_packed_k}u;
constant constexpr uint32_t SHARED_NUM_GROUPS = {s_num_groups}u;"""
        if s_bits == 4:
            s_nax_g_decl = "uint4 wg_cur; half sc_g_cur; half bi_g_cur;"
            s_nax_u_decl = "uint4 wu_cur; half sc_u_cur; half bi_u_cur;"
            s_nax_g_fetch = """
      const uint32_t grp_f = {kexpr} >> {s_g_shift}u;
      wg_cur = *reinterpret_cast<const device uint4*>(gw_row + ({kexpr} >> 3u));
      sc_g_cur = half(float(gs_row[grp_f]));
      bi_g_cur = half(float(gb_row[grp_f]));"""
            s_nax_u_fetch = """
      const uint32_t grp_u = {kexpr} >> {s_g_shift}u;
      wu_cur = *reinterpret_cast<const device uint4*>(uw_row + ({kexpr} >> 3u));
      sc_u_cur = half(float(us_row[grp_u]));
      bi_u_cur = half(float(ub_row[grp_u]));"""
            s_nax_g_unpack = "mtplx_unpack_aff4_32_half(wg_cur, sc_g_cur, bi_g_cur, &tg.u[sg].w[0][lane * 32u]);"
            s_nax_u_unpack = "mtplx_unpack_aff4_32_half(wu_cur, sc_u_cur, bi_u_cur, &tg.u[sg].w[1][lane * 32u]);"
            if k_mult_128:
                s_col_load_w = """const uint4 wg = mtplx_stream_load(reinterpret_cast<const device uint4*>(shared_gu_w + col_g * uint64_t(SHARED_PACKED_K) + uint64_t(k >> 3u)));
      const uint4 wu = mtplx_stream_load(reinterpret_cast<const device uint4*>(shared_gu_w + col_u * uint64_t(SHARED_PACKED_K) + uint64_t(k >> 3u)));"""
            else:
                s_col_load_w = """const device uint4* wgp = reinterpret_cast<const device uint4*>(shared_gu_w + col_g * uint64_t(SHARED_PACKED_K) + uint64_t(k >> 3u));
      const uint4 wg = (k0 + 128u <= HIDDEN) ? mtplx_stream_load(wgp) : *wgp;
      const device uint4* wup = reinterpret_cast<const device uint4*>(shared_gu_w + col_u * uint64_t(SHARED_PACKED_K) + uint64_t(k >> 3u));
      const uint4 wu = (k0 + 128u <= HIDDEN) ? mtplx_stream_load(wup) : *wup;"""
            s_col_dot_1r = """const float dg = mtplx_dot_aff4_32_1r(wg, x0);
      const float du = mtplx_dot_aff4_32_1r(wu, x0);"""
            s_col_dot_2r = """const float2 dg = mtplx_dot_aff4_32_2r(wg, x0, x1);
      const float2 du = mtplx_dot_aff4_32_2r(wu, x0, x1);"""
        else:
            s_sc_nax_t = "float" if s_stage_bf16 else "half"
            s_sc_cast = "float({expr})" if s_stage_bf16 else "half(float({expr}))"
            s_unpack_fn = "mtplx_unpack_aff8_32_bfloat" if s_stage_bf16 else "mtplx_unpack_aff8_32_half"
            s_nax_g_decl = f"uint4 wg_cur0; uint4 wg_cur1; {s_sc_nax_t} sc_g_cur; {s_sc_nax_t} bi_g_cur;"
            s_nax_u_decl = f"uint4 wu_cur0; uint4 wu_cur1; {s_sc_nax_t} sc_u_cur; {s_sc_nax_t} bi_u_cur;"
            s_nax_g_fetch = f"""
      const uint32_t grp_f = {{kexpr}} >> {{s_g_shift}}u;
      const device uint4* gwf = reinterpret_cast<const device uint4*>(gw_row + ({{kexpr}} >> 2u));
      wg_cur0 = gwf[0];
      wg_cur1 = gwf[1];
      sc_g_cur = {s_sc_cast.format(expr="gs_row[grp_f]")};
      bi_g_cur = {s_sc_cast.format(expr="gb_row[grp_f]")};"""
            s_nax_u_fetch = f"""
      const uint32_t grp_u = {{kexpr}} >> {{s_g_shift}}u;
      const device uint4* uwf = reinterpret_cast<const device uint4*>(uw_row + ({{kexpr}} >> 2u));
      wu_cur0 = uwf[0];
      wu_cur1 = uwf[1];
      sc_u_cur = {s_sc_cast.format(expr="us_row[grp_u]")};
      bi_u_cur = {s_sc_cast.format(expr="ub_row[grp_u]")};"""
            s_nax_g_unpack = f"{s_unpack_fn}(wg_cur0, wg_cur1, sc_g_cur, bi_g_cur, &tg.u[sg].{s_w_mem}[0][lane * 32u]);"
            s_nax_u_unpack = f"{s_unpack_fn}(wu_cur0, wu_cur1, sc_u_cur, bi_u_cur, &tg.u[sg].{s_w_mem}[1][lane * 32u]);"
            # 8-bit: 32 B/lane; even a 64-elem tail spans 2 lanes = 64 B (1 full cache line).
            s_col_load_w = """const device uint4* wgp = reinterpret_cast<const device uint4*>(shared_gu_w + col_g * uint64_t(SHARED_PACKED_K) + uint64_t(k >> 2u));
      const uint4 wg0 = mtplx_stream_load(wgp);
      const uint4 wg1 = mtplx_stream_load(wgp + 1u);
      const device uint4* wup = reinterpret_cast<const device uint4*>(shared_gu_w + col_u * uint64_t(SHARED_PACKED_K) + uint64_t(k >> 2u));
      const uint4 wu0 = mtplx_stream_load(wup);
      const uint4 wu1 = mtplx_stream_load(wup + 1u);"""
            s_col_dot_1r = """const float dg = mtplx_dot_aff8_32_1r(wg0, wg1, x0);
      const float du = mtplx_dot_aff8_32_1r(wu0, wu1, x0);"""
            s_col_dot_2r = """const float2 dg = mtplx_dot_aff8_32_2r(wg0, wg1, x0, x1);
      const float2 du = mtplx_dot_aff8_32_2r(wu0, wu1, x0, x1);"""

        if s_stage_bf16:
            s_stage_x_stmt = """threadgroup uint2* xd = reinterpret_cast<threadgroup uint2*>(&tg.x.bf[xb][idx]);
    if (xr < SHARED_ROWS) {
      *xd = *reinterpret_cast<const device uint2*>(
          shared_x + uint64_t(xr) * uint64_t(HIDDEN) + uint64_t(k0 + xc));
    } else {
      *xd = uint2(0u);
    }"""
        else:
            s_stage_x_stmt = """threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(&tg.x.h[xb][idx]);
    if (xr < SHARED_ROWS) {
      *xd = mtplx_load_half4(shared_x + uint64_t(xr) * uint64_t(HIDDEN) + uint64_t(k0 + xc));
    } else {
      *xd = half4(0.0h);
    }"""

        shared_nax_helpers = f"""
template <uint32_t R>
inline void mtplx_stage_x_shared(
    const device {sx_t}* shared_x,
    threadgroup TgGateUpNax& tg,
    uint32_t xb,
    uint32_t k0,
    uint tid) {{
  #pragma clang loop unroll(full)
  for (uint32_t idx = tid * 4u; idx < R * 32u; idx += 256u) {{
    const uint32_t xr = idx >> 5u;
    const uint32_t xc = idx & 31u;
    {s_stage_x_stmt}
  }}
}}

template <uint32_t R>
inline void mtplx_run_shared_gu_nax(
    const device {sx_t}* shared_x,
    const device uint32_t* shared_gu_w,
    const device {ssc_t}* shared_gu_scales,
    const device {ssc_t}* shared_gu_biases,
    device {sx_t}* shared_h,
    threadgroup TgGateUpNax& tg,
    uint32_t sg_col_base,
    uint tid,
    uint sg,
    uint lane) {{
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 32, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup {s_stage_t}, extents<int, 32, int(R)>, tensor_inline>(
      &tg.x.{s_x_mem}[0][0], extents<int, 32, int(R)>());
  auto tA1 = tensor<threadgroup {s_stage_t}, extents<int, 32, int(R)>, tensor_inline>(
      &tg.x.{s_x_mem}[1][0], extents<int, 32, int(R)>());
  auto tB0 = tensor<threadgroup {s_stage_t}, extents<int, 32, 32>, tensor_inline>(
      &tg.u[sg].{s_w_mem}[0][0], extents<int, 32, 32>());
  auto tB1 = tensor<threadgroup {s_stage_t}, extents<int, 32, 32>, tensor_inline>(
      &tg.u[sg].{s_w_mem}[1][0], extents<int, 32, 32>());

  auto acc_g = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
  auto acc_u = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB1), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {{
    if (acc_g.is_valid_element(i)) {{
      acc_g[i] = 0.0f;
      acc_u[i] = 0.0f;
    }}
  }}

  const uint64_t col_g = uint64_t(sg_col_base + lane);
  const uint64_t col_u = uint64_t(SHARED_INTER) + col_g;
  const device uint32_t* gw_row = shared_gu_w + col_g * uint64_t(SHARED_PACKED_K);
  const device uint32_t* uw_row = shared_gu_w + col_u * uint64_t(SHARED_PACKED_K);
  const device {ssc_t}* gs_row = shared_gu_scales + col_g * uint64_t(SHARED_NUM_GROUPS);
  const device {ssc_t}* us_row = shared_gu_scales + col_u * uint64_t(SHARED_NUM_GROUPS);
  const device {ssc_t}* gb_row = shared_gu_biases + col_g * uint64_t(SHARED_NUM_GROUPS);
  const device {ssc_t}* ub_row = shared_gu_biases + col_u * uint64_t(SHARED_NUM_GROUPS);

  {s_nax_g_decl}
  {s_nax_u_decl}
  mtplx_stage_x_shared<R>(shared_x, tg, 0u, 0u, tid);
  {{
    {s_nax_g_fetch.format(kexpr='0u', s_g_shift=s_g_shift)}
    {s_nax_g_unpack}
    {s_nax_u_fetch.format(kexpr='0u', s_g_shift=s_g_shift)}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += 32u) {{
    const uint32_t xb = (k0 >> 5u) & 1u;
    const uint32_t k_next = k0 + 32u;
    const bool has_next = k_next < HIDDEN;

    {s_nax_u_unpack}
    if (has_next) {{
      {s_nax_g_fetch.format(kexpr='k_next', s_g_shift=s_g_shift)}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (xb == 0u) {{
      mm.run(tA0, tB0, acc_g);
    }} else {{
      mm.run(tA1, tB0, acc_g);
    }}

    if (has_next) {{
      {s_nax_u_fetch.format(kexpr='k_next', s_g_shift=s_g_shift)}
      mtplx_stage_x_shared<R>(shared_x, tg, xb ^ 1u, k_next, tid);
    }}

    if (xb == 0u) {{
      mm.run(tA0, tB1, acc_u);
    }} else {{
      mm.run(tA1, tB1, acc_u);
    }}

    if (has_next) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
      {s_nax_g_unpack}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {{
    if (acc_g.is_valid_element(i)) {{
      const auto coord = acc_g.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < SHARED_ROWS) {{
        const uint32_t col = sg_col_base + lc;
        shared_h[uint64_t(lr) * uint64_t(SHARED_INTER) + uint64_t(col)] =
            {sx_t}(mtplx_silu_f32(acc_g[i]) * acc_u[i]);
      }}
    }}
  }}
}}"""

        shared_m31_helpers = f"""
#else
inline void mtplx_shared_gu_col_1r(
    const device {sx_t}* shared_x,
    const device uint32_t* shared_gu_w,
    const device {ssc_t}* shared_gu_scales,
    const device {ssc_t}* shared_gu_biases,
    device {sx_t}* shared_h,
    uint32_t sg_col_base,
    uint32_t row0,
    uint lane) {{
  const uint32_t lane_col = lane >> 2u;
  const uint32_t lane_sub = lane & 3u;
  const uint32_t sub_k = lane_sub * 32u;
  float ag[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float au[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  const device {sx_t}* xr0 = shared_x + uint64_t(row0) * uint64_t(HIDDEN);
  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += 128u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {s_g_shift}u;
    vec<{sx_t}, 4> x0[8];
    mtplx_load_x32_vec4(xr0 + k, x0);
    const float xs0 = mtplx_sum_x32_vec4(x0);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint64_t col_g = uint64_t(sg_col_base + p * 8u + lane_col);
      const uint64_t col_u = uint64_t(SHARED_INTER) + col_g;
      {s_col_load_w}
      const uint64_t sg_off = col_g * uint64_t(SHARED_NUM_GROUPS) + uint64_t(grp);
      const uint64_t su_off = col_u * uint64_t(SHARED_NUM_GROUPS) + uint64_t(grp);
      const float sc_g = float(shared_gu_scales[sg_off]);
      const float bi_g = float(shared_gu_biases[sg_off]);
      const float sc_u = float(shared_gu_scales[su_off]);
      const float bi_u = float(shared_gu_biases[su_off]);
      {s_col_dot_1r}
      ag[p] = fma(sc_g, dg, fma(bi_g, xs0, ag[p]));
      au[p] = fma(sc_u, du, fma(bi_u, xs0, au[p]));
    }}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < 4u; ++p) {{
    ag[p] = mtplx_reduce4_xor(ag[p]);
    au[p] = mtplx_reduce4_xor(au[p]);
  }}
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      shared_h[uint64_t(row0) * uint64_t(SHARED_INTER) + uint64_t(col)] =
          {sx_t}(mtplx_silu_f32(ag[p]) * au[p]);
    }}
  }}
}}

inline void mtplx_shared_gu_col_2r(
    const device {sx_t}* shared_x,
    const device uint32_t* shared_gu_w,
    const device {ssc_t}* shared_gu_scales,
    const device {ssc_t}* shared_gu_biases,
    device {sx_t}* shared_h,
    uint32_t sg_col_base,
    uint32_t row0,
    uint32_t row1,
    uint lane) {{
  const uint32_t lane_col = lane >> 2u;
  const uint32_t lane_sub = lane & 3u;
  const uint32_t sub_k = lane_sub * 32u;
  float ag0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float ag1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float au0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float au1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  const device {sx_t}* xr0 = shared_x + uint64_t(row0) * uint64_t(HIDDEN);
  const device {sx_t}* xr1 = shared_x + uint64_t(row1) * uint64_t(HIDDEN);
  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += 128u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {s_g_shift}u;
    vec<{sx_t}, 4> x0[8];
    vec<{sx_t}, 4> x1[8];
    mtplx_load_x32_vec4(xr0 + k, x0);
    mtplx_load_x32_vec4(xr1 + k, x1);
    const float xs0 = mtplx_sum_x32_vec4(x0);
    const float xs1 = mtplx_sum_x32_vec4(x1);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint64_t col_g = uint64_t(sg_col_base + p * 8u + lane_col);
      const uint64_t col_u = uint64_t(SHARED_INTER) + col_g;
      {s_col_load_w}
      const uint64_t sg_off = col_g * uint64_t(SHARED_NUM_GROUPS) + uint64_t(grp);
      const uint64_t su_off = col_u * uint64_t(SHARED_NUM_GROUPS) + uint64_t(grp);
      const float sc_g = float(shared_gu_scales[sg_off]);
      const float bi_g = float(shared_gu_biases[sg_off]);
      const float sc_u = float(shared_gu_scales[su_off]);
      const float bi_u = float(shared_gu_biases[su_off]);
      {s_col_dot_2r}
      ag0[p] = fma(sc_g, dg.x, fma(bi_g, xs0, ag0[p]));
      ag1[p] = fma(sc_g, dg.y, fma(bi_g, xs1, ag1[p]));
      au0[p] = fma(sc_u, du.x, fma(bi_u, xs0, au0[p]));
      au1[p] = fma(sc_u, du.y, fma(bi_u, xs1, au1[p]));
    }}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < 4u; ++p) {{
    ag0[p] = mtplx_reduce4_xor(ag0[p]);
    ag1[p] = mtplx_reduce4_xor(ag1[p]);
    au0[p] = mtplx_reduce4_xor(au0[p]);
    au1[p] = mtplx_reduce4_xor(au1[p]);
  }}
  if (lane_sub == 0u) {{
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      shared_h[uint64_t(row0) * uint64_t(SHARED_INTER) + uint64_t(col)] =
          {sx_t}(mtplx_silu_f32(ag0[p]) * au0[p]);
      shared_h[uint64_t(row1) * uint64_t(SHARED_INTER) + uint64_t(col)] =
          {sx_t}(mtplx_silu_f32(ag1[p]) * au1[p]);
    }}
  }}
}}"""
        shared_col_guard = "    if (n_base >= SHARED_INTER) { return; }\n" if eff_si < inter else ""
        routed_col_guard = "  if (n_base >= INTER) { return; }\n" if eff_si > inter else ""
        shared_entry = f"""#if MTPLX_HAS_METAL4_MPP
  threadgroup TgGateUpNax tg;
#endif
  const uint32_t raw_group_idx = threadgroup_position_in_grid.y;
  if (raw_group_idx == 0u) {{
    const uint32_t n_base = threadgroup_position_in_grid.x * {MOE_BN}u;
{shared_col_guard}    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint32_t sg_col_base = n_base + sg * {MOE_SG_N}u;
#if MTPLX_HAS_METAL4_MPP
    mtplx_run_shared_gu_nax<{s_tile_r}u>(
        shared_x, shared_gu_w, shared_gu_scales, shared_gu_biases, shared_h,
        tg, sg_col_base, tid, sg, lane);
#else
    (void)tid;
    for (uint32_t rb = 0u; rb < SHARED_ROWS; rb += 2u) {{
      if (rb + 1u < SHARED_ROWS) {{
        mtplx_shared_gu_col_2r(
            shared_x, shared_gu_w, shared_gu_scales, shared_gu_biases, shared_h,
            sg_col_base, rb, rb + 1u, lane);
      }} else {{
        mtplx_shared_gu_col_1r(
            shared_x, shared_gu_w, shared_gu_scales, shared_gu_biases, shared_h,
            sg_col_base, rb, lane);
      }}
    }}
#endif
    return;
  }}
  const uint32_t group_idx = raw_group_idx - 1u;"""
        routed_tg_decl = ""
        mode_hdr = (
            _LM4_UNPACK_AND_DOT_HDR + "\n" + _AFFINE_UNPACK_AND_DOT_HDR
            if is_lut4
            else _AFFINE_UNPACK_AND_DOT_HDR
        )
    else:
        shared_consts = ""
        shared_nax_helpers = ""
        shared_m31_helpers = ""
        routed_col_guard = ""
        shared_entry = "  const uint32_t group_idx = threadgroup_position_in_grid.y;"
        routed_tg_decl = "  threadgroup TgGateUpNax tg;\n"
        mode_hdr = _LM4_UNPACK_AND_DOT_HDR if is_lut4 else _AFFINE_UNPACK_AND_DOT_HDR

    r_stage_x_stmt = (
        """threadgroup uint2* xd = reinterpret_cast<threadgroup uint2*>(&tg.x.bf[xb][idx]);
    if (xr < rcnt) {
      *xd = *reinterpret_cast<const device uint2*>(
          x_rot + uint64_t(tg.rows[xr]) * uint64_t(HIDDEN) + uint64_t(k0 + xc));
    } else {
      *xd = uint2(0u);
    }"""
        if routed_stage_bf16
        else """threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(&tg.x.h[xb][idx]);
    if (xr < rcnt) {
      *xd = mtplx_load_half4(x_rot + uint64_t(tg.rows[xr]) * uint64_t(HIDDEN) + uint64_t(k0 + xc));
    } else {
      *xd = half4(0.0h);
    }"""
    )

    fwht_hdr = _FWHT_HDR if use_h32 else ""
    header = f"""{_METAL_MPP_GUARD}
{_m27.stream_load_metal_header(stream_hint)}
{fwht_hdr}
{_COMMON_MATH_HDR}
{mode_hdr}
{_X32_VEC_HDR}

constant constexpr uint32_t HIDDEN = {hidden}u;
constant constexpr uint32_t INTER = {inter}u;
constant constexpr uint32_t TOP_K = {top_k}u;
constant constexpr uint32_t PACKED_K = {packed_k}u;
constant constexpr uint32_t NUM_GROUPS = {num_groups}u;
{shared_consts}
#if MTPLX_HAS_METAL4_MPP
constant constexpr uint32_t COLUMN_MAX_ROWS = {column_max_rows}u;
#endif

inline void mtplx_gu_col_1r(
    const device {x_t}* x_rot,
    const device uint32_t* gu_w,
    const device {sc_t}* gu_scales{bias_param_decl}{sign_param_decl},
    device {out_t}* out,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t row0,
    uint32_t pos0,
    uint lane{col_tg_param}) {{
  const uint32_t lane_col = lane >> 2u;
  const uint32_t lane_sub = lane & 3u;
  const uint32_t sub_k = lane_sub * 32u;
  float ag[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float au[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  const device {x_t}* xr0 = x_rot + uint64_t(row0) * uint64_t(HIDDEN);
  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += 128u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{x_t}, 4> x0[8];
    mtplx_load_x32_vec4(xr0 + k, x0);
    {col_xsum_1r}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint64_t col_g = uint64_t(sg_col_base + p * 8u + lane_col);
      const uint64_t col_u = uint64_t(INTER) + col_g;
      {col_load_wg}
      {col_load_wu}
      {col_dot_1r}
    }}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < 4u; ++p) {{
    ag[p] = mtplx_reduce4_xor(ag[p]);
    au[p] = mtplx_reduce4_xor(au[p]);
  }}
  {col_store_1r}
}}

inline void mtplx_gu_col_2r(
    const device {x_t}* x_rot,
    const device uint32_t* gu_w,
    const device {sc_t}* gu_scales{bias_param_decl}{sign_param_decl},
    device {out_t}* out,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t row0,
    uint32_t row1,
    uint32_t pos0,
    uint32_t pos1,
    uint lane{col_tg_param}) {{
  const uint32_t lane_col = lane >> 2u;
  const uint32_t lane_sub = lane & 3u;
  const uint32_t sub_k = lane_sub * 32u;
  float ag0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float ag1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float au0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float au1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  const device {x_t}* xr0 = x_rot + uint64_t(row0) * uint64_t(HIDDEN);
  const device {x_t}* xr1 = x_rot + uint64_t(row1) * uint64_t(HIDDEN);
  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += 128u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{x_t}, 4> x0[8];
    vec<{x_t}, 4> x1[8];
    mtplx_load_x32_vec4(xr0 + k, x0);
    mtplx_load_x32_vec4(xr1 + k, x1);
    {col_xsum_2r}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint64_t col_g = uint64_t(sg_col_base + p * 8u + lane_col);
      const uint64_t col_u = uint64_t(INTER) + col_g;
      {col_load_wg}
      {col_load_wu}
      {col_dot_2r}
    }}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < 4u; ++p) {{
    ag0[p] = mtplx_reduce4_xor(ag0[p]);
    ag1[p] = mtplx_reduce4_xor(ag1[p]);
    au0[p] = mtplx_reduce4_xor(au0[p]);
    au1[p] = mtplx_reduce4_xor(au1[p]);
  }}
  {col_store_2r}
}}

#if MTPLX_HAS_METAL4_MPP
union TgGateUpX {{
  half h[2][16 * 32];
  bfloat bf[2][16 * 32];
}};
union TgGateUpSgScratch {{
  half w[2][32 * 32];
  bfloat w_bf[2][32 * 32];
  float h32[16 * 32];
}};
struct alignas(16) TgGateUpNax {{
  TgGateUpX x;
  TgGateUpSgScratch u[2];
  uint32_t rows[16];
}};
static_assert(sizeof(TgGateUpNax) == 10304u, "TgGateUpNax byte layout drift");
static_assert(sizeof(TgGateUpNax) <= 18432u, "TgGateUpNax exceeds 18 KiB");

template <uint32_t R>
inline void mtplx_stage_x_gu(
    const device {x_t}* x_rot,
    threadgroup TgGateUpNax& tg,
    uint32_t xb,
    uint32_t k0,
    uint32_t rcnt,
    uint tid) {{
  #pragma clang loop unroll(full)
  for (uint32_t idx = tid * 4u; idx < R * 32u; idx += 256u) {{
    const uint32_t xr = idx >> 5u;
    const uint32_t xc = idx & 31u;
    {r_stage_x_stmt}
  }}
}}

template <uint32_t R>
inline void mtplx_run_gate_up_nax(
    const device {x_t}* x_rot,
    const device uint32_t* gu_w,
    const device {sc_t}* gu_scales{bias_param_decl},
    const device uint32_t* pair_indices{sign_param_decl},
    device {out_t}* out,
    threadgroup TgGateUpNax& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t beg,
    uint32_t r_off,
    uint32_t rcnt,
    uint tid,
    uint sg,
    uint lane) {{
  if (tid < rcnt) {{
    tg.rows[tid] = pair_indices[beg + r_off + tid] / TOP_K;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 32, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup {r_stage_t}, extents<int, 32, int(R)>, tensor_inline>(
      &tg.x.{r_x_mem}[0][0], extents<int, 32, int(R)>());
  auto tA1 = tensor<threadgroup {r_stage_t}, extents<int, 32, int(R)>, tensor_inline>(
      &tg.x.{r_x_mem}[1][0], extents<int, 32, int(R)>());
  auto tB0 = tensor<threadgroup {r_stage_t}, extents<int, 32, 32>, tensor_inline>(
      &tg.u[sg].{r_w_mem}[0][0], extents<int, 32, 32>());
  auto tB1 = tensor<threadgroup {r_stage_t}, extents<int, 32, 32>, tensor_inline>(
      &tg.u[sg].{r_w_mem}[1][0], extents<int, 32, 32>());

  auto acc_g = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
  auto acc_u = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB1), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc_g.get_capacity(); ++i) {{
    if (acc_g.is_valid_element(i)) {{
      acc_g[i] = 0.0f;
      acc_u[i] = 0.0f;
    }}
  }}

  const uint64_t col_g = uint64_t(sg_col_base + lane);
  const uint64_t col_u = uint64_t(INTER) + col_g;
  const device uint32_t* gw_row = gu_w + exp_w_off + col_g * uint64_t(PACKED_K);
  const device uint32_t* uw_row = gu_w + exp_w_off + col_u * uint64_t(PACKED_K);
  const device {sc_t}* gs_row = gu_scales + exp_s_off + col_g * uint64_t(NUM_GROUPS);
  const device {sc_t}* us_row = gu_scales + exp_s_off + col_u * uint64_t(NUM_GROUPS);
  {nax_b_ptrs}

  {nax_g_decl}
  {nax_u_decl}
  mtplx_stage_x_gu<R>(x_rot, tg, 0u, 0u, rcnt, tid);
  {{
    {nax_g_fetch.format(kexpr='0u', g_shift=g_shift)}
    {nax_g_unpack}
    {nax_u_fetch.format(kexpr='0u', g_shift=g_shift)}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t k0 = 0u; k0 < HIDDEN; k0 += 32u) {{
    const uint32_t xb = (k0 >> 5u) & 1u;
    const uint32_t k_next = k0 + 32u;
    const bool has_next = k_next < HIDDEN;

    {nax_u_unpack}
    if (has_next) {{
      {nax_g_fetch.format(kexpr='k_next', g_shift=g_shift)}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (xb == 0u) {{
      mm.run(tA0, tB0, acc_g);
    }} else {{
      mm.run(tA1, tB0, acc_g);
    }}

    if (has_next) {{
      {nax_u_fetch.format(kexpr='k_next', g_shift=g_shift)}
      mtplx_stage_x_gu<R>(x_rot, tg, xb ^ 1u, k_next, rcnt, tid);
    }}

    if (xb == 0u) {{
      mm.run(tA0, tB1, acc_u);
    }} else {{
      mm.run(tA1, tB1, acc_u);
    }}

    if (has_next) {{
      simdgroup_barrier(mem_flags::mem_threadgroup);
      {nax_g_unpack}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}
  {nax_epilogue}
}}
{shared_nax_helpers}
{shared_m31_helpers}
#endif
"""

    source = f"""
{shared_entry}
  if (group_idx >= num_unique[0]) {{
    return;
  }}
  const uint32_t beg = pair_offsets[group_idx];
  const uint32_t end = pair_offsets[group_idx + 1u];
  const uint32_t cnt = end - beg;
  if (cnt == 0u) {{
    return;
  }}

  const uint32_t n_base = threadgroup_position_in_grid.x * {MOE_BN}u;
{routed_col_guard}  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t sg_col_base = n_base + sg * {MOE_SG_N}u;
  const uint64_t expert_id = uint64_t(unique_experts[group_idx]);
  const uint64_t exp_w_off = expert_id * uint64_t(2u * INTER) * uint64_t(PACKED_K);
  const uint64_t exp_s_off = expert_id * uint64_t(2u * INTER) * uint64_t(NUM_GROUPS);

#if MTPLX_HAS_METAL4_MPP
{routed_tg_decl}  if (cnt <= COLUMN_MAX_ROWS) {{
    if (cnt == 1u) {{
      const uint32_t row0 = pair_indices[beg] / TOP_K;
      mtplx_gu_col_1r(
          x_rot, gu_w, gu_scales{bias_param_call}{sign_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base, row0, beg, lane{col_tg_arg});
    }} else {{
      for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
        if (rb + 1u < cnt) {{
          const uint32_t row0 = pair_indices[beg + rb] / TOP_K;
          const uint32_t row1 = pair_indices[beg + rb + 1u] / TOP_K;
          mtplx_gu_col_2r(
              x_rot, gu_w, gu_scales{bias_param_call}{sign_param_call}, out,
              exp_w_off, exp_s_off, sg_col_base, row0, row1, beg + rb, beg + rb + 1u,
              lane{col_tg_arg});
        }} else {{
          const uint32_t row0 = pair_indices[beg + rb] / TOP_K;
          mtplx_gu_col_1r(
              x_rot, gu_w, gu_scales{bias_param_call}{sign_param_call}, out,
              exp_w_off, exp_s_off, sg_col_base, row0, beg + rb, lane{col_tg_arg});
        }}
      }}
    }}
  }} else if (cnt <= 8u) {{
    mtplx_run_gate_up_nax<8u>(
        x_rot, gu_w, gu_scales{bias_param_call}, pair_indices{sign_param_call}, out,
        tg, exp_w_off, exp_s_off, sg_col_base, beg, 0u, cnt, tid, sg, lane);
  }} else {{
    for (uint32_t r_off = 0u; r_off < cnt; r_off += 16u) {{
      const uint32_t rcnt = min(16u, cnt - r_off);
      mtplx_run_gate_up_nax<16u>(
          x_rot, gu_w, gu_scales{bias_param_call}, pair_indices{sign_param_call}, out,
          tg, exp_w_off, exp_s_off, sg_col_base, beg, r_off, rcnt, tid, sg, lane);
      if (r_off + 16u < cnt) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}
  }}
#else
  (void)tid;
  {m31_tg_decl}
  for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
    if (rb + 1u < cnt) {{
      const uint32_t row0 = pair_indices[beg + rb] / TOP_K;
      const uint32_t row1 = pair_indices[beg + rb + 1u] / TOP_K;
      mtplx_gu_col_2r(
          x_rot, gu_w, gu_scales{bias_param_call}{sign_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base, row0, row1, beg + rb, beg + rb + 1u,
          lane{col_tg_arg_m31});
    }} else {{
      const uint32_t row0 = pair_indices[beg + rb] / TOP_K;
      mtplx_gu_col_1r(
          x_rot, gu_w, gu_scales{bias_param_call}{sign_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base, row0, beg + rb, lane{col_tg_arg_m31});
    }}
  }}
#endif
"""
    return header, source


def standalone_gate_up_glu_metal(
    hidden: int,
    inter: int,
    top_k: int,
    *,
    mode: str = "lut4_lm",
    bits: int = 4,
    group_size: int = 32,
    x_dtype: Any = mx.bfloat16,
    scale_dtype: Optional[Any] = None,
    out_dtype: Optional[Any] = None,
    out_h32: bool = False,
    has_out_h32_signs: bool = False,
    column_max_rows: int = 2,
    stream_hint: bool = True,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``moe_staged_nax_gate_up_glu``."""

    if not _valid_gate_up_packing(mode, bits, group_size):
        raise ValueError(f"unsupported gate_up packing: {mode} {bits}b/g{group_size}")
    eff_sc = x_dtype if scale_dtype is None else scale_dtype
    eff_out = x_dtype if out_dtype is None else out_dtype
    is_lut4 = str(mode) == "lut4_lm"
    use_signs = bool(out_h32 and has_out_h32_signs)
    hdr, body = _gate_up_glu_sources(
        int(hidden),
        int(inter),
        int(top_k),
        str(mode),
        int(bits),
        int(group_size),
        x_dtype,
        eff_sc,
        eff_out,
        out_h32=bool(out_h32),
        has_out_h32_signs=use_signs,
        column_max_rows=int(column_max_rows),
        stream_hint=bool(stream_hint),
    )
    x_t = _metal_type(x_dtype)
    sc_t = _metal_type(eff_sc)
    out_t = _metal_type(eff_out)
    params = [
        f"    const device {x_t}* x_rot [[buffer(0)]]",
        "    const device uint32_t* gu_w [[buffer(1)]]",
        f"    const device {sc_t}* gu_scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device {sc_t}* gu_biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint32_t* unique_experts [[buffer({slot})]]",
        f"    const device uint32_t* pair_offsets [[buffer({slot + 1})]]",
        f"    const device uint32_t* pair_indices [[buffer({slot + 2})]]",
        f"    const device uint32_t* num_unique [[buffer({slot + 3})]]",
    ])
    slot += 4
    if use_signs:
        params.append(f"    const device int8_t* out_h32_signs [[buffer({slot})]]")
        slot += 1
    params.append(f"    device {out_t}* out [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({MOE_THREADS})]]\n"
        "void mtplx_moe_staged_nax_gu_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


def standalone_gate_up_glu_shared_metal(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    *,
    mode: str = "lut4_lm",
    bits: int = 4,
    group_size: int = 32,
    shared_inter: Optional[int] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    x_dtype: Any = mx.bfloat16,
    scale_dtype: Optional[Any] = None,
    out_dtype: Optional[Any] = None,
    shared_x_dtype: Optional[Any] = None,
    shared_scale_dtype: Optional[Any] = None,
    out_h32: bool = False,
    has_out_h32_signs: bool = False,
    column_max_rows: int = 2,
    stream_hint: bool = True,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``moe_staged_nax_gate_up_glu_shared``."""

    m = int(rows)
    if not (MIN_ROWS <= m <= MAX_ROWS):
        raise ValueError(f"rows must be in [{MIN_ROWS}, {MAX_ROWS}], got {m}")
    if not _valid_gate_up_packing(mode, bits, group_size):
        raise ValueError(f"unsupported gate_up packing: {mode} {bits}b/g{group_size}")
    eff_si = int(inter) if shared_inter is None else int(shared_inter)
    if not serves_shared(eff_si, shared_bits=shared_bits, shared_group=shared_group):
        raise ValueError(
            f"unsupported shared_expert config: inter={eff_si} bits={shared_bits} group={shared_group}"
        )
    eff_sc = x_dtype if scale_dtype is None else scale_dtype
    eff_out = x_dtype if out_dtype is None else out_dtype
    eff_sx = x_dtype if shared_x_dtype is None else shared_x_dtype
    eff_ssc = eff_sx if shared_scale_dtype is None else shared_scale_dtype
    is_lut4 = str(mode) == "lut4_lm"
    use_signs = bool(out_h32 and has_out_h32_signs)
    hdr, body = _gate_up_glu_sources(
        int(hidden),
        int(inter),
        int(top_k),
        str(mode),
        int(bits),
        int(group_size),
        x_dtype,
        eff_sc,
        eff_out,
        out_h32=bool(out_h32),
        has_out_h32_signs=use_signs,
        column_max_rows=int(column_max_rows),
        stream_hint=bool(stream_hint),
        shared_rows=m,
        shared_inter=eff_si,
        shared_bits=int(shared_bits),
        shared_group=int(shared_group),
        shared_x_dtype=eff_sx,
        shared_scale_dtype=eff_ssc,
    )
    x_t = _metal_type(x_dtype)
    sc_t = _metal_type(eff_sc)
    out_t = _metal_type(eff_out)
    sx_t = _metal_type(eff_sx)
    ssc_t = _metal_type(eff_ssc)
    params = [
        f"    const device {x_t}* x_rot [[buffer(0)]]",
        "    const device uint32_t* gu_w [[buffer(1)]]",
        f"    const device {sc_t}* gu_scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device {sc_t}* gu_biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint32_t* unique_experts [[buffer({slot})]]",
        f"    const device uint32_t* pair_offsets [[buffer({slot + 1})]]",
        f"    const device uint32_t* pair_indices [[buffer({slot + 2})]]",
        f"    const device uint32_t* num_unique [[buffer({slot + 3})]]",
    ])
    slot += 4
    if use_signs:
        params.append(f"    const device int8_t* out_h32_signs [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device {sx_t}* shared_x [[buffer({slot})]]",
        f"    const device uint32_t* shared_gu_w [[buffer({slot + 1})]]",
        f"    const device {ssc_t}* shared_gu_scales [[buffer({slot + 2})]]",
        f"    const device {ssc_t}* shared_gu_biases [[buffer({slot + 3})]]",
        f"    device {out_t}* out [[buffer({slot + 4})]]",
        f"    device {sx_t}* shared_h [[buffer({slot + 5})]]",
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({MOE_THREADS})]]\n"
        "void mtplx_moe_staged_nax_gu_shared_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=128)
def _gate_up_glu_kernel(
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    x_dtype: Any,
    scale_dtype: Any,
    out_dtype: Any,
    out_h32: bool,
    has_out_h32_signs: bool,
    column_max_rows: int,
    stream_hint: bool,
):
    is_lut4 = mode == "lut4_lm"
    header, source = _gate_up_glu_sources(
        hidden,
        inter,
        top_k,
        mode,
        bits,
        group_size,
        x_dtype,
        scale_dtype,
        out_dtype,
        out_h32=out_h32,
        has_out_h32_signs=has_out_h32_signs,
        column_max_rows=column_max_rows,
        stream_hint=stream_hint,
    )
    input_names = ["x_rot", "gu_w", "gu_scales"]
    if not is_lut4:
        input_names.append("gu_biases")
    input_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    if out_h32 and has_out_h32_signs:
        input_names.append("out_h32_signs")
    m_tag = "lm4" if is_lut4 else f"aff{bits}"
    h_tag = f"_h32{'sg' if has_out_h32_signs else ''}" if out_h32 else ""
    st_tag = "_st" if stream_hint else ""
    name = (
        f"mtplx_moe_snax_gu_{m_tag}_g{group_size}_h{hidden}_i{inter}_k{top_k}"
        f"_{_dtype_tag(x_dtype)}_{_dtype_tag(scale_dtype)}_{_dtype_tag(out_dtype)}"
        f"_cm{column_max_rows}{h_tag}{st_tag}"
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=128)
def _gate_up_glu_shared_kernel(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    x_dtype: Any,
    scale_dtype: Any,
    out_dtype: Any,
    shared_x_dtype: Any,
    shared_scale_dtype: Any,
    out_h32: bool,
    has_out_h32_signs: bool,
    column_max_rows: int,
    stream_hint: bool,
):
    is_lut4 = mode == "lut4_lm"
    header, source = _gate_up_glu_sources(
        hidden,
        inter,
        top_k,
        mode,
        bits,
        group_size,
        x_dtype,
        scale_dtype,
        out_dtype,
        out_h32=out_h32,
        has_out_h32_signs=has_out_h32_signs,
        column_max_rows=column_max_rows,
        stream_hint=stream_hint,
        shared_rows=rows,
        shared_inter=shared_inter,
        shared_bits=shared_bits,
        shared_group=shared_group,
        shared_x_dtype=shared_x_dtype,
        shared_scale_dtype=shared_scale_dtype,
    )
    input_names = ["x_rot", "gu_w", "gu_scales"]
    if not is_lut4:
        input_names.append("gu_biases")
    input_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    if out_h32 and has_out_h32_signs:
        input_names.append("out_h32_signs")
    input_names.extend(["shared_x", "shared_gu_w", "shared_gu_scales", "shared_gu_biases"])
    m_tag = "lm4" if is_lut4 else f"aff{bits}"
    h_tag = f"_h32{'sg' if has_out_h32_signs else ''}" if out_h32 else ""
    st_tag = "_st" if stream_hint else ""
    name = (
        f"mtplx_moe_snax_gush_{m_tag}_g{group_size}_h{hidden}_i{inter}_k{top_k}"
        f"_m{rows}_si{shared_inter}_sa{shared_bits}_sg{shared_group}"
        f"_{_dtype_tag(x_dtype)}_{_dtype_tag(scale_dtype)}_{_dtype_tag(out_dtype)}"
        f"_{_dtype_tag(shared_x_dtype)}_{_dtype_tag(shared_scale_dtype)}"
        f"_cm{column_max_rows}{h_tag}{st_tag}"
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out", "shared_h"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def _validate_csr_groups(
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    pairs: int,
    op_name: str,
) -> None:
    for field, arr, want in (
        ("unique_experts", unique_experts, (pairs,)),
        ("pair_offsets", pair_offsets, (pairs + 1,)),
        ("pair_indices", pair_indices, (pairs,)),
        ("num_unique", num_unique, (1,)),
    ):
        if tuple(arr.shape) != want or arr.dtype != mx.uint32:
            raise ValueError(
                f"{op_name}: {field} must be {want} uint32, got {tuple(arr.shape)} {arr.dtype}"
            )


def _validate_gate_up_routed(
    op_name: str,
    x_rot: mx.array,
    gu_w: mx.array,
    gu_scales: mx.array,
    gu_biases: Optional[mx.array],
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    *,
    top_k: int,
    inter: int,
    mode: str,
    bits: int,
    group_size: int,
    out_h32: bool,
    out_h32_signs: Optional[mx.array],
    column_max_rows: int,
    out_dtype: Optional[Any],
) -> tuple[str, int, int, int, int, int, int, int, int, Any, bool]:
    rm = str(mode)
    b = int(bits)
    gs = int(group_size)
    tk = int(top_k)
    ni = int(inter)
    cmr = int(column_max_rows)
    if cmr < 0:
        raise ValueError(f"{op_name}: column_max_rows must be >= 0, got {cmr}")
    if not _valid_gate_up_packing(rm, b, gs):
        raise ValueError(f"{op_name}: unsupported packing mode={rm!r} bits={b} group_size={gs}")
    if x_rot.ndim != 2 or x_rot.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"{op_name}: x_rot must be 2D float16/bfloat16, got {tuple(x_rot.shape)} {x_rot.dtype}"
        )
    rows, hidden = int(x_rot.shape[0]), int(x_rot.shape[1])
    if not (MIN_ROWS <= rows <= MAX_ROWS):
        raise ValueError(f"{op_name}: rows must be in [{MIN_ROWS}, {MAX_ROWS}], got {rows}")
    if not (MIN_TOP_K <= tk <= MAX_TOP_K) or rows * tk > MAX_PAIRS:
        raise ValueError(f"{op_name}: invalid top_k={tk} for rows={rows} (max pairs={MAX_PAIRS})")
    if hidden <= 0 or (hidden % MOE_BN) != 0:
        raise ValueError(f"{op_name}: hidden must be a positive multiple of 64, got {hidden}")
    if ni <= 0 or (ni % MOE_BN) != 0:
        raise ValueError(f"{op_name}: inter must be a positive multiple of 64, got {ni}")
    target_out = x_rot.dtype if out_dtype is None else out_dtype
    if target_out not in SUPPORTED_DTYPES:
        raise ValueError(f"{op_name}: unsupported out_dtype {target_out!r}")

    packed_k = (hidden * b) // 32
    num_groups = hidden // gs
    if (
        gu_w.ndim != 3
        or int(gu_w.shape[0]) < 1
        or int(gu_w.shape[1]) != 2 * ni
        or int(gu_w.shape[2]) != packed_k
        or gu_w.dtype != mx.uint32
    ):
        raise ValueError(
            f"{op_name}: gu_w must be [>=1, {2 * ni}, {packed_k}] uint32, "
            f"got {tuple(gu_w.shape)} {gu_w.dtype}"
        )
    if (
        gu_scales.ndim != 3
        or int(gu_scales.shape[0]) < 1
        or int(gu_scales.shape[1]) != 2 * ni
        or int(gu_scales.shape[2]) != num_groups
        or gu_scales.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"{op_name}: gu_scales must be [>=1, {2 * ni}, {num_groups}] "
            f"float16/bfloat16, got {tuple(gu_scales.shape)} {gu_scales.dtype}"
        )
    is_lut4 = rm == "lut4_lm"
    if is_lut4:
        if gu_biases is not None:
            raise ValueError(f"{op_name}: lut4_lm requires gu_biases=None")
    else:
        if (
            gu_biases is None
            or gu_biases.ndim != 3
            or int(gu_biases.shape[0]) < 1
            or int(gu_biases.shape[1]) != 2 * ni
            or int(gu_biases.shape[2]) != num_groups
            or gu_biases.dtype != gu_scales.dtype
        ):
            got = "None" if gu_biases is None else f"{tuple(gu_biases.shape)} {gu_biases.dtype}"
            raise ValueError(
                f"{op_name}: affine requires gu_biases "
                f"[>=1, {2 * ni}, {num_groups}] {gu_scales.dtype}, got {got}"
            )
    if out_h32_signs is not None:
        if not out_h32:
            raise ValueError(f"{op_name}: out_h32_signs requires out_h32=True")
        if (
            out_h32_signs.ndim != 1
            or int(out_h32_signs.shape[0]) != ni
            or out_h32_signs.dtype != mx.int8
        ):
            raise ValueError(
                f"{op_name}: out_h32_signs must be ({ni},) int8, "
                f"got {tuple(out_h32_signs.shape)} {out_h32_signs.dtype}"
            )

    pairs = rows * tk
    _validate_csr_groups(unique_experts, pair_offsets, pair_indices, num_unique, pairs, op_name)
    return rm, b, gs, tk, ni, cmr, rows, hidden, pairs, target_out, is_lut4


def moe_staged_nax_gate_up_glu(
    x_rot: mx.array,
    gu_w: mx.array,
    gu_scales: mx.array,
    gu_biases: Optional[mx.array],
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    *,
    top_k: int,
    inter: int,
    mode: str,
    bits: int,
    group_size: int,
    out_h32: bool = False,
    out_h32_signs: Optional[mx.array] = None,
    column_max_rows: int = 2,
    out_dtype: Optional[Any] = None,
    stream_hint: Optional[bool] = None,
) -> mx.array:
    """Fused CSR grouped ``gate + up + SwiGLU`` returning contiguous ``[P, inter]``.

    Supports zero-copy ``[:1]`` one-expert views on ``gu_w``, ``gu_scales``,
    and ``gu_biases`` (64-bit expert offsets with no axis-0 clamping).
    """

    rm, b, gs, tk, ni, cmr, _rows, hidden, pairs, target_out, is_lut4 = _validate_gate_up_routed(
        "moe_staged_nax_gate_up_glu",
        x_rot,
        gu_w,
        gu_scales,
        gu_biases,
        unique_experts,
        pair_offsets,
        pair_indices,
        num_unique,
        top_k=top_k,
        inter=inter,
        mode=mode,
        bits=bits,
        group_size=group_size,
        out_h32=out_h32,
        out_h32_signs=out_h32_signs,
        column_max_rows=column_max_rows,
        out_dtype=out_dtype,
    )
    _require_gpu("moe_staged_nax_gate_up_glu")

    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    has_signs = bool(out_h32 and out_h32_signs is not None)
    kern = _gate_up_glu_kernel(
        hidden,
        ni,
        tk,
        rm,
        b,
        gs,
        x_rot.dtype,
        gu_scales.dtype,
        target_out,
        bool(out_h32),
        has_signs,
        cmr,
        use_st,
    )
    inputs: list[mx.array] = [x_rot, gu_w, gu_scales]
    if not is_lut4:
        assert gu_biases is not None
        inputs.append(gu_biases)
    inputs.extend([unique_experts, pair_offsets, pair_indices, num_unique])
    if has_signs:
        assert out_h32_signs is not None
        inputs.append(out_h32_signs)
    col_tiles = ni // MOE_BN
    (out,) = kern(
        inputs=inputs,
        grid=(col_tiles * MOE_THREADS, pairs, 1),
        threadgroup=(MOE_THREADS, 1, 1),
        output_shapes=[(pairs, ni)],
        output_dtypes=[target_out],
    )
    return out


def moe_staged_nax_gate_up_glu_shared(
    x_rot: mx.array,
    gu_w: mx.array,
    gu_scales: mx.array,
    gu_biases: Optional[mx.array],
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    shared_x: mx.array,
    shared_gu_w: mx.array,
    shared_gu_scales: mx.array,
    shared_gu_biases: mx.array,
    *,
    top_k: int,
    inter: int,
    mode: str,
    bits: int,
    group_size: int,
    shared_bits: int,
    shared_group: int,
    shared_inter: Optional[int] = None,
    out_h32: bool = False,
    out_h32_signs: Optional[mx.array] = None,
    column_max_rows: int = 2,
    out_dtype: Optional[Any] = None,
    stream_hint: Optional[bool] = None,
) -> tuple[mx.array, mx.array]:
    """Fused CSR routed + wave-1 shared-expert ``gate + up + SwiGLU`` in one launch.

    Places the affine shared expert on ``grid.y == 0`` (consuming unrotated
    ``shared_x [rows, hidden]`` across all ``0..rows-1``) so it overlaps with
    routed experts in wave 1 instead of straggling on the tail, while routed
    experts execute on ``grid.y == 1..num_unique[0]``.

    Returns ``(h_grouped [P, inter], shared_h [rows, shared_inter])``, where
    ``shared_h`` matches ``shared_x.dtype`` with plain FP32 SwiGLU (no
    ``out_h32`` rotation).
    """

    op = "moe_staged_nax_gate_up_glu_shared"
    rm, b, gs, tk, ni, cmr, rows, hidden, pairs, target_out, is_lut4 = _validate_gate_up_routed(
        op,
        x_rot,
        gu_w,
        gu_scales,
        gu_biases,
        unique_experts,
        pair_offsets,
        pair_indices,
        num_unique,
        top_k=top_k,
        inter=inter,
        mode=mode,
        bits=bits,
        group_size=group_size,
        out_h32=out_h32,
        out_h32_signs=out_h32_signs,
        column_max_rows=column_max_rows,
        out_dtype=out_dtype,
    )
    sb = int(shared_bits)
    sg = int(shared_group)
    if not _valid_shared_packing(sb, sg):
        raise ValueError(f"{op}: unsupported shared packing affine {sb}b/g{sg} (expected 4/8b, g32/64)")
    if shared_x.ndim != 2 or tuple(shared_x.shape) != (rows, hidden) or shared_x.dtype not in SUPPORTED_DTYPES:
        raise ValueError(
            f"{op}: shared_x must be {(rows, hidden)} float16/bfloat16, "
            f"got {tuple(shared_x.shape)} {shared_x.dtype}"
        )
    if shared_gu_w.ndim != 2 or int(shared_gu_w.shape[0]) <= 0 or (int(shared_gu_w.shape[0]) % 2) != 0:
        raise ValueError(
            f"{op}: shared_gu_w must be 2D [2*shared_inter, packed_k] uint32, "
            f"got {tuple(shared_gu_w.shape)} {shared_gu_w.dtype}"
        )
    si = int(shared_gu_w.shape[0]) // 2 if shared_inter is None else int(shared_inter)
    if si <= 0 or (si % MOE_BN) != 0:
        raise ValueError(f"{op}: shared_inter must be a positive multiple of 64, got {si}")
    s_packed_k = (hidden * sb) // 32
    s_num_groups = hidden // sg
    if (
        int(shared_gu_w.shape[1]) != s_packed_k
        or int(shared_gu_w.shape[0]) != 2 * si
        or shared_gu_w.dtype != mx.uint32
    ):
        raise ValueError(
            f"{op}: shared_gu_w must be [{2 * si}, {s_packed_k}] uint32, "
            f"got {tuple(shared_gu_w.shape)} {shared_gu_w.dtype}"
        )
    if (
        shared_gu_scales.ndim != 2
        or tuple(shared_gu_scales.shape) != (2 * si, s_num_groups)
        or shared_gu_scales.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"{op}: shared_gu_scales must be {(2 * si, s_num_groups)} float16/bfloat16, "
            f"got {tuple(shared_gu_scales.shape)} {shared_gu_scales.dtype}"
        )
    if (
        shared_gu_biases is None
        or shared_gu_biases.ndim != 2
        or tuple(shared_gu_biases.shape) != (2 * si, s_num_groups)
        or shared_gu_biases.dtype != shared_gu_scales.dtype
    ):
        got = (
            "None"
            if shared_gu_biases is None
            else f"{tuple(shared_gu_biases.shape)} {shared_gu_biases.dtype}"
        )
        raise ValueError(
            f"{op}: shared_gu_biases must be {(2 * si, s_num_groups)} {shared_gu_scales.dtype}, "
            f"got {got}"
        )

    _require_gpu(op)

    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    has_signs = bool(out_h32 and out_h32_signs is not None)
    kern = _gate_up_glu_shared_kernel(
        rows,
        hidden,
        ni,
        tk,
        rm,
        b,
        gs,
        si,
        sb,
        sg,
        x_rot.dtype,
        gu_scales.dtype,
        target_out,
        shared_x.dtype,
        shared_gu_scales.dtype,
        bool(out_h32),
        has_signs,
        cmr,
        use_st,
    )
    inputs: list[mx.array] = [x_rot, gu_w, gu_scales]
    if not is_lut4:
        assert gu_biases is not None
        inputs.append(gu_biases)
    inputs.extend([unique_experts, pair_offsets, pair_indices, num_unique])
    if has_signs:
        assert out_h32_signs is not None
        inputs.append(out_h32_signs)
    inputs.extend([shared_x, shared_gu_w, shared_gu_scales, shared_gu_biases])
    col_tiles = max(ni, si) // MOE_BN
    out, shared_h = kern(
        inputs=inputs,
        grid=(col_tiles * MOE_THREADS, pairs + 1, 1),
        threadgroup=(MOE_THREADS, 1, 1),
        output_shapes=[(pairs, ni), (rows, si)],
        output_dtypes=[target_out, shared_x.dtype],
    )
    return out, shared_h


# ---------------------------------------------------------------------------
# 3. Hybrid Staged NAX Down Projection Kernel (half NAX & inline W8A8 INT8 NAX)
# ---------------------------------------------------------------------------


def _down_sources(
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    h_dtype: Any,
    scale_dtype: Any,
    out_dtype: Any,
    score_dtype: Any,
    *,
    accumulate: str,
    use_int8_nax: bool,
    column_max_rows: int,
    stream_hint: bool,
) -> tuple[str, str]:
    is_lut4 = mode == "lut4_lm"
    is_atomic = accumulate == "atomic"
    h_t = _metal_type(h_dtype)
    sc_t = _metal_type(scale_dtype)
    # Atomic kernel always writes float32 buffer; caller casts if out_dtype != float32.
    kern_out_t = "float" if is_atomic else _metal_type(out_dtype)
    score_t = _metal_type(score_dtype)
    packed_k = (inter * bits) // 32
    num_groups = inter // group_size
    k_mult_128 = (inter % 128) == 0
    g_shift = 5 if group_size == 32 else 6

    bias_param_decl = "" if is_lut4 else f", const device {sc_t}* dn_biases"
    bias_param_call = "" if is_lut4 else ", dn_biases"
    score_param_decl = f", const device {score_t}* route_scores" if is_atomic else ""
    score_param_call = ", route_scores" if is_atomic else ""

    # Branch 1 (cnt <= column_max_rows): coalesced 4 lanes/col 1x-dequant SIMD dot.
    if bits == 4:
        if k_mult_128:
            col_load_w = (
                "const uint4 wp = mtplx_stream_load("
                "reinterpret_cast<const device uint4*>(dn_w + exp_w_off + col * uint64_t(PACKED_K) + uint64_t(k >> 3u)));"
            )
            col_guard_open = ""
            col_guard_close = ""
        else:
            col_load_w = (
                "const device uint4* wptr = reinterpret_cast<const device uint4*>("
                "dn_w + exp_w_off + col * uint64_t(PACKED_K) + uint64_t(k >> 3u));\n"
                "      const uint4 wp = (k0 + 128u <= INTER) ? mtplx_stream_load(wptr) : *wptr;"
            )
            col_guard_open = "if (k < INTER) {"
            col_guard_close = "}"
        if is_lut4:
            col_xsum_1r = ""
            col_xsum_2r = ""
            col_dot_1r = """
      const float sc = float(dn_scales[exp_s_off + col * uint64_t(NUM_GROUPS) + uint64_t(grp)]);
      acc[p] = fma(sc, mtplx_dot_lm4_32_1r(wp, x0), acc[p]);"""
            col_dot_2r = """
      const float sc = float(dn_scales[exp_s_off + col * uint64_t(NUM_GROUPS) + uint64_t(grp)]);
      const float2 d = mtplx_dot_lm4_32_2r(wp, x0, x1);
      acc0[p] = fma(sc, d.x, acc0[p]);
      acc1[p] = fma(sc, d.y, acc1[p]);"""
        else:
            col_xsum_1r = "const float xs0 = mtplx_sum_x32_vec4(x0);"
            col_xsum_2r = (
                "const float xs0 = mtplx_sum_x32_vec4(x0);\n"
                "    const float xs1 = mtplx_sum_x32_vec4(x1);"
            )
            col_dot_1r = """
      const uint64_t soff = exp_s_off + col * uint64_t(NUM_GROUPS) + uint64_t(grp);
      acc[p] = fma(float(dn_scales[soff]), mtplx_dot_aff4_32_1r(wp, x0), fma(float(dn_biases[soff]), xs0, acc[p]));"""
            col_dot_2r = """
      const uint64_t soff = exp_s_off + col * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const float sc = float(dn_scales[soff]);
      const float bi = float(dn_biases[soff]);
      const float2 d = mtplx_dot_aff4_32_2r(wp, x0, x1);
      acc0[p] = fma(sc, d.x, fma(bi, xs0, acc0[p]));
      acc1[p] = fma(sc, d.y, fma(bi, xs1, acc1[p]));"""
    else:
        # 8-bit affine: 32 bytes (2 x uint4) per lane; 4 lanes = 128 contiguous bytes (2 full cache lines).
        # Even for k0 + 64 <= INTER (2 lanes), 2 x 32 B = 64 B = 1 exact full cache line!
        col_load_w = (
            "const device uint4* wptr = reinterpret_cast<const device uint4*>("
            "dn_w + exp_w_off + col * uint64_t(PACKED_K) + uint64_t(k >> 2u));\n"
            "      const uint4 wp0 = mtplx_stream_load(wptr);\n"
            "      const uint4 wp1 = mtplx_stream_load(wptr + 1u);"
        )
        col_guard_open = "" if k_mult_128 else "if (k < INTER) {"
        col_guard_close = "" if k_mult_128 else "}"
        col_xsum_1r = "const float xs0 = mtplx_sum_x32_vec4(x0);"
        col_xsum_2r = (
            "const float xs0 = mtplx_sum_x32_vec4(x0);\n"
            "    const float xs1 = mtplx_sum_x32_vec4(x1);"
        )
        col_dot_1r = """
      const uint64_t soff = exp_s_off + col * uint64_t(NUM_GROUPS) + uint64_t(grp);
      acc[p] = fma(float(dn_scales[soff]), mtplx_dot_aff8_32_1r(wp0, wp1, x0), fma(float(dn_biases[soff]), xs0, acc[p]));"""
        col_dot_2r = """
      const uint64_t soff = exp_s_off + col * uint64_t(NUM_GROUPS) + uint64_t(grp);
      const float sc = float(dn_scales[soff]);
      const float bi = float(dn_biases[soff]);
      const float2 d = mtplx_dot_aff8_32_2r(wp0, wp1, x0, x1);
      acc0[p] = fma(sc, d.x, fma(bi, xs0, acc0[p]));
      acc1[p] = fma(sc, d.y, fma(bi, xs1, acc1[p]));"""

    if is_atomic:
        col_store_1r = """
  if (lane_sub == 0u) {
    const uint32_t row0 = p_idx0 / TOP_K;
    const float w_sc0 = float(route_scores[p_idx0]);
    const uint64_t row_off0 = uint64_t(row0) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_float*>(&out[row_off0 + uint64_t(col)]),
          w_sc0 * acc[p],
          memory_order_relaxed);
    }
  }"""
        col_store_2r = """
  if (lane_sub == 0u) {
    const uint32_t row0 = p_idx0 / TOP_K;
    const uint32_t row1 = p_idx1 / TOP_K;
    const float w_sc0 = float(route_scores[p_idx0]);
    const float w_sc1 = float(route_scores[p_idx1]);
    const uint64_t row_off0 = uint64_t(row0) * uint64_t(HIDDEN);
    const uint64_t row_off1 = uint64_t(row1) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_float*>(&out[row_off0 + uint64_t(col)]),
          w_sc0 * acc0[p],
          memory_order_relaxed);
      atomic_fetch_add_explicit(
          reinterpret_cast<device atomic_float*>(&out[row_off1 + uint64_t(col)]),
          w_sc1 * acc1[p],
          memory_order_relaxed);
    }
  }"""
        tg_scores_field = "  float scores[16];"
        tg_scores_init = "    tg.scores[tid] = float(route_scores[p]);"
        nax_write_val = """
        const uint32_t p = tg.pair_idx[lr];
        const uint32_t row = p / TOP_K;
        atomic_fetch_add_explicit(
            reinterpret_cast<device atomic_float*>(&out[uint64_t(row) * uint64_t(HIDDEN) + uint64_t(col)]),
            tg.scores[lr] * val,
            memory_order_relaxed);"""
    else:
        col_store_1r = f"""
  if (lane_sub == 0u) {{
    const uint64_t po0 = uint64_t(p_idx0) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      out[po0 + uint64_t(col)] = {kern_out_t}(acc[p]);
    }}
  }}"""
        col_store_2r = f"""
  if (lane_sub == 0u) {{
    const uint64_t po0 = uint64_t(p_idx0) * uint64_t(HIDDEN);
    const uint64_t po1 = uint64_t(p_idx1) * uint64_t(HIDDEN);
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t col = sg_col_base + p * 8u + lane_col;
      out[po0 + uint64_t(col)] = {kern_out_t}(acc0[p]);
      out[po1 + uint64_t(col)] = {kern_out_t}(acc1[p]);
    }}
  }}"""
        tg_scores_field = ""
        tg_scores_init = ""
        nax_write_val = f"""
        out[uint64_t(tg.pair_idx[lr]) * uint64_t(HIDDEN) + uint64_t(col)] = {kern_out_t}(val);"""

    expected_tg_bytes = tg_memory_bytes(
        "down", metal4=True, accumulate=accumulate, use_int8_nax=use_int8_nax
    )

    if use_int8_nax:
        # Inline per-row-per-group g64 symmetric INT8 activation quant + int8 x int8 -> int32 NAX matmul2d(R, 32, 64).
        nax_block = f"""
struct TgDownNax {{
  int8_t xq[2][16 * 64];
  int8_t wq[2][32 * 64];
  float sw[2][32];
  float off[2][32];
  float sa[2][16];
  float sum_x[2][16];
  uint32_t pair_idx[16];
{tg_scores_field}
}};
static_assert(sizeof(TgDownNax) == {expected_tg_bytes}u, "TgDownNax byte layout drift");
static_assert(sizeof(TgDownNax) <= 18432u, "TgDownNax exceeds 18 KiB");

template <uint32_t R>
inline void mtplx_quant_h_g64(
    const device {h_t}* h_grouped,
    threadgroup TgDownNax& tg,
    uint32_t buf,
    uint32_t k0,
    uint32_t beg_pos,
    uint32_t rcnt,
    uint sg,
    uint lane) {{
  for (uint32_t r = sg; r < R; r += 2u) {{
    threadgroup char2* xq2 = reinterpret_cast<threadgroup char2*>(&tg.xq[buf][r * 64u]);
    if (r < rcnt) {{
      const float2 hv = mtplx_load_float2(
          h_grouped + uint64_t(beg_pos + r) * uint64_t(INTER) + uint64_t(k0 + lane * 2u));
      const bool lbad = !mtplx_is_finite_f32(hv.x) || !mtplx_is_finite_f32(hv.y);
      const float lmax = lbad ? 0.0f : max(fabs(hv.x), fabs(hv.y));
      const float gmax = simd_max(lmax);
      const bool any_bad = simd_any(lbad);
      const float sc = any_bad ? mtplx_quiet_nan_f32() : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
      const float inv = (any_bad || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);
      int8_t q0 = int8_t(0);
      int8_t q1 = int8_t(0);
      if (inv > 0.0f) {{
        q0 = int8_t(clamp(rint(hv.x * inv), -127.0f, 127.0f));
        q1 = int8_t(clamp(rint(hv.y * inv), -127.0f, 127.0f));
      }}
      xq2[lane] = char2(q0, q1);
      const float rsum = any_bad ? 0.0f : simd_sum(hv.x + hv.y);
      if (lane == 0u) {{
        tg.sa[buf][r] = sc;
        tg.sum_x[buf][r] = rsum;
      }}
    }} else {{
      xq2[lane] = char2(0, 0);
      if (lane == 0u) {{
        tg.sa[buf][r] = 0.0f;
        tg.sum_x[buf][r] = 0.0f;
      }}
    }}
  }}
}}

template <uint32_t R>
inline void mtplx_run_down_nax(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl},
    const device uint32_t* pair_indices{score_param_decl},
    device {kern_out_t}* out,
    threadgroup TgDownNax& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t beg,
    uint32_t r_off,
    uint32_t rcnt,
    uint tid,
    uint sg,
    uint lane) {{
  const uint32_t beg_pos = beg + r_off;
  if (tid < rcnt) {{
    const uint32_t p = pair_indices[beg_pos + tid];
    tg.pair_idx[tid] = p;
{tg_scores_init}
  }}
  mtplx_quant_h_g64<R>(h_grouped, tg, 0u, 0u, beg_pos, rcnt, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 32, 64, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup int8_t, extents<int, 64, int(R)>, tensor_inline>(
      &tg.xq[0][0], extents<int, 64, int(R)>());
  auto tA1 = tensor<threadgroup int8_t, extents<int, 64, int(R)>, tensor_inline>(
      &tg.xq[1][0], extents<int, 64, int(R)>());
  auto tB = tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline>(
      &tg.wq[sg][0], extents<int, 64, 32>());
  auto ct = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();

  float acc[32];
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < 32u; ++i) {{
    acc[i] = 0.0f;
  }}

  const uint32_t lane_grp = lane >> 2u;
  const uint32_t lane_vec = lane & 3u;
  const uint64_t lane_col_s = exp_s_off + uint64_t(sg_col_base + lane) * uint64_t(NUM_GROUPS);

  for (uint32_t k0 = 0u; k0 < INTER; k0 += 64u) {{
    const uint32_t b = (k0 >> 6u) & 1u;
    const uint32_t g = k0 >> 6u;
    const uint32_t k_next = k0 + 64u;
    const bool has_next = k_next < INTER;

    // 4 adjacent lanes x 16 B = 64 contiguous bytes = 1 exact full cache line.
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint32_t rl = p * 8u + lane_grp;
      const uint64_t col = uint64_t(sg_col_base + rl);
      const device uint4* wp = reinterpret_cast<const device uint4*>(
          dn_w + exp_w_off + col * uint64_t(PACKED_K) + uint64_t(k0 >> 2u)) + lane_vec;
      const uint4 raw = mtplx_stream_load(wp);
      *reinterpret_cast<threadgroup uint4*>(&tg.wq[sg][rl * 64u + lane_vec * 16u]) =
          raw ^ uint4(0x80808080u);
    }}
    const float swv = float(dn_scales[lane_col_s + uint64_t(g)]);
    const float bwv = float(dn_biases[lane_col_s + uint64_t(g)]);
    tg.sw[sg][lane] = swv;
    tg.off[sg][lane] = fma(128.0f, swv, bwv);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (b == 0u) {{
      mm.run(tA0, tB, ct);
    }} else {{
      mm.run(tA1, tB, ct);
    }}

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
      if (ct.is_valid_element(i) && i < 32u) {{
        const auto coord = ct.get_multidimensional_index(i);
        const uint32_t ln = uint32_t(coord[0]);
        const uint32_t lm = uint32_t(coord[1]);
        const float sav = tg.sa[b][lm];
        if (mtplx_is_nan_f32(sav)) {{
          acc[i] = sav;
        }} else {{
          acc[i] = fma(
              sav * tg.sw[sg][ln],
              float(ct[i]),
              fma(tg.sum_x[b][lm], tg.off[sg][ln], acc[i]));
        }}
      }}
    }}
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (has_next) {{
      mtplx_quant_h_g64<R>(h_grouped, tg, b ^ 1u, k_next, beg_pos, rcnt, sg, lane);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < ct.get_capacity(); ++i) {{
    if (ct.is_valid_element(i) && i < 32u) {{
      const auto coord = ct.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        const uint32_t col = sg_col_base + lc;
        const float val = acc[i];
        {nax_write_val}
      }}
    }}
  }}
}}"""
    else:
        # Staged half (or native bfloat for BF16 8b affine) NAX matmul2d(R, 32, 32)
        # with double-buffered x and w + register prefetch.
        dn_stage_bf16 = (not is_lut4) and bits == 8 and h_dtype == mx.bfloat16
        dn_stage_t = "bfloat" if dn_stage_bf16 else "half"
        if is_lut4:
            w_decl = "uint4 w_cur; half sc_cur;"
            w_bptr = ""
            w_fetch = """
      w_cur = *reinterpret_cast<const device uint4*>(w_row + ({kexpr} >> 3u));
      sc_cur = half(float(s_row[{kexpr} >> {g_shift}u]));"""
            w_unpack = "mtplx_unpack_lm4_32_half(w_cur, sc_cur, &tg.w[sg][{buf}][lane * 32u]);"
        elif bits == 4:
            w_decl = "uint4 w_cur; half sc_cur; half bi_cur;"
            w_bptr = f"const device {sc_t}* b_row = dn_biases + exp_s_off + col_l * uint64_t(NUM_GROUPS);"
            w_fetch = """
      const uint32_t gf = {kexpr} >> {g_shift}u;
      w_cur = *reinterpret_cast<const device uint4*>(w_row + ({kexpr} >> 3u));
      sc_cur = half(float(s_row[gf]));
      bi_cur = half(float(b_row[gf]));"""
            w_unpack = "mtplx_unpack_aff4_32_half(w_cur, sc_cur, bi_cur, &tg.w[sg][{buf}][lane * 32u]);"
        elif dn_stage_bf16:
            w_decl = "uint4 w_cur0; uint4 w_cur1; float sc_cur; float bi_cur;"
            w_bptr = f"const device {sc_t}* b_row = dn_biases + exp_s_off + col_l * uint64_t(NUM_GROUPS);"
            w_fetch = """
      const uint32_t gf = {kexpr} >> {g_shift}u;
      const device uint4* wf = reinterpret_cast<const device uint4*>(w_row + ({kexpr} >> 2u));
      w_cur0 = wf[0];
      w_cur1 = wf[1];
      sc_cur = float(s_row[gf]);
      bi_cur = float(b_row[gf]);"""
            w_unpack = "mtplx_unpack_aff8_32_bfloat(w_cur0, w_cur1, sc_cur, bi_cur, &tg.w[sg][{buf}][lane * 32u]);"
        else:
            w_decl = "uint4 w_cur0; uint4 w_cur1; half sc_cur; half bi_cur;"
            w_bptr = f"const device {sc_t}* b_row = dn_biases + exp_s_off + col_l * uint64_t(NUM_GROUPS);"
            w_fetch = """
      const uint32_t gf = {kexpr} >> {g_shift}u;
      const device uint4* wf = reinterpret_cast<const device uint4*>(w_row + ({kexpr} >> 2u));
      w_cur0 = wf[0];
      w_cur1 = wf[1];
      sc_cur = half(float(s_row[gf]));
      bi_cur = half(float(b_row[gf]));"""
            w_unpack = "mtplx_unpack_aff8_32_half(w_cur0, w_cur1, sc_cur, bi_cur, &tg.w[sg][{buf}][lane * 32u]);"

        dn_stage_h_stmt = (
            """threadgroup uint2* xd = reinterpret_cast<threadgroup uint2*>(&tg.x[buf][idx]);
    if (xr < rcnt) {
      *xd = *reinterpret_cast<const device uint2*>(
          h_grouped + uint64_t(beg_pos + xr) * uint64_t(INTER) + uint64_t(k0 + xc));
    } else {
      *xd = uint2(0u);
    }"""
            if dn_stage_bf16
            else """threadgroup half4* xd = reinterpret_cast<threadgroup half4*>(&tg.x[buf][idx]);
    if (xr < rcnt) {
      *xd = mtplx_load_half4(h_grouped + uint64_t(beg_pos + xr) * uint64_t(INTER) + uint64_t(k0 + xc));
    } else {
      *xd = half4(0.0h);
    }"""
        )

        nax_block = f"""
struct alignas(16) TgDownNax {{
  {dn_stage_t} x[2][16 * 32];
  {dn_stage_t} w[2][2][32 * 32];
  uint32_t pair_idx[16];
{tg_scores_field}
}};
static_assert(sizeof(TgDownNax) == {expected_tg_bytes}u, "TgDownNax byte layout drift");
static_assert(sizeof(TgDownNax) <= 18432u, "TgDownNax exceeds 18 KiB");

template <uint32_t R>
inline void mtplx_stage_h_down(
    const device {h_t}* h_grouped,
    threadgroup TgDownNax& tg,
    uint32_t buf,
    uint32_t k0,
    uint32_t beg_pos,
    uint32_t rcnt,
    uint tid) {{
  #pragma clang loop unroll(full)
  for (uint32_t idx = tid * 4u; idx < R * 32u; idx += 256u) {{
    const uint32_t xr = idx >> 5u;
    const uint32_t xc = idx & 31u;
    {dn_stage_h_stmt}
  }}
}}

template <uint32_t R>
inline void mtplx_run_down_nax(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl},
    const device uint32_t* pair_indices{score_param_decl},
    device {kern_out_t}* out,
    threadgroup TgDownNax& tg,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t beg,
    uint32_t r_off,
    uint32_t rcnt,
    uint tid,
    uint sg,
    uint lane) {{
  const uint32_t beg_pos = beg + r_off;
  if (tid < rcnt) {{
    const uint32_t p = pair_indices[beg_pos + tid];
    tg.pair_idx[tid] = p;
{tg_scores_init}
  }}

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      int(R), 32, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA0 = tensor<threadgroup {dn_stage_t}, extents<int, 32, int(R)>, tensor_inline>(
      &tg.x[0][0], extents<int, 32, int(R)>());
  auto tA1 = tensor<threadgroup {dn_stage_t}, extents<int, 32, int(R)>, tensor_inline>(
      &tg.x[1][0], extents<int, 32, int(R)>());
  auto tB0 = tensor<threadgroup {dn_stage_t}, extents<int, 32, 32>, tensor_inline>(
      &tg.w[sg][0][0], extents<int, 32, 32>());
  auto tB1 = tensor<threadgroup {dn_stage_t}, extents<int, 32, 32>, tensor_inline>(
      &tg.w[sg][1][0], extents<int, 32, 32>());
  auto acc = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      acc[i] = 0.0f;
    }}
  }}

  const uint64_t col_l = uint64_t(sg_col_base + lane);
  const device uint32_t* w_row = dn_w + exp_w_off + col_l * uint64_t(PACKED_K);
  const device {sc_t}* s_row = dn_scales + exp_s_off + col_l * uint64_t(NUM_GROUPS);
  {w_bptr}
  {w_decl}

  mtplx_stage_h_down<R>(h_grouped, tg, 0u, 0u, beg_pos, rcnt, tid);
  {{
    {w_fetch.format(kexpr='0u', g_shift=g_shift)}
    {w_unpack.format(buf='0u')}
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t k0 = 0u; k0 < INTER; k0 += 32u) {{
    const uint32_t b = (k0 >> 5u) & 1u;
    const uint32_t nb = b ^ 1u;
    const uint32_t k_next = k0 + 32u;
    const bool has_next = k_next < INTER;

    if (has_next) {{
      {w_fetch.format(kexpr='k_next', g_shift=g_shift)}
      mtplx_stage_h_down<R>(h_grouped, tg, nb, k_next, beg_pos, rcnt, tid);
    }}

    if (b == 0u) {{
      mm.run(tA0, tB0, acc);
    }} else {{
      mm.run(tA1, tB1, acc);
    }}

    if (has_next) {{
      {w_unpack.format(buf='nb')}
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
  }}

  #pragma clang loop unroll(full)
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {{
    if (acc.is_valid_element(i)) {{
      const auto coord = acc.get_multidimensional_index(i);
      const uint32_t lc = uint32_t(coord[0]);
      const uint32_t lr = uint32_t(coord[1]);
      if (lr < rcnt) {{
        const uint32_t col = sg_col_base + lc;
        const float val = acc[i];
        {nax_write_val}
      }}
    }}
  }}
}}"""

    mode_hdr = _LM4_UNPACK_AND_DOT_HDR if is_lut4 else _AFFINE_UNPACK_AND_DOT_HDR
    topk_decl = f"constant constexpr uint32_t TOP_K = {top_k}u;" if is_atomic else ""
    header = f"""{_METAL_MPP_GUARD}
{_m27.stream_load_metal_header(stream_hint)}
{_COMMON_MATH_HDR}
{mode_hdr}
{_X32_VEC_HDR}

constant constexpr uint32_t HIDDEN = {hidden}u;
constant constexpr uint32_t INTER = {inter}u;
{topk_decl}
constant constexpr uint32_t PACKED_K = {packed_k}u;
constant constexpr uint32_t NUM_GROUPS = {num_groups}u;
#if MTPLX_HAS_METAL4_MPP
constant constexpr uint32_t COLUMN_MAX_ROWS = {column_max_rows}u;
#endif

inline void mtplx_dn_col_1r(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl}{score_param_decl},
    device {kern_out_t}* out,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t pos0,
    uint32_t p_idx0,
    uint lane) {{
  const uint32_t lane_col = lane >> 2u;
  const uint32_t lane_sub = lane & 3u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  const device {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(INTER);
  for (uint32_t k0 = 0u; k0 < INTER; k0 += 128u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{h_t}, 4> x0[8];
    mtplx_load_x32_vec4(hr0 + k, x0);
    {col_xsum_1r}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint64_t col = uint64_t(sg_col_base + p * 8u + lane_col);
      {col_load_w}
      {col_dot_1r}
    }}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < 4u; ++p) {{
    acc[p] = mtplx_reduce4_xor(acc[p]);
  }}
  {col_store_1r}
}}

inline void mtplx_dn_col_2r(
    const device {h_t}* h_grouped,
    const device uint32_t* dn_w,
    const device {sc_t}* dn_scales{bias_param_decl}{score_param_decl},
    device {kern_out_t}* out,
    uint64_t exp_w_off,
    uint64_t exp_s_off,
    uint32_t sg_col_base,
    uint32_t pos0,
    uint32_t pos1,
    uint32_t p_idx0,
    uint32_t p_idx1,
    uint lane) {{
  const uint32_t lane_col = lane >> 2u;
  const uint32_t lane_sub = lane & 3u;
  const uint32_t sub_k = lane_sub * 32u;
  float acc0[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float acc1[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  const device {h_t}* hr0 = h_grouped + uint64_t(pos0) * uint64_t(INTER);
  const device {h_t}* hr1 = h_grouped + uint64_t(pos1) * uint64_t(INTER);
  for (uint32_t k0 = 0u; k0 < INTER; k0 += 128u) {{
    const uint32_t k = k0 + sub_k;
    {col_guard_open}
    const uint32_t grp = k >> {g_shift}u;
    vec<{h_t}, 4> x0[8];
    vec<{h_t}, 4> x1[8];
    mtplx_load_x32_vec4(hr0 + k, x0);
    mtplx_load_x32_vec4(hr1 + k, x1);
    {col_xsum_2r}
    #pragma clang loop unroll(full)
    for (uint32_t p = 0u; p < 4u; ++p) {{
      const uint64_t col = uint64_t(sg_col_base + p * 8u + lane_col);
      {col_load_w}
      {col_dot_2r}
    }}
    {col_guard_close}
  }}
  #pragma clang loop unroll(full)
  for (uint32_t p = 0u; p < 4u; ++p) {{
    acc0[p] = mtplx_reduce4_xor(acc0[p]);
    acc1[p] = mtplx_reduce4_xor(acc1[p]);
  }}
  {col_store_2r}
}}

#if MTPLX_HAS_METAL4_MPP
{nax_block}
#endif
"""

    source = f"""
  const uint32_t group_idx = threadgroup_position_in_grid.y;
  if (group_idx >= num_unique[0]) {{
    return;
  }}
  const uint32_t beg = pair_offsets[group_idx];
  const uint32_t end = pair_offsets[group_idx + 1u];
  const uint32_t cnt = end - beg;
  if (cnt == 0u) {{
    return;
  }}

  const uint tid = thread_position_in_threadgroup.x;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint32_t n_base = threadgroup_position_in_grid.x * {MOE_BN}u;
  const uint32_t sg_col_base = n_base + sg * {MOE_SG_N}u;
  const uint64_t expert_id = uint64_t(unique_experts[group_idx]);
  const uint64_t exp_w_off = expert_id * uint64_t(HIDDEN) * uint64_t(PACKED_K);
  const uint64_t exp_s_off = expert_id * uint64_t(HIDDEN) * uint64_t(NUM_GROUPS);

#if MTPLX_HAS_METAL4_MPP
  threadgroup TgDownNax tg;
  if (cnt <= COLUMN_MAX_ROWS) {{
    if (cnt == 1u) {{
      mtplx_dn_col_1r(
          h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base, beg, pair_indices[beg], lane);
    }} else {{
      for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
        if (rb + 1u < cnt) {{
          mtplx_dn_col_2r(
              h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
              exp_w_off, exp_s_off, sg_col_base,
              beg + rb, beg + rb + 1u,
              pair_indices[beg + rb], pair_indices[beg + rb + 1u], lane);
        }} else {{
          mtplx_dn_col_1r(
              h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
              exp_w_off, exp_s_off, sg_col_base,
              beg + rb, pair_indices[beg + rb], lane);
        }}
      }}
    }}
  }} else if (cnt <= 8u) {{
    mtplx_run_down_nax<8u>(
        h_grouped, dn_w, dn_scales{bias_param_call}, pair_indices{score_param_call}, out,
        tg, exp_w_off, exp_s_off, sg_col_base, beg, 0u, cnt, tid, sg, lane);
  }} else {{
    for (uint32_t r_off = 0u; r_off < cnt; r_off += 16u) {{
      const uint32_t rcnt = min(16u, cnt - r_off);
      mtplx_run_down_nax<16u>(
          h_grouped, dn_w, dn_scales{bias_param_call}, pair_indices{score_param_call}, out,
          tg, exp_w_off, exp_s_off, sg_col_base, beg, r_off, rcnt, tid, sg, lane);
      if (r_off + 16u < cnt) {{
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }}
    }}
  }}
#else
  (void)tid;
  for (uint32_t rb = 0u; rb < cnt; rb += 2u) {{
    if (rb + 1u < cnt) {{
      mtplx_dn_col_2r(
          h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base,
          beg + rb, beg + rb + 1u,
          pair_indices[beg + rb], pair_indices[beg + rb + 1u], lane);
    }} else {{
      mtplx_dn_col_1r(
          h_grouped, dn_w, dn_scales{bias_param_call}{score_param_call}, out,
          exp_w_off, exp_s_off, sg_col_base,
          beg + rb, pair_indices[beg + rb], lane);
    }}
  }}
#endif
"""
    return header, source


def standalone_down_metal(
    hidden: int,
    inter: int,
    top_k: int,
    *,
    mode: str = "lut4_lm",
    bits: int = 4,
    group_size: int = 32,
    h_dtype: Any = mx.bfloat16,
    scale_dtype: Optional[Any] = None,
    out_dtype: Any = mx.bfloat16,
    score_dtype: Any = mx.float32,
    accumulate: str = "grouped_buf",
    use_int8_nax: bool = False,
    column_max_rows: int = 2,
    stream_hint: bool = True,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``moe_staged_nax_down``."""

    if not _valid_down_packing(mode, bits, group_size):
        raise ValueError(f"unsupported down packing: {mode} {bits}b/g{group_size}")
    if accumulate not in SUPPORTED_ACCUMULATE:
        raise ValueError(f"unsupported accumulate={accumulate!r}")
    if use_int8_nax and not (str(mode) == "affine" and int(bits) == 8 and int(group_size) == 64):
        raise ValueError("use_int8_nax=True requires mode='affine', bits=8, group_size=64")
    eff_sc = h_dtype if scale_dtype is None else scale_dtype
    is_lut4 = str(mode) == "lut4_lm"
    is_atomic = accumulate == "atomic"
    hdr, body = _down_sources(
        int(hidden),
        int(inter),
        int(top_k),
        str(mode),
        int(bits),
        int(group_size),
        h_dtype,
        eff_sc,
        out_dtype,
        score_dtype,
        accumulate=accumulate,
        use_int8_nax=bool(use_int8_nax),
        column_max_rows=int(column_max_rows),
        stream_hint=bool(stream_hint),
    )
    h_t = _metal_type(h_dtype)
    sc_t = _metal_type(eff_sc)
    kern_out_t = "float" if is_atomic else _metal_type(out_dtype)
    score_t = _metal_type(score_dtype)
    params = [
        f"    const device {h_t}* h_grouped [[buffer(0)]]",
        "    const device uint32_t* dn_w [[buffer(1)]]",
        f"    const device {sc_t}* dn_scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device {sc_t}* dn_biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint32_t* unique_experts [[buffer({slot})]]",
        f"    const device uint32_t* pair_offsets [[buffer({slot + 1})]]",
        f"    const device uint32_t* pair_indices [[buffer({slot + 2})]]",
        f"    const device uint32_t* num_unique [[buffer({slot + 3})]]",
    ])
    slot += 4
    if is_atomic:
        params.append(f"    const device {score_t}* route_scores [[buffer({slot})]]")
        slot += 1
    params.append(f"    device {kern_out_t}* out [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    return (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({MOE_THREADS})]]\n"
        "void mtplx_moe_staged_nax_dn_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )


@lru_cache(maxsize=128)
def _down_kernel(
    hidden: int,
    inter: int,
    top_k: int,
    mode: str,
    bits: int,
    group_size: int,
    h_dtype: Any,
    scale_dtype: Any,
    kern_out_dtype: Any,
    score_dtype: Any,
    accumulate: str,
    use_int8_nax: bool,
    column_max_rows: int,
    stream_hint: bool,
):
    is_lut4 = mode == "lut4_lm"
    is_atomic = accumulate == "atomic"
    header, source = _down_sources(
        hidden,
        inter,
        top_k,
        mode,
        bits,
        group_size,
        h_dtype,
        scale_dtype,
        kern_out_dtype,
        score_dtype,
        accumulate=accumulate,
        use_int8_nax=use_int8_nax,
        column_max_rows=column_max_rows,
        stream_hint=stream_hint,
    )
    input_names = ["h_grouped", "dn_w", "dn_scales"]
    if not is_lut4:
        input_names.append("dn_biases")
    input_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    if is_atomic:
        input_names.append("route_scores")
    m_tag = "lm4" if is_lut4 else f"aff{bits}"
    q_tag = "_i8" if use_int8_nax else ""
    a_tag = f"_at_{_dtype_tag(score_dtype)}" if is_atomic else "_gb"
    st_tag = "_st" if stream_hint else ""
    name = (
        f"mtplx_moe_snax_dn_{m_tag}_g{group_size}{q_tag}{a_tag}_h{hidden}_i{inter}_k{top_k}"
        f"_{_dtype_tag(h_dtype)}_{_dtype_tag(scale_dtype)}_{_dtype_tag(kern_out_dtype)}"
        f"_cm{column_max_rows}{st_tag}"
    )
    return mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["out"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )


def moe_staged_nax_down(
    h_grouped: mx.array,
    dn_w: mx.array,
    dn_scales: mx.array,
    dn_biases: Optional[mx.array],
    unique_experts: mx.array,
    pair_offsets: mx.array,
    pair_indices: mx.array,
    num_unique: mx.array,
    route_scores: mx.array,
    *,
    rows: int,
    top_k: int,
    hidden: int,
    mode: str,
    bits: int,
    group_size: int,
    out_dtype: Any,
    accumulate: str = "grouped_buf",
    use_int8_nax: bool = False,
    column_max_rows: int = 2,
    stream_hint: Optional[bool] = None,
) -> mx.array:
    """CSR grouped down projection from contiguous ``h_grouped [P, inter]``.

    - ``accumulate == "grouped_buf"``: returns ``[rows, top_k, hidden]`` in
      ``out_dtype`` written at ``pair_indices[pos]``.
    - ``accumulate == "atomic"``: returns ``[rows, hidden]`` weighted sum
      ``sum_k route_scores[row, k] * down[row, k]`` via FP32 relaxed atomics
      (zero extra cast when ``out_dtype == mx.float32``; cast to ``out_dtype``
      otherwise).

    Supports zero-copy ``[:1]`` one-expert views on ``dn_w``, ``dn_scales``,
    and ``dn_biases``.
    """

    rm = str(mode)
    b = int(bits)
    gs = int(group_size)
    m = int(rows)
    tk = int(top_k)
    h = int(hidden)
    acc_mode = str(accumulate)
    cmr = int(column_max_rows)
    i8 = bool(use_int8_nax)

    if cmr < 0:
        raise ValueError(f"moe_staged_nax_down: column_max_rows must be >= 0, got {cmr}")
    if acc_mode not in SUPPORTED_ACCUMULATE:
        raise ValueError(
            f"moe_staged_nax_down: accumulate must be one of {SUPPORTED_ACCUMULATE}, got {acc_mode!r}"
        )
    if not _valid_down_packing(rm, b, gs):
        raise ValueError(
            f"moe_staged_nax_down: unsupported packing mode={rm!r} bits={b} group_size={gs}"
        )
    if i8 and not (rm == "affine" and b == 8 and gs == 64):
        raise ValueError(
            f"moe_staged_nax_down: use_int8_nax=True requires affine 8b/g64, got {rm} {b}b/g{gs}"
        )
    if not (MIN_ROWS <= m <= MAX_ROWS):
        raise ValueError(f"moe_staged_nax_down: rows must be in [{MIN_ROWS}, {MAX_ROWS}], got {m}")
    if not (MIN_TOP_K <= tk <= MAX_TOP_K) or m * tk > MAX_PAIRS:
        raise ValueError(
            f"moe_staged_nax_down: invalid top_k={tk} for rows={m} (max pairs={MAX_PAIRS})"
        )
    if h <= 0 or (h % MOE_BN) != 0:
        raise ValueError(f"moe_staged_nax_down: hidden must be a positive multiple of 64, got {h}")
    if out_dtype not in SUPPORTED_OUT_DTYPES:
        raise ValueError(f"moe_staged_nax_down: unsupported out_dtype {out_dtype!r}")

    pairs = m * tk
    if (
        h_grouped.ndim != 2
        or int(h_grouped.shape[0]) != pairs
        or h_grouped.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"moe_staged_nax_down: h_grouped must be [{pairs}, inter] float16/bfloat16, "
            f"got {tuple(h_grouped.shape)} {h_grouped.dtype}"
        )
    inter = int(h_grouped.shape[1])
    if inter <= 0 or (inter % MOE_BN) != 0:
        raise ValueError(f"moe_staged_nax_down: inter must be a positive multiple of 64, got {inter}")

    packed_k = (inter * b) // 32
    num_groups = inter // gs
    if (
        dn_w.ndim != 3
        or int(dn_w.shape[0]) < 1
        or int(dn_w.shape[1]) != h
        or int(dn_w.shape[2]) != packed_k
        or dn_w.dtype != mx.uint32
    ):
        raise ValueError(
            f"moe_staged_nax_down: dn_w must be [>=1, {h}, {packed_k}] uint32, "
            f"got {tuple(dn_w.shape)} {dn_w.dtype}"
        )
    if (
        dn_scales.ndim != 3
        or int(dn_scales.shape[0]) < 1
        or int(dn_scales.shape[1]) != h
        or int(dn_scales.shape[2]) != num_groups
        or dn_scales.dtype not in SUPPORTED_DTYPES
    ):
        raise ValueError(
            f"moe_staged_nax_down: dn_scales must be [>=1, {h}, {num_groups}] "
            f"float16/bfloat16, got {tuple(dn_scales.shape)} {dn_scales.dtype}"
        )
    is_lut4 = rm == "lut4_lm"
    if is_lut4:
        if dn_biases is not None:
            raise ValueError("moe_staged_nax_down: lut4_lm requires dn_biases=None")
    else:
        if (
            dn_biases is None
            or dn_biases.ndim != 3
            or int(dn_biases.shape[0]) < 1
            or int(dn_biases.shape[1]) != h
            or int(dn_biases.shape[2]) != num_groups
            or dn_biases.dtype != dn_scales.dtype
        ):
            got = "None" if dn_biases is None else f"{tuple(dn_biases.shape)} {dn_biases.dtype}"
            raise ValueError(
                f"moe_staged_nax_down: affine requires dn_biases "
                f"[>=1, {h}, {num_groups}] {dn_scales.dtype}, got {got}"
            )
    if tuple(route_scores.shape) not in ((m, tk), (pairs,)) or route_scores.dtype not in SUPPORTED_SCORE_DTYPES:
        raise ValueError(
            f"moe_staged_nax_down: route_scores must be {(m, tk)} or {(pairs,)} "
            f"float32/float16/bfloat16, got {tuple(route_scores.shape)} {route_scores.dtype}"
        )

    _validate_csr_groups(
        unique_experts, pair_offsets, pair_indices, num_unique, pairs, "moe_staged_nax_down"
    )
    _require_gpu("moe_staged_nax_down")

    is_atomic = acc_mode == "atomic"
    kern_out_dtype = mx.float32 if is_atomic else out_dtype
    eff_score_dtype = route_scores.dtype if is_atomic else mx.float32
    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    kern = _down_kernel(
        h,
        inter,
        tk,
        rm,
        b,
        gs,
        h_grouped.dtype,
        dn_scales.dtype,
        kern_out_dtype,
        eff_score_dtype,
        acc_mode,
        i8,
        cmr,
        use_st,
    )
    inputs: list[mx.array] = [h_grouped, dn_w, dn_scales]
    if not is_lut4:
        assert dn_biases is not None
        inputs.append(dn_biases)
    inputs.extend([unique_experts, pair_offsets, pair_indices, num_unique])
    if is_atomic:
        inputs.append(route_scores.reshape(pairs))

    col_tiles = h // MOE_BN
    if is_atomic:
        (raw,) = kern(
            inputs=inputs,
            grid=(col_tiles * MOE_THREADS, pairs, 1),
            threadgroup=(MOE_THREADS, 1, 1),
            output_shapes=[(m, h)],
            output_dtypes=[mx.float32],
            init_value=0.0,
        )
        return raw if out_dtype == mx.float32 else raw.astype(out_dtype)

    (out,) = kern(
        inputs=inputs,
        grid=(col_tiles * MOE_THREADS, pairs, 1),
        threadgroup=(MOE_THREADS, 1, 1),
        output_shapes=[(m, tk, h)],
        output_dtypes=[out_dtype],
    )
    return out


__all__ = [
    "DEFAULT_MIN_ROWS",
    "ENV_MOE_STAGED_NAX",
    "EXACTNESS_CLASS",
    "FWHT_THREADS",
    "INV_SQRT32_F32",
    "LM4_LUT16_EXACT",
    "LM4_MAG_EXACT",
    "MAX_M1_THREADS",
    "MAX_PAIRS",
    "MAX_ROWS",
    "MAX_TG_BYTES",
    "MAX_TOP_K",
    "MIN_ROWS",
    "MIN_TOP_K",
    "MOE_BN",
    "MOE_SG_N",
    "MOE_THREADS",
    "SUPPORTED_ACCUMULATE",
    "SUPPORTED_DTYPES",
    "SUPPORTED_MODES",
    "SUPPORTED_OUT_DTYPES",
    "SUPPORTED_SCORE_DTYPES",
    "available",
    "enabled",
    "fwht32_prerotate_rows",
    "fwht32_prerotate_rows_ref",
    "moe_staged_nax_down",
    "moe_staged_nax_gate_up_glu",
    "moe_staged_nax_gate_up_glu_shared",
    "serves",
    "serves_shared",
    "standalone_down_metal",
    "standalone_fwht32_metal",
    "standalone_gate_up_glu_metal",
    "standalone_gate_up_glu_shared_metal",
    "tg_memory_bytes",
]
