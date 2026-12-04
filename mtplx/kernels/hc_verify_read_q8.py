# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-row (M=2..15) 8-bit affine hyper-connection verify read kernels.

During speculative-decoding verification on ``Qwen/Qwen4-35B-A3B``
(``hc=4, hidden=2048, lowrank=256``) and ``Flash-Next``
(``hc=4, hidden=2560, lowrank=320``), every ``GatedResidual`` verify read
streams unquantized BF16 mixer weights (``down``, ``inject``, ``up``) from DRAM
— ~685 MB per 4-token verify round on Qwen4-35B (81 modules) and ~1.06 GB on
Flash-Next.

This module packs ``[down; inject]`` and ``up`` to 8-bit affine
(``group_size=64``, ``bits=8``) at prepare time — matching the exact packing
layout of :mod:`mtplx.kernels.hyper_connection_v3` while leaving the original
BF16 module weights untouched for prefill — and executes the multi-row verify
read in three pure-Metal dispatches that trace cleanly inside ``mx.compile``
and ``qwen4.verify`` native replay:

1. **Kernel 1 (``norm`` + optional pending residual write):** 1 threadgroup per
   ``(row, stream)``, fuses ``stream = hyper + block_out * pending_inject``
   (when pending) with grouped RMSNorm ``normed [M, HC*D]``.
2. **Kernel 2 (``down_inject_q8``):** multi-row 8-bit affine GEMV reading
   packed ``w1_q/s/b`` (``[R+HC, HC*D]`` or ``[R, HC*D]`` for final mixers)
   ONCE for all ``M`` rows in registers (``acc[M]`` per output row), fusing
   ``silu(v / hc)`` on ``0..R-1`` and ``2 * sigmoid(v / hc)`` on
   ``R..R+HC-1``.
3. **Kernel 3 (``up_mix_q8``):** stream-parallel multi-row 8-bit affine GEMV
   (``HC`` simdgroups per threadgroup, one stream per simdgroup) reading packed
   ``w2_q/s/b`` (``[HC*D, R]``) ONCE for all ``M`` rows, applying ``sigmoid``,
   multiplying by ``normed``, and reducing the mean across ``HC`` streams into
   ``mixed [M, D]``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx
import numpy as np

MIN_ROWS = 2
MAX_ROWS = 15
GROUP_SIZE = 64
BITS = 8
SUPPORTED_HC = (2, 4, 8)
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_NORM_THREADS = 256
_DOWN_SG_PER_TG = 4  # 128 threads/TG (<= 256 for G14/M1-M5 compatibility)

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

# ---------------------------------------------------------------------------
# Kernel 1: Grouped RMSNorm + optional fused pending residual write
# ---------------------------------------------------------------------------
# One threadgroup (256 threads) per (row, stream). For D <= 8192 (all standard
# hidden dims: 2048, 2560, 4096, 5120, 8192), stream values stay in registers
# between sum-of-squares reduction and normalization (single DRAM read pass).
_NORM_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / HC;
    const uint stream = slot % HC;
    const size_t base = (size_t)row * HCD + (size_t)stream * D;

    threadgroup float partial[8];
    threadgroup float inv_rms_tg;

    float sum_sq = 0.0f;
#if HC_NORM_PENDING
    const T inj = inject_in[(size_t)row * HC + stream];
#endif

#if HC_NORM_REG_CACHE
    constexpr uint CHUNKS = (D + 1023u) / 1024u;
    vec<T, 4> vals[CHUNKS];
    for (uint c = 0u; c < CHUNKS; ++c) {
        const uint e = (tid + c * 256u) * 4u;
        if (e < (uint)D) {
            vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(x + base + e);
#if HC_NORM_PENDING
            const vec<T, 4> b = *reinterpret_cast<const device vec<T, 4>*>(block_out + (size_t)row * D + e);
            for (int i = 0; i < 4; ++i) {
                const T prod = b[i] * inj;
                v[i] = v[i] + prod;
            }
            *reinterpret_cast<device vec<T, 4>*>(written + base + e) = v;
#endif
            vals[c] = v;
            const float4 fv = float4(v);
            sum_sq += dot(fv, fv);
        }
    }
#else
    for (uint e = tid * 4u; e < (uint)D; e += 1024u) {
        vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(x + base + e);
#if HC_NORM_PENDING
        const vec<T, 4> b = *reinterpret_cast<const device vec<T, 4>*>(block_out + (size_t)row * D + e);
        for (int i = 0; i < 4; ++i) {
            const T prod = b[i] * inj;
            v[i] = v[i] + prod;
        }
        *reinterpret_cast<device vec<T, 4>*>(written + base + e) = v;
#endif
        const float4 fv = float4(v);
        sum_sq += dot(fv, fv);
    }
#endif

    const float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) {
        partial[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum(lane < 8u ? partial[lane] : 0.0f);
        if (lane == 0u) {
            inv_rms_tg = metal::precise::rsqrt(
                metal::precise::divide(tot, float(D)) + NORM_EPS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_rms_tg;

#if HC_NORM_REG_CACHE
    for (uint c = 0u; c < CHUNKS; ++c) {
        const uint e = (tid + c * 256u) * 4u;
        if (e < (uint)D) {
            const vec<T, 4> gw = *reinterpret_cast<const device vec<T, 4>*>(gamma + (size_t)stream * D + e);
            const vec<T, 4> v = vals[c];
            vec<T, 4> outv;
            for (int i = 0; i < 4; ++i) {
                outv[i] = static_cast<T>(float(v[i]) * inv) * gw[i];
            }
            *reinterpret_cast<device vec<T, 4>*>(normed + base + e) = outv;
        }
    }
#else
    for (uint e = tid * 4u; e < (uint)D; e += 1024u) {
#if HC_NORM_PENDING
        const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(written + base + e);
#else
        const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(x + base + e);
#endif
        const vec<T, 4> gw = *reinterpret_cast<const device vec<T, 4>*>(gamma + (size_t)stream * D + e);
        vec<T, 4> outv;
        for (int i = 0; i < 4; ++i) {
            outv[i] = static_cast<T>(float(v[i]) * inv) * gw[i];
        }
        *reinterpret_cast<device vec<T, 4>*>(normed + base + e) = outv;
    }
#endif
"""

# ---------------------------------------------------------------------------
# Kernel 2: Multi-row 8-bit affine Down + Inject GEMV
# ---------------------------------------------------------------------------
# One threadgroup (4 simdgroups = 128 threads) per output row n in 0..N_TOTAL-1.
# Each 4-lane quad owns one 64-element quantization group (16 bytes = uint4 per
# lane -> 32 lanes read 512 contiguous bytes = 4 full 128B cache lines per step;
# 4 simdgroups step by 32 groups = 2048 elements). Each weight block is loaded
# ONCE from DRAM, dequantized via fma(q, s, b), and dotted against all M rows
# of normed (using 128-bit uint4 loads) into register accumulators acc[ROWS].
# For M <= 4, 2x group pipelining issues back-to-back weight loads to overlap
# DRAM latency with the M-row dot loop.
_DOWN_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row = (int)threadgroup_position_in_grid.x;
    if (row >= N_TOTAL) return;

    const uint q = lane & 3u;
    const int g_in_sg = (int)(lane >> 2);
    constexpr int STEP_G = SG_PER_TG * 8;

    float acc[ROWS];
    for (int m = 0; m < ROWS; ++m) {
        acc[m] = 0.0f;
    }

    const device uint32_t* wq_row = w1_q + (size_t)row * (K / 4);
    const device T* ws_row = w1_s + (size_t)row * NG;
    const device T* wb_row = w1_b + (size_t)row * NG;

    int g = (int)sg * 8 + g_in_sg;
#if HC_DOWN_UNROLL2
    for (; g + STEP_G < NG; g += STEP_G * 2) {
        const int g1 = g + STEP_G;
        const uint4 wq0 = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
        const float ws0 = float(ws_row[g]);
        const float wb0 = float(wb_row[g]);
        const uint4 wq1 = *reinterpret_cast<const device uint4*>(wq_row + g1 * 16 + q * 4);
        const float ws1 = float(ws_row[g1]);
        const float wb1 = float(wb_row[g1]);

        {
            const float4 w0 = fma(float4(as_type<uchar4>(wq0.x)), ws0, wb0);
            const float4 w1 = fma(float4(as_type<uchar4>(wq0.y)), ws0, wb0);
            const float4 w2 = fma(float4(as_type<uchar4>(wq0.z)), ws0, wb0);
            const float4 w3 = fma(float4(as_type<uchar4>(wq0.w)), ws0, wb0);
            const int x_off = g * 64 + (int)q * 16;
            for (int m = 0; m < ROWS; ++m) {
                const device uint4* xp = reinterpret_cast<const device uint4*>(normed + (size_t)m * K + x_off);
                const uint4 r0 = xp[0];
                const uint4 r1 = xp[1];
                acc[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                        + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)))
                        + dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                        + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
            }
        }
        {
            const float4 w0 = fma(float4(as_type<uchar4>(wq1.x)), ws1, wb1);
            const float4 w1 = fma(float4(as_type<uchar4>(wq1.y)), ws1, wb1);
            const float4 w2 = fma(float4(as_type<uchar4>(wq1.z)), ws1, wb1);
            const float4 w3 = fma(float4(as_type<uchar4>(wq1.w)), ws1, wb1);
            const int x_off = g1 * 64 + (int)q * 16;
            for (int m = 0; m < ROWS; ++m) {
                const device uint4* xp = reinterpret_cast<const device uint4*>(normed + (size_t)m * K + x_off);
                const uint4 r0 = xp[0];
                const uint4 r1 = xp[1];
                acc[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                        + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)))
                        + dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                        + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
            }
        }
    }
#endif
    for (; g < NG; g += STEP_G) {
        const uint4 wq = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
        const float ws = float(ws_row[g]);
        const float wb = float(wb_row[g]);
        const float4 w0 = fma(float4(as_type<uchar4>(wq.x)), ws, wb);
        const float4 w1 = fma(float4(as_type<uchar4>(wq.y)), ws, wb);
        const float4 w2 = fma(float4(as_type<uchar4>(wq.z)), ws, wb);
        const float4 w3 = fma(float4(as_type<uchar4>(wq.w)), ws, wb);
        const int x_off = g * 64 + (int)q * 16;
        for (int m = 0; m < ROWS; ++m) {
            const device uint4* xp = reinterpret_cast<const device uint4*>(normed + (size_t)m * K + x_off);
            const uint4 r0 = xp[0];
            const uint4 r1 = xp[1];
            acc[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                    + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)))
                    + dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                    + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
        }
    }

    threadgroup float tg_red[SG_PER_TG][ROWS];
    for (int m = 0; m < ROWS; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) {
            tg_red[sg][m] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < (uint)ROWS) {
        const int m = (int)lane;
        float tot = 0.0f;
        for (int s = 0; s < SG_PER_TG; ++s) {
            tot += tg_red[s][m];
        }
        const float v = tot * INV_HC;
#if HC_HAS_INJECT
        if (row < LOWRANK) {
            small_out[(size_t)m * LOWRANK + row] = static_cast<T>(v / (1.0f + metal::exp(-v)));
        } else {
            inject_out[(size_t)m * HC + (row - LOWRANK)] = static_cast<T>(2.0f / (1.0f + metal::exp(-v)));
        }
#else
        small_out[(size_t)m * LOWRANK + row] = static_cast<T>(v / (1.0f + metal::exp(-v)));
#endif
    }
"""

# ---------------------------------------------------------------------------
# Kernel 3: Stream-parallel Multi-row 8-bit affine Up + Mix GEMV
# ---------------------------------------------------------------------------
# One threadgroup has HC simdgroups (sg == stream h in 0..HC-1; 64/128/256
# threads for HC=2/4/8), computing COLS_PER_TG = 32 / LANES_PER_COL consecutive
# output hidden dimensions d. LANES_PER_COL in {4, 8, 16} is chosen so
# G_STEP = LANES_PER_COL / 4 divides NG = LOWRANK / 64 evenly (100% lane
# utilization for every lowrank % 64 == 0, e.g. LPC=16 for R=256 and LPC=4 for
# R=320). Each simdgroup streams its consecutive W2 rows sequentially, applies
# sigmoid * normed, and simdgroup 0 reduces the mean across HC streams.
_UP_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    constexpr int COLS_PER_TG = 32 / LANES_PER_COL;
    constexpr int G_STEP = LANES_PER_COL / 4;

    const int sub_col = (int)(lane / LANES_PER_COL);
    const uint sub_lane = lane & (LANES_PER_COL - 1u);
    const uint q = sub_lane & 3u;
    const int g_local = (int)(sub_lane >> 2);

    const int d0 = (int)threadgroup_position_in_grid.x * COLS_PER_TG;
    const int d = d0 + sub_col;
    const int h = (int)sg;

    float dot_m[ROWS];
    for (int m = 0; m < ROWS; ++m) {
        dot_m[m] = 0.0f;
    }

    if (d < D) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        const device uint32_t* wq_row = w2_q + wrow * (LOWRANK / 4);
        const device T* ws_row = w2_s + wrow * NG;
        const device T* wb_row = w2_b + wrow * NG;

        for (int g = g_local; g < NG; g += G_STEP) {
            const float s = float(ws_row[g]);
            const float b = float(wb_row[g]);
            const uint4 wq = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
            const float4 w0 = fma(float4(as_type<uchar4>(wq.x)), s, b);
            const float4 w1 = fma(float4(as_type<uchar4>(wq.y)), s, b);
            const float4 w2 = fma(float4(as_type<uchar4>(wq.z)), s, b);
            const float4 w3 = fma(float4(as_type<uchar4>(wq.w)), s, b);
            const int x_off = g * 64 + (int)q * 16;
            for (int m = 0; m < ROWS; ++m) {
                const device uint4* sp = reinterpret_cast<const device uint4*>(small_in + (size_t)m * LOWRANK + x_off);
                const uint4 r0 = sp[0];
                const uint4 r1 = sp[1];
                dot_m[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                          + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)))
                          + dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                          + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
            }
        }
    }

    // Butterfly reduction across LANES_PER_COL lanes so all lanes in the column
    // group receive the completed dot_m[m] for every row m.
    for (int m = 0; m < ROWS; ++m) {
        float v = dot_m[m];
#if LANES_PER_COL >= 16
        v += simd_shuffle_xor(v, 8);
#endif
#if LANES_PER_COL >= 8
        v += simd_shuffle_xor(v, 4);
#endif
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        dot_m[m] = v;
    }

    threadgroup float tg_mix[HC][COLS_PER_TG][ROWS];
    if (d < D) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        for (int m = (int)sub_lane; m < ROWS; m += LANES_PER_COL) {
            const float gate = 1.0f / (1.0f + metal::exp(-dot_m[m]));
            tg_mix[h][sub_col][m] = gate * float(normed[(size_t)m * HCD + wrow]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint total_out = (uint)(COLS_PER_TG * ROWS);
        for (uint idx = lane; idx < total_out; idx += 32u) {
            const int sc = (int)(idx / ROWS);
            const int m = (int)(idx % ROWS);
            const int dc = d0 + sc;
            if (dc < D) {
                float sum = 0.0f;
                for (int s = 0; s < HC; ++s) {
                    sum += tg_mix[s][sc][m];
                }
                mixed[(size_t)m * D + dc] = static_cast<T>(sum * INV_HC);
            }
        }
    }
"""


def _eps_literal(eps: float) -> str:
    return format(float(np.float32(eps)), ".9e") + "f"


def _up_lanes_per_col(lowrank: int) -> int:
    ng = int(lowrank) // GROUP_SIZE
    if ng % 4 == 0:
        return 16
    if ng % 2 == 0:
        return 8
    return 4


def hc_verify_q8_supported(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    dtype: mx.Dtype,
) -> bool:
    """Return True when the multi-row 8-bit verify read kernels support this call.

    Supports ``hc in (2, 4, 8)``, ``hidden % 64 == 0``, ``lowrank % 64 == 0``,
    ``2 <= rows <= 15``, and ``dtype in (mx.bfloat16, mx.float16)`` — covering
    ``Qwen4-35B-A3B`` ``(4, 2048, 256)``, ``Flash-Next`` ``(4, 2560, 320)``,
    and wider dense variants.
    """
    if not mx.metal.is_available():
        return False
    hc_i = int(hc)
    hidden_i = int(hidden)
    lowrank_i = int(lowrank)
    rows_i = int(rows)
    if hc_i not in SUPPORTED_HC:
        return False
    if hidden_i <= 0 or (hidden_i % GROUP_SIZE) != 0:
        return False
    if lowrank_i <= 0 or (lowrank_i % GROUP_SIZE) != 0:
        return False
    if not (MIN_ROWS <= rows_i <= MAX_ROWS):
        return False
    return dtype in SUPPORTED_DTYPES


@lru_cache(maxsize=None)
def _norm_kernel(hc: int, hidden: int, eps_lit: str, pending: bool):
    reg_cache = 1 if hidden <= 8192 else 0
    header = (
        _HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int HCD = {hc * hidden};\n"
        + f"constant constexpr float NORM_EPS = {eps_lit};\n"
        + f"#define HC_NORM_PENDING {1 if pending else 0}\n"
        + f"#define HC_NORM_REG_CACHE {reg_cache}\n"
    )
    inputs = ["x", "block_out", "inject_in", "gamma"] if pending else ["x", "gamma"]
    outputs = ["written", "normed"] if pending else ["normed"]
    eps_tag = eps_lit.replace(".", "_").replace("-", "m").replace("+", "p")
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_q8_norm_h{hc}_d{hidden}_e{eps_tag}_p{int(pending)}",
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_NORM_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _down_kernel(hc: int, hidden: int, lowrank: int, rows: int, has_inject: bool):
    hcd = hc * hidden
    n_total = lowrank + (hc if has_inject else 0)
    unroll2 = 1 if rows <= 4 else 0
    header = (
        _HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int K = {hcd};\n"
        + f"constant constexpr int NG = {hcd // GROUP_SIZE};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int N_TOTAL = {n_total};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"#define SG_PER_TG {_DOWN_SG_PER_TG}\n"
        + f"#define HC_HAS_INJECT {1 if has_inject else 0}\n"
        + f"#define HC_DOWN_UNROLL2 {unroll2}\n"
    )
    outputs = ["small_out", "inject_out"] if has_inject else ["small_out"]
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_q8_down_h{hc}_d{hidden}_r{lowrank}_m{rows}_i{int(has_inject)}",
        input_names=["normed", "w1_q", "w1_s", "w1_b"],
        output_names=outputs,
        header=header,
        source=_DOWN_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _up_kernel(hc: int, hidden: int, lowrank: int, rows: int):
    lpc = _up_lanes_per_col(lowrank)
    header = (
        _HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int HCD = {hc * hidden};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int NG = {lowrank // GROUP_SIZE};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"#define LANES_PER_COL {lpc}\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_q8_up_h{hc}_d{hidden}_r{lowrank}_m{rows}_l{lpc}",
        input_names=["small_in", "normed", "w2_q", "w2_s", "w2_b"],
        output_names=["mixed"],
        header=header,
        source=_UP_SOURCE,
        ensure_row_contiguous=True,
    )


def prepare_q8_verify_pack(module: Any) -> tuple:
    """Quantize a ``GatedResidual`` module's read weights into an 8-bit affine pack.

    Returns ``(w1_q, w1_s, w1_b, w2_q, w2_s, w2_b)`` packed with
    ``group_size=64, bits=8``. When ``module`` has ``block_inject_weight``,
    ``w1 = concat([down, inject], axis=0)`` matches :func:`prepare_v3_pack`
    in :mod:`mtplx.kernels.hyper_connection_v3` so one pack can serve both
    single-row and multi-row paths. For final mixers (``use_combine=False``),
    ``w1 = down``. Original BF16/FP16 module weights remain untouched.
    """
    down_mod = getattr(module, "input_mix_weight_down", None)
    up_mod = getattr(module, "input_mix_weight_up", None)
    if down_mod is None or up_mod is None:
        raise ValueError("module must expose input_mix_weight_down and input_mix_weight_up")
    if hasattr(down_mod, "scales") or hasattr(up_mod, "scales"):
        raise ValueError("prepare_q8_verify_pack expects unquantized BF16/FP16 mixer weights")

    down = down_mod.weight  # [R, HC*D]
    up = up_mod.weight  # [HC*D, R]
    hc = int(module.hc_count)
    hidden = int(module.hidden_size)
    lowrank = int(down.shape[0])
    dtype = down.dtype

    if not hc_verify_q8_supported(hc, hidden, lowrank, MIN_ROWS, dtype):
        raise ValueError(
            f"hc_verify_read_q8 pack unsupported for hc={hc}, hidden={hidden}, "
            f"lowrank={lowrank}, dtype={dtype}"
        )
    hcd = hc * hidden
    if tuple(int(s) for s in down.shape) != (lowrank, hcd):
        raise ValueError(f"down weight shape mismatch: expected ({lowrank}, {hcd}), got {tuple(down.shape)}")
    if tuple(int(s) for s in up.shape) != (hcd, lowrank) or up.dtype != dtype:
        raise ValueError(
            f"up weight mismatch: expected ({hcd}, {lowrank}) {dtype}, got {tuple(up.shape)} {up.dtype}"
        )

    has_inject = "block_inject_weight" in module
    if has_inject:
        inject_mod = module.block_inject_weight
        if hasattr(inject_mod, "scales"):
            raise ValueError("prepare_q8_verify_pack expects unquantized block_inject_weight")
        inject = inject_mod.weight  # [HC, HC*D]
        if tuple(int(s) for s in inject.shape) != (hc, hcd) or inject.dtype != dtype:
            raise ValueError(
                f"inject weight mismatch: expected ({hc}, {hcd}) {dtype}, "
                f"got {tuple(inject.shape)} {inject.dtype}"
            )
        w1 = mx.concatenate([down, inject], axis=0)  # [R + HC, HC*D]
    else:
        w1 = down  # [R, HC*D]

    w1_q, w1_s, w1_b = mx.quantize(w1, group_size=GROUP_SIZE, bits=BITS)
    w2_q, w2_s, w2_b = mx.quantize(up, group_size=GROUP_SIZE, bits=BITS)
    pack = tuple(mx.contiguous(t) for t in (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b))
    mx.eval(*pack)
    return pack


def _run_verify_q8(
    hyper: mx.array,
    norm_w: mx.array,
    pack: tuple,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float,
    pending_block_out: Optional[mx.array],
    pending_inject: Optional[mx.array],
    has_inject: bool,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    if (pending_block_out is None) != (pending_inject is None):
        raise ValueError("pending_block_out and pending_inject must both be provided or both be None")
    pending = pending_block_out is not None

    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    hc_i = int(hc)
    hidden_i = int(hidden)
    lowrank_i = int(lowrank)
    hcd = hc_i * hidden_i

    if hyper.ndim < 2 or int(hyper.shape[-1]) != hcd:
        raise ValueError(f"hyper must have shape [..., {hcd}], got {tuple(hyper.shape)}")
    lead = tuple(int(d) for d in hyper.shape[:-1])
    rows = 1
    for d in lead:
        rows *= d
    dtype = hyper.dtype

    if not hc_verify_q8_supported(hc_i, hidden_i, lowrank_i, rows, dtype):
        raise ValueError(
            f"hc_verify_read_q8 unsupported: hc={hc_i}, hidden={hidden_i}, "
            f"lowrank={lowrank_i}, rows={rows}, dtype={dtype}"
        )
    if w1_s.dtype != dtype or w2_s.dtype != dtype:
        raise ValueError(
            f"pack scale dtypes ({w1_s.dtype}, {w2_s.dtype}) must match hyper dtype {dtype}"
        )
    min_w1_rows = lowrank_i + (hc_i if has_inject else 0)
    if int(w1_q.shape[0]) < min_w1_rows:
        raise ValueError(
            f"pack w1_q has {int(w1_q.shape[0])} rows, need at least {min_w1_rows}"
        )

    gamma = norm_w if norm_w.dtype == dtype else norm_w.astype(dtype)
    if int(gamma.size) != hcd:
        raise ValueError(f"norm_w must have {hcd} elements, got {int(gamma.size)}")
    gamma = gamma.reshape((hcd,))

    x_2d = hyper.reshape((rows, hcd))
    eps_lit = _eps_literal(eps)

    # Kernel 1: Grouped RMSNorm (+ optional fused pending residual write)
    knorm = _norm_kernel(hc_i, hidden_i, eps_lit, pending)
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        if pending_block_out.dtype != dtype or pending_inject.dtype != dtype:
            raise ValueError(
                f"pending tensors ({pending_block_out.dtype}, {pending_inject.dtype}) "
                f"must match hyper dtype {dtype}"
            )
        blk_2d = pending_block_out.reshape((rows, hidden_i))
        inj_2d = pending_inject.reshape((rows, hc_i))
        written_2d, normed_2d = knorm(
            inputs=[x_2d, blk_2d, inj_2d, gamma],
            template=[("T", dtype)],
            grid=(rows * hc_i * _NORM_THREADS, 1, 1),
            threadgroup=(_NORM_THREADS, 1, 1),
            output_shapes=[(rows, hcd), (rows, hcd)],
            output_dtypes=[dtype, dtype],
        )
        stream_out = written_2d.reshape(hyper.shape)
    else:
        (normed_2d,) = knorm(
            inputs=[x_2d, gamma],
            template=[("T", dtype)],
            grid=(rows * hc_i * _NORM_THREADS, 1, 1),
            threadgroup=(_NORM_THREADS, 1, 1),
            output_shapes=[(rows, hcd)],
            output_dtypes=[dtype],
        )
        stream_out = hyper

    # Kernel 2: Multi-row 8-bit affine Down (+ optional Inject) GEMV
    n_total = lowrank_i + (hc_i if has_inject else 0)
    down_threads = _DOWN_SG_PER_TG * 32
    kdown = _down_kernel(hc_i, hidden_i, lowrank_i, rows, has_inject)
    if has_inject:
        small_2d, inject_2d = kdown(
            inputs=[normed_2d, w1_q, w1_s, w1_b],
            template=[("T", dtype)],
            grid=(n_total * down_threads, 1, 1),
            threadgroup=(down_threads, 1, 1),
            output_shapes=[(rows, lowrank_i), (rows, hc_i)],
            output_dtypes=[dtype, dtype],
        )
        inject_out: Optional[mx.array] = inject_2d.reshape((*lead, hc_i))
    else:
        (small_2d,) = kdown(
            inputs=[normed_2d, w1_q, w1_s, w1_b],
            template=[("T", dtype)],
            grid=(n_total * down_threads, 1, 1),
            threadgroup=(down_threads, 1, 1),
            output_shapes=[(rows, lowrank_i)],
            output_dtypes=[dtype],
        )
        inject_out = None

    # Kernel 3: Stream-parallel multi-row 8-bit affine Up + Mix GEMV
    lpc = _up_lanes_per_col(lowrank_i)
    cols_per_tg = 32 // lpc
    up_tgs = (hidden_i + cols_per_tg - 1) // cols_per_tg
    up_threads = hc_i * 32
    kup = _up_kernel(hc_i, hidden_i, lowrank_i, rows)
    (mixed_2d,) = kup(
        inputs=[small_2d, normed_2d, w2_q, w2_s, w2_b],
        template=[("T", dtype)],
        grid=(up_tgs * up_threads, 1, 1),
        threadgroup=(up_threads, 1, 1),
        output_shapes=[(rows, hidden_i)],
        output_dtypes=[dtype],
    )
    mixed_out = mixed_2d.reshape((*lead, hidden_i))
    return mixed_out, stream_out, inject_out


def hc_verify_read_q8(
    hyper: mx.array,
    norm_w: mx.array,
    pack: tuple,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float = 1e-6,
    pending_block_out: Optional[mx.array] = None,
    pending_inject: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Multi-row (M=2..15) 8-bit affine hyper-connection verify read.

    Args:
        hyper: ``[..., HC * D]`` stream tensor in ``bfloat16`` or ``float16``
            with ``2 <= prod(shape[:-1]) <= 15``.
        norm_w: ``[HC * D]`` grouped RMSNorm gamma weights.
        pack: 6-tuple ``(w1_q, w1_s, w1_b, w2_q, w2_s, w2_b)`` from
            :func:`prepare_q8_verify_pack` (or :func:`prepare_v3_pack`).
        hc: Number of hyper-connection streams (2, 4, or 8).
        hidden: Per-stream hidden dimension (multiple of 64).
        lowrank: Low-rank mixer bottleneck dimension (multiple of 64).
        eps: RMSNorm epsilon (default ``1e-6``).
        pending_block_out: Optional ``[..., D]`` previous block output to fuse
            into the stream write before normalization.
        pending_inject: Optional ``[..., HC]`` previous block inject gates.

    Returns:
        ``(mixed [..., D], stream [..., HC * D], inject [..., HC])``.
        When no pending write is given, ``stream`` is ``hyper`` itself.
    """
    mixed, stream, inject = _run_verify_q8(
        hyper,
        norm_w,
        pack,
        hc=hc,
        hidden=hidden,
        lowrank=lowrank,
        eps=eps,
        pending_block_out=pending_block_out,
        pending_inject=pending_inject,
        has_inject=True,
    )
    assert inject is not None
    return mixed, stream, inject


def hc_final_mix_q8(
    hyper: mx.array,
    norm_w: mx.array,
    pack: tuple,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float = 1e-6,
    pending_block_out: Optional[mx.array] = None,
    pending_inject: Optional[mx.array] = None,
) -> mx.array:
    """Multi-row (M=2..15) 8-bit affine final mixer read (``use_combine=False``).

    Matches ``GatedResidual(use_combine=False)`` without computing inject gates.
    Accepts either a mixer pack (``w1_q.shape[0] == lowrank``) or a full pack
    (``w1_q.shape[0] == lowrank + hc``).

    Returns:
        ``mixed [..., D]``.
    """
    mixed, _stream, _inject = _run_verify_q8(
        hyper,
        norm_w,
        pack,
        hc=hc,
        hidden=hidden,
        lowrank=lowrank,
        eps=eps,
        pending_block_out=pending_block_out,
        pending_inject=pending_inject,
        has_inject=False,
    )
    return mixed


__all__ = [
    "BITS",
    "GROUP_SIZE",
    "MAX_ROWS",
    "MIN_ROWS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_HC",
    "hc_final_mix_q8",
    "hc_verify_q8_supported",
    "hc_verify_read_q8",
    "prepare_q8_verify_pack",
]
