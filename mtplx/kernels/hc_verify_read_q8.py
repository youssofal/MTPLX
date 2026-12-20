# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-row (M=1..64) 8-bit affine hyper-connection verify read kernels.

During speculative-decoding verification on ``Qwen/Qwen4-35B-A3B``
(``hc=4, hidden=2048, lowrank=256``) and ``Flash-Next``
(``hc=4, hidden=2560, lowrank=320``), every ``GatedResidual`` verify read
streams unquantized BF16 mixer weights (``down``, ``inject``, ``up``) from DRAM:
~685 MB per 4-token verify round on Qwen4-35B (81 modules) and ~1.28 GB on
Flash-Next (97 modules).

This module packs ``[down; inject]`` and ``up`` to 8-bit affine
(``group_size=64``, ``bits=8``) at prepare time (matching the exact packing
layout of :mod:`mtplx.kernels.hyper_connection_v3` while leaving the original
BF16 module weights untouched for prefill) and executes the verify read via
pure-Metal dispatches that trace cleanly inside ``mx.compile`` and native
replay, routed automatically by verify width:

- **``M=1..2`` (2-launch fused):** ``fused_pending_norm_q8_proj`` (optional
  pending write + grouped RMSNorm + Down/Inject Q8 GEMV via RMSNorm linearity)
  followed by ``fused_up_mix_q8`` (Up + Mix Q8 GEMV).
- **``M=3..6`` (3-launch portable, also M1-M4 fallback at all ``M >= 3``):**
  ``_norm_kernel`` -> ``_down_kernel`` -> ``_up_kernel``.
- **``M=7..8`` (3-launch hybrid NAX-up on Apple10+, 0 extra launches):**
  ``_norm_kernel`` -> ``_down_kernel`` -> ``_nax_up_kernel`` (cuts 81 launches
  per round vs 4-launch NAX at ``M=8`` while beating portable 3-launch).
- **``M=9..16`` (4-launch NAX on Apple10+, ``DEFAULT_NAX_MIN_ROWS = 9``):**
  ``_norm_kernel`` -> ``_nax_down_kernel`` -> ``_nax_reduce_kernel`` ->
  ``_nax_up_kernel``.

1. **2-Launch Kernel 1 (``fused_pending_norm_q8_proj``):** stream-parallel multi-row
   8-bit affine Down + Inject GEMV (``HC`` simdgroups per threadgroup, one
   stream per simdgroup) that exploits RMSNorm linearity
   ``sum_h inv_rms[m, h] * sum_d (W1[r, h, d] * gamma[h, d]) * v[m, h, d]``
   to fuse the optional pending residual write
   (``v = hyper + block_out * pending_inject``), grouped RMSNorm sum-of-squares,
   and Down/Inject Q8 projection into a single pass over ``x`` and ``W1``.
   When ``pending`` is present, the first ``M`` threadgroups execute a clean
   hoisted write of the bit-exact 16-bit ``written`` stream (zero branches or
   16-bit software ALU inside the hot GEMV loop). Uses 2-row register sharing
   (``NR=2``) for ``M <= nr2_max_rows`` (default ``8``, tunable via
   ``MTPLX_HC_Q8_NR2_MAX_ROWS``) and ``NR=1`` above, with 8-element half-tile
   dequantization to avoid thread-local register spills across ``M=1..16``.
2. **2-Launch Kernel 2 (``fused_up_mix_q8``):** stream-parallel multi-row 8-bit affine
   Up + Mix GEMV reading ``w2_q/s/b`` ONCE for all ``M`` rows, computing
   ``sigmoid(dot) * (stream * inv_rms * gamma)`` in zero-divergence compile-time
   unrolled registers, and reducing the mean across ``HC`` streams with
   coalesced writes into ``mixed [M, D]``.

Explicit overrides remain available via ``MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH``,
``MTPLX_HC_Q8_NAX=0``, ``MTPLX_HC_Q8_NAX_MIN_ROWS``, or ``use_2launch``.
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.runtime_options import env_bool

ENV_OPT_IN = "MTPLX_QWEN4_HC_VERIFY_Q8"
ENV_2LAUNCH = "MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH"
ENV_NR2_MAX_ROWS = "MTPLX_HC_Q8_NR2_MAX_ROWS"
ENV_NAX = "MTPLX_HC_Q8_NAX"
ENV_NAX_MIN_ROWS = "MTPLX_HC_Q8_NAX_MIN_ROWS"
DEFAULT_NR2_MAX_ROWS = 8
DEFAULT_2LAUNCH_MAX_ROWS = 2
DEFAULT_NAX_UP_MIN_ROWS = 7
DEFAULT_NAX_MIN_ROWS = 9


def hc_verify_q8_requant_enabled() -> bool:
    """Return True only when explicit opt-in ``MTPLX_QWEN4_HC_VERIFY_Q8=1`` is set."""

    return env_bool(ENV_OPT_IN, default=False)


MIN_ROWS = 1
_SMALL_MAX_ROWS = 16
MAX_ROWS = 64
GROUP_SIZE = 64
BITS = 8
SUPPORTED_HC = (2, 4, 8)
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)


def hc_verify_q8_nr2_max_rows() -> int:
    """Return max verify rows using ``NR=2`` (L1) / ``unroll2=1`` (3-launch down).

    Controlled by ``MTPLX_HC_Q8_NR2_MAX_ROWS`` (default ``8``, keeping
    ``NR=2`` and ``unroll2=1`` active across ``M=1..8``). Clamped to
    ``[0, _SMALL_MAX_ROWS]`` (``M > 16`` uses the 5-launch wide QMM path).
    """
    raw = os.environ.get(ENV_NR2_MAX_ROWS, "").strip()
    if not raw:
        return DEFAULT_NR2_MAX_ROWS
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_NR2_MAX_ROWS
    return max(0, min(val, _SMALL_MAX_ROWS))

_NORM_THREADS = 128  # 4 simdgroups, 8 elements/thread via uint4 (1024 elems/chunk)
_DOWN_SG_PER_TG = 4  # 128 threads/TG (<= 256 for Apple7/M1-M5 compatibility)
_NAX_MAX_TG_THREADS = 256
_NAX_MAX_TG_BYTES = 24576

_HEADER = """
#include <metal_stdlib>
using namespace metal;

template <typename T>
inline vec<T, 4> hc_pending_add4(vec<T, 4> xv, vec<T, 4> bv, T inj) {
    #pragma clang fp contract(off)
    vec<T, 4> out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const T prod = static_cast<T>(bv[i] * inj);
        out[i] = static_cast<T>(xv[i] + prod);
    }
    return out;
}

inline float4 hc_deq8_f4(uint word, half s, half b) {
    return float4(fma(half4(as_type<uchar4>(word)), half4(s), half4(b)));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline float4 hc_deq8_f4(uint word, bfloat s, bfloat b) {
    return fma(float4(as_type<uchar4>(word)), float(s), float(b));
}
#endif
"""

_NAX_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
#if !defined(__METAL_VERSION__) || (__METAL_VERSION__ < 400) || !defined(__HAVE_TENSOR__)
#error "hc_verify_read_q8 NAX kernels require Metal 4.0 tensor ops (Apple10+)"
#endif
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

inline short2 hc_q8_nax_coord(ushort lane) {
    const ushort qid = lane >> 2u;
    const ushort fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const ushort fn = (qid & 2u) * 4u + (lane & 1u) * 4u;
    return short2(fn, fm);
}

inline void hc_q8_deq8_t(uint2 wu, half sc, half bi, thread half4& lo, thread half4& hi) {
    const half4 s4 = half4(sc);
    const half4 b4 = half4(bi);
    lo = fma(half4(as_type<uchar4>(wu.x)), s4, b4);
    hi = fma(half4(as_type<uchar4>(wu.y)), s4, b4);
}

inline void hc_q8_deq8_t(uint2 wu, bfloat sc, bfloat bi, thread bfloat4& lo, thread bfloat4& hi) {
    const float4 s4 = float4(float(sc));
    const float4 b4 = float4(float(bi));
    lo = bfloat4(fma(float4(as_type<uchar4>(wu.x)), s4, b4));
    hi = bfloat4(fma(float4(as_type<uchar4>(wu.y)), s4, b4));
}

template <typename U, typename CT>
inline void hc_q8_load_a_pair(const device U* ptr, thread CT& ct_a, short row_off) {
    const uint4 nu = *reinterpret_cast<const device uint4*>(ptr);
    const vec<U, 4> lo = as_type<vec<U, 4>>(nu.xy);
    const vec<U, 4> hi = as_type<vec<U, 4>>(nu.zw);
    #pragma clang loop unroll(full)
    for (short c = 0; c < 4; ++c) {
        ct_a[row_off + c] = lo[c];
        ct_a[8 + row_off + c] = hi[c];
    }
}
"""

# ---------------------------------------------------------------------------
# 2-Launch Fused Path - Launch 1: Fused Pending Write + Grouped RMSNorm +
# Multi-Row 8-Bit Affine Down/Inject Projection
# ---------------------------------------------------------------------------
# One threadgroup has HC simdgroups (sg == stream h in 0..HC-1; 64/128/256
# threads for HC=2/4/8, <= 256 for M1-M5 compatibility), computing NR output
# rows of W1 simultaneously (NR=2 for M<=nr2_max_rows, NR=1 above).
#
# By linearity of grouped RMSNorm:
#   sum_h sum_d W1[r, h, d] * (inv_rms[m, h] * gamma[h, d] * v[m, h, d])
#   = sum_h inv_rms[m, h] * sum_d (W1[r, h, d] * gamma[h, d]) * v[m, h, d]
#
# Each simdgroup owns 100% of one stream h, accumulates both `acc[r][m]` and
# `ssq[m]` in a single pass over `x` (and `block_out` when pending) using
# hardware FP32 FMA, computes `inv_rms = rsqrt(simd_sum(ssq) / D + eps)`
# directly inside the simdgroup, and stores `simd_sum(acc) * inv_rms` into
# `tg_red[NR][HC][ROWS]` (256 B for NR=2,HC=4,M=8 or NR=1,HC=4,M=16; <= 2048 B worst case).
# Only ONE threadgroup_barrier is needed.
_FUSED_L1_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = (int)threadgroup_position_in_grid.x;
    const int row0 = tg * NR;
    if (row0 >= N_TOTAL) return;

    constexpr int NG_STREAM = D / 64;
    constexpr int N_TGS = (N_TOTAL + NR - 1) / NR;
    const int h = (int)sg;

#if HC_PENDING
    // Pending stream write is deferred to the bottom of the kernel (after all
    // device reads of `x` and `block_out` complete) so memory-aliasing checks
    // never stall the hot GEMV loads behind unprovably-disjoint stores.
#endif

    const uint q = lane & 3u;
    const int g_in_sg = (int)(lane >> 2);
    const int g_stream_base = h * NG_STREAM;

    float acc[NR][ROWS];
    float ssq[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        ssq[m] = 0.0f;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r][m] = 0.0f;
        }
    }

    // Prefetch first group's quantized weights/scales/biases into registers
    // before entering the row loop to hide DRAM load latency.
    uint4 wq_cur[NR];
    float ws_cur[NR];
    float wb_cur[NR];
    if (g_in_sg < NG_STREAM) {
        const int g0_idx = g_stream_base + g_in_sg;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < N_TOTAL) {
                const device uint32_t* wq_row = w1_q + (size_t)row * (K / 4);
                wq_cur[r] = *reinterpret_cast<const device uint4*>(wq_row + g0_idx * 16 + q * 4);
                ws_cur[r] = float(w1_s[(size_t)row * NG + g0_idx]);
                wb_cur[r] = float(w1_b[(size_t)row * NG + g0_idx]);
            } else {
                wq_cur[r] = uint4(0u);
                ws_cur[r] = 0.0f;
                wb_cur[r] = 0.0f;
            }
        }
    }

    for (int gs = g_in_sg; gs < NG_STREAM; gs += 8) {
        const int d_off = gs * 64 + (int)q * 16;
        const int k_off = h * D + d_off;

        uint4 wq[NR];
        float ws[NR];
        float wb[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            wq[r] = wq_cur[r];
            ws[r] = ws_cur[r];
            wb[r] = wb_cur[r];
        }
        const int gs_next = gs + 8;
        if (gs_next < NG_STREAM) {
            const int g_next = g_stream_base + gs_next;
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                const int row = row0 + r;
                if (row < N_TOTAL) {
                    const device uint32_t* wq_row = w1_q + (size_t)row * (K / 4);
                    wq_cur[r] = *reinterpret_cast<const device uint4*>(wq_row + g_next * 16 + q * 4);
                    ws_cur[r] = float(w1_s[(size_t)row * NG + g_next]);
                    wb_cur[r] = float(w1_b[(size_t)row * NG + g_next]);
                }
            }
        }

        // Half 0 (elements 0..7): dequantize + fold gamma ONCE across all M rows
        {
            const uint4 gm0 = reinterpret_cast<const device uint4*>(gamma + k_off)[0];
            const float4 g0 = float4(as_type<vec<T, 4>>(gm0.xy));
            const float4 g1 = float4(as_type<vec<T, 4>>(gm0.zw));
            float4 wa[NR];
            float4 wb_h[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                wa[r]   = fma(float4(as_type<uchar4>(wq[r].x)), ws[r], wb[r]) * g0;
                wb_h[r] = fma(float4(as_type<uchar4>(wq[r].y)), ws[r], wb[r]) * g1;
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 r0 = reinterpret_cast<const device uint4*>(x + (size_t)m * K + k_off)[0];
                vec<T, 4> x0 = as_type<vec<T, 4>>(r0.xy);
                vec<T, 4> x1 = as_type<vec<T, 4>>(r0.zw);
#if HC_PENDING
                const uint4 b0 = reinterpret_cast<const device uint4*>(block_out + (size_t)m * D + d_off)[0];
                const T jt = inject_in[(size_t)m * HC + h];
                x0 = hc_pending_add4(x0, as_type<vec<T, 4>>(b0.xy), jt);
                x1 = hc_pending_add4(x1, as_type<vec<T, 4>>(b0.zw), jt);
#endif
                const float4 f0 = float4(x0);
                const float4 f1 = float4(x1);
                ssq[m] += dot(f0, f0) + dot(f1, f1);
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    acc[r][m] += dot(wa[r], f0) + dot(wb_h[r], f1);
                }
            }
        }

        // Half 1 (elements 8..15): reuses the exact same weight/activation registers
        {
            const uint4 gm1 = reinterpret_cast<const device uint4*>(gamma + k_off)[1];
            const float4 g2 = float4(as_type<vec<T, 4>>(gm1.xy));
            const float4 g3 = float4(as_type<vec<T, 4>>(gm1.zw));
            float4 wa[NR];
            float4 wb_h[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                wa[r]   = fma(float4(as_type<uchar4>(wq[r].z)), ws[r], wb[r]) * g2;
                wb_h[r] = fma(float4(as_type<uchar4>(wq[r].w)), ws[r], wb[r]) * g3;
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 r1 = reinterpret_cast<const device uint4*>(x + (size_t)m * K + k_off)[1];
                vec<T, 4> x2 = as_type<vec<T, 4>>(r1.xy);
                vec<T, 4> x3 = as_type<vec<T, 4>>(r1.zw);
#if HC_PENDING
                const uint4 b1 = reinterpret_cast<const device uint4*>(block_out + (size_t)m * D + d_off)[1];
                const T jt = inject_in[(size_t)m * HC + h];
                x2 = hc_pending_add4(x2, as_type<vec<T, 4>>(b1.xy), jt);
                x3 = hc_pending_add4(x3, as_type<vec<T, 4>>(b1.zw), jt);
#endif
                const float4 f2 = float4(x2);
                const float4 f3 = float4(x3);
                ssq[m] += dot(f2, f2) + dot(f3, f3);
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    acc[r][m] += dot(wa[r], f2) + dot(wb_h[r], f3);
                }
            }
        }
    }

    threadgroup float tg_red[NR][HC][ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const float ss = simd_sum(ssq[m]);
        const float inv = (lane == 0u)
            ? metal::precise::rsqrt(metal::precise::divide(ss, float(D)) + NORM_EPS)
            : 0.0f;
        if (lane == 0u && tg == 0) {
            inv_rms_out[(size_t)m * HC + h] = inv;
        }
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float sa = simd_sum(acc[r][m]);
            if (lane == 0u) {
                tg_red[r][h][m] = sa * inv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < (uint)ROWS) {
        const int m = (int)lane;
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < N_TOTAL) {
                float tot = 0.0f;
                #pragma unroll
                for (int s = 0; s < HC; ++s) {
                    tot += tg_red[r][s][m];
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
        }
    }

#if HC_PENDING
    // Deferred exact two-step 16-bit residual write:
    //   written[m, h, d] = T(x[m, h, d] + T(block_out[m, d] * inject_in[m, h]))
    // Placed after the GEMV loop so device stores never stall hot GEMV reads.
    for (int m_wr = tg; m_wr < ROWS; m_wr += N_TGS) {
        const T jt = inject_in[(size_t)m_wr * HC + h];
        const size_t x_base = (size_t)m_wr * K + (size_t)h * D;
        const size_t b_base = (size_t)m_wr * D;
        for (uint e = lane * 8u; e < (uint)D; e += 256u) {
            const uint4 xu = *reinterpret_cast<const device uint4*>(x + x_base + e);
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + e);
            const vec<T, 4> v0 = hc_pending_add4(
                as_type<vec<T, 4>>(xu.xy), as_type<vec<T, 4>>(bu.xy), jt);
            const vec<T, 4> v1 = hc_pending_add4(
                as_type<vec<T, 4>>(xu.zw), as_type<vec<T, 4>>(bu.zw), jt);
            uint4 outu;
            outu.xy = as_type<uint2>(v0);
            outu.zw = as_type<uint2>(v1);
            *reinterpret_cast<device uint4*>(written + x_base + e) = outu;
        }
    }
#endif
"""

# ---------------------------------------------------------------------------
# 2-Launch Fused Path - Launch 2: Zero-Spill Multi-Row 8-Bit Up + Mix GEMV
# ---------------------------------------------------------------------------
# Reads `stream_in`, `gamma`, and `inv_rms_in` directly (eliminating the
# intermediate `normed` buffer allocation and write), keeps `dot_m[ROWS]`
# strictly compile-time indexed (zero thread-local stack spills), computes
# `sigmoid * (stream * inv_rms * gamma)` without SIMT lane divergence, and
# writes `mixed [M, D]` with coalesced contiguous stores.
_FUSED_L2_SOURCE = r"""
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
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        dot_m[m] = 0.0f;
    }

    if (d < D) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        const device uint32_t* wq_row = w2_q + wrow * (LOWRANK / 4);
        const device T* ws_row = w2_s + wrow * NG;
        const device T* wb_row = w2_b + wrow * NG;

        for (int g = g_local; g < NG; g += G_STEP) {
            const T s = ws_row[g];
            const T b = wb_row[g];
            const uint4 wq = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
            const int x_off = g * 64 + (int)q * 16;
            {
                const float4 w0 = hc_deq8_f4(wq.x, s, b);
                const float4 w1 = hc_deq8_f4(wq.y, s, b);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const uint4 r0 = reinterpret_cast<const device uint4*>(small_in + (size_t)m * LOWRANK + x_off)[0];
                    dot_m[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                              + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)));
                }
            }
            {
                const float4 w2 = hc_deq8_f4(wq.z, s, b);
                const float4 w3 = hc_deq8_f4(wq.w, s, b);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const uint4 r1 = reinterpret_cast<const device uint4*>(small_in + (size_t)m * LOWRANK + x_off)[1];
                    dot_m[m] += dot(w2, float4(as_type<vec<T, 4>>(r1.xy)))
                              + dot(w3, float4(as_type<vec<T, 4>>(r1.zw)));
                }
            }
        }
    }

    #pragma unroll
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

    threadgroup float tg_mix[HC][ROWS][COLS_PER_TG];
    if (d < D && sub_lane < (uint)ROWS) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        const float gw = float(gamma[wrow]);
        #pragma unroll
        for (int m0 = 0; m0 < ROWS; m0 += LANES_PER_COL) {
            const int m = m0 + (int)sub_lane;
            if (m < ROWS) {
                float dm = 0.0f;
                #pragma unroll
                for (int k = 0; k < LANES_PER_COL; ++k) {
                    if (m0 + k < ROWS && sub_lane == (uint)k) {
                        dm = dot_m[m0 + k];
                    }
                }
                const float gate = 1.0f / (1.0f + metal::exp(-dm));
                const float inv = inv_rms_in[(size_t)m * HC + h];
                const float sv = float(stream_in[(size_t)m * HCD + wrow]);
                tg_mix[h][m][sub_col] = gate * (sv * inv * gw);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    const uint total_out = (uint)(COLS_PER_TG * ROWS);
    for (uint idx = tid; idx < total_out; idx += (uint)(HC * 32)) {
        const int m = (int)(idx / (uint)COLS_PER_TG);
        const int sc = (int)(idx & (uint)(COLS_PER_TG - 1));
        const int dc = d0 + sc;
        if (dc < D) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < HC; ++s) {
                sum += tg_mix[s][m][sc];
            }
            mixed[(size_t)m * D + dc] = static_cast<T>(sum * INV_HC);
        }
    }
"""

# ---------------------------------------------------------------------------
# 3-Launch Portable Kernels (M1-M5, M=3..8 default, or use_2launch=False)
# ---------------------------------------------------------------------------
_NORM_SOURCE = r"""
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / uint(HC);
    const uint stream = slot % uint(HC);
    const size_t base = (size_t)row * HCD + (size_t)stream * D;

    threadgroup float partial[4];

    float sum_sq = 0.0f;
#if HC_NORM_PENDING
    const T inj = inject_in[(size_t)row * HC + stream];
    const size_t b_base = (size_t)row * D;
#endif

#if HC_NORM_REG_CACHE
    constexpr uint CHUNKS = (D + 1023u) / 1024u;
    uint4 vals[CHUNKS];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CHUNKS; ++c) {
        const uint e = (tid + c * 128u) * 8u;
        if (e < (uint)D) {
            uint4 vu = *reinterpret_cast<const device uint4*>(x + base + e);
            vec<T, 4> v0 = as_type<vec<T, 4>>(vu.xy);
            vec<T, 4> v1 = as_type<vec<T, 4>>(vu.zw);
#if HC_NORM_PENDING
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + e);
            v0 = hc_pending_add4(v0, as_type<vec<T, 4>>(bu.xy), inj);
            v1 = hc_pending_add4(v1, as_type<vec<T, 4>>(bu.zw), inj);
            vu = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
            *reinterpret_cast<device uint4*>(written + base + e) = vu;
#endif
            vals[c] = vu;
            sum_sq += dot(float4(v0), float4(v0)) + dot(float4(v1), float4(v1));
        }
    }
#else
    for (uint e = tid * 8u; e < (uint)D; e += 1024u) {
        uint4 vu = *reinterpret_cast<const device uint4*>(x + base + e);
        vec<T, 4> v0 = as_type<vec<T, 4>>(vu.xy);
        vec<T, 4> v1 = as_type<vec<T, 4>>(vu.zw);
#if HC_NORM_PENDING
        const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + e);
        v0 = hc_pending_add4(v0, as_type<vec<T, 4>>(bu.xy), inj);
        v1 = hc_pending_add4(v1, as_type<vec<T, 4>>(bu.zw), inj);
        vu = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
        *reinterpret_cast<device uint4*>(written + base + e) = vu;
#endif
        sum_sq += dot(float4(v0), float4(v0)) + dot(float4(v1), float4(v1));
    }
#endif

    const float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) {
        partial[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = simd_sum(lane < 4u ? partial[lane] : 0.0f);
    const float inv = metal::precise::rsqrt(
        metal::precise::divide(tot, float(D)) + NORM_EPS);

    const size_t g_base = (size_t)stream * D;
#if HC_NORM_REG_CACHE
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < CHUNKS; ++c) {
        const uint e = (tid + c * 128u) * 8u;
        if (e < (uint)D) {
            const uint4 gu = *reinterpret_cast<const device uint4*>(gamma + g_base + e);
            const vec<T, 4> o0 = vec<T, 4>(float4(as_type<vec<T, 4>>(vals[c].xy)) * inv) * as_type<vec<T, 4>>(gu.xy);
            const vec<T, 4> o1 = vec<T, 4>(float4(as_type<vec<T, 4>>(vals[c].zw)) * inv) * as_type<vec<T, 4>>(gu.zw);
            *reinterpret_cast<device uint4*>(normed + base + e) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
        }
    }
#else
    for (uint e = tid * 8u; e < (uint)D; e += 1024u) {
#if HC_NORM_PENDING
        const uint4 vu = *reinterpret_cast<const device uint4*>(written + base + e);
#else
        const uint4 vu = *reinterpret_cast<const device uint4*>(x + base + e);
#endif
        const uint4 gu = *reinterpret_cast<const device uint4*>(gamma + g_base + e);
        const vec<T, 4> o0 = vec<T, 4>(float4(as_type<vec<T, 4>>(vu.xy)) * inv) * as_type<vec<T, 4>>(gu.xy);
        const vec<T, 4> o1 = vec<T, 4>(float4(as_type<vec<T, 4>>(vu.zw)) * inv) * as_type<vec<T, 4>>(gu.zw);
        *reinterpret_cast<device uint4*>(normed + base + e) = uint4(as_type<uint2>(o0), as_type<uint2>(o1));
    }
#endif
"""

_DOWN_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row = (int)threadgroup_position_in_grid.x;
    if (row >= N_TOTAL) return;

    const uint q = lane & 3u;
    const int g_in_sg = (int)(lane >> 2);
    constexpr int STEP_G = SG_PER_TG * 8;

    float acc[ROWS];
    #pragma unroll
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
        const T ws0 = ws_row[g];
        const T wb0 = wb_row[g];
        const uint4 wq1 = *reinterpret_cast<const device uint4*>(wq_row + g1 * 16 + q * 4);
        const T ws1 = ws_row[g1];
        const T wb1 = wb_row[g1];

        {
            const float4 w0 = hc_deq8_f4(wq0.x, ws0, wb0);
            const float4 w1 = hc_deq8_f4(wq0.y, ws0, wb0);
            const float4 w2 = hc_deq8_f4(wq0.z, ws0, wb0);
            const float4 w3 = hc_deq8_f4(wq0.w, ws0, wb0);
            const int x_off = g * 64 + (int)q * 16;
            #pragma unroll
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
            const float4 w0 = hc_deq8_f4(wq1.x, ws1, wb1);
            const float4 w1 = hc_deq8_f4(wq1.y, ws1, wb1);
            const float4 w2 = hc_deq8_f4(wq1.z, ws1, wb1);
            const float4 w3 = hc_deq8_f4(wq1.w, ws1, wb1);
            const int x_off = g1 * 64 + (int)q * 16;
            #pragma unroll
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
        const T ws = ws_row[g];
        const T wb = wb_row[g];
        const float4 w0 = hc_deq8_f4(wq.x, ws, wb);
        const float4 w1 = hc_deq8_f4(wq.y, ws, wb);
        const float4 w2 = hc_deq8_f4(wq.z, ws, wb);
        const float4 w3 = hc_deq8_f4(wq.w, ws, wb);
        const int x_off = g * 64 + (int)q * 16;
        #pragma unroll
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
    #pragma unroll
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
        #pragma unroll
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
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        dot_m[m] = 0.0f;
    }

    if (d < D) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        const device uint32_t* wq_row = w2_q + wrow * (LOWRANK / 4);
        const device T* ws_row = w2_s + wrow * NG;
        const device T* wb_row = w2_b + wrow * NG;

        for (int g = g_local; g < NG; g += G_STEP) {
            const T s = ws_row[g];
            const T b = wb_row[g];
            const uint4 wq = *reinterpret_cast<const device uint4*>(wq_row + g * 16 + q * 4);
            const float4 w0 = hc_deq8_f4(wq.x, s, b);
            const float4 w1 = hc_deq8_f4(wq.y, s, b);
            const float4 w2 = hc_deq8_f4(wq.z, s, b);
            const float4 w3 = hc_deq8_f4(wq.w, s, b);
            const int x_off = g * 64 + (int)q * 16;
            #pragma unroll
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

    #pragma unroll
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

    threadgroup float tg_mix[HC][ROWS][COLS_PER_TG];
    if (d < D && sub_lane < (uint)ROWS) {
        const size_t wrow = (size_t)h * D + (size_t)d;
        #pragma unroll
        for (int m0 = 0; m0 < ROWS; m0 += LANES_PER_COL) {
            const int m = m0 + (int)sub_lane;
            if (m < ROWS) {
                float dm = 0.0f;
                #pragma unroll
                for (int k = 0; k < LANES_PER_COL; ++k) {
                    if (m0 + k < ROWS && sub_lane == (uint)k) {
                        dm = dot_m[m0 + k];
                    }
                }
                const float gate = 1.0f / (1.0f + metal::exp(-dm));
                tg_mix[h][m][sub_col] = gate * float(normed[(size_t)m * HCD + wrow]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tid = sg * 32u + lane;
    const uint total_out = (uint)(COLS_PER_TG * ROWS);
    for (uint idx = tid; idx < total_out; idx += (uint)(HC * 32)) {
        const int m = (int)(idx / (uint)COLS_PER_TG);
        const int sc = (int)(idx & (uint)(COLS_PER_TG - 1));
        const int dc = d0 + sc;
        if (dc < D) {
            float sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < HC; ++s) {
                sum += tg_mix[s][m][sc];
            }
            mixed[(size_t)m * D + dc] = static_cast<T>(sum * INV_HC);
        }
    }
"""

# ---------------------------------------------------------------------------
# 4-Launch Apple10+ Metal 4.0 NAX Register-Direct Kernels (default M >= 9;
# _NAX_UP_SOURCE also serves the 3-launch hybrid path at M=7..8 with 0 extra launches)
# ---------------------------------------------------------------------------
# Straggler-free split-K Down (+ optional Inject folded into uniform 32-col
# tiles) -> tiny coalesced Reduce+Gate -> paired-stream K-split Up+Mix.
# Zero TG weight staging keeps resident occupancy high and TG SRAM <= 24 KiB,
# holding 81-read latency nearly flat from M=7..16 across FP16 and BF16.
_NAX_DOWN_SOURCE = r"""
    static_assert(N_SGS * 32 <= 256, "NAX down threadgroup must stay <= 256 threads");
    static_assert(N_SGS * ROWS * 32 * 4 <= 24576, "NAX down TG SRAM must stay <= 24 KiB");

    const uint tg = threadgroup_position_in_grid.x;
    const uint n_tile = tg / uint(SK);
    const uint sk = tg % uint(SK);
    const uint n0 = n_tile * 32u;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const short2 sc = hc_q8_nax_coord(lane);
    const bool full_tile = (n0 + 32u <= uint(N_TOTAL));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
    auto ct_a = mm.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = mm.get_right_input_cooperative_tensor<T, T, float>();
    auto acc = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) {
        acc[e] = 0.0f;
    }

    const int r0 = int(sc.y);
    const int r1 = int(sc.y) + 8;
    const bool live0 = r0 < ROWS;
    const bool live1 = (ROWS > 8) && (r1 < ROWS);
    const device T* np0 = normed + (size_t)(live0 ? r0 : 0) * K + (size_t)(2 * int(sc.x));
    const device T* np1 = normed + (size_t)(live1 ? r1 : 0) * K + (size_t)(2 * int(sc.x));
    const device uint8_t* w_u8 = reinterpret_cast<const device uint8_t*>(w1_q);
    const device uint8_t* wp[4];
    const device T* wsp[4];
    const device T* wbp[4];
    bool clive[4];
    #pragma clang loop unroll(full)
    for (int p = 0; p < 4; ++p) {
        const uint cn = n0 + uint((p >> 1) * 16 + int(sc.y) + (p & 1) * 8);
        clive[p] = full_tile || (cn < uint(N_TOTAL));
        const uint safe_cn = clive[p] ? cn : 0u;
        wp[p] = w_u8 + (size_t)safe_cn * K + uint(2 * int(sc.x));
        wsp[p] = w1_s + (size_t)safe_cn * NG;
        wbp[p] = w1_b + (size_t)safe_cn * NG;
    }

    if (!live0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[c] = T(0);
            ct_a[8 + c] = T(0);
        }
    }
    if (!live1) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[4 + c] = T(0);
            ct_a[12 + c] = T(0);
        }
    }

    const uint gps = (uint(NG) + uint(SK) - 1u) / uint(SK);
    const uint g_begin = min(uint(NG), sk * gps);
    const uint g_end = min(uint(NG), (sk + 1u) * gps);
    for (uint g = g_begin + sg; g < g_end; g += uint(N_SGS)) {
        const uint k0 = g * 64u;
        T sc_v[4];
        T bi_v[4];
        uint2 w_lo[4];
        uint2 w_hi[4];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            if (full_tile || clive[p]) {
                sc_v[p] = wsp[p][g];
                bi_v[p] = wbp[p][g];
                w_lo[p] = *reinterpret_cast<const device uint2*>(wp[p] + k0);
                w_hi[p] = *reinterpret_cast<const device uint2*>(wp[p] + k0 + 32u);
            } else {
                sc_v[p] = T(0);
                bi_v[p] = T(0);
                w_lo[p] = uint2(0u);
                w_hi[p] = uint2(0u);
            }
        }
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(w_lo[p], sc_v[p], bi_v[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(np0 + k0, ct_a, 0);
        if (live1) hc_q8_load_a_pair(np1 + k0, ct_a, 4);
        mm.run(ct_a, ct_b, acc);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(w_hi[p], sc_v[p], bi_v[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(np0 + k0 + 32u, ct_a, 0);
        if (live1) hc_q8_load_a_pair(np1 + k0 + 32u, ct_a, 4);
        mm.run(ct_a, ct_b, acc);
    }

    threadgroup float tg_red[N_SGS][ROWS][32];
    if (live0) {
        #pragma clang loop unroll(full)
        for (int nh = 0; nh < 2; ++nh) {
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                tg_red[sg][r0][nh * 16 + int(sc.x) + c] = acc[nh * 8 + c];
            }
        }
    }
    if (live1) {
        #pragma clang loop unroll(full)
        for (int nh = 0; nh < 2; ++nh) {
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                tg_red[sg][r1][nh * 16 + int(sc.x) + c] = acc[nh * 8 + 4 + c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const size_t out_base = ((size_t)sk * ROWS) * N_TOTAL + n0;
    const uint tid = sg * 32u + uint(lane);
    for (uint idx = tid; idx < uint(ROWS) * 32u; idx += uint(N_SGS) * 32u) {
        const uint gm = idx >> 5u;
        const uint dc = idx & 31u;
        if (full_tile || n0 + dc < uint(N_TOTAL)) {
            float sum = 0.0f;
            #pragma clang loop unroll(full)
            for (int s = 0; s < N_SGS; ++s) {
                sum += tg_red[s][gm][dc];
            }
            down_partials[out_base + (size_t)gm * N_TOTAL + dc] = sum;
        }
    }
"""

_NAX_REDUCE_SOURCE = r"""
    const uint idx = thread_position_in_grid.x;
    const uint total = uint(ROWS) * uint(N_TOTAL);
    if (idx >= total) return;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < SK; ++s) {
        acc += down_partials[(size_t)s * total + idx];
    }
    const uint m = idx / uint(N_TOTAL);
    const uint col = idx - m * uint(N_TOTAL);
    const float v = acc * INV_HC;
#if HC_HAS_INJECT
    if (col < uint(LOWRANK)) {
        small_out[(size_t)m * LOWRANK + col] = static_cast<T>(v / (1.0f + metal::exp(-v)));
    } else {
        inject_out[(size_t)m * HC + (col - uint(LOWRANK))] = static_cast<T>(2.0f / (1.0f + metal::exp(-v)));
    }
#else
    small_out[(size_t)m * LOWRANK + col] = static_cast<T>(v / (1.0f + metal::exp(-v)));
#endif
"""

_NAX_UP_SOURCE = r"""
    constexpr uint NPAIRS = uint(HC) / 2u;
    constexpr uint TOTAL_SGS = NPAIRS * uint(K_SGS);
    static_assert(TOTAL_SGS * 32u <= 256u, "NAX up threadgroup must stay <= 256 threads");
#if K_SGS == 1
    static_assert(NPAIRS * uint(ROWS) * 64u <= 24576u, "NAX up TG SRAM must stay <= 24 KiB");
#else
    static_assert(uint(HC) * uint(K_SGS) * uint(ROWS) * 64u <= 24576u, "NAX up TG SRAM must stay <= 24 KiB");
#endif

    const uint tg_x = threadgroup_position_in_grid.x;
    const uint d0 = tg_x * 16u;
    const uint sg = simdgroup_index_in_threadgroup;
    const ushort lane = ushort(thread_index_in_simdgroup);
    const uint tid = sg * 32u + uint(lane);
    const uint pair = sg / uint(K_SGS);
    const uint ksg = sg % uint(K_SGS);
    const short2 sc = hc_q8_nax_coord(lane);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
    auto ct_a = mm.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = mm.get_right_input_cooperative_tensor<T, T, float>();
    auto acc = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) {
        acc[e] = 0.0f;
    }

    const int r0 = int(sc.y);
    const int r1 = int(sc.y) + 8;
    const bool live0 = r0 < ROWS;
    const bool live1 = (ROWS > 8) && (r1 < ROWS);
    if (!live0) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[c] = T(0);
            ct_a[8 + c] = T(0);
        }
    }
    if (!live1) {
        #pragma clang loop unroll(full)
        for (short c = 0; c < 4; ++c) {
            ct_a[4 + c] = T(0);
            ct_a[12 + c] = T(0);
        }
    }
    const device T* sp0 = small_in + (size_t)(live0 ? r0 : 0) * LOWRANK + (size_t)(2 * int(sc.x));
    const device T* sp1 = small_in + (size_t)(live1 ? r1 : 0) * LOWRANK + (size_t)(2 * int(sc.x));
    const device uint8_t* w_u8 = reinterpret_cast<const device uint8_t*>(w2_q);
    const uint s_base = pair * 2u;

    for (uint g = ksg; g < uint(NG); g += uint(K_SGS)) {
        const uint k0 = g * 64u;
        T scv[4];
        T biv[4];
        uint2 wl[4];
        uint2 wh[4];
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            const uint wr = (s_base + uint(p >> 1)) * uint(D) + d0 + uint(int(sc.y) + (p & 1) * 8);
            scv[p] = w2_s[(size_t)wr * NG + g];
            biv[p] = w2_b[(size_t)wr * NG + g];
            const device uint8_t* wp = w_u8 + (size_t)wr * LOWRANK + k0 + uint(2 * int(sc.x));
            wl[p] = *reinterpret_cast<const device uint2*>(wp);
            wh[p] = *reinterpret_cast<const device uint2*>(wp + 32u);
        }
        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(wl[p], scv[p], biv[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(sp0 + k0, ct_a, 0);
        if (live1) hc_q8_load_a_pair(sp1 + k0, ct_a, 4);
        mm.run(ct_a, ct_b, acc);

        #pragma clang loop unroll(full)
        for (int p = 0; p < 4; ++p) {
            vec<T, 4> lo;
            vec<T, 4> hi;
            hc_q8_deq8_t(wh[p], scv[p], biv[p], lo, hi);
            #pragma clang loop unroll(full)
            for (short c = 0; c < 4; ++c) {
                ct_b[p * 4 + c] = lo[c];
                ct_b[16 + p * 4 + c] = hi[c];
            }
        }
        if (live0) hc_q8_load_a_pair(sp0 + k0 + 32u, ct_a, 0);
        if (live1) hc_q8_load_a_pair(sp1 + k0 + 32u, ct_a, 4);
        mm.run(ct_a, ct_b, acc);
    }

    const uint q4 = uint(sc.x) >> 2u;
#if K_SGS == 1
    threadgroup float4 tg_p[NPAIRS][ROWS][4];
    const uint dc = d0 + uint(sc.x);
    if (live0) {
        const size_t nb = (size_t)r0 * HCD + (size_t)s_base * D + dc;
        const float4 g0 = 1.0f / (1.0f + metal::exp(-float4(acc[0], acc[1], acc[2], acc[3])));
        const float4 g1 = 1.0f / (1.0f + metal::exp(-float4(acc[8], acc[9], acc[10], acc[11])));
        tg_p[pair][r0][q4] = g0 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb))
                           + g1 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb + D));
    }
    if (live1) {
        const size_t nb = (size_t)r1 * HCD + (size_t)s_base * D + dc;
        const float4 g0 = 1.0f / (1.0f + metal::exp(-float4(acc[4], acc[5], acc[6], acc[7])));
        const float4 g1 = 1.0f / (1.0f + metal::exp(-float4(acc[12], acc[13], acc[14], acc[15])));
        tg_p[pair][r1][q4] = g0 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb))
                           + g1 * float4(*reinterpret_cast<const device vec<T, 4>*>(normed + nb + D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(ROWS) * 4u; idx += TOTAL_SGS * 32u) {
        const uint gm = idx >> 2u;
        const uint gq = idx & 3u;
        float4 sum = tg_p[0][gm][gq];
        #pragma unroll
        for (uint pr = 1u; pr < NPAIRS; ++pr) {
            sum += tg_p[pr][gm][gq];
        }
        *reinterpret_cast<device vec<T, 4>*>(mixed + (size_t)gm * D + d0 + gq * 4u) = vec<T, 4>(sum * INV_HC);
    }
#else
    threadgroup float4 tg_k[HC][K_SGS][ROWS][4];
    if (live0) {
        tg_k[s_base + 0u][ksg][r0][q4] = float4(acc[0], acc[1], acc[2], acc[3]);
        tg_k[s_base + 1u][ksg][r0][q4] = float4(acc[8], acc[9], acc[10], acc[11]);
    }
    if (live1) {
        tg_k[s_base + 0u][ksg][r1][q4] = float4(acc[4], acc[5], acc[6], acc[7]);
        tg_k[s_base + 1u][ksg][r1][q4] = float4(acc[12], acc[13], acc[14], acc[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < uint(ROWS) * 4u; idx += TOTAL_SGS * 32u) {
        const uint gm = idx >> 2u;
        const uint gq = idx & 3u;
        const uint dc = d0 + gq * 4u;
        float4 sum(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < uint(HC); ++s) {
            float4 dot4(0.0f);
            #pragma clang loop unroll(full)
            for (uint k = 0u; k < uint(K_SGS); ++k) {
                dot4 += tg_k[s][k][gm][gq];
            }
            const float4 g4 = 1.0f / (1.0f + metal::exp(-dot4));
            const float4 n4 = float4(*reinterpret_cast<const device vec<T, 4>*>(
                normed + (size_t)gm * HCD + (size_t)s * D + dc));
            sum = fma(g4, n4, sum);
        }
        *reinterpret_cast<device vec<T, 4>*>(mixed + (size_t)gm * D + dc) = vec<T, 4>(sum * INV_HC);
    }
#endif
"""


# ---------------------------------------------------------------------------
# Wide (M = 17..64) Class-A Exact Path
# Reuses hc_verify_read's exact norm, sigmoid lookup tables, and stream-dtype
# rounding epilogues paired with stock-shape mx.quantized_matmul calls (6
# launches with inject, 5 without; M1-M5 and Metal 2.3+ safe).
# ---------------------------------------------------------------------------


def _eps_literal(eps: float) -> str:
    return format(float(np.float32(eps)), ".9e") + "f"


def _up_lanes_per_col(lowrank: int) -> int:
    ng = int(lowrank) // GROUP_SIZE
    if ng % 4 == 0:
        return 16
    if ng % 2 == 0:
        return 8
    return 4


def _fused_l1_nr(rows: int) -> int:
    """Choose output rows per threadgroup for Launch 1 without spilling registers.

    ``NR=2`` keeps 130 TGs (3.25 TGs/core on 40-core M5 Max) with zero spills
    across ``M <= 8`` (empirically 0.31-0.54 ms faster/rd than ``NR=4`` on
    Qwen4-35B-A3B). Override row threshold via ``MTPLX_HC_Q8_NR2_MAX_ROWS``
    (default ``8``), or force exact rows/TG with ``MTPLX_QWEN4_HC_VERIFY_Q8_NR``
    (1, 2, or 4).
    """
    raw = os.environ.get("MTPLX_QWEN4_HC_VERIFY_Q8_NR", "").strip()
    if raw in ("1", "2", "4"):
        return int(raw)
    return 2 if int(rows) <= hc_verify_q8_nr2_max_rows() else 1


def _down_unroll2(rows: int) -> int:
    """Return 1 to enable 2-group K-unroll in 3-launch down GEMV for ``rows``."""
    return 1 if int(rows) <= hc_verify_q8_nr2_max_rows() else 0


def _down_sg_per_tg(rows: int) -> int:
    """Return simdgroups/TG for portable 3-launch down GEMV (<= 128 threads)."""
    return 2 if 6 <= int(rows) <= 9 else _DOWN_SG_PER_TG


def _fused_l2_lanes_per_col(lowrank: int) -> int:
    """Use 4 lanes/col (8 cols/TG) for 2-launch Q8 Up+Mix across all lowrank % 64 == 0."""
    _ = lowrank
    return 4


def hc_verify_q8_2launch_enabled() -> bool:
    """Return True unless ``MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH=0`` disables 2-launch."""
    return env_bool(ENV_2LAUNCH, default=True)


def hc_verify_q8_nax_min_rows() -> int:
    """Return minimum verify rows for the Apple10+ NAX 4-launch Q8 path.

    Controlled by ``MTPLX_HC_Q8_NAX_MIN_ROWS`` (default ``9``, keeping 2-launch
    at ``M=1..2``, portable 3-launch at ``M=3..6``, 3-launch hybrid NAX-up at
    ``M=7..8`` with zero extra launches, and NAX 4-launch at ``M=9..16``).
    Clamped to ``[MIN_ROWS, _SMALL_MAX_ROWS + 1]``.
    """
    raw = os.environ.get(ENV_NAX_MIN_ROWS, "").strip()
    if not raw:
        return DEFAULT_NAX_MIN_ROWS
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_NAX_MIN_ROWS
    return max(MIN_ROWS, min(val, _SMALL_MAX_ROWS + 1))


def hc_verify_q8_nax_enabled() -> bool:
    """Return True when the Apple10+ Metal 4.0 NAX Q8 verify path is enabled."""
    return (
        env_bool(ENV_NAX, default=True)
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
        and bool(nax_detect.nax_available())
    )


def _resolve_q8_route(
    rows: int,
    *,
    use_2launch: Optional[bool] = None,
) -> tuple[bool, bool, bool]:
    """Return ``(use_2launch, use_nax_4launch, use_nax_up_3launch)`` for ``rows``."""
    rows_i = int(rows)
    if rows_i > _SMALL_MAX_ROWS:
        return (False, False, False)
    if use_2launch is not None:
        return (bool(use_2launch), False, False)
    raw_2l = os.environ.get(ENV_2LAUNCH, "").strip()
    if raw_2l:
        return (hc_verify_q8_2launch_enabled(), False, False)
    if hc_verify_q8_nax_enabled():
        nax_min = hc_verify_q8_nax_min_rows()
        if rows_i >= nax_min:
            return (False, True, False)
        if nax_min <= _SMALL_MAX_ROWS and rows_i >= DEFAULT_NAX_UP_MIN_ROWS:
            return (False, False, True)
    return (rows_i <= DEFAULT_2LAUNCH_MAX_ROWS, False, False)


def hc_verify_q8_dispatch_count(
    rows: int,
    *,
    use_2launch: Optional[bool] = None,
    has_inject: bool = True,
) -> int:
    """Return the exact Metal dispatch count per Q8 verify read for ``rows``."""
    if int(rows) > _SMALL_MAX_ROWS:
        return 6 if has_inject else 5
    fused, use_nax, _ = _resolve_q8_route(rows, use_2launch=use_2launch)
    if fused:
        return 2
    return 4 if use_nax else 3


def _nax_down_layout(
    hc: int, hidden: int, lowrank: int, rows: int, has_inject: bool
) -> tuple[int, int]:
    """Return ``(n_sgs, sk)`` keeping threads <= 256 and TG SRAM <= 24 KiB."""
    ng = (int(hc) * int(hidden)) // GROUP_SIZE
    n_total = int(lowrank) + (int(hc) if has_inject else 0)
    n_tiles = (n_total + 31) // 32
    target_sk = 8 if n_tiles <= 12 else (4 if n_tiles <= 24 else 2)
    sk = max(1, min(target_sk, ng))
    gps = (ng + sk - 1) // sk
    for cand in (8, 4, 2, 1):
        if (
            cand <= gps
            and cand * 32 <= _NAX_MAX_TG_THREADS
            and cand * int(rows) * 32 * 4 <= _NAX_MAX_TG_BYTES
        ):
            return cand, sk
    return 1, sk


def _nax_up_ksgs(hc: int, lowrank: int, rows: int) -> int:
    """Return K-split simdgroups per stream pair keeping threads <= 256 and SRAM <= 24 KiB."""
    ng = int(lowrank) // GROUP_SIZE
    npairs = int(hc) // 2
    for cand in (4, 2):
        if (
            cand <= ng
            and npairs * cand * 32 <= _NAX_MAX_TG_THREADS
            and int(hc) * cand * int(rows) * 64 <= _NAX_MAX_TG_BYTES
        ):
            return cand
    return 1


def hc_verify_q8_supported(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    dtype: mx.Dtype,
) -> bool:
    """Return True when the multi-row 8-bit verify read kernels support this call.

    Supports ``hc in (2, 4, 8)``, ``hidden % 64 == 0``, ``lowrank % 64 == 0``,
    ``1 <= rows <= 64``, and ``dtype in (mx.bfloat16, mx.float16)``, covering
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
def _fused_l1_kernel_cached(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    eps_lit: str,
    pending: bool,
    has_inject: bool,
    nr: int,
):
    hcd = hc * hidden
    n_total = lowrank + (hc if has_inject else 0)
    header = (
        _HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int K = {hcd};\n"
        + f"constant constexpr int NG = {hcd // GROUP_SIZE};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int N_TOTAL = {n_total};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"constant constexpr float NORM_EPS = {eps_lit};\n"
        + f"#define NR {int(nr)}\n"
        + f"#define HC_PENDING {1 if pending else 0}\n"
        + f"#define HC_HAS_INJECT {1 if has_inject else 0}\n"
    )
    inputs = (
        ["x", "gamma", "w1_q", "w1_s", "w1_b", "block_out", "inject_in"]
        if pending
        else ["x", "gamma", "w1_q", "w1_s", "w1_b"]
    )
    outputs = ["small_out"]
    if has_inject:
        outputs.append("inject_out")
    outputs.append("inv_rms_out")
    if pending:
        outputs.append("written")
    eps_tag = eps_lit.replace(".", "_").replace("-", "m").replace("+", "p")
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_hc_verify_q8_fused_pending_norm_proj_"
            f"h{hc}_d{hidden}_r{lowrank}_m{rows}_nr{int(nr)}_e{eps_tag}_p{int(pending)}_i{int(has_inject)}"
        ),
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_FUSED_L1_SOURCE,
        ensure_row_contiguous=True,
    )


def _fused_l1_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    eps_lit: str,
    pending: bool,
    has_inject: bool,
    nr: Optional[int] = None,
):
    eff_nr = _fused_l1_nr(rows) if nr is None else int(nr)
    return _fused_l1_kernel_cached(
        hc, hidden, lowrank, rows, eps_lit, pending, has_inject, eff_nr
    )


_fused_l1_kernel.cache_clear = _fused_l1_kernel_cached.cache_clear  # type: ignore[attr-defined]
_fused_l1_kernel.cache_info = _fused_l1_kernel_cached.cache_info  # type: ignore[attr-defined]


@lru_cache(maxsize=None)
def _fused_l2_kernel(hc: int, hidden: int, lowrank: int, rows: int):
    lpc = _fused_l2_lanes_per_col(lowrank)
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
        name=f"mtplx_hc_verify_q8_fused_up_mix_h{hc}_d{hidden}_r{lowrank}_m{rows}_l{lpc}",
        input_names=["small_in", "stream_in", "gamma", "inv_rms_in", "w2_q", "w2_s", "w2_b"],
        output_names=["mixed"],
        header=header,
        source=_FUSED_L2_SOURCE,
        ensure_row_contiguous=True,
    )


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
def _down_kernel_cached(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    has_inject: bool,
    unroll2: int,
    sg_per_tg: int,
):
    hcd = hc * hidden
    n_total = lowrank + (hc if has_inject else 0)
    header = (
        _HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int K = {hcd};\n"
        + f"constant constexpr int NG = {hcd // GROUP_SIZE};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int N_TOTAL = {n_total};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"#define SG_PER_TG {int(sg_per_tg)}\n"
        + f"#define HC_HAS_INJECT {1 if has_inject else 0}\n"
        + f"#define HC_DOWN_UNROLL2 {int(unroll2)}\n"
    )
    outputs = ["small_out", "inject_out"] if has_inject else ["small_out"]
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_hc_verify_q8_down_h{hc}_d{hidden}_r{lowrank}_"
            f"m{rows}_u{int(unroll2)}_sg{int(sg_per_tg)}_i{int(has_inject)}"
        ),
        input_names=["normed", "w1_q", "w1_s", "w1_b"],
        output_names=outputs,
        header=header,
        source=_DOWN_SOURCE,
        ensure_row_contiguous=True,
    )


def _down_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    has_inject: bool,
    unroll2: Optional[int] = None,
    sg_per_tg: Optional[int] = None,
):
    eff_u2 = _down_unroll2(rows) if unroll2 is None else int(bool(unroll2))
    eff_sg = _down_sg_per_tg(rows) if sg_per_tg is None else int(sg_per_tg)
    return _down_kernel_cached(hc, hidden, lowrank, rows, has_inject, eff_u2, eff_sg)


_down_kernel.cache_clear = _down_kernel_cached.cache_clear  # type: ignore[attr-defined]
_down_kernel.cache_info = _down_kernel_cached.cache_info  # type: ignore[attr-defined]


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


@lru_cache(maxsize=None)
def _nax_down_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    has_inject: bool,
    n_sgs: int,
    sk: int,
):
    hcd = hc * hidden
    n_total = lowrank + (hc if has_inject else 0)
    header = (
        _NAX_HEADER
        + f"constant constexpr int K = {hcd};\n"
        + f"constant constexpr int NG = {hcd // GROUP_SIZE};\n"
        + f"constant constexpr int N_TOTAL = {n_total};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr int N_SGS = {int(n_sgs)};\n"
        + f"constant constexpr int SK = {int(sk)};\n"
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_hc_verify_q8_nax_down_h{hc}_d{hidden}_r{lowrank}_"
            f"m{rows}_s{int(n_sgs)}_k{int(sk)}_i{int(has_inject)}"
        ),
        input_names=["normed", "w1_q", "w1_s", "w1_b"],
        output_names=["down_partials"],
        header=header,
        source=_NAX_DOWN_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _nax_reduce_kernel(
    hc: int,
    lowrank: int,
    rows: int,
    has_inject: bool,
    sk: int,
):
    n_total = lowrank + (hc if has_inject else 0)
    header = (
        _HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int N_TOTAL = {n_total};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr int SK = {int(sk)};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"#define HC_HAS_INJECT {1 if has_inject else 0}\n"
    )
    outputs = ["small_out", "inject_out"] if has_inject else ["small_out"]
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_hc_verify_q8_nax_reduce_h{hc}_r{lowrank}_"
            f"m{rows}_k{int(sk)}_i{int(has_inject)}"
        ),
        input_names=["down_partials"],
        output_names=outputs,
        header=header,
        source=_NAX_REDUCE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=None)
def _nax_up_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    k_sgs: int,
):
    header = (
        _NAX_HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int HCD = {hc * hidden};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int NG = {lowrank // GROUP_SIZE};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"#define K_SGS {int(k_sgs)}\n"
    )
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_hc_verify_q8_nax_up_h{hc}_d{hidden}_r{lowrank}_"
            f"m{rows}_k{int(k_sgs)}"
        ),
        input_names=["small_in", "normed", "w2_q", "w2_s", "w2_b"],
        output_names=["mixed"],
        header=header,
        source=_NAX_UP_SOURCE,
        ensure_row_contiguous=True,
    )


def is_prequantized_q8_g64_linear(mod: Any) -> bool:
    """Return True when ``mod`` is an affine 8-bit group-64 bias-free QuantizedLinear."""
    if mod is None:
        return False
    scales = getattr(mod, "scales", None)
    biases = getattr(mod, "biases", None)
    weight = getattr(mod, "weight", None)
    if scales is None or biases is None or weight is None:
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    if int(getattr(mod, "bits", -1)) != BITS or int(getattr(mod, "group_size", -1)) != GROUP_SIZE:
        return False
    if str(getattr(mod, "mode", "affine")) != "affine":
        return False
    if weight.dtype != mx.uint32:
        return False
    if scales.dtype not in SUPPORTED_DTYPES or biases.dtype != scales.dtype:
        return False
    return weight.ndim == 2 and scales.ndim == 2 and biases.ndim == 2


def is_prequantized_q8_g64_module(
    module: Any,
    *,
    allow_requant_inject: Optional[bool] = None,
) -> bool:
    """Return True when a ``GatedResidual`` module carries pre-quantized 8b/g64 mixers.

    On the default lossless checkpoint-native route (``MTPLX_QWEN4_HC_VERIFY_Q8``
    unset/0), ``input_mix_weight_down``, ``input_mix_weight_up``, AND optional
    ``block_inject_weight`` must ALL already be affine ``8b/g64``
    ``QuantizedLinear`` layers sharing the same BF16/FP16 scale dtype (zero
    silent re-quantization of dense injection weights). A dense BF16/FP16
    ``block_inject_weight`` is admitted only when explicit opt-in
    ``MTPLX_QWEN4_HC_VERIFY_Q8=1`` (or ``allow_requant_inject=True``) is set.
    """
    down_mod = getattr(module, "input_mix_weight_down", None)
    up_mod = getattr(module, "input_mix_weight_up", None)
    if not (is_prequantized_q8_g64_linear(down_mod) and is_prequantized_q8_g64_linear(up_mod)):
        return False
    dtype = down_mod.scales.dtype
    if up_mod.scales.dtype != dtype:
        return False
    try:
        has_inject = "block_inject_weight" in module
    except TypeError:
        has_inject = getattr(module, "block_inject_weight", None) is not None
    if has_inject:
        inject_mod = getattr(module, "block_inject_weight", None)
        if inject_mod is None or getattr(inject_mod, "bias", None) is not None:
            return False
        if hasattr(inject_mod, "scales") and getattr(inject_mod, "scales", None) is not None:
            if not is_prequantized_q8_g64_linear(inject_mod) or inject_mod.scales.dtype != dtype:
                return False
        else:
            allow = (
                hc_verify_q8_requant_enabled()
                if allow_requant_inject is None
                else bool(allow_requant_inject)
            )
            if not allow:
                return False
            w = getattr(inject_mod, "weight", None)
            if w is None or w.dtype != dtype or w.ndim != 2:
                return False
    return True


def _extract_q8_g64_triplet(
    mod: Any,
    expected_rows: int,
    expected_cols: int,
    dtype: mx.Dtype,
    label: str,
    *,
    allow_requant: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    """Return ``(q, scales, biases)`` for a pre-quantized 8b/g64 linear (or dense if opted in)."""
    if hasattr(mod, "scales") and getattr(mod, "scales", None) is not None:
        if not is_prequantized_q8_g64_linear(mod):
            raise ValueError(
                f"prepare_q8_verify_pack only accepts affine 8-bit group_size=64 quantized "
                f"{label} weights (got bits={getattr(mod, 'bits', None)}, "
                f"group_size={getattr(mod, 'group_size', None)}, "
                f"mode={getattr(mod, 'mode', None)!r})"
            )
        w_q, w_s, w_b = mod.weight, mod.scales, mod.biases
        exp_q = (expected_rows, expected_cols // 4)
        exp_g = (expected_rows, expected_cols // GROUP_SIZE)
        if tuple(int(s) for s in w_q.shape) != exp_q or w_q.dtype != mx.uint32:
            raise ValueError(
                f"{label} quantized weight mismatch: expected {exp_q} uint32, "
                f"got {tuple(w_q.shape)} {w_q.dtype}"
            )
        if (
            tuple(int(s) for s in w_s.shape) != exp_g
            or tuple(int(s) for s in w_b.shape) != exp_g
            or w_s.dtype != dtype
            or w_b.dtype != dtype
        ):
            raise ValueError(
                f"{label} scale/bias mismatch: expected {exp_g} {dtype}, "
                f"got {tuple(w_s.shape)} {w_s.dtype} / {tuple(w_b.shape)} {w_b.dtype}"
            )
        return w_q, w_s, w_b

    if not allow_requant:
        raise ValueError(
            f"prepare_q8_verify_pack refuses to silently re-quantize dense {label} weights "
            f"on the lossless pre-quantized Q8 route; set {ENV_OPT_IN}=1 to opt in"
        )
    if getattr(mod, "bias", None) is not None:
        raise ValueError(f"prepare_q8_verify_pack does not support biased {label} linear")
    w = mod.weight
    if tuple(int(s) for s in w.shape) != (expected_rows, expected_cols) or w.dtype != dtype:
        raise ValueError(
            f"{label} weight mismatch: expected ({expected_rows}, {expected_cols}) {dtype}, "
            f"got {tuple(w.shape)} {w.dtype}"
        )
    return mx.quantize(w, group_size=GROUP_SIZE, bits=BITS)


def prepare_q8_verify_pack(
    module: Any,
    *,
    check_device: bool = True,
    allow_requant: Optional[bool] = None,
) -> tuple:
    """Pack a ``GatedResidual`` module's read weights into an 8-bit affine pack.

    Supports both:
    - **Unquantized BF16/FP16** ``GatedResidual`` layers (quantizes once with
      ``group_size=64, bits=8`` when allowed, leaving original module weights
      untouched for prefill).
    - **Pre-quantized affine 8b/g64** ``nn.QuantizedLinear`` layers (passes
      ``(weight, scales, biases)`` straight into the fused 2-launch verify pack
      with zero re-quantization error). When any sub-linear (such as
      ``block_inject_weight``) is still dense BF16/FP16, re-quantizing it is
      refused unless ``MTPLX_QWEN4_HC_VERIFY_Q8=1`` (or ``allow_requant=True``)
      is set.

    Returns ``(w1_q, w1_s, w1_b, w2_q, w2_s, w2_b)``.
    """
    down_mod = getattr(module, "input_mix_weight_down", None)
    up_mod = getattr(module, "input_mix_weight_up", None)
    if down_mod is None or up_mod is None:
        raise ValueError("module must expose input_mix_weight_down and input_mix_weight_up")

    hc = int(module.hc_count)
    hidden = int(module.hidden_size)
    lowrank = int(down_mod.weight.shape[0])
    down_is_q = hasattr(down_mod, "scales") and getattr(down_mod, "scales", None) is not None
    up_is_q = hasattr(up_mod, "scales") and getattr(up_mod, "scales", None) is not None
    if down_is_q and not is_prequantized_q8_g64_linear(down_mod):
        raise ValueError(
            f"prepare_q8_verify_pack expects unquantized BF16/FP16 or affine 8b/g64 mixer weights "
            f"(down bits={getattr(down_mod, 'bits', None)}, group_size={getattr(down_mod, 'group_size', None)})"
        )
    if up_is_q and not is_prequantized_q8_g64_linear(up_mod):
        raise ValueError(
            f"prepare_q8_verify_pack expects unquantized BF16/FP16 or affine 8b/g64 mixer weights "
            f"(up bits={getattr(up_mod, 'bits', None)}, group_size={getattr(up_mod, 'group_size', None)})"
        )
    dtype = down_mod.scales.dtype if down_is_q else down_mod.weight.dtype

    if check_device:
        supported = hc_verify_q8_supported(hc, hidden, lowrank, MIN_ROWS, dtype)
    else:
        supported = (
            hc in SUPPORTED_HC
            and hidden > 0
            and (hidden % GROUP_SIZE) == 0
            and lowrank > 0
            and (lowrank % GROUP_SIZE) == 0
            and dtype in SUPPORTED_DTYPES
        )
    if not supported:
        raise ValueError(
            f"hc_verify_read_q8 pack unsupported for hc={hc}, hidden={hidden}, "
            f"lowrank={lowrank}, dtype={dtype}"
        )

    hcd = hc * hidden
    try:
        has_inject = "block_inject_weight" in module
    except TypeError:
        has_inject = getattr(module, "block_inject_weight", None) is not None
    inject_mod = getattr(module, "block_inject_weight", None) if has_inject else None
    inj_is_q = (
        inject_mod is not None
        and hasattr(inject_mod, "scales")
        and getattr(inject_mod, "scales", None) is not None
    )

    if not down_is_q and not up_is_q and not inj_is_q:
        if allow_requant is False:
            raise ValueError(
                f"prepare_q8_verify_pack refuses to re-quantize dense weights when "
                f"allow_requant=False; set {ENV_OPT_IN}=1 to opt in"
            )
        # Pure unquantized BF16/FP16 path (preserves original single concat+quantize).
        down = down_mod.weight
        up = up_mod.weight
        if tuple(int(s) for s in down.shape) != (lowrank, hcd):
            raise ValueError(
                f"down weight shape mismatch: expected ({lowrank}, {hcd}), got {tuple(down.shape)}"
            )
        if tuple(int(s) for s in up.shape) != (hcd, lowrank) or up.dtype != dtype:
            raise ValueError(
                f"up weight mismatch: expected ({hcd}, {lowrank}) {dtype}, got {tuple(up.shape)} {up.dtype}"
            )
        if has_inject:
            assert inject_mod is not None
            inject = inject_mod.weight
            if tuple(int(s) for s in inject.shape) != (hc, hcd) or inject.dtype != dtype:
                raise ValueError(
                    f"inject weight mismatch: expected ({hc}, {hcd}) {dtype}, "
                    f"got {tuple(inject.shape)} {inject.dtype}"
                )
            w1 = mx.concatenate([down, inject], axis=0)
        else:
            w1 = down
        w1_q, w1_s, w1_b = mx.quantize(w1, group_size=GROUP_SIZE, bits=BITS)
        w2_q, w2_s, w2_b = mx.quantize(up, group_size=GROUP_SIZE, bits=BITS)
    else:
        # Direct pre-quantized affine 8b/g64 path: zero re-quantization unless
        # explicit opt-in MTPLX_QWEN4_HC_VERIFY_Q8=1 (or allow_requant=True).
        allow_mixed_requant = (
            hc_verify_q8_requant_enabled() if allow_requant is None else bool(allow_requant)
        )
        dq, ds, db = _extract_q8_g64_triplet(
            down_mod, lowrank, hcd, dtype, "down", allow_requant=allow_mixed_requant
        )
        w2_q, w2_s, w2_b = _extract_q8_g64_triplet(
            up_mod, hcd, lowrank, dtype, "up", allow_requant=allow_mixed_requant
        )
        if has_inject:
            assert inject_mod is not None
            iq, is_, ib = _extract_q8_g64_triplet(
                inject_mod, hc, hcd, dtype, "inject", allow_requant=allow_mixed_requant
            )
            w1_q = mx.concatenate([dq, iq], axis=0)
            w1_s = mx.concatenate([ds, is_], axis=0)
            w1_b = mx.concatenate([db, ib], axis=0)
        else:
            w1_q, w1_s, w1_b = dq, ds, db

    pack = tuple(mx.contiguous(t) for t in (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b))
    mx.eval(*pack)
    if dtype in SUPPORTED_DTYPES:
        from mtplx.kernels import hc_verify_read

        hc_verify_read.sigmoid_table(dtype)
    return pack


def _run_verify_q8_2launch(
    x_2d: mx.array,
    gamma: mx.array,
    pack: tuple,
    *,
    hyper: mx.array,
    lead: tuple[int, ...],
    rows: int,
    hc: int,
    hidden: int,
    lowrank: int,
    eps_lit: str,
    dtype: mx.Dtype,
    pending_block_out: Optional[mx.array],
    pending_inject: Optional[mx.array],
    has_inject: bool,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    pending = pending_block_out is not None
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    hcd = hc * hidden
    n_total = lowrank + (hc if has_inject else 0)
    nr = _fused_l1_nr(rows)
    n_tgs = (n_total + nr - 1) // nr
    l1_threads = hc * 32

    kl1 = _fused_l1_kernel(hc, hidden, lowrank, rows, eps_lit, pending, has_inject, nr=nr)
    l1_inputs = [x_2d, gamma, w1_q, w1_s, w1_b]
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        l1_inputs.append(pending_block_out.reshape((rows, hidden)))
        l1_inputs.append(pending_inject.reshape((rows, hc)))

    out_shapes: list[tuple[int, int]] = [(rows, lowrank)]
    out_dtypes: list[mx.Dtype] = [dtype]
    if has_inject:
        out_shapes.append((rows, hc))
        out_dtypes.append(dtype)
    out_shapes.append((rows, hc))
    out_dtypes.append(mx.float32)
    if pending:
        out_shapes.append((rows, hcd))
        out_dtypes.append(dtype)

    # Launch 1: Fused optional pending write + grouped RMSNorm + Down/Inject Q8 projection
    l1_outs = kl1(
        inputs=l1_inputs,
        template=[("T", dtype)],
        grid=(n_tgs * l1_threads, 1, 1),
        threadgroup=(l1_threads, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )

    idx = 0
    small_2d = l1_outs[idx]
    idx += 1
    inject_out: Optional[mx.array]
    if has_inject:
        inject_out = l1_outs[idx].reshape((*lead, hc))
        idx += 1
    else:
        inject_out = None
    inv_rms_2d = l1_outs[idx]
    idx += 1
    if pending:
        stream_2d = l1_outs[idx]
        stream_out = stream_2d.reshape(hyper.shape)
    else:
        stream_2d = x_2d
        stream_out = hyper

    # Launch 2: Stream-parallel multi-row 8-bit affine Up + Mix GEMV
    lpc = _fused_l2_lanes_per_col(lowrank)
    cols_per_tg = 32 // lpc
    up_tgs = (hidden + cols_per_tg - 1) // cols_per_tg
    up_threads = hc * 32
    kl2 = _fused_l2_kernel(hc, hidden, lowrank, rows)
    (mixed_2d,) = kl2(
        inputs=[small_2d, stream_2d, gamma, inv_rms_2d, w2_q, w2_s, w2_b],
        template=[("T", dtype)],
        grid=(up_tgs * up_threads, 1, 1),
        threadgroup=(up_threads, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )
    mixed_out = mixed_2d.reshape((*lead, hidden))
    return mixed_out, stream_out, inject_out


def _run_verify_q8_3launch(
    x_2d: mx.array,
    gamma: mx.array,
    pack: tuple,
    *,
    hyper: mx.array,
    lead: tuple[int, ...],
    rows: int,
    hc: int,
    hidden: int,
    lowrank: int,
    eps_lit: str,
    dtype: mx.Dtype,
    pending_block_out: Optional[mx.array],
    pending_inject: Optional[mx.array],
    has_inject: bool,
    use_nax_up: bool = False,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    pending = pending_block_out is not None
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    hcd = hc * hidden

    # Kernel 1: Grouped RMSNorm (+ optional fused pending residual write)
    knorm = _norm_kernel(hc, hidden, eps_lit, pending)
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        blk_2d = pending_block_out.reshape((rows, hidden))
        inj_2d = pending_inject.reshape((rows, hc))
        written_2d, normed_2d = knorm(
            inputs=[x_2d, blk_2d, inj_2d, gamma],
            template=[("T", dtype)],
            grid=(rows * hc * _NORM_THREADS, 1, 1),
            threadgroup=(_NORM_THREADS, 1, 1),
            output_shapes=[(rows, hcd), (rows, hcd)],
            output_dtypes=[dtype, dtype],
        )
        stream_out = written_2d.reshape(hyper.shape)
    else:
        (normed_2d,) = knorm(
            inputs=[x_2d, gamma],
            template=[("T", dtype)],
            grid=(rows * hc * _NORM_THREADS, 1, 1),
            threadgroup=(_NORM_THREADS, 1, 1),
            output_shapes=[(rows, hcd)],
            output_dtypes=[dtype],
        )
        stream_out = hyper

    # Kernel 2: Multi-row 8-bit affine Down (+ optional Inject) GEMV
    n_total = lowrank + (hc if has_inject else 0)
    sg_per_tg = _down_sg_per_tg(rows)
    down_threads = sg_per_tg * 32
    unroll2 = _down_unroll2(rows)
    kdown = _down_kernel(
        hc, hidden, lowrank, rows, has_inject, unroll2=unroll2, sg_per_tg=sg_per_tg
    )
    if has_inject:
        small_2d, inject_2d = kdown(
            inputs=[normed_2d, w1_q, w1_s, w1_b],
            template=[("T", dtype)],
            grid=(n_total * down_threads, 1, 1),
            threadgroup=(down_threads, 1, 1),
            output_shapes=[(rows, lowrank), (rows, hc)],
            output_dtypes=[dtype, dtype],
        )
        inject_out: Optional[mx.array] = inject_2d.reshape((*lead, hc))
    else:
        (small_2d,) = kdown(
            inputs=[normed_2d, w1_q, w1_s, w1_b],
            template=[("T", dtype)],
            grid=(n_total * down_threads, 1, 1),
            threadgroup=(down_threads, 1, 1),
            output_shapes=[(rows, lowrank)],
            output_dtypes=[dtype],
        )
        inject_out = None

    # Kernel 3: Stream-parallel multi-row 8-bit affine Up + Mix (NAX at M=7..8 on Apple10+)
    if use_nax_up:
        k_sgs = _nax_up_ksgs(hc, lowrank, rows)
        up_threads = (hc // 2) * k_sgs * 32
        up_tgs = hidden // 16
        kup = _nax_up_kernel(hc, hidden, lowrank, rows, k_sgs)
    else:
        lpc = _up_lanes_per_col(lowrank)
        cols_per_tg = 32 // lpc
        up_tgs = (hidden + cols_per_tg - 1) // cols_per_tg
        up_threads = hc * 32
        kup = _up_kernel(hc, hidden, lowrank, rows)
    (mixed_2d,) = kup(
        inputs=[small_2d, normed_2d, w2_q, w2_s, w2_b],
        template=[("T", dtype)],
        grid=(up_tgs * up_threads, 1, 1),
        threadgroup=(up_threads, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )
    mixed_out = mixed_2d.reshape((*lead, hidden))
    return mixed_out, stream_out, inject_out


def _run_verify_q8_nax(
    x_2d: mx.array,
    gamma: mx.array,
    pack: tuple,
    *,
    hyper: mx.array,
    lead: tuple[int, ...],
    rows: int,
    hc: int,
    hidden: int,
    lowrank: int,
    eps_lit: str,
    dtype: mx.Dtype,
    pending_block_out: Optional[mx.array],
    pending_inject: Optional[mx.array],
    has_inject: bool,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    pending = pending_block_out is not None
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    hcd = hc * hidden

    # Kernel 1: Grouped RMSNorm (+ optional bit-exact fused pending residual write)
    knorm = _norm_kernel(hc, hidden, eps_lit, pending)
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        blk_2d = pending_block_out.reshape((rows, hidden))
        inj_2d = pending_inject.reshape((rows, hc))
        written_2d, normed_2d = knorm(
            inputs=[x_2d, blk_2d, inj_2d, gamma],
            template=[("T", dtype)],
            grid=(rows * hc * _NORM_THREADS, 1, 1),
            threadgroup=(_NORM_THREADS, 1, 1),
            output_shapes=[(rows, hcd), (rows, hcd)],
            output_dtypes=[dtype, dtype],
        )
        stream_out = written_2d.reshape(hyper.shape)
    else:
        (normed_2d,) = knorm(
            inputs=[x_2d, gamma],
            template=[("T", dtype)],
            grid=(rows * hc * _NORM_THREADS, 1, 1),
            threadgroup=(_NORM_THREADS, 1, 1),
            output_shapes=[(rows, hcd)],
            output_dtypes=[dtype],
        )
        stream_out = hyper

    # Kernel 2: Straggler-free split-K NAX Down (+ optional Inject) projection
    n_total = lowrank + (hc if has_inject else 0)
    n_tiles = (n_total + 31) // 32
    n_sgs, sk = _nax_down_layout(hc, hidden, lowrank, rows, has_inject)
    down_threads = n_sgs * 32
    kdown = _nax_down_kernel(hc, hidden, lowrank, rows, has_inject, n_sgs, sk)
    (down_partials,) = kdown(
        inputs=[normed_2d, w1_q, w1_s, w1_b],
        template=[("T", dtype)],
        grid=(n_tiles * sk * down_threads, 1, 1),
        threadgroup=(down_threads, 1, 1),
        output_shapes=[(sk, rows, n_total)],
        output_dtypes=[mx.float32],
    )

    # Kernel 3: Coalesced split-K reduction + SiLU / 2*sigmoid gating
    red_threads = 128
    red_grid = ((rows * n_total + red_threads - 1) // red_threads) * red_threads
    kred = _nax_reduce_kernel(hc, lowrank, rows, has_inject, sk)
    if has_inject:
        small_2d, inject_2d = kred(
            inputs=[down_partials],
            template=[("T", dtype)],
            grid=(red_grid, 1, 1),
            threadgroup=(red_threads, 1, 1),
            output_shapes=[(rows, lowrank), (rows, hc)],
            output_dtypes=[dtype, dtype],
        )
        inject_out: Optional[mx.array] = inject_2d.reshape((*lead, hc))
    else:
        (small_2d,) = kred(
            inputs=[down_partials],
            template=[("T", dtype)],
            grid=(red_grid, 1, 1),
            threadgroup=(red_threads, 1, 1),
            output_shapes=[(rows, lowrank)],
            output_dtypes=[dtype],
        )
        inject_out = None

    # Kernel 4: Paired-stream K-split NAX Up + Mix
    k_sgs = _nax_up_ksgs(hc, lowrank, rows)
    up_threads = (hc // 2) * k_sgs * 32
    up_tgs = hidden // 16
    kup = _nax_up_kernel(hc, hidden, lowrank, rows, k_sgs)
    (mixed_2d,) = kup(
        inputs=[small_2d, normed_2d, w2_q, w2_s, w2_b],
        template=[("T", dtype)],
        grid=(up_tgs * up_threads, 1, 1),
        threadgroup=(up_threads, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )
    mixed_out = mixed_2d.reshape((*lead, hidden))
    return mixed_out, stream_out, inject_out


def _run_verify_q8_wide(
    x_2d: mx.array,
    gamma: mx.array,
    pack: tuple,
    *,
    hyper: mx.array,
    lead: tuple[int, ...],
    rows: int,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float,
    eps_lit: str,
    dtype: mx.Dtype,
    pending_block_out: Optional[mx.array],
    pending_inject: Optional[mx.array],
    has_inject: bool,
    sigmoid: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    """Wide (M = 17..64) Class-A exact Q8/g64 path reusing dense sigmoid LUT and stream rounding.

    Executes 6 launches with inject (5 without): bit-exact grouped RMSNorm ->
    stock-shape down/inject ``mx.quantized_matmul`` -> exact stream-dtype gate
    epilogue -> stock-shape up ``mx.quantized_matmul`` -> exact stream-dtype
    ascending stream-mean epilogue.
    """
    from mtplx.kernels import hc_verify_read

    pending = pending_block_out is not None
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    hcd = hc * hidden
    sigmoid_tbl = hc_verify_read.sigmoid_table(dtype) if sigmoid is None else sigmoid
    if sigmoid_tbl.dtype != dtype or int(sigmoid_tbl.size) != 2 * (1 << 16):
        raise ValueError(
            f"sigmoid table must have 131072 {dtype} entries, "
            f"got {tuple(sigmoid_tbl.shape)} {sigmoid_tbl.dtype}"
        )

    # Launch 1: Bit-exact grouped RMSNorm (+ optional fused pending residual write)
    if hc_verify_read.geometry_supported(hc, hidden, lowrank):
        norm_threads = hc_verify_read._THREADS
        knorm = hc_verify_read._norm_kernel(hc, hidden, lowrank, float(eps), pending)
        if pending:
            assert pending_block_out is not None and pending_inject is not None
            norm_inputs = [
                x_2d,
                pending_block_out.reshape((rows, hidden)),
                pending_inject.reshape((rows, hc)),
                gamma,
            ]
            written_2d, normed_2d = knorm(
                inputs=norm_inputs,
                template=[("T", dtype)],
                grid=(rows * hc * norm_threads, 1, 1),
                threadgroup=(norm_threads, 1, 1),
                output_shapes=[(rows, hcd), (rows, hcd)],
                output_dtypes=[dtype, dtype],
            )
            stream_out = written_2d.reshape(hyper.shape)
        else:
            (normed_2d,) = knorm(
                inputs=[x_2d, x_2d, x_2d, gamma],
                template=[("T", dtype)],
                grid=(rows * hc * norm_threads, 1, 1),
                threadgroup=(norm_threads, 1, 1),
                output_shapes=[(rows, hcd)],
                output_dtypes=[dtype],
            )
            stream_out = hyper
    else:
        knorm = _norm_kernel(hc, hidden, eps_lit, pending)
        if pending:
            assert pending_block_out is not None and pending_inject is not None
            blk_2d = pending_block_out.reshape((rows, hidden))
            inj_2d = pending_inject.reshape((rows, hc))
            written_2d, normed_2d = knorm(
                inputs=[x_2d, blk_2d, inj_2d, gamma],
                template=[("T", dtype)],
                grid=(rows * hc * _NORM_THREADS, 1, 1),
                threadgroup=(_NORM_THREADS, 1, 1),
                output_shapes=[(rows, hcd), (rows, hcd)],
                output_dtypes=[dtype, dtype],
            )
            stream_out = written_2d.reshape(hyper.shape)
        else:
            (normed_2d,) = knorm(
                inputs=[x_2d, gamma],
                template=[("T", dtype)],
                grid=(rows * hc * _NORM_THREADS, 1, 1),
                threadgroup=(_NORM_THREADS, 1, 1),
                output_shapes=[(rows, hcd)],
                output_dtypes=[dtype],
            )
            stream_out = hyper

    # Launch 2 (+ Launch 3 when has_inject): Stock-shape Q8/g64 down and inject projections
    # Zero-copy row slices preserve MLX's aligned_N and split-K dispatch bit-for-bit.
    normed_3d = normed_2d.reshape((1, rows, hcd))
    down_raw = mx.quantized_matmul(
        normed_3d,
        w1_q[:lowrank],
        w1_s[:lowrank],
        w1_b[:lowrank],
        transpose=True,
        group_size=GROUP_SIZE,
        bits=BITS,
        mode="affine",
    ).reshape((rows, lowrank))

    # Launch 4: Exact stream-dtype SiLU(down / HC) + optional 2*sigmoid(inject / HC)
    ep_threads = hc_verify_read._THREADS
    total_gate = rows * lowrank + (rows * hc if has_inject else 0)
    gate_grid = ((total_gate + ep_threads - 1) // ep_threads) * ep_threads
    kgate = hc_verify_read._down_gate_inject_kernel(
        hc, hidden, lowrank, float(eps), rows, has_inject
    )
    if has_inject:
        inject_raw = mx.quantized_matmul(
            normed_3d,
            w1_q[lowrank : lowrank + hc],
            w1_s[lowrank : lowrank + hc],
            w1_b[lowrank : lowrank + hc],
            transpose=True,
            group_size=GROUP_SIZE,
            bits=BITS,
            mode="affine",
        ).reshape((rows, hc))
        small_2d, inject_2d = kgate(
            inputs=[down_raw, inject_raw, sigmoid_tbl],
            template=[("T", dtype)],
            grid=(gate_grid, 1, 1),
            threadgroup=(ep_threads, 1, 1),
            output_shapes=[(rows, lowrank), (rows, hc)],
            output_dtypes=[dtype, dtype],
        )
        inject_out: Optional[mx.array] = inject_2d.reshape((*lead, hc))
    else:
        (small_2d,) = kgate(
            inputs=[down_raw, sigmoid_tbl],
            template=[("T", dtype)],
            grid=(gate_grid, 1, 1),
            threadgroup=(ep_threads, 1, 1),
            output_shapes=[(rows, lowrank)],
            output_dtypes=[dtype],
        )
        inject_out = None

    # Launch 5: Stock-shape Q8/g64 up projection
    up_raw = mx.quantized_matmul(
        small_2d.reshape((1, rows, lowrank)),
        w2_q,
        w2_s,
        w2_b,
        transpose=True,
        group_size=GROUP_SIZE,
        bits=BITS,
        mode="affine",
    ).reshape((rows, hcd))

    # Launch 6: Exact stream-dtype standalone sigmoid(up_raw) * normed ascending stream mean
    mix_grid = ((rows * hidden + ep_threads - 1) // ep_threads) * ep_threads
    kmix = hc_verify_read._up_mix_from_raw_kernel(hc, hidden, lowrank, float(eps), rows)
    (mixed_2d,) = kmix(
        inputs=[up_raw, normed_2d, sigmoid_tbl],
        template=[("T", dtype)],
        grid=(mix_grid, 1, 1),
        threadgroup=(ep_threads, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )
    mixed_out = mixed_2d.reshape((*lead, hidden))
    return mixed_out, stream_out, inject_out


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
    use_2launch: Optional[bool] = None,
    sigmoid: Optional[mx.array] = None,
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
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        if pending_block_out.dtype != dtype or pending_inject.dtype != dtype:
            raise ValueError(
                f"pending tensors ({pending_block_out.dtype}, {pending_inject.dtype}) "
                f"must match hyper dtype {dtype}"
            )

    gamma = norm_w if norm_w.dtype == dtype else norm_w.astype(dtype)
    if int(gamma.size) != hcd:
        raise ValueError(f"norm_w must have {hcd} elements, got {int(gamma.size)}")
    gamma = gamma.reshape((hcd,))

    x_2d = hyper.reshape((rows, hcd))
    eps_lit = _eps_literal(eps)

    if rows > _SMALL_MAX_ROWS:
        return _run_verify_q8_wide(
            x_2d,
            gamma,
            pack,
            hyper=hyper,
            lead=lead,
            rows=rows,
            hc=hc_i,
            hidden=hidden_i,
            lowrank=lowrank_i,
            eps=float(eps),
            eps_lit=eps_lit,
            dtype=dtype,
            pending_block_out=pending_block_out,
            pending_inject=pending_inject,
            has_inject=has_inject,
            sigmoid=sigmoid,
        )

    fused, use_nax, use_nax_up = _resolve_q8_route(rows, use_2launch=use_2launch)
    if fused:
        return _run_verify_q8_2launch(
            x_2d,
            gamma,
            pack,
            hyper=hyper,
            lead=lead,
            rows=rows,
            hc=hc_i,
            hidden=hidden_i,
            lowrank=lowrank_i,
            eps_lit=eps_lit,
            dtype=dtype,
            pending_block_out=pending_block_out,
            pending_inject=pending_inject,
            has_inject=has_inject,
        )
    if use_nax:
        return _run_verify_q8_nax(
            x_2d,
            gamma,
            pack,
            hyper=hyper,
            lead=lead,
            rows=rows,
            hc=hc_i,
            hidden=hidden_i,
            lowrank=lowrank_i,
            eps_lit=eps_lit,
            dtype=dtype,
            pending_block_out=pending_block_out,
            pending_inject=pending_inject,
            has_inject=has_inject,
        )
    return _run_verify_q8_3launch(
        x_2d,
        gamma,
        pack,
        hyper=hyper,
        lead=lead,
        rows=rows,
        hc=hc_i,
        hidden=hidden_i,
        lowrank=lowrank_i,
        eps_lit=eps_lit,
        dtype=dtype,
        pending_block_out=pending_block_out,
        pending_inject=pending_inject,
        has_inject=has_inject,
        use_nax_up=use_nax_up,
    )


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
    use_2launch: Optional[bool] = None,
    sigmoid: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Multi-row (M=1..64) 8-bit affine hyper-connection verify read.

    Routes automatically by verify width: 2-launch fused at ``M=1..2``,
    portable 3-launch at ``M=3..6`` (and on non-NAX Macs for ``M=3..16``),
    3-launch hybrid NAX-up at ``M=7..8`` on Apple10+ (zero extra launches),
    Apple10+ Metal 4.0 NAX 4-launch at ``M=9..16``, and Class-A exact 6-launch
    wide QMM + dense sigmoid-LUT epilogues at ``M=17..64``. Explicit
    ``use_2launch`` or ``MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH`` overrides
    auto-routing for ``M <= 16``; ``MTPLX_HC_Q8_NAX=0`` or
    ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` disables NAX.

    Args:
        hyper: ``[..., HC * D]`` stream tensor in ``bfloat16`` or ``float16``
            with ``1 <= prod(shape[:-1]) <= 64``.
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
        use_2launch: Optional explicit override for 2-launch vs 3-launch dispatch.
        sigmoid: Optional pre-evaluated ``[2 * 65536]`` sigmoid LUT for ``M > 16``.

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
        use_2launch=use_2launch,
        sigmoid=sigmoid,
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
    use_2launch: Optional[bool] = None,
    sigmoid: Optional[mx.array] = None,
) -> mx.array:
    """Multi-row (M=1..64) 8-bit affine final mixer read (``use_combine=False``).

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
        use_2launch=use_2launch,
        sigmoid=sigmoid,
    )
    return mixed


__all__ = [
    "BITS",
    "DEFAULT_NAX_MIN_ROWS",
    "DEFAULT_NAX_UP_MIN_ROWS",
    "DEFAULT_NR2_MAX_ROWS",
    "ENV_2LAUNCH",
    "ENV_NAX",
    "ENV_NAX_MIN_ROWS",
    "ENV_NR2_MAX_ROWS",
    "ENV_OPT_IN",
    "GROUP_SIZE",
    "MAX_ROWS",
    "MIN_ROWS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_HC",
    "hc_final_mix_q8",
    "hc_verify_q8_2launch_enabled",
    "hc_verify_q8_dispatch_count",
    "hc_verify_q8_nax_enabled",
    "hc_verify_q8_nax_min_rows",
    "hc_verify_q8_nr2_max_rows",
    "hc_verify_q8_requant_enabled",
    "hc_verify_q8_supported",
    "hc_verify_read_q8",
    "is_prequantized_q8_g64_linear",
    "is_prequantized_q8_g64_module",
    "prepare_q8_verify_pack",
]
