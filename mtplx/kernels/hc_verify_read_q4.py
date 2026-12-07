# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-row (M=1..16) 4-bit affine 2-launch hyper-connection verify read kernels.

Opt-in via ``MTPLX_QWEN4_HC_VERIFY_Q4=1`` (OFF by default until KLD-gated on
target checkpoints). Supports both ``group_size=32`` and ``group_size=64``
4-bit affine quantization (``MTPLX_QWEN4_HC_VERIFY_Q4_GROUP_SIZE``, default
``64``), cutting hyper-connection verify DRAM traffic on ``Qwen4-35B-A3B`` from
``~359 MB/rd`` (Q8) down to ``~190 MB/rd`` (``group_size=64``, ``-169 MB/rd``)
or ``~211 MB/rd`` (``group_size=32``, ``-148 MB/rd``) while keeping original
BF16/FP16 module weights untouched for prefill.

Executes every verify read (pending or non-pending, regular or final mixer) in
**two** pure-Metal dispatches across ``M=1..16``, parameterized ``hidden``,
``hc in (2, 4, 8)``, and ``bfloat16``/``float16``:

1. **Launch 1 (``fused_pending_norm_q4_proj``):** stream-parallel multi-row
   4-bit affine Down + Inject GEMV (``HC`` simdgroups per threadgroup, one
   stream per simdgroup) exploiting RMSNorm linearity to fuse the optional
   pending residual write, grouped RMSNorm sum-of-squares, and shift-free
   4-bit affine projection into a single pass over ``x`` and ``W1``. Uses
   ``NR=2`` output rows per threadgroup for ``M <= nr2_max_rows`` (default
   ``8``, tunable via ``MTPLX_HC_Q4_NR2_MAX_ROWS``) and ``NR=1`` above, with
   8-element half-tile dequantization to prevent register spills.
2. **Launch 2 (``fused_up_mix_q4``):** stream-parallel multi-row 4-bit affine
   Up + Mix GEMV reading ``w2_q/s/b`` ONCE for all ``M`` rows with shift-free
   nibble unpacking, zero-spill compile-time indexed accumulators,
   zero-divergence ``sigmoid * (stream * inv_rms * gamma)``, and coalesced
   writes into ``mixed [M, D]``.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from mtplx.runtime_options import env_bool

ENV = "MTPLX_QWEN4_HC_VERIFY_Q4"
GROUP_SIZE_ENV = "MTPLX_QWEN4_HC_VERIFY_Q4_GROUP_SIZE"
ENV_NR2_MAX_ROWS = "MTPLX_HC_Q4_NR2_MAX_ROWS"
DEFAULT_NR2_MAX_ROWS = 8

MIN_ROWS = 1
MAX_ROWS = 16
BITS = 4
DEFAULT_GROUP_SIZE = 64
SUPPORTED_GROUP_SIZES = (32, 64)
SUPPORTED_HC = (2, 4, 8)
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""

# ---------------------------------------------------------------------------
# Launch 1: Fused Pending Residual Write + Grouped RMSNorm + Shift-Free
# 4-Bit Affine Down/Inject Projection (group_size in {32, 64})
# ---------------------------------------------------------------------------
# Each lane processes 16 packed 4-bit weights (uint2 = 4 ushorts = 8 bytes),
# unpacked shift-free via power-of-16 nibble scaling:
#   w[4i + j] = (u[i] & (0xF << 4j)) * (scale * 16^-j) + bias
# which is exact in IEEE float32 (all 16^-j are exact powers of two and
# 0xF000 = 61440 < 2^24). Each simdgroup owns one complete stream h in
# 0..HC-1, yielding 64/128/256 threads/TG for HC=2/4/8 (<= 256 for M1-M5).
_FUSED_L1_Q4_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int tg = (int)threadgroup_position_in_grid.x;
    const int row0 = tg * NR;
    if (row0 >= N_TOTAL) return;

    constexpr int LANES_PER_GROUP = QGS / 16;          // 2 for gs=32, 4 for gs=64
    constexpr int GROUPS_PER_SG = 32 / LANES_PER_GROUP; // 16 for gs=32, 8 for gs=64
    constexpr int NG_STREAM = D / QGS;
    constexpr int N_TGS = (N_TOTAL + NR - 1) / NR;
    constexpr float4 NIBBLE_SCALE = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);
    const int h = (int)sg;

#if HC_PENDING
    // Clean hoisted residual write: first min(ROWS, N_TGS) threadgroups emit
    // bit-exact two-step 16-bit `written = x + (block_out * inject)` before
    // GEMV accumulators are live.
    for (int m_wr = tg; m_wr < ROWS; m_wr += N_TGS) {
        const T jt = inject_in[(size_t)m_wr * HC + h];
        const size_t x_base = (size_t)m_wr * K + (size_t)h * D;
        const size_t b_base = (size_t)m_wr * D;
        for (uint e = lane * 8u; e < (uint)D; e += 256u) {
            const uint4 xu = *reinterpret_cast<const device uint4*>(x + x_base + e);
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + e);
            vec<T, 4> v0 = as_type<vec<T, 4>>(xu.xy);
            vec<T, 4> v1 = as_type<vec<T, 4>>(xu.zw);
            const vec<T, 4> b0 = as_type<vec<T, 4>>(bu.xy);
            const vec<T, 4> b1 = as_type<vec<T, 4>>(bu.zw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const T p0 = b0[i] * jt;
                v0[i] = v0[i] + p0;
                const T p1 = b1[i] * jt;
                v1[i] = v1[i] + p1;
            }
            uint4 outu;
            outu.xy = as_type<uint2>(v0);
            outu.zw = as_type<uint2>(v1);
            *reinterpret_cast<device uint4*>(written + x_base + e) = outu;
        }
    }
#endif

    const uint q = lane & (uint)(LANES_PER_GROUP - 1);
    const int g_in_sg = (int)(lane / (uint)LANES_PER_GROUP);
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

    for (int gs = g_in_sg; gs < NG_STREAM; gs += GROUPS_PER_SG) {
        const int g = g_stream_base + gs;
        const int d_off = gs * QGS + (int)q * 16;
        const int k_off = h * D + d_off;

        uint2 wq[NR];
        float ws[NR];
        float wb[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const int row = row0 + r;
            if (row < N_TOTAL) {
                const device uint32_t* wq_row = w1_q + (size_t)row * (K / 8);
                wq[r] = *reinterpret_cast<const device uint2*>(wq_row + g * (QGS / 8) + q * 2);
                ws[r] = float(w1_s[(size_t)row * NG + g]);
                wb[r] = float(w1_b[(size_t)row * NG + g]);
            } else {
                wq[r] = uint2(0u);
                ws[r] = 0.0f;
                wb[r] = 0.0f;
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
                const ushort2 u = as_type<ushort2>(wq[r].x);
                const float4 sv = ws[r] * NIBBLE_SCALE;
                wa[r]   = fma(float4(u.x & 0x000Fu, u.x & 0x00F0u, u.x & 0x0F00u, u.x & 0xF000u), sv, wb[r]) * g0;
                wb_h[r] = fma(float4(u.y & 0x000Fu, u.y & 0x00F0u, u.y & 0x0F00u, u.y & 0xF000u), sv, wb[r]) * g1;
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 r0 = reinterpret_cast<const device uint4*>(x + (size_t)m * K + k_off)[0];
                float4 f0 = float4(as_type<vec<T, 4>>(r0.xy));
                float4 f1 = float4(as_type<vec<T, 4>>(r0.zw));
#if HC_PENDING
                const uint4 b0 = reinterpret_cast<const device uint4*>(block_out + (size_t)m * D + d_off)[0];
                const float inj = float(inject_in[(size_t)m * HC + h]);
                f0 = fma(float4(as_type<vec<T, 4>>(b0.xy)), inj, f0);
                f1 = fma(float4(as_type<vec<T, 4>>(b0.zw)), inj, f1);
#endif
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
                const ushort2 u = as_type<ushort2>(wq[r].y);
                const float4 sv = ws[r] * NIBBLE_SCALE;
                wa[r]   = fma(float4(u.x & 0x000Fu, u.x & 0x00F0u, u.x & 0x0F00u, u.x & 0xF000u), sv, wb[r]) * g2;
                wb_h[r] = fma(float4(u.y & 0x000Fu, u.y & 0x00F0u, u.y & 0x0F00u, u.y & 0xF000u), sv, wb[r]) * g3;
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 r1 = reinterpret_cast<const device uint4*>(x + (size_t)m * K + k_off)[1];
                float4 f2 = float4(as_type<vec<T, 4>>(r1.xy));
                float4 f3 = float4(as_type<vec<T, 4>>(r1.zw));
#if HC_PENDING
                const uint4 b1 = reinterpret_cast<const device uint4*>(block_out + (size_t)m * D + d_off)[1];
                const float inj = float(inject_in[(size_t)m * HC + h]);
                f2 = fma(float4(as_type<vec<T, 4>>(b1.xy)), inj, f2);
                f3 = fma(float4(as_type<vec<T, 4>>(b1.zw)), inj, f3);
#endif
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
"""

# ---------------------------------------------------------------------------
# Launch 2: Zero-Spill Multi-Row Shift-Free 4-Bit Affine Up + Mix GEMV
# ---------------------------------------------------------------------------
_FUSED_L2_Q4_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    constexpr int COLS_PER_TG = 32 / LANES_PER_COL;
    constexpr int LANES_PER_GROUP = QGS / 16;          // 2 for gs=32, 4 for gs=64
    constexpr int G_STEP = LANES_PER_COL / LANES_PER_GROUP;
    constexpr float4 NIBBLE_SCALE = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

    const int sub_col = (int)(lane / LANES_PER_COL);
    const uint sub_lane = lane & (LANES_PER_COL - 1u);
    const uint q = sub_lane & (uint)(LANES_PER_GROUP - 1);
    const int g_local = (int)(sub_lane / (uint)LANES_PER_GROUP);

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
        const device uint32_t* wq_row = w2_q + wrow * (LOWRANK / 8);
        const device T* ws_row = w2_s + wrow * NG;
        const device T* wb_row = w2_b + wrow * NG;

        for (int g = g_local; g < NG; g += G_STEP) {
            const float s = float(ws_row[g]);
            const float b = float(wb_row[g]);
            const uint2 wq = *reinterpret_cast<const device uint2*>(wq_row + g * (QGS / 8) + q * 2);
            const float4 sv = s * NIBBLE_SCALE;
            const int x_off = g * QGS + (int)q * 16;
            {
                const ushort2 u = as_type<ushort2>(wq.x);
                const float4 w0 = fma(float4(u.x & 0x000Fu, u.x & 0x00F0u, u.x & 0x0F00u, u.x & 0xF000u), sv, b);
                const float4 w1 = fma(float4(u.y & 0x000Fu, u.y & 0x00F0u, u.y & 0x0F00u, u.y & 0xF000u), sv, b);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const uint4 r0 = reinterpret_cast<const device uint4*>(small_in + (size_t)m * LOWRANK + x_off)[0];
                    dot_m[m] += dot(w0, float4(as_type<vec<T, 4>>(r0.xy)))
                              + dot(w1, float4(as_type<vec<T, 4>>(r0.zw)));
                }
            }
            {
                const ushort2 u = as_type<ushort2>(wq.y);
                const float4 w2 = fma(float4(u.x & 0x000Fu, u.x & 0x00F0u, u.x & 0x0F00u, u.x & 0xF000u), sv, b);
                const float4 w3 = fma(float4(u.y & 0x000Fu, u.y & 0x00F0u, u.y & 0x0F00u, u.y & 0xF000u), sv, b);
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
#if LANES_PER_COL >= 4
        v += simd_shuffle_xor(v, 2);
#endif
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

    if (sg == 0u) {
        const uint total_out = (uint)(COLS_PER_TG * ROWS);
        for (uint idx = lane; idx < total_out; idx += 32u) {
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
    }
"""


def _eps_literal(eps: float) -> str:
    return format(float(np.float32(eps)), ".9e") + "f"


def hc_verify_q4_nr2_max_rows() -> int:
    """Return max verify rows using ``NR=2`` in Launch 1.

    Controlled by ``MTPLX_HC_Q4_NR2_MAX_ROWS`` (default ``8``). Clamped to
    ``[0, MAX_ROWS]``.
    """
    raw = os.environ.get(ENV_NR2_MAX_ROWS, "").strip()
    if not raw:
        return DEFAULT_NR2_MAX_ROWS
    try:
        val = int(raw)
    except ValueError:
        return DEFAULT_NR2_MAX_ROWS
    return max(0, min(val, MAX_ROWS))


def _fused_l1_nr(rows: int) -> int:
    return 2 if int(rows) <= hc_verify_q4_nr2_max_rows() else 1


def _up_lanes_per_col_q4(lowrank: int, group_size: int) -> int:
    """Choose LANES_PER_COL in {2, 4} so G_STEP divides lowrank / group_size evenly.

    Prefers ``4`` (8 cols/TG) for maximum throughput when ``G_STEP`` divides
    ``NG`` (always true for ``group_size=64``, and true for ``group_size=32``
    whenever ``lowrank % 64 == 0``), falling back to ``2`` (16 cols/TG) when
    ``group_size=32`` and ``lowrank / 32`` is odd (e.g. ``lowrank=96``).
    """
    lpg = int(group_size) // 16
    ng = int(lowrank) // int(group_size)
    if lpg <= 4 and (ng % (4 // lpg)) == 0:
        return 4
    return lpg


_FALSY_ENV = frozenset({"0", "false", "no", "off", "disabled"})
SMODE_ENV = "MTPLX_SMODE_HC_VERIFY_Q4"


def hc_verify_q4_enabled() -> bool:
    """Return True only when ``MTPLX_QWEN4_HC_VERIFY_Q4=1`` is explicitly set."""
    return env_bool(ENV, default=False)


def hc_verify_q4_explicitly_disabled() -> bool:
    """Return True when operator explicitly disabled Q4 HC verify via env."""
    for name in (ENV, SMODE_ENV):
        raw = (os.environ.get(name) or "").strip().lower()
        if raw in _FALSY_ENV:
            return True
    return False


def hc_verify_q4_smode_enabled() -> bool:
    """Default-ON opt-in S-Mode switch covering all Qwen4 trunks (35B & Flash-Next).

    NEVER called on default lossless; honors explicit ``MTPLX_QWEN4_HC_VERIFY_Q4=0``
    or ``MTPLX_SMODE_HC_VERIFY_Q4=0`` for A/B ablation.
    """
    return not hc_verify_q4_explicitly_disabled()


def hc_verify_q4_group_size(default: int = DEFAULT_GROUP_SIZE) -> int:
    """Return the configured Q4 affine group size (32 or 64)."""
    raw = (os.environ.get(GROUP_SIZE_ENV) or "").strip()
    if not raw:
        gs = int(default)
    else:
        try:
            gs = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {GROUP_SIZE_ENV}={raw!r}; expected one of {SUPPORTED_GROUP_SIZES}"
            ) from exc
    if gs not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"Unsupported Q4 group_size={gs}; expected one of {SUPPORTED_GROUP_SIZES}"
        )
    return gs


def hc_verify_q4_supported(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    dtype: mx.Dtype,
    *,
    group_size: int = DEFAULT_GROUP_SIZE,
) -> bool:
    """Return True when the 2-launch 4-bit affine HC verify kernels support this call.

    Supports ``hc in (2, 4, 8)``, ``group_size in (32, 64)``,
    ``hidden % group_size == 0``, ``lowrank % group_size == 0``,
    ``1 <= rows <= 16``, and ``dtype in (mx.bfloat16, mx.float16)``, covering
    ``Qwen4-35B-A3B`` ``(4, 2048, 256)``, ``Flash-Next`` ``(4, 2560, 320)``,
    and wider dense variants.
    """
    if not mx.metal.is_available():
        return False
    hc_i = int(hc)
    hidden_i = int(hidden)
    lowrank_i = int(lowrank)
    rows_i = int(rows)
    gs_i = int(group_size)
    if gs_i not in SUPPORTED_GROUP_SIZES:
        return False
    if hc_i not in SUPPORTED_HC:
        return False
    if hidden_i <= 0 or (hidden_i % gs_i) != 0:
        return False
    if lowrank_i <= 0 or (lowrank_i % gs_i) != 0:
        return False
    if not (MIN_ROWS <= rows_i <= MAX_ROWS):
        return False
    return dtype in SUPPORTED_DTYPES


@lru_cache(maxsize=None)
def _fused_l1_q4_kernel_cached(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    group_size: int,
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
        + f"constant constexpr int QGS = {group_size};\n"
        + f"constant constexpr int NG = {hcd // group_size};\n"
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
            f"mtplx_hc_verify_q4_fused_pending_norm_proj_"
            f"gs{group_size}_h{hc}_d{hidden}_r{lowrank}_m{rows}_nr{int(nr)}_e{eps_tag}_p{int(pending)}_i{int(has_inject)}"
        ),
        input_names=inputs,
        output_names=outputs,
        header=header,
        source=_FUSED_L1_Q4_SOURCE,
        ensure_row_contiguous=True,
    )


def _fused_l1_q4_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    group_size: int,
    eps_lit: str,
    pending: bool,
    has_inject: bool,
    nr: Optional[int] = None,
):
    eff_nr = _fused_l1_nr(rows) if nr is None else int(nr)
    return _fused_l1_q4_kernel_cached(
        hc, hidden, lowrank, rows, group_size, eps_lit, pending, has_inject, eff_nr
    )


_fused_l1_q4_kernel.cache_clear = _fused_l1_q4_kernel_cached.cache_clear  # type: ignore[attr-defined]
_fused_l1_q4_kernel.cache_info = _fused_l1_q4_kernel_cached.cache_info  # type: ignore[attr-defined]


@lru_cache(maxsize=None)
def _fused_l2_q4_kernel(
    hc: int,
    hidden: int,
    lowrank: int,
    rows: int,
    group_size: int,
):
    lpc = _up_lanes_per_col_q4(lowrank, group_size)
    header = (
        _HEADER
        + f"constant constexpr int HC = {hc};\n"
        + f"constant constexpr int D = {hidden};\n"
        + f"constant constexpr int HCD = {hc * hidden};\n"
        + f"constant constexpr int QGS = {group_size};\n"
        + f"constant constexpr int LOWRANK = {lowrank};\n"
        + f"constant constexpr int NG = {lowrank // group_size};\n"
        + f"constant constexpr int ROWS = {rows};\n"
        + f"constant constexpr float INV_HC = {1.0 / hc!r}f;\n"
        + f"#define LANES_PER_COL {lpc}\n"
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_hc_verify_q4_fused_up_mix_gs{group_size}_h{hc}_d{hidden}_r{lowrank}_m{rows}_l{lpc}",
        input_names=["small_in", "stream_in", "gamma", "inv_rms_in", "w2_q", "w2_s", "w2_b"],
        output_names=["mixed"],
        header=header,
        source=_FUSED_L2_Q4_SOURCE,
        ensure_row_contiguous=True,
    )


def prepare_q4_verify_pack(
    module: Any,
    *,
    group_size: Optional[int] = None,
) -> tuple:
    """Quantize a ``GatedResidual`` module's read weights into a 4-bit affine pack.

    Returns ``(w1_q, w1_s, w1_b, w2_q, w2_s, w2_b)`` packed with
    ``group_size in (32, 64), bits=4``, evaluated and contiguous for immediate
    ``ReplaySite`` buffer pinning. Original BF16/FP16 module weights remain
    untouched for prefill.
    """
    gs = hc_verify_q4_group_size() if group_size is None else int(group_size)
    if gs not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"Unsupported Q4 group_size={gs}; expected one of {SUPPORTED_GROUP_SIZES}"
        )

    down_mod = getattr(module, "input_mix_weight_down", None)
    up_mod = getattr(module, "input_mix_weight_up", None)
    if down_mod is None or up_mod is None:
        raise ValueError("module must expose input_mix_weight_down and input_mix_weight_up")
    if hasattr(down_mod, "scales") or hasattr(up_mod, "scales"):
        raise ValueError("prepare_q4_verify_pack expects unquantized BF16/FP16 mixer weights")

    down = down_mod.weight  # [R, HC*D]
    up = up_mod.weight  # [HC*D, R]
    hc = int(module.hc_count)
    hidden = int(module.hidden_size)
    lowrank = int(down.shape[0])
    dtype = down.dtype

    if not hc_verify_q4_supported(hc, hidden, lowrank, MIN_ROWS, dtype, group_size=gs):
        raise ValueError(
            f"hc_verify_read_q4 pack unsupported for hc={hc}, hidden={hidden}, "
            f"lowrank={lowrank}, group_size={gs}, dtype={dtype}"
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
            raise ValueError("prepare_q4_verify_pack expects unquantized block_inject_weight")
        inject = inject_mod.weight  # [HC, HC*D]
        if tuple(int(s) for s in inject.shape) != (hc, hcd) or inject.dtype != dtype:
            raise ValueError(
                f"inject weight mismatch: expected ({hc}, {hcd}) {dtype}, "
                f"got {tuple(inject.shape)} {inject.dtype}"
            )
        w1 = mx.concatenate([down, inject], axis=0)  # [R + HC, HC*D]
    else:
        w1 = down  # [R, HC*D]

    w1_q, w1_s, w1_b = mx.quantize(w1, group_size=gs, bits=BITS)
    w2_q, w2_s, w2_b = mx.quantize(up, group_size=gs, bits=BITS)
    pack = tuple(mx.contiguous(t) for t in (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b))
    mx.eval(*pack)
    return pack


def _infer_pack_group_size(
    pack: tuple,
    hcd: int,
    lowrank: int,
    group_size: Optional[int],
) -> int:
    _w1_q, w1_s, _w1_b, _w2_q, w2_s, _w2_b = pack
    ng1 = int(w1_s.shape[1])
    ng2 = int(w2_s.shape[1])
    if ng1 <= 0 or (hcd % ng1) != 0:
        raise ValueError(f"pack w1_s shape {tuple(w1_s.shape)} incompatible with HCD={hcd}")
    inferred = hcd // ng1
    if ng2 <= 0 or (lowrank % ng2) != 0 or (lowrank // ng2) != inferred:
        raise ValueError(
            f"pack w2_s shape {tuple(w2_s.shape)} incompatible with lowrank={lowrank}, group_size={inferred}"
        )
    if group_size is not None and int(group_size) != inferred:
        raise ValueError(
            f"explicit group_size={int(group_size)} does not match pack group_size={inferred}"
        )
    return inferred


def _run_verify_q4(
    hyper: mx.array,
    norm_w: mx.array,
    pack: tuple,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float,
    group_size: Optional[int],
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

    gs = _infer_pack_group_size(pack, hcd, lowrank_i, group_size)
    if not hc_verify_q4_supported(hc_i, hidden_i, lowrank_i, rows, dtype, group_size=gs):
        raise ValueError(
            f"hc_verify_read_q4 unsupported: hc={hc_i}, hidden={hidden_i}, "
            f"lowrank={lowrank_i}, rows={rows}, group_size={gs}, dtype={dtype}"
        )
    if w1_s.dtype != dtype or w2_s.dtype != dtype:
        raise ValueError(
            f"pack scale dtypes ({w1_s.dtype}, {w2_s.dtype}) must match hyper dtype {dtype}"
        )
    min_w1_rows = lowrank_i + (hc_i if has_inject else 0)
    if int(w1_q.shape[0]) < min_w1_rows or int(w1_q.shape[1]) != (hcd // 8):
        raise ValueError(
            f"pack w1_q shape {tuple(w1_q.shape)} incompatible with (>={min_w1_rows}, {hcd // 8})"
        )
    if int(w2_q.shape[0]) != hcd or int(w2_q.shape[1]) != (lowrank_i // 8):
        raise ValueError(
            f"pack w2_q shape {tuple(w2_q.shape)} incompatible with ({hcd}, {lowrank_i // 8})"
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

    # Launch 1: Fused optional pending write + grouped RMSNorm + 4-bit Down/Inject projection
    n_total = lowrank_i + (hc_i if has_inject else 0)
    nr = _fused_l1_nr(rows)
    n_tgs = (n_total + nr - 1) // nr
    l1_threads = hc_i * 32
    kl1 = _fused_l1_q4_kernel(
        hc_i, hidden_i, lowrank_i, rows, gs, eps_lit, pending, has_inject, nr=nr
    )

    l1_inputs = [x_2d, gamma, w1_q, w1_s, w1_b]
    if pending:
        assert pending_block_out is not None and pending_inject is not None
        l1_inputs.append(pending_block_out.reshape((rows, hidden_i)))
        l1_inputs.append(pending_inject.reshape((rows, hc_i)))

    out_shapes: list[tuple[int, int]] = [(rows, lowrank_i)]
    out_dtypes: list[mx.Dtype] = [dtype]
    if has_inject:
        out_shapes.append((rows, hc_i))
        out_dtypes.append(dtype)
    out_shapes.append((rows, hc_i))
    out_dtypes.append(mx.float32)
    if pending:
        out_shapes.append((rows, hcd))
        out_dtypes.append(dtype)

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
        inject_out = l1_outs[idx].reshape((*lead, hc_i))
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

    # Launch 2: Stream-parallel multi-row 4-bit affine Up + Mix GEMV
    lpc = _up_lanes_per_col_q4(lowrank_i, gs)
    cols_per_tg = 32 // lpc
    up_tgs = (hidden_i + cols_per_tg - 1) // cols_per_tg
    up_threads = hc_i * 32
    kl2 = _fused_l2_q4_kernel(hc_i, hidden_i, lowrank_i, rows, gs)
    (mixed_2d,) = kl2(
        inputs=[small_2d, stream_2d, gamma, inv_rms_2d, w2_q, w2_s, w2_b],
        template=[("T", dtype)],
        grid=(up_tgs * up_threads, 1, 1),
        threadgroup=(up_threads, 1, 1),
        output_shapes=[(rows, hidden_i)],
        output_dtypes=[dtype],
    )
    mixed_out = mixed_2d.reshape((*lead, hidden_i))
    return mixed_out, stream_out, inject_out


def hc_verify_read_q4(
    hyper: mx.array,
    norm_w: mx.array,
    pack: tuple,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    pending_block_out: Optional[mx.array] = None,
    pending_inject: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Multi-row (M=1..16) 2-launch 4-bit affine hyper-connection verify read.

    Args:
        hyper: ``[..., HC * D]`` stream tensor in ``bfloat16`` or ``float16``
            with ``1 <= prod(shape[:-1]) <= 16``.
        norm_w: ``[HC * D]`` grouped RMSNorm gamma weights.
        pack: 6-tuple ``(w1_q, w1_s, w1_b, w2_q, w2_s, w2_b)`` from
            :func:`prepare_q4_verify_pack`.
        hc: Number of hyper-connection streams (2, 4, or 8).
        hidden: Per-stream hidden dimension (multiple of ``group_size``).
        lowrank: Low-rank mixer bottleneck dimension (multiple of ``group_size``).
        eps: RMSNorm epsilon (default ``1e-6``).
        group_size: Optional group size (32 or 64). Auto-inferred from ``pack``
            when omitted.
        pending_block_out: Optional ``[..., D]`` previous block output to fuse
            into the stream write before normalization.
        pending_inject: Optional ``[..., HC]`` previous block inject gates.

    Returns:
        ``(mixed [..., D], stream [..., HC * D], inject [..., HC])``.
        When no pending write is given, ``stream`` is ``hyper`` itself.
    """
    mixed, stream, inject = _run_verify_q4(
        hyper,
        norm_w,
        pack,
        hc=hc,
        hidden=hidden,
        lowrank=lowrank,
        eps=eps,
        group_size=group_size,
        pending_block_out=pending_block_out,
        pending_inject=pending_inject,
        has_inject=True,
    )
    assert inject is not None
    return mixed, stream, inject


def hc_final_mix_q4(
    hyper: mx.array,
    norm_w: mx.array,
    pack: tuple,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    pending_block_out: Optional[mx.array] = None,
    pending_inject: Optional[mx.array] = None,
) -> mx.array:
    """Multi-row (M=1..16) 2-launch 4-bit affine final mixer read (``use_combine=False``).

    Accepts either a mixer pack (``w1_q.shape[0] == lowrank``) or a full pack
    (``w1_q.shape[0] == lowrank + hc``).

    Returns:
        ``mixed [..., D]``.
    """
    mixed, _stream, _inject = _run_verify_q4(
        hyper,
        norm_w,
        pack,
        hc=hc,
        hidden=hidden,
        lowrank=lowrank,
        eps=eps,
        group_size=group_size,
        pending_block_out=pending_block_out,
        pending_inject=pending_inject,
        has_inject=False,
    )
    return mixed


def _iter_hc_modules(model: Any) -> list[Any]:
    """Discover all hyper-connection mixer modules on a model tree without duplicates."""
    found: list[Any] = []
    seen: set[int] = set()

    def _add(mod: Any) -> None:
        if mod is None or id(mod) in seen:
            return
        if (
            getattr(mod, "input_mix_weight_down", None) is not None
            and getattr(mod, "input_mix_weight_up", None) is not None
            and hasattr(mod, "hc_count")
            and hasattr(mod, "hidden_size")
        ):
            seen.add(id(mod))
            found.append(mod)

    # Check standard Qwen4 / Flash-Next hierarchy first for deterministic layer order
    inner = model
    if hasattr(inner, "language_model") and getattr(inner, "language_model") is not None:
        inner = inner.language_model
    if hasattr(inner, "model") and getattr(inner, "model") is not None:
        inner = inner.model

    layers = getattr(inner, "layers", None)
    if layers is not None:
        for layer in layers:
            for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
                _add(getattr(layer, attr, None))
    _add(getattr(inner, "hyper_connection_mixer", None))

    # Fall back to generic traversal for wrapped / synthetic module hierarchies
    if hasattr(model, "named_modules"):
        for _name, sub in model.named_modules():
            _add(sub)
    else:
        _add(model)

    return found


def bind_model_hc_q4(
    model: Any,
    *,
    group_size: Optional[int] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Pack and attach 4-bit affine verify packs to every eligible HC module on ``model``.

    Mirrors the Q8 verify packing path in ``qwen4_fixed_verify`` while keeping
    the feature **OFF by default** unless ``MTPLX_QWEN4_HC_VERIFY_Q4=1`` or
    ``force=True``. Materializes all packed buffers via ``mx.eval`` at bind time
    so native ``ReplaySite`` sealing can pin their device buffers directly
    without copying constants into the recorded program.

    Original BF16/FP16 mixer weights on every module remain untouched for prefill.

    Returns:
        Summary dict with ``installed``, ``modules``, ``group_size``, ``bytes``,
        and ``packed_arrays`` (flat list of materialized ``mx.array`` buffers).
    """
    gs = hc_verify_q4_group_size() if group_size is None else int(group_size)
    if gs not in SUPPORTED_GROUP_SIZES:
        raise ValueError(
            f"Unsupported Q4 group_size={gs}; expected one of {SUPPORTED_GROUP_SIZES}"
        )

    if not force and not hc_verify_q4_enabled():
        return {
            "installed": False,
            "modules": 0,
            "group_size": gs,
            "bytes": 0,
            "packed_arrays": [],
        }

    packed_modules = 0
    packed_arrays: list[mx.array] = []
    total_bytes = 0

    for mod in _iter_hc_modules(model):
        down = getattr(mod, "input_mix_weight_down", None)
        up = getattr(mod, "input_mix_weight_up", None)
        inj = getattr(mod, "block_inject_weight", None)
        if (
            down is None
            or up is None
            or hasattr(down, "scales")
            or hasattr(up, "scales")
            or (inj is not None and hasattr(inj, "scales"))
        ):
            continue
        lowrank = int(down.weight.shape[0])
        if not hc_verify_q4_supported(
            int(mod.hc_count),
            int(mod.hidden_size),
            lowrank,
            4,
            down.weight.dtype,
            group_size=gs,
        ):
            continue
        existing = getattr(mod, "_q4_verify_pack", None)
        existing_gs = getattr(mod, "_q4_verify_group_size", None)
        if existing is not None and existing_gs == gs:
            pack = existing
        else:
            pack = prepare_q4_verify_pack(mod, group_size=gs)
            mod._q4_verify_pack = pack
            mod._q4_verify_group_size = gs
        packed_arrays.extend(pack)
        total_bytes += sum(int(arr.nbytes) for arr in pack)
        packed_modules += 1

    if packed_arrays:
        mx.eval(*packed_arrays)

    return {
        "installed": packed_modules > 0,
        "modules": packed_modules,
        "group_size": gs,
        "bytes": total_bytes,
        "packed_arrays": packed_arrays,
    }


def collect_q4_verify_packs(model: Any) -> list[mx.array]:
    """Return all attached ``_q4_verify_pack`` arrays on ``model`` for ReplaySite pinning."""
    arrays: list[mx.array] = []
    seen: set[int] = set()
    for mod in _iter_hc_modules(model):
        pack = getattr(mod, "_q4_verify_pack", None)
        if isinstance(pack, (tuple, list)):
            for value in pack:
                if hasattr(value, "nbytes") and id(value) not in seen:
                    seen.add(id(value))
                    arrays.append(value)
    return arrays


def unbind_model_hc_q4(model: Any) -> int:
    """Remove any attached ``_q4_verify_pack`` buffers from ``model``."""
    removed = 0
    for mod in _iter_hc_modules(model):
        if hasattr(mod, "_q4_verify_pack"):
            delattr(mod, "_q4_verify_pack")
            removed += 1
        if hasattr(mod, "_q4_verify_group_size"):
            delattr(mod, "_q4_verify_group_size")
    return removed


__all__ = [
    "BITS",
    "DEFAULT_GROUP_SIZE",
    "DEFAULT_NR2_MAX_ROWS",
    "ENV",
    "ENV_NR2_MAX_ROWS",
    "GROUP_SIZE_ENV",
    "MAX_ROWS",
    "MIN_ROWS",
    "SMODE_ENV",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUP_SIZES",
    "SUPPORTED_HC",
    "bind_model_hc_q4",
    "collect_q4_verify_packs",
    "hc_final_mix_q4",
    "hc_verify_q4_enabled",
    "hc_verify_q4_explicitly_disabled",
    "hc_verify_q4_group_size",
    "hc_verify_q4_nr2_max_rows",
    "hc_verify_q4_smode_enabled",
    "hc_verify_q4_supported",
    "hc_verify_read_q4",
    "prepare_q4_verify_pack",
    "unbind_model_hc_q4",
]
