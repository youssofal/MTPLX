"""Chunked WY Gated DeltaNet prefill kernel on Apple Metal 4 tensor units (NAX).

Implements the chunkwise WY reformulation of the scalar-gated delta rule with
float32 recurrent state and 64-token chunks:

    For each chunk of length c <= 64 and initial state S_{-1} [Dv, Dk]:
      G_{r, j}  = prod_{i=j+1}^{r} g_i         (0 <= j <= r < c, G_{r,r} = 1)
      G_{r, -1} = prod_{i=0}^{r} g_i           (0 <= r < c)
      A_{r, j}  = beta_r * G_{r, j} * (k_r . k_j)   for j < r, else 0
      T         = (I + A)^{-1}                      (unit lower-triangular)
      M_{r, j}  = G_{r, j} * (q_r . k_j)            for j <= r, else 0
      R         = diag(beta) * (V - diag(G_{., -1}) * (K @ S_{-1}^T))
      U         = T @ R
      Y         = diag(G_{., -1}) * (Q @ S_{-1}^T) + M @ U
      S_{c-1}^T = G_{c-1, -1} * S_{-1}^T + (diag(G_{c-1, .}) * K)^T @ U

Two Metal 4 MPP (``mpp::tensor_ops::matmul2d``) kernels of 128 threads
(4 simdgroups, well below Apple7's 704-thread ceiling):

1. ``mtplx_gdn_wy_precompute_c64``: One threadgroup per ``(batch, chunk, hk)``.
   Stages K and Q once with exact power-of-two chunk scaling into ``half``,
   computes causal ``K @ K^T`` and ``Q @ K^T`` Gram tiles via NAX
   ``matmul2d(16, 32, 32) -> float32`` once per key head, computes segmented
   float32 prefix log-decays (resetting cleanly at near-zero decay gates so
   ``g == 0`` never produces NaN/Inf or cancellation), inverts ``(I + A)`` in
   exact float32 via 3-wave 16x16 block forward substitution, and stores ``M``
   and ``T`` in power-of-two scaled ``half`` (11-bit RNE mantissa, full float32
   dynamic range via per-chunk power-of-two exponents, zero subnormal loss).
2. ``mtplx_gdn_wy_scan_c64``: One threadgroup per ``(batch, hv, dv_tile)`` with
   ``VT = 32``. Keeps the float32 transposed state slice ``S^T [Dk, 32]``
   resident in threadgroup memory across all chunks and executes the four chunk
   matrix products via NAX ``matmul2d(16, 32, 32) -> float32`` using
   power-of-two scaled ``half`` operands (``half`` threadgroup ``R/U`` buffer
   is only 4 KB, boosting occupancy while eliminating overflow/underflow across
   1e-30..1e+30). Hardware ``transpose_a=true`` runs ``K^T @ U`` with coalesced
   ``vec4`` device loads.

Active strictly when ``nax_available()`` is True and ``T >= MIN_ROWS`` (256),
unless disabled via ``MTPLX_GDN_CHUNKED_WY_NAX=0``. Non-NAX Macs (M1-M4) and
short sequences fall back cleanly without building NAX pipelines.

Exactness class C (float32 recurrent state, bounded drift <= 1e-3 against the
sequential float32 recurrence across both bfloat16 and float16 inputs).
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

import mlx.core as mx

from mtplx.nax_detect import nax_available

ENV = "MTPLX_GDN_CHUNKED_WY_NAX"
CHUNK_SIZE = 64
MIN_ROWS = 256
_THREADS = 128  # 4 simdgroups, <= 704 Apple7 threadgroup ceiling
_VT = 32
_SUPPORTED_DK = (64, 128)
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

_FALSY = frozenset({"0", "false", "no", "off", "disabled"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_CHECK_ROWS = 128
_OUTPUT_RMS_BOUND = 3e-3
_STATE_RMS_BOUND = 1e-3

_STATS: dict[str, int] = {
    "calls": 0,
    "wy_calls": 0,
    "checks": 0,
    "check_failures": 0,
    "fallbacks": 0,
    "unchecked_calls": 0,
}
_CHECKED: dict[tuple, bool] = {}
_LAST_CHECK: dict[str, float] = {}

__all__ = [
    "CHUNK_SIZE",
    "ENV",
    "MIN_ROWS",
    "applies",
    "enabled",
    "gdn_chunked_wy_nax",
    "launch_chunked_wy_nax",
    "stats",
    "try_chunked_wy_nax",
    "warmup_chunked_wy_nax",
]


def stats() -> dict:
    """Return invocation, first-use verification, and fallback counters."""
    report: dict = dict(_STATS)
    report["last_check"] = dict(_LAST_CHECK)
    return report


def enabled() -> bool:
    """True when chunked WY NAX prefill is enabled on this device."""
    raw = (os.environ.get(ENV) or "").strip().lower()
    if raw in _FALSY:
        return False
    if not nax_available():
        return False
    if raw in _TRUTHY:
        return True
    return True


_HEADER = r"""
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define MTPLX_WY_UNROLL _Pragma("clang loop unroll(full)")

// Fragment base coordinate for half matmul2d(16, 32, 32) -> float on Apple10+:
//   row0 in [0..7], col0 in {0, 4, 8, 12} (4 contiguous elements = vec4).
//   A (16x32, NN or TN, cap=16): idx = kh*8 + r*4 + c       -> (row = row0 + r*8, col = kh*16 + col0 + c)
//   B (32x32, NN, cap=32):       idx = kh*16 + nh*8 + r*4+c -> (row = kh*16 + row0 + r*8, col = nh*16 + col0 + c)
//   C (16x32, cap=16):           idx = nh*8 + r*4 + c       -> (row = row0 + r*8, col = nh*16 + col0 + c)
inline short2 wy_nax_coord(ushort lane) {
    const short row0 = short(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
    const short col0 = short(((lane & 1u) | ((lane >> 2u) & 2u)) * 4u);
    return short2(col0, row0);
}

// Compute exact power-of-two (scale, inv_scale) mapping values in [-max_abs, max_abs]
// cleanly into normal half range around 2^8 = 256 (headroom to 65504, zero rounding
// error from the scale itself, safe across float32 magnitudes 1e-32..1e+32).
inline float2 wy_pow2_scale(float max_abs) {
    if (!(max_abs > 1e-34f) || !isfinite(max_abs)) {
        return float2(1.0f, 1.0f);
    }
    const int bits = int(as_type<uint>(max_abs));
    const int exp_val = ((bits >> 23) & 0xFF) - 127;
    // Target exponent 1 (max_abs / scale in [2, 4)), so dot products of up to
    // 128 scaled entries stay <= 2048 (well below half max 65504) while keeping
    // normal half precision down to 2^-15 * max_abs.
    // Clamp shift to [-55, 55] so pairwise products sc_a * sc_b never overflow/underflow float32.
    const int shift = clamp(exp_val - 1, -55, 55);
    const float sc = as_type<float>(uint((shift + 127) << 23));
    const float inv_sc = as_type<float>(uint((-shift + 127) << 23));
    return float2(sc, inv_sc);
}

inline float wy_max4(float4 v) {
    const float4 a = fabs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

template <typename InT>
inline float4 wy_ld4_dev(const device InT* p) {
    return float4(*reinterpret_cast<const device vec<InT, 4>*>(p));
}

template <typename InT>
inline void wy_st4_dev(device InT* p, float4 v) {
    *reinterpret_cast<device vec<InT, 4>*>(p) = vec<InT, 4>(v);
}

inline float4 wy_ld4_tg_f(const threadgroup float* p) {
    return *reinterpret_cast<const threadgroup float4*>(p);
}

inline void wy_st4_tg_f(threadgroup float* p, float4 v) {
    *reinterpret_cast<threadgroup float4*>(p) = v;
}

inline void wy_st4_tg_h(threadgroup half* p, float4 v) {
    *reinterpret_cast<threadgroup half4*>(p) = half4(v);
}

inline void wy_st4_dev_h(device half* p, float4 v) {
    *reinterpret_cast<device half4*>(p) = half4(v);
}

template <bool ACC, bool NEG>
inline void wy_sg_mm16(
    const threadgroup float* lhs,
    const int lhs_stride,
    const threadgroup float* rhs,
    const int rhs_stride,
    threadgroup float* dst,
    const int dst_stride
) {
    simdgroup_float8x8 a00, a01, a10, a11;
    simdgroup_float8x8 b00, b01, b10, b11;
    simdgroup_float8x8 c00, c01, c10, c11;
    if constexpr (ACC) {
        simdgroup_load(c00, dst, ulong(dst_stride));
        simdgroup_load(c01, dst + 8, ulong(dst_stride));
        simdgroup_load(c10, dst + 8 * dst_stride, ulong(dst_stride));
        simdgroup_load(c11, dst + 8 * dst_stride + 8, ulong(dst_stride));
    } else {
        c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    simdgroup_load(a00, lhs, ulong(lhs_stride));
    simdgroup_load(a01, lhs + 8, ulong(lhs_stride));
    simdgroup_load(a10, lhs + 8 * lhs_stride, ulong(lhs_stride));
    simdgroup_load(a11, lhs + 8 * lhs_stride + 8, ulong(lhs_stride));

    simdgroup_load(b00, rhs, ulong(rhs_stride));
    simdgroup_load(b01, rhs + 8, ulong(rhs_stride));
    simdgroup_load(b10, rhs + 8 * rhs_stride, ulong(rhs_stride));
    simdgroup_load(b11, rhs + 8 * rhs_stride + 8, ulong(rhs_stride));

    simdgroup_multiply_accumulate(c00, a00, b00, c00);
    simdgroup_multiply_accumulate(c00, a01, b10, c00);
    simdgroup_multiply_accumulate(c01, a00, b01, c01);
    simdgroup_multiply_accumulate(c01, a01, b11, c01);
    simdgroup_multiply_accumulate(c10, a10, b00, c10);
    simdgroup_multiply_accumulate(c10, a11, b10, c10);
    simdgroup_multiply_accumulate(c11, a10, b01, c11);
    simdgroup_multiply_accumulate(c11, a11, b11, c11);

    if constexpr (NEG) {
        c00.thread_elements()[0] = -c00.thread_elements()[0];
        c00.thread_elements()[1] = -c00.thread_elements()[1];
        c01.thread_elements()[0] = -c01.thread_elements()[0];
        c01.thread_elements()[1] = -c01.thread_elements()[1];
        c10.thread_elements()[0] = -c10.thread_elements()[0];
        c10.thread_elements()[1] = -c10.thread_elements()[1];
        c11.thread_elements()[0] = -c11.thread_elements()[0];
        c11.thread_elements()[1] = -c11.thread_elements()[1];
    }

    simdgroup_store(c00, dst, ulong(dst_stride));
    simdgroup_store(c01, dst + 8, ulong(dst_stride));
    simdgroup_store(c10, dst + 8 * dst_stride, ulong(dst_stride));
    simdgroup_store(c11, dst + 8 * dst_stride + 8, ulong(dst_stride));
}
"""

_PRECOMPUTE_SRC = r"""
    constexpr int C = 64;
    constexpr int BLOCK = 16;
    constexpr int K_TILE = 32;
    constexpr int A_STRIDE = 64;
    constexpr int GROUPS = Hv / Hk;
    constexpr float LOG_RESET_FLOOR = -80.0f;
    constexpr float LIN_RESET_FLOOR = 1.8048513878e-35f;

    const int tid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);  // 0..3
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int chunk_idx = int(threadgroup_position_in_grid.y);
    const int bhk = int(threadgroup_position_in_grid.z);
    const int b_idx = bhk / Hk;
    const int hk_idx = bhk % Hk;
    const int seq_len = int(T_len);
    const int num_chunks = (seq_len + C - 1) / C;
    const int t0 = chunk_idx * C;
    const int clen = min(C, seq_len - t0);
    const int row_base = sg * BLOCK;
    const int n_col_tiles = (sg >> 1) + 1;

    // Shared scratch: 16 KB union (K/Q [64, 32] half = 8 KB total, A [64, 64] float = 16 KB).
    union PreScratch {
        struct {
            alignas(16) half k_s[C * K_TILE];
            alignas(16) half q_s[C * K_TILE];
        } kq;
        alignas(16) float a_s[C * A_STRIDE];
    };
    threadgroup PreScratch scratch;
    alignas(16) threadgroup float d_inv[4 * BLOCK * BLOCK];
    alignas(16) threadgroup float t_tmp[4 * BLOCK * BLOCK];
    threadgroup float gamma_s[C];
    threadgroup uint seg_s[C];
    threadgroup float beta_s[C];
    threadgroup float red_s[8];

    const short2 sc = wy_nax_coord(lane);

    const size_t k_row_stride = size_t(Hk * Dk);
    const device InT* k_base = k + ((size_t(b_idx) * size_t(seq_len) + size_t(t0)) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);
    const device InT* q_base = q + ((size_t(b_idx) * size_t(seq_len) + size_t(t0)) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);

    // Phase A: compute K K^T and Q K^T lower block tiles via half NAX matmul2d(16, 32, 32)
    // with per-K-slab exact power-of-two scaling (handles arbitrary K/Q magnitudes safely).
    constexpr auto desc_gram = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc_gram, metal::execution_simdgroup> mm_gram;
    auto tK = tensor<threadgroup half, extents<int, K_TILE, C>, tensor_inline>(
        scratch.kq.k_s, extents<int, K_TILE, C>());
    auto tQ = tensor<threadgroup half, extents<int, K_TILE, C>, tensor_inline>(
        scratch.kq.q_s, extents<int, K_TILE, C>());
    auto sA_dummy = tK.slice<K_TILE, 16>(0, 0);
    auto sB_dummy = tK.slice<K_TILE, 32>(0, 0);
    auto tmp_c = mm_gram.get_destination_cooperative_tensor<
        decltype(sA_dummy), decltype(sB_dummy), float>();

    float kk0[16], kk1[16], qk0[16], qk1[16];
    MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) {
        kk0[e] = 0.0f; kk1[e] = 0.0f; qk0[e] = 0.0f; qk1[e] = 0.0f;
    }

    // Track global chunk max of K and Q for scan's power-of-two half casts.
    float chunk_kmax = 0.0f;
    float chunk_qmax = 0.0f;

    // 128 threads load 64 x 32 = 2048 values (16 elements = 4x float4 per thread).
    const int ld_r = tid >> 1;          // 0..63
    const int ld_c = (tid & 1) * 16;    // 0 or 16
    const bool ld_valid = ld_r < clen;
    for (int k0 = 0; k0 < Dk; k0 += K_TILE) {
        float4 kv[4], qv[4];
        float lk = 0.0f, lq = 0.0f;
        if (ld_valid) {
            const device InT* ks = k_base + size_t(ld_r) * k_row_stride + k0 + ld_c;
            const device InT* qs = q_base + size_t(ld_r) * k_row_stride + k0 + ld_c;
            MTPLX_WY_UNROLL for (int i = 0; i < 4; ++i) {
                kv[i] = wy_ld4_dev(ks + i * 4);
                qv[i] = wy_ld4_dev(qs + i * 4);
                lk = max(lk, wy_max4(kv[i]));
                lq = max(lq, wy_max4(qv[i]));
            }
        } else {
            MTPLX_WY_UNROLL for (int i = 0; i < 4; ++i) {
                kv[i] = float4(0.0f);
                qv[i] = float4(0.0f);
            }
        }
        lk = simd_max(lk);
        lq = simd_max(lq);
        if (lane == 0u) {
            red_s[sg] = lk;
            red_s[4 + sg] = lq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float slab_km = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
        const float slab_qm = max(max(red_s[4], red_s[5]), max(red_s[6], red_s[7]));
        chunk_kmax = max(chunk_kmax, slab_km);
        chunk_qmax = max(chunk_qmax, slab_qm);
        const float2 k_sc = wy_pow2_scale(slab_km);
        const float2 q_sc = wy_pow2_scale(slab_qm);
        const float k_inv = k_sc.y;
        const float q_inv = q_sc.y;

        threadgroup half* kd = scratch.kq.k_s + ld_r * K_TILE + ld_c;
        threadgroup half* qd = scratch.kq.q_s + ld_r * K_TILE + ld_c;
        MTPLX_WY_UNROLL for (int i = 0; i < 4; ++i) {
            wy_st4_tg_h(kd + i * 4, kv[i] * k_inv);
            wy_st4_tg_h(qd + i * 4, qv[i] * q_inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_base < clen) {
            const float kk_mul = k_sc.x * k_sc.x;
            const float qk_mul = q_sc.x * k_sc.x;
            auto sl_ka = tK.slice<K_TILE, 16>(0, row_base);
            auto sl_qa = tQ.slice<K_TILE, 16>(0, row_base);
            auto sl_b0 = tK.slice<K_TILE, 32>(0, 0);
            mm_gram.run(sl_ka, sl_b0, tmp_c);
            MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) kk0[e] = fma(tmp_c[e], kk_mul, kk0[e]);
            mm_gram.run(sl_qa, sl_b0, tmp_c);
            MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) qk0[e] = fma(tmp_c[e], qk_mul, qk0[e]);

            if (n_col_tiles > 1 && clen > 32) {
                auto sl_b1 = tK.slice<K_TILE, 32>(0, 32);
                mm_gram.run(sl_ka, sl_b1, tmp_c);
                MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) kk1[e] = fma(tmp_c[e], kk_mul, kk1[e]);
                mm_gram.run(sl_qa, sl_b1, tmp_c);
                MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) qk1[e] = fma(tmp_c[e], qk_mul, qk1[e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float2 ks_c = wy_pow2_scale(chunk_kmax);
    const float2 qs_c = wy_pow2_scale(chunk_qmax);
    const float m_sc_val = qs_c.x * ks_c.x;
    const float m_inv = qs_c.y * ks_c.y;
    if (tid == 0) {
        const size_t kq_off = (size_t(bhk) * size_t(num_chunks) + size_t(chunk_idx)) * 2u;
        kq_scales[kq_off + 0u] = ks_c.x;
        kq_scales[kq_off + 1u] = qs_c.x;
    }

    // Phase B: per grouped value head, build segmented decays, scaled M (half),
    // strictly lower A (float), invert (I + A) -> T in exact float32, store scaled T (half).
    const size_t head_mat_elems = size_t(C * C);
    for (int grp = 0; grp < GROUPS; ++grp) {
        const int hv_idx = hk_idx * GROUPS + grp;
        const size_t bhv = size_t(b_idx) * size_t(Hv) + size_t(hv_idx);
        const size_t ch_idx = bhv * size_t(num_chunks) + size_t(chunk_idx);
        const size_t mat_base = ch_idx * head_mat_elems;
        device half* m_dst = m_out + mat_base;
        device half* t_dst = t_out + mat_base;

        if (sg < 2) {
            const int local_t = sg * 32 + int(lane);
            float lg = 0.0f;
            uint rst = 0u;
            float bv = 0.0f;
            if (local_t < clen) {
                const size_t g_off = (size_t(b_idx) * size_t(seq_len) + size_t(t0 + local_t)) * size_t(Hv) + size_t(hv_idx);
                bv = float(beta[g_off]);
                const float raw_g = float(g_in[g_off]);
                if constexpr (IS_LOG_G) {
                    if (raw_g <= LOG_RESET_FLOOR) { rst = 1u; lg = 0.0f; }
                    else { lg = raw_g; }
                } else {
                    if (raw_g <= LIN_RESET_FLOOR) { rst = 1u; lg = 0.0f; }
                    else { lg = metal::log(raw_g); }
                }
            }
            uint s_id = simd_prefix_inclusive_sum(rst);
            float p_val = lg;
            MTPLX_WY_UNROLL for (ushort step = 1u; step < 32u; step <<= 1u) {
                const uint prev_s = simd_shuffle_up(s_id, step);
                const float prev_v = simd_shuffle_up(p_val, step);
                if (lane >= step && prev_s == s_id) p_val += prev_v;
            }
            gamma_s[local_t] = p_val;
            seg_s[local_t] = s_id;
            beta_s[local_t] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 1) {
            const int local_t = 32 + int(lane);
            const uint seg31 = seg_s[31];
            const float gam31 = gamma_s[31];
            const uint cur_s = seg_s[local_t];
            if (cur_s == 0u) gamma_s[local_t] += gam31;
            seg_s[local_t] = cur_s + seg31;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < C) {
            const uint last_seg = seg_s[clen - 1];
            const float last_gam = gamma_s[clen - 1];
            const size_t d_off = bhv * size_t(seq_len) + size_t(t0 + tid);
            if (tid < clen) {
                const uint my_seg = seg_s[tid];
                const float my_gam = gamma_s[tid];
                d_state[d_off] = (my_seg == 0u) ? fast::exp(my_gam) : 0.0f;
                d_tail[d_off] = (my_seg == last_seg) ? fast::exp(last_gam - my_gam) : 0.0f;
            }
            if (tid == 0) {
                d_chunk[ch_idx] = (last_seg == 0u) ? fast::exp(last_gam) : 0.0f;
            }
        }

        // Stream causal M directly to device in half scaled by m_sc_val = q_sc * k_sc
        // (zero extra live register array, zero extra barrier), and write strictly-lower A to TG.
        // Full 32-col causal tiles are written (including upper 16x16 zeros in tiles (0,1) and (2,3))
        // because scan steps in K=32 wide tiles.
        MTPLX_WY_UNROLL for (short r = 0; r < 2; ++r) {
            const int rr = row_base + int(sc.y) + int(r) * 8;
            const bool r_ok = rr < clen;
            const float gr = r_ok ? gamma_s[rr] : 0.0f;
            const uint sr = r_ok ? seg_s[rr] : 0u;
            const float br = r_ok ? beta_s[rr] : 0.0f;
            MTPLX_WY_UNROLL for (short nh = 0; nh < 2; ++nh) {
                const int c0 = int(nh) * 16 + int(sc.x);
                float4 mv, av;
                MTPLX_WY_UNROLL for (short c = 0; c < 4; ++c) {
                    const int cc = c0 + int(c);
                    const short e = nh * 8 + r * 4 + c;
                    float dec = 0.0f;
                    if (r_ok && cc <= rr && seg_s[cc] == sr) {
                        dec = (cc == rr) ? 1.0f : fast::exp(gr - gamma_s[cc]);
                    }
                    mv[c] = (r_ok && cc <= rr) ? (qk0[e] * dec * m_inv) : 0.0f;
                    av[c] = (r_ok && cc < rr) ? (br * dec * kk0[e]) : 0.0f;
                }
                wy_st4_dev_h(m_dst + rr * C + c0, mv);
                wy_st4_tg_f(scratch.a_s + rr * A_STRIDE + c0, av);
            }
            if (n_col_tiles > 1) {
                MTPLX_WY_UNROLL for (short nh = 0; nh < 2; ++nh) {
                    const int c0 = 32 + int(nh) * 16 + int(sc.x);
                    float4 mv, av;
                    MTPLX_WY_UNROLL for (short c = 0; c < 4; ++c) {
                        const int cc = c0 + int(c);
                        const short e = nh * 8 + r * 4 + c;
                        float dec = 0.0f;
                        if (r_ok && cc <= rr && seg_s[cc] == sr) {
                            dec = (cc == rr) ? 1.0f : fast::exp(gr - gamma_s[cc]);
                        }
                        mv[c] = (r_ok && cc <= rr) ? (qk1[e] * dec * m_inv) : 0.0f;
                        av[c] = (r_ok && cc < rr) ? (br * dec * kk1[e]) : 0.0f;
                    }
                    wy_st4_dev_h(m_dst + rr * C + c0, mv);
                    wy_st4_tg_f(scratch.a_s + rr * A_STRIDE + c0, av);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Invert diagonal 16x16 blocks (I + A_{sg, sg})^{-1} in exact float32.
        float lt = 1.0f;
        if (lane < 16u) {
            const int c_col = int(lane);
            const threadgroup float* a_diag = scratch.a_s + row_base * A_STRIDE + row_base;
            threadgroup float* d_blk = d_inv + sg * (BLOCK * BLOCK);
            float col_v[BLOCK];
            MTPLX_WY_UNROLL for (int r = 0; r < BLOCK; ++r) {
                col_v[r] = (r == c_col) ? 1.0f : 0.0f;
            }
            for (int r = 1; r < BLOCK; ++r) {
                float acc = 0.0f;
                for (int m = 0; m < r; ++m) {
                    acc = fma(a_diag[r * A_STRIDE + m], col_v[m], acc);
                }
                if (c_col < r) col_v[r] = -acc;
            }
            MTPLX_WY_UNROLL for (int r = 0; r < BLOCK; ++r) {
                d_blk[r * BLOCK + c_col] = col_v[r];
                lt = max(lt, fabs(col_v[r]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Reuse upper triangle of scratch.a_s (5 free 16x16 slots) to hold off-diagonal T blocks.
        threadgroup float* t10_s = scratch.a_s + 0 * BLOCK * A_STRIDE + 2 * BLOCK;
        threadgroup float* t21_s = scratch.a_s + 0 * BLOCK * A_STRIDE + 3 * BLOCK;
        threadgroup float* t32_s = scratch.a_s + 1 * BLOCK * A_STRIDE + 2 * BLOCK;
        threadgroup float* t20_s = scratch.a_s + 1 * BLOCK * A_STRIDE + 3 * BLOCK;
        threadgroup float* t31_s = scratch.a_s + 2 * BLOCK * A_STRIDE + 3 * BLOCK;
        threadgroup float* my_tmp = t_tmp + sg * (BLOCK * BLOCK);
        threadgroup float* t30_s = t_tmp + 1 * (BLOCK * BLOCK);

        // Wave 1 (sg 0,1,2): T_{1,0}, T_{2,1}, T_{3,2}
        if (sg < 3) {
            const int b = sg + 1;
            const int c = sg;
            threadgroup float* slot = (sg == 0) ? t10_s : ((sg == 1) ? t21_s : t32_s);
            wy_sg_mm16<false, false>(
                scratch.a_s + b * BLOCK * A_STRIDE + c * BLOCK, A_STRIDE,
                d_inv + c * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<false, true>(
                d_inv + b * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK,
                slot, A_STRIDE);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int lr = int(lane) >> 2;
            const int lc = (int(lane) & 3) * 4;
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + lr * A_STRIDE + lc)));
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + (lr + 8) * A_STRIDE + lc)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Wave 2 (sg 0,1): T_{2,0}, T_{3,1}
        if (sg < 2) {
            const int b = sg + 2;
            const int c = sg;
            const threadgroup float* t_mid = (sg == 0) ? t10_s : t21_s;
            threadgroup float* slot = (sg == 0) ? t20_s : t31_s;
            wy_sg_mm16<false, false>(
                scratch.a_s + b * BLOCK * A_STRIDE + c * BLOCK, A_STRIDE,
                d_inv + c * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<true, false>(
                scratch.a_s + b * BLOCK * A_STRIDE + (c + 1) * BLOCK, A_STRIDE,
                t_mid, A_STRIDE,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<false, true>(
                d_inv + b * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK,
                slot, A_STRIDE);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int lr = int(lane) >> 2;
            const int lc = (int(lane) & 3) * 4;
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + lr * A_STRIDE + lc)));
            lt = max(lt, wy_max4(wy_ld4_tg_f(slot + (lr + 8) * A_STRIDE + lc)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Wave 3 (sg 0): T_{3,0}
        if (sg == 0) {
            wy_sg_mm16<false, false>(
                scratch.a_s + 3 * BLOCK * A_STRIDE + 0 * BLOCK, A_STRIDE,
                d_inv + 0 * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<true, false>(
                scratch.a_s + 3 * BLOCK * A_STRIDE + 1 * BLOCK, A_STRIDE,
                t10_s, A_STRIDE,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<true, false>(
                scratch.a_s + 3 * BLOCK * A_STRIDE + 2 * BLOCK, A_STRIDE,
                t20_s, A_STRIDE,
                my_tmp, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            wy_sg_mm16<false, true>(
                d_inv + 3 * (BLOCK * BLOCK), BLOCK,
                my_tmp, BLOCK,
                t30_s, BLOCK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const int lr = int(lane) >> 2;
            const int lc = (int(lane) & 3) * 4;
            lt = max(lt, wy_max4(wy_ld4_tg_f(t30_s + lr * BLOCK + lc)));
            lt = max(lt, wy_max4(wy_ld4_tg_f(t30_s + (lr + 8) * BLOCK + lc)));
        }
        lt = simd_max(lt);
        if (lane == 0u) red_s[sg] = lt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float t_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
        const float2 t_sc = wy_pow2_scale(t_max);
        const float t_inv = t_sc.y;
        if (tid == 0) {
            mt_scales[ch_idx * 2u + 0u] = m_sc_val;
            mt_scales[ch_idx * 2u + 1u] = t_sc.x;
        }

        // Write all causal 32-col tiles of T in parallel (scaled half, with blocks (0,1) and (2,3) zeroed).
        const int lr = int(lane) >> 2;       // 0..7
        const int lc = (int(lane) & 3) * 4;  // 0,4,8,12
        // Diagonal block (sg, sg):
        const threadgroup float* db = d_inv + sg * (BLOCK * BLOCK);
        wy_st4_dev_h(t_dst + (row_base + lr) * C + (row_base + lc), wy_ld4_tg_f(db + lr * BLOCK + lc) * t_inv);
        wy_st4_dev_h(t_dst + (row_base + lr + 8) * C + (row_base + lc), wy_ld4_tg_f(db + (lr + 8) * BLOCK + lc) * t_inv);
        // Zero upper-half blocks (0,1) and (2,3) inside K=32 tiles:
        if (sg == 0 || sg == 2) {
            wy_st4_dev_h(t_dst + (row_base + lr) * C + (row_base + BLOCK + lc), float4(0.0f));
            wy_st4_dev_h(t_dst + (row_base + lr + 8) * C + (row_base + BLOCK + lc), float4(0.0f));
        }
        // Off-diagonal 6 blocks spread across 4 simdgroups (2 blocks max per sg):
        if (sg == 0) {
            wy_st4_dev_h(t_dst + (1 * BLOCK + lr) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t10_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (1 * BLOCK + lr + 8) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t10_s + (lr + 8) * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t30_s + lr * BLOCK + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr + 8) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t30_s + (lr + 8) * BLOCK + lc) * t_inv);
        } else if (sg == 1) {
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t21_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr + 8) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t21_s + (lr + 8) * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t20_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (2 * BLOCK + lr + 8) * C + (0 * BLOCK + lc), wy_ld4_tg_f(t20_s + (lr + 8) * A_STRIDE + lc) * t_inv);
        } else if (sg == 2) {
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr) * C + (2 * BLOCK + lc), wy_ld4_tg_f(t32_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr + 8) * C + (2 * BLOCK + lc), wy_ld4_tg_f(t32_s + (lr + 8) * A_STRIDE + lc) * t_inv);
        } else {
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t31_s + lr * A_STRIDE + lc) * t_inv);
            wy_st4_dev_h(t_dst + (3 * BLOCK + lr + 8) * C + (1 * BLOCK + lc), wy_ld4_tg_f(t31_s + (lr + 8) * A_STRIDE + lc) * t_inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_SCAN_SRC = r"""
    constexpr int C = 64;
    constexpr int VT = 32;
    constexpr int K_PER_SG = Dk / 4;
    constexpr int K_FRAGS = K_PER_SG / 16;  // 2 for Dk=128, 1 for Dk=64

    const int tid = int(thread_position_in_threadgroup.x);
    const int sg = int(simdgroup_index_in_threadgroup);  // 0..3
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int dv_tile = int(threadgroup_position_in_grid.y);
    const int bhv = int(threadgroup_position_in_grid.z);
    const int b_idx = bhv / Hv;
    const int hv_idx = bhv % Hv;
    const int hk_idx = hv_idx / (Hv / Hk);
    const int bhk = b_idx * Hk + hk_idx;
    const int dv0 = dv_tile * VT;
    const int seq_len = int(T_len);
    const int num_chunks = (seq_len + C - 1) / C;

    // 16 KB float32 state + 4 KB half R/U scratch + 1.5 KB double-buffered scalars = 21.5 KB <= 32 KB.
    alignas(16) threadgroup float st_tile[Dk * VT];
    alignas(16) threadgroup half ru_tile[C * VT];
    threadgroup float ds_s[2][C];
    threadgroup float dt_s[2][C];
    threadgroup float b_s[2][C];
    threadgroup float red_s[8];

    const device BetaT* beta_head = beta + size_t(b_idx) * size_t(seq_len) * size_t(Hv) + size_t(hv_idx);
    const device float* ds_head = d_state + size_t(bhv) * size_t(seq_len);
    const device float* dt_head = d_tail + size_t(bhv) * size_t(seq_len);

    // Load initial float32 state slice [VT, Dk] transposed -> st_tile[Dk, VT],
    // find initial max, and prefetch chunk 0 scalars before the single prologue barrier.
    const size_t st_base = (size_t(bhv) * size_t(Dv) + size_t(dv0)) * size_t(Dk);
    const device float* st_in_ptr = state_in + st_base;
    float s_lmax = 0.0f;
    for (int idx = tid; idx < VT * (Dk / 4); idx += 128) {
        const int lv = idx / (Dk / 4);
        const int lk4 = (idx - lv * (Dk / 4)) * 4;
        const float4 sv = *reinterpret_cast<const device float4*>(st_in_ptr + lv * Dk + lk4);
        s_lmax = max(s_lmax, wy_max4(sv));
        st_tile[(lk4 + 0) * VT + lv] = sv.x;
        st_tile[(lk4 + 1) * VT + lv] = sv.y;
        st_tile[(lk4 + 2) * VT + lv] = sv.z;
        st_tile[(lk4 + 3) * VT + lv] = sv.w;
    }
    if (tid < C) {
        const int clen0 = min(C, seq_len);
        if (tid < clen0) {
            ds_s[0][tid] = ds_head[tid];
            dt_s[0][tid] = dt_head[tid];
            b_s[0][tid] = float(beta_head[size_t(tid) * size_t(Hv)]);
        } else {
            ds_s[0][tid] = 0.0f;
            dt_s[0][tid] = 0.0f;
            b_s[0][tid] = 0.0f;
        }
    }
    s_lmax = simd_max(s_lmax);
    if (lane == 0u) red_s[sg] = s_lmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));

    const short2 sc = wy_nax_coord(lane);
    constexpr auto d_nn = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d_tn = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, true, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<d_nn, execution_simdgroup> mm_nn;
    mpp::tensor_ops::matmul2d<d_tn, execution_simdgroup> mm_tn;

    auto fa0 = mm_nn.get_left_input_cooperative_tensor<half, half, float>();
    auto fa1 = mm_nn.get_left_input_cooperative_tensor<half, half, float>();
    auto fb  = mm_nn.get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = mm_nn.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(fa0)>,
        metal::remove_addrspace_t<decltype(fb)>, float>();
    auto acc1 = mm_nn.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(fa1)>,
        metal::remove_addrspace_t<decltype(fb)>, float>();
    auto fta0 = mm_tn.get_left_input_cooperative_tensor<half, half, float>();
    auto fta1 = mm_tn.get_left_input_cooperative_tensor<half, half, float>();

    auto tRU = tensor<threadgroup half, extents<int, VT, C>, tensor_inline>(
        ru_tile, extents<int, VT, C>());

    const size_t k_row_stride = size_t(Hk * Dk);
    const size_t v_row_stride = size_t(Hv * Dv);
    const device InT* k_head = k + (size_t(b_idx) * size_t(seq_len) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);
    const device InT* q_head = q + (size_t(b_idx) * size_t(seq_len) * size_t(Hk) + size_t(hk_idx)) * size_t(Dk);
    const device InT* v_head = v + (size_t(b_idx) * size_t(seq_len) * size_t(Hv) + size_t(hv_idx)) * size_t(Dv) + size_t(dv0);
    device InT* y_head = y + (size_t(b_idx) * size_t(seq_len) * size_t(Hv) + size_t(hv_idx)) * size_t(Dv) + size_t(dv0);
    const device float* dc_head = d_chunk + size_t(bhv) * size_t(num_chunks);
    const device float* mt_head = mt_scales + size_t(bhv) * size_t(num_chunks) * 2u;
    const device float* kq_head = kq_scales + size_t(bhk) * size_t(num_chunks) * 2u;
    const size_t head_mat_base = size_t(bhv) * size_t(num_chunks) * size_t(C * C);

    const int sg_row0 = sg * 16;
    const int sg_k0 = sg * K_PER_SG;
    const int r0 = sg_row0 + int(sc.y);
    const int r1 = r0 + 8;

    for (int chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
        const int t0 = chunk_idx * C;
        const int clen = min(C, seq_len - t0);
        const bool full = (clen == C);
        const size_t mat_off = head_mat_base + size_t(chunk_idx) * size_t(C * C);
        const float k_sc = kq_head[chunk_idx * 2 + 0];
        const float q_sc = kq_head[chunk_idx * 2 + 1];
        const float k_inv = 1.0f / k_sc;
        const float q_inv = 1.0f / q_sc;
        const float m_sc = mt_head[chunk_idx * 2 + 0];
        const float t_sc = mt_head[chunk_idx * 2 + 1];
        const float2 st_p = wy_pow2_scale(s_max);
        const float s_sc = st_p.x;
        const float s_inv = st_p.y;

        const int cur = chunk_idx & 1;

        // Phase 1: ks = K @ S^T (acc0), qs = Q @ S^T (acc1) using power-of-two scaled half NAX.
        MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        const bool r0_ok = full || (r0 < clen);
        const bool r1_ok = full || (r1 < clen);
        if ((full || sg_row0 < clen) && s_max > 0.0f) {
            const device InT* kr0 = k_head + size_t(t0 + (r0_ok ? r0 : 0)) * k_row_stride + int(sc.x);
            const device InT* kr1 = k_head + size_t(t0 + (r1_ok ? r1 : 0)) * k_row_stride + int(sc.x);
            const device InT* qr0 = q_head + size_t(t0 + (r0_ok ? r0 : 0)) * k_row_stride + int(sc.x);
            const device InT* qr1 = q_head + size_t(t0 + (r1_ok ? r1 : 0)) * k_row_stride + int(sc.x);
            for (int k0 = 0; k0 < Dk; k0 += 32) {
                MTPLX_WY_UNROLL for (int kh = 0; kh < 2; ++kh) {
                    const int ko = k0 + kh * 16;
                    const half4 kv0 = r0_ok ? half4(wy_ld4_dev(kr0 + ko) * k_inv) : half4(0.0h);
                    const half4 kv1 = r1_ok ? half4(wy_ld4_dev(kr1 + ko) * k_inv) : half4(0.0h);
                    const half4 qv0 = r0_ok ? half4(wy_ld4_dev(qr0 + ko) * q_inv) : half4(0.0h);
                    const half4 qv1 = r1_ok ? half4(wy_ld4_dev(qr1 + ko) * q_inv) : half4(0.0h);
                    fa0[kh*8+0]=kv0.x; fa0[kh*8+1]=kv0.y; fa0[kh*8+2]=kv0.z; fa0[kh*8+3]=kv0.w;
                    fa0[kh*8+4]=kv1.x; fa0[kh*8+5]=kv1.y; fa0[kh*8+6]=kv1.z; fa0[kh*8+7]=kv1.w;
                    fa1[kh*8+0]=qv0.x; fa1[kh*8+1]=qv0.y; fa1[kh*8+2]=qv0.z; fa1[kh*8+3]=qv0.w;
                    fa1[kh*8+4]=qv1.x; fa1[kh*8+5]=qv1.y; fa1[kh*8+6]=qv1.z; fa1[kh*8+7]=qv1.w;

                    const threadgroup float* sb = st_tile + (ko + int(sc.y)) * VT + int(sc.x);
                    const half4 s0 = half4(wy_ld4_tg_f(sb) * s_inv);
                    const half4 s1 = half4(wy_ld4_tg_f(sb + 8 * VT) * s_inv);
                    const half4 s2 = half4(wy_ld4_tg_f(sb + 16) * s_inv);
                    const half4 s3 = half4(wy_ld4_tg_f(sb + 8 * VT + 16) * s_inv);
                    fb[kh*16+0]=s0.x; fb[kh*16+1]=s0.y; fb[kh*16+2]=s0.z; fb[kh*16+3]=s0.w;
                    fb[kh*16+4]=s1.x; fb[kh*16+5]=s1.y; fb[kh*16+6]=s1.z; fb[kh*16+7]=s1.w;
                    fb[kh*16+8]=s2.x; fb[kh*16+9]=s2.y; fb[kh*16+10]=s2.z; fb[kh*16+11]=s2.w;
                    fb[kh*16+12]=s3.x; fb[kh*16+13]=s3.y; fb[kh*16+14]=s3.z; fb[kh*16+15]=s3.w;
                }
                mm_nn.run(fa0, fb, acc0);
                mm_nn.run(fa1, fb, acc1);
            }
        }
        const float ks_mul = k_sc * s_sc;
        const float qs_mul = q_sc * s_sc;
        const float ds0v = r0_ok ? ds_s[cur][r0] : 0.0f;
        const float ds1v = r1_ok ? ds_s[cur][r1] : 0.0f;
        const float b0v = r0_ok ? b_s[cur][r0] : 0.0f;
        const float b1v = r1_ok ? b_s[cur][r1] : 0.0f;

        float4 res0a(0.0f), res0b(0.0f), res1a(0.0f), res1b(0.0f);
        if (r0_ok) {
            const device InT* vr0 = v_head + size_t(t0 + r0) * v_row_stride + int(sc.x);
            const float dks0 = ds0v * ks_mul;
            const float dqs0 = ds0v * qs_mul;
            res0a = b0v * (wy_ld4_dev(vr0) - dks0 * float4(acc0[0], acc0[1], acc0[2], acc0[3]));
            res0b = b0v * (wy_ld4_dev(vr0 + 16) - dks0 * float4(acc0[8], acc0[9], acc0[10], acc0[11]));
            acc1[0]*=dqs0; acc1[1]*=dqs0; acc1[2]*=dqs0; acc1[3]*=dqs0;
            acc1[8]*=dqs0; acc1[9]*=dqs0; acc1[10]*=dqs0; acc1[11]*=dqs0;
        }
        if (r1_ok) {
            const device InT* vr1 = v_head + size_t(t0 + r1) * v_row_stride + int(sc.x);
            const float dks1 = ds1v * ks_mul;
            const float dqs1 = ds1v * qs_mul;
            res1a = b1v * (wy_ld4_dev(vr1) - dks1 * float4(acc0[4], acc0[5], acc0[6], acc0[7]));
            res1b = b1v * (wy_ld4_dev(vr1 + 16) - dks1 * float4(acc0[12], acc0[13], acc0[14], acc0[15]));
            acc1[4]*=dqs1; acc1[5]*=dqs1; acc1[6]*=dqs1; acc1[7]*=dqs1;
            acc1[12]*=dqs1; acc1[13]*=dqs1; acc1[14]*=dqs1; acc1[15]*=dqs1;
        }
        float r_lm = max(max(wy_max4(res0a), wy_max4(res0b)), max(wy_max4(res1a), wy_max4(res1b)));
        r_lm = simd_max(r_lm);
        if (lane == 0u) red_s[4 + sg] = r_lm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float r_max = max(max(red_s[4], red_s[5]), max(red_s[6], red_s[7]));
        const float2 r_p = wy_pow2_scale(r_max);
        const float r_sc = r_p.x;
        const float r_inv = r_p.y;

        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x), res0a * r_inv);
        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x) + 16, res0b * r_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x), res1a * r_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x) + 16, res1b * r_inv);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 2: U = T @ R (causal K=32 tiles via hardware tensor_inline DMA).
        MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) acc0[e] = 0.0f;
        if ((full || sg_row0 < clen) && r_max > 0.0f) {
            auto tT = tensor<device half, extents<int, C, C>, tensor_inline>(
                const_cast<device half*>(t_in + mat_off), extents<int, C, C>());
            for (int m0 = 0; m0 <= sg_row0; m0 += 32) {
                auto sl_t = tT.slice<32, 16>(m0, sg_row0);
                auto sl_r = tRU.slice<VT, 32>(0, m0);
                mm_nn.run(sl_t, sl_r, acc0);
            }
        }
        const float tr_mul = t_sc * r_sc;
        const float4 u0a = r0_ok ? (tr_mul * float4(acc0[0], acc0[1], acc0[2], acc0[3])) : float4(0.0f);
        const float4 u0b = r0_ok ? (tr_mul * float4(acc0[8], acc0[9], acc0[10], acc0[11])) : float4(0.0f);
        const float4 u1a = r1_ok ? (tr_mul * float4(acc0[4], acc0[5], acc0[6], acc0[7])) : float4(0.0f);
        const float4 u1b = r1_ok ? (tr_mul * float4(acc0[12], acc0[13], acc0[14], acc0[15])) : float4(0.0f);
        float u_lm = max(max(wy_max4(u0a), wy_max4(u0b)), max(wy_max4(u1a), wy_max4(u1b)));
        u_lm = simd_max(u_lm);
        if (lane == 0u) red_s[sg] = u_lm;
        // Single barrier serves both R-read completion and red_s publication!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float u_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
        const float2 u_p = wy_pow2_scale(u_max);
        const float u_sc = u_p.x;
        const float u_inv = u_p.y;

        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x), u0a * u_inv);
        wy_st4_tg_h(ru_tile + r0 * VT + int(sc.x) + 16, u0b * u_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x), u1a * u_inv);
        wy_st4_tg_h(ru_tile + r1 * VT + int(sc.x) + 16, u1b * u_inv);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Phase 3: Y = acc1 + M @ U (causal K=32 tiles).
        if (full || sg_row0 < clen) {
            MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) acc0[e] = 0.0f;
            if (u_max > 0.0f) {
                auto tM = tensor<device half, extents<int, C, C>, tensor_inline>(
                    const_cast<device half*>(m_in + mat_off), extents<int, C, C>());
                for (int m0 = 0; m0 <= sg_row0; m0 += 32) {
                    auto sl_m = tM.slice<32, 16>(m0, sg_row0);
                    auto sl_u = tRU.slice<VT, 32>(0, m0);
                    mm_nn.run(sl_m, sl_u, acc0);
                }
            }
            const float mu_mul = m_sc * u_sc;
            if (r0_ok) {
                device InT* yr0 = y_head + size_t(t0 + r0) * v_row_stride + int(sc.x);
                wy_st4_dev(yr0, fma(float4(acc0[0], acc0[1], acc0[2], acc0[3]), mu_mul, float4(acc1[0], acc1[1], acc1[2], acc1[3])));
                wy_st4_dev(yr0 + 16, fma(float4(acc0[8], acc0[9], acc0[10], acc0[11]), mu_mul, float4(acc1[8], acc1[9], acc1[10], acc1[11])));
            }
            if (r1_ok) {
                device InT* yr1 = y_head + size_t(t0 + r1) * v_row_stride + int(sc.x);
                wy_st4_dev(yr1, fma(float4(acc0[4], acc0[5], acc0[6], acc0[7]), mu_mul, float4(acc1[4], acc1[5], acc1[6], acc1[7])));
                wy_st4_dev(yr1 + 16, fma(float4(acc0[12], acc0[13], acc0[14], acc0[15]), mu_mul, float4(acc1[12], acc1[13], acc1[14], acc1[15])));
            }
        }

        // Phase 4: S^T <- d_chunk * S^T + (d_tail * K)^T @ U (hardware transpose_a=true).
        MTPLX_WY_UNROLL for (short e = 0; e < 16; ++e) {
            acc0[e] = 0.0f;
            acc1[e] = 0.0f;
        }
        if (u_max > 0.0f) {
            const int m_limit = full ? C : ((clen + 31) & ~31);
            for (int m0 = 0; m0 < m_limit; m0 += 32) {
                MTPLX_WY_UNROLL for (int kh = 0; kh < 2; ++kh) {
                    const int mr0 = m0 + kh * 16 + int(sc.y);
                    const int mr1 = mr0 + 8;
                    const bool mv0_ok = full || (mr0 < clen);
                    const bool mv1_ok = full || (mr1 < clen);
                    const float w0 = mv0_ok ? (dt_s[cur][mr0] * k_inv) : 0.0f;
                    const float w1 = mv1_ok ? (dt_s[cur][mr1] * k_inv) : 0.0f;
                    const device InT* kp0 = k_head + size_t(t0 + (mv0_ok ? mr0 : 0)) * k_row_stride + sg_k0 + int(sc.x);
                    const device InT* kp1 = k_head + size_t(t0 + (mv1_ok ? mr1 : 0)) * k_row_stride + sg_k0 + int(sc.x);
                    const half4 k0a = mv0_ok ? half4(wy_ld4_dev(kp0) * w0) : half4(0.0h);
                    const half4 k1a = mv1_ok ? half4(wy_ld4_dev(kp1) * w1) : half4(0.0h);
                    fta0[kh*8+0]=k0a.x; fta0[kh*8+1]=k0a.y; fta0[kh*8+2]=k0a.z; fta0[kh*8+3]=k0a.w;
                    fta0[kh*8+4]=k1a.x; fta0[kh*8+5]=k1a.y; fta0[kh*8+6]=k1a.z; fta0[kh*8+7]=k1a.w;
                    if constexpr (K_FRAGS == 2) {
                        const half4 k0b = mv0_ok ? half4(wy_ld4_dev(kp0 + 16) * w0) : half4(0.0h);
                        const half4 k1b = mv1_ok ? half4(wy_ld4_dev(kp1 + 16) * w1) : half4(0.0h);
                        fta1[kh*8+0]=k0b.x; fta1[kh*8+1]=k0b.y; fta1[kh*8+2]=k0b.z; fta1[kh*8+3]=k0b.w;
                        fta1[kh*8+4]=k1b.x; fta1[kh*8+5]=k1b.y; fta1[kh*8+6]=k1b.z; fta1[kh*8+7]=k1b.w;
                    }
                }
                auto sl_u = tRU.slice<VT, 32>(0, m0);
                mm_tn.run(fta0, sl_u, acc0);
                if constexpr (K_FRAGS == 2) {
                    mm_tn.run(fta1, sl_u, acc1);
                }
            }
        }

        const float cd = dc_head[chunk_idx];
        const float ku_mul = k_sc * u_sc;
        threadgroup float* sw = st_tile + (sg_k0 + int(sc.y)) * VT + int(sc.x);
        const float4 ns0 = fma(float4(acc0[0], acc0[1], acc0[2], acc0[3]), ku_mul, cd * wy_ld4_tg_f(sw));
        const float4 ns1 = fma(float4(acc0[4], acc0[5], acc0[6], acc0[7]), ku_mul, cd * wy_ld4_tg_f(sw + 8 * VT));
        const float4 ns2 = fma(float4(acc0[8], acc0[9], acc0[10], acc0[11]), ku_mul, cd * wy_ld4_tg_f(sw + 16));
        const float4 ns3 = fma(float4(acc0[12], acc0[13], acc0[14], acc0[15]), ku_mul, cd * wy_ld4_tg_f(sw + 8 * VT + 16));
        wy_st4_tg_f(sw, ns0);
        wy_st4_tg_f(sw + 8 * VT, ns1);
        wy_st4_tg_f(sw + 16, ns2);
        wy_st4_tg_f(sw + 8 * VT + 16, ns3);
        float nlmax = max(max(wy_max4(ns0), wy_max4(ns1)), max(wy_max4(ns2), wy_max4(ns3)));
        if constexpr (K_FRAGS == 2) {
            threadgroup float* sw2 = sw + 16 * VT;
            const float4 nt0 = fma(float4(acc1[0], acc1[1], acc1[2], acc1[3]), ku_mul, cd * wy_ld4_tg_f(sw2));
            const float4 nt1 = fma(float4(acc1[4], acc1[5], acc1[6], acc1[7]), ku_mul, cd * wy_ld4_tg_f(sw2 + 8 * VT));
            const float4 nt2 = fma(float4(acc1[8], acc1[9], acc1[10], acc1[11]), ku_mul, cd * wy_ld4_tg_f(sw2 + 16));
            const float4 nt3 = fma(float4(acc1[12], acc1[13], acc1[14], acc1[15]), ku_mul, cd * wy_ld4_tg_f(sw2 + 8 * VT + 16));
            wy_st4_tg_f(sw2, nt0);
            wy_st4_tg_f(sw2 + 8 * VT, nt1);
            wy_st4_tg_f(sw2 + 16, nt2);
            wy_st4_tg_f(sw2 + 8 * VT + 16, nt3);
            nlmax = max(nlmax, max(max(wy_max4(nt0), wy_max4(nt1)), max(wy_max4(nt2), wy_max4(nt3))));
        }
        // Prefetch next chunk's scalars into the alternate buffer before the single epilogue barrier.
        if (chunk_idx + 1 < num_chunks && tid < C) {
            const int nxt = cur ^ 1;
            const int nt0 = (chunk_idx + 1) * C;
            const int nclen = min(C, seq_len - nt0);
            if (tid < nclen) {
                ds_s[nxt][tid] = ds_head[nt0 + tid];
                dt_s[nxt][tid] = dt_head[nt0 + tid];
                b_s[nxt][tid] = float(beta_head[size_t(nt0 + tid) * size_t(Hv)]);
            } else {
                ds_s[nxt][tid] = 0.0f;
                dt_s[nxt][tid] = 0.0f;
                b_s[nxt][tid] = 0.0f;
            }
        }
        nlmax = simd_max(nlmax);
        if (lane == 0u) red_s[sg] = nlmax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_max = max(max(red_s[0], red_s[1]), max(red_s[2], red_s[3]));
    }

    device float* st_out_ptr = state_out + st_base;
    for (int idx = tid; idx < VT * (Dk / 4); idx += 128) {
        const int lv = idx / (Dk / 4);
        const int lk4 = (idx - lv * (Dk / 4)) * 4;
        *reinterpret_cast<device float4*>(st_out_ptr + lv * Dk + lk4) = float4(
            st_tile[(lk4 + 0) * VT + lv],
            st_tile[(lk4 + 1) * VT + lv],
            st_tile[(lk4 + 2) * VT + lv],
            st_tile[(lk4 + 3) * VT + lv]);
    }
"""


@lru_cache(maxsize=1)
def _precompute_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_wy_precompute_c64",
        input_names=["q", "k", "g_in", "beta", "T_len"],
        output_names=["m_out", "t_out", "d_state", "d_tail", "d_chunk", "mt_scales", "kq_scales"],
        header=_HEADER,
        source=_PRECOMPUTE_SRC,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _scan_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_gdn_wy_scan_c64",
        input_names=[
            "q", "k", "v", "beta",
            "m_in", "t_in", "d_state", "d_tail", "d_chunk",
            "mt_scales", "kq_scales",
            "state_in", "T_len",
        ],
        output_names=["y", "state_out"],
        header=_HEADER,
        source=_SCAN_SRC,
        ensure_row_contiguous=True,
    )


def applies(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    chunk_size: int = CHUNK_SIZE,
    min_rows: int = MIN_ROWS,
) -> bool:
    """Metadata-only eligibility check for chunked WY NAX prefill."""
    if int(chunk_size) != CHUNK_SIZE:
        return False
    arrays = (q, k, v, beta, g, state_in)
    if any(not isinstance(a, mx.array) for a in arrays):
        return False
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or g.ndim != 3 or beta.ndim != 3:
        return False
    if state_in.ndim != 4 or state_in.dtype != mx.float32:
        return False
    batch, rows, key_heads, key_dim = (int(x) for x in k.shape)
    if rows < int(min_rows) or batch <= 0:
        return False
    if tuple(int(x) for x in q.shape) != (batch, rows, key_heads, key_dim):
        return False
    if int(v.shape[0]) != batch or int(v.shape[1]) != rows:
        return False
    value_heads, value_dim = (int(x) for x in v.shape[2:])
    if key_heads <= 0 or value_heads <= 0 or (value_heads % key_heads) != 0:
        return False
    if key_dim not in _SUPPORTED_DK or value_dim <= 0 or (value_dim % _VT) != 0:
        return False
    if tuple(int(x) for x in g.shape) != (batch, rows, value_heads):
        return False
    if tuple(int(x) for x in beta.shape) != (batch, rows, value_heads):
        return False
    if tuple(int(x) for x in state_in.shape) != (batch, value_heads, value_dim, key_dim):
        return False
    if q.dtype not in _SUPPORTED_DTYPES or k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if g.dtype not in _SUPPORTED_DTYPES or beta.dtype not in _SUPPORTED_DTYPES:
        return False
    try:
        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def launch_chunked_wy_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    is_log_g: bool = False,
) -> tuple[mx.array, mx.array]:
    """Directly dispatch the two-stage chunked WY NAX Metal kernels (any ``T >= 1``)."""
    batch, rows, key_heads, key_dim = (int(x) for x in k.shape)
    value_heads, value_dim = (int(x) for x in v.shape[2:])
    num_chunks = (rows + CHUNK_SIZE - 1) // CHUNK_SIZE
    t_arr = mx.array(rows, dtype=mx.int32)

    m_out, t_out, d_state, d_tail, d_chunk, mt_scales, kq_scales = _precompute_kernel()(
        inputs=[q, k, g, beta, t_arr],
        template=[
            ("InT", q.dtype),
            ("GateT", g.dtype),
            ("BetaT", beta.dtype),
            ("Dk", key_dim),
            ("Hk", key_heads),
            ("Hv", value_heads),
            ("IS_LOG_G", bool(is_log_g)),
        ],
        grid=(_THREADS, num_chunks, batch * key_heads),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[
            (batch * value_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
            (batch * value_heads, num_chunks, CHUNK_SIZE, CHUNK_SIZE),
            (batch * value_heads, rows),
            (batch * value_heads, rows),
            (batch * value_heads, num_chunks),
            (batch * value_heads, num_chunks, 2),
            (batch * key_heads, num_chunks, 2),
        ],
        output_dtypes=[
            mx.float16, mx.float16, mx.float32, mx.float32, mx.float32, mx.float32, mx.float32
        ],
    )

    y, state_out = _scan_kernel()(
        inputs=[
            q, k, v, beta,
            m_out, t_out, d_state, d_tail, d_chunk,
            mt_scales, kq_scales,
            state_in, t_arr,
        ],
        template=[
            ("InT", q.dtype),
            ("BetaT", beta.dtype),
            ("Dk", key_dim),
            ("Dv", value_dim),
            ("Hk", key_heads),
            ("Hv", value_heads),
        ],
        grid=(_THREADS, value_dim // _VT, batch * value_heads),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[(batch, rows, value_heads, value_dim), tuple(state_in.shape)],
        output_dtypes=[q.dtype, mx.float32],
    )
    return y, state_out


def _relative_rms(ours: mx.array, reference: mx.array) -> mx.array:
    of = ours.astype(mx.float32)
    rf = reference.astype(mx.float32)
    diff = of - rf
    return mx.sqrt(mx.mean(diff * diff)) / mx.maximum(
        mx.sqrt(mx.mean(rf * rf)), mx.array(1e-30, dtype=mx.float32)
    )


def _fail(key: tuple, reason: str) -> None:
    _CHECKED[key] = False
    _STATS["check_failures"] += 1
    print(
        f"[gdn-chunked-wy-nax] off for {key}: {reason}; falling back to sequential recurrence",
        file=sys.stderr,
        flush=True,
    )
    from mtplx import demotions

    demotions.note("gdn_wide_recurrence_check_failed", f"wy_nax: {reason}")


def _check(key: tuple, q, k, v, beta, g, state_in, *, is_log_g: bool) -> bool:
    """First-use check on a tiny prefix (<= 128 rows) against stock gated_delta_kernel."""
    from mlx_lm.models.gated_delta import gated_delta_kernel

    _STATS["checks"] += 1
    head = min(int(k.shape[1]), _CHECK_ROWS)
    qs, ks, vs = q[:, :head], k[:, :head], v[:, :head]
    bs, gs = beta[:, :head], g[:, :head]
    g_lin = mx.exp(gs.astype(mx.float32)) if is_log_g else gs
    try:
        ours_y, ours_state = launch_chunked_wy_nax(
            qs, ks, vs, bs, gs, state_in, is_log_g=is_log_g
        )
        ref_y, ref_state = gated_delta_kernel(qs, ks, vs, g_lin, bs, state_in)
        out_rms = _relative_rms(ours_y, ref_y)
        st_rms = _relative_rms(ours_state, ref_state)
        finite = mx.logical_and(
            mx.all(mx.isfinite(ours_y.astype(mx.float32))),
            mx.all(mx.isfinite(ours_state)),
        )
        mx.eval(out_rms, st_rms, finite)
        out_f = float(out_rms.item())
        st_f = float(st_rms.item())
        fin_b = bool(finite.item())
    except Exception as exc:
        _fail(key, f"{type(exc).__name__}: {exc}")
        return False
    _LAST_CHECK.update(output_rms=out_f, state_rms=st_f, rows=float(head))
    if not fin_b or not (out_f <= _OUTPUT_RMS_BOUND and st_f <= _STATE_RMS_BOUND):
        _fail(
            key,
            f"prefix mismatch out_rms={out_f:.2e} state_rms={st_f:.2e} "
            f"(bounds {_OUTPUT_RMS_BOUND:.0e}, {_STATE_RMS_BOUND:.0e}), finite={fin_b}",
        )
        return False
    _CHECKED[key] = True
    print(
        f"[gdn-chunked-wy-nax] on for {key}: first {head} rows within {out_f:.1e} RMS "
        f"(outputs) and {st_f:.1e} (state) of the stock kernel",
        file=sys.stderr,
        flush=True,
    )
    return True


def warmup_chunked_wy_nax(
    *,
    dtype: mx.Dtype = mx.bfloat16,
    key_heads: int = 16,
    key_dim: int = 128,
    value_heads: int = 32,
    value_dim: int = 128,
    gate_dtype: mx.Dtype = mx.float32,
    beta_dtype: mx.Dtype | None = None,
    is_log_g: bool = True,
) -> bool:
    """Pre-compile and verify the chunked WY NAX kernels outside cold Turn-1 TTFT.

    Runs the tiny 128-row synthetic canary once per template key (< 2 MB temp RAM)
    and latches the verdict in ``_CHECKED``. Returns True when newly verified.
    """
    if not enabled():
        return False
    bdt = dtype if beta_dtype is None else beta_dtype
    if dtype not in _SUPPORTED_DTYPES or gate_dtype not in _SUPPORTED_DTYPES or bdt not in _SUPPORTED_DTYPES:
        return False
    hk, dk, hv, dv = int(key_heads), int(key_dim), int(value_heads), int(value_dim)
    if hk <= 0 or hv <= 0 or (hv % hk) != 0 or dk not in _SUPPORTED_DK or dv <= 0 or (dv % _VT) != 0:
        return False
    try:
        if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
            return False
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False
    key = (str(dtype), str(gate_dtype), str(bdt), hk, dk, hv, dv, bool(is_log_g))
    if _CHECKED.get(key) is not None:
        return False
    rng = mx.random.key(29)
    k_q, k_k, k_v, k_b, k_g = mx.random.split(rng, 5)
    head = _CHECK_ROWS
    q = (mx.random.normal((1, head, hk, dk), key=k_q) * (dk ** -0.5)).astype(dtype)
    k = (mx.random.normal((1, head, hk, dk), key=k_k) * (dk ** -0.5)).astype(dtype)
    v = (mx.random.normal((1, head, hv, dv), key=k_v) * 0.25).astype(dtype)
    beta = mx.sigmoid(mx.random.normal((1, head, hv), key=k_b)).astype(bdt)
    log_g = -mx.abs(mx.random.normal((1, head, hv), key=k_g) * 0.15) - 0.01
    g = log_g.astype(gate_dtype) if is_log_g else mx.exp(log_g).astype(gate_dtype)
    state_in = mx.zeros((1, hv, dv, dk), dtype=mx.float32)
    return _check(key, q, k, v, beta, g, state_in, is_log_g=is_log_g)


def try_chunked_wy_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    chunk_size: int = CHUNK_SIZE,
    is_log_g: bool = False,
) -> tuple[mx.array, mx.array] | None:
    """Run chunked WY NAX if eligible and verified; otherwise return ``None``."""
    if not enabled():
        return None
    if not applies(q, k, v, beta, g, state_in, chunk_size=chunk_size, min_rows=MIN_ROWS):
        return None
    key = (
        str(q.dtype),
        str(g.dtype),
        str(beta.dtype),
        int(k.shape[2]),
        int(k.shape[3]),
        int(v.shape[2]),
        int(v.shape[3]),
        bool(is_log_g),
    )
    passed = _CHECKED.get(key)
    if passed is None:
        from mtplx.compile_state import in_compiled_step_body

        if in_compiled_step_body():
            _STATS["unchecked_calls"] += 1
            return None
        passed = _check(key, q, k, v, beta, g, state_in, is_log_g=is_log_g)
    if not passed:
        _STATS["fallbacks"] += 1
        return None
    _STATS["calls"] += 1
    _STATS["wy_calls"] += 1
    return launch_chunked_wy_nax(q, k, v, beta, g, state_in, is_log_g=is_log_g)


def gdn_chunked_wy_nax(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    beta: mx.array,
    g: mx.array,
    state_in: mx.array,
    *,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[mx.array, mx.array]:
    """Chunked WY Gated DeltaNet prefill (active iff ``nax_available() and T >= 256``).

    Args:
        q: Queries ``[B, T, Hk, Dk]`` (``bfloat16``, ``float16``, or ``float32``).
        k: Keys ``[B, T, Hk, Dk]`` (same dtype as ``q``).
        v: Values ``[B, T, Hv, Dv]`` (same dtype as ``q``).
        beta: Update gates ``[B, T, Hv]``.
        g: Linear decay gates ``[B, T, Hv]`` in ``[0, 1]``.
        state_in: Initial recurrent state ``[B, Hv, Dv, Dk]`` in ``float32``.
        chunk_size: Chunk width (default and NAX fast path: ``64``).

    Returns:
        ``(y, state_out)`` with ``y`` matching ``q.dtype`` and ``state_out`` in ``float32``.
    """
    served = try_chunked_wy_nax(
        q, k, v, beta, g, state_in, chunk_size=chunk_size, is_log_g=False
    )
    if served is not None:
        return served
    from mlx_lm.models.gated_delta import gated_delta_kernel, gated_delta_ops

    if mx.metal.is_available() and mx.default_device() == mx.gpu:
        return gated_delta_kernel(q, k, v, g, beta, state_in)
    return gated_delta_ops(q, k, v, g, beta, state_in)
