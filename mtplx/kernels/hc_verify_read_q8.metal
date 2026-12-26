// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hc_verify_read_q8.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER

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

// END _HEADER

// MARK: - _NAX_HEADER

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

// END _NAX_HEADER

// MARK: - _FUSED_L1_SOURCE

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

// END _FUSED_L1_SOURCE

// MARK: - _FUSED_L2_SOURCE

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

// END _FUSED_L2_SOURCE

// MARK: - _NORM_SOURCE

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

// END _NORM_SOURCE

// MARK: - _DOWN_SOURCE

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

// END _DOWN_SOURCE

// MARK: - _UP_SOURCE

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

// END _UP_SOURCE

// MARK: - _NAX_DOWN_SOURCE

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

// END _NAX_DOWN_SOURCE

// MARK: - _NAX_REDUCE_SOURCE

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

// END _NAX_REDUCE_SOURCE

// MARK: - _NAX_UP_SOURCE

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

// END _NAX_UP_SOURCE
