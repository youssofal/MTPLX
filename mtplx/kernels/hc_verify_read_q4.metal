// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hc_verify_read_q4.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _FUSED_L1_Q4_SOURCE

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

// END _FUSED_L1_Q4_SOURCE

// MARK: - _FUSED_L2_Q4_SOURCE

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

// END _FUSED_L2_Q4_SOURCE
