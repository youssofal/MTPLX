// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of v3_hc_decode.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _RESIDUAL_WRITE_SOURCE

    const uint d = threadgroup_position_in_grid.x * 32u + thread_position_in_threadgroup.x;
    const uint w = threadgroup_position_in_grid.y;
    const uint H = uint(block_out_shape[1]);
    const uint C = uint(inject_shape[1]);
    if (d >= H) {
        return;
    }
    const T b_val = block_out[size_t(w) * H + d];
    const size_t x_row = size_t(w) * C * H + d;
    const size_t i_row = size_t(w) * C;
    for (uint c = 0u; c < C; ++c) {
        const T delta = T(b_val * inject[i_row + c]);
        out[x_row + size_t(c) * H] = T(hyper[x_row + size_t(c) * H] + delta);
    }

// END _RESIDUAL_WRITE_SOURCE

// MARK: - _DOWN_REUSE_DENSE_SOURCE

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row_out = int(threadgroup_position_in_grid.x);
    if (row_out >= N_TOTAL) {
        return;
    }

    const int h = int(sg);
    const size_t w_row_base = size_t(row_out) * size_t(K) + size_t(h) * size_t(D);
    const size_t g_base = size_t(h) * size_t(D);

    float acc[ROWS];
    float ssq[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        acc[m] = 0.0f;
        ssq[m] = 0.0f;
    }

    // Prefetch first 8 weights + norm gammas before entering the RMSNorm/dot loop.
    uint4 w_cur = uint4(0u);
    uint4 g_cur = uint4(0u);
    if (lane * 8u < uint(D)) {
        w_cur = *reinterpret_cast<const device uint4*>(w1 + w_row_base + lane * 8u);
        g_cur = *reinterpret_cast<const device uint4*>(gamma + g_base + lane * 8u);
    }

    for (uint d = lane * 8u; d < uint(D); d += 256u) {
        const uint4 w_use = w_cur;
        const uint4 g_use = g_cur;
        const uint d_next = d + 256u;
        if (d_next < uint(D)) {
            w_cur = *reinterpret_cast<const device uint4*>(w1 + w_row_base + d_next);
            g_cur = *reinterpret_cast<const device uint4*>(gamma + g_base + d_next);
        }

        const float4 wg0 = float4(as_type<vec<T, 4>>(w_use.xy)) * float4(as_type<vec<T, 4>>(g_use.xy));
        const float4 wg1 = float4(as_type<vec<T, 4>>(w_use.zw)) * float4(as_type<vec<T, 4>>(g_use.zw));

        // Reuse the register-resident weights across ALL ROWS verify tokens.
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            const size_t x_off = size_t(m) * size_t(K) + size_t(h) * size_t(D) + size_t(d);
            const uint4 xu = *reinterpret_cast<const device uint4*>(x + x_off);
            vec<T, 4> v0 = as_type<vec<T, 4>>(xu.xy);
            vec<T, 4> v1 = as_type<vec<T, 4>>(xu.zw);
#if HC_WR
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + size_t(m) * size_t(D) + size_t(d));
            const vec<T, 4> b0 = as_type<vec<T, 4>>(bu.xy);
            const vec<T, 4> b1 = as_type<vec<T, 4>>(bu.zw);
            const T jt = inject_in[size_t(m) * size_t(HC) + size_t(h)];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const T p0 = b0[i] * jt;
                v0[i] = v0[i] + p0;
                const T p1 = b1[i] * jt;
                v1[i] = v1[i] + p1;
            }
#endif
            const float4 f0 = float4(v0);
            const float4 f1 = float4(v1);
            ssq[m] += dot(f0, f0) + dot(f1, f1);
            acc[m] += dot(wg0, f0) + dot(wg1, f1);
        }
    }

    threadgroup float tg_red[HC][ROWS];
    float inv_local[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const float ss = simd_sum(ssq[m]);
        const float inv = metal::precise::rsqrt(metal::precise::divide(ss, float(D)) + NORM_EPS);
        inv_local[m] = inv;
        const float sa = simd_sum(acc[m]);
        if (lane == 0u) {
            tg_red[h][m] = sa * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deferred device stores (all executed after input loads complete).
    if (lane == 0u && row_out == 0) {
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            inv_rms_out[size_t(m) * size_t(HC) + size_t(h)] = inv_local[m];
        }
    }
    if (sg == 0u && lane < uint(ROWS)) {
        const int m = int(lane);
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < HC; ++s) {
            tot += tg_red[s][m];
        }
        const float v = tot * INV_HC;
#if HC_HAS_INJECT
        if (row_out < LOWRANK) {
            small_out[size_t(m) * size_t(LOWRANK) + size_t(row_out)] = static_cast<T>(v / (1.0f + metal::exp(-v)));
        } else {
            inject_out[size_t(m) * size_t(HC) + size_t(row_out - LOWRANK)] = static_cast<T>(2.0f / (1.0f + metal::exp(-v)));
        }
#else
        small_out[size_t(m) * size_t(LOWRANK) + size_t(row_out)] = static_cast<T>(v / (1.0f + metal::exp(-v)));
#endif
    }
#if HC_WR
    for (int m_wr = row_out; m_wr < ROWS; m_wr += N_TOTAL) {
        const T jt = inject_in[size_t(m_wr) * size_t(HC) + size_t(h)];
        const size_t x_base = size_t(m_wr) * size_t(K) + size_t(h) * size_t(D);
        const size_t b_base = size_t(m_wr) * size_t(D);
        for (uint d = lane * 8u; d < uint(D); d += 256u) {
            const uint4 xu = *reinterpret_cast<const device uint4*>(x + x_base + d);
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + d);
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
            *reinterpret_cast<device uint4*>(written + x_base + d) = outu;
        }
    }
#endif

// END _DOWN_REUSE_DENSE_SOURCE

// MARK: - _DOWN_REUSE_Q8_SOURCE

    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const int row_out = int(threadgroup_position_in_grid.x);
    if (row_out >= N_TOTAL) {
        return;
    }

    constexpr int NG_STREAM = D / 64;
    const int h = int(sg);
    const uint q = lane & 3u;
    const int g_in_sg = int(lane >> 2);
    const int g_stream_base = h * NG_STREAM;
    const device uint32_t* wq_row = w1_q + size_t(row_out) * size_t(K / 4);

    float acc[ROWS];
    float ssq[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        acc[m] = 0.0f;
        ssq[m] = 0.0f;
    }

    // Prefetch quantized group weights + scale + bias before RMSNorm starts.
    uint4 wq_cur = uint4(0u);
    float ws_cur = 0.0f;
    float wb_cur = 0.0f;
    if (g_in_sg < NG_STREAM) {
        const int g0 = g_stream_base + g_in_sg;
        wq_cur = *reinterpret_cast<const device uint4*>(wq_row + size_t(g0) * 16u + size_t(q) * 4u);
        ws_cur = float(w1_s[size_t(row_out) * size_t(NG) + size_t(g0)]);
        wb_cur = float(w1_b[size_t(row_out) * size_t(NG) + size_t(g0)]);
    }

    for (int gs = g_in_sg; gs < NG_STREAM; gs += 8) {
        const uint4 wq = wq_cur;
        const float ws = ws_cur;
        const float wb = wb_cur;
        const int gs_next = gs + 8;
        if (gs_next < NG_STREAM) {
            const int g_next = g_stream_base + gs_next;
            wq_cur = *reinterpret_cast<const device uint4*>(wq_row + size_t(g_next) * 16u + size_t(q) * 4u);
            ws_cur = float(w1_s[size_t(row_out) * size_t(NG) + size_t(g_next)]);
            wb_cur = float(w1_b[size_t(row_out) * size_t(NG) + size_t(g_next)]);
        }

        const int d_off = gs * 64 + int(q) * 16;
        const int k_off = h * D + d_off;

        // Half 0 (elements 0..7): factorized affine when ROWS==1, hoisted w*gamma when ROWS>=2.
        {
            const uint4 gm0 = reinterpret_cast<const device uint4*>(gamma + k_off)[0];
            const float4 g0 = float4(as_type<vec<T, 4>>(gm0.xy));
            const float4 g1 = float4(as_type<vec<T, 4>>(gm0.zw));
            const float4 q0 = float4(as_type<uchar4>(wq.x));
            const float4 q1 = float4(as_type<uchar4>(wq.y));
            const float4 wa = fma(q0, ws, wb) * g0;
            const float4 wb_h = fma(q1, ws, wb) * g1;
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 xu = reinterpret_cast<const device uint4*>(x + size_t(m) * size_t(K) + size_t(k_off))[0];
                vec<T, 4> v0 = as_type<vec<T, 4>>(xu.xy);
                vec<T, 4> v1 = as_type<vec<T, 4>>(xu.zw);
#if HC_WR
                const uint4 bu = reinterpret_cast<const device uint4*>(block_out + size_t(m) * size_t(D) + size_t(d_off))[0];
                const vec<T, 4> b0 = as_type<vec<T, 4>>(bu.xy);
                const vec<T, 4> b1 = as_type<vec<T, 4>>(bu.zw);
                const T jt = inject_in[size_t(m) * size_t(HC) + size_t(h)];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const T p0 = b0[i] * jt;
                    v0[i] = v0[i] + p0;
                    const T p1 = b1[i] * jt;
                    v1[i] = v1[i] + p1;
                }
#endif
                const float4 f0 = float4(v0);
                const float4 f1 = float4(v1);
                ssq[m] += dot(f0, f0) + dot(f1, f1);
                if constexpr (ROWS == 1) {
                    const float4 gx0 = f0 * g0;
                    const float4 gx1 = f1 * g1;
                    const float sum_x = (gx0.x + gx0.y + gx0.z + gx0.w) + (gx1.x + gx1.y + gx1.z + gx1.w);
                    acc[m] += fma(ws, dot(gx0, q0) + dot(gx1, q1), wb * sum_x);
                } else {
                    acc[m] += dot(wa, f0) + dot(wb_h, f1);
                }
            }
        }

        // Half 1 (elements 8..15)
        {
            const uint4 gm1 = reinterpret_cast<const device uint4*>(gamma + k_off)[1];
            const float4 g2 = float4(as_type<vec<T, 4>>(gm1.xy));
            const float4 g3 = float4(as_type<vec<T, 4>>(gm1.zw));
            const float4 q2 = float4(as_type<uchar4>(wq.z));
            const float4 q3 = float4(as_type<uchar4>(wq.w));
            const float4 wa = fma(q2, ws, wb) * g2;
            const float4 wb_h = fma(q3, ws, wb) * g3;
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                const uint4 xu = reinterpret_cast<const device uint4*>(x + size_t(m) * size_t(K) + size_t(k_off))[1];
                vec<T, 4> v2 = as_type<vec<T, 4>>(xu.xy);
                vec<T, 4> v3 = as_type<vec<T, 4>>(xu.zw);
#if HC_WR
                const uint4 bu = reinterpret_cast<const device uint4*>(block_out + size_t(m) * size_t(D) + size_t(d_off))[1];
                const vec<T, 4> b2 = as_type<vec<T, 4>>(bu.xy);
                const vec<T, 4> b3 = as_type<vec<T, 4>>(bu.zw);
                const T jt = inject_in[size_t(m) * size_t(HC) + size_t(h)];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const T p2 = b2[i] * jt;
                    v2[i] = v2[i] + p2;
                    const T p3 = b3[i] * jt;
                    v3[i] = v3[i] + p3;
                }
#endif
                const float4 f2 = float4(v2);
                const float4 f3 = float4(v3);
                ssq[m] += dot(f2, f2) + dot(f3, f3);
                if constexpr (ROWS == 1) {
                    const float4 gx2 = f2 * g2;
                    const float4 gx3 = f3 * g3;
                    const float sum_x = (gx2.x + gx2.y + gx2.z + gx2.w) + (gx3.x + gx3.y + gx3.z + gx3.w);
                    acc[m] += fma(ws, dot(gx2, q2) + dot(gx3, q3), wb * sum_x);
                } else {
                    acc[m] += dot(wa, f2) + dot(wb_h, f3);
                }
            }
        }
    }

    threadgroup float tg_red[HC][ROWS];
    float inv_local[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const float ss = simd_sum(ssq[m]);
        const float inv = metal::precise::rsqrt(metal::precise::divide(ss, float(D)) + NORM_EPS);
        inv_local[m] = inv;
        const float sa = simd_sum(acc[m]);
        if (lane == 0u) {
            tg_red[h][m] = sa * inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deferred device stores (never stall preceding input reads).
    if (lane == 0u && row_out == 0) {
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            inv_rms_out[size_t(m) * size_t(HC) + size_t(h)] = inv_local[m];
        }
    }
    if (sg == 0u && lane < uint(ROWS)) {
        const int m = int(lane);
        float tot = 0.0f;
        #pragma unroll
        for (int s = 0; s < HC; ++s) {
            tot += tg_red[s][m];
        }
        const float v = tot * INV_HC;
#if HC_HAS_INJECT
        if (row_out < LOWRANK) {
            small_out[size_t(m) * size_t(LOWRANK) + size_t(row_out)] = static_cast<T>(v / (1.0f + metal::exp(-v)));
        } else {
            inject_out[size_t(m) * size_t(HC) + size_t(row_out - LOWRANK)] = static_cast<T>(2.0f / (1.0f + metal::exp(-v)));
        }
#else
        small_out[size_t(m) * size_t(LOWRANK) + size_t(row_out)] = static_cast<T>(v / (1.0f + metal::exp(-v)));
#endif
    }
#if HC_WR
    for (int m_wr = row_out; m_wr < ROWS; m_wr += N_TOTAL) {
        const T jt = inject_in[size_t(m_wr) * size_t(HC) + size_t(h)];
        const size_t x_base = size_t(m_wr) * size_t(K) + size_t(h) * size_t(D);
        const size_t b_base = size_t(m_wr) * size_t(D);
        for (uint d = lane * 8u; d < uint(D); d += 256u) {
            const uint4 xu = *reinterpret_cast<const device uint4*>(x + x_base + d);
            const uint4 bu = *reinterpret_cast<const device uint4*>(block_out + b_base + d);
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
            *reinterpret_cast<device uint4*>(written + x_base + d) = outu;
        }
    }
#endif

// END _DOWN_REUSE_Q8_SOURCE
