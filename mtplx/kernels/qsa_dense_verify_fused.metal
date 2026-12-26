// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_dense_verify_fused.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _dense_sdpa_splitk_p1_kernel.source

        const uint tg_x = threadgroup_position_in_grid.x;
        const uint by = threadgroup_position_in_grid.y;
        const uint b = by / M_GROUPS;
        const uint m_grp = by - b * M_GROUPS;
        const uint split_idx = threadgroup_position_in_grid.z;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint kv_head = tg_x / GQA_GROUPS;
        const uint gqa_grp = tg_x - kv_head * GQA_GROUPS;
        const uint gqa_h = gqa_grp * SG_PER_TG + sg;
        const bool valid_head = (gqa_h < GQA);
        const uint q_head = kv_head * GQA + gqa_h;
        const uint m0 = m_grp * M_TILE;
        const uint d0 = lane * ELEMS;

        const int N = kv_len[PER_BATCH_KV ? b : 0u];
        const int q_max_lo = N - int(ROWS) + int(m0);
        const int q_max_hi = N - int(ROWS) + int(m0 + M_TILE - 1u);
        const int valid_end_lo = (q_max_lo < 0) ? 0 : ((q_max_lo + 1 < N) ? (q_max_lo + 1) : N);
        const int valid_end_hi = (q_max_hi < 0) ? 0 : ((q_max_hi + 1 < N) ? (q_max_hi + 1) : N);

        const int64_t blocks_total = ((int64_t)valid_end_hi + (int64_t)BK - 1) / (int64_t)BK;
        const int64_t blocks_per_split = (blocks_total + (int64_t)N_SPLITS - 1) / (int64_t)N_SPLITS;
        const int64_t t_start_64 = (int64_t)split_idx * blocks_per_split * (int64_t)BK;
        const int64_t t_end_64 = metal::min((int64_t)valid_end_hi, t_start_64 + blocks_per_split * (int64_t)BK);
        const int t_start = (t_start_64 >= (int64_t)valid_end_hi) ? valid_end_hi : int(t_start_64);
        const int t_end = int(t_end_64);

        if (t_start >= t_end) {
            if (valid_head) {
                #pragma unroll
                for (uint r = 0u; r < M_TILE; ++r) {
                    const size_t stat_off = ((((size_t)b * HQ + q_head) * ROWS + (m0 + r)) * N_SPLITS + split_idx);
                    const size_t part_base = stat_off * HEAD_DIM + d0;
                    if (lane == 0u) {
                        sums[stat_off] = 0.0f;
                        maxs[stat_off] = -INFINITY;
                    }
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        partials[part_base + i] = static_cast<PartT>(0.0f);
                    }
                }
            }
            return;
        }

        const float scale_log2 = scale_arr[0] * MTPLX_LOG2E;
        float q_reg[M_TILE][ELEMS];
        if (valid_head) {
            #pragma unroll
            for (uint r = 0u; r < M_TILE; ++r) {
                const size_t q_base = (size_t)b * (size_t)q_strides[0]
                                    + (size_t)q_head * (size_t)q_strides[1]
                                    + (size_t)(m0 + r) * (size_t)q_strides[2];
                if (q_strides[3] == 1) {
                    device const T* qp = q + q_base + d0;
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        q_reg[r][i] = float(qp[i]) * scale_log2;
                    }
                } else {
                    const size_t qs = (size_t)q_strides[3];
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        q_reg[r][i] = float(q[q_base + (size_t)(d0 + i) * qs]) * scale_log2;
                    }
                }
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < M_TILE; ++r) {
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) q_reg[r][i] = 0.0f;
            }
        }

        float o_reg[M_TILE][ELEMS];
        float m_run[M_TILE];
        float l_run[M_TILE];
        #pragma unroll
        for (uint r = 0u; r < M_TILE; ++r) {
            m_run[r] = -INFINITY;
            l_run[r] = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < ELEMS; ++i) {
                o_reg[r][i] = 0.0f;
            }
        }

        // Cooperative shared KV tile across all GQA heads AND M_TILE rows (4 KiB total).
        threadgroup T tg_k[BK * HEAD_DIM];
        threadgroup T tg_v[BK * HEAD_DIM];

        const size_t k_head_off = (size_t)b * (size_t)k_strides[0]
                                + (size_t)kv_head * (size_t)k_strides[1];
        const size_t k_seq_st = (size_t)k_strides[2];
        const size_t k_d_st = (size_t)k_strides[3];
        const size_t v_head_off = (size_t)b * (size_t)v_strides[0]
                                + (size_t)kv_head * (size_t)v_strides[1];
        const size_t v_seq_st = (size_t)v_strides[2];
        const size_t v_d_st = (size_t)v_strides[3];
        const bool kv_unit = (k_d_st == 1u && v_d_st == 1u);

        for (int t = t_start; t < t_end; t += int(BK)) {
            const int tile_n = metal::min(int(BK), t_end - t);
            const uint tile_elems = uint(tile_n) * HEAD_DIM;

            if (kv_unit) {
                for (uint idx = tid; idx < tile_elems; idx += TG_THREADS) {
                    const uint tk = idx / HEAD_DIM;
                    const uint d = idx - tk * HEAD_DIM;
                    tg_k[idx] = k[k_head_off + (size_t)(t + int(tk)) * k_seq_st + d];
                    tg_v[idx] = v[v_head_off + (size_t)(t + int(tk)) * v_seq_st + d];
                }
            } else {
                for (uint idx = tid; idx < tile_elems; idx += TG_THREADS) {
                    const uint tk = idx / HEAD_DIM;
                    const uint d = idx - tk * HEAD_DIM;
                    tg_k[idx] = k[k_head_off + (size_t)(t + int(tk)) * k_seq_st + (size_t)d * k_d_st];
                    tg_v[idx] = v[v_head_off + (size_t)(t + int(tk)) * v_seq_st + (size_t)d * v_d_st];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid_head) {
                if (tile_n == 4 && (t + 4 <= valid_end_lo)) {
                    // Mask-free interior tile shared across all M_TILE rows!
                    threadgroup const T* k0 = tg_k + d0;
                    threadgroup const T* k1 = k0 + HEAD_DIM;
                    threadgroup const T* k2 = k1 + HEAD_DIM;
                    threadgroup const T* k3 = k2 + HEAD_DIM;
                    threadgroup const T* v0 = tg_v + d0;
                    threadgroup const T* v1 = v0 + HEAD_DIM;
                    threadgroup const T* v2 = v1 + HEAD_DIM;
                    threadgroup const T* v3 = v2 + HEAD_DIM;

                    float kv0[ELEMS], kv1[ELEMS], kv2[ELEMS], kv3[ELEMS];
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        kv0[i] = float(k0[i]);
                        kv1[i] = float(k1[i]);
                        kv2[i] = float(k2[i]);
                        kv3[i] = float(k3[i]);
                    }

                    float s0_arr[M_TILE], s1_arr[M_TILE], s2_arr[M_TILE], s3_arr[M_TILE];
                    #pragma unroll
                    for (uint r = 0u; r < M_TILE; ++r) {
                        float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
                        #pragma unroll
                        for (uint i = 0u; i < ELEMS; ++i) {
                            const float qv = q_reg[r][i];
                            dot0 = metal::fma(qv, kv0[i], dot0);
                            dot1 = metal::fma(qv, kv1[i], dot1);
                            dot2 = metal::fma(qv, kv2[i], dot2);
                            dot3 = metal::fma(qv, kv3[i], dot3);
                        }
                        s0_arr[r] = simd_sum(dot0);
                        s1_arr[r] = simd_sum(dot1);
                        s2_arr[r] = simd_sum(dot2);
                        s3_arr[r] = simd_sum(dot3);
                    }

                    float vv0[ELEMS], vv1[ELEMS], vv2[ELEMS], vv3[ELEMS];
                    #pragma unroll
                    for (uint i = 0u; i < ELEMS; ++i) {
                        vv0[i] = float(v0[i]);
                        vv1[i] = float(v1[i]);
                        vv2[i] = float(v2[i]);
                        vv3[i] = float(v3[i]);
                    }

                    #pragma unroll
                    for (uint r = 0u; r < M_TILE; ++r) {
                        const float s0 = s0_arr[r];
                        const float s1 = s1_arr[r];
                        const float s2 = s2_arr[r];
                        const float s3 = s3_arr[r];
                        const float tile_max = metal::max(metal::max(s0, s1), metal::max(s2, s3));
                        const float new_max = (l_run[r] > 0.0f) ? metal::max(m_run[r], tile_max) : tile_max;
                        const float rescale = (l_run[r] > 0.0f) ? fast::exp2(m_run[r] - new_max) : 0.0f;
                        const float w0 = fast::exp2(s0 - new_max);
                        const float w1 = fast::exp2(s1 - new_max);
                        const float w2 = fast::exp2(s2 - new_max);
                        const float w3 = fast::exp2(s3 - new_max);
                        l_run[r] = l_run[r] * rescale + ((w0 + w1) + (w2 + w3));
                        m_run[r] = new_max;
                        #pragma unroll
                        for (uint i = 0u; i < ELEMS; ++i) {
                            float acc = o_reg[r][i] * rescale;
                            acc = metal::fma(w0, vv0[i], acc);
                            acc = metal::fma(w1, vv1[i], acc);
                            acc = metal::fma(w2, vv2[i], acc);
                            acc = metal::fma(w3, vv3[i], acc);
                            o_reg[r][i] = acc;
                        }
                    }
                } else {
                    for (int tk = 0; tk < tile_n; ++tk) {
                        const int abs_t = t + tk;
                        threadgroup const T* kt = tg_k + (uint)tk * HEAD_DIM + d0;
                        threadgroup const T* vt = tg_v + (uint)tk * HEAD_DIM + d0;
                        #pragma unroll
                        for (uint r = 0u; r < M_TILE; ++r) {
                            if (abs_t <= (q_max_lo + int(r))) {
                                float dot = 0.0f;
                                #pragma unroll
                                for (uint i = 0u; i < ELEMS; ++i) {
                                    dot = metal::fma(q_reg[r][i], float(kt[i]), dot);
                                }
                                const float sc = simd_sum(dot);
                                const float new_max = (l_run[r] > 0.0f) ? metal::max(m_run[r], sc) : sc;
                                const float rescale = (l_run[r] > 0.0f) ? fast::exp2(m_run[r] - new_max) : 0.0f;
                                const float w = fast::exp2(sc - new_max);
                                l_run[r] = l_run[r] * rescale + w;
                                m_run[r] = new_max;
                                #pragma unroll
                                for (uint i = 0u; i < ELEMS; ++i) {
                                    o_reg[r][i] = metal::fma(w, float(vt[i]), o_reg[r][i] * rescale);
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (valid_head) {
            #pragma unroll
            for (uint r = 0u; r < M_TILE; ++r) {
                const size_t stat_off = ((((size_t)b * HQ + q_head) * ROWS + (m0 + r)) * N_SPLITS + split_idx);
                const size_t part_base = stat_off * HEAD_DIM + d0;
                if (lane == 0u) {
                    sums[stat_off] = l_run[r];
                    maxs[stat_off] = m_run[r];
                }
                #pragma unroll
                for (uint i = 0u; i < ELEMS; ++i) {
                    partials[part_base + i] = static_cast<PartT>(o_reg[r][i]);
                }
            }
        }
    
// END _dense_sdpa_splitk_p1_kernel.source
