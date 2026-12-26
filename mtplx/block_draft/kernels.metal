// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of kernels.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _RING_GQA_SRC

    // Grid: (NUM_HEADS * 256, ROW_TILES, 1), TG: (256, 1, 1) = 8 simdgroups.
    // Intra-TG Split-K (8 SGs) + 2 query rows per TG sharing K/V loads.
    // Zero ring copies, zero mask buffers, single launch, hardware exp2.
    constexpr uint NSG = 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr uint V = (uint(HEAD_DIM) + 31u) / 32u;

    const uint head = threadgroup_position_in_grid.x;
    const uint tile = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (head >= uint(NUM_HEADS)) return;

    const uint q_row0 = tile * 2u;
    const uint q_row1 = q_row0 + 1u;
    if (q_row0 >= uint(BLOCK_SIZE)) return;
    const bool has_r1 = (q_row1 < uint(BLOCK_SIZE));

    const uint kv_head = head / uint(GQA_RATIO);
    const float scale_log2e = float(SCALE_LIT) * LOG2E;
    constexpr bool CONTIG_V = (uint(HEAD_DIM) % 32u) == 0u;

    float q0[V], q1[V];
    float acc0[V], acc1[V];
    const uint q0_base = (q_row0 * uint(NUM_HEADS) + head) * uint(HEAD_DIM);
    const uint q1_base = (q_row1 * uint(NUM_HEADS) + head) * uint(HEAD_DIM);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < V; ++i) {
        const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
        if (d < uint(HEAD_DIM)) {
            q0[i] = float(q[q0_base + d]) * scale_log2e;
            q1[i] = has_r1 ? (float(q[q1_base + d]) * scale_log2e) : 0.0f;
        } else {
            q0[i] = 0.0f;
            q1[i] = 0.0f;
        }
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    float m0 = -1e38f;
    float l0 = 0.0f;
    float m1 = -1e38f;
    float l1 = 0.0f;

    const int r_start = ring_start[0];
    const int r_end = ring_end[0];
    const int p = pos[0];
    int win_start0 = r_start;
    int win_start1 = r_start;
    if (WINDOW > 0) {
        const int w0 = (p + int(q_row0)) - int(WINDOW) + 1;
        if (w0 > win_start0) win_start0 = w0;
        const int w1 = (p + int(q_row1)) - int(WINDOW) + 1;
        if (w1 > win_start1) win_start1 = w1;
    }

    const uint ring_head_base = kv_head * uint(RING_CAP) * uint(HEAD_DIM);
    if (win_start0 < r_end) {
        const int n_ctx = r_end - win_start0;
        const int chunk = (n_ctx + int(NSG) - 1) / int(NSG);
        const int s_begin = int(sg) * chunk;
        const int s_end = min(n_ctx, s_begin + chunk);
        if (s_begin < s_end) {
            int k_pos = win_start0 + s_begin;
            int slot = k_pos % int(RING_CAP);
            if (slot < 0) slot += int(RING_CAP);
            for (int step = s_begin; step < s_end; ++step, ++k_pos) {
                const uint k_base = ring_head_base + uint(slot) * uint(HEAD_DIM);
                float dot0 = 0.0f;
                float dot1 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < V; ++i) {
                    const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                    if (d < uint(HEAD_DIM)) {
                        const float kv = float(ring_k[k_base + d]);
                        dot0 += q0[i] * kv;
                        if (has_r1) dot1 += q1[i] * kv;
                    }
                }
                const float sc0 = simd_sum(dot0);
                const float m0_new = (l0 == 0.0f) ? sc0 : max(m0, sc0);
                const float a0 = (l0 == 0.0f) ? 0.0f : metal::exp2(m0 - m0_new);
                const float b0 = metal::exp2(sc0 - m0_new);
                l0 = l0 * a0 + b0;
                m0 = m0_new;

                const bool r1_valid = has_r1 && (k_pos >= win_start1);
                float a1 = 1.0f;
                float b1 = 0.0f;
                if (r1_valid) {
                    const float sc1 = simd_sum(dot1);
                    const float m1_new = (l1 == 0.0f) ? sc1 : max(m1, sc1);
                    a1 = (l1 == 0.0f) ? 0.0f : metal::exp2(m1 - m1_new);
                    b1 = metal::exp2(sc1 - m1_new);
                    l1 = l1 * a1 + b1;
                    m1 = m1_new;
                }

                #pragma clang loop unroll(full)
                for (uint i = 0u; i < V; ++i) {
                    const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                    if (d < uint(HEAD_DIM)) {
                        const float vv = float(ring_v[k_base + d]);
                        acc0[i] = acc0[i] * a0 + b0 * vv;
                        if (r1_valid) {
                            acc1[i] = acc1[i] * a1 + b1 * vv;
                        }
                    }
                }
                ++slot;
                if (slot == int(RING_CAP)) slot = 0;
            }
        }
    }

    if (sg == 0u) {
        const uint b_limit0 = (CAUSAL != 0) ? (q_row0 + 1u) : uint(BLOCK_KV_ROWS);
        const uint b_limit1 = has_r1 ? ((CAUSAL != 0) ? (q_row1 + 1u) : uint(BLOCK_KV_ROWS)) : 0u;
        const uint b_max = max(b_limit0, b_limit1);
        for (uint b = 0u; b < b_max; ++b) {
            const uint b_base = (b * uint(NUM_KV_HEADS) + kv_head) * uint(HEAD_DIM);
            float dot0 = 0.0f;
            float dot1 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < V; ++i) {
                const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                if (d < uint(HEAD_DIM)) {
                    const float kv = float(block_k[b_base + d]);
                    dot0 += q0[i] * kv;
                    if (has_r1) dot1 += q1[i] * kv;
                }
            }
            const bool r0_v = (b < b_limit0);
            const bool r1_v = has_r1 && (b < b_limit1);
            float a0 = 1.0f, b0 = 0.0f;
            if (r0_v) {
                const float sc0 = simd_sum(dot0);
                const float m0_new = (l0 == 0.0f) ? sc0 : max(m0, sc0);
                a0 = (l0 == 0.0f) ? 0.0f : metal::exp2(m0 - m0_new);
                b0 = metal::exp2(sc0 - m0_new);
                l0 = l0 * a0 + b0;
                m0 = m0_new;
            }
            float a1 = 1.0f, b1 = 0.0f;
            if (r1_v) {
                const float sc1 = simd_sum(dot1);
                const float m1_new = (l1 == 0.0f) ? sc1 : max(m1, sc1);
                a1 = (l1 == 0.0f) ? 0.0f : metal::exp2(m1 - m1_new);
                b1 = metal::exp2(sc1 - m1_new);
                l1 = l1 * a1 + b1;
                m1 = m1_new;
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < V; ++i) {
                const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
                if (d < uint(HEAD_DIM)) {
                    const float vv = float(block_v[b_base + d]);
                    if (r0_v) acc0[i] = acc0[i] * a0 + b0 * vv;
                    if (r1_v) acc1[i] = acc1[i] * a1 + b1 * vv;
                }
            }
        }
    }

    threadgroup float tg_m[2][NSG];
    threadgroup float tg_l[2][NSG];
    threadgroup float tg_o[2][NSG][HEAD_DIM];
    if (lane == 0u) {
        tg_m[0][sg] = m0;
        tg_l[0][sg] = l0;
        tg_m[1][sg] = m1;
        tg_l[1][sg] = l1;
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < V; ++i) {
        const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
        if (d < uint(HEAD_DIM)) {
            tg_o[0][sg][d] = acc0[i];
            if (has_r1) tg_o[1][sg][d] = acc1[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u || (sg == 1u && has_r1)) {
        const uint ri = sg;
        const uint q_row = (ri == 0u) ? q_row0 : q_row1;
        float m_all = -1e38f;
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[ri][s] > 0.0f) {
                m_all = any_valid ? max(m_all, tg_m[ri][s]) : tg_m[ri][s];
                any_valid = true;
            }
        }
        float w_s[NSG];
        float l_all = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[ri][s] > 0.0f) {
                w_s[s] = metal::exp2(tg_m[ri][s] - m_all);
                l_all += tg_l[ri][s] * w_s[s];
            } else {
                w_s[s] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const uint o_base = (q_row * uint(NUM_HEADS) + head) * uint(HEAD_DIM);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < V; ++i) {
            const uint d = CONTIG_V ? (lane * V + i) : (lane + i * 32u);
            if (d < uint(HEAD_DIM)) {
                float sum_v = 0.0f;
                #pragma clang loop unroll(full)
                for (uint s = 0u; s < NSG; ++s) {
                    if (w_s[s] != 0.0f) {
                        sum_v += tg_o[ri][s][d] * w_s[s];
                    }
                }
                out[o_base + d] = T(sum_v * inv_l);
            }
        }
    }

// END _RING_GQA_SRC

// MARK: - _QKV_SPLIT_NORM_ROPE_SRC

    // Grid: ((NUM_HEADS + 2 * NUM_KV_HEADS) * 32, BLOCK_SIZE, 1), TG: (32, 1, 1).
    const uint h_idx = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint Q_DIM = uint(NUM_HEADS) * uint(HEAD_DIM);
    constexpr uint KV_DIM = uint(NUM_KV_HEADS) * uint(HEAD_DIM);
    constexpr uint TOTAL_DIM = Q_DIM + 2u * KV_DIM;
    constexpr uint HALF_D = uint(HEAD_DIM) / 2u;
    constexpr uint V = (uint(HEAD_DIM) + 31u) / 32u;

    if (row >= uint(BLOCK_SIZE)) return;

    if (h_idx >= uint(NUM_HEADS) + uint(NUM_KV_HEADS)) {
        const uint vh = h_idx - uint(NUM_HEADS) - uint(NUM_KV_HEADS);
        if (vh >= uint(NUM_KV_HEADS)) return;
        const uint in_base = row * TOTAL_DIM + Q_DIM + KV_DIM + vh * uint(HEAD_DIM);
        const uint out_base = (row * uint(NUM_KV_HEADS) + vh) * uint(HEAD_DIM);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < V; ++i) {
            const uint d = lane + i * 32u;
            if (d < uint(HEAD_DIM)) {
                v_out[out_base + d] = qkv[in_base + d];
            }
        }
        return;
    }

    const bool is_q = (h_idx < uint(NUM_HEADS));
    const uint local_h = is_q ? h_idx : (h_idx - uint(NUM_HEADS));
    const uint in_base = row * TOTAL_DIM + (is_q ? 0u : Q_DIM) + local_h * uint(HEAD_DIM);

    constexpr uint VP = (HALF_D + 31u) / 32u;
    float x0[VP];
    float x1[VP];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float a = float(qkv[in_base + p_idx]);
            const float b = float(qkv[in_base + p_idx + HALF_D]);
            x0[i] = a;
            x1[i] = b;
            ss += a * a + b * b;
        } else {
            x0[i] = 0.0f;
            x1[i] = 0.0f;
        }
    }
    const float inv_rms = metal::rsqrt(simd_sum(ss) / float(HEAD_DIM) + float(RMS_EPS_LIT));
    const float position = float(pos[0] + int(row));
    const float neg_log_base = -2.0f * metal::log(float(ROPE_BASE_LIT)) / float(HEAD_DIM);

    const uint out_base = is_q
        ? ((row * uint(NUM_HEADS) + local_h) * uint(HEAD_DIM))
        : ((row * uint(NUM_KV_HEADS) + local_h) * uint(HEAD_DIM));

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float w0 = is_q ? float(q_norm_w[p_idx]) : float(k_norm_w[p_idx]);
            const float w1 = is_q ? float(q_norm_w[p_idx + HALF_D]) : float(k_norm_w[p_idx + HALF_D]);
            const float n0 = float(T(x0[i] * inv_rms * w0));
            const float n1 = float(T(x1[i] * inv_rms * w1));
            T r0;
            T r1;
            if (USE_ROPE != 0) {
                const float theta = position * metal::exp(float(p_idx) * neg_log_base);
                float c_val;
                const float s_val = metal::sincos(theta, c_val);
                r0 = T(n0 * c_val - n1 * s_val);
                r1 = T(n1 * c_val + n0 * s_val);
            } else {
                r0 = T(n0);
                r1 = T(n1);
            }
            if (is_q) {
                q_out[out_base + p_idx] = r0;
                q_out[out_base + p_idx + HALF_D] = r1;
            } else {
                k_out[out_base + p_idx] = r0;
                k_out[out_base + p_idx + HALF_D] = r1;
            }
        }
    }

// END _QKV_SPLIT_NORM_ROPE_SRC

// MARK: - _GATED_CONV_BODY

    // Grid: (WIDTH, ROWS, 1)
    const uint w = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (w >= uint(WIDTH) || r >= uint(ROWS)) return;

    constexpr uint GROUPS = uint(WIDTH) / uint(GROUP);
    const uint g = w / uint(GROUP);
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint o = 0u; o < uint(KERNEL); ++o) {
        if (r >= o) {
            const float b_val = float(base[(uint(SIDE) * uint(KERNEL) + o) * uint(WIDTH) + w]);
            const float d_val = float(
                kernels[((r * 2u + uint(SIDE)) * uint(KERNEL) + o) * GROUPS + g]
            );
            const float xv = float(x[(r - o) * uint(WIDTH) + w]);
            acc += (b_val + d_val) * xv;
        }
    }

// END _GATED_CONV_BODY

// MARK: - _KV_SPLIT_NORM_ROPE_SRC

    // Grid: ((2 * NUM_KV_HEADS) * 32, ROWS, 1), TG: (32, 1, 1).
    // Splits fused [K | V] into ring-ordered [1, NUM_KV_HEADS, ROWS, HEAD_DIM]
    // with per-head RMSNorm + NeoX RoPE on K in one single Metal launch.
    const uint h_idx = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    constexpr uint KV_DIM = uint(NUM_KV_HEADS) * uint(HEAD_DIM);
    constexpr uint TOTAL_DIM = 2u * KV_DIM;
    constexpr uint HALF_D = uint(HEAD_DIM) / 2u;
    constexpr uint V = (uint(HEAD_DIM) + 31u) / 32u;

    if (row >= uint(ROWS)) return;

    if (h_idx >= uint(NUM_KV_HEADS)) {
        const uint vh = h_idx - uint(NUM_KV_HEADS);
        if (vh >= uint(NUM_KV_HEADS)) return;
        const uint in_base = row * TOTAL_DIM + KV_DIM + vh * uint(HEAD_DIM);
        const uint out_base = (vh * uint(ROWS) + row) * uint(HEAD_DIM);
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < V; ++i) {
            const uint d = lane + i * 32u;
            if (d < uint(HEAD_DIM)) {
                v_out[out_base + d] = kv[in_base + d];
            }
        }
        return;
    }

    const uint kh = h_idx;
    const uint in_base = row * TOTAL_DIM + kh * uint(HEAD_DIM);
    constexpr uint VP = (HALF_D + 31u) / 32u;
    float x0[VP];
    float x1[VP];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float a = float(kv[in_base + p_idx]);
            const float b = float(kv[in_base + p_idx + HALF_D]);
            x0[i] = a;
            x1[i] = b;
            ss += a * a + b * b;
        } else {
            x0[i] = 0.0f;
            x1[i] = 0.0f;
        }
    }
    const float inv_rms = metal::rsqrt(simd_sum(ss) / float(HEAD_DIM) + float(RMS_EPS_LIT));
    const float position = float(pos[0] + int(row));
    const float neg_log_base = -2.0f * metal::log(float(ROPE_BASE_LIT)) / float(HEAD_DIM);
    const uint out_base = (kh * uint(ROWS) + row) * uint(HEAD_DIM);

    #pragma clang loop unroll(full)
    for (uint i = 0u; i < VP; ++i) {
        const uint p_idx = lane + i * 32u;
        if (p_idx < HALF_D) {
            const float n0 = float(T(x0[i] * inv_rms * float(k_norm_w[p_idx])));
            const float n1 = float(T(x1[i] * inv_rms * float(k_norm_w[p_idx + HALF_D])));
            if (USE_ROPE != 0) {
                const float theta = position * metal::exp(float(p_idx) * neg_log_base);
                float c_val;
                const float s_val = metal::sincos(theta, c_val);
                k_out[out_base + p_idx] = T(n0 * c_val - n1 * s_val);
                k_out[out_base + p_idx + HALF_D] = T(n1 * c_val + n0 * s_val);
            } else {
                k_out[out_base + p_idx] = T(n0);
                k_out[out_base + p_idx + HALF_D] = T(n1);
            }
        }
    }

// END _KV_SPLIT_NORM_ROPE_SRC

// MARK: - _GREEDY_CHAIN_WALK_SRC

    // Grid: (32, 1, 1), TG: (32, 1, 1) -> single simdgroup walks the D-step
    // greedy transition chain in registers with exact first-index argmax tie-breaking.
    const uint lane = thread_index_in_simdgroup;
    if (lane == 0u) {
        block_ids[0] = anchor_id[0];
    }
    int sender = 0;
    for (int r = 0; r < DRAFTS; ++r) {
        const int row_base = (r * WIDTH + sender) * WIDTH;
        float bv = -INFINITY;
        int bi = WIDTH;
        for (int w = int(lane); w < WIDTH; w += 32) {
            const float v = table[row_base + w];
            if (v > bv || (v == bv && w < bi)) {
                bv = v;
                bi = w;
            }
        }
        #pragma clang loop unroll(full)
        for (ushort off = 16u; off >= 1u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const int oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (bi >= WIDTH) bi = 0;
        if (lane == 0u) {
            block_ids[r + 1] = candidate_ids[r * WIDTH + bi];
        }
        sender = bi;
    }

// END _GREEDY_CHAIN_WALK_SRC

// MARK: - _SAMPLED_CHAIN_WALK_SRC

    // Single-simdgroup sampled chain walk over [DRAFTS, WIDTH, WIDTH] float32 logits.
    // Matches Python draft_chain (temperature softmax, optional top-p nucleus,
    // exact CDF draw from uniforms[r]), returning block_ids [1, DRAFTS+1] and
    // q_probs [DRAFTS, WIDTH] so target verify runs in the exact same single CB,
    // and sure [DRAFTS, 2] for the host that says how many words are checked.
    const uint lane = thread_index_in_simdgroup;
    threadgroup float s_p[64];
    threadgroup int s_ord[64];

    if (lane == 0u) {
        block_ids[0] = anchor_id[0];
    }
    const float inv_temp = sampler_params[0];
    const bool do_nucleus = (sampler_params[2] > 0.5f) && (sampler_params[1] > 0.0f) && (sampler_params[1] < 1.0f);
    const float top_p = do_nucleus ? sampler_params[1] : INFINITY;
    const float min_p = sampler_params[3];
    const float top_k = sampler_params[4] > 0.0f ? sampler_params[4] : INFINITY;

    int sender = 0;
    for (int r = 0; r < DRAFTS; ++r) {
        const int eff_sender = (INDEPENDENT != 0) ? 0 : sender;
        const int row_base = (r * WIDTH + eff_sender) * WIDTH;

        float l0 = -1e38f;
        float l1 = -1e38f;
        const int w0 = int(lane);
        const int w1 = int(lane) + 32;
        if (w0 < WIDTH) {
            const float raw = table[row_base + w0];
            if (metal::isfinite(raw)) l0 = raw;
        }
        if (w1 < WIDTH) {
            const float raw = table[row_base + w1];
            if (metal::isfinite(raw)) l1 = raw;
        }
        float max_l = simd_max(metal::max(l0, l1));

        float e0 = (w0 < WIDTH && l0 > -1e37f) ? metal::exp((l0 - max_l) * inv_temp) : 0.0f;
        float e1 = (w1 < WIDTH && l1 > -1e37f) ? metal::exp((l1 - max_l) * inv_temp) : 0.0f;
        if (!metal::isfinite(e0)) e0 = 0.0f;
        if (!metal::isfinite(e1)) e1 = 0.0f;
        const float sum_e = simd_sum(e0 + e1);
        const bool bad_sum = (!(sum_e > 0.0f) || !metal::isfinite(sum_e));
        const float inv_sum = bad_sum ? (1.0f / float(WIDTH)) : (1.0f / sum_e);

        if (w0 < WIDTH) s_p[w0] = bad_sum ? inv_sum : (e0 * inv_sum);
        if (w1 < WIDTH) s_p[w1] = bad_sum ? inv_sum : (e1 * inv_sum);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        int pick = 0;
        if (lane == 0u) {
            if (do_nucleus || top_k < float(WIDTH)) {
                for (int i = 0; i < WIDTH; ++i) {
                    s_ord[i] = i;
                }
                for (int i = 1; i < WIDTH; ++i) {
                    const int key_idx = s_ord[i];
                    const float key_p = s_p[key_idx];
                    int j = i - 1;
                    while (j >= 0 && (s_p[s_ord[j]] < key_p || (s_p[s_ord[j]] == key_p && s_ord[j] > key_idx))) {
                        s_ord[j + 1] = s_ord[j];
                        --j;
                    }
                    s_ord[j + 1] = key_idx;
                }
                float cum_before = 0.0f;
                float kept_sum = 0.0f;
                for (int i = 0; i < WIDTH; ++i) {
                    const int idx = s_ord[i];
                    const float pw = s_p[idx];
                    if (i == 0 || (cum_before < top_p && float(i) < top_k)) {
                        kept_sum += pw;
                    } else {
                        s_p[idx] = 0.0f;
                    }
                    cum_before += pw;
                }
                if (kept_sum > 0.0f && metal::isfinite(kept_sum)) {
                    const float inv_k = 1.0f / kept_sum;
                    for (int i = 0; i < WIDTH; ++i) {
                        s_p[i] *= inv_k;
                    }
                }
            }
            if (min_p > 0.0f) {
                float max_p = 0.0f;
                for (int i = 0; i < WIDTH; ++i) {
                    if (s_p[i] > max_p) {
                        max_p = s_p[i];
                    }
                }
                const float thresh = min_p * max_p;
                float kept_sum = 0.0f;
                for (int i = 0; i < WIDTH; ++i) {
                    if (s_p[i] >= thresh) {
                        kept_sum += s_p[i];
                    } else {
                        s_p[i] = 0.0f;
                    }
                }
                if (kept_sum > 0.0f && metal::isfinite(kept_sum)) {
                    const float inv_k = 1.0f / kept_sum;
                    for (int i = 0; i < WIDTH; ++i) {
                        s_p[i] *= inv_k;
                    }
                }
            }
            const float u = uniforms[r];
            float cdf = 0.0f;
            int chosen = -1;
            int last_nz = 0;
            for (int w = 0; w < WIDTH; ++w) {
                const float pw = s_p[w];
                if (pw > 0.0f) {
                    last_nz = w;
                    cdf += pw;
                    if (chosen < 0 && cdf > u) {
                        chosen = w;
                    }
                }
            }
            pick = (chosen >= 0) ? chosen : last_nz;
            block_ids[r + 1] = candidate_ids[r * WIDTH + pick];
            // The chances before the request's cuts: of the row's best word, and of the one that was drawn.
            const float drawn = table[row_base + pick];
            sure[2 * r] = inv_sum;
            sure[2 * r + 1] = bad_sum ? inv_sum
                : (metal::isfinite(drawn) ? metal::exp((drawn - max_l) * inv_temp) * inv_sum : 0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (w0 < WIDTH) q_probs[r * WIDTH + w0] = s_p[w0];
        if (w1 < WIDTH) q_probs[r * WIDTH + w1] = s_p[w1];
        sender = simd_broadcast_first(pick);
    }

// END _SAMPLED_CHAIN_WALK_SRC

// MARK: - _RING_GQA_SHARED4_SRC

    // Grid: ((NUM_HEADS / 4) * 256, BLOCK_SIZE, 1), TG: (256, 1, 1) = 8 SGs.
    // 4 Q heads sharing 1 KV head x 1 Q row per TG -> 4x less KV DRAM traffic,
    // vectorized uint2 (4 bf16/fp16 per lane via vec<T, 4>) loads, 1-barrier
    // parallel 4-SG reduction.
    constexpr uint NSG = 8u;
    constexpr uint HPT = 4u;
    constexpr uint HEAD_DIM = 128u;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2e = float(SCALE_LIT) * LOG2E;

    const uint head_group = threadgroup_position_in_grid.x;
    const uint q_row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint head0 = head_group * HPT;
    if (head0 >= uint(NUM_HEADS) || q_row >= uint(BLOCK_SIZE)) return;

    const uint kv_head = head0 / uint(GQA_RATIO);
    const uint d0 = lane * 4u;

    float4 qv[HPT];
    float4 acc[HPT];
    float mv[HPT];
    float lv[HPT];
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < HPT; ++g) {
        const uint qb = (q_row * uint(NUM_HEADS) + (head0 + g)) * HEAD_DIM + d0;
        qv[g] = float4(as_type<vec<T, 4>>(*(const device uint2*)(q + qb))) * scale_log2e;
        acc[g] = float4(0.0f);
        mv[g] = -1e38f;
        lv[g] = 0.0f;
    }

    const int r_start = ring_start[0];
    const int r_end = ring_end[0];
    const int p = pos[0];
    int win_start = r_start;
    if (WINDOW > 0) {
        const int w0 = (p + int(q_row)) - int(WINDOW) + 1;
        if (w0 > win_start) win_start = w0;
    }

    const uint ring_head_base = kv_head * uint(RING_CAP) * HEAD_DIM;
    if (win_start < r_end) {
        const int n_ctx = r_end - win_start;
        const int chunk = (n_ctx + int(NSG) - 1) / int(NSG);
        const int s_begin = int(sg) * chunk;
        const int s_end = min(n_ctx, s_begin + chunk);
        if (s_begin < s_end) {
            int k_pos = win_start + s_begin;
            int slot = k_pos % int(RING_CAP);
            if (slot < 0) slot += int(RING_CAP);
            for (int step = s_begin; step < s_end; ++step) {
                const uint kb = ring_head_base + uint(slot) * HEAD_DIM + d0;
                const float4 kf = float4(as_type<vec<T, 4>>(*(const device uint2*)(ring_k + kb)));
                const float4 vf = float4(as_type<vec<T, 4>>(*(const device uint2*)(ring_v + kb)));
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < HPT; ++g) {
                    const float4 prod = qv[g] * kf;
                    const float sc = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
                    const float mn = (lv[g] == 0.0f) ? sc : max(mv[g], sc);
                    const float a = (lv[g] == 0.0f) ? 0.0f : metal::exp2(mv[g] - mn);
                    const float b = metal::exp2(sc - mn);
                    lv[g] = lv[g] * a + b;
                    mv[g] = mn;
                    acc[g] = acc[g] * a + b * vf;
                }
                ++slot;
                if (slot == int(RING_CAP)) slot = 0;
            }
        }
    }

    if (sg == 0u) {
        const uint b_limit = (CAUSAL != 0) ? (q_row + 1u) : uint(BLOCK_KV_ROWS);
        for (uint b = 0u; b < b_limit; ++b) {
            const uint bb = (b * uint(NUM_KV_HEADS) + kv_head) * HEAD_DIM + d0;
            const float4 kf = float4(as_type<vec<T, 4>>(*(const device uint2*)(block_k + bb)));
            const float4 vf = float4(as_type<vec<T, 4>>(*(const device uint2*)(block_v + bb)));
            #pragma clang loop unroll(full)
            for (uint g = 0u; g < HPT; ++g) {
                const float4 prod = qv[g] * kf;
                const float sc = simd_sum((prod.x + prod.y) + (prod.z + prod.w));
                const float mn = (lv[g] == 0.0f) ? sc : max(mv[g], sc);
                const float a = (lv[g] == 0.0f) ? 0.0f : metal::exp2(mv[g] - mn);
                const float b_w = metal::exp2(sc - mn);
                lv[g] = lv[g] * a + b_w;
                mv[g] = mn;
                acc[g] = acc[g] * a + b_w * vf;
            }
        }
    }

    threadgroup float tg_m[HPT][NSG];
    threadgroup float tg_l[HPT][NSG];
    threadgroup float tg_o[HPT][NSG][HEAD_DIM];
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < HPT; ++g) {
            tg_m[g][sg] = mv[g];
            tg_l[g][sg] = lv[g];
        }
    }
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < HPT; ++g) {
        tg_o[g][sg][d0 + 0u] = acc[g].x;
        tg_o[g][sg][d0 + 1u] = acc[g].y;
        tg_o[g][sg][d0 + 2u] = acc[g].z;
        tg_o[g][sg][d0 + 3u] = acc[g].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < HPT) {
        const uint g = sg;
        float m_all = -1e38f;
        bool any_valid = false;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[g][s] > 0.0f) {
                m_all = any_valid ? max(m_all, tg_m[g][s]) : tg_m[g][s];
                any_valid = true;
            }
        }
        float w_s[NSG];
        float l_all = 0.0f;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (tg_l[g][s] > 0.0f) {
                w_s[s] = metal::exp2(tg_m[g][s] - m_all);
                l_all += tg_l[g][s] * w_s[s];
            } else {
                w_s[s] = 0.0f;
            }
        }
        const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float4 sum_v = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < NSG; ++s) {
            if (w_s[s] != 0.0f) {
                sum_v.x += tg_o[g][s][d0 + 0u] * w_s[s];
                sum_v.y += tg_o[g][s][d0 + 1u] * w_s[s];
                sum_v.z += tg_o[g][s][d0 + 2u] * w_s[s];
                sum_v.w += tg_o[g][s][d0 + 3u] * w_s[s];
            }
        }
        const uint ob = (q_row * uint(NUM_HEADS) + (head0 + g)) * HEAD_DIM + d0;
        const vec<T, 4> res = vec<T, 4>(sum_v * inv_l);
        *(device uint2*)(out + ob) = as_type<uint2>(res);
    }

// END _RING_GQA_SHARED4_SRC

// MARK: - _build_ring_gqa_split_source.mpp_epilogue

        #pragma clang loop unroll(full)
        for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
            if (ct_o0.is_valid_element(i)) {
                const auto coord = ct_o0.get_multidimensional_index(i);
                const uint32_t r = sg_m_base + uint32_t(coord[1]);
                if (r < m_valid) {
                    const uint32_t col = uint32_t(coord[0]);
                    const uint32_t gr = m_tile + r;
                    const uint32_t qr = gr / uint32_t(GQA_RATIO);
                    const uint32_t gh = gr - qr * uint32_t(GQA_RATIO);
                    const uint32_t qh = kv_head * uint32_t(GQA_RATIO) + gh;
                    const size_t ob = (size_t(qr) * size_t(NUM_HEADS) + size_t(qh)) * 128u;
                    const bool r_nan = (tg.row_nan[r] != 0u);
                    const float r_l = tg.row_l[r];
                    const float inv_l = (r_l > 0.0f) ? (1.0f / r_l) : 0.0f;
                    const float nan_v = mtplx_rgqa_quiet_nan_f32();
                    out[ob + col] = T(r_nan ? nan_v : ((r_l > 0.0f) ? (ct_o0[i] * inv_l) : 0.0f));
                    out[ob + 32u + col] = T(r_nan ? nan_v : ((r_l > 0.0f) ? (ct_o1[i] * inv_l) : 0.0f));
                    out[ob + 64u + col] = T(r_nan ? nan_v : ((r_l > 0.0f) ? (ct_o2[i] * inv_l) : 0.0f));
                    out[ob + 96u + col] = T(r_nan ? nan_v : ((r_l > 0.0f) ? (ct_o3[i] * inv_l) : 0.0f));
                }
            }
        }
// END _build_ring_gqa_split_source.mpp_epilogue
