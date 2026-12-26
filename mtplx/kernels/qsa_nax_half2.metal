// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_nax_half2.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _NAX_HALF2_SOURCE

    constexpr int HEAD_DIM = QSA_H2_HEAD_DIM;
    constexpr int NUM_SGS = QSA_H2_NUM_SGS;
    constexpr int HALF_DIM = QSA_H2_HALF_DIM;
    constexpr int QK_STEPS = HALF_DIM / 32;
    constexpr int TILE_BLOCKS = 32 / BLOCK_TOKENS;
    constexpr int EXCHANGE = 32 * 16;

    const uint thread_at = thread_position_in_threadgroup.x;
    const int dim_half_owned = (NUM_SGS == 2) ? int(thread_at >> 5) : 0;
    const ushort lane = ushort(thread_at & 31u);
    const int half_base = dim_half_owned * HALF_DIM;

    const int split = int(threadgroup_position_in_grid.x);
    const int work = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);

    const int kv_heads = int(k_shape[1]);
    const int cap = int(k_shape[2]);
    const int rows = int(q_shape[2]);
    const int k_len = int(idx_buf_shape[2]);

#if QSA_H2_PAIR
    (void)split;
    const int kv_head = work % kv_heads;
    const int pair_idx = work / kv_heads;
    const int r0 = pair_idx * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < rows);
    const int q_head_base = kv_head * GQA;

    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos0 = pos_start + r0;
    const int complete_blocks0 = (query_pos0 + 1) / BLOCK_TOKENS;
    const int tail_start0 = complete_blocks0 * BLOCK_TOKENS;
    const int tail_count0 = metal::max(0, metal::min(query_pos0 + 1, total_tokens) - tail_start0);
    const int query_pos1 = pos_start + r1;
    const int complete_blocks1 = has_r1 ? ((query_pos1 + 1) / BLOCK_TOKENS) : 0;
    const int tail_start1 = complete_blocks1 * BLOCK_TOKENS;
    const int tail_count1 = has_r1
        ? metal::max(0, metal::min(query_pos1 + 1, total_tokens) - tail_start1)
        : 0;
#else
    const int gqa_tiles = (GQA + 15) / 16;

    const int gqa_tile = work % gqa_tiles;
    const int work_no_gt = work / gqa_tiles;
    const int kv_head = work_no_gt % kv_heads;
    const int row = work_no_gt / kv_heads;
    const int q_head_base = kv_head * GQA + gqa_tile * 16;
    const int live_heads = metal::min(16, GQA - gqa_tile * 16);

    int complete_blocks = 0;
    int tail_start = 0;
    int tail_count = 0;
    int total_tokens = 0;
    int num_selected_tiles = 0;
    int total_tiles = 0;
    if constexpr (TOKEN_MODE == 0) {
        const int pos_start = int(params[0]);
        total_tokens = int(params[1]);
        const int query_pos = pos_start + row;
        complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
        tail_start = complete_blocks * BLOCK_TOKENS;
        tail_count = metal::max(0, metal::min(query_pos + 1, total_tokens) - tail_start);
        num_selected_tiles = (k_len + TILE_BLOCKS - 1) / TILE_BLOCKS;
        total_tiles = num_selected_tiles + 1;
    } else {
        (void)params;
        total_tiles = (k_len + 31) / 32;
    }

    const int t_beg = (N_SPLITS == 1) ? 0 : ((split * total_tiles) / N_SPLITS);
    const int t_end = (N_SPLITS == 1) ? total_tiles : (((split + 1) * total_tiles) / N_SPLITS);
#endif

    const short2 sc = qsa_h2_nax_coord(lane);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<half, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<half, T, float>();

    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#if QSA_H2_OUT_GROUPS >= 4
    auto out_2 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_3 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#endif
#if QSA_H2_OUT_GROUPS >= 8
    auto out_4 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_5 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_6 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_7 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
#endif
    QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
        out_0[elem] = 0.0f;
        out_1[elem] = 0.0f;
#if QSA_H2_OUT_GROUPS >= 4
        out_2[elem] = 0.0f;
        out_3[elem] = 0.0f;
#endif
#if QSA_H2_OUT_GROUPS >= 8
        out_4[elem] = 0.0f;
        out_5[elem] = 0.0f;
        out_6[elem] = 0.0f;
        out_7[elem] = 0.0f;
#endif
    }

    const uint q_step = uint(q_strides[3]);
    const uint k_step = uint(k_strides[3]);
    const uint v_step = uint(v_strides[3]);
    const uint k_row = uint(k_strides[2]);
    const uint v_row = uint(v_strides[2]);
    const bool q_vec = (q_step == 1u) && ((uint(q_strides[0]) & 3u) == 0u) && ((uint(q_strides[1]) & 3u) == 0u) && ((uint(q_strides[2]) & 3u) == 0u);
    const bool k_vec = (k_step == 1u) && ((uint(k_strides[0]) & 3u) == 0u) && ((uint(k_strides[1]) & 3u) == 0u) && ((uint(k_strides[2]) & 3u) == 0u);
    const bool v_vec = (v_step == 1u) && ((uint(v_strides[0]) & 3u) == 0u) && ((uint(v_strides[1]) & 3u) == 0u) && ((uint(v_strides[2]) & 3u) == 0u);

    const int lane_dim = half_base + 2 * int(sc.x);
    auto k_lane = k + (size_t(batch) * size_t(k_strides[0]) +
        size_t(kv_head) * size_t(k_strides[1]) +
        size_t(lane_dim) * size_t(k_strides[3]));
    auto v_lane = v + (size_t(batch) * size_t(v_strides[0]) +
        size_t(kv_head) * size_t(v_strides[1]) +
        size_t(lane_dim) * size_t(v_strides[3]));

    T q_frag[QK_STEPS][16];
#if QSA_H2_PAIR
    const int h_local = int(sc.y);
    QSA_H2_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const bool active = (h_local < GQA) && (row_part == 0 || has_r1);
            QSAH2Wide8<T> loaded;
            if (active) {
                const int q_head = q_head_base + h_local;
                const int q_row = (row_part == 0) ? r0 : r1;
                auto q_lane = q + (size_t(batch) * size_t(q_strides[0]) +
                    size_t(q_head) * size_t(q_strides[1]) +
                    size_t(q_row) * size_t(q_strides[2]) +
                    size_t(lane_dim) * size_t(q_strides[3]));
                loaded = qsa_h2_load8<T>(q_lane, uint(step * 32) * q_step, q_step, q_vec);
            } else {
                QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    loaded.e[elem] = T(0);
                }
            }
            QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                q_frag[step][(elem >> 2) * 8 + row_part * 4 + (elem & 3)] = loaded.e[elem];
            }
        }
    }
#else
    QSA_H2_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * 8;
            QSAH2Wide8<T> loaded;
            if (m_row < live_heads) {
                const int q_head = q_head_base + m_row;
                auto q_lane = q + (size_t(batch) * size_t(q_strides[0]) +
                    size_t(q_head) * size_t(q_strides[1]) +
                    size_t(row) * size_t(q_strides[2]) +
                    size_t(lane_dim) * size_t(q_strides[3]));
                loaded = qsa_h2_load8<T>(q_lane, uint(step * 32) * q_step, q_step, q_vec);
            } else {
                QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    loaded.e[elem] = T(0);
                }
            }
            QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                q_frag[step][(elem >> 2) * 8 + row_part * 4 + (elem & 3)] = loaded.e[elem];
            }
        }
    }
#endif

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    const float score_scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));

    // Compact 4 KiB TG exchange maximizes resident TGs per GPU core on Apple Silicon.
    threadgroup float exchange[2 * EXCHANGE];

#if QSA_H2_PAIR
    const int safe_r1 = has_r1 ? r1 : r0;
    const size_t id_row0_base = size_t(batch) * size_t(idx_buf_strides[0]) +
        size_t(r0) * size_t(idx_buf_strides[1]);
    const size_t ok_row0_base = size_t(batch) * size_t(idx_valid_strides[0]) +
        size_t(r0) * size_t(idx_valid_strides[1]);
    const size_t id_row1_base = size_t(batch) * size_t(idx_buf_strides[0]) +
        size_t(safe_r1) * size_t(idx_buf_strides[1]);
    const size_t ok_row1_base = size_t(batch) * size_t(idx_valid_strides[0]) +
        size_t(safe_r1) * size_t(idx_valid_strides[1]);
    const size_t id_k_stride = size_t(idx_buf_strides[2]);
    const size_t ok_k_stride = size_t(idx_valid_strides[2]);

    const int local_blk = int(lane) / BLOCK_TOKENS;
    const int within = int(lane) - local_blk * BLOCK_TOKENS;

    // Parallel 64-thread ascending union merge in TG memory for BLOCK_TOKENS==4,
    // k_len<=512, and 2 simdgroups: packs each union entry into one uint32
    //   block_idx (24b) | vis_row0 (3b << 24) | vis_row1 (3b << 27)
    // so the inner attention loop reads O(1) metadata with zero serial ballots.
    const bool use_tg_union = (BLOCK_TOKENS == 4) && (NUM_SGS == 2)
        && (k_len <= 512) && (cap <= (1 << 24) * 4);
    threadgroup uint tg_a[514];
    threadgroup uint tg_b[514];
    threadgroup uint tg_uni[1026];
    threadgroup ushort tg_dpre[514];
    threadgroup uint tg_sg_tot[2];
    threadgroup uint tg_len_a;
    threadgroup uint tg_len_b;
    threadgroup uint tg_len_u;

    int union_step = 0;
    int union_steps = 0;
    int base0 = 0;
    uint rem0 = 0u;
    int cid0 = 0x7fffffff;
    int b0 = 0x7fffffff;
    int base1 = has_r1 ? 0 : k_len;
    uint rem1 = 0u;
    int cid1 = 0x7fffffff;
    int b1 = 0x7fffffff;
    bool pair_done = false;

    if (use_tg_union) {
        const uint tid64 = thread_at;
        const uint sg_id = tid64 >> 5;
        const uint run_k = uint((k_len + 63) / 64);
        const uint ks0 = tid64 * run_k;
        const uint ks1 = metal::min(uint(k_len), ks0 + run_k);

        // Compact valid ascending complete blocks of row 0 into tg_a.
        uint a_vals[9];
        uint a_cnt = 0u;
        for (uint s = ks0; s < ks1; ++s) {
            if (bool(idx_valid[ok_row0_base + size_t(s) * ok_k_stride])) {
                const int v = int(idx_buf[id_row0_base + size_t(s) * id_k_stride]);
                if (v >= 0 && v < complete_blocks0 && v * 4 < cap) {
                    const uint vis0 = uint(metal::min(4, cap - v * 4));
                    a_vals[a_cnt++] = uint(v) | (vis0 << 24u);
                }
            }
        }
        const uint a_ex = simd_prefix_exclusive_sum(a_cnt);
        const uint a_ss = simd_sum(a_cnt);
        if (lane == 0u) tg_sg_tot[sg_id] = a_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint a_off = a_ex + ((sg_id == 1u) ? tg_sg_tot[0] : 0u);
        for (uint i = 0u; i < a_cnt; ++i) {
            tg_a[a_off + i] = a_vals[i];
        }
        if (tid64 == 0u) {
            uint la = tg_sg_tot[0] + tg_sg_tot[1];
            if (tail_count0 > 0 && tail_start0 >= 0 && tail_start0 < cap) {
                const uint tv0 = uint(metal::min(tail_count0, cap - tail_start0));
                if (tv0 > 0u) {
                    tg_a[la++] = uint(complete_blocks0) | (tv0 << 24u);
                }
            }
            tg_len_a = la;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compact valid ascending complete blocks of row 1 into tg_b.
        uint b_vals[9];
        uint b_cnt = 0u;
        if (has_r1) {
            for (uint s = ks0; s < ks1; ++s) {
                if (bool(idx_valid[ok_row1_base + size_t(s) * ok_k_stride])) {
                    const int v = int(idx_buf[id_row1_base + size_t(s) * id_k_stride]);
                    if (v >= 0 && v < complete_blocks1 && v * 4 < cap) {
                        const uint vis1 = uint(metal::min(4, cap - v * 4));
                        b_vals[b_cnt++] = uint(v) | (vis1 << 27u);
                    }
                }
            }
        }
        const uint b_ex = simd_prefix_exclusive_sum(b_cnt);
        const uint b_ss = simd_sum(b_cnt);
        if (lane == 0u) tg_sg_tot[sg_id] = b_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint b_off = b_ex + ((sg_id == 1u) ? tg_sg_tot[0] : 0u);
        for (uint i = 0u; i < b_cnt; ++i) {
            tg_b[b_off + i] = b_vals[i];
        }
        if (tid64 == 0u) {
            uint lb = tg_sg_tot[0] + tg_sg_tot[1];
            if (has_r1 && tail_count1 > 0 && tail_start1 >= 0 && tail_start1 < cap) {
                const uint tv1 = uint(metal::min(tail_count1, cap - tail_start1));
                if (tv1 > 0u) {
                    tg_b[lb++] = uint(complete_blocks1) | (tv1 << 27u);
                }
            }
            tg_len_b = lb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel binary-search ascending union merge into tg_uni[0..U-1].
        const uint LA = tg_len_a;
        const uint LB = tg_len_b;
        const uint run_b = (LB + 63u) / 64u;
        const uint jb0 = tid64 * run_b;
        const uint jb1 = metal::min(LB, jb0 + run_b);
        ushort saved_loA[9];
        uint dup_mask = 0u;
        uint local_dups = 0u;
        for (uint j = jb0; j < jb1; ++j) {
            const uint bj = tg_b[j];
            const uint bid_b = bj & 0x00ffffffu;
            const uint lo = qsa_h2_lower_bound_bid(tg_a, LA, bid_b);
            saved_loA[j - jb0] = ushort(lo);
            if (lo < LA && (tg_a[lo] & 0x00ffffffu) == bid_b) {
                dup_mask |= (1u << (j - jb0));
                local_dups += 1u;
            }
        }
        const uint d_ex = simd_prefix_exclusive_sum(local_dups);
        const uint d_ss = simd_sum(local_dups);
        if (lane == 0u) tg_sg_tot[sg_id] = d_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint d_base = d_ex + ((sg_id == 1u) ? tg_sg_tot[0] : 0u);
        const uint total_dups = tg_sg_tot[0] + tg_sg_tot[1];
        uint d_run = 0u;
        for (uint j = jb0; j < jb1; ++j) {
            const uint off_j = j - jb0;
            tg_dpre[j] = ushort(d_base + d_run);
            if (((dup_mask >> off_j) & 1u) != 0u) {
                // Disjoint write after all binary-search reads of tg_a finish.
                tg_a[saved_loA[off_j]] |= (tg_b[j] & (7u << 27u));
                d_run += 1u;
            }
        }
        if (tid64 == 0u) {
            tg_dpre[LB] = ushort(total_dups);
            tg_len_u = LA + LB - total_dups;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid64; i < LA; i += 64u) {
            const uint ai = tg_a[i];
            const uint loB = qsa_h2_lower_bound_bid(tg_b, LB, ai & 0x00ffffffu);
            const uint dst = i + loB - uint(tg_dpre[loB]);
            tg_uni[dst] = ai;
        }
        for (uint j = jb0; j < jb1; ++j) {
            if (((dup_mask >> (j - jb0)) & 1u) == 0u) {
                const uint dst = j - uint(tg_dpre[j]) + uint(saved_loA[j - jb0]);
                tg_uni[dst] = tg_b[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        union_steps = int((tg_len_u + 7u) / 8u);
        pair_done = (union_steps == 0);
    } else {
        QSA_H2_PAIR_ADVANCE(base0, rem0, cid0, b0, ok_row0_base, id_row0_base, complete_blocks0)
        if (has_r1) {
            QSA_H2_PAIR_ADVANCE(base1, rem1, cid1, b1, ok_row1_base, id_row1_base, complete_blocks1)
        }
    }

    while (!pair_done) {
        bool slot_ok0 = false;
        bool slot_ok1 = false;
        int slot_tok = 0;
        if (use_tg_union) {
            const uint u_idx = uint(union_step * 8 + local_blk);
            if (u_idx < tg_len_u) {
                const uint entry = tg_uni[u_idx];
                const int bid = int(entry & 0x00ffffffu);
                const int v0 = int((entry >> 24u) & 7u);
                const int v1 = int((entry >> 27u) & 7u);
                const int t = bid * 4 + within;
                if (t < cap) {
                    slot_ok0 = (within < v0);
                    slot_ok1 = (within < v1);
                    slot_tok = t;
                }
            }
            union_step += 1;
            if (union_step >= union_steps) {
                pair_done = true;
            }
        } else if (b0 != 0x7fffffff || b1 != 0x7fffffff) {
            for (int s = 0; s < TILE_BLOCKS; ++s) {
                if (b0 == 0x7fffffff && b1 == 0x7fffffff) {
                    break;
                }
                const int bid = metal::min(b0, b1);
                const bool in0 = (b0 == bid);
                const bool in1 = (b1 == bid);
                if (local_blk == s) {
                    const int t = bid * BLOCK_TOKENS + within;
                    if (t < cap) {
                        slot_ok0 = in0;
                        slot_ok1 = in1;
                        slot_tok = t;
                    }
                }
                if (in0) {
                    QSA_H2_PAIR_ADVANCE(base0, rem0, cid0, b0, ok_row0_base, id_row0_base, complete_blocks0)
                }
                if (in1) {
                    QSA_H2_PAIR_ADVANCE(base1, rem1, cid1, b1, ok_row1_base, id_row1_base, complete_blocks1)
                }
            }
        } else {
            pair_done = true;
            const int t = tail_start0 + int(lane);
            if (t >= 0 && t < total_tokens && t < cap) {
                if (int(lane) < tail_count0) {
                    slot_ok0 = true;
                    slot_tok = t;
                }
                if (has_r1 && complete_blocks1 == complete_blocks0 && int(lane) < tail_count1) {
                    slot_ok1 = true;
                    slot_tok = t;
                }
            }
        }

        const uint tile_mask0 = uint(simd_vote::vote_t(simd_ballot(slot_ok0)));
        const uint tile_mask1 = uint(simd_vote::vote_t(simd_ballot(slot_ok1)));
        const uint tile_mask = tile_mask0 | tile_mask1;
        if (tile_mask == 0u) {
            continue;
        }
        const int first_valid_tok = simd_shuffle(slot_tok, ushort(metal::ctz(tile_mask)));
        const int safe_tok = (slot_ok0 || slot_ok1) ? slot_tok : first_valid_tok;
#else
    const size_t id_row_base = size_t(batch) * size_t(idx_buf_strides[0]) +
        size_t(row) * size_t(idx_buf_strides[1]);
    const size_t ok_row_base = size_t(batch) * size_t(idx_valid_strides[0]) +
        size_t(row) * size_t(idx_valid_strides[1]);
    const size_t id_k_stride = size_t(idx_buf_strides[2]);
    const size_t ok_k_stride = size_t(idx_valid_strides[2]);

    for (int tile_index = t_beg; tile_index < t_end; ++tile_index) {
        bool slot_ok = false;
        int slot_tok = 0;
        if constexpr (TOKEN_MODE == 0) {
            const bool tail_tile = (tile_index == num_selected_tiles);
            if (tail_tile) {
                const int t = tail_start + int(lane);
                if (int(lane) < tail_count && t >= 0 && t < total_tokens && t < cap) {
                    slot_ok = true;
                    slot_tok = t;
                }
            } else {
                const int local_blk = int(lane) / BLOCK_TOKENS;
                const int within = int(lane) - local_blk * BLOCK_TOKENS;
                const int blk_slot = tile_index * TILE_BLOCKS + local_blk;
                if (blk_slot < k_len) {
                    if (bool(idx_valid[ok_row_base + size_t(blk_slot) * ok_k_stride])) {
                        const int bid = int(idx_buf[id_row_base + size_t(blk_slot) * id_k_stride]);
                        if (bid >= 0 && bid < complete_blocks) {
                            const int t = bid * BLOCK_TOKENS + within;
                            if (t < cap) {
                                slot_ok = true;
                                slot_tok = t;
                            }
                        }
                    }
                }
            }
        } else {
            const int slot = tile_index * 32 + int(lane);
            if (slot < k_len) {
                if (bool(idx_valid[ok_row_base + size_t(slot) * ok_k_stride])) {
                    const int t = int(idx_buf[id_row_base + size_t(slot) * id_k_stride]);
                    if (t >= 0 && t < cap) {
                        slot_ok = true;
                        slot_tok = t;
                    }
                }
            }
        }

        const uint tile_mask = uint(simd_vote::vote_t(simd_ballot(slot_ok)));
        if (tile_mask == 0u) {
            continue;
        }
        const int first_valid_tok = simd_shuffle(slot_tok, ushort(metal::ctz(tile_mask)));
        const int safe_tok = slot_ok ? slot_tok : first_valid_tok;
#endif

        const uint tok0 = uint(simd_shuffle(safe_tok, ushort(sc.y)));
        const uint tok1 = uint(simd_shuffle(safe_tok, ushort(sc.y + 8)));
        const uint tok2 = uint(simd_shuffle(safe_tok, ushort(16 + sc.y)));
        const uint tok3 = uint(simd_shuffle(safe_tok, ushort(16 + sc.y + 8)));

        const uint k_at0 = tok0 * k_row;
        const uint k_at1 = tok1 * k_row;
        const uint k_at2 = tok2 * k_row;
        const uint k_at3 = tok3 * k_row;
        const uint v_at0 = tok0 * v_row;
        const uint v_at1 = tok1 * v_row;
        const uint v_at2 = tok2 * v_row;
        const uint v_at3 = tok3 * v_row;

        // QK over this half of HEAD_DIM: [16, HALF_DIM] x [32, HALF_DIM]^T -> [16, 32].
        QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
            qk_c[elem] = 0.0f;
        }
        QSA_H2_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                qk_a[elem] = q_frag[step][elem];
            }
            const uint d_off = uint(step * 32) * k_step;
            const QSAH2Wide8<T> l0 = qsa_h2_load8<T>(k_lane, k_at0 + d_off, k_step, k_vec);
            const QSAH2Wide8<T> l1 = qsa_h2_load8<T>(k_lane, k_at1 + d_off, k_step, k_vec);
            const QSAH2Wide8<T> l2 = qsa_h2_load8<T>(k_lane, k_at2 + d_off, k_step, k_vec);
            const QSAH2Wide8<T> l3 = qsa_h2_load8<T>(k_lane, k_at3 + d_off, k_step, k_vec);
            QSA_H2_UNROLL for (short elem = 0; elem < 8; ++elem) {
                const short dst_base = (elem >> 2) * 16 + (elem & 3);
                qk_b[dst_base + 0] = l0.e[elem];
                qk_b[dst_base + 4] = l1.e[elem];
                qk_b[dst_base + 8] = l2.e[elem];
                qk_b[dst_base + 12] = l3.e[elem];
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        // Compact 4 KiB partial score sum between the two dim-half simdgroups.
        float scores[16];
        if constexpr (NUM_SGS == 2) {
            threadgroup float* mine = exchange + (dim_half_owned * EXCHANGE + int(lane) * 16);
            const threadgroup float* theirs = exchange + ((1 - dim_half_owned) * EXCHANGE + int(lane) * 16);
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                mine[elem] = qk_c[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem] + theirs[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem];
            }
        }

        // Exact FP32 online softmax in log2 space.
        float probabilities[16];
        float correction[2];
        QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
#if QSA_H2_PAIR
            const bool live_row = (int(sc.y) < GQA) && (row_part == 0 || has_r1);
            const uint row_tile_mask = (row_part == 0) ? tile_mask0 : tile_mask1;
#else
            const int m_row = int(sc.y) + int(row_part) * 8;
            const bool live_row = m_row < live_heads;
            const uint row_tile_mask = tile_mask;
#endif
            float tile_max = -1.0e38f;
            QSA_H2_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_H2_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = n_half * 8 + row_part * 4 + col;
                    const uint bit = uint(n_half) * 16u + uint(sc.x) + uint(col);
                    const bool tok_ok = ((row_tile_mask >> bit) & 1u) != 0u;
                    const float score = (live_row && tok_ok)
                        ? (scores[at] * score_scale_log2)
                        : -1.0e38f;
                    probabilities[at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            const float corr = (row_max[row_part] > -1.0e37f)
                ? metal::exp2(row_max[row_part] - new_max)
                : 0.0f;
            correction[row_part] = (new_max == row_max[row_part]) ? 1.0f : corr;
            float tile_sum = 0.0f;
            QSA_H2_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_H2_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = n_half * 8 + row_part * 4 + col;
                    const float score = probabilities[at];
                    const float p = (score > -1.0e37f)
                        ? metal::exp2(score - new_max)
                        : 0.0f;
                    probabilities[at] = p;
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = metal::fma(row_sum[row_part], correction[row_part], tile_sum);
        }

        // Lazy O-rescaling: skip all output multiplies if no live head's max moved.
        if (simd_any(correction[0] != 1.0f || correction[1] != 1.0f)) {
            QSA_H2_RESCALE(out_0)
            QSA_H2_RESCALE(out_1)
#if QSA_H2_OUT_GROUPS >= 4
            QSA_H2_RESCALE(out_2)
            QSA_H2_RESCALE(out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
            QSA_H2_RESCALE(out_4)
            QSA_H2_RESCALE(out_5)
            QSA_H2_RESCALE(out_6)
            QSA_H2_RESCALE(out_7)
#endif
        }

        // FP16 Hi+Lo (half2) decomposition: hi + lo approximates P to ~2^-24.
        half p_hi[16];
        half p_lo[16];
        QSA_H2_UNROLL for (short elem = 0; elem < 16; ++elem) {
            const half hi = half(probabilities[elem]);
            p_hi[elem] = hi;
            p_lo[elem] = half(probabilities[elem] - float(hi));
        }

        const bool has_hi_half = ((tile_mask >> 16u) != 0u);
        QSA_H2_PV_GROUP(0, out_0)
        QSA_H2_PV_GROUP(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_PV_GROUP(2, out_2)
        QSA_H2_PV_GROUP(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_PV_GROUP(4, out_4)
        QSA_H2_PV_GROUP(5, out_5)
        QSA_H2_PV_GROUP(6, out_6)
        QSA_H2_PV_GROUP(7, out_7)
#endif
    }

    const int q_heads = int(q_shape[1]);
#if QSA_H2_PAIR
    QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int h_local = int(sc.y);
        if (h_local >= GQA || (row_part == 1 && !has_r1)) {
            continue;
        }
        const int q_head = q_head_base + h_local;
        const int out_row = (row_part == 0) ? r0 : r1;
        const float inv_sum = (row_sum[row_part] > 0.0f) ? (1.0f / row_sum[row_part]) : 0.0f;
        const size_t out_base =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(out_row))
                * size_t(HEAD_DIM))
            + size_t(half_base);
        QSA_H2_STORE_DIRECT(0, out_0)
        QSA_H2_STORE_DIRECT(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_STORE_DIRECT(2, out_2)
        QSA_H2_STORE_DIRECT(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_STORE_DIRECT(4, out_4)
        QSA_H2_STORE_DIRECT(5, out_5)
        QSA_H2_STORE_DIRECT(6, out_6)
        QSA_H2_STORE_DIRECT(7, out_7)
#endif
    }
#elif !QSA_H2_SPLIT
    QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * 8;
        if (m_row >= live_heads) {
            continue;
        }
        const int q_head = q_head_base + m_row;
        const float inv_sum = (row_sum[row_part] > 0.0f) ? (1.0f / row_sum[row_part]) : 0.0f;
        const size_t out_base =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(HEAD_DIM))
            + size_t(half_base);
        QSA_H2_STORE_DIRECT(0, out_0)
        QSA_H2_STORE_DIRECT(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_STORE_DIRECT(2, out_2)
        QSA_H2_STORE_DIRECT(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_STORE_DIRECT(4, out_4)
        QSA_H2_STORE_DIRECT(5, out_5)
        QSA_H2_STORE_DIRECT(6, out_6)
        QSA_H2_STORE_DIRECT(7, out_7)
#endif
    }
#else
    QSA_H2_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * 8;
        if (m_row >= live_heads) {
            continue;
        }
        const int q_head = q_head_base + m_row;
        const size_t ml_idx =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(N_SPLITS) + size_t(split));
        if (dim_half_owned == 0 && sc.x == 0) {
            ml_part[ml_idx * 2u + 0u] = row_max[row_part];
            ml_part[ml_idx * 2u + 1u] = row_sum[row_part];
        }
        const size_t part_base = ml_idx * size_t(HEAD_DIM) + size_t(half_base);
        QSA_H2_STORE_SPLIT(0, out_0)
        QSA_H2_STORE_SPLIT(1, out_1)
#if QSA_H2_OUT_GROUPS >= 4
        QSA_H2_STORE_SPLIT(2, out_2)
        QSA_H2_STORE_SPLIT(3, out_3)
#endif
#if QSA_H2_OUT_GROUPS >= 8
        QSA_H2_STORE_SPLIT(4, out_4)
        QSA_H2_STORE_SPLIT(5, out_5)
        QSA_H2_STORE_SPLIT(6, out_6)
        QSA_H2_STORE_SPLIT(7, out_7)
#endif
    }
#endif

// END _NAX_HALF2_SOURCE

// MARK: - _MERGE_SOURCE

    const uint tid = thread_position_in_threadgroup.x;
    const size_t work = size_t(threadgroup_position_in_grid.x);
    const uint d0 = tid * 4u;
    if (d0 >= uint(HEAD_DIM)) {
        return;
    }

    auto ml_base = ml_part + work * size_t(N_SPLITS) * 2u;
    const device float* o_base = o_part + work * size_t(N_SPLITS) * size_t(HEAD_DIM) + size_t(d0);

    float max_m = -1.0e38f;
    for (int sp = 0; sp < N_SPLITS; ++sp) {
        const float l_sp = ml_base[sp * 2 + 1];
        if (l_sp > 0.0f) {
            max_m = metal::max(max_m, ml_base[sp * 2 + 0]);
        }
    }

    float tot_l = 0.0f;
    float4 acc = float4(0.0f);
    if (max_m > -1.0e37f) {
        for (int sp = 0; sp < N_SPLITS; ++sp) {
            const float l_sp = ml_base[sp * 2 + 1];
            if (l_sp > 0.0f) {
                const float w = metal::exp2(ml_base[sp * 2 + 0] - max_m);
                tot_l = metal::fma(l_sp, w, tot_l);
                const float4 ov = *reinterpret_cast<const device float4*>(
                    o_base + size_t(sp) * size_t(HEAD_DIM));
                acc = metal::fma(float4(w), ov, acc);
            }
        }
    }

    const float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    vec<OUT_T, 4> res;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        res[i] = OUT_T(acc[i] * inv_l);
    }
    *reinterpret_cast<device vec<OUT_T, 4>*>(
        out + work * size_t(HEAD_DIM) + size_t(d0)) = res;

// END _MERGE_SOURCE

// MARK: - _BALLOT_SOURCE

    constexpr int ELEMS = HEAD_DIM / 32;
    const uint lane = thread_index_in_simdgroup;
    const int split = int(threadgroup_position_in_grid.x);
    const int work = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);

    const int q_heads = int(q_shape[1]);
    const int kv_heads = int(k_shape[1]);
    const int cap = int(k_shape[2]);
    const int rows = int(q_shape[2]);
    const int k_len = int(mask_shape[2]);
    const int gqa_groups = (GQA + GQA_SUB - 1) / GQA_SUB;

    const int g_grp = work % gqa_groups;
    const int work_no_g = work / gqa_groups;
    const int kv_head = work_no_g % kv_heads;
    const int row = work_no_g / kv_heads;
    const int q_head0 = kv_head * GQA + g_grp * GQA_SUB;
    const int live_sub = metal::min(GQA_SUB, GQA - g_grp * GQA_SUB);

    const float scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));
    const uint dbase = lane * uint(ELEMS);

    float q_reg[GQA_SUB][ELEMS];
    float o_reg[GQA_SUB][ELEMS];
    float m_reg[GQA_SUB];
    float l_reg[GQA_SUB];

    #pragma clang loop unroll(full)
    for (int g = 0; g < GQA_SUB; ++g) {
        m_reg[g] = -1.0e38f;
        l_reg[g] = 0.0f;
        const bool ok_g = (g < live_sub);
        const size_t q_base = size_t(batch) * size_t(q_strides[0]) +
            size_t(ok_g ? (q_head0 + g) : 0) * size_t(q_strides[1]) +
            size_t(row) * size_t(q_strides[2]);
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            q_reg[g][e] = ok_g
                ? (float(q[q_base + size_t(dbase + uint(e)) * size_t(q_strides[3])]) * scale_log2)
                : 0.0f;
            o_reg[g][e] = 0.0f;
        }
    }

    const int total_stripes = (k_len + 31) / 32;
    const int s_beg = (N_SPLITS == 1) ? 0 : ((split * total_stripes) / N_SPLITS);
    const int s_end = (N_SPLITS == 1) ? total_stripes : (((split + 1) * total_stripes) / N_SPLITS);

    const size_t k_head_base = size_t(batch) * size_t(k_strides[0]) + size_t(kv_head) * size_t(k_strides[1]);
    const size_t v_head_base = size_t(batch) * size_t(v_strides[0]) + size_t(kv_head) * size_t(v_strides[1]);
    const size_t k_r_str = size_t(k_strides[2]);
    const size_t v_r_str = size_t(v_strides[2]);
    const size_t k_d_str = size_t(k_strides[3]);
    const size_t v_d_str = size_t(v_strides[3]);

    const size_t m_row_base = size_t(batch) * size_t(mask_strides[0]) + size_t(row) * size_t(mask_strides[1]);
    const size_t m_k_str = size_t(mask_strides[2]);
    const size_t i_row_base = HAS_TOKEN_IDX
        ? (size_t(batch) * size_t(token_idx_strides[0]) + size_t(row) * size_t(token_idx_strides[1]))
        : 0u;
    const size_t i_k_str = HAS_TOKEN_IDX ? size_t(token_idx_strides[2]) : 0u;

    for (int stripe = s_beg; stripe < s_end; ++stripe) {
        const int k_slot = stripe * 32 + int(lane);
        bool ok = false;
        int tok = 0;
        if (k_slot < k_len) {
            if (bool(mask[m_row_base + size_t(k_slot) * m_k_str])) {
                if constexpr (HAS_TOKEN_IDX) {
                    tok = int(token_idx[i_row_base + size_t(k_slot) * i_k_str]);
                    ok = (tok >= 0 && tok < cap);
                } else {
                    tok = k_slot;
                    ok = (tok < cap);
                }
            }
        }
        // Skip 32 masked keys in ONE instruction via simd_ballot + ctz!
        uint bits = uint(simd_vote::vote_t(simd_ballot(ok)));
        if (bits == 0u) {
            continue;
        }
        while (bits != 0u) {
            const uint b = metal::ctz(bits);
            bits &= (bits - 1u);
            const int t = simd_shuffle(tok, ushort(b));
            const size_t kt_base = k_head_base + size_t(t) * k_r_str;
            const size_t vt_base = v_head_base + size_t(t) * v_r_str;

            float kv[ELEMS];
            float vv[ELEMS];
            #pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                kv[e] = float(k[kt_base + size_t(dbase + uint(e)) * k_d_str]);
                vv[e] = float(v[vt_base + size_t(dbase + uint(e)) * v_d_str]);
            }

            #pragma clang loop unroll(full)
            for (int g = 0; g < GQA_SUB; ++g) {
                if (g >= live_sub) {
                    continue;
                }
                float part = 0.0f;
                #pragma clang loop unroll(full)
                for (int e = 0; e < ELEMS; ++e) {
                    part = metal::fma(q_reg[g][e], kv[e], part);
                }
                const float s = simd_sum(part);
                const float nm = metal::max(m_reg[g], s);
                const float c = (m_reg[g] > -1.0e37f) ? metal::exp2(m_reg[g] - nm) : 0.0f;
                const float factor = (nm == m_reg[g]) ? 1.0f : c;
                const float p = metal::exp2(s - nm);
                l_reg[g] = metal::fma(l_reg[g], factor, p);
                if (factor != 1.0f) {
                    #pragma clang loop unroll(full)
                    for (int e = 0; e < ELEMS; ++e) {
                        o_reg[g][e] = metal::fma(o_reg[g][e], factor, p * vv[e]);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int e = 0; e < ELEMS; ++e) {
                        o_reg[g][e] = metal::fma(p, vv[e], o_reg[g][e]);
                    }
                }
                m_reg[g] = nm;
            }
        }
    }

#if !QSA_BALLOT_SPLIT
    #pragma clang loop unroll(full)
    for (int g = 0; g < GQA_SUB; ++g) {
        if (g >= live_sub) {
            continue;
        }
        const int q_head = q_head0 + g;
        const float inv_l = (l_reg[g] > 0.0f) ? (1.0f / l_reg[g]) : 0.0f;
        const size_t out_base =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(HEAD_DIM))
            + size_t(dbase);
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            out[out_base + size_t(e)] = OUT_T(o_reg[g][e] * inv_l);
        }
    }
#else
    #pragma clang loop unroll(full)
    for (int g = 0; g < GQA_SUB; ++g) {
        if (g >= live_sub) {
            continue;
        }
        const int q_head = q_head0 + g;
        const size_t ml_idx =
            (((size_t(batch) * size_t(q_heads) + size_t(q_head)) * size_t(rows) + size_t(row))
                * size_t(N_SPLITS) + size_t(split));
        if (lane == 0u) {
            ml_part[ml_idx * 2u + 0u] = m_reg[g];
            ml_part[ml_idx * 2u + 1u] = l_reg[g];
        }
        const size_t p_base = ml_idx * size_t(HEAD_DIM) + size_t(dbase);
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            o_part[p_base + size_t(e)] = o_reg[g][e];
        }
    }
#endif

// END _BALLOT_SOURCE

// MARK: - _DSPLIT4_MERGE2_SOURCE

    const uint tid = thread_position_in_threadgroup.x; // 0..127
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint g = threadgroup_position_in_grid.x;
    const uint batch = threadgroup_position_in_grid.y;

    const int rows = int(idx_buf_shape[1]);
    const int k_len = int(idx_buf_shape[2]);
    const int pos_start = int(params[0]);
    const int cap = int(params[2]);
    const int max_out = int(params[3]);

    const int r0 = int(g) * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < rows);
    const int comp0 = (pos_start + r0 + 1) / 4;
    const int comp1 = has_r1 ? ((pos_start + r1 + 1) / 4) : 0;

    threadgroup uint tg_a[514];
    threadgroup uint tg_b[514];
    threadgroup ushort tg_dpre[514];
    threadgroup uint tg_sg_tot[4];

    const size_t id_b = size_t(batch) * size_t(idx_buf_strides[0]);
    const size_t ok_b = size_t(batch) * size_t(idx_valid_strides[0]);
    const size_t id_s1 = size_t(idx_buf_strides[1]);
    const size_t id_s2 = size_t(idx_buf_strides[2]);
    const size_t ok_s1 = size_t(idx_valid_strides[1]);
    const size_t ok_s2 = size_t(idx_valid_strides[2]);
    const size_t id0 = id_b + size_t(r0) * id_s1;
    const size_t ok0 = ok_b + size_t(r0) * ok_s1;
    const size_t id1 = id_b + size_t(has_r1 ? r1 : r0) * id_s1;
    const size_t ok1 = ok_b + size_t(has_r1 ? r1 : r0) * ok_s1;

    const uint run_k = uint((k_len + 127) / 128);
    const uint ks0 = tid * run_k;
    const uint ks1 = metal::min(uint(k_len), ks0 + run_k);

    uint av[5];
    uint ac = 0u;
    for (uint s = ks0; s < ks1; ++s) {
        if (bool(idx_valid[ok0 + size_t(s) * ok_s2])) {
            const int v = int(idx_buf[id0 + size_t(s) * id_s2]);
            if (v >= 0 && v < comp0 && v * 4 < cap) {
                av[ac++] = (uint(v) << 8u) | 1u;
            }
        }
    }
    const uint aex = simd_prefix_exclusive_sum(ac);
    const uint ass = simd_sum(ac);
    if (lane == 0u) tg_sg_tot[sg] = ass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint aoff = aex;
    uint LA = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) aoff += tg_sg_tot[s];
        LA += tg_sg_tot[s];
    }
    for (uint i = 0u; i < ac; ++i) tg_a[aoff + i] = av[i];

    uint bv[5];
    uint bc = 0u;
    if (has_r1) {
        for (uint s = ks0; s < ks1; ++s) {
            if (bool(idx_valid[ok1 + size_t(s) * ok_s2])) {
                const int v = int(idx_buf[id1 + size_t(s) * id_s2]);
                if (v >= 0 && v < comp1 && v * 4 < cap) {
                    bv[bc++] = (uint(v) << 8u) | 2u;
                }
            }
        }
    }
    const uint bex = simd_prefix_exclusive_sum(bc);
    const uint bss = simd_sum(bc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) tg_sg_tot[sg] = bss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint boff = bex;
    uint LB = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) boff += tg_sg_tot[s];
        LB += tg_sg_tot[s];
    }
    for (uint i = 0u; i < bc; ++i) tg_b[boff + i] = bv[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint run_b = (LB + 127u) / 128u;
    const uint jb0 = tid * run_b;
    const uint jb1 = metal::min(LB, jb0 + run_b);
    ushort saved_lo[5];
    uint dmask = 0u;
    uint ldups = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint bid_b = tg_b[j] >> 8u;
        uint lo = 0u;
        uint hi = LA;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if ((tg_a[mid] >> 8u) < bid_b) lo = mid + 1u; else hi = mid;
        }
        saved_lo[j - jb0] = ushort(lo);
        if (lo < LA && (tg_a[lo] >> 8u) == bid_b) {
            dmask |= (1u << (j - jb0));
            ldups += 1u;
        }
    }
    const uint dex = simd_prefix_exclusive_sum(ldups);
    const uint dss = simd_sum(ldups);
    if (lane == 0u) tg_sg_tot[sg] = dss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint dbase = dex;
    uint tot_dups = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) dbase += tg_sg_tot[s];
        tot_dups += tg_sg_tot[s];
    }
    uint drun = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint oj = j - jb0;
        tg_dpre[j] = ushort(dbase + drun);
        if (((dmask >> oj) & 1u) != 0u) {
            tg_a[saved_lo[oj]] |= 2u;
            drun += 1u;
        }
    }
    const size_t n_groups = size_t((rows + 1) / 2);
    const size_t g_flat = size_t(batch) * n_groups + size_t(g);
    if (tid == 0u) {
        tg_dpre[LB] = ushort(tot_dups);
        out_counts[g_flat] = metal::min(int(LA + LB - tot_dups), max_out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t ob = g_flat * size_t(max_out);
    for (uint i = tid; i < LA; i += 128u) {
        const uint ai = tg_a[i];
        const uint bid_a = ai >> 8u;
        uint lo = 0u;
        uint hi = LB;
        while (lo < hi) {
            const uint mid = (lo + hi) >> 1;
            if ((tg_b[mid] >> 8u) < bid_a) lo = mid + 1u; else hi = mid;
        }
        const uint dst = i + lo - uint(tg_dpre[lo]);
        if (int(dst) < max_out) out_entries[ob + size_t(dst)] = ai;
    }
    for (uint j = jb0; j < jb1; ++j) {
        if (((dmask >> (j - jb0)) & 1u) == 0u) {
            const uint dst = j - uint(tg_dpre[j]) + uint(saved_lo[j - jb0]);
            if (int(dst) < max_out) out_entries[ob + size_t(dst)] = tg_b[j];
        }
    }

// END _DSPLIT4_MERGE2_SOURCE

// MARK: - _DSPLIT4_SOURCE

    constexpr int HEAD_DIM = 256;
    constexpr int DH = 64;
    constexpr int EXCHANGE = 32 * 16;

    const uint tid = thread_position_in_threadgroup.x;
    const int sg_d = int(tid >> 5); // 0..3
    const ushort lane = ushort(tid & 31u);
    const int dh_base = sg_d * DH;

    const int work = int(threadgroup_position_in_grid.y);
    const int batch = int(threadgroup_position_in_grid.z);
    const int q_heads = int(q_shape[1]);
    const int kv_heads = int(k_shape[1]);
    const int cap = int(k_shape[2]);
    const int rows = int(q_shape[2]);
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const short2 sc = qsa_dsplit4_coord(lane);
    const int lane_dim = dh_base + 2 * int(sc.x);

#if QSA_DSPLIT4_PAIR
    const int max_u = int(u_entries_shape[2]);
    const int h_tiles = (GQA + 7) / 8;
    const int h_tile = work % h_tiles;
    const int w2 = work / h_tiles;
    const int kv_head = w2 % kv_heads;
    const int g = w2 / kv_heads;
    const int r_base = g * 2;
    const size_t u_row_base = (size_t(batch) * size_t(u_entries_shape[1]) + size_t(g)) * size_t(max_u);
    const int u_cnt = metal::min(u_counts[size_t(batch) * size_t(u_counts_shape[1]) + size_t(g)], max_u);
    const int n_blk_tiles = (u_cnt + 7) / 8;
    const int base_tail = ((pos_start + r_base) / 4) * 4;
    const int n_tiles = n_blk_tiles;
#else
    const int k_len = int(u_entries_shape[2]);
    const int h_tiles = (GQA + 15) / 16;
    const int h_tile = work % h_tiles;
    const int w2 = work / h_tiles;
    const int kv_head = w2 % kv_heads;
    const int row = w2 / kv_heads;
    const int q_pos = pos_start + row;
    const int comp_blk = (q_pos + 1) / 4;
    const int tail_start = comp_blk * 4;
    const int tail_cnt = metal::max(0, metal::min(q_pos + 1, total_tokens) - tail_start);
    const int n_sel_tiles = (k_len + 7) / 8;
    const size_t id_rb = size_t(batch) * size_t(u_entries_strides[0]) + size_t(row) * size_t(u_entries_strides[1]);
    const size_t ok_rb = size_t(batch) * size_t(u_counts_strides[0]) + size_t(row) * size_t(u_counts_strides[1]);
    const size_t id_ks = size_t(u_entries_strides[2]);
    const size_t ok_ks = size_t(u_counts_strides[2]);
    const int n_tiles = n_sel_tiles;
#endif

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<half, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<half, T, float>();
    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) {
        out_0[e] = 0.0f;
        out_1[e] = 0.0f;
    }

    const uint q_step = uint(q_strides[3]);
    const uint k_step = uint(k_strides[3]);
    const uint v_step = uint(v_strides[3]);
    const size_t k_row = size_t(k_strides[2]);
    const size_t v_row = size_t(v_strides[2]);
    const bool q_vec = (q_step == 1u) && ((uint(q_strides[0]) & 3u) == 0u) && ((uint(q_strides[1]) & 3u) == 0u) && ((uint(q_strides[2]) & 3u) == 0u);
    const bool k_vec = (k_step == 1u) && ((uint(k_strides[0]) & 3u) == 0u) && ((uint(k_strides[1]) & 3u) == 0u) && ((uint(k_strides[2]) & 3u) == 0u);
    const bool v_vec = (v_step == 1u) && ((uint(v_strides[0]) & 3u) == 0u) && ((uint(v_strides[1]) & 3u) == 0u) && ((uint(v_strides[2]) & 3u) == 0u);

    int my_qh[2], my_qr[2];
    bool my_live[2];
    QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
#if QSA_DSPLIT4_PAIR
        const int hl = h_tile * 8 + int(sc.y);
        my_qr[rp] = r_base + int(rp);
        my_qh[rp] = kv_head * GQA + hl;
        my_live[rp] = (hl < GQA) && (my_qr[rp] < rows);
#else
        const int hl = h_tile * 16 + int(sc.y) + int(rp) * 8;
        my_qr[rp] = row;
        my_qh[rp] = kv_head * GQA + hl;
        my_live[rp] = (hl < GQA);
#endif
    }

    T q_frag[2][16];
    QSA_DSPLIT4_UNROLL for (int step = 0; step < 2; ++step) {
        QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
            QSADsplit4Wide8<T> ld;
            if (my_live[rp]) {
                const device T* q_lane = q + (size_t(batch) * size_t(q_strides[0])
                    + size_t(my_qh[rp]) * size_t(q_strides[1])
                    + size_t(my_qr[rp]) * size_t(q_strides[2])
                    + size_t(lane_dim) * size_t(q_step));
                ld = qsa_dsplit4_load8<T>(q_lane, size_t(uint(step * 32) * q_step), q_step, q_vec);
            } else {
                QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) ld.e[e] = T(0);
            }
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {
                q_frag[step][(e >> 2) * 8 + rp * 4 + (e & 3)] = ld.e[e];
            }
        }
    }

    const device T* k_lane = k + (size_t(batch) * size_t(k_strides[0])
        + size_t(kv_head) * size_t(k_strides[1])
        + size_t(lane_dim) * size_t(k_step));
    const device T* v_lane = v + (size_t(batch) * size_t(v_strides[0])
        + size_t(kv_head) * size_t(v_strides[1])
        + size_t(lane_dim) * size_t(v_step));

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    const float score_scale_log2 = as_type<float>(uint(SCALE_LOG2_BITS));

    // Double-buffered ping-pong score exchange (16 KB): 1 barrier per 32-token tile.
    threadgroup float exchange[2 * 4 * EXCHANGE];
    int ping = 0;

    for (int tile = 0; tile <= n_tiles; ++tile) {
#if QSA_DSPLIT4_PAIR
        int tok = 0;
        uint rmask = 0u;
        if (tile < n_blk_tiles) {
            const int u_i = tile * 8 + int(lane >> 2);
            const int wi = int(lane & 3u);
            if (u_i < u_cnt) {
                const uint entry = u_entries[u_row_base + size_t(u_i)];
                const int t = int(entry >> 8u) * 4 + wi;
                if (t >= 0 && t < cap) {
                    tok = t;
                    rmask = entry & 3u;
                }
            }
        } else {
            const int t = base_tail + int(lane);
            if (int(lane) < 8 && t >= 0 && t < total_tokens && t < cap) {
                uint m = 0u;
                for (int qi = 0; qi < 2; ++qi) {
                    const int qr = r_base + qi;
                    if (qr < rows) {
                        const int qp = pos_start + qr;
                        const int ts = ((qp + 1) / 4) * 4;
                        if (t >= ts && t <= qp) m |= (1u << uint(qi));
                    }
                }
                if (m != 0u) {
                    tok = t;
                    rmask = m;
                }
            }
        }
        const uint any_m = uint(simd_vote::vote_t(simd_ballot(rmask != 0u)));
        if (any_m == 0u) continue;
        const int first_t = simd_shuffle(tok, ushort(metal::ctz(any_m)));
        const int safe_tok = (rmask != 0u) ? tok : first_t;
        const uint qm0 = uint(simd_vote::vote_t(simd_ballot((rmask & 1u) != 0u)));
        const uint qm1 = uint(simd_vote::vote_t(simd_ballot((rmask & 2u) != 0u)));
#else
        bool ok = false;
        int tok = 0;
        if (tile < n_sel_tiles) {
            const int bs = tile * 8 + int(lane >> 2);
            if (bs < k_len && bool(u_counts[ok_rb + size_t(bs) * ok_ks])) {
                const int bid = int(u_entries[id_rb + size_t(bs) * id_ks]);
                if (bid >= 0 && bid < comp_blk) {
                    const int t = bid * 4 + int(lane & 3u);
                    if (t < cap) {
                        ok = true;
                        tok = t;
                    }
                }
            }
        } else {
            const int t = tail_start + int(lane);
            if (int(lane) < tail_cnt && t >= 0 && t < total_tokens && t < cap) {
                ok = true;
                tok = t;
            }
        }
        const uint any_m = uint(simd_vote::vote_t(simd_ballot(ok)));
        if (any_m == 0u) continue;
        const int first_t = simd_shuffle(tok, ushort(metal::ctz(any_m)));
        const int safe_tok = ok ? tok : first_t;
        const uint qm0 = any_m;
        const uint qm1 = any_m;
#endif
        const uint tok0 = uint(simd_shuffle(safe_tok, ushort(sc.y)));
        const uint tok1 = uint(simd_shuffle(safe_tok, ushort(sc.y + 8)));
        const uint tok2 = uint(simd_shuffle(safe_tok, ushort(16 + sc.y)));
        const uint tok3 = uint(simd_shuffle(safe_tok, ushort(24 + sc.y)));
        const size_t k_at0 = size_t(tok0) * k_row;
        const size_t k_at1 = size_t(tok1) * k_row;
        const size_t k_at2 = size_t(tok2) * k_row;
        const size_t k_at3 = size_t(tok3) * k_row;
        const size_t v_at0 = size_t(tok0) * v_row;
        const size_t v_at1 = size_t(tok1) * v_row;
        const size_t v_at2 = size_t(tok2) * v_row;
        const size_t v_at3 = size_t(tok3) * v_row;

        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) qk_c[e] = 0.0f;
        QSA_DSPLIT4_UNROLL for (int step = 0; step < 2; ++step) {
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) qk_a[e] = q_frag[step][e];
            const size_t d_off = size_t(uint(step * 32) * k_step);
            const QSADsplit4Wide8<T> l0 = qsa_dsplit4_load8<T>(k_lane, k_at0 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l1 = qsa_dsplit4_load8<T>(k_lane, k_at1 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l2 = qsa_dsplit4_load8<T>(k_lane, k_at2 + d_off, k_step, k_vec);
            const QSADsplit4Wide8<T> l3 = qsa_dsplit4_load8<T>(k_lane, k_at3 + d_off, k_step, k_vec);
            QSA_DSPLIT4_UNROLL for (short e = 0; e < 8; ++e) {
                const short db = (e >> 2) * 16 + (e & 3);
                qk_b[db] = l0.e[e];
                qk_b[db + 4] = l1.e[e];
                qk_b[db + 8] = l2.e[e];
                qk_b[db + 12] = l3.e[e];
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        const int ex_base = ping * 4 * EXCHANGE;
        threadgroup float* mine = exchange + (ex_base + sg_d * EXCHANGE + int(lane) * 16);
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) mine[e] = qk_c[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float* p0 = exchange + (ex_base + 0 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p1 = exchange + (ex_base + 1 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p2 = exchange + (ex_base + 2 * EXCHANGE + int(lane) * 16);
        const threadgroup float* p3 = exchange + (ex_base + 3 * EXCHANGE + int(lane) * 16);
        float scores[16];
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) {
            scores[e] = (p0[e] + p1[e]) + (p2[e] + p3[e]);
        }
        ping ^= 1;

        float probs[16];
        float corr[2];
        QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const uint rtm = (rp == 0) ? qm0 : qm1;
            float tmax = -1.0e38f;
            QSA_DSPLIT4_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_DSPLIT4_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = nh * 8 + rp * 4 + col;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(col);
                    const bool ok_t = my_live[rp] && (((rtm >> bit) & 1u) != 0u);
                    const float sc_v = ok_t ? (scores[at] * score_scale_log2) : -1.0e38f;
                    probs[at] = sc_v;
                    tmax = metal::max(tmax, sc_v);
                }
            }
            tmax = metal::max(tmax, simd_shuffle_xor(tmax, ushort(1)));
            tmax = metal::max(tmax, simd_shuffle_xor(tmax, ushort(8)));
            const float nmax = metal::max(row_max[rp], tmax);
            const float c_v = (row_max[rp] > -1.0e37f) ? metal::exp2(row_max[rp] - nmax) : 0.0f;
            corr[rp] = (nmax == row_max[rp]) ? 1.0f : c_v;
            float tsum = 0.0f;
            QSA_DSPLIT4_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_DSPLIT4_UNROLL for (short col = 0; col < 4; ++col) {
                    const short at = nh * 8 + rp * 4 + col;
                    const float p = (probs[at] > -1.0e37f) ? metal::exp2(probs[at] - nmax) : 0.0f;
                    probs[at] = p;
                    tsum += p;
                }
            }
            tsum += simd_shuffle_xor(tsum, ushort(1));
            tsum += simd_shuffle_xor(tsum, ushort(8));
            row_max[rp] = nmax;
            row_sum[rp] = metal::fma(row_sum[rp], corr[rp], tsum);
        }

        if (simd_any(corr[0] != 1.0f || corr[1] != 1.0f)) {
            QSA_DSPLIT4_RESCALE(out_0)
            QSA_DSPLIT4_RESCALE(out_1)
        }
        QSA_DSPLIT4_UNROLL for (short e = 0; e < 16; ++e) pv_a[e] = half(probs[e]);
        QSA_DSPLIT4_PV_GROUP(0, out_0)
        QSA_DSPLIT4_PV_GROUP(1, out_1)
    }

    QSA_DSPLIT4_UNROLL for (short rp = 0; rp < 2; ++rp) {
        if (!my_live[rp]) continue;
        const float inv_s = (row_sum[rp] > 0.0f) ? (1.0f / row_sum[rp]) : 0.0f;
        const size_t ob =
            (((size_t(batch) * size_t(q_heads) + size_t(my_qh[rp])) * size_t(rows) + size_t(my_qr[rp]))
                * size_t(HEAD_DIM))
            + size_t(dh_base);
        {
            vec<OUT_T, 4> lo_v, hi_v;
            QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {
                lo_v[c] = OUT_T(out_0[rp * 4 + c] * inv_s);
                hi_v[c] = OUT_T(out_0[8 + rp * 4 + c] * inv_s);
            }
            device OUT_T* dst = out + ob + size_t(2 * int(sc.x));
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst) = lo_v;
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst + 4) = hi_v;
        }
        {
            vec<OUT_T, 4> lo_v, hi_v;
            QSA_DSPLIT4_UNROLL for (short c = 0; c < 4; ++c) {
                lo_v[c] = OUT_T(out_1[rp * 4 + c] * inv_s);
                hi_v[c] = OUT_T(out_1[8 + rp * 4 + c] * inv_s);
            }
            device OUT_T* dst = out + ob + size_t(32 + 2 * int(sc.x));
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst) = lo_v;
            *reinterpret_cast<device vec<OUT_T, 4>*>(dst + 4) = hi_v;
        }
    }

// END _DSPLIT4_SOURCE
