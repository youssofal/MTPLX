// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prefill_attention_nax.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int QK_STEPS = HALF_DIM / 32;
    constexpr int LANES = 32;
    constexpr int EXCHANGE = LANES * 16;
    constexpr int ROWS_PER_TG = TG_M * ROWS_PER_BLOCK;

    const uint thread_at = thread_position_in_threadgroup.x;
    const int simdgroup = int(thread_at >> 5);
    const int block = simdgroup >> 1;
    const int dim_half_owned = simdgroup & 1;
    const ushort lane = ushort(thread_at & 31u);
    const int half_base = dim_half_owned * HALF_DIM;
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int rows = int(params[0]);
    const int total_tokens = int(params[1]);
    const int shift = total_tokens - rows;
    const int tg_first_row = int(threadgroup_position_in_grid.x) * ROWS_PER_TG;
    const int block_first_row = tg_first_row + block * ROWS_PER_BLOCK;
    const int tg_last_row = metal::min(tg_first_row + ROWS_PER_TG, rows) - 1;
    const int tg_limit = shift + tg_last_row;
    const int tiles = tg_limit / 32 + 1;
    const short2 sc = qsa_nax_coord(lane);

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
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<PT, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<PT, T, float>();
    auto out_0 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_1 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_2 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    auto out_3 = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();
    QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
        out_0[elem] = 0.0f;
        out_1[elem] = 0.0f;
        out_2[elem] = 0.0f;
        out_3[elem] = 0.0f;
    }

    const uint q_step = uint(q_strides[3]);
    const uint k_step = uint(k_strides[3]);
    const uint v_step = uint(v_strides[3]);
    const uint k_row = uint(k_strides[2]);
    const uint v_row = uint(v_strides[2]);
    const int lane_dim = half_base + 2 * int(sc.x);
    const device T* k_lane = k + (size_t(kv_head) * size_t(k_strides[1]) +
        size_t(lane_dim) * size_t(k_strides[3]));
    const device T* v_lane = v + (size_t(kv_head) * size_t(v_strides[1]) +
        size_t(lane_dim) * size_t(v_strides[3]));

    // Fragment row m = sc.y + 8 * row_part is query row block_first_row + m / GQA
    // of query head kv_head * GQA + m % GQA; rows past ROWS_PER_BLOCK * GQA pad.
    int q_head_of[2];
    int q_row_of[2];
    int limit[2];
    bool live[2];
    QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        const int m = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        const int q_row = block_first_row + m / GQA;
        q_head_of[row_part] = kv_head * GQA + m % GQA;
        q_row_of[row_part] = q_row;
        live[row_part] = m < ROWS_PER_BLOCK * GQA && q_row < rows;
        limit[row_part] = shift + q_row;
    }

    T q_frag[QK_STEPS][16];
    QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            QSASplitWide8<T> loaded;
            if (live[row_part]) {
                const device T* q_lane = q + (size_t(q_head_of[row_part]) * size_t(q_strides[1]) +
                    size_t(q_row_of[row_part]) * size_t(q_strides[2]) +
                    size_t(lane_dim) * size_t(q_strides[3]));
                loaded = qsa_split_load8(q_lane, uint(step * 32) * q_step, q_step);
            } else {
                QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    loaded.e[elem] = T(0);
                }
            }
            QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
                q_frag[step][(elem >> 2) * 8 + row_part * 4 + (elem & 3)] =
                    loaded.e[elem];
            }
        }
    }

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    const float score_scale = scale[0];
    threadgroup float exchange[TG_M * 2 * EXCHANGE];

    for (int tile_index = 0; tile_index < tiles; ++tile_index) {
        const int tile_base = tile_index * 32;
        uint k_at[4];
        uint v_at[4];
        QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
            QSA_UNROLL for (short row_half = 0; row_half < 2; ++row_half) {
                int token = tile_base + int(n_half) * 16 + int(sc.y) +
                    int(row_half) * QSA_ELEM_ROWS_JUMP;
                if (token >= total_tokens) {
                    token = 0;
                }
                k_at[n_half * 2 + row_half] = uint(token) * k_row;
                v_at[n_half * 2 + row_half] = uint(token) * v_row;
            }
        }

        QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
            qk_c[elem] = 0.0f;
        }
        QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                qk_a[elem] = q_frag[step][elem];
            }
            QSA_UNROLL for (short part = 0; part < 4; ++part) {
                const QSASplitWide8<T> loaded = qsa_split_load8(
                    k_lane, k_at[part] + uint(step * 32) * k_step, k_step);
                QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
                    qk_b[(elem >> 2) * 16 + part * 4 + (elem & 3)] = loaded.e[elem];
                }
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        float scores[16];
        {
            threadgroup float* base = exchange + block * (2 * EXCHANGE);
            threadgroup float* mine = base + (dim_half_owned * EXCHANGE + int(lane) * 16);
            const threadgroup float* theirs =
                base + ((1 - dim_half_owned) * EXCHANGE + int(lane) * 16);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                mine[elem] = qk_c[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem] + theirs[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float probabilities[16];
        float correction[2];
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            float tile_max = -1.0e38f;
            QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_UNROLL for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = n_half * 8 + row_part * QSA_ELEM_COLS + col;
                    const int token = tile_base + int(n_half) * 16 + int(sc.x) + int(col);
                    const float score = live[row_part] && token <= limit[row_part]
                        ? scores[at] * score_scale
                        : -1.0e38f;
                    probabilities[at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            correction[row_part] = metal::exp(row_max[row_part] - new_max);
            float tile_sum = 0.0f;
            QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_UNROLL for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = n_half * 8 + row_part * QSA_ELEM_COLS + col;
                    const float score = probabilities[at];
                    const float probability = score > -1.0e37f
                        ? metal::exp(score - new_max)
                        : 0.0f;
                    probabilities[at] = probability;
                    tile_sum += probability;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = row_sum[row_part] * correction[row_part] + tile_sum;
        }

        if (simd_any(correction[0] != 1.0f || correction[1] != 1.0f)) {
            QSA_SPLIT_RESCALE(out_0)
            QSA_SPLIT_RESCALE(out_1)
            QSA_SPLIT_RESCALE(out_2)
            QSA_SPLIT_RESCALE(out_3)
        }

        PT p_high[16];
        PT p_low[16];
        QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
            const PT high = PT(probabilities[elem]);
            p_high[elem] = high;
            p_low[elem] = PT(probabilities[elem] - float(high));
        }
        QSA_SPLIT_PV_GROUP(0, out_0)
        QSA_SPLIT_PV_GROUP(1, out_1)
        QSA_SPLIT_PV_GROUP(2, out_2)
        QSA_SPLIT_PV_GROUP(3, out_3)
    }

    QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        if (!live[row_part]) continue;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head_of[row_part]) * size_t(rows) + size_t(q_row_of[row_part])) *
                HEAD_DIM + size_t(half_base);
        QSA_SPLIT_STORE(0, out_0)
        QSA_SPLIT_STORE(1, out_1)
        QSA_SPLIT_STORE(2, out_2)
        QSA_SPLIT_STORE(3, out_3)
    }

// END _SOURCE
