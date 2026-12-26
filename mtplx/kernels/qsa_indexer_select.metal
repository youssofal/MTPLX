// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_indexer_select.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

// Total order for the block/dense output network: selected blocks by
// ascending id, followed by invalid/padded lanes.
inline bool qsa_index_before(
    uint a_index, bool a_valid, uint b_index, bool b_valid) {
    if (a_valid != b_valid) {
        return a_valid;
    }
    return a_index < b_index;
}

// MLX's Metal ArgPartition currently delegates to its stable ascending merge
// sort.  The v2.10 rows-gather lane consumes the final K indices directly, so
// its selected valid blocks appear in ascending adjusted-score order.  Equal
// values preserve input order, which is ascending block id.  Keep invalid
// lanes after valid lanes inside the network; the epilogue places the exact
// number of selected masked fillers before the winners.
inline bool qsa_row_score_before(
    float a_score,
    uint a_index,
    bool a_valid,
    float b_score,
    uint b_index,
    bool b_valid) {
    if (a_valid != b_valid) {
        return a_valid;
    }
    if (!a_valid) {
        return a_index < b_index;
    }
    bool a_nan = metal::isnan(a_score);
    bool b_nan = metal::isnan(b_score);
    if (a_nan || b_nan) {
        if (a_nan != b_nan) {
            return !a_nan;
        }
        return a_index < b_index;
    }
    if (a_score < b_score) {
        return true;
    }
    if (b_score < a_score) {
        return false;
    }
    return a_index < b_index;
}

// Monotonic IEEE-754 mapping: numerically larger finite floats produce larger
// unsigned keys. Appending the block id makes the 64-bit key unique and mirrors
// v2.10's stable ascending GPU sort followed by a final-K slice: if the
// 1e-12 adjustment itself rounds away, the later/higher id wins the cutoff.
inline uint qsa_float_order_key(float value) {
    if (metal::isnan(value)) {
        return 0xffffffffu;
    }
    const uint bits = (value == 0.0f) ? 0u : as_type<uint>(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

inline float qsa_order_key_to_float(uint key) {
    if (key == 0xffffffffu) {
        return NAN;
    }
    const uint bits = (key & 0x80000000u) != 0 ? (key ^ 0x80000000u) : ~key;
    return as_type<float>(bits);
}

inline ulong qsa_composite_key(float adjusted_score, uint block_id) {
    return (ulong(qsa_float_order_key(adjusted_score)) << 32) |
           ulong(block_id);
}

// MLX's NAX float32 GEMM path truncates each operand to a 10-bit mantissa
// before fp32 accumulation, but the legacy GEMV route remains full fp32.
// A uniform runtime mask mirrors that eager-matmul contract without adding a
// query-row or logical-history specialization to the Python kernel cache.
inline float qsa_mlx_gemm_operand(float value, uint operand_mask) {
    return as_type<float>(as_type<uint>(value) & operand_mask);
}

// END _HEADER

// MARK: - _epilogue

        // First establish the visible incomplete tail (and clear both skipped
        // blocks and capacity beyond runtime T) in O(T/WIDTH) work per lane.
        for (int token = int(lane); token < int(OUTPUT_TOKENS); token += WIDTH) {
            const bool in_tail = token >= int(complete * RATIO);
            const bool causal = token < total && token <= qpos;
            dense_mask[(size_t)row * OUTPUT_TOKENS + token] =
                in_tail && causal;
        }
        threadgroup_barrier(mem_flags::mem_device);

        // Then mark each selected complete block. Sorted selected lanes own
        // disjoint blocks, so these writes cannot race with one another.
        if (lane < TOP_K && my_valid) {
            const uint token0 = my_index * RATIO;
            for (uint within = 0; within < RATIO; ++within) {
                const uint token = token0 + within;
                if (token < OUTPUT_TOKENS && int(token) < total &&
                    int(token) <= qpos) {
                    dense_mask[(size_t)row * OUTPUT_TOKENS + token] = true;
                }
            }
        }
        
// END _epilogue

// MARK: - _epilogue.2

        exchange_indices[lane] = my_index;
        exchange_valid[lane] = my_valid ? 1 : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        constexpr uint BLOCK_TOKEN_SLOTS = TOP_K * RATIO;
        constexpr uint ROW_TOKEN_SLOTS = BLOCK_TOKEN_SLOTS + RATIO;
        const size_t out_base = (size_t)row * ROW_TOKEN_SLOTS;
        for (uint slot = lane; slot < ROW_TOKEN_SLOTS; slot += WIDTH) {
            int token = 0;
            bool ok = false;
            if (slot < BLOCK_TOKEN_SLOTS) {
                const uint block_slot = slot / RATIO;
                const uint in_block = slot % RATIO;
                // The eager GPU argpartition is a full stable ascending sort,
                // sliced to its final min(K, logical) entries.  When a row
                // sees fewer than K complete blocks, selected -inf fillers
                // therefore precede the finite winners.  If logical<K, the
                // Python path appends the remaining padding after them.
                const uint selected_slots = metal::min(TOP_K, logical);
                const uint invalid_prefix = selected_slots - k_eff;
                const bool winner_slot =
                    block_slot >= invalid_prefix &&
                    block_slot < invalid_prefix + k_eff;
                const uint winner = block_slot >= invalid_prefix
                    ? block_slot - invalid_prefix
                    : 0u;
                ok = winner_slot && exchange_valid[winner] != 0;
                if (ok) {
                    token = int(exchange_indices[winner] * RATIO + in_block);
                }
            } else {
                const uint in_tail = slot - BLOCK_TOKEN_SLOTS;
                token = int(complete * RATIO + in_tail);
                ok = token <= qpos;
            }
            token_ids[out_base + slot] = ok ? token : 0;
            token_valid[out_base + slot] = ok;
        }
        
// END _epilogue.2

// MARK: - _selector_kernel.source

        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_position_in_threadgroup.x;
        const int qpos = pos_start[0] + int(row);
        const int total = total_tokens[0];
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS)
            : 0u;
        // Mirror Matmul::eval_gpu's check_transpose + batch-collapse route.
        // A non-f32 astype materializes contiguous storage. For an existing
        // f32 view, check_transpose preserves recognized row/transposed
        // layouts and copies anything else. A copied operand is contiguous;
        // a copied broadcast B, however, no longer has a zero S-batch stride
        // and prevents folding S into M. When folding does not happen, M is
        // HEADS. MLX sends min(M,N)==1 to full-fp32 GEMV before NAX/TF32.
        const bool q_is_vector = HEADS == 1u;
        const bool q_kept_untransposed = Q_INPUT_IS_FLOAT32 &&
            q_strides[3] == 1u &&
            (!q_is_vector || q_strides[2] == HEAD_DIM);
        const bool q_kept_transposed = Q_INPUT_IS_FLOAT32 &&
            !q_kept_untransposed && q_strides[2] == 1u &&
            (!q_is_vector || q_strides[3] == HEADS);
        const bool q_copied =
            !Q_INPUT_IS_FLOAT32 ||
            (!q_kept_untransposed && !q_kept_transposed);
        const bool q_batch_contiguous = q_copied ||
            (q_kept_untransposed && q_strides[2] == HEAD_DIM &&
             q_strides[1] == size_t(HEADS) * HEAD_DIM);

        // pooled:[1,N,D] is swapped to B:[1,1,D,N]. For N>1 its two
        // recognized matrix layouts correspond to either original stride
        // being one. Otherwise check_transpose copies the broadcast view.
        const bool pooled_kept = !POOLED_INPUT_IS_FLOAT32 ||
            pooled_strides[1] == 1u || pooled_strides[2] == 1u;
        const bool collapse_s_into_m = q_shape[1] > 1u &&
            !q_kept_transposed && q_batch_contiguous && pooled_kept;
        const bool effective_m_gt_one =
            HEADS > 1u || collapse_s_into_m;
        const bool use_tf32_operands = ENABLE_TF32 &&
            effective_m_gt_one && logical > 1u;
        const uint gemm_operand_mask =
            use_tf32_operands ? 0xffffe000u : 0xffffffffu;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);

        threadgroup float exchange_scores[WIDTH];
        threadgroup uint exchange_indices[WIDTH];
        threadgroup uchar exchange_valid[WIDTH];
        threadgroup atomic_uint radix_histogram[RADIX_BINS];
        threadgroup atomic_uint selected_count;
        threadgroup ulong radix_prefix;
        threadgroup uint radix_rank;
        threadgroup ulong threshold_key;

        // Score every visible complete block once. The scratch output keeps
        // those fp32 adjusted scores available to all eight radix passes
        // without recomputing HEADS*HEAD_DIM dot products. Only the visible
        // prefix is written/read; backing capacity does not tax an early row.
        const size_t scratch_base = (size_t)row * BACKING_BLOCKS;
        for (uint block = lane; block < valid_count; block += WIDTH) {
            float score_sum = 0.0f;
            for (uint head = 0; head < HEADS; ++head) {
                float dot = 0.0f;
                const size_t q_base =
                    (size_t)row * q_strides[1] +
                    (size_t)head * q_strides[2];
                const size_t pooled_base =
                    (size_t)block * pooled_strides[1];
                for (uint dim = 0; dim < HEAD_DIM; ++dim) {
                    const float q_value = qsa_mlx_gemm_operand(
                        float(q[q_base + (size_t)dim * q_strides[3]]),
                        gemm_operand_mask);
                    const float k_value = qsa_mlx_gemm_operand(
                        float(pooled[
                            pooled_base + (size_t)dim * pooled_strides[2]]),
                        gemm_operand_mask);
                    dot += q_value * k_value;
                }
                score_sum += metal::max(dot, 0.0f);
            }
            const float score = score_sum / SQRT_HEAD_DIM;
            const float adjusted = score - float(block) * 1.0e-12f;
            score_scratch[scratch_base + block] = adjusted;
        }
        threadgroup_barrier(
            mem_flags::mem_threadgroup | mem_flags::mem_device);

        // Select the Kth largest strict composite key a byte at a time. Each
        // pass scans only candidates matching the already-selected high-byte
        // prefix. The rank is relative to that prefix bucket.
        const uint k_eff = metal::min(TOP_K, valid_count);
        if (lane == 0) {
            radix_prefix = 0ul;
            radix_rank = k_eff > 0 ? k_eff - 1 : 0;
            threshold_key = 0xfffffffffffffffful;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_eff > 0) {
            for (uint pass = 0; pass < 8; ++pass) {
                if (lane < RADIX_BINS) {
                    atomic_store_explicit(
                        &radix_histogram[lane], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint shift = 56u - pass * 8u;
                const ulong prefix = radix_prefix;
                for (uint block = lane; block < valid_count; block += WIDTH) {
                    const float adjusted = score_scratch[scratch_base + block];
                    const ulong key = qsa_composite_key(adjusted, block);
                    bool prefix_matches = true;
                    if (pass > 0) {
                        prefix_matches = (key >> (shift + 8u)) == prefix;
                    }
                    if (prefix_matches) {
                        const uint digit = uint((key >> shift) & 0xfful);
                        atomic_fetch_add_explicit(
                            &radix_histogram[digit], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (lane < 32u) {
                    const uint base_d = lane * 8u;
                    uint local_c[8];
                    uint s = 0u;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint c = atomic_load_explicit(
                            &radix_histogram[base_d + i], memory_order_relaxed);
                        local_c[i] = c;
                        s += c;
                    }
                    const uint tot = simd_sum(s);
                    const uint inc = simd_prefix_inclusive_sum(s);
                    const uint above = tot - inc;
                    const uint rem = radix_rank + 1u;
                    if (above < rem && rem <= above + s) {
                        uint acc_d = above;
                        for (int i = 7; i >= 0; --i) {
                            const uint c = local_c[i];
                            if (acc_d + c >= rem) {
                                radix_prefix = (radix_prefix << 8) | ulong(base_d + uint(i));
                                radix_rank = rem - acc_d - 1u;
                                break;
                            }
                            acc_d += c;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (lane == 0) {
                threshold_key = radix_prefix;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compact the exact winners into WIDTH-sized threadgroup storage. The
        // atomic arrival order is irrelevant: the following bitonic network
        // establishes the mode's deterministic output order.
        exchange_scores[lane] = -INFINITY;
        exchange_indices[lane] = 0xffffffffu;
        exchange_valid[lane] = 0;
        if (lane == 0) {
            atomic_store_explicit(
                &selected_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_eff > 0) {
            const ulong threshold = threshold_key;
            for (uint block = lane; block < valid_count; block += WIDTH) {
                const float adjusted = score_scratch[scratch_base + block];
                if (qsa_composite_key(adjusted, block) >= threshold) {
                    const uint slot = atomic_fetch_add_explicit(
                        &selected_count, 1u, memory_order_relaxed);
                    if (slot < TOP_K) {
                        exchange_scores[slot] = adjusted;
                        exchange_indices[slot] = block;
                        exchange_valid[slot] = 1;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint my_index = exchange_indices[lane];
        bool my_valid = exchange_valid[lane] != 0;
        float my_score = exchange_scores[lane];
        for (uint sequence = 2; sequence <= WIDTH; sequence <<= 1) {
            for (uint stride = sequence >> 1; stride > 0; stride >>= 1) {
                exchange_scores[lane] = my_score;
                exchange_indices[lane] = my_index;
                exchange_valid[lane] = my_valid ? 1 : 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint partner = lane ^ stride;
                const float other_score = exchange_scores[partner];
                const uint other_index = exchange_indices[partner];
                const bool other_valid = exchange_valid[partner] != 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const bool is_lower = (lane & stride) == 0;
                const float a_score = is_lower ? my_score : other_score;
                const uint a_index = is_lower ? my_index : other_index;
                const bool a_valid = is_lower ? my_valid : other_valid;
                const float b_score = is_lower ? other_score : my_score;
                const uint b_index = is_lower ? other_index : my_index;
                const bool b_valid = is_lower ? other_valid : my_valid;

                const bool lower_wants_before = (lane & sequence) == 0;
                const bool b_before_a = ROW_TOKEN_MODE
                    ? qsa_row_score_before(
                        b_score, b_index, b_valid,
                        a_score, a_index, a_valid)
                    : qsa_index_before(
                        b_index, b_valid, a_index, a_valid);
                const bool a_before_b = ROW_TOKEN_MODE
                    ? qsa_row_score_before(
                        a_score, a_index, a_valid,
                        b_score, b_index, b_valid)
                    : qsa_index_before(
                        a_index, a_valid, b_index, b_valid);
                const bool swap = lower_wants_before ? b_before_a : a_before_b;
                if (swap) {
                    my_score = is_lower ? b_score : a_score;
                    my_index = is_lower ? b_index : a_index;
                    my_valid = is_lower ? b_valid : a_valid;
                }
            }
        }
    
// END _selector_kernel.source

// MARK: - _reg_selector_kernel.source

        const uint row = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const int qpos = pos_start[0] + int(row);
        const int total = total_tokens[0];
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS)
            : 0u;

        const bool q_is_vector = HEADS == 1u;
        const bool q_kept_untransposed = Q_INPUT_IS_FLOAT32 &&
            q_strides[3] == 1u &&
            (!q_is_vector || q_strides[2] == HEAD_DIM);
        const bool q_kept_transposed = Q_INPUT_IS_FLOAT32 &&
            !q_kept_untransposed && q_strides[2] == 1u &&
            (!q_is_vector || q_strides[3] == HEADS);
        const bool q_copied =
            !Q_INPUT_IS_FLOAT32 ||
            (!q_kept_untransposed && !q_kept_transposed);
        const bool q_batch_contiguous = q_copied ||
            (q_kept_untransposed && q_strides[2] == HEAD_DIM &&
             q_strides[1] == size_t(HEADS) * HEAD_DIM);
        const bool pooled_kept = !POOLED_INPUT_IS_FLOAT32 ||
            pooled_strides[1] == 1u || pooled_strides[2] == 1u;
        const bool collapse_s_into_m = q_shape[1] > 1u &&
            !q_kept_transposed && q_batch_contiguous && pooled_kept;
        const bool effective_m_gt_one = HEADS > 1u || collapse_s_into_m;
        const bool use_tf32_operands = ENABLE_TF32 && effective_m_gt_one && logical > 1u;
        const uint gemm_operand_mask = use_tf32_operands ? 0xffffe000u : 0xffffffffu;

        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);

#if QSA_REG_STAGE_IQ
        threadgroup float tg_iq[HEADS * HEAD_DIM];
        for (uint idx = tid; idx < HEADS * HEAD_DIM; idx += TG_SIZE) {
            const uint h = idx / HEAD_DIM;
            const uint d = idx - h * HEAD_DIM;
            const size_t q_off = size_t(row) * q_strides[1] + size_t(h) * q_strides[2] + size_t(d) * q_strides[3];
            tg_iq[idx] = qsa_mlx_gemm_operand(float(q[q_off]), gemm_operand_mask);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

        // Single-pass inline FP32 scoring directly into register-held uint32 order keys.
        uint keys[PER];
        for (uint j = 0u; j < PER; ++j) {
            const uint block = j * TG_SIZE + tid;
            if (block >= valid_count) {
                keys[j] = 0u;
                continue;
            }
            float dots[HEADS];
            #pragma unroll
            for (uint h = 0u; h < HEADS; ++h) {
                dots[h] = 0.0f;
            }
            const size_t pooled_base = size_t(block) * pooled_strides[1];
            for (uint d = 0u; d < HEAD_DIM; ++d) {
                const float kv = qsa_mlx_gemm_operand(
                    float(pooled[pooled_base + size_t(d) * pooled_strides[2]]),
                    gemm_operand_mask);
                #pragma unroll
                for (uint h = 0u; h < HEADS; ++h) {
#if QSA_REG_STAGE_IQ
                    const float qv = tg_iq[h * HEAD_DIM + d];
#else
                    const float qv = qsa_mlx_gemm_operand(
                        float(q[size_t(row) * q_strides[1] + size_t(h) * q_strides[2] + size_t(d) * q_strides[3]]),
                        gemm_operand_mask);
#endif
                    dots[h] += qv * kv;
                }
            }
            float score_sum = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < HEADS; ++h) {
                score_sum += metal::max(dots[h], 0.0f);
            }
            const float adjusted = (score_sum / SQRT_HEAD_DIM) - float(block) * 1.0e-12f;
            keys[j] = qsa_float_order_key(adjusted);
        }

        threadgroup atomic_uint hist[256];
        threadgroup ushort sg_buf[PER * NUM_SG];
        threadgroup uint tg_prefix;
        threadgroup uint tg_rem;
        threadgroup uint tg_eq_total;
        threadgroup uint out_ids[TOP_K];
#if QSA_REG_BLOCKS_MODE
        threadgroup float out_scores[TOP_K];
#endif

        if (tid == 0u) {
            tg_prefix = 0u;
            tg_rem = k_eff;
            tg_eq_total = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_eff > 0u) {
            for (uint pass = 0u; pass < 4u; ++pass) {
                if (tid < 256u) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint shift = 24u - pass * 8u;
                const uint prefix = tg_prefix;
                for (uint j = 0u; j < PER; ++j) {
                    const uint blk = j * TG_SIZE + tid;
                    if (blk < valid_count) {
                        const uint k = keys[j];
                        if (pass == 0u || (k >> (shift + 8u)) == prefix) {
                            atomic_fetch_add_explicit(&hist[(k >> shift) & 0xffu], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg == 0u) {
                    const uint base_b = lane * 8u;
                    uint local_c[8];
                    uint s = 0u;
                    #pragma unroll
                    for (uint i = 0u; i < 8u; ++i) {
                        const uint c = atomic_load_explicit(&hist[base_b + i], memory_order_relaxed);
                        local_c[i] = c;
                        s += c;
                    }
                    const uint tot = simd_sum(s);
                    const uint inc = simd_prefix_inclusive_sum(s);
                    const uint above = tot - inc;
                    const uint rem = tg_rem;
                    if (above < rem && rem <= above + s) {
                        uint acc_b = above;
                        for (int i = 7; i >= 0; --i) {
                            const uint c = local_c[i];
                            if (acc_b + c >= rem) {
                                tg_prefix = (prefix << 8u) | (base_b + uint(i));
                                tg_rem = rem - acc_b;
                                break;
                            }
                            acc_b += c;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint threshold = tg_prefix;
            const uint eq_needed = tg_rem;
            constexpr uint N_SLOTS = PER * NUM_SG;

            for (uint j = 0u; j < PER; ++j) {
                const uint blk = j * TG_SIZE + tid;
                const bool is_eq = (blk < valid_count) && (keys[j] == threshold);
                const uint cnt = simd_sum(is_eq ? 1u : 0u);
                if (lane == 0u) {
                    sg_buf[j * NUM_SG + sg] = ushort(cnt);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                uint running = 0u;
                for (uint base = 0u; base < N_SLOTS; base += 32u) {
                    const uint idx = base + lane;
                    const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
                    const uint ex = simd_prefix_exclusive_sum(v);
                    if (idx < N_SLOTS) {
                        sg_buf[idx] = ushort(running + ex);
                    }
                    running += simd_sum(v);
                }
                if (lane == 0u) {
                    tg_eq_total = running;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint eq_total = tg_eq_total;
            const uint eq_skip = (eq_total > eq_needed) ? (eq_total - eq_needed) : 0u;
            ulong keep_mask = 0ul;
            for (uint j = 0u; j < PER; ++j) {
                const uint blk = j * TG_SIZE + tid;
                const bool ok = (blk < valid_count);
                const bool is_gt = ok && (keys[j] > threshold);
                const bool is_eq = ok && (keys[j] == threshold);
                const uint l_eq = simd_prefix_exclusive_sum(is_eq ? 1u : 0u);
                const uint g_eq = uint(sg_buf[j * NUM_SG + sg]) + l_eq;
                if (is_gt || (is_eq && g_eq >= eq_skip)) {
                    keep_mask |= (1ul << j);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0u; j < PER; ++j) {
                const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
                const uint cnt = simd_sum(kp ? 1u : 0u);
                if (lane == 0u) {
                    sg_buf[j * NUM_SG + sg] = ushort(cnt);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                uint running = 0u;
                for (uint base = 0u; base < N_SLOTS; base += 32u) {
                    const uint idx = base + lane;
                    const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
                    const uint ex = simd_prefix_exclusive_sum(v);
                    if (idx < N_SLOTS) {
                        sg_buf[idx] = ushort(running + ex);
                    }
                    running += simd_sum(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint j = 0u; j < PER; ++j) {
                const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
                const uint l_pos = simd_prefix_exclusive_sum(kp ? 1u : 0u);
                if (kp) {
                    const uint dst = uint(sg_buf[j * NUM_SG + sg]) + l_pos;
                    if (dst < TOP_K) {
                        out_ids[dst] = j * TG_SIZE + tid;
#if QSA_REG_BLOCKS_MODE
                        out_scores[dst] = qsa_order_key_to_float(keys[j]);
#endif
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

#if QSA_REG_BLOCKS_MODE
        for (uint c = tid; c < TOP_K; c += TG_SIZE) {
            const bool ok = (c < k_eff);
            const size_t at = size_t(row) * TOP_K + size_t(c);
            block_ids[at] = ok ? int(out_ids[c]) : 0;
            block_valid[at] = ok;
            adjusted_scores[at] = ok ? out_scores[c] : -INFINITY;
        }
#else
        for (int token = int(tid); token < int(OUTPUT_TOKENS); token += int(TG_SIZE)) {
            const bool in_tail = token >= int(complete * RATIO);
            const bool causal = token < total && token <= qpos;
            dense_mask[size_t(row) * OUTPUT_TOKENS + size_t(token)] = in_tail && causal;
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint c = tid; c < k_eff; c += TG_SIZE) {
            const uint token0 = out_ids[c] * RATIO;
            for (uint wi = 0u; wi < RATIO; ++wi) {
                const uint tok = token0 + wi;
                if (tok < OUTPUT_TOKENS && int(tok) < total && int(tok) <= qpos) {
                    dense_mask[size_t(row) * OUTPUT_TOKENS + size_t(tok)] = true;
                }
            }
        }
#endif
    
// END _reg_selector_kernel.source
