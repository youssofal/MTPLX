// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_indexer_prefill.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _MPP_SCORE_HEADER

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr uint QSA_SCORE_QUERY_TILE = 16;
constant constexpr uint QSA_SCORE_KEY_TILE = 32;
constant constexpr uint QSA_SCORE_QUERIES_PER_SIMDGROUP = 4;
constant constexpr uint QSA_SCORE_SIMDGROUPS = 4;
constant constexpr uint QSA_SCORE_THREADS = 128;

// Metal 4's 16x32x16 cooperative fragment maps each lane to two rows eight
// apart and four adjacent columns. This is the same proven map used by MLX's
// NAX tiles and mtplx/kernels/sdpa_nax_tile.py.
inline short2 qsa_score_nax_coord(ushort lane) {
    const short qid = short(lane >> 2);
    const short fragment_row =
        ((qid & 4) | ((short(lane) >> 1) & 3));
    const short fragment_col =
        ((qid & 2) | (short(lane) & 1)) * 4;
    return short2{fragment_col, fragment_row};
}

// END _MPP_SCORE_HEADER

// MARK: - _MPP_SCORE_SOURCE

    constexpr uint QSA_SCORE_HEADS = uint(HEADS);
    constexpr uint QSA_SCORE_HEAD_DIM = uint(HEAD_DIM);
    constexpr uint QSA_SCORE_HEAD_GROUPS = QSA_SCORE_HEADS / 4u;
    constexpr uint QSA_SCORE_K_FRAGMENTS = QSA_SCORE_HEAD_DIM / 16u;
    const float QSA_SCORE_SQRT_HEAD_DIM = metal::sqrt(float(QSA_SCORE_HEAD_DIM));

    const uint tid = thread_position_in_threadgroup.x;
    const uint simdgroup = tid >> 5;
    const ushort lane = ushort(tid & 31u);
    const uint rows = q_shape[1];
    const uint blocks = pooled_shape[1];
    const uint query_tiles = (rows + QSA_SCORE_QUERY_TILE - 1u) /
        QSA_SCORE_QUERY_TILE;
    const uint key_tiles = (blocks + QSA_SCORE_KEY_TILE - 1u) /
        QSA_SCORE_KEY_TILE;
    const uint key_tile_stride = threadgroups_per_grid.x;
    const uint query_tile_stride = threadgroups_per_grid.y;

    // Four simdgroups share one [32, HEAD_DIM] pooled-key tile (8 KiB at D=128,
    // 16 KiB at D=256 for fp16/bf16). Each key is fetched once per sixteen
    // output query rows and reused across every 4-head group.
    threadgroup InT pooled_tile[QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
    constexpr uint VECTORS_PER_KEY = QSA_SCORE_HEAD_DIM / 4u;
    constexpr uint TILE_VECTORS = QSA_SCORE_KEY_TILE * VECTORS_PER_KEY;

    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> matmul;
    auto left = matmul.get_left_input_cooperative_tensor<InT, InT, float>();
    auto right = matmul.get_right_input_cooperative_tensor<InT, InT, float>();
    // macOS 27 MPP SDK rejects address-space-qualified template operands
    // (issue #404); strip them like mlx's steel/gemm/nax.h does.
    auto accumulator = matmul.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>, float>();

    constexpr short ELEMENTS_PER_FRAGMENT = 8;
    constexpr short ELEMENT_COLUMNS = 4;
    constexpr short ELEMENT_ROW_JUMP = 8;
    const short2 coordinate = qsa_score_nax_coord(lane);

    for (uint query_tile = threadgroup_position_in_grid.y;
         query_tile < query_tiles;
         query_tile += query_tile_stride) {
        const uint query0 =
            query_tile * QSA_SCORE_QUERY_TILE +
            simdgroup * QSA_SCORE_QUERIES_PER_SIMDGROUP;
        for (uint key_tile = threadgroup_position_in_grid.x;
             key_tile < key_tiles;
             key_tile += key_tile_stride) {
            const uint block0 = key_tile * QSA_SCORE_KEY_TILE;
            for (uint item = tid; item < TILE_VECTORS; item += QSA_SCORE_THREADS) {
                const uint key_local = item / VECTORS_PER_KEY;
                const uint dim4 = item - key_local * VECTORS_PER_KEY;
                const uint block = block0 + key_local;
                vec<InT, 4> values = vec<InT, 4>(InT(0));
                if (block < blocks) {
                    const int64_t source =
                        int64_t(block) * pooled_strides[1] +
                        int64_t(dim4 * 4u) * pooled_strides[2];
                    // Source layout is intentionally not guessed on the host.  MLX
                    // injects the real strides for this invocation; scalar gathers
                    // also avoid imposing an unobservable vec4 base-alignment
                    // contract on sliced/as_strided views.  Contiguous lanes remain
                    // adjacent and can still be coalesced by the compiler/hardware.
                    for (uint elem = 0u; elem < 4u; ++elem) {
                        values[elem] = pooled[
                            source + int64_t(elem) * pooled_strides[2]];
                    }
                }
                const uint destination =
                    key_local * QSA_SCORE_HEAD_DIM + dim4 * 4u;
                for (uint elem = 0u; elem < 4u; ++elem) {
                    pooled_tile[destination + elem] = values[elem];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float group_acc[2][ELEMENT_COLUMNS];
            for (short key_half = 0; key_half < 2; ++key_half) {
                for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                    group_acc[key_half][elem] = 0.0f;
                }
            }

            // A's sixteen rows are head-major [h0:q0..q3, h1:q0..q3, ...] within each
            // 4-head group.  This layout makes lane^16 pair the h0/h2 carrier with
            // h1/h3 for the same query and output columns after the TensorOp completes.
            for (uint head_group = 0u; head_group < QSA_SCORE_HEAD_GROUPS; ++head_group) {
                for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                    accumulator[item] = 0.0f;
                }
                for (uint k_frag = 0u;
                     k_frag < QSA_SCORE_K_FRAGMENTS;
                     ++k_frag) {
                    for (short row_part = 0; row_part < 2; ++row_part) {
                        const uint matrix_row =
                            uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                        const uint head_local =
                            matrix_row / QSA_SCORE_QUERIES_PER_SIMDGROUP;
                        const uint head = head_group * 4u + head_local;
                        const uint query_local =
                            matrix_row - head_local * QSA_SCORE_QUERIES_PER_SIMDGROUP;
                        const uint query = query0 + query_local;
                        vec<InT, 4> values = vec<InT, 4>(InT(0));
                        if (query < rows) {
                            const int64_t source =
                                int64_t(query) * q_strides[1] +
                                int64_t(head) * q_strides[2] +
                                int64_t(k_frag * 16u + uint(coordinate.x)) *
                                    q_strides[3];
                            for (uint elem = 0u; elem < 4u; ++elem) {
                                values[elem] = q[
                                    source + int64_t(elem) * q_strides[3]];
                            }
                        }
                        for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                            left[row_part * ELEMENT_COLUMNS + elem] = values[elem];
                        }
                    }

                    for (short key_half = 0; key_half < 2; ++key_half) {
                        for (short row_part = 0; row_part < 2; ++row_part) {
                            const uint key_local = uint(
                                key_half * 16 + coordinate.y +
                                row_part * ELEMENT_ROW_JUMP);
                            const uint source =
                                key_local * QSA_SCORE_HEAD_DIM +
                                k_frag * 16u + uint(coordinate.x);
                            const threadgroup vec<InT, 4>* source4 =
                                reinterpret_cast<const threadgroup vec<InT, 4>*>(
                                    pooled_tile + source);
                            const vec<InT, 4> values = source4[0];
                            for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                                right[
                                    key_half * ELEMENTS_PER_FRAGMENT +
                                    row_part * ELEMENT_COLUMNS + elem] = values[elem];
                            }
                        }
                    }
                    matmul.run(left, right, accumulator);
                }

                // For a lane with bit 4 clear, row_part 0 carries h0 and row_part 1
                // carries h2. lane^16 carries h1 and h3 for exactly the same query and
                // four output columns. Apply ReLU before the strictly h0,h1,h2,h3-ordered
                // float32 sum, matching the eager expression's reduction contract.
                for (short key_half = 0; key_half < 2; ++key_half) {
                    for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                        const float head0_or_1 = metal::max(
                            accumulator[key_half * ELEMENTS_PER_FRAGMENT + elem], 0.0f);
                        const float head2_or_3 = metal::max(
                            accumulator[
                                key_half * ELEMENTS_PER_FRAGMENT +
                                ELEMENT_COLUMNS + elem],
                            0.0f);
                        const float paired_head1_or_0 =
                            simd_shuffle_xor(head0_or_1, ushort(16));
                        const float paired_head3_or_2 =
                            simd_shuffle_xor(head2_or_3, ushort(16));
                        if ((lane & 16u) == 0u) {
                            const float group_sum =
                                ((head0_or_1 + paired_head1_or_0) + head2_or_3) +
                                paired_head3_or_2;
                            group_acc[key_half][elem] += group_sum;
                        }
                    }
                }
            }

            if ((lane & 16u) == 0u) {
                for (short key_half = 0; key_half < 2; ++key_half) {
                    for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                        const uint query = query0 + uint(coordinate.y);
                        const uint block =
                            block0 + uint(key_half * 16 + coordinate.x + elem);
                        if (query < rows && block < blocks) {
                            const float head_sum = group_acc[key_half][elem];
                            scores[size_t(query) * size_t(blocks) + size_t(block)] =
                                head_sum / QSA_SCORE_SQRT_HEAD_DIM;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

// END _MPP_SCORE_SOURCE

// MARK: - _MPP_SCORE_REUSE_NT_HEADER

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define QSA_REUSE_HAS_NT 1
#endif
#endif

template <typename E>
inline vec<E, 4> qsa_reuse_load4(const device E* ptr, int64_t source, int64_t stride, bool unit_aligned) {
    if (unit_aligned) {
#if defined(QSA_REUSE_NT) && (QSA_REUSE_NT == 1) && defined(QSA_REUSE_HAS_NT)
        const uint2 raw = __builtin_nontemporal_load(reinterpret_cast<const device uint2*>(ptr + source));
        return as_type<vec<E, 4>>(raw);
#else
        return *reinterpret_cast<const device vec<E, 4>*>(ptr + source);
#endif
    }
    vec<E, 4> out;
    for (uint elem = 0u; elem < 4u; ++elem) {
        out[elem] = ptr[source + int64_t(elem) * stride];
    }
    return out;
}

// END _MPP_SCORE_REUSE_NT_HEADER

// MARK: - _MPP_SCORE_REUSE_SOURCE

    constexpr uint QSA_SCORE_HEADS = uint(HEADS);
    constexpr uint QSA_SCORE_HEAD_DIM = uint(HEAD_DIM);
    constexpr uint QSA_SCORE_K_FRAGMENTS = QSA_SCORE_HEAD_DIM / 16u;
    const float QSA_SCORE_SQRT_HEAD_DIM = metal::sqrt(float(QSA_SCORE_HEAD_DIM));

    const uint tid = thread_position_in_threadgroup.x;
    const uint simdgroup = tid >> 5;
    const ushort lane = ushort(tid & 31u);
    const uint rows = q_shape[1];
    const uint blocks = pooled_shape[1];
    constexpr uint QUERY_ROWS_PER_GROUP = QSA_REUSE_SIMDGROUPS * QSA_REUSE_QUERIES;
    const uint query_tiles = (rows + QUERY_ROWS_PER_GROUP - 1u) /
        QUERY_ROWS_PER_GROUP;
    const uint key_tiles = (blocks + QSA_SCORE_KEY_TILE - 1u) /
        QSA_SCORE_KEY_TILE;
    const uint key_groups = (key_tiles + QSA_REUSE_KEY_TILES - 1u) /
        QSA_REUSE_KEY_TILES;
    const uint key_group_stride = threadgroups_per_grid.x;
    const uint query_tile_stride = threadgroups_per_grid.y;

#if QSA_REUSE_DB
    // Double-buffered key tile (2 * 32 * 128 * 2 = 16 KiB) cuts barriers 2 -> 1 per step.
    threadgroup InT pooled_tile[2][QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
    uint tile_par = 0u;
#else
    threadgroup InT pooled_tile[QSA_SCORE_KEY_TILE * QSA_SCORE_HEAD_DIM];
#endif
    const bool q_unit_aligned = (q_strides[3] == 1) && ((q_strides[1] & 3) == 0)
        && ((q_strides[2] & 3) == 0) && ((reinterpret_cast<size_t>(q) & 7u) == 0u);
    const bool p_unit_aligned = (pooled_strides[2] == 1) && ((pooled_strides[1] & 3) == 0)
        && ((reinterpret_cast<size_t>(pooled) & 7u) == 0u);

    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, metal::execution_simdgroup> matmul;
    auto left = matmul.get_left_input_cooperative_tensor<InT, InT, float>();
    auto right = matmul.get_right_input_cooperative_tensor<InT, InT, float>();
    // macOS 27 MPP SDK rejects address-space-qualified template operands
    // (issue #404); strip them like mlx's steel/gemm/nax.h does.
    auto accumulator = matmul.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>, float>();

    constexpr short ELEMENTS_PER_FRAGMENT = 8;
    constexpr short ELEMENT_COLUMNS = 4;
    constexpr short ELEMENT_ROW_JUMP = 8;
    constexpr uint VECTORS_PER_KEY = QSA_SCORE_HEAD_DIM / 4u;
    constexpr uint TILE_VECTORS = QSA_SCORE_KEY_TILE * VECTORS_PER_KEY;
    constexpr uint THREADS = QSA_REUSE_SIMDGROUPS * 32u;
    const short2 coordinate = qsa_score_nax_coord(lane);

    for (uint query_tile = threadgroup_position_in_grid.y;
         query_tile < query_tiles;
         query_tile += query_tile_stride) {
        const uint query0 =
            query_tile * QUERY_ROWS_PER_GROUP +
            simdgroup * QSA_REUSE_QUERIES;

        // This lane's share of the simdgroup's 16 queries for each head and K
        // step, read once per query_tile: the values the tile kernel loads for
        // the same (query, head, dims) into its left fragment.
        InT q_regs[QSA_SCORE_HEADS][QSA_SCORE_K_FRAGMENTS][2 * ELEMENT_COLUMNS];
        for (uint head = 0u; head < QSA_SCORE_HEADS; ++head) {
            for (uint k_frag = 0u; k_frag < QSA_SCORE_K_FRAGMENTS; ++k_frag) {
                for (short row_part = 0; row_part < 2; ++row_part) {
                    const uint query = query0 +
                        uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                    vec<InT, 4> values = vec<InT, 4>(InT(0));
                    if (query < rows) {
                        const int64_t source =
                            int64_t(query) * q_strides[1] +
                            int64_t(head) * q_strides[2] +
                            int64_t(k_frag * 16u + uint(coordinate.x)) *
                                q_strides[3];
                        if (q_unit_aligned) {
                            values = *reinterpret_cast<const device vec<InT, 4>*>(q + source);
                        } else {
                            for (uint elem = 0u; elem < 4u; ++elem) {
                                values[elem] = q[
                                    source + int64_t(elem) * q_strides[3]];
                            }
                        }
                    }
                    for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                        q_regs[head][k_frag][row_part * ELEMENT_COLUMNS + elem] =
                            values[elem];
                    }
                }
            }
        }

        for (uint key_group = threadgroup_position_in_grid.x;
             key_group < key_groups;
             key_group += key_group_stride) {
            for (uint step = 0u; step < QSA_REUSE_KEY_TILES; ++step) {
                const uint key_tile = key_group * QSA_REUSE_KEY_TILES + step;
                if (key_tile >= key_tiles) {
                    break;  // the same for every thread of the threadgroup
                }
                const uint block0 = key_tile * QSA_SCORE_KEY_TILE;
#if QSA_REUSE_DB
                threadgroup InT* cur_tile = pooled_tile[tile_par];
#else
                threadgroup InT* cur_tile = pooled_tile;
#endif
                for (uint item = tid; item < TILE_VECTORS; item += THREADS) {
                    const uint key_local = item / VECTORS_PER_KEY;
                    const uint dim4 = item - key_local * VECTORS_PER_KEY;
                    const uint block = block0 + key_local;
                    vec<InT, 4> values = vec<InT, 4>(InT(0));
                    if (block < blocks) {
                        const int64_t source =
                            int64_t(block) * pooled_strides[1] +
                            int64_t(dim4 * 4u) * pooled_strides[2];
                        values = qsa_reuse_load4(pooled, source, pooled_strides[2], p_unit_aligned);
                    }
                    const uint destination =
                        key_local * QSA_SCORE_HEAD_DIM + dim4 * 4u;
                    *reinterpret_cast<threadgroup vec<InT, 4>*>(cur_tile + destination) = values;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // ReLU of each head's product, added h0, h1, h2, h3 in that order:
                // the tile kernel's epilogue sum, element for element.
                float head_sum[2 * ELEMENTS_PER_FRAGMENT];
                for (uint head = 0u; head < QSA_SCORE_HEADS; ++head) {
                    for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                        accumulator[item] = 0.0f;
                    }
                    for (uint k_frag = 0u;
                         k_frag < QSA_SCORE_K_FRAGMENTS;
                         ++k_frag) {
                        for (short item = 0; item < 2 * ELEMENT_COLUMNS; ++item) {
                            left[item] = q_regs[head][k_frag][item];
                        }
                        for (short key_half = 0; key_half < 2; ++key_half) {
                            for (short row_part = 0; row_part < 2; ++row_part) {
                                const uint key_local = uint(
                                    key_half * 16 + coordinate.y +
                                    row_part * ELEMENT_ROW_JUMP);
                                const uint source =
                                    key_local * QSA_SCORE_HEAD_DIM +
                                    k_frag * 16u + uint(coordinate.x);
                                const threadgroup vec<InT, 4>* source4 =
                                    reinterpret_cast<const threadgroup vec<InT, 4>*>(
                                        cur_tile + source);
                                const vec<InT, 4> values = source4[0];
                                for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                                    right[
                                        key_half * ELEMENTS_PER_FRAGMENT +
                                        row_part * ELEMENT_COLUMNS + elem] = values[elem];
                                }
                            }
                        }
                        matmul.run(left, right, accumulator);
                    }
                    for (short item = 0; item < 2 * ELEMENTS_PER_FRAGMENT; ++item) {
                        const float relu = metal::max(accumulator[item], 0.0f);
                        head_sum[item] = head == 0u ? relu : head_sum[item] + relu;
                    }
                }
                for (short key_half = 0; key_half < 2; ++key_half) {
                    for (short row_part = 0; row_part < 2; ++row_part) {
                        const uint query = query0 +
                            uint(coordinate.y + row_part * ELEMENT_ROW_JUMP);
                        for (short elem = 0; elem < ELEMENT_COLUMNS; ++elem) {
                            const uint block =
                                block0 + uint(key_half * 16 + coordinate.x + elem);
                            if (query < rows && block < blocks) {
                                scores[size_t(query) * size_t(blocks) + size_t(block)] = head_sum[
                                    key_half * ELEMENTS_PER_FRAGMENT +
                                    row_part * ELEMENT_COLUMNS + elem] /
                                    QSA_SCORE_SQRT_HEAD_DIM;
                            }
                        }
                    }
                }
#if QSA_REUSE_DB
                tile_par ^= 1u;
#else
                threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
            }
        }
    }

// END _MPP_SCORE_REUSE_SOURCE

// MARK: - _prefill_topk_kernel.source

        const uint row = threadgroup_position_in_grid.x;
        const uint lane = thread_position_in_threadgroup.x;
        const int qpos = pos_start[0] + int(row);
        const int total = total_tokens[0];
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS)
            : 0u;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);
        const size_t score_base = (size_t)row * BACKING_BLOCKS;

        threadgroup float exchange_scores[WIDTH];
        threadgroup uint exchange_indices[WIDTH];
        threadgroup uchar exchange_valid[WIDTH];
        threadgroup atomic_uint radix_histogram[RADIX_BINS];
        threadgroup ulong final_candidate_keys[FINAL_CANDIDATES];
        threadgroup atomic_uint selected_count;
        threadgroup atomic_uint final_candidate_count;
        threadgroup uint final_candidate_total;
        threadgroup ulong radix_prefix;
        threadgroup uint radix_rank;
        threadgroup uint radix_done;
        threadgroup uint radix_final_shift;
        threadgroup uint radix_next_pass;
        threadgroup ulong threshold_key;

        // Find a <=2048-item bucket containing the Kth-largest strict
        // (adjusted-float, block-id) key. Six high-to-low radix digits cover
        // all 64 bits as 11/11/11/11/11/9. Usually the first 11-bit pass is
        // already selective enough; unlike the decode selector, prefill never
        // performs eight unconditional full-row byte scans.
        if (lane == 0) {
            radix_prefix = 0ul;
            radix_rank = k_eff > 0 ? k_eff - 1 : 0;
            radix_done = k_eff > 0 ? 0u : 1u;
            radix_final_shift = 0u;
            radix_next_pass = 0u;
            threshold_key = 0xfffffffffffffffful;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k_eff > 0) {
            for (uint pass = 0; pass < RADIX_PASSES; ++pass) {
                if (radix_done == 0u) {
                    for (uint bin = lane; bin < RADIX_BINS; bin += WIDTH) {
                        atomic_store_explicit(
                            &radix_histogram[bin], 0u, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint shift = qsa_prefill_radix_shift(pass);
                    const uint bits = qsa_prefill_radix_bits(pass);
                    const uint digit_mask = (1u << bits) - 1u;
                    const ulong prefix = radix_prefix;
                    for (uint block = lane; block < valid_count; block += WIDTH) {
                        const float adjusted =
                            scores[score_base + block] - float(block) * 1.0e-12f;
                        const ulong key = qsa_composite_key(adjusted, block);
                        const bool prefix_matches = pass == 0
                            ? true
                            : (key >> (shift + bits)) == prefix;
                        if (prefix_matches) {
                            const uint digit = uint((key >> shift) & digit_mask);
                            atomic_fetch_add_explicit(
                                &radix_histogram[digit], 1u,
                                memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    if (lane == 0) {
                        uint rank = radix_rank;
                        uint chosen = 0;
                        uint chosen_count = 0;
                        const int max_digit = int(digit_mask);
                        for (int digit = max_digit; digit >= 0; --digit) {
                            const uint count = atomic_load_explicit(
                                &radix_histogram[uint(digit)],
                                memory_order_relaxed);
                            if (rank < count) {
                                chosen = uint(digit);
                                chosen_count = count;
                                break;
                            }
                            rank -= count;
                        }
                        radix_prefix = (radix_prefix << bits) | ulong(chosen);
                        radix_rank = rank;
                        radix_final_shift = shift;
                        radix_next_pass = pass + 1u;
                        if (chosen_count <= FINAL_CANDIDATES) {
                            radix_done = 1u;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                // All lanes observe radix_done uniformly before the next pass.
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Collect only the final threshold bucket. The adaptive descent
            // guarantees that its cardinality is at most FINAL_CANDIDATES.
            if (lane == 0) {
                atomic_store_explicit(
                    &final_candidate_count, 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const ulong final_prefix = radix_prefix;
            const uint final_shift = radix_final_shift;
            for (uint block = lane; block < valid_count; block += WIDTH) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                const ulong key = qsa_composite_key(adjusted, block);
                if ((key >> final_shift) == final_prefix) {
                    const uint slot = atomic_fetch_add_explicit(
                        &final_candidate_count, 1u, memory_order_relaxed);
                    if (slot < FINAL_CANDIDATES) {
                        final_candidate_keys[slot] = key;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lane == 0) {
                final_candidate_total = atomic_load_explicit(
                    &final_candidate_count, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Adaptive prefill selector: use insertion for the common small-row
            // regime and radix work for the long-row regime, chosen directly
            // from the actual threshold-bucket cardinality: insertion
            // is capped at 64 candidates (at most 4096 key comparisons), while
            // a larger bucket finishes the remaining 64-bit radix digits over
            // at most 2048 resident keys. This avoids both an O(2048^2) tail
            // and a padded 2048-key bitonic network's 66 barriers.
            const uint candidate_count = final_candidate_total;
            if (candidate_count <= INSERTION_CANDIDATES) {
                // Composite keys are strict because block_id occupies their
                // low 32 bits, so exactly one candidate has this rank.
                for (uint item = lane; item < candidate_count; item += WIDTH) {
                    const ulong key = final_candidate_keys[item];
                    uint greater_rank = 0u;
                    for (uint other = 0u; other < candidate_count; ++other) {
                        greater_rank +=
                            final_candidate_keys[other] > key ? 1u : 0u;
                    }
                    if (greater_rank == radix_rank) {
                        threshold_key = key;
                    }
                }
            } else {
                // The first phase has already consumed [0, radix_next_pass)
                // and all resident candidates share radix_prefix. Complete
                // every remaining digit using the same 2048-bin histogram,
                // but scan only the bounded candidate array, never the full
                // score row. After pass 5, radix_prefix is the exact unique
                // 64-bit threshold key.
                const uint first_refine_pass = radix_next_pass;
                for (uint pass = 0u; pass < RADIX_PASSES; ++pass) {
                    if (pass >= first_refine_pass) {
                        for (uint bin = lane; bin < RADIX_BINS; bin += WIDTH) {
                            atomic_store_explicit(
                                &radix_histogram[bin], 0u,
                                memory_order_relaxed);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const uint shift = qsa_prefill_radix_shift(pass);
                        const uint bits = qsa_prefill_radix_bits(pass);
                        const uint digit_mask = (1u << bits) - 1u;
                        const ulong prefix = radix_prefix;
                        for (uint item = lane;
                             item < candidate_count;
                             item += WIDTH) {
                            const ulong key = final_candidate_keys[item];
                            if ((key >> (shift + bits)) == prefix) {
                                const uint digit =
                                    uint((key >> shift) & digit_mask);
                                atomic_fetch_add_explicit(
                                    &radix_histogram[digit], 1u,
                                    memory_order_relaxed);
                            }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        if (lane == 0) {
                            uint rank = radix_rank;
                            uint chosen = 0u;
                            const int max_digit = int(digit_mask);
                            for (int digit = max_digit; digit >= 0; --digit) {
                                const uint count = atomic_load_explicit(
                                    &radix_histogram[uint(digit)],
                                    memory_order_relaxed);
                                if (rank < count) {
                                    chosen = uint(digit);
                                    break;
                                }
                                rank -= count;
                            }
                            radix_prefix =
                                (radix_prefix << bits) | ulong(chosen);
                            radix_rank = rank;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (lane == 0) {
                    threshold_key = radix_prefix;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compact the exact winners. Atomic arrival order is canonicalized by
        // the same bitonic output network as the decode-oriented selector.
        exchange_scores[lane] = -INFINITY;
        exchange_indices[lane] = 0xffffffffu;
        exchange_valid[lane] = 0;
        if (lane == 0) {
            atomic_store_explicit(&selected_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k_eff > 0) {
            const ulong threshold = threshold_key;
            for (uint block = lane; block < valid_count; block += WIDTH) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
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
        
// END _prefill_topk_kernel.source

// MARK: - _SIMD_TOPK_SOURCE

        const uint lane = uint(thread_index_in_simdgroup);
        const uint row = threadgroup_position_in_grid.x;
        const int qpos = pos_start[0] + int(row);
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS)
            : 0u;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);
        const size_t score_base = (size_t)row * BACKING_BLOCKS;
        const size_t out_base = (size_t)row * TOP_K;

        const uint seg_len = (valid_count + LANES - 1u) / LANES;
        const uint seg_start = metal::min(lane * seg_len, valid_count);
        const uint seg_end = metal::min(seg_start + seg_len, valid_count);

        // The keys that still share the threshold's resolved bits, once at
        // most CANDIDATES of the row do.
        threadgroup uint candidates[CANDIDATES];

        uint threshold = 0u;
        uint first_winning_tie = 0u;
        uint ties_before = 0u;
        uint slot = seg_start;
        const bool selective = k_eff > 0u && k_eff < valid_count;
        // Of this lane's keys: how many are above the threshold's resolved
        // bits, and how many share them.  Once all 32 bits are resolved these
        // are the lane's keys greater than, and equal to, the K-th largest.
        uint local_greater = 0u;
        uint local_ties = 0u;
        uint rank = 0u;               // rank 0 = the largest key that shares
        uint resolved = 0u;           // high bits fixed so far
        uint shared = 0u;             // keys of the whole row that share them
        if (selective) {
            rank = k_eff - 1u;
            for (uint pass = 0u; pass < DIGIT_PASSES; ++pass) {
                const uint bits_left = 32u - resolved;
                const uint bits = metal::min(DIGIT_BITS, bits_left);
                const uint shift = bits_left - bits;
                const uint digit_mask = (1u << bits) - 1u;
                uint4 counts[DIGIT_VECS];
                for (uint v = 0u; v < DIGIT_VECS; ++v) {
                    counts[v] = uint4(0u);
                }
                for (uint block = seg_start; block < seg_end; ++block) {
                    const float adjusted =
                        scores[score_base + block] - float(block) * 1.0e-12f;
                    const uint key = qsa_float_order_key(adjusted);
                    const bool match = resolved == 0u
                        || (key >> bits_left) == (threshold >> bits_left);
                    const uint4 digit = uint4(match
                        ? ((key >> shift) & digit_mask) : 0xffffu);
                    counts[0] += uint4(digit == uint4(0u, 1u, 2u, 3u));
                    counts[1] += uint4(digit == uint4(4u, 5u, 6u, 7u));
                    counts[2] += uint4(digit == uint4(8u, 9u, 10u, 11u));
                    counts[3] += uint4(digit == uint4(12u, 13u, 14u, 15u));
                }
                uint chosen = 0u;
                bool found = false;
                for (int v = int(DIGIT_VECS) - 1; v >= 0; --v) {
                    const uint4 total = simd_sum(counts[v]);
                    for (int e = 3; e >= 0; --e) {
                        const uint count = total[e];
                        if (!found) {
                            if (rank < count) {
                                chosen = uint(v) * 4u + uint(e);
                                shared = count;
                                found = true;
                            } else {
                                rank -= count;
                            }
                        }
                    }
                }
                uint above = 0u;
                uint same = 0u;
                for (uint v = 0u; v < DIGIT_VECS; ++v) {
                    for (uint e = 0u; e < 4u; ++e) {
                        const uint digit = v * 4u + e;
                        above += digit > chosen ? counts[v][e] : 0u;
                        same = digit == chosen ? counts[v][e] : same;
                    }
                }
                local_greater += above;
                local_ties = same;
                threshold |= chosen << shift;
                resolved += bits;
                if (shared <= CANDIDATES) {
                    break;
                }
            }
        }
        // Few enough keys share the resolved bits: gather them, and find the
        // K-th largest among them instead of reading the row once per digit
        // that is left.  The lanes hand their keys over in threadgroup
        // memory; `shared` is the same in every lane, so they all take this
        // path together.
        const bool gather = selective && resolved < 32u;
        uint gather_base = 0u;
        if (gather) {
            gather_base = simd_prefix_exclusive_sum(local_ties);
            const uint bits_left = 32u - resolved;
            uint held = 0u;
            for (uint block = seg_start; block < seg_end; ++block) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                const uint key = qsa_float_order_key(adjusted);
                // The lanes' counts add up to `shared`, so the bound on the
                // slot never bites; it keeps a write inside the array.
                if ((key >> bits_left) == (threshold >> bits_left)
                    && gather_base + held < CANDIDATES) {
                    candidates[gather_base + held] = key;
                    held += 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gather) {
            // The K-th largest key is the candidate that exactly `rank` of
            // the candidates exceed, equal keys counted with it.
            const uint mine = lane < shared ? candidates[lane] : 0u;
            uint above = 0u;
            uint same = 0u;
            for (uint other = 0u; other < shared; ++other) {
                const uint key = candidates[other];
                above += key > mine ? 1u : 0u;
                same += key == mine ? 1u : 0u;
            }
            const bool kth = lane < shared && above <= rank && rank < above + same;
            threshold = simd_or(kth ? mine : 0u);
            uint mine_greater = 0u;
            uint mine_ties = 0u;
            for (uint index = 0u; index < local_ties; ++index) {
                const uint key = candidates[gather_base + index];
                mine_greater += key > threshold ? 1u : 0u;
                mine_ties += key == threshold ? 1u : 0u;
            }
            local_greater += mine_greater;
            local_ties = mine_ties;
        }
        if (selective) {
            // threshold is the K-th largest 32-bit key.  Ties at it are
            // broken by block id (the larger id ranks higher): the winners
            // among them are the LAST `need` in ascending block order.
            const uint greater = simd_sum(local_greater);
            const uint ties = simd_sum(local_ties);
            const uint need = k_eff - greater;
            first_winning_tie = ties - need;
            ties_before = simd_prefix_exclusive_sum(local_ties);
            const uint my_ties_end = ties_before + local_ties;
            const uint my_first = metal::max(first_winning_tie, ties_before);
            const uint my_tie_winners = my_ties_end > my_first ? my_ties_end - my_first : 0u;
            slot = simd_prefix_exclusive_sum(local_greater + my_tie_winners);
        }
        if (k_eff > 0u) {
            uint tie_index = ties_before;
            for (uint block = seg_start; block < seg_end; ++block) {
                const float adjusted =
                    scores[score_base + block] - float(block) * 1.0e-12f;
                bool wins = true;
                if (selective) {
                    const uint key = qsa_float_order_key(adjusted);
                    wins = key > threshold;
                    if (key == threshold) {
                        wins = tie_index >= first_winning_tie;
                        tie_index += 1u;
                    }
                }
                if (wins && slot < TOP_K) {
                    block_ids[out_base + slot] = int(block);
                    block_valid[out_base + slot] = true;
                    adjusted_scores[out_base + slot] = adjusted;
                    slot += 1u;
                }
            }
        }
        for (uint empty = k_eff + lane; empty < TOP_K; empty += LANES) {
            block_ids[out_base + empty] = 0;
            block_valid[out_base + empty] = false;
            adjusted_scores[out_base + empty] = -INFINITY;
        }

// END _SIMD_TOPK_SOURCE

// MARK: - _KEPT_TOPK_SOURCE

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = tid & 31u;
        const uint simd = tid >> 5;
        const uint row = threadgroup_position_in_grid.x;
        const int qpos = pos_start[0] + int(row);
        const int logical_value = logical_blocks[0];
        const uint logical = logical_value > 0
            ? metal::min(uint(logical_value), BACKING_BLOCKS) : 0u;
        const int complete_value = (qpos + 1) / int(RATIO);
        const uint complete = complete_value > 0 ? uint(complete_value) : 0u;
        const uint valid_count = metal::min(logical, complete);
        const uint k_eff = metal::min(TOP_K, valid_count);
        const size_t score_base = (size_t)row * BACKING_BLOCKS;
        const size_t out_base = (size_t)row * TOP_K;

        threadgroup atomic_uint bitmap[BITMAP_WORDS];
        threadgroup uint4 simd_counts[SIMDGROUPS * 4u];
        threadgroup uint simd_totals[SIMDGROUPS];
        threadgroup atomic_uint saturated;
        threadgroup ulong found_key;

        if (k_eff == valid_count) {
            // Every visible block wins: slot = block, ascending.
            for (uint slot = tid; slot < TOP_K; slot += THREADS) {
                const bool ok = slot < valid_count;
                block_ids[out_base + slot] = ok ? int(slot) : 0;
                block_valid[out_base + slot] = ok;
                adjusted_scores[out_base + slot] = ok
                    ? scores[score_base + slot] - float(slot) * 1.0e-12f
                    : -INFINITY;
            }
            return;
        }

        // 1. The one read of the row: every thread keeps the LOCAL largest
        //    composite keys (the adjusted score's order key above the block id)
        //    of the blocks it reads, in registers, largest first.
        ulong top[LOCAL];
        for (uint i = 0u; i < LOCAL; ++i) {
            top[i] = 0ul;
        }
        uint block = tid;
        for (; block + 3u * THREADS < valid_count; block += 4u * THREADS) {
            float values[4];
            for (uint u = 0u; u < 4u; ++u) {
                values[u] = scores[score_base + block + u * THREADS];
            }
            for (uint u = 0u; u < 4u; ++u) {
                const uint b = block + u * THREADS;
                const ulong key = qsa_composite_key(values[u] - float(b) * 1.0e-12f, b);
                if (key > top[LOCAL - 1u]) {
                    top[LOCAL - 1u] = key;
                    for (uint i = LOCAL - 1u; i > 0u; --i) {
                        if (top[i] > top[i - 1u]) {
                            const ulong t = top[i - 1u];
                            top[i - 1u] = top[i];
                            top[i] = t;
                        }
                    }
                }
            }
        }
        for (; block < valid_count; block += THREADS) {
            const ulong key = qsa_composite_key(
                scores[score_base + block] - float(block) * 1.0e-12f, block);
            if (key > top[LOCAL - 1u]) {
                top[LOCAL - 1u] = key;
                for (uint i = LOCAL - 1u; i > 0u; --i) {
                    if (top[i] > top[i - 1u]) {
                        const ulong t = top[i - 1u];
                        top[i - 1u] = top[i];
                        top[i] = t;
                    }
                }
            }
        }
        if (tid == 0u) {
            atomic_store_explicit(&saturated, 0u, memory_order_relaxed);
        }

        // 2. The k_eff-th largest of the kept keys, four bits a step: sixteen
        //    register counters a thread (one-hot vector adds), simd sums, one
        //    exchange of the simdgroups' counts through threadgroup memory. It
        //    stops as soon as one kept key carries the resolved bits.
        ulong prefix = 0ul;
        uint rank = k_eff - 1u;
        uint resolved = 0u;
        bool unique = false;
        while (resolved < 64u) {
            const uint shift = 60u - resolved;
            const ulong high_mask = resolved == 0u ? 0ul : (~0ul << (64u - resolved));
            uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u), c3 = uint4(0u);
            for (uint i = 0u; i < LOCAL; ++i) {
                const ulong key = top[i];
                const uint d = (key & high_mask) == prefix
                    ? uint((key >> shift) & 0xful) : 0xffffu;
                c0 += uint4(d == uint4(0u, 1u, 2u, 3u));
                c1 += uint4(d == uint4(4u, 5u, 6u, 7u));
                c2 += uint4(d == uint4(8u, 9u, 10u, 11u));
                c3 += uint4(d == uint4(12u, 13u, 14u, 15u));
            }
            c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2); c3 = simd_sum(c3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                simd_counts[simd * 4u + 0u] = c0;
                simd_counts[simd * 4u + 1u] = c1;
                simd_counts[simd * 4u + 2u] = c2;
                simd_counts[simd * 4u + 3u] = c3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint4 totals[4] = {uint4(0u), uint4(0u), uint4(0u), uint4(0u)};
            for (uint s = 0u; s < SIMDGROUPS; ++s) {
                for (uint v = 0u; v < 4u; ++v) {
                    totals[v] += simd_counts[s * 4u + v];
                }
            }
            uint chosen = 0u;
            uint count = 0u;
            bool found = false;
            for (int v = 3; v >= 0; --v) {
                for (int e = 3; e >= 0; --e) {
                    const uint n = totals[v][e];
                    if (!found) {
                        if (rank < n) {
                            chosen = uint(v) * 4u + uint(e);
                            count = n;
                            found = true;
                        } else {
                            rank -= n;
                        }
                    }
                }
            }
            prefix |= ulong(chosen) << shift;
            resolved += 4u;
            if (count == 1u) {
                unique = true;
                break;
            }
        }
        if (unique) {
            const ulong mask = resolved >= 64u ? ~0ul : (~0ul << (64u - resolved));
            for (uint i = 0u; i < LOCAL; ++i) {
                if ((top[i] & mask) == prefix) {
                    found_key = top[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const ulong kept_kth = unique ? found_key : prefix;

        // 3. The row holds at least k_eff keys at or above kept_kth (the kept
        //    ones), and the kept keys are every such key of the row unless some
        //    thread kept LOCAL keys that are all at or above it: that thread may
        //    have dropped one.
        if (top[LOCAL - 1u] >= kept_kth) {
            atomic_fetch_add_explicit(&saturated, 1u, memory_order_relaxed);
        }
        const uint words = (valid_count + 31u) >> 5;
        for (uint w = tid; w < words; w += THREADS) {
            atomic_store_explicit(&bitmap[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool kept_all = atomic_load_explicit(&saturated, memory_order_relaxed) == 0u;

        ulong threshold = kept_kth;
        if (!kept_all) {
            // Rare: the exact k_eff-th largest composite key of the whole row,
            // four bits a read, the same counters over every key of the row.
            ulong full = 0ul;
            uint full_rank = k_eff - 1u;
            for (uint done = 0u; done < 64u; done += 4u) {
                const uint shift = 60u - done;
                const ulong high_mask = done == 0u ? 0ul : (~0ul << (64u - done));
                uint4 c0 = uint4(0u), c1 = uint4(0u), c2 = uint4(0u), c3 = uint4(0u);
                for (uint b = tid; b < valid_count; b += THREADS) {
                    const ulong key = qsa_composite_key(
                        scores[score_base + b] - float(b) * 1.0e-12f, b);
                    const uint d = (key & high_mask) == full
                        ? uint((key >> shift) & 0xful) : 0xffffu;
                    c0 += uint4(d == uint4(0u, 1u, 2u, 3u));
                    c1 += uint4(d == uint4(4u, 5u, 6u, 7u));
                    c2 += uint4(d == uint4(8u, 9u, 10u, 11u));
                    c3 += uint4(d == uint4(12u, 13u, 14u, 15u));
                }
                c0 = simd_sum(c0); c1 = simd_sum(c1); c2 = simd_sum(c2); c3 = simd_sum(c3);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    simd_counts[simd * 4u + 0u] = c0;
                    simd_counts[simd * 4u + 1u] = c1;
                    simd_counts[simd * 4u + 2u] = c2;
                    simd_counts[simd * 4u + 3u] = c3;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint4 totals[4] = {uint4(0u), uint4(0u), uint4(0u), uint4(0u)};
                for (uint s = 0u; s < SIMDGROUPS; ++s) {
                    for (uint v = 0u; v < 4u; ++v) {
                        totals[v] += simd_counts[s * 4u + v];
                    }
                }
                uint chosen = 0u;
                bool found = false;
                for (int v = 3; v >= 0; --v) {
                    for (int e = 3; e >= 0; --e) {
                        const uint n = totals[v][e];
                        if (!found) {
                            if (full_rank < n) {
                                chosen = uint(v) * 4u + uint(e);
                                found = true;
                            } else {
                                full_rank -= n;
                            }
                        }
                    }
                }
                full |= ulong(chosen) << shift;
            }
            threshold = full;
        }

        // 4. The winners are the keys at or above the threshold (exactly k_eff:
        //    composite keys are unique), set as bits of a block bitmap; a
        //    winner's slot is the number of winners below its block, so the row
        //    is written in ascending block order.
        if (kept_all) {
            for (uint i = 0u; i < LOCAL; ++i) {
                const ulong key = top[i];
                if (key >= threshold) {
                    const uint b = uint(key & 0xfffffffful);
                    atomic_fetch_or_explicit(
                        &bitmap[b >> 5], 1u << (b & 31u), memory_order_relaxed);
                }
            }
        } else {
            for (uint b = tid; b < valid_count; b += THREADS) {
                const ulong key = qsa_composite_key(
                    scores[score_base + b] - float(b) * 1.0e-12f, b);
                if (key >= threshold) {
                    atomic_fetch_or_explicit(
                        &bitmap[b >> 5], 1u << (b & 31u), memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint per = (words + THREADS - 1u) / THREADS;
        const uint w0 = metal::min(tid * per, words);
        const uint w1 = metal::min(w0 + per, words);
        uint mine = 0u;
        for (uint w = w0; w < w1; ++w) {
            mine += popcount(atomic_load_explicit(&bitmap[w], memory_order_relaxed));
        }
        const uint within = simd_prefix_exclusive_sum(mine);
        const uint simd_total = simd_sum(mine);
        if (lane == 0u) {
            simd_totals[simd] = simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint slot = within;
        for (uint s = 0u; s < simd; ++s) {
            slot += simd_totals[s];
        }
        for (uint w = w0; w < w1; ++w) {
            uint bits = atomic_load_explicit(&bitmap[w], memory_order_relaxed);
            while (bits != 0u) {
                const uint b = (w << 5) + ctz(bits);
                bits &= bits - 1u;
                block_ids[out_base + slot] = int(b);
                block_valid[out_base + slot] = true;
                adjusted_scores[out_base + slot] =
                    scores[score_base + b] - float(b) * 1.0e-12f;
                slot += 1u;
            }
        }
        for (uint s = k_eff + tid; s < TOP_K; s += THREADS) {
            block_ids[out_base + s] = 0;
            block_valid[out_base + s] = false;
            adjusted_scores[out_base + s] = -INFINITY;
        }

// END _KEPT_TOPK_SOURCE
