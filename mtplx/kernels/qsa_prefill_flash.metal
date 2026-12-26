// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_prefill_flash.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant constexpr short QSA_ELEMS_PER_FRAG = 8;
constant constexpr short QSA_ELEM_COLS = 4;
constant constexpr short QSA_ELEM_ROWS_JUMP = 8;

// NAX fragment lane -> (column, row) mapping used by sdpa_nax_tile.py and the
// proven M5/G17G MetalPerformancePrimitives 16x32x16 descriptor.
inline short2 qsa_nax_coord(ushort lane) {
    short quad = short(lane >> 2);
    short row = ((quad & 4) | ((short(lane) >> 1) & 3));
    short col = ((quad & 2) | (short(lane) & 1)) * 4;
    return short2{col, row};
}

// END _HEADER

// MARK: - _STAGED_SOURCE

    constexpr int M_ROWS = 16;
    constexpr int TOKENS_PER_TILE = 32;
    constexpr int TILE_BLOCKS = TOKENS_PER_TILE / BLOCK_TOKENS;
    constexpr int MAX_SELECTED_TILES =
        (TOP_K_BLOCKS + TILE_BLOCKS - 1) / TILE_BLOCKS;
    constexpr int D_FRAGS = HEAD_DIM / 16;
    constexpr int OUT_GROUPS = HEAD_DIM / 32;

    // MLX Steel's wide-load idiom: a byte aggregate aligned only to one T.
    // Unlike vec<T,4>, this remains defined for unit-stride views whose base
    // begins at an odd fp16/bf16 element offset.
    struct alignas(sizeof(T)) QSAReadVector8 {
        uchar bytes[sizeof(T) * 8];
    };

    const ushort lane = ushort(thread_index_in_simdgroup);
    const int work = int(threadgroup_position_in_grid.x);
    const int row = work / KV_HEADS;
    const int kv_head = work - row * KV_HEADS;
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos = pos_start + row;
    const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
    const int tail_start = complete_blocks * BLOCK_TOKENS;
    const int tail_count = query_pos + 1 - tail_start;
    // Find the highest selection slot that can actually contribute.  The
    // production selector emits a chronological valid prefix, but deriving
    // this from the slots themselves preserves the public kernel's existing
    // semantics for arbitrary validity holes as well.  Encoding slot+1 lets
    // zero mean "no selected tile" in the simd-wide max reduction.
    uint local_active_slots = 0u;
    for (uint block_slot = uint(lane);
         block_slot < uint(TOP_K_BLOCKS);
         block_slot += 32u) {
        const size_t id_at = size_t(row) * block_ids_strides[0] +
            size_t(block_slot) * block_ids_strides[1];
        const size_t valid_at = size_t(row) * block_valid_strides[0] +
            size_t(block_slot) * block_valid_strides[1];
        const int block_id = int(block_ids[id_at]);
        if (bool(block_valid[valid_at]) &&
            block_id >= 0 && block_id < complete_blocks) {
            local_active_slots = metal::max(local_active_slots, block_slot + 1u);
        }
    }
    const uint active_blocks = simd_max(local_active_slots);
    const int active_selected_tiles =
        (int(active_blocks) + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int active_tiles = active_selected_tiles + (tail_count > 0 ? 1 : 0);
    const short2 sc = qsa_nax_coord(lane);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
    auto ct_a = mm.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = mm.get_right_input_cooperative_tensor<T, T, float>();
    // macOS 27 MPP SDK gates get_destination_cooperative_tensor on
    // __is_tensor_type_v / __is_cooperative_tensor_type_v, which an
    // address-space-qualified decltype (thread ...) fails (issue #404).
    // Strip the qualifier, matching mlx's own steel/gemm/nax.h pattern.
    auto ct_c = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    // Exactly 32 * 256 * sizeof(T) == 16 KiB. The allocation first holds K
    // row-major and is then overwritten with V-transpose for the PV multiply.
    threadgroup T tg_tile[TOKENS_PER_TILE * HEAD_DIM];

    // Each lane carries two padded M rows. Four lanes share a logical row;
    // xor(1),xor(8) reduce the four score fragments for that row.
    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    float out_frag[OUT_GROUPS][2][QSA_ELEMS_PER_FRAG];
    for (int group = 0; group < OUT_GROUPS; ++group) {
        for (short row_part = 0; row_part < 2; ++row_part) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][row_part][elem] = 0.0f;
            }
        }
    }

    for (int tile_index = 0; tile_index < active_tiles; ++tile_index) {
        const bool tail_tile =
            tail_count > 0 && tile_index == active_selected_tiles;
        const int block_base = tile_index * TILE_BLOCKS;

        // Gather K into tg_tile[token,dim]. Metadata is deliberately recomputed
        // by the one simdgroup so the kernel owns only one 16 KiB TG allocation.
        for (int token_slot = 0; token_slot < TOKENS_PER_TILE; ++token_slot) {
            int token = 0;
            bool token_valid = false;
            if (tail_tile) {
                token = tail_start + token_slot;
                token_valid = token_slot < tail_count && token < total_tokens;
            } else {
                const int local_block = token_slot / BLOCK_TOKENS;
                const int within = token_slot - local_block * BLOCK_TOKENS;
                const int block_slot = block_base + local_block;
                if (block_slot < TOP_K_BLOCKS) {
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    token_valid = bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks;
                    token = token_valid ? block_id * BLOCK_TOKENS + within : 0;
                }
            }
            if (k_strides[3] == 1 && (HEAD_DIM % 256) == 0) {
                // Each lane exposes one compiler-visible 16-byte copy per
                // 256-wide stripe.
                for (int dim0 = int(lane) * 8; dim0 < HEAD_DIM; dim0 += 256) {
                    const int destination = token_slot * HEAD_DIM + dim0;
                    if (token_valid) {
                        const size_t k_at = size_t(kv_head) * k_strides[1] +
                            size_t(token) * k_strides[2] + size_t(dim0);
                        *reinterpret_cast<threadgroup QSAReadVector8*>(
                            &tg_tile[destination]) =
                            *reinterpret_cast<const device QSAReadVector8*>(&k[k_at]);
                    } else {
                        for (short elem = 0; elem < 8; ++elem) {
                            tg_tile[destination + int(elem)] = T(0);
                        }
                    }
                }
            } else {
                // Fail-correct for non-256-multiple head dims or strided views.
                for (int dim = int(lane); dim < HEAD_DIM; dim += 32) {
                    const size_t k_at = size_t(kv_head) * k_strides[1] +
                        size_t(token) * k_strides[2] +
                        size_t(dim) * k_strides[3];
                    tg_tile[token_slot * HEAD_DIM + dim] =
                        token_valid ? k[k_at] : T(0);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // QK: padded [16,256] x gathered [32,256]^T -> [16,32].
        for (short elem = 0; elem < 2 * QSA_ELEMS_PER_FRAG; ++elem) {
            ct_c[elem] = 0.0f;
        }
        for (int frag = 0; frag < D_FRAGS; ++frag) {
            for (short row_part = 0; row_part < 2; ++row_part) {
                const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
                if (m_row < GQA) {
                    const int q_head = kv_head * GQA + m_row;
                    const size_t q_base = size_t(q_head) * q_strides[1] +
                        size_t(row) * q_strides[2] +
                        size_t(frag * 16 + int(sc.x)) * q_strides[3];
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_a[row_part * QSA_ELEM_COLS + col] =
                            q[q_base + size_t(col) * q_strides[3]];
                    }
                } else {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_a[row_part * QSA_ELEM_COLS + col] = T(0);
                    }
                }
            }
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short row_half = 0; row_half < 2; ++row_half) {
                    const int token_slot = int(n_half) * 16 + int(sc.y) +
                        int(row_half) * QSA_ELEM_ROWS_JUMP;
                    const int tile_base = token_slot * HEAD_DIM +
                        frag * 16 + int(sc.x);
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_b[n_half * QSA_ELEMS_PER_FRAG +
                             row_half * QSA_ELEM_COLS + col] =
                            tg_tile[tile_base + int(col)];
                    }
                }
            }
            mm.run(ct_a, ct_b, ct_c);
        }

        // Mask, scale, and exponentiate the score fragment in registers.
        float probabilities[2][QSA_ELEMS_PER_FRAG];
        float correction[2];
        for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            const bool live_row = m_row < GQA;
            float tile_max = -1.0e38f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int token_slot = int(n_half) * 16 + int(sc.x) + int(col);
                    bool token_valid = false;
                    if (tail_tile) {
                        const int token = tail_start + token_slot;
                        token_valid = token_slot < tail_count && token < total_tokens;
                    } else {
                        const int local_block = token_slot / BLOCK_TOKENS;
                        const int block_slot = block_base + local_block;
                        if (block_slot < TOP_K_BLOCKS) {
                            const size_t id_at = size_t(row) * block_ids_strides[0] +
                                size_t(block_slot) * block_ids_strides[1];
                            const size_t valid_at = size_t(row) * block_valid_strides[0] +
                                size_t(block_slot) * block_valid_strides[1];
                            const int block_id = int(block_ids[id_at]);
                            token_valid = bool(block_valid[valid_at]) &&
                                block_id >= 0 && block_id < complete_blocks;
                        }
                    }
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = live_row && token_valid
                        ? ct_c[n_half * QSA_ELEMS_PER_FRAG + at] * scale[0]
                        : -1.0e38f;
                    probabilities[n_half][at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            correction[row_part] = metal::exp(row_max[row_part] - new_max);
            float tile_sum = 0.0f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = probabilities[n_half][at];
                    const float probability = score > -1.0e37f
                        ? metal::exp(score - new_max)
                        : 0.0f;
                    probabilities[n_half][at] = probability;
                    tile_sum += probability;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = row_sum[row_part] * correction[row_part] + tile_sum;
        }

        for (short row_part = 0; row_part < 2; ++row_part) {
            const float factor = correction[row_part];
            for (int group = 0; group < OUT_GROUPS; ++group) {
                for (short dim_half = 0; dim_half < 2; ++dim_half) {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        out_frag[group][dim_half]
                                [row_part * QSA_ELEM_COLS + col] *= factor;
                    }
                }
            }
        }

        // QK is finished: overwrite the same 16 KiB with V^T[dim,token].
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int token_slot = 0; token_slot < TOKENS_PER_TILE; ++token_slot) {
            int token = 0;
            bool token_valid = false;
            if (tail_tile) {
                token = tail_start + token_slot;
                token_valid = token_slot < tail_count && token < total_tokens;
            } else {
                const int local_block = token_slot / BLOCK_TOKENS;
                const int within = token_slot - local_block * BLOCK_TOKENS;
                const int block_slot = block_base + local_block;
                if (block_slot < TOP_K_BLOCKS) {
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    token_valid = bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks;
                    token = token_valid ? block_id * BLOCK_TOKENS + within : 0;
                }
            }
            if (v_strides[3] == 1 && (HEAD_DIM % 256) == 0) {
                for (int dim0 = int(lane) * 8; dim0 < HEAD_DIM; dim0 += 256) {
                    thread T v_lane[8];
                    if (token_valid) {
                        const size_t v_at = size_t(kv_head) * v_strides[1] +
                            size_t(token) * v_strides[2] + size_t(dim0);
                        *reinterpret_cast<thread QSAReadVector8*>(&v_lane[0]) =
                            *reinterpret_cast<const device QSAReadVector8*>(&v[v_at]);
                    } else {
                        for (short elem = 0; elem < 8; ++elem) {
                            v_lane[elem] = T(0);
                        }
                    }
                    for (short elem = 0; elem < 8; ++elem) {
                        tg_tile[(dim0 + int(elem)) * TOKENS_PER_TILE + token_slot] =
                            v_lane[elem];
                    }
                }
            } else {
                for (int dim = int(lane); dim < HEAD_DIM; dim += 32) {
                    const size_t v_at = size_t(kv_head) * v_strides[1] +
                        size_t(token) * v_strides[2] +
                        size_t(dim) * v_strides[3];
                    tg_tile[dim * TOKENS_PER_TILE + token_slot] =
                        token_valid ? v[v_at] : T(0);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // PV: [16,32] x [256,32]^T -> [16,256]. MPP consumes probabilities
        // in T, while accumulation and all persistent online state remain fp32.
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                ct_c[elem] = out_frag[group][0][elem];
                ct_c[QSA_ELEMS_PER_FRAG + elem] = out_frag[group][1][elem];
            }
            for (short token_half = 0; token_half < 2; ++token_half) {
                for (short row_part = 0; row_part < 2; ++row_part) {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        ct_a[row_part * QSA_ELEM_COLS + col] = T(
                            probabilities[token_half][row_part * QSA_ELEM_COLS + col]);
                    }
                }
                for (short dim_half = 0; dim_half < 2; ++dim_half) {
                    for (short row_half = 0; row_half < 2; ++row_half) {
                        const int dim = group * 32 + int(dim_half) * 16 +
                            int(sc.y) + int(row_half) * QSA_ELEM_ROWS_JUMP;
                        const int tile_base = dim * TOKENS_PER_TILE +
                            int(token_half) * 16 + int(sc.x);
                        for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                            ct_b[dim_half * QSA_ELEMS_PER_FRAG +
                                 row_half * QSA_ELEM_COLS + col] =
                                tg_tile[tile_base + int(col)];
                        }
                    }
                }
                mm.run(ct_a, ct_b, ct_c);
            }
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][0][elem] = ct_c[elem];
                out_frag[group][1][elem] = ct_c[QSA_ELEMS_PER_FRAG + elem];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize and store the twelve live rows into contiguous [1,24,S,256].
    for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        if (m_row >= GQA) continue;
        const int q_head = kv_head * GQA + m_row;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head) * size_t(params[2]) + size_t(row)) * HEAD_DIM;
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short dim_half = 0; dim_half < 2; ++dim_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int dim = group * 32 + int(dim_half) * 16 +
                        int(sc.x) + int(col);
                    out[out_base + size_t(dim)] = T(
                        out_frag[group][dim_half][row_part * QSA_ELEM_COLS + col] *
                        inv_sum);
                }
            }
        }
    }

// END _STAGED_SOURCE

// MARK: - _SOURCE

    constexpr int TOKENS_PER_TILE = 32;
    constexpr int TILE_BLOCKS = TOKENS_PER_TILE / BLOCK_TOKENS;
    constexpr int D_FRAGS = HEAD_DIM / 16;
    constexpr int OUT_GROUPS = HEAD_DIM / 32;

    const ushort lane = ushort(thread_index_in_simdgroup);
    const int work = int(threadgroup_position_in_grid.x);
    const int row = work / KV_HEADS;
    const int kv_head = work - row * KV_HEADS;
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos = pos_start + row;
    const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
    const int tail_start = complete_blocks * BLOCK_TOKENS;
    const int tail_count = query_pos + 1 - tail_start;

    uint local_active_slots = 0u;
    for (uint block_slot = uint(lane);
         block_slot < uint(TOP_K_BLOCKS);
         block_slot += 32u) {
        const size_t id_at = size_t(row) * block_ids_strides[0] +
            size_t(block_slot) * block_ids_strides[1];
        const size_t valid_at = size_t(row) * block_valid_strides[0] +
            size_t(block_slot) * block_valid_strides[1];
        const int block_id = int(block_ids[id_at]);
        if (bool(block_valid[valid_at]) &&
            block_id >= 0 && block_id < complete_blocks) {
            local_active_slots = metal::max(local_active_slots, block_slot + 1u);
        }
    }
    const uint active_blocks = simd_max(local_active_slots);
    const int active_selected_tiles =
        (int(active_blocks) + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int active_tiles = active_selected_tiles + (tail_count > 0 ? 1 : 0);
    const short2 sc = qsa_nax_coord(lane);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, metal::execution_simdgroup> mm_qk;
    auto qk_a = mm_qk.get_left_input_cooperative_tensor<T, T, float>();
    auto qk_b = mm_qk.get_right_input_cooperative_tensor<T, T, float>();
    auto qk_c = mm_qk.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(qk_a)>,
        metal::remove_addrspace_t<decltype(qk_b)>, float>();

    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_pv, metal::execution_simdgroup> mm_pv;
    auto pv_a = mm_pv.get_left_input_cooperative_tensor<T, T, float>();
    auto pv_b = mm_pv.get_right_input_cooperative_tensor<T, T, float>();
    auto pv_c = mm_pv.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pv_a)>,
        metal::remove_addrspace_t<decltype(pv_b)>, float>();

    // This lane's query fragments, read once: heads {sc.y, sc.y + 8} of the
    // KV group (rows 12..15 of the padded M=16 matrix are zero), dims
    // frag * 16 + sc.x .. + 3.
    T q_frag[D_FRAGS][QSA_ELEMS_PER_FRAG];
    for (int frag = 0; frag < D_FRAGS; ++frag) {
        for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            if (m_row < GQA) {
                const int q_head = kv_head * GQA + m_row;
                const size_t q_base = size_t(q_head) * q_strides[1] +
                    size_t(row) * q_strides[2] +
                    size_t(frag * 16 + int(sc.x)) * q_strides[3];
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    q_frag[frag][row_part * QSA_ELEM_COLS + col] =
                        q[q_base + size_t(col) * q_strides[3]];
                }
            } else {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    q_frag[frag][row_part * QSA_ELEM_COLS + col] = T(0);
                }
            }
        }
    }

    float row_max[2] = {-1.0e38f, -1.0e38f};
    float row_sum[2] = {0.0f, 0.0f};
    float out_frag[OUT_GROUPS][2][QSA_ELEMS_PER_FRAG];
    for (int group = 0; group < OUT_GROUPS; ++group) {
        for (short part = 0; part < 2; ++part) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][part][elem] = 0.0f;
            }
        }
    }

    const bool unit_stride = q_strides[3] == 1 && k_strides[3] == 1 &&
        v_strides[3] == 1;
    const size_t k_head_base = size_t(kv_head) * k_strides[1];
    const size_t v_head_base = size_t(kv_head) * v_strides[1];

    for (int tile_index = 0; tile_index < active_tiles; ++tile_index) {
        const bool tail_tile =
            tail_count > 0 && tile_index == active_selected_tiles;
        const int block_base = tile_index * TILE_BLOCKS;

        // First token of each of the tile's blocks, or -1.
        int block_token[TILE_BLOCKS];
        for (int local_block = 0; local_block < TILE_BLOCKS; ++local_block) {
            if (tail_tile) {
                block_token[local_block] = -1;
            } else {
                const int block_slot = block_base + local_block;
                if (block_slot < TOP_K_BLOCKS) {
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    const bool ok = bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks;
                    block_token[local_block] = ok ? block_id * BLOCK_TOKENS : -1;
                } else {
                    block_token[local_block] = -1;
                }
            }
        }

        // The four token rows this lane feeds to both multiplies:
        // slots n_half * 16 + sc.y + row_half * 8.
        int lane_token[4];
        for (short n_half = 0; n_half < 2; ++n_half) {
            for (short row_half = 0; row_half < 2; ++row_half) {
                const int token_slot = int(n_half) * 16 + int(sc.y) +
                    int(row_half) * QSA_ELEM_ROWS_JUMP;
                int token = -1;
                if (tail_tile) {
                    const int t = tail_start + token_slot;
                    token = (token_slot < tail_count && t < total_tokens) ? t : -1;
                } else {
                    const int first = block_token[token_slot / BLOCK_TOKENS];
                    token = first >= 0 ? first + (token_slot % BLOCK_TOKENS) : -1;
                }
                lane_token[n_half * 2 + row_half] = token;
            }
        }

        // QK: padded [16,256] x selected [32,256]^T -> [16,32], 16 dims a step.
        for (short elem = 0; elem < 2 * QSA_ELEMS_PER_FRAG; ++elem) {
            qk_c[elem] = 0.0f;
        }
        for (int frag = 0; frag < D_FRAGS; ++frag) {
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                qk_a[elem] = q_frag[frag][elem];
            }
            const size_t dim_at = size_t(frag * 16 + int(sc.x));
            for (short part = 0; part < 4; ++part) {
                const int token = lane_token[part];
                if (token >= 0) {
                    const size_t k_at = k_head_base +
                        size_t(token) * k_strides[2] + dim_at * k_strides[3];
                    if (unit_stride) {
                        for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                            qk_b[part * QSA_ELEM_COLS + col] = k[k_at + size_t(col)];
                        }
                    } else {
                        for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                            qk_b[part * QSA_ELEM_COLS + col] =
                                k[k_at + size_t(col) * k_strides[3]];
                        }
                    }
                } else {
                    for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                        qk_b[part * QSA_ELEM_COLS + col] = T(0);
                    }
                }
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        // Mask, scale and exponentiate this lane's score fragment.
        // Resolve validity per column so any BLOCK_TOKENS dividing 32
        // (including compress_ratio=2 where 4 adjacent columns span 2 blocks)
        // masks every token slot accurately.
        float probabilities[2][QSA_ELEMS_PER_FRAG];
        float correction[2];
        for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            const bool live_row = m_row < GQA;
            float tile_max = -1.0e38f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int token_slot = int(n_half) * 16 + int(sc.x) + int(col);
                    bool token_valid = false;
                    if (tail_tile) {
                        token_valid = token_slot < tail_count &&
                            tail_start + token_slot < total_tokens;
                    } else {
                        token_valid = block_token[token_slot / BLOCK_TOKENS] >= 0;
                    }
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = live_row && token_valid
                        ? qk_c[n_half * QSA_ELEMS_PER_FRAG + at] * scale[0]
                        : -1.0e38f;
                    probabilities[n_half][at] = score;
                    tile_max = metal::max(tile_max, score);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const float new_max = metal::max(row_max[row_part], tile_max);
            correction[row_part] = metal::exp(row_max[row_part] - new_max);
            float tile_sum = 0.0f;
            for (short n_half = 0; n_half < 2; ++n_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = row_part * QSA_ELEM_COLS + col;
                    const float score = probabilities[n_half][at];
                    const float probability = score > -1.0e37f
                        ? metal::exp(score - new_max)
                        : 0.0f;
                    probabilities[n_half][at] = probability;
                    tile_sum += probability;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            row_max[row_part] = new_max;
            row_sum[row_part] = row_sum[row_part] * correction[row_part] + tile_sum;
        }

        // PV: [16 heads,16 tokens] x [16 tokens,32 dims] -> [16 heads,32 dims],
        // V in its natural layout. The rescale of the running output rides
        // in the load of the destination.
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short row_part = 0; row_part < 2; ++row_part) {
                const float factor = correction[row_part];
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = row_part * QSA_ELEM_COLS + col;
                    pv_c[at] = out_frag[group][0][at] * factor;
                    pv_c[QSA_ELEMS_PER_FRAG + at] = out_frag[group][1][at] * factor;
                }
            }
            for (short token_half = 0; token_half < 2; ++token_half) {
                for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                    pv_a[elem] = T(probabilities[token_half][elem]);
                }
                for (short dim_half = 0; dim_half < 2; ++dim_half) {
                    const size_t dim_at = size_t(
                        group * 32 + int(dim_half) * 16 + int(sc.x));
                    for (short row_half = 0; row_half < 2; ++row_half) {
                        const int token = lane_token[token_half * 2 + row_half];
                        const short at = dim_half * QSA_ELEMS_PER_FRAG +
                            row_half * QSA_ELEM_COLS;
                        if (token >= 0) {
                            const size_t v_at = v_head_base +
                                size_t(token) * v_strides[2] + dim_at * v_strides[3];
                            if (unit_stride) {
                                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                                    pv_b[at + col] = v[v_at + size_t(col)];
                                }
                            } else {
                                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                                    pv_b[at + col] = v[v_at + size_t(col) * v_strides[3]];
                                }
                            }
                        } else {
                            for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                                pv_b[at + col] = T(0);
                            }
                        }
                    }
                }
                mm_pv.run(pv_a, pv_b, pv_c);
            }
            for (short elem = 0; elem < QSA_ELEMS_PER_FRAG; ++elem) {
                out_frag[group][0][elem] = pv_c[elem];
                out_frag[group][1][elem] = pv_c[QSA_ELEMS_PER_FRAG + elem];
            }
        }
    }

    for (short row_part = 0; row_part < 2; ++row_part) {
        const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        if (m_row >= GQA) continue;
        const int q_head = kv_head * GQA + m_row;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head) * size_t(params[2]) + size_t(row)) * HEAD_DIM;
        for (int group = 0; group < OUT_GROUPS; ++group) {
            for (short dim_half = 0; dim_half < 2; ++dim_half) {
                for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const int dim = group * 32 + int(dim_half) * 16 +
                        int(sc.x) + int(col);
                    out[out_base + size_t(dim)] = T(
                        out_frag[group][dim_half][row_part * QSA_ELEM_COLS + col] *
                        inv_sum);
                }
            }
        }
    }

// END _SOURCE

// MARK: - _SPLIT_HEADER

// Full unrolling keeps every small tile array in registers.
#define QSA_UNROLL _Pragma("clang loop unroll(full)")

// Eight contiguous elements of a row as two 8-byte loads when the row is unit
// stride (every address this kernel forms is a multiple of four elements from
// the array's first element), element by element through the stride otherwise.
template <typename E>
struct QSASplitWide8 {
    vec<E, 8> e;
};

template <typename E>
inline QSASplitWide8<E> qsa_split_load8(const device E* lane_base, uint at,
                                        uint stride) {
    QSASplitWide8<E> loaded;
    if (stride == 1u) {
        const vec<E, 4> low =
            *reinterpret_cast<const device vec<E, 4>*>(lane_base + at);
        const vec<E, 4> high =
            *reinterpret_cast<const device vec<E, 4>*>(lane_base + at + 4u);
        QSA_UNROLL for (short elem = 0; elem < 4; ++elem) {
            loaded.e[elem] = low[elem];
            loaded.e[4 + elem] = high[elem];
        }
        return loaded;
    }
    QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
        loaded.e[elem] = lane_base[at + uint(elem) * stride];
    }
    return loaded;
}

// One group of 32 output dims: O[16 heads, 32 dims] += P[16, 32 tokens] V[32, 32],
// one product per 16 tokens.  A probability enters as two half-precision
// pieces whose sum is the float value, so the product sees it to about 22
// bits where a single bf16 cast keeps 8.
#define QSA_SPLIT_PV_GROUP(GROUP, DEST)                                        \
    {                                                                          \
        const uint group_at = uint((GROUP) * 32) * v_step;                     \
        const QSASplitWide8<T> v_0 =                                           \
            qsa_split_load8(v_lane, v_at[0] + group_at, v_step);               \
        const QSASplitWide8<T> v_1 =                                           \
            qsa_split_load8(v_lane, v_at[1] + group_at, v_step);               \
        const QSASplitWide8<T> v_2 =                                           \
            qsa_split_load8(v_lane, v_at[2] + group_at, v_step);               \
        const QSASplitWide8<T> v_3 =                                           \
            qsa_split_load8(v_lane, v_at[3] + group_at, v_step);               \
        QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                    \
            const short at = (elem >> 2) * 8 + (elem & 3);                     \
            pv_b[at] = v_0.e[elem];                                            \
            pv_b[at + 4] = v_1.e[elem];                                        \
            pv_b[16 + at] = v_0.e[elem];                                       \
            pv_b[16 + at + 4] = v_1.e[elem];                                   \
            pv_a[elem] = p_high[elem];                                         \
            pv_a[8 + elem] = p_low[elem];                                      \
        }                                                                      \
        mm_pv.run(pv_a, pv_b, DEST);                                           \
        QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                    \
            const short at = (elem >> 2) * 8 + (elem & 3);                     \
            pv_b[at] = v_2.e[elem];                                            \
            pv_b[at + 4] = v_3.e[elem];                                        \
            pv_b[16 + at] = v_2.e[elem];                                       \
            pv_b[16 + at + 4] = v_3.e[elem];                                   \
            pv_a[elem] = p_high[8 + elem];                                     \
            pv_a[8 + elem] = p_low[8 + elem];                                  \
        }                                                                      \
        mm_pv.run(pv_a, pv_b, DEST);                                           \
    }

#define QSA_SPLIT_RESCALE(DEST)                                                \
    QSA_UNROLL for (short col = 0; col < 4; ++col) {                           \
        DEST[col] *= correction[0];                                            \
        DEST[4 + col] *= correction[1];                                        \
        DEST[8 + col] *= correction[0];                                        \
        DEST[12 + col] *= correction[1];                                       \
    }

#define QSA_SPLIT_STORE(GROUP, DEST)                                           \
    QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                        \
        out[out_base + size_t((GROUP) * 32 + 2 * int(sc.x) + int(elem))] =     \
            T(DEST[(elem >> 2) * 8 + row_part * 4 + (elem & 3)] * inv_sum);    \
    }

// END _SPLIT_HEADER

// MARK: - _SPLIT_SOURCE

    constexpr int HEAD_DIM = 256;
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int BLOCK_TOKENS = 4;
    constexpr int TILE_BLOCKS = 8;
    constexpr int QK_STEPS = HALF_DIM / 32;
    constexpr int LANES = 32;
    constexpr int EXCHANGE = LANES * 16;      // one partial score tile, floats

    // A threadgroup is one (query row, KV head) and two simdgroups; each
    // simdgroup owns one half of the head dimension.
    const uint thread_at = thread_position_in_threadgroup.x;
    const int dim_half_owned = int(thread_at >> 5);
    const ushort lane = ushort(thread_at & 31u);
    const int half_base = dim_half_owned * HALF_DIM;
    const int work = int(threadgroup_position_in_grid.x);
    const int row = work / KV_HEADS;
    const int kv_head = work - row * KV_HEADS;
    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int query_pos = pos_start + row;
    const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
    const int tail_start = complete_blocks * BLOCK_TOKENS;
    const int tail_count = metal::min(query_pos + 1, total_tokens) - tail_start;

    // The highest selection slot that can contribute (slot + 1, so zero means
    // none); validity holes below it are resolved per tile.
    uint local_active_slots = 0u;
    for (uint block_slot = uint(lane);
         block_slot < uint(TOP_K_BLOCKS);
         block_slot += 32u) {
        const size_t id_at = size_t(row) * block_ids_strides[0] +
            size_t(block_slot) * block_ids_strides[1];
        const size_t valid_at = size_t(row) * block_valid_strides[0] +
            size_t(block_slot) * block_valid_strides[1];
        const int block_id = int(block_ids[id_at]);
        if (bool(block_valid[valid_at]) &&
            block_id >= 0 && block_id < complete_blocks) {
            local_active_slots = metal::max(local_active_slots, block_slot + 1u);
        }
    }
    const uint active_blocks = simd_max(local_active_slots);
    const int active_selected_tiles =
        (int(active_blocks) + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int active_tiles = active_selected_tiles + (tail_count > 0 ? 1 : 0);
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
    // The output over this half of the head dimension stays in four
    // destination tensors, 32 dims each, for the whole row.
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

    // Addresses: one 64-bit base per lane, 32-bit element offsets from it
    // (a head of the largest context is 2^28 elements).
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

    // Head dims are taken in another order inside each group of 32: this lane
    // reads the eight contiguous dims 2 * sc.x .. + 7 of the group and feeds
    // the first four to one 16-dim fragment and the last four to the next.  Q
    // and K share the order, so a score is the same sum in another order; V
    // shares it with the output, which the store undoes.
    T q_frag[QK_STEPS][16];
    QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            QSASplitWide8<T> loaded;
            if (m_row < GQA) {
                const int q_head = kv_head * GQA + m_row;
                const device T* q_lane = q + (size_t(q_head) * size_t(q_strides[1]) +
                    size_t(row) * size_t(q_strides[2]) +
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
    // 4 KiB a threadgroup: measured, the kernel slows as this grows.
    threadgroup float exchange[2 * EXCHANGE];

    for (int tile_index = 0; tile_index < active_tiles; ++tile_index) {
        const bool tail_tile =
            tail_count > 0 && tile_index == active_selected_tiles;
        const int block_base = tile_index * TILE_BLOCKS;

        // The four token rows this lane feeds to both products (slots
        // n_half * 16 + sc.y + row_half * 8) and how many tokens of this
        // lane's two score column blocks (block n_half * 4 + sc.x / 4 of the
        // tile) are visible.  A token that is not visible reads token 0: its
        // score is masked and its probability is an exact zero.
        int lane_token[4];
        int visible[2];
        QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
            const int column_block = int(n_half) * 4 + (int(sc.x) >> 2);
            if (tail_tile) {
                visible[n_half] = column_block == 0 ? tail_count : 0;
            } else {
                const int block_slot = block_base + column_block;
                const size_t id_at = size_t(row) * block_ids_strides[0] +
                    size_t(block_slot) * block_ids_strides[1];
                const size_t valid_at = size_t(row) * block_valid_strides[0] +
                    size_t(block_slot) * block_valid_strides[1];
                const int block_id = int(block_ids[id_at]);
                visible[n_half] = (bool(block_valid[valid_at]) &&
                    block_id >= 0 && block_id < complete_blocks) ? 4 : 0;
            }
            QSA_UNROLL for (short row_half = 0; row_half < 2; ++row_half) {
                const int token_slot = int(n_half) * 16 + int(sc.y) +
                    int(row_half) * QSA_ELEM_ROWS_JUMP;
                int token = 0;
                if (tail_tile) {
                    if (token_slot < tail_count) {
                        token = tail_start + token_slot;
                    }
                } else {
                    const int block_slot = block_base + token_slot / BLOCK_TOKENS;
                    const size_t id_at = size_t(row) * block_ids_strides[0] +
                        size_t(block_slot) * block_ids_strides[1];
                    const size_t valid_at = size_t(row) * block_valid_strides[0] +
                        size_t(block_slot) * block_valid_strides[1];
                    const int block_id = int(block_ids[id_at]);
                    if (bool(block_valid[valid_at]) &&
                        block_id >= 0 && block_id < complete_blocks) {
                        token = block_id * BLOCK_TOKENS + (token_slot % BLOCK_TOKENS);
                    }
                }
                lane_token[n_half * 2 + row_half] = token;
            }
        }
        uint k_at[4];
        uint v_at[4];
        QSA_UNROLL for (short part = 0; part < 4; ++part) {
            k_at[part] = uint(lane_token[part]) * k_row;
            v_at[part] = uint(lane_token[part]) * v_row;
        }

        // QK over this half: padded [16, 128] x selected [32, 128]^T, 32 dims
        // a product.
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

        // The other half's partial scores, through one buffer: written,
        // barrier, read, barrier (so the next tile's writes wait for the reads).
        float scores[16];
        {
            threadgroup float* mine = exchange +
                (dim_half_owned * EXCHANGE + int(lane) * 16);
            const threadgroup float* theirs = exchange +
                ((1 - dim_half_owned) * EXCHANGE + int(lane) * 16);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                mine[elem] = qk_c[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            QSA_UNROLL for (short elem = 0; elem < 16; ++elem) {
                scores[elem] = qk_c[elem] + theirs[elem];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Mask, scale and exponentiate this lane's score fragment (the same
        // values in both simdgroups).
        float probabilities[16];
        float correction[2];
        QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
            const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
            const bool live_row = m_row < GQA;
            float tile_max = -1.0e38f;
            QSA_UNROLL for (short n_half = 0; n_half < 2; ++n_half) {
                QSA_UNROLL for (short col = 0; col < QSA_ELEM_COLS; ++col) {
                    const short at = n_half * 8 + row_part * QSA_ELEM_COLS + col;
                    const float score = live_row && int(col) < visible[n_half]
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

        // The running output is rescaled only when a row's maximum moved
        // (multiplying by an exact one changes nothing).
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
        const int m_row = int(sc.y) + int(row_part) * QSA_ELEM_ROWS_JUMP;
        if (m_row >= GQA) continue;
        const int q_head = kv_head * GQA + m_row;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head) * size_t(params[2]) + size_t(row)) * HEAD_DIM +
            size_t(half_base);
        QSA_SPLIT_STORE(0, out_0)
        QSA_SPLIT_STORE(1, out_1)
        QSA_SPLIT_STORE(2, out_2)
        QSA_SPLIT_STORE(3, out_3)
    }

// END _SPLIT_SOURCE

// MARK: - _PAIR_HEADER

#include <metal_simdgroup>

#ifndef QSA_PF_NT_KV
#define QSA_PF_NT_KV false
#endif

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define QSA_PF_HAS_NT 1
#endif
#endif

template <typename E>
inline bool qsa_pf_aligned16(const device E* ptr) {
    return (reinterpret_cast<size_t>(ptr) & 15u) == 0u;
}

template <typename E, bool NT = false>
inline QSASplitWide8<E> qsa_pf_load8(const device E* lane_base, size_t at,
                                     size_t stride, bool vec16) {
    QSASplitWide8<E> loaded;
    if (vec16) {
#if defined(QSA_PF_HAS_NT)
        const uint4 raw = NT
            ? __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(lane_base + at))
            : *reinterpret_cast<const device uint4*>(lane_base + at);
#else
        const uint4 raw = *reinterpret_cast<const device uint4*>(lane_base + at);
#endif
        const vec<E, 4> low = as_type<vec<E, 4>>(raw.xy);
        const vec<E, 4> high = as_type<vec<E, 4>>(raw.zw);
        QSA_UNROLL for (short elem = 0; elem < 4; ++elem) {
            loaded.e[elem] = low[elem];
            loaded.e[4 + elem] = high[elem];
        }
        return loaded;
    }
    if (stride == 1u) {
        const vec<E, 4> low =
            *reinterpret_cast<const device vec<E, 4>*>(lane_base + at);
        const vec<E, 4> high =
            *reinterpret_cast<const device vec<E, 4>*>(lane_base + at + 4u);
        QSA_UNROLL for (short elem = 0; elem < 4; ++elem) {
            loaded.e[elem] = low[elem];
            loaded.e[4 + elem] = high[elem];
        }
        return loaded;
    }
    QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {
        loaded.e[elem] = lane_base[at + size_t(elem) * stride];
    }
    return loaded;
}

#define QSA_PF_PV_GROUP(GROUP, DEST, NT_FLAG)                                  \
    {                                                                          \
        const size_t group_at = size_t((GROUP) * 32) * v_step64;               \
        const QSASplitWide8<T> v_0 =                                           \
            qsa_pf_load8<T, NT_FLAG>(v_lane, v_at[0] + group_at, v_step64, v_vec16); \
        const QSASplitWide8<T> v_1 =                                           \
            qsa_pf_load8<T, NT_FLAG>(v_lane, v_at[1] + group_at, v_step64, v_vec16); \
        QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                    \
            const short at = (elem >> 2) * 8 + (elem & 3);                     \
            pv_b[at] = v_0.e[elem];                                            \
            pv_b[at + 4] = v_1.e[elem];                                        \
            pv_b[16 + at] = v_0.e[elem];                                       \
            pv_b[16 + at + 4] = v_1.e[elem];                                   \
            pv_a[elem] = p_high[elem];                                         \
            pv_a[8 + elem] = p_low[elem];                                      \
        }                                                                      \
        mm_pv.run(pv_a, pv_b, DEST);                                           \
        if (has_hi) {                                                          \
            const QSASplitWide8<T> v_2 =                                       \
                qsa_pf_load8<T, NT_FLAG>(v_lane, v_at[2] + group_at, v_step64, v_vec16); \
            const QSASplitWide8<T> v_3 =                                       \
                qsa_pf_load8<T, NT_FLAG>(v_lane, v_at[3] + group_at, v_step64, v_vec16); \
            QSA_UNROLL for (short elem = 0; elem < 8; ++elem) {                \
                const short at = (elem >> 2) * 8 + (elem & 3);                 \
                pv_b[at] = v_2.e[elem];                                        \
                pv_b[at + 4] = v_3.e[elem];                                    \
                pv_b[16 + at] = v_2.e[elem];                                   \
                pv_b[16 + at + 4] = v_3.e[elem];                               \
                pv_a[elem] = p_high[8 + elem];                                 \
                pv_a[8 + elem] = p_low[8 + elem];                              \
            }                                                                  \
            mm_pv.run(pv_a, pv_b, DEST);                                       \
        }                                                                      \
    }

inline uint qsa_pair_lower_bound(const threadgroup uint* arr, uint len, uint target_bid) {
    uint lo = 0u;
    uint hi = len;
    while (lo < hi) {
        const uint mid = (lo + hi) >> 1;
        if ((arr[mid] & 0x00ffffffu) < target_bid) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// END _PAIR_HEADER

// MARK: - _PAIR_SOURCE

    constexpr int HEAD_DIM = 256;
    constexpr int HALF_DIM = 128;
    constexpr int BLOCK_TOKENS = 4;
    constexpr int QK_STEPS = 4;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint tid = thread_position_in_threadgroup.x;
    const uint dim_half = tid >> 5;
    const ushort lane = ushort(tid & 31u);
    const int half_base = int(dim_half) * HALF_DIM;

    const int work = int(threadgroup_position_in_grid.x);
    const int pair_idx = work / KV_HEADS;
    const int kv_head = work - pair_idx * KV_HEADS;
    const int rows = int(params[2]);
    const int r0 = pair_idx * 2;
    const int r1 = r0 + 1;
    const bool has_r1 = (r1 < rows);
    const int cap = int(k_shape[2]);

    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int qpos0 = pos_start + r0;
    const int comp0 = (qpos0 + 1) / BLOCK_TOKENS;
    const int tail_start0 = comp0 * BLOCK_TOKENS;
    const int tail_count0 = metal::max(0, metal::min(qpos0 + 1, total_tokens) - tail_start0);
    const int qpos1 = pos_start + r1;
    const int comp1 = has_r1 ? ((qpos1 + 1) / BLOCK_TOKENS) : 0;
    const int tail_start1 = comp1 * BLOCK_TOKENS;
    const int tail_count1 = has_r1
        ? metal::max(0, metal::min(qpos1 + 1, total_tokens) - tail_start1)
        : 0;

    union alignas(16) PairScratch {
        struct {
            uint a[514];
            uint b[514];
            ushort dpre[514];
        } merge;
        float xchg[2][2][16 * 32];
    };
    threadgroup PairScratch tg_scratch;
    threadgroup uint* tg_a = tg_scratch.merge.a;
    threadgroup uint* tg_b = tg_scratch.merge.b;
    threadgroup ushort* tg_dpre = tg_scratch.merge.dpre;
    threadgroup uint tg_uni[1026];
    threadgroup uint tg_sg_tot[2];
    threadgroup uint tg_len_a;
    threadgroup uint tg_len_b;
    threadgroup uint tg_len_u;

    const uint run_k = uint((TOP_K_BLOCKS + 63) / 64);
    const uint ks0 = tid * run_k;
    const uint ks1 = metal::min(uint(TOP_K_BLOCKS), ks0 + run_k);

    uint a_vals[9];
    uint a_cnt = 0u;
    for (uint s = ks0; s < ks1; ++s) {
        const size_t va = size_t(r0) * block_valid_strides[0] + size_t(s) * block_valid_strides[1];
        if (bool(block_valid[va])) {
            const size_t ia = size_t(r0) * block_ids_strides[0] + size_t(s) * block_ids_strides[1];
            const int bid = int(block_ids[ia]);
            if (bid >= 0 && bid < comp0 && bid * 4 < cap) {
                const uint v0 = uint(metal::min(4, cap - bid * 4));
                a_vals[a_cnt++] = uint(bid) | (v0 << 24u);
            }
        }
    }
    const uint a_ex = simd_prefix_exclusive_sum(a_cnt);
    const uint a_ss = simd_sum(a_cnt);
    if (lane == 0u) tg_sg_tot[dim_half] = a_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint a_off = a_ex + ((dim_half == 1u) ? tg_sg_tot[0] : 0u);
    for (uint i = 0u; i < a_cnt; ++i) tg_a[a_off + i] = a_vals[i];
    if (tid == 0u) {
        uint la = tg_sg_tot[0] + tg_sg_tot[1];
        if (tail_count0 > 0 && tail_start0 < cap) {
            const uint tv0 = uint(metal::min(tail_count0, cap - tail_start0));
            if (tv0 > 0u) tg_a[la++] = uint(comp0) | (tv0 << 24u);
        }
        tg_len_a = la;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint b_vals[9];
    uint b_cnt = 0u;
    if (has_r1) {
        for (uint s = ks0; s < ks1; ++s) {
            const size_t vb = size_t(r1) * block_valid_strides[0] + size_t(s) * block_valid_strides[1];
            if (bool(block_valid[vb])) {
                const size_t ib = size_t(r1) * block_ids_strides[0] + size_t(s) * block_ids_strides[1];
                const int bid = int(block_ids[ib]);
                if (bid >= 0 && bid < comp1 && bid * 4 < cap) {
                    const uint v1 = uint(metal::min(4, cap - bid * 4));
                    b_vals[b_cnt++] = uint(bid) | (v1 << 27u);
                }
            }
        }
    }
    const uint b_ex = simd_prefix_exclusive_sum(b_cnt);
    const uint b_ss = simd_sum(b_cnt);
    if (lane == 0u) tg_sg_tot[dim_half] = b_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b_off = b_ex + ((dim_half == 1u) ? tg_sg_tot[0] : 0u);
    for (uint i = 0u; i < b_cnt; ++i) tg_b[b_off + i] = b_vals[i];
    if (tid == 0u) {
        uint lb = tg_sg_tot[0] + tg_sg_tot[1];
        if (has_r1 && tail_count1 > 0 && tail_start1 < cap) {
            const uint tv1 = uint(metal::min(tail_count1, cap - tail_start1));
            if (tv1 > 0u) tg_b[lb++] = uint(comp1) | (tv1 << 27u);
        }
        tg_len_b = lb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint LA = tg_len_a;
    const uint LB = tg_len_b;
    const uint run_b = (LB + 63u) / 64u;
    const uint jb0 = tid * run_b;
    const uint jb1 = metal::min(LB, jb0 + run_b);
    ushort saved_loA[9];
    uint dup_mask = 0u;
    uint local_dups = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint bj = tg_b[j];
        const uint bid_b = bj & 0x00ffffffu;
        const uint lo = qsa_pair_lower_bound(tg_a, LA, bid_b);
        saved_loA[j - jb0] = ushort(lo);
        if (lo < LA && (tg_a[lo] & 0x00ffffffu) == bid_b) {
            dup_mask |= (1u << (j - jb0));
            local_dups += 1u;
        }
    }
    const uint d_ex = simd_prefix_exclusive_sum(local_dups);
    const uint d_ss = simd_sum(local_dups);
    if (lane == 0u) tg_sg_tot[dim_half] = d_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d_base = d_ex + ((dim_half == 1u) ? tg_sg_tot[0] : 0u);
    const uint total_dups = tg_sg_tot[0] + tg_sg_tot[1];
    uint d_run = 0u;
    for (uint j = jb0; j < jb1; ++j) {
        const uint off_j = j - jb0;
        tg_dpre[j] = ushort(d_base + d_run);
        if (((dup_mask >> off_j) & 1u) != 0u) {
            // Disjoint write after all binary-search reads of tg_a complete.
            tg_a[saved_loA[off_j]] |= (tg_b[j] & (7u << 27u));
            d_run += 1u;
        }
    }
    if (tid == 0u) {
        tg_dpre[LB] = ushort(total_dups);
        tg_len_u = LA + LB - total_dups;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < LA; i += 64u) {
        const uint ai = tg_a[i];
        const uint loB = qsa_pair_lower_bound(tg_b, LB, ai & 0x00ffffffu);
        tg_uni[i + loB - uint(tg_dpre[loB])] = ai;
    }
    for (uint j = jb0; j < jb1; ++j) {
        if (((dup_mask >> (j - jb0)) & 1u) == 0u) {
            tg_uni[j - uint(tg_dpre[j]) + uint(saved_loA[j - jb0])] = tg_b[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint U = tg_len_u;
    const int n_steps = int((U + 7u) / 8u);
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
    QSA_UNROLL for (short e = 0; e < 16; ++e) {
        out_0[e] = 0.0f;
        out_1[e] = 0.0f;
        out_2[e] = 0.0f;
        out_3[e] = 0.0f;
    }

    const uint q_step = uint(q_strides[3]);
    const size_t k_step64 = size_t(k_strides[3]);
    const size_t v_step64 = size_t(v_strides[3]);
    const size_t k_row64 = size_t(k_strides[2]);
    const size_t v_row64 = size_t(v_strides[2]);
    const bool k_vec16 = (k_step64 == 1u)
        && ((size_t(k_strides[1]) & 7u) == 0u)
        && ((k_row64 & 7u) == 0u)
        && qsa_pf_aligned16(k);
    const bool v_vec16 = (v_step64 == 1u)
        && ((size_t(v_strides[1]) & 7u) == 0u)
        && ((v_row64 & 7u) == 0u)
        && qsa_pf_aligned16(v);
    const int lane_dim = half_base + 2 * int(sc.x);
    const device T* k_lane = k + (size_t(kv_head) * size_t(k_strides[1]) + size_t(lane_dim) * k_step64);
    const device T* v_lane = v + (size_t(kv_head) * size_t(v_strides[1]) + size_t(lane_dim) * v_step64);

    T q_frag[QK_STEPS][16];
    const int h_local = int(sc.y);
    QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_UNROLL for (short rp = 0; rp < 2; ++rp) {
            QSASplitWide8<T> loaded;
            if (h_local < GQA && (rp == 0 || has_r1)) {
                const int q_head = kv_head * GQA + h_local;
                const int q_row = (rp == 0) ? r0 : r1;
                const device T* q_lane = q + (size_t(q_head) * size_t(q_strides[1]) +
                    size_t(q_row) * size_t(q_strides[2]) +
                    size_t(lane_dim) * size_t(q_strides[3]));
                loaded = qsa_split_load8(q_lane, uint(step * 32) * q_step, q_step);
            } else {
                QSA_UNROLL for (short e = 0; e < 8; ++e) loaded.e[e] = T(0);
            }
            QSA_UNROLL for (short e = 0; e < 8; ++e) {
                q_frag[step][(e >> 2) * 8 + rp * 4 + (e & 3)] = loaded.e[e];
            }
        }
    }

    float row_max[2] = {-INFINITY, -INFINITY};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale_log2 = scale[0] * LOG2E;
    // Reuses dead merge scratch via PairScratch union: 12.3 KiB total TG, 1 barrier/tile.
    uint xchg_par = 0u;
    const int local_blk = int(lane) >> 2;
    const int within = int(lane) & 3;

    for (int st = 0; st < n_steps; ++st) {
        bool ok0 = false;
        bool ok1 = false;
        int tok = 0;
        const uint ui = uint(st * 8 + local_blk);
        if (ui < U) {
            const uint entry = tg_uni[ui];
            const int bid = int(entry & 0x00ffffffu);
            const int v0 = int((entry >> 24u) & 7u);
            const int v1 = int((entry >> 27u) & 7u);
            const int t = bid * 4 + within;
            if (t < cap) {
                ok0 = (within < v0);
                ok1 = (within < v1);
                tok = t;
            }
        }
        const uint mask0 = uint(simd_vote::vote_t(simd_ballot(ok0)));
        const uint mask1 = uint(simd_vote::vote_t(simd_ballot(ok1)));
        const uint mask_all = mask0 | mask1;
        if (mask_all == 0u) continue;
        const int first_tok = simd_shuffle(tok, ushort(metal::ctz(mask_all)));
        const int safe_tok = (ok0 || ok1) ? tok : first_tok;

        size_t k_at[4];
        size_t v_at[4];
        const size_t t0 = size_t(simd_shuffle(safe_tok, ushort(sc.y)));
        const size_t t1 = size_t(simd_shuffle(safe_tok, ushort(sc.y + 8)));
        const size_t t2 = size_t(simd_shuffle(safe_tok, ushort(16 + sc.y)));
        const size_t t3 = size_t(simd_shuffle(safe_tok, ushort(16 + sc.y + 8)));
        k_at[0] = t0 * k_row64; k_at[1] = t1 * k_row64; k_at[2] = t2 * k_row64; k_at[3] = t3 * k_row64;
        v_at[0] = t0 * v_row64; v_at[1] = t1 * v_row64; v_at[2] = t2 * v_row64; v_at[3] = t3 * v_row64;

        QSA_UNROLL for (short e = 0; e < 16; ++e) qk_c[e] = 0.0f;
        QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
            QSA_UNROLL for (short e = 0; e < 16; ++e) qk_a[e] = q_frag[step][e];
            const size_t d_off = size_t(step * 32) * k_step64;
            QSA_UNROLL for (short part = 0; part < 4; ++part) {
                const QSASplitWide8<T> loaded = qsa_pf_load8<T, QSA_PF_NT_KV>(
                    k_lane, k_at[part] + d_off, k_step64, k_vec16);
                QSA_UNROLL for (short e = 0; e < 8; ++e) {
                    qk_b[(e >> 2) * 16 + part * 4 + (e & 3)] = loaded.e[e];
                }
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        const bool has_hi = ((mask_all >> 16u) != 0u);
        float scores[16];
        const uint my_off = uint(lane) * 16u;
        const uint other = 1u - dim_half;
        threadgroup float* mine = &tg_scratch.xchg[xchg_par][dim_half][my_off];
        QSA_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            *reinterpret_cast<threadgroup float4*>(mine + uint(q4) * 4u) = float4(
                qk_c[q4 * 4 + 0], qk_c[q4 * 4 + 1], qk_c[q4 * 4 + 2], qk_c[q4 * 4 + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float* theirs = &tg_scratch.xchg[xchg_par][other][my_off];
        QSA_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            const float4 tv = *reinterpret_cast<const threadgroup float4*>(theirs + uint(q4) * 4u);
            scores[q4 * 4 + 0] = qk_c[q4 * 4 + 0] + tv.x;
            scores[q4 * 4 + 1] = qk_c[q4 * 4 + 1] + tv.y;
            scores[q4 * 4 + 2] = qk_c[q4 * 4 + 2] + tv.z;
            scores[q4 * 4 + 3] = qk_c[q4 * 4 + 3] + tv.w;
        }
        if (!has_hi) {
            QSA_UNROLL for (short e = 0; e < 8; ++e) scores[8 + e] = -INFINITY;
        }
        xchg_par ^= 1u;

        float probabilities[16];
        float correction[2];
        QSA_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const bool live = (h_local < GQA) && (rp == 0 || has_r1);
            const uint rmask = (rp == 0) ? mask0 : mask1;
            float tile_max = -INFINITY;
            QSA_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool ok = live && (((rmask >> bit) & 1u) != 0u);
                    const float sv = ok ? (scores[at] * scale_log2) : -INFINITY;
                    probabilities[at] = sv;
                    tile_max = metal::max(tile_max, sv);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const bool had_prev = (row_sum[rp] > 0.0f);
            const bool has_tile = (tile_max > -INFINITY);
            const float new_max = had_prev ? metal::max(row_max[rp], tile_max) : tile_max;
            const float corr = (had_prev && new_max > row_max[rp])
                ? fast::exp2(row_max[rp] - new_max)
                : 1.0f;
            correction[rp] = corr;
            float tile_sum = 0.0f;
            QSA_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool ok = live && has_tile && (((rmask >> bit) & 1u) != 0u);
                    const float p = ok ? fast::exp2(probabilities[at] - new_max) : 0.0f;
                    probabilities[at] = p;
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            if (has_tile) {
                row_max[rp] = new_max;
                row_sum[rp] = metal::fma(row_sum[rp], corr, tile_sum);
            }
        }

        if (simd_any(correction[0] != 1.0f || correction[1] != 1.0f)) {
            QSA_SPLIT_RESCALE(out_0)
            QSA_SPLIT_RESCALE(out_1)
            QSA_SPLIT_RESCALE(out_2)
            QSA_SPLIT_RESCALE(out_3)
        }

        PT p_high[16];
        PT p_low[16];
        QSA_UNROLL for (short e = 0; e < 16; ++e) {
            const PT hi = PT(probabilities[e]);
            p_high[e] = hi;
            p_low[e] = PT(probabilities[e] - float(hi));
        }
        QSA_PF_PV_GROUP(0, out_0, QSA_PF_NT_KV)
        QSA_PF_PV_GROUP(1, out_1, QSA_PF_NT_KV)
        QSA_PF_PV_GROUP(2, out_2, QSA_PF_NT_KV)
        QSA_PF_PV_GROUP(3, out_3, QSA_PF_NT_KV)
    }

    QSA_UNROLL for (short row_part = 0; row_part < 2; ++row_part) {
        if (h_local >= GQA || (row_part == 1 && !has_r1)) continue;
        const int q_head = kv_head * GQA + h_local;
        const int out_row = (row_part == 0) ? r0 : r1;
        const float inv_sum = row_sum[row_part] > 0.0f ? 1.0f / row_sum[row_part] : 0.0f;
        const size_t out_base =
            (size_t(q_head) * size_t(rows) + size_t(out_row)) * HEAD_DIM +
            size_t(half_base);
        QSA_SPLIT_STORE(0, out_0)
        QSA_SPLIT_STORE(1, out_1)
        QSA_SPLIT_STORE(2, out_2)
        QSA_SPLIT_STORE(3, out_3)
    }

// END _PAIR_SOURCE

// MARK: - _SPLITK_SOURCE

    constexpr int HEAD_DIM = 256;
    constexpr int HALF_DIM = 128;
    constexpr int BLOCK_TOKENS = 4;
    constexpr int TILE_BLOCKS = 8;
    constexpr int QK_STEPS = 4;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint tid = thread_position_in_threadgroup.x;
    const uint dim_half = tid >> 5;
    const ushort lane = ushort(tid & 31u);
    const int half_base = int(dim_half) * HALF_DIM;

    const int row = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int split_idx = int(threadgroup_position_in_grid.z);
    const int rows = int(params[2]);
    if (row >= rows || kv_head >= KV_HEADS || split_idx >= NSPLIT) {
        return;
    }

    const int pos_start = int(params[0]);
    const int total_tokens = int(params[1]);
    const int cap = int(k_shape[2]);
    const int query_pos = pos_start + row;
    const int complete_blocks = (query_pos + 1) / BLOCK_TOKENS;
    const int tail_start = complete_blocks * BLOCK_TOKENS;
    const int tail_count = metal::max(0, metal::min(query_pos + 1, total_tokens) - tail_start);
    const short2 sc = qsa_nax_coord(lane);

    const int sel_tiles = (TOP_K_BLOCKS + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int total_tiles = sel_tiles + (tail_count > 0 ? 1 : 0);
    const int t_lo = (split_idx * total_tiles) / NSPLIT;
    const int t_hi = ((split_idx + 1) * total_tiles) / NSPLIT;

    if (t_lo >= t_hi) {
        QSA_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * QSA_ELEM_ROWS_JUMP;
            if (m_row >= GQA) continue;
            const int qh = kv_head * GQA + m_row;
            const size_t ml_slot = (size_t(qh) * size_t(rows) + size_t(row)) * size_t(NSPLIT) + size_t(split_idx);
            if (dim_half == 0u && sc.x == 0) {
                pml[ml_slot * 2u + 0u] = -INFINITY;
                pml[ml_slot * 2u + 1u] = 0.0f;
            }
            const size_t pbase = ml_slot * size_t(HEAD_DIM) + size_t(half_base) + size_t(2 * int(sc.x));
            QSA_UNROLL for (int g = 0; g < 4; ++g) {
                device float* dst = pacc + pbase + size_t(g * 32);
                *reinterpret_cast<device float4*>(dst) = float4(0.0f);
                *reinterpret_cast<device float4*>(dst + 4) = float4(0.0f);
            }
        }
        return;
    }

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
    QSA_UNROLL for (short e = 0; e < 16; ++e) {
        out_0[e] = 0.0f;
        out_1[e] = 0.0f;
        out_2[e] = 0.0f;
        out_3[e] = 0.0f;
    }

    const size_t q_step64 = size_t(q_strides[3]);
    const size_t k_step64 = size_t(k_strides[3]);
    const size_t v_step64 = size_t(v_strides[3]);
    const size_t k_row64 = size_t(k_strides[2]);
    const size_t v_row64 = size_t(v_strides[2]);
    const bool q_vec16 = (q_step64 == 1u)
        && ((size_t(q_strides[1]) & 7u) == 0u)
        && ((size_t(q_strides[2]) & 7u) == 0u)
        && qsa_pf_aligned16(q);
    const bool k_vec16 = (k_step64 == 1u)
        && ((size_t(k_strides[1]) & 7u) == 0u)
        && ((k_row64 & 7u) == 0u)
        && qsa_pf_aligned16(k);
    const bool v_vec16 = (v_step64 == 1u)
        && ((size_t(v_strides[1]) & 7u) == 0u)
        && ((v_row64 & 7u) == 0u)
        && qsa_pf_aligned16(v);
    const int lane_dim = half_base + 2 * int(sc.x);
    const device T* k_lane = k + (size_t(kv_head) * size_t(k_strides[1]) + size_t(lane_dim) * k_step64);
    const device T* v_lane = v + (size_t(kv_head) * size_t(v_strides[1]) + size_t(lane_dim) * v_step64);

    T q_frag[QK_STEPS][16];
    QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
        QSA_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * QSA_ELEM_ROWS_JUMP;
            QSASplitWide8<T> loaded;
            if (m_row < GQA) {
                const int qh = kv_head * GQA + m_row;
                const device T* q_lane = q + (size_t(qh) * size_t(q_strides[1]) +
                    size_t(row) * size_t(q_strides[2]) +
                    size_t(lane_dim) * q_step64);
                loaded = qsa_pf_load8<T, false>(q_lane, size_t(step * 32) * q_step64, q_step64, q_vec16);
            } else {
                QSA_UNROLL for (short e = 0; e < 8; ++e) loaded.e[e] = T(0);
            }
            QSA_UNROLL for (short e = 0; e < 8; ++e) {
                q_frag[step][(e >> 2) * 8 + rp * 4 + (e & 3)] = loaded.e[e];
            }
        }
    }

    float row_max[2] = {-INFINITY, -INFINITY};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale_log2 = scale[0] * LOG2E;
    threadgroup float xchg[2][2][16 * 32];
    uint xchg_par = 0u;
    const size_t id_row_base = size_t(row) * size_t(block_ids_strides[0]);
    const size_t ok_row_base = size_t(row) * size_t(block_valid_strides[0]);
    const size_t id_st = size_t(block_ids_strides[1]);
    const size_t ok_st = size_t(block_valid_strides[1]);
    const int local_blk = int(lane) >> 2;
    const int within = int(lane) & 3;
    const int last_valid_cap = (cap > 0) ? (cap - 1) : 0;

    for (int ti = t_lo; ti < t_hi; ++ti) {
        const bool is_tail = (tail_count > 0) && (ti == sel_tiles);
        bool ok = false;
        int tok = last_valid_cap;
        if (is_tail) {
            const int t = tail_start + int(lane);
            if (int(lane) < tail_count && t >= 0 && t < total_tokens && t < cap) {
                ok = true;
                tok = t;
            }
        } else {
            const int bs = ti * TILE_BLOCKS + local_blk;
            if (bs < TOP_K_BLOCKS && bool(block_valid[ok_row_base + size_t(bs) * ok_st])) {
                const int bid = int(block_ids[id_row_base + size_t(bs) * id_st]);
                if (bid >= 0 && bid < complete_blocks) {
                    const int t = bid * BLOCK_TOKENS + within;
                    if (t < cap) {
                        ok = true;
                        tok = t;
                    }
                }
            }
        }
        const uint tile_mask = uint(simd_vote::vote_t(simd_ballot(ok)));
        if (tile_mask == 0u) continue;
        const int first_tok = simd_shuffle(tok, ushort(metal::ctz(tile_mask)));
        const int safe_tok = ok ? tok : first_tok;

        size_t k_at[4];
        size_t v_at[4];
        const size_t t0 = size_t(simd_shuffle(safe_tok, ushort(sc.y)));
        const size_t t1 = size_t(simd_shuffle(safe_tok, ushort(sc.y + 8)));
        const size_t t2 = size_t(simd_shuffle(safe_tok, ushort(16 + sc.y)));
        const size_t t3 = size_t(simd_shuffle(safe_tok, ushort(16 + sc.y + 8)));
        k_at[0] = t0 * k_row64; k_at[1] = t1 * k_row64; k_at[2] = t2 * k_row64; k_at[3] = t3 * k_row64;
        v_at[0] = t0 * v_row64; v_at[1] = t1 * v_row64; v_at[2] = t2 * v_row64; v_at[3] = t3 * v_row64;

        QSA_UNROLL for (short e = 0; e < 16; ++e) qk_c[e] = 0.0f;
        QSA_UNROLL for (int step = 0; step < QK_STEPS; ++step) {
            QSA_UNROLL for (short e = 0; e < 16; ++e) qk_a[e] = q_frag[step][e];
            const size_t d_off = size_t(step * 32) * k_step64;
            QSA_UNROLL for (short part = 0; part < 4; ++part) {
                const QSASplitWide8<T> loaded = qsa_pf_load8<T, QSA_PF_NT_KV>(
                    k_lane, k_at[part] + d_off, k_step64, k_vec16);
                QSA_UNROLL for (short e = 0; e < 8; ++e) {
                    qk_b[(e >> 2) * 16 + part * 4 + (e & 3)] = loaded.e[e];
                }
            }
            mm_qk.run(qk_a, qk_b, qk_c);
        }

        const bool has_hi = ((tile_mask >> 16u) != 0u);
        float scores[16];
        const uint my_off = uint(lane) * 16u;
        const uint other = 1u - dim_half;
        threadgroup float* mine = &xchg[xchg_par][dim_half][my_off];
        QSA_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            *reinterpret_cast<threadgroup float4*>(mine + uint(q4) * 4u) = float4(
                qk_c[q4 * 4 + 0], qk_c[q4 * 4 + 1], qk_c[q4 * 4 + 2], qk_c[q4 * 4 + 3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float* theirs = &xchg[xchg_par][other][my_off];
        QSA_UNROLL for (short q4 = 0; q4 < 4; ++q4) {
            const float4 tv = *reinterpret_cast<const threadgroup float4*>(theirs + uint(q4) * 4u);
            scores[q4 * 4 + 0] = qk_c[q4 * 4 + 0] + tv.x;
            scores[q4 * 4 + 1] = qk_c[q4 * 4 + 1] + tv.y;
            scores[q4 * 4 + 2] = qk_c[q4 * 4 + 2] + tv.z;
            scores[q4 * 4 + 3] = qk_c[q4 * 4 + 3] + tv.w;
        }
        if (!has_hi) {
            QSA_UNROLL for (short e = 0; e < 8; ++e) scores[8 + e] = -INFINITY;
        }
        xchg_par ^= 1u;

        float probabilities[16];
        float correction[2];
        QSA_UNROLL for (short rp = 0; rp < 2; ++rp) {
            const int m_row = int(sc.y) + int(rp) * QSA_ELEM_ROWS_JUMP;
            const bool live = (m_row < GQA);
            float tile_max = -INFINITY;
            QSA_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool v_ok = live && (((tile_mask >> bit) & 1u) != 0u);
                    const float sv = v_ok ? (scores[at] * scale_log2) : -INFINITY;
                    probabilities[at] = sv;
                    tile_max = metal::max(tile_max, sv);
                }
            }
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(8)));
            const bool had_prev = (row_sum[rp] > 0.0f);
            const bool has_tile = (tile_max > -INFINITY);
            const float new_max = had_prev ? metal::max(row_max[rp], tile_max) : tile_max;
            const float corr = (had_prev && new_max > row_max[rp])
                ? fast::exp2(row_max[rp] - new_max)
                : 1.0f;
            correction[rp] = corr;
            float tile_sum = 0.0f;
            QSA_UNROLL for (short nh = 0; nh < 2; ++nh) {
                QSA_UNROLL for (short c = 0; c < 4; ++c) {
                    const short at = nh * 8 + rp * 4 + c;
                    const uint bit = uint(nh) * 16u + uint(sc.x) + uint(c);
                    const bool v_ok = live && has_tile && (((tile_mask >> bit) & 1u) != 0u);
                    const float p = v_ok ? fast::exp2(probabilities[at] - new_max) : 0.0f;
                    probabilities[at] = p;
                    tile_sum += p;
                }
            }
            tile_sum += simd_shuffle_xor(tile_sum, ushort(1));
            tile_sum += simd_shuffle_xor(tile_sum, ushort(8));
            if (has_tile) {
                row_max[rp] = new_max;
                row_sum[rp] = metal::fma(row_sum[rp], corr, tile_sum);
            }
        }

        if (simd_any(correction[0] != 1.0f || correction[1] != 1.0f)) {
            QSA_SPLIT_RESCALE(out_0)
            QSA_SPLIT_RESCALE(out_1)
            QSA_SPLIT_RESCALE(out_2)
            QSA_SPLIT_RESCALE(out_3)
        }

        PT p_high[16];
        PT p_low[16];
        QSA_UNROLL for (short e = 0; e < 16; ++e) {
            const PT hi = PT(probabilities[e]);
            p_high[e] = hi;
            p_low[e] = PT(probabilities[e] - float(hi));
        }
        QSA_PF_PV_GROUP(0, out_0, QSA_PF_NT_KV)
        QSA_PF_PV_GROUP(1, out_1, QSA_PF_NT_KV)
        QSA_PF_PV_GROUP(2, out_2, QSA_PF_NT_KV)
        QSA_PF_PV_GROUP(3, out_3, QSA_PF_NT_KV)
    }

    QSA_UNROLL for (short rp = 0; rp < 2; ++rp) {
        const int m_row = int(sc.y) + int(rp) * QSA_ELEM_ROWS_JUMP;
        if (m_row >= GQA) continue;
        const int qh = kv_head * GQA + m_row;
        const size_t ml_slot = (size_t(qh) * size_t(rows) + size_t(row)) * size_t(NSPLIT) + size_t(split_idx);
        if (dim_half == 0u && sc.x == 0) {
            pml[ml_slot * 2u + 0u] = row_max[rp];
            pml[ml_slot * 2u + 1u] = row_sum[rp];
        }
        const size_t pbase = ml_slot * size_t(HEAD_DIM) + size_t(half_base) + size_t(2 * int(sc.x));
        float4 lo, hi;
        QSA_UNROLL for (short c = 0; c < 4; ++c) { lo[c] = out_0[rp * 4 + c]; hi[c] = out_0[8 + rp * 4 + c]; }
        *reinterpret_cast<device float4*>(pacc + pbase + 0u) = lo;
        *reinterpret_cast<device float4*>(pacc + pbase + 4u) = hi;
        QSA_UNROLL for (short c = 0; c < 4; ++c) { lo[c] = out_1[rp * 4 + c]; hi[c] = out_1[8 + rp * 4 + c]; }
        *reinterpret_cast<device float4*>(pacc + pbase + 32u) = lo;
        *reinterpret_cast<device float4*>(pacc + pbase + 36u) = hi;
        QSA_UNROLL for (short c = 0; c < 4; ++c) { lo[c] = out_2[rp * 4 + c]; hi[c] = out_2[8 + rp * 4 + c]; }
        *reinterpret_cast<device float4*>(pacc + pbase + 64u) = lo;
        *reinterpret_cast<device float4*>(pacc + pbase + 68u) = hi;
        QSA_UNROLL for (short c = 0; c < 4; ++c) { lo[c] = out_3[rp * 4 + c]; hi[c] = out_3[8 + rp * 4 + c]; }
        *reinterpret_cast<device float4*>(pacc + pbase + 96u) = lo;
        *reinterpret_cast<device float4*>(pacc + pbase + 100u) = hi;
    }

// END _SPLITK_SOURCE

// MARK: - _SPLITK_MERGE_SOURCE

    const uint d = thread_position_in_threadgroup.x;
    const size_t slot = size_t(threadgroup_position_in_grid.y);
    auto ml_base = pml + slot * size_t(NSPLIT) * 2u;
    const device float* o_base = pacc + slot * size_t(NSPLIT) * 256u + size_t(d);

    float m_max = -INFINITY;
    for (int sp = 0; sp < NSPLIT; ++sp) {
        if (ml_base[sp * 2 + 1] > 0.0f) {
            m_max = metal::max(m_max, ml_base[sp * 2 + 0]);
        }
    }
    float l_tot = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < NSPLIT; ++sp) {
            const float l_sp = ml_base[sp * 2 + 1];
            if (l_sp > 0.0f) {
                const float w = metal::precise::exp2(ml_base[sp * 2 + 0] - m_max);
                l_tot = metal::fma(l_sp, w, l_tot);
                acc = metal::fma(w, o_base[size_t(sp) * 256u], acc);
            }
        }
    }
    const float norm_val = (l_tot > 0.0f) ? metal::precise::divide(acc, l_tot) : 0.0f;
    out[slot * 256u + size_t(d)] = OUT_T(norm_val);

// END _SPLITK_MERGE_SOURCE
