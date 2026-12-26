// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_router_topk.py. Each piece between MARK and END reaches Metal exactly as written.
//
// D12 -- Laguna S-2.1 fused MoE router: sigmoid + e_score_correction_bias +
// top-k, selected by the challenge's **bitonic sort network** (not MTPLX's
// tree-reduction selector).
//
// Adapted from the *Laguna XS2.1* bitonic-sort decode router design, reshaped
// from 256-expert / **top-8** selection to Laguna **S-2.1**'s 256-expert /
// **top-10** selection.
//
// ## What the challenge kernel is
//
// Intra-simdgroup stages (``stride < 32``) exchange operands through
// ``simd_shuffle_xor`` in registers (no threadgroup memory, no barrier); the
// ``stride >= 32`` stages cross a simdgroup boundary and go through threadgroup
// scratch with barriers -- byte-for-byte the challenge's schedule.
//
// This is a drop-in for ``mtplx.kernels.laguna_decode.fused_router_topk`` -- same
// signature, same output contract ``(indices[rows, top_k] uint32,
// weights[rows, top_k] float32)`` -- so it can be swapped in wherever the MTPLX
// router is installed. The *selection* is the challenge's bitonic network; the
// *output epilogue* keeps MTPLX's contract: ``normalize`` folds in the top-k
// renormalization and ``scale`` folds in ``moe_routed_scaling_factor`` (2.5 for
// S-2.1), so the returned weights are already ``score/sum * scale``. (The
// challenge decode router leaves normalize/scale to downstream kernels; S-2.1's
// stock path folds them into the weights before the combine, so this port folds
// them here to stay a true drop-in -- documented deviation, same numbers.)

// MARK: - _BITONIC_HEADER

    using namespace metal;

    inline bool laguna_router_key_before(
        float a, uint a_index, float b, uint b_index) {
        bool a_nan = metal::isnan(a);
        bool b_nan = metal::isnan(b);
        if (a_nan || b_nan) {
            if (a_nan != b_nan) {
                return !a_nan;   // a non-NaN sorts before a NaN
            }
            return a_index < b_index;
        }
        if (a < b) { return true; }
        if (b < a) { return false; }
        return a_index < b_index;
    }

// END _BITONIC_HEADER

// MARK: - _router_bitonic_kernel.source

        uint row  = threadgroup_position_in_grid.x;
        uint lane = thread_position_in_threadgroup.x;

        threadgroup float xchg_keys[NUM_EXPERTS];
        threadgroup uint  xchg_indices[NUM_EXPERTS];
        threadgroup float xchg_scores[NUM_EXPERTS];

        float x = float(logits[row * NUM_EXPERTS + lane]);
        float y = 1.0f / (1.0f + metal::exp(metal::abs(x)));
        float my_score = x < 0.0f ? y : 1.0f - y;
        float my_key   = -(my_score + correction_bias[lane]);
        uint  my_index = lane;

        for (uint sequence = 2; sequence <= NUM_EXPERTS; sequence <<= 1) {
            for (uint stride = sequence >> 1; stride > 0; stride >>= 1) {
                float other_key;
                uint  other_index;
                float other_score;
                if (stride < 32) {
                    other_key   = simd_shuffle_xor(my_key,   ushort(stride));
                    other_index = simd_shuffle_xor(my_index, ushort(stride));
                    other_score = simd_shuffle_xor(my_score, ushort(stride));
                } else {
                    xchg_keys[lane]    = my_key;
                    xchg_indices[lane] = my_index;
                    xchg_scores[lane]  = my_score;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint partner = lane ^ stride;
                    other_key   = xchg_keys[partner];
                    other_index = xchg_indices[partner];
                    other_score = xchg_scores[partner];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                bool is_lower = (lane & stride) == 0;
                float a_key   = is_lower ? my_key   : other_key;
                uint  a_index = is_lower ? my_index : other_index;
                float a_score = is_lower ? my_score : other_score;
                float b_key   = is_lower ? other_key   : my_key;
                uint  b_index = is_lower ? other_index : my_index;
                float b_score = is_lower ? other_score : my_score;

                bool lower_wants_better = (lane & sequence) == 0;
                bool b_before_a = laguna_router_key_before(
                    b_key, b_index, a_key, a_index);
                bool a_before_b = laguna_router_key_before(
                    a_key, a_index, b_key, b_index);
                bool swap = lower_wants_better ? b_before_a : a_before_b;
                if (swap) {
                    my_key   = is_lower ? b_key   : a_key;
                    my_index = is_lower ? b_index : a_index;
                    my_score = is_lower ? b_score : a_score;
                }
            }
        }

        // Ranks 0..TOP_K-1 live in lanes 0..TOP_K-1 of simdgroup 0. Run the
        // normalizing sum UNGUARDED so every simd_shuffle source lane is active;
        // only lanes < TOP_K write. The left-fold operand order reproduces the
        // stock `total = scores[i] + total` reduction.
        float total = 0.0f;
        if (normalize) {
            for (uint i = 0; i < TOP_K; ++i) {
                total = simd_shuffle(my_score, ushort(i)) + total;
            }
        }
        if (lane < TOP_K) {
            router_indices[row * TOP_K + lane] = my_index;
            float w = normalize ? (my_score / total) : my_score;
            router_scores[row * TOP_K + lane] = w * scale;
        }
    
// END _router_bitonic_kernel.source
