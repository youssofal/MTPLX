// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_prefill_router.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ROUTER_SELECT_EPILOGUE

        tg_score[lid] = score;
        tg_choice[lid] = score + correction_bias[lid];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0; k < TOP_K; ++k) {
            red_val[lid] = tg_choice[lid];
            red_idx[lid] = lid;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = NUM_EXPERTS / 2; stride > 0; stride >>= 1) {
                if (lid < stride) {
                    float mine = red_val[lid];
                    float theirs = red_val[lid + stride];
                    uint mine_idx = red_idx[lid];
                    uint their_idx = red_idx[lid + stride];
                    // Ties resolve toward the lower expert index.
                    if (theirs > mine || (theirs == mine && their_idx < mine_idx)) {
                        red_val[lid] = theirs;
                        red_idx[lid] = their_idx;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (lid == 0) {
                sel_idx[k] = red_idx[0];
                sel_score[k] = tg_score[red_idx[0]];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (lid == sel_idx[k]) {
                tg_choice[lid] = -metal::numeric_limits<float>::infinity();
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lid == 0) {
            float total = 0.0f;
            for (uint k = 0; k < TOP_K; ++k) {
                total += sel_score[k];
            }
            float invsum = (total == 0.0f) ? 0.0f : (1.0f / total);
            for (uint k = 0; k < TOP_K; ++k) {
                indices[row * TOP_K + k] = sel_idx[k];
                weights[row * TOP_K + k] =
                    normalize ? (sel_score[k] * invsum * scale)
                              : (sel_score[k] * scale);
            }
        }

// END _ROUTER_SELECT_EPILOGUE
