// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of logits_topk.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _tile_topk_kernel.source

        const int tile = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        const int tid = int(thread_position_in_threadgroup.x);
        const int rows = int(row_count);
        const int vocab = int(vocab_size);
        const int base = tile * TILE;

        threadgroup float values[TILE];
        threadgroup int indices[TILE];

        float value = -INFINITY;
        int index = -1;
        if (row < rows && tid < TILE) {
            int vocab_index = base + tid;
            if (vocab_index < vocab) {
                value = float(logits[row * vocab + vocab_index]) / float(temperature);
                index = vocab_index;
            }
        }
        values[tid] = value;
        indices[tid] = index;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0) {
            float top_values[TOPK];
            int top_indices[TOPK];
            for (int k = 0; k < TOPK; ++k) {
                top_values[k] = -INFINITY;
                top_indices[k] = -1;
            }
            for (int item = 0; item < TILE; ++item) {
                float candidate = values[item];
                int candidate_index = indices[item];
                if (candidate_index < 0) {
                    continue;
                }
                for (int pos = 0; pos < TOPK; ++pos) {
                    if (
                        candidate > top_values[pos]
                        || (candidate == top_values[pos] && candidate_index < top_indices[pos])
                    ) {
                        for (int shift = TOPK - 1; shift > pos; --shift) {
                            top_values[shift] = top_values[shift - 1];
                            top_indices[shift] = top_indices[shift - 1];
                        }
                        top_values[pos] = candidate;
                        top_indices[pos] = candidate_index;
                        break;
                    }
                }
            }
            const int out_base = (row * int(threadgroups_per_grid.x) + tile) * TOPK;
            for (int k = 0; k < TOPK; ++k) {
                tile_values[out_base + k] = top_values[k];
                tile_indices[out_base + k] = top_indices[k];
            }
            tile_max[row * int(threadgroups_per_grid.x) + tile] = top_values[0];
        }
    
// END _tile_topk_kernel.source

// MARK: - _tile_exp_sum_kernel.source

        const int tile = int(threadgroup_position_in_grid.x);
        const int row = int(threadgroup_position_in_grid.y);
        const int tid = int(thread_position_in_threadgroup.x);
        const int rows = int(row_count);
        const int vocab = int(vocab_size);
        const int base = tile * TILE;

        threadgroup float partials[TILE];
        float value = 0.0f;
        if (row < rows && tid < TILE) {
            int vocab_index = base + tid;
            if (vocab_index < vocab) {
                float scaled = float(logits[row * vocab + vocab_index]) / float(temperature);
                value = fast::exp(scaled - float(global_max[row]));
            }
        }
        partials[tid] = value;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int stride = TILE / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                partials[tid] += partials[tid + stride];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            tile_sums[row * int(threadgroups_per_grid.x) + tile] = partials[0];
        }
    
// END _tile_exp_sum_kernel.source
