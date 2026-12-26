// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of split_lm_head.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _split_vocab_merge_kernel.source

        uint col = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        uint num_rows = meta[0];
        uint vocab_size = meta[1];
        if (row >= num_rows || col >= vocab_size) {
            return;
        }
        uint hot_count = meta[2];
        uint cold_count = meta[3];
        uint pos = row_positions[col];
        T val = (pos < hot_count)
            ? y_hot[size_t(row) * size_t(hot_count) + size_t(pos)]
            : y_cold[size_t(row) * size_t(cold_count) + size_t(pos - hot_count)];
        out[size_t(row) * size_t(vocab_size) + size_t(col)] = val;
    
// END _split_vocab_merge_kernel.source
