// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of head.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _PROJECT

            uint lane = thread_index_in_simdgroup;
            uint row = thread_position_in_grid.x / 32;
            uint first = thread_position_in_grid.y * PANEL_ROWS;
            float sums[PANEL_ROWS] = {};
            for (uint column = lane; column < WIDTH; column += 32) {
                float coefficient = float(weight[row * WIDTH + column]);
                for (uint t = 0; t < PANEL_ROWS; ++t)
                    sums[t] = fma(float(states[(first + t) * WIDTH + column]), coefficient, sums[t]);
            }
            for (uint t = 0; t < PANEL_ROWS; ++t) {
                float score = simd_sum(sums[t]);
                if (lane == 0) scores[(first + t) * VOCAB + row] = score;
            }
        
// END _PROJECT
