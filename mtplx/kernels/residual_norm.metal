// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of residual_norm.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _kernel.source

            const uint lane = thread_position_in_threadgroup.x;
            const uint feature = 4 * lane;
            const uint start = threadgroup_position_in_grid.y * WIDTH;
            const uint warp = simdgroup_index_in_threadgroup;
            threadgroup float partial[GROUPS];
            T row[STRIPS][4];
            float squares = 0;
            for (uint strip = 0; strip < STRIPS; ++strip) {
                uint col = strip * THREADS * 4 + feature;
                if (col >= WIDTH) break;
                for (uint j = 0; j < 4; ++j) {
                    T value = left[start + col + j] + right[start + col + j];
                    row[strip][j] = value;
                    float v = float(value);
                    squares += v * v;
                }
            }
            float sum = simd_sum(squares);
            if (thread_index_in_simdgroup == 0) partial[warp] = sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0) {
                float total = simd_sum(lane < GROUPS ? partial[lane] : 0.0f);
                if (lane == 0) partial[0] = metal::precise::rsqrt(total / float(WIDTH) + epsilon);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint strip = 0; strip < STRIPS; ++strip) {
                uint col = strip * THREADS * 4 + feature;
                if (col >= WIDTH) break;
                for (uint j = 0; j < 4; ++j) {
                    T v = row[strip][j];
                    added[start + col + j] = v;
                    normalized[start + col + j] = weight[col + j] * T(float(v) * partial[0]);
                }
            }
        
// END _kernel.source
