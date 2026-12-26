// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of draft_input_norms.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _wide_kernel.source

            const uint lane = thread_position_in_threadgroup.x;
            const uint simd = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            const uint group = threadgroup_position_in_grid.z;
            const bool is_first = group == 0;
            const device T *src = (is_first ? first : second) + row * D;
            const device T *weight = is_first ? first_weight : second_weight;
            device T *dst = joined + (row * 2 + group) * D;
            threadgroup float partials[GROUPS];
            T x[STRIPS][4];
            float acc = 0.0f;
            for (uint strip = 0; strip < STRIPS; ++strip) {
                const uint base = (strip * THREADS + lane) * 4;
                if (base >= D) break;
                for (uint i = 0; i < 4; ++i) {
                    const T val = src[base + i];
                    x[strip][i] = val;
                    const float v = float(val);
                    acc += v * v;
                }
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) partials[simd] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0) {
                const float sum = simd_sum(lane < GROUPS ? partials[lane] : 0.0f);
                if (lane == 0) partials[0] = metal::precise::rsqrt(sum / float(D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint strip = 0; strip < STRIPS; ++strip) {
                const uint base = (strip * THREADS + lane) * 4;
                if (base >= D) break;
                for (uint i = 0; i < 4; ++i) {
                    dst[base + i] = weight[base + i] * T(float(x[strip][i]) * partials[0]);
                }
            }
        
// END _wide_kernel.source
