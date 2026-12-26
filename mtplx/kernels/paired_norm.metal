// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of paired_norm.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ROTARY_WRITE

    for (uint i = 0; i < 4; ++i) {
        const uint j = base + i;
        const T normed = weight[j] * T(float(x[i]) * partials[0]);
        if (j >= ROT) {
            dst[j] = normed;
            continue;
        }
        const uint p = j % (ROT / 2);
        const uint partner = j < ROT / 2 ? j + ROT / 2 : j - ROT / 2;
        const T other = weight[partner] * T(float(src[partner]) * partials[0]);
        const float inverse = metal::exp2(-(float(p) / float(ROT / 2)) * log_base);
        // The stock single-row and multi-row kernels use signed and unsigned positions respectively.
        const float position = ROWS == 1 ? float(offset) : float(uint(offset) + row);
        const float theta = (position * scale) * inverse;
        const float cosine = metal::fast::cos(theta);
        const float sine = metal::fast::sin(theta);
        dst[j] = j < ROT / 2 ? T(float(normed) * cosine - float(other) * sine)
                             : T(float(other) * sine + float(normed) * cosine);
    }

// END _ROTARY_WRITE

// MARK: - _kernel.source

            const uint lane = thread_position_in_threadgroup.x;
            const uint simd = simdgroup_index_in_threadgroup;
            const uint row = threadgroup_position_in_grid.y;
            const uint group = threadgroup_position_in_grid.z;
            const bool query = group < HQ;
            const device T *src = query ? first + (row * HQ + group) * FIRST_STRIDE
                                        : second + (row * HK + group - HQ) * D;
            const device T *weight = query ? first_weight : second_weight;
            const uint output_head = HEAD_MAJOR ? group * ROWS + row : row * (HQ + HK) + group;
            device T *dst = joined + output_head * D;
            threadgroup float partials[32];
            const uint base = lane * 4;
            T x[4];
            float acc = 0;
            for (uint i = 0; i < 4; ++i) {
                x[i] = src[base + i];
                const float value = float(x[i]);
                acc += value * value;
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) partials[simd] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd == 0) {
                const float sum = simd_sum(lane < D / 128 ? partials[lane] : 0.0f);
                if (lane == 0) partials[0] = metal::precise::rsqrt(sum / float(D) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        
// END _kernel.source
