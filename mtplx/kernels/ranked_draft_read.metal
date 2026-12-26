// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of ranked_draft_read.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _kernel.source

        constexpr uint tile = 2u * get_pack_factor<BITS, 32>();
        const uint lane = thread_index_in_simdgroup;
        const uint first = 2u * (thread_position_in_grid.x / 32u);
        const size_t row0 = size_t(ids[first]) * EB_HEAD_IN;
        const size_t row1 = size_t(ids[first + 1]) * EB_HEAD_IN;
        const device uchar *packed = reinterpret_cast<const device uchar *>(words);
        float a = 0, b = 0;
        for (uint column = lane * tile; column < uint(EB_HEAD_IN); column += 32u * tile) {
            thread float activation[tile];
            const float sum = load_vector<T, float, tile, BITS>(x + column, activation);
            const size_t i = row0 + column, j = row1 + column;
            a += qdot<float, tile, BITS>(packed + i / 8 * BITS, activation,
                                        float(scales[i / GROUP]), float(biases[i / GROUP]), sum);
            b += qdot<float, tile, BITS>(packed + j / 8 * BITS, activation,
                                        float(scales[j / GROUP]), float(biases[j / GROUP]), sum);
        }
        const T left = T(simd_sum(a)), right = T(simd_sum(b));
        if (lane == 0) {
            out[first] = left;
            out[first + 1] = right;
        }
    
// END _kernel.source
