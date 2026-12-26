// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of embedding.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _EMBED

    // One threadgroup a row; thread t owns columns 4t .. 4t + 3 (threads past COLS / 4 own none).
    const uint r = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint GROUPS = THREADS / 32;
    threadgroup float group_sq[32];
    threadgroup float row_scale[1];
    const size_t id = size_t(uint(ids[r]));
    const uint c0 = t * 4;
    const bool owns = c0 + 4 <= uint(COLS);
    T value[4];
    if (owns) {
        if (STORED) {
            constexpr uint PER = 32 / BITS;               // codes a word
            constexpr uint MASK = (1u << BITS) - 1u;
            const uint word = codes[id * (COLS / PER) + c0 / PER];
            const T scale = scales[id * (COLS / G) + c0 / G];
            const T bias = biases[id * (COLS / G) + c0 / G];
            for (uint j = 0; j < 4; ++j) {
                const uint code = (word >> (BITS * ((c0 + j) % PER))) & MASK;
                if (FORM == 0) {
                    value[j] = static_cast<T>(static_cast<float>(scale) * static_cast<float>(code) +
                                              static_cast<float>(bias));
                } else {
                    const T scaled = scale * static_cast<T>(code);
                    value[j] = scaled + bias;
                }
            }
        } else {
            for (uint j = 0; j < 4; ++j) value[j] = table[id * COLS + c0 + j];
        }
    }
    float sq = 0.0f;
    if (owns)
        for (uint j = 0; j < 4; ++j) {
            const float v = static_cast<float>(value[j]);
            sq += v * v;
        }
    sq = simd_sum(sq);
    if (sg == 0) group_sq[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) group_sq[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(group_sq[lane]);
        if (lane == 0)
            row_scale[0] = metal::precise::rsqrt(total / float(COLS) + as_type<float>(uint(EPS)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (owns) {
        const float inv = row_scale[0];
        for (uint j = 0; j < 4; ++j) {
            const T normed = static_cast<T>(static_cast<float>(value[j]) * inv);
            out[size_t(r) * COLS + c0 + j] =
                static_cast<T>(static_cast<float>(gain[c0 + j]) * static_cast<float>(normed));
        }
    }

// END _EMBED
