// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_expert_rows.py. Each piece between MARK and END reaches Metal exactly as written.
// In front of the second one stands MLX's header with its Sigmoid and Multiply functors.

// MARK: - stretches.source
    // The rows come sorted by expert. A stretch begins at every ROWS-th row of an expert; counting the beginnings before it gives its place.
    threadgroup uint part[8];
    const uint rows = uint(experts_shape[0]), each = (rows + 255u) / 256u, group = simdgroup_index_in_threadgroup;
    const uint from = metal::min(thread_position_in_threadgroup.x * each, rows), to = metal::min(from + each, rows);
    const auto begins = [&](const uint i) {
        uint low = 0u, high = i;  // to the first row of this expert
        while (low < high) {
            const uint middle = (low + high) / 2u;
            if (experts[middle] < experts[i]) low = middle + 1u; else high = middle;
        }
        return (i - low) % uint(ROWS) == 0u;
    };
    uint mine = 0u;
    for (uint i = from; i < to; ++i) mine += begins(i) ? 1u : 0u;
    uint place = metal::simd_prefix_exclusive_sum(mine), all = 0u;
    const uint sum = metal::simd_sum(mine);
    if (thread_index_in_simdgroup == 0u) part[group] = sum;
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint p = 0u; p < 8u; ++p) {
        place += p < group ? part[p] : 0u;
        all += part[p];
    }
    for (uint i = from; i < to; ++i) {
        if (!begins(i)) continue;
        uint count = 1u;
        while (count < uint(ROWS) && i + count < rows && experts[i + count] == experts[i]) ++count;
        stretches[2u * place] = i;
        stretches[2u * place + 1u] = experts[i] | (count << 16);
        ++place;
    }
    if (thread_position_in_threadgroup.x == 0u) stretch_count[0] = all;
// END stretches.source

// MARK: - rows.source
    // MLX adds one row up like this: a lane owns every 32nd run of VALUES columns; run by run it adds its codes times its activations,
    // then scale times that plus bias times the sum of the activations; at the end the 32 lanes are added. Here one SIMD group does it
    // for up to ROWS rows of an expert and OUTS rows of its weights at once: codes are loaded and unpacked once for all of them.
    constexpr int VALUES = BITS == 8 ? 8 : 16, RUN = 32 * VALUES, SPAN = PAIR ? OUTS / 2 : OUTS;
    const uint stretch = threadgroup_position_in_grid.y, lane = thread_index_in_simdgroup;
    if (stretch >= stretch_count[0]) return;
    const uint row0 = stretches[2u * stretch], expert = stretches[2u * stretch + 1u] & 0xFFFFu;
    const int rows = int(stretches[2u * stretch + 1u] >> 16);
    const uint out0 = (threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup) * uint(SPAN);

    uint from[ROWS], code0[OUTS], factor0[OUTS];  // 32 bit distances from the start of a buffer: registers are what this kernel lives on
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < ROWS; ++r) {
        const uint sorted = row0 + uint(metal::min(r, rows - 1));
        from[r] = (MAPPED ? row_map[sorted] : sorted) * uint(KD) + lane * uint(VALUES);
    }
    STEEL_PRAGMA_UNROLL
    for (int o = 0; o < OUTS; ++o) {
        const uint line = expert * uint(ND) + out0 + uint(PAIR && o >= SPAN ? ND / 2 + o - SPAN : o);
        code0[o] = line * uint(KD * BITS / 32) + lane * 2u;  // eight codes of 8 bits, or sixteen of 4, are two words
        factor0[o] = line * uint(KD / GS) + lane * uint(VALUES) / uint(GS);
    }

    float total[ROWS][OUTS];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < ROWS * OUTS; ++i) total[i / OUTS][i % OUTS] = 0.0f;
    for (uint run = 0u; run < uint(KD / RUN); ++run) {
        float in[ROWS][VALUES], in_sum[ROWS];
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < ROWS; ++r) {
            in_sum[r] = 0.0f;
            STEEL_PRAGMA_UNROLL
            for (int q = 0; q < VALUES; q += 4) {
                const vec<T, 4> v = *reinterpret_cast<const device vec<T, 4>*>(x + (from[r] + run * uint(RUN) + uint(q)));
                STEEL_PRAGMA_UNROLL
                for (int c = 0; c < 4; ++c) in[r][q + c] = float(v[c]);
                if constexpr (BITS == 8) {
                    STEEL_PRAGMA_UNROLL
                    for (int c = 0; c < 4; ++c) in_sum[r] += v[c];
                } else {
                    in_sum[r] += v[0] + v[1] + v[2] + v[3];
                }
            }
        }
        STEEL_PRAGMA_UNROLL
        for (int o = 0; o < OUTS; ++o) {
            const uint2 codes = uint2(*reinterpret_cast<const device packed_uint2*>(w + (code0[o] + run * uint(RUN * BITS / 32))));
            const float scale = float(scales[factor0[o] + run * uint(RUN / GS)]), bias = float(biases[factor0[o] + run * uint(RUN / GS)]);
            // A half whose low bits are a code c is c * 2^-24: a mask makes two of them ready to multiply, and the scale takes 2^24 back.
            const float unit = scale * 16777216.0f;
            float code[VALUES];
            STEEL_PRAGMA_UNROLL
            for (int h = 0; h < 2; ++h) {
                STEEL_PRAGMA_UNROLL
                for (int n = 0; n < VALUES / 4; ++n) {
                    const half2 two = as_type<half2>((codes[h] >> (BITS * n)) & (BITS == 8 ? 0x00FF00FFu : 0x000F000Fu));
                    code[h * VALUES / 2 + n] = float(two.x);
                    code[h * VALUES / 2 + VALUES / 4 + n] = float(two.y);
                }
            }
            STEEL_PRAGMA_UNROLL
            for (int r = 0; r < ROWS; ++r) {
                if (r >= rows) continue;
                float part = 0.0f;
                STEEL_PRAGMA_UNROLL
                for (int q = 0; q < VALUES; q += BITS == 8 ? 1 : 4) {
                    if constexpr (BITS == 8) part += in[r][q] * code[q];
                    else part += in[r][q] * code[q] + in[r][q + 1] * code[q + 1] + in[r][q + 2] * code[q + 2] + in[r][q + 3] * code[q + 3];
                }
                total[r][o] += unit * part + in_sum[r] * bias;
            }
        }
    }

    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < ROWS; ++r) {
        if (r >= rows) continue;
        device T* out = y + (size_t(row0 + uint(r)) * size_t(PAIR ? ND / 2 : ND) + size_t(out0));
        STEEL_PRAGMA_UNROLL
        for (int o = 0; o < SPAN; ++o) {
            T value = static_cast<T>(metal::simd_sum(total[r][o]));
            if constexpr (PAIR) {  // silu(gate) * up, rounded after each step as MLX's own chain rounds
                const T up = static_cast<T>(metal::simd_sum(total[r][OUTS / 2 + o]));
                value = Multiply()(Multiply()(value, Sigmoid()(value)), up);
                if constexpr (WEIGHTED) value = Multiply()(value, row_weights[row0 + uint(r)]);
            }
            if (lane == 0u) out[o] = value;
        }
    }
// END rows.source
