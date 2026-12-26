// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of cohort.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _GROUP

    constexpr uint pairs = Rows * TopK;
    constexpr uint simds = (pairs + 31) / 32;
    threadgroup uint ids_by_pair[pairs];
    threadgroup uint leaders_per_simd[simds];
    const uint pair = thread_position_in_threadgroup.x;
    const uint simd = simdgroup_index_in_threadgroup;
    if (pair < pairs) {
        ids_by_pair[pair] = ids[pair];
        for (uint i = 0; i < Rows + 2; ++i) groups[pair * (Rows + 2) + i] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    bool first = pair < pairs;
    if (first) {
        uint earlier = 0;
        for (uint i = 0; i < pair; ++i) {
            earlier += uint(ids_by_pair[i] == ids_by_pair[pair]);
        }
        first = (earlier % Rows) == 0;
    }
    uint rank = simd_prefix_exclusive_sum(uint(first));
    const uint local_count = simd_sum(uint(first));
    if (thread_index_in_simdgroup == 0) leaders_per_simd[simd] = local_count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < simd; ++i) rank += leaders_per_simd[i];
    if (pair == 0) {
        uint count = 0;
        for (uint i = 0; i < simds; ++i) count += leaders_per_simd[i];
        grids[0] = (GateOutputs + 7) / 8; grids[1] = count; grids[2] = 1;
        grids[3] = (DownOutputs + 7) / 8; grids[4] = count; grids[5] = 1;
    }
    if (first) {
        const uint base = rank * (Rows + 2);
        uint count = 0;
        groups[base + 1] = pair;
        for (uint i = pair; i < pairs && count < Rows; ++i) {
            if (ids_by_pair[i] == ids_by_pair[pair]) groups[base + 2 + count++] = i;
        }
        groups[base] = count;
    }

// END _GROUP

// MARK: - _PROJECT

    constexpr uint values = get_pack_factor<Bits, 32>() * Packs;
    constexpr uint bytes = get_bytes_per_pack<Bits, 32>() * Packs;
    const uint expert_tile = threadgroup_position_in_grid.y;
    if (expert_tile >= live_grid[1]) return;
    const uint group = expert_tile * (Rows + 2);
    const uint leader = groups[group + 1];
    const uint count = groups[group];
    if (count == 0) return;
    const uint sg = simdgroup_index_in_threadgroup % 2u;
    const uint lane = thread_index_in_simdgroup;
    const uint first_output = threadgroup_position_in_grid.x * 8 + sg * 4;
    if (first_output >= Outputs) return;
    const size_t expert = size_t(ids[leader]);
    const size_t matrix_row = expert * Outputs + first_output;
    const device uchar *packed = reinterpret_cast<const device uchar *>(weights)
                                 + matrix_row * (Inputs * Bits / 8);
    const size_t scale_row = matrix_row * (Inputs / GroupSize);

    if (count == 1) {
        const uint pos = groups[group + 2];
        const device T *input = x + size_t(PerPair ? pos : pos / TopK) * Inputs;
        device T *output = y + size_t(pos) * Outputs;
        const size_t expert_weights = expert * (size_t(Outputs) * Inputs * Bits / 32);
        const size_t expert_groups = expert * (size_t(Outputs) * Inputs / GroupSize);
        const uint3 tile = uint3(0, threadgroup_position_in_grid.x, 0);
        if (Fast)
            qmv_fast_impl<T, GroupSize, Bits>(weights + expert_weights, scales + expert_groups,
                biases + expert_groups, input, output, CohortInputs, CohortOutputs, tile, sg, lane);
        else
            qmv_impl<T, GroupSize, Bits>(weights + expert_weights, scales + expert_groups,
                biases + expert_groups, input, output, CohortInputs, CohortOutputs, tile, sg, lane);
    } else {
        float partial[Rows][4] = {};
        for (uint k = lane * values; k < Inputs; k += 32 * values) {
            alignas(4) uchar tile[4][bytes];
            float scale[4], bias[4];
            for (uint o = 0; o < 4; ++o) {
                const size_t address = o * (Inputs * Bits / 8) + k * Bits / 8;
                for (uint i = 0; i < bytes; ++i) tile[o][i] = packed[address + i];
                const size_t at = scale_row + o * (Inputs / GroupSize) + k / GroupSize;
                scale[o] = float(scales[at]);
                bias[o] = float(biases[at]);
            }
            for (uint member = 0; member < count; ++member) {
                const uint pos = groups[group + 2 + member];
                const size_t input_row = PerPair ? pos : pos / TopK;
                float inputs[values];
                const float sum = load_vector<T, float, values, Bits>(x + input_row * Inputs + k, inputs);
                for (uint o = 0; o < 4; ++o)
                    partial[member][o] += cohort_dot<float, values, Bits>(tile[o], inputs, scale[o], bias[o], sum);
            }
        }
        for (uint member = 0; member < count; ++member) {
            const size_t base = size_t(groups[group + 2 + member]) * Outputs + first_output;
            for (uint o = 0; o < 4; ++o) {
                const float product = simd_sum(partial[member][o]);
                if (lane == 0 && first_output + o < Outputs) y[base + o] = T(product);
            }
        }
    }

// END _PROJECT
