// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_m4_routed_glu.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Portions of this file are adapted from MLX.
// Copyright (c) 2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// MARK: - _SOURCE

    const uint output_tile = threadgroup_position_in_grid.x;
    const uint selected = threadgroup_position_in_grid.y;
    const uint simd_group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint output_base =
        output_tile * OUTPUTS_PER_THREADGROUP
        + simd_group * OUTPUTS_PER_SIMD;
    const uint row = selected / TOP_K;
    const uint expert = expert_ids[selected];

    const device bfloat* x = value + row * HIDDEN
        + lane * VALUES_PER_THREAD;
    const size_t expert_weight_base =
        (size_t)expert * FUSED_OUTPUTS * WEIGHT_BYTES_PER_ROW;
    const size_t expert_metadata_base =
        (size_t)expert * FUSED_OUTPUTS * GROUPS_PER_ROW;
    const device uchar* gate_weights = (const device uchar*)weights
        + expert_weight_base
        + (size_t)output_base * WEIGHT_BYTES_PER_ROW
        + lane * (VALUES_PER_THREAD / 2);
    const device uchar* up_weights = (const device uchar*)weights
        + expert_weight_base
        + (size_t)(INTERMEDIATE + output_base) * WEIGHT_BYTES_PER_ROW
        + lane * (VALUES_PER_THREAD / 2);
    const device bfloat* gate_scales = scales
        + expert_metadata_base
        + (size_t)output_base * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);
    const device bfloat* gate_biases = biases
        + expert_metadata_base
        + (size_t)output_base * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);
    const device bfloat* up_scales = scales
        + expert_metadata_base
        + (size_t)(INTERMEDIATE + output_base) * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);
    const device bfloat* up_biases = biases
        + expert_metadata_base
        + (size_t)(INTERMEDIATE + output_base) * GROUPS_PER_ROW
        + lane / (GROUP_SIZE / VALUES_PER_THREAD);

    float gate_result[OUTPUTS_PER_SIMD] = {0.0f};
    float up_result[OUTPUTS_PER_SIMD] = {0.0f};
    for (uint k = 0; k < HIDDEN; k += BLOCK_SIZE) {
        float x_thread[VALUES_PER_THREAD];
        const float sum = load_q4_vector(x, x_thread);
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
            gate_result[out] += qdot_q4(
                gate_weights + out * WEIGHT_BYTES_PER_ROW,
                x_thread,
                float(gate_scales[out * GROUPS_PER_ROW]),
                float(gate_biases[out * GROUPS_PER_ROW]),
                sum);
            up_result[out] += qdot_q4(
                up_weights + out * WEIGHT_BYTES_PER_ROW,
                x_thread,
                float(up_scales[out * GROUPS_PER_ROW]),
                float(up_biases[out * GROUPS_PER_ROW]),
                sum);
        }
        x += BLOCK_SIZE;
        gate_weights += BLOCK_SIZE / 2;
        up_weights += BLOCK_SIZE / 2;
        gate_scales += BLOCK_SIZE / GROUP_SIZE;
        gate_biases += BLOCK_SIZE / GROUP_SIZE;
        up_scales += BLOCK_SIZE / GROUP_SIZE;
        up_biases += BLOCK_SIZE / GROUP_SIZE;
    }

    for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
        gate_result[out] = simd_sum(gate_result[out]);
        up_result[out] = simd_sum(up_result[out]);
    }
    if (lane == 0) {
        for (uint out = 0; out < OUTPUTS_PER_SIMD; ++out) {
            bfloat gate_value = bfloat(gate_result[out]);
            bfloat up_value = bfloat(up_result[out]);
            auto sigmoid_y = 1 / (1 + metal::exp(metal::abs(gate_value)));
            bfloat sigmoid_value = gate_value < bfloat(0.0f)
                ? bfloat(sigmoid_y) : bfloat(1 - sigmoid_y);
            bfloat silu = bfloat(gate_value * sigmoid_value);
            routed_h[selected * INTERMEDIATE + output_base + out] =
                bfloat(silu * up_value);
        }
    }

// END _SOURCE
