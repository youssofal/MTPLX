// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of a3b_whole_moe.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _stage1_source.prologue

        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint row = threadgroup_position_in_grid.x;

        threadgroup bfloat router_logits[ROWS * EXPERTS];
        threadgroup float simd_max_values[8];
        threadgroup float simd_sum_values[8];
        threadgroup float local_probabilities[64];
        threadgroup int local_indices[64];
        threadgroup float merged_probabilities[TOP_K];
        threadgroup int merged_indices[TOP_K];
    
// END _stage1_source.prologue

// MARK: - _stage1_source.finalize

        threadgroup_barrier(mem_flags::mem_threadgroup);

        float local_logit = float(router_logits[row * EXPERTS + tid]);
        float local_maximum = simd_max(local_logit);
        if (lane == 0) {
            simd_max_values[simd_gid] = local_maximum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float maximum_candidate = lane < 8 ? simd_max_values[lane] : -INFINITY;
        float row_max_val = simd_max(maximum_candidate);

        float probability = metal::exp(local_logit - row_max_val);
        float local_sum = simd_sum(probability);
        if (lane == 0) {
            simd_sum_values[simd_gid] = local_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_candidate = lane < 8 ? simd_sum_values[lane] : 0.0f;
        float row_sum_val = simd_sum(sum_candidate);

        bfloat rounded_probability = bfloat(probability / row_sum_val);
        float candidate_probability = float(rounded_probability);
        int candidate_index = int(tid);
        for (int rank = 0; rank < int(TOP_K); ++rank) {
            float winner_probability = simd_max(candidate_probability);
            float winner_index_value = simd_max(
                candidate_probability == winner_probability
                    ? float(candidate_index)
                    : -1.0f);
            int winner_index = int(winner_index_value);
            if (lane == 0) {
                int destination = int(simd_gid * TOP_K) + rank;
                local_probabilities[destination] = winner_probability;
                local_indices[destination] = winner_index;
            }
            if (candidate_index == winner_index) {
                candidate_probability = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_gid == 0) {
            int slot0 = int(lane);
            int slot1 = int(lane) + 32;
            float probability0 = local_probabilities[slot0];
            float probability1 = local_probabilities[slot1];
            int index0 = local_indices[slot0];
            int index1 = local_indices[slot1];

            for (int rank = 0; rank < int(TOP_K); ++rank) {
                bool take1 = probability1 > probability0
                    || (probability1 == probability0 && index1 > index0);
                float lane_probability = take1 ? probability1 : probability0;
                int lane_index = take1 ? index1 : index0;
                float winner_probability = simd_max(lane_probability);
                float winner_index_value = simd_max(
                    lane_probability == winner_probability
                        ? float(lane_index)
                        : -1.0f);
                int winner_index = int(winner_index_value);
                if (lane == 0) {
                    merged_probabilities[rank] = winner_probability;
                    merged_indices[rank] = winner_index;
                }
                if (lane_index == winner_index) {
                    if (take1) {
                        probability1 = -INFINITY;
                    } else {
                        probability0 = -INFINITY;
                    }
                }
            }

            if (lane == 0) {
                bfloat rounded_denominator = bfloat(0.0f);
                for (int output_rank = 0; output_rank < int(TOP_K); ++output_rank) {
                    rounded_denominator = bfloat(
                        float(rounded_denominator)
                        + merged_probabilities[TOP_K - 1 - output_rank]);
                }
                for (int output_rank = 0; output_rank < int(TOP_K); ++output_rank) {
                    int source_rank = int(TOP_K) - 1 - output_rank;
                    int destination = int(row * TOP_K) + output_rank;
                    expert_ids[destination] = uint(merged_indices[source_rank]);
                    route_scores[destination] = bfloat(
                        merged_probabilities[source_rank]
                        / float(rounded_denominator));
                }
            }
        }
    
// END _stage1_source.finalize

// MARK: - _target_m2_stage1_projection_source

        constexpr uint ROUTER_GROUP = 64;
        constexpr uint Q8_VALUES_PER_LANE = 8;
        constexpr uint Q8_BLOCK = Q8_VALUES_PER_LANE * 32;
        constexpr uint OUTPUT_EXPERTS_PER_GROUP = 8 * 4;

        uint lane = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint expert_tile = threadgroup_position_in_grid.x;

        // qdot8_affine: each output-column threadgroup owns 32 experts and
        // both exact M2 rows, so every router weight feeds both row results.
        {
            const device uchar* weights =
                reinterpret_cast<const device uchar*>(router_weight);
            float router_result[ROWS][4];
            for (uint row = 0; row < ROWS; ++row) {
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    router_result[row][result_index] = 0.0f;
                }
            }
            uint expert_base = expert_tile * OUTPUT_EXPERTS_PER_GROUP
                + simd_gid * 4;
            for (uint k_block = 0; k_block < HIDDEN; k_block += Q8_BLOCK) {
                uint k_lane = k_block + lane * Q8_VALUES_PER_LANE;
                float input_values[ROWS][Q8_VALUES_PER_LANE];
                float input_sum[ROWS] = {};
                for (uint row = 0; row < ROWS; ++row) {
                    for (uint item = 0; item < Q8_VALUES_PER_LANE; ++item) {
                        float input_value = float(
                            value[row * HIDDEN + k_lane + item]);
                        input_values[row][item] = input_value;
                        input_sum[row] += input_value;
                    }
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint expert = expert_base + result_index;
                    uint weight_base = expert * HIDDEN + k_lane;
                    uint metadata_index = expert * (HIDDEN / ROUTER_GROUP)
                        + k_lane / ROUTER_GROUP;
                    float scale = float(router_scales[metadata_index]);
                    float bias = float(router_biases[metadata_index]);
                    float quantized_dot[ROWS] = {};
                    for (uint item = 0; item < Q8_VALUES_PER_LANE; ++item) {
                        uchar packed_weight = weights[weight_base + item];
                        for (uint row = 0; row < ROWS; ++row) {
                            quantized_dot[row] += input_values[row][item]
                                * float(packed_weight);
                        }
                    }
                    for (uint row = 0; row < ROWS; ++row) {
                        router_result[row][result_index] +=
                            scale * quantized_dot[row] + input_sum[row] * bias;
                    }
                }
            }
            for (uint row = 0; row < ROWS; ++row) {
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    float reduced = simd_sum(router_result[row][result_index]);
                    if (lane == 0) {
                        uint expert = expert_base + result_index;
                        router_logits[row * EXPERTS + expert] = bfloat(reduced);
                    }
                }
            }
        }

        // The shared scalar projection has the same weights for both rows.
        // Keep both partials live and consume each q8 byte once.
        {
            const device uchar* weights =
                reinterpret_cast<const device uchar*>(shared_gate_weight);
            float shared_partial[ROWS] = {};
            if (expert_tile == 0 && simd_gid == 0) {
                for (uint k_block = 0; k_block < HIDDEN; k_block += Q8_BLOCK) {
                    uint k_lane = k_block + lane * Q8_VALUES_PER_LANE;
                    float input_sum[ROWS] = {};
                    float quantized_dot[ROWS] = {};
                    uint metadata_index = k_lane / ROUTER_GROUP;
                    float scale = float(shared_gate_scales[metadata_index]);
                    float bias = float(shared_gate_biases[metadata_index]);
                    for (uint item = 0; item < Q8_VALUES_PER_LANE; ++item) {
                        uchar packed_weight = weights[k_lane + item];
                        for (uint row = 0; row < ROWS; ++row) {
                            float input_value = float(
                                value[row * HIDDEN + k_lane + item]);
                            input_sum[row] += input_value;
                            quantized_dot[row] += input_value * float(packed_weight);
                        }
                    }
                    for (uint row = 0; row < ROWS; ++row) {
                        shared_partial[row] +=
                            scale * quantized_dot[row] + input_sum[row] * bias;
                    }
                }
                for (uint row = 0; row < ROWS; ++row) {
                    float shared_reduced = simd_sum(shared_partial[row]);
                    if (lane == 0) {
                        shared_gate[row] = bfloat(shared_reduced);
                    }
                }
            }
        }

    
// END _target_m2_stage1_projection_source

// MARK: - _target_m2_stage1_finalizer_source

        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd_gid = simdgroup_index_in_threadgroup;

        threadgroup bfloat probabilities[ROWS * EXPERTS];
        threadgroup float simd_values[8];
        threadgroup float local_probabilities[64];
        threadgroup int local_indices[64];
        threadgroup float merged_probabilities[TOP_K];
        threadgroup int merged_indices[TOP_K];

        // The top-k scratch is reused sequentially by the rows. Redundant
        // simd_values[0] relay barriers are removed because every simdgroup
        // already computes the identical simd_max / simd_sum in registers
        // (10 -> 6 barriers per row, bit-for-bit identical).
        for (uint row = 0; row < ROWS; ++row) {
            float local_logit = float(router_logits[row * EXPERTS + tid]);
            float local_maximum = simd_max(local_logit);
            if (lane == 0) {
                simd_values[simd_gid] = local_maximum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float maximum_candidate = lane < 8 ? simd_values[lane] : -INFINITY;
            float row_max_val = simd_max(maximum_candidate);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float probability = metal::exp(local_logit - row_max_val);
            float local_sum = simd_sum(probability);
            if (lane == 0) {
                simd_values[simd_gid] = local_sum;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sum_candidate = lane < 8 ? simd_values[lane] : 0.0f;
            float row_sum_val = simd_sum(sum_candidate);
            probabilities[row * EXPERTS + tid] = bfloat(
                probability / row_sum_val);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float candidate_probability = float(
                probabilities[row * EXPERTS + tid]);
            int candidate_index = int(tid);
            for (int rank = 0; rank < int(TOP_K); ++rank) {
                float winner_probability = simd_max(candidate_probability);
                float winner_index_value = simd_max(
                    candidate_probability == winner_probability
                        ? float(candidate_index)
                        : -1.0f);
                int winner_index = int(winner_index_value);
                if (lane == 0) {
                    int destination = int(simd_gid * TOP_K) + rank;
                    local_probabilities[destination] = winner_probability;
                    local_indices[destination] = winner_index;
                }
                if (candidate_index == winner_index) {
                    candidate_probability = -INFINITY;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (simd_gid == 0) {
                int slot0 = int(lane);
                int slot1 = int(lane) + 32;
                float probability0 = local_probabilities[slot0];
                float probability1 = local_probabilities[slot1];
                int index0 = local_indices[slot0];
                int index1 = local_indices[slot1];

                for (int rank = 0; rank < int(TOP_K); ++rank) {
                    bool take1 = probability1 > probability0
                        || (probability1 == probability0 && index1 > index0);
                    float lane_probability = take1 ? probability1 : probability0;
                    int lane_index = take1 ? index1 : index0;
                    float winner_probability = simd_max(lane_probability);
                    float winner_index_value = simd_max(
                        lane_probability == winner_probability
                            ? float(lane_index)
                            : -1.0f);
                    int winner_index = int(winner_index_value);
                    if (lane == 0) {
                        merged_probabilities[rank] = winner_probability;
                        merged_indices[rank] = winner_index;
                    }
                    if (lane_index == winner_index) {
                        if (take1) {
                            probability1 = -INFINITY;
                        } else {
                            probability0 = -INFINITY;
                        }
                    }
                }

                if (lane == 0) {
                    bfloat rounded_denominator = bfloat(0.0f);
                    for (int output_rank = 0; output_rank < int(TOP_K); ++output_rank) {
                        rounded_denominator = bfloat(
                            float(rounded_denominator)
                            + merged_probabilities[TOP_K - 1 - output_rank]);
                    }
                    for (int output_rank = 0; output_rank < int(TOP_K); ++output_rank) {
                        int source_rank = int(TOP_K) - 1 - output_rank;
                        int destination = int(row * TOP_K) + output_rank;
                        expert_ids[destination] = uint(merged_indices[source_rank]);
                        route_scores[destination] = bfloat(
                            merged_probabilities[source_rank]
                            / float(rounded_denominator));
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    
// END _target_m2_stage1_finalizer_source

// MARK: - _target_stage1_projection

        constexpr uint ROUTER_GROUP = 64;
        constexpr uint Q8_VALUES_PER_LANE = 8;
        constexpr uint Q8_BLOCK = Q8_VALUES_PER_LANE * 32;

        // qdot8_affine: preserve the accepted q8 QMV lane decomposition.
        float router_result[4];
        for (uint subtile = 0; subtile < 8; ++subtile) {
            for (uint result_index = 0; result_index < 4; ++result_index) {
                router_result[result_index] = 0.0f;
            }
            uint expert_base = subtile * 32 + simd_gid * 4;
            for (uint k_block = 0; k_block < HIDDEN; k_block += Q8_BLOCK) {
                uint k_lane = k_block + lane * Q8_VALUES_PER_LANE;
                float input_values[Q8_VALUES_PER_LANE];
                float input_sum = 0.0f;
                for (uint item = 0; item < Q8_VALUES_PER_LANE; ++item) {
                    float input_value = float(value[row * HIDDEN + k_lane + item]);
                    input_values[item] = input_value;
                    input_sum += input_value;
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint expert = expert_base + result_index;
                    uint weight_base = expert * HIDDEN + k_lane;
                    uint metadata_index = expert * (HIDDEN / ROUTER_GROUP)
                        + k_lane / ROUTER_GROUP;
                    float scale = float(router_scales[metadata_index]);
                    float bias = float(router_biases[metadata_index]);
                    float quantized_dot = 0.0f;
                    const device uchar* weights =
                        reinterpret_cast<const device uchar*>(router_weight);
                    for (uint item = 0; item < Q8_VALUES_PER_LANE; ++item) {
                        quantized_dot += input_values[item]
                            * float(weights[weight_base + item]);
                    }
                    router_result[result_index] +=
                        scale * quantized_dot + input_sum * bias;
                }
            }
            for (uint result_index = 0; result_index < 4; ++result_index) {
                float reduced = simd_sum(router_result[result_index]);
                if (lane == 0) {
                    uint expert = expert_base + result_index;
                    router_logits[row * EXPERTS + expert] = bfloat(reduced);
                }
            }
        }

        float shared_partial = 0.0f;
        if (simd_gid == 0) {
            for (uint k_block = 0; k_block < HIDDEN; k_block += Q8_BLOCK) {
                uint k_lane = k_block + lane * Q8_VALUES_PER_LANE;
                float input_sum = 0.0f;
                float quantized_dot = 0.0f;
                uint metadata_index = k_lane / ROUTER_GROUP;
                float scale = float(shared_gate_scales[metadata_index]);
                float bias = float(shared_gate_biases[metadata_index]);
                const device uchar* weights =
                    reinterpret_cast<const device uchar*>(shared_gate_weight);
                for (uint item = 0; item < Q8_VALUES_PER_LANE; ++item) {
                    float input_value = float(value[row * HIDDEN + k_lane + item]);
                    input_sum += input_value;
                    quantized_dot += input_value * float(weights[k_lane + item]);
                }
                shared_partial += scale * quantized_dot + input_sum * bias;
            }
            float shared_reduced = simd_sum(shared_partial);
            if (lane == 0) {
                shared_gate[row] = bfloat(shared_reduced);
            }
        }

    
// END _target_stage1_projection

// MARK: - _mtp_stage1_projection

        // dense_bf16_dot: one SIMDgroup owns four router outputs at a time.
        float router_result[4];
        for (uint subtile = 0; subtile < 8; ++subtile) {
            for (uint result_index = 0; result_index < 4; ++result_index) {
                router_result[result_index] = 0.0f;
            }
            uint expert_base = subtile * 32 + simd_gid * 4;
            for (uint k_lane = lane; k_lane < HIDDEN; k_lane += 32) {
                float input_value = float(value[row * HIDDEN + k_lane]);
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint expert = expert_base + result_index;
                    router_result[result_index] += input_value
                        * float(router_weight[expert * HIDDEN + k_lane]);
                }
            }
            for (uint result_index = 0; result_index < 4; ++result_index) {
                float reduced = simd_sum(router_result[result_index]);
                if (lane == 0) {
                    uint expert = expert_base + result_index;
                    router_logits[row * EXPERTS + expert] = bfloat(reduced);
                }
            }
        }

        float shared_partial = 0.0f;
        if (simd_gid == 0) {
            for (uint k_lane = lane; k_lane < HIDDEN; k_lane += 32) {
                shared_partial += float(value[row * HIDDEN + k_lane])
                    * float(shared_gate_weight[k_lane]);
            }
            float shared_reduced = simd_sum(shared_partial);
            if (lane == 0) {
                shared_gate[row] = bfloat(shared_reduced);
            }
        }

    
// END _mtp_stage1_projection

// MARK: - _target_stage2_source

        constexpr uint ROUTED_GROUP = 64;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint K_BLOCK = VALUES_PER_LANE * 32;

        uint group = threadgroup_position_in_grid.x;
        uint slot = group / 32;
        uint tile = group - slot * 32;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        for (uint row = 0; row < ROWS; ++row) {
            uint expert = slot < TOP_K
                ? expert_ids[row * TOP_K + slot]
                : uint(0);
            const device uint* gate_words = slot < TOP_K
                ? routed_gate_up_weight
                    + expert * 2 * INTERMEDIATE * (HIDDEN / 8)
                : shared_gate_up_weight;
            const device uint* up_words = gate_words
                + INTERMEDIATE * (HIDDEN / 8);
            const device bfloat* gate_scale_values = slot < TOP_K
                ? routed_gate_up_scales
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP)
                : shared_gate_up_scales;
            const device bfloat* gate_bias_values = slot < TOP_K
                ? routed_gate_up_biases
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP)
                : shared_gate_up_biases;
            const device bfloat* up_scale_values = gate_scale_values
                + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
            const device bfloat* up_bias_values = gate_bias_values
                + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
            const device uchar* gate_bytes =
                reinterpret_cast<const device uchar*>(gate_words);
            const device uchar* up_bytes =
                reinterpret_cast<const device uchar*>(up_words);

            float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint k_block = 0; k_block < HIDDEN; k_block += K_BLOCK) {
                uint k_lane = k_block + lane * VALUES_PER_LANE;
                float input_values[VALUES_PER_LANE];
                float input_sum = 0.0f;
                for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                    float x0 = float(value[row * HIDDEN + k_lane + item]);
                    float x1 = float(value[row * HIDDEN + k_lane + item + 1]);
                    float x2 = float(value[row * HIDDEN + k_lane + item + 2]);
                    float x3 = float(value[row * HIDDEN + k_lane + item + 3]);
                    input_sum += x0 + x1 + x2 + x3;
                    input_values[item] = x0;
                    input_values[item + 1] = x1 / 16.0f;
                    input_values[item + 2] = x2 / 256.0f;
                    input_values[item + 3] = x3 / 4096.0f;
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint output_column = output_base + result_index;
                    uint weight_offset = output_column * (HIDDEN / 2) + k_lane / 2;
                    const device ushort* gate_packed =
                        reinterpret_cast<const device ushort*>(
                            gate_bytes + weight_offset);
                    const device ushort* up_packed =
                        reinterpret_cast<const device ushort*>(
                            up_bytes + weight_offset);
                    float gate_quantized_dot = 0.0f;
                    float up_quantized_dot = 0.0f;
                    // qdot4_affine
                    for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {
                        ushort gate_bits = gate_packed[piece];
                        ushort up_bits = up_packed[piece];
                        uint item = piece * 4;
                        gate_quantized_dot +=
                            input_values[item] * float(gate_bits & 0x000f)
                            + input_values[item + 1] * float(gate_bits & 0x00f0)
                            + input_values[item + 2] * float(gate_bits & 0x0f00)
                            + input_values[item + 3] * float(gate_bits & 0xf000);
                        up_quantized_dot +=
                            input_values[item] * float(up_bits & 0x000f)
                            + input_values[item + 1] * float(up_bits & 0x00f0)
                            + input_values[item + 2] * float(up_bits & 0x0f00)
                            + input_values[item + 3] * float(up_bits & 0xf000);
                    }
                    uint metadata_index = output_column * (HIDDEN / ROUTED_GROUP)
                        + k_lane / ROUTED_GROUP;
                    gate_result[result_index] +=
                        float(gate_scale_values[metadata_index]) * gate_quantized_dot
                        + input_sum * float(gate_bias_values[metadata_index]);
                    up_result[result_index] +=
                        float(up_scale_values[metadata_index]) * up_quantized_dot
                        + input_sum * float(up_bias_values[metadata_index]);
                }
            }

            for (uint result_index = 0; result_index < 4; ++result_index) {
                float gate_sum = simd_sum(gate_result[result_index]);
                float up_sum = simd_sum(up_result[result_index]);
                if (lane == 0) {
                    bfloat gate_value = bfloat(gate_sum);
                    bfloat up_value = bfloat(up_sum);
                    auto sigmoid_y = 1 / (
                        1 + metal::exp(metal::abs(gate_value)));
                    bfloat sigmoid_mlx_exact = gate_value < bfloat(0.0f)
                        ? bfloat(sigmoid_y)
                        : bfloat(1 - sigmoid_y);
                    bfloat silu = bfloat(gate_value * sigmoid_mlx_exact);
                    uint output_column = output_base + result_index;
                    uint output_index =
                        (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                        + output_column;
                    activations[output_index] = bfloat(silu * up_value);
                }
            }
        }
    
// END _target_stage2_source

// MARK: - _target_m2_stage2_source

        constexpr uint ROUTED_GROUP = 64;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint K_BLOCK = VALUES_PER_LANE * 32;

        uint group = threadgroup_position_in_grid.x;
        uint slot = group / 32;
        uint tile = group - slot * 32;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        if (slot < TOP_K) {
            // row-specific selected expert path
            for (uint row = 0; row < ROWS; ++row) {
                uint expert = expert_ids[row * TOP_K + slot];
                const device uint* gate_words = routed_gate_up_weight
                    + expert * 2 * INTERMEDIATE * (HIDDEN / 8);
                const device uint* up_words = gate_words
                    + INTERMEDIATE * (HIDDEN / 8);
                const device bfloat* gate_scale_values = routed_gate_up_scales
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* gate_bias_values = routed_gate_up_biases
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* up_scale_values = gate_scale_values
                    + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* up_bias_values = gate_bias_values
                    + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device uchar* gate_bytes =
                    reinterpret_cast<const device uchar*>(gate_words);
                const device uchar* up_bytes =
                    reinterpret_cast<const device uchar*>(up_words);

                float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint k_block = 0; k_block < HIDDEN; k_block += K_BLOCK) {
                    uint k_lane = k_block + lane * VALUES_PER_LANE;
                    float input_values[VALUES_PER_LANE];
                    float input_sum = 0.0f;
                    for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                        float x0 = float(value[row * HIDDEN + k_lane + item]);
                        float x1 = float(value[row * HIDDEN + k_lane + item + 1]);
                        float x2 = float(value[row * HIDDEN + k_lane + item + 2]);
                        float x3 = float(value[row * HIDDEN + k_lane + item + 3]);
                        input_sum += x0 + x1 + x2 + x3;
                        input_values[item] = x0;
                        input_values[item + 1] = x1 / 16.0f;
                        input_values[item + 2] = x2 / 256.0f;
                        input_values[item + 3] = x3 / 4096.0f;
                    }
                    for (uint result_index = 0; result_index < 4; ++result_index) {
                        uint output_column = output_base + result_index;
                        uint weight_offset =
                            output_column * (HIDDEN / 2) + k_lane / 2;
                        const device ushort* gate_packed =
                            reinterpret_cast<const device ushort*>(
                                gate_bytes + weight_offset);
                        const device ushort* up_packed =
                            reinterpret_cast<const device ushort*>(
                                up_bytes + weight_offset);
                        float gate_quantized_dot = 0.0f;
                        float up_quantized_dot = 0.0f;
                        // qdot4_affine
                        for (uint piece = 0;
                             piece < VALUES_PER_LANE / 4;
                             ++piece) {
                            ushort gate_bits = gate_packed[piece];
                            ushort up_bits = up_packed[piece];
                            uint item = piece * 4;
                            gate_quantized_dot +=
                                input_values[item] * float(gate_bits & 0x000f)
                                + input_values[item + 1] * float(gate_bits & 0x00f0)
                                + input_values[item + 2] * float(gate_bits & 0x0f00)
                                + input_values[item + 3] * float(gate_bits & 0xf000);
                            up_quantized_dot +=
                                input_values[item] * float(up_bits & 0x000f)
                                + input_values[item + 1] * float(up_bits & 0x00f0)
                                + input_values[item + 2] * float(up_bits & 0x0f00)
                                + input_values[item + 3] * float(up_bits & 0xf000);
                        }
                        uint metadata_index =
                            output_column * (HIDDEN / ROUTED_GROUP)
                            + k_lane / ROUTED_GROUP;
                        gate_result[result_index] +=
                            float(gate_scale_values[metadata_index])
                                * gate_quantized_dot
                            + input_sum * float(gate_bias_values[metadata_index]);
                        up_result[result_index] +=
                            float(up_scale_values[metadata_index])
                                * up_quantized_dot
                            + input_sum * float(up_bias_values[metadata_index]);
                    }
                }

                for (uint result_index = 0; result_index < 4; ++result_index) {
                    float gate_sum = simd_sum(gate_result[result_index]);
                    float up_sum = simd_sum(up_result[result_index]);
                    if (lane == 0) {
                        bfloat gate_value = bfloat(gate_sum);
                        bfloat up_value = bfloat(up_sum);
                        auto sigmoid_y = 1 / (
                            1 + metal::exp(metal::abs(gate_value)));
                        bfloat sigmoid_mlx_exact = gate_value < bfloat(0.0f)
                            ? bfloat(sigmoid_y)
                            : bfloat(1 - sigmoid_y);
                        bfloat silu = bfloat(gate_value * sigmoid_mlx_exact);
                        uint output_column = output_base + result_index;
                        uint output_index =
                            (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                            + output_column;
                        activations[output_index] = bfloat(silu * up_value);
                    }
                }
            }
        } else {
            // row-paired fixed shared expert path
            const device uint* shared_up_words = shared_gate_up_weight
                + INTERMEDIATE * (HIDDEN / 8);
            const device bfloat* shared_up_scale_values = shared_gate_up_scales
                + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
            const device bfloat* shared_up_bias_values = shared_gate_up_biases
                + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
            const device uchar* shared_gate_bytes =
                reinterpret_cast<const device uchar*>(shared_gate_up_weight);
            const device uchar* shared_up_bytes =
                reinterpret_cast<const device uchar*>(shared_up_words);

            float shared_gate_result[ROWS][4];
            float shared_up_result[ROWS][4];
            for (uint row = 0; row < ROWS; ++row) {
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    shared_gate_result[row][result_index] = 0.0f;
                    shared_up_result[row][result_index] = 0.0f;
                }
            }

            for (uint k_block = 0; k_block < HIDDEN; k_block += K_BLOCK) {
                uint k_lane = k_block + lane * VALUES_PER_LANE;
                float input_values[ROWS][VALUES_PER_LANE];
                float input_sum[ROWS] = {};
                for (uint row = 0; row < ROWS; ++row) {
                    for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                        float x0 = float(value[row * HIDDEN + k_lane + item]);
                        float x1 = float(value[row * HIDDEN + k_lane + item + 1]);
                        float x2 = float(value[row * HIDDEN + k_lane + item + 2]);
                        float x3 = float(value[row * HIDDEN + k_lane + item + 3]);
                        input_sum[row] += x0 + x1 + x2 + x3;
                        input_values[row][item] = x0;
                        input_values[row][item + 1] = x1 / 16.0f;
                        input_values[row][item + 2] = x2 / 256.0f;
                        input_values[row][item + 3] = x3 / 4096.0f;
                    }
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint output_column = output_base + result_index;
                    uint weight_offset =
                        output_column * (HIDDEN / 2) + k_lane / 2;
                    const device ushort* shared_gate_packed =
                        reinterpret_cast<const device ushort*>(
                            shared_gate_bytes + weight_offset);
                    const device ushort* shared_up_packed =
                        reinterpret_cast<const device ushort*>(
                            shared_up_bytes + weight_offset);
                    float gate_quantized_dot[ROWS] = {};
                    float up_quantized_dot[ROWS] = {};
                    // qdot4_affine shared one-read M2
                    for (uint piece = 0;
                         piece < VALUES_PER_LANE / 4;
                         ++piece) {
                        ushort shared_gate_bits = shared_gate_packed[piece];
                        ushort shared_up_bits = shared_up_packed[piece];
                        uint item = piece * 4;
                        for (uint row = 0; row < ROWS; ++row) {
                            gate_quantized_dot[row] +=
                                input_values[row][item]
                                    * float(shared_gate_bits & 0x000f)
                                + input_values[row][item + 1]
                                    * float(shared_gate_bits & 0x00f0)
                                + input_values[row][item + 2]
                                    * float(shared_gate_bits & 0x0f00)
                                + input_values[row][item + 3]
                                    * float(shared_gate_bits & 0xf000);
                            up_quantized_dot[row] +=
                                input_values[row][item]
                                    * float(shared_up_bits & 0x000f)
                                + input_values[row][item + 1]
                                    * float(shared_up_bits & 0x00f0)
                                + input_values[row][item + 2]
                                    * float(shared_up_bits & 0x0f00)
                                + input_values[row][item + 3]
                                    * float(shared_up_bits & 0xf000);
                        }
                    }
                    uint metadata_index =
                        output_column * (HIDDEN / ROUTED_GROUP)
                        + k_lane / ROUTED_GROUP;
                    float gate_scale = float(
                        shared_gate_up_scales[metadata_index]);
                    float gate_bias = float(
                        shared_gate_up_biases[metadata_index]);
                    float up_scale = float(
                        shared_up_scale_values[metadata_index]);
                    float up_bias = float(
                        shared_up_bias_values[metadata_index]);
                    for (uint row = 0; row < ROWS; ++row) {
                        shared_gate_result[row][result_index] +=
                            gate_scale * gate_quantized_dot[row]
                            + input_sum[row] * gate_bias;
                        shared_up_result[row][result_index] +=
                            up_scale * up_quantized_dot[row]
                            + input_sum[row] * up_bias;
                    }
                }
            }

            for (uint row = 0; row < ROWS; ++row) {
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    float gate_sum = simd_sum(
                        shared_gate_result[row][result_index]);
                    float up_sum = simd_sum(
                        shared_up_result[row][result_index]);
                    if (lane == 0) {
                        bfloat gate_value = bfloat(gate_sum);
                        bfloat up_value = bfloat(up_sum);
                        auto sigmoid_y = 1 / (
                            1 + metal::exp(metal::abs(gate_value)));
                        bfloat sigmoid_mlx_exact = gate_value < bfloat(0.0f)
                            ? bfloat(sigmoid_y)
                            : bfloat(1 - sigmoid_y);
                        bfloat silu = bfloat(gate_value * sigmoid_mlx_exact);
                        uint output_column = output_base + result_index;
                        uint output_index =
                            (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                            + output_column;
                        activations[output_index] = bfloat(silu * up_value);
                    }
                }
            }
        }
    
// END _target_m2_stage2_source

// MARK: - _mtp_stage2_source

        constexpr uint ROUTED_GROUP = 32;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint K_BLOCK = VALUES_PER_LANE * 32;

        uint group = threadgroup_position_in_grid.x;
        uint slot = group / 32;
        uint tile = group - slot * 32;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        for (uint row = 0; row < ROWS; ++row) {
            float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (slot < TOP_K) {
                uint expert = expert_ids[row * TOP_K + slot];
                const device uint* gate_words = routed_gate_up_weight
                    + expert * 2 * INTERMEDIATE * (HIDDEN / 8);
                const device uchar* gate_bytes =
                    reinterpret_cast<const device uchar*>(gate_words);
                const device uchar* up_bytes =
                    reinterpret_cast<const device uchar*>(
                        gate_words + INTERMEDIATE * (HIDDEN / 8));
                const device bfloat* gate_scale_values = routed_gate_up_scales
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* gate_bias_values = routed_gate_up_biases
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* up_scale_values = gate_scale_values
                    + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* up_bias_values = gate_bias_values
                    + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                for (uint k_block = 0; k_block < HIDDEN; k_block += K_BLOCK) {
                    uint k_lane = k_block + lane * VALUES_PER_LANE;
                    float input_values[VALUES_PER_LANE];
                    float input_sum = 0.0f;
                    for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                        float x0 = float(value[row * HIDDEN + k_lane + item]);
                        float x1 = float(value[row * HIDDEN + k_lane + item + 1]);
                        float x2 = float(value[row * HIDDEN + k_lane + item + 2]);
                        float x3 = float(value[row * HIDDEN + k_lane + item + 3]);
                        input_sum += x0 + x1 + x2 + x3;
                        input_values[item] = x0;
                        input_values[item + 1] = x1 / 16.0f;
                        input_values[item + 2] = x2 / 256.0f;
                        input_values[item + 3] = x3 / 4096.0f;
                    }
                    for (uint result_index = 0; result_index < 4; ++result_index) {
                        uint output_column = output_base + result_index;
                        uint weight_offset =
                            output_column * (HIDDEN / 2) + k_lane / 2;
                        const device ushort* gate_packed =
                            reinterpret_cast<const device ushort*>(
                                gate_bytes + weight_offset);
                        const device ushort* up_packed =
                            reinterpret_cast<const device ushort*>(
                                up_bytes + weight_offset);
                        float gate_quantized_dot = 0.0f;
                        float up_quantized_dot = 0.0f;
                        // qdot4_affine
                        for (uint piece = 0;
                             piece < VALUES_PER_LANE / 4;
                             ++piece) {
                            ushort gate_bits = gate_packed[piece];
                            ushort up_bits = up_packed[piece];
                            uint item = piece * 4;
                            gate_quantized_dot +=
                                input_values[item] * float(gate_bits & 0x000f)
                                + input_values[item + 1] * float(gate_bits & 0x00f0)
                                + input_values[item + 2] * float(gate_bits & 0x0f00)
                                + input_values[item + 3] * float(gate_bits & 0xf000);
                            up_quantized_dot +=
                                input_values[item] * float(up_bits & 0x000f)
                                + input_values[item + 1] * float(up_bits & 0x00f0)
                                + input_values[item + 2] * float(up_bits & 0x0f00)
                                + input_values[item + 3] * float(up_bits & 0xf000);
                        }
                        uint metadata_index =
                            output_column * (HIDDEN / ROUTED_GROUP)
                            + k_lane / ROUTED_GROUP;
                        gate_result[result_index] +=
                            float(gate_scale_values[metadata_index])
                                * gate_quantized_dot
                            + input_sum * float(gate_bias_values[metadata_index]);
                        up_result[result_index] +=
                            float(up_scale_values[metadata_index])
                                * up_quantized_dot
                            + input_sum * float(up_bias_values[metadata_index]);
                    }
                }
            } else {
                // dense_shared_dot
                for (uint k_lane = lane; k_lane < HIDDEN; k_lane += 32) {
                    float input_value = float(value[row * HIDDEN + k_lane]);
                    for (uint result_index = 0; result_index < 4; ++result_index) {
                        uint output_column = output_base + result_index;
                        gate_result[result_index] += input_value * float(
                            shared_gate_up_weight[
                                output_column * HIDDEN + k_lane]);
                        up_result[result_index] += input_value * float(
                            shared_gate_up_weight[
                                (INTERMEDIATE + output_column) * HIDDEN + k_lane]);
                    }
                }
            }

            for (uint result_index = 0; result_index < 4; ++result_index) {
                float gate_sum = simd_sum(gate_result[result_index]);
                float up_sum = simd_sum(up_result[result_index]);
                if (lane == 0) {
                    bfloat gate_value = bfloat(gate_sum);
                    bfloat up_value = bfloat(up_sum);
                    auto sigmoid_y = 1 / (
                        1 + metal::exp(metal::abs(gate_value)));
                    bfloat sigmoid_mlx_exact = gate_value < bfloat(0.0f)
                        ? bfloat(sigmoid_y)
                        : bfloat(1 - sigmoid_y);
                    bfloat silu = bfloat(gate_value * sigmoid_mlx_exact);
                    uint output_column = output_base + result_index;
                    uint output_index =
                        (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                        + output_column;
                    activations[output_index] = bfloat(silu * up_value);
                }
            }
        }
    
// END _mtp_stage2_source

// MARK: - _target_m2_stage3_source

        constexpr uint ROUTED_GROUP = 64;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint OUTPUT_TILES = HIDDEN / 16;
        constexpr uint SIMD_GROUPS = 4;

        uint tile = threadgroup_position_in_grid.x;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        bfloat routed_accumulator0[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
        bfloat routed_accumulator1[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
        
// END _target_m2_stage3_source

// MARK: - _target_m2_stage3_source.2

        threadgroup bfloat shared_inputs[ROWS * 4 * INTERMEDIATE];
        uint shared_k_lane = lane * VALUES_PER_LANE;
        uint shared_input_base0 =
            (0 * SIMD_GROUPS + simd_gid) * INTERMEDIATE + shared_k_lane;
        uint shared_input_base1 =
            (1 * SIMD_GROUPS + simd_gid) * INTERMEDIATE + shared_k_lane;
        float shared_input_sum0 = 0.0f;
        float shared_input_sum1 = 0.0f;
        for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
            uint activation_base0 =
                (0 * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                + shared_k_lane + item;
            uint activation_base1 =
                (1 * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                + shared_k_lane + item;
            bfloat x00 = activations[activation_base0];
            bfloat x01 = activations[activation_base0 + 1];
            bfloat x02 = activations[activation_base0 + 2];
            bfloat x03 = activations[activation_base0 + 3];
            bfloat x10 = activations[activation_base1];
            bfloat x11 = activations[activation_base1 + 1];
            bfloat x12 = activations[activation_base1 + 2];
            bfloat x13 = activations[activation_base1 + 3];
            shared_input_sum0 +=
                float(x00) + float(x01) + float(x02) + float(x03);
            shared_input_sum1 +=
                float(x10) + float(x11) + float(x12) + float(x13);
            shared_inputs[shared_input_base0 + item] = x00;
            shared_inputs[shared_input_base0 + item + 1] = x01;
            shared_inputs[shared_input_base0 + item + 2] = x02;
            shared_inputs[shared_input_base0 + item + 3] = x03;
            shared_inputs[shared_input_base1 + item] = x10;
            shared_inputs[shared_input_base1 + item + 1] = x11;
            shared_inputs[shared_input_base1 + item + 2] = x12;
            shared_inputs[shared_input_base1 + item + 3] = x13;
        }

        const device uchar* shared_down_bytes =
            reinterpret_cast<const device uchar*>(shared_down_weight);
        float shared_result0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float shared_result1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint result_index = 0; result_index < 4; ++result_index) {
            uint output_column = output_base + result_index;
            uint weight_offset =
                output_column * (INTERMEDIATE / 2) + shared_k_lane / 2;
            const device ushort* shared_down_packed =
                reinterpret_cast<const device ushort*>(
                    shared_down_bytes + weight_offset);
            float shared_quantized_dot0 = 0.0f;
            float shared_quantized_dot1 = 0.0f;
            // qdot4_affine shared, one packed load for both rows
            for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {
                ushort packed = shared_down_packed[piece];
                uint item = piece * 4;
                shared_quantized_dot0 +=
                    float(shared_inputs[shared_input_base0 + item])
                        * float(packed & 0x000f)
                    + float(shared_inputs[shared_input_base0 + item + 1]) / 16.0f
                        * float(packed & 0x00f0)
                    + float(shared_inputs[shared_input_base0 + item + 2]) / 256.0f
                        * float(packed & 0x0f00)
                    + float(shared_inputs[shared_input_base0 + item + 3]) / 4096.0f
                        * float(packed & 0xf000);
                shared_quantized_dot1 +=
                    float(shared_inputs[shared_input_base1 + item])
                        * float(packed & 0x000f)
                    + float(shared_inputs[shared_input_base1 + item + 1]) / 16.0f
                        * float(packed & 0x00f0)
                    + float(shared_inputs[shared_input_base1 + item + 2]) / 256.0f
                        * float(packed & 0x0f00)
                    + float(shared_inputs[shared_input_base1 + item + 3]) / 4096.0f
                        * float(packed & 0xf000);
            }
            uint metadata_index =
                output_column * (INTERMEDIATE / ROUTED_GROUP)
                + shared_k_lane / ROUTED_GROUP;
            float shared_scale = float(shared_down_scales[metadata_index]);
            float shared_bias = float(shared_down_biases[metadata_index]);
            shared_result0[result_index] =
                shared_scale * shared_quantized_dot0
                + shared_input_sum0 * shared_bias;
            shared_result1[result_index] =
                shared_scale * shared_quantized_dot1
                + shared_input_sum1 * shared_bias;
        }

        for (uint result_index = 0; result_index < 4; ++result_index) {
            float shared_sum0 = simd_sum(shared_result0[result_index]);
            float shared_sum1 = simd_sum(shared_result1[result_index]);
            if (lane == 0) {
                bfloat gate_value0 = shared_gate[0];
                auto sigmoid_y0 = 1 / (
                    1 + metal::exp(metal::abs(gate_value0)));
                bfloat sigmoid_mlx_exact0 = gate_value0 < bfloat(0.0f)
                    ? bfloat(sigmoid_y0)
                    : bfloat(1 - sigmoid_y0);
                bfloat shared_value0 = bfloat(shared_sum0);
                bfloat gated_shared0 = bfloat(
                    sigmoid_mlx_exact0 * shared_value0);
                bfloat gate_value1 = shared_gate[1];
                auto sigmoid_y1 = 1 / (
                    1 + metal::exp(metal::abs(gate_value1)));
                bfloat sigmoid_mlx_exact1 = gate_value1 < bfloat(0.0f)
                    ? bfloat(sigmoid_y1)
                    : bfloat(1 - sigmoid_y1);
                bfloat shared_value1 = bfloat(shared_sum1);
                bfloat gated_shared1 = bfloat(
                    sigmoid_mlx_exact1 * shared_value1);
                uint output_column = output_base + result_index;
                output[output_column] = bfloat(
                    float(routed_accumulator0[result_index])
                    + float(gated_shared0));
                output[HIDDEN + output_column] = bfloat(
                    float(routed_accumulator1[result_index])
                    + float(gated_shared1));
            }
        }
    
// END _target_m2_stage3_source.2

// MARK: - _target_m3_stage3_source

        constexpr uint ROUTED_GROUP = 64;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint OUTPUT_TILES = HIDDEN / 16;
        constexpr uint SIMD_GROUPS = 4;

        uint tile = threadgroup_position_in_grid.x;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        bfloat routed_accumulator0[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
        bfloat routed_accumulator1[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
        bfloat routed_accumulator2[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
        
// END _target_m3_stage3_source

// MARK: - _target_m3_stage3_source.2

        threadgroup bfloat shared_inputs[ROWS * 4 * INTERMEDIATE];
        uint shared_k_lane = lane * VALUES_PER_LANE;
        uint shared_input_base0 =
            (0 * SIMD_GROUPS + simd_gid) * INTERMEDIATE + shared_k_lane;
        uint shared_input_base1 =
            (1 * SIMD_GROUPS + simd_gid) * INTERMEDIATE + shared_k_lane;
        uint shared_input_base2 =
            (2 * SIMD_GROUPS + simd_gid) * INTERMEDIATE + shared_k_lane;
        float shared_input_sum0 = 0.0f;
        float shared_input_sum1 = 0.0f;
        float shared_input_sum2 = 0.0f;
        for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
            uint activation_base0 =
                (0 * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                + shared_k_lane + item;
            uint activation_base1 =
                (1 * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                + shared_k_lane + item;
            uint activation_base2 =
                (2 * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                + shared_k_lane + item;
            bfloat x00 = activations[activation_base0];
            bfloat x01 = activations[activation_base0 + 1];
            bfloat x02 = activations[activation_base0 + 2];
            bfloat x03 = activations[activation_base0 + 3];
            bfloat x10 = activations[activation_base1];
            bfloat x11 = activations[activation_base1 + 1];
            bfloat x12 = activations[activation_base1 + 2];
            bfloat x13 = activations[activation_base1 + 3];
            bfloat x20 = activations[activation_base2];
            bfloat x21 = activations[activation_base2 + 1];
            bfloat x22 = activations[activation_base2 + 2];
            bfloat x23 = activations[activation_base2 + 3];
            shared_input_sum0 +=
                float(x00) + float(x01) + float(x02) + float(x03);
            shared_input_sum1 +=
                float(x10) + float(x11) + float(x12) + float(x13);
            shared_input_sum2 +=
                float(x20) + float(x21) + float(x22) + float(x23);
            shared_inputs[shared_input_base0 + item] = x00;
            shared_inputs[shared_input_base0 + item + 1] = x01;
            shared_inputs[shared_input_base0 + item + 2] = x02;
            shared_inputs[shared_input_base0 + item + 3] = x03;
            shared_inputs[shared_input_base1 + item] = x10;
            shared_inputs[shared_input_base1 + item + 1] = x11;
            shared_inputs[shared_input_base1 + item + 2] = x12;
            shared_inputs[shared_input_base1 + item + 3] = x13;
            shared_inputs[shared_input_base2 + item] = x20;
            shared_inputs[shared_input_base2 + item + 1] = x21;
            shared_inputs[shared_input_base2 + item + 2] = x22;
            shared_inputs[shared_input_base2 + item + 3] = x23;
        }

        const device uchar* shared_down_bytes =
            reinterpret_cast<const device uchar*>(shared_down_weight);
        float shared_result0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float shared_result1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float shared_result2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint result_index = 0; result_index < 4; ++result_index) {
            uint output_column = output_base + result_index;
            uint weight_offset =
                output_column * (INTERMEDIATE / 2) + shared_k_lane / 2;
            const device ushort* shared_down_packed =
                reinterpret_cast<const device ushort*>(
                    shared_down_bytes + weight_offset);
            float shared_quantized_dot0 = 0.0f;
            float shared_quantized_dot1 = 0.0f;
            float shared_quantized_dot2 = 0.0f;
            // qdot4_affine shared, one packed load for all three rows
            for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {
                ushort packed = shared_down_packed[piece];
                uint item = piece * 4;
                shared_quantized_dot0 +=
                    float(shared_inputs[shared_input_base0 + item])
                        * float(packed & 0x000f)
                    + float(shared_inputs[shared_input_base0 + item + 1]) / 16.0f
                        * float(packed & 0x00f0)
                    + float(shared_inputs[shared_input_base0 + item + 2]) / 256.0f
                        * float(packed & 0x0f00)
                    + float(shared_inputs[shared_input_base0 + item + 3]) / 4096.0f
                        * float(packed & 0xf000);
                shared_quantized_dot1 +=
                    float(shared_inputs[shared_input_base1 + item])
                        * float(packed & 0x000f)
                    + float(shared_inputs[shared_input_base1 + item + 1]) / 16.0f
                        * float(packed & 0x00f0)
                    + float(shared_inputs[shared_input_base1 + item + 2]) / 256.0f
                        * float(packed & 0x0f00)
                    + float(shared_inputs[shared_input_base1 + item + 3]) / 4096.0f
                        * float(packed & 0xf000);
                shared_quantized_dot2 +=
                    float(shared_inputs[shared_input_base2 + item])
                        * float(packed & 0x000f)
                    + float(shared_inputs[shared_input_base2 + item + 1]) / 16.0f
                        * float(packed & 0x00f0)
                    + float(shared_inputs[shared_input_base2 + item + 2]) / 256.0f
                        * float(packed & 0x0f00)
                    + float(shared_inputs[shared_input_base2 + item + 3]) / 4096.0f
                        * float(packed & 0xf000);
            }
            uint metadata_index =
                output_column * (INTERMEDIATE / ROUTED_GROUP)
                + shared_k_lane / ROUTED_GROUP;
            float shared_scale = float(shared_down_scales[metadata_index]);
            float shared_bias = float(shared_down_biases[metadata_index]);
            shared_result0[result_index] =
                shared_scale * shared_quantized_dot0
                + shared_input_sum0 * shared_bias;
            shared_result1[result_index] =
                shared_scale * shared_quantized_dot1
                + shared_input_sum1 * shared_bias;
            shared_result2[result_index] =
                shared_scale * shared_quantized_dot2
                + shared_input_sum2 * shared_bias;
        }

        for (uint result_index = 0; result_index < 4; ++result_index) {
            float shared_sum0 = simd_sum(shared_result0[result_index]);
            float shared_sum1 = simd_sum(shared_result1[result_index]);
            float shared_sum2 = simd_sum(shared_result2[result_index]);
            if (lane == 0) {
                bfloat gate_value0 = shared_gate[0];
                auto sigmoid_y0 = 1 / (
                    1 + metal::exp(metal::abs(gate_value0)));
                bfloat sigmoid_mlx_exact0 = gate_value0 < bfloat(0.0f)
                    ? bfloat(sigmoid_y0)
                    : bfloat(1 - sigmoid_y0);
                bfloat shared_value0 = bfloat(shared_sum0);
                bfloat gated_shared0 = bfloat(
                    sigmoid_mlx_exact0 * shared_value0);
                bfloat gate_value1 = shared_gate[1];
                auto sigmoid_y1 = 1 / (
                    1 + metal::exp(metal::abs(gate_value1)));
                bfloat sigmoid_mlx_exact1 = gate_value1 < bfloat(0.0f)
                    ? bfloat(sigmoid_y1)
                    : bfloat(1 - sigmoid_y1);
                bfloat shared_value1 = bfloat(shared_sum1);
                bfloat gated_shared1 = bfloat(
                    sigmoid_mlx_exact1 * shared_value1);
                bfloat gate_value2 = shared_gate[2];
                auto sigmoid_y2 = 1 / (
                    1 + metal::exp(metal::abs(gate_value2)));
                bfloat sigmoid_mlx_exact2 = gate_value2 < bfloat(0.0f)
                    ? bfloat(sigmoid_y2)
                    : bfloat(1 - sigmoid_y2);
                bfloat shared_value2 = bfloat(shared_sum2);
                bfloat gated_shared2 = bfloat(
                    sigmoid_mlx_exact2 * shared_value2);
                uint output_column = output_base + result_index;
                output[output_column] = bfloat(
                    float(routed_accumulator0[result_index])
                    + float(gated_shared0));
                output[HIDDEN + output_column] = bfloat(
                    float(routed_accumulator1[result_index])
                    + float(gated_shared1));
                output[2 * HIDDEN + output_column] = bfloat(
                    float(routed_accumulator2[result_index])
                    + float(gated_shared2));
            }
        }
    
// END _target_m3_stage3_source.2

// MARK: - _target_m2r1_stage3_source

        constexpr uint ROUTED_GROUP = 64;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint OUTPUT_TILES = HIDDEN / 16;
        constexpr uint SIMD_GROUPS = 4;

        uint tile = threadgroup_position_in_grid.x;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        bfloat routed_accumulator0[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
        
// END _target_m2r1_stage3_source

// MARK: - _target_m2r1_stage3_source.2

        threadgroup bfloat shared_inputs[ROWS * 4 * INTERMEDIATE];
        uint shared_k_lane = lane * VALUES_PER_LANE;
        uint shared_input_base0 =
            (0 * SIMD_GROUPS + simd_gid) * INTERMEDIATE + shared_k_lane;
        float shared_input_sum0 = 0.0f;
        for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
            uint activation_base0 =
                (0 * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                + shared_k_lane + item;
            bfloat x00 = activations[activation_base0];
            bfloat x01 = activations[activation_base0 + 1];
            bfloat x02 = activations[activation_base0 + 2];
            bfloat x03 = activations[activation_base0 + 3];
            shared_input_sum0 +=
                float(x00) + float(x01) + float(x02) + float(x03);
            shared_inputs[shared_input_base0 + item] = x00;
            shared_inputs[shared_input_base0 + item + 1] = x01;
            shared_inputs[shared_input_base0 + item + 2] = x02;
            shared_inputs[shared_input_base0 + item + 3] = x03;
        }

        const device uchar* shared_down_bytes =
            reinterpret_cast<const device uchar*>(shared_down_weight);
        float shared_result0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint result_index = 0; result_index < 4; ++result_index) {
            uint output_column = output_base + result_index;
            uint weight_offset =
                output_column * (INTERMEDIATE / 2) + shared_k_lane / 2;
            const device ushort* shared_down_packed =
                reinterpret_cast<const device ushort*>(
                    shared_down_bytes + weight_offset);
            float shared_quantized_dot0 = 0.0f;
            // qdot4_affine shared, row 0 of the paired M2 arithmetic
            for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {
                ushort packed = shared_down_packed[piece];
                uint item = piece * 4;
                shared_quantized_dot0 +=
                    float(shared_inputs[shared_input_base0 + item])
                        * float(packed & 0x000f)
                    + float(shared_inputs[shared_input_base0 + item + 1]) / 16.0f
                        * float(packed & 0x00f0)
                    + float(shared_inputs[shared_input_base0 + item + 2]) / 256.0f
                        * float(packed & 0x0f00)
                    + float(shared_inputs[shared_input_base0 + item + 3]) / 4096.0f
                        * float(packed & 0xf000);
            }
            uint metadata_index =
                output_column * (INTERMEDIATE / ROUTED_GROUP)
                + shared_k_lane / ROUTED_GROUP;
            float shared_scale = float(shared_down_scales[metadata_index]);
            float shared_bias = float(shared_down_biases[metadata_index]);
            shared_result0[result_index] =
                shared_scale * shared_quantized_dot0
                + shared_input_sum0 * shared_bias;
        }

        for (uint result_index = 0; result_index < 4; ++result_index) {
            float shared_sum0 = simd_sum(shared_result0[result_index]);
            if (lane == 0) {
                bfloat gate_value0 = shared_gate[0];
                auto sigmoid_y0 = 1 / (
                    1 + metal::exp(metal::abs(gate_value0)));
                bfloat sigmoid_mlx_exact0 = gate_value0 < bfloat(0.0f)
                    ? bfloat(sigmoid_y0)
                    : bfloat(1 - sigmoid_y0);
                bfloat shared_value0 = bfloat(shared_sum0);
                bfloat gated_shared0 = bfloat(
                    sigmoid_mlx_exact0 * shared_value0);
                uint output_column = output_base + result_index;
                output[output_column] = bfloat(
                    float(routed_accumulator0[result_index])
                    + float(gated_shared0));
            }
        }
    
// END _target_m2r1_stage3_source.2

// MARK: - _target_stage3_source

        constexpr uint ROUTED_GROUP = 64;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint OUTPUT_TILES = HIDDEN / 16;

        uint group = threadgroup_position_in_grid.x;
        uint row = group / OUTPUT_TILES;
        uint tile = group - row * OUTPUT_TILES;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        bfloat routed_accumulator[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
            for (uint slot = 0; slot < TOP_K; ++slot) {
                uint expert = expert_ids[row * TOP_K + slot];
                const device uchar* down_bytes =
                    reinterpret_cast<const device uchar*>(
                        routed_down_weight
                        + expert * HIDDEN * (INTERMEDIATE / 8));
                const device bfloat* down_scale_values = routed_down_scales
                    + expert * HIDDEN * (INTERMEDIATE / ROUTED_GROUP);
                const device bfloat* down_bias_values = routed_down_biases
                    + expert * HIDDEN * (INTERMEDIATE / ROUTED_GROUP);
                uint k_lane = lane * VALUES_PER_LANE;
                float input_values[VALUES_PER_LANE];
                float input_sum = 0.0f;
                for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                    uint activation_base =
                        (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                        + k_lane + item;
                    float x0 = float(activations[activation_base]);
                    float x1 = float(activations[activation_base + 1]);
                    float x2 = float(activations[activation_base + 2]);
                    float x3 = float(activations[activation_base + 3]);
                    input_sum += x0 + x1 + x2 + x3;
                    input_values[item] = x0;
                    input_values[item + 1] = x1 / 16.0f;
                    input_values[item + 2] = x2 / 256.0f;
                    input_values[item + 3] = x3 / 4096.0f;
                }
                float down_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint output_column = output_base + result_index;
                    uint weight_offset =
                        output_column * (INTERMEDIATE / 2) + k_lane / 2;
                    const device ushort* down_packed =
                        reinterpret_cast<const device ushort*>(
                            down_bytes + weight_offset);
                    float quantized_dot = 0.0f;
                    // qdot4_affine
                    for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {
                        ushort packed = down_packed[piece];
                        uint item = piece * 4;
                        quantized_dot +=
                            input_values[item] * float(packed & 0x000f)
                            + input_values[item + 1] * float(packed & 0x00f0)
                            + input_values[item + 2] * float(packed & 0x0f00)
                            + input_values[item + 3] * float(packed & 0xf000);
                    }
                    uint metadata_index =
                        output_column * (INTERMEDIATE / ROUTED_GROUP)
                        + k_lane / ROUTED_GROUP;
                    down_result[result_index] =
                        float(down_scale_values[metadata_index]) * quantized_dot
                        + input_sum * float(down_bias_values[metadata_index]);
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    float down_sum = simd_sum(down_result[result_index]);
                    if (lane == 0) {
                        bfloat down_value = bfloat(down_sum);
                        bfloat route_product = bfloat(
                            float(down_value)
                            * float(route_scores[row * TOP_K + slot]));
                        routed_accumulator[result_index] = bfloat(
                            float(routed_accumulator[result_index])
                            + float(route_product));
                    }
                }
            }

            uint shared_k_lane = lane * VALUES_PER_LANE;
            float shared_inputs[VALUES_PER_LANE];
            float shared_input_sum = 0.0f;
            for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                uint activation_base =
                    (row * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                    + shared_k_lane + item;
                float x0 = float(activations[activation_base]);
                float x1 = float(activations[activation_base + 1]);
                float x2 = float(activations[activation_base + 2]);
                float x3 = float(activations[activation_base + 3]);
                shared_input_sum += x0 + x1 + x2 + x3;
                shared_inputs[item] = x0;
                shared_inputs[item + 1] = x1 / 16.0f;
                shared_inputs[item + 2] = x2 / 256.0f;
                shared_inputs[item + 3] = x3 / 4096.0f;
            }
            const device uchar* shared_down_bytes =
                reinterpret_cast<const device uchar*>(shared_down_weight);
            float shared_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint result_index = 0; result_index < 4; ++result_index) {
                uint output_column = output_base + result_index;
                uint weight_offset =
                    output_column * (INTERMEDIATE / 2) + shared_k_lane / 2;
                const device ushort* down_packed =
                    reinterpret_cast<const device ushort*>(
                        shared_down_bytes + weight_offset);
                float quantized_dot = 0.0f;
                // qdot4_affine shared
                for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {
                    ushort packed = down_packed[piece];
                    uint item = piece * 4;
                    quantized_dot +=
                        shared_inputs[item] * float(packed & 0x000f)
                        + shared_inputs[item + 1] * float(packed & 0x00f0)
                        + shared_inputs[item + 2] * float(packed & 0x0f00)
                        + shared_inputs[item + 3] * float(packed & 0xf000);
                }
                uint metadata_index =
                    output_column * (INTERMEDIATE / ROUTED_GROUP)
                    + shared_k_lane / ROUTED_GROUP;
                shared_result[result_index] =
                    float(shared_down_scales[metadata_index]) * quantized_dot
                    + shared_input_sum * float(shared_down_biases[metadata_index]);
            }

            for (uint result_index = 0; result_index < 4; ++result_index) {
                float shared_sum = simd_sum(shared_result[result_index]);
                if (lane == 0) {
                    bfloat shared_value = bfloat(shared_sum);
                    bfloat gate_value = shared_gate[row];
                    auto sigmoid_y = 1 / (
                        1 + metal::exp(metal::abs(gate_value)));
                    bfloat sigmoid_mlx_exact = gate_value < bfloat(0.0f)
                        ? bfloat(sigmoid_y)
                        : bfloat(1 - sigmoid_y);
                    bfloat gated_shared = bfloat(
                        sigmoid_mlx_exact * shared_value);
                    uint output_column = output_base + result_index;
                    uint output_index = row * HIDDEN + output_column;
                    output[output_index] = bfloat(
                        float(routed_accumulator[result_index])
                        + float(gated_shared));
                }
        }
    
// END _target_stage3_source

// MARK: - _mtp_stage3_source

        constexpr uint ROUTED_GROUP = 32;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint OUTPUT_TILES = HIDDEN / 16;

        uint group = threadgroup_position_in_grid.x;
        uint row = group / OUTPUT_TILES;
        uint tile = group - row * OUTPUT_TILES;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        uint output_base = tile * 16 + simd_gid * 4;

        bfloat routed_accumulator[4] = {
            bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f)};
            for (uint slot = 0; slot < TOP_K; ++slot) {
                uint expert = expert_ids[row * TOP_K + slot];
                const device uchar* down_bytes =
                    reinterpret_cast<const device uchar*>(
                        routed_down_weight
                        + expert * HIDDEN * (INTERMEDIATE / 8));
                const device bfloat* down_scale_values = routed_down_scales
                    + expert * HIDDEN * (INTERMEDIATE / ROUTED_GROUP);
                const device bfloat* down_bias_values = routed_down_biases
                    + expert * HIDDEN * (INTERMEDIATE / ROUTED_GROUP);
                uint k_lane = lane * VALUES_PER_LANE;
                float input_values[VALUES_PER_LANE];
                float input_sum = 0.0f;
                for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                    uint activation_base =
                        (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                        + k_lane + item;
                    float x0 = float(activations[activation_base]);
                    float x1 = float(activations[activation_base + 1]);
                    float x2 = float(activations[activation_base + 2]);
                    float x3 = float(activations[activation_base + 3]);
                    input_sum += x0 + x1 + x2 + x3;
                    input_values[item] = x0;
                    input_values[item + 1] = x1 / 16.0f;
                    input_values[item + 2] = x2 / 256.0f;
                    input_values[item + 3] = x3 / 4096.0f;
                }
                float down_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint output_column = output_base + result_index;
                    uint weight_offset =
                        output_column * (INTERMEDIATE / 2) + k_lane / 2;
                    const device ushort* down_packed =
                        reinterpret_cast<const device ushort*>(
                            down_bytes + weight_offset);
                    float quantized_dot = 0.0f;
                    // qdot4_affine
                    for (uint piece = 0; piece < VALUES_PER_LANE / 4; ++piece) {
                        ushort packed = down_packed[piece];
                        uint item = piece * 4;
                        quantized_dot +=
                            input_values[item] * float(packed & 0x000f)
                            + input_values[item + 1] * float(packed & 0x00f0)
                            + input_values[item + 2] * float(packed & 0x0f00)
                            + input_values[item + 3] * float(packed & 0xf000);
                    }
                    uint metadata_index =
                        output_column * (INTERMEDIATE / ROUTED_GROUP)
                        + k_lane / ROUTED_GROUP;
                    down_result[result_index] =
                        float(down_scale_values[metadata_index]) * quantized_dot
                        + input_sum * float(down_bias_values[metadata_index]);
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    float down_sum = simd_sum(down_result[result_index]);
                    if (lane == 0) {
                        bfloat down_value = bfloat(down_sum);
                        bfloat route_product = bfloat(
                            float(down_value)
                            * float(route_scores[row * TOP_K + slot]));
                        routed_accumulator[result_index] = bfloat(
                            float(routed_accumulator[result_index])
                            + float(route_product));
                    }
                }
            }

            // dense_shared_down
            float shared_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint k_lane = lane; k_lane < INTERMEDIATE; k_lane += 32) {
                float input_value = float(
                    activations[(row * ACTIVATION_SLOTS + TOP_K) * INTERMEDIATE
                        + k_lane]);
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    uint output_column = output_base + result_index;
                    shared_result[result_index] += input_value * float(
                        shared_down_weight[output_column * INTERMEDIATE + k_lane]);
                }
            }
            for (uint result_index = 0; result_index < 4; ++result_index) {
                float shared_sum = simd_sum(shared_result[result_index]);
                if (lane == 0) {
                    bfloat shared_value = bfloat(shared_sum);
                    bfloat gate_value = shared_gate[row];
                    auto sigmoid_y = 1 / (
                        1 + metal::exp(metal::abs(gate_value)));
                    bfloat sigmoid_mlx_exact = gate_value < bfloat(0.0f)
                        ? bfloat(sigmoid_y)
                        : bfloat(1 - sigmoid_y);
                    bfloat gated_shared = bfloat(
                        sigmoid_mlx_exact * shared_value);
                    uint output_column = output_base + result_index;
                    uint output_index = row * HIDDEN + output_column;
                    output[output_index] = bfloat(
                        float(routed_accumulator[result_index])
                        + float(gated_shared));
                }
        }
    
// END _mtp_stage3_source

// MARK: - target_folded_stage2_source

        constexpr uint ROUTED_GROUP = 64;
        constexpr uint VALUES_PER_LANE = 16;
        constexpr uint K_BLOCK = VALUES_PER_LANE * 32;

        const uint group = threadgroup_position_in_grid.x;
        const uint slot = group / 32;
        const uint tile = group - slot * 32;
        const uint tid = thread_position_in_threadgroup.x;
        const uint simd_gid = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint output_base = tile * 16 + simd_gid * 4;

        threadgroup uint tg_expert_ids[ROWS * TOP_K];
        threadgroup float sg_max_vals[4];
        threadgroup float sg_sum_vals[4];
        threadgroup float sg_best_p[4];
        threadgroup int sg_best_i[4];

        // Exact softmax + stable descending top-8 over EXPERTS=256 (2 items/thread, 128 threads/TG).
        // Group 0 also publishes expert_ids & route_scores for stage 3.
        if (slot < TOP_K) {
            for (uint row = 0; row < ROWS; ++row) {
                const uint idx0 = tid * 2u;
                const uint idx1 = idx0 + 1u;
                const float l0 = float(router_logits[row * EXPERTS + idx0]);
                const float l1 = float(router_logits[row * EXPERTS + idx1]);
                const float lm = simd_max(max(l0, l1));
                if (lane == 0u) sg_max_vals[simd_gid] = lm;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float row_max = simd_max(lane < 4u ? sg_max_vals[lane] : -INFINITY);

                const float e0 = metal::exp(l0 - row_max);
                const float e1 = metal::exp(l1 - row_max);
                const float ls = simd_sum(e0 + e1);
                if (lane == 0u) sg_sum_vals[simd_gid] = ls;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float row_sum = simd_sum(lane < 4u ? sg_sum_vals[lane] : 0.0f);

                float p0 = float(bfloat(e0 / row_sum));
                float p1 = float(bfloat(e1 / row_sum));
                int i0 = int(idx0);
                int i1 = int(idx1);
                float win_p[TOP_K];
                int win_i[TOP_K];

                for (uint rank = 0u; rank < TOP_K; ++rank) {
                    const bool take1 = (p1 > p0) || (p1 == p0 && i1 > i0);
                    const float cp = take1 ? p1 : p0;
                    const int ci = take1 ? i1 : i0;
                    const float wp = simd_max(cp);
                    const int wi = int(simd_max(cp == wp ? float(ci) : -1.0f));
                    if (lane == 0u) {
                        sg_best_p[simd_gid] = wp;
                        sg_best_i[simd_gid] = wi;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float gp = sg_best_p[0];
                    int gi = sg_best_i[0];
                    for (uint s = 1u; s < 4u; ++s) {
                        if (sg_best_p[s] > gp || (sg_best_p[s] == gp && sg_best_i[s] > gi)) {
                            gp = sg_best_p[s];
                            gi = sg_best_i[s];
                        }
                    }
                    if (tid == 0u) {
                        win_p[rank] = gp;
                        win_i[rank] = gi;
                    }
                    if (i0 == gi) p0 = -INFINITY;
                    if (i1 == gi) p1 = -INFINITY;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (tid == 0u) {
                    bfloat denom = bfloat(0.0f);
                    for (uint out_rank = 0u; out_rank < TOP_K; ++out_rank) {
                        denom = bfloat(float(denom) + win_p[TOP_K - 1u - out_rank]);
                    }
                    for (uint out_rank = 0u; out_rank < TOP_K; ++out_rank) {
                        const uint src_rank = TOP_K - 1u - out_rank;
                        const uint dst = row * TOP_K + out_rank;
                        tg_expert_ids[dst] = uint(win_i[src_rank]);
                        if (group == 0u) {
                            expert_ids[dst] = uint(win_i[src_rank]);
                            route_scores[dst] = bfloat(win_p[src_rank] / float(denom));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Routed paired single-pass gate+up sharing pre-scaled input_values & input_sum.
            for (uint row = 0; row < ROWS; ++row) {
                const uint expert = tg_expert_ids[row * TOP_K + slot];
                const device uint* gate_words = routed_gate_up_weight
                    + expert * 2 * INTERMEDIATE * (HIDDEN / 8);
                const device uint* up_words = gate_words + INTERMEDIATE * (HIDDEN / 8);
                const device bfloat* gate_scale_values = routed_gate_up_scales
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* gate_bias_values = routed_gate_up_biases
                    + expert * 2 * INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* up_scale_values = gate_scale_values
                    + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device bfloat* up_bias_values = gate_bias_values
                    + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
                const device uchar* gate_bytes = reinterpret_cast<const device uchar*>(gate_words);
                const device uchar* up_bytes = reinterpret_cast<const device uchar*>(up_words);

                float gate_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float up_result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint k_block = 0; k_block < HIDDEN; k_block += K_BLOCK) {
                    const uint k_lane = k_block + lane * VALUES_PER_LANE;
                    float input_values[VALUES_PER_LANE];
                    float input_sum = 0.0f;
                    for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                        const float x0 = float(value[row * HIDDEN + k_lane + item]);
                        const float x1 = float(value[row * HIDDEN + k_lane + item + 1]);
                        const float x2 = float(value[row * HIDDEN + k_lane + item + 2]);
                        const float x3 = float(value[row * HIDDEN + k_lane + item + 3]);
                        input_sum += x0 + x1 + x2 + x3;
                        input_values[item] = x0;
                        input_values[item + 1] = x1 / 16.0f;
                        input_values[item + 2] = x2 / 256.0f;
                        input_values[item + 3] = x3 / 4096.0f;
                    }
                    for (uint result_index = 0; result_index < 4; ++result_index) {
                        const uint output_column = output_base + result_index;
                        const uint weight_offset = output_column * (HIDDEN / 2) + k_lane / 2;
                        const uint2 gw2 = mtplx_stream_load(
                            reinterpret_cast<const device uint2*>(gate_bytes + weight_offset));
                        const uint2 uw2 = mtplx_stream_load(
                            reinterpret_cast<const device uint2*>(up_bytes + weight_offset));
                        const ushort gws[4] = {
                            ushort(gw2.x & 0xffffu), ushort(gw2.x >> 16),
                            ushort(gw2.y & 0xffffu), ushort(gw2.y >> 16),
                        };
                        const ushort uws[4] = {
                            ushort(uw2.x & 0xffffu), ushort(uw2.x >> 16),
                            ushort(uw2.y & 0xffffu), ushort(uw2.y >> 16),
                        };
                        float gate_qdot = 0.0f;
                        float up_qdot = 0.0f;
                        for (uint piece = 0; piece < 4; ++piece) {
                            const ushort gb = gws[piece];
                            const ushort ub = uws[piece];
                            const uint item = piece * 4;
                            gate_qdot +=
                                input_values[item] * float(gb & 0x000f)
                                + input_values[item + 1] * float(gb & 0x00f0)
                                + input_values[item + 2] * float(gb & 0x0f00)
                                + input_values[item + 3] * float(gb & 0xf000);
                            up_qdot +=
                                input_values[item] * float(ub & 0x000f)
                                + input_values[item + 1] * float(ub & 0x00f0)
                                + input_values[item + 2] * float(ub & 0x0f00)
                                + input_values[item + 3] * float(ub & 0xf000);
                        }
                        const uint metadata_index =
                            output_column * (HIDDEN / ROUTED_GROUP) + k_lane / ROUTED_GROUP;
                        gate_result[result_index] +=
                            float(gate_scale_values[metadata_index]) * gate_qdot
                            + input_sum * float(gate_bias_values[metadata_index]);
                        up_result[result_index] +=
                            float(up_scale_values[metadata_index]) * up_qdot
                            + input_sum * float(up_bias_values[metadata_index]);
                    }
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    const float gate_sum = simd_sum(gate_result[result_index]);
                    const float up_sum = simd_sum(up_result[result_index]);
                    if (lane == 0u) {
                        const bfloat gv = bfloat(gate_sum);
                        const bfloat uv = bfloat(up_sum);
                        const auto sy = 1 / (1 + metal::exp(metal::abs(gv)));
                        const bfloat sig = gv < bfloat(0.0f) ? bfloat(sy) : bfloat(1 - sy);
                        const bfloat silu = bfloat(gv * sig);
                        const uint output_index =
                            (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                            + output_base + result_index;
                        activations[output_index] = bfloat(silu * uv);
                    }
                }
            }
        } else {
            // Shared expert TG: zero softmax overhead, reads shared weights once across all ROWS!
            const device uint* shared_up_words = shared_gate_up_weight + INTERMEDIATE * (HIDDEN / 8);
            const device bfloat* shared_up_scale_values =
                shared_gate_up_scales + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
            const device bfloat* shared_up_bias_values =
                shared_gate_up_biases + INTERMEDIATE * (HIDDEN / ROUTED_GROUP);
            const device uchar* shared_gate_bytes =
                reinterpret_cast<const device uchar*>(shared_gate_up_weight);
            const device uchar* shared_up_bytes =
                reinterpret_cast<const device uchar*>(shared_up_words);

            float shared_gate_result[ROWS][4];
            float shared_up_result[ROWS][4];
            for (uint row = 0; row < ROWS; ++row) {
                for (uint r = 0; r < 4; ++r) {
                    shared_gate_result[row][r] = 0.0f;
                    shared_up_result[row][r] = 0.0f;
                }
            }
            for (uint k_block = 0; k_block < HIDDEN; k_block += K_BLOCK) {
                const uint k_lane = k_block + lane * VALUES_PER_LANE;
                float input_values[ROWS][VALUES_PER_LANE];
                float input_sum[ROWS] = {};
                for (uint row = 0; row < ROWS; ++row) {
                    for (uint item = 0; item < VALUES_PER_LANE; item += 4) {
                        const float x0 = float(value[row * HIDDEN + k_lane + item]);
                        const float x1 = float(value[row * HIDDEN + k_lane + item + 1]);
                        const float x2 = float(value[row * HIDDEN + k_lane + item + 2]);
                        const float x3 = float(value[row * HIDDEN + k_lane + item + 3]);
                        input_sum[row] += x0 + x1 + x2 + x3;
                        input_values[row][item] = x0;
                        input_values[row][item + 1] = x1 / 16.0f;
                        input_values[row][item + 2] = x2 / 256.0f;
                        input_values[row][item + 3] = x3 / 4096.0f;
                    }
                }
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    const uint output_column = output_base + result_index;
                    const uint weight_offset = output_column * (HIDDEN / 2) + k_lane / 2;
                    const uint2 sgw2 = mtplx_stream_load(
                        reinterpret_cast<const device uint2*>(shared_gate_bytes + weight_offset));
                    const uint2 suw2 = mtplx_stream_load(
                        reinterpret_cast<const device uint2*>(shared_up_bytes + weight_offset));
                    const ushort sgws[4] = {
                        ushort(sgw2.x & 0xffffu), ushort(sgw2.x >> 16),
                        ushort(sgw2.y & 0xffffu), ushort(sgw2.y >> 16),
                    };
                    const ushort suws[4] = {
                        ushort(suw2.x & 0xffffu), ushort(suw2.x >> 16),
                        ushort(suw2.y & 0xffffu), ushort(suw2.y >> 16),
                    };
                    float gate_qdot[ROWS] = {};
                    float up_qdot[ROWS] = {};
                    for (uint piece = 0; piece < 4; ++piece) {
                        const ushort gb = sgws[piece];
                        const ushort ub = suws[piece];
                        const uint item = piece * 4;
                        for (uint row = 0; row < ROWS; ++row) {
                            gate_qdot[row] +=
                                input_values[row][item] * float(gb & 0x000f)
                                + input_values[row][item + 1] * float(gb & 0x00f0)
                                + input_values[row][item + 2] * float(gb & 0x0f00)
                                + input_values[row][item + 3] * float(gb & 0xf000);
                            up_qdot[row] +=
                                input_values[row][item] * float(ub & 0x000f)
                                + input_values[row][item + 1] * float(ub & 0x00f0)
                                + input_values[row][item + 2] * float(ub & 0x0f00)
                                + input_values[row][item + 3] * float(ub & 0xf000);
                        }
                    }
                    const uint metadata_index =
                        output_column * (HIDDEN / ROUTED_GROUP) + k_lane / ROUTED_GROUP;
                    const float gs = float(shared_gate_up_scales[metadata_index]);
                    const float gb = float(shared_gate_up_biases[metadata_index]);
                    const float us = float(shared_up_scale_values[metadata_index]);
                    const float ub = float(shared_up_bias_values[metadata_index]);
                    for (uint row = 0; row < ROWS; ++row) {
                        shared_gate_result[row][result_index] += gs * gate_qdot[row] + input_sum[row] * gb;
                        shared_up_result[row][result_index] += us * up_qdot[row] + input_sum[row] * ub;
                    }
                }
            }
            for (uint row = 0; row < ROWS; ++row) {
                for (uint result_index = 0; result_index < 4; ++result_index) {
                    const float gate_sum = simd_sum(shared_gate_result[row][result_index]);
                    const float up_sum = simd_sum(shared_up_result[row][result_index]);
                    if (lane == 0u) {
                        const bfloat gv = bfloat(gate_sum);
                        const bfloat uv = bfloat(up_sum);
                        const auto sy = 1 / (1 + metal::exp(metal::abs(gv)));
                        const bfloat sig = gv < bfloat(0.0f) ? bfloat(sy) : bfloat(1 - sy);
                        const bfloat silu = bfloat(gv * sig);
                        const uint output_index =
                            (row * ACTIVATION_SLOTS + slot) * INTERMEDIATE
                            + output_base + result_index;
                        activations[output_index] = bfloat(silu * uv);
                    }
                }
            }
        }
    
// END target_folded_stage2_source
