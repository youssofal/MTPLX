// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hc_verify_read.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _DOWN_SPLIT_SOURCE

    const uint part = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint out = threadgroup_position_in_grid.y;
    const uint chunk = threadgroup_position_in_grid.z;
    const int r_begin = (int)chunk * NV;
    const int r_end = min(r_begin + NV, ROWS);
    const device T* no_bias = nullptr;
    threadgroup float accs[SPLIT_ACCS];
    if (out < DOWN_TGS) {
        constexpr uint RPS = 32u / (uint)KL_DOWN;
        constexpr uint NSG_W = (uint)KL_DOWN / 8u;
        GemvWideSplit<T, NV, KL_DOWN>::run(
            w_down, normed, no_bias, down_raw, HCD, LOWRANK, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(chunk, out / NSG_W, 0), uint3(PASSES, DOWN_BLOCKS, 1),
            out % NSG_W, lane, accs, (int)part, SPLIT_PARTS);
        const int out_row = (int)(out * RPS + lane / (uint)KL_DOWN);
        if (part == 0u && ((int)lane % KL_DOWN) == 0 && out_row < LOWRANK) {
            for (int r = r_begin; r < r_end; ++r) {
                const T projected = down_raw[(size_t)r * LOWRANK + out_row];
                const T scaled = projected / T(HC);
                mix[(size_t)r * LOWRANK + out_row] = scaled * hc_sigmoid(scaled, sigmoid);
            }
        }
    } else if (INJECT) {
        const uint irow = out - DOWN_TGS;
        GemvWideSplit<T, NV, 32>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(chunk, irow / 4u, 0), uint3(PASSES, INJECT_BLOCKS, 1),
            irow % 4u, lane, accs, (int)part, SPLIT_PARTS);
        if (part == 0u && lane == 0u) {
            for (int r = r_begin; r < r_end; ++r) {
                const T logit = inject_raw[(size_t)r * HC + irow];
                const T scaled = logit / T(HC);
                inject[(size_t)r * HC + irow] = T(2) * hc_sigmoid(scaled, sigmoid);
            }
        }
    }

// END _DOWN_SPLIT_SOURCE

// MARK: - _NORM_SOURCE

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / HC;
    const uint stream = slot % HC;
    const size_t base = (size_t)row * HCD + (size_t)stream * D;
    threadgroup float partial[32];
    threadgroup float scale[1];

    T values[ROUNDS][4];
    float sums[ROUNDS];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        float total = 0.0f;
        if (v < VL) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = v * 4u + i;
                T value = x[base + e];
#if HC_NORM_PENDING
                const T product =
                    block_out[(size_t)row * D + e] * inject[(size_t)row * HC + stream];
                value = value + product;
                written[base + e] = value;
#endif
                values[k][i] = value;
                const float f = float(value);
                total += f * f;
            }
        }
        sums[k] = total;
    }
    if (sg == 0) {
        partial[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < ROUNDS; ++k) {
        const float s = simd_sum(sums[k]);
        const uint vs = sg + 8u * k;
        if (lane == 0 && vs < VS) {
            partial[vs] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(partial[lane]);
        if (lane == 0) {
            scale[0] = metal::precise::rsqrt(
                metal::precise::divide(total, float(D)) + NORM_EPS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = scale[0];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        if (v < VL) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = v * 4u + i;
                const T unit = static_cast<T>(float(values[k][i]) * inv);
                normed[base + e] = unit * gamma[(size_t)stream * D + e];
            }
        }
    }

// END _NORM_SOURCE

// MARK: - _NORM_LOOPED_SOURCE

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint slot = threadgroup_position_in_grid.x;
    const uint row = slot / HC;
    const uint stream = slot % HC;
    const size_t base = (size_t)row * HCD + (size_t)stream * D;
    threadgroup float partial[32];
    threadgroup float scale[1];

    T values[ROUNDS][PASSES][4];
    float sums[ROUNDS];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        float total = 0.0f;
        for (uint p = 0; p < PASSES; ++p) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = p * PASS_VALUES + v * 4u + i;
                if (e < (uint)D) {
                    T value = x[base + e];
#if HC_NORM_PENDING
                    const T product =
                        block_out[(size_t)row * D + e] * inject[(size_t)row * HC + stream];
                    value = value + product;
                    written[base + e] = value;
#endif
                    values[k][p][i] = value;
                    const float f = float(value);
                    total += f * f;
                }
            }
        }
        sums[k] = total;
    }
    if (sg == 0) {
        partial[lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0; k < ROUNDS; ++k) {
        const float s = simd_sum(sums[k]);
        if (lane == 0) {
            partial[sg + 8u * k] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(partial[lane]);
        if (lane == 0) {
            scale[0] = metal::precise::rsqrt(
                metal::precise::divide(total, float(D)) + NORM_EPS);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = scale[0];
    for (uint k = 0; k < ROUNDS; ++k) {
        const uint v = tid + 256u * k;
        for (uint p = 0; p < PASSES; ++p) {
            for (uint i = 0; i < 4u; ++i) {
                const uint e = p * PASS_VALUES + v * 4u + i;
                if (e < (uint)D) {
                    const T unit = static_cast<T>(float(values[k][p][i]) * inv);
                    normed[base + e] = unit * gamma[(size_t)stream * D + e];
                }
            }
        }
    }

// END _NORM_LOOPED_SOURCE

// MARK: - _DOWN_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const uint pass = threadgroup_position_in_grid.z;
    const uint num_passes = threadgroups_per_grid.z;
    const int r0 = (int)pass * NV;
    const int r1 = min(ROWS, r0 + NV);
    const device T* no_bias = nullptr;
    if (block < DOWN_BLOCKS) {
        if (sg < (uint)(KL_DOWN / 8)) {
            GemvWide<T, NV, KL_DOWN>::run(
                w_down, normed, no_bias, down_raw, HCD, LOWRANK, ROWS, HCD, HCD,
                1.0f, 0.0f, 0, 0, uint3(pass, block, 0), uint3(num_passes, DOWN_BLOCKS, 1), sg, lane);
            const int out_row = (int)block * 4 + (32 / KL_DOWN) * (int)sg + (int)lane / KL_DOWN;
            if ((int)lane % KL_DOWN == 0 && out_row < LOWRANK) {
                for (int r = r0; r < r1; ++r) {
                    const T projected = down_raw[(size_t)r * LOWRANK + out_row];
                    const T scaled = projected / T(HC);
                    mix[(size_t)r * LOWRANK + out_row] = scaled * hc_sigmoid(scaled, sigmoid);
                }
            }
        }
    } else if (INJECT) {
        // The inject projection has hc_count outputs: 32 lanes per row.
        const uint iblock = block - DOWN_BLOCKS;
        GemvWide<T, NV, 32>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, ROWS, HCD, HCD,
            1.0f, 0.0f, 0, 0, uint3(pass, iblock, 0), uint3(num_passes, INJECT_BLOCKS, 1), sg, lane);
        const int out_row = (int)iblock * 4 + (int)sg;
        if (lane == 0 && out_row < HC) {
            for (int r = r0; r < r1; ++r) {
                const T logit = inject_raw[(size_t)r * HC + out_row];
                const T scaled = logit / T(HC);
                inject[(size_t)r * HC + out_row] = T(2) * hc_sigmoid(scaled, sigmoid);
            }
        }
    }

// END _DOWN_SOURCE

// MARK: - _UP_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.y;
    const device T* no_bias = nullptr;
    device T* raw = up_raw + (size_t)c * (ROWS * HC);
    if (sg < (uint)(KL_UP / 8)) {
        for (int b = 0; b < UP_BLOCKS; ++b) {
            GemvWide<T, NV, KL_UP>::run(
                w_up + (size_t)c * LOWRANK, mix, no_bias, raw, LOWRANK, HC, ROWS, D * LOWRANK, LOWRANK,
                1.0f, 0.0f, 0, 0, uint3(0, b, 0), uint3(1, UP_BLOCKS, 1), sg, lane);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint t = thread_position_in_threadgroup.x;
    if (t < (uint)ROWS) {
        T total = T(0);
        for (int s = 0; s < HC; ++s) {
            const T gate = hc_sigmoid(raw[(size_t)t * HC + s], sigmoid + 65536);
            const T product = gate * normed[(size_t)t * HCD + (size_t)s * D + c];
            // The small column reduce starts every stream's lane from +0 and
            // then adds the lanes in ascending stream order.
            const T lane_total = product + T(0);
            total = (s == 0) ? lane_total : T(lane_total + total);
        }
        mixed[(size_t)t * D + c] = total * T(INV_HC);
    }

// END _UP_SOURCE

// MARK: - _DOWN_GATE_INJECT_SOURCE

    #pragma clang fp contract(off)
    const uint idx = thread_position_in_grid.x;
    const uint down_total = (uint)(ROWS * LOWRANK);
    if (idx < down_total) {
        const T projected = down_raw[idx];
        const T scaled = projected / T(HC);
        mix[idx] = scaled * hc_sigmoid(scaled, sigmoid);
    }
#if HC_HAS_INJECT
    else {
        const uint iidx = idx - down_total;
        if (iidx < (uint)(ROWS * HC)) {
            const T logit = inject_raw[iidx];
            const T scaled = logit / T(HC);
            inject[iidx] = T(2) * hc_sigmoid(scaled, sigmoid);
        }
    }
#endif

// END _DOWN_GATE_INJECT_SOURCE

// MARK: - _DOWN_GATE_INJECT_FUSED_SOURCE

    #pragma clang fp contract(off)
    const size_t idx = (size_t)thread_position_in_grid.x;
    const size_t stride = (size_t)(LOWRANK + HC);
    const size_t down_total = (size_t)ROWS * (size_t)LOWRANK;
    if (idx < down_total) {
        const size_t r = idx / (size_t)LOWRANK;
        const size_t c = idx - r * (size_t)LOWRANK;
        const T projected = down_inject_raw[r * stride + c];
        const T scaled = projected / T(HC);
        mix[idx] = scaled * hc_sigmoid(scaled, sigmoid);
    } else {
        const size_t iidx = idx - down_total;
        if (iidx < (size_t)ROWS * (size_t)HC) {
            const size_t r = iidx / (size_t)HC;
            const size_t c = iidx - r * (size_t)HC;
            const T logit = down_inject_raw[r * stride + (size_t)LOWRANK + c];
            const T scaled = logit / T(HC);
            inject[iidx] = T(2) * hc_sigmoid(scaled, sigmoid);
        }
    }

// END _DOWN_GATE_INJECT_FUSED_SOURCE

// MARK: - _UP_MIX_FROM_RAW_SOURCE

    #pragma clang fp contract(off)
    const uint idx = thread_position_in_grid.x;
    const uint total = (uint)(ROWS * D);
    if (idx >= total) {
        return;
    }
    const uint t = idx / (uint)D;
    const uint c = idx - t * (uint)D;
    const size_t row_base = (size_t)t * HCD + c;
    T total_sum = T(0);
    for (int s = 0; s < HC; ++s) {
        const size_t off = row_base + (size_t)s * D;
        const T gate = hc_sigmoid(up_raw[off], sigmoid + 65536);
        const T product = gate * normed[off];
        // Match MLX's small column reduce: seed each stream from +0 and add in order.
        const T lane_total = product + T(0);
        total_sum = (s == 0) ? lane_total : T(lane_total + total_sum);
    }
    mixed[(size_t)t * D + c] = total_sum * T(INV_HC);

// END _UP_MIX_FROM_RAW_SOURCE

// MARK: - _DOWN1_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const device T* no_bias = nullptr;
    // The library's own threadgroup scratch: BN * (rows a threadgroup + TM).
    threadgroup typename DefaultAccT<T>::type tgp[GEMV1_BN * (GEMV1_BM * 4 + 4)];
    const int sg_row = (int)sg / GEMV1_BN;  // which four rows of the block
    const bool writer = (sg % GEMV1_BN) == 0 && lane == 0;
    if (block < DOWN_BLOCKS) {
        GEMVKernel<T, GEMV1_BM, GEMV1_BN, GEMV1_ARGS>::run(
            w_down, normed, no_bias, down_raw, HCD, LOWRANK, HCD, GEMV1_ONE, GEMV1_ZERO, GEMV1_STRIDE,
            tgp, uint3(block, 0, 0), thread_position_in_threadgroup, sg, lane);
        const int first = (int)block * (GEMV1_BM * 4) + sg_row * 4;
        if (writer && first < LOWRANK) {
            for (int i = 0; i < 4; ++i) {
                const T projected = down_raw[first + i];
                const T scaled = projected / T(HC);
                mix[first + i] = scaled * hc_sigmoid(scaled, sigmoid);
            }
        }
    } else if (INJECT) {
        const uint iblock = block - DOWN_BLOCKS;
        GEMVKernel<T, GEMV1_BM, GEMV1_BN, GEMV1_ARGS>::run(
            w_inject, normed, no_bias, inject_raw, HCD, HC, HCD, GEMV1_ONE, GEMV1_ZERO, GEMV1_STRIDE,
            tgp, uint3(iblock, 0, 0), thread_position_in_threadgroup, sg, lane);
        const int first = (int)iblock * (GEMV1_BM * 4) + sg_row * 4;
        if (writer && first < HC) {
            for (int i = 0; i < 4; ++i) {
                const T logit = inject_raw[first + i];
                const T scaled = logit / T(HC);
                inject[first + i] = T(2) * hc_sigmoid(scaled, sigmoid + INJECT_TABLE);
            }
        }
    }

// END _DOWN1_SOURCE

// MARK: - _UP1_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint c = threadgroup_position_in_grid.y;
    const device T* no_bias = nullptr;
    threadgroup typename DefaultAccT<T>::type no_tgp[1];
    device T* raw = up_raw + (size_t)c * HC;
    for (int b = 0; b < UP_BLOCKS; ++b) {
        GEMVKernel<T, 1, 1, GEMV1_ARGS>::run(
            w_up + (size_t)c * LOWRANK, mix, no_bias, raw, LOWRANK, HC, UP_LD, GEMV1_ONE, GEMV1_ZERO, GEMV1_STRIDE,
            no_tgp, uint3(b, 0, 0), thread_position_in_threadgroup, sg, lane);
    }
    if (sg == 0 && lane == 0) {
        T total = T(0);
        for (int s = 0; s < HC; ++s) {
            const T gate = hc_sigmoid(raw[s], sigmoid + 65536);
            const T product = gate * normed[(size_t)s * D + c];
            const T lane_total = product + T(0);
            total = (s == 0) ? lane_total : T(lane_total + total);
        }
        mixed[c] = total * T(INV_HC);
    }

// END _UP1_SOURCE
