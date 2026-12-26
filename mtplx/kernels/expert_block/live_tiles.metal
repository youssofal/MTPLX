// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of live_tiles.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ROUTE

    const uint tid = thread_position_in_threadgroup.x;
    const uint warp = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row = tid / ROW_THREADS;
    const uint local = tid % ROW_THREADS;
    const uint row_warp = local / 32;

    threadgroup float reduction[ROWS * ROW_WARPS];
    threadgroup uint winners[ROWS * TOP_K];
    threadgroup uint best_in_warp[ROWS * ROW_WARPS];
    threadgroup T kept_mass[ROWS * TOP_K];
    float values[READS];
    uint candidates[READS];
    float maximum = -INFINITY;
    for (uint j = 0; j < READS; ++j) {
        const uint expert = local * READS + j;
        values[j] = expert < EXPERTS ? float(logits[row * EXPERTS + expert]) : -INFINITY;
        if (values[j] > maximum) maximum = values[j];
    }
    maximum = simd_max(maximum);
    if (lane == 0) reduction[row * ROW_WARPS + row_warp] = maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    maximum = simd_max(lane < ROW_WARPS ? reduction[row * ROW_WARPS + lane] : -INFINITY);
    float total = 0;
    for (uint j = 0; j < READS; ++j) {
        values[j] = softmax_exp(values[j] - maximum);
        total += values[j];
    }
    total = simd_sum(total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) reduction[row * ROW_WARPS + row_warp] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = 1.0f / simd_sum(lane < ROW_WARPS ? reduction[row * ROW_WARPS + lane] : 0.0f);
    for (uint j = 0; j < READS; ++j) {
        const uint expert = local * READS + j;
        const T mass = T(values[j] * inverse);
        if (expert < EXPERTS) gates[row * EXPERTS + expert] = mass;
        candidates[j] = expert < EXPERTS ? (uint(as_type<ushort>(mass)) << 16) | (expert + 1) : 0;
    }
    for (uint rank = 0; rank < TOP_K; ++rank) {
        uint best = 0;
        for (uint j = 0; j < READS; ++j) best = max(best, candidates[j]);
        best = simd_max(best);
        if (lane == 0) best_in_warp[row * ROW_WARPS + row_warp] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint picked = simd_max(lane < ROW_WARPS ? best_in_warp[row * ROW_WARPS + lane] : 0u);
        const uint slot = row * TOP_K + TOP_K - rank - 1;
        if (local == 0) {
            winners[slot] = (picked & 0xffffu) - 1u;
            expert_ids[slot] = winners[slot];
            kept_mass[slot] = as_type<T>(ushort(picked >> 16));
        }
        for (uint j = 0; j < READS; ++j) if (candidates[j] == picked) candidates[j] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (local == 0) {
        T mass = T(0);
        for (uint j = 0; j < TOP_K; ++j) mass = T(float(mass) + float(kept_mass[row * TOP_K + j]));
        for (uint j = 0; j < TOP_K; ++j) {
            const T value = kept_mass[row * TOP_K + j];
            scores[row * TOP_K + j] = NORMALIZE ? T(float(value) / float(mass)) : value;
        }
    }

    // Every TILE-th occurrence of an expert owns its next tile. An exclusive
    // scan assigns consecutive tile indices before the owners fill them.
    threadgroup uint tile_counts[ROWS * ROW_WARPS];
    uint occurrence = 0;
    if (tid < PAIRS) {
        for (uint j = 0; j < tid; ++j) occurrence += winners[j] == winners[tid];
    }
    const uint owner = tid < PAIRS && occurrence % TILE == 0;
    uint tile = simd_prefix_exclusive_sum(owner);
    const uint count = simd_sum(owner);
    if (lane == 0) tile_counts[warp] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0; j < warp; ++j) tile += tile_counts[j];
    if (owner) {
        constexpr uint header = DOWN_BLOCKS ? 2 : 0;
        const uint base = tile * (TILE + header);
        uint used = 0;
        for (uint j = tid; j < PAIRS && used < TILE; ++j) {
            if (winners[j] == winners[tid]) slots[base + header + used++] = j;
        }
        if (DOWN_BLOCKS) {
            slots[base] = used;
            slots[base + 1] = tid;
        }
        while (used < TILE) slots[base + header + used++] = PAIRS;
    }
    if (tid == 0) {
        uint live = 0;
        for (uint j = 0; j < ROWS * ROW_WARPS; ++j) live += tile_counts[j];
        dims[0] = BLOCKS;
        dims[1] = live;
        dims[2] = 1;
        if (DOWN_BLOCKS) { dims[3] = DOWN_BLOCKS; dims[4] = live; dims[5] = 1; }
    }

// END _ROUTE
