// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_rows_attend.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SCORES_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint pair = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint kvh = pair / ROWS;
    const uint row = pair % ROWS;
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)keys_shape[2];
    const size_t token = (size_t)token_idx[(size_t)row * SELECTED + first];
    const device T* mat = keys + ((size_t)kvh * capacity + token) * DIM;
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const size_t slot = (size_t)(kvh * REP + group * SCORE_HEADS + j) * ROWS + row;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat, q + slot * DIM, no_bias, scores + slot * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }

// END _SCORES_SOURCE

// MARK: - _VALUES_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint head = slot / ROWS;
    const uint row = slot % ROWS;
    const uint kvh = head / REP;
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)values_shape[2];
    GEMVTKernel<T, 1, VALUE_BN, 8, 4, 4, VALUE_TN, false>::run(
        values + (size_t)kvh * capacity * DIM,
        probs + (size_t)slot * SELECTED,
        token_idx + (size_t)row * SELECTED,
        no_bias,
        out + (size_t)slot * DIM,
        SELECTED, DIM, DIM, 1.0f, 0.0f, 0, no_memory,
        uint3(tile, 0, 0), uint3(lane, sg, 0), sg, lane);

// END _VALUES_SOURCE

// MARK: - _BATCHED_SCORES_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint unit = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint kv_rows = KV_HEADS * ROWS;
    const uint b = unit / kv_rows;
    const uint rem = unit - b * kv_rows;
    const uint kvh = rem / ROWS;
    const uint row = rem - kvh * ROWS;
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)keys_shape[2];
    const size_t token = (size_t)token_idx[((size_t)b * ROWS + row) * SELECTED + first];
    const device T* mat = keys + (((size_t)b * KV_HEADS + kvh) * capacity + token) * DIM;
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const uint head = kvh * REP + group * SCORE_HEADS + j;
        const size_t slot = ((size_t)b * HEADS + head) * ROWS + row;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat, q + slot * DIM, no_bias, scores + slot * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }

// END _BATCHED_SCORES_SOURCE

// MARK: - _BATCHED_VALUES_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint head_rows = HEADS * ROWS;
    const uint b = slot / head_rows;
    const uint rem = slot - b * head_rows;
    const uint head = rem / ROWS;
    const uint row = rem - head * ROWS;
    const uint kvh = head / REP;
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)values_shape[2];
    GEMVTKernel<T, 1, VALUE_BN, 8, 4, 4, VALUE_TN, false>::run(
        values + ((size_t)b * KV_HEADS + kvh) * capacity * DIM,
        probs + (size_t)slot * SELECTED,
        token_idx + ((size_t)b * ROWS + row) * SELECTED,
        no_bias,
        out + (size_t)slot * DIM,
        SELECTED, DIM, DIM, 1.0f, 0.0f, 0, no_memory,
        uint3(tile, 0, 0), uint3(lane, sg, 0), sg, lane);

// END _BATCHED_VALUES_SOURCE

// MARK: - _PAGED_BATCHED_SCORES_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint unit = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint kv_rows = KV_HEADS * ROWS;
    const uint b = unit / kv_rows;
    const uint rem = unit - b * kv_rows;
    const uint kvh = rem / ROWS;
    const uint row = rem - kvh * ROWS;
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t max_pages = (size_t)page_table_shape[1];
    const uint token = (uint)max(0, token_idx[((size_t)b * ROWS + row) * SELECTED + first]);
    const uint lp = token / PAGE_SIZE;
    const uint ip = token - lp * PAGE_SIZE;
    const size_t pp = (lp < (uint)max_pages)
        ? (size_t)max(0, page_table[(size_t)b * max_pages + (size_t)lp])
        : 0u;
    const device T* mat =
        keys + (((pp * (size_t)KV_HEADS + (size_t)kvh) * (size_t)PAGE_SIZE) + (size_t)ip) * (size_t)DIM;
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const uint head = kvh * REP + group * SCORE_HEADS + j;
        const size_t slot = ((size_t)b * HEADS + head) * ROWS + row;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat, q + slot * DIM, no_bias, scores + slot * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }

// END _PAGED_BATCHED_SCORES_SOURCE

// MARK: - _PAGED_BATCHED_VALUES_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint head_rows = HEADS * ROWS;
    const uint b = slot / head_rows;
    const uint rem = slot - b * head_rows;
    const uint head = rem / ROWS;
    const uint row = rem - head * ROWS;
    const uint kvh = head / REP;
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t max_pages = (size_t)page_table_shape[1];
    GEMVTKernel<T, 1, VALUE_BN, 8, 4, 4, VALUE_TN, false>::run(
        values + (size_t)kvh * (size_t)PAGE_SIZE * (size_t)DIM,
        probs + (size_t)slot * SELECTED,
        token_idx + ((size_t)b * ROWS + row) * SELECTED,
        page_table + (size_t)b * max_pages,
        (uint)max_pages,
        no_bias,
        out + (size_t)slot * DIM,
        SELECTED, DIM, DIM, 1.0f, 0.0f, 0, no_memory,
        uint3(tile, 0, 0), uint3(lane, sg, 0), sg, lane);

// END _PAGED_BATCHED_VALUES_SOURCE

// MARK: - _PAIRED_SCORES_SOURCE

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tile = threadgroup_position_in_grid.x;
    const uint pair = threadgroup_position_in_grid.y;
    const uint group = threadgroup_position_in_grid.z;
    const uint rows_dyn = (uint)q_shape[2];
    const uint pair_rows = (rows_dyn + 1u) >> 1;
    const uint kvh = pair / pair_rows;
    const uint p_idx = pair - kvh * pair_rows;
    const uint r0 = p_idx << 1;
    const uint r1 = r0 + 1u;
    const bool has_r1 = (r1 < rows_dyn);
    const int first = int(tile) * 16 + int(sg) * 4;
    if (first >= SELECTED || r0 >= rows_dyn) {
        return;
    }
    threadgroup float no_memory[1];
    const device T* no_bias = nullptr;
    const size_t capacity = (size_t)keys_shape[2];
    const size_t kvh_base = (size_t)kvh * capacity;
    const size_t tok0 = (size_t)token_idx[(size_t)r0 * SELECTED + first];
    const device T* mat0 = keys + (kvh_base + tok0) * DIM;
    if (has_r1) {
        const size_t tok1 = (size_t)token_idx[(size_t)r1 * SELECTED + first];
        if (tok0 == tok1) {
            for (uint j = 0; j < SCORE_HEADS; ++j) {
                const size_t head_base = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn;
                const size_t slot0 = head_base + r0;
                const size_t slot1 = head_base + r1;
                GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                    mat0, q + slot0 * DIM, no_bias, scores + slot0 * SELECTED + first,
                    DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                    uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
                GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                    mat0, q + slot1 * DIM, no_bias, scores + slot1 * SELECTED + first,
                    DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                    uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
            }
            return;
        }
        for (uint j = 0; j < SCORE_HEADS; ++j) {
            const size_t slot0 = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn + r0;
            GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                mat0, q + slot0 * DIM, no_bias, scores + slot0 * SELECTED + first,
                DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
        }
        const device T* mat1 = keys + (kvh_base + tok1) * DIM;
        for (uint j = 0; j < SCORE_HEADS; ++j) {
            const size_t slot1 = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn + r1;
            GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
                mat1, q + slot1 * DIM, no_bias, scores + slot1 * SELECTED + first,
                DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
                uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
        }
        return;
    }
    for (uint j = 0; j < SCORE_HEADS; ++j) {
        const size_t slot0 = (size_t)(kvh * REP + group * SCORE_HEADS + j) * rows_dyn + r0;
        GEMVKernel<T, 4, 1, 1, 32, 4, 4, false>::run(
            mat0, q + slot0 * DIM, no_bias, scores + slot0 * SELECTED + first,
            DIM, 4, DIM, 1.0f, 0.0f, 0, no_memory,
            uint3(0, 0, 0), uint3(lane, 0, 0), 0u, lane);
    }

// END _PAIRED_SCORES_SOURCE
