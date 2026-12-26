// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_block_topk.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _RANK

    const uint j = thread_position_in_grid.x;
    const uint tid = thread_position_in_threadgroup.x;
    const uint slot = thread_position_in_grid.y;
    const uint row = slot / BLOCKS;
    const uint block = slot % BLOCKS;
    const device uint* row_keys = keys + (size_t)row * (BLOCKS * TOP);
    // The floor: the smallest of the blocks' PIVOT-th best keys.  BLOCKS * PIVOT
    // values (at least TOP) are that large, so a candidate below it is out.
    threadgroup uint lowest[8];
    uint pivot = 0xFFFFFFFFu;
    if (tid < BLOCKS) {
        pivot = row_keys[tid * TOP + (PIVOT - 1u)];
    }
    pivot = simd_min(pivot);
    if (thread_index_in_simdgroup == 0u) {
        lowest[simdgroup_index_in_threadgroup] = pivot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint floor_key = lowest[0];
    for (uint g = 1u; g < 8u; ++g) {
        floor_key = min(floor_key, lowest[g]);
    }
    if (j >= TOP) {
        return;
    }
    const uint mine = row_keys[block * TOP + j];
    if (mine < floor_key) {
        return;
    }
    uint rank = j;  // the candidates above it in its own block
    for (uint other = 0; other < BLOCKS; ++other) {
        if (other == block || rank >= TOP) {
            continue;
        }
        // How many of the other block's candidates beat this one: an equal
        // value beats it from a higher block only.  Their keys descend, so the
        // ones that beat it are a prefix; find its length.
        const device uint* theirs = row_keys + other * TOP;
        const bool ties_beat = other > block;
        uint low = 0u;
        uint high = TOP;
        // A candidate that stays in has few ahead of it in any one block:
        // look under 2 * PIVOT first.
        {
            const uint key = theirs[NEAR - 1u];
            if (ties_beat ? (key >= mine) : (key > mine)) {
                low = NEAR;
            } else {
                high = NEAR - 1u;
            }
        }
        for (uint step = 0; step < SEARCH_STEPS && low < high; ++step) {
            const uint middle = (low + high) >> 1;
            const uint key = theirs[middle];
            if (ties_beat ? (key >= mine) : (key > mine)) {
                low = middle + 1u;
            } else {
                high = middle;
            }
        }
        rank += low;
    }
    if (rank < TOP) {
        const uint local_index = local[(size_t)slot * BLOCK + (BLOCK - 1u - j)];
        part[(size_t)row * TOP + (TOP - 1u - rank)] = block * BLOCK + local_index;
    }

// END _RANK
