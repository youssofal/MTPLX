// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of tail.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SELECT

    // --- ours: the k greatest under (probability, index), least first ---
    threadgroup_barrier(mem_flags::mem_device);
    const uint eb_row = threadgroup_position_in_grid.x;
    const device T* eb_p = gates + eb_row * uint(EB_EXPERTS);
    for (uint eb_i = 0; eb_i < uint(EB_READS); ++eb_i) {
        const uint mine = thread_position_in_threadgroup.x * uint(EB_READS) + eb_i;
        if (mine >= uint(EB_EXPERTS)) {
            break;
        }
        const float value = float(eb_p[mine]);
        uint above = 0u;
        for (uint other = 0; other < uint(EB_EXPERTS); ++other) {
            const float theirs = float(eb_p[other]);
            above += (theirs > value || (theirs == value && other > mine)) ? 1u : 0u;
        }
        if (above < uint(EB_TOP_K)) {
            const uint slot = uint(EB_TOP_K) - 1u - above;
            expert_ids[eb_row * uint(EB_TOP_K) + slot] = mine;
            eb_kept[slot] = eb_p[mine];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_position_in_threadgroup.x == 0u) {
        T total = T(0);
        for (uint slot = 0; slot < uint(EB_TOP_K); ++slot) {
            total = T(float(eb_kept[slot]) + float(total));
        }
        for (uint slot = 0; slot < uint(EB_TOP_K); ++slot) {
            scores[eb_row * uint(EB_TOP_K) + slot] =
                EB_NORM != 0 ? T(float(eb_kept[slot]) / float(total)) : eb_kept[slot];
        }
    }

// END _SELECT
