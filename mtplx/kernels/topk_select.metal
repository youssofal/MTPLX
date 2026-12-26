// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of topk_select.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _GROUPS

    const uint group = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const float scale = inv_temperature[0];
    const size_t base = (size_t)row * VOCAB;
    uint group_best = 0u;
    for (uint m = 0; m < PER_GROUP; ++m) {
        const uint slice = group * PER_GROUP + m;
        const uint first = slice * SLICE;
        uint best = 0u;
        for (uint i = first; i < min(first + SLICE, VOCAB); ++i) {
            const float value = float(logits[base + i]) * scale;
            scaled[base + i] = value;
            best = max(best, mtplx_key(value));
        }
        slice_key[(size_t)row * (GROUPS * PER_GROUP) + slice] = best;
        group_best = max(group_best, best);
    }
    group_key[(size_t)row * GROUPS + group] = group_best;

// END _GROUPS

// MARK: - _SLICE_RANK

    const uint candidate = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const size_t keys = (size_t)row * (GROUPS * PER_GROUP);
    const size_t picks = (size_t)row * TOP;
    const uint slice = chosen_groups[picks + candidate / PER_GROUP] * PER_GROUP + candidate % PER_GROUP;
    const uint mine = slice_key[keys + slice];
    uint rank = 0;
    for (uint pick = 0; pick < TOP; ++pick) {
        const uint start = chosen_groups[picks + pick] * PER_GROUP;
        for (uint other = start; other < start + PER_GROUP; ++other) {
            const uint theirs = slice_key[keys + other];
            rank += (theirs > mine || (theirs == mine && other < slice)) ? 1u : 0u;
        }
    }
    if (rank < TOP) {
        chosen_slices[picks + rank] = slice;
    }

// END _SLICE_RANK

// MARK: - _RANK

    const uint candidate = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y;
    const size_t base = (size_t)row * VOCAB;
    const size_t picks = (size_t)row * TOP;
    const uint index = chosen_slices[picks + candidate / SLICE] * SLICE + candidate % SLICE;
    if (index >= VOCAB) {
        return;
    }
    const float value = scaled[base + index];
    const uint key = mtplx_key(value);
    uint rank = 0;
    for (uint pick = 0; pick < TOP; ++pick) {
        const uint start = chosen_slices[picks + pick] * SLICE;
        const uint stop = min(start + SLICE, VOCAB);
        for (uint other = start; other < stop; ++other) {
            const uint theirs = mtplx_key(scaled[base + other]);
            rank += (theirs > key || (theirs == key && other < index)) ? 1u : 0u;
        }
    }
    if (rank < TOP) {
        top_idx[picks + rank] = index;
        top_vals[picks + rank] = value;
    }

// END _RANK
