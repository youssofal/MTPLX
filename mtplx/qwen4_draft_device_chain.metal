// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_draft_device_chain.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _PICK_SOURCE

    // Ranks are a permutation for finite values and distinct ids; the
    // arrays start defined so that anything else still reads in bounds.
    uint ident[TOP];
    uint by_value[TOP];
    float mass[TOP];
    uint place[TOP];
    for (uint i = 0; i < TOP; ++i) {
        ident[i] = (uint)ids[(uint)cand_local[i]];
        by_value[i] = i;
        mass[i] = 0.0f;
        place[i] = ident[i];
    }
    for (uint i = 0; i < TOP; ++i) {
        const float value = cand_vals[i];
        uint rank = 0;
        for (uint j = 0; j < TOP; ++j) {
            const float other = cand_vals[j];
            rank += (other > value || (other == value && ident[j] < ident[i])) ? 1u : 0u;
        }
        by_value[min(rank, TOP - 1u)] = i;
    }
    float kept[TOP];
    float before = 0.0f;
    const float cut = top_p[0];
    for (uint r = 0; r < TOP; ++r) {
        const uint i = by_value[r];
        const float p = cand_probs[i];
        kept[i] = before < cut ? p : 0.0f;
        before += p;
    }
    float total = 0.0f;
    for (uint i = 0; i < TOP; ++i) {
        uint rank = 0;
        for (uint j = 0; j < TOP; ++j) {
            rank += ident[j] < ident[i] ? 1u : 0u;
        }
        rank = min(rank, TOP - 1u);
        place[rank] = ident[i];
        mass[rank] = kept[i];
        total += kept[i];
    }
    const float u = uniform[0];
    float running = 0.0f;
    uint pick = 0;
    for (uint i = 0; i < TOP; ++i) {
        running += mass[i];
        if (running / total <= u) {
            pick = i + 1;
        }
    }
    pick = min(pick, TOP - 1u);
    token[0] = (int)place[pick];

// END _PICK_SOURCE
