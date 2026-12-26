// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of pass_messages.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    // One simdgroup per (visit, panel row, query). The scores arrive as one (visits * 4, W * S)
    // array: visit k's query q is row 4 k + q, panel row r's prior states are columns r S .. r S + S - 1.
    // Each score is multiplied by the scale on its own (RC6 rounds that product), then the
    // single-simdgroup softmax runs over the row's S values; the weights are written visit-major,
    // (visits, W, 4, S), so a visit's rows are one contiguous block.
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.x;
    const uint q = g % NQ;
    const uint r = (g / NQ) % W;
    const uint k = g / (NQ * W);
    const uint from = (k * NQ + q) * (W * S) + r * S;
    float slot[4];
    for (uint i = 0; i < 4; ++i) {
        const uint s = lane * 4 + i;
        slot[i] = s < S ? scores[from + s] * as_type<float>(uint(SCALE)) : -INFINITY;
    }
    share_four(slot);
    const uint to = ((k * W + r) * NQ + q) * S;
    for (uint i = 0; i < 4; ++i) {
        const uint s = lane * 4 + i;
        if (s < S) weights[to + s] = slot[i];
    }

// END _SOURCE
