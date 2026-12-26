// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen3_vl_tower.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Ported from mlx-vlm (Apache-2.0), Blaizzy/mlx-vlm, adapted to MTPLX checkpoint naming.
//
// Deepstack note: the mlx-vlm qwen3_vl reference builds one dedicated
// ``PatchMerger(use_postshuffle_norm=True)`` per entry in
// ``deepstack_visual_indexes`` and taps the hidden states of those tower
// blocks; list element ``i`` is then injected after decoder layer ``i``.
// The qwen3_5 family (which mlx-vlm's qwen3_5 model subclasses from
// qwen3_vl wholesale) hard-disables deepstack: its VisionConfig raises if
// ``deepstack_visual_indexes`` is non-empty and forces it to ``[]``. Our
// checkpoints ship ``"deepstack_visual_indexes": []`` and no
// ``deepstack_merger_list`` weights, so this port keeps the faithful
// general path (dedicated per-tap mergers) which constructs zero deepstack
// mergers for this family and returns an empty deepstack list.

// MARK: - _ROTARY_SOURCE

    #pragma clang fp contract(off)
    uint e = thread_position_in_grid.x;
    uint which = thread_position_in_grid.y;
    uint n = packed_shape[0];
    if (e >= H * n * D) return;
    uint j = e % D;
    uint t = (e / D) % n;
    uint h = e / (D * n);
    uint base = t * (3 * H * D) + which * (H * D) + h * D;
    if (which == 2) { v_out[e] = packed[base + j]; return; }
    uint jj = j < HALF ? j : j - HALF;
    float c = cosv[t * HALF + jj];
    float s = sinv[t * HALF + jj];
    float x = float(packed[base + j]);
    float r = j < HALF ? -float(packed[base + j + HALF]) : float(packed[base + j - HALF]);
    float a = x * c;
    float b = r * s;
    float o = a + b;
    if (which == 0) { q_out[e] = static_cast<T>(o); } else { k_out[e] = static_cast<T>(o); }

// END _ROTARY_SOURCE
