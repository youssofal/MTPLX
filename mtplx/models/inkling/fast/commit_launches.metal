// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of commit_launches.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _COMMIT_BOUNDS

    // Single-simdgroup exact replacement for fast_round.commit_count + status==0 guard.
    // packet[0] = n (accepted proposals, 0..ROWS-1), packet[1] = status (0 = OK),
    // packet[2..2+ROWS-1] = candidate emitted tokens, stops[0..NSTOPS-1] = stop ids (-2 pad).
    const uint lane = thread_index_in_simdgroup;
    const int n = packet[0];
    const int status = packet[1];
    const int rem = remaining[0];
    int first = ROWS;
    if (lane < uint(ROWS)) {
        const int tok = packet[2 + lane];
        bool hit = false;
        if (int(lane) <= n) {
            for (uint s = 0; s < uint(NSTOPS); ++s) {
                if (tok == stops[s]) {
                    hit = true;
                    break;
                }
            }
        }
        if (hit) first = int(lane);
    }
    first = simd_min(first);
    if (lane == 0) {
        const int rem_pos = rem > 0 ? rem : 0;
        const int n_pos = n >= 0 ? n : 0;
        const int emitted = min(min(n_pos + 1, rem_pos), first + 1);
        const int raw_kept = (status == 0 && rem_pos > 0) ? (1 + min(n_pos, emitted)) : 0;
        const int clamped_kept = min(max(raw_kept, 0), ROWS);
        const int bound = (status == 0 && rem_pos > 0) ? min(ROWS, min(rem_pos + 1, first + 2)) : 0;
        kept_emitted[0] = uint(clamped_kept);
        kept_emitted[1] = uint(max(emitted, 0));
        max_keep[0] = uint(max(bound, 0));
    }

// END _COMMIT_BOUNDS

// MARK: - _TAILS_PAIR

    uint gid = thread_position_in_grid.x;
    const uint a0 = KEEP * A0, a1 = KEEP * A1, a2 = KEEP * A2, a3 = KEEP * A3;
    const uint b0 = KEEP * B0, b1 = KEEP * B1, b2 = KEEP * B2, b3 = KEEP * B3;
    const uint k = kept[0];
    if (gid < a0) { uint r = gid / A0, c = gid % A0, s = r + k;
        oa0[gid] = s < KEEP ? ta0[s * A0 + c] : pa0[(s - KEEP) * A0 + c]; return; }
    gid -= a0;
    if (gid < a1) { uint r = gid / A1, c = gid % A1, s = r + k;
        oa1[gid] = s < KEEP ? ta1[s * A1 + c] : pa1[(s - KEEP) * A1 + c]; return; }
    gid -= a1;
    if (gid < a2) { uint r = gid / A2, c = gid % A2, s = r + k;
        oa2[gid] = s < KEEP ? ta2[s * A2 + c] : pa2[(s - KEEP) * A2 + c]; return; }
    gid -= a2;
    if (gid < a3) { uint r = gid / A3, c = gid % A3, s = r + k;
        oa3[gid] = s < KEEP ? ta3[s * A3 + c] : pa3[(s - KEEP) * A3 + c]; return; }
    gid -= a3;
    if (gid < b0) { uint r = gid / B0, c = gid % B0, s = r + k;
        ob0[gid] = s < KEEP ? tb0[s * B0 + c] : pb0[(s - KEEP) * B0 + c]; return; }
    gid -= b0;
    if (gid < b1) { uint r = gid / B1, c = gid % B1, s = r + k;
        ob1[gid] = s < KEEP ? tb1[s * B1 + c] : pb1[(s - KEEP) * B1 + c]; return; }
    gid -= b1;
    if (gid < b2) { uint r = gid / B2, c = gid % B2, s = r + k;
        ob2[gid] = s < KEEP ? tb2[s * B2 + c] : pb2[(s - KEEP) * B2 + c]; return; }
    gid -= b2;
    if (gid < b3) { uint r = gid / B3, c = gid % B3, s = r + k;
        ob3[gid] = s < KEEP ? tb3[s * B3 + c] : pb3[(s - KEEP) * B3 + c]; }

// END _TAILS_PAIR

// MARK: - _MIX_NORM

    constexpr uint NSG = TPG / 32;
    const uint t = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.x;
    threadgroup float sums[32];
    threadgroup float inv[1];
    const uint c4 = t * 4;
    const bool in_row = c4 < D;
    const float b0 = float(blend[ROW * 4 + 0]), b1 = float(blend[ROW * 4 + 1]);
    const float b2 = float(blend[ROW * 4 + 2]), b3 = float(blend[ROW * 4 + 3]);
    float x[4];
    for (uint i = 0; i < 4; ++i) {
        float s = 0.0f;
        if (in_row) {
            const size_t at = size_t(r) * D + c4 + i;
            s = metal::fma(s, 1.0f, metal::fma(float(h0[at]), b0, -0.0f));
            s = metal::fma(s, 1.0f, metal::fma(float(h1[at]), b1, -0.0f));
            s = metal::fma(s, 1.0f, metal::fma(float(h2[at]), b2, -0.0f));
            s = metal::fma(s, 1.0f, metal::fma(float(h3[at]), b3, -0.0f));
        }
        x[i] = s;
    }
    float acc = 0;
    for (uint i = 0; i < 4; ++i) {
        const float xval = in_row ? x[i] : 0.0f;
        acc += xval * xval;
    }
    acc = simd_sum(acc);
    if (lane == 0) sums[sg] = acc;
    if (sg == 0 && lane >= NSG) sums[lane] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const float total = simd_sum(sums[lane]);
        if (lane == 0) inv[0] = metal::precise::rsqrt(total / float(D) + as_type<float>(uint(EPS)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float iv = inv[0];
    if (in_row)
        for (uint i = 0; i < 4; ++i) {
            const float w = static_cast<float>(gain[c4 + i]);
            out[size_t(r) * D + c4 + i] = static_cast<T>(w * (x[i] * iv));
        }

// END _MIX_NORM
