// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of draft_ring.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    const uint gid = thread_position_in_grid.x;
    if (gid >= H * W * D) return;
    const uint d = gid % D, s = (gid / D) % W, h = gid / (D * W);
    const uint offset = meta[0], newest = meta[1], total = meta[2];
    const uint rows = metal::min(total, uint(W));
    TK kv = TK(0);
    TV vv = TV(0);
    if (s < rows) {
        const uint c = total - rows + s;                   // the row's time index
        if (c < offset) {
            const uint back = (offset - 1 - c) % W;           // rows between it and the newest
            const size_t at = (size_t(h) * W + (newest + W - back) % W) * D + d;
            kv = old_k[at];
            vv = old_v[at];
        } else {
            const size_t at = (size_t(h) * K + (c - offset)) * D + d;
            kv = new_k[at];
            vv = new_v[at];
        }
    }
    out_k[gid] = kv;
    out_v[gid] = vv;

// END _SOURCE

// MARK: - _RAGGED_RING_UPDATE_SOURCE

    // Multi-slot ragged split/wrap circular ring update (zero host loops, zero WAW):
    // For each slot b in [0..B), writes kept[b] accepted rows (optionally gathered via
    // path_rows[b, 0..kept-1]) into physical circular slots (newest[b] + 1 + i) % W,
    // leaving all non-overwritten slots untouched (or rebased chronologically when REBASE=true).
    const uint gid = thread_position_in_grid.x;
    const uint b = thread_position_in_grid.y;
    const uint per_slot = uint(H) * uint(W) * uint(D);
    if (gid >= per_slot || b >= uint(B)) return;

    const uint d = gid % uint(D);
    const uint s = (gid / uint(D)) % uint(W);
    const uint h = gid / (uint(D) * uint(W));

    const uint offset = offsets[b];
    const uint nw = newest_in[b];
    const uint kept = metal::min(kept_in[b], uint(K));
    const uint total = offset + kept;
    const uint rows = metal::min(total, uint(W));
    const size_t slot_base = (size_t(b) * uint(H) + size_t(h)) * uint(W);
    const size_t new_base = (size_t(b) * uint(H) + size_t(h)) * uint(K);

    if (REBASE) {
        // Chronological rebase into [0..rows), matching W8 observe_rows / _make_ring bit-for-bit!
        TK kv = TK(0);
        TV vv = TV(0);
        if (s < rows) {
            const uint c = total - rows + s;
            if (c < offset) {
                const uint back = (offset - 1u - c) % uint(W);
                const uint phys = (nw + uint(W) - back) % uint(W);
                const size_t at = (slot_base + size_t(phys)) * uint(D) + size_t(d);
                kv = old_k[at];
                vv = old_v[at];
            } else {
                const uint rel_i = c - offset;
                const uint src_r = HAS_PATH ? uint(path_rows[b * uint(K) + rel_i]) : rel_i;
                const size_t at = (new_base + size_t(src_r)) * uint(D) + size_t(d);
                kv = new_k[at];
                vv = new_v[at];
            }
        }
        const size_t out_at = (slot_base + size_t(s)) * uint(D) + size_t(d);
        out_k[out_at] = kv;
        out_v[out_at] = vv;
    } else {
        // True circular in-place-compatible split/wrap placement:
        // write accepted row i in [0..kept) at physical slot (nw + 1 + i) % W; keep all other slots.
        const size_t cur_at = (slot_base + size_t(s)) * uint(D) + size_t(d);
        TK kv = old_k[cur_at];
        TV vv = old_v[cur_at];
        if (kept > 0u) {
            const uint start = (offset == 0u) ? 0u : ((nw + 1u) % uint(W));
            const uint delta = (s + uint(W) - start) % uint(W);
            if (delta < kept) {
                // If kept > W (impossible since kept <= K <= W), delta is unique in [0..kept).
                const uint src_r = HAS_PATH ? uint(path_rows[b * uint(K) + delta]) : delta;
                const size_t at = (new_base + size_t(src_r)) * uint(D) + size_t(d);
                kv = new_k[at];
                vv = new_v[at];
            }
        }
        out_k[cur_at] = kv;
        out_v[cur_at] = vv;
    }

// END _RAGGED_RING_UPDATE_SOURCE

// MARK: - _RING_ATTEND_SW_SOURCE

    // Pure-Metal split/wrap + ragged-slot + child-relative-position ring attention.
    // Grid: (32 * QH, W_OWN, B); Threadgroup: (32, 1, 1) -> one simdgroup per (b, q_row, q_head).
    // Walks Segment 1 [ring_start..CAP), Segment 2 [0..seg2_len), then own/tree rows [0..W_OWN).
    const int qh = int(threadgroup_position_in_grid.x);
    const int qr = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const uint lane = thread_index_in_simdgroup;
    if (qh >= QH || qr >= W_OWN || b >= B) return;

    const int kh = qh / G;
    const int valid_count = metal::min(int(valid_counts[b]), CAP);
    const int nw = int(newest_in[b]);
    const int win = WINDOW_SIZE;

    const int dep_q = HAS_CHILD_POS ? int(child_rel_pos[b * W_OWN + qr]) : qr;
    const uint amask_q = HAS_ANC_MASK ? anc_masks[b * W_OWN + qr] : 0u;
    if (!HAS_CHILD_POS) { (void)child_rel_pos; }
    if (!HAS_ANC_MASK) { (void)anc_masks; }

    constexpr int ELEMS = D / 32;
    const float scale = as_type<float>(uint(SCALE_BITS));
    float qv[ELEMS];
    const size_t q_base = ((size_t(b) * size_t(W_OWN) + size_t(qr)) * size_t(QH) + size_t(qh)) * size_t(D);
    #pragma clang loop unroll(full)
    for (int e = 0; e < ELEMS; ++e) {
        qv[e] = float(q[q_base + size_t(lane * ELEMS + e)]) * scale;
    }

    float rel_v[HAS_REL ? RD : 1];
    if (HAS_REL) {
        const size_t r_base = ((size_t(b) * size_t(W_OWN) + size_t(qr)) * size_t(QH) + size_t(qh)) * size_t(RD);
        #pragma clang loop unroll(full)
        for (int rd = 0; rd < RD; ++rd) {
            rel_v[rd] = float(rel[r_base + size_t(rd)]);
        }
    } else {
        (void)rel;
        (void)rel_basis;
        (void)rel_v;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    if (HAS_SINK) {
        m_run = float(sink[(size_t(b) * size_t(W_OWN) + size_t(qr)) * size_t(QH) + size_t(qh)]);
        l_run = 1.0f;
    } else {
        (void)sink;
    }

    float acc_o[ELEMS];
    #pragma clang loop unroll(full)
    for (int e = 0; e < ELEMS; ++e) acc_o[e] = 0.0f;

    // 1. Committed ring history decomposed into Segment 1 and Segment 2 (no modulo in inner loop!).
    const int ring_start = (valid_count > 0 && CAP > 0)
        ? (((nw + 1 - valid_count) % CAP + CAP) % CAP)
        : 0;
    const int seg1_len = (valid_count > 0) ? metal::min(valid_count, CAP - ring_start) : 0;
    const int seg2_len = valid_count - seg1_len;
    const size_t ring_base = (size_t(b) * size_t(KH) + size_t(kh)) * size_t(CAP);

    for (int seg = 0; seg < 2; ++seg) {
        const int seg_len = (seg == 0) ? seg1_len : seg2_len;
        if (seg_len <= 0) continue;
        const int phys0 = (seg == 0) ? ring_start : 0;
        const int log0 = (seg == 0) ? 0 : seg1_len;
        for (int i = 0; i < seg_len; ++i) {
            const int dist = (valid_count - (log0 + i)) + dep_q;
            if (win > 0 && (dist < 0 || dist >= win)) continue;
            const size_t kv_off = (ring_base + size_t(phys0 + i)) * size_t(D) + size_t(lane * ELEMS);
            float dot_p = 0.0f;
            float vd[ELEMS];
            #pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                dot_p = metal::fma(qv[e], float(ring_k[kv_off + size_t(e)]), dot_p);
                vd[e] = float(ring_v[kv_off + size_t(e)]);
            }
            float bias = 0.0f;
            if (HAS_REL && dist >= 0 && dist < EXTENT) {
                #pragma clang loop unroll(full)
                for (int rd = 0; rd < RD; ++rd) {
                    const size_t idx = REL_BASIS_T
                        ? (size_t(dist) * size_t(RD) + size_t(rd))
                        : (size_t(rd) * size_t(EXTENT) + size_t(dist));
                    bias = metal::fma(rel_v[rd], float(rel_basis[idx]), bias);
                }
            }
            const float sc = simd_sum(dot_p) + bias;
            const float m_new = metal::max(m_run, sc);
            const float alpha = (m_run == -INFINITY) ? 0.0f
                              : ((m_new == m_run) ? 1.0f : metal::fast::exp(m_run - m_new));
            const float p = metal::fast::exp(sc - m_new);
            l_run = metal::fma(l_run, alpha, p);
            m_run = m_new;
            #pragma clang loop unroll(full)
            for (int e = 0; e < ELEMS; ++e) {
                acc_o[e] = metal::fma(acc_o[e], alpha, p * vd[e]);
            }
        }
    }

    // 2. Own / Tree rows [0..W_OWN) with child-relative distance & optional ancestor mask.
    const size_t own_base = (size_t(b) * size_t(KH) + size_t(kh)) * size_t(W_OWN);
    for (int c = 0; c < W_OWN; ++c) {
        const int dep_c = HAS_CHILD_POS ? int(child_rel_pos[b * W_OWN + c]) : c;
        const int dist = dep_q - dep_c;
        bool vis = false;
        if (HAS_ANC_MASK) {
            vis = (((amask_q >> uint(c)) & 1u) != 0u) && (win <= 0 || (dist >= 0 && dist < win));
        } else {
            vis = (c <= qr) && (dist >= 0) && (win <= 0 || dist < win);
        }
        if (!vis) continue;
        const size_t kv_off = (own_base + size_t(c)) * size_t(D) + size_t(lane * ELEMS);
        float dot_p = 0.0f;
        float vd[ELEMS];
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            dot_p = metal::fma(qv[e], float(own_k[kv_off + size_t(e)]), dot_p);
            vd[e] = float(own_v[kv_off + size_t(e)]);
        }
        float bias = 0.0f;
        if (HAS_REL && dist >= 0 && dist < EXTENT) {
            #pragma clang loop unroll(full)
            for (int rd = 0; rd < RD; ++rd) {
                const size_t idx = REL_BASIS_T
                    ? (size_t(dist) * size_t(RD) + size_t(rd))
                    : (size_t(rd) * size_t(EXTENT) + size_t(dist));
                bias = metal::fma(rel_v[rd], float(rel_basis[idx]), bias);
            }
        }
        const float sc = simd_sum(dot_p) + bias;
        const float m_new = metal::max(m_run, sc);
        const float alpha = (m_run == -INFINITY) ? 0.0f
                          : ((m_new == m_run) ? 1.0f : metal::fast::exp(m_run - m_new));
        const float p = metal::fast::exp(sc - m_new);
        l_run = metal::fma(l_run, alpha, p);
        m_run = m_new;
        #pragma clang loop unroll(full)
        for (int e = 0; e < ELEMS; ++e) {
            acc_o[e] = metal::fma(acc_o[e], alpha, p * vd[e]);
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    #pragma clang loop unroll(full)
    for (int e = 0; e < ELEMS; ++e) {
        out[q_base + size_t(lane * ELEMS + e)] = static_cast<T>(acc_o[e] * inv_l);
    }

// END _RING_ATTEND_SW_SOURCE
