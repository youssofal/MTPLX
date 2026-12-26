// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of draft_glue.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ADD_NORM

    constexpr uint NSG = TPG / 32;
    const uint t = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.x;
    threadgroup float sums[32];
    threadgroup float inv[1];
    const uint c4 = t * 4;
    const bool in_row = c4 < D;
    float x[4];
    for (uint i = 0; i < 4; ++i) {
        const size_t at = size_t(r) * D + c4 + i;
        x[i] = in_row ? Add{}(static_cast<float>(a[at]), static_cast<float>(b[at])) : 0.0f;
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
            const size_t at = size_t(r) * D + c4 + i;
            const float w = static_cast<float>(gain[c4 + i]);
            normed[at] = static_cast<T>(w * (x[i] * iv));
            summed[at] = static_cast<T>(x[i]);
        }

// END _ADD_NORM

// MARK: - _MARKOV_UPDATE

    const uint j = thread_position_in_grid.x;
    if (j >= R) return;
    const T ug = static_cast<T>(Add{}(mv[j], cond[j]));
    const T uc = static_cast<T>(Add{}(mv[R + j], cond[R + j]));
    const T uo = static_cast<T>(Add{}(mv[2 * R + j], cond[2 * R + j]));
    const T gate = static_cast<T>(Sigmoid{}(static_cast<float>(ug)));
    const T cand = static_cast<T>(Tanh{}(static_cast<float>(uc)));
    const T st = state[j];
    const T one = static_cast<T>(1.0f);
    const T keep = Multiply{}(gate, st);
    const T rest = Multiply{}(Subtract{}(one, gate), cand);
    state_out[j] = Add{}(keep, rest);
    signal[j] = static_cast<T>(Tanh{}(static_cast<float>(uo)));

// END _MARKOV_UPDATE

// MARK: - _MARKOV_RNN_STEP

    // 1-launch fused Markov RNN step: gathers table[prev], multiplies stored WT rnn_w[:, :2*R]
    // directly with FP32 accumulation (no FP32 weight cast), adds cond[i], and runs gate/cand/out
    // updates. 8 simdgroups (256 threads) per threadgroup; each simdgroup owns one output index j.
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint j = threadgroup_position_in_grid.x * 8u + sg;
    threadgroup float xbuf[2 * R];
    const size_t tok = size_t(prev[0]);
    for (uint c = tid; c < uint(2 * R); c += 256u) {
        xbuf[c] = c < uint(R) ? static_cast<float>(state[c])
                              : static_cast<float>(table[tok * R + (c - uint(R))]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (j >= uint(R)) return;
    const device WT* wg = rnn_w + size_t(j) * W_STRIDE;
    const device WT* wc = rnn_w + size_t(R + j) * W_STRIDE;
    const device WT* wo = rnn_w + size_t(2 * R + j) * W_STRIDE;
    float dg = 0.0f, dc = 0.0f, do_ = 0.0f;
    for (uint c = lane; c < uint(2 * R); c += 32u) {
        const float xv = xbuf[c];
        dg = metal::fma(static_cast<float>(wg[c]), xv, dg);
        dc = metal::fma(static_cast<float>(wc[c]), xv, dc);
        do_ = metal::fma(static_cast<float>(wo[c]), xv, do_);
    }
    dg = simd_sum(dg);
    dc = simd_sum(dc);
    do_ = simd_sum(do_);
    if (lane == 0u) {
        const T ug = static_cast<T>(Add{}(dg, cond[j]));
        const T uc = static_cast<T>(Add{}(dc, cond[R + j]));
        const T uo = static_cast<T>(Add{}(do_, cond[2 * R + j]));
        const T gate = static_cast<T>(Sigmoid{}(static_cast<float>(ug)));
        const T cand = static_cast<T>(Tanh{}(static_cast<float>(uc)));
        const T st = state[j];
        const T one = static_cast<T>(1.0f);
        const T keep = Multiply{}(gate, st);
        const T rest = Multiply{}(Subtract{}(one, gate), cand);
        state_out[j] = Add{}(keep, rest);
        signal[j] = static_cast<T>(Tanh{}(static_cast<float>(uo)));
    }

// END _MARKOV_RNN_STEP

// MARK: - _MARKOV_FOLD_Q8_ADD

    // 1-launch fused Q8 (g64) Markov fold + bias + base score add:
    //   scores[v] = base_row[v] + fbias[v] + dot(signal, dequant_q8_g64(codes[v], scales[v], biases[v]))
    // 4 simdgroups (128 threads) per threadgroup; each simdgroup computes NR=4 vocab rows.
    // Lane l owns 8 consecutive signal values per 256-dim block, all inside one 64-weight group.
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint v0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u;
    constexpr uint BLKS = R / 256u;
    constexpr uint WORDS_ROW = R / 4u;
    constexpr uint GROUPS_ROW = R / 64u;
    float x[BLKS][8];
    float xsum[BLKS];
    for (uint b = 0u; b < BLKS; ++b) {
        float s = 0.0f;
        const uint base_c = b * 256u + lane * 8u;
        for (uint e = 0u; e < 8u; ++e) {
            const float v = static_cast<float>(signal[base_c + e]);
            x[b][e] = v;
            s += v;
        }
        xsum[b] = s;
    }
    const uint g_off = lane >> 3;
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint v = v0 + rr;
        if (v >= uint(V)) break;
        const device uint* wrow = codes + size_t(v) * WORDS_ROW;
        const device ST* srow = scales + size_t(v) * GROUPS_ROW;
        const device ST* brow = biases + size_t(v) * GROUPS_ROW;
        float acc = 0.0f;
        for (uint b = 0u; b < BLKS; ++b) {
            const uint2 w = *reinterpret_cast<const device uint2*>(wrow + b * 64u + lane * 2u);
            const uint gi = b * 4u + g_off;
            const float sc = static_cast<float>(srow[gi]);
            const float bi = static_cast<float>(brow[gi]);
            float qdot = x[b][0] * float(w.x & 0xFFu);
            qdot = metal::fma(x[b][1], float((w.x >> 8) & 0xFFu), qdot);
            qdot = metal::fma(x[b][2], float((w.x >> 16) & 0xFFu), qdot);
            qdot = metal::fma(x[b][3], float(w.x >> 24), qdot);
            qdot = metal::fma(x[b][4], float(w.y & 0xFFu), qdot);
            qdot = metal::fma(x[b][5], float((w.y >> 8) & 0xFFu), qdot);
            qdot = metal::fma(x[b][6], float((w.y >> 16) & 0xFFu), qdot);
            qdot = metal::fma(x[b][7], float(w.y >> 24), qdot);
            acc += metal::fma(sc, qdot, bi * xsum[b]);
        }
        const float total = simd_sum(acc);
        if (lane == 0u) {
            const OT qval = static_cast<OT>(total);
            const OT bval = static_cast<OT>(static_cast<float>(qval) + static_cast<float>(fbias[v]));
            out[v] = static_cast<OT>(static_cast<float>(base_row[v]) + static_cast<float>(bval));
        }
    }

// END _MARKOV_FOLD_Q8_ADD

// MARK: - _MARKOV_FOLD_DENSE_ADD

    // 1-launch fused dense 16-bit Markov fold + bias + base score add (rollback when Q8 is off).
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint v0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u;
    constexpr uint BLKS = R / 256u;
    constexpr uint ROW_STRIDE = R + 1u;
    float x[BLKS][8];
    for (uint b = 0u; b < BLKS; ++b) {
        const uint base_c = b * 256u + lane * 8u;
        for (uint e = 0u; e < 8u; ++e)
            x[b][e] = static_cast<float>(signal[base_c + e]);
    }
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint v = v0 + rr;
        if (v >= uint(V)) break;
        const device FT* frow = folded + size_t(v) * ROW_STRIDE;
        float acc = 0.0f;
        for (uint b = 0u; b < BLKS; ++b) {
            const uint base_c = b * 256u + lane * 8u;
            for (uint e = 0u; e < 8u; ++e)
                acc = metal::fma(static_cast<float>(frow[base_c + e]), x[b][e], acc);
        }
        const float total = simd_sum(acc);
        if (lane == 0u) {
            const OT bval = static_cast<OT>(static_cast<float>(frow[R]) + total);
            out[v] = static_cast<OT>(static_cast<float>(base_row[v]) + static_cast<float>(bval));
        }
    }

// END _MARKOV_FOLD_DENSE_ADD
