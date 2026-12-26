// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of gdn_conv_norm.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SRC

    constexpr int TG = 256;                   // aligned heads (8 simdgroups, <= G14 cap)
    constexpr int HEAD_SG = HD / 32;
    const float inv_scale = metal::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint c = threadgroup_position_in_grid.x * TG + tid;
    if (c >= (uint)C) return;

    threadgroup float tg_vals[TG];
    threadgroup float tg_partial[TG / 32];

    // depthwise conv over [state(0..KSIZE-2), new] + silu
    float acc = 0.0f;
    for (int t = 0; t < KSIZE - 1; ++t) {
        acc += (float)cw[c * KSIZE + t] * (float)state[t * C + c];
    }
    acc += (float)cw[c * KSIZE + (KSIZE - 1)] * (float)xnew[c];
    const float sv = acc / (1.0f + metal::exp(-acc));

    // rolled conv state
    for (int t = 0; t < KSIZE - 2; ++t) {
        state_out[t * C + c] = state[(t + 1) * C + c];
    }
    state_out[(KSIZE - 2) * C + c] = xnew[c];

    if (c >= (uint)(2 * QK)) {
        v_out[c - 2 * QK] = (T)sv;
        return;
    }

    // q/k: per-head l2norm. HEAD_SG consecutive simdgroups own one head.
    tg_vals[tid] = sv;
    float part = simd_sum(sv * sv);
    if (lane == 0) tg_partial[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint head_sg0 = (sg / uint(HEAD_SG)) * uint(HEAD_SG);
    float ssum = 0.0f;
    for (uint hsg = 0u; hsg < uint(HEAD_SG); ++hsg) {
        ssum += tg_partial[head_sg0 + hsg];
    }
    const float inv = metal::rsqrt(ssum + 1e-6f);
    const float normed = tg_vals[tid] * inv;
    if (c < (uint)QK) {
        q_out[c] = (T)(normed * inv_scale);
    } else {
        k_out[c - QK] = (T)normed;
    }

// END _SRC

// MARK: - _SRC_ROWS

    constexpr int TG = 256;                   // aligned heads (8 simdgroups, <= G14 cap)
    constexpr int HEAD_SG = HD / 32;
    const float inv_scale = metal::precise::rsqrt(float(HD));

    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = tid / 32;
    const uint lane = tid % 32;
    const uint c = threadgroup_position_in_grid.x * TG + tid;
    if (c >= (uint)C) return;

    threadgroup float tg_vals[TG];
    threadgroup float tg_partial[TG / 32];

    float w[KSIZE];
    for (int t = 0; t < KSIZE; ++t) {
        w[t] = (float)cw[c * KSIZE + t];
    }

    // stream(t): t < KSIZE-1 -> conv state row t, else xnew row t-(KSIZE-1)
    const int st_rows = KSIZE - 1;
    #define STREAM(t) ((t) < st_rows ? (float)state[(t) * C + c] : (float)xnew[((t) - st_rows) * C + c])

    const bool is_v = (c >= (uint)(2 * QK));

    for (int s = 0; s < S; ++s) {
        float acc = 0.0f;
        for (int t = 0; t < KSIZE; ++t) {
            acc = metal::fma(w[t], STREAM(s + t), acc);
        }
        const float sv = metal::precise::divide(acc, 1.0f + metal::precise::exp(-acc));
        if (is_v) {
            v_out[s * (C - 2 * QK) + (c - 2 * QK)] = (T)sv;
            continue;
        }
        tg_vals[tid] = sv;
        float part = simd_sum(sv * sv);
        if (lane == 0) tg_partial[sg] = part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint head_sg0 = (sg / uint(HEAD_SG)) * uint(HEAD_SG);
        float ssum = 0.0f;
        for (uint hsg = 0u; hsg < uint(HEAD_SG); ++hsg) {
            ssum = metal::fma(1.0f, tg_partial[head_sg0 + hsg], ssum);
        }
        const float inv = metal::precise::rsqrt(ssum + 1e-6f);
        const float normed = tg_vals[tid] * inv;
        if (c < (uint)QK) {
            q_out[s * QK + c] = (T)(normed * inv_scale);
        } else {
            k_out[s * QK + (c - QK)] = (T)normed;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // rolled conv state: last KSIZE-1 rows of the stream
    for (int t = 0; t < st_rows; ++t) {
        state_out[t * C + c] = (T)STREAM(S + t);
    }
    #undef STREAM

// END _SRC_ROWS
