// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of kernels.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _DYN_CONV_BODY

    const uint idx = thread_position_in_grid.x;
    const uint total = uint(B * L * H);
    if (idx >= total) return;
    const int ch = int(idx) % H;
    const int rem = int(idx) / H;
    const int pos = rem % L;
    const int b = rem / L;
    const int grp = ch / GS;
    const int n_groups = H / GS;
    const int row_base = b * L;
    T acc = T(0);
    for (int tap = 0; tap < KS; ++tap) {
        const T src = (pos >= tap) ? x[(row_base + (pos - tap)) * H + ch] : T(0);
        const int base_row = (PACKED_DYN != 0) ? (STAGE * KS + tap) : tap;
        const T base_term = T(float(base[base_row * H + ch]) * float(src));
        acc = T(float(acc) + float(base_term));
        const int dyn_idx = (PACKED_DYN != 0)
            ? ((((row_base + pos) * 2 + STAGE) * KS + tap) * n_groups + grp)
            : (((row_base + pos) * KS + tap) * n_groups + grp);
        const T dyn_coeff = dyn[dyn_idx];
        const T dyn_term = T(float(dyn_coeff) * float(src));
        acc = T(float(acc) + float(dyn_term));
    }

// END _DYN_CONV_BODY

// MARK: - _QKV_PREP_SOURCE

    // Grid: x = 32 * (QH + 2*KH) (1 simdgroup per output head), y = B * L.
    const uint head_idx = threadgroup_position_in_grid.x;
    const uint row_idx = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint total_heads = uint(QH + 2 * KH);
    if (head_idx >= total_heads || row_idx >= uint(B * L)) return;

    const int b = int(row_idx) / L;
    const int pos = int(row_idx) % L;
    const int q_dim = QH * HD;
    const int kv_dim = KH * HD;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const device T* row_ptr = qkv + size_t(row_idx) * size_t(qkv_dim);

    if (head_idx >= uint(QH + KH)) {
        // V head: direct transpose copy.
        const int h = int(head_idx) - (QH + KH);
        const device T* src = row_ptr + q_dim + kv_dim + h * HD;
        device T* dst = v_out + size_t((b * KH + h) * L + pos) * size_t(HD);
        for (int d = int(lane); d < HD; d += 32) {
            dst[d] = src[d];
        }
        return;
    }

    const bool is_q = (head_idx < uint(QH));
    const int h = is_q ? int(head_idx) : (int(head_idx) - QH);
    const device T* src = is_q ? (row_ptr + h * HD) : (row_ptr + q_dim + h * HD);
    const device T* nw = is_q ? q_norm : k_norm;
    device T* dst = is_q
        ? (q_out + size_t((b * QH + h) * L + pos) * size_t(HD))
        : (k_out + size_t((b * KH + h) * L + pos) * size_t(HD));

    const float eps = as_type<float>(uint(EPS_BITS));
    const float log_theta = as_type<float>(uint(LOG_THETA_BITS));
    const int off = (PER_BATCH_OFF != 0) ? offsets[b] : offsets[0];
    const float pos_f = float(off + pos);

    float ss = 0.0f;
    for (int d = int(lane); d < HD; d += 32) {
        const float v = float(src[d]);
        ss = metal::fma(v, v, ss);
    }
    ss = simd_sum(ss);
    const float inv_rms = metal::rsqrt(ss / float(HD) + eps);

    const int half_d = HD / 2;
    const float inv_hd = 2.0f / float(HD);
    for (int i = int(lane); i < half_d; i += 32) {
        const float x0 = float(T(float(src[i]) * inv_rms * float(nw[i])));
        const float x1 = float(T(float(src[i + half_d]) * inv_rms * float(nw[i + half_d])));
        const float freq = metal::exp(-log_theta * (float(i) * inv_hd));
        const float ang = pos_f * freq;
        const float c = metal::cos(ang);
        const float s = metal::sin(ang);
        dst[i] = T(x0 * c - x1 * s);
        dst[i + half_d] = T(x1 * c + x0 * s);
    }

// END _QKV_PREP_SOURCE

// MARK: - _RING_MASK_SOURCE

    const uint idx = thread_position_in_grid.x;
    const int kv_len = CAP + Q_LEN;
    const uint total = uint(B * Q_LEN * kv_len);
    if (idx >= total) return;

    const int col = int(idx) % kv_len;
    const int rem = int(idx) / kv_len;
    const int q_i = rem % Q_LEN;
    const int b = rem / Q_LEN;

    const int meta_base = (PER_BATCH != 0) ? (b * 3) : 0;
    const int base_p = ctx_meta[meta_base + 0];
    const int stored_n = ctx_meta[meta_base + 1];
    const int write_p = ctx_meta[meta_base + 2];
    const int anc_p = (PER_BATCH != 0) ? anchor_pos[b] : anchor_pos[0];
    const int q_pos = anc_p + q_i;

    bool allowed = false;
    if (col < CAP) {
        const bool is_full = (stored_n >= CAP);
        const int chrono = is_full ? ((col - write_p + CAP) % CAP) : col;
        bool valid_slot = is_full ? true : (col < stored_n);
        if (WINDOW > 0) {
            const int min_chrono = metal::max(stored_n - (WINDOW - 1), 0);
            valid_slot = valid_slot && (chrono >= min_chrono);
        }
        if (IS_SLIDING != 0 && WINDOW > 0) {
            const int slot_pos = base_p + chrono;
            const int dist = (q_pos >= slot_pos) ? (q_pos - slot_pos) : (slot_pos - q_pos);
            allowed = valid_slot && (dist < WINDOW);
        } else {
            allowed = valid_slot;
        }
    } else {
        const int blk_j = col - CAP;
        if (IS_SLIDING != 0 && WINDOW > 0) {
            const int dist = (q_i >= blk_j) ? (q_i - blk_j) : (blk_j - q_i);
            allowed = (dist < WINDOW);
        } else {
            allowed = true;
        }
    }
    mask_out[idx] = allowed ? T(0) : T(-INFINITY);

// END _RING_MASK_SOURCE

// MARK: - _TOPK_SHARD_SOURCE

    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint shard = threadgroup_position_in_grid.x;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int chunk = (V + S - 1) / S;
    const int begin = int(shard) * chunk;
    const int end = metal::min(begin + chunk, V);
    const device T* src = logits + size_t(row) * size_t(V);

    float vals[K];
    int ids[K];
    for (int j = 0; j < K; ++j) {
        vals[j] = -INFINITY;
        ids[j] = -1;
    }

    for (int col = begin + int(tid); col < end; col += NT) {
        float cval = float(src[col]);
        if (!dflash2_better_cand(cval, col, vals[K - 1], ids[K - 1])) continue;
        int cid = col;
        for (int j = 0; j < K; ++j) {
            const bool swap_in = dflash2_better_cand(cval, cid, vals[j], ids[j]);
            const float tv = vals[j];
            const int ti = ids[j];
            vals[j] = swap_in ? cval : tv;
            ids[j] = swap_in ? cid : ti;
            cval = swap_in ? tv : cval;
            cid = swap_in ? ti : cid;
        }
    }

    threadgroup float sg_vals[NSG * K];
    threadgroup int sg_ids[NSG * K];

    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            sg_vals[sg * K + r] = (win_lane < 32u) ? top_v : -INFINITY;
            sg_ids[sg * K + r] = (win_lane < 32u) ? best_id : -1;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0) return;
    for (int j = 0; j < K; ++j) {
        vals[j] = (lane < uint(NSG)) ? sg_vals[lane * K + j] : -INFINITY;
        ids[j] = (lane < uint(NSG)) ? sg_ids[lane * K + j] : -1;
    }
    const size_t out_base = (size_t(row) * size_t(S) + size_t(shard)) * size_t(K);
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            shard_ids[out_base + r] = (win_lane < 32u) ? best_id : -1;
            shard_vals[out_base + r] = (win_lane < 32u) ? top_v : -INFINITY;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }

// END _TOPK_SHARD_SOURCE

// MARK: - _TOPK_MERGE_SOURCE

    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int total = S * K;
    const size_t in_base = size_t(row) * size_t(total);
    float vals[K];
    int ids[K];
    for (int j = 0; j < K; ++j) {
        vals[j] = -INFINITY;
        ids[j] = -1;
    }

    for (int p = int(tid); p < total; p += NT) {
        float cval = shard_vals[in_base + p];
        int cid = shard_ids[in_base + p];
        if (cid < 0 || !dflash2_better_cand(cval, cid, vals[K - 1], ids[K - 1])) continue;
        for (int j = 0; j < K; ++j) {
            const bool swap_in = dflash2_better_cand(cval, cid, vals[j], ids[j]);
            const float tv = vals[j];
            const int ti = ids[j];
            vals[j] = swap_in ? cval : tv;
            ids[j] = swap_in ? cid : ti;
            cval = swap_in ? tv : cval;
            cid = swap_in ? ti : cid;
        }
    }

    threadgroup float sg_vals[NSG * K];
    threadgroup int sg_ids[NSG * K];
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            sg_vals[sg * K + r] = (win_lane < 32u) ? top_v : -INFINITY;
            sg_ids[sg * K + r] = (win_lane < 32u) ? best_id : -1;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0) return;
    for (int j = 0; j < K; ++j) {
        vals[j] = (lane < uint(NSG)) ? sg_vals[lane * K + j] : -INFINITY;
        ids[j] = (lane < uint(NSG)) ? sg_ids[lane * K + j] : -1;
    }
    const size_t out_base = size_t(row) * size_t(K);
    for (int r = 0; r < K; ++r) {
        const float top_v = simd_max(vals[0]);
        const bool tie = (ids[0] >= 0) && (vals[0] == top_v);
        const int best_id = simd_min(tie ? ids[0] : 0x7fffffff);
        const uint win_lane = simd_min((tie && ids[0] == best_id) ? lane : 64u);
        if (lane == 0) {
            out_ids[out_base + r] = (win_lane < 32u) ? best_id : 0;
            out_vals[out_base + r] = (win_lane < 32u) ? top_v : -INFINITY;
        }
        if (lane == win_lane) {
            for (int j = 0; j + 1 < K; ++j) {
                vals[j] = vals[j + 1];
                ids[j] = ids[j + 1];
            }
            vals[K - 1] = -INFINITY;
            ids[K - 1] = -1;
        }
    }

// END _TOPK_MERGE_SOURCE

// MARK: - _SELECTOR_EDGE_SOURCE

    // Grid: x = 32 * K (one simdgroup per successor b in 0..K-1),
    //       y = 1 + (M - 1) * K (row 0 = anchor -> pos 0; row 1 + (t-1)*K + a = pos t-1 cand a -> pos t),
    //       z = B (batch lane).
    const uint row = threadgroup_position_in_grid.y;
    const uint b_lane = threadgroup_position_in_grid.z;
    const uint b = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (b >= uint(K)) return;

    const float cap = params[0];
    const float edge_w = params[1];
    const int total_rows = 1 + metal::max(0, M - 1) * K;
    auto cands_b = cands + size_t(b_lane) * size_t(M * K);
    auto unary_b = unary + size_t(b_lane) * size_t(M * K);
    const device T* hp_b = h_proj + size_t(b_lane) * size_t(M * R);

    const int pos = (row == 0u) ? 0 : (1 + int(row - 1u) / K);
    const int pred_tok = (row == 0u)
        ? anchor[b_lane]
        : cands_b[(pos - 1) * K + int(row - 1u) % K];
    const int succ_tok = cands_b[pos * K + int(b)];

    const device T* pred_row = pred_cb + size_t(pred_tok) * size_t(R);
    const device T* succ_row = succ_cb + size_t(succ_tok) * size_t(R);
    const device T* h_row = hp_b + size_t(pos) * size_t(R);

    float dot = 0.0f;
    for (int r = int(lane); r < R; r += 32) {
        const float prod = float(pred_row[r]) * float(h_row[r]);
        dot = metal::fma(prod, float(succ_row[r]), dot);
    }
    dot = simd_sum(dot);

    if (lane == 0u) {
        const float u = unary_b[pos * K + int(b)];
        float score;
        if (AFTER_CORRECTION) {
            score = dflash2_softcap(u + edge_w * dot, cap);
        } else {
            score = dflash2_softcap(u, cap) + edge_w * dot;
        }
        const size_t out_row = size_t(b_lane) * size_t(total_rows) + size_t(row);
        all_scores[out_row * size_t(K) + size_t(b)] = score;
    }

// END _SELECTOR_EDGE_SOURCE

// MARK: - _TREE_BUILDER_HEADER

#define DF2_M0 0xD2511F53u
#define DF2_M1 0xCD9E8D57u
#define DF2_W0 0x9E3779B9u
#define DF2_W1 0xBB67AE85u

inline uint4 df2_philox(uint4 c, uint2 k) {
    for (int r = 0; r < 10; ++r) {
        uint hi0 = metal::mulhi(DF2_M0, c.x);
        uint lo0 = DF2_M0 * c.x;
        uint hi1 = metal::mulhi(DF2_M1, c.z);
        uint lo1 = DF2_M1 * c.z;
        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k += uint2(DF2_W0, DF2_W1);
    }
    return c;
}

inline float df2_uniform01(uint2 key, uint c0, uint c1, uint c2, uint c3) {
    uint4 r = df2_philox(uint4(c0, c1, c2, c3), key);
    return metal::fma(float(r.x), 0x1p-32f, (float(r.y) + 0.5f) * 0x1p-64f);
}

inline float df2_log1p(float x) {
    float u = 1.0f + x;
    return (u == 1.0f) ? x : metal::log(u) * (x / (u - 1.0f));
}

inline float df2_exponential(uint hi, uint lo) {
    if (hi >= 0x80000000u) {
        float om = metal::fma(float(~hi), 0x1p-32f, (float(~lo) + 0.5f) * 0x1p-64f);
        return metal::max(-df2_log1p(-om), 1e-37f);
    }
    float w = metal::fma(float(hi), 0x1p-32f, (float(lo) + 0.5f) * 0x1p-64f);
    return metal::max(-metal::log(metal::max(w, 1e-37f)), 1e-37f);
}

inline float df2_log_exponential(uint2 key, uint vocab_idx, uint row_pos, uint purpose) {
    uint4 r = df2_philox(uint4(vocab_idx, row_pos, purpose, 0u), key);
    return metal::log(df2_exponential(r.x, r.y));
}

inline float df2_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + metal::exp(-x));
    }
    float z = metal::exp(x);
    return z / (1.0f + z);
}

template <typename InterceptPtr>
inline float df2_calib_predict(
    float q_prob,
    int depth,
    float slope,
    InterceptPtr intercepts,
    int max_d
) {
    float p = metal::clamp(q_prob, 1e-6f, 1.0f - 1e-6f);
    float lg = metal::log(p / (1.0f - p));
    int idx = metal::clamp(depth - 1, 0, max_d - 1);
    float z = slope * lg + intercepts[idx];
    return metal::clamp(df2_sigmoid(z), 0.005f, 0.995f);
}

inline float df2_calib_copy_predict(float copy_rate, int depth) {
    float decay = metal::pow(0.985f, float(metal::max(0, depth - 1)));
    return metal::clamp(copy_rate * decay, 0.05f, 0.99f);
}

// END _TREE_BUILDER_HEADER

// MARK: - _TREE_BUILDER_SOURCE

    // Grid: (1, B, 1), Threadgroup: (1, 1, 1).
    // One lane builds up to MAX_W <= 32 preorder nodes with:
    //   - Greedy best-first (sampled == 0) OR unbiased Gumbel-top-C without replacement (sampled != 0)
    //   - Exact TreeCalib logistic calibration
    //   - Optional proposal shaping (top_p, min_p, top_k) on q_base
    //   - Copy-chain splice with zero duplicate siblings
    //   - DFS preorder renumbering + ancestor bitmasks + 4-tap conv hist_idx + next_q + draws
    if (thread_position_in_threadgroup.x != 0u) return;
    const uint b_lane = threadgroup_position_in_grid.y;
    if (b_lane >= uint(B)) return;

    auto pi = params_i + size_t(b_lane) * 9u;
    auto pf = params_f + size_t(b_lane) * 6u;
    const int max_w = metal::clamp(pi[0], 1, MAX_W);
    const int max_children = metal::clamp(pi[1], 1, K);
    const int anchor_id = pi[2];
    const uint pos_base = uint(pi[3]);
    const int sampled = pi[4];
    const uint2 rng_key = uint2(uint(pi[5]), uint(pi[6]));
    const int copy_reserve = metal::clamp(pi[7], 0, max_w - 1);
    const int prop_top_k = pi[8];

    const float inv_temp = pf[0];
    const float tau = pf[1];
    const float calib_slope = pf[2];
    const float calib_copy_rate = pf[3];
    const float prop_top_p = pf[4];
    const float prop_min_p = pf[5];

    auto cands_b = cands + size_t(b_lane) * size_t(M * K);
    auto s0_b = scores0 + size_t(b_lane) * size_t(K);
    auto se_b = scores_edges + size_t(b_lane) * size_t(metal::max(1, M - 1) * K * K);
    auto copy_b = copy_ids + size_t(b_lane) * size_t(MAX_COPY);
    const int copy_len = metal::clamp(copy_lens[b_lane], 0, MAX_COPY);

    threadgroup int raw_tok[MAX_W];
    threadgroup int raw_par[MAX_W];
    threadgroup int raw_dep[MAX_W];
    threadgroup int raw_cand_idx[MAX_W];
    threadgroup int raw_is_copy[MAX_W];
    threadgroup float raw_q_cond[MAX_W];
    threadgroup float raw_cal_prob[MAX_W];
    threadgroup float raw_gumbel[MAX_W];
    threadgroup float raw_reach[MAX_W];
    threadgroup uint used_mask[MAX_W];
    threadgroup int child_cnt[MAX_W];
    threadgroup float rem_mass[MAX_W];
    threadgroup float q_table[MAX_W * K];
    threadgroup float g_table[MAX_W * K];

    // Helper lambda-equivalent inline init for node slot `u` via loop over one-shot setup.
    raw_tok[0] = anchor_id;
    raw_par[0] = -1;
    raw_dep[0] = 0;
    raw_cand_idx[0] = -1;
    raw_is_copy[0] = 0;
    raw_q_cond[0] = 1.0f;
    raw_cal_prob[0] = 1.0f;
    raw_gumbel[0] = 0.0f;
    raw_reach[0] = 1.0f;
    used_mask[0] = 0u;
    child_cnt[0] = 0;
    rem_mass[0] = 1.0f;

    // Initialize node 0's proposal q_base and Gumbel keys.
    {
        float mx_v = -INFINITY;
        for (int b = 0; b < K; ++b) {
            float scaled = (s0_b[b] * inv_temp) / tau;
            q_table[b] = scaled;
            mx_v = metal::max(mx_v, scaled);
        }
        float z = 0.0f;
        for (int b = 0; b < K; ++b) {
            float e = metal::exp(q_table[b] - mx_v);
            q_table[b] = e;
            z += e;
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int b = 0; b < K; ++b) q_table[b] *= inv_z;

        // Optional proposal shaping (top_k / top_p / min_p) on q_base (100% lossless!).
        if (sampled != 0 && ((prop_top_k > 0 && prop_top_k < K) || (prop_top_p > 0.0f && prop_top_p < 1.0f) || prop_min_p > 0.0f)) {
            int ord[K];
            for (int i = 0; i < K; ++i) ord[i] = i;
            for (int i = 1; i < K; ++i) {
                int key_i = ord[i];
                float key_v = q_table[key_i];
                int j = i - 1;
                while (j >= 0 && q_table[ord[j]] < key_v) {
                    ord[j + 1] = ord[j];
                    j -= 1;
                }
                ord[j + 1] = key_i;
            }
            const float p_max = q_table[ord[0]];
            float cum = 0.0f;
            float kept_z = 0.0f;
            for (int r = 0; r < K; ++r) {
                int idx = ord[r];
                float pv = q_table[idx];
                bool keep = true;
                if (prop_top_k > 0 && prop_top_k < K && r >= prop_top_k) keep = false;
                if (prop_top_p > 0.0f && prop_top_p < 1.0f && r > 0 && cum >= prop_top_p) keep = false;
                if (prop_min_p > 0.0f && r > 0 && pv < prop_min_p * p_max) keep = false;
                cum += pv;
                if (!keep) q_table[idx] = 0.0f;
                else kept_z += pv;
            }
            if (kept_z > 1e-12f) {
                float inv_kz = 1.0f / kept_z;
                for (int b = 0; b < K; ++b) q_table[b] *= inv_kz;
            }
        }
        for (int b = 0; b < K; ++b) {
            float qv = q_table[b];
            if (sampled != 0 && qv > 0.0f) {
                float g = df2_log_exponential(rng_key, uint(b), pos_base, 0x54524545u ^ (b_lane * 997u));
                g_table[b] = metal::log(qv) - g;
            } else {
                g_table[b] = -INFINITY;
            }
        }
    }

    const int draft_cap = (copy_len > 0 && sampled != 0) ? metal::max(1, max_w - copy_reserve) : max_w;
    int n = 1;

    while (n < draft_cap) {
        int best_parent = -1;
        float best_prio = -1.0f;
        for (int u = 0; u < n; ++u) {
            if (raw_dep[u] >= M) continue;
            if (child_cnt[u] >= max_children) continue;
            if (rem_mass[u] <= 1e-7f) continue;
            // Deterministic expected marginal priority (never peeks at unrealized Gumbel draws!).
            float max_q = 0.0f;
            for (int b = 0; b < K; ++b) {
                if ((used_mask[u] & (1u << uint(b))) == 0u) {
                    max_q = metal::max(max_q, q_table[u * K + b]);
                }
            }
            if (max_q <= 0.0f) continue;
            float p_est = df2_calib_predict(max_q, raw_dep[u] + 1, calib_slope, calib_intercepts, MAX_D);
            float prio = raw_reach[u] * p_est;
            if (prio > best_prio) {
                best_prio = prio;
                best_parent = u;
            }
        }
        if (best_parent < 0 || best_prio <= 0.0f) break;

        int chosen = -1;
        float chosen_key = -INFINITY;
        const int next_dep = raw_dep[best_parent] + 1;
        for (int b = 0; b < K; ++b) {
            if ((used_mask[best_parent] & (1u << uint(b))) != 0u) continue;
            const float qv = q_table[best_parent * K + b];
            if (qv <= 0.0f) continue;
            // Avoid duplicate sibling tokens when vocab < K.
            const int cand_tok = cands_b[(next_dep - 1) * K + b];
            bool dup = false;
            for (int c = 1; c < n; ++c) {
                if (raw_par[c] == best_parent && raw_tok[c] == cand_tok) { dup = true; break; }
            }
            if (dup) continue;
            const float score_b = (sampled != 0) ? g_table[best_parent * K + b] : qv;
            if (chosen < 0 || score_b > chosen_key) {
                chosen_key = score_b;
                chosen = b;
            }
        }
        if (chosen < 0) {
            rem_mass[best_parent] = 0.0f;
            continue;
        }

        const float base_q = q_table[best_parent * K + chosen];
        const float chosen_cond_q = (rem_mass[best_parent] > 1e-12f) ? (base_q / rem_mass[best_parent]) : 0.0f;
        used_mask[best_parent] |= (1u << uint(chosen));
        child_cnt[best_parent] += 1;
        rem_mass[best_parent] = metal::max(0.0f, rem_mass[best_parent] - base_q);

        const float p_cal = df2_calib_predict(base_q, next_dep, calib_slope, calib_intercepts, MAX_D);
        raw_tok[n] = cands_b[(next_dep - 1) * K + chosen];
        raw_par[n] = best_parent;
        raw_dep[n] = next_dep;
        raw_cand_idx[n] = chosen;
        raw_is_copy[n] = 0;
        raw_q_cond[n] = chosen_cond_q;
        raw_cal_prob[n] = p_cal;
        raw_gumbel[n] = (sampled != 0) ? chosen_key : 0.0f;
        raw_reach[n] = raw_reach[best_parent] * p_cal;
        used_mask[n] = 0u;
        child_cnt[n] = 0;
        rem_mass[n] = (next_dep < M) ? 1.0f : 0.0f;

        if (next_dep < M) {
            float mx_v = -INFINITY;
            const int edge_base = (next_dep - 1) * K * K + chosen * K;
            for (int b = 0; b < K; ++b) {
                float scaled = (se_b[edge_base + b] * inv_temp) / tau;
                q_table[n * K + b] = scaled;
                mx_v = metal::max(mx_v, scaled);
            }
            float z = 0.0f;
            for (int b = 0; b < K; ++b) {
                float e = metal::exp(q_table[n * K + b] - mx_v);
                q_table[n * K + b] = e;
                z += e;
            }
            const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
            for (int b = 0; b < K; ++b) q_table[n * K + b] *= inv_z;

            if (sampled != 0 && ((prop_top_k > 0 && prop_top_k < K) || (prop_top_p > 0.0f && prop_top_p < 1.0f) || prop_min_p > 0.0f)) {
                int ord[K];
                for (int i = 0; i < K; ++i) ord[i] = i;
                for (int i = 1; i < K; ++i) {
                    int key_i = ord[i];
                    float key_v = q_table[n * K + key_i];
                    int j = i - 1;
                    while (j >= 0 && q_table[n * K + ord[j]] < key_v) {
                        ord[j + 1] = ord[j];
                        j -= 1;
                    }
                    ord[j + 1] = key_i;
                }
                const float p_max = q_table[n * K + ord[0]];
                float cum = 0.0f;
                float kept_z = 0.0f;
                for (int r = 0; r < K; ++r) {
                    int idx = ord[r];
                    float pv = q_table[n * K + idx];
                    bool keep = true;
                    if (prop_top_k > 0 && prop_top_k < K && r >= prop_top_k) keep = false;
                    if (prop_top_p > 0.0f && prop_top_p < 1.0f && r > 0 && cum >= prop_top_p) keep = false;
                    if (prop_min_p > 0.0f && r > 0 && pv < prop_min_p * p_max) keep = false;
                    cum += pv;
                    if (!keep) q_table[n * K + idx] = 0.0f;
                    else kept_z += pv;
                }
                if (kept_z > 1e-12f) {
                    float inv_kz = 1.0f / kept_z;
                    for (int b = 0; b < K; ++b) q_table[n * K + b] *= inv_kz;
                }
            }
            for (int b = 0; b < K; ++b) {
                float qv = q_table[n * K + b];
                if (sampled != 0 && qv > 0.0f) {
                    float g = df2_log_exponential(
                        rng_key, uint(b), pos_base + uint(next_dep),
                        0x54524545u ^ (uint(n) * 131u) ^ (b_lane * 997u)
                    );
                    g_table[n * K + b] = metal::log(qv) - g;
                } else {
                    g_table[n * K + b] = -INFINITY;
                }
            }
        } else {
            for (int b = 0; b < K; ++b) {
                q_table[n * K + b] = 0.0f;
                g_table[n * K + b] = -INFINITY;
            }
        }
        n += 1;
    }

    // Copy-chain splice (never introduces duplicate sibling tokens).
    int has_copy = 0;
    if (copy_len > 0) {
        int cur = 0;
        for (int si = 0; si < copy_len; ++si) {
            const int ctok = copy_b[si];
            if (ctok < 0) break;
            int existing = -1;
            for (int c = 1; c < n; ++c) {
                if (raw_par[c] == cur && raw_tok[c] == ctok) {
                    existing = c;
                    break;
                }
            }
            if (existing >= 0) {
                float boost = df2_calib_copy_predict(calib_copy_rate, raw_dep[existing]);
                raw_cal_prob[existing] = metal::max(raw_cal_prob[existing], boost);
                cur = existing;
                continue;
            }
            if (n >= max_w) break;
            const int d = raw_dep[cur] + 1;
            raw_tok[n] = ctok;
            raw_par[n] = cur;
            raw_dep[n] = d;
            raw_cand_idx[n] = -1;
            raw_is_copy[n] = 1;
            raw_q_cond[n] = 1.0f;
            raw_cal_prob[n] = df2_calib_copy_predict(calib_copy_rate, d);
            raw_gumbel[n] = 0.0f;
            raw_reach[n] = raw_reach[cur] * raw_cal_prob[n];
            used_mask[n] = 0u;
            child_cnt[n] = 0;
            rem_mass[n] = 0.0f;
            for (int b = 0; b < K; ++b) q_table[n * K + b] = 0.0f;
            has_copy = 1;
            cur = n;
            n += 1;
        }
    }

    // DFS preorder renumbering preserving sibling creation order.
    int order[MAX_W];
    int new_idx[MAX_W];
    int stack[MAX_W];
    int sp = 0;
    stack[sp++] = 0;
    int out_n = 0;
    while (sp > 0) {
        const int u = stack[--sp];
        order[out_n] = u;
        new_idx[u] = out_n;
        out_n += 1;
        for (int c = n - 1; c >= 1; --c) {
            if (raw_par[c] == u) stack[sp++] = c;
        }
    }

    const size_t base_w = size_t(b_lane) * size_t(MAX_W);
    uint masks[MAX_W];
    int final_par[MAX_W];
    for (int i = 0; i < MAX_W; ++i) {
        if (i < out_n) {
            const int old = order[i];
            const int par = (raw_par[old] < 0) ? -1 : new_idx[raw_par[old]];
            final_par[i] = par;
            out_tokens[base_w + i] = raw_tok[old];
            out_parents[base_w + i] = par;
            out_depths[base_w + i] = raw_dep[old];
            masks[i] = (1u << uint(i)) | ((par >= 0) ? masks[par] : 0u);
            out_masks[base_w + i] = masks[i];

            const size_t q_dst = (base_w + size_t(i)) * size_t(K);
            for (int b = 0; b < K; ++b) {
                out_next_q[q_dst + b] = q_table[old * K + b];
            }
            const size_t d_dst = (base_w + size_t(i)) * 4u;
            out_draws[d_dst + 0u] = raw_q_cond[old];
            out_draws[d_dst + 1u] = raw_cal_prob[old];
            out_draws[d_dst + 2u] = float(raw_is_copy[old]);
            out_draws[d_dst + 3u] = raw_gumbel[old];
        } else {
            final_par[i] = -1;
            out_tokens[base_w + i] = 0;
            out_parents[base_w + i] = -1;
            out_depths[base_w + i] = 0;
            out_masks[base_w + i] = 0u;
            const size_t q_dst = (base_w + size_t(i)) * size_t(K);
            for (int b = 0; b < K; ++b) out_next_q[q_dst + b] = 0.0f;
            const size_t d_dst = (base_w + size_t(i)) * 4u;
            out_draws[d_dst + 0u] = 0.0f;
            out_draws[d_dst + 1u] = 0.0f;
            out_draws[d_dst + 2u] = 0.0f;
            out_draws[d_dst + 3u] = 0.0f;
        }
    }

    // Build 4-tap conv history lag indices [B, MAX_W, 4] (tail=[0,1,2], tree rows=[3..3+W-1]).
    for (int i = 0; i < MAX_W; ++i) {
        const size_t h_dst = (base_w + size_t(i)) * 4u;
        if (i < out_n) {
            int cur = i;
            int past = 0;
            for (int lag = 0; lag < 4; ++lag) {
                if (cur >= 0) {
                    out_hist_idx[h_dst + lag] = 3 + cur;
                    cur = final_par[cur];
                } else {
                    past += 1;
                    out_hist_idx[h_dst + lag] = metal::max(0, 3 - past);
                }
            }
        } else {
            out_hist_idx[h_dst + 0u] = 3;
            out_hist_idx[h_dst + 1u] = 2;
            out_hist_idx[h_dst + 2u] = 1;
            out_hist_idx[h_dst + 3u] = 0;
        }
    }
    out_meta[b_lane * 2u + 0u] = out_n;
    out_meta[b_lane * 2u + 1u] = has_copy;

// END _TREE_BUILDER_SOURCE

// MARK: - _GPU_VERIFY_HEADER

inline float2 df2_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    return float2(s, (a - (s - bb)) + (b - bb));
}

inline float2 df2_ff_add(float2 a, float2 b) {
    float2 s = df2_two_sum(a.x, b.x);
    float lo = (a.y + b.y) + s.y;
    return df2_two_sum(s.x, lo);
}

inline uint df2_float_to_ord(float x) {
    uint b = as_type<uint>(x);
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline float df2_ord_to_float(uint o) {
    return as_type<float>((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}

inline bool df2_in_nucleus(
    float lv,
    int v,
    float max_l,
    float cutoff_val,
    int cutoff_tie_id,
    float inv_temp,
    float min_p
) {
    if (!(lv > cutoff_val || (lv == cutoff_val && v <= cutoff_tie_id))) return false;
    if (min_p <= 0.0f) return true;
    if (min_p >= 1.0f) return lv >= max_l;
    return metal::exp((lv - max_l) * inv_temp) >= min_p;
}

inline float2 df2_lse_merge(float2 a, float2 b) {
    if (a.x == -INFINITY) return b;
    if (b.x == -INFINITY) return a;
    float m = metal::max(a.x, b.x);
    return float2(m, a.y * metal::exp(a.x - m) + b.y * metal::exp(b.x - m));
}

// END _GPU_VERIFY_HEADER

// MARK: - _TARGET_FILTER_STATS_SOURCE

    // Kernel A: One threadgroup (256 threads) per tree row u in 0..W-1.
    // Computes exact (max_l, cutoff_val, Z_nuc, status) and (cutoff_tie_id, argmax_id)
    // directly on GPU with ZERO [W, V] FP32 allocation and ZERO host sort.
    // Status codes: 0 = ok, 1 = non-finite logits, 2 = FP32 boundary ambiguity (host FP64 fallback).
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    constexpr int BINS = 256;
    constexpr int CAND_CAP = 512;

    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int W = params_i[0];
    if (row >= uint(W)) return;
    const int top_k_raw = params_i[1];
    const int greedy = params_i[2];
    const int top_k = (top_k_raw > 0 && top_k_raw < V) ? top_k_raw : 0;

    const float inv_temp = params_f[0];
    const float top_p = params_f[1];
    const float min_p = params_f[2];
    const bool use_k = (top_k > 0);
    const bool use_p = (top_p > 0.0f && top_p < 1.0f);
    const bool need_kp = (use_k || use_p);

    const device T* src = target_logits + size_t(row) * size_t(V);

    // ---- Pass 1: max_l, min_l, argmax_id, finiteness ----
    float t_max = -INFINITY;
    float t_min = INFINITY;
    int t_argmax = 0;
    int t_nonfin = 0;
    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        if (!metal::isfinite(lv)) {
            t_nonfin = 1;
        } else {
            if (lv > t_max || (lv == t_max && v < t_argmax)) {
                t_max = lv;
                t_argmax = v;
            }
            if (lv < t_min) t_min = lv;
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        const float omx = simd_shuffle_down(t_max, d);
        const int oam = simd_shuffle_down(t_argmax, d);
        const float omn = simd_shuffle_down(t_min, d);
        const int onf = simd_shuffle_down(t_nonfin, d);
        if (lane + d < 32u) {
            if (omx > t_max || (omx == t_max && oam < t_argmax)) {
                t_max = omx;
                t_argmax = oam;
            }
            t_min = metal::min(t_min, omn);
            t_nonfin |= onf;
        }
    }
    threadgroup float sg_max[NSG];
    threadgroup float sg_min[NSG];
    threadgroup int sg_am[NSG];
    threadgroup int sg_nf[NSG];
    if (lane == 0u) {
        sg_max[sg] = t_max;
        sg_min[sg] = t_min;
        sg_am[sg] = t_argmax;
        sg_nf[sg] = t_nonfin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float tg_f[8];
    threadgroup int tg_i[8];
    threadgroup uint tg_u[4];
    // tg_f slots: [0]=row_max, [1]=row_min, [2]=z_full, [3]=z_minp, [4]=b_lo, [5]=b_hi, [6]=cutoff_val
    // tg_i slots: [0]=argmax, [1]=nonfin, [2]=ambig, [3]=bin_cnt, [4]=cutoff_tie_id, [5]=kp_ambig, [6]=need, [7]=id_lo
    // tg_u slots: [0]=lo_u, [1]=hi_u, [2]=id_hi
    if (tid == 0u) {
        float mx = sg_max[0];
        float mn = sg_min[0];
        int am = sg_am[0];
        int nf = sg_nf[0];
        for (int g = 1; g < NSG; ++g) {
            if (sg_max[g] > mx || (sg_max[g] == mx && sg_am[g] < am)) {
                mx = sg_max[g];
                am = sg_am[g];
            }
            mn = metal::min(mn, sg_min[g]);
            nf |= sg_nf[g];
        }
        tg_f[0] = mx;
        tg_f[1] = mn;
        tg_i[0] = am;
        tg_i[1] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_i[1] != 0 || !metal::isfinite(tg_f[0])) {
        if (tid == 0u) {
            filter_stats[row * 4u + 0u] = 0.0f;
            filter_stats[row * 4u + 1u] = -INFINITY;
            filter_stats[row * 4u + 2u] = 0.0f;
            filter_stats[row * 4u + 3u] = 1.0f;
            filter_meta[row * 2u + 0u] = -1;
            filter_meta[row * 2u + 1u] = 0;
        }
        return;
    }

    if (greedy != 0) {
        if (tid == 0u) {
            filter_stats[row * 4u + 0u] = tg_f[0];
            filter_stats[row * 4u + 1u] = tg_f[0];
            filter_stats[row * 4u + 2u] = 1.0f;
            filter_stats[row * 4u + 3u] = 0.0f;
            filter_meta[row * 2u + 0u] = tg_i[0];
            filter_meta[row * 2u + 1u] = tg_i[0];
        }
        return;
    }

    const float row_max = tg_f[0];
    const float row_min = tg_f[1];

    // ---- Pass 2: exact compensated Z_full + optional 256-bin histogram OR direct min_p Z_nuc ----
    threadgroup atomic_uint h_cnt[BINS];
    threadgroup atomic_uint h_mhi[BINS];
    threadgroup atomic_uint h_mlo[BINS];
    if (need_kp) {
        atomic_store_explicit(&h_cnt[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&h_mhi[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&h_mlo[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float2 z_full_t = float2(0.0f, 0.0f);
    float2 z_minp_t = float2(0.0f, 0.0f);
    int ambig_t = 0;

    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        const float d = (row_max - lv) * inv_temp;
        const float e = metal::exp(-d);
        z_full_t = df2_ff_add(z_full_t, float2(e, 0.0f));
        if (need_kp) {
            const uint b = (d < 32.0f) ? metal::min(uint(BINS - 1), uint(d * 8.0f)) : uint(BINS - 1);
            atomic_fetch_add_explicit(&h_cnt[b], 1u, memory_order_relaxed);
            if (use_p) {
                const ulong fp = (d < 32.0f) ? ulong(e * 0x1p24f) : 0ul;
                const uint hi = uint(fp >> 12);
                const uint lo = uint(fp & 0xFFFu);
                if (hi != 0u) atomic_fetch_add_explicit(&h_mhi[b], hi, memory_order_relaxed);
                if (lo != 0u) atomic_fetch_add_explicit(&h_mlo[b], lo, memory_order_relaxed);
            }
        } else if (min_p > 0.0f) {
            if (min_p >= 1.0f) {
                if (lv >= row_max) {
                    z_minp_t = df2_ff_add(z_minp_t, float2(1.0f, 0.0f));
                } else if (e >= 1.0f - 1e-5f) {
                    ambig_t = 1;
                }
            } else {
                if (lv < row_max && metal::abs(e - min_p) <= 1e-5f) ambig_t = 1;
                if (e >= min_p) z_minp_t = df2_ff_add(z_minp_t, float2(e, 0.0f));
            }
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float2 ozf = float2(simd_shuffle_down(z_full_t.x, d), simd_shuffle_down(z_full_t.y, d));
        float2 ozm = float2(simd_shuffle_down(z_minp_t.x, d), simd_shuffle_down(z_minp_t.y, d));
        int oam = simd_shuffle_down(ambig_t, d);
        if (lane + d < 32u) {
            z_full_t = df2_ff_add(z_full_t, ozf);
            z_minp_t = df2_ff_add(z_minp_t, ozm);
            ambig_t |= oam;
        }
    }
    threadgroup float2 sg_zf[NSG];
    threadgroup float2 sg_zm[NSG];
    threadgroup int sg_amb[NSG];
    if (lane == 0u) {
        sg_zf[sg] = z_full_t;
        sg_zm[sg] = z_minp_t;
        sg_amb[sg] = ambig_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float2 zf = sg_zf[0];
        float2 zm = sg_zm[0];
        int am = sg_amb[0];
        for (int g = 1; g < NSG; ++g) {
            zf = df2_ff_add(zf, sg_zf[g]);
            zm = df2_ff_add(zm, sg_zm[g]);
            am |= sg_amb[g];
        }
        tg_f[2] = zf.x + zf.y;
        tg_f[3] = zm.x + zm.y;
        tg_i[2] = am;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!need_kp) {
        if (tid == 0u) {
            const float z_out = (min_p > 0.0f) ? tg_f[3] : tg_f[2];
            filter_stats[row * 4u + 0u] = row_max;
            filter_stats[row * 4u + 1u] = -INFINITY;
            filter_stats[row * 4u + 2u] = z_out;
            filter_stats[row * 4u + 3u] = (tg_i[2] != 0) ? 2.0f : 0.0f;
            filter_meta[row * 2u + 0u] = V - 1;
            filter_meta[row * 2u + 1u] = tg_i[0];
        }
        return;
    }

    // ---- Pass 3: Find exact (cutoff_val, cutoff_tie_id) from 256-bin bracket ----
    if (tid == 0u) {
        const float z_full = tg_f[2];
        const float p_target = top_p * z_full;
        const float p_slack = 2e-4f * z_full;

        int k_bin = BINS - 1;
        int p_bin_lo = BINS - 1;
        int p_bin_hi = BINS - 1;
        bool found_k = !use_k;
        bool found_plo = !use_p;
        bool found_phi = !use_p;

        int cum_c = 0;
        float cum_m = 0.0f;
        for (int b = 0; b < BINS; ++b) {
            const int bc = int(atomic_load_explicit(&h_cnt[b], memory_order_relaxed));
            cum_c += bc;
            if (!found_k && cum_c >= top_k) {
                k_bin = b;
                found_k = true;
            }
            if (use_p) {
                const ulong mh = ulong(atomic_load_explicit(&h_mhi[b], memory_order_relaxed));
                const ulong ml = ulong(atomic_load_explicit(&h_mlo[b], memory_order_relaxed));
                const float bm = float((mh << 12) + ml) * 0x1p-24f;
                cum_m += bm;
                if (!found_plo && cum_m >= p_target - p_slack) {
                    p_bin_lo = b;
                    found_plo = true;
                }
                if (!found_phi && cum_m >= p_target + p_slack) {
                    p_bin_hi = b;
                    found_phi = true;
                }
            }
        }

        int lo_b = 0;
        int hi_b = BINS - 1;
        if (use_k && !use_p) {
            lo_b = k_bin;
            hi_b = k_bin;
        } else if (!use_k && use_p) {
            lo_b = p_bin_lo;
            hi_b = p_bin_hi;
        } else {
            lo_b = metal::min(k_bin, p_bin_lo);
            hi_b = metal::min(k_bin, p_bin_hi);
        }

        const float step_l = 1.0f / (8.0f * inv_temp);
        float b_hi = (lo_b == 0) ? row_max : (row_max - float(lo_b) * step_l + 1e-4f * step_l);
        float b_lo = (hi_b >= BINS - 1) ? row_min : (row_max - float(hi_b + 1) * step_l - 1e-4f * step_l);
        b_hi = metal::clamp(b_hi, row_min, row_max);
        b_lo = metal::clamp(b_lo, row_min, b_hi);

        int est_cnt = 0;
        const int b0 = metal::max(0, lo_b - 1);
        const int b1 = metal::min(BINS - 1, hi_b + 1);
        for (int b = b0; b <= b1; ++b) {
            est_cnt += int(atomic_load_explicit(&h_cnt[b], memory_order_relaxed));
        }
        tg_f[4] = b_lo;
        tg_f[5] = b_hi;
        tg_i[3] = est_cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup atomic_uint cand_n;
    threadgroup float cand_val[CAND_CAP];
    threadgroup int cand_id[CAND_CAP];

    // Fast path: gather bracket candidates into TG memory and bitonic-sort <= 512 entries.
    if (tid == 0u) {
        atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
        tg_i[5] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float b_lo = tg_f[4];
    const float b_hi = tg_f[5];
    int above_c_t = 0;
    float2 above_m_t = float2(0.0f, 0.0f);
    const bool try_gather = (tg_i[3] <= CAND_CAP);
    if (try_gather) {
        for (int v = int(tid); v < V; v += NT) {
            const float lv = float(src[v]);
            if (lv > b_hi) {
                above_c_t += 1;
                above_m_t = df2_ff_add(above_m_t, float2(metal::exp((lv - row_max) * inv_temp), 0.0f));
            } else if (lv >= b_lo) {
                const uint slot = atomic_fetch_add_explicit(&cand_n, 1u, memory_order_relaxed);
                if (slot < uint(CAND_CAP)) {
                    cand_val[slot] = lv;
                    cand_id[slot] = v;
                }
            }
        }
        for (uint d = 16u; d > 0u; d >>= 1u) {
            int oac = simd_shuffle_down(above_c_t, d);
            float2 oam = float2(simd_shuffle_down(above_m_t.x, d), simd_shuffle_down(above_m_t.y, d));
            if (lane + d < 32u) {
                above_c_t += oac;
                above_m_t = df2_ff_add(above_m_t, oam);
            }
        }
        if (lane == 0u) {
            sg_am[sg] = above_c_t;
            sg_zf[sg] = above_m_t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint gathered = atomic_load_explicit(&cand_n, memory_order_relaxed);
    if (try_gather && gathered > 0u && gathered <= uint(CAND_CAP)) {
        for (int i = int(tid); i < CAND_CAP; i += NT) {
            if (uint(i) >= gathered) {
                cand_val[i] = -INFINITY;
                cand_id[i] = 0x7fffffff;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k_sz = 2; k_sz <= CAND_CAP; k_sz <<= 1) {
            for (int j_step = k_sz >> 1; j_step > 0; j_step >>= 1) {
                const int low_mask = j_step - 1;
                const int ix = ((int(tid) & ~low_mask) << 1) | (int(tid) & low_mask);
                const int iy = ix | j_step;
                const bool desc = ((ix & k_sz) == 0);
                const float vx = cand_val[ix];
                const int idx_x = cand_id[ix];
                const float vy = cand_val[iy];
                const int idx_y = cand_id[iy];
                const bool x_better = (vx > vy) || (vx == vy && idx_x < idx_y);
                const bool do_swap = desc ? (!x_better) : x_better;
                if (do_swap) {
                    cand_val[ix] = vy; cand_id[ix] = idx_y;
                    cand_val[iy] = vx; cand_id[iy] = idx_x;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tid == 0u) {
            int above_c = 0;
            float2 above_m = float2(0.0f, 0.0f);
            for (int g = 0; g < NSG; ++g) {
                above_c += sg_am[g];
                above_m = df2_ff_add(above_m, sg_zf[g]);
            }
            const float z_full = tg_f[2];
            const float p_target = top_p * z_full;
            const float p_eps = 5e-5f * z_full;

            float2 cum_m = above_m;
            int cut_idx = int(gathered) - 1;
            int amb = 0;
            for (int i = 0; i < int(gathered); ++i) {
                const int rank = above_c + i;
                const float m_before = cum_m.x + cum_m.y;
                if (use_p && rank > 0 && metal::abs(m_before - p_target) <= p_eps) {
                    amb = 1;
                }
                const bool keep_k = (!use_k) || (rank < top_k);
                const bool keep_p = (!use_p) || (rank == 0) || (m_before < p_target);
                if (keep_k && keep_p) {
                    cut_idx = i;
                } else {
                    if (i == 0) cut_idx = -1;
                    break;
                }
                const float e = metal::exp((cand_val[i] - row_max) * inv_temp);
                cum_m = df2_ff_add(cum_m, float2(e, 0.0f));
            }
            if (cut_idx >= 0) {
                tg_f[6] = cand_val[cut_idx];
                tg_i[4] = cand_id[cut_idx];
            } else {
                tg_f[6] = b_hi;
                tg_i[4] = V - 1;
                amb = 1;
            }
            tg_i[5] = amb;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // Exact parallel binary search in ordered uint32 space (handles arbitrary ties & uniform logits).
        if (tid == 0u) {
            tg_u[0] = df2_float_to_ord(row_min);
            tg_u[1] = df2_float_to_ord(row_max);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float p_target = top_p * tg_f[2];
        for (int iter = 0; iter < 32; ++iter) {
            const uint lo_u = tg_u[0];
            const uint hi_u = tg_u[1];
            if (lo_u >= hi_u) break;
            const uint mid_u = lo_u + ((hi_u - lo_u + 1u) >> 1);
            const float mid_x = df2_ord_to_float(mid_u);

            int c_ge = 0;
            float2 m_ge = float2(0.0f, 0.0f);
            for (int v = int(tid); v < V; v += NT) {
                const float lv = float(src[v]);
                if (lv >= mid_x) {
                    c_ge += 1;
                    if (use_p) m_ge = df2_ff_add(m_ge, float2(metal::exp((lv - row_max) * inv_temp), 0.0f));
                }
            }
            for (uint d = 16u; d > 0u; d >>= 1u) {
                int oc = simd_shuffle_down(c_ge, d);
                float2 om = float2(simd_shuffle_down(m_ge.x, d), simd_shuffle_down(m_ge.y, d));
                if (lane + d < 32u) {
                    c_ge += oc;
                    m_ge = df2_ff_add(m_ge, om);
                }
            }
            if (lane == 0u) {
                sg_am[sg] = c_ge;
                sg_zf[sg] = m_ge;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int tc = 0;
                float2 tm = float2(0.0f, 0.0f);
                for (int g = 0; g < NSG; ++g) {
                    tc += sg_am[g];
                    tm = df2_ff_add(tm, sg_zf[g]);
                }
                const float mass_ge = tm.x + tm.y;
                const bool ok = (use_k && tc >= top_k) || (use_p && mass_ge >= p_target);
                if (ok) tg_u[0] = mid_u;
                else tg_u[1] = mid_u - 1u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float cut_x = df2_ord_to_float(tg_u[0]);
        int c_gt = 0;
        int c_eq = 0;
        float2 m_gt = float2(0.0f, 0.0f);
        for (int v = int(tid); v < V; v += NT) {
            const float lv = float(src[v]);
            if (lv > cut_x) {
                c_gt += 1;
                if (use_p) m_gt = df2_ff_add(m_gt, float2(metal::exp((lv - row_max) * inv_temp), 0.0f));
            } else if (lv == cut_x) {
                c_eq += 1;
            }
        }
        for (uint d = 16u; d > 0u; d >>= 1u) {
            int ogt = simd_shuffle_down(c_gt, d);
            int oeq = simd_shuffle_down(c_eq, d);
            float2 om = float2(simd_shuffle_down(m_gt.x, d), simd_shuffle_down(m_gt.y, d));
            if (lane + d < 32u) {
                c_gt += ogt;
                c_eq += oeq;
                m_gt = df2_ff_add(m_gt, om);
            }
        }
        if (lane == 0u) {
            sg_am[sg] = c_gt;
            sg_nf[sg] = c_eq;
            sg_zf[sg] = m_gt;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            int gt = 0;
            int eq = 0;
            float2 mg = float2(0.0f, 0.0f);
            for (int g = 0; g < NSG; ++g) {
                gt += sg_am[g];
                eq += sg_nf[g];
                mg = df2_ff_add(mg, sg_zf[g]);
            }
            const float mass_gt = mg.x + mg.y;
            const int need_k = use_k ? metal::max(1, top_k - gt) : eq;
            int need_p = eq;
            int amb = 0;
            if (use_p) {
                const float m_tie = metal::exp((cut_x - row_max) * inv_temp);
                const float rem_p = p_target - mass_gt;
                if (rem_p <= 0.0f) {
                    need_p = (gt == 0) ? 1 : 0;
                } else if (m_tie > 0.0f) {
                    need_p = metal::max(1, int(metal::ceil(rem_p / m_tie)));
                }
                const float p_eps = 5e-5f * tg_f[2];
                if (need_p > 0) {
                    float mb_last = mass_gt + float(need_p - 1) * m_tie;
                    float mb_next = mass_gt + float(need_p) * m_tie;
                    if ((gt + need_p - 1 > 0 && metal::abs(mb_last - p_target) <= p_eps)
                        || metal::abs(mb_next - p_target) <= p_eps) {
                        amb = 1;
                    }
                }
            }
            tg_f[6] = cut_x;
            tg_i[6] = metal::clamp(metal::min(need_k, need_p), 1, metal::max(1, eq));
            tg_i[5] = amb;
            tg_i[7] = 0;
            tg_u[2] = uint(V - 1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int need_cnt = tg_i[6];
        for (int iter = 0; iter < 22; ++iter) {
            const int ilo = tg_i[7];
            const int ihi = int(tg_u[2]);
            if (ilo >= ihi) break;
            const int imid = ilo + ((ihi - ilo) >> 1);
            int c_le = 0;
            for (int v = int(tid); v <= imid; v += NT) {
                if (float(src[v]) == cut_x) c_le += 1;
            }
            c_le = simd_sum(c_le);
            if (lane == 0u) sg_am[sg] = c_le;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int tot = 0;
                for (int g = 0; g < NSG; ++g) tot += sg_am[g];
                if (tot >= need_cnt) tg_u[2] = uint(imid);
                else tg_i[7] = imid + 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) tg_i[4] = tg_i[7];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // ---- Pass 4: Exact final Z_nuc + min_p boundary ambiguity check using df2_in_nucleus ----
    const float cut_val = tg_f[6];
    const int cut_tid = tg_i[4];
    float2 z_nuc_t = float2(0.0f, 0.0f);
    int mp_amb_t = 0;
    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        const bool in_kp = (lv > cut_val) || (lv == cut_val && v <= cut_tid);
        if (!in_kp) continue;
        const float e = metal::exp((lv - row_max) * inv_temp);
        if (min_p > 0.0f) {
            if (min_p >= 1.0f) {
                if (lv >= row_max) z_nuc_t = df2_ff_add(z_nuc_t, float2(1.0f, 0.0f));
                else if (e >= 1.0f - 1e-5f) mp_amb_t = 1;
            } else {
                if (lv < row_max && metal::abs(e - min_p) <= 1e-5f) mp_amb_t = 1;
                if (e >= min_p) z_nuc_t = df2_ff_add(z_nuc_t, float2(e, 0.0f));
            }
        } else {
            z_nuc_t = df2_ff_add(z_nuc_t, float2(e, 0.0f));
        }
    }
    for (uint d = 16u; d > 0u; d >>= 1u) {
        float2 oz = float2(simd_shuffle_down(z_nuc_t.x, d), simd_shuffle_down(z_nuc_t.y, d));
        int oa = simd_shuffle_down(mp_amb_t, d);
        if (lane + d < 32u) {
            z_nuc_t = df2_ff_add(z_nuc_t, oz);
            mp_amb_t |= oa;
        }
    }
    if (lane == 0u) {
        sg_zf[sg] = z_nuc_t;
        sg_amb[sg] = mp_amb_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float2 zn = sg_zf[0];
        int ma = sg_amb[0];
        for (int g = 1; g < NSG; ++g) {
            zn = df2_ff_add(zn, sg_zf[g]);
            ma |= sg_amb[g];
        }
        const float z_final = zn.x + zn.y;
        const int st = (tg_i[5] != 0 || ma != 0 || z_final <= 0.0f) ? 2 : 0;
        filter_stats[row * 4u + 0u] = row_max;
        filter_stats[row * 4u + 1u] = cut_val;
        filter_stats[row * 4u + 2u] = z_final;
        filter_stats[row * 4u + 3u] = float(st);
        filter_meta[row * 2u + 0u] = cut_tid;
        filter_meta[row * 2u + 1u] = tg_i[0];
    }

// END _TARGET_FILTER_STATS_SOURCE

// MARK: - _TREE_VERIFY_DRAW_SOURCE

    // Kernel B: One threadgroup (256 threads) per tree row u in 0..W-1.
    // Runs exact lossless multi-child without-replacement rejection sampling on GPU
    // using the 4-scalar filtered nucleus (max_l, cutoff_val, cutoff_tie_id, Z_nuc)
    // and parallel Gumbel-max residual draw ONLY when a node rejects into V \ S_u.
    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    constexpr int MAX_SUP = MAX_K + MAX_C;

    const uint u = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const int W = params_i[0];
    if (u >= uint(W)) return;
    const uint pos_base = uint(params_i[1]);
    const uint2 rng_key = uint2(uint(params_i[2]), uint(params_i[3]));
    const int greedy = params_i[4];
    const int is_stochastic = params_i[5];

    const float inv_temp = params_f[0];
    const float min_p = params_f[1];

    const float max_l = filter_stats[u * 4u + 0u];
    const float cut_val = filter_stats[u * 4u + 1u];
    const float z_nuc = filter_stats[u * 4u + 2u];
    const int status = int(filter_stats[u * 4u + 3u]);
    const int cut_tid = filter_meta[u * 2u + 0u];
    const int argmax_id = filter_meta[u * 2u + 1u];

    const int n_ch = metal::clamp(child_counts[u], 0, MAX_C);
    const int n_k = metal::clamp(cand_counts[u], 0, MAX_K);
    const uint row_pos = pos_base + uint(tree_depths[u]);
    const device T* src = target_logits + size_t(u) * size_t(V);

    if (status != 0) {
        if (tid == 0u) {
            selected_next[u] = -1;
            selected_child_row[u] = -1;
            for (int i = 0; i < MAX_C; ++i) {
                child_outcomes[u * uint(MAX_C) + uint(i)] = 0;
                child_q_out[u * uint(MAX_C) + uint(i)] = 0.0f;
            }
        }
        return;
    }

    if (greedy != 0) {
        if (tid == 0u) {
            int matched_row = -1;
            for (int i = 0; i < MAX_C; ++i) {
                child_outcomes[u * uint(MAX_C) + uint(i)] = 0;
                child_q_out[u * uint(MAX_C) + uint(i)] = 1.0f;
            }
            for (int i = 0; i < n_ch; ++i) {
                const int ctok = child_toks[u * uint(MAX_C) + uint(i)];
                if (ctok == argmax_id) {
                    matched_row = child_rows[u * uint(MAX_C) + uint(i)];
                    child_outcomes[u * uint(MAX_C) + uint(i)] = 1;
                    break;
                } else {
                    child_outcomes[u * uint(MAX_C) + uint(i)] = -1;
                }
            }
            selected_next[u] = argmax_id;
            selected_child_row[u] = matched_row;
        }
        return;
    }

    // ---- Sampled lossless multi-child without-replacement rejection ----
    threadgroup int sup_tok[MAX_SUP];
    threadgroup float p_rem[MAX_SUP];
    threadgroup int tg_st[4];  // [0]=n_sup, [1]=done, [2]=exclude_sup

    if (tid == 0u) {
        for (int i = 0; i < MAX_C; ++i) {
            child_outcomes[u * uint(MAX_C) + uint(i)] = 0;
            child_q_out[u * uint(MAX_C) + uint(i)] = 0.0f;
        }
        if (n_ch == 0) {
            // Leaf node: draw directly from filtered target nucleus via parallel Gumbel-max.
            tg_st[0] = 0;
            tg_st[1] = 0;
            tg_st[2] = 0;
            selected_child_row[u] = -1;
        } else {
            // Build compact support S_u = cand_ids[u] U child_toks[u].
            int n_sup = 0;
            float sup_q[MAX_SUP];
            for (int s = 0; s < MAX_SUP; ++s) {
                sup_tok[s] = -1;
                sup_q[s] = 0.0f;
            }
            for (int k = 0; k < n_k; ++k) {
                const int tk = cand_ids[u * uint(MAX_K) + uint(k)];
                const float qv = q_base[u * uint(MAX_K) + uint(k)];
                if (tk < 0 || tk >= V) continue;
                int slot = -1;
                for (int s = 0; s < n_sup; ++s) {
                    if (sup_tok[s] == tk) { slot = s; break; }
                }
                if (slot < 0 && n_sup < MAX_SUP) {
                    slot = n_sup++;
                    sup_tok[slot] = tk;
                }
                if (slot >= 0) sup_q[slot] += qv;
            }
            float qb_sum = 0.0f;
            for (int s = 0; s < n_sup; ++s) qb_sum += sup_q[s];
            if (qb_sum > 1e-12f) {
                const float inv_qb = 1.0f / qb_sum;
                for (int s = 0; s < n_sup; ++s) sup_q[s] *= inv_qb;
            }
            for (int i = 0; i < n_ch; ++i) {
                const int tk = child_toks[u * uint(MAX_C) + uint(i)];
                if (tk < 0 || tk >= V) continue;
                int slot = -1;
                for (int s = 0; s < n_sup; ++s) {
                    if (sup_tok[s] == tk) { slot = s; break; }
                }
                if (slot < 0 && n_sup < MAX_SUP) {
                    slot = n_sup++;
                    sup_tok[slot] = tk;
                    sup_q[slot] = 0.0f;
                }
            }

            // Evaluate exact filtered target probabilities p(v) for v in S_u on the fly.
            float p_in_sum = 0.0f;
            const float inv_zn = 1.0f / metal::max(z_nuc, 1e-37f);
            for (int s = 0; s < n_sup; ++s) {
                const int tk = sup_tok[s];
                const float lv = float(src[tk]);
                float pv = 0.0f;
                if (df2_in_nucleus(lv, tk, max_l, cut_val, cut_tid, inv_temp, min_p)) {
                    pv = (min_p >= 1.0f) ? inv_zn : (metal::exp((lv - max_l) * inv_temp) * inv_zn);
                }
                p_rem[s] = pv;
                p_in_sum += pv;
            }
            float out_mass = metal::max(0.0f, 1.0f - p_in_sum);
            ulong used_stoch = 0ul;
            int matched_row = -1;
            int matched_tok = -1;

            for (int i = 0; i < n_ch; ++i) {
                const int tk = child_toks[u * uint(MAX_C) + uint(i)];
                int tok_slot = -1;
                for (int s = 0; s < n_sup; ++s) {
                    if (sup_tok[s] == tk) { tok_slot = s; break; }
                }
                if (tok_slot < 0) continue;

                const int is_copy = child_is_copy[u * uint(MAX_C) + uint(i)];
                float q_vec[MAX_SUP];
                float q_tok = 0.0f;
                if (is_copy != 0 || is_stochastic == 0 || n_k == 0 || qb_sum <= 1e-12f) {
                    for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                    q_tok = 1.0f;
                } else {
                    float q_sum = 0.0f;
                    for (int s = 0; s < n_sup; ++s) {
                        const float qv = ((used_stoch & (1ul << ulong(s))) == 0ul) ? sup_q[s] : 0.0f;
                        q_vec[s] = qv;
                        q_sum += qv;
                    }
                    if (q_sum > 1e-12f) {
                        const float inv_q = 1.0f / q_sum;
                        for (int s = 0; s < n_sup; ++s) q_vec[s] *= inv_q;
                        q_tok = q_vec[tok_slot];
                    } else {
                        for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                        q_tok = 1.0f;
                    }
                    used_stoch |= (1ul << ulong(tok_slot));
                }

                child_q_out[u * uint(MAX_C) + uint(i)] = q_tok;
                const float p_tok = p_rem[tok_slot];
                const float alpha = (q_tok <= 0.0f)
                    ? ((p_tok > 0.0f) ? 1.0f : 0.0f)
                    : metal::min(1.0f, p_tok / q_tok);
                const float u_acc = df2_uniform01(rng_key, u, uint(i), row_pos, 0x41434350u);
                if (u_acc < alpha) {
                    matched_row = child_rows[u * uint(MAX_C) + uint(i)];
                    matched_tok = tk;
                    child_outcomes[u * uint(MAX_C) + uint(i)] = 1;
                    break;
                }
                child_outcomes[u * uint(MAX_C) + uint(i)] = -1;

                // Exact residual renormalization: p_rem <- max(p_rem - q_i, 0) / Z.
                float z_r = out_mass;
                for (int s = 0; s < n_sup; ++s) {
                    const float rv = metal::max(p_rem[s] - q_vec[s], 0.0f);
                    p_rem[s] = rv;
                    z_r += rv;
                }
                if (z_r > 1e-12f) {
                    const float inv_zr = 1.0f / z_r;
                    for (int s = 0; s < n_sup; ++s) p_rem[s] *= inv_zr;
                    out_mass *= inv_zr;
                }
            }

            tg_st[0] = n_sup;
            if (matched_row >= 0) {
                selected_next[u] = matched_tok;
                selected_child_row[u] = matched_row;
                tg_st[1] = 1;
                tg_st[2] = 0;
            } else {
                selected_child_row[u] = -1;
                float in_tot = 0.0f;
                for (int s = 0; s < n_sup; ++s) in_tot += p_rem[s];
                const float tot = in_tot + out_mass;
                if (tot <= 1e-12f) {
                    // Degenerate residual -> draw from full target nucleus.
                    tg_st[1] = 0;
                    tg_st[2] = 0;
                } else {
                    const float u_bon = df2_uniform01(rng_key, u, 0u, row_pos, 0x424F4E55u) * tot;
                    if (u_bon < in_tot || out_mass <= 0.0f) {
                        float acc_p = 0.0f;
                        int bonus = sup_tok[0];
                        for (int s = 0; s < n_sup; ++s) {
                            acc_p += p_rem[s];
                            if (acc_p >= u_bon) {
                                bonus = sup_tok[s];
                                break;
                            }
                        }
                        selected_next[u] = bonus;
                        tg_st[1] = 1;
                        tg_st[2] = 0;
                    } else {
                        // Draw outside S_u from filtered nucleus via parallel Gumbel-max!
                        tg_st[1] = 0;
                        tg_st[2] = 1;
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_st[1] != 0) return;

    // ---- Parallel Gumbel-max over {v in nucleus} (or {v in nucleus \ S_u}) ----
    const int n_sup_v = tg_st[0];
    const bool excl = (tg_st[2] != 0);
    float best_key = -INFINITY;
    int best_id = -1;
    for (int v = int(tid); v < V; v += NT) {
        const float lv = float(src[v]);
        if (!df2_in_nucleus(lv, v, max_l, cut_val, cut_tid, inv_temp, min_p)) continue;
        if (excl) {
            bool in_s = false;
            for (int s = 0; s < n_sup_v; ++s) {
                if (sup_tok[s] == v) { in_s = true; break; }
            }
            if (in_s) continue;
        }
        const float log_w = (min_p >= 1.0f) ? 0.0f : ((lv - max_l) * inv_temp);
        const float g = df2_log_exponential(rng_key, uint(v), row_pos, 0x54415247u ^ (u * 2654435761u));
        const float key = log_w - g;
        if (best_id < 0 || key > best_key || (key == best_key && v < best_id)) {
            best_key = key;
            best_id = v;
        }
    }
    for (uint d = 16u; d > 0u; d >>= 1u) {
        const float ok = simd_shuffle_down(best_key, d);
        const int oi = simd_shuffle_down(best_id, d);
        if (lane + d < 32u) {
            if (oi >= 0 && (best_id < 0 || ok > best_key || (ok == best_key && oi < best_id))) {
                best_key = ok;
                best_id = oi;
            }
        }
    }
    threadgroup float sg_k[NSG];
    threadgroup int sg_i[NSG];
    if (lane == 0u) {
        sg_k[sg] = best_key;
        sg_i[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bk = sg_k[0];
        int bi = sg_i[0];
        for (int g = 1; g < NSG; ++g) {
            if (sg_i[g] >= 0 && (bi < 0 || sg_k[g] > bk || (sg_k[g] == bk && sg_i[g] < bi))) {
                bk = sg_k[g];
                bi = sg_i[g];
            }
        }
        if (bi < 0) {
            // All nucleus tokens were in S_u (out_mass was tiny FP32 rounding residue): draw from p_rem.
            float in_tot = 0.0f;
            for (int s = 0; s < n_sup_v; ++s) in_tot += p_rem[s];
            if (in_tot > 1e-12f && n_sup_v > 0) {
                float u_fb = df2_uniform01(rng_key, u, 1u, row_pos, 0x424F4E55u) * in_tot;
                float acc = 0.0f;
                bi = sup_tok[0];
                for (int s = 0; s < n_sup_v; ++s) {
                    acc += p_rem[s];
                    if (acc >= u_fb) { bi = sup_tok[s]; break; }
                }
            } else {
                bi = argmax_id;
            }
        }
        selected_next[u] = bi;
    }

// END _TREE_VERIFY_DRAW_SOURCE

// MARK: - _ACCEPT_WALK_SOURCE

    // Kernel C: 1-thread walk from root 0 using selected_next / selected_child_row -> compact packet [2 + 2*MAX_W].
    //   packet[0] = accepted_count
    //   packet[1] = status (0 = ok, 1 = non-finite logit anywhere, 2 = FP32 boundary ambiguity on visited row)
    //   packet[2 .. 2 + MAX_W) = path_rows (-1 unused)
    //   packet[2 + MAX_W .. 2 + 2*MAX_W) = emitted_tokens (-1 unused)
    if (thread_position_in_grid.x != 0u) return;

    const int W = params_i[0];
    int status = 0;
    for (int r = 0; r < W; ++r) {
        if (int(filter_stats[r * 4 + 3]) == 1) {
            status = 1;
            break;
        }
    }

    int path_rows[MAX_W];
    int emitted[MAX_W];
    for (int i = 0; i < MAX_W; ++i) {
        path_rows[i] = -1;
        emitted[i] = -1;
    }

    int cur = 0;
    int steps = 0;
    path_rows[0] = 0;
    if (status == 0) {
        while (steps < W) {
            const int row_st = int(filter_stats[cur * 4 + 3]);
            if (row_st != 0) {
                status = row_st;
                break;
            }
            emitted[steps] = selected_next[cur];
            const int nxt = selected_child_row[cur];
            if (nxt < 0 || nxt >= W) break;
            steps += 1;
            cur = nxt;
            path_rows[steps] = cur;
        }
    }

    packet[0] = steps;
    packet[1] = status;
    for (int i = 0; i < MAX_W; ++i) {
        packet[2 + i] = path_rows[i];
        packet[2 + MAX_W + i] = emitted[i];
    }

// END _ACCEPT_WALK_SOURCE

// MARK: - _BATCH_EXIT_SOURCE

    const int b = int(thread_position_in_grid.x);
    int row = roots[b];
    int coin = row;
    const int stride = weights_shape[1];
    float p[64], q[64];
    for (int depth = 0; depth < 32; ++depth) {
        const int first = nodes[3 * row];
        const int count = nodes[3 * row + 1];
        const int n = nodes[3 * row + 2];
        if (count == 0) break;
        float outside = 1.0f;
        for (int j = 0; j < n; ++j) {
            p[j] = weights[row * stride + j] / totals[row];
            q[j] = proposals[row * stride + j];
            outside -= p[j];
        }
        outside = metal::max(0.0f, outside);
        int next = -1;
        for (int i = first; i < first + count; ++i) {
            const int slot = edges[3 * i + 1];
            const bool sampled = edges[3 * i + 2] != 0;
            float sum = 0.0f;
            if (sampled) {
                for (int j = 0; j < n; ++j) sum += q[j];
            }
            const bool point = sum <= 1e-15f;
            const float qt = point ? 1.0f : q[slot] / sum;
            if (coins[coin++] * qt < p[slot]) {
                next = edges[3 * i];
                break;
            }
            float z = outside;
            for (int j = 0; j < n; ++j) {
                const float qj = point ? float(j == slot) : q[j] / sum;
                p[j] = metal::max(0.0f, p[j] - qj);
                z += p[j];
            }
            if (sampled) q[slot] = 0.0f;
            if (z > 1e-15f) {
                for (int j = 0; j < n; ++j) p[j] /= z;
                outside /= z;
            }
        }
        if (next < 0) break;
        row = next;
    }
    exits[b] = row;

// END _BATCH_EXIT_SOURCE

// MARK: - _TREE_ROW_STATS_SOURCE

    constexpr int NT = 256;
    constexpr int NSG = NT / 32;
    const uint row = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const float inv_temp = params_f[0];
    const uint pos_base = uint(params_i[0]);
    const uint2 rng_key = uint2(uint(params_i[1]), uint(params_i[2]));
    const int greedy = params_i[3];
    const int row_depth = tree_depths[row];
    const uint row_pos = pos_base + uint(row_depth);

    const int n_sup = support_lens[row];
    threadgroup int sup_toks[MAX_SUP];
    if (tid < uint(MAX_SUP)) {
        sup_toks[tid] = (int(tid) < n_sup) ? support_ids[row * MAX_SUP + int(tid)] : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device T* src = target_logits + size_t(row) * size_t(V);

    float2 acc = float2(-INFINITY, 0.0f);
    float best_v = -INFINITY;
    int best_id = 0;
    for (int j = int(tid); j < V; j += NT) {
        float y = float(src[j]) * inv_temp;
        if (y > best_v || (y == best_v && j < best_id)) {
            best_v = y;
            best_id = j;
        }
        if (y == -INFINITY) continue;
        if (!(y <= acc.x)) {
            acc = float2(y, (acc.x == -INFINITY ? 0.0f : acc.y * metal::exp(acc.x - y)) + 1.0f);
        } else {
            acc.y += metal::exp(y - acc.x);
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float2 o = float2(simd_shuffle_down(acc.x, d), simd_shuffle_down(acc.y, d));
        float ov = simd_shuffle_down(best_v, d);
        int oi = simd_shuffle_down(best_id, d);
        if (lane + d < 32u) {
            acc = df2_lse_merge(acc, o);
            if (ov > best_v || (ov == best_v && oi < best_id)) { best_v = ov; best_id = oi; }
        }
    }
    threadgroup float2 sg_lse[NSG];
    threadgroup float sg_bv[NSG];
    threadgroup int sg_bi[NSG];
    if (lane == 0u) {
        sg_lse[sg] = acc;
        sg_bv[sg] = best_v;
        sg_bi[sg] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float row_max_s;
    threadgroup float row_logsum_s;
    threadgroup int row_argmax_s;
    if (tid == 0u) {
        float2 tot = sg_lse[0];
        float bv = sg_bv[0];
        int bi = sg_bi[0];
        for (int g = 1; g < NSG; ++g) {
            tot = df2_lse_merge(tot, sg_lse[g]);
            if (sg_bv[g] > bv || (sg_bv[g] == bv && sg_bi[g] < bi)) { bv = sg_bv[g]; bi = sg_bi[g]; }
        }
        row_max_s = tot.x;
        row_logsum_s = metal::log(tot.y);
        row_argmax_s = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (greedy != 0) {
        if (tid == 0u) {
            row_stats[row * 4u + 0u] = row_max_s;
            row_stats[row * 4u + 1u] = row_logsum_s;
            row_stats[row * 4u + 2u] = 0.0f;
            row_stats[row * 4u + 3u] = (metal::isfinite(row_max_s) && metal::isfinite(row_logsum_s)) ? 0.0f : 1.0f;
            row_winners[row * 2u + 0u] = row_argmax_s;
            row_winners[row * 2u + 1u] = row_argmax_s;
        }
        return;
    }

    const float rmax = row_max_s;
    const float rls = row_logsum_s;
    float best_all = -INFINITY;
    int win_all = -1;
    float best_out = -INFINITY;
    int win_out = -1;

    for (int j = int(tid); j < V; j += NT) {
        float y = float(src[j]) * inv_temp;
        if (y == -INFINITY) continue;
        float g = df2_log_exponential(rng_key, uint(j), row_pos, 0x54415247u);
        float key = (y - rmax) - g;
        if (key > best_all || (key == best_all && (win_all < 0 || j < win_all))) {
            best_all = key;
            win_all = j;
        }
        bool in_sup = false;
        for (int s = 0; s < n_sup; ++s) {
            if (sup_toks[s] == j) { in_sup = true; break; }
        }
        if (!in_sup) {
            if (key > best_out || (key == best_out && (win_out < 0 || j < win_out))) {
                best_out = key;
                win_out = j;
            }
        }
    }

    for (uint d = 16u; d > 0u; d >>= 1u) {
        float oa = simd_shuffle_down(best_all, d); int oia = simd_shuffle_down(win_all, d);
        float oo = simd_shuffle_down(best_out, d); int oio = simd_shuffle_down(win_out, d);
        if (lane + d < 32u) {
            if (oia >= 0 && (win_all < 0 || oa > best_all || (oa == best_all && oia < win_all))) {
                best_all = oa; win_all = oia;
            }
            if (oio >= 0 && (win_out < 0 || oo > best_out || (oo == best_out && oio < win_out))) {
                best_out = oo; win_out = oio;
            }
        }
    }
    threadgroup float sg_ka[NSG], sg_ko[NSG];
    threadgroup int sg_ia[NSG], sg_io[NSG];
    if (lane == 0u) {
        sg_ka[sg] = best_all; sg_ia[sg] = win_all;
        sg_ko[sg] = best_out; sg_io[sg] = win_out;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(MAX_SUP)) {
        if (int(tid) < n_sup && sup_toks[tid] >= 0 && sup_toks[tid] < V) {
            float y = float(src[sup_toks[tid]]) * inv_temp;
            support_p[row * MAX_SUP + int(tid)] = metal::exp((y - rmax) - rls);
        } else {
            support_p[row * MAX_SUP + int(tid)] = 0.0f;
        }
    }

    if (tid == 0u) {
        float ba = sg_ka[0], bo = sg_ko[0];
        int ia = sg_ia[0], io = sg_io[0];
        for (int g = 1; g < NSG; ++g) {
            if (sg_ia[g] >= 0 && (ia < 0 || sg_ka[g] > ba || (sg_ka[g] == ba && sg_ia[g] < ia))) {
                ba = sg_ka[g]; ia = sg_ia[g];
            }
            if (sg_io[g] >= 0 && (io < 0 || sg_ko[g] > bo || (sg_ko[g] == bo && sg_io[g] < io))) {
                bo = sg_ko[g]; io = sg_io[g];
            }
        }
        row_stats[row * 4u + 0u] = rmax;
        row_stats[row * 4u + 1u] = rls;
        row_stats[row * 4u + 2u] = 0.0f;
        row_stats[row * 4u + 3u] = (metal::isfinite(rmax) && metal::isfinite(rls)) ? 0.0f : 1.0f;
        row_winners[row * 2u + 0u] = ia;
        row_winners[row * 2u + 1u] = io;
    }

// END _TREE_ROW_STATS_SOURCE

// MARK: - _TREE_WALK_VERIFY_SOURCE

    if (thread_position_in_grid.x != 0u) return;

    const int W = params_i[0];
    const uint pos_base = uint(params_i[1]);
    const uint2 rng_key = uint2(uint(params_i[2]), uint(params_i[3]));
    const int greedy = params_i[4];

    int bad = 0;
    for (int r = 0; r < W; ++r) {
        if (row_stats[r * 4 + 3] != 0.0f) bad = 1;
    }

    int path_rows[MAX_W];
    int emitted[MAX_W];
    for (int i = 0; i < MAX_W; ++i) {
        path_rows[i] = -1;
        emitted[i] = -1;
    }

    int cur = 0;
    int depth_steps = 0;
    path_rows[0] = 0;

    while (depth_steps < W) {
        if (greedy != 0) {
            int want = row_winners[cur * 2 + 0];
            emitted[depth_steps] = want;
            int matched = -1;
            for (int c = cur + 1; c < W; ++c) {
                if (tree_parents[c] == cur && tree_tokens[c] == want) {
                    matched = c;
                    break;
                }
            }
            if (matched < 0) break;
            depth_steps += 1;
            cur = matched;
            path_rows[depth_steps] = cur;
            continue;
        }

        int n_sup = support_lens[cur];
        if (n_sup <= 0) {
            emitted[depth_steps] = row_winners[cur * 2 + 0];
            break;
        }
        float p_rem[MAX_SUP];
        float q_base[MAX_SUP];
        float p_in_sum = 0.0f;
        for (int s = 0; s < n_sup; ++s) {
            p_rem[s] = support_p[cur * MAX_SUP + s];
            q_base[s] = support_q[cur * MAX_SUP + s];
            p_in_sum += p_rem[s];
        }
        float out_mass = metal::max(0.0f, 1.0f - p_in_sum);
        uint used_stoch = 0u;
        int matched = -1;
        int sib_rank = 0;

        for (int c = cur + 1; c < W; ++c) {
            if (tree_parents[c] != cur) continue;
            const int tok = tree_tokens[c];
            int tok_slot = -1;
            for (int s = 0; s < n_sup; ++s) {
                if (support_ids[cur * MAX_SUP + s] == tok) { tok_slot = s; break; }
            }
            if (tok_slot < 0) continue;

            const int is_copy = tree_is_copy[c];
            float q_vec[MAX_SUP];
            float q_tok = 0.0f;
            if (is_copy != 0) {
                for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                q_tok = 1.0f;
            } else {
                float q_sum = 0.0f;
                for (int s = 0; s < n_sup; ++s) {
                    float qv = ((used_stoch & (1u << uint(s))) == 0u) ? q_base[s] : 0.0f;
                    q_vec[s] = qv;
                    q_sum += qv;
                }
                if (q_sum > 1e-12f) {
                    float inv_q = 1.0f / q_sum;
                    for (int s = 0; s < n_sup; ++s) q_vec[s] *= inv_q;
                    q_tok = q_vec[tok_slot];
                } else {
                    for (int s = 0; s < n_sup; ++s) q_vec[s] = (s == tok_slot) ? 1.0f : 0.0f;
                    q_tok = 1.0f;
                }
                used_stoch |= (1u << uint(tok_slot));
            }

            const float p_tok = p_rem[tok_slot];
            float alpha = (q_tok <= 0.0f) ? ((p_tok > 0.0f) ? 1.0f : 0.0f) : metal::min(1.0f, p_tok / q_tok);
            float u = df2_uniform01(rng_key, uint(cur), uint(sib_rank), pos_base + uint(depth_steps), 0x41434350u);
            sib_rank += 1;

            if (u < alpha) {
                matched = c;
                break;
            }

            float z = out_mass;
            for (int s = 0; s < n_sup; ++s) {
                float r = metal::max(p_rem[s] - q_vec[s], 0.0f);
                p_rem[s] = r;
                z += r;
            }
            if (z > 1e-12f) {
                float inv_z = 1.0f / z;
                for (int s = 0; s < n_sup; ++s) p_rem[s] *= inv_z;
                out_mass *= inv_z;
            }
        }

        if (matched >= 0) {
            emitted[depth_steps] = tree_tokens[matched];
            depth_steps += 1;
            cur = matched;
            path_rows[depth_steps] = cur;
        } else {
            float in_tot = 0.0f;
            for (int s = 0; s < n_sup; ++s) in_tot += p_rem[s];
            float tot = in_tot + out_mass;
            float u_bon = df2_uniform01(rng_key, uint(cur), 0u, pos_base + uint(depth_steps), 0x424F4E55u) * tot;
            int bonus = row_winners[cur * 2 + 1];
            if (u_bon < in_tot || bonus < 0) {
                float acc_p = 0.0f;
                bonus = support_ids[cur * MAX_SUP + 0];
                for (int s = 0; s < n_sup; ++s) {
                    acc_p += p_rem[s];
                    if (acc_p >= u_bon) {
                        bonus = support_ids[cur * MAX_SUP + s];
                        break;
                    }
                }
            }
            emitted[depth_steps] = bonus;
            break;
        }
    }

    packet[0] = depth_steps;
    packet[1] = bad;
    for (int i = 0; i < MAX_W; ++i) {
        packet[2 + i] = path_rows[i];
        packet[2 + MAX_W + i] = emitted[i];
    }

// END _TREE_WALK_VERIFY_SOURCE
