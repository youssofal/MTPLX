// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of round.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER

#define L4_THREADS 256u
#define L4_M0 0xD2511F53u
#define L4_M1 0xCD9E8D57u
#define L4_W0 0x9E3779B9u
#define L4_W1 0xBB67AE85u

inline uint4 l4_philox(uint4 c, uint2 k) {
    for (int r = 0; r < 10; ++r) {
        uint hi0 = metal::mulhi(L4_M0, c.x);
        uint lo0 = L4_M0 * c.x;
        uint hi1 = metal::mulhi(L4_M1, c.z);
        uint lo1 = L4_M1 * c.z;
        c = uint4(hi1 ^ c.y ^ k.x, lo1, hi0 ^ c.w ^ k.y, lo0);
        k += uint2(L4_W0, L4_W1);
    }
    return c;
}

// log1p for the small arguments the exponential needs (Kahan's form).
inline float l4_log1p(float x) {
    float u = 1.0f + x;
    return (u == 1.0f) ? x : metal::log(u) * (x / (u - 1.0f));
}

// expm1 by the same device (Kahan); accurate near zero.
inline float l4_expm1(float x) {
    float u = metal::exp(x);
    if (u == 1.0f) return x;
    float um1 = u - 1.0f;
    if (um1 == -1.0f) return -1.0f;
    return um1 * x / metal::log(u);
}

// E = -log(W), W = (hi * 2^32 + lo + 0.5) / 2^64 uniform on (0, 1): an Exp(1) sample,
// accurate to a few ulps everywhere, including W near 1 where E is tiny.
inline float l4_exponential(uint hi, uint lo) {
    if (hi >= 0x80000000u) {
        float om = metal::fma(float(~hi), 0x1p-32f, (float(~lo) + 0.5f) * 0x1p-64f);
        return -l4_log1p(-om);
    }
    float w = metal::fma(float(hi), 0x1p-32f, (float(lo) + 0.5f) * 0x1p-64f);
    return -metal::log(w);
}

inline float l4_log_exponential(uint2 key, uint j, uint position, uint purpose) {
    uint4 r = l4_philox(uint4(j, position, purpose, 0u), key);
    return metal::log(l4_exponential(r.x, r.y));
}

// (m, s) online log-sum-exp pairs: s = sum exp(y - m).
inline float2 l4_lse_merge(float2 a, float2 b) {
    if (a.x == -INFINITY) return b;
    if (b.x == -INFINITY) return a;
    float m = metal::max(a.x, b.x);
    return float2(m, a.y * metal::exp(a.x - m) + b.y * metal::exp(b.x - m));
}

// Race candidates: higher key wins, equal keys go to the lower index; index -1 is empty.
inline bool l4_better(float k1, int i1, float k2, int i2) {
    if (i2 < 0) return i1 >= 0;
    if (i1 < 0) return false;
    if (k1 != k2) return k1 > k2;
    return i1 < i2;
}

// END _HEADER

// MARK: - _STATS

    uint row = threadgroup_position_in_grid.y;
    uint chunk = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = sizes[0];
    uint C = sizes[1];
    float scale = params[2 * row];
    float cap = params[2 * row + 1];
    float2 acc = float2(-INFINITY, 0.0f);
    for (uint e = 0; e < PER_THREAD; ++e) {
        uint j = chunk * (THREADS * PER_THREAD) + e * THREADS + tid;
        if (j < V) {
            float x = float(scores[row * V + j]);
            float y = x;
            if (cap > 0.0f) y = metal::precise::tanh(y / cap) * cap;
            y = y * scale;
            if (WRITE) law[row * V + j] = y;
            if (y == -INFINITY) continue;
            if (!(y <= acc.x)) {          // also takes NaN and +inf into the max
                acc = float2(y, (acc.x == -INFINITY ? 0.0f : acc.y * metal::exp(acc.x - y)) + 1.0f);
            } else {
                acc.y += metal::exp(y - acc.x);
            }
        }
    }
    for (uint d = 16; d > 0; d >>= 1) {
        float2 other = float2(simd_shuffle_down(acc.x, d), simd_shuffle_down(acc.y, d));
        if (lane + d < 32) acc = l4_lse_merge(acc, other);
    }
    threadgroup float2 part[THREADS / 32];
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 total = part[0];
        for (uint g = 1; g < THREADS / 32; ++g) total = l4_lse_merge(total, part[g]);
        stats[(row * C + chunk) * 2] = total.x;
        stats[(row * C + chunk) * 2 + 1] = total.y;
    }

// END _STATS

// MARK: - _ROW_LSE

template <typename P>
inline float2 l4_row_lse(P stats, uint row, uint C, uint tid,
                         uint lane, uint sg, threadgroup float2* scratch) {
    float2 acc = float2(-INFINITY, 0.0f);
    for (uint c = tid; c < C; c += L4_THREADS) {
        acc = l4_lse_merge(acc, float2(stats[(row * C + c) * 2], stats[(row * C + c) * 2 + 1]));
    }
    for (uint d = 16; d > 0; d >>= 1) {
        float2 other = float2(simd_shuffle_down(acc.x, d), simd_shuffle_down(acc.y, d));
        if (lane + d < 32) acc = l4_lse_merge(acc, other);
    }
    if (lane == 0) scratch[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 total = scratch[0];
    for (uint g = 1; g < L4_THREADS / 32; ++g) total = l4_lse_merge(total, scratch[g]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // (max, log-sum relative to it); a non-finite max propagates through total.y
    return float2(total.x, metal::log(total.y));
}

// END _ROW_LSE

// MARK: - _RACE

    uint row = threadgroup_position_in_grid.y;
    uint chunk = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = sizes[0];
    uint C = sizes[1];
    uint K = sizes[2];               // rows that carry a proposal
    int mode = modes[row];
    uint2 key = uint2(seed[0], seed[1]);
    uint position = CONSECUTIVE ? positions[0] + uint(OFFSET) + row : positions[row];
    threadgroup float2 scratch[THREADS / 32];
    float2 t = l4_row_lse(tstats, row, C, tid, lane, sg, scratch);
    float2 d = float2(0.0f, 0.0f);
    bool residual = (mode == 1) && (row < K);
    if (residual) d = l4_row_lse(dstats, row, C, tid, lane, sg, scratch);
    if (chunk == 0 && tid == 0) {
        lse_out[row * 4 + 0] = t.x;
        lse_out[row * 4 + 1] = t.y;
        lse_out[row * 4 + 2] = d.x;
        lse_out[row * 4 + 3] = d.y;
    }
    int proposal = (row < K) ? proposals[row] : -1;
    float best_r = -INFINITY, best_p = -INFINITY;
    int idx_r = -1, idx_p = -1;
    for (uint e = 0; e < PER_THREAD; ++e) {
        uint j = chunk * (THREADS * PER_THREAD) + e * THREADS + tid;
        if (j >= V) break;
        float yt = tlaw[row * V + j];
        if (yt == -INFINITY) continue;
        float kp;
        float g = 0.0f;
        if (GREEDY) {
            kp = yt;
        } else {
            g = l4_log_exponential(key, j, position, PURPOSE);
            kp = (yt - t.x) - g;     // relative to the row maximum
        }
        if (l4_better(kp, int(j), best_p, idx_p)) { best_p = kp; idx_p = int(j); }
        if (GREEDY) continue;
        float kr = -INFINITY;
        if (residual) {
            float lp = (yt - t.x) - t.y;
            float lq = (dlaw[row * V + j] - d.x) - d.y;
            if (lq < lp) kr = lp + metal::log(-l4_expm1(lq - lp)) - g;
        } else if (mode == 2 && row < K) {
            if (int(j) != proposal) kr = ((yt - t.x) - t.y) - g;
        }
        if (kr > -INFINITY && l4_better(kr, int(j), best_r, idx_r)) { best_r = kr; idx_r = int(j); }
    }
    // Reduce candidates over the threadgroup: lane tree, then the 8 simdgroups in order.
    for (uint s = 16; s > 0; s >>= 1) {
        float o_r = simd_shuffle_down(best_r, s); int oi_r = simd_shuffle_down(idx_r, s);
        float o_p = simd_shuffle_down(best_p, s); int oi_p = simd_shuffle_down(idx_p, s);
        if (lane + s < 32) {
            if (l4_better(o_r, oi_r, best_r, idx_r)) { best_r = o_r; idx_r = oi_r; }
            if (l4_better(o_p, oi_p, best_p, idx_p)) { best_p = o_p; idx_p = oi_p; }
        }
    }
    threadgroup float keys_r[THREADS / 32];
    threadgroup float keys_p[THREADS / 32];
    threadgroup int ids_r[THREADS / 32];
    threadgroup int ids_p[THREADS / 32];
    if (lane == 0) { keys_r[sg] = best_r; ids_r[sg] = idx_r; keys_p[sg] = best_p; ids_p[sg] = idx_p; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float br = keys_r[0], bp = keys_p[0];
        int ir = ids_r[0], ip = ids_p[0];
        for (uint g2 = 1; g2 < THREADS / 32; ++g2) {
            if (l4_better(keys_r[g2], ids_r[g2], br, ir)) { br = keys_r[g2]; ir = ids_r[g2]; }
            if (l4_better(keys_p[g2], ids_p[g2], bp, ip)) { bp = keys_p[g2]; ip = ids_p[g2]; }
        }
        uint o = (row * C + chunk) * 4;
        race[o + 0] = as_type<int>(br);
        race[o + 1] = ir;
        race[o + 2] = as_type<int>(bp);
        race[o + 3] = ip;
    }

// END _RACE

// MARK: - _ROW_WINNER

template <typename P>
inline int4 l4_row_winner(P race, uint row, uint C, uint lane) {
    float br = -INFINITY, bp = -INFINITY;
    int ir = -1, ip = -1;
    for (uint c = lane; c < C; c += 32) {
        uint o = (row * C + c) * 4;
        float kr = as_type<float>(race[o]); int i_r = race[o + 1];
        float kp = as_type<float>(race[o + 2]); int i_p = race[o + 3];
        if (l4_better(kr, i_r, br, ir)) { br = kr; ir = i_r; }
        if (l4_better(kp, i_p, bp, ip)) { bp = kp; ip = i_p; }
    }
    for (uint s = 16; s > 0; s >>= 1) {
        float o_r = simd_shuffle_down(br, s); int oi_r = simd_shuffle_down(ir, s);
        float o_p = simd_shuffle_down(bp, s); int oi_p = simd_shuffle_down(ip, s);
        if (lane + s < 32) {
            if (l4_better(o_r, oi_r, br, ir)) { br = o_r; ir = oi_r; }
            if (l4_better(o_p, oi_p, bp, ip)) { bp = o_p; ip = oi_p; }
        }
    }
    return int4(simd_broadcast_first(ir), simd_broadcast_first(ip), 0, 0);
}

// END _ROW_WINNER

// MARK: - _DECIDE

    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = sizes[0];
    uint C = sizes[1];
    uint K = metal::min(sizes[2], offered[0]);   // proposals this round verifies
    uint W = sizes[3];
    uint2 key = uint2(seed[0], seed[1]);
    threadgroup int win_r[8];
    threadgroup int win_p[8];
    threadgroup int accept[8];
    threadgroup float aprob[8];
    threadgroup int bad[8];
    if (sg < W) {
        int4 w = l4_row_winner(race, sg, C, lane);
        if (lane == 0) {
            win_r[sg] = w.x;
            win_p[sg] = w.y;
            float tmax = lse[sg * 4 + 0], tls = lse[sg * 4 + 1];
            bad[sg] = (metal::isfinite(tmax) && metal::isfinite(tls)) ? 0 : 1;
            accept[sg] = 0;
            aprob[sg] = 0.0f;
            if (sg < K) {
                int x = proposals[sg];
                int mode = modes[sg];
                if (GREEDY) {
                    accept[sg] = (x == w.y) ? 1 : 0;
                    aprob[sg] = float(accept[sg]);
                } else if (MATCH) {
                    // seed-match: the target draws its own token; a proposal survives on equality
                    accept[sg] = (x == w.y) ? 1 : 0;
                    aprob[sg] = (x >= 0 && uint(x) < V) ? metal::exp((tlaw[sg * V + uint(x)] - tmax) - tls) : 0.0f;
                } else if (x >= 0 && uint(x) < V) {
                    float lp = (tlaw[sg * V + uint(x)] - tmax) - tls;
                    float lq = 0.0f;
                    if (mode == 1) {
                        float dmax = lse[sg * 4 + 2], dls = lse[sg * 4 + 3];
                        if (!(metal::isfinite(dmax) && metal::isfinite(dls))) bad[sg] = 1;
                        lq = (dlaw[sg * V + uint(x)] - dmax) - dls;
                    }
                    float diff = lp - lq;          // log(p/q)
                    aprob[sg] = diff >= 0.0f ? 1.0f : metal::exp(diff);
                    if (lq == -INFINITY) {
                        accept[sg] = (lp > -INFINITY) ? 1 : 0;   // q = 0: accept iff p > 0
                    } else if (diff >= 0.0f) {
                        accept[sg] = 1;
                    } else {
                        uint4 r = l4_philox(uint4(0u, positions[0] + sg, 2u, 0u), key);
                        accept[sg] = (l4_exponential(r.x, r.y) > -diff) ? 1 : 0;   // u < p/q
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int status = 0;
        for (uint g = 0; g < W; ++g) if (bad[g]) status = 1;
        uint n = 0;
        while (n < K && accept[n]) ++n;
        int token;
        if (n < K) {
            token = (GREEDY || MATCH) ? win_p[n] : (win_r[n] >= 0 ? win_r[n] : win_p[n]);
        } else {
            token = win_p[n];
        }
        packet[0] = int(n);
        packet[1] = status;
        for (uint g = 0; g < W; ++g) {
            packet[2 + g] = g < n ? proposals[g] : (g == n ? token : -1);
        }
        for (uint g = 0; g < sizes[2]; ++g) packet[2 + W + g] = as_type<int>(g < K ? aprob[g] : 0.0f);
    }

// END _DECIDE
