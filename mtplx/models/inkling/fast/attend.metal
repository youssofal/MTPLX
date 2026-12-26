// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of attend.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _TREE_PROOF

    const uint lane = thread_index_in_simdgroup;
    const uint base = threadgroup_position_in_grid.x * 32;
    const float v = x[base + lane];
    const float s = simd_sum(v);
    if (lane == 0) {
        float t[32];
        for (int i = 0; i < 32; ++i) t[i] = x[base + i];
        for (int w = 1; w < 32; w <<= 1) {
            for (int i = 0; i + w < 32; i += 2 * w) t[i] = t[i] + t[i + w];
        }
        ok[threadgroup_position_in_grid.x] = as_type<uint>(s) == as_type<uint>(t[0]) ? 1u : 0u;
    }

// END _TREE_PROOF

// MARK: - _HEADER

template <typename Scalar>
inline float packed_low(uint bits) {
    return as_type<float>(bits << 16);
}
template <>
inline float packed_low<half>(uint bits) {
    return float(as_type<half2>(bits).x);
}
template <typename Scalar>
inline float packed_high(uint bits) {
    return as_type<float>(bits & 0xffff0000u);
}
template <>
inline float packed_high<half>(uint bits) {
    return float(as_type<half2>(bits).y);
}

// A softmax chain of one query head, the part this lane holds: the largest logit taken so far
// (peak), the sum of exp(logit - peak) over the chain's keys (mass), and the matching weighted
// sum of value rows over this lane's four dimensions (acc). Every operation below is the one the
// bits require (MLX's vector attention rounds in exactly this order), so a chain ends with the
// same peak, mass and acc as MLX's.
struct Chain {
    float peak;
    float mass;
    float acc[4];
};

inline void chain_open(thread Chain& c) {
    c.peak = -FLT_MAX;
    c.mass = 0;
    for (int d = 0; d < 4; ++d) {
        c.acc[d] = 0;
    }
}

// One key's logit: this lane's four query-key products added in dimension order, the
// simdgroup's total over its lanes, then the relative bias.
inline float key_logit(thread const float (&qv)[4], thread const float (&kv)[4], float bias) {
    float lanepart = 0;
    for (int d = 0; d < 4; d++) {
        lanepart += qv[d] * kv[d];
    }
    return simd_sum(lanepart) + bias;
}

// Take one key into a chain: the key's weight at the new peak, and the share of the held sums
// that survives the move to it.
inline void chain_take(thread Chain& c, float logit, thread const float (&vv)[4]) {
    const float peak = max(c.peak, logit);
    const float w = metal::fast::exp(logit - peak);
    const float keep = metal::fast::exp(c.peak - peak);
    for (int d = 0; d < 4; d++) {
        c.acc[d] = c.acc[d] * keep + w * vv[d];
    }
    c.mass = c.mass * keep + w;
    c.peak = peak;
}

// END _HEADER

// MARK: - _PARTIALS

    const int rho = int(threadgroup_position_in_grid.x);   // physical position residue
    const int g = int(threadgroup_position_in_grid.y);     // key/value head
    const int r = int(simdgroup_index_in_threadgroup);     // panel row
    const int lane = int(thread_index_in_simdgroup);
    const int cap = int(kc_shape[2]);
    const int pos0 = int(pos[0]);
    const int cnt = int(count[0]);
    const int nw = int(newest[0]);
    const int P = pos0 + r;
    // Committed keys this row sees, oldest first: on window visits the last 1,023 - r.
    int nc = WINDOW ? min(cnt, 1023 - r) : cnt;
    nc = max(nc, 0);
    const int n = nc + r + 1;                  // visible keys, the row itself included
    const bool two = (n + 1) >= THRESH;        // + 1: RC6's appended zero row
    const int span = two ? BLOCKS : 32;        // chains of this row's reduction
    if (!two && rho >= 32) {
        return;                                // single-pass rows have 32 chains
    }
    const int first = pos0 - nc;               // position of logical key 0
    const int chain = ((rho - first) % span + span) % span;
    const float scale = as_type<float>(uint(SCALE));
    threadgroup float qsh[LONG ? ROWS * 3 * 128 : 1];
    threadgroup float esh[LONG == 2 ? ROWS * 32 * 4 : 1];

    float qs[3][4];
    Chain ch[3];
    for (int h3 = 0; h3 < 3; ++h3) {
        for (int j = 0; j < 4; ++j) {
            qs[h3][j] = static_cast<float>(scale) * static_cast<float>(
                q[r * q_strides[1] + (3 * g + h3) * q_strides[2] + 4 * lane + j]);
        }
        chain_open(ch[h3]);
    }
    const device T* pr = prof + (size_t(r) * 24 + size_t(3 * g)) * 1024;
    const device T* kg = kc + size_t(g) * kc_strides[1];
    const device T* vg = vc + size_t(g) * vc_strides[1];
    const device T* krg = kr + size_t(g) * kr_strides[1];
    const device T* vrg = vr + size_t(g) * vr_strides[1];

    int p_from = first + chain;
    if (LONG == 1 && two && p_from < pos0) {
        // Exact long-history order for global visits (committed keys sit at slot = position):
        // full tiles of 32 keys of this chain. Lane t computes key t's logit itself: the 32
        // per-lane partial sums of the per-key order, each the same four multiply-adds,
        // combined in simd_sum's lane-order pairwise tree (proven on this GPU at first use,
        // `lane_tree_ok`). The running peak of a tile is a prefix max (max is exact), so every
        // key gets the per-key order's keep and weight. When no key of the tile raises a head's
        // peak, every keep is fast::exp(0) == 1 and the take step reduces exactly to mass + w
        // and acc + round(w * v) (its multiply-add form is fma(acc, keep, w * v),
        // l2/probe-contract.json); only the value update stays sequential.
        threadgroup float* qr = qsh + r * 3 * 128;
        for (int h3 = 0; h3 < 3; ++h3) {
            for (int j = 0; j < 4; ++j) {
                qr[h3 * 128 + 4 * lane + j] = qs[h3][j];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int ncom = (pos0 - 1 - p_from) / span + 1;   // committed keys of this chain
        const int tiles = ncom >> 5;
        const size_t kst = size_t(kc_strides[2]);
        const size_t vst = size_t(vc_strides[2]);
        const size_t vstep = size_t(span) * vst;
        for (int tix = 0; tix < tiles; ++tix) {
            const int base = p_from + tix * 32 * span;
            const int pt = base + lane * span;               // this lane's key, < pos0
            const device uint4* kp = (const device uint4*)(kg + size_t(pt) * kst);
            float sub[3][4];
            for (int cc = 0; cc < 4; ++cc) {                 // MLX lanes 8 cc .. 8 cc + 7
                float kf[32];
                for (int u = 0; u < 4; ++u) {
                    const uint4 w = kp[4 * cc + u];
                    kf[8 * u + 0] = packed_low<T>(w.x); kf[8 * u + 1] = packed_high<T>(w.x);
                    kf[8 * u + 2] = packed_low<T>(w.y); kf[8 * u + 3] = packed_high<T>(w.y);
                    kf[8 * u + 4] = packed_low<T>(w.z); kf[8 * u + 5] = packed_high<T>(w.z);
                    kf[8 * u + 6] = packed_low<T>(w.w); kf[8 * u + 7] = packed_high<T>(w.w);
                }
                for (int h3 = 0; h3 < 3; ++h3) {
                    const threadgroup float* qv = qr + h3 * 128 + 32 * cc;
                    float part[8];
                    for (int m8 = 0; m8 < 8; ++m8) {
                        float lanepart = 0;
                        for (int j = 0; j < 4; j++) {
                            lanepart += qv[4 * m8 + j] * kf[4 * m8 + j];
                        }
                        part[m8] = lanepart;
                    }
                    sub[h3][cc] = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
                }
            }
            const int dist = P - pt;
            float wt[3], kp3[3];
            bool all_fast = true;
            for (int h3 = 0; h3 < 3; ++h3) {
                float logit = (sub[h3][0] + sub[h3][1]) + (sub[h3][2] + sub[h3][3]);
                logit += dist < 1024 ? static_cast<float>(pr[h3 * 1024 + dist]) : 0.0f;
                const float tile_top = simd_max(logit);
                if (tile_top <= ch[h3].peak) {
                    kp3[h3] = 1.0f;                           // no key raises the peak
                    wt[h3] = metal::fast::exp(logit - ch[h3].peak);
                } else {
                    all_fast = false;
                    float run = logit;                        // inclusive prefix max over the tile
                    for (ushort d2 = 1; d2 < 32; d2 <<= 1) {
                        const float other = simd_shuffle_up(run, d2);
                        if (lane >= int(d2)) run = max(run, other);
                    }
                    const float at_key = max(ch[h3].peak, run);
                    float before = simd_shuffle_up(run, ushort(1));
                    before = lane == 0 ? ch[h3].peak : max(ch[h3].peak, before);
                    kp3[h3] = metal::fast::exp(before - at_key);
                    wt[h3] = metal::fast::exp(logit - at_key);
                    ch[h3].peak = simd_shuffle(at_key, ushort(31));
                }
            }
            const device T* vrow = vg + size_t(base) * vst + 4 * lane;
            if (all_fast) {
                for (int t = 0; t < 32; ++t) {
                    const uint2 vb = *(const device uint2*)(vrow + size_t(t) * vstep);
                    const float vv[4] = {packed_low<T>(vb.x), packed_high<T>(vb.x),
                                         packed_low<T>(vb.y), packed_high<T>(vb.y)};
                    for (int h3 = 0; h3 < 3; ++h3) {
                        const float w = simd_shuffle(wt[h3], ushort(t));
                        ch[h3].mass = ch[h3].mass + w;
                        for (int j = 0; j < 4; j++) {
                            #pragma clang fp contract(off)
                            const float wv = w * vv[j];
                            ch[h3].acc[j] = ch[h3].acc[j] + wv;
                        }
                    }
                }
            } else {
                for (int t = 0; t < 32; ++t) {
                    const uint2 vb = *(const device uint2*)(vrow + size_t(t) * vstep);
                    const float vv[4] = {packed_low<T>(vb.x), packed_high<T>(vb.x),
                                         packed_low<T>(vb.y), packed_high<T>(vb.y)};
                    for (int h3 = 0; h3 < 3; ++h3) {
                        const float keep = simd_shuffle(kp3[h3], ushort(t));
                        const float w = simd_shuffle(wt[h3], ushort(t));
                        for (int j = 0; j < 4; j++) {
                            ch[h3].acc[j] = ch[h3].acc[j] * keep + w * vv[j];
                        }
                        ch[h3].mass = ch[h3].mass * keep + w;
                    }
                }
            }
        }
        p_from += tiles * 32 * span;                          // the rest takes the per-key loop
    }
    if (LONG == 2 && two && p_from < pos0) {
        // The same order as LONG == 1 with less work a key (3 rows or more): q read as float4,
        // keys in 16-input pieces with the lane tree kept as running partial sums (fewer live
        // registers), the key weights handed to the lanes through threadgroup memory (one load
        // for three heads), value rows loaded four keys ahead.
        threadgroup float4* qr4 = (threadgroup float4*)(qsh + r * 3 * 128);
        threadgroup float4* es = (threadgroup float4*)(esh + r * 32 * 4);
        for (int h3 = 0; h3 < 3; ++h3) {
            qr4[h3 * 32 + lane] = float4(qs[h3][0], qs[h3][1], qs[h3][2], qs[h3][3]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int ncom = (pos0 - 1 - p_from) / span + 1;
        const int tiles = ncom >> 5;
        const size_t kst = size_t(kc_strides[2]);
        const size_t vst2 = size_t(vc_strides[2]) / 4;
        const size_t vstep2 = size_t(span) * vst2;
        for (int tix = 0; tix < tiles; ++tix) {
            const int base = p_from + tix * 32 * span;
            const int pt = base + lane * span;
            const device uint4* kp = (const device uint4*)(kg + size_t(pt) * kst);
            float t01[3], t2[3], sc[3];
            for (int cc = 0; cc < 4; ++cc) {
                float s8[3];
                for (int hh = 0; hh < 2; ++hh) {
                    const uint4 w0 = kp[4 * cc + 2 * hh];
                    const uint4 w1 = kp[4 * cc + 2 * hh + 1];
                    const float kf[16] = {
                        packed_low<T>(w0.x), packed_high<T>(w0.x),
                        packed_low<T>(w0.y), packed_high<T>(w0.y),
                        packed_low<T>(w0.z), packed_high<T>(w0.z),
                        packed_low<T>(w0.w), packed_high<T>(w0.w),
                        packed_low<T>(w1.x), packed_high<T>(w1.x),
                        packed_low<T>(w1.y), packed_high<T>(w1.y),
                        packed_low<T>(w1.z), packed_high<T>(w1.z),
                        packed_low<T>(w1.w), packed_high<T>(w1.w)};
                    for (int h3 = 0; h3 < 3; ++h3) {
                        float part[4];
                        for (int m4 = 0; m4 < 4; ++m4) {
                            const float4 qq = qr4[h3 * 32 + 8 * cc + 4 * hh + m4];
                            float lanepart = 0;
                            lanepart += qq.x * kf[4 * m4 + 0];
                            lanepart += qq.y * kf[4 * m4 + 1];
                            lanepart += qq.z * kf[4 * m4 + 2];
                            lanepart += qq.w * kf[4 * m4 + 3];
                            part[m4] = lanepart;
                        }
                        const float s4 = (part[0] + part[1]) + (part[2] + part[3]);
                        s8[h3] = hh == 0 ? s4 : (s8[h3] + s4);
                    }
                }
                for (int h3 = 0; h3 < 3; ++h3) {
                    if (cc == 0) {
                        t01[h3] = s8[h3];
                    } else if (cc == 1) {
                        t01[h3] = t01[h3] + s8[h3];
                    } else if (cc == 2) {
                        t2[h3] = s8[h3];
                    } else {
                        sc[h3] = t01[h3] + (t2[h3] + s8[h3]);
                    }
                }
            }
            const int dist = P - pt;
            float wt[3], kp3[3];
            bool all_fast = true;
            for (int h3 = 0; h3 < 3; ++h3) {
                float logit = sc[h3];
                logit += dist < 1024 ? static_cast<float>(pr[h3 * 1024 + dist]) : 0.0f;
                const float tile_top = simd_max(logit);
                if (tile_top <= ch[h3].peak) {
                    kp3[h3] = 1.0f;
                    wt[h3] = metal::fast::exp(logit - ch[h3].peak);
                } else {
                    all_fast = false;
                    float run = logit;
                    for (ushort d2 = 1; d2 < 32; d2 <<= 1) {
                        const float other = simd_shuffle_up(run, d2);
                        if (lane >= int(d2)) run = max(run, other);
                    }
                    const float at_key = max(ch[h3].peak, run);
                    float before = simd_shuffle_up(run, ushort(1));
                    before = lane == 0 ? ch[h3].peak : max(ch[h3].peak, before);
                    kp3[h3] = metal::fast::exp(before - at_key);
                    wt[h3] = metal::fast::exp(logit - at_key);
                    ch[h3].peak = simd_shuffle(at_key, ushort(31));
                }
            }
            es[lane] = float4(wt[0], wt[1], wt[2], 0.0f);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const device uint2* vrow = (const device uint2*)(vg + size_t(base) * size_t(vc_strides[2]) + 4 * lane);
            if (all_fast) {
                for (int t0 = 0; t0 < 32; t0 += 4) {
                    uint2 vb[4];
                    for (int u = 0; u < 4; ++u) {
                        vb[u] = vrow[size_t(t0 + u) * vstep2];
                    }
                    for (int u = 0; u < 4; ++u) {
                        const float4 w4 = es[t0 + u];
                        const float vv[4] = {packed_low<T>(vb[u].x), packed_high<T>(vb[u].x),
                                             packed_low<T>(vb[u].y), packed_high<T>(vb[u].y)};
                        ch[0].mass = ch[0].mass + w4.x;
                        ch[1].mass = ch[1].mass + w4.y;
                        ch[2].mass = ch[2].mass + w4.z;
                        for (int j = 0; j < 4; j++) {
                            #pragma clang fp contract(off)
                            const float wv0 = w4.x * vv[j];
                            const float wv1 = w4.y * vv[j];
                            const float wv2 = w4.z * vv[j];
                            ch[0].acc[j] = ch[0].acc[j] + wv0;
                            ch[1].acc[j] = ch[1].acc[j] + wv1;
                            ch[2].acc[j] = ch[2].acc[j] + wv2;
                        }
                    }
                }
            } else {
                for (int t = 0; t < 32; ++t) {
                    const uint2 vb = vrow[size_t(t) * vstep2];
                    const float vv[4] = {packed_low<T>(vb.x), packed_high<T>(vb.x),
                                         packed_low<T>(vb.y), packed_high<T>(vb.y)};
                    const float4 w4 = es[t];
                    const float w3[3] = {w4.x, w4.y, w4.z};
                    for (int h3 = 0; h3 < 3; ++h3) {
                        const float keep = simd_shuffle(kp3[h3], ushort(t));
                        const float w = w3[h3];
                        for (int j = 0; j < 4; j++) {
                            ch[h3].acc[j] = ch[h3].acc[j] * keep + w * vv[j];
                        }
                        ch[h3].mass = ch[h3].mass * keep + w;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        p_from += tiles * 32 * span;
        for (int h3 = 0; h3 < 3; ++h3) {                      // q again for the per-key loop below
            const float4 qq = qr4[h3 * 32 + lane];
            qs[h3][0] = qq.x; qs[h3][1] = qq.y; qs[h3][2] = qq.z; qs[h3][3] = qq.w;
        }
    }
    // Keys of this residue in [first, P], ascending (key p has logical index p - first).
    for (int p = p_from; p <= P; p += span) {
        const device T* kp;
        const device T* vp;
        if (p < pos0) {
            int slot = p;
            if (WINDOW) {
                slot = nw - (pos0 - 1 - p);    // age pos - 1 - p < count <= R
                if (slot < 0) {
                    slot += cap;
                }
            }
            kp = kg + size_t(slot) * kc_strides[2];
            vp = vg + size_t(slot) * vc_strides[2];
        } else {
            kp = krg + size_t(p - pos0) * kr_strides[2];
            vp = vrg + size_t(p - pos0) * vr_strides[2];
        }
        float kv[4], vv[4];
        for (int j = 0; j < 4; ++j) {
            kv[j] = static_cast<float>(kp[4 * lane + j]);
            vv[j] = static_cast<float>(vp[4 * lane + j]);
        }
        const int dist = P - p;
        for (int h3 = 0; h3 < 3; ++h3) {
            const float bias = dist < 1024 ? static_cast<float>(pr[h3 * 1024 + dist]) : 0.0f;
            chain_take(ch[h3], key_logit(qs[h3], kv, bias), vv);
        }
    }
    // RC6's appended zero row (logical index n, virtual position P + 1) carries the sink
    // logit; it is the last key of its chain.
    if (((P + 1 - rho) % span + span) % span == 0) {
        float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int h3 = 0; h3 < 3; ++h3) {
            const float bias = static_cast<float>(sink[r * sink_strides[1] + (3 * g + h3) * sink_strides[2]]);
            chain_take(ch[h3], key_logit(qs[h3], zero, bias), zero);
        }
    }
    for (int h3 = 0; h3 < 3; ++h3) {
        const size_t c = (size_t(r) * 24 + size_t(3 * g + h3)) * BLOCKS + size_t(chain);
        for (int j = 0; j < 4; ++j) {
            // Two-pass partials are stored in the query type, as MLX stores them.
            po[c * 128 + 4 * lane + j] = two ? static_cast<float>(static_cast<T>(ch[h3].acc[j])) : ch[h3].acc[j];
        }
        if (lane == 0) {
            pm[c] = ch[h3].peak;
            ps[c] = ch[h3].mass;
        }
    }

// END _PARTIALS

// MARK: - _MERGE

    const int h = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int pos0 = int(pos[0]);
    const int cnt = int(count[0]);
    int nc = WINDOW ? min(cnt, 1023 - r) : cnt;
    nc = max(nc, 0);
    const int n = nc + r + 1;
    const bool two = (n + 1) >= THRESH;
    const size_t base = (size_t(r) * 24 + size_t(h)) * BLOCKS;
    // Merging one row's chains for one head. Lane l reads chain l (and l + 32, ... on two-pass
    // rows) for the overall peak and mass; simdgroup s sums the value parts of its chains over
    // its lanes' four dimensions; one transposition through threadgroup memory then lets
    // simdgroup s total dimension 4 s + d across the 32 chain groups, in lane order.
    threadgroup float xpose[4 * 32 * 32];      // [d][chain group][simdgroup]
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float mass;
    float rescale = 1.0f;                      // single-pass rows rescale chain `lane` at the total
    if (two) {
        float peak = -FLT_MAX;
        for (int b = 0; b < BLOCKS / 32; ++b) {
            peak = max(peak, pm[base + lane + 32 * b]);
        }
        peak = simd_max(peak);
        mass = 0.0f;
        for (int b = 0; b < BLOCKS / 32; ++b) {
            mass += metal::fast::exp(pm[base + lane + 32 * b] - peak) * ps[base + lane + 32 * b];
        }
        mass = simd_sum(mass);
        for (int b = 0; b < BLOCKS / 32; ++b) {
            const size_t c = base + sg + 32 * b;
            const float keep = metal::fast::exp(pm[c] - peak);
            for (int d = 0; d < 4; ++d) {
                part[d] += keep * po[c * 128 + 4 * lane + d];
            }
        }
    } else {
        for (int d = 0; d < 4; ++d) {
            part[d] = po[(base + sg) * 128 + 4 * lane + d];
        }
        const float own = pm[base + lane];
        rescale = metal::fast::exp(own - simd_max(own));
        mass = simd_sum(ps[base + lane] * rescale);
    }
    for (int d = 0; d < 4; ++d) {
        xpose[(d * 32 + lane) * 32 + sg] = part[d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int d = 0; d < 4; ++d) {
        const float mine = xpose[(d * 32 + sg) * 32 + lane];
        const float total = two ? simd_sum(mine) : simd_sum(mine * rescale);
        part[d] = mass == 0 ? total : (total / mass);
    }
    if (lane == 0) {
        for (int i = 0; i < 4; ++i) {
            const size_t at = size_t(r) * 3072 + size_t(h) * 128 + size_t(4 * sg + i);
            // The attention result in the query type, then the gate as RC6 rounds it:
            // MLX's precise sigmoid of the float32 logit, a float32 product, one cast.
            const float hv = static_cast<float>(static_cast<T>(part[i]));
            const float x = static_cast<float>(
                gate[r * gate_strides[1] + (h * 128 + 4 * sg + i) * gate_strides[2]]);
            const float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            const float gv = (x < 0) ? y : 1 - y;
            hg[at] = static_cast<T>(hv * gv);
        }
    }

// END _MERGE

// MARK: - _WINDOW_ONE

    // One threadgroup per (row, HPT heads): all of the row's chains for those heads (MLX's
    // block split), taken in registers, then merged in threadgroup memory, then RC6's gate.
    const int hgrp = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int sg = int(simdgroup_index_in_threadgroup);       // 32 simdgroups
    const int lane = int(thread_index_in_simdgroup);
    const int g = HPT == 3 ? hgrp : hgrp / 3;                 // key/value head
    const int h0 = HPT == 3 ? 3 * hgrp : hgrp;                // first query head
    const int cap = int(kc_shape[2]);
    const int pos0 = int(pos[0]);
    const int cnt = int(count[0]);
    const int nw = int(newest[0]);
    const int P = pos0 + r;
    int nc = min(cnt, 1023 - r);
    nc = max(nc, 0);
    const int n = nc + r + 1;
    const bool two = (n + 1) >= THRESH;
    const int span = two ? BLOCKS : 32;
    const int kps = two ? BLOCKS / 32 : 1;                    // chains of this simdgroup
    const int first = pos0 - nc;
    const float scale = as_type<float>(uint(SCALE));

    constexpr int KMAX = BLOCKS / 32;                         // chains a simdgroup at most
    float qs[HPT][4];
    Chain ch[HPT][KMAX];
    for (int j = 0; j < HPT; ++j) {
        for (int i = 0; i < 4; ++i) {
            qs[j][i] = static_cast<float>(scale) * static_cast<float>(
                q[r * q_strides[1] + (h0 + j) * q_strides[2] + 4 * lane + i]);
        }
        for (int k = 0; k < KMAX; ++k) {
            chain_open(ch[j][k]);
        }
    }
    const device T* kg = kc + size_t(g) * kc_strides[1];
    const device T* vg = vc + size_t(g) * vc_strides[1];
    const device T* krg = kr + size_t(g) * kr_strides[1];
    const device T* vrg = vr + size_t(g) * vr_strides[1];
    const device T* pr = prof + (size_t(r) * 24 + size_t(h0)) * 1024;
    // Keys of logical index i = sg + 32 m, i.e. chains sg, sg + 32, ... in turn.
    for (int i = sg; i < n; i += 32) {
        const int k = two ? (i / 32) % kps : 0;
        const int p = first + i;
        const device T* kp;
        const device T* vp;
        if (p < pos0) {
            int slot = nw - (pos0 - 1 - p);
            if (slot < 0) slot += cap;
            kp = kg + size_t(slot) * kc_strides[2];
            vp = vg + size_t(slot) * vc_strides[2];
        } else {
            kp = krg + size_t(p - pos0) * kr_strides[2];
            vp = vrg + size_t(p - pos0) * vr_strides[2];
        }
        float kv[4], vv[4];
        for (int t = 0; t < 4; ++t) {
            kv[t] = static_cast<float>(kp[4 * lane + t]);
            vv[t] = static_cast<float>(vp[4 * lane + t]);
        }
        const int dist = P - p;                               // < 1024 on a window visit
        for (int j = 0; j < HPT; ++j) {
            const float logit = key_logit(qs[j], kv, static_cast<float>(pr[j * 1024 + dist]));
            for (int kk = 0; kk < KMAX; ++kk) {
                if (kk == k) {
                    chain_take(ch[j][kk], logit, vv);
                }
            }
        }
    }
    // RC6's appended zero row: logical index n, last in its chain.
    if ((n % 32) == sg) {
        const int k = two ? (n / 32) % kps : 0;
        float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int j = 0; j < HPT; ++j) {
            const float bias = static_cast<float>(sink[r * sink_strides[1] + (h0 + j) * sink_strides[2]]);
            const float logit = key_logit(qs[j], zero, bias);
            for (int kk = 0; kk < KMAX; ++kk) {
                if (kk == k) {
                    chain_take(ch[j][kk], logit, zero);
                }
            }
        }
    }
    // Each chain's peak and mass, by chain index (chain sg + 32 k sits in simdgroup sg, slot k).
    threadgroup float peaks[HPT][128];
    threadgroup float masses[HPT][128];
    threadgroup float xpose[4 * 32 * 32];      // [d][chain group][simdgroup]
    if (lane == 0) {
        for (int j = 0; j < HPT; ++j) {
            for (int k = 0; k < kps; ++k) {
                peaks[j][sg + 32 * k] = ch[j][k].peak;
                masses[j][sg + 32 * k] = ch[j][k].mass;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < HPT; ++j) {
        // The same merge as the two-launch route's second launch, reading the chains from
        // registers and threadgroup memory instead of the stored partials.
        float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float mass;
        float rescale = 1.0f;
        if (two) {
            float peak = -FLT_MAX;
            for (int b = 0; b < BLOCKS / 32; ++b) {
                peak = max(peak, peaks[j][lane + 32 * b]);
            }
            peak = simd_max(peak);
            mass = 0;
            for (int b = 0; b < BLOCKS / 32; ++b) {
                mass += metal::fast::exp(peaks[j][lane + 32 * b] - peak) * masses[j][lane + 32 * b];
            }
            mass = simd_sum(mass);
            for (int b = 0; b < BLOCKS / 32; ++b) {
                const float keep = metal::fast::exp(peaks[j][sg + 32 * b] - peak);
                for (int d = 0; d < 4; ++d) {
                    // The two-launch route stores each chain's value part in the query type.
                    part[d] += keep * static_cast<float>(static_cast<T>(ch[j][b].acc[d]));
                }
            }
        } else {
            for (int d = 0; d < 4; ++d) {
                part[d] = ch[j][0].acc[d];
            }
            const float own = peaks[j][lane];
            rescale = metal::fast::exp(own - simd_max(own));
            mass = simd_sum(masses[j][lane] * rescale);
        }
        for (int d = 0; d < 4; ++d) {
            xpose[(d * 32 + lane) * 32 + sg] = part[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int d = 0; d < 4; ++d) {
            const float mine = xpose[(d * 32 + sg) * 32 + lane];
            const float total = two ? simd_sum(mine) : simd_sum(mine * rescale);
            part[d] = mass == 0 ? total : (total / mass);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            for (int i = 0; i < 4; ++i) {
                const int d = 4 * sg + i;
                const size_t at = size_t(r) * 3072 + size_t(h0 + j) * 128 + size_t(d);
                const float hv = static_cast<float>(static_cast<T>(part[i]));
                const float x = static_cast<float>(gate[r * gate_strides[1] + ((h0 + j) * 128 + d) * gate_strides[2]]);
                const float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
                const float gv = (x < 0) ? y : 1 - y;
                hg[at] = static_cast<T>(hv * gv);
            }
        }
    }

// END _WINDOW_ONE

// MARK: - _attend_atomic_source.merge_tail

    // ---- Single-pass atomic-counter merge (Class A bit-identical to _MERGE) ----
    // Flush every lane's po/pm/ps stores to device scope, synchronize all 32 lanes,
    // then fence before lane 0 increments the completion counter.
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
    simdgroup_barrier(mem_flags::mem_device);
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
    const uint cnt_idx = uint(r) * 8u + uint(g);
    const uint sentinel_idx = uint(ROWS) * 8u;
    uint is_last = 0u;
    if (lane == 0) {
        const uint zero_guard = done_seed[sentinel_idx];
        const uint prev = atomic_fetch_add_explicit(&done[cnt_idx], 1u, memory_order_relaxed);
        is_last = (prev == uint(span - 1) + zero_guard) ? 1u : 0u;
#if defined(__HAVE_ATOMIC_FENCE__)
        if (is_last != 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
#endif
    }
    is_last = simd_broadcast_first(is_last);
    if (is_last == 0u) {
        return;
    }
    simdgroup_barrier(mem_flags::mem_device);
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif

    constexpr int B32 = BLOCKS / 32;
    for (int h3 = 0; h3 < 3; ++h3) {
        const int h = 3 * g + h3;
        const size_t base = (size_t(r) * 24 + size_t(h)) * size_t(BLOCKS);
        float mass = 0.0f;
        float rescale = 1.0f;
        float keeps[B32];
        if (two) {
            float peak = -FLT_MAX;
            for (int b = 0; b < B32; ++b) {
                peak = max(peak, pm[base + size_t(lane + 32 * b)]);
            }
            peak = simd_max(peak);
            for (int b = 0; b < B32; ++b) {
                const float kp = metal::fast::exp(pm[base + size_t(lane + 32 * b)] - peak);
                keeps[b] = kp;
                mass += kp * ps[base + size_t(lane + 32 * b)];
            }
            mass = simd_sum(mass);
        } else {
            const float own = pm[base + size_t(lane)];
            rescale = metal::fast::exp(own - simd_max(own));
            mass = simd_sum(ps[base + size_t(lane)] * rescale);
        }
        // Reduce 128 head dimensions in 4 SIMD blocks of 32 dims; each lane writes 1 dim/block.
        for (int dblk = 0; dblk < 4; ++dblk) {
            const int d0 = dblk * 32;
            float my_val = 0.0f;
            for (int k4 = 0; k4 < 32; k4 += 4) {
                float p4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (two) {
                    for (int b = 0; b < B32; ++b) {
                        const size_t c = base + size_t(lane + 32 * b);
                        const float kp = keeps[b];
                        const float4 v = *(const device float4*)(po + c * 128u + size_t(d0 + k4));
                        p4[0] += kp * v.x;
                        p4[1] += kp * v.y;
                        p4[2] += kp * v.z;
                        p4[3] += kp * v.w;
                    }
                    for (int i = 0; i < 4; ++i) {
                        const float total = simd_sum(p4[i]);
                        if (lane == k4 + i) {
                            my_val = mass == 0.0f ? total : (total / mass);
                        }
                    }
                } else {
                    const size_t c = base + size_t(lane);
                    const float4 v = *(const device float4*)(po + c * 128u + size_t(d0 + k4));
                    p4[0] = v.x; p4[1] = v.y; p4[2] = v.z; p4[3] = v.w;
                    for (int i = 0; i < 4; ++i) {
                        const float total = simd_sum(p4[i] * rescale);
                        if (lane == k4 + i) {
                            my_val = mass == 0.0f ? total : (total / mass);
                        }
                    }
                }
            }
            const int dim = d0 + lane;
            const size_t at = size_t(r) * 3072u + size_t(h) * 128u + size_t(dim);
            const float hv = static_cast<float>(static_cast<T>(my_val));
            const float gx = static_cast<float>(
                gate[size_t(r) * size_t(meta[7].strides[1]) + size_t(h * 128 + dim) * size_t(meta[7].strides[2])]);
            const float gy = 1.0f / (1.0f + metal::precise::exp(metal::abs(gx)));
            const float gv = (gx < 0.0f) ? gy : (1.0f - gy);
            hg[at] = static_cast<T>(hv * gv);
        }
    }
    if (lane == 0) {
        atomic_store_explicit(&done[cnt_idx], 0u, memory_order_relaxed);
    }

// END _attend_atomic_source.merge_tail

// MARK: - _HEADER_C
#include <metal_simdgroup_matrix>
inline void unpack_8(const device bfloat16_t* /*tag*/, uint4 w, threadgroup float* dst) {
    dst[0] = as_type<float>(w.x << 16); dst[1] = as_type<float>(w.x & 0xffff0000u);
    dst[2] = as_type<float>(w.y << 16); dst[3] = as_type<float>(w.y & 0xffff0000u);
    dst[4] = as_type<float>(w.z << 16); dst[5] = as_type<float>(w.z & 0xffff0000u);
    dst[6] = as_type<float>(w.w << 16); dst[7] = as_type<float>(w.w & 0xffff0000u);
}
inline void unpack_8(const device half* /*tag*/, uint4 w, threadgroup float* dst) {
    const float2 h0 = float2(as_type<half2>(w.x)), h1 = float2(as_type<half2>(w.y));
    const float2 h2 = float2(as_type<half2>(w.z)), h3 = float2(as_type<half2>(w.w));
    dst[0] = h0.x; dst[1] = h0.y; dst[2] = h1.x; dst[3] = h1.y;
    dst[4] = h2.x; dst[5] = h2.y; dst[6] = h3.x; dst[7] = h3.y;
}

// END _HEADER_C

// MARK: - _PARTIALS_C

    const int c = int(threadgroup_position_in_grid.x);     // chunk of CHUNK positions
    const int g = int(threadgroup_position_in_grid.y);     // key/value head
    const int sgi = int(simdgroup_index_in_threadgroup);
    const int qb = QB * int(threadgroup_position_in_grid.z) + sgi;   // block of 8 query vectors
    const int lane = int(thread_index_in_simdgroup);
    const int tid = int(thread_index_in_threadgroup);
    const int nthreads = 32 * QB;
    const int rows = int(q_shape[1]);
    const int nq = 3 * rows;
    const int pos0 = int(pos[0]);
    const int cnt = int(count[0]);
    const int nw = int(newest[0]);
    const int cap = int(kc_shape[2]);
    const int last = pos0 + rows - 1;
    const int lo_pos = c * CHUNK;
    if (lo_pos > last) {
        return;                                // the whole threadgroup leaves together
    }
    const int hi_pos = min(lo_pos + CHUNK - 1, last);
    const int lo_any = WINDOW ? pos0 - max(min(cnt, 1023), 0) : 0;
    const float scale = as_type<float>(uint(SCALE));
    const bool block_live = 8 * qb < nq;       // padding simdgroups still join the barriers

    threadgroup float ks[8 * 128];             // the tile's keys, shared by the query blocks
    threadgroup float vs[8 * 128];             // the tile's values
    threadgroup float tile_all[QB][64];
    threadgroup float prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup float* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    // Softmax lanes: query (lane / 4) of the block, keys 2 * (lane % 4) and the next.
    const int qi = lane / 4, kp2 = 2 * (lane % 4);
    const int qq = 8 * qb + qi;
    const bool live = block_live && qq < nq;
    const int qrow = qq / 3, qhead = 3 * g + qq % 3;
    int first_q = 0, last_q = -1;
    if (live) {
        int nc = WINDOW ? min(cnt, 1023 - qrow) : cnt;
        nc = max(nc, 0);
        first_q = pos0 - nc;
        last_q = pos0 + qrow;
    }
    const device T* pr = prof + (size_t(min(qrow, rows - 1)) * 24 + size_t(qhead)) * 1024;
    float m_run = -INFINITY, l_run = 0.0f;

    // Q^T blocks (dims x queries), scaled as MLX scales the query; staged through ks.
    simdgroup_float8x8 qt[16];
    for (int s2 = 0; s2 < QB; ++s2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = tid; i < 8 * 128; i += nthreads) {
            const int qi2 = i / 128, d = i % 128;
            const int q2 = 8 * (QB * int(threadgroup_position_in_grid.z) + s2) + qi2;
            ks[i] = q2 < nq ? scale * static_cast<float>(
                q[(q2 / 3) * q_strides[1] + (3 * g + q2 % 3) * q_strides[2] + d]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s2 == sgi) {
            for (int b = 0; b < 16; ++b) {
                simdgroup_load(qt[b], ks + 8 * b, 128, ulong2(0, 0), true);
            }
        }
    }
    simdgroup_float8x8 acc_o[16];
    for (int b = 0; b < 16; ++b) {
        acc_o[b] = simdgroup_float8x8(0.0f);
    }
    const device T* kg = kc + size_t(g) * kc_strides[1];
    const device T* vg = vc + size_t(g) * vc_strides[1];
    const device T* krg = kr + size_t(g) * kr_strides[1];
    const device T* vrg = vr + size_t(g) * vr_strides[1];

    // A tile is 256 sixteen-byte pieces (8 keys x 16 of keys, then of values), spread over
    // the threadgroup; each thread keeps its next pieces in flight while the tile computes.
    constexpr int PIECES = 256;
    constexpr int PER = (PIECES + 32 * QB - 1) / (32 * QB);
    uint4 pre[PER];
    #define FETCH(T0)                                                                     \
    for (int u = 0; u < PER; ++u) {                                                       \
        const int piece = tid + u * nthreads;                                             \
        pre[u] = uint4(0);                                                                \
        if (piece < PIECES) {                                                             \
            const int is_v = piece >> 7, key = (piece >> 4) & 7, part = piece & 15;       \
            const int p = (T0) + key;                                                     \
            if (p <= last && p >= lo_any && p >= 0) {                                     \
                const device T* src;                                                      \
                if (p < pos0) {                                                           \
                    int slot = p;                                                         \
                    if (WINDOW) { slot = nw - (pos0 - 1 - p); if (slot < 0) slot += cap; } \
                    src = (is_v ? vg : kg) + size_t(slot) * (is_v ? vc_strides[2] : kc_strides[2]); \
                } else {                                                                  \
                    src = (is_v ? vrg : krg) + size_t(p - pos0) * (is_v ? vr_strides[2] : kr_strides[2]); \
                }                                                                         \
                pre[u] = *(const device uint4*)(src + 8 * part);                          \
            }                                                                             \
        }                                                                                 \
    }

    FETCH(lo_pos)
    for (int t0 = lo_pos; t0 <= hi_pos; t0 += 8) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int u = 0; u < PER; ++u) {
            const int piece = tid + u * nthreads;
            if (piece < PIECES) {
                const int is_v = piece >> 7, key = (piece >> 4) & 7, part = piece & 15;
                threadgroup float* dst = (is_v ? vs : ks) + key * 128 + 8 * part;
                const uint4 w = pre[u];
                unpack_8((const device T*)nullptr, w, dst);
            }
        }
        if (t0 + 8 <= hi_pos) {
            FETCH(t0 + 8)                     // next tile in flight while this one computes
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!block_live) {
            continue;
        }
        // Scores S^T (8 keys x 8 queries) on the matrix units, 16 blocks of 8 dims in order.
        simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
        for (int b = 0; b < 16; ++b) {
            simdgroup_float8x8 kb;
            simdgroup_load(kb, ks + 8 * b, 128);
            simdgroup_multiply_accumulate(s_t, kb, qt[b], s_t);
        }
        simdgroup_store(s_t, tl, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Tile softmax: 4 lanes a query, 2 keys a lane, lanes combined pairwise (xor 1, 2).
        float e0 = -INFINITY, e1 = -INFINITY;
        {
            const int p0 = t0 + kp2, p1 = p0 + 1;
            if (live && p0 >= first_q && p0 <= last_q) {
                const int dist = last_q - p0;
                e0 = tl[kp2 * 8 + qi] + (dist < 1024 ? static_cast<float>(pr[dist]) : 0.0f);
            }
            if (live && p1 >= first_q && p1 <= last_q) {
                const int dist = last_q - p1;
                e1 = tl[(kp2 + 1) * 8 + qi] + (dist < 1024 ? static_cast<float>(pr[dist]) : 0.0f);
            }
        }
        float tile_max = max(e0, e1);
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
        const float m_new = max(m_run, tile_max);
        const float alpha = m_new == -INFINITY ? 1.0f : metal::fast::exp(m_run - m_new);
        e0 = e0 == -INFINITY ? 0.0f : metal::fast::exp(e0 - m_new);
        e1 = e1 == -INFINITY ? 0.0f : metal::fast::exp(e1 - m_new);
        float part_sum = e0 + e1;
        part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(1));
        part_sum = part_sum + simd_shuffle_xor(part_sum, ushort(2));
        l_run = l_run * alpha + part_sum;
        m_run = m_new;
        pt[qi * 8 + kp2] = e0;                 // P (queries x keys), row-major
        pt[qi * 8 + kp2 + 1] = e1;
        fc[qi * 8 + kp2] = alpha;              // constant rows: the accumulator's own layout
        fc[qi * 8 + kp2 + 1] = alpha;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 p8, f8;
        simdgroup_load(p8, pt, 8);
        simdgroup_load(f8, fc, 8);
        // O = O * alpha + P . V on the matrix units, 16 blocks of 8 dims.
        for (int b = 0; b < 16; ++b) {
            simdgroup_float8x8 vb;
            simdgroup_load(vb, vs + 8 * b, 128);
            acc_o[b].thread_elements()[0] *= f8.thread_elements()[0];
            acc_o[b].thread_elements()[1] *= f8.thread_elements()[1];
            simdgroup_multiply_accumulate(acc_o[b], p8, vb, acc_o[b]);
        }
    }
    #undef FETCH
    if (!block_live) {
        return;
    }
    // Partials, layout [chunk][key/value head][query of the head][dim]: the block's 8 query
    // rows are contiguous, so each output block is one strided store to device memory.
    const int nqpad = 8 * ((nq + 7) / 8);
    const size_t row0 = (size_t(c) * 8 + size_t(g)) * size_t(nqpad) + size_t(8 * qb);
    for (int b = 0; b < 16; ++b) {
        simdgroup_store(acc_o[b], po + row0 * 128 + 8 * b, 128);
    }
    if (live && (lane % 4) == 0) {
        pm[row0 + qi] = m_run;
        pl[row0 + qi] = l_run;
    }

// END _PARTIALS_C

// MARK: - _MERGE_C

    const int h = int(threadgroup_position_in_grid.x);
    const int r = int(threadgroup_position_in_grid.y);
    const int d = int(thread_position_in_threadgroup.x);   // 128 threads: one dim each
    const int rows = int(gate_shape[1]);
    const int nqpad = 8 * ((3 * rows + 7) / 8);
    const int g = h / 3;
    const int q2 = 3 * r + h % 3;
    const int pos0 = int(pos[0]);
    const int cnt = int(count[0]);
    int nc = WINDOW ? min(cnt, 1023 - r) : cnt;
    nc = max(nc, 0);
    const int first = pos0 - nc;
    const int P = pos0 + r;
    const int c_lo = first / CHUNK, c_hi = P / CHUNK;
    const float sink_logit = static_cast<float>(sink[r * sink_strides[1] + h * sink_strides[2]]);
    float big = sink_logit;
    for (int c = c_lo; c <= c_hi; ++c) {
        big = max(big, pm[(size_t(c) * 8 + size_t(g)) * size_t(nqpad) + size_t(q2)]);
    }
    float denom = 0.0f, acc = 0.0f;
    for (int c = c_lo; c <= c_hi; ++c) {
        const size_t at = (size_t(c) * 8 + size_t(g)) * size_t(nqpad) + size_t(q2);
        const float mc = pm[at];
        const float w = mc == -INFINITY ? 0.0f : metal::fast::exp(mc - big);
        denom = metal::fma(pl[at], w, denom);
        acc = metal::fma(po[at * 128 + d], w, acc);
    }
    denom += metal::fast::exp(sink_logit - big);   // the sink: mass, no value
    const float hv = static_cast<float>(static_cast<T>(acc / denom));
    const size_t at = size_t(r) * 3072 + size_t(h) * 128 + size_t(d);
    const float x = static_cast<float>(gate[r * gate_strides[1] + (h * 128 + d) * gate_strides[2]]);
    const float y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    const float gv = (x < 0) ? y : 1 - y;
    hg[at] = static_cast<T>(hv * gv);

// END _MERGE_C
