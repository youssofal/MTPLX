// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nucleus.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _COMMON

inline float nk_key(float x, float cap) {
    if (cap > 0.0f) x = metal::precise::tanh(x / cap) * cap;
    return x;
}
// Order-preserving bits of a float32 (larger float, larger key; -inf below every finite value;
// -0 and +0 one key, as they are one probability on the host).
inline uint nk_order(float x) {
    uint b = as_type<uint>(x);
    if (b == 0x80000000u) b = 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
inline float nk_unorder(uint o) {
    return as_type<float>((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}
template <typename P>
inline float nk_row_max(P part, uint row, uint C) {
    float m = -INFINITY;
    for (uint c = 0; c < C; ++c) m = metal::max(m, part[2 * (row * C + c)]);
    return m;
}
template <typename P>
inline bool nk_underflow_tail(P part, uint row, uint C, float xm, float scale) {
    float low = INFINITY;
    for (uint c = 0; c < C; ++c) low = metal::min(low, part[2 * (row * C + c) + 1]);
    return (xm - low) * scale > 680.0f;
}
inline uint nk_bin(float d) {
    return (d < float(BINS) / float(BINS_PER_NAT)) ? uint(d * float(BINS_PER_NAT)) : uint(BINS - 1);
}
// The float32 estimate of an entry's mass at distance d >= 0 below the row's largest score (2^40 per unit).
inline ulong nk_mass(float d) {
    return (d < 40.0f) ? ulong(metal::precise::exp(-d) * 0x1p40f) : 0ul;
}
// Float-float arithmetic: an unevaluated sum (hi, lo), IEEE float32 (the kernels' math mode is safe).
inline float2 nk_two_sum(float a, float b) {
    float s = a + b;
    float bb = s - a;
    return float2(s, (a - (s - bb)) + (b - bb));
}
inline float2 nk_fast_two_sum(float a, float b) {
    float s = a + b;
    return float2(s, b - (s - a));
}
inline float2 nk_ff_mul(float2 a, float2 b) {
    float p = a.x * b.x;
    float e = metal::fma(a.x, b.x, -p);
    e = metal::fma(a.x, b.y, e);
    e = metal::fma(a.y, b.x, e);
    return nk_fast_two_sum(p, e);
}
inline uint nk_clz64(ulong x) {
    uint h = uint(x >> 32);
    return h ? metal::clz(h) : 32u + metal::clz(uint(x));
}
inline float2 nk_etab(const device float* etab, uint i) {
    return float2(etab[2 * i], etab[2 * i + 1]);
}
// The exact mass of an entry: exp(-(xm - x) / T) to about 2^-44 of its value; entries MASS_NATS or more below the maximum weigh 0.
// d = n/256 + f with exp(-n/256) = exp(-floor(n/256)) exp(-(n mod 256)/256) from a float-float table
// and exp(-f), |f| < 2^-8, by its series to f^4 (the next term is under 2^-47).
inline float2 nk_exact_mass(float xm, float x, float ih, float il, const device float* etab) {
    float2 diff = nk_two_sum(xm, -x);
    float2 d = nk_ff_mul(diff, float2(ih, il));
    if (!(d.x < MASS_NATS)) return float2(0.0f);
    uint n = uint(metal::max(d.x, 0.0f) * 256.0f);
    float fh = d.x - float(n) * 0.00390625f;
    float2 g = nk_two_sum(fh, d.y);
    float2 one = nk_two_sum(1.0f, -g.x);
    one.y -= g.y;
    float f2h = g.x * g.x;
    float f2l = metal::fma(g.x, g.x, -f2h) + 2.0f * g.x * g.y;
    float delta = g.x * (g.x * (1.0f / 12.0f) - (1.0f / 3.0f));
    float ph = 0.5f * f2h;
    float pl = metal::fma(ph, delta, 0.5f * f2l);
    float2 q = nk_two_sum(one.x, ph);
    q.y += one.y + pl;
    float2 e = nk_ff_mul(nk_etab(etab, n >> 8), nk_etab(etab, 44u + (n & 255u)));
    return nk_ff_mul(e, q);
}
// Sum the eight masses a lane reads before conversion. Rounding every small
// token to an integer here would discard much of its relative precision.
inline float2 nk_add_mass(float2 a, float2 b) {
    float2 s = nk_two_sum(a.x, b.x);
    return nk_fast_two_sum(s.x, (a.y + b.y) + s.y);
}
inline ulong nk_units(float2 mass) {
    // Unsigned high limb: eight maximum masses in a lane total exactly 2^63.
    return ulong(mass.x * 0x1p60f) + ulong(long(mass.y * 0x1p60f));
}

// END _COMMON

// MARK: - _XMAX

    uint row = threadgroup_position_in_grid.y;
    uint chunk = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = sizes[0];
    uint C = sizes[1];
    float cap = params[2 * row + 1];
    float m = -INFINITY, low = INFINITY;
    for (uint e = 0; e < PER_THREAD; ++e) {
        uint j = chunk * (THREADS * PER_THREAD) + e * THREADS + tid;
        if (j < V) {
            float x = nk_key(float(scores[row * V + j]), cap);
            if (STORE_CAP) capped[row * V + j] = x;
            if (x > m) m = x;
            if (metal::isfinite(x)) low = metal::min(low, x);
        }
    }
    m = simd_max(m);
    low = simd_min(low);
    threadgroup float2 part[THREADS / 32];
    if (lane == 0) part[sg] = float2(m, low);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 t = part[0];
        for (uint g = 1; g < THREADS / 32; ++g) {
            t.x = metal::max(t.x, part[g].x);
            t.y = metal::min(t.y, part[g].y);
        }
        xmax[2 * (row * C + chunk)] = t.x;
        xmax[2 * (row * C + chunk) + 1] = t.y;
    }

// END _XMAX

// MARK: - _BINS

    uint row = threadgroup_position_in_grid.y;
    uint chunk = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint V = sizes[0];
    uint C = sizes[1];
    float scale = params[2 * row];
    float cap = PRE_CAPPED ? 0.0f : params[2 * row + 1];
    threadgroup atomic_uint h_cnt[BINS];
    threadgroup atomic_uint h_hi[BINS];
    threadgroup atomic_uint h_lo[BINS];
    threadgroup float xms;
    for (uint b = tid; b < BINS; b += THREADS) {
        atomic_store_explicit(&h_cnt[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&h_hi[b], 0u, memory_order_relaxed);
        atomic_store_explicit(&h_lo[b], 0u, memory_order_relaxed);
    }
    if (tid == 0) xms = nk_row_max(xmax, row, C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float xm = xms;
    for (uint e = 0; e < PER_THREAD; ++e) {
        uint j = chunk * (THREADS * PER_THREAD) + e * THREADS + tid;
        if (j >= V) break;
        float x = nk_key(float(scores[row * V + j]), cap);
        float d = (xm - x) * scale;                  // >= 0; +inf for a -inf entry
        uint b = nk_bin(d);
        atomic_fetch_add_explicit(&h_cnt[b], 1u, memory_order_relaxed);
        if (!words[2]) continue;       // a pure top-k cut needs counts alone
        ulong f = nk_mass(d);
        uint hi = uint(f >> 20), lo = uint(f & 0xFFFFFul);
        if (hi) atomic_fetch_add_explicit(&h_hi[b], hi, memory_order_relaxed);
        if (lo) atomic_fetch_add_explicit(&h_lo[b], lo, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < BINS; b += THREADS) {
        uint o = ((row * C + chunk) * BINS + b) * 3;
        hist[o + 0] = atomic_load_explicit(&h_cnt[b], memory_order_relaxed);
        hist[o + 1] = atomic_load_explicit(&h_hi[b], memory_order_relaxed);
        hist[o + 2] = atomic_load_explicit(&h_lo[b], memory_order_relaxed);
    }

// END _BINS

// MARK: - _CUT

    uint row = threadgroup_position_in_grid.x;
    uint b = thread_position_in_threadgroup.x;
    uint V = sizes[0];
    uint C = sizes[1];
    threadgroup ulong cnt[BINS];
    threadgroup ulong mass[BINS];
    threadgroup uint cut_lo;
    threadgroup uint cut_hi;
    threadgroup uint cut_do;
    ulong c = 0, mh = 0, ml = 0;
    for (uint k = 0; k < C; ++k) {
        uint o = ((row * C + k) * BINS + b) * 3;
        c += ulong(hist[o]);
        mh += ulong(hist[o + 1]);
        ml += ulong(hist[o + 2]);
    }
    cnt[b] = c;
    mass[b] = (mh << 20) + ml;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b == 0) {
        ulong total = 0;
        for (uint i = 0; i < BINS; ++i) total += mass[i];
        uint p_on = words[2];
        ulong pf = ulong(words[1]);                 // top_p as a 32-bit fraction (floor)
        ulong target = (total >> 32) * pf + (((total & 0xFFFFFFFFul) * pf) >> 32);
        ulong bnd = (total >> COARSE_SHIFT) + ulong(V) + 2ul;
        uint k = words[3];
        ulong keff = (k > 0u && k < V) ? ulong(k) : ulong(V);
        uint o = row * 16;
        bool none = (p_on == 0u) && keff == ulong(V);
        uint bk = BINS - 1;                         // the bin of the keff-th entry
        ulong run = 0;
        for (uint i = 0; i < BINS; ++i) { run += cnt[i]; if (run >= keff) { bk = i; break; } }
        uint lo = bk, hi = bk;
        if (p_on) {
            // b1: the first bin whose end reaches target - bound (no earlier entry can be dropped);
            // b2: the last bin whose start is below target + bound (every later entry is dropped)
            uint b1 = BINS - 1, b2 = 0;
            bool found = false;
            ulong before = 0;
            for (uint i = 0; i < BINS; ++i) {
                ulong after = before + mass[i];
                if (!found && after + bnd >= target) { b1 = i; found = true; }
                if (before < target + bnd) b2 = i;
                before = after;
            }
            if (b2 < b1) b2 = b1;
            if (bk < b1) { lo = bk; hi = bk; }
            else { lo = b1; hi = metal::min(b2, bk); }
        }
        ulong above_n = 0, above_m = 0;
        for (uint i = 0; i < lo; ++i) { above_n += cnt[i]; above_m += mass[i]; }
        ulong cands = 0;
        for (uint i = lo; i <= hi; ++i) cands += cnt[i];
        cut[o + 0] = lo;
        cut[o + 1] = hi;
        cut[o + 2] = uint(above_n);
        cut[o + 3] = uint(metal::min(cands, ulong(0xFFFFFFFFu)));
        cut[o + 4] = uint(above_m & 0xFFFFFFFFul);
        cut[o + 5] = uint(above_m >> 32);
        cut[o + 6] = uint(total & 0xFFFFFFFFul);
        cut[o + 7] = uint(total >> 32);
        cut[o + 8] = uint(target & 0xFFFFFFFFul);
        cut[o + 9] = uint(target >> 32);
        cut[o + 10] = uint(bnd & 0xFFFFFFFFul);
        cut[o + 11] = uint(bnd >> 32);
        cut[o + 12] = uint(keff);
        cut[o + 13] = (!none && (cands > ulong(CAP) || cands == 0ul)) ? 3u : 0u;
        cut[o + 14] = none ? 1u : 0u;
        cut[o + 15] = p_on;
        cut_lo = lo;
        cut_hi = hi;
        cut_do = (!none && cands <= ulong(CAP) && cands > 0ul) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (cut_do != 0u) {
        uint lo_v = cut_lo, hi_v = cut_hi;
        for (uint k = b; k < C; k += BINS) {
            uint s = 0u;
            for (uint bin = lo_v; bin <= hi_v; ++bin) {
                s += hist[((row * C + k) * BINS + bin) * 3];
            }
            chunk_off[row * C + k] = s;
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (b == 0) {
            uint acc = 0u;
            for (uint k = 0; k < C; ++k) {
                uint v = chunk_off[row * C + k];
                chunk_off[row * C + k] = acc;
                acc += v;
            }
        }
    } else {
        for (uint k = b; k < C; k += BINS) {
            chunk_off[row * C + k] = 0u;
        }
    }

// END _CUT

// MARK: - _GATHER

    uint row = threadgroup_position_in_grid.y;
    uint chunk = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = sizes[0];
    uint C = sizes[1];
    uint o = row * 16;
    bool gather = cut[o + 13] == 0u && cut[o + 14] == 0u;
    bool exact = gather && cut[o + 15] != 0u;
    uint lo = cut[o + 0], hi = cut[o + 1];
    float scale = params[2 * row];
    float cap = PRE_CAPPED ? 0.0f : params[2 * row + 1];
    float ih = as_type<float>(words[6]), il = as_type<float>(words[7]);
    threadgroup float xms;
    threadgroup atomic_uint local_cnt;
    threadgroup uint part[6 * (THREADS / 32)];
    if (tid == 0) {
        xms = nk_row_max(xmax, row, C);
        atomic_store_explicit(&local_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float xm = xms;
    uint base = gather ? chunk_off[row * C + chunk] : 0u;
    float2 all_mass = float2(0.0f), above_mass = float2(0.0f);
    if (gather) {
        for (uint e = 0; e < PER_THREAD; ++e) {
            uint j = chunk * (THREADS * PER_THREAD) + e * THREADS + tid;
            if (j >= V) break;
            float x = nk_key(float(scores[row * V + j]), cap);
            uint b = nk_bin((xm - x) * scale);
            if (b >= lo && b <= hi) {
                uint slot = base + atomic_fetch_add_explicit(&local_cnt, 1u, memory_order_relaxed);
                if (slot < CAP) {
                    cand[(row * CAP + slot) * 2] = as_type<uint>(x);
                    cand[(row * CAP + slot) * 2 + 1] = j;
                }
            }
            if (exact) {
                float2 m = nk_exact_mass(xm, x, ih, il, etab);
                all_mass = nk_add_mass(all_mass, m);
                if (b < lo) above_mass = nk_add_mass(above_mass, m);
            }
        }
    }
    ulong s_all = nk_units(all_mass), s_above = nk_units(above_mass);
    uint l0 = uint(s_all & 0x1FFFFFul), l1 = uint((s_all >> 21) & 0x1FFFFFul), l2 = uint(s_all >> 42);
    uint l3 = uint(s_above & 0x1FFFFFul), l4 = uint((s_above >> 21) & 0x1FFFFFul), l5 = uint(s_above >> 42);
    l0 = simd_sum(l0); l1 = simd_sum(l1); l2 = simd_sum(l2);
    l3 = simd_sum(l3); l4 = simd_sum(l4); l5 = simd_sum(l5);
    if (lane == 0) {
        uint G = THREADS / 32;
        part[0 * G + sg] = l0; part[1 * G + sg] = l1; part[2 * G + sg] = l2;
        part[3 * G + sg] = l3; part[4 * G + sg] = l4; part[5 * G + sg] = l5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 6u) {
        uint t = 0;
        for (uint g = 0; g < THREADS / 32; ++g) t += part[tid * (THREADS / 32) + g];
        sums[(row * C + chunk) * 6 + tid] = t;
    }

// END _GATHER

// MARK: - _SELECT

    uint row = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint V = sizes[0];
    uint C = sizes[1];
    uint o = row * 16;
    uint status = cut[o + 13];
    uint n = metal::min(cut[o + 3], CAP);
    float scale = params[2 * row];
    float ih = as_type<float>(words[6]), il = as_type<float>(words[7]);
    threadgroup ulong keys[CAP];
    threadgroup ulong part[THREADS];
    threadgroup ulong limb[6];
    threadgroup ulong ex[4];                         // above, target, margin (normalised), the total's shift
    threadgroup atomic_uint i_lo;
    threadgroup atomic_uint i_hi;
    threadgroup float xms;
    if (tid == 0) {
        xms = nk_row_max(xmax, row, C);
        atomic_store_explicit(&i_lo, 0xFFFFFFFFu, memory_order_relaxed);
        atomic_store_explicit(&i_hi, 0xFFFFFFFFu, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float xm = xms;
    if (status != 0u || cut[o + 14] != 0u || !metal::isfinite(xm)) {
        // keep every entry: a row the round does not decide (status), a request with no cut (min-p alone),
        // or a row that is no law (the decision's own finiteness check refuses it)
        if (tid == 0) {
            bound[row * 4 + 0] = as_type<uint>(-INFINITY);
            bound[row * 4 + 1] = 0xFFFFFFFFu;
            if (status == 0u && cut[o + 14] && nk_underflow_tail(xmax, row, C, xm, scale)) status = 2u;
            bound[row * 4 + 2] = metal::isfinite(xm) ? status : 0u;
            bound[row * 4 + 3] = V;
        }
        return;
    }
    for (uint i = tid; i < CAP; i += THREADS) {
        ulong key = 0ul;
        if (i < n) {
            float x = as_type<float>(cand[(row * CAP + i) * 2]);
            uint id = cand[(row * CAP + i) * 2 + 1];
            key = (ulong(nk_order(x)) << 32) | ulong(0xFFFFFFFFu - id);
        }
        keys[i] = key;
    }
    uint p_on = cut[o + 15];
    if (p_on && tid < 6u) {
        ulong t = 0;
        for (uint c = 0; c < C; ++c) t += ulong(sums[(row * C + c) * 6 + tid]);
        limb[tid] = t;                               // under 2^36 each
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint size = 1;
    while (size < n) size <<= 1;
    for (uint k = 2; k <= size; k <<= 1) {               // bitonic sort, descending
        for (uint j = k >> 1; j > 0; j >>= 1) {
            for (uint i = tid; i < size; i += THREADS) {
                uint l = i ^ j;
                if (l > i) {
                    ulong a = keys[i], c = keys[l];
                    bool down = (i & k) == 0u;
                    if (down ? (a < c) : (a > c)) { keys[i] = c; keys[l] = a; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    uint per = (n + THREADS - 1) / THREADS;
    uint first = metal::min(tid * per, n), last = metal::min(first + per, n);
    if (p_on) {
        if (tid == 0) {
            // the exact total W and mass above A (128 bits from the limbs), shifted so that W < 2^62
            ulong whi = limb[2] >> 22, wlo = limb[2] << 42;
            ulong t1 = limb[1] << 21;
            ulong s1 = wlo + t1; whi += (s1 < wlo) ? 1ul : 0ul;
            ulong s2 = s1 + limb[0]; whi += (s2 < s1) ? 1ul : 0ul; wlo = s2;
            ulong ahi = limb[5] >> 22, alo = limb[5] << 42;
            ulong u1 = alo + (limb[4] << 21); ahi += (u1 < alo) ? 1ul : 0ul;
            ulong u2 = u1 + limb[3]; ahi += (u2 < u1) ? 1ul : 0ul; alo = u2;
            uint bits = (whi != 0ul) ? (128u - nk_clz64(whi)) : (64u - nk_clz64(wlo));
            uint sh = (bits > 62u) ? (bits - 62u) : 0u;
            ulong wn = (sh == 0u) ? wlo : ((wlo >> sh) | (whi << (64u - sh)));
            ulong an = (sh == 0u) ? alo : ((alo >> sh) | (ahi << (64u - sh)));
            // target = floor(wn * p), p the 64-bit fraction (words 0, 1)
            ulong a1 = wn >> 32, a0 = wn & 0xFFFFFFFFul;
            ulong b1 = ulong(words[1]), b0 = ulong(words[0]);
            ulong t = a0 * b0;
            ulong u = a1 * b0 + (t >> 32);
            ulong v = a0 * b1 + (u & 0xFFFFFFFFul);
            ulong target = a1 * b1 + (u >> 32) + (v >> 32);
            // margin: the host's error (4|max|/T + V + 512) 2^-52 and the device's 2^-38, of the total,
            // as q / 2^64 of wn, plus a unit per candidate and per shift
            float qf = (4.0f * metal::abs(xm) * scale + float(V) + 512.0f) * 4096.0f + 67108864.0f;
            qf *= 1.001f;
            ulong margin = 0xFFFFFFFFFFFFFFFFul;
            if (qf < 4294967296.0f) {
                ulong q = ulong(qf) + 1ul;
                ulong m1 = a1 * q, m0 = a0 * q;
                margin = ((m1 + (m0 >> 32)) >> 32) + ulong(n) + 8ul;
            }
            ex[0] = an;
            ex[1] = target;
            ex[2] = margin;
            ex[3] = ulong(sh);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sh = uint(ex[3]);
        ulong local = 0;
        for (uint i = first; i < last; ++i)
            local += nk_units(nk_exact_mass(xm, nk_unorder(uint(keys[i] >> 32)), ih, il, etab)) >> sh;
        part[tid] = local;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            ulong run = 0;
            for (uint t = 0; t < THREADS; ++t) { ulong w = part[t]; part[t] = run; run += w; }
            // position n, the entry after the last candidate
            ulong before = ex[0] + run;
            if (!(before + ex[2] + 2ul <= ex[1])) atomic_fetch_min_explicit(&i_lo, n, memory_order_relaxed);
            if (ex[2] != 0xFFFFFFFFFFFFFFFFul && before >= ex[1] + ex[2] + 2ul)
                atomic_fetch_min_explicit(&i_hi, n, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // i_lo: the first position not surely kept; i_hi: the first surely dropped
        ulong target = ex[1], margin = ex[2];
        bool usable = margin != 0xFFFFFFFFFFFFFFFFul;
        ulong before = ex[0] + part[tid];
        for (uint i = first; i < last; ++i) {
            if (!usable || !(before + margin + 2ul <= target)) atomic_fetch_min_explicit(&i_lo, i, memory_order_relaxed);
            if (usable && before >= target + margin + 2ul) atomic_fetch_min_explicit(&i_hi, i, memory_order_relaxed);
            before += nk_units(nk_exact_mass(xm, nk_unorder(uint(keys[i] >> 32)), ih, il, etab)) >> sh;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        ulong above_n = ulong(cut[o + 2]);
        ulong keff = ulong(cut[o + 12]);
        ulong L = keff;
        uint s = 0u;
        if (p_on) {
            uint lo_i = atomic_load_explicit(&i_lo, memory_order_relaxed);
            uint hi_i = atomic_load_explicit(&i_hi, memory_order_relaxed);
            ulong lo_p = (lo_i == 0xFFFFFFFFu) ? ulong(n) + 1ul : ulong(lo_i);
            ulong hi_p = (hi_i == 0xFFFFFFFFu) ? ulong(n) + 1ul : ulong(hi_i);
            if (ex[2] == 0xFFFFFFFFFFFFFFFFul) s = 2u;  // scores too large for the margin's arithmetic
            else if (lo_p == 0ul) s = 3u;                // the first candidate is not surely kept
            else if (keff > above_n + lo_p) {             // top-p decides: its crossing must be certain
                if (lo_p == hi_p && lo_p <= ulong(n)) L = above_n + lo_p;
                else s = (lo_p < hi_p && hi_p <= ulong(n) + 1ul && lo_p <= ulong(n)) ? 2u : 3u;
            }
        }
        if (s == 0u && (L <= above_n || L > above_n + ulong(n))) s = 3u;
        if (s == 0u) {
            ulong kb = keys[uint(L - above_n - 1ul)];
            float xb = nk_unorder(uint(kb >> 32));
            // Distinct float32 logits must stay distinct through the host's
            // float64 division, subtraction, exp and normalization at the cutoff.
            float distance = (xm - xb) * scale;
            float spacing = metal::abs(xb) * scale * 0x1p-24f;
            float uncertainty = (metal::abs(xm) * scale + distance + 4.0f) * 0x1p-50f;
            if (metal::isfinite(xb) && (distance > 680.0f || spacing <= uncertainty)) s = 2u;
            if (xb == -INFINITY && nk_underflow_tail(xmax, row, C, xm, scale)) s = 2u;
            bound[row * 4 + 0] = as_type<uint>(xb);
            bound[row * 4 + 1] = 0xFFFFFFFFu - uint(kb & 0xFFFFFFFFul);
        }
        if (s != 0u) {
            bound[row * 4 + 0] = as_type<uint>(-INFINITY);
            bound[row * 4 + 1] = 0xFFFFFFFFu;
        }
        bound[row * 4 + 2] = s;
        bound[row * 4 + 3] = uint(L);
    }

// END _SELECT

// MARK: - _MASK

    uint row = threadgroup_position_in_grid.y;
    uint chunk = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint V = sizes[0];
    uint C = sizes[1];
    float cap = PRE_CAPPED ? 0.0f : params[2 * row + 1];
    float xb = as_type<float>(bound[row * 4 + 0]);
    uint ib = bound[row * 4 + 1];
    bool decided = bound[row * 4 + 2] == 0u;
    bool minp = words[4] != 0u;
    float floor_ = as_type<float>(words[5]);
    threadgroup float xms;
    if (tid == 0) xms = nk_row_max(xmax, row, C);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float xm = xms;
    float2 acc = float2(-INFINITY, 0.0f);
    for (uint e = 0; e < PER_THREAD; ++e) {
        uint j = chunk * (THREADS * PER_THREAD) + e * THREADS + tid;
        if (j < V) {
            float x = nk_key(float(scores[row * V + j]), cap);
            float y = HAVE_LAW ? law[row * V + j] : x * params[2 * row];
            if (decided && metal::isfinite(x)) {
                bool keep = (x > xb) || (x == xb && j <= ib);
                if (minp && !(x - xm >= floor_)) keep = false;
                if (!keep) y = -INFINITY;
            }
            out[row * V + j] = y;
            if (y == -INFINITY) continue;
            if (!(y <= acc.x)) {
                acc = float2(y, (acc.x == -INFINITY ? 0.0f : acc.y * metal::exp(acc.x - y)) + 1.0f);
            } else {
                acc.y += metal::exp(y - acc.x);
            }
        }
    }
    for (uint d = 16; d > 0; d >>= 1) {
        float2 other = float2(simd_shuffle_down(acc.x, d), simd_shuffle_down(acc.y, d));
        if (lane + d < 32) acc = nk_lse_merge(acc, other);
    }
    threadgroup float2 part[THREADS / 32];
    if (lane == 0) part[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float2 total = part[0];
        for (uint g = 1; g < THREADS / 32; ++g) total = nk_lse_merge(total, part[g]);
        stats[(row * C + chunk) * 2] = total.x;
        stats[(row * C + chunk) * 2 + 1] = total.y;
    }

// END _MASK
