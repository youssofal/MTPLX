// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of experts.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HELPERS

// MLX fp4.h: e2m1 magnitude through half precision, then the sign (code 8 is -0).
inline float l3_e2m1(uint c) {
    return float(as_type<half>(ushort(((c & 7u) << 9) | ((c & 8u) << 12)))) * 16384.0f;
}
// MLX fp8.h: e4m3 through half precision (0x7F decodes to 480, 0x80 to -0).
inline float l3_e4m3(uint b) {
    return float(as_type<half>(ushort(((b & 127u) << 7) | ((b & 128u) << 8)))) * 256.0f;
}
// MLX fp8.h: e8m0 (code 0 is 2^-127).
inline float l3_e8m0(uint b) {
    return as_type<float>(b == 0u ? 0x400000u : (b << 23));
}
// The same codes without MLX's final power-of-two multiply (x 2^14 for e2m1, x 256 for e4m3).
// Products of rounded activations and codes are exact in float32, so a sum of such products
// is exactly 2^-k times MLX's sum; multiplying the sum by 2^k restores MLX's value bit for bit.
inline float l3_e2m1_raw(uint c) {
    return float(as_type<half>(ushort(((c & 7u) << 9) | ((c & 8u) << 12))));
}
inline float l3_e4m3_raw(uint b) {
    return float(as_type<half>(ushort(((b & 127u) << 7) | ((b & 128u) << 8))));
}

// Eight e2m1 codes of a word (code v in bits 4v..4v+3) as the raw table values, two a half2:
// magnitude bits moved to half bits 9-11, the sign to bit 15 (MLX's fp4.h before its x 2^14).
inline void l3_e2m1x8(uint w, thread float* v) {
    const float2 f04 = float2(as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12)));
    const float2 f15 = float2(as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8)));
    const float2 f26 = float2(as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4)));
    const float2 f37 = float2(as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u)));
    v[0] = f04.x; v[1] = f15.x; v[2] = f26.x; v[3] = f37.x;
    v[4] = f04.y; v[5] = f15.y; v[6] = f26.y; v[7] = f37.y;
}
// Exact 256-entry byte LUT equivalent of l3_e2m1x8: each byte maps two E2M1 nibbles (low, high)
// straight to the exact half2 bit patterns produced by l3_e2m1x8 (1 KB threadgroup memory).
inline void l3_e2m1x8_lut(uint w, threadgroup const half2* lut, thread float* v) {
    const float2 p0 = float2(lut[w & 0xFFu]);
    const float2 p1 = float2(lut[(w >> 8) & 0xFFu]);
    const float2 p2 = float2(lut[(w >> 16) & 0xFFu]);
    const float2 p3 = float2(lut[w >> 24]);
    v[0] = p0.x; v[1] = p0.y; v[2] = p1.x; v[3] = p1.y;
    v[4] = p2.x; v[5] = p2.y; v[6] = p3.x; v[7] = p3.y;
}
// Four e4m3 codes of a word as the raw table values (MLX's fp8.h before its x 256).
inline void l3_e4m3x4(uint w, thread float* v) {
    const float2 f02 = float2(as_type<half2>(((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8)));
    const float2 f13 = float2(as_type<half2>(((w & 0x7F007F00u) >> 1) | (w & 0x80008000u)));
    v[0] = f02.x; v[1] = f13.x; v[2] = f02.y; v[3] = f13.y;
}

// Gate-up dot products of NM member rows with R consecutive w13 rows (gather_qmv lane slices).
template <int NM, int R, bool NV4>
inline void l3_gate_up_dots(const device uint* wexp, const device uchar* sexp, const device float* values,
                            threadgroup const uint* rows_of, uint m0, uint nb, uint lane,
                            thread float (&out)[4][R]) {
    const device float* xm[NM];
    for (int m = 0; m < NM; ++m) xm[m] = values + rows_of[m0 + m] * 2304 + 8 * lane;
    float res[NM][R];
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
    for (uint b = 0; b < 9; ++b) {
        float xv[NM][8];
        for (int m = 0; m < NM; ++m) {
            const float4 a = *(const device float4*)(xm[m] + 256 * b);
            const float4 c = *(const device float4*)(xm[m] + 256 * b + 4);
            xv[m][0] = a.x; xv[m][1] = a.y; xv[m][2] = a.z; xv[m][3] = a.w;
            xv[m][4] = c.x; xv[m][5] = c.y; xv[m][6] = c.z; xv[m][7] = c.w;
        }
        for (int q = 0; q < R; ++q) {
            const uint n = nb + q;
            if (NV4) {
                const uint word = wexp[n * 288 + 32 * b + lane];
                const float s = l3_e4m3(sexp[n * 144 + 16 * b + lane / 2]);
                float w8[8];
                l3_e2m1x8(word, w8);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    accum += (xv[m][0] * w8[0] + xv[m][1] * w8[1] + xv[m][2] * w8[2] + xv[m][3] * w8[3]);
                    accum += (xv[m][4] * w8[4] + xv[m][5] * w8[5] + xv[m][6] * w8[6] + xv[m][7] * w8[7]);
                    const float full = accum * 16384.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            } else {
                const uint w0 = wexp[n * 576 + 64 * b + 2 * lane];
                const uint w1 = wexp[n * 576 + 64 * b + 2 * lane + 1];
                const float s = l3_e8m0(sexp[n * 72 + 8 * b + lane / 4]);
                float wv[8];
                l3_e4m3x4(w0, wv);
                l3_e4m3x4(w1, wv + 4);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    for (int i = 0; i < 8; ++i) accum += xv[m][i] * wv[i];
                    const float full = accum * 256.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            }
        }
    }
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) out[m][q] = simd_sum(res[m][q]);
}

// Down dot products of NM member inputs (lane-major in threadgroup memory) with R w2 rows.
template <int NM, int R, bool NV4>
inline void l3_down_dots(const device uint* wexp, const device uchar* sexp, threadgroup const float* xs,
                         uint nb, uint lane, thread float (&out)[4][R]) {
    float res[NM][R];
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
    if (NV4) {
        for (uint b = 0; b < 5; ++b) {
            if (b == 4 && lane >= 16) break;
            float xv[NM][8];
            for (int m = 0; m < NM; ++m)
                for (int v = 0; v < 8; ++v) xv[m][v] = xs[m * 1280 + (b * 8 + v) * 32 + lane];
            for (int q = 0; q < R; ++q) {
                const uint n = nb + q;
                const uint word = wexp[n * 144 + 32 * b + lane];
                const float s = l3_e4m3(sexp[n * 72 + 16 * b + lane / 2]);
                float w8[8];
                l3_e2m1x8(word, w8);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    accum += (xv[m][0] * w8[0] + xv[m][1] * w8[1] + xv[m][2] * w8[2] + xv[m][3] * w8[3]);
                    accum += (xv[m][4] * w8[4] + xv[m][5] * w8[5] + xv[m][6] * w8[6] + xv[m][7] * w8[7]);
                    const float full = accum * 16384.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            }
        }
    } else {
        for (uint b = 0; b < 9; ++b) {
            float xv[NM][4];
            for (int m = 0; m < NM; ++m)
                for (int v = 0; v < 4; ++v) xv[m][v] = xs[m * 1280 + (b * 4 + v) * 32 + lane];
            for (int q = 0; q < R; ++q) {
                const uint n = nb + q;
                const uint word = wexp[n * 288 + 32 * b + lane];
                const float s = l3_e8m0(sexp[n * 36 + 4 * b + lane / 8]);
                float wv[4];
                l3_e4m3x4(word, wv);
                for (int m = 0; m < NM; ++m) {
                    float accum = 0;
                    for (int i = 0; i < 4; ++i) accum += xv[m][i] * wv[i];
                    const float full = accum * 256.0f;
                    const float tt = s * full;
                    res[m][q] = res[m][q] + tt;
                }
            }
        }
    }
    for (int m = 0; m < NM; ++m)
        for (int q = 0; q < R; ++q) out[m][q] = simd_sum(res[m][q]);
}

// RC6's fused route (expert_fusion ROUTE, fused variant) for one row on one simdgroup.
// Lanes 0..K-1 return the k-th chosen expert and its scaled probability.
inline void l3_route_row(const device float* z, const device float* bias, float scale,
                         float tiny, uint lane, thread uint& e_out, thread float& p_out) {
    float s[4], key[4];
    bool taken[4];
    for (int i = 0; i < 4; ++i) {
        uint e = i * 32 + lane;
        float zz = z[e];
        float y = 1 / (1 + metal::precise::exp(metal::abs(zz)));
        s[i] = (zz < 0) ? y : 1 - y;
        float sb = s[i] + float(bias[e]);
        key[i] = -sb;
        taken[i] = false;
    }
    float chosen = 0, total = 0;
    uint expert = 0;
    for (int k = 0; k < 8; ++k) {
        float best = NAN;
        uint at = 0xffffffffu;
        for (int i = 0; i < 4; ++i)
            if (!taken[i] && fused_before(key[i], i * 32 + lane, best, at)) {
                best = key[i];
                at = i * 32 + lane;
            }
        for (uint d = 16; d > 0; d /= 2) {
            float ob = simd_shuffle_xor(best, d);
            uint oa = simd_shuffle_xor(at, d);
            if (fused_before(ob, oa, best, at)) {
                best = ob;
                at = oa;
            }
        }
        uint slot = at / 32;
        float p = 0;
        for (int i = 0; i < 4; ++i) {
            if (i == int(slot)) p = s[i];
            if (i == int(slot) && lane == at % 32) taken[i] = true;
        }
        p = simd_shuffle(p, at % 32);
        total = p + total;
        if (lane == uint(k)) {
            chosen = p;
            expert = at;
        }
    }
    float denominator = total + tiny;
    float share = chosen / denominator;
    float scaled = share * scale;
    e_out = expert;
    p_out = scaled;
}

// END _HELPERS

// MARK: - _PLAN

    threadgroup uint pl_used[128];
    threadgroup uint pl_info[4];
    threadgroup uint pl_row[W];
    threadgroup uint pl_pair[W];
    // One writer per expert flag (review 2, F5, as in ROUTE_PLAN): thread e scans the W x 8 choices.
    for (uint e = tid; e < 128u; e += NT) {
        uint f = 0u;
        for (uint i = 0; i < uint(W) * 8u; ++i) f |= PAIR_EXPERT(i) == e ? 1u : 0u;
        pl_used[e] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint c = pl_used[4 * lane] + pl_used[4 * lane + 1] + pl_used[4 * lane + 2] + pl_used[4 * lane + 3];
        uint base = simd_prefix_exclusive_sum(c);
        uint total = simd_sum(c);
        if (base <= slot && slot < base + c) {
            uint want = slot - base;
            uint found = 0;
            for (uint q = 0; q < 4; ++q) {
                if (pl_used[4 * lane + q] != 0u) {
                    if (want == 0u) found = 4 * lane + q;
                    want -= 1u;
                }
            }
            pl_info[0] = found;
        }
        if (lane == 0) pl_info[1] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot >= pl_info[1]) return;
    const uint e = pl_info[0];
    if (sg == 0) {
        uint k_hit = 8u;
        if (lane < uint(W)) {
            for (uint k = 0; k < 8u; ++k) if (PAIR_EXPERT(lane * 8u + k) == e) k_hit = k;
        }
        uint has = k_hit < 8u ? 1u : 0u;
        uint at = simd_prefix_exclusive_sum(has);
        if (has != 0u) {
            pl_row[at] = lane;
            pl_pair[at] = lane * 8u + k_hit;
        }
        uint members = simd_sum(has);
        if (lane == 0) pl_info[2] = members;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint M = pl_info[2];

// END _PLAN

// MARK: - INPUTS

    const uint j = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float normed[2304];
    threadgroup float sums[32];
    threadgroup float red[64];
    threadgroup float scratch[32];
    threadgroup float inv_mean[1];
    const float eps = consts[0];
    // This threadgroup's four router rows. A thread owns four columns in each 1,024-wide span of
    // the 2,304; the last span holds 256, so only the first 64 threads reach into it.
    const int col = int(32 * sg + lane) * 4;
    const bool in_last = 2048 + col + 4 <= 2304;
    float wt[3][4][4];
    for (int e = 0; e < 4; ++e) {
        const device float* wrow = router + (4 * j + e) * 2304;
        for (int c = 0; c < 4; ++c) {
            wt[0][e][c] = wrow[col + c];
            wt[1][e][c] = wrow[1024 + col + c];
            wt[2][e][c] = in_last ? wrow[2048 + col + c] : 0.0f;
        }
    }
    if (t < 32) sums[t] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint r = threadgroup_position_in_grid.y;
        const device float* xr = source + r * 2304;
        // The row's sum of squares in the reference norm's order: 576 slices of four values, each
        // summed in index order from zero, 18 sums of 32 slices, then one sum of those (zeros past
        // the 18). This threadgroup has 8 simdgroups, so each takes the partials 8 apart.
        for (uint part = sg; part < 18; part += 8) {
            const device float* four = xr + 4 * (32 * part + lane);
            float sq = 0;
            for (int i = 0; i < 4; i++) {
                const float v = four[i];
                sq += v * v;
            }
            sq = simd_sum(sq);
            if (lane == 0) sums[part] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            const float row_sq = simd_sum(sums[lane]);
            if (lane == 0) inv_mean[0] = metal::precise::rsqrt(row_sq / 2304.0f + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = inv_mean[0];
        float local = 0;
        bool nan_seen = false;
        for (uint i = t; i < 2304; i += 256) {
            const float xi = xr[i];
            const float wi = float(norm_w[i]);
            const float y = wi * static_cast<float>(xi * inv);
            const float v = float(static_cast<T>(y));     // the stream's 16-bit type, as RC6 casts
            normed[i] = v;
            const float a = abs(v);
            nan_seen = nan_seen || isnan(a);
            local = max(local, a);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Router logits, bit for bit the one-row product's: a thread's sum starts at zero and takes
        // its three spans in order, one product a statement; the 32 lanes meet by halving (16, 8, 4,
        // 2, 1); the eight simdgroups' sums are added in order onto the first.
        float xs[3][4];
        for (int c = 0; c < 4; ++c) {
            xs[0][c] = normed[col + c];
            xs[1][c] = normed[1024 + col + c];
            xs[2][c] = in_last ? normed[2048 + col + c] : 0.0f;
        }
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int span = 0; span < 3; ++span)
            for (int e = 0; e < 4; ++e)
                for (int c = 0; c < 4; ++c)
                    dot[e] += wt[span][e][c] * xs[span][c];
        for (int e = 0; e < 4; ++e)
            for (ushort hop = 16; hop != 0; hop /= 2)
                dot[e] += simd_shuffle_down(dot[e], hop);
        if (lane == 0)
            for (int e = 0; e < 4; ++e) red[sg * 8 + e] = dot[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            for (int e = 0; e < 4; ++e) {
                float total = dot[e];
                for (int s = 1; s < 8; ++s) total += red[s * 8 + e];
                logits[r * 128 + 4 * j + e] = total;
            }
        }
        // Expert input rounding: RC6's per-lane quantiser on 32 consecutive values a simdgroup.
#if FP4
        const float peak = fused_row_peak(local, nan_seen, scratch, sg, lane, 8);
        if (j == 0 && t == 0) outer[r] = peak / 1536.0f;
#else
        const float peak = 0.0f;
#endif
        if (sg < 3) {
            const uint g = j + 32 * sg;
            if (g < 72) {
                const uint i = 32 * g + lane;
                values[r * 2304 + i] = fused_quantize<bool(FP4)>(normed[i], peak, lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

// END INPUTS

// MARK: - INPUTS_ROWS

    const uint j = threadgroup_position_in_grid.x;
    const uint t = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint RG = W < 4 ? W : 4;             // rows whose router sums a thread runs side by side
    threadgroup float sums[W * 32];
    threadgroup float inv_mean[W];
    threadgroup float red[W * 32];
    threadgroup float tpeak[W * 8];
    const float eps = consts[0];
    const int col = int(32 * sg + lane) * 4;
    const bool in_last = 2048 + col + 4 <= 2304;
    float wt[3][4][4];
    for (int e = 0; e < 4; ++e) {
        const device float* wrow = router + (4 * j + e) * 2304;
        for (int c = 0; c < 4; ++c) {
            wt[0][e][c] = wrow[col + c];
            wt[1][e][c] = wrow[1024 + col + c];
            wt[2][e][c] = in_last ? wrow[2048 + col + c] : 0.0f;
        }
    }
    for (uint i = t; i < uint(W) * 32u; i += 256u) sums[i] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each row's 18 sums of 32 slices of four values (INPUTS's order), spread over the simdgroups.
    for (uint job = sg; job < uint(W) * 18u; job += 8u) {
        const uint r = job / 18u, part = job % 18u;
        const device float* four = source + r * 2304 + 4 * (32 * part + lane);
        float sq = 0;
        for (int i = 0; i < 4; i++) {
            const float v = four[i];
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0) sums[r * 32 + part] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < uint(W); r += 8u) {
        const float row_sq = simd_sum(sums[r * 32 + lane]);
        if (lane == 0) inv_mean[r] = metal::precise::rsqrt(row_sq / 2304.0f + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Router sums, RG rows side by side (independent chains; each row's sums in INPUTS's order).
    for (uint r0 = 0; r0 < uint(W); r0 += RG) {
        float xs[RG][3][4];
        float local[RG];
        bool nan_seen[RG];
        for (uint g = 0; g < RG; ++g) {
            local[g] = 0;
            nan_seen[g] = false;
            const uint r = min(r0 + g, uint(W) - 1);
            const float inv = inv_mean[r];
            const device float* xr = source + r * 2304;
            for (int span = 0; span < 3; ++span) {
                for (int c = 0; c < 4; ++c) {
                    float v = 0.0f;
                    if (span < 2 || in_last) {
                        const int i = 1024 * span + col + c;
                        const float xi = xr[i];
                        const float wi = float(norm_w[i]);
                        const float y = wi * static_cast<float>(xi * inv);
                        v = float(static_cast<T>(y));
                        const float a = abs(v);
                        nan_seen[g] = nan_seen[g] || isnan(a);
                        local[g] = max(local[g], a);
                    }
                    xs[g][span][c] = v;
                }
            }
        }
        for (uint g = 0; g < RG; ++g) {
            const uint r = r0 + g;
            float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int span = 0; span < 3; ++span)
                for (int e = 0; e < 4; ++e)
                    for (int c = 0; c < 4; ++c)
                        dot[e] += wt[span][e][c] * xs[g][span][c];
            for (int e = 0; e < 4; ++e)
                for (ushort hop = 16; hop != 0; hop /= 2)
                    dot[e] += simd_shuffle_down(dot[e], hop);
            const float m = simd_max(local[g]);
            const bool n = simd_any(nan_seen[g]);
            if (r < uint(W) && lane == 0) {
                for (int e = 0; e < 4; ++e) red[(r * 4 + e) * 8 + sg] = dot[e];
                tpeak[r * 8 + sg] = n ? NAN : m;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = t; q < uint(W) * 4u; q += 256u) {
        const uint r = q / 4u, e = q % 4u;
        float total = red[(r * 4 + e) * 8];
        for (int s = 1; s < 8; ++s) total += red[(r * 4 + e) * 8 + s];
        logits[r * 128 + 4 * j + e] = total;
    }
#if FP4
    if (j == 0)
        for (uint r = t; r < uint(W); r += 256u) {
            float peak = 0;
            bool any = false;
            for (uint s = 0; s < 8; ++s) {
                any = any || isnan(tpeak[r * 8 + s]);
                peak = max(peak, tpeak[r * 8 + s]);
            }
            outer[r] = (any ? NAN : peak) / 1536.0f;
        }
#endif
    // Input rounding: this threadgroup's (row, 32-value group) jobs spread over the simdgroups.
    for (uint job = sg; job < uint(W) * 3u; job += 8u) {
        const uint r = job / 3u;
        const uint g = j + 32 * (job % 3u);
        if (g < 72) {
#if FP4
            float peak = 0;
            bool any = false;
            for (uint s = 0; s < 8; ++s) {
                any = any || isnan(tpeak[r * 8 + s]);
                peak = max(peak, tpeak[r * 8 + s]);
            }
            peak = any ? NAN : peak;
#else
            const float peak = 0.0f;
#endif
            const uint i = 32 * g + lane;
            const float xi = source[r * 2304 + i];
            const float wi = float(norm_w[i]);
            const float y = wi * static_cast<float>(xi * inv_mean[r]);
            const float v = float(static_cast<T>(y));
            values[r * 2304 + i] = fused_quantize<bool(FP4)>(v, peak, lane);
        }
    }

// END INPUTS_ROWS

// MARK: - GATE_UP

    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint pe[W * 8];
    threadgroup float pp[W * 8];
    for (uint r = sg; r < uint(W); r += S) {
        uint ex; float pr;
        l3_route_row(logits + r * 128, bias, rconsts[0], rconsts[1], lane, ex, pr);
        if (lane < 8) {
            pe[r * 8 + lane] = ex;
            pp[r * 8 + lane] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#define PAIR_EXPERT(i) pe[(i)]

// END GATE_UP

// MARK: - GATE_UP.2

#undef PAIR_EXPERT
    if (tile == 0 && slot == 0) {
        for (uint i = tid; i < uint(W) * 8u; i += NT) {
            experts_out[i] = pe[i];
            prob_out[i] = pp[i];
        }
    }
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4
    const float eo = expert_outer[e];
#endif
    threadgroup float tpk[S * 32];
    threadgroup uint tnan[S * 32];
    for (uint i = tid; i < S * 32u; i += NT) { tpk[i] = 0.0f; tnan[i] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NB = TILE / R;
    for (uint it = sg; it < M * NB; it += S) {
        const uint m = it % M;
        const uint nb = tile * TILE + (it / M) * R;
        float res[4][R];
        for (uint q = 0; q < R; ++q) res[0][q] = 0.0f;
        l3_gate_up_dots<1, R, bool(FP4)>(wexp, sexp, values, pl_row, m, nb, lane, res);
        // Capped SwiGLU (RC6 SWIGLU statements); lane jj takes mid nb/2 + jj of member m.
        float graw = 0, uraw = 0;
        for (uint jj = 0; jj < R / 2; ++jj)
            if (lane == jj) { graw = res[0][2 * jj]; uraw = res[0][2 * jj + 1]; }
        const bool active = lane < R / 2;
        float hv = 0.0f;
        if (active) {
            const uint pair = pl_pair[m];
#if FP4
            const float scale = row_outer[pl_row[m]] * eo;
            const float gs = graw * scale;
            const float us = uraw * scale;
            const T gq = static_cast<T>(gs);
            const T uq = static_cast<T>(us);
#else
            const T gq = static_cast<T>(graw);
            const T uq = static_cast<T>(uraw);
#endif
            const float gate = float(gq);
            const float up = float(uq);
            const float gcap = static_cast<float>(GATE_CAP);
            const float ucap = static_cast<float>(UP_CAP);
            const float t1 = gate / gcap;
            const float t2 = metal::precise::tanh(t1);
            const float t3 = gcap * t2;
            const float y = 1 / (1 + metal::exp(metal::abs(gate)));
            const float t4 = (gate < 0) ? y : 1 - y;
            const float t5 = t3 * t4;
            const float t6 = up / ucap;
            const float t7 = metal::precise::tanh(t6);
            const float t8 = ucap * t7;
            const float t9 = t5 * t8;
            const T mid = static_cast<T>(t9);
            h[pair * 1152 + nb / 2 + lane] = mid;
            hv = float(mid);
        }
        const float a = active ? abs(hv) : 0.0f;
        const float top = simd_max(a);
        const bool bad = simd_any(active && isnan(a));
        if (lane == 0) {
            tpk[sg * 32 + m] = max(tpk[sg * 32 + m], top);
            tnan[sg * 32 + m] = tnan[sg * 32 + m] | (bad ? 1u : 0u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = tid; m < M; m += NT) {
        float best = 0.0f;
        bool any = false;
        for (uint s2 = 0; s2 < S; ++s2) {
            best = max(best, tpk[s2 * 32 + m]);
            any = any || tnan[s2 * 32 + m] != 0u;
        }
        peaks[pl_pair[m] * NTILE + tile] = any ? NAN : best;
    }

// END GATE_UP.2

// MARK: - DOWN

#undef PAIR_EXPERT
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
    threadgroup float xs[MC * 1280];
    threadgroup float tpeak[MC];
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
        if (tid < mc) {
            const uint pair = pl_pair[m0 + tid];
            float best = 0.0f;
            bool any = false;
            for (uint i = 0; i < uint(NTILE13); ++i) {
                const float v = peaks[pair * NTILE13 + i];
                any = any || isnan(v);
                best = max(best, v);
            }
            const float peak = any ? NAN : best;
            tpeak[tid] = peak;
#if FP4
            if (tile == 0) mid_outer[pair] = peak / 1536.0f;
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The down input of each member, rounded as RC6 rounds it, laid out lane-major.
        for (uint m = 0; m < mc; ++m) {
            const uint pair = pl_pair[m0 + m];
#if FP4
            const float peak = tpeak[m];
#else
            const float peak = 0.0f;
#endif
            for (uint g = sg; g < 36; g += S) {
                const uint i = 32 * g + lane;
                const float hv = float(h[pair * 1152 + i]);
                const float qv = fused_quantize<bool(FP4)>(hv, peak, lane);
#if FP4
                const uint b = i / 256, l = (i % 256) / 8, v = i % 8;
                xs[m * 1280 + (b * 8 + v) * 32 + l] = qv;
#else
                const uint b = i / 128, l = (i % 128) / 4, v = i % 4;
                xs[m * 1280 + (b * 4 + v) * 32 + l] = qv;
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint NB = TILE / R;
        for (uint it = sg; it < mc * NB; it += S) {
            const uint ml = it % mc;
            const uint nb = tile * TILE + (it / mc) * R;
            float res[4][R];
            for (uint q = 0; q < R; ++q) res[0][q] = 0.0f;
            l3_down_dots<1, R, bool(FP4)>(wexp, sexp, xs + ml * 1280, nb, lane, res);
            for (uint q = 0; q < R; ++q)
                if (lane == q) raw[pl_pair[m0 + ml] * 2304 + nb + q] = res[0][q];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

// END DOWN

// MARK: - COMBINE

    const uint c = thread_position_in_grid.x;
    if (c >= 2304) return;
    float h0 = tail[0 * tail_strides[0] + c * tail_strides[1]];
    float h1 = tail[1 * tail_strides[0] + c * tail_strides[1]];
    float h2 = tail[2 * tail_strides[0] + c * tail_strides[1]];
    const float w0 = conv_w[0 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w1 = conv_w[1 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w2 = conv_w[2 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w3 = conv_w[3 * conv_w_strides[0] + c * conv_w_strides[1]];
    for (uint r = 0; r < uint(W); ++r) {
        float acc = 0;
        for (int k = 0; k < 8; ++k) {
            const uint p = r * 8 + k;
            const float v = raw[p * 2304 + c];
#if FP4
            const float scale = mid_outer[p] * expert_outer[experts[p]];
            const float vs = v * scale;
            const T q = static_cast<T>(vs);
#else
            const T q = static_cast<T>(v);
#endif
            const float w = float(q) * prob[p];
            const float u = w + 0.0f;
            acc = u + acc;
        }
        const T routed = static_cast<T>(acc);
        const float x3 = float(routed);
        rows[r * 2304 + c] = x3;
        float cacc = 0.0f;
#if CONV_FORM == 0
        cacc += h0 * w0;
        cacc += h1 * w1;
        cacc += h2 * w2;
        cacc += x3 * w3;
#else
        cacc = metal::fma(h0, w0, cacc);
        cacc = metal::fma(h1, w1, cacc);
        cacc = metal::fma(h2, w2, cacc);
        cacc = metal::fma(x3, w3, cacc);
#endif
        const float total = x3 + cacc;
        const float value = total / as_type<float>(uint(DIVISOR));
        const T conv = static_cast<T>(value);
        const float sum = partial[r * partial_strides[0] + c * partial_strides[1]] + float(conv);
        out[r * 2304 + c] = static_cast<T>(sum);
        h0 = h1;
        h1 = h2;
        h2 = x3;
    }

// END COMBINE

// MARK: - COMBINE_ROWS

    const uint tid = thread_position_in_threadgroup.x;
    const uint cl = tid % uint(COLS);
    const uint r = tid / uint(COLS);
    const uint c = threadgroup_position_in_grid.x * uint(COLS) + cl;
    threadgroup float xrow[W * COLS];
    float acc = 0;
    for (int k = 0; k < 8; ++k) {
        const uint p = r * 8 + k;
        const float v = raw[p * 2304 + c];
#if FP4
        const float scale = mid_outer[p] * expert_outer[experts[p]];
        const float vs = v * scale;
        const T q = static_cast<T>(vs);
#else
        const T q = static_cast<T>(v);
#endif
        const float w = float(q) * prob[p];
        const float u = w + 0.0f;
        acc = u + acc;
    }
    const T routed = static_cast<T>(acc);
    const float x3 = float(routed);
    rows[r * 2304 + c] = x3;
    xrow[r * COLS + cl] = x3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float h[3];
    for (int d = 0; d < 3; ++d) {
        const int pr = int(r) - 3 + d;
        h[d] = pr >= 0 ? xrow[uint(pr) * COLS + cl] : tail[uint(3 + pr) * tail_strides[0] + c * tail_strides[1]];
    }
    const float w0 = conv_w[0 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w1 = conv_w[1 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w2 = conv_w[2 * conv_w_strides[0] + c * conv_w_strides[1]];
    const float w3 = conv_w[3 * conv_w_strides[0] + c * conv_w_strides[1]];
    float cacc = 0.0f;
#if CONV_FORM == 0
    cacc += h[0] * w0;
    cacc += h[1] * w1;
    cacc += h[2] * w2;
    cacc += x3 * w3;
#else
    cacc = metal::fma(h[0], w0, cacc);
    cacc = metal::fma(h[1], w1, cacc);
    cacc = metal::fma(h[2], w2, cacc);
    cacc = metal::fma(x3, w3, cacc);
#endif
    const float total = x3 + cacc;
    const float value = total / as_type<float>(uint(DIVISOR));
    const T conv = static_cast<T>(value);
    const float sum = partial[r * partial_strides[0] + c * partial_strides[1]] + float(conv);
    out[r * 2304 + c] = static_cast<T>(sum);

// END COMBINE_ROWS

// MARK: - ROUTE_PLAN

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint pe[W * 8];
    threadgroup uint used[128];
    threadgroup uint slot_of[128];
    for (uint r = sg; r < uint(W); r += 8u) {
        uint ex;
        float pr;
        l3_route_row(logits + r * 128, bias, rconsts[0], rconsts[1], lane, ex, pr);
        if (lane < 8u) {
            pe[r * 8 + lane] = ex;
            experts[r * 8 + lane] = ex;
            prob[r * 8 + lane] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One writer per expert flag (thread e scans the panel's W x 8 choices for e), so no
    // two threads store to one flag, even when every row picks the same experts.
    for (uint e = tid; e < 128u; e += 256u) {
        uint f = 0u;
        for (uint i = 0; i < uint(W) * 8u; ++i) f |= pe[i] == e ? 1u : 0u;
        used[e] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint c[4];
        uint mine = 0;
        for (int q = 0; q < 4; ++q) {
            c[q] = used[4 * lane + q];
            mine += c[q];
        }
        uint at = simd_prefix_exclusive_sum(mine);
        const uint total = simd_sum(mine);
        for (int q = 0; q < 4; ++q) {
            if (c[q] != 0u) {
                slot_of[4 * lane + q] = at;
                plan[1 + at * PLAN_STRIDE] = 4 * lane + q;
                at += 1u;
            }
        }
        if (lane == 0) plan[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < uint(W) * 8u; p += 256u) {
        const uint e = pe[p];
        uint before = 0, after = 0;
        for (uint q = 0; q < uint(W) * 8u; ++q) {
            const uint same = pe[q] == e ? 1u : 0u;
            before += q < p ? same : 0u;
            after += q > p ? same : 0u;
        }
        const uint base = 1 + slot_of[e] * PLAN_STRIDE;
        plan[base + 2 + before] = p / 8u;
        plan[base + 10 + before] = p;
        if (after == 0u) plan[base + 1] = before + 1u;
    }

// END ROUTE_PLAN

// MARK: - PANEL

    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    if (slot >= plan[0]) return;
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4 && LUT
    threadgroup half2 l3_nvfp4_lut[256];
    {
        const uint tid_ = thread_position_in_threadgroup.x;
        for (uint b_ = tid_; b_ < 256u; b_ += uint(S) * 32u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            l3_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    for (uint st = 0; st < RPS / R; ++st) {
        const uint n0 = tile * (S * RPS) + sg * RPS + st * R;
        for (uint m0 = 0; m0 < M; m0 += MC) {
            const uint mc = min(uint(MC), M - m0);
            float res[MC][R];
            for (int m = 0; m < MC; ++m)
                for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
            for (uint b = 0; b < NBLK; ++b) {
#if HALF_LAST
                if (b == NBLK - 1 && lane >= 16) break;
#endif
                float wv[R][NV];
                float sv[R];
                for (int q = 0; q < R; ++q) {
                    const uint n = n0 + q;
                    const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
#if FP4
                    sv[q] = l3_e4m3(sb) * SFOLD;
#if LUT
                    l3_e2m1x8_lut(wexp[n * CW + 32 * b + lane], l3_nvfp4_lut, wv[q]);
#else
                    l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv[q]);
#endif
#else
                    sv[q] = l3_e8m0(sb) * SFOLD;
                    for (int j = 0; j < WPL; ++j)
                        l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv[q] + 4 * j);
#endif
                }
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float xv[NV];
#if XH
                        // NVFP4 activations stored as float16 (exact: e2m1 x e4m3, at most 6 significant
                        // bits, between 2^-10 and 2,688): a lane's 8 values in one 16-byte load.
                        const device half* xr = xin + ps[XSEL + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const uint4 u = *(const device uint4*)xr;
                        const float2 h0 = float2(as_type<half2>(u.x)), h1 = float2(as_type<half2>(u.y));
                        const float2 h2 = float2(as_type<half2>(u.z)), h3 = float2(as_type<half2>(u.w));
                        xv[0] = h0.x; xv[1] = h0.y; xv[2] = h1.x; xv[3] = h1.y;
                        xv[4] = h2.x; xv[5] = h2.y; xv[6] = h3.x; xv[7] = h3.y;
#else
                        const device float* xr = xin + ps[XSEL + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const float4 a = *(const device float4*)xr;
                        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
#if NV == 8
                        const float4 c = *(const device float4*)(xr + 4);
                        xv[4] = c.x; xv[5] = c.y; xv[6] = c.z; xv[7] = c.w;
#endif
#endif
                        for (int q = 0; q < R; ++q) {
                            float accum = 0;
#if FP4
                            accum += (xv[0] * wv[q][0] + xv[1] * wv[q][1] + xv[2] * wv[q][2] + xv[3] * wv[q][3]);
                            accum += (xv[4] * wv[q][4] + xv[5] * wv[q][5] + xv[6] * wv[q][6] + xv[7] * wv[q][7]);
#else
                            for (int i = 0; i < NV; ++i) accum += xv[i] * wv[q][i];
#endif
#if FOLD
                            const float tt = sv[q] * accum;
#else
                            const float full = accum * POW;
                            const float tt = sv[q] * full;
#endif
                            res[m][q] = res[m][q] + tt;
                        }
                    }
                }
            }
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const uint pair = ps[10 + m0 + m];
                    for (int q = 0; q < R; ++q) {
                        const float v = simd_sum(res[m][q]);
                        if (lane == uint(q)) raw[pair * 2304 + n0 + q] = v;
                    }
                }
            }
        }
    }

// END PANEL

// MARK: - PANEL_PROMPT2

    const uint tile = threadgroup_position_in_grid.x;
    const uint e = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    uint lo = 0;
    for (uint a = 0, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] < e) a = mid + 1; else z = mid;
        lo = a;
    }
    uint hi = lo;
    for (uint a = lo, z = PAIRS; a < z;) {
        const uint mid = (a + z) / 2;
        if (sorted_experts[mid] <= e) a = mid + 1; else z = mid;
        hi = a;
    }
    if (hi == lo) return;
    const uint M = hi - lo;
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
    const uint n0 = tile * (S * RPS) + sg * RPS;
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
        float res[MC][RPS];
        for (int m = 0; m < MC; ++m)
            for (int q = 0; q < RPS; ++q) res[m][q] = 0.0f;
        for (uint b = 0; b < NBLK; ++b) {
            float xv[MC][NV];
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const device float* xr = xin + sorted_rows[lo + m0 + m] * K + (32 * NV) * b + NV * lane;
                    const float4 a = *(const device float4*)xr;
                    xv[m][0] = a.x; xv[m][1] = a.y; xv[m][2] = a.z; xv[m][3] = a.w;
#if NV == 8
                    const float4 c = *(const device float4*)(xr + 4);
                    xv[m][4] = c.x; xv[m][5] = c.y; xv[m][6] = c.z; xv[m][7] = c.w;
#endif
                }
            }
            for (int q = 0; q < RPS; ++q) {
                const uint n = n0 + q;
                const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
                float wv[NV];
#if FP4
                const float sv = l3_e4m3(sb) * SFOLD;
                l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv);
#else
                const float sv = l3_e8m0(sb) * SFOLD;
                for (int j = 0; j < WPL; ++j)
                    l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv + 4 * j);
#endif
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float accum = 0;
#if FP4
                        accum += (xv[m][0] * wv[0] + xv[m][1] * wv[1] + xv[m][2] * wv[2] + xv[m][3] * wv[3]);
                        accum += (xv[m][4] * wv[4] + xv[m][5] * wv[5] + xv[m][6] * wv[6] + xv[m][7] * wv[7]);
#else
                        for (int i = 0; i < NV; ++i) accum += xv[m][i] * wv[i];
#endif
#if FOLD
                        const float tt = sv * accum;
#else
                        const float full = accum * POW;
                        const float tt = sv * full;
#endif
                        res[m][q] = res[m][q] + tt;
                    }
                }
            }
        }
        for (uint m = 0; m < uint(MC); ++m) {
            if (m < mc) {
                const uint pair = lo + m0 + m;
                for (int q = 0; q < RPS; ++q) {
                    const float v = simd_sum(res[m][q]);
                    if (lane == uint(q)) raw[pair * 2304 + n0 + q] = v;
                }
            }
        }
    }

// END PANEL_PROMPT2

// MARK: - PANEL_GU_SWIGLU

    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
#if INDIRECT
    if (slot >= indirect_grid[1]) return;
#else
    if (slot >= plan[0]) return;
#endif
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4
    const float eo = expert_outer[e];
#endif
#if FP4 && LUT
    threadgroup half2 l3_nvfp4_lut[256];
    {
        const uint tid_ = thread_position_in_threadgroup.x;
        for (uint b_ = tid_; b_ < 256u; b_ += uint(S) * 32u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            l3_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#if FP4
    threadgroup float tpk[S * MC];
    threadgroup uint tnan[S * MC];
#endif
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
#if FP4
        float mpk[MC];
        bool mnan[MC];
        for (int m = 0; m < MC; ++m) {
            mpk[m] = 0.0f;
            mnan[m] = false;
        }
#endif
        for (uint st = 0; st < RPS / R; ++st) {
            const uint n0 = tile * (S * RPS) + sg * RPS + st * R;
            float res[MC][R];
            for (int m = 0; m < MC; ++m)
                for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
            for (uint b = 0; b < NBLK; ++b) {
                float wv[R][NV];
                float sv[R];
                for (int q = 0; q < R; ++q) {
                    const uint n = n0 + q;
                    const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
#if FP4
                    sv[q] = l3_e4m3(sb) * SFOLD;
#if LUT
                    l3_e2m1x8_lut(wexp[n * CW + 32 * b + lane], l3_nvfp4_lut, wv[q]);
#else
                    l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv[q]);
#endif
#else
                    sv[q] = l3_e8m0(sb) * SFOLD;
                    for (int j = 0; j < WPL; ++j)
                        l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv[q] + 4 * j);
#endif
                }
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float xv[NV];
#if XH
                        const device half* xr = xin + ps[2 + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const uint4 u = *(const device uint4*)xr;
                        const float2 h0 = float2(as_type<half2>(u.x)), h1 = float2(as_type<half2>(u.y));
                        const float2 h2 = float2(as_type<half2>(u.z)), h3 = float2(as_type<half2>(u.w));
                        xv[0] = h0.x; xv[1] = h0.y; xv[2] = h1.x; xv[3] = h1.y;
                        xv[4] = h2.x; xv[5] = h2.y; xv[6] = h3.x; xv[7] = h3.y;
#else
                        const device float* xr = xin + ps[2 + m0 + m] * K + (32 * NV) * b + NV * lane;
                        const float4 a = *(const device float4*)xr;
                        xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
#if NV == 8
                        const float4 c = *(const device float4*)(xr + 4);
                        xv[4] = c.x; xv[5] = c.y; xv[6] = c.z; xv[7] = c.w;
#endif
#endif
                        for (int q = 0; q < R; ++q) {
                            float accum = 0;
#if FP4
                            accum += (xv[0] * wv[q][0] + xv[1] * wv[q][1] + xv[2] * wv[q][2] + xv[3] * wv[q][3]);
                            accum += (xv[4] * wv[q][4] + xv[5] * wv[q][5] + xv[6] * wv[q][6] + xv[7] * wv[q][7]);
#else
                            for (int i = 0; i < NV; ++i) accum += xv[i] * wv[q][i];
#endif
#if FOLD
                            const float tt = sv[q] * accum;
#else
                            const float full = accum * POW;
                            const float tt = sv[q] * full;
#endif
                            res[m][q] = res[m][q] + tt;
                        }
                    }
                }
            }
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const uint pair = ps[PAIRS_AT + m0 + m];
                    const uint row_idx = ps[2 + m0 + m];
                    for (int jj = 0; jj < R / 2; ++jj) {
                        const float graw = simd_sum(res[m][2 * jj]);
                        const float uraw = simd_sum(res[m][2 * jj + 1]);
                        if (lane == 0u) {
#if FP4
                            const float scale = row_outer[row_idx] * eo;
                            const float gs = graw * scale;
                            const float us = uraw * scale;
                            const T gq = static_cast<T>(gs);
                            const T uq = static_cast<T>(us);
#else
                            const T gq = static_cast<T>(graw);
                            const T uq = static_cast<T>(uraw);
#endif
                            const float gate = float(gq);
                            const float up = float(uq);
                            const float gcap = static_cast<float>(GATE_CAP);
                            const float ucap = static_cast<float>(UP_CAP);
                            const float t1 = gate / gcap;
                            const float t2 = metal::precise::tanh(t1);
                            const float t3 = gcap * t2;
                            const float y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
                            const float t4 = (gate < 0.0f) ? y : 1.0f - y;
                            const float t5 = t3 * t4;
                            const float t6 = up / ucap;
                            const float t7 = metal::precise::tanh(t6);
                            const float t8 = ucap * t7;
                            const float t9 = t5 * t8;
                            const T mid = static_cast<T>(t9);
                            h[pair * 1152u + (n0 >> 1) + uint(jj)] = mid;
#if FP4
                            const float a = abs(float(mid));
                            mnan[m] = mnan[m] || isnan(a);
                            mpk[m] = max(mpk[m], a);
#endif
                        }
                    }
                }
            }
        }
#if FP4
        if (lane == 0u) {
            for (uint m = 0; m < uint(MC); ++m) {
                tpk[sg * uint(MC) + m] = m < mc ? mpk[m] : 0.0f;
                tnan[sg * uint(MC) + m] = (m < mc && mnan[m]) ? 1u : 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < mc) {
            float best = 0.0f;
            bool any = false;
            for (uint s2 = 0; s2 < uint(S); ++s2) {
                best = max(best, tpk[s2 * uint(MC) + lane]);
                any = any || (tnan[s2 * uint(MC) + lane] != 0u);
            }
            const uint pair = ps[PAIRS_AT + m0 + lane];
            peaks[pair * uint(NTILE) + tile] = any ? NAN : best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }

// END PANEL_GU_SWIGLU

// MARK: - PANEL_DN_QUANT

    const uint tile = threadgroup_position_in_grid.x;
    const uint slot = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
#if INDIRECT
    if (slot >= indirect_grid[1]) return;
#else
    if (slot >= plan[0]) return;
#endif
    const device uint* ps = plan + 1 + slot * PLAN_STRIDE;
    const uint e = ps[0];
    const uint M = ps[1];
    const device uint* wexp = codes + size_t(e) * 2304 * CW;
    const device uchar* sexp = scales + size_t(e) * 2304 * SW;
#if FP4 && LUT
    threadgroup half2 l3_nvfp4_lut[256];
    {
        const uint tid_ = thread_position_in_threadgroup.x;
        for (uint b_ = tid_; b_ < 256u; b_ += uint(S) * 32u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            l3_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
#if FP4
    threadgroup half xs[MC * 1152];
    threadgroup float tpeak[MC];
#else
    threadgroup float xs[MC * 1152];
#endif
    for (uint m0 = 0; m0 < M; m0 += MC) {
        const uint mc = min(uint(MC), M - m0);
#if FP4
        for (uint m = sg; m < mc; m += uint(S)) {
            const uint pair = ps[PAIRS_AT + m0 + m];
            float best = 0.0f;
            bool any = false;
            for (uint i = lane; i < uint(NTILE13); i += 32u) {
                const float v = peaks[pair * uint(NTILE13) + i];
                any = any || isnan(v);
                best = max(best, v);
            }
            best = simd_max(best);
            any = simd_any(any);
            if (lane == 0u) {
                const float pk = any ? NAN : best;
                tpeak[m] = pk;
                if (tile == 0u) mid_outer[pair] = pk / 1536.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        for (uint m = 0; m < mc; ++m) {
            const uint pair = ps[PAIRS_AT + m0 + m];
#if FP4
            const float peak = tpeak[m];
#else
            const float peak = 0.0f;
#endif
            for (uint g = sg; g < 36u; g += uint(S)) {
                const uint i = 32u * g + lane;
                const float hv = float(h[pair * 1152u + i]);
                const float qv = fused_quantize<bool(FP4)>(hv, peak, lane);
#if FP4
                xs[m * 1152u + i] = static_cast<half>(qv);
#else
                xs[m * 1152u + i] = qv;
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = 0; st < RPS / R; ++st) {
            const uint n0 = tile * (S * RPS) + sg * RPS + st * R;
            float res[MC][R];
            for (int m = 0; m < MC; ++m)
                for (int q = 0; q < R; ++q) res[m][q] = 0.0f;
            for (uint b = 0; b < NBLK; ++b) {
#if HALF_LAST
                if (b == NBLK - 1 && lane >= 16) break;
#endif
                float wv[R][NV];
                float sv[R];
                for (int q = 0; q < R; ++q) {
                    const uint n = n0 + q;
                    const uint sb = sexp[n * SW + (32 / SPL) * b + lane / SPL];
#if FP4
                    sv[q] = l3_e4m3(sb) * SFOLD;
#if LUT
                    l3_e2m1x8_lut(wexp[n * CW + 32 * b + lane], l3_nvfp4_lut, wv[q]);
#else
                    l3_e2m1x8(wexp[n * CW + 32 * b + lane], wv[q]);
#endif
#else
                    sv[q] = l3_e8m0(sb) * SFOLD;
                    for (int j = 0; j < WPL; ++j)
                        l3_e4m3x4(wexp[n * CW + (32 * WPL) * b + WPL * lane + j], wv[q] + 4 * j);
#endif
                }
                for (uint m = 0; m < uint(MC); ++m) {
                    if (m < mc) {
                        float xv[NV];
                        const uint xoff = m * 1152u + (32u * uint(NV)) * b + uint(NV) * lane;
                        for (int i = 0; i < NV; ++i) xv[i] = float(xs[xoff + uint(i)]);
                        for (int q = 0; q < R; ++q) {
                            float accum = 0;
#if FP4
                            accum += (xv[0] * wv[q][0] + xv[1] * wv[q][1] + xv[2] * wv[q][2] + xv[3] * wv[q][3]);
                            accum += (xv[4] * wv[q][4] + xv[5] * wv[q][5] + xv[6] * wv[q][6] + xv[7] * wv[q][7]);
#else
                            for (int i = 0; i < NV; ++i) accum += xv[i] * wv[q][i];
#endif
#if FOLD
                            const float tt = sv[q] * accum;
#else
                            const float full = accum * POW;
                            const float tt = sv[q] * full;
#endif
                            res[m][q] = res[m][q] + tt;
                        }
                    }
                }
            }
            for (uint m = 0; m < uint(MC); ++m) {
                if (m < mc) {
                    const uint pair = ps[PAIRS_AT + m0 + m];
                    for (int q = 0; q < R; ++q) {
                        const float v = simd_sum(res[m][q]);
                        if (lane == uint(q)) raw[pair * 2304u + n0 + uint(q)] = v;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

// END PANEL_DN_QUANT

// MARK: - _inputs_route_plan_source.src

    // Flush every thread's writes to logits/values/outer to device scope, synchronize the
    // threadgroup, then fence before thread 0 increments the completion counter.
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
    threadgroup_barrier(mem_flags::mem_device);
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
    if (t == 0u) {
        const uint zero_guard = done_seed[1];
        const uint prev = atomic_fetch_add_explicit(&done[0], 1u, memory_order_relaxed);
        const uint won = (prev == 31u + zero_guard) ? 1u : 0u;
#if defined(__HAVE_ATOMIC_FENCE__)
        if (won != 0u) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
#endif
        is_last_tg[0] = won;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (is_last_tg[0] == 0u) return;
#if defined(__HAVE_ATOMIC_FENCE__)
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif

// END _inputs_route_plan_source.src

// MARK: - _V2_HELPERS

// 4-step butterfly reduction within each 16-lane half-simdgroup (lanes 0..15 and 16..31
// stay strictly isolated because every XOR mask is < 16).
inline float mtplx_v2_sum16(float v) {
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

// Branchless unpack of 8 E2M1 nibbles (raw table values: e2m1 * 2^-14) into two float4s.
inline void mtplx_v2_e2m1x8(uint w, thread float4& lo, thread float4& hi) {
    const float2 f04 = float2(as_type<half2>(((w & 0x00070007u) << 9) | ((w & 0x00080008u) << 12)));
    const float2 f15 = float2(as_type<half2>(((w & 0x00700070u) << 5) | ((w & 0x00800080u) << 8)));
    const float2 f26 = float2(as_type<half2>(((w & 0x07000700u) << 1) | ((w & 0x08000800u) << 4)));
    const float2 f37 = float2(as_type<half2>(((w & 0x70007000u) >> 3) | (w & 0x80008000u)));
    lo = float4(f04.x, f15.x, f26.x, f37.x);
    hi = float4(f04.y, f15.y, f26.y, f37.y);
}

// 256-entry threadgroup byte LUT unpack of 8 E2M1 nibbles (bit-identical to mtplx_v2_e2m1x8).
inline void mtplx_v2_e2m1x8_lut(uint w, threadgroup const half2* lut,
                                thread float4& lo, thread float4& hi) {
    const float2 p0 = float2(lut[w & 0xFFu]);
    const float2 p1 = float2(lut[(w >> 8) & 0xFFu]);
    const float2 p2 = float2(lut[(w >> 16) & 0xFFu]);
    const float2 p3 = float2(lut[w >> 24]);
    lo = float4(p0.x, p0.y, p1.x, p1.y);
    hi = float4(p2.x, p2.y, p3.x, p3.y);
}

// Branchless unpack of 4 E4M3 bytes (raw table values: e4m3 * 2^-8) into one float4.
inline float4 mtplx_v2_e4m3x4(uint w) {
    const float2 f02 = float2(as_type<half2>(((w & 0x007F007Fu) << 7) | ((w & 0x00800080u) << 8)));
    const float2 f13 = float2(as_type<half2>(((w & 0x7F007F00u) >> 1) | (w & 0x80008000u)));
    return float4(f02.x, f13.x, f02.y, f13.y);
}

// Folded NVFP4 block scale: l3_e4m3(b) * 16384.0f == l3_e4m3_raw(b) * 2^22 (bit-exact in FP32).
inline float mtplx_v2_nvfp4_scale(uint b) {
    return float(as_type<half>(ushort(((b & 127u) << 7) | ((b & 128u) << 8)))) * 4194304.0f;
}

// Folded MXFP8 block scale: l3_e8m0(b) * 256.0f.
inline float mtplx_v2_mxfp8_scale(uint b) {
    return l3_e8m0(b) * 256.0f;
}

// Load 8 contiguous half activations (16-byte aligned) as two float4s.
inline void mtplx_v2_load_x8_half(const device half* p, thread float4& x0, thread float4& x1) {
    const uint4 u = *(const device uint4*)(p);
    x0 = float4(float2(as_type<half2>(u.x)), float2(as_type<half2>(u.y)));
    x1 = float4(float2(as_type<half2>(u.z)), float2(as_type<half2>(u.w)));
}

// Load 8 contiguous float activations (16-byte aligned) as two float4s.
inline void mtplx_v2_load_x8_float(const device float* p, thread float4& x0, thread float4& x1) {
    x0 = *(const device float4*)(p);
    x1 = *(const device float4*)(p + 4u);
}

// Exact capped SwiGLU returning stream type T (matches expert_fusion.SWIGLU statements).
template <typename T>
inline T mtplx_v2_capped_swiglu(T gq, T uq, float gcap, float ucap) {
    const float gate = float(gq);
    const float up = float(uq);
    const float t1 = gate / gcap;
    const float t2 = metal::precise::tanh(t1);
    const float t3 = gcap * t2;
    const float y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
    const float t4 = (gate < 0.0f) ? y : 1.0f - y;
    const float t5 = t3 * t4;
    const float t6 = up / ucap;
    const float t7 = metal::precise::tanh(t6);
    const float t8 = ucap * t7;
    const float t9 = t5 * t8;
    return static_cast<T>(t9);
}

// END _V2_HELPERS

// MARK: - ROUTE_GROUP_V2

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup uint pe[W * 8];
    threadgroup uint cnt_e[128];
    threadgroup uint tile_base_e[128];
    threadgroup uint total_tiles_tg[1];
    for (uint r = sg; r < uint(W); r += 8u) {
        uint ex;
        float pr;
        l3_route_row(logits + r * 128u, bias, rconsts[0], rconsts[1], lane, ex, pr);
        if (lane < 8u) {
            pe[r * 8u + lane] = ex;
            experts[r * 8u + lane] = ex;
            prob[r * 8u + lane] = pr;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        uint c = 0u;
        for (uint i = 0u; i < uint(W) * 8u; ++i) {
            c += (pe[i] == tid) ? 1u : 0u;
        }
        cnt_e[tid] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint tc[4];
        uint mine = 0u;
        for (uint q = 0u; q < 4u; ++q) {
            const uint c = cnt_e[4u * lane + q];
            tc[q] = (c + uint(BM) - 1u) / uint(BM);
            mine += tc[q];
        }
        uint base = simd_prefix_exclusive_sum(mine);
        const uint total_tiles = simd_sum(mine);
        for (uint q = 0u; q < 4u; ++q) {
            const uint e = 4u * lane + q;
            tile_base_e[e] = base;
            const uint c = cnt_e[e];
            for (uint t = 0u; t < tc[q]; ++t) {
                const uint rem = c - t * uint(BM);
                tile_exp[base + t] = e;
                tile_cnt[base + t] = rem < uint(BM) ? rem : uint(BM);
            }
            base += tc[q];
        }
        if (lane == 0u) {
            total_tiles_tg[0] = total_tiles;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total_tiles = total_tiles_tg[0];
    for (uint t = total_tiles + tid; t < uint(MAX_TILES); t += 256u) {
        tile_exp[t] = 0xFFFFFFFFu;
        tile_cnt[t] = 0u;
    }
    for (uint p = tid; p < uint(W) * 8u; p += 256u) {
        const uint e = pe[p];
        uint pos = 0u;
        for (uint q = 0u; q < p; ++q) {
            pos += (pe[q] == e) ? 1u : 0u;
        }
        const uint t_off = pos / uint(BM);
        const uint m_off = pos % uint(BM);
        tile_picks[(tile_base_e[e] + t_off) * uint(BM) + m_off] = p;
    }

// END ROUTE_GROUP_V2

// MARK: - UP_SWIGLU_V2

    const uint tile_idx = threadgroup_position_in_grid.y;
    const uint e = tile_exp[tile_idx];
    if (e == 0xFFFFFFFFu) return;
    const uint cnt = tile_cnt[tile_idx];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const uint mid_row = (threadgroup_position_in_grid.x * 4u + sg) * 2u + half_sg;
    const uint gate_row = 2u * mid_row;
    const uint up_row = gate_row + 1u;
#if FP4
    constexpr uint CW = 288u;
    constexpr uint SW = 144u;
    const float eo = expert_outer[e];
#else
    constexpr uint CW = 576u;
    constexpr uint SW = 72u;
#endif
    const device uint* wgate = codes + (size_t(e) * 2304u + gate_row) * CW;
    const device uint* wup = codes + (size_t(e) * 2304u + up_row) * CW;
    const device uchar* sgate = scales + (size_t(e) * 2304u + gate_row) * SW;
    const device uchar* sup = scales + (size_t(e) * 2304u + up_row) * SW;
#if FP4 && LUT
    threadgroup half2 v2_nvfp4_lut[256];
    {
        const uint tid_ = sg * 32u + lane;
        for (uint b_ = tid_; b_ < 256u; b_ += 128u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            v2_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    const device uint* tp = tile_picks + tile_idx * uint(BM);
    if (cnt == 1u) {
        const uint p0 = tp[0];
        const uint r0 = p0 >> 3;
        const uint xbase = r0 * 2304u + sub * 16u;
        float ag0 = 0.0f;
        float au0 = 0.0f;
        for (uint b = 0u; b < 9u; ++b) {
            const uint xoff = xbase + b * 256u;
#if FP4
            const float sc_g = mtplx_v2_nvfp4_scale(sgate[b * 16u + sub]);
            const float sc_u = mtplx_v2_nvfp4_scale(sup[b * 16u + sub]);
            const uint2 gw = *(const device uint2*)(wgate + b * 32u + sub * 2u);
            const uint2 uw = *(const device uint2*)(wup + b * 32u + sub * 2u);
#else
            const float sc_g = mtplx_v2_mxfp8_scale(sgate[b * 8u + (sub >> 1)]);
            const float sc_u = mtplx_v2_mxfp8_scale(sup[b * 8u + (sub >> 1)]);
            const uint4 gw = *(const device uint4*)(wgate + b * 64u + sub * 4u);
            const uint4 uw = *(const device uint4*)(wup + b * 64u + sub * 4u);
#endif
            float4 x0, x1, f0, f1;
#if XH
            mtplx_v2_load_x8_half(xin + xoff, x0, x1);
#else
            mtplx_v2_load_x8_float(xin + xoff, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(gw.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(gw.x);
            f1 = mtplx_v2_e4m3x4(gw.y);
#endif
            ag0 = metal::fma(sc_g, metal::dot(x0, f0) + metal::dot(x1, f1), ag0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(uw.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(uw.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(uw.x);
            f1 = mtplx_v2_e4m3x4(uw.y);
#endif
            au0 = metal::fma(sc_u, metal::dot(x0, f0) + metal::dot(x1, f1), au0);
#if XH
            mtplx_v2_load_x8_half(xin + xoff + 8u, x0, x1);
#else
            mtplx_v2_load_x8_float(xin + xoff + 8u, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(gw.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(gw.z);
            f1 = mtplx_v2_e4m3x4(gw.w);
#endif
            ag0 = metal::fma(sc_g, metal::dot(x0, f0) + metal::dot(x1, f1), ag0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(uw.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(uw.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(uw.z);
            f1 = mtplx_v2_e4m3x4(uw.w);
#endif
            au0 = metal::fma(sc_u, metal::dot(x0, f0) + metal::dot(x1, f1), au0);
        }
        const float graw = mtplx_v2_sum16(ag0);
        const float uraw = mtplx_v2_sum16(au0);
        if (sub == 0u) {
#if FP4
            const float scale = row_outer[r0] * eo;
            const T gq = static_cast<T>(graw * scale);
            const T uq = static_cast<T>(uraw * scale);
#else
            const T gq = static_cast<T>(graw);
            const T uq = static_cast<T>(uraw);
#endif
            h[p0 * 1152u + mid_row] = mtplx_v2_capped_swiglu<T>(
                gq, uq, static_cast<float>(GATE_CAP), static_cast<float>(UP_CAP));
        }
    } else {
        uint m_off[BM];
        float ag[BM];
        float au[BM];
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            m_off[m] = (m < cnt) ? ((tp[m] >> 3) * 2304u + sub * 16u) : 0u;
            ag[m] = 0.0f;
            au[m] = 0.0f;
        }
        for (uint b = 0u; b < 9u; ++b) {
#if FP4
            const float sc_g = mtplx_v2_nvfp4_scale(sgate[b * 16u + sub]);
            const float sc_u = mtplx_v2_nvfp4_scale(sup[b * 16u + sub]);
            const uint2 gw = *(const device uint2*)(wgate + b * 32u + sub * 2u);
            const uint2 uw = *(const device uint2*)(wup + b * 32u + sub * 2u);
#else
            const float sc_g = mtplx_v2_mxfp8_scale(sgate[b * 8u + (sub >> 1)]);
            const float sc_u = mtplx_v2_mxfp8_scale(sup[b * 8u + (sub >> 1)]);
            const uint4 gw = *(const device uint4*)(wgate + b * 64u + sub * 4u);
            const uint4 uw = *(const device uint4*)(wup + b * 64u + sub * 4u);
#endif
            float4 fg0, fg1, fu0, fu1;
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.x, v2_nvfp4_lut, fg0, fg1);
            mtplx_v2_e2m1x8_lut(uw.x, v2_nvfp4_lut, fu0, fu1);
#else
            mtplx_v2_e2m1x8(gw.x, fg0, fg1);
            mtplx_v2_e2m1x8(uw.x, fu0, fu1);
#endif
#else
            fg0 = mtplx_v2_e4m3x4(gw.x);
            fg1 = mtplx_v2_e4m3x4(gw.y);
            fu0 = mtplx_v2_e4m3x4(uw.x);
            fu1 = mtplx_v2_e4m3x4(uw.y);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(xin + m_off[m] + b * 256u, x0, x1);
#else
                    mtplx_v2_load_x8_float(xin + m_off[m] + b * 256u, x0, x1);
#endif
                    ag[m] = metal::fma(sc_g, metal::dot(x0, fg0) + metal::dot(x1, fg1), ag[m]);
                    au[m] = metal::fma(sc_u, metal::dot(x0, fu0) + metal::dot(x1, fu1), au[m]);
                }
            }
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(gw.y, v2_nvfp4_lut, fg0, fg1);
            mtplx_v2_e2m1x8_lut(uw.y, v2_nvfp4_lut, fu0, fu1);
#else
            mtplx_v2_e2m1x8(gw.y, fg0, fg1);
            mtplx_v2_e2m1x8(uw.y, fu0, fu1);
#endif
#else
            fg0 = mtplx_v2_e4m3x4(gw.z);
            fg1 = mtplx_v2_e4m3x4(gw.w);
            fu0 = mtplx_v2_e4m3x4(uw.z);
            fu1 = mtplx_v2_e4m3x4(uw.w);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(xin + m_off[m] + b * 256u + 8u, x0, x1);
#else
                    mtplx_v2_load_x8_float(xin + m_off[m] + b * 256u + 8u, x0, x1);
#endif
                    ag[m] = metal::fma(sc_g, metal::dot(x0, fg0) + metal::dot(x1, fg1), ag[m]);
                    au[m] = metal::fma(sc_u, metal::dot(x0, fu0) + metal::dot(x1, fu1), au[m]);
                }
            }
        }
        float my_g = 0.0f;
        float my_u = 0.0f;
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            if (m < cnt) {
                const float gv = mtplx_v2_sum16(ag[m]);
                const float uv = mtplx_v2_sum16(au[m]);
                if (sub == m) {
                    my_g = gv;
                    my_u = uv;
                }
            }
        }
        if (sub < cnt) {
            const uint p = tp[sub];
#if FP4
            const uint r = p >> 3;
            const float scale = row_outer[r] * eo;
            const T gq = static_cast<T>(my_g * scale);
            const T uq = static_cast<T>(my_u * scale);
#else
            const T gq = static_cast<T>(my_g);
            const T uq = static_cast<T>(my_u);
#endif
            h[p * 1152u + mid_row] = mtplx_v2_capped_swiglu<T>(
                gq, uq, static_cast<float>(GATE_CAP), static_cast<float>(UP_CAP));
        }
    }

// END UP_SWIGLU_V2

// MARK: - MID_QUANT_V2

    const uint pair = threadgroup_position_in_grid.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const device T* hrow = h + pair * 1152u;
#if FP4
    threadgroup float scratch[12];
    float hv[3];
    float local = 0.0f;
    bool nan_seen = false;
    #pragma unroll
    for (uint c = 0u; c < 3u; ++c) {
        const uint idx = (c * 12u + sg) * 32u + lane;
        const float v = float(hrow[idx]);
        hv[c] = v;
        const float a = abs(v);
        nan_seen = nan_seen || isnan(a);
        local = max(local, a);
    }
    const float peak = fused_row_peak_fast(local, nan_seen, scratch, sg, lane, 12u);
    if (sg == 0u && lane == 0u) {
        mid_outer[pair] = peak / 1536.0f;
    }
    #pragma unroll
    for (uint c = 0u; c < 3u; ++c) {
        const uint idx = (c * 12u + sg) * 32u + lane;
        const float q = fused_quantize<true>(hv[c], peak, lane);
#if XH
        mid_q[pair * 1152u + idx] = static_cast<half>(q);
#else
        mid_q[pair * 1152u + idx] = q;
#endif
    }
#else
    #pragma unroll
    for (uint c = 0u; c < 3u; ++c) {
        const uint idx = (c * 12u + sg) * 32u + lane;
        const float v = float(hrow[idx]);
        mid_q[pair * 1152u + idx] = fused_quantize<false>(v, 0.0f, lane);
    }
#endif

// END MID_QUANT_V2

// MARK: - DOWN_V2

    const uint tile_idx = threadgroup_position_in_grid.y;
    const uint e = tile_exp[tile_idx];
    if (e == 0xFFFFFFFFu) return;
    const uint cnt = tile_cnt[tile_idx];
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint half_sg = lane >> 4;
    const uint sub = lane & 15u;
    const uint row0 = (threadgroup_position_in_grid.x * 4u + sg) * 4u + half_sg * 2u;
    const uint row1 = row0 + 1u;
#if FP4
    constexpr uint CW = 144u;
    constexpr uint SW = 72u;
#else
    constexpr uint CW = 288u;
    constexpr uint SW = 36u;
#endif
    const device uint* w0 = codes + (size_t(e) * 2304u + row0) * CW;
    const device uint* w1 = codes + (size_t(e) * 2304u + row1) * CW;
    const device uchar* s0 = scales + (size_t(e) * 2304u + row0) * SW;
    const device uchar* s1 = scales + (size_t(e) * 2304u + row1) * SW;
#if FP4 && LUT
    threadgroup half2 v2_nvfp4_lut[256];
    {
        const uint tid_ = sg * 32u + lane;
        for (uint b_ = tid_; b_ < 256u; b_ += 128u) {
            const uint lo_ = b_ & 0xFu;
            const uint hi_ = b_ >> 4;
            const ushort hlo_ = ushort(((lo_ & 7u) << 9) | ((lo_ & 8u) << 12));
            const ushort hhi_ = ushort(((hi_ & 7u) << 9) | ((hi_ & 8u) << 12));
            v2_nvfp4_lut[b_] = half2(as_type<half>(hlo_), as_type<half>(hhi_));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    const device uint* tp = tile_picks + tile_idx * uint(BM);
    if (cnt == 1u) {
        const uint p0 = tp[0];
        const uint xbase = p0 * 1152u + sub * 16u;
        float a0 = 0.0f;
        float a1 = 0.0f;
        #pragma unroll
        for (uint b = 0u; b < 4u; ++b) {
            const uint xoff = xbase + b * 256u;
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[b * 16u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[b * 16u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + b * 32u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + b * 32u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[b * 8u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[b * 8u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + b * 64u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + b * 64u + sub * 4u);
#endif
            float4 x0, x1, f0, f1;
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.x);
            f1 = mtplx_v2_e4m3x4(dw0.y);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.x);
            f1 = mtplx_v2_e4m3x4(dw1.y);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff + 8u, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff + 8u, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.z);
            f1 = mtplx_v2_e4m3x4(dw0.w);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.z);
            f1 = mtplx_v2_e4m3x4(dw1.w);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
        }
        if (sub < 8u) {
            const uint xoff = xbase + 1024u;
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[64u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[64u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + 128u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + 128u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[32u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[32u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + 256u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + 256u + sub * 4u);
#endif
            float4 x0, x1, f0, f1;
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.x);
            f1 = mtplx_v2_e4m3x4(dw0.y);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.x, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.x);
            f1 = mtplx_v2_e4m3x4(dw1.y);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
#if XH
            mtplx_v2_load_x8_half(mid_q + xoff + 8u, x0, x1);
#else
            mtplx_v2_load_x8_float(mid_q + xoff + 8u, x0, x1);
#endif
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw0.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw0.z);
            f1 = mtplx_v2_e4m3x4(dw0.w);
#endif
            a0 = metal::fma(sc0, metal::dot(x0, f0) + metal::dot(x1, f1), a0);
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f0, f1);
#else
            mtplx_v2_e2m1x8(dw1.y, f0, f1);
#endif
#else
            f0 = mtplx_v2_e4m3x4(dw1.z);
            f1 = mtplx_v2_e4m3x4(dw1.w);
#endif
            a1 = metal::fma(sc1, metal::dot(x0, f0) + metal::dot(x1, f1), a1);
        }
        const float v0 = mtplx_v2_sum16(a0);
        const float v1 = mtplx_v2_sum16(a1);
        if (sub == 0u) {
            *(device float2*)(raw + p0 * 2304u + row0) = float2(v0, v1);
        }
    } else {
        uint m_off[BM];
        float a0[BM];
        float a1[BM];
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            m_off[m] = (m < cnt) ? (tp[m] * 1152u + sub * 16u) : 0u;
            a0[m] = 0.0f;
            a1[m] = 0.0f;
        }
        for (uint b = 0u; b < 4u; ++b) {
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[b * 16u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[b * 16u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + b * 32u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + b * 32u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[b * 8u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[b * 8u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + b * 64u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + b * 64u + sub * 4u);
#endif
            float4 f00, f01, f10, f11;
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.x, f00, f01);
            mtplx_v2_e2m1x8(dw1.x, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.x);
            f01 = mtplx_v2_e4m3x4(dw0.y);
            f10 = mtplx_v2_e4m3x4(dw1.x);
            f11 = mtplx_v2_e4m3x4(dw1.y);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + b * 256u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + b * 256u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.y, f00, f01);
            mtplx_v2_e2m1x8(dw1.y, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.z);
            f01 = mtplx_v2_e4m3x4(dw0.w);
            f10 = mtplx_v2_e4m3x4(dw1.z);
            f11 = mtplx_v2_e4m3x4(dw1.w);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + b * 256u + 8u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + b * 256u + 8u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
        }
        if (sub < 8u) {
#if FP4
            const float sc0 = mtplx_v2_nvfp4_scale(s0[64u + sub]);
            const float sc1 = mtplx_v2_nvfp4_scale(s1[64u + sub]);
            const uint2 dw0 = *(const device uint2*)(w0 + 128u + sub * 2u);
            const uint2 dw1 = *(const device uint2*)(w1 + 128u + sub * 2u);
#else
            const float sc0 = mtplx_v2_mxfp8_scale(s0[32u + (sub >> 1)]);
            const float sc1 = mtplx_v2_mxfp8_scale(s1[32u + (sub >> 1)]);
            const uint4 dw0 = *(const device uint4*)(w0 + 256u + sub * 4u);
            const uint4 dw1 = *(const device uint4*)(w1 + 256u + sub * 4u);
#endif
            float4 f00, f01, f10, f11;
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.x, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.x, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.x, f00, f01);
            mtplx_v2_e2m1x8(dw1.x, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.x);
            f01 = mtplx_v2_e4m3x4(dw0.y);
            f10 = mtplx_v2_e4m3x4(dw1.x);
            f11 = mtplx_v2_e4m3x4(dw1.y);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + 1024u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + 1024u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
#if FP4
#if LUT
            mtplx_v2_e2m1x8_lut(dw0.y, v2_nvfp4_lut, f00, f01);
            mtplx_v2_e2m1x8_lut(dw1.y, v2_nvfp4_lut, f10, f11);
#else
            mtplx_v2_e2m1x8(dw0.y, f00, f01);
            mtplx_v2_e2m1x8(dw1.y, f10, f11);
#endif
#else
            f00 = mtplx_v2_e4m3x4(dw0.z);
            f01 = mtplx_v2_e4m3x4(dw0.w);
            f10 = mtplx_v2_e4m3x4(dw1.z);
            f11 = mtplx_v2_e4m3x4(dw1.w);
#endif
            #pragma unroll
            for (uint m = 0u; m < uint(BM); ++m) {
                if (m < cnt) {
                    float4 x0, x1;
#if XH
                    mtplx_v2_load_x8_half(mid_q + m_off[m] + 1024u + 8u, x0, x1);
#else
                    mtplx_v2_load_x8_float(mid_q + m_off[m] + 1024u + 8u, x0, x1);
#endif
                    a0[m] = metal::fma(sc0, metal::dot(x0, f00) + metal::dot(x1, f01), a0[m]);
                    a1[m] = metal::fma(sc1, metal::dot(x0, f10) + metal::dot(x1, f11), a1[m]);
                }
            }
        }
        float my_v0 = 0.0f;
        float my_v1 = 0.0f;
        #pragma unroll
        for (uint m = 0u; m < uint(BM); ++m) {
            if (m < cnt) {
                const float v0 = mtplx_v2_sum16(a0[m]);
                const float v1 = mtplx_v2_sum16(a1[m]);
                if (sub == m) {
                    my_v0 = v0;
                    my_v1 = v1;
                }
            }
        }
        if (sub < cnt) {
            const uint p = tp[sub];
            *(device float2*)(raw + p * 2304u + row0) = float2(my_v0, my_v1);
        }
    }

// END DOWN_V2
