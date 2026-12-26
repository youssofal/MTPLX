// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of expert_fusion.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - HEADER

inline float fused_e4m3(float x) {
    float a = min(abs(x), 448.0f);
    float unit = ldexp(1.0f, max(-9, ilogb(max(a, 0.015625f)) - 3));
    return copysign(rint(a / unit) * unit, x);
}
inline float fused_e2m1(float x) {
    float a = abs(x);
    float y = a > 5 ? 6 : a >= 3.5f ? 4 : a > 2.5f ? 3 : a >= 1.75f ? 2 :
              a > 1.25f ? 1.5f : a >= .75f ? 1 : a > .25f ? .5f : 0;
    return copysign(y, x);
}
// One element of activations.expert_inputs; the element's lane is its index mod 32.
template <bool NVFP4>
inline float fused_quantize(float x, float peak, uint lane) {
    if (NVFP4) {
        float outer = peak / 1536.0f;
        uint first = lane & 16u;
        float top = abs(x);
        for (uint d = 1; d < 16; d *= 2)
            top = max(top, simd_shuffle_xor(top, d));
        float encoder = peak > 0 ? 1536.0f / peak : 0;
        float s6 = fused_e4m3(top * (encoder / 6.0f));
        float s4 = fused_e4m3(top * (encoder / 4.0f));
        float a = s6 == 0 ? 0 : fused_e2m1(x / (s6 * outer)) * s6;
        float b = s4 == 0 ? 0 : fused_e2m1(x / (s4 * outer)) * s4;
        float ae = abs(a * outer - x), be = abs(b * outer - x);
        for (uint d = 1; d < 16; d *= 2) {
            ae += simd_shuffle_xor(ae, d);
            be += simd_shuffle_xor(be, d);
        }
        return simd_shuffle(be, first) < simd_shuffle(ae, first) ? b : a;
    } else {
        float top = simd_max(abs(x));
        float scale = top > 0 ? exp2(ceil(log2(top / 448.0f))) : 1.0f;
        return fused_e4m3(x / scale) * scale;
    }
}
// Row maximum of |x| as MLX's max reduce returns it: any NaN makes it NaN.
inline float fused_row_peak(float local, bool nan_seen, threadgroup float* scratch,
                            uint simd, uint lane, uint simds) {
    float m = simd_max(local);
    bool n = simd_any(nan_seen);
    if (lane == 0) scratch[simd] = n ? NAN : m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float peak = 0;
    bool any = false;
    for (uint s = 0; s < simds; ++s) {
        any = any || isnan(scratch[s]);
        peak = max(peak, scratch[s]);
    }
    return any ? NAN : peak;
}
// MLX sort order: a before b when a < b, a number before NaN, then the lower index.
inline bool fused_before(float a, uint ia, float b, uint ib) {
    bool an = isnan(a), bn = isnan(b);
    bool less = (an || bn) ? (!an && bn) : (a < b);
    bool more = (an || bn) ? (!bn && an) : (b < a);
    return less || (!more && ia < ib);
}
// High-occupancy single-simd reduction of per-simdgroup row maxima (simds <= 32, exact NaN handling).
inline float fused_row_peak_fast(float local, bool nan_seen, threadgroup float* scratch,
                                 uint simd, uint lane, uint simds) {
    float m = simd_max(local);
    bool n = simd_any(nan_seen);
    if (simds == 1u)
        return n ? NAN : m;
    if (lane == 0u)
        scratch[simd] = n ? NAN : m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sv = lane < simds ? scratch[lane] : 0.0f;
    bool any = simd_any(isnan(sv));
    float peak = simd_max(sv);
    return any ? NAN : peak;
}
// Vectorized 4-element quantization bit-identical to fused_quantize (1 lane per element):
// 4 consecutive threads hold one 16-element NVFP4 block (exact same binary reduction tree as
// simd_shuffle_xor d=1,2,4,8); 8 consecutive threads hold one 32-element MXFP8 block.
template <bool NVFP4>
inline float4 fused_quantize4(float4 v, float peak, uint lane) {
    float top = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w)));
    if (NVFP4) {
        float outer = peak / 1536.0f;
        top = max(top, simd_shuffle_xor(top, 1u));
        top = max(top, simd_shuffle_xor(top, 2u));
        float encoder = peak > 0.0f ? 1536.0f / peak : 0.0f;
        float s6 = fused_e4m3(top * (encoder / 6.0f));
        float s4 = fused_e4m3(top * (encoder / 4.0f));
        float d6 = s6 * outer;
        float d4 = s4 * outer;
        float4 a = s6 == 0.0f ? float4(0.0f) : float4(
            fused_e2m1(v.x / d6) * s6,
            fused_e2m1(v.y / d6) * s6,
            fused_e2m1(v.z / d6) * s6,
            fused_e2m1(v.w / d6) * s6);
        float4 b = s4 == 0.0f ? float4(0.0f) : float4(
            fused_e2m1(v.x / d4) * s4,
            fused_e2m1(v.y / d4) * s4,
            fused_e2m1(v.z / d4) * s4,
            fused_e2m1(v.w / d4) * s4);
        float ae0 = abs(a.x * outer - v.x), ae1 = abs(a.y * outer - v.y),
              ae2 = abs(a.z * outer - v.z), ae3 = abs(a.w * outer - v.w);
        float be0 = abs(b.x * outer - v.x), be1 = abs(b.y * outer - v.y),
              be2 = abs(b.z * outer - v.z), be3 = abs(b.w * outer - v.w);
        float ae = (ae0 + ae1) + (ae2 + ae3);
        float be = (be0 + be1) + (be2 + be3);
        ae += simd_shuffle_xor(ae, 1u);
        be += simd_shuffle_xor(be, 1u);
        ae += simd_shuffle_xor(ae, 2u);
        be += simd_shuffle_xor(be, 2u);
        uint first = lane & ~3u;
        return simd_shuffle(be, first) < simd_shuffle(ae, first) ? b : a;
    } else {
        (void)peak;
        (void)lane;
        top = max(top, simd_shuffle_xor(top, 1u));
        top = max(top, simd_shuffle_xor(top, 2u));
        top = max(top, simd_shuffle_xor(top, 4u));
        float scale = top > 0.0f ? exp2(ceil(log2(top / 448.0f))) : 1.0f;
        return float4(
            fused_e4m3(v.x / scale) * scale,
            fused_e4m3(v.y / scale) * scale,
            fused_e4m3(v.z / scale) * scale,
            fused_e4m3(v.w / scale) * scale);
    }
}
template <typename T>
inline float fused_capped_swiglu(T gq, T uq, float gcap, float ucap) {
    float gate = float(gq);
    float up = float(uq);
    float t1 = gate / gcap;
    float t2 = metal::precise::tanh(t1);
    float t3 = gcap * t2;
    float y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
    float t4 = (gate < 0.0f) ? y : 1.0f - y;
    float t5 = t3 * t4;
    float t6 = up / ucap;
    float t7 = metal::precise::tanh(t6);
    float t8 = ucap * t7;
    float t9 = t5 * t8;
    T m = static_cast<T>(t9);
    return float(m);
}
inline float fused_combine_step(float acc, float q, float pr) {
    float w = q * pr;
    float u = w + 0.0f;
    return u + acc;
}
template <typename T>
struct alignas(16) MtplxVec8 {
    static_assert(sizeof(T) == 2, "MtplxVec8 requires 16-bit elements");
    vec<T, 4> lo;
    vec<T, 4> hi;
};

// END HEADER

// MARK: - INPUTS

    uint row = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
    float v[E];
    float local = 0;
    bool nan_seen = false;
    for (int c = 0; c < E; ++c) {
        uint i = row * W + c * THREADS + t;
        v[c] = float(x[i]);
        router_in[i] = v[c];
        float a = abs(v[c]);
        nan_seen = nan_seen || isnan(a);
        local = max(local, a);
    }
#if FP4
    float peak = fused_row_peak(local, nan_seen, scratch, simd, lane, THREADS / 32);
    if (t == 0) outer[row] = peak / 1536.0f;
#else
    float peak = 0.0f;
#endif
    for (int c = 0; c < E; ++c)
#ifdef OPERAND
        values[row * W + c * THREADS + t] = static_cast<OPERAND>(fused_quantize<bool(FP4)>(v[c], peak, lane));
#else
        values[row * W + c * THREADS + t] = fused_quantize<bool(FP4)>(v[c], peak, lane);
#endif

// END INPUTS

// MARK: - ROUTE

    uint row = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_simdgroup;
    float s[SLOTS], key[SLOTS];
    bool taken[SLOTS];
    for (int i = 0; i < SLOTS; ++i) {
        uint e = i * 32 + lane;
        float z = router[row * (SLOTS * 32) + e];
#if ROUTE_SCORES
        s[i] = z;
#else
        float y = 1 / (1 + metal::precise::exp(metal::abs(z)));
        s[i] = (z < 0) ? y : 1 - y;
#endif
        float sb = s[i] + float(bias[e]);
        key[i] = -sb;
        taken[i] = false;
    }
    float chosen = 0, total = 0;
    uint expert = 0;
    for (int k = 0; k < K; ++k) {
        float best = NAN;
        uint at = 0xffffffffu;
        for (int i = 0; i < SLOTS; ++i)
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
        for (int i = 0; i < SLOTS; ++i) {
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
    if (lane < uint(K)) {
#if ROUTE_NORMALIZE
        float denominator = total + consts[1];
        float share = chosen / denominator;
        float scaled = share * consts[0];
        prob[row * K + lane] = scaled;
#else
        prob[row * K + lane] = chosen;
#endif
        experts[row * K + lane] = expert;
        rows[row * K + lane] = row;
    }

// END ROUTE

// MARK: - SWIGLU

    uint p = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
#if FP4
    float scale = row_outer[rows[p]] * expert_outer[experts[p]];
#endif
    float h[E];
    float local = 0;
    bool nan_seen = false;
    for (int c = 0; c < E; ++c) {
        uint j = c * THREADS + t;
        float graw = raw[p * (2 * W) + 2 * j];
        float uraw = raw[p * (2 * W) + 2 * j + 1];
#if FP4
        float gs = graw * scale;
        float us = uraw * scale;
        T gq = static_cast<T>(gs);
        T uq = static_cast<T>(us);
#else
        T gq = static_cast<T>(graw);
        T uq = static_cast<T>(uraw);
#endif
        float gate = float(gq);
        float up = float(uq);
        float gcap = static_cast<float>(GATE_CAP);
        float ucap = static_cast<float>(UP_CAP);
        float t1 = gate / gcap;
        float t2 = metal::precise::tanh(t1);
        float t3 = gcap * t2;
        float y = 1 / (1 + metal::exp(metal::abs(gate)));
        float t4 = (gate < 0) ? y : 1 - y;
        float t5 = t3 * t4;
        float t6 = up / ucap;
        float t7 = metal::precise::tanh(t6);
        float t8 = ucap * t7;
        float t9 = t5 * t8;
        T m = static_cast<T>(t9);
        h[c] = float(m);
        float a = abs(h[c]);
        nan_seen = nan_seen || isnan(a);
        local = max(local, a);
    }
#if FP4
    float peak = fused_row_peak(local, nan_seen, scratch, simd, lane, THREADS / 32);
    if (t == 0) mid_outer[p] = peak / 1536.0f;
#else
    float peak = 0.0f;
#endif
    for (int c = 0; c < E; ++c)
#ifdef OPERAND
        values[p * W + c * THREADS + t] = static_cast<OPERAND>(fused_quantize<bool(FP4)>(h[c], peak, lane));
#else
        values[p * W + c * THREADS + t] = fused_quantize<bool(FP4)>(h[c], peak, lane);
#endif

// END SWIGLU

// MARK: - COMBINE

    uint c = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    if (c >= uint(H)) return;
    float acc = 0;
    for (int k = 0; k < K; ++k) {
        uint p = n * K + k;
        float v = raw[p * H + c];
#if FP4
        float scale = mid_outer[p] * expert_outer[experts[p]];
        float vs = v * scale;
        T q = static_cast<T>(vs);
#else
        T q = static_cast<T>(v);
#endif
        float w = float(q) * prob[p];
        float u = w + 0.0f;
        acc = u + acc;
    }
    out[n * H + c] = static_cast<T>(acc);

// END COMBINE

// MARK: - QUANTIZE_MID

    uint p = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint simd = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
    float h[E];
    float local = 0;
    bool nan_seen = false;
    for (int c = 0; c < E; ++c) {
        uint j = c * THREADS + t;
        T m = raw[p * W + j];
        h[c] = float(m);
        float a = abs(h[c]);
        nan_seen = nan_seen || isnan(a);
        local = max(local, a);
    }
#if FP4
    float peak = fused_row_peak(local, nan_seen, scratch, simd, lane, THREADS / 32);
    if (t == 0) mid_outer[p] = peak / 1536.0f;
#else
    float peak = 0.0f;
#endif
    for (int c = 0; c < E; ++c)
#ifdef OPERAND
        values[p * W + c * THREADS + t] = static_cast<OPERAND>(fused_quantize<bool(FP4)>(h[c], peak, lane));
#else
        values[p * W + c * THREADS + t] = fused_quantize<bool(FP4)>(h[c], peak, lane);
#endif

// END QUANTIZE_MID

// MARK: - INPUTS_VEC

    uint row = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
#if FP4
    uint simd = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
    float local = 0.0f;
    bool nan_seen = false;
#endif
    float4 v[E_VEC];
    const device vec<T, 4>* x4 = reinterpret_cast<const device vec<T, 4>*>(x + size_t(row) * uint(W));
    device float4* r4 = reinterpret_cast<device float4*>(router_in + size_t(row) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        uint idx4 = uint(c) * uint(TPG) + t;
        vec<T, 4> raw_v = x4[idx4];
        float4 fv(float(raw_v.x), float(raw_v.y), float(raw_v.z), float(raw_v.w));
        v[c] = fv;
        r4[idx4] = fv;
#if FP4
        float4 av = abs(fv);
        nan_seen = nan_seen || isnan(av.x) || isnan(av.y) || isnan(av.z) || isnan(av.w);
        local = max(local, max(max(av.x, av.y), max(av.z, av.w)));
#endif
    }
#if FP4
    float peak = fused_row_peak_fast(local, nan_seen, scratch, simd, lane, uint(TPG) / 32u);
    if (t == 0u) outer[row] = peak / 1536.0f;
#else
    float peak = 0.0f;
#endif
#ifdef OPERAND
    device vec<OPERAND, 4>* v4 = reinterpret_cast<device vec<OPERAND, 4>*>(values + size_t(row) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        float4 qv = fused_quantize4<bool(FP4)>(v[c], peak, lane);
        v4[uint(c) * uint(TPG) + t] = vec<OPERAND, 4>(
            static_cast<OPERAND>(qv.x), static_cast<OPERAND>(qv.y),
            static_cast<OPERAND>(qv.z), static_cast<OPERAND>(qv.w));
    }
#else
    device float4* v4 = reinterpret_cast<device float4*>(values + size_t(row) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        v4[uint(c) * uint(TPG) + t] = fused_quantize4<bool(FP4)>(v[c], peak, lane);
    }
#endif

// END INPUTS_VEC

// MARK: - QUANTIZE_MID_VEC

    uint p = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
#if FP4
    uint simd = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
    float local = 0.0f;
    bool nan_seen = false;
#endif
    float4 h[E_VEC];
    const device vec<T, 4>* r4 = reinterpret_cast<const device vec<T, 4>*>(raw + size_t(p) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        uint idx4 = uint(c) * uint(TPG) + t;
        vec<T, 4> m4 = r4[idx4];
        float4 hv(float(m4.x), float(m4.y), float(m4.z), float(m4.w));
        h[c] = hv;
#if FP4
        float4 av = abs(hv);
        nan_seen = nan_seen || isnan(av.x) || isnan(av.y) || isnan(av.z) || isnan(av.w);
        local = max(local, max(max(av.x, av.y), max(av.z, av.w)));
#endif
    }
#if FP4
    float peak = fused_row_peak_fast(local, nan_seen, scratch, simd, lane, uint(TPG) / 32u);
    if (t == 0u) mid_outer[p] = peak / 1536.0f;
#else
    float peak = 0.0f;
#endif
#ifdef OPERAND
    device vec<OPERAND, 4>* v4 = reinterpret_cast<device vec<OPERAND, 4>*>(values + size_t(p) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        float4 qv = fused_quantize4<bool(FP4)>(h[c], peak, lane);
        v4[uint(c) * uint(TPG) + t] = vec<OPERAND, 4>(
            static_cast<OPERAND>(qv.x), static_cast<OPERAND>(qv.y),
            static_cast<OPERAND>(qv.z), static_cast<OPERAND>(qv.w));
    }
#else
    device float4* v4 = reinterpret_cast<device float4*>(values + size_t(p) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        v4[uint(c) * uint(TPG) + t] = fused_quantize4<bool(FP4)>(h[c], peak, lane);
    }
#endif

// END QUANTIZE_MID_VEC

// MARK: - SWIGLU_ROUNDED_VEC

    uint p = threadgroup_position_in_grid.x;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
#if FP4
    uint simd = simdgroup_index_in_threadgroup;
    threadgroup float scratch[32];
    float local = 0.0f;
    bool nan_seen = false;
#endif
    float gcap = static_cast<float>(GATE_CAP);
    float ucap = static_cast<float>(UP_CAP);
    float4 h[E_VEC];
    const device vec<T, 4>* r4 = reinterpret_cast<const device vec<T, 4>*>(raw + size_t(p) * (2u * uint(W)));
    for (int c = 0; c < E_VEC; ++c) {
        uint idx4 = uint(c) * uint(TPG) + t;
        vec<T, 4> gu0 = r4[2u * idx4];
        vec<T, 4> gu1 = r4[2u * idx4 + 1u];
        float4 hv(
            fused_capped_swiglu<T>(gu0.x, gu0.y, gcap, ucap),
            fused_capped_swiglu<T>(gu0.z, gu0.w, gcap, ucap),
            fused_capped_swiglu<T>(gu1.x, gu1.y, gcap, ucap),
            fused_capped_swiglu<T>(gu1.z, gu1.w, gcap, ucap));
        h[c] = hv;
#if FP4
        float4 av = abs(hv);
        nan_seen = nan_seen || isnan(av.x) || isnan(av.y) || isnan(av.z) || isnan(av.w);
        local = max(local, max(max(av.x, av.y), max(av.z, av.w)));
#endif
    }
#if FP4
    float peak = fused_row_peak_fast(local, nan_seen, scratch, simd, lane, uint(TPG) / 32u);
    if (t == 0u) mid_outer[p] = peak / 1536.0f;
#else
    float peak = 0.0f;
#endif
#ifdef OPERAND
    device vec<OPERAND, 4>* v4 = reinterpret_cast<device vec<OPERAND, 4>*>(values + size_t(p) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        float4 qv = fused_quantize4<bool(FP4)>(h[c], peak, lane);
        v4[uint(c) * uint(TPG) + t] = vec<OPERAND, 4>(
            static_cast<OPERAND>(qv.x), static_cast<OPERAND>(qv.y),
            static_cast<OPERAND>(qv.z), static_cast<OPERAND>(qv.w));
    }
#else
    device float4* v4 = reinterpret_cast<device float4*>(values + size_t(p) * uint(W));
    for (int c = 0; c < E_VEC; ++c) {
        v4[uint(c) * uint(TPG) + t] = fused_quantize4<bool(FP4)>(h[c], peak, lane);
    }
#endif

// END SWIGLU_ROUNDED_VEC

// MARK: - COMBINE_SORTED_VEC8

    uint c8 = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    if (c8 >= uint(H / 8)) return;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const size_t col = size_t(c8) * 8u;
    for (int k = 0; k < K; ++k) {
        uint p = n * uint(K) + uint(k);
        uint s = inv[p];
        float pr = prob[p];
        const device float4* r4 = reinterpret_cast<const device float4*>(raw + size_t(s) * size_t(H) + col);
        const float4 v0 = r4[0];
        const float4 v1 = r4[1];
#if FP4
        float scale = mid_outer[s] * expert_outer[experts[p]];
        const vec<T, 4> q0(static_cast<T>(v0.x * scale), static_cast<T>(v0.y * scale),
                           static_cast<T>(v0.z * scale), static_cast<T>(v0.w * scale));
        const vec<T, 4> q1(static_cast<T>(v1.x * scale), static_cast<T>(v1.y * scale),
                           static_cast<T>(v1.z * scale), static_cast<T>(v1.w * scale));
#else
        const vec<T, 4> q0(static_cast<T>(v0.x), static_cast<T>(v0.y),
                           static_cast<T>(v0.z), static_cast<T>(v0.w));
        const vec<T, 4> q1(static_cast<T>(v1.x), static_cast<T>(v1.y),
                           static_cast<T>(v1.z), static_cast<T>(v1.w));
#endif
        acc0.x = fused_combine_step(acc0.x, float(q0.x), pr);
        acc0.y = fused_combine_step(acc0.y, float(q0.y), pr);
        acc0.z = fused_combine_step(acc0.z, float(q0.z), pr);
        acc0.w = fused_combine_step(acc0.w, float(q0.w), pr);
        acc1.x = fused_combine_step(acc1.x, float(q1.x), pr);
        acc1.y = fused_combine_step(acc1.y, float(q1.y), pr);
        acc1.z = fused_combine_step(acc1.z, float(q1.z), pr);
        acc1.w = fused_combine_step(acc1.w, float(q1.w), pr);
    }
    const MtplxVec8<T> packed{
        vec<T, 4>(static_cast<T>(acc0.x), static_cast<T>(acc0.y),
                  static_cast<T>(acc0.z), static_cast<T>(acc0.w)),
        vec<T, 4>(static_cast<T>(acc1.x), static_cast<T>(acc1.y),
                  static_cast<T>(acc1.z), static_cast<T>(acc1.w)),
    };
    *reinterpret_cast<device MtplxVec8<T>*>(out + size_t(n) * size_t(H) + col) = packed;

// END COMBINE_SORTED_VEC8

// MARK: - COMBINE_SORTED_ROUNDED_VEC8

    uint c8 = thread_position_in_grid.x;
    uint n = thread_position_in_grid.y;
    if (c8 >= uint(H / 8)) return;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    const size_t col = size_t(c8) * 8u;
    for (int k = 0; k < K; ++k) {
        uint p = n * uint(K) + uint(k);
        uint s = inv[p];
        float pr = prob[p];
        const MtplxVec8<T> q = *reinterpret_cast<const device MtplxVec8<T>*>(raw + size_t(s) * size_t(H) + col);
        acc0.x = fused_combine_step(acc0.x, float(q.lo.x), pr);
        acc0.y = fused_combine_step(acc0.y, float(q.lo.y), pr);
        acc0.z = fused_combine_step(acc0.z, float(q.lo.z), pr);
        acc0.w = fused_combine_step(acc0.w, float(q.lo.w), pr);
        acc1.x = fused_combine_step(acc1.x, float(q.hi.x), pr);
        acc1.y = fused_combine_step(acc1.y, float(q.hi.y), pr);
        acc1.z = fused_combine_step(acc1.z, float(q.hi.z), pr);
        acc1.w = fused_combine_step(acc1.w, float(q.hi.w), pr);
    }
    const MtplxVec8<T> packed{
        vec<T, 4>(static_cast<T>(acc0.x), static_cast<T>(acc0.y),
                  static_cast<T>(acc0.z), static_cast<T>(acc0.w)),
        vec<T, 4>(static_cast<T>(acc1.x), static_cast<T>(acc1.y),
                  static_cast<T>(acc1.z), static_cast<T>(acc1.w)),
    };
    *reinterpret_cast<device MtplxVec8<T>*>(out + size_t(n) * size_t(H) + col) = packed;

// END COMBINE_SORTED_ROUNDED_VEC8
