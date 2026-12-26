// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of moe_staged_nax.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _COMMON_MATH_HDR

inline bool mtplx_is_nan_f32(float x) {
  return (as_type<uint32_t>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool mtplx_is_finite_f32(float x) {
  return (as_type<uint32_t>(x) & 0x7FFFFFFFu) < 0x7F800000u;
}

inline float mtplx_quiet_nan_f32() {
  return as_type<float>(0x7FC00000u);
}

inline float mtplx_silu_f32(float g) {
  if (g < -88.0f) {
    return 0.0f;
  }
  return g / (1.0f + metal::precise::exp(-g));
}

inline float mtplx_reduce4_xor(float v) {
  v += simd_shuffle_xor(v, ushort(1u));
  v += simd_shuffle_xor(v, ushort(2u));
  return v;
}

inline float mtplx_reduce8_xor(float v) {
  v += simd_shuffle_xor(v, ushort(1u));
  v += simd_shuffle_xor(v, ushort(2u));
  v += simd_shuffle_xor(v, ushort(4u));
  return v;
}

inline float2 mtplx_load_float2(const device half* ptr) {
  return float2(*reinterpret_cast<const device half2*>(ptr));
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline float2 mtplx_load_float2(const device bfloat* ptr) {
  const uint32_t raw = *reinterpret_cast<const device uint32_t*>(ptr);
  return float2(as_type<vec<bfloat, 2>>(raw));
}
#endif

// END _COMMON_MATH_HDR

// MARK: - _LM4_UNPACK_AND_DOT_HDR

// Precompute 256-entry (low-nibble, high-nibble) half2 pair LUT (1 KiB SRAM)
// once per threadgroup so each packed byte decodes two weights in one TG read.
inline void mtplx_init_lm4_pair_lut(threadgroup half2* pair_lut, uint tid) {
  const uint b0 = tid;
  const uint b1 = tid + 128u;
  pair_lut[b0] = half2(kLm4Lut16[b0 & 15u], kLm4Lut16[b0 >> 4u]);
  pair_lut[b1] = half2(kLm4Lut16[b1 & 15u], kLm4Lut16[b1 >> 4u]);
}

inline void mtplx_unpack_lm4_32_half(
    uint4 p,
    half sc,
    threadgroup half* dst,
    const threadgroup half2* pair_lut) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const half4 v0 = sc4 * half4(pair_lut[b.x], pair_lut[b.y]);
    const half4 v1 = sc4 * half4(pair_lut[b.z], pair_lut[b.w]);
    d8[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}

template <typename XT>
inline float mtplx_dot_lm4_32_1r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const threadgroup half2* pair_lut) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    d0 = fma(float4(half4(pair_lut[b.x], pair_lut[b.y])), float4(x0[wi * 2u + 0u]), d0);
    d0 = fma(float4(half4(pair_lut[b.z], pair_lut[b.w])), float4(x0[wi * 2u + 1u]), d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float2 mtplx_dot_lm4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1,
    const threadgroup half2* pair_lut) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const float4 w0 = float4(half4(pair_lut[b.x], pair_lut[b.y]));
    d0 = fma(w0, float4(x0[wi * 2u + 0u]), d0);
    d1 = fma(w0, float4(x1[wi * 2u + 0u]), d1);
    const float4 w1 = float4(half4(pair_lut[b.z], pair_lut[b.w]));
    d0 = fma(w1, float4(x0[wi * 2u + 1u]), d0);
    d1 = fma(w1, float4(x1[wi * 2u + 1u]), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}

// END _LM4_UNPACK_AND_DOT_HDR

// MARK: - _AFFINE_UNPACK_AND_DOT_HDR

inline void mtplx_unpack_aff4_32_half(uint4 p, half sc, half bi, threadgroup half* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uint32_t w = ws[wi];
    const half4 v0 = fma(half4(
        half((w >> 0u) & 15u),
        half((w >> 4u) & 15u),
        half((w >> 8u) & 15u),
        half((w >> 12u) & 15u)), sc4, bi4);
    const half4 v1 = fma(half4(
        half((w >> 16u) & 15u),
        half((w >> 20u) & 15u),
        half((w >> 24u) & 15u),
        half((w >> 28u) & 15u)), sc4, bi4);
    d8[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}

inline void mtplx_unpack_aff8_32_half(uint4 p0, uint4 p1, half sc, half bi, threadgroup half* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  d8[0] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.x)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.y)), sc4, bi4)));
  d8[1] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.z)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p0.w)), sc4, bi4)));
  d8[2] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.x)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.y)), sc4, bi4)));
  d8[3] = uint4(
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.z)), sc4, bi4)),
      as_type<uint2>(fma(half4(as_type<uchar4>(p1.w)), sc4, bi4)));
}

// Single-round FP32 FMA -> bfloat4: avoids half 65504 overflow, subnormal scale
// underflow, and intermediate bfloat cancellation near zero.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline void mtplx_unpack_aff8_32_bfloat(
    uint4 p0,
    uint4 p1,
    float sc,
    float bi,
    threadgroup bfloat* dst) {
  threadgroup uint4* d8 = reinterpret_cast<threadgroup uint4*>(dst);
  const float4 sc4 = float4(sc);
  const float4 bi4 = float4(bi);
  const vec<bfloat, 4> v0 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.x)), sc4, bi4));
  const vec<bfloat, 4> v1 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.y)), sc4, bi4));
  const vec<bfloat, 4> v2 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.z)), sc4, bi4));
  const vec<bfloat, 4> v3 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p0.w)), sc4, bi4));
  const vec<bfloat, 4> v4 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.x)), sc4, bi4));
  const vec<bfloat, 4> v5 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.y)), sc4, bi4));
  const vec<bfloat, 4> v6 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.z)), sc4, bi4));
  const vec<bfloat, 4> v7 = vec<bfloat, 4>(fma(float4(as_type<uchar4>(p1.w)), sc4, bi4));
  d8[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  d8[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
  d8[2] = uint4(as_type<uint2>(v4), as_type<uint2>(v5));
  d8[3] = uint4(as_type<uint2>(v6), as_type<uint2>(v7));
}
#endif

inline float mtplx_dot_aff4_32_1r_pre(
    uint4 p,
    const thread float4* xe,
    const thread float4* xo) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 bb = as_type<uchar4>(ws[wi]);
    d0 = fma(float4(bb & uchar4(0x0fu)), xe[wi], d0);
    d0 = fma(float4(bb >> 4u), xo[wi], d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float mtplx_dot_aff4_32_1r(uint4 p, const thread vec<XT, 4>* x0) {
  float4 xe[4];
  float4 xo[4];
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const float4 a = float4(x0[wi * 2u + 0u]);
    const float4 b = float4(x0[wi * 2u + 1u]);
    xe[wi] = float4(a.x, a.z, b.x, b.z);
    xo[wi] = float4(a.y, a.w, b.y, b.w);
  }
  return mtplx_dot_aff4_32_1r_pre(p, xe, xo);
}

template <typename XT>
inline float2 mtplx_dot_aff4_32_2r(
    uint4 p,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 bb = as_type<uchar4>(ws[wi]);
    const float4 we = float4(bb & uchar4(0x0fu));
    const float4 wo = float4(bb >> 4u);
    const float4 a0 = float4(x0[wi * 2u + 0u]);
    const float4 b0 = float4(x0[wi * 2u + 1u]);
    const float4 a1 = float4(x1[wi * 2u + 0u]);
    const float4 b1 = float4(x1[wi * 2u + 1u]);
    d0 = fma(we, float4(a0.x, a0.z, b0.x, b0.z), d0);
    d0 = fma(wo, float4(a0.y, a0.w, b0.y, b0.w), d0);
    d1 = fma(we, float4(a1.x, a1.z, b1.x, b1.z), d1);
    d1 = fma(wo, float4(a1.y, a1.w, b1.y, b1.w), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}

template <typename XT>
inline float mtplx_dot_aff8_32_1r(uint4 p0, uint4 p1, const thread vec<XT, 4>* x0) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float4 d0 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    d0 = fma(float4(as_type<uchar4>(ws[wi])), float4(x0[wi]), d0);
  }
  return (d0.x + d0.y) + (d0.z + d0.w);
}

template <typename XT>
inline float2 mtplx_dot_aff8_32_2r(
    uint4 p0,
    uint4 p1,
    const thread vec<XT, 4>* x0,
    const thread vec<XT, 4>* x1) {
  const uint32_t ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  float4 d0 = float4(0.0f);
  float4 d1 = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 8u; ++wi) {
    const float4 q = float4(as_type<uchar4>(ws[wi]));
    d0 = fma(q, float4(x0[wi]), d0);
    d1 = fma(q, float4(x1[wi]), d1);
  }
  return float2((d0.x + d0.y) + (d0.z + d0.w), (d1.x + d1.y) + (d1.z + d1.w));
}

// END _AFFINE_UNPACK_AND_DOT_HDR

// MARK: - _X32_VEC_HDR

inline void mtplx_load_x32_vec4(const device half* ptr, thread half4* dst) {
  const device uint4* p8 = reinterpret_cast<const device uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<half4>(v.xy);
    dst[i * 2u + 1u] = as_type<half4>(v.zw);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
inline void mtplx_load_x32_vec4(const device bfloat* ptr, thread vec<bfloat, 4>* dst) {
  const device uint4* p8 = reinterpret_cast<const device uint4*>(ptr);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint4 v = p8[i];
    dst[i * 2u + 0u] = as_type<vec<bfloat, 4>>(v.xy);
    dst[i * 2u + 1u] = as_type<vec<bfloat, 4>>(v.zw);
  }
}
#endif

template <typename XT>
inline float mtplx_sum_x32_vec4(const thread vec<XT, 4>* xv) {
  float4 s = float4(0.0f);
  #pragma clang loop unroll(full)
  for (uint32_t i = 0u; i < 8u; ++i) {
    s += float4(xv[i]);
  }
  return (s.x + s.y) + (s.z + s.w);
}

// END _X32_VEC_HDR

// MARK: - _BUCKET_SORT_DESC_HDR

// Convergent 32-lane 1-pass bucket sort ordering non-empty experts (0..nu-1)
// into descending token-count buckets: [>=9, 5..8, 3..4, 2, 1]. Drops cnt == 0
// upfront so work_order holds valid indices [0..*valid_count - 1] with nu <= 256.
inline void mtplx_bucket_sort_desc_sg0(
    const device uint32_t* pair_offsets,
    uint32_t nu,
    uint lane,
    threadgroup uint8_t* work_order,
    threadgroup uint32_t* valid_count) {
  uint8_t bkt_m[8];
  uint32_t bcnt[5] = {0u, 0u, 0u, 0u, 0u};
  const uint32_t n_chunks = (nu + 31u) >> 5u;
  for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
    const uint32_t g = ch * 32u + lane;
    uint32_t bk = 5u;
    if (g < nu) {
      const uint32_t c = pair_offsets[g + 1u] - pair_offsets[g];
      bk = (c >= 9u) ? 0u : ((c >= 5u) ? 1u : ((c >= 3u) ? 2u : ((c == 2u) ? 3u : ((c == 1u) ? 4u : 5u))));
    }
    bkt_m[ch] = uint8_t(bk);
    #pragma clang loop unroll(full)
    for (uint32_t b = 0u; b < 5u; ++b) {
      const uint32_t m = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bk == b)));
      bcnt[b] += popcount(m);
    }
  }
  uint32_t boff[5];
  uint32_t run = 0u;
  #pragma clang loop unroll(full)
  for (uint32_t b = 0u; b < 5u; ++b) {
    boff[b] = run;
    run += bcnt[b];
  }
  if (lane == 0u) {
    *valid_count = run;
  }
  const uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
  for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
    const uint32_t g = ch * 32u + lane;
    const uint32_t bk = uint32_t(bkt_m[ch]);
    #pragma clang loop unroll(full)
    for (uint32_t b = 0u; b < 5u; ++b) {
      const uint32_t m = uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(bk == b)));
      if (bk == b) {
        work_order[boff[b] + popcount(m & lower_mask)] = uint8_t(g);
      }
      boff[b] += popcount(m);
    }
  }
}

// END _BUCKET_SORT_DESC_HDR
