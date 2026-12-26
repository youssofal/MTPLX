// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nax_q8_matmul.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _MPP_HEADER_CACHED
#include <metal_stdlib>
#include <metal_simdgroup>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_Q8_HAS_METAL4_MPP 1
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_Q8_HAS_METAL4_MPP 0
#define MTPLX_HAS_METAL4_MPP 0
#error "mtplx nax_q8_matmul requires Metal 4.0 with tensor MPP support (no silent fallback)"
#endif

using namespace metal;

template <typename PtrT>
inline uint4 q8_load_w_u4(const device PtrT* p) {
  return *reinterpret_cast<const device uint4*>(p);
}

template <typename PtrT>
inline uint4 q8_load_w_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}

// END _MPP_HEADER_CACHED

// MARK: - _MPP_HEADER_NONTEMPORAL
#include <metal_stdlib>
#include <metal_simdgroup>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_Q8_HAS_METAL4_MPP 1
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_Q8_HAS_METAL4_MPP 0
#define MTPLX_HAS_METAL4_MPP 0
#error "mtplx nax_q8_matmul requires Metal 4.0 with tensor MPP support (no silent fallback)"
#endif

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define MTPLX_Q8_NONTEMPORAL 1
#endif
#endif

using namespace metal;

template <typename PtrT>
inline uint4 q8_load_w_u4(const device PtrT* p) {
#if defined(MTPLX_Q8_NONTEMPORAL)
  return __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(p));
#else
  return *reinterpret_cast<const device uint4*>(p);
#endif
}

template <typename PtrT>
inline uint4 q8_load_w_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}

// END _MPP_HEADER_NONTEMPORAL

// MARK: - _UNPACK_HALF_HDR
// Unpack 16 packed uint8 affine weights (one 128-bit uint4) -> two 128-bit TG stores.
// Uses native fused half4 FMA (single rounding, zero intermediate half overflow).
inline void q8_unpack_16(uint4 p, half sc, half bi, threadgroup uint4* dst) {
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  const half4 v0 = fma(half4(as_type<uchar4>(p.x)), sc4, bi4);
  const half4 v1 = fma(half4(as_type<uchar4>(p.y)), sc4, bi4);
  const half4 v2 = fma(half4(as_type<uchar4>(p.z)), sc4, bi4);
  const half4 v3 = fma(half4(as_type<uchar4>(p.w)), sc4, bi4);
  dst[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  dst[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
}

// END _UNPACK_HALF_HDR

// MARK: - _UNPACK_BFLOAT_TO_HALF_HDR
// Unpack 16 packed uint8 affine weights (one 128-bit uint4) -> two 128-bit half TG stores.
// Evaluates affine q * sc + bi in FP32 FMA (no subnormal scale flush, zero 0*Inf NaN)
// and clamps to finite half range [-65504, 65504] before rounding to half4 (10-bit
// mantissa: preserves all 8 bits of normal affine Q8 codes without bfloat4 LSB loss).
inline void q8_unpack_16(uint4 p, bfloat sc, bfloat bi, threadgroup uint4* dst) {
  const float4 sc4 = float4(float(sc));
  const float4 bi4 = float4(float(bi));
  const half4 v0 = half4(clamp(fma(float4(as_type<uchar4>(p.x)), sc4, bi4), -65504.0f, 65504.0f));
  const half4 v1 = half4(clamp(fma(float4(as_type<uchar4>(p.y)), sc4, bi4), -65504.0f, 65504.0f));
  const half4 v2 = half4(clamp(fma(float4(as_type<uchar4>(p.z)), sc4, bi4), -65504.0f, 65504.0f));
  const half4 v3 = half4(clamp(fma(float4(as_type<uchar4>(p.w)), sc4, bi4), -65504.0f, 65504.0f));
  dst[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  dst[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
}

// END _UNPACK_BFLOAT_TO_HALF_HDR

// MARK: - _REDUCE_HEADER_BASE
#include <metal_stdlib>
using namespace metal;

inline float4 q8_load_f4(const device float* p, uint64_t v_idx) {
  return reinterpret_cast<const device float4*>(p)[v_idx];
}

inline float4 q8_load_f4(const constant float* p, uint64_t v_idx) {
  return reinterpret_cast<const constant float4*>(p)[v_idx];
}

inline void q8_store_t4(device half* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device half4*>(out)[v_idx] = half4(v);
}

inline void q8_store_t4(device bfloat* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device bfloat4*>(out)[v_idx] = bfloat4(v);
}

// END _REDUCE_HEADER_BASE
