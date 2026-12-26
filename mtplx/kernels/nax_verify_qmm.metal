// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nax_verify_qmm.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _Q4_LOAD_NONTEMPORAL_HDR

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310) && defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
#define MTPLX_Q4_NONTEMPORAL 1
#endif
#endif

template <typename PtrT>
inline uint4 q4_load_w_u4(const device PtrT* p) {
#if defined(MTPLX_Q4_NONTEMPORAL)
  return __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(p));
#else
  return *reinterpret_cast<const device uint4*>(p);
#endif
}

template <typename PtrT>
inline uint4 q4_load_w_u4(const constant PtrT* p) {
  return *reinterpret_cast<const constant uint4*>(p);
}

// END _Q4_LOAD_NONTEMPORAL_HDR

// MARK: - _EXACT_Q4_UNPACK_HDR

// Unpack 32 LSB-first 4-bit affine weights (one 128-bit uint4) -> four 128-bit TG stores.
// Uses vector uchar4 nibble extraction (zero subnormal scale underflow) + half4 FMA.
inline void q4_unpack_32_half(
    uint4 p,
    const half sc,
    const half bi,
    threadgroup uint4* d4) {
  const half4 sc4 = half4(sc);
  const half4 bi4 = half4(bi);
  const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
  #pragma clang loop unroll(full)
  for (uint32_t wi = 0u; wi < 4u; ++wi) {
    const uchar4 b = as_type<uchar4>(ws[wi]);
    const half4 q_lo = fma(half4(b & uchar4(0x0Fu)), sc4, bi4);
    const half4 q_hi = fma(half4(b >> uchar4(4u)), sc4, bi4);
    const half4 v0 = half4(q_lo.x, q_hi.x, q_lo.y, q_hi.y);
    const half4 v1 = half4(q_lo.z, q_hi.z, q_lo.w, q_hi.w);
    d4[wi] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
  }
}

// END _EXACT_Q4_UNPACK_HDR

// MARK: - _Q4_REDUCE_HDR

#include <metal_stdlib>
using namespace metal;

inline void q4_store_scalar(device half* out, uint64_t idx, float v) {
  out[idx] = half(v);
}

inline void q4_store_scalar(device bfloat* out, uint64_t idx, float v) {
  out[idx] = bfloat(v);
}

inline void q4_store_vec4(device half* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device half4*>(out)[v_idx] = half4(v);
}

inline void q4_store_vec4(device bfloat* out, uint64_t v_idx, float4 v) {
  reinterpret_cast<device bfloat4*>(out)[v_idx] = bfloat4(v);
}

// END _Q4_REDUCE_HDR

// MARK: - _nax_a8_verify_kernel.w_unpack

        const uint4 p = *(const device uint4*)(w + uint64_t(gn) * uint64_t(PACKED_K) + (k_sub >> 3u));
        const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (uint32_t wi = 0u; wi < 4u; ++wi) {
          const uint32_t word = ws[wi];
          wdst[wi * 8u + 0u] = int8_t(int32_t((word >> 0u) & 0xFu) - 8);
          wdst[wi * 8u + 1u] = int8_t(int32_t((word >> 4u) & 0xFu) - 8);
          wdst[wi * 8u + 2u] = int8_t(int32_t((word >> 8u) & 0xFu) - 8);
          wdst[wi * 8u + 3u] = int8_t(int32_t((word >> 12u) & 0xFu) - 8);
          wdst[wi * 8u + 4u] = int8_t(int32_t((word >> 16u) & 0xFu) - 8);
          wdst[wi * 8u + 5u] = int8_t(int32_t((word >> 20u) & 0xFu) - 8);
          wdst[wi * 8u + 6u] = int8_t(int32_t((word >> 24u) & 0xFu) - 8);
          wdst[wi * 8u + 7u] = int8_t(int32_t((word >> 28u) & 0xFu) - 8);
        }
// END _nax_a8_verify_kernel.w_unpack
