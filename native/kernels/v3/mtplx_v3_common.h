// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Pure-Metal Kernel Common Header
// Shared hardware capability guards, descriptor structs, numerical guards,
// bit-packing utilities, and portable D128/D256 Walsh-Hadamard transforms.

#ifndef MTPLX_V3_COMMON_H
#define MTPLX_V3_COMMON_H

#include <metal_stdlib>

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#define MTPLX_HAS_METAL4_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_HAS_METAL4_MPP 0
#endif

#if defined(__HAVE_SIMDGROUP_MATRIX__) || (defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230))
#define MTPLX_HAS_SIMDGROUP_MATRIX 1
#include <metal_simdgroup_matrix>
#else
#define MTPLX_HAS_SIMDGROUP_MATRIX 0
#endif

#if defined(__HAVE_BFLOAT__)
#define MTPLX_HAS_BFLOAT 1
#else
#define MTPLX_HAS_BFLOAT 0
#endif

namespace mtplx {

// Exact 1 / sqrt(D) constants for normalized Walsh-Hadamard transforms.
constant constexpr float kInvSqrt128 = 0.08838834764831844f;  // 1 / (8 * sqrt(2))
constant constexpr float kInvSqrt256 = 0.0625f;               // 1 / 16 (exact in FP32)

// Strict threadgroup memory ceiling for high-occupancy MoE panel kernels (18 KiB).
constant constexpr uint32_t kMoePanelMaxTgBytes = 18u * 1024u;

// ---------------------------------------------------------------------------
// IEEE-754 bit-level NaN & finite guards (immune to -ffast-math / -ffinite-math-only)
// ---------------------------------------------------------------------------

inline bool is_nan_f32(float x) {
  const uint32_t bits = as_type<uint32_t>(x);
  return (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

inline bool is_finite_f32(float x) {
  const uint32_t bits = as_type<uint32_t>(x);
  return (bits & 0x7F800000u) != 0x7F800000u;
}

inline float quiet_nan_f32() {
  return as_type<float>(0x7FC00000u);
}

// ---------------------------------------------------------------------------
// Portable BF16 <-> FP32 bit conversions (works on Metal 2.3, 3.1, and 4.0)
// ---------------------------------------------------------------------------

inline float bf16_bits_to_f32(uint16_t bits) {
  return as_type<float>(uint32_t(bits) << 16);
}

inline uint16_t f32_to_bf16_bits(float v) {
  const uint32_t bits = as_type<uint32_t>(v);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    // Preserve quiet NaN payload
    return uint16_t((bits >> 16) | 0x0040u);
  }
  const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
  return uint16_t((bits + rounding_bias) >> 16);
}

inline float load_f16_or_bf16(const device uint16_t* ptr, uint64_t idx, bool is_bf16) {
  const uint16_t raw = ptr[idx];
  if (is_bf16) {
    return bf16_bits_to_f32(raw);
  }
  return float(as_type<half>(raw));
}

inline void store_f16_or_bf16(device uint16_t* ptr, uint64_t idx, float val, bool is_bf16) {
  if (is_bf16) {
    ptr[idx] = f32_to_bf16_bits(val);
  } else {
    ptr[idx] = as_type<uint16_t>(half(val));
  }
}

// ---------------------------------------------------------------------------
// MLX-compatible affine quantized weight bit unpacking (bits in {2,3,4,5,6,8})
// Packed LSB-first into uint32_t words along the K dimension.
// ---------------------------------------------------------------------------

inline uint32_t unpack_affine_q(const device uint32_t* w_row, uint32_t k, uint32_t bits) {
  if (bits == 4u) {
    return (w_row[k >> 3] >> ((k & 7u) << 2)) & 0xFu;
  }
  if (bits == 8u) {
    return (w_row[k >> 2] >> ((k & 3u) << 3)) & 0xFFu;
  }
  if (bits == 2u) {
    return (w_row[k >> 4] >> ((k & 15u) << 1)) & 0x3u;
  }
  const uint32_t mask = (1u << bits) - 1u;
  const uint32_t bit_pos = k * bits;
  const uint32_t word_idx = bit_pos >> 5;
  const uint32_t bit_off = bit_pos & 31u;
  uint32_t q = (w_row[word_idx] >> bit_off) & mask;
  if (bit_off + bits > 32u) {
    const uint32_t lo_bits = 32u - bit_off;
    q |= (w_row[word_idx + 1u] << lo_bits) & mask;
  }
  return q;
}

// Sign-extend a b-bit XOR-recentered code (q ^ (1 << (b-1))) into signed int8_t.
// Equivalent to int8_t(int32_t(q) - (1 << (b - 1))), exact for b in {4, 8}.
inline int8_t recenter_affine_q_to_i8(uint32_t q, uint32_t bits) {
  const int32_t zero_pt = int32_t(1u << (bits - 1u));
  return int8_t(int32_t(q) - zero_pt);
}

// ---------------------------------------------------------------------------
// Portable SIMD-Cooperative Normalized Walsh-Hadamard Transforms (D=128, D=256)
//
// Each 32-lane simdgroup holds:
//   - D=128: 4 contiguous elements per lane (v[0..3] -> indices 4*lane + 0..3)
//   - D=256: 8 contiguous elements per lane (v[0..7] -> indices 8*lane + 0..7)
//
// Implements BOTH:
//   1. Full intra-lane 4-element (H_4) or 8-element (H_8) butterfly stages
//   2. All 5 cross-lane simd_shuffle_xor stages (masks 1, 2, 4, 8, 16 -> H_32)
//   3. Exact 1 / sqrt(D) normalization so WHT(WHT(x)) == x and ||WHT(x)|| == ||x||
// ---------------------------------------------------------------------------

inline void wht_d128_inplace(thread float (&v)[4], ushort lane) {
  // Stage 1: Intra-lane H_4 butterfly (strides 1 and 2)
  const float a0 = v[0] + v[1];
  const float a1 = v[0] - v[1];
  const float a2 = v[2] + v[3];
  const float a3 = v[2] - v[3];

  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;

  // Stage 2: All 5 cross-lane H_32 butterfly stages (xor masks 1, 2, 4, 8, 16)
  // For pair (even, odd): even -> partner + v = v_e + v_o; odd -> partner - v = v_e - v_o.
  #pragma unroll
  for (ushort shift = 0; shift < 5; ++shift) {
    const ushort mask = ushort(1u << shift);
    const float sign = ((lane & mask) != 0u) ? -1.0f : 1.0f;
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float partner = metal::simd_shuffle_xor(v[e], mask);
      v[e] = metal::fma(sign, v[e], partner);
    }
  }

  // Stage 3: Exact 1 / sqrt(128) normalization
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    v[e] *= kInvSqrt128;
  }
}

inline void wht_d256_inplace(thread float (&v)[8], ushort lane) {
  // Stage 1a: Intra-lane H_8 butterfly, stride 1
  const float s0 = v[0] + v[1];
  const float s1 = v[0] - v[1];
  const float s2 = v[2] + v[3];
  const float s3 = v[2] - v[3];
  const float s4 = v[4] + v[5];
  const float s5 = v[4] - v[5];
  const float s6 = v[6] + v[7];
  const float s7 = v[6] - v[7];

  // Stage 1b: Intra-lane H_8 butterfly, stride 2
  const float t0 = s0 + s2;
  const float t1 = s1 + s3;
  const float t2 = s0 - s2;
  const float t3 = s1 - s3;
  const float t4 = s4 + s6;
  const float t5 = s5 + s7;
  const float t6 = s4 - s6;
  const float t7 = s5 - s7;

  // Stage 1c: Intra-lane H_8 butterfly, stride 4
  v[0] = t0 + t4;
  v[1] = t1 + t5;
  v[2] = t2 + t6;
  v[3] = t3 + t7;
  v[4] = t0 - t4;
  v[5] = t1 - t5;
  v[6] = t2 - t6;
  v[7] = t3 - t7;

  // Stage 2: All 5 cross-lane H_32 butterfly stages (xor masks 1, 2, 4, 8, 16)
  #pragma unroll
  for (ushort shift = 0; shift < 5; ++shift) {
    const ushort mask = ushort(1u << shift);
    const float sign = ((lane & mask) != 0u) ? -1.0f : 1.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float partner = metal::simd_shuffle_xor(v[e], mask);
      v[e] = metal::fma(sign, v[e], partner);
    }
  }

  // Stage 3: Exact 1 / sqrt(256) = 1 / 16 normalization
  #pragma unroll
  for (int e = 0; e < 8; ++e) {
    v[e] *= kInvSqrt256;
  }
}

// ---------------------------------------------------------------------------
// Shared V3 Kernel Descriptor Structs (host/device ABI aligned)
// ---------------------------------------------------------------------------

struct MtplxMoeAffineDesc {
  uint32_t num_rows;          // Token rows M
  uint32_t num_experts;       // Arbitrary runtime E
  uint32_t top_k;             // Arbitrary runtime top_k (1..16, e.g. 8, 10)
  uint32_t hidden_dim;        // Input feature dim K (multiple of group_size)
  uint32_t intermediate_dim;  // Output feature dim N
  uint32_t bits;              // Quantization bit-width in {2, 3, 4, 5, 6, 8}
  uint32_t group_size;        // Group size in {32, 64}
  uint32_t flags;             // bit 0: multiply by router_weights[pick]
  uint32_t split_k;           // Runtime split-K partitions (>= 1; lock-free partials when > 1)
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

struct MtplxGdnTreeDesc {
  uint32_t batch_size;        // B
  uint32_t num_heads;         // Hv (value/output heads)
  uint32_t num_k_heads;       // Hk (key/query heads, divides Hv)
  uint32_t dv;                // Value head dimension Dv
  uint32_t dk;                // Key head dimension Dk
  uint32_t num_nodes;         // W draft tree/chain nodes
  uint32_t max_accepted;      // Stride of accepted_row_ids per batch item
  uint32_t flags;             // bit 0: apply 1/sqrt(Dk) scaling to q
  uint32_t split_k;           // Runtime Dk split count (>= 1; lock-free partials when > 1)
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

struct MtplxHcDecodeDesc {
  uint32_t num_rows;          // W token rows
  uint32_t hc_count;          // Arbitrary runtime stream count C (e.g. 4, 8, 16)
  uint32_t hidden_dim;        // Arbitrary multiple of 32 (2048, 2560, 4096, 5120, ...)
  float rms_eps;              // RMSNorm epsilon
  uint32_t flags;             // bit 0: per-row mixing weights [W, ...]; bit 1: write inv_rms_out
  uint32_t io_is_bf16;        // 0: FP16 half; 1: BF16 uint16_t bits
  uint32_t split_h;           // Runtime hidden-dim split count for multi-die pre-mix (>= 1)
  uint32_t _pad0;
};

struct MtplxSmodeKvRotDesc {
  uint32_t num_q_heads;       // Hq
  uint32_t num_kv_heads;      // Hkv (divides Hq)
  uint32_t head_dim;          // 128 or 256
  uint32_t quant_len;         // Compressed rotated prefix token count
  uint32_t fp16_tail_len;     // Uncompressed recent FP16/BF16 tail token count
  uint32_t q_len;             // Query sequence length (1 for decode, W for verify/prefill)
  uint32_t page_size;         // KV page size (0 = contiguous)
  uint32_t group_size;        // Sub-8-bit group size (32 or 64) for K5V4 variant
  float softmax_scale;        // 1 / sqrt(head_dim)
  uint32_t tail_is_bf16;      // 0: FP16 tail, 1: BF16 tail
  uint32_t causal;            // 1: apply causal mask over trailing q_len tokens
  uint32_t num_splits;        // Runtime split-KV partitions (>= 1; lock-free LSE merge when > 1)
};

struct MtplxSmodeGdnDvDesc {
  uint32_t batch_size;        // B
  uint32_t num_heads;         // Hv
  uint32_t dv;                // Dv (multiple of 32)
  uint32_t dk;                // Dk (memory stride along Dv)
  uint32_t bits;              // 8 (symmetric INT8) or 4 (symmetric 4-bit packed along Dv)
  uint32_t state_dtype;       // 0: FP32, 1: BF16 uint16_t, 2: FP16 half
  uint32_t _pad0;
  uint32_t _pad1;
};

struct MtplxSmodeW4A8Desc {
  uint32_t M;                 // Prefill token rows
  uint32_t N;                 // Output features
  uint32_t K;                 // Input features (multiple of group_size)
  uint32_t w_bits;            // 4 or 8
  uint32_t group_size;        // 32 or 64
  uint32_t xor_recentered;    // 1: weights stored as q ^ (1 << (w_bits - 1)); 0: unsigned q
  uint32_t io_dtype;          // 0: FP16 half, 1: BF16 uint16_t, 2: FP32
  uint32_t split_k;           // Runtime split-K partitions (>= 1; lock-free partials when > 1)
};

}  // namespace mtplx

#endif  // MTPLX_V3_COMMON_H
