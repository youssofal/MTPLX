// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Pure-Metal Kernel Family: DSA (H=4 d=128) FP8 Lightning Indexer &
// 16:1 d=256 NoPE Sparse MQA (Decode + Split-KV + Dual-Path MMA Prefill).
//
// Native FP8 cache layouts (5,280 B/tok across 8 DSA layers = 660 B/layer/tok):
//   - KV FP8 cache row    : 528 B/tok = [K e4m3 (256 B) | V e4m3 (256 B) | 4x FP32 scales (16 B)]
//                           (1 power-of-two scale per 128 elements; 16-byte aligned per row)
//   - Index K FP8 row     : 132 B/tok = [K_idx e4m3 (128 B) | 1x FP32 scale (4 B)]
//                           (4-byte aligned per row)
//
// Kernels:
//   1. nemochonk_dsa_layernorm            : Single-pass LayerNorm (mean + var + weight + bias).
//   2. nemochonk_dsa_indexer_q_quant      : Per-head UE8M0 FP8 Q quant + scaled head weights.
//   3. nemochonk_dsa_indexer_k_norm_write : Fused K LayerNorm + FP8 quant -> 132 B/tok cache.
//   4. nemochonk_dsa_kv_fp8_write         : Fused K/V group-128 FP8 quant -> 528 B/tok cache.
//   5. nemochonk_dsa_indexer_scores       : H=4 d=128 FP8 indexer over the live rows only.
//      dsa_indexer_scores_tile_impl       : The same as matrix products (tensor units on M5), for a prefill.
//   6. nemochonk_dsa_topk_select          : Single-launch 100% atomic-free exact radix top-k.
//      nemochonk_dsa_topk_{bracket,collect,cut,place} : The same rows split over every core.
//   7. nemochonk_dsa_sparse_mqa_decode    : 16:1 d=256 NoPE sparse/dense MQA reading native
//                                           528 B/tok FP8 KV (or BF16/FP16 for MTP) + split-KV.
//   8. nemochonk_dsa_mqa_split_reduce     : Lock-free FP32 LSE split-KV merge.
//   9. nemochonk_dsa_sparse_mqa_prefill   : Dual-path MMA (M5 Metal 4.0 MPP + M1-M4 SIMD)
//                                           reading native 528 B/tok FP8 KV with zero expansion.
//  10. nemochonk_dsa_shared_attend        : Prompts on tensor units while the history is short: every
//                                           query meets every cached row, 32 queries to one read of a
//                                           row, and a bit says whether that query picked it.
//
// Portability: compiles cleanly under -std=macos-metal2.3, metal3.1, and metal4.0
// with -Wall -Werror, zero global atomics, <= 256 threads/TG, <= 18 KiB TG memory.

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace nemochonk_dsa {

constant constexpr uint32_t kKvFp8RowBytes = 528u;
constant constexpr uint32_t kIdxFp8RowBytes = 132u;
constant constexpr uint32_t kIdxHeadDim = 128u;
constant constexpr uint32_t kIdxNumHeads = 4u;
constant constexpr uint32_t kMqaHeadDim = 256u;
constant constexpr uint32_t kMqaNumQHeads = 16u;
constant constexpr uint32_t kLnThreads = 256u;
constant constexpr uint32_t kLnNumSGs = 8u;
constant constexpr uint32_t kLnRegSlots = 32u;
constant constexpr uint32_t kPrefillBK = 16u;
constant constexpr uint32_t kPrefillLD = 264u;   // 256 + 8 half pad (bank-conflict free)
constant constexpr uint32_t kPrefillLDS = 18u;   // 16 + 2 pad

// Exact 256-entry FP8 E4M3FN (1s 4e 3m, bias=7, max=448.0, NaN=0x7F/0xFF) decode LUT.
// Stored in constant memory (1 KiB) for 1-cycle branchless hardware LUT lookup.
constant constexpr float kFp8E4M3Lut[256] = {
    // 0x00..0x07 (subnormal +0..+7 * 2^-9)
     0.0f,         0.001953125f, 0.00390625f,  0.005859375f,
     0.0078125f,   0.009765625f, 0.01171875f,  0.013671875f,
    // 0x08..0x0F (e=1 -> 2^-6 * (1 + m/8))
     0.015625f,    0.017578125f, 0.01953125f,  0.021484375f,
     0.0234375f,   0.025390625f, 0.02734375f,  0.029296875f,
    // 0x10..0x17 (e=2 -> 2^-5)
     0.03125f,     0.03515625f,  0.0390625f,   0.04296875f,
     0.046875f,    0.05078125f,  0.0546875f,   0.05859375f,
    // 0x18..0x1F (e=3 -> 2^-4)
     0.0625f,      0.0703125f,   0.078125f,    0.0859375f,
     0.09375f,     0.1015625f,   0.109375f,    0.1171875f,
    // 0x20..0x27 (e=4 -> 2^-3)
     0.125f,       0.140625f,    0.15625f,     0.171875f,
     0.1875f,      0.203125f,    0.21875f,     0.234375f,
    // 0x28..0x2F (e=5 -> 2^-2)
     0.25f,        0.28125f,     0.3125f,      0.34375f,
     0.375f,       0.40625f,     0.4375f,      0.46875f,
    // 0x30..0x37 (e=6 -> 2^-1)
     0.5f,         0.5625f,      0.625f,       0.6875f,
     0.75f,        0.8125f,      0.875f,       0.9375f,
    // 0x38..0x3F (e=7 -> 2^0)
     1.0f,         1.125f,       1.25f,        1.375f,
     1.5f,         1.625f,       1.75f,        1.875f,
    // 0x40..0x47 (e=8 -> 2^1)
     2.0f,         2.25f,        2.5f,         2.75f,
     3.0f,         3.25f,        3.5f,         3.75f,
    // 0x48..0x4F (e=9 -> 2^2)
     4.0f,         4.5f,         5.0f,         5.5f,
     6.0f,         6.5f,         7.0f,         7.5f,
    // 0x50..0x57 (e=10 -> 2^3)
     8.0f,         9.0f,         10.0f,        11.0f,
     12.0f,        13.0f,        14.0f,        15.0f,
    // 0x58..0x5F (e=11 -> 2^4)
     16.0f,        18.0f,        20.0f,        22.0f,
     24.0f,        26.0f,        28.0f,        30.0f,
    // 0x60..0x67 (e=12 -> 2^5)
     32.0f,        36.0f,        40.0f,        44.0f,
     48.0f,        52.0f,        56.0f,        60.0f,
    // 0x68..0x6F (e=13 -> 2^6)
     64.0f,        72.0f,        80.0f,        88.0f,
     96.0f,        104.0f,       112.0f,       120.0f,
    // 0x70..0x77 (e=14 -> 2^7)
     128.0f,       144.0f,       160.0f,       176.0f,
     192.0f,       208.0f,       224.0f,       240.0f,
    // 0x78..0x7F (e=15 -> 2^8; 0x7F is NaN)
     256.0f,       288.0f,       320.0f,       352.0f,
     384.0f,       416.0f,       448.0f,       NAN,
    // 0x80..0x87 (negative subnormal)
    -0.0f,        -0.001953125f,-0.00390625f, -0.005859375f,
    -0.0078125f,  -0.009765625f,-0.01171875f, -0.013671875f,
    // 0x88..0x8F
    -0.015625f,   -0.017578125f,-0.01953125f, -0.021484375f,
    -0.0234375f,  -0.025390625f,-0.02734375f, -0.029296875f,
    // 0x90..0x97
    -0.03125f,    -0.03515625f, -0.0390625f,  -0.04296875f,
    -0.046875f,   -0.05078125f, -0.0546875f,  -0.05859375f,
    // 0x98..0x9F
    -0.0625f,     -0.0703125f,  -0.078125f,   -0.0859375f,
    -0.09375f,    -0.1015625f,  -0.109375f,   -0.1171875f,
    // 0xA0..0xA7
    -0.125f,      -0.140625f,   -0.15625f,    -0.171875f,
    -0.1875f,     -0.203125f,   -0.21875f,    -0.234375f,
    // 0xA8..0xAF
    -0.25f,       -0.28125f,    -0.3125f,     -0.34375f,
    -0.375f,      -0.40625f,    -0.4375f,     -0.46875f,
    // 0xB0..0xB7
    -0.5f,        -0.5625f,     -0.625f,      -0.6875f,
    -0.75f,       -0.8125f,     -0.875f,      -0.9375f,
    // 0xB8..0xBF
    -1.0f,        -1.125f,      -1.25f,       -1.375f,
    -1.5f,        -1.625f,      -1.75f,       -1.875f,
    // 0xC0..0xC7
    -2.0f,        -2.25f,       -2.5f,        -2.75f,
    -3.0f,        -3.25f,       -3.5f,        -3.75f,
    // 0xC8..0xCF
    -4.0f,        -4.5f,        -5.0f,        -5.5f,
    -6.0f,        -6.5f,        -7.0f,        -7.5f,
    // 0xD0..0xD7
    -8.0f,        -9.0f,        -10.0f,       -11.0f,
    -12.0f,       -13.0f,       -14.0f,       -15.0f,
    // 0xD8..0xDF
    -16.0f,       -18.0f,       -20.0f,       -22.0f,
    -24.0f,       -26.0f,       -28.0f,       -30.0f,
    // 0xE0..0xE7
    -32.0f,       -36.0f,       -40.0f,       -44.0f,
    -48.0f,       -52.0f,       -56.0f,       -60.0f,
    // 0xE8..0xEF
    -64.0f,       -72.0f,       -80.0f,       -88.0f,
    -96.0f,       -104.0f,      -112.0f,      -120.0f,
    // 0xF0..0xF7
    -128.0f,      -144.0f,      -160.0f,      -176.0f,
    -192.0f,      -208.0f,      -224.0f,      -240.0f,
    // 0xF8..0xFF (0xFF is NaN)
    -256.0f,      -288.0f,      -320.0f,      -352.0f,
    -384.0f,      -416.0f,      -448.0f,      NAN,
};

template <typename Ptr>
inline float nc_load16(Ptr ptr, uint64_t idx, bool is_bf16) {
  const uint16_t raw = ptr[idx];
  return is_bf16 ? bf16_bits_to_f32(raw) : float(as_type<half>(raw));
}

inline void nc_store16(device uint16_t* ptr, uint64_t idx, float val, bool is_bf16) {
  if (is_bf16) {
    ptr[idx] = f32_to_bf16_bits(val);
  } else {
    ptr[idx] = as_type<uint16_t>(half(val));
  }
}

inline float nc_round_io(float val, bool is_bf16) {
  return is_bf16 ? bf16_bits_to_f32(f32_to_bf16_bits(val)) : float(half(val));
}

// Power-of-two dynamic rescaling into half without non-power-of-two division rounding.
inline void nc_pow2_scale_pair(float amax, thread float& scale, thread float& inv_scale) {
  if (amax == 0.0f) {
    scale = 0.0f;
    inv_scale = 0.0f;
    return;
  }
  if (!is_finite_f32(amax)) {
    scale = 1.0f;
    inv_scale = 1.0f;
    return;
  }
  const uint32_t bits = as_type<uint32_t>(amax);
  const int32_t exp_unbiased = int32_t((bits >> 23) & 0xFFu) - 127;
  const int32_t e = (exp_unbiased < -126) ? -126 : ((exp_unbiased > 126) ? 126 : exp_unbiased);
  scale = as_type<float>(uint32_t(e + 127) << 23);
  inv_scale = as_type<float>(uint32_t(127 - e) << 23);
}

// Direct bitwise FP8 E4M3FN -> IEEE FP16 (256/256 bit-exact to kFp8E4M3Lut, zero LUT indirection).
inline half fp8_e4m3_to_half(uint32_t b) {
  const uint32_t sign = (b & 0x80u) << 8;
  const uint32_t mag = b & 0x7Fu;
  if (mag == 0x7Fu) {
    return as_type<half>(uint16_t(sign | 0x7E00u));
  }
  if ((mag & 0x78u) != 0u) {
    return as_type<half>(uint16_t(sign | ((mag + 0x40u) << 7)));
  }
  const half val = half(mag) * half(0.001953125f);
  return as_type<half>(uint16_t(sign | as_type<uint16_t>(val)));
}

inline half4 fp8x4_to_half4(uint32_t w) {
  return half4(
      fp8_e4m3_to_half(w & 0xFFu),
      fp8_e4m3_to_half((w >> 8) & 0xFFu),
      fp8_e4m3_to_half((w >> 16) & 0xFFu),
      fp8_e4m3_to_half((w >> 24) & 0xFFu));
}

inline uint32_t nc_load_u32_aligned(const device uint8_t* ptr, uint64_t byte_off) {
  return reinterpret_cast<const device uint32_t*>(ptr)[byte_off >> 2];
}

template <typename PtrU8>
inline float nc_read_f32_le(PtrU8 ptr, uint64_t byte_off) {
  const uint32_t b0 = uint32_t(ptr[byte_off]);
  const uint32_t b1 = uint32_t(ptr[byte_off + 1u]);
  const uint32_t b2 = uint32_t(ptr[byte_off + 2u]);
  const uint32_t b3 = uint32_t(ptr[byte_off + 3u]);
  return as_type<float>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

inline void nc_write_f32_le(device uint8_t* ptr, uint64_t byte_off, float val) {
  const uint32_t bits = as_type<uint32_t>(val);
  ptr[byte_off] = uint8_t(bits & 0xFFu);
  ptr[byte_off + 1u] = uint8_t((bits >> 8) & 0xFFu);
  ptr[byte_off + 2u] = uint8_t((bits >> 16) & 0xFFu);
  ptr[byte_off + 3u] = uint8_t((bits >> 24) & 0xFFu);
}

inline float ue8m0_scale_from_amax(float amax, float amax_floor) {
  const float a = max(amax, amax_floor);
  const float raw = a / 448.0f;
  const uint32_t sb = (as_type<uint32_t>(raw) + 0x007FFFFFu) & 0x7F800000u;
  return as_type<float>(sb);
}

// IEEE round-to-nearest-even conversion FP32 -> FP8 E4M3FN.
inline uint8_t f32_to_fp8_e4m3(float x) {
  const uint32_t bits = as_type<uint32_t>(x);
  const uint8_t sign = uint8_t((bits >> 24) & 0x80u);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return uint8_t(sign | 0x7Fu);
  }
  const float ax = min(fabs(x), 448.0f);
  const uint32_t abits = as_type<uint32_t>(ax);
  if (abits == 0u) {
    return sign;
  }
  const int32_t exp_unbiased = int32_t((abits >> 23) & 0xFFu) - 127;
  if (exp_unbiased < -10) {
    return sign;
  }
  if (exp_unbiased < -6) {
    // Subnormal range: representable values are m * 2^-9, m in [0..7], ties to even.
    const float scaled = ax * 512.0f;
    const uint32_t m = uint32_t(rint(scaled));
    if (m >= 8u) {
      return uint8_t(sign | 0x08u);
    }
    return uint8_t(sign | m);
  }
  const uint32_t mant = abits & 0x007FFFFFu;
  const uint32_t top3 = (mant >> 20) & 0x7u;
  const uint32_t rem = mant & 0x000FFFFFu;
  const uint32_t round_up =
      (rem > 0x00080000u || (rem == 0x00080000u && (top3 & 1u) != 0u)) ? 1u : 0u;
  const uint32_t code = min((uint32_t(exp_unbiased + 7) << 3) + top3 + round_up, 0x7Eu);
  return uint8_t(sign | code);
}

inline uint32_t float_to_ord(float v) {
  if (is_nan_f32(v)) {
    return 0u;
  }
  const uint32_t b = as_type<uint32_t>(v);
  return ((b & 0x80000000u) != 0u) ? ~b : (b ^ 0x80000000u);
}

// Descriptor structs
struct DsaLayerNormDesc {
  uint32_t N;
  uint32_t D;
  uint32_t eps_bits;
  uint32_t io_is_bf16;
};

struct DsaIndexerQQuantDesc {
  uint32_t T;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t weights_scale_bits;
  uint32_t amax_floor_bits;
  uint32_t io_is_bf16;
  uint32_t _pad0;
  uint32_t _pad1;
};

struct DsaIndexerKWriteDesc {
  uint32_t T;
  uint32_t head_dim;
  uint32_t eps_bits;
  uint32_t amax_floor_bits;
  uint32_t io_is_bf16;
  uint32_t _pad0;
};

struct DsaKvWriteDesc {
  uint32_t T;
  uint32_t head_dim;
  uint32_t amax_floor_bits;
  uint32_t io_is_bf16;
};

struct DsaIndexerScoresDesc {
  uint32_t Q;
  uint32_t kv_len;
  uint32_t min_keys;  // fewest keys worth a stripe's setup
  uint32_t stripes;   // parts the live keys are split into
};

struct DsaTopkDesc {
  uint32_t Q;
  uint32_t kv_len;
  uint32_t topk;
  uint32_t score_stride;
};

struct DsaMqaDecodeDesc {
  uint32_t Q;
  uint32_t Hq;
  uint32_t D;
  uint32_t kv_len;
  uint32_t topk;
  uint32_t use_topk;          // 1: gather from topk_indices; 0: dense [0..q_pos]
  uint32_t kv_is_fp8;         // 1: native 528 B/tok FP8; 0: BF16/FP16 [cap, 2, D]
  uint32_t split_kv;          // >= 1
  uint32_t softmax_scale_bits;
  uint32_t io_is_bf16;
  uint32_t _pad0;
  uint32_t _pad1;
};

struct DsaMqaSplitReduceDesc {
  uint32_t Q;
  uint32_t Hq;
  uint32_t D;
  uint32_t split_kv;
  uint32_t io_is_bf16;
  uint32_t _pad0;
};

struct DsaMqaPrefillDesc {
  uint32_t Q;
  uint32_t Hq;
  uint32_t D;
  uint32_t kv_len;
  uint32_t topk;
  uint32_t use_topk;
  uint32_t kv_is_fp8;
  uint32_t softmax_scale_bits;
  uint32_t io_is_bf16;
  uint32_t _pad0;
};

// Each lane owns a column of the candidate cache, so compaction needs no atomics.
struct DsaTopkTgStorage {
  uint32_t candidates[16u * 256u];
  uint32_t sg_hist[8u * 16u]; //   512 B (8 simdgroups x 16 bins, ZERO atomics!)
  uint32_t gt_cnt[16u];       //    64 B (8 SG counts + 8 SG exclusive offsets)
  uint32_t eq_cnt[16u];       //    64 B
  uint32_t scalar[4u];        //    16 B
};

static_assert(sizeof(DsaTopkTgStorage) <= kMoePanelMaxTgBytes,
              "DsaTopkTgStorage exceeded 18 KiB ceiling");

// Threadgroup storage for the long-row top-k (at most 17.3 KiB <= 18 KiB).
struct DsaTopkBracketTgStorage {
  alignas(16) uint32_t staged[256u];  // 1,024 B
  uint4 part[8u];                     //   128 B (one per simdgroup)
};

struct DsaTopkCutTgStorage {
  alignas(16) uint16_t hist[32u * 256u];  // 16,384 B: a column per thread. Later `staged` and `ahead`.
  uint32_t first[257u];                   //  1,028 B: place of each stripe's first key in the row's list
  uint32_t bins[32u];                     //    128 B
  uint4 part[8u];                         //    128 B
  uint4 pick;                             //     16 B
};
static_assert(sizeof(DsaTopkCutTgStorage) <= kMoePanelMaxTgBytes,
              "DsaTopkCutTgStorage exceeded 18 KiB ceiling");

// Threadgroup storage for 16:1 d=256 MQA decode BK=4 KV tile (8 KiB <= 18 KiB).
struct alignas(16) DsaMqaDecodeTgStorage {
  float k_tile[4u * kMqaHeadDim];  // 4,096 B
  float v_tile[4u * kMqaHeadDim];  // 4,096 B
};                                 // Total = 8,192 B (8.0 KiB <= 18 KiB)

// Threadgroup storage for 16:1 d=256 MMA prefill (18,048 B = 17.625 KiB <= 18 KiB).
struct DsaMqaPrefillTgStorage {
  half q_tile[kMqaNumQHeads * kPrefillLD];      // 8,448 B (normalized Q per head)
  half kv_tile[kPrefillBK * kPrefillLD];        // 8,448 B (reused for K then V!)
  union {
    float s_f32[kMqaNumQHeads * kPrefillLDS];   // 1,152 B (attention scores / 8x8 staging)
    half p_f16[kMqaNumQHeads * kPrefillLDS];    //   576 B (scaled probabilities for P @ V)
  } sp;
  float q_scale[kMqaNumQHeads];                 //    64 B
  float kv_scale[kPrefillBK];                   //    64 B
  float m_row[kMqaNumQHeads];                   //    64 B
  float l_row[kMqaNumQHeads];                   //    64 B
  float alpha_row[kMqaNumQHeads];               //    64 B
};  // Total = 8,448 + 8,448 + 1,152 + 320 = 18,368 B (17.9375 KiB <= 18 KiB!)

static_assert(sizeof(DsaMqaPrefillTgStorage) <= kMoePanelMaxTgBytes,
              "DsaMqaPrefillTgStorage exceeded 18 KiB ceiling");

// ---------------------------------------------------------------------------
// Impl 1: Single-Pass LayerNorm (mean + var + weight + bias)
// Grid: N x 1 x 1, TG: 256 threads.
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrW, typename PtrB>
inline void dsa_layernorm_impl(
    threadgroup float* tg_mean,
    threadgroup float* tg_var,
    PtrX x_in,
    PtrW weight,
    PtrB bias,
    device uint16_t* out,
    thread const DsaLayerNormDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t row = tgid_x;
  if (row >= desc.N || desc.D == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const float eps = as_type<float>(desc.eps_bits);
  const uint64_t row_off = uint64_t(row) * uint64_t(desc.D);
  const uint32_t slots = (desc.D + kLnThreads - 1u) / kLnThreads;

  if (slots <= kLnRegSlots) {
    float reg[kLnRegSlots];
    float sum_local = 0.0f;
    for (uint32_t s = 0u; s < slots; ++s) {
      const uint32_t d = lid + s * kLnThreads;
      const float v = (d < desc.D) ? nc_load16(x_in, row_off + uint64_t(d), is_bf16) : 0.0f;
      reg[s] = v;
      sum_local += v;
    }
    const float sg_sum = simd_sum(sum_local);
    if (lane == 0u) {
      tg_mean[sg] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float tot = simd_sum((lane < kLnNumSGs) ? tg_mean[lane] : 0.0f);
      if (lane == 0u) {
        tg_mean[0] = tot / float(desc.D);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = tg_mean[0];

    float var_local = 0.0f;
    for (uint32_t s = 0u; s < slots; ++s) {
      const uint32_t d = lid + s * kLnThreads;
      if (d < desc.D) {
        const float diff = reg[s] - mean;
        reg[s] = diff;
        var_local = fma(diff, diff, var_local);
      }
    }
    const float sg_var = simd_sum(var_local);
    if (lane == 0u) {
      tg_var[sg] = sg_var;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float tot_v = simd_sum((lane < kLnNumSGs) ? tg_var[lane] : 0.0f);
      if (lane == 0u) {
        tg_var[0] = rsqrt(tot_v / float(desc.D) + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rstd = tg_var[0];

    for (uint32_t s = 0u; s < slots; ++s) {
      const uint32_t d = lid + s * kLnThreads;
      if (d < desc.D) {
        const float w = nc_load16(weight, uint64_t(d), is_bf16);
        const float b = nc_load16(bias, uint64_t(d), is_bf16);
        nc_store16(out, row_off + uint64_t(d), fma(reg[s] * rstd, w, b), is_bf16);
      }
    }
    return;
  }

  // Unbounded fallback for D > 8,192.
  float sum_local = 0.0f;
  for (uint32_t d = lid; d < desc.D; d += kLnThreads) {
    sum_local += nc_load16(x_in, row_off + uint64_t(d), is_bf16);
  }
  const float sg_sum = simd_sum(sum_local);
  if (lane == 0u) {
    tg_mean[sg] = sg_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < kLnNumSGs) ? tg_mean[lane] : 0.0f);
    if (lane == 0u) {
      tg_mean[0] = tot / float(desc.D);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mean = tg_mean[0];

  float var_local = 0.0f;
  for (uint32_t d = lid; d < desc.D; d += kLnThreads) {
    const float diff = nc_load16(x_in, row_off + uint64_t(d), is_bf16) - mean;
    var_local = fma(diff, diff, var_local);
  }
  const float sg_var = simd_sum(var_local);
  if (lane == 0u) {
    tg_var[sg] = sg_var;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot_v = simd_sum((lane < kLnNumSGs) ? tg_var[lane] : 0.0f);
    if (lane == 0u) {
      tg_var[0] = rsqrt(tot_v / float(desc.D) + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rstd = tg_var[0];
  for (uint32_t d = lid; d < desc.D; d += kLnThreads) {
    const float diff = nc_load16(x_in, row_off + uint64_t(d), is_bf16) - mean;
    const float w = nc_load16(weight, uint64_t(d), is_bf16);
    const float b = nc_load16(bias, uint64_t(d), is_bf16);
    nc_store16(out, row_off + uint64_t(d), fma(diff * rstd, w, b), is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 2: Indexer Q FP8 Quantize + Weight Scale
// Grid: T x 1 x 1, TG: 128 threads (4 simdgroups = 4 heads of d=128).
// ---------------------------------------------------------------------------
template <typename PtrQ, typename PtrW>
inline void dsa_indexer_q_quant_impl(
    PtrQ q_in,
    PtrW weights_in,
    device uint8_t* q_fp8_out,
    device float* weights_out,
    thread const DsaIndexerQQuantDesc& desc,
    uint tgid_x,
    uint sg,
    uint lane) {
  const uint32_t t = tgid_x;
  const uint32_t h = sg;
  if (t >= desc.T || h >= desc.n_heads || desc.head_dim != kIdxHeadDim) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const float w_scale = as_type<float>(desc.weights_scale_bits);
  const float amax_floor = as_type<float>(desc.amax_floor_bits);

  const uint64_t base = (uint64_t(t) * uint64_t(desc.n_heads) + uint64_t(h)) * uint64_t(kIdxHeadDim);
  float vals[4];
  float local_max = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t d = c * 32u + lane;
    const float v = nc_load16(q_in, base + uint64_t(d), is_bf16);
    vals[c] = v;
    local_max = max(local_max, fabs(v));
  }
  const float amax = simd_max(local_max);
  const float scale = ue8m0_scale_from_amax(amax, amax_floor);
  const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t d = c * 32u + lane;
    q_fp8_out[base + uint64_t(d)] = f32_to_fp8_e4m3(vals[c] * inv_scale);
  }
  if (lane == 0u) {
    const uint64_t w_idx = uint64_t(t) * uint64_t(desc.n_heads) + uint64_t(h);
    const float w_raw = nc_load16(weights_in, w_idx, is_bf16);
    weights_out[w_idx] = w_raw * scale * w_scale;
  }
}

// Standalone callers can scatter. The graph emits contiguous rows, so
// the destination slot is just a base plus the local token number.
inline int32_t dsa_slot(const device int32_t* slots, uint t) { return slots[t]; }
inline int32_t dsa_slot(uint base, uint t) { return int32_t(base + t); }

// ---------------------------------------------------------------------------
// Impl 3: Fused Indexer K LayerNorm + FP8 Quant -> 132 B/tok Cache
// Grid: ceil(T / 4) x 1 x 1, TG: 128 threads (4 tokens per TG, 1 SG per token).
// ---------------------------------------------------------------------------
template <typename PtrK, typename PtrW, typename PtrB, typename PtrSlot>
inline void dsa_indexer_k_norm_write_impl(
    PtrK k_in,
    PtrW ln_weight,
    PtrB ln_bias,
    PtrSlot slot_mapping,
    device uint8_t* k_idx_cache,
    thread const DsaIndexerKWriteDesc& desc,
    uint tgid_x,
    uint sg,
    uint lane) {
  const uint32_t t = tgid_x * 4u + sg;
  if (t >= desc.T || desc.head_dim != kIdxHeadDim) {
    return;
  }
  const int32_t slot = dsa_slot(slot_mapping, t);
  if (slot < 0) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const float eps = as_type<float>(desc.eps_bits);
  const float amax_floor = as_type<float>(desc.amax_floor_bits);
  const uint64_t in_base = uint64_t(t) * uint64_t(kIdxHeadDim);

  float vals[4];
  float sum_local = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t d = c * 32u + lane;
    const float v = nc_load16(k_in, in_base + uint64_t(d), is_bf16);
    vals[c] = v;
    sum_local += v;
  }
  const float mean = simd_sum(sum_local) / float(kIdxHeadDim);

  float var_local = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    vals[c] -= mean;
    var_local = fma(vals[c], vals[c], var_local);
  }
  const float rstd = rsqrt(simd_sum(var_local) / float(kIdxHeadDim) + eps);

  float local_max = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t d = c * 32u + lane;
    const float w = nc_load16(ln_weight, uint64_t(d), is_bf16);
    const float b = nc_load16(ln_bias, uint64_t(d), is_bf16);
    const float normed = nc_round_io(fma(vals[c] * rstd, w, b), is_bf16);
    vals[c] = normed;
    local_max = max(local_max, fabs(normed));
  }
  const float amax = simd_max(local_max);
  const float scale = ue8m0_scale_from_amax(amax, amax_floor);
  const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

  const uint64_t row_byte = uint64_t(slot) * uint64_t(kIdxFp8RowBytes);
  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t d = c * 32u + lane;
    k_idx_cache[row_byte + uint64_t(d)] = f32_to_fp8_e4m3(vals[c] * inv_scale);
  }
  if (lane == 0u) {
    nc_write_f32_le(k_idx_cache, row_byte + uint64_t(kIdxHeadDim), scale);
  }
}

// ---------------------------------------------------------------------------
// Impl 4: Fused K/V FP8 Cache Writer (528 B/tok: 256 K + 256 V + 4x FP32 scales)
// Grid: T x 1 x 1, TG: 128 threads (4 SGs: K[0:128], K[128:256], V[0:128], V[128:256]).
// ---------------------------------------------------------------------------
template <typename PtrK, typename PtrV, typename PtrSlot>
inline void dsa_kv_fp8_write_impl(
    PtrK k_in,
    PtrV v_in,
    PtrSlot slot_mapping,
    device uint8_t* kv_cache,
    thread const DsaKvWriteDesc& desc,
    uint tgid_x,
    uint sg,
    uint lane) {
  const uint32_t t = tgid_x;
  if (t >= desc.T || desc.head_dim != kMqaHeadDim) {
    return;
  }
  const int32_t slot = dsa_slot(slot_mapping, t);
  if (slot < 0) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const float amax_floor = as_type<float>(desc.amax_floor_bits);
  const uint32_t is_v = sg >> 1;      // 0: K, 1: V
  const uint32_t grp = sg & 1u;       // 0: [0..127], 1: [128..255]
  const uint64_t in_base = uint64_t(t) * uint64_t(kMqaHeadDim) + uint64_t(grp) * 128u;

  float vals[4];
  float local_max = 0.0f;
  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t d = c * 32u + lane;
    const float v = (is_v == 0u) ? nc_load16(k_in, in_base + uint64_t(d), is_bf16)
                                 : nc_load16(v_in, in_base + uint64_t(d), is_bf16);
    vals[c] = v;
    local_max = max(local_max, fabs(v));
  }
  const float amax = simd_max(local_max);
  const float scale = ue8m0_scale_from_amax(amax, amax_floor);
  const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);

  const uint64_t row_byte = uint64_t(slot) * uint64_t(kKvFp8RowBytes);
  const uint64_t dst_off = row_byte + uint64_t(sg) * 128u;
  #pragma unroll
  for (uint32_t c = 0u; c < 4u; ++c) {
    const uint32_t d = c * 32u + lane;
    kv_cache[dst_off + uint64_t(d)] = f32_to_fp8_e4m3(vals[c] * inv_scale);
  }
  if (lane == 0u) {
    nc_write_f32_le(kv_cache, row_byte + 512u + uint64_t(sg) * 4u, scale);
  }
}

// ---------------------------------------------------------------------------
// Impl 5: Causal H=4 d=128 FP8 Lightning Indexer Scores
// score(q, k) = k_scale[k] * sum_{h=0..3} w[q, h] * max(0, dot(q_fp8[q, h], k_fp8[k]))
// Each simdgroup holds ROWS queries in registers and walks its own stripe of the live
// keys. Rows the bank holds in reserve are never visited, however far it has doubled,
// and scores past a query's own position stay unwritten: the top-k never reads them.
// Grid: stripes / 8 x ceil(Q / ROWS) x 1, TG: 256 threads (8 simdgroups).
// ---------------------------------------------------------------------------
template <uint32_t ROWS, typename PtrW, typename PtrQPos>
inline void dsa_indexer_scores_impl(
    const device uint8_t* q_fp8,
    PtrW weights_scaled,
    const device uint8_t* k_idx_cache,
    PtrQPos q_positions,
    device float* scores_out,
    thread const DsaIndexerScoresDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t q_base = tgid.y * ROWS;
  uint32_t valid[ROWS];
  uint32_t live = 0u;
  #pragma unroll
  for (uint32_t r = 0u; r < ROWS; ++r) {
    const int32_t q_pos = (q_base + r < desc.Q) ? int32_t(q_positions[q_base + r]) : -1;
    valid[r] = (q_pos < 0) ? 0u : min(desc.kv_len, uint32_t(q_pos) + 1u);
    live = max(live, valid[r]);
  }
  const uint32_t len = max(desc.min_keys, (live + desc.stripes - 1u) / desc.stripes);
  const uint32_t begin = (tgid.x * 8u + sg) * len;
  const uint32_t end = min(live, begin + len);
  if (begin >= end) {
    return;
  }

  // Every FP8 value is exact as half. FP32 registers would spill at six queries.
  half4 q_reg[ROWS][kIdxNumHeads];
  float w_reg[ROWS][kIdxNumHeads];
  #pragma unroll
  for (uint32_t r = 0u; r < ROWS; ++r) {
    const uint32_t q = min(q_base + r, desc.Q - 1u);
    #pragma unroll
    for (uint32_t h = 0u; h < kIdxNumHeads; ++h) {
      const uint32_t head = q * kIdxNumHeads + h;
      q_reg[r][h] = fp8x4_to_half4(nc_load_u32_aligned(q_fp8, head * kIdxHeadDim + lane * 4u));
      w_reg[r][h] = weights_scaled[head];
    }
  }
  for (uint32_t k = begin; k < end; ++k) {
    const uint64_t row_byte = uint64_t(k) * uint64_t(kIdxFp8RowBytes);
    const float4 kf = float4(fp8x4_to_half4(nc_load_u32_aligned(k_idx_cache, row_byte + lane * 4u)));
    const float k_scale =
        as_type<float>(nc_load_u32_aligned(k_idx_cache, row_byte + uint64_t(kIdxHeadDim)));
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS; ++r) {
      float total_score = 0.0f;
      #pragma unroll
      for (uint32_t h = 0u; h < kIdxNumHeads; ++h) {
        const float d = simd_sum(dot(float4(q_reg[r][h]), kf));
        total_score = fma(w_reg[r][h], (d > 0.0f) ? d : 0.0f, total_score);
      }
      if (lane == 0u && k < valid[r]) {
        scores_out[uint64_t(q_base + r) * uint64_t(desc.kv_len) + uint64_t(k)] = total_score * k_scale;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Impl 5b: The Same Scores as Matrix Products, for the Many Rows of a Prefill
// Eight simdgroups with four queries each unpack 32 keys at a time from their stripe of
// the live keys, once for all of them. Each multiplies its queries, as 16 head rows, with
// these keys: on the tensor units where the Mac has them, else with 8 x 8 matrix
// instructions. Either way no lane has to sum over the others. Sums in FP32 like Impl 5;
// only the order of the additions differs.
// Grid: stripes x ceil(Q / 32) x 1, TG: 256 threads (8 simdgroups).
// ---------------------------------------------------------------------------
template <typename PtrW, typename PtrQPos>
inline void dsa_indexer_scores_tile_impl(
    threadgroup half4* keys,  // [32 keys x 32]
    const device uint8_t* q_fp8,
    PtrW weights_scaled,
    const device uint8_t* k_idx_cache,
    PtrQPos q_positions,
    device float* scores_out,
    thread const DsaIndexerScoresDesc& desc,
    uint2 tgid,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t row = tgid.y * 32u + lane;
  const int32_t q_pos = (row < desc.Q) ? int32_t(q_positions[row]) : -1;
  const uint32_t live = min(desc.kv_len, uint32_t(simd_max(q_pos) + 1));
  const uint32_t len = max(desc.min_keys, (live + 32u * desc.stripes - 1u) / (32u * desc.stripes) * 32u);
  const uint32_t begin = tgid.x * len;
  const uint32_t end = min(live, begin + len);
  if (begin >= end) {
    return;
  }

  // The head rows run h0:q0..q3, h1:q0..q3, h2.., h3... Both kinds of product keep rows y
  // and y + 8 in one lane, and the same columns of the two other heads in lane ^ 16.
  const bool upper = (lane & 16u) != 0u;
  const uint32_t y = (upper ? 4u : 0u) | ((lane >> 1) & 3u);
  const uint32_t x = ((lane >> 2) & 2u) | (lane & 1u);
  const uint32_t query = tgid.y * 32u + sg * 4u + (y & 3u);
  const uint64_t q_head = uint64_t(min(query, desc.Q - 1u)) * kIdxNumHeads;
  float w[kIdxNumHeads];
  #pragma unroll
  for (uint32_t h = 0u; h < kIdxNumHeads; ++h) {
    w[h] = weights_scaled[q_head + h];
  }
#if MTPLX_HAS_METAL4_MPP
  // 16 x 32 x 16 products: a lane owns columns 4x to 4x + 3 of every 16.
  constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16, /*transpose_left=*/false, /*transpose_right=*/true, /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<shape, execution_simdgroup> mm;
  auto left = mm.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = mm.template get_right_input_cooperative_tensor<half, half, float>();
  auto dots = mm.template get_destination_cooperative_tensor<
      remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, float>();
  half4 q_reg[8][2];
  #pragma unroll
  for (uint32_t f = 0u; f < 8u; ++f) {
    const uint64_t word = (q_head + (y >> 2)) * 32u + f * 4u + x;
    q_reg[f][0] = fp8x4_to_half4(nc_load_u32_aligned(q_fp8, word * 4u));
    q_reg[f][1] = fp8x4_to_half4(nc_load_u32_aligned(q_fp8, (word + 64u) * 4u));
  }
#else
  // 8 x 8 x 8 products: a lane owns columns 2x and 2x + 1 of every 8.
  simdgroup_half8x8 q_reg[16][2];
  #pragma unroll
  for (uint32_t f = 0u; f < 16u; ++f) {
    #pragma unroll
    for (uint32_t part = 0u; part < 2u; ++part) {
      const uint64_t at = (q_head + (y >> 2) + part * 2u) * kIdxHeadDim + f * 8u + x * 2u;
      reinterpret_cast<thread half2&>(q_reg[f][part].thread_elements()) =
          half2(fp8_e4m3_to_half(q_fp8[at]), fp8_e4m3_to_half(q_fp8[at + 1u]));
    }
  }
#endif

  const uint32_t last = desc.kv_len - 1u;
  for (uint32_t k0 = begin; k0 < end; k0 += 32u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint32_t word = lid; word < 1024u; word += 256u) {
      keys[word] = fp8x4_to_half4(nc_load_u32_aligned(
          k_idx_cache, uint64_t(min(k0 + (word >> 5), last)) * kIdxFp8RowBytes + (word & 31u) * 4u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // This lane's four columns of keys 0 to 15 and of keys 16 to 31, for heads h and h + 2.
    float4 lo[2];
    float4 hi[2];
    uint4 col;
#if MTPLX_HAS_METAL4_MPP
    #pragma unroll
    for (ushort i = 0u; i < 16u; ++i) {
      dots[i] = 0.0f;
    }
    #pragma unroll
    for (uint32_t f = 0u; f < 8u; ++f) {
      #pragma unroll
      for (ushort part = 0u; part < 4u; ++part) {
        const half4 k = keys[(y + part * 8u) * 32u + f * 4u + x];
        #pragma unroll
        for (ushort c = 0u; c < 4u; ++c) {
          right[part * 4u + c] = k[c];
          if (part < 2u) {
            left[part * 4u + c] = q_reg[f][part][c];
          }
        }
      }
      mm.run(left, right, dots);
    }
    #pragma unroll
    for (ushort part = 0u; part < 2u; ++part) {
      const ushort at = part * 4u;
      lo[part] = float4(dots[at], dots[at + 1u], dots[at + 2u], dots[at + 3u]);
      hi[part] = float4(dots[at + 8u], dots[at + 9u], dots[at + 10u], dots[at + 11u]);
    }
    col = x * 4u + uint4(0u, 1u, 2u, 3u);
#else
    const threadgroup half* key_dims = reinterpret_cast<const threadgroup half*>(keys);
    simdgroup_float8x8 dots[2][4];
    #pragma unroll
    for (uint32_t b = 0u; b < 8u; ++b) {
      dots[b >> 2][b & 3u] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    #pragma unroll
    for (uint32_t f = 0u; f < 16u; ++f) {
      #pragma unroll
      for (uint32_t b = 0u; b < 4u; ++b) {
        const uint32_t at = (b * 8u + x * 2u) * kIdxHeadDim + f * 8u + y;
        simdgroup_half8x8 k;  // dims down, keys across
        reinterpret_cast<thread half2&>(k.thread_elements()) = half2(key_dims[at], key_dims[at + kIdxHeadDim]);
        simdgroup_multiply_accumulate(dots[0][b], q_reg[f][0], k, dots[0][b]);
        simdgroup_multiply_accumulate(dots[1][b], q_reg[f][1], k, dots[1][b]);
      }
    }
    #pragma unroll
    for (uint32_t part = 0u; part < 2u; ++part) {
      float2 mine[4];
      #pragma unroll
      for (uint32_t b = 0u; b < 4u; ++b) {
        mine[b] = reinterpret_cast<thread float2&>(dots[part][b].thread_elements());
      }
      lo[part] = float4(mine[0], mine[1]);
      hi[part] = float4(mine[2], mine[3]);
    }
    col = x * 2u + uint4(0u, 1u, 8u, 9u);
#endif

    // The lower lanes finish keys 0 to 15, the upper lanes keys 16 to 31.
    float4 own[2];
    float4 other[2];
    #pragma unroll
    for (uint32_t part = 0u; part < 2u; ++part) {
      own[part] = max(upper ? hi[part] : lo[part], 0.0f);
      other[part] = max(simd_shuffle_xor(upper ? lo[part] : hi[part], ushort(16)), 0.0f);
    }
    float4 total = w[0] * (upper ? other[0] : own[0]);
    total = fma(float4(w[1]), upper ? own[0] : other[0], total);
    total = fma(float4(w[2]), upper ? other[1] : own[1], total);
    total = fma(float4(w[3]), upper ? own[1] : other[1], total);
    if (query < desc.Q) {
      const uint4 key = k0 + (upper ? 16u : 0u) + col;
      #pragma unroll
      for (uint32_t c = 0u; c < 4u; ++c) {
        if (key[c] <= last) {
          scores_out[uint64_t(query) * desc.kv_len + key[c]] = total[c] * as_type<float>(nc_load_u32_aligned(
              k_idx_cache, uint64_t(key[c]) * kIdxFp8RowBytes + kIdxHeadDim));
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Impl 6: Single-Launch 100% Atomic-Free Coalesced Exact Radix Top-K Selection
// Grid: Q x 1 x 1, TG: 256 threads (8 simdgroups, <= 704 M1 safe).
// Keep matching keys on chip as the radix narrows. Serves short rows, and the many
// rows of a prefill until they grow long. Impl 6b spreads one row over every core.
// ---------------------------------------------------------------------------
template <typename PtrScore, typename PtrQPos>
inline void dsa_topk_select_impl(
    threadgroup DsaTopkTgStorage& tg,
    PtrScore scores,
    PtrQPos q_positions,
    device int32_t* topk_indices,
    thread const DsaTopkDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t qi = tgid_x;
  if (qi >= desc.Q || desc.topk == 0u) {
    return;
  }
  const int32_t q_pos = q_positions[qi];
  const uint32_t valid_len =
      (q_pos < 0) ? 0u : min(desc.kv_len, uint32_t(q_pos) + 1u);
  const uint64_t out_base = uint64_t(qi) * uint64_t(desc.topk);

  // Fast dense path: all valid causal tokens fit within topk.
  if (valid_len <= desc.topk) {
    for (uint32_t j = lid; j < desc.topk; j += 256u) {
      topk_indices[out_base + uint64_t(j)] = (j < valid_len) ? int32_t(j) : -1;
    }
    return;
  }

  const uint32_t row_stride =
      (desc.score_stride >= desc.kv_len) ? desc.score_stride : desc.kv_len;
  const uint64_t row_off = uint64_t(qi) * uint64_t(row_stride);

  uint32_t prefix_val = 0u;
  uint32_t prefix_mask = 0u;
  uint32_t remaining = desc.topk;
  uint32_t n = (valid_len + 255u - lid) >> 8;
  bool cached = false;

  // 8 passes x 4 bits = full exact 32-bit IEEE-754 order-preserving radix selection (0 atomics).
  for (uint32_t pass = 0u; pass < 8u; ++pass) {
    const uint32_t shift = 28u - pass * 4u;
    uint32_t local_cnt[16];
    #pragma unroll
    for (uint32_t b = 0u; b < 16u; ++b) {
      local_cnt[b] = 0u;
    }
    uint32_t retained = 0u;
    for (uint32_t j = 0u; j < n; ++j) {
      const uint32_t idx = j * 256u + lid;
      const uint32_t ord = cached ? tg.candidates[idx] : float_to_ord(scores[row_off + idx]);
      if ((ord & prefix_mask) == prefix_val) {
        // Until all matches fit, rescan the original stripe. Once cached,
        // retained <= j makes the in-place update safe for every lane.
        if (retained < 16u) {
          tg.candidates[retained * 256u + lid] = ord;
        }
        ++retained;
        const uint32_t bin = (ord >> shift) & 0xFu;
        local_cnt[bin] += 1u;
      }
    }
    if (retained <= 16u) {
      cached = true;
      n = retained;
    }
    #pragma unroll
    for (uint32_t b = 0u; b < 16u; ++b) {
      const uint32_t s_tot = simd_sum(local_cnt[b]);
      if (lane == 0u) {
        tg.sg_hist[sg * 16u + b] = s_tot;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const uint32_t bin = 15u - (lane & 15u);
      uint32_t sum_b = 0u;
      #pragma unroll
      for (uint32_t s = 0u; s < 8u; ++s) {
        sum_b += tg.sg_hist[s * 16u + bin];
      }
      const uint32_t above = simd_prefix_exclusive_sum(sum_b);
      if (lane < 16u && above < remaining && remaining <= above + sum_b) {
        tg.scalar[0] = bin;
        tg.scalar[1] = remaining - above;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    prefix_val |= (tg.scalar[0] << shift);
    prefix_mask |= (0xFu << shift);
    remaining = tg.scalar[1];
  }

  const uint32_t thresh = prefix_val;

  // Deterministic gather in ascending index order across 256 threads (ZERO global atomics).
  const uint32_t chunk = (valid_len + 255u) >> 8;
  const uint32_t j_start = lid * chunk;
  const uint32_t j_end = min(valid_len, j_start + chunk);
  uint32_t c_gt = 0u;
  uint32_t c_eq = 0u;
  for (uint32_t j = j_start; j < j_end; ++j) {
    const uint32_t ord = float_to_ord(scores[row_off + uint64_t(j)]);
    if (ord > thresh) {
      c_gt += 1u;
    } else if (ord == thresh) {
      c_eq += 1u;
    }
  }

  const uint32_t sg_excl_gt = simd_prefix_exclusive_sum(c_gt);
  const uint32_t sg_excl_eq = simd_prefix_exclusive_sum(c_eq);
  if (lane == 31u) {
    tg.gt_cnt[sg] = sg_excl_gt + c_gt;
    tg.eq_cnt[sg] = sg_excl_eq + c_eq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lid == 0u) {
    uint32_t run_gt = 0u;
    uint32_t run_eq = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
      const uint32_t g = tg.gt_cnt[s];
      const uint32_t e = tg.eq_cnt[s];
      tg.gt_cnt[8u + s] = run_gt;
      tg.eq_cnt[8u + s] = run_eq;
      run_gt += g;
      run_eq += e;
    }
    tg.scalar[2] = run_gt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t total_gt = tg.scalar[2];
  const uint32_t eq_quota = (desc.topk > total_gt) ? (desc.topk - total_gt) : 0u;
  uint32_t pos_gt = tg.gt_cnt[8u + sg] + sg_excl_gt;
  uint32_t pos_eq = tg.eq_cnt[8u + sg] + sg_excl_eq;

  for (uint32_t j = j_start; j < j_end; ++j) {
    const uint32_t ord = float_to_ord(scores[row_off + uint64_t(j)]);
    if (ord > thresh) {
      if (pos_gt < desc.topk) {
        topk_indices[out_base + uint64_t(pos_gt)] = int32_t(j);
        pos_gt += 1u;
      }
    } else if (ord == thresh) {
      if (pos_eq < eq_quota) {
        topk_indices[out_base + uint64_t(total_gt + pos_eq)] = int32_t(j);
        pos_eq += 1u;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Impl 6b: Exact Top-K Over a Long Row on Every Core, Two Reads per Score
//
//   bracket : one group per row ranks 256 evenly spread scores and picks a key
//             range [lo, hi] that should hold the k-th largest key.
//   collect : one simdgroup per stripe (1/256 of the row) lists the keys inside the
//             range and counts those above it and those equal to lo. First read.
//   cut     : one group per row narrows the lists to the exact k-th largest key and
//             turns the per-stripe counts into output slots.
//   place   : one simdgroup per stripe writes its winners. Second read.
//
// Same result as Impl 6: keys above the cut in ascending index order, then the
// lowest indices that tie with it. A range that misses the cut only costs time:
// `cut` then narrows the row itself instead of the lists.
// ---------------------------------------------------------------------------
constant constexpr uint32_t kTopkStripes = 256u;

// Keys per stripe: whole simdgroup rows, so every load stays coalesced.
inline uint32_t dsa_topk_stripe_len(uint32_t len) {
  return ((len + 32u * kTopkStripes - 1u) / (32u * kTopkStripes)) * 32u;
}

template <typename PtrQPos>
inline uint32_t dsa_topk_valid_len(PtrQPos q_positions, uint32_t kv_len, uint32_t qi) {
  const int32_t q_pos = q_positions[qi];
  return (q_pos < 0) ? 0u : min(kv_len, uint32_t(q_pos) + 1u);
}

// The keys `cut` works on, seen as one list: those `collect` listed, stripe after stripe, or
// the whole row when the sampled range missed the cut.
struct DsaTopkList {
  const device float* scores;     // the row
  const device uint32_t* listed;  // the row's first stripe
  uint32_t stride;                // keys kept free per stripe in `listed`
  bool from_row;
};

// A walk over places [at, end) of that list. Place p of the current stripe is listed[p + bias].
struct DsaTopkWalk {
  uint32_t at;
  uint32_t end;
  uint32_t edge;  // where the walk leaves the current stripe
  uint32_t bias;  // wraps on purpose
};

// Reads up to four keys and moves on. The mask says which of them count.
inline bool4 dsa_topk_read4(
    thread const DsaTopkList& list, threadgroup const uint32_t* first, thread DsaTopkWalk& walk,
    thread uint4& key) {
  const uint4 lanes = uint4(0u, 1u, 2u, 3u);
  const uint32_t at = walk.at;
  if (list.from_row) {
    const uint4 idx = min(at + lanes, walk.end - 1u);
    key = uint4(
        float_to_ord(list.scores[idx.x]), float_to_ord(list.scores[idx.y]),
        float_to_ord(list.scores[idx.z]), float_to_ord(list.scores[idx.w]));
    walk.at = at + 4u;
    return lanes < walk.end - at;
  }
  if (at >= walk.edge) {
    uint32_t stripe = 0u;  // the last stripe that starts at or before `at`
    for (uint32_t step = 128u; step != 0u; step >>= 1) {
      stripe += (first[stripe + step] <= at) ? step : 0u;
    }
    walk.edge = min(walk.end, first[stripe + 1u]);
    walk.bias = stripe * list.stride - first[stripe];
  }
  const uint32_t from = at + walk.bias;
  const uint32_t skip = from & 3u;
  const uint32_t take = min(walk.edge - at, 4u - skip);
  key = *reinterpret_cast<const device uint4*>(list.listed + (from - skip));
  walk.at = at + take;
  return (lanes >= skip) & (lanes < skip + take);
}

inline uint32_t dsa_lane_mask(bool flag) {
  return uint32_t(static_cast<simd_vote::vote_t>(simd_ballot(flag)));
}

// These groups spend their time waiting for loads, so keys move four at a time.
inline uint32_t dsa_count4(bool4 flag) {
  const uint4 one = uint4(flag);
  return one.x + one.y + one.z + one.w;
}

// The value at rank r among staged keys (0 = largest) is the smallest key with at
// most r larger ones. Counts them 16 at a time; unused places hold 0.
inline uint32_t dsa_keys_above(threadgroup const uint32_t* keys, uint32_t count, uint32_t key) {
  const threadgroup uint4* staged = reinterpret_cast<const threadgroup uint4*>(keys);
  uint32_t larger = 0u;
  for (uint32_t i = 0u; i < (count + 15u) >> 4; ++i) {
    larger += dsa_count4(staged[i * 4u] > key) + dsa_count4(staged[i * 4u + 1u] > key) +
              dsa_count4(staged[i * 4u + 2u] > key) + dsa_count4(staged[i * 4u + 3u] > key);
  }
  return larger;
}

// Both group steps begin with a barrier: `part` may still have readers from the last one.
inline uint2 dsa_group_min(threadgroup uint4* part, uint2 value, uint sg, uint lane) {
  uint2 all = simd_min(value);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 0u) {
    part[sg].xy = all;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint32_t s = 0u; s < 8u; ++s) {
    all = min(all, part[s].xy);
  }
  return all;
}

// Sums over the threads before this one; `total` holds the sums over all 256.
inline uint4 dsa_group_prefix(threadgroup uint4* part, uint4 value, thread uint4& total, uint sg, uint lane) {
  uint4 before = simd_prefix_exclusive_sum(value);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane == 31u) {
    part[sg] = before + value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = uint4(0u);
  for (uint32_t s = 0u; s < 8u; ++s) {
    before += (s < sg) ? part[s] : uint4(0u);
    total += part[s];
  }
  return before;
}

template <typename PtrQPos>
inline void dsa_topk_bracket_impl(
    threadgroup DsaTopkBracketTgStorage& tg,
    const device float* scores,
    PtrQPos q_positions,
    device uint32_t* bracket,
    thread const DsaTopkDesc& desc,
    uint qi,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t len = dsa_topk_valid_len(q_positions, desc.kv_len, qi);
  if (qi >= desc.Q || len <= desc.topk) {
    return;
  }
  // One score from each of 256 equal spans. The offset inside a span varies, so a
  // text that repeats with the span's period cannot hide its high scores.
  const uint32_t first = uint32_t((uint64_t(lid) * len) >> 8);
  const uint32_t span = uint32_t((uint64_t(lid + 1u) * len) >> 8) - first;
  const uint32_t pick = first + ((lid * 40503u) & 0xFFFFu) % max(span, 1u);
  const uint32_t key = float_to_ord(scores[uint64_t(qi) * uint64_t(desc.score_stride) + pick]);
  tg.staged[lid] = key;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float share = float(desc.topk) / float(len);
  const float rank = 256.0f * share;
  const float slack = 3.5f * sqrt(rank * (1.0f - share)) + 2.0f;
  const float larger = float(dsa_keys_above(tg.staged, 256u, key));
  const uint2 ends = dsa_group_min(
      tg.part,
      uint2(larger <= rank + slack ? key : 0xFFFFFFFFu, larger <= rank - slack ? key : 0xFFFFFFFFu),
      sg, lane);
  if (lid == 0u) {
    // Fewer samples than the rank asks for: that end of the range stays open.
    bracket[qi * 2u] = (rank + slack >= 256.0f) ? 0u : ends.x;
    bracket[qi * 2u + 1u] = ends.y;
  }
}

template <typename PtrQPos>
inline void dsa_topk_collect_impl(
    const device float* scores,
    PtrQPos q_positions,
    const device uint32_t* bracket,
    device uint32_t* tally,   // [Q, stripes, 4]: keys above the range, listed, equal to lo; largest listed key
    device uint32_t* listed,  // [Q, stripes, stripe_len(kv_len)]
    thread const DsaTopkDesc& desc,
    uint2 tgid,
    uint lane) {
  const uint32_t stripe = tgid.x;
  const uint32_t qi = tgid.y;
  const uint32_t len = dsa_topk_valid_len(q_positions, desc.kv_len, qi);
  if (len <= desc.topk) {
    return;
  }
  const uint32_t lo = bracket[qi * 2u];
  const uint32_t width = bracket[qi * 2u + 1u] - lo;
  const uint64_t row = uint64_t(qi) * uint64_t(desc.score_stride);
  const uint64_t slot = uint64_t(qi) * kTopkStripes + stripe;
  const uint64_t list = slot * dsa_topk_stripe_len(desc.kv_len);
  const uint32_t begin = stripe * dsa_topk_stripe_len(len);
  const uint32_t end = min(len, begin + dsa_topk_stripe_len(len));
  const uint32_t before = (1u << lane) - 1u;
  uint32_t above = 0u;
  uint32_t kept = 0u;
  uint32_t ties = 0u;
  uint32_t top = 0u;
  for (uint32_t j = begin; j < end; j += 32u) {
    const bool live = j + lane < end;
    const uint32_t key = live ? float_to_ord(scores[row + j + lane]) : 0u;
    const bool inside = live && key > lo && key - lo <= width;
    const uint32_t mask = dsa_lane_mask(inside);
    if (inside) {
      listed[list + kept + popcount(mask & before)] = key;
      top = max(top, key);
    }
    kept += popcount(mask);
    ties += popcount(dsa_lane_mask(live && key == lo));
    above += popcount(dsa_lane_mask(live && key > lo && key - lo > width));
  }
  top = simd_max(top);
  if (lane == 0u) {
    tally[slot * 4u] = above;
    tally[slot * 4u + 1u] = kept;
    tally[slot * 4u + 2u] = ties;
    tally[slot * 4u + 3u] = top;
  }
}

template <typename PtrQPos>
inline void dsa_topk_cut_impl(
    threadgroup DsaTopkCutTgStorage& tg,
    const device float* scores,
    PtrQPos q_positions,
    const device uint32_t* bracket,
    const device uint32_t* tally,
    const device uint32_t* listed,
    device uint32_t* cuts,   // [Q]: the k-th largest key
    device uint32_t* slots,  // [Q, stripes, 2]: first output slot above the cut, and of the ties
    thread const DsaTopkDesc& desc,
    uint qi,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t len = dsa_topk_valid_len(q_positions, desc.kv_len, qi);
  if (qi >= desc.Q || len <= desc.topk) {
    return;
  }
  const uint64_t slot = uint64_t(qi) * kTopkStripes;
  uint4 mine = uint4(tally[(slot + lid) * 4u], tally[(slot + lid) * 4u + 1u], tally[(slot + lid) * 4u + 2u], 0u);
  uint4 all;
  uint4 before = dsa_group_prefix(tg.part, mine, all, sg, lane);
  uint32_t lo = bracket[qi * 2u];
  if (all.x + all.y < desc.topk && desc.topk <= all.x + all.y + all.z) {
    // The cut is lo itself. Scores of exactly zero can tie by the thousand.
    slots[(slot + lid) * 2u] = before.x + before.y;
    slots[(slot + lid) * 2u + 1u] = all.x + all.y + before.z;
    if (lid == 0u) {
      cuts[qi] = lo;
    }
    return;
  }
  const uint32_t stripe_len = dsa_topk_stripe_len(len);
  DsaTopkList list = {
      scores + uint64_t(qi) * uint64_t(desc.score_stride),
      listed + slot * dsa_topk_stripe_len(desc.kv_len), dsa_topk_stripe_len(desc.kv_len),
      all.x >= desc.topk || all.x + all.y < desc.topk};
  uint32_t top = tally[(slot + lid) * 4u + 3u];
  lo += 1u;
  if (list.from_row) {
    before = uint4(0u, min(len, lid * stripe_len), 0u, 0u);
    mine = uint4(0u, min(len, (lid + 1u) * stripe_len) - before.y, 0u, 0u);
    all = uint4(0u, len, 0u, 0u);
    lo = 0u;
    top = 0xFFFFFFFFu;
  }
  tg.first[lid] = before.y;
  if (lid == 0u) {
    tg.first[kTopkStripes] = all.y;
  }
  // End the range at its largest key. The top end is often open, and 32 parts of
  // everything up to infinity would hold every key in one of them.
  const uint2 most = ~dsa_group_min(tg.part, ~uint2(top, mine.y), sg, lane);
  uint32_t width = most.x - lo;

  // Thread `lid` works on the list of stripe `lid`. When the high scores sit in one passage,
  // a few stripes hold most of the keys, and every thread takes an equal share instead.
  const uint32_t share = (all.y + 255u) >> 8;
  const bool own = most.y <= 2u * share + 16u;
  const uint32_t begin = own ? before.y : min(all.y, lid * share);
  const uint32_t end = own ? before.y + mine.y : min(all.y, begin + share);
  const DsaTopkWalk assigned = {begin, end, own ? end : 0u, lid * list.stride - before.y};
  uint32_t rank = desc.topk - all.x;  // the cut is the rank-th largest key in the range
  uint32_t left = all.y;
  uint32_t kept = end - begin;
  uint4 key;

  // Split the range 32 ways and keep the part with the cut, until its keys fit on chip.
  while (width != 0u && left > 256u) {
    const uint32_t shift = uint32_t(max(0, 27 - int32_t(clz(width))));
    for (uint32_t b = 0u; b < 32u; ++b) {
      tg.hist[b * 256u + lid] = 0u;
    }
    uint4 least = uint4(0xFFFFFFFFu);  // smallest keys in the range, and largest ones inverted
    uint4 largest = uint4(0xFFFFFFFFu);
    for (DsaTopkWalk walk = assigned; walk.at < end;) {
      const bool4 live = dsa_topk_read4(list, tg.first, walk, key);
      const bool4 in = live & (key >= lo) & (key - lo <= width);
      const uint4 column = ((key - lo) >> shift) * 256u + lid;
      least = min(least, select(uint4(0xFFFFFFFFu), key, in));
      largest = min(largest, select(uint4(0xFFFFFFFFu), ~key, in));
      #pragma unroll
      for (uint32_t c = 0u; c < 4u; ++c) {
        if (in[c]) {
          tg.hist[column[c]] += 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 total = uint4(0u);  // four parts per simdgroup
    #pragma unroll
    for (uint32_t c = lane; c < 256u; c += 32u) {
      const threadgroup uint16_t* col = &tg.hist[sg * 1024u + c];
      total += uint4(col[0], col[256], col[512], col[768]);
    }
    total = simd_sum(total);
    uint2 ends = simd_min(min(
        min(uint2(least.x, largest.x), uint2(least.y, largest.y)),
        min(uint2(least.z, largest.z), uint2(least.w, largest.w))));
    if (lane < 4u) {
      tg.bins[sg * 4u + lane] = total[lane];
    }
    if (lane == 0u) {
      tg.part[sg].xy = ends;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint32_t count = tg.bins[31u - lane];
      const uint32_t higher = simd_prefix_exclusive_sum(count);
      if (higher < rank && rank <= higher + count) {
        tg.pick = uint4(31u - lane, rank - higher, count, 0u);
      }
    }
    #pragma unroll
    for (uint32_t s = 0u; s < 8u; ++s) {
      ends = min(ends, tg.part[s].xy);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The new range is that part, cut down to the keys seen: ties end the search at once.
    const uint32_t step = tg.pick.x << shift;
    const uint32_t high = min(lo + step + min(width - step, (1u << shift) - 1u), ~ends.y);
    lo = max(lo + step, ends.x);
    width = high - lo;
    rank = tg.pick.y;
    left = tg.pick.z;
    kept = tg.hist[tg.pick.x * 256u + lid];
  }

  // Bring those keys on chip and rank each by counting. A range of one key needs no ranking.
  threadgroup uint32_t* staged = reinterpret_cast<threadgroup uint32_t*>(tg.hist);
  threadgroup uint2* ahead = reinterpret_cast<threadgroup uint2*>(tg.hist) + 128u;
  uint4 total;
  const uint32_t mark = dsa_group_prefix(tg.part, uint4(kept, 0u, 0u, 0u), total, sg, lane).x;
  staged[lid] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint2 won = uint2(0u, kept);  // of this share: keys above the cut, keys that tie with it
  uint32_t next = mark;
  for (DsaTopkWalk walk = assigned; walk.at < end;) {
    const bool4 live = dsa_topk_read4(list, tg.first, walk, key);
    const bool4 above_lo = live & (key >= lo);
    won.x += dsa_count4(above_lo & (key - lo > width));
    #pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
      if (above_lo[c] && key[c] - lo <= width && width != 0u) {
        staged[next] = key[c];
        ++next;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint32_t cut = lo;
  if (width != 0u) {
    const uint32_t candidate = staged[lid];
    const bool wins = lid < left && dsa_keys_above(staged, left, candidate) < rank;
    cut = dsa_group_min(tg.part, uint2(wins ? candidate : 0xFFFFFFFFu), sg, lane).x;
    won.y = 0u;
    for (uint32_t i = mark; i < mark + kept; ++i) {
      won += uint2(staged[i] > cut, staged[i] == cut);
    }
  }

  won = dsa_group_prefix(tg.part, uint4(won, 0u, 0u), total, sg, lane).xy;
  if (!own) {
    // Stripe `lid` starts inside some thread's share: add what that share holds before it.
    ahead[lid] = won;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint32_t stop = tg.first[lid];
    const uint32_t owner = min(stop / share, 255u);
    won = ahead[owner];
    for (DsaTopkWalk walk = {owner * share, stop, 0u, 0u}; walk.at < stop;) {
      const bool4 live = dsa_topk_read4(list, tg.first, walk, key);
      won += uint2(dsa_count4(live & (key > cut)), dsa_count4(live & (key == cut)));
    }
  }
  slots[(slot + lid) * 2u] = before.x + won.x;
  slots[(slot + lid) * 2u + 1u] = all.x + total.x + won.y;
  if (lid == 0u) {
    cuts[qi] = cut;
  }
}

template <typename PtrQPos, typename PtrCut>
inline void dsa_topk_place_impl(
    const device float* scores,
    PtrQPos q_positions,
    PtrCut cuts,
    const device uint32_t* slots,
    device int32_t* topk_indices,
    thread const DsaTopkDesc& desc,
    uint2 tgid,
    uint lane) {
  const uint32_t stripe = tgid.x;
  const uint32_t qi = tgid.y;
  const uint32_t len = dsa_topk_valid_len(q_positions, desc.kv_len, qi);
  const uint64_t out = uint64_t(qi) * uint64_t(desc.topk);
  if (len <= desc.topk) {
    for (uint32_t j = stripe * 32u + lane; j < desc.topk; j += 32u * kTopkStripes) {
      topk_indices[out + j] = (j < len) ? int32_t(j) : -1;
    }
    return;
  }
  const uint64_t row = uint64_t(qi) * uint64_t(desc.score_stride);
  const uint64_t slot = uint64_t(qi) * kTopkStripes + stripe;
  const uint32_t cut = cuts[qi];
  const uint32_t begin = stripe * dsa_topk_stripe_len(len);
  const uint32_t end = min(len, begin + dsa_topk_stripe_len(len));
  const uint32_t before = (1u << lane) - 1u;
  uint32_t gt = slots[slot * 2u];
  uint32_t eq = slots[slot * 2u + 1u];
  for (uint32_t j = begin; j < end; j += 32u) {
    const bool live = j + lane < end;
    const uint32_t key = live ? float_to_ord(scores[row + j + lane]) : 0u;
    const bool is_gt = live && key > cut;
    const bool is_eq = live && key == cut;
    const uint32_t gt_mask = dsa_lane_mask(is_gt);
    const uint32_t eq_mask = dsa_lane_mask(is_eq);
    const uint32_t at = is_gt ? gt + popcount(gt_mask & before) : eq + popcount(eq_mask & before);
    if ((is_gt || is_eq) && at < desc.topk) {
      topk_indices[out + at] = int32_t(j + lane);
    }
    gt += popcount(gt_mask);
    eq += popcount(eq_mask);
  }
}

// ---------------------------------------------------------------------------
// Impl 7: Fused 16:1 d=256 NoPE Sparse/Dense MQA Decode (+ Split-KV)
// Reads native 528 B/tok FP8 KV cache ONCE for all 16 Q heads simultaneously!
// Grid: split_kv x Q x 1, TG: 256 threads (8 simdgroups = 2 Q heads per SG).
// ---------------------------------------------------------------------------
template <typename PtrQ, typename PtrKvFp8, typename PtrKv16, typename PtrTopk, typename PtrQPos>
inline void dsa_sparse_mqa_decode_impl(
    threadgroup DsaMqaDecodeTgStorage& tg,
    PtrQ q_in,
    PtrKvFp8 kv_fp8_cache,
    PtrKv16 kv_f16_cache,
    PtrTopk topk_indices,
    PtrQPos q_positions,
    device uint16_t* out_direct,
    device float* partial_out,
    device float* partial_lse,
    thread const DsaMqaDecodeDesc& desc,
    uint2 tgid,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t split_id = tgid.x;
  const uint32_t qi = tgid.y;
  if (qi >= desc.Q || split_id >= desc.split_kv || desc.D != kMqaHeadDim || desc.Hq != kMqaNumQHeads) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool use_topk = (desc.use_topk != 0u);
  const bool kv_is_fp8 = (desc.kv_is_fp8 != 0u);
  const float sm_scale = as_type<float>(desc.softmax_scale_bits);
  const int32_t q_pos = q_positions[qi];
  const uint32_t valid_kv = (q_pos < 0) ? 0u : min(desc.kv_len, uint32_t(q_pos) + 1u);
  const uint32_t total_items = use_topk ? desc.topk : valid_kv;

  const uint32_t items_per_split = (total_items + desc.split_kv - 1u) / desc.split_kv;
  const uint32_t s_begin = split_id * items_per_split;
  const uint32_t s_end = min(total_items, s_begin + items_per_split);

  // Each of the 8 simdgroups holds 2 Q heads in registers (8 floats/lane x 2 heads).
  const uint32_t h0 = sg * 2u;
  const uint32_t h1 = h0 + 1u;
  const uint64_t q0_off = (uint64_t(qi) * uint64_t(kMqaNumQHeads) + uint64_t(h0)) * uint64_t(kMqaHeadDim);
  const uint64_t q1_off = q0_off + uint64_t(kMqaHeadDim);

  float q0[8];
  float q1[8];
  float acc0[8];
  float acc1[8];
  #pragma unroll
  for (uint32_t c = 0u; c < 8u; ++c) {
    const uint32_t d = c * 32u + lane;
    q0[c] = nc_load16(q_in, q0_off + uint64_t(d), is_bf16) * sm_scale;
    q1[c] = nc_load16(q_in, q1_off + uint64_t(d), is_bf16) * sm_scale;
    acc0[c] = 0.0f;
    acc1[c] = 0.0f;
  }

  float m0 = -INFINITY;
  float l0 = 0.0f;
  float m1 = -INFINITY;
  float l1 = 0.0f;

  const uint64_t topk_row_off = uint64_t(qi) * uint64_t(desc.topk);

  // Process selected KV slots in BK = 4 tiles collaboratively across all 256 threads.
  for (uint32_t s0 = s_begin; s0 < s_end; s0 += 4u) {
    const uint32_t n_tile = min(4u, s_end - s0);
    // Read the four adjacent picks together. Each pair of simdgroups stages
    // one row, then all heads consume the same valid rows in selection order.
    int32_t pick = -1;
    if (lane < n_tile) {
      const int32_t idx = use_topk ? topk_indices[topk_row_off + s0 + lane] : int32_t(s0 + lane);
      if (uint32_t(idx) < valid_kv) {
        pick = idx;
      }
    }

    // Collaboratively load and dequantize K and V for all valid slots in this 4-token tile.
    // 256 threads x 4 elems = 1024 floats = 4 x 256 (1 thread handles 4 contiguous dims).
    const uint32_t kk_load = lid >> 6;          // 0..3
    const uint32_t dim_base = (lid & 63u) * 4u; // 0..252 (aligned to 4, inside single 128-grp)
    const uint32_t grp = dim_base >> 7;         // 0 or 1
    const int32_t slot = simd_shuffle(pick, ushort(kk_load));
    if (slot >= 0) {
      const uint32_t tile_off = kk_load * kMqaHeadDim + dim_base;
      if (kv_is_fp8) {
        const uint64_t row_byte = uint64_t(slot) * uint64_t(kKvFp8RowBytes);
        const uint64_t sc = row_byte + 512u + grp * 4u;
        const float k_sc = as_type<float>(nc_load_u32_aligned(kv_fp8_cache, sc));
        const float v_sc = as_type<float>(nc_load_u32_aligned(kv_fp8_cache, sc + 8u));
        const uint32_t k = nc_load_u32_aligned(kv_fp8_cache, row_byte + dim_base);
        const uint32_t v = nc_load_u32_aligned(kv_fp8_cache, row_byte + 256u + dim_base);
        *reinterpret_cast<threadgroup float4*>(&tg.k_tile[tile_off]) = float4(fp8x4_to_half4(k)) * k_sc;
        *reinterpret_cast<threadgroup float4*>(&tg.v_tile[tile_off]) = float4(fp8x4_to_half4(v)) * v_sc;
      } else {
        const uint64_t row_u16 = uint64_t(slot) * 512u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
          const uint32_t d = dim_base + i;
          tg.k_tile[tile_off + i] = nc_load16(kv_f16_cache, row_u16 + uint64_t(d), is_bf16);
          tg.v_tile[tile_off + i] =
              nc_load16(kv_f16_cache, row_u16 + 256u + uint64_t(d), is_bf16);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t kk = 0u; kk < n_tile; ++kk) {
      if (simd_shuffle(pick, ushort(kk)) < 0) {
        continue;
      }
      const uint32_t tile_off = kk * kMqaHeadDim;
      float d0 = 0.0f;
      float d1 = 0.0f;
      #pragma unroll
      for (uint32_t c = 0u; c < 8u; ++c) {
        const float kv = tg.k_tile[tile_off + c * 32u + lane];
        d0 = fma(q0[c], kv, d0);
        d1 = fma(q1[c], kv, d1);
      }
      const float score0 = simd_sum(d0);
      const float score1 = simd_sum(d1);

      const float m0_new = max(m0, score0);
      const float a0 = (l0 == 0.0f) ? 0.0f : exp(m0 - m0_new);
      const float p0 = exp(score0 - m0_new);
      l0 = fma(l0, a0, p0);
      m0 = m0_new;

      const float m1_new = max(m1, score1);
      const float a1 = (l1 == 0.0f) ? 0.0f : exp(m1 - m1_new);
      const float p1 = exp(score1 - m1_new);
      l1 = fma(l1, a1, p1);
      m1 = m1_new;

      #pragma unroll
      for (uint32_t c = 0u; c < 8u; ++c) {
        const float vv = tg.v_tile[tile_off + c * 32u + lane];
        acc0[c] = fma(acc0[c], a0, p0 * vv);
        acc1[c] = fma(acc1[c], a1, p1 * vv);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (desc.split_kv == 1u) {
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
      const uint32_t d = c * 32u + lane;
      nc_store16(out_direct, q0_off + uint64_t(d), acc0[c] * inv_l0, is_bf16);
      nc_store16(out_direct, q1_off + uint64_t(d), acc1[c] * inv_l1, is_bf16);
    }
    return;
  }

  // Lock-free split-KV partial write: normalized output + log-sum-exp.
  const uint64_t p_base =
      (uint64_t(qi) * uint64_t(desc.split_kv) + uint64_t(split_id)) * uint64_t(kMqaNumQHeads);
  const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const float lse0 = (l0 > 0.0f) ? (m0 + log(l0)) : -INFINITY;
  const float lse1 = (l1 > 0.0f) ? (m1 + log(l1)) : -INFINITY;
  #pragma unroll
  for (uint32_t c = 0u; c < 8u; ++c) {
    const uint32_t d = c * 32u + lane;
    partial_out[(p_base + uint64_t(h0)) * uint64_t(kMqaHeadDim) + uint64_t(d)] = acc0[c] * inv_l0;
    partial_out[(p_base + uint64_t(h1)) * uint64_t(kMqaHeadDim) + uint64_t(d)] = acc1[c] * inv_l1;
  }
  if (lane == 0u) {
    partial_lse[p_base + uint64_t(h0)] = lse0;
    partial_lse[p_base + uint64_t(h1)] = lse1;
  }
}

// ---------------------------------------------------------------------------
// Impl 8: Lock-Free Split-KV LSE Merge
// Grid: Q x ceil(Hq / 4) x 1, TG: 128 threads (4 SGs = 4 Q heads).
// ---------------------------------------------------------------------------
template <typename PtrPOut, typename PtrPLse>
inline void dsa_mqa_split_reduce_impl(
    PtrPOut partial_out,
    PtrPLse partial_lse,
    device uint16_t* out,
    thread const DsaMqaSplitReduceDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t qi = tgid.x;
  const uint32_t h = tgid.y * 4u + sg;
  if (qi >= desc.Q || h >= desc.Hq || desc.D != kMqaHeadDim) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);

  float max_lse = -INFINITY;
  for (uint32_t sp = 0u; sp < desc.split_kv; ++sp) {
    const uint64_t lse_idx =
        (uint64_t(qi) * uint64_t(desc.split_kv) + uint64_t(sp)) * uint64_t(desc.Hq) + uint64_t(h);
    max_lse = max(max_lse, partial_lse[lse_idx]);
  }

  float acc[8];
  #pragma unroll
  for (uint32_t c = 0u; c < 8u; ++c) {
    acc[c] = 0.0f;
  }
  float sum_w = 0.0f;

  if (max_lse > -INFINITY) {
    for (uint32_t sp = 0u; sp < desc.split_kv; ++sp) {
      const uint64_t head_idx =
          (uint64_t(qi) * uint64_t(desc.split_kv) + uint64_t(sp)) * uint64_t(desc.Hq) + uint64_t(h);
      const float lse = partial_lse[head_idx];
      if (lse > -INFINITY) {
        const float w = exp(lse - max_lse);
        sum_w += w;
        const uint64_t base = head_idx * uint64_t(kMqaHeadDim);
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const uint32_t d = c * 32u + lane;
          acc[c] = fma(w, partial_out[base + uint64_t(d)], acc[c]);
        }
      }
    }
  }

  const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
  const uint64_t dst_base = (uint64_t(qi) * uint64_t(desc.Hq) + uint64_t(h)) * uint64_t(kMqaHeadDim);
  #pragma unroll
  for (uint32_t c = 0u; c < 8u; ++c) {
    const uint32_t d = c * 32u + lane;
    nc_store16(out, dst_base + uint64_t(d), acc[c] * inv_w, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 9: Dual-Path MMA 16:1 d=256 NoPE Sparse/Dense MQA Prefill
// Uses Metal 4.0 MPP (M5 NAX) OR portable simdgroup_half8x8 (M1-M4).
// Reads native 528 B/tok FP8 KV directly with bank-conflict-free TG staging
// (<= 18 KiB) and dynamic range scaling so half MMA preserves full FP32 range!
// Grid: Q x 1 x 1, TG: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
template <typename PtrQ, typename PtrKvFp8, typename PtrKv16, typename PtrTopk, typename PtrQPos>
inline void dsa_sparse_mqa_prefill_impl(
    threadgroup DsaMqaPrefillTgStorage& tg,
    PtrQ q_in,
    PtrKvFp8 kv_fp8_cache,
    PtrKv16 kv_f16_cache,
    PtrTopk topk_indices,
    PtrQPos q_positions,
    device uint16_t* out,
    thread const DsaMqaPrefillDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t qi = tgid_x;
  if (qi >= desc.Q || desc.D != kMqaHeadDim || desc.Hq != kMqaNumQHeads) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool use_topk = (desc.use_topk != 0u);
  const bool kv_is_fp8 = (desc.kv_is_fp8 != 0u);
  const float sm_scale = as_type<float>(desc.softmax_scale_bits);
  const int32_t q_pos = q_positions[qi];
  const uint32_t valid_kv = (q_pos < 0) ? 0u : min(desc.kv_len, uint32_t(q_pos) + 1u);
  const uint32_t total_items = use_topk ? desc.topk : valid_kv;

  // Stage Q[16, 256] normalized per head into half tg.q_tile (preserves full FP32 range!).
  for (uint32_t h = sg; h < kMqaNumQHeads; h += 4u) {
    const uint64_t q_off = (uint64_t(qi) * uint64_t(kMqaNumQHeads) + uint64_t(h)) * uint64_t(kMqaHeadDim);
    float q_reg[8];
    float local_max = 0.0f;
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
      const uint32_t d = c * 32u + lane;
      const float v = nc_load16(q_in, q_off + uint64_t(d), is_bf16);
      q_reg[c] = v;
      local_max = max(local_max, fabs(v));
    }
    float q_scale = 1.0f;
    float inv_q = 1.0f;
    if (is_bf16) {
      const float qmax = simd_max(local_max);
      nc_pow2_scale_pair(qmax, q_scale, inv_q);
    }
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
      const uint32_t d = c * 32u + lane;
      tg.q_tile[h * kPrefillLD + d] = half(q_reg[c] * inv_q);
    }
    if (lane == 0u) {
      tg.q_scale[h] = q_scale * sm_scale;
      tg.m_row[h] = -INFINITY;
      tg.l_row[h] = 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each of the 4 simdgroups owns a 16 x 64 output column slice of O[16, 256]
  // (sg covers cols [sg * 64, sg * 64 + 64), held in FP32 registers/coop-tensor!).
  const uint32_t d_sg_base = sg * 64u;

#if MTPLX_HAS_METAL4_MPP
  // QK^T: [16, 32] x [16, 32]^T -> [16, 16] per SG (each SG reduces 64 D cols, then sums 4 SGs).
  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroup> mm_qk;

  // PV: [16, 16] x [16, 32] -> [16, 32] (2 tiles along N to cover 64 D cols per SG).
  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 16,
      /*transpose_left=*/false,
      /*transpose_right=*/false,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroup> mm_pv;

  auto tP_proto = tensor<threadgroup half, extents<int, int(kPrefillLDS), 16>, tensor_inline>(
      &tg.sp.p_f16[0], extents<int, int(kPrefillLDS), 16>());
  auto tV_proto = tensor<threadgroup half, extents<int, int(kPrefillLD), 16>, tensor_inline>(
      &tg.kv_tile[0], extents<int, int(kPrefillLD), 16>());
  auto ct_o0 = mm_pv.get_destination_cooperative_tensor<
      decltype(tP_proto.slice<16, 16>(0, 0)),
      decltype(tV_proto.slice<32, 16>(0, 0)),
      float>();
  auto ct_o1 = mm_pv.get_destination_cooperative_tensor<
      decltype(tP_proto.slice<16, 16>(0, 0)),
      decltype(tV_proto.slice<32, 16>(0, 0)),
      float>();
  auto ct_pv_tmp = mm_pv.get_destination_cooperative_tensor<
      decltype(tP_proto.slice<16, 16>(0, 0)),
      decltype(tV_proto.slice<32, 16>(0, 0)),
      float>();
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
    if (ct_o0.is_valid_element(i)) {
      ct_o0[i] = 0.0f;
      ct_o1[i] = 0.0f;
    }
  }
#else
  // Portable M1-M4 simdgroup_half8x8 -> FP32 accumulators:
  // Each SG owns [16 rows x 64 D cols] = 2 (m) x 8 (n) 8x8 blocks -> 16 blocks x 2 elems/lane = 32 floats.
  float o_acc[2][8][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
      o_acc[tm][tn][0] = 0.0f;
      o_acc[tm][tn][1] = 0.0f;
    }
  }
#endif

  const uint64_t topk_row_off = uint64_t(qi) * uint64_t(desc.topk);

  // Tile over selected KV tokens in BK = 16 steps.
  for (uint32_t s0 = 0u; s0 < total_items; s0 += kPrefillBK) {
    const uint32_t n_tile = min(kPrefillBK, total_items - s0);
    int32_t slots[kPrefillBK];
    bool any_valid = false;
    for (uint32_t kk = 0u; kk < kPrefillBK; ++kk) {
      int32_t idx = -1;
      if (kk < n_tile) {
        idx = use_topk ? topk_indices[topk_row_off + uint64_t(s0 + kk)] : int32_t(s0 + kk);
        if (idx < 0 || idx > q_pos || uint32_t(idx) >= desc.kv_len) {
          idx = -1;
        }
      }
      slots[kk] = idx;
      if (idx >= 0) {
        any_valid = true;
      }
    }
    if (!any_valid) {
      continue;
    }

    // Step 1: Load and normalize BK = 16 K rows into tg.kv_tile (reused for V later!).
    for (uint32_t kk = sg; kk < kPrefillBK; kk += 4u) {
      const int32_t slot = slots[kk];
      if (slot < 0) {
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          tg.kv_tile[kk * kPrefillLD + c * 32u + lane] = half(0.0f);
        }
        if (lane == 0u) {
          tg.kv_scale[kk] = 0.0f;
        }
      } else if (kv_is_fp8) {
        const uint64_t row_byte = uint64_t(slot) * uint64_t(kKvFp8RowBytes);
        const float sc0 = nc_read_f32_le(kv_fp8_cache, row_byte + 512u);
        const float sc1 = nc_read_f32_le(kv_fp8_cache, row_byte + 516u);
        const float smax = max(fabs(sc0), fabs(sc1));
        float k_scale = 0.0f;
        float inv_k_scale = 0.0f;
        nc_pow2_scale_pair(smax, k_scale, inv_k_scale);
        const float r0 = sc0 * inv_k_scale;
        const float r1 = sc1 * inv_k_scale;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          const uint32_t d = c * 32u + lane;
          tg.kv_tile[kk * kPrefillLD + d] = half(kFp8E4M3Lut[kv_fp8_cache[row_byte + uint64_t(d)]] * r0);
        }
        #pragma unroll
        for (uint32_t c = 4u; c < 8u; ++c) {
          const uint32_t d = c * 32u + lane;
          tg.kv_tile[kk * kPrefillLD + d] = half(kFp8E4M3Lut[kv_fp8_cache[row_byte + uint64_t(d)]] * r1);
        }
        if (lane == 0u) {
          tg.kv_scale[kk] = k_scale;
        }
      } else {
        const uint64_t row_u16 = uint64_t(slot) * 512u;
        float k_reg[8];
        float local_max = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const uint32_t d = c * 32u + lane;
          const float v = nc_load16(kv_f16_cache, row_u16 + uint64_t(d), is_bf16);
          k_reg[c] = v;
          local_max = max(local_max, fabs(v));
        }
        float k_scale = 1.0f;
        float inv_k = 1.0f;
        if (is_bf16) {
          const float kmax = simd_max(local_max);
          nc_pow2_scale_pair(kmax, k_scale, inv_k);
        }
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const uint32_t d = c * 32u + lane;
          tg.kv_tile[kk * kPrefillLD + d] = half(k_reg[c] * inv_k);
        }
        if (lane == 0u) {
          tg.kv_scale[kk] = k_scale;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Compute S[16, 16] = Q[16, 256] @ K[16, 256]^T using hardware MMA.
    // All 4 simdgroups compute 4 non-overlapping 4-row or 2x2 8x8 tiles of S[16, 16]
    // cleanly without any cross-SG reduction!
#if MTPLX_HAS_METAL4_MPP
    // SG 0 computes the full 16x16 QK^T across all 8 chunks of 32 dims using Metal 4 MPP
    // (keeping zero cross-SG merge overhead), while SGs 1..3 wait at the barrier;
    // actually split along K_tile? No: 16x16x32 MPP is 1 tensor instruction per 32-slice,
    // so 8 instructions total in SG 0! Even better, 4 SGs each compute 1 of 4 8x8? MPP min is 16x16.
    // Running all 8 K-slices in SG 0 takes ~16 cycles and writes tg.sp.s_f32 directly!
    if (sg == 0u) {
      auto tQ_full = tensor<threadgroup half, extents<int, int(kPrefillLD), 16>, tensor_inline>(
          &tg.q_tile[0], extents<int, int(kPrefillLD), 16>());
      auto tK_full = tensor<threadgroup half, extents<int, int(kPrefillLD), 16>, tensor_inline>(
          &tg.kv_tile[0], extents<int, int(kPrefillLD), 16>());
      auto ct_s = mm_qk.get_destination_cooperative_tensor<
          decltype(tQ_full.slice<32, 16>(0, 0)),
          decltype(tK_full.slice<32, 16>(0, 0)),
          float>();
      #pragma unroll
      for (uint16_t i = 0u; i < ct_s.get_capacity(); ++i) {
        if (ct_s.is_valid_element(i)) {
          ct_s[i] = 0.0f;
        }
      }
      #pragma unroll
      for (int d0 = 0; d0 < int(kMqaHeadDim); d0 += 32) {
        auto q_slice = tQ_full.slice<32, 16>(d0, 0);
        auto k_slice = tK_full.slice<32, 16>(d0, 0);
        mm_qk.run(q_slice, k_slice, ct_s);
      }
      #pragma unroll
      for (uint16_t i = 0u; i < ct_s.get_capacity(); ++i) {
        if (ct_s.is_valid_element(i)) {
          const auto coord = ct_s.get_multidimensional_index(i);
          const uint32_t col_k = uint32_t(coord[0]);
          const uint32_t row_h = uint32_t(coord[1]);
          tg.sp.s_f32[row_h * kPrefillLDS + col_k] =
              (slots[col_k] >= 0) ? (ct_s[i] * tg.q_scale[row_h] * tg.kv_scale[col_k]) : -INFINITY;
        }
      }
    }
#else
    // Portable M1-M4: 4 simdgroups compute the 2x2 grid of 8x8 blocks of S[16, 16] in parallel!
    {
      const uint32_t tm = sg >> 1;  // 0 or 1 -> rows [tm*8, tm*8+8)
      const uint32_t tn = sg & 1u;  // 0 or 1 -> cols [tn*8, tn*8+8)
      simdgroup_float8x8 c_s = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      #pragma unroll
      for (uint32_t d0 = 0u; d0 < kMqaHeadDim; d0 += 8u) {
        simdgroup_half8x8 a_q;
        simdgroup_half8x8 b_k;
        simdgroup_load(a_q, &tg.q_tile[(tm * 8u) * kPrefillLD + d0], kPrefillLD, ulong2(0, 0), false);
        simdgroup_load(b_k, &tg.kv_tile[(tn * 8u) * kPrefillLD + d0], kPrefillLD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(c_s, a_q, b_k, c_s);
      }
      simdgroup_store(c_s, &tg.sp.s_f32[(tm * 8u) * kPrefillLDS + tn * 8u], kPrefillLDS, ulong2(0, 0), false);
      // The whole group waits: on an M2 a thread can read past a matrix store that only a simdgroup_barrier follows.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // Apply dynamic scales & invalid-slot masking across the 8x8 block (2 elems/lane).
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t row_h = tm * 8u + (flat >> 3);
        const uint32_t col_k = tn * 8u + (flat & 7u);
        const float raw_s = tg.sp.s_f32[row_h * kPrefillLDS + col_k];
        tg.sp.s_f32[row_h * kPrefillLDS + col_k] =
            (slots[col_k] >= 0) ? (raw_s * tg.q_scale[row_h] * tg.kv_scale[col_k]) : -INFINITY;
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Load BK = 16 V rows into tg.kv_tile (reusing K's TG buffer!).
    for (uint32_t kk = sg; kk < kPrefillBK; kk += 4u) {
      const int32_t slot = slots[kk];
      if (slot < 0) {
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          tg.kv_tile[kk * kPrefillLD + c * 32u + lane] = half(0.0f);
        }
        if (lane == 0u) {
          tg.kv_scale[kk] = 0.0f;
        }
      } else if (kv_is_fp8) {
        const uint64_t row_byte = uint64_t(slot) * uint64_t(kKvFp8RowBytes);
        const float sc0 = nc_read_f32_le(kv_fp8_cache, row_byte + 520u);
        const float sc1 = nc_read_f32_le(kv_fp8_cache, row_byte + 524u);
        const float smax = max(fabs(sc0), fabs(sc1));
        float v_scale = 0.0f;
        float inv_v_scale = 0.0f;
        nc_pow2_scale_pair(smax, v_scale, inv_v_scale);
        const float r0 = sc0 * inv_v_scale;
        const float r1 = sc1 * inv_v_scale;
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          const uint32_t d = c * 32u + lane;
          tg.kv_tile[kk * kPrefillLD + d] =
              half(kFp8E4M3Lut[kv_fp8_cache[row_byte + 256u + uint64_t(d)]] * r0);
        }
        #pragma unroll
        for (uint32_t c = 4u; c < 8u; ++c) {
          const uint32_t d = c * 32u + lane;
          tg.kv_tile[kk * kPrefillLD + d] =
              half(kFp8E4M3Lut[kv_fp8_cache[row_byte + 256u + uint64_t(d)]] * r1);
        }
        if (lane == 0u) {
          tg.kv_scale[kk] = v_scale;
        }
      } else {
        const uint64_t row_u16 = uint64_t(slot) * 512u + 256u;
        float v_reg[8];
        float local_max = 0.0f;
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const uint32_t d = c * 32u + lane;
          const float v = nc_load16(kv_f16_cache, row_u16 + uint64_t(d), is_bf16);
          v_reg[c] = v;
          local_max = max(local_max, fabs(v));
        }
        float v_scale = 1.0f;
        float inv_v = 1.0f;
        if (is_bf16) {
          const float vmax = simd_max(local_max);
          nc_pow2_scale_pair(vmax, v_scale, inv_v);
        }
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
          const uint32_t d = c * 32u + lane;
          tg.kv_tile[kk * kPrefillLD + d] = half(v_reg[c] * inv_v);
        }
        if (lane == 0u) {
          tg.kv_scale[kk] = v_scale;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 4: Online FlashAttention softmax per Q head + fold V dynamic scales into P_f16.
    // Since every kv_scale[kk] is a power of two (or 0), v_tile_scale is an exact power of two.
    float v_tile_raw = 0.0f;
    for (uint32_t kk = 0u; kk < kPrefillBK; ++kk) {
      v_tile_raw = max(v_tile_raw, tg.kv_scale[kk]);
    }
    float v_tile_max = 0.0f;
    float inv_v_tile = 0.0f;
    nc_pow2_scale_pair(v_tile_raw, v_tile_max, inv_v_tile);

    // 16 heads processed across 16 threads (lid < 16); compute online softmax once in registers,
    // then barrier before writing p_f16 into the shared sp union.
    half p_local[kPrefillBK];
    if (lid < kMqaNumQHeads) {
      const uint32_t h = lid;
      float s_row[kPrefillBK];
      float tile_m = -INFINITY;
      for (uint32_t kk = 0u; kk < kPrefillBK; ++kk) {
        const float sv = tg.sp.s_f32[h * kPrefillLDS + kk];
        s_row[kk] = sv;
        tile_m = max(tile_m, sv);
      }
      const float m_old = tg.m_row[h];
      const float l_old = tg.l_row[h];
      const float m_new = max(m_old, tile_m);
      const float alpha = (l_old == 0.0f || m_new == -INFINITY) ? 0.0f : exp(m_old - m_new);
      float p_sum = 0.0f;
      for (uint32_t kk = 0u; kk < kPrefillBK; ++kk) {
        const float p = (s_row[kk] > -INFINITY && m_new > -INFINITY) ? exp(s_row[kk] - m_new) : 0.0f;
        p_sum += p;
        p_local[kk] = half(p * tg.kv_scale[kk] * inv_v_tile);
      }
      tg.m_row[h] = m_new;
      tg.l_row[h] = fma(l_old, alpha, p_sum);
      tg.alpha_row[h] = alpha;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < kMqaNumQHeads) {
      const uint32_t h = lid;
      for (uint32_t kk = 0u; kk < kPrefillBK; ++kk) {
        tg.sp.p_f16[h * kPrefillLDS + kk] = p_local[kk];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 5: O[16, 256] = alpha * O + v_tile_max * (P_eff[16, 16] @ V[16, 256]) via MMA!
#if MTPLX_HAS_METAL4_MPP
    {
      auto tP = tensor<threadgroup half, extents<int, int(kPrefillLDS), 16>, tensor_inline>(
          &tg.sp.p_f16[0], extents<int, int(kPrefillLDS), 16>());
      auto tV = tensor<threadgroup half, extents<int, int(kPrefillLD), 16>, tensor_inline>(
          &tg.kv_tile[0], extents<int, int(kPrefillLD), 16>());
      auto p_slice = tP.slice<16, 16>(0, 0);
      auto v_slice0 = tV.slice<32, 16>(int(d_sg_base), 0);
      auto v_slice1 = tV.slice<32, 16>(int(d_sg_base + 32u), 0);

      // First 32 cols of this SG's 64-col slice
      mm_pv.run(p_slice, v_slice0, ct_pv_tmp);
      #pragma unroll
      for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
        if (ct_o0.is_valid_element(i)) {
          const uint32_t row_h = uint32_t(ct_o0.get_multidimensional_index(i)[1]);
          ct_o0[i] = fma(ct_o0[i], tg.alpha_row[row_h], v_tile_max * ct_pv_tmp[i]);
        }
      }
      // Second 32 cols of this SG's 64-col slice
      mm_pv.run(p_slice, v_slice1, ct_pv_tmp);
      #pragma unroll
      for (uint16_t i = 0u; i < ct_o1.get_capacity(); ++i) {
        if (ct_o1.is_valid_element(i)) {
          const uint32_t row_h = uint32_t(ct_o1.get_multidimensional_index(i)[1]);
          ct_o1[i] = fma(ct_o1[i], tg.alpha_row[row_h], v_tile_max * ct_pv_tmp[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    // Portable M1-M4: each SG multiplies P[16, 16] @ V[16, d_sg_base..d_sg_base+64) via 8x8 tiles.
    // Stage temporary 8x8 output into tg.sp.s_f32 AFTER reading P into a_p registers?
    // Wait: P is still in tg.sp.p_f16! Load all 4 8x8 blocks of P[16,16] into simdgroup_half8x8
    // registers ONCE before barrier, then reuse tg.sp.s_f32 (4 x 64 floats = 1024 B <= 1152 B!)
    // as per-SG 8x8 staging!
    {
      simdgroup_half8x8 p00, p01, p10, p11;
      simdgroup_load(p00, &tg.sp.p_f16[0], kPrefillLDS, ulong2(0, 0), false);
      simdgroup_load(p01, &tg.sp.p_f16[8], kPrefillLDS, ulong2(0, 0), false);
      simdgroup_load(p10, &tg.sp.p_f16[8 * kPrefillLDS], kPrefillLDS, ulong2(0, 0), false);
      simdgroup_load(p11, &tg.sp.p_f16[8 * kPrefillLDS + 8], kPrefillLDS, ulong2(0, 0), false);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint32_t tn = 0u; tn < 8u; ++tn) {
        const uint32_t col_d = d_sg_base + tn * 8u;
        simdgroup_half8x8 v0, v1;
        simdgroup_load(v0, &tg.kv_tile[col_d], kPrefillLD, ulong2(0, 0), false);
        simdgroup_load(v1, &tg.kv_tile[8 * kPrefillLD + col_d], kPrefillLD, ulong2(0, 0), false);

        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
          simdgroup_float8x8 c_pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
          simdgroup_multiply_accumulate(c_pv, (tm == 0u) ? p00 : p10, v0, c_pv);
          simdgroup_multiply_accumulate(c_pv, (tm == 0u) ? p01 : p11, v1, c_pv);
          simdgroup_store(c_pv, &tg.sp.s_f32[sg * 64u], 8u, ulong2(0, 0), false);
          threadgroup_barrier(mem_flags::mem_threadgroup);
          #pragma unroll
          for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t flat = lane + e * 32u;
            const uint32_t row_h = tm * 8u + (flat >> 3);
            const float pv_val = tg.sp.s_f32[sg * 64u + flat];
            o_acc[tm][tn][e] = fma(o_acc[tm][tn][e], tg.alpha_row[row_h], v_tile_max * pv_val);
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
  }

  // Final normalization & store O[qi, 0..15, 0..255].
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o0.get_capacity(); ++i) {
    if (ct_o0.is_valid_element(i)) {
      const auto coord = ct_o0.get_multidimensional_index(i);
      const uint32_t d = d_sg_base + uint32_t(coord[0]);
      const uint32_t h = uint32_t(coord[1]);
      const float inv_l = (tg.l_row[h] > 0.0f) ? (1.0f / tg.l_row[h]) : 0.0f;
      const uint64_t dst = (uint64_t(qi) * uint64_t(kMqaNumQHeads) + uint64_t(h)) * uint64_t(kMqaHeadDim) + uint64_t(d);
      nc_store16(out, dst, ct_o0[i] * inv_l, is_bf16);
    }
  }
  #pragma unroll
  for (uint16_t i = 0u; i < ct_o1.get_capacity(); ++i) {
    if (ct_o1.is_valid_element(i)) {
      const auto coord = ct_o1.get_multidimensional_index(i);
      const uint32_t d = d_sg_base + 32u + uint32_t(coord[0]);
      const uint32_t h = uint32_t(coord[1]);
      const float inv_l = (tg.l_row[h] > 0.0f) ? (1.0f / tg.l_row[h]) : 0.0f;
      const uint64_t dst = (uint64_t(qi) * uint64_t(kMqaNumQHeads) + uint64_t(h)) * uint64_t(kMqaHeadDim) + uint64_t(d);
      nc_store16(out, dst, ct_o1[i] * inv_l, is_bf16);
    }
  }
#else
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 8u; ++tn) {
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t h = tm * 8u + (flat >> 3);
        const uint32_t d = d_sg_base + tn * 8u + (flat & 7u);
        const float inv_l = (tg.l_row[h] > 0.0f) ? (1.0f / tg.l_row[h]) : 0.0f;
        const uint64_t dst =
            (uint64_t(qi) * uint64_t(kMqaNumQHeads) + uint64_t(h)) * uint64_t(kMqaHeadDim) + uint64_t(d);
        nc_store16(out, dst, o_acc[tm][tn][e] * inv_l, is_bf16);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Impl 10: Prompts on tensor units while the history is short.
//
// Every query has its own list of 2,048 rows, so reading list by list fetches and decodes a row
// again for each query. Up to a few lists' worth of history it is less work to let the matrix units
// multiply every query with every row: 32 queries of a head share one read, and rows a query did
// not pick get weight zero. Same rows, same softmax, FP32 sums in another order.
// ---------------------------------------------------------------------------
// One FP8 cache row as 512 bfloats, exactly. Rows past the end are zero. Grid: rows, 32 threads.
inline void dsa_unpack_rows_impl(const device uchar* cache, device ushort* out, uint kv_len, uint row, uint lane) {
  device ushort4* to = reinterpret_cast<device ushort4*>(out + ulong(row) * 512u + lane * 16u);
  const device uchar* from = cache + ulong(row) * kKvFp8RowBytes;
  // A half holds every E4M3 number at 1/256 of its value: same sign and mantissa, wider exponent.
  const float scale = row < kv_len ? 256.f * (*reinterpret_cast<const device float4*>(from + 512u))[lane >> 3] : 0.f;
  const uint4 words = row < kv_len ? *reinterpret_cast<const device uint4*>(from + lane * 16u) : uint4(0u);
  #pragma unroll
  for (uint i = 0; i < 4u; ++i) {
    const ushort4 code = ushort4(as_type<uchar4>(words[i]));
    const float4 value = float4(as_type<half4>(ushort4((code & 0x80) << 8 | (code & 0x7f) << 7))) * scale;
    to[i] = ushort4(as_type<uint4>(value) >> 16);
  }
}

// Bit r of query q: may q look at row r. Grid: queries, 64 threads.
template <bool Listed, typename PtrPos>
inline void dsa_allowed_rows_impl(
    threadgroup atomic_uint* bits, const device int* picks, PtrPos positions, device uint* out,
    uint listed, uint kv_len, uint words, uint query, uint lid) {
  const int last = min(positions[query], int(kv_len) - 1);
  if (!Listed) {
    for (uint w = lid; w < words; w += 64u) {
      const int in = last + 1 - int(w * 32u);
      out[query * words + w] = in >= 32 ? ~0u : in > 0 ? (1u << uint(in)) - 1u : 0u;
    }
    return;
  }
  for (uint w = lid; w < words; w += 64u) atomic_store_explicit(&bits[w], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = lid; i < listed; i += 64u) {
    const int row = picks[ulong(query) * listed + i];
    if (row >= 0 && row <= last) atomic_fetch_or_explicit(&bits[uint(row) / 32u], 1u << (uint(row) % 32u), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint w = lid; w < words; w += 64u) out[query * words + w] = atomic_load_explicit(&bits[w], memory_order_relaxed);
}

#if MTPLX_HAS_METAL4_MPP
struct DsaSharedTgStorage {
  float score[32 * 128];
  half share[32 * 128];
  float keep[32];   // what a query's sum so far is worth after a new largest score, at the end 1 / total
};

// Grid: 32 queries x heads, 128 threads. Rows in rounds of 128: each SIMD group scores 32 of them and
// adds up its 64 of the 256 output channels; for the softmax it takes eight queries.
template <typename X>
inline void dsa_shared_attend_impl(
    threadgroup DsaSharedTgStorage& tg, const device X* q, const device bfloat* kv, const device uint* allowed,
    device ushort* out, uint kv_len, uint words, float scale, uint2 tgid, uint sg, uint lane) {
  constexpr bool BF = metal::is_same_v<X, bfloat>;
  const uint first = tgid.x * 32u, head = tgid.y;
  const uint query = sg * 8u + lane / 4u, part = lane % 4u;
  typedef tensor<device X, dextents<int, 2>, tensor_inline> query_t;
  typedef tensor<device bfloat, dextents<int, 2>, tensor_inline> cache_t;
  typedef tensor<threadgroup half, extents<int, 128, 32>, tensor_inline> share_t;
  query_t queries(const_cast<device X*>(q) + (ulong(first) * 16u + head) * 256u, dextents<int, 2>(256, 32), array<int, 2>{1, 4096});
  cache_t rows(const_cast<device bfloat*>(kv), dextents<int, 2>(512, int((kv_len + 127u) / 128u * 128u)));
  share_t shares(tg.share, extents<int, 128, 32>());
  constexpr auto score_shape = mpp::tensor_ops::matmul2d_descriptor(32, 32, 256, false, true, false);
  constexpr auto sum_shape = mpp::tensor_ops::matmul2d_descriptor(32, 64, 128, false, false, false);
  mpp::tensor_ops::matmul2d<score_shape, execution_simdgroup> scorer;
  mpp::tensor_ops::matmul2d<sum_shape, execution_simdgroup> adder;
  typedef decltype(rows.template slice<256, 32>(0, 0)) key_t;
  typedef decltype(rows.template slice<64, 128>(0, 0)) value_t;
  auto y = adder.template get_destination_cooperative_tensor<share_t, value_t, float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < y.get_capacity(); ++i) y[i] = 0.f;
  float top = -INFINITY, total = 0.f;

  #pragma clang loop unroll(disable)
  for (uint at = 0; at < kv_len; at += 128u) {
    // A round none of these queries may look at: the rows after a prompt's own position.
    uint seen = 0u;
    #pragma unroll
    for (uint w = 0; w < 4u; ++w) seen |= at / 32u + w < words ? allowed[(first + lane) * words + at / 32u + w] : 0u;
    if (!simd_any(seen != 0u)) continue;
    {
      key_t keys = rows.template slice<256, 32>(0, int(at + sg * 32u));
      auto s = scorer.template get_destination_cooperative_tensor<query_t, key_t, float>();
      scorer.run(queries, keys, s);
      #pragma clang loop unroll(full)
      for (ushort i = 0; i < s.get_capacity(); ++i) {
        if (!s.is_valid_element(i)) continue;
        const auto to = s.get_multidimensional_index(i);
        tg.score[uint(to[1]) * 128u + sg * 32u + uint(to[0])] = s[i] * scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four threads a query, 32 rows each. The largest score and the total stay in their registers.
    const uint word = at / 32u + part;
    const uint may = word < words ? allowed[(first + query) * words + word] : 0u;
    const threadgroup float4* score = reinterpret_cast<const threadgroup float4*>(tg.score + query * 128u + part * 32u);
    threadgroup half4* share = reinterpret_cast<threadgroup half4*>(tg.share + query * 128u + part * 32u);
    float4 a[8];
    float4 peak4 = -INFINITY;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
      a[i] = select(float4(-INFINITY), score[i], bool4((uint4(may) >> (i * 4u + uint4(0u, 1u, 2u, 3u))) & 1u));
      peak4 = max(peak4, a[i]);
    }
    const float peak = quad_max(max(max(peak4.x, peak4.y), max(peak4.z, peak4.w)));
    const float now = max(top, peak);
    float4 step4 = 0.f;
    #pragma unroll
    for (uint i = 0; i < 8u; ++i) {
      const float4 e = now == -INFINITY ? float4(0.f) : exp(a[i] - now);
      share[i] = half4(e);
      step4 += e;
    }
    const float keep = total == 0.f ? 0.f : exp(top - now);
    total = fma(total, keep, quad_sum(step4.x + step4.y + step4.z + step4.w));
    top = now;
    if (part == 0u) tg.keep[query] = keep;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    value_t values = rows.template slice<64, 128>(int(256u + sg * 64u), int(at));
    auto add = adder.template get_destination_cooperative_tensor<share_t, value_t, float>();
    adder.run(shares, values, add);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < y.get_capacity(); ++i)
      if (y.is_valid_element(i)) y[i] = fma(y[i], tg.keep[uint(y.get_multidimensional_index(i)[1])], add[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (part == 0u) tg.keep[query] = total > 0.f ? 1.f / total : 0.f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < y.get_capacity(); ++i) {
    if (!y.is_valid_element(i)) continue;
    const auto to = y.get_multidimensional_index(i);
    const float value = y[i] * tg.keep[uint(to[1])];
    out[((ulong(first) + uint(to[1])) * 16u + head) * 256u + sg * 64u + uint(to[0])] =
        BF ? f32_to_bf16_bits(value) : as_type<ushort>(half(value));
  }
}
#endif

}  // namespace nemochonk_dsa

// --- MTPLX_STANDALONE_ENTRY_POINTS ---

kernel void nemochonk_dsa_layernorm(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint16_t* weight [[buffer(1)]],
    const device uint16_t* bias [[buffer(2)]],
    device uint16_t* out [[buffer(3)]],
    constant nemochonk_dsa::DsaLayerNormDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_mean[nemochonk_dsa::kLnNumSGs];
  threadgroup float tg_var[nemochonk_dsa::kLnNumSGs];
  nemochonk_dsa::DsaLayerNormDesc d = desc;
  nemochonk_dsa::dsa_layernorm_impl(
      tg_mean, tg_var, x_in, weight, bias, out, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_dsa_indexer_q_quant(
    const device uint16_t* q_in [[buffer(0)]],
    const device uint16_t* weights_in [[buffer(1)]],
    device uint8_t* q_fp8_out [[buffer(2)]],
    device float* weights_out [[buffer(3)]],
    constant nemochonk_dsa::DsaIndexerQQuantDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::DsaIndexerQQuantDesc d = desc;
  nemochonk_dsa::dsa_indexer_q_quant_impl(
      q_in, weights_in, q_fp8_out, weights_out, d, tgid_x, sg, lane);
}

kernel void nemochonk_dsa_indexer_k_norm_write(
    const device uint16_t* k_in [[buffer(0)]],
    const device uint16_t* ln_weight [[buffer(1)]],
    const device uint16_t* ln_bias [[buffer(2)]],
    const device int32_t* slot_mapping [[buffer(3)]],
    device uint8_t* k_idx_cache [[buffer(4)]],
    constant nemochonk_dsa::DsaIndexerKWriteDesc& desc [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::DsaIndexerKWriteDesc d = desc;
  nemochonk_dsa::dsa_indexer_k_norm_write_impl(
      k_in, ln_weight, ln_bias, slot_mapping, k_idx_cache, d, tgid_x, sg, lane);
}

kernel void nemochonk_dsa_kv_fp8_write(
    const device uint16_t* k_in [[buffer(0)]],
    const device uint16_t* v_in [[buffer(1)]],
    const device int32_t* slot_mapping [[buffer(2)]],
    device uint8_t* kv_cache [[buffer(3)]],
    constant nemochonk_dsa::DsaKvWriteDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::DsaKvWriteDesc d = desc;
  nemochonk_dsa::dsa_kv_fp8_write_impl(
      k_in, v_in, slot_mapping, kv_cache, d, tgid_x, sg, lane);
}

kernel void nemochonk_dsa_indexer_scores(
    const device uint8_t* q_fp8 [[buffer(0)]],
    const device float* weights_scaled [[buffer(1)]],
    const device uint8_t* k_idx_cache [[buffer(2)]],
    const device int32_t* q_positions [[buffer(3)]],
    device float* scores_out [[buffer(4)]],
    constant nemochonk_dsa::DsaIndexerScoresDesc& desc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::DsaIndexerScoresDesc d = desc;
  nemochonk_dsa::dsa_indexer_scores_impl<4u>(
      q_fp8, weights_scaled, k_idx_cache, q_positions, scores_out, d, tgid, sg, lane);
}

kernel void nemochonk_dsa_topk_select(
    const device float* scores [[buffer(0)]],
    const device int32_t* q_positions [[buffer(1)]],
    device int32_t* topk_indices [[buffer(2)]],
    constant nemochonk_dsa::DsaTopkDesc& desc [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_dsa::DsaTopkTgStorage tg;
  nemochonk_dsa::DsaTopkDesc d = desc;
  nemochonk_dsa::dsa_topk_select_impl(
      tg, scores, q_positions, topk_indices, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_dsa_topk_bracket(
    const device float* scores [[buffer(0)]],
    const device int32_t* q_positions [[buffer(1)]],
    device uint32_t* bracket [[buffer(2)]],
    constant nemochonk_dsa::DsaTopkDesc& desc [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_dsa::DsaTopkBracketTgStorage tg;
  nemochonk_dsa::DsaTopkDesc d = desc;
  nemochonk_dsa::dsa_topk_bracket_impl(
      tg, scores, q_positions, bracket, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_dsa_topk_collect(
    const device float* scores [[buffer(0)]],
    const device int32_t* q_positions [[buffer(1)]],
    const device uint32_t* bracket [[buffer(2)]],
    device uint32_t* tally [[buffer(3)]],
    device uint32_t* listed [[buffer(4)]],
    constant nemochonk_dsa::DsaTopkDesc& desc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::DsaTopkDesc d = desc;
  nemochonk_dsa::dsa_topk_collect_impl(
      scores, q_positions, bracket, tally, listed, d, tgid, lane);
}

kernel void nemochonk_dsa_topk_cut(
    const device float* scores [[buffer(0)]],
    const device int32_t* q_positions [[buffer(1)]],
    const device uint32_t* bracket [[buffer(2)]],
    const device uint32_t* tally [[buffer(3)]],
    const device uint32_t* listed [[buffer(4)]],
    device uint32_t* cuts [[buffer(5)]],
    device uint32_t* slots [[buffer(6)]],
    constant nemochonk_dsa::DsaTopkDesc& desc [[buffer(7)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_dsa::DsaTopkCutTgStorage tg;
  nemochonk_dsa::DsaTopkDesc d = desc;
  nemochonk_dsa::dsa_topk_cut_impl(
      tg, scores, q_positions, bracket, tally, listed, cuts, slots, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_dsa_topk_place(
    const device float* scores [[buffer(0)]],
    const device int32_t* q_positions [[buffer(1)]],
    const device uint32_t* cuts [[buffer(2)]],
    const device uint32_t* slots [[buffer(3)]],
    device int32_t* topk_indices [[buffer(4)]],
    constant nemochonk_dsa::DsaTopkDesc& desc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::DsaTopkDesc d = desc;
  nemochonk_dsa::dsa_topk_place_impl(
      scores, q_positions, cuts, slots, topk_indices, d, tgid, lane);
}

kernel void nemochonk_dsa_sparse_mqa_decode(
    const device uint16_t* q_in [[buffer(0)]],
    const device uint8_t* kv_fp8_cache [[buffer(1)]],
    const device uint16_t* kv_f16_cache [[buffer(2)]],
    const device int32_t* topk_indices [[buffer(3)]],
    const device int32_t* q_positions [[buffer(4)]],
    device uint16_t* out_direct [[buffer(5)]],
    device float* partial_out [[buffer(6)]],
    device float* partial_lse [[buffer(7)]],
    constant nemochonk_dsa::DsaMqaDecodeDesc& desc [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_dsa::DsaMqaDecodeTgStorage tg;
  nemochonk_dsa::DsaMqaDecodeDesc d = desc;
  nemochonk_dsa::dsa_sparse_mqa_decode_impl(
      tg, q_in, kv_fp8_cache, kv_f16_cache, topk_indices, q_positions,
      out_direct, partial_out, partial_lse, d, tgid, lid, sg, lane);
}

kernel void nemochonk_dsa_mqa_split_reduce(
    const device float* partial_out [[buffer(0)]],
    const device float* partial_lse [[buffer(1)]],
    device uint16_t* out [[buffer(2)]],
    constant nemochonk_dsa::DsaMqaSplitReduceDesc& desc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::DsaMqaSplitReduceDesc d = desc;
  nemochonk_dsa::dsa_mqa_split_reduce_impl(
      partial_out, partial_lse, out, d, tgid, sg, lane);
}

kernel void nemochonk_dsa_sparse_mqa_prefill(
    const device uint16_t* q_in [[buffer(0)]],
    const device uint8_t* kv_fp8_cache [[buffer(1)]],
    const device uint16_t* kv_f16_cache [[buffer(2)]],
    const device int32_t* topk_indices [[buffer(3)]],
    const device int32_t* q_positions [[buffer(4)]],
    device uint16_t* out [[buffer(5)]],
    constant nemochonk_dsa::DsaMqaPrefillDesc& desc [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_dsa::DsaMqaPrefillTgStorage tg;
  nemochonk_dsa::DsaMqaPrefillDesc d = desc;
  nemochonk_dsa::dsa_sparse_mqa_prefill_impl(
      tg, q_in, kv_fp8_cache, kv_f16_cache, topk_indices, q_positions, out,
      d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_dsa_unpack_rows(
    const device uchar* cache [[buffer(0)]],
    device ushort* out [[buffer(1)]],
    constant uint& kv_len [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_dsa::dsa_unpack_rows_impl(cache, out, kv_len, row, lane);
}

kernel void nemochonk_dsa_allowed_rows(
    const device int* picks [[buffer(0)]],
    const device int* positions [[buffer(1)]],
    device uint* out [[buffer(2)]],
    constant uint3& size [[buffer(3)]],
    uint query [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint bits[256];
  if (size.x) {
    nemochonk_dsa::dsa_allowed_rows_impl<true>(bits, picks, positions, out, size.x, size.y, size.z, query, lid);
  } else {
    nemochonk_dsa::dsa_allowed_rows_impl<false>(bits, picks, positions, out, size.x, size.y, size.z, query, lid);
  }
}

#if MTPLX_HAS_METAL4_MPP
template <typename X>
kernel void nemochonk_dsa_shared_attend(
    const device X* q [[buffer(0)]],
    const device bfloat* kv [[buffer(1)]],
    const device uint* allowed [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant uint2& size [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_dsa::DsaSharedTgStorage tg;
  nemochonk_dsa::dsa_shared_attend_impl(tg, q, kv, allowed, out, size.x, size.y, scale, tgid, sg, lane);
}
#define NC_SHARED_ATTEND(name, X) \
  template [[host_name(name)]] kernel void nemochonk_dsa_shared_attend<X>( \
      const device X*, const device bfloat*, const device uint*, device ushort*, constant uint2&, \
      constant float&, uint2, uint, uint);
NC_SHARED_ATTEND("nemochonk_dsa_shared_attend_bf16", bfloat)
NC_SHARED_ATTEND("nemochonk_dsa_shared_attend_fp16", half)
#undef NC_SHARED_ATTEND
#endif
