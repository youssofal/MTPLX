// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Pure-Metal Kernel Family: Native MXFP4 Latent MoE (512E top-10, 768->4096->768)
//
// Exact published MXFP4 format (OCP E2M1 + UE8M0 scales, group_size=32):
//   - w_packed : [E, N, K / 2] uint8  (low nibble = even col, high nibble = odd col)
//   - w_scales : [E, N, K / 32] uint8 (UE8M0 exponent, scale = 2^(e - 127), e=0 -> 2^-127, e=255 -> NaN)
//
// Kernels:
//   1. nemochonk_moe_router_topk          : NORMALIZED_SIGMOID + score/logit bias top-k.
//   2. nemochonk_moe_build_paired_worklist: Zero-sync, atomic-free expert dedup across 1..8 rows.
//   3. nemochonk_moe_mxfp4_up_act_paired  : Fused mxUp + tanh-clamped ReLU^2 + vectorized e2m1
//                                           unpack sharing W1 loads across 1..4 verify rows.
//   4. nemochonk_moe_mxfp4_down_paired    : Fused mxDown + vectorized e2m1 unpack sharing W2
//                                           loads across 1..4 verify rows.
//   5. nemochonk_moe_weighted_sum_rmsnorm : Fused router-weighted aggregation + post-aggregation
//                                           learned latent RMSNorm (768).
//   6. nemochonk_moe_mxfp4_panel          : Dual-path CSR-bucketed MXFP4 panel kernel:
//                                             * M5 NAX / Metal 4.0 MPP (half x half -> float)
//                                             * M1-M4 Portable SIMD (simdgroup_half8x8 -> float)
//                                           <= 18 KiB TG memory, 128 threads (M1 704-thread safe),
//                                           arbitrary runtime E and top_k (zero `pick >> 3`).
//   7. nemochonk_moe_csr_offsets          : Atomic-free GPU CSR offsets for sorted expert picks.
//
// Portability: compiles cleanly under -std=macos-metal2.3, metal3.1, and metal4.0
// with -Wall -Werror, zero global atomics, <= 256 threads/TG, <= 18 KiB TG memory.

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace nemochonk_moe {

constant constexpr uint32_t kMaxPairRows = 4u;
constant constexpr uint32_t kMaxWorklistPicks = 320u;
constant constexpr uint32_t kPanelBM = 32u;
constant constexpr uint32_t kPanelBN = 64u;
constant constexpr uint32_t kPanelBK = 32u;   // Exactly 1 MXFP4 scale group!
#if !MTPLX_HAS_METAL4_MPP
constant constexpr uint32_t kPanelNumSGs = 4u;
#endif
constant constexpr uint32_t kNormThreads = 256u;
constant constexpr uint32_t kNormNumSGs = 8u;

// Exact OCP MXFP4 E2M1 & UE8M0 bitwise decoders (zero LUTs, zero bank conflicts).
// Every E2M1 value is an exact half-integer in [-6.0, +6.0] (bit-exact in half & float).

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

inline float e8m0_to_f32(uint8_t e) {
  const uint32_t bits = (e == 255u) ? 0x7FC00000u
                      : ((e == 0u) ? 0x00400000u : (uint32_t(e) << 23));
  return as_type<float>(bits);
}

// Pure-register SIMD-parallel bitwise E2M1 unpack: 4 nibbles (uint16_t) -> half4.
// Maps (s:1, e:2, m:1) into IEEE half bit pattern ((s << 15) | (em << 9)) * 2^14:
//   0->0.0, 1->0.5 (exact subnormal 2^-15 * 2^14), 2->1.0, 3->1.5, 4->2.0, 5->3.0,
//   6->4.0, 7->6.0, with exact negative mirror for s=1. Zero LUTs, zero branches.
inline half4 unpack_e2m1_u16_half4(uint16_t w16) {
  const ushort4 nib = ushort4(
      w16,
      uint16_t(w16 >> 4),
      uint16_t(w16 >> 8),
      uint16_t(w16 >> 12));
  const ushort4 hbits = ((nib & ushort4(uint16_t(8u))) << 12) |
                        ((nib & ushort4(uint16_t(7u))) << 9);
  return as_type<half4>(hbits) * half(16384.0f);
}

// Vectorized 32-bit word -> 8 exact E2M1 FP32 weights (low nibble = even col, high = odd).
inline void unpack_e2m1_u32_f32(
    uint32_t word,
    thread float4& w_lo,
    thread float4& w_hi) {
  w_lo = float4(unpack_e2m1_u16_half4(uint16_t(word)));
  w_hi = float4(unpack_e2m1_u16_half4(uint16_t(word >> 16)));
}

// Decode 128-bit coalesced load of 8 BF16/FP16 activations -> two float4 vectors (zero branches).
template <bool IsBf16>
struct NcLoadX8;

template <>
struct NcLoadX8<true> {
  static inline void decode(uint4 raw, thread float4& x_lo, thread float4& x_hi) {
    x_lo = as_type<float4>(uint4(
        raw.x << 16, raw.x & 0xFFFF0000u,
        raw.y << 16, raw.y & 0xFFFF0000u));
    x_hi = as_type<float4>(uint4(
        raw.z << 16, raw.z & 0xFFFF0000u,
        raw.w << 16, raw.w & 0xFFFF0000u));
  }
};

template <>
struct NcLoadX8<false> {
  static inline void decode(uint4 raw, thread float4& x_lo, thread float4& x_hi) {
    x_lo = float4(as_type<half4>(raw.xy));
    x_hi = float4(as_type<half4>(raw.zw));
  }
};

// Exact Mistral tanh-clamped squared ReLU with IEEE NaN propagation.
inline float clamped_relu2(
    float x,
    float clamp_scale,
    float inv_clamp_scale,
    bool round_clamped_io,
    bool is_bf16) {
  if (is_nan_f32(x)) {
    return x;
  }
  if (x <= 0.0f) {
    return 0.0f;
  }
  float c = clamp_scale * tanh(x * inv_clamp_scale);
  if (round_clamped_io) {
    c = nc_round_io(c, is_bf16);
  }
  const float r = (c > 0.0f) ? c : 0.0f;
  return r * r;
}

// Round the producer result before the signed transform, as on a stored tensor.
inline float nc_signed_h32(float x, float sign, uint lane, bool bf) {
  float value = nc_round_io(x, bf) * sign;
  #pragma unroll
  for (uint bit = 1; bit < 32; bit <<= 1) {
    const float other = simd_shuffle_xor(value, bit);
    value = (lane & bit) ? other - value : value + other;
  }
  return (value * 0.17677669529663687f) * sign;
}

// Descriptor structs
struct MoeRouterDesc {
  uint32_t T;
  uint32_t E;
  uint32_t top_k;
  uint32_t has_bias;
  uint32_t bias_in_logit_space;  // 0: score + bias (Mistral default); 1: logit + bias
  uint32_t routed_scale_bits;    // float bits (3.16)
  uint32_t _pad0;
  uint32_t _pad1;
};

struct MoeWorklistDesc {
  uint32_t T;
  uint32_t top_k;
  uint32_t max_items;            // T * top_k
  uint32_t _pad0;
};

struct MoePairedDesc {
  uint32_t num_rows;             // T
  uint32_t num_experts;          // E
  uint32_t top_k;                // 10
  uint32_t max_work_items;       // T * top_k
  uint32_t K;                    // 768 (up) or 4096 (down)
  uint32_t N;                    // 4096 (up) or 768 (down)
  uint32_t flags;                // bit 0: clamped_relu2; bit 1: round_clamped_io; bit 2: apply_router_w
  uint32_t clamp_scale_bits;     // float bits (16.0)
  uint32_t inv_clamp_scale_bits; // float bits (1/16.0)
  uint32_t io_is_bf16;
  uint32_t _pad0;
  uint32_t _pad1;
};

struct MoeSumNormDesc {
  uint32_t T;
  uint32_t top_k;
  uint32_t D;                    // 768
  uint32_t eps_bits;             // float bits (1e-5)
  uint32_t io_is_bf16;
  uint32_t _pad0;
};

struct MoePanelDesc {
  uint32_t num_rows;             // T
  uint32_t num_experts;          // E
  uint32_t top_k;                // arbitrary runtime top_k
  uint32_t K;                    // multiple of 32
  uint32_t N;
  uint32_t flags;                // bit 0: clamped_relu2; bit 1: x_per_pick; bit 2: apply_router_w; bit 3: round_clamped_io
  uint32_t clamp_scale_bits;
  uint32_t inv_clamp_scale_bits;
  uint32_t io_is_bf16;
  uint32_t max_tiles;            // compact active tile worklist capacity
};

struct Mxfp8ActRoundDesc {
  uint32_t num_groups;           // total_elems / group_size
  uint32_t group_size;           // multiple of 32 (32 for OCP MXFP8)
  uint32_t io_is_bf16;
  uint32_t _pad0;
};

struct ClampedRelu2Desc {
  uint32_t total_elems;
  uint32_t clamp_scale_bits;
  uint32_t inv_clamp_scale_bits;
  uint32_t flags;                // bit 0: round_clamped_io; bit 1: io_is_bf16
};

// Threadgroup storage for router top-k (4.2 KiB <= 18 KiB).
struct MoeRouterTgStorage {
  float keys[1024u];             // Supports E up to 1024 in TG SRAM (Nano E = 512)
  float scores[1024u];
  float sg_val[4u];
  int32_t sg_idx[4u];
  int32_t sel_ids[32u];
  float sel_scores[32u];
};                               // Total = 8,480 B (8.28 KiB <= 18 KiB)

// Threadgroup storage for atomic-free paired-expert worklist builder.
struct MoeWorklistTgStorage {
  int32_t ids[kMaxWorklistPicks];
  uint32_t leaders[kMaxWorklistPicks / 32u];
};

// Threadgroup storage for MXFP4 grouped panel (M5 NAX MPP & M1-M4 Portable SIMD).
#if MTPLX_HAS_METAL4_MPP
struct MoeMxfp4PanelTgStorage {
  half x[kPanelBM * kPanelBK];        // 2,048 B (row-normalized X tile)
  half w[kPanelBN * kPanelBK];        // 4,096 B (exact E2M1 nibbles in [-6, 6])
  float x_scale[kPanelBM];            //   128 B
  float w_scale[kPanelBN];            //   256 B
};                                    // Total = 6,528 B (6.375 KiB <= 18 KiB)
#else
struct MoeMxfp4PanelTgStorage {
  half x[kPanelBM * kPanelBK];        // 2,048 B
  half w[kPanelBN * kPanelBK];        // 4,096 B
  float c8x8[kPanelNumSGs * 64u];     // 1,024 B (per-SG 8x8 FP32 staging)
  float x_scale[kPanelBM];            //   128 B
  float w_scale[kPanelBN];            //   256 B
};                                    // Total = 7,552 B (7.375 KiB <= 18 KiB)
#endif

static_assert(sizeof(MoeMxfp4PanelTgStorage) <= kMoePanelMaxTgBytes,
              "MoeMxfp4PanelTgStorage exceeded 18 KiB ceiling");

// ---------------------------------------------------------------------------
// Impl 1: NORMALIZED_SIGMOID Router + Score-Space Load-Balancing Bias Top-K
// Grid: T x 1 x 1, TG: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
template <typename PtrBias>
inline float2 nc_router_candidate(float logit, PtrBias bias, uint e,
                                  thread const MoeRouterDesc& desc) {
  const float score = 1.0f / (1.0f + exp(-logit));
  float key = score;
  if (desc.has_bias) {
    key = (desc.bias_in_logit_space ? logit : score) + float(bias[e]);
  }
  return float2(key, score);
}

template <typename PtrLogit, typename PtrBias>
inline void moe_router_topk_impl(
    threadgroup MoeRouterTgStorage& tg,
    PtrLogit router_logits,
    PtrBias router_biases,
    device int32_t* topk_ids,
    device float* topk_weights,
    thread const MoeRouterDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t t = tgid_x;
  if (t >= desc.T || desc.E == 0u || desc.E > 1024u || desc.top_k == 0u || desc.top_k > 32u) {
    return;
  }
  const float routed_scale = as_type<float>(desc.routed_scale_bits);
  const uint64_t row_off = uint64_t(t) * uint64_t(desc.E);

  for (uint32_t e = lid; e < desc.E; e += 128u) {
    const float logit = float(router_logits[row_off + uint64_t(e)]);
    const float2 candidate = nc_router_candidate(logit, router_biases, e, desc);
    tg.scores[e] = candidate.y;
    tg.keys[e] = candidate.x;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Iterative exact argmax over E <= 1024 (10 iterations for top_k=10, zero atomics).
  for (uint32_t k = 0u; k < desc.top_k; ++k) {
    float best_val = -INFINITY;
    int32_t best_idx = -1;
    for (uint32_t e = lid; e < desc.E; e += 128u) {
      const float v = tg.keys[e];
      if (v > best_val || (v == best_val && best_idx >= 0 && int32_t(e) < best_idx)) {
        best_val = v;
        best_idx = int32_t(e);
      }
    }
    // Simdgroup argmax reduction (smallest index breaks ties deterministically).
    #pragma unroll
    for (ushort offset = 16u; offset > 0u; offset >>= 1) {
      const float ov = simd_shuffle_down(best_val, offset);
      const int32_t oi = simd_shuffle_down(best_idx, offset);
      if (ov > best_val || (ov == best_val && oi >= 0 && (best_idx < 0 || oi < best_idx))) {
        best_val = ov;
        best_idx = oi;
      }
    }
    if (lane == 0u) {
      tg.sg_val[sg] = best_val;
      tg.sg_idx[sg] = best_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lid == 0u) {
      float g_val = tg.sg_val[0];
      int32_t g_idx = tg.sg_idx[0];
      for (uint32_t s = 1u; s < 4u; ++s) {
        const float sv = tg.sg_val[s];
        const int32_t si = tg.sg_idx[s];
        if (sv > g_val || (sv == g_val && si >= 0 && (g_idx < 0 || si < g_idx))) {
          g_val = sv;
          g_idx = si;
        }
      }
      tg.sel_ids[k] = g_idx;
      tg.sel_scores[k] = (g_idx >= 0) ? tg.scores[uint32_t(g_idx)] : 0.0f;
      if (g_idx >= 0) {
        tg.keys[uint32_t(g_idx)] = -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Normalize selected UNBIASED sigmoid scores and multiply by routed_scale (3.16).
  if (lid < desc.top_k) {
    float denom = 0.0f;
    for (uint32_t k = 0u; k < desc.top_k; ++k) {
      denom += tg.sel_scores[k];
    }
    const float inv_denom = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
    const uint64_t dst = uint64_t(t) * uint64_t(desc.top_k) + uint64_t(lid);
    topk_ids[dst] = tg.sel_ids[lid];
    topk_weights[dst] = tg.sel_scores[lid] * inv_denom;
  }
}

// ---------------------------------------------------------------------------
// Impl 2: Occurrences 1, 5, 9, ... of each expert start a job. Compact the
// leaders in pick order so both projections see the same dense prefix.
// One TG. The fused router already has the picks in shared memory.
template <bool Routed = false, typename PtrIds>
inline __attribute__((always_inline)) void moe_build_paired_worklist_impl(
    threadgroup MoeWorklistTgStorage& tg,
    PtrIds topk_ids,
    device int32_t* work_expert_id,
    device uint32_t* work_count,
    device int32_t* work_rows,
    device int32_t* work_picks,
    thread const MoeWorklistDesc& desc,
    uint sg,
    uint lane) {
  const uint P = min(desc.T * desc.top_k, kMaxWorklistPicks);
  const uint chunks = (P + 31u) / 32u;
  const uint tid = sg * 32u + lane;
  const uint groups = Routed ? desc.T : 4u;
  if (!Routed) {
    for (uint p = tid; p < P; p += 128u) {
      tg.ids[p] = int(topk_ids[p]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint bit = 1u << lane;
  for (uint c = sg; c < chunks; c += groups) {
    const uint p = c * 32u + lane;
    const int eid = p < P ? tg.ids[p] : -1;
    uint rank = 0u;
    for (uint q = 0u; q < min(p, P); ++q) {
      rank += uint(tg.ids[q] == eid);
    }
    const bool leader = eid >= 0 && rank % kMaxPairRows == 0u;
    const uint mask = simd_sum(leader ? bit : 0u);
    if (lane == 0u) tg.leaders[c] = mask;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint size = lane < chunks ? popcount(tg.leaders[lane]) : 0u;
  const uint base = simd_prefix_exclusive_sum(size);
  const uint total = simd_sum(size);
  for (uint c = sg; c < chunks; c += groups) {
    const uint mask = tg.leaders[c];
    const uint dst = simd_shuffle(base, ushort(c)) + popcount(mask & (bit - 1u));
    if ((mask & bit) == 0u || dst >= desc.max_items) continue;

    const uint p = c * 32u + lane;
    const int eid = tg.ids[p];
    uint count = 1u;
    uint4 picks = uint4(p, 0u, 0u, 0u);
    for (uint q = p + 1u; q < P && count < kMaxPairRows; ++q) {
      if (tg.ids[q] == eid) picks[count++] = q;
    }
    work_expert_id[dst] = eid;
    work_count[dst] = count;
    const uint4 rows = picks / desc.top_k;
    #pragma unroll
    for (uint i = 0u; i < kMaxPairRows; ++i) {
      work_rows[dst * kMaxPairRows + i] = int(rows[i]);
      work_picks[dst * kMaxPairRows + i] = int(picks[i]);
    }
  }
  for (uint dst = total + tid; dst < desc.max_items; dst += groups * 32u) {
    work_expert_id[dst] = -1;
    work_count[dst] = 0u;
    #pragma unroll
    for (uint i = 0u; i < kMaxPairRows; ++i) {
      work_rows[dst * kMaxPairRows + i] = 0;
      work_picks[dst * kMaxPairRows + i] = 0;
    }
  }
}

// Two or three verify rows fit in one SIMD group. One lane per pick, one
// bit per equal ID. Since each row picks an expert at most once, the mask
// contains at most three picks and always fits a single four-slot job.
inline void moe_compact_router_picks(
    threadgroup MoeWorklistTgStorage& tg, uint n,
    device int* experts, device uint* counts, device int* rows, device int* picks,
    uint sg, uint lane) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  const int expert = lane < n ? tg.ids[lane] : -1;
  uint mask = 0u;
  #pragma unroll
  for (ushort i = 0; i < 30; ++i) {
    mask |= expert == simd_shuffle(expert, i) ? 1u << i : 0u;
  }
  const uint leader = uint(expert >= 0 && ctz(mask) == lane);
  const uint dst = simd_prefix_exclusive_sum(leader);
  const uint total = simd_sum(leader);
  if (leader) {
    uint rest = mask & (mask - 1u);
    const uint second = rest ? ctz(rest) : 0u;
    rest &= rest - 1u;
    const uint4 group = uint4(lane, second, rest ? ctz(rest) : 0u, 0u);
    experts[dst] = expert;
    counts[dst] = popcount(mask);
    reinterpret_cast<device int4*>(rows)[dst] = int4(group / 10u);
    reinterpret_cast<device int4*>(picks)[dst] = int4(group);
  }
  if (lane >= total && lane < n) {
    experts[lane] = -1;
    counts[lane] = 0u;
    reinterpret_cast<device int4*>(rows)[lane] = int4(0);
    reinterpret_cast<device int4*>(picks)[lane] = int4(0);
  }
}

// Nano verify: one SIMD group per row. Reduce keys only, then fetch the
// unbiased scores of the ten winners together. Keep rank-order summation.
template <typename PtrLogit, typename PtrBias>
inline void moe_route_paired_impl(
    threadgroup MoeWorklistTgStorage& tg, PtrLogit logits, PtrBias bias,
    device int* topk_ids, device float* topk_weights,
    device int* work_expert_id, device uint* work_count,
    device int* work_rows, device int* work_picks,
    thread const MoeRouterDesc& desc, uint sg, uint lane) {
  float keys[16];
  #pragma unroll
  for (uint j = 0; j < 16; ++j) {
    const uint e = j * 32u + lane;
    keys[j] = nc_router_candidate(float(logits[sg * 512u + e]), bias, e, desc).x;
  }
  uint id = 512u;
  for (uint k = 0; k < desc.top_k; ++k) {
    float4 best = float4(-INFINITY);
    #pragma unroll
    for (uint j = 0; j < 16; j += 4) {
      best = max(best, float4(keys[j], keys[j + 1], keys[j + 2], keys[j + 3]));
    }
    const float peak = simd_max(max(max(best.x, best.y), max(best.z, best.w)));
    // ctz picks the first matching stripe. simd_min breaks cross-lane
    // ties by full expert ID, without stealing any bits from the key.
    uint hits = 1u << 16;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
      hits |= keys[j] == peak ? 1u << j : 0u;
    }
    const uint winner = simd_min(ctz(hits) * 32u + lane);
    if (lane == k && peak > -INFINITY) id = winner;
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
      if (winner == j * 32u + lane) keys[j] = -INFINITY;
    }
  }
  const uint dst = sg * desc.top_k + lane;
  const float selected = id < 512u
      ? nc_router_candidate(float(logits[sg * 512u + id]), bias, id, desc).y : 0.0f;
  float denom = 0.0f;
  for (uint k = 0; k < desc.top_k; ++k) {
    denom += simd_shuffle(selected, ushort(k));
  }
  if (lane < desc.top_k) {
    tg.ids[dst] = id < 512u ? int(id) : -1;
    topk_ids[dst] = tg.ids[dst];
    const float scale = as_type<float>(desc.routed_scale_bits);
    topk_weights[dst] = selected * (denom > 0.0f ? scale / denom : 0.0f);
  }
  if (desc.T <= 3u) {
    moe_compact_router_picks(tg, desc.T * 10u, work_expert_id, work_count,
                             work_rows, work_picks, sg, lane);
    return;
  }
  const MoeWorklistDesc work = {desc.T, desc.top_k, desc.T * desc.top_k, 0u};
  moe_build_paired_worklist_impl<true>(
      tg, topk_ids, work_expert_id, work_count, work_rows, work_picks, work, sg, lane);
}

// Impl 3 & 4 Shared Core: High-Occupancy Zero-Alloca Paired MXFP4 Sub-Warp GEMV
// 8-lane sub-warps (4 output rows/SG = 16 output rows/TG, 0 B TG SRAM, 0 barriers):
//   - Each lane loads 1 full MXFP4 group (uint4 = 16 B = 32 weights) -> 128 B
//     full cache line per sub-warp, 512 B concurrent MLP per SG!
//   - Scalar-unrolled NR = 1..4 & template IsBf16 -> ZERO stack allocas in AIR,
//     pure register accumulators (~28-40 regs/thread, max occupancy M1-M5!).
//   - Bitwise E2M1 unpack + 128-bit coalesced x/h loads + exact FP32 accumulation.
// ---------------------------------------------------------------------------
inline float nc_subwarp8_sum(float v) {
  v += simd_shuffle_down(v, 4u);
  v += simd_shuffle_down(v, 2u);
  v += simd_shuffle_down(v, 1u);
  return v;
}

template <bool IsBf16>
inline void nc_paired_dot_word_1(
    uint32_t word,
    const device uint4* x_u128,
    uint64_t x0,
    thread float& g0) {
  float4 w_lo, w_hi, a_lo, a_hi;
  unpack_e2m1_u32_f32(word, w_lo, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x0], a_lo, a_hi);
  g0 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
}

template <bool IsBf16>
inline void nc_paired_dot_word_2(
    uint32_t word,
    const device uint4* x_u128,
    uint64_t x0, uint64_t x1,
    thread float& g0, thread float& g1) {
  float4 w_lo, w_hi, a_lo, a_hi;
  unpack_e2m1_u32_f32(word, w_lo, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x0], a_lo, a_hi);
  g0 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x1], a_lo, a_hi);
  g1 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
}

template <bool IsBf16>
inline void nc_paired_dot_word_3(
    uint32_t word,
    const device uint4* x_u128,
    uint64_t x0, uint64_t x1, uint64_t x2,
    thread float& g0, thread float& g1, thread float& g2) {
  float4 w_lo, w_hi, a_lo, a_hi;
  unpack_e2m1_u32_f32(word, w_lo, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x0], a_lo, a_hi);
  g0 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x1], a_lo, a_hi);
  g1 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x2], a_lo, a_hi);
  g2 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
}

template <bool IsBf16>
inline void nc_paired_dot_word_4(
    uint32_t word,
    const device uint4* x_u128,
    uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3,
    thread float& g0, thread float& g1, thread float& g2, thread float& g3) {
  float4 w_lo, w_hi, a_lo, a_hi;
  unpack_e2m1_u32_f32(word, w_lo, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x0], a_lo, a_hi);
  g0 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x1], a_lo, a_hi);
  g1 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x2], a_lo, a_hi);
  g2 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
  NcLoadX8<IsBf16>::decode(x_u128[x3], a_lo, a_hi);
  g3 += dot(a_lo, w_lo) + dot(a_hi, w_hi);
}

template <bool IsBf16, bool IsDown, typename PtrSc, typename PtrRW>
inline void nc_paired_store_one(
    device uint16_t* out,
    PtrRW router_weights,
    uint32_t pick,
    uint32_t out_n,
    float val,
    bool row_valid,
    uint32_t k_lane,
    thread const MoePairedDesc& desc) {
  val = nc_subwarp8_sum(val);
  if (row_valid && k_lane == 0u) {
    if (IsDown) {
      if ((desc.flags & 4u) != 0u) {
        val *= router_weights[pick];
      }
    } else {
      if ((desc.flags & 1u) != 0u) {
        val = clamped_relu2(
            val,
            as_type<float>(desc.clamp_scale_bits),
            as_type<float>(desc.inv_clamp_scale_bits),
            (desc.flags & 2u) != 0u,
            IsBf16);
      }
    }
    nc_store16(out, uint64_t(pick) * uint64_t(desc.N) + uint64_t(out_n), val, IsBf16);
  }
}

template <bool IsBf16, bool IsDown, typename PtrSc, typename PtrRW,
          typename PtrSrcRows, typename PtrWPicks>
inline void moe_mxfp4_paired_dispatch(
    const device uint4* x_u128,
    const device uint4* w_u128,
    PtrSc w_scales,
    PtrRW router_weights,
    PtrSrcRows src_rows,
    PtrWPicks work_picks,
    device uint16_t* out,
    thread const MoePairedDesc& desc,
    uint32_t work_idx,
    uint32_t eid,
    uint32_t n_rows,
    uint32_t out_n,
    uint32_t k_lane) {
  const bool row_valid = (out_n < desc.N);
  const uint32_t num_groups = desc.K >> 5;  // K / 32 MXFP4 scale groups (= K / 8 / 4 uint4s!)
  const uint64_t x_row_u128_stride = uint64_t(desc.K >> 3);  // K / 8 uint4s (8 x u16 per uint4)
  const uint64_t w_row_grp_base =
      (uint64_t(eid) * uint64_t(desc.N) + uint64_t(out_n)) * uint64_t(num_groups);
  const uint32_t wbase = work_idx * kMaxPairRows;

  if (n_rows == 1u) {
    const uint64_t x0 = uint64_t(uint32_t(src_rows[wbase + 0u])) * x_row_u128_stride;
    const uint32_t p0 = uint32_t(work_picks[wbase + 0u]);
    float acc0 = 0.0f;
    if (row_valid) {
      for (uint32_t g = k_lane; g < num_groups; g += 8u) {
        const uint4 w_grp = w_u128[w_row_grp_base + uint64_t(g)];
        const float sc = e8m0_to_f32(w_scales[w_row_grp_base + uint64_t(g)]);
        const uint64_t gx = uint64_t(g << 2);
        float g0 = 0.0f;
        nc_paired_dot_word_1<IsBf16>(w_grp.x, x_u128, x0 + gx + 0u, g0);
        nc_paired_dot_word_1<IsBf16>(w_grp.y, x_u128, x0 + gx + 1u, g0);
        nc_paired_dot_word_1<IsBf16>(w_grp.z, x_u128, x0 + gx + 2u, g0);
        nc_paired_dot_word_1<IsBf16>(w_grp.w, x_u128, x0 + gx + 3u, g0);
        acc0 = fma(sc, g0, acc0);
      }
    }
    nc_paired_store_one<IsBf16, IsDown, PtrSc>(
        out, router_weights, p0, out_n, acc0, row_valid, k_lane, desc);
    return;
  }

  if (n_rows == 2u) {
    const uint64_t x0 = uint64_t(uint32_t(src_rows[wbase + 0u])) * x_row_u128_stride;
    const uint64_t x1 = uint64_t(uint32_t(src_rows[wbase + 1u])) * x_row_u128_stride;
    const uint32_t p0 = uint32_t(work_picks[wbase + 0u]);
    const uint32_t p1 = uint32_t(work_picks[wbase + 1u]);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (row_valid) {
      for (uint32_t g = k_lane; g < num_groups; g += 8u) {
        const uint4 w_grp = w_u128[w_row_grp_base + uint64_t(g)];
        const float sc = e8m0_to_f32(w_scales[w_row_grp_base + uint64_t(g)]);
        const uint64_t gx = uint64_t(g << 2);
        float g0 = 0.0f, g1 = 0.0f;
        nc_paired_dot_word_2<IsBf16>(w_grp.x, x_u128, x0 + gx + 0u, x1 + gx + 0u, g0, g1);
        nc_paired_dot_word_2<IsBf16>(w_grp.y, x_u128, x0 + gx + 1u, x1 + gx + 1u, g0, g1);
        nc_paired_dot_word_2<IsBf16>(w_grp.z, x_u128, x0 + gx + 2u, x1 + gx + 2u, g0, g1);
        nc_paired_dot_word_2<IsBf16>(w_grp.w, x_u128, x0 + gx + 3u, x1 + gx + 3u, g0, g1);
        acc0 = fma(sc, g0, acc0);
        acc1 = fma(sc, g1, acc1);
      }
    }
    nc_paired_store_one<IsBf16, IsDown, PtrSc>(
        out, router_weights, p0, out_n, acc0, row_valid, k_lane, desc);
    nc_paired_store_one<IsBf16, IsDown, PtrSc>(
        out, router_weights, p1, out_n, acc1, row_valid, k_lane, desc);
    return;
  }

  if (n_rows == 3u) {
    const uint64_t x0 = uint64_t(uint32_t(src_rows[wbase + 0u])) * x_row_u128_stride;
    const uint64_t x1 = uint64_t(uint32_t(src_rows[wbase + 1u])) * x_row_u128_stride;
    const uint64_t x2 = uint64_t(uint32_t(src_rows[wbase + 2u])) * x_row_u128_stride;
    const uint32_t p0 = uint32_t(work_picks[wbase + 0u]);
    const uint32_t p1 = uint32_t(work_picks[wbase + 1u]);
    const uint32_t p2 = uint32_t(work_picks[wbase + 2u]);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (row_valid) {
      for (uint32_t g = k_lane; g < num_groups; g += 8u) {
        const uint4 w_grp = w_u128[w_row_grp_base + uint64_t(g)];
        const float sc = e8m0_to_f32(w_scales[w_row_grp_base + uint64_t(g)]);
        const uint64_t gx = uint64_t(g << 2);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
        nc_paired_dot_word_3<IsBf16>(w_grp.x, x_u128, x0 + gx + 0u, x1 + gx + 0u, x2 + gx + 0u, g0, g1, g2);
        nc_paired_dot_word_3<IsBf16>(w_grp.y, x_u128, x0 + gx + 1u, x1 + gx + 1u, x2 + gx + 1u, g0, g1, g2);
        nc_paired_dot_word_3<IsBf16>(w_grp.z, x_u128, x0 + gx + 2u, x1 + gx + 2u, x2 + gx + 2u, g0, g1, g2);
        nc_paired_dot_word_3<IsBf16>(w_grp.w, x_u128, x0 + gx + 3u, x1 + gx + 3u, x2 + gx + 3u, g0, g1, g2);
        acc0 = fma(sc, g0, acc0);
        acc1 = fma(sc, g1, acc1);
        acc2 = fma(sc, g2, acc2);
      }
    }
    nc_paired_store_one<IsBf16, IsDown, PtrSc>(
        out, router_weights, p0, out_n, acc0, row_valid, k_lane, desc);
    nc_paired_store_one<IsBf16, IsDown, PtrSc>(
        out, router_weights, p1, out_n, acc1, row_valid, k_lane, desc);
    nc_paired_store_one<IsBf16, IsDown, PtrSc>(
        out, router_weights, p2, out_n, acc2, row_valid, k_lane, desc);
    return;
  }

  const uint64_t x0 = uint64_t(uint32_t(src_rows[wbase + 0u])) * x_row_u128_stride;
  const uint64_t x1 = uint64_t(uint32_t(src_rows[wbase + 1u])) * x_row_u128_stride;
  const uint64_t x2 = uint64_t(uint32_t(src_rows[wbase + 2u])) * x_row_u128_stride;
  const uint64_t x3 = uint64_t(uint32_t(src_rows[wbase + 3u])) * x_row_u128_stride;
  const uint32_t p0 = uint32_t(work_picks[wbase + 0u]);
  const uint32_t p1 = uint32_t(work_picks[wbase + 1u]);
  const uint32_t p2 = uint32_t(work_picks[wbase + 2u]);
  const uint32_t p3 = uint32_t(work_picks[wbase + 3u]);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  if (row_valid) {
    for (uint32_t g = k_lane; g < num_groups; g += 8u) {
      const uint4 w_grp = w_u128[w_row_grp_base + uint64_t(g)];
      const float sc = e8m0_to_f32(w_scales[w_row_grp_base + uint64_t(g)]);
      const uint64_t gx = uint64_t(g << 2);
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      nc_paired_dot_word_4<IsBf16>(w_grp.x, x_u128, x0 + gx + 0u, x1 + gx + 0u, x2 + gx + 0u, x3 + gx + 0u, g0, g1, g2, g3);
      nc_paired_dot_word_4<IsBf16>(w_grp.y, x_u128, x0 + gx + 1u, x1 + gx + 1u, x2 + gx + 1u, x3 + gx + 1u, g0, g1, g2, g3);
      nc_paired_dot_word_4<IsBf16>(w_grp.z, x_u128, x0 + gx + 2u, x1 + gx + 2u, x2 + gx + 2u, x3 + gx + 2u, g0, g1, g2, g3);
      nc_paired_dot_word_4<IsBf16>(w_grp.w, x_u128, x0 + gx + 3u, x1 + gx + 3u, x2 + gx + 3u, x3 + gx + 3u, g0, g1, g2, g3);
      acc0 = fma(sc, g0, acc0);
      acc1 = fma(sc, g1, acc1);
      acc2 = fma(sc, g2, acc2);
      acc3 = fma(sc, g3, acc3);
    }
  }
  nc_paired_store_one<IsBf16, IsDown, PtrSc>(
      out, router_weights, p0, out_n, acc0, row_valid, k_lane, desc);
  nc_paired_store_one<IsBf16, IsDown, PtrSc>(
      out, router_weights, p1, out_n, acc1, row_valid, k_lane, desc);
  nc_paired_store_one<IsBf16, IsDown, PtrSc>(
      out, router_weights, p2, out_n, acc2, row_valid, k_lane, desc);
  nc_paired_store_one<IsBf16, IsDown, PtrSc>(
      out, router_weights, p3, out_n, acc3, row_valid, k_lane, desc);
}

template <bool BF>
inline float nc_up_dot(uint4 raw, float4 lo, float4 hi) {
  float4 u, v;
  NcLoadX8<BF>::decode(raw, u, v);
  return dot(u, lo) + dot(v, hi);
}

// Expand equal-position nibbles in both halfwords in parallel, then restore
// the original channel order for both FP32 dot products.
template <uint Rows, bool BF>
inline __attribute__((always_inline)) void nc_up_word(
    uint word, const device uint4* x, uint4 src, thread float4& sum) {
  const uint4 pair = uint4(word) >> uint4(0, 4, 8, 12);
  const uint4 bits = ((pair << 9) & 0x0e000e00u) | ((pair << 12) & 0x80008000u);
  const float4 a = float4(as_type<half4>(bits.xy) * half(16384.f));
  const float4 b = float4(as_type<half4>(bits.zw) * half(16384.f));
  const float4 lo = float4(a.xz, b.xz), hi = float4(a.yw, b.yw);
  sum.x += nc_up_dot<BF>(x[src.x], lo, hi);
  if (Rows > 1) sum.y += nc_up_dot<BF>(x[src.y], lo, hi);
  if (Rows > 2) sum.z += nc_up_dot<BF>(x[src.z], lo, hi);
  if (Rows > 3) sum.w += nc_up_dot<BF>(x[src.w], lo, hi);
}

// Nano W1 has three stripes of eight scale groups. The four explicit words
// keep the compiler from indexing a temporary array in the inner loop.
template <uint Rows, bool BF, typename PtrSc, typename PtrRows, typename PtrPicks>
inline void nc_up_768(
    const device uint4* x, const device uint4* w, PtrSc scales,
    PtrRows rows, PtrPicks picks, device ushort* out,
    thread const MoePairedDesc& desc, uint eid, uint n, uint lane) {
  const uint base = (eid * 4096u + n) * 24u;
  const uint4 src = uint4(rows[0], rows[1], rows[2], rows[3]) * 96u;
  float4 acc = 0.0f;
  #pragma clang loop unroll(disable)
  for (uint g = lane; g < 24u; g += 8u) {
    const uint4 group = w[base + g];
    const float scale = e8m0_to_f32(scales[base + g]);
    const device uint4* stripe = x + g * 4u;
    float4 sum = 0.0f;
    nc_up_word<Rows, BF>(group.x, stripe, src, sum);
    nc_up_word<Rows, BF>(group.y, stripe + 1, src, sum);
    nc_up_word<Rows, BF>(group.z, stripe + 2, src, sum);
    nc_up_word<Rows, BF>(group.w, stripe + 3, src, sum);
    acc = fma(float4(scale), sum, acc);
  }
  const device float* unused = nullptr;
  #pragma unroll
  for (uint r = 0; r < Rows; ++r) {
    nc_paired_store_one<BF, false, PtrSc>(
        out, unused, uint(picks[r]), n, acc[r], true, lane, desc);
  }
}

// Impl 3: Fused MXFP4 mxUp + Tanh-Clamped ReLU^2 (Paired-Expert Deduplicated)
// Grid: ceil(N / 16) x max_work_items x 1, TG: 128 threads (4 SGs, <= 704 M1 limit).
template <bool Narrow = false, bool BF = false, typename PtrX, typename PtrW32, typename PtrSc,
          typename PtrWEid, typename PtrWCnt, typename PtrWRows, typename PtrWPicks>
inline void moe_mxfp4_up_act_paired_impl(
    PtrX x_in,
    PtrW32 w_packed_u32,
    PtrSc w_scales,
    PtrWEid work_expert_id,
    PtrWCnt work_count,
    PtrWRows work_rows,
    PtrWPicks work_picks,
    device uint16_t* h_out,
    thread const MoePairedDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t work_idx = tgid.y;
  if (work_idx >= desc.max_work_items) {
    return;
  }
  const int32_t eid = work_expert_id[work_idx];
  const uint32_t n_rows = min(work_count[work_idx], kMaxPairRows);
  const uint32_t tg_n_base = tgid.x * 16u;
  if (eid < 0 || n_rows == 0u || tg_n_base >= desc.N) {
    return;
  }
  const uint32_t sg_row = lane >> 3;
  const uint32_t k_lane = lane & 7u;
  const uint32_t out_n = tg_n_base + sg * 4u + sg_row;
  const device uint4* x_u128 = reinterpret_cast<const device uint4*>(x_in);
  const device uint4* w_u128 = reinterpret_cast<const device uint4*>(w_packed_u32);
  if (Narrow) {
    const auto rows = work_rows + work_idx * kMaxPairRows;
    const auto picks = work_picks + work_idx * kMaxPairRows;
    switch (n_rows) {
      case 1: return nc_up_768<1, BF>(x_u128, w_u128, w_scales, rows, picks, h_out, desc, eid, out_n, k_lane);
      case 2: return nc_up_768<2, BF>(x_u128, w_u128, w_scales, rows, picks, h_out, desc, eid, out_n, k_lane);
      case 3: return nc_up_768<3, BF>(x_u128, w_u128, w_scales, rows, picks, h_out, desc, eid, out_n, k_lane);
      default: return nc_up_768<4, BF>(x_u128, w_u128, w_scales, rows, picks, h_out, desc, eid, out_n, k_lane);
    }
  }
  const device float* unused_rw = nullptr;

  if (desc.io_is_bf16 != 0u) {
    moe_mxfp4_paired_dispatch<true, false>(
        x_u128, w_u128, w_scales, unused_rw, work_rows, work_picks, h_out, desc,
        work_idx, uint32_t(eid), n_rows, out_n, k_lane);
  } else {
    moe_mxfp4_paired_dispatch<false, false>(
        x_u128, w_u128, w_scales, unused_rw, work_rows, work_picks, h_out, desc,
        work_idx, uint32_t(eid), n_rows, out_n, k_lane);
  }
}

// Impl 4: Fused MXFP4 mxDown (Paired-Expert Deduplicated)
// Grid: ceil(N / 16) x max_work_items x 1, TG: 128 threads (4 SGs, <= 704 M1 limit).
template <typename PtrH, typename PtrW32, typename PtrSc, typename PtrRW,
          typename PtrWEid, typename PtrWCnt, typename PtrWPicks>
inline void moe_mxfp4_down_paired_impl(
    PtrH h_in,
    PtrW32 w_packed_u32,
    PtrSc w_scales,
    PtrRW router_weights,
    PtrWEid work_expert_id,
    PtrWCnt work_count,
    PtrWPicks work_picks,
    device uint16_t* y_out,
    thread const MoePairedDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t work_idx = tgid.y;
  if (work_idx >= desc.max_work_items) {
    return;
  }
  const int32_t eid = work_expert_id[work_idx];
  const uint32_t n_rows = min(work_count[work_idx], kMaxPairRows);
  const uint32_t tg_n_base = tgid.x * 16u;
  if (eid < 0 || n_rows == 0u || tg_n_base >= desc.N) {
    return;
  }
  const uint32_t sg_row = lane >> 3;
  const uint32_t k_lane = lane & 7u;
  const uint32_t out_n = tg_n_base + sg * 4u + sg_row;
  const device uint4* h_u128 = reinterpret_cast<const device uint4*>(h_in);
  const device uint4* w_u128 = reinterpret_cast<const device uint4*>(w_packed_u32);

  if (desc.io_is_bf16 != 0u) {
    moe_mxfp4_paired_dispatch<true, true>(
        h_u128, w_u128, w_scales, router_weights, work_picks, work_picks, y_out, desc,
        work_idx, uint32_t(eid), n_rows, out_n, k_lane);
  } else {
    moe_mxfp4_paired_dispatch<false, true>(
        h_u128, w_u128, w_scales, router_weights, work_picks, work_picks, y_out, desc,
        work_idx, uint32_t(eid), n_rows, out_n, k_lane);
  }
}

// ---------------------------------------------------------------------------
// Impl 5: Fused Router-Weighted Sum + Post-Aggregation Learned Latent RMSNorm
// Exact Mistral Latent MoE order: sum(w_k * y_k) FIRST, THEN RMSNorm(768)!
// Grid: T x 1 x 1, TG: 256 threads (768 / 256 = 3 elements/thread in registers).
// ---------------------------------------------------------------------------
template <typename PtrY, typename PtrRW, typename PtrNW>
inline void moe_weighted_sum_rmsnorm_impl(
    threadgroup float* tg_sg_sum,
    PtrY y_picks,
    PtrRW router_weights,
    PtrNW norm_weight,
    device uint16_t* out,
    thread const MoeSumNormDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane,
    const device int8_t* signs = nullptr) {
  const uint32_t t = tgid_x;
  if (t >= desc.T || desc.D == 0u || desc.top_k == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const float eps = as_type<float>(desc.eps_bits);
  const uint32_t slots = (desc.D + kNormThreads - 1u) / kNormThreads;
  const uint64_t pick_base = uint64_t(t) * uint64_t(desc.top_k);
  const uint64_t out_base = uint64_t(t) * uint64_t(desc.D);

  if (slots <= 16u) {
    float acc_reg[16];
    float sq_local = 0.0f;
    for (uint32_t s = 0u; s < slots; ++s) {
      const uint32_t d = lid + s * kNormThreads;
      float sum_v = 0.0f;
      if (d < desc.D) {
        for (uint32_t k = 0u; k < desc.top_k; ++k) {
          const float rw = router_weights[pick_base + uint64_t(k)];
          const float yv = nc_load16(
              y_picks, (pick_base + uint64_t(k)) * uint64_t(desc.D) + uint64_t(d), is_bf16);
          sum_v = fma(rw, yv, sum_v);
        }
        sq_local = fma(sum_v, sum_v, sq_local);
      }
      acc_reg[s] = sum_v;
    }

    const float sg_sq = simd_sum(sq_local);
    if (lane == 0u) {
      tg_sg_sum[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float tot = simd_sum((lane < kNormNumSGs) ? tg_sg_sum[lane] : 0.0f);
      if (lane == 0u) {
        tg_sg_sum[0] = rsqrt(tot / float(desc.D) + eps);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = tg_sg_sum[0];

    for (uint32_t s = 0u; s < slots; ++s) {
      const uint32_t d = lid + s * kNormThreads;
      if (d < desc.D) {
        const float gamma = nc_load16(norm_weight, uint64_t(d), is_bf16);
        float value = acc_reg[s] * inv_rms * gamma;
        if (signs) value = nc_signed_h32(value, float(signs[d]), lane, is_bf16);
        nc_store16(out, out_base + uint64_t(d), value, is_bf16);
      }
    }
    return;
  }

  // Fallback for D > 4,096.
  float sq_local = 0.0f;
  for (uint32_t d = lid; d < desc.D; d += kNormThreads) {
    float sum_v = 0.0f;
    for (uint32_t k = 0u; k < desc.top_k; ++k) {
      const float rw = router_weights[pick_base + uint64_t(k)];
      const float yv = nc_load16(
          y_picks, (pick_base + uint64_t(k)) * uint64_t(desc.D) + uint64_t(d), is_bf16);
      sum_v = fma(rw, yv, sum_v);
    }
    sq_local = fma(sum_v, sum_v, sq_local);
  }
  const float sg_sq = simd_sum(sq_local);
  if (lane == 0u) {
    tg_sg_sum[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const float tot = simd_sum((lane < kNormNumSGs) ? tg_sg_sum[lane] : 0.0f);
    if (lane == 0u) {
      tg_sg_sum[0] = rsqrt(tot / float(desc.D) + eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv_rms = tg_sg_sum[0];
  for (uint32_t d = lid; d < desc.D; d += kNormThreads) {
    float sum_v = 0.0f;
    for (uint32_t k = 0u; k < desc.top_k; ++k) {
      const float rw = router_weights[pick_base + uint64_t(k)];
      const float yv = nc_load16(
          y_picks, (pick_base + uint64_t(k)) * uint64_t(desc.D) + uint64_t(d), is_bf16);
      sum_v = fma(rw, yv, sum_v);
    }
    const float gamma = nc_load16(norm_weight, uint64_t(d), is_bf16);
    nc_store16(out, out_base + uint64_t(d), sum_v * inv_rms * gamma, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 6a: Compact Active-Tile Worklist for CSR Panel (zero empty expert TGs!)
// Scans expert_offsets[0..E] once and emits only non-empty (expert_id, m_start)
// 32-row tiles (at most min(P, E + P / 32) tiles instead of ceil(T/32) * E!).
// Grid: 1 x 1 x 1, TG: 64 threads.
// ---------------------------------------------------------------------------
template <typename PtrOff>
inline void moe_build_panel_tiles_impl(
    PtrOff expert_offsets,
    device int32_t* tile_expert_id,
    device uint32_t* tile_m_start,
    uint32_t E,
    uint32_t max_tiles,
    uint lid) {
  if (lid != 0u) {
    return;
  }
  uint32_t out_t = 0u;
  for (uint32_t e = 0u; e < E; ++e) {
    const uint32_t beg = expert_offsets[e];
    const uint32_t end = expert_offsets[e + 1u];
    if (end <= beg) {
      continue;
    }
    const uint32_t cnt = end - beg;
    for (uint32_t m0 = 0u; m0 < cnt && out_t < max_tiles; m0 += kPanelBM) {
      tile_expert_id[out_t] = int32_t(e);
      tile_m_start[out_t] = m0;
      out_t += 1u;
    }
  }
  for (uint32_t t = out_t; t < max_tiles; ++t) {
    tile_expert_id[t] = -1;
    tile_m_start[t] = 0u;
  }
}

// ---------------------------------------------------------------------------
// Impl 6b: Dual-Path Compact-Tile Grouped MXFP4 Panel (M5 NAX MPP + M1-M4 SIMD)
//   - BM = 32, BN = 64, BK = 32 (= 1 exact MXFP4 scale group!)
//   - Compact active-tile worklist eliminates ~95% empty prefill TGs.
//   - MPP prefetches two contiguous packed words per lane for the next group.
//   - E2M1 weights are exact half-integers in [-6, 6] (zero loss in half!).
//   - X tiles are row-normalized per 32-elem K-slice so half MMA preserves full FP32 range.
//   - E8M0 scale * x_tile_scale applied in FP32 outside inner matmul!
// Grid: ceil(N / 64) x max_tiles x 1, TG: 128 threads (4 SGs, <= 704 M1 limit).
// ---------------------------------------------------------------------------
#if MTPLX_HAS_METAL4_MPP
struct MoePanelSlice {
  uint4 x;
  uint2 w;
  uchar exponent;
};

template <typename X, typename W, typename S>
inline MoePanelSlice nc_panel_slice(X x, W w, S scales, uint g) {
  MoePanelSlice slice = {};
  // Sliced inputs need not have vector alignment. Null rows are tile padding.
  if (x) __builtin_memcpy(&slice.x, x + g * kPanelBK, sizeof(slice.x));
  if (w) __builtin_memcpy(&slice.w, w + g * 4u, sizeof(slice.w));
  if (scales) slice.exponent = scales[g];
  return slice;
}
#endif

template <typename PtrX, typename PtrW32, typename PtrSc,
          typename PtrPicks, typename PtrOff, typename PtrTEid, typename PtrTM, typename PtrRW>
inline void moe_mxfp4_panel_impl(
    threadgroup MoeMxfp4PanelTgStorage& tg,
    PtrX x_in,
    PtrW32 w_packed_u32,
    PtrSc w_scales,
    PtrPicks sorted_picks,
    PtrOff expert_offsets,
    PtrTEid tile_expert_id,
    PtrTM tile_m_start,
    PtrRW router_weights,
    device uint16_t* out,
    thread const MoePanelDesc& desc,
    uint2 tgid,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t tile_idx = tgid.y;
  if (tile_idx >= desc.max_tiles || desc.top_k == 0u || desc.K == 0u) {
    return;
  }
  const int32_t raw_eid = tile_expert_id[tile_idx];
  if (raw_eid < 0 || uint32_t(raw_eid) >= desc.num_experts) {
    return;
  }
  const uint32_t expert_id = uint32_t(raw_eid);
  const uint32_t exp_begin = expert_offsets[expert_id];
  const uint32_t exp_end = expert_offsets[expert_id + 1u];
  const uint32_t exp_count = (exp_end > exp_begin) ? (exp_end - exp_begin) : 0u;
  const uint32_t m_tile_start = tile_m_start[tile_idx];
  if (m_tile_start >= exp_count) {
    return;
  }
  const uint32_t n_tile_start = tgid.x * kPanelBN;
  if (n_tile_start >= desc.N) {
    return;
  }

  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const bool do_act = (desc.flags & 1u) != 0u;
  const bool x_per_pick = (desc.flags & 2u) != 0u;
  const bool apply_rw = (desc.flags & 4u) != 0u;
  const bool round_clamped = (desc.flags & 8u) != 0u;
  const float clamp_scale = as_type<float>(desc.clamp_scale_bits);
  const float inv_clamp_scale = as_type<float>(desc.inv_clamp_scale_bits);

  const uint32_t m_valid = min(kPanelBM, exp_count - m_tile_start);
  const uint32_t n_valid = min(kPanelBN, desc.N - n_tile_start);
  const uint32_t words_k = desc.K >> 3;  // K / 8 uint32 words per row
  const uint32_t num_groups = desc.K >> 5;
  const uint32_t total_picks = desc.num_rows * desc.top_k;

  const uint64_t w_expert_base =
      uint64_t(expert_id) * uint64_t(desc.N) * uint64_t(words_k);
  const uint64_t sc_expert_base =
      uint64_t(expert_id) * uint64_t(desc.N) * uint64_t(num_groups);

  const uint32_t sg_m = sg >> 1;  // 0 or 1 -> rows [sg_m*16, sg_m*16 + 16)
  const uint32_t sg_n = sg & 1u;  // 0 or 1 -> cols [sg_n*32, sg_n*32 + 32)

#if MTPLX_HAS_METAL4_MPP
  // Four adjacent lanes stage one 32-channel row. Its input address is
  // invariant across all K groups, even when the expert tile is partial.
  const uint x_m = sg * 8u + (lane >> 2);
  const uint x_col = (lane & 3u) * 8u;
  const uint x_pick = x_m < m_valid ? sorted_picks[exp_begin + m_tile_start + x_m] : total_picks;
  const uint x_row = x_per_pick ? x_pick : x_pick / desc.top_k;
  const uint64_t x_base = uint64_t(x_row) * desc.K + x_col;

  // Two lanes share one weight row. The first also supplies its exponent.
  const uint w_n = lid >> 1;
  const uint w_half = lid & 1u;
  const uint64_t w_row = n_tile_start + w_n;
  const auto x_src = x_pick < total_picks ? x_in + x_base : nullptr;
  const auto w_src = w_n < n_valid
      ? w_packed_u32 + w_expert_base + w_row * words_k + w_half * 2u : nullptr;
  const auto sc_src = w_n < n_valid && !w_half
      ? w_scales + sc_expert_base + w_row * num_groups : nullptr;
  auto next = nc_panel_slice(x_src, w_src, sc_src, 0u);

  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(
      &tg.x[sg_m * 16u * kPanelBK], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup half, extents<int, 32, 32>, tensor_inline>(
      &tg.w[sg_n * 32u * kPanelBK], extents<int, 32, 32>());

  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  #pragma unroll
  for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      ct_acc[i] = 0.0f;
    }
  }
#else
  float acc_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      acc_reg[tm][tn][0] = 0.0f;
      acc_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = 0u; k0 < desc.K; k0 += kPanelBK) {
    const uint32_t g = k0 >> 5;
#if !MTPLX_HAS_METAL4_MPP
    const uint32_t w_k0 = g << 2;  // 4 uint32 words per 32-element K group
#endif

    // 1. Load & power-of-two rescale X tile [32, 32] into half (zero mantissa rounding!).
#if MTPLX_HAS_METAL4_MPP
    // Keep only packed inputs live across the product. Defer exponent
    // conversion until use so none of the next reads are on this stage's path.
    const auto slice = next;
    if (g + 1u < num_groups) next = nc_panel_slice(x_src, w_src, sc_src, g + 1u);
    const uint4 raw = slice.x;
    float4 lo, hi;
    float x_scale = 1.0f, inv_x = 1.0f;
    if (is_bf16) {
      NcLoadX8<true>::decode(raw, lo, hi);
      const float4 a = max(fabs(lo), fabs(hi));
      float peak = max(max(a.x, a.y), max(a.z, a.w));
      peak = max(peak, simd_shuffle_xor(peak, 1u));
      peak = max(peak, simd_shuffle_xor(peak, 2u));
      nc_pow2_scale_pair(peak, x_scale, inv_x);
    } else {
      NcLoadX8<false>::decode(raw, lo, hi);
    }
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(&tg.x[x_m * kPanelBK + x_col]);
    dst[0] = half4(lo * inv_x);
    dst[1] = half4(hi * inv_x);
    if (x_col == 0u) {
      tg.x_scale[x_m] = x_scale;
    }

    // 2. Each lane writes 16 consecutive E2M1 values into the same tile.
    threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(&tg.w[lid * 16u]);
    const ushort4 packed = as_type<ushort4>(slice.w);
    wd[0] = unpack_e2m1_u16_half4(packed.x);
    wd[1] = unpack_e2m1_u16_half4(packed.y);
    wd[2] = unpack_e2m1_u16_half4(packed.z);
    wd[3] = unpack_e2m1_u16_half4(packed.w);
    if (!w_half) tg.w_scale[w_n] = w_n < n_valid ? e8m0_to_f32(slice.exponent) : 0.0f;
#else
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      float x_val = 0.0f;
      if (local_m < m_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t x_row = x_per_pick ? pick : (pick / desc.top_k);
        const uint32_t x_lim = x_per_pick ? total_picks : desc.num_rows;
        const uint32_t gk = k0 + lane;
        if (x_row < x_lim && gk < desc.K) {
          x_val = nc_load16(x_in, uint64_t(x_row) * uint64_t(desc.K) + uint64_t(gk), is_bf16);
        }
      }
      float x_scale = 1.0f;
      float inv_x = 1.0f;
      if (is_bf16) {
        const float xmax = simd_max(fabs(x_val));
        nc_pow2_scale_pair(xmax, x_scale, inv_x);
      }
      tg.x[local_m * kPanelBK + lane] = half(x_val * inv_x);
      if (lane == 0u) {
        tg.x_scale[local_m] = x_scale;
      }
    }

    // 2. Coalesced uint32_t bitwise MXFP4 unpack: 64 rows x 4 words = 256 words / 128 threads = 2 loads/thread!
    #pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
      const uint32_t w_flat = lid + it * 128u;
      const uint32_t local_n = w_flat >> 2;        // 0..63
      const uint32_t word_in_row = w_flat & 3u;    // 0..3 (8 cols each)
      const uint32_t dst_base = local_n * kPanelBK + (word_in_row << 3);
      threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&tg.w[dst_base]);
      if (local_n < n_valid && (w_k0 + word_in_row) < words_k) {
        const uint32_t gn = n_tile_start + local_n;
        const uint32_t word =
            w_packed_u32[w_expert_base + uint64_t(gn) * uint64_t(words_k) + uint64_t(w_k0 + word_in_row)];
        dst4[0] = unpack_e2m1_u16_half4(uint16_t(word));
        dst4[1] = unpack_e2m1_u16_half4(uint16_t(word >> 16));
      } else {
        dst4[0] = half4(0.0f);
        dst4[1] = half4(0.0f);
      }
    }
    if (lid < kPanelBN) {
      if (lid < n_valid) {
        const uint32_t gn = n_tile_start + lid;
        const uint64_t sc_idx = sc_expert_base + uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
        tg.w_scale[lid] = e8m0_to_f32(w_scales[sc_idx]);
      } else {
        tg.w_scale[lid] = 0.0f;
      }
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Hardware MMA tile + exact FP32 E8M0 * x_scale accumulation.
#if MTPLX_HAS_METAL4_MPP
    // A padded SIMD group still stages data and participates in both barriers.
    if (sg_m * 16u < m_valid && sg_n * 32u < n_valid) {
      mm.run(tA_sg, tB_sg, ct_tile);
      #pragma unroll
      for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) {
          const auto coord = ct_acc.get_multidimensional_index(i);
          const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
          const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
          const float tile_scale = tg.x_scale[local_m] * tg.w_scale[local_n];
          ct_acc[i] = fma(tile_scale, ct_tile[i], ct_acc[i]);
        }
      }
    }
#else
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
      const uint32_t m_off = sg_m * 16u + tm * 8u;
      #pragma unroll
      for (uint32_t tn = 0u; tn < 4u; ++tn) {
        const uint32_t n_off = sg_n * 32u + tn * 8u;
        simdgroup_float8x8 c_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < kPanelBK; kk += 8u) {
          simdgroup_half8x8 a_blk;
          simdgroup_half8x8 b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.w[n_off * kPanelBK + kk], kPanelBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t local_m = m_off + (flat >> 3);
          const uint32_t local_n = n_off + (flat & 7u);
          const float dot_val = tg.c8x8[sg * 64u + flat];
          const float tile_scale = tg.x_scale[local_m] * tg.w_scale[local_n];
          acc_reg[tm][tn][e] = fma(tile_scale, dot_val, acc_reg[tm][tn][e]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: optional tanh-clamped ReLU^2 or router-weight multiply -> store.
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      const auto coord = ct_acc.get_multidimensional_index(i);
      const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
      if (local_m < m_valid && local_n < n_valid) {
        const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
        const uint32_t gn = n_tile_start + local_n;
        float val = ct_acc[i];
        if (do_act) {
          val = clamped_relu2(val, clamp_scale, inv_clamp_scale, round_clamped, is_bf16);
        }
        if (apply_rw) {
          val *= router_weights[pick];
        }
        nc_store16(out, uint64_t(pick) * uint64_t(desc.N) + uint64_t(gn), val, is_bf16);
      }
    }
  }
#else
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    const uint32_t m_off = sg_m * 16u + tm * 8u;
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      const uint32_t n_off = sg_n * 32u + tn * 8u;
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t local_m = m_off + (flat >> 3);
        const uint32_t local_n = n_off + (flat & 7u);
        if (local_m < m_valid && local_n < n_valid) {
          const uint32_t pick = sorted_picks[exp_begin + m_tile_start + local_m];
          const uint32_t gn = n_tile_start + local_n;
          float val = acc_reg[tm][tn][e];
          if (do_act) {
            val = clamped_relu2(val, clamp_scale, inv_clamp_scale, round_clamped, is_bf16);
          }
          if (apply_rw) {
            val *= router_weights[pick];
          }
          nc_store16(out, uint64_t(pick) * uint64_t(desc.N) + uint64_t(gn), val, is_bf16);
        }
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Impl 7: Atomic-Free GPU CSR Expert Offsets (lower_bound binary search)
// ---------------------------------------------------------------------------
template <typename PtrSorted>
inline void moe_csr_offsets_impl(
    PtrSorted sorted_experts,
    device uint32_t* expert_offsets,
    uint32_t E,
    uint32_t P,
    uint gid) {
  if (gid > E) {
    return;
  }
  uint32_t lo = 0u;
  uint32_t hi = P;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (sorted_experts[mid] < gid) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }
  expert_offsets[gid] = lo;
}

// ---------------------------------------------------------------------------
// Impl 8: Single-Launch OCP MXFP8 Dynamic Activation Round-Trip (group_size=32)
// Bit-exact match to quantize_fp8_e4m3_group + dequantize_fp8_e4m3_group (UE8M0
// pow2 scale + IEEE E4M3fn round-to-nearest-even incl. subnormal carry 0x08).
// Eliminates ~25 MLX elementwise launches per MXFP8 linear (~2,500 launches/rd!).
// Grid: ceil(num_groups / 4) * 128 x 1 x 1, TG: 128 threads (4 SGs = 4 groups).
// ---------------------------------------------------------------------------
template <typename PtrX>
inline void mxfp8_dynamic_act_round_impl(
    PtrX x_in,
    device uint16_t* x_out,
    thread const Mxfp8ActRoundDesc& desc,
    uint tgid_x,
    uint sg,
    uint lane) {
  const uint32_t g = tgid_x * 4u + sg;
  if (g >= desc.num_groups || desc.group_size == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const uint64_t base = uint64_t(g) * uint64_t(desc.group_size);

  if (desc.group_size == 32u) {
    const float xf = nc_load16(x_in, base + uint64_t(lane), is_bf16);
    const float amax = simd_max(fabs(xf));
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t sc_bits = (as_type<uint32_t>(raw) + 0x007FFFFFu) & 0x7F800000u;
    const float scale = (amax <= 0.0f) ? 0.0f : as_type<float>(sc_bits);
    const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    const float scaled = clamp(xf * inv_scale, -448.0f, 448.0f);

    const uint32_t sign = (scaled < 0.0f) ? 0x80u : 0u;
    const float abs_val = fabs(scaled);
    const uint32_t sub_code = min(uint32_t(rint(abs_val * 512.0f)), 8u);
    const uint32_t f_bits = as_type<uint32_t>(abs_val);
    const int32_t f_exp = int32_t((f_bits >> 23) & 0xFFu) - 127;
    const uint32_t f_mant = f_bits & 0x7FFFFFu;
    const uint32_t lsb = (f_mant >> 20) & 1u;
    const uint32_t rounded = f_mant + 0x7FFFFu + lsb;
    const uint32_t carry = (rounded >> 23) & 1u;
    const uint32_t m3 = (rounded >> 20) & 0x7u;
    const int32_t e4_raw = f_exp + 7 + int32_t(carry);
    const uint32_t e4 = uint32_t(e4_raw < 1 ? 1 : (e4_raw > 15 ? 15 : e4_raw));
    const uint32_t norm_code = min((e4 << 3) | m3, 0x7Eu);
    const uint32_t code = sign | ((abs_val >= (1.0f / 64.0f)) ? norm_code : sub_code);

    const uint32_t ce = (code >> 3) & 0xFu;
    const uint32_t cm = code & 0x7u;
    const float mag = (ce == 0u)
                          ? (float(cm) * (1.0f / 512.0f))
                          : ((1.0f + float(cm) * 0.125f) * as_type<float>((ce + 120u) << 23));
    const float deq = (((code & 0x80u) != 0u) ? -mag : mag) * scale;
    nc_store16(x_out, base + uint64_t(lane), deq, is_bf16);
    return;
  }

  // General path for arbitrary group_size > 32 (e.g. 64, 128).
  float local_max = 0.0f;
  for (uint32_t i = lane; i < desc.group_size; i += 32u) {
    local_max = max(local_max, fabs(nc_load16(x_in, base + uint64_t(i), is_bf16)));
  }
  const float amax = simd_max(local_max);
  const float raw = amax * (1.0f / 448.0f);
  const uint32_t sc_bits = (as_type<uint32_t>(raw) + 0x007FFFFFu) & 0x7F800000u;
  const float scale = (amax <= 0.0f) ? 0.0f : as_type<float>(sc_bits);
  const float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
  for (uint32_t i = lane; i < desc.group_size; i += 32u) {
    const float xf = nc_load16(x_in, base + uint64_t(i), is_bf16);
    const float scaled = clamp(xf * inv_scale, -448.0f, 448.0f);
    const uint32_t sign = (scaled < 0.0f) ? 0x80u : 0u;
    const float abs_val = fabs(scaled);
    const uint32_t sub_code = min(uint32_t(rint(abs_val * 512.0f)), 8u);
    const uint32_t f_bits = as_type<uint32_t>(abs_val);
    const int32_t f_exp = int32_t((f_bits >> 23) & 0xFFu) - 127;
    const uint32_t f_mant = f_bits & 0x7FFFFFu;
    const uint32_t lsb = (f_mant >> 20) & 1u;
    const uint32_t rounded = f_mant + 0x7FFFFu + lsb;
    const uint32_t carry = (rounded >> 23) & 1u;
    const uint32_t m3 = (rounded >> 20) & 0x7u;
    const int32_t e4_raw = f_exp + 7 + int32_t(carry);
    const uint32_t e4 = uint32_t(e4_raw < 1 ? 1 : (e4_raw > 15 ? 15 : e4_raw));
    const uint32_t norm_code = min((e4 << 3) | m3, 0x7Eu);
    const uint32_t code = sign | ((abs_val >= (1.0f / 64.0f)) ? norm_code : sub_code);

    const uint32_t ce = (code >> 3) & 0xFu;
    const uint32_t cm = code & 0x7u;
    const float mag = (ce == 0u)
                          ? (float(cm) * (1.0f / 512.0f))
                          : ((1.0f + float(cm) * 0.125f) * as_type<float>((ce + 120u) << 23));
    const float deq = (((code & 0x80u) != 0u) ? -mag : mag) * scale;
    nc_store16(x_out, base + uint64_t(i), deq, is_bf16);
  }
}

// ---------------------------------------------------------------------------
// Impl 9: Single-Launch Elementwise Clamped ReLU^2 for Dense/Shared FFNs
// Grid: ceil(total_elems / 256) * 256 x 1 x 1, TG: 256 threads.
// ---------------------------------------------------------------------------
template <typename PtrX>
inline void clamped_relu2_elem_impl(
    PtrX x_in,
    device uint16_t* x_out,
    thread const ClampedRelu2Desc& desc,
    uint gid) {
  if (gid >= desc.total_elems) {
    return;
  }
  const bool round_clamped = (desc.flags & 1u) != 0u;
  const bool is_bf16 = (desc.flags & 2u) != 0u;
  const float clamp_scale = as_type<float>(desc.clamp_scale_bits);
  const float inv_clamp_scale = as_type<float>(desc.inv_clamp_scale_bits);
  const float xf = nc_load16(x_in, uint64_t(gid), is_bf16);
  const float y = clamped_relu2(xf, clamp_scale, inv_clamp_scale, round_clamped, is_bf16);
  nc_store16(x_out, uint64_t(gid), y, is_bf16);
}

}  // namespace nemochonk_moe

// --- MTPLX_STANDALONE_ENTRY_POINTS ---

kernel void nemochonk_moe_router_topk(
    const device float* router_logits [[buffer(0)]],
    const device float* router_biases [[buffer(1)]],
    device int32_t* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    constant nemochonk_moe::MoeRouterDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_moe::MoeRouterTgStorage tg;
  nemochonk_moe::MoeRouterDesc d = desc;
  nemochonk_moe::moe_router_topk_impl(
      tg, router_logits, router_biases, topk_ids, topk_weights, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_moe_build_paired_worklist(
    const device int32_t* topk_ids [[buffer(0)]],
    device int32_t* work_expert_id [[buffer(1)]],
    device uint32_t* work_count [[buffer(2)]],
    device int32_t* work_rows [[buffer(3)]],
    device int32_t* work_picks [[buffer(4)]],
    constant nemochonk_moe::MoeWorklistDesc& desc [[buffer(5)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_moe::MoeWorklistTgStorage tg;
  nemochonk_moe::MoeWorklistDesc d = desc;
  nemochonk_moe::moe_build_paired_worklist_impl(
      tg, topk_ids, work_expert_id, work_count, work_rows, work_picks, d, sg, lane);
}

kernel void nemochonk_moe_mxfp4_up_act_paired(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint32_t* w_packed_u32 [[buffer(1)]],
    const device uint8_t* w_scales [[buffer(2)]],
    const device int32_t* work_expert_id [[buffer(3)]],
    const device uint32_t* work_count [[buffer(4)]],
    const device int32_t* work_rows [[buffer(5)]],
    const device int32_t* work_picks [[buffer(6)]],
    device uint16_t* h_out [[buffer(7)]],
    constant nemochonk_moe::MoePairedDesc& desc [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_moe::MoePairedDesc d = desc;
  nemochonk_moe::moe_mxfp4_up_act_paired_impl(
      x_in, w_packed_u32, w_scales, work_expert_id, work_count, work_rows, work_picks,
      h_out, d, tgid, sg, lane);
}

kernel void nemochonk_moe_mxfp4_down_paired(
    const device uint16_t* h_in [[buffer(0)]],
    const device uint32_t* w_packed_u32 [[buffer(1)]],
    const device uint8_t* w_scales [[buffer(2)]],
    const device float* router_weights [[buffer(3)]],
    const device int32_t* work_expert_id [[buffer(4)]],
    const device uint32_t* work_count [[buffer(5)]],
    const device int32_t* work_picks [[buffer(6)]],
    device uint16_t* y_out [[buffer(7)]],
    constant nemochonk_moe::MoePairedDesc& desc [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_moe::MoePairedDesc d = desc;
  nemochonk_moe::moe_mxfp4_down_paired_impl(
      h_in, w_packed_u32, w_scales, router_weights, work_expert_id, work_count, work_picks,
      y_out, d, tgid, sg, lane);
}

kernel void nemochonk_moe_weighted_sum_rmsnorm(
    const device uint16_t* y_picks [[buffer(0)]],
    const device float* router_weights [[buffer(1)]],
    const device uint16_t* norm_weight [[buffer(2)]],
    device uint16_t* out [[buffer(3)]],
    constant nemochonk_moe::MoeSumNormDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tg_sg_sum[nemochonk_moe::kNormNumSGs];
  nemochonk_moe::MoeSumNormDesc d = desc;
  nemochonk_moe::moe_weighted_sum_rmsnorm_impl(
      tg_sg_sum, y_picks, router_weights, norm_weight, out, d, tgid_x, lid, sg, lane);
}

kernel void nemochonk_moe_build_panel_tiles(
    const device uint32_t* expert_offsets [[buffer(0)]],
    device int32_t* tile_expert_id [[buffer(1)]],
    device uint32_t* tile_m_start [[buffer(2)]],
    constant uint2& em [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]]) {
  nemochonk_moe::moe_build_panel_tiles_impl(
      expert_offsets, tile_expert_id, tile_m_start, em.x, em.y, lid);
}

kernel void nemochonk_moe_mxfp4_panel(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint32_t* w_packed_u32 [[buffer(1)]],
    const device uint8_t* w_scales [[buffer(2)]],
    const device uint32_t* sorted_picks [[buffer(3)]],
    const device uint32_t* expert_offsets [[buffer(4)]],
    const device int32_t* tile_expert_id [[buffer(5)]],
    const device uint32_t* tile_m_start [[buffer(6)]],
    const device float* router_weights [[buffer(7)]],
    device uint16_t* out [[buffer(8)]],
    constant nemochonk_moe::MoePanelDesc& desc [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_moe::MoeMxfp4PanelTgStorage tg;
  nemochonk_moe::MoePanelDesc d = desc;
  nemochonk_moe::moe_mxfp4_panel_impl(
      tg, x_in, w_packed_u32, w_scales, sorted_picks, expert_offsets,
      tile_expert_id, tile_m_start, router_weights,
      out, d, tgid, lid, sg, lane);
}

kernel void nemochonk_moe_csr_offsets(
    const device uint32_t* sorted_experts [[buffer(0)]],
    device uint32_t* expert_offsets [[buffer(1)]],
    constant uint2& ep [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  nemochonk_moe::moe_csr_offsets_impl(sorted_experts, expert_offsets, ep.x, ep.y, gid);
}

kernel void nemochonk_mxfp8_act_round(
    const device uint16_t* x_in [[buffer(0)]],
    device uint16_t* x_out [[buffer(1)]],
    constant nemochonk_moe::Mxfp8ActRoundDesc& desc [[buffer(2)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_moe::Mxfp8ActRoundDesc d = desc;
  nemochonk_moe::mxfp8_dynamic_act_round_impl(x_in, x_out, d, tgid_x, sg, lane);
}

kernel void nemochonk_clamped_relu2(
    const device uint16_t* x_in [[buffer(0)]],
    device uint16_t* x_out [[buffer(1)]],
    constant nemochonk_moe::ClampedRelu2Desc& desc [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  nemochonk_moe::ClampedRelu2Desc d = desc;
  nemochonk_moe::clamped_relu2_elem_impl(x_in, x_out, d, gid);
}
