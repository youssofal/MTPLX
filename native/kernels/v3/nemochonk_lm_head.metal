// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Pure-Metal Kernel Family: Fused BF16/FP16 -> FP32 LM Head &
// Class-B Lossless Draft-Only 2-bit / 4-bit Vocab Shortlist + Exact Top-32 Rerank.
//
// Features:
//   - Honors `unemb_logits_in_fp32: true` with 0 B FP32 weight copy (-3.22 GB RAM!).
//   - Dual-path full LM head:
//       * Exact direct FP32-accumulating GEMV across all widths (M = 1..N) -> FP32 logits.
//       * Opt-in tiled MMA (M5 Metal 4.0 MPP + M1-M4 SIMD) with power-of-two rescaling.
//   - Class-B Lossless draft-only shortlist:
//       * Stage 1: Coarse 2-bit or 4-bit affine vocab scan (V=262,144 in V_TILE=256 chunks)
//                  with fused bias * sum(x_group) -> per-tile top-R candidates (atomic-free).
//       * Stage 2: Single-launch atomic-free global top-R merge across all tiles.
//       * Stage 3: Exact FP32 dot product rerank against full BF16/FP16 output.weight for
//                  ONLY the top-R (e.g. 32) candidate rows (~192 KiB read!).
//
// Portability: compiles cleanly under -std=macos-metal2.3, metal3.1, and metal4.0
// with -Wall -Werror, zero global atomics, <= 256 threads/TG, <= 18 KiB TG memory.

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace nemochonk_lm {

constant constexpr uint32_t kLmPanelBM = 16u;
constant constexpr uint32_t kLmPanelBN = 64u;
constant constexpr uint32_t kLmPanelBK = 32u;
#if !MTPLX_HAS_METAL4_MPP
constant constexpr uint32_t kLmPanelNumSGs = 4u;
#endif
constant constexpr uint32_t kShortlistVTile = 256u;
constant constexpr uint32_t kShortlistMaxR = 64u;
constant constexpr uint32_t kShortlistMaxGroups = 256u;  // Up to K = 8192 at gs = 32

template <typename Ptr>
inline float nc_load16(Ptr ptr, uint64_t idx, bool is_bf16) {
  const uint16_t raw = ptr[idx];
  return is_bf16 ? bf16_bits_to_f32(raw) : float(as_type<half>(raw));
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

struct LmHeadDesc {
  uint32_t M;
  uint32_t V;
  uint32_t K;
  uint32_t io_is_bf16;
};

struct ShortlistTileDesc {
  uint32_t M;
  uint32_t V;
  uint32_t K;
  uint32_t bits;          // 2 or 4
  uint32_t group_size;    // 32 or 64
  uint32_t top_r;         // 1..64 (default 32)
  uint32_t num_tiles;     // ceil(V / 256)
  uint32_t io_is_bf16;
};

struct ShortlistMergeDesc {
  uint32_t M;
  uint32_t num_tiles;     // number of sorted tiles (each tile holds top_r descending entries)
  uint32_t top_r;         // 1..64
  uint32_t _pad0;
};

struct ExactRerankDesc {
  uint32_t M;
  uint32_t V;
  uint32_t K;
  uint32_t top_r;
  uint32_t io_is_bf16;
  uint32_t _pad0;
};

// Threadgroup storage for tiled full BF16/FP16 -> FP32 LM head (<= 18 KiB).
#if MTPLX_HAS_METAL4_MPP
struct LmPanelTgStorage {
#if MTPLX_HAS_BFLOAT
  union {
    half h[kLmPanelBM * kLmPanelBK];     // 1,024 B
    bfloat bf[kLmPanelBM * kLmPanelBK];  // 1,024 B (native BF16 NAX MMA, zero half rescale!)
  } x;
  union {
    half h[kLmPanelBN * kLmPanelBK];     // 4,096 B
    bfloat bf[kLmPanelBN * kLmPanelBK];  // 4,096 B
  } w;
#else
  half x[kLmPanelBM * kLmPanelBK];    // 1,024 B
  half w[kLmPanelBN * kLmPanelBK];    // 4,096 B
  float x_scale[kLmPanelBM];          //    64 B
  float w_scale[kLmPanelBN];          //   256 B
#endif
};                                    // Total <= 5,440 B (5.31 KiB <= 18 KiB)
#else
struct LmPanelTgStorage {
  half x[kLmPanelBM * kLmPanelBK];    // 1,024 B
  half w[kLmPanelBN * kLmPanelBK];    // 4,096 B
  float c8x8[kLmPanelNumSGs * 64u];   // 1,024 B
  float x_scale[kLmPanelBM];          //    64 B
  float w_scale[kLmPanelBN];          //   256 B
};                                    // Total = 6,464 B (6.31 KiB <= 18 KiB)
#endif

static_assert(sizeof(LmPanelTgStorage) <= kMoePanelMaxTgBytes,
              "LmPanelTgStorage exceeded 18 KiB ceiling");

struct Candidate {
  float value;
  int32_t id;
};

// Three disjoint exchanges reduce four sorted SIMD lists to one.
struct ShortlistMergeTgStorage {
  Candidate lists[3][kShortlistMaxR];
};

struct ShortlistTileTgStorage {
  // The generic scan finishes all group sums before the pre-sort barrier.
  union {
    float x_sum[2][kShortlistMaxGroups];
    ShortlistMergeTgStorage merge;
  };
  float scores[2][kShortlistVTile];
};

static_assert(sizeof(ShortlistTileTgStorage) <= kMoePanelMaxTgBytes,
              "ShortlistTileTgStorage exceeded 18 KiB ceiling");

static_assert(sizeof(ShortlistMergeTgStorage) <= kMoePanelMaxTgBytes,
              "ShortlistMergeTgStorage exceeded 18 KiB ceiling");

// ---------------------------------------------------------------------------
// Impl 1a: Vectorized BF16/FP16 -> FP32 LM Head Decode/Verify (M = 1..16)
// Reuses each vocab row weight load across up to 16 query rows simultaneously
// (1 pass over 1.61 GB output.weight at M=16 DFlash2 verify instead of 4x!)
// while preserving 100% exact FP32 accumulation identical to M=1.
// Grid: ceil(V / 4) x ceil(M / 16) x 1, TG: 128 threads (4 SGs = 4 vocab rows).
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrW>
inline void lm_head_f32_decode_impl(
    PtrX x_in,
    PtrW w_in,
    device float* logits_out,
    thread const LmHeadDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t v = tgid.x * 4u + sg;
  const uint32_t m_base = tgid.y * 16u;
  if (v >= desc.V || m_base >= desc.M || desc.K == 0u) {
    return;
  }
  const uint32_t m_valid = min(16u, desc.M - m_base);
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const uint64_t w_row_off = uint64_t(v) * uint64_t(desc.K);

  if (m_valid <= 4u) {
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k0 = 0u; k0 < desc.K; k0 += 128u) {
      const uint32_t k_lane = k0 + lane * 4u;
      if (k_lane + 4u <= desc.K) {
        const float4 wv = float4(
            nc_load16(w_in, w_row_off + uint64_t(k_lane + 0u), is_bf16),
            nc_load16(w_in, w_row_off + uint64_t(k_lane + 1u), is_bf16),
            nc_load16(w_in, w_row_off + uint64_t(k_lane + 2u), is_bf16),
            nc_load16(w_in, w_row_off + uint64_t(k_lane + 3u), is_bf16));
        for (uint32_t r = 0u; r < m_valid; ++r) {
          const uint64_t x_off = uint64_t(m_base + r) * uint64_t(desc.K) + uint64_t(k_lane);
          const float4 xv = float4(
              nc_load16(x_in, x_off + 0u, is_bf16),
              nc_load16(x_in, x_off + 1u, is_bf16),
              nc_load16(x_in, x_off + 2u, is_bf16),
              nc_load16(x_in, x_off + 3u, is_bf16));
          acc[r] += dot(xv, wv);
        }
      } else {
        for (uint32_t k = k_lane; k < desc.K && k < k_lane + 4u; ++k) {
          const float wv = nc_load16(w_in, w_row_off + uint64_t(k), is_bf16);
          for (uint32_t r = 0u; r < m_valid; ++r) {
            const float xv = nc_load16(x_in, uint64_t(m_base + r) * uint64_t(desc.K) + uint64_t(k), is_bf16);
            acc[r] = fma(xv, wv, acc[r]);
          }
        }
      }
    }
    for (uint32_t r = 0u; r < m_valid; ++r) {
      const float sum = simd_sum(acc[r]);
      if (lane == 0u) {
        logits_out[uint64_t(m_base + r) * uint64_t(desc.V) + uint64_t(v)] = sum;
      }
    }
    return;
  }

  float acc[16];
  #pragma unroll
  for (uint32_t r = 0u; r < 16u; ++r) {
    acc[r] = 0.0f;
  }
  // 32 lanes x 4 elements = 128 elements per K step; each weight load serves up to 16 rows.
  for (uint32_t k0 = 0u; k0 < desc.K; k0 += 128u) {
    const uint32_t k_lane = k0 + lane * 4u;
    if (k_lane + 4u <= desc.K) {
      const float4 wv = float4(
          nc_load16(w_in, w_row_off + uint64_t(k_lane + 0u), is_bf16),
          nc_load16(w_in, w_row_off + uint64_t(k_lane + 1u), is_bf16),
          nc_load16(w_in, w_row_off + uint64_t(k_lane + 2u), is_bf16),
          nc_load16(w_in, w_row_off + uint64_t(k_lane + 3u), is_bf16));
      for (uint32_t r = 0u; r < m_valid; ++r) {
        const uint64_t x_off = uint64_t(m_base + r) * uint64_t(desc.K) + uint64_t(k_lane);
        const float4 xv = float4(
            nc_load16(x_in, x_off + 0u, is_bf16),
            nc_load16(x_in, x_off + 1u, is_bf16),
            nc_load16(x_in, x_off + 2u, is_bf16),
            nc_load16(x_in, x_off + 3u, is_bf16));
        acc[r] += dot(xv, wv);
      }
    } else {
      for (uint32_t k = k_lane; k < desc.K && k < k_lane + 4u; ++k) {
        const float wv = nc_load16(w_in, w_row_off + uint64_t(k), is_bf16);
        for (uint32_t r = 0u; r < m_valid; ++r) {
          const float xv = nc_load16(x_in, uint64_t(m_base + r) * uint64_t(desc.K) + uint64_t(k), is_bf16);
          acc[r] = fma(xv, wv, acc[r]);
        }
      }
    }
  }

  for (uint32_t r = 0u; r < m_valid; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      logits_out[uint64_t(m_base + r) * uint64_t(desc.V) + uint64_t(v)] = sum;
    }
  }
}

#if MTPLX_HAS_METAL4_MPP && MTPLX_HAS_BFLOAT
// Nano verify router [M, 3072] x [512, 3072]^T, 16 experts per TG.
// Four loader SIMD groups each fetch one 32-wide slice of the next panel.
// A fifth consumes the previous panel in K order with one FP32 accumulator.
// Splitting K or changing the reduction can flip a near tie at rank ten.
struct RouterPanels {
  uint4 x[2][4][64];
  uint4 w[2][4][64];
};
static_assert(sizeof(RouterPanels) <= kMoePanelMaxTgBytes, "router panels exceed 18 KiB");

template <typename T>
inline void lm_head_f32_router_impl(
    threadgroup RouterPanels& tg,
    const device T* x_in,
    const device T* w_in,
    device float* logits_out,
    uint rows,
    uint group,
    uint sg,
    uint lane) {
  constexpr uint K = 3072;
  const uint v0 = group * 16u;
  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> mm;
  using Tile = tensor<threadgroup T, extents<int, 32, 16>, tensor_inline>;
  auto acc = mm.template get_destination_cooperative_tensor<Tile, Tile, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) acc[i] = 0.0f;
  }

  const device T* w = w_in + v0 * K;
  const uint row = lane / 4u;
  constexpr uint panels = K / 128u;
  for (uint p = 0; p <= panels; ++p) {
    if (sg < 4u && p < panels) {
      // Each lane moves eight adjacent elements. M <= 8, so the upper
      // activation rows are always padding and need no device reads.
      const uint i = row * K + p * 128u + sg * 32u + (lane % 4u) * 8u;
      // Vector loads without assuming a 16-byte-aligned input view.
      uint4 lo, hi, a = uint4(0u);
      __builtin_memcpy(&lo, w + i, sizeof(lo));
      __builtin_memcpy(&hi, w + i + 8u * K, sizeof(hi));
      if (row < rows) __builtin_memcpy(&a, x_in + i, sizeof(a));
      tg.w[p & 1u][sg][lane] = lo;
      tg.w[p & 1u][sg][lane + 32u] = hi;
      tg.x[p & 1u][sg][lane] = a;
      tg.x[p & 1u][sg][lane + 32u] = uint4(0u);
    }
    if (sg == 4u && p != 0u) {
      const uint src = (p - 1u) & 1u;
      #pragma unroll
      for (uint k = 0; k < 4; ++k) {
        Tile a(reinterpret_cast<threadgroup T*>(tg.x[src][k]), extents<int, 32, 16>());
        Tile b(reinterpret_cast<threadgroup T*>(tg.w[src][k]), extents<int, 32, 16>());
        mm.run(a, b, acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (sg != 4u) return;
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto p = acc.get_multidimensional_index(i);
    if (uint(p[1]) < rows) logits_out[uint(p[1]) * 512u + v0 + uint(p[0])] = acc[i];
  }
}
#endif

// ---------------------------------------------------------------------------
// Impl 1b: Dual-Path MMA BF16/FP16 -> FP32 LM Head Tiled (Prefill / Wide Batch)
// Uses M5 Metal 4.0 MPP OR portable M1-M4 simdgroup_half8x8 with dynamic row scaling.
// Grid: ceil(V / 64) x ceil(M / 16) x 1, TG: 128 threads (4 SGs: 1 x 4 of 16x16 or 1x2 of 16x32).
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrW>
inline void lm_head_f32_tiled_impl(
    threadgroup LmPanelTgStorage& tg,
    PtrX x_in,
    PtrW w_in,
    device float* logits_out,
    thread const LmHeadDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t v_tile_start = tgid.x * kLmPanelBN;
  const uint32_t m_tile_start = tgid.y * kLmPanelBM;
  if (v_tile_start >= desc.V || m_tile_start >= desc.M || desc.K == 0u) {
    return;
  }
  const uint32_t m_valid = min(kLmPanelBM, desc.M - m_tile_start);
  const uint32_t v_valid = min(kLmPanelBN, desc.V - v_tile_start);
  const bool is_bf16 = (desc.io_is_bf16 != 0u);

  // 4 simdgroups split BN = 64 into 4 x 16 cols (or 2 x 32 on MPP with 2 SGs active per 32-col).
  // Use 4 non-overlapping 16x16 output subtiles so ALL 4 simdgroups work in parallel!
  const uint32_t sg_v_off = sg * 16u;

#if MTPLX_HAS_METAL4_MPP && MTPLX_HAS_BFLOAT
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  if (is_bf16) {
    auto tA_bf = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>(
        &tg.x.bf[0], extents<int, 32, 16>());
    auto tB_bf = tensor<threadgroup bfloat, extents<int, 32, 16>, tensor_inline>(
        &tg.w.bf[sg_v_off * kLmPanelBK], extents<int, 32, 16>());
    auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tA_bf), decltype(tB_bf), float>();
    #pragma unroll
    for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        ct_acc[i] = 0.0f;
      }
    }

    for (uint32_t k0 = 0u; k0 < desc.K; k0 += kLmPanelBK) {
      #pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t local_m = sg * 4u + r;
        const uint32_t gk = k0 + lane;
        uint16_t raw = 0u;
        if (local_m < m_valid && gk < desc.K) {
          raw = x_in[uint64_t(m_tile_start + local_m) * uint64_t(desc.K) + uint64_t(gk)];
        }
        tg.x.bf[local_m * kLmPanelBK + lane] = as_type<bfloat>(raw);
      }
      #pragma unroll
      for (uint32_t r = 0u; r < 16u; ++r) {
        const uint32_t local_v = sg * 16u + r;
        const uint32_t gk = k0 + lane;
        uint16_t raw = 0u;
        if (local_v < v_valid && gk < desc.K) {
          raw = w_in[uint64_t(v_tile_start + local_v) * uint64_t(desc.K) + uint64_t(gk)];
        }
        tg.w.bf[local_v * kLmPanelBK + lane] = as_type<bfloat>(raw);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mm.run(tA_bf, tB_bf, ct_acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        const auto coord = ct_acc.get_multidimensional_index(i);
        const uint32_t local_v = sg_v_off + uint32_t(coord[0]);
        const uint32_t local_m = uint32_t(coord[1]);
        if (local_m < m_valid && local_v < v_valid) {
          logits_out[uint64_t(m_tile_start + local_m) * uint64_t(desc.V) +
                     uint64_t(v_tile_start + local_v)] = ct_acc[i];
        }
      }
    }
    return;
  }

  auto tA_h = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(
      &tg.x.h[0], extents<int, 32, 16>());
  auto tB_h = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(
      &tg.w.h[sg_v_off * kLmPanelBK], extents<int, 32, 16>());
  auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tA_h), decltype(tB_h), float>();
  #pragma unroll
  for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      ct_acc[i] = 0.0f;
    }
  }

  for (uint32_t k0 = 0u; k0 < desc.K; k0 += kLmPanelBK) {
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t local_m = sg * 4u + r;
      const uint32_t gk = k0 + lane;
      uint16_t raw = 0u;
      if (local_m < m_valid && gk < desc.K) {
        raw = x_in[uint64_t(m_tile_start + local_m) * uint64_t(desc.K) + uint64_t(gk)];
      }
      tg.x.h[local_m * kLmPanelBK + lane] = as_type<half>(raw);
    }
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_v = sg * 16u + r;
      const uint32_t gk = k0 + lane;
      uint16_t raw = 0u;
      if (local_v < v_valid && gk < desc.K) {
        raw = w_in[uint64_t(v_tile_start + local_v) * uint64_t(desc.K) + uint64_t(gk)];
      }
      tg.w.h[local_v * kLmPanelBK + lane] = as_type<half>(raw);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mm.run(tA_h, tB_h, ct_acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      const auto coord = ct_acc.get_multidimensional_index(i);
      const uint32_t local_v = sg_v_off + uint32_t(coord[0]);
      const uint32_t local_m = uint32_t(coord[1]);
      if (local_m < m_valid && local_v < v_valid) {
        logits_out[uint64_t(m_tile_start + local_m) * uint64_t(desc.V) +
                   uint64_t(v_tile_start + local_v)] = ct_acc[i];
      }
    }
  }
#else
#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(
      &tg.x[0], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup half, extents<int, 32, 16>, tensor_inline>(
      &tg.w[sg_v_off * kLmPanelBK], extents<int, 32, 16>());

  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  #pragma unroll
  for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      ct_acc[i] = 0.0f;
    }
  }
#else
  float acc_reg[2][2][2];  // 16 rows (2x8) x 16 cols (2x8) x 2 elems/lane
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 2u; ++tn) {
      acc_reg[tm][tn][0] = 0.0f;
      acc_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = 0u; k0 < desc.K; k0 += kLmPanelBK) {
    // Load & power-of-two rescale X[16, 32] (4 SGs x 4 rows = 16 rows).
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t local_m = sg * 4u + r;
      const uint32_t gk = k0 + lane;
      float xv = 0.0f;
      if (local_m < m_valid && gk < desc.K) {
        xv = nc_load16(x_in, uint64_t(m_tile_start + local_m) * uint64_t(desc.K) + uint64_t(gk), is_bf16);
      }
      float x_scale = 1.0f;
      float inv_x = 1.0f;
      if (is_bf16) {
        const float xmax = simd_max(fabs(xv));
        nc_pow2_scale_pair(xmax, x_scale, inv_x);
      }
      tg.x[local_m * kLmPanelBK + lane] = half(xv * inv_x);
      if (lane == 0u) {
        tg.x_scale[local_m] = x_scale;
      }
    }

    // Load & power-of-two rescale W[64, 32] (4 SGs x 16 rows = 64 rows).
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_v = sg * 16u + r;
      const uint32_t gk = k0 + lane;
      float wv = 0.0f;
      if (local_v < v_valid && gk < desc.K) {
        wv = nc_load16(w_in, uint64_t(v_tile_start + local_v) * uint64_t(desc.K) + uint64_t(gk), is_bf16);
      }
      float w_scale = 1.0f;
      float inv_w = 1.0f;
      if (is_bf16) {
        const float wmax = simd_max(fabs(wv));
        nc_pow2_scale_pair(wmax, w_scale, inv_w);
      }
      tg.w[local_v * kLmPanelBK + lane] = half(wv * inv_w);
      if (lane == 0u) {
        tg.w_scale[local_v] = w_scale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        const auto coord = ct_acc.get_multidimensional_index(i);
        const uint32_t local_v = sg_v_off + uint32_t(coord[0]);
        const uint32_t local_m = uint32_t(coord[1]);
        ct_acc[i] = fma(tg.x_scale[local_m] * tg.w_scale[local_v], ct_tile[i], ct_acc[i]);
      }
    }
#else
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
      const uint32_t m_off = tm * 8u;
      #pragma unroll
      for (uint32_t tn = 0u; tn < 2u; ++tn) {
        const uint32_t v_off = sg_v_off + tn * 8u;
        simdgroup_float8x8 c_blk = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint32_t kk = 0u; kk < kLmPanelBK; kk += 8u) {
          simdgroup_half8x8 a_blk;
          simdgroup_half8x8 b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kLmPanelBK + kk], kLmPanelBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.w[v_off * kLmPanelBK + kk], kLmPanelBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t local_m = m_off + (flat >> 3);
          const uint32_t local_v = v_off + (flat & 7u);
          acc_reg[tm][tn][e] = fma(
              tg.x_scale[local_m] * tg.w_scale[local_v],
              tg.c8x8[sg * 64u + flat],
              acc_reg[tm][tn][e]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0u; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      const auto coord = ct_acc.get_multidimensional_index(i);
      const uint32_t local_v = sg_v_off + uint32_t(coord[0]);
      const uint32_t local_m = uint32_t(coord[1]);
      if (local_m < m_valid && local_v < v_valid) {
        logits_out[uint64_t(m_tile_start + local_m) * uint64_t(desc.V) +
                   uint64_t(v_tile_start + local_v)] = ct_acc[i];
      }
    }
  }
#else
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 2u; ++tn) {
      #pragma unroll
      for (uint32_t e = 0u; e < 2u; ++e) {
        const uint32_t flat = lane + e * 32u;
        const uint32_t local_m = tm * 8u + (flat >> 3);
        const uint32_t local_v = sg_v_off + tn * 8u + (flat & 7u);
        if (local_m < m_valid && local_v < v_valid) {
          logits_out[uint64_t(m_tile_start + local_m) * uint64_t(desc.V) +
                     uint64_t(v_tile_start + local_v)] = acc_reg[tm][tn][e];
        }
      }
    }
  }
#endif
#endif
}

// ---------------------------------------------------------------------------
// A SIMD group owns a 64-entry list, ranks 0..31 and 32..63 in two pairs
// per lane. Lower IDs win ties, with the -1 sentinel ordered last.
struct Ranked64 {
  Candidate first, second;
};

inline bool nc_better(Candidate a, Candidate b) {
  return a.value > b.value || (a.value == b.value && uint(a.id) < uint(b.id));
}

inline Candidate nc_exchange(Candidate a, ushort distance, uint lane, bool descending) {
  const Candidate b = {simd_shuffle_xor(a.value, distance), simd_shuffle_xor(a.id, distance)};
  const bool keep_best = ((lane & distance) == 0u) == descending;
  return (nc_better(a, b) == keep_best) ? a : b;
}

// Finish a bitonic sequence of length 64, descending.
inline Ranked64 nc_finish64(Candidate a, Candidate b, uint lane) {
  const bool keep_a = nc_better(a, b);
  Ranked64 result = {keep_a ? a : b, keep_a ? b : a};
  #pragma unroll
  for (ushort d = 16u; d > 0u; d >>= 1) {
    result.first = nc_exchange(result.first, d, lane, true);
    result.second = nc_exchange(result.second, d, lane, true);
  }
  return result;
}

inline Ranked64 nc_sort64(Candidate a, Candidate b, uint lane) {
  #pragma unroll
  for (ushort k = 2u; k <= 32u; k <<= 1) {
    #pragma unroll
    for (ushort d = k >> 1; d > 0u; d >>= 1) {
      a = nc_exchange(a, d, lane, (lane & k) == 0u);
      b = nc_exchange(b, d, lane, ((lane + 32u) & k) == 0u);
    }
  }
  return nc_finish64(a, b, lane);
}

// Pair the best of one list with the worst of the other. The winning half
// contains all of the combined top 64 and is itself bitonic.
inline Ranked64 nc_keep64(Ranked64 a, Candidate rev0, Candidate rev1, uint lane) {
  return nc_finish64(nc_better(a.first, rev0) ? a.first : rev0,
                     nc_better(a.second, rev1) ? a.second : rev1, lane);
}

inline Candidate nc_reverse(Candidate a) {
  return {simd_shuffle_xor(a.value, 31u), simd_shuffle_xor(a.id, 31u)};
}

inline Ranked64 nc_reduce_lists(threadgroup ShortlistMergeTgStorage& tg,
                                Ranked64 list, uint sg, uint lane) {
  if (sg >= 2u) {
    tg.lists[sg - 2u][lane] = list.first;
    tg.lists[sg - 2u][lane + 32u] = list.second;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < 2u) {
    list = nc_keep64(list, tg.lists[sg][63u - lane], tg.lists[sg][31u - lane], lane);
    if (sg == 1u) {
      tg.lists[2][lane] = list.first;
      tg.lists[2][lane + 32u] = list.second;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    list = nc_keep64(list, tg.lists[2][63u - lane], tg.lists[2][31u - lane], lane);
  }
  return list;
}

inline Candidate nc_candidate(float value, uint id) {
  return as_type<uint>(value) != 0xff800000u && !is_nan_f32(value)
             ? Candidate{value, int32_t(id)} : Candidate{-INFINITY, -1};
}

// One Q4 query, 3072 columns, groups of 64. Each SIMD group owns 64
// contiguous tokens. A lane keeps two adjacent scores through the sort,
// without staging scores in shared memory or waiting for the other groups.
template <bool BF16, typename PtrX, typename PtrWQ, typename PtrSc, typename PtrBi>
inline float2 nc_scan_q4_single(
    threadgroup float* x_sum, PtrX x, PtrWQ w, PtrSc scales, PtrBi biases,
    uint v_base, uint sg, uint lane) {
  constexpr uint groups = 3072u / 64u, words = 3072u / 8u;
  for (uint g = sg; g < groups; g += 4u) {
    const uint i = g * 64u + lane;
    const float s = simd_sum(nc_load16(x, i, BF16) + nc_load16(x, i + 32u, BF16));
    if (lane == 0u) x_sum[g] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sum0 = x_sum[lane];
  const float sum1 = lane < 16u ? x_sum[lane + 32u] : 0.0f;

  float2 pair = 0.0f;
  for (uint i = 0u; i < 16u; ++i) {
    const uint64_t row = v_base + 64u * sg + 4u * i;
    const uint64_t meta = row * groups;
    float4 acc = 0.0f;
    #pragma clang loop unroll_count(2)
    for (uint wi = lane; wi < words; wi += 32u) {
      ushort4 lo, hi;
      __builtin_memcpy(&lo, x + 8u * wi, sizeof(lo));
      __builtin_memcpy(&hi, x + 8u * wi + 4u, sizeof(hi));
      const float4 a = BF16 ? as_type<float4>(uint4(lo) << 16u) : float4(as_type<half4>(lo));
      const float4 b = BF16 ? as_type<float4>(uint4(hi) << 16u) : float4(as_type<half4>(hi));
      #pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        // Split all four bytes together, then restore the original dot order.
        const uint word = w[(row + r) * words + wi];
        const float4 e = float4(as_type<uchar4>(word & 0x0f0f0f0fu));
        const float4 o = float4(as_type<uchar4>((word >> 4u) & 0x0f0f0f0fu));
        const float dot8 = dot(float4(e.x, o.x, e.y, o.y), a)
                         + dot(float4(e.z, o.z, e.w, o.w), b);
        acc[r] = fma(nc_load16(scales, meta + r * groups + (wi >> 3u), BF16), dot8, acc[r]);
      }
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint64_t g = meta + r * groups + lane;
      float bias = fma(nc_load16(biases, g, BF16), sum0, 0.0f);
      if (lane < 16u) bias = fma(nc_load16(biases, g + 32u, BF16), sum1, bias);
      acc[r] = simd_sum(acc[r] + bias);
    }
    if ((lane >> 1u) == i) pair = (lane & 1u) ? acc.zw : acc.xy;
  }
  return pair;
}

// Share each activation vector across neighboring vocabulary rows. During
// block drafting, also share each decoded weight across two queries. The
// lane-to-word mapping, FP32 dots, FMA order and bias reduction are unchanged.
template <uint Bits, uint Queries, typename PtrX, typename PtrWQ, typename PtrSc, typename PtrBi>
inline void nc_scan_tile(
    threadgroup ShortlistTileTgStorage& tg,
    PtrX x_in, PtrWQ w_packed, PtrSc scales, PtrBi biases,
    thread const ShortlistTileDesc& desc,
    uint m, uint v_base, uint sg, uint lane) {
  constexpr uint values_per_word = 32u / Bits;
  constexpr uint vectors = values_per_word / 4u;
  constexpr uint rows = Bits / Queries;
  const uint words = desc.K / values_per_word;
  const uint groups = desc.K / desc.group_size;
  const uint group_shift = desc.group_size == 64u ? 6u : 5u;
  const bool bf16 = desc.io_is_bf16 != 0u;
  const uint valid = min(kShortlistVTile, desc.V - v_base);

  for (uint g = sg; g < groups; g += 4u) {
    #pragma unroll
    for (uint q = 0u; q < Queries; ++q) {
      const uint64_t off = uint64_t(m + q) * desc.K + g * desc.group_size + lane;
      float part = nc_load16(x_in, off, bf16);
      if (desc.group_size == 64u) {
        part += nc_load16(x_in, off + 32u, bf16);
      }
      const float total = simd_sum(part);
      if (lane == 0u) {
        tg.x_sum[q][g] = total;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint local = sg * rows; local < valid; local += 4u * rows) {
    uint64_t w_base[rows], sb_base[rows];
    #pragma unroll
    for (uint r = 0u; r < rows; ++r) {
      const uint64_t v = v_base + min(local + r, valid - 1u);
      w_base[r] = v * words;
      sb_base[r] = v * groups;
    }
    float acc[Queries][rows] = {};
    for (uint wi = lane; wi < words; wi += 32u) {
      const uint k = wi * values_per_word;
      const uint g = k >> group_shift;
      float4 x[Queries][vectors];
      #pragma unroll
      for (uint q = 0u; q < Queries; ++q) {
        const uint64_t off = uint64_t(m + q) * desc.K + k;
        #pragma unroll
        for (uint j = 0u; j < vectors; ++j) {
          const uint64_t i = off + j * 4u;
          const ushort4 raw(x_in[i], x_in[i + 1u], x_in[i + 2u], x_in[i + 3u]);
          x[q][j] = bf16 ? as_type<float4>(uint4(raw) << 16u) : float4(as_type<half4>(raw));
        }
      }
      #pragma unroll
      for (uint r = 0u; r < rows; ++r) {
        const uint word = w_packed[w_base[r] + wi];
        const float scale = nc_load16(scales, sb_base[r] + g, bf16);
        float sums[Queries] = {};
        #pragma unroll
        for (uint j = 0u; j < vectors; ++j) {
          const uint4 shifts = (uint4(0u, 1u, 2u, 3u) + 4u * j) * Bits;
          const float4 weights = float4((uint4(word) >> shifts) & ((1u << Bits) - 1u));
          #pragma unroll
          for (uint q = 0u; q < Queries; ++q) {
            sums[q] += dot(weights, x[q][j]);
          }
        }
        #pragma unroll
        for (uint q = 0u; q < Queries; ++q) {
          acc[q][r] = fma(scale, sums[q], acc[q][r]);
        }
      }
    }

    float bias_acc[Queries][rows] = {};
    for (uint g = lane; g < groups; g += 32u) {
      #pragma unroll
      for (uint r = 0u; r < rows; ++r) {
        const float bias = nc_load16(biases, sb_base[r] + g, bf16);
        #pragma unroll
        for (uint q = 0u; q < Queries; ++q) {
          bias_acc[q][r] = fma(bias, tg.x_sum[q][g], bias_acc[q][r]);
        }
      }
    }
    #pragma unroll
    for (uint q = 0u; q < Queries; ++q) {
      #pragma unroll
      for (uint r = 0u; r < rows; ++r) {
        const float score = simd_sum(acc[q][r] + bias_acc[q][r]);
        if (lane == 0u) {
          tg.scores[q][local + r] = score;
        }
      }
    }
  }
}

// 128 threads per 256-row tile and query pair. Odd tails use a single scan.
template <typename PtrX, typename PtrWQ, typename PtrSc, typename PtrBi>
inline void lm_head_shortlist_q24_tile_impl(
    threadgroup ShortlistTileTgStorage& tg,
    PtrX x_in, PtrWQ w_packed, PtrSc scales, PtrBi biases,
    device float* tile_vals, device int32_t* tile_ids,
    thread const ShortlistTileDesc& desc,
    uint2 tgid, uint sg, uint lane) {
  const uint m = 2u * tgid.y;
  const uint v_base = tgid.x * kShortlistVTile;
  if (tgid.x >= desc.num_tiles || v_base >= desc.V || m >= desc.M ||
      (desc.group_size != 32u && desc.group_size != 64u) ||
      desc.K / desc.group_size > kShortlistMaxGroups) {
    return;
  }
  const uint queries = min(2u, desc.M - m);
  const uint count = min(kShortlistVTile, desc.V - v_base);
  const bool single = queries == 1u && desc.bits == 4u && desc.K == 3072u &&
                      desc.group_size == 64u && count == kShortlistVTile;
  float2 pair;
  if (single) {
    // This path skips the pre-sort barrier. Its sums use the spare
    // score buffer so early finishers can safely start merging.
    const auto x = x_in + uint64_t(m) * desc.K;
    pair = desc.io_is_bf16
        ? nc_scan_q4_single<true>(tg.scores[0], x, w_packed, scales, biases, v_base, sg, lane)
        : nc_scan_q4_single<false>(tg.scores[0], x, w_packed, scales, biases, v_base, sg, lane);
  } else {
    if (desc.bits == 4u) {
      if (queries == 2u) {
        nc_scan_tile<4, 2>(tg, x_in, w_packed, scales, biases, desc, m, v_base, sg, lane);
      } else {
        nc_scan_tile<4, 1>(tg, x_in, w_packed, scales, biases, desc, m, v_base, sg, lane);
      }
    } else if (queries == 2u) {
      nc_scan_tile<2, 2>(tg, x_in, w_packed, scales, biases, desc, m, v_base, sg, lane);
    } else {
      nc_scan_tile<2, 1>(tg, x_in, w_packed, scales, biases, desc, m, v_base, sg, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint R = min(desc.top_r, kShortlistMaxR);
  const uint i = sg * 64u + (single ? 2u * lane : lane);
  const uint j = i + (single ? 1u : 32u);
  for (uint q = 0u; q < queries; ++q) {
    if (!single) {
      pair.x = i < count ? tg.scores[q][i] : -INFINITY;
      pair.y = j < count ? tg.scores[q][j] : -INFINITY;
    }
    const Candidate a = nc_candidate(pair.x, v_base + i);
    const Candidate b = nc_candidate(pair.y, v_base + j);
    const Ranked64 best = nc_reduce_lists(tg.merge, nc_sort64(a, b, lane), sg, lane);
    if (sg == 0u) {
      const uint64_t dst = (uint64_t(m + q) * desc.num_tiles + tgid.x) * R + lane;
      if (lane < R) {
        tile_vals[dst] = best.first.value;
        tile_ids[dst] = best.first.id;
      }
      if (lane + 32u < R) {
        tile_vals[dst + 32u] = best.second.value;
        tile_ids[dst + 32u] = best.second.id;
      }
    }
  }
}

// Rank by the flat position in the sorted tiles. This resolves equal scores
// by ascending token ID both across tiles and within each tile.
template <typename PtrVals>
inline Candidate nc_tile_entry(PtrVals vals, uint64_t src, int base, uint rank, uint R) {
  const uint pos = uint(base) + rank;
  return nc_candidate(base >= 0 && rank < R ? vals[src + pos] : -INFINITY, pos);
}

// One group per query. Rank tile heads in registers in four independent streams,
// then merge just the 64 winning lists. No discarded tile can contain a winner,
// since its head already has 64 predecessors. Tile order breaks ties globally.
template <typename PtrVals, typename PtrIds>
inline void lm_head_shortlist_merge_impl(
    threadgroup ShortlistMergeTgStorage& tg,
    PtrVals tile_vals, PtrIds tile_ids,
    device int32_t* out_ids, device float* out_vals,
    thread const ShortlistMergeDesc& desc,
    uint m, uint sg, uint lane) {
  if (m >= desc.M || desc.num_tiles == 0u || desc.top_r == 0u) {
    return;
  }
  const uint R = min(desc.top_r, kShortlistMaxR);
  const uint64_t src = uint64_t(m) * desc.num_tiles * R;
  const uint64_t dst = uint64_t(m) * R;
  Ranked64 best = {{-INFINITY, -1}, {-INFINITY, -1}};
  for (uint base = sg * 64u; base < desc.num_tiles; base += 256u) {
    const uint i = base + lane;
    const uint64_t offset = src + uint64_t(i) * R;
    const Candidate a = nc_candidate(i < desc.num_tiles ? tile_vals[offset] : -INFINITY, i * R);
    const Candidate b = nc_candidate(i + 32u < desc.num_tiles ? tile_vals[offset + 32u * R]
                                                             : -INFINITY, (i + 32u) * R);
    const Ranked64 chunk = nc_sort64(a, b, lane);
    best = base < 256u ? chunk : nc_keep64(best, nc_reverse(chunk.second), nc_reverse(chunk.first), lane);
  }
  best = nc_reduce_lists(tg, best, sg, lane);
  if (sg != 0u) {
    return;
  }

  // Only a tile whose runner-up beats the current cutoff can contribute
  // another token. Merge its entire sorted tail at once, excluding the head.
  Candidate a = nc_tile_entry(tile_vals, src, best.first.id, 1u, R);
  Candidate b = nc_tile_entry(tile_vals, src, best.second.id, 1u, R);
  for (uint i = 1u; i < R; ++i) {
    const Candidate next = nc_better(a, b) ? a : b;
    const float peak = simd_max(next.value);
    const uint winner = simd_min(next.value == peak ? uint(next.id) : ~0u);
    const Candidate end = R <= 32u ? best.first : best.second;
    const ushort last = ushort((R - 1u) & 31u);
    const Candidate cutoff = {simd_shuffle(end.value, last), simd_shuffle(end.id, last)};
    if (winner == ~0u || !nc_better(Candidate{peak, int(winner)}, cutoff)) break;
    if (uint(a.id) == winner) a = {-INFINITY, -1};
    if (uint(b.id) == winner) b = {-INFINITY, -1};
    const int base = int(winner - 1u);
    best = nc_keep64(best, nc_tile_entry(tile_vals, src, base, 64u - lane, R),
                     nc_tile_entry(tile_vals, src, base, 32u - lane, R), lane);
  }

  #pragma unroll
  for (uint j = 0u; j < 2u; ++j) {
    const uint rank = lane + j * 32u;
    if (rank < R) {
      const Candidate c = j == 0u ? best.first : best.second;
      out_ids[dst + rank] = c.id < 0 ? -1 : tile_ids[src + uint(c.id)];
      out_vals[dst + rank] = c.value;
    }
  }
}

// ---------------------------------------------------------------------------
// Impl 4: Exact Top-R FP32 Rerank Against Full BF16/FP16 Output Weight
// Reads ONLY R (e.g. 32) rows of output.weight (~192 KiB!) to compute bit-exact
// FP32 logits for the draft shortlist candidates!
// Grid: ceil(top_r / 4) x M x 1, TG: 128 threads (4 SGs = 4 candidates/TG).
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrW, typename PtrIds>
inline void lm_head_exact_rerank_impl(
    PtrX x_in,
    PtrW w_full,
    PtrIds cand_ids,
    device float* exact_logits,
    thread const ExactRerankDesc& desc,
    uint2 tgid,
    uint sg,
    uint lane) {
  const uint32_t r = tgid.x * 4u + sg;
  const uint32_t m = tgid.y;
  if (r >= desc.top_r || m >= desc.M) {
    return;
  }
  const int32_t vid = cand_ids[uint64_t(m) * uint64_t(desc.top_r) + uint64_t(r)];
  if (vid < 0 || uint32_t(vid) >= desc.V) {
    if (lane == 0u) {
      exact_logits[uint64_t(m) * uint64_t(desc.top_r) + uint64_t(r)] = -INFINITY;
    }
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const uint64_t x_off = uint64_t(m) * uint64_t(desc.K);
  const uint64_t w_off = uint64_t(vid) * uint64_t(desc.K);

  float acc = 0.0f;
  for (uint32_t k0 = 0u; k0 < desc.K; k0 += 128u) {
    const uint32_t k_lane = k0 + lane * 4u;
    if (k_lane + 4u <= desc.K) {
      const float4 xv = float4(
          nc_load16(x_in, x_off + uint64_t(k_lane + 0u), is_bf16),
          nc_load16(x_in, x_off + uint64_t(k_lane + 1u), is_bf16),
          nc_load16(x_in, x_off + uint64_t(k_lane + 2u), is_bf16),
          nc_load16(x_in, x_off + uint64_t(k_lane + 3u), is_bf16));
      const float4 wv = float4(
          nc_load16(w_full, w_off + uint64_t(k_lane + 0u), is_bf16),
          nc_load16(w_full, w_off + uint64_t(k_lane + 1u), is_bf16),
          nc_load16(w_full, w_off + uint64_t(k_lane + 2u), is_bf16),
          nc_load16(w_full, w_off + uint64_t(k_lane + 3u), is_bf16));
      acc += dot(xv, wv);
    } else {
      for (uint32_t k = k_lane; k < desc.K && k < k_lane + 4u; ++k) {
        acc = fma(nc_load16(x_in, x_off + uint64_t(k), is_bf16),
                  nc_load16(w_full, w_off + uint64_t(k), is_bf16),
                  acc);
      }
    }
  }
  const float sum = simd_sum(acc);
  if (lane == 0u) {
    exact_logits[uint64_t(m) * uint64_t(desc.top_r) + uint64_t(r)] = sum;
  }
}

}  // namespace nemochonk_lm

// --- MTPLX_STANDALONE_ENTRY_POINTS ---

kernel void nemochonk_lm_head_f32_decode(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint16_t* w_in [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant nemochonk_lm::LmHeadDesc& desc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_lm::LmHeadDesc d = desc;
  nemochonk_lm::lm_head_f32_decode_impl(x_in, w_in, logits_out, d, tgid, sg, lane);
}

#if MTPLX_HAS_METAL4_MPP && MTPLX_HAS_BFLOAT
// 32 threadgroups of 160 threads (four loaders and one accumulator).
kernel void nemochonk_lm_head_f32_router(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint16_t* w_in [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant nemochonk_lm::LmHeadDesc& desc [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_lm::RouterPanels tg;
  if (desc.io_is_bf16) {
    nemochonk_lm::lm_head_f32_router_impl(
        tg, reinterpret_cast<const device bfloat*>(x_in), reinterpret_cast<const device bfloat*>(w_in),
        logits_out, desc.M, group, sg, lane);
  } else {
    nemochonk_lm::lm_head_f32_router_impl(
        tg, reinterpret_cast<const device half*>(x_in), reinterpret_cast<const device half*>(w_in),
        logits_out, desc.M, group, sg, lane);
  }
}
#endif

kernel void nemochonk_lm_head_f32_tiled(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint16_t* w_in [[buffer(1)]],
    device float* logits_out [[buffer(2)]],
    constant nemochonk_lm::LmHeadDesc& desc [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_lm::LmPanelTgStorage tg;
  nemochonk_lm::LmHeadDesc d = desc;
  nemochonk_lm::lm_head_f32_tiled_impl(tg, x_in, w_in, logits_out, d, tgid, sg, lane);
}

kernel void nemochonk_lm_head_shortlist_q24_tile(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint32_t* w_packed [[buffer(1)]],
    const device uint16_t* scales [[buffer(2)]],
    const device uint16_t* biases [[buffer(3)]],
    device float* tile_vals [[buffer(4)]],
    device int32_t* tile_ids [[buffer(5)]],
    constant nemochonk_lm::ShortlistTileDesc& desc [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_lm::ShortlistTileTgStorage tg;
  nemochonk_lm::ShortlistTileDesc d = desc;
  nemochonk_lm::lm_head_shortlist_q24_tile_impl(
      tg, x_in, w_packed, scales, biases, tile_vals, tile_ids, d, tgid, sg, lane);
}

kernel void nemochonk_lm_head_shortlist_merge(
    const device float* tile_vals [[buffer(0)]],
    const device int32_t* tile_ids [[buffer(1)]],
    device int32_t* out_ids [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant nemochonk_lm::ShortlistMergeDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_lm::ShortlistMergeTgStorage tg;
  nemochonk_lm::ShortlistMergeDesc d = desc;
  nemochonk_lm::lm_head_shortlist_merge_impl(
      tg, tile_vals, tile_ids, out_ids, out_vals, d, tgid_x, sg, lane);
}

kernel void nemochonk_lm_head_exact_rerank(
    const device uint16_t* x_in [[buffer(0)]],
    const device uint16_t* w_full [[buffer(1)]],
    const device int32_t* cand_ids [[buffer(2)]],
    device float* exact_logits [[buffer(3)]],
    constant nemochonk_lm::ExactRerankDesc& desc [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  nemochonk_lm::ExactRerankDesc d = desc;
  nemochonk_lm::lm_head_exact_rerank_impl(
      x_in, w_full, cand_ids, exact_logits, d, tgid, sg, lane);
}
