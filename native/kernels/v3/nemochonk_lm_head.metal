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
//       * Stage 1: Coarse 2-bit or 4-bit affine vocab scan (V=262,144 in V_TILE=512 chunks)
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
constant constexpr uint32_t kShortlistCacheK = 3584u;    // Caches full K=3072 in FP32 TG SRAM

// 16-entry 2-bit pair LUT (128 B in constant cache): eliminates int->float casts in inner loop.
constant constexpr float2 kU2PairLut[16] = {
    float2(0.0f, 0.0f), float2(1.0f, 0.0f), float2(2.0f, 0.0f), float2(3.0f, 0.0f),
    float2(0.0f, 1.0f), float2(1.0f, 1.0f), float2(2.0f, 1.0f), float2(3.0f, 1.0f),
    float2(0.0f, 2.0f), float2(1.0f, 2.0f), float2(2.0f, 2.0f), float2(3.0f, 2.0f),
    float2(0.0f, 3.0f), float2(1.0f, 3.0f), float2(2.0f, 3.0f), float2(3.0f, 3.0f),
};

constant constexpr float kU4Lut[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
};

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
  uint32_t num_tiles;     // ceil(V / 512)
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

// Threadgroup storage for coarse 2b/4b shortlist tile scan (17.03 KiB <= 18 KiB).
struct ShortlistTileTgStorage {
  float x_cache[kShortlistCacheK];    // 14,336 B (caches full K=3072 in FP32 SRAM once!)
  float x_sum[kShortlistMaxGroups];   //  1,024 B
  float scores[kShortlistVTile];      //  1,024 B
  int32_t sort_ids[kShortlistVTile];  //  1,024 B (parallel 256-elem bitonic top-R sort)
};                                    // Total = 17,408 B (17.00 KiB <= 18 KiB)

static_assert(sizeof(ShortlistTileTgStorage) <= kMoePanelMaxTgBytes,
              "ShortlistTileTgStorage exceeded 18 KiB ceiling");

// Threadgroup storage for streaming parallel bitonic + SIMD global top-R merge (1.5 KiB <= 18 KiB).
struct ShortlistMergeTgStorage {
  float top_val[kShortlistMaxR];      //   256 B (running top-64 tile heads)
  int32_t top_tid[kShortlistMaxR];    //   256 B
  float buf_val[128u];                //   512 B (128-tile parallel bitonic chunk/merge buffer)
  int32_t buf_tid[128u];              //   512 B
};                                    // Total = 1,536 B (1.50 KiB <= 18 KiB)

static_assert(sizeof(ShortlistMergeTgStorage) <= kMoePanelMaxTgBytes,
              "ShortlistMergeTgStorage exceeded 18 KiB ceiling");

// Strict descending value, ascending index comparator (valid >= 0 beats -1).
inline bool nc_pair_better(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia >= 0 && (ib < 0 || ia < ib));
}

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
// Impl 2: Class-B Draft-Only Coarse 2-bit / 4-bit Vocab Shortlist Tile Scan
// Computes coarse affine quantized logits across 512 vocab rows and emits the
// exact top-R winners per tile (zero global atomics!).
// Grid: num_tiles x M x 1, TG: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
template <typename PtrX, typename PtrWQ, typename PtrSc, typename PtrBi>
inline void lm_head_shortlist_q24_tile_impl(
    threadgroup ShortlistTileTgStorage& tg,
    PtrX x_in,
    PtrWQ w_packed,
    PtrSc scales,
    PtrBi biases,
    device float* tile_vals,
    device int32_t* tile_ids,
    thread const ShortlistTileDesc& desc,
    uint2 tgid,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t tile_idx = tgid.x;
  const uint32_t m = tgid.y;
  if (tile_idx >= desc.num_tiles || m >= desc.M || desc.group_size == 0u) {
    return;
  }
  const bool is_bf16 = (desc.io_is_bf16 != 0u);
  const uint32_t v_base = tile_idx * kShortlistVTile;
  const uint32_t v_valid = (v_base < desc.V) ? min(kShortlistVTile, desc.V - v_base) : 0u;
  const uint32_t num_groups = desc.K / desc.group_size;
  const uint32_t words_per_row = (desc.K * desc.bits) >> 5;
  const uint64_t x_row_off = uint64_t(m) * uint64_t(desc.K);

  const bool use_x_cache = (desc.K <= kShortlistCacheK);
  if (use_x_cache) {
    for (uint32_t k = lid; k < desc.K; k += 128u) {
      tg.x_cache[k] = nc_load16(x_in, x_row_off + uint64_t(k), is_bf16);
    }
  }
  // Initialize scores to -INFINITY for partial tail tiles.
  for (uint32_t i = lid; i < kShortlistVTile; i += 128u) {
    tg.scores[i] = -INFINITY;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Precompute per-group x_sum once per TG so bias * sum(x_group) is folded outside inner loop.
  for (uint32_t g = sg; g < num_groups && g < kShortlistMaxGroups; g += 4u) {
    float gsum = 0.0f;
    const uint32_t k_start = g * desc.group_size;
    for (uint32_t d = lane; d < desc.group_size; d += 32u) {
      gsum += use_x_cache ? tg.x_cache[k_start + d]
                          : nc_load16(x_in, x_row_off + uint64_t(k_start + d), is_bf16);
    }
    const float tot = simd_sum(gsum);
    if (lane == 0u) {
      tg.x_sum[g] = tot;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Compute coarse 2-bit or 4-bit affine dot products for all v_valid rows in this 256-row tile.
  // Reading float4 vectors from TG SRAM + constant LUT eliminates int->float casts & device x loads!
  const uint32_t vals_per_word = (desc.bits == 2u) ? 16u : 8u;
  const threadgroup float4* x4_cache = reinterpret_cast<const threadgroup float4*>(&tg.x_cache[0]);
  for (uint32_t lv = sg; lv < v_valid; lv += 4u) {
    const uint32_t gv = v_base + lv;
    const uint64_t w_row = uint64_t(gv) * uint64_t(words_per_row);
    const uint64_t sb_row = uint64_t(gv) * uint64_t(num_groups);
    float acc = 0.0f;

    if (desc.bits == 2u) {
      for (uint32_t wi = lane; wi < words_per_row; wi += 32u) {
        const uint32_t word = w_packed[w_row + uint64_t(wi)];
        const uint32_t k_start = wi * 16u;
        const uint32_t g = k_start / desc.group_size;
        const float sc = nc_load16(scales, sb_row + uint64_t(g), is_bf16);
        const float4 w0 = float4(kU2PairLut[word & 0xFu], kU2PairLut[(word >> 4) & 0xFu]);
        const float4 w1 = float4(kU2PairLut[(word >> 8) & 0xFu], kU2PairLut[(word >> 12) & 0xFu]);
        const float4 w2 = float4(kU2PairLut[(word >> 16) & 0xFu], kU2PairLut[(word >> 20) & 0xFu]);
        const float4 w3 = float4(kU2PairLut[(word >> 24) & 0xFu], kU2PairLut[(word >> 28) & 0xFu]);
        float qdot;
        if (use_x_cache) {
          const uint32_t x4_i = wi * 4u;
          qdot = dot(w0, x4_cache[x4_i + 0u]) + dot(w1, x4_cache[x4_i + 1u]) +
                 dot(w2, x4_cache[x4_i + 2u]) + dot(w3, x4_cache[x4_i + 3u]);
        } else {
          const float4 x0 = float4(
              nc_load16(x_in, x_row_off + uint64_t(k_start + 0u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 1u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 2u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 3u), is_bf16));
          const float4 x1 = float4(
              nc_load16(x_in, x_row_off + uint64_t(k_start + 4u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 5u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 6u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 7u), is_bf16));
          const float4 x2 = float4(
              nc_load16(x_in, x_row_off + uint64_t(k_start + 8u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 9u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 10u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 11u), is_bf16));
          const float4 x3 = float4(
              nc_load16(x_in, x_row_off + uint64_t(k_start + 12u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 13u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 14u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 15u), is_bf16));
          qdot = dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
        }
        acc = fma(sc, qdot, acc);
      }
    } else {
      for (uint32_t wi = lane; wi < words_per_row; wi += 32u) {
        const uint32_t word = w_packed[w_row + uint64_t(wi)];
        const uint32_t k_start = wi * vals_per_word;
        const uint32_t g = k_start / desc.group_size;
        const float sc = nc_load16(scales, sb_row + uint64_t(g), is_bf16);
        const float4 w0 = float4(
            kU4Lut[word & 0xFu],
            kU4Lut[(word >> 4) & 0xFu],
            kU4Lut[(word >> 8) & 0xFu],
            kU4Lut[(word >> 12) & 0xFu]);
        const float4 w1 = float4(
            kU4Lut[(word >> 16) & 0xFu],
            kU4Lut[(word >> 20) & 0xFu],
            kU4Lut[(word >> 24) & 0xFu],
            kU4Lut[(word >> 28) & 0xFu]);
        float qdot;
        if (use_x_cache) {
          const uint32_t x4_i = wi * 2u;
          qdot = dot(w0, x4_cache[x4_i + 0u]) + dot(w1, x4_cache[x4_i + 1u]);
        } else {
          const float4 x0 = float4(
              nc_load16(x_in, x_row_off + uint64_t(k_start + 0u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 1u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 2u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 3u), is_bf16));
          const float4 x1 = float4(
              nc_load16(x_in, x_row_off + uint64_t(k_start + 4u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 5u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 6u), is_bf16),
              nc_load16(x_in, x_row_off + uint64_t(k_start + 7u), is_bf16));
          qdot = dot(w0, x0) + dot(w1, x1);
        }
        acc = fma(sc, qdot, acc);
      }
    }

    // Add fused bias * sum(x_group) across all groups in parallel across 32 lanes.
    float bias_acc = 0.0f;
    for (uint32_t g = lane; g < num_groups; g += 32u) {
      const float bi = nc_load16(biases, sb_row + uint64_t(g), is_bf16);
      bias_acc = fma(bi, tg.x_sum[g], bias_acc);
    }
    const float score = simd_sum(acc + bias_acc);
    if (lane == 0u) {
      tg.scores[lv] = score;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Extract exact top-R winners via parallel 256-element bitonic sort across all 128 threads
  // (36 parallel compare-swaps vs 64 serial lid==0 extractions / 128 barriers).
  for (uint32_t i = lid; i < kShortlistVTile; i += 128u) {
    const float sc = tg.scores[i];
    if (i < v_valid && sc > -INFINITY) {
      tg.sort_ids[i] = int32_t(i);
    } else {
      tg.scores[i] = -INFINITY;
      tg.sort_ids[i] = -1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint32_t k = 2u; k <= kShortlistVTile; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
      const uint32_t block = lid / j;
      const uint32_t rem = lid - block * j;
      const uint32_t i = block * (2u * j) + rem;
      const uint32_t p = i + j;
      const float vi = tg.scores[i];
      const int32_t ii = tg.sort_ids[i];
      const float vp = tg.scores[p];
      const int32_t ip = tg.sort_ids[p];
      const bool desc_dir = ((i & k) == 0u);
      const bool i_better = nc_pair_better(vi, ii, vp, ip);
      if (desc_dir ? (!i_better) : i_better) {
        tg.scores[i] = vp;
        tg.sort_ids[i] = ip;
        tg.scores[p] = vi;
        tg.sort_ids[p] = ii;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint32_t R = min(desc.top_r, kShortlistMaxR);
  const uint64_t dst_base =
      (uint64_t(m) * uint64_t(desc.num_tiles) + uint64_t(tile_idx)) * uint64_t(R);
  if (lid < R) {
    const int32_t gi = tg.sort_ids[lid];
    const float gv = tg.scores[lid];
    if (gi >= 0 && uint32_t(gi) < v_valid && gv > -INFINITY) {
      tile_vals[dst_base + uint64_t(lid)] = gv;
      tile_ids[dst_base + uint64_t(lid)] = int32_t(v_base + uint32_t(gi));
    } else {
      tile_vals[dst_base + uint64_t(lid)] = -INFINITY;
      tile_ids[dst_base + uint64_t(lid)] = -1;
    }
  }
}

// ---------------------------------------------------------------------------
// Impl 3: Atomic-Free Two-Phase Parallel Bitonic + SIMD Global Top-R Merge
// Phase 1: Single coalesced scan of tile heads v[t, 0] via streaming 128-wide
//          parallel bitonic merge keeps ONLY the top W = min(num_tiles, R) <= 64
//          tiles (provably no other tile can ever enter global top-R).
// Phase 2: One 32-lane simdgroup holds all <= 64 winning tiles in registers
//          (2 tiles/lane) and extracts exact top-R via simd_shuffle_down with
//          ZERO TG barriers and ONLY 1 DRAM load per extracted element!
// Grid: M x 1 x 1, TG: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
template <typename PtrVals, typename PtrIds>
inline void lm_head_shortlist_merge_impl(
    threadgroup ShortlistMergeTgStorage& tg,
    PtrVals tile_vals,
    PtrIds tile_ids,
    device int32_t* out_ids,
    device float* out_vals,
    thread const ShortlistMergeDesc& desc,
    uint tgid_x,
    uint lid,
    uint sg,
    uint lane) {
  const uint32_t m = tgid_x;
  if (m >= desc.M || desc.num_tiles == 0u || desc.top_r == 0u) {
    return;
  }
  const uint32_t R = min(desc.top_r, kShortlistMaxR);
  const uint32_t T_cnt = desc.num_tiles;
  const uint64_t in_base = uint64_t(m) * uint64_t(desc.num_tiles) * uint64_t(desc.top_r);
  const uint64_t out_base = uint64_t(m) * uint64_t(desc.top_r);

  if (lid < kShortlistMaxR) {
    tg.top_val[lid] = -INFINITY;
    tg.top_tid[lid] = -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 1: Stream all tiles in 128-tile chunks -> exact top-64 winning tiles.
  if (T_cnt <= kShortlistMaxR) {
    if (lid < T_cnt) {
      const float v0 = tile_vals[in_base + uint64_t(lid) * uint64_t(desc.top_r)];
      const bool ok0 = (v0 > -INFINITY);
      tg.top_val[lid] = ok0 ? v0 : -INFINITY;
      tg.top_tid[lid] = ok0 ? int32_t(lid) : -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    for (uint32_t c = 0u; c < T_cnt; c += 128u) {
      const uint32_t t = c + lid;
      if (t < T_cnt) {
        const float v0 = tile_vals[in_base + uint64_t(t) * uint64_t(desc.top_r)];
        const bool ok0 = (v0 > -INFINITY);
        tg.buf_val[lid] = ok0 ? v0 : -INFINITY;
        tg.buf_tid[lid] = ok0 ? int32_t(t) : -1;
      } else {
        tg.buf_val[lid] = -INFINITY;
        tg.buf_tid[lid] = -1;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Parallel bitonic sort of 128 chunk heads descending into buf[0..127].
      for (uint32_t k = 2u; k <= 128u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
          if (lid < 64u) {
            const uint32_t block = lid / j;
            const uint32_t rem = lid - block * j;
            const uint32_t i = block * (2u * j) + rem;
            const uint32_t p = i + j;
            const float vi = tg.buf_val[i];
            const int32_t ti = tg.buf_tid[i];
            const float vp = tg.buf_val[p];
            const int32_t tp = tg.buf_tid[p];
            const bool desc_dir = ((i & k) == 0u);
            const bool i_better = nc_pair_better(vi, ti, vp, tp);
            if (desc_dir ? (!i_better) : i_better) {
              tg.buf_val[i] = vp;
              tg.buf_tid[i] = tp;
              tg.buf_val[p] = vi;
              tg.buf_tid[p] = ti;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }

      if (c == 0u) {
        if (lid < kShortlistMaxR) {
          tg.top_val[lid] = tg.buf_val[lid];
          tg.top_tid[lid] = tg.buf_tid[lid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        // Form bitonic 128-sequence: [top[0..63] DESC, chunk[63..0] ASC] -> 7-step merge!
        float my_v;
        int32_t my_t;
        if (lid < 64u) {
          my_v = tg.top_val[lid];
          my_t = tg.top_tid[lid];
        } else {
          const uint32_t rev = 127u - lid;
          my_v = tg.buf_val[rev];
          my_t = tg.buf_tid[rev];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg.buf_val[lid] = my_v;
        tg.buf_tid[lid] = my_t;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint32_t j = 64u; j > 0u; j >>= 1) {
          if (lid < 64u) {
            const uint32_t block = lid / j;
            const uint32_t rem = lid - block * j;
            const uint32_t i = block * (2u * j) + rem;
            const uint32_t p = i + j;
            const float vi = tg.buf_val[i];
            const int32_t ti = tg.buf_tid[i];
            const float vp = tg.buf_val[p];
            const int32_t tp = tg.buf_tid[p];
            if (!nc_pair_better(vi, ti, vp, tp)) {
              tg.buf_val[i] = vp;
              tg.buf_tid[i] = tp;
              tg.buf_val[p] = vi;
              tg.buf_tid[p] = ti;
            }
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lid < kShortlistMaxR) {
          tg.top_val[lid] = tg.buf_val[lid];
          tg.top_tid[lid] = tg.buf_tid[lid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Phase 2: Single simdgroup register-resident merge over the <= 64 winning tiles (0 barriers!).
  if (sg != 0u) {
    return;
  }
  float v0 = tg.top_val[lane];
  int32_t t0 = tg.top_tid[lane];
  uint32_t p0 = 0u;
  float v1 = tg.top_val[lane + 32u];
  int32_t t1 = tg.top_tid[lane + 32u];
  uint32_t p1 = 0u;

  for (uint32_t r = 0u; r < R; ++r) {
    const bool pick0 = nc_pair_better(v0, t0, v1, t1);
    float best_v = pick0 ? v0 : v1;
    int32_t best_t = pick0 ? t0 : t1;
    #pragma unroll
    for (ushort off = 16u; off > 0u; off >>= 1) {
      const float ov = simd_shuffle_down(best_v, off);
      const int32_t ot = simd_shuffle_down(best_t, off);
      if (nc_pair_better(ov, ot, best_v, best_t)) {
        best_v = ov;
        best_t = ot;
      }
    }
    const float win_v = simd_broadcast_first(best_v);
    const int32_t win_t = simd_broadcast_first(best_t);

    if (win_t < 0 || !(win_v > -INFINITY)) {
      if (lane == 0u) {
        out_ids[out_base + uint64_t(r)] = -1;
        out_vals[out_base + uint64_t(r)] = -INFINITY;
      }
      continue;
    }

    if (t0 == win_t) {
      const uint64_t c_idx = in_base + uint64_t(t0) * uint64_t(desc.top_r) + uint64_t(p0);
      out_ids[out_base + uint64_t(r)] = tile_ids[c_idx];
      out_vals[out_base + uint64_t(r)] = win_v;
      p0 += 1u;
      if (p0 < desc.top_r) {
        const float nxt = tile_vals[c_idx + 1u];
        if (nxt > -INFINITY) {
          v0 = nxt;
        } else {
          v0 = -INFINITY;
          t0 = -1;
        }
      } else {
        v0 = -INFINITY;
        t0 = -1;
      }
    } else if (t1 == win_t) {
      const uint64_t c_idx = in_base + uint64_t(t1) * uint64_t(desc.top_r) + uint64_t(p1);
      out_ids[out_base + uint64_t(r)] = tile_ids[c_idx];
      out_vals[out_base + uint64_t(r)] = win_v;
      p1 += 1u;
      if (p1 < desc.top_r) {
        const float nxt = tile_vals[c_idx + 1u];
        if (nxt > -INFINITY) {
          v1 = nxt;
        } else {
          v1 = -INFINITY;
          t1 = -1;
        }
      } else {
        v1 = -INFINITY;
        t1 = -1;
      }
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
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_lm::ShortlistTileTgStorage tg;
  nemochonk_lm::ShortlistTileDesc d = desc;
  nemochonk_lm::lm_head_shortlist_q24_tile_impl(
      tg, x_in, w_packed, scales, biases, tile_vals, tile_ids, d, tgid, lid, sg, lane);
}

kernel void nemochonk_lm_head_shortlist_merge(
    const device float* tile_vals [[buffer(0)]],
    const device int32_t* tile_ids [[buffer(1)]],
    device int32_t* out_ids [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant nemochonk_lm::ShortlistMergeDesc& desc [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup nemochonk_lm::ShortlistMergeTgStorage tg;
  nemochonk_lm::ShortlistMergeDesc d = desc;
  nemochonk_lm::lm_head_shortlist_merge_impl(
      tg, tile_vals, tile_ids, out_ids, out_vals, d, tgid_x, lid, sg, lane);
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
