// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Opt-In S-Mode Only Kernel:
//   Tiered Rotated INT8 & Sub-8-Bit K5V4 KV Attention (Split-KV Ready)
//
// Standalone S-Mode module (zero impact on default lossless attention kernels).
//
// Key Mathematical Invariants:
//   1. Tiered layout in a single pass: quant_len compressed rotated prefix tokens
//      + fp16_tail_len uncompressed recent FP16/BF16 tail tokens (zero overhead
//      when quant_len == 0).
//   2. Exact FP32 online softmax max m and denominator l = sum(exp(logit_j - m))
//      computed directly from dequantized FP32 logits — NEVER reconstructed from
//      quantized P_u8 bytes (eliminates extreme-scale 2x folded-scale bug).
//   3. IEEE-754 bit-level NaN preservation (mtplx::is_nan_f32): NaNs propagate to
//      output and are never clamped to finite integer codes.
//   4. Unsigned uint8_t x uint8_t -> int32 PV accumulation (V stored bias-shifted
//      as V_i8 + 128) subtracts 128 * sum(p_u8_tile) in exact int32 PER TILE
//      before FP32 conversion (zero multi-tile 2^23 float-bit overflow).
//   5. Dual compile paths: Metal 4.0 MPP (int8_t x int8_t -> int32 for QK and
//      uint8_t x uint8_t -> int32 for PV; using signed int8_t, never plain char)
//      and portable Metal 2.3/3.1 SIMD paths.
//   6. Multi-die M5 Ultra (80+ cores, 1.2 TB/s) scaling: runtime num_splits >= 1
//      partitions KV across tgid.z into lock-free FP32 (O, m, l, nan) partials
//      merged by mtplx_smode_kv_rot_reduce (zero cross-die global atomics).

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace {

constant constexpr uint32_t kRotTileM = 16u;  // Query rows per threadgroup tile
constant constexpr uint32_t kRotTileK = 32u;  // Key tokens per tile
constant constexpr uint32_t kRotTileD = 32u;  // Head-dim chunk per MPP/SIMD step
constant constexpr uint32_t kRotMaxD = 256u;  // Supports D=128 and D=256

inline uint32_t resolve_kv_phys_token(
    uint32_t logical_tok,
    uint32_t page_size,
    const device int32_t* page_table) {
  if (page_size == 0u) {
    return logical_tok;
  }
  const uint32_t page_idx = logical_tok / page_size;
  const uint32_t page_off = logical_tok - page_idx * page_size;
  return uint32_t(page_table[page_idx]) * page_size + page_off;
}

inline void apply_wht_dispatch(thread float (&v)[8], uint32_t head_dim, ushort lane) {
  if (head_dim == 128u) {
    float v4[4] = {v[0], v[1], v[2], v[3]};
    wht_d128_inplace(v4, lane);
    v[0] = v4[0];
    v[1] = v4[1];
    v[2] = v4[2];
    v[3] = v4[3];
  } else {
    wht_d256_inplace(v, lane);
  }
}

struct SmodeKvRotTg {
  int8_t q_rot_i8[kRotTileM * kRotMaxD];        // 4,096 B (signed char / int8_t, NEVER plain char)
  int8_t kv_i8_buf[kRotTileK * kRotTileD];      // 1,024 B (K int8_t slice)
  uint8_t v_u8_buf[kRotTileK * kRotTileD];      // 1,024 B (V uint8_t = V_i8 + 128 slice)
  uint8_t p_u8[kRotTileM * kRotTileK];          //   512 B (unsigned probability weights)
  int32_t scratch_i32[kRotTileM * kRotTileK];   // 2,048 B (QK or PV exact int32 tile)
  float q_scale[kRotTileM];                     //    64 B
  float row_m[kRotTileM];                       //    64 B
  float row_l[kRotTileM];                       //    64 B
  float row_alpha[kRotTileM];                   //    64 B
  float u_scale[kRotTileM];                     //    64 B (u_max / 255.0)
  int32_t sum_p[kRotTileM];                     //    64 B (exact int32 sum of p_u8 per tile)
  uint32_t row_nan[kRotTileM];                  //    64 B (sticky IEEE-754 NaN flag per row)
  float k_scale[kRotTileK];                     //   128 B
  float v_scale[kRotTileK];                     //   128 B
  float u_tile[kRotTileM * kRotTileK];          // 2,048 B (w_j * v_scale_j for underflow residual guard)
  float w_tile[kRotTileM * kRotTileK];          // 2,048 B (exact FP32 exp(logit - m_new))
};                                              // Total = 13,568 B (13.25 KiB <= 18 KiB)

static_assert(sizeof(SmodeKvRotTg) <= kMoePanelMaxTgBytes,
              "mtplx_smode_kv_rot_int8 exceeded 18 KiB threadgroup memory ceiling");

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1: Tiered Rotated INT8 KV Attention (Opt-In S-Mode, Split-KV Capable)
//
// Grid:
//   tgid.x : kv_head    in [0, num_kv_heads)
//   tgid.y : row tile   in [0, ceil((gqa_group * q_len) / 16))
//   tgid.z : split_idx  in [0, max(num_splits, 1))
// Threadgroup: 128 threads (4 simdgroups, 4 rows per simdgroup).
//
// When num_splits <= 1: writes final normalized output directly to out.
// When num_splits > 1:  writes unnormalized partial_o / partial_m / partial_l /
//                       partial_nan (zero cross-die atomics), merged by
//                       mtplx_smode_kv_rot_reduce.
// ---------------------------------------------------------------------------
kernel void mtplx_smode_kv_rot_int8(
    const device uint16_t* q_in [[buffer(0)]],
    const device int8_t* k_rot_i8 [[buffer(1)]],
    const device float* k_scales [[buffer(2)]],
    const device uint8_t* v_rot_u8 [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device uint16_t* k_tail [[buffer(5)]],
    const device uint16_t* v_tail [[buffer(6)]],
    const device int32_t* page_table [[buffer(7)]],
    device float* out [[buffer(8)]],
    device float* partial_o [[buffer(9)]],
    device float* partial_m [[buffer(10)]],
    device float* partial_l [[buffer(11)]],
    device uint32_t* partial_nan [[buffer(12)]],
    constant MtplxSmodeKvRotDesc& desc [[buffer(13)]],
    constant uint32_t& kv_cap [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t kv_head = tgid.x;
  const uint32_t num_splits = max(desc.num_splits, 1u);
  const uint32_t split_idx = tgid.z;
  if (kv_head >= desc.num_kv_heads || desc.num_kv_heads == 0u || split_idx >= num_splits) {
    return;
  }
  if (desc.head_dim != 128u && desc.head_dim != 256u) {
    return;
  }

  const uint32_t gqa_group = desc.num_q_heads / desc.num_kv_heads;
  const uint32_t total_rows = gqa_group * desc.q_len;
  const uint32_t row_base = tgid.y * kRotTileM;
  if (row_base >= total_rows) {
    return;
  }

  const uint32_t m_valid = min(kRotTileM, total_rows - row_base);
  const uint32_t D = desc.head_dim;
  const uint32_t elems_per_lane = D >> 5;
  const uint32_t d_chunks = D >> 5;
  const bool is_bf16 = (desc.tail_is_bf16 != 0u);
  const uint32_t total_kv_len = desc.quant_len + desc.fp16_tail_len;

  // Partition [0, total_kv_len) into 32-aligned split ranges across split_idx.
  const uint32_t raw_chunk = (total_kv_len + num_splits - 1u) / num_splits;
  const uint32_t split_chunk = (raw_chunk == 0u) ? 0u : ((raw_chunk + kRotTileK - 1u) & ~(kRotTileK - 1u));
  const uint32_t kv_begin = min(total_kv_len, split_idx * split_chunk);
  const uint32_t kv_end = min(total_kv_len, kv_begin + split_chunk);

  const uint32_t q_begin = min(kv_begin, desc.quant_len);
  const uint32_t q_end = min(kv_end, desc.quant_len);
  const uint32_t t_begin = (kv_begin > desc.quant_len) ? (kv_begin - desc.quant_len) : 0u;
  const uint32_t t_end = (kv_end > desc.quant_len) ? (kv_end - desc.quant_len) : 0u;

  const uint64_t q_head_base = uint64_t(kv_head) * uint64_t(total_rows) * uint64_t(D);
  const uint64_t kv_quant_base = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(D);
  const uint64_t kv_scale_base = uint64_t(kv_head) * uint64_t(kv_cap);
  const uint64_t kv_tail_base = uint64_t(kv_head) * uint64_t(desc.fp16_tail_len) * uint64_t(D);

  threadgroup SmodeKvRotTg tg;

  float q_unrot[4][8];
  float o_acc[4][8];
  #pragma unroll
  for (uint32_t r = 0u; r < 4u; ++r) {
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
      q_unrot[r][e] = 0.0f;
      o_acc[r][e] = 0.0f;
    }
  }

  // 1. Load Q rows, detect NaN, optionally rotate via WHT and quantize Q_rot -> int8_t.
  const bool has_quant_slice = (q_end > q_begin);
  #pragma unroll
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t local_m = sg * 4u + r;
    const uint32_t global_row = row_base + local_m;
    float q_rot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t lane_nan = 0u;

    if (local_m < m_valid) {
      const uint64_t q_row_off = q_head_base + uint64_t(global_row) * uint64_t(D);
      for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        const uint32_t d = lane * elems_per_lane + e;
        const float qv = load_f16_or_bf16(q_in, q_row_off + uint64_t(d), is_bf16);
        if (is_nan_f32(qv)) {
          lane_nan = 1u;
        }
        q_unrot[r][e] = qv;
        q_rot[e] = qv;
      }
    }

    const uint32_t any_nan = simd_or(lane_nan);
    if (lane == 0u) {
      tg.row_m[local_m] = -1e38f;
      tg.row_l[local_m] = 0.0f;
      tg.row_nan[local_m] = any_nan;
      tg.q_scale[local_m] = 0.0f;
    }

    if (has_quant_slice) {
      if (local_m < m_valid && any_nan == 0u) {
        apply_wht_dispatch(q_rot, D, ushort(lane));
        float lane_amax = 0.0f;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
          lane_amax = max(lane_amax, abs(q_rot[e]));
        }
        const float amax = simd_max(lane_amax);
        const float q_s = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) {
          tg.q_scale[local_m] = q_s;
        }
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
          const uint32_t d = lane * elems_per_lane + e;
          const int32_t qi = clamp(int32_t(rint(q_rot[e] * inv_s)), -127, 127);
          tg.q_rot_i8[local_m * kRotMaxD + d] = int8_t(qi);
        }
      } else {
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
          const uint32_t d = lane * elems_per_lane + e;
          tg.q_rot_i8[local_m * kRotMaxD + d] = int8_t(0);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Compressed Rotated INT8 Prefix Slice [q_begin, q_end).
  if (has_quant_slice) {
#if MTPLX_HAS_METAL4_MPP
    constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc, execution_simdgroups<4>> mm_qk;

    constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32,
        /*transpose_left=*/false,
        /*transpose_right=*/false,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<pv_desc, execution_simdgroups<4>> mm_pv;
#endif

    for (uint32_t t0 = q_begin; t0 < q_end; t0 += kRotTileK) {
      const uint32_t k_valid = min(kRotTileK, q_end - t0);

      if (lid < kRotTileK) {
        if (lid < k_valid) {
          const uint32_t phys = resolve_kv_phys_token(t0 + lid, desc.page_size, page_table);
          tg.k_scale[lid] = k_scales[kv_scale_base + uint64_t(phys)];
          tg.v_scale[lid] = v_scales[kv_scale_base + uint64_t(phys)];
        } else {
          tg.k_scale[lid] = 0.0f;
          tg.v_scale[lid] = 0.0f;
        }
      }

      // 2a. QK integer dot product across D chunks: int8_t x int8_t -> int32_t.
#if MTPLX_HAS_METAL4_MPP
      auto tK = tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>(
          tg.kv_i8_buf, extents<int, 32, 32>());
      auto tQ_proto = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
          tg.q_rot_i8, dextents<int, 2>(32, 16), array<int, 2>{1, int(kRotMaxD)});
      auto ct_qk = mm_qk.get_destination_cooperative_tensor<decltype(tQ_proto), decltype(tK), int32_t>();
      #pragma unroll
      for (uint16_t i = 0; i < ct_qk.get_capacity(); ++i) {
        if (ct_qk.is_valid_element(i)) {
          ct_qk[i] = 0;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint32_t dc = 0u; dc < d_chunks; ++dc) {
        const uint32_t d0 = dc * kRotTileD;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
          const uint32_t local_k = sg * 8u + r;
          int8_t kv = int8_t(0);
          if (local_k < k_valid) {
            const uint32_t phys = resolve_kv_phys_token(t0 + local_k, desc.page_size, page_table);
            kv = k_rot_i8[kv_quant_base + uint64_t(phys) * uint64_t(D) + uint64_t(d0 + lane)];
          }
          tg.kv_i8_buf[local_k * kRotTileD + lane] = kv;
        }
        auto tQ_slice = tensor<threadgroup int8_t, dextents<int, 2>, tensor_inline>(
            &tg.q_rot_i8[d0], dextents<int, 2>(32, 16), array<int, 2>{1, int(kRotMaxD)});
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm_qk.run(tQ_slice, tK, ct_qk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      #pragma unroll
      for (uint16_t i = 0; i < ct_qk.get_capacity(); ++i) {
        if (ct_qk.is_valid_element(i)) {
          const auto coord = ct_qk.get_multidimensional_index(i);
          tg.scratch_i32[uint32_t(coord[1]) * kRotTileK + uint32_t(coord[0])] = ct_qk[i];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#else
      for (uint32_t idx = lid; idx < kRotTileM * kRotTileK; idx += 128u) {
        tg.scratch_i32[idx] = 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint32_t dc = 0u; dc < d_chunks; ++dc) {
        const uint32_t d0 = dc * kRotTileD;
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
          const uint32_t local_k = sg * 8u + r;
          int8_t kv = int8_t(0);
          if (local_k < k_valid) {
            const uint32_t phys = resolve_kv_phys_token(t0 + local_k, desc.page_size, page_table);
            kv = k_rot_i8[kv_quant_base + uint64_t(phys) * uint64_t(D) + uint64_t(d0 + lane)];
          }
          tg.kv_i8_buf[local_k * kRotTileD + lane] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t local_m = sg * 4u + r;
          if (local_m < m_valid && lane < k_valid) {
            int32_t acc_i32 = 0;
            const threadgroup int8_t* q_ptr = &tg.q_rot_i8[local_m * kRotMaxD + d0];
            const threadgroup int8_t* k_ptr = &tg.kv_i8_buf[lane * kRotTileD];
            #pragma unroll
            for (uint32_t dd = 0u; dd < kRotTileD; ++dd) {
              acc_i32 += int32_t(q_ptr[dd]) * int32_t(k_ptr[dd]);
            }
            tg.scratch_i32[local_m * kRotTileK + lane] += acc_i32;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
#endif

      // 2b. Dequantize FP32 logits, check NaN, update EXACT FP32 online softmax (m, l).
      #pragma unroll
      for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t local_m = sg * 4u + r;
        const uint32_t global_row = row_base + local_m;
        const uint32_t q_pos_in_seq = global_row % desc.q_len;
        const uint32_t max_allowed_k =
            (desc.causal != 0u && total_kv_len >= desc.q_len)
                ? (total_kv_len - desc.q_len + q_pos_in_seq)
                : total_kv_len;

        const bool key_active = (local_m < m_valid) && (lane < k_valid) && ((t0 + lane) <= max_allowed_k);

        float logit = -1e38f;
        uint32_t lane_nan = 0u;
        float vs = 0.0f;
        if (key_active) {
          const float ks = tg.k_scale[lane];
          vs = tg.v_scale[lane];
          logit = float(tg.scratch_i32[local_m * kRotTileK + lane]) * tg.q_scale[local_m] * ks *
                  desc.softmax_scale;
          if (is_nan_f32(logit) || is_nan_f32(vs) || is_nan_f32(ks)) {
            lane_nan = 1u;
          }
        }

        const uint32_t tile_nan = simd_or(lane_nan);
        if (tile_nan != 0u) {
          if (lane == 0u) {
            tg.row_nan[local_m] = 1u;
            tg.row_alpha[local_m] = 1.0f;
            tg.u_scale[local_m] = 0.0f;
            tg.sum_p[local_m] = 0;
          }
          tg.p_u8[local_m * kRotTileK + lane] = uint8_t(0);
          tg.w_tile[local_m * kRotTileK + lane] = 0.0f;
          tg.u_tile[local_m * kRotTileK + lane] = 0.0f;
        } else {
          const uint32_t any_active = simd_or(key_active ? 1u : 0u);
          const float m_old = tg.row_m[local_m];
          const float l_old = tg.row_l[local_m];
          const float tile_max = simd_max(key_active ? logit : -1e38f);
          const float m_new = (any_active != 0u) ? ((l_old > 0.0f) ? max(m_old, tile_max) : tile_max) : m_old;
          const float alpha = (any_active != 0u && l_old > 0.0f) ? exp(m_old - m_new) : 1.0f;

          // EXACT FP32 unnormalized probability w_j (NEVER derived from p_u8!).
          const float w_j = key_active ? exp(logit - m_new) : 0.0f;
          const float tile_l = simd_sum(w_j);

          const float u_j = key_active ? (w_j * vs) : 0.0f;
          const float u_max = simd_max(u_j);
          const float inv_u_max = (u_max > 0.0f) ? (255.0f / u_max) : 0.0f;
          const uint32_t p_q =
              key_active ? uint32_t(clamp(int32_t(rint(u_j * inv_u_max)), 0, 255)) : 0u;
          const int32_t sum_p_tile = simd_sum(int32_t(p_q));

          tg.p_u8[local_m * kRotTileK + lane] = uint8_t(p_q);
          tg.w_tile[local_m * kRotTileK + lane] = w_j;
          tg.u_tile[local_m * kRotTileK + lane] = u_j;

          if (lane == 0u) {
            tg.row_m[local_m] = m_new;
            tg.row_l[local_m] = fma(alpha, l_old, tile_l);
            tg.row_alpha[local_m] = alpha;
            tg.u_scale[local_m] = u_max * (1.0f / 255.0f);
            tg.sum_p[local_m] = sum_p_tile;
          }

          for (uint32_t e = 0u; e < elems_per_lane; ++e) {
            o_acc[r][e] *= alpha;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // 2c. PV accumulation across D chunks: uint8_t x uint8_t -> int32_t,
      //     exact int32 bias subtraction (- 128 * sum_p_u8_tile) PER TILE before FP32!
      for (uint32_t dc = 0u; dc < d_chunks; ++dc) {
        const uint32_t d0 = dc * kRotTileD;

        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
          const uint32_t local_k = sg * 8u + r;
          uint8_t vv = uint8_t(128u);
          if (local_k < k_valid) {
            const uint32_t phys = resolve_kv_phys_token(t0 + local_k, desc.page_size, page_table);
            vv = v_rot_u8[kv_quant_base + uint64_t(phys) * uint64_t(D) + uint64_t(d0 + lane)];
          }
          tg.v_u8_buf[local_k * kRotTileD + lane] = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
        auto tP = tensor<threadgroup uint8_t, extents<int, 32, 16>, tensor_inline>(
            tg.p_u8, extents<int, 32, 16>());
        auto tV = tensor<threadgroup uint8_t, extents<int, 32, 32>, tensor_inline>(
            tg.v_u8_buf, extents<int, 32, 32>());
        auto ct_pv = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), int32_t>();
        mm_pv.run(tP, tV, ct_pv);

        #pragma unroll
        for (uint16_t i = 0; i < ct_pv.get_capacity(); ++i) {
          if (ct_pv.is_valid_element(i)) {
            const auto coord = ct_pv.get_multidimensional_index(i);
            tg.scratch_i32[uint32_t(coord[1]) * kRotTileD + uint32_t(coord[0])] = ct_pv[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#else
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t local_m = sg * 4u + r;
          int32_t acc_i32 = 0;
          if (local_m < m_valid && tg.row_nan[local_m] == 0u) {
            const threadgroup uint8_t* p_row = &tg.p_u8[local_m * kRotTileK];
            #pragma unroll
            for (uint32_t kk = 0u; kk < kRotTileK; ++kk) {
              acc_i32 += int32_t(p_row[kk]) * int32_t(tg.v_u8_buf[kk * kRotTileD + lane]);
            }
          }
          tg.scratch_i32[local_m * kRotTileD + lane] = acc_i32;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
          const uint32_t local_m = sg * 4u + r;
          if (local_m < m_valid && tg.row_nan[local_m] == 0u) {
            const int32_t bias_i32 = tg.sum_p[local_m] << 7;
            const float u_s = tg.u_scale[local_m];
            for (uint32_t e = 0u; e < elems_per_lane; ++e) {
              const uint32_t d = lane * elems_per_lane + e;
              if (d >= d0 && d < d0 + kRotTileD) {
                const uint32_t local_d = d - d0;
                const int32_t raw_i32 = tg.scratch_i32[local_m * kRotTileD + local_d];
                const int32_t signed_i32 = raw_i32 - bias_i32;
                o_acc[r][e] = fma(float(signed_i32), u_s, o_acc[r][e]);

                // Scale-underflow residual guard for extreme-scale keys & low-norm sinks.
                for (uint32_t kk = 0u; kk < k_valid; ++kk) {
                  if (tg.p_u8[local_m * kRotTileK + kk] == uint8_t(0u) &&
                      tg.w_tile[local_m * kRotTileK + kk] >= (1.0f / 256.0f)) {
                    const float v_signed = float(int32_t(tg.v_u8_buf[kk * kRotTileD + local_d]) - 128);
                    o_acc[r][e] = fma(tg.u_tile[local_m * kRotTileK + kk], v_signed, o_acc[r][e]);
                  }
                }
              }
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // 2d. Inverse WHT applied ONCE per split to return o_acc to unrotated model space.
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t local_m = sg * 4u + r;
      if (local_m < m_valid && tg.row_nan[local_m] == 0u) {
        apply_wht_dispatch(o_acc[r], D, ushort(lane));
      }
    }
  }

  // 3. Uncompressed FP16 / BF16 Tail Slice [t_begin, t_end).
  if (t_end > t_begin) {
    #pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
      const uint32_t local_m = sg * 4u + r;
      if (local_m >= m_valid || tg.row_nan[local_m] != 0u) {
        continue;
      }
      const uint32_t global_row = row_base + local_m;
      const uint32_t q_pos_in_seq = global_row % desc.q_len;
      const uint32_t max_allowed_k =
          (desc.causal != 0u && total_kv_len >= desc.q_len)
              ? (total_kv_len - desc.q_len + q_pos_in_seq)
              : total_kv_len;

      float m_cur = tg.row_m[local_m];
      float l_cur = tg.row_l[local_m];
      uint32_t has_nan = 0u;

      for (uint32_t tj = t_begin; tj < t_end; ++tj) {
        const uint32_t logical_k = desc.quant_len + tj;
        if (logical_k > max_allowed_k) {
          continue;
        }
        const uint64_t k_off = kv_tail_base + uint64_t(tj) * uint64_t(D);
        float dot_lane = 0.0f;
        uint32_t lane_nan = 0u;
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
          const uint32_t d = lane * elems_per_lane + e;
          const float kv = load_f16_or_bf16(k_tail, k_off + uint64_t(d), is_bf16);
          if (is_nan_f32(kv)) {
            lane_nan = 1u;
          }
          dot_lane = fma(q_unrot[r][e], kv, dot_lane);
        }
        const float logit = simd_sum(dot_lane) * desc.softmax_scale;
        if (simd_or(lane_nan) != 0u || is_nan_f32(logit)) {
          has_nan = 1u;
          break;
        }

        const float m_new = (l_cur > 0.0f) ? max(m_cur, logit) : logit;
        const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
        const float w_j = exp(logit - m_new);
        l_cur = fma(alpha, l_cur, w_j);
        m_cur = m_new;

        const uint64_t v_off = kv_tail_base + uint64_t(tj) * uint64_t(D);
        for (uint32_t e = 0u; e < elems_per_lane; ++e) {
          const uint32_t d = lane * elems_per_lane + e;
          const float vv = load_f16_or_bf16(v_tail, v_off + uint64_t(d), is_bf16);
          if (is_nan_f32(vv)) {
            has_nan = 1u;
          }
          o_acc[r][e] = fma(alpha, o_acc[r][e], w_j * vv);
        }
      }

      const uint32_t any_tail_nan = simd_or(has_nan);
      if (lane == 0u) {
        tg.row_m[local_m] = m_cur;
        tg.row_l[local_m] = l_cur;
        if (any_tail_nan != 0u) {
          tg.row_nan[local_m] = 1u;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. Write final output (num_splits == 1) or lock-free split partials (num_splits > 1).
  const uint64_t total_row_slots = uint64_t(desc.num_kv_heads) * uint64_t(total_rows);
  #pragma unroll
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t local_m = sg * 4u + r;
    if (local_m >= m_valid) {
      continue;
    }
    const uint32_t global_row = row_base + local_m;
    const uint64_t row_flat = uint64_t(kv_head) * uint64_t(total_rows) + uint64_t(global_row);
    const bool row_is_nan = (tg.row_nan[local_m] != 0u);

    if (num_splits == 1u) {
      const float denom = tg.row_l[local_m];
      const float inv_l = (!row_is_nan && denom > 0.0f) ? (1.0f / denom) : 0.0f;
      const uint64_t out_row_off = row_flat * uint64_t(D);
      for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        const uint32_t d = lane * elems_per_lane + e;
        out[out_row_off + uint64_t(d)] = row_is_nan ? quiet_nan_f32() : (o_acc[r][e] * inv_l);
      }
    } else {
      const uint64_t split_row_idx = uint64_t(split_idx) * total_row_slots + row_flat;
      if (lane == 0u) {
        partial_m[split_row_idx] = tg.row_m[local_m];
        partial_l[split_row_idx] = tg.row_l[local_m];
        partial_nan[split_row_idx] = row_is_nan ? 1u : 0u;
      }
      const uint64_t po_off = split_row_idx * uint64_t(D);
      for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        const uint32_t d = lane * elems_per_lane + e;
        partial_o[po_off + uint64_t(d)] = row_is_nan ? quiet_nan_f32() : o_acc[r][e];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Staged Sub-8-Bit Extreme S-Mode Variant (K5V4, Split-KV Capable)
//   - 5-bit rotated K (packed LSB-first in uint32_t, per-group scale + zero)
//   - 4-bit rotated V (packed LSB-first in uint32_t, per-group scale + zero)
//   - Same tiered fp16_tail_len uncompressed tail + exact FP32 softmax + NaN guard
//     + lock-free num_splits split-KV across tgid.z.
//
// Grid:
//   tgid.x : kv_head    in [0, num_kv_heads)
//   tgid.y : global_row in [0, gqa_group * q_len)
//   tgid.z : split_idx  in [0, max(num_splits, 1))
// Threadgroup: 32 threads (1 simdgroup).
// ---------------------------------------------------------------------------
kernel void mtplx_smode_kv_rot_k5v4(
    const device uint16_t* q_in [[buffer(0)]],
    const device uint32_t* k_packed_5b [[buffer(1)]],
    const device half* k_scales [[buffer(2)]],
    const device half* k_zeros [[buffer(3)]],
    const device uint32_t* v_packed_4b [[buffer(4)]],
    const device half* v_scales [[buffer(5)]],
    const device half* v_zeros [[buffer(6)]],
    const device uint16_t* k_tail [[buffer(7)]],
    const device uint16_t* v_tail [[buffer(8)]],
    const device int32_t* page_table [[buffer(9)]],
    device float* out [[buffer(10)]],
    device float* partial_o [[buffer(11)]],
    device float* partial_m [[buffer(12)]],
    device float* partial_l [[buffer(13)]],
    device uint32_t* partial_nan [[buffer(14)]],
    constant MtplxSmodeKvRotDesc& desc [[buffer(15)]],
    constant uint32_t& kv_cap [[buffer(16)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t kv_head = tgid.x;
  const uint32_t global_row = tgid.y;
  const uint32_t num_splits = max(desc.num_splits, 1u);
  const uint32_t split_idx = tgid.z;
  if (kv_head >= desc.num_kv_heads || desc.num_kv_heads == 0u || split_idx >= num_splits) {
    return;
  }
  if (desc.head_dim != 128u && desc.head_dim != 256u) {
    return;
  }

  const uint32_t gqa_group = desc.num_q_heads / desc.num_kv_heads;
  const uint32_t total_rows = gqa_group * desc.q_len;
  if (global_row >= total_rows) {
    return;
  }

  const uint32_t D = desc.head_dim;
  const uint32_t elems_per_lane = D >> 5;
  const uint32_t gsize = (desc.group_size == 64u) ? 64u : 32u;
  const uint32_t num_groups = D / gsize;
  const uint32_t k_words_per_tok = (D * 5u) >> 5;
  const uint32_t v_words_per_tok = (D * 4u) >> 5;
  const bool is_bf16 = (desc.tail_is_bf16 != 0u);
  const uint32_t total_kv_len = desc.quant_len + desc.fp16_tail_len;
  const uint32_t q_pos_in_seq = global_row % desc.q_len;
  const uint32_t max_allowed_k =
      (desc.causal != 0u && total_kv_len >= desc.q_len)
          ? (total_kv_len - desc.q_len + q_pos_in_seq)
          : total_kv_len;

  const uint32_t raw_chunk = (total_kv_len + num_splits - 1u) / num_splits;
  const uint32_t split_chunk = (raw_chunk == 0u) ? 0u : ((raw_chunk + kRotTileK - 1u) & ~(kRotTileK - 1u));
  const uint32_t kv_begin = min(total_kv_len, split_idx * split_chunk);
  const uint32_t kv_end = min(total_kv_len, kv_begin + split_chunk);
  const uint32_t q_begin = min(kv_begin, desc.quant_len);
  const uint32_t q_end = min(kv_end, desc.quant_len);
  const uint32_t t_begin = (kv_begin > desc.quant_len) ? (kv_begin - desc.quant_len) : 0u;
  const uint32_t t_end = (kv_end > desc.quant_len) ? (kv_end - desc.quant_len) : 0u;

  const uint64_t row_flat = uint64_t(kv_head) * uint64_t(total_rows) + uint64_t(global_row);
  const uint64_t q_row_off = row_flat * uint64_t(D);
  const uint64_t k_head_words = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(k_words_per_tok);
  const uint64_t v_head_words = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(v_words_per_tok);
  const uint64_t g_head_base = uint64_t(kv_head) * uint64_t(kv_cap) * uint64_t(num_groups);
  const uint64_t kv_tail_base = uint64_t(kv_head) * uint64_t(desc.fp16_tail_len) * uint64_t(D);

  float q_unrot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float q_rot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float o_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  uint32_t has_nan = 0u;
  for (uint32_t e = 0u; e < elems_per_lane; ++e) {
    const uint32_t d = lane * elems_per_lane + e;
    const float qv = load_f16_or_bf16(q_in, q_row_off + uint64_t(d), is_bf16);
    if (is_nan_f32(qv)) {
      has_nan = 1u;
    }
    q_unrot[e] = qv;
    q_rot[e] = qv;
  }
  has_nan = simd_or(has_nan);

  float m_cur = -1e38f;
  float l_cur = 0.0f;

  // 1. Compressed K5V4 Rotated Prefix Slice [q_begin, q_end).
  if (q_end > q_begin && has_nan == 0u) {
    apply_wht_dispatch(q_rot, D, ushort(lane));

    for (uint32_t j = q_begin; j < q_end; ++j) {
      if (j > max_allowed_k) {
        continue;
      }
      const uint32_t phys = resolve_kv_phys_token(j, desc.page_size, page_table);
      const device uint32_t* k_row = k_packed_5b + k_head_words + uint64_t(phys) * uint64_t(k_words_per_tok);
      const uint64_t g_tok_base = g_head_base + uint64_t(phys) * uint64_t(num_groups);

      float dot_lane = 0.0f;
      uint32_t step_nan = 0u;
      for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        const uint32_t d = lane * elems_per_lane + e;
        const uint32_t g = d / gsize;
        const float ks = float(k_scales[g_tok_base + uint64_t(g)]);
        const float kz = float(k_zeros[g_tok_base + uint64_t(g)]);
        const uint32_t qk = unpack_affine_q(k_row, d, 5u);
        const float kd = fma(ks, float(qk), kz);
        if (is_nan_f32(kd)) {
          step_nan = 1u;
        }
        dot_lane = fma(q_rot[e], kd, dot_lane);
      }

      const float logit = simd_sum(dot_lane) * desc.softmax_scale;
      if (simd_or(step_nan) != 0u || is_nan_f32(logit)) {
        has_nan = 1u;
        break;
      }

      const float m_new = (l_cur > 0.0f) ? max(m_cur, logit) : logit;
      const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
      const float w_j = exp(logit - m_new);
      l_cur = fma(alpha, l_cur, w_j);
      m_cur = m_new;

      const device uint32_t* v_row = v_packed_4b + v_head_words + uint64_t(phys) * uint64_t(v_words_per_tok);
      uint32_t v_nan = 0u;
      for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        const uint32_t d = lane * elems_per_lane + e;
        const uint32_t g = d / gsize;
        const float vs = float(v_scales[g_tok_base + uint64_t(g)]);
        const float vz = float(v_zeros[g_tok_base + uint64_t(g)]);
        const uint32_t qv = unpack_affine_q(v_row, d, 4u);
        const float vd = fma(vs, float(qv), vz);
        if (is_nan_f32(vd)) {
          v_nan = 1u;
        }
        o_acc[e] = fma(alpha, o_acc[e], w_j * vd);
      }
      if (simd_or(v_nan) != 0u) {
        has_nan = 1u;
        break;
      }
    }

    if (has_nan == 0u) {
      apply_wht_dispatch(o_acc, D, ushort(lane));
    }
  }

  // 2. Uncompressed FP16 / BF16 Tail Slice [t_begin, t_end).
  if (t_end > t_begin && has_nan == 0u) {
    for (uint32_t tj = t_begin; tj < t_end; ++tj) {
      const uint32_t logical_k = desc.quant_len + tj;
      if (logical_k > max_allowed_k) {
        continue;
      }
      const uint64_t kv_off = kv_tail_base + uint64_t(tj) * uint64_t(D);
      float dot_lane = 0.0f;
      uint32_t step_nan = 0u;
      for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        const uint32_t d = lane * elems_per_lane + e;
        const float kv = load_f16_or_bf16(k_tail, kv_off + uint64_t(d), is_bf16);
        if (is_nan_f32(kv)) {
          step_nan = 1u;
        }
        dot_lane = fma(q_unrot[e], kv, dot_lane);
      }
      const float logit = simd_sum(dot_lane) * desc.softmax_scale;
      if (simd_or(step_nan) != 0u || is_nan_f32(logit)) {
        has_nan = 1u;
        break;
      }

      const float m_new = (l_cur > 0.0f) ? max(m_cur, logit) : logit;
      const float alpha = (l_cur > 0.0f) ? exp(m_cur - m_new) : 0.0f;
      const float w_j = exp(logit - m_new);
      l_cur = fma(alpha, l_cur, w_j);
      m_cur = m_new;

      uint32_t v_nan = 0u;
      for (uint32_t e = 0u; e < elems_per_lane; ++e) {
        const uint32_t d = lane * elems_per_lane + e;
        const float vv = load_f16_or_bf16(v_tail, kv_off + uint64_t(d), is_bf16);
        if (is_nan_f32(vv)) {
          v_nan = 1u;
        }
        o_acc[e] = fma(alpha, o_acc[e], w_j * vv);
      }
      if (simd_or(v_nan) != 0u) {
        has_nan = 1u;
        break;
      }
    }
  }

  if (num_splits == 1u) {
    const float inv_l = (has_nan == 0u && l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    for (uint32_t e = 0u; e < elems_per_lane; ++e) {
      const uint32_t d = lane * elems_per_lane + e;
      out[q_row_off + uint64_t(d)] = (has_nan != 0u) ? quiet_nan_f32() : (o_acc[e] * inv_l);
    }
  } else {
    const uint64_t total_row_slots = uint64_t(desc.num_kv_heads) * uint64_t(total_rows);
    const uint64_t split_row_idx = uint64_t(split_idx) * total_row_slots + row_flat;
    if (lane == 0u) {
      partial_m[split_row_idx] = m_cur;
      partial_l[split_row_idx] = l_cur;
      partial_nan[split_row_idx] = (has_nan != 0u) ? 1u : 0u;
    }
    const uint64_t po_off = split_row_idx * uint64_t(D);
    for (uint32_t e = 0u; e < elems_per_lane; ++e) {
      const uint32_t d = lane * elems_per_lane + e;
      partial_o[po_off + uint64_t(d)] = (has_nan != 0u) ? quiet_nan_f32() : o_acc[e];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Lock-Free Split-KV LSE Merge (Zero Cross-Die Atomics, Exact NaN)
//
// Grid:
//   tgid.x : kv_head    in [0, num_kv_heads)
//   tgid.y : global_row in [0, gqa_group * q_len)
// Threadgroup: 32 threads (1 simdgroup).
// ---------------------------------------------------------------------------
kernel void mtplx_smode_kv_rot_reduce(
    const device float* partial_o [[buffer(0)]],
    const device float* partial_m [[buffer(1)]],
    const device float* partial_l [[buffer(2)]],
    const device uint32_t* partial_nan [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant MtplxSmodeKvRotDesc& desc [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t kv_head = tgid.x;
  const uint32_t global_row = tgid.y;
  const uint32_t num_splits = max(desc.num_splits, 1u);
  if (kv_head >= desc.num_kv_heads || desc.num_kv_heads == 0u) {
    return;
  }

  const uint32_t gqa_group = desc.num_q_heads / desc.num_kv_heads;
  const uint32_t total_rows = gqa_group * desc.q_len;
  if (global_row >= total_rows) {
    return;
  }

  const uint32_t D = desc.head_dim;
  const uint64_t total_row_slots = uint64_t(desc.num_kv_heads) * uint64_t(total_rows);
  const uint64_t row_flat = uint64_t(kv_head) * uint64_t(total_rows) + uint64_t(global_row);

  // Pass 1: exact global max m and sticky NaN check across all splits.
  float m_global = -1e38f;
  uint32_t any_nan = 0u;
  for (uint32_t s = lane; s < num_splits; s += 32u) {
    const uint64_t idx = uint64_t(s) * total_row_slots + row_flat;
    if (partial_nan[idx] != 0u) {
      any_nan = 1u;
    }
    const float ls = partial_l[idx];
    if (ls > 0.0f) {
      m_global = max(m_global, partial_m[idx]);
    }
  }
  m_global = simd_max(m_global);
  any_nan = simd_or(any_nan);

  if (any_nan != 0u) {
    const uint64_t out_off = row_flat * uint64_t(D);
    for (uint32_t d = lane; d < D; d += 32u) {
      out[out_off + uint64_t(d)] = quiet_nan_f32();
    }
    return;
  }

  // Pass 2: exact FP32 global denominator l_global = sum_s exp(m_s - m_global) * l_s.
  float l_lane = 0.0f;
  for (uint32_t s = lane; s < num_splits; s += 32u) {
    const uint64_t idx = uint64_t(s) * total_row_slots + row_flat;
    const float ls = partial_l[idx];
    if (ls > 0.0f) {
      l_lane = fma(exp(partial_m[idx] - m_global), ls, l_lane);
    }
  }
  const float l_global = simd_sum(l_lane);
  const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

  // Pass 3: combine unnormalized split outputs across head_dim.
  const uint64_t out_off = row_flat * uint64_t(D);
  for (uint32_t d = lane; d < D; d += 32u) {
    float acc = 0.0f;
    for (uint32_t s = 0u; s < num_splits; ++s) {
      const uint64_t idx = uint64_t(s) * total_row_slots + row_flat;
      const float ls = partial_l[idx];
      if (ls > 0.0f) {
        const float scale_s = exp(partial_m[idx] - m_global);
        acc = fma(scale_s, partial_o[idx * uint64_t(D) + uint64_t(d)], acc);
      }
    }
    out[out_off + uint64_t(d)] = acc * inv_l;
  }
}
