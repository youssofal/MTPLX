// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Opt-In S-Mode Only Kernel:
//   Prefill-Only Dynamic INT8 Activations + Affine W4/W8 XOR-Recentered Matmul
//
// Key Mathematical Invariants:
//   1. Dynamic per-token symmetric INT8 activation quantization (signed int8_t /
//      signed char — NEVER plain char in Metal 4.0 MPP!) with bit-level IEEE-754
//      NaN guard (mtplx::is_nan_f32): NaNs set act_scales[m] = quiet_nan_f32()
//      and NEVER clamp to 127.
//   2. Exact ScaleBias compensation under XOR-recentering (q_s = q - z_w, where
//      z_w = 128 for W8 and z_w = 8 for W4):
//        w = s_w * q + b = s_w * (q_s + z_w) + b = s_w * q_s + (b + z_w * s_w)
//        dot(s_a * a_q, w) = s_a * [ s_w * dot_i32(a_q, q_s)
//                                   + (b + z_w * s_w) * sum_i32(a_q) ]
//      Algebraically exact (eliminates the uncompensated z_w*s_w*sum(a) drift).
//   3. Dual compile paths: Metal 4.0 MPP (int8_t x int8_t -> int32_t) and
//      Metal 2.3/3.1 exact simdgroup_float8x8 (bit-exact integer dot <= 2^19).
//   4. Multi-die M5 Ultra (80+ cores, 1.2 TB/s) scaling: runtime split_k >= 1
//      writes lock-free FP32 partials with zero cross-die global atomics, merged
//      by mtplx_smode_w4a8_splitk_reduce.

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace {

constant constexpr uint32_t kW4A8BM = 32u;
constant constexpr uint32_t kW4A8BN = 64u;
constant constexpr uint32_t kW4A8BK = 32u;
#if !MTPLX_HAS_METAL4_MPP
constant constexpr uint32_t kW4A8NumSGs = 4u;
#endif
constant constexpr uint32_t kQuantThreads = 256u;
constant constexpr uint32_t kQuantNumSGs = 8u;

inline int8_t unpack_recentered_w_i8(
    const device uint32_t* w_row,
    uint32_t k,
    uint32_t w_bits,
    bool xor_recentered) {
  const uint32_t raw = unpack_affine_q(w_row, k, w_bits);
  if (w_bits == 8u) {
    if (xor_recentered) {
      // Stored as q ^ 0x80 -> two's complement signed byte q - 128 in [-128, 127].
      return int8_t(raw & 0xFFu);
    }
    return int8_t(int32_t(raw) - 128);
  }
  // 4-bit weights (w_bits == 4)
  if (xor_recentered) {
    // Stored as q ^ 0x08 -> 4-bit two's complement signed nibble q - 8 in [-8, 7].
    const int32_t s4 = ((raw & 0x8u) != 0u) ? (int32_t(raw) - 16) : int32_t(raw);
    return int8_t(s4);
  }
  return int8_t(int32_t(raw) - 8);
}

inline float load_io_elem(
    const device float* f32_ptr,
    const device uint16_t* u16_ptr,
    uint64_t idx,
    uint32_t io_dtype) {
  if (io_dtype == 2u) {
    return f32_ptr[idx];
  }
  return load_f16_or_bf16(u16_ptr, idx, io_dtype == 1u);
}

inline void store_io_elem(
    device float* f32_ptr,
    device uint16_t* u16_ptr,
    uint64_t idx,
    float val,
    uint32_t io_dtype) {
  if (io_dtype == 2u) {
    f32_ptr[idx] = val;
  } else {
    store_f16_or_bf16(u16_ptr, idx, val, io_dtype == 1u);
  }
}

#if MTPLX_HAS_METAL4_MPP
struct W4A8TgStorage {
  int8_t a[kW4A8BM * kW4A8BK];      // 1,024 B (signed int8_t, NEVER plain char)
  int8_t w[kW4A8BN * kW4A8BK];      // 2,048 B (signed int8_t, NEVER plain char)
  int32_t a_sum[kW4A8BM];           //   128 B (exact int32 per-row sum of a_q in tile)
  float s_w[kW4A8BN];               //   256 B
  float b_eff[kW4A8BN];             //   256 B (b + z_w * s_w)
};                                  // Total = 3,712 B (3.625 KiB <= 18 KiB)
#else
struct W4A8TgStorage {
  float a[kW4A8BM * kW4A8BK];       // 4,096 B (exact integer-valued float for int8_t)
  float w[kW4A8BN * kW4A8BK];       // 8,192 B (exact integer-valued float for int8_t)
  float c8x8[kW4A8NumSGs * 64u];    // 1,024 B (per-simdgroup 8x8 FP32 staging)
  int32_t a_sum[kW4A8BM];           //   128 B
  float s_w[kW4A8BN];               //   256 B
  float b_eff[kW4A8BN];             //   256 B (b + z_w * s_w)
};                                  // Total = 13,952 B (13.625 KiB <= 18 KiB)
#endif

static_assert(sizeof(W4A8TgStorage) <= kMoePanelMaxTgBytes,
              "mtplx_smode_w4a8_prefill exceeded 18 KiB threadgroup memory ceiling");

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1: Dynamic Per-Token Symmetric INT8 Activation Quantizer (NaN-Safe)
//
// Grid:
//   tgid.x : token row m in [0, M)
// Threadgroup: 256 threads (8 simdgroups).
// ---------------------------------------------------------------------------
kernel void mtplx_smode_quant_act_int8(
    const device float* x_f32 [[buffer(0)]],
    const device uint16_t* x_16 [[buffer(1)]],
    device int8_t* act_q [[buffer(2)]],        // [M, K] signed int8_t in [-127, 127]
    device float* act_scales [[buffer(3)]],    // [M] FP32 scale (quiet_nan_f32 if row has NaN)
    constant MtplxSmodeW4A8Desc& desc [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t m = tgid;
  if (m >= desc.M || desc.K == 0u) {
    return;
  }

  const uint64_t row_off = uint64_t(m) * uint64_t(desc.K);

  threadgroup float tg_sg_amax[kQuantNumSGs];
  threadgroup uint32_t tg_sg_nan[kQuantNumSGs];

  // Pass 1: find absmax and explicitly detect any IEEE-754 NaN.
  float local_amax = 0.0f;
  uint32_t local_nan = 0u;
  for (uint32_t k = lid; k < desc.K; k += kQuantThreads) {
    const float v = load_io_elem(x_f32, x_16, row_off + uint64_t(k), desc.io_dtype);
    if (is_nan_f32(v)) {
      local_nan = 1u;
    } else {
      local_amax = max(local_amax, abs(v));
    }
  }

  const float sg_amax = simd_max(local_amax);
  const uint32_t sg_nan = simd_or(local_nan);
  if (lane == 0u) {
    tg_sg_amax[sg] = sg_amax;
    tg_sg_nan[sg] = sg_nan;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float av = (lane < kQuantNumSGs) ? tg_sg_amax[lane] : 0.0f;
    const uint32_t nv = (lane < kQuantNumSGs) ? tg_sg_nan[lane] : 0u;
    const float row_amax = simd_max(av);
    const uint32_t row_nan = simd_or(nv);
    if (lane == 0u) {
      tg_sg_nan[0] = row_nan;
      if (row_nan != 0u) {
        // NaN Preservation Rule: NEVER clamp NaN to 127; propagate NaN via scale.
        act_scales[m] = quiet_nan_f32();
        tg_sg_amax[0] = 0.0f;
      } else {
        act_scales[m] = (row_amax > 0.0f) ? (row_amax / 127.0f) : 0.0f;
        tg_sg_amax[0] = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint32_t row_has_nan = tg_sg_nan[0];
  const float inv_scale = tg_sg_amax[0];

  // Pass 2: quantize to signed int8_t in [-127, 127] (or zero if NaN flagged on scale).
  for (uint32_t k = lid; k < desc.K; k += kQuantThreads) {
    if (row_has_nan != 0u) {
      act_q[row_off + uint64_t(k)] = int8_t(0);
    } else {
      const float v = load_io_elem(x_f32, x_16, row_off + uint64_t(k), desc.io_dtype);
      const int32_t qi = clamp(int32_t(rint(v * inv_scale)), -127, 127);
      act_q[row_off + uint64_t(k)] = int8_t(qi);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Prefill W4A8 / W8A8 Matmul with Exact XOR-Recentered ScaleBias
//
// Grid:
//   tgid.x : N-tile  in [0, ceil(N / 64))
//   tgid.y : M-tile  in [0, ceil(M / 32))
//   tgid.z : k_split in [0, max(split_k, 1))
// Threadgroup: 128 threads (4 simdgroups).
//
// When split_k <= 1: writes final scaled output directly to out_f32 / out_16.
// When split_k > 1:  writes lock-free unscaled FP32 partial to
//                    out_partials[(k_split * M + m) * N + n], merged by
//                    mtplx_smode_w4a8_splitk_reduce (zero cross-die atomics).
// ---------------------------------------------------------------------------
kernel void mtplx_smode_w4a8_prefill(
    const device int8_t* act_q [[buffer(0)]],       // [M, K] signed int8_t
    const device float* act_scales [[buffer(1)]],   // [M] FP32
    const device uint32_t* w_packed [[buffer(2)]],  // [N, (K * w_bits) / 32]
    const device half* w_scales [[buffer(3)]],      // [N, K / group_size]
    const device half* w_biases [[buffer(4)]],      // [N, K / group_size]
    device float* out_f32 [[buffer(5)]],            // [M, N] when io_dtype == 2 and split_k == 1
    device uint16_t* out_16 [[buffer(6)]],          // [M, N] when io_dtype in {0,1} and split_k == 1
    device float* out_partials [[buffer(7)]],       // [split_k, M, N] FP32 when split_k > 1
    constant MtplxSmodeW4A8Desc& desc [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m_tile = tgid.y * kW4A8BM;
  const uint32_t n_tile = tgid.x * kW4A8BN;
  if (m_tile >= desc.M || n_tile >= desc.N || k_split >= split_k || desc.group_size == 0u) {
    return;
  }

  const uint32_t m_valid = min(kW4A8BM, desc.M - m_tile);
  const uint32_t n_valid = min(kW4A8BN, desc.N - n_tile);
  const uint32_t num_groups = desc.K / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * desc.group_size;
  const uint32_t k_end = g_end * desc.group_size;

  const uint32_t packed_k = (desc.K * desc.w_bits) >> 5;
  const bool xor_rec = (desc.xor_recentered != 0u);
  // Exact zero-point offset for recentered weights: z_w = 128 for W8, z_w = 8 for W4.
  const float z_w = float(1u << (desc.w_bits - 1u));

  threadgroup W4A8TgStorage tg;

  const uint32_t sg_m = sg >> 1;  // 0..1 -> rows [sg_m*16, sg_m*16 + 16)
  const uint32_t sg_n = sg & 1u;  // 0..1 -> cols [sg_n*32, sg_n*32 + 32)

#if MTPLX_HAS_METAL4_MPP
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32,
      /*transpose_left=*/false,
      /*transpose_right=*/true,
      /*relaxed_precision=*/false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA_sg = tensor<threadgroup int8_t, extents<int, 32, 16>, tensor_inline>(
      &tg.a[sg_m * 16u * kW4A8BK], extents<int, 32, 16>());
  auto tW_sg = tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.w[sg_n * 32u * kW4A8BK], extents<int, 32, 32>());

  // Keep FP32 accumulators indexed strictly by ct_dot's own element index i
  // (16x32 tile across 32 lanes = 16 elements/lane; 32-slot buffer is always sufficient).
  auto ct_dot = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tW_sg), int32_t>();
  constexpr uint16_t kMaxAccSlots = 32u;
  float acc_vals[kMaxAccSlots];
  #pragma unroll
  for (uint16_t i = 0u; i < kMaxAccSlots; ++i) {
    acc_vals[i] = 0.0f;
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

  // Loop over this split's K slice in 32-element tiles.
  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kW4A8BK) {
    const uint32_t g = k0 / desc.group_size;

    // 1. Load INT8 activations [32, 32] + exact int32 per-row sum via simd_sum.
    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t local_m = sg * 8u + r;
      int8_t av = int8_t(0);
      const uint32_t gk = k0 + lane;
      if (local_m < m_valid && gk < k_end) {
        av = act_q[uint64_t(m_tile + local_m) * uint64_t(desc.K) + uint64_t(gk)];
      }
#if MTPLX_HAS_METAL4_MPP
      tg.a[local_m * kW4A8BK + lane] = av;
#else
      tg.a[local_m * kW4A8BK + lane] = float(int32_t(av));
#endif
      const int32_t row_sum = simd_sum(int32_t(av));
      if (lane == 0u) {
        tg.a_sum[local_m] = row_sum;
      }
    }

    // 2. Unpack recentered signed weights q_s in [-z_w, z_w - 1] and compute
    //    exact effective ScaleBias b_eff = b + z_w * s_w!
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t local_n = sg * 16u + r;
      int8_t wv = int8_t(0);
      if (local_n < n_valid) {
        const uint32_t gn = n_tile + local_n;
        const uint32_t gk = k0 + lane;
        if (gk < k_end) {
          const device uint32_t* w_row = w_packed + uint64_t(gn) * uint64_t(packed_k);
          wv = unpack_recentered_w_i8(w_row, gk, desc.w_bits, xor_rec);
        }
        if (lane == 0u) {
          const uint64_t sb_idx = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          const float sw = float(w_scales[sb_idx]);
          const float bw = float(w_biases[sb_idx]);
          tg.s_w[local_n] = sw;
          // MANDATORY exact ScaleBias recentering compensation: b_eff = b + z_w * s_w.
          tg.b_eff[local_n] = fma(z_w, sw, bw);
        }
      } else if (lane == 0u) {
        tg.s_w[local_n] = 0.0f;
        tg.b_eff[local_n] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.w[local_n * kW4A8BK + lane] = wv;
#else
      tg.w[local_n * kW4A8BK + lane] = float(int32_t(wv));
#endif
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Tile dot product + ScaleBias sum compensation:
    //    acc_unscaled += s_w * dot_i32(a_q, q_s) + (b + z_w * s_w) * sum_i32(a_q).
#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tW_sg, ct_dot);

    #pragma unroll
    for (uint16_t i = 0; i < ct_dot.get_capacity(); ++i) {
      if (ct_dot.is_valid_element(i)) {
        const auto coord = ct_dot.get_multidimensional_index(i);
        const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
        const float bias_comp = tg.b_eff[local_n] * float(tg.a_sum[local_m]);
        acc_vals[i] = fma(tg.s_w[local_n], float(ct_dot[i]), acc_vals[i] + bias_comp);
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
        for (uint32_t kk = 0u; kk < kW4A8BK; kk += 8u) {
          simdgroup_float8x8 a_blk;
          simdgroup_float8x8 b_blk;
          simdgroup_load(a_blk, &tg.a[m_off * kW4A8BK + kk], kW4A8BK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.w[n_off * kW4A8BK + kk], kW4A8BK, ulong2(0, 0), true);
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
          const float bias_comp = tg.b_eff[local_n] * float(tg.a_sum[local_m]);
          acc_reg[tm][tn][e] = fma(tg.s_w[local_n], dot_val, acc_reg[tm][tn][e] + bias_comp);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 4. Epilogue: apply per-token act_scales[m] with NaN propagation (split_k == 1),
  //    or write lock-free FP32 partial (split_k > 1).
  const uint64_t split_stride = uint64_t(desc.M) * uint64_t(desc.N);
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_dot.get_capacity(); ++i) {
    if (ct_dot.is_valid_element(i)) {
      const auto coord = ct_dot.get_multidimensional_index(i);
      const uint32_t local_n = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t local_m = sg_m * 16u + uint32_t(coord[1]);
      if (local_m < m_valid && local_n < n_valid) {
        const uint32_t gm = m_tile + local_m;
        const uint32_t gn = n_tile + local_n;
        const uint64_t out_off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);
        if (split_k == 1u) {
          const float s_a = act_scales[gm];
          const float val = is_nan_f32(s_a) ? quiet_nan_f32() : (s_a * acc_vals[i]);
          store_io_elem(out_f32, out_16, out_off, val, desc.io_dtype);
        } else {
          out_partials[uint64_t(k_split) * split_stride + out_off] = acc_vals[i];
        }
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
          const uint32_t gm = m_tile + local_m;
          const uint32_t gn = n_tile + local_n;
          const uint64_t out_off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);
          if (split_k == 1u) {
            const float s_a = act_scales[gm];
            const float val = is_nan_f32(s_a) ? quiet_nan_f32() : (s_a * acc_reg[tm][tn][e]);
            store_io_elem(out_f32, out_16, out_off, val, desc.io_dtype);
          } else {
            out_partials[uint64_t(k_split) * split_stride + out_off] = acc_reg[tm][tn][e];
          }
        }
      }
    }
  }
#endif
  (void)lid;
}

// ---------------------------------------------------------------------------
// Kernel 3: Lock-Free Split-K FP32 Reduction for W4A8/W8A8 Prefill
//
// Grid:
//   gid.x : gn in [0, N)
//   gid.y : gm in [0, M)
// ---------------------------------------------------------------------------
kernel void mtplx_smode_w4a8_splitk_reduce(
    const device float* out_partials [[buffer(0)]],
    const device float* act_scales [[buffer(1)]],
    device float* out_f32 [[buffer(2)]],
    device uint16_t* out_16 [[buffer(3)]],
    constant MtplxSmodeW4A8Desc& desc [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  const uint32_t gn = gid.x;
  const uint32_t gm = gid.y;
  if (gn >= desc.N || gm >= desc.M) {
    return;
  }

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint64_t split_stride = uint64_t(desc.M) * uint64_t(desc.N);
  const uint64_t elem_off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);

  const float s_a = act_scales[gm];
  if (is_nan_f32(s_a)) {
    store_io_elem(out_f32, out_16, elem_off, quiet_nan_f32(), desc.io_dtype);
    return;
  }

  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += out_partials[uint64_t(s) * split_stride + elem_off];
  }
  store_io_elem(out_f32, out_16, elem_off, s_a * sum, desc.io_dtype);
}
