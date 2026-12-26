// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of v3_qsa_index.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _COMMON_HEADER

#include <metal_stdlib>
using namespace metal;

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__) && !defined(MTPLX_QSA_FORCE_SIMD)
#define MTPLX_QSA_HAS_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#else
#define MTPLX_QSA_HAS_MPP 0
#endif

#if defined(__HAVE_SIMDGROUP_MATRIX__) || (defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 230))
#include <metal_simdgroup_matrix>
#endif

// Monotonic IEEE-754 float32 -> uint32 order key (+0.0 and -0.0 normalized).
inline uint32_t qsa_float_order_key(float value) {
  if (value == 0.0f) {
    value = 0.0f;
  }
  const uint32_t bits = as_type<uint32_t>(value);
  return (bits & 0x80000000u) != 0u ? ~bits : (bits ^ 0x80000000u);
}

// Strict unique 64-bit composite key matching MLX's stable ascending argpartition tail slice.
inline uint64_t qsa_composite_key(float adjusted_score, uint32_t block_id) {
  return (uint64_t(qsa_float_order_key(adjusted_score)) << 32) | uint64_t(block_id);
}

struct MtplxQsaDesc {
  uint32_t num_queries;     // S
  uint32_t num_heads;       // H_idx
  uint32_t head_dim;        // D_idx
  uint32_t num_blocks;      // backing N
  uint32_t block_topk;      // K
  uint32_t compress_ratio;  // r
  uint32_t split_blocks;    // lock-free splits along N
  uint32_t q_per_tile;      // queries per 16-row tile
  uint32_t total_tokens;    // T (for epilogues)
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

template <typename PtrD>
inline MtplxQsaDesc unpack_qsa_desc(PtrD d) {
  MtplxQsaDesc desc;
  desc.num_queries = d[0];
  desc.num_heads = d[1];
  desc.head_dim = d[2];
  desc.num_blocks = d[3];
  desc.block_topk = d[4];
  desc.compress_ratio = d[5];
  desc.split_blocks = d[6];
  desc.q_per_tile = d[7];
  desc.total_tokens = d[8];
  desc._pad0 = 0u;
  desc._pad1 = 0u;
  desc._pad2 = 0u;
  return desc;
}

// Fast 48-step hierarchical descending rank search over 2048 or 1024 radix bins.
inline void qsa_radix_find_digit(
    threadgroup atomic_uint* hist,
    threadgroup uint32_t* coarse,
    threadgroup uint32_t* sg_totals,
    threadgroup uint32_t& out_digit,
    threadgroup uint32_t& out_count,
    threadgroup uint32_t& io_rank,
    uint32_t num_bins,
    uint32_t tid) {
  const uint32_t bin_stride = num_bins >> 8;  // 8 for 2048 bins, 4 for 1024 bins
  if (tid < 256u) {
    uint32_t c_sum = 0u;
    const uint32_t b0 = tid * bin_stride;
    for (uint32_t i = 0u; i < bin_stride; ++i) {
      c_sum += atomic_load_explicit(&hist[b0 + i], memory_order_relaxed);
    }
    coarse[tid] = c_sum;
    const uint32_t sg_s = simd_sum(c_sum);
    if ((tid & 31u) == 0u) {
      sg_totals[tid >> 5] = sg_s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint32_t rank = io_rank;
    uint32_t win_sg = 0u;
    for (int s = 7; s >= 0; --s) {
      const uint32_t cnt = sg_totals[uint32_t(s)];
      if (rank < cnt) {
        win_sg = uint32_t(s);
        break;
      }
      rank -= cnt;
    }
    uint32_t win_c = win_sg * 32u;
    for (int c = int(win_sg * 32u + 31u); c >= int(win_sg * 32u); --c) {
      const uint32_t cnt = coarse[uint32_t(c)];
      if (rank < cnt) {
        win_c = uint32_t(c);
        break;
      }
      rank -= cnt;
    }
    uint32_t win_b = win_c * bin_stride;
    uint32_t win_cnt = 0u;
    for (int b = int(win_c * bin_stride + bin_stride - 1u);
         b >= int(win_c * bin_stride); --b) {
      const uint32_t cnt = atomic_load_explicit(&hist[uint32_t(b)], memory_order_relaxed);
      if (rank < cnt) {
        win_b = uint32_t(b);
        win_cnt = cnt;
        break;
      }
      rank -= cnt;
    }
    out_digit = win_b;
    out_count = win_cnt;
    io_rank = rank;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Total order for ascending block_id epilogue (valid blocks ascending, then invalid).
inline bool qsa_v3_block_before(uint32_t a_id, bool a_ok, uint32_t b_id, bool b_ok) {
  if (a_ok != b_ok) {
    return a_ok;
  }
  return a_id < b_id;
}

// END _COMMON_HEADER

// MARK: - _SCORE_TILED_SOURCE

  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t lid = thread_position_in_threadgroup.x;
  const uint32_t sg = lid >> 5;
  const uint32_t lane = lid & 31u;

  const uint32_t S = desc.num_queries;
  const uint32_t H = desc.num_heads;
  const uint32_t D = desc.head_dim;
  const uint32_t N = desc.num_blocks;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t split_blocks = max(desc.split_blocks, 1u);
  const uint32_t q_per_tile = max(desc.q_per_tile, 1u);

  const uint32_t b_split = threadgroup_position_in_grid.x;
  const uint32_t q_tile = threadgroup_position_in_grid.y;
  const uint32_t q_row0 = q_tile * q_per_tile;
  if (b_split >= split_blocks || q_row0 >= S) {
    return;
  }

  const int32_t pos0 = pos_start_buf[0];
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), N) : 0u;
  const float sqrt_d = metal::sqrt(float(D));

  const uint32_t total_k_tiles = (N + 31u) >> 5;
  const uint32_t tiles_per_split = (total_k_tiles + split_blocks - 1u) / split_blocks;
  const uint32_t tile_begin = b_split * tiles_per_split;
  const uint32_t tile_end = min(total_k_tiles, tile_begin + tiles_per_split);
  if (tile_begin >= tile_end) {
    return;
  }

  const uint32_t q_valid_rows = min(q_per_tile, S - q_row0);
  const int32_t max_qpos = pos0 + int32_t(q_row0 + q_valid_rows - 1u);
  const uint32_t max_complete = (max_qpos + 1 > 0) ? uint32_t((max_qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t max_valid_blocks = min(logical, max_complete);

  const uint32_t num_k_chunks = (D + 31u) >> 5;
  const bool fast_resident_q = (D <= 256u) && (H <= 16u) && ((16u % H) == 0u) && (q_per_tile == (16u / H));
  const bool vec4_ok = ((D & 3u) == 0u);

#if MTPLX_QSA_HAS_MPP
  using StageT = T;
#else
  using StageT = float;
#endif

  // 12 KiB total for BF16/FP16 on M5 NAX (22 KiB for FP32 / SIMD fallback).
  threadgroup StageT tg_q_all[8u * 16u * 32u];
  threadgroup StageT tg_k[32u * 32u];
  threadgroup float tg_dots[16u * 32u];

  if (fast_resident_q) {
    const uint32_t q_rows_active = q_valid_rows * H;
    for (uint32_t c = 0u; c < num_k_chunks; ++c) {
      const uint32_t k0 = c * 32u;
      const uint32_t chunk_off = c * 512u;
      for (uint32_t idx = lid; idx < 512u; idx += 128u) {
        const uint32_t m = idx >> 5;
        const uint32_t kd = idx & 31u;
        StageT val = StageT(0);
        const uint32_t gd = k0 + kd;
        if (m < q_rows_active && gd < D) {
          const uint32_t q_local = m / H;
          const uint32_t h = m - q_local * H;
          const uint64_t q_off = (uint64_t(q_row0 + q_local) * uint64_t(H) + uint64_t(h)) * uint64_t(D) + uint64_t(gd);
          val = StageT(q_buf[q_off]);
        }
        tg_q_all[chunk_off + idx] = val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_QSA_HAS_MPP
    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32,
        /*transpose_left=*/false,
        /*transpose_right=*/true,
        /*relaxed_precision=*/false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> mm;
    auto tK = tensor<threadgroup StageT, extents<int, 32, 32>, tensor_inline>(
        tg_k, extents<int, 32, 32>());
#else
    const uint32_t sg_m = sg >> 1;
    const uint32_t sg_n = sg & 1u;
#endif

    // Coalesced vec4 load coordinates: 8 threads/row x 16 rows = 128 threads, 2 passes -> 32 rows.
    const uint32_t load_row_base = lid >> 3;      // 0..15
    const uint32_t load_col4 = (lid & 7u) << 2;   // 0, 4, 8, ..., 28

    for (uint32_t kt = tile_begin; kt < tile_end; ++kt) {
      const uint32_t b0 = kt * 32u;
      if (b0 >= max_valid_blocks) {
        if (sg < q_valid_rows) {
          const uint32_t blk = b0 + lane;
          if (blk < N) {
            scores_out[uint64_t(q_row0 + sg) * uint64_t(N) + uint64_t(blk)] = -INFINITY;
          }
        }
        continue;
      }

#if MTPLX_QSA_HAS_MPP
      auto tQ0 = tensor<threadgroup StageT, extents<int, 32, 16>, tensor_inline>(
          tg_q_all, extents<int, 32, 16>());
      auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) {
          ct_acc[i] = 0.0f;
        }
      }
#else
      simdgroup_float8x8 acc_blk[2];
      acc_blk[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_blk[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

      for (uint32_t c = 0u; c < num_k_chunks; ++c) {
        const uint32_t k0 = c * 32u;
        if (vec4_ok && (k0 + 32u) <= D) {
          #pragma unroll
          for (uint32_t half_r = 0u; half_r < 2u; ++half_r) {
            const uint32_t lb = half_r * 16u + load_row_base;
            const uint32_t blk = b0 + lb;
            const uint32_t gd = k0 + load_col4;
            vec<StageT, 4> v4 = vec<StageT, 4>(StageT(0));
            if (blk < max_valid_blocks) {
              const uint64_t off = uint64_t(blk) * uint64_t(D) + uint64_t(gd);
              const vec<T, 4> raw4 = *reinterpret_cast<const device vec<T, 4>*>(pooled_buf + off);
              v4 = vec<StageT, 4>(raw4);
            }
            *reinterpret_cast<threadgroup vec<StageT, 4>*>(&tg_k[lb * 32u + load_col4]) = v4;
          }
        } else {
          #pragma unroll
          for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t lb = sg * 8u + r;
            const uint32_t blk = b0 + lb;
            const uint32_t gd = k0 + lane;
            StageT kv = StageT(0);
            if (blk < max_valid_blocks && gd < D) {
              kv = StageT(pooled_buf[uint64_t(blk) * uint64_t(D) + uint64_t(gd)]);
            }
            tg_k[lb * 32u + lane] = kv;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_QSA_HAS_MPP
        auto tQ = tensor<threadgroup StageT, extents<int, 32, 16>, tensor_inline>(
            &tg_q_all[c * 512u], extents<int, 32, 16>());
        mm.run(tQ, tK, ct_acc);
#else
        threadgroup float* q_ptr = &tg_q_all[c * 512u];
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 a_blk;
          simdgroup_load(a_blk, &q_ptr[sg_m * 8u * 32u + kk], 32u, ulong2(0, 0), false);
          #pragma unroll
          for (uint32_t tn = 0u; tn < 2u; ++tn) {
            simdgroup_float8x8 b_blk;
            simdgroup_load(b_blk, &tg_k[(sg_n * 16u + tn * 8u) * 32u + kk], 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_blk[tn], a_blk, b_blk, acc_blk[tn]);
          }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

#if MTPLX_QSA_HAS_MPP
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) {
          const auto coord = ct_acc.get_multidimensional_index(i);
          tg_dots[uint32_t(coord[1]) * 32u + uint32_t(coord[0])] = ct_acc[i];
        }
      }
#else
      #pragma unroll
      for (uint32_t tn = 0u; tn < 2u; ++tn) {
        simdgroup_store(
            acc_blk[tn],
            &tg_dots[sg_m * 8u * 32u + sg_n * 16u + tn * 8u],
            32u,
            ulong2(0, 0),
            false);
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint32_t ql = sg; ql < q_valid_rows; ql += 4u) {
        const uint32_t q_row = q_row0 + ql;
        const uint32_t blk = b0 + lane;
        if (blk < N) {
          const int32_t qpos = pos0 + int32_t(q_row);
          const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
          const uint32_t q_valid = min(logical, comp);
          float out_val = -INFINITY;
          if (blk < q_valid) {
            float sum = 0.0f;
            const uint32_t row_off = ql * H * 32u + lane;
            for (uint32_t h = 0u; h < H; ++h) {
              const float dval = tg_dots[row_off + h * 32u];
              sum += (dval > 0.0f) ? dval : 0.0f;
            }
            const float sc = metal::precise::divide(sum, sqrt_d);
            out_val = sc - float(blk) * 1.0e-12f;
          }
          scores_out[uint64_t(q_row) * uint64_t(N) + uint64_t(blk)] = out_val;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return;
  }

  // Unbounded general fallback (arbitrary H_idx > 16, non-divisor H_idx, or D_idx > 256).
  threadgroup float tg_acc_score[32u];
  const uint32_t q_row = q_row0;
  const int32_t qpos = pos0 + int32_t(q_row);
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t q_valid = min(logical, comp);

#if MTPLX_QSA_HAS_MPP
  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroups<4>> mm;
  auto tQ = tensor<threadgroup StageT, extents<int, 32, 16>, tensor_inline>(
      tg_q_all, extents<int, 32, 16>());
  auto tK = tensor<threadgroup StageT, extents<int, 32, 32>, tensor_inline>(
      tg_k, extents<int, 32, 32>());
#else
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;
#endif

  for (uint32_t kt = tile_begin; kt < tile_end; ++kt) {
    const uint32_t b0 = kt * 32u;
    if (b0 >= q_valid) {
      if (sg == 0u) {
        const uint32_t blk = b0 + lane;
        if (blk < N) {
          scores_out[uint64_t(q_row) * uint64_t(N) + uint64_t(blk)] = -INFINITY;
        }
      }
      continue;
    }

    if (lid < 32u) {
      tg_acc_score[lid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint32_t h0 = 0u; h0 < H; h0 += 16u) {
      const uint32_t h_cnt = min(16u, H - h0);
#if MTPLX_QSA_HAS_MPP
      auto ct_acc = mm.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) ct_acc[i] = 0.0f;
      }
#else
      simdgroup_float8x8 acc_blk[2];
      acc_blk[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc_blk[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif
      for (uint32_t c = 0u; c < num_k_chunks; ++c) {
        const uint32_t k0 = c * 32u;
        for (uint32_t idx = lid; idx < 512u; idx += 128u) {
          const uint32_t lh = idx >> 5;
          const uint32_t kd = idx & 31u;
          const uint32_t gd = k0 + kd;
          StageT qv = StageT(0);
          if (lh < h_cnt && gd < D) {
            const uint64_t q_off = (uint64_t(q_row) * uint64_t(H) + uint64_t(h0 + lh)) * uint64_t(D) + uint64_t(gd);
            qv = StageT(q_buf[q_off]);
          }
          tg_q_all[idx] = qv;
        }
        #pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
          const uint32_t lb = sg * 8u + r;
          const uint32_t blk = b0 + lb;
          const uint32_t gd = k0 + lane;
          StageT kv = StageT(0);
          if (blk < q_valid && gd < D) {
            kv = StageT(pooled_buf[uint64_t(blk) * uint64_t(D) + uint64_t(gd)]);
          }
          tg_k[lb * 32u + lane] = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if MTPLX_QSA_HAS_MPP
        mm.run(tQ, tK, ct_acc);
#else
        #pragma unroll
        for (uint32_t kk = 0u; kk < 32u; kk += 8u) {
          simdgroup_float8x8 a_blk;
          simdgroup_load(a_blk, &tg_q_all[sg_m * 8u * 32u + kk], 32u, ulong2(0, 0), false);
          #pragma unroll
          for (uint32_t tn = 0u; tn < 2u; ++tn) {
            simdgroup_float8x8 b_blk;
            simdgroup_load(b_blk, &tg_k[(sg_n * 16u + tn * 8u) * 32u + kk], 32u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc_blk[tn], a_blk, b_blk, acc_blk[tn]);
          }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

#if MTPLX_QSA_HAS_MPP
      #pragma unroll
      for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
        if (ct_acc.is_valid_element(i)) {
          const auto coord = ct_acc.get_multidimensional_index(i);
          tg_dots[uint32_t(coord[1]) * 32u + uint32_t(coord[0])] = ct_acc[i];
        }
      }
#else
      #pragma unroll
      for (uint32_t tn = 0u; tn < 2u; ++tn) {
        simdgroup_store(
            acc_blk[tn],
            &tg_dots[sg_m * 8u * 32u + sg_n * 16u + tn * 8u],
            32u,
            ulong2(0, 0),
            false);
      }
#endif
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg == 0u) {
        float part = tg_acc_score[lane];
        for (uint32_t lh = 0u; lh < h_cnt; ++lh) {
          const float dv = tg_dots[lh * 32u + lane];
          part += (dv > 0.0f) ? dv : 0.0f;
        }
        tg_acc_score[lane] = part;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
      const uint32_t blk = b0 + lane;
      if (blk < N) {
        float out_val = -INFINITY;
        if (blk < q_valid) {
          const float sc = metal::precise::divide(tg_acc_score[lane], sqrt_d);
          out_val = sc - float(blk) * 1.0e-12f;
        }
        scores_out[uint64_t(q_row) * uint64_t(N) + uint64_t(blk)] = out_val;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

// END _SCORE_TILED_SOURCE

// MARK: - _SCORE_DECODE_VEC_SOURCE

  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t lid = thread_position_in_threadgroup.x;
  const uint32_t sg = lid >> 5;
  const uint32_t lane = lid & 31u;

  const uint32_t H = desc.num_heads;
  const uint32_t D = desc.head_dim;
  const uint32_t N = desc.num_blocks;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t split_blocks = max(desc.split_blocks, 1u);
  const uint32_t b_split = threadgroup_position_in_grid.x;
  if (b_split >= split_blocks) {
    return;
  }

  const int32_t pos0 = pos_start_buf[0];
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), N) : 0u;
  const uint32_t comp = (pos0 + 1 > 0) ? uint32_t((pos0 + 1) / int32_t(ratio)) : 0u;
  const uint32_t q_valid = min(logical, comp);
  const float sqrt_d = metal::sqrt(float(D));

  const uint32_t blocks_per_split = (N + split_blocks - 1u) / split_blocks;
  const uint32_t b_begin = b_split * blocks_per_split;
  const uint32_t b_end = min(N, b_begin + blocks_per_split);
  if (b_begin >= b_end) {
    return;
  }

  // Fast coalesced vec<T, 4> path for D in {128, 256} (or any multiple of 128 <= 256).
  if ((D == 128u || D == 256u) && H <= 8u) {
    const uint32_t v4_iters = D >> 7;  // 1 for D=128, 2 for D=256
    float4 q_reg[8][2];
    for (uint32_t h = 0u; h < H; ++h) {
      const uint64_t q_base = uint64_t(h) * uint64_t(D);
      for (uint32_t c = 0u; c < v4_iters; ++c) {
        const uint32_t d4 = c * 128u + lane * 4u;
        q_reg[h][c] = float4(
            float(q_buf[q_base + d4 + 0u]),
            float(q_buf[q_base + d4 + 1u]),
            float(q_buf[q_base + d4 + 2u]),
            float(q_buf[q_base + d4 + 3u]));
      }
    }

    for (uint32_t blk = b_begin + sg; blk < b_end; blk += 8u) {
      if (blk >= q_valid) {
        if (lane == 0u) {
          scores_out[blk] = -INFINITY;
        }
        continue;
      }
      float dots[8];
      for (uint32_t h = 0u; h < H; ++h) {
        dots[h] = 0.0f;
      }
      const device vec<T, 4>* k_row4 =
          reinterpret_cast<const device vec<T, 4>*>(pooled_buf + uint64_t(blk) * uint64_t(D));
      for (uint32_t c = 0u; c < v4_iters; ++c) {
        const float4 kv = float4(k_row4[c * 32u + lane]);
        for (uint32_t h = 0u; h < H; ++h) {
          const float4 qv = q_reg[h][c];
          dots[h] = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, dots[h]))));
        }
      }
      float total = 0.0f;
      for (uint32_t h = 0u; h < H; ++h) {
        const float dh = simd_sum(dots[h]);
        total += (dh > 0.0f) ? dh : 0.0f;
      }
      if (lane == 0u) {
        const float sc = metal::precise::divide(total, sqrt_d);
        scores_out[blk] = sc - float(blk) * 1.0e-12f;
      }
    }
    return;
  }

  // General register-streaming fallback for arbitrary D <= 256 (e.g. 32, 64, 96, 192).
  const uint32_t chunks = (D + 31u) >> 5;
  float q_reg[8][8];
  for (uint32_t h = 0u; h < H; ++h) {
    const uint64_t q_base = uint64_t(h) * uint64_t(D);
    for (uint32_t c = 0u; c < chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      q_reg[h][c] = (d < D) ? float(q_buf[q_base + uint64_t(d)]) : 0.0f;
    }
  }

  for (uint32_t blk = b_begin + sg; blk < b_end; blk += 8u) {
    if (blk >= q_valid) {
      if (lane == 0u) {
        scores_out[blk] = -INFINITY;
      }
      continue;
    }
    float dots[8];
    for (uint32_t h = 0u; h < H; ++h) {
      dots[h] = 0.0f;
    }
    const uint64_t k_base = uint64_t(blk) * uint64_t(D);
    for (uint32_t c = 0u; c < chunks; ++c) {
      const uint32_t d = c * 32u + lane;
      if (d < D) {
        const float kv = float(pooled_buf[k_base + uint64_t(d)]);
        for (uint32_t h = 0u; h < H; ++h) {
          dots[h] = fma(q_reg[h][c], kv, dots[h]);
        }
      }
    }
    float total = 0.0f;
    for (uint32_t h = 0u; h < H; ++h) {
      const float dh = simd_sum(dots[h]);
      total += (dh > 0.0f) ? dh : 0.0f;
    }
    if (lane == 0u) {
      const float sc = metal::precise::divide(total, sqrt_d);
      scores_out[blk] = sc - float(blk) * 1.0e-12f;
    }
  }

// END _SCORE_DECODE_VEC_SOURCE

// MARK: - _TOPK_SPLIT_SOURCE

  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t split_id = threadgroup_position_in_grid.x;
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t threads = threads_per_threadgroup.x;

  const uint32_t N = desc.num_blocks;
  const uint32_t K = desc.block_topk;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t split_blocks = max(desc.split_blocks, 1u);
  if (split_id >= split_blocks || row >= desc.num_queries) {
    return;
  }

  const int32_t qpos = pos_start_buf[0] + int32_t(row);
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), N) : 0u;
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t valid_count = min(logical, comp);

  const uint32_t slice_len = (N + split_blocks - 1u) / split_blocks;
  const uint32_t b_begin = split_id * slice_len;
  const uint32_t b_end = min(valid_count, min(N, b_begin + slice_len));
  const uint32_t local_valid = (b_end > b_begin) ? (b_end - b_begin) : 0u;
  const uint32_t k_local = min(K, local_valid);

  const uint64_t score_row_base = uint64_t(row) * uint64_t(N);
  const uint64_t out_base = (uint64_t(row) * uint64_t(split_blocks) + uint64_t(split_id)) * uint64_t(K);

  if (local_valid <= K) {
    for (uint32_t slot = tid; slot < K; slot += threads) {
      if (slot < local_valid) {
        const uint32_t blk = b_begin + slot;
        cand_ids[out_base + slot] = int32_t(blk);
        cand_scores[out_base + slot] = scores_in[score_row_base + blk];
        cand_valid[out_base + slot] = true;
      } else {
        cand_ids[out_base + slot] = 0;
        cand_scores[out_base + slot] = -INFINITY;
        cand_valid[out_base + slot] = false;
      }
    }
    return;
  }

  threadgroup atomic_uint hist[2048];
  threadgroup uint32_t coarse[256];
  threadgroup uint32_t sg_totals[8];
  threadgroup uint32_t win_digit;
  threadgroup uint32_t win_count;
  threadgroup uint32_t radix_rank;
  threadgroup uint64_t radix_prefix;
  threadgroup uint64_t threshold_key;
  threadgroup atomic_uint out_cursor;

  if (tid == 0u) {
    radix_prefix = 0ull;
    radix_rank = k_local - 1u;
    threshold_key = 0ull;
    atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint32_t kShifts[6] = {53u, 42u, 32u, 21u, 10u, 0u};
  constexpr uint32_t kWidths[6] = {11u, 11u, 10u, 11u, 11u, 10u};

  for (uint32_t pass = 0u; pass < 6u; ++pass) {
    const uint32_t shift = kShifts[pass];
    const uint32_t width = kWidths[pass];
    const uint32_t num_bins = 1u << width;
    const uint32_t bin_mask = num_bins - 1u;

    for (uint32_t b = tid; b < num_bins; b += threads) {
      atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint64_t prefix = radix_prefix;
    const uint32_t prev_shift = (pass > 0u) ? kShifts[pass - 1u] : 0u;
    for (uint32_t blk = b_begin + tid; blk < b_end; blk += threads) {
      const float sc = scores_in[score_row_base + blk];
      const uint64_t key = qsa_composite_key(sc, blk);
      if (pass == 0u || ((key >> prev_shift) == prefix)) {
        const uint32_t digit = uint32_t((key >> shift) & uint64_t(bin_mask));
        atomic_fetch_add_explicit(&hist[digit], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    qsa_radix_find_digit(hist, coarse, sg_totals, win_digit, win_count, radix_rank, num_bins, tid);
    if (tid == 0u) {
      radix_prefix = (radix_prefix << width) | uint64_t(win_digit);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (pass == 2u && (win_count == 1u || radix_rank == (win_count - 1u))) {
      if (tid == 0u) {
        threshold_key = radix_prefix << 32;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      break;
    }
    if (pass == 5u) {
      if (tid == 0u) {
        threshold_key = radix_prefix;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint64_t thresh = threshold_key;
  for (uint32_t blk = b_begin + tid; blk < b_end; blk += threads) {
    const float sc = scores_in[score_row_base + blk];
    const uint64_t key = qsa_composite_key(sc, blk);
    if (key >= thresh) {
      const uint32_t slot = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);
      if (slot < K) {
        cand_ids[out_base + slot] = int32_t(blk);
        cand_scores[out_base + slot] = sc;
        cand_valid[out_base + slot] = true;
      }
    }
  }

// END _TOPK_SPLIT_SOURCE

// MARK: - _EPILOGUE_DENSE_MASK_SOURCE

  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t tid = thread_position_in_threadgroup.x;
  const uint32_t threads = threads_per_threadgroup.x;
  if (row >= desc.num_queries) {
    return;
  }
  const uint32_t K = desc.block_topk;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t out_T = desc.total_tokens;
  const int32_t qpos = pos_start_buf[0] + int32_t(row);
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), desc.num_blocks) : 0u;
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t valid_blocks = min(logical, comp);
  const uint32_t tail_start = valid_blocks * ratio;

  const uint64_t mask_base = uint64_t(row) * uint64_t(out_T);
  for (uint32_t t = tid; t < out_T; t += threads) {
    const bool in_tail = (t >= tail_start);
    const bool causal = (int32_t(t) <= qpos);
    dense_mask[mask_base + t] = in_tail && causal;
  }
  threadgroup_barrier(mem_flags::mem_device);

  const uint64_t blk_base = uint64_t(row) * uint64_t(K);
  for (uint32_t j = tid; j < K; j += threads) {
    if (block_valid[blk_base + j]) {
      const uint32_t b = uint32_t(block_ids[blk_base + j]);
      const uint32_t t0 = b * ratio;
      for (uint32_t r = 0u; r < ratio; ++r) {
        const uint32_t tok = t0 + r;
        if (tok < out_T && int32_t(tok) <= qpos) {
          dense_mask[mask_base + tok] = true;
        }
      }
    }
  }

// END _EPILOGUE_DENSE_MASK_SOURCE

// MARK: - _EPILOGUE_ROW_TOKENS_SOURCE

  const MtplxQsaDesc desc = unpack_qsa_desc(desc_u32);
  const uint32_t row = thread_position_in_grid.y;
  const uint32_t slot = thread_position_in_grid.x;
  const uint32_t K = desc.block_topk;
  const uint32_t ratio = desc.compress_ratio;
  const uint32_t block_slots = K * ratio;
  const uint32_t row_width = block_slots + ratio;
  if (row >= desc.num_queries || slot >= row_width) {
    return;
  }

  const int32_t qpos = pos_start_buf[0] + int32_t(row);
  const int32_t logical_raw = logical_blocks_buf[0];
  const uint32_t logical = (logical_raw > 0) ? min(uint32_t(logical_raw), desc.num_blocks) : 0u;
  const uint32_t comp = (qpos + 1 > 0) ? uint32_t((qpos + 1) / int32_t(ratio)) : 0u;
  const uint32_t valid_blocks = min(logical, comp);

  int32_t tok = 0;
  bool ok = false;
  if (slot < block_slots) {
    const uint32_t bslot = slot / ratio;
    const uint32_t within = slot - bslot * ratio;
    const uint64_t b_idx = uint64_t(row) * uint64_t(K) + uint64_t(bslot);
    if (block_valid[b_idx]) {
      tok = block_ids[b_idx] * int32_t(ratio) + int32_t(within);
      ok = (tok <= qpos);
    }
  } else {
    const uint32_t within = slot - block_slots;
    tok = int32_t(valid_blocks * ratio + within);
    ok = (tok <= qpos);
  }
  const uint64_t out_off = uint64_t(row) * uint64_t(row_width) + uint64_t(slot);
  token_ids[out_off] = ok ? tok : 0;
  token_valid[out_off] = ok;

// END _EPILOGUE_ROW_TOKENS_SOURCE
