// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of draft_lm_head.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _FINE_INDEXED_HEADER

#include <metal_stdlib>
using namespace metal;

inline uint32_t _mtplx_unpack_affine(const device uint32_t* w_row, uint32_t k, uint32_t bits) {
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

// END _FINE_INDEXED_HEADER

// MARK: - _FINE_INDEXED_SOURCE

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t m = threadgroup_position_in_grid.y;
  const uint32_t cand_col = threadgroup_position_in_grid.x * 4u + sg;

  const uint32_t K_cands = meta[0];
  const uint32_t H = meta[1];
  const uint32_t num_groups = H / uint32_t(GS);
  const uint32_t packed_k = (H * uint32_t(BITS)) >> 5;

  if (cand_col >= K_cands) {
    return;
  }

  const uint32_t row_id = uint32_t(cand_ids[uint64_t(m) * uint64_t(K_cands) + uint64_t(cand_col)]);
  const device T* x_row = x + uint64_t(m) * uint64_t(H);
  const device uint32_t* w_row = w_packed + uint64_t(row_id) * uint64_t(packed_k);
  const device T* s_row = scales + uint64_t(row_id) * uint64_t(num_groups);
  const device T* b_row = biases + uint64_t(row_id) * uint64_t(num_groups);

  float acc = 0.0f;

  if (BITS == 4) {
    // 1 uint32_t = 8 4-bit weights; 32 lanes read 256 contiguous weights per step.
    for (uint32_t w_base = 0u; w_base < packed_k; w_base += 32u) {
      const uint32_t wi = w_base + lane;
      if (wi < packed_k) {
        const uint32_t k0 = wi << 3;
        const uint32_t g = k0 / uint32_t(GS);
        const uint32_t word = w_row[wi];
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        float qx = 0.0f;
        float xs = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
          const float xv = float(x_row[k0 + j]);
          const float qv = float((word >> (j << 2)) & 0xFu);
          qx = fma(xv, qv, qx);
          xs += xv;
        }
        acc = fma(s, qx, fma(b, xs, acc));
      }
    }
  } else if (BITS == 8) {
    // 1 uint32_t = 4 8-bit weights; 32 lanes read 128 contiguous weights per step.
    for (uint32_t w_base = 0u; w_base < packed_k; w_base += 32u) {
      const uint32_t wi = w_base + lane;
      if (wi < packed_k) {
        const uint32_t k0 = wi << 2;
        const uint32_t g = k0 / uint32_t(GS);
        const uint32_t word = w_row[wi];
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        float qx = 0.0f;
        float xs = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          const float xv = float(x_row[k0 + j]);
          const float qv = float((word >> (j << 3)) & 0xFFu);
          qx = fma(xv, qv, qx);
          xs += xv;
        }
        acc = fma(s, qx, fma(b, xs, acc));
      }
    }
  } else {
    for (uint32_t k = lane; k < H; k += 32u) {
      const uint32_t g = k / uint32_t(GS);
      const float xv = float(x_row[k]);
      const float qv = float(_mtplx_unpack_affine(w_row, k, uint32_t(BITS)));
      const float s = float(s_row[g]);
      const float b = float(b_row[g]);
      acc = fma(xv, fma(s, qv, b), acc);
    }
  }

  acc = simd_sum(acc);
  if (lane == 0u) {
    out[uint64_t(m) * uint64_t(K_cands) + uint64_t(cand_col)] = T(acc);
  }

// END _FINE_INDEXED_SOURCE
