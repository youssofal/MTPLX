# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""MTPLX v3 Class-C Clean-Room Pure-Metal Fused Dense SwiGLU MLP.

Pure-Metal affine kernels (zero private MLX header dependencies) covering
Qwen 4B, 9B, 27B, and Qwen4 Dense (``H in [2048..5120]``, ``I in [6144..17408]``,
``bits in {4, 5, 6, 8}``, ``group_size in {32, 64}``, ``dtype in {float16, bfloat16}``):

1. ``dense_gate_up_swiglu``: fused ``silu(gate(x)) * up(x)`` in ONE launch
   (when ``split_k == 1``), streaming up to 8 verify rows over a single weight
   load in decode/verify GEMV mode and using M5 NAX/MPP or M1-M4 SIMD 32x64x32
   tiled panels (<= 18 KiB TG) for prefill/wide batches.
2. ``dense_down_residual``: fused ``down(h) + residual`` in ONE launch
   (when ``split_k == 1``), with matching decode/verify multi-row GEMV and
   M5 NAX/MPP or M1-M4 SIMD tiled panel paths.
3. Runtime lock-free ``split_k`` (zero cross-die global atomics) auto-scaled
   from device GPU core count to saturate M5 Ultra's dual-die 1.2 TB/s fabric.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from mtplx.kernels import launch_cuts
from mtplx.kernels.v3_affine_panel import (
    V3DeviceProfile,
    _dtype_tag,
    _load_v3_common_header,
    _v3_preamble,
    detect_device_profile,
    select_split_k,
    supports_simdgroup_bfloat8x8,
)

CUT = "v3_dense_mlp"

SUPPORTED_BITS = (4, 5, 6, 8)
SUPPORTED_GROUP_SIZES = (32, 64)
SUPPORTED_DTYPES = (mx.float16, mx.bfloat16)

_DENSE_PANEL_TG = """
constant constexpr uint32_t kDenseBM = 32u;
constant constexpr uint32_t kDenseBN = 64u;
constant constexpr uint32_t kDenseBK = 32u;
constant constexpr uint32_t kDenseNumSGs = 4u;

struct V3DenseDesc {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t bits;
  uint32_t group_size;
  uint32_t split_k;
  uint32_t flags;   // bit 0: add residual
  uint32_t m_offset;
};

#if MTPLX_HAS_METAL4_MPP
struct V3DensePanelTg {
  mtplx_io_t x[kDenseBM * kDenseBK];     // 2,048 B
  uint8_t q[kDenseBN * kDenseBK];        // 2,048 B
  float x_sum[kDenseBM];                 //   128 B
  float scale[kDenseBN];                 //   256 B
  float bias[kDenseBN];                  //   256 B
};                                       // Total = 4,736 B (4.625 KiB <= 18 KiB)
#else
struct V3DensePanelTg {
  mtplx_sg_elem_t x[kDenseBM * kDenseBK];  // 2,048 B (16-bit) or 4,096 B (M1/M2 BF16->FP32)
  mtplx_sg_elem_t q[kDenseBN * kDenseBK];  // 4,096 B (16-bit) or 8,192 B (M1/M2 BF16->FP32)
  float c8x8[kDenseNumSGs * 64u];          // 1,024 B
  float x_sum[kDenseBM];                   //   128 B
  float scale[kDenseBN];                   //   256 B
  float bias[kDenseBN];                    //   256 B
};                                         // Total = 7,808 B (7.625 KiB) or 13,952 B (13.625 KiB) <= 18 KiB
#endif

static_assert(sizeof(V3DensePanelTg) <= kMoePanelMaxTgBytes,
              "v3_dense_mlp panel exceeded 18 KiB threadgroup memory ceiling");
"""

_DENSE_DESC_ONLY = """
struct V3DenseDesc {
  uint32_t M;
  uint32_t K;
  uint32_t N;
  uint32_t bits;
  uint32_t group_size;
  uint32_t split_k;
  uint32_t flags;
  uint32_t m_offset;
};

// Each SIMD lane reads the same bit position in every 32-code stripe.
// Clamp the last two-byte window to the stripe, even in the final row.
template <uint Bits, uint Group, uint Rows>
inline void dense_subbyte_pair(
    const device uint* w0, const device mtplx_io_t* s0, const device mtplx_io_t* b0,
    const device uint* w1, const device mtplx_io_t* s1, const device mtplx_io_t* b1,
    const device mtplx_io_t* thread (&x_rows)[Rows], uint lane, uint first, uint end,
    thread float (&acc0)[Rows], thread float (&acc1)[Rows]) {
  constexpr uint bytes = 4 * Bits;
  const uint byte = min((lane * Bits) >> 3, bytes - 2);
  const uint shift = lane * Bits - 8 * byte;
  const device uchar* a = reinterpret_cast<const device uchar*>(w0) + byte;
  const device uchar* b = reinterpret_cast<const device uchar*>(w1) + byte;
  #pragma unroll 4
  for (uint g = first; g < end; ++g) {
    const float2 scale = float2(s0[g], s1[g]);
    const float2 bias = float2(b0[g], b1[g]);
    #pragma unroll
    for (uint stripe = 0; stripe < Group / 32; ++stripe) {
      const uint k = g * Group + 32 * stripe;
      const uint offset = (k / 32) * bytes;
      const uint2 words = uint2(as_type<ushort>(*reinterpret_cast<const device packed_uchar2*>(a + offset)),
                                as_type<ushort>(*reinterpret_cast<const device packed_uchar2*>(b + offset)));
      const uint2 q = (words >> shift) & ((1u << Bits) - 1);
      const float2 weight = fma(scale, float2(q), bias);
      #pragma unroll
      for (uint m = 0; m < Rows; ++m) {
        const float xv = float(x_rows[m][k + lane]);
        acc0[m] = fma(xv, weight.x, acc0[m]);
        acc1[m] = fma(xv, weight.y, acc1[m]);
      }
    }
  }
}
"""


# ---------------------------------------------------------------------------
# Kernel 1: Multi-Row Vectorized Decode/Verify Gate+Up+SwiGLU GEMV (split_k>=1)
# ---------------------------------------------------------------------------

_GEMV_GATE_UP_SWIGLU_BODY = """
  const V3DenseDesc desc = *reinterpret_cast<const device V3DenseDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m_base = desc.m_offset + tgid.y * uint32_t(ROWS);
  if (m_base >= desc.M || k_split >= split_k) {
    return;
  }
  const uint32_t m_valid = min(uint32_t(ROWS), desc.M - m_base);

  const uint32_t gn = tgid.x * 4u + sg;
  if (gn >= desc.N) {
    return;
  }

  const uint32_t packed_k = (desc.K * uint32_t(BITS)) >> 5;
  const uint32_t num_groups = (GS == 64) ? (desc.K >> 6) : (desc.K >> 5);
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * uint32_t(GS);
  const uint32_t k_end = g_end * uint32_t(GS);

  const uint64_t w_base = uint64_t(gn) * uint64_t(packed_k);
  const uint64_t sb_base = uint64_t(gn) * uint64_t(num_groups);

  float g_acc[ROWS];
  float u_acc[ROWS];
  const device mtplx_io_t* x_rows[ROWS];
  #pragma unroll
  for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
    g_acc[m] = 0.0f;
    u_acc[m] = 0.0f;
    x_rows[m] = x + uint64_t(min(m_base + m, desc.M - 1u)) * uint64_t(desc.K);
  }

  if (BITS == 4) {
    // 256-byte coalesced uint2 loads, unpacked in two 8-weight halves across ROWS (zero register spill!).
    const device uint2* gw2 = reinterpret_cast<const device uint2*>(gate_w + w_base);
    const device uint2* uw2 = reinterpret_cast<const device uint2*>(up_w + w_base);
    const uint32_t w2_begin = k_begin >> 4;
    const uint32_t w2_end = k_end >> 4;
    for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
      const uint32_t k0 = wi << 4;
      const uint32_t g = (GS == 64) ? (k0 >> 6) : (k0 >> 5);
      const uint2 gw = gw2[wi];
      const uint2 uw = uw2[wi];
      const float gs = float(gate_s[sb_base + g]);
      const float gb = float(gate_b[sb_base + g]);
      const float us = float(up_s[sb_base + g]);
      const float ub = float(up_b[sb_base + g]);

      {
        const float4 gw_lo = fma(float4(float(gw.x & 0xFu), float((gw.x >> 4) & 0xFu), float((gw.x >> 8) & 0xFu), float((gw.x >> 12) & 0xFu)), gs, gb);
        const float4 gw_hi = fma(float4(float((gw.x >> 16) & 0xFu), float((gw.x >> 20) & 0xFu), float((gw.x >> 24) & 0xFu), float((gw.x >> 28) & 0xFu)), gs, gb);
        const float4 uw_lo = fma(float4(float(uw.x & 0xFu), float((uw.x >> 4) & 0xFu), float((uw.x >> 8) & 0xFu), float((uw.x >> 12) & 0xFu)), us, ub);
        const float4 uw_hi = fma(float4(float((uw.x >> 16) & 0xFu), float((uw.x >> 20) & 0xFu), float((uw.x >> 24) & 0xFu), float((uw.x >> 28) & 0xFu)), us, ub);
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
          const device mtplx_io_t* xr = x_rows[m] + k0;
          const float4 x_lo = mtplx_load4_f32(xr);
          const float4 x_hi = mtplx_load4_f32(xr + 4u);
          g_acc[m] += dot(x_lo, gw_lo) + dot(x_hi, gw_hi);
          u_acc[m] += dot(x_lo, uw_lo) + dot(x_hi, uw_hi);
        }
      }
      {
        const float4 gw_lo = fma(float4(float(gw.y & 0xFu), float((gw.y >> 4) & 0xFu), float((gw.y >> 8) & 0xFu), float((gw.y >> 12) & 0xFu)), gs, gb);
        const float4 gw_hi = fma(float4(float((gw.y >> 16) & 0xFu), float((gw.y >> 20) & 0xFu), float((gw.y >> 24) & 0xFu), float((gw.y >> 28) & 0xFu)), gs, gb);
        const float4 uw_lo = fma(float4(float(uw.y & 0xFu), float((uw.y >> 4) & 0xFu), float((uw.y >> 8) & 0xFu), float((uw.y >> 12) & 0xFu)), us, ub);
        const float4 uw_hi = fma(float4(float((uw.y >> 16) & 0xFu), float((uw.y >> 20) & 0xFu), float((uw.y >> 24) & 0xFu), float((uw.y >> 28) & 0xFu)), us, ub);
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
          const device mtplx_io_t* xr = x_rows[m] + k0 + 8u;
          const float4 x_lo = mtplx_load4_f32(xr);
          const float4 x_hi = mtplx_load4_f32(xr + 4u);
          g_acc[m] += dot(x_lo, gw_lo) + dot(x_hi, gw_hi);
          u_acc[m] += dot(x_lo, uw_lo) + dot(x_hi, uw_hi);
        }
      }
    }
  } else if (BITS == 8) {
    const uint32_t w_begin = k_begin >> 2;
    const uint32_t w_end = k_end >> 2;
    for (uint32_t wi = w_begin + lane; wi < w_end; wi += 32u) {
      const uint32_t k0 = wi << 2;
      const uint32_t g = (GS == 64) ? (k0 >> 6) : (k0 >> 5);
      const uint32_t gw = gate_w[w_base + wi];
      const uint32_t uw = up_w[w_base + wi];
      const float gs = float(gate_s[sb_base + g]);
      const float gb = float(gate_b[sb_base + g]);
      const float us = float(up_s[sb_base + g]);
      const float ub = float(up_b[sb_base + g]);

      const float4 gw4 = fma(float4(float(gw & 0xFFu), float((gw >> 8) & 0xFFu), float((gw >> 16) & 0xFFu), float((gw >> 24) & 0xFFu)), gs, gb);
      const float4 uw4 = fma(float4(float(uw & 0xFFu), float((uw >> 8) & 0xFFu), float((uw >> 16) & 0xFFu), float((uw >> 24) & 0xFFu)), us, ub);

      #pragma unroll
      for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
        const float4 xv = mtplx_load4_f32(x_rows[m] + k0);
        g_acc[m] += dot(xv, gw4);
        u_acc[m] += dot(xv, uw4);
      }
    }
  } else {
    dense_subbyte_pair<BITS, GS, ROWS>(
        gate_w + w_base, gate_s + sb_base, gate_b + sb_base,
        up_w + w_base, up_s + sb_base, up_b + sb_base,
        x_rows, lane, g_begin, g_end, g_acc, u_acc);
  }

  #pragma unroll
  for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
    if (m < m_valid) {
      const float gv = simd_sum(g_acc[m]);
      const float uv = simd_sum(u_acc[m]);
      if (lane == 0u) {
        const uint32_t row = m_base + m;
#if MTPLX_SPLIT_OUT == 0
        out[uint64_t(row) * uint64_t(desc.N) + uint64_t(gn)] = mtplx_io_t((gv / (1.0f + metal::exp(-gv))) * uv);
#else
        const uint64_t base = ((uint64_t(k_split) * uint64_t(desc.M) + uint64_t(row)) * 2u) * uint64_t(desc.N);
        out[base + uint64_t(gn)] = gv;
        out[base + uint64_t(desc.N) + uint64_t(gn)] = uv;
#endif
      }
    }
  }
"""


# ---------------------------------------------------------------------------
# Kernel 2: Multi-Row Coalesced 32-Lane-Per-Channel Down+Residual GEMV
# ---------------------------------------------------------------------------

_GEMV_DOWN_RESIDUAL_BODY = """
  const V3DenseDesc desc = *reinterpret_cast<const device V3DenseDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m_base = desc.m_offset + tgid.y * uint32_t(ROWS);
  if (m_base >= desc.M || k_split >= split_k) {
    return;
  }
  const uint32_t m_valid = min(uint32_t(ROWS), desc.M - m_base);

  // Two output channels per simdgroup (8 channels/TG) -> halves x loads & BF16 unpacks!
  const uint32_t gn0 = (tgid.x * 4u + sg) * 2u;
  if (gn0 >= desc.N) {
    return;
  }
  const uint32_t gn1 = gn0 + 1u;
  const bool has1 = (gn1 < desc.N);
  const uint32_t gn1_safe = has1 ? gn1 : gn0;

  const uint32_t packed_k = (desc.K * uint32_t(BITS)) >> 5;
  const uint32_t num_groups = (GS == 64) ? (desc.K >> 6) : (desc.K >> 5);
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * uint32_t(GS);
  const uint32_t k_end = g_end * uint32_t(GS);

  const uint64_t w_base0 = uint64_t(gn0) * uint64_t(packed_k);
  const uint64_t w_base1 = uint64_t(gn1_safe) * uint64_t(packed_k);
  const uint64_t sb_base0 = uint64_t(gn0) * uint64_t(num_groups);
  const uint64_t sb_base1 = uint64_t(gn1_safe) * uint64_t(num_groups);

  float acc0[ROWS];
  float acc1[ROWS];
  const device mtplx_io_t* x_rows[ROWS];
  #pragma unroll
  for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
    x_rows[m] = x + uint64_t(min(m_base + m, desc.M - 1u)) * uint64_t(desc.K);
  }

  if (BITS == 4) {
    const device uint2* dw2_0 = reinterpret_cast<const device uint2*>(down_w + w_base0);
    const device uint2* dw2_1 = reinterpret_cast<const device uint2*>(down_w + w_base1);
    const uint32_t w2_begin = k_begin >> 4;
    const uint32_t w2_end = k_end >> 4;
    for (uint32_t wi = w2_begin + lane; wi < w2_end; wi += 32u) {
      const uint32_t k0 = wi << 4;
      const uint32_t g = (GS == 64) ? (k0 >> 6) : (k0 >> 5);
      const uint2 d0 = dw2_0[wi];
      const uint2 d1 = dw2_1[wi];
      const float ds0 = float(down_s[sb_base0 + g]);
      const float db0 = float(down_b[sb_base0 + g]);
      const float ds1 = float(down_s[sb_base1 + g]);
      const float db1 = float(down_b[sb_base1 + g]);

      {
        const float4 a_lo = fma(float4(float(d0.x & 0xFu), float((d0.x >> 4) & 0xFu), float((d0.x >> 8) & 0xFu), float((d0.x >> 12) & 0xFu)), ds0, db0);
        const float4 a_hi = fma(float4(float((d0.x >> 16) & 0xFu), float((d0.x >> 20) & 0xFu), float((d0.x >> 24) & 0xFu), float((d0.x >> 28) & 0xFu)), ds0, db0);
        const float4 b_lo = fma(float4(float(d1.x & 0xFu), float((d1.x >> 4) & 0xFu), float((d1.x >> 8) & 0xFu), float((d1.x >> 12) & 0xFu)), ds1, db1);
        const float4 b_hi = fma(float4(float((d1.x >> 16) & 0xFu), float((d1.x >> 20) & 0xFu), float((d1.x >> 24) & 0xFu), float((d1.x >> 28) & 0xFu)), ds1, db1);
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
          const device mtplx_io_t* xr = x_rows[m] + k0;
          const float4 x_lo = mtplx_load4_f32(xr);
          const float4 x_hi = mtplx_load4_f32(xr + 4u);
          acc0[m] += dot(x_lo, a_lo) + dot(x_hi, a_hi);
          acc1[m] += dot(x_lo, b_lo) + dot(x_hi, b_hi);
        }
      }
      {
        const float4 a_lo = fma(float4(float(d0.y & 0xFu), float((d0.y >> 4) & 0xFu), float((d0.y >> 8) & 0xFu), float((d0.y >> 12) & 0xFu)), ds0, db0);
        const float4 a_hi = fma(float4(float((d0.y >> 16) & 0xFu), float((d0.y >> 20) & 0xFu), float((d0.y >> 24) & 0xFu), float((d0.y >> 28) & 0xFu)), ds0, db0);
        const float4 b_lo = fma(float4(float(d1.y & 0xFu), float((d1.y >> 4) & 0xFu), float((d1.y >> 8) & 0xFu), float((d1.y >> 12) & 0xFu)), ds1, db1);
        const float4 b_hi = fma(float4(float((d1.y >> 16) & 0xFu), float((d1.y >> 20) & 0xFu), float((d1.y >> 24) & 0xFu), float((d1.y >> 28) & 0xFu)), ds1, db1);
        #pragma unroll
        for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
          const device mtplx_io_t* xr = x_rows[m] + k0 + 8u;
          const float4 x_lo = mtplx_load4_f32(xr);
          const float4 x_hi = mtplx_load4_f32(xr + 4u);
          acc0[m] += dot(x_lo, a_lo) + dot(x_hi, a_hi);
          acc1[m] += dot(x_lo, b_lo) + dot(x_hi, b_hi);
        }
      }
    }
  } else if (BITS == 8) {
    const uint32_t w_begin = k_begin >> 2;
    const uint32_t w_end = k_end >> 2;
    for (uint32_t wi = w_begin + lane; wi < w_end; wi += 32u) {
      const uint32_t k0 = wi << 2;
      const uint32_t g = (GS == 64) ? (k0 >> 6) : (k0 >> 5);
      const uint32_t dw0 = down_w[w_base0 + wi];
      const uint32_t dw1 = down_w[w_base1 + wi];
      const float ds0 = float(down_s[sb_base0 + g]);
      const float db0 = float(down_b[sb_base0 + g]);
      const float ds1 = float(down_s[sb_base1 + g]);
      const float db1 = float(down_b[sb_base1 + g]);
      const float4 a4 = fma(float4(float(dw0 & 0xFFu), float((dw0 >> 8) & 0xFFu), float((dw0 >> 16) & 0xFFu), float((dw0 >> 24) & 0xFFu)), ds0, db0);
      const float4 b4 = fma(float4(float(dw1 & 0xFFu), float((dw1 >> 8) & 0xFFu), float((dw1 >> 16) & 0xFFu), float((dw1 >> 24) & 0xFFu)), ds1, db1);

      #pragma unroll
      for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
        const float4 xv = mtplx_load4_f32(x_rows[m] + k0);
        acc0[m] += dot(xv, a4);
        acc1[m] += dot(xv, b4);
      }
    }
  } else {
    dense_subbyte_pair<BITS, GS, ROWS>(
        down_w + w_base0, down_s + sb_base0, down_b + sb_base0,
        down_w + w_base1, down_s + sb_base1, down_b + sb_base1,
        x_rows, lane, g_begin, g_end, acc0, acc1);
  }

  const bool add_res = (desc.flags & 1u) != 0u;
  #pragma unroll
  for (uint32_t m = 0u; m < uint32_t(ROWS); ++m) {
    if (m < m_valid) {
      float v0 = simd_sum(acc0[m]);
      float v1 = simd_sum(acc1[m]);
      if (lane == 0u) {
        const uint32_t row = m_base + m;
#if MTPLX_SPLIT_OUT == 0
        const uint64_t off0 = uint64_t(row) * uint64_t(desc.N) + uint64_t(gn0);
        if (add_res) {
          v0 += float(residual[off0]);
        }
        out[off0] = mtplx_io_t(v0);
        if (has1) {
          const uint64_t off1 = off0 + 1u;
          if (add_res) {
            v1 += float(residual[off1]);
          }
          out[off1] = mtplx_io_t(v1);
        }
#else
        const uint64_t p_base = (uint64_t(k_split) * uint64_t(desc.M) + uint64_t(row)) * uint64_t(desc.N);
        out[p_base + uint64_t(gn0)] = v0;
        if (has1) {
          out[p_base + uint64_t(gn1)] = v1;
        }
#endif
      }
    }
  }
"""


# ---------------------------------------------------------------------------
# Kernel 3 & 4: Tiled 32x64x32 Panel Dense Gate+Up+SwiGLU & Down+Residual
#   - M5 NAX/MPP (4.6 KiB TG) AND M1-M4 SIMD (7.6 KiB TG), both <= 18 KiB!
# ---------------------------------------------------------------------------

_PANEL_DENSE_GATE_UP_BODY = """
  const V3DenseDesc desc = *reinterpret_cast<const device V3DenseDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m_tile = tgid.y * kDenseBM;
  const uint32_t n_tile = tgid.x * kDenseBN;
  if (m_tile >= desc.M || n_tile >= desc.N || k_split >= split_k) {
    return;
  }

  const uint32_t m_valid = min(kDenseBM, desc.M - m_tile);
  const uint32_t n_valid = min(kDenseBN, desc.N - n_tile);
  const uint32_t num_groups = desc.K / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * desc.group_size;
  const uint32_t k_end = g_end * desc.group_size;
  const uint32_t packed_k = (desc.K * desc.bits) >> 5;

  threadgroup V3DensePanelTg tg;
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;

#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;
  auto tA_sg = tensor<threadgroup mtplx_io_t, extents<int, 32, 16>, tensor_inline>(
      &tg.x[sg_m * 16u * kDenseBK], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup uint8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.q[sg_n * 32u * kDenseBK], extents<int, 32, 32>());
  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_gate = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_up   = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  #pragma unroll
  for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
    if (ct_gate.is_valid_element(i)) {
      ct_gate[i] = 0.0f;
      ct_up[i] = 0.0f;
    }
  }
#else
  float gate_reg[2][4][2];
  float up_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      gate_reg[tm][tn][0] = 0.0f; gate_reg[tm][tn][1] = 0.0f;
      up_reg[tm][tn][0] = 0.0f;   up_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kDenseBK) {
    const uint32_t g = k0 / desc.group_size;

    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t lm = sg * 8u + r;
      float xv = 0.0f;
      if (lm < m_valid && (k0 + lane) < k_end) {
        xv = float(x[uint64_t(m_tile + lm) * uint64_t(desc.K) + uint64_t(k0 + lane)]);
      }
#if MTPLX_HAS_METAL4_MPP
      tg.x[lm * kDenseBK + lane] = mtplx_io_t(xv);
#else
      tg.x[lm * kDenseBK + lane] = mtplx_sg_elem_t(xv);
#endif
      const float rsum = simd_sum(xv);
      if (lane == 0u) tg.x_sum[lm] = rsum;
    }

    // Gate tile
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t ln = sg * 16u + r;
      uint32_t qv = 0u;
      if (ln < n_valid) {
        const uint32_t gn = n_tile + ln;
        if ((k0 + lane) < k_end) {
          qv = unpack_affine_q(gate_w + uint64_t(gn) * uint64_t(packed_k), k0 + lane, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sbi = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[ln] = float(gate_s[sbi]);
          tg.bias[ln] = float(gate_b[sbi]);
        }
      } else if (lane == 0u) {
        tg.scale[ln] = 0.0f; tg.bias[ln] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[ln * kDenseBK + lane] = uint8_t(qv);
#else
      tg.q[ln * kDenseBK + lane] = mtplx_sg_elem_t(qv);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
      if (ct_gate.is_valid_element(i)) {
        const auto coord = ct_gate.get_multidimensional_index(i);
        const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
        ct_gate[i] = fma(tg.scale[ln], ct_tile[i], ct_gate[i] + tg.bias[ln] * tg.x_sum[lm]);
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
        for (uint32_t kk = 0u; kk < kDenseBK; kk += 8u) {
          mtplx_sg8x8_t a_blk, b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kDenseBK + kk], kDenseBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.q[n_off * kDenseBK + kk], kDenseBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t lm = m_off + (flat >> 3);
          const uint32_t ln = n_off + (flat & 7u);
          gate_reg[tm][tn][e] = fma(tg.scale[ln], tg.c8x8[sg * 64u + flat], gate_reg[tm][tn][e] + tg.bias[ln] * tg.x_sum[lm]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Up tile (reusing tg.x and tg.x_sum!)
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t ln = sg * 16u + r;
      uint32_t qv = 0u;
      if (ln < n_valid) {
        const uint32_t gn = n_tile + ln;
        if ((k0 + lane) < k_end) {
          qv = unpack_affine_q(up_w + uint64_t(gn) * uint64_t(packed_k), k0 + lane, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sbi = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[ln] = float(up_s[sbi]);
          tg.bias[ln] = float(up_b[sbi]);
        }
      } else if (lane == 0u) {
        tg.scale[ln] = 0.0f; tg.bias[ln] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[ln * kDenseBK + lane] = uint8_t(qv);
#else
      tg.q[ln * kDenseBK + lane] = mtplx_sg_elem_t(qv);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_up.get_capacity(); ++i) {
      if (ct_up.is_valid_element(i)) {
        const auto coord = ct_up.get_multidimensional_index(i);
        const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
        ct_up[i] = fma(tg.scale[ln], ct_tile[i], ct_up[i] + tg.bias[ln] * tg.x_sum[lm]);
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
        for (uint32_t kk = 0u; kk < kDenseBK; kk += 8u) {
          mtplx_sg8x8_t a_blk, b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kDenseBK + kk], kDenseBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.q[n_off * kDenseBK + kk], kDenseBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t lm = m_off + (flat >> 3);
          const uint32_t ln = n_off + (flat & 7u);
          up_reg[tm][tn][e] = fma(tg.scale[ln], tg.c8x8[sg * 64u + flat], up_reg[tm][tn][e] + tg.bias[ln] * tg.x_sum[lm]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_gate.get_capacity(); ++i) {
    if (ct_gate.is_valid_element(i)) {
      const auto coord = ct_gate.get_multidimensional_index(i);
      const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
      if (lm < m_valid && ln < n_valid) {
        const uint32_t gm = m_tile + lm;
        const uint32_t gn = n_tile + ln;
        const float gv = ct_gate[i];
        const float uv = ct_up[i];
#if MTPLX_SPLIT_OUT == 0
        out[uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn)] = mtplx_io_t((gv / (1.0f + metal::exp(-gv))) * uv);
#else
        const uint64_t base = ((uint64_t(k_split) * uint64_t(desc.M) + uint64_t(gm)) * 2u) * uint64_t(desc.N) + uint64_t(gn);
        out[base] = gv;
        out[base + uint64_t(desc.N)] = uv;
#endif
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
        const uint32_t lm = m_off + (flat >> 3);
        const uint32_t ln = n_off + (flat & 7u);
        if (lm < m_valid && ln < n_valid) {
          const uint32_t gm = m_tile + lm;
          const uint32_t gn = n_tile + ln;
          const float gv = gate_reg[tm][tn][e];
          const float uv = up_reg[tm][tn][e];
#if MTPLX_SPLIT_OUT == 0
          out[uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn)] = mtplx_io_t((gv / (1.0f + metal::exp(-gv))) * uv);
#else
          const uint64_t base = ((uint64_t(k_split) * uint64_t(desc.M) + uint64_t(gm)) * 2u) * uint64_t(desc.N) + uint64_t(gn);
          out[base] = gv;
          out[base + uint64_t(desc.N)] = uv;
#endif
        }
      }
    }
  }
#endif
"""

_PANEL_DENSE_DOWN_BODY = """
  const V3DenseDesc desc = *reinterpret_cast<const device V3DenseDesc*>(desc_u32);
  const uint3 tgid = threadgroup_position_in_grid;
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;

  const uint32_t split_k = max(desc.split_k, 1u);
  const uint32_t k_split = tgid.z;
  const uint32_t m_tile = tgid.y * kDenseBM;
  const uint32_t n_tile = tgid.x * kDenseBN;
  if (m_tile >= desc.M || n_tile >= desc.N || k_split >= split_k) {
    return;
  }

  const uint32_t m_valid = min(kDenseBM, desc.M - m_tile);
  const uint32_t n_valid = min(kDenseBN, desc.N - n_tile);
  const uint32_t num_groups = desc.K / desc.group_size;
  const uint32_t groups_per_split = (num_groups + split_k - 1u) / split_k;
  const uint32_t g_begin = k_split * groups_per_split;
  const uint32_t g_end = min(num_groups, g_begin + groups_per_split);
  const uint32_t k_begin = g_begin * desc.group_size;
  const uint32_t k_end = g_end * desc.group_size;
  const uint32_t packed_k = (desc.K * desc.bits) >> 5;

  threadgroup V3DensePanelTg tg;
  const uint32_t sg_m = sg >> 1;
  const uint32_t sg_n = sg & 1u;

#if MTPLX_HAS_METAL4_MPP
  constexpr auto matmul_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  mpp::tensor_ops::matmul2d<matmul_desc, execution_simdgroup> mm;
  auto tA_sg = tensor<threadgroup mtplx_io_t, extents<int, 32, 16>, tensor_inline>(
      &tg.x[sg_m * 16u * kDenseBK], extents<int, 32, 16>());
  auto tB_sg = tensor<threadgroup uint8_t, extents<int, 32, 32>, tensor_inline>(
      &tg.q[sg_n * 32u * kDenseBK], extents<int, 32, 32>());
  auto ct_tile = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  auto ct_acc  = mm.get_destination_cooperative_tensor<decltype(tA_sg), decltype(tB_sg), float>();
  #pragma unroll
  for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) ct_acc[i] = 0.0f;
  }
#else
  float acc_reg[2][4][2];
  #pragma unroll
  for (uint32_t tm = 0u; tm < 2u; ++tm) {
    #pragma unroll
    for (uint32_t tn = 0u; tn < 4u; ++tn) {
      acc_reg[tm][tn][0] = 0.0f; acc_reg[tm][tn][1] = 0.0f;
    }
  }
#endif

  for (uint32_t k0 = k_begin; k0 < k_end; k0 += kDenseBK) {
    const uint32_t g = k0 / desc.group_size;

    #pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t lm = sg * 8u + r;
      float xv = 0.0f;
      if (lm < m_valid && (k0 + lane) < k_end) {
        xv = float(x[uint64_t(m_tile + lm) * uint64_t(desc.K) + uint64_t(k0 + lane)]);
      }
#if MTPLX_HAS_METAL4_MPP
      tg.x[lm * kDenseBK + lane] = mtplx_io_t(xv);
#else
      tg.x[lm * kDenseBK + lane] = mtplx_sg_elem_t(xv);
#endif
      const float rsum = simd_sum(xv);
      if (lane == 0u) tg.x_sum[lm] = rsum;
    }

    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
      const uint32_t ln = sg * 16u + r;
      uint32_t qv = 0u;
      if (ln < n_valid) {
        const uint32_t gn = n_tile + ln;
        if ((k0 + lane) < k_end) {
          qv = unpack_affine_q(down_w + uint64_t(gn) * uint64_t(packed_k), k0 + lane, desc.bits);
        }
        if (lane == 0u) {
          const uint64_t sbi = uint64_t(gn) * uint64_t(num_groups) + uint64_t(g);
          tg.scale[ln] = float(down_s[sbi]);
          tg.bias[ln] = float(down_b[sbi]);
        }
      } else if (lane == 0u) {
        tg.scale[ln] = 0.0f; tg.bias[ln] = 0.0f;
      }
#if MTPLX_HAS_METAL4_MPP
      tg.q[ln * kDenseBK + lane] = uint8_t(qv);
#else
      tg.q[ln * kDenseBK + lane] = mtplx_sg_elem_t(qv);
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if MTPLX_HAS_METAL4_MPP
    mm.run(tA_sg, tB_sg, ct_tile);
    #pragma unroll
    for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
      if (ct_acc.is_valid_element(i)) {
        const auto coord = ct_acc.get_multidimensional_index(i);
        const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
        const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
        ct_acc[i] = fma(tg.scale[ln], ct_tile[i], ct_acc[i] + tg.bias[ln] * tg.x_sum[lm]);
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
        for (uint32_t kk = 0u; kk < kDenseBK; kk += 8u) {
          mtplx_sg8x8_t a_blk, b_blk;
          simdgroup_load(a_blk, &tg.x[m_off * kDenseBK + kk], kDenseBK, ulong2(0, 0), false);
          simdgroup_load(b_blk, &tg.q[n_off * kDenseBK + kk], kDenseBK, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(c_blk, a_blk, b_blk, c_blk);
        }
        simdgroup_store(c_blk, &tg.c8x8[sg * 64u], 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint32_t e = 0u; e < 2u; ++e) {
          const uint32_t flat = lane + e * 32u;
          const uint32_t lm = m_off + (flat >> 3);
          const uint32_t ln = n_off + (flat & 7u);
          acc_reg[tm][tn][e] = fma(tg.scale[ln], tg.c8x8[sg * 64u + flat], acc_reg[tm][tn][e] + tg.bias[ln] * tg.x_sum[lm]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const bool add_res = (desc.flags & 1u) != 0u;
#if MTPLX_HAS_METAL4_MPP
  #pragma unroll
  for (uint16_t i = 0; i < ct_acc.get_capacity(); ++i) {
    if (ct_acc.is_valid_element(i)) {
      const auto coord = ct_acc.get_multidimensional_index(i);
      const uint32_t ln = sg_n * 32u + uint32_t(coord[0]);
      const uint32_t lm = sg_m * 16u + uint32_t(coord[1]);
      if (lm < m_valid && ln < n_valid) {
        const uint32_t gm = m_tile + lm;
        const uint32_t gn = n_tile + ln;
        float v = ct_acc[i];
#if MTPLX_SPLIT_OUT == 0
        const uint64_t off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);
        if (add_res) v += float(residual[off]);
        out[off] = mtplx_io_t(v);
#else
        out[(uint64_t(k_split) * uint64_t(desc.M) + uint64_t(gm)) * uint64_t(desc.N) + uint64_t(gn)] = v;
#endif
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
        const uint32_t lm = m_off + (flat >> 3);
        const uint32_t ln = n_off + (flat & 7u);
        if (lm < m_valid && ln < n_valid) {
          const uint32_t gm = m_tile + lm;
          const uint32_t gn = n_tile + ln;
          float v = acc_reg[tm][tn][e];
#if MTPLX_SPLIT_OUT == 0
          const uint64_t off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);
          if (add_res) v += float(residual[off]);
          out[off] = mtplx_io_t(v);
#else
          out[(uint64_t(k_split) * uint64_t(desc.M) + uint64_t(gm)) * uint64_t(desc.N) + uint64_t(gn)] = v;
#endif
        }
      }
    }
  }
#endif
"""


# ---------------------------------------------------------------------------
# Lock-Free Split-K Reducers (Zero Cross-Die Atomics)
# ---------------------------------------------------------------------------

_DENSE_SWIGLU_REDUCE_BODY = """
  const V3DenseDesc desc = *reinterpret_cast<const device V3DenseDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t gm = thread_position_in_grid.y;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.N || gm >= desc.M) return;

  const uint64_t split_stride = uint64_t(desc.M) * 2u * uint64_t(desc.N);
  const uint64_t row_off = uint64_t(gm) * 2u * uint64_t(desc.N) + uint64_t(gn);
  float gv = 0.0f;
  float uv = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    const uint64_t base = uint64_t(s) * split_stride + row_off;
    gv += partials[base];
    uv += partials[base + uint64_t(desc.N)];
  }
  out[uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn)] = mtplx_io_t((gv / (1.0f + metal::exp(-gv))) * uv);
"""

_DENSE_DOWN_REDUCE_BODY = """
  const V3DenseDesc desc = *reinterpret_cast<const device V3DenseDesc*>(desc_u32);
  const uint32_t gn = thread_position_in_grid.x;
  const uint32_t gm = thread_position_in_grid.y;
  const uint32_t split_k = max(desc.split_k, 1u);
  if (gn >= desc.N || gm >= desc.M) return;

  const uint64_t split_stride = uint64_t(desc.M) * uint64_t(desc.N);
  const uint64_t off = uint64_t(gm) * uint64_t(desc.N) + uint64_t(gn);
  float sum = 0.0f;
  for (uint32_t s = 0u; s < split_k; ++s) {
    sum += partials[uint64_t(s) * split_stride + off];
  }
  if ((desc.flags & 1u) != 0u) {
    sum += float(residual[off]);
  }
  out[off] = mtplx_io_t(sum);
"""


# ---------------------------------------------------------------------------
# Cached Kernel Registry
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _gemv_gate_up_kernel(dtype: mx.Dtype, bits: int, gs: int, rows_tile: int, split_out: int):
    tag = f"{_dtype_tag(dtype)}_b{bits}_g{gs}_r{rows_tile}_sp{split_out}"
    header = _v3_preamble(use_mpp=False, dtype=dtype, split_out=split_out, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_gemv_swiglu_{tag}",
        input_names=["x", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_GEMV_GATE_UP_SWIGLU_BODY,
    )


@lru_cache(maxsize=128)
def _gemv_down_kernel(dtype: mx.Dtype, bits: int, gs: int, rows_tile: int, split_out: int):
    tag = f"{_dtype_tag(dtype)}_b{bits}_g{gs}_r{rows_tile}_sp{split_out}"
    header = _v3_preamble(use_mpp=False, dtype=dtype, split_out=split_out, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_gemv_down_{tag}",
        input_names=["x", "down_w", "down_s", "down_b", "residual", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_GEMV_DOWN_RESIDUAL_BODY,
    )


@lru_cache(maxsize=64)
def _panel_gate_up_kernel(
    use_mpp: bool,
    dtype: mx.Dtype,
    split_out: int,
    sg_bfloat_ok: bool = True,
):
    mode_tag = (
        "mpp"
        if use_mpp
        else ("simd_f32" if (dtype == mx.bfloat16 and not sg_bfloat_ok) else "simd")
    )
    tag = f"{mode_tag}_{_dtype_tag(dtype)}_sp{split_out}"
    header = (
        _v3_preamble(
            use_mpp=use_mpp,
            dtype=dtype,
            split_out=split_out,
            need_sg8x8=True,
            sg_bfloat_ok=sg_bfloat_ok,
        )
        + _DENSE_PANEL_TG
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_panel_swiglu_{tag}",
        input_names=["x", "gate_w", "gate_s", "gate_b", "up_w", "up_s", "up_b", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_PANEL_DENSE_GATE_UP_BODY,
    )


@lru_cache(maxsize=64)
def _panel_down_kernel(
    use_mpp: bool,
    dtype: mx.Dtype,
    split_out: int,
    sg_bfloat_ok: bool = True,
):
    mode_tag = (
        "mpp"
        if use_mpp
        else ("simd_f32" if (dtype == mx.bfloat16 and not sg_bfloat_ok) else "simd")
    )
    tag = f"{mode_tag}_{_dtype_tag(dtype)}_sp{split_out}"
    header = (
        _v3_preamble(
            use_mpp=use_mpp,
            dtype=dtype,
            split_out=split_out,
            need_sg8x8=True,
            sg_bfloat_ok=sg_bfloat_ok,
        )
        + _DENSE_PANEL_TG
    )
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_panel_down_{tag}",
        input_names=["x", "down_w", "down_s", "down_b", "residual", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_PANEL_DENSE_DOWN_BODY,
    )


@lru_cache(maxsize=8)
def _dense_swiglu_reduce_kernel(dtype: mx.Dtype):
    header = _v3_preamble(use_mpp=False, dtype=dtype, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_swiglu_splitk_reduce_{_dtype_tag(dtype)}",
        input_names=["partials", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_DENSE_SWIGLU_REDUCE_BODY,
    )


@lru_cache(maxsize=8)
def _dense_down_reduce_kernel(dtype: mx.Dtype):
    header = _v3_preamble(use_mpp=False, dtype=dtype, need_sg8x8=False) + _DENSE_DESC_ONLY
    return mx.fast.metal_kernel(
        name=f"mtplx_v3_dense_down_splitk_reduce_{_dtype_tag(dtype)}",
        input_names=["partials", "residual", "desc_u32"],
        output_names=["out"],
        header=header,
        source=_DENSE_DOWN_REDUCE_BODY,
    )


@lru_cache(maxsize=256)
def _make_dense_desc(m: int, k: int, n: int, bits: int, gs: int, split_k: int, flags: int = 0) -> mx.array:
    return mx.array([int(m), int(k), int(n), int(bits), int(gs), int(split_k), int(flags), 0], dtype=mx.uint32)


@lru_cache(maxsize=4)
def _dummy_res_buf(dtype: mx.Dtype) -> mx.array:
    return mx.zeros((1,), dtype=dtype)


def _validate_dense_args(dtype: mx.Dtype, bits: int, group_size: int, k_dim: int) -> None:
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"v3_dense_mlp supports float16/bfloat16, got {dtype}")
    if int(bits) not in SUPPORTED_BITS:
        raise ValueError(f"v3_dense_mlp supports bits in {SUPPORTED_BITS}, got {bits}")
    if int(group_size) not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"v3_dense_mlp supports group_size in {SUPPORTED_GROUP_SIZES}, got {group_size}")
    if int(k_dim) % int(group_size) != 0:
        raise ValueError(f"k_dim ({k_dim}) must be divisible by group_size ({group_size})")


def _unpack_linear(mod_or_tuple: Any) -> tuple[mx.array, mx.array, mx.array, int, int]:
    if isinstance(mod_or_tuple, tuple):
        if len(mod_or_tuple) == 5:
            return mod_or_tuple
        raise TypeError("Expected (weight, scales, biases, bits, group_size) tuple or QuantizedLinear")
    return (
        mod_or_tuple.weight,
        mod_or_tuple.scales,
        mod_or_tuple.biases,
        int(mod_or_tuple.bits),
        int(mod_or_tuple.group_size),
    )


# ---------------------------------------------------------------------------
# Public High-Level Pure-Metal Dense SwiGLU MLP APIs
# ---------------------------------------------------------------------------


def dense_gate_up_swiglu(
    x: mx.array,
    gate_w: mx.array,
    gate_s: mx.array,
    gate_b: mx.array,
    up_w: mx.array,
    up_s: mx.array,
    up_b: mx.array,
    *,
    bits: int,
    group_size: int,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Fused pure-Metal ``silu(gate(x)) * up(x)`` for affine quantized dense MLP."""
    dtype = x.dtype
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    k_dim = int(x.shape[-1])
    n_dim = int(gate_w.shape[0])
    m_rows = int(x.size // k_dim)
    _validate_dense_args(dtype, bits, group_size, k_dim)

    # Avoid explicit mx.contiguous(): MLX emits a spurious g1_copy even on
    # already row-contiguous arrays whenever a recycled Metal buffer has >16 KiB
    # trailing slack (e.g. 61,440 B GDN conv_state recycled for (4, 5120) BF16
    # = 40,960 B), causing ReplaySite signature_unstable refusals. All dense
    # Metal kernels below use mx.fast.metal_kernel's default
    # ensure_row_contiguous=True, which copies genuinely strided views safely.
    x_2d = x.reshape(m_rows, k_dim)
    prof = profile if profile is not None else detect_device_profile(use_mpp_override=use_mpp)
    eff_mpp = prof.nax_mpp if use_mpp is None else bool(use_mpp)
    num_groups = k_dim // int(group_size)
    use_panel = (mode == "panel") or (mode == "auto" and m_rows > 8)

    if not use_panel:
        rows_tile = min(m_rows, 8)
        m_blocks = (m_rows + rows_tile - 1) // rows_tile
        n_blocks = (n_dim + 3) // 4
        eff_split_k = select_split_k(
            n_blocks * m_blocks,
            num_groups,
            profile=prof,
            split_k_override=split_k,
        )
        desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k)
        grid = (n_blocks * 128, m_blocks, eff_split_k)
        if eff_split_k == 1:
            out_2d = _gemv_gate_up_kernel(dtype, int(bits), int(group_size), rows_tile, 0)(
                inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
                template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
                grid=grid,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_rows, n_dim)],
                output_dtypes=[dtype],
            )[0]
            return out_2d.reshape(*lead_shape, n_dim)

        partials = _gemv_gate_up_kernel(dtype, int(bits), int(group_size), rows_tile, 1)(
            inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
            template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(eff_split_k, m_rows, 2, n_dim)],
            output_dtypes=[mx.float32],
        )[0]
        red_x = ((n_dim + 63) // 64) * 64
        out_2d = _dense_swiglu_reduce_kernel(dtype)(
            inputs=[partials, desc],
            grid=(red_x, m_rows, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    n_tiles = (n_dim + 63) // 64
    m_tiles = (m_rows + 31) // 32
    eff_split_k = select_split_k(
        n_tiles * m_tiles,
        num_groups,
        profile=prof,
        split_k_override=split_k,
    )
    sg_bf16_ok = supports_simdgroup_bfloat8x8(prof.architecture)
    desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k)
    grid = (n_tiles * 128, m_tiles, eff_split_k)
    if eff_split_k == 1:
        out_2d = _panel_gate_up_kernel(eff_mpp, dtype, 0, sg_bf16_ok)(
            inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    partials = _panel_gate_up_kernel(eff_mpp, dtype, 1, sg_bf16_ok)(
        inputs=[x_2d, gate_w, gate_s, gate_b, up_w, up_s, up_b, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(eff_split_k, m_rows, 2, n_dim)],
        output_dtypes=[mx.float32],
    )[0]
    red_x = ((n_dim + 63) // 64) * 64
    out_2d = _dense_swiglu_reduce_kernel(dtype)(
        inputs=[partials, desc],
        grid=(red_x, m_rows, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[dtype],
    )[0]
    return out_2d.reshape(*lead_shape, n_dim)


def dense_down_residual(
    x: mx.array,
    down_w: mx.array,
    down_s: mx.array,
    down_b: mx.array,
    residual: mx.array | None = None,
    *,
    bits: int,
    group_size: int,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Fused pure-Metal ``down(x) + residual`` for affine quantized dense MLP."""
    dtype = x.dtype
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    k_dim = int(x.shape[-1])
    n_dim = int(down_w.shape[0])
    m_rows = int(x.size // k_dim)
    _validate_dense_args(dtype, bits, group_size, k_dim)

    # Same as dense_gate_up_swiglu: avoid explicit mx.contiguous() buffer-slack copies.
    x_2d = x.reshape(m_rows, k_dim)
    has_res = residual is not None
    if has_res:
        res_cast = residual if residual.dtype == dtype else residual.astype(dtype)
        res_buf = res_cast.reshape(m_rows, n_dim)
    else:
        res_buf = _dummy_res_buf(dtype)
    flags = 1 if has_res else 0

    prof = profile if profile is not None else detect_device_profile(use_mpp_override=use_mpp)
    eff_mpp = prof.nax_mpp if use_mpp is None else bool(use_mpp)
    num_groups = k_dim // int(group_size)
    use_panel = (mode == "panel") or (mode == "auto" and m_rows > 8)

    if not use_panel:
        rows_tile = min(m_rows, 8)
        m_blocks = (m_rows + rows_tile - 1) // rows_tile
        n_blocks = (n_dim + 7) // 8
        eff_split_k = select_split_k(
            n_blocks * m_blocks,
            num_groups,
            profile=prof,
            split_k_override=split_k,
        )
        desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k, flags=flags)
        grid = (n_blocks * 128, m_blocks, eff_split_k)
        if eff_split_k == 1:
            out_2d = _gemv_down_kernel(dtype, int(bits), int(group_size), rows_tile, 0)(
                inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
                template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
                grid=grid,
                threadgroup=(128, 1, 1),
                output_shapes=[(m_rows, n_dim)],
                output_dtypes=[dtype],
            )[0]
            return out_2d.reshape(*lead_shape, n_dim)

        partials = _gemv_down_kernel(dtype, int(bits), int(group_size), rows_tile, 1)(
            inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
            template=[("BITS", int(bits)), ("GS", int(group_size)), ("ROWS", rows_tile)],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(eff_split_k, m_rows, n_dim)],
            output_dtypes=[mx.float32],
        )[0]
        red_x = ((n_dim + 63) // 64) * 64
        out_2d = _dense_down_reduce_kernel(dtype)(
            inputs=[partials, res_buf, desc],
            grid=(red_x, m_rows, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    n_tiles = (n_dim + 63) // 64
    m_tiles = (m_rows + 31) // 32
    eff_split_k = select_split_k(
        n_tiles * m_tiles,
        num_groups,
        profile=prof,
        split_k_override=split_k,
    )
    sg_bf16_ok = supports_simdgroup_bfloat8x8(prof.architecture)
    desc = _make_dense_desc(m_rows, k_dim, n_dim, bits, group_size, eff_split_k, flags=flags)
    grid = (n_tiles * 128, m_tiles, eff_split_k)
    if eff_split_k == 1:
        out_2d = _panel_down_kernel(eff_mpp, dtype, 0, sg_bf16_ok)(
            inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
            grid=grid,
            threadgroup=(128, 1, 1),
            output_shapes=[(m_rows, n_dim)],
            output_dtypes=[dtype],
        )[0]
        return out_2d.reshape(*lead_shape, n_dim)

    partials = _panel_down_kernel(eff_mpp, dtype, 1, sg_bf16_ok)(
        inputs=[x_2d, down_w, down_s, down_b, res_buf, desc],
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(eff_split_k, m_rows, n_dim)],
        output_dtypes=[mx.float32],
    )[0]
    red_x = ((n_dim + 63) // 64) * 64
    out_2d = _dense_down_reduce_kernel(dtype)(
        inputs=[partials, res_buf, desc],
        grid=(red_x, m_rows, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(m_rows, n_dim)],
        output_dtypes=[dtype],
    )[0]
    return out_2d.reshape(*lead_shape, n_dim)


def dense_mlp_forward(
    x: mx.array,
    gate_proj: Any,
    up_proj: Any,
    down_proj: Any,
    residual: mx.array | None = None,
    *,
    mode: str = "auto",
    split_k: int | None = None,
    use_mpp: bool | None = None,
    profile: V3DeviceProfile | None = None,
) -> mx.array:
    """Full dense SwiGLU MLP + optional residual add in 2 pure-Metal launches (``split_k == 1``)."""
    gw, gs, gb, g_bits, g_group = _unpack_linear(gate_proj)
    uw, us, ub, u_bits, u_group = _unpack_linear(up_proj)
    dw, ds, db, d_bits, d_group = _unpack_linear(down_proj)
    if (g_bits, g_group) != (u_bits, u_group):
        raise ValueError(f"gate_proj ({g_bits}-bit/g{g_group}) and up_proj ({u_bits}-bit/g{u_group}) packings differ")

    hidden = dense_gate_up_swiglu(
        x,
        gw,
        gs,
        gb,
        uw,
        us,
        ub,
        bits=g_bits,
        group_size=g_group,
        mode=mode,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=profile,
    )
    out = dense_down_residual(
        hidden,
        dw,
        ds,
        db,
        residual=residual,
        bits=d_bits,
        group_size=d_group,
        mode=mode,
        split_k=split_k,
        use_mpp=use_mpp,
        profile=profile,
    )
    launch_cuts.engaged(CUT)
    return out


def _probe_v3_dense_mlp() -> str | None:
    """Real 1-tile compile+eval parity probe across GEMV and panel dense MLP paths."""
    import mlx.nn as nn

    try:
        _load_v3_common_header()
        m, k_dim, inter = 4, 64, 64
        bits, gs = 4, 32
        keys = mx.random.split(mx.random.key(6302), 5)
        gate_f = mx.random.normal((inter, k_dim), key=keys[0]) * 0.25
        up_f = mx.random.normal((inter, k_dim), key=keys[1]) * 0.25
        down_f = mx.random.normal((k_dim, inter), key=keys[2]) * 0.25
        x_f = mx.random.normal((m, k_dim), key=keys[3]) * 0.5
        res_f = mx.random.normal((m, k_dim), key=keys[4]) * 0.25

        for dtype in SUPPORTED_DTYPES:
            gw, gs_a, gb = mx.quantize(gate_f.astype(dtype), group_size=gs, bits=bits)
            uw, us_a, ub = mx.quantize(up_f.astype(dtype), group_size=gs, bits=bits)
            dw, ds_a, db = mx.quantize(down_f.astype(dtype), group_size=gs, bits=bits)
            x_d = x_f.astype(dtype)
            res_d = res_f.astype(dtype)
            g_ref = mx.quantized_matmul(x_d, gw, gs_a, gb, transpose=True, group_size=gs, bits=bits, mode="affine")
            u_ref = mx.quantized_matmul(x_d, uw, us_a, ub, transpose=True, group_size=gs, bits=bits, mode="affine")
            h_ref = (nn.silu(g_ref) * u_ref).astype(dtype)
            want = (
                mx.quantized_matmul(h_ref, dw, ds_a, db, transpose=True, group_size=gs, bits=bits, mode="affine")
                + res_d
            ).astype(dtype)
            for mode in ("decode", "panel"):
                got = dense_mlp_forward(
                    x_d,
                    (gw, gs_a, gb, bits, gs),
                    (uw, us_a, ub, bits, gs),
                    (dw, ds_a, db, bits, gs),
                    residual=res_d,
                    mode=mode,
                    split_k=1,
                )
                mx.eval(want, got)
                if not bool(mx.all(mx.isfinite(got)).item()):
                    return f"v3_dense_mlp probe non-finite output ({dtype}, {mode})"
                diff = float(mx.max(mx.abs(want.astype(mx.float32) - got.astype(mx.float32))).item())
                if diff > 0.125:
                    return f"v3_dense_mlp probe parity error={diff:.4g} ({dtype}, {mode})"
        return None
    except Exception as exc:
        return f"v3 dense MLP probe failed: {type(exc).__name__}: {exc}"


launch_cuts.register(
    CUT,
    "C",
    "clean-room pure-Metal fused dense SwiGLU MLP + residual (M5 MPP & M1-M4 SIMD, M5 Ultra split-K)",
    _probe_v3_dense_mlp,
)

__all__ = [
    "CUT",
    "SUPPORTED_BITS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUP_SIZES",
    "dense_down_residual",
    "dense_gate_up_swiglu",
    "dense_mlp_forward",
]
