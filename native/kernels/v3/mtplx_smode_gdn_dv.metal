// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// MTPLX v3 Opt-In S-Mode Only Kernel:
//   Block-32 Dv-Axis GatedDeltaNet Recurrent State Quantize / Dequantize
//
// Explicit MTPLX canonical recurrent state layout:
//   S_state : [B, Hv, Dv, Dk] (row-major; Dk is contiguous, Dv has stride Dk)
//
// Quantization axis (CRITICAL):
//   Blocks of 32 consecutive VALUE indices at a FIXED key index k:
//     S[b, h, v0 : v0 + 32, k]  (stride = Dk in memory, NEVER contiguous Dk!)
//   Scale tensor layout:
//     scales  : [B, Hv, Dv / 32, Dk] (FP32)
//   Quantized storage:
//     bits == 8 : q_i8  [B, Hv, Dv, Dk]     (signed int8_t in [-127, 127])
//     bits == 4 : q_u8  [B, Hv, Dv / 2, Dk] (2 Dv nibbles per byte, biased +8 in [1..15])
//
// Multi-die M5 Ultra (80+ cores, 1.2 TB/s) scaling:
//   - Grid: (B * Hv) x (Dv / 32) x ceil(Dk / 16) -> 512-1024+ independent TGs,
//     100% coalesced DRAM loads/stores via bank-conflict-free 32x17 TG staging,
//     zero global cross-die atomics.

#include "mtplx_v3_common.h"

using namespace metal;
using namespace mtplx;

namespace {

constant constexpr uint32_t kGdnDvBlock = 32u;   // Fixed 32-element block along Dv axis
constant constexpr uint32_t kGdnDkTile = 16u;    // 16 key channels per TG -> >= 512 TGs on M5 Ultra
constant constexpr uint32_t kGdnTgStride = 17u;  // +1 pad eliminates 32-bank conflicts along Dv

inline float load_state_elem(
    const device float* s_f32,
    const device uint16_t* s_16,
    uint64_t idx,
    uint32_t dtype) {
  if (dtype == 0u) {
    return s_f32[idx];
  }
  return load_f16_or_bf16(s_16, idx, dtype == 1u);
}

inline void store_state_elem(
    device float* s_f32,
    device uint16_t* s_16,
    uint64_t idx,
    float val,
    uint32_t dtype) {
  if (dtype == 0u) {
    s_f32[idx] = val;
  } else {
    store_f16_or_bf16(s_16, idx, val, dtype == 1u);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Kernel 1: Block-32 Dv-Axis GDN State Quantize (FP32/BF16/FP16 -> INT8 or INT4)
//
// Grid:
//   tgid.x : b * Hv + hv in [0, B * Hv)
//   tgid.y : v_block     in [0, Dv / 32)
//   tgid.z : k_tile      in [0, ceil(Dk / 16))
// Threadgroup: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
kernel void mtplx_smode_gdn_dv_quant(
    const device float* s_in_f32 [[buffer(0)]],
    const device uint16_t* s_in_16 [[buffer(1)]],
    device int8_t* q_out_i8 [[buffer(2)]],        // Used when desc.bits == 8
    device uint8_t* q_out_4b [[buffer(3)]],       // Used when desc.bits == 4 ([B, Hv, Dv/2, Dk])
    device float* scales_out [[buffer(4)]],       // [B, Hv, Dv / 32, Dk]
    constant MtplxSmodeGdnDvDesc& desc [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint32_t head_flat = tgid.x;
  const uint32_t total_heads = desc.batch_size * desc.num_heads;
  const uint32_t v_block = tgid.y;
  const uint32_t v0 = v_block * kGdnDvBlock;
  const uint32_t k0 = tgid.z * kGdnDkTile;
  if (head_flat >= total_heads || v0 >= desc.dv || k0 >= desc.dk) {
    return;
  }

  const uint32_t num_v_blocks = desc.dv / kGdnDvBlock;
  const uint32_t v_valid = min(kGdnDvBlock, desc.dv - v0);
  const uint32_t k_valid = min(kGdnDkTile, desc.dk - k0);
  const uint64_t head_s_base = uint64_t(head_flat) * uint64_t(desc.dv) * uint64_t(desc.dk);
  const uint64_t head_scale_base = uint64_t(head_flat) * uint64_t(num_v_blocks) * uint64_t(desc.dk);

  threadgroup float tg_tile[kGdnDvBlock * kGdnTgStride];      // 2,176 B
  threadgroup int8_t tg_qi8[kGdnDvBlock * kGdnTgStride];      //   544 B
  threadgroup float tg_scale[kGdnDkTile];                     //    64 B

  // 1. 100% coalesced DRAM load of S[head, v0:v0+32, k0:k0+16] along contiguous Dk.
  for (uint32_t idx = lid; idx < kGdnDvBlock * kGdnDkTile; idx += 128u) {
    const uint32_t lv = idx / kGdnDkTile;
    const uint32_t lk = idx - lv * kGdnDkTile;
    float val = 0.0f;
    if (lv < v_valid && lk < k_valid) {
      const uint64_t s_off = head_s_base + uint64_t(v0 + lv) * uint64_t(desc.dk) + uint64_t(k0 + lk);
      val = load_state_elem(s_in_f32, s_in_16, s_off, desc.state_dtype);
    }
    tg_tile[lv * kGdnTgStride + lk] = val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. Block-32 reduction STRICTLY along the Dv axis (v = 0..31) at each fixed key channel lk.
  //    4 simdgroups x 4 key channels each = 16 key channels; each of 32 lanes owns 1 Dv index!
  const float q_max = (desc.bits == 4u) ? 7.0f : 127.0f;
  const int32_t q_lim = (desc.bits == 4u) ? 7 : 127;

#if MTPLX_HAS_METAL4_MPP
  // Use Metal 4.0 inline strided tensor view over the bank-conflict-free 32x16 tile.
  auto tTile = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
      tg_tile, dextents<int, 2>(int(kGdnDkTile), int(kGdnDvBlock)), array<int, 2>{1, int(kGdnTgStride)});
#endif

  #pragma unroll
  for (uint32_t r = 0u; r < 4u; ++r) {
    const uint32_t lk = sg * 4u + r;
    if (lk < k_valid) {
#if MTPLX_HAS_METAL4_MPP
      const float val = tTile[int(lk), int(lane)];
#else
      const float val = tg_tile[lane * kGdnTgStride + lk];
#endif
      const uint32_t lane_nan = (lane < v_valid && is_nan_f32(val)) ? 1u : 0u;
      const uint32_t any_nan = simd_or(lane_nan);

      const float abs_v = (lane < v_valid && lane_nan == 0u) ? abs(val) : 0.0f;
      const float amax = simd_max(abs_v);

      if (any_nan != 0u) {
        if (lane == 0u) {
          tg_scale[lk] = quiet_nan_f32();
        }
        tg_qi8[lane * kGdnTgStride + lk] = int8_t(0);
      } else {
        const float scale = (amax > 0.0f) ? (amax / q_max) : 0.0f;
        const float inv_scale = (amax > 0.0f) ? (q_max / amax) : 0.0f;
        if (lane == 0u) {
          tg_scale[lk] = scale;
        }
        const int32_t qi = (lane < v_valid) ? clamp(int32_t(rint(val * inv_scale)), -q_lim, q_lim) : 0;
        tg_qi8[lane * kGdnTgStride + lk] = int8_t(qi);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Coalesced store of per-(v_block, k) scales and quantized Dv blocks.
  if (lid < k_valid) {
    scales_out[head_scale_base + uint64_t(v_block) * uint64_t(desc.dk) + uint64_t(k0 + lid)] = tg_scale[lid];
  }

  if (desc.bits == 8u) {
    for (uint32_t idx = lid; idx < kGdnDvBlock * kGdnDkTile; idx += 128u) {
      const uint32_t lv = idx / kGdnDkTile;
      const uint32_t lk = idx - lv * kGdnDkTile;
      if (lv < v_valid && lk < k_valid) {
        const uint64_t out_off = head_s_base + uint64_t(v0 + lv) * uint64_t(desc.dk) + uint64_t(k0 + lk);
        q_out_i8[out_off] = tg_qi8[lv * kGdnTgStride + lk];
      }
    }
  } else {
    // 4-bit mode: pack pairs (2*pair, 2*pair+1) along Dv into [B, Hv, Dv/2, Dk] so Dk stays stride-1 coalesced.
    const uint64_t head_4b_base = uint64_t(head_flat) * uint64_t(desc.dv >> 1) * uint64_t(desc.dk);
    const uint32_t v_pairs = v_valid >> 1;
    for (uint32_t idx = lid; idx < (kGdnDvBlock >> 1) * kGdnDkTile; idx += 128u) {
      const uint32_t lp = idx / kGdnDkTile;
      const uint32_t lk = idx - lp * kGdnDkTile;
      if (lp < v_pairs && lk < k_valid) {
        const uint32_t q_lo = uint32_t(int32_t(tg_qi8[(lp * 2u) * kGdnTgStride + lk]) + 8) & 0xFu;
        const uint32_t q_hi = uint32_t(int32_t(tg_qi8[(lp * 2u + 1u) * kGdnTgStride + lk]) + 8) & 0xFu;
        const uint64_t out_off =
            head_4b_base + uint64_t((v0 >> 1) + lp) * uint64_t(desc.dk) + uint64_t(k0 + lk);
        q_out_4b[out_off] = uint8_t(q_lo | (q_hi << 4));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Block-32 Dv-Axis GDN State Dequantize (INT8/INT4 -> FP32/BF16/FP16)
//
// Grid:
//   tgid.x : b * Hv + hv in [0, B * Hv)
//   tgid.y : v_block     in [0, Dv / 32)
//   tgid.z : k_tile      in [0, ceil(Dk / 16))
// Threadgroup: 128 threads (4 simdgroups).
// ---------------------------------------------------------------------------
kernel void mtplx_smode_gdn_dv_dequant(
    const device int8_t* q_in_i8 [[buffer(0)]],
    const device uint8_t* q_in_4b [[buffer(1)]],
    const device float* scales_in [[buffer(2)]],
    device float* s_out_f32 [[buffer(3)]],
    device uint16_t* s_out_16 [[buffer(4)]],
    constant MtplxSmodeGdnDvDesc& desc [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  const uint32_t head_flat = tgid.x;
  const uint32_t total_heads = desc.batch_size * desc.num_heads;
  const uint32_t v_block = tgid.y;
  const uint32_t v0 = v_block * kGdnDvBlock;
  const uint32_t k0 = tgid.z * kGdnDkTile;
  if (head_flat >= total_heads || v0 >= desc.dv || k0 >= desc.dk) {
    return;
  }

  const uint32_t num_v_blocks = desc.dv / kGdnDvBlock;
  const uint32_t v_valid = min(kGdnDvBlock, desc.dv - v0);
  const uint32_t k_valid = min(kGdnDkTile, desc.dk - k0);
  const uint64_t head_s_base = uint64_t(head_flat) * uint64_t(desc.dv) * uint64_t(desc.dk);
  const uint64_t head_scale_base = uint64_t(head_flat) * uint64_t(num_v_blocks) * uint64_t(desc.dk);

  threadgroup float tg_scale[kGdnDkTile];
  if (lid < k_valid) {
    tg_scale[lid] = scales_in[head_scale_base + uint64_t(v_block) * uint64_t(desc.dk) + uint64_t(k0 + lid)];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (desc.bits == 8u) {
    for (uint32_t idx = lid; idx < kGdnDvBlock * kGdnDkTile; idx += 128u) {
      const uint32_t lv = idx / kGdnDkTile;
      const uint32_t lk = idx - lv * kGdnDkTile;
      if (lv < v_valid && lk < k_valid) {
        const float s = tg_scale[lk];
        const uint64_t off = head_s_base + uint64_t(v0 + lv) * uint64_t(desc.dk) + uint64_t(k0 + lk);
        const float val = is_nan_f32(s) ? quiet_nan_f32() : (float(int32_t(q_in_i8[off])) * s);
        store_state_elem(s_out_f32, s_out_16, off, val, desc.state_dtype);
      }
    }
  } else {
    const uint64_t head_4b_base = uint64_t(head_flat) * uint64_t(desc.dv >> 1) * uint64_t(desc.dk);
    const uint32_t v_pairs = v_valid >> 1;
    for (uint32_t idx = lid; idx < (kGdnDvBlock >> 1) * kGdnDkTile; idx += 128u) {
      const uint32_t lp = idx / kGdnDkTile;
      const uint32_t lk = idx - lp * kGdnDkTile;
      if (lp < v_pairs && lk < k_valid) {
        const float s = tg_scale[lk];
        const uint64_t in_off =
            head_4b_base + uint64_t((v0 >> 1) + lp) * uint64_t(desc.dk) + uint64_t(k0 + lk);
        const uint32_t packed = uint32_t(q_in_4b[in_off]);
        const int32_t q_lo = int32_t(packed & 0xFu) - 8;
        const int32_t q_hi = int32_t((packed >> 4) & 0xFu) - 8;
        const float v_lo = is_nan_f32(s) ? quiet_nan_f32() : (float(q_lo) * s);
        const float v_hi = is_nan_f32(s) ? quiet_nan_f32() : (float(q_hi) * s);
        const uint64_t out_lo = head_s_base + uint64_t(v0 + lp * 2u) * uint64_t(desc.dk) + uint64_t(k0 + lk);
        const uint64_t out_hi =
            head_s_base + uint64_t(v0 + lp * 2u + 1u) * uint64_t(desc.dk) + uint64_t(k0 + lk);
        store_state_elem(s_out_f32, s_out_16, out_lo, v_lo, desc.state_dtype);
        store_state_elem(s_out_f32, s_out_16, out_hi, v_hi, desc.state_dtype);
      }
    }
  }
}
