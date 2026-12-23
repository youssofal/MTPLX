// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// One expert from the order the pack stores it in to the order Nano's expert kernels read
// (mtplx/kernels/nemochonk_moe.py: moe_gpu_layout). Every part keeps its size, so a slot
// does too. Both buffers are whole parts of one expert and must not overlap.
//   w1 weight  expert_weight_codes      w1 scales  unchanged
//   w2 weight  expert_weight_columns    w2 scales  expert_scale_columns
#pragma once

#include <arm_neon.h>
#include <cstddef>
#include <cstdint>

namespace mtplx_engine {

inline void transpose_16x16(uint8x16_t (&m)[16]) {
  for (int round = 0; round < 4; ++round) {
    uint8x16_t t[16];
    for (int i = 0; i < 8; ++i) {
      t[2 * i] = vzip1q_u8(m[i], m[i + 8]);
      t[2 * i + 1] = vzip2q_u8(m[i], m[i + 8]);
    }
    for (int i = 0; i < 16; ++i) m[i] = t[i];
  }
}

// Four 4-bit weights to a halfword, bits placed for the kernels' decode:
//   bit 15 14 13 12 11..9 8..6 5..3 2..0 = s0 s2 s3 s1 m0 m1 m2 m3
inline uint8x16_t recode(uint8x16_t bytes) {
  const uint16x8_t w = vreinterpretq_u16_u8(bytes);
  auto bits = [&](uint16_t mask) { return vandq_u16(w, vdupq_n_u16(mask)); };
  uint16x8_t out = vorrq_u16(vshlq_n_u16(bits(0x0007), 9), vshlq_n_u16(bits(0x0008), 12));
  out = vorrq_u16(out, vorrq_u16(vshlq_n_u16(bits(0x0070), 2), vshlq_n_u16(bits(0x0080), 5)));
  out = vorrq_u16(out, vorrq_u16(vshrq_n_u16(bits(0x0700), 5), vshlq_n_u16(bits(0x0800), 3)));
  out = vorrq_u16(out, vorrq_u16(vshrq_n_u16(bits(0x7000), 12), vshrq_n_u16(bits(0x8000), 2)));
  return vreinterpretq_u8_u16(out);
}

// The first matrix keeps its order. In place is fine here.
inline void expert_weight_codes(const uint8_t* rows, uint8_t* out, size_t bytes) {
  for (size_t i = 0; i < bytes; i += 16) vst1q_u8(out + i, recode(vld1q_u8(rows + i)));
}

// The second by input channel: [outputs][channels / 2] bytes to [outputs / 256][channels][128].
inline void expert_weight_columns(const uint8_t* rows, uint8_t* cols, size_t outputs, size_t channels) {
  const size_t row = channels / 2;
  for (size_t slice = 0; slice < outputs / 256; ++slice) {
    const uint8_t* from = rows + slice * 256 * row;
    uint8_t* to = cols + slice * channels * 128;
    for (size_t j = 0; j < row; j += 16) {
      for (size_t pair = 0; pair < 128; pair += 16) {
        uint8x16_t even[16], odd[16];  // channels 2 j and 2 j + 1 of 16 output pairs
        for (size_t i = 0; i < 16; ++i) {
          const uint8x16_t a = vld1q_u8(from + (2 * (pair + i)) * row + j);
          const uint8x16_t b = vld1q_u8(from + (2 * (pair + i) + 1) * row + j);
          even[i] = vsliq_n_u8(a, b, 4);
          odd[i] = vsriq_n_u8(b, a, 4);
        }
        transpose_16x16(even);
        transpose_16x16(odd);
        for (size_t i = 0; i < 16; ++i) {
          vst1q_u8(to + (2 * (j + i)) * 128 + pair, recode(even[i]));
          vst1q_u8(to + (2 * (j + i) + 1) * 128 + pair, recode(odd[i]));
        }
      }
    }
  }
}

// Shared exponents: [outputs][groups] bytes to [outputs / 256][groups][256] bytes.
inline void expert_scale_columns(const uint8_t* rows, uint8_t* cols, size_t outputs, size_t groups) {
  for (size_t slice = 0; slice < outputs / 256; ++slice) {
    const uint8_t* from = rows + slice * 256 * groups;
    uint8_t* to = cols + slice * groups * 256;
    for (size_t g = 0; g < groups; g += 16) {
      for (size_t n = 0; n < 256; n += 16) {
        uint8x16_t block[16];
        for (size_t i = 0; i < 16; ++i) block[i] = vld1q_u8(from + (n + i) * groups + g);
        transpose_16x16(block);
        for (size_t i = 0; i < 16; ++i) vst1q_u8(to + (g + i) * 256 + n, block[i]);
      }
    }
  }
}

}  // namespace mtplx_engine
