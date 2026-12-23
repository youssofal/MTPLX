// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hadamard_rotate.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

  constexpr int B = 1024;
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = thread_index_in_simdgroup;
  const int K = x_shape[x_ndim - 1];
  const size_t base = (size_t)threadgroup_position_in_grid.x * B;
  const int col0 = (int)(base % (size_t)K);
  const int e0 = (int)tid * 8;
  float v[8];
  for (int p = 0; p < 8; ++p) {
    float e = float(x[base + e0 + p]);
    v[p] = INV ? e : e * signs[col0 + e0 + p];
  }
  for (int h = 1; h < 8; h <<= 1) {
    for (int p = 0; p < 8; ++p) {
      if ((p & h) == 0) {
        float a = v[p];
        float b = v[p + h];
        v[p] = a + b;
        v[p + h] = a - b;
      }
    }
  }
  for (uint m = 1; m < 32; m <<= 1) {
    const bool upper = (lane & m) != 0;
    for (int p = 0; p < 8; ++p) {
      float o = simd_shuffle_xor(v[p], (ushort)m);
      v[p] = upper ? (o - v[p]) : (v[p] + o);
    }
  }
  threadgroup float tg[B];
  for (int p = 0; p < 8; ++p) {
    tg[e0 + p] = v[p];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float scale = 0.03125f;
  for (int g = (int)tid; g < 256; g += 128) {
    float w0 = tg[g];
    float w1 = tg[g + 256];
    float w2 = tg[g + 512];
    float w3 = tg[g + 768];
    float a0 = w0 + w1;
    float a1 = w0 - w1;
    float a2 = w2 + w3;
    float a3 = w2 - w3;
    float r[4];
    r[0] = a0 + a2;
    r[2] = a0 - a2;
    r[1] = a1 + a3;
    r[3] = a1 - a3;
    for (int q = 0; q < 4; ++q) {
      const int e = g + 256 * q;
      float o = r[q] * scale;
      if (INV) {
        o = o * signs[col0 + e];
      }
      y[base + e] = static_cast<T>(o);
    }
  }

// END _SOURCE
