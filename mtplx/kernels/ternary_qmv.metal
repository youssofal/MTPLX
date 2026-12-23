// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of ternary_qmv.py. Each piece between MARK and END reaches Metal exactly as written.
//
// The half2 magic-number decode trick and row layout are implemented here as an
// ``mx.fast.metal_kernel`` (Apache-2.0).

// MARK: - _HEADER

inline void ternary_h2dec(uint u, thread half2* q) {
  // Codes j (low half) and j + 8 (high half) of one packed word as exact
  // half integers minus one: a weight is scale * (code - 1).
  uint u6 = u >> 6;
  q[0] = as_type<half2>((u  & 0x00030003u) | 0x64006400u) - half2(1025.0h);
  q[1] = as_type<half2>((u  & 0x000C000Cu) | 0x5C005C00u) - half2(257.0h);
  q[2] = as_type<half2>((u  & 0x00300030u) | 0x54005400u) - half2(65.0h);
  q[3] = as_type<half2>((u  & 0x00C000C0u) | 0x4C004C00u) - half2(17.0h);
  q[4] = as_type<half2>((u  & 0x03000300u) | 0x44004400u) - half2(5.0h);
  q[5] = as_type<half2>((u6 & 0x00300030u) | 0x54005400u) - half2(65.0h);
  q[6] = as_type<half2>((u6 & 0x00C000C0u) | 0x4C004C00u) - half2(17.0h);
  q[7] = as_type<half2>((u6 & 0x03000300u) | 0x44004400u) - half2(5.0h);
}

// END _HEADER

// MARK: - _SOURCE

  constexpr int R = ROWS;
  constexpr int SG = SGROUPS;
  const int K = x_shape[x_ndim - 1];
  const int N = w_shape[0];
  const int KW = K / 16;
  const int KG = K / 128;
  const uint lane = thread_index_in_simdgroup;
  const uint sgi = simdgroup_index_in_threadgroup;
  const int row0 = ((int)threadgroup_position_in_grid.y * SG + (int)sgi) * R;
  const device uint* wq = w + (size_t)row0 * KW + lane;
  const device half* sp = scales + (size_t)row0 * KG + lane / 8;
  const device half* xp = x + lane * 16;
  float acc[R][M];
  for (int r = 0; r < R; ++r) {
    for (int m = 0; m < M; ++m) {
      acc[r][m] = 0.0f;
    }
  }
  for (int k = 0; k < K; k += 512) {
    uint wv[R];
    float sc[R];
    for (int r = 0; r < R; ++r) {
      wv[r] = wq[(size_t)r * KW];
      sc[r] = float(sp[(size_t)r * KG]);
    }
    // Decode and widen each code once per block; every activation row
    // reuses it (one float2 FMA per code pair per row after this).
    float2 qf[R][8];
    for (int r = 0; r < R; ++r) {
      half2 q[8];
      ternary_h2dec(wv[r], q);
      for (int j = 0; j < 8; ++j) {
        qf[r][j] = float2(q[j]);
      }
    }
    for (int m = 0; m < M; ++m) {
      const device half* xr = xp + (size_t)m * K + k;
      float2 xf[8];
      for (int j = 0; j < 8; ++j) {
        xf[j] = float2(float(xr[j]), float(xr[j + 8]));
      }
      for (int r = 0; r < R; ++r) {
        float2 a = qf[r][0] * xf[0];
        for (int j = 1; j < 8; ++j) {
          a = fma(qf[r][j], xf[j], a);
        }
        acc[r][m] += sc[r] * (a.x + a.y);
      }
    }
    wq += 32;
    sp += 4;
  }
  for (int r = 0; r < R; ++r) {
    for (int m = 0; m < M; ++m) {
      float v = simd_sum(acc[r][m]);
      if (lane == 0) {
        y[(size_t)m * N + row0 + r] = static_cast<half>(v);
      }
    }
  }

// END _SOURCE
