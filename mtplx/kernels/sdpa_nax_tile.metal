// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of sdpa_nax_tile.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Fragment/coordinate mapping follows the proven M5 pattern from
// Mininglamp-AI/cider (w8a8_matmul.metal, Apache-2.0): descriptor
// ``matmul2d_descriptor(16, 32, 16, false, true, true, multiply_accumulate)``
// with the NAXFrag 8-elements-per-thread register layout.  PV reuses the SAME
// transposed-right descriptor by staging V transposed in threadgroup memory.

// MARK: - _SOURCE

    constexpr int TK = 32;               // keys per tile
    constexpr int MROWS = 16;            // M rows per simdgroup
    constexpr int LIVE = GQA_F * QL;     // live M rows per KV head
    constexpr int NSGS = (LIVE + MROWS - 1) / MROWS;  // simdgroups (M pad /16)
    constexpr int NTHREADS = NSGS * 32;
    constexpr int DFRAGS = D / 16;       // 16 K-frags along head dim
    constexpr int NGROUPS = D / 32;      // 8 PV output column groups

    const uint lid64 = thread_position_in_threadgroup.x;      // 0..NTHREADS-1
    const uint sg = lid64 >> 5;                               // simdgroup id
    const ushort lane = ushort(lid64 & 31);
    const int kv_head = int(threadgroup_position_in_grid.x);
    const int block_idx = int(threadgroup_position_in_grid.z);
    const int n_blocks = int(blocks[0]);

    const int n_kv = static_cast<int>(offset[0]);
    const int tail_lo = n_kv - QL;

    // Contiguous chunk per block, tile-aligned (32).
    const int chunk = ((n_kv + n_blocks - 1) / n_blocks + TK - 1) / TK * TK;
    const int kv_start = block_idx * chunk;
    const int kv_end = metal::min(kv_start + chunk, n_kv);

    const short2 sc = nax_get_coord(lane);
    const int m_base = int(sg) * MROWS;   // rows [m_base, m_base+16) of the 32-pad

    // Threadgroup staging: only the transposed V tile. S and P never leave
    // registers — the fragment coord map makes the exp'd S fragment the PV
    // left operand directly, and row max/sum reduce over the 4 lanes sharing
    // a row (lane bits 0 and 3) via two simd shuffles.
    threadgroup InT tg_vT[D * TK];              // 16 KB at D=256

    const device InT* k_head = keys + (size_t)kv_head * kcap * D;
    const device InT* v_head = values + (size_t)kv_head * kcap * D;
    // Q rows for this KV head start at global q-row kv_head*LIVE (row-major
    // [HQ*QL, D] flatten of [1, HQ, QL, D]).
    const device InT* q_head = queries + (size_t)kv_head * LIVE * D;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;

    auto ct_a = mm.get_left_input_cooperative_tensor<InT, InT, float>();
    auto ct_b = mm.get_right_input_cooperative_tensor<InT, InT, float>();
    // macOS 27 MPP SDK rejects address-space-qualified template operands
    // (issue #404); strip them like mlx's steel/gemm/nax.h does.
    auto ct_c = mm.get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ct_a)>,
        metal::remove_addrspace_t<decltype(ct_b)>, float>();

    // Per-thread state: each thread carries TWO rows (i=0: sc.y, i=1: sc.y+8)
    // of online-softmax state, replicated across the 4 lanes sharing the row.
    float row_m[2] = {-1e38f, -1e38f};
    float row_l[2] = {0.0f, 0.0f};
    float o_frag[NGROUPS][2][kElemsPerFrag];
    for (int g = 0; g < NGROUPS; g++)
      for (int h = 0; h < 2; h++)
        for (int i = 0; i < kElemsPerFrag; i++) o_frag[g][h][i] = 0.0f;

    for (int t0 = kv_start; t0 < kv_end; t0 += TK) {
      // ── stage V^T tile (all threads, vectorized coalesced read;
      //     transpose scatter lands in threadgroup memory, which is cheap).
      //     DIRECTV=1 skips staging: PV loads V straight from device via the
      //     transposed coordinate map (scattered 2B loads, L1-served across
      //     the g-groups) and drops one barrier per tile. ──
      if (!DIRECTV) {
        for (int idx4 = int(lid64); idx4 < TK * (D / 4); idx4 += NTHREADS) {
          const int p = idx4 / (D / 4);    // key row in tile
          const int d4 = idx4 % (D / 4);
          const int gp = t0 + p;
          vec<InT, 4> v4 = vec<InT, 4>(InT(0));
          if (gp < kv_end) {
            const device vec<InT, 4>* src = reinterpret_cast<const device vec<InT, 4>*>(
                v_head + (size_t)gp * D + d4 * 4);
            v4 = src[0];
          }
          for (short e = 0; e < 4; e++)
            tg_vT[(d4 * 4 + e) * TK + p] = v4[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      // ── QK: S[16,32] += Q[16,256] x Ktile[32,256]^T ──
      // ct_c accumulates in place across all DFRAGS runs (single S tile).
      const bool tile_full = (t0 + TK) <= kv_end;
      for (short i = 0; i < 2 * kElemsPerFrag; i++) ct_c[i] = 0.0f;

      for (int kk = 0; kk < DFRAGS; kk++) {
        // left: Q fragment [16,16] at rows m_base+, dims kk*16 (zero-pad dead
        // rows). 4 contiguous bf16 per (i) = one 8-byte vector load.
        for (short i = 0; i < 2; i++) {
          const int mr = m_base + sc.y + i * kElemRowsJump;
          if (mr < LIVE) {
            const device vec<InT, 4>* qv = reinterpret_cast<const device vec<InT, 4>*>(
                q_head + (size_t)mr * D + kk * 16 + sc.x);
            const vec<InT, 4> qq = qv[0];
            for (short j = 0; j < kElemCols; j++)
              ct_a[i * kElemCols + j] = qq[j];
          } else {
            for (short j = 0; j < kElemCols; j++)
              ct_a[i * kElemCols + j] = InT(0);
          }
        }
        // right: K tile halves [16,16] rows t0+, dims kk*16 (transpose_b)
        for (short hh = 0; hh < 2; hh++) {
          for (short i = 0; i < 2; i++) {
            const int kr = t0 + hh * 16 + sc.y + i * kElemRowsJump;
            if (tile_full || kr < kv_end) {
              const device vec<InT, 4>* kvv = reinterpret_cast<const device vec<InT, 4>*>(
                  k_head + (size_t)kr * D + kk * 16 + sc.x);
              const vec<InT, 4> kk4 = kvv[0];
              for (short j = 0; j < kElemCols; j++)
                ct_b[hh * kElemsPerFrag + i * kElemCols + j] = kk4[j];
            } else {
              for (short j = 0; j < kElemCols; j++)
                ct_b[hh * kElemsPerFrag + i * kElemCols + j] = InT(0);
            }
          }
        }
        mm.run(ct_a, ct_b, ct_c);
      }
      // ── in-register masked softmax over the S fragments ──
      // s_p[hh][i*4+j]: row = m_base + sc.y + i*8, col = t0 + hh*16 + sc.x + j.
      float s_p[2][kElemsPerFrag];
      float tile_f[2];
      {
        float tmax[2] = {-1e38f, -1e38f};
        for (short i = 0; i < 2; i++) {
          const int m_local = m_base + sc.y + i * kElemRowsJump;
          const int row_limit = tail_lo + (m_local % QL);
          const bool live = m_local < LIVE;
          for (short hh = 0; hh < 2; hh++) {
            for (short j = 0; j < kElemCols; j++) {
              const int gp = t0 + hh * 16 + sc.x + j;
              const float raw = ct_c[hh * kElemsPerFrag + i * kElemCols + j];
              const bool vis = live && gp < kv_end && gp <= row_limit;
              const float s = vis ? raw * scale : -1e38f;
              s_p[hh][i * kElemCols + j] = s;
              tmax[i] = metal::max(tmax[i], s);
            }
          }
        }
        // reduce max across the 4 lanes sharing each row (lane bits 0, 3)
        for (short i = 0; i < 2; i++) {
          tmax[i] = metal::max(tmax[i], simd_shuffle_xor(tmax[i], ushort(1)));
          tmax[i] = metal::max(tmax[i], simd_shuffle_xor(tmax[i], ushort(8)));
          const float new_m = metal::max(row_m[i], tmax[i]);
          tile_f[i] = metal::exp(row_m[i] - new_m);
          float tsum = 0.0f;
          for (short hh = 0; hh < 2; hh++) {
            for (short j = 0; j < kElemCols; j++) {
              const float s = s_p[hh][i * kElemCols + j];
              const float p = (s > -1e37f) ? metal::exp(s - new_m) : 0.0f;
              s_p[hh][i * kElemCols + j] = p;
              tsum += p;
            }
          }
          tsum += simd_shuffle_xor(tsum, ushort(1));
          tsum += simd_shuffle_xor(tsum, ushort(8));
          row_m[i] = new_m;
          row_l[i] = row_l[i] * tile_f[i] + tsum;
        }
      }

      // ── O rescale by this tile's factors ──
      for (short i = 0; i < 2; i++) {
        const float f = tile_f[i];
        for (int g = 0; g < NGROUPS; g++)
          for (short hh = 0; hh < 2; hh++)
            for (short j = 0; j < kElemCols; j++)
              o_frag[g][hh][i * kElemCols + j] *= f;
      }

      // ── PV: O[16, 32g..] += P[16,32] x (V^T)[32dims,32keys]^T ──
      // ct_c holds one O group across both K-frags (init from o_frag,
      // write back once); threadgroup loads vectorized 4-wide.
      for (int g = 0; g < NGROUPS; g++) {
        for (short i = 0; i < kElemsPerFrag; i++) {
          ct_c[i] = o_frag[g][0][i];
          ct_c[kElemsPerFrag + i] = o_frag[g][1][i];
        }
        for (int kk = 0; kk < 2; kk++) {          // 32 keys = 2 K-frags
          // P fragment IS the exp'd S fragment for this key half — registers.
          for (short i = 0; i < 2; i++)
            for (short j = 0; j < kElemCols; j++)
              ct_a[i * kElemCols + j] = InT(s_p[kk][i * kElemCols + j]);
          for (short hh = 0; hh < 2; hh++) {
            for (short i = 0; i < 2; i++) {
              const int dcol = g * 32 + hh * 16 + sc.y + i * kElemRowsJump;
              if (DIRECTV) {
                for (short j = 0; j < kElemCols; j++) {
                  const int kr = t0 + kk * 16 + sc.x + j;
                  ct_b[hh * kElemsPerFrag + i * kElemCols + j] = (kr < kv_end)
                      ? v_head[(size_t)kr * D + dcol] : InT(0);
                }
              } else {
                const threadgroup vec<InT, 4>* vv = reinterpret_cast<const threadgroup vec<InT, 4>*>(
                    tg_vT + dcol * TK + kk * 16 + sc.x);
                const vec<InT, 4> v4 = vv[0];
                for (short j = 0; j < kElemCols; j++)
                  ct_b[hh * kElemsPerFrag + i * kElemCols + j] = v4[j];
              }
            }
          }
          mm.run(ct_a, ct_b, ct_c);
        }
        for (short i = 0; i < kElemsPerFrag; i++) {
          o_frag[g][0][i] = ct_c[i];
          o_frag[g][1][i] = ct_c[kElemsPerFrag + i];
        }
      }
      if (!DIRECTV) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // ── store partials [1, HQ, QL, blocks, D] + stats [1, HQ, QL, blocks] ──
    for (short i = 0; i < 2; i++) {
      const int m_local = m_base + sc.y + i * kElemRowsJump;
      if (m_local >= LIVE) continue;
      const int hq_row = kv_head * LIVE + m_local;     // == h*QL + j global
      device PartT* prow = partials
          + ((size_t)hq_row * n_blocks + block_idx) * D;
      for (int g = 0; g < NGROUPS; g++)
        for (short hh = 0; hh < 2; hh++)
          for (short j = 0; j < kElemCols; j++)
            prow[g * 32 + hh * 16 + sc.x + j] = PartT(o_frag[g][hh][i * kElemCols + j]);
    }
    // Stats: one designated lane per row (lane bits 0 and 3 clear) writes.
    if ((lane & 0x9) == 0) {
      for (short i = 0; i < 2; i++) {
        const int m_local = m_base + sc.y + i * kElemRowsJump;
        if (m_local < LIVE) {
          const int hq_row = kv_head * LIVE + m_local;
          sums[hq_row * n_blocks + block_idx] = row_l[i];
          maxs[hq_row * n_blocks + block_idx] = (row_l[i] > 0.0f) ? row_m[i] : -1e38f;
        }
      }
    }

// END _SOURCE
