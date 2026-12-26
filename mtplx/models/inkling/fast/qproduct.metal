// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qproduct.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - QMV_ROWS

// A lane's SPAN inputs widened to float, the values a float32 copy of the row holds (the product of a
// 16-bit row whose reference takes it as float32: the head).
template <int SPAN, typename P>
inline void widen(P v, thread float* out) {
    for (int j = 0; j < SPAN; ++j) out[j] = static_cast<float>(v[j]);
}

// MLX's one-row affine product for output rows [row0, row0 + NROW) and W panel rows (row r at
// panel + r * panel_stride; bf16, float16 or float, as the reference product takes it), every lane of
// the calling simdgroup together, through affine_lane; scales and biases bf16 or float16 (S).
// result[r][ro] ends in every lane.
template <int W, int NROW, int K, int BITS, int GROUP, int VPT, typename T, typename S>
inline void qmv_rows(const device uint32_t* codes, const device S* scales, const device S* biases,
                     const device T* panel, int panel_stride, int row0,
                     uint lane, thread float (&result)[W][NROW]) {
    constexpr int BLOCK = 32 * VPT, NB = K / BLOCK, WPR = K * BITS / 32, GPR = K / GROUP;
    for (int r = 0; r < W; ++r)
        for (int ro = 0; ro < NROW; ++ro) result[r][ro] = 0.0f;
    for (int b = 0; b < NB; ++b) {
        const int col = b * BLOCK + int(lane) * VPT;
        float wf[NROW][VPT], sc[NROW], bi[NROW];
        for (int ro = 0; ro < NROW; ++ro) {
            const size_t row = size_t(row0 + ro);
            sc[ro] = static_cast<float>(scales[row * GPR + col / GROUP]);
            bi[ro] = static_cast<float>(biases[row * GPR + col / GROUP]);
            affine_lane::unpack<VPT, BITS>(codes + row * WPR + col * BITS / 32, wf[ro]);
        }
        for (int r = 0; r < W; ++r) {
            const device T* xs = panel + size_t(r) * panel_stride + col;
            float xt[VPT];
            const float tot = affine_lane::take<VPT, BITS>(xs, xt);
            for (int ro = 0; ro < NROW; ++ro)
                result[r][ro] += affine_lane::term<VPT, BITS>(xt, wf[ro], sc[ro], bi[ro], tot);
        }
    }
    for (int r = 0; r < W; ++r)
        for (int ro = 0; ro < NROW; ++ro) result[r][ro] = simd_sum(result[r][ro]);
}

// END QMV_ROWS

// MARK: - _SOURCE

    constexpr uint NSG = THREADS / 32;
    constexpr int BLOCK = VPT * 32;
    constexpr int NB = K / BLOCK;                // blocks a row (K is a multiple of BLOCK)
    constexpr int WPR = K * BITS / 32;           // code words a row
    constexpr int GPR = K / G;                   // groups a row
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;   // NR output rows a simdgroup
    // YSPLIT: each threadgroup row of the grid takes one chunk of RCH panel rows (more threadgroups
    // for a small matrix); otherwise one threadgroup loops over the chunks.
    const uint rc_begin = YSPLIT ? threadgroup_position_in_grid.y * RCH : 0;
    const uint rc_end = YSPLIT ? min(rc_begin + RCH, uint(W)) : uint(W);
    constexpr uint LROWS = YSPLIT ? RCH : W;

    // The inputs' totals (affine_lane::total) for this threadgroup's panel rows, every block and lane.
    threadgroup float lsum[SUMS ? LROWS * NB * 32 : 1];
    if (SUMS) {
        for (uint idx = thread_index_in_threadgroup; idx < LROWS * NB * 32; idx += THREADS) {
            const uint r = rc_begin + idx / (NB * 32), b = (idx / 32) % NB, l = idx % 32;
            if (r >= rc_end) continue;
            const device T* xv = x + size_t(r) * K + b * BLOCK + l * VPT;
            if (WIDE) {
                float xw[VPT];
                widen<VPT>(xv, xw);
                lsum[idx] = affine_lane::total<VPT, BITS>(xw);
            } else {
                lsum[idx] = affine_lane::total<VPT, BITS>(xv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 >= OUTN) return;                // rows past the output's width are not written

    for (uint rc = rc_begin; rc < rc_end; rc += RCH) {
        float acc[NR][RCH];
        for (uint ro = 0; ro < NR; ++ro)
            for (uint r = 0; r < RCH; ++r) acc[ro][r] = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int col = b * BLOCK + int(lane) * VPT;
            float wf[NR][VPT], sc[NR], bi[NR];
            for (uint ro = 0; ro < NR; ++ro) {
                const size_t row = min(row0 + ro, uint(N - 1));
                sc[ro] = static_cast<float>(scales[row * GPR + col / G]);
                bi[ro] = static_cast<float>(biases[row * GPR + col / G]);
                affine_lane::unpack<VPT, BITS>(codes + row * WPR + col * BITS / 32, wf[ro]);
            }
            for (uint r = 0; r < RCH; ++r) {
                if (rc + r >= rc_end) break;
                const device T* xs = x + size_t(rc + r) * K + col;
                float xt[VPT];
                float tot;
                if (WIDE) {
                    float xw[VPT];
                    widen<VPT>(xs, xw);
                    if (SUMS) {
                        affine_lane::scaled<VPT, BITS>(xw, xt);
                        tot = lsum[((rc + r - rc_begin) * NB + b) * 32 + lane];
                    } else {
                        tot = affine_lane::take<VPT, BITS>(xw, xt);
                    }
                } else if (SUMS) {
                    affine_lane::scaled<VPT, BITS>(xs, xt);
                    tot = lsum[((rc + r - rc_begin) * NB + b) * 32 + lane];
                } else {
                    tot = affine_lane::take<VPT, BITS>(xs, xt);
                }
                for (uint ro = 0; ro < NR; ++ro)
                    acc[ro][r] += affine_lane::term<VPT, BITS>(xt, wf[ro], sc[ro], bi[ro], tot);
            }
        }
        for (uint ro = 0; ro < NR; ++ro)
            for (uint r = 0; r < RCH; ++r) acc[ro][r] = simd_sum(acc[ro][r]);
        if (lane == 0) {
            for (uint r = 0; r < RCH && rc + r < rc_end; ++r)
                for (uint ro = 0; ro < NR; ++ro)
                    if (row0 + ro < OUTN) out[size_t(rc + r) * OUTN + row0 + ro] = static_cast<O>(FINISH(acc[ro][r]));
        }
    }

// END _SOURCE

// MARK: - _PROBE

    // qmv_rows as another lane calls it: each simdgroup takes NROW output rows for the whole panel.
    const uint lane = thread_index_in_simdgroup;
    const int row0 = int(threadgroup_position_in_grid.x * (THREADS / 32) + simdgroup_index_in_threadgroup) * NROW;
    if (row0 + NROW > N) return;
    float result[W][NROW];
    qmv_rows<W, NROW, K, BITS, G, VPT>(codes, scales, biases, x, K, row0, lane, result);
    if (lane == 0)
        for (int r = 0; r < W; ++r)
            for (int ro = 0; ro < NROW; ++ro) out[size_t(r) * N + row0 + ro] = static_cast<T>(result[r][ro]);

// END _PROBE

// MARK: - _OUTPUT

    // Stage C on stored codes in one launch (the step's output_projection): the output projection of
    // every panel row in MLX's one-row product order (affine_lane, as the product launch above),
    // rounded to the stream's 16-bit type T as that product returns it; the attention's static short
    // convolution over the committed tail with the reference kernel's arithmetic (short_conv, FORM as
    // proven for this width and type), cast to T as it casts; the residual in float32. A simdgroup
    // owns NR output channels for the whole panel (a channel's arithmetic does not depend on NR),
    // whose rows go in chunks of RCH.
    constexpr uint NSG = THREADS / 32;
    constexpr int BLOCK = VPT * 32;
    constexpr int NB = K / BLOCK;                // blocks a row (K is a multiple of BLOCK)
    constexpr int WPR = K * BITS / 32;           // code words a row
    constexpr int GPR = K / G;                   // groups a row
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint row0 = threadgroup_position_in_grid.x * (NSG * NR) + sg * NR;

    // The inputs' totals (affine_lane::total) of every panel row, block and lane, once a threadgroup.
    threadgroup float lsum[SUMS ? W * NB * 32 : 1];
    if (SUMS) {
        for (uint idx = thread_index_in_threadgroup; idx < uint(W * NB * 32); idx += THREADS) {
            const uint r = idx / (NB * 32), b = (idx / 32) % NB, l = idx % 32;
            lsum[idx] = affine_lane::total<VPT, BITS>(hg + size_t(r) * K + b * BLOCK + l * VPT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 >= uint(N)) return;

    for (uint rc = 0; rc < uint(W); rc += RCH) {
        float acc[NR][RCH];
        for (uint ro = 0; ro < NR; ++ro)
            for (uint r = 0; r < RCH; ++r) acc[ro][r] = 0.0f;
        for (int b = 0; b < NB; ++b) {
            const int col = b * BLOCK + int(lane) * VPT;
            if (NARROW) {
                // The chunk's inputs first, then one output channel's codes at a time (few rows: one
                // channel's codes live instead of NR).
                float xt[RCH][VPT], tot[RCH];
                for (uint r = 0; r < RCH; ++r) {
                    if (rc + r >= uint(W)) break;
                    const device T* xs = hg + size_t(rc + r) * K + col;
                    if (SUMS) {
                        affine_lane::scaled<VPT, BITS>(xs, xt[r]);
                        tot[r] = lsum[((rc + r) * NB + b) * 32 + lane];
                    } else {
                        tot[r] = affine_lane::take<VPT, BITS>(xs, xt[r]);
                    }
                }
                for (uint ro = 0; ro < NR; ++ro) {
                    const size_t row = min(row0 + ro, uint(N - 1));
                    const float sc = static_cast<float>(scales[row * GPR + col / G]);
                    const float bi = static_cast<float>(biases[row * GPR + col / G]);
                    float wf[VPT];
                    affine_lane::unpack<VPT, BITS>(codes + row * WPR + col * BITS / 32, wf);
                    for (uint r = 0; r < RCH; ++r) {
                        if (rc + r >= uint(W)) break;
                        acc[ro][r] += affine_lane::term<VPT, BITS>(xt[r], wf, sc, bi, tot[r]);
                    }
                }
            } else {
                // Each output channel's codes unpacked once for the whole chunk.
                float wf[NR][VPT], sc[NR], bi[NR];
                for (uint ro = 0; ro < NR; ++ro) {
                    const size_t row = min(row0 + ro, uint(N - 1));
                    sc[ro] = static_cast<float>(scales[row * GPR + col / G]);
                    bi[ro] = static_cast<float>(biases[row * GPR + col / G]);
                    affine_lane::unpack<VPT, BITS>(codes + row * WPR + col * BITS / 32, wf[ro]);
                }
                for (uint r = 0; r < RCH; ++r) {
                    if (rc + r >= uint(W)) break;
                    const device T* xs = hg + size_t(rc + r) * K + col;
                    float xt[VPT];
                    float tot;
                    if (SUMS) {
                        affine_lane::scaled<VPT, BITS>(xs, xt);
                        tot = lsum[((rc + r) * NB + b) * 32 + lane];
                    } else {
                        tot = affine_lane::take<VPT, BITS>(xs, xt);
                    }
                    for (uint ro = 0; ro < NR; ++ro)
                        acc[ro][r] += affine_lane::term<VPT, BITS>(xt, wf[ro], sc[ro], bi[ro], tot);
                }
            }
        }
        for (uint ro = 0; ro < NR; ++ro)
            for (uint r = 0; r < RCH; ++r) acc[ro][r] = simd_sum(acc[ro][r]);
        if (lane < NR && row0 + lane < uint(N)) {
            // Lane l convolves channel row0 + l over the chunk's rows: its three previous inputs, oldest
            // first, are the committed tail or rows this lane wrote before (attn), then the chunk's own.
            const uint c = row0 + lane;
            float seq[RCH + 3];
            for (uint t = 0; t < 3; ++t) {
                const int at = int(rc) - 3 + int(t);
                seq[t] = at >= 0 ? attn[size_t(at) * N + c] : (HAS_TAIL ? tail[uint(at + 3) * N + c] : 0.0f);
            }
            for (uint r = 0; r < RCH; ++r) {
                if (rc + r >= uint(W)) break;
                float v = acc[0][r];
                for (uint ro = 1; ro < NR; ++ro) v = (ro == lane) ? acc[ro][r] : v;
                const float a = static_cast<float>(static_cast<T>(v));
                seq[3 + r] = a;
                attn[size_t(rc + r) * N + c] = a;
            }
            for (uint r = 0; r < RCH; ++r) {
                if (rc + r >= uint(W)) break;
                float conv = 0.0f;
                for (uint j = 0; j < 4; ++j) {
                    const float w = cw[c * 4 + j];      // the stored (channels, taps) layout
                    if (FORM == 0) conv += seq[r + j] * w;
                    else conv = metal::fma(seq[r + j], w, conv);
                }
                const float total = seq[r + 3] + conv;
                const float value = total / as_type<float>(uint(DIVISOR));
                const float y = static_cast<float>(static_cast<T>(value));
                const size_t at = size_t(rc + r) * N + c;
                partial[at] = BOUNDARY ? y : y + static_cast<float>(x[at]);
            }
        }
    }

// END _OUTPUT

// MARK: - _ROWS

    // Rows of an affine-coded table gathered and decoded in one launch: output (r, col) is entry col of
    // table row ids[r], its code times its group's scale plus its group's bias, rounded once to the
    // table's 16-bit type (FORM 0: the product and sum in float; FORM 1: in the 16-bit type, each
    // operation rounded on its own).
    const uint col = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    if (col >= uint(COLS)) return;
    constexpr uint PER = 32 / BITS;              // codes a word
    constexpr uint MASK = (1u << BITS) - 1u;
    constexpr uint WPR = COLS / PER;             // code words a row
    constexpr uint GPR = COLS / G;               // groups a row
    const size_t id = size_t(uint(ids[r]));
    const uint code = (codes[id * WPR + col / PER] >> (BITS * (col % PER))) & MASK;
    const T scale = scales[id * GPR + col / G];
    const T bias = biases[id * GPR + col / G];
    T value;
    if (FORM == 0) {
        value = static_cast<T>(static_cast<float>(scale) * static_cast<float>(code) + static_cast<float>(bias));
    } else {
        const T scaled = scale * static_cast<T>(code);
        value = scaled + bias;
    }
    out[size_t(r) * COLS + col] = value;

// END _ROWS
