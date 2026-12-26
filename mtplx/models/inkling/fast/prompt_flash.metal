// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_flash.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HEADER

// Every loop over pieces, rows or columns is unrolled whole (none runs more than 8 times): the
// pieces are 8-wide register vectors and are only indexed with constants; a loop left rolled
// indexes them at run time and gave wrong numbers (lanes/p2 diag-1). The first-use check against
// the definition declines the launch if a build ever does that.
#define INK_EVERY _Pragma("clang loop unroll_count(8)")

template <typename E>
inline vec<E, 4> ink_four(const device E* p, uint step) {
    if (step == 0u) {
        return *reinterpret_cast<const device vec<E, 4>*>(p);
    }
    return vec<E, 4>(p[0], p[step], p[2u * step], p[3u * step]);
}

// Four consecutive profile entries pr[d_lo .. d_lo + 3] from an 8-byte-aligned row base `pr`,
// guaranteed in-bounds when d_lo + 3 < EXTENT and EXTENT % 4 == 0 (when rem != 0, a + 7 < EXTENT).
template <typename E>
inline vec<E, 4> ink_prof_four_aligned(const device E* pr, uint d_lo) {
    const uint a = d_lo & ~3u;
    const uint rem = d_lo & 3u;
    const vec<E, 4> w0 = *reinterpret_cast<const device vec<E, 4>*>(pr + a);
    if (rem == 0u) {
        return w0;
    }
    const vec<E, 4> w1 = *reinterpret_cast<const device vec<E, 4>*>(pr + a + 4u);
    if (rem == 1u) {
        return vec<E, 4>(w0[1], w0[2], w0[3], w1[0]);
    }
    if (rem == 2u) {
        return vec<E, 4>(w0[2], w0[3], w1[0], w1[1]);
    }
    return vec<E, 4>(w0[3], w1[0], w1[1], w1[2]);
}

template <typename E>
inline void ink_put_four(device E* p, vec<E, 4> x) {
    *reinterpret_cast<device vec<E, 4>*>(p) = x;
}

// END _HEADER

// MARK: - _SOURCE

    using Piece = mlx::steel::BaseNAXFrag;
    typedef vec<T, 8> tpiece;
    typedef vec<float, 8> fpiece;
    constexpr int D = 128;
    constexpr int DP = D / 16;                                  // pieces along a head
    constexpr int TG_ROWS = (TG_M / G) * 16;
    const float scale_log2 = as_type<float>(uint(SCALE)) * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint tid = thread_position_in_threadgroup.x;
    const int sg = int(tid >> 5);
    const short2 here = Piece::get_coord();
    const short fr = here.y;
    const short fc = here.x;
    const int kvh = int(threadgroup_position_in_grid.y);
    const int rows = int(params[0]);
    const int total = int(params[1]);
    const int hist = total - rows;                              // position of chunk row 0
    // Schedule heaviest (deepest causal) query tiles first to eliminate tail-wave stragglers.
    const int n_qtiles = (rows + TG_ROWS - 1) / TG_ROWS;
    const int qtile = (n_qtiles - 1) - int(threadgroup_position_in_grid.x);
    const int tg_row0 = qtile * TG_ROWS;
    const int tg_row_last = min(tg_row0 + TG_ROWS, rows) - 1;
    const int blk_row0 = tg_row0 + (sg / G) * 16;
    const int head = kvh * G + sg % G;

    // The lane's two rows: query row, position, whether it is a real row.
    int qrow[2];
    int pos[2];
    bool live[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        qrow[rp] = blk_row0 + int(fr) + 8 * rp;
        live[rp] = qrow[rp] < rows;
        pos[rp] = hist + qrow[rp];
    }

    // Element strides along a head, and whether rows are packed for 8-byte loads (step 0).
    const uint q_dim = uint(q_strides[3]);
    const uint k_dim = uint(k_strides[3]);
    const uint v_dim = uint(v_strides[3]);
    const uint q_step = (q_dim == 1u && q_strides[2] % 4 == 0 && q_strides[1] % 4 == 0) ? 0u : q_dim;
    const uint k_step = (k_dim == 1u && k_strides[2] % 4 == 0 && k_strides[1] % 4 == 0) ? 0u : k_dim;
    const uint v_step = (v_dim == 1u && v_strides[2] % 4 == 0 && v_strides[1] % 4 == 0) ? 0u : v_dim;

    // The block's queries over the whole head, held for the walk.
    tpiece qp[DP];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const device T* src = q + (size_t(head) * size_t(q_strides[1]) +
                                   size_t(live[rp] ? qrow[rp] : 0) * size_t(q_strides[2]) + size_t(fc) * size_t(q_dim));
        INK_EVERY for (short p = 0; p < DP; ++p) {
            const vec<T, 4> x = ink_four(src + uint(16 * p) * q_dim, q_step);
            INK_EVERY for (short col = 0; col < 4; ++col) {
                qp[p][rp * 4 + col] = live[rp] ? x[col] : T(0);
            }
        }
    }
    // The output, zero before the first key: eight pieces of 16 dimensions.
    static_assert(DP == 8, "a head of 128 is eight pieces");
    const fpiece zero8 = fpiece(0.0f);
    fpiece acc[DP] = {zero8, zero8, zero8, zero8, zero8, zero8, zero8, zero8};

    // The sink opens each row: maximum its logit, sum 1, output 0.
    float run_max[2];
    float run_sum[2] = {1.0f, 1.0f};
    const device T* prof_row[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const int r = live[rp] ? qrow[rp] : 0;
        run_max[rp] = live[rp]
            ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
            : 0.0f;
        prof_row[rp] = prof + (size_t(r) * size_t(prof_strides[1]) + size_t(head) * size_t(prof_strides[2]));
    }
    const uint prof_step = uint(prof_strides[3]);
    const bool prof_packed = (prof_step == 1u) && (prof_strides[2] % 4 == 0)
                          && (prof_strides[1] % 4 == 0) && ((EXTENT % 4) == 0);

    // Key and value rows of this lane in a tile: base + 16 j + fr + 8 rp. One 64-bit base a
    // lane, 32-bit element offsets from it.
    const device T* k_lane = k + (size_t(kvh) * size_t(k_strides[1]) + size_t(fc) * size_t(k_dim));
    const device T* v_lane = v + (size_t(kvh) * size_t(v_strides[1]) + size_t(fc) * size_t(v_dim));
    const uint k_row = uint(k_strides[2]);
    const uint v_row = uint(v_strides[2]);

    // Tiles some row of this threadgroup may see; tiles before t_near need no bias and no mask.
    const int pos_lo = hist + tg_row0;
    const int pos_hi = hist + tg_row_last;
    const int t_end = pos_hi / 32 + 1;
    int t_begin = 0;
    int t_near = 0;
    if (WINDOW > 0) {
        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;
        t_near = t_begin;
    } else {
        const int clear = pos_lo - EXTENT + 1;          // keys below this are far from every row
        t_near = clear > 0 ? min(clear / 32, t_end) : 0;
    }

    // Per-simdgroup causal/window bounds so extra row blocks (TG_M > G) skip tiles outside their
    // own 16-row span cleanly after the tile barrier (zero deadlock, identical bits).
    const bool blk_has_live = blk_row0 < rows;
    const int blk_pos_lo = hist + blk_row0;
    const int blk_pos_hi = hist + min(blk_row0 + 16, rows) - 1;
    constexpr int PROF_LIM = (WINDOW > 0 && WINDOW < EXTENT) ? WINDOW : EXTENT;

    for (int t = t_begin; t < t_end; ++t) {
        if (TGBAR) {
            threadgroup_barrier(mem_flags::mem_none);      // keep the blocks on one tile: shared in L1
        }
        const int base = t * 32;
        if (!blk_has_live || base > blk_pos_hi || (WINDOW > 0 && (base + 31) <= (blk_pos_lo - WINDOW))) {
            continue;
        }
        const bool near = t >= t_near;

        // Scores of the tile: keys base .. base + 15 in s[0], base + 16 .. base + 31 in s[1].
        fpiece s[2];
        s[0] = fpiece(0.0f);
        s[1] = fpiece(0.0f);
        {
            uint koff[2][2];
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short rp = 0; rp < 2; ++rp) {
                    int key = base + 16 * j + int(fr) + 8 * rp;
                    key = key < total ? key : 0;               // past the bank: masked below
                    koff[j][rp] = uint(key) * k_row;
                }
            }
            if (k_step == 0u) {
                INK_EVERY for (short p = 0; p < DP; ++p) {
                    tpiece kp[2];
                    INK_EVERY for (short j = 0; j < 2; ++j) {
                        INK_EVERY for (short rp = 0; rp < 2; ++rp) {
                            const vec<T, 4> x = *reinterpret_cast<const device vec<T, 4>*>(
                                k_lane + (koff[j][rp] + uint(16 * p)));
                            INK_EVERY for (short col = 0; col < 4; ++col) {
                                kp[j][rp * 4 + col] = x[col];
                            }
                        }
                    }
                    Piece::mma(s[0], s[1], qp[p], metal::false_type{}, kp[0], kp[1], metal::true_type{});
                    if (p == DP / 2 - 1) {
                        simdgroup_barrier(mem_flags::mem_none);     // see INK_FENCE_NOTE
                    }
                }
            } else {
                INK_EVERY for (short p = 0; p < DP; ++p) {
                    tpiece kp[2];
                    INK_EVERY for (short j = 0; j < 2; ++j) {
                        INK_EVERY for (short rp = 0; rp < 2; ++rp) {
                            const vec<T, 4> x = ink_four(k_lane + (koff[j][rp] + uint(16 * p) * k_dim), k_step);
                            INK_EVERY for (short col = 0; col < 4; ++col) {
                                kp[j][rp * 4 + col] = x[col];
                            }
                        }
                    }
                    Piece::mma(s[0], s[1], qp[p], metal::false_type{}, kp[0], kp[1], metal::true_type{});
                    if (p == DP / 2 - 1) {
                        simdgroup_barrier(mem_flags::mem_none);     // see INK_FENCE_NOTE
                    }
                }
            }
        }

        // Logits in base-2 units, masked and biased where a row is near.
        if (!near) {
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short e = 0; e < 8; ++e) {
                    s[j][e] *= scale_log2;
                }
            }
        } else {
            INK_EVERY for (short rp = 0; rp < 2; ++rp) {
                const int d_min = pos[rp] - (base + 31);
                const int d_max = pos[rp] - base;
                if (live[rp] && d_min >= 0 && d_max < PROF_LIM) {
                    if (prof_packed) {
                        INK_EVERY for (short j = 0; j < 2; ++j) {
                            const uint d_lo = uint(pos[rp] - (base + 16 * j + int(fc) + 3));
                            const vec<T, 4> bv = ink_prof_four_aligned(prof_row[rp], d_lo);
                            INK_EVERY for (short col = 0; col < 4; ++col) {
                                const short idx = rp * 4 + col;
                                s[j][idx] = fma(float(bv[3 - col]), LOG2E, s[j][idx] * scale_log2);
                            }
                        }
                    } else {
                        INK_EVERY for (short j = 0; j < 2; ++j) {
                            const int d0 = pos[rp] - (base + 16 * j + int(fc));
                            INK_EVERY for (short col = 0; col < 4; ++col) {
                                const short idx = rp * 4 + col;
                                s[j][idx] = fma(float(prof_row[rp][uint(d0 - int(col)) * prof_step]), LOG2E,
                                                s[j][idx] * scale_log2);
                            }
                        }
                    }
                } else if (WINDOW == 0 && live[rp] && d_min >= EXTENT) {
                    INK_EVERY for (short j = 0; j < 2; ++j) {
                        INK_EVERY for (short col = 0; col < 4; ++col) {
                            s[j][rp * 4 + col] *= scale_log2;
                        }
                    }
                } else {
                    INK_EVERY for (short j = 0; j < 2; ++j) {
                        INK_EVERY for (short col = 0; col < 4; ++col) {
                            const short idx = rp * 4 + col;
                            float x = s[j][idx] * scale_log2;
                            const int key = base + 16 * j + int(fc) + int(col);
                            const int d = pos[rp] - key;
                            const bool seen = live[rp] && d >= 0 && (WINDOW == 0 || d < WINDOW);
                            if (!seen) {
                                x = -INFINITY;
                            } else if (d < EXTENT) {
                                x = fma(float(prof_row[rp][uint(d) * prof_step]), LOG2E, x);
                            }
                            s[j][idx] = x;
                        }
                    }
                }
            }
        }

        // Online softmax per row: the tile's maximum, the correction of what came before, the weights.
        float corr[2];
        INK_EVERY for (short rp = 0; rp < 2; ++rp) {
            float m = -INFINITY;
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short col = 0; col < 4; ++col) {
                    m = max(m, s[j][rp * 4 + col]);
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float nm = max(run_max[rp], m);
            corr[rp] = fast::exp2(run_max[rp] - nm);
            float sum = 0.0f;
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short col = 0; col < 4; ++col) {
                    const float w = fast::exp2(s[j][rp * 4 + col] - nm);
                    s[j][rp * 4 + col] = w;
                    sum += w;
                }
            }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(8));
            run_sum[rp] = run_sum[rp] * corr[rp] + sum;
            run_max[rp] = nm;
        }
        if (simd_any(corr[0] != 1.0f || corr[1] != 1.0f)) {
            INK_EVERY for (short p = 0; p < DP; ++p) {
                INK_EVERY for (short e = 0; e < 8; ++e) {
                    acc[p][e] *= corr[e >> 2];
                }
            }
        }

        // Value sums: g-outer, j-inner keeps acc[2*g..2*g+1] hot across both 16-key halves
        // (same ascending j=0, j=1 summation order, halves simdgroup fences).
        {
            uint voff[2][2];
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short rp = 0; rp < 2; ++rp) {
                    int key = base + 16 * j + int(fr) + 8 * rp;
                    key = key < total ? key : 0;
                    voff[j][rp] = uint(key) * v_row;
                }
            }
            if (v_step == 0u) {
                INK_EVERY for (short g = 0; g < DP / 2; ++g) {
                    if (g == DP / 4) {
                        simdgroup_barrier(mem_flags::mem_none);     // see INK_FENCE_NOTE
                    }
                    INK_EVERY for (short j = 0; j < 2; ++j) {
                        tpiece vp[2];
                        INK_EVERY for (short h = 0; h < 2; ++h) {
                            INK_EVERY for (short rp = 0; rp < 2; ++rp) {
                                const vec<T, 4> x = *reinterpret_cast<const device vec<T, 4>*>(
                                    v_lane + (voff[j][rp] + uint(32 * g + 16 * h)));
                                INK_EVERY for (short col = 0; col < 4; ++col) {
                                    vp[h][rp * 4 + col] = x[col];
                                }
                            }
                        }
                        Piece::mma(acc[2 * g], acc[2 * g + 1], s[j], metal::false_type{}, vp[0], vp[1], metal::false_type{});
                    }
                }
            } else {
                INK_EVERY for (short g = 0; g < DP / 2; ++g) {
                    if (g == DP / 4) {
                        simdgroup_barrier(mem_flags::mem_none);     // see INK_FENCE_NOTE
                    }
                    INK_EVERY for (short j = 0; j < 2; ++j) {
                        tpiece vp[2];
                        INK_EVERY for (short h = 0; h < 2; ++h) {
                            INK_EVERY for (short rp = 0; rp < 2; ++rp) {
                                const vec<T, 4> x = ink_four(
                                    v_lane + (voff[j][rp] + uint(32 * g + 16 * h) * v_dim), v_step);
                                INK_EVERY for (short col = 0; col < 4; ++col) {
                                    vp[h][rp * 4 + col] = x[col];
                                }
                            }
                        }
                        Piece::mma(acc[2 * g], acc[2 * g + 1], s[j], metal::false_type{}, vp[0], vp[1], metal::false_type{});
                    }
                }
            }
        }
    }

    // Store: piece p, element 4 rp + c is dimension 16 p + fc + c of row fr + 8 rp.
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        if (!live[rp]) {
            continue;
        }
        const float inv = 1.0f / run_sum[rp];
        device T* o = out + (size_t(qrow[rp]) * size_t(HQ) + size_t(head)) * size_t(D) + size_t(fc);
        INK_GATE_ROW
        INK_EVERY for (short p = 0; p < DP; ++p) {
            vec<T, 4> y;
            INK_EVERY for (short col = 0; col < 4; ++col) {
                INK_RESULT(y[col], acc[p][rp * 4 + col] * inv, 16 * p + col)
            }
            ink_put_four(o + 16 * p, y);
        }
    }

// END _SOURCE

// MARK: - _SOURCE_SIMD

    using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
    typedef vec<T, 8> tpiece;
    typedef vec<float, 8> fpiece;
    typedef vec<T, 2> tfrag;
    typedef vec<float, 2> ffrag;
    constexpr int D = 128;
    constexpr int DP = D / 16;                                  // pieces along a head
    constexpr int TG_ROWS = (TG_M / G) * 16;
    const float scale_log2 = as_type<float>(uint(SCALE)) * 1.4426950408889634f;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint tid = thread_position_in_threadgroup.x;
    const int sg = int(tid >> 5);
    const short2 here = Frag::get_coord(ushort(tid & 31u));    // simdgroups are consecutive 32-lane runs
    const short fr = here.y;
    const short fc = here.x;
    const int kvh = int(threadgroup_position_in_grid.y);
    const int rows = int(params[0]);
    const int total = int(params[1]);
    const int hist = total - rows;
    // Schedule heaviest (deepest causal) query tiles first to eliminate tail-wave stragglers.
    const int n_qtiles = (rows + TG_ROWS - 1) / TG_ROWS;
    const int qtile = (n_qtiles - 1) - int(threadgroup_position_in_grid.x);
    const int tg_row0 = qtile * TG_ROWS;
    const int tg_row_last = min(tg_row0 + TG_ROWS, rows) - 1;
    const int blk_row0 = tg_row0 + (sg / G) * 16;
    const int head = kvh * G + sg % G;

    int qrow[2];
    int pos[2];
    bool live[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        qrow[rp] = blk_row0 + int(fr) + 8 * rp;
        live[rp] = qrow[rp] < rows;
        pos[rp] = hist + qrow[rp];
    }

    const uint q_dim = uint(q_strides[3]);
    const uint k_dim = uint(k_strides[3]);
    const uint v_dim = uint(v_strides[3]);
    const uint q_step = (q_dim == 1u && q_strides[2] % 2 == 0 && q_strides[1] % 2 == 0) ? 0u : q_dim;
    const uint v_step = (v_dim == 1u && v_strides[2] % 2 == 0 && v_strides[1] % 2 == 0) ? 0u : v_dim;

    // The block's queries over the whole head: element 4 rp + 2 h + i is dimension 16 p + 8 h + fc + i.
    tpiece qp[DP];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const device T* src = q + (size_t(head) * size_t(q_strides[1]) +
                                   size_t(live[rp] ? qrow[rp] : 0) * size_t(q_strides[2]) + size_t(fc) * size_t(q_dim));
        INK_EVERY for (short p = 0; p < DP; ++p) {
            INK_EVERY for (short h = 0; h < 2; ++h) {
                const tfrag x = ink_two(src + uint(16 * p + 8 * h) * q_dim, q_step);
                qp[p][rp * 4 + 2 * h] = live[rp] ? x[0] : T(0);
                qp[p][rp * 4 + 2 * h + 1] = live[rp] ? x[1] : T(0);
            }
        }
    }
    static_assert(DP == 8, "a head of 128 is eight pieces");
    const fpiece zero8 = fpiece(0.0f);
    fpiece acc[DP] = {zero8, zero8, zero8, zero8, zero8, zero8, zero8, zero8};

    float run_max[2];
    float run_sum[2] = {1.0f, 1.0f};
    const device T* prof_row[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const int r = live[rp] ? qrow[rp] : 0;
        run_max[rp] = live[rp]
            ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
            : 0.0f;
        prof_row[rp] = prof + (size_t(r) * size_t(prof_strides[1]) + size_t(head) * size_t(prof_strides[2]));
    }
    const uint prof_step = uint(prof_strides[3]);

    // Scores read a key's dimension fr (+ 8, + 16 p); values read a value row fr (+ 8, + 16 j) at dimensions fc, fc + 1.
    const device T* k_lane = k + (size_t(kvh) * size_t(k_strides[1]) + size_t(fr) * size_t(k_dim));
    const device T* v_lane = v + (size_t(kvh) * size_t(v_strides[1]) + size_t(fc) * size_t(v_dim));
    const uint k_row = uint(k_strides[2]);
    const uint v_row = uint(v_strides[2]);

    const int pos_lo = hist + tg_row0;
    const int pos_hi = hist + tg_row_last;
    const int t_end = pos_hi / 32 + 1;
    int t_begin = 0;
    int t_near = 0;
    if (WINDOW > 0) {
        t_begin = max(0, pos_lo - (WINDOW - 1)) / 32;
        t_near = t_begin;
    } else {
        const int clear = pos_lo - EXTENT + 1;
        t_near = clear > 0 ? min(clear / 32, t_end) : 0;
    }

    for (int t = t_begin; t < t_end; ++t) {
        if (TGBAR) {
            threadgroup_barrier(mem_flags::mem_none);
        }
        const int base = t * 32;
        const bool near = t >= t_near;
        // Key rows of the scores' fragments: base + 16 j + 8 cb + fc + i; value rows: base + 16 j + 8 kb + fr.
        uint koff[2][2][2];
        uint voff[2][2];
        INK_EVERY for (short j = 0; j < 2; ++j) {
            INK_EVERY for (short b = 0; b < 2; ++b) {
                INK_EVERY for (short i = 0; i < 2; ++i) {
                    int key = base + 16 * j + 8 * b + int(fc) + i;
                    key = key < total ? key : 0;           // past the bank: masked below
                    koff[j][b][i] = uint(key) * k_row;
                }
                int vkey = base + 16 * j + 8 * b + int(fr);
                vkey = vkey < total ? vkey : 0;
                voff[j][b] = uint(vkey) * v_row;
            }
        }

        // Scores of the tile: s[j] holds keys base + 16 j .. base + 16 j + 15.
        fpiece s[2];
        s[0] = fpiece(0.0f);
        s[1] = fpiece(0.0f);
        INK_EVERY for (short p = 0; p < DP; ++p) {
            tfrag kf[2][2][2];                              // [j][kb][cb]: dims 16 p + 8 kb + fr of keys 8 cb + fc + i
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short kb = 0; kb < 2; ++kb) {
                    const device T* src = k_lane + uint(16 * p + 8 * kb) * k_dim;
                    INK_EVERY for (short cb = 0; cb < 2; ++cb) {
                        kf[j][kb][cb] = tfrag(src[koff[j][cb][0]], src[koff[j][cb][1]]);
                    }
                }
            }
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short rb = 0; rb < 2; ++rb) {
                    INK_EVERY for (short cb = 0; cb < 2; ++cb) {
                        ffrag d = ffrag(s[j][4 * rb + 2 * cb], s[j][4 * rb + 2 * cb + 1]);
                        INK_EVERY for (short kb = 0; kb < 2; ++kb) {
                            tfrag a = tfrag(qp[p][4 * rb + 2 * kb], qp[p][4 * rb + 2 * kb + 1]);
                            Frag::template mma<T, T, float>(d, a, kf[j][kb][cb], d);
                        }
                        s[j][4 * rb + 2 * cb] = d[0];
                        s[j][4 * rb + 2 * cb + 1] = d[1];
                    }
                }
            }
        }

        // Logits in base-2 units, masked and biased where a row is near.
        INK_EVERY for (short j = 0; j < 2; ++j) {
            INK_EVERY for (short e = 0; e < 8; ++e) {
                const short rp = e >> 2;
                const short c = e & 3;
                float x = s[j][e] * scale_log2;
                if (near) {
                    const int key = base + 16 * j + int(fc) + (c & 1) + 8 * (c >> 1);
                    const int d = pos[rp] - key;
                    const bool seen = live[rp] && d >= 0 && (WINDOW == 0 || d < WINDOW);
                    if (!seen) {
                        x = -INFINITY;
                    } else if (d < EXTENT) {
                        x = fma(float(prof_row[rp][uint(d) * prof_step]), LOG2E, x);
                    }
                }
                s[j][e] = x;
            }
        }

        // Online softmax per row (the row's 16 columns of a piece live on the lanes xor 1 and xor 8 apart).
        float corr[2];
        INK_EVERY for (short rp = 0; rp < 2; ++rp) {
            float m = -INFINITY;
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short col = 0; col < 4; ++col) {
                    m = max(m, s[j][rp * 4 + col]);
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float nm = max(run_max[rp], m);
            corr[rp] = fast::exp2(run_max[rp] - nm);
            float sum = 0.0f;
            INK_EVERY for (short j = 0; j < 2; ++j) {
                INK_EVERY for (short col = 0; col < 4; ++col) {
                    const float w = fast::exp2(s[j][rp * 4 + col] - nm);
                    s[j][rp * 4 + col] = w;
                    sum += w;
                }
            }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(8));
            run_sum[rp] = run_sum[rp] * corr[rp] + sum;
            run_max[rp] = nm;
        }
        if (simd_any(corr[0] != 1.0f || corr[1] != 1.0f)) {
            INK_EVERY for (short p = 0; p < DP; ++p) {
                INK_EVERY for (short e = 0; e < 8; ++e) {
                    acc[p][e] *= corr[e >> 2];
                }
            }
        }

        // Value sums: each 16-key half of the tile against those keys' values, one 16-dimension piece at a time.
        INK_EVERY for (short j = 0; j < 2; ++j) {
            INK_EVERY for (short g = 0; g < DP; ++g) {
                tfrag vf[2][2];                             // [kb][cb]: rows 16 j + 8 kb + fr, dims 16 g + 8 cb + fc + i
                INK_EVERY for (short kb = 0; kb < 2; ++kb) {
                    INK_EVERY for (short cb = 0; cb < 2; ++cb) {
                        vf[kb][cb] = ink_two(v_lane + (voff[j][kb] + uint(16 * g + 8 * cb) * v_dim), v_step);
                    }
                }
                INK_EVERY for (short rb = 0; rb < 2; ++rb) {
                    INK_EVERY for (short cb = 0; cb < 2; ++cb) {
                        ffrag d = ffrag(acc[g][4 * rb + 2 * cb], acc[g][4 * rb + 2 * cb + 1]);
                        INK_EVERY for (short kb = 0; kb < 2; ++kb) {
                            ffrag a = ffrag(s[j][4 * rb + 2 * kb], s[j][4 * rb + 2 * kb + 1]);
                            Frag::template mma<float, T, float>(d, a, vf[kb][cb], d);
                        }
                        acc[g][4 * rb + 2 * cb] = d[0];
                        acc[g][4 * rb + 2 * cb + 1] = d[1];
                    }
                }
            }
        }
    }

    // Store: piece p, element 4 rp + 2 h + i is dimension 16 p + 8 h + fc + i of row fr + 8 rp.
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        if (!live[rp]) {
            continue;
        }
        const float inv = 1.0f / run_sum[rp];
        device T* o = out + (size_t(qrow[rp]) * size_t(HQ) + size_t(head)) * size_t(D) + size_t(fc);
        INK_GATE_ROW
        INK_EVERY for (short p = 0; p < DP; ++p) {
            INK_EVERY for (short h = 0; h < 2; ++h) {
                vec<T, 2> y;
                INK_EVERY for (short i = 0; i < 2; ++i) {
                    INK_RESULT(y[i], acc[p][rp * 4 + 2 * h + i] * inv, 16 * p + 8 * h + i)
                }
                ink_put_two(o + 16 * p + 8 * h, y);
            }
        }
    }

// END _SOURCE_SIMD

// MARK: - _RESULT_GATED

#define INK_RESULT(Y_, V_, DIM_)                                                         \
    {                                                                                    \
        const T hv = T(V_);                                                              \
        const float gx = float(gp[DIM_]);                                                \
        const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gx)));          \
        Y_ = T(float(hv) * (gx < 0.0f ? tail : 1.0f - tail));                            \
    }

// END _RESULT_GATED

// MARK: - _derive_pass_kernel.init_old
    const fpiece zero8 = fpiece(0.0f);
    fpiece acc[DP] = {zero8, zero8, zero8, zero8, zero8, zero8, zero8, zero8};

    float run_max[2];
    float run_sum[2] = {1.0f, 1.0f};
    const device T* prof_row[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const int r = live[rp] ? qrow[rp] : 0;
        run_max[rp] = live[rp]
            ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
            : 0.0f;
        prof_row[rp] = prof + (size_t(r) * size_t(prof_strides[1]) + size_t(head) * size_t(prof_strides[2]));
    }

// END _derive_pass_kernel.init_old

// MARK: - _derive_pass_kernel.init_new
    const fpiece zero8 = fpiece(0.0f);
    fpiece acc[DP] = {zero8, zero8, zero8, zero8, zero8, zero8, zero8, zero8};

    float run_max[2];
    float run_sum[2] = {1.0f, 1.0f};
    const device T* prof_row[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const int r = live[rp] ? qrow[rp] : 0;
        prof_row[rp] = prof + (size_t(r) * size_t(prof_strides[1]) + size_t(head) * size_t(prof_strides[2]));
        if (PASS_MODE == 0) {
            run_max[rp] = live[rp]
                ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
                : 0.0f;
        } else if (live[rp]) {
            const size_t stat_at = size_t(qrow[rp]) * size_t(HQ) + size_t(head);
            run_max[rp] = in_max[stat_at];
            run_sum[rp] = in_sum[stat_at];
            const size_t ia_base = stat_at * size_t(D) + size_t(fc);
            INK_EVERY for (short p = 0; p < DP; ++p) {
                INK_EVERY for (short h = 0; h < 2; ++h) {
                    const size_t o = ia_base + size_t(16 * p + 8 * h);
                    acc[p][rp * 4 + 2 * h] = in_acc[o];
                    acc[p][rp * 4 + 2 * h + 1] = in_acc[o + 1];
                }
            }
        } else {
            run_max[rp] = 0.0f;
        }
    }

// END _derive_pass_kernel.init_new

// MARK: - _derive_pass_kernel.store_old
    // Store: piece p, element 4 rp + 2 h + i is dimension 16 p + 8 h + fc + i of row fr + 8 rp.
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        if (!live[rp]) {
            continue;
        }
        const float inv = 1.0f / run_sum[rp];
        device T* o = out + (size_t(qrow[rp]) * size_t(HQ) + size_t(head)) * size_t(D) + size_t(fc);
        INK_GATE_ROW
        INK_EVERY for (short p = 0; p < DP; ++p) {
            INK_EVERY for (short h = 0; h < 2; ++h) {
                vec<T, 2> y;
                INK_EVERY for (short i = 0; i < 2; ++i) {
                    INK_RESULT(y[i], acc[p][rp * 4 + 2 * h + i] * inv, 16 * p + 8 * h + i)
                }
                ink_put_two(o + 16 * p + 8 * h, y);
            }
        }
    }

// END _derive_pass_kernel.store_old

// MARK: - _derive_pass_kernel.store_new
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        if (!live[rp]) {
            continue;
        }
        const size_t stat_at = size_t(qrow[rp]) * size_t(HQ) + size_t(head);
        if (PASS_MODE == 2) {
            const float inv = 1.0f / run_sum[rp];
            device T* o = out + stat_at * size_t(D) + size_t(fc);
            INK_GATE_ROW
            INK_EVERY for (short p = 0; p < DP; ++p) {
                INK_EVERY for (short h = 0; h < 2; ++h) {
                    vec<T, 2> y;
                    INK_EVERY for (short i = 0; i < 2; ++i) {
                        INK_RESULT(y[i], acc[p][rp * 4 + 2 * h + i] * inv, 16 * p + 8 * h + i)
                    }
                    ink_put_two(o + 16 * p + 8 * h, y);
                }
            }
        } else {
            device float* oa = out_acc + stat_at * size_t(D) + size_t(fc);
            INK_EVERY for (short p = 0; p < DP; ++p) {
                INK_EVERY for (short h = 0; h < 2; ++h) {
                    ink_put_two(oa + 16 * p + 8 * h, vec<float, 2>(acc[p][rp * 4 + 2 * h], acc[p][rp * 4 + 2 * h + 1]));
                }
            }
            if (fc == 0) {
                out_max[stat_at] = run_max[rp];
                out_sum[stat_at] = run_sum[rp];
            }
        }
    }

// END _derive_pass_kernel.store_new

// MARK: - _derive_pass_kernel.init_old.2
    const fpiece zero8 = fpiece(0.0f);
    fpiece acc[DP] = {zero8, zero8, zero8, zero8, zero8, zero8, zero8, zero8};

    // The sink opens each row: maximum its logit, sum 1, output 0.
    float run_max[2];
    float run_sum[2] = {1.0f, 1.0f};
    const device T* prof_row[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const int r = live[rp] ? qrow[rp] : 0;
        run_max[rp] = live[rp]
            ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
            : 0.0f;
        prof_row[rp] = prof + (size_t(r) * size_t(prof_strides[1]) + size_t(head) * size_t(prof_strides[2]));
    }

// END _derive_pass_kernel.init_old.2

// MARK: - _derive_pass_kernel.init_new.2
    const fpiece zero8 = fpiece(0.0f);
    fpiece acc[DP] = {zero8, zero8, zero8, zero8, zero8, zero8, zero8, zero8};

    // First pass opens with sink; later passes reload carry-state (acc, run_max, run_sum).
    float run_max[2];
    float run_sum[2] = {1.0f, 1.0f};
    const device T* prof_row[2];
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        const int r = live[rp] ? qrow[rp] : 0;
        prof_row[rp] = prof + (size_t(r) * size_t(prof_strides[1]) + size_t(head) * size_t(prof_strides[2]));
        if (PASS_MODE == 0) {
            run_max[rp] = live[rp]
                ? float(sink[size_t(r) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E
                : 0.0f;
        } else if (live[rp]) {
            const size_t stat_at = size_t(qrow[rp]) * size_t(HQ) + size_t(head);
            run_max[rp] = in_max[stat_at];
            run_sum[rp] = in_sum[stat_at];
            const size_t ia_base = stat_at * size_t(D) + size_t(fc);
            INK_EVERY for (short p = 0; p < DP; ++p) {
                const size_t o = ia_base + size_t(16 * p);
                INK_EVERY for (short col = 0; col < 4; ++col) {
                    acc[p][rp * 4 + col] = in_acc[o + size_t(col)];
                }
            }
        } else {
            run_max[rp] = 0.0f;
        }
    }

// END _derive_pass_kernel.init_new.2

// MARK: - _derive_pass_kernel.store_old.2
    // Store: piece p, element 4 rp + c is dimension 16 p + fc + c of row fr + 8 rp.
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        if (!live[rp]) {
            continue;
        }
        const float inv = 1.0f / run_sum[rp];
        device T* o = out + (size_t(qrow[rp]) * size_t(HQ) + size_t(head)) * size_t(D) + size_t(fc);
        INK_GATE_ROW
        INK_EVERY for (short p = 0; p < DP; ++p) {
            vec<T, 4> y;
            INK_EVERY for (short col = 0; col < 4; ++col) {
                INK_RESULT(y[col], acc[p][rp * 4 + col] * inv, 16 * p + col)
            }
            ink_put_four(o + 16 * p, y);
        }
    }

// END _derive_pass_kernel.store_old.2

// MARK: - _derive_pass_kernel.store_new.2
    INK_EVERY for (short rp = 0; rp < 2; ++rp) {
        if (!live[rp]) {
            continue;
        }
        const size_t stat_at = size_t(qrow[rp]) * size_t(HQ) + size_t(head);
        if (PASS_MODE == 2) {
            const float inv = 1.0f / run_sum[rp];
            device T* o = out + stat_at * size_t(D) + size_t(fc);
            INK_GATE_ROW
            INK_EVERY for (short p = 0; p < DP; ++p) {
                vec<T, 4> y;
                INK_EVERY for (short col = 0; col < 4; ++col) {
                    INK_RESULT(y[col], acc[p][rp * 4 + col] * inv, 16 * p + col)
                }
                ink_put_four(o + 16 * p, y);
            }
        } else {
            device float* oa = out_acc + stat_at * size_t(D) + size_t(fc);
            INK_EVERY for (short p = 0; p < DP; ++p) {
                vec<float, 4> v(
                    acc[p][rp * 4 + 0], acc[p][rp * 4 + 1],
                    acc[p][rp * 4 + 2], acc[p][rp * 4 + 3]
                );
                ink_put_four(oa + 16 * p, v);
            }
            if (fc == 0) {
                out_max[stat_at] = run_max[rp];
                out_sum[stat_at] = run_sum[rp];
            }
        }
    }

// END _derive_pass_kernel.store_new.2

// MARK: - _build_simd_tg_source.init_state

    const int safe_row = live ? qrow : 0;
    float run_max = -INFINITY;
    float run_sum = 0.0f;
    if (PASS_MODE == 0) {
        if (live) {
            run_max = float(sink[size_t(safe_row) * size_t(sink_strides[1]) + size_t(head) * size_t(sink_strides[2])]) * LOG2E;
            run_sum = 1.0f;
        }
        (void)in_acc;
        (void)in_max;
        (void)in_sum;
    } else {
        const size_t stat_at = size_t(safe_row) * size_t(HQ) + size_t(head);
        if (live) {
            run_max = in_max[stat_at];
            run_sum = in_sum[stat_at];
        }
        for (int c_blk = 0; c_blk < 4; ++c_blk) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const size_t base_d = size_t(c_blk * 32) + size_t(half_k * 16u);
            if (live) {
                const device float* src_a = in_acc + stat_at * size_t(D) + base_d;
                for (int i = 0; i < 16; ++i) {
                    s_tile[sg][r_loc * 32 + int(half_k * 16u) + i] = src_a[i];
                }
            } else {
                for (int i = 0; i < 16; ++i) {
                    s_tile[sg][r_loc * 32 + int(half_k * 16u) + i] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (short rb = 0; rb < 2; ++rb) {
                for (short j = 0; j < 4; ++j) {
                    simdgroup_load(acc[rb][c_blk * 4 + j], s_tile[sg] + (rb * 8) * 32 + j * 8, 32);
                }
            }
        }
    }

// END _build_simd_tg_source.init_state

// MARK: - _build_simd_tg_source.epilogue

    // Store unnormalized float32 accumulators and online-softmax stats per row/head.
    for (int c_blk = 0; c_blk < 4; ++c_blk) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (short rb = 0; rb < 2; ++rb) {
            for (short j = 0; j < 4; ++j) {
                simdgroup_store(acc[rb][c_blk * 4 + j], s_tile[sg] + (rb * 8) * 32 + j * 8, 32);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (live) {
            const size_t stat_at = size_t(qrow) * size_t(HQ) + size_t(head);
            const int d_off = c_blk * 32 + int(half_k * 16u);
            device float* oa = out_acc + stat_at * size_t(D) + size_t(d_off);
            for (int i = 0; i < 16; ++i) {
                oa[i] = s_tile[sg][r_loc * 32 + int(half_k * 16u) + i];
            }
            if (c_blk == 0 && half_k == 0u) {
                out_max[stat_at] = run_max;
                out_sum[stat_at] = run_sum;
            }
        }
    }

// END _build_simd_tg_source.epilogue

// MARK: - _WINDOW_SOURCE

    const uint d = thread_position_in_grid.x;
    const int r = int(thread_position_in_grid.y);
    const int h = int(thread_position_in_grid.z);
    const int start = int(params[0]);
    const int kept = int(params[1]) - start;
    const int n_out = kept + int(params[2]);
    const size_t at = (size_t(h) * size_t(n_out) + size_t(r)) * size_t(D) + size_t(d);
    if (r < kept) {
        const int s = start + r;
        ko[at] = kold[size_t(h) * size_t(kold_strides[1]) + size_t(s) * size_t(kold_strides[2]) + size_t(d) * size_t(kold_strides[3])];
        vo[at] = vold[size_t(h) * size_t(vold_strides[1]) + size_t(s) * size_t(vold_strides[2]) + size_t(d) * size_t(vold_strides[3])];
    } else {
        const int n = r - kept;
        ko[at] = knew[size_t(h) * size_t(knew_strides[1]) + size_t(n) * size_t(knew_strides[2]) + size_t(d) * size_t(knew_strides[3])];
        vo[at] = vnew[size_t(h) * size_t(vnew_strides[1]) + size_t(n) * size_t(vnew_strides[2]) + size_t(d) * size_t(vnew_strides[3])];
    }

// END _WINDOW_SOURCE

// MARK: - _HEADER_MPP

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

template <
    typename T,
    int HQ,
    int WINDOW,
    int R,
    int DREL,
    bool GATED,
    int PASS_MODE,
    typename QSlice,
    typename OSlice,
    typename GSlice>
inline void mtplx_flash_mpp_sg(
    QSlice q_tile,
    metal::tensor<device T, metal::dextents<int, 2>, metal::tensor_inline> tK,
    metal::tensor<device T, metal::dextents<int, 2>, metal::tensor_inline> tV,
    OSlice o_tile,
    GSlice g_tile,
    threadgroup float* sg_row_scratch,
    const device float* in_acc,
    device float* out_acc,
    const device T* rel_h,
    size_t rel_h_s1,
    size_t rel_h_s2,
    const device T* rel_basis_t,
    const device T* sink,
    size_t sink_s1,
    size_t sink_s2,
    const device float* in_max,
    const device float* in_sum,
    device float* out_max,
    device float* out_sum,
    int L,
    int S,
    int hist,
    int q0,
    int head,
    uint scale_bits,
    int k_lo,
    int k_hi_end
) {
    constexpr int D = 128;
    constexpr int BK = 32;
    constexpr int DREL4 = DREL / 4;
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = as_type<float>(scale_bits) * LOG2E;
    using ftensor = metal::tensor<device float, metal::dextents<int, 2>, metal::tensor_inline>;
    using tg1tensor = metal::tensor<threadgroup float, metal::extents<int, 16>, metal::tensor_inline>;
    const bool q_full = (q0 + 16) <= L;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroup> qk;

    constexpr auto pv_desc = matmul2d_descriptor(
        16, D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv;

    using QS = metal::remove_addrspace_t<QSlice>;
    using KFull = metal::tensor<device T, metal::extents<int, D, BK>, metal::tensor_inline>;
    using VFull = metal::tensor<device T, metal::extents<int, D, BK>, metal::tensor_inline>;

    auto Sc = qk.template get_destination_cooperative_tensor<QS, KFull, float>();
    auto Sc_t = qk.template get_destination_cooperative_tensor<QS, KFull, T>();
    auto Pc_proto = pv.template get_left_input_cooperative_tensor<T, T, float>(Sc_t);
    using PS = metal::remove_addrspace_t<decltype(Pc_proto)>;
    auto Oc = pv.template get_destination_cooperative_tensor<PS, VFull, float>();

    // Layout-agnostic Metal 4.0 MPP row-reduction cooperative tensors (M=16 rows, zero hardcoded shuffles).
    auto r_max = qk.template get_row_reduction_destination_cooperative_tensor<QS, KFull, float>();
    auto r_sum = qk.template get_row_reduction_destination_cooperative_tensor<QS, KFull, float>();
    auto r_corr = qk.template get_row_reduction_destination_cooperative_tensor<QS, KFull, float>();
    auto t_max = qk.template get_row_reduction_destination_cooperative_tensor<QS, KFull, float>();
    auto t_sum = qk.template get_row_reduction_destination_cooperative_tensor<QS, KFull, float>();
    tg1tensor tRowScratch(sg_row_scratch, metal::extents<int, 16>());

    if constexpr (PASS_MODE <= 0) {
        (void)in_acc;
        (void)in_max;
        (void)in_sum;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
            if (Oc.is_valid_element(i)) {
                Oc[i] = 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < r_max.get_capacity(); ++i) {
            if (r_max.is_valid_element(i)) {
                const int qr = q0 + r_max.get_multidimensional_index(i)[0];
                r_max[i] = (qr < L)
                    ? float(sink[size_t(qr) * sink_s1 + size_t(head) * sink_s2]) * LOG2E
                    : 0.0f;
                r_sum[i] = 1.0f;
            }
        }
    } else {
        (void)sink;
        (void)sink_s1;
        (void)sink_s2;
        ftensor tInAcc(
            const_cast<device float*>(in_acc + size_t(head) * size_t(D)),
            metal::dextents<int, 2>(D, L),
            metal::array<int, 2>{1, HQ * D});
        if (q_full) {
            Oc.load(tInAcc.template slice<D, 16>(0, q0));
        } else {
            Oc.load(tInAcc.slice(0, q0));
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < r_max.get_capacity(); ++i) {
            if (r_max.is_valid_element(i)) {
                const int qr = q0 + r_max.get_multidimensional_index(i)[0];
                if (qr < L) {
                    const size_t stat_at = size_t(qr) * size_t(HQ) + size_t(head);
                    r_max[i] = in_max[stat_at];
                    r_sum[i] = in_sum[stat_at];
                } else {
                    r_max[i] = 0.0f;
                    r_sum[i] = 1.0f;
                }
            }
        }
    }

    const int d0 = hist + q0;
    const int q_live = metal::min(16, L - q0);
    const int d_last_all = hist + q0 + q_live - 1;
    int k_start = 0;
    if constexpr (WINDOW > 0) {
        k_start = (metal::max(0, d0 - (WINDOW - 1)) / BK) * BK;
    }
    int d_last = d_last_all;
    if constexpr (PASS_MODE >= 0) {
        k_start = metal::max(k_start, k_lo);
        d_last = metal::min(d_last_all, k_hi_end - 1);
    } else {
        (void)k_lo;
        (void)k_hi_end;
    }

    int k0 = k_start;

    // Phase 1: Far plain loop (WINDOW == 0, k0 <= d0 - R - BK + 1).
    // Every key in [k0, k0 + BK - 1] is strictly visible, strictly in-bounds, and past distance R:
    // ZERO mask, ZERO rel_h registers, ZERO rel_basis_t reads, ZERO branches.
    if constexpr (WINDOW == 0) {
        const int far_limit = metal::min(d0 - R - BK + 1, d_last - BK + 1);
        for (; k0 <= far_limit; k0 += BK) {
            auto k_tile = tK.template slice<D, BK>(0, k0);
            qk.run(q_tile, k_tile, Sc);

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                if (Sc.is_valid_element(i)) {
                    Sc[i] *= scale_log2;
                }
            }
            reduce_rows(Sc, t_max, reduction_operation::max, -INFINITY);

            bool need_scale = false;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < r_max.get_capacity(); ++i) {
                if (r_max.is_valid_element(i)) {
                    const float nm = metal::max(r_max[i], t_max[i]);
                    const float c = fast::exp2(r_max[i] - nm);
                    r_corr[i] = c;
                    r_max[i] = nm;
                    need_scale = need_scale || (c != 1.0f);
                }
            }
            if (is_iterator_compatible(Sc, r_max)) {
                for (auto it = Sc.begin(); it != Sc.end(); ++it) {
                    *it = fast::exp2(*it - *r_max.map_iterator(it));
                }
            } else {
                r_max.store(tRowScratch);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                    if (Sc.is_valid_element(i)) {
                        const int r_loc = Sc.get_multidimensional_index(i)[1];
                        Sc[i] = fast::exp2(Sc[i] - sg_row_scratch[r_loc]);
                    }
                }
            }
            reduce_rows(Sc, t_sum, reduction_operation::sum, 0.0f);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < r_sum.get_capacity(); ++i) {
                if (r_sum.is_valid_element(i)) {
                    r_sum[i] = r_sum[i] * r_corr[i] + t_sum[i];
                }
            }
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                if (Sc.is_valid_element(i)) {
                    Sc_t[i] = T(Sc[i]);
                }
            }
            if (simd_any(need_scale)) {
                if (is_iterator_compatible(Oc, r_corr)) {
                    for (auto it = Oc.begin(); it != Oc.end(); ++it) {
                        *it *= *r_corr.map_iterator(it);
                    }
                } else {
                    r_corr.store(tRowScratch);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
                        if (Oc.is_valid_element(i)) {
                            const int r_loc = Oc.get_multidimensional_index(i)[1];
                            Oc[i] *= sg_row_scratch[r_loc];
                        }
                    }
                }
            }
            auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Sc_t);
            auto v_tile = tV.template slice<D, BK>(0, k0);
            pv.run(Pc, v_tile, Oc);
        }
    }

    // Phase 2: Near / Causal / Window loop (k0 <= d_last).
    // Caches up to 2 lane-owned rows of rel_h in registers (with automatic direct-load fallback for
    // any layout with >2 rows/lane) and evaluates dot(rel_h, rel_basis_t[dist]) on-the-fly from the
    // 32 KB L1-resident rel_basis_t table (ZERO materialized profiles buffer).
    if (k0 <= d_last) {
        int r_loc0 = -1;
        int r_loc1 = -1;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < r_max.get_capacity(); ++i) {
            if (r_max.is_valid_element(i)) {
                const int r = r_max.get_multidimensional_index(i)[0];
                if (r_loc0 < 0) {
                    r_loc0 = r;
                } else if (r != r_loc0 && r_loc1 < 0) {
                    r_loc1 = r;
                }
            }
        }
        vec<T, 4> ra4[DREL4];
        vec<T, 4> rb4[DREL4];
        const int qr0 = (r_loc0 >= 0 && (q0 + r_loc0) < L) ? (q0 + r_loc0) : 0;
        const int qr1 = (r_loc1 >= 0 && (q0 + r_loc1) < L) ? (q0 + r_loc1) : 0;
        const device T* rh0 = rel_h + size_t(qr0) * rel_h_s1 + size_t(head) * rel_h_s2;
        const device T* rh1 = rel_h + size_t(qr1) * rel_h_s1 + size_t(head) * rel_h_s2;
        #pragma clang loop unroll(full)
        for (short u = 0; u < DREL4; ++u) {
            ra4[u] = *reinterpret_cast<const device vec<T, 4>*>(rh0 + u * 4);
            rb4[u] = *reinterpret_cast<const device vec<T, 4>*>(rh1 + u * 4);
        }

        for (; k0 <= d_last; k0 += BK) {
            const bool k_full = (k0 + BK) <= S;
            if (k_full) {
                auto k_tile = tK.template slice<D, BK>(0, k0);
                qk.run(q_tile, k_tile, Sc);
            } else {
                auto k_tile = tK.slice(0, k0);
                qk.run(q_tile, k_tile, Sc);
            }

            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                if (Sc.is_valid_element(i)) {
                    const auto coord = Sc.get_multidimensional_index(i);
                    const int key = k0 + coord[0];
                    const int r_loc = coord[1];
                    const int qr = q0 + r_loc;
                    const int dist = (hist + qr) - key;
                    const bool seen = (qr < L) && (dist >= 0) && (WINDOW == 0 || dist < WINDOW);
                    float x = Sc[i] * scale_log2;
                    if (!seen) {
                        x = -INFINITY;
                    } else if (dist < R) {
                        const device vec<T, 4>* rp4 = reinterpret_cast<const device vec<T, 4>*>(
                            rel_basis_t + size_t(dist) * size_t(DREL));
                        float b = 0.0f;
                        if (r_loc == r_loc0) {
                            #pragma clang loop unroll(full)
                            for (short u = 0; u < DREL4; ++u) {
                                b += metal::dot(float4(ra4[u]), float4(rp4[u]));
                            }
                        } else if (r_loc == r_loc1) {
                            #pragma clang loop unroll(full)
                            for (short u = 0; u < DREL4; ++u) {
                                b += metal::dot(float4(rb4[u]), float4(rp4[u]));
                            }
                        } else {
                            const device vec<T, 4>* rh4 = reinterpret_cast<const device vec<T, 4>*>(
                                rel_h + size_t(qr) * rel_h_s1 + size_t(head) * rel_h_s2);
                            #pragma clang loop unroll(full)
                            for (short u = 0; u < DREL4; ++u) {
                                b += metal::dot(float4(rh4[u]), float4(rp4[u]));
                            }
                        }
                        x = metal::fma(b, LOG2E, x);
                    }
                    Sc[i] = x;
                }
            }
            reduce_rows(Sc, t_max, reduction_operation::max, -INFINITY);

            bool need_scale = false;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < r_max.get_capacity(); ++i) {
                if (r_max.is_valid_element(i)) {
                    const float nm = metal::max(r_max[i], t_max[i]);
                    const float c = fast::exp2(r_max[i] - nm);
                    r_corr[i] = c;
                    r_max[i] = nm;
                    need_scale = need_scale || (c != 1.0f);
                }
            }
            if (is_iterator_compatible(Sc, r_max)) {
                for (auto it = Sc.begin(); it != Sc.end(); ++it) {
                    *it = fast::exp2(*it - *r_max.map_iterator(it));
                }
            } else {
                r_max.store(tRowScratch);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                    if (Sc.is_valid_element(i)) {
                        const int r_loc = Sc.get_multidimensional_index(i)[1];
                        Sc[i] = fast::exp2(Sc[i] - sg_row_scratch[r_loc]);
                    }
                }
            }
            reduce_rows(Sc, t_sum, reduction_operation::sum, 0.0f);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < r_sum.get_capacity(); ++i) {
                if (r_sum.is_valid_element(i)) {
                    r_sum[i] = r_sum[i] * r_corr[i] + t_sum[i];
                }
            }
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Sc.get_capacity(); ++i) {
                if (Sc.is_valid_element(i)) {
                    Sc_t[i] = T(Sc[i]);
                }
            }
            if (simd_any(need_scale)) {
                if (is_iterator_compatible(Oc, r_corr)) {
                    for (auto it = Oc.begin(); it != Oc.end(); ++it) {
                        *it *= *r_corr.map_iterator(it);
                    }
                } else {
                    r_corr.store(tRowScratch);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
                        if (Oc.is_valid_element(i)) {
                            const int r_loc = Oc.get_multidimensional_index(i)[1];
                            Oc[i] *= sg_row_scratch[r_loc];
                        }
                    }
                }
            }
            auto Pc = pv.template get_left_input_cooperative_tensor<T, T, float>(Sc_t);
            if (k_full) {
                auto v_tile = tV.template slice<D, BK>(0, k0);
                pv.run(Pc, v_tile, Oc);
            } else {
                auto v_tile = tV.slice(0, k0);
                pv.run(Pc, v_tile, Oc);
            }
        }
    }

    if constexpr (PASS_MODE == 0 || PASS_MODE == 1) {
        (void)o_tile;
        (void)g_tile;
        ftensor tOutAcc(
            out_acc + size_t(head) * size_t(D),
            metal::dextents<int, 2>(D, L),
            metal::array<int, 2>{1, HQ * D});
        if (q_full) {
            Oc.store(tOutAcc.template slice<D, 16>(0, q0));
        } else {
            Oc.store(tOutAcc.slice(0, q0));
        }
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < r_max.get_capacity(); ++i) {
            if (r_max.is_valid_element(i)) {
                const int qr = q0 + r_max.get_multidimensional_index(i)[0];
                if (qr < L) {
                    const size_t stat_at = size_t(qr) * size_t(HQ) + size_t(head);
                    out_max[stat_at] = r_max[i];
                    out_sum[stat_at] = r_sum[i];
                }
            }
        }
    } else {
        (void)q_full;
        (void)out_acc;
        (void)out_max;
        (void)out_sum;
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < r_corr.get_capacity(); ++i) {
            if (r_corr.is_valid_element(i)) {
                r_corr[i] = 1.0f / r_sum[i];
            }
        }
        if (is_iterator_compatible(Oc, r_corr)) {
            for (auto it = Oc.begin(); it != Oc.end(); ++it) {
                *it *= *r_corr.map_iterator(it);
            }
        } else {
            r_corr.store(tRowScratch);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
                if (Oc.is_valid_element(i)) {
                    const int r_loc = Oc.get_multidimensional_index(i)[1];
                    Oc[i] *= sg_row_scratch[r_loc];
                }
            }
        }
        auto Oh = pv.template get_destination_cooperative_tensor<PS, VFull, T>();
        if constexpr (GATED) {
            auto Gc = pv.template get_destination_cooperative_tensor<PS, VFull, T>();
            Gc.load(g_tile);
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Oh.get_capacity(); ++i) {
                if (Oh.is_valid_element(i)) {
                    const T hv = T(Oc[i]);
                    const float gx = float(Gc[i]);
                    const float tail = 1.0f / (1.0f + metal::precise::exp(metal::abs(gx)));
                    Oh[i] = T(float(hv) * (gx < 0.0f ? tail : 1.0f - tail));
                }
            }
        } else {
            (void)g_tile;
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < Oh.get_capacity(); ++i) {
                if (Oh.is_valid_element(i)) {
                    Oh[i] = T(Oc[i]);
                }
            }
        }
        Oh.store(o_tile);
    }
}

// END _HEADER_MPP

// MARK: - _SOURCE_MPP

    constexpr int D = 128;
    const int L = int(sizes[0]);
    const int S = int(sizes[1]);
    const int hist = S - L;
    const int n_qtiles = (L + 63) / 64;
    const int qtile = (n_qtiles - 1) - int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);
    const int kvh = head / G;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int q0 = qtile * 64 + sg * 16;
    threadgroup float row_scratch[4][16];
    if (q0 >= L) {
        return;
    }

    using dtensor = metal::tensor<device T, metal::dextents<int, 2>, metal::tensor_inline>;
    const int q_rs = L > 1 ? int(q_strides[2]) : D;
    const int k_rs = S > 1 ? int(k_strides[2]) : D;
    const int v_rs = S > 1 ? int(v_strides[2]) : D;
    const int o_rs = HQ * D;

    dtensor tQ(
        const_cast<device T*>(q + size_t(head) * size_t(q_strides[1])),
        metal::dextents<int, 2>(D, L),
        metal::array<int, 2>{1, q_rs});
    dtensor tK(
        const_cast<device T*>(k + size_t(kvh) * size_t(k_strides[1])),
        metal::dextents<int, 2>(D, S),
        metal::array<int, 2>{1, k_rs});
    dtensor tV(
        const_cast<device T*>(v + size_t(kvh) * size_t(v_strides[1])),
        metal::dextents<int, 2>(D, S),
        metal::array<int, 2>{1, v_rs});
    dtensor tO(
        out + size_t(head) * size_t(D),
        metal::dextents<int, 2>(D, L),
        metal::array<int, 2>{1, o_rs});
#if INK_MPP_GATED
    const int g_rs = L > 1 ? int(gate_strides[1]) : o_rs;
    dtensor tG(
        const_cast<device T*>(gate + size_t(head) * size_t(D)),
        metal::dextents<int, 2>(D, L),
        metal::array<int, 2>{1, g_rs});
#else
    dtensor tG = tO;
#endif

    if (q0 + 16 <= L) {
        mtplx_flash_mpp_sg<T, HQ, WINDOW, R, DREL, bool(INK_MPP_GATED), -1>(
            tQ.template slice<D, 16>(0, q0),
            tK,
            tV,
            tO.template slice<D, 16>(0, q0),
            tG.template slice<D, 16>(0, q0),
            row_scratch[sg],
            nullptr,
            nullptr,
            rel_h,
            size_t(rel_h_strides[1]),
            size_t(rel_h_strides[2]),
            rel_basis_t,
            sink,
            size_t(sink_strides[1]),
            size_t(sink_strides[2]),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            L,
            S,
            hist,
            q0,
            head,
            uint(SCALE),
            0,
            S);
    } else {
        mtplx_flash_mpp_sg<T, HQ, WINDOW, R, DREL, bool(INK_MPP_GATED), -1>(
            tQ.slice(0, q0),
            tK,
            tV,
            tO.slice(0, q0),
            tG.slice(0, q0),
            row_scratch[sg],
            nullptr,
            nullptr,
            rel_h,
            size_t(rel_h_strides[1]),
            size_t(rel_h_strides[2]),
            rel_basis_t,
            sink,
            size_t(sink_strides[1]),
            size_t(sink_strides[2]),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            L,
            S,
            hist,
            q0,
            head,
            uint(SCALE),
            0,
            S);
    }

// END _SOURCE_MPP

// MARK: - _SOURCE_MPP_PASS

    constexpr int D = 128;
    const int L = int(sizes[0]);
    const int S = int(sizes[1]);
    const int k_lo = int(sizes[2]) * 32;
    const int k_hi_end = int(sizes[3]) * 32;
    const int hist = S - L;
    const int n_qtiles = (L + 63) / 64;
    const int qtile = (n_qtiles - 1) - int(threadgroup_position_in_grid.x);
    const int head = int(threadgroup_position_in_grid.y);
    const int kvh = head / G;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int q0 = qtile * 64 + sg * 16;
    threadgroup float row_scratch[4][16];
    if (q0 >= L) {
        return;
    }

    using dtensor = metal::tensor<device T, metal::dextents<int, 2>, metal::tensor_inline>;
    const int q_rs = L > 1 ? int(q_strides[2]) : D;
    const int k_rs = S > 1 ? int(k_strides[2]) : D;
    const int v_rs = S > 1 ? int(v_strides[2]) : D;
    const int o_rs = HQ * D;

    dtensor tQ(
        const_cast<device T*>(q + size_t(head) * size_t(q_strides[1])),
        metal::dextents<int, 2>(D, L),
        metal::array<int, 2>{1, q_rs});
    dtensor tK(
        const_cast<device T*>(k + size_t(kvh) * size_t(k_strides[1])),
        metal::dextents<int, 2>(D, S),
        metal::array<int, 2>{1, k_rs});
    dtensor tV(
        const_cast<device T*>(v + size_t(kvh) * size_t(v_strides[1])),
        metal::dextents<int, 2>(D, S),
        metal::array<int, 2>{1, v_rs});
    dtensor tO(
        out + size_t(head) * size_t(D),
        metal::dextents<int, 2>(D, L),
        metal::array<int, 2>{1, o_rs});
#if INK_MPP_GATED
    const int g_rs = L > 1 ? int(gate_strides[1]) : o_rs;
    dtensor tG(
        const_cast<device T*>(gate + size_t(head) * size_t(D)),
        metal::dextents<int, 2>(D, L),
        metal::array<int, 2>{1, g_rs});
#else
    dtensor tG = tO;
#endif

    if (q0 + 16 <= L) {
        const device float* p_in_acc = nullptr;
        const device float* p_in_max = nullptr;
        const device float* p_in_sum = nullptr;
        if constexpr (PASS_MODE > 0) {
            p_in_acc = in_acc;
            p_in_max = in_max;
            p_in_sum = in_sum;
        }
        mtplx_flash_mpp_sg<T, HQ, WINDOW, R, DREL, bool(INK_MPP_GATED), PASS_MODE>(
            tQ.template slice<D, 16>(0, q0),
            tK,
            tV,
            tO.template slice<D, 16>(0, q0),
            tG.template slice<D, 16>(0, q0),
            row_scratch[sg],
            p_in_acc,
            out_acc,
            rel_h,
            size_t(rel_h_strides[1]),
            size_t(rel_h_strides[2]),
            rel_basis_t,
            sink,
            size_t(sink_strides[1]),
            size_t(sink_strides[2]),
            p_in_max,
            p_in_sum,
            out_max,
            out_sum,
            L,
            S,
            hist,
            q0,
            head,
            uint(SCALE),
            k_lo,
            k_hi_end);
    } else {
        const device float* p_in_acc = nullptr;
        const device float* p_in_max = nullptr;
        const device float* p_in_sum = nullptr;
        if constexpr (PASS_MODE > 0) {
            p_in_acc = in_acc;
            p_in_max = in_max;
            p_in_sum = in_sum;
        }
        mtplx_flash_mpp_sg<T, HQ, WINDOW, R, DREL, bool(INK_MPP_GATED), PASS_MODE>(
            tQ.slice(0, q0),
            tK,
            tV,
            tO.slice(0, q0),
            tG.slice(0, q0),
            row_scratch[sg],
            p_in_acc,
            out_acc,
            rel_h,
            size_t(rel_h_strides[1]),
            size_t(rel_h_strides[2]),
            rel_basis_t,
            sink,
            size_t(sink_strides[1]),
            size_t(sink_strides[2]),
            p_in_max,
            p_in_sum,
            out_max,
            out_sum,
            L,
            S,
            hist,
            q0,
            head,
            uint(SCALE),
            k_lo,
            k_hi_end);
    }

// END _SOURCE_MPP_PASS
