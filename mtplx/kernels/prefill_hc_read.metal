// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prefill_hc_read.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _MIX_SOURCE

    constexpr short TM = 2;
    constexpr short TK = 2;
    constexpr short SK = 32;
    constexpr int COLS = H / 16;

    const int cg = int(threadgroup_position_in_grid.x) * SGS + int(simdgroup_index_in_threadgroup);
    const int row0 = int(threadgroup_position_in_grid.y) * 32;
    const int total_rows = int(rows);
    if (cg >= COLS || row0 >= total_rows) {
        return;
    }
    const int c0 = cg * 16;
    const short live = short(min(32, total_rows - row0));
    const short frags = short((live + 15) / 16);
    const short2 coord = BaseNAXFrag::get_coord();

    // This lane's rows of the low-rank input (fixed for the whole kernel) and
    // its eight outputs: rows (y, y + 8) of each 16-row fragment, four columns.
    const device T* lane_rows[TM][2];
    bool lane_live[TM][2];
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            lane_live[i][r] = local < live;
            lane_rows[i][r] = small + size_t(row0 + (lane_live[i][r] ? int(local) : 0)) * KD + coord.x;
        }
    }
    T total[TM][8];

    for (short h0 = 0; h0 < HC; h0 += 2) {
        NAXTile<float, TM, 2> acc;
        acc.clear();

        // The up product of streams h0 and h0 + 1, as MLX's dense tensor-unit
        // product computes it: ascending 16-wide K fragments into float32.
        STEEL_PRAGMA_NO_UNROLL
        for (int k = 0; k < KD; k += SK) {
            NAXTile<T, 2, TK> b;
            volatile int keep_order;
            STEEL_PRAGMA_UNROLL
            for (short n = 0; n < 2; n++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < TK; j++) {
                    BaseNAXFrag::load(
                        b.frag_at(n, j),
                        up_weight + size_t(int(h0 + n) * H + c0) * KD + k,
                        int(KD),
                        Int<1>{},
                        short(0),
                        short(j * 16));
                }
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TM; i++) {
                if (i < frags) {
                    NAXTile<T, 1, TK> a;
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        thread auto& frag = a.frag_at(0, j);
                        STEEL_PRAGMA_UNROLL
                        for (short r = 0; r < 2; r++) {
                            const device T* src = lane_rows[i][r] + k + j * 16;
                            STEEL_PRAGMA_UNROLL
                            for (short c = 0; c < 4; c++) {
                                frag[r * 4 + c] = lane_live[i][r] ? src[c] : T(0);
                            }
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        BaseNAXFrag::mma(
                            acc.frag_at(i, 0),
                            acc.frag_at(i, 1),
                            a.frag_at(0, j),
                            metal::bool_constant<false>{},
                            b.frag_at(0, j),
                            b.frag_at(1, j),
                            metal::bool_constant<true>{});
                    }
                }
            }
            (void)keep_order;
        }

        // These two streams' terms of the mix, with the eager chain's
        // roundings: the up value rounded to T as the product's output is;
        // sigmoid by the table; gate * normed rounded to T; the streams
        // reduced the way MLX reduces a short column (each stream's term
        // starts from +0, then the terms are added in ascending stream order,
        // in T).
        // The gates first (a lookup per value), then the stream values they
        // multiply, four neighbouring columns at a time.
        T gates[2][TM][8];
        for (short n = 0; n < 2; n++) {
            for (short i = 0; i < TM; i++) {
                for (short e = 0; e < 8; e++) {
                    const T up = static_cast<T>(acc.frag_at(i, n)[e]);
                    gates[n][i][e] = sigmoid_table[as_type<ushort>(up)];
                }
            }
        }
        for (short i = 0; i < TM; i++) {
            for (short r = 0; r < 2; r++) {
                if (!lane_live[i][r]) {
                    continue;
                }
                const size_t row = size_t(row0 + i * 16 + coord.y + r * 8);
                for (short n = 0; n < 2; n++) {
                    const short h = h0 + n;
                    const device T* stream_row = normed + (row * HC + h) * H + size_t(c0 + coord.x);
                    for (short c = 0; c < 4; c++) {
                        const short e = r * 4 + c;
                        const T product = T(float(gates[n][i][e]) * float(stream_row[c]));
                        const T term = T(float(product) + 0.0f);
                        total[i][e] = h == 0 ? term : T(float(term) + float(total[i][e]));
                    }
                }
            }
        }
    }

    // The mean as a multiply by the reciprocal rounded to T, as mx.mean does.
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            if (!lane_live[i][r]) {
                continue;
            }
            const size_t row = size_t(row0 + i * 16 + coord.y + r * 8);
            for (short c = 0; c < 4; c++) {
                out[row * H + size_t(c0 + coord.x + c)] =
                    T(float(total[i][r * 4 + c]) * float(T(1.0f / float(HC))));
            }
        }
    }

// END _MIX_SOURCE

// MARK: - _DOWN_SOURCE

    constexpr short TM = 2;
    constexpr short TN = TNF;
    constexpr short TK = 2;
    constexpr short SK = 32;
    constexpr int KD = HC * H;
    constexpr int RT = 16 * TM;
    constexpr int SGD = ND / (16 * TN);
    constexpr int SGS = SGD + (NI > 0 ? 1 : 0);

    const int row0 = int(threadgroup_position_in_grid.y) * RT;
    const short live = short(clamp(int(rows) - row0, 0, RT));
    const short frags = short((live + 15) / 16);
    const int sg = int(simdgroup_index_in_threadgroup);
    const short2 coord = BaseNAXFrag::get_coord();

    // This lane's rows (fixed for the whole kernel) and where their inverse
    // RMS values are.  A lane past the tile's last row reads the tile's first
    // row instead: an output depends on its own row only, and that lane's
    // outputs are never stored.
    const device T* lane_rows[TM][2];
    bool lane_live[TM][2];
    const device float* lane_scale[TM][2];
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            lane_live[i][r] = local < live;
            const size_t row = size_t(row0 + (lane_live[i][r] ? int(local) : 0));
            lane_rows[i][r] = x + row * KD + coord.x;
            lane_scale[i][r] = scale + row * HC;
        }
    }

    // This simdgroup's output columns: weight rows of the down projection, or
    // the inject projection's NI rows followed by zeros.
    const bool inject_sg = NI > 0 && sg == SGD;
    const device T* b_rows = down_weight + size_t(min(sg, SGD - 1)) * (16 * TN) * KD;

    NAXTile<float, TM, TN> acc;
    acc.clear();
    NAXTile<float, TM, TN> parts;
    parts.clear();

    STEEL_PRAGMA_NO_UNROLL
    for (int k = 0; k < KD; k += SK) {
        if (frags > 0) {
            NAXTile<T, TN, TK> b;
            volatile int keep_order;
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < TK; j++) {
                if (inject_sg) {
                    // NI weight rows, then zeros (a row limit of 0 loads nothing)
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TN; n++) {
                        BaseNAXFrag::load_rows(
                            b.frag_at(n, j),
                            inject_weight + k,
                            int(KD),
                            Int<1>{},
                            short(n == 0 ? NI : 0),
                            short(0),
                            short(j * 16));
                    }
                } else {
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TN; n++) {
                        BaseNAXFrag::load(
                            b.frag_at(n, j), b_rows + size_t(n * 16) * KD + k, int(KD), Int<1>{}, short(0), short(j * 16));
                    }
                }
            }
            // A step of 32 K values lies in one stream.
            const int h = k / H;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TM; i++) {
                if (i < frags) {
                    NAXTile<T, 1, TK> a;
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        thread auto& frag = a.frag_at(0, j);
                        const device T* weight = w + k + j * 16 + coord.x;
                        STEEL_PRAGMA_UNROLL
                        for (short r = 0; r < 2; r++) {
                            const device T* src = lane_rows[i][r] + k + j * 16;
                            const float inverse = lane_scale[i][r][h];
                            STEEL_PRAGMA_UNROLL
                            for (short c = 0; c < 4; c++) {
                                const T normalized = T(float(src[c]) * inverse);
                                frag[r * 4 + c] = T(float(normalized) * float(weight[c]));
                            }
                        }
                    }
                    // Ascending 16-wide K fragments into float32: the order
                    // of MLX's dense tensor-unit product.
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TN; n += 2) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < TK; j++) {
                            BaseNAXFrag::mma(
                                acc.frag_at(i, n),
                                acc.frag_at(i, n + 1),
                                a.frag_at(0, j),
                                metal::bool_constant<false>{},
                                b.frag_at(n, j),
                                b.frag_at(n + 1, j),
                                metal::bool_constant<true>{});
                        }
                    }
                }
            }
            (void)keep_order;
        }

        if constexpr (PART > 0) {
            // MLX's split product: each K partition accumulated from zero,
            // the partitions then added in ascending order, from zero.
            if ((k + SK) % PART == 0 || k + SK == KD) {
                for (short i = 0; i < TM; i++) {
                    for (short n = 0; n < TN; n++) {
                        for (short e = 0; e < 8; e++) {
                            parts.frag_at(i, n)[e] = parts.frag_at(i, n)[e] + acc.frag_at(i, n)[e];
                        }
                    }
                }
                acc.clear();
            }
        }
    }

    // One rounding to T, as the product's own store makes.
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            if (local >= live) {
                continue;
            }
            const size_t row = size_t(row0 + int(local));
            for (short n = 0; n < TN; n++) {
                for (short c = 0; c < 4; c++) {
                    const short e = r * 4 + c;
                    float value = acc.frag_at(i, n)[e];
                    if constexpr (PART > 0) {
                        value = parts.frag_at(i, n)[e];
                    }
                    const int column = int(n) * 16 + int(coord.x) + int(c);
                    if (inject_sg) {
                        if (column < NI) {
                            inject_out[row * size_t(NI) + size_t(column)] = static_cast<T>(value);
                        }
                    } else {
                        down_out[row * size_t(ND) + size_t(sg * 16 * TN + column)] = static_cast<T>(value);
                    }
                }
            }
        }
    }

// END _DOWN_SOURCE

// MARK: - _REDUCE_BLOCK
    // The shipped normalize's reduction for this tile's rows and streams, in
    // its order: a lane's four squares added in turn, a 32-lane sum per 128
    // values, the twenty sums in lanes 0 to 19 of one last 32-lane sum.
    threadgroup float tg_scale[RT * HC];
    const int r_lane = int(thread_index_in_simdgroup);
    for (int p = sg; p < RT * HC; p += SGS) {
        const int r = p / HC;
        const int h = p % HC;
        const bool on = r < int(live);
        const size_t g_row = size_t(row0 + (on ? r : 0));
        float mine = 0;
        for (int c = 0; c < H / 128; c++) {
            float values[4], total = 0;
            for (uint i = 0; i < 4; ++i) {
                const size_t in_stream = size_t(c * 128 + r_lane * 4) + i;
                const size_t at = g_row * KD + size_t(h) * H + in_stream;
                @READ@
                total += values[i] * values[i];
            }
            total = simd_sum(total);
            if (r_lane == c) {
                mine = total;
            }
        }
        const float total = simd_sum(mine);
        const float inverse = metal::precise::rsqrt(total / float(H) + eps);
        if (r_lane == 0) {
            tg_scale[p] = inverse;
            @SCALE_OUT@
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* lane_scale[TM][2];

// END _REDUCE_BLOCK

// MARK: - _ONE_PASS_SMALL
    // The mix's low-rank input, with the eager chain's roundings: the product
    // rounded to T, divided by the stream count in T, times its sigmoid (MLX's
    // own functors) in T.  The inject columns go out as the product gives them.
    threadgroup T tg_small[RT * ND];
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            if (local >= live) {
                continue;
            }
            const size_t row = size_t(row0 + int(local));
            for (short n = 0; n < TN; n++) {
                for (short c = 0; c < 4; c++) {
                    const short e = r * 4 + c;
                    float value = acc.frag_at(i, n)[e];
                    if constexpr (PART > 0) {
                        value = parts.frag_at(i, n)[e];
                    }
                    const int column = int(n) * 16 + int(coord.x) + int(c);
                    if (inject_sg) {
                        if (column < NI) {
                            inject_out[row * size_t(NI) + size_t(column)] = static_cast<T>(value);
                        }
                    } else {
                        const T quarter = static_cast<T>(value) / T(HC);
                        tg_small[int(local) * ND + sg * 16 * TN + column] = Multiply()(quarter, Sigmoid()(quarter));
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int COLS = H / 16;
    for (int cg = sg; cg < COLS; cg += SGS) {
        const int c0 = cg * 16;

// END _ONE_PASS_SMALL
