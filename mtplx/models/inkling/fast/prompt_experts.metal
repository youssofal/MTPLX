// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_experts.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - SORT

    // Template constants: E experts, TOP pairs a row, BM rows a tile. P pairs from the input's shape.
    threadgroup atomic_int filled[E];
    threadgroup int first[E];
    const uint t = thread_position_in_threadgroup.x;
    const uint n = threads_per_threadgroup.x;
    const uint P = uint(experts_shape[0]);
    for (uint e = t; e < uint(E); e += n)
        atomic_store_explicit(&filled[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = t; p < P; p += n)
        atomic_fetch_add_explicit(&filled[experts[p]], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        int row = 0;
        int tile = 0;
        for (uint e = 0; e < uint(E); ++e) {
            const int size = atomic_load_explicit(&filled[e], memory_order_relaxed);
            starts[e] = row;
            tiles[e] = tile;
            first[e] = row;
            row += size;
            tile += (size + BM - 1) / BM;
        }
        starts[E] = row;
        tiles[E] = tile;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = t; e < uint(E); e += n)
        atomic_store_explicit(&filled[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = t; p < P; p += n) {
        const uint e = experts[p];
        const uint at = uint(first[e] + atomic_fetch_add_explicit(&filled[e], 1, memory_order_relaxed));
        order[at] = p;
        rows[at] = p / uint(TOP);
        sorted_experts[at] = e;
        inverse[p] = at;
    }

// END SORT

// MARK: - SORT_HIST

    // Template constants: E experts (E <= 256). P pairs from experts_shape[0].
    threadgroup atomic_uint hist[E];
    const uint t = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.x;
    const uint P = uint(experts_shape[0]);
    if (t < uint(E))
        atomic_store_explicit(&hist[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = b * 256u + t;
    if (p < P)
        atomic_fetch_add_explicit(&hist[experts[p]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < uint(E))
        block_counts[b * uint(E) + t] = int(atomic_load_explicit(&hist[t], memory_order_relaxed));

// END SORT_HIST

// MARK: - SORT_SCAN

    // Template constants: E experts (E <= 256), BM rows a tile. B blocks from block_counts_shape[0].
    const uint e = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint nsg = threads_per_threadgroup.x / 32u;
    const uint B = uint(block_counts_shape[0]);
    int running = 0;
    if (e < uint(E)) {
        for (uint b = 0u; b < B; ++b) {
            const uint at = b * uint(E) + e;
            const int c = block_counts[at];
            block_offsets[at] = running;
            running += c;
        }
    }
    const int my_count = (e < uint(E)) ? running : 0;
    const int my_tiles = (e < uint(E)) ? (my_count + BM - 1) / BM : 0;
    const int sg_c_pref = simd_prefix_exclusive_sum(my_count);
    const int sg_t_pref = simd_prefix_exclusive_sum(my_tiles);
    threadgroup int sg_c_tot[8];
    threadgroup int sg_t_tot[8];
    if (lane == 31u) {
        sg_c_tot[sg] = sg_c_pref + my_count;
        sg_t_tot[sg] = sg_t_pref + my_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const int c_val = lane < nsg ? sg_c_tot[lane] : 0;
        const int t_val = lane < nsg ? sg_t_tot[lane] : 0;
        const int c_base = simd_prefix_exclusive_sum(c_val);
        const int t_base = simd_prefix_exclusive_sum(t_val);
        if (lane < nsg) {
            sg_c_tot[lane] = c_base;
            sg_t_tot[lane] = t_base;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int start_e = sg_c_tot[sg] + sg_c_pref;
    const int tile_e = sg_t_tot[sg] + sg_t_pref;
    if (e < uint(E)) {
        starts[e] = start_e;
        tiles[e] = tile_e;
    }
    if (e == uint(E - 1)) {
        starts[E] = start_e + my_count;
        tiles[E] = tile_e + my_tiles;
    }

// END SORT_SCAN

// MARK: - SORT_SCATTER

    // Template constants: E experts (E <= 256), TOP pairs a row. P pairs from experts_shape[0].
    threadgroup atomic_uint cursor[E];
    const uint t = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.x;
    const uint P = uint(experts_shape[0]);
    if (t < uint(E))
        atomic_store_explicit(&cursor[t], uint(starts[t] + block_offsets[b * uint(E) + t]), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint p = b * 256u + t;
    if (p < P) {
        const uint e = experts[p];
        const uint at = atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        order[at] = p;
        rows[at] = p / uint(TOP);
        sorted_experts[at] = e;
        inverse[p] = at;
    }

// END SORT_SCATTER

// MARK: - DECODE

constant float mtplx_e2m1_table[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
// A 4-bit E2M1 code (sign, two exponent bits, one mantissa bit), branchless table lookup.
inline float mtplx_e2m1(uint code) {
    return mtplx_e2m1_table[code & 0xFu];
}
// An 8-bit E4M3 code (sign, four exponent bits biased by 7, three mantissa bits), decoded as MLX decodes it:
// no infinity and no NaN (0x7F is 480, 0x80 is -0). Branchless half-precision bit unpack x 256.0f
// (verified bit-exact across all 256 byte values, including subnormals).
inline float mtplx_e4m3(uint code) {
    return float(as_type<half>(ushort(((code & 0x7Fu) << 7) | ((code & 0x80u) << 8)))) * 256.0f;
}
// An 8-bit E8M0 scale, decoded as MLX decodes it: 2^(code - 127), code 0 the float32 2^-127, 0xFF infinity.
inline float mtplx_e8m0(uint code) {
    return code == 0u ? as_type<float>(0x00400000u) : as_type<float>(code << 23);
}

// Thirty-two consecutive weights of one output column, decoded from their codes and group scales into `to`
// (each decoded weight is exact in W: at most 6 significant bits).
template <typename W, bool NV>
inline void mtplx_decode_run(const device uint8_t* codes, const device uint8_t* scales, threadgroup W* to) {
    if (NV) {
        // 16 bytes of codes, two nibbles a byte (the low one first), a scale per 16 weights
        const uint4 word = *(const device uint4*)codes;
        const float first = mtplx_e4m3(scales[0]);
        const float second = mtplx_e4m3(scales[1]);
        for (short e = 0; e < 32; ++e) {
            const uint lane_word = e < 8 ? word.x : e < 16 ? word.y : e < 24 ? word.z : word.w;
            const uint nib = (lane_word >> ((e & 7) * 4)) & 0xFu;
            to[e] = W((e < 16 ? first : second) * mtplx_e2m1(nib));
        }
    } else {
        // 32 bytes of codes, one scale for all of them
        const float scale = mtplx_e8m0(scales[0]);
        const device uint* words = (const device uint*)codes;
        for (short e = 0; e < 32; ++e)
            to[e] = W(scale * mtplx_e4m3((words[e >> 2] >> ((e & 3) * 8)) & 0xFFu));
    }
}

// END DECODE

// MARK: - PRODUCT

    // T: the input rows' type; W: the decoded weights' type; FP4; K: the reduction; N: output columns;
    // E: experts; PROMPT_ROWMAP: the input rows are read through `rowmap`. Writes float32 sums in
    // sorted-row order. A threadgroup is 4 simdgroups over a 64 x 64 output block (2 x 2 of 32 x 32);
    // the reduction runs 64 deep a block, 32 deep a multiply (two 16-deep fragments), ascending.
    enum : short { BLOCK = 64, DEEP = 64, PART = 32, FRAGS = 2, STRIDE = DEEP + 16 / short(sizeof(W)) };
    threadgroup W decoded[BLOCK * STRIDE];

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {                                // the expert whose run holds this tile
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BLOCK;
    const int live = min(int(BLOCK), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BLOCK;
    const ushort group_id = ushort(simdgroup_index_in_threadgroup);
    const short own_row = PART * short(group_id >> 1);
    const short own_col = PART * short(group_id & 1);
    const bool busy = live > own_row;

    // The four input rows this lane feeds to every multiply (two of each 16-row fragment), fixed for the
    // whole reduction; a row past the run feeds zeros.
    const short2 place = BaseNAXFrag::get_coord();
    const device T* feed[4];
    bool real[4];
    for (short q = 0; q < 4; ++q) {
        const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
        real[q] = r < live;
#if PROMPT_ROWMAP
        const uint input_row = rowmap[first_row + (real[q] ? int(r) : 0)];
#else
        const uint input_row = uint(first_row + (real[q] ? int(r) : 0));
#endif
        feed[q] = x + size_t(input_row) * K + place.x;
    }

    // The weights this thread decodes: one column of the block, 32 of every 64 deep.
    const uint me = thread_position_in_threadgroup.x;
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + (me >> 1);
    const int code_bytes = FP4 ? K / 2 : K;
    const int run_codes = FP4 ? 16 : 32;
    const int run_scales = FP4 ? 2 : 1;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * code_bytes + (me & 1u) * run_codes;
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32)) + (me & 1u) * run_scales;
    threadgroup W* my_run = decoded + (me >> 1) * STRIDE + (me & 1u) * 32;

    using SumTile = NAXTile<float, FRAGS, FRAGS>;
    using RowTile = NAXTile<T, FRAGS, FRAGS>;
    using WeightTile = NAXTile<W, FRAGS, FRAGS>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    SumTile total;
    total.clear();
    for (int depth = 0; depth < K; depth += DEEP) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mtplx_decode_run<W, bool(FP4)>(my_codes, my_scales, my_run);
        my_codes += 2 * run_codes;
        my_scales += 2 * run_scales;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!busy)
            continue;
        for (short part = 0; part < DEEP; part += PART) {
            // the simdgroup's 32 output columns, this part's 32 deep, as stored (column-major rows)
            WeightTile weights_in;
            weights_in.template load<W, STRIDE, 1>(decoded + own_col * STRIDE + part);
            // fragment (r, d): this lane's two rows of row fragment r, four values from column
            // 16 d + place.x of this part
            RowTile rows_in;
            for (short f = 0; f < FRAGS * FRAGS; ++f) {
                thread auto& frag = rows_in.frag_at(f >> 1, f & 1);
                const int column = depth + part + (f & 1) * 16;
                for (short e = 0; e < 8; ++e) {
                    const short q = (f >> 1) * 2 + (e >> 2);
                    frag[e] = real[q] ? feed[q][column + (e & 3)] : T(0);
                }
            }
            tile_matmad_nax(total, rows_in, as_stored, weights_in, transposed);
        }
    }
    if (busy) {
        for (short f = 0; f < FRAGS * FRAGS; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }

// END PRODUCT

// MARK: - PRODUCT_WIDE

#ifndef STAGE_X
#define STAGE_X 1
#endif
    enum : short { BMW = 32 * SGM, BNW = 32 * SGN, DEEPW = 32,
                   STRIDEW = DEEPW + 16 / short(sizeof(W)),
                   STRIDEX = DEEPW + 16 / short(sizeof(T)),
                   PER = 32 / SGM };   // weights a thread decodes a step: one column's PER consecutive weights
#if STAGE_X
    threadgroup MtplxWideStage<W, T, BNW, STRIDEW, BMW, STRIDEX> stage;
#else
    threadgroup W decoded[2][BNW * STRIDEW];
#endif

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {                                // the expert whose run holds this tile
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BMW;
    const int live = min(int(BMW), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BNW;
    const ushort group_id = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 32 * short(group_id / SGN);
    const short own_col = 32 * short(group_id % SGN);
    const bool busy = live > own_row;

    // The weights this thread decodes each step: column `me / SGM` of the block, PER deep from `(me % SGM) PER`.
    const uint me = thread_position_in_threadgroup.x;
    const uint my_col = me / uint(SGM);
    const uint my_part = me % uint(SGM);
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + my_col;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (FP4 ? K / 2 : K)
                                     + my_part * (FP4 ? PER / 2 : PER);
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32));

    using SumTile = NAXTile<float, 2, 2>;
    using RowTile = NAXTile<T, 2, 2>;
    using WeightTile = NAXTile<W, 2, 2>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    SumTile total;
    total.clear();
    constexpr int steps = K / DEEPW;
#if STAGE_X
    threadgroup W* my_run = stage.w + my_col * STRIDEW + my_part * PER;
    constexpr bool fast_x_stage = (DEEPW % SGN) == 0 && ((DEEPW / SGN) % 4) == 0;
    constexpr short XPER = fast_x_stage ? (DEEPW / SGN) : 4;
    const uint my_xr = fast_x_stage ? (me / uint(SGN)) : 0u;
    const uint my_xc = fast_x_stage ? ((me % uint(SGN)) * uint(XPER)) : 0u;
    const bool my_x_live = fast_x_stage && (int(my_xr) < live);
#if PROMPT_ROWMAP
    const uint my_x_row = my_x_live ? rowmap[first_row + int(my_xr)] : 0u;
#else
    const uint my_x_row = my_x_live ? uint(first_row + int(my_xr)) : 0u;
#endif
    const device T* my_x = x + size_t(my_x_row) * K + my_xc;
    threadgroup T* my_x_dst = stage.x + my_xr * STRIDEX + my_xc;

    for (int step = 0; step < steps; ++step) {
        const MtplxPackedPart<bool(FP4), PER> w_part = mtplx_load_part<bool(FP4), PER>(
            my_codes + step * (FP4 ? DEEPW / 2 : DEEPW),
            my_scales[(step * DEEPW + int(my_part) * PER) / (FP4 ? 16 : 32)]);
        if constexpr (fast_x_stage) {
            constexpr short XBYTES = XPER * short(sizeof(T));
            if constexpr ((XBYTES % 16) == 0) {
                constexpr short XV = XBYTES / 16;
                threadgroup uint4* xdst = reinterpret_cast<threadgroup uint4*>(my_x_dst);
                if (my_x_live) {
                    const device uint4* xsrc = reinterpret_cast<const device uint4*>(my_x + step * DEEPW);
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = xsrc[i];
                } else {
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = uint4(0);
                }
            } else {
                constexpr short XV = XPER / 4;
                threadgroup vec<T, 4>* xdst = reinterpret_cast<threadgroup vec<T, 4>*>(my_x_dst);
                if (my_x_live) {
                    const device vec<T, 4>* xsrc = reinterpret_cast<const device vec<T, 4>*>(my_x + step * DEEPW);
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = xsrc[i];
                } else {
                    for (short i = 0; i < XV; ++i)
                        xdst[i] = vec<T, 4>(0);
                }
            }
        } else {
            constexpr uint NT = uint(32 * SGM * SGN);
            for (uint idx = me; idx < uint(BMW * (DEEPW / 4)); idx += NT) {
                const uint xr = idx >> 3;
                const uint xc = (idx & 7u) * 4u;
                threadgroup vec<T, 4>* xdst = reinterpret_cast<threadgroup vec<T, 4>*>(stage.x + xr * STRIDEX + xc);
                if (int(xr) < live) {
#if PROMPT_ROWMAP
                    const uint x_row = rowmap[first_row + int(xr)];
#else
                    const uint x_row = uint(first_row + int(xr));
#endif
                    *xdst = *reinterpret_cast<const device vec<T, 4>*>(x + size_t(x_row) * K + step * DEEPW + xc);
                } else {
                    *xdst = vec<T, 4>(0);
                }
            }
        }
        mtplx_unpack_part<W, bool(FP4), PER>(w_part, my_run);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (busy) {
            WeightTile weights_in;
            weights_in.template load<W, STRIDEW, 1>(stage.w + own_col * STRIDEW);
            RowTile rows_in;
            rows_in.template load<T, STRIDEX, 1>(stage.x + own_row * STRIDEX);
            tile_matmad_nax(total, rows_in, as_stored, weights_in, transposed);
        }
        if (step + 1 < steps)
            threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#else
    const short2 load_place = BaseNAXFrag::get_coord();
    const device T* feed[4];
    bool real[4];
    for (short q = 0; q < 4; ++q) {
        const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + load_place.y;
        real[q] = r < live;
#if PROMPT_ROWMAP
        const uint input_row = rowmap[first_row + (real[q] ? int(r) : 0)];
#else
        const uint input_row = uint(first_row + (real[q] ? int(r) : 0));
#endif
        feed[q] = x + size_t(input_row) * K + load_place.x;
    }
    threadgroup W* my_run[2] = {decoded[0] + my_col * STRIDEW + my_part * PER,
                                decoded[1] + my_col * STRIDEW + my_part * PER};
    typedef vec<T, 4> four_t;      // four consecutive values of one input row, one load
    mtplx_unpack_part<W, bool(FP4), PER>(
        mtplx_load_part<bool(FP4), PER>(my_codes, my_scales[(my_part * PER) / (FP4 ? 16 : 32)]),
        my_run[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 0; step < steps; ++step) {
        if (busy) {
            WeightTile weights_in;
            weights_in.template load<W, STRIDEW, 1>(decoded[step & 1] + own_col * STRIDEW);
            RowTile rows_in;
            const int column = step * DEEPW;
            for (short f = 0; f < 4; ++f) {
                thread auto& frag = rows_in.frag_at(f >> 1, f & 1);
                for (short pair_row = 0; pair_row < 2; ++pair_row) {
                    const short q = (f >> 1) * 2 + pair_row;
                    const four_t v = real[q] ? reinterpret_cast<const device four_t*>(feed[q] + column + (f & 1) * 16)[0]
                                             : four_t(0);
                    for (short e = 0; e < 4; ++e)
                        frag[pair_row * 4 + e] = v[e];
                }
            }
            tile_matmad_nax(total, rows_in, as_stored, weights_in, transposed);
        }
        if (step + 1 < steps) {
            const int next = (step + 1) * DEEPW;
            mtplx_unpack_part<W, bool(FP4), PER>(
                mtplx_load_part<bool(FP4), PER>(
                    my_codes + (FP4 ? next / 2 : next),
                    my_scales[(next + int(my_part) * PER) / (FP4 ? 16 : 32)]),
                my_run[(step + 1) & 1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }

// END PRODUCT_WIDE

// MARK: - DECODE_PART

template <typename W, typename T, short BNW, short STRIDEW, short BMW, short STRIDEX>
struct alignas(16) MtplxWideStage {
    alignas(16) W w[BNW * STRIDEW];
    alignas(16) T x[BMW * STRIDEX];
};

// PER consecutive weights of one output column, inside one scale group, split into a non-blocking
// vectorized device load (mtplx_load_part) and register-direct branchless half2 unpack + vec4
// threadgroup store (mtplx_unpack_part) so DRAM weight fetches overlap NAX MMA latency.
// Both NVFP4 (half2 nibble unpack x 16384) and MXFP8 (half2 byte unpack x 256, overflow-safe for
// scale >= 247) are bit-exact across all 256 x 16 / 256 x 256 (scale, code) pairs.
template <bool NV, short PER>
struct MtplxPackedPart {
    uint words[NV ? (PER / 8) : (PER / 4)];
    uint8_t scale;
};

template <bool NV, short PER>
inline MtplxPackedPart<NV, PER> mtplx_load_part(const device uint8_t* codes, uint8_t scale_code) {
    MtplxPackedPart<NV, PER> p;
    constexpr short NW = NV ? (PER / 8) : (PER / 4);
    if constexpr (NW == 4) {
        const uint4 v = *reinterpret_cast<const device uint4*>(codes);
        p.words[0] = v.x; p.words[1] = v.y; p.words[2] = v.z; p.words[3] = v.w;
    } else if constexpr (NW == 2) {
        const uint2 v = *reinterpret_cast<const device uint2*>(codes);
        p.words[0] = v.x; p.words[1] = v.y;
    } else {
        const device uint* ptr = reinterpret_cast<const device uint*>(codes);
        for (short b = 0; b < NW; ++b)
            p.words[b] = ptr[b];
    }
    p.scale = scale_code;
    return p;
}

template <typename W, bool NV, short PER>
inline void mtplx_unpack_part(const thread MtplxPackedPart<NV, PER>& part, threadgroup W* to) {
    if constexpr (NV) {
        const float scale_16k = mtplx_e4m3(part.scale) * 16384.0f;
        for (short b = 0; b < PER / 8; ++b) {
            const uint word = part.words[b];
            const float2 f04 = float2(as_type<half2>(((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12))) * scale_16k;
            const float2 f15 = float2(as_type<half2>(((word & 0x00700070u) << 5) | ((word & 0x00800080u) << 8))) * scale_16k;
            const float2 f26 = float2(as_type<half2>(((word & 0x07000700u) << 1) | ((word & 0x08000800u) << 4))) * scale_16k;
            const float2 f37 = float2(as_type<half2>(((word & 0x70007000u) >> 3) | (word & 0x80008000u))) * scale_16k;
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 0) = vec<W, 4>(W(f04.x), W(f15.x), W(f26.x), W(f37.x));
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 4) = vec<W, 4>(W(f04.y), W(f15.y), W(f26.y), W(f37.y));
        }
    } else {
        if (part.scale < 247u) {
            const float scale_256 = mtplx_e8m0(part.scale) * 256.0f;
            for (short b = 0; b < PER / 4; ++b) {
                const uint word = part.words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * scale_256;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * scale_256;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(f02.x), W(f13.x), W(f02.y), W(f13.y));
            }
        } else {
            const float scale = mtplx_e8m0(part.scale);
            for (short b = 0; b < PER / 4; ++b) {
                const uint word = part.words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * 256.0f;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * 256.0f;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(scale * f02.x), W(scale * f13.x), W(scale * f02.y), W(scale * f13.y));
            }
        }
    }
}

template <typename W, bool NV, short PER>
inline void mtplx_decode_part(const device uint8_t* codes, uint8_t scale_code, threadgroup W* to) {
    mtplx_unpack_part<W, NV, PER>(mtplx_load_part<NV, PER>(codes, scale_code), to);
}

// END DECODE_PART

// MARK: - PRODUCT_SIMD

    enum : short { BMS = 32, BNS = 64, BKS = 32, STRIDE_S = 36 };
    threadgroup float xs[BMS * STRIDE_S];
    threadgroup float ws[BNS * STRIDE_S];
    threadgroup float2 nvfp4_lut[FP4 ? 256 : 1];

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BMS;
    const int live = min(int(BMS), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BNS;
    const uint me = thread_position_in_threadgroup.x;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 16 * short(sg >> 1);
    const short own_col = 32 * short(sg & 1);

    if (FP4) {
        for (uint b_ = me; b_ < 256u; b_ += 128u)
            nvfp4_lut[b_] = float2(mtplx_e2m1(b_ & 0xFu), mtplx_e2m1(b_ >> 4));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint xr = me >> 2;
    const uint xc = (me & 3u) * 8u;
    const bool x_live = int(xr) < live;
#if PROMPT_ROWMAP
    const uint x_row = x_live ? rowmap[first_row + int(xr)] : 0u;
#else
    const uint x_row = x_live ? uint(first_row + int(xr)) : 0u;
#endif
    const device T* my_x = x + size_t(x_row) * K + xc;

    const uint wc = me >> 1;
    const uint half_k = me & 1u;
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + wc;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (FP4 ? K / 2 : K)
                                     + half_k * (FP4 ? 8 : 16);
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32));
    threadgroup float* my_w = ws + wc * STRIDE_S + half_k * 16;

    simdgroup_float8x8 acc[2][4];
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            acc[m][n] = simdgroup_float8x8(0.0f);

    constexpr int steps = K / BKS;
    for (int step = 0; step < steps; ++step) {
        const int depth = step * BKS;
        threadgroup float* xdst = xs + xr * STRIDE_S + xc;
        if (x_live) {
            for (short i = 0; i < 8; ++i)
                xdst[i] = static_cast<float>(my_x[depth + i]);
        } else {
            for (short i = 0; i < 8; ++i)
                xdst[i] = 0.0f;
        }
        if (FP4) {
            const float sc = mtplx_e4m3(my_scales[step * 2 + int(half_k)]);
            const device uint8_t* ptr = my_codes + step * 16;
            for (short j = 0; j < 8; ++j) {
                const float2 pair = nvfp4_lut[ptr[j]];
                my_w[2 * j + 0] = sc * pair.x;
                my_w[2 * j + 1] = sc * pair.y;
            }
        } else {
            const float sc = mtplx_e8m0(my_scales[step]);
            const device uint8_t* ptr = my_codes + step * 32;
            for (short j = 0; j < 16; ++j)
                my_w[j] = sc * mtplx_e4m3(ptr[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short kk = 0; kk < BKS; kk += 8) {
            simdgroup_float8x8 a[2], b[4];
            for (short m = 0; m < 2; ++m)
                simdgroup_load(a[m], xs + (own_row + m * 8) * STRIDE_S + kk, STRIDE_S, ulong2(0, 0), false);
            for (short n = 0; n < 4; ++n)
                simdgroup_load(b[n], ws + (own_col + n * 8) * STRIDE_S + kk, STRIDE_S, ulong2(0, 0), true);
            for (short m = 0; m < 2; ++m)
                for (short n = 0; n < 4; ++n)
                    simdgroup_multiply_accumulate(acc[m][n], a[m], b[n], acc[m][n]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reuse ws (64 * 36 = 2,304 floats >= 32 * 64 = 2,048 floats) to stage coalesced output stores.
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            simdgroup_store(acc[m][n], ws + (own_row + m * 8) * BNS + (own_col + n * 8), BNS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = me; idx < uint(live) * uint(BNS); idx += 128u) {
        const int r = int(idx >> 6);
        const int c = int(idx & 63u);
        const size_t at = size_t(first_row + r) * N + size_t(first_col + c);
        const float val = ws[idx];
#if SIMD_ROUNDED
#if ROUNDED_SCALED
#if PROMPT_ROWMAP
        const float scale = outer[rowmap[first_row + r]] * expert_outer[expert];
#else
        const float scale = outer[first_row + r] * expert_outer[expert];
#endif
        y[at] = static_cast<O>(val * scale);
#else
        y[at] = static_cast<O>(val);
#endif
#else
        y[at] = val;
#endif
    }

// END PRODUCT_SIMD

// MARK: - PRODUCT_SIMD_HALF_STAGE

    enum : short { BMS = 32, BNS = 64, BKS = 32, STRIDE_H = 40 };
    threadgroup union {
        struct {
            half xs[BMS * STRIDE_H];
            half ws[BNS * STRIDE_H];
        } stage;
        float out_stage[BMS * BNS];
        uint4 _align16;
    } tg;

    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tiles[E])
        return;
    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BMS;
    const int live = min(int(BMS), starts[expert + 1] - first_row);
    const int first_col = int(threadgroup_position_in_grid.x) * BNS;
    const uint me = thread_position_in_threadgroup.x;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 16 * short(sg >> 1);
    const short own_col = 32 * short(sg & 1);

    const uint xr = me >> 2;
    const uint xc = (me & 3u) * 8u;
    const bool x_live = int(xr) < live;
#if PROMPT_ROWMAP
    const uint x_row = x_live ? rowmap[first_row + int(xr)] : 0u;
#else
    const uint x_row = x_live ? uint(first_row + int(xr)) : 0u;
#endif
    const device uint4* a_src = reinterpret_cast<const device uint4*>(x + size_t(x_row) * size_t(K) + xc);
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(tg.stage.xs + xr * STRIDE_H + xc);

    const uint wc = me >> 1;
    const uint half_k = me & 1u;
    const size_t weight_row = size_t(expert) * size_t(N) + size_t(first_col) + wc;
    const device uint2* w_src = reinterpret_cast<const device uint2*>(
        (const device uint8_t*)w + weight_row * size_t(K / 2) + half_k * 8u);
    const device uint8_t* s_src = s + weight_row * size_t(K / 16) + half_k;
    threadgroup half4* b_dst = reinterpret_cast<threadgroup half4*>(tg.stage.ws + wc * STRIDE_H + half_k * 16u);

    simdgroup_float8x8 acc[2][4];
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            acc[m][n] = simdgroup_float8x8(0.0f);

    constexpr int steps = K / BKS;
    for (int step = 0; step < steps; ++step) {
        const uint4 av = x_live ? a_src[step * 4] : uint4(0u);
        const uint2 words = w_src[step * 2];
        const float sc = mtplx_e4m3(s_src[step * 2]);
        const half4 b0(half(mtplx_e2m1(words.x) * sc),
                       half(mtplx_e2m1(words.x >> 4) * sc),
                       half(mtplx_e2m1(words.x >> 8) * sc),
                       half(mtplx_e2m1(words.x >> 12) * sc));
        const half4 b1(half(mtplx_e2m1(words.x >> 16) * sc),
                       half(mtplx_e2m1(words.x >> 20) * sc),
                       half(mtplx_e2m1(words.x >> 24) * sc),
                       half(mtplx_e2m1(words.x >> 28) * sc));
        const half4 b2(half(mtplx_e2m1(words.y) * sc),
                       half(mtplx_e2m1(words.y >> 4) * sc),
                       half(mtplx_e2m1(words.y >> 8) * sc),
                       half(mtplx_e2m1(words.y >> 12) * sc));
        const half4 b3(half(mtplx_e2m1(words.y >> 16) * sc),
                       half(mtplx_e2m1(words.y >> 20) * sc),
                       half(mtplx_e2m1(words.y >> 24) * sc),
                       half(mtplx_e2m1(words.y >> 28) * sc));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *a_dst = av;
        b_dst[0] = b0;
        b_dst[1] = b1;
        b_dst[2] = b2;
        b_dst[3] = b3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short kk = 0; kk < BKS; kk += 8) {
            simdgroup_half8x8 ah[2], bh[4];
            for (short m = 0; m < 2; ++m)
                simdgroup_load(ah[m], tg.stage.xs + (own_row + m * 8) * STRIDE_H + kk, STRIDE_H, ulong2(0, 0), false);
            for (short n = 0; n < 4; ++n)
                simdgroup_load(bh[n], tg.stage.ws + (own_col + n * 8) * STRIDE_H + kk, STRIDE_H, ulong2(0, 0), true);
#if SIMD_HALF_MMA
            for (short m = 0; m < 2; ++m)
                for (short n = 0; n < 4; ++n)
                    simdgroup_multiply_accumulate(acc[m][n], ah[m], bh[n], acc[m][n]);
#else
            simdgroup_float8x8 af[2], bf[4];
            for (short m = 0; m < 2; ++m) {
                af[m].thread_elements()[0] = float(ah[m].thread_elements()[0]);
                af[m].thread_elements()[1] = float(ah[m].thread_elements()[1]);
            }
            for (short n = 0; n < 4; ++n) {
                bf[n].thread_elements()[0] = float(bh[n].thread_elements()[0]);
                bf[n].thread_elements()[1] = float(bh[n].thread_elements()[1]);
            }
            for (short m = 0; m < 2; ++m)
                for (short n = 0; n < 4; ++n)
                    simdgroup_multiply_accumulate(acc[m][n], af[m], bf[n], acc[m][n]);
#endif
        }
    }

    // Barrier before reusing the unioned threadgroup buffer for coalesced output stores.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short m = 0; m < 2; ++m)
        for (short n = 0; n < 4; ++n)
            simdgroup_store(acc[m][n], tg.out_stage + (own_row + m * 8) * BNS + (own_col + n * 8), BNS);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = me; idx < uint(live) * uint(BNS); idx += 128u) {
        const int r = int(idx >> 6);
        const int c = int(idx & 63u);
        const size_t at = size_t(first_row + r) * size_t(N) + size_t(first_col + c);
        const float val = tg.out_stage[idx];
#if SIMD_ROUNDED
#if ROUNDED_SCALED
#if PROMPT_ROWMAP
        const float scale = outer[rowmap[first_row + r]] * expert_outer[expert];
#else
        const float scale = outer[first_row + r] * expert_outer[expert];
#endif
        y[at] = static_cast<O>(val * scale);
#else
        y[at] = static_cast<O>(val);
#endif
#else
        y[at] = val;
#endif
    }

// END PRODUCT_SIMD_HALF_STAGE

// MARK: - _STORE_ROUNDED
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
#if ROUNDED_SCALED
#if PROMPT_ROWMAP
                    const float scale = outer[rowmap[first_row + r]] * expert_outer[expert];
#else
                    const float scale = outer[first_row + r] * expert_outer[expert];
#endif
                    *(device vec<O, 4>*)(y + at) = vec<O, 4>(
                        static_cast<O>(frag[pair_row * 4 + 0] * scale),
                        static_cast<O>(frag[pair_row * 4 + 1] * scale),
                        static_cast<O>(frag[pair_row * 4 + 2] * scale),
                        static_cast<O>(frag[pair_row * 4 + 3] * scale));
#else
                    *(device vec<O, 4>*)(y + at) = vec<O, 4>(
                        static_cast<O>(frag[pair_row * 4 + 0]),
                        static_cast<O>(frag[pair_row * 4 + 1]),
                        static_cast<O>(frag[pair_row * 4 + 2]),
                        static_cast<O>(frag[pair_row * 4 + 3]));
#endif
                }
// END _STORE_ROUNDED

// MARK: - DECODE_AFFINE

// PER consecutive weights of one output column inside one 64-weight group: 4-bit codes (eight a 32-bit word,
// the lowest first) times the group's scale plus its bias, in float32, rounded to W.
template <typename W, short PER>
inline void mtplx_decode_affine(const device uint8_t* codes, float scale, float bias, threadgroup W* to) {
    const device uint* words = (const device uint*)codes;
    for (short b = 0; b < PER / 8; ++b) {
        const uint word = words[b];
        for (short e = 0; e < 8; ++e)
            to[b * 8 + e] = W(scale * float((word >> (4 * e)) & 0xFu) + bias);
    }
}

// END DECODE_AFFINE

// MARK: - SWIGLU_EPILOGUE_HEADER

inline float mtplx_fused_e4m3(float x) {
    float a = min(abs(x), 448.0f);
    float unit = ldexp(1.0f, max(-9, ilogb(max(a, 0.015625f)) - 3));
    return copysign(rint(a / unit) * unit, x);
}
template <typename O>
inline O mtplx_capped_swiglu(float gate_raw, float up_raw) {
    O gq = static_cast<O>(gate_raw);
    O uq = static_cast<O>(up_raw);
    float gate = float(gq);
    float up = float(uq);
    float gcap = static_cast<float>(GATE_CAP);
    float ucap = static_cast<float>(UP_CAP);
    float t1 = gate / gcap;
    float t2 = metal::precise::tanh(t1);
    float t3 = gcap * t2;
    float sig_y = 1.0f / (1.0f + metal::exp(metal::abs(gate)));
    float t4 = (gate < 0.0f) ? sig_y : 1.0f - sig_y;
    float t5 = t3 * t4;
    float t6 = up / ucap;
    float t7 = metal::precise::tanh(t6);
    float t8 = ucap * t7;
    float t9 = t5 * t8;
    return static_cast<O>(t9);
}

// END SWIGLU_EPILOGUE_HEADER

// MARK: - _WIDE_EPILOGUE
    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }
// END _WIDE_EPILOGUE

// MARK: - _WIDE_EPILOGUE_SWIGLU_NVFP4
    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        const float exp_scale = expert_outer[expert];
        float row_scale[4];
        for (short q = 0; q < 4; ++q) {
            const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
            if (r < live) {
#if PROMPT_ROWMAP
                const uint input_row = rowmap[first_row + int(r)];
#else
                const uint input_row = uint(first_row + int(r));
#endif
                row_scale[q] = outer[input_row] * exp_scale;
            } else {
                row_scale[q] = 0.0f;
            }
        }
        const size_t half_n = size_t(N / 2);
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const size_t col_j = size_t((first_col + own_col + (f & 1) * 16 + place.x) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r >= live)
                    continue;
                const short q = (f >> 1) * 2 + pair_row;
                const float sc = row_scale[q];
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0] * sc, frag[pair_row * 4 + 1] * sc);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2] * sc, frag[pair_row * 4 + 3] * sc);
                const size_t at = size_t(first_row + r) * half_n + col_j;
                *(device vec<O, 2>*)(y + at) = vec<O, 2>(m0, m1);
            }
        }
    }
// END _WIDE_EPILOGUE_SWIGLU_NVFP4

// MARK: - _WIDE_EPILOGUE_SWIGLU_MXFP8
    static_assert((BNW % 64) == 0, "MXFP8 fused SwiGLU requires even SGN (BNW multiple of 64)");
#if STAGE_X
    static_assert(sizeof(O) * BMW * (BNW / 2) <= sizeof(stage),
                  "MXFP8 fused SwiGLU staging exceeds stage threadgroup scratch");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup O* h_stage = reinterpret_cast<threadgroup O*>(&stage);
#else
    static_assert(sizeof(O) * BMW * (BNW / 2) <= sizeof(decoded),
                  "MXFP8 fused SwiGLU staging exceeds decoded threadgroup scratch");
    threadgroup O* h_stage = reinterpret_cast<threadgroup O*>(&decoded[0][0]);
#endif
    constexpr uint half_bnw = uint(BNW / 2);
    if (busy) {
        const short2 place = BaseNAXFrag::get_coord();
        for (short f = 0; f < 4; ++f) {
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const uint local_j = uint((own_col + (f & 1) * 16 + place.x) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r_s = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r_s >= live)
                    continue;
                const uint r = uint(r_s);
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0], frag[pair_row * 4 + 1]);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                *reinterpret_cast<threadgroup vec<O, 2>*>(h_stage + r * half_bnw + local_j) = vec<O, 2>(m0, m1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const uint blocks_per_row = uint(BNW / 64);
    const uint total_blocks = uint(live) * blocks_per_row;
    const uint total_sgs = uint(SGM * SGN);
    const size_t half_n = size_t(N / 2);
    const size_t base_col = size_t(first_col / 2);
    for (uint blk = uint(group_id); blk < total_blocks; blk += total_sgs) {
        const uint r = blk / blocks_per_row;
        const uint b = blk % blocks_per_row;
        const uint local_c = b * 32u + lane;
        const float hv = float(h_stage[r * half_bnw + local_c]);
        const float top = simd_max(abs(hv));
        const float scale = top > 0.0f ? exp2(ceil(log2(top / 448.0f))) : 1.0f;
        const float qv = mtplx_fused_e4m3(hv / scale) * scale;
        y[size_t(first_row + int(r)) * half_n + base_col + size_t(local_c)] = static_cast<M_OUT>(qv);
    }
// END _WIDE_EPILOGUE_SWIGLU_MXFP8

// MARK: - DECODE_RUN32

// Thirty-two consecutive weights of one output column, split into a non-blocking vectorized
// device load (mtplx_load_run32) issued BEFORE NAX MMA and branchless half2 unpack + vec4 TG
// stores (mtplx_unpack_run32) issued AFTER MMA so DRAM weight latency overlaps tensor compute.
template <bool NV>
struct MtplxPackedRun32;

template <>
struct MtplxPackedRun32<true> {
    uint4 codes;
    uint8_t s0;
    uint8_t s1;
};

template <>
struct MtplxPackedRun32<false> {
    uint4 codes0;
    uint4 codes1;
    uint8_t s0;
};

template <bool NV>
inline MtplxPackedRun32<NV> mtplx_load_run32(const device uint8_t* codes, const device uint8_t* scales) {
    MtplxPackedRun32<NV> p;
    if constexpr (NV) {
        p.codes = *reinterpret_cast<const device uint4*>(codes);
        p.s0 = scales[0];
        p.s1 = scales[1];
    } else {
        const device uint4* ptr = reinterpret_cast<const device uint4*>(codes);
        p.codes0 = ptr[0];
        p.codes1 = ptr[1];
        p.s0 = scales[0];
    }
    return p;
}

template <typename W, bool NV>
inline void mtplx_unpack_run32(const thread MtplxPackedRun32<NV>& part, threadgroup W* to) {
    if constexpr (NV) {
        const float scale0 = mtplx_e4m3(part.s0) * 16384.0f;
        const float scale1 = mtplx_e4m3(part.s1) * 16384.0f;
        const uint words[4] = {part.codes.x, part.codes.y, part.codes.z, part.codes.w};
        for (short b = 0; b < 4; ++b) {
            const float sc = (b < 2) ? scale0 : scale1;
            const uint word = words[b];
            const float2 f04 = float2(as_type<half2>(((word & 0x00070007u) << 9) | ((word & 0x00080008u) << 12))) * sc;
            const float2 f15 = float2(as_type<half2>(((word & 0x00700070u) << 5) | ((word & 0x00800080u) << 8))) * sc;
            const float2 f26 = float2(as_type<half2>(((word & 0x07000700u) << 1) | ((word & 0x08000800u) << 4))) * sc;
            const float2 f37 = float2(as_type<half2>(((word & 0x70007000u) >> 3) | (word & 0x80008000u))) * sc;
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 0) = vec<W, 4>(W(f04.x), W(f15.x), W(f26.x), W(f37.x));
            *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 8 + 4) = vec<W, 4>(W(f04.y), W(f15.y), W(f26.y), W(f37.y));
        }
    } else {
        const uint words[8] = {
            part.codes0.x, part.codes0.y, part.codes0.z, part.codes0.w,
            part.codes1.x, part.codes1.y, part.codes1.z, part.codes1.w,
        };
        if (part.s0 < 247u) {
            const float scale_256 = mtplx_e8m0(part.s0) * 256.0f;
            for (short b = 0; b < 8; ++b) {
                const uint word = words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * scale_256;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * scale_256;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(f02.x), W(f13.x), W(f02.y), W(f13.y));
            }
        } else {
            const float scale = mtplx_e8m0(part.s0);
            for (short b = 0; b < 8; ++b) {
                const uint word = words[b];
                const float2 f02 = float2(as_type<half2>(((word & 0x007F007Fu) << 7) | ((word & 0x00800080u) << 8))) * 256.0f;
                const float2 f13 = float2(as_type<half2>(((word & 0x7F007F00u) >> 1) | (word & 0x80008000u))) * 256.0f;
                *reinterpret_cast<threadgroup vec<W, 4>*>(to + b * 4) = vec<W, 4>(W(scale * f02.x), W(scale * f13.x), W(scale * f02.y), W(scale * f13.y));
            }
        }
    }
}

// END DECODE_RUN32

// MARK: - PRODUCT_DB96

    // Software-pipelined BM=96, BN=64, BK=64 NAX sorted MoE product (SGM=3, SGN=2 -> 192 threads).
    // 18.0 KiB double-buffered TG weight tile (2 * 64 * 72 * 2B), 128 loader threads, GX=32 grid
    // swizzle, direct rowmap activation reads, empty 16-row fragment skip, 1 barrier per 64 K-steps.
    enum : short {
        BM96 = 96,
        BN64 = 64,
        BK64 = 64,
        STRIDE64 = BK64 + 16 / short(sizeof(W)),
    };
    threadgroup W decoded[2][BN64 * STRIDE64];

    constexpr int GX = 32;
    constexpr int n_col_tiles = N / BN64;
    const int tg_x = int(threadgroup_position_in_grid.x);
    const int tg_y = int(threadgroup_position_in_grid.y);
    const int tile = (tg_y / n_col_tiles) * GX + tg_x;
    const int col_tile = tg_y % n_col_tiles;
    if (tile >= tiles[E])
        return;

    int lo = 0;
    int hi = E - 1;
    while (lo < hi) {
        const int probe = (lo + hi + 1) >> 1;
        if (tiles[probe] <= tile)
            lo = probe;
        else
            hi = probe - 1;
    }
    const int expert = lo;
    const int first_row = starts[expert] + (tile - tiles[expert]) * BM96;
    const int live = min(int(BM96), starts[expert + 1] - first_row);
    const int first_col = col_tile * BN64;

    const uint me = thread_position_in_threadgroup.x;
    const ushort group_id = ushort(simdgroup_index_in_threadgroup);
    const short own_row = 32 * short(group_id >> 1);
    const short own_col = 32 * short(group_id & 1);
    const int sg_live = live - int(own_row);
    const bool busy = sg_live > 0;

    // Direct rowmap activation pointers (4 rows/lane, clamped past-end to valid row, never stored).
    const short2 place = BaseNAXFrag::get_coord();
    const device T* feed[4];
    bool real[4];
    for (short q = 0; q < 4; ++q) {
        const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
        real[q] = r < live;
#if PROMPT_ROWMAP
        const uint input_row = rowmap[first_row + (real[q] ? int(r) : 0)];
#else
        const uint input_row = uint(first_row + (real[q] ? int(r) : 0));
#endif
        feed[q] = x + size_t(input_row) * K + place.x;
    }

    // 128 loader threads (me < 128): weight column my_col = me >> 1, half-K my_half = me & 1 (32 weights).
    const bool is_loader = me < 128u;
    const uint my_col = is_loader ? (me >> 1) : 0u;
    const uint my_half = me & 1u;
    constexpr int run_codes = FP4 ? 16 : 32;
    constexpr int run_scales = FP4 ? 2 : 1;
    const size_t weight_row = size_t(expert) * N + size_t(first_col) + my_col;
    const device uint8_t* my_codes = (const device uint8_t*)w + weight_row * (FP4 ? K / 2 : K)
                                     + my_half * run_codes;
    const device uint8_t* my_scales = s + weight_row * (K / (FP4 ? 16 : 32))
                                      + my_half * run_scales;
    threadgroup W* my_run0 = decoded[0] + my_col * STRIDE64 + my_half * 32;
    threadgroup W* my_run1 = decoded[1] + my_col * STRIDE64 + my_half * 32;

    using SumTile = NAXTile<float, 2, 2>;
    using WeightTile = NAXTile<W, 2, 2>;
    using AFrag = BaseNAXFrag::dtype_frag_t<T>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    SumTile total;
    total.clear();
    typedef vec<T, 4> four_t;

    constexpr int k_steps = K / BK64;
    if (is_loader) {
        const MtplxPackedRun32<bool(FP4)> p0 = mtplx_load_run32<bool(FP4)>(my_codes, my_scales);
        mtplx_unpack_run32<W, bool(FP4)>(p0, my_run0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kb = 0; kb < k_steps; ++kb) {
        const bool has_next = (kb + 1) < k_steps;
        MtplxPackedRun32<bool(FP4)> next_p = {};
        if (has_next && is_loader) {
            next_p = mtplx_load_run32<bool(FP4)>(
                my_codes + (kb + 1) * (2 * run_codes),
                my_scales + (kb + 1) * (2 * run_scales));
        }

        if (busy) {
            const threadgroup W* w_buf = decoded[kb & 1] + own_col * STRIDE64;
            for (short kk1 = 0; kk1 < BK64; kk1 += 32) {
                WeightTile b_tile;
                b_tile.template load<W, STRIDE64, 1>(w_buf + kk1);
                const int col_base = kb * BK64 + int(kk1);
                for (short m_frag = 0; m_frag < 2; ++m_frag) {
                    if (int(m_frag) * 16 >= sg_live)
                        break;
                    for (short kk = 0; kk < 2; ++kk) {
                        AFrag a_frag;
                        const int column = col_base + int(kk) * 16;
                        for (short pair_row = 0; pair_row < 2; ++pair_row) {
                            const short q = m_frag * 2 + pair_row;
                            const four_t v = real[q]
                                ? reinterpret_cast<const device four_t*>(feed[q] + column)[0]
                                : four_t(0);
                            a_frag[pair_row * 4 + 0] = v[0];
                            a_frag[pair_row * 4 + 1] = v[1];
                            a_frag[pair_row * 4 + 2] = v[2];
                            a_frag[pair_row * 4 + 3] = v[3];
                        }
                        BaseNAXFrag::mma(
                            total.frag_at(m_frag, 0),
                            total.frag_at(m_frag, 1),
                            a_frag,
                            as_stored,
                            b_tile.frag_at(0, kk),
                            b_tile.frag_at(1, kk),
                            transposed);
                    }
                }
            }
        }

        if (has_next) {
            if (is_loader) {
                mtplx_unpack_run32<W, bool(FP4)>(next_p, ((kb + 1) & 1) ? my_run1 : my_run0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (busy) {
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }

// END PRODUCT_DB96

// MARK: - _DB96_EPILOGUE
    if (busy) {
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const int col = first_col + own_col + (f & 1) * 16 + int(place.x);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r < live) {
                    const size_t at = size_t(first_row + r) * N + size_t(col);
                    *(device float4*)(y + at) = float4(
                        frag[pair_row * 4 + 0], frag[pair_row * 4 + 1],
                        frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                }
            }
        }
    }
// END _DB96_EPILOGUE

// MARK: - _DB96_EPILOGUE_SWIGLU_NVFP4
    if (busy) {
        const float exp_scale = expert_outer[expert];
        float row_scale[4];
        for (short q = 0; q < 4; ++q) {
            const short r = own_row + (q >> 1) * 16 + (q & 1) * 8 + place.y;
            if (r < live) {
#if PROMPT_ROWMAP
                const uint input_row = rowmap[first_row + int(r)];
#else
                const uint input_row = uint(first_row + int(r));
#endif
                row_scale[q] = outer[input_row] * exp_scale;
            } else {
                row_scale[q] = 0.0f;
            }
        }
        const size_t half_n = size_t(N / 2);
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const size_t col_j = size_t((first_col + own_col + (f & 1) * 16 + int(place.x)) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r >= live)
                    continue;
                const short q = (f >> 1) * 2 + pair_row;
                const float sc = row_scale[q];
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0] * sc, frag[pair_row * 4 + 1] * sc);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2] * sc, frag[pair_row * 4 + 3] * sc);
                const size_t at = size_t(first_row + r) * half_n + col_j;
                *(device vec<O, 2>*)(y + at) = vec<O, 2>(m0, m1);
            }
        }
    }
// END _DB96_EPILOGUE_SWIGLU_NVFP4

// MARK: - _DB96_EPILOGUE_SWIGLU_MXFP8
    static_assert(sizeof(O) * BM96 * (BN64 / 2) <= sizeof(decoded),
                  "MXFP8 fused SwiGLU staging exceeds decoded threadgroup scratch");
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup O* h_stage = reinterpret_cast<threadgroup O*>(&decoded[0][0]);
    if (busy) {
        for (short f = 0; f < 4; ++f) {
            if ((f >> 1) * 16 >= sg_live)
                break;
            const thread auto& frag = total.frag_at(f >> 1, f & 1);
            const uint local_j = uint((own_col + (f & 1) * 16 + int(place.x)) >> 1);
            for (short pair_row = 0; pair_row < 2; ++pair_row) {
                const short r_s = own_row + (f >> 1) * 16 + pair_row * 8 + place.y;
                if (r_s >= live)
                    continue;
                const uint r = uint(r_s);
                const O m0 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 0], frag[pair_row * 4 + 1]);
                const O m1 = mtplx_capped_swiglu<O>(frag[pair_row * 4 + 2], frag[pair_row * 4 + 3]);
                *reinterpret_cast<threadgroup vec<O, 2>*>(h_stage + r * 32u + local_j) = vec<O, 2>(m0, m1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const size_t half_n = size_t(N / 2);
    const size_t base_col = size_t(first_col / 2);
    for (uint r = uint(group_id); r < uint(live); r += 6u) {
        const float hv = float(h_stage[r * 32u + lane]);
        const float top = simd_max(abs(hv));
        const float scale = top > 0.0f ? exp2(ceil(log2(top / 448.0f))) : 1.0f;
        const float qv = mtplx_fused_e4m3(hv / scale) * scale;
        y[size_t(first_row + int(r)) * half_n + base_col + size_t(lane)] = static_cast<M_OUT>(qv);
    }
// END _DB96_EPILOGUE_SWIGLU_MXFP8
