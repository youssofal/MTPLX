// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prefill_moe_tiles.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Portions of this file are adapted from MLX.
// Copyright (c) 2024 Apple Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

// MARK: - _LUT4_HEADER

#ifndef MTPLX_PREFILL_LM4_DEFINED
#define MTPLX_PREFILL_LM4_DEFINED
constant half kMtplxLm4Mag[8] = {
    0.12841796875h, 0.387939453125h, 0.65673828125h, 0.9423828125h,
    1.255859375h,   1.6181640625h,   2.068359375h,   2.732421875h
};

template <typename T, typename ST, int CH_BYTES>
inline void mtplx_dequantize_lut4_tg256(
    const device uint8_t* src,
    const ST scale_val,
    const threadgroup half2* lut2,
    threadgroup T* dst
) {
    if constexpr (CH_BYTES == 16) {
        const uint4 p = *reinterpret_cast<const device uint4*>(src);
        const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
        if constexpr (metal::is_same<T, half>::value && metal::is_same<ST, half>::value) {
            const half2 sc = half2(scale_val);
            threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(dst);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = ws[w];
                d2[w * 4 + 0] = lut2[v & 0xFFu] * sc;
                d2[w * 4 + 1] = lut2[(v >> 8u) & 0xFFu] * sc;
                d2[w * 4 + 2] = lut2[(v >> 16u) & 0xFFu] * sc;
                d2[w * 4 + 3] = lut2[v >> 24u] * sc;
            }
        } else {
            const float sc = float(scale_val);
            threadgroup vec<T, 2>* d2 = reinterpret_cast<threadgroup vec<T, 2>*>(dst);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = ws[w];
                const half2 q0 = lut2[v & 0xFFu];
                const half2 q1 = lut2[(v >> 8u) & 0xFFu];
                const half2 q2 = lut2[(v >> 16u) & 0xFFu];
                const half2 q3 = lut2[v >> 24u];
                d2[w * 4 + 0] = vec<T, 2>(static_cast<T>(float(q0.x) * sc), static_cast<T>(float(q0.y) * sc));
                d2[w * 4 + 1] = vec<T, 2>(static_cast<T>(float(q1.x) * sc), static_cast<T>(float(q1.y) * sc));
                d2[w * 4 + 2] = vec<T, 2>(static_cast<T>(float(q2.x) * sc), static_cast<T>(float(q2.y) * sc));
                d2[w * 4 + 3] = vec<T, 2>(static_cast<T>(float(q3.x) * sc), static_cast<T>(float(q3.y) * sc));
            }
        }
    } else if constexpr ((CH_BYTES & 3) == 0) {
        const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(src);
        threadgroup vec<T, 2>* d2 = reinterpret_cast<threadgroup vec<T, 2>*>(dst);
        if constexpr (metal::is_same<T, half>::value && metal::is_same<ST, half>::value) {
            const half2 sc = half2(scale_val);
            #pragma unroll
            for (int w = 0; w < CH_BYTES / 4; ++w) {
                const uint32_t v = wp[w];
                d2[w * 4 + 0] = lut2[v & 0xFFu] * sc;
                d2[w * 4 + 1] = lut2[(v >> 8u) & 0xFFu] * sc;
                d2[w * 4 + 2] = lut2[(v >> 16u) & 0xFFu] * sc;
                d2[w * 4 + 3] = lut2[v >> 24u] * sc;
            }
        } else {
            const float sc = float(scale_val);
            #pragma unroll
            for (int w = 0; w < CH_BYTES / 4; ++w) {
                const uint32_t v = wp[w];
                const half2 q0 = lut2[v & 0xFFu];
                const half2 q1 = lut2[(v >> 8u) & 0xFFu];
                const half2 q2 = lut2[(v >> 16u) & 0xFFu];
                const half2 q3 = lut2[v >> 24u];
                d2[w * 4 + 0] = vec<T, 2>(static_cast<T>(float(q0.x) * sc), static_cast<T>(float(q0.y) * sc));
                d2[w * 4 + 1] = vec<T, 2>(static_cast<T>(float(q1.x) * sc), static_cast<T>(float(q1.y) * sc));
                d2[w * 4 + 2] = vec<T, 2>(static_cast<T>(float(q2.x) * sc), static_cast<T>(float(q2.y) * sc));
                d2[w * 4 + 3] = vec<T, 2>(static_cast<T>(float(q3.x) * sc), static_cast<T>(float(q3.y) * sc));
            }
        }
    } else {
        const float sc = float(scale_val);
        #pragma unroll
        for (int i = 0; i < CH_BYTES; ++i) {
            const half2 p = lut2[src[i]];
            dst[2 * i]     = static_cast<T>(float(p.x) * sc);
            dst[2 * i + 1] = static_cast<T>(float(p.y) * sc);
        }
    }
}
template <typename OST>
inline float4 mtplx_ld_sign4(const device OST* p) {
    return float4(*reinterpret_cast<const device vec<OST, 4>*>(p));
}

template <typename OST>
inline float4 mtplx_ld_sign4(const constant OST* p) {
    return float4(*reinterpret_cast<const constant vec<OST, 4>*>(p));
}

inline float4 mtplx_fwht16_nax(float4 v, short coord_x) {
    const float4 a(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    const float4 b(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    const float4 p4 = metal::simd_shuffle_xor(b, ushort(1));
    const bool s4 = (coord_x & 4) != 0;
    const float4 c = s4 ? (p4 - b) : (b + p4);
    const float4 p8 = metal::simd_shuffle_xor(c, ushort(8));
    const bool s8 = (coord_x & 8) != 0;
    return s8 ? (p8 - c) : (c + p8);
}

inline void mtplx_fwht32_quad(thread float4& v0, thread float4& v1, uint sub) {
    const float4 a0(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    const float4 a1(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    const float4 b0(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    const float4 b1(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    const float4 p4_0 = metal::simd_shuffle_xor(b0, ushort(1));
    const float4 p4_1 = metal::simd_shuffle_xor(b1, ushort(1));
    const bool s4 = (sub & 1u) != 0u;
    const float4 c0 = s4 ? (p4_0 - b0) : (b0 + p4_0);
    const float4 c1 = s4 ? (p4_1 - b1) : (b1 + p4_1);
    const float4 p8_0 = metal::simd_shuffle_xor(c0, ushort(2));
    const float4 p8_1 = metal::simd_shuffle_xor(c1, ushort(2));
    const bool s8 = (sub & 2u) != 0u;
    const float4 d0 = s8 ? (p8_0 - c0) : (c0 + p8_0);
    const float4 d1 = s8 ? (p8_1 - c1) : (c1 + p8_1);
    constexpr float INV_SQRT32 = 0.17677669529663689f;
    v0 = (d0 + d1) * INV_SQRT32;
    v1 = (d0 - d1) * INV_SQRT32;
}
#endif

// END _LUT4_HEADER

// MARK: - _SOURCE

    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr short SK = 32;
    constexpr short TK = SK / 16;
    constexpr int WN = 4 / TNF;    // column groups over the staged 64 weight rows
    constexpr int SMR = 16 * TMF;  // rows a simdgroup holds
    constexpr int BM = SMR * RG;
    constexpr int PACK = get_pack_factor<BITS, 8>();
    constexpr int PACK_BYTES = get_bytes_per_pack<BITS>();
    constexpr int BK_PAD = BK + 16 / sizeof(T);
    constexpr int TILE = BN * BK_PAD;
    constexpr int ROW_BYTES = KD * PACK_BYTES / PACK;
    constexpr int ROW_GROUPS = KD / GS;
    constexpr int K_IT = KD / BK;
    // The weight tile of one K block is BN rows of BKB packed bytes.  Each
    // loading thread owns PER of them, in NCH chunks of CH bytes; a chunk
    // lies in one row and one quantization group.
    constexpr int BKB = BK * PACK_BYTES / PACK;
    constexpr int PER = BN * BKB / LT;
    constexpr int GB = GS * PACK_BYTES / PACK;
    constexpr int CH0 = PER < GB ? PER : GB;
    constexpr int CH = CH0 < BKB ? CH0 : BKB;
    constexpr int NCH = PER / CH;
    constexpr int CH_VALUES = CH * PACK / PACK_BYTES;
    // A threadgroup's 64 weight rows are 64 output columns, or (PAIR) 32 gate
    // rows and the 32 matching up rows: 32 output columns.
    constexpr int OUT_STEP = PAIR ? BN / 2 : BN;
    constexpr int COLS = OUTC / OUT_STEP;
    constexpr int THREADS = RG * WN * 32;

    alignas(16) threadgroup T w_tile[(DB ? 2 : 1) * TILE];
    threadgroup half2 lut2[LUT4 ? 256 : 1];

    int tile;
    int ct;
    if (TX > 0) {
        ct = int(threadgroup_position_in_grid.y) % COLS;
        tile = (int(threadgroup_position_in_grid.y) / COLS) * TX
            + int(threadgroup_position_in_grid.x);
    } else {
        ct = int(threadgroup_position_in_grid.x);
        tile = int(threadgroup_position_in_grid.y);
    }
    int expert;
    int row0;
    int tile_rows;
    if constexpr (DIRECT_TILES) {
        __MTPLX_DIRECT_BOUNDS_GUARD__
        // MLX binds short tables in constant memory. Preserve the address
        // space even when this branch is compiled out for prefix tables.
        row0 = int(tile_start[4 * tile]);
        expert = int(tile_start[4 * tile + 1]);
        tile_rows = int(tile_start[4 * tile + 2]);
        if (tile_rows <= 0) {
            return;
        }
    } else {
        if (tile >= int(tile_start[ED])) {
            return;
        }
        // The one expert whose rows this tile holds: the last expert whose first
        // tile is at or before it.
        int lo = 0;
        int hi = ED - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_start[mid]) <= tile) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        expert = lo;
        row0 = int(row_start[expert]) + (tile - int(tile_start[expert])) * BM;
        tile_rows = min(int(BM), int(row_start[expert + 1]) - row0);
    }

    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const short rg = short(sg / WN);  // this simdgroup's rows of the tile
    const short cg = short(sg % WN);  // and its share of the 64 weight rows
    const short rows = short(clamp(tile_rows - int(rg) * SMR, 0, SMR));
    const short frags = short((rows + 15) / 16);

    // What this thread dequantizes in every K block (MLX's dequantize, one
    // scale and bias per chunk, or LUT4 TG-256 scale-only decode).
    const int slot = int(sg) * 32 + int(lane);
    if constexpr (LUT4) {
        for (int li = slot; li < 256; li += THREADS) {
            const uint lo_q = uint(li) & 0xFu;
            const uint hi_q = (uint(li) >> 4u) & 0xFu;
            const ushort lo_m = as_type<ushort>(kMtplxLm4Mag[lo_q & 7u]) | ushort((lo_q & 8u) << 12u);
            const ushort hi_m = as_type<ushort>(kMtplxLm4Mag[hi_q & 7u]) | ushort((hi_q & 8u) << 12u);
            lut2[li] = half2(as_type<half>(lo_m), as_type<half>(hi_m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool loads = slot < LT;
    const device uint8_t* ld_src[NCH];
    const device ST* ld_scale[NCH];
    const device T* ld_bias[NCH];
    int ld_value[NCH];
    int ld_dst[NCH];
    for (short c = 0; c < NCH; c++) {
        const int f = (loads ? slot : 0) * PER + int(c) * CH;
        const int r = f / BKB;
        const int b = f % BKB;
        const device uint8_t* w_src = (const device uint8_t*)w;
        const device ST* s_src = scales;
        const device T* b_src = nullptr;
        if constexpr (!LUT4) {
            b_src = biases;
        }
        size_t w_row = size_t(expert) * ND + size_t(ct) * BN + size_t(r);
        if (PAIR) {
            const size_t col = size_t(ct) * (BN / 2) + size_t(r % (BN / 2));
            if (r >= BN / 2) {
                w_src = (const device uint8_t*)wu;
                s_src = scales_u;
                if constexpr (!LUT4) {
                    b_src = biases_u;
                }
                w_row = size_t(expert) * UD + size_t(UOFF) + col;
            } else {
                w_row = size_t(expert) * ND + col;
            }
        }
        ld_src[c] = w_src + w_row * ROW_BYTES + b;
        ld_scale[c] = s_src + w_row * ROW_GROUPS;
        if constexpr (!LUT4) {
            ld_bias[c] = b_src + w_row * ROW_GROUPS;
        } else {
            ld_bias[c] = nullptr;
        }
        ld_value[c] = b * PACK / PACK_BYTES;
        ld_dst[c] = r * BK_PAD + ld_value[c];
    }
    const auto load_block = [&](const int k, threadgroup T* dst) {
        for (short c = 0; c < NCH; c++) {
            const int group = (k * BK + ld_value[c]) / GS;
            if constexpr (LUT4) {
                mtplx_dequantize_lut4_tg256<T, ST, CH>(
                    ld_src[c] + size_t(k) * BKB,
                    ld_scale[c][group],
                    lut2,
                    dst + ld_dst[c]);
            } else {
                dequantize<T, CH_VALUES, BITS>(
                    ld_src[c] + size_t(k) * BKB,
                    static_cast<T>(ld_scale[c][group]),
                    ld_bias[c][group],
                    dst + ld_dst[c]);
            }
        }
    };

    // The 16 staged weight rows behind each of this simdgroup's output
    // fragments.  PAIR: even fragments are gate rows, the next odd fragment the
    // matching up rows.
    short b_row[TNF];
    for (short n = 0; n < TNF; n++) {
        if (PAIR) {
            b_row[n] = short((n & 1) * (BN / 2) + int(cg) * 8 * TNF + (n / 2) * 16);
        } else {
            b_row[n] = short(int(cg) * 16 * TNF + n * 16);
        }
    }

    NAXTile<float, TMF, TNF> acc;
    acc.clear();

    // A lane holds rows (y, y + 8) and four consecutive columns from x of every
    // 16x16 fragment (MLX's fragment coordinates).  Its rows are fixed for the
    // whole K loop; rows past the tile read as zero.
    const short2 coord = BaseNAXFrag::get_coord();
    const device T* lane_rows[TMF][2];
    bool lane_live[TMF][2];
    for (short i = 0; i < TMF; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            lane_live[i][r] = local < rows;
            const int sorted_row = row0 + int(rg) * SMR + int(local);
            int source = 0;
            if (lane_live[i][r]) {
                if constexpr (MAPPED) {
                    source = int(row_map[sorted_row]);
                } else {
                    source = sorted_row;
                }
            }
            lane_rows[i][r] = x + size_t(source) * KD + coord.x;
        }
    }

    if constexpr (DB) {
        if (loads) {
            load_block(0, w_tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The K loop, compiled twice: for a simdgroup whose rows are all live (no
    // bounds) and for a partial or empty one.
    dispatch_bool(rows == SMR, [&](auto full) {
        for (int k = 0; k < K_IT; k++) {
            const threadgroup T* wb = w_tile;
            if constexpr (DB) {
                // Block k + 1 goes into the other buffer while block k is
                // multiplied; the barrier below closes both.
                if (loads && k + 1 < K_IT) {
                    load_block(k + 1, w_tile + ((k + 1) & 1) * TILE);
                }
                wb = w_tile + (k & 1) * TILE;
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (loads) {
                    load_block(k, w_tile);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            STEEL_PRAGMA_NO_UNROLL
            for (short kk = 0; kk < BK; kk += SK) {
                if (decltype(full)::value || frags > 0) {
                    NAXTile<T, TNF, TK> b;
                    volatile int keep_order;
                    const int col = k * BK + kk;
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TNF; n++) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < TK; j++) {
                            BaseNAXFrag::load(
                                b.frag_at(n, j),
                                wb + int(b_row[n]) * BK_PAD + kk,
                                int(BK_PAD),
                                Int<1>{},
                                short(0),
                                short(j * 16));
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < TMF; i++) {
                        if (decltype(full)::value || i < frags) {
                            NAXTile<T, 1, TK> a;
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < TK; j++) {
                                thread auto& frag = a.frag_at(0, j);
                                STEEL_PRAGMA_UNROLL
                                for (short r = 0; r < 2; r++) {
                                    const device T* src = lane_rows[i][r] + col + j * 16;
                                    if constexpr (decltype(full)::value) {
                                        const vec<T, 4> tv = *reinterpret_cast<const device vec<T, 4>*>(src);
                                        frag[r * 4 + 0] = tv.x;
                                        frag[r * 4 + 1] = tv.y;
                                        frag[r * 4 + 2] = tv.z;
                                        frag[r * 4 + 3] = tv.w;
                                    } else if (lane_live[i][r]) {
                                        const vec<T, 4> tv = *reinterpret_cast<const device vec<T, 4>*>(src);
                                        frag[r * 4 + 0] = tv.x;
                                        frag[r * 4 + 1] = tv.y;
                                        frag[r * 4 + 2] = tv.z;
                                        frag[r * 4 + 3] = tv.w;
                                    } else {
                                        frag[r * 4 + 0] = T(0);
                                        frag[r * 4 + 1] = T(0);
                                        frag[r * 4 + 2] = T(0);
                                        frag[r * 4 + 3] = T(0);
                                    }
                                }
                            }
                            // Per output fragment: ascending 16-wide K fragments
                            // into float32, the order MLX's own tile product uses.
                            STEEL_PRAGMA_UNROLL
                            for (short n = 0; n < TNF; n += 2) {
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
            }

            if constexpr (DB) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    });

    if constexpr (PAIR && OUT_H32) {
        // Fuse block-32 Sylvester FWHT (with optional pre-rotation signs) directly into
        // the SwiGLU epilogue so downstream lut4_lm down_proj skips a standalone DRAM pass.
        // Every threadgroup covers OUT_STEP == BN / 2 == 32 contiguous output columns.
        // Bit-identical to storing T SwiGLU output then running mtplx_prefill_fwht32_vec.
        constexpr float INV_SQRT32 = 0.17677669529663689f;
        const int col_base = ct * (BN / 2);
        device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC + size_t(col_base);
        if constexpr (TNF == 4) {
            // WN == 1: one simdgroup holds all 32 columns (n=0: 0..15, n=2: 16..31).
            // Zero threadgroup memory and zero barriers required.
            if (rows > 0) {
                float4 s0(1.0f);
                float4 s1(1.0f);
                if constexpr (HAS_OUT_SIGNS) {
                    s0 = mtplx_ld_sign4(out_signs + col_base + coord.x);
                    s1 = mtplx_ld_sign4(out_signs + col_base + 16 + coord.x);
                }
                for (short i = 0; i < TMF; i++) {
                    for (short r = 0; r < 2; r++) {
                        const short row = i * 16 + coord.y + r * 8;
                        vec<T, 4> ov0, ov1;
                        for (short c = 0; c < 4; c++) {
                            const short e = r * 4 + c;
                            const T g0 = static_cast<T>(acc.frag_at(i, 0)[e]);
                            const T u0 = static_cast<T>(acc.frag_at(i, 1)[e]);
                            ov0[c] = Multiply()(Multiply()(g0, Sigmoid()(g0)), u0);
                            const T g1 = static_cast<T>(acc.frag_at(i, 2)[e]);
                            const T u1 = static_cast<T>(acc.frag_at(i, 3)[e]);
                            ov1[c] = Multiply()(Multiply()(g1, Sigmoid()(g1)), u1);
                        }
                        float4 v0 = float4(ov0);
                        float4 v1 = float4(ov1);
                        if constexpr (HAS_OUT_SIGNS) {
                            v0 *= s0;
                            v1 *= s1;
                        }
                        const float4 d0 = mtplx_fwht16_nax(v0, coord.x);
                        const float4 d1 = mtplx_fwht16_nax(v1, coord.x);
                        if (row < rows) {
                            *reinterpret_cast<device vec<T, 4>*>(out + size_t(row) * OUTC + coord.x) =
                                vec<T, 4>((d0 + d1) * INV_SQRT32);
                            *reinterpret_cast<device vec<T, 4>*>(out + size_t(row) * OUTC + 16 + coord.x) =
                                vec<T, 4>((d0 - d1) * INV_SQRT32);
                        }
                    }
                }
            }
        } else {
            // WN == 2 (TNF == 2): cg=0 holds cols 0..15, cg=1 holds cols 16..31.
            // Reuse dead w_tile to exchange only the final stride-16 half-block.
            // Barriers run unconditionally across all row groups (including rows == 0).
            if constexpr (!DB) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup float* h_s = reinterpret_cast<threadgroup float*>(w_tile);
            constexpr int W_TILE_FLOATS = ((DB ? 2 : 1) * TILE * int(sizeof(T))) / 4;
            const int half_off = int(cg) * 16;
            const int peer_off = (1 - int(cg)) * 16;
            float4 s_half(1.0f);
            if constexpr (HAS_OUT_SIGNS) {
                s_half = mtplx_ld_sign4(out_signs + col_base + half_off + coord.x);
            }
            if constexpr (RG * SMR * 36 <= W_TILE_FLOATS) {
                // Fast path (covers all default plans): single barrier for the whole tile.
                constexpr int H_STRIDE = 36;
                float4 d_loc[TMF][2];
                if (rows > 0) {
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            vec<T, 4> ov;
                            for (short c = 0; c < 4; c++) {
                                const short e = r * 4 + c;
                                const T gate = static_cast<T>(acc.frag_at(i, 0)[e]);
                                const T up = static_cast<T>(acc.frag_at(i, 1)[e]);
                                ov[c] = Multiply()(Multiply()(gate, Sigmoid()(gate)), up);
                            }
                            float4 v = float4(ov);
                            if constexpr (HAS_OUT_SIGNS) {
                                v *= s_half;
                            }
                            const float4 d = mtplx_fwht16_nax(v, coord.x);
                            d_loc[i][r] = d;
                            if (row < rows) {
                                *reinterpret_cast<threadgroup float4*>(
                                    h_s + (int(rg) * SMR + int(row)) * H_STRIDE + half_off + coord.x
                                ) = d;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rows > 0) {
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            if (row < rows) {
                                const float4 peer = *reinterpret_cast<const threadgroup float4*>(
                                    h_s + (int(rg) * SMR + int(row)) * H_STRIDE + peer_off + coord.x
                                );
                                const float4 comb = (cg == 0) ? (d_loc[i][r] + peer) : (peer - d_loc[i][r]);
                                *reinterpret_cast<device vec<T, 4>*>(
                                    out + size_t(row) * OUTC + half_off + coord.x
                                ) = vec<T, 4>(comb * INV_SQRT32);
                            }
                        }
                    }
                }
            } else {
                // Slabbed fallback for oversized forced plans (RG batched if needed).
                constexpr int MAX_RG_BATCH = W_TILE_FLOATS / 256;
                for (int rg0 = 0; rg0 < RG; rg0 += MAX_RG_BATCH) {
                    const bool in_batch = int(rg) >= rg0 && int(rg) < rg0 + MAX_RG_BATCH;
                    const int rg_loc = int(rg) - rg0;
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            float4 d(0.0f);
                            if (in_batch && rows > 0) {
                                vec<T, 4> ov;
                                for (short c = 0; c < 4; c++) {
                                    const short e = r * 4 + c;
                                    const T gate = static_cast<T>(acc.frag_at(i, 0)[e]);
                                    const T up = static_cast<T>(acc.frag_at(i, 1)[e]);
                                    ov[c] = Multiply()(Multiply()(gate, Sigmoid()(gate)), up);
                                }
                                float4 v = float4(ov);
                                if constexpr (HAS_OUT_SIGNS) {
                                    v *= s_half;
                                }
                                d = mtplx_fwht16_nax(v, coord.x);
                                if (row < rows) {
                                    *reinterpret_cast<threadgroup float4*>(
                                        h_s + (rg_loc * 8 + int(coord.y)) * 32 + half_off + coord.x
                                    ) = d;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (in_batch && rows > 0 && row < rows) {
                                const float4 peer = *reinterpret_cast<const threadgroup float4*>(
                                    h_s + (rg_loc * 8 + int(coord.y)) * 32 + peer_off + coord.x
                                );
                                const float4 comb = (cg == 0) ? (d + peer) : (peer - d);
                                *reinterpret_cast<device vec<T, 4>*>(
                                    out + size_t(row) * OUTC + half_off + coord.x
                                ) = vec<T, 4>(comb * INV_SQRT32);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
            }
        }
    } else if (rows > 0) {
        if constexpr (PAIR) {
            // An even fragment holds gate values and the next one the up values
            // of the same outputs.  Each is rounded to T as the stock gather's
            // output is, then silu(gate) * up with MLX's own functors, rounding
            // to T after each op as the stock chain does.
            device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC
                + size_t(ct * (BN / 2) + int(cg) * 8 * TNF);
            for (short i = 0; i < TMF; i++) {
                for (short r = 0; r < 2; r++) {
                    const short row = i * 16 + coord.y + r * 8;
                    if (row >= rows) {
                        continue;
                    }
                    for (short n = 0; n < TNF; n += 2) {
                        vec<T, 4> ov;
                        for (short c = 0; c < 4; c++) {
                            const short e = r * 4 + c;
                            const T gate = static_cast<T>(acc.frag_at(i, n)[e]);
                            const T up = static_cast<T>(acc.frag_at(i, n + 1)[e]);
                            const T act = Multiply()(gate, Sigmoid()(gate));
                            ov[c] = Multiply()(act, up);
                        }
                        *reinterpret_cast<device vec<T, 4>*>(
                            out + size_t(row) * OUTC + (n / 2) * 16 + coord.x
                        ) = ov;
                    }
                }
            }
        } else {
            device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC
                + size_t(ct * BN + int(cg) * 16 * TNF);
            if (rows == SMR) {
                acc.store(out, OUTC);
            } else {
                acc.store_safe(out, OUTC, short2(16 * TNF, rows));
            }
        }
    }

// END _SOURCE

// MARK: - _SIMD_EXPERTS

// Map is a template argument because Metal hands a list of fewer than 8 rows over as constant.
template <typename T, typename ST, int BITS, int GS, bool LEVELS, bool PAIR, bool MAPPED, int F, int C, typename Map>
inline void mtplx_expert_rows(
    const device T* x, Map row_map, int row0, int live, int K, int columns, ushort2 at,
    mtplx_prompt::Packs<T, ST, C> pack, device T* out) {
    mtplx_prompt::Rows<T, F> row;
    #pragma unroll
    for (int f = 0; f < F; ++f) {
        const int r = row0 + min(8 * f + int(at.y), live - 1);
        row.at[f] = x + size_t(MAPPED ? int(row_map[r]) : r) * K + at.x;
    }
    mtplx_prompt::frag2 acc[F][C] = {};
    mtplx_prompt::product<T, ST, BITS, GS, LEVELS, F, C>(K, at, row, pack, kMtplxLm4Pairs, acc);
    for (int f = 0; f < F; ++f) {
        const int r = 8 * f + int(at.y);
        if (r >= live) break;
        #pragma unroll
        for (int c = 0; c < (PAIR ? C / 2 : C); ++c) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                // Rounded to T as the gather's own store rounds it, then silu(gate) * up with MLX's functors.
                T v = static_cast<T>(acc[f][c][e]);
                if (PAIR) v = Multiply()(Multiply()(v, Sigmoid()(v)), static_cast<T>(acc[f][c + C / 2][e]));
                out[size_t(r) * columns + 8 * c + e] = v;
            }
        }
    }
}

// END _SIMD_EXPERTS

// MARK: - _SIMD_SOURCE

    constexpr int C = 4;
    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tile_start[ED]) {
        return;
    }
    // The one expert whose rows this tile holds: the last expert whose first
    // tile is at or before it.
    int lo = 0;
    int hi = ED - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_start[mid] <= tile) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int row0 = row_start[lo] + (tile - tile_start[lo]) * 48;
    const int live = min(48, row_start[lo + 1] - row0);
    const int column0 = int(threadgroup_position_in_grid.x) * (PAIR ? 16 : 32);
    const ushort2 at = ushort2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    mtplx_prompt::Packs<T, ST, C> pack;
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const bool up = PAIR && c >= C / 2;
        const size_t n = size_t(lo) * (up ? UD : ND) + size_t((up ? UOFF - 8 * (C / 2) : 0) + column0 + 8 * c);
        pack.w[c] = reinterpret_cast<const device uint8_t*>(up ? wu : w) + n * (KD * BITS / 8);
        pack.s[c] = (up ? scales_u : scales) + n * (KD / GS);
        if constexpr (!LUT4) {
            pack.b[c] = (up ? biases_u : biases) + n * (KD / GS);
        }
    }
    device T* out = y + size_t(row0) * OUTC + column0 + at.x;
    switch ((live + 7) / 8) {
        case 1: mtplx_expert_rows<T, ST, BITS, GS, LUT4, PAIR, MAPPED, 1, C>(x, row_map, row0, live, KD, OUTC, at, pack, out); break;
        case 2: mtplx_expert_rows<T, ST, BITS, GS, LUT4, PAIR, MAPPED, 2, C>(x, row_map, row0, live, KD, OUTC, at, pack, out); break;
        case 3: mtplx_expert_rows<T, ST, BITS, GS, LUT4, PAIR, MAPPED, 3, C>(x, row_map, row0, live, KD, OUTC, at, pack, out); break;
        case 4: mtplx_expert_rows<T, ST, BITS, GS, LUT4, PAIR, MAPPED, 4, C>(x, row_map, row0, live, KD, OUTC, at, pack, out); break;
        default: mtplx_expert_rows<T, ST, BITS, GS, LUT4, PAIR, MAPPED, 6, C>(x, row_map, row0, live, KD, OUTC, at, pack, out); break;
    }

// END _SIMD_SOURCE

// MARK: - _TILE_SCAN_SOURCE

    constexpr uint TG = 256u;
    threadgroup uint run_start[256];
    threadgroup uint run_end[256];
    threadgroup uint sg_totals[8];
    const uint e = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    run_start[e] = 0u;
    run_end[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = e; i < uint(ROWS); i += TG) {
        const uint cur = idx[i];
        if (cur < 256u) {
            if (i == 0u || idx[i - 1u] != cur) {
                run_start[cur] = i;
            }
            if (i + 1u == uint(ROWS) || idx[i + 1u] != cur) {
                run_end[cur] = i + 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rs = run_start[e];
    const uint re = run_end[e];
    const uint cnt = (re > rs) ? (re - rs) : 0u;
    const uint nt = (cnt + 31u) >> 5u;
    uint off = simd_prefix_exclusive_sum(nt);
    const uint s_tot = simd_sum(nt);
    if (lane == 0u) {
        sg_totals[sg] = s_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint active = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) {
            off += sg_totals[s];
        }
        active += sg_totals[s];
    }
    for (uint t = 0u; t < nt; ++t) {
        const uint row0 = rs + (t << 5u);
        const uint trows = min(32u, re - row0);
        reinterpret_cast<device uint4*>(tile_desc)[off + t] = uint4(row0, e, trows, 0u);
    }
    if (e == 0u) {
        tile_count[0] = active;
        indirect_grid[0] = uint(COL_GU);
        indirect_grid[1] = active;
        indirect_grid[2] = 1u;
        indirect_grid[3] = uint(COL_DN);
        indirect_grid[4] = active;
        indirect_grid[5] = 1u;
    }
    for (uint t = active + e; t < uint(MAX_TILES); t += TG) {
        reinterpret_cast<device uint4*>(tile_desc)[t] = uint4(0u, 0u, 0u, 0u);
    }

// END _TILE_SCAN_SOURCE

// MARK: - _FWHT32_VEC_SRC

    // 4 consecutive lanes cooperatively transform one 32-element Sylvester FWHT block:
    // each lane holds 2 x vec4 (elements sub*4..+3 and 16 + sub*4..+3), executing
    // strides 1, 2, and 16 in registers and strides 4 (lane^1) and 8 (lane^2) via shuffle.
    // Threadgroup size 256 (8 simdgroups, <= 704 Apple7 ceiling), works on M1-M5.
    const uint64_t tid_g = uint64_t(thread_position_in_grid.x);
    const uint64_t blk_g = tid_g >> 2u;
    const uint64_t blks_per_row = uint64_t(x_shape[1]) >> 5u;
    const uint64_t total_blks = uint64_t(x_shape[0]) * blks_per_row;
    if (blk_g >= total_blks) {
        return;
    }
    const uint sub = uint(tid_g) & 3u;
    const uint64_t base = blk_g * 32u + uint64_t(sub) * 4u;
    float4 v0 = float4(*reinterpret_cast<const device vec<T, 4>*>(x + base));
    float4 v1 = float4(*reinterpret_cast<const device vec<T, 4>*>(x + base + 16u));
    if constexpr (HAS_SIGNS) {
        const uint blk_in_row = uint(blk_g % blks_per_row);
        const uint s_off = blk_in_row * 32u + sub * 4u;
        v0 *= float4(*reinterpret_cast<const device vec<ST, 4>*>(signs + s_off));
        v1 *= float4(*reinterpret_cast<const device vec<ST, 4>*>(signs + s_off + 16u));
    }
    const float4 a0(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    const float4 a1(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    const float4 b0(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    const float4 b1(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    const float4 p4_0 = simd_shuffle_xor(b0, ushort(1));
    const float4 p4_1 = simd_shuffle_xor(b1, ushort(1));
    const bool s4 = (sub & 1u) != 0u;
    const float4 c0 = s4 ? (p4_0 - b0) : (b0 + p4_0);
    const float4 c1 = s4 ? (p4_1 - b1) : (b1 + p4_1);
    const float4 p8_0 = simd_shuffle_xor(c0, ushort(2));
    const float4 p8_1 = simd_shuffle_xor(c1, ushort(2));
    const bool s8 = (sub & 2u) != 0u;
    const float4 d0 = s8 ? (p8_0 - c0) : (c0 + p8_0);
    const float4 d1 = s8 ? (p8_1 - c1) : (c1 + p8_1);
    constexpr float INV_SQRT32 = 0.17677669529663689f;
    *reinterpret_cast<device vec<T, 4>*>(y + base) = vec<T, 4>((d0 + d1) * INV_SQRT32);
    *reinterpret_cast<device vec<T, 4>*>(y + base + 16u) = vec<T, 4>((d0 - d1) * INV_SQRT32);

// END _FWHT32_VEC_SRC

// MARK: - _quantize_tokens_a8_kernel.load_and_store

  const float v0 = float(x[base]);
  const bool lnan = isnan(v0);
  const float lmax = lnan ? 0.0f : fabs(v0);
  const float gmax = simd_max(lmax);
  const bool any_nan = simd_any(lnan);
  const float sc = any_nan ? NAN : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
  const float inv = (any_nan || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);
  const int8_t q0 = (!any_nan && inv > 0.0f) ? int8_t(clamp(rint(v0 * inv), -127.0f, 127.0f)) : int8_t(0);
  qa[base] = q0;
  const int32_t rsum = simd_sum(int32_t(q0));
// END _quantize_tokens_a8_kernel.load_and_store

// MARK: - _moe_a8_gate_up_kernel.w_unpack

      const device uint8_t* src = w_ptr + ((k0 * 3u) >> 2u);
      #pragma unroll
      for (uint32_t ti = 0u; ti < 8u; ++ti) {
        const uint8_t b0 = src[ti * 3u + 0u];
        const uint8_t b1 = src[ti * 3u + 1u];
        const uint8_t b2 = src[ti * 3u + 2u];
        dst[ti * 4u + 0u] = int8_t(b0 & 0x3Fu);
        dst[ti * 4u + 1u] = int8_t(((b0 >> 6u) & 0x03u) | ((b1 & 0x0Fu) << 2u));
        dst[ti * 4u + 2u] = int8_t(((b1 >> 4u) & 0x0Fu) | ((b2 & 0x03u) << 4u));
        dst[ti * 4u + 3u] = int8_t((b2 >> 2u) & 0x3Fu);
      }
// END _moe_a8_gate_up_kernel.w_unpack
