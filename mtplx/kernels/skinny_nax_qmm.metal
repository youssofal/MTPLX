// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of skinny_nax_qmm.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _TILE_BODY

    constexpr short SM = 16;
    constexpr short SN = 32;
    constexpr short SK = 32;
    constexpr int WM = BM / int(SM);
    constexpr int WN = BN / int(SN);
    constexpr int THREADS = WM * WN * 32;
    constexpr short TM = SM / 16;
    constexpr short TN = SN / 16;
    constexpr short TK = SK / 16;
    constexpr int BK_PAD = BK + 16 / int(sizeof(T));
    constexpr int CHUNK_ELEMS = 8;
    constexpr int CHUNKS_PER_ROW = BK / CHUNK_ELEMS;
    constexpr int TOTAL_CHUNKS = BN * CHUNKS_PER_ROW;

    static_assert(BM == 16 || BM == 32 || BM == 48, "BM must be 16, 32, or 48");
    static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");
    static_assert(BITS == 4 || BITS == 5 || BITS == 6 || BITS == 8, "unsupported affine width");
    static_assert(GS == 32 || GS == 64 || GS == 128, "GS must be 32, 64, or 128");
    static_assert(TN == 2 && TM == 1 && TK == 2, "Expected 16x32x32 NAX simdgroup tile");

    const int M = int(x_shape[0]);
    const int K = int(x_shape[1]);
    const int N = int(w_shape[0]);

    const int y_col = int(threadgroup_position_in_grid.x) * BN;
    const int y_row = int(threadgroup_position_in_grid.y) * BM;
    if (y_col >= N || y_row >= M) {
        return;
    }

    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const int lid = int(sg) * 32 + int(lane);
    const short tm = SM * short(sg / WN);
    const short tn = SN * short(sg % WN);
    const short sgp_sm = ALIGNED_M
        ? SM
        : short(clamp(M - (y_row + int(tm)), 0, int(SM)));

    const size_t K_groups = size_t(K / GS);
    const size_t K_bytes = (size_t(K) * size_t(BITS)) / 8u;

    const device uint8_t* w_base =
        reinterpret_cast<const device uint8_t*>(w) + size_t(y_col) * K_bytes;
    const device T* s_base = scales + size_t(y_col) * K_groups;
    const device T* b_base = biases + size_t(y_col) * K_groups;
    const device T* x_sg = (ALIGNED_M || sgp_sm > 0)
        ? (x + size_t(y_row + int(tm)) * size_t(K))
        : x;

    threadgroup T w_tile[BN * BK_PAD];

    NAXTile<float, TM, TN> acc;
    acc.clear();

    for (int k = 0; k < K; k += BK) {
        if constexpr (THREADS == 32) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (int cid = lid; cid < TOTAL_CHUNKS; cid += THREADS) {
            const int r = cid / CHUNKS_PER_ROW;
            const int c_chunk = cid % CHUNKS_PER_ROW;
            const int c = c_chunk * CHUNK_ELEMS;
            const size_t g_idx = size_t(r) * K_groups + size_t((k + c) / GS);
            const float sc = float(s_base[g_idx]);
            const float bi = float(b_base[g_idx]);
            threadgroup T* dst = w_tile + r * BK_PAD + c;
            const size_t col_byte = (size_t(k + c) * size_t(BITS)) / 8u;
            const device uint8_t* src = w_base + size_t(r) * K_bytes + col_byte;

            if constexpr (BITS == 4) {
                const uint32_t word = *reinterpret_cast<const device uint32_t*>(src);
                dst[0] = static_cast<T>(sc * float(word & 0xFu) + bi);
                dst[1] = static_cast<T>(sc * float((word >> 4) & 0xFu) + bi);
                dst[2] = static_cast<T>(sc * float((word >> 8) & 0xFu) + bi);
                dst[3] = static_cast<T>(sc * float((word >> 12) & 0xFu) + bi);
                dst[4] = static_cast<T>(sc * float((word >> 16) & 0xFu) + bi);
                dst[5] = static_cast<T>(sc * float((word >> 20) & 0xFu) + bi);
                dst[6] = static_cast<T>(sc * float((word >> 24) & 0xFu) + bi);
                dst[7] = static_cast<T>(sc * float((word >> 28) & 0xFu) + bi);
            } else if constexpr (BITS == 5) {
                // Eight codes in five bytes. The second window ends exactly
                // at the last byte, including the last chunk in the matrix.
                const uint lo = as_type<uint>(*reinterpret_cast<const device packed_uchar4*>(src));
                const uint hi = (lo >> 16) | (uint(src[4]) << 16);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    dst[i] = T(sc * float((lo >> (5 * i)) & 31u) + bi);
                    dst[i + 4] = T(sc * float((hi >> (4 + 5 * i)) & 31u) + bi);
                }
            } else if constexpr (BITS == 6 && BN == 32) {
                // Six consecutive bytes contain two independent 24-bit groups.
                const packed_ushort3 v = *reinterpret_cast<const device packed_ushort3*>(src);
                const uint2 codes = uint2(uint(v[0]) | (uint(v[1]) << 16),
                                          (uint(v[1]) >> 8) | (uint(v[2]) << 8));
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    const float2 pair = fma(float2(sc), float2((codes >> (6 * i)) & 63u), float2(bi));
                    dst[i] = T(pair.x);
                    dst[i + 4] = T(pair.y);
                }
            } else if constexpr (BITS == 6) {
                const uint8_t b0 = src[0];
                const uint8_t b1 = src[1];
                const uint8_t b2 = src[2];
                const uint8_t b3 = src[3];
                const uint8_t b4 = src[4];
                const uint8_t b5 = src[5];
                dst[0] = static_cast<T>(sc * float(b0 & 0x3Fu) + bi);
                dst[1] = static_cast<T>(
                    sc * float(((b0 >> 6) & 0x03u) | ((b1 & 0x0Fu) << 2)) + bi);
                dst[2] = static_cast<T>(
                    sc * float(((b1 >> 4) & 0x0Fu) | ((b2 & 0x03u) << 4)) + bi);
                dst[3] = static_cast<T>(sc * float((b2 >> 2) & 0x3Fu) + bi);
                dst[4] = static_cast<T>(sc * float(b3 & 0x3Fu) + bi);
                dst[5] = static_cast<T>(
                    sc * float(((b3 >> 6) & 0x03u) | ((b4 & 0x0Fu) << 2)) + bi);
                dst[6] = static_cast<T>(
                    sc * float(((b4 >> 4) & 0x0Fu) | ((b5 & 0x03u) << 4)) + bi);
                dst[7] = static_cast<T>(sc * float((b5 >> 2) & 0x3Fu) + bi);
            } else if constexpr (BITS == 8) {
                // Q8 codes arrive as 4-byte-aligned uint32_t views; avoid 8-byte-aligned uint2 loads.
                const device uint32_t* src32 = reinterpret_cast<const device uint32_t*>(src);
                const uint32_t w0 = src32[0];
                const uint32_t w1 = src32[1];
                dst[0] = static_cast<T>(sc * float(w0 & 0xFFu) + bi);
                dst[1] = static_cast<T>(sc * float((w0 >> 8) & 0xFFu) + bi);
                dst[2] = static_cast<T>(sc * float((w0 >> 16) & 0xFFu) + bi);
                dst[3] = static_cast<T>(sc * float((w0 >> 24) & 0xFFu) + bi);
                dst[4] = static_cast<T>(sc * float(w1 & 0xFFu) + bi);
                dst[5] = static_cast<T>(sc * float((w1 >> 8) & 0xFFu) + bi);
                dst[6] = static_cast<T>(sc * float((w1 >> 16) & 0xFFu) + bi);
                dst[7] = static_cast<T>(sc * float((w1 >> 24) & 0xFFu) + bi);
            }
        }

        if constexpr (THREADS == 32) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (ALIGNED_M || sgp_sm > 0) {
            STEEL_PRAGMA_NO_UNROLL
            for (short kk = 0; kk < BK; kk += SK) {
                NAXTile<T, TM, TK> a_tile;
                NAXTile<T, TN, TK> b_tile;
                volatile int keep_order;

                if constexpr (ALIGNED_M) {
                    a_tile.load(x_sg + k + kk, K);
                } else if (sgp_sm == SM) {
                    a_tile.load(x_sg + k + kk, K);
                } else {
                    a_tile.load_safe(x_sg + k + kk, K, short2(SK, sgp_sm));
                }

                b_tile.template load<T, BK_PAD, 1>(w_tile + tn * BK_PAD + kk);

                tile_matmad_nax(
                    acc,
                    a_tile,
                    metal::bool_constant<false>{},
                    b_tile,
                    metal::bool_constant<true>{});

                (void)keep_order;
            }
        }
    }

    if constexpr (ALIGNED_M) {
        device T* y_sg = y + size_t(y_row + int(tm)) * size_t(N) + size_t(y_col + int(tn));
        acc.store(y_sg, N);
    } else if (sgp_sm > 0) {
        device T* y_sg = y + size_t(y_row + int(tm)) * size_t(N) + size_t(y_col + int(tn));
        if (sgp_sm == SM) {
            acc.store(y_sg, N);
        } else {
            acc.store_safe(y_sg, N, short2(SN, sgp_sm));
        }
    }

// END _TILE_BODY
