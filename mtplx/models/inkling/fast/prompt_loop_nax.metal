// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_loop_nax.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - CONTROLLER_FG_MIX_NAX

    // Template constants: MT (NAX matmul operand type: bfloat16_t, half, or float),
    // D (hidden width, multiple of 64), NS, SRC, NM, MSG.
    // Inputs: state (rows, 64), fw (D, 64), gw (D, 64), x (rows, NS, D) float32, msg (rows, NM, D) float32.
    // Output: h (rows, D) float32.
    enum : int { BM_NAX = 64, BN_NAX = 64, RANK_NAX = 64, STEP_K = 16 };
    const int rows = int(state_shape[0]);
    const int row0 = int(threadgroup_position_in_grid.y) * BM_NAX;
    const int col0 = int(threadgroup_position_in_grid.x) * BN_NAX;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_row = row0 + 32 * int(sg >> 1);
    const int own_col = col0 + 32 * int(sg & 1);
    const int live_rows = min(32, rows - own_row);
    if (live_rows <= 0)
        return;

    using AccTile = NAXTile<float, 2, 2>;
    using InTile = NAXTile<MT, 2, 1>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};

    AccTile f_acc;
    AccTile g_acc;
    f_acc.clear();
    g_acc.clear();

    const auto st_base = state + size_t(own_row) * RANK_NAX;
    const auto fw_base = fw + size_t(own_col) * RANK_NAX;
    const auto gw_base = gw + size_t(own_col) * RANK_NAX;

    if (live_rows == 32) {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load(st_base + k0, RANK_NAX);
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    } else {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load_rows(st_base + k0, RANK_NAX, short(live_rows));
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    }

    const short2 place = BaseNAXFrag::get_coord();
    STEEL_PRAGMA_UNROLL
    for (short fr = 0; fr < 2; ++fr) {
        STEEL_PRAGMA_UNROLL
        for (short pair_row = 0; pair_row < 2; ++pair_row) {
            const int gr = own_row + int(fr) * 16 + int(pair_row) * 8 + int(place.y);
            if (gr >= rows)
                continue;
            const device float* x_row = x + (size_t(gr) * NS + SRC) * D;
            const device float* m_row = msg + (size_t(gr) * NM + MSG) * D;
            device float* h_row = h + size_t(gr) * D;
            STEEL_PRAGMA_UNROLL
            for (short fc = 0; fc < 2; ++fc) {
                const thread auto& ff = f_acc.frag_at(fr, fc);
                const thread auto& gf = g_acc.frag_at(fr, fc);
                const int gc0 = own_col + int(fc) * 16 + int(place.x);
                const float4 xv = *(const device float4*)(x_row + gc0);
                const float4 mv = *(const device float4*)(m_row + gc0);
                float4 hv;
                STEEL_PRAGMA_UNROLL
                for (short e = 0; e < 4; ++e) {
                    const float t1 = metal::precise::tanh(ff[pair_row * 4 + e]);
                    const float a = 1.0f - t1;
                    const float b = a * xv[e];
                    const float t2 = metal::precise::tanh(gf[pair_row * 4 + e]);
                    const float m = t2 * mv[e];
                    hv[e] = b + m;
                }
                *(device float4*)(h_row + gc0) = hv;
            }
        }
    }

// END CONTROLLER_FG_MIX_NAX

// MARK: - CONTROLLER_FG_MIX_NAX_3

    // Batched 1-launch M5 NAX forget/gain matmul + precise::tanh mix for all 3 attention controllers.
    // Interleaves controller index along grid.x (ctrl = block_x % 3, col_tile = block_x / 3) so
    // all 3 controllers at (row0, col0) run concurrently and share x hot in L2/SLC on window visits (NS == 1).
    enum : int { BM_NAX = 64, BN_NAX = 64, RANK_NAX = 64, STEP_K = 16 };
    const int rows = int(s0_shape[0]);
    const int row0 = int(threadgroup_position_in_grid.y) * BM_NAX;
    const uint block_x = threadgroup_position_in_grid.x;
    const uint ctrl = block_x % 3u;
    const int col0 = int(block_x / 3u) * BN_NAX;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_row = row0 + 32 * int(sg >> 1);
    const int own_col = col0 + 32 * int(sg & 1);
    const int live_rows = min(32, rows - own_row);
    if (live_rows <= 0)
        return;

    const auto st_ptr = ctrl == 0u ? s0 : (ctrl == 1u ? s1 : s2);
    const auto fw_ptr = ctrl == 0u ? fw0 : (ctrl == 1u ? fw1 : fw2);
    const auto gw_ptr = ctrl == 0u ? gw0 : (ctrl == 1u ? gw1 : gw2);
    device float* h_ptr = ctrl == 0u ? h0 : (ctrl == 1u ? h1 : h2);
    const uint src = NS == 1 ? 0u : ctrl;

    using AccTile = NAXTile<float, 2, 2>;
    using InTile = NAXTile<MT, 2, 1>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};

    AccTile f_acc;
    AccTile g_acc;
    f_acc.clear();
    g_acc.clear();

    const auto st_base = st_ptr + size_t(own_row) * RANK_NAX;
    const auto fw_base = fw_ptr + size_t(own_col) * RANK_NAX;
    const auto gw_base = gw_ptr + size_t(own_col) * RANK_NAX;

    if (live_rows == 32) {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load(st_base + k0, RANK_NAX);
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    } else {
        STEEL_PRAGMA_UNROLL
        for (int k0 = 0; k0 < RANK_NAX; k0 += STEP_K) {
            InTile st;
            st.load_rows(st_base + k0, RANK_NAX, short(live_rows));
            InTile wt;
            wt.load(fw_base + k0, RANK_NAX);
            tile_matmad_nax(f_acc, st, as_stored, wt, transposed);
            wt.load(gw_base + k0, RANK_NAX);
            tile_matmad_nax(g_acc, st, as_stored, wt, transposed);
        }
    }

    const short2 place = BaseNAXFrag::get_coord();
    STEEL_PRAGMA_UNROLL
    for (short fr = 0; fr < 2; ++fr) {
        STEEL_PRAGMA_UNROLL
        for (short pair_row = 0; pair_row < 2; ++pair_row) {
            const int gr = own_row + int(fr) * 16 + int(pair_row) * 8 + int(place.y);
            if (gr >= rows)
                continue;
            const device float* x_row = x + (size_t(gr) * NS + src) * D;
            const device float* m_row = msg + (size_t(gr) * NM + ctrl) * D;
            device float* h_row = h_ptr + size_t(gr) * D;
            STEEL_PRAGMA_UNROLL
            for (short fc = 0; fc < 2; ++fc) {
                const thread auto& ff = f_acc.frag_at(fr, fc);
                const thread auto& gf = g_acc.frag_at(fr, fc);
                const int gc0 = own_col + int(fc) * 16 + int(place.x);
                const float4 xv = *(const device float4*)(x_row + gc0);
                const float4 mv = *(const device float4*)(m_row + gc0);
                float4 hv;
                STEEL_PRAGMA_UNROLL
                for (short e = 0; e < 4; ++e) {
                    const float t1 = metal::precise::tanh(ff[pair_row * 4 + e]);
                    const float a = 1.0f - t1;
                    const float b = a * xv[e];
                    const float t2 = metal::precise::tanh(gf[pair_row * 4 + e]);
                    const float m = t2 * mv[e];
                    hv[e] = b + m;
                }
                *(device float4*)(h_row + gc0) = hv;
            }
        }
    }

// END CONTROLLER_FG_MIX_NAX_3

// MARK: - _DOWN_HEADER

struct MtplxRowFeed {
    const device float* ptr[4];
    float inv[4];
    bool real[4];
};

template <typename MT, int D, bool FULL>
inline void mtplx_down_accum_half(
    thread NAXTile<float, 2, 2>& acc,
    const thread MtplxRowFeed& feed,
    const device MT* dw_half) {
    using InTile = NAXTile<MT, 2, 2>;
    constexpr metal::bool_constant<false> as_stored{};
    constexpr metal::bool_constant<true> transposed{};
    STEEL_PRAGMA_NO_UNROLL
    for (int k0 = 0; k0 < D; k0 += 32) {
        InTile at;
        STEEL_PRAGMA_UNROLL
        for (short fr = 0; fr < 2; ++fr) {
            STEEL_PRAGMA_UNROLL
            for (short fk = 0; fk < 2; ++fk) {
                thread auto& frag = at.frag_at(fr, fk);
                const int koff = k0 + int(fk) * 16;
                STEEL_PRAGMA_UNROLL
                for (short pr = 0; pr < 2; ++pr) {
                    const short q = fr * 2 + pr;
                    if constexpr (FULL) {
                        const float4 v = *reinterpret_cast<const device float4*>(feed.ptr[q] + koff);
                        const float iv = feed.inv[q];
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 4; ++e)
                            frag[pr * 4 + e] = static_cast<MT>(1.0f * (v[e] * iv));
                    } else if (feed.real[q]) {
                        const float4 v = *reinterpret_cast<const device float4*>(feed.ptr[q] + koff);
                        const float iv = feed.inv[q];
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 4; ++e)
                            frag[pr * 4 + e] = static_cast<MT>(1.0f * (v[e] * iv));
                    } else {
                        STEEL_PRAGMA_UNROLL
                        for (short e = 0; e < 4; ++e)
                            frag[pr * 4 + e] = MT(0);
                    }
                }
            }
        }
        InTile wt;
        wt.load(dw_half + k0, 2 * D);
        tile_matmad_nax(acc, at, as_stored, wt, transposed);
    }
}

// END _DOWN_HEADER

// MARK: - CONTROLLER_DOWN_NAX

    // Template constants: MT (bfloat16_t, half, or float), D (hidden width, multiple of 64),
    // NS, SRC, NM, MSG.
    // Inputs: x (rows, NS, D) float32, msg (rows, NM, D) float32, inv (rows, 2) float32,
    //         dw (64, 2*D) MT.
    // Output: state (rows, 64) MT.
    enum : int { BM_DOWN = 32, RANK_NAX = 64 };
    const int rows = int(x_shape[0]);
    const int own_row = int(threadgroup_position_in_grid.y) * BM_DOWN;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_col = 32 * int(sg);
    const int live_rows = min(32, rows - own_row);
    if (live_rows <= 0)
        return;

    const short2 place = BaseNAXFrag::get_coord();
    MtplxRowFeed x_feed;
    MtplxRowFeed m_feed;
    STEEL_PRAGMA_UNROLL
    for (short q = 0; q < 4; ++q) {
        const int lr = int(q >> 1) * 16 + int(q & 1) * 8 + int(place.y);
        const bool ok = lr < live_rows;
        x_feed.real[q] = ok;
        m_feed.real[q] = ok;
        const int gr = own_row + (ok ? lr : 0);
        x_feed.ptr[q] = x + (size_t(gr) * uint(NS) + uint(SRC)) * uint(D) + size_t(place.x);
        m_feed.ptr[q] = msg + (size_t(gr) * uint(NM) + uint(MSG)) * uint(D) + size_t(place.x);
        const size_t inv_off = size_t(gr) * 2u;
        const float2 iv = ok ? float2(inv[inv_off], inv[inv_off + 1u]) : float2(0.0f);
        x_feed.inv[q] = iv.x;
        m_feed.inv[q] = iv.y;
    }

    NAXTile<float, 2, 2> acc;
    acc.clear();

    const device MT* dw_base = dw + size_t(own_col) * (2u * uint(D));
    device MT* st_dst = state + size_t(own_row) * RANK_NAX + own_col;
    if (live_rows == 32) {
        mtplx_down_accum_half<MT, D, true>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, true>(acc, m_feed, dw_base + D);
        acc.store(st_dst, RANK_NAX);
    } else {
        mtplx_down_accum_half<MT, D, false>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, false>(acc, m_feed, dw_base + D);
        acc.store_rows(st_dst, RANK_NAX, short(live_rows));
    }

// END CONTROLLER_DOWN_NAX

// MARK: - CONTROLLER_DOWN_NAX_3

    // Template constants: MT (bfloat16_t, half, or float), D (hidden width, multiple of 64), NS, NM.
    // Inputs: x (rows, NS, D) float32, msg (rows, NM, D) float32, inv (rows, 6) float32,
    //         dw0/dw1/dw2 (64, 2*D) MT.
    // Outputs: s0/s1/s2 (rows, 64) MT.
    enum : int { BM_DOWN = 32, RANK_NAX = 64 };
    const int rows = int(x_shape[0]);
    const uint ctrl = threadgroup_position_in_grid.x;
    const int own_row = int(threadgroup_position_in_grid.y) * BM_DOWN;
    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const int own_col = 32 * int(sg);
    const int live_rows = min(32, rows - own_row);
    if (ctrl >= 3u || live_rows <= 0)
        return;

    const uint src = NS == 1 ? 0u : ctrl;
    const device MT* dw_ptr = ctrl == 0u ? dw0 : (ctrl == 1u ? dw1 : dw2);
    device MT* st_ptr = ctrl == 0u ? s0 : (ctrl == 1u ? s1 : s2);

    const short2 place = BaseNAXFrag::get_coord();
    MtplxRowFeed x_feed;
    MtplxRowFeed m_feed;
    STEEL_PRAGMA_UNROLL
    for (short q = 0; q < 4; ++q) {
        const int lr = int(q >> 1) * 16 + int(q & 1) * 8 + int(place.y);
        const bool ok = lr < live_rows;
        x_feed.real[q] = ok;
        m_feed.real[q] = ok;
        const int gr = own_row + (ok ? lr : 0);
        x_feed.ptr[q] = x + (size_t(gr) * uint(NS) + src) * uint(D) + size_t(place.x);
        m_feed.ptr[q] = msg + (size_t(gr) * uint(NM) + ctrl) * uint(D) + size_t(place.x);
        const size_t inv_off = size_t(gr) * 6u + size_t(ctrl) * 2u;
        const float2 iv = ok ? float2(inv[inv_off], inv[inv_off + 1u]) : float2(0.0f);
        x_feed.inv[q] = iv.x;
        m_feed.inv[q] = iv.y;
    }

    NAXTile<float, 2, 2> acc;
    acc.clear();

    const device MT* dw_base = dw_ptr + size_t(own_col) * (2u * uint(D));
    device MT* st_dst = st_ptr + size_t(own_row) * RANK_NAX + own_col;
    if (live_rows == 32) {
        mtplx_down_accum_half<MT, D, true>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, true>(acc, m_feed, dw_base + D);
        acc.store(st_dst, RANK_NAX);
    } else {
        mtplx_down_accum_half<MT, D, false>(acc, x_feed, dw_base);
        mtplx_down_accum_half<MT, D, false>(acc, m_feed, dw_base + D);
        acc.store_rows(st_dst, RANK_NAX, short(live_rows));
    }

// END CONTROLLER_DOWN_NAX_3
