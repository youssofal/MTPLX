// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of v3_gqa_paged_attend.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _NAX_CORE

    constexpr int BK_TILE = 32;
    constexpr int D_SPLITS = D / D_SEG;
    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int bz = int(threadgroup_position_in_grid.z);
    const int ds = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;

    constexpr int M_TOTAL = GQA * W;
    constexpr int Q_BLOCKS = (M_TOTAL + 15) / 16;
    const int b = bz / Q_BLOCKS;
    const int qb = bz - b * Q_BLOCKS;
    const int m_base = qb * 16;
    const int n_splits = int(threadgroups_per_grid.x);

    const int valid_len = int(seq_lens[b]);
    const int prefix_len = metal::max(0, valid_len - W);
    const int page_size = DIM_MAJOR_V ? int(v_pages_shape[3]) : int(k_pages_shape[2]);
    const int max_pages = int(page_table_shape[1]);

    // Cooperative-tensor lane map for 16x32 NAX tile:
    // Each lane owns rows (fm, fm + 8) and 4 contiguous columns (fn .. fn + 3) per 16-wide half.
    const short fm = short(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const short fn = short((((lane >> 2) & 2u) | (lane & 1u)) * 4u);
    const int ra = int(fm);
    const int rb = int(fm) + 8;
    const int ma = m_base + ra;
    const int mb = m_base + rb;
    const bool oka = (ma < M_TOTAL);
    const bool okb = (mb < M_TOTAL);
    const int q_row[2] = {oka ? (ma % W) : 0, okb ? (mb % W) : 0};

    uint tmask[2] = {0u, 0u};
    if constexpr (HAS_TREE_MASK) {
        if (oka) tmask[0] = tree_mask[b * W + q_row[0]];
        if (okb) tmask[1] = tree_mask[b * W + q_row[1]];
    } else {
        (void)tree_mask;
    }

    // Shared TG workspace <= 12 KiB even for D=256 (D_SPLITS=2, D_SEG=128):
    //   - q_tg: [D_SPLITS][16 * D_SEG] T -> <= 8 KiB
    //   - exch: [2][32 * 16] float -> 4 KiB (only used for D_SPLITS == 2 score sum)
    threadgroup T q_tg[D_SPLITS][16 * D_SEG];
    threadgroup float exch[D_SPLITS > 1 ? 2 : 1][D_SPLITS > 1 ? (32 * 16) : 1];

    // Stage packed 16 x D_SEG query block into threadgroup memory once before KV walk.
    const int d_off = ds * D_SEG;
    for (int idx = int(lane); idx < 16 * D_SEG; idx += 32) {
        const int r_loc = idx / D_SEG;
        const int d_loc = idx - r_loc * D_SEG;
        const int m_idx = m_base + r_loc;
        T qv = T(0);
        if (m_idx < M_TOTAL) {
            const int qh = kv_head * GQA + (m_idx / W);
            const int qr = m_idx % W;
            qv = q[int64_t(b) * q_strides[0]
                 + int64_t(qh) * q_strides[1]
                 + int64_t(qr) * q_strides[2]
                 + int64_t(d_off + d_loc) * q_strides[3]];
        }
        q_tg[ds][idx] = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;
    using ttensor = metal::tensor<threadgroup T, ext2, metal::tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK_TILE, D_SEG, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, D_SEG, BK_TILE, false, DIM_MAJOR_V, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    ttensor tQ_tg(q_tg[ds], ext2{D_SEG, 16}, str2{1, D_SEG});
    auto Qc = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    Qc.load(tQ_tg.template slice<D_SEG, 16>(0, 0));

    using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
    using kslice_t = decltype(dtensor(const_cast<device T*>(k_pages), ext2{D_SEG, BK_TILE}, str2{1, D})
                              .template slice<D_SEG, BK_TILE>(0, 0));
    using pct_t = decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>(
        metal::declval<thread decltype(qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
    using vslice_t = decltype(dtensor(const_cast<device T*>(v_pages),
                                      ext2{DIM_MAJOR_V ? BK_TILE : D_SEG, DIM_MAJOR_V ? D_SEG : BK_TILE},
                                      str2{1, DIM_MAJOR_V ? 32 : D})
                              .template slice<DIM_MAJOR_V ? BK_TILE : D_SEG, DIM_MAJOR_V ? D_SEG : BK_TILE>(0, 0));
    auto Oc = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, vslice_t, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
        Oc[i] = 0.0f;
    }

    // Split logical range [0 .. valid_len) across n_splits lock-free partitions.
    const int raw_chunk = (valid_len + n_splits - 1) / n_splits;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int k_beg = split * chunk_c;
    const int k_end = metal::min(k_beg + chunk_c, valid_len);

    const float scale_log2 = as_type<float>(uint(SCALE_LOG2));
    float m[2] = {-INFINITY, -INFINITY};
    float den[2] = {0.0f, 0.0f};

    const int64_t kp_s0 = k_pages_strides[0];
    const int64_t kp_s1 = k_pages_strides[1];
    const int64_t kp_s2 = k_pages_strides[2];
    const int64_t kp_s3 = k_pages_strides[3];
    const int64_t vp_s0 = v_pages_strides[0];
    const int64_t vp_s1 = v_pages_strides[1];
    const int64_t vp_s2 = v_pages_strides[2];
    const int64_t vp_s3 = v_pages_strides[3];

    for (int tok = k_beg; tok < k_end; ) {
        const int log_page = tok / page_size;
        const int in_page = tok - log_page * page_size;
        const int phys_page = int(page_table[b * max_pages + log_page]);
        const int page_avail = metal::min(page_size - in_page, k_end - tok);
        const int tile_len = metal::min(BK_TILE, page_avail);
        const bool is_full = (tile_len == BK_TILE);
        const bool is_interior = is_full && ((tok + BK_TILE) <= prefix_len);

        const device T* k_ptr = k_pages
            + int64_t(phys_page) * kp_s0
            + int64_t(kv_head) * kp_s1
            + int64_t(in_page) * kp_s2
            + int64_t(d_off) * kp_s3;
        dtensor tK(const_cast<device T*>(k_ptr), ext2{D_SEG, tile_len}, str2{int32_t(kp_s3), int32_t(kp_s2)});

        auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
        if (is_full) {
            auto ks = tK.template slice<D_SEG, BK_TILE>(0, 0);
            qk_op.run(Qc, ks, Sc);
        } else {
            auto ks = tK.slice(0, 0);
            qk_op.run(Qc, ks, Sc);
        }

        // For D = 256 (D_SPLITS == 2), combine both 128-dim half-dot scores across the 2 simdgroups.
        if constexpr (D_SPLITS > 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                exch[ds][int(lane) * 16 + i] = Sc[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int other = 1 - ds;
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                Sc[i] += exch[other][int(lane) * 16 + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float tile_max[2] = {-INFINITY, -INFINITY};
        if (is_interior) {
            // Mask-free interior fast path (Class C): zero causal/tree branches or bounds checks.
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const float e = okr ? (Sc[i] * scale_log2) : -INFINITY;
                Sc[i] = e;
                tile_max[h] = metal::max(tile_max[h], e);
            }
        } else {
            // Boundary / partial-page / causal-or-tree tail path.
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const int k_local = (i >> 3) * 16 + int(fn) + (i & 3);
                float e = -INFINITY;
                if (okr && k_local < tile_len) {
                    const int k_pos = tok + k_local;
                    bool vis = false;
                    if constexpr (HAS_TREE_MASK) {
                        if (k_pos < prefix_len) {
                            vis = true;
                        } else if (k_pos < valid_len) {
                            vis = (((tmask[h] >> uint(k_pos - prefix_len)) & 1u) != 0u);
                        }
                    } else {
                        vis = (k_pos <= (prefix_len + q_row[h]));
                    }
                    if (vis) {
                        e = Sc[i] * scale_log2;
                    }
                }
                Sc[i] = e;
                tile_max[h] = metal::max(tile_max[h], e);
            }
        }

        float m_new[2];
        float alpha[2];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
            tile_max[r] = metal::max(tile_max[r], simd_shuffle_xor(tile_max[r], 1));
            tile_max[r] = metal::max(tile_max[r], simd_shuffle_xor(tile_max[r], 8));
            m_new[r] = metal::max(m[r], tile_max[r]);
            if (m[r] == -INFINITY) {
                alpha[r] = (m_new[r] == -INFINITY) ? 1.0f : 0.0f;
            } else if (m_new[r] == m[r]) {
                alpha[r] = 1.0f;
            } else {
                alpha[r] = metal::fast::exp2(m[r] - m_new[r]);
            }
            m[r] = m_new[r];
        }

        float sum[2] = {0.0f, 0.0f};
        auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < BK_TILE / 2; ++i) {
            const int h = (i >> 2) & 1;
            const float s_val = Sc[i];
            const float p = (s_val == -INFINITY || m_new[h] == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(s_val - m_new[h]);
            Ph[i] = T(p);
            sum[h] += p;
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
            sum[r] += simd_shuffle_xor(sum[r], 1);
            sum[r] += simd_shuffle_xor(sum[r], 8);
            den[r] = metal::fma(den[r], alpha[r], sum[r]);
        }

        // Lazy-rescale (Class C): skip O scaling completely whenever running max did not grow.
        if (!simd_all((alpha[0] == 1.0f) && (alpha[1] == 1.0f))) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < D_SEG / 2; ++i) {
                Oc[i] *= alpha[(i >> 2) & 1];
            }
        }

        auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
        if constexpr (DIM_MAJOR_V) {
            const device T* v_ptr = v_pages
                + int64_t(phys_page) * vp_s0
                + int64_t(kv_head) * vp_s1
                + int64_t(d_off) * vp_s2
                + int64_t(in_page) * vp_s3;
            dtensor tV(const_cast<device T*>(v_ptr), ext2{tile_len, D_SEG}, str2{int32_t(vp_s3), int32_t(vp_s2)});
            if (is_full) {
                auto vs = tV.template slice<BK_TILE, D_SEG>(0, 0);
                pv_op.run(Pc, vs, Oc);
            } else {
                auto vs = tV.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        } else {
            const device T* v_ptr = v_pages
                + int64_t(phys_page) * vp_s0
                + int64_t(kv_head) * vp_s1
                + int64_t(in_page) * vp_s2
                + int64_t(d_off) * vp_s3;
            dtensor tV(const_cast<device T*>(v_ptr), ext2{D_SEG, tile_len}, str2{int32_t(vp_s3), int32_t(vp_s2)});
            if (is_full) {
                auto vs = tV.template slice<D_SEG, BK_TILE>(0, 0);
                pv_op.run(Pc, vs, Oc);
            } else {
                auto vs = tV.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        }

        tok += tile_len;
    }

// END _NAX_CORE

// MARK: - _NAX_EPILOGUE_DIRECT

    // Direct epilogue (split_kv == 1): normalize into q_tg[ds] (16 x D_SEG of T) and scatter
    // strictly active rows m_idx < M_TOTAL to OUT [B, Hq, W, D].
    const float inv[2] = {
        (den[0] > 0.0f) ? (1.0f / den[0]) : 0.0f,
        (den[1] > 0.0f) ? (1.0f / den[1]) : 0.0f,
    };
    auto Oh = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, vslice_t, T>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < D_SEG / 2; ++i) {
        Oh[i] = static_cast<T>(Oc[i] * inv[(i >> 2) & 1]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto os = tQ_tg.template slice<D_SEG, 16>(0, 0);
        Oh.store(os);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < 16 * D_SEG; idx += 32) {
        const int r_loc = idx / D_SEG;
        const int d_loc = idx - r_loc * D_SEG;
        const int m_idx = m_base + r_loc;
        if (m_idx < M_TOTAL) {
            const int qh = kv_head * GQA + (m_idx / W);
            const int qr = m_idx % W;
            const size_t at = ((size_t(b) * size_t(kv_head * 0 + GQA * int(k_pages_shape[1])) + size_t(qh))
                               * size_t(W) + size_t(qr)) * size_t(D) + size_t(d_off + d_loc);
            out[at] = q_tg[ds][idx];
        }
    }

// END _NAX_EPILOGUE_DIRECT

// MARK: - _NAX_EPILOGUE_SPLIT

    // Lock-free split-KV epilogue (split_kv > 1): scatter FP32 Oc via compact 16x32 TG chunks
    // (<= 4 KiB total) to PART_O [B, NSPLITS, Hq, W, D] and write float2(m, den) to PART_ML.
    const int Hq = GQA * int(k_pages_shape[1]);
    const size_t split_base = (size_t(b) * size_t(n_splits) + size_t(split)) * size_t(Hq) * size_t(W);

    // Cooperative store Oc in 32-column chunks into o_tg[ds] (each chunk = 16x32 floats = 2 KiB).
    // Note: Oc holds D_SEG columns; in NAX cooperative layout, store Oc to o_tg via direct
    // lane-indexed scatter matching NAX's (fm, fn) fragment coordinates!
    // Each lane owns 2 rows (ra=fm, rb=fm+8) and 4 cols per 16-wide sub-block:
    // element i in [0 .. D_SEG/2 - 1] maps to row h=(i>>2)&1, col=(i>>3)*16 + fn + (i&3).
    #pragma clang loop unroll(full)
    for (int i = 0; i < D_SEG / 2; ++i) {
        const int h = (i >> 2) & 1;
        const bool okr = (h != 0) ? okb : oka;
        if (okr) {
            const int m_idx = (h != 0) ? mb : ma;
            const int qh = kv_head * GQA + (m_idx / W);
            const int qr = m_idx % W;
            const int col = (i >> 3) * 16 + int(fn) + (i & 3);
            const size_t at = (split_base + size_t(qh) * size_t(W) + size_t(qr)) * size_t(D)
                            + size_t(d_off + col);
            part_o[at] = Oc[i];
        }
    }
    if (ds == 0 && fn == 0) {
        if (oka) {
            const int qh0 = kv_head * GQA + (ma / W);
            const int qr0 = ma % W;
            const size_t idx0 = split_base + size_t(qh0) * size_t(W) + size_t(qr0);
            *reinterpret_cast<device float2*>(part_ml + idx0 * 2u) =
                float2((den[0] > 0.0f) ? m[0] : -INFINITY, den[0]);
        }
        if (okb) {
            const int qh1 = kv_head * GQA + (mb / W);
            const int qr1 = mb % W;
            const size_t idx1 = split_base + size_t(qh1) * size_t(W) + size_t(qr1);
            *reinterpret_cast<device float2*>(part_ml + idx1 * 2u) =
                float2((den[1] > 0.0f) ? m[1] : -INFINITY, den[1]);
        }
    }

// END _NAX_EPILOGUE_SPLIT

// MARK: - _SIMD_CORE

    constexpr int BK_TILE = 8;
    constexpr int D_CHUNK = 64;
    constexpr int N_DCHUNKS = D / D_CHUNK;
    constexpr int M_TOTAL = GQA * W;
    constexpr int Q_BLOCKS = (M_TOTAL + 7) / 8;
    constexpr int Z_GROUPS = (Q_BLOCKS + QB - 1) / QB;
    constexpr int NTHREADS = 32 * QB;

    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int bz = int(threadgroup_position_in_grid.z);
    const int b = bz / Z_GROUPS;
    const int zg = bz - b * Z_GROUPS;
    const int sgi = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const int n_splits = int(threadgroups_per_grid.x);
    const int Hkv = int(k_pages_shape[1]);
    const int Hq = GQA * Hkv;

    const int qb = zg * QB + sgi;
    const int m_base = qb * 8;
    const bool block_live = (m_base < M_TOTAL);

    const int valid_len = int(seq_lens[b]);
    const int prefix_len = metal::max(0, valid_len - W);
    const int page_size = DIM_MAJOR_V ? int(v_pages_shape[3]) : int(k_pages_shape[2]);
    const int max_pages = int(page_table_shape[1]);

    // Compact TG staging (<= 7 KiB total across all D in {64, 128, 256}):
    //   ks_vs_buf: 8 * 64 = 512 floats (2 KiB) for K chunk, 8 * 64 (2 KiB) for V chunk
    //   tile/prob/fac per simdgroup: 3 * QB * 64 floats <= 3 KiB
    threadgroup float ks[8 * D_CHUNK];
    threadgroup float vs[8 * D_CHUNK];
    threadgroup float tile_all[QB][64];
    threadgroup float prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup float* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    const float scale_log2 = as_type<float>(uint(SCALE_LOG2));

    // Load Q into per-simdgroup transposed simdgroup_float8x8 registers (qt[D/8]).
    simdgroup_float8x8 qt[D / 8];
    for (int dc = 0; dc < N_DCHUNKS; ++dc) {
        const int d_off = dc * D_CHUNK;
        for (int s2 = 0; s2 < QB; ++s2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int m_b2 = (zg * QB + s2) * 8;
            for (uint i = tid; i < uint(8 * D_CHUNK); i += uint(NTHREADS)) {
                const int qi2 = int(i / uint(D_CHUNK));
                const int dl = int(i - uint(qi2 * D_CHUNK));
                const int m_idx = m_b2 + qi2;
                float qv = 0.0f;
                if (m_idx < M_TOTAL) {
                    const int qh = kv_head * GQA + (m_idx / W);
                    const int qr = m_idx % W;
                    qv = scale_log2 * float(
                        q[int64_t(b) * q_strides[0]
                        + int64_t(qh) * q_strides[1]
                        + int64_t(qr) * q_strides[2]
                        + int64_t(d_off + dl) * q_strides[3]]
                    );
                }
                ks[i] = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s2 == sgi) {
                #pragma clang loop unroll(full)
                for (int blk = 0; blk < D_CHUNK / 8; ++blk) {
                    simdgroup_load(qt[dc * (D_CHUNK / 8) + blk], ks + 8 * blk, D_CHUNK, ulong2(0, 0), true);
                }
            }
        }
    }

    simdgroup_float8x8 acc_o[D / 8];
    #pragma clang loop unroll(full)
    for (int b_i = 0; b_i < D / 8; ++b_i) {
        acc_o[b_i] = simdgroup_float8x8(0.0f);
    }

    const uint qi = lane >> 2;
    const uint kp2 = 2u * (lane & 3u);
    const int my_m = m_base + int(qi);
    const bool my_ok = (my_m < M_TOTAL);
    const int my_row = my_ok ? (my_m % W) : 0;
    uint my_tmask = 0u;
    if (HAS_TREE_MASK) {
        if (my_ok) my_tmask = tree_mask[b * W + my_row];
    } else {
        (void)tree_mask;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    const int raw_chunk = (valid_len + n_splits - 1) / n_splits;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int k_beg = split * chunk_c;
    const int k_end = metal::min(k_beg + chunk_c, valid_len);

    const int64_t kp_s0 = k_pages_strides[0];
    const int64_t kp_s1 = k_pages_strides[1];
    const int64_t kp_s2 = k_pages_strides[2];
    const int64_t kp_s3 = k_pages_strides[3];
    const int64_t vp_s0 = v_pages_strides[0];
    const int64_t vp_s1 = v_pages_strides[1];
    const int64_t vp_s2 = v_pages_strides[2];
    const int64_t vp_s3 = v_pages_strides[3];

    for (int tok = k_beg; tok < k_end; ) {
        const int log_page = tok / page_size;
        const int in_page = tok - log_page * page_size;
        const int phys_page = int(page_table[b * max_pages + log_page]);
        const int page_avail = metal::min(page_size - in_page, k_end - tok);
        const int tile_len = metal::min(BK_TILE, page_avail);
        const bool is_full = (tile_len == BK_TILE);
        const bool is_interior = is_full && ((tok + BK_TILE) <= prefix_len);

        const device T* k_page_base = k_pages + int64_t(phys_page) * kp_s0 + int64_t(kv_head) * kp_s1;
        const device T* v_page_base = v_pages + int64_t(phys_page) * vp_s0 + int64_t(kv_head) * vp_s1;

        // 1. Score S^T = K_tile @ Q^T accumulated across D_CHUNK chunks.
        simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
        for (int dc = 0; dc < N_DCHUNKS; ++dc) {
            const int d_off = dc * D_CHUNK;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < uint(8 * D_CHUNK); i += uint(NTHREADS)) {
                const int kt = int(i / uint(D_CHUNK));
                const int dl = int(i - uint(kt * D_CHUNK));
                float kv = 0.0f;
                if (kt < tile_len) {
                    kv = float(k_page_base[int64_t(in_page + kt) * kp_s2 + int64_t(d_off + dl) * kp_s3]);
                }
                ks[i] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                #pragma clang loop unroll(full)
                for (int blk = 0; blk < D_CHUNK / 8; ++blk) {
                    simdgroup_float8x8 kb;
                    simdgroup_load(kb, ks + 8 * blk, D_CHUNK);
                    simdgroup_multiply_accumulate(s_t, kb, qt[dc * (D_CHUNK / 8) + blk], s_t);
                }
            }
        }

        // 2. Online softmax + lazy rescale.
        bool skip_scale = true;
        if (block_live) {
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float e0 = -INFINITY;
            float e1 = -INFINITY;
            if (is_interior) {
                if (my_ok) {
                    e0 = tl[kp2 * 8u + qi];
                    e1 = tl[(kp2 + 1u) * 8u + qi];
                }
            } else if (my_ok) {
                for (int pair = 0; pair < 2; ++pair) {
                    const int k_local = int(kp2) + pair;
                    if (k_local < tile_len) {
                        const int k_pos = tok + k_local;
                        bool vis = false;
                        if (HAS_TREE_MASK) {
                            if (k_pos < prefix_len) {
                                vis = true;
                            } else if (k_pos < valid_len) {
                                vis = (((my_tmask >> uint(k_pos - prefix_len)) & 1u) != 0u);
                            }
                        } else {
                            vis = (k_pos <= (prefix_len + my_row));
                        }
                        if (vis) {
                            if (pair == 0) e0 = tl[kp2 * 8u + qi];
                            else e1 = tl[(kp2 + 1u) * 8u + qi];
                        }
                    }
                }
            }

            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            float alpha = 1.0f;
            if (m_run == -INFINITY) {
                alpha = (m_new == -INFINITY) ? 1.0f : 0.0f;
            } else if (m_new != m_run) {
                alpha = metal::fast::exp2(m_run - m_new);
            }
            const float p0 = (e0 == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::fast::exp2(e0 - m_new);
            const float p1 = (e1 == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::fast::exp2(e1 - m_new);
            float part_sum = p0 + p1;
            part_sum += simd_shuffle_xor(part_sum, ushort(1));
            part_sum += simd_shuffle_xor(part_sum, ushort(2));
            l_run = metal::fma(l_run, alpha, part_sum);
            m_run = m_new;
            pt[qi * 8u + kp2] = p0;
            pt[qi * 8u + kp2 + 1u] = p1;
            skip_scale = simd_all(alpha == 1.0f);
            if (!skip_scale) {
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Accumulate O += P @ V across D_CHUNK chunks (DIM_MAJOR_V uses coalesced loads + HW transpose).
        simdgroup_float8x8 p8, f8;
        if (block_live) {
            simdgroup_load(p8, pt, 8);
            if (!skip_scale) {
                simdgroup_load(f8, fc, 8);
            }
        }
        for (int dc = 0; dc < N_DCHUNKS; ++dc) {
            const int d_off = dc * D_CHUNK;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (DIM_MAJOR_V) {
                // Coalesced loads along page_size (innermost stride vp_s3 == 1):
                // store vs as [D_CHUNK, 8] so simdgroup_load(..., transpose=true) yields [8, 8].
                for (uint i = tid; i < uint(D_CHUNK * 8); i += uint(NTHREADS)) {
                    const int dl = int(i >> 3);
                    const int vt = int(i & 7u);
                    float vv = 0.0f;
                    if (vt < tile_len) {
                        vv = float(v_page_base[int64_t(d_off + dl) * vp_s2 + int64_t(in_page + vt) * vp_s3]);
                    }
                    vs[i] = vv;
                }
            } else {
                // Token-major V: coalesced loads along D (vp_s3 == 1) into vs [8, D_CHUNK].
                for (uint i = tid; i < uint(8 * D_CHUNK); i += uint(NTHREADS)) {
                    const int vt = int(i / uint(D_CHUNK));
                    const int dl = int(i - uint(vt * D_CHUNK));
                    float vv = 0.0f;
                    if (vt < tile_len) {
                        vv = float(v_page_base[int64_t(in_page + vt) * vp_s2 + int64_t(d_off + dl) * vp_s3]);
                    }
                    vs[i] = vv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                #pragma clang loop unroll(full)
                for (int blk = 0; blk < D_CHUNK / 8; ++blk) {
                    simdgroup_float8x8 vb;
                    if (DIM_MAJOR_V) {
                        simdgroup_load(vb, vs + (8 * blk) * 8, 8, ulong2(0, 0), true);
                    } else {
                        simdgroup_load(vb, vs + 8 * blk, D_CHUNK);
                    }
                    const int ob = dc * (D_CHUNK / 8) + blk;
                    if (!skip_scale) {
                        acc_o[ob].thread_elements()[0] *= f8.thread_elements()[0];
                        acc_o[ob].thread_elements()[1] *= f8.thread_elements()[1];
                    }
                    simdgroup_multiply_accumulate(acc_o[ob], p8, vb, acc_o[ob]);
                }
            }
        }

        tok += tile_len;
    }

// END _SIMD_CORE

// MARK: - _SIMD_EPILOGUE_DIRECT

    if (!block_live) return;
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (int blk = 0; blk < D / 8; ++blk) {
        simdgroup_store(acc_o[blk], tl, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_ok) {
            const int qh = kv_head * GQA + (my_m / W);
            const int qr = my_m % W;
            const size_t base = ((size_t(b) * size_t(Hq) + size_t(qh)) * size_t(W) + size_t(qr)) * size_t(D)
                              + size_t(blk * 8);
            out[base + kp2] = static_cast<T>(tl[qi * 8u + kp2] * inv_l);
            out[base + kp2 + 1u] = static_cast<T>(tl[qi * 8u + kp2 + 1u] * inv_l);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

// END _SIMD_EPILOGUE_DIRECT

// MARK: - _SIMD_EPILOGUE_SPLIT

    if (!block_live) return;
    const size_t split_base = (size_t(b) * size_t(n_splits) + size_t(split)) * size_t(Hq) * size_t(W);
    for (int blk = 0; blk < D / 8; ++blk) {
        simdgroup_store(acc_o[blk], tl, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_ok) {
            const int qh = kv_head * GQA + (my_m / W);
            const int qr = my_m % W;
            const size_t base = (split_base + size_t(qh) * size_t(W) + size_t(qr)) * size_t(D)
                              + size_t(blk * 8);
            part_o[base + kp2] = tl[qi * 8u + kp2];
            part_o[base + kp2 + 1u] = tl[qi * 8u + kp2 + 1u];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if ((lane & 3u) == 0u && my_ok) {
        const int qh = kv_head * GQA + (my_m / W);
        const int qr = my_m % W;
        const size_t idx = split_base + size_t(qh) * size_t(W) + size_t(qr);
        *reinterpret_cast<device float2*>(part_ml + idx * 2u) =
            float2((l_run > 0.0f) ? m_run : -INFINITY, l_run);
    }

// END _SIMD_EPILOGUE_SPLIT

// MARK: - _MERGE_SOURCE

    // Lock-free cooperative log2-domain LSE merge across split_kv partitions.
    // Grid: (D * Hq, W, B); Threadgroup: (D, 1, 1) with D in {64, 128, 256}.
    constexpr int MAX_TG_SPLITS = 128;
    constexpr int NSG = (D + 31) / 32;
    const int hq = int(threadgroup_position_in_grid.x);
    const int qr = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int d = int(thread_position_in_threadgroup.x);
    if (d >= D) return;

    const int n_splits = int(part_ml_shape[1]);
    const int Hq = int(part_ml_shape[2]);
    const int W_rows = int(part_ml_shape[3]);
    const size_t stride_s = size_t(Hq) * size_t(W_rows);
    const size_t base_bh = (size_t(b) * size_t(n_splits)) * stride_s
                         + size_t(hq) * size_t(W_rows) + size_t(qr);

    threadgroup float tg_w[MAX_TG_SPLITS];
    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];

    float denom = 0.0f;
    float acc = 0.0f;

    if (n_splits <= MAX_TG_SPLITS && (D % 32) == 0) {
        const int sg = d >> 5;
        const int lane = d & 31;
        float local_m = -INFINITY;
        for (int s = d; s < n_splits; s += D) {
            local_m = metal::max(local_m, part_ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        local_m = simd_max(local_m);
        if (lane == 0) tg_m[sg] = local_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float big = -INFINITY;
        for (int g = 0; g < NSG; ++g) {
            big = metal::max(big, tg_m[g]);
        }

        float local_l = 0.0f;
        for (int s = d; s < n_splits; s += D) {
            const size_t ml_off = (base_bh + size_t(s) * stride_s) * 2u;
            const float2 ms(part_ml[ml_off], part_ml[ml_off + 1u]);
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            tg_w[s] = w;
            local_l = metal::fma(ms.y, w, local_l);
        }
        local_l = simd_sum(local_l);
        if (lane == 0) tg_l[sg] = local_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < NSG; ++g) {
            denom += tg_l[g];
        }
        for (int s = 0; s < n_splits; ++s) {
            const float w = tg_w[s];
            if (w != 0.0f) {
                acc = metal::fma(part_o[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    } else {
        float big = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            big = metal::max(big, part_ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        for (int s = 0; s < n_splits; ++s) {
            const size_t ml_off = (base_bh + size_t(s) * stride_s) * 2u;
            const float2 ms(part_ml[ml_off], part_ml[ml_off + 1u]);
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            if (w != 0.0f) {
                denom = metal::fma(ms.y, w, denom);
                acc = metal::fma(part_o[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    }

    const size_t at = ((size_t(b) * size_t(Hq) + size_t(hq)) * size_t(W_rows) + size_t(qr)) * size_t(D) + size_t(d);
    out[at] = static_cast<T>((denom > 0.0f) ? (acc / denom) : 0.0f);

// END _MERGE_SOURCE
