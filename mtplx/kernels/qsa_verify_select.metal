// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_verify_select.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SCORES_SOURCE

    // raw: [B, S, H, NB] float32, pos: [B] int32 (KV index of row 0 per batch),
    // divisor: [1] float32. out: [S, NB] (B==1) or [B, S, NB] (B>1) float32.
    const uint s = thread_position_in_grid.y;
    const uint batch = thread_position_in_grid.z;
    const uint S_ROWS = raw_shape[1];
    const uint nb = raw_shape[3];
    const uint stride = threads_per_grid.x;
    const int qpos = pos[batch] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const size_t row_idx = size_t(batch) * S_ROWS + s;
    const size_t raw_base = row_idx * HEADS * nb;
    const size_t out_base = row_idx * nb;
    for (uint b = thread_position_in_grid.x; b < nb; b += stride) {
        auto column = raw + raw_base + b;
        // MLX's small column reduce: +0, then the heads in order.
        float total = 0.0f;
        for (uint h = 0; h < HEADS; ++h) {
            float value = column[size_t(h) * nb];
            // MLX's Maximum for floats: a NaN passes through.
            float relu = metal::isnan(value) ? value : (value > 0.0f ? value : 0.0f);
            total = relu + total;
        }
#if QSA_DIVIDE == 1
        float score = metal::fast::divide(total, divisor[0]);
#elif QSA_DIVIDE == 2
        float score = total * metal::precise::divide(1.0f, divisor[0]);
#elif QSA_DIVIDE == 3
        float score = total * metal::fast::divide(1.0f, divisor[0]);
#else
        float score = metal::precise::divide(total, divisor[0]);
#endif
        float kept = (int(b) < visible) ? score : -INFINITY;
        float block = float(int(b));
#if QSA_FMA_TIE
        out[out_base + b] = metal::fma(-block, TIE, kept);
#else
        float tie = block * TIE;
        out[out_base + b] = kept - tie;
#endif
    }

// END _SCORES_SOURCE

// MARK: - _POOLED_SCORES_SOURCE

    // Fused BF16/FP16-direct pooled key scoring + ReLU + head sum + scale + causal mask + tie-break.
    // q: [B, S, H, D] (QT), pooled: [B, CAP, D] (KT), pos: [B] int32,
    // divisor: [1] float32, meta: [1] uint32 (nb).
    // out: [S, NB] (B==1) or [B, S, NB] (B>1) float32.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint batch = threadgroup_position_in_grid.y;
    const uint nb = meta[0];
    const uint cap = pooled_shape[1];
    const uint S_ROWS = q_shape[1];
    const int p0 = pos[batch];
    const int max_qpos = p0 + int(S_ROWS) - 1;
    const int max_visible = (max_qpos >= 0) ? ((max_qpos + 1) / RATIO) : 0;
    const float div_val = divisor[0];
    const uint tgs_x = threadgroups_per_grid.x;
    const uint total_tgs = (nb + BLOCKS_PER_TG - 1u) / BLOCKS_PER_TG;

#if STAGE_Q
    threadgroup float tg_q[STAGE_Q_ELEMS];
    const size_t q_batch_base = size_t(batch) * size_t(STAGE_Q_ELEMS);
    for (uint idx = tid; idx < STAGE_Q_ELEMS; idx += 256u) {
        tg_q[idx] = float(q[q_batch_base + size_t(idx)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    (void)tid;
#endif

    for (uint tg_x = threadgroup_position_in_grid.x; tg_x < total_tgs; tg_x += tgs_x) {
        const uint blk = tg_x * BLOCKS_PER_TG + sg;
        if (blk >= nb) {
            continue;
        }
        if (int(blk) >= max_visible) {
            // Block is invisible to every query row in this window: skip pooled DRAM load.
            if (lane == 0u) {
                for (uint s = 0u; s < S_ROWS; ++s) {
                    out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = -INFINITY;
                }
            }
            continue;
        }
        const device KT* k_ptr = pooled + (size_t(batch) * cap + blk) * D_DIM;
#if CACHE_K_REGS
        float k_reg[D_ITERS];
        for (uint it = 0u; it < D_ITERS; ++it) {
            const uint d = it * 32u + lane;
            k_reg[it] = (d < D_DIM) ? float(qvs_load_scalar_nt(k_ptr + d)) : 0.0f;
        }
#endif
        const float blk_f = float(int(blk));
        for (uint s = 0u; s < S_ROWS; ++s) {
            const int qpos = p0 + int(s);
            const int visible = (qpos >= 0) ? ((qpos + 1) / RATIO) : 0;
            if (int(blk) >= visible) {
                if (lane == 0u) {
                    out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = -INFINITY;
                }
                continue;
            }
            float total = 0.0f;
#if STAGE_Q
            const threadgroup float* q_row = tg_q + (s * HEADS) * D_DIM;
#else
            const device QT* q_row = q + ((size_t(batch) * S_ROWS + s) * HEADS) * D_DIM;
#endif
            for (uint h = 0u; h < HEADS; ++h) {
#if STAGE_Q
                const threadgroup float* q_h = q_row + h * D_DIM;
#else
                const device QT* q_h = q_row + size_t(h) * D_DIM;
#endif
                float acc = 0.0f;
                for (uint it = 0u; it < D_ITERS; ++it) {
                    const uint d = it * 32u + lane;
                    if (d < D_DIM) {
#if STAGE_Q
                        const float qv = q_h[d];
#else
                        const float qv = float(q_h[d]);
#endif
#if CACHE_K_REGS
                        acc = metal::fma(qv, k_reg[it], acc);
#else
                        acc = metal::fma(qv, float(qvs_load_scalar_nt(k_ptr + d)), acc);
#endif
                    }
                }
                float dot = simd_sum(acc);
                if (lane == 0u) {
                    float relu = metal::isnan(dot) ? dot : (dot > 0.0f ? dot : 0.0f);
                    total = relu + total;
                }
            }
            if (lane == 0u) {
#if QSA_DIVIDE == 1
                float score = metal::fast::divide(total, div_val);
#elif QSA_DIVIDE == 2
                float score = total * metal::precise::divide(1.0f, div_val);
#elif QSA_DIVIDE == 3
                float score = total * metal::fast::divide(1.0f, div_val);
#else
                float score = metal::precise::divide(total, div_val);
#endif
#if QSA_FMA_TIE
                float val = metal::fma(-blk_f, TIE, score);
#else
                float val = score - blk_f * TIE;
#endif
                out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = val;
            }
        }
    }

// END _POOLED_SCORES_SOURCE

// MARK: - _PAGED_POOLED_SCORES_SOURCE

    // Fused BF16/FP16-direct page-table-indexed pooled key scoring + ReLU + head sum + scale + causal mask + tie-break.
    // q: [B, S, H, D] (QT), pooled_pages: [NUM_PAGES, BLOCKS_PER_PAGE, D] (KT),
    // page_table: [B, MAX_PAGES] int32, pos: [B] int32, divisor: [1] float32, meta: [1] uint32 (nb).
    // out: [S, NB] (B==1) or [B, S, NB] (B>1) float32.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint batch = threadgroup_position_in_grid.y;
    const uint nb = meta[0];
    const uint blocks_per_page = pooled_pages_shape[1];
    const uint max_pages = page_table_shape[1];
    const uint S_ROWS = q_shape[1];
    const int p0 = pos[batch];
    const int max_qpos = p0 + int(S_ROWS) - 1;
    const int max_visible = (max_qpos >= 0) ? ((max_qpos + 1) / RATIO) : 0;
    const float div_val = divisor[0];
    const uint tgs_x = threadgroups_per_grid.x;
    const uint total_tgs = (nb + BLOCKS_PER_TG - 1u) / BLOCKS_PER_TG;

#if STAGE_Q
    threadgroup float tg_q[STAGE_Q_ELEMS];
    const size_t q_batch_base = size_t(batch) * size_t(STAGE_Q_ELEMS);
    for (uint idx = tid; idx < STAGE_Q_ELEMS; idx += 256u) {
        tg_q[idx] = float(q[q_batch_base + size_t(idx)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    (void)tid;
#endif

    for (uint tg_x = threadgroup_position_in_grid.x; tg_x < total_tgs; tg_x += tgs_x) {
        const uint blk = tg_x * BLOCKS_PER_TG + sg;
        if (blk >= nb) {
            continue;
        }
        if (int(blk) >= max_visible) {
            if (lane == 0u) {
                for (uint s = 0u; s < S_ROWS; ++s) {
                    out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = -INFINITY;
                }
            }
            continue;
        }
        const uint lp = blk / blocks_per_page;
        const uint bp = blk - lp * blocks_per_page;
        const uint pp = (lp < max_pages) ? (uint)max(0, page_table[(size_t)batch * max_pages + lp]) : 0u;
        const device KT* k_ptr = pooled_pages + ((size_t)pp * blocks_per_page + bp) * D_DIM;
#if CACHE_K_REGS
        float k_reg[D_ITERS];
        for (uint it = 0u; it < D_ITERS; ++it) {
            const uint d = it * 32u + lane;
            k_reg[it] = (d < D_DIM) ? float(qvs_load_scalar_nt(k_ptr + d)) : 0.0f;
        }
#endif
        const float blk_f = float(int(blk));
        for (uint s = 0u; s < S_ROWS; ++s) {
            const int qpos = p0 + int(s);
            const int visible = (qpos >= 0) ? ((qpos + 1) / RATIO) : 0;
            if (int(blk) >= visible) {
                if (lane == 0u) {
                    out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = -INFINITY;
                }
                continue;
            }
            float total = 0.0f;
#if STAGE_Q
            const threadgroup float* q_row = tg_q + (s * HEADS) * D_DIM;
#else
            const device QT* q_row = q + ((size_t(batch) * S_ROWS + s) * HEADS) * D_DIM;
#endif
            for (uint h = 0u; h < HEADS; ++h) {
#if STAGE_Q
                const threadgroup float* q_h = q_row + h * D_DIM;
#else
                const device QT* q_h = q_row + size_t(h) * D_DIM;
#endif
                float acc = 0.0f;
                for (uint it = 0u; it < D_ITERS; ++it) {
                    const uint d = it * 32u + lane;
                    if (d < D_DIM) {
#if STAGE_Q
                        const float qv = q_h[d];
#else
                        const float qv = float(q_h[d]);
#endif
#if CACHE_K_REGS
                        acc = metal::fma(qv, k_reg[it], acc);
#else
                        acc = metal::fma(qv, float(qvs_load_scalar_nt(k_ptr + d)), acc);
#endif
                    }
                }
                float dot = simd_sum(acc);
                if (lane == 0u) {
                    float relu = metal::isnan(dot) ? dot : (dot > 0.0f ? dot : 0.0f);
                    total = relu + total;
                }
            }
            if (lane == 0u) {
#if QSA_DIVIDE == 1
                float score = metal::fast::divide(total, div_val);
#elif QSA_DIVIDE == 2
                float score = total * metal::precise::divide(1.0f, div_val);
#elif QSA_DIVIDE == 3
                float score = total * metal::fast::divide(1.0f, div_val);
#else
                float score = metal::precise::divide(total, div_val);
#endif
#if QSA_FMA_TIE
                float val = metal::fma(-blk_f, TIE, score);
#else
                float val = score - blk_f * TIE;
#endif
                out[(size_t(batch) * S_ROWS + s) * size_t(nb) + blk] = val;
            }
        }
    }

// END _PAGED_POOLED_SCORES_SOURCE

// MARK: - _POOLED_SCORES_NAX_SOURCE

    // Fused 1-launch Metal 4.0 MPP NAX pooled-key scorer (KT x KT -> float32)
    // + ReLU + ascending head sum + scale + causal mask + tie-break.
    // q: [B, S_TOTAL, HEADS, D_DIM] (QT in {float, bfloat, half}),
    // pooled: [B, CAP, D_DIM] (KT in {bfloat, half}, read-only direct device tensor),
    // pos: [B] int32, divisor: [1] float32, meta: [1] uint32 (nb).
    // out: [S_TOTAL, NB] (B==1) or [B, S_TOTAL, NB] (B>1) float32.
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint bid = threadgroup_position_in_grid.y;
#if Q_CHUNKS == 1
    const uint batch = bid;
    constexpr uint s_base = 0u;
    constexpr uint s_count = S_TOTAL;
    constexpr uint qm_active = S_TOTAL * HEADS;
    constexpr uint active_qt = (qm_active + 15u) >> 4;
#else
    const uint batch = bid / Q_CHUNKS;
    const uint q_chunk = bid - batch * Q_CHUNKS;
    const uint s_base = q_chunk * S_CHUNK;
    const uint s_rem = (s_base < S_TOTAL) ? (S_TOTAL - s_base) : 0u;
    const uint s_count = (s_rem < S_CHUNK) ? s_rem : S_CHUNK;
    if (s_count == 0u) {
        return;
    }
    const uint qm_active = s_count * HEADS;
    const uint active_qt = (qm_active + 15u) >> 4;
#endif

    const uint nb = meta[0];
    const uint cap = pooled_shape[1];
    const int p0 = pos[batch];
    const int max_qpos = p0 + int(s_base + s_count) - 1;
    const int max_vis = (max_qpos >= 0) ? ((max_qpos + 1) / RATIO) : 0;
    const float div_val = divisor[0];
    const uint n_block_tiles = (nb + 31u) >> 5;
    constexpr uint QM_MAX = S_CHUNK * HEADS;
    constexpr uint QM_TILES = (QM_MAX + 15u) >> 4;
    constexpr uint QM_PAD = QM_TILES * 16u;

    threadgroup KT tg_q[QM_PAD * D_DIM];
    threadgroup float tg_dots[NUM_SG * 512u];
    static_assert(
        (sizeof(tg_q) + sizeof(tg_dots)) <= 28672u,
        "qsa pooled NAX threadgroup SRAM exceeded 28 KiB ceiling"
    );

    const size_t q_base = (size_t(batch) * size_t(S_TOTAL) + size_t(s_base))
        * size_t(HEADS) * size_t(D_DIM);
    for (uint idx = tid; idx < QM_PAD * D_DIM; idx += TG_THREADS) {
        const uint r = idx / D_DIM;
        const uint d = idx - r * D_DIM;
        tg_q[idx] = (r < qm_active) ? KT(q[q_base + size_t(r) * size_t(D_DIM) + d]) : KT(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 32,
        false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;
    threadgroup float* my_dots = tg_dots + sg * 512u;
    const device KT* pool_b = pooled + size_t(batch) * size_t(cap) * size_t(D_DIM);

    const uint tg_stride = threadgroups_per_grid.x;
    for (uint tg_x = threadgroup_position_in_grid.x; ; tg_x += tg_stride) {
        const uint tile_idx = tg_x * NUM_SG + sg;
        if (tile_idx >= n_block_tiles) {
            break;
        }
        const uint b0 = tile_idx * 32u;
        const uint blk = b0 + lane;
        if (int(b0) >= max_vis) {
            if (blk < nb) {
                for (uint ls = 0u; ls < s_count; ++ls) {
                    const size_t row = size_t(batch) * size_t(S_TOTAL) + size_t(s_base + ls);
                    out[row * size_t(nb) + blk] = -INFINITY;
                }
            }
            continue;
        }

        float row_acc[S_CHUNK];
        #pragma unroll
        for (uint ls = 0u; ls < S_CHUNK; ++ls) {
            row_acc[ls] = 0.0f;
        }

        if (b0 + 32u <= cap) {
            // Read-only MPP view over pooled keys (never written; AIR stays read-only).
            auto tK_dev = tensor<device KT, extents<int, D_DIM, 32>, tensor_inline>(
                const_cast<device KT*>(pool_b + size_t(b0) * size_t(D_DIM)),
                extents<int, D_DIM, 32>());
            for (uint qt = 0u; qt < active_qt; ++qt) {
                auto tQ = tensor<threadgroup KT, extents<int, D_DIM, 16>, tensor_inline>(
                    tg_q + qt * 16u * D_DIM, extents<int, D_DIM, 16>());
                auto sQ0 = tQ.template slice<32, 16>(0, 0);
                auto sK0 = tK_dev.template slice<32, 32>(0, 0);
                auto ct = mm.template get_destination_cooperative_tensor<
                    metal::remove_addrspace_t<decltype(sQ0)>,
                    metal::remove_addrspace_t<decltype(sK0)>,
                    float>();
                #pragma unroll
                for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) {
                        ct[i] = 0.0f;
                    }
                }
                #pragma unroll
                for (uint k0 = 0u; k0 < D_DIM; k0 += 32u) {
                    auto sQ = tQ.template slice<32, 16>(int(k0), 0);
                    auto sK = tK_dev.template slice<32, 32>(int(k0), 0);
                    mm.run(sQ, sK, ct);
                }
                #pragma unroll
                for (uint16_t i = 0u; i < ct.get_capacity(); ++i) {
                    if (ct.is_valid_element(i)) {
                        const auto coord = ct.get_multidimensional_index(i);
                        my_dots[uint(coord[1]) * 32u + uint(coord[0])] = ct[i];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint m_base = qt * 16u;
                #pragma unroll
                for (uint lm = 0u; lm < 16u; ++lm) {
                    const uint gm = m_base + lm;
                    if (gm < qm_active) {
                        const float v = my_dots[lm * 32u + lane];
                        const float relu = metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f);
                        const uint ls = gm / HEADS;
                        row_acc[ls] = relu + row_acc[ls];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else if (blk < nb && int(blk) < max_vis) {
            const device KT* kp = pool_b + size_t(blk) * size_t(D_DIM);
            for (uint ls = 0u; ls < s_count; ++ls) {
                float tot = 0.0f;
                for (uint h = 0u; h < HEADS; ++h) {
                    const threadgroup KT* qp = tg_q + (ls * HEADS + h) * D_DIM;
                    float dot = 0.0f;
                    for (uint d = 0u; d < D_DIM; ++d) {
                        dot = metal::fma(float(qp[d]), float(kp[d]), dot);
                    }
                    const float relu = metal::isnan(dot) ? dot : (dot > 0.0f ? dot : 0.0f);
                    tot = relu + tot;
                }
                row_acc[ls] = tot;
            }
        }

        if (blk < nb) {
            const float blk_f = float(int(blk));
            #pragma unroll
            for (uint ls = 0u; ls < S_CHUNK; ++ls) {
                if (ls >= s_count) {
                    break;
                }
                const uint s = s_base + ls;
                const int qpos = p0 + int(s);
                const int vis = (qpos >= 0) ? ((qpos + 1) / RATIO) : 0;
                float val = -INFINITY;
                if (int(blk) < vis) {
                    const float total = row_acc[ls];
#if QSA_DIVIDE == 1
                    const float score = metal::fast::divide(total, div_val);
#elif QSA_DIVIDE == 2
                    const float score = total * metal::precise::divide(1.0f, div_val);
#elif QSA_DIVIDE == 3
                    const float score = total * metal::fast::divide(1.0f, div_val);
#else
                    const float score = metal::precise::divide(total, div_val);
#endif
#if QSA_FMA_TIE
                    val = metal::fma(-blk_f, TIE, score);
#else
                    val = score - blk_f * TIE;
#endif
                }
                const size_t row = size_t(batch) * size_t(S_TOTAL) + size_t(s);
                out[row * size_t(nb) + blk] = val;
            }
        }
    }

// END _POOLED_SCORES_NAX_SOURCE

// MARK: - _MASK_SOURCE

    // part: [S, NB] uint32 (argpartition), pos: [1] int32.
    // mask: [1, 1, S, NB * RATIO] bool.
    threadgroup atomic_uint chosen[MASK_WORDS];
    const uint s = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint nb = part_shape[1];
    const uint k = nb < TOPK ? nb : TOPK;
    const uint words = (nb + 31) / 32;
    for (uint w = tid; w < words; w += lanes) {
        atomic_store_explicit(&chosen[w], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    auto top = part + size_t(s) * nb + (nb - k);
    for (uint j = tid; j < k; j += lanes) {
        uint block = top[j];
        if (int(block) < visible) {
            atomic_fetch_or_explicit(
                &chosen[block / 32], 1u << (block % 32), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int tail_start = visible * RATIO;
    const size_t width = size_t(nb) * size_t(RATIO);
    device bool* row = mask + size_t(s) * width;
    for (size_t t = tid; t < width; t += lanes) {
        uint block = uint(t / size_t(RATIO));
        uint word = atomic_load_explicit(&chosen[block / 32], memory_order_relaxed);
        bool selected = ((word >> (block % 32)) & 1u) != 0u;
        bool tail = int64_t(t) >= int64_t(tail_start);
        bool causal = int64_t(t) <= int64_t(qpos);
        row[t] = (selected || tail) && causal;
    }

// END _MASK_SOURCE

// MARK: - _MASK_CHUNKED_SOURCE

    // part: [S, NB] uint32 (argpartition or compact top-k), pos: [1] int32,
    // meta: [1] uint32 (total_blocks).
    // mask: [1, 1, S, total_blocks * RATIO] bool; grid-stride loop over 1024-token chunks
    // so arbitrarily long contexts (including 1M+ tokens) never exceed 65,535 threadgroups.
    threadgroup atomic_uint chosen[CHUNK_WORDS];
    const uint s = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint lanes = threads_per_threadgroup.x;
    const uint cols = part_shape[1];
    const uint total_blocks = meta[0];
    const uint k = cols < TOPK ? cols : TOPK;
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const int64_t tail_start = int64_t(visible) * int64_t(RATIO);
    const size_t width = size_t(total_blocks) * size_t(RATIO);
    const uint n_chunks = uint((width + size_t(CHUNK) - 1u) / size_t(CHUNK));
    const uint stride_tgs = threadgroups_per_grid.x;
    auto top = part + size_t(s) * cols + (cols - k);
    device bool* row = mask + size_t(s) * width;

    for (uint chunk_idx = threadgroup_position_in_grid.x; chunk_idx < n_chunks; chunk_idx += stride_tgs) {
        const size_t first_token = size_t(chunk_idx) * size_t(CHUNK);
        const uint first_block = uint(first_token / size_t(RATIO));
        for (uint w = tid; w < CHUNK_WORDS; w += lanes) {
            atomic_store_explicit(&chosen[w], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < k; j += lanes) {
            uint block = top[j];
            if (block >= first_block && block < first_block + CHUNK_BLOCKS && int(block) < visible) {
                uint local = block - first_block;
                atomic_fetch_or_explicit(&chosen[local / 32], 1u << (local % 32), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t last_token = (first_token + size_t(CHUNK) < width) ? (first_token + size_t(CHUNK)) : width;
        for (size_t t = first_token + tid; t < last_token; t += lanes) {
            uint local = uint(t / size_t(RATIO)) - first_block;
            uint word = atomic_load_explicit(&chosen[local / 32], memory_order_relaxed);
            bool selected = ((word >> (local % 32)) & 1u) != 0u;
            bool tail = int64_t(t) >= tail_start;
            bool causal = int64_t(t) <= int64_t(qpos);
            row[t] = (selected || tail) && causal;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

// END _MASK_CHUNKED_SOURCE

// MARK: - _TOKENS_SOURCE

    // part: [S, NB] uint32 (argpartition or compact top-k), pos: [1] int32.
    // token_idx: [S, K * RATIO + RATIO] int32, token_ok: same shape, bool.
    const uint s = thread_position_in_grid.y;
    const uint nb = part_shape[1];
    const uint k = nb < TOPK ? nb : TOPK;
    const uint width = k * RATIO + RATIO;
    const uint stride = threads_per_grid.x;
    const int qpos = pos[0] + int(s);
    const int visible = (qpos + 1) / RATIO;
    for (uint c = thread_position_in_grid.x; c < width; c += stride) {
        int token;
        bool ok;
        if (c < k * RATIO) {
            int block = int(part[size_t(s) * nb + (nb - k) + c / RATIO]);
            ok = block < visible;
            token = block * RATIO + int(c % RATIO);
        } else {
            token = visible * RATIO + int(c - k * RATIO);
            ok = token <= qpos;
        }
        token_idx[size_t(s) * width + c] = ok ? token : 0;
        token_ok[size_t(s) * width + c] = ok;
    }

// END _TOKENS_SOURCE

// MARK: - _TOKENS_BATCHED_SOURCE

    // part: [B, S, NB] uint32 (argpartition or compact top-k), pos: [B] int32.
    // token_idx: [B, S, K * RATIO + RATIO] int32, token_ok: same shape, bool.
    const uint s = thread_position_in_grid.y;
    const uint batch = thread_position_in_grid.z;
    const uint S_ROWS = part_shape[1];
    const uint nb = part_shape[2];
    const uint k = nb < TOPK ? nb : TOPK;
    const uint width = k * RATIO + RATIO;
    const uint stride = threads_per_grid.x;
    const int qpos = pos[batch] + int(s);
    const int visible = (qpos + 1) / RATIO;
    const size_t row_idx = size_t(batch) * S_ROWS + s;
    const size_t part_base = row_idx * nb + (nb - k);
    const size_t out_base = row_idx * width;
    for (uint c = thread_position_in_grid.x; c < width; c += stride) {
        int token;
        bool ok;
        if (c < k * RATIO) {
            int block = int(part[part_base + c / RATIO]);
            ok = block < visible;
            token = block * RATIO + int(c % RATIO);
        } else {
            token = visible * RATIO + int(c - k * RATIO);
            ok = token <= qpos;
        }
        token_idx[out_base + c] = ok ? token : 0;
        token_ok[out_base + c] = ok;
    }

// END _TOKENS_BATCHED_SOURCE

// MARK: - _SINGLE_PASS_SELECT_SOURCE

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;

    const uint nb = meta[0];
    const uint logical_kv_len = meta[1];
    const uint cap = pooled_shape[1];
    const int qpos = pos[0] + int(row);
    const int vis_i = (qpos >= 0) ? ((qpos + 1) / RATIO) : 0;
    const uint kv_blocks = logical_kv_len / uint(RATIO);
    const uint valid_count = metal::min(metal::min(nb, cap), metal::min(uint(vis_i), kv_blocks));
    const int tail_blk = metal::min(vis_i, int(kv_blocks));
    const int64_t tail_end = metal::min(int64_t(qpos) + 1, int64_t(logical_kv_len));
    const uint k_eff = metal::min(uint(TOPK), valid_count);
    const float div_val = divisor[0];

#if STAGE_IQ
    threadgroup float tg_iq[HEADS * D_DIM];
    const size_t q_row_base = size_t(row) * size_t(HEADS) * size_t(D_DIM);
    constexpr uint IQ_ELEMS = HEADS * D_DIM;
    for (uint idx = tid; idx < IQ_ELEMS; idx += TG_SIZE) {
        tg_iq[idx] = float(q[q_row_base + size_t(idx)]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
    const size_t q_row_base = size_t(row) * size_t(HEADS) * size_t(D_DIM);
#endif

    // Score PER strided complete blocks inline in FP32 and encode into monotonic uint32 keys.
    uint keys[PER];
    for (uint j = 0u; j < PER; ++j) {
        const uint blk = j * TG_SIZE + tid;
        if (blk >= valid_count) {
            keys[j] = 0u;
            continue;
        }
        float acc[HEADS];
        #pragma unroll
        for (uint h = 0u; h < HEADS; ++h) {
            acc[h] = 0.0f;
        }
        const device KT* k_ptr = pooled + size_t(blk) * size_t(D_DIM);
        for (uint d = 0u; d < D_DIM; ++d) {
#if defined(QVS_NT_POOLED) && (QVS_NT_POOLED == 1)
            const float kv = float(qvs_load_scalar_nt(k_ptr + d));
#else
            const float kv = float(k_ptr[d]);
#endif
            #pragma unroll
            for (uint h = 0u; h < HEADS; ++h) {
#if STAGE_IQ
                const float qv = tg_iq[h * D_DIM + d];
#else
                const float qv = float(q[q_row_base + size_t(h) * size_t(D_DIM) + size_t(d)]);
#endif
                acc[h] = metal::fma(qv, kv, acc[h]);
            }
        }
        float total = 0.0f;
        #pragma unroll
        for (uint h = 0u; h < HEADS; ++h) {
            const float v = acc[h];
            const float relu = metal::isnan(v) ? v : (v > 0.0f ? v : 0.0f);
            total = relu + total;
        }
#if QSA_DIVIDE == 1
        float score = metal::fast::divide(total, div_val);
#elif QSA_DIVIDE == 2
        float score = total * metal::precise::divide(1.0f, div_val);
#elif QSA_DIVIDE == 3
        float score = total * metal::fast::divide(1.0f, div_val);
#else
        float score = metal::precise::divide(total, div_val);
#endif
#if APPLY_TIE
        const float blk_f = float(int(blk));
#if QSA_FMA_TIE
        score = metal::fma(-blk_f, TIE, score);
#else
        score = score - blk_f * TIE;
#endif
#endif
        keys[j] = qvs_f32_order_key(score);
    }

    threadgroup atomic_uint hist[256];
    threadgroup ushort sg_buf[PER * NUM_SG];
    threadgroup uint tg_prefix;
    threadgroup uint tg_rem;
    threadgroup uint tg_eq_total;
    threadgroup uint out_ids[TOPK];

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_rem = k_eff;
        tg_eq_total = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4-pass MSB-first radix select (8 bits/pass) with parallel simdgroup-0 suffix sum.
    if (k_eff > 0u) {
        for (uint pass = 0u; pass < 4u; ++pass) {
            if (tid < 256u) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint shift = 24u - pass * 8u;
            const uint prefix = tg_prefix;
            for (uint j = 0u; j < PER; ++j) {
                const uint blk = j * TG_SIZE + tid;
                if (blk < valid_count) {
                    const uint k = keys[j];
                    if (pass == 0u || (k >> (shift + 8u)) == prefix) {
                        atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0u) {
                const uint base_b = lane * 8u;
                uint local_c[8];
                uint s = 0u;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    const uint c = atomic_load_explicit(&hist[base_b + i], memory_order_relaxed);
                    local_c[i] = c;
                    s += c;
                }
                const uint tot = simd_sum(s);
                const uint inc = simd_prefix_inclusive_sum(s);
                const uint above_lane = tot - inc;
                const uint rem = tg_rem;
                if (above_lane < rem && rem <= above_lane + s) {
                    uint acc_b = above_lane;
                    for (int i = 7; i >= 0; --i) {
                        const uint c = local_c[i];
                        if (acc_b + c >= rem) {
                            tg_prefix = (prefix << 8u) | (base_b + uint(i));
                            tg_rem = rem - acc_b;
                            break;
                        }
                        acc_b += c;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Exact stable index tie-breaking (drops lowest eq_skip equal-key blocks,
    // matching stable ascending sort's final-K slice bit-for-bit).
    ulong keep_mask = 0ul;
    if (k_eff > 0u) {
        const uint threshold = tg_prefix;
        const uint eq_needed = tg_rem;
        constexpr uint N_SLOTS = PER * NUM_SG;

        for (uint j = 0u; j < PER; ++j) {
            const uint blk = j * TG_SIZE + tid;
            const bool is_eq = (blk < valid_count) && (keys[j] == threshold);
            const uint cnt = simd_sum(is_eq ? 1u : 0u);
            if (lane == 0u) {
                sg_buf[j * NUM_SG + sg] = ushort(cnt);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint running = 0u;
            for (uint base = 0u; base < N_SLOTS; base += 32u) {
                const uint idx = base + lane;
                const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
                const uint ex = simd_prefix_exclusive_sum(v);
                if (idx < N_SLOTS) {
                    sg_buf[idx] = ushort(running + ex);
                }
                running += simd_sum(v);
            }
            if (lane == 0u) {
                tg_eq_total = running;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint eq_total = tg_eq_total;
        const uint eq_skip = (eq_total > eq_needed) ? (eq_total - eq_needed) : 0u;

        for (uint j = 0u; j < PER; ++j) {
            const uint blk = j * TG_SIZE + tid;
            const bool is_valid = (blk < valid_count);
            const bool is_gt = is_valid && (keys[j] > threshold);
            const bool is_eq = is_valid && (keys[j] == threshold);
            const uint l_eq = simd_prefix_exclusive_sum(is_eq ? 1u : 0u);
            const uint g_eq = uint(sg_buf[j * NUM_SG + sg]) + l_eq;
            const bool kp = is_gt || (is_eq && (PREFER_LOWER_TIE ? (g_eq < eq_needed) : (g_eq >= eq_skip)));
            if (kp) {
                keep_mask |= (1ul << j);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Order-preserving prefix scatter: blk = j * TG_SIZE + tid is strictly ascending!
        for (uint j = 0u; j < PER; ++j) {
            const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
            const uint cnt = simd_sum(kp ? 1u : 0u);
            if (lane == 0u) {
                sg_buf[j * NUM_SG + sg] = ushort(cnt);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            uint running = 0u;
            for (uint base = 0u; base < N_SLOTS; base += 32u) {
                const uint idx = base + lane;
                const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
                const uint ex = simd_prefix_exclusive_sum(v);
                if (idx < N_SLOTS) {
                    sg_buf[idx] = ushort(running + ex);
                }
                running += simd_sum(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0u; j < PER; ++j) {
            const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
            const uint l_pos = simd_prefix_exclusive_sum(kp ? 1u : 0u);
            if (kp) {
                const uint dst = uint(sg_buf[j * NUM_SG + sg]) + l_pos;
                if (dst < uint(TOPK)) {
                    out_ids[dst] = j * TG_SIZE + tid;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if OUT_MODE == 0
    // "blocks": (block_ids [M, TOPK] int32, block_valid [M, TOPK] bool)
    for (uint c = tid; c < uint(TOPK); c += TG_SIZE) {
        const bool ok = (c < k_eff);
        const size_t at = size_t(row) * size_t(TOPK) + size_t(c);
        block_ids[at] = ok ? int(out_ids[c]) : 0;
        block_valid[at] = ok;
    }
#elif OUT_MODE == 1
    // "token_lists": (token_idx [M, TOPK*RATIO + RATIO] int32, token_ok bool)
    constexpr uint BLK_SLOTS = uint(TOPK) * uint(RATIO);
    constexpr uint WIDTH = BLK_SLOTS + uint(RATIO);
    const size_t base = size_t(row) * size_t(WIDTH);
    for (uint c = tid; c < WIDTH; c += TG_SIZE) {
        int tok = 0;
        bool ok = false;
        if (c < BLK_SLOTS) {
            const uint bs = c / uint(RATIO);
            const uint wi = c - bs * uint(RATIO);
            if (bs < k_eff) {
                tok = int(out_ids[bs]) * RATIO + int(wi);
                ok = true;
            }
        } else {
            const uint wi = c - BLK_SLOTS;
            tok = tail_blk * RATIO + int(wi);
            ok = (tok >= 0) && (int64_t(tok) < tail_end);
        }
        token_idx[base + size_t(c)] = ok ? tok : 0;
        token_ok[base + size_t(c)] = ok;
    }
#else
    // "dense_mask": [1, 1, M, nb * RATIO] bool (written directly in 1 launch!)
    const size_t width = size_t(nb) * size_t(RATIO);
    const int tail_start = tail_blk * RATIO;
    device bool* row_mask = dense_mask + size_t(row) * width;
    for (size_t t = tid; t < width; t += TG_SIZE) {
        const bool tail = (int64_t(t) >= int64_t(tail_start));
        const bool causal = (int64_t(t) < tail_end);
        row_mask[t] = tail && causal;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint c = tid; c < k_eff; c += TG_SIZE) {
        const size_t t0 = size_t(out_ids[c]) * size_t(RATIO);
        for (uint wi = 0u; wi < uint(RATIO); ++wi) {
            const size_t t = t0 + size_t(wi);
            if (t < width && int64_t(t) < tail_end) {
                row_mask[t] = true;
            }
        }
    }
#endif

// END _SINGLE_PASS_SELECT_SOURCE

// MARK: - _RADIX_TOPK_SOURCE

    // Direct 1-launch 4-pass MSB-first radix top-k over precomputed FP32 scores [M, NB].
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint nb = masked_shape[1];
    const uint k_eff = metal::min(uint(TOPK), nb);
    auto row_ptr = masked + size_t(row) * size_t(nb);

    uint keys[PER];
    for (uint j = 0u; j < PER; ++j) {
        const uint blk = j * TG_SIZE + tid;
        keys[j] = (blk < nb) ? qvs_f32_order_key(row_ptr[blk]) : 0u;
    }

    threadgroup atomic_uint hist[256];
    threadgroup ushort sg_buf[PER * NUM_SG];
    threadgroup uint tg_prefix;
    threadgroup uint tg_rem;
    threadgroup uint tg_eq_total;

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_rem = k_eff;
        tg_eq_total = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        if (tid < 256u) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shift = 24u - pass * 8u;
        const uint prefix = tg_prefix;
        for (uint j = 0u; j < PER; ++j) {
            const uint blk = j * TG_SIZE + tid;
            if (blk < nb) {
                const uint k = keys[j];
                if (pass == 0u || (k >> (shift + 8u)) == prefix) {
                    atomic_fetch_add_explicit(&hist[(k >> shift) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint base_b = lane * 8u;
            uint local_c[8];
            uint s = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint c = atomic_load_explicit(&hist[base_b + i], memory_order_relaxed);
                local_c[i] = c;
                s += c;
            }
            const uint tot = simd_sum(s);
            const uint inc = simd_prefix_inclusive_sum(s);
            const uint above_lane = tot - inc;
            const uint rem = tg_rem;
            if (above_lane < rem && rem <= above_lane + s) {
                uint acc_b = above_lane;
                for (int i = 7; i >= 0; --i) {
                    const uint c = local_c[i];
                    if (acc_b + c >= rem) {
                        tg_prefix = (prefix << 8u) | (base_b + uint(i));
                        tg_rem = rem - acc_b;
                        break;
                    }
                    acc_b += c;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = tg_prefix;
    const uint eq_needed = tg_rem;
    constexpr uint N_SLOTS = PER * NUM_SG;

    for (uint j = 0u; j < PER; ++j) {
        const uint blk = j * TG_SIZE + tid;
        const bool is_eq = (blk < nb) && (keys[j] == threshold);
        const uint cnt = simd_sum(is_eq ? 1u : 0u);
        if (lane == 0u) {
            sg_buf[j * NUM_SG + sg] = ushort(cnt);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint running = 0u;
        for (uint base = 0u; base < N_SLOTS; base += 32u) {
            const uint idx = base + lane;
            const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            if (idx < N_SLOTS) {
                sg_buf[idx] = ushort(running + ex);
            }
            running += simd_sum(v);
        }
        if (lane == 0u) {
            tg_eq_total = running;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint eq_total = tg_eq_total;
    const uint eq_skip = (eq_total > eq_needed) ? (eq_total - eq_needed) : 0u;
    ulong keep_mask = 0ul;
    for (uint j = 0u; j < PER; ++j) {
        const uint blk = j * TG_SIZE + tid;
        const bool is_valid = (blk < nb);
        const bool is_gt = is_valid && (keys[j] > threshold);
        const bool is_eq = is_valid && (keys[j] == threshold);
        const uint l_eq = simd_prefix_exclusive_sum(is_eq ? 1u : 0u);
        const uint g_eq = uint(sg_buf[j * NUM_SG + sg]) + l_eq;
        if (is_gt || (is_eq && g_eq >= eq_skip)) {
            keep_mask |= (1ul << j);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < PER; ++j) {
        const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
        const uint cnt = simd_sum(kp ? 1u : 0u);
        if (lane == 0u) {
            sg_buf[j * NUM_SG + sg] = ushort(cnt);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint running = 0u;
        for (uint base = 0u; base < N_SLOTS; base += 32u) {
            const uint idx = base + lane;
            const uint v = (idx < N_SLOTS) ? uint(sg_buf[idx]) : 0u;
            const uint ex = simd_prefix_exclusive_sum(v);
            if (idx < N_SLOTS) {
                sg_buf[idx] = ushort(running + ex);
            }
            running += simd_sum(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* out_row = out_idx + size_t(row) * size_t(k_eff);
    for (uint j = 0u; j < PER; ++j) {
        const bool kp = ((keep_mask >> j) & 1ul) != 0ul;
        const uint l_pos = simd_prefix_exclusive_sum(kp ? 1u : 0u);
        if (kp) {
            const uint dst = uint(sg_buf[j * NUM_SG + sg]) + l_pos;
            if (dst < k_eff) {
                out_row[dst] = j * TG_SIZE + tid;
            }
        }
    }

// END _RADIX_TOPK_SOURCE
