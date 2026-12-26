// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of ple_gpu_resident.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _HASH_AND_BROADCAST_BODY

        const uint lane = thread_position_in_threadgroup.x;
        const uint h = threadgroup_position_in_grid.x;
        const uint s = threadgroup_position_in_grid.y;
        const uint b = threadgroup_position_in_grid.z;
        const uint seq_len = threadgroups_per_grid.y;

        uint32_t row_lo = 0u;
        uint32_t row_hi = 0u;
        if (lane == 0u) {
            const uint ngram_group = h / HEADS_PER_NGRAM;
            const uint ngram_order = ngram_group + 2u;
            const size_t win_stride = static_cast<size_t>(seq_len) + static_cast<size_t>(CTX_LEN);
            const size_t idx =
                static_cast<size_t>(b) * win_stride +
                static_cast<size_t>(CTX_LEN) +
                static_cast<size_t>(s);

            const int64_t tok0 = static_cast<int64_t>(token_window[idx]);
            uint64_t acc_u =
                static_cast<uint64_t>(tok0) * static_cast<uint64_t>(mult[0]);

            bool hit_eos = false;
            for (uint p = 1u; p < ngram_order; ++p) {
                const int64_t raw_tok =
                    static_cast<int64_t>(token_window[idx - static_cast<size_t>(p)]);
                if (raw_tok == EOS_ID) {
                    hit_eos = true;
                }
                const int64_t tok = hit_eos ? EOS_ID : raw_tok;
                acc_u ^= static_cast<uint64_t>(tok) * static_cast<uint64_t>(mult[p]);
            }

            // Exact two's-complement signed 64-bit floored remainder matching
            // NumPy ``mixed % sizes`` and MLX ``mx.remainder(mixed, sizes)``,
            // including full 64-bit wrap-around into bit 63 (negative int64)
            // and INT64_MIN without signed overflow UB.
            const int64_t acc_s = static_cast<int64_t>(acc_u);
            const uint64_t u_sz = static_cast<uint64_t>(sizes[h]);
            const uint64_t mag = (acc_s < 0ll) ? (0ull - acc_u) : acc_u;
            const uint64_t r = mag % u_sz;
            const uint64_t rem = (acc_s < 0ll && r != 0ull) ? (u_sz - r) : r;
            const uint64_t row_idx = rem + static_cast<uint64_t>(offs[h]);

            row_lo = static_cast<uint32_t>(row_idx);
            row_hi = static_cast<uint32_t>(row_idx >> 32);
        }
        const uint64_t row_idx =
            (static_cast<uint64_t>(simd_broadcast(row_hi, ushort(0))) << 32) |
            static_cast<uint64_t>(simd_broadcast(row_lo, ushort(0)));

        const size_t out_row_off =
            ((static_cast<size_t>(b) * static_cast<size_t>(seq_len) +
              static_cast<size_t>(s)) *
                 static_cast<size_t>(TOTAL_HEADS) +
             static_cast<size_t>(h)) *
            static_cast<size_t>(HEAD_DIM);

// END _HASH_AND_BROADCAST_BODY

// MARK: - _gpu_ple_quant_kernel.source

        const size_t w_row_off = static_cast<size_t>(row_idx) * static_cast<size_t>(W_COLS);
        const size_t g_row_off = static_cast<size_t>(row_idx) * static_cast<size_t>(G_COLS);

        for (uint col = lane; col < HEAD_DIM; col += 32u) {
            const uint word_idx = col / VALS_PER_WORD;
            const uint shift = (col - word_idx * VALS_PER_WORD) * BITS;
            const uint word = w_ptr[w_row_off + static_cast<size_t>(word_idx)];
            const uint q = (word >> shift) & Q_MASK;
            const uint g = col / GROUP_SIZE;
            const SrcT sc = s_ptr[g_row_off + static_cast<size_t>(g)];
            const SrcT bi = b_ptr[g_row_off + static_cast<size_t>(g)];
            const SrcT deq = static_cast<SrcT>(float(q) * float(sc) + float(bi));
            out[out_row_off + static_cast<size_t>(col)] = static_cast<OutT>(deq);
        }
    
// END _gpu_ple_quant_kernel.source
