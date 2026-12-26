// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_steel_attn.py. Each piece between MARK and END reaches Metal exactly as written.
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
//
// Tiled (flash) prefill attention for Laguna S-2.1, adapted from the
// **Laguna XS2.1** *steel* attention path (``steel_attention`` /
// its ``_nax`` M5 twin under ``Vendor/mlx-swift/.../steel/attn/``).
//
// ## What is being ported (and what is NOT)
//
// The donor is MLX's fused *steel* flash-attention kernel: it tiles Q into blocks
// of ``BQ`` rows, streams K/V in ``BK``-row tiles staged in threadgroup memory,
// and accumulates ``softmax(QK^T * scale + mask) @ V`` with the online-softmax
// (running max / running sum) recurrence, so the full ``[qL, kL]`` score matrix is
// never materialized.  Masking is positional and done *inside* the kernel: a
// ``do_causal`` function-constant path (``row_pos < col_pos -> -inf``) and, for
// the sliding layers, an added window bound.  See
// ``steel/attn/kernels/steel_attention.h`` (the ``attention`` kernel) and
// ``params.h`` in the challenge repo.
//
// The donor does its two matmuls (``Q@K^T`` and ``P@V``) with the ``mlx::steel``
// simdgroup-matrix (MMA) fragment machinery (``MMATile`` / ``BaseMMAFrag`` /
// ``BlockLoaderT`` from ``steel/attn/{attn,mma,loader,transforms}.h``).  Those
// headers are **not** reachable from ``mx.fast.metal_kernel`` (it compiles a
// standalone Metal snippet with only MLX's injected preamble), so this is an
// **algorithmic** port, not a byte port: the tiling, the KV staging, the
// online-softmax recurrence, the positional causal + sliding-window masking, and
// the GQA head mapping are reproduced faithfully; the two inner GEMMs are done
// with a cooperative simdgroup layout (one simdgroup per query row, 32 lanes over
// head_dim, ``simd_sum`` for the QK dot) instead of simdgroup-matrix fragments.
// The steel MMA path is the reason MLX's fused SDPA is fast, so this port is
// expected to be *slower* than stock ``mx.fast.scaled_dot_product_attention`` at
// prefill — the deliverable is a correct, S-2.1-shaped reproduction that is then
// **measured** against stock, not assumed to beat it.
//
// head_dim 128 is what makes the fused steel attention dispatchable at prefill
// (the challenge notes head dim 128 as the enabling condition).  YaRN partial
// rotary and the YaRN ``attention_factor`` are applied to Q/K *before* attention
// (inside RoPE), so this kernel receives already-roped Q/K and the only attention
// scalar it needs is ``scale = head_dim ** -0.5`` — identical to what the stock
// path receives (``mtplx/models/laguna.py`` ``Attention``).

// MARK: - _steel_attention_kernel.source

        typedef float U;
        uint tg = threadgroup_position_in_grid.x;
        uint simd_gid = simdgroup_index_in_threadgroup;   // 0..BQ-1  -> query row in block
        uint simd_lid = thread_index_in_simdgroup;         // 0..BD-1  -> head-dim lane

        int qLi = qL;
        int kLi = kL;
        int offi = qL_off;

        int NQ = (qLi + BQ - 1) / BQ;
        uint per_batch = uint(HQ) * uint(NQ);
        uint b  = tg / per_batch;
        uint rem = tg - b * per_batch;
        uint h  = rem / uint(NQ);
        uint qb = rem - h * uint(NQ);

        uint kv_head = h / uint(GQA);

        int q_row = int(qb) * BQ + int(simd_gid);     // query index within [0, qL)
        bool row_active = (q_row < qLi);
        int q_pos = offi + q_row;                      // absolute query position

        // KV staging tiles (row-major [BK][D]); shared by all BQ query rows.
        threadgroup T Ks[BK * D];
        threadgroup T Vs[BK * D];

        // This simdgroup's query row: each lane owns ELEMS head-dim elements.
        U qreg[ELEMS];
        U acc[ELEMS];
        for (int e = 0; e < ELEMS; ++e) { acc[e] = 0; }
        U m = Limits<U>::finite_min;    // running max
        U l = 0;                         // running denominator

        if (row_active) {
            size_t qbase =
                ((size_t)(b * uint(HQ) + h) * (size_t)qLi + (size_t)q_row) * (size_t)D
                + (size_t)(simd_lid * ELEMS);
            const device T* qp = queries + qbase;
            for (int e = 0; e < ELEMS; ++e) {
                qreg[e] = static_cast<U>(scale) * static_cast<U>(qp[e]);
            }
        }

        // Block-level KV bounds (uniform across the whole threadgroup so every
        // thread runs the same number of tile iterations and hits every barrier).
        int block_q0 = int(qb) * BQ;
        int last_row = block_q0 + BQ - 1;
        if (last_row > qLi - 1) last_row = qLi - 1;
        int block_q_min = offi + block_q0;
        int block_q_max = offi + last_row;
        int kv_hi = block_q_max;                 // last key any row in block can see
        if (kv_hi > kLi - 1) kv_hi = kLi - 1;
        int kv_lo = 0;
        if (WINDOW > 0) {
            kv_lo = block_q_min - WINDOW + 1;
            if (kv_lo < 0) kv_lo = 0;
        }

        int tid_in_tg = int(simd_gid) * BD + int(simd_lid);   // 0..TG-1

        for (int tile_start = (kv_lo / BK) * BK;
             tile_start <= kv_hi;
             tile_start += BK) {

            // Cooperatively stage K/V tile [BK][D] into threadgroup memory.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int idx = tid_in_tg; idx < BK * D; idx += TG) {
                int kk = idx / D;
                int dd = idx - kk * D;
                int kpos = tile_start + kk;
                if (kpos < kLi) {
                    size_t kvbase =
                        ((size_t)(b * uint(HK) + kv_head) * (size_t)kLi
                         + (size_t)kpos) * (size_t)D + (size_t)dd;
                    Ks[idx] = keys[kvbase];
                    Vs[idx] = values[kvbase];
                } else {
                    Ks[idx] = T(0);
                    Vs[idx] = T(0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_active) {
                for (int kk = 0; kk < BK; ++kk) {
                    int kpos = tile_start + kk;

                    // Positional mask (uniform across the 32 lanes of this row's
                    // simdgroup, so simd_sum stays in uniform control flow).
                    bool valid = (kpos < kLi) && (kpos <= q_pos);
                    if (WINDOW > 0) {
                        valid = valid && ((q_pos - kpos) < WINDOW);
                    }

                    threadgroup const T* kp = Ks + kk * D + simd_lid * ELEMS;
                    U partial = 0;
                    for (int e = 0; e < ELEMS; ++e) {
                        partial += qreg[e] * static_cast<U>(kp[e]);
                    }
                    U score = simd_sum(partial);   // full QK dot over head_dim

                    if (valid) {
                        U new_m = max(m, score);
                        U corr  = fast::exp(m - new_m);
                        U p     = fast::exp(score - new_m);
                        m = new_m;
                        l = l * corr + p;
                        threadgroup const T* vp = Vs + kk * D + simd_lid * ELEMS;
                        for (int e = 0; e < ELEMS; ++e) {
                            acc[e] = acc[e] * corr + p * static_cast<U>(vp[e]);
                        }
                    }
                }
            }
        }

        if (row_active) {
            U inv = (l > 0) ? (U(1) / l) : U(0);
            size_t obase =
                ((size_t)(b * uint(HQ) + h) * (size_t)qLi + (size_t)q_row) * (size_t)D
                + (size_t)(simd_lid * ELEMS);
            device T* op = out + obase;
            for (int e = 0; e < ELEMS; ++e) {
                op[e] = static_cast<T>(acc[e] * inv);
            }
        }
    
// END _steel_attention_kernel.source
