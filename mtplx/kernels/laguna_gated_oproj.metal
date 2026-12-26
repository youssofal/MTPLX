// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_gated_oproj.py. Each piece between MARK and END reaches Metal exactly as written.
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
// The challenge's fused affine variant serves its own group-32 INT8 re-quant
// envelope; S-2.1's o_proj ships as affine **group_size 64** at **5 or 8 bit**
// (``models/laguna_config.py`` ``_OQ4E_ATTENTION_BITS``, the 4th char of each
// row).  So this port keeps the challenge's fusion shape — gate softplus in
// threadgroup memory, gate the row, contract — but re-derives the affine unpack
// for gs64 and both bit widths, exactly as ``laguna_qkvg_fused`` did for the q/k/v/g
// projections.

// MARK: - _gated_oproj_kernel.source

        uint tile = threadgroup_position_in_grid.x;
        uint lid = thread_position_in_threadgroup.x;
        uint simd_lane = thread_index_in_simdgroup;
        uint simd_group = simdgroup_index_in_threadgroup;

        // Only the small per-head gate table lives in threadgroup memory; the
        // gated input is recomputed inline per column and reused across the
        // simdgroup's output rows, so occupancy is not throttled by staging the
        // whole IN_VEC row (the challenge's affine-oproj layout).
        threadgroup float gate_table[N_HEADS];
        for (uint h = lid; h < N_HEADS; h += THREADS) {
            float g = mtplx_softplus(float(gate_logits[h]));
            gate_table[h] = float(static_cast<T>(g));  // bf16 rounding point
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- o_proj GEMV: each simdgroup owns ROWS_PER_THREAD output rows;
        //     lane `l` walks strided columns {l, l+32, ...} of the IN_VEC row.
        //     Column loop is OUTER so the gated input (bf16) is computed once per
        //     column and shared by every output row this simdgroup owns. ---
        uint block = tile * ROWS_PER_TILE + simd_group * ROWS_PER_THREAD;
        uint rmax = (block < OUT_DIM)
            ? metal::min(ROWS_PER_THREAD, OUT_DIM - block)
            : 0u;

        float dot[ROWS_PER_THREAD];
        for (uint r = 0; r < ROWS_PER_THREAD; ++r) {
            dot[r] = 0.0f;
        }

        for (uint kk = 0; kk < COLS_PER_LANE; ++kk) {
            uint c = simd_lane + kk * SIMD_SIZE;
            float gate = gate_table[c >> HEAD_SHIFT];
            // gated input, rounded to bf16 exactly where stock rounds the
            // `output * gate` product.
            float gv = float(static_cast<T>(float(attention_output[c]) * gate));

            // Contiguous LSB-first affine unpack (bits in {5, 8}); the offset
            // within a row is the same for every output row.  A value straddles
            // two words only mid-row (IN_VEC*BITS is a multiple of 32), so
            // word+1 stays in-row.
            uint bit_off = c * BITS;
            uint word = bit_off >> 5;
            uint shift = bit_off & 31u;
            uint grp = c / GROUP_SIZE;

            for (uint r = 0; r < rmax; ++r) {
                uint out_row = block + r;
                uint row_word_base = out_row * WORDS_PER_ROW;
                uint lo = o_codes[row_word_base + word] >> shift;
                uint hi = (shift + BITS > 32u)
                    ? (o_codes[row_word_base + word + 1] << (32u - shift))
                    : 0u;
                uint code = (lo | hi) & CODE_MASK;
                float scale = float(o_scales[out_row * N_GROUPS + grp]);
                float bias = float(o_biases[out_row * N_GROUPS + grp]);
                float w = float(code) * scale + bias;
                dot[r] += w * gv;
            }
        }

        for (uint r = 0; r < rmax; ++r) {
            float d = dot[r];
            for (ushort delta = 16; delta >= 1; delta >>= 1) {
                d += metal::simd_shuffle_down(d, delta);
            }
            if (simd_lane == 0) {
                projected[block + r] = static_cast<T>(d);
            }
        }
    
// END _gated_oproj_kernel.source
