// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of laguna_moe_combine.py. Each piece between MARK and END reaches Metal exactly as written.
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
// Adapted from the *Laguna XS2.1* MoE-tail fusion design, reshaped from
// 8-experts / hidden-2048 to Laguna **S-2.1**'s **top-10 experts / hidden-3072**.
//
// ## What the challenge kernel fuses
//
// After the routed experts produce their per-expert outputs, the challenge tail
// collapses the whole combine into one dispatch, one thread per output column:
//
// * **The routed 2.5 scale is pre-baked into ``weights`` upstream** (the router
//   epilogue multiplies by ``moe_routed_scaling_factor``), so the default combine
//   needs no in-kernel scale. The challenge applies 2.5 in-kernel to raw weights;
//   by distributivity ``sum(x*w)*2.5 == sum(x*(w*2.5))`` up to bf16 rounding, so a
//   ``scale`` param is offered for the challenge's literal raw-weight form.
//
// * **top_k = 10, not 8.** MLX's bf16 reduction over the top-k axis is
//   ``col_reduce_small`` with ``threadgroup_y = min(8, top_k)`` partials combined
//   in ascending order -- NOT a strict left fold. For k=8 those coincide (the
//   challenge's in-order sum is bit-exact); for k=10 they do not. This port
//   reproduces MLX's ``TY = min(8, top_k)`` partial-accumulation order (the same
//   order ``laguna_decode.fused_moe_combine`` already uses) so the reduce stays
//   **bit-exact with the stock combine at k=10**. The challenge's literal
//   strict-in-order sum would reassociate 2 of the 10 terms; this is the one
//   deliberate, documented deviation, made for digest-parity on S-2.1.
//
// * ``fused_moe_combine_residual(expert_out, weights, shared, residual, scale=1.0)``
//   -- the challenge's full tail: reduce (+ optional scale) + shared + residual in
//   one dispatch. Default ``scale=1.0`` assumes S-2.1's pre-scaled weights; pass
//   raw weights + ``scale=2.5`` for the challenge's literal in-kernel scale.
//
// One thread per output column. Reproduce col_reduce_small's threadgroup_y=TY
// accumulation exactly: partial y takes rows {y, y+TY, ...} in order, then
// partials combine in ascending y as op(partial, running). Scale (optional)
// is applied to the reduced total, then shared add, then residual add --
// matching the challenge tail's `scaled -> +shared -> residual + r2` operand
// order (bf16 add is round-symmetric, so `residual + r2 == r2 + residual`).

// MARK: - _moe_combine_kernel.source

        uint idx = thread_position_in_grid.x;
        uint row = idx / uint(HIDDEN);
        uint c = idx - row * uint(HIDDEN);

        const device T* base_ptr =
            expert_out + (size_t)row * (size_t)(TOP_K * HIDDEN) + c;

        T totals[TY];
        for (int y = 0; y < TY; ++y) {
            totals[y] = T(0);
        }
        for (int r = 0; r < TOP_K; ++r) {
            T wv = static_cast<T>(weights[(size_t)row * TOP_K + r]);
            T prod = base_ptr[(size_t)r * HIDDEN] * wv;
            totals[r % TY] = prod + totals[r % TY];
        }
        T total = totals[0];
        for (int y = 1; y < TY; ++y) {
            total = totals[y] + total;
        }

// END _moe_combine_kernel.source
