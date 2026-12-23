// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_moe_prefill_combine.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _kernel.source

            uint idx = thread_position_in_grid.x;
            uint row = idx / uint(HIDDEN);
            uint c = idx - row * uint(HIDDEN);

            T totals[TY];
            for (int y = 0; y < TY; ++y) {
                totals[y] = T(0);
            }
            for (int r = 0; r < TOP_K; ++r) {
                size_t src = (size_t)inv_order[(size_t)row * TOP_K + r];
                T prod = y_sorted[src * (size_t)HIDDEN + c] * scores[(size_t)row * TOP_K + r];
                totals[r % TY] = prod + totals[r % TY];
            }
            T total = totals[0];
            for (int y = 1; y < TY; ++y) {
                total = totals[y] + total;
            }
            out[idx] = total + shared[idx];
        
// END _kernel.source

// MARK: - _kernel.source.2

        uint idx = thread_position_in_grid.x;
        uint row = idx / uint(HIDDEN);
        uint c = idx - row * uint(HIDDEN);

        T totals[TY];
        for (int y = 0; y < TY; ++y) {
            totals[y] = T(0);
        }
        for (int r = 0; r < TOP_K; ++r) {
            size_t src = (size_t)inv_order[(size_t)row * TOP_K + r];
            T val = y_sorted[src * (size_t)HIDDEN + c];
            totals[r % TY] = val + totals[r % TY];
        }
        T total = totals[0];
        for (int y = 1; y < TY; ++y) {
            total = totals[y] + total;
        }
        out[idx] = total + shared[idx];
    
// END _kernel.source.2
