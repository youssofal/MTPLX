// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qwen4_m4_stage3.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - source.reduce_block
        // Match MLX col_reduce_small for a ten-row BF16 strided reduction:
        // lanes 0 and 1 first fold rows 8 and 9, then lane 0 folds 1..7.
        bfloat routed_value = bfloat(
            float(routed_products[0]) + float(routed_products[8]));
        bfloat second = bfloat(
            float(routed_products[1]) + float(routed_products[9]));
        routed_value = bfloat(float(second) + float(routed_value));
        for (uint slot = 2; slot < 8; ++slot) {
            routed_value = bfloat(
                float(routed_products[slot]) + float(routed_value));
        }
// END source.reduce_block

// MARK: - source.reduce_block.2
        // Match MLX col_reduce_small: 8 strided partial sums initialized to
        // +0.0 (normalizing -0.0), then folded in ascending lane order.
        bfloat routed_value = bfloat(0.0f);
        for (uint first = 0; first < min(TOP_K, 8u); ++first) {
            bfloat part = bfloat(0.0f);
            for (uint slot = first; slot < TOP_K; slot += 8u) {
                part = bfloat(float(routed_products[slot]) + float(part));
            }
            routed_value = (first == 0u)
                ? part
                : bfloat(float(part) + float(routed_value));
        }
// END source.reduce_block.2

// MARK: - _COL_REDUCE_SMALL_FOLD
    bfloat routed_value = bfloat(0.0f);
    for (uint first = 0; first < min(TOP_K, 8u); ++first) {
        bfloat part = bfloat(0.0f);
        for (uint slot = first; slot < TOP_K; slot += 8u) {
            bfloat down_value = bfloat(dots[slot][out]);
            bfloat product = bfloat(
                float(down_value) * float(route_scores[row * TOP_K + slot]));
            part = bfloat(float(product) + float(part));
        }
        routed_value = (first == 0u)
            ? part
            : bfloat(float(part) + float(routed_value));
    }
// END _COL_REDUCE_SMALL_FOLD
