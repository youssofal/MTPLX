// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hc_prefill.py. Each piece between MARK and END reaches Metal exactly as written.
//
// Prefill HC consumers with native projections and BF16 op boundaries.
//
// The grouped norm follows Apple's four-value RMS reduction. The mix consumer
// uses a table made by the installed MLX sigmoid, avoiding JIT/metallib
// transcendental differences. Neither projection nor the injection reduction
// is replaced. Decode and verify retain their existing routes.
//
// Every GPU generation: both kernels are plain SIMD (float arithmetic,
// ``simd_sum``, 640-thread norm groups, 256-thread mix groups) with no tensor
// units, so they run on M1 to M5, but only an M5 has measured them. The
// load-time self-check (``mtplx.kernel_selfcheck``, lane
// ``qwen4_hc_prefill_read``) compares their bits with the stock chain on this
// GPU and turns the read off for the process on any difference, build failure
// or refused thread count; the model's call site then keeps the eager chain.
//
// Adapted from MIT-licensed Metal prefill HC norm/mix kernels and Apple's
// rms_single_row (copyright notices preserved below).
//
// Copyright (c) 2026 David Dalcu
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

// MARK: - _NORM_SOURCE

    const uint row = threadgroup_position_in_grid.x;
    const uint h = row % HC;
    const uint t = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    threadgroup float partial[32];
    threadgroup float inverse;
    float total = 0;
    if (H <= TG_THREADS * 4u) {
        float values[4];
        const uint base = t * 4u;
        if (base < H) {
            for (uint i = 0; i < 4u; ++i) {
                values[i] = float(x[size_t(row) * H + base + i]);
                total += values[i] * values[i];
            }
        }
        total = simd_sum(total);
        if (sg == 0) partial[lane] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) partial[sg] = total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            total = simd_sum(partial[lane]);
            if (lane == 0) inverse = metal::precise::rsqrt(total / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (base < H) {
            for (uint i = 0; i < 4u; ++i) {
                // rms_norm(None) materializes BF16 before the grouped weight multiply.
                const T normalized = T(values[i] * inverse);
                out[size_t(row) * H + base + i] =
                    T(float(normalized) * float(w[h * H + base + i]));
            }
        }
    } else {
        const uint num_sg = TG_THREADS / 32u;
        if (sg == 0) partial[lane] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * num_sg < 32u; ++pass) {
            const uint lsg = pass * num_sg + sg;
            float chunk = 0;
            if (lsg < 32u) {
                const uint lt = lsg * 32u + lane;
                for (uint base = lt * 4u; base < H; base += 4096u) {
                    for (uint i = 0; i < 4u; ++i) {
                        const float v = float(x[size_t(row) * H + base + i]);
                        chunk += v * v;
                    }
                }
            }
            const float sg_sum = simd_sum(chunk);
            if (lane == 0 && lsg < 32u) partial[lsg] = sg_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            total = simd_sum(partial[lane]);
            if (lane == 0) inverse = metal::precise::rsqrt(total / float(H) + eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = t * 4u; base < H; base += TG_THREADS * 4u) {
            for (uint i = 0; i < 4u; ++i) {
                const float v = float(x[size_t(row) * H + base + i]);
                const T normalized = T(v * inverse);
                out[size_t(row) * H + base + i] =
                    T(float(normalized) * float(w[h * H + base + i]));
            }
        }
    }

// END _NORM_SOURCE

// MARK: - _MIX_SOURCE

    const uint i = thread_position_in_grid.x;
    if (i >= uint(rows) * H) return;
    const uint row = i / H, column = i % H;
    T total = T(0);
    for (uint h = 0; h < HC; ++h) {
        const uint offset = (row * HC + h) * H + column;
        const T gate = sigmoid_table[as_type<ushort>(up[offset])];
        const T product = T(float(gate) * float(normed[offset]));
        // MLX col_reduce_small uses one y-lane per HC stream: each starts
        // from +0, then the lanes are added in ascending stream order.
        // Preserve the initial add as well (observable for signed zero).
        const T partial = T(float(product) + 0.0f);
        total = h == 0 ? partial : T(float(partial) + float(total));
    }
    // mean() materializes its reciprocal in the input dtype before multiply.
    out[i] = T(float(total) * float(T(1.0f / float(HC))));

// END _MIX_SOURCE
