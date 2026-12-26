// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of qsa_draft_rows.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _BUCKET

    // One thread per block of the first pass: the visible rows that are
    // block modulo BLOCKS, ascending (the selected blocks are sorted, and the
    // tail is past every one of them).
    const int b = (int)thread_position_in_grid.x;
    if (b >= BLOCKS) return;
    const int r = b % RATIO;
    const int jres = b / RATIO;
    const int jmod = BLOCKS / RATIO;
    device int* out = lists + (size_t)b * (size_t)LIST_MAX;
    int count = 0;
    for (int m = 0; m < SELECTED; m++) {
        const int j = selected[m];
        if (j % jmod == jres) {
            out[count++] = RATIO * j + r;
        }
    }
    for (int t = tail[0]; t < tail[1]; t++) {
        if (t % BLOCKS == b) {
            out[count++] = t;
        }
    }
    counts[b] = count;

// END _BUCKET

// MARK: - _FIRST

    mtplx_sdpa_vector_2pass_1<T, 256, 256>(
        q, keys, values, partials, sums, maxs, params[0],
        (size_t)params[1] * (size_t)params[2], (size_t)params[2],
        (size_t)params[3] * (size_t)params[4], (size_t)params[4],
        scale[0], (const device bool*)nullptr, (const device T*)nullptr,
        0, 0, 0, (const device T*)nullptr, threads_per_threadgroup, thread_position_in_threadgroup,
        threadgroup_position_in_grid, threadgroups_per_grid, thread_index_in_simdgroup, lists, counts, LIST_MAX);

// END _FIRST

// MARK: - _SECOND

    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int D = 256;
    constexpr int elem_per_thread = D / BD;
    typedef float U;

    thread U o0[elem_per_thread] = {0};
    thread U o1[elem_per_thread] = {0};
    threadgroup U outputs[BN * BD];

    const int head_idx = (int)threadgroup_position_in_grid.x;
    const int q_seq_idx = (int)threadgroup_position_in_grid.y;
    const int q_offset = head_idx * (int)threadgroups_per_grid.y + q_seq_idx;
    const uint g0 = simdgroup_index_in_threadgroup;
    const uint g1 = g0 + 16u;
    const uint simd_lid = thread_index_in_simdgroup;

    const device T* p0 =
        partials + size_t(q_offset) * size_t(blocks) * D + size_t(g0) * D + simd_lid * elem_per_thread;
    const device T* p1 =
        partials + size_t(q_offset) * size_t(blocks) * D + size_t(g1) * D + simd_lid * elem_per_thread;
    const device float* s_ptr = sums + size_t(q_offset) * size_t(blocks);
    const device float* m_ptr = maxs + size_t(q_offset) * size_t(blocks);
    device T* out_base = out + size_t(q_offset) * D;

    U sum_exp_score = 0.0f;
    U max_score = Limits<U>::finite_min;

    for (int b = 0; b < blocks / BN; ++b) {
        max_score = max(max_score, m_ptr[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U factor = fast::exp(m_ptr[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * s_ptr[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    for (int b = 0; b < blocks / BN; ++b) {
        U f0 = fast::exp(m_ptr[g0] - max_score);
        U f1 = fast::exp(m_ptr[g1] - max_score);
        for (int i = 0; i < elem_per_thread; i++) {
            o0[i] += f0 * static_cast<U>(p0[i]);
            o1[i] += f1 * static_cast<U>(p1[i]);
        }
        m_ptr += BN;
        p0 += BN * D;
        p1 += BN * D;
    }

    for (int i = 0; i < elem_per_thread; i++) {
        outputs[simd_lid * BD + g0] = o0[i];
        outputs[simd_lid * BD + g1] = o1[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o0[i] = simd_sum(outputs[g0 * BD + simd_lid]);
        o0[i] = sum_exp_score == 0 ? o0[i] : (o0[i] / sum_exp_score);
        o1[i] = simd_sum(outputs[g1 * BD + simd_lid]);
        o1[i] = sum_exp_score == 0 ? o1[i] : (o1[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (simd_lid == 0) {
        for (int i = 0; i < elem_per_thread; i++) {
            out_base[g0 * elem_per_thread + i] = static_cast<T>(o0[i]);
            out_base[g1 * elem_per_thread + i] = static_cast<T>(o1[i]);
        }
    }

// END _SECOND
