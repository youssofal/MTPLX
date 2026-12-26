// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of matvec.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    // One threadgroup of the library's mat-vec: BM simdgroups, each TM output rows over the whole input.
    using MatVec = GEMVKernel<T, BM, 1, 1, 32, TM, 4, AXPBY, float>;
    threadgroup float unused_reduce[1];           // one simdgroup across the input: no reduction
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const constant int& in_len = sizes[0];
    const constant int& out_len = sizes[1];
    const constant int& row_stride = sizes[2];
    const constant float& one = unit[0];
    const uint3 group_at = uint3(threadgroup_position_in_grid.x, 0, 0);
    const uint3 thread_at = uint3(lane, 0, sg);
    MatVec::run(mat, vec, mat + BIAS_AT, out, in_len, out_len, row_stride, one, one, row_stride,
                &unused_reduce[0], group_at, thread_at, uint(sg), uint(lane));

// END _SOURCE
