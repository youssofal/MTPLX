// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_gemm.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - PROJECT

    // T: the operands' type; MATS: matrices sharing the input; K: the depth; FULL_DEPTH: K is a multiple of 256.
    // A threadgroup: 8 simdgroups (2 down, 4 across) over a 64 x 128 block of one matrix's output.
    enum : int { SG_ROWS = 32, SG_COLS = 32, STEP = 32, DEPTH_BLOCK = 256 };
    const int block = int(threadgroup_position_in_grid.x);
    const int first_row = int(threadgroup_position_in_grid.y) * 64;
    const int rows = int(x_shape[0]);
    int which = 0;
    while (which + 1 < MATS && layout[2 * (which + 1)] <= block)
        ++which;
    const int width = layout[2 * which + 1];
    const int first_col = (block - layout[2 * which]) * 128;
    const device T* matrix = which == 0 ? w0 : which == 1 ? w1 : which == 2 ? w2 : which == 3 ? w3 : which == 4 ? w4 : w5;
    device T* product = which == 0 ? y0 : which == 1 ? y1 : which == 2 ? y2 : which == 3 ? y3 : which == 4 ? y4 : y5;
    const ushort group_id = ushort(simdgroup_index_in_threadgroup);
    const int my_row = first_row + SG_ROWS * int(group_id >> 2);
    const int my_col = first_col + SG_COLS * int(group_id & 3);
    const short live_rows = short(clamp(rows - my_row, 0, int(SG_ROWS)));
    const short live_cols = short(clamp(width - my_col, 0, int(SG_COLS)));
    const device T* lhs = x + size_t(max(min(my_row, rows - 1), 0)) * K;
    const device T* rhs = matrix + size_t(max(min(my_col, width - 1), 0)) * K;
    device T* to = product + size_t(my_row) * width + my_col;
    if (live_rows == SG_ROWS && live_cols == SG_COLS) {
        const auto sums = gemm_loop<T, SG_ROWS, SG_COLS, STEP, DEPTH_BLOCK, false, true, true, true, bool(FULL_DEPTH), float>(
            lhs, rhs, K, K, K, K / DEPTH_BLOCK, live_rows, live_cols);
        sums.store(to, width);
    } else {
        // every simdgroup runs the loop (its barriers are the threadgroup's); one with nothing to write skips it
        const auto sums = gemm_loop<T, SG_ROWS, SG_COLS, STEP, DEPTH_BLOCK, false, true, false, false, bool(FULL_DEPTH), float>(
            lhs, rhs, K, K, K, K / DEPTH_BLOCK, live_rows, live_cols);
        if (live_rows > 0 && live_cols > 0)
            sums.store_safe(to, width, short2(live_cols, live_rows));
    }

// END PROJECT
