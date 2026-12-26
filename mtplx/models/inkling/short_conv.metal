// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of short_conv.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    const uint c = thread_position_in_grid.x;
    const uint t = thread_position_in_grid.y;
    const uint b = thread_position_in_grid.z;
    const uint width = uint(x_shape[2]);
    const uint rows = uint(x_shape[1]);
    if (c >= width || t >= rows) {
        return;
    }
    constexpr uint keep = uint(SIZE - 1);
    // The four rows this output reads, oldest first, from [previous tail, new rows].
    // Inputs are read through their strides: the module's static weight is column-major.
    float h[SIZE];
    for (uint j = 0; j < uint(SIZE); ++j) {
        const uint i = t + j;
        if (i < keep) {
            if constexpr (HAS_PREV) {
                h[j] = prev[b * prev_strides[0] + i * prev_strides[1] + c * prev_strides[2]];
            } else {
                h[j] = 0.0f;
            }
        } else {
            h[j] = static_cast<float>(x[b * x_strides[0] + (i - keep) * x_strides[1] + c * x_strides[2]]);
        }
    }
    float acc = 0.0f;
    if constexpr (DYNAMIC) {
        // Newest tap first: offset the static weight, multiply, then add, each rounded on its own.
        const uint head = c / (width / uint(HEADS));
        for (uint lag = 0; lag < uint(SIZE); ++lag) {
            const float offset = static_cast<float>(
                change[b * change_strides[0] + t * change_strides[1] + (head * uint(SIZE) + lag) * change_strides[2]]);
            const float coefficient = weight[lag * weight_strides[0] + c * weight_strides[1]] + offset;
            const float product = h[keep - lag] * coefficient;
            acc = acc + product;
        }
    } else if constexpr (FORM == 0) {
        for (uint j = 0; j < uint(SIZE); ++j) {
            acc += h[j] * weight[j * weight_strides[0] + c * weight_strides[1]];
        }
    } else {
        for (uint j = 0; j < uint(SIZE); ++j) {
            acc = metal::fma(h[j], weight[j * weight_strides[0] + c * weight_strides[1]], acc);
        }
    }
    const float total = h[keep] + acc;
    const float value = total / as_type<float>(uint(DIVISOR));
    /*OUTPUT*/
    /*TAPE_ROW*/
    if (t + 1 == rows) {
        for (uint r = 0; r < keep; ++r) {
            tail[(size_t(b) * keep + r) * width + c] = h[r + 1];
            /*TAPE_TAIL*/
        }
    }

// END _SOURCE
