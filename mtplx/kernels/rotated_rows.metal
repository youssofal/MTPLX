// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of rotated_rows.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _ROTATE

    const uint at = thread_position_in_grid.x * 32u;
    const uint column = at % uint(N);
    float v[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) v[i] = float(x[at + i]) * float(signs[column + i]);
    #pragma clang loop unroll(full)
    for (uint stride = 1u; stride < 32u; stride <<= 1u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 32u; ++i) {
            if ((i & stride) == 0u) {
                const float a = v[i], b = v[i + stride];
                v[i] = a + b;
                v[i + stride] = a - b;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) y[at + i] = v[i] * 0.17677669529663687f;

// END _ROTATE
