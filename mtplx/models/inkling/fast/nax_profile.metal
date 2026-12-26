// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of nax_profile.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    using Frag = mlx::steel::BaseNAXFrag;
    typedef Frag::dtype_frag_t<float> acc_t;
    typedef Frag::dtype_frag_t<bfloat16_t> in_t;
    constexpr uint RB = (M + 15) / 16;       // 16-row blocks of rel
    constexpr uint TILES = N / 32;           // 32-column tiles of the profile
    const uint item = threadgroup_position_in_grid.x * NSG + simdgroup_index_in_threadgroup;
    if (item >= RB * TILES) return;
    const uint rb = item / TILES, tile = item % TILES;
    acc_t lo = acc_t(0.0f), hi = acc_t(0.0f);
    // K padded to the library's 32: two multiplies of 16 (the second over zeros when K = 16).
    for (uint kk = 0; kk < 2; ++kk) {
        in_t a, b0, b1;
        for (short i = 0; i < 8; ++i) {
            const short2 at = Frag::get_coord(i);
            const uint m = rb * 16 + uint(at.y), k = kk * 16 + uint(at.x);
            a[i] = (m < M && k < K) ? rel[m * K + k] : bfloat16_t(0.0f);
            const uint kr = kk * 16 + uint(at.y), col = tile * 32 + uint(at.x);
            b0[i] = kr < K ? static_cast<bfloat16_t>(basis[kr * N + col]) : bfloat16_t(0.0f);
            b1[i] = kr < K ? static_cast<bfloat16_t>(basis[kr * N + col + 16]) : bfloat16_t(0.0f);
        }
        Frag::mma(lo, hi, a, metal::bool_constant<false>{}, b0, b1, metal::bool_constant<false>{});
    }
    for (short i = 0; i < 8; ++i) {
        const short2 at = Frag::get_coord(i);
        const uint m = rb * 16 + uint(at.y);
        if (m < M) {
            const uint o = m * N + tile * 32 + uint(at.x);
            out[o] = static_cast<bfloat16_t>(lo[i]);
            out[o + 16] = static_cast<bfloat16_t>(hi[i]);
        }
    }

// END _SOURCE
