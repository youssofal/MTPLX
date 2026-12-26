// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of projection.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _LOAD4

inline void rp_load4(const device float* p, thread float* o) {
    const float4 v = *(const device float4*)p;
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
}
inline void rp_load4(const device half* p, thread float* o) {
    const half4 v = *(const device half4*)p;
    o[0] = float(v.x); o[1] = float(v.y); o[2] = float(v.z); o[3] = float(v.w);
}
inline void rp_load4(const device bfloat16_t* p, thread float* o) {
    const ushort4 v = *(const device ushort4*)p;
    o[0] = as_type<float>(uint(v.x) << 16); o[1] = as_type<float>(uint(v.y) << 16);
    o[2] = as_type<float>(uint(v.z) << 16); o[3] = as_type<float>(uint(v.w) << 16);
}

// END _LOAD4

// MARK: - _panel_kernel.source

            const uint worker = thread_position_in_grid.x % (LANES * PARTS);
            const uint out = thread_position_in_grid.x / (LANES * PARTS);
            threadgroup float pieces[PARTS * ROWS];
            float sums[ROWS] = {};
            for (uint first = 4 * worker; first < WIDTH; first += 4 * LANES * PARTS) {
                if (WIDTH % 4 == 0) {
                    float w4[4];
                    float x4[ROWS][4];
                    rp_load4(weight + out * WIDTH + first, w4);
                    for (uint r = 0; r < ROWS; ++r)
                        rp_load4(states + r * WIDTH + first, x4[r]);
                    for (uint c = 0; c < 4; ++c)
                        for (uint r = 0; r < ROWS; ++r)
                            sums[r] = fma(w4[c], x4[r][c], sums[r]);
                } else {
                    for (uint c = first; c < min(first + 4, uint(WIDTH)); ++c) {
                        const float w = float(weight[out * WIDTH + c]);
                        for (uint r = 0; r < ROWS; ++r)
                            sums[r] = fma(w, float(states[r * WIDTH + c]), sums[r]);
                    }
                }
            }
            for (uint r = 0; r < ROWS; ++r) {
                for (ushort gap = LANES / 2; gap; gap >>= 1)
                    sums[r] += simd_shuffle_down(sums[r], gap);
            }
            if constexpr (PARTS == 1) {
                if (worker == 0)
                    for (uint r = 0; r < ROWS; ++r) result[r * OUTPUTS + out] = OUT(sums[r]);
            } else {
                if (worker % LANES == 0)
                    for (uint r = 0; r < ROWS; ++r) pieces[r * PARTS + worker / LANES] = sums[r];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (worker == 0) {
                    for (uint r = 0; r < ROWS; ++r) {
                        float total = pieces[r * PARTS];
                        for (uint part = 1; part < PARTS; ++part) total += pieces[r * PARTS + part];
                        result[r * OUTPUTS + out] = OUT(total);
                    }
                }
            }
        
// END _panel_kernel.source
