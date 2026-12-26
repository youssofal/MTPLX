// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of digest.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _SOURCE

    threadgroup uint part_a[32];
    threadgroup uint part_b[32];
    uint chunk = threadgroup_position_in_grid.x;
    uint lane = thread_index_in_threadgroup;
    uint width = threads_per_threadgroup.x;
    uint total = sizes[0];
    uint per_chunk = sizes[1];
    const device uint* words = reinterpret_cast<const device uint*>(x);
    uint start = chunk * per_chunk;
    uint stop = min(start + per_chunk, total);
    uint a = 0u;
    uint b = 0u;
    for (uint i = start + lane; i < stop; i += width) {
        uint v = words[i];
        uint h = v ^ (i * 0x9E3779B1u);
        h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
        uint g = v ^ (i * 0x7FEB352Du + 0x846CA68Bu);
        g ^= g >> 15; g *= 0x2C1B3C6Du; g ^= g >> 12; g *= 0x297A2D39u; g ^= g >> 15;
        a += h;
        b += g;
    }
    a = simd_sum(a);
    b = simd_sum(b);
    if (thread_index_in_simdgroup == 0) {
        part_a[simdgroup_index_in_threadgroup] = a;
        part_b[simdgroup_index_in_threadgroup] = b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        uint ta = 0u;
        uint tb = 0u;
        uint groups = (width + 31u) / 32u;
        for (uint k = 0; k < groups; ++k) {
            ta += part_a[k];
            tb += part_b[k];
        }
        out[2 * chunk] = ta;
        out[2 * chunk + 1] = tb;
    }

// END _SOURCE
