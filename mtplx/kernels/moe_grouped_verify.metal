// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of moe_grouped_verify.py. Each piece between MARK and END reaches Metal exactly as written.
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

// MARK: - _WIDE_SCHEDULE_SOURCE

    const uint e = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint WORDS = (PAIRS + 31) / 32;
    threadgroup atomic_uint slots[WORDS][256];
    threadgroup uint2 totals[8];
    static_assert(sizeof(slots) + sizeof(totals) <= 24576u, "wide schedule TG SRAM exceeds 24 KiB");
    for (uint w = 0u; w < WORDS; ++w)
        atomic_store_explicit(&slots[w][e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = e; p < uint(PAIRS); p += 256u) {
        const uint eid = ids[p];
        if (eid < 256u) {
            atomic_fetch_or_explicit(&slots[p >> 5u][eid], 1u << (p & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask[WORDS], count = 0u;
    for (uint w = 0u; w < WORDS; ++w) {
        mask[w] = atomic_load_explicit(&slots[w][e], memory_order_relaxed);
        count += popcount(mask[w]);
    }
    const uint2 size = uint2((count + 63u) / 64u, count);
    uint2 base = simd_prefix_exclusive_sum(size);
    const uint2 subtotal = simd_sum(size);
    if (thread_index_in_simdgroup == 0u) totals[sg] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < sg; ++i) base += totals[i];
    tile_start[e] = int(base.x);
    row_start[e] = int(base.y);
    if (e == 255u) {
        tile_start[256] = int(base.x + size.x);
        row_start[256] = int(base.y + size.y);
    }
    uint dst = base.y;
    for (uint w = 0u; w < WORDS; ++w) {
        for (uint bits = mask[w]; bits != 0u; bits &= bits - 1u) {
            const uint src = (w << 5u) + ctz(bits);
            row_map[dst] = src >> 3u;
            sorted_ids[dst] = e;
            inverse[src] = dst++;
        }
    }

// END _WIDE_SCHEDULE_SOURCE

// MARK: - _WIDE_DIRECT_SCHEDULE_SOURCE

    const uint e = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint WORDS = (PAIRS + 31) / 32;
    threadgroup atomic_uint slots[WORDS][256];
    threadgroup uint2 totals[8];
    static_assert(sizeof(slots) + sizeof(totals) <= 24576u, "wide direct schedule TG SRAM exceeds 24 KiB");
    for (uint w = 0u; w < WORDS; ++w)
        atomic_store_explicit(&slots[w][e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = e; p < uint(PAIRS); p += 256u) {
        const uint eid = ids[p];
        if (eid < 256u) {
            atomic_fetch_or_explicit(&slots[p >> 5u][eid], 1u << (p & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask[WORDS];
    uint count = 0u;
    for (uint w = 0u; w < WORDS; ++w) {
        mask[w] = atomic_load_explicit(&slots[w][e], memory_order_relaxed);
        count += popcount(mask[w]);
    }
    const uint nt = (count + 31u) >> 5u;
    const uint2 size = uint2(nt, count);
    uint2 base = simd_prefix_exclusive_sum(size);
    const uint2 subtotal = simd_sum(size);
    if (thread_index_in_simdgroup == 0u) totals[sg] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint active = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        if (i < sg) {
            base += totals[i];
        }
        active += totals[i].x;
    }
    for (uint t = 0u; t < nt; ++t) {
        const uint row0 = base.y + (t << 5u);
        const uint trows = min(32u, count - (t << 5u));
        reinterpret_cast<device uint4*>(tile_desc)[base.x + t] = uint4(row0, e, trows, 0u);
    }
    if (e == 0u) {
        tile_count[0] = active;
        indirect_grid[0] = 16u;
        indirect_grid[1] = active;
        indirect_grid[2] = 1u;
        indirect_grid[3] = 32u;
        indirect_grid[4] = active;
        indirect_grid[5] = 1u;
    }
    for (uint z = active + e; z < uint(PAIRS); z += 256u) {
        reinterpret_cast<device uint4*>(tile_desc)[z] = uint4(0u, 0u, 0u, 0u);
    }
    uint dst = base.y;
    for (uint w = 0u; w < WORDS; ++w) {
        for (uint bits = mask[w]; bits != 0u; bits &= bits - 1u) {
            const uint src = (w << 5u) + ctz(bits);
            row_map[dst] = src >> 3u;
            sorted_ids[dst] = e;
            inverse[src] = dst++;
        }
    }

// END _WIDE_DIRECT_SCHEDULE_SOURCE

// MARK: - _ROUTE_TAIL_HEADER

    #include <metal_atomic>
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    inline uint route_sort_key(bfloat v, uint idx) {
        const ushort u = as_type<ushort>(v);
        const ushort k = (u & 0x8000u) ? ushort(~u) : ushort(u | 0x8000u);
        return (uint(k) << 16) | idx;
    }
    inline bfloat decode_sort_key(uint key) {
        const ushort k = ushort(key >> 16);
        const ushort u = (k & 0x8000u) ? ushort(k & 0x7FFFu) : ushort(~k);
        return as_type<bfloat>(u);
    }

// END _ROUTE_TAIL_HEADER

// MARK: - _stream_lut4_helpers.bfly

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; i += 2u) {
            const float a = xt[i], b = xt[i + 1u];
            xt[i] = a + b; xt[i + 1u] = a - b;
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 16u; base += 4u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 2u];
                xt[base + j] = a + b; xt[base + j + 2u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 16u; base += 8u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 4u];
                xt[base + j] = a + b; xt[base + j + 4u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float a = xt[j], b = xt[j + 8u];
            xt[j] = a + b; xt[j + 8u] = a - b;
        }
        const bool is_hi = (lane & 1u) != 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const float v = xt[j];
            const float peer = simd_shuffle_xor(v, ushort(1u));
            xt[j] = (is_hi ? (peer - v) : (v + peer)) * kInvSqrt32;
        }
// END _stream_lut4_helpers.bfly

// MARK: - _stream_lut4_helpers.bfly8

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; i += 2u) {
            const float a = xt[i], b = xt[i + 1u];
            xt[i] = a + b; xt[i + 1u] = a - b;
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 8u; base += 4u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 2u];
                xt[base + j] = a + b; xt[base + j + 2u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const float a = xt[j], b = xt[j + 4u];
            xt[j] = a + b; xt[j + 4u] = a - b;
        }
        const bool is_hi8 = (lane & 1u) != 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float v = xt[j];
            const float peer = simd_shuffle_xor(v, ushort(1u));
            xt[j] = is_hi8 ? (peer - v) : (v + peer);
        }
        const bool is_hi16 = (lane & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float v = xt[j];
            const float peer = simd_shuffle_xor(v, ushort(2u));
            xt[j] = (is_hi16 ? (peer - v) : (v + peer)) * kInvSqrt32;
        }
// END _stream_lut4_helpers.bfly8
