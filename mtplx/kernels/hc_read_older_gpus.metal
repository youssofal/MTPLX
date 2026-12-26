// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of hc_read_older_gpus.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _BLOCK

template <typename T>
inline T hc_sigmoid(T x, const device T* table) { return table[as_type<ushort>(x)]; }

// A lane holds two neighbours of one row of an 8 by 8 block: that row and its first column.
typedef simdgroup_float8x8 Block;
inline uint2 seat(uint lane) { return uint2(((lane >> 2) & 4) + ((lane >> 1) & 3), ((lane >> 2) & 2) * 2 + (lane & 1) * 2); }
inline thread float2& held(thread Block& block) { return reinterpret_cast<thread float2&>(block.thread_elements()); }

// Eight rows of `x` from `row` - at.x on by eight outputs of `w` (past the end the last one again, a sum nobody reads), both `ld`
// apart, over the inner columns [from, to): the lane's sums of its row and of the outputs at.y and at.y + 1.  Nothing in the loop
// asks a question: a compiler that sees one cannot load ahead, and an M1 then waits for memory twice a step instead of 3 times in 8.
template <typename T>
inline float2 hc_block(const device T* x, uint row, const device T* w, uint outs, size_t ld, uint from, uint to, uint2 at) {
    Block sum = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const device T* input = x + size_t(min(row, ROWS - 1)) * ld + at.y;
    const device T* out_a = w + size_t(min(at.y, outs - 1)) * ld + at.x;
    const device T* out_b = w + size_t(min(at.y + 1, outs - 1)) * ld + at.x;
    for (uint k = from; k < to; k += 8) {
        Block left, right;
        held(left) = float2(float(input[k]), float(input[k + 1]));
        held(right) = float2(float(out_a[k]), float(out_b[k]));
        simdgroup_multiply_accumulate(sum, left, right, sum);
    }
    return held(sum);
}

// END _BLOCK

// MARK: - _DOWN

    const uint sg = simdgroup_index_in_threadgroup;
    const uint2 at = seat(thread_index_in_simdgroup);
    const uint block = threadgroup_position_in_grid.x * 8;
    const uint first = threadgroup_position_in_grid.y * 8;
    const bool gates = block >= LOW;
    const device T* w = gates ? w_inject : w_down + size_t(block) * HCD;
    threadgroup float sums[PARTS][8][8];
    for (uint part = sg * EACH; part < (sg + 1) * EACH; ++part) {
        const float2 mine = hc_block(normed, first + at.x, w, gates ? HC : 8u, HCD, part * (HCD / PARTS), (part + 1) * (HCD / PARTS), at);
        sums[part][at.x][at.y] = mine.x;
        sums[part][at.x][at.y + 1] = mine.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint me = sg * 32 + thread_index_in_simdgroup, r = me / 8, o = me % 8, row = first + r;
    if (me >= 64 || row >= ROWS || (gates && o >= HC)) return;
    float total = 0.0f;
    #pragma clang loop unroll(disable)
    for (uint part = 0; part < PARTS; ++part) total += sums[part][r][o];
    const T scaled = static_cast<T>(total) / T(HC);
    if (gates) {
        if (GATED) inject[row * HC + o] = T(2) * hc_sigmoid(scaled, sigmoid);
    } else {
        mix[row * LOW + block + o] = scaled * hc_sigmoid(scaled, sigmoid);
    }

// END _DOWN

// MARK: - _UP

    const uint stream = simdgroup_index_in_threadgroup;
    const uint2 at = seat(thread_index_in_simdgroup);
    const uint column = threadgroup_position_in_grid.x * 8;
    const uint first = threadgroup_position_in_grid.y * 8;
    threadgroup float sums[HC][8][8];
    const float2 mine = hc_block(mix, first + at.x, w_up + (size_t(stream) * D + column) * LOW, 8u, LOW, 0u, LOW, at);
    sums[stream][at.x][at.y] = mine.x;
    sums[stream][at.x][at.y + 1] = mine.y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint me = stream * 32 + thread_index_in_simdgroup, r = me / 8, c = me % 8, row = first + r;
    if (me >= 64 || row >= ROWS) return;
    T total = T(0);
    for (uint s = 0; s < HC; ++s) {
        const T gate = hc_sigmoid(static_cast<T>(sums[s][r][c]), sigmoid + 65536);
        const T one = gate * normed[size_t(row) * HCD + size_t(s) * D + column + c] + T(0);  // a stream's sum starts from +0
        total = s == 0 ? one : T(one + total);
    }
    mixed[size_t(row) * D + column + c] = total * T(1.0f / HC);

// END _UP
