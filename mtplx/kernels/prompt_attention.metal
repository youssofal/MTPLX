// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_attention.py. Each piece between MARK and END reaches Metal exactly as written.

// MARK: - _LIT

    // One simdgroup lists the blocks of B keys that any of its 8 rows sees, in the order the library adds them: first
    // what is left over after its steps of 16 keys, then the steps from the start.  `place` is the way back.
    const int S = mask_shape[0], T = mask_shape[1], BLOCKS = (T + B - 1) / B, STEPS = T / 16 * (16 / B);
    const int r = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    int found = 0;
    for (int i = lane; i < BLOCKS + lane; i += 32) {
        const int turned = i + STEPS, block = min(turned < BLOCKS ? turned : turned - BLOCKS, BLOCKS - 1);
        uint any = 0;  // all answers are asked for at once: a loop that stops at the first one waits for memory after each
        #pragma unroll
        for (int row = 0; row < 8; ++row) {
            const device bool* sees = mask + size_t(min(8 * r + row, S - 1)) * T;
            #pragma unroll
            for (int key = 0; key < B; ++key) any |= uint(sees[min(B * block + key, T - 1)]);
        }
        const bool real = i < BLOCKS, lit = any != 0 && real;
        const int at = found + simd_prefix_exclusive_sum(int(lit));
        if (lit) blocks[size_t(r) * BLOCKS + at] = ushort(block);
        if (real) place[size_t(r) * BLOCKS + block] = lit ? ushort(at) : DARK;
        found += simd_sum(int(lit));
    }
    if (lane == 0) count[r] = found;

// END _LIT

// MARK: - _SCORES

    // F query heads of one key head by 32 lit keys, for 8 rows.  Past the last row, the last key or the last lit block a
    // lane repeats it: the same operands give the same score, so every store is right and none needs a branch.  The keys
    // are the front of a longer bank and are read where they lie.
    constexpr int C = 4, EACH = 8 / B;
    const int S = q_shape[2], T = k_shape[2], BLOCKS = (T + B - 1) / B, WIDE = wide;
    const int r = int(threadgroup_position_in_grid.y);
    const int first = int(threadgroup_position_in_grid.x) * C;
    const int lit = count[r], full = (lit + EACH - 1) / EACH;
    if (first >= full) return;
    const int head = int(threadgroup_position_in_grid.z) * F;
    const int2 at = int2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    const int row = min(8 * r + at.y, S - 1);
    const device T_* query = q + (size_t(head) * S + row) * DIM + at.x;
    const uint next = uint(S) * DIM;  // from a head to the one after it
    int tile[C], key[C], after[C];
    bool2 real[C];
    const device T_* keys[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        tile[c] = min(first + c, full - 1);
        const int own = B * int(blocks[size_t(r) * BLOCKS + min(EACH * tile[c] + at.x / B, lit - 1)]) + at.x % B;
        real[c] = bool2(own < T, own + 1 < T);
        key[c] = min(own, T - 1);
        after[c] = (min(own + 1, T - 1) - key[c]) * int(k_strides[2]);
        keys[c] = k + size_t(head / REPEAT) * k_strides[1] + size_t(key[c]) * k_strides[2] + at.y;
    }
    mtplx_prompt::frag2 acc[F][C] = {};
    #pragma clang loop unroll(disable)
    for (int d = 0; d < DIM; d += 8) {
        mtplx_prompt::frag2 x[F], w[C];
        #pragma unroll
        for (int f = 0; f < F; ++f) x[f] = mtplx_prompt::frag2(float(query[f * next]), float(query[f * next + 1]));
        #pragma unroll
        for (int c = 0; c < C; ++c) w[c] = mtplx_prompt::frag2(float(keys[c][d]), float(keys[c][after[c] + d]));
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            #pragma unroll
            for (int i = 0; i < C; ++i) {
                const int c = (f & 1) ? C - 1 - i : i;
                mtplx_prompt::Frag::mma(acc[f][c], x[f], w[c], acc[f][c]);
            }
        }
        query += 8;
    }
    const device bool* sees = mask + size_t(row) * T;
    device T_* out = plane + (size_t(head) * S + row) * WIDE;
    const uint step = uint(S) * uint(WIDE);
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const bool2 seen = real[c] && bool2(sees[key[c]], sees[min(key[c] + 1, T - 1)]);
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            const vec<T_, 2> score = select(vec<T_, 2>(Limits<T_>::finite_min), vec<T_, 2>(acc[f][c]), seen);
            out[f * step + 8 * tile[c] + at.x] = score.x;
            out[f * step + 8 * tile[c] + at.x + 1] = score.y;
        }
    }

// END _SCORES

// MARK: - _CHANCES

    // The softmax of one row over its lit blocks.  As in the library every thread has 4 keys of each turn.  A row of one
    // turn finds its largest score first and adds up after that.  In a longer one each thread adds up beside the largest
    // score it has met so far, and the sums are brought together at the end.  A dark key would add exactly zero.
    const int S = plane_shape[2], WIDE = plane_shape[3], BLOCKS = place_shape[1], FOURS = BLOCKS * (B / 4);
    const bool turns = FOURS > ONE_TURN / 4;
    const int line = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup), group = int(simdgroup_index_in_threadgroup);
    const bool met = lane < int(simdgroups_per_threadgroup);
    const device ushort* where = place + size_t((line % S) / 8) * BLOCKS;
    const device T_* in = plane + size_t(line) * WIDE;
    device T_* out = chances + size_t(line) * WIDE;
    threadgroup float tops[32], sums[32];
    const int mine = int(thread_position_in_threadgroup.x), threads = int(threads_per_threadgroup.x);
    float top = Limits<float>::finite_min, sum = 0.0f;
    for (int four = mine; four < FOURS; four += threads) {
        const ushort at = where[4 * four / B];
        if (at == DARK) continue;
        const device T_* from = in + B * int(at) + 4 * four % B;
        const float4 x = float4(from[0], from[1], from[2], from[3]);
        const float before = top;
        top = max(max(max(max(top, x[0]), x[1]), x[2]), x[3]);
        if (!turns) continue;
        sum *= fast::exp(before - top);
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum += fast::exp(x[i] - top);
    }
    const float own = top;
    top = simd_max(top);
    if (turns) sum = simd_sum(sum * fast::exp(own - top));
    const float ours = top;
    if (lane == 0) tops[group] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_max(met ? tops[lane] : Limits<float>::finite_min);
    if (turns) {
        sum *= fast::exp(ours - top);
    } else {
        const ushort at = mine < FOURS ? where[4 * mine / B] : DARK;
        if (at != DARK) {
            const device T_* from = in + B * int(at) + 4 * mine % B;
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum += fast::exp(float(from[i]) - top);
        }
        sum = simd_sum(sum);
    }
    if (lane == 0) sums[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float share = 1 / simd_sum(met ? sums[lane] : 0.0f);
    for (int four = mine; four < FOURS; four += threads) {
        const ushort at = where[4 * four / B];
        if (at == DARK) continue;
        const int first = B * int(at) + 4 * four % B;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[first + i] = T_(fast::exp(float(in[first + i]) - top) * share);
    }

// END _CHANCES

// MARK: - _VALUES

    // F query heads of one key head by 32 numbers of the value, for 8 rows, over their lit keys.
    constexpr int C = 4, EACH = 8 / B;
    const int S = p_shape[2], WIDE = p_shape[3], T = v_shape[2], BLOCKS = (T + B - 1) / B;
    const int r = int(threadgroup_position_in_grid.y);
    const int column = int(threadgroup_position_in_grid.x) * 8 * C;
    const int head = int(threadgroup_position_in_grid.z) * F;
    const int2 at = int2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    const int row = 8 * r + at.y;
    const int lit = count[r];
    const device ushort* mine = blocks + size_t(r) * BLOCKS;
    const device T_* chance = p + (size_t(head) * S + min(row, S - 1)) * WIDE;
    const uint next = uint(S) * uint(WIDE);  // from a head to the one after it
    const device T_* values = v + size_t(head / REPEAT) * v_strides[1] + column + at.x;
    mtplx_prompt::frag2 acc[F][C] = {};
    #pragma clang loop unroll(disable)
    for (int i = 0; i < lit; i += EACH) {
        const int seat = min(i + at.x / B, lit - 1), from = B * seat + at.x % B;
        const int own = B * int(mine[seat]) + at.x % B;
        // The list may end inside a step and the history inside a block: nothing there has a chance.
        const float2 real = float2(bool2(own < T, own + 1 < T) && i + at.x / B < lit);
        const device T_* value = values + size_t(min(B * int(mine[min(i + at.y / B, lit - 1)]) + at.y % B, T - 1)) * v_strides[2];
        mtplx_prompt::frag2 x[F], w[C];
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            const float2 seen = float2(float(chance[f * next + from]), float(chance[f * next + from + 1]));
            x[f] = select(float2(0.0f), seen, real != 0.0f);
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) w[c] = mtplx_prompt::frag2(float(value[8 * c]), float(value[8 * c + 1]));
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            #pragma unroll
            for (int j = 0; j < C; ++j) {
                const int c = (f & 1) ? C - 1 - j : j;
                mtplx_prompt::Frag::mma(acc[f][c], x[f], w[c], acc[f][c]);
            }
        }
    }
    if (row >= S) return;
    #pragma unroll
    for (int f = 0; f < F; ++f) {
        device T_* out = y + (size_t(head + f) * S + row) * DIM + column + at.x;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            out[8 * c] = static_cast<T_>(acc[f][c].x);
            out[8 * c + 1] = static_cast<T_>(acc[f][c].y);
        }
    }

// END _VALUES
