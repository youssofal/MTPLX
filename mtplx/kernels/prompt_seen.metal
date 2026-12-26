// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of prompt_seen.py. Each piece between MARK and END reaches Metal exactly as written.
// MLX's matrix unit header stands in front of them (BaseNAXFrag, mpp::tensor_ops, Limits).

// MARK: - lists.source
    // One thread group takes 16 rows, a SIMD group each. First every row: which blocks of 4 keys it sees, and the how-manieth of its own
    // each one is (`place`). Then the 16 together: the blocks, and the steps of 16 keys, that any of them sees.
    const uint S = uint(mask_shape[0]), T = uint(mask_shape[1]), BLOCKS = (T + 3u) / 4u, STEPS = (T + 15u) / 16u;
    const uint tile = threadgroup_position_in_grid.x, group = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint row = 16u * tile + group;
    threadgroup metal::atomic_uint lit[WORDS];
    for (uint i = thread_position_in_threadgroup.x; i < uint(WORDS); i += 512u) metal::atomic_store_explicit(&lit[i], 0u, metal::memory_order_relaxed);
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (row < S) {
        uint found = 0u;
        for (uint from = 0u; from < BLOCKS; from += 32u) {
            const uint block = from + lane;
            const uint4 key = row * T + metal::min(4u * block + uint4(0u, 1u, 2u, 3u), T - 1u);
            const bool sees = block < BLOCKS && (mask[key.x] || mask[key.y] || mask[key.z] || mask[key.w]);
            const uint before = found + metal::simd_prefix_exclusive_sum(uint(sees));
            if (block < BLOCKS) place[row * BLOCKS + block] = sees ? ushort(before) : ushort(0xFFFF);
            if (sees && before < uint(WIDTH)) seen[row * uint(WIDTH) + before] = ushort(block);
            const uint word = metal::simd_or(uint(sees) << lane);
            if (lane == 0u && word != 0u) metal::atomic_fetch_or_explicit(&lit[from / 32u], word, metal::memory_order_relaxed);
            found += metal::simd_sum(uint(sees));
        }
        if (lane == 0u) seen_count[row] = metal::min(found, uint(WIDTH));
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (group < 2u) {  // the first SIMD group lists the blocks, the second one the steps
        const uint each = group == 0u ? 1u : 4u;
        uint found = 0u;
        for (uint from = 0u; from < BLOCKS; from += 32u) {
            const uint word = metal::atomic_load_explicit(&lit[from / 32u], metal::memory_order_relaxed);
            const bool on = lane < 32u / each && ((word >> (lane * each)) & (each == 1u ? 1u : 15u)) != 0u;
            const uint at = found + metal::simd_prefix_exclusive_sum(uint(on));
            if (on) (group == 0u ? blocks + tile * BLOCKS : steps + tile * STEPS)[at] = ushort(from / each + lane);
            found += metal::simd_sum(uint(on));
        }
        if (lane == 0u) lit_count[2u * tile + group] = found;
    }
// END lists.source

// MARK: - scores.source
    // 16 rows by 32 keys for F query heads that share a key head. A score is a sum over the 256 numbers of its own row and its own key,
    // so the 32 keys may be any eight blocks: the next eight that one of these rows sees. Only seen scores are kept, a row's in a line.
    const uint S = uint(q_shape[2]), T = uint(k_shape[2]), BLOCKS = (T + 3u) / 4u;
    const uint tile = threadgroup_position_in_grid.y, head = threadgroup_position_in_grid.z * uint(F), lit = lit_count[2u * tile];
    const uint first = (threadgroup_position_in_grid.x * 8u + simdgroup_index_in_threadgroup) * 8u;
    if (first >= lit) return;
    const short2 at = BaseNAXFrag::get_coord();  // this lane's first number of a step, and its first row and key
    const device ushort* block = blocks + tile * BLOCKS;
    uint row[2], query[2], key[4];
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; ++r) {
        row[r] = 16u * tile + uint(at.y + 8 * r);
        query[r] = (head * S + metal::min(row[r], S - 1u)) * 256u + uint(at.x);
    }
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 4; ++j) {
        const uint n = uint(at.y + 8 * j);
        const uint own = metal::min(4u * uint(block[metal::min(first + n / 4u, lit - 1u)]) + n % 4u, T - 1u);
        key[j] = (head / uint(REPEAT)) * uint(k_strides[1]) + own * uint(k_strides[2]) + uint(at.x);
    }
    struct Trip { vec<T_, 4> rows[F][2], keys[4]; };
    const auto ask = [&](const uint step) {
        Trip p;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; ++j) p.keys[j] = *reinterpret_cast<const device vec<T_, 4>*>(k + (key[j] + step * 16u));
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < F; ++f) {
            STEEL_PRAGMA_UNROLL
            for (short r = 0; r < 2; ++r) p.rows[f][r] = *reinterpret_cast<const device vec<T_, 4>*>(q + (query[r] + uint(f) * S * 256u + step * 16u));
        }
        return p;
    };
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, metal::execution_simdgroup> product;
    auto left = product.template get_left_input_cooperative_tensor<T_, T_, float>();
    auto right = product.template get_right_input_cooperative_tensor<T_, T_, float>();
    using Sum = decltype(product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>());
    Sum sum0, sum1, sum2, sum3;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 16; ++i) { sum0[i] = 0.0f; sum1[i] = 0.0f; sum2[i] = 0.0f; sum3[i] = 0.0f; }
    auto next = ask(0u);
    for (uint step = 0u; step < 16u; ++step) {
        const auto here = next;
        if (step < 15u) next = ask(step + 1u);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 16; ++i) right[i] = here.keys[i / 4][i % 4];
        const auto add = [&](const short f, thread Sum& sum) {
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < 8; ++i) left[i] = here.rows[f][i / 4][i % 4];
            product.run(left, right, sum);
        };
        add(0, sum0);
        if constexpr (F > 1) add(1, sum1);
        if constexpr (F > 2) { add(2, sum2); add(3, sum3); }
    }
    float total[F][16];  // each sum named once: a choice between them by index would put all in memory
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 16; ++i) {
        total[0][i] = sum0[i];
        if constexpr (F > 1) total[1][i] = sum1[i];
        if constexpr (F > 2) { total[2][i] = sum2[i]; total[3][i] = sum3[i]; }
    }
    STEEL_PRAGMA_UNROLL
    for (short n = 0; n < 2; ++n) {
        const uint i = first + uint(n * 4 + at.x / 4);
        if (i >= lit) continue;
        const uint4 keys = 4u * uint(block[i]) + uint4(0u, 1u, 2u, 3u);
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
            const uint own = row[r] < S ? uint(place[row[r] * BLOCKS + uint(block[i])]) : 0xFFFFu;
            if (own == 0xFFFFu) continue;
            const uint4 to = row[r] * T + metal::min(keys, T - 1u);
            const bool4 sees = keys < T && bool4(mask[to.x], mask[to.y], mask[to.z], mask[to.w]);
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < F; ++f) {
                vec<T_, 4> score;
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; ++c) score[c] = sees[c] ? static_cast<T_>(total[f][n * 8 + r * 4 + c]) : Limits<T_>::finite_min;
                *reinterpret_cast<device vec<T_, 4>*>(plane + (((head + uint(f)) * S + row[r]) * uint(WIDTH) + own) * 4u) = score;
            }
        }
    }
// END scores.source

// MARK: - chances.source
    // MLX's softmax of a row of more than 4,096 keys, told by the keys the row sees. MLX gives 1,024 lanes four keys each, turn after turn;
    // a lane keeps its largest score and its own sum, 32 lanes put theirs together, then 32 groups. A key nobody sees has the lowest
    // number there is, its share is exactly zero and it changes no sum; a lane without a seen key holds zero.
    constexpr uint LANES = 1024u;
    threadgroup float largest[LANES], part[LANES], most_of[32], part_of[32];
    const uint line = threadgroup_position_in_grid.x, row = line % uint(plane_shape[2]), count = seen_count[row];
    const uint self = thread_position_in_threadgroup.x, all = threads_per_threadgroup.x, lane = thread_index_in_simdgroup;
    const device ushort* block = seen + row * uint(WIDTH);
    const device vec<T_, 4>* score = reinterpret_cast<const device vec<T_, 4>*>(plane) + line * uint(WIDTH);
    for (uint i = self; i < LANES; i += all) { largest[i] = Limits<float>::finite_min; part[i] = 0.0f; }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint turn = 1u, start = 0u; start < count; ++turn) {
        uint end = count, low = start;  // the blocks of this turn: a lane has at most one
        while (low < end) {
            const uint middle = (low + end) / 2u;
            if (uint(block[middle]) < turn * LANES) low = middle + 1u; else end = middle;
        }
        for (uint i = start + self; i < end; i += all) {
            const uint l = uint(block[i]) % LANES;
            const float4 value = float4(score[i]);
            const float before = largest[l];
            float most = before, sum = part[l];
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) most = most < value[c] ? value[c] : most;
            sum *= metal::fast::exp(before - most);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) sum += metal::fast::exp(value[c] - most);
            largest[l] = most;
            part[l] = sum;
        }
        start = end;
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    for (uint g = simdgroup_index_in_threadgroup; g < 32u; g += all / 32u) {
        const float before = largest[g * 32u + lane], most = metal::simd_max(before);
        float sum = part[g * 32u + lane];
        sum *= metal::fast::exp(before - most);
        sum = metal::simd_sum(sum);
        if (lane == 0u) { most_of[g] = most; part_of[g] = sum; }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    const float before = most_of[lane], most = metal::simd_max(before);
    float sum = part_of[lane];
    sum *= metal::fast::exp(before - most);
    sum = metal::simd_sum(sum);
    const float share = 1.0f / sum;
    device vec<T_, 4>* out = reinterpret_cast<device vec<T_, 4>*>(chances) + line * uint(WIDTH);
    for (uint i = self; i < count; i += all) {
        vec<T_, 4> chance;
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; ++c) chance[c] = static_cast<T_>(metal::fast::exp(float(score[i][c]) - most) * share);
        out[i] = chance;
    }
// END chances.source

// MARK: - values.source
    // 16 rows by 32 numbers of the value for F query heads. The library adds the keys in steps of 16; a step that none of the 16 rows sees
    // would add zeros, so the steps that are left are taken in order. Looking up where a row keeps its chances runs two steps ahead.
    const uint S = uint(chances_shape[2]), T = uint(v_shape[2]), BLOCKS = (T + 3u) / 4u, STEPS = (T + 15u) / 16u;
    const uint tile = threadgroup_position_in_grid.y, head = threadgroup_position_in_grid.z * uint(F), lit = lit_count[2u * tile + 1u];
    const short2 at = BaseNAXFrag::get_coord();
    const uint column = simdgroup_index_in_threadgroup * 32u + uint(at.x);
    const device ushort* step_of = steps + tile * STEPS;
    uint row[2], found[2], line[2];
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; ++r) {
        row[r] = 16u * tile + uint(at.y + 8 * r);
        const uint own = metal::min(row[r], S - 1u);
        found[r] = own * BLOCKS;
        line[r] = (head * S + own) * uint(WIDTH);
    }
    const uint value0 = (head / uint(REPEAT)) * uint(v_strides[1]) + column;
    struct Where { uint step, place[2]; };
    struct Trip { vec<T_, 4> chance[F][2], value[2][2]; };
    const auto find = [&](const uint i) {
        Where w;
        w.step = uint(step_of[metal::min(i, lit - 1u)]);
        const uint block = 4u * w.step + uint(at.x) / 4u;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) w.place[r] = block < BLOCKS ? uint(place[found[r] + metal::min(block, BLOCKS - 1u)]) : 0xFFFFu;
        return w;
    };
    const auto ask = [&](const thread Where& w) {
        Trip p;
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; ++r) {
            const bool sees = w.place[r] != 0xFFFFu;
            const uint from = (line[r] + (sees ? w.place[r] : 0u)) * 4u;
            STEEL_PRAGMA_UNROLL
            for (short f = 0; f < F; ++f) p.chance[f][r] = select(vec<T_, 4>(T_(0)), *reinterpret_cast<const device vec<T_, 4>*>(chances + (from + uint(f) * S * uint(WIDTH) * 4u)), sees);
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; ++j) {
            const uint from = value0 + metal::min(16u * w.step + uint(at.y + 8 * j), T - 1u) * uint(v_strides[2]);
            p.value[j][0] = *reinterpret_cast<const device vec<T_, 4>*>(v + from);
            p.value[j][1] = *reinterpret_cast<const device vec<T_, 4>*>(v + (from + 16u));
        }
        return p;
    };
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, metal::execution_simdgroup> product;
    auto left = product.template get_left_input_cooperative_tensor<T_, T_, float>();
    auto right = product.template get_right_input_cooperative_tensor<T_, T_, float>();
    using Sum = decltype(product.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>());
    Sum sum0, sum1, sum2, sum3;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 16; ++i) { sum0[i] = 0.0f; sum1[i] = 0.0f; sum2[i] = 0.0f; sum3[i] = 0.0f; }
    Where soon = find(1u);
    auto next = ask(find(0u));
    for (uint i = 0u; i < lit; ++i) {
        const auto here = next;
        if (i + 1u < lit) {
            next = ask(soon);
            soon = find(i + 2u);
        }
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; ++j) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) { right[j * 4 + c] = here.value[j][0][c]; right[8 + j * 4 + c] = here.value[j][1][c]; }
        }
        const auto add = [&](const short f, thread Sum& sum) {
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 8; ++c) left[c] = here.chance[f][c / 4][c % 4];
            product.run(left, right, sum);
        };
        add(0, sum0);
        if constexpr (F > 1) add(1, sum1);
        if constexpr (F > 2) { add(2, sum2); add(3, sum3); }
    }
    float total[F][16];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < 16; ++i) {
        total[0][i] = sum0[i];
        if constexpr (F > 1) total[1][i] = sum1[i];
        if constexpr (F > 2) { total[2][i] = sum2[i]; total[3][i] = sum3[i]; }
    }
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; ++r) {
        if (row[r] >= S) continue;
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < F; ++f) {
            device T_* out = y + (((head + uint(f)) * S + row[r]) * 256u + column);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; ++c) {
                out[c] = static_cast<T_>(total[f][r * 4 + c]);
                out[16 + c] = static_cast<T_>(total[f][8 + r * 4 + c]);
            }
        }
    }
// END values.source
