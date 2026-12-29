// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The Metal kernels of plain_mixers.py. Each piece between MARK and END reaches Metal exactly as written.
// "unit.header" of prompt_mixer.metal stands in front of them (the unit's lanes).

// MARK: - sums.header
// 16 rows by OUTS outputs, 16 columns at a time added to what is there, from zero: the library's order. The unit adds that way too when it
// is handed 32 columns at once, which 16 outputs leave room for: half as many runs. A lane brings four neighbouring columns of two rows and
// of OUTS / 8 outputs, for each 16 columns. It asks memory for AHEAD steps of 32 columns at once, so it waits less often.
template <typename T, int COLUMNS, int OUTS, int AHEAD>
inline void mtplx_plain_sums(const thread array<const device uint2*, 2>& rows, const thread array<const device uint2*, OUTS / 8>& outputs, thread float* out) {
    constexpr int STEPS = COLUMNS / 32, SIXTEENS = 32 / OUTS;
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        16, OUTS, 16 * SIXTEENS, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, metal::execution_simdgroup> multiply;
    auto left = multiply.template get_left_input_cooperative_tensor<T, T, float>();
    auto right = multiply.template get_right_input_cooperative_tensor<T, T, float>();
    auto sum = multiply.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    HC_UNROLL for (short i = 0; i < OUTS / 2; ++i) sum[i] = 0.0f;

    uint2 a[AHEAD][2][2], b[AHEAD][2][OUTS / 8];
    const auto ask = [&](const short slot, const int step) {
        HC_UNROLL for (short h = 0; h < 2; ++h) {
            HC_UNROLL for (short r = 0; r < 2; ++r) a[slot][h][r] = rows[r][8 * step + 4 * h];
            HC_UNROLL for (short n = 0; n < OUTS / 8; ++n) b[slot][h][n] = outputs[n][8 * step + 4 * h];
        }
    };
    HC_UNROLL for (short slot = 0; slot < AHEAD; ++slot) ask(slot, slot);
    for (int step = 0; step < STEPS; step += AHEAD) {
        HC_UNROLL for (short slot = 0; slot < AHEAD; ++slot) {
            HC_UNROLL for (short first = 0; first < 2; first += SIXTEENS) {
                HC_UNROLL for (short h = 0; h < SIXTEENS; ++h) {
                    HC_UNROLL for (short r = 0; r < 2; ++r) {
                        const vec<T, 4> v = as_type<vec<T, 4>>(a[slot][first + h][r]);
                        HC_UNROLL for (short i = 0; i < 4; ++i) left[8 * h + 4 * r + i] = v[i];
                    }
                    HC_UNROLL for (short n = 0; n < OUTS / 8; ++n) {
                        const vec<T, 4> v = as_type<vec<T, 4>>(b[slot][first + h][n]);
                        HC_UNROLL for (short i = 0; i < 4; ++i) right[OUTS / 2 * h + 4 * n + i] = v[i];
                    }
                }
                multiply.run(left, right, sum);
            }
        }
        HC_UNROLL for (short slot = 0; slot < AHEAD; ++slot) ask(slot, min(step + slot + AHEAD, STEPS - 1));
    }
    HC_UNROLL for (short i = 0; i < OUTS / 2; ++i) out[i] = sum[i];
}
// END sums.header

// MARK: - down
    // Two SIMD groups, one for each half of the columns; the gates that come next stand behind their sum.
    #pragma clang fp contract(off)
    constexpr int OUTS = 16;
    threadgroup float halves[2][16][OUTS];
    const int rows = int(normed_shape[0]), row0 = int(threadgroup_position_in_grid.y) * 16, out0 = int(threadgroup_position_in_grid.x) * OUTS;
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));  // this lane's first column and first row in a piece of 16 x 16
    const int half_ = int(simdgroup_index_in_threadgroup), first = half_ * (K / 2) + at.x;

    array<const device uint2*, 2> x;
    array<const device uint2*, OUTS / 8> w;  // past the end the last one is repeated: rows and outputs never meet, and only real ones are written
    HC_UNROLL for (short r = 0; r < 2; ++r) x[r] = (const device uint2*)(normed + size_t(min(row0 + at.y + 8 * r, rows - 1)) * K + first);
    HC_UNROLL for (short m = 0; m < OUTS / 8; ++m) {
        const int n = min(out0 + at.y + 8 * m, N - 1);
        w[m] = (const device uint2*)((n < LOWRANK ? w_down + size_t(n) * K : w_inject + size_t(n - LOWRANK) * K) + first);
    }
    float sums[OUTS / 2];
    mtplx_plain_sums<T, K / 2, OUTS, AHEAD>(x, w, sums);
    HC_UNROLL for (short i = 0; i < OUTS / 2; ++i) halves[half_][at.y + 8 * (i >> 2)][at.x + (i & 3)] = sums[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int e = int(thread_position_in_threadgroup.x); e < 16 * OUTS; e += 64) {
        const int row = row0 + e / OUTS, n = out0 + e % OUTS;
        if (row >= rows || n >= N) continue;
        const T whole = T(halves[0][e / OUTS][e % OUTS] + halves[1][e / OUTS][e % OUTS]), scaled = whole / T(HC);
        const T gate = sigmoid[as_type<ushort>(scaled)];
        if (n < LOWRANK) mix[size_t(row) * LOWRANK + n] = scaled * gate;
#if WRITES
        else inject[size_t(row) * HC + n - LOWRANK] = T(2) * gate;
#endif
    }
// END down

// MARK: - up
    // Four SIMD groups, one for each stream; the mean of the four behind their gates is what the layer reads.
    #pragma clang fp contract(off)
    constexpr int D = K / HC;
    threadgroup T gates[HC][16][32];
    const int rows = int(mix_shape[0]), row0 = int(threadgroup_position_in_grid.y) * 16, out0 = int(threadgroup_position_in_grid.x) * 32;
    const short2 at = hc_nax_coord(ushort(thread_index_in_simdgroup));
    const int stream = int(simdgroup_index_in_threadgroup);

    array<const device uint2*, 2> x;
    array<const device uint2*, 4> w;
    HC_UNROLL for (short r = 0; r < 2; ++r) x[r] = (const device uint2*)(mix + size_t(min(row0 + at.y + 8 * r, rows - 1)) * LOWRANK + at.x);
    HC_UNROLL for (short m = 0; m < 4; ++m) w[m] = (const device uint2*)(w_up + size_t(stream * D + out0 + at.y + 8 * m) * LOWRANK + at.x);
    float sums[16];
    mtplx_plain_sums<T, LOWRANK, 32, AHEAD>(x, w, sums);
    HC_UNROLL for (short i = 0; i < 16; ++i) gates[stream][at.y + 8 * ((i >> 2) & 1)][(i >> 3) * 16 + at.x + (i & 3)] = sigmoid[65536 + as_type<ushort>(T(sums[i]))];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int e = int(thread_position_in_threadgroup.x); e < 512; e += 32 * HC) {
        const int row = row0 + e / 32, place = out0 + e % 32;
        if (row >= rows) continue;
        T total = T(0);
        HC_UNROLL for (int s = 0; s < HC; ++s) {  // as the library's reduce: every stream from +0, then in their order
            const T lane = T(gates[s][e / 32][e % 32] * normed[size_t(row) * K + size_t(s * D + place)]) + T(0);
            total = s == 0 ? lane : T(lane + total);
        }
        mixed[size_t(row) * D + place] = total * T(1.0f / float(HC));
    }
// END up
