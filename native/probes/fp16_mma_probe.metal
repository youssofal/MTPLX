// Standalone M1-M4 Mixed-Precision Simdgroup MMA Microbenchmark & Parity Probe.
//
// Measures two distinct hypotheses independently on Apple Silicon GPUs:
//   1. Halved threadgroup staging (half A/B tiles: 7.5 KiB vs float A/B tiles: 13.5 KiB)
//      with float-operand MMA (`mtplx_probe_gemm_f16stage_f32mma_f32` vs
//      `mtplx_probe_gemm_f32_f32_f32`).
//   2. Mixed-precision `simdgroup_half8x8 x simdgroup_half8x8 -> simdgroup_float8x8`
//      vs `simdgroup_float8x8 x simdgroup_float8x8 -> simdgroup_float8x8`
//      (`mtplx_probe_gemm_f16_f16_f32` vs `mtplx_probe_gemm_f16stage_f32mma_f32`,
//      plus pure compute-bound ALU saturation kernels
//      `mtplx_probe_alu_half8x8_to_float` vs `mtplx_probe_alu_float8x8_to_float`).
//
// Pure public Metal Shading Language (<metal_stdlib>, <metal_simdgroup_matrix>):
// zero private framework headers; verified offline under:
//   xcrun -sdk macosx metal -std=macos-metal2.3 -Wall -Werror -c
//   xcrun -sdk macosx metal -std=metal3.1       -Wall -Werror -c
//   xcrun -sdk macosx metal -std=metal4.0       -Wall -Werror -c

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

struct MtplxProbeParams {
    uint M;      // rows of A and C (multiple of 32)
    uint N;      // rows of B^T / cols of C (multiple of 64)
    uint K;      // shared reduction dimension (multiple of 32)
    uint iters;  // inner repeat count (1 for numerical parity, >1 for timing)
};

// ---------------------------------------------------------------------------
// 1. GEMM Tile: half TG staging + simdgroup_half8x8 x half8x8 -> float8x8
//    C[M, N] = A[M, K] * B[N, K]^T   (BM=32, BN=64, BK=32, 4 simdgroups / 128 threads)
// ---------------------------------------------------------------------------
kernel void mtplx_probe_gemm_f16_f16_f32(
    const device half* A [[buffer(0)]],
    const device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant MtplxProbeParams& params [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint STRIDE_H = 40u;  // 80 B/row: 16-byte aligned and bank-conflict-free

    threadgroup union {
        struct {
            half sa[BM * STRIDE_H];  // 2,560 B
            half sb[BN * STRIDE_H];  // 5,120 B
        } stage;                     // 7,680 B (7.5 KiB)
        float out_stage[BM * BN];    // 8,192 B (8.0 KiB)
        uint4 _align16;
    } tg;

    const uint row0 = tg_pos.y * BM;
    const uint col0 = tg_pos.x * BN;
    if (row0 >= params.M || col0 >= params.N) {
        return;
    }

    const uint own_row = 16u * (sg >> 1u);
    const uint own_col = 32u * (sg & 1u);
    const uint a_r = tid >> 2u;
    const uint a_c = (tid & 3u) * 8u;
    const uint b_r = tid >> 1u;
    const uint b_c = (tid & 1u) * 16u;

    const uint K = params.K;
    const uint steps = K / BK;
    const uint iters = max(params.iters, 1u);

    const device uint4* a_base = reinterpret_cast<const device uint4*>(
        A + size_t(row0 + a_r) * size_t(K) + size_t(a_c));
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(
        tg.stage.sa + a_r * STRIDE_H + a_c);

    const device uint4* b_base = reinterpret_cast<const device uint4*>(
        B + size_t(col0 + b_r) * size_t(K) + size_t(b_c));
    threadgroup uint4* b_dst = reinterpret_cast<threadgroup uint4*>(
        tg.stage.sb + b_r * STRIDE_H + b_c);

    simdgroup_float8x8 acc[2][4];
    for (uint m = 0u; m < 2u; ++m) {
        for (uint n = 0u; n < 4u; ++n) {
            acc[m][n] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint rep = 0u; rep < iters; ++rep) {
        for (uint step = 0u; step < steps; ++step) {
            const uint4 av = a_base[step * 4u];
            const uint4 bv0 = b_base[step * 4u];
            const uint4 bv1 = b_base[step * 4u + 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *a_dst = av;
            b_dst[0] = bv0;
            b_dst[1] = bv1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 ah[2], bh[4];
                for (uint m = 0u; m < 2u; ++m) {
                    simdgroup_load(ah[m], tg.stage.sa + (own_row + m * 8u) * STRIDE_H + kk,
                                   STRIDE_H, ulong2(0u, 0u), false);
                }
                for (uint n = 0u; n < 4u; ++n) {
                    simdgroup_load(bh[n], tg.stage.sb + (own_col + n * 8u) * STRIDE_H + kk,
                                   STRIDE_H, ulong2(0u, 0u), true);
                }
                for (uint m = 0u; m < 2u; ++m) {
                    for (uint n = 0u; n < 4u; ++n) {
                        simdgroup_multiply_accumulate(acc[m][n], ah[m], bh[n], acc[m][n]);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < 2u; ++m) {
        for (uint n = 0u; n < 4u; ++n) {
            simdgroup_store(acc[m][n], tg.out_stage + (own_row + m * 8u) * BN + (own_col + n * 8u), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        C[size_t(row0 + r) * size_t(params.N) + size_t(col0 + c)] = tg.out_stage[idx];
    }
}

// ---------------------------------------------------------------------------
// 2. GEMM Tile: identical half TG staging + widened simdgroup_float8x8 MMA
//    Isolates staging/occupancy win from MMA operand precision.
// ---------------------------------------------------------------------------
kernel void mtplx_probe_gemm_f16stage_f32mma_f32(
    const device half* A [[buffer(0)]],
    const device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant MtplxProbeParams& params [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint STRIDE_H = 40u;

    threadgroup union {
        struct {
            half sa[BM * STRIDE_H];
            half sb[BN * STRIDE_H];
        } stage;
        float out_stage[BM * BN];
        uint4 _align16;
    } tg;

    const uint row0 = tg_pos.y * BM;
    const uint col0 = tg_pos.x * BN;
    if (row0 >= params.M || col0 >= params.N) {
        return;
    }

    const uint own_row = 16u * (sg >> 1u);
    const uint own_col = 32u * (sg & 1u);
    const uint a_r = tid >> 2u;
    const uint a_c = (tid & 3u) * 8u;
    const uint b_r = tid >> 1u;
    const uint b_c = (tid & 1u) * 16u;

    const uint K = params.K;
    const uint steps = K / BK;
    const uint iters = max(params.iters, 1u);

    const device uint4* a_base = reinterpret_cast<const device uint4*>(
        A + size_t(row0 + a_r) * size_t(K) + size_t(a_c));
    threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(
        tg.stage.sa + a_r * STRIDE_H + a_c);

    const device uint4* b_base = reinterpret_cast<const device uint4*>(
        B + size_t(col0 + b_r) * size_t(K) + size_t(b_c));
    threadgroup uint4* b_dst = reinterpret_cast<threadgroup uint4*>(
        tg.stage.sb + b_r * STRIDE_H + b_c);

    simdgroup_float8x8 acc[2][4];
    for (uint m = 0u; m < 2u; ++m) {
        for (uint n = 0u; n < 4u; ++n) {
            acc[m][n] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint rep = 0u; rep < iters; ++rep) {
        for (uint step = 0u; step < steps; ++step) {
            const uint4 av = a_base[step * 4u];
            const uint4 bv0 = b_base[step * 4u];
            const uint4 bv1 = b_base[step * 4u + 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *a_dst = av;
            b_dst[0] = bv0;
            b_dst[1] = bv1;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_half8x8 ah[2], bh[4];
                simdgroup_float8x8 af[2], bf[4];
                for (uint m = 0u; m < 2u; ++m) {
                    simdgroup_load(ah[m], tg.stage.sa + (own_row + m * 8u) * STRIDE_H + kk,
                                   STRIDE_H, ulong2(0u, 0u), false);
                    af[m].thread_elements()[0] = float(ah[m].thread_elements()[0]);
                    af[m].thread_elements()[1] = float(ah[m].thread_elements()[1]);
                }
                for (uint n = 0u; n < 4u; ++n) {
                    simdgroup_load(bh[n], tg.stage.sb + (own_col + n * 8u) * STRIDE_H + kk,
                                   STRIDE_H, ulong2(0u, 0u), true);
                    bf[n].thread_elements()[0] = float(bh[n].thread_elements()[0]);
                    bf[n].thread_elements()[1] = float(bh[n].thread_elements()[1]);
                }
                for (uint m = 0u; m < 2u; ++m) {
                    for (uint n = 0u; n < 4u; ++n) {
                        simdgroup_multiply_accumulate(acc[m][n], af[m], bf[n], acc[m][n]);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < 2u; ++m) {
        for (uint n = 0u; n < 4u; ++n) {
            simdgroup_store(acc[m][n], tg.out_stage + (own_row + m * 8u) * BN + (own_col + n * 8u), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        C[size_t(row0 + r) * size_t(params.N) + size_t(col0 + c)] = tg.out_stage[idx];
    }
}

// ---------------------------------------------------------------------------
// 3. Reference GEMM Tile: float TG staging + simdgroup_float8x8 x float8x8 -> float8x8
// ---------------------------------------------------------------------------
kernel void mtplx_probe_gemm_f32_f32_f32(
    const device half* A [[buffer(0)]],
    const device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant MtplxProbeParams& params [[buffer(3)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;
    constexpr uint STRIDE_F = 36u;

    threadgroup float sa[BM * STRIDE_F];  // 4,608 B
    threadgroup float sb[BN * STRIDE_F];  // 9,216 B (13.5 KiB total)

    const uint row0 = tg_pos.y * BM;
    const uint col0 = tg_pos.x * BN;
    if (row0 >= params.M || col0 >= params.N) {
        return;
    }

    const uint own_row = 16u * (sg >> 1u);
    const uint own_col = 32u * (sg & 1u);
    const uint a_r = tid >> 2u;
    const uint a_c = (tid & 3u) * 8u;
    const uint b_r = tid >> 1u;
    const uint b_c = (tid & 1u) * 16u;

    const uint K = params.K;
    const uint steps = K / BK;
    const uint iters = max(params.iters, 1u);

    const device half* a_base = A + size_t(row0 + a_r) * size_t(K) + size_t(a_c);
    const device half* b_base = B + size_t(col0 + b_r) * size_t(K) + size_t(b_c);
    threadgroup float* a_dst = sa + a_r * STRIDE_F + a_c;
    threadgroup float* b_dst = sb + b_r * STRIDE_F + b_c;

    simdgroup_float8x8 acc[2][4];
    for (uint m = 0u; m < 2u; ++m) {
        for (uint n = 0u; n < 4u; ++n) {
            acc[m][n] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint rep = 0u; rep < iters; ++rep) {
        for (uint step = 0u; step < steps; ++step) {
            const uint depth = step * BK;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0u; i < 8u; ++i) {
                a_dst[i] = float(a_base[depth + i]);
            }
            for (uint i = 0u; i < 16u; ++i) {
                b_dst[i] = float(b_base[depth + i]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < BK; kk += 8u) {
                simdgroup_float8x8 af[2], bf[4];
                for (uint m = 0u; m < 2u; ++m) {
                    simdgroup_load(af[m], sa + (own_row + m * 8u) * STRIDE_F + kk,
                                   STRIDE_F, ulong2(0u, 0u), false);
                }
                for (uint n = 0u; n < 4u; ++n) {
                    simdgroup_load(bf[n], sb + (own_col + n * 8u) * STRIDE_F + kk,
                                   STRIDE_F, ulong2(0u, 0u), true);
                }
                for (uint m = 0u; m < 2u; ++m) {
                    for (uint n = 0u; n < 4u; ++n) {
                        simdgroup_multiply_accumulate(acc[m][n], af[m], bf[n], acc[m][n]);
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Reuse sb (64 * 36 = 2,304 floats >= 32 * 64 = 2,048 floats) for coalesced stores.
    for (uint m = 0u; m < 2u; ++m) {
        for (uint n = 0u; n < 4u; ++n) {
            simdgroup_store(acc[m][n], sb + (own_row + m * 8u) * BN + (own_col + n * 8u), BN);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128u) {
        const uint r = idx >> 6u;
        const uint c = idx & 63u;
        C[size_t(row0 + r) * size_t(params.N) + size_t(col0 + c)] = sb[idx];
    }
}

// ---------------------------------------------------------------------------
// 4. Compute-Bound ALU Saturation Probes (zero memory traffic inside loop)
//    Directly compares hardware throughput of:
//      - simdgroup_half8x8  x simdgroup_half8x8  -> simdgroup_float8x8
//      - simdgroup_float8x8 x simdgroup_float8x8 -> simdgroup_float8x8
// ---------------------------------------------------------------------------
kernel void mtplx_probe_alu_half8x8_to_float(
    const device half* seed_a [[buffer(0)]],
    const device half* seed_b [[buffer(1)]],
    device float* sink_out [[buffer(2)]],
    constant uint& iters [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
    simdgroup_load(a0, seed_a, 8u);
    simdgroup_load(a1, seed_a + 64u, 8u);
    simdgroup_load(b0, seed_b, 8u);
    simdgroup_load(b1, seed_b + 64u, 8u);
    simdgroup_load(b2, seed_b + 128u, 8u);
    simdgroup_load(b3, seed_b + 192u, 8u);

    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c02 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c03 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c12 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c13 = simdgroup_float8x8(0.0f);

    for (uint i = 0u; i < iters; ++i) {
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c02, a0, b2, c02);
        simdgroup_multiply_accumulate(c03, a0, b3, c03);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
        simdgroup_multiply_accumulate(c12, a1, b2, c12);
        simdgroup_multiply_accumulate(c13, a1, b3, c13);
    }

    // Fold all 8 accumulators so the compiler retains every MMA instruction.
    c00.thread_elements()[0] += c01.thread_elements()[0] + c02.thread_elements()[0] + c03.thread_elements()[0]
                              + c10.thread_elements()[0] + c11.thread_elements()[0] + c12.thread_elements()[0]
                              + c13.thread_elements()[0];
    c00.thread_elements()[1] += c01.thread_elements()[1] + c02.thread_elements()[1] + c03.thread_elements()[1]
                              + c10.thread_elements()[1] + c11.thread_elements()[1] + c12.thread_elements()[1]
                              + c13.thread_elements()[1];
    simdgroup_store(c00, sink_out + size_t(tg_id * 4u + sg) * 64u, 8u);
}

kernel void mtplx_probe_alu_float8x8_to_float(
    const device float* seed_a [[buffer(0)]],
    const device float* seed_b [[buffer(1)]],
    device float* sink_out [[buffer(2)]],
    constant uint& iters [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
    simdgroup_load(a0, seed_a, 8u);
    simdgroup_load(a1, seed_a + 64u, 8u);
    simdgroup_load(b0, seed_b, 8u);
    simdgroup_load(b1, seed_b + 64u, 8u);
    simdgroup_load(b2, seed_b + 128u, 8u);
    simdgroup_load(b3, seed_b + 192u, 8u);

    simdgroup_float8x8 c00 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c01 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c02 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c03 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c10 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c11 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c12 = simdgroup_float8x8(0.0f);
    simdgroup_float8x8 c13 = simdgroup_float8x8(0.0f);

    for (uint i = 0u; i < iters; ++i) {
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c02, a0, b2, c02);
        simdgroup_multiply_accumulate(c03, a0, b3, c03);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
        simdgroup_multiply_accumulate(c12, a1, b2, c12);
        simdgroup_multiply_accumulate(c13, a1, b3, c13);
    }

    c00.thread_elements()[0] += c01.thread_elements()[0] + c02.thread_elements()[0] + c03.thread_elements()[0]
                              + c10.thread_elements()[0] + c11.thread_elements()[0] + c12.thread_elements()[0]
                              + c13.thread_elements()[0];
    c00.thread_elements()[1] += c01.thread_elements()[1] + c02.thread_elements()[1] + c03.thread_elements()[1]
                              + c10.thread_elements()[1] + c11.thread_elements()[1] + c12.thread_elements()[1]
                              + c13.thread_elements()[1];
    simdgroup_store(c00, sink_out + size_t(tg_id * 4u + sg) * 64u, 8u);
}
