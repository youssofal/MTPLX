"""Optimized grouped NVFP4 prompt products for FP16 Inkling on Apple M1 Max."""
from functools import lru_cache
import mlx.core as mx
from mtplx.models.inkling.fast import library_gemm, prompt_experts

BM, BN, BK = 32, 64, 32

PRODUCT_ROUNDED = """
    const uint lane = thread_index_in_threadgroup;
    const int tile = threadgroup_position_in_grid.y;
    const int col = threadgroup_position_in_grid.x * 64;
    if (tile >= tiles[E]) return;
    int lo = 0, hi = E;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (tiles[mid] <= tile) lo = mid;
        else hi = mid;
    }
    const int first = starts[lo] + (tile - tiles[lo]) * 32;
    const int rows = min(32, starts[lo + 1] - first);
    constexpr int LD = 40;
    threadgroup half A[32 * LD];
    threadgroup half B[64 * LD];

    using MMA = mlx::steel::BlockMMA<half, float, 32, 64, 32, 2, 2, false, true, LD, LD>;
    MMA mma(simdgroup_index_in_threadgroup, thread_index_in_simdgroup);

    const int a_row = int(lane >> 2);
    const int a_col = int(lane & 3u) * 8;
    const int a_ix = a_row < rows ? (MAPPED ? int(rowmap[first + a_row]) : first + a_row) : 0;
    const device uint4* a_src = (const device uint4*)(x + size_t(a_ix) * K + a_col);
    threadgroup uint4* a_dst = (threadgroup uint4*)(A + a_row * LD + a_col);

    const int b_row = int(lane >> 1);
    const int b_col = int(lane & 1u) * 16;
    const size_t w_row_base = (size_t(lo) * N + col + b_row) * (K / 8);
    const size_t s_row_base = (size_t(lo) * N + col + b_row) * (K / 16);
    const device uint2* w_src = (const device uint2*)(w + w_row_base + b_col / 8);
    const device uint8_t* s_src = scales + s_row_base + b_col / 16;
    threadgroup half4* b_dst = (threadgroup half4*)(B + b_row * LD + b_col);

    for (int k = 0; k < K; k += 32) {
        const uint4 av = a_src[k >> 3];
        const uint2 words = w_src[k >> 4];
        const float scale = mtplx_e4m3(s_src[k >> 4]);
        half4 b0(half(mtplx_e2m1(words.x) * scale),
                 half(mtplx_e2m1(words.x >> 4) * scale),
                 half(mtplx_e2m1(words.x >> 8) * scale),
                 half(mtplx_e2m1(words.x >> 12) * scale));
        half4 b1(half(mtplx_e2m1(words.x >> 16) * scale),
                 half(mtplx_e2m1(words.x >> 20) * scale),
                 half(mtplx_e2m1(words.x >> 24) * scale),
                 half(mtplx_e2m1(words.x >> 28) * scale));
        half4 b2(half(mtplx_e2m1(words.y) * scale),
                 half(mtplx_e2m1(words.y >> 4) * scale),
                 half(mtplx_e2m1(words.y >> 8) * scale),
                 half(mtplx_e2m1(words.y >> 12) * scale));
        half4 b3(half(mtplx_e2m1(words.y >> 16) * scale),
                 half(mtplx_e2m1(words.y >> 20) * scale),
                 half(mtplx_e2m1(words.y >> 24) * scale),
                 half(mtplx_e2m1(words.y >> 28) * scale));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        *a_dst = av;
        b_dst[0] = b0; b_dst[1] = b1; b_dst[2] = b2; b_dst[3] = b3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.mma(A, B);
    }

    const float exp_scale = expert_outer[lo];
    device half* dst = y + size_t(first) * N + col;
    float rscales[2];
    for (short i = 0; i < 2; ++i) {
        const short r = mma.sm + i * 16;
        if (r < rows) {
            const int ix = MAPPED ? int(rowmap[first + r]) : (first + r);
            rscales[i] = row_outer[ix] * exp_scale;
        } else {
            rscales[i] = 0.0f;
        }
    }
    for (short i = 0; i < 2; ++i) {
        const short r = mma.sm + i * 16;
        if (r >= rows) continue;
        const float sc = rscales[i];
        device half* drow = dst + size_t(r) * N + mma.sn;
        for (short j = 0; j < 4; ++j) {
            const auto frag = mma.Ctile.frag_at(i, j);
            drow[j * 16] = static_cast<half>(frag[0] * sc);
            drow[j * 16 + 1] = static_cast<half>(frag[1] * sc);
        }
    }
"""


@lru_cache(maxsize=1)
def kernel():
    header = library_gemm._joined(["mlx/backend/metal/kernels/steel/gemm/mma.h"])
    codebook = prompt_experts.DECODE.split("// An 8-bit E8M0")[0]
    return mx.fast.metal_kernel(
        name="inkling_m1_nvfp4_grouped_half_rounded",
        input_names=["x", "w", "scales", "tiles", "starts", "rowmap", "row_outer", "expert_outer"],
        output_names=["y"],
        header=header + "\n" + codebook,
        source=PRODUCT_ROUNDED,
    )


def product(x, packed, tiles, starts, pairs, rowmap=None, rounded=None):
    width = x.shape[-1]
    experts, out_width, words = packed.codes.shape
    assert x.dtype == mx.float16 and words * 8 == width and out_width % BN == 0 and width % BK == 0
    assert rounded is not None
    out_dtype, row_outer, expert_outer = rounded
    assert out_dtype == mx.float16
    tiles_bound = (pairs + BM - 1) // BM + experts - 1
    return kernel()(
        inputs=[
            x, packed.codes, packed.scales, tiles, starts,
            rowmap if rowmap is not None else starts,
            row_outer, expert_outer,
        ],
        template=[("MAPPED", rowmap is not None), ("E", experts), ("K", width), ("N", out_width)],
        grid=(out_width // BN * 128, tiles_bound, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(pairs, 1, out_width)],
        output_dtypes=[mx.float16],
    )[0]
