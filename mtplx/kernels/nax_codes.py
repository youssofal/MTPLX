# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense products of a shared round that never unpack a weight (M5 and later).

``x (q s + b) = s (x q) + b (sum of x)``. The matrix units read the packed 8-bit codes as they
lie in memory, so a group of 64 weights costs one scale and one bias. Nothing is rounded before
the output, which makes the result closer to the exact product than one that unpacks into 16 bits.
The sums run in another order than the row-stable kernels' (class C), so a lossless stream alone
keeps those. Shapes are read at run time: two pipelines, up to 8 rows and up to 16, serve every matrix.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.kernels.first_use import Mismatch

CUT = "group_products"
#: Rows of a shared round: 2 to 8 drafting streams with one to three drafts each, or plain ones.
ROWS = range(4, 17)
MAX_K = 4096
GROUP = 64
#: Up to this many output columns eight SIMD groups share a block of 32, above it four do: a narrow
#: matrix has to fill every core, a wide one reads its rows in longer runs.
NARROW = 4096
#: Largest distance to the exact product. Rounding the output to 16 bits alone is 0.1 to 0.2%.
MAX_ERROR = 0.004

_HEADER = "#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
# A thread group is eight SIMD groups. `parts` of them share a block of 32 output columns, each taking
# every parts-th group of 64 inputs; the rest of the thread group does the next blocks.
_SOURCE = r"""
typedef tensor<device T, dextents<int, 2>, tensor_inline> rows_t;
typedef tensor<device uchar, dextents<int, 2>, tensor_inline> codes_t;
const uint rows = x_shape[0], K = x_shape[1], N = w_shape[0], groups = K / 64, parts = N <= NARROW ? 8 : 4;
const uint simd = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup, part = simd % parts;
const uint col = 32 * (threadgroup_position_in_grid.x * (8 / parts) + simd / parts);
threadgroup float4 sums[M][MAX_K / 256];
threadgroup float pieces[8][M][32];

// Every row's sums over 64 activations, once for all columns of this thread group.
for (uint i = 32 * simd + lane; i < rows * groups; i += 256) {
    const device vec<T, 4>* v = (const device vec<T, 4>*)(x + i / groups * K) + 16 * (i % groups);
    float4 sum = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 16; ++j) sum += float4(v[j]);
    ((threadgroup float*)sums[i / groups])[i % groups] = sum.x + sum.y + sum.z + sum.w;
}
if (col < N) {
    rows_t a(const_cast<device T*>(x), dextents<int, 2>(int(K), int(rows)));
    codes_t b(const_cast<device uchar*>((const device uchar*)w), dextents<int, 2>(int(K), int(N)));
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(M, 32, 64, false, true);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    typedef decltype(a.slice(0, 0)) left_t;
    typedef decltype(b.template slice<64, 32>(0, 0)) right_t;
    auto product = multiply.template get_destination_cooperative_tensor<left_t, right_t, float>();
    auto total = multiply.template get_destination_cooperative_tensor<left_t, right_t, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < total.get_capacity(); ++i) total[i] = 0;
    #pragma clang loop unroll(disable)
    for (uint g = part; g < groups; g += parts) {
        left_t left = a.slice(int(64 * g), 0);
        right_t right = b.template slice<64, 32>(int(64 * g), int(col));
        multiply.run(left, right, product);
        const float scale = float(scales[(col + lane) * groups + g]);
        // Every lane takes part in the shuffle, also one whose element lies past the last row.
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < total.get_capacity(); ++i)
            total[i] += product[i] * simd_shuffle(scale, ushort(total.get_multidimensional_index(i)[0] & 31));
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < total.get_capacity(); ++i) {
        if (!total.is_valid_element(i)) continue;
        const auto at = total.get_multidimensional_index(i);
        if (uint(at[1]) < rows) pieces[simd][at[1]][at[0]] = total[i];
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (col < N) {
    const device vec<T, 4>* bias = (const device vec<T, 4>*)(biases + (col + lane) * groups);
    for (uint r = part; r < rows; r += parts) {
        float y = 0;
        for (uint p = 0; p < parts; ++p) y += pieces[simd - part + p][r][lane];
        for (uint g = 0; g < groups / 4; ++g) y += dot(sums[r][g], float4(bias[g]));
        out[N * r + col + lane] = T(y);
    }
}
""".replace("MAX_K", str(MAX_K)).replace("NARROW", str(NARROW))


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_nax_q8_codes", input_names=["x", "w", "scales", "biases"], output_names=["out"],
        header=_HEADER, source=_SOURCE,
    )


def product(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    """``x @ W.T`` of ``[M, K]`` rows and an 8-bit affine ``[N, K]`` matrix, ``N`` a multiple of 32."""

    (rows, _), n = x.shape, weight.shape[0]
    columns = 32 if n <= NARROW else 64
    launch_cuts.engaged(CUT)
    return _kernel()(
        inputs=[x, weight, scales, biases], template=[("T", x.dtype), ("M", 8 if rows <= 8 else 16)],
        grid=(256 * ((n + columns - 1) // columns), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, n)], output_dtypes=[x.dtype],
    )[0]


def available() -> bool:
    return mx.default_device() == mx.gpu and nax_detect.nax_available()


PROVEN: set = set()  # types this Mac multiplies right, see ``qwen4_qproduct.install_group_kernels``


def check(dtype) -> tuple[float | None, Mismatch | None]:
    """Its largest error over every row count, narrow and wide, or why it must not serve."""

    # 96 columns past NARROW leave the last thread group of the wide form half empty.
    errors = {(rows, n): error(rows, k, n, dtype) for rows in ROWS for k, n in ((1024, 96), (256, NARROW + 96))}
    wrong = [f"{e:.4f} at {rows} rows of {n}" for (rows, n), e in errors.items() if not e <= MAX_ERROR]  # NaN is wrong too
    return (None, Mismatch("error " + ", ".join(wrong))) if wrong else (max(errors.values()), None)


def serves(rows: int, k: int, n: int, dtype, *, bits: int, group_size: int, mode: str = "affine") -> bool:
    return (
        dtype in PROVEN and rows in ROWS and bits == 8 and group_size == GROUP and mode == "affine"
        and k % 256 == 0 and k <= MAX_K and n % 32 == 0
    )


def error(rows: int, k: int, n: int, dtype) -> float:
    """Distance to the exact product of a random ``[n, k]`` matrix whose groups differ widely in scale."""

    q = mx.random.randint(0, 256, (n, k), key=mx.random.key(rows)).astype(mx.uint8)
    scales = (mx.random.uniform(0.2, 1.0, (n, k // GROUP), key=mx.random.key(1)) / 4096).astype(dtype)
    biases = (-scales * mx.random.uniform(90, 160, scales.shape, key=mx.random.key(2))).astype(dtype)
    x = mx.random.normal((rows, k), key=mx.random.key(3)).astype(dtype)
    got = product(x, q.view(mx.uint32), scales, biases).astype(mx.float32)
    x, q, scales, biases = (a.astype(mx.float32) for a in (x, q, scales, biases))
    grouped, codes = x.reshape(rows, 1, -1, GROUP), q.reshape(1, n, -1, GROUP)
    exact = ((grouped * codes).sum(-1) * scales + grouped.sum(-1) * biases).sum(-1)
    return float((mx.linalg.norm(got - exact) / mx.linalg.norm(exact)).item())


launch_cuts.register(CUT, "C", "dense products of a round several streams share, straight from the packed weights", None,
                     replay_markers=("mtplx_nax_q8_codes",))
