# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Five to sixteen rows over one read of the weights, from M3 on.

A round that several agents share multiplies all their rows by the same packed matrix. The library
streams four rows over one decode of the weights and decodes them again for the next four; here one
decode feeds every row. Each row keeps the library's own arithmetic, lane for lane and in the same
order of sums, so every bit is what ``mx.quantized_matmul`` gives for these rows, and a row's bits do
not depend on how many others ride along.

On a hot Mac arithmetic sets the pace, not memory. The inputs therefore stay 16 bits wide up to the
multiply, which widens them for nothing, and a thread takes one output column: two columns a thread
halve the loads and still cost half as many cycles more.

M1 and M2 have ``one_read_rows``: the library sums in another order there. An M5 has
``packed_products`` and comes here only if that is off.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts, one_read_rows
from mtplx.kernels.first_use import Mismatch

CUT = "one_read_group"
#: Up to four rows the library reads the weights once as well.
ROWS = range(5, 17)
#: The library's many-row product serves every matrix up to this many rows. An M5 gives more rows of a
#: matrix with a side above SMALL to its matrix units, which round differently.
ANY = 12
SMALL = 4096
GROUP = 64

_SOURCE = r"""
const uint K = x_shape[1], N = w_shape[0], groups = K / 64;
const uint first = WALKS > 1 ? thread_position_in_grid.y * ROWS : 0;
const uint col = thread_position_in_grid.x >> 3, stream = thread_position_in_grid.x & 7;
const device uint4* codes = (const device uint4*)w;
const device uint4* values = (const device uint4*)x + first * (K / 8);
float y[ROWS] = {};
#pragma clang loop unroll(disable)
for (uint g = stream; g < groups; g += 8) {
    const uint at = col * groups + g;
    const float scale = scales[at], bias = biases[at];
    #pragma clang loop unroll(disable)
    for (uint q = 0; q < 4; ++q) {
        const uint4 packed = codes[4 * at + q];
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            const float4 lo = float4(as_type<uchar4>(packed[2 * j])) * scale + bias;
            const float4 hi = float4(as_type<uchar4>(packed[2 * j + 1])) * scale + bias;
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                const uint4 v = values[r * (K / 8) + 8 * g + 2 * q + j];
                const float4 a = float4(as_type<vec<T, 4>>(v.xy)), b = float4(as_type<vec<T, 4>>(v.zw));
                float eight = 0;  // the library rounds after every eight products
                #pragma unroll
                for (uint i = 0; i < 4; ++i) eight += a[i] * lo[i];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) eight += b[i] * hi[i];
                y[r] += eight;
            }
        }
    }
}
#pragma unroll
for (ushort d = 4; d; d >>= 1) {
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) y[r] += simd_shuffle_down(y[r], d);
}
if (stream == 0) for (uint r = 0; r < ROWS; ++r) out[N * (first + r) + col] = T(y[r]);
"""


@cache
def _kernel():
    return mx.fast.metal_kernel(
        name="mtplx_one_read_group", input_names=["x", "w", "scales", "biases"], output_names=["out"], source=_SOURCE,
    )


def product(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    """``x @ W.T`` of ``[M, K]`` rows and an 8-bit affine ``[N, K]`` matrix, ``N`` a multiple of 16."""

    (rows, k), n = x.shape, weight.shape[0]
    launch_cuts.engaged(CUT)
    # Many long rows outgrow the cache nearest the cores; two walks of half the rows are then the faster read.
    walks = 2 if k > 2048 and rows > 8 and rows % 2 == 0 else 1
    return _kernel()(
        inputs=[x, weight, scales, biases], template=[("T", x.dtype), ("ROWS", rows // walks), ("WALKS", walks)],
        grid=(8 * n, walks, 1), threadgroup=(128 if n > 65536 else 32, 1, 1),
        output_shapes=[(rows, n)], output_dtypes=[x.dtype],
    )[0]


def available() -> bool:
    return mx.default_device() == mx.gpu and (one_read_rows._generation() or 0) >= 15


PROVEN: set = set()  # types whose products have the library's bits on this Mac, see ``qwen4_qproduct.install_exact_kernels``


def check(dtype) -> tuple[int | None, Mismatch | None]:
    """0 when every row count it serves gives the library's bits, else why it must not serve."""

    served = [(range(ROWS.start, ANY + 1), 1024, 96)]
    if nax_detect.nax_available():
        served.append((range(ANY + 1, ROWS.stop), SMALL, 2048))
    wrong = [f"{rows} rows of {k} by {n}" for counts, k, n in served for rows in differ(product, counts, k, n, dtype)]
    return (None, Mismatch("other bits than the library at " + ", ".join(wrong))) if wrong else (0, None)


def serves(rows: int, k: int, n: int, dtype, *, bits: int, group_size: int, mode: str = "affine") -> bool:
    most = ROWS.stop - 1 if max(k, n) <= SMALL and nax_detect.nax_available() else ANY
    return (
        dtype in PROVEN and ROWS.start <= rows <= most and bits == 8 and group_size == GROUP and mode == "affine"
        and k % GROUP == 0 and n % 16 == 0
    )


def differ(product, counts, k: int, n: int, dtype) -> list[int]:
    """The row counts at which ``product`` gives other bits than the library, on rows that show another order of sums."""

    w, s, b = matrix(k, n, dtype)
    x = sharp((w, s, b), dtype, max(counts))
    library = lambda x: mx.quantized_matmul(x, w, s, b, transpose=True, group_size=GROUP, bits=8)
    rows = {m: mx.contiguous(x[:m]) for m in counts}
    return [m for m, x in rows.items() if not launch_cuts.bits_equal(product(x, w, s, b), library(x))]


def matrix(k: int, n: int, dtype) -> tuple[mx.array, mx.array, mx.array]:
    """A packed ``[n, k]`` matrix for a check: codes, scales, biases."""

    keys = mx.random.split(mx.random.key(k + n), 3)
    w = mx.random.randint(0, 2**32 - 1, (n, k // 4), dtype=mx.uint32, key=keys[0])
    s = (mx.random.normal((n, k // GROUP), key=keys[1]) * 0.01).astype(dtype)
    b = (mx.random.normal((n, k // GROUP), key=keys[2]) * 0.1).astype(dtype)
    return w, s, b


def sharp(pack, dtype, rows: int, seed: int = 0) -> mx.array:
    """Rows on which sums taken in another order round differently."""

    from mtplx.kernels.expert_block import products  # it builds on ``one_read_rows``
    from mtplx.kernels.expert_block.geometry import Packing, Product

    n, k = pack[0].shape[0], pack[0].shape[1] * 4
    x = products.sharp_rows(pack, Product(k, n, Packing(GROUP, 8)), dtype, rows, seed=k + seed)
    if x is None:
        raise RuntimeError("no sharp row could be made")
    return x


launch_cuts.register(CUT, "A", "a round several streams share reads each dense weight once for all its rows", None,
                     replay_markers=("mtplx_one_read_group",))
