# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense 8-bit products of a check on the matrix units, with the bits they had before (M5 and later).

``x (q s + b) = s (x q) + b (sum of x)``. The matrix units read the packed codes as they lie in memory,
so a group of 64 weights costs one scale and one bias, and every sum comes out almost exactly.

The kernels this replaces add in 32 bits, some way off the exact sum, and round to 16. The two round
differently only where the sum lies closer to a rounding step than both can be off. The kernel knows for
every output how far that is: about two in a hundred are in doubt, and before the launch ends those are
added again in the order of the kernel they stand for. That is either the library's many-row product or
its one-row product, which ``qwen4_qproduct`` repeats for several rows (``one_row``).

How far a sum can be off: a 32-bit addition is off by half of 2^-24 of what it adds up, and thousands of
them add like a random walk. ``root`` is 2^-24 times the root of the squares of what was added, taken too
large on purpose (the largest weight of a group stands for all 64). Over 110 million outputs of the 35B's
own matrices the two sums were never more than 4 ``root`` apart; an output is in doubt within 8.

Five agents with two drafts each check 15 rows. From 13 rows on the library multiplies a matrix of more than
``WIDE`` outputs on the matrix units itself, after rounding every unpacked weight to 16 bits, in tiles of 32
rows by 64 columns. Its bits come from that rounding, so ``_ROUNDED`` unpacks and rounds as it does and
computes only the 16 rows that are needed.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.kernels.first_use import Mismatch
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

CUT = "packed_products"
GROUP = 64
MAX_K = 4096
#: Row counts served. The library sums up to ANY rows of every matrix as its many-row product does (``_every``),
#: and more rows while no side is above SMALL. Past WIDE outputs these go to a matrix-unit product of its own
#: (``_ROUNDED``). Between the two it adds two halves of the inputs apart, and nothing here serves.
ROWS = range(4, 17)
ANY = 12
SMALL = 4096
WIDE = 8192
#: Four rows take one tile like eight. That pays for matrices of these widths, not for smaller ones or word scores.
FOUR = range(8192, 65536)
#: Up to this many output columns eight SIMD groups share a block of 32, above it four do: a narrow
#: matrix has to fill every core, a wide one reads its rows in longer runs.
NARROW = 4096

_HEADER = """
#include <metal_atomic>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
"""
# A thread group is eight SIMD groups. `parts` of them share a block of 32 output columns, each taking
# every parts-th group of 64 inputs; the rest of the thread group does the next block.
_SOURCE = _METAL["_SOURCE"].replace("NARROW", str(NARROW)).replace("MAX_K", str(MAX_K))

# One SIMD group takes 32 output columns. Its lanes unpack one column each, 64 weights ahead of the matrix units.
_ROUNDED = _METAL["_ROUNDED"]


@cache
def _kernel(rounded: bool = False):
    return mx.fast.metal_kernel(
        name="mtplx_packed_products" + "_rounded" * rounded, input_names=["x", "w", "scales", "biases"], output_names=["out"],
        header=_HEADER, source=_ROUNDED if rounded else _SOURCE,
    )


@cache
def _every() -> int:
    """Up to how many rows the library's many-row product takes every matrix: one fewer on a chip of two dies."""

    return ANY - nax_detect.dual_die_gpu()


def _four(n: int, one_row: bool) -> bool:
    """Whether four rows of a matrix with ``n`` outputs pay. On two dies the library's many-row product is the faster
    one: 36 microseconds against 44 on an M5 Ultra, forty times a check of the 35B. Its one-row product was not timed there."""

    return n in FOUR and (one_row or not nax_detect.dual_die_gpu())


def _rounded(rows: int, n: int) -> bool:
    """Whether the library's many-row call rounds the unpacked weights of this product."""

    return rows > _every() and n > WIDE


def product(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array, *, one_row: bool) -> mx.array:
    """``x @ W.T`` of ``[M, K]`` rows and an 8-bit affine ``[N, K]`` matrix, ``N`` a multiple of 32,
    with the bits of the library's one-row product or of its many-row product."""

    (rows, _), n = x.shape, weight.shape[0]
    launch_cuts.engaged(CUT)
    if not one_row and _rounded(rows, n):
        return _kernel(True)(
            inputs=[x, weight, scales, biases], template=[("T", x.dtype)], grid=(64 * ((n + 63) // 64), 1, 1), threadgroup=(64, 1, 1),
            output_shapes=[(rows, n)], output_dtypes=[x.dtype],
        )[0]
    columns = 32 if n <= NARROW else 64
    return _kernel()(
        inputs=[x, weight, scales, biases],
        # Shapes are read at run time: five pipelines serve every matrix and every round.
        template=[("T", x.dtype), ("ROWS", 8 if rows <= 8 else 12 if rows <= 12 else 16), ("ONE_ROW", one_row)],
        grid=(256 * ((n + columns - 1) // columns), 1, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, n)], output_dtypes=[x.dtype],
    )[0]


def available() -> bool:
    return mx.default_device() == mx.gpu and nax_detect.nax_available()


PROVEN: set = set()  # types whose products kept their bits on this Mac, see ``qwen4_qproduct.install_exact_kernels``


def serves(rows: int, k: int, n: int, dtype, *, bits: int, group_size: int, mode: str = "affine", one_row: bool = False) -> bool:
    return (
        dtype in PROVEN and rows in ROWS and (rows > 4 or _four(n, one_row))
        and (rows <= ANY if one_row else rows <= _every() or max(k, n) <= SMALL or _rounded(rows, n))
        and bits == 8 and group_size == GROUP and mode == "affine" and k % (512 if one_row else 256) == 0 and k <= MAX_K and n % 32 == 0
    )


def check(dtype) -> tuple[int | None, Mismatch | None]:
    """0 when every row count and both orders give the library's bits, else why it must not serve."""

    # Narrow and wide blocks of columns: 96 past NARROW leave the last thread group half empty.
    shapes = [(rows, 1024, n, one_row) for rows in ROWS for n in (96, NARROW + 96) for one_row in (False, True) if rows <= (ANY if one_row else _every())]
    shapes += [(rows, k, n, False) for rows in ROWS if rows > _every() for k, n in ((SMALL, 2048), (1024, WIDE + 96))]
    wrong = [
        f"{rows} rows of {k} by {n}{', one-row sums' if one_row else ''}"
        for rows, k, n, one_row in shapes if differing(rows, k, n, dtype, one_row)
    ]
    return (None, Mismatch("other bits than the library at " + "; ".join(wrong))) if wrong else (0, None)


def differing(rows: int, k: int, n: int, dtype, one_row: bool, seed: int = 0) -> int:
    """How many outputs have other bits than the library's on ordinary rows and on rows that show another order of sums."""

    from mtplx.kernels.one_read_group import matrix, sharp

    w, s, b = matrix(k, n, dtype)
    ordinary = mx.random.normal((rows - 2, k), key=mx.random.key(rows + 100 * seed)).astype(dtype)
    x = mx.concatenate([sharp((w, s, b), dtype, 2, seed=rows + 100 * seed), ordinary])
    library = lambda x: mx.quantized_matmul(x, w, s, b, transpose=True, group_size=GROUP, bits=8)
    want = mx.concatenate([library(x[r : r + 1]) for r in range(rows)]) if one_row else library(x)
    return int((product(x, w, s, b, one_row=one_row).view(mx.uint16) != want.view(mx.uint16)).sum().item())


launch_cuts.register(CUT, "A", "a check's dense products on the matrix units, straight from the packed weights", None,
                     replay_markers=("mtplx_packed_products",))
