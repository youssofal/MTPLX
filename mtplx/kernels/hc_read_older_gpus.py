# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The hyper-connection read's two products on M1 and M2, for a check of 2 to 15 rows, bit for bit.

``hc_verify_read`` turns a read (about eleven launches, 81 reads a round on the
35B) into three.  It was off before M3, because its products are the library's
wide vector kernel, and the library does not use that kernel there: it runs a
matrix product, in blocks of 8 by 8.  The packs with 16-bit mixers
(Optimized-Speed, Optimized-Quality, Flash-Next) therefore paid the long chain.

EXACTNESS.  These two kernels add in the library's order: a block is summed
from zero in 32 bits by the GPU's own 8 by 8 multiply-add, input rows on the
left, eight inner columns at a time.  The down and inject products have a long
inner side, which the library cuts into ``PARTS`` equal parts and adds in turn;
the up product has a short one and is summed in one run.  Each sum is rounded to
the stream type once.  The norm, the gates, the stream sum and every other
rounding are ``hc_verify_read``'s own.  ``hc_verify_read.install`` proves every
bit on the running GPU with the model's own weights before the first use.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import mlx.core as mx

from mtplx.kernels import one_read_rows
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

#: Input rows of a block.  A check of more rows runs as blocks of this many.
TILE = 8
#: Parts of the long inner side, and the simdgroups that share them.
PARTS, SIMDGROUPS = 32, 16

_BLOCK = _METAL["_BLOCK"]

# One threadgroup per eight outputs (the last one holds the inject rows) and block of input rows; its simdgroups share the parts.
_DOWN = _METAL["_DOWN"]

# One threadgroup per eight output columns and block of input rows; a simdgroup per stream.
_UP = _METAL["_UP"]


def serves(hc: int, width: int, lowrank: int) -> bool:
    """M1 and M2, for four streams, where the library sums the down product in ``PARTS`` equal parts.

    It cuts ``K`` inner columns for ``N`` outputs into ``K / 16 / ceil(N / 32)`` parts, rounded up to a power of two and at most
    ``PARTS``, where ``K`` is the longer side, and does not cut them where it is the shorter one (the up product).
    """

    columns = hc * width
    return (one_read_rows.library_repeats_reads() and hc == 4 and lowrank % 8 == 0 and columns % (16 * PARTS) == 0
            and columns // 16 // max(1, -(-lowrank // 32)) > PARTS // 2)


@lru_cache(maxsize=None)
def _kernels(rows: int, width: int, lowrank: int, gated: bool):
    sizes = {"ROWS": rows, "HC": 4, "D": width, "HCD": 4 * width, "LOW": lowrank, "PARTS": PARTS, "EACH": PARTS // SIMDGROUPS,
             "GATED": int(gated)}
    header = "".join(f"constant constexpr uint {name} = {value};\n" for name, value in sizes.items()) + _BLOCK
    tag = f"d{width}_l{lowrank}_r{rows}{'_i' if gated else ''}"
    return (
        mx.fast.metal_kernel(name=f"mtplx_hc_block_down_{tag}", input_names=["normed", "w_down", "w_inject", "sigmoid"],
                             output_names=["mix", "inject"], header=header, source=_DOWN),
        mx.fast.metal_kernel(name=f"mtplx_hc_block_up_{tag}", input_names=["mix", "w_up", "normed", "sigmoid"],
                             output_names=["mixed"], header=header, source=_UP),
    )


def products(normed: mx.array, w_down: mx.array, w_up: mx.array, w_inject: Optional[mx.array], sigmoid: mx.array):
    """``(mixed [rows, width], inject [rows, 4] or None)`` from the normed streams ``[rows, 4 * width]``."""

    rows, width, lowrank, dtype = int(normed.shape[0]), int(normed.shape[1]) // 4, int(w_down.shape[0]), normed.dtype
    gated = w_inject is not None
    down, up = _kernels(rows, width, lowrank, gated)
    tiles, threads = -(-rows // TILE), 32 * SIMDGROUPS
    mix, inject = down(
        inputs=[normed, w_down, w_inject if gated else w_down, sigmoid],
        template=[("T", dtype)],
        grid=((lowrank // 8 + int(gated)) * threads, tiles, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, lowrank), (rows, 4)],
        output_dtypes=[dtype, dtype],
    )
    (mixed,) = up(
        inputs=[mix, w_up, normed, sigmoid],
        template=[("T", dtype)],
        grid=(width // 8 * 128, tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width)],
        output_dtypes=[dtype],
    )
    return mixed, (inject if gated else None)
