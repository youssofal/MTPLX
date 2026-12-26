# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The narrow product of a prompt's mixers on the M5's matrix units, asking memory one turn ahead.

A mixer multiplies ``4 * 2,048`` columns into 256. The sum over the 8,192 columns has an order, so one SIMD group
walks them all: with 512 rows only 128 groups are at work, and what counts is how often each waits for memory. The
walk of ``hc_prefill_nax`` waited some eight times every 32 columns, 0.76 ms a mixer at any length up to 512 rows
and at any clock, 60 ms of every short prompt piece of the 35B (hot M5 Max, 26 December 2026). Here a turn of 64
columns is one trip, asked for while the turn before is multiplied.

The same step of the matrix unit over the same columns in the same order: every bit agrees with ``hc_prefill_nax``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)


class Walk(NamedTuple):
    """``pieces`` of 16 rows a SIMD group, ``turn`` columns a trip to memory."""

    pieces: int = 1
    turn: int = 64


@lru_cache(maxsize=2)
def _kernel(name: str, source: str, inputs: tuple[str, ...], outputs: tuple[str, ...]):
    from mtplx.kernels import hc_prefill_nax

    return mx.fast.metal_kernel(
        name=f"mtplx_prompt_mixer_{name}",
        input_names=inputs,
        output_names=outputs,
        header="\n".join((hc_prefill_nax._MPP_QUANT_HEADER, _METAL["lanes.header"], _METAL["turn.header"])),
        source=source,
        ensure_row_contiguous=True,
    )


def down(normed: mx.array, w: mx.array, scales: mx.array, biases: mx.array, *, hc: int, hidden: int, bits: int, group_size: int, walk: Walk = Walk()) -> mx.array:
    """``silu(normed @ w.T / hc)`` of ``[rows, hc * hidden]`` normed streams: ``[rows, R]``."""

    rows, rank, tall = int(normed.shape[0]), int(w.shape[0]), 16 * walk.pieces
    (small,) = _kernel("down", _METAL["down.source"], ("normed", "down_w", "down_scales", "down_biases"), ("small_out",))(
        inputs=[normed, w, scales, biases],
        template=[("T", normed.dtype), ("HC", hc), ("H", hidden), ("R", rank), ("BITS", bits), ("GS", group_size), ("TM", walk.pieces), ("TURN", walk.turn)],
        grid=(rank, -(-rows // tall), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, rank)],
        output_dtypes=[normed.dtype],
    )
    return small


def up(small: mx.array, w: mx.array, scales: mx.array, biases: mx.array, normed: mx.array, partials: mx.array, *, hc: int, hidden: int, bits: int, group_size: int, inject: bool):
    """The gated mean over the streams, ``[rows, hidden]``, and with ``inject`` the write weights ``[rows, hc]`` from their partial sums."""

    rows, rank = int(small.shape[0]), int(small.shape[1])
    return _kernel("up", _METAL["up.source"], ("small", "up_w", "up_scales", "up_biases", "normed", "inj_partials"), ("mixed_out", "inject_out"))(
        inputs=[small, w, scales, biases, normed, partials],
        template=[("T", small.dtype), ("HC", hc), ("H", hidden), ("R", rank), ("BITS", bits), ("GS", group_size), ("HAS_INJECT", inject)],
        grid=(2 * hidden, -(-rows // 16), 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc) if inject else (1,)],
        output_dtypes=[small.dtype, small.dtype],
    )
