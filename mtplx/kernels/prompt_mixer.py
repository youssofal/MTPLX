# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The two quantized products of a prompt's mixers on the M5's matrix units, asking memory one step ahead.

A mixer multiplies ``4 * 2,048`` columns into 256, and those into ``4 * 2,048`` again. A sum over 8,192 columns has an
order, so one SIMD group walks them all: with 512 rows only 256 groups are at work, and what counts is how often each
waits for memory. The walk before this one waited some eight times every 32 columns, 0.76 ms a mixer at any length up
to 512 rows, 60 ms of every short prompt piece of the 35B (hot M5 Max, 26 December 2026). Here 32 columns are one trip,
asked for while the 32 before are multiplied, and the lanes of the group share the reading: each reads one row of
weights and trades.

What is live has to fit the 126 registers of a lane. The way back used to hold two running sums and picked between them
by index, which kept both in memory for the whole loop; now a group has one sum, over eight columns of each stream.

The unit's step (16 x 32 x 32), the columns of each half of a step, their order and the rounding are those of the walk
before it, and ``tests/test_prompt_mixer.py`` holds every bit against a plain spelling of that walk.

Only ``hc_prefill_nax`` starts these two, behind ``nax_detect.nax_available()``: a Mac without matrix units never builds
them.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)


@lru_cache(maxsize=2)
def _kernel(name: str, source: str, inputs: tuple[str, ...], outputs: tuple[str, ...]):
    return mx.fast.metal_kernel(
        name=f"mtplx_prompt_mixer_{name}",
        input_names=inputs,
        output_names=outputs,
        header="\n".join((_METAL["unit.header"], _METAL["lanes.header"], _METAL["step.header"])),
        source=source,
        ensure_row_contiguous=True,
    )


def down(normed: mx.array, w: mx.array, scales: mx.array, biases: mx.array, *, hc: int, hidden: int, bits: int, group_size: int) -> mx.array:
    """``silu(normed @ w.T / hc)`` of ``[rows, hc * hidden]`` normed streams: ``[rows, R]``."""

    rows, rank = int(normed.shape[0]), int(w.shape[0])
    (small,) = _kernel("down", _METAL["down.source"], ("normed", "down_w", "down_scales", "down_biases"), ("small_out",))(
        inputs=[normed, w, scales, biases],
        template=[("T", normed.dtype), ("HC", hc), ("H", hidden), ("R", rank), ("BITS", bits), ("GS", group_size)],
        grid=(rank, -(-rows // 16), 1),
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
        grid=(hidden * hc, -(-rows // 16), 1),  # 32 / hc columns of every stream a SIMD group
        threadgroup=(32, 1, 1),
        output_shapes=[(rows, hidden), (rows, hc) if inject else (1,)],
        output_dtypes=[small.dtype, small.dtype],
    )
