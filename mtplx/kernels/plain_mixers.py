# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The two products of a plain 16-bit mixer for 16 rows and more, on a GPU with matrix units.

The 35B's packs above Bare-Speed keep their mixers as plain matrices. Up to 15 rows a read is three launches that fill the GPU. From 16
rows on (four agents with three drafts each, eight with one) the library's own products served, and a read was six:

* it cuts the first product's 8,192 columns into two halves and gives 64 outputs of a half to a thread group. Ten groups for a
  whole GPU, half of their SIMD groups without a row to work on, each one trip to memory after another; then a launch that adds
  the halves and one that applies the gates.
* the second product starts 256 thread groups, three of four with nothing to do, and the mean over the streams was one more launch.

Here a thread group takes 16 rows by 16 outputs of both halves, or by 32 of all four streams, asks ahead for what it reads and applies
what comes behind the product itself. Three launches again, for 40% of the time at 16 rows and 46% at 48 (M5 Max). The matrices are read
where they lie; the first product had needed a copy of two of them in one, 341 MB for the pack.

Class A: the library's order. Every sum starts from zero and takes 16 columns at a time, the second half is added to the first.
"""

from __future__ import annotations

from functools import cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts, prompt_mixer
from mtplx.kernels.first_use import remembered
from mtplx.metal_files import metal_beside

CUT = "plain_mixers"
SHAPE = (4, 2048, 256)  # streams, width and low rank of the 35B: the library cuts wider matrices into other parts
AHEAD = 4
_METAL = metal_beside(__file__)


def _kernel(name: str, inputs: list[str], outputs: list[str], source: str, writes: bool = False):
    header = prompt_mixer._METAL["unit.header"] + f"\n#define WRITES {int(writes)}\n" + _METAL["sums.header"]
    return mx.fast.metal_kernel(name="mtplx_plain_mixer_" + name, input_names=inputs, output_names=outputs, header=header, source=source)


@cache
def _down(writes: bool):
    return _kernel("down" + "_write" * writes, ["normed", "w_down", "w_inject", "sigmoid"], ["mix", "inject"][: 1 + writes], _METAL["down"], writes)


@cache
def _up():
    return _kernel("up", ["mix", "w_up", "normed", "sigmoid"], ["mixed"], _METAL["up"])


def products(normed: mx.array, w_down: mx.array, w_up: mx.array, w_inject: mx.array | None, sigmoid: mx.array):
    """``(mixed, write weights or None)`` of ``[M, 8192]`` normed rows."""

    rows, columns = normed.shape
    hc, width, lowrank = SHAPE
    writes = w_inject is not None
    n, tiles, dtype = lowrank + hc * writes, -(-rows // 16), normed.dtype
    shape = [("T", dtype), ("K", columns), ("LOWRANK", lowrank), ("HC", hc), ("AHEAD", AHEAD)]
    launch_cuts.engaged(CUT)
    mix, *inject = _down(writes)(
        inputs=[normed, w_down, w_inject if writes else w_down, sigmoid], template=[*shape, ("N", n)],
        grid=(64 * -(-n // 16), tiles, 1), threadgroup=(64, 1, 1),
        output_shapes=[(rows, lowrank), (rows, hc)][: 1 + writes], output_dtypes=[dtype] * (1 + writes),
    )
    (mixed,) = _up()(
        inputs=[mix, w_up, normed, sigmoid], template=shape,
        grid=(32 * hc * (width // 32), tiles, 1), threadgroup=(32 * hc, 1, 1),
        output_shapes=[(rows, width)], output_dtypes=[dtype],
    )
    return mixed, inject[0] if writes else None


def serves(shape: tuple[int, int, int], dtype) -> bool:
    return tuple(shape) == SHAPE and dtype in (mx.bfloat16, mx.float16) and nax_detect.nax_available() and launch_cuts.serves(CUT)


@remembered(CUT, lambda: [])
def _probe() -> str | None:
    """Against the library's products and what stands behind them, bit for bit. None where it holds. FP16 is asked on
    every Mac: with its longer numbers another order of sums shows in every draw, with BF16 only in most."""

    from mtplx.kernels import hc_verify_read as read

    hc, width, lowrank = SHAPE
    keys = mx.random.split(mx.random.key(20261229), 4)
    for dtype in (mx.bfloat16, mx.float16):
        draw = lambda key, scale, *size: (mx.random.normal(size, key=key) * scale).astype(dtype)
        x, down, up, write = draw(keys[0], 1.5, 40, hc * width), *(
            draw(key, 0.05, *size) for key, size in zip(keys[1:], ((lowrank, hc * width), (hc * width, lowrank), (hc, hc * width))))
        for rows in (16, 40):
            for inject in (write, None):
                want = read._tiled_m16_products(x[:rows], down, up, inject, read.sigmoid_table(dtype), hc=hc, eps=1e-6, fused_down_inject=False)
                got = products(x[:rows], down, up, inject, read.sigmoid_table(dtype))
                if not all(launch_cuts.bits_equal(w, g) for w, g in zip(want, got) if w is not None):
                    return f"other bits than the library at {rows} rows, {dtype}"
    return None


# The matrix units begin with M5. A Mac without them never asks for these kernels, so it checks nothing and reports no refusal.
launch_cuts.register(CUT, "A", "a plain mixer's two products at 16 rows and more, each with what stands behind it in one launch",
                     _probe if nax_detect.nax_available() else None, replay_markers=("mtplx_plain_mixer_",))

__all__ = ["products", "serves"]
