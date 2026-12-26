# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense 8-bit products of a round of many copied rows on the matrix units (M5 and later).

The library's product for so few rows waits for memory: groups of threads unpack a block of weights, meet, multiply and
meet again. Here one SIMD group walks the columns of 32 outputs for 32 rows by itself and asks for the next weights while
it multiplies these. The SIMD groups of a thread group take the rows of the same outputs, so the weights they share come
from the cache.

Class A against a full prompt piece of 2,048 rows: weights unpacked to the stream's type, sums in 32 bits, 16 columns a
step, as the library's product gives such a piece. Up to 256 outputs the library may cut the sum in parts, by the columns and
by the cores of the Mac; this one never does, which lies nearer to the exact sum. Each shape is compared once a process, on
the first rows that are not part of a recorded round (``serve_loop.prove_wide_kernels``), and serves from then on.
"""

from __future__ import annotations

import logging
from functools import cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.compile_state import in_compiled_step_body
from mtplx.kernels import launch_cuts
from mtplx.metal_files import metal_beside

CUT = "wide_products"
GROUP = 64
MIN_ROWS, MAX_ROWS = 9, 128
_PROVEN: dict[tuple, bool] = {}
logger = logging.getLogger(__name__)
_METAL = metal_beside(__file__)


@cache
def _kernel():
    from mtplx.kernels import prompt_mixer

    return mx.fast.metal_kernel(
        name="mtplx_wide_products", input_names=["x", "w", "scales", "biases"], output_names=["out"],
        header="\n".join((*(prompt_mixer._METAL[name] for name in ("unit.header", "lanes.header")), _METAL["product.header"])),
        source=_METAL["product.source"])


def product(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array) -> mx.array:
    """``x @ W.T`` of ``[M, K]`` rows and an 8-bit affine ``[N, K]`` matrix, ``K`` a multiple of 64 and ``N`` of 32."""

    (m, _), n = x.shape, weight.shape[0]
    threads = 32 * -(-m // 32)
    return _kernel()(
        inputs=[x, weight, scales, biases], template=[("T", x.dtype), ("N", n)],
        grid=(threads, n // 32, 1), threadgroup=(threads, 1, 1), output_shapes=[(m, n)], output_dtypes=[x.dtype])[0]


def available() -> bool:
    return mx.default_device() == mx.gpu and nax_detect.nax_available()


def serves(rows: int, k: int, n: int, dtype, *, bits: int, group_size: int, mode: str = "affine") -> bool:
    return (
        MIN_ROWS <= rows <= MAX_ROWS and dtype in (mx.bfloat16, mx.float16) and bits == 8 and group_size == GROUP
        and mode == "affine" and k % GROUP == 0 and n % 32 == 0 and launch_cuts.requested(CUT) and available()
    )


def _as_in_a_prompt(x, *matrix) -> bool:
    """Whether these rows get what the library gives them inside a full piece of a prompt."""

    rows, n = x.shape[0], matrix[0].shape[0]
    enough = max(rows, min(2048, 64 * (8192 // n + 1)))  # it cuts no sum from here on: a full piece has no other bits
    piece = mx.tile(x, (-(-enough // rows), 1))[:enough]
    want, got = mx.quantized_matmul(piece, *matrix, transpose=True, group_size=GROUP, bits=8)[:rows], product(x, *matrix)
    if n > 256:
        return launch_cuts.bits_equal(got, want)
    got, want = got.astype(mx.float32), want.astype(mx.float32)
    return bool((mx.sum((got - want) ** 2) <= 0.02**2 * mx.sum(want**2)).item())


def serve(x: mx.array, weight: mx.array, scales: mx.array, biases: mx.array | None, *, bits: int, group_size: int, mode: str = "affine"):
    """``product`` of ``[M, K]`` rows, or None where the library's has to serve."""

    k, n = x.shape[1], weight.shape[0]
    if biases is None or scales.dtype != x.dtype or not serves(x.shape[0], k, n, x.dtype, bits=bits, group_size=group_size, mode=mode):
        return None
    key = k, n, x.dtype
    if key not in _PROVEN:
        if in_compiled_step_body():
            return None
        _PROVEN[key] = _as_in_a_prompt(x, weight, scales, biases)
        launch_cuts.model_verdict(CUT, None if _PROVEN[key] else f"other bits than the library's product, {k} to {n}")
        if not _PROVEN[key]:
            logger.warning("Rounds of copied words take the library's slower product for %s to %s: ours rounds differently here", k, n)
    if not _PROVEN[key]:
        return None
    launch_cuts.engaged(CUT)
    return product(x, weight, scales, biases)


launch_cuts.register(CUT, "A", "the dense products of a round of many copied rows, one read of the weights", None, replay_markers=("mtplx_wide_products",))

__all__ = ["available", "product", "serve", "serves"]
