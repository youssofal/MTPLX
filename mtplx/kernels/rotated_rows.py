# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Experts stored as 16-level codes: rotate each row once, read two codes at a time.

These experts take each input row through a 32-point Hadamard rotation.  The
kernels of ``moe_grouped_verify`` rotate inside the read, so one row is rotated
again for every expert and every few outputs, and each 4-bit code is looked
up on its own.  On an M1 at four rows that read runs 1,650 instructions a loop
where the weights ask for 256; it runs out of registers and spills them to
memory.  An M1 Ultra owner lost 6 ms a check to it against plain 4-bit codes.

Here a small launch rotates each row once, beside the router, and one lookup
returns two codes.  The additions and multiplications that reach a result are
the same ones in the same order, on the same 32-bit values, so every bit is
the one the kernel gave before.

Fewer instructions are fewer joules, and a hot Mac is paced by its joules.  On
an M5 Max with five agents writing (Bare-Speed, 15 rows, Moderate pressure, 26
Dec 2026) the expert step of a check takes 222 instead of 334 mJ of the GPU,
879 instead of 1,101 mJ of the whole chip, and 26 instead of 37 ms.  So an M5
always serves its groups this way.  A clock alone does not show it: cool, at
four rows, memory sets the pace and both forms take the same time.  An M1 or M2
decides for itself: ``race`` times both forms on the model's own layers when it
loads, and a width serves the new form only if that Mac runs it faster.  An M3
or M4 has not been measured and keeps its kernels.
"""

from __future__ import annotations

import logging
import re
import time
from functools import lru_cache
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts, one_read_rows
from mtplx.kernels.first_use import GpuRace

log = logging.getLogger(__name__)

_BLOCK = 32
_ROTATED_INPUTS = {"value": "gu_signs", "routed_h": "down_signs"}
#: How the kernels name a row an expert reads.  The shared expert's pointers have other names and stay.
_ROW_POINTER = re.compile(r"const device (?:half|bfloat)\* (x[0-3]|x_p) = (?:value|routed_h) \+ \(size_t\)")


#: Layers a race runs in a row: enough different experts that no cache holds them.
_LAYERS, _TRIES = 8, 9
#: The narrowest width of each kernel family (one row, folded routing, grouped experts) -> is the new form faster here?
_FASTER: dict[int, bool] = {}


def _family(rows: int) -> int:
    return 1 if rows == 1 else 2 if rows < 4 else 4


def serves(rows: int) -> bool:
    """True for a group on an M5, and where ``race`` found the rotated form faster on this Mac."""

    return _FASTER.get(_family(rows), rows >= 4 and nax_detect.nax_available())


_ROTATE = """
    const uint at = thread_position_in_grid.x * 32u;
    const uint column = at % uint(N);
    float v[32];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) v[i] = float(x[at + i]) * float(signs[column + i]);
    #pragma clang loop unroll(full)
    for (uint stride = 1u; stride < 32u; stride <<= 1u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 32u; ++i) {
            if ((i & stride) == 0u) {
                const float a = v[i], b = v[i + stride];
                v[i] = a + b;
                v[i + stride] = a - b;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 32u; ++i) y[at + i] = v[i] * 0.17677669529663687f;
"""


@lru_cache(maxsize=None)
def _helpers(prefix: str) -> str:
    """The read helpers of ``moe_grouped_verify`` under the same names, for rows that arrive signed and rotated."""

    from mtplx.kernels.moe_grouped_verify import LM4_MAG_EXACT

    levels = [f"{sign}{size!r}h" for sign in ("", "-") for size in LM4_MAG_EXACT]
    pairs = ", ".join(f"half2({levels[byte & 15]}, {levels[byte >> 4]})" for byte in range(256))
    reads = "".join(
        f"""
        const half2 c{i} = kLm4Pair[(w.{word} >> {8 * (i % 4)}u) & 0xFFu];
        {word} = fma(xt[{2 * i}], float(c{i}.x), {word});
        {word} = fma(xt[{2 * i + 1}], float(c{i}.y), {word});"""
        for i, word in enumerate("xxxxyyyy")
    )

    def outputs(name: str, these: str) -> str:
        parameters = ", ".join(f"uint2 w{o}, float s{o}, thread float& r{o}" for o in these)
        sums = " ".join(f"r{o} = fma(s{o}, {prefix}lm4_dot16(w{o}, xt, my_mag), r{o});" for o in these)
        return f"""
    inline void {prefix}{name}(const device float* row, const device int8_t* sg, uint lane, ushort my_mag, {parameters}) {{
        float xt[16];
        {prefix}load_x(row, sg, lane, xt);
        {sums}
    }}"""

    return f"""
    constant half kLm4Mag[8] = {{{", ".join(levels[:8])}}};
    constant half2 kLm4Pair[256] = {{{pairs}}};
    inline void {prefix}load_x(const device float* row, const device int8_t*, uint, thread float* xt) {{
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) xt[i] = row[i];
    }}
    inline float {prefix}lm4_dot16(uint2 w, const thread float* xt, ushort) {{
        float x = 0.0f, y = 0.0f;{reads}
        return x + y;
    }}{outputs("qdot_pair", "ab")}{outputs("qdot_quad", "abcd")}
    """


@lru_cache(maxsize=None)
def _rotate_kernel(n: int):
    return mx.fast.metal_kernel(
        name=f"mtplx_rotate_rows_{n}", input_names=["x", "signs"], output_names=["y"], source=_ROTATE,
    )


def rotate(x: mx.array, signs: mx.array) -> mx.array:
    """Every row of ``x`` signed and rotated in blocks of 32, in 32-bit."""

    blocks = x.size // _BLOCK
    (out,) = _rotate_kernel(int(signs.size))(
        inputs=[x, signs], template=[("N", int(signs.size))], grid=(blocks, 1, 1), threadgroup=(min(blocks, 64), 1, 1),
        output_shapes=[x.shape], output_dtypes=[mx.float32],
    )
    return out


class _Rotated:
    """A kernel whose first input is also read rotated."""

    def __init__(self, launch: Any, signs_at: int) -> None:
        self._launch, self._signs_at = launch, signs_at

    def __call__(self, *, inputs: list[mx.array], **launch: Any):
        return self._launch(inputs=[*inputs, rotate(inputs[0], inputs[self._signs_at])], **launch)


def kernel(*, name: str, input_names: list[str], header: str, source: str, **build: Any):
    """``mx.fast.metal_kernel`` for a check kernel over rotated 16-level experts."""

    from mtplx.kernels import moe_grouped_verify as stock

    signs = _ROTATED_INPUTS.get(input_names[0])
    texts = (
        (prefix, stock.specialize(stock._stream_lut4_helpers(True, h32=True, has_signs=True, prefix=prefix), dtype))
        for prefix in ("r_", "") for dtype in (mx.float16, mx.bfloat16)
    )
    prefix, inline = next(((prefix, text) for prefix, text in texts if text in header), ("", None))
    if signs not in input_names or inline is None or not _ROW_POINTER.search(source):
        return mx.fast.metal_kernel(name=name, input_names=input_names, header=header, source=source, **build)
    launch = mx.fast.metal_kernel(
        name=name + "_rotated",
        input_names=[*input_names, "rotated"],
        header=header.replace(inline, _helpers(prefix)),
        source=_ROW_POINTER.sub(r"const device float* \1 = rotated + (size_t)", source),
        **build,
    )
    return _Rotated(launch, input_names.index(signs))


def race(blocks: list[Any], widths: tuple[int, ...], proofs: Any) -> None:
    """On an M1 or M2, keep the faster form for each kernel family.  Needs the pack's proof cache, which remembers the answer."""

    from mtplx.kernels import moe_grouped_verify as moe

    builders = (moe._grouped_routed_glu_kernel, moe._folded_route_glu_shared_kernel, moe._fused_routed_down_shared_kernel)

    def choose(family: int, new: bool) -> None:
        _FASTER[family] = new
        for builder in builders:
            builder.cache_clear()

    _FASTER.clear()
    if proofs is None or not one_read_rows.library_repeats_reads():
        return
    try:
        blocks = [block for block in blocks if moe.packing_of(block).routed_h32][:_LAYERS]
    except Exception as exc:  # noqa: BLE001 - a block of another kind keeps its kernels
        log.warning("[rotated-rows] not timed: %s: %s", type(exc).__name__, exc)
        return
    if not blocks:
        return
    hidden, dtype = moe.geometry_of(blocks[0]).hidden, moe._stream_dtype_of(blocks[0])
    for family in sorted({_family(rows) for rows in widths}):
        keys = mx.random.split(mx.random.key(family), len(blocks))
        inputs = [(2 * mx.random.normal((1, family, hidden), key=key)).astype(dtype) for key in keys]
        mx.eval(inputs)

        def form(new: bool, family: int = family):
            def layers(*rows: mx.array) -> mx.array:
                choose(family, new)
                out = mx.zeros_like(rows[0])
                for block, x in zip(blocks, rows):
                    out = moe.forward(block, x + mx.clip(out, -1, 1), context=launch_cuts.COMPILED, allow_staged_nax=False)
                return out

            return mx.compile(layers)

        forms = form(False), form(True)

        def same_bits(inputs: list[mx.array] = inputs, forms: tuple = forms):
            old, new = (run(*inputs) for run in forms)
            return (True, None) if launch_cuts.bits_equal(old, new) else (None, "the two forms differ")

        def clock(_plan: Any, inputs: list[mx.array] = inputs, forms: tuple = forms) -> GpuRace:
            times: tuple = [], []
            for turn in range(2 * _TRIES):
                which = (0, 1, 1, 0)[turn % 4]  # the two runs of a pair, one right after the other
                started = time.perf_counter_ns()
                mx.eval(forms[which](*inputs))
                times[which].append(time.perf_counter_ns() - started)
            return GpuRace(*map(tuple, times), 1)

        # Not in an idle minute: a form that is traced again changes what the server runs.
        won, _why = proofs.decide("rotated_rows", [1, family, hidden, str(dtype), len(blocks)], same_bits, race=clock, idle=False)
        choose(family, won is not None)
    print(f"[mtplx] expert rows rotated once, timed on this Mac: {', '.join(f'{f}+ rows {_FASTER[f]}' for f in _FASTER)}", flush=True)


__all__ = ["kernel", "race", "rotate", "serves"]
