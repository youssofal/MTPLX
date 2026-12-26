"""Self-test of this Mac: the native executor, and the main kernels next to the library's own result.

``python -m mtplx.engine.selftest`` records a handful of small MLX graphs,
replays each on other inputs and compares every output bit for bit with what
MLX computes.  Prints one line per case and a verdict with the GPU, so a user
on any Mac can say in one paste whether the engine works there.  Runs in about
a second.  Exit status: 0 pass, 1 a case failed, 2 the engine is unavailable.

``mtplx doctor kernels`` (:func:`check_mac`) goes on to the kernels: what a
start of MTPLX proves by itself, then the main kernels of a decode round and of
a prompt, each beside the library calls it replaces, bits and GPU time, at the
widths this Mac serves.  Not in it: the block drafter and the small kernels
around attention and sampling.
It takes 3 minutes at most and returns one report for one Mac.  The report
holds the engine's two result files as this Mac wrote them, so a release can
ship them.

Neither loads a model.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator


def bits(array: Any) -> bytes:
    """The exact bytes of an evaluated array, whatever its type."""

    import mlx.core as mx

    if not array.size:
        return b""
    flat = mx.contiguous(array).reshape(-1)
    if flat.dtype == mx.bool_:
        flat = flat.astype(mx.uint8)
    view = flat.view(mx.uint8)
    mx.eval(view)
    # Through the buffer protocol, so the self-test needs nothing but MLX.
    return bytes(memoryview(view))


def record(
    engine: Any,
    fn: Callable[..., list],
    make_inputs: Callable[[int], list],
    *,
    name: str,
    pinned: list | None = None,
    warm: bool = True,
):
    """Record one evaluation of ``fn`` and seal it.  Returns (program, trace, ir).

    ``fn`` takes the inputs positionally and returns a list of lazy arrays.
    ``make_inputs(seed)`` builds a fresh, evaluated input list.  The inputs of
    the recorded call are dropped before the evaluation, as a real call site
    drops the state it replaces, so MLX is free to write into them in place.
    """

    import mlx.core as mx

    if pinned:
        engine.pin(pinned)
    if warm:
        # Never record a first call: it compiles kernels and allocates.
        first = make_inputs(1000)
        mx.eval(*first)
        outs = fn(*first)
        del first
        mx.eval(*outs)
        del outs
    inputs = make_inputs(1001)
    mx.eval(*inputs)
    engine.settle(inputs)
    refs = engine.describe(inputs)
    outs = fn(*inputs)
    del inputs
    engine.record_begin(label=name)
    try:
        mx.eval(*outs)
    finally:
        trace = engine.record_end()
    ir = engine.build(trace, inputs=refs, outputs=outs, name=name)
    return engine.seal(ir), trace, ir


def check(
    engine: Any,
    program: Any,
    fn: Callable[..., list],
    make_inputs: Callable[[int], list],
    *,
    seeds: tuple[int, ...] = (7, 8, 9),
    extra_refs: int = 0,
) -> str:
    """Replay on other inputs and compare with MLX.  ``""`` when all bits match."""

    import mlx.core as mx

    for seed in seeds:
        reference_inputs = make_inputs(seed)
        mx.eval(*reference_inputs)
        engine.settle(reference_inputs)
        expected = fn(*reference_inputs)
        del reference_inputs
        mx.eval(*expected)
        expected_bits = [bits(x) for x in expected]
        expected_meta = [(tuple(x.shape), str(x.dtype)) for x in expected]

        inputs = make_inputs(seed)
        mx.eval(*inputs)
        outputs, reason = engine.try_run(program, inputs, extra_refs=extra_refs)
        del inputs
        if outputs is None:
            return f"seed {seed}: not replayed ({reason})"
        if len(outputs) != len(expected_bits):
            return f"seed {seed}: {len(outputs)} outputs, expected {len(expected_bits)}"
        for index, out in enumerate(outputs):
            if (tuple(out.shape), str(out.dtype)) != expected_meta[index]:
                return f"seed {seed}: output {index} is {out.shape} {out.dtype}"
            if bits(out) != expected_bits[index]:
                return f"seed {seed}: output {index} differs"
    return ""


def _cases() -> list[tuple[str, Callable[..., list], Callable[[int], list]]]:
    import mlx.core as mx

    def rand(seed: int, shape: tuple[int, ...], dtype: Any = None) -> Any:
        x = mx.random.normal(shape, key=mx.random.key(seed))
        return x.astype(dtype) if dtype is not None else x

    weight = rand(5, (64, 64), mx.float32)
    mx.eval(weight)

    def elementwise(a, b):
        y = mx.tanh(a * b + 1.5) - mx.sigmoid(a)
        return [y * y, mx.maximum(y, b)]

    def matmul_reduce(a, b):
        h = a @ weight
        return [mx.softmax(h, axis=-1), h.sum(axis=0), mx.argmax(h + b, axis=-1)]

    def slice_update(state, row):
        state[2:3, :] = row * 2.0
        return [state, state[1:4].sum(axis=0)]

    def gather(a, index):
        return [mx.take(a, index, axis=0), a[index[0]]]

    def half(a, b):
        y = (a.astype(mx.bfloat16) * b.astype(mx.bfloat16)).astype(mx.float16)
        return [y, mx.rsqrt(mx.abs(y).astype(mx.float32) + 1.0)]

    return [
        ("elementwise", elementwise, lambda s: [rand(s, (4, 64)), rand(s + 50, (4, 64))]),
        ("matmul_softmax_reduce", matmul_reduce, lambda s: [rand(s, (4, 64)), rand(s + 50, (4, 64))]),
        ("slice_update_in_place", slice_update, lambda s: [rand(s, (8, 64)), rand(s + 50, (1, 64))]),
        (
            "gather",
            gather,
            lambda s: [rand(s, (16, 32)), mx.array([(s * 3) % 16, (s * 5) % 16, 1], dtype=mx.int32)],
        ),
        ("half_types", half, lambda s: [rand(s, (4, 64)), rand(s + 50, (4, 64))]),
    ]


def run(*, verbose: bool = True) -> dict:
    from . import runtime

    report: dict[str, Any] = {"available": False, "cases": [], "passed": False}
    if not runtime.available():
        report["unavailable"] = runtime.unavailable()
        if verbose:
            print(f"mtplx engine: UNAVAILABLE ({report['unavailable']})")
        return report
    report["available"] = True
    engine = runtime.engine()
    info = engine.info()
    report["info"] = info
    if verbose:
        print(
            f"mtplx engine {info['module_version']} on {info['gpu_name']} "
            f"({info['gpu_arch']}), macOS {info['macos']}, encoder {info['encoder_class']}"
        )
    failures = 0
    for name, fn, make_inputs in _cases():
        entry: dict[str, Any] = {"name": name}
        try:
            program, trace, ir = record(engine, fn, make_inputs, name=name)
            again, _trace, _ir = record(engine, fn, make_inputs, name=name, warm=False)
            entry["launches"] = program.launches
            entry["mlx_command_buffers"] = trace.mlx_command_buffers
            entry["clobbered_inputs"] = program.clobbered_inputs
            problem = check(engine, program, fn, make_inputs)
            if not problem and again.ir.signature() != program.ir.signature():
                problem = "a second recording gave another signature"
            entry["last_run"] = engine.last_run()
        except Exception as exc:  # a refusal is a failure of the self-test
            problem = f"{type(exc).__name__}: {exc}"
        entry["problem"] = problem
        failures += 1 if problem else 0
        report["cases"].append(entry)
        if verbose:
            verdict = "ok  " if not problem else "FAIL"
            detail = f"{entry.get('launches', '?')} launches" if not problem else problem
            print(f"  {verdict} {name}: {detail}")
    report["passed"] = failures == 0
    report["counters"] = engine.counters()
    if verbose:
        print("mtplx engine: PASS" if report["passed"] else f"mtplx engine: FAIL ({failures} cases)")
    return report


# ---------------------------------------------------- the main kernels beside the library

#: Seconds for the whole check, so that an owner is done in 3 minutes, and how long the last kernel may still take.
SECONDS, GRACE = 165, 10
#: Tokens one check of a chat reads at once: a short one, the usual one, the longest.
WIDTHS = (2, 4, 8)
#: Largest difference, as a share of the values' size, where a kernel adds in another order than the library.
CLOSE = 0.1
#: Bytes of different weights a chain of products walks through: more than a cache holds, as in a model.
WALK = 128 << 20
#: The dense products of the models: bits, group, and the two sizes a chain goes to and from.
PRODUCTS = {
    "35B": (8, 64, 2048, 4096), "4B": (4, 64, 2560, 4096), "9B": (4, 64, 4096, 12288), "27B": (4, 32, 5120, 8192),
    "Nano": (4, 64, 3072, 8192), "9B Speed": (6, 64, 4096, 12288),
}  # fmt: skip


@dataclass
class Case:
    """One kernel at one width, and the library calls it stands in for."""

    kernel: str
    form: str
    library: Callable[..., list]
    ours: Callable[..., list]
    inputs: Callable[[int], list]
    weights: list = field(default_factory=list)
    allowed: float = 0.0  # 0: every bit
    #: False: this Mac keeps the library until someone has measured it here.  None: the engine
    #: times both itself when a model loads and takes the faster one, so the time says which.
    served: bool | None = True
    prompt: bool = False  # reads a prompt, which runs outside of a compiled step
    #: A chain made by :func:`_steps`.  To compare, each of our steps reads the library's results of the step
    #: before, or the rounding of the whole chain would add up.
    chain: bool = False


def _mac() -> SimpleNamespace:
    """What the cases need to know of this Mac.  M1 and M2 compute in float16, later ones in bfloat16."""

    import mlx.core as mx
    from mtplx import nax_detect
    from mtplx.hardware import total_memory_gib
    from mtplx.kernels import one_read_rows

    own, other = mx.bfloat16, mx.float16
    if one_read_rows.library_repeats_reads():
        own, other = other, own
    return SimpleNamespace(
        older=one_read_rows.library_repeats_reads(),
        tensor_units=nax_detect.nax_available(),
        memory_gb=total_memory_gib(),
        # Every width in this Mac's own number format, the usual one in the other.
        formats=lambda widths=WIDTHS: ((own, widths), (other, (4,))),
        dtypes=(own, other),
    )


def _draw(seed: int, *shape: int, size: float = 1.0, dtype: Any = None) -> Any:
    import mlx.core as mx

    x = size * mx.random.normal(shape, key=mx.random.key(seed))
    return x if dtype is None else x.astype(dtype)


def _words(seed: int, *shape: int) -> Any:
    """Random 32-bit words.  ``randint`` draws them as floats, which leaves the lowest codes of every word at 0."""

    import mlx.core as mx

    return mx.random.split(mx.random.key(seed), math.prod(shape) // 2).reshape(shape)


def _packed(seed: int, *shape: int, bits: int, group: int, dtype: Any) -> tuple:
    """Weights as a pack stores them (codes, scales, biases), sized so that a product keeps its input's size."""

    import mlx.core as mx

    *lead, k = shape
    keys = mx.random.split(mx.random.key(seed), 2)
    step = (12 / (k * (4**bits - 1))) ** 0.5
    scales = step * mx.random.uniform(0.8, 1.2, (*lead, k // group), key=keys[0])
    biases = -scales * (2**bits - 1) * mx.random.uniform(0.45, 0.55, scales.shape, key=keys[1])
    return _words(seed, *lead, k * bits // 32), scales.astype(dtype), biases.astype(dtype)


def _type(dtype: Any) -> str:
    return str(dtype).rpartition(".")[2]


def _linear(packed: tuple, group: int, bits: int, kind: Any = None) -> Any:
    """A linear layer around weights that are quantized already."""

    import mlx.nn as nn

    kind = kind or nn.QuantizedLinear
    module = kind.__new__(kind)
    nn.Module.__init__(module)
    module.weight, module.scales, module.biases = packed
    module.group_size, module.bits, module.mode = group, bits, "affine"
    return module


def _steps(step: Callable[..., list], state: list, given: tuple, count: int) -> list:
    """``count`` steps in a row and all their results.  Each reads those of the step before it, or the ones ``given``."""

    seen: list = []
    for at in range(count):
        state = step(at, *state)
        seen += state
        if given:
            state = given[len(seen) - len(state) : len(seen)]
    return seen


def _products(mac: Any) -> Iterator[Case]:
    """The dense products of a check, layer after layer."""

    import mlx.core as mx
    from mtplx import nax_verify
    from mtplx.kernels import nemochonk_trunk, one_read_group, one_read_rows, packed_products

    def kernels(model: str, rows: int, bits: int, group: int, k: int, n: int) -> Iterator[tuple]:
        wide = min(one_read_rows._library_rows(k, n), one_read_rows._library_rows(n, k))
        if mac.older and rows < wide:
            yield "one_read_rows", partial(one_read_rows.product, bits=bits, group=group), 0.0, True
        if bits == 8 and rows > 4 and packed_products.available():
            yield "packed_products", partial(packed_products.product, one_row=False), 0.0, True
        if bits == 8 and rows > 4 and one_read_group.available():
            yield "one_read_group", one_read_group.product, 0.0, not packed_products.available()
        if rows == 4 and model in ("9B", "27B"):  # the start of these two switches it on
            yield "qmm_m4", partial(nax_verify.nax_qmm_m4, group_size=group), CLOSE, True
        if model == "Nano" and not mac.older and rows in nemochonk_trunk.FASTER[bits]:
            nano = lambda x, w, s, b: nemochonk_trunk.affine(x[None], w, s, b, bits)[0][0]  # noqa: E731
            yield "nemochonk_trunk", nano, CLOSE, True

    for model, (bits, group, k, n) in PRODUCTS.items():
        pairs = max(1, WALK // (k * n * bits // 4))
        for dtype, widths in mac.formats((*WIDTHS, 12) if bits == 8 else WIDTHS):
            shapes = ((n, k), (k, n)) * pairs
            matrices = [_packed(at, *shape, bits=bits, group=group, dtype=dtype) for at, shape in enumerate(shapes)]

            def walk(multiply: Callable, x: Any, *given: Any, matrices: list = matrices) -> list:
                return _steps(lambda at, x: [multiply(x, *matrices[at])], [x], given, len(matrices))

            stock = partial(mx.quantized_matmul, transpose=True, group_size=group, bits=bits)
            for rows in widths:
                for name, multiply, allowed, served in kernels(model, rows, bits, group, k, n):
                    yield Case(
                        name, f"{model} {bits}-bit g{group} {_type(dtype)}, {rows} rows", partial(walk, stock), partial(walk, multiply),
                        lambda seed, rows=rows, k=k, dtype=dtype: [_draw(seed, rows, k, dtype=dtype)],
                        [part for matrix in matrices for part in matrix], allowed, served, chain=True,
                    )  # fmt: skip


def _reads(mac: Any) -> Iterator[Case]:
    """The read of the four residual streams, with the write of the block before it folded in."""

    from mtplx import nax_detect
    from mtplx.kernels import hc_verify_read as hc, hc_verify_read_q8 as eight_bit
    from mtplx.models.qwen4_exp import GatedResidual

    served, _why = hc.device_route(nax_detect.gpu_architecture())
    for model, width, rank, widths, packed in (
        ("35B Bare-Speed, 8-bit", 2048, 256, WIDTHS, True), ("35B", 2048, 256, WIDTHS, False), ("Flash-Next", 2560, 320, (4,), False),
    ):  # fmt: skip
        sizes = SimpleNamespace(hc_count=4, hidden_size=width, hc_lowrank=rank, rms_norm_eps=1e-6)
        for dtype, counts in mac.formats(widths):
            blocks = []
            for seed in range(max(1, WALK // (4 * 4 * width * rank))):
                block = GatedResidual(sizes, use_combine=True)
                block.hc_norm.weight = (1 + _draw(4 * seed, 4 * width, size=0.1)).astype(dtype)
                block.input_mix_weight_down.weight = _draw(4 * seed + 1, rank, 4 * width, size=0.01, dtype=dtype)
                block.input_mix_weight_up.weight = _draw(4 * seed + 2, 4 * width, rank, size=0.06, dtype=dtype)
                block.block_inject_weight.weight = _draw(4 * seed + 3, 4, 4 * width, size=0.01, dtype=dtype)
                if packed:
                    for at, name in enumerate(("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"), 4 * seed):
                        setattr(block, name, _linear(_packed(at, *block[name].weight.shape, bits=8, group=64, dtype=dtype), 64, 8))
                blocks.append(block)
            table = hc.sigmoid_table(dtype)
            packs = [eight_bit.prepare_q8_verify_pack(block, check_device=False) for block in blocks] if packed else ()

            def library(*state: Any, blocks: list = blocks) -> list:
                def step(at: int, x: Any, out: Any, gate: Any) -> list:
                    out, x, gate = blocks[at](x, (out, gate))
                    return [x, out, gate]

                hc._PROBING[0] = True  # the library's chain, whatever this process has switched on
                try:
                    return _steps(step, list(state), (), len(blocks))
                finally:
                    hc._PROBING[0] = False

            def ours(*state: Any, blocks: list = blocks, packs: Any = packs, table: Any = table) -> list:
                def step(at: int, x: Any, out: Any, gate: Any) -> list:
                    block = blocks[at]
                    norm, down, up, inject = (block[name].weight for name in (
                        "hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"
                    ))  # fmt: skip
                    if packs:
                        sizes = dict(hc=4, hidden=x.shape[-1] // 4, lowrank=down.shape[0], eps=1e-6)
                        out, x, gate = eight_bit.hc_verify_read_q8(x[0], norm, packs[at], pending_block_out=out[0], pending_inject=gate[0], **sizes)
                    else:
                        out, x, gate = hc.read_rows(x[0], norm, down, up, inject, out[0], gate[0], hc=4, eps=1e-6, sigmoid=table)
                    return [y[None] for y in (x, out, gate)]

                return _steps(step, list(state[:3]), state[3:], len(blocks))

            for rows in counts:
                yield Case(
                    "hc_verify_read", f"{model} {_type(dtype)}, {rows} rows", library, ours,
                    lambda seed, rows=rows, width=width, dtype=dtype: [
                        _draw(seed, 1, rows, 4 * width, size=3.0, dtype=dtype), _draw(seed + 1, 1, rows, width, dtype=dtype),
                        _draw(seed + 2, 1, rows, 4, dtype=dtype),
                    ],
                    [table, *(w for block in blocks for w in _arrays(block)), *(w for pack in packs for w in pack)],
                    CLOSE if packed else 0.0, packed or served, chain=True,
                )  # fmt: skip


def _arrays(module: Any) -> list:
    from mlx.utils import tree_flatten

    return [value for _name, value in tree_flatten(module.parameters())]


def _recurrent(mac: Any) -> Iterator[Case]:
    """The recurrent layer of the hybrid models: six library launches in one."""

    from mtplx.kernels import gdn_rows_fused as gdn
    from mtplx.kernels.launch_cuts import COMPILED
    from mtplx.models.qwen4_exp import SigmoidRMSNormGated, _fused_conv_norm_rows_max_s

    def parts(wide: Any, heads: int) -> tuple:
        """The input product's rows, and whether they are so many that the layer takes the library's convolution."""
        many = wide.shape[0] > _fused_conv_norm_rows_max_s()
        return [part[None] if many else part for part in gdn._split(wide, hv=heads)], many

    for (model, heads), (dtype, widths) in product((("35B", 32), ("Flash-Next", 48)), mac.formats()):
        gdn._build_tables(dtype)
        norm = SigmoidRMSNormGated(128)
        norm.weight = (1 + _draw(11, 128, size=0.2)).astype(dtype)
        drawn = partial(gdn._random_case, a_log_dtype=dtype, hv=heads)
        _wide, _conv, conv_w, a_log, dt_bias, _state = drawn(1, dtype, 0, 0)

        def library(wide, conv, state, heads=heads, norm=norm, conv_w=conv_w, a_log=a_log, dt_bias=dt_bias) -> list:
            rows, many = parts(wide, heads)
            gdn._PROBING[0] = True
            try:
                return list((gdn.stock_batched_rows if many else gdn.stock_rows)(*rows, conv, conv_w, a_log, dt_bias, state, norm))
            finally:
                gdn._PROBING[0] = False

        def ours(wide, conv, state, heads=heads, norm=norm, conv_w=conv_w, a_log=a_log, dt_bias=dt_bias) -> list:
            rows, many = parts(wide, heads)
            return list(gdn.rows_step(
                *rows, conv, conv_w, a_log, dt_bias, state, norm.weight, eps=float(norm.eps), context=COMPILED, stock_conv=many,
            ))  # fmt: skip

        tables = [gdn.beta_table(dtype), gdn.gate_table(dtype, COMPILED), gdn.silu_table(dtype, COMPILED)]
        for rows in widths:
            yield Case(
                "gdn_rows", f"{model} {_type(dtype)}, {rows} rows", library, ours,
                lambda seed, rows=rows, dtype=dtype, drawn=drawn: [drawn(rows, dtype, seed, 997 * seed)[at] for at in (0, 1, 5)],
                [norm.weight, conv_w, a_log, dt_bias, *tables],
            )  # fmt: skip


def _attention(mac: Any) -> Iterator[Case]:
    """Attention over a chat of 16K tokens: the 35B's picked blocks, then the dense models' whole history."""

    import mlx.core as mx
    from mtplx.kernels import launch_cuts, qsa_rows_attend, sdpa_gqa_packed

    chat, scale = 16384, 256**-0.5
    launch_cuts.load_all()
    served = launch_cuts.serves("qsa_rows_attend")

    def picked(seed: int, rows: int, dtype: Any) -> list:
        q = _draw(seed, 1, 16, rows, 256, dtype=dtype)
        return [q, *qsa_rows_attend.token_lists(chat - 100, rows, 512, chat, mx.random.key(seed))]

    for dtype, widths in mac.formats():
        history = [_draw(seed, 1, 2, chat, 256, dtype=dtype) for seed in (1, 2)]
        for rows in widths:
            yield Case(
                "qsa_rows_attend", f"35B {_type(dtype)}, {rows} rows",
                lambda q, idx, ok, kv=history: [qsa_rows_attend.stock_attention(q, *kv, idx, ok, scale)],
                lambda q, idx, ok, kv=history: [qsa_rows_attend.attention(q, *kv, idx, ok, scale)],
                partial(picked, rows=rows, dtype=dtype), history, served=served,
            )  # fmt: skip

    # Without tensor units a load times this kernel at every width and drops it where the library is faster.
    for dtype, widths in mac.formats((4,) if mac.tensor_units else (4, 8)):
        history = [_draw(seed, 1, 4, chat, 256, dtype=dtype) for seed in (1, 2)]
        for (model, heads), rows in product((("27B", 24), ("4B", 16)), widths):
            offset = mx.array([chat - rows], mx.int32)
            mask = mx.arange(chat) <= offset - rows + mx.arange(rows)[:, None]
            kernel = sdpa_gqa_packed.verify_kernel(rows, False, portable=not mac.tensor_units)
            masked = {"mask": mask} if kernel is sdpa_gqa_packed.sdpa_gqa_packed_portable else {}
            yield Case(
                "sdpa_gqa_packed", f"{model} {_type(dtype)}, {rows} rows",
                lambda q, kv=history, mask=mask: [mx.fast.scaled_dot_product_attention(q, *kv, scale=scale, mask=mask)],
                lambda q, kv=history, at=offset, run=kernel, more=masked: [
                    run(queries=q, keys=kv[0], values=kv[1], offset=at, scale=scale, **more)
                ],
                lambda seed, heads=heads, rows=rows, dtype=dtype: [_draw(seed, 1, heads, rows, 256, dtype=dtype)],
                [*history, offset, mask], CLOSE, served=True if mac.tensor_units else None,
            )  # fmt: skip


def _expert_layer(seed: int, dtype: Any, codes: bool = False) -> Any:
    """One expert layer with the 35B's sizes: 8-bit weights, or the 16-level codes of a Bare-Speed pack."""

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
    from mtplx.models.qwen4_exp import Lut4SwitchLinear, SparseMoeBlock, _FusedGateUpMLP, _FusedGateUpSwitchGLU

    experts, hidden, inner = 256, 2048, 512
    pack = dict(bits=8, group=64, dtype=dtype)

    def linear(at: int, *shape: int, kind: Any = None) -> Any:
        return _linear(_packed(seed + at, *shape, **pack), 64, 8, kind)

    block = SparseMoeBlock.__new__(SparseMoeBlock)
    nn.Module.__init__(block)
    block.num_experts, block.top_k, block.norm_topk_prob, block.sharding_group = experts, 8, True, None
    block.gate, block.shared_expert_gate = linear(0, experts, hidden), linear(1, 1, hidden)
    shared = _packed(seed + 2, 2 * inner, hidden, **pack)
    block.shared_expert = _FusedGateUpMLP(linear(3, hidden, inner), *shared, group_size=64, bits=8, mode="affine")
    if codes:
        steps = lambda at, *shape: (0.02 * mx.random.uniform(0.5, 1.5, shape, key=mx.random.key(seed + at))).astype(dtype)  # noqa: E731
        signs = lambda at, n: (2 * mx.random.randint(0, 2, (n,), key=mx.random.key(seed + at)) - 1).astype(mx.int8)  # noqa: E731
        down = Lut4SwitchLinear(
            inner, hidden, experts, lut4_weight=_words(seed + 4, experts, hidden, inner // 8), scales=steps(5, experts, hidden, inner // 32),
            hadamard_in_signs=signs(6, inner), scale_dtype=dtype,
        )  # fmt: skip
        block.switch_mlp = _FusedGateUpSwitchGLU(
            down, _words(seed + 7, experts, 2 * inner, hidden // 8), steps(8, experts, 2 * inner, hidden // 32), None, 32, 4, "lut4_lm",
            gu_hadamard_in_signs=signs(9, hidden), hadamard_block=32,
        )  # fmt: skip
    else:
        down = linear(4, experts, hidden, inner, kind=QuantizedSwitchLinear)
        gate_up = _packed(seed + 5, experts, 2 * inner, hidden, **pack)
        block.switch_mlp = _FusedGateUpSwitchGLU(down, *gate_up, group_size=64, bits=8, mode="affine")
    return block


def _experts(mac: Any) -> Iterator[Case]:
    """The expert step of the 35B: router, eight experts a token, the shared expert and the write into the streams."""

    from mtplx.kernels import launch_cuts, moe_grouped_verify as moe, rotated_rows

    def visit(block: Any, *inputs: Any) -> list:
        return [moe.forward(block, *inputs, context=launch_cuts.COMPILED, allow_staged_nax=False)]

    def inputs(seed: int, rows: int, dtype: Any) -> list:
        sizes = ((2048, 2.0), (8192, 1.0), (4, 1.0))  # the tokens, the streams, the gates of the write
        return [_draw(seed + at, 1, rows, wide, size=size, dtype=dtype) for at, (wide, size) in enumerate(sizes)]

    for dtype, widths in mac.formats():
        block = _expert_layer(20, dtype)
        weights = [*_arrays(block), *moe._tables_for_context(dtype, launch_cuts.COMPILED)]
        for rows in widths:
            yield Case(
                "moe_grouped_verify", f"35B 8-bit {_type(dtype)}, {rows} rows",
                lambda *inputs, block=block: [moe._in_steps(moe._stock_block_forward, block, *inputs)],
                partial(visit, block), partial(inputs, rows=rows, dtype=dtype), weights,
            )  # fmt: skip
    # Bare-Speed keeps its experts as 16-level codes, which the library cannot read.  Of the two forms of that read
    # an M1 or M2 takes the one it timed faster at load and an M5 the second; an M3 or M4 waits for this very race.
    dtype = mac.dtypes[0]
    block = _expert_layer(40, dtype, codes=True)
    weights = [*_arrays(block), *moe._tables_for_context(dtype, launch_cuts.COMPILED)]

    def form(rows: int, rotated: bool, *inputs: Any) -> list:
        rotated_rows._FASTER[rotated_rows._family(rows)] = rotated
        for kernel in (
            moe._grouped_routed_glu_kernel, moe._folded_route_glu_shared_kernel, moe._fused_routed_down_shared_kernel,
            moe._grouped_routed_down_kernel,
        ):  # fmt: skip
            kernel.cache_clear()
        return visit(block, *inputs)

    for rows in (*WIDTHS, 16):  # the last one is what several agents share
        yield Case(
            "rotated_rows", f"35B 16-level codes {_type(dtype)}, {rows} rows", partial(form, rows, False), partial(form, rows, True),
            partial(inputs, rows=rows, dtype=dtype), weights, served=None if mac.older else mac.tensor_units,
        )  # fmt: skip


def _nano(mac: Any) -> Iterator[Case]:
    """One layer of each kind of Mistral 5 Nano, random weights, beside the plain arithmetic the model file keeps."""

    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    from mtplx.models import nemochonk

    if mac.memory_gb < 32:  # no pack of it runs there
        return
    exact = ("read_logit", "write_logit", "retention_logit", "A_log", "dt_bias", "router_biases")  # float32 in every pack

    def drawn(at: int, name: str, value: Any, dtype: Any) -> Any:
        if value.dtype == mx.uint32:
            return _words(at, *value.shape)
        if value.dtype == mx.uint8:
            return mx.full(value.shape, 121, dtype=mx.uint8)  # the exponent of 1/64
        if name.endswith(exact):
            return _draw(at, *value.shape, size=0.1, dtype=mx.float32)
        if value.ndim == 1:
            return (1 + _draw(at, *value.shape, size=0.05)).astype(dtype)
        return _draw(at, *value.shape, size=value.shape[-1] ** -0.5, dtype=dtype)

    def plain(layer: Callable, x: Any) -> list:
        with nemochonk.nemochonk_reference_mode(True):
            return [layer(x)]

    def fused(layer: Callable, x: Any) -> list:
        nemochonk.reset_nemochonk_decline_counters()
        out = layer(x)
        if declined := nemochonk.nemochonk_decline_counters():
            raise RuntimeError(f"the plain way served instead: {declined}")
        return [out]

    for dtype, widths in mac.formats((4,)):
        model = nemochonk.Model(nemochonk.ModelArgs(hybrid_layer_pattern="M-*E", moe_num_experts=64, vocab_size=1024, mtp_num_layers=0))
        named = tree_flatten(model.parameters())
        model.update(tree_unflatten([(name, drawn(at, name, value, dtype)) for at, (name, value) in enumerate(named)]))
        recurrent, sparse = model.model.layers
        for kernel, layer in {
            "nemochonk_gdp": lambda x, model=model, layer=recurrent: layer.self_attn(x, cache=model.make_cache()[0]),
            "nemochonk_dsa": lambda x, model=model, layer=sparse: layer.self_attn(x, cache=model.make_cache()[1])[0],
            "nemochonk_moe": lambda x, layer=sparse: layer.mlp(x, x, x),
        }.items():
            for rows in widths:
                yield Case(
                    kernel, f"Nano {_type(dtype)}, {rows} rows", partial(plain, layer), partial(fused, layer),
                    lambda seed, rows=rows, dtype=dtype: [_draw(seed, 1, rows, 3072, dtype=dtype)], _arrays(model), CLOSE,
                )  # fmt: skip


def _prompt(mac: Any) -> Iterator[Case]:
    """What reads a prompt: 512 tokens at a time."""

    import mlx.core as mx
    import mlx.nn as nn
    from mtplx import moe_sorted_gather
    from mtplx.kernels import (
        gdn_gated_norm, gdn_prefill_prework, hc_prefill, prefill_moe_tiles, prompt_attention, prompt_rows,
        qwen4_moe_prefill_combine,
    )  # fmt: skip
    from mtplx.models.prism_hadamard_qwen35 import mlx_chain_rotate
    from mtplx.kernels import hadamard_rotate, ternary_qmv

    rows, f32 = 512, mx.float32
    for dtype in mac.dtypes:
        name = f"{rows} tokens, {_type(dtype)}"
        streams, hidden = hc_prefill._HC, hc_prefill._HIDDEN
        weight = (1 + _draw(1, streams * hidden, size=0.1)).astype(dtype)
        split = (1, rows, streams, hidden)

        def norm_and_mix(x: Any, up: Any, weight: Any = weight, split: tuple = split) -> list:
            normed = mx.fast.rms_norm(x.reshape(split), None, 1e-6).reshape(x.shape) * weight
            return [mx.mean(mx.sigmoid(up).reshape(split) * normed.reshape(split), axis=-2)]

        yield Case(
            "hc_prefill", name, norm_and_mix,
            lambda x, up, weight=weight: [hc_prefill._mix(up, hc_prefill._normalize(x, weight, 1e-6))],
            lambda seed, dtype=dtype, wide=streams * hidden: [
                _draw(seed, 1, rows, wide, size=3.0, dtype=dtype), _draw(seed + 1, 1, rows, wide, size=12.0, dtype=dtype)
            ],
            [weight, hc_prefill._sigmoid_table(dtype)], prompt=True,
        )  # fmt: skip
        yield Case(
            "gdn_gated_norm", name,
            lambda x, gate, dtype=dtype: [(mx.sigmoid(gate.astype(f32)) * x.astype(f32)).astype(dtype)],
            lambda x, gate: [gdn_gated_norm.sigmoid_gate(x, gate)],
            lambda seed, dtype=dtype: [_draw(seed + at, 1, rows, 48, 128, size=2.0 + at, dtype=dtype) for at in (0, 1)],
            [gdn_gated_norm.sigmoid_table(dtype)], prompt=True,
        )  # fmt: skip
        work = gdn_prefill_prework
        dim, key, head, taps = work._CONV_DIM, work._KEY_DIM, work._HEAD, work._KERNEL
        conv_w = _draw(2, dim, taps, 1, size=0.5, dtype=dtype)

        def convolve(qkv: Any, state: Any, conv_w: Any = conv_w, dim: int = dim, key: int = key, head: int = head) -> list:
            wide = nn.silu(mx.conv1d(mx.concatenate([state, qkv], axis=1), conv_w, groups=dim))
            q, k, v = (part.reshape(1, rows, -1, head) for part in mx.split(wide, [key, 2 * key], -1))

            def unit(t: Any) -> Any:
                full = t.astype(f32)
                return (full * mx.rsqrt((full * full).sum(-1, keepdims=True) + 1e-6)).astype(t.dtype)

            return [head**-0.5 * unit(q), unit(k), v]

        yield Case(
            "gdn_prefill_prework", name, convolve,
            lambda qkv, state, conv_w=conv_w, head=head: list(work.gdn_prefill_prework(qkv, state, conv_w, head**-0.5)),
            lambda seed, dtype=dtype, dim=dim, taps=taps: [
                _draw(seed, 1, rows, dim, dtype=dtype), _draw(seed + 1, 1, taps - 1, dim, dtype=dtype)
            ],
            [conv_w, gdn_prefill_prework.silu_table(dtype)], prompt=True,
        )  # fmt: skip

        def sorted_experts(seed: int, dtype: Any = dtype) -> list:
            scores = mx.softmax(_draw(seed, rows, 8, size=3.0, dtype=dtype), axis=-1, precise=True)
            order = mx.argsort(mx.random.uniform(shape=(rows * 8,), key=mx.random.key(seed))).astype(mx.uint32)
            outputs, shared = _draw(seed + 1, rows * 8, 2048, dtype=dtype), _draw(seed + 2, rows, 2048, dtype=dtype)
            return [outputs, order, scores / scores.sum(axis=-1, keepdims=True), shared]

        combine = qwen4_moe_prefill_combine
        yield Case(
            "moe_prefill_combine", name, lambda *parts: [combine.moe_prefill_combine_reference(*parts)],
            lambda *parts: [combine._launch(*parts)], sorted_experts, prompt=True,
        )  # fmt: skip

    if not mac.tensor_units:  # M1 to M4
        dtype, experts = mac.dtypes[0], 64
        w, s, b = _packed(3, experts, 1024, 2048, bits=8, group=64, dtype=dtype)

        def visits(seed: int) -> list:
            chosen = mx.sort(mx.random.randint(0, experts, (rows * 8,), key=mx.random.key(seed)).astype(mx.uint32))
            token = mx.random.randint(0, rows, (rows * 8,), key=mx.random.key(seed + 1)).astype(mx.uint32)
            return [_draw(seed, rows, 1, 2048, dtype=dtype), token, chosen]

        yield Case(
            "prefill_moe_tiles", f"{rows} tokens, 8-bit {_type(dtype)}",
            lambda x, token, chosen: [moe_sorted_gather.swiglu_rows(x, token, w, s, b, chosen, group_size=64, bits=8)],
            lambda x, token, chosen: [prefill_moe_tiles._launch_simd(
                x, token, w, s, b, chosen, group_size=64, bits=8, paired=True,
            )],
            visits, [w, s, b], prompt=True,
        )  # fmt: skip
        keys = 4100

        def choices(seed: int) -> list:
            """Each 32 rows like the same 4-key blocks, one in eight, and see their own past of 64 tokens."""

            liked = mx.random.uniform(shape=(rows // 32, keys // 4), key=mx.random.key(seed)) < 0.125
            back = mx.arange(rows)[:, None] + keys - rows - mx.arange(keys)[None]
            seen = mx.repeat(mx.repeat(liked, 4, axis=1), 32, axis=0) | (back < 64)
            q, k, v = (_draw(seed + at, 1, heads, count, 256, dtype=dtype) for at, (heads, count) in enumerate([(16, rows), (2, keys), (2, keys)]))
            return [q, k, v, (seen & (back >= 0))[None, None]]

        yield Case(
            "prompt_attention", f"{rows} of {keys} tokens, {_type(dtype)}",
            lambda q, k, v, mask: [mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 16, mask=mask)],
            lambda q, k, v, mask: [prompt_attention.attend(
                q, k, v, scale=1 / 16, mask=mask, block=prompt_attention.proven(8, q.dtype) or 8,
            )],
            choices, prompt=True,
        )  # fmt: skip
    if mac.older:
        for bits in prompt_rows._BITS:
            pack = _packed(7 + bits, 2048, 2048, bits=bits, group=64, dtype=mac.dtypes[0])
            yield Case(
                "prompt_rows", f"{rows} tokens, {bits}-bit",
                lambda x, pack=pack, bits=bits: [prompt_rows._LIBRARY(x, *pack, transpose=True, group_size=64, bits=bits)],
                lambda x, pack=pack, bits=bits: [prompt_rows.product(x, *pack, bits=bits, group=64)],
                lambda seed: [_draw(seed, rows, 2048, dtype=mac.dtypes[0])], list(pack), served=None, prompt=True,
            )  # fmt: skip

    half, wide = mx.float16, 5120  # Ternary Bonsai is stored in float16 for every Mac
    signs = mx.where(mx.random.uniform(shape=(wide,), key=mx.random.key(1)) < 0.5, -1.0, 1.0).astype(f32)
    codes = mx.random.randint(0, 3, (4096, wide // 16, 16), key=mx.random.key(2)).astype(mx.uint32)
    words = (codes << (2 * mx.arange(16, dtype=mx.uint32))).sum(axis=-1).astype(mx.uint32)
    steps = (0.004 + 0.02 * mx.random.uniform(shape=(4096, wide // 128), key=mx.random.key(3))).astype(half)
    for width in (1, 4):
        drawn = lambda seed, width=width: [_draw(seed, width, wide, size=0.5, dtype=half)]  # noqa: E731
        yield Case(
            "bonsai_rotation", f"Bonsai 27B, {width} rows", lambda x: [mlx_chain_rotate(x, signs, hadamard_rotate.BLOCK, inverse=False)],
            lambda x: [hadamard_rotate._launch(x, signs, False)], drawn, [signs],
        )  # fmt: skip
        yield Case(
            "bonsai_ternary_qmv", f"Bonsai 27B, {width} rows",
            lambda x: [mx.quantized_matmul(x, words, steps, -steps, transpose=True, group_size=128, bits=2)],
            lambda x, width=width: [
                ternary_qmv._launch(x, words, steps, width, ternary_qmv.ROWS_PER_SIMDGROUP, ternary_qmv.SIMDGROUPS)
            ],
            drawn, [words, steps], CLOSE,
        )  # fmt: skip


def _start(mac: Any) -> Iterator[tuple[str, Callable[[], list[dict]]]]:
    """What a start of MTPLX proves before it serves, for every format a pack comes in."""

    import mlx.core as mx
    from mtplx import kernel_selfcheck
    from mtplx.kernels import launch_cuts, moe_grouped_verify, nemochonk_trunk, one_read_group, one_read_rows, packed_products
    from mtplx.models.inkling.fast import attend, prompt_flash

    from . import runtime

    def row(name: str, form: str, reason: Any, apart: float | None = None, fault: bool = True) -> dict:
        apart = apart if apart is None or math.isfinite(apart) else None
        reason = _plain(reason) if reason else None
        return {"check": name, "form": form, "on": not reason, "fault": bool(reason) and fault, "reason": reason, "apart": apart}

    def lanes(form: str, *args: Any, switches: dict, **more: Any) -> list[dict]:
        said: list[str] = []
        listener = logging.Handler()
        listener.emit = lambda record: said.append(record.getMessage())
        before = dict(os.environ)
        os.environ.update(switches)
        kernel_selfcheck.logger.addHandler(listener)
        try:
            found = kernel_selfcheck.run_kernel_selfcheck(*args, **more)
        finally:
            kernel_selfcheck.logger.removeHandler(listener)
            os.environ.clear()
            os.environ.update(before)
        off = {lane: next((line for line in said if lane in line), "off") for lane, on in found["lanes"].items() if on == "fallback"}
        return [row(lane, form, off.get(lane), found["dmax"].get(lane)) for lane, on in found["lanes"].items() if on != "skipped"]

    if runtime.enabled():
        yield ENGINE, lambda: [{"engine": run(verbose=False)}]
    launch_cuts.load_all()
    for name in sorted(launch_cuts.CUTS):
        if launch_cuts.requested(name) and launch_cuts._PROBES[name] is not None:  # some say no to a whole family of Macs
            yield name, lambda name=name: [row(name, "", None if launch_cuts.serves(name) else launch_cuts._VERDICT[name], fault=False)]

    fused = ("QWEN_ROW_OWNED_ROUTER", "QWEN_COMBINE_TAIL", "FUSE_GDN_POST_CONV")
    hybrid = {f"MTPLX_{name}": "1" for name in fused}
    for dtype, other in (mac.dtypes, mac.dtypes[::-1]):
        for bits, group in ((4, 64), (4, 32), (8, 64), (6, 64)):
            form = f"{bits}-bit g{group} {_type(dtype)}"
            yield f"dense packs, {form}", partial(lanes, f"dense {form}", dtype, bits, group, switches={})
        yield f"3.6 35B, {_type(dtype)}", partial(lanes, f"3.6 35B {_type(dtype)}", dtype, 4, 64, switches=hybrid)
        for bits, group, layout in ((4, 64, "affine"), (4, 32, "affine"), (8, 64, "affine"), (4, 32, "lut4_lm")):
            for mixed in ({}, {"moe_dtypes": (dtype, other)}):
                form = f"{layout if layout != 'affine' else f'{bits}-bit'} g{group} {_type(dtype)}{' and ' + _type(other) if mixed else ''}"
                yield f"35B packs, {form}", partial(
                    lanes, f"35B {form}", dtype, bits, group, flash_next=True, matmul_layout=layout, switches={"MTPLX_NAX_VERIFY": "0"}, **mixed
                )  # fmt: skip
    yield "Bonsai", partial(lanes, "Bonsai 2-bit g128 float16", mx.float16, 2, 128, prism_ternary=True, switches={})

    def classes() -> list[dict]:
        out = []
        for bits, group, fast, dtype in product((4, 8), (32, 64, 128), (True, False), mac.dtypes):
            reason = None if one_read_rows.proven(bits, group, fast, dtype) else one_read_rows._PROVEN[bits, group, fast, dtype]
            out.append(row("one_read_rows", f"{bits}-bit g{group} {_type(dtype)}{'' if fast else ', uneven size'}", reason))
        return out

    def coded_experts(dtype: Any) -> list[dict]:
        block, ones = _expert_layer(40, dtype, codes=True), mx.ones((8192,), dtype)
        write = SimpleNamespace(
            hc_count=4, hidden_size=2048, hc_norm=SimpleNamespace(weight=ones),
            block_inject_weight=SimpleNamespace(weight=mx.zeros((4, 8192), dtype)),
        )  # fmt: skip
        found = moe_grouped_verify.install([SimpleNamespace(mlp=block, _hc=4, mlp_hyper_connection=write)], rows=(1, *WIDTHS))
        return [row("moe_grouped_verify", f"16-level codes {_type(dtype)}", found.get("partial_rows_declined") or found["declined"])]

    for dtype in mac.dtypes:
        yield "experts in 16-level codes", partial(coded_experts, dtype)
    if mac.older:
        yield "one_read_rows", classes
    for kernel in (packed_products, one_read_group):
        if kernel.available():
            for dtype in mac.dtypes:
                yield kernel.CUT, lambda kernel=kernel, dtype=dtype: [row(kernel.CUT, _type(dtype), kernel.check(dtype)[1])]
    for dtype in mac.dtypes:
        for bits in nemochonk_trunk.FASTER:
            yield f"Nano, {bits}", lambda dtype=dtype, bits=bits: [
                row("nemochonk_trunk", f"{bits} {_type(dtype)}", ", ".join(nemochonk_trunk.prove(dtype, bits)))
            ]
        yield "Inkling attention", lambda dtype=dtype: [row("inkling_attention", _type(dtype), attend.decline_reason(dtype))]
    yield "Inkling prompts", lambda: [
        row("inkling_prompt", "", None if prompt_flash.prove_at_load() is not False else "its check at load failed")
    ]


ENGINE = "the compiled engine"
#: The parts of the check, the most useful first: on a slow Mac the time may not reach the last one.
PARTS = {
    "the checks of a start": _start,
    "products": _products,
    "stream reads": _reads,
    "recurrent layers": _recurrent,
    "attention": _attention,
    "expert steps": _experts,
    "Nano's layers": _nano,
    "prompts": _prompt,
}


def _plain(reason: Any) -> str:
    """A reason in one line, without the name of the person or a path in their home."""

    text = f"{type(reason).__name__}: {reason}" if isinstance(reason, Exception) else str(reason)
    text = " ".join(text.split()).replace(str(Path.home()), "~")
    return re.sub(rf"\b{re.escape(Path.home().name)}\b", "user", text)[:300]


def _as_served(arm: Callable[..., list], prompt: bool = False) -> Callable[..., list]:
    """``arm`` the way the engine runs it: a library gate rounds differently in a compiled step than outside of one."""

    import mlx.core as mx
    from mtplx.attention_context import attention_phase
    from mtplx.compile_state import compiled_step_body

    traced = mx.compile(arm)

    def read(*inputs: Any) -> list:
        with attention_phase("prefill"):
            return arm(*inputs)

    def call(*inputs: Any) -> list:
        with attention_phase("decode_verify"), compiled_step_body():
            return traced(*inputs)

    return read if prompt else call


def _apart(got: list, want: list) -> float:
    """0.0 for the same bits, else the largest difference as a share of the values' size."""

    import mlx.core as mx
    from mtplx.kernels.launch_cuts import bits_equal

    worst = 0.0
    for a, b in zip(got, want, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            return math.inf
        if not bits_equal(a, b):
            a, b = a.astype(mx.float32), b.astype(mx.float32)
            share = (mx.abs(a - b).max() / mx.sqrt(mx.mean(b * b))).item()
            worst = max(worst, share if math.isfinite(share) else math.inf, 1e-30)
    return worst


def _measure(case: Case) -> dict:
    """The case's result beside the library's: bits, a replay on the native engine, and the GPU time of both."""

    import mlx.core as mx
    from mtplx.kernels.first_use import gpu_minima

    from . import runtime

    row: dict[str, Any] = {"kernel": case.kernel, "form": case.form, "served": case.served is not False}
    mx.eval(case.weights)
    library, ours, inputs = _as_served(case.library, case.prompt), _as_served(case.ours, case.prompt), case.inputs(1)
    mx.eval(inputs)
    try:
        want = library(*inputs)
        got = ours(*inputs, *(want if case.chain else ()))
        mx.eval(want, got)
        apart = _apart(got, want)
    except Exception as exc:  # noqa: BLE001 - a kernel this GPU will not build or launch is a result
        return {**row, "result": "refused", "reason": _plain(exc)}
    row["result"] = "same bits" if not apart else "close" if apart <= case.allowed else "differs"
    row["apart"] = apart if math.isfinite(apart) else None
    if not runtime.enabled():
        return row
    engine, count = runtime.engine(), len(inputs)
    fresh = lambda seed: [*case.inputs(seed), *case.weights]  # noqa: E731
    graph = lambda *arrays: list(ours(*arrays[:count]))  # noqa: E731
    try:
        program, _trace, _ir = record(engine, graph, fresh, name=case.kernel)
        row["replay"] = check(engine, program, graph, fresh, seeds=(7,)) or "same bits"
    except Exception as exc:  # noqa: BLE001 - so is a graph the engine cannot hold
        row["replay"] = _plain(exc)
    try:
        race = gpu_minima(library, ours, inputs, pinned=case.weights)
        row["library_us"], row["ours_us"] = (round(min(arm) / 1000, 1) for arm in (race.stock, race.candidate))
        row["launches"] = list(race.launches)
        if case.served is None:
            row["served"] = race.apart < 0
    except Exception as exc:  # noqa: BLE001
        row["untimed"] = _plain(exc)
    return row


def _child(order: dict) -> None:
    """Runs the parts and says each step on stdout before and after it, for :func:`check_mac`."""

    import mlx.core as mx
    from mtplx import profiles

    from . import runtime

    said = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # kernels print a line when they switch on
    profiles.apply_profile_env("turbo")  # the switches of a start: some pick between two forms of a kernel
    if ENGINE in order["without"]:
        os.environ[runtime.SWITCH_ENV] = "0"  # it took a process down: the kernels go on without it
    else:
        said.write(json.dumps({"part": ENGINE}) + "\n")
        runtime.available()  # before the first kernel: it learns their arguments while MLX compiles them
    mac, at = _mac(), 0
    for part, cases in PARTS.items():
        if part in order["without"]:
            continue
        said.write(json.dumps({"part": part}) + "\n")
        for item in cases(mac):
            at += 1
            if at <= order["after"]:
                continue
            if time.time() > order["until"]:
                return
            label, run_it = item if isinstance(item, tuple) else (f"{item.kernel}, {item.form}", lambda case=item: [_measure(case)])
            said.write(json.dumps({"begin": at, "label": label}) + "\n")
            try:
                rows = run_it()
            except Exception as exc:  # noqa: BLE001 - the next case still runs
                rows = [{"kernel": label, "form": "", "served": True, "result": "refused", "reason": _plain(exc)}]
            said.write(json.dumps({"rows": rows}) + "\n")
            del item, run_it
            mx.clear_cache()  # a Mac with 8 GB runs this too
        said.write(json.dumps({"finished": part}) + "\n")


def machine() -> dict:
    """What this Mac is: chip, cores, memory, macOS and graphics.  Nothing about the person."""

    import mlx.core as mx
    from mtplx import nax_detect
    from mtplx.hardware import detect_apple_silicon
    from mtplx.kernels.moe_persistent_m27 import gpu_core_count

    from .verdict_table import detect_os_build

    facts, info = detect_apple_silicon(), mx.device_info()
    macos, _, build = detect_os_build().partition("/")
    acting = [f"{name}={os.environ[name]}" for name in ("MLX_METAL_GPU_ARCH", "MTPLX_FORCE_GPU_FAMILY_FALLBACK") if os.environ.get(name)]
    return {
        "chip": facts["chip"], "cpu_cores": os.cpu_count(), "gpu_cores": gpu_core_count(), "memory_gb": round(facts["memory_gib"] or 0),
        "macos": macos, "build": build, "gpu": nax_detect.gpu_architecture(), "gpu_name": info.get("device_name"),
        "virtual_gpu": "paravirtual" in str(info.get("device_name")).lower(), "acting_as": acting,
    }  # fmt: skip


def check_mac(progress: Callable[[str], None] = lambda line: None) -> dict:
    """The whole check of this Mac, as one report.

    The parts run in another process.  A kernel that takes that process down
    is one failed row; the check goes on behind it.
    """

    import mlx.core as mx
    from mtplx import __version__, thermal_pressure

    began, until = time.monotonic(), time.time() + SECONDS
    reader = thermal_pressure.notify_thermal_pressure_reader()
    pressure = lambda: thermal_pressure.level_name(reader()) if reader else "unknown"  # noqa: E731
    mac = machine()
    report: dict[str, Any] = {
        "schema": 1, "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "machine": mac,
        "versions": {"mtplx": __version__, "mlx": mx.__version__, "python": platform.python_version()},
        "thermal_pressure": [pressure()], "checks": [], "kernels": [], "not_run": [],
        "engine": {"available": False, "unavailable": "its own test did not end", "cases": [], "passed": False},
    }  # fmt: skip
    progress(f"{mac['chip']}, {mac['memory_gb']} GB: this takes up to {math.ceil(SECONDS / 60)} minutes")
    order: dict[str, Any] = {"after": 0, "without": [], "until": until}
    with tempfile.TemporaryDirectory(prefix="mtplx-check-") as folder:
        stores = {"verdict_table": Path(folder, "kernel_verdicts.json"), "selfcheck_cache": Path(folder, "kernel_selfchecks.json")}
        # The defaults of this Mac, not the switches of the shell it was started from.
        env = {k: v for k, v in os.environ.items() if not k.startswith("MTPLX_") or k in _KEPT}
        env["MTPLX_VERDICT_TABLE_PATH"], env["MTPLX_KERNEL_SELFCHECK_CACHE_PATH"] = map(str, stores.values())
        env["MTPLX_KERNEL_PROOF_DIR"] = folder
        env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[2]), *filter(None, [env.get("PYTHONPATH")])])
        while order["after"] is not None:
            _follow(order, env, Path(folder, "said.txt"), report, progress)
        real = not mac["virtual_gpu"] and not mac["acting_as"]
        for name, path in stores.items():  # what another GPU than this Mac's own proved must not look like its own
            report[name] = json.loads(path.read_text()) if real and path.is_file() else {}
    report["thermal_pressure"].append(pressure())
    report["seconds"] = round(time.monotonic() - began, 1)
    report["passed"] = _passed(report)
    report["summary"] = summary(report)
    return report


#: What the other process runs.
CHILD = "import json, sys; from mtplx.engine import selftest; selftest._child(json.loads(sys.argv[1]))"
#: Switches that say what Mac this is, and which engine module to test.
_KEPT = {"MTPLX_FORCE_GPU_FAMILY_FALLBACK", "MTPLX_NATIVE_ENGINE_MODULE"}


def _follow(order: dict, env: dict, errors: Path, report: dict, progress: Callable[[str], None]) -> None:
    """One child from start to end.  Leaves in ``order`` where the next one goes on, or None when all is done."""

    command = [sys.executable, "-c", CHILD, json.dumps(order)]
    part, running, finished = None, None, set(order["without"])
    with errors.open("w") as stderr:
        child = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=stderr, text=True)
        hung = threading.Timer(max(1.0, order["until"] + GRACE - time.time()), child.kill)
        hung.start()
        for line in child.stdout:
            said = json.loads(line)
            if "part" in said:
                part, running = said["part"], None
            elif "begin" in said:
                running = said
            elif "rows" in said:
                for row in said["rows"]:
                    if "engine" in row:
                        report["engine"] = row["engine"]
                    else:
                        report["checks" if "check" in row else "kernels"].append(row)
                order["after"], running = running["begin"], None
            else:
                finished.add(said["finished"])
                progress(f"{said['finished']}: done")
        code = child.wait()
        hung.cancel()
    late = time.time() > order["until"]
    if code and not late:
        why = [line for line in errors.read_text(errors="replace").splitlines() if line.strip()][-1:]
        label = running["label"] if running else part or "the check itself"
        report["kernels"].append(
            {"kernel": label, "form": "", "served": True, "result": "crashed", "reason": _plain(why[0] if why else f"signal {-code}")}
        )
        progress(f"{label}: took its process down, going on behind it")
        if running:
            order["after"] = running["begin"]
        elif part:
            order["without"].append(part)
        if part:
            return
    # A kernel that was still running then is named: it may be slow here, or it may never end.
    report["not_run"] = [f"{running['label']} (stopped)"] if running else []
    report["not_run"] += [name for name in PARTS if name not in finished]
    order["after"] = None


def _wrong(row: dict) -> bool:
    return row["result"] not in ("same bits", "close")


def _stuck(row: dict) -> bool:
    return row.get("replay", "same bits") != "same bits"


def _passed(report: dict) -> bool:
    """Nothing this Mac serves is wrong.  A part there was no time for is said, not counted against it."""

    faults = [row for row in report["checks"] if row["fault"]]
    faults += [row for row in report["kernels"] if row["served"] and (_wrong(row) or _stuck(row))]
    return bool(report["engine"]["passed"] and report["checks"] and not faults)


#: The kernels in the words of the summary.  The report itself keeps their names in the code.
WORDS = {
    "one_read_rows": "products that read the weights once", "packed_products": "products on the tensor units",
    "one_read_group": "products of several chats", "qmm_m4": "4-bit products", "nemochonk_trunk": "Nano's products",
    "hc_verify_read": "stream reads", "gdn_rows": "recurrent layers", "qsa_rows_attend": "35B attention",
    "sdpa_gqa_packed": "27B and 4B attention", "moe_grouped_verify": "expert steps", "rotated_rows": "Bare-Speed experts, rotated once",
    "nemochonk_gdp": "Nano's recurrent layer", "nemochonk_dsa": "Nano's attention", "nemochonk_moe": "Nano's experts",
    "hc_prefill": "a prompt's stream reads", "gdn_gated_norm": "a prompt's gates", "gdn_prefill_prework": "a prompt's convolutions",
    "moe_prefill_combine": "a prompt's expert sums", "prefill_moe_tiles": "a prompt's experts",
    "prompt_attention": "a prompt's attention", "prompt_rows": "a prompt's products",
    "bonsai_rotation": "Bonsai's rotation", "bonsai_ternary_qmv": "Bonsai's products",
}  # fmt: skip


def summary(report: dict) -> list[str]:
    """The report in nine lines at most, for a person."""

    mac, checks, kernels, engine = report["machine"], report["checks"], report["kernels"], report["engine"]
    said = lambda row: WORDS.get(row.get("kernel"), row.get("kernel") or row.get("check"))  # noqa: E731
    names = lambda rows: ", ".join(dict.fromkeys(map(said, rows)))  # noqa: E731
    lines = [
        f"{mac['chip']}, {mac['gpu_cores']} graphics cores, {mac['memory_gb']} GB, macOS {mac['macos']} ({mac['build']}), "
        f"MTPLX {report['versions']['mtplx']}."
    ]
    if mac["virtual_gpu"] or mac["acting_as"]:
        other = "a virtual GPU" if mac["virtual_gpu"] else ", ".join(mac["acting_as"])
        lines.append(f"This is not the Mac's own graphics but {other}: the results count, the times do not.")
    if engine["available"]:
        good = sum(not case["problem"] for case in engine["cases"])
        lines.append(f"The compiled engine works: {good} of {len(engine['cases'])} test programs give the library's result, bit for bit.")
    else:
        lines.append(f"The compiled engine does not run here, so everything takes the slow way: {_plain(engine['unavailable'])}.")
    off = [row for row in checks if not row["on"]]
    lines.append(
        f"MTPLX proves its kernels when it starts: {len(checks) - len(off)} of {len(checks)} proofs hold here"
        + (f". Off, so a slower way serves: {names(off)}." if off else ".")
    )
    wrong = [row for row in kernels if _wrong(row)]
    exact, close = (sum(row["result"] == result for row in kernels) for result in ("same bits", "close"))
    lines.append(
        f"Kernels beside the library, at the sizes this Mac uses: {exact} of {len(kernels)} give the same bits, {close} differ by rounding only"
        + (f", {len(wrong)} ARE WRONG: {names(wrong)}." if wrong else ".")
    )
    if engine["available"]:
        stuck = [row for row in kernels if _stuck(row)]
        again = sum("replay" in row for row in kernels) - len(stuck)
        lines.append(f"The compiled engine repeats {again} of them bit for bit" + (f", but not {names(stuck)}." if stuck else "."))
    times: dict[str, list[float]] = {}
    for row in kernels:
        if row.get("library_us") and not _wrong(row):
            times.setdefault(said(row) + ("" if row["served"] else " (off here)"), []).append(row["ours_us"] / row["library_us"] - 1)
    if times:
        middle = sorted((sorted(shares)[len(shares) // 2], name) for name, shares in times.items())
        lines.append("Graphics time against the library: " + ", ".join(f"{name} {share:+.0%}" for share, name in middle) + ".")
    if report["not_run"]:
        lines.append(f"There was no time left for: {', '.join(report['not_run'])}.")
    lines.append(
        f"{'Nothing wrong' if report['passed'] else 'SOMETHING IS WRONG, see above'}. It took {report['seconds']:.0f} seconds, "
        f"heat {' to '.join(dict.fromkeys(report['thermal_pressure']))}."
    )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args(argv)
    report = run(verbose=not args.json)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    if not report["available"]:
        return 2
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
