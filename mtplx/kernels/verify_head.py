"""Compute the verify vocabulary rows and independent attention positions together."""

from dataclasses import astuple
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, parallel_projections
from .expert_block import products
from .expert_block.geometry import Unfit, dense_product, pack
from .first_use import gpu_minima

CUT = "verify_head_offsets"


@lru_cache(maxsize=None)
def _kernel(shape, form, rows, count):
    source_positions = [f"pos_{i}" for i in range(count)]
    next_positions = [f"next_{i}" for i in range(count)]
    stores = "\n".join(f"{out}[0] = as_type<int>(as_type<uint>({src}[0]) + uint(EB_ROWS));"
                       for src, out in zip(source_positions, next_positions))
    header = products.header({"ROWS": rows}, {"HEAD": shape})
    arithmetic = products.every_row(form, shape, "HEAD", ("w", "s", "b"), "x", "logits", "block", rows)
    source = f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint block = threadgroup_position_in_grid.y;
        if (block == 0 && sg == 0 && lane == 0) {{ {stores} }}
        {arithmetic}
    """
    return mx.fast.metal_kernel(name=products.named("verify_head_offsets", header, source),
                                input_names=["x", "w", "s", "b", *source_positions],
                                output_names=["logits", *next_positions], header=header, source=source)


def launch(module, shape, form, x, positions, *, rows_per_stream=None):
    if rows_per_stream is not None and not positions:
        return parallel_projections.launch((module,), (shape,), (form,), x, names=("logits",),
                                           kind=CUT, rows_per_stream=rows_per_stream)
    rows, count = x.shape[1], len(positions)
    return tuple(_kernel(shape, form, rows, count)(
        inputs=[x, *pack(module), *(p.reshape(1) for p in positions)], template=[("T", x.dtype)],
        grid=(products.THREADS, products.blocks(shape.outputs), 1), threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(1, rows, shape.outputs), *[()] * count],
        output_dtypes=[x.dtype, *[mx.int32] * count],
    ))


def install(text, attentions, proofs):
    if not launch_cuts.serves(CUT):
        return
    head = getattr(text, "lm_head", None)
    count = len(attentions)
    if (not count or getattr(getattr(text, "args", None), "tie_word_embeddings", False) or not isinstance(head, nn.QuantizedLinear)
            or type(head).__call__ is not nn.QuantizedLinear.__call__ or head.scales.dtype not in (mx.bfloat16, mx.float16)):
        launch_cuts.declined(CUT, "verify head packing, sharing or element type")
        return
    try:
        shape = dense_product(head, "verify head")
    except Unfit as exc:
        launch_cuts.declined(CUT, str(exc))
        return

    def settle(rows):
        def operands():
            x = mx.random.normal((1, rows, shape.inputs), key=mx.random.key(8571 + rows)).astype(head.scales.dtype)
            return [x, *(mx.array(19 * at + 817, mx.int32) for at in range(count))]

        def stock(x, *positions):
            return (head(x), *(p + rows for p in positions))

        def candidate(form):
            return mx.compile(lambda x, *p: launch(head, shape, form, x, p))

        def prove():
            forms, why = parallel_projections.prove((head,), (shape,), rows, launch_cuts.COMPILED,
                                                     names=("logits",), kind="verify_head_probe")
            if forms is None:
                return None, why
            args = operands()
            old, new = mx.compile(stock)(*args), candidate(forms[0])(*args)
            if not all(launch_cuts.bits_equal(a, b) for a, b in zip(old, new, strict=True)):
                return None, "verify logits or attention offsets differ"
            return forms[0], None

        def race(form):
            return gpu_minima(mx.compile(stock), candidate(form), operands(), pinned=pack(head))

        return proofs.decide(CUT, [str(head.scales.dtype), astuple(shape), rows, count], prove, race=race)

    plans = {}
    for rows in launch_cuts.DECODE_WIDTHS:
        form, why = settle(rows)
        if form is None:
            launch_cuts.declined(CUT, f"install, {rows} rows: {why}")
        else:
            plans[rows] = form
    text._mtplx_verify_head_offsets = (head, shape, plans, count)


def origins(text, cache, rows):
    binding = getattr(text, "_mtplx_verify_head_offsets", None)
    if binding is None or not launch_cuts.requested(CUT) or launch_cuts.call_context() != launch_cuts.COMPILED:
        return None
    from mtplx.graphbank import TensorOffsetKVCache

    head, shape, plans, count = binding
    if head is not text.lm_head or rows not in plans:
        launch_cuts.declined(CUT, f"{rows} rows or current vocabulary projection did not pass first use")
        return None
    entries = [(entry, entry.offset) for entry in cache if type(entry) is TensorOffsetKVCache]
    if len(entries) != count or any(old.dtype != mx.int32 or old.shape != () for _, old in entries):
        launch_cuts.declined(CUT, "verify tensor-offset cache layout")
        return None
    return head, shape, plans[rows], entries


def output(bound, normalized):
    if bound is None:
        return None
    head, shape, form, entries = bound
    rows = normalized.shape[1]
    if normalized.dtype != head.scales.dtype or normalized.shape != (1, rows, shape.inputs):
        launch_cuts.declined(CUT, "verify head input layout")
        return None
    # The original cache update records its preceding offset and the rows it
    # overwrote. Only replace an add that those existing rollback leaves confirm.
    for entry, old in entries:
        preceding, keys, values = entry.rollback_state
        if preceding is not old or keys is None or values is None or keys.shape[2] != rows or values.shape[2] != rows:
            launch_cuts.declined(CUT, "attention layer did not advance this verify window once")
            return None
    logits, *after = launch(head, shape, form, normalized, [old for _, old in entries])
    for (entry, _), position in zip(entries, after, strict=True):
        entry.offset = position
    launch_cuts.engaged(CUT)
    return logits


launch_cuts.register(CUT, "A", "project verify vocabulary rows and advance each full-attention position in the same launch",
                     lambda: None if mx.metal.is_available() else "no Metal device",
                     bind_hybrid=lambda h: install(h.text, h.attentions, h.proofs),
                     replay_markers=("mtplx_expert_block_verify_head_offsets_",))
