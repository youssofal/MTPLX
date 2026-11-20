"""Issue the four independent input products of a recurrent verify layer together.

Each threadgroup reads one original weight pack and writes directly into one
contiguous result. The model keeps its original weights for every other call.
"""

from dataclasses import dataclass

import mlx.core as mx

from . import launch_cuts, library_source, parallel_projections
from .expert_block.geometry import Product, Unfit, dense_product


NAMES = ("qkv", "z", "b", "a")
WIDTHS = range(1, 8)
CUT = "recurrent_projections"


@dataclass(frozen=True)
class Binding:
    matrices: tuple
    shapes: tuple[Product, ...]
    dtype: mx.Dtype
    plans: dict
    counts: bool


def modules(layer):
    return tuple(getattr(layer, "in_proj_" + name) for name in NAMES)


def _launch(layers, shapes, forms, x):
    return parallel_projections.launch(layers, shapes, forms, x, names=NAMES, kind="recurrent_inputs")


def _prove(layers, shapes, rows, context):
    return parallel_projections.prove(layers, shapes, rows, context, names=NAMES, kind="recurrent_inputs")


def install(model):
    if not launch_cuts.serves(CUT):
        return {}
    text = getattr(model, "language_model", model)
    trunk = getattr(text, "model", text)
    recurrent = [layer.linear_attn for layer in getattr(trunk, "layers", ()) if getattr(layer, "is_linear", False)]
    if len(recurrent) != 30:
        return {"declined": "the model has a different recurrent layer count"}
    by_shape = {}
    for layer in recurrent:
        matrices = modules(layer)
        try:
            shapes = tuple(dense_product(m, name) for m, name in zip(matrices, NAMES))
        except Unfit as exc:
            return {"declined": str(exc)}
        if shapes[0].inputs != 2048 or tuple(s.outputs for s in shapes) != (8192, 4096, 32, 32):
            return {"declined": "unsupported recurrent input sizes"}
        if any(m.scales.dtype != matrices[0].scales.dtype or s.inputs != shapes[0].inputs for m, s in zip(matrices, shapes)):
            return {"declined": "input products have different types or input widths"}
        by_shape.setdefault((shapes, matrices[0].scales.dtype), []).append(layer)
    report = {"layers": 0, "served": [], "declined": {}}
    for (shapes, dtype), layers in by_shape.items():
        plans = {}
        for rows in WIDTHS:
            for context in ("eager", "compiled"):
                label = f"{rows} rows, {context}"
                first, reason = _prove(modules(layers[0]), shapes, rows, context)
                if first is not None:
                    last, reason = _prove(modules(layers[-1]), shapes, rows, context)
                    if last != first:
                        reason = reason or "the last recurrent layer selected different arithmetic"
                if reason:
                    report["declined"][label] = reason
                else:
                    plans[rows, context] = first
                    report["served"].append(label)
        if plans:
            for index, layer in enumerate(layers):
                layer._mtplx_recurrent_inputs = Binding(modules(layer), shapes, dtype, plans, counts=index == 0)
            report["layers"] += len(layers)
    return report


def project(binding, x):
    if len(x.shape) != 3 or x.shape[0] != 1 or x.dtype != binding.dtype:
        if binding.counts:
            launch_cuts.declined(CUT, "input shape or dtype")
        return None
    context = launch_cuts.call_context()
    if context is None:
        return None
    forms = binding.plans.get((int(x.shape[1]), "compiled" if context == launch_cuts.COMPILED else "eager"))
    if forms is None:
        if binding.counts:
            launch_cuts.declined(CUT, f"unserved verify width {x.shape[1]}")
        return None
    if binding.counts:
        launch_cuts.engaged(CUT)
    return _launch(binding.matrices, binding.shapes, forms, x)


launch_cuts.register(CUT, "A", "four recurrent input projections in one verify launch",
                     lambda: library_source.products()[1])
