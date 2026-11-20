"""Issue the four independent input products of a recurrent verify layer together.

Each threadgroup reads one original weight pack and writes directly into one
contiguous result. The model keeps its original weights for every other call.
"""

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, parallel_projections
from . import library_source
from .expert_block.geometry import Product, Unfit, dense_product


NAMES = ("qkv", "z", "b", "a")
WIDTHS = launch_cuts.DECODE_WIDTHS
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


def _launch(matrices, shapes, forms, x):
    return parallel_projections.launch(matrices, shapes, forms, x, names=NAMES[-len(shapes):], kind="recurrent_inputs")


def _prove(matrices, shapes, rows, context):
    return parallel_projections.prove(matrices, shapes, rows, context, names=NAMES[-len(shapes):], kind="recurrent_inputs")


def _select(layers, shapes, rows, context, proofs):
    # A partial group contains the two gates, the tail of the same original matrices.
    first = modules(layers[0])[-len(shapes):]
    last = first if len(layers) == 1 else modules(layers[-1])[-len(shapes):]
    return parallel_projections.select(first, last, shapes, rows, context, proofs,
                                       cut=CUT, names=NAMES[-len(shapes):], kind="recurrent_inputs")


def _decline(reason):
    launch_cuts.declined(CUT, reason)
    return {"declined": reason}


def install(model, geometry, proofs):
    if not launch_cuts.serves(CUT):
        return _decline(launch_cuts.report()[CUT]["off_reason"] or "switch off or GPU unavailable")
    text = getattr(model, "language_model", model)
    trunk = getattr(text, "model", text)
    recurrent = [layer.linear_attn for layer in getattr(trunk, "layers", ()) if getattr(layer, "is_linear", False)]
    if len(recurrent) != len(geometry.recurrent_layers):
        return _decline("the recurrent layer count differs from the config")
    heads = geometry.recurrent
    outputs = (heads.conv_width, heads.value_width, heads.value_heads, heads.value_heads)
    by_shape = {}
    report = {"layers": 0, "served": [], "gate_pairs": [], "declined": {}}
    for index, layer in enumerate(recurrent):
        layer._mtplx_recurrent_inputs = None  # A fresh install must supersede even a now-ineligible binding.
        try:
            matrices = modules(layer)
            if any(type(m) is not nn.QuantizedLinear for m in matrices):
                raise Unfit("a recurrent projection has a custom forward or layout")
            shapes = tuple(dense_product(m, name) for m, name in zip(matrices, NAMES))
            dtype = matrices[0].scales.dtype
            if any(s.inputs != geometry.width for s in shapes) or tuple(s.outputs for s in shapes) != outputs:
                raise Unfit("recurrent input sizes differ from the config")
            if dtype not in (mx.float16, mx.bfloat16) or any(m.scales.dtype != dtype for m in matrices):
                raise Unfit("recurrent projections do not share a supported activation type")
        except (AttributeError, Unfit) as exc:
            label = f"recurrent layer {index}"
            report["declined"][label] = str(exc)
            launch_cuts.declined(CUT, f"{label}: {exc}")
            continue
        by_shape.setdefault((shapes, dtype), []).append(layer)
    # A full group saves three encodes. A proved gate pair saves one.
    for (shapes, dtype), layers in by_shape.items():
        plans = {}
        for rows in WIDTHS:
            for context in ("eager", "compiled"):
                label = f"{rows} rows, {context}"
                forms, reason = _select(layers, shapes, rows, context, proofs)
                if reason is None:
                    plans[rows, context] = tuple(forms)
                    report["served"].append(label)
                    continue
                report["declined"][label] = reason
                launch_cuts.declined(CUT, f"{label}: {reason}")
                # A tiled parent may produce different large products while
                # both small gates still use the proven row arithmetic.
                gates, gate_reason = _select(layers, shapes[2:], rows, context, proofs)
                if gates is not None:
                    plans[rows, context] = tuple(gates)
                    report["gate_pairs"].append(label)
                else:
                    report["declined"][f"{label}, gates"] = gate_reason
                    launch_cuts.declined(CUT, f"{label}, gates: {gate_reason}")
        if plans:
            for index, layer in enumerate(layers):
                layer._mtplx_recurrent_inputs = Binding(modules(layer), shapes, dtype, plans, counts=index == 0)
            report["layers"] += len(layers)
    return report


def project(binding, x, *, layer=None):
    if not launch_cuts.requested(CUT):
        return None
    if layer is not None and any(getattr(layer, "in_proj_" + n, None) is not m for n, m in zip(NAMES, binding.matrices)):
        launch_cuts.declined(CUT, "a recurrent projection changed after its bit check")
        return None
    if len(x.shape) != 3 or x.shape[0] != 1 or x.shape[-1] != binding.shapes[0].inputs or x.dtype != binding.dtype:
        if binding.counts:
            launch_cuts.declined(CUT, "input shape or dtype")
        return None
    context = launch_cuts.call_context()
    if context is None:
        from mtplx.attention_context import current_attention_phase
        if binding.counts and current_attention_phase() != "prefill":
            launch_cuts.declined(CUT, "outside decode phases")
        return None
    forms = binding.plans.get((int(x.shape[1]), "compiled" if context == launch_cuts.COMPILED else "eager"))
    if forms is None:
        if binding.counts:
            launch_cuts.declined(CUT, f"unserved verify width {x.shape[1]}")
        return None
    if binding.counts:
        launch_cuts.engaged(CUT)
    if len(forms) == len(NAMES):
        return _launch(binding.matrices, binding.shapes, forms, x)
    if binding.counts:
        launch_cuts.declined(CUT, "four-product form unavailable, grouped the two gates")
    gates = _launch(binding.matrices[2:], binding.shapes[2:], forms, x)
    return binding.matrices[0](x), binding.matrices[1](x), *gates


launch_cuts.register(CUT, "A", "issue four recurrent input products together, or group their two proven gates",
                     lambda: library_source.products()[1])
