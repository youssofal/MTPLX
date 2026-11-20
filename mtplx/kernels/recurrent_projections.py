"""Issue the four independent input products of a recurrent verify layer together.

Each threadgroup reads one original weight pack and writes directly into one
contiguous result. The model keeps its original weights for every other call.
"""

from collections import defaultdict
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, library_source, parallel_projections
from .expert_block.geometry import Product, Unfit, dense_product


NAMES = ("qkv", "z", "b", "a")
WIDTHS = launch_cuts.DECODE_WIDTHS
CUT = "recurrent_projections"
WIDE = "verify_recurrent_widths"


@dataclass(frozen=True)
class Binding:
    matrices: tuple
    shapes: tuple[Product, ...]
    dtype: mx.Dtype
    plans: dict
    counts: bool
    cut: str = CUT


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


def project(binding, x, *, layer=None, rows_per_stream=None):
    if not launch_cuts.requested(binding.cut):
        return None
    if layer is not None and any(getattr(layer, "in_proj_" + n, None) is not m for n, m in zip(NAMES, binding.matrices)):
        launch_cuts.declined(binding.cut, "a recurrent projection changed after its bit check")
        return None
    if len(x.shape) != 3 or x.shape[0] != 1 or x.shape[-1] != binding.shapes[0].inputs or x.dtype != binding.dtype:
        if binding.counts:
            launch_cuts.declined(binding.cut, "input shape or dtype")
        return None
    context = launch_cuts.call_context()
    if context is None:
        from mtplx.attention_context import current_attention_phase
        if binding.counts and current_attention_phase() != "prefill":
            launch_cuts.declined(binding.cut, "outside decode phases")
        return None
    rows = int(x.shape[1]) if rows_per_stream is None else rows_per_stream
    forms = binding.plans.get((rows, "compiled" if context == launch_cuts.COMPILED else "eager"))
    if forms is None:
        if binding.counts:
            launch_cuts.declined(binding.cut, f"unserved verify width {rows}")
        return None
    if binding.counts:
        launch_cuts.engaged(binding.cut)
    if binding.cut == WIDE:
        return parallel_projections.launch(binding.matrices, binding.shapes, forms, x, names=NAMES, kind="recurrent_verify_wide")
    if len(forms) == len(NAMES):
        return _launch(binding.matrices, binding.shapes, forms, x)
    if binding.counts:
        launch_cuts.declined(CUT, "four-product form unavailable, grouped the two gates")
    gates = _launch(binding.matrices[2:], binding.shapes[2:], forms, x)
    if rows_per_stream is not None and x.shape[1] != rows_per_stream:
        # The two library products can select a different reduction at the
        # combined width. Each member keeps the shape used in its solo call.
        chunks = mx.split(x, x.shape[1] // rows_per_stream, axis=1)
        qkv, z = (mx.concatenate([matrix(chunk) for chunk in chunks], axis=1) for matrix in binding.matrices[:2])
        return qkv, z, *gates
    return binding.matrices[0](x), binding.matrices[1](x), *gates


def project_layer(layer, x, *, rows_per_stream=None):
    rows = x.shape[1] if rows_per_stream is None else rows_per_stream
    wide = getattr(layer, "_mtplx_wide_recurrent_inputs", None) or {}
    for binding in (wide.get(rows), getattr(layer, "_mtplx_recurrent_inputs", None)):
        if binding is not None:
            values = project(binding, x, layer=layer, rows_per_stream=rows_per_stream)
            if values is not None:
                return values
    return None


def install_wide(layers, proofs):
    if not launch_cuts.serves(WIDE):
        return
    groups = defaultdict(list)
    for layer in layers:
        gdn = getattr(layer, "linear_attn", None)
        if gdn is None:
            continue
        matrices = tuple(getattr(gdn, "in_proj_" + n, None) for n in NAMES)
        if any(not isinstance(m, nn.QuantizedLinear) or type(m).__call__ is not nn.QuantizedLinear.__call__
               for m in matrices):
            launch_cuts.declined(WIDE, "recurrent projection class or missing matrix")
            continue
        try:
            shapes = tuple(dense_product(m, n) for m, n in zip(matrices, NAMES))
        except Unfit as exc:
            launch_cuts.declined(WIDE, str(exc))
            continue
        dtype = matrices[0].scales.dtype
        if dtype not in (mx.bfloat16, mx.float16) or any(
            m.scales.dtype != dtype or shape.inputs != shapes[0].inputs for m, shape in zip(matrices, shapes)
        ):
            launch_cuts.declined(WIDE, "recurrent projection width or element type")
            continue
        groups[shapes, dtype].append((gdn, matrices))
    for (shapes, dtype), group in groups.items():
        plans = {}
        wide_widths = tuple(n for n in launch_cuts.DECODE_WIDTHS if n >= 8)
        for rows in wide_widths:
            for context in ("eager", launch_cuts.COMPILED):
                forms, why = parallel_projections.select(group[0][1], group[-1][1], shapes, rows, context, proofs,
                                                         cut=WIDE, names=NAMES, kind="recurrent_verify_wide")
                if forms is None:
                    launch_cuts.declined(WIDE, f"install, {rows} rows, {context}: {why}")
                else:
                    plans[rows, context] = tuple(forms)
        for index, (gdn, matrices) in enumerate(group):
            bound = Binding(matrices, shapes, dtype, plans, index == 0, WIDE)
            gdn._mtplx_wide_recurrent_inputs = dict.fromkeys(wide_widths, bound)


launch_cuts.register(CUT, "A", "issue four recurrent input products together, or group their two proven gates",
                     lambda: library_source.products()[1])
launch_cuts.register(WIDE, "A", "four recurrent products at verify widths beyond the narrow projection lane",
                     lambda: library_source.products()[1],
                     replay_markers=("mtplx_expert_block_recurrent_verify_wide_",))
