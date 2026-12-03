"""Issue the four independent input products of a recurrent verify layer together.

Each threadgroup reads one original weight pack and writes directly into one
contiguous result. The model keeps its original weights for every other call.
"""

from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, library_source, parallel_projections
from .expert_block import tables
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


def _launch(layers, shapes, forms, x, *, rows_per_stream=None):
    return parallel_projections.launch(layers, shapes, forms, x, names=NAMES[-len(shapes):],
                                       kind="recurrent_inputs", rows_per_stream=rows_per_stream)


def _prove(layers, shapes, rows, context):
    return parallel_projections.prove(layers, shapes, rows, context, names=NAMES[-len(shapes):], kind="recurrent_inputs")


def _select(group, shapes, rows, context, proofs, *, price=False):
    first = group[0][1][-len(shapes):]
    last = first if len(group) == 1 else group[-1][1][-len(shapes):]
    return parallel_projections.select(first, last, shapes, rows, context, proofs,
                                       cut=CUT, names=NAMES[-len(shapes):], kind="recurrent_inputs", price=price)


def install(model, geometry, proofs):
    """Bind the same four products at each verify width supported by the configuration."""
    text = getattr(model, "language_model", model)
    dense = getattr(geometry, "mlp_width", None) is not None
    layers = getattr(getattr(text, "model", text), "layers", ())
    recurrent = [getattr(layer, "linear_attn", None) for layer in layers if getattr(layer, "is_linear", False)]
    report = {"layers": 0, "served": [], "gate_pairs": [], "declined": {}}
    for gdn in recurrent:
        if gdn is not None:
            gdn._mtplx_recurrent_inputs = None
    if not launch_cuts.serves(CUT):
        return report
    if len(recurrent) != len(geometry.recurrent_layers):
        reason = "the recurrent layer count differs from the configuration"
        launch_cuts.declined(CUT, reason)
        report["declined"]["trunk"] = reason
        return report
    heads = geometry.recurrent
    expected = (heads.conv_width, heads.value_width, heads.value_heads, heads.value_heads)
    groups = defaultdict(list)
    for index, gdn in zip(geometry.recurrent_layers, recurrent):
        try:
            matrices = modules(gdn)
            if any(type(matrix) is not nn.QuantizedLinear for matrix in matrices):
                raise Unfit("a recurrent projection has a custom forward or packing")
            shapes = tuple(dense_product(matrix, name) for matrix, name in zip(matrices, NAMES))
            dtype = matrices[0].scales.dtype
            if tuple(s.outputs for s in shapes) != expected or any(s.inputs != geometry.width for s in shapes):
                raise Unfit("recurrent widths differ from the configuration")
            if dtype not in (mx.bfloat16, mx.float16) or any(m.scales.dtype != dtype for m in matrices):
                raise Unfit("recurrent projections do not share a supported activation type")
        except (AttributeError, Unfit) as exc:
            label = f"recurrent layer {index}"
            report["declined"][label] = str(exc)
            launch_cuts.declined(CUT, f"{label}: {exc}")
            continue
        groups[shapes, dtype].append((gdn, matrices))
    for (shapes, dtype), group in groups.items():
        plans = {}
        choose = partial(_select, price=True) if dense and dtype == mx.float16 else _select
        for rows in (launch_cuts.dense_widths() if dense else WIDTHS):
            for context in (tables.EAGER, tables.COMPILED):
                forms, reason = choose(group, shapes, rows, context, proofs)
                label = f"{rows} rows, {context}"
                if forms is not None:
                    plans[rows, context] = tuple(forms)
                    report["served"].append(label)
                    continue
                report["declined"][label] = reason
                launch_cuts.declined(CUT, f"{label}: {reason}")
                if dense:
                    continue  # The dense product rows qualified the four-product form.
                gates, why = _select(group, shapes[2:], rows, context, proofs)
                if gates is None:
                    report["declined"][f"{label}, gates"] = why
                    launch_cuts.declined(CUT, f"{label}, gates: {why}")
                else:
                    plans[rows, context] = tuple(gates)
                    report["gate_pairs"].append(label)
        if plans:
            for index, (gdn, matrices) in enumerate(group):
                gdn._mtplx_recurrent_inputs = Binding(matrices, shapes, dtype, plans, counts=index == 0)
            report["layers"] += len(group)
    return report


def project(binding, x, *, layer=None, rows_per_stream=None):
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
    rows = int(x.shape[1]) if rows_per_stream is None else rows_per_stream
    forms = binding.plans.get((rows, tables.COMPILED if context == launch_cuts.COMPILED else tables.EAGER))
    if forms is None:
        if binding.counts:
            launch_cuts.declined(CUT, f"unserved verify width {rows}")
        return None
    if binding.counts:
        launch_cuts.engaged(CUT)
    if len(forms) == len(NAMES):
        return _launch(binding.matrices, binding.shapes, forms, x, rows_per_stream=rows_per_stream)
    if binding.counts:
        launch_cuts.declined(CUT, "four-product form unavailable, grouped the two gates")
    gates = _launch(binding.matrices[2:], binding.shapes[2:], forms, x, rows_per_stream=rows_per_stream)
    if rows_per_stream is not None and x.shape[1] != rows_per_stream:
        # Keep each library product at its proved solo width when only the
        # two gates can share a dispatch.
        chunks = mx.split(x, x.shape[1] // rows_per_stream, axis=1)
        qkv, z = (mx.concatenate([matrix(chunk) for chunk in chunks], axis=1) for matrix in binding.matrices[:2])
        return qkv, z, *gates
    return binding.matrices[0](x), binding.matrices[1](x), *gates


def _bind(hybrid):
    from mtplx.backends.geometry import Geometry
    dense = getattr(hybrid.runtime, "dense_verify_default", False)
    try:
        geometry = Geometry.from_config(vars(hybrid.text.args) if dense else hybrid.config)
    except (KeyError, TypeError, ValueError) as exc:
        launch_cuts.declined(CUT, f"unreadable recurrent geometry: {exc}")
        return
    install(hybrid.model, geometry, hybrid.proofs)


launch_cuts.register(CUT, "A", "issue four recurrent input products together, or group their two proven gates",
                     lambda: library_source.products()[1], bind_hybrid=_bind,
                     replay_markers=("mtplx_expert_block_recurrent_inputs_",))
