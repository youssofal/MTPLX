"""Issue the four independent input products of a recurrent verify layer together.

Each threadgroup reads one original weight pack and writes directly into one
contiguous result. The model keeps its original weights for every other call.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn

from . import launch_cuts, library_source, parallel_projections
from .first_use import Mismatch
from .expert_block.geometry import Product, Unfit, dense_product, pack


NAMES = ("qkv", "z", "b", "a")
WIDTHS = range(1, 8)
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


def _launch(layers, shapes, forms, x):
    return parallel_projections.launch(layers, shapes, forms, x, names=NAMES, kind="recurrent_inputs")


def _prove(layers, shapes, rows, context):
    return parallel_projections.prove(layers, shapes, rows, context, names=NAMES, kind="recurrent_inputs")


def _check_group(layers, shapes, rows, context):
    first, why = _prove(modules(layers[0]), shapes, rows, context)
    if why or first is None:
        return None, why or "no proven arithmetic"
    if len(layers) > 1:
        last, why = _prove(modules(layers[-1]), shapes, rows, context)
        if why or last != first:
            return None, why or Mismatch("the last recurrent layer selected different arithmetic")
    return list(first), None


def _price_group(layer, shapes, rows, context, forms):
    """Measure whether this GPU fills a combined grid faster than four separate products."""
    from .first_use import gpu_minima

    matrices = modules(layer)
    x = mx.ones((1, rows, shapes[0].inputs), matrices[0].scales.dtype)

    def stock(v):
        return tuple(m(v) for m in matrices)

    def candidate(v):
        return _launch(matrices, shapes, tuple(forms), v)

    if context == "compiled":
        stock, candidate = mx.compile(stock), mx.compile(candidate)
    return gpu_minima(stock, candidate, [x], pinned=[w for matrix in matrices for w in pack(matrix)])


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
    for layer in recurrent:
        matrices = modules(layer)
        try:
            shapes = tuple(dense_product(m, name) for m, name in zip(matrices, NAMES))
        except Unfit as exc:
            return _decline(str(exc))
        if shapes[0].inputs != geometry.width or tuple(s.outputs for s in shapes) != outputs:
            return _decline("recurrent input sizes differ from the config")
        if any(m.scales.dtype != matrices[0].scales.dtype or s.inputs != shapes[0].inputs for m, s in zip(matrices, shapes)):
            return _decline("input products have different types or input widths")
        by_shape.setdefault((shapes, matrices[0].scales.dtype), []).append(layer)
    report = {"layers": 0, "served": [], "declined": {}}
    # On one die the same proven products replace four encodes with one.
    # Across two dies the combined grid can change utilization at a given width.
    from mtplx.nax_detect import dual_die_gpu
    price = dual_die_gpu()
    for (shapes, dtype), layers in by_shape.items():
        plans = {}
        for rows in WIDTHS:
            for context in ("eager", "compiled"):
                label = f"{rows} rows, {context}"
                key = [str(dtype), [asdict(shape) for shape in shapes], rows, context]
                race = (lambda selected: _price_group(layers[0], shapes, rows, context, selected)) if price else None
                forms, reason = proofs.decide(CUT, key, lambda: _check_group(layers, shapes, rows, context),
                                              race=race)
                if reason:
                    report["declined"][label] = reason
                    launch_cuts.declined(CUT, f"{label}: {reason}")
                else:
                    plans[rows, context] = tuple(forms)
                    report["served"].append(label)
        if plans:
            for index, layer in enumerate(layers):
                layer._mtplx_recurrent_inputs = Binding(modules(layer), shapes, dtype, plans, counts=index == 0)
            report["layers"] += len(layers)
    return report


def project(binding, x, *, layer=None):
    if not launch_cuts.requested(binding.cut):
        return None
    if layer is not None and any(getattr(layer, "in_proj_" + n, None) is not m for n, m in zip(NAMES, binding.matrices)):
        launch_cuts.declined(binding.cut, "recurrent projection replaced after its first-use check")
        return None
    if len(x.shape) != 3 or x.shape[0] != 1 or x.shape[-1] != binding.shapes[0].inputs or x.dtype != binding.dtype:
        if binding.counts:
            launch_cuts.declined(binding.cut, "input shape or dtype")
        return None
    context = launch_cuts.call_context()
    if context is None:
        if binding.counts:
            launch_cuts.declined(CUT, "outside decode phases")
        return None
    forms = binding.plans.get((int(x.shape[1]), "compiled" if context == launch_cuts.COMPILED else "eager"))
    if forms is None:
        if binding.counts:
            launch_cuts.declined(binding.cut, f"unserved verify width {x.shape[1]}")
        return None
    if binding.counts:
        launch_cuts.engaged(binding.cut)
    if binding.cut == WIDE:
        return parallel_projections.launch(binding.matrices, binding.shapes, forms, x, names=NAMES, kind="recurrent_verify_wide")
    return _launch(binding.matrices, binding.shapes, forms, x)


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
        wide_widths = tuple(n for n in launch_cuts.DECODE_WIDTHS if n not in WIDTHS)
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


launch_cuts.register(CUT, "A", "four recurrent input projections in one verify launch",
                     lambda: library_source.products()[1])
launch_cuts.register(WIDE, "A", "four recurrent products at verify widths beyond the narrow projection lane",
                     lambda: library_source.products()[1],
                     replay_markers=("mtplx_expert_block_recurrent_verify_wide_",))
