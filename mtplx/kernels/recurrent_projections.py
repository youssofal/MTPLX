"""Issue the four independent input products of a recurrent verify layer together.

Each threadgroup reads one original weight pack and writes directly into one
contiguous result. The model keeps its original weights for every other call.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx

from . import launch_cuts
from .expert_block import products, tables
from . import library_source
from .expert_block.geometry import Product, Unfit, dense_product, pack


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


@lru_cache(maxsize=None)
def _kernel(shapes: tuple[Product, ...], rows: int, forms: tuple[str, ...]):
    ends = tuple(accumulate(products.blocks(shape.outputs) for shape in shapes))
    body = [
        "const uint sg = simdgroup_index_in_threadgroup;",
        "const uint lane = thread_index_in_simdgroup;",
        "const uint block = threadgroup_position_in_grid.y;",
    ]
    inputs = ["x"]
    for name, product, end, begin, form in zip(NAMES, shapes, ends, (0, *ends), forms):
        buffers = tuple(name + suffix for suffix in ("_w", "_s", "_b"))
        inputs.extend(buffers)
        statement = products.every_row(form, product, name.upper(), buffers, "x", name, f"(block - {begin}u)", rows)
        body.append(f"if (block < {end}u) {{ {statement} return; }}")
    source = "\n".join(body)
    header = products.header({"ROWS": rows}, dict(zip((n.upper() for n in NAMES), shapes)))
    return mx.fast.metal_kernel(
        name=products.named("recurrent_inputs", header, source), input_names=inputs,
        output_names=list(NAMES), header=header, source=source,
    )


def _launch(layers, shapes, forms, x):
    rows = int(x.shape[1])
    groups = sum(products.blocks(shape.outputs) for shape in shapes)
    return tuple(_kernel(shapes, rows, forms)(
        inputs=[x, *(leaf for layer in layers for leaf in pack(layer))],
        template=[("T", x.dtype)], grid=(products.THREADS, groups, 1),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(1, rows, shape.outputs) for shape in shapes],
        output_dtypes=[x.dtype] * len(shapes),
    ))


def _prove(layers, shapes, rows, context):
    dtype = layers[0].scales.dtype
    width = shapes[0].inputs
    cases = [mx.random.normal((1, rows, width), key=mx.random.key(71 * rows)).astype(dtype)]
    for index, (layer, shape) in enumerate(zip(layers, shapes)):
        for sample in range(products.sharp_cases(rows)):
            sharp = products.sharp_rows(pack(layer), shape, dtype, rows, seed=163 * index + sample)
            if sharp is not None:
                cases.append(sharp.reshape(1, rows, width))
    expected = [tables.run(context, lambda x: tuple(layer(x) for layer in layers), x) for x in cases]

    def disagree(forms):
        ordered = tuple(forms[name] for name in NAMES)
        failed = set()
        for x, want in zip(cases, expected):
            got = tables.run(context, lambda v: _launch(layers, shapes, ordered, v), x)
            failed.update(name for name, old, new in zip(NAMES, want, got) if not products.same(old, new))
        return sorted(failed)

    chosen, reason = products.settle(dict(zip(NAMES, ((shape, rows) for shape in shapes))), disagree)
    return (tuple(chosen[name] for name in NAMES) if chosen else None), reason


def _check_group(layers, shapes, rows, context):
    first, reason = _prove(modules(layers[0]), shapes, rows, context)
    if reason or first is None:
        return None, reason or "no proven arithmetic"
    if len(layers) > 1:
        last, reason = _prove(modules(layers[-1]), shapes, rows, context)
        if reason or last != first:
            return None, reason or "the last recurrent layer selected different arithmetic"
    return first, None


def install(model, *, dense_geometry=None, proof_cache=None):
    from mlx import nn

    if not launch_cuts.serves(CUT):
        return {}
    text = getattr(model, "language_model", model)
    trunk = getattr(text, "model", text)
    recurrent = [layer.linear_attn for layer in getattr(trunk, "layers", ()) if getattr(layer, "is_linear", False)]
    count = 30 if dense_geometry is None else len(dense_geometry.recurrent_layers)
    if len(recurrent) != count:
        launch_cuts.declined(CUT, "recurrent layer count differs from the expected layout")
        return {"declined": "the model has a different recurrent layer count"}
    width, outputs = 2048, (8192, 4096, 32, 32)
    if dense_geometry is not None:
        rec = dense_geometry.recurrent
        width, outputs = dense_geometry.width, (rec.conv_width, rec.value_width, rec.value_heads, rec.value_heads)
    by_shape = {}
    report = {"layers": 0, "served": [], "declined": {}}
    widths = launch_cuts.dense_widths() if dense_geometry is not None else WIDTHS
    for index, layer in enumerate(recurrent):
        if dense_geometry is not None:
            object.__setattr__(layer, "_mtplx_recurrent_inputs", None)
        matrices = modules(layer)
        try:
            if dense_geometry is not None and any(type(m) is not nn.QuantizedLinear for m in matrices):
                raise Unfit("recurrent input is not a plain affine linear")
            shapes = tuple(dense_product(m, name) for m, name in zip(matrices, NAMES))
            if shapes[0].inputs != width or tuple(s.outputs for s in shapes) != outputs:
                raise Unfit("unsupported recurrent input sizes")
            if any(m.scales.dtype != matrices[0].scales.dtype or s.inputs != width for m, s in zip(matrices, shapes)):
                raise Unfit("input products have different types or input widths")
        except Unfit as exc:
            launch_cuts.declined(CUT, str(exc))
            if dense_geometry is None:
                return {"declined": str(exc)}
            report["declined"][f"recurrent layer {index}"] = str(exc)
            continue
        by_shape.setdefault((shapes, matrices[0].scales.dtype), []).append(layer)
    for (shapes, dtype), layers in by_shape.items():
        plans = {}
        for rows in widths:
            for context in ("eager", "compiled"):
                label = f"{rows} rows, {context}"
                if proof_cache is None:
                    first, reason = _check_group(layers, shapes, rows, context)
                else:
                    key = [str(dtype), [asdict(shape) for shape in shapes], rows, context]
                    first, reason = proof_cache.decide(CUT, key, lambda: _check_group(layers, shapes, rows, context))
                if reason:
                    report["declined"][label] = reason
                    launch_cuts.declined(CUT, f"{label}: {reason}")
                else:
                    plans[rows, context] = tuple(first)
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
