"""Issue the four independent input products of a recurrent verify layer together.

Each threadgroup reads one original weight pack and writes directly into one
contiguous result. The model keeps its original weights for every other call.
"""

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx

from . import launch_cuts
from .first_use import Mismatch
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


def project(binding, x):
    if len(x.shape) != 3 or x.shape[0] != 1 or x.shape[-1] != binding.shapes[0].inputs or x.dtype != binding.dtype:
        if binding.counts:
            launch_cuts.declined(CUT, "input shape or dtype")
        return None
    context = launch_cuts.call_context()
    if context is None:
        if binding.counts:
            launch_cuts.declined(CUT, "outside decode phases")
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
