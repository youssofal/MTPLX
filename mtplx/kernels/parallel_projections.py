"""Run independent affine projections from their original packs in one launch."""

from dataclasses import astuple
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx

from . import launch_cuts
from .expert_block import products, tables
from .expert_block.geometry import Product, pack
from .first_use import gpu_minima


@lru_cache(maxsize=None)
def _kernel(shapes: tuple[Product, ...], rows: int, forms: tuple[str, ...], names, kind):
    ends = tuple(accumulate(products.blocks(shape.outputs) for shape in shapes))
    body = [
        "const uint sg = simdgroup_index_in_threadgroup;",
        "const uint lane = thread_index_in_simdgroup;",
        "const uint block = threadgroup_position_in_grid.y;",
    ]
    inputs = ["x"]
    for name, product, end, begin, form in zip(names, shapes, ends, (0, *ends), forms):
        buffers = tuple(name + suffix for suffix in ("_w", "_s", "_b"))
        inputs.extend(buffers)
        statement = products.every_row(form, product, name.upper(), buffers, "x", name, f"(block - {begin}u)", rows)
        body.append(f"if (block < {end}u) {{ {statement} return; }}")
    source = "\n".join(body)
    header = products.header({"ROWS": rows}, dict(zip((n.upper() for n in names), shapes)))
    return mx.fast.metal_kernel(
        name=products.named(kind, header, source), input_names=inputs,
        output_names=list(names), header=header, source=source,
    )


def launch(layers, shapes, forms, x, *, names, kind):
    rows = int(x.shape[1])
    groups = sum(products.blocks(shape.outputs) for shape in shapes)
    return tuple(_kernel(shapes, rows, forms, names, kind)(
        inputs=[x, *(leaf for layer in layers for leaf in pack(layer))],
        template=[("T", x.dtype)], grid=(products.THREADS, groups, 1),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(1, rows, shape.outputs) for shape in shapes],
        output_dtypes=[x.dtype] * len(shapes),
    ))


def prove(layers, shapes, rows, context, *, names, kind):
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
        ordered = tuple(forms[name] for name in names)
        failed = set()
        for x, want in zip(cases, expected):
            got = tables.run(context, lambda v: launch(layers, shapes, ordered, v, names=names, kind=kind), x)
            failed.update(name for name, old, new in zip(names, want, got) if not products.same(old, new))
        return sorted(failed)

    chosen, reason = products.settle(dict(zip(names, ((shape, rows) for shape in shapes))), disagree)
    return (tuple(chosen[name] for name in names) if chosen else None), reason


def select(first, last, shapes, rows, context, proofs, *, cut, names, kind):
    options = {"names": names, "kind": kind}
    shape_key = [str(first[0].scales.dtype), *(astuple(s) for s in shapes), rows, context]

    def check():
        forms, why = prove(first, shapes, rows, context, **options)
        if forms is not None and last is not first:
            other, why = prove(last, shapes, rows, context, **options)
            if other != forms:
                return None, why or "the first and last layers select different projection arithmetic"
        return forms, why

    def race(forms):
        def stock(x):
            return tuple(m(x) for m in first)

        def grouped(x):
            return launch(first, shapes, tuple(forms), x, **options)

        if context == launch_cuts.COMPILED:
            stock, grouped = mx.compile(stock), mx.compile(grouped)
        x = mx.random.normal((1, rows, shapes[0].inputs), key=mx.random.key(141 + rows)).astype(first[0].scales.dtype)
        return gpu_minima(stock, grouped, [x], pinned=[leaf for m in first for leaf in pack(m)])

    return proofs.decide(cut, shape_key, check, race=race)
