"""Run independent affine projections from their original packs in one launch."""

from dataclasses import astuple
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx

from .expert_block import products, tables
from .expert_block.geometry import Product, pack


@lru_cache(maxsize=None)
def _kernel(shapes: tuple[Product, ...], rows: int, forms: tuple[str, ...], names, kind, member_grid=False):
    ends = tuple(accumulate(products.blocks(shape.outputs) for shape in shapes))
    body = [
        "const uint sg = simdgroup_index_in_threadgroup;",
        "const uint lane = thread_index_in_simdgroup;",
        "const uint block = threadgroup_position_in_grid.y;",
    ]
    if member_grid:
        # Each grid plane runs the exact solo-width tile on one member's
        # rows. All planes bind the same original matrix packs.
        body.extend((
            "const uint first_row = threadgroup_position_in_grid.z * uint(EB_ROWS);",
            f"x += first_row * uint(EB_{names[0].upper()}_IN);",
        ))
        body.extend(f"{name} += first_row * uint(EB_{name.upper()}_OUT);" for name in names)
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


def launch(layers, shapes, forms, x, *, names, kind, rows_per_stream=None):
    rows = int(x.shape[1])
    tile = rows if rows_per_stream is None else int(rows_per_stream)
    if tile < 1 or rows % tile:
        raise ValueError("projection rows must comprise whole member tiles")
    streams = rows // tile
    groups = sum(products.blocks(shape.outputs) for shape in shapes)
    return tuple(_kernel(shapes, tile, forms, names, kind, streams > 1)(
        inputs=[x, *(leaf for layer in layers for leaf in pack(layer))],
        template=[("T", x.dtype)], grid=(products.THREADS, groups, streams),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(1, rows, shape.outputs) for shape in shapes],
        output_dtypes=[x.dtype] * len(shapes),
    ))


def prove(layers, shapes, rows, context, *, names, kind, last=None):
    """Find one arithmetic form per selected matrix that matches both endpoint layers."""
    width = shapes[0].inputs
    ordinary = mx.random.normal((1, rows, width), key=mx.random.key(71 * rows)).astype(layers[0].scales.dtype)
    cases = []
    endpoints = (layers,) if last is None or last is layers else (layers, last)
    for endpoint in endpoints:
        inputs = [ordinary]
        for index, (layer, shape) in enumerate(zip(endpoint, shapes)):
            for sample in range(products.sharp_cases(rows)):
                sharp = products.sharp_rows(pack(layer), shape, layer.scales.dtype, rows, seed=163 * index + sample)
                if sharp is not None:
                    inputs.append(sharp.reshape(1, rows, width))
        for x in inputs:
            expected = tables.run(context, lambda v: tuple(layer(v) for layer in endpoint), x)
            cases.append((endpoint, x, expected))

    def disagree(forms):
        ordered = tuple(forms[name] for name in names)
        failed = set()
        for endpoint, x, want in cases:
            got = tables.run(context, lambda v: launch(endpoint, shapes, ordered, v, names=names, kind=kind), x)
            failed.update(name for name, old, new in zip(names, want, got) if not products.same(old, new))
        return sorted(failed)

    chosen, reason = products.settle(dict(zip(names, ((shape, rows) for shape in shapes))), disagree)
    return (tuple(chosen[name] for name in names) if chosen else None), reason


def select(first, last, shapes, rows, context, proofs, *, cut, names, kind, price=False):
    """Check both endpoint layers. Optionally price the join against their original products."""
    key = [kind, list(names), str(first[0].scales.dtype), *(astuple(s) for s in shapes), rows, context]

    def race(forms):
        from .first_use import gpu_minima

        x = mx.random.normal((1, rows, shapes[0].inputs), key=mx.random.key(71 * rows)).astype(first[0].scales.dtype)

        def stock(x):
            return tuple(layer(x) for layer in first)

        def joined(x):
            return launch(first, shapes, forms, x, names=names, kind=kind)

        if context == tables.COMPILED:
            stock, joined = mx.compile(stock), mx.compile(joined)
        return gpu_minima(stock, joined, [x], pinned=[leaf for layer in first for leaf in pack(layer)])

    forms, why = proofs.decide(cut, key, lambda: prove(first, shapes, rows, context, names=names, kind=kind, last=last),
                               race=race if price else None)
    # A proof result is kept as JSON; the kernel cache keys on the forms as a tuple.
    return (tuple(forms) if forms is not None else None), why
