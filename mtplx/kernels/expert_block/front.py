"""K1, the block's front: everything that reads only the block's input rows.

The stock block starts with four dense products on the same rows (the router,
the shared expert's gate, and the shared expert's gate and up projections) and
the shared expert's activation: five launches.  This kernel is one.  Its
threadgroups are split by index: the first ones own eight router rows each,
the next ones eight rows of the shared gate projection and the same eight of
the up projection, and the last one the single row of the shared gate.  Each
product is the library's own template (``products``), reading its own pack:
nothing is concatenated at load.

After the products the first lane of each simdgroup of a pair threadgroup
applies the activation to the four rows it stored, from the table.

Outputs: router logits ``[rows, experts]``, the shared gate's logit
``[rows]``, the shared expert's activated rows ``[rows, shared_inter]``, and
the two raw projections (read by the proof, unused by the block).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import Geometry, pack

#: The products of this kernel, by the name ``settle`` reports them under.
NAMES = ("router", "shared_gate", "shared_in", "shared_up")


def _sized(g: Geometry) -> dict[str, Any]:
    return {"ROUTER": g.router, "GATE": g.shared_gate, "SIN": g.shared_in, "SUP": g.shared_up}


def _source(g: Geometry, rows: int, forms: tuple[str, ...], multiple_streams: bool = False) -> str:
    router, gate, shared_in, shared_up = forms
    # Each z slice executes the exact solo-width tile. Large cohorts do not
    # turn the wide template's per-vector register array into a whole batch.
    prefix = """
    const size_t base = threadgroup_position_in_grid.z * size_t(EB_ROWS);
    x += base * EB_ROUTER_IN;
    logits += base * EB_ROUTER_OUT;
    shared_logit += base;
    shared_h += base * EB_SIN_OUT;
    in_raw += base * EB_SIN_OUT;
    up_raw += base * EB_SUP_OUT;
    """ if multiple_streams else ""
    return prefix + f"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const bool pairs = block >= uint(EB_ROUTER_BLOCKS) && block < uint(EB_ROUTER_BLOCKS + EB_PAIR_BLOCKS);
    const uint pair = block - uint(EB_ROUTER_BLOCKS);
    if (block < uint(EB_ROUTER_BLOCKS)) {{
        {products.every_row(router, g.router, "ROUTER", ("router_w", "router_s", "router_b"), "x", "logits", "block", rows)}
    }} else if (pairs) {{
        {products.every_row(shared_in, g.shared_in, "SIN", ("in_w", "in_s", "in_b"), "x", "in_raw", "pair", rows)}
        {products.every_row(shared_up, g.shared_up, "SUP", ("up_w", "up_s", "up_b"), "x", "up_raw", "pair", rows)}
    }} else {{
        {products.every_row(gate, g.shared_gate, "GATE", ("gate_w", "gate_s", "gate_b"), "x", "shared_logit", "0u", rows)}
    }}
    // The raw rows are in device memory; whichever lanes stored them, the
    // first lane of a simdgroup activates the four it owns.
    threadgroup_barrier(mem_flags::mem_device);
    if (pairs && lane == 0u) {{
        for (uint j = 0; j < 4u; ++j) {{
            const uint n = pair * 8u + sg * 4u + j;
            if (n >= uint(EB_SIN_OUT)) {{
                continue;
            }}
            for (uint v = 0; v < uint(EB_ROWS); ++v) {{
                const uint at = v * uint(EB_SIN_OUT) + n;
                const float silu = float(activation[as_type<ushort>(in_raw[at])]);
                shared_h[at] = T(silu * float(up_raw[at]));
            }}
        }}
    }}
"""


@lru_cache(maxsize=None)
def _kernel(g: Geometry, rows: int, forms: tuple[str, ...], multiple_streams: bool = False):
    header = products.header(
        {
            "ROWS": rows,
            "ROUTER_BLOCKS": products.blocks(g.experts),
            "PAIR_BLOCKS": products.blocks(g.shared_inter),
        },
        _sized(g),
    )
    source = _source(g, rows, forms, multiple_streams)
    return mx.fast.metal_kernel(
        name=products.named(f"front_r{rows}", header, source),
        input_names=[
            "x",
            "router_w", "router_s", "router_b",
            "gate_w", "gate_s", "gate_b",
            "in_w", "in_s", "in_b",
            "up_w", "up_s", "up_b",
            "activation",
        ],
        output_names=["logits", "shared_logit", "shared_h", "in_raw", "up_raw"],
        header=header,
        source=source,
    )


def launch(block: Any, g: Geometry, forms: dict[str, str], x: mx.array, *, rows_per_stream: int | None = None):
    """``(logits, shared_logit, shared_h, in_raw, up_raw)`` of ``x`` ``[rows, hidden]`` in one launch."""

    rows = int(x.shape[0])
    tile = rows if rows_per_stream is None else rows_per_stream
    if tile < 1 or rows % tile:
        raise ValueError("the expert front requires complete member rows")
    streams = rows // tile
    shared = block.shared_expert
    count = products.blocks(g.experts) + products.blocks(g.shared_inter) + 1
    return _kernel(g, tile, tuple(forms[name] for name in NAMES), streams > 1)(
        inputs=[
            x,
            *pack(block.gate),
            *pack(block.shared_expert_gate),
            *pack(shared.gate_proj),
            *pack(shared.up_proj),
            tables.activation(g.dtype),
        ],
        template=[("T", g.dtype)],
        grid=(products.THREADS, count, streams),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(rows, g.experts), (rows,), (rows, g.shared_inter), (rows, g.shared_inter), (rows, g.shared_inter)],
        output_dtypes=[g.dtype] * 5,
    )


def library(block: Any, g: Geometry, x: mx.array):
    """The same five arrays by the library's own launches, as the stock block runs them."""

    from mlx_lm.models.activations import swiglu

    rows = int(x.shape[0])
    x3 = x.reshape(1, rows, g.hidden)
    shared = block.shared_expert
    in_raw, up_raw = shared.gate_proj(x3), shared.up_proj(x3)
    return (
        block.gate(x3).reshape(rows, g.experts),
        block.shared_expert_gate(x3).reshape(rows),
        swiglu(in_raw, up_raw).reshape(rows, g.shared_inter),
        in_raw.reshape(rows, g.shared_inter),
        up_raw.reshape(rows, g.shared_inter),
    )


def prove(block: Any, g: Geometry, rows: int, context: str, seed: int) -> tuple[Optional[dict[str, str]], Optional[str]]:
    """The forms under which this kernel gives the library's bits on ``block``, or why not."""

    keys = mx.random.split(mx.random.key(seed), 2)
    cases = [(mx.random.normal((rows, g.hidden), key=key) * scale).astype(g.dtype) for key, scale in zip(keys, (2.0, 30.0))]
    # Sharp rows for each of the four products (see ``products.sharp``): random rows alone cannot tell a
    # product run in a form that sums in another order.
    shared = block.shared_expert
    packs = (
        (g.router, block.gate),
        (g.shared_gate, block.shared_expert_gate),
        (g.shared_in, shared.gate_proj),
        (g.shared_up, shared.up_proj),
    )
    for at, (product, module) in enumerate(packs):
        for n in range(products.sharp_cases(rows)):
            x = products.sharp_rows(pack(module), product, g.dtype, rows, seed + 1009 * at + 17 * n)
            if x is not None:
                cases.append(x)
    wants = [tables.run(context, lambda a: library(block, g, a), x) for x in cases]
    sized = {
        "router": (g.router, rows),
        "shared_gate": (g.shared_gate, rows),
        "shared_in": (g.shared_in, rows),
        "shared_up": (g.shared_up, rows),
    }

    def attempt(forms: dict[str, str]) -> list[str]:
        wrong: set[str] = set()
        for x, want in zip(cases, wants):
            got = tables.run(context, lambda a: launch(block, g, forms, a), x)
            for name, at in (("router", 0), ("shared_gate", 1), ("shared_in", 3), ("shared_up", 4)):
                if not products.same(want[at], got[at]):
                    wrong.add(name)
        return sorted(wrong)

    forms, why = products.settle(sized, attempt)
    if forms is None:
        return None, why
    for x, want in zip(cases, wants):
        got = tables.run(context, lambda a: launch(block, g, forms, a), x)
        if not products.same(want[2], got[2]):
            return None, "the shared expert's activated rows differ from the library's"
    return forms, None


__all__ = ["NAMES", "launch", "library", "prove"]
