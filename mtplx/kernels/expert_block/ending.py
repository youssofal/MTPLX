"""K4, the block's ending: down products, weighted sum, shared expert, the write.

After the activation the stock block runs the routed down product of every
(row, expert) pair, weights each by its score and sums over the row's experts,
runs the shared expert's down product, scales it by the sigmoid of the shared
gate, adds the two and adds the result to the residual stream: seven launches
or so.  This kernel is one.  A threadgroup owns eight values of one row of the
stream: it runs the library's one-vector template on the eight down rows of
each of the row's ``k`` experts, then the shared expert's down product for the
same eight, and the first lane of each simdgroup finishes the four values it
owns:

* the weighted sum in the library's order for a short column: slots that are
  eight apart are summed first, then those partial sums in slot order, every
  product and every add rounded to the element type (for ``k`` up to eight
  that is plainly slot order);
* the shared value times the gate's sigmoid, read from the table of the
  context the forward runs in;
* routed plus shared: the block's output;
* the write, which is an argument like the sizes:

  ``block``     the block's output itself (a caller that adds it somewhere);
  ``residual``  ``h + output``, the end of an ordinary decoder layer;
  ``streams``   ``streams + output * inject``: a trunk that carries several
                residual streams side by side adds the output to each, scaled
                by that row's weight for the stream.  No model bound by
                ``install`` asks for it yet: it is the ending of a trunk with
                hyper-connections (four streams), kept proven by the unit
                tests until that trunk's layers are bound.

Outputs: the written rows, and the raw down products (read by the proof,
unused by the block).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import Geometry, pack

NAMES = ("routed_down", "shared_down")
BLOCK, RESIDUAL, STREAMS = "block", "residual", "streams"

#: Rows of a column the library sums as one partial sum each before adding the partials.
_COLUMN_STRIDE = 8

_WRITE = {
    BLOCK: "output[at] = mlp;",
    RESIDUAL: "output[at] = T(float(residual[at]) + float(mlp));",
    STREAMS: """for (uint s = 0; s < uint(EB_STREAMS); ++s) {
                const uint to = (row * uint(EB_STREAMS) + s) * uint(EB_RDOWN_OUT) + n;
                const T scaled = T(float(mlp) * float(inject[row * uint(EB_STREAMS) + s]));
                output[to] = T(float(streams[to]) + float(scaled));
            }""",
}
_WRITE_INPUTS = {BLOCK: [], RESIDUAL: ["residual"], STREAMS: ["streams", "inject"]}


def _combine(write: str) -> str:
    return f"""
    if (lane == 0u) {{
        const T gate = gate_table[as_type<ushort>(shared_logit[row])];
        for (uint j = 0; j < 4u; ++j) {{
            const uint n = block * 8u + sg * 4u + j;
            if (n >= uint(EB_RDOWN_OUT)) {{
                continue;
            }}
            T routed = T(0);
            for (uint first = 0; first < min(uint(EB_TOP_K), {_COLUMN_STRIDE}u); ++first) {{
                T part = T(0);
                for (uint slot = first; slot < uint(EB_TOP_K); slot += {_COLUMN_STRIDE}u) {{
                    const uint pair = row * uint(EB_TOP_K) + slot;
                    const T weighted = T(float(down_raw[pair * uint(EB_RDOWN_OUT) + n]) * float(scores[pair]));
                    part = T(float(weighted) + float(part));
                }}
                routed = first == 0u ? part : T(float(part) + float(routed));
            }}
            const uint at = row * uint(EB_RDOWN_OUT) + n;
            const T shared = T(float(gate) * float(shared_raw[at]));
            const T mlp = T(float(routed) + float(shared));
            {_WRITE[write]}
        }}
    }}
"""


def _source(g: Geometry, forms: tuple[str, ...], write: str) -> str:
    routed_down, shared_down = forms
    moved = (
        "down_w + expert * size_t(EB_DOWN_WORDS)",
        "down_s + expert * size_t(EB_DOWN_GROUPS)",
        "down_b + expert * size_t(EB_DOWN_GROUPS)",
    )
    routed = products.call(
        routed_down, g.routed_down, "RDOWN", moved,
        "routed_h + pair * uint(EB_RDOWN_IN)", "down_raw + pair * uint(EB_RDOWN_OUT)", "block",
    )
    shared = products.call(
        shared_down, g.shared_down, "SDOWN", ("sd_w", "sd_s", "sd_b"), "shared_h", "shared_raw", "block", vector="row"
    )
    return f"""
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.x;  // eight values of the stream
    const uint row = threadgroup_position_in_grid.y;
    for (uint slot = 0; slot < uint(EB_TOP_K); ++slot) {{
        const uint pair = row * uint(EB_TOP_K) + slot;
        const size_t expert = size_t(expert_ids[pair]);
        {routed}
    }}
    {shared}
    threadgroup_barrier(mem_flags::mem_device);
    {_combine(write)}
"""


@lru_cache(maxsize=None)
def _kernel(g: Geometry, forms: tuple[str, ...], write: str, streams: int):
    header = products.header(
        {"TOP_K": g.top_k, "DOWN_WORDS": g.routed_down.words, "DOWN_GROUPS": g.routed_down.groups, "STREAMS": streams},
        {"RDOWN": g.routed_down, "SDOWN": g.shared_down},
    )
    source = _source(g, forms, write)
    return mx.fast.metal_kernel(
        name=products.named(f"ending_{write}", header, source),
        input_names=[
            "routed_h", "down_w", "down_s", "down_b", "expert_ids", "scores",
            "shared_h", "sd_w", "sd_s", "sd_b", "shared_logit", "gate_table", *_WRITE_INPUTS[write],
        ],
        output_names=["output", "down_raw", "shared_raw"],
        header=header,
        source=source,
    )


def _write_of(residual, streams, inject) -> tuple[str, list[mx.array], int]:
    """Which write the operands ask for, its inputs, and how many streams it has."""

    if streams is not None:
        return STREAMS, [streams, inject], int(inject.shape[-1])
    if residual is not None:
        return RESIDUAL, [residual], 1
    return BLOCK, [], 1


def launch(
    block: Any,
    g: Geometry,
    forms: dict[str, str],
    context: str,
    routed_h: mx.array,
    expert_ids: mx.array,
    scores: mx.array,
    shared_h: mx.array,
    shared_logit: mx.array,
    residual: Optional[mx.array] = None,
    *,
    streams: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
):
    """``(written, down_raw, shared_raw)`` in one launch.

    ``written`` is the block's output ``[rows, hidden]``; with ``residual``
    ``[rows, hidden]`` it is ``residual + output``; with ``streams`` ``[rows,
    n * hidden]`` and ``inject`` ``[rows, n]`` it is ``streams + output *
    inject`` ``[rows, n * hidden]``.
    """

    rows = int(shared_logit.shape[0])
    write, extra, count = _write_of(residual, streams, inject)
    output, down_raw, shared_raw = _kernel(g, tuple(forms[name] for name in NAMES), write, count)(
        inputs=[
            routed_h,
            *pack(block.switch_mlp.down_proj),
            expert_ids,
            scores,
            shared_h,
            *pack(block.shared_expert.down_proj),
            shared_logit,
            tables.gate(g.dtype, context),
            *extra,
        ],
        template=[("T", g.dtype)],
        grid=(products.THREADS * products.blocks(g.hidden), rows, 1),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(rows, count * g.hidden), (rows, g.top_k, g.hidden), (rows, g.hidden)],
        output_dtypes=[g.dtype] * 3,
    )
    return output, down_raw, shared_raw



@lru_cache(maxsize=32)
def _cohort_ending(g, form, rows):
    header = products.header({"TOP_K":g.top_k, "ROWS":rows}, {"SDOWN":g.shared_down, "RDOWN":g.routed_down})
    shared = products.every_row(form, g.shared_down, "SDOWN", ("sd_w", "sd_s", "sd_b"),
                                "shared_h", "shared_raw", "block", rows)
    source = f"""
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;
        const uint block = threadgroup_position_in_grid.x;
        {shared}
        threadgroup_barrier(mem_flags::mem_device);
        for (uint row = 0; row < EB_ROWS; ++row) {{ {_combine(RESIDUAL)} }}
    """
    return mx.fast.metal_kernel(
        name=products.named("cohort_ending", header, source),
        input_names=["down_raw","scores","shared_h","shared_logit","gate_table","residual","sd_w","sd_s","sd_b"],
        output_names=["output","shared_raw"], header=header, source=source,
    )


def cohort_ending(block, g, form, down_raw, scores, shared_h, shared_logit, residual):
    """One shared down projection and the scalar plan's unchanged top-k/residual sum across all token rows."""
    rows = int(shared_h.shape[0])
    return _cohort_ending(g, form, rows)(
        inputs=[down_raw, scores, shared_h, shared_logit, tables.gate(g.dtype, "compiled"), residual,
                *pack(block.shared_expert.down_proj)],
        template=[("T", g.dtype)], grid=(products.THREADS * products.blocks(g.hidden), 1, 1),
        threadgroup=(products.THREADS, 1, 1), output_shapes=[(rows, g.hidden)]*2, output_dtypes=[g.dtype]*2,
    )[0]


def library(
    block: Any,
    g: Geometry,
    routed_h: mx.array,
    expert_ids: mx.array,
    scores: mx.array,
    shared_h: mx.array,
    shared_logit: mx.array,
    residual: Optional[mx.array] = None,
    *,
    streams: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
):
    """The same three arrays by the library's own launches, statement for statement as the stock block."""

    rows = int(shared_logit.shape[0])
    idx = expert_ids.reshape(1, rows, g.top_k)
    down_raw = block.switch_mlp.down_proj(routed_h.reshape(1, rows, g.top_k, 1, g.inter), idx).squeeze(-2)
    y = (down_raw * scores.reshape(1, rows, g.top_k)[..., None]).sum(axis=-2)
    shared_raw = block.shared_expert.down_proj(shared_h.reshape(1, rows, g.shared_inter))
    shared_y = mx.sigmoid(shared_logit.reshape(1, rows, 1)) * shared_raw
    y = y + shared_y
    if streams is not None:
        wide = streams.reshape(1, rows, -1)
        out = wide + (y[..., None, :] * inject.reshape(1, rows, -1)[..., :, None]).reshape(*wide.shape)
    elif residual is not None:
        out = residual.reshape(1, rows, g.hidden) + y
    else:
        out = y
    return out.reshape(rows, -1), down_raw.reshape(rows, g.top_k, g.hidden), shared_raw.reshape(rows, g.hidden)


def prove(
    block: Any, g: Geometry, rows: int, context: str, seed: int, feeds: list[tuple[mx.array, ...]], streams: int = 0
) -> tuple[Optional[dict[str, str]], Optional[str]]:
    """The forms under which this kernel gives the library's bits on ``block``, or why not.

    ``feeds`` are operand tuples ``(routed_h, expert_ids, scores, shared_h,
    shared_logit)`` as the block's own earlier stages produce them.  The
    products are settled on the ``residual`` write with a random residual;
    then the ``block`` write, and with ``streams`` > 0 the ``streams`` write
    of that many streams, are checked too.
    """

    # Sharp operands for the two down products (see ``products.sharp``), on the first feed's ids and scores:
    # random rows alone cannot tell a product run in a form that sums in another order.
    feeds = list(feeds)
    if feeds:
        routed_h, expert_ids, scores, _shared_h, shared_logit = feeds[0]
        chosen = expert_ids.tolist()
        for n in range(products.sharp_cases(rows)):
            slot = n % g.top_k
            experts = [chosen[v][slot] for v in range(rows)]
            down = products.sharp_rows(pack(block.switch_mlp.down_proj), g.routed_down, g.dtype, rows, seed + 17 * n, experts)
            shared_rows = products.sharp_rows(pack(block.shared_expert.down_proj), g.shared_down, g.dtype, rows, seed + 1009 + 17 * n)
            if down is None or shared_rows is None:
                continue
            parts = [routed_h[:, :slot]] if slot else []
            parts.append(down[:, None, :])
            if slot + 1 < g.top_k:
                parts.append(routed_h[:, slot + 1 :])
            sharp_h = mx.concatenate(parts, axis=1)
            feeds.append((sharp_h, expert_ids, scores, shared_rows, shared_logit))
    keys = mx.random.split(mx.random.key(seed), 3 * len(feeds))

    def random(key, *shape):
        return (mx.random.normal(shape, key=key) * 4.0).astype(g.dtype)

    writes: list[list[dict[str, mx.array]]] = []
    for at in range(len(feeds)):
        ways: list[dict[str, mx.array]] = [{"residual": random(keys[3 * at], rows, g.hidden)}, {}]
        if streams:
            ways.append(
                {
                    "streams": random(keys[3 * at + 1], rows, streams * g.hidden),
                    "inject": random(keys[3 * at + 2], rows, streams) * 0.25,
                }
            )
        writes.append(ways)

    def run(fn, feed, way):
        names = sorted(way)
        return tables.run(context, lambda *a: fn(*a[:5], **dict(zip(names, a[5:]))), *feed, *(way[name] for name in names))

    wants = [run(lambda *a, **k: library(block, g, *a, **k), feed, ways[0]) for feed, ways in zip(feeds, writes)]

    def attempt(forms: dict[str, str]) -> list[str]:
        wrong: set[str] = set()
        for feed, ways, want in zip(feeds, writes, wants):
            got = run(lambda *a, **k: launch(block, g, forms, context, *a, **k), feed, ways[0])
            wrong.update(name for name, at in (("routed_down", 1), ("shared_down", 2)) if not products.same(want[at], got[at]))
        return sorted(wrong)

    # The routed down product is gathered (one input row a pair); the shared one sees every row.
    forms, why = products.settle({"routed_down": (g.routed_down, 1), "shared_down": (g.shared_down, rows)}, attempt)
    if forms is None:
        return None, why
    for feed, ways in zip(feeds, writes):
        for way in ways:
            want = run(lambda *a, **k: library(block, g, *a, **k), feed, way)
            got = run(lambda *a, **k: launch(block, g, forms, context, *a, **k), feed, way)
            if not products.same(want[0], got[0]):
                which = STREAMS if "streams" in way else (RESIDUAL if way else BLOCK)
                return None, f"the weighted sum, the shared gate or the {which} write differs from the library's"
    return forms, None


__all__ = ["BLOCK", "NAMES", "RESIDUAL", "STREAMS", "launch", "library", "prove"]
