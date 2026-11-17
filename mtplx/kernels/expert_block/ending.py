"""K4, the block's ending: down products, weighted sum, shared expert, residual.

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
* routed plus shared, then the residual plus that.

The ending is a size argument like the rest: ``plain`` writes the residual
stream ``h + mlp``.

Outputs: the stream after the block ``[rows, hidden]``, and the raw down
products (read by the proof, unused by the block).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import Geometry, pack

NAMES = ("routed_down", "shared_down")

#: Rows of a column the library sums as one partial sum each before adding the partials.
_COLUMN_STRIDE = 8


def _source(g: Geometry, forms: tuple[str, ...]) -> str:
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
            output[at] = T(float(residual[at]) + float(mlp));
        }}
    }}
"""


@lru_cache(maxsize=None)
def _kernel(g: Geometry, forms: tuple[str, ...]):
    header = products.header(
        {"TOP_K": g.top_k, "DOWN_WORDS": g.routed_down.words, "DOWN_GROUPS": g.routed_down.groups},
        {"RDOWN": g.routed_down, "SDOWN": g.shared_down},
    )
    source = _source(g, forms)
    return mx.fast.metal_kernel(
        name=products.named("ending", header, source),
        input_names=[
            "routed_h", "down_w", "down_s", "down_b", "expert_ids", "scores",
            "shared_h", "sd_w", "sd_s", "sd_b", "shared_logit", "residual", "gate_table",
        ],
        output_names=["output", "down_raw", "shared_raw"],
        header=header,
        source=source,
    )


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
    residual: mx.array,
):
    """``(stream, down_raw, shared_raw)``: ``residual + block output``, ``[rows, hidden]``, in one launch."""

    rows = int(residual.shape[0])
    output, down_raw, shared_raw = _kernel(g, tuple(forms[name] for name in NAMES))(
        inputs=[
            routed_h,
            *pack(block.switch_mlp.down_proj),
            expert_ids,
            scores,
            shared_h,
            *pack(block.shared_expert.down_proj),
            shared_logit,
            residual,
            tables.gate(g.dtype, context),
        ],
        template=[("T", g.dtype)],
        grid=(products.THREADS * products.blocks(g.hidden), rows, 1),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(rows, g.hidden), (rows, g.top_k, g.hidden), (rows, g.hidden)],
        output_dtypes=[g.dtype] * 3,
    )
    return output, down_raw, shared_raw


def library(
    block: Any,
    g: Geometry,
    routed_h: mx.array,
    expert_ids: mx.array,
    scores: mx.array,
    shared_h: mx.array,
    shared_logit: mx.array,
    residual: mx.array,
):
    """The same three arrays by the library's own launches, statement for statement as the stock block."""

    rows = int(residual.shape[0])
    idx = expert_ids.reshape(1, rows, g.top_k)
    down_raw = block.switch_mlp.down_proj(routed_h.reshape(1, rows, g.top_k, 1, g.inter), idx).squeeze(-2)
    y = (down_raw * scores.reshape(1, rows, g.top_k)[..., None]).sum(axis=-2)
    shared_raw = block.shared_expert.down_proj(shared_h.reshape(1, rows, g.shared_inter))
    shared_y = mx.sigmoid(shared_logit.reshape(1, rows, 1)) * shared_raw
    y = y + shared_y
    out = residual.reshape(1, rows, g.hidden) + y
    return (
        out.reshape(rows, g.hidden),
        down_raw.reshape(rows, g.top_k, g.hidden),
        shared_raw.reshape(rows, g.hidden),
    )


def prove(
    block: Any, g: Geometry, rows: int, context: str, seed: int, feeds: list[tuple[mx.array, ...]]
) -> tuple[Optional[dict[str, str]], Optional[str]]:
    """The forms under which this kernel gives the library's bits on ``block``, or why not.

    ``feeds`` are operand tuples ``(routed_h, expert_ids, scores, shared_h,
    shared_logit)`` as the block's own earlier stages produce them; a random
    residual is added to each.
    """

    keys = mx.random.split(mx.random.key(seed), len(feeds))
    cases = [
        (*feed, (mx.random.normal((rows, g.hidden), key=key) * 4.0).astype(g.dtype))
        for feed, key in zip(feeds, keys)
    ]
    wants = [tables.run(context, lambda *a: library(block, g, *a), *case) for case in cases]

    def attempt(forms: dict[str, str]) -> list[str]:
        wrong: set[str] = set()
        for case, want in zip(cases, wants):
            got = tables.run(context, lambda *a: launch(block, g, forms, context, *a), *case)
            wrong.update(name for name, at in (("routed_down", 1), ("shared_down", 2)) if not products.same(want[at], got[at]))
        return sorted(wrong)

    # The routed down product is gathered (one input row a pair); the shared one sees every row.
    forms, why = products.settle({"routed_down": (g.routed_down, 1), "shared_down": (g.shared_down, rows)}, attempt)
    if forms is None:
        return None, why
    for case, want in zip(cases, wants):
        got = tables.run(context, lambda *a: launch(block, g, forms, context, *a), *case)
        if not products.same(want[0], got[0]):
            return None, "the weighted sum, the shared gate or the residual add differs from the library's"
    return forms, None


__all__ = ["NAMES", "launch", "library", "prove"]
