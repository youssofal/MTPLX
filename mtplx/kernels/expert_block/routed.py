"""K3, the routed experts' way in: gate projection, up projection, activation.

For every (row, expert) pair the stock block runs two gathered products on the
row (the expert's gate and up matrices) and the activation: three launches.
This kernel is one, and it reads the two packs where they are.  A threadgroup
owns eight intermediate values of one pair: it runs the library's one-vector
template on the expert's eight gate rows, then on the eight up rows, and the
first lane of each simdgroup activates the four values it stored, from the
table.  These products are where a verified row's own bytes are read (a row
uses ``k`` experts nobody else needs), so the kernel adds nothing to them: one
pass over each expert's two matrices.

TRIED AND REMOVED: reading a shared expert once.  Rows of one verify window
often route to some of the same experts, and each pair reads its expert from
memory.  A form in which the first pair that uses an expert ran the same
template for every row that routes to it (the later pairs' threadgroups doing
nothing) gave the same bits and was slower on the 35B-A3B Speed pack: 0.22,
0.42 and 0.65 ms more GPU time a verify at two, three and four rows (17 Nov
2026, one boot an arm).  These products are bound by their arithmetic, not by
memory traffic, and the owning threadgroup ran the sharing rows one after the
other.

Outputs: the activated values ``[rows, k, inter]``, and the two raw
projections (read by the proof, unused by the block).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx

from mtplx.kernels.expert_block import products, tables
from mtplx.kernels.expert_block.geometry import Geometry, pack

NAMES = ("routed_in", "routed_up")

_MOVED_IN = ("in_w + expert * size_t(EB_IN_WORDS)", "in_s + expert * size_t(EB_IN_GROUPS)", "in_b + expert * size_t(EB_IN_GROUPS)")
_MOVED_UP = ("up_w + expert * size_t(EB_UP_WORDS)", "up_s + expert * size_t(EB_UP_GROUPS)", "up_b + expert * size_t(EB_UP_GROUPS)")

_ACTIVATE = """
            for (uint j = 0; j < 4u; ++j) {
                const uint n = block * 8u + sg * 4u + j;
                if (n >= uint(EB_RIN_OUT)) {
                    continue;
                }
                const uint at = pair * uint(EB_RIN_OUT) + n;
                const float silu = float(activation[as_type<ushort>(in_raw[at])]);
                routed_h[at] = T(silu * float(up_raw[at]));
            }
"""


def _products(g: Geometry, forms: tuple[str, ...]) -> str:
    """The two products of the pair named ``pair`` (its row is ``pair / k``)."""

    routed_in, routed_up = forms
    row = "x + (pair / uint(EB_TOP_K)) * uint(EB_RIN_IN)"
    return (
        products.call(routed_in, g.routed_in, "RIN", _MOVED_IN, row, "in_raw + pair * uint(EB_RIN_OUT)", "block")
        + "\n        "
        + products.call(routed_up, g.routed_up, "RUP", _MOVED_UP, row, "up_raw + pair * uint(EB_RIN_OUT)", "block")
    )


def _source(g: Geometry, forms: tuple[str, ...]) -> str:
    head = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.x;  // eight of a pair's values
"""
    return f"""{head}
    const uint pair = threadgroup_position_in_grid.y;   // (row, slot)
    const size_t expert = size_t(expert_ids[pair]);
    {{
        {_products(g, forms)}
    }}
    threadgroup_barrier(mem_flags::mem_device);
    if (lane == 0u) {{{_ACTIVATE}
    }}
"""


@lru_cache(maxsize=None)
def _kernel(g: Geometry, forms: tuple[str, ...]):
    header = products.header(
        {
            "TOP_K": g.top_k,
            # One expert's share of each pack (a routed ``Product`` is one expert's matrix).
            "IN_WORDS": g.routed_in.words,
            "IN_GROUPS": g.routed_in.groups,
            "UP_WORDS": g.routed_up.words,
            "UP_GROUPS": g.routed_up.groups,
        },
        {"RIN": g.routed_in, "RUP": g.routed_up},
    )
    source = _source(g, forms)
    return mx.fast.metal_kernel(
        name=products.named("routed", header, source),
        input_names=["x", "in_w", "in_s", "in_b", "up_w", "up_s", "up_b", "expert_ids", "activation"],
        output_names=["routed_h", "in_raw", "up_raw"],
        header=header,
        source=source,
    )


def launch(block: Any, g: Geometry, forms: dict[str, str], x: mx.array, expert_ids: mx.array):
    """``(routed_h, in_raw, up_raw)`` for ``x`` ``[rows, hidden]`` and ``expert_ids`` ``[rows, k]``."""

    rows = int(x.shape[0])
    pairs = rows * g.top_k
    routed = block.switch_mlp
    routed_h, in_raw, up_raw = _kernel(g, tuple(forms[name] for name in NAMES))(
        inputs=[x, *pack(routed.gate_proj), *pack(routed.up_proj), expert_ids, tables.activation(g.dtype)],
        template=[("T", g.dtype)],
        grid=(products.THREADS * products.blocks(g.inter), pairs, 1),
        threadgroup=(products.THREADS, 1, 1),
        output_shapes=[(rows, g.top_k, g.inter)] * 3,
        output_dtypes=[g.dtype] * 3,
    )
    return routed_h, in_raw, up_raw


def library(block: Any, g: Geometry, x: mx.array, expert_ids: mx.array):
    """The same three arrays by the library's own gathered launches, as the stock block runs them."""

    rows = int(x.shape[0])
    routed = block.switch_mlp
    spread = mx.expand_dims(x.reshape(1, rows, g.hidden), (-2, -3))
    idx = expert_ids.reshape(1, rows, g.top_k)
    up_raw = routed.up_proj(spread, idx)
    in_raw = routed.gate_proj(spread, idx)
    shape = (rows, g.top_k, g.inter)
    return routed.activation(up_raw, in_raw).reshape(shape), in_raw.reshape(shape), up_raw.reshape(shape)


def _cases(g: Geometry, rows: int, seed: int) -> list[tuple[mx.array, mx.array]]:
    """Rows with ``k`` distinct experts each: unrelated rows, and rows that share most of their experts."""

    keys = mx.random.split(mx.random.key(seed), 4)
    cases = []
    for key, id_key, scale, overlap in ((keys[0], keys[1], 2.0, False), (keys[2], keys[3], 30.0, True)):
        x = (mx.random.normal((rows, g.hidden), key=key) * scale).astype(g.dtype)
        order = mx.argsort(mx.random.uniform(shape=(rows, g.experts), key=id_key), axis=-1)
        if overlap and rows > 1 and g.experts >= g.top_k + rows:
            # Row r takes the first row's experts moved on by r places: neighbours share k - 1 of k,
            # in other slots, and the last row repeats the first.
            first = order[:1]
            ids = mx.concatenate([first[:, r : r + g.top_k] for r in range(rows - 1)] + [first[:, : g.top_k]], axis=0)
        else:
            ids = order[:, : g.top_k]
        cases.append((x, ids.astype(mx.uint32)))
    return cases


def prove(
    block: Any, g: Geometry, rows: int, context: str, seed: int
) -> tuple[Optional[dict[str, str]], Optional[str]]:
    """The forms under which this kernel gives the library's bits on ``block``, or why not."""

    cases = _cases(g, rows, seed)
    # Sharp rows for the two gathered products (see ``products.sharp``), each row for one of the experts it
    # routes to: random rows alone cannot tell a product run in a form that sums in another order.
    ids = cases[0][1]
    chosen = ids.tolist()
    for at, (product, module) in enumerate(((g.routed_in, block.switch_mlp.gate_proj), (g.routed_up, block.switch_mlp.up_proj))):
        for n in range(products.sharp_cases(rows)):
            experts = [chosen[v][n % g.top_k] for v in range(rows)]
            x = products.sharp_rows(pack(module), product, g.dtype, rows, seed + 1009 * at + 17 * n, experts)
            if x is not None:
                cases.append((x, ids))
    wants = [tables.run(context, lambda a, b: library(block, g, a, b), *case) for case in cases]

    def attempt(forms: dict[str, str]) -> list[str]:
        wrong: set[str] = set()
        for case, want in zip(cases, wants):
            got = tables.run(context, lambda a, b: launch(block, g, forms, a, b), *case)
            wrong.update(name for name, at in (("routed_in", 1), ("routed_up", 2)) if not products.same(want[at], got[at]))
        return sorted(wrong)

    # A gathered product is one input row a pair, whatever the width.
    forms, why = products.settle({"routed_in": (g.routed_in, 1), "routed_up": (g.routed_up, 1)}, attempt)
    if forms is None:
        return None, why
    try:
        for case, want in zip(cases, wants):
            got = tables.run(context, lambda a, b: launch(block, g, forms, a, b), *case)
            if not all(products.same(left, right) for left, right in zip(want, got)):
                return None, "the routed experts' activated values differ from the library's"
    except Exception as exc:  # noqa: BLE001 - a kernel that does not build here is not served
        return None, f"{type(exc).__name__}: {exc}"
    return forms, None


__all__ = ["NAMES", "launch", "library", "prove"]
