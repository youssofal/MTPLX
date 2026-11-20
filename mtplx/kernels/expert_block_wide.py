"""Prove the existing four-launch expert block against the library at seven and eight verify rows."""

from collections import defaultdict

import mlx.core as mx
from mlx.utils import tree_flatten

from . import expert_block, launch_cuts
from .first_use import gpu_minima

CUT = "verify_expert_widths"


def _decision(g, bindings, rows, context, proofs):
    first, last = bindings[0].block, bindings[-1].block
    seed = 8800 + rows

    def check():
        plan, notes = expert_block.prove(first, g, rows, context, seed)
        if plan is None or plan.kernels != 4:
            return None, str(notes)
        # At the sorting boundary the stock block permutes (row, expert) pairs.
        # Compare its final output after it restores their order, including the residual.
        why = expert_block._whole(last, g, plan, rows, context, seed + 17)
        if why:
            return None, why
        return [plan.front, plan.tail, plan.routed, plan.ending], None

    def race(data):
        plan = expert_block.Plan(*data)

        def stock(h, x):
            return h + expert_block.stock(first, x)

        def candidate(h, x):
            return expert_block.forward(first, g, plan, context, h, x)

        if context == expert_block.COMPILED:
            stock, candidate = mx.compile(stock), mx.compile(candidate)
        h, x = expert_block._operands(g, rows, seed + 5)
        weights = [v for _, v in tree_flatten(first.parameters())]
        return gpu_minima(stock, candidate, [h, x], pinned=weights)

    return proofs.decide(CUT, [1, g.describe(), g.norm_topk, rows, context], check, race=race)


def install(layers, proofs):
    if not launch_cuts.serves(CUT):
        return
    groups = defaultdict(list)
    for layer in layers:
        binding = getattr(layer, expert_block._ATTR, None)
        if binding is not None:
            groups[binding.geometry].append(binding)
    if not groups:
        launch_cuts.declined(CUT, "no proven routed expert block")
    for geometry, bindings in groups.items():
        widths = tuple(n for n in launch_cuts.DECODE_WIDTHS if n not in expert_block.WIDTHS)
        plans = {}
        for rows in widths:
            if rows * geometry.top_k > expert_block._SORTED_PAIRS:
                launch_cuts.declined(CUT, f"install, {rows} rows: beyond the proven gathered-pair range")
                continue
            for context in (expert_block.EAGER, expert_block.COMPILED):
                data, why = _decision(geometry, bindings, rows, context, proofs)
                if data is None:
                    launch_cuts.declined(CUT, f"install, {rows} rows, {context}: {why}")
                else:
                    plans[rows, context] = expert_block.Plan(*data)
        for binding in bindings:
            binding.widths = (*binding.widths, *widths)
            binding.wide = plans


launch_cuts.register(CUT, "A", "four expert-block dispatches at wider verify widths, including sorted stock gathers",
                     expert_block._probe, replay_markers=tuple(
                         f"mtplx_expert_block_front_r{n}_" for n in launch_cuts.DECODE_WIDTHS if n not in expert_block.WIDTHS
                     ))
