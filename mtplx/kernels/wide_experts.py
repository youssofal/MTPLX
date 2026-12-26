# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""The expert block of a round of many copied rows: every expert the rows picked is read once.

The products run on the prompt's tiles, each up to 32 rows of one expert, and give the bits they give there. What a
prompt piece does around them in some 45 small launches (softmax, partition, two sorts, sums, gathers) is one launch
of ``moe_wide`` here: it ranks the rows' experts, groups the picks and lays out the tiles. 8-bit experts take the same
tiles; the library would read their weights again for every pick of so few rows.

Class A against the prompt's block (``prove``), whose order of steps it keeps: plain experts are weighed before their
last product, table-coded ones after it.
"""

from __future__ import annotations

import logging

import mlx.core as mx

from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mg
from mtplx.kernels import moe_wide, wide_products
from mtplx.kernels import prefill_moe_tiles as tiles
from mtplx.kernels.qwen4_moe_prefill_combine import moe_prefill_combine

CUT = "wide_experts"
_ATTR = "_mtplx_wide_experts"
_PROVEN: dict[tuple, bool] = {}
logger = logging.getLogger(__name__)


def _library(x, weight, scales, biases, **packed):
    return mx.quantized_matmul(x, weight, scales, biases, transpose=True, **packed)


def _dense(x, *matrix, **packed):
    y = wide_products.serve(x, *matrix, **packed)
    return _library(x, *matrix, **packed) if y is None else y


def as_in_a_prompt(piece: int):
    """The library's dense products as a prompt's piece of ``piece`` rows gets them: its kernels change with the count."""

    def dense(x, *matrix, **packed):
        m = x.shape[0]
        return _library(mx.tile(x, (-(-piece // m), 1))[:piece], *matrix, **packed)[:m]

    return dense


def forward(block, x: mx.array, dense=_dense) -> mx.array:
    """``block(x)`` of one chat's rows."""

    geom, p = mg.geometry_of(block), mg.packing_of(block)
    rows, dtype = x.reshape(-1, geom.hidden), x.dtype
    shared, routed, down = block.shared_expert, block.switch_mlp, block.switch_mlp.down_proj
    triple = lambda w: (w.weight, w.scales, w.biases)
    packed = dict(group_size=p.shared_group, bits=p.shared_bits)

    logits = dense(rows, *triple(block.gate), group_size=p.router_group, bits=p.router_bits)
    gate = dense(rows, *triple(block.shared_expert_gate), group_size=p.eff_shared_gate_group, bits=p.eff_shared_gate_bits)
    turned = tiles._rotate_lut4_input(rows, signs=routed.gu_hadamard_in_signs, hadamard_block=32, sign_mode="pre") if p.routed_h32 else rows
    shared_h = mg._shared_glu_epilogue(dense(rows, shared.gu_weight, shared.gu_scales, shared.gu_biases, **packed), mg.silu_table(dtype))
    shared_y = dense(shared_h, *triple(shared.down_proj), **packed)

    scores, factor, row_of, place_of, schedule = moe_wide.route_tiles(
        logits, gate.reshape(-1), mg.gate_table(dtype), top_k=geom.top_k, normalize=geom.norm_topk_prob,
        hidden_tiles=geom.inter // (tiles.BN // 2), down_tiles=geom.hidden // tiles.BN)
    how = dict(tiling=tiles._VERIFY_WIDE_PLAN, verify_schedule=schedule)
    gate_up, tail = mg._cached_routed_views(block, use_one_expert_view=False)
    lut4, down_lut4 = p.routed_mode == "lut4_lm", p.eff_routed_down_mode == "lut4_lm"
    weigh_first = not (lut4 or down_lut4)
    h = tiles._launch(
        turned, row_of, *gate_up, schedule.idx, group_size=p.routed_group, bits=p.routed_bits, paired=True, lut4=lut4,
        out_h32=p.routed_down_h32, out_signs=down.hadamard_in_signs if p.routed_down_h32 else None, **how)
    if weigh_first:
        h = moe_wide.weigh(h, scores, place_of)
    y = tiles._launch(
        h, None, *tail, schedule.idx, group_size=p.eff_routed_down_group, bits=p.eff_routed_down_bits, paired=False, lut4=down_lut4, **how)
    launch_cuts.engaged(CUT)
    out = moe_prefill_combine(y.reshape(-1, geom.hidden), place_of, None if weigh_first else scores, factor[:, None] * shared_y)
    return out.reshape(x.shape)


def serves(block, rows: int) -> bool:
    return bool(getattr(block, _ATTR, False)) and rows <= moe_wide.MAX_ROWS


def _refusal(block) -> str | None:
    """Why this block cannot take the step, from its shapes alone."""

    try:
        p, g = mg.packing_of(block), mg.geometry_of(block)
    except ValueError as error:
        return str(error)
    if not p.has_shared or g.num_experts != 256 or g.inter % (tiles.BN // 2) or g.hidden % tiles.BN:
        return f"not written for {g}"
    if p.routed_h32 != (p.routed_mode == "lut4_lm") or p.routed_down_h32 != (p.eff_routed_down_mode == "lut4_lm"):
        return f"not written for {p}"
    return None


def same_bits_as_a_prompt(block, rows) -> bool:
    """Whether rounds of ``rows`` rows get the bits their words have inside a prompt's piece.

    The piece is as long as it takes for a prompt to put its experts on tiles and to weigh plain ones first: both change
    the last bits, and shorter pieces do neither."""

    from mtplx.attention_context import attention_phase
    from mtplx.kernels.moe_sorted_gather_nax import min_rows

    g = mg.geometry_of(block)
    x = moe_wide._sample(block, moe_wide.MAX_ROWS, g.hidden, mg._stream_dtype_of(block))
    piece = max(moe_wide.MAX_ROWS, -(-min_rows() // g.top_k))
    with attention_phase("prefill"):
        want = block(mx.tile(x, (1, -(-piece // x.shape[1]), 1))[:, :piece])
    return all(launch_cuts.bits_equal(want[:, :m], forward(block, x[:, :m], dense=as_in_a_prompt(piece))) for m in rows)


def prove(model, rows, stop=None) -> int | None:
    """Let every kind of expert block of ``model`` take the step if it gives the prompt's bits on rounds of ``rows`` rows.

    The number of blocks left out: they keep the prompt's own launches, and the console says why. None when ``stop``
    said so before all kinds were compared: the next call goes on there."""

    left_out: dict[str, int] = {}
    for layer in model.layers:
        block = layer.mlp
        why = _refusal(block) if launch_cuts.requested(CUT) and tiles._verify_wide_direct_ready() else "switched off"
        if why is None:
            key = (*mg.packing_of(block), *mg.geometry_of(block), mg._stream_dtype_of(block))
            if key not in _PROVEN:
                if stop is not None and stop():
                    return None
                _PROVEN[key] = same_bits_as_a_prompt(block, rows)
            why = None if _PROVEN[key] else "other bits than the prompt's block"
        setattr(block, _ATTR, why is None)
        if why is not None:
            left_out[why] = left_out.get(why, 0) + 1
    if len(model.layers) > sum(left_out.values()):
        launch_cuts.model_verdict(CUT, None)
    for why, layers in left_out.items():
        launch_cuts.model_verdict(CUT, why)
        logger.warning("%s of %s layers keep the slower expert step in rounds of copied words: %s", layers, len(model.layers), why)
    return sum(left_out.values())


launch_cuts.register(CUT, "A", "the experts of a round of many copied rows, grouped in one launch and read once", None,
                     replay_markers=("mtplx_moe_wide_tiles",))
