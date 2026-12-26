"""The expert step for a group of rows on GPUs with a matrix unit: every expert the group picked is read once.

One launch ranks the rows' experts and groups the picks by expert, whatever the number of rows up to 128.
The products over the live experts are ``moe_staged_nax``'s. The shared expert, which every row takes,
runs beside them instead of before them.

Class C: those products round differently from the exact ones. The class's own bound against the exact kernels
(0.002 nats, 98.5% the same first choice) is not met: over 830 prompt tokens 94.9% of the first choices agree.
What is shown is that the products are no further from a 32-bit reference than the exact ones: mean divergence
0.0244 nats against 0.0247 (4-bit experts, 16 agents, 8,192 tokens). 8-bit experts have no such score.
"""

from __future__ import annotations

import hashlib
import sys
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mg
from mtplx.kernels import moe_staged_nax as staged
from mtplx.kernels import prefill_moe_tiles as tiles
from mtplx.kernels import qwen4_qproduct as qproduct
from mtplx.kernels.first_use import Mismatch

_HERE = Path(__file__).resolve()
_SOURCE = next(
    p for p in (d / "native/kernels/v3/moe_wide.metal" for d in (_HERE.parents[1], _HERE.parents[2])) if p.is_file()
)

CUT = "moe_wide"
MAX_ROWS = 128
TIMED_EXPERTS = 256  # the step has only been timed against the present one on blocks of this size
_ATTR = "_mtplx_moe_wide"
_NAMES = {mx.bfloat16: "bfloat", mx.float16: "half", mx.float32: "float"}

_ROUTE = """
    threadgroup atomic_uint rows_of[EXPERTS * kMwRowWords];
    threadgroup ushort picked[32 * kMwRowWords * TOP_K];
    threadgroup uint2 running[SIMDS];
    threadgroup uint place[EXPERTS];
    const uint rows = logits_shape[0], tid = thread_position_in_threadgroup.x, sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    mw_rank<EXPERTS, TOP_K, NORMALIZE>(logits, shared_logits, sigmoid, rows, rows_of, picked, tid, sg, lane, SIMDS, scores, factor);
"""
_GROUPS = _ROUTE + """
    mw_group<EXPERTS, TOP_K>(rows_of, picked, running, place, rows, tid, sg, lane, SIMDS, HIDDEN_TILES, DOWN_TILES,
        unique_experts, pair_offsets, pair_indices, live_grid);
"""
_TILES = _ROUTE + """
    mw_tiles<EXPERTS, TOP_K, 32>(rows_of, picked, running, place, rows, tid, sg, lane, SIMDS, HIDDEN_TILES, DOWN_TILES,
        expert_of, row_of, place_of, reinterpret_cast<device uint4*>(tiles), tile_count, live_grid);
"""

#: In the order of the experts, four numbers a thread.
_WEIGH = """
    const uint pick = thread_position_in_grid.y, at = place_of[pick] * threads_per_grid.x + thread_position_in_grid.x;
    reinterpret_cast<device vec<T, 4>*>(out)[at] = reinterpret_cast<const device vec<T, 4>*>(h)[at] * scores[pick];
"""

_COMBINE = """
    mw_combine<TOP_K, HIDDEN, STREAMS>(thread_position_in_grid.xy, picks, scores, shared, factor, hyper, inject, out);
"""


class Groups(NamedTuple):
    """The picks of M rows in the order of their experts. ``live_grid`` is what the products launch in a recorded round."""

    unique_experts: mx.array
    pair_offsets: mx.array
    pair_indices: mx.array
    live_grid: mx.array


@lru_cache(maxsize=None)
def _kernel(kind: str, source: str, inputs: tuple, outputs: tuple, defines: tuple):
    header = "\n".join([_SOURCE.read_text(), *(f"#define {name} {value}" for name, value in defines), ""])
    return mx.fast.metal_kernel(name=f"mtplx_moe_wide_{kind}_" + "_".join(str(v) for _, v in defines), header=header, source=source,
                                input_names=list(inputs), output_names=list(outputs))


def _ranked(kind, source, logits, shared_logits, sigmoid, outputs: dict, *, top_k, normalize, hidden_tiles, down_tiles):
    """``(scores [M, K], shared factor [M], *outputs)`` of M <= 128 rows, in one launch."""
    (m, experts), dtype, simds = logits.shape, logits.dtype, 32
    defines = (("EXPERTS", experts), ("TOP_K", top_k), ("NORMALIZE", int(normalize)), ("SIMDS", simds),
               ("HIDDEN_TILES", hidden_tiles), ("DOWN_TILES", down_tiles), ("T", _NAMES[dtype]))
    return _kernel(kind, source, ("logits", "shared_logits", "sigmoid"), ("scores", "factor", *outputs), defines)(
        inputs=[logits, shared_logits, sigmoid], grid=(32 * simds, 1, 1), threadgroup=(32 * simds, 1, 1),
        output_shapes=[(m, top_k), (m,), *outputs.values()], output_dtypes=[dtype, dtype] + [mx.uint32] * len(outputs))


def route(logits, shared_logits, sigmoid, *, top_k, **how):
    """``(scores [M, K], shared factor [M], Groups)`` of M <= 128 rows, in one launch."""
    pairs = logits.shape[0] * top_k
    outputs = dict(unique_experts=(pairs,), pair_offsets=(pairs + 1,), pair_indices=(pairs,), live_grid=(6,))
    scores, factor, *groups = _ranked("route", _GROUPS, logits, shared_logits, sigmoid, outputs, top_k=top_k, **how)
    return scores, factor, Groups(*groups)


def route_tiles(logits, shared_logits, sigmoid, *, top_k, **how):
    """The same with the tiles of ``prefill_moe_tiles``: ``(scores, shared factor, row of every place, place of every pick, tiles)``."""
    m, experts = logits.shape
    pairs, most = m * top_k, tiles.direct_max_tiles(m * top_k, experts, 32)
    outputs = dict(expert_of=(pairs,), row_of=(pairs,), place_of=(pairs,), tiles=(most, 4), tile_count=(1,), live_grid=(6,))
    scores, factor, expert, row, place, tile, count, grid = _ranked("tiles", _TILES, logits, shared_logits, sigmoid, outputs, top_k=top_k, **how)
    return scores, factor, row, place, tiles.DirectTileSchedule(
        tile, count, grid, 32, experts, pairs, most, how["hidden_tiles"], how["down_tiles"], expert)


def weigh(h, scores, place_of):
    """Every pick's row of ``h`` times its score, where ``place_of`` says the row lies."""
    pairs, inter = scores.size, int(h.shape[-1])
    return _kernel("weigh", _WEIGH, ("h", "scores", "place_of"), ("out",), (("T", _NAMES[h.dtype]),))(
        inputs=[h, scores, place_of], grid=(inter // 4, pairs, 1), threadgroup=(min(256, inter // 4), 1, 1),
        output_shapes=[h.shape], output_dtypes=[h.dtype])[0]


def combine(picks, scores, shared, factor, hyper=None, inject=None):
    """The block's output [M, H], or the M rows' hyper-connection streams [M, S * H] when ``hyper`` is given."""
    (m, top_k), h, dtype = scores.shape, int(shared.shape[-1]), scores.dtype
    streams = 0 if hyper is None else int(inject.shape[-1])
    defines = (("TOP_K", top_k), ("HIDDEN", h), ("STREAMS", streams), ("T", _NAMES[dtype]))
    (out,) = _kernel("combine", _COMBINE, ("picks", "scores", "shared", "factor", "hyper", "inject"), ("out",), defines)(
        inputs=[picks, scores, shared, factor, scores if hyper is None else hyper, scores if hyper is None else inject],
        grid=(h // 4, m, 1), threadgroup=(min(256, h // 4), 1, 1),
        output_shapes=[(m, max(1, streams) * h)], output_dtypes=[dtype])
    return out


def forward(block, x, hyper=None, inject=None):
    """One expert block for M rows, optionally with the hyper-connection write that follows it."""
    geom = mg.geometry_of(block, hc_count=None if inject is None else int(inject.shape[-1]))
    p = mg.packing_of(block)
    m, dtype = int(x.size // geom.hidden), x.dtype
    flat = rows = x.reshape(m, geom.hidden)
    shared, gate, experts = block.shared_expert, block.shared_expert_gate, block.switch_mlp
    triple = lambda w: (w.weight, w.scales, w.biases)
    packed = dict(group_size=p.shared_group, bits=p.shared_bits)

    def dense(x, w):
        y = qproduct.exact_product(x, *w, **packed)
        return mx.quantized_matmul(x, *w, transpose=True, **packed) if y is None else y

    # The router alone holds up the experts. The shared expert runs beside them.
    if p.routed_h32:
        logits, shared_logits, rows = mg.route_logits_prerotate(
            flat, triple(block.gate), triple(gate), experts.gu_hadamard_in_signs, packing=p, geom=geom, any_rows=True)
    else:
        logits, shared_logits = mg.route_logits(flat, triple(block.gate), triple(gate), packing=p, geom=geom, any_rows=True)
    shared_h = mg._shared_glu_epilogue(dense(flat, (shared.gu_weight, shared.gu_scales, shared.gu_biases)), mg.silu_table(dtype))
    shared_y = dense(shared_h, triple(shared.down_proj))

    scores, factor, (unique, offsets, picks, live) = route(
        logits, shared_logits, mg.gate_table(dtype), top_k=geom.top_k, normalize=geom.norm_topk_prob,
        hidden_tiles=staged.gate_up_col_tiles(geom.inter), down_tiles=staged.down_col_tiles(geom.hidden))
    groups = (unique, offsets, picks, live[1:2])
    gate_up, down = mg._cached_routed_views(block)
    signs = experts.down_proj.hadamard_in_signs if p.routed_down_h32 else None
    h = staged.moe_staged_nax_gate_up_glu(
        rows, *gate_up, *groups, top_k=geom.top_k, inter=geom.inter, mode=p.routed_mode, bits=p.routed_bits, group_size=p.routed_group,
        out_h32=signs is not None, out_h32_signs=signs, out_dtype=rows.dtype if p.eff_routed_down_bits == 4 else dtype,
        indirect_grid=live, gathered=True)
    y = staged.moe_staged_nax_down(
        h, *down, *groups, scores, rows=m, top_k=geom.top_k, hidden=geom.hidden, mode=p.eff_routed_down_mode,
        bits=p.eff_routed_down_bits, group_size=p.eff_routed_down_group, out_dtype=mx.float32, indirect_grid=live)
    launch_cuts.engaged(CUT)
    if hyper is None:
        return combine(y, scores, shared_y, factor).reshape(*x.shape)
    return combine(y, scores, shared_y, factor, hyper, inject).reshape(*hyper.shape)


def serves(block, rows, dtype=None) -> bool:
    """Whether groups of ``rows`` rows of this block go through this step."""
    first, of = getattr(block, _ATTR, None) or (MAX_ROWS + 1, None)
    return first <= rows <= MAX_ROWS and (dtype is None or dtype == of) and launch_cuts.on_gpu()


def _refusal(layer):
    block = layer.mlp
    reason = mg._block_contract_reason(block, layer=layer, rows=8)
    if reason is not None:
        return reason
    p, g = mg.packing_of(block), mg.geometry_of(block, layer=layer)
    dtype = mg._stream_dtype_of(block)
    if not staged.serves(MAX_ROWS, g.hidden, g.inter, g.top_k, routed_mode=p.routed_mode, routed_bits=p.routed_bits, routed_group=p.routed_group,
                         down_mode=p.eff_routed_down_mode, down_bits=p.eff_routed_down_bits, down_group=p.eff_routed_down_group, dtype=dtype):
        return f"no matrix products for {p} {g}"
    if not p.has_shared or g.num_experts % 32:
        return f"no grouping for {g}"
    return None


def _sample(block, m, h, dtype):
    """[1, m, h] random rows whose last pick is clear: where two experts tie within a rounding step, both choices are right."""
    x = mx.random.normal((4 * m, h), key=mx.random.key(9100 + m)).astype(dtype)
    p = mx.sort(mx.softmax(block.gate(x).astype(mx.float32), axis=-1), axis=-1)
    clear = np.flatnonzero(np.array(p[:, -block.top_k] > 1.02 * p[:, -block.top_k - 1]))[:m]
    return mx.contiguous(x[mx.array(clear)])[None]


def _first_rows(block):
    """4-bit experts cost more arithmetic than reading, and this step does less of it from 8 rows on. 8-bit ones
    are held up by reading: they join where the present step leaves its exact kernels, at 17 rows. At 16 they gain
    too, but a whole model with 8-bit experts has not been scored against the 32-bit reference there."""
    return 8 if mg.packing_of(block).routed_bits == 4 else mg.LOSSLESS_STAGED_NAX_MIN_ROWS


def _check(block):
    """Whether the step equals the exact one here, at one or two rows an expert and at many. These three widths
    build every kernel of ours that any group will launch."""
    dtype, h = mg._stream_dtype_of(block), int(mg.geometry_of(block).hidden)
    for m in (8, 12, 40):
        x = _sample(block, m, h, dtype)
        error = mg._lut4_outputs_close(mg.forward(block, x, context=launch_cuts.COMPILED, allow_staged_nax=False), forward(block, x), dtype)
        if error is not None:
            return None, Mismatch(f"{m} rows: {error}")
    return True, None


def install(layers, proofs) -> dict:
    """Bind the step to every layer it is right for on this Mac. One check per kind of layer, at load: a new
    group size then has nothing left to prove while the agents wait. A layer left out is named in ``/health``,
    and on the console when this Mac and model should have had the step."""
    report = {"cut": CUT, "layers": len(layers), "from_rows": {}, "declined": {}}
    if not (layers and launch_cuts.requested(CUT) and launch_cuts.on_gpu()):
        return report

    def leave_out(reason, count=1):
        report["declined"][reason] = report["declined"].get(reason, 0) + count

    not_meant = ("no matrix unit" if not nax_detect.nax_available() else
                 f"not timed above {TIMED_EXPERTS} experts" if layers[0].mlp.num_experts > TIMED_EXPERTS else None)
    if not_meant:
        leave_out(not_meant, len(layers))
        launch_cuts.declined(CUT, not_meant, at_install=True)
        return report

    shader = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]  # a proof is for these kernels only
    kinds = {}
    for layer in layers:
        reason = _refusal(layer)
        if reason is not None:
            leave_out(reason)
            launch_cuts.declined(CUT, reason, at_install=True)
            continue
        block = layer.mlp
        key = [shader, *map(str, mg.packing_of(block)), *map(str, mg.geometry_of(block, layer=layer)), _NAMES[mg._stream_dtype_of(block)]]
        kinds.setdefault(tuple(key), []).append(block)
    for key, blocks in kinds.items():
        right, reason = proofs.verdict(CUT, list(key), lambda: _check(blocks[0]))
        first = _first_rows(blocks[0])
        for block in blocks:
            setattr(block, _ATTR, (first, mg._stream_dtype_of(block)) if right else None)
        if right:
            report["from_rows"][first] = report["from_rows"].get(first, 0) + len(blocks)
        else:
            leave_out(reason, len(blocks))
    if report["declined"]:
        print(f"[mtplx] WARNING: groups of agents keep the slower expert step on {sum(report['declined'].values())} of "
              f"{len(layers)} layers: {'; '.join(report['declined'])}", file=sys.stderr, flush=True)
    return report


launch_cuts.register(CUT, "C", "each expert that a group of 8 to 128 rows picks is read once", None,
                     replay_markers=("mtplx_moe_wide_route",))
