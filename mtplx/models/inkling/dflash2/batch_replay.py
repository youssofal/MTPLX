"""One replayable draft graph across independent fixed-capacity Inkling windows."""

from __future__ import annotations

from math import ceil
from time import perf_counter

import mlx.core as mx
import numpy as np

from mtplx.engine import runtime as engine_runtime
from mtplx.engine.site import replay_allowed
from mtplx.kernels import skinny_nax_qmm as own_head

from ..launch_limits import GroupRefused
from ..precision import AffineWeight
from .kernels import _selector_edges_packed, selector_edge_scores_batch, topk_logits_sharded
from .model import _build_ring_block_mask, _extract_weight_arrays, draft_site
from .tree import CandidateLattice


def qualified_batch_default(rt, slots: int, *, use_metal: bool) -> bool:
    """Measured Quality and calibrated V2 batches, including their draining survivor."""
    if not use_metal or not 1 <= slots <= 8:
        return False
    device = getattr(getattr(rt, "kernel_proofs", None), "identity", None) or {}
    status = getattr(rt, "dflash2_status", {})
    if not (
        device.get("device") == "Apple M5 Max" and device.get("architecture") == "applegpu_g17s"
        and device.get("mlx") == "0.32.2"
        and not device.get("rehearsal") and not device.get("architecture_override")
        and status.get("reason") == "lossless_default_dflash2"
        and status.get("quant_bits") == 8
        and rt.dflash2.budget.nax and rt.dflash2.drafter.hidden_norm.dtype == mx.bfloat16
        and rt.model.embed_tokens.weight.dtype == mx.bfloat16
        and engine_runtime.mode() == "auto" and replay_allowed()
    ):
        return False
    head = rt.model.unembed
    if isinstance(head, mx.array):
        return head.dtype == mx.bfloat16 and status.get("head_bits") == 8
    # V2 borrows the packed target head instead of making a separate Q8 draft head.
    return (
        slots <= 4 and isinstance(head, AffineWeight)
        and getattr(rt, "calibrated_v2_layout", None) == (head.bits, head.group_size)
        and head.scales.dtype == head.biases.dtype == mx.bfloat16
        and rt.dflash2.drafter.draft_unembed is None and status.get("head_bits") == head.bits
    )


def _head_positions(hidden, head, needed):
    """Positions the vocabulary head is asked for, ``needed`` of them.

    Our own kernel gives a row the same bits whatever rows stand beside it, so only the positions a round can reach
    are projected. The library picks its kernel by the number of rows, with other last bits: there it gets the whole
    block, as the Python draft gives it."""
    batch, whole = hidden.shape[:2]
    if (
        isinstance(head, AffineWeight) and own_head.available()
        and own_head.applies(hidden, head.codes, head.scales, head.biases, bits=head.bits, group_size=head.group_size)
    ):
        return max(needed, ceil(max(own_head.MIN_ROWS, own_head.resolved_min_rows()) / batch))
    return whole


def _forward(drafter, embed, head, inputs, *, positions_to_score, use_metal):
    """Dynamic positions, ring cursors, anchors and every slot's K/V are replay inputs."""
    ids, positions, metadata, params = inputs[:4]
    batch, block = ids.shape
    cap = inputs[4].shape[2]
    x = embed(ids).astype(drafter.hidden_norm.dtype)
    masks = {}
    for i, layer in enumerate(drafter.layers):
        key = (layer.layer_type, layer.window)
        if key not in masks:
            masks[key] = _build_ring_block_mask(
                layer.layer_type, cap, layer.window, block, positions, metadata, x.dtype,
                bsz=batch, use_metal=use_metal,
            )
        start = 4 + 2 * i * batch
        k = mx.concatenate(inputs[start:start + batch], axis=0)
        v = mx.concatenate(inputs[start + batch:start + 2 * batch], axis=0)
        x = layer.forward_block_ring(x, k, v, positions, masks[key], use_metal=use_metal)
    # Preserve the full diffusion block and the small selector projection's reduction order.
    hidden = mx.fast.rms_norm(x, drafter.norm, drafter.cfg.rms_norm_eps)[:, 1:, :]
    asked = _head_positions(hidden, head, positions_to_score)
    logits = drafter.draft_logits(hidden[:, :asked], head)[:, :positions_to_score]
    selector = drafter.selector
    ids_top, unary = topk_logits_sharded(logits, selector.top_k, use_metal=use_metal)
    projection = selector.hidden_projection(hidden)[:, :positions_to_score]
    if use_metal:
        packed = _selector_edges_packed(
            ids_top, unary, projection, selector.pred_codebook,
            selector.succ_codebook, ids[:, 0], params, selector.softcap_mode,
        )
    else:
        # CPU parity uses the same batched entrypoint and physical ring geometry.
        initial, edges = selector_edge_scores_batch(
            ids_top, unary, projection, selector.pred_codebook, selector.succ_codebook, ids[:, 0],
            softcap=selector.softcap, softcap_mode=selector.softcap_mode,
            edge_weight=float(params[1].item()), use_metal=False,
        )
        packed = mx.concatenate([
            initial[:, None, :], edges.reshape(batch, -1, ids_top.shape[-1]),
        ], axis=1)
    return [ids_top, unary, packed]


def replay_draft_batch(
    drafter, embed, target_head, anchors, ctxs, *, edge_weight, use_metal,
    max_positions=None, replay=None,
):
    """Return the lattice through the normal record/check/replay policy, or decline before recording."""
    batch = len(anchors)
    selector = drafter.selector
    if selector is None or not 1 <= selector.top_k <= 16:
        return None
    if (selector.pred_codebook.dtype not in (mx.bfloat16, mx.float16, mx.float32)
            or selector.pred_codebook.dtype != selector.succ_codebook.dtype):
        return None
    rows = min(selector.pred_codebook.shape[0], selector.succ_codebook.shape[0])
    if rows < drafter.cfg.effective_vocab_size or any(not 0 <= a < rows for a in anchors):
        raise ValueError("Inkling draft selector codebook does not cover the vocabulary and anchors")
    cap = ctxs[0].capacity
    dtype = drafter.hidden_norm.dtype
    shape = (1, drafter.cfg.num_key_value_heads, cap, drafter.cfg.head_dim)
    layers = len(drafter.layers)
    if any(c.capacity != cap or len(c._keys) != layers or len(c._values) != layers for c in ctxs):
        return None
    buffers = [c._keys for c in ctxs] + [c._values for c in ctxs]
    rings = [bufs[i] for i in range(layers) for bufs in buffers]
    if any(buf is None or buf.shape != shape or buf.dtype != dtype for buf in rings):
        return None

    started = perf_counter()
    head = drafter.draft_unembed if drafter.draft_unembed is not None else target_head
    block = drafter.cfg.block_size
    m = block - 1 if max_positions is None else min(block - 1, max(1, int(max_positions)))
    geometry = ("batch", batch, block, m, cap, str(dtype), id(head), id(embed))
    if replay is None and use_metal:
        replay = draft_site(drafter)
    ticket = None
    ids = mx.array([[a] + [drafter.mask_token_id] * (block - 1) for a in anchors], dtype=mx.int32)
    inputs = [
        ids,
        mx.array([c.logical_len for c in ctxs], dtype=mx.int32),
        mx.array([[c.base_pos, c.stored, c.write_idx] for c in ctxs], dtype=mx.int32),
        mx.array([float(selector.softcap or 0.0), edge_weight], dtype=mx.float32),
        *rings,
    ]
    if replay is not None and not replay.declined() and replay.plan(geometry, family=geometry):
        # Only the loaded target's embedding and head are external to the drafter.
        bindings = getattr(drafter, "_batch_pins", None)
        if bindings is None or bindings[:2] != (id(embed), id(head)):
            embed_pins = _extract_weight_arrays(embed)
            if not embed_pins:
                return None
            bindings = (id(embed), id(head), embed_pins + _extract_weight_arrays(head))
            object.__setattr__(drafter, "_batch_pins", bindings)
        object.__setattr__(drafter, "_replay_extra_pins", bindings[2])
        ticket = replay.begin(geometry, inputs, planned=True, started=started)
    native = ticket is not None and ticket.native
    try:
        outputs = ticket.outputs if native else _forward(
            drafter, embed, head, inputs, positions_to_score=m, use_metal=use_metal,
        )
    except BaseException as exc:
        if ticket is not None:
            ticket.abandon("forward_error", repr(exc))
        if isinstance(exc, GroupRefused):
            return None
        raise
    if ticket is not None:
        ticket.finish(outputs)

    reason = None
    if not native:
        reason = replay.last_decline if replay is not None else "cpu_or_metal_off"
        if ticket is not None:
            reason = ticket.reason or ticket.kind
        drafter._record_draft_decline(reason)
    counter = "_draft_replay_native_rounds" if native else "_draft_replay_mlx_rounds"
    object.__setattr__(drafter, counter, int(getattr(drafter, counter, 0)) + 1)
    route = "native" if native else "mlx"
    object.__setattr__(drafter, "_draft_replay_last_route", f"draft_batch_{route}_b{batch}")
    object.__setattr__(drafter, "_draft_replay_last_decline", reason)
    # Read the three compact replay outputs together. Slice the packed score
    # table on the host, without attaching new MLX operations to a native ticket.
    mx.eval(*outputs)
    candidates, unary, scores = map(np.asarray, outputs)
    k = candidates.shape[-1]
    edges = scores[:, 1:].reshape(batch, m - 1, k, k)
    return [CandidateLattice(candidates[i], unary[i], scores[i, 0], edges[i], int(anchors[i]))
            for i in range(batch)]
