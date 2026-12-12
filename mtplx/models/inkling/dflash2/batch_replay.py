"""One replayable draft graph across independent fixed-capacity Inkling windows."""

from __future__ import annotations

import os
from time import perf_counter

import mlx.core as mx

from ..launch_limits import GroupRefused
from .kernels import _selector_edges_packed, topk_logits_sharded
from .model import DRAFT_REPLAY_ENV, _build_ring_block_mask, _extract_weight_arrays, draft_site


def batch_draft_candidate() -> bool:
    # Keep the existing single-stream default. Qualify the new shapes separately.
    return os.getenv(DRAFT_REPLAY_ENV, "").strip().lower() in {"1", "on", "true", "force"}


def _forward(drafter, embed, head, inputs, *, use_metal):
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
    hidden = mx.fast.rms_norm(x, drafter.norm, drafter.cfg.rms_norm_eps)[:, 1:, :]
    logits = drafter.draft_logits(hidden, head)
    selector = drafter.selector
    if use_metal:
        ids_top, unary = topk_logits_sharded(logits, selector.top_k)
        packed = _selector_edges_packed(
            ids_top, unary, selector.hidden_projection(hidden), selector.pred_codebook,
            selector.succ_codebook, ids[:, 0], params, selector.softcap_mode,
        )
    else:
        # CPU parity uses the same batched entrypoint and physical ring geometry.
        scores = selector.score_lattice_batch(
            hidden, logits, ids[:, 0], edge_weight=float(params[1].item()), use_metal=False,
        )
        ids_top, unary = scores["candidates"], scores["unary"]
        packed = mx.concatenate([
            scores["scores0"][:, None, :],
            scores["scores_edges"].reshape(batch, -1, ids_top.shape[-1]),
        ], axis=1)
    return [ids_top, unary, packed]


def replay_draft_batch(drafter, embed, target_head, anchors, ctxs, *, edge_weight, use_metal, replay=None):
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
    geometry = ("batch", batch, block, cap, str(dtype), id(head), id(embed))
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
            bindings = (id(embed), id(head), _extract_weight_arrays(embed) + _extract_weight_arrays(head))
            object.__setattr__(drafter, "_batch_pins", bindings)
        object.__setattr__(drafter, "_replay_extra_pins", bindings[2])
        ticket = replay.begin(geometry, inputs, planned=True, started=started)
    native = ticket is not None and ticket.native
    try:
        outputs = ticket.outputs if native else _forward(drafter, embed, head, inputs, use_metal=use_metal)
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
    candidates, unary, scores = outputs
    _, m, k = candidates.shape
    return dict(candidates=candidates, unary=unary, scores0=scores[:, 0],
                scores_edges=scores[:, 1:].reshape(batch, m - 1, k, k))
