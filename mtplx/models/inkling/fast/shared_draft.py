"""Several streams' DSpark proposals with the drafter's weights read once (the shared round's drafter).

``draft_glue.propose`` proposes one stream's tokens: its 8-slot block (the anchor and seven masks) through the drafter's
three blocks, the vocabulary head over the first k rows, then k Markov steps that draw the proposals. Here the blocks
and the head run once for every stream of a shared round:

* the streams' 8-row blocks side by side in one panel: every product the row-stable panel projection (``projection``'s
  kernel, in launches of up to ``CHUNK_ROWS`` rows: a row's sums never depend on how many rows ride with it), the norms
  and the gate per row as before, each stream's attention over its own drafter history with its own rotary offset (its
  solo launch);
* the vocabulary head over every stream's k rows in one launch (each row MLX's one-row product, as for one stream);
* then each stream's own Markov steps and draws (its seed, its positions, its temperature), the solo statements.

Exactness: class A against each stream's ``draft_glue.propose``, checked on the first use of each stream count on this
Mac, bit for bit (proposals, law rows, stats and draft confidence); a count that disagrees is refused for the process
(counted ``shared.draft.refused.n<N>``) and its streams propose one at a time. Passed checks are kept in the loaded
pack's proof book (``fast.proofs``, kind ``draft``). ``MTPLX_INKLING_SHARED_DRAFT=0`` keeps every stream's own
proposals.
"""

from __future__ import annotations

import os

import mlx.core as mx

from . import proofs
from .routes import count

#: Rows one panel projection launch carries (each thread holds a sum per row).
CHUNK_ROWS = max(1, int(os.environ.get("MTPLX_INKLING_SHARED_DRAFT_ROWS", "16")))
#: The drafter head's rows go in whole multiples of this (zero rows after the real ones).
HEAD_ROWS = 8


def enabled():
    return os.environ.get("MTPLX_INKLING_SHARED_DRAFT", "on").strip().lower() not in ("0", "off", "false", "no")


def _panel(x2, weight):
    """``projection``'s row-stable panel kernel on ``x2`` (rows, K) against ``weight`` (O, K): the template it
    takes for a 2 to 8 row panel, at this row count."""
    from ..projection import _panel_kernel

    outputs, width = weight.shape
    rows = int(x2.shape[0])
    lanes = 4 if width <= 64 else 32
    parts = 8 if width > 64 and width >= 16 * outputs else 1
    dtype = x2.dtype if x2.dtype == weight.dtype else mx.float32
    return _panel_kernel()(
        inputs=[x2, weight],
        template=[("ROWS", rows), ("WIDTH", width), ("OUTPUTS", outputs), ("LANES", lanes), ("PARTS", parts),
                  ("OUT", dtype)],
        grid=(outputs * lanes * parts, 1, 1),
        threadgroup=(lanes * parts if parts > 1 else 128, 1, 1),
        output_shapes=[(rows, outputs)],
        output_dtypes=[dtype],
    )[0]


def wide_linear(x, weight):
    """Every row of ``x`` (1, R, K) times ``weight`` (O, K) transposed, each row with the panel projection's sums,
    in launches of at most ``CHUNK_ROWS`` rows; None where the panel kernel does not serve (stored codes, a type)."""
    from ..precision import AffineWeight

    if isinstance(weight, AffineWeight) or weight.ndim != 2 or x.shape[-1] != weight.shape[1]:
        return None
    if x.dtype not in (mx.bfloat16, mx.float16, mx.float32) or weight.dtype not in (mx.bfloat16, mx.float16,
                                                                                    mx.float32):
        return None
    flat = x.reshape(-1, x.shape[-1])
    rows = int(flat.shape[0])
    parts = [_panel(flat[a:min(a + CHUNK_ROWS, rows)], weight) for a in range(0, rows, CHUNK_ROWS)]
    out = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    return out.reshape(*x.shape[:-1], weight.shape[0])


class _Refused(Exception):
    pass


def _linear(x, weight):
    out = wide_linear(x, weight)
    if out is None:
        raise _Refused("projection")
    return out


def _block(blk, hidden, residual, views, index, width):
    """``draft_glue.block`` for the streams' blocks side by side (each ``width`` rows)."""
    from . import draft_glue as glue

    dim = blk.cfg["head_dim"]
    eps = blk.cfg["rms_norm_eps"]
    if residual is None:
        x = blk.normalize(hidden, "input_layernorm").astype(hidden.dtype)
        carried = hidden
    else:
        x, carried = glue.add_norm(hidden, residual, blk.w["input_layernorm.weight"], eps)

    def rows_of(name):  # the heads in the projection's own layout (1, R, H, D)
        return _linear(x, blk.w["self_attn." + name + "_proj.weight"]).reshape(*x.shape[:2], -1, dim)

    q_all = blk.normalize(rows_of("q"), "self_attn.q_norm")
    k_all = blk.normalize(rows_of("k"), "self_attn.k_norm")
    v_all = rows_of("v")
    outs = []
    for s, view in enumerate(views):
        a, b = s * width, (s + 1) * width
        q = blk.rotate(q_all[:, a:b].transpose(0, 2, 1, 3), view.offset)
        k = blk.rotate(k_all[:, a:b].transpose(0, 2, 1, 3), view.offset)
        window = view.windows[index]
        outs.append(glue.attention(q, view.keys[index], view.values[index], k, v_all[:, a:b],
                                   view.count if window else view.length, view.newest, ring=bool(window)))
    out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
    attn = _linear(out, blk.w["self_attn.o_proj.weight"])
    y, carried = glue.add_norm(carried, attn, blk.w["post_attention_layernorm.weight"], eps)
    gate = _linear(y, blk.w["mlp.gate_proj.weight"])
    up = _linear(y, blk.w["mlp.up_proj.weight"])
    return _linear(glue.gate_act(gate, up), blk.w["mlp.down_proj.weight"]), carried


def _markov(drafter, target, h, base, view, count_, *, anchor, dtype, position, seed, temperature, cap, params):
    """``draft_glue.propose``'s steps after the head for one stream: its statements, its arrays."""
    from ..model import linear
    from . import round as fast_round
    from .draft_glue import markov_input, markov_update
    from .matvec import matvec

    greedy = not temperature or temperature <= 0
    rank = drafter.cfg["markov_rank"]
    weights = drafter.markov["rnn_proj.weight"].astype(mx.float32)
    inputs = mx.concatenate([h, mx.broadcast_to(view.last, h.shape)], axis=-1)
    conditioned = linear(inputs.astype(mx.float32), weights[:, 2 * rank :]) + drafter.markov[
        "rnn_proj.bias"
    ].astype(mx.float32)
    folded = drafter.fold(target.unembed)

    start = position.astype(mx.uint32).reshape(())
    state = fast_round._const([[0.0] * rank], dtype)
    one = fast_round._const(1.0, dtype)
    prev = anchor.astype(mx.int32).reshape(1, 1).reshape(1)
    table = drafter.markov["markov_w1.weight"]
    picks, laws, stats, confidence = [], [], [], []
    for i in range(count_):
        step_in = markov_input(state, table, prev)
        update = matvec(step_in, weights, cols=2 * rank)
        state, signal = markov_update(update, conditioned[:, i], state, one)
        bias = matvec(signal, folded, cols=folded.shape[1] - 1, bias_col=folded.shape[1] - 1)
        scores = base[:, i] + bias
        if greedy:
            law, st = fast_round.law_rows(scores, temperature=None, cap=0.0, write=True)
        else:
            law, st = fast_round.law_rows(scores, temperature=temperature, cap=cap, params=params)
        token, lse = fast_round.sample_rows(law, st, positions=start.reshape(1), seed=seed,
                                            purpose=fast_round.PURPOSE_DRAFT, greedy=greedy, offset=i)
        prev = token
        picks.append(token)
        laws.append(law)
        stats.append(st)
        if not greedy:
            confidence.append((mx.take_along_axis(law, token[:, None], axis=1)[:, 0] - lse[:, 0]) - lse[:, 1])
    ids = mx.concatenate(picks)
    law = fast_round.DraftLaw(mx.concatenate(laws), mx.concatenate(stats), point_mass=greedy,
                              log_q=mx.concatenate(confidence) if confidence else None)
    return ids, law


def _propose(drafter, target, plans):
    from ..precision import AffineWeight
    from .qproduct import STREAM_TYPES, affine_product
    from .step import embed as fast_embed

    width = drafter.width
    n = len(plans)
    anchors = mx.concatenate([p.anchor.astype(mx.int32).reshape(1) for p in plans]).reshape(1, n)
    embeds = fast_embed(target, anchors)
    masks = mx.broadcast_to(drafter.mask, (1, width - 1, embeds.shape[-1]))
    h = mx.concatenate([part for s in range(n) for part in (embeds[:, s:s + 1], masks)], axis=1)
    residual = None
    views = [p.view for p in plans]
    for i, blk in enumerate(drafter.blocks):
        h, residual = _block(blk, h, residual, views, i, width)
    from .draft_glue import add_norm

    normed = add_norm(h, residual, drafter.output_norm, drafter.cfg["rms_norm_eps"])[0]
    mine = [normed[:, s * width + 1 : s * width + 1 + p.k] for s, p in enumerate(plans)]
    rows = mx.concatenate(mine, axis=1)
    # The head's launch is built per row count: the rows go in whole multiples of HEAD_ROWS (zero rows after them,
    # dropped after), so a handful of counts serve every mix of proposal counts. A row's product does not depend on
    # the rows beside it.
    real = int(rows.shape[1])
    padded = -(-real // HEAD_ROWS) * HEAD_ROWS
    if padded > real:
        rows = mx.concatenate([rows, mx.zeros((1, padded - real, rows.shape[-1]), rows.dtype)], axis=1)
    base = None
    if isinstance(target.unembed, AffineWeight):
        try:
            if rows.dtype in STREAM_TYPES:
                base = affine_product(rows, target.unembed, widen=True)[..., : drafter.vocab]
            else:
                base = affine_product(rows.astype(mx.float32), target.unembed)[..., : drafter.vocab]
        except RuntimeError:
            raise _Refused("head")
    else:
        base = _linear(rows, target.unembed)[..., : drafter.vocab]
    base = base[:, :real]
    cap = target.config.get("final_logit_softcapping") or 0.0
    out, at = [], 0
    for p, h_s in zip(plans, mine):
        out.append(_markov(drafter, target, h_s, base[:, at:at + p.k], p.view, p.k, anchor=p.anchor,
                           dtype=embeds.dtype, position=p.position, seed=p.seed, temperature=p.t_draft, cap=cap,
                           params=p.draft_params))
        at += p.k
    return out


def _bits(a):
    return mx.contiguous(a).view({2: mx.uint16, 4: mx.uint32}[a.dtype.size])


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.shape == b.shape and a.dtype == b.dtype and bool(mx.array_equal(_bits(a), _bits(b)).item())


def _check(drafter, target, plans, got):
    from . import draft_glue

    for s, (p, (ids, law)) in enumerate(zip(plans, got)):
        want_ids, want_law = draft_glue.propose(drafter, target, p.anchor, p.view, p.k, position=p.position,
                                                seed=p.seed, temperature=p.t_draft, params=p.draft_params)
        mx.eval(ids, law.rows, law.stats, want_ids, want_law.rows, want_law.stats,
                *[x for x in (law.log_q, want_law.log_q) if x is not None])
        for name, a, b in (("ids", ids, want_ids), ("law", law.rows, want_law.rows),
                           ("stats", law.stats, want_law.stats), ("log_q", law.log_q, want_law.log_q)):
            if not _same(a, b):
                return False, f"stream {s} {name}"
        if law.point_mass != want_law.point_mass:
            return False, f"stream {s} point_mass"
    return True, None


def propose_streams(drafter, target, plans, book=None):
    """Each plan's ``(ids, DraftLaw)`` as its ``draft_glue.propose`` gives it, the blocks and the head shared; or None
    where the shared drafter does not serve these streams (counted). ``book``: the loaded pack's proof book
    (``proofs.book_for(rt)``; none given, the process's memory book)."""
    n = len(plans)
    if not enabled() or n < 2:
        return None
    book = book or proofs.memory_book()
    known = book.verdict("draft", n)
    if known is False:
        count(f"shared.draft.declined.refused_n{n}")
        return None
    try:
        got = _propose(drafter, target, plans)
    except _Refused as why:
        count(f"shared.draft.declined.{why}")
        return None
    if known is None:
        ok, why = _check(drafter, target, plans, got)
        book.record("draft", n, ok)
        count(f"shared.draft.{'proved' if ok else 'refused'}.n{n}")
        if not ok:
            print(f"[mtplx] inkling: the shared drafter for {n} streams disagreed with each stream alone ({why}); "
                  f"their proposals are drawn one stream at a time", flush=True)
            return None
    count(f"shared.draft.n{n}")
    return got


__all__ = ["CHUNK_ROWS", "enabled", "propose_streams", "wide_linear"]
