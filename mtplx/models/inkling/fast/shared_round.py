"""Several streams' DSpark rounds as one shared round: each stream's proposals, one shared verify, each stream's
decision.

``round_program.serve`` serves one stream's round (proposals, verify, decision) as one native program. Here the
round requests of several streams at one boundary are served together: each stream's drafter proposes from its own
history (the same function the solo round runs), the verify of every stream's panel is one shared step
(``fast.shared.decode_streams``: one set of launches carries all their rows), and each stream's decision is its own
(its seed, position, temperature and draft law), all in one MLX graph evaluated once. Each stream gets the
``round_program.Round`` its solo call would have returned (deciding: the body commits the kept rows the stock way),
with route "shared".

Exactness: class A against each stream's solo round. The decision is the solo round's own function on the stream's
own arrays; the drafter is too, or ``shared_draft.propose_streams`` (the streams' blocks and head in one pass, proved
against each stream's own proposals on first use); the verify is ``decode_streams``, checked on its first use of each width
against every stream's ``decode_panel`` bit for bit (``fast.shared.check``); a width that disagrees is refused for
the process and its rounds are served one stream at a time (counted ``shared.decline.<reason>``).
"""

from __future__ import annotations

import os
import time

import mlx.core as mx

from ..launch_limits import GroupRefused
from . import proofs
from . import round as fast_round
from . import shared
from . import shared_draft
from . import shared_site
from .routes import count


def enabled():
    """The shared round: off unless ``MTPLX_INKLING_SHARED_ROUND=1``. Off, streams in company take turns: every
    stream's round alone, one after another, exact by construction. It is exact on (every stream equal to its solo run
    for the same seed) but not yet ahead: it comes on by default only when a rested, interleaved pair through
    ``mtplx serve`` shows it flat or better at every N it serves, a fresh server's first pass included. One stream alone
    never reaches it (``streams.run_round`` serves a lone stream its solo round); with company each shape's first use
    is proved against every stream's own step before it serves."""
    return os.environ.get("MTPLX_INKLING_SHARED_ROUND", "off").strip().lower() in ("1", "on", "true", "yes")


def unseeded_flexible_enabled():
    """Whether a sampled request whose seed the server drew may have its rounds cut to fewer proposals in company
    (``RoundRequest.flexible == "unseeded"``): the same output law, other tokens than a solo run would draw (class
    B). Off unless ``MTPLX_INKLING_PLAIN_UNSEEDED=1`` (the founder's decision)."""
    return os.environ.get("MTPLX_INKLING_PLAIN_UNSEEDED", "off").strip().lower() in ("1", "on", "true", "yes")


def flexible_mode():
    """How flexible rounds are cut in company: ``auto`` (default: the counts that give the most expected tokens a
    ms across the boundary), ``plain`` (no proposals: one row a stream), ``off`` (never cut).
    ``MTPLX_INKLING_FLEXIBLE_DEPTH``."""
    mode = os.environ.get("MTPLX_INKLING_FLEXIBLE_DEPTH", "auto").strip().lower()
    return mode if mode in ("auto", "plain", "off") else "auto"


class _Plan:
    """One stream's part of a shared round, built from its ``RoundRequest`` (or its ``VerifyRequest``: a copy-lane
    round's block, verified only)."""

    __slots__ = ("request", "state", "view", "k", "anchor", "position", "seed", "t_target", "t_draft", "params",
                 "draft_params", "greedy", "draft_greedy", "block")


def _decline(reason):
    count(f"shared.decline.{reason}")
    return None


def _plan(rt, request):
    """The stream's state and drafter view prepared as ``round_program.serve`` prepares them, or a reason."""
    from .decoder import fast_mode
    from .round_program import MAX_PROPOSALS, draft_inputs
    from .state import DecodeState
    from mtplx.engine import runtime as engine_runtime

    k = int(request.proposals)
    if request.commit:
        return None, "committing_round"
    if getattr(request, "filters", None) is not None or getattr(request, "draft_filters", None) is not None:
        return None, "filtered_law"
    if fast_mode() in ("off", "0", "stock", "reference"):
        return None, "fast_off"
    if engine_runtime.mode() == "0":
        return None, "engine_off"
    if getattr(request, "block", None) is not None:
        # A copy-lane round: its block verified beside the others, its decision and commit the body's own.
        cache = request.cache
        why = rt.fast.decline(k + 1, cache)
        if why is not None:
            return None, f"copy_{why}"
        state = DecodeState(rt.model, cache[: rt.trunk_entries])
        state.prepare()
        plan = _Plan()
        plan.request, plan.state, plan.view, plan.k = request, state, None, k
        block = request.block
        plan.block = (block if isinstance(block, mx.array) else mx.array(block)).reshape(-1).astype(mx.int32)
        return plan, None
    if rt.drafter is None:
        return None, "no_drafter"
    # No proposals: a plain step of the anchor (a flexible round its driver cut to none).
    if not 0 <= k <= MAX_PROPOSALS:
        return None, "proposals"
    cache = request.cache
    why = rt.fast.decline(k + 1, cache)
    if why is not None:
        return None, f"step_{why}"
    state = DecodeState(rt.model, cache[: rt.trunk_entries])
    state.prepare()
    view = None
    if k:
        view, draft_in = draft_inputs(rt.drafter, cache[rt.trunk_entries:], state.length)
        if view is None:
            return None, draft_in
    plan = _Plan()
    plan.request, plan.state, plan.view, plan.k = request, state, view, k
    plan.block = None
    plan.anchor = mx.array([int(request.anchor)], mx.int32)
    plan.position = mx.array(int(request.position), mx.uint32)
    plan.seed = fast_round._seed_words(request.seed)
    plan.t_target = float(request.temperature or 0.0)
    plan.t_draft = float(request.draft_temperature or 0.0)
    plan.greedy, plan.draft_greedy = plan.t_target <= 0, plan.t_draft <= 0
    cap = rt.model.config.get("final_logit_softcapping") or 0.0
    plan.params = None if plan.greedy else fast_round.law_params(k + 1, plan.t_target)
    plan.draft_params = None if plan.draft_greedy else fast_round.law_params(1, plan.t_draft, cap)
    return plan, None


def serve(rt, requests, *, wait=True):
    """Serve the round requests of several streams (``generation.RoundRequest``, each from its own stream's
    context) as one shared round. Returns one ``round_program.Round`` per request (for a ``VerifyRequest``, a copy
    round's verify: the ``(rows, features, pending)`` its own ``rt.verify`` returns), or None when the shared round
    does not serve this set (counted; the caller serves each request alone). ``wait=False`` (a shape already
    proved): the round's arrays are handed to the GPU and not waited for (each body's packet read waits), so a
    caller can start the next group's round under this one's host work."""
    from .decoder import FastPending, stage_spec
    from .round_program import Round, draft_kernel_on, propose
    from .step import stages_for
    from . import draft_glue

    if not enabled():
        return _decline("disabled")
    if len(requests) < 2:
        return _decline("one_stream")
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        return _decline("device")
    spec = stage_spec()
    widths = [int(r.proposals) + 1 for r in requests]
    rows = sum(widths)
    key = shared.key_of(widths)
    if rows > shared.max_rows():
        return _decline("dispatch_cap")
    why = shared.reason(rt.model, spec, rows)
    if why is not None:
        return _decline(why)
    book = proofs.book_for(rt)
    known = shared.verdict(key, book)
    if known is False:
        return _decline(f"refused_r{rows}")
    plans = []
    planned_at = time.perf_counter()
    for request in requests:
        plan, why = _plan(rt, request)
        if plan is None:
            return _decline(why)
        plans.append(plan)
    started = time.perf_counter()
    phases = {"plan": started - planned_at}
    model, drafter = rt.model, rt.drafter
    stages = rt.fast._stages.get(spec) or stages_for(spec)
    proposer = draft_glue.propose if draft_glue.enabled() and draft_kernel_on() else propose
    # The drafting streams' blocks and head in one pass where the shared drafter serves them (``shared_draft``:
    # each stream's proposals and law as its own call gives them, proved on first use), else one stream at a time.
    drafting = [p for p in plans if p.k > 0 and p.block is None]
    together = (shared_draft.propose_streams(drafter, model, drafting, book=book)
                if len(drafting) > 1 and proposer is draft_glue.propose else None)
    together = iter(together) if together is not None else None
    blocks, laws, ids = [], [], []
    for p in plans:
        if p.block is not None:
            ids.append(None)
            laws.append(None)
            blocks.append(p.block)
            continue
        if p.k == 0:
            ids.append(mx.zeros((0,), mx.int32))
            laws.append(None)
            blocks.append(p.anchor.reshape(1))
            continue
        if together is not None:
            proposed, law = next(together)
        else:
            proposed, law = proposer(drafter, model, p.anchor, p.view, p.k, position=p.position, seed=p.seed,
                                     temperature=p.t_draft, params=p.draft_params)
        ids.append(proposed)
        laws.append(law)
        blocks.append(mx.concatenate([p.anchor.reshape(1), proposed]))
        # Each drafter starts on the GPU while Python builds the next one and the shared verify.
        mx.async_eval(blocks[-1])
    phases["draft"] = time.perf_counter() - started
    try:
        mark = time.perf_counter()
        result = shared_site.decode(rt, blocks, [p.state for p in plans], spec)
        phases["verify_build"] = time.perf_counter() - mark
        if known is None:
            wait = True
            from . import engine_site

            def solo(ids, state):
                # each stream's own step as the solo round serves it (its native program where live)
                return engine_site.decode(rt.fast, ids, state, stages, spec)

            ok, why = shared.check(model, blocks, [p.state for p in plans], stages, result, solo=solo)
            shared.record_verdict(key, ok, why, book)
            if not ok:
                return _decline(f"refused_r{rows}")
        per_stream = shared.split(*result)
        packets = []
        for p, (logits, _caps, _deltas), proposed, law in zip(plans, per_stream, ids, laws):
            packets.append(None if p.block is not None else
                           fast_round.decide(logits[0], proposed, position=p.position, seed=p.seed,
                                             temperature=p.t_target, draft=law, params=p.params))
        mark = time.perf_counter()
        (mx.eval if wait else mx.async_eval)([x for x in packets if x is not None], blocks,
                                             [s[0] for s in per_stream], [s[1] for s in per_stream],
                                             [[d.arrays() for d in s[2]] for s in per_stream])
        phases["eval_wait" if wait else "submit"] = time.perf_counter() - mark
    except (ValueError, GroupRefused) as exc:
        # The GPU refused a launch's thread group at this width (``launch_limits`` refuses at the call; MLX checks
        # when the launch is encoded): nothing was written to any stream; this shape is refused and shared steps
        # carry fewer rows from now on, these rounds alone.
        if not shared.dispatch_refused(exc):
            raise
        shared.record_dispatch_refusal(rows, str(exc), key, book)
        return _decline("dispatch_refused")
    count(f"shared.round.n{len(plans)}")
    count("shared.rows", rows)
    copies = sum(1 for p in plans if p.block is not None)
    if copies:
        count("shared.copy_rounds", copies)
    rounds = []
    panel = result[2]
    for p, (logits, captures, deltas), block, packet, (start, _stop) in zip(plans, per_stream, blocks, packets,
                                                                             result[3].slices):
        pending = FastPending(p.state, deltas, p.k + 1)
        # The whole panel's deltas and this stream's first row in them: a driver may commit the streams of this
        # step together (``fast.shared_commit``).
        pending.panel = (panel, start)
        if p.block is not None:
            # A copy round's verify, as ``FastDecoder.verify`` returns it.
            rounds.append((logits[0], captures, pending))
            continue
        rounds.append(Round(block, logits[0], captures, pending, packet, False, "shared"))
    _LAST.update(streams=len(plans), rows=rows, seconds=time.perf_counter() - started, phases=phases)
    return rounds


_LAST: dict = {"streams": 0, "rows": 0, "seconds": 0.0, "phases": {}}


def last():
    return dict(_LAST)


__all__ = ["enabled", "flexible_mode", "last", "serve", "unseeded_flexible_enabled"]
