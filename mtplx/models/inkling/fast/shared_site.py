"""The shared verify step (``shared.decode_streams``) as a replay site of the native engine.

A shared step is a pure function of arrays, like the solo step (``engine_site``): the panel's token ids ``(R,)``, the
row map and each row's position ``(R,)``, each stream's committed tokens, window row count and newest slot ``(S,)``,
then per stream and visit its committed keys, values and four convolution tails. It reads them and writes nothing;
it returns the logits, the drafter's captures and each visit's own rows for the whole panel, which ``shared.split``
cuts into each stream's part and each stream's decision and commit use as they use its solo step's.

That is what the native engine replays. The Python work of building one shared step's graph was the round's largest
cost with company (``k1-shared-speed-1`` and ``k1-speed3-s``: 65 to 130 ms of graph building a call at 4 to 8 streams
while the GPU sat idle half the time). The first calls of a geometry run on MLX; one is recorded (every Metal launch
of its evaluation); the next is replayed beside the MLX path and every output compared bit for bit; from then on the
program serves: the launches are encoded from compiled code, Python builds no graph. The MLX path stays the reference
and the fallback for every geometry whose program is not live, and every call is counted with its route
(``shared.native.r<R>``, ``shared.mlx.<reason>``, ``shared.engine_decline.<reason>``).

A geometry is the panel's rows and its streams' rows per attention launch group (one group of up to
``streams_attend.STREAMS_A_LAUNCH`` streams: every row's stream and place come from the row map, an input, so how the
rows split among the streams of a group is not part of the program); where a visit takes each stream's own attention
launches (``shared.streams_attend_enabled`` off, or declined for the pack) every stream's width is. Plus the lane set,
the captures and the pack. The engine adds the inputs' layout: each stream's global bank capacity.

Exactness: the program is checked bit for bit against the MLX path on its first replay (the engine's own check), and
the MLX path of every shape is checked against every stream's ``decode_panel`` on its first use (``shared.check``,
made by ``shared_round.serve`` before any program of that shape exists). So a replayed shared step gives every stream
its own solo step's bits (class A).

Off unless ``MTPLX_INKLING_SHARED_NATIVE=1`` until its GPU proof (off: the shared step's graph built in Python every
call, as before).
"""

from __future__ import annotations

import os
import time
from typing import Any

import mlx.core as mx

from mtplx.engine import runtime as engine_runtime
from mtplx.engine import sites
from mtplx.engine.site import load_early

from . import engine_site, shared, streams_attend
from .routes import capture_counts, count, stage_paths

load_early()

NAME = "inkling.shared"
_ATTRIBUTE = "_mtplx_inkling_shared_site"


def enabled() -> bool:
    """The shared step replayed by the native engine: off unless ``MTPLX_INKLING_SHARED_NATIVE=1``."""
    return os.environ.get("MTPLX_INKLING_SHARED_NATIVE", "off").strip().lower() in ("1", "on", "true", "yes")


def site(rt: Any):
    """The process's shared-step site for this runtime (made on first use)."""
    replay = getattr(rt, _ATTRIBUTE, None)
    if replay is None:
        replay = sites.site_for(
            rt, _ATTRIBUTE, NAME,
            weights=engine_site._weights, pin_operands=True, names=engine_site._named_weights,
            output_names=engine_site._output_name,
            # The step only reads its inputs (each stream's history and tails are read in place).
            fence_strided=False,
        )
        replay.pin_before_each_recording(engine_site.weight_tables)
    return replay


def step_inputs(states, ids, widths):
    """``(arrays, inputs)`` for one call, or ``(None, reason)``.

    ``arrays`` is ``(seg, pos_rows, pos, count, newest, wcaps, gcaps)`` (``shared.Segments``); ``inputs`` the
    program's inputs in order: ``ids``, those seven, then per stream and visit its keys, values and four tails.
    Every stream's window visits must share one newest slot and one ring capacity, and its global visits one bank
    capacity (they grow together); otherwise the step is not one program (declined)."""
    pos, cnt, new, wcap, gcap = [], [], [], [], []
    for st in states:
        newest = ring = bank = None
        for visit, local in enumerate(st.local):
            kv = st.cache[2 * visit]
            if kv.keys is None:
                return None, "state_missing"
            held = int(kv.keys.shape[2])
            if not local:
                if bank is None:
                    bank = held
                elif held != bank:
                    return None, "bank_skew"
                continue
            slot = (kv._idx - 1) % st.window
            if newest is None:
                newest, ring = slot, held
            elif slot != newest or held != ring:
                return None, "ring_skew"
        pos.append(st.length)
        cnt.append(min(st.length, st.window))
        new.append(0 if newest is None else newest)
        wcap.append(0 if ring is None else ring)
        gcap.append(0 if bank is None else bank)
    seg = mx.array([(s << 16) | i for s, w in enumerate(widths) for i in range(w)], mx.uint32)
    pos_rows = mx.array([n + i for n, w in zip(pos, widths) for i in range(w)], mx.uint32)
    made = tuple(mx.array(v, mx.uint32) for v in (pos, cnt, new, wcap, gcap))
    inputs = [ids, seg, pos_rows, *made]
    for st in states:
        for visit in range(len(st.local)):
            kv, conv = st.cache[2 * visit], st.cache[2 * visit + 1]
            tails = conv.cache if hasattr(conv, "cache") else [conv[s] for s in range(4)]
            if kv.keys is None or any(t is None for t in tails):
                return None, "state_missing"
            inputs += [kv.keys, kv.values, *tails]
    if len({id(a) for a in inputs}) != len(inputs):
        # Two streams holding one array (a restore that shares a buffer): the program binds each input once.
        return None, "shared_input"
    return (seg, pos_rows, *made), inputs


def _attention_groups(model, states, widths):
    """The rows of each multi-stream attention launch group when every visit takes that attention, else None (then
    each stream's own attention launches run, and every width is part of the program)."""
    if len(widths) < 2 or not shared.streams_attend_enabled():
        return None
    rows = sum(widths)
    dtype = model.embed_tokens.weight.dtype
    local = states[0].local
    for window in {bool(v) for v in local}:
        visit = local.index(window)
        histories = [st.cache[2 * visit].keys for st in states]
        if streams_attend.reason(dtype, window, rows, histories) is not None:
            return None
    per = streams_attend.STREAMS_A_LAUNCH
    return tuple(sum(widths[g:g + per]) for g in range(0, len(widths), per))


#: How the last shared step of this process was served: "native", "recording", "verifying", "mlx" or "declined".
_LAST: dict[str, Any] = {"route": None, "reason": None, "rows": 0}
#: geometry -> the stage-path counts its recorded call took, counted again on each native replay.
_PATHS: dict = {}


def last_route() -> dict[str, Any]:
    return dict(_LAST)


def _note(route, reason, rows):
    _LAST["route"], _LAST["reason"], _LAST["rows"] = route, reason, rows


def decode(rt, blocks, states, spec, *, hand_over=True):
    """``shared.decode_streams(rt.model, blocks, states)``, replayed by the native engine when it can be: the same
    ``(logits, captures, deltas, segments)``."""
    model = rt.model
    widths = [int(b.shape[-1]) for b in blocks]
    rows = sum(widths)

    def mlx_path(reason, route="declined"):
        count(f"shared.engine_decline.{reason}" if route == "declined" else f"shared.mlx.{reason}")
        _note(route, reason, rows)
        return shared.decode_streams(model, blocks, states, hand_over=hand_over)

    if not enabled():
        return shared.decode_streams(model, blocks, states, hand_over=hand_over)
    reason = engine_site._unfit(spec)
    if reason is None and engine_runtime.mode() == "0":
        reason = "disabled"
    if reason is not None:
        return mlx_path(reason)
    replay = site(rt)
    if replay.declined():
        return mlx_path("unavailable")
    ids = blocks[0].reshape(-1) if len(blocks) == 1 else mx.concatenate([b.reshape(-1) for b in blocks])
    arrays, inputs = step_inputs(states, ids, widths)
    if arrays is None:
        replay.refuse(inputs)
        return mlx_path(inputs)
    groups = _attention_groups(model, states, widths)
    shape = ("groups", groups) if groups is not None else ("widths", tuple(widths))
    geometry = (rows, shape, spec, tuple(model.capture_ids), engine_site.identity(rt))
    started = time.perf_counter()
    if not replay.plan(geometry, family=geometry):
        reason = replay.last_decline or "declined"
        count(f"shared.mlx.{reason}")
        _note("mlx", reason, rows)
        return shared.decode_streams(model, None, states, ids=ids, widths=widths, arrays=arrays,
                                     hand_over=hand_over)
    ticket = replay.begin(geometry, inputs, planned=True, started=started)
    del inputs
    segments = shared.Segments(widths, [st.length for st in states], arrays)
    if ticket.native:
        outputs = ticket.outputs
        ticket.finish(outputs)
        count(f"shared.native.r{rows}")
        for name, n in _PATHS.get(geometry, {}).items():
            count(name, n)
        _note("native", None, rows)
        logits, captures, deltas = engine_site.unflatten(outputs, len(model.capture_ids))
        return logits, captures, deltas, segments
    # A recorded or checked call is one evaluation (no hand-over to the GPU while the graph is built).
    with capture_counts() as box:
        logits, captures, deltas, segments = shared.decode_streams(
            model, None, states, ids=ids, widths=widths, arrays=arrays,
            hand_over=hand_over and ticket.kind == "fallback")
    if ticket.kind == "record":
        _PATHS[geometry] = stage_paths(box)
    ticket.finish(engine_site.flatten(logits, captures, deltas))
    reason = ticket.reason or ticket.kind
    count(f"shared.mlx.{reason}")
    _note({"record": "recording", "verify": "verifying"}.get(ticket.kind, "mlx"), reason, rows)
    return logits, captures, deltas, segments


__all__ = ["NAME", "decode", "enabled", "last_route", "site", "step_inputs"]
