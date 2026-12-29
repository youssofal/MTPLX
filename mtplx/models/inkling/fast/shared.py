"""Several streams' verify panels as one step: one set of launches carries every stream's rows.

``decode_panel`` verifies one stream's panel of W rows against that stream's history. ``decode_streams`` verifies
the panels of several streams at once: their rows side by side in one panel of ``R = W_1 + ... + W_S`` rows (each
stream's rows contiguous, in the order given), so every launch that reads weights (the projections of stage A, the
output projection, the expert block, the frame's reads and the vocabulary head) reads them once for all streams.
What depends on a stream reads that stream's own state:

* attention: each stream's rows against its own rings and banks (one fused attention launch per stream and visit);
* the four short convolutions of a visit (key, value, attention, expert): each row takes its three earlier inputs
  from its own stream's panel rows or, before them, its own stream's committed tail;
* the global visits' position scale: each row's own position.

Exactness (class A against each stream's ``decode_panel``): every launch that reads weights serves any panel width
with a row's arithmetic independent of the width (the property the fast step already rests on: each row of a W-row
panel equals the one-row step), so a row's bits do not depend on which other rows ride with it; the four kernels
with per-stream reads are their solo texts with only the reads' addresses changed (``attn_input._PROJECT_STREAMS``,
``attn_output._SOURCE_STREAMS``, ``qproduct._OUTPUT_STREAMS``, ``experts.COMBINE_ROWS_STREAMS``). The first use of
each panel width on this Mac is also checked against every stream's ``decode_panel`` bit for bit (logits, captures
and every visit's delta); a width that disagrees is refused for the process (counted), and its rounds are served one
stream at a time. Passed checks are kept in the loaded pack's proof book (``fast.proofs``), so a later launch on the
same Mac, build and pack reads them instead of checking again.

Served only where the fast step serves every visit with its fused lanes (stage A, the fused attention, the fused
output or its stored-code form, the expert input read, the expert block) at the panel's width, up to ``MAX_ROWS``
rows; ``reason`` says why not otherwise.
"""

from __future__ import annotations

import os
from functools import lru_cache

import mlx.core as mx

from ..launch_limits import GroupRefused
from . import proofs, streams_attend
from .routes import count
from .state import VisitDelta


def streams_attend_enabled():
    """Each visit's attention for every stream in one launch pair (``streams_attend``; proved bit for bit against
    each stream's own launches, ``k1-attend-bits-1``: 11 of 11 cases, window and global, 2 to 16 streams). On unless
    ``MTPLX_INKLING_STREAMS_ATTEND=0`` (then one solo launch pair per stream and visit), and off for the process once
    this GPU refuses one of its launches' thread groups."""
    if _ATTEND_REFUSED:
        return False
    return os.environ.get("MTPLX_INKLING_STREAMS_ATTEND", "on").strip().lower() not in ("0", "off", "false", "no")


#: Set once this GPU refused a launch of ``streams_attend`` (issue #706's rule: a thread group above a pipeline's
#: limit): every later shared step takes each stream's own attention launches, which have their own routes.
_ATTEND_REFUSED: list = []

#: Rows one shared step carries: the fused stages' panel limit (attention per stream, the output launches, the
#: expert block's wide plan, the reads).
MAX_ROWS = 32


class Segments:
    """Where each stream's rows sit in the shared panel: ``slices`` (start, stop) per stream, ``seg`` the (R,)
    uint32 row map (stream << 16 | place in its panel), ``pos_rows`` each row's position (its stream's committed
    tokens plus its place in its panel).

    ``arrays`` (the native replay site, ``shared_site``): ``(seg, pos_rows, pos, count, newest, wcaps, gcaps)`` given
    as the call's inputs, the last five ``(S,)`` uint32 (each stream's committed tokens, its window rings' row count
    and newest slot, every window visit of a stream in step, and the rows its window rings and its global banks hold).
    Every integer a step reads then comes from them (a recorded program binds them per call: a small array made per
    call is no constant of a program); without them they are made here from the streams' lengths and buffers."""

    def __init__(self, widths, lengths, arrays=None):
        if len(widths) != len(lengths) or not widths:
            raise ValueError("one width and one committed length per stream")
        self.widths = [int(w) for w in widths]
        self.lengths = [int(n) for n in lengths]
        self.slices = []
        start = 0
        for w in self.widths:
            if not 1 <= w <= 0xFFFF:
                raise ValueError("a stream's panel holds 1 to 65,535 rows")
            self.slices.append((start, start + w))
            start += w
        self.rows = start
        self.streams = len(self.widths)
        self._given = None
        if arrays is None:
            self.seg = mx.array([(s << 16) | i for s, w in enumerate(self.widths) for i in range(w)], mx.uint32)
            self.pos_rows = mx.array([n + i for n, w in zip(self.lengths, self.widths) for i in range(w)],
                                     mx.uint32)
        else:
            self.seg, self.pos_rows, pos, count_rows, newest, wcaps, gcaps = arrays
            self._given = {"pos": pos, "length": pos, "count": count_rows, "newest": newest, "wcaps": wcaps,
                           "gcaps": gcaps}
        self._scalars = {}

    def scalar(self, stream, name, value):
        """A (1,) uint32 array holding ``value`` for one stream, made once a step (cut from the given arrays when
        the call has them: ``name`` "pos" or "length" the committed tokens, "count" and "newest" the rings')."""
        key = (stream, name, int(value))
        found = self._scalars.get(key)
        if found is None:
            if self._given is not None:
                found = self._given[name][stream:stream + 1]
            else:
                found = mx.array([int(value)], mx.uint32)
            self._scalars[key] = found
        return found

    def integers(self, states, visit, window):
        """Every stream's ``(pos, count, newest)`` as (S,) uint32 arrays for one visit's attention (window visits:
        the ring's count and newest slot; global visits: the length for both), made once a step per kind; None when
        a stream's window rings are not in step (its visits would need their own newest slots)."""
        if self._given is not None:
            g = self._given
            return (g["pos"], g["count"], g["newest"]) if window else (g["pos"], g["pos"], g["pos"])
        key = ("integers", bool(window), visit if window else None)
        found = self._scalars.get(key)
        if found is not None:
            return found
        pos, cnt, new = [], [], []
        for st in states:
            pos.append(st.length)
            if window:
                kv = st.cache[2 * visit]
                slot = (kv._idx - 1) % st.window
                cnt.append(min(st.length, st.window))
                new.append(slot)
            else:
                cnt.append(st.length)
                new.append(st.length)
        if window:
            # every window visit of a stream shares its rings' newest slot (they advance together)
            ring = ("integers", True, "rings")
            known = self._scalars.get(ring)
            if known is not None and known[1] == tuple(new):
                found = known[0]
                self._scalars[key] = found
                return found
        found = tuple(mx.array(v, mx.uint32) for v in (pos, cnt, new))
        self._scalars[key] = found
        if window:
            self._scalars[("integers", True, "rings")] = (found, tuple(new))
        return found


def _caps(segments, states, visit, window):
    """Every stream's history capacity for one visit's attention, ``(S,)`` uint32 (given, or made once a step per
    set of capacities)."""
    if segments._given is not None:
        return segments._given["wcaps" if window else "gcaps"]
    caps = tuple(int(st.cache[2 * visit].keys.shape[2]) for st in states)
    key = ("caps", caps)
    found = segments._scalars.get(key)
    if found is None:
        found = segments._scalars[key] = mx.array(caps, mx.uint32)
    return found


#: Tails one gather launch stacks (one buffer each of the 31 a launch binds).
TAILS_A_LAUNCH = 8


def _gather_text(n):
    pick = " : ".join(f"s == {i} ? t{i}[i]" for i in range(n - 1)) + f" : t{n - 1}[i]" if n > 1 else "t0[i]"
    return ("    const uint i = thread_position_in_grid.x;\n"
            "    const uint s = thread_position_in_grid.y;\n"
            "    if (i >= uint(SIZE)) {\n"
            "        return;\n"
            "    }\n"
            f"    out[size_t(s) * uint(SIZE) + i] = {pick};\n")


@lru_cache(maxsize=None)
def _gather_kernel(n):
    from .. import launch_limits

    return launch_limits.kernel(name=f"mtplx_inkling_fast_stack_tails{n}", input_names=[f"t{i}" for i in range(n)],
                                output_names=["out"], source=_gather_text(n))


def _gather(tails):
    """``tails`` (each ``(1, 3, width)`` float32) stacked ``(n, 3, width)`` in one launch: a copy, so the same values
    (``mx.concatenate`` makes one copy launch a tail)."""
    n = len(tails)
    size = int(tails[0].size)
    (out,) = _gather_kernel(n)(
        inputs=list(tails), template=[("SIZE", size)], grid=(-(-size // 256) * 256, n, 1), threadgroup=(256, 1, 1),
        output_shapes=[(n, *tails[0].shape[1:])], output_dtypes=[tails[0].dtype])
    return out


def stacked_tails(states, visit, slot):
    """Every stream's committed tail of one convolution, stacked ``(S, 3, width)`` float32: one gather launch for up
    to ``TAILS_A_LAUNCH`` streams (not one copy a stream), where every tail is a float32 array of one shape."""
    tails = [st.tail(visit, slot) for st in states]
    if len(tails) == 1:
        return tails[0]
    first = tails[0]
    if (not _GATHER_ON[0] or first.dtype != mx.float32 or any(t.shape != first.shape or t.dtype != first.dtype
                                                             for t in tails)):
        return mx.concatenate(tails, axis=0)
    parts = [_gather(tails[g:g + TAILS_A_LAUNCH]) for g in range(0, len(tails), TAILS_A_LAUNCH)]
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)


#: The tails' gather launch (off: ``mx.concatenate``, one copy launch a tail): ``MTPLX_INKLING_SHARED_GATHER=0``.
_GATHER_ON = [os.environ.get("MTPLX_INKLING_SHARED_GATHER", "on").strip().lower() not in ("0", "off", "false", "no")]


def reason(model, spec, rows, dtype=None):
    """Why the shared step cannot serve a panel of ``rows`` rows with lane set ``spec`` on this pack, or None."""
    from .step import attention_reason, stage_fallbacks

    if not 2 <= rows <= MAX_ROWS:
        return "rows"
    lanes = {part.strip() for part in spec.split(",") if part.strip()}
    if not {"a", "bc", "d", "e"} <= lanes:
        return "lanes"
    dtype = model.embed_tokens.weight.dtype if dtype is None else dtype
    if attention_reason(dtype) is not None:
        return "attention"
    found = stage_fallbacks(model, spec, rows, dtype)
    for key in found:
        if key.startswith(("fallback.", "unfused.")):
            return key.replace(".", "_")
    return None


def _attention_input(layer, x, closed, message, states, visit, segments):
    from .attn_input import attention_input
    from .read import message_rows_of

    return attention_input(layer, x, closed, stacked_tails(states, visit, 0), stacked_tails(states, visit, 1),
                           segments.pos_rows, rows=None if message is None else message_rows_of(message),
                           segments=segments.seg)


def _attention(layer, p, x, states, visit, segments):
    """Stage BC: each stream's rows against its own history, then the output projection and the attention
    convolution for every row in one launch."""
    from .attend import attend as panel_attend
    from .attn_input import _static_form
    from .attn_output import attention_output
    from .qproduct import affine_output
    from .step import output_reason

    hg = None
    if len(states) > 1 and streams_attend_enabled():
        histories = [(st.cache[2 * visit].keys, st.cache[2 * visit].values) for st in states]
        why = streams_attend.reason(p.q.dtype, layer.sliding, segments.rows, [k for k, _v in histories])
        if why is None:
            integers = segments.integers(states, visit, layer.sliding)
            if integers is not None:
                from .attend import profiles

                try:
                    hg = streams_attend.attend_streams(
                        p.q, profiles(p.rel, layer.rel_basis), p.sink, p.gate_logits, p.k_rows, p.v_rows,
                        histories, segments.seg, *integers, window=layer.sliding, widths=segments.widths,
                        caps=_caps(segments, states, visit, layer.sliding))
                except GroupRefused as refused:
                    # Refused at the call, before anything depends on it: each stream's own launches serve
                    # this visit and every later one (the same bits; they carry their own routes).
                    _ATTEND_REFUSED.append(str(refused))
                    why = "threadgroup"
            else:
                why = "ring_skew"
        if why is not None:
            count(f"shared.attend_streams.declined.{why}")
    if hg is None:
        parts = []
        for s, st in enumerate(states):
            a, b = segments.slices[s]
            # The views' integers as the (1,) uint32 arrays the attention takes, made once a step per stream (the
            # solo step makes them per visit: the same values).
            kv = st.cache[2 * visit]
            if layer.sliding:
                valid = segments.scalar(s, "count", min(st.length, st.window))
                newest = segments.scalar(s, "newest", (kv._idx - 1) % st.window)
            else:
                valid = newest = segments.scalar(s, "length", st.length)
            parts.append(panel_attend(p.q[:, a:b], p.rel[:, a:b], p.sink[:, a:b], p.gate_logits[:, a:b],
                                      p.k_rows[:, :, a:b], p.v_rows[:, :, a:b], kv.keys, kv.values, valid, newest,
                                      segments.scalar(s, "pos", st.length), layer.rel_basis, window=layer.sliding))
        hg = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    tail = stacked_tails(states, visit, 2)
    if output_reason(layer, hg.dtype) is None:
        return attention_output(hg, layer.out, layer.convs[2].weight, tail, x, boundary=layer.boundary,
                                segments=segments.seg)
    return affine_output(hg, layer.out, layer.convs[2], tail, x, layer.boundary,
                         form=_static_form(layer.out.codes.shape[0], layer.convs[2].size, hg.dtype),
                         segments=segments.seg)


def combine_cols(rows):
    """Columns one thread group of the expert combine covers for a panel of ``rows`` rows. Each thread computes one
    (row, column) element, so the column count moves no value; the group (``cols * rows`` threads) stays at 256 or
    fewer for any panel (issue #706: no Inkling launch of 256 threads or fewer has been refused on any Mac on record,
    and ``launch_limits`` checks none of them), and the columns divide the 2,304 of a row."""
    return 32 if rows <= 8 else 16 if rows <= 16 else 8


def _experts(layer, source, partial, states, visit, segments, dtype):
    """Stage E for every row: the expert block's inputs, routing and panel products once for the whole panel
    (each distinct expert read once), then the combine with each row's own stream's convolution tail."""
    from . import experts as ex
    from mtplx.models.inkling import expert_fusion

    block = layer.experts
    rows = source.shape[-2]
    fp4 = block.gate_up.mode == "nvfp4"
    src = source.reshape(rows, ex.HIDDEN)
    part = partial.reshape(rows, ex.HIDDEN)
    rows_form = ex.inputs_rows_at(rows)
    half_values = fp4 and ex.HALF_ACTIVATIONS
    logits, values, *outer = ex._kernel("inputs_rows" if rows_form else "inputs", fp4)(
        inputs=[src, layer.ffn_norm, block.router, ex._consts(float(layer.eps))],
        template=[("W", rows), ("T", dtype)],
        grid=(32 * 256, 1 if rows_form else rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows, ex.EXPERTS), (rows, ex.HIDDEN), *([(rows,)] if fp4 else [])],
        output_dtypes=[mx.float32, mx.float16 if half_values else mx.float32] + ([mx.float32] if fp4 else []),
    )
    raw, mid_outer, experts, prob = ex._panel_products(block, fp4, rows, logits, values, outer[0] if fp4 else None,
                                                       None, dtype)
    tail = stacked_tails(states, visit, 3).reshape(-1, ex.HIDDEN)
    defines = (("CONV_FORM", 0), ("DIVISOR", ex._divisor_bits()))
    cols = combine_cols(rows)
    out, conv_rows = ex._kernel("combine_rows_streams", fp4, defines)(
        inputs=[raw, *([mid_outer] if fp4 else []), experts, prob, *([block.down.outer] if fp4 else []),
                layer.convs[3].weight, tail, part, segments.seg],
        template=[("W", rows), ("T", dtype), ("COLS", cols)],
        grid=(ex.HIDDEN * rows, 1, 1), threadgroup=(cols * rows, 1, 1),
        output_shapes=[(rows, ex.HIDDEN), (rows, ex.HIDDEN)],
        output_dtypes=[dtype, mx.float32],
    )
    expert_fusion  # (the block's own statements are the solo ones: imported for its kernels' header)
    return out.reshape(source.shape), conv_rows.reshape(source.shape)


def _visit(layer, x, closed, message, states, visit, segments, panel):
    from .read import stage_expert_input

    p = _attention_input(layer, x, closed, message, states, visit, segments)
    partial, attn_taps = _attention(layer, p, x, states, visit, segments)
    if layer.boundary:
        closed.append(x)
    source = stage_expert_input(layer, partial, closed, message, panel)
    out, mlp_taps = _experts(layer, source, partial, states, visit, segments, x.dtype)
    return out, VisitDelta(p.k_rows, p.v_rows, (p.k_conv_in, p.v_conv_in, attn_taps, mlp_taps))


#: Visits built between two hand-overs of the graph to the GPU (the prompt read's cadence).
HAND_OVER_VISITS = 4


def decode_streams(model, blocks, states, *, capture_ids=None, hand_over=True, ids=None, arrays=None,
                   widths=None):
    """``(logits (1, R, vocab), captures, deltas, segments)`` for the panels ``blocks`` (one (W_s,) int32 array a
    stream) against ``states`` (one prepared ``DecodeState`` a stream). Reads every state and writes nothing:
    ``split`` cuts the result into each stream's ``decode_panel`` result.

    The native replay site (``shared_site``) passes the panel's ``ids`` (R,) int32 and ``widths`` in place of
    ``blocks`` and the step's integers as ``arrays`` (see ``Segments``), so every value the step reads is one of
    the call's inputs."""
    from .frame_reads import final_hidden, pass_stack
    from .pass_messages import attach as attach_message, pass_rows
    from .step import Message, Panel, embed, row_stable_head, row_stable_read
    from .. import model as ref

    capture_ids = model.capture_ids if capture_ids is None else capture_ids
    widths = [int(b.shape[-1]) for b in blocks] if widths is None else [int(w) for w in widths]
    segments = Segments(widths, [st.length for st in states], arrays)
    rows = segments.rows
    panel = Panel(rows, states[0].pos if arrays is None else arrays[2][0], True)
    if ids is None:
        ids = blocks[0].reshape(-1) if len(blocks) == 1 else mx.concatenate([b.reshape(-1) for b in blocks])
    closed, captured, deltas = [], {}, []
    x = embed(model, ids.astype(mx.int32).reshape(1, rows))
    stack = entry = entry_blocks = pass_reads = None
    decensor_plan = getattr(model, "_mtplx_decensor_plan", None)
    for visit, index in enumerate(model.visit_order):
        if index == model.start:
            if visit == model.start:
                entry, entry_blocks = x, list(closed)
                stack = None
            else:
                prior = [*closed[len(entry_blocks) + 1:], x]
                stack = pass_stack(prior, model.eps, model.message_queries)
                x, closed = entry, list(entry_blocks)
                pass_reads = pass_rows(stack, model.message_queries, True)
        if visit in capture_ids:
            captured[visit] = x
        message = None
        if model.start <= index < model.end and stack is not None:
            message = Message(stack, model.message_queries[index - model.start], True)
            if pass_reads is not None:
                attach_message(message, pass_reads[index - model.start])
        x, delta = _visit(model.layers[index], x, closed, message, states, visit, segments, panel)
        if decensor_plan is not None:
            x = decensor_plan.apply_layer(x, index)
        deltas.append(delta)
        if hand_over and (visit + 1) % HAND_OVER_VISITS == 0 and visit + 1 < len(model.visit_order):
            # The GPU starts on the visits built so far while Python builds the rest (the same graph).
            mx.async_eval(x)

    def reference_hidden():
        last = row_stable_read(panel, closed, x, model.final_query, model.eps,
                               model.config["attn_res_normalize_values"])[..., 0, :]
        return ref.norm(last, model.final_norm, model.eps).astype(x.dtype)

    hidden = final_hidden(model, panel, closed, x, reference_hidden)
    if len(model.visit_order) in capture_ids:
        captured[len(model.visit_order)] = hidden
    logits = row_stable_head(model, hidden)
    return logits, [captured[i] for i in capture_ids], deltas, segments


def split(logits, captures, deltas, segments):
    """Each stream's ``(logits (1, W_s, vocab), captures, deltas)`` from a shared step's result."""
    out = []
    for a, b in segments.slices:
        mine = [VisitDelta(d.keys[:, :, a:b], d.values[:, :, a:b], tuple(t[:, a:b] for t in d.taps)) for d in deltas]
        out.append((logits[:, a:b], [c[:, a:b] for c in captures], mine))
    return out


def _bits(a):
    view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return mx.contiguous(a).view(view)


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and bool(mx.array_equal(_bits(a), _bits(b)).item())


def _first_unequal(names, pairs):
    """The name of the first pair whose shape, type or any bit differs, or None. Every bit comparison of the list is
    evaluated at once: one wait for the GPU, not one a pair (a stream's proof compares about 300 arrays)."""
    for name, (a, b) in zip(names, pairs):
        if a.shape != b.shape or a.dtype != b.dtype:
            return name
    if not pairs:
        return None
    flags = mx.stack([mx.array_equal(_bits(a), _bits(b)) for a, b in pairs])
    mx.eval(flags)
    if bool(mx.all(flags).item()):
        return None
    return names[flags.tolist().index(False)]


#: The widest panel this Mac's GPU dispatched for the shared step (lowered when a launch's thread group is refused).
_CAP = {"rows": MAX_ROWS}


def key_of(widths, attend=None):
    """What a first-use proof covers: the panel's rows, and whether a stream rides with a single row (a one-row
    stream's solo step is the plain step, a panel of two or more rows the verify step); with the multi-stream
    attention on (``attend``, default: as the process serves it), also its launches' stream counts (each count is a
    kernel of its own: ``streams_attend.STREAMS_A_LAUNCH`` streams a launch at most)."""
    widths = [int(w) for w in widths]
    key = (sum(widths), min(widths) == 1)
    if streams_attend_enabled() if attend is None else attend:
        per = streams_attend.STREAMS_A_LAUNCH
        n = len(widths)
        key += (tuple(min(per, n - g) for g in range(0, n, per)),) if n > 1 else ((1,),)
    return key


def _key_name(key):
    rows, single, *attend = key
    return f"r{rows}{'s' if single else ''}" + ("a" + "-".join(str(n) for n in attend[0]) if attend else "")


def max_rows():
    """Rows one shared step may carry on this Mac now."""
    return _CAP["rows"]


def dispatch_refused(exc):
    """Whether ``exc`` is the GPU refusing a launch's thread group: ``launch_limits.GroupRefused`` (every Inkling
    kernel is made through ``launch_limits.kernel``, which refuses at the call), or MLX's own error where a launch
    got past it (older GPUs cap some pipelines below 1,024 threads)."""
    if isinstance(exc, GroupRefused):
        return True
    return isinstance(exc, ValueError) and "thread group size" in str(exc).lower()


def record_dispatch_refusal(rows, why, key=None, book=None):
    """A launch of a ``rows``-row shared step was refused by this Mac's GPU (nothing was written to any stream):
    that shape is refused for the process (its rounds are served one stream at a time, each with its own routes) and
    shared steps carry fewer rows from now on (counted, one line printed the first time). ``book``: the loaded pack's
    proof book (``fast.proofs``; a refusal is never written to disk)."""
    rows = int(rows)
    if key is not None:
        (book or proofs.memory_book()).record("step", tuple(key), False)
    count(f"shared.dispatch_refused.r{rows}")
    if rows - 1 < _CAP["rows"]:
        first = _CAP["rows"] == MAX_ROWS
        _CAP["rows"] = max(1, rows - 1)
        if first:
            print(f"[mtplx] inkling: this GPU refused a launch of a {rows}-row shared step ({why}); shared steps "
                  f"carry at most {_CAP['rows']} rows from now on, and a narrower shape it refuses lowers that "
                  "again (each refused round is served one stream at a time)", flush=True)


def check(model, blocks, states, stages, shared_result, solo=None):
    """The first use of a panel width: the shared step's result against every stream's own step alone, bit for bit:
    logits, captures, and each visit's key and value rows and four convolution inputs. Returns (True, None) or
    (False, what differed).

    ``solo(ids, state)`` is a stream's own step: by default ``decode_panel`` (the MLX graph, the same stages); the
    shared round passes the solo step as it serves (``engine_site.decode``: its native program where one is live,
    which the engine proved bit for bit against ``decode_panel`` on its first replay, else ``decode_panel``), so a
    proof costs each stream one replayed step instead of one graph build."""
    from .step import decode_panel

    if solo is None:
        def solo(ids, st):
            return decode_panel(model, ids, st, stages=stages)

    per_stream = split(*shared_result)
    for s, (block, st) in enumerate(zip(blocks, states)):
        want_logits, want_caps, want_deltas = solo(block.reshape(-1).astype(mx.int32), st)
        got_logits, got_caps, got_deltas = per_stream[s]
        names, pairs = ["logits"], [(got_logits, want_logits)]
        for i, (g, w) in enumerate(zip(got_caps, want_caps)):
            names.append(f"capture {i}")
            pairs.append((g, w))
        for v, (g, w) in enumerate(zip(got_deltas, want_deltas)):
            for name, ga, wa in zip(("keys", "values", "k_taps", "v_taps", "attn_taps", "mlp_taps"), g.arrays(),
                                    w.arrays()):
                names.append(f"visit {v} {name}")
                pairs.append((ga, wa))
        differs = _first_unequal(names, pairs)
        if differs is not None:
            return False, f"stream {s} {differs}"
    return True, None


def verdict(key, book=None):
    """True (proved: this process, or read from the pack's proof book), False (refused this process) or None (not
    yet tried) for a shape ``key_of(widths)``. ``book``: the loaded pack's (``proofs.book_for(rt)``); none given,
    the process's memory book."""
    return (book or proofs.memory_book()).verdict("step", tuple(key))


def record_verdict(key, ok, why=None, book=None):
    key = tuple(key)
    rows, single = key[0], key[1]
    (book or proofs.memory_book()).record("step", key, bool(ok))
    count(f"shared.proof.{_key_name(key)}.{'proved' if ok else 'refused'}")
    if not ok:
        print(f"[mtplx] inkling: the shared step at {rows} rows{' (a one-row stream inside)' if single else ''} "
              f"({_key_name(key)}) disagreed with each stream alone ({why}); rounds of that shape are served one "
              "stream at a time", flush=True)


__all__ = ["MAX_ROWS", "Segments", "check", "combine_cols", "decode_streams", "dispatch_refused", "key_of", "max_rows",
           "reason", "record_dispatch_refusal", "record_verdict", "split", "stacked_tails", "streams_attend_enabled",
           "verdict"]
