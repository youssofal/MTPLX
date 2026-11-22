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
stream at a time.

Served only where the fast step serves every visit with its fused lanes (stage A, the fused attention, the fused
output or its stored-code form, the expert input read, the expert block) at the panel's width, up to ``MAX_ROWS``
rows; ``reason`` says why not otherwise.
"""

from __future__ import annotations

import os

import mlx.core as mx

from . import streams_attend
from .routes import count
from .state import VisitDelta


def streams_attend_enabled():
    """Each visit's attention for every stream in one launch pair (``streams_attend``): off unless
    ``MTPLX_INKLING_STREAMS_ATTEND=1`` until its bit proof against the solo launches (off: one solo launch pair per
    stream and visit)."""
    return os.environ.get("MTPLX_INKLING_STREAMS_ATTEND", "off").strip().lower() not in ("0", "off", "false", "no")

#: Rows one shared step carries: the fused stages' panel limit (attention per stream, the output launches, the
#: expert block's wide plan, the reads).
MAX_ROWS = 32


class Segments:
    """Where each stream's rows sit in the shared panel: ``slices`` (start, stop) per stream, ``seg`` the (R,)
    uint32 row map (stream << 16 | place in its panel), ``pos_rows`` each row's position (its stream's committed
    tokens plus its place in its panel)."""

    def __init__(self, widths, lengths):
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
        self.seg = mx.array([(s << 16) | i for s, w in enumerate(self.widths) for i in range(w)], mx.uint32)
        self.pos_rows = mx.array([n + i for n, w in zip(self.lengths, self.widths) for i in range(w)], mx.uint32)
        self._scalars = {}

    def scalar(self, stream, name, value):
        """A (1,) uint32 array holding ``value`` for one stream, made once a step."""
        key = (stream, name, int(value))
        found = self._scalars.get(key)
        if found is None:
            found = self._scalars[key] = mx.array([int(value)], mx.uint32)
        return found

    def integers(self, states, visit, window):
        """Every stream's ``(pos, count, newest)`` as (S,) uint32 arrays for one visit's attention (window visits:
        the ring's count and newest slot; global visits: the length for both), made once a step per kind; None when
        a stream's window rings are not in step (its visits would need their own newest slots)."""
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


def stacked_tails(states, visit, slot):
    """Every stream's committed tail of one convolution, stacked ``(S, 3, width)`` float32."""
    tails = [st.tail(visit, slot) for st in states]
    return tails[0] if len(tails) == 1 else mx.concatenate(tails, axis=0)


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

                hg = streams_attend.attend_streams(
                    p.q, profiles(p.rel, layer.rel_basis), p.sink, p.gate_logits, p.k_rows, p.v_rows, histories,
                    segments.seg, *integers, window=layer.sliding, widths=segments.widths)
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
    # Columns a thread group covers: each thread computes one (row, column) element, so the column count moves no
    # value; the group stays at 512 threads or fewer for any panel (older GPUs cap some pipelines below 1,024).
    cols = 32 if rows <= 16 else 16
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


def decode_streams(model, blocks, states, *, capture_ids=None, hand_over=True):
    """``(logits (1, R, vocab), captures, deltas, segments)`` for the panels ``blocks`` (one (W_s,) int32 array a
    stream) against ``states`` (one prepared ``DecodeState`` a stream). Reads every state and writes nothing:
    ``split`` cuts the result into each stream's ``decode_panel`` result."""
    from .frame_reads import final_hidden, pass_stack
    from .pass_messages import attach as attach_message, pass_rows
    from .step import Message, Panel, embed, row_stable_head, row_stable_read
    from .. import model as ref

    capture_ids = model.capture_ids if capture_ids is None else capture_ids
    widths = [int(b.shape[-1]) for b in blocks]
    segments = Segments(widths, [st.length for st in states])
    rows = segments.rows
    panel = Panel(rows, states[0].pos, True)
    ids = blocks[0].reshape(-1) if len(blocks) == 1 else mx.concatenate([b.reshape(-1) for b in blocks])
    closed, captured, deltas = [], {}, []
    x = embed(model, ids.astype(mx.int32).reshape(1, rows))
    stack = entry = entry_blocks = pass_reads = None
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


#: key_of(widths) -> True once a shared step of that shape gave every stream its own decode_panel's bits on this
#: Mac, False once one did not.
_VERDICTS: dict = {}
#: The widest panel this Mac's GPU dispatched for the shared step (lowered when a launch's thread group is refused).
_CAP = {"rows": MAX_ROWS}


def key_of(widths):
    """What a first-use proof covers: the panel's rows, and whether a stream rides with a single row (a one-row
    stream's solo step is the plain step, a panel of two or more rows the verify step)."""
    widths = [int(w) for w in widths]
    return (sum(widths), min(widths) == 1)


def max_rows():
    """Rows one shared step may carry on this Mac now."""
    return _CAP["rows"]


def dispatch_refused(exc):
    """Whether ``exc`` is the GPU refusing a launch's thread group (older GPUs cap some pipelines below 1,024)."""
    return isinstance(exc, ValueError) and "thread group size" in str(exc).lower()


def record_dispatch_refusal(rows, why):
    """A launch of a ``rows``-row shared step was refused by this Mac's GPU: narrower steps from now on (counted,
    one line printed)."""
    rows = int(rows)
    if rows - 1 < _CAP["rows"]:
        _CAP["rows"] = max(1, rows - 1)
        count(f"shared.dispatch_refused.r{rows}")
        print(f"[mtplx] inkling: this GPU refused a {rows}-row shared step ({why}); shared steps carry at most "
              f"{_CAP['rows']} rows from now on", flush=True)


def check(model, blocks, states, stages, shared_result):
    """The first use of a panel width: the shared step's result against every stream's ``decode_panel`` alone
    (MLX graph, the same stages), bit for bit: logits, captures, and each visit's key and value rows and four
    convolution inputs. Returns (True, None) or (False, what differed)."""
    from .step import decode_panel

    per_stream = split(*shared_result)
    for s, (block, st) in enumerate(zip(blocks, states)):
        want_logits, want_caps, want_deltas = decode_panel(model, block.reshape(-1).astype(mx.int32), st,
                                                           stages=stages)
        got_logits, got_caps, got_deltas = per_stream[s]
        mx.eval(want_logits, want_caps, [d.arrays() for d in want_deltas], got_logits, got_caps,
                [d.arrays() for d in got_deltas])
        if not _same(got_logits, want_logits):
            return False, f"stream {s} logits"
        for i, (g, w) in enumerate(zip(got_caps, want_caps)):
            if not _same(g, w):
                return False, f"stream {s} capture {i}"
        for v, (g, w) in enumerate(zip(got_deltas, want_deltas)):
            for name, ga, wa in zip(("keys", "values", "k_taps", "v_taps", "attn_taps", "mlp_taps"), g.arrays(),
                                    w.arrays()):
                if not _same(ga, wa):
                    return False, f"stream {s} visit {v} {name}"
    return True, None


def verdict(key):
    """True (proved), False (refused) or None (not yet tried) for a shape ``key_of(widths)``."""
    return _VERDICTS.get(tuple(key))


def record_verdict(key, ok, why=None):
    rows, single = key = tuple(key)
    _VERDICTS[key] = bool(ok)
    count(f"shared.proof.r{rows}{'s' if single else ''}.{'proved' if ok else 'refused'}")
    if not ok:
        print(f"[mtplx] inkling: the shared step at {rows} rows{' (a one-row stream inside)' if single else ''} "
              f"disagreed with each stream alone ({why}); rounds of that shape are served one stream at a time",
              flush=True)


__all__ = ["MAX_ROWS", "Segments", "check", "decode_streams", "dispatch_refused", "key_of", "max_rows", "reason",
           "record_dispatch_refusal", "record_verdict", "split", "stacked_tails", "verdict"]
