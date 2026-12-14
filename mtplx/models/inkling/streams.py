"""Several Inkling 2 Mini requests decoding at once: each call advances every stream by one round.

``generate()`` is one request's loop: the prompt read, the first token, then rounds until a stop. Here the same loop
(``generation.stream_body``) runs as a stream the server holds:

    stream = open_stream(rt, prompt_ids, **generate_kwargs)   # prompt read or restore, first token
    record = run_round(rt, streams)                           # one round for every live stream
    output = finish_stream(rt, stream)                        # the GenerationOutput generate() returns

Every stream owns its prompt and tokens, its cache (target and drafter), its seed (every random number is a pure function
of seed, absolute position, purpose and vocabulary index), its sampler, client controls, stop ids, budget and
cancellation, its depth controller and copy-lane index, and its own request receipts, which live in a
``contextvars.Context`` of its own (``stream.context``): every piece of a stream's work runs inside it, so its counters
land in its receipts and nowhere else, whatever runs between two of its rounds (another stream's round, or another
request's prompt read that calls ``run_round`` from its chunk callback).

Exactness: a stream's tokens and logits are its solo run's for the same seed (class A), at any number of streams, in
any order, with streams joining and leaving between rounds. With the shared round off the streams of a call are served
one after another, each its own solo round (exact by construction). With it on (``fast.shared_round``) their program
rounds share one verify step whose every row equals the one-row step's, each stream keeping its own proposals and
decision; a greedy stream's round may be cut to fewer proposals (``RoundRequest.flexible``: a greedy stream's tokens
are the target's argmax after its committed history whatever its proposal count), a sampled stream's never.

A stream that fails (a non-finite row, a grammar error, a callback that raised) is closed with ``stream.error`` set;
``run_round`` finishes the round for the others and returns normally, and ``finish_stream`` raises that error for
that request alone.
"""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import contextvars
from dataclasses import dataclass, field
from threading import Lock
import time

from mtplx.attention_context import attention_phase

from .generation import (PROGRAM_REQUESTS, Boundary, CommitRequest, RoundRequest, VerifyRequest,
                         _scoped_env_overrides, set_round_company, stream_body)

_lock = Lock()
_counts: Counter = Counter()


def _count(name, n=1):
    with _lock:
        _counts[name] += n


def route_counts():
    """Cumulative since load: ``rounds.solo`` (a call with one live stream), ``rounds.sequential.n<N>`` (N streams
    served one after another in one call), ``rounds.shared.n<N>`` (N streams in one shared round), ``rows.*``,
    ``streams.opened`` / ``streams.finished`` / ``streams.failed``, and ``fallback.<reason>``."""
    with _lock:
        return dict(_counts)


@dataclass
class RoundRecord:
    """What one ``run_round`` call did (the server's histogram and the request log read it)."""

    streams: int = 0                     # live streams the call carried
    rows: int = 0                        # verify rows in total (program rounds; copy and host rounds included)
    seconds: float = 0.0                 # wall time of the call
    route: str = "solo"                  # solo / sequential / shared
    emitted: dict = field(default_factory=dict)   # id(stream) -> tokens it emitted this round
    finished: int = 0                    # streams that reached their end in this call
    failed: int = 0                      # streams closed with an error in this call
    phases: dict = field(default_factory=dict)    # seconds: to_request, serve (shared rounds), finish (the bodies)


class InklingStream:
    """One request's decode, held by the server between rounds. Read ``done``, ``tokens``, ``error``,
    ``context_tokens``, ``kv_bytes()`` and ``reserve_bytes()``; everything else is the stream's own."""

    def __init__(self, rt, body, context, prompt_tokens, max_tokens):
        self.rt = rt
        self.context = context
        self.prompt_tokens = int(prompt_tokens)
        self.max_tokens = int(max_tokens or 0)
        self.done = False
        self.output = None
        self.error = None
        self.rounds = 0
        self._body = body
        self._boundary = None
        self._pending = None   # a shared round handed to the GPU and not yet given to the body (pipelined calls)

    # ---------------------------------------------------------------- what the server reads
    @property
    def tokens(self):
        if self.output is not None:
            return list(self.output.tokens)
        return list(self._boundary.tokens) if self._boundary is not None else []

    @property
    def finish_reason(self):
        return getattr(self.output, "finish_reason", None)

    @property
    def context_tokens(self):
        """Prompt and generated tokens the cache holds now (the committed length)."""
        cache = self._cache()
        if cache:
            try:
                return int(cache[0].offset)
            except (AttributeError, TypeError):
                pass
        return self.prompt_tokens + len(self.tokens)

    def kv_bytes(self):
        """Bytes this stream's own cache holds now (target trunk and drafter, every buffer at its capacity)."""
        total = 0
        for entry in self._cache() or ():
            keys = getattr(entry, "keys", None)
            if keys is not None:
                total += int(keys.nbytes) + int(getattr(entry, "values").nbytes)
                continue
            for item in getattr(entry, "cache", None) or ():
                if item is not None and hasattr(item, "nbytes"):
                    total += int(item.nbytes)
        return total

    def reserve_bytes(self, window=None):
        """Bytes this stream could still add at most: every global bank (target and drafter) grown to the rows its
        remaining answer can reach (``max_tokens``, a verify panel past it, ``window`` when given), in whole capacity
        steps. The rings and tails are fixed and already held."""
        from .fast.state import BANK_STEP, MAX_PANEL, round_up

        if self.done:
            return 0
        reach = self.prompt_tokens + self.max_tokens + MAX_PANEL
        if window:
            reach = min(reach, int(window) + MAX_PANEL)
        target = round_up(max(reach, 1), BANK_STEP)
        grow = 0
        for entry in self._cache() or ():
            keys = getattr(entry, "keys", None)
            if keys is None or type(entry).__name__ != "KVCache" or keys.ndim != 4:
                continue
            held = int(keys.shape[2])
            if target > held:
                row = int(keys.shape[1]) * int(keys.shape[3]) * keys.dtype.size
                grow += 2 * (target - held) * row
        return grow

    def _cache(self):
        return self._boundary.cache if self._boundary is not None else None

    # ---------------------------------------------------------------- driving the body
    def _advance(self, reply=None, error=None):
        """Run the body inside the stream's own context until its next message: a ``Boundary`` (between rounds),
        a ``RoundRequest`` (a program round it asks for), or its end (``done``)."""
        try:
            if error is not None:
                message = self.context.run(self._body.throw, error)
            else:
                message = self.context.run(self._body.send, reply)
        except StopIteration as end:
            self._close(output=end.value)
            return None
        except Exception as exc:  # noqa: BLE001 - one stream's failure stays in that stream (raised by finish_stream)
            self._close(error=exc)
            return None
        if isinstance(message, Boundary):
            self._boundary = message
        return message

    def _close(self, output=None, error=None):
        self.done = True
        self.output, self.error = output, error
        self._boundary = None if output is None else self._boundary
        _count("streams.failed" if error is not None else "streams.finished")

    def _solo_round(self, record):
        """One round of this stream alone: into the round, its program round served at once (in its context),
        to the next boundary or the end (the caller accounts its tokens)."""
        message = self._advance()
        while isinstance(message, PROGRAM_REQUESTS):
            try:
                reply = self.context.run(message.serve)
            except Exception as exc:  # noqa: BLE001 - handed back to the body, which raises it where it asked
                message = self._advance(error=exc)
                continue
            record.rows += int(message.proposals) + 1
            message = self._advance(reply)

    def close(self):
        """Give up a stream before its end (the server lost the request without a cancellation the body can see):
        its body is closed inside its own context, so its request scopes unwind where they were entered."""
        if self.done:
            return
        self._pending = None   # a round in flight is dropped uncommitted: the stream's state stays as it was
        try:
            self.context.run(self._body.close)
        finally:
            self.done = True
            self._boundary = None
            _count("streams.closed")

    def _deliver(self):
        """Give the body the shared round a pipelined call left in flight: it reads its packet (waiting for the GPU
        if it must), commits (a commit it asks for is served at once, alone) and runs to its next boundary."""
        held, self._pending = self._pending, None
        if held is not None and not self.done:
            request, served = held
            _note_shared(request)
            self._serve_through(self._advance(served))

    def _serve_through(self, message):
        """Serve the body's program requests alone, in its own context, until it reaches a boundary or its end."""
        while isinstance(message, PROGRAM_REQUESTS):
            try:
                reply = self.context.run(message.serve)
            except Exception as exc:  # noqa: BLE001 - handed back to the body, which raises it where it asked
                message = self._advance(error=exc)
                continue
            message = self._advance(reply)
        return message


def _scoped_body(rt, prompt_ids, kwargs):
    """``stream_body`` inside the request scopes ``generate_mtpk``'s decorators give a blocking request: the dense
    image rope scope, the prompt-width chunk override, and the projection, expert, attention, fast-path and
    convolution receipts, attached to the output's stats the same way."""
    from mtplx.generation import (
        _dense_mrope_state_of,
        current_prefill_chunk_override,
        prefill_chunk_size_override,
    )

    from .attention import attention_request_scope
    from .expert_fusion import expert_request_scope
    from .fast.decoder import fast_request_scope
    from .head import observe_projection_routes
    from .short_conv import convolution_request_scope

    with ExitStack() as scopes:
        dense = _dense_mrope_state_of(kwargs.get("vision_splice"))
        if dense is not None:
            from mtplx.dense_mrope import dense_mrope_scope

            scopes.enter_context(dense_mrope_scope(dense))
        rows = getattr(rt, "prompt_chunk_rows", None)
        width = rows(len(prompt_ids)) if callable(rows) else current_prefill_chunk_override()
        scopes.enter_context(prefill_chunk_size_override(width))
        projections = scopes.enter_context(observe_projection_routes())
        experts = scopes.enter_context(expert_request_scope(rt))
        attention = scopes.enter_context(attention_request_scope(rt))
        fast = scopes.enter_context(fast_request_scope(rt))
        convolution = scopes.enter_context(convolution_request_scope(rt))
        output = yield from stream_body(rt, prompt_ids, **kwargs)
        if convolution is not None:
            output.stats.inkling_convolution = convolution
        if fast is not None:
            output.stats.inkling_fast = fast
        if attention is not None:
            output.stats.inkling_attention = attention
        if experts is not None:
            output.stats.inkling_experts = experts
        output.stats.inkling_projections = dict(projections)
    return output


def open_stream(rt, prompt_ids, **kwargs):
    """A new stream: ``generate()``'s keyword arguments; reads the prompt (or restores it), draws the first token
    (passed to ``token_callback``) and returns at the first round boundary. Its context is a copy of the caller's
    (so a server's request-local settings, such as a narrowed prompt chunk, carry in), then its own."""
    if getattr(rt, "backend_id", None) != "inkling2_loop":
        raise ValueError("open_stream serves Inkling 2 Mini runtimes")
    if not getattr(rt, "mtp_enabled", False):
        raise RuntimeError("generate_mtpk requires an MTP-enabled runtime")
    context = contextvars.copy_context()
    body = context.run(_scoped_body, rt, list(prompt_ids), dict(kwargs))
    stream = InklingStream(rt, body, context, len(prompt_ids), kwargs.get("max_tokens"))
    _count("streams.opened")
    stream._advance()
    return stream


#: A shared round's cost in ms on Bare Speed (M5 Max, 4K history; ``k1/rowcurve`` receipts): a fixed part, each
#: verify row, each proposal (the drafter), each stream that drafts (its drafter's fixed part and its decision), each
#: stream that only steps. Scaled per load by the depth controller's measured one-proposal round.
SHARED_COST_MS = {"fixed": 8.7, "row": 3.4, "proposal": 0.85, "drafting": 1.6, "plain": 0.3}
_SOLO_K1_MS = 8.7 + 2 * 3.4 + 0.85 + 1.6


def _expected(k, rate):
    total, chain = 1.0, 1.0
    for _ in range(int(k)):
        chain *= rate
        total += chain
    return total


def _choose_depths(rt, asking, mode="auto"):
    """Proposal counts for the flexible rounds (``RoundRequest.flexible``: greedy streams, whose tokens the count
    never changes, and with its switch unseeded sampled ones) that give the most expected tokens a ms across every
    stream at this boundary (Dinkelbach's iteration over the shared round's cost); the other streams keep their own
    counts. ``mode`` "plain" gives every flexible round none (one row a stream), "off" leaves them. Each flexible
    request keeps ``asked`` (its own choice) and may get fewer, down to none."""
    flexible = [r for _s, r in asking if getattr(r, "flexible", False)]
    if not flexible or mode == "off":
        return
    if mode == "plain":
        for r in flexible:
            r.proposals = 0
        return
    table = getattr(rt, "round_cost_ms", None)
    scale = 1.0
    try:
        if table and len(table) > 1 and float(table[1]) > 0:
            scale = min(3.0, max(0.33, float(table[1]) / _SOLO_K1_MS))
    except (TypeError, ValueError):
        scale = 1.0
    c = {name: value * scale for name, value in SHARED_COST_MS.items()}

    def cost(k):
        return c["row"] * (k + 1) + (c["drafting"] + c["proposal"] * k if k else c["plain"])

    def rate_of(request):
        rate = getattr(request, "rate", None)
        return 0.7 if rate is None else min(0.99, max(0.0, float(rate)))

    fixed_tokens = sum(_expected(r.proposals, rate_of(r)) for _s, r in asking if not getattr(r, "flexible", False))
    fixed_cost = c["fixed"] + sum(cost(int(r.proposals)) for _s, r in asking if not getattr(r, "flexible", False))
    choice = {id(r): int(r.asked) for r in flexible}
    ratio = 0.0
    for _ in range(12):
        for r in flexible:
            a = rate_of(r)
            best, value = 0, None
            for k in range(0, int(r.asked) + 1):
                v = _expected(k, a) - ratio * cost(k)
                if value is None or v > value + 1e-12:
                    best, value = k, v
            choice[id(r)] = best
        tokens = fixed_tokens + sum(_expected(choice[id(r)], rate_of(r)) for r in flexible)
        spent = fixed_cost + sum(cost(choice[id(r)]) for r in flexible)
        new_ratio = tokens / spent
        if abs(new_ratio - ratio) <= 1e-12:
            break
        ratio = new_ratio
    for r in flexible:
        r.proposals = choice[id(r)]


#: Streams from which a pipelined call splits them into two cohorts (fewer gain nothing: a cohort of one is served
#: alone).
PIPELINE_MIN = 4


def pipeline_enabled():
    """Two cohorts a call, each one's next round handed to the GPU while the other finishes its previous one (the
    host work of one half under the GPU time of the other). Off unless ``MTPLX_INKLING_PIPELINE=1``."""
    import os

    return os.environ.get("MTPLX_INKLING_PIPELINE", "off").strip().lower() in ("1", "on", "true", "yes")


def _serve_alone(stream, request, record):
    """A program round served alone at the stream's own count, then the body to its next boundary."""
    request.proposals = request.asked
    message = request
    while isinstance(message, PROGRAM_REQUESTS):
        try:
            reply = stream.context.run(message.serve)
        except Exception as exc:  # noqa: BLE001 - raised inside the body, where it asked
            message = stream._advance(error=exc)
            continue
        record.rows += int(message.proposals) + 1
        message = stream._advance(reply)


def _pipelined(rt, live, record):
    """Two cohorts: for each, deliver its rounds in flight (the previous call's), run its streams to their next
    requests and hand its shared rounds to the GPU without waiting. Returns the number of streams in shared rounds."""
    from .fast import shared, shared_round

    half = (len(live) + 1) // 2
    shared_streams = 0
    for cohort in (live[:half], live[half:]):
        for stream in cohort:
            stream._deliver()
        asking = []
        for stream in cohort:
            if stream.done:
                continue
            message = stream._advance()
            if isinstance(message, PROGRAM_REQUESTS):
                asking.append((stream, message))
        if len(asking) > 1:
            _choose_depths(rt, asking, shared_round.flexible_mode())
        for group in _groups(asking, shared.max_rows()):
            rounds = _shared_rounds(rt, group, record, wait=False) if len(group) > 1 else None
            if rounds is None:
                for stream, request in group:
                    _serve_alone(stream, request, record)
                continue
            shared_streams += len(group)
            _count(f"rounds.shared.n{len(group)}")
            for (stream, request), served in zip(group, rounds):
                stream._pending = (request, served)
    return shared_streams


def _groups(asking, limit):
    """Consecutive groups of (stream, request) whose verify rows fit one shared step."""
    groups, rows = [[]], 0
    for item in asking:
        need = int(item[1].proposals) + 1
        if groups[-1] and rows + need > limit:
            groups.append([])
            rows = 0
        groups[-1].append(item)
        rows += need
    return [g for g in groups if g]


def _shared_rounds(rt, group, record, wait=True):
    """Serve a group's program rounds as one shared round (``fast.shared_round``); None where it does not serve
    (the caller serves each alone). A failure of the shared work itself leaves every stream as it was (the shared
    round reads state and writes nothing) and is served alone, counted."""
    from .fast import shared_round

    shared_env = getattr(group[0][1], "_env_overrides", None)
    if any(getattr(request, "_env_overrides", None) != shared_env for _, request in group):
        return None
    try:
        with _scoped_env_overrides(shared_env), attention_phase("decode_verify"):
            rounds = shared_round.serve(rt, [request for _stream, request in group], wait=wait)
    except Exception as exc:  # noqa: BLE001 - the shared work failed: every stream's round alone, counted
        _count(f"fallback.shared_error.{type(exc).__name__}")
        return None
    if rounds is None:
        return None
    for (stream, request), served in zip(group, rounds):
        if isinstance(request, VerifyRequest):
            stream.context.run(_count_in_receipt, f"round.shared.copy.w{int(request.proposals) + 1}")
        else:
            stream.context.run(_count_in_receipt, f"round.shared.k{int(request.proposals)}")
            if int(request.proposals) != int(request.asked):
                stream.context.run(_count_in_receipt, f"round.shared.flexible_cut.{request.flexible}")
        record.rows += int(request.proposals) + 1
    return rounds


def _note_shared(request):
    """The route the body's round tape reads for a round served inside a shared step, set just before that body
    resumes (the notes are the process's last route, so each body's is written right before it reads it)."""
    from .fast import engine_site, round_program

    rows = int(request.proposals) + 1
    if isinstance(request, VerifyRequest):
        engine_site._note("shared", None, rows)
    else:
        round_program._note("shared", None, int(request.proposals))
        engine_site._note("shared", None, rows)


def _count_in_receipt(name):
    from .fast.routes import count

    count(name)


def run_round(rt, streams):
    """One round for every live stream in ``streams`` (each its own depth, proposals, decision and commit; its
    emitted tokens go to its own ``token_callback`` before this returns). Safe to call while another stream's
    ``open_stream`` is part-way through its prompt read (from that read's chunk callback): it touches only the
    streams it is given. Returns a ``RoundRecord``.

    With several live streams, each first runs to its round's request (its copy-lane, host and plain rounds run
    whole inside its own body, alone); the flexible rounds (greedy streams) get the proposal counts that give the most
    expected tokens a ms across the boundary (``_choose_depths``); the program rounds are then served as shared rounds
    of at most ``fast.shared.MAX_ROWS`` verify rows (``fast.shared_round``), each stream getting the round its solo
    call would return for its count, or alone at its own count where the shared round does not serve; then each
    stream finishes its round."""
    from .fast import shared, shared_round

    started = time.perf_counter()
    live = [s for s in streams if not s.done]
    record = RoundRecord(streams=len(live))
    if not live:
        return record
    called = live   # every stream this call advances (accounted at the end, finished or not)
    before = {id(s): len(s._boundary.tokens) if s._boundary is not None else 0 for s in live}
    company = len(live) > 1
    for stream in live:
        # Each body reads it in its own context: a round in company prices no depth (``DepthTableCheck``).
        stream.context.run(set_round_company, company)
    if len(live) >= PIPELINE_MIN and pipeline_enabled() and shared_round.enabled():
        shared_streams = _pipelined(rt, live, record)
        record.phases = {"pipelined": time.perf_counter() - started}
        _account(record, called, before, shared_streams, started)
        return record
    for stream in live:
        stream._deliver()   # rounds a pipelined call left in flight
    live = [s for s in live if not s.done]
    if len(live) <= 1:
        if live:
            _count("rounds.solo")
            live[0]._solo_round(record)
        _account(record, called, before, 0, started, route="solo")
        return record
    asking = []
    for stream in live:
        message = stream._advance()
        if isinstance(message, PROGRAM_REQUESTS):
            asking.append((stream, message))
    t_asked = time.perf_counter()
    shared_streams = 0
    if len(asking) > 1 and shared_round.enabled():
        _choose_depths(rt, asking, shared_round.flexible_mode())
    groups = _groups(asking, shared.max_rows())
    # Every group's shared round goes to the GPU before any stream finishes its round: with several groups, one
    # group's host work (its walks and commits) runs under the next group's GPU time.
    served = [(group, _shared_rounds(rt, group, record, wait=len(groups) == 1) if len(group) > 1 else None)
              for group in groups]
    t_served = time.perf_counter()
    commits = []
    for group, rounds in served:
        if rounds is not None:
            shared_streams += len(group)
            _count(f"rounds.shared.n{len(group)}")
        for i, (stream, request) in enumerate(group):
            if rounds is not None:
                _note_shared(request)
                message = stream._advance(rounds[i])
                if isinstance(message, CommitRequest):
                    commits.append((stream, message))
                else:
                    stream._serve_through(message)
            else:
                # Served alone: the stream's own proposal count, whatever the shared round would have taken.
                _serve_alone(stream, request, record)
    t_walked = time.perf_counter()
    if commits:
        _commit_together(commits)
    record.phases = {"to_request": t_asked - started, "serve": t_served - t_asked,
                     "finish": time.perf_counter() - t_served, "walk": t_walked - t_served,
                     "commit": time.perf_counter() - t_walked}
    _account(record, called, before, shared_streams, started)
    return record


def _commit_together(commits):
    """The commits the bodies of shared rounds asked for: the trunk rows of those that share a step's panel written
    together (``fast.shared_commit``), each finished in its own stream's context; the rest served alone. Every body
    then runs on to its next boundary."""
    from .fast import shared_commit

    try:
        with attention_phase("decode_verify"):
            written, _alone = shared_commit.write_together([message for _stream, message in commits])
    except Exception as exc:  # noqa: BLE001 - refused before any write: every stream commits alone, counted
        _count(f"fallback.shared_commit_error.{type(exc).__name__}")
        written = []
    together = {id(message) for message in written}
    for stream, message in commits:
        if stream.done:
            continue
        try:
            stream.context.run(message.finish if id(message) in together else message.serve)
        except Exception as exc:  # noqa: BLE001 - handed back to the body, which raises it where it asked
            stream._serve_through(stream._advance(error=exc))
            continue
        stream._serve_through(stream._advance(None))


def _account(record, live, before, shared_streams, started, route=None):
    for stream in live:
        stream.rounds += 1
        after = len(stream.output.tokens) if stream.output is not None else (
            len(stream._boundary.tokens) if stream._boundary is not None else before[id(stream)])
        record.emitted[id(stream)] = max(0, after - before[id(stream)])
    record.route = route or ("shared" if shared_streams else "sequential")
    if route is None and not shared_streams:
        _count(f"rounds.sequential.n{len(live)}")
    _finish_record(record, live, started)


def _finish_record(record, live, started):
    for stream in live:
        if stream.done:
            record.finished += 1
            record.failed += int(stream.error is not None)
    _count(f"rows.{record.route}", record.rows)
    record.seconds = time.perf_counter() - started


def finish_stream(rt, stream):
    """The stream's ``GenerationOutput`` (as ``generate()`` returns it), or its error raised for this request alone.
    Releases the stream's references to its cache (the output's final state keeps what the bank needs)."""
    if not stream.done:
        raise ValueError("finish_stream: the stream has not reached its end (run_round until stream.done)")
    stream._boundary = None
    stream._body = None
    if stream.error is not None:
        raise stream.error
    return stream.output


__all__ = ["InklingStream", "RoundRecord", "finish_stream", "open_stream", "route_counts", "run_round"]
