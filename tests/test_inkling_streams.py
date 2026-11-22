"""Several Inkling requests decoding at once through ``streams``: each stream is exactly its request alone.

* Streams opened together, joining late and leaving early, in any order, give every request the tokens, finish
  reason, streamed ids, receipts and final cache ``generate()`` gives it alone (the same seeds).
* A stream that fails stays failed alone: ``run_round`` returns, the others finish as alone, ``finish_stream``
  raises the error for that request only.
* Program rounds are asked of the driver (``RoundRequest``) and served inside the asking stream's own context;
  a round that raises raises inside the body, where it asked, alone and in a stream.
* Each stream's request receipts are its own, whatever runs between its rounds.
"""

from contextvars import ContextVar
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.generation import PromptState
from mtplx.models.inkling import generation, streams
from mtplx.models.inkling.fast import routes
from mtplx.sampling import SamplerConfig


class Runtime:
    """A 17-token model whose scores follow the last token, with the verify / commit / forward contract of
    ``InklingRuntime`` (the host decision path: penalties keep every round on the host)."""

    backend_id = "inkling2_loop"
    mtp_enabled = True
    trunk_entries = 1

    def __init__(self):
        self.verified = []
        self.drafter = SimpleNamespace(width=8, propose=lambda model, anchor, cache, count: mx.array([0] * count))
        self.model = None
        self.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda s: 100, decode=lambda ids: str(ids))

    def scores(self, token):
        return mx.array([6.0 if n == (token + 1) % 17 else (1.0 if n == (token + 2) % 17 else -8.0)
                         for n in range(17)])

    def verify(self, block, cache):
        cache[0].extend(block)
        features = [mx.array([[block]]).transpose(0, 2, 1)]
        return mx.stack([self.scores(t) for t in block]), features, None

    def commit(self, cache, features, tapes, kept, total):
        self.verified.append((kept, total))
        if kept < total:
            del cache[0][-(total - kept):]
        cache[1].extend(cache[0][-kept:])

    def forward_ar(self, ids, cache, **kwargs):
        t = ids.item()
        cache[0].append(t)
        cache[1].append(t)
        return self.scores(t)[None, None], mx.array([[[t]]])


def _prefill(rt, ids, **kwargs):
    return PromptState([list(ids), list(ids)], rt.scores(ids[-1])[None, None], mx.zeros((1, 1, 1)), None,
                       tuple(ids), 0.0, suffix_tokens=len(ids))


@pytest.fixture(autouse=True)
def _host_model(monkeypatch):
    monkeypatch.setattr(generation, "restore_or_prefill_prompt_state", _prefill)
    monkeypatch.setenv("MTPLX_INKLING_RECEIPT_TOKEN_HASH", "1")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1")
    # The toy runtime has no fast decoder: the tests that share a round fake the shared round and say so.
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "0")
    with mx.stream(mx.cpu):
        yield


REQUESTS = [  # prompt, seed, budget, stop ids, temperature, abort after n streamed
    ([0, 1, 2, 3, 4, 5, 6, 7, 12, 10, 11, 12, 13, 0, 1, 2, 3], 37, 20, set(), 1.0, None),
    ([5, 6, 7, 8, 9], 11, 13, {6}, 1.0, None),
    ([3, 3, 3, 4, 5, 3, 3, 3, 4], 5, 20, set(), 0.0, None),
    ([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 2, 2, set(), 1.0, None),
    ([9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 9, 8, 7], 99, 20, set(), 1.0, 3),
    ([2, 4, 6, 8, 10, 12, 14, 16], 7, 0, set(), 1.0, None),
]


def _kwargs(request, rt, streamed):
    prompt, seed, budget, stop, temperature, abort = request
    return dict(
        max_tokens=budget,
        sampler=SamplerConfig(temperature=temperature, top_p=1.0, top_k=0, presence_penalty=0.2,
                              frequency_penalty=0.11),
        depth=3, seed=seed, stop_token_ids=stop, token_callback=streamed.extend, prefill_callback=None,
        session_bank=None, session_id=f"s{seed}", session_restore_mode="clone", session_template_hash=None,
        session_draft_head_identity=None, session_policy_fingerprint=None, capture_final_state=True,
        commit_prompt_state_to_bank=False, vision_splice=None, constraint=None,
        abort_check=(lambda: len(streamed) >= abort) if abort else None, first_token_logprobs_top_k=None,
        store_prefix_snapshot=False,
    )


def _alone(request):
    rt, streamed = Runtime(), []
    out = generation.generate(rt, request[0], **_kwargs(request, rt, streamed))
    return out, streamed, rt.verified


def _summary(out, streamed, verified):
    final = out.final_state.final_trunk_cache if out.final_state is not None else None
    return (out.tokens, out.finish_reason, out.stats.inkling_output_ids_sha256, streamed, final, verified,
            out.stats.verify_calls, out.stats.accepted_drafts)


def _together(order, join_at, leave=None):
    """Every request as a stream; request i opens before round ``join_at[i]``; ``leave`` closes one early."""
    rts = [Runtime() for _ in REQUESTS]
    streamed = [[] for _ in REQUESTS]
    opened = {}
    records = []
    for round_no in range(64):
        for i in order:
            if i not in opened and join_at[i] <= round_no:
                opened[i] = streams.open_stream(rts[i], REQUESTS[i][0], **_kwargs(REQUESTS[i], rts[i], streamed[i]))
        live = [opened[i] for i in order if i in opened and not opened[i].done]
        if not live and len(opened) == len(REQUESTS):
            break
        if live:
            records.append(streams.run_round(rts[0], live))
    outs = {i: streams.finish_stream(rts[i], s) for i, s in opened.items()}
    return {i: _summary(outs[i], streamed[i], rts[i].verified) for i in outs}, records


def test_streams_together_are_each_request_alone():
    alone = {i: _summary(*_alone(r)) for i, r in enumerate(REQUESTS)}
    n = len(REQUESTS)
    for order, join_at in (
        (list(range(n)), [0] * n),
        (list(reversed(range(n))), [0] * n),
        ([2, 0, 5, 1, 4, 3], [0, 3, 1, 0, 7, 2]),
    ):
        together, records = _together(order, join_at)
        assert together == alone
        assert any(r.streams > 1 and r.route == "sequential" for r in records)
        assert all(sum(r.emitted.values()) >= 0 for r in records)


def test_a_failing_stream_fails_alone():
    alone = {i: _summary(*_alone(r)) for i, r in enumerate(REQUESTS)}
    rts = [Runtime() for _ in REQUESTS]
    streamed = [[] for _ in REQUESTS]

    class Broken(Exception):
        pass

    def broken_callback(ids):
        streamed[1].extend(ids)
        if len(streamed[1]) >= 3:
            raise Broken("callback")

    opened = []
    for i, request in enumerate(REQUESTS):
        kwargs = _kwargs(request, rts[i], streamed[i])
        if i == 1:
            kwargs["token_callback"] = broken_callback
        opened.append(streams.open_stream(rts[i], request[0], **kwargs))
    failed_in = []
    for _ in range(64):
        live = [s for s in opened if not s.done]
        if not live:
            break
        record = streams.run_round(rts[0], live)
        failed_in.append(record.failed)
    assert sum(failed_in) == 1
    assert opened[1].done and isinstance(opened[1].error, Broken)
    with pytest.raises(Broken):
        streams.finish_stream(rts[1], opened[1])
    for i, s in enumerate(opened):
        if i == 1:
            continue
        assert _summary(streams.finish_stream(rts[i], s), streamed[i], rts[i].verified) == alone[i]


_WHO = ContextVar("test_streams_who", default=None)


def _fake_body(name, rounds, log, fail_at=None):
    """A stream body that asks for ``rounds`` program rounds and records who served them."""
    _WHO.set(name)
    tokens, cache = [], [[], []]
    boundary = generation.Boundary(tokens, cache, 4)
    for r in range(rounds):
        yield boundary
        try:
            served = yield generation.RoundRequest(None, 0, cache, 3, position=4 + r, seed=1, temperature=1.0,
                                                   draft_temperature=1.0, commit=False, stops=(), remaining=9)
        except RuntimeError as exc:
            log.append((name, "raised", str(exc)))
            raise
        log.append((name, "served", served))
        tokens.append(r)
    return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())


def test_round_requests_are_served_in_the_asking_streams_context(monkeypatch):
    log = []

    def serve(self):
        if self.position == 6 and _WHO.get() == "b":
            raise RuntimeError("round failed")
        return (_WHO.get(), self.position)

    monkeypatch.setattr(generation.RoundRequest, "serve", serve)
    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: _fake_body(kwargs["name"], 3, log))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True)
    a = streams.open_stream(rt, [1, 2, 3, 4], name="a", max_tokens=9)
    b = streams.open_stream(rt, [1, 2, 3, 4], name="b", max_tokens=9)
    while not (a.done and b.done):
        streams.run_round(rt, [a, b])
    assert [e for e in log if e[0] == "a"] == [("a", "served", ("a", 4)), ("a", "served", ("a", 5)),
                                               ("a", "served", ("a", 6))]
    assert [e for e in log if e[0] == "b"] == [("b", "served", ("b", 4)), ("b", "served", ("b", 5)),
                                               ("b", "raised", "round failed")]
    assert streams.finish_stream(rt, a).tokens == [0, 1, 2]
    with pytest.raises(RuntimeError, match="round failed"):
        streams.finish_stream(rt, b)
    # Alone, the same failing round raises out of the blocking call, from inside the body.
    log.clear()
    with pytest.raises(RuntimeError, match="round failed"):
        _WHO.set("b")
        generation.run_alone(_fake_body("b", 3, log))
    assert log[-1] == ("b", "raised", "round failed")


def test_each_stream_counts_into_its_own_receipt(monkeypatch):
    seen = {}

    def body(name, rounds):
        with generation_scope() as receipt:
            seen[name] = receipt
            tokens, cache = [], [[], []]
            boundary = generation.Boundary(tokens, cache, 1)
            for _ in range(rounds):
                yield boundary
                routes.count(f"test.{name}")
                tokens.append(0)
        return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())

    from mtplx.models.inkling.fast.decoder import fast_request_scope as generation_scope

    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: body(kwargs["name"], kwargs["rounds"]))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True)
    a = streams.open_stream(rt, [1], name="a", rounds=2, max_tokens=4)
    b = streams.open_stream(rt, [1], name="b", rounds=4, max_tokens=4)
    while not (a.done and b.done):
        streams.run_round(rt, [b, a])
    assert seen["a"].get("test.a") == 2 and "test.b" not in seen["a"]
    assert seen["b"].get("test.b") == 4 and "test.a" not in seen["b"]
    assert routes.request_receipt.get() is None


def _request(proposals, flexible, rate):
    return generation.RoundRequest(None, 0, None, proposals, position=0, seed=1,
                                   temperature=0.0 if flexible else 1.0, draft_temperature=0.0, commit=False,
                                   stops=(), remaining=99, flexible=flexible, rate=rate)


def test_flexible_rounds_take_the_most_tokens_a_ms_across_the_boundary():
    rt = SimpleNamespace(round_cost_ms=None)
    # Four greedy streams: at this many rows a plain step each yields more tokens a ms than any drafting.
    asking = [(None, _request(3, True, 0.7)) for _ in range(4)]
    streams._choose_depths(rt, asking)
    assert [r.proposals for _s, r in asking] == [0, 0, 0, 0]
    assert all(r.asked == 3 for _s, r in asking)
    # Two greedy streams that accept well: drafting still pays, never past their own count.
    asking = [(None, _request(3, True, 0.75)) for _ in range(2)]
    streams._choose_depths(rt, asking)
    assert [r.proposals for _s, r in asking] == [2, 2]
    # A sampled stream keeps its own count (its tokens depend on it); its greedy company is cut.
    asking = [(None, _request(3, False, 0.7))] + [(None, _request(3, True, 0.7)) for _ in range(3)]
    streams._choose_depths(rt, asking)
    assert [r.proposals for _s, r in asking] == [3, 0, 0, 0]


def _flexible_body(name, rounds, log):
    tokens, cache = [], [[], []]
    boundary = generation.Boundary(tokens, cache, 4)
    for r in range(rounds):
        yield boundary
        served = yield generation.RoundRequest(None, 0, cache, 3, position=4 + r, seed=1, temperature=0.0,
                                               draft_temperature=0.0, commit=False, stops=(), remaining=9,
                                               flexible="greedy", rate=0.7)
        log.append((name, served))
        tokens.append(r)
    return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())


def test_flexible_rounds_are_cut_only_inside_a_shared_round(monkeypatch):
    from mtplx.models.inkling.fast import shared_round

    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    log, given = [], []

    def shared(rt, requests, **_options):
        given.append([r.proposals for r in requests])
        return [("shared", r.proposals) for r in requests]

    monkeypatch.setattr(shared_round, "serve", shared)
    monkeypatch.setattr(generation.RoundRequest, "serve", lambda self: ("alone", self.proposals))
    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: _flexible_body(kwargs["name"], 2, log))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None)

    def run():
        made = [streams.open_stream(rt, [1, 2, 3, 4], name=n, max_tokens=9) for n in "abcd"]
        while not all(s.done for s in made):
            streams.run_round(rt, made)
        return [streams.finish_stream(rt, s).tokens for s in made]

    assert run() == [[0, 1]] * 4
    assert given == [[0, 0, 0, 0]] * 2
    assert all(served == ("shared", 0) for _n, served in log)
    # The shared round declines: each stream's round alone, at its own count.
    log.clear()
    monkeypatch.setattr(shared_round, "serve", lambda rt, requests, **_options: None)
    assert run() == [[0, 1]] * 4
    assert log and all(served == ("alone", 3) for _n, served in log)


def test_which_rounds_may_be_cut(monkeypatch):
    kind = generation.flexible_kind_of
    monkeypatch.delenv("MTPLX_INKLING_PLAIN_UNSEEDED", raising=False)
    assert kind(0.0, True, True) == "greedy"            # greedy: the same tokens at any count (class A)
    assert kind(0.0, False, True) is None               # an explicit depth is kept
    assert kind(1.0, True, True) is None                # seeded sampled: its solo tokens are the contract
    assert kind(1.0, True, False) is None               # unseeded sampled: only behind the switch (class B)
    monkeypatch.setenv("MTPLX_INKLING_PLAIN_UNSEEDED", "1")
    assert kind(1.0, True, False) == "unseeded"
    assert kind(1.0, True, True) is None
    assert kind(0.7, False, False) is None


def test_plain_and_off_modes():
    rt = SimpleNamespace(round_cost_ms=None)
    asking = [(None, _request(2, False, 0.7))] + [(None, _request(3, "greedy", 0.9)) for _ in range(2)]
    streams._choose_depths(rt, asking, "plain")
    assert [r.proposals for _s, r in asking] == [2, 0, 0]
    asking = [(None, _request(3, "greedy", 0.9)) for _ in range(5)]
    streams._choose_depths(rt, asking, "off")
    assert [r.proposals for _s, r in asking] == [3] * 5


def test_every_group_goes_to_the_gpu_before_any_stream_finishes(monkeypatch):
    from mtplx.models.inkling.fast import shared_round

    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    order = []

    def body(name):
        tokens, cache = [], [[], []]
        boundary = generation.Boundary(tokens, cache, 4)
        yield boundary
        served = yield generation.RoundRequest(None, 0, cache, 7, position=4, seed=1, temperature=1.0,
                                               draft_temperature=1.0, commit=False, stops=(), remaining=9)
        order.append(("finished", name, served))
        tokens.append(0)
        return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())

    def shared(rt, requests, wait=True):
        order.append(("served", len(requests), wait))
        return [("shared", r.proposals) for r in requests]

    monkeypatch.setattr(shared_round, "serve", shared)
    monkeypatch.setattr(generation.RoundRequest, "serve", lambda self: ("alone", self.proposals))
    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: body(kwargs["name"]))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None)
    made = [streams.open_stream(rt, [1, 2, 3, 4], name=n, max_tokens=9) for n in "abcdefghi"]
    streams.run_round(rt, made)
    # 9 streams of 8 rows: groups of 4, 4 and 1; both shared groups go out (not waited for) before any stream
    # finishes, the lone ninth stream is served alone in its turn.
    assert order[:2] == [("served", 4, False), ("served", 4, False)]
    assert [e[1] for e in order[2:]] == list("abcdefghi")
    assert order[-1] == ("finished", "i", ("alone", 7))


def test_pipelined_calls_give_each_stream_its_rounds_in_order(monkeypatch):
    from mtplx.models.inkling.fast import shared_round

    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "1")
    log, submitted = [], []

    def body(name, rounds):
        tokens, cache = [], [[], []]
        boundary = generation.Boundary(tokens, cache, 4)
        for r in range(rounds):
            yield boundary
            served = yield generation.RoundRequest(None, 0, cache, 3, position=4 + r, seed=1, temperature=1.0,
                                                   draft_temperature=1.0, commit=False, stops=(), remaining=9)
            log.append((name, r, served))
            tokens.append(r)
        return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())

    def shared(rt, requests, wait=True):
        submitted.append((len(requests), wait, [r.position for r in requests]))
        return [("shared", r.position) for r in requests]

    monkeypatch.setattr(shared_round, "serve", shared)
    monkeypatch.setattr(generation.RoundRequest, "serve", lambda self: ("alone", self.position))
    rounds_of = {"a": 3, "b": 3, "c": 2, "d": 3, "e": 1}
    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: body(kwargs["name"], rounds_of[kwargs["name"]]))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None)
    made = [streams.open_stream(rt, [1, 2, 3, 4], name=n, max_tokens=9) for n in "abcde"]
    first = streams.run_round(rt, made)
    # The first call hands both cohorts' rounds to the GPU (abc, de), not waited for; nothing is delivered yet.
    assert submitted == [(3, False, [4, 4, 4]), (2, False, [4, 4])]
    assert log == [] and sum(first.emitted.values()) == 0
    calls = 1
    while not all(s.done for s in made):
        streams.run_round(rt, made)
        calls += 1
    # Each stream received its rounds in order, each the round served for its own position (shared, or alone
    # where its cohort had no company left).
    for name, rounds in rounds_of.items():
        mine = [(r, served) for n, r, served in log if n == name]
        assert [r for r, _ in mine] == list(range(rounds))
        assert all(served[1] == 4 + r and served[0] in ("shared", "alone") for r, served in mine)
    assert [streams.finish_stream(rt, s).tokens for s in made] == [list(range(rounds_of[n])) for n in "abcde"]


def test_a_stream_closed_with_a_round_in_flight_drops_it(monkeypatch):
    from mtplx.models.inkling.fast import shared_round

    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "1")
    log = []
    monkeypatch.setattr(shared_round, "serve", lambda rt, requests, **_o: [("shared", r.position) for r in requests])
    monkeypatch.setattr(generation.RoundRequest, "serve", lambda self: ("alone", self.position))
    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: _flexible_body(kwargs["name"], 3, log))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None)
    made = [streams.open_stream(rt, [1, 2, 3, 4], name=n, max_tokens=9) for n in "abcd"]
    streams.run_round(rt, made)
    made[1].close()
    assert made[1].done and made[1]._pending is None
    # Back to calls without the pipeline: the rounds still in flight are delivered first, then the usual round.
    monkeypatch.setenv("MTPLX_INKLING_PIPELINE", "0")
    while not all(s.done for s in made):
        streams.run_round(rt, made)
    assert [e[0] for e in log].count("b") == 0
    for n in "acd":
        assert [e for e in log if e[0] == n] and len([e for e in log if e[0] == n]) == 3


def test_the_shared_combine_never_asks_more_than_256_threads():
    from mtplx.models.inkling.fast import shared

    for rows in range(1, shared.MAX_ROWS + 1):
        cols = shared.combine_cols(rows)
        assert cols * rows <= 256 and 2304 % cols == 0, rows


def test_a_refused_thread_group_refuses_that_shape_and_narrows_the_shared_step(monkeypatch, capsys):
    from mtplx.models.inkling.launch_limits import GroupRefused
    from mtplx.models.inkling.fast import proofs, shared

    monkeypatch.setattr(proofs, "_MEMORY", [])
    monkeypatch.setattr(shared, "_CAP", {"rows": shared.MAX_ROWS})
    refused = GroupRefused("mtplx_inkling_fast_attend_merge_streams", 1024, 704, "test hook")
    assert shared.dispatch_refused(refused)
    assert shared.dispatch_refused(ValueError("[metal::Device] Thread group size (800) is greater than the maximum "
                                              "allowed threads per threadgroup (704)."))
    assert not shared.dispatch_refused(ValueError("a shape mismatch"))
    with routes.capture_counts() as box:
        shared.record_dispatch_refusal(24, str(refused), shared.key_of([8, 8, 8]))
        shared.record_dispatch_refusal(12, str(refused), shared.key_of([4, 4, 4]))
        shared.record_verdict(shared.key_of([1, 1], attend=True), True)
        shared.record_verdict(shared.key_of([2] * 9 + [1], attend=True), True)
        shared.record_verdict(shared.key_of([3, 4], attend=False), True)
    assert shared.max_rows() == 11
    assert shared.verdict(shared.key_of([8, 8, 8])) is False and shared.verdict(shared.key_of([4, 4, 4])) is False
    assert box["shared.dispatch_refused.r24"] == 1 and box["shared.dispatch_refused.r12"] == 1
    # A proof with the multi-stream attention covers its launches' stream counts (each one a kernel of its own).
    assert box["shared.proof.r2sa2.proved"] == 1 and box["shared.proof.r19sa8-2.proved"] == 1
    assert box["shared.proof.r7.proved"] == 1
    assert shared.key_of([3, 4], attend=True) != shared.key_of([2, 2, 3], attend=True)
    assert shared.key_of([3, 4], attend=False) == shared.key_of([2, 2, 3], attend=False)
    # One line the first time, not one per narrower shape.
    assert capsys.readouterr().out.count("refused a launch of a") == 1


def test_the_multi_stream_attention_is_on_unless_switched_off_or_refused(monkeypatch):
    from mtplx.models.inkling.fast import shared

    monkeypatch.setattr(shared, "_ATTEND_REFUSED", [])
    monkeypatch.delenv("MTPLX_INKLING_STREAMS_ATTEND", raising=False)
    assert shared.streams_attend_enabled()
    monkeypatch.setenv("MTPLX_INKLING_STREAMS_ATTEND", "0")
    assert not shared.streams_attend_enabled()
    monkeypatch.setenv("MTPLX_INKLING_STREAMS_ATTEND", "1")
    shared._ATTEND_REFUSED.append("mtplx_inkling_fast_attend_merge_streams: refused")
    assert not shared.streams_attend_enabled()


def _forced_copy(monkeypatch):
    """The copy lane proposes three tokens every third round (the toy model mostly follows token + 1)."""
    from mtplx.models.inkling import copy_draft

    def propose(self, tokens, remaining, constraint=None):
        if len(tokens) % 3 == 1 and remaining > 3:
            last = tokens[-1]
            return [(last + 1) % 17, (last + 2) % 17, (last + 3) % 17]
        return None

    monkeypatch.setattr(copy_draft.PromptCopy, "propose", propose)


def test_copy_rounds_are_asked_of_the_driver_and_may_ride_a_shared_round(monkeypatch):
    from mtplx.models.inkling.fast import shared_round

    _forced_copy(monkeypatch)
    monkeypatch.setenv("MTPLX_INKLING_SHARED_COPY", "0")
    inline = {i: _summary(*_alone(r)) for i, r in enumerate(REQUESTS)}
    monkeypatch.setenv("MTPLX_INKLING_SHARED_COPY", "1")
    alone = {i: _summary(*_alone(r)) for i, r in enumerate(REQUESTS)}
    assert alone == inline                       # alone, the driver serves the verify at once: the same call
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    seen = []

    def shared(rt, requests, **_options):
        # each request's own serve, as one shared call: what a shared step gives every stream
        seen.append([type(r).__name__ for r in requests])
        return [r.serve() for r in requests]

    monkeypatch.setattr(shared_round, "serve", shared)
    n = len(REQUESTS)
    together, records = _together(list(range(n)), [0] * n)
    assert together == alone
    assert any(len(call) > 1 and set(call) == {"VerifyRequest"} for call in seen)
    assert any(r.route == "shared" for r in records)
    # Switched off, a copy round verifies inline again (alone and together the same tokens).
    monkeypatch.setenv("MTPLX_INKLING_SHARED_COPY", "0")
    seen.clear()
    together, _records = _together(list(range(n)), [0] * n)
    assert together == alone
    assert not seen


def test_a_copy_verify_and_a_program_round_share_one_call(monkeypatch):
    from mtplx.models.inkling.fast import shared_round

    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    log = []

    def body(name, copy):
        tokens, cache = [], [[], []]
        boundary = generation.Boundary(tokens, cache, 4)
        yield boundary
        if copy:
            reply = yield generation.VerifyRequest(None, [7, 8, 9, 10], cache)
        else:
            reply = yield generation.RoundRequest(None, 0, cache, 2, position=4, seed=1, temperature=1.0,
                                                  draft_temperature=1.0, commit=False, stops=(), remaining=9)
        log.append((name, reply))
        tokens.append(0)
        return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())

    def shared(rt, requests, **_options):
        log.append(("served", [(type(r).__name__, r.proposals) for r in requests]))
        return [("verify", len(r.block)) if isinstance(r, generation.VerifyRequest) else ("round", r.proposals)
                for r in requests]

    monkeypatch.setattr(shared_round, "serve", shared)
    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: body(kwargs["name"], kwargs["copy"]))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None)
    made = [streams.open_stream(rt, [1, 2, 3, 4], name=n, copy=c, max_tokens=9) for n, c in (("a", True), ("b", False))]
    record = streams.run_round(rt, made)
    assert log == [("served", [("VerifyRequest", 3), ("RoundRequest", 2)]), ("a", ("verify", 4)),
                   ("b", ("round", 2))]
    assert record.route == "shared" and record.rows == 7


def test_the_shared_round_is_off_by_default(monkeypatch):
    from mtplx.models.inkling.fast import shared, shared_round, shared_site

    monkeypatch.delenv("MTPLX_INKLING_SHARED_ROUND", raising=False)
    assert not shared_round.enabled()
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "1")
    assert shared_round.enabled()
    monkeypatch.setenv("MTPLX_INKLING_SHARED_ROUND", "0")
    assert not shared_round.enabled()
    # its parts: the multi-stream attention and copy rounds in company on, the native replay of the step off
    monkeypatch.delenv("MTPLX_INKLING_STREAMS_ATTEND", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_SHARED_COPY", raising=False)
    monkeypatch.delenv("MTPLX_INKLING_SHARED_NATIVE", raising=False)
    monkeypatch.setattr(shared, "_ATTEND_REFUSED", [])
    assert shared.streams_attend_enabled() and generation.copy_rounds_shared() and not shared_site.enabled()


def test_a_round_in_company_prices_no_depth(monkeypatch):
    """A stream's round in company (shared, or served in turn beside others) carries the other streams' rows or turns
    in its wall time: the depth table check reads rounds alone only (``generation.round_in_company``)."""
    seen = []

    def body(name):
        tokens, cache = [], [[], []]
        for _ in range(3):
            yield generation.Boundary(tokens, cache, 4)
            seen.append((name, generation.round_in_company()))
            tokens.append(0)
        return SimpleNamespace(tokens=tokens, finish_reason="length", stats=SimpleNamespace())

    monkeypatch.setattr(streams, "_scoped_body", lambda rt, prompt, kwargs: body(kwargs["name"]))
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, round_cost_ms=None)
    a, b = (streams.open_stream(rt, [1, 2, 3, 4], name=n, max_tokens=9) for n in ("a", "b"))
    streams.run_round(rt, [a, b])
    assert seen and all(company for _name, company in seen)
    seen.clear()
    streams.run_round(rt, [a])                       # one stream alone this call
    assert seen and not any(company for _name, company in seen)
    assert generation.round_in_company() is False    # set in each stream's own context, never the caller's
