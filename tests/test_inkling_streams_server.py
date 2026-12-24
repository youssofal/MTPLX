"""The stream route through the server's real generation body, on a fake engine (no model).

Each request runs ``openai._run_generation_steps`` as a stream of the hub; the fake engine's tokens are a pure function
of (seed, position), as the real engine's draws are, so a stream's output alone and with company must be equal.
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.server import openai
from mtplx.server import inkling_streams as openai_streams
from mtplx.server.inkling_streams import StreamHub
from tests.test_server_openai import _fake_streaming_session_state


def token_for(seed: int, position: int) -> int:
    return 65 + (seed * 31 + position * 7) % 26


class FakeInklingStream:
    def __init__(self, prompt_ids, kwargs):
        self.prompt = list(prompt_ids)
        self.kwargs = dict(kwargs)
        self.max_tokens = int(kwargs["max_tokens"])
        self.seed = int(kwargs["seed"])
        self.stops = set(kwargs.get("stop_token_ids") or ())
        self.tokens: list[int] = []
        self.done = False
        self.error: BaseException | None = None
        self.finish_reason: str | None = None
        self.closed = False

    def reserve_bytes(self, window=None):
        return max(0, self.max_tokens - len(self.tokens)) * 1000

    def kv_bytes(self):
        return (len(self.prompt) + len(self.tokens)) * 1000

    def close(self):
        self.closed = True


class FakeStreams:
    """The engine's three stream calls, with the semantics K1's `streams.py` documents."""

    def __init__(self, *, chunk=4, per_round=2, fail_seed=None, fail_after=None, cold=False):
        self.eos: set[int] = set()
        # cold: the read reports no chunk to its callback and calls the generic boundary hook between its chunks, as
        # the cold prompt read (`mtplx.generation._prefill`) does.
        self.cold = cold
        # seed -> the exact text that stream writes, one character a token, then it stops ("stop").
        self.scripts: dict[int, str] = {}
        self.chunk = chunk
        self.per_round = per_round
        self.fail_seed = fail_seed
        self.fail_after = fail_after
        self.widths: list[int] = []
        self.opened: list[int] = []
        self.lock = threading.Lock()

    def _emit(self, stream, count):
        callback = stream.kwargs.get("token_callback")
        abort = stream.kwargs.get("abort_check")
        for _ in range(count):
            if stream.done:
                return
            if abort is not None and abort():
                stream.done, stream.finish_reason = True, "stop"
                return
            if self.fail_seed is not None and stream.seed == self.fail_seed and len(stream.tokens) >= (self.fail_after or 0):
                stream.done, stream.error = True, FloatingPointError("non-finite logits row")
                return
            script = self.scripts.get(stream.seed)
            if script is not None:
                if len(stream.tokens) >= len(script):
                    stream.done, stream.finish_reason = True, "stop"
                    return
                token = ord(script[len(stream.tokens)])
            else:
                token = token_for(stream.seed, len(stream.prompt) + len(stream.tokens))
            stream.tokens.append(token)
            if callback is not None:
                callback([token])
            if token in stream.stops or token in self.eos:
                stream.done, stream.finish_reason = True, "stop"
            elif len(stream.tokens) >= stream.max_tokens:
                stream.done, stream.finish_reason = True, "length"

    def open_stream(self, rt, prompt_ids, **kwargs):
        from mtplx.generation import _prefill_boundary

        callback = kwargs.get("prefill_callback")
        for start in range(0, len(prompt_ids), self.chunk):
            if self.cold:
                _prefill_boundary()
            elif callback is not None:
                callback({"phase": "chunk", "tokens_done": min(len(prompt_ids), start + self.chunk),
                          "tokens_total": len(prompt_ids)})
        stream = FakeInklingStream(prompt_ids, kwargs)
        with self.lock:
            self.opened.append(stream.seed)
        if stream.max_tokens:
            self._emit(stream, 1)
        return stream

    def run_round(self, rt, streams):
        with self.lock:
            self.widths.append(len(streams))
        for stream in streams:
            self._emit(stream, self.per_round)

    def finish_stream(self, rt, stream):
        if stream.error is not None:
            raise stream.error
        tokens = list(stream.tokens)
        stats = {"prompt_eval_time_s": 0.001, "cache_restore_time_s": 0.0, "generated_tokens": len(tokens),
                 "elapsed_s": 0.01, "tok_s": 100.0}
        return SimpleNamespace(
            tokens=tokens,
            text="".join(chr(t) for t in tokens),
            stats=SimpleNamespace(to_dict=lambda: dict(stats)),
            final_state=None,
            finish_reason=stream.finish_reason,
        )


@pytest.fixture
def served(monkeypatch):
    state = _fake_streaming_session_state()
    state.draft_sampler = None
    state.requests_completed = 0
    state.runtime.backend_id = "inkling2_loop"
    state.runtime.drafter = SimpleNamespace(width=8)
    scheduler = ModelWorkScheduler(name="test-streams", idle_grace_s=0.0)
    state.model_scheduler = scheduler
    fake = FakeStreams()
    monkeypatch.setattr(openai, "_inkling_stream_calls", lambda: fake)

    def blocking_generate_mtpk(runtime, prompt_ids, **kwargs):
        # The blocking route over the same engine: open, one-stream rounds, finish.
        stream = fake.open_stream(runtime, prompt_ids, **openai._inkling_generate_kwargs(kwargs))
        while not stream.done:
            fake.run_round(runtime, [stream])
        return fake.finish_stream(runtime, stream)

    monkeypatch.setattr(openai, "generate_mtpk", blocking_generate_mtpk)
    state.inkling_streams = StreamHub(
        scheduler=scheduler,
        run_round=lambda streams: fake.run_round(state.runtime, streams),
        cap=16,
        cap_receipt={"cap": 16, "reason": "test"},
        lock=state.lock,
        module_slots=(openai._stream_module_slots_get, openai._stream_module_slots_set),
        read_share=None,  # a round at every boundary of a read: the tests count them
    )
    yield state, fake
    state.inkling_streams.shutdown()
    scheduler.shutdown(wait=False, cancel_futures=True)


def request(state, seed, *, max_tokens=12, prompt=None, cancel_event=None, background=False, priority=0):
    prompt_ids = list(prompt or [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    return openai._run_generation_dispatched(
        state,
        prompt_ids,
        batch_key="chat.stream",
        response_id=f"chatcmpl-test-{seed}",
        max_tokens=max_tokens,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        seed=seed,
        generation_mode="mtp",
        request_observability={"request_id": f"chatcmpl-test-{seed}", **({"request_priority": priority} if priority else {})},
        streaming_response=True,
        token_callback=lambda tokens: None,
        cancel_event=cancel_event,
        background_request=background,
    )


def hold_owner(scheduler):
    """Occupy the model-owner thread until released: requests submitted meanwhile queue in the hub."""

    release, started = threading.Event(), threading.Event()

    def hold():
        started.set()
        release.wait(10)

    scheduler.submit_foreground(hold, batch_key="test.hold")
    assert started.wait(5)
    return release


def wait_submitted(state, count, timeout=10.0):
    deadline = time.monotonic() + timeout
    while state.inkling_streams.snapshot()["submitted"] < count:
        if time.monotonic() > deadline:
            got = state.inkling_streams.snapshot()["submitted"]
            raise AssertionError(f"only {got} of {count} requests reached the hub")
        time.sleep(0.002)


def wait_for(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition not reached")
        time.sleep(0.002)


def solo_tokens(seed, prompt_len, max_tokens):
    return [token_for(seed, prompt_len + i) for i in range(max_tokens)]


def concurrently(fn, args_list, *, state=None):
    """Run every call at once. With ``state``, all of them are queued in the hub before it starts (in no set
    order), so the burst is a burst whatever the machine's speed."""

    results, errors = {}, {}
    release = None
    base = 0
    if state is not None:
        base = state.inkling_streams.snapshot()["submitted"]
        release = hold_owner(state.model_scheduler)

    def run(key, args):
        try:
            results[key] = fn(*args)
        except BaseException as exc:  # noqa: BLE001
            errors[key] = exc

    threads = [threading.Thread(target=run, args=(key, args)) for key, args in args_list]
    try:
        for t in threads:
            t.start()
        if state is not None:
            wait_submitted(state, base + len(args_list))
    finally:
        if release is not None:
            release.set()
    for t in threads:
        t.join(20)
    return results, errors


def test_lone_request_rides_one_stream_rounds_and_matches_the_blocking_route(served):
    state, fake = served
    via_hub = request(state, 7)
    assert via_hub["tokens"] == solo_tokens(7, 10, 12)
    assert set(fake.widths) == {1}
    receipt = via_hub["stats"]["inkling_streams"]
    assert receipt["max_streams_per_round"] == 1 and receipt["shared_rounds"] == 0
    assert via_hub["stats"]["scheduler_lane"] == "inkling_streams"
    # The blocking route (an owner-thread caller) gives the same tokens.
    blocking = state.model_scheduler.submit_foreground(lambda: request(state, 7), batch_key="test").result(10)
    assert blocking["tokens"] == via_hub["tokens"]


def test_two_requests_at_once_share_rounds_and_keep_their_own_tokens(served):
    state, fake = served
    results, errors = concurrently(lambda seed: request(state, seed, max_tokens=24), [(1, (1,)), (2, (2,))],
                                   state=state)
    assert not errors, errors
    for seed in (1, 2):
        assert results[seed]["tokens"] == solo_tokens(seed, 10, 24)
    assert max(fake.widths) == 2
    assert max(r["stats"]["inkling_streams"]["max_streams_per_round"] for r in results.values()) == 2


def test_burst_of_sixteen(served):
    state, fake = served
    fake.chunk = 16  # each 10-token prompt is one chunk: one round of the decoding streams during each newcomer's read
    seeds = list(range(100, 116))
    # One newcomer opens a hub turn, and each turn is two rounds for the open streams (one during the newcomer's
    # read, one after it): 80 to 86 tokens (40 or more rounds at two tokens a round) keep the first one decoding
    # until the sixteenth opens.
    results, errors = concurrently(lambda seed: request(state, seed, max_tokens=80 + seed % 7),
                                   [(s, (s,)) for s in seeds], state=state)
    assert not errors, errors
    for seed in seeds:
        assert results[seed]["tokens"] == solo_tokens(seed, 10, 80 + seed % 7)
    snap = state.inkling_streams.snapshot()
    assert snap["peak_open"] == 16 and max(fake.widths) == 16, {k: snap[k] for k in ("peak_open", "admission_waits",
                                                                                     "handbacks", "pumps")}
    assert snap["failed"] == 0 and snap["finished"] == 16
    # Every stream shared its rounds; none waited for another's whole answer before its first round.
    receipts = [results[seed]["stats"]["inkling_streams"] for seed in seeds]
    assert all(r["max_streams_per_round"] >= 2 and r["shared_rounds"] >= 1 for r in receipts)


def test_max_tokens_and_stop_end_one_stream_while_others_run(served):
    state, fake = served
    stop_token = token_for(5, 10 + 3)
    fake.eos = {stop_token}

    def expected(seed, max_tokens):
        out = []
        for token in solo_tokens(seed, 10, max_tokens):
            out.append(token)
            if token == stop_token:
                break
        return out

    specs = [("short", (6, 3)), ("long", (9, 30)), ("stop", (5, 30))]
    results, errors = concurrently(lambda seed, max_tokens: request(state, seed, max_tokens=max_tokens), specs,
                                   state=state)
    assert not errors, errors
    for name, (seed, max_tokens) in specs:
        assert results[name]["tokens"] == expected(seed, max_tokens), name
    assert results["stop"]["tokens"][-1] == stop_token and len(results["stop"]["tokens"]) == 4


def test_a_failing_stream_fails_only_its_request(served, monkeypatch):
    state, fake = served
    fake.fail_seed, fake.fail_after = 13, 3
    results, errors = concurrently(lambda seed: request(state, seed, max_tokens=20), [(s, (s,)) for s in (12, 13, 14)],
                                   state=state)
    assert isinstance(errors.get(13), FloatingPointError), errors
    assert results[12]["tokens"] == solo_tokens(12, 10, 20)
    assert results[14]["tokens"] == solo_tokens(14, 10, 20)


def test_client_disconnect_mid_stream_ends_only_that_stream(served):
    state, fake = served
    cancel = threading.Event()
    fake.per_round = 1
    original = fake.run_round

    def run_round(rt, streams):
        original(rt, streams)
        # Disconnect stream 21 once it has a few tokens.
        for s in streams:
            if s.seed == 21 and len(s.tokens) >= 4:
                cancel.set()

    fake.run_round = run_round
    results, errors = concurrently(
        lambda seed, ev: request(state, seed, max_tokens=40, cancel_event=ev),
        [(20, (20, None)), (21, (21, cancel))],
        state=state,
    )
    assert results[20]["tokens"] == solo_tokens(20, 10, 40)
    if 21 in results:
        got = results[21]["tokens"]
        assert len(got) < 40 and got == solo_tokens(21, 10, len(got))
    else:
        assert "cancel" in type(errors[21]).__name__.lower() or "cancel" in str(errors[21]).lower()


def test_a_newcomers_read_lets_decoding_streams_move(served):
    state, fake = served
    fake.chunk = 1  # one callback per prompt token: a 79-chunk read for the newcomer
    box = {}
    release = hold_owner(state.model_scheduler)
    try:
        first = threading.Thread(target=lambda: box.setdefault("first", request(state, 30, max_tokens=200)))
        first.start()
        wait_submitted(state, 1)
        second = threading.Thread(
            target=lambda: box.setdefault("second", request(state, 31, max_tokens=4, prompt=list(range(1, 80))))
        )
        second.start()
        wait_submitted(state, 2)
    finally:
        release.set()
    second.join(20)
    first.join(20)
    assert box["second"]["tokens"] == solo_tokens(31, 79, 4)
    assert box["first"]["tokens"] == solo_tokens(30, 10, 200)
    snap = state.inkling_streams.snapshot()
    # The decoding stream took one round between every two of the newcomer's 79 chunks.
    assert snap["rounds_during_reads"] == 79
    assert box["first"]["stats"]["inkling_streams"]["rounds_during_other_reads"] == 79


def test_a_cold_read_lets_decoding_streams_move_through_the_boundary_hook(served):
    # The same as above for a cold prompt read, which tells its callback nothing and calls the boundary hook between
    # its spans: the stream route sets the hook for its reads, so the decoder still takes a round between chunks.
    state, fake = served
    fake.chunk, fake.cold = 1, True
    box = {}
    release = hold_owner(state.model_scheduler)
    try:
        first = threading.Thread(target=lambda: box.setdefault("first", request(state, 30, max_tokens=200)))
        first.start()
        wait_submitted(state, 1)
        second = threading.Thread(
            target=lambda: box.setdefault("second", request(state, 31, max_tokens=4, prompt=list(range(1, 80))))
        )
        second.start()
        wait_submitted(state, 2)
    finally:
        release.set()
    second.join(20)
    first.join(20)
    assert box["second"]["tokens"] == solo_tokens(31, 79, 4)
    assert box["first"]["tokens"] == solo_tokens(30, 10, 200)
    snap = state.inkling_streams.snapshot()
    # The first stream's own read (alone) called the hook too: with nobody decoding, those calls count nothing.
    assert snap["read_boundaries"] == 79 and snap["rounds_during_reads"] == 79
    assert box["first"]["stats"]["inkling_streams"]["rounds_during_other_reads"] == 79


def test_the_cold_read_hook_runs_between_spans_and_leaves_the_read_unchanged(monkeypatch):
    # The generic cold read (`_prefill`) with the hook set and without: the same spans, the same logits and hidden,
    # and one call after each span of the prompt's body.
    import mlx.core as mx

    from mtplx.generation import _prefill, prefill_boundary_hook
    from tests.test_generation_sustained import TinyModel, _runtime

    # The serving profile's chunked reads (`mtplx serve` sets MTPLX_SUSTAINED_PREFILL=1), two rows a span.
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "2")

    def read(hook):
        model = TinyModel()
        rt = _runtime(model, mtp_enabled=True)
        with prefill_boundary_hook(hook):
            _cache, logits, hidden, _seconds = _prefill(rt, [10, 11, 12, 13, 14, 15, 16], return_hidden=True)
        return [call["tokens"] for call in model.calls], logits, hidden

    calls = []
    spans_hooked, logits_hooked, hidden_hooked = read(lambda: calls.append(len(calls)))
    spans_plain, logits_plain, hidden_plain = read(None)
    assert spans_hooked == spans_plain == [2, 2, 2, 1]
    assert calls == [0, 1, 2]
    assert mx.array_equal(logits_hooked, logits_plain) and mx.array_equal(hidden_hooked, hidden_plain)


def test_admission_refusal_with_company_waits_instead_of_refusing(served, monkeypatch):
    state, fake = served
    fake.per_round = 1
    original = openai._prefill_admission_shed
    tries = {"n": 0}

    def admission(state_arg, **kwargs):
        if kwargs.get("max_new_tokens") == 7:
            tries["n"] += 1
            if openai._stream_has_company(state_arg, None):
                return {"refused": True, "refusal_reason": "projected_over_limit_after_reclamation",
                        "retry_when": "after_in_flight_requests_finish", "limit_bytes": 1, "projected_bytes_after": 2}
        return original(state_arg, **kwargs)

    monkeypatch.setattr(openai, "_prefill_admission_shed", admission)
    box = {}
    release = hold_owner(state.model_scheduler)
    try:
        holder = threading.Thread(target=lambda: box.setdefault("holder", request(state, 40, max_tokens=30)))
        holder.start()
        wait_submitted(state, 1)
        newcomer = threading.Thread(target=lambda: box.setdefault("out", request(state, 41, max_tokens=7)))
        newcomer.start()
        wait_submitted(state, 2)
    finally:
        release.set()
    newcomer.join(20)
    holder.join(20)
    out = box["out"]
    assert box["holder"]["tokens"] == solo_tokens(40, 10, 30)
    assert out["tokens"] == solo_tokens(41, 10, 7)
    assert tries["n"] >= 2
    assert out["stats"]["inkling_streams"]["admission_waits"] >= 1
    assert state.inkling_streams.snapshot()["admission_waits"] >= 1


def test_background_request_never_waits_in_line_with_streams(served):
    state, fake = served
    out = request(state, 50, max_tokens=5, background=True)
    assert out["tokens"] == solo_tokens(50, 10, 5)
    assert "inkling_streams" not in out["stats"]


def test_health_reports_the_streams_block(served):
    state, fake = served
    fake.route_counts = lambda: {"rounds.solo": 2}
    request(state, 60, max_tokens=4)
    payload = openai._mtplx_scheduler_state(state)
    assert payload["streams"]["on"] is True
    assert payload["streams"]["cap"] == 16
    assert payload["streams"]["engine_counts"] == {"rounds.solo": 2}
    assert payload["streams"]["streams_per_round"] == {"1": 2}
    assert payload["scheduler_policy"] == "inkling_streams"


def test_stream_kwargs_are_exactly_what_the_blocking_route_hands_the_engine(monkeypatch):
    """The stream route opens with generate_mtpk's own mapping to the engine (its Inkling branch)."""

    from mtplx import generation
    from mtplx.models.inkling import generation as inkling_generation

    captured = {}

    def fake_generate(rt, prompt_ids, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(stats=SimpleNamespace())

    monkeypatch.setattr(inkling_generation, "generate", fake_generate)
    rt = SimpleNamespace(backend_id="inkling2_loop", mtp_enabled=True, prompt_chunk_rows=lambda n: 512,
                         model_path="x")
    server_kwargs = dict(
        max_tokens=9, sampler=SimpleNamespace(temperature=1.0, top_p=1.0, top_k=0), speculative_depth=None,
        draft_sampler=None, repetition_stop=True, seed=123, token_callback=print, prefill_callback=len,
        session_bank=None, session_id="s", session_restore_mode="reference", session_template_hash="t",
        session_draft_head_identity="d", session_policy_fingerprint="p", capture_final_state=True,
        commit_prompt_state_to_bank=True, vision_splice=None, constraint=None, abort_check=bool,
        first_token_logprobs_top_k=None, store_prefix_snapshot=None, verify_strategy="batched",
    )
    try:
        generation.generate_mtpk(rt, [1, 2, 3], **server_kwargs)
    except Exception:  # noqa: BLE001 - only the hand-off is under test
        pass
    assert captured, "generate_mtpk did not reach the engine"
    assert openai._inkling_generate_kwargs(server_kwargs) == captured


def test_two_streamed_chats_through_http_each_get_their_own_text(served):
    """Two clients on /v1/chat/completions at once: each SSE stream carries its own tokens, nothing of the other's."""

    import json as _json

    from fastapi.testclient import TestClient

    state, fake = served
    fake.per_round = 1
    texts, errors = {}, {}

    with TestClient(openai.create_app(state)) as client:
        release = hold_owner(state.model_scheduler)

        def chat(seed):
            try:
                with client.stream(
                    "POST",
                    "/v1/chat/completions",
                    json={"messages": [{"role": "user", "content": f"hello {seed}"}], "enable_thinking": False,
                          "stream": True, "max_tokens": 20, "seed": seed, "temperature": 1.0},
                    headers={"X-MTPLX-Session-Id": f"sess-{seed}"},
                ) as response:
                    assert response.status_code == 200, response.read()
                    parts = []
                    for line in response.iter_lines():
                        if not line.startswith("data: {"):
                            continue
                        payload = _json.loads(line[len("data: "):])
                        for choice in payload.get("choices") or []:
                            delta = choice.get("delta") or {}
                            if isinstance(delta.get("content"), str):
                                parts.append(delta["content"])
                    texts[seed] = "".join(parts)
            except BaseException as exc:  # noqa: BLE001
                errors[seed] = exc

        threads = [threading.Thread(target=chat, args=(seed,)) for seed in (71, 72)]
        try:
            for t in threads:
                t.start()
            wait_submitted(state, 2)
        finally:
            release.set()
        for t in threads:
            t.join(30)
    assert not errors, errors
    for seed in (71, 72):
        opened = [s for s in fake.opened if s == seed]
        assert opened, (seed, fake.opened)
        assert texts[seed], texts
    assert texts[71] != texts[72]
    assert max(fake.widths) == 2


def test_an_image_encode_runs_between_two_rounds_not_after_the_answers(served):
    """Another request's image encode is its own owner item: the hub hands the owner thread back between two rounds,
    so it runs while the open answers are still decoding."""

    state, fake = served
    fake.per_round = 1
    original = fake.run_round
    seen, box = {}, {}

    def encode():
        seen["open"] = state.inkling_streams.open_count()
        seen["rounds_before"] = len(fake.widths)
        return "splice"

    def run_round(rt, streams):
        original(rt, streams)
        if len(fake.widths) == 5 and "encode" not in box:
            # Queued from inside a round, as a request thread would queue it while the answers decode.
            box["encode"] = state.model_scheduler.submit_foreground(encode, batch_key="inkling.vision")

    fake.run_round = run_round
    results, errors = concurrently(lambda seed: request(state, seed, max_tokens=60), [(90, (90,)), (91, (91,))],
                                   state=state)
    assert not errors, errors
    assert box["encode"].result(5) == "splice"
    assert seen["open"] == 2, seen
    assert seen["rounds_before"] == 5, seen
    assert len(fake.widths) > 50
    assert state.inkling_streams.snapshot()["handbacks"] >= 1
    for seed in (90, 91):
        assert results[seed]["tokens"] == solo_tokens(seed, 10, 60)


def test_tool_calls_and_reasoning_stay_with_their_own_request(served):
    """Three chats at once: one calls a tool, one reasons then answers, one writes plain text. Each response is parsed
    from its own stream's tokens only."""

    from fastapi.testclient import TestClient

    from tests.test_server_openai import _tool_schema

    state, fake = served
    fake.per_round = 1
    tool_text = '<tool_call>{"name":"session_status","arguments":{}}</tool_call>'
    fake.scripts = {81: tool_text, 82: "<think>plan B first</think>Answer B."}
    bodies, errors = {}, {}

    payloads = {
        81: {"messages": [{"role": "user", "content": "Status."}], "tools": [_tool_schema()], "tool_choice": "auto"},
        82: {"messages": [{"role": "user", "content": "Think, then answer."}], "enable_thinking": True},
        83: {"messages": [{"role": "user", "content": "Write."}], "enable_thinking": False},
    }
    with TestClient(openai.create_app(state)) as client:
        release = hold_owner(state.model_scheduler)

        def chat(seed):
            try:
                response = client.post(
                    "/v1/chat/completions",
                    json={**payloads[seed], "stream": False, "max_tokens": 80, "seed": seed, "temperature": 1.0},
                    headers={"X-MTPLX-Session-Id": f"sess-{seed}"},
                )
                assert response.status_code == 200, response.text
                bodies[seed] = response.json()
            except BaseException as exc:  # noqa: BLE001
                errors[seed] = exc

        threads = [threading.Thread(target=chat, args=(seed,)) for seed in payloads]
        try:
            for t in threads:
                t.start()
            wait_submitted(state, len(payloads))
        finally:
            release.set()
        for t in threads:
            t.join(30)
    assert not errors, errors
    assert max(fake.widths) == 3

    tool = bodies[81]["choices"][0]
    assert tool["finish_reason"] == "tool_calls"
    assert tool["message"]["tool_calls"][0]["function"] == {"name": "session_status", "arguments": "{}"}

    reasoned = bodies[82]["choices"][0]["message"]
    assert not reasoned.get("tool_calls")
    assert "Answer B." in (reasoned.get("content") or "")
    assert "plan B first" in (reasoned.get("reasoning_content") or "") + (reasoned.get("content") or "")

    plain = bodies[83]["choices"][0]["message"]
    assert not plain.get("tool_calls")
    assert plain.get("content") and "session_status" not in plain["content"] and "plan B" not in plain["content"]


def test_the_stream_says_whether_the_seed_was_named(served, monkeypatch):
    """An engine whose stream body takes ``seed_explicit`` hears whether the request named its seed (it may serve an
    unseeded sampled request on a route that does not reproduce a solo run; never a seeded one)."""

    state, fake = served
    monkeypatch.setattr(openai, "_inkling_body_takes", lambda name: name == "seed_explicit")
    seen = []
    original = fake.open_stream

    def open_stream(rt, prompt_ids, **kwargs):
        seen.append(kwargs.get("seed_explicit"))
        return original(rt, prompt_ids, **{k: v for k, v in kwargs.items() if k != "seed_explicit"})

    fake.open_stream = open_stream
    request(state, 5, max_tokens=3)
    request(state, None, max_tokens=3)
    assert seen == [True, False]
    # An engine without the keyword is never handed it.
    monkeypatch.setattr(openai, "_inkling_body_takes", lambda name: False)
    seen.clear()
    request(state, 5, max_tokens=3)
    assert seen == [None]


def _install_state(*argv, plan="big", backend="inkling2_loop", mtp=True):
    """A loaded server's state as ``_install_inkling_streams`` reads it: the runtime's memory footprint, the memory
    plan and the parsed flags (no model)."""

    args = openai.parse_args(["--warmup-tokens", "0", *argv])
    gib = 1024**3
    plans = {
        # A 128 GB Mac: the engine budget is far above sixteen streams of 16K tokens.
        "big": SimpleNamespace(available=True, tight_machine=False, usable_bytes=96 * gib, model_weights_bytes=17 * gib,
                               runtime_transients_bytes=gib, bank_floor_bytes=gib),
        # A 24 GB Mac with Bare Speed: about one stream's floor beside the weights.
        "small": SimpleNamespace(available=True, tight_machine=True, usable_bytes=18 * gib,
                                 model_weights_bytes=int(15.6 * gib), runtime_transients_bytes=int(0.85 * gib),
                                 bank_floor_bytes=0),
        "none": None,
    }
    runtime = SimpleNamespace(
        backend_id=backend,
        mtp_enabled=mtp,
        keeps_few_checkpoints=lambda plan: bool(getattr(plan, "tight_machine", False)),
        ring_bytes=lambda: 170 << 20,
        bank_rounding_bytes=lambda: 134 << 20,
        checkpoints_kept=lambda few, tight: 1 if tight else (2 if few else 8),
        checkpoint_record_bytes=lambda: 180 << 20,
        target_footprint=SimpleNamespace(full_bytes_per_token=40_960),
        draft_footprint=SimpleNamespace(full_bytes_per_token=4_096),
        fast_fixed_bytes=lambda: 600 << 20,
    )
    return SimpleNamespace(runtime=runtime, args=args, memory_plan=plans[plan],
                           model_scheduler=ModelWorkScheduler(name="test-install", idle_grace_s=0.0),
                           lock=threading.Lock())


def _install(state, monkeypatch, lines):
    monkeypatch.setattr(openai, "_startup_line", lambda text="": lines.append(text))
    try:
        return openai._install_inkling_streams(state, openai._scheduler_config_from_args(state.args))
    finally:
        state.model_scheduler.shutdown(wait=False, cancel_futures=True)


def test_the_route_is_off_by_default_pending_v3_scheduler_gate(monkeypatch):
    monkeypatch.delenv("MTPLX_INKLING_STREAMS", raising=False)
    monkeypatch.setattr(openai, "_inkling_stream_calls", lambda: FakeStreams())
    lines = []
    hub, off = _install(_install_state(), monkeypatch, lines)
    assert hub is None and off is not None and "disabled by default" in off
    assert any(line.startswith("[5/6] Streams: off, one request at a time (") for line in lines), lines


@pytest.mark.parametrize("argv", [(), ("--scheduler-mode", "serial"), ("--scheduler-mode", "ar_batch")])
def test_the_route_is_on_under_every_mode_a_surface_passes(monkeypatch, argv):
    monkeypatch.setenv("MTPLX_INKLING_STREAMS", "1")
    monkeypatch.setattr(openai, "_inkling_stream_calls", lambda: FakeStreams())
    lines = []
    hub, off = _install(_install_state(*argv), monkeypatch, lines)
    assert hub is not None and off is None
    assert hub.cap == 16 and hub.cap_receipt["reason"].startswith("ceiling")
    assert any(line.startswith("[5/6] Streams: up to 16 requests at once (ceiling") for line in lines), lines


def test_an_explicit_cap_lowers_the_memory_cap_and_the_line_says_so(monkeypatch):
    monkeypatch.setenv("MTPLX_INKLING_STREAMS", "1")
    monkeypatch.setattr(openai, "_inkling_stream_calls", lambda: FakeStreams())
    lines = []
    hub, _ = _install(_install_state("--scheduler-mode", "ar_batch", "--max-active-requests", "4"), monkeypatch, lines)
    assert hub.cap == 4 and hub.cap_receipt["reason"] == "--max-active-requests"
    assert any("up to 4 requests at once (--max-active-requests" in line for line in lines), lines


def test_a_small_mac_holds_one_stream_and_says_why(monkeypatch):
    monkeypatch.setenv("MTPLX_INKLING_STREAMS", "1")
    monkeypatch.setattr(openai, "_inkling_stream_calls", lambda: FakeStreams())
    lines = []
    hub, _ = _install(_install_state(plan="small"), monkeypatch, lines)
    assert hub is not None and hub.cap == 1
    receipt = hub.cap_receipt
    assert receipt["streams_that_fit"] in (0, 1) and receipt["reason"].startswith("memory")
    # The arithmetic is on the receipt: what is left beside the weights, and what one stream needs at 16K tokens.
    assert receipt["per_stream_floor_bytes"] == (170 << 20) + (134 << 20) + (180 << 20) + 16_384 * 45_056
    assert any(line.startswith("[5/6] Streams: one stream at a time (memory") for line in lines), lines
    if receipt["streams_that_fit"] == 1:
        # The line says what would let a second request share: the memory a second stream's floor still needs.
        need = (2 * receipt["per_stream_floor_bytes"] - receipt["room_bytes"]) / float(1024**3)
        assert f"a second stream needs {need:.1f} GiB more" in receipt["reason"]
        assert any("a second stream needs" in line for line in lines), lines


@pytest.mark.parametrize(
    "case, needle",
    [
        ("default", "disabled by default"),
        ("hyper", "--scheduler-mode hyper"),
        ("env", "MTPLX_INKLING_STREAMS=0"),
        ("ar", "AR generation"),
        ("no-calls", "no stream calls"),
    ],
)
def test_where_the_route_is_off_the_reason_is_one_sentence(monkeypatch, case, needle):
    monkeypatch.setenv("MTPLX_INKLING_STREAMS", "1")
    monkeypatch.setattr(openai, "_inkling_stream_calls", lambda: FakeStreams())
    argv = ()
    if case == "default":
        monkeypatch.delenv("MTPLX_INKLING_STREAMS", raising=False)
    elif case == "hyper":
        argv = ("--scheduler-mode", "hyper")
    elif case == "env":
        monkeypatch.setenv("MTPLX_INKLING_STREAMS", "0")
    elif case == "ar":
        argv = ("--generation-mode", "ar")
    else:
        def missing():
            raise ImportError("no module named mtplx.models.inkling.streams")

        monkeypatch.setattr(openai, "_inkling_stream_calls", missing)
    lines = []
    hub, off = _install(_install_state(*argv), monkeypatch, lines)
    assert hub is None and needle in off
    assert any(line.startswith("[5/6] Streams: off, one request at a time (") and needle in line for line in lines)


def test_other_backends_never_get_a_hub(monkeypatch):
    lines = []
    assert _install(_install_state(backend="qwen3_mtp"), monkeypatch, lines) == (None, None)
    assert not lines


def test_with_company_a_newcomer_is_priced_with_its_own_whole_answer(served):
    """Alone, the memory plan's window covers one conversation's growth (as in 2.13.0): nothing extra. With another
    stream open, the newcomer's own answer growth (its global banks to max_tokens and one panel, in whole bank steps)
    is added to its admission beside the others' reserves."""

    from mtplx.models.inkling.fast.state import BANK_STEP, MAX_PANEL, round_up

    state, fake = served
    state.runtime.target_footprint = SimpleNamespace(full_bytes_per_token=40_960)
    state.runtime.draft_footprint = SimpleNamespace(full_bytes_per_token=4_096)
    state.context_window = 0
    assert openai._stream_own_growth_bytes(state, prompt_tokens=5_000, max_new_tokens=8_000) == 0  # no hub job
    seen = {}

    def body():
        seen["alone"] = openai._stream_own_growth_bytes(state, prompt_tokens=5_000, max_new_tokens=8_000)
        while "company" not in seen:
            yield openai_streams.StreamRound(SimpleNamespace(done=False))
        return None

    def other():
        seen["company"] = openai._stream_own_growth_bytes(state, prompt_tokens=5_000, max_new_tokens=8_000)
        state.context_window = 6_000
        seen["windowed"] = openai._stream_own_growth_bytes(state, prompt_tokens=5_000, max_new_tokens=8_000)
        return None
        yield  # a generator body

    hub = openai_streams.StreamHub(scheduler=state.model_scheduler, run_round=lambda streams: None, cap=4)
    state.inkling_streams = hub
    first = hub.submit(body, request_id="first")
    second = hub.submit(other, request_id="second")
    second.result(5)
    first.result(5)
    assert seen["alone"] == 0
    rows = round_up(5_000 + 8_000 + MAX_PANEL, BANK_STEP) - round_up(5_000, BANK_STEP)
    assert seen["company"] == rows * 45_056
    rows = round_up(6_000 + MAX_PANEL, BANK_STEP) - round_up(5_000, BANK_STEP)
    assert seen["windowed"] == rows * 45_056


def test_mtplx_trace_shows_a_turns_streams():
    """`mtplx trace` reads a turn's stream receipt off its request-log row: rounds, how many it shared, the streams per
    round, the mean round time, the engine's route names and the wait for a slot."""

    from mtplx.commands import trace

    receipt = {
        "scheduler_lane": "inkling_streams",
        "inkling_streams": {"rounds": 40, "shared_rounds": 31, "mean_streams_per_round": 2.6, "max_streams_per_round": 4,
                            "round_ms_mean": 41.2, "routes": {"solo": 9, "sequential": 31}, "queue_wait_s": 0.0,
                            "round_s": 1.648},
    }
    row = trace._turn_row({"turn": 3, "message": {"time": {"created": 1000, "completed": 4000}}, "receipt": receipt})
    assert row["streams"] == {"rounds": 40, "shared_rounds": 31, "mean_streams_per_round": 2.6,
                              "max_streams_per_round": 4, "round_ms_mean": 41.2,
                              "routes": {"solo": 9, "sequential": 31}, "queue_wait_s": 0.0}
    assert trace._turn_row({"turn": 4, "message": {}, "receipt": {}})["streams"] is None


def test_the_server_body_drives_the_engines_own_stream_calls(monkeypatch):
    """On a tree that carries the engine's stream calls, the server's real body drives them through the hub on the
    engine's own CPU toy (its test runtime: a 17-token model with the verify / commit / forward contract): two
    requests at once each get the tokens, finish reason and output-id hash the same request gets alone through
    ``generate_mtpk``, and their rounds were shared. Skipped where the engine has no stream calls."""

    import mlx.core as mx

    streams_mod = pytest.importorskip("mtplx.models.inkling.streams")
    toy = pytest.importorskip("tests.test_inkling_streams")
    from mtplx.models.inkling import generation as inkling_generation
    from tests.test_server_openai import StreamingTokenizer

    monkeypatch.setattr(inkling_generation, "restore_or_prefill_prompt_state", toy._prefill)
    monkeypatch.setenv("MTPLX_INKLING_RECEIPT_TOKEN_HASH", "1")
    # The toy has no timed round costs to choose depths from: the launch depth (3), as a client's depth pins it.
    monkeypatch.setenv("MTPLX_INKLING_DEPTH", "fixed")

    class ToyTokenizer(StreamingTokenizer):
        def convert_tokens_to_ids(self, _token):
            return 100

    def make_state():
        state = _fake_streaming_session_state()
        state.draft_sampler = None
        state.requests_completed = 0
        runtime = toy.Runtime()
        # The server reads more of its runtime than the engine's toy has (paths, ids, footprints): the fake server
        # state's runtime lends those; the engine's own contract (verify, commit, forward, drafter) is the toy's.
        for name, value in vars(state.runtime).items():
            if not hasattr(runtime, name):
                setattr(runtime, name, value)
        runtime.backend_id = "inkling2_loop"
        runtime.tokenizer = ToyTokenizer()
        state.runtime = runtime
        state.model_scheduler = ModelWorkScheduler(name="test-engine-streams", idle_grace_s=0.0)
        state.inkling_streams = StreamHub(
            scheduler=state.model_scheduler,
            run_round=lambda streams: streams_mod.run_round(runtime, streams),
            cap=4,
            lock=state.lock,
            module_slots=(openai._stream_module_slots_get, openai._stream_module_slots_set),
        )
        return state

    prompts = {37: [0, 1, 2, 3, 4, 5, 6, 7, 12, 10, 11, 12, 13, 0, 1, 2, 3], 11: [5, 6, 7, 8, 9, 3, 2]}

    def ask(state, seed):
        return openai._run_generation_dispatched(
            state, list(prompts[seed]), batch_key="chat.stream", response_id=f"chatcmpl-engine-{seed}",
            max_tokens=20, temperature=1.0, top_p=1.0, top_k=0, seed=seed, depth=3, generation_mode="mtp",
            request_observability={"request_id": f"chatcmpl-engine-{seed}"}, streaming_response=True,
            token_callback=lambda tokens: None,
        )

    with mx.stream(mx.cpu):
        alone_state = make_state()
        alone = {}
        for seed in prompts:
            # The blocking route: an owner-thread caller runs generate_mtpk (the engine's generate) directly.
            alone[seed] = alone_state.model_scheduler.submit_foreground(
                lambda seed=seed: ask(alone_state, seed), batch_key="test"
            ).result(30)
        state = make_state()
        results, errors = concurrently(lambda seed: ask(state, seed), [(s, (s,)) for s in prompts], state=state)
    assert not errors, errors
    for seed in prompts:
        got, want = results[seed], alone[seed]
        assert got["tokens"] == want["tokens"], seed
        assert got.get("finish_reason") == want.get("finish_reason"), seed
        assert got["stats"].get("inkling_output_ids_sha256") == want["stats"].get("inkling_output_ids_sha256"), seed
        assert got["stats"]["inkling_streams"]["shared_rounds"] >= 1, seed
        assert "inkling_streams" not in want["stats"], seed
    for st in (alone_state, state):
        st.inkling_streams.shutdown()
        st.model_scheduler.shutdown(wait=False, cancel_futures=True)
