"""The stream hub on a fake engine: many requests at once, each stream its own, no model needed."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.server.inkling_streams import (
    STREAM_CEILING,
    StreamAdmissionWait,
    StreamFinish,
    StreamHub,
    StreamRound,
    current_job,
    stream_cap,
)


class FakeStream:
    """A stream that emits one token a round: its own counter, nothing shared."""

    def __init__(self, name: str, tokens: int, *, fail_at: int | None = None):
        self.name = name
        self.left = int(tokens)
        self.tokens: list[str] = []
        self.done = self.left <= 0
        self.error: BaseException | None = None
        self.fail_at = fail_at


class FakeEngine:
    def __init__(self, *, raise_on: str | None = None, delay_s: float = 0.0):
        self.calls: list[list[str]] = []
        self.raise_on = raise_on
        self.delay_s = delay_s
        self.lock = threading.Lock()

    def run_round(self, streams):
        names = [s.name for s in streams]
        with self.lock:
            self.calls.append(names)
        if self.raise_on is not None and self.raise_on in names:
            raise RuntimeError(f"engine failed on {self.raise_on}")
        if self.delay_s:
            time.sleep(self.delay_s)
        for s in streams:
            if s.done:
                continue
            if s.fail_at is not None and len(s.tokens) == s.fail_at:
                s.error = ValueError(f"{s.name} produced a non-finite row")
                s.done = True
                continue
            s.tokens.append(f"{s.name}{len(s.tokens)}")
            s.left -= 1
            s.done = s.left <= 0


def body(name, tokens, log, hub=None, *, read_chunks=0, fail_at=None, admit=None, raise_before=False):
    log.append((name, "start"))
    if admit is not None:
        admit(name)
    if raise_before:
        raise ValueError(f"{name}: invalid request")
    for chunk in range(read_chunks):
        log.append((name, "chunk", chunk))
        hub.between_chunks()
    stream = FakeStream(name, tokens, fail_at=fail_at)
    job = current_job()
    if job is not None:
        job.reserve = lambda: stream.left * 10
    while not stream.done:
        yield StreamRound(stream)
    yield StreamFinish(stream)
    log.append((name, "final"))
    if stream.error is not None:
        raise stream.error
    return {"name": name, "tokens": list(stream.tokens)}


@pytest.fixture
def scheduler():
    sched = ModelWorkScheduler(name="test-hub", idle_grace_s=0.0)
    yield sched
    sched.shutdown(wait=True) if "wait" in sched.shutdown.__code__.co_varnames else sched.shutdown()


def make_hub(scheduler, engine, cap=STREAM_CEILING, lock=None):
    # read_share None: a round at every boundary of a read, so the tests that count boundaries count them all.
    return StreamHub(scheduler=scheduler, run_round=engine.run_round, cap=cap, lock=lock, read_share=None)


def submit_all(hub, specs, log):
    futures = {}
    for name, tokens, kwargs in specs:
        futures[name] = hub.submit(
            (lambda name=name, tokens=tokens, kwargs=kwargs: body(name, tokens, log, hub, **kwargs)),
            request_id=name,
        )
    return futures


def hold_owner(scheduler):
    """Occupy the owner thread until released, so a burst is queued before the hub starts."""

    release = threading.Event()
    started = threading.Event()

    def hold():
        started.set()
        release.wait(5)

    scheduler.submit_foreground(hold, batch_key="test.hold")
    started.wait(5)
    return release


def test_two_requests_share_rounds_and_keep_their_own_tokens(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("a", 5, {}), ("b", 3, {})], log)
    release.set()
    a, b = futures["a"].result(5), futures["b"].result(5)
    assert a["tokens"] == [f"a{i}" for i in range(5)]
    assert b["tokens"] == [f"b{i}" for i in range(3)]
    # b joined a's rounds (one round of a alone ran while b was being opened at most).
    assert any(call == ["a", "b"] for call in engine.calls)
    snap = hub.snapshot()
    assert snap["finished"] == 2 and snap["failed"] == 0
    assert snap["streams_per_round"].get("2", 0) >= 2


def test_each_request_counts_the_routes_its_rounds_took(scheduler):
    engine, log = FakeEngine(), []

    def run_round(streams):
        engine.run_round(streams)
        return SimpleNamespace(route="sequential" if len(streams) > 1 else "solo", rows=len(streams))

    hub = StreamHub(scheduler=scheduler, run_round=run_round, cap=STREAM_CEILING)
    release = hold_owner(scheduler)
    receipts = {}

    def receipt_body(name, tokens):
        result = yield from body(name, tokens, log, hub)
        receipts[name] = current_job().receipt()
        return result

    futures = {name: hub.submit(lambda name=name, tokens=tokens: receipt_body(name, tokens), request_id=name)
               for name, tokens in (("long", 6), ("short", 2))}
    release.set()
    for future in futures.values():
        future.result(5)
    for name in ("long", "short"):
        routes = receipts[name]["routes"]
        assert sum(routes.values()) == receipts[name]["rounds"]
        assert routes.get("sequential", 0) == receipts[name]["shared_rounds"] >= 1
    assert receipts["long"]["routes"].get("solo", 0) >= 1
    assert hub.snapshot()["round_routes"]["sequential"] >= 1


def test_lone_request_runs_one_stream_rounds(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    out = submit_all(hub, [("solo", 4, {})], log)["solo"].result(5)
    assert out["tokens"] == ["solo0", "solo1", "solo2", "solo3"]
    assert engine.calls == [["solo"]] * 4
    assert hub.snapshot()["streams_per_round"] == {"1": 4}


def test_a_failing_body_fails_only_its_request(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("ok", 3, {}), ("bad", 3, {"raise_before": True}), ("ok2", 2, {})], log)
    release.set()
    assert futures["ok"].result(5)["tokens"] == ["ok0", "ok1", "ok2"]
    assert futures["ok2"].result(5)["tokens"] == ["ok20", "ok21"]
    with pytest.raises(ValueError, match="invalid request"):
        futures["bad"].result(5)
    assert hub.snapshot()["failed"] == 1


def test_a_stream_error_mid_answer_stays_in_that_stream(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("x", 6, {}), ("nan", 6, {"fail_at": 2}), ("y", 4, {})], log)
    release.set()
    assert futures["x"].result(5)["tokens"] == [f"x{i}" for i in range(6)]
    assert futures["y"].result(5)["tokens"] == [f"y{i}" for i in range(4)]
    with pytest.raises(ValueError, match="non-finite"):
        futures["nan"].result(5)


def test_an_engine_call_that_raises_fails_its_streams_and_the_hub_goes_on(scheduler):
    engine, log = FakeEngine(raise_on="boom"), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("boom", 3, {})], log)
    release.set()
    with pytest.raises(RuntimeError, match="engine failed"):
        futures["boom"].result(5)
    engine.raise_on = None
    later = submit_all(hub, [("after", 2, {})], log)["after"].result(5)
    assert later["tokens"] == ["after0", "after1"]


def test_cap_holds_and_the_next_request_opens_when_one_leaves(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine, cap=2)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("p", 2, {}), ("q", 6, {}), ("r", 2, {})], log)
    release.set()
    for name in ("p", "q", "r"):
        futures[name].result(5)
    assert max(len(call) for call in engine.calls) == 2
    assert hub.snapshot()["peak_open"] == 2
    # r opened only after p left.
    assert log.index(("r", "start")) > log.index(("p", "final"))


def test_cancelled_while_waiting_never_opens(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine, cap=1)
    release = hold_owner(scheduler)
    cancel = threading.Event()
    first = hub.submit(lambda: body("first", 3, log, hub), request_id="first")
    waiting = hub.submit(
        lambda: body("gone", 3, log, hub),
        request_id="gone",
        cancel_event=cancel,
        cancel_error=lambda: ConnectionResetError("client disconnected"),
    )
    cancel.set()
    release.set()
    assert first.result(5)["tokens"] == ["first0", "first1", "first2"]
    with pytest.raises(ConnectionResetError):
        waiting.result(5)
    assert ("gone", "start") not in log
    assert hub.snapshot()["cancelled_waiting"] == 1


def test_admission_wait_with_company_requeues_until_a_stream_leaves(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    tries = {"big": 0}

    def admit(name):
        if name != "big":
            return
        tries["big"] += 1
        job = current_job()
        if hub.has_company(job):
            raise StreamAdmissionWait({"retry_when": "after_in_flight_requests_finish"})

    release = hold_owner(scheduler)
    futures = submit_all(hub, [("small", 3, {"admit": admit}), ("big", 2, {"admit": admit})], log)
    release.set()
    assert futures["small"].result(5)["tokens"] == ["small0", "small1", "small2"]
    assert futures["big"].result(5)["tokens"] == ["big0", "big1"]
    assert tries["big"] == 2
    assert hub.snapshot()["admission_waits"] == 1
    # The retry ran after small left.
    starts = [i for i, item in enumerate(log) if item == ("big", "start")]
    assert starts[-1] > log.index(("small", "final"))


def test_decoding_streams_move_between_a_newcomers_chunks(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    first = hub.submit(lambda: body("dec", 50, log, hub), request_id="dec")
    reader = hub.submit(lambda: body("new", 2, log, hub, read_chunks=4), request_id="new")
    release.set()
    assert reader.result(5)["tokens"] == ["new0", "new1"]
    assert first.result(5)["tokens"] == [f"dec{i}" for i in range(50)]
    # dec opened first and took one round; then new's read: one round of dec between every two of its 4 chunks.
    assert hub.snapshot()["rounds_during_reads"] == 4
    chunks = [i for i, item in enumerate(log) if item[:2] == ("new", "chunk")]
    assert len(chunks) == 4
    assert engine.calls[:5] == [["dec"]] * 5


def test_a_stream_that_ends_during_another_read_finalizes_after_the_read(scheduler):
    engine, log = FakeEngine(delay_s=0.002), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("short", 4, {}), ("reader", 1, {"read_chunks": 8})], log)
    release.set()
    futures["short"].result(5)
    futures["reader"].result(5)
    first_chunk = log.index(("reader", "chunk", 0))
    last_chunk = log.index(("reader", "chunk", 7))
    final = log.index(("short", "final"))
    # short's last tokens came between the reader's chunks, but it finalized only after the read.
    assert hub.snapshot()["rounds_during_reads"] >= 3
    assert final > last_chunk > first_chunk


def test_burst_of_sixteen_all_finish_with_their_own_tokens(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    # 20 to 24 tokens a stream (one a round): the first is still decoding when the sixteenth opens.
    specs = [(f"s{i:02d}", 20 + i % 5, {}) for i in range(16)]
    futures = submit_all(hub, specs, log)
    release.set()
    for name, tokens, _ in specs:
        assert futures[name].result(10)["tokens"] == [f"{name}{j}" for j in range(tokens)]
    assert hub.snapshot()["peak_open"] == 16
    assert max(len(call) for call in engine.calls) == 16


def test_fairness_no_stream_waits_behind_a_long_one(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("long", 200, {}), ("short", 3, {})], log)
    release.set()
    futures["short"].result(5)
    # short finished while long was still decoding: it never waited for long's answer.
    assert not futures["long"].done() or log.index(("short", "final")) < log.index(("long", "final"))
    futures["long"].result(5)


def test_owner_thread_is_handed_back_to_queued_work(scheduler):
    engine, log = FakeEngine(), []
    seen, box = {}, {}

    def encode():
        seen["open"] = hub.open_count()
        seen["calls"] = len(engine.calls)
        return "encoded"

    def run_round(streams):
        engine.run_round(streams)
        if len(engine.calls) == 5 and "encode" not in box:
            # Another request's image encode arrives while busy decodes.
            box["encode"] = scheduler.submit_foreground(encode, batch_key="inkling.vision")

    hub = StreamHub(scheduler=scheduler, run_round=run_round, cap=STREAM_CEILING)
    fut = hub.submit(lambda: body("busy", 100, log, hub), request_id="busy")
    assert fut.result(5)["tokens"] == [f"busy{i}" for i in range(100)]
    assert box["encode"].result(2) == "encoded"
    # It ran right after the round it arrived in, while busy was still open, not after the answer.
    assert seen == {"open": 1, "calls": 5}
    assert hub.snapshot()["handbacks"] >= 1


def test_model_lock_is_held_while_the_hub_runs_and_released_after(scheduler):
    engine, log = FakeEngine(), []
    lock = threading.Lock()
    hub = make_hub(scheduler, engine, lock=lock)
    seen = {}

    def peeking_round(streams):
        seen["locked"] = lock.locked()
        engine.run_round(streams)

    hub.run_round = peeking_round
    hub.submit(lambda: body("l", 2, log, hub), request_id="l").result(5)
    assert seen["locked"] is True
    deadline = time.time() + 2
    while lock.locked() and time.time() < deadline:
        time.sleep(0.01)
    assert not lock.locked()


def test_run_inline_drives_one_body_alone():
    engine, log = FakeEngine(), []
    hub = StreamHub(scheduler=None, run_round=engine.run_round, cap=4)
    out = hub.run_inline(body("inline", 3, log))
    assert out["tokens"] == ["inline0", "inline1", "inline2"]
    assert engine.calls == [["inline"]] * 3


def test_reserved_growth_sums_live_streams(scheduler):
    engine, log = FakeEngine(), []
    seen = []

    def run_round(streams):
        engine.run_round(streams)
        seen.append((len(streams), hub.reserved_growth_bytes()))

    hub = StreamHub(scheduler=scheduler, run_round=run_round, cap=STREAM_CEILING)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("r1", 40, {}), ("r2", 40, {})], log)
    release.set()
    for f in futures.values():
        f.result(5)
    # In a round both streams shared, both reserves were counted: tokens left x 10 each.
    two = [reserved for width, reserved in seen if width == 2]
    assert two and two[0] == (40 - 2) * 10 + (40 - 1) * 10
    assert hub.reserved_growth_bytes() == 0


def test_stream_cap_arithmetic():
    gib = 1024**3
    # A 128 GB Mac: room for far more than the ceiling.
    cap, receipt = stream_cap(usable_bytes=96 * gib, weights_bytes=17 * gib, reserved_bytes=4 * gib,
                              stream_fixed_bytes=320 << 20, bytes_per_token=40_960)
    assert cap == STREAM_CEILING and receipt["reason"].startswith("ceiling")
    # A 24 GB Mac with Bare Speed: one stream.
    cap, receipt = stream_cap(usable_bytes=18 * gib, weights_bytes=16 * gib, reserved_bytes=int(1.2 * gib),
                              stream_fixed_bytes=320 << 20, bytes_per_token=40_960)
    assert cap == 1
    # The served 24 GB run's own numbers (`k2-streams-24-1`): one stream fits, a second needs 0.7 GiB more.
    cap, receipt = stream_cap(usable_bytes=19_327_352_832, weights_bytes=15_993_374_536, reserved_bytes=1_851_742_394,
                              stream_fixed_bytes=494_216_192, bytes_per_token=36_864)
    assert cap == 1 and receipt["streams_that_fit"] == 1
    assert receipt["reason"].startswith("memory: a second stream needs 0.7 GiB more beside the weights")
    # An explicit --max-active-requests lowers it, never raises it.
    cap, receipt = stream_cap(usable_bytes=96 * gib, weights_bytes=17 * gib, reserved_bytes=4 * gib,
                              stream_fixed_bytes=320 << 20, bytes_per_token=40_960, explicit_cap=3)
    assert cap == 3 and receipt["reason"] == "--max-active-requests"
    cap, _ = stream_cap(usable_bytes=18 * gib, weights_bytes=16 * gib, reserved_bytes=int(1.2 * gib),
                        stream_fixed_bytes=320 << 20, bytes_per_token=40_960, explicit_cap=8)
    assert cap == 1


class StepClock:
    """A clock that moves only when the test moves it (exact binary fractions, so the share's comparisons are exact)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _reader_body(hub, clock, chunks, chunk_s):
    def body():
        for _ in range(chunks):
            clock.t += chunk_s
            hub.between_chunks()
        stream = FakeStream("new", 1)
        while not stream.done:
            yield StreamRound(stream)
        yield StreamFinish(stream)
        return list(stream.tokens)

    return body


def _read_with_decoder(scheduler, *, round_s, chunk_s=0.25, chunks=10, read_share=0.5, pause_max_s=1.0):
    clock, engine = StepClock(), FakeEngine()

    def run_round(streams):
        engine.run_round(streams)
        clock.t += round_s

    hub = StreamHub(scheduler=scheduler, run_round=run_round, cap=STREAM_CEILING, clock=clock,
                    read_share=read_share, pause_max_s=pause_max_s)
    release = hold_owner(scheduler)
    dec = hub.submit(lambda: body("dec", 200, []), request_id="dec")
    new = hub.submit(_reader_body(hub, clock, chunks, chunk_s), request_id="new")
    release.set()
    assert new.result(5) == ["new0"]
    assert dec.result(5)["tokens"] == [f"dec{i}" for i in range(200)]
    return hub.snapshot()


def test_a_read_gives_the_decoders_at_most_their_share(scheduler):
    # A decoder round costs what a chunk does: a round at boundaries 2, 4, 6, 8 and 10, each only once it fits half
    # the reader's own time at the cost the last round had, so the reader is 1.5x as slow (3.75 s for 2.5 s of
    # reading), never more.
    snap = _read_with_decoder(scheduler, round_s=0.25)
    assert snap["read_boundaries"] == 10
    assert snap["rounds_during_reads"] == 5 and snap["read_boundaries_without_round"] == 5
    # The longest the decoder waited: two chunks (between the rounds at boundaries 2 and 4).
    assert snap["decoder_wait_ms_max"] == 500.0
    assert snap["read_share"] == 0.5 and snap["pause_max_s"] == 1.0


def test_decoders_never_wait_longer_than_the_pause_bound(scheduler):
    # A decoder round as long as four chunks (many streams served in turn): the share would starve the decoder for
    # the whole read; the pause bound gives it a round every 1.0 s of waiting (boundaries 4 and 8), and no round runs
    # at the first boundary just because none has run yet (a 1 s round against 0.25 s of reading).
    snap = _read_with_decoder(scheduler, round_s=1.0)
    assert snap["rounds_during_reads"] == 2 and snap["read_boundaries_without_round"] == 8
    assert snap["decoder_wait_ms_max"] == 1000.0


def test_cheap_rounds_run_at_every_boundary(scheduler):
    # The shared round or a few streams: a round a tenth of a chunk runs at every boundary.
    snap = _read_with_decoder(scheduler, round_s=0.03125)
    assert snap["rounds_during_reads"] == 10 and snap["read_boundaries_without_round"] == 0


def test_a_queue_of_reads_goes_first_within_the_share(scheduler):
    # One stream decoding with expensive rounds (0.5 s, many streams in turn) and four requests queued behind it, each
    # with a 0.25 s read in two chunks. Their reads run back to back: no round between two reads while one would not
    # fit half the phase's own time, until the decoder has waited the pause bound (1.0 s). The fourth starts at
    # 2.0 s; a full round after every read would have started it at 3.0 s.
    clock, engine = StepClock(), FakeEngine()
    firsts: dict[str, float] = {}

    def run_round(streams):
        engine.run_round(streams)
        clock.t += 0.5

    def reader(name):
        def make():
            for _ in range(2):
                clock.t += 0.125
                hub.between_chunks()
            firsts[name] = clock.t
            stream = FakeStream(name, 1)
            while not stream.done:
                yield StreamRound(stream)
            yield StreamFinish(stream)
            return list(stream.tokens)

        return make

    hub = StreamHub(scheduler=scheduler, run_round=run_round, cap=STREAM_CEILING, clock=clock,
                    read_share=0.5, pause_max_s=1.0)
    release = hold_owner(scheduler)
    dec = hub.submit(lambda: body("dec", 20, []), request_id="dec")
    readers = {name: hub.submit(reader(name), request_id=name) for name in ("r1", "r2", "r3", "r4")}
    release.set()
    for name, future in readers.items():
        assert future.result(5) == [f"{name}0"]
    assert dec.result(5)["tokens"] == [f"dec{i}" for i in range(20)]
    assert firsts == {"r1": 0.75, "r2": 1.0, "r3": 1.25, "r4": 2.0}
    snap = hub.snapshot()
    # Three rounds put off between reads; the decoder's one round inside a read came when it had waited 1.0 s.
    assert snap["rounds_deferred_for_reads"] == 3
    assert snap["read_boundaries"] == 8 and snap["rounds_during_reads"] == 1
    assert snap["decoder_wait_ms_max"] == 1000.0
    # The forced round carried every open stream (the three readers took their one token in it), then the last one.
    assert engine.calls[0] == ["dec"] and engine.calls[1] == ["dec", "r1", "r2", "r3"]
    assert engine.calls[2] == ["dec", "r4"]


def test_without_a_share_a_round_runs_between_every_two_reads(scheduler):
    # read_share None (the boundary-counting tests): the decoders take a round after every read, as they did before.
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine)
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("dec", 6, {}), ("a", 1, {"read_chunks": 1}), ("b", 1, {"read_chunks": 1})], log)
    release.set()
    for f in futures.values():
        f.result(5)
    assert hub.snapshot()["rounds_deferred_for_reads"] == 0


def test_the_snapshot_lists_who_shares_the_hub(scheduler):
    engine, log = FakeEngine(), []
    hub = make_hub(scheduler, engine, cap=1)
    seen = {}

    def run_round(streams):
        engine.run_round(streams)
        if "snap" not in seen:
            seen["snap"] = hub.snapshot()

    hub.run_round = run_round
    release = hold_owner(scheduler)
    futures = submit_all(hub, [("one", 3, {}), ("two", 2, {})], log)
    release.set()
    for f in futures.values():
        f.result(5)
    snap = seen["snap"]
    # Inside the first round: "one" is open (its round under way), "two" waits for the cap.
    assert [s["request_id"] for s in snap["streams"]] == ["one"]
    assert snap["waiting_request_ids"] == ["two"]
    assert snap["streams"][0]["state"] in {"running", "decoding"}
