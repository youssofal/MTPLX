"""Flight recorder contracts: lifecycle events, sampling, live endpoint,
receipt-sink integration, and the 1 Hz live decode sink at its exact
_DecodeTrace call site (the E5 lesson: telemetry ships with a unit test at
the emitting seam, or it silently never fires)."""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

from fastapi.testclient import TestClient

from mtplx.server.flight_recorder import FlightRecorder, resolve_flight_recorder

from test_server_openai import _fake_state  # noqa: E402


def _read_events(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _wait_for_writer(path, kinds, timeout_s=3.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if os.path.exists(path):
            events = _read_events(path)
            if [e["ev"] for e in events] == kinds:
                return events
        time.sleep(0.05)
    raise AssertionError(
        f"writer never produced {kinds}; have "
        f"{[e['ev'] for e in _read_events(path)] if os.path.exists(path) else 'no file'}"
    )


def test_lifecycle_events_and_sampling(tmp_path):
    path = str(tmp_path / "flight-9999.jsonl")
    recorder = FlightRecorder(path, text_mode="abnormal")
    recorder.begin(
        "chatcmpl-t1", session_id="ses_a", model="m", prompt_tokens=100, stream=True
    )
    recorder.on_delta("chatcmpl-t1", "reasoning_content", "thinking about rooks")
    recorder.on_delta("chatcmpl-t1", "content", "done")
    t0 = time.perf_counter()
    recorder.note_decode_started(
        "chatcmpl-t1",
        {"tokens_done": 90, "tokens_total": 100, "cached_tokens": 60, "elapsed_s": 0.4},
    )
    recorder.on_tokens("chatcmpl-t1", 1, t0)  # immediate first sample
    recorder.on_tokens("chatcmpl-t1", 3, t0)  # same producer timestamp
    recorder.on_tokens("chatcmpl-t1", 4, t0 + 0.5)  # inside interval: no sample
    recorder.on_tokens("chatcmpl-t1", 4, t0 + 1.4)  # second sample
    sink = recorder.live_depth_sink("chatcmpl-t1")
    sink({"accepted_by_depth": [3, 2, 1], "drafted_by_depth": [4, 4, 4]})
    recorder.on_tokens("chatcmpl-t1", 4, t0 + 2.6)  # third sample carries acc

    snapshot = recorder.snapshot()
    (active,) = snapshot["active"]
    assert active["phase"] == "decode"
    assert active["gen_tokens"] == 16
    assert active["reasoning_chars"] == len("thinking about rooks")
    assert active["content_chars"] == len("done")
    assert active["accepted_by_depth"] == [3, 2, 1]
    assert "rooks" in active["tail"]
    assert active["prefill"]["cached_tokens"] == 60

    recorder.end(
        "chatcmpl-t1",
        {
            "request_id": "chatcmpl-t1",
            "request_cancelled": True,
            "cancellation_reason": "client_disconnected",
            "completion_tokens": 16,
        },
    )
    events = _wait_for_writer(path, ["begin", "prefill", "s", "s", "s", "end"])
    begin, prefill, s1, _s2, s3, end = events
    assert begin["session_id"] == "ses_a" and begin["prompt_tokens"] == 100
    assert prefill["cached_tokens"] == 60
    assert s1["gen"] == 1 and "acc" not in s1
    # The first four tokens set the baseline. Eight more arrived in 1.4 s.
    assert _s2["tps"] == _s2["tps_avg"] == 5.71
    assert s3["acc"] == [3, 2, 1] and s3["ctx"] == 100 + 16
    assert end["cancelled"] is True and end["gen"] == 16
    # Cancelled request persists its generated text (the class the client
    # zeroes out) ...
    assert "text_path" in end
    deadline = time.time() + 3.0
    while not os.path.exists(end["text_path"]) and time.time() < deadline:
        time.sleep(0.05)
    with open(end["text_path"], encoding="utf-8") as handle:
        assert "rooks" in handle.read()
    # ... and the registry is drained.
    assert recorder.snapshot()["active"] == []
    assert recorder.snapshot()["recent"][0]["rid"] == "chatcmpl-t1"


def test_normal_end_keeps_text_off_disk_in_abnormal_mode(tmp_path):
    path = str(tmp_path / "flight-9998.jsonl")
    recorder = FlightRecorder(path, text_mode="abnormal")
    recorder.begin("r", session_id=None, model=None, prompt_tokens=1, stream=True)
    recorder.on_delta("r", "content", "hello")
    recorder.end("r", {"request_id": "r", "finish_reason": "stop"})
    events = _wait_for_writer(path, ["begin", "end"])
    assert "text_path" not in events[-1]
    assert events[-1]["reason"] == "stop" and events[-1]["cancelled"] is False


def test_end_carries_the_waits_before_the_request_ran(tmp_path):
    """begin is written after the wait for the previous turn's commit, so the
    end event carries every wait span of the TTFT breakdown."""
    path = str(tmp_path / "flight-9994.jsonl")
    recorder = FlightRecorder(path, text_mode="off")
    recorder.begin("w", session_id="ses_w", model=None, prompt_tokens=9, stream=True)
    recorder.end(
        "w",
        {
            "request_id": "w",
            "ttft_s": 140.2,
            "ttft_spans": {
                "exclusive_s": {
                    "encode_s": 0.01,
                    "response_tail_wait_s": 135.0004,
                    "postcommit_wait_s": 0.002,
                    "scheduler_queue_s": 4.5,
                    "lock_wait_s": 0.1,
                    "engine_first_token_s": 0.6,
                }
            },
        },
    )
    end = _wait_for_writer(path, ["begin", "end"])[-1]
    assert end["response_tail_wait_s"] == 135.0
    assert end["postcommit_wait_s"] == 0.002
    assert end["scheduler_queue_s"] == 4.5
    assert end["lock_wait_s"] == 0.1
    assert "encode_s" not in end and "engine_first_token_s" not in end


def test_end_without_spans_adds_no_wait_fields(tmp_path):
    path = str(tmp_path / "flight-9993.jsonl")
    recorder = FlightRecorder(path, text_mode="off")
    recorder.begin("n", session_id=None, model=None, prompt_tokens=1, stream=False)
    recorder.end(
        "n",
        {"request_id": "n", "ttft_spans": {"exclusive_s": {"scheduler_queue_s": None}}},
    )
    end = _wait_for_writer(path, ["begin", "end"])[-1]
    assert not any(key.endswith("_wait_s") or key == "scheduler_queue_s" for key in end)


def test_sweep_writes_orphan_end_once(tmp_path):
    path = str(tmp_path / "flight-9997.jsonl")
    recorder = FlightRecorder(path, text_mode="off")
    recorder.begin("orph", session_id=None, model=None, prompt_tokens=5, stream=True)
    recorder.sweep("orph")
    recorder.sweep("orph")  # second sweep is a no-op
    events = _wait_for_writer(path, ["begin", "end"])
    assert events[-1]["reason"] == "orphaned" and events[-1]["cancelled"] is True


def test_inert_recorder_is_total_noop():
    recorder = FlightRecorder(None)
    recorder.begin("x", session_id=None, model=None, prompt_tokens=1, stream=True)
    recorder.on_delta("x", "content", "y")
    recorder.on_tokens("x", 1, 0.0)
    recorder.end("x", {"request_id": "x"})
    recorder.pc("s", {"stored": True})
    assert recorder.live_depth_sink("x") is None
    snapshot = recorder.snapshot()
    assert snapshot["enabled"] is False and snapshot["active"] == []


def test_pc_event_shape(tmp_path):
    path = str(tmp_path / "flight-9996.jsonl")
    recorder = FlightRecorder(path, text_mode="off")
    recorder.pc(
        "ses_b",
        {
            "stored": False,
            "mode": "abandoned_foreground_busy",
            "reason": "foreground_preempted_postcommit",
            "retry_scheduled": True,
            "ignored_key": "dropped",
        },
    )
    events = _wait_for_writer(path, ["pc"])
    (pc,) = events
    assert pc["session_id"] == "ses_b"
    assert pc["stored"] is False
    assert pc["mode"] == "abandoned_foreground_busy"
    assert pc["retry_scheduled"] is True
    assert "ignored_key" not in pc


def test_resolve_flight_recorder_matrix(tmp_path, monkeypatch):
    class Args:
        flight_recorder = None
        port = 8123

    monkeypatch.delenv("MTPLX_FLIGHT_RECORDER", raising=False)
    monkeypatch.delenv("MTPLX_FLIGHT_TEXT", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    default = resolve_flight_recorder(Args())
    assert default.enabled
    assert default.path.endswith("metrics/flight-8123.jsonl")
    assert default.text_mode == "abnormal"

    monkeypatch.setenv("MTPLX_FLIGHT_RECORDER", "off")
    assert resolve_flight_recorder(Args()).enabled is False

    monkeypatch.setenv("MTPLX_FLIGHT_RECORDER", str(tmp_path / "custom.jsonl"))
    monkeypatch.setenv("MTPLX_FLIGHT_TEXT", "always")
    custom = resolve_flight_recorder(Args())
    assert custom.path == str(tmp_path / "custom.jsonl")
    assert custom.text_mode == "always"

    class ArgOverride:
        flight_recorder = "off"
        port = 8123

    monkeypatch.delenv("MTPLX_FLIGHT_RECORDER", raising=False)
    assert resolve_flight_recorder(ArgOverride()).enabled is False


def test_receipt_sink_emits_flight_end(tmp_path):
    """_record_request_metrics is the single terminal funnel: a receipt with a
    request_id must close the flight record even when the stream never did."""
    from mtplx.server import openai as server_openai

    state = _fake_state()
    path = str(tmp_path / "flight-9995.jsonl")
    state.flight = FlightRecorder(path, text_mode="off")
    state.flight.begin(
        "chatcmpl-sink", session_id="ses_c", model="m", prompt_tokens=7, stream=True
    )
    server_openai._record_request_metrics(
        state,
        {
            "request_id": "chatcmpl-sink",
            "completion_tokens": 3,
            "cached_tokens": 5,
            "finish_reason": "stop",
            "ttft_spans": {"exclusive_s": {"response_tail_wait_s": 12.5}},
        },
    )
    events = _wait_for_writer(path, ["begin", "end"])
    assert events[-1]["completion_tokens"] == 3 and events[-1]["cached_tokens"] == 5
    assert events[-1]["response_tail_wait_s"] == 12.5
    assert state.flight.snapshot()["active"] == []


def test_flight_endpoint_serves_snapshot(tmp_path):
    from mtplx.server.openai import create_app

    state = _fake_state()
    path = str(tmp_path / "flight-9994.jsonl")
    state.flight = FlightRecorder(path, text_mode="off")
    state.flight.begin(
        "chatcmpl-live", session_id="ses_d", model="m", prompt_tokens=9, stream=True
    )
    client = TestClient(create_app(state))
    payload = client.get("/v1/mtplx/flight").json()
    assert payload["enabled"] is True
    assert payload["active"][0]["rid"] == "chatcmpl-live"
    assert payload["active"][0]["phase"] == "prefill"


def test_flight_endpoint_inert_on_stub_state():
    from mtplx.server.openai import create_app

    state = _fake_state()
    if hasattr(state, "flight"):
        state.flight = FlightRecorder(None)
    client = TestClient(create_app(state))
    payload = client.get("/v1/mtplx/flight").json()
    assert payload["enabled"] is False and payload["active"] == []


def test_decode_trace_live_sink_publishes_at_call_site(monkeypatch):
    """The exact seam: _DecodeTrace.maybe_emit must publish by-depth totals to
    the installed sink even with file tracing disabled, throttle to ~1 Hz,
    honor force/final, and disarm a raising sink without propagating."""
    monkeypatch.delenv("MTPLX_DECODE_TRACE_JSONL", raising=False)
    from mtplx import generation as generation_mod

    received = []
    generation_mod.set_live_decode_sink(lambda payload: received.append(payload))
    try:
        trace = generation_mod._DecodeTrace(
            prompt_tokens=10,
            max_tokens=100,
            speculative_depth=3,
            sampler=None,
            verify_strategy="joint",
            verify_core="fused",
            mtp_history_policy="managed",
            mtp_cache_policy="paged",
            trace_label=None,
            trace_metadata=None,
        )
        assert trace.enabled is False  # file trace off; live sink still active
        totals = {
            "generated_tokens": 12,
            "accepted_by_depth": [5, 3, 1],
            "drafted_by_depth": [6, 6, 6],
            "verify_calls": 7,
        }
        kwargs = dict(
            cache=None,
            mtp_cache=None,
            mtp_history_materialize_every=0,
            mtp_history_materialize_events=0,
        )
        trace.maybe_emit(force=False, final=False, totals=totals, **kwargs)
        assert len(received) == 1  # first publish immediate
        assert received[0]["accepted_by_depth"] == [5, 3, 1]
        trace.maybe_emit(force=False, final=False, totals=totals, **kwargs)
        assert len(received) == 1  # throttled inside the 1s window
        trace.maybe_emit(force=True, final=False, totals=totals, **kwargs)
        assert len(received) == 2  # force bypasses the throttle

        def boom(_payload):
            raise RuntimeError("sink broke")

        trace.live_sink = boom
        trace.maybe_emit(force=True, final=False, totals=totals, **kwargs)
        assert trace.live_sink is None  # disarmed, decode untouched
    finally:
        generation_mod.set_live_decode_sink(None)


def test_decode_trace_without_sink_costs_nothing(monkeypatch):
    monkeypatch.delenv("MTPLX_DECODE_TRACE_JSONL", raising=False)
    from mtplx import generation as generation_mod

    generation_mod.set_live_decode_sink(None)
    trace = generation_mod._DecodeTrace(
        prompt_tokens=1,
        max_tokens=1,
        speculative_depth=2,
        sampler=None,
        verify_strategy="joint",
        verify_core="fused",
        mtp_history_policy="managed",
        mtp_cache_policy="paged",
        trace_label=None,
        trace_metadata=None,
    )
    assert trace.live_sink is None
    trace.maybe_emit(
        force=True,
        final=False,
        totals={"generated_tokens": 1},
        cache=None,
        mtp_cache=None,
        mtp_history_materialize_every=0,
        mtp_history_materialize_events=0,
    )  # no sink, file trace off: returns without touching anything


def test_non_streaming_requests_get_sink_driven_samples(tmp_path):
    """Non-streaming requests never enter the SSE drain (on_tokens never
    fires) — found 2026-08-22 when an Ivan-harness arm left 75 requests with
    begin/end and zero samples. The generation-side depth sink now emits the
    file sample itself when the stream side hasn't."""
    path = str(tmp_path / "flight-9998.jsonl")
    recorder = FlightRecorder(path, text_mode="off")
    recorder.begin(
        "chatcmpl-ns", session_id="ses_ns", model="m", prompt_tokens=500, stream=False
    )
    sink = recorder.live_depth_sink("chatcmpl-ns")
    assert sink is not None
    sink(
        {
            "generated_tokens": 40,
            "accepted_by_depth": [10, 6, 2],
            "drafted_by_depth": [16, 16, 16],
            "verify_time_s": 0.8,
            "draft_time_s": 0.1,
        }
    )
    recorder.end("chatcmpl-ns", {"request_id": "chatcmpl-ns", "completion_tokens": 40})
    assert _wait_for_writer(path, ["begin", "s", "end"])
    events = _read_events(path)
    sample = next(e for e in events if e["ev"] == "s")
    assert sample["gen"] == 40
    assert sample["acc"] == [10, 6, 2]
    assert sample["drf"] == [16, 16, 16]
    assert sample["ctx"] == 540
    assert "tps" not in sample, "no stream window -> no fabricated rate"


def test_non_stream_token_callback_feeds_the_flight_recorder():
    """A non-streaming chat request must drive the recorder's token hook the
    way the SSE drain loop does, or /v1/mtplx/flight reports it as a
    never-ending prefill. Both feed the same per-request progress helper,
    whose recorder calls tests/test_nonstream_dashboard_progress.py pins."""
    import inspect
    import re

    from mtplx.server import openai as server

    source = inspect.getsource(server)
    start = source.index("def _nonstream_on_tokens(")
    body = source[start : source.index("def adopt_forked_session(", start)]
    assert re.search(r"nonstream_progress\.on_tokens\(\s*len\(new_tokens\),", body)
    helper = inspect.getsource(server._DashboardDecodeProgress.on_tokens)
    assert re.search(r"recorder\.on_tokens\(self\._request_id,", helper)


def _make_fake_v3_adapter(emitted_tokens=(101, 102)):
    from concurrent.futures import Future
    from types import SimpleNamespace

    class _FakeV3Adapter:
        model_scheduler = SimpleNamespace(submit_foreground=lambda fn: fn())

        def submit_request(self, spec):
            cb = (spec.metadata or {}).get("token_callback")
            if callable(cb):
                cb(list(emitted_tokens))
            now = time.perf_counter()
            fut: Future = Future()
            fut.set_result(
                SimpleNamespace(
                    request_id=spec.request_id,
                    emitted_tokens=list(emitted_tokens),
                    finish_reason="stop",
                    submitted_s=now - 0.05,
                    admitted_s=now - 0.04,
                    prefill_done_s=now - 0.02,
                    first_token_s=now - 0.02,
                    finished_s=now,
                    accepted_draft_tokens=1,
                    decode_rounds_run=1,
                    prefill_chunks_run=1,
                    metadata={
                        "cache_hit": False,
                        "restored_tokens": 0,
                        "cache_source": "none",
                        "restore_mode": "cold",
                        "v3_stats": {},
                    },
                )
            )
            return fut

        def cancel_request(self, _rid):
            return None

    return _FakeV3Adapter()


def test_v3_scheduler_streaming_turn1_records_receipt_and_closes_flight_cleanly(
    tmp_path, monkeypatch
):
    """Concurrent Turn-1 requests on /v1/chat/completions (OpenCode) and
    /v1/messages (Claude Code) route through _run_v3_scheduler_generation_dispatched;
    both must write a completion receipt to request-log and close flight with
    reason='stop' instead of 'orphaned'."""
    from mtplx.server import openai as srv
    from test_server_openai import CaptureTokenizer

    log_path = tmp_path / "request-log-8000.jsonl"
    flight_path = str(tmp_path / "flight-8000.jsonl")
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )

    state = _fake_state()
    state.args.stats_footer = False
    state.runtime.tokenizer = CaptureTokenizer()
    state.runtime.tokenizer.decode = lambda ids, **_k: "hello world"
    state.flight = FlightRecorder(flight_path, text_mode="off")
    state.v3_scheduler = _make_fake_v3_adapter()
    monkeypatch.setattr(srv, "_use_v3_scheduler_adapter", lambda _s, _kw: True)

    client = TestClient(srv.create_app(state))

    # 1. /v1/chat/completions streaming (OpenCode Turn 1)
    r_chat = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": state.model_id,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r_chat.status_code == 200, r_chat.text
    assert "data: [DONE]" in r_chat.text

    # 2. /v1/messages streaming (Claude Code Turn 1)
    r_msg = client.post(
        "/v1/messages",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": state.model_id,
            "stream": True,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert r_msg.status_code == 200, r_msg.text
    assert "event: message_stop" in r_msg.text

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    for row in rows:
        assert row["request_id"]
        assert row["completion_tokens"] == 2
        assert row["finish_reason"] == "stop"
        assert not row.get("request_cancelled")

    deadline = time.time() + 3.0
    end_events = []
    while time.time() < deadline:
        if os.path.exists(flight_path):
            end_events = [e for e in _read_events(flight_path) if e.get("ev") == "end"]
            if len(end_events) >= 2:
                break
        time.sleep(0.05)
    assert len(end_events) == 2
    for ev in end_events:
        assert ev["reason"] == "stop", ev
        assert ev["cancelled"] is False, ev
        assert ev["completion_tokens"] == 2


def test_streaming_early_disconnect_after_final_chunk_still_flushes_receipt(
    tmp_path, monkeypatch
):
    """If a client closes the SSE stream right after reading the final chunk
    (before [DONE]), OR disconnects mid-stream after a content delta, the
    request-log receipt must still flush and flight must never end 'orphaned'."""
    import asyncio

    from mtplx.server import openai as srv
    from test_server_openai import CaptureTokenizer

    log_path = tmp_path / "request-log-early.jsonl"
    flight_path = str(tmp_path / "flight-early.jsonl")
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )

    state = _fake_state()
    state.args.stats_footer = False
    state.runtime.tokenizer = CaptureTokenizer()
    state.runtime.tokenizer.decode = lambda ids, **_k: "answer text"
    state.flight = FlightRecorder(flight_path, text_mode="off")
    state.v3_scheduler = _make_fake_v3_adapter()
    monkeypatch.setattr(srv, "_use_v3_scheduler_adapter", lambda _s, _kw: True)

    app = srv.create_app(state)
    chat_route = next(
        route.endpoint
        for route in app.routes
        if getattr(route, "path", None) == "/v1/chat/completions"
    )

    class _FakeReq:
        url = type("U", (), {"path": "/v1/chat/completions"})()
        headers = {"x-mtplx-cache-mode": "bypass"}

        async def is_disconnected(self):
            return False

    async def _drive_close_on(marker: str):
        resp = await chat_route(
            _FakeReq(),
            srv.ChatCompletionRequest(
                model=state.model_id,
                stream=True,
                messages=[{"role": "user", "content": "hello"}],
            ),
        )
        seen = False
        async for raw in resp.body_iterator:
            text = raw.decode() if isinstance(raw, bytes) else str(raw)
            if marker in text:
                seen = True
                await resp.body_iterator.aclose()
                break
        assert seen

    # Case 1: client closes immediately upon receiving the final finish_reason chunk (before [DONE]).
    asyncio.run(_drive_close_on('"finish_reason": "stop"'))
    # Case 2: client disconnects mid-stream right after seeing a content delta.
    asyncio.run(_drive_close_on('"answer text"'))

    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert rows[0]["request_id"]
    assert rows[0]["completion_tokens"] == 2
    assert rows[0]["finish_reason"] == "stop"
    assert not rows[0].get("request_cancelled")
    assert rows[1]["request_id"]
    assert rows[1]["completion_tokens"] == 2

    deadline = time.time() + 3.0
    end_events = []
    while time.time() < deadline:
        if os.path.exists(flight_path):
            end_events = [e for e in _read_events(flight_path) if e.get("ev") == "end"]
            if len(end_events) >= 2:
                break
        time.sleep(0.05)
    assert len(end_events) == 2
    assert end_events[0]["reason"] == "stop", end_events[0]
    assert end_events[0]["cancelled"] is False, end_events[0]
    assert end_events[1]["reason"] != "orphaned", end_events[1]


def _wait_for_mem(path, min_count=1, *, predicate=None, timeout_s=3.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if os.path.exists(path):
            mems = [e for e in _read_events(path) if e.get("ev") == "mem"]
            if len(mems) >= min_count and (predicate is None or any(predicate(e) for e in mems)):
                return mems
        time.sleep(0.02)
    have = [e for e in _read_events(path) if e.get("ev") == "mem"] if os.path.exists(path) else []
    raise AssertionError(f"writer never produced matching mem events (min={min_count}); have {have}")


def test_memory_hard_kill_before_finish_and_ts_alignment(tmp_path):
    """Memory attribution persists during prefill and decode BEFORE end() so a
    hard stop leaves durable RAM evidence aligned with progress ts."""
    path, tick = str(tmp_path / "flight-mem-unfin.jsonl"), {"n": 0}

    def fake_sampler():
        tick["n"] += 1
        n = tick["n"]
        return {
            "phys_footprint_bytes": 50_000_000_000 + n * 1_000_000,
            "mlx_active_bytes": 40_000_000_000 + n * 500_000, "mlx_cache_bytes": 8_000_000_000,
            "mlx_peak_bytes": 48_000_000_000 + n * 500_000, "sys_available_bytes": 20_000_000_000,
            "sys_free_bytes": 2_000_000_000, "sys_compressor_bytes": 35_000_000_000 + n * 1_000_000,
            "sys_swap_used_bytes": 1_000_000_000, "sys_wired_bytes": 70_000_000_000,
            "bank_bytes": 7_000_000_000, "bank_lease_bytes": 2_000_000_000,
            "bank_entries": 18, "bank_lease_entries": 2, "engine_path": "v3_shared_batch",
            "compute_mode": "smode", "gen_mode": "mtp", "scheduler_mode": "auto", "kv_layout": "paged",
            "v3_active": 2, "v3_prefill": 1, "v3_decode": 1, "v3_waiting": 0, "v3_postcommit": 0,
            "v3_reserved_bytes": 12_000_000_000,
        }

    recorder = FlightRecorder(path, text_mode="off", memory_sampler=fake_sampler, memory_interval_s=0.05)
    try:
        recorder.begin("chatcmpl-unfin", session_id="ses_unfin", model="/Users/example/m", prompt_tokens=32_000, stream=True)
        prefill_mems = _wait_for_mem(path, min_count=2)
        first = prefill_mems[0]
        assert (first["active_count"], first["prefill_count"], first["decode_count"]) == (1, 1, 0)
        assert first["active"] == [{"rid": "chatcmpl-unfin", "phase": "prefill", "prompt": 32_000, "gen": 0, "ctx": 32_000}]
        assert first["mlx_cache_bytes"] == 8_000_000_000 and first["bank_lease_entries"] == 2
        assert first["engine_path"] == "v3_shared_batch" and first["kv_layout"] == "paged"
        assert prefill_mems[-1]["phys_footprint_bytes"] > first["phys_footprint_bytes"]

        # Transition into decode without calling end() (simulated hard kill).
        recorder.note_decode_started("chatcmpl-unfin", {"tokens_done": 32_000})
        recorder.live_depth_sink("chatcmpl-unfin")({"generated_tokens": 12, "verify_route": "compiled_v3"})
        recorder.on_tokens("chatcmpl-unfin", 12, time.perf_counter())
        all_mems = _wait_for_mem(
            path, min_count=len(prefill_mems) + 1,
            predicate=lambda e: e.get("decode_count") == 1 and e["active"][0]["gen"] == 12,
        )
        events = _read_events(path)
        begin_ev = next(e for e in events if e["ev"] == "begin")
        progress_ev = next(e for e in events if e["ev"] == "s")
        decode_mem = next(e for e in reversed(all_mems) if e.get("decode_count") == 1)
        assert decode_mem["active"][0] == {"rid": "chatcmpl-unfin", "phase": "decode", "prompt": 32_000, "gen": 12, "ctx": 32_012, "route": "compiled_v3"}
        assert begin_ev["ts"] <= first["ts"] <= decode_mem["ts"]
        assert abs(decode_mem["ts"] - progress_ev["ts"]) < 1.0
        assert not [e for e in events if e.get("ev") == "end"]
    finally:
        recorder.close()


def test_memory_overlap_global_cadence_idle_stop_and_privacy(tmp_path):
    """Overlapping requests share one global cadence, stop at idle, align ts
    within [begin, end], and never leak prompts, paths, tokens, or session IDs."""
    path, calls, interval_s = str(tmp_path / "flight-mem-overlap.jsonl"), {"n": 0}, 0.12

    def noisy_sampler():
        calls["n"] += 1
        return {
            "phys_footprint_bytes": 60_000_000_000, "engine_path": "v3_shared_batch", "v3_active": 3,
            "compute_mode": "/Users/secret_user/path", "session_id": "SENSITIVE_SES_999",
            "prompt": "SECRET_PROMPT", "completion": "SECRET_COMP", "reasoning": "SECRET_REASON",
            "username": "secret_user", "api_key": "sk-secret-123", "tail": "SECRET_TAIL",
        }

    recorder = FlightRecorder(path, text_mode="off", memory_sampler=noisy_sampler, memory_interval_s=interval_s)
    try:
        t0 = time.perf_counter()
        recorder.begin("r1", session_id="SENSITIVE_SES_999", model="/Users/secret_user/m", prompt_tokens=10_000, stream=True)
        recorder.begin("r2", session_id="s2", model="m", prompt_tokens=20_000, stream=True)
        recorder.begin("r3", session_id="s3", model="m", prompt_tokens=30_000, stream=True)
        recorder.on_delta("r1", "reasoning_content", "SECRET_REASON")
        recorder.on_delta("r1", "content", "SECRET_COMP")
        recorder.note_decode_started("r1", {"tokens_done": 10_000})
        recorder.note_decode_started("r2", {"tokens_done": 20_000})
        for step in range(12):
            now = t0 + step * 0.02
            recorder.on_tokens("r1", 2, now)
            recorder.on_tokens("r2", 3, now)
            time.sleep(0.02)

        mems = _wait_for_mem(
            path, min_count=2,
            predicate=lambda e: e.get("active_count") == 3 and {i["rid"] for i in e["active"]} == {"r1", "r2", "r3"},
        )
        overlap = next(e for e in reversed(mems) if e.get("active_count") == 3 and {i["rid"] for i in e["active"]} == {"r1", "r2", "r3"})
        assert (overlap["decode_count"], overlap["prefill_count"]) == (2, 1)
        by_rid = {i["rid"]: i for i in overlap["active"]}
        assert by_rid["r3"]["phase"] == "prefill" and by_rid["r3"]["ctx"] == 30_000
        assert by_rid["r1"]["phase"] == "decode" and by_rid["r1"]["ctx"] > 10_000
        # One cadence for all three users: no two samples closer than the
        # interval, however long a busy Mac took for the loop above.
        samples, elapsed = calls["n"], time.perf_counter() - t0
        assert 2 <= samples <= elapsed / interval_s + 1

        raw = json.dumps(overlap)
        for forbidden in ("SENSITIVE_SES_999", "secret_user", "SECRET_PROMPT", "SECRET_COMP", "SECRET_REASON", "sk-secret-123", "SECRET_TAIL"):
            assert forbidden not in raw
        assert "compute_mode" not in overlap and "session_id" not in overlap

        for rid in ("r1", "r2", "r3"):
            recorder.end(rid, {"request_id": rid, "finish_reason": "stop"})
        deadline = time.time() + 2.0
        while time.time() < deadline and len([e for e in _read_events(path) if e.get("ev") == "end"]) < 3:
            time.sleep(0.02)
        events = _read_events(path)
        begins = [e["ts"] for e in events if e["ev"] == "begin"]
        ends = [e["ts"] for e in events if e["ev"] == "end"]
        all_mems = [e["ts"] for e in events if e["ev"] == "mem"]
        assert len(ends) == 3 and min(begins) <= min(all_mems) and max(all_mems) <= max(ends)
        idle_calls = calls["n"]
        time.sleep(interval_s * 2.2)
        assert calls["n"] == idle_calls
    finally:
        recorder.close()


def test_memory_weakref_does_not_pin_server_state_model_or_session_bank(tmp_path, monkeypatch):
    """FlightRecorder and its live daemon writer hold ServerState only via
    weakref so model weights and SessionBank are never pinned."""
    import gc
    import weakref
    from types import SimpleNamespace

    from mtplx import os_memory, system_memory
    from mtplx.server.openai import ServerState
    from mtplx.session_bank import SessionBank, SessionBankEntry

    monkeypatch.setattr(os_memory, "phys_footprint_bytes", lambda pid=None: 64_000_000_000)
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: None)

    class _DummyModel:
        pass

    model = _DummyModel()
    bank = SessionBank(max_entries=4, max_bytes=1 << 34, per_session_max_bytes=1 << 34)
    common = dict(model_path="models/example", mtp_enabled=True, hidden_variant=None, cache_snapshot=None, logits=None, hidden=None)
    bank._entries[(1,)] = SessionBankEntry(token_ids=(1,), token_hash="h1", nbytes=3_000_000_000, **common)
    bank._entries[(2,)] = SessionBankEntry(token_ids=(2,), token_hash="h2", live_ref_only=True, cache_ref=object(), lease_pinned_nbytes=1_550_000_000, **common)
    flight_path = str(tmp_path / "flight-weakref.jsonl")
    state = ServerState.__new__(ServerState)
    state.args = SimpleNamespace(flight_recorder=flight_path, port=8126, generation_mode="mtp", scheduler_mode="auto")
    state.runtime, state.sessions, state.v3_scheduler = SimpleNamespace(model=model), SimpleNamespace(bank=bank), None
    state.compute_mode = SimpleNamespace(wire_name="smode")

    recorder = resolve_flight_recorder(state.args, state=state)
    recorder._memory_interval_s = 0.05
    refs = (weakref.ref(state), weakref.ref(model), weakref.ref(bank))
    try:
        recorder.begin("r-weak", session_id="s", model="m", prompt_tokens=100, stream=True)
        first = _wait_for_mem(flight_path, min_count=1)[0]
        assert first["bank_bytes"] == 4_550_000_000 and first["bank_lease_bytes"] == 1_550_000_000
        assert first["bank_entries"] == 2 and first["bank_lease_entries"] == 1
        assert recorder._writer is not None and recorder._writer.is_alive()

        # Drop all references WHILE the daemon writer thread is still alive. It
        # has them only while it takes a sample, and one may be running now.
        del state, model, bank
        until = time.monotonic() + 20
        while any(ref() is not None for ref in refs) and time.monotonic() < until:
            gc.collect()
            time.sleep(0.005)
        assert all(ref() is None for ref in refs)

        after_gc = _wait_for_mem(flight_path, min_count=2, predicate=lambda e: "bank_bytes" not in e)
        assert after_gc[-1]["phys_footprint_bytes"] == 64_000_000_000
    finally:
        recorder.close()


def test_memory_disabled_contention_and_missing_fields(tmp_path, monkeypatch):
    """Disabled recorder stays inert; contended V3 lock never blocks; missing
    or failing probes and non-weakrefable _fake_state() degrade cleanly."""
    import threading
    from types import SimpleNamespace

    from mtplx import os_memory, system_memory
    from mtplx.server import flight_recorder as fr_mod

    # 1. Disabled recorder: zero calls, zero writer thread.
    calls = {"n": 0}
    inert = FlightRecorder(None, memory_sampler=lambda: (calls.__setitem__("n", calls["n"] + 1) or {}), memory_interval_s=0.02)
    inert.begin("r-off", session_id="s", model="m", prompt_tokens=10, stream=True)
    inert.on_tokens("r-off", 5, time.perf_counter())
    time.sleep(0.05)
    inert.end("r-off", {"request_id": "r-off"})
    assert calls["n"] == 0 and inert._writer is None
    monkeypatch.delenv("MTPLX_FLIGHT_RECORDER", raising=False)
    off_rec = resolve_flight_recorder(SimpleNamespace(flight_recorder="off", port=8124), state=_fake_state())
    assert off_rec.enabled is False and off_rec._memory_sampler is None

    # 2. Non-blocking V3 contention + full scalar attribution read.
    monkeypatch.setattr(os_memory, "phys_footprint_bytes", lambda pid=None: 68_000_000_000)
    monkeypatch.setattr(
        system_memory, "read_system_memory",
        lambda: system_memory.SystemMemory(
            available_bytes=19_200_000_000, total_bytes=128 * 1024**3, level_percent=22,
            free_bytes=1_500_000_000, wired_bytes=72_000_000_000,
            compressor_bytes=40_430_000_000, swap_used_bytes=2_000_000_000,
        ),
    )
    v3_lock = threading.Lock()
    v3_sched = SimpleNamespace(
        _lock=v3_lock, config=SimpleNamespace(kv_layout=SimpleNamespace(wire_name="paged")),
        _active={"r1": 1, "r2": 2, "r3": 3}, _prefill=[1], _decode_ready=[2, 3],
        _waiting=[], _prefix_waiting={}, _postcommit=[], _reserved_bytes=14_000_000_000,
    )
    bank = SimpleNamespace(_entries={(1,): SimpleNamespace(held_nbytes=5_500_000_000, live_ref_only=False), (2,): SimpleNamespace(held_nbytes=1_550_000_000, live_ref_only=True)})
    stub = SimpleNamespace(
        compute_mode=SimpleNamespace(wire_name="smode"),
        args=SimpleNamespace(generation_mode="mtp", scheduler_mode="auto"),
        sessions=SimpleNamespace(bank=bank), v3_scheduler=SimpleNamespace(scheduler=v3_sched),
    )
    full = fr_mod._sample_memory(stub)
    assert full["phys_footprint_bytes"] == 68_000_000_000 and full["sys_compressor_bytes"] == 40_430_000_000
    assert full["bank_bytes"] == 7_050_000_000 and full["bank_lease_bytes"] == 1_550_000_000
    assert (full["engine_path"], full["v3_active"], full["v3_prefill"], full["v3_decode"]) == ("v3_shared_batch", 3, 1, 2)
    assert full["v3_reserved_bytes"] == 14_000_000_000 and full["kv_layout"] == "paged"

    held, release = threading.Event(), threading.Event()
    holder = threading.Thread(target=lambda: (v3_lock.acquire(), held.set(), release.wait(2.0), v3_lock.release()), daemon=True)
    holder.start()
    assert held.wait(1.0)
    try:
        t0 = time.monotonic()
        contended = fr_mod._sample_memory(stub)
        elapsed = time.monotonic() - t0
    finally:
        release.set()
        holder.join(timeout=1.0)
    assert elapsed < 0.2 and contended["engine_path"] == "v3_busy" and "v3_active" not in contended
    assert contended["phys_footprint_bytes"] == 68_000_000_000 and contended["bank_bytes"] == 7_050_000_000

    # 3. Missing / raising probes & non-weakrefable _fake_state() degrade cleanly.
    monkeypatch.setattr(os_memory, "phys_footprint_bytes", lambda pid=None: None)
    monkeypatch.setattr(system_memory, "read_system_memory", lambda: (_ for _ in ()).throw(OSError("down")))
    fake = _fake_state()
    fake.args.flight_recorder = str(tmp_path / "flight-degraded.jsonl")
    recorder = resolve_flight_recorder(fake.args, state=fake)
    try:
        recorder.begin("r-deg", session_id=None, model=None, prompt_tokens=64, stream=False)
        ev = _wait_for_mem(fake.args.flight_recorder, min_count=1)[0]
        assert ev["active_count"] == 1 and ev["active"][0]["rid"] == "r-deg"
        for absent in ("phys_footprint_bytes", "sys_available_bytes", "bank_bytes", "v3_active"):
            assert absent not in ev
    finally:
        recorder.close()
