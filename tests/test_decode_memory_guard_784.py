"""#784: decode-time memory guard trips must surface as 507 / insufficient_memory.

Decode loops such as the block drafter (`block_draft/serve_loop.py`) call the
same `abort_check` callback as prefill, but return `finish_reason="cancelled"`
instead of raising `PostcommitAbort`. Previously `_run_generation_steps` only
checked `prefill_system_guard.tripped` and `_pressure_abort_requested(state)`
inside `except PostcommitAbort`, so a decode-time memory-guard trip reached
clients as HTTP 200 with `finish_reason: "cancelled"` and no error chunk.
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import mtplx.server.openai as srv
from test_server_openai import _fake_streaming_session_state


class _TrippingGuard:
    def __init__(self, reason: str = "compressor_runaway", *, trip: bool = True) -> None:
        self.reason = reason
        self.should_trip = trip
        self.tripped = None
        self.shed = None
        self.tokens_done = 0
        self.prefill_done_by = "prefill_progress"

    def note_prefill_progress(self, payload) -> None:
        pass

    def trajectory(self):
        return None

    def __call__(self) -> bool:
        if not self.should_trip:
            return False
        self.tripped = {
            "action": "prefill_system_abort",
            "reason": self.reason,
            "chunk_reserve_bytes": 0,
            "reserve_after_prefill": True,
            "prefill_done_by": self.prefill_done_by,
            "engine_bytes": 40 * 1024**3,
            "limit_bytes": 48 * 1024**3,
            "allocator_pool_bytes": 0,
            "system_available_bytes": 2 * 1024**3,
            "abort_floor_bytes": 4 * 1024**3,
            "system_memory": {"compressor_bytes": 10 * 1024**3},
            "previous_system_memory": {"compressor_bytes": 2 * 1024**3},
            "interval_s": 12.5,
        }
        return True


def _fake_decode_output(tokens: list[int], text: str, finish_reason: str):
    return SimpleNamespace(
        tokens=tokens,
        text=text,
        stats=SimpleNamespace(
            to_dict=lambda: {
                "prompt_eval_time_s": 0.001,
                "cache_restore_time_s": 0.0,
                "generated_tokens": len(tokens),
                "elapsed_s": 0.01,
                "tok_s": 200.0,
            }
        ),
        final_state=None,
        finish_reason=finish_reason,
    )


def _make_state():
    state = _fake_streaming_session_state()
    state.draft_sampler = None
    state.requests_completed = 0
    return state


class TestDecodeMemoryGuardRefusal:
    def test_streaming_decode_guard_trip_emits_insufficient_memory_error_chunk(
        self, monkeypatch
    ):
        state = _make_state()
        shed: list[bool] = []
        monkeypatch.setattr(
            srv, "_shed_after_allocation_failure", lambda _state: shed.append(True) or {}
        )
        monkeypatch.setattr(
            srv,
            "make_prefill_system_guard",
            lambda *_a, **_kw: _TrippingGuard("compressor_runaway"),
        )

        def fake_generate_mtpk(_rt, _prompt_ids, **kw):
            cb = kw.get("token_callback")
            tokens = [ord("O"), ord("K")]
            if cb is not None:
                cb(tokens)
            assert kw["abort_check"]() is True
            return _fake_decode_output(tokens, "OK", "cancelled")

        monkeypatch.setattr(srv, "generate_mtpk", fake_generate_mtpk)

        with TestClient(srv.create_app(state)) as client:
            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": "decode-guard-stream"},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "enable_thinking": False,
                    "max_tokens": 16,
                    "stream": True,
                },
            ) as response:
                assert response.status_code == 200
                body = response.read().decode()

        payloads = [
            json.loads(line.removeprefix("data: "))
            for line in body.splitlines()
            if line.startswith("data: {")
        ]
        assert body.rstrip().endswith("data: [DONE]")
        content = "".join(
            (choice.get("delta") or {}).get("content") or ""
            for payload in payloads
            for choice in payload.get("choices", [])
        )
        assert content == "OK"
        finish_reasons = [
            choice.get("finish_reason")
            for payload in payloads
            for choice in payload.get("choices", [])
            if choice.get("finish_reason") is not None
        ]
        assert finish_reasons == ["error"]
        (error_payload,) = [payload["error"] for payload in payloads if "error" in payload]
        assert error_payload["code"] == "insufficient_memory"
        assert "during decode" in error_payload["message"]
        memory = error_payload["detail"]["memory"]
        assert memory["reason"] == "compressor_runaway"
        assert memory["phase"] == "decode"
        assert shed == [True]
        assert state.sessions.bank.puts == []

    def test_a_completions_stream_that_fails_sends_its_held_text_and_the_error(self, monkeypatch):
        """The held text used to raise a NameError here, so the client saw a dead stream."""
        state = _make_state()
        monkeypatch.setattr(srv, "_shed_after_allocation_failure", lambda _state: {})
        monkeypatch.setattr(srv._IncrementalTokenDecoder, "finish", lambda _self: "!")

        def failing(_rt, _prompt_ids, **kw):
            kw["token_callback"]([ord("O"), ord("K")])
            raise RuntimeError("the GPU went away")

        monkeypatch.setattr(srv, "generate_mtpk", failing)
        with TestClient(srv.create_app(state)) as client:
            with client.stream(
                "POST", "/v1/completions", json={"prompt": "hi", "max_tokens": 16, "stream": True}
            ) as response:
                body = response.read().decode()
        payloads = [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]
        assert body.rstrip().endswith("data: [DONE]")
        text = "".join(c.get("text") or "" for p in payloads for c in p.get("choices", []))
        assert text == "OK!"
        assert [p["error"]["message"] for p in payloads if "error" in p]

    def test_nonstream_decode_guard_trip_returns_http_507(self, monkeypatch):
        state = _make_state()
        shed: list[bool] = []
        monkeypatch.setattr(
            srv, "_shed_after_allocation_failure", lambda _state: shed.append(True) or {}
        )
        monkeypatch.setattr(
            srv,
            "make_prefill_system_guard",
            lambda *_a, **_kw: _TrippingGuard("compressor_runaway"),
        )

        def fake_generate_mtpk(_rt, _prompt_ids, **kw):
            cb = kw.get("token_callback")
            tokens = [ord("H"), ord("i")]
            if cb is not None:
                cb(tokens)
            assert kw["abort_check"]() is True
            return _fake_decode_output(tokens, "Hi", "cancelled")

        monkeypatch.setattr(srv, "generate_mtpk", fake_generate_mtpk)

        with TestClient(srv.create_app(state)) as client:
            response = client.post(
                "/v1/chat/completions",
                headers={"x-mtplx-session-id": "decode-guard-nonstream"},
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "enable_thinking": False,
                    "max_tokens": 16,
                    "stream": False,
                },
            )

        assert response.status_code == 507
        error = response.json()["error"]
        assert error["code"] == "insufficient_memory"
        assert "during decode" in error["message"]
        assert error["detail"]["memory"]["reason"] == "compressor_runaway"
        assert error["detail"]["memory"]["phase"] == "decode"
        assert shed == [True]
        assert state.sessions.bank.puts == []

    def test_decode_sustained_pressure_abort_returns_http_507(self, monkeypatch):
        state = _make_state()
        state.pressure_abort_event = threading.Event()
        state.dashboard.last_memory_pressure_source = "allocator"
        shed: list[bool] = []
        monkeypatch.setattr(
            srv, "_shed_after_allocation_failure", lambda _state: shed.append(True) or {}
        )
        monkeypatch.setattr(
            srv,
            "make_prefill_system_guard",
            lambda *_a, **_kw: _TrippingGuard(trip=False),
        )

        def fake_generate_mtpk(_rt, _prompt_ids, **kw):
            cb = kw.get("token_callback")
            tokens = [ord("A")]
            if cb is not None:
                cb(tokens)
            state.pressure_abort_event.set()
            assert kw["abort_check"]() is True
            return _fake_decode_output(tokens, "A", "cancelled")

        monkeypatch.setattr(srv, "generate_mtpk", fake_generate_mtpk)

        with TestClient(srv.create_app(state)) as client:
            response = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "hi"}],
                    "enable_thinking": False,
                    "max_tokens": 16,
                    "stream": False,
                },
            )

        assert response.status_code == 507
        error = response.json()["error"]
        assert "insufficient memory" in error["message"]
        assert "sustained critical memory pressure during decode" in error["message"]
        assert shed == [True]

    def test_ar_decode_guard_trip_raises_507_and_records_observability(self, monkeypatch):
        state = _make_state()
        monkeypatch.setattr(srv, "_shed_after_allocation_failure", lambda _state: {})
        monkeypatch.setattr(
            srv,
            "make_prefill_system_guard",
            lambda *_a, **_kw: _TrippingGuard("under_abort_floor"),
        )

        def fake_generate_ar(_rt, _prompt_ids, **kw):
            cb = kw.get("token_callback")
            tokens = [ord("X")]
            if cb is not None:
                cb(tokens)
            assert kw["abort_check"]() is True
            return _fake_decode_output(tokens, "X", "cancelled")

        monkeypatch.setattr(srv, "generate_ar", fake_generate_ar)
        observability: dict = {"request_id": "ar-decode-abort"}

        with pytest.raises(HTTPException) as exc_info:
            srv._drive_generation_steps(
                state,
                srv._run_generation_steps(
                    state,
                    [1, 2, 3],
                    max_tokens=8,
                    temperature=0.0,
                    top_p=1.0,
                    top_k=0,
                    seed=7,
                    generation_mode="ar",
                    request_observability=observability,
                    stream_mode=False,
                ),
            )

        assert exc_info.value.status_code == 507
        assert exc_info.value.detail["code"] == "insufficient_memory"
        assert exc_info.value.detail["memory"]["phase"] == "decode"
        assert observability["prefill_system_abort"]["reason"] == "under_abort_floor"
        assert observability["prefill_system_abort"]["phase"] == "decode"

    def test_client_cancel_does_not_turn_into_507(self, monkeypatch):
        state = _make_state()
        guard = _TrippingGuard("compressor_runaway")
        monkeypatch.setattr(srv, "_shed_after_allocation_failure", lambda _state: {})
        monkeypatch.setattr(srv, "make_prefill_system_guard", lambda *_a, **_kw: guard)
        cancel_event = threading.Event()

        def fake_generate_mtpk(_rt, _prompt_ids, **kw):
            # Guard tripped, but client also cancelled.
            guard()
            cancel_event.set()
            return _fake_decode_output([ord("X")], "X", "cancelled")

        monkeypatch.setattr(srv, "generate_mtpk", fake_generate_mtpk)

        result = srv._drive_generation_steps(
            state,
            srv._run_generation_steps(
                state,
                [1, 2, 3],
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=7,
                generation_mode="mtp",
                cancel_event=cancel_event,
                request_observability={"request_id": "client-cancel"},
                stream_mode=False,
            ),
        )
        assert result["finish_reason"] == "cancelled"

    def test_completed_generation_not_turned_into_507_if_guard_tripped_after_finish(
        self, monkeypatch
    ):
        state = _make_state()
        guard = _TrippingGuard("compressor_runaway")
        monkeypatch.setattr(srv, "_shed_after_allocation_failure", lambda _state: {})
        monkeypatch.setattr(srv, "make_prefill_system_guard", lambda *_a, **_kw: guard)

        def fake_generate_mtpk(_rt, _prompt_ids, **kw):
            # Simulates abort_check() firing during post-decode cleanup after normal stop.
            assert kw["abort_check"]() is True
            return _fake_decode_output([ord("O"), ord("K")], "OK", "stop")

        monkeypatch.setattr(srv, "generate_mtpk", fake_generate_mtpk)

        result = srv._drive_generation_steps(
            state,
            srv._run_generation_steps(
                state,
                [1, 2, 3],
                max_tokens=8,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                seed=7,
                generation_mode="mtp",
                request_observability={"request_id": "completed-stop"},
                stream_mode=False,
            ),
        )
        assert result["finish_reason"] == "stop"
        assert result["text"] == "OK"

    @pytest.mark.parametrize("reason", ["compressor_runaway", "engine_limit", "under_abort_floor"])
    def test_prefill_system_abort_exception_decode_phase_wording(self, monkeypatch, reason):
        monkeypatch.setattr(srv, "_shed_after_allocation_failure", lambda _state: {})
        guard = _TrippingGuard(reason)
        assert guard() is True
        err = srv._prefill_system_abort_exception(
            SimpleNamespace(), guard.tripped, phase="decode"
        )
        assert err.status_code == 507
        assert err.detail["code"] == "insufficient_memory"
        assert err.detail["memory"]["phase"] == "decode"
        assert "during decode" in err.detail["message"]
        assert "The prefill stopped" not in err.detail["message"]


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
@pytest.mark.parametrize(
    "path,body",
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/completions", {"prompt": "hi"}),
        ("/v1/responses", {"input": "hi"}),
        ("/v1/messages", {"messages": [{"role": "user", "content": "hi"}]}),
    ],
)
def test_no_reply_may_be_stored_by_a_client(monkeypatch, path, body, stream):
    """#802: the Mac app's HTTP cache kept chats on disk after they were deleted."""
    monkeypatch.setattr(
        srv, "generate_mtpk", lambda _rt, _ids, **kw: _fake_decode_output([ord("O")], "O", "stop")
    )
    limit = {"max_output_tokens": 4} if path == "/v1/responses" else {"max_tokens": 4}
    with TestClient(srv.create_app(_make_state())) as client:
        with client.stream("POST", path, json={**body, **limit, "stream": stream}) as response:
            response.read()
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
