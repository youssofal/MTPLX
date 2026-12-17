"""Regression tests for Lane B server/openai fixes:

1. Request shape hints forwarded to ``resolve_session_id`` (standalone and merged).
2. Post-canonicalization session re-binding (fixes the vision clone storm when a
   token seam precedes a screenshot, without breaking divergent-screenshot safety).
3. Ephemeral tiny Claude Code side requests skip banking & live RAM leases, while
   pooled ``claude_code_auxiliary`` slots keep prompt-prefix banking & live leases.
4. Proactive pre-prefill memory bank trim above 85% ``phys_footprint_bytes`` with
   healthy-RAM SSD write-out and restore-source protection.
5. Non-streaming ``/v1/messages`` and ``/v1/chat/completions`` stop-sequence
   completions log truthful cache, prefill, memory, and ``/v1/mtplx/prefill_history``
   telemetry instead of None / 0.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.engine_session import EngineSessionManager
from mtplx.server import openai as oa
from mtplx.server.openai import create_app, parse_args
from mtplx.session_bank import SessionBank
import mtplx.system_memory as sm
from mtplx.vision.splice import vision_bank_key_ids

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_memguard_admission import (  # noqa: E402
    FN_ROW,
    GIB,
    _flash_next_state,
    _install,
    _Machine,
    _manager,
    _put,
)
from test_server_openai import (  # noqa: E402
    FakeExecutor,
    _fake_state,
    _fake_streaming_session_state,
)
import test_vision_session_restore as vsr  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Request shape hints passed to resolve_session_id
# ---------------------------------------------------------------------------


def test_call_resolve_session_id_filters_hints_for_legacy_signature():
    seen: dict[str, object] = {}

    class _LegacySessions:
        def resolve_session_id(
            self,
            *,
            headers=None,
            metadata=None,
            user=None,
            chat_id=None,
            conversation_id=None,
            prompt_ids=None,
            diagnostic_out=None,
        ):
            seen["headers"] = headers
            seen["prompt_ids"] = prompt_ids
            return "legacy-sid", "header.x-mtplx-session-id"

    sid, src = oa._call_resolve_session_id(
        _LegacySessions(),
        headers={"x-mtplx-session-id": "legacy-sid"},
        metadata={},
        prompt_ids=[1, 2, 3],
        tools_active=True,
        stream=True,
        max_tokens=1024,
        thinking_enabled=True,
    )
    assert (sid, src) == ("legacy-sid", "header.x-mtplx-session-id")
    assert seen["prompt_ids"] == [1, 2, 3]

    # Unknown non-hint keywords still fail loudly instead of disappearing.
    with pytest.raises(TypeError):
        oa._call_resolve_session_id(
            _LegacySessions(),
            headers={},
            bogus_core_kwarg=123,
        )


def test_call_resolve_session_id_forwards_all_hints_when_accepted():
    captured: list[dict[str, object]] = []

    class _HintAwareSessions:
        def resolve_session_id(
            self,
            *,
            headers=None,
            metadata=None,
            user=None,
            chat_id=None,
            conversation_id=None,
            prompt_ids=None,
            diagnostic_out=None,
            tools_active=None,
            stream=None,
            max_tokens=None,
            thinking_enabled=None,
        ):
            captured.append(
                {
                    "tools_active": tools_active,
                    "stream": stream,
                    "max_tokens": max_tokens,
                    "thinking_enabled": thinking_enabled,
                }
            )
            return "hint-sid", "header.x-claude-code-session-id"

    sid, src = oa._call_resolve_session_id(
        _HintAwareSessions(),
        headers={},
        prompt_ids=[10, 20],
        tools_active=True,
        stream=False,
        max_tokens=256,
        thinking_enabled=False,
    )
    assert (sid, src) == ("hint-sid", "header.x-claude-code-session-id")
    assert captured == [
        {
            "tools_active": True,
            "stream": False,
            "max_tokens": 256,
            "thinking_enabled": False,
        }
    ]


def test_messages_and_chat_endpoints_pass_shape_hints_to_resolve_session_id(
    monkeypatch,
):
    state = _fake_streaming_session_state()
    state.context_window = 131_072
    observed_calls: list[dict[str, object]] = []

    def _spy_resolve(
        *,
        headers=None,
        metadata=None,
        user=None,
        chat_id=None,
        conversation_id=None,
        prompt_ids=None,
        diagnostic_out=None,
        tools_active=None,
        stream=None,
        max_tokens=None,
        thinking_enabled=None,
    ):
        observed_calls.append(
            {
                "tools_active": tools_active,
                "stream": stream,
                "max_tokens": max_tokens,
                "thinking_enabled": thinking_enabled,
            }
        )
        return "sess-hints", "header.x-mtplx-session-id"

    monkeypatch.setattr(state.sessions, "resolve_session_id", _spy_resolve)
    monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: [1, 2, 3, 4])
    monkeypatch.setattr(
        oa,
        "_run_generation",
        lambda _state, _ids, **kw: {
            "text": "ok",
            "tokens": [10],
            "stats": {
                "generation_mode": kw["generation_mode"],
                "mtp_depth": kw["depth"],
                "completion_tokens": 1,
            },
            "prompt_tokens": 4,
            "completion_tokens": 1,
            "finish_reason": "stop",
        },
    )

    client = TestClient(create_app(state))
    # 1. Non-streaming toolless /v1/messages call with thinking disabled
    resp1 = client.post(
        "/v1/messages",
        headers={"x-mtplx-session-id": "sess-hints"},
        json={
            "model": "test-model",
            "max_tokens": 64,
            "stream": False,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "classify this"}],
        },
    )
    assert resp1.status_code == 200, resp1.text
    assert observed_calls[-1] == {
        "tools_active": False,
        "stream": False,
        "max_tokens": 64,
        "thinking_enabled": False,
    }

    # 2. Streaming tool-bearing /v1/messages call with thinking enabled
    resp2 = client.post(
        "/v1/messages",
        headers={"x-mtplx-session-id": "sess-hints"},
        json={
            "model": "test-model",
            "max_tokens": 512,
            "stream": True,
            "thinking": {"type": "enabled", "budget_tokens": 256},
            "tools": [
                {
                    "name": "read_file",
                    "description": "read a file",
                    "input_schema": {"type": "object", "properties": {}},
                }
            ],
            "messages": [{"role": "user", "content": "open file"}],
        },
    )
    assert resp2.status_code == 200, resp2.text
    assert observed_calls[-1] == {
        "tools_active": True,
        "stream": True,
        "max_tokens": 512,
        "thinking_enabled": True,
    }

    # 3. /v1/chat/completions non-streaming with tools
    resp3 = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-session-id": "sess-hints"},
        json={
            "model": "test-model",
            "max_tokens": 128,
            "stream": False,
            "enable_thinking": False,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "bash",
                        "description": "run command",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "messages": [{"role": "user", "content": "run ls"}],
        },
    )
    assert resp3.status_code == 200, resp3.text
    assert observed_calls[-1] == {
        "tools_active": True,
        "stream": False,
        "max_tokens": 128,
        "thinking_enabled": False,
    }


# ---------------------------------------------------------------------------
# 2. Post-canonicalization session re-binding (vision clone-storm fix)
# ---------------------------------------------------------------------------


IMAGE_B_OTHER_PIXELS = b"second screenxhot"  # exact same length/pad count as vsr.IMAGE_B


def _vision_rebind_harness(monkeypatch):
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "1")
    monkeypatch.delenv("MTPLX_VISION_SESSION_RESTORE", raising=False)
    state = _fake_streaming_session_state()
    engine = vsr._Engine()
    state.runtime.tokenizer = vsr.SeamTokenizer()
    state.runtime.model_path = engine.runtime.model_path
    state.context_window = 131_072
    state.sessions = EngineSessionManager(
        bank=SessionBank(
            max_entries=32, max_bytes=1 << 30, per_session_max_bytes=1 << 30
        )
    )
    state.generation_executor = ThreadPoolExecutor(max_workers=1)
    state.postcommit_executor = FakeExecutor()
    state.args.enable_thinking = False
    state._vision_spec_cache = SimpleNamespace(image_token_id=vsr.PAD)
    recorded_session_ids: list[str | None] = []
    real_call = engine.__call__

    def _recording_engine(st, prompt_ids, **kwargs):
        recorded_session_ids.append(kwargs.get("session_id"))
        return real_call(st, prompt_ids, **kwargs)

    monkeypatch.setattr(oa, "_run_generation", _recording_engine)
    monkeypatch.setattr(oa, "_materialize_vision_splice", vsr._fake_materialize)
    monkeypatch.setattr(
        oa,
        "_store_generation_final_history_snapshot",
        lambda *_a, **_k: {"stored": False, "mode": "unsafe", "reason": "test"},
    )
    monkeypatch.setattr(
        oa,
        "_schedule_idle_postcommit_snapshot",
        lambda *_a, **_k: {"stored": False, "mode": "async_pending"},
    )
    return state, engine, recorded_session_ids


def _build_two_screenshot_history_with_pre_screenshot2_seam(harness_client, engine, state):
    """Build the exact live topology:
    Turn 1 (Screenshot #1 + clean finished assistant turn) ->
    Turn 2 (assistant reply containing MERGED_AB seam) ->
    Turn 3 (Screenshot #2 + reply).
    Stored under an anonymous owner session (as happened after session detach).
    """
    tok = vsr.SeamTokenizer()
    long_user = "describe " + ("the quick brown fox jumps over the lazy dog. " * 25).rstrip()
    m1 = vsr._image_message(long_user + " ", vsr.IMAGE_A)
    clean_a1_tokens = tok.encode("saw screenshot one clearly.")
    m2_text = {"role": "user", "content": "now write the patch."}
    seam_a2_tokens = [vsr.MERGED_AB] + tok.encode(
        " " + ("applied the patch cleanly. " * 10).rstrip()
    )

    def _send(messages, reply_tokens, headers=None):
        reply = [*reply_tokens, vsr.IM_END]
        engine.replies.append(reply)
        resp = harness_client.post(
            "/v1/chat/completions",
            headers=headers or {},
            json={
                "messages": messages,
                "max_tokens": 64,
                "enable_thinking": False,
            },
        )
        assert resp.status_code == 200, resp.text
        call = engine.calls[-1]
        call["reply"] = reply
        echoed = {
            "role": "assistant",
            "content": resp.json()["choices"][0]["message"]["content"],
        }
        return echoed, call

    # Turn 1 (anonymous): Screenshot #1 + clean answer -> creates anon owner.
    a1, _call1 = _send([m1], clean_a1_tokens)
    owner_sid = next(iter(state.sessions._sessions.keys()))
    # Turn 2: seam answer containing MERGED_AB (before Screenshot #2).
    a2, _call2 = _send(
        [m1, a1, m2_text],
        seam_a2_tokens,
        headers={"x-mtplx-session-id": owner_sid},
    )
    # Turn 3: Screenshot #2 AFTER the seam!
    m3 = vsr._image_message("now look at screenshot two: ", vsr.IMAGE_B)
    a3, call3 = _send(
        [m1, a1, m2_text, a2, m3],
        vsr.SECOND_ANSWER,
        headers={"x-mtplx-session-id": owner_sid},
    )
    history = [m1, a1, m2_text, a2, m3, a3]
    frontier_len = len(call3["prompt_ids"]) + len(call3["reply"])
    return owner_sid, history, frontier_len, _send


def test_post_canon_rebind_recovers_vision_owner_after_splice_before_screenshot2(
    monkeypatch,
):
    """Exact reproduction of the 13x 7.08 GB/turn clone storm:
    raw_keyed diverges at MERGED_AB BEFORE Screenshot #2, tripping
    unmatched_image_history before canonicalization; after splice repairs the
    seam past Screenshot #2, post-canon rebind recovers owner_sid so restore
    reuses owner_sid's lease instead of minting a new anon-* session."""
    state, engine, recorded_sids = _vision_rebind_harness(monkeypatch)
    with TestClient(create_app(state)) as client:
        owner_sid, history, frontier_len, send = (
            _build_two_screenshot_history_with_pre_screenshot2_seam(
                client, engine, state
            )
        )
        # Verify the pre-canonicalization precondition: raw_keyed diverges
        # before Screenshot #2, so raw _vision_bank_session_id returns None!
        next_messages = [*history, {"role": "user", "content": "fix the hud layout."}]
        prepared_msgs, prepared_imgs = oa._prepare_chat_image_parts(
            state, [oa.ChatMessage.model_validate(m) for m in next_messages]
        )
        raw_text_ids = oa._encode_messages(
            state.runtime.tokenizer,
            prepared_msgs,
            enable_thinking=False,
        )
        raw_expanded, raw_splice = vsr._fake_materialize(
            state, prepared_imgs, raw_text_ids
        )
        raw_keyed = vision_bank_key_ids(raw_expanded, raw_splice)
        assert (
            oa._vision_bank_session_id(
                state.sessions.bank,
                raw_expanded,
                raw_splice,
                keys=raw_keyed,
                sessions=state.sessions,
            )
            is None
        ), "precondition: raw unspliced prompt must trip unmatched_image_history"

        # Turn 4 (anonymous, no session header): must splice AND rebind to owner_sid!
        _a4, call4 = send(next_messages, vsr.SHORT_ANSWER, headers={})
        assert recorded_sids[-1] == owner_sid
        assert call4["observability"]["request_session_source"] == "vision_bank_prefix"
        assert call4["observability"]["request_vision_session_restore"]["canonicalized"] is True
        assert call4["observability"]["request_vision_session_restore"]["refused"] is None
        assert call4["cached_tokens"] == frontier_len
        assert call4["logits"] == vsr._cold_logits(
            call4["prompt_ids"], [vsr.IMAGE_A, vsr.IMAGE_B]
        )
        # No leaked extra anon-* session created for Turn 4.
        assert list(state.sessions._sessions.keys()) == [owner_sid]
    state.generation_executor.shutdown(wait=False)


def test_post_canon_rebind_never_rebinds_on_real_divergent_screenshot(monkeypatch):
    """Safety invariant: if Screenshot #2 actually changed pixels, splice must
    NOT cross it and post-canon rebind must NOT rebind to owner_sid."""
    state, engine, recorded_sids = _vision_rebind_harness(monkeypatch)
    with TestClient(create_app(state)) as client:
        owner_sid, history, _frontier_len, send = (
            _build_two_screenshot_history_with_pre_screenshot2_seam(
                client, engine, state
            )
        )
        owner_frontier_before = state.sessions.peek(owner_sid).committed_token_ids
        diverged = [dict(m) for m in history]
        diverged[4] = vsr._image_message(
            "now look at screenshot two: ", IMAGE_B_OTHER_PIXELS
        )
        diverged.append({"role": "user", "content": "describe the change."})

        _a4, call4 = send(diverged, vsr.SHORT_ANSWER, headers={})
        assert recorded_sids[-1] != owner_sid
        assert str(recorded_sids[-1]).startswith("anon-")
        assert call4["observability"]["request_session_source"] == "new"
        # Owner's committed stream must be untouched.
        assert state.sessions.peek(owner_sid).committed_token_ids == owner_frontier_before
        # Logits must match cold prefill for the NEW pixels, never the old ones.
        assert call4["logits"] == vsr._cold_logits(
            call4["prompt_ids"], [vsr.IMAGE_A, IMAGE_B_OTHER_PIXELS]
        )
        assert call4["logits"] != vsr._cold_logits(
            call4["prompt_ids"], [vsr.IMAGE_A, vsr.IMAGE_B]
        )
    state.generation_executor.shutdown(wait=False)


def test_post_canon_rebind_falls_back_to_registry_when_bank_entry_evicted(monkeypatch):
    """Even if owner_sid's bank entry past Screenshot #2 was evicted while its
    committed stream remains in state.sessions (or another bank entry shares
    the stream), canonicalization + resolve_session_id(prompt_ids=canon_keyed)
    still rebinds cleanly to owner_sid."""
    state, engine, recorded_sids = _vision_rebind_harness(monkeypatch)
    with TestClient(create_app(state)) as client:
        owner_sid, history, _frontier_len, send = (
            _build_two_screenshot_history_with_pre_screenshot2_seam(
                client, engine, state
            )
        )
        # Keep the stream in the bank under a different donor session so
        # _vision_bank_session_id returns None when mocked/evicted for owner,
        # OR simply force _vision_bank_session_id -> None to exercise the
        # resolve_session_id(prompt_ids=canon_keyed) fallback branch directly.
        monkeypatch.setattr(oa, "_vision_bank_session_id", lambda *_a, **_k: None)

        next_messages = [*history, {"role": "user", "content": "continue please."}]
        _a3, call3 = send(next_messages, vsr.SHORT_ANSWER, headers={})
        assert recorded_sids[-1] == owner_sid
        assert call3["observability"]["request_session_source"] in {
            "longest_prefix",
            "common_prefix_reuse",
        }
    state.generation_executor.shutdown(wait=False)


def test_post_canon_rebind_does_not_override_explicit_named_session(monkeypatch):
    """Explicit client-named sessions (x-mtplx-session-id) are never hijacked
    onto another owner by post-canonicalization re-binding."""
    state, engine, recorded_sids = _vision_rebind_harness(monkeypatch)
    with TestClient(create_app(state)) as client:
        owner_sid, history, _frontier_len, send = (
            _build_two_screenshot_history_with_pre_screenshot2_seam(
                client, engine, state
            )
        )
        next_messages = [*history, {"role": "user", "content": "named fork turn."}]
        _a4, call4 = send(
            next_messages,
            vsr.SHORT_ANSWER,
            headers={"x-mtplx-session-id": "explicit-user-session"},
        )
        assert recorded_sids[-1] == "explicit-user-session"
        assert recorded_sids[-1] != owner_sid
        assert call4["observability"]["request_session_source"] == "header.x-mtplx-session-id"
    state.generation_executor.shutdown(wait=False)


# ---------------------------------------------------------------------------
# 3. Skip banking ephemeral tiny Claude Code side requests
# ---------------------------------------------------------------------------


def test_ephemeral_claude_code_side_request_skips_prompt_commit_and_live_ref(
    monkeypatch,
):
    state = _fake_streaming_session_state()
    state.context_window = 131_072
    # Enable SSD cold tier so _commit_prompt_prefix_for_request would normally
    # return True for >= 512 tokens.
    state.session_bank_cold_tier = SimpleNamespace(enabled=True, min_prefix_tokens=512)
    monkeypatch.setattr(oa, "one_copy_store", lambda _rt: True)

    def _ephemeral_resolve(*, diagnostic_out=None, **_kwargs):
        if diagnostic_out is not None:
            diagnostic_out.clear()
            diagnostic_out["claude_code_side_request"] = {
                "named_session_id": "cc-main",
                "reason": "prompt_does_not_share_the_conversation_prefix",
                "ephemeral": True,
            }
        return "anon-ephemeral1", "new"

    monkeypatch.setattr(state.sessions, "resolve_session_id", _ephemeral_resolve)
    monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: list(range(1024)))
    gen_kwargs: list[dict[str, object]] = []

    def _fake_gen(_state, _prompt_ids, **kw):
        gen_kwargs.append(dict(kw))
        return {
            "text": "Short Title",
            "tokens": [10, 11],
            "stats": {
                "generation_mode": kw["generation_mode"],
                "mtp_depth": kw["depth"],
                "completion_tokens": 2,
            },
            "prompt_tokens": 1024,
            "completion_tokens": 2,
            "finish_reason": "stop",
        }

    monkeypatch.setattr(oa, "_run_generation", _fake_gen)
    client = TestClient(create_app(state))
    resp = client.post(
        "/v1/messages",
        headers={"x-claude-code-session-id": "cc-main"},
        json={
            "model": "test-model",
            "max_tokens": 64,
            "stream": False,
            "messages": [{"role": "user", "content": "Generate a 3-word title"}],
        },
    )
    assert resp.status_code == 200, resp.text
    assert len(gen_kwargs) == 1
    kw = gen_kwargs[0]
    assert kw["commit_prompt_prefix_to_bank"] is False
    assert kw["commit_final_state_to_bank"] is False
    assert kw["session_keep_live_ref"] is False
    obs = kw["request_observability"]
    assert obs["request_commit_prompt_prefix"] is False
    assert obs["request_session_keep_live_ref"] is False
    assert obs["request_session_keep_live_ref_reason"] == "claude_code_ephemeral_side_request"


def test_pooled_claude_code_auxiliary_keeps_prompt_commit_and_live_ref(monkeypatch):
    state = _fake_streaming_session_state()
    state.context_window = 131_072
    state.session_bank_cold_tier = None
    monkeypatch.setattr(oa, "one_copy_store", lambda _rt: False)

    def _aux_resolve(*, diagnostic_out=None, **_kwargs):
        if diagnostic_out is not None:
            diagnostic_out.clear()
            diagnostic_out["claude_code_side_request"] = {
                "named_session_id": "cc-main",
                "reason": "request_class_auxiliary",
                "ephemeral": False,
                "pooled_auxiliary": True,
            }
        return "cc-main::aux", "claude_code_auxiliary"

    monkeypatch.setattr(state.sessions, "resolve_session_id", _aux_resolve)
    monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: list(range(8192)))
    gen_kwargs: list[dict[str, object]] = []

    def _fake_gen(_state, _prompt_ids, **kw):
        gen_kwargs.append(dict(kw))
        return {
            "text": "allow",
            "tokens": [12],
            "stats": {
                "generation_mode": kw["generation_mode"],
                "mtp_depth": kw["depth"],
                "completion_tokens": 1,
            },
            "prompt_tokens": 8192,
            "completion_tokens": 1,
            "finish_reason": "stop",
        }

    monkeypatch.setattr(oa, "_run_generation", _fake_gen)
    client = TestClient(create_app(state))
    resp = client.post(
        "/v1/messages",
        headers={"x-claude-code-session-id": "cc-main"},
        json={
            "model": "test-model",
            "max_tokens": 32,
            "stream": False,
            "messages": [{"role": "user", "content": "safety check payload"}],
        },
    )
    assert resp.status_code == 200, resp.text
    kw = gen_kwargs[0]
    assert kw["session_id"] == "cc-main::aux"
    assert kw["commit_prompt_prefix_to_bank"] is True
    assert kw["commit_final_state_to_bank"] is True
    assert kw["session_keep_live_ref"] is True
    obs = kw["request_observability"]
    assert obs["request_commit_prompt_prefix"] is True
    assert obs["request_session_keep_live_ref"] is True


# ---------------------------------------------------------------------------
# 4. Proactive pre-prefill memory bank trim at 85% phys_footprint_bytes
# ---------------------------------------------------------------------------


def _healthy_system_memory() -> sm.SystemMemory:
    # 128 GB Mac with 24 GiB available / 12 GiB free (well above shed floor).
    return sm.SystemMemory(
        available_bytes=24 * GIB,
        total_bytes=128 * GIB,
        level_percent=25,
        free_bytes=12 * GIB,
        file_backed_bytes=12 * GIB,
        wired_bytes=84 * GIB,
        compressor_bytes=2 * GIB,
        swap_used_bytes=0,
        monotonic_s=0.0,
    )


def test_proactive_bank_trim_fires_above_85pct_with_write_out_and_protects_sources(
    monkeypatch,
):
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL_LAYOUT", "auto")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.delenv("MTPLX_PROACTIVE_BANK_TRIM_FRACTION", raising=False)
    monkeypatch.delenv("MTPLX_RELEASE_WRITE_OUT_BEFORE_RELEASE", raising=False)
    monkeypatch.setattr(sm, "_reader", _healthy_system_memory)
    monkeypatch.setattr(oa, "_record_guard_event", lambda _s, _p: None)

    manager = _manager()
    # 1) Stale idle anon session (6 GiB) - evictable target
    stale = _put(
        manager.bank,
        range(500_000, 500_000 + 200_000),
        session_id="anon-stale",
        row_bytes=FN_ROW,
        live_cache=True,
    )
    # 2) Cross-session donor matching the incoming prompt (protected by probe_ids!)
    prompt = list(range(5_000))
    donor = _put(
        manager.bank,
        prompt[:4_000],
        session_id="donor-session",
        row_bytes=FN_ROW,
        live_cache=True,
    )
    # 3) Incoming session's own entry (protected by keep_session_ids!)
    own = _put(
        manager.bank,
        range(900_000, 904_000),
        session_id="main-session",
        row_bytes=FN_ROW,
        live_cache=True,
    )

    # 90 GiB limit -> 85% = 76.5 GiB, 97% = 87.3 GiB.
    # Put active + cache + host = ~82 GiB (> 76.5 GiB, safely below 87.3 GiB).
    bank_gib = manager.bank.total_nbytes / GIB
    machine = _Machine(
        manager.bank,
        base_gib=75.0 - bank_gib,
        cache_gib=1.0,
        host_gib=6.0,
    )
    _install(monkeypatch, machine)

    release_calls: list[dict[str, object]] = []
    real_release = manager.release_idle_sessions

    def _spy_release(*args, **kwargs):
        release_calls.append({"args": args, "kwargs": dict(kwargs)})
        return real_release(*args, **kwargs)

    monkeypatch.setattr(manager, "release_idle_sessions", _spy_release)

    state = _flash_next_state(manager, limit_gib=90)
    receipt = oa._prefill_admission_shed(
        state,
        prompt_ids=prompt,
        session_bank=manager.bank,
        session_id="main-session",
    )

    assert receipt is not None
    assert receipt["action"] == "prefill_proactive_bank_trim"
    assert receipt["reason"] == "prefill_proactive_bank_trim"
    assert "proactive_bank_trim" in receipt["reclamation_steps"]
    assert receipt.get("refused") is not True
    trim = receipt["proactive_bank_trim"]
    assert trim["write_out_before_release"] is True
    assert trim["phys_footprint_bytes_before"] > int(90 * GIB * 0.85)
    assert trim["phys_footprint_bytes_after"] < trim["phys_footprint_bytes_before"]
    assert release_calls and release_calls[0]["kwargs"]["write_out_before_release"] is True
    assert release_calls[0]["kwargs"]["reason"] == "prefill_proactive_bank_trim"
    # Stale idle session evicted and MLX pool cleared; donor + own protected!
    assert stale.token_ids not in manager.bank._entries
    assert donor.token_ids in manager.bank._entries
    assert own.token_ids in manager.bank._entries
    assert machine.cache == 0


def test_proactive_bank_trim_inert_below_85pct_zero_overhead(monkeypatch):
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.delenv("MTPLX_PROACTIVE_BANK_TRIM_FRACTION", raising=False)
    monkeypatch.setattr(sm, "_reader", _healthy_system_memory)
    monkeypatch.setattr(oa, "_record_guard_event", lambda _s, _p: None)

    manager = _manager()
    stale = _put(
        manager.bank,
        range(500_000, 500_000 + 100_000),
        session_id="anon-stale",
        row_bytes=FN_ROW,
        live_cache=True,
    )
    bank_gib = manager.bank.total_nbytes / GIB
    # Footprint = 70 GiB < 76.5 GiB (85% of 90 GiB) -> zero overhead, no trim!
    machine = _Machine(
        manager.bank,
        base_gib=64.0 - bank_gib,
        cache_gib=1.0,
        host_gib=5.0,
    )
    _install(monkeypatch, machine)

    called = []
    monkeypatch.setattr(
        manager, "release_idle_sessions", lambda *a, **k: called.append((a, k))
    )

    state = _flash_next_state(manager, limit_gib=90)
    receipt = oa._prefill_admission_shed(
        state,
        prompt_ids=list(range(2_000)),
        session_bank=manager.bank,
        session_id="main-session",
    )
    assert receipt is None
    assert called == []
    assert stale.token_ids in manager.bank._entries
    assert machine.cache == 1 * GIB


def test_proactive_bank_trim_fires_on_warm_turn_branch_and_honors_env_override(
    monkeypatch,
):
    """Warm turn whose cold worst-case crosses 97% (entering plan_restore)
    but whose warm prefix fits under 97% (chosen == widths[0]) still triggers
    proactive bank trim above MTPLX_PROACTIVE_BANK_TRIM_FRACTION."""
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL_LAYOUT", "auto")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.setenv("MTPLX_PROACTIVE_BANK_TRIM_FRACTION", "0.80")
    monkeypatch.delenv("MTPLX_RELEASE_WRITE_OUT_BEFORE_RELEASE", raising=False)
    monkeypatch.setattr(sm, "_reader", _healthy_system_memory)
    monkeypatch.setattr(oa, "_record_guard_event", lambda _s, _p: None)

    manager = _manager()
    # Warm prefix for the incoming 100K conversation (exact match)
    warm_prefix = tuple(range(99_000))
    own = _put(
        manager.bank,
        warm_prefix,
        session_id="main-warm",
        row_bytes=FN_ROW,
        live_cache=False,
    )
    own.cache_ref = []
    own.lazy_kv = False
    # Stale idle session to trim proactively
    stale = _put(
        manager.bank,
        range(600_000, 600_000 + 150_000),
        session_id="anon-old-classifier",
        row_bytes=FN_ROW,
        live_cache=True,
    )
    bank_gib = manager.bank.total_nbytes / GIB
    # Limit = 90 GiB -> 80% = 72 GiB, 97% = 87.3 GiB.
    # Engine at 81 GiB: cold 100K prompt growth (>6 GiB) crosses 87.3 GiB so
    # cheap worst-case fails and plan_restore runs; warm 1K suffix fits cleanly
    # under 87.3 GiB (chosen == widths[0]), where proactive trim must still fire!
    machine = _Machine(
        manager.bank,
        base_gib=81.0 - bank_gib,
        cache_gib=0.5,
        host_gib=4.0,
    )
    _install(monkeypatch, machine)

    state = _flash_next_state(manager, limit_gib=90)
    prompt = list(warm_prefix) + list(range(2_000_000, 2_001_000))
    receipt = oa._prefill_admission_shed(
        state,
        prompt_ids=prompt,
        session_bank=manager.bank,
        session_id="main-warm",
        restore_mode="reference",
    )
    assert receipt is not None
    assert receipt["action"] == "prefill_proactive_bank_trim"
    assert receipt["reason"] == "prefill_proactive_bank_trim"
    assert "proactive_bank_trim" in receipt["reclamation_steps"]
    assert receipt["proactive_bank_trim"]["proactive_trim_fraction"] == pytest.approx(0.80)
    assert receipt["proactive_bank_trim"]["write_out_before_release"] is True
    assert stale.token_ids not in manager.bank._entries
    assert own.token_ids in manager.bank._entries
    assert machine.cache == 0


# ---------------------------------------------------------------------------
# 5. Non-streaming /v1/messages & /v1/chat/completions stop-sequence telemetry
# ---------------------------------------------------------------------------


def test_nonstream_messages_stop_sequence_logs_real_prefill_cache_and_memory(
    tmp_path, monkeypatch
):
    log_path = tmp_path / "request-log-nonstream.jsonl"
    state = _fake_streaming_session_state()
    state.context_window = 131_072
    state.args = parse_args(
        ["--warmup-tokens", "0", "--request-log-jsonl", str(log_path)]
    )
    # Character tokenizer so stop sequence "</verdict>" matches incrementally.
    state.runtime.tokenizer = SimpleNamespace(
        decode=lambda ids, **_k: "".join(chr(int(t)) for t in ids),
        encode=lambda text, **_k: [ord(ch) for ch in str(text)],
    )
    monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: list(range(64_000)))
    monkeypatch.setattr(
        oa,
        "_mlx_allocator_public_stats",
        lambda: {
            "active_memory_bytes": 55_000_000_000,
            "peak_memory_bytes": 58_000_000_000,
            "cache_memory_bytes": 1_200_000_000,
        },
    )

    def _gen_with_stop(_state, _prompt_ids, **kw):
        prefill_cb = kw.get("prefill_callback")
        token_cb = kw.get("token_callback")
        assert prefill_cb is not None
        prefill_cb(
            {
                "phase": "completed",
                "tokens_total": 64_000,
                "cached_tokens": 60_000,
                "new_prefill_tokens": 4_000,
                "elapsed_s": 2.05,
                "prompt_eval_time_s": 2.0,
                "prefill_tok_s": 2000.0,
                "prefill_compute_tok_s": 2000.0,
                "prefill_wall_tok_s": 1951.2,
                "cache_hit": True,
                "cache_source": "ram",
            }
        )
        # Emit "<verdict>allow</verdict>" one token at a time; monitor raises
        # _StopSequenceHit as soon as "</verdict>" completes!
        for ch in "<verdict>allow</verdict>trailing":
            token_cb([ord(ch)])
        raise AssertionError("stop monitor should have raised _StopSequenceHit")

    monkeypatch.setattr(oa, "_run_generation", _gen_with_stop)
    client = TestClient(create_app(state))
    resp = client.post(
        "/v1/messages",
        headers={"x-mtplx-session-id": "cc-main::aux"},
        json={
            "model": "test-model",
            "max_tokens": 32,
            "stream": False,
            "thinking": {"type": "disabled"},
            "stop_sequences": ["</verdict>"],
            "messages": [{"role": "user", "content": "classify tool call"}],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["content"][0]["text"] == "<verdict>allow"
    assert body["usage"]["cache_read_input_tokens"] == 60_000

    # Verify durable request-log JSONL carries real cache, prefill, and RAM stats!
    rows = [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    row = rows[0]
    assert row["mode"] == "nonstream"
    assert row["stop_sequence_hit"] is True
    assert row["session_cache_hit"] is True
    assert row["cached_tokens"] == 60_000
    assert row["new_prefill_tokens"] == 4_000
    assert row["cache_source"] == "ram"
    assert row["prompt_eval_time_s"] == pytest.approx(2.0)
    assert row["prefill_tok_s"] == pytest.approx(2000.0)
    assert row["active_memory_bytes"] == 55_000_000_000
    assert row["peak_memory_bytes"] == 58_000_000_000
    assert row["context_len"] == 64_000 + row["completion_tokens"]

    # Verify /v1/mtplx/prefill_history is populated with non-zero real numbers!
    hist_resp = client.get("/v1/mtplx/prefill_history")
    assert hist_resp.status_code == 200
    history = hist_resp.json()["history"]
    assert len(history) == 1
    pf = history[0]
    assert pf["prompt_tokens"] == 64_000
    assert pf["cached_tokens"] == 60_000
    assert pf["new_prefill_tokens"] == 4_000
    assert pf["prompt_eval_time_s"] == pytest.approx(2.0)
    assert pf["prefill_tok_s"] == pytest.approx(2000.0)
    assert pf["session_cache_hit"] is True
    assert pf["context_len"] == 64_000 + row["completion_tokens"]


def test_nonstream_chat_stop_sequence_cold_prefill_uses_elapsed_fallback(
    tmp_path, monkeypatch
):
    """Cold prefill payload with elapsed_s only (V3 scheduler shape) also
    populates request-log and /v1/mtplx/prefill_history accurately."""
    log_path = tmp_path / "request-log-cold.jsonl"
    state = _fake_streaming_session_state()
    state.context_window = 131_072
    state.args = parse_args(
        ["--warmup-tokens", "0", "--request-log-jsonl", str(log_path)]
    )
    state.runtime.tokenizer = SimpleNamespace(
        decode=lambda ids, **_k: "".join(chr(int(t)) for t in ids),
        encode=lambda text, **_k: [ord(ch) for ch in str(text)],
    )
    monkeypatch.setattr(oa, "_encode_messages", lambda *_a, **_k: list(range(5_000)))
    monkeypatch.setattr(
        oa,
        "_mlx_allocator_public_stats",
        lambda: {"active_memory_bytes": 42_000_000_000, "peak_memory_bytes": 44_000_000_000},
    )

    def _gen_cold_stop(_state, _prompt_ids, **kw):
        kw["prefill_callback"](
            {
                "phase": "completed",
                "tokens_total": 5_000,
                "cached_tokens": 0,
                "new_prefill_tokens": 5_000,
                "elapsed_s": 2.5,
                "cache_hit": False,
                "cache_source": "none",
            }
        )
        for ch in "denySTOPextra":
            kw["token_callback"]([ord(ch)])
        raise AssertionError("stop monitor should have raised _StopSequenceHit")

    monkeypatch.setattr(oa, "_run_generation", _gen_cold_stop)
    client = TestClient(create_app(state))
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "max_tokens": 32,
            "stream": False,
            "enable_thinking": False,
            "stop": ["STOP"],
            "messages": [{"role": "user", "content": "check"}],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["choices"][0]["message"]["content"] == "deny"

    row = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert row["mode"] == "nonstream"
    assert row["cached_tokens"] == 0
    assert row["new_prefill_tokens"] == 5_000
    assert row["cache_source"] == "none"
    assert row["prompt_eval_time_s"] == pytest.approx(2.5)
    assert row["prefill_tok_s"] == pytest.approx(2000.0)
    assert row["active_memory_bytes"] == 42_000_000_000

    pf = client.get("/v1/mtplx/prefill_history").json()["history"][-1]
    assert pf["cached_tokens"] == 0
    assert pf["new_prefill_tokens"] == 5_000
    assert pf["prompt_eval_time_s"] == pytest.approx(2.5)
    assert pf["prefill_tok_s"] == pytest.approx(2000.0)
    assert pf["context_len"] > 5_000
