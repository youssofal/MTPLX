"""Working set between turns: an agent's next turn finds the buffers of the last one in MLX's
pool. The pool goes back to macOS when the model's thread is idle (tests/test_owner_idle_pool.py)
or a request finds the Mac short (tests/test_system_memory_guard.py), not after every answer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mtplx.server import openai


@pytest.fixture
def cleared(monkeypatch):
    calls: list[str] = []

    def fake_clear(_state, *, reason, lock_wait_s=0.0):
        calls.append(reason)
        return {"cleared": True, "reason": reason}

    monkeypatch.setattr(openai, "_clear_mlx_cache_after_request", fake_clear)
    return calls


@pytest.mark.parametrize(
    "observability, session_id",
    [
        ({"request_client_evidence": "opencode"}, "sess-1"),
        ({}, None),
        ({"request_client_evidence": "aime"}, None),
    ],
)
def test_no_answer_empties_the_pool_by_default_and_the_switch_does(
    monkeypatch, cleared, observability, session_id
):
    def end_of_answer():
        return openai._auto_clear_mlx_cache_after_completed_request(
            SimpleNamespace(), session_id=session_id, request_observability=observability
        )

    monkeypatch.delenv("MTPLX_CLEAR_CACHE_AFTER_REQUEST", raising=False)
    assert end_of_answer() is None and cleared == []
    monkeypatch.setenv("MTPLX_CLEAR_CACHE_AFTER_REQUEST", "always")
    assert end_of_answer() == {"cleared": True, "reason": "after_request_forced"}


def test_off_keeps_the_pool_and_aime_restricts_it(monkeypatch, cleared):
    monkeypatch.setenv("MTPLX_CLEAR_CACHE_AFTER_REQUEST", "off")
    assert (
        openai._auto_clear_mlx_cache_after_completed_request(
            SimpleNamespace(), session_id="s", request_observability={}
        )
        is None
    )
    monkeypatch.setenv("MTPLX_CLEAR_CACHE_AFTER_REQUEST", "aime")
    assert (
        openai._auto_clear_mlx_cache_after_completed_request(
            SimpleNamespace(),
            session_id="s",
            request_observability={"request_client_evidence": "opencode"},
        )
        is None
    )
    assert cleared == []
    openai._auto_clear_mlx_cache_after_completed_request(
        SimpleNamespace(), session_id="s", request_observability={"request_client_evidence": "aime"}
    )
    assert cleared == ["aime_configured"]


@pytest.mark.parametrize("switch, reported", [(None, None), ("always", "after_request_forced")])
def test_an_answer_leaves_the_pool_to_the_next_turn(monkeypatch, cleared, switch, reported):
    from test_server_openai import _fake_streaming_session_state

    monkeypatch.delenv("MTPLX_CLEAR_CACHE_AFTER_REQUEST", raising=False)
    if switch:
        monkeypatch.setenv("MTPLX_CLEAR_CACHE_AFTER_REQUEST", switch)
    state = _fake_streaming_session_state()
    state.draft_sampler = None
    state.requests_completed = 0

    def fake_generate_mtpk(*_args, **_kwargs):
        return SimpleNamespace(
            tokens=[ord("O")],
            text="O",
            stats=SimpleNamespace(
                to_dict=lambda: {
                    "prompt_eval_time_s": 0.0,
                    "generated_tokens": 1,
                    "elapsed_s": 0.01,
                    "tok_s": 100.0,
                }
            ),
            final_state=None,
        )

    monkeypatch.setattr(openai, "generate_mtpk", fake_generate_mtpk)
    out = openai._run_generation(
        state,
        [1, 2, 3],
        max_tokens=1,
        temperature=None,
        top_p=None,
        top_k=None,
        seed=None,
        generation_mode="mtp",
        depth=3,
        session_id="sess-agent",
        session_bank=state.sessions.bank,
        session_template_hash=state.template_hash,
        session_draft_head_identity=state.draft_head_identity,
        session_policy_fingerprint="policy",
        request_observability={"request_client_evidence": "opencode"},
    )

    assert cleared == ([reported] if reported else [])
    assert (out["stats"].get("mlx_cache_cleanup") or {}).get("reason") == reported
