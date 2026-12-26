"""A client's agents that start or come back in the same moment: who counts as an agent, from the request to the scheduler."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mtplx.batching.v3_scheduler import V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig
from mtplx.engine_session import EngineSessionManager
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank
from test_flight_recorder import _fake_state, _make_fake_v3_adapter
from test_server_openai import CaptureTokenizer


@pytest.fixture
def sent(monkeypatch):
    """What the scheduler gets for a request with these headers, through the real routes."""

    state = _fake_state()
    state.args.stats_footer = False
    state.runtime.tokenizer = CaptureTokenizer()
    state.runtime.tokenizer.decode = lambda ids, **_: "words"
    state.v3_scheduler = _make_fake_v3_adapter()
    specs, submit = [], state.v3_scheduler.submit_request
    monkeypatch.setattr(state.v3_scheduler, "submit_request", lambda spec: (specs.append(spec), submit(spec))[1], raising=False)
    monkeypatch.setattr(server, "_use_v3_scheduler_adapter", lambda _state, _kwargs: True)
    monkeypatch.setattr(server._POWER_TELEMETRY_CACHE, "snapshot", lambda *, trigger=True: {})
    client = TestClient(server.create_app(state))

    def post(path: str, headers: dict[str, str]):
        body = {"model": state.model_id, "stream": True, "max_tokens": 64, "messages": [{"role": "user", "content": "hi"}]}
        assert client.post(path, headers={"x-mtplx-cache-mode": "bypass", **headers}, json=body).status_code == 200
        return specs[-1]

    return post


@pytest.mark.parametrize(
    "path, headers, chat",
    [
        ("/v1/messages", {"x-claude-code-session-id": "s1", "x-claude-code-agent-id": "a1"}, "s1"),
        ("/v1/chat/completions", {"x-session-affinity": "s2", "x-parent-session-id": "s1"}, "s1"),
        ("/v1/chat/completions", {"x-openai-subagent": "collab_spawn"}, "?"),
        # The summary OpenCode writes beside its agent: the agent's next prompt is read first.
        ("/v1/chat/completions", {"x-opencode-session-id": "s1", "x-mtplx-request-kind": "compaction"}, "?"),
    ],
)
def test_the_scheduler_knows_a_clients_agent_and_whose_it_is(sent, path, headers, chat):
    assert sent(path, headers).agent == chat


@pytest.mark.parametrize(
    "path, headers",
    [
        ("/v1/messages", {"x-claude-code-session-id": "s1"}),
        ("/v1/chat/completions", {"x-session-affinity": "s2", "x-parent-session-id": ""}),
        ("/v1/chat/completions", {}),
        ("/v1/chat/completions", {"x-opencode-session-id": "s1", "x-mtplx-request-kind": "primary"}),
    ],
)
def test_a_chat_somebody_watches_is_no_agent(sent, path, headers):
    assert not sent(path, headers).agent


@pytest.mark.parametrize(
    "chat, agent",
    [
        ({"x-claude-code-session-id": "s1"}, {"x-claude-code-session-id": "s1", "x-claude-code-agent-id": "a1"}),
        (
            {"x-mtplx-client": "opencode", "x-session-affinity": "ses_1", "x-mtplx-session-id": "ses_1"},
            {"x-mtplx-client": "opencode", "x-session-affinity": "ses_2", "x-mtplx-session-id": "ses_2", "x-parent-session-id": "ses_1"},
        ),
        ({"x-session-id": "s1"}, {"x-session-id": "s2", "x-parent-session-id": "s1"}),
    ],
    ids=["claude code", "opencode", "another client"],
)
def test_an_agent_names_the_session_its_chat_runs_in(chat, agent):
    """The scheduler gives a chat's own agents more of the GPU, and knows them by this."""
    sessions = EngineSessionManager(bank=SessionBank(), idle_ttl_s=3600)
    its_own, _ = sessions.resolve_session_id(headers=agent, prompt_ids=[1, 2, 3])
    assert server._agent_of(agent) == sessions.resolve_session_id(headers=chat, prompt_ids=[4, 5, 6])[0] != its_own


def test_health_says_only_whether_a_request_is_an_agents():
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=2), hooks=None)
    for name, chat in (("agent", "s1"), ("chat", "")):
        assert sched.submit(V3RequestSpec(request_id=name, prompt_ids=[1, 2], agent=chat)).to_dict()["agent"] is bool(chat)
