"""What a client asks beside its chat never takes the chat's place, whichever of the two is saved first.

The client has the last frame of a streamed answer before the answer is saved. On 26 December 2026 Claude Code went on
with a session of 253,638 tokens; the safety check of its first tool call came within milliseconds under the session's
name, found nothing saved, and was taken for the chat. The chat left memory unsaved and was read again, 84 seconds.
"""

from __future__ import annotations

import json
import threading

import pytest

from mtplx.engine_session import EngineSession, EngineSessionManager
from tests.client_simulation import Server, Talk, report

CHAT_ID = "5f1c2f6e-0000-4000-8000-000000000001"
CHECKS_ID = f"{CHAT_ID}::aux"
HEADERS = {"x-claude-code-session-id": CHAT_ID}
CHAT, CHECK = list(range(1_000, 9_000)), list(range(50_000, 56_000))
TURN, QUESTION = {"tools_active": True, "stream": True}, {"tools_active": False, "stream": False}


def _given(sessions, prompt, **shape):
    return sessions.resolve_session_id(headers=HEADERS, prompt_ids=prompt, **shape)[0]


def _save(sessions, name, prompt):
    sessions.get_or_create(name).commit(prompt_ids=prompt, generated_ids=[7, 8], finish_reason="tool_calls")


@pytest.fixture
def sessions():
    """The first turn of a chat has been given its session, and nothing is saved."""
    sessions = EngineSessionManager()
    assert _given(sessions, CHAT, **TURN) == CHAT_ID
    return sessions


@pytest.mark.parametrize("written", [True, False], ids=["while its answer is written", "before its save or after a stop"])
def test_a_check_is_not_the_chat(sessions, written):
    """The tool call is on the wire before the answer's last frame, and a stopped answer is never saved."""
    found = []
    with sessions.generation_slot(sessions.get_or_create(CHAT_ID)):
        if written:
            found = [_given(sessions, [*CHECK, n], **QUESTION) for n in range(2)]  # two calls, two checks
    found = found or [_given(sessions, [*CHECK, n], **QUESTION) for n in range(2)]
    assert found == [CHECKS_ID, CHECKS_ID]
    assert _given(sessions, CHECK[:300], **QUESTION) != CHAT_ID  # a short one
    assert _given(sessions, CHAT, **TURN) == CHAT_ID  # asked again


@pytest.mark.parametrize("order", [("chat", "check"), ("check", "chat")])
def test_the_saved_chat_is_the_chat_whichever_is_saved_first(sessions, order):
    names = {"chat": (CHAT_ID, CHAT), "check": (_given(sessions, CHECK, **QUESTION), CHECK)}
    for one in order:
        _save(sessions, *names[one])
    assert sessions.peek(CHAT_ID).committed_token_ids == (*CHAT, 7, 8)
    assert _given(sessions, [*CHAT, 7, 8, 9], **TURN) == CHAT_ID
    assert _given(sessions, [*CHECK, 1], **QUESTION) == CHECKS_ID


def test_an_agent_without_a_name_of_its_own_is_not_the_chat(sessions):
    assert _given(sessions, CHECK, **TURN) not in {CHAT_ID, CHECKS_ID}


@pytest.mark.parametrize(
    "prompt",
    [
        pytest.param([*CHAT, 7, 8, 9], id="the next turn"),
        pytest.param([*CHAT[:4_500], *range(90_000, 90_900)], id="compacted"),
        pytest.param([*CHAT[:9], 999, *CHAT[10:], 7, 8], id="another effort"),
    ],
)
def test_the_chat_stays_the_chat_before_its_first_save(sessions, prompt):
    assert _given(sessions, prompt, **TURN) == CHAT_ID
    assert _given(sessions, CHECK, **QUESTION) == CHECKS_ID


def test_a_check_is_the_first_request_of_a_new_engine():
    """The engine started between an answer and its check."""
    sessions = EngineSessionManager()
    assert _given(sessions, CHECK, **QUESTION) == CHECKS_ID
    _save(sessions, CHECKS_ID, CHECK)
    assert _given(sessions, CHAT, **TURN) == CHAT_ID


@pytest.mark.parametrize("shape", [{"tools_active": False, "stream": True}, {"tools_active": True, "stream": False}])
def test_a_first_request_that_may_be_the_chat_is_the_chat(shape):
    """Claude Code without tools still streams; after a broken stream it asks again without one, but with its tools."""
    assert _given(EngineSessionManager(), CHAT, **shape) == CHAT_ID


LINE = "The cart keeps its prices in cents and a discount is rounded down once. "  # 15 tokens
CALL = "I look.</think>I list the files.<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"


@pytest.mark.parametrize("checks", [1, 2])
def test_the_first_check_costs_the_chat_nothing(tmp_path, monkeypatch, checks):
    """The whole server. The answer of 27,000 tokens is saved only when every check has been given its session."""
    server = Server(monkeypatch, tmp_path)
    resolve, commit, came = EngineSessionManager.resolve_session_id, EngineSession.commit, threading.Semaphore(0)
    waits = [checks]

    def resolved(self, **request):
        found = resolve(self, **request)
        if request.get("tools_active") is False:
            came.release()
        return found

    def saved(self, **answer):
        while waits[0]:
            waits[0] -= 1
            assert came.acquire(timeout=60), "the check never came"
        return commit(self, **answer)

    monkeypatch.setattr(EngineSessionManager, "resolve_session_id", resolved)
    monkeypatch.setattr(EngineSession, "commit", saved)
    tool = {"name": "Bash", "description": "Runs a command. " + LINE * 500, "input_schema": {"type": "object", "properties": {}}}

    def asks(name, rules, answer, *messages, **more):
        talk = Talk(name)
        body = {"model": "m", "max_tokens": 4_000, "system": rules, "messages": messages, **more}
        talk.asks = [{"path": "/v1/messages", "headers": HEADERS, "after": [], "share": 1.0, "answer": answer, "body": json.dumps(body)}]
        return talk

    def turn(name, answer, *messages):
        return asks(name, "You write code. " + LINE * 500, answer, *messages, stream=True, tools=[tool])

    begin = {"role": "user", "content": "Go on with the shop. " + LINE * 800}
    called = {"role": "assistant", "content": [{"type": "text", "text": "I list the files."}, {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}]}
    result = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "cart.py test_cart.py"}]}
    try:
        server.play([turn("chat", CALL, begin)])
        questions = [{"role": "user", "content": LINE * 300 + f"Is command {n} safe?"} for n in range(checks)]
        server.play([asks(f"check{n}", "You check commands. " + LINE * 300, "It only reads.</think>yes", one, stream=False) for n, one in enumerate(questions)])
        rows = server.play([turn("next", "Good.</think>Done.", begin, called, result)])
        assert rows[-1]["possible"] > 26_000
        assert rows[-1]["possible"] - rows[-1]["reached"] < 100, report(rows)
    finally:
        server.stop()
