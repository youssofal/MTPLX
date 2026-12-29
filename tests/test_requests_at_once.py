"""Two requests that name one session at the same moment are both served.

OpenCode 2.4 writes the summary for its next compaction in the background, under the conversation's
own session id, while the agent goes on. One of the two got "session ... is already in flight" (HTTP
409), and OpenCode asked again for up to 84 seconds: real OpenCode 2.4.0 and 2.6.7 against this server
had one refusal in every compaction cycle. Its subagents had the same fault without MTPLX's plugin:
since 2.1 they carry their parent's id in x-session-affinity.

The conversation keeps its session whichever of the two comes first, because its next turn is found
there. A summary that comes second waits for the turn that is running: a chat that writes alone has its
saved state with it, the only copy there is, and a summary beside it read all of the chat again. Everything
runs on the fake streaming state: no model, CPU only. The headers and the summary's first words are the
ones OpenCode 2.4.0 sends.
"""

from __future__ import annotations

import threading
from threading import Event

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.engine_session import READS_ALONG_SOURCE, EngineSessionManager
from mtplx.server import openai

from test_server_openai import _fake_final_state, _fake_streaming_session_state, _stream_payloads

CHAT = "ses_2b9a1c7e4f0d"
BARE = {
    "x-opencode-session-id": CHAT,
    "x-session-affinity": CHAT,
    "X-Session-Id": CHAT,
    "x-opencode-session": CHAT,
    "User-Agent": "opencode/2.4.0/cli",
}
PLUGIN = {**BARE, "x-mtplx-client": "opencode", "x-mtplx-session-id": CHAT}
HISTORY = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Read the files."},
    {"role": "assistant", "content": "Read one."},
]
FIRST_SUMMARY = (
    "You MUST summarize the conversation above into a structured summary that will be given to another "
    "agent to resume the work."
)
NEXT_SUMMARY = "Update the existing checkpoint in the conversation above into one consolidated summary."
AGENT, SUMMARY = 1, 2


class _Engine:
    """Answers at once. The request with the seed ``hold`` goes on writing until the gate opens."""

    def __init__(self, hold: int | None = None) -> None:
        self.hold, self.calls = hold, {}
        self.writing, self.gate = Event(), Event()

    def __call__(self, state, prompt_ids, *, seed=None, token_callback=None, **kwargs):
        self.calls[seed] = kwargs
        if seed == self.hold:
            state.begin_foreground()
            self.writing.set()
            assert self.gate.wait(10.0), "the test never let the first request finish"
            state.end_foreground()
        tokens = [ord("O"), ord("K")]
        if token_callback is not None:
            token_callback(tokens)
        return {
            "text": "OK",
            "tokens": tokens,
            "stats": {**kwargs["request_observability"], "completion_tokens": 2},
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": 2,
            "finish_reason": "stop",
            "_final_state": _fake_final_state(tokens),
        }


@pytest.fixture
def serve(monkeypatch):
    """Send ``first``, and ``second`` while the first is still being written. Returns both answers. The second
    is answered beside the first, or, if it ``waits``, not before the first has ended."""

    def start(first: dict, second: dict, *, path: str = "/v1/chat/completions", waits: bool = False):
        engine, state = _Engine(hold=first["json"]["seed"]), _fake_streaming_session_state()
        monkeypatch.setattr(openai, "_run_generation_dispatched", engine)
        monkeypatch.setattr(
            openai,
            "_store_generation_final_history_snapshot",
            lambda *_a, **_k: {"stored": True, "mode": "generation_final_exact", "reason": "compatible", "nbytes": 1},
        )
        answers: dict[str, object] = {}
        with TestClient(openai.create_app(state)) as client:
            ask = lambda name, request: answers.__setitem__(name, client.post(path, **request))  # noqa: E731
            running = threading.Thread(target=ask, args=("first", first))
            other = threading.Thread(target=ask, args=("second", second))
            running.start()
            try:
                assert engine.writing.wait(10.0)
                other.start()
                other.join(0.5 if waits else 10.0)
                assert running.is_alive()
                assert ("second" in answers) is not waits
            finally:
                engine.gate.set()
                running.join(10.0)
                other.join(10.0)
            for session in state.sessions._sessions_snapshot():
                session.wait_for_response_tail(5.0)
        return engine, state, answers["first"], answers["second"]

    return start


def _ask(seed: int, messages: list[dict], headers: dict, *, stream: bool = True, **more) -> dict:
    body = {"messages": messages, "enable_thinking": False, "stream": stream, "max_tokens": 4, "seed": seed, **more}
    return {"headers": headers, "json": body}


def _served(answer, *, stream: bool = True) -> bool:
    assert "already in flight" not in answer.text
    if answer.status_code != 200 or any("error" in p for p in _stream_payloads(answer.text)):
        return False
    return not stream or answer.text.rstrip().endswith("data: [DONE]")


def _turn_and_summary(headers: dict, opening: str = FIRST_SUMMARY) -> tuple[dict, dict]:
    says = {"x-mtplx-request-kind": "compaction"} if headers is PLUGIN else {}
    turn = _ask(AGENT, [*HISTORY, {"role": "user", "content": "Read the next one."}], headers)
    summary = _ask(SUMMARY, [*HISTORY, {"role": "user", "content": f"{opening}\n\nUse this format."}], {**headers, **says})
    return turn, summary


@pytest.mark.parametrize("headers", [PLUGIN, BARE], ids=["plugin", "typed by hand"])
@pytest.mark.parametrize("opening", [FIRST_SUMMARY, NEXT_SUMMARY], ids=["first summary", "next summary"])
@pytest.mark.parametrize("agent_first", [True, False], ids=["agent first", "summary first"])
def test_opencodes_background_summary_and_the_agent_are_both_served(serve, headers, opening, agent_first):
    turn, summary = _turn_and_summary(headers, opening)
    engine, state, *answers = serve(*((turn, summary) if agent_first else (summary, turn)), waits=agent_first)

    assert all(_served(answer) for answer in answers)
    assert engine.calls[AGENT]["session_id"] == CHAT
    assert engine.calls[SUMMARY]["session_id"] != CHAT
    # The next turn finds the conversation, not the summary.
    committed = "".join(map(chr, state.sessions.peek(CHAT).committed_token_ids))
    assert "Read the next one." in committed and "structured summary" not in committed


def test_a_summary_leaves_nothing_in_the_saved_chats(serve):
    turn, summary = _turn_and_summary(PLUGIN)
    engine, _state, *_answers = serve(turn, summary, waits=True)

    asked = engine.calls[SUMMARY]
    assert not asked["session_keep_live_ref"] and not asked["commit_prompt_prefix_to_bank"]
    assert asked["store_prefix_snapshot"] is False and asked["capture_final_state"] is False
    assert engine.calls[AGENT]["capture_final_state"] is not False


def test_a_summary_that_is_stopped_while_it_waits_goes_at_once():
    sessions, stop, began = EngineSessionManager(), Event(), Event()
    chat = sessions.get_or_create(CHAT)

    def summary():
        with sessions.generation_slot(chat, source=READS_ALONG_SOURCE, cancel_event=stop) as own:
            assert own is not chat
            began.set()

    with sessions.generation_slot(chat, source="header.x-mtplx-session-id"):
        waiting = threading.Thread(target=summary)
        waiting.start()
        assert not began.wait(0.4), "it started beside the turn"
        stop.set()
        assert began.wait(5.0)
    waiting.join(5.0)
    assert not chat.in_flight


@pytest.mark.parametrize("kind", ["primary", "generate"])
def test_what_opencode_calls_the_request_decides_who_keeps_the_session(serve, kind):
    """``generate`` is a plugin's question about the conversation; it does not continue it."""

    turn, _ = _turn_and_summary(PLUGIN)
    aside = _ask(3, HISTORY, {**PLUGIN, "x-mtplx-request-kind": kind})
    engine, _state, *answers = serve(aside, turn)

    assert all(_served(answer) for answer in answers)
    assert (engine.calls[3]["session_id"] == CHAT) is (kind == "primary")
    assert (engine.calls[AGENT]["session_id"] == CHAT) is (kind != "primary")


def test_a_person_who_asks_for_a_summary_stays_in_the_chat(serve):
    """The same words from another client, or as a question of its own, are no compaction."""

    asked = [*HISTORY, {"role": "user", "content": f"{FIRST_SUMMARY}\n\nUse this format."}]
    other = _ask(AGENT, asked, {"x-mtplx-session-id": CHAT})
    engine, *_ = serve(other, _ask(9, HISTORY, {"x-mtplx-session-id": "elsewhere"}))
    assert engine.calls[AGENT]["session_id"] == CHAT


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole answer"])
@pytest.mark.parametrize(
    "headers, more",
    [
        ({"x-mtplx-session-id": CHAT}, {}),
        ({"x-session-affinity": CHAT}, {}),
        ({}, {"metadata": {"session_id": CHAT}}),
        ({}, {"user": CHAT}),
    ],
    ids=["header", "affinity", "metadata", "user"],
)
def test_the_same_chat_asked_twice_at_once_is_answered_twice(serve, headers, more, stream):
    one = _ask(1, HISTORY, headers, stream=stream, **more)
    two = _ask(2, [*HISTORY, {"role": "user", "content": "And now?"}], headers, stream=stream, **more)
    engine, _state, *answers = serve(one, two)

    assert all(_served(answer, stream=stream) for answer in answers)
    assert engine.calls[1]["session_id"] == CHAT
    assert engine.calls[2]["session_id"] != CHAT


def test_opencodes_agents_have_a_session_each(serve):
    """They carry the parent's id where a session's id was; their own is beside it."""

    def agent(seed: int, name: str) -> dict:
        return _ask(seed, HISTORY, {**BARE, "x-opencode-session-id": name, "x-opencode-parent-session-id": CHAT})

    engine, _state, *answers = serve(agent(1, "ses_reader"), agent(2, "ses_writer"))

    assert all(_served(answer) for answer in answers)
    assert engine.calls[1]["session_id"] == f"{CHAT}:agent:ses_reader"
    assert engine.calls[2]["session_id"] == f"{CHAT}:agent:ses_writer"


@pytest.mark.parametrize("header, status", [({}, 200), ({"x-openwebui-task": "title"}, 503)], ids=["question", "marked as a task"])
def test_a_short_question_is_answered_while_a_chat_writes(serve, header, status):
    """Its own system prompt and 16 tokens of room made it a background task, and those are refused beside a chat.

    Only the client knows whether nobody waits for the answer. Its own mark still says so.
    """

    chat = _ask(1, HISTORY, {}, max_tokens=4000)
    words = [{"role": "system", "content": "Answer with one word."}, {"role": "user", "content": "Is it safe?"}]
    *_, answer = serve(chat, _ask(2, words, header, stream=False, max_tokens=16))
    assert answer.status_code == status


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole answer"])
def test_an_opencode_summary_fork_moves_the_in_flight_handle_off_the_named_session(monkeypatch, stream):
    """The compaction forks onto an anonymous session; the dashboard handle
    must move with it.  Left on the named conversation, memory admission
    reads the conversation's own cached tokens as "(in_flight)" and protects
    them from reclamation, so the summary waits its 20 s for memory its own
    session holds and refuses with a 507 that blames in-flight requests."""
    engine = _Engine(hold=SUMMARY)
    state = _fake_streaming_session_state()
    monkeypatch.setattr(openai, "_run_generation_dispatched", engine)
    monkeypatch.setattr(
        openai,
        "_store_generation_final_history_snapshot",
        lambda *_a, **_k: {"stored": True, "mode": "generation_final_exact", "reason": "compatible", "nbytes": 1},
    )
    turn, summary = _turn_and_summary(PLUGIN)
    turn["json"]["stream"] = stream
    summary["json"]["stream"] = stream
    answers: dict[str, object] = {}
    with TestClient(openai.create_app(state)) as client:
        assert _served(client.post("/v1/chat/completions", **turn), stream=stream)
        asking = threading.Thread(target=lambda: answers.setdefault("summary", client.post("/v1/chat/completions", **summary)))
        asking.start()
        try:
            assert engine.writing.wait(10.0)
            live = state.dashboard.in_flight.session_ids()
            assert live and all(sid != CHAT for sid in live)
            assert CHAT not in openai._in_flight_session_ids(state)
            asked = engine.calls[SUMMARY]
            assert asked["session_id"] != CHAT and asked["session_id"].startswith("anon-")
            assert asked["request_observability"]["request_session_keep_live_ref_reason"] == "reads_along_side_request"
        finally:
            engine.gate.set()
            asking.join(10.0)
        for session in state.sessions._sessions_snapshot():
            session.wait_for_response_tail(5.0)
    assert _served(answers["summary"], stream=stream)
