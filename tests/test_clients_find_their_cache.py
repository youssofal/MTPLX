"""What a client sends again is found again: whole sessions of the real clients through the whole server, without a GPU.

``tests/client_simulation.py`` plays them. Each limit is what may be read again of what the server had read or written
before, a little above what it is today. A change that costs hits fails here with the requests that lost them. The numbers in
the comments are losses of December 2026, each caught by its line.
"""

from __future__ import annotations

import base64
import json
import time

import pytest

from mtplx.server import openai
from tests.client_simulation import Client, Server, Talk, lost, report


@pytest.fixture
def server(tmp_path, monkeypatch):
    server = Server(monkeypatch, tmp_path)
    yield server
    server.stop()


@pytest.mark.parametrize(
    "client, known, limit",
    [
        # A compaction goes on from the chat although Codex sends it without its tools: 40,000 tokens; its next turn: 4,249.
        ("codex", 800_000, 3_000),
        # The client changes the end of its last answers; a compaction still starts behind the system prompt: 13,259.
        ("hermes", 780_000, 4_000),
        ("pi", 570_000, 6_000),
        # Five agents at once, a stopped answer, a compaction: 9,639.
        ("claude", 1_350_000, 6_000),
        # A summary beside the chat's next turn: 8,800. Two agents, two compactions.
        ("opencode", 1_700_000, 4_000),
    ],
)
def test_a_session_reads_only_what_is_new(server, client, known, limit):
    rows = server.play([Client(client)])
    assert sum(row["possible"] for row in rows) > known  # what a prompt has in common with earlier ones is not less either
    assert lost(rows) <= limit, report(rows)


@pytest.mark.parametrize("client, shared", [("opencode", 22_000), ("claude", 8_000)])
def test_who_starts_while_another_one_reads_does_not_read_the_same(server, monkeypatch, client, shared):
    """The first prompt is read alone. A second session, in a folder of its own, that came in the middle of that read found
    nothing saved, and both read the common rules and tools in turns: 22,223 tokens twice for OpenCode, ten seconds on a
    Mac with an M5 Max. It waits for the first one's read, then goes on from there."""
    first, second = Client(client, 1), Client(client, 2)
    for one in (first, second):
        one.asks = one.asks[:1]
    second.begin.clear()
    step = openai._maybe_yield_serial_to_v3_step

    def in_the_middle(state, **kwargs):
        if kwargs.get("prefill_remaining") and not second.begin.is_set():
            second.begin.set()
            until = time.monotonic() + 20
            while not state.v3_scheduler.scheduler.has_pending_work() and time.monotonic() < until:
                time.sleep(0.005)
        return step(state, **kwargs)

    monkeypatch.setattr(openai, "_maybe_yield_serial_to_v3_step", in_the_middle)
    rows = server.play([first, second])
    assert second.begin.is_set() and rows[1]["possible"] > shared
    assert lost(rows) < 2_000, report(rows)  # they part between two checkpoints


LINE = "The cart keeps its prices in cents and a discount is rounded down once. "  # 15 tokens


def test_a_chat_with_pictures_finds_its_rules_and_tools_after_its_compaction(server):
    """Taken up again after a start, a chat is read with its pictures in one go. It kept places behind the last picture only, and
    the chat after its compaction read 22,000 tokens of rules and tools again. Read is what lies behind the last chunk before
    their end."""

    def picture(name):
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(name.encode()).decode()}}

    def turn(name, messages, answer):
        talk = Talk(name)
        body = {"model": "m", "max_tokens": 4000, "system": "You write code. " + LINE * 1000, "messages": messages, "stream": True, "tools": tools}
        talk.asks = [{"path": "/v1/messages", "headers": {"x-claude-code-session-id": "one"}, "after": [], "share": 1.0, "answer": answer, "body": json.dumps(body)}]
        return server.play([talk])

    tools = [{"name": n, "description": f"{n} does its work. " + LINE * 100, "input_schema": {"type": "object", "properties": {}}} for n in ("Bash", "Read", "Edit", "Write")]
    chat = [{"role": "user", "content": [{"type": "text", "text": "Go on. " + LINE * 800}, picture("one"), {"type": "text", "text": LINE * 300}, picture("two")]}]
    summary = " ".join(f"s{i}" for i in range(400))
    turn("read", chat, "I look.</think>It is a cart.")
    turn("summary", [*chat, {"role": "assistant", "content": "It is a cart."}, {"role": "user", "content": "Sum it up."}], "I do.</think>" + summary)
    chat = [{"role": "user", "content": "It goes on. " + summary}]
    rows = turn("new", chat, "Good.</think>On.")
    assert rows[-1]["possible"] > 21_000 and rows[-1]["possible"] - rows[-1]["reached"] < 4_096, report(rows)
    rows = turn("picture", [*chat, {"role": "assistant", "content": "On."}, {"role": "user", "content": [picture("three"), {"type": "text", "text": "And this?"}]}], "Good.</think>A wheel.")
    assert rows[-1]["possible"] - rows[-1]["reached"] < 100, report(rows)


def _chat_with_helpers(server, tokens, helpers, room=None, strangers=False):
    """A chat of so many tokens answers, sends out helpers that share its first 9,400, and goes on when they are done.
    ``strangers`` share nothing with it. What the helpers needed at most, in tokens, and the rows."""
    rules, read = LINE * (9_400 // 15), "Read this. " + LINE * ((tokens - 9_400) // 15)
    turn = [{"role": "system", "content": rules}, {"role": "user", "content": read}]
    server.play([Talk("chat", ("long", turn, "Read.</think>It is about a cart.", []))])
    server.room_for(room)
    held = server.tokens_in_memory()
    server.play([
        Talk(f"helper-{k}", ("side", [{"role": "system", "content": f"You are helper {k}. " * strangers + rules}, {"role": "user", "content": f"Helper {k}. " + LINE * 400}], "Done.</think>" + LINE * 20, []))
        for k in range(helpers)
    ])
    took = server.tokens_in_memory(peak=True) - held
    server.room_for(None)
    turn += [{"role": "assistant", "reasoning_content": "Read.", "content": "It is about a cart."}, {"role": "user", "content": "Go on. " + LINE * 12}]
    return took, server.play([Talk("chat-again", ("long", turn, "Yes.</think>Done.", []))])


@pytest.mark.parametrize("helpers, most", [(1, 110_000), (5, 330_000)])
def test_helpers_of_a_long_chat_do_not_copy_it(server, helpers, most):
    """Each took the whole chat to write the first word of its own: 8 GB beside 250,000 tokens on Flash-Next."""
    took, rows = _chat_with_helpers(server, 250_000, helpers)
    assert lost(rows) < 100, report(rows)
    assert took < most


@pytest.mark.parametrize("helpers", [1, 3])  # one alone goes through the lane of a single chat, three as a group
def test_a_long_chat_that_makes_room_for_others_is_not_read_again(server, helpers):
    """They start a second after its answer, when it is in memory only, on a Mac that has no room for one of them. It goes
    to the SSD before it leaves: 60,026 tokens. Helpers that begin like the chat do not show it, the engine keeps the
    chat they take their beginning from."""
    _took, rows = _chat_with_helpers(server, 60_000, helpers, room=10_000, strangers=True)
    assert lost(rows) < 100, report(rows)


def test_helpers_of_the_only_chat_in_memory_are_served(server):
    """No room for one of them, and nothing in memory but the chat they begin like. It goes to the SSD and they start from
    there. All three were told "insufficient memory" after a second."""
    _took, rows = _chat_with_helpers(server, 60_000, 3, room=10_000)
    assert lost(rows) < 100, report(rows)
