"""A request without tools gets exactly what the model wrote, tags and all.

The app's own chat has no tools, and neither has a client that asks for a
summary. An answer that mentioned a tool-call tag lost it there, often with the
words behind it, and ended in "[MTPLX: this reply tried to call a tool ... This
chat cannot read files ...]": 18 of 25 such answers, 7 of 7 of the requests
without tools in the recorded sessions, one of them Codex's compaction. Only a
call the model really tried is still taken out, and said so (#160, #349).
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from mtplx.server import openai
from tests.client_simulation import Client
from tests.test_answer_mentions_tool_tag import (
    CALLS,
    MENTIONS,
    TAIL,
    _anthropic_text,
    _cuts,
    _responses_text,
)
from tests.test_server_openai import _fake_state, _fake_streaming_generation, _stream_payloads

KEPT = {
    **MENTIONS,
    "a list of the tags": "1. <tool_call>\n2. <function=NAME>\n3. </tool_call>\n" + TAIL,
    "a function's tag": "Then comes <function=NAME>, one <parameter=KEY> for each argument." + TAIL,
    "a function's tag, the last word": "The next line is <function=NAME>",
    "placeholders": 'It is <tool_call>{"name": NAME, "arguments": ARGS}</tool_call> in one line.' + TAIL,
    "placeholders on their own lines": '<tool_call>\n{"name": <name>, "arguments": <args>}\n</tool_call>\n' + TAIL,
    **{f"a whole example in a block, {shape}": f"So:\n\n```xml\n{call}\n```\n{TAIL}" for shape, call in CALLS.items()},
    "a whole example in backticks": f"It is `{CALLS['json body'].replace(chr(10), '')}` in one line." + TAIL,
    "the file it was asked about": f"The test holds this:\n\n~~~python\nCALL = '''{CALLS['qwen xml']}'''\n~~~\n" + TAIL,
}


def _streamed(pieces: list[str]):
    """The content of a stream without tools: all of it, what had left before
    the answer ended, and how much was taken out."""
    splitter = openai._ThinkingContentStreamSplitter(
        thinking_enabled=False, suppress_orphan_tool_markup=True, trim_visible_content_edges=True
    )
    chunks = [chunk for piece in pieces for chunk in splitter.feed(piece)]
    early = "".join(text for _field, text in chunks)
    return early + "".join(text for _field, text in splitter.finish()), early, splitter.suppressed_tool_markup_chars


@pytest.mark.parametrize("name", KEPT)
def test_an_answer_about_the_tags_stays_as_it_was_written(name):
    text = KEPT[name]
    assert openai._strip_orphan_tool_markup(text) == (text, 0)
    for pieces in _cuts(text):
        said, _early, hidden = _streamed(pieces)
        assert said == text.strip()
        assert not hidden


@pytest.mark.parametrize(
    "name", [n for n in KEPT if n not in ("a stray tag, then words", "the last word", "a function's tag, the last word")]
)
def test_its_words_do_not_wait_for_the_end(name):
    _said, early, _hidden = _streamed(list(KEPT[name]))
    assert early == KEPT[name].strip()


@pytest.mark.parametrize("before", ["", "I will look.\n\n", "I will look: ", "I will look ", "An open `backtick\n", "```\nls\n```\n"])
@pytest.mark.parametrize("behind", ["", "\n\nThat is all."])
@pytest.mark.parametrize("shape", [s for s in CALLS if s != "words ahead of it in the envelope"])
def test_a_call_the_model_tried_is_taken_out_whole(shape, before, behind):
    whole, blocks = openai._strip_orphan_tool_markup(before + CALLS[shape] + behind)
    assert blocks == 1
    assert whole.split() == (before + behind).split()
    for pieces in _cuts(before + CALLS[shape] + behind):
        said, _early, hidden = _streamed(pieces)
        assert hidden == len(CALLS[shape])
        assert said.split() == whole.split()


@pytest.mark.parametrize(
    "cut",
    [
        "<tool_call>\n<function=write>\n<parameter=path>\na.js\n</parameter>\n<parameter=content>\nf = {\n}\n\ng = <b",
        '<tool_call>\n{"name": "write", "arguments": {"path": "a.js", "content": "f = {}\\ng = <b',
        '<tool_call>\n{"name": "mcp__files__re',
        '<tool_call>\n{"name": "read", "arguments": {"path": "a.py"}}\n</tool_c',
        "<tool_call>\n<function=re",
        "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n<tool_call>",
        "<function=read>\n<parameter=path>\na.py\n</parameter>",
    ],
)
@pytest.mark.parametrize("before", ["", "I will look.\n", "I will look: "])
def test_a_call_that_never_closes_is_taken_out_too(cut, before):
    whole, blocks = openai._strip_orphan_tool_markup(before + cut)
    assert (whole, blocks) == (before.strip(), 1)
    for pieces in _cuts(before + cut):
        said, _early, hidden = _streamed(pieces)
        assert said == whole and hidden


def _said(monkeypatch, answer: str, path: str, body: dict, headers: dict | None = None) -> str:
    """The words a client gets for ``answer``, over any route."""
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(answer))
    state = _fake_state()
    state.args.stats_footer = False
    client = TestClient(openai.create_app(state))
    reply = client.post(path, headers={**(headers or {}), "x-mtplx-cache-mode": "bypass"}, json=body)
    assert reply.status_code == 200, reply.text
    if path.endswith("completions"):
        if body.get("stream"):
            deltas = [c["delta"] for p in _stream_payloads(reply.text) for c in p.get("choices") or ()]
            return "".join(delta.get("content") or "" for delta in deltas)
        return reply.json()["choices"][0]["message"]["content"]
    if path.endswith("messages"):
        if body.get("stream"):
            return _anthropic_text(reply.text)
        return "".join(block.get("text", "") for block in reply.json()["content"])
    if body.get("stream"):
        return _responses_text(reply.text)
    return "".join(p["text"] for item in reply.json()["output"] if item["type"] == "message" for p in item["content"])


RECORDED = [
    pytest.param(name, number, id=f"{name}-{number}")
    for name, numbers in (("codex", [23]), ("hermes", [4, 15, 23, 24, 28]), ("pi", [21]))
    for number in numbers
]


@pytest.mark.parametrize("client, number", RECORDED)
@pytest.mark.parametrize("name", ["in backticks", "in a sentence", "an xml form in a block", "a list of the tags"])
def test_what_the_recorded_clients_ask_without_tools_comes_back_whole(monkeypatch, client, number, name):
    """Every request of the recorded sessions that brings no tools: Codex's
    compaction, Pi's and Hermes' summaries, Hermes' questions beside the chat."""
    ask = Client(client).asks[number]
    body = json.loads(ask["body"])
    assert not body.get("tools")
    said = _said(monkeypatch, KEPT[name], ask["path"], body, ask["headers"])
    assert said.strip() == KEPT[name].strip()


def test_the_recorded_sessions_ask_nothing_else_without_tools():
    without = {
        name: [k for k, ask in enumerate(Client(name).asks) if not json.loads(ask["body"]).get("tools")]
        for name in ("claude", "opencode", "codex", "hermes", "pi", "ultra")
    }
    assert {name: numbers for name, numbers in without.items() if numbers} == {
        "codex": [23], "hermes": [4, 15, 23, 24, 28], "pi": [21],
    }


ASK = [{"role": "user", "content": "How does a call look?"}]
ROUTES = {
    "/v1/chat/completions": {"messages": ASK, "max_tokens": 400, "enable_thinking": False},
    "/v1/messages": {"messages": ASK, "max_tokens": 400, "thinking": {"type": "disabled"}},
    "/v1/responses": {"input": ASK, "reasoning": {"effort": "none"}},
}


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("stream", [True, False])
def test_every_route_keeps_the_words_and_says_of_a_real_call_that_it_did_not_run(monkeypatch, path, stream):
    body = {**ROUTES[path], "stream": stream}
    for name in ("in backticks", "a list of the tags", "a whole example in a block, qwen xml"):
        assert _said(monkeypatch, KEPT[name], path, body).strip() == KEPT[name].strip()
    said = _said(monkeypatch, "I will look.\n\n" + CALLS["qwen xml"], path, body)
    assert said.startswith('I will look.\n\n[MTPLX: this reply tried to call "read", but no tools are active')
    assert "<" not in said


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("client, own", [("mtplx_app", True), ("mtplx_browser", True), ("codex", False), ("pi", False), (None, False)])
def test_only_our_own_chat_says_that_it_cannot_read_files(monkeypatch, client, own, stream):
    """An agent asks without tools too, for the summary it goes on from. There
    the sentence was wrong, and its next turn read it."""
    path = "/v1/chat/completions"
    headers = {"x-mtplx-client": client} if client else {}
    said = _said(monkeypatch, CALLS["json"], path, {**ROUTES[path], "stream": stream}, headers)
    assert "nothing was executed" in said
    assert ("This chat cannot read files" in said) is own
