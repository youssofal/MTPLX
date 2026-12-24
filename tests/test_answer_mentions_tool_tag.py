"""An answer that only talks about a tool-call tag arrives whole.

With tools declared, as every coding agent does, everything behind the first
"<tool_call>" of an answer used to be held for a call that never came and then
dropped: 7 of 123 characters arrived, streamed or not. The answer is now asked
what the thinking is asked (_thinking_exit_verdict): can a call still begin
here? The tests hold both sides, the words that must arrive and the calls that
must stay calls.
"""

from __future__ import annotations

import json
import random

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from mtplx.server import openai
from mtplx.server.openai import create_app
from tests.test_server_openai import (
    _anthropic_events,
    _fake_state,
    _fake_streaming_generation,
    _stream_payloads,
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": f"{name} a file",
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "string"} for key in keys},
                "required": keys,
            },
        },
    }
    for name, keys in (("read", ["path"]), ("write", ["path", "content"]), ("get_time", []))
]
TAIL = " This is the rest of the answer. It has several sentences."
MENTIONS = {
    "in backticks": "Write `<tool_call>` first, then the name." + TAIL,
    "in a sentence": "The tag <tool_call> opens a call." + TAIL,
    "both tags": "A call is `<tool_call>` and `</tool_call>` around it." + TAIL,
    "dots between the tags": "Wrap it in <tool_call>...</tool_call> tags." + TAIL,
    "the first word": "<tool_call> opens a call." + TAIL,
    "a list": "- <tool_call>: opens a call\n- </tool_call>: closes it\n" + TAIL,
    "with <function=>": "Write `<tool_call>` first, then `<function=read>`." + TAIL,
    "without its bracket": "Everything behind `<tool_call` was lost." + TAIL,
    "a longer name": "The prop <tool_callback> is optional." + TAIL,
    "python": '```python\nif "<tool_call>" in text:\n    start = text.index("<tool_call>")\n```\n' + TAIL,
    "alone in a block": "The tag is:\n```\n<tool_call>\n```\n" + TAIL,
    "a json form in a block": '```\n<tool_call>\n{"name": <name>, "arguments": <args>}\n</tool_call>\n```\n' + TAIL,
    "an xml form in a block": "```xml\n<tool_call>\n<function=NAME>\n...\n</function>\n</tool_call>\n```\n" + TAIL,
    "a stray tag, then words": "<tool_call>\nThe file is fine as it is." + TAIL,
    "chinese": "标签<tool_call>表示调用开始。这是回答的其余部分。",
    "the last word": "The opening tag is <tool_call>",
}
CALLS = {
    "qwen xml": "<tool_call>\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>",
    "json": '<tool_call>\n{"name": "read", "arguments": {"path": "a.py"}}\n</tool_call>',
    "json list": '<tool_call>[{"name": "read", "arguments": {"path": "a.py"}}]</tool_call>',
    "name(json)": '<tool_call>read({"path": "a.py"})</tool_call>',
    "name json": '<tool_call>\nread\n{"path": "a.py"}\n</tool_call>',
    "json body": '<tool_call>\n<function=read>\n{"path": "a.py"}\n</function>\n</tool_call>',
    "invoke": '<tool_call><invoke name="read"><parameter name="path">a.py</parameter></invoke></tool_call>',
    "arg_key": "<tool_call>read\n<arg_key>path</arg_key>\n<arg_value>a.py</arg_value>\n</tool_call>",
    "suffixed": (
        "<tool_call:opensource>read<tool_sep:opensource>\n<arg_key:opensource>path</arg_key:opensource>\n"
        "<arg_value:opensource>a.py</arg_value:opensource>\n</tool_call:opensource>"
    ),
    "words ahead of it in the envelope": (
        "<tool_call> I read it now.\n<function=read>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>"
    ),
}


def _cuts(text: str):
    """The text whole, by characters, and in a few random pieces."""
    yield [text]
    yield list(text)
    for seed in range(4):
        rng = random.Random(seed)
        pieces, at = [], 0
        while at < len(text):
            size = rng.randrange(1, 14)
            pieces.append(text[at : at + size])
            at += size
        yield pieces


def _stream(pieces: list[str], **kwargs):
    """What the stream makes of an answer: text, calls, and the text that had
    left before the answer ended."""
    translator = openai._ToolAwareContentStreamTranslator(
        tools=TOOLS, argument_chunk_chars=64, **kwargs
    )
    deltas = []
    for piece in pieces:
        deltas.extend(translator.feed("content", piece))
    early = "".join(delta.get("content") or "" for delta in deltas)
    deltas.extend(translator.finish())
    text = "".join(delta.get("content") or "" for delta in deltas)
    calls = translator.tool_calls or openai._extract_tool_calls_with_thinking(
        "", "".join(pieces), kwargs.get("tokenizer"), TOOLS
    ).tool_calls
    return text, calls or [], early


def _path(call: dict) -> str:
    assert call["function"]["name"] == "read"
    return json.loads(call["function"]["arguments"])["path"]


@pytest.mark.parametrize("name", MENTIONS)
def test_every_word_arrives_however_the_answer_is_cut(name):
    text = MENTIONS[name]
    for pieces in _cuts(text):
        said, calls, _early = _stream(pieces)
        assert said == text
        assert not calls


@pytest.mark.parametrize(
    "name", [n for n in MENTIONS if n not in ("a stray tag, then words", "the last word")]
)
def test_the_words_behind_the_tag_do_not_wait_for_the_end(name):
    text = MENTIONS[name]
    _said, _calls, early = _stream(list(text))
    assert early == text


@pytest.mark.parametrize("shape", CALLS)
@pytest.mark.parametrize("before", ["", "I will read it.", "I will read it.\n", "Look:\n```xml\n"])
def test_a_call_stays_a_call(shape, before):
    for pieces in _cuts(before + CALLS[shape]):
        text, calls, _early = _stream(pieces)
        assert [_path(call) for call in calls] == ["a.py"]
        if shape != "words ahead of it in the envelope":
            assert text == before


@pytest.mark.parametrize("mention", ["in backticks", "with <function=>", "a json form in a block"])
@pytest.mark.parametrize("shape", ["qwen xml", "json", "name(json)"])
def test_a_call_behind_the_talk_is_found_and_the_talk_stays(mention, shape):
    text = MENTIONS[mention] + "\n\n"
    for pieces in _cuts(text + CALLS[shape]):
        said, calls, _early = _stream(pieces)
        assert [_path(call) for call in calls] == ["a.py"]
        assert said == text
    whole = openai._extract_tool_calls_with_thinking("", text + CALLS[shape], None, TOOLS)
    assert [_path(call) for call in whole.tool_calls] == ["a.py"]
    assert whole.cleaned_text.strip() == text.strip()


@pytest.mark.parametrize(
    "garbled",
    [
        "<tool_call>not json</tool_call>",
        "<tool_call>\nls -la src\n</tool_call>",
        "<tool_call>\n<read>\n<path>a.py</path>\n</read>\n</tool_call>",
        '<tool_call>\n{"name": "read", "arguments": }\n</tool_call>',
        "<tool_call>\n<function=read>\n<parameter=path>\na.p",
    ],
)
def test_a_garbled_call_on_its_own_line_stays_hidden(garbled):
    for before in ("", "I will read it.\n"):
        for pieces in _cuts(before + garbled):
            text, calls, _early = _stream(pieces)
            assert text == before
            assert not calls


def test_the_other_tag_mistral_writes_is_judged_the_same_way():
    said = "It writes `[TOOL_CALLS]` and then the name." + TAIL
    for pieces in _cuts(said):
        text, calls, early = _stream(pieces, mistral_tool_codec=True)
        assert text == said and not calls
    call = '[TOOL_CALLS]read[ARGS]{"path": "a.py"}'
    whole = openai._extract_mistral_tool_calls_from_text(said + call, TOOLS)
    assert [_path(item) for item in whole.tool_calls] == ["a.py"]
    assert whole.cleaned_text == said
    assert openai._extract_mistral_tool_calls_from_text(said, TOOLS).cleaned_text == said


def test_after_a_tool_result_too_the_answer_may_begin_with_the_tag():
    text = MENTIONS["the first word"]
    guard = openai._InitialOrphanToolControlStreamGuard()
    assert "".join(guard.feed(char) for char in text) == text
    for held in (CALLS["qwen xml"], CALLS["json"], "<tool_call>", "</function>\n</tool_call>"):
        guard = openai._InitialOrphanToolControlStreamGuard()
        assert "".join(guard.feed(char) for char in held) + guard.finish() == ""
        assert guard.suppressed


def _anthropic_text(body: str) -> str:
    return "".join(
        payload["delta"].get("text", "")
        for event, payload in _anthropic_events(body)
        if event == "content_block_delta"
    )


def _responses_text(body: str) -> str:
    return "".join(
        payload["delta"]
        for payload in _stream_payloads(body)
        if payload.get("type") == "response.output_text.delta"
    )


@pytest.mark.parametrize("name", ["in backticks", "in a sentence", "both tags", "python"])
@pytest.mark.parametrize("stream", [True, False])
def test_the_endpoints_deliver_the_whole_answer(monkeypatch, name, stream):
    text = MENTIONS[name]
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(text))
    state = _fake_state()
    state.args.stats_footer = False
    client = TestClient(create_app(state))
    headers = {"x-mtplx-cache-mode": "bypass"}
    ask = [{"role": "user", "content": "How does a tool call look?"}]

    chat = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"messages": ask, "tools": TOOLS, "stream": stream, "max_tokens": 400, "enable_thinking": False},
    )
    if stream:
        deltas = [c["delta"] for p in _stream_payloads(chat.text) for c in p["choices"]]
        assert "".join(delta.get("content") or "" for delta in deltas) == text
        assert not any(delta.get("tool_calls") for delta in deltas)
    else:
        choice = chat.json()["choices"][0]
        assert choice["message"]["content"] == text
        assert "tool_calls" not in choice["message"]
        assert "tool_parse_fallback" not in chat.json()["mtplx_stats"]

    messages = client.post(
        "/v1/messages",
        headers=headers,
        json={
            "messages": ask,
            "tools": [
                {"name": t["function"]["name"], "input_schema": t["function"]["parameters"]}
                for t in TOOLS
            ],
            "stream": stream,
            "max_tokens": 400,
            "thinking": {"type": "disabled"},
        },
    )
    said = (
        _anthropic_text(messages.text)
        if stream
        else "".join(block.get("text", "") for block in messages.json()["content"])
    )
    assert said == text

    if stream:
        responses = client.post(
            "/v1/responses",
            headers=headers,
            json={
                "input": ask,
                "tools": [{"type": "function", **t["function"]} for t in TOOLS],
                "stream": True,
                "reasoning": {"effort": "none"},
            },
        )
        assert _responses_text(responses.text) == text
