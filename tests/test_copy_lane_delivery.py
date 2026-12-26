# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A hundred words at once reach the client as the same answer that word by word gives.

A copied round hands the server up to 103 words in one go. They may end in the middle of a character, of a tool tag or of
an argument, and one round may hold the end of the thinking, a text and two whole tool calls. Other engines lost tool
calls that arrived in a single piece.
"""

from __future__ import annotations

import json
import random

import pytest

import test_wire2_tool_streaming as wire
from fastapi.testclient import TestClient
from mtplx.server import openai

CODE = "\n".join(
    f'    if row["{name}"] != "\\"{name}\\"":  # a "quote", a back\\slash and a <tag> in line {k}\n        out[{k}] = f"{{{name}}}\\t\\n"'
    for k, name in enumerate(("name", "größe", "价格", "עמוד", "naïve", "emoji🚀", "last"))
)


def _call(path: str, content: str) -> str:
    return f"<tool_call>\n<function=write>\n<parameter=filePath>\n{path}\n</parameter>\n<parameter=content>\n{content}\n</parameter>\n</function>\n</tool_call>"


ANSWERS = {
    "a thought and a text": "First I look at it. 先看一下 🚀 then I write.\n</think>\n\nVoilà: `a_b(1, 2)` and 中文 and 🚀🚀.\n\n```python\n" + CODE + "\n```\nDone.",
    "a file through a tool call": "One file.\n</think>\n\n" + _call("src/app.py", "def load(rows):\n    out = {}\n" + CODE + "\n    return out\n"),
    "a text and two calls": "Two files.\n</think>\n\nI write both now.\n" + _call("a.py", "print('a')\n") + "\n" + _call("b.py", CODE),
    "a file that talks about tags": "A page.\n</think>\n\n" + _call("notes.md", "Write `<think>` first, then `</think>`.\nA call starts with <tool_call> and\n<function=name>.\n"),
    "a short text": "Hm.\n</think>\n\nYes.",
}
WIDTHS = {"4 words": 4, "16 words": 15, "104 words": 103, "all at once": 10**6, "uneven": 0}


def _served(monkeypatch, endpoint: str, text: str, width: int, **asked) -> dict:
    """The answer as a client puts it together from the stream."""
    state = wire._qwen4_state()
    app, tokens = openai.create_app(state), state.runtime.tokenizer.encode(text)
    rng = random.Random(len(text))

    def generate(server, prompt, **kwargs):
        emit, at = kwargs.pop("token_callback"), 0
        while at < len(tokens):
            step = width or rng.choice([1, 1, 2, 3, 8, 15, 31, 103])
            emit(tokens[at : at + step])
            at += step
        return wire._fake_streaming_generation(text, finish_reason="stop")(server, prompt, **kwargs)

    monkeypatch.setattr(openai, "_run_generation", generate)
    monkeypatch.setattr(openai, "_record_qwen4_stored_reasoning", lambda *a, **k: None)
    schema = wire._write_tool_schema()["function"]
    body: dict = {"stream": True, "reasoning_effort": "high"}
    if endpoint == "/v1/chat/completions":
        body |= {"messages": [{"role": "user", "content": "go"}], "tools": [{"type": "function", "function": schema}], "max_tokens": 9_000}
    elif endpoint == "/v1/messages":
        tool = {"name": schema["name"], "description": schema["description"], "input_schema": schema["parameters"]}
        body = {"stream": True, "max_tokens": 9_000, "messages": [{"role": "user", "content": "go"}], "tools": [tool], "thinking": {"type": "enabled", "budget_tokens": 4_000}}
    else:
        body = {"stream": True, "input": "go", "tools": [{"type": "function", **schema}], "max_output_tokens": 9_000}
    body |= asked
    with state.generation_executor:
        reply = TestClient(app).post(endpoint, headers={"x-mtplx-cache-mode": "bypass"}, json=body)
    assert reply.status_code == 200, reply.text[:400]
    return {"/v1/chat/completions": _chat, "/v1/messages": _messages, "/v1/responses": _responses}[endpoint](reply.text)


def _joined(thought: str, text: str, calls: dict, end) -> dict:
    return {"thought": thought, "text": text, "calls": [(call["name"], json.loads(call["args"])) for _, call in sorted(calls.items())], "end": end}


def _chat(raw: str) -> dict:
    thought = text = ""
    calls, end = {}, None
    for frame in wire._stream_payloads(raw):
        for choice in frame.get("choices", ()):
            delta = choice.get("delta") or {}
            thought, text = thought + (delta.get("reasoning_content") or ""), text + (delta.get("content") or "")
            for part in delta.get("tool_calls") or ():
                call = calls.setdefault(part["index"], {"name": "", "args": ""})
                call["name"] += (part.get("function") or {}).get("name") or ""
                call["args"] += (part.get("function") or {}).get("arguments") or ""
            end = choice.get("finish_reason") or end
    return _joined(thought, text, calls, end)


def _messages(raw: str) -> dict:
    thought = text = ""
    calls, end = {}, None
    for name, event in wire._named_sse_events(raw):
        if name == "content_block_start" and event["content_block"]["type"] == "tool_use":
            calls[event["index"]] = {"name": event["content_block"]["name"], "args": ""}
        elif name == "content_block_delta":
            delta = event["delta"]
            thought, text = thought + delta.get("thinking", ""), text + delta.get("text", "")
            if delta["type"] == "input_json_delta":
                calls[event["index"]]["args"] += delta["partial_json"]
        elif name == "message_delta":
            end = event["delta"].get("stop_reason") or end
    return _joined(thought, text, calls, end)


def _responses(raw: str) -> dict:
    thought = text = ""
    calls, end = {}, None
    for name, event in wire._named_sse_events(raw):
        if name == "response.output_text.delta":
            text += event["delta"]
        elif name.startswith("response.reasoning") and name.endswith(".delta"):
            thought += event["delta"]
        elif name == "response.output_item.added" and event["item"]["type"] == "function_call":
            calls[event["output_index"]] = {"name": event["item"]["name"], "args": ""}
        elif name == "response.function_call_arguments.delta":
            calls[event["output_index"]]["args"] += event["delta"]
        elif name in ("response.completed", "response.incomplete", "response.failed"):
            end = name
    return _joined(thought, text, calls, end)


@pytest.mark.parametrize("endpoint", ["/v1/chat/completions", "/v1/messages", "/v1/responses"])
@pytest.mark.parametrize("answer", ANSWERS)
def test_the_client_gets_the_same_answer_whatever_a_round_brings(monkeypatch, endpoint, answer):
    # The answer comes in one burst here, faster than any model writes and any reader reads.
    monkeypatch.setenv("MTPLX_SSE_QUEUE_MAXSIZE", "0")
    word_by_word = _served(monkeypatch, endpoint, ANSWERS[answer], 1)
    wanted = {"a file through a tool call": 1, "a text and two calls": 2, "a file that talks about tags": 1}.get(answer, 0)
    assert len(word_by_word["calls"]) == wanted, word_by_word
    for name, width in WIDTHS.items():
        got = _served(monkeypatch, endpoint, ANSWERS[answer], width)
        assert got == word_by_word, name


@pytest.mark.parametrize("endpoint, name", [("/v1/chat/completions", "stop"), ("/v1/messages", "stop_sequences")])
def test_a_stop_text_ends_the_answer_whatever_a_round_brings(monkeypatch, endpoint, name):
    """The stop text begins in one round and ends in the next, or stands whole in the middle of a hundred words: the client
    gets everything before it, and nothing of it or behind it."""
    monkeypatch.setenv("MTPLX_SSE_QUEUE_MAXSIZE", "0")
    text = "Hm.\n</think>\n\nFirst part 价格 🚀.\n" + CODE + "\nEND OF FILE\n" + CODE + "\nEND OF FILE\n"
    word_by_word = _served(monkeypatch, endpoint, text, 1, **{name: ["END OF FILE"]})
    assert "END" not in word_by_word["text"], word_by_word["text"][-60:]
    assert "First part" in word_by_word["text"] and word_by_word["text"].count("größe") == CODE.count("größe")
    for width_name, width in WIDTHS.items():
        assert _served(monkeypatch, endpoint, text, width, **{name: ["END OF FILE"]}) == word_by_word, width_name


def test_wide_rounds_need_no_more_room_in_the_queue(monkeypatch):
    """The queue to a slow client holds so many rounds, not words. Five thousand words in rounds of 103 fit where the same
    words one by one would end the answer as if the client were gone."""
    monkeypatch.delenv("MTPLX_SSE_QUEUE_MAXSIZE", raising=False)
    text = "Hm.\n</think>\n\n" + "\n".join(CODE for _ in range(12))
    got = _served(monkeypatch, "/v1/chat/completions", text, 103)
    assert got["end"] == "stop" and got["text"].count("größe") == 12 * CODE.count("größe"), (got["end"], len(got["text"]))
