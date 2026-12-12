"""Post-tool Qwen4 calls must reach the wire as each envelope closes."""

import json
from threading import Event

import pytest
from fastapi.testclient import TestClient

from mtplx.server import openai
from tests.test_server_openai import (
    _fake_streaming_generation,
    _fake_streaming_session_state,
    _stream_payloads,
    _tool_history_messages,
    _write_tool_schema,
)
from tests.test_w3a_server_e2e import SyntheticQwen4Tokenizer


def _write(path, body):
    return (
        "<tool_call>\n<function=write>\n"
        f"<parameter=filePath>\n{path}\n</parameter>\n"
        f"<parameter=content>\n{body}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


@pytest.mark.parametrize("width,finish", [(1, "stop"), (7, "length"), (512, "stop")])
def test_calls_arrive_before_next_generation_batch(monkeypatch, width, finish):
    state = _fake_streaming_session_state()
    state.args.stream_interval = 1
    state.args.reasoning_parser = "qwen4"
    state.runtime.model_type = "qwen4_moe"
    state.runtime.tokenizer = SyntheticQwen4Tokenizer()
    app = openai.create_app(state)
    parts = [
        "Plan the changes.</think>\n" + _write("a", "  one\n"),
        "\n" + _write("b", "two"),
    ]
    if finish == "length":
        parts[-1] += _write("c", "incomplete")[:-30]
    delivered = [Event(), Event()]
    arguments = ["", ""]
    headers = []
    arrived = []
    recorded = {}

    async def observe(scope, receive, send):
        # TestClient buffers its return value. Look at actual ASGI writes so
        # a final burst of correct JSON cannot pass for streaming.
        async def record(message):
            await send(message)
            for payload in _stream_payloads(message.get("body", b"").decode()):
                for choice in payload.get("choices", ()):
                    for call in choice["delta"].get("tool_calls", ()):
                        index = call["index"]
                        if "id" in call:
                            headers.append(
                                (index, call["id"], call["function"]["name"])
                            )
                        arguments[index] += call["function"]["arguments"]
                        if arguments[index].endswith("}"):
                            delivered[index].set()

        await app(scope, receive, record)

    def generate(server, prompt, **kwargs):
        emit = kwargs.pop("token_callback")
        for part, event in zip(parts, delivered):
            tokens = server.runtime.tokenizer.encode(part)
            for start in range(0, len(tokens), width):
                emit(tokens[start : start + width])
            arrived.append(event.wait(timeout=2))
        result = _fake_streaming_generation("".join(parts), finish_reason=finish)
        return result(server, prompt, **kwargs)

    monkeypatch.setattr(openai, "_run_generation", generate)
    monkeypatch.setattr(
        openai, "_record_qwen4_stored_reasoning", lambda _, **kw: recorded.update(kw)
    )
    with state.generation_executor:
        response = TestClient(observe).post(
            "/v1/chat/completions",
            headers={
                "x-mtplx-cache-mode": "bypass",
                "user-agent": "pi-coding-agent/1.0",
            },
            json={
                "stream": True,
                "messages": _tool_history_messages(),
                "tools": [_write_tool_schema()],
                "reasoning_effort": "xhigh",
            },
        )
    assert response.status_code == 200, response.text
    assert [(i, name) for i, _, name in headers] == [(0, "write"), (1, "write")]
    assert headers[0][1] != headers[1][1]
    assert [json.loads(args) for args in arguments] == [
        {"filePath": "a", "content": "  one\n"},
        {"filePath": "b", "content": "two"},
    ]
    assert arrived == [True, True]
    frames = _stream_payloads(response.text)
    assert not any(c["delta"].get("content") for f in frames for c in f["choices"])
    assert recorded["content"] == ""
    assert recorded["reasoning"] == "Plan the changes."
    assert recorded["tool_calls"] == [
        {
            "id": uid,
            "type": "function",
            "function": {"name": name, "arguments": arguments[i]},
        }
        for i, uid, name in headers
    ]
    expected = "length" if finish == "length" else "tool_calls"
    assert frames[-1]["choices"][0]["finish_reason"] == expected
    assert frames[-1]["usage"]["completion_tokens"] == sum(map(len, parts))
    assert frames[-1]["mtplx_stats"]["early_tool_cancel_used"] is False
    assert response.text.count("[DONE]") == 1


def test_guard_releases_only_a_valid_prefix_at_any_chunk_boundary():
    good = _write("f", '  "A & B"\n')
    other = _write("g", "next")
    tools = [_write_tool_schema()]

    def feed(*pieces):
        guard = openai._InitialOrphanToolControlStreamGuard()
        calls = []
        for piece in pieces:
            assert not guard.feed(piece)
            released = guard.take_qwen_calls(
                len(piece), tools=tools, tokenizer=None, retry_reasoning=None
            )
            calls.extend(openai._tool_call_arguments(c) for c in released)
        return calls

    both = good + "\n" + other
    for split in range(len(both) + 1):
        assert feed(both[:split], both[split:]) == [
            {"filePath": "f", "content": '  "A & B"\n'},
            {"filePath": "g", "content": "next"},
        ]
    for bad in (
        good[:-1],
        good.replace("=write", "=unknown"),
        good.replace("=content", "=unexpected"),
        good.replace("</parameter>", "", 1),
        good.replace("</function>", "stray text</function>"),
        "</tool_call>" + good,
        '<tool_call>{"name":"write","arguments":{}}</tool_call>',
    ):
        assert feed(bad) == []
        assert feed(good + bad, other) == feed(good)


def test_short_call_that_can_still_be_discarded_stays_held():
    guard = openai._InitialOrphanToolControlStreamGuard()
    tool = {"type": "function", "function": {"name": "read"}}
    first = (
        "<tool_call><function=read><parameter=path>a</parameter></function></tool_call>"
    )
    for piece in (first, "<tool_call><function=read><parameter=path>b"):
        assert not guard.feed(piece)
        assert not guard.take_qwen_calls(
            len(piece), tools=[tool], tokenizer=None, retry_reasoning=[]
        )
