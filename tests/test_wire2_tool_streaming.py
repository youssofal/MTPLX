"""Scoped CPU tests for Qwen4 tool-stream transport, linearization, and hold timing."""

from __future__ import annotations

import asyncio
import json
import time
from threading import Event
from types import SimpleNamespace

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


def _write_xml(path: str, content: str) -> str:
    return (
        "<tool_call>\n<function=write>\n"
        f"<parameter=filePath>\n{path}\n</parameter>\n"
        f"<parameter=content>\n{content}\n</parameter>\n"
        "</function>\n</tool_call>"
    )


def _qwen4_state(tokenizer=None):
    state = _fake_streaming_session_state()
    state.requests_completed = 0
    state.args.stream_interval = 1
    state.args.reasoning_parser = "qwen4"
    state.runtime.model_type = "qwen4_moe"
    state.runtime.tokenizer = tokenizer or SyntheticQwen4Tokenizer()
    return state


def _named_sse_events(raw: str) -> list[tuple[str, dict]]:
    out, event_name = [], ""
    for line in raw.splitlines():
        if line.startswith("event: "):
            event_name = line[7:].strip()
        elif line.startswith("data: "):
            try:
                out.append((event_name, json.loads(line[6:])))
            except json.JSONDecodeError:
                pass
    return out


def _post_stream(
    monkeypatch,
    full_text: str,
    *,
    body: dict,
    endpoint: str = "/v1/chat/completions",
    headers: dict | None = None,
    width: int = 8,
    tokenizer=None,
    on_body=None,
    pause_after_tok: int | None = None,
    pause_event: Event | None = None,
):
    state = _qwen4_state(tokenizer=tokenizer)
    app = openai.create_app(state)
    tokens = state.runtime.tokenizer.encode(full_text)
    hit_early = {"flag": False}

    async def observe(scope, receive, send):
        async def record(message):
            await send(message)
            if on_body is not None and message.get("type") == "http.response.body":
                on_body(message.get("body", b"").decode("utf-8", errors="replace"))

        await app(scope, receive, record)

    def generate(server, prompt, **kwargs):
        emit = kwargs.pop("token_callback")
        checked = False
        for start in range(0, len(tokens), width):
            end = min(len(tokens), start + width)
            emit(tokens[start:end])
            if pause_after_tok is not None and pause_event is not None and not checked and end >= pause_after_tok:
                checked = True
                hit_early["flag"] = pause_event.wait(timeout=0.08)
        return _fake_streaming_generation(full_text, finish_reason="stop")(
            server, prompt, **kwargs
        )

    monkeypatch.setattr(openai, "_run_generation", generate)
    monkeypatch.setattr(openai, "_record_qwen4_stored_reasoning", lambda *a, **k: None)
    with state.generation_executor:
        resp = TestClient(observe).post(
            endpoint,
            headers=headers or {"x-mtplx-cache-mode": "bypass"},
            json=body,
        )
    return resp, hit_early["flag"]


@pytest.mark.parametrize("extra_req", [{"parallel_tool_calls": False}, {"tool_choice": "required"}])
def test_final_tool_argument_batching_avoids_one_char_sse_burst(monkeypatch, extra_req):
    body = "".join(f"line-{i:04d} = a < b && c > d\n" for i in range(40))
    resp, _ = _post_stream(
        monkeypatch,
        "Check file.</think>\n" + _write_xml("report.txt", body),
        body={
            "stream": True,
            "messages": _tool_history_messages(),
            "tools": [_write_tool_schema()],
            "reasoning_effort": "xhigh",
            **extra_req,
        },
    )
    assert resp.status_code == 200, resp.text
    frames = _stream_payloads(resp.text)
    deltas = [
        tc
        for f in frames
        for ch in f.get("choices", ())
        for tc in (ch.get("delta") or {}).get("tool_calls") or ()
    ]
    assert len(deltas) == 2 and deltas[0]["id"] and deltas[0]["function"] == {"name": "write", "arguments": ""}
    assert json.loads(deltas[1]["function"]["arguments"]) == {"filePath": "report.txt", "content": body}
    assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("endpoint", ["/v1/responses", "/v1/messages", "/v1/chat/completions"])
def test_required_and_non_chat_endpoints_keep_parent_guard_gate_and_batch_final_args(
    monkeypatch, endpoint
):
    """R1 negative control: parent stream_guarded_calls gate stays off on required/responses/messages."""
    optional_schema = {
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "additionalProperties": False,
    }
    first = "<tool_call>\n<function=ping>\n<parameter=bogus>\ntwo words\n</parameter>\n</function>\n</tool_call>"
    second = "<tool_call>\n<function=ping>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>"
    full_text = "Plan.</think>\n" + first + "\n" + second
    tok = SyntheticQwen4Tokenizer()
    early_seen = Event()

    def on_body(raw: str) -> None:
        if endpoint == "/v1/chat/completions":
            if any((c.get("delta") or {}).get("tool_calls") for f in _stream_payloads(raw) for c in f.get("choices", ())):
                early_seen.set()
            return
        for ev, p in _named_sse_events(raw):
            if ev == "response.function_call_arguments.delta" or (
                ev == "content_block_delta" and (p.get("delta") or {}).get("type") == "input_json_delta"
            ):
                early_seen.set()

    if endpoint == "/v1/responses":
        body = {
            "model": "default", "stream": True, "tool_choice": "auto",
            "tools": [{"type": "function", "name": "ping", "description": "Ping", "parameters": optional_schema}],
            "input": [
                {"role": "user", "content": "ping"},
                {"type": "function_call", "call_id": "call_prev", "name": "ping", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_prev", "output": "ok"},
            ],
        }
    elif endpoint == "/v1/messages":
        body = {
            "model": "default", "max_tokens": 512, "stream": True, "tool_choice": {"type": "auto"},
            "tools": [{"name": "ping", "description": "Ping", "input_schema": optional_schema}],
            "messages": [
                {"role": "user", "content": "ping"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": "call_prev", "name": "ping", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_prev", "content": "ok"}]},
            ],
        }
    else:
        body = {
            "stream": True, "messages": _tool_history_messages(), "tool_choice": "required",
            "reasoning_effort": "xhigh",
            "tools": [{"type": "function", "function": {"name": "ping", "description": "Ping", "parameters": optional_schema}}],
        }

    resp, released_early = _post_stream(
        monkeypatch,
        full_text,
        body=body,
        endpoint=endpoint,
        tokenizer=tok,
        on_body=on_body,
        pause_after_tok=len(tok.encode("Plan.</think>\n" + first)),
        pause_event=early_seen,
    )
    assert resp.status_code == 200, resp.text
    assert released_early is False
    if endpoint == "/v1/chat/completions":
        deltas = [tc for f in _stream_payloads(resp.text) for c in f.get("choices", ()) for tc in (c.get("delta") or {}).get("tool_calls") or ()]
        assert len(deltas) == 4 and [tc["index"] for tc in deltas if "id" in tc] == [0, 1]
    elif endpoint == "/v1/responses":
        assert len([p for ev, p in _named_sse_events(resp.text) if ev == "response.function_call_arguments.delta"]) == 2
    else:
        assert len([p for ev, p in _named_sse_events(resp.text) if ev == "content_block_delta" and (p.get("delta") or {}).get("type") == "input_json_delta"]) == 2


def test_trailing_reconciled_tool_call_arguments_batched_with_index_and_unique_id(monkeypatch):
    call0 = _write_xml("a.py", "print(1)\n")
    call1_body = "x = 1\n" * 30
    call1 = '<tool_call>{"name": "write", "arguments": ' + json.dumps({"filePath": "b.py", "content": call1_body}) + "}</tool_call>"
    resp, _ = _post_stream(
        monkeypatch,
        "Plan.</think>\n" + call0 + "\n" + call1,
        body={
            "stream": True,
            "messages": _tool_history_messages(),
            "tools": [_write_tool_schema()],
            "reasoning_effort": "xhigh",
        },
    )
    assert resp.status_code == 200, resp.text
    deltas = [tc for f in _stream_payloads(resp.text) for c in f.get("choices", ()) for tc in (c.get("delta") or {}).get("tool_calls") or ()]
    headers = [tc for tc in deltas if "id" in tc]
    assert [h["index"] for h in headers] == [0, 1] and headers[0]["id"] != headers[1]["id"]
    call1_args = [tc["function"]["arguments"] for tc in deltas if tc["index"] == 1 and tc["function"].get("arguments")]
    assert len(call1_args) == 1 and json.loads(call1_args[0]) == {"filePath": "b.py", "content": call1_body}
