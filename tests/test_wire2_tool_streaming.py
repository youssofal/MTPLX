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
    assert deltas[0]["id"] and deltas[0]["function"] == {"name": "write", "arguments": ""}
    pieces = [delta["function"]["arguments"] for delta in deltas[1:]]
    assert json.loads("".join(pieces)) == {"filePath": "report.txt", "content": body}
    # The call leaves while it is written, in one write a round of the model (8 letters here), never one a letter.
    assert 1 < len(pieces) <= len(_write_xml("report.txt", body)) / 8 + 1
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


class _PieceQwen4Tokenizer(SyntheticQwen4Tokenizer):
    def __init__(self, extra_pieces: list[str]) -> None:
        super().__init__()
        self._p2i = {p: 2000 + i for i, p in enumerate(extra_pieces)}
        self._i2p = {i: p for p, i in self._p2i.items()}

    def piece_id(self, piece: str) -> int:
        return self._p2i[piece]

    def decode(self, token_ids: list[int], **kwargs) -> str:
        out, raw = [], []
        for tid in token_ids:
            t = int(tid)
            if t in self._i2p:
                if raw:
                    out.append(super().decode(raw, **kwargs))
                    raw.clear()
                out.append(self._i2p[t])
            else:
                raw.append(t)
        if raw:
            out.append(super().decode(raw, **kwargs))
        return "".join(out)


@pytest.mark.parametrize("pacer_env", ["1", "0"])
def test_direct_thinking_to_write_preserves_split_reason_tags_without_presplit_coalescing(
    monkeypatch, pacer_env
):
    """R1 negative control: no pre-split coalescing before _ThinkingContentStreamSplitter."""
    monkeypatch.setenv("MTPLX_STREAM_PACER", pacer_env)
    pieces = ["<", "reason", ">", "ok", "</", "reason", ">", "\n"]
    tok = _PieceQwen4Tokenizer(pieces)
    state = _qwen4_state(tokenizer=tok)
    app = openai.create_app(state)
    prefix = "Thinking directly into write.\n<tool_call>\n<function=write>\n<parameter=filePath>\nnotes.txt\n</parameter>\n<parameter=content>\n"
    middle_text = "<reason>ok</reason>\n"
    suffix = "\n</parameter>\n</function>\n</tool_call>"
    prefix_ids, middle_ids, suffix_ids = tok.encode(prefix), [tok.piece_id(p) for p in pieces], tok.encode(suffix)

    def generate(server, prompt, **kwargs):
        emit = kwargs.pop("token_callback")
        for s in range(0, len(prefix_ids), 8):
            emit(prefix_ids[s : s + 8])
        emit(middle_ids)
        for s in range(0, len(suffix_ids), 8):
            emit(suffix_ids[s : s + 8])
        return _fake_streaming_generation(prefix + middle_text + suffix, finish_reason="stop")(server, prompt, **kwargs)

    monkeypatch.setattr(openai, "_run_generation", generate)
    monkeypatch.setattr(openai, "_record_qwen4_stored_reasoning", lambda *a, **k: None)
    with state.generation_executor:
        resp = TestClient(app).post(
            "/v1/chat/completions",
            headers={"x-mtplx-cache-mode": "bypass"},
            json={"stream": True, "messages": [{"role": "user", "content": "Write notes.txt"}], "tools": [_write_tool_schema()], "reasoning_effort": "xhigh"},
        )
    assert resp.status_code == 200, resp.text
    frames = _stream_payloads(resp.text)
    reasoning = "".join((c.get("delta") or {}).get("reasoning_content") or "" for f in frames for c in f.get("choices", ()))
    tool_args = "".join((tc.get("function") or {}).get("arguments") or "" for f in frames for c in f.get("choices", ()) for tc in (c.get("delta") or {}).get("tool_calls") or ())
    assert "ok" not in reasoning
    assert json.loads(tool_args) == {"filePath": "notes.txt", "content": middle_text}


def test_linearized_orphan_guard_close_tracking_and_embedded_close_tag():
    tools = [_write_tool_schema()]
    body = "".join(f"const x{i} = a > b && c < d; // <span>{i}</span>\n" for i in range(120))
    for xml, exp_checks, exp_body in (
        (_write_xml("src/view.tsx", body), 1, body),
        (_write_xml("tests/parser.py", 'marker = "</tool_call>"\nnext = 2\n'), 2, None),
    ):
        guard, checks, released = openai._InitialOrphanToolControlStreamGuard(), 0, []
        for s in range(0, len(xml), 4):
            piece = xml[s : s + 4]
            assert guard.feed(piece) == ""
            if guard.has_closed_tool_call:
                checks += 1
                released.extend(guard.take_qwen_calls(len(piece), tools=tools, tokenizer=None, retry_reasoning=None))
        assert checks == exp_checks
        if exp_body is None:
            assert released == []
        else:
            assert len(released) == 1 and json.loads(released[0]["function"]["arguments"])["content"] == exp_body


def test_linearized_translator_xml_json_body_and_non_xml_dialects():
    tools = [_write_tool_schema()]
    body = "  if (a < b && c > d) return '&amp;';\n" * 60
    jbody = 'tag = "</function>"\n' + ("line\n" * 40)
    cases = [
        (_write_xml("app.ts", body), {"filePath": "app.ts", "content": body}),
        ("<tool_call>\n<function=write>\n" + json.dumps({"filePath": "j.py", "content": jbody}) + "\n</function>\n</tool_call>", {"filePath": "j.py", "content": jbody}),
        ('<tool_call>{"name": "write", "arguments": ' + json.dumps({"filePath": "n.py", "content": "ok\n"}) + "}</tool_call>", {"filePath": "n.py", "content": "ok\n"}),
    ]
    for raw, expected in cases:
        tr = openai._ToolAwareContentStreamTranslator(tools=tools, argument_chunk_chars=64, tokenizer=None)
        for i in range(0, len(raw), 3):
            tr.feed("content", raw[i : i + 3])
        tr.finish()
        assert tr.has_tool_calls and len(tr.tool_calls or []) == 1
        assert json.loads(tr.tool_calls[0]["function"]["arguments"]) == expected


def test_pacer_skips_sleeps_after_silent_tool_pieces_and_preserves_visible_pacing(monkeypatch):
    real_sleep = asyncio.sleep
    counts, in_tool = {"visible": 0, "tool": 0}, {"flag": False}
    orig_feed = openai._InitialOrphanToolControlStreamGuard.feed

    def spy_feed(self, text: str) -> str:
        res = orig_feed(self, text)
        if self._mode == "orphan":
            in_tool["flag"] = True
        return res

    async def counting_sleep(delay, *a, **kw):
        counts["tool" if in_tool["flag"] else "visible"] += 1
        await real_sleep(0)

    monkeypatch.setattr(openai._InitialOrphanToolControlStreamGuard, "feed", spy_feed)
    monkeypatch.setattr(asyncio, "sleep", counting_sleep)
    full_text = ("Inspecting file contents carefully before writing.\n" * 4) + "</think>\n" + _write_xml("out.txt", "row\n" * 30)
    resp, _ = _post_stream(
        monkeypatch,
        full_text,
        body={"stream": True, "messages": _tool_history_messages(), "tools": [_write_tool_schema()], "reasoning_effort": "xhigh"},
    )
    assert resp.status_code == 200 and counts["visible"] > 0 and counts["tool"] == 0


def test_closing_tool_batch_does_not_sleep_before_emitting_on_real_pacer_clock(monkeypatch):
    """Real asyncio.sleep (no sleep(0) mock): closing tool batch flushes without (N-1)*pace_dt wait."""
    state = _qwen4_state()
    app = openai.create_app(state)
    full_text = "Ok.</think>\n" + _write_xml("fast.txt", "abc\n")
    tokens = state.runtime.tokenizer.encode(full_text)
    close_idx = len(tokens) - 8
    stamps = {"enq": 0.0, "emit": 0.0}

    async def observe(scope, receive, send):
        async def record(message):
            await send(message)
            if message.get("type") == "http.response.body" and stamps["emit"] == 0.0:
                raw = message.get("body", b"").decode("utf-8", errors="replace")
                if any((c.get("delta") or {}).get("tool_calls") for f in _stream_payloads(raw) for c in f.get("choices", ())):
                    stamps["emit"] = time.perf_counter()

        await app(scope, receive, record)

    def generate(server, prompt, **kwargs):
        emit = kwargs.pop("token_callback")
        for s in range(0, close_idx, 8):
            emit(tokens[s : min(close_idx, s + 8)])
        stamps["enq"] = time.perf_counter()
        emit(tokens[close_idx:])
        return _fake_streaming_generation(full_text, finish_reason="stop")(server, prompt, **kwargs)

    monkeypatch.setattr(openai, "_run_generation", generate)
    monkeypatch.setattr(openai, "_record_qwen4_stored_reasoning", lambda *a, **k: None)
    monkeypatch.setattr(openai, "_stream_pacer_interval", lambda pieces, gap: 0.025)
    with state.generation_executor:
        resp = TestClient(observe).post(
            "/v1/chat/completions",
            headers={"x-mtplx-cache-mode": "bypass"},
            json={"stream": True, "messages": _tool_history_messages(), "tools": [_write_tool_schema()], "reasoning_effort": "xhigh"},
        )
    assert resp.status_code == 200 and stamps["emit"] > 0.0
    assert (stamps["emit"] - stamps["enq"]) < 0.06  # 7 dead sleeps would add 175 ms
