"""The arguments of a tool call leave while the model writes them (mtplx/server/live_calls.py)."""

from __future__ import annotations

import json
import random
import re
from threading import Event
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from mtplx.models.inkling.protocol import Channels, completion_text
from mtplx.server import openai as oa
from mtplx.server.call_ids import arguments_as_written, begun_before_orders, id_with_first_arguments
from mtplx.server.live_calls import ENOUGH_LETTERS, JsonText
from mtplx.server.omlx_bridge.tool_calling import value_ends_itself
from tests.test_server_openai import (
    _fake_streaming_generation,
    _fake_streaming_session_state,
    _stream_payloads,
)
from tests.test_w3a_server_e2e import SyntheticQwen4Tokenizer

TEXT = {"type": "string"}


def _tool(name, required=(), **properties):
    schema = {"type": "object", "properties": properties, "required": list(required)}
    return {"type": "function", "function": {"name": name, "parameters": schema}}


TOOLS = [
    _tool("write", ("path", "content"), path=TEXT, content=TEXT),
    _tool("edit", ("path", "edits"), path=TEXT, edits={"type": "array"}),
    _tool("run", ("command",), command=TEXT, note={"type": ["string", "null"]}, timeout={"type": "number"}),
    _tool("pick", (), mode={"type": "string", "enum": ["a", "b"]}, free={}, text=TEXT),
]
PAGE = "<html>\n" + "".join(f'  <p class="x">line {i} &amp; more\t\\n é 🚀</p>\n' for i in range(12)) + "</html>\n"


def _call(name, *arguments):
    return (
        f"<tool_call>\n<function={name}>\n"
        + "".join(
            f"<parameter={key}>\n{value if isinstance(value, str) else json.dumps(value)}\n</parameter>\n"
            for key, value in arguments
        )
        + "</function>\n</tool_call>"
    )


def _nano_call(name, *arguments, **how):
    return f"[TOOL_CALLS]{name}[CALL_ID]abcDEF123[ARGS]" + json.dumps(dict(arguments), **how)


def _json_call(name, *arguments, **how):
    body = json.dumps(dict(arguments), **how)
    return f'<tool_call>\n{{"name": "{name}", "arguments": {body}}}\n</tool_call>'


def _read(text, live=True, step=5, tools=TOOLS, **more):
    """(translator, pieces of each call's arguments, letters read when the first of them left, visible text)"""
    reader = oa._ToolAwareContentStreamTranslator(tools=tools, argument_chunk_chars=1, live_arguments=live, **more)
    pieces, shown, first = {}, "", None
    for at in range(0, len(text) + step, step):
        deltas = reader.feed("content", text[at : at + step]) if at < len(text) else reader.finish()
        for delta in deltas:
            shown += delta.get("content") or ""
            for call in delta.get("tool_calls") or ():
                first = min(at + step, len(text)) if first is None else first
                pieces.setdefault(call["index"], []).append(call["function"].get("arguments") or "")
    return reader, pieces, first, shown


@pytest.mark.parametrize("step", [1, 3, 17, 5000])
@pytest.mark.parametrize(
    "call",
    [
        _call("write", ("path", "a.html"), ("content", PAGE)),
        _call("write", ("content", PAGE), ("path", "a.html")),
        _call("write", ("path", "a.py"), ("content", "\n\n" + "    x = 1\n" * 20 + "\n\n")),
        _call("run", ("command", "cd /a && " + "echo b; " * 20), ("timeout", 2.50), ("note", "no\n")),
        _call("edit", ("path", "a"), ("edits", [{"oldText": PAGE, "newText": "ü\u2028\x07/"}, {"n": [1, 2.0, None, {}]}] * 2)),
        _call("edit", ("path", "a"), ("edits", json.dumps(json.dumps([{"oldText": PAGE}])))),
        _call("write", ("path", "a"), ("content", "text </tool_call> and </function> and <parameter=path> " * 4)),
        _call("run", ("command", "a &amp;&amp; b " * 20)),
        _call("run", ("command", "a &amp;&amp; b " * 20 + "&& c")),
        _call("write", ("path", "a"), ("content", "<string>" + "wrapped " * 20 + "</string>")),
        _call("write", ("path", "a"), ("content", "&lt;string&gt;" + "wrapped " * 20 + "&lt;/string&gt;")),
        _call("write", ("content", "x " * 80), ("Path", "a")),
        _call("write", ("content", "x " * 80), ("paths", "a")),
        _call("pick", ("mode", "a"), ("free", "[1, 2]"), ("text", "x " * 80), ("free2", "7")),
    ],
)
def test_the_pieces_put_together_are_the_arguments(call, step):
    whole, before, _, _ = _read("I do it.\n\n" + call, live=False, step=step)
    reader, pieces, _, shown = _read("I do it.\n\n" + call, step=step)
    assert whole.tool_calls and before.keys() == pieces.keys() == {0}
    finished = whole.tool_calls[0]["function"]
    assert "".join(pieces[0]) == "".join(before[0]) == finished["arguments"]
    assert [c["function"] for c in reader.tool_calls] == [finished]
    assert shown.strip() == "I do it." and not reader.call_left_open


def test_random_calls_read_the_same_live_and_whole():
    pick = random.Random(5)
    bits = ["words here ", "x = 1\n", "a < b ", "a &amp; b ", "&lt;b&gt; ", "R&D ", '"q" ', "\\n ", "</par", "<string>", "\n", "é🚀", "</tool_call>", "&", "<"]
    for _ in range(400):
        text = lambda: "".join(pick.choice(bits) for _ in range(pick.randrange(1, 40)))  # noqa: E731
        arguments = pick.choice(
            [
                ("write", [("path", "a"), ("content", text())]),
                ("edit", [("path", text()), ("edits", [{"oldText": text(), "n": pick.choice([1, 1e30, True])}])]),
                ("run", [("command", text()), ("timeout", 3), ("note", text())]),
            ]
        )
        call, step = _call(arguments[0], *arguments[1]), pick.randrange(1, 30)
        whole, _, _, _ = _read(call, live=False, step=step)
        reader, pieces, _, _ = _read(call, step=step)
        assert [c["function"] for c in reader.tool_calls] == [c["function"] for c in whole.tool_calls]
        assert "".join(pieces[0]) == whole.tool_calls[0]["function"]["arguments"]


@pytest.mark.parametrize("step", [1, 7, 5000])
@pytest.mark.parametrize("how", [{}, {"ensure_ascii": False, "indent": 2}, {"separators": (",", ":")}])
@pytest.mark.parametrize(
    "call",
    [
        ("write", ("path", "a.html"), ("content", PAGE)),
        ("edit", ("path", "a"), ("edits", [{"oldText": PAGE, "n": [1, 2.0, None, {}]}] * 2)),
        ("run", ("command", "echo [TOOL_CALLS]b[ARGS]{}; " * 9), ("timeout", 2.5), ("note", None)),
        ("write", ("path", "a"), ("content", "a &amp; b <string>" + "x " * 80)),
        ("pick", ("mode", "a"), ("free", [1, 2]), ("text", "x " * 80)),
        ("run", ("command", "x " * 80), ("timeout", "3")),
    ],
)
def test_the_pieces_of_a_nano_call_put_together_are_the_arguments(call, how, step):
    text = "I do it." + _nano_call(*call, **how) + _nano_call("write", ("path", "b"), ("content", "second"))
    whole, before, _, _ = _read(text, live=False, step=step, mistral_tool_codec=True)
    reader, pieces, _, shown = _read(text, step=step, mistral_tool_codec=True)
    assert len(whole.tool_calls) == 2 and before.keys() == pieces.keys() == {0, 1}
    assert [c["function"] for c in reader.tool_calls] == [c["function"] for c in whole.tool_calls]
    assert ["".join(pieces[i]) for i in (0, 1)] == [c["function"]["arguments"] for c in whole.tool_calls]
    assert shown == "I do it." and not reader.call_left_open


@pytest.mark.parametrize("step", [1, 7, 5000])
@pytest.mark.parametrize("how", [{}, {"ensure_ascii": False, "indent": 2}])
@pytest.mark.parametrize(
    "call",
    [
        ("write", ("path", "a.html"), ("content", PAGE)),
        ("edit", ("path", "a"), ("edits", [{"oldText": PAGE, "n": [1, 2.0, None, {}]}] * 2)),
        ("write", ("path", "a"), ("content", "text </tool_call> and <function=run> and <tool_call> " * 4)),
        ("run", ("command", "x " * 80), ("timeout", "3")),
        ("run", ("command", "ls")),
        ("pick",),
    ],
)
def test_the_pieces_of_a_json_call_put_together_are_the_arguments(call, how, step):
    name, *arguments = call
    text = "I do it.\n\n" + _json_call(name, *arguments, **how) + "\n" + _json_call("write", ("path", "b"), ("content", "second"))
    reader, pieces, _, shown = _read(text, step=step)
    wanted = [{**dict(arguments), "timeout": 3} if ("timeout", "3") in arguments else dict(arguments), {"path": "b", "content": "second"}]
    assert ["".join(pieces[i]) for i in (0, 1)] == [oa._json_object_string(w, context="") for w in wanted]
    assert [c["function"]["arguments"] for c in reader.tool_calls] == ["".join(pieces[i]) for i in (0, 1)]
    assert shown.strip() == "I do it." and not reader.call_left_open


@pytest.mark.parametrize("cut", [None, 700])
def test_inklings_calls_flow_through_its_channels(cut):
    """Its calls are JSON between control tokens. They used to wait there for their end."""
    names = {}
    tokens = SimpleNamespace(convert_tokens_to_ids=lambda text: names.setdefault(text, 300 + len(names)))
    channels = Channels(tokens, live=True)
    call = json.dumps({"name": "write", "args": {"path": "a", "content": PAGE}}, ensure_ascii=False).encode()
    control = lambda name: names[f"<|{name}|>"]  # noqa: E731
    ids = [control("message_model"), *b"write", control("content_invoke_tool_json"), *call[:cut]]
    ids += [] if cut else [control("end_message")]
    reader = oa._ToolAwareContentStreamTranslator(tools=TOOLS, argument_chunk_chars=1, live_arguments=True)
    decode, pieces, first = (lambda ids: bytes(ids).decode("latin-1")), [], None
    for at in range(0, len(ids) + 9, 9):
        text = channels.feed(ids[at : at + 9], decode, str) if at < len(ids) else channels.finish(str)
        for delta in reader.feed("content", text) + (reader.finish() if at >= len(ids) else []):
            assert "content" not in delta
            first = first or at
            pieces += [c["function"].get("arguments") or "" for c in delta["tool_calls"]]
    want = oa._json_object_string({"path": "a", "content": PAGE.encode().decode("latin-1")}, context="")
    assert first < 200 and want.startswith("".join(pieces))
    assert reader.call_left_open == bool(cut) and ("".join(pieces) == want) == (not cut)


@pytest.mark.parametrize("step", [1, 7, 40, 100, 5000])
@pytest.mark.parametrize(
    "call",
    [
        _call("edit", ("path", "a"), ("edits", '[{"newText": "' + "one " * 30 + '", "newText": "' + "two " * 30 + '"}]')),
        _call("edit", ("path", "a"), ("edits", '[{"newText": "' + "one " * 30 + '", "newText": "two &lt;b&gt; &amp;&amp;"}]')),
        _call("edit", ("path", "a" * 70), ("edits", [{"oldText": PAGE}]), ("path", "b")),
        _call("write", ("content", "one " * 30), ("content", "two " * 30), ("path", "a")),
        '<tool_call>{"name": "edit", "arguments": {"path": "a", "edits": [{"n": "' + "one " * 30 + '", "n": "two"}]}}</tool_call>',
    ],
)
def test_a_name_written_twice_stands_twice_and_means_the_later_one(call, step):
    """The first one has left when the second comes. Every reader of JSON takes the later one, as the finished call does."""
    whole, _, _, _ = _read(call, live=False, step=step)
    reader, pieces, _, _ = _read(call, step=step)
    assert whole.tool_calls and not reader.call_left_open
    assert json.loads("".join(pieces[0])) == json.loads(whole.tool_calls[0]["function"]["arguments"])
    assert [c["function"] for c in reader.tool_calls] == [c["function"] for c in whole.tool_calls]


def _left_after(call, **more):
    """How much of a call was written when its first piece left, 0 to 1."""
    _, _, first, _ = _read(call, step=1, **more)
    return first / len(call)


def test_a_json_call_leaves_early_and_stays_open_when_it_breaks_off():
    call = _json_call("write", ("path", "a"), ("content", "plain words, " * 60))
    assert _left_after(call) < 0.25
    reader, _, _, shown = _read(call[:500])
    assert reader.call_left_open and not reader.tool_calls and shown == ""


def test_a_nano_call_waits_until_complete_and_sends_none_when_it_breaks_off():
    call = _nano_call("write", ("path", "a"), ("content", "plain words, " * 60))
    assert _left_after(call, mistral_tool_codec=True) == 1
    reader, pieces, _, shown = _read(call[:500], mistral_tool_codec=True)
    assert not reader.call_left_open and not reader.tool_calls and not pieces and shown == ""


def test_texts_and_lists_leave_early_and_what_may_still_change_waits():
    long = "plain words, " * 60
    assert _left_after(_call("write", ("path", "a"), ("content", long))) < 0.2
    assert _left_after(_call("edit", ("path", "a"), ("edits", [{"oldText": long}]))) < 0.2
    for waits in [
        _call("run", ("command", "&amp; " + "words " * 100)),
        _call("write", ("path", "a"), ("content", f"<string>{long}</string>")),
        _call("write", ("Path", "a"), ("content", long)),
        _call("pick", ("free", long)),
        _call("nobody_knows_it", ("content", long)),
    ]:
        assert _left_after(waits) > 0.9


NO_SCHEMAS = [
    None, True, 5, "text", [], {},
    *({"type": kind} for kind in (5, None, "text", [], [5], ["string", 5], [["string"]], [{"a": 1}], {"a": 1})),
    *({"type": "string", "enum": odd} for odd in (5, [], {"a": 1})),
    *({way: odd} for way in ("anyOf", "oneOf") for odd in (5, True, "text", {"a": 1}, [], [5, None], [{"type": [["string"]]}], [{"anyOf": [{"type": "string"}]}])),
    *({"$ref": odd} for odd in (5, "#/nowhere", None)),
    *({"type": "string", way: []} for way in ("anyOf", "oneOf")),
]


@pytest.mark.parametrize("odd", NO_SCHEMAS, ids=json.dumps)
def test_what_is_no_schema_breaks_no_call(odd):
    """A client sends what it likes as a tool's schema. Its call arrives as it does when it is read whole."""
    for parameters in ({"type": "object", "properties": {"path": TEXT, "content": odd}}, {"type": "object", "properties": odd}, odd):
        tools = [{"type": "function", "function": {"name": "write", "parameters": parameters}}]
        assert not value_ends_itself(tools, tool_name="write", parameter_name="content")
        for value in (PAGE, [{"line": line} for line in PAGE.splitlines()], 12345):
            arguments = ("write", ("path", "a.html"), ("content", value))
            for call in (_call(*arguments), _call(*arguments).replace("\n</parameter>", "", 1), _nano_call(*arguments), _json_call(*arguments)):
                for step in (3, 5000):
                    live, whole = (_read(call, live=way, step=step, tools=tools) for way in (True, False))
                    assert {k: "".join(p) for k, p in live[1].items()} == {k: "".join(p) for k, p in whole[1].items()} and live[3] == whole[3]


def test_a_short_call_leaves_whole_with_the_order_of_all_its_arguments():
    reader, pieces, first, _ = _read(call := _call("run", ("note", "n"), ("command", "ls -la")), step=1)
    assert first == len(call) and len(pieces[0]) == 2  # its name, its arguments
    assert reader.tool_calls[0]["id"].endswith("_ba")


def test_a_call_in_a_code_block_may_be_an_example_and_waits():
    call = _call("write", ("path", "a"), ("content", "words " * 60))
    _, _, first, _ = _read(text := "It looks so:\n```xml\n" + call, step=1)
    assert first == len(text)


@pytest.mark.parametrize("json_text", ['{"a": [1, 2.50, 1E5, true, null, "\\u00e9\\ud83d\\ude80\\/\\n"], "b" : {}, "c":[ ]}', "[]", " [ [ ] , { } ] ", '"x"'])
def test_json_is_rewritten_as_the_finished_call_has_it(json_text):
    for step in (1, 2, 7, 99):
        reader = JsonText()
        out = "".join(reader.feed(json_text[at : at + step]) for at in range(0, len(json_text), step))
        assert out == json.dumps(json.loads(json_text), ensure_ascii=False, separators=(",", ":"))
        assert reader.done and not reader.broken


@pytest.mark.parametrize("json_text", ["[1,]", "[1 2]", '{"a" 1}', "{1:2}", '["a\nb"]', '["\\q"]', "[1}", "]", "[tru]"])
def test_what_is_no_json_is_noticed(json_text):
    reader = JsonText()
    for letter in json_text + " ":
        reader.feed(letter)
    assert reader.broken and not reader.done


# --- through the server's routes


def _ask(route, name, properties, later, more=None):
    schema = {"type": "object", "properties": properties}
    if route == "messages":
        said = [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": name, "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}]},
        ]
        body = {"max_tokens": 9000, "tools": [{"name": name, "input_schema": schema}]}
    elif route == "responses":
        said = [
            {"type": "function_call", "call_id": "c1", "name": name, "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ]
        custom = {"type": "custom", "name": name, "description": "d", "format": {"type": "text"}}
        body = {"tools": [custom if name == "apply_patch" else {"type": "function", "name": name, "parameters": schema}]}
    else:
        call = {"id": "c1", "type": "function", "function": {"name": name, "arguments": "{}"}}
        said = [{"role": "assistant", "content": "", "tool_calls": [call]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
        body = {"tools": [{"type": "function", "function": {"name": name, "parameters": schema}}]}
    turns = [{"role": "user", "content": "Do it."}, *(said if later else ())]
    where = {"chat": "/v1/chat/completions", "messages": "/v1/messages", "responses": "/v1/responses"}[route]
    return where, {**body, "stream": True, "input" if route == "responses" else "messages": turns, **(more or {})}


class _Client:
    """What a client has read so far."""

    def __init__(self):
        self.pieces, self.names, self.ids, self.text, self.end, self.done = "", [], [], "", None, []

    def read(self, sse):
        for event in _stream_payloads(sse):
            for choice in event.get("choices") or ():
                self.text += choice["delta"].get("content") or ""
                self.end = choice.get("finish_reason") or self.end
                for call in choice["delta"].get("tool_calls") or ():
                    self._begin(call["function"].get("name"), call.get("id"))
                    self.pieces += call["function"].get("arguments") or ""
            kind, item = event.get("type"), event.get("item") or event.get("content_block") or {}
            if kind == "content_block_start" and item["type"] == "tool_use":
                self._begin(item["name"], item["id"])
            if kind == "response.output_item.added" and item["type"] != "message":
                self._begin(item["name"], item["call_id"])
            if kind == "content_block_delta":
                self.pieces += event["delta"].get("partial_json", "")
                self.text += event["delta"].get("text", "")
            if kind in ("response.function_call_arguments.delta", "response.custom_tool_call_input.delta"):
                self.pieces += event["delta"]
            if kind == "response.output_text.delta":
                self.text += event["delta"]
            if kind == "response.output_item.done" and item["type"] != "message":
                self.done.append(item.get("arguments", item.get("input")))
            if kind == "message_delta":
                self.end = event["delta"]["stop_reason"]
            if kind in ("response.completed", "response.incomplete"):
                self.end = kind

    def _begin(self, name, call_id):
        if name:
            self.names.append(name)
            self.ids.append(call_id)


class _InklingTokenizer(SyntheticQwen4Tokenizer):
    """Its control tokens are ids of their own, as in the pack."""

    inkling_protocol = True
    NAMES = ("message_model", "content_text", "content_thinking", "content_invoke_tool_json", "content_invoke_tool_text", "end_message", "content_model_end_sampling")

    def convert_tokens_to_ids(self, token):
        return 9000 + self.NAMES.index(token[2:-2])

    def encode(self, text, **more):
        ids = []
        for piece in re.split(r"(<\|\w+\|>)", text):
            ids += [self.convert_tokens_to_ids(piece)] if piece[2:-2] in self.NAMES else super().encode(piece, **more)
        return ids


# reasoning parser, model type, tokenizer
FAMILIES = {
    "qwen4": ("qwen4", "qwen4_moe", SyntheticQwen4Tokenizer),
    "nano": ("mistral_think", "mistral", SyntheticQwen4Tokenizer),
    "gemma": ("gemma4", "gemma4", SyntheticQwen4Tokenizer),
    "inkling": ("qwen3", "inkling2", _InklingTokenizer),
}


def _served(monkeypatch, request, parts, *, ending="stop", needs=64, family="qwen4", wait_timeout=60):
    """The answer in ``parts``; each is written only once the client has got ``needs`` letters of the part before it."""
    state = _fake_streaming_session_state()
    state.args.stream_interval = 1
    state.args.reasoning_parser, state.runtime.model_type, tokenizer = FAMILIES[family]
    state.runtime.tokenizer = tokenizer = tokenizer()
    client, arrived, heard = _Client(), Event(), []
    app = oa.create_app(state)

    async def observe(scope, receive, send):
        async def record(message):
            await send(message)
            before = len(client.pieces)
            client.read(message.get("body", b"").decode())
            if len(client.pieces) > before and len(client.pieces) >= needs * (len(heard) + 1):
                arrived.set()

        await app(scope, receive, record)

    def generate(server, prompt, **kwargs):
        emit = kwargs.pop("token_callback")
        for number, part in enumerate(parts):
            ids = tokenizer.encode(part)
            for at in range(0, len(ids), 9):
                emit(ids[at : at + 9])
            if number < len(parts) - 1:
                heard.append(arrived.wait(timeout=wait_timeout))
                arrived.clear()
        text = "".join(parts)
        if family == "inkling":
            text = completion_text(tokenizer, tokenizer.encode(text))
        return _fake_streaming_generation(text, finish_reason=ending)(server, prompt, **kwargs)

    monkeypatch.setattr(oa, "_run_generation", generate)
    monkeypatch.setattr(oa, "_record_qwen4_stored_reasoning", lambda *a, **k: None)
    if family != "qwen4":
        monkeypatch.setattr(oa, "_encode_messages", lambda *a, **k: [1, 2, 3])
    with state.generation_executor:
        response = TestClient(observe).post(request[0], headers={"x-mtplx-cache-mode": "bypass"}, json=request[1])
    assert response.status_code == 200, response.text
    return client, heard


WAYS = [
    ("chat", "write", ("path", "a.html"), ("content", PAGE)),
    ("messages", "write", ("path", "a.html"), ("content", PAGE)),
    ("responses", "write", ("path", "a.html"), ("content", PAGE)),
    ("responses", "apply_patch", ("input", PAGE)),
]
IDS = ["chat", "messages", "responses", "codex patch"]


def _properties(arguments):
    return {key: TEXT for key, _ in arguments}


@pytest.mark.parametrize("later", [False, True], ids=["first turn", "after a tool"])
@pytest.mark.parametrize("way", WAYS, ids=IDS)
def test_a_client_reads_the_file_while_it_is_written(monkeypatch, way, later):
    route, name, *arguments = way
    text = "I plan.\nThen I write.</think>\n" + _call(name, *arguments)
    middle = text.index("line 9")
    client, heard = _served(monkeypatch, _ask(route, name, _properties(arguments), later), [text[:middle], text[middle:]])
    assert heard == [True]  # the model wrote the second half after the client had read of the first
    want = dict(arguments)
    assert client.pieces == (want["input"] if name == "apply_patch" else oa._json_object_string(want, context=""))
    assert client.names == [name] and client.text == ""
    assert client.end in ("tool_calls", "tool_use", "response.completed")
    assert client.done == ([client.pieces] if route == "responses" else [])


def _as_the_family_writes(family, name, *arguments):
    if family == "nano":
        return "[THINK]I plan.[/THINK]" + _nano_call(name, *arguments)
    if family == "gemma":  # our own prompt asks it for the XML form
        return "<|channel>thought\nI plan.<channel|>" + _call(name, *arguments)
    call = json.dumps({"name": name, "args": dict(arguments)}, ensure_ascii=False)
    return f"<|content_thinking|>I plan.<|end_message|><|message_model|>{name}<|content_invoke_tool_json|>{call}<|end_message|>"


@pytest.mark.parametrize("later", [False, True], ids=["first turn", "after a tool"])
@pytest.mark.parametrize("way", WAYS[:3], ids=IDS[:3])
@pytest.mark.parametrize("family", ["nano", "gemma", "inkling"])
def test_a_client_reads_the_file_that_other_families_write(monkeypatch, family, way, later):
    route, name, *arguments = way
    text = _as_the_family_writes(family, name, *arguments)
    middle = text.index("line 9")
    request = _ask(route, name, _properties(arguments), later)
    # Nano sends complete validated arguments, not an irrevocable partial call.
    # Other model-family live argument behaviour is unchanged.
    client, heard = _served(
        monkeypatch, request, [text[:middle], text[middle:]], family=family,
        wait_timeout=0.1 if family == "nano" else 60,
    )
    assert heard == [family != "nano"] and client.names == [name] and client.text == ""
    assert client.pieces == oa._json_object_string(dict(arguments), context="")
    assert client.end in ("tool_calls", "tool_use", "response.completed")


@pytest.mark.parametrize("ending", ["length", "stop"])
@pytest.mark.parametrize("later", [False, True], ids=["first turn", "after a tool"])
@pytest.mark.parametrize("way", WAYS, ids=IDS)
def test_a_call_that_breaks_off_is_never_run(monkeypatch, way, later, ending):
    """Its pieces are the beginning of the arguments, the answer ends as one that was cut, and nothing of it is shown
    as text. Pi, OpenCode and Claude Code run no call of an answer that ends so, and the model writes it again.
    Codex ends its whole turn at such an answer. When the model itself stopped inside the call, Codex gets it as it is:
    arguments that are no JSON, or a patch without its end, it refuses, and the model writes it again there too."""
    route, name, *arguments = way
    text = "I plan.\nThen I write.</think>\n" + _call(name, *arguments)
    middle, cut = text.index("line 9"), text.index("line 11")
    request = _ask(route, name, _properties(arguments), later)
    client, _ = _served(monkeypatch, request, [text[:middle], text[middle:cut]], ending=ending)
    want = dict(arguments)
    want = want["input"] if name == "apply_patch" else oa._json_object_string(want, context="")
    assert ENOUGH_LETTERS < len(client.pieces) < len(want) and want.startswith(client.pieces)
    assert client.names == [name] and client.text == ""
    refused_by_codex = route == "responses" and ending == "stop"
    assert client.done == ([client.pieces] if refused_by_codex else [])
    assert client.end == ("response.completed" if refused_by_codex else {"chat": "length", "messages": "max_tokens", "responses": "response.incomplete"}[route])


@pytest.mark.parametrize("own", ["<think>", "</think>", "<think>\\nplan\\n</think>", "<|im_end|>", "<reasoning>", "<tool_call></tool_call>"])
@pytest.mark.parametrize("way", WAYS, ids=IDS)
def test_a_file_that_holds_the_models_own_tags_is_written_as_it_is(monkeypatch, way, own):
    """Read as the model's own, "<think>" in a file swallowed the call, and the other tags were cut out of the file."""
    route, name, (key, _), *more = way
    file = "".join(f"line {i}\n" for i in range(9)) + f"tag = '{own}'\n" + "the end\n" * 9
    arguments = [(key, file)] if not more else [(key, "a.py"), (more[0][0], file)]
    text = "I plan.</think>\n" + _call(name, *arguments)
    client, _ = _served(monkeypatch, _ask(route, name, _properties(arguments), False), [text])
    assert client.pieces == (file if name == "apply_patch" else oa._json_object_string(dict(arguments), context=""))
    assert client.names == [name] and client.text == "" and client.end in ("tool_calls", "tool_use", "response.completed")


def test_a_call_written_down_in_the_thinking_ends_no_thinking():
    """Only behind the thinking is an argument a file. One begun in it and never ended must not hide "</think>"."""
    splitter = oa._ThinkingContentStreamSplitter(thinking_enabled=True, allow_midline_tool_call_exit=True)
    text = "It looks like `<function=write>\n<parameter=content>` and so on.</think>Done: <b>.</b>"
    pieces = [piece for at in range(0, len(text), 5) for piece in splitter.feed(text[at : at + 5])] + splitter.finish()
    assert "".join(t for kind, t in pieces if kind == "content") == "Done: <b>.</b>"


def test_a_chat_that_holds_half_a_call_goes_on():
    """The five coding agents drop a call that broke off. Frameworks that keep the letters as they came send them back."""
    half = '{"path":"a.html","content":"<html>\\n  <p>one'
    for sent, shown in ((half, {"raw": half}), (half + '"}', json.loads(half + '"}')), ("", {})):
        call = {"id": "c1", "type": "function", "function": {"name": "write", "arguments": sent}}
        message = oa.ChatMessage(role="assistant", content="", tool_calls=[call])
        turn = oa._message_to_template_dict(message, strip_assistant_reasoning_history=False)
        assert turn["tool_calls"][0]["function"] == {"name": "write", "arguments": shown}


def test_a_second_long_call_after_a_tool_goes_on_with_the_numbering(monkeypatch):
    short, long = _call("write", ("path", "a"), ("content", "one")), _call("write", ("path", "b"), ("content", PAGE))
    text = "I plan.\nTwo files.</think>\n" + short + "\n" + long
    middle = text.index("line 9")
    client, heard = _served(monkeypatch, _ask("chat", "write", _properties(WAYS[0][2:]), True), [text[:middle], text[middle:]])
    assert heard == [True] and client.names == ["write", "write"] and len(set(client.ids)) == 2
    assert client.pieces == '{"path":"a","content":"one"}' + oa._json_object_string({"path": "b", "content": PAGE}, context="")


def test_one_call_at_a_time_and_stop_words(monkeypatch):
    long = _call("write", ("path", "a"), ("content", PAGE))
    asked = lambda **more: _ask("chat", "write", _properties(WAYS[0][2:]), False, more)  # noqa: E731
    client, _ = _served(monkeypatch, asked(parallel_tool_calls=False), ["Go.</think>" + long + long])
    assert client.names == ["write"] and json.loads(client.pieces)["content"] == PAGE and client.end == "tool_calls"
    # A stop word may end the answer inside the call: nothing of it leaves early.
    client, _ = _served(monkeypatch, asked(stop=["line 9"]), ["Go.</think>" + long])
    assert client.names == [] and client.pieces == "" and client.end == "stop"


def test_an_answer_that_may_still_be_asked_again_sends_nothing_early():
    """Behind a tool's result an answer of one bare word and broken tags is thrown away and asked for again."""
    beginning = "<tool_call>\n<function=write>\n<parameter=content>\n"
    assert not oa._attempt_stands(beginning + "x" * 100)
    assert not oa._attempt_stands(beginning + "value = <b " + "x" * 100)
    assert oa._attempt_stands(beginning + "two words of a file that goes on")
    assert oa._attempt_stands("I think.\nIt is a file.\n" + beginning)


# --- the id of a call whose order is not known yet

EDIT = {"properties": {"file_path": TEXT, "old_string": TEXT, "new_string": TEXT, "replace_all": {"type": "boolean", "default": False}}}


def test_the_id_tells_the_arguments_that_are_known():
    known = id_with_first_arguments("call_1", ["file_path", "old_string"], EDIT["properties"])
    assert known == "call_1_AC"
    # As Claude Code sends an Edit back: its default ahead, then the order of the tool.
    back = {"replace_all": False, "file_path": "f", "old_string": "o", "new_string": "n"}
    assert list(arguments_as_written(known, back, EDIT)) == ["file_path", "old_string", "new_string"]
    assert list(arguments_as_written(known, back | {"replace_all": True}, EDIT)) == ["file_path", "old_string", "replace_all", "new_string"]
    other = id_with_first_arguments("call_1", ["new_string", "file_path"], EDIT["properties"])
    assert list(arguments_as_written(other, back, EDIT)) == ["new_string", "file_path", "old_string"]
    # Nothing can follow: the id every finished call has.
    assert id_with_first_arguments("call_1", ["path", "content"], {"path": TEXT, "content": TEXT}) == "call_1_ba"
    assert not begun_before_orders([(known, back)])


def test_the_id_on_the_wire_is_the_one_of_the_finished_call():
    reader, _, _, _ = _read(_call("run", ("command", "echo a; " * 20), ("timeout", 3)))
    assert reader.tool_calls[0]["id"].endswith("_A")  # command, of command, note and timeout
    reader, _, _, _ = _read(_call("write", ("content", "words " * 20), ("path", "a")))
    assert reader.tool_calls[0]["id"].endswith("_A")
    reader, _, _, _ = _read(_call("write", ("path", "a"), ("content", "words " * 20)))
    assert reader.tool_calls[0]["id"].endswith("_ba")
