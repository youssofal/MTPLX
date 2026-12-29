"""Mistral calls must be complete schema-valid JSON objects before tool deltas."""
import json

import pytest

from mtplx.tool_calling import parse_mistral_tool_calls
from tests.test_live_tool_calls import _ask, _read, _served

LONG = "synthetic content " * 24
PREFIX = "[TOOL_CALLS]write[ARGS]"
THINK = "[THINK]I plan.[/THINK]"
WRITE_PROPERTIES = {"path": {"type": "string"}, "content": {"type": "string"}}
GOOD = PREFIX + json.dumps({"path": "a.txt", "content": LONG})
MISSING_PATH = PREFIX + json.dumps({"content": LONG})
WRONG_TYPE = PREFIX + json.dumps({"path": 42, "content": LONG})
TRUNCATED = GOOD[:-1]


@pytest.mark.parametrize("text", [MISSING_PATH, WRONG_TYPE, TRUNCATED])
@pytest.mark.parametrize("step", [1, 17, 5000])
def test_long_invalid_nano_call_never_emits_tool_deltas(text, step):
    reader, pieces, first, _shown = _read(text, step=step, mistral_tool_codec=True)
    assert not reader.tool_calls and not pieces and first is None


@pytest.mark.parametrize("step", [1, 17, 5000])
def test_long_valid_nano_call_leaves_only_when_complete(step):
    reader, pieces, first, _shown = _read(GOOD, step=step, mistral_tool_codec=True)
    assert first == len(GOOD)
    assert len(reader.tool_calls) == 1
    assert json.loads("".join(pieces[0])) == {"path": "a.txt", "content": LONG}


@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
@pytest.mark.parametrize("text", [MISSING_PATH, WRONG_TYPE])
def test_long_invalid_nano_call_never_appears_as_wire_tool(route, text, monkeypatch):
    request = _ask(route, "write", WRITE_PROPERTIES, False)
    tool = request[1]["tools"][0]
    schema = tool["function"]["parameters"] if route == "chat" else tool["input_schema" if route == "messages" else "parameters"]
    schema["required"] = ["path", "content"]
    client, _ = _served(monkeypatch, request, [THINK + text], family="nano")
    assert client.names == [] and client.pieces == "" and client.done == []
    assert client.end not in ("tool_calls", "tool_use")
    assert LONG not in client.text and "[TOOL_CALLS]" not in client.text


@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
def test_complete_valid_nano_call_is_preserved_on_wire(route, monkeypatch):
    request = _ask(route, "write", WRITE_PROPERTIES, False)
    client, _ = _served(monkeypatch, request, [THINK + GOOD], family="nano")
    assert client.names == ["write"]
    assert json.loads(client.pieces) == {"path": "a.txt", "content": LONG}


@pytest.mark.parametrize("arguments", ["[]", "[1]", "false", "null", "3", '""', '"{}"'])
def test_tekken_arguments_must_be_an_object(arguments):
    parsed = parse_mistral_tool_calls("[TOOL_CALLS]ping[ARGS]" + arguments)
    assert parsed.status == "malformed" and not parsed.tool_calls


@pytest.mark.parametrize("arguments", [[], [1], None, False, 3, "", "[]", "false"])
def test_explicit_legacy_arguments_must_be_an_object(arguments):
    parsed = parse_mistral_tool_calls("[TOOL_CALLS]" + json.dumps([{"name": "ping", "arguments": arguments}]))
    assert parsed.status == "malformed" and not parsed.tool_calls


@pytest.mark.parametrize("call", [
    "[TOOL_CALLS]ping[ARGS]{}",
    '[TOOL_CALLS][{"name":"ping"}]',
    '[TOOL_CALLS][{"name":"ping","arguments":{}}]',
    '[TOOL_CALLS][{"name":"ping","arguments":"{}"}]',
])
def test_valid_empty_object_and_legacy_forms_are_preserved(call):
    parsed = parse_mistral_tool_calls(call)
    assert parsed.status == "parsed" and len(parsed.tool_calls) == 1
    assert json.loads(parsed.tool_calls[0]["function"]["arguments"]) == {}

@pytest.mark.parametrize("route", ["chat", "messages", "responses"])
@pytest.mark.parametrize("arguments", ["[]", "false", "null", '""'])
def test_non_object_never_dispatches_even_without_required_fields(route, arguments, monkeypatch):
    request = _ask(route, "ping", {}, False)
    client, _ = _served(
        monkeypatch, request, [THINK + "[TOOL_CALLS]ping[ARGS]" + arguments], family="nano",
    )
    assert client.names == [] and client.pieces == "" and client.done == []
    assert client.end not in ("tool_calls", "tool_use")
    assert "[TOOL_CALLS]" not in client.text

@pytest.mark.parametrize("step", [1, 17, 5000])
def test_a_valid_first_call_is_not_replayed_or_replaced_by_a_malformed_second(step):
    reader, pieces, _first, shown = _read(GOOD + TRUNCATED, step=step, mistral_tool_codec=True)
    assert len(reader.tool_calls) == 1 and set(pieces) == {0}
    assert json.loads("".join(pieces[0])) == {"path": "a.txt", "content": LONG}
    assert LONG not in shown
