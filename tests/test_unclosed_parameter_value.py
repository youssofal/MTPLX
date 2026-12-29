"""#818: a list, an object, a number or a boolean ends where it is complete, also without its ``</parameter>``.

The next parameter then stood inside the value and was missing itself. Text is never cut: it can hold such a line."""

from __future__ import annotations

import json

import pytest

from mtplx.server import openai as oa
from mtplx.server.omlx_bridge import tool_calling as bridge

KINDS = {
    "path": {"type": "string"}, "content": {"type": "string"}, "anything": {}, "either": {"type": ["array", "string"]},
    "edits": {"type": "array", "items": {"type": "object"}}, "options": {"type": ["object", "null"]},
    "line": {"type": "integer"}, "share": {"type": "number"}, "all": {"type": "boolean"},
    "maybe": {"anyOf": [{"type": "array", "items": {}}, {"type": "null"}]}, "some": {"anyOf": [{"type": "array"}, {"type": "string"}]},
}
TOOLS = [{"type": "function", "function": {"name": "apply_edits", "parameters": {"type": "object", "properties": KINDS}}}]
EDITS = '[{"new": "bar", "old": "foo"}, {"new": "qux", "old": "baz"}]'


def _bridge(text: str) -> dict:
    call = bridge.extract_tool_calls_with_thinking("", text, None, TOOLS).tool_calls[0]
    return json.loads(call["function"]["arguments"])


def _final(text: str) -> dict:
    return json.loads(oa._parse_generated_tool_calls(text, tools=TOOLS)[0]["function"]["arguments"])


def _stream(chunk: int, live: bool = False):
    def read(text: str) -> dict:
        translator = oa._ToolAwareContentStreamTranslator(
            tools=TOOLS, argument_chunk_chars=64, tokenizer=None, live_arguments=live)
        deltas = [d for at in range(0, len(text), chunk) for d in translator.feed("content", text[at: at + chunk])]
        deltas += translator.finish()
        assert translator.has_tool_calls, translator.fallback_reason
        return json.loads("".join(
            item.get("function", {}).get("arguments", "") for d in deltas for item in d.get("tool_calls", [])))

    return read


SIZES = (1, 2, 3, 7, 12, 13, 64, 10_000)
READERS = {"bridge": _bridge, "final": _final, **{f"stream-{n}": _stream(n) for n in SIZES},
           **{f"live-{n}": _stream(n, live=True) for n in SIZES}}


@pytest.fixture(params=READERS)
def read(request):
    return READERS[request.param]


def _call(body: str) -> str:
    return f"<tool_call>\n<function=apply_edits>\n{body}\n</function>\n</tool_call>"


def test_the_reported_call_has_both_arguments(read):
    text = _call(f"<parameter=edits>\n{EDITS}\n<parameter=path>\nsrc/core.clj\n</parameter>")
    assert read(text) == {"edits": json.loads(EDITS), "path": "src/core.clj"}


@pytest.mark.parametrize("name, value", [("options", '{"a": [1]}'), ("line", "42"), ("share", "0.5"), ("all", "false"), ("options", "null"), ("maybe", "[1, 2]")])
def test_every_kind_that_ends_by_itself(read, name, value):
    text = _call(f"<parameter={name}>\n{value}\n<parameter=content>\nx = 1\n\n</parameter>")
    assert read(text) == {name: json.loads(value), "content": "x = 1\n"}


def test_several_in_a_row(read):
    text = _call(f"<parameter=line>\n3\n<parameter=edits>\n{EDITS}\n<parameter=all>\ntrue\n<parameter=path>\na.py\n</parameter>")
    assert read(text) == {"line": 3, "edits": json.loads(EDITS), "all": True, "path": "a.py"}


@pytest.mark.parametrize("name", ["content", "anything", "either", "some"])
def test_text_may_hold_such_a_line(read, name):
    value = f"{EDITS}\n<parameter=path>\nsrc/core.clj"
    assert read(_call(f"<parameter={name}>\n{value}\n</parameter>")) == {name: value}


@pytest.mark.parametrize("value", [
    f"{EDITS}\n<parameter=nobody>\nx",  # no parameter of this tool
    f"{EDITS}\n<parameter=edits>\nx",  # the same one again
    '[{"new": "bar"\n<parameter=path>\nx',  # not complete
])
def test_nothing_is_guessed(read, value):
    assert read(_call(f"<parameter=edits>\n{value}\n</parameter>"))["edits"] == value


def test_a_line_inside_a_list_is_the_lists_own(read):
    edits = [{"old": "a", "new": "x\n<parameter=path>\ny"}]
    text = _call(f"<parameter=edits>\n{json.dumps(edits)}\n</parameter>\n<parameter=path>\na.py\n</parameter>")
    assert read(text) == {"edits": edits, "path": "a.py"}


@pytest.mark.parametrize("old", ["line {}", "a &lt; b &amp;&amp; {}"])
def test_a_long_list_is_over_before_the_next_line(read, old):
    """Long enough to leave while it is written; an entity in it waits for the end of the value (#818)."""
    written = json.dumps([{"old": old.format(n), "new": f"another line {n}"} for n in range(9)])
    text = _call(f"<parameter=edits>\n{written}\n<parameter=content>\n{'x = 1' * 30}\n</parameter>")
    plain = written.replace("&lt;", "<").replace("&amp;", "&")
    assert read(text) == {"edits": json.loads(plain), "content": "x = 1" * 30}
