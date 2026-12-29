"""A tool call's id carries the order of its arguments, and nothing else of the call."""

from __future__ import annotations

import json
import random

import pytest

from mtplx.server import openai as oa
from mtplx.server.call_ids import arguments_as_written, id_with_argument_order

TEXT = {"type": "string"}
EDIT = {"type": "object", "properties": {"file_path": TEXT, "old_string": TEXT, "new_string": TEXT, "replace_all": {"type": "boolean", "default": False}}}
TOOLS = [
    {"type": "function", "function": {"name": "Edit", "parameters": EDIT}},
    {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object", "properties": {"command": TEXT, "description": TEXT, "timeout": {"type": "number"}}}}},
]
WROTE = {"file_path": "/p/a.py", "old_string": "  x = 1", "new_string": "  x = 2\n"}
ID = id_with_argument_order("call_1", WROTE)


def _back(sent, call_id=ID, schema=EDIT):
    return list(arguments_as_written(call_id, sent, schema).items())


def test_the_order_is_one_letter_for_each_argument():
    assert ID == "call_1_acb"
    assert id_with_argument_order("call_1", {}) == "call_1"
    assert id_with_argument_order("call_1", dict.fromkeys(map(str, range(27)))) == "call_1"
    ours = "call_" + "0" * 24
    assert [len(id_with_argument_order(ours, dict.fromkeys(map(str, range(n))))) for n in (10, 11)] == [40, 29]


def test_the_clients_order_and_its_added_default_do_not_reach_the_prompt():
    assert _back({"replace_all": False, "new_string": WROTE["new_string"], "old_string": WROTE["old_string"], "file_path": WROTE["file_path"]}) == list(WROTE.items())
    itself = {"replace_all": False, **WROTE}  # the model wrote the default: it stays
    assert _back(WROTE | {"replace_all": False}, id_with_argument_order("call_1", itself)) == list(itself.items())


@pytest.mark.parametrize(
    "sent",
    [
        {"replace_all": True, **WROTE},  # no default
        {"replace_all": 0, **WROTE},  # not the default the tool names
        {"note": "careful", **WROTE},  # an argument the tool has no default for
        {"new_string": "x", "file_path": "/p/a.py"},  # one is gone
        {},
    ],
)
def test_a_call_the_client_changed_stays_as_it_sent_it(sent):
    assert _back(sent) == list(sent.items())


@pytest.mark.parametrize("call_id", ["", "_", "toolu_01AbC", "call_1f3a", "call_1_abd", "call_1_aab", "call_1_ab", "call_1_AE", "call_1_Abc", "call_1_\u00e4bc"])
def test_an_id_that_tells_no_order_changes_nothing(call_id):
    sent = {"new_string": "x", "old_string": "y", "file_path": "/p/a.py"}
    assert _back(sent, call_id) == list(sent.items())


def test_the_prompt_never_gets_a_word_the_client_did_not_send():
    """Whatever comes in, what goes on is the client's own arguments, less some that repeat a default."""
    pick = random.Random(7)
    for _ in range(4000):
        names = pick.sample(["command", "description", "timeout", "url", "replace_all", "limit"], pick.randint(0, 6))
        sent = {name: pick.choice([False, True, 0, 1, "", "a", None, [], ["a"], {"k": 1}]) for name in names}
        schema = {"properties": {name: pick.choice([{}, True, {"default": False}, {"default": 0}, {"default": "a"}, {"default": None}]) for name in names}}
        call_id = pick.choice(["call_", "x_"]) + "".join(pick.choice("abcdef") for _ in range(pick.randint(0, 7)))
        got = arguments_as_written(call_id, dict(sent), pick.choice([schema, {}, None, True, {"properties": None}]))
        assert all(name in sent and got[name] is sent[name] for name in got)
        for name in sent.keys() - got.keys():
            assert json.dumps(schema["properties"][name]["default"]) == json.dumps(sent[name])


BLOCK = "<tool_call>\n<function=Bash>\n<parameter=timeout>\n5\n</parameter>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"


def _from_the_stream(pieces):
    parser = oa._QwenXMLToolCallStreamParser(tools=TOOLS)
    deltas = [call for piece in pieces for delta in parser.feed(piece) for call in delta["tool_calls"]]
    assert [call["id"] for call in deltas if "id" in call] == [parser.tool_calls[0]["id"]]
    return parser.tool_calls


@pytest.mark.parametrize(
    "calls",
    [
        lambda: _from_the_stream(BLOCK),
        lambda: oa._parse_generated_tool_calls(BLOCK, tools=TOOLS),
        lambda: oa.omlx_extract_tool_calls_with_thinking("", BLOCK, None, TOOLS).tool_calls,
        lambda: oa._extract_mistral_tool_calls_from_text('[TOOL_CALLS]Bash[ARGS]{"timeout": 5, "command": "ls"}', TOOLS).tool_calls,
    ],
    ids=["stream", "whole", "bridge", "mistral"],
)
def test_every_parser_gives_its_calls_such_an_id(calls):
    (call,) = calls()
    assert json.loads(call["function"]["arguments"]) == {"timeout": 5, "command": "ls"}
    head, _, order = call["id"].rpartition("_")
    assert head and order == "ba"
