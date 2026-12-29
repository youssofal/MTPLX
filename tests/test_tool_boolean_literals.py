"""A boolean argument written Python's way (``True``) reaches the client as a boolean.

The bundled Qwen templates write the arguments of an earlier call with Jinja's ``string`` filter, so a model that set
a flag once is shown ``True`` in its own history and can write that again. It is no JSON, so the value stayed a string
and did not fit the tool's boolean.
"""

from __future__ import annotations

import json

import pytest

from mtplx.server import openai as oa
from mtplx.server.omlx_bridge import tool_calling as bridge
from test_tool_argument_whitespace import _all_paths, _call, _client

PARAMETERS = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "enabled": {"type": "boolean"},
        "dry_run": {"type": ["boolean", "null"]},
    },
    "required": ["name", "enabled"],
}
TOOLS = [{"type": "function", "function": {"name": "configure", "parameters": PARAMETERS}}]


@pytest.mark.parametrize("word, value", [("True", True), ("False", False), ("true", True), ("false", False)])
def test_every_parser_path_reads_the_word_as_a_boolean(word, value):
    text = _call("configure", [("name", word), ("enabled", word), ("dry_run", word)])
    for path, arguments in _all_paths(text, TOOLS).items():
        # The name is a text parameter: the same word stays text there.
        assert arguments == {"name": word, "enabled": value, "dry_run": value}, path


@pytest.mark.parametrize("schema", [None, {"type": "string"}, {"type": ["boolean", "string"]}, {"type": "integer"}])
def test_the_word_stays_text_unless_the_parameter_can_only_be_a_boolean(schema):
    assert oa._decode_tool_parameter_value("True", schema) == "True"
    assert bridge._decode_xml_parameter_value("True", schema) == "True"


@pytest.mark.parametrize("word", ["TRUE", "yes", "None", "True."])
def test_no_other_word_is_taken_for_a_boolean(word):
    assert oa._decode_tool_parameter_value(word, {"type": "boolean"}) == word
    assert bridge._decode_xml_parameter_value(word, {"type": "boolean"}) == word


def test_chat_completions_delivers_the_call(monkeypatch):
    client = _client(
        monkeypatch, "I will turn it on.\n\n" + _call("configure", [("name", "cache"), ("enabled", "True")])
    )
    response = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Turn the cache on."}],
            "tools": TOOLS,
            "max_tokens": 512,
        },
    )
    assert response.status_code == 200, response.text
    message = response.json()["choices"][0]["message"]
    assert message.get("tool_calls"), message
    arguments = json.loads(message["tool_calls"][0]["function"]["arguments"])
    assert arguments == {"name": "cache", "enabled": True}
