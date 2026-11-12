"""What the Codex desktop app (26.1106) sends to /v1/responses, accepted.

Shapes recorded from a real copy of the app talking to a stand-in server on
12 Nov 2026 (receipts/codex-copy-live-turn): every turn asks for detailed
reasoning summaries, its title request carries reasoning.context and an
additional_tools item whose namespace holds a freeform tool. Before this,
every one of those turns was answered with a 400.
"""

from __future__ import annotations

import pytest

from mtplx.server import responses as R


def _translate(body):
    return R.translate_request(R.ResponsesRequest.model_validate(body))


def _user(text):
    return {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}


@pytest.mark.parametrize("summary", ["auto", "concise", "detailed", "none"])
def test_every_reasoning_summary_style_is_accepted(summary):
    chat = _translate(
        {"model": "m", "input": [_user("hi")], "reasoning": {"effort": "low", "summary": summary}}
    ).chat
    assert chat["reasoning_effort"] == "low"
    assert chat["metadata"]["responses_reasoning_summary"] == summary


def test_reasoning_context_is_accepted_and_recorded():
    chat = _translate(
        {"model": "m", "input": [_user("hi")], "reasoning": {"effort": "low", "context": "all_turns"}}
    ).chat
    assert chat["metadata"]["responses_reasoning_context"] == "all_turns"
    with pytest.raises(R.ResponsesProtocolError, match="reasoning.context must be a string"):
        _translate({"model": "m", "input": [_user("hi")], "reasoning": {"context": 3}})
    with pytest.raises(R.ResponsesProtocolError, match="unsupported key"):
        _translate({"model": "m", "input": [_user("hi")], "reasoning": {"budget": 3}})


def _additional_tools():
    return {
        "type": "additional_tools",
        "id": "at_1",
        "role": "developer",
        "tools": [
            {
                "type": "namespace",
                "name": "functions",
                "description": "Tools",
                "tools": [
                    {"type": "custom", "name": "apply", "description": "Freeform input"},
                    {
                        "type": "function",
                        "name": "wait",
                        "description": "Wait",
                        "parameters": {"type": "object", "properties": {}},
                    },
                ],
            }
        ],
    }


def test_additional_tools_join_the_declared_tools_and_render_no_message():
    body = {
        "model": "m",
        "tools": [
            {"type": "function", "name": "exec_command", "description": "Run",
             "parameters": {"type": "object", "properties": {}}}
        ],
        "input": [_additional_tools(), _user("hi")],
    }
    conversion = _translate(body)
    names = [tool["function"]["name"] for tool in conversion.chat["tools"]]
    assert names[0] == "exec_command" and len(names) == 3
    assert [message["role"] for message in conversion.chat["messages"]] == ["user"]
    # The freeform tool in the namespace comes back as a custom call with its
    # namespace, the function as a function call with its namespace.
    flat = {identity.name: chat for chat, identity in conversion.namespace_functions.items()}
    assert flat["apply"] in conversion.custom_tool_names
    assert flat["wait"] not in conversion.custom_tool_names
    output = R.output_from_chat(
        {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": flat["apply"], "arguments": '{"input": "x"}'}},
            {"id": "c2", "type": "function", "function": {"name": flat["wait"], "arguments": "{}"}},
        ]}}]},
        custom_tool_names=conversion.custom_tool_names,
        namespace_functions=conversion.namespace_functions,
    )
    calls = [item for item in output if item["type"] in {"custom_tool_call", "function_call"}]
    assert [(c["type"], c["name"], c.get("namespace")) for c in calls] == [
        ("custom_tool_call", "apply", "functions"),
        ("function_call", "wait", "functions"),
    ]
    assert calls[0]["input"] == "x"
    # The same item replayed on the next request declares the same tools in
    # the same order, so the thread's prefix stays reusable.
    again = _translate({**body, "input": [_additional_tools(), _user("hi"), _user("more")]})
    assert [t["function"]["name"] for t in again.chat["tools"]] == names


def test_additional_tools_must_come_from_the_developer_with_a_tool_list():
    item = _additional_tools()
    with pytest.raises(R.ResponsesProtocolError, match="developer role"):
        _translate({"model": "m", "input": [{**item, "role": "user"}, _user("hi")]})
    with pytest.raises(R.ResponsesProtocolError, match="list of tool objects"):
        _translate({"model": "m", "input": [{**item, "tools": "x"}, _user("hi")]})


def test_a_grammar_tool_is_still_refused_because_it_cannot_be_enforced():
    item = _additional_tools()
    item["tools"][0]["tools"][0]["format"] = {"type": "grammar", "syntax": "lark", "definition": "start: /x/"}
    with pytest.raises(R.ResponsesProtocolError, match="only freeform text"):
        _translate({"model": "m", "input": [item, _user("hi")]})


def test_an_original_detail_image_is_accepted():
    body = {
        "model": "m",
        "input": [{"type": "message", "role": "user", "content": [
            {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo=", "detail": "original"},
        ]}],
    }
    content = _translate(body).chat["messages"][0]["content"]
    assert content[0]["image_url"]["detail"] == "original"
