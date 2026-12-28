from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.server import openai
from mtplx.server import responses as responses_api
from mtplx.server.openai import create_app
from tests.test_server_openai import (
    CaptureTokenizer,
    _fake_generation,
    _fake_state,
    _fake_streaming_generation,
)


FIXTURES = Path(__file__).parent / "fixtures" / "responses"
DEFAULT_CODEX_FIXTURE = FIXTURES / "codex_0.146.0_responses_default.sanitized.json"
XHIGH_CODEX_FIXTURE = FIXTURES / "codex_0.146.0_responses_xhigh.sanitized.json"


def _fixture(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _without_hosted_tools(body: dict) -> dict:
    derived = copy.deepcopy(body)
    derived["tools"] = [
        tool
        for tool in derived.get("tools", [])
        if tool.get("type") not in {"web_search", "tool_search"}
    ]
    return derived


def _responses_events(response_text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for frame in response_text.split("\n\n"):
        event = None
        data = None
        for line in frame.splitlines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
        if event is not None and data is not None:
            events.append((event, data))
    return events


def test_representative_codex_default_converts_client_tools_then_rejects_web_only():
    body = _fixture(DEFAULT_CODEX_FIXTURE)

    tools = responses_api.convert_tools(body["tools"])

    assert len(tools.chat_tools) == 3
    assert [tool["function"]["name"] for tool in tools.chat_tools[:1]] == ["view_image"]
    assert {
        (identity.namespace, identity.name)
        for identity in tools.namespace_functions.values()
    } == {
        ("multi_agent_v1", "close_agent"),
        ("multi_agent_v1", "wait_agent"),
    }
    assert tools.hosted_tool_types == ["web_search"]

    response = TestClient(create_app(_fake_state())).post("/v1/responses", json=body)

    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "hosted tool type(s) unavailable on local MTPLX: web_search" in message
    assert "namespace" not in message.split(": web_search", 1)[0]


def test_representative_codex_without_hosted_tool_reaches_inference_and_sdk_union(
    monkeypatch,
):
    openai_sdk = pytest.importorskip("openai", minversion="3.76.1")
    from pydantic import TypeAdapter
    from openai.types.responses import Response, ResponseStreamEvent

    assert openai_sdk.__version__ == "3.76.1"
    body = _without_hosted_tools(_fixture(DEFAULT_CODEX_FIXTURE))
    state = _fake_state()
    state.args.stats_footer = False
    state.args.enable_thinking = False
    state.runtime.tokenizer = CaptureTokenizer()
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation("OK"))

    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json=body,
    )

    assert response.status_code == 200
    assert "[DONE]" not in response.text
    events = _responses_events(response.text)
    event_names = [name for name, _ in events]
    assert event_names[:4] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
    ]
    assert all(name == "response.output_text.delta" for name in event_names[4:-4])
    assert "".join(
        payload["delta"]
        for name, payload in events
        if name == "response.output_text.delta"
    ) == "OK"
    assert event_names[-4:] == [
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    event_adapter = TypeAdapter(ResponseStreamEvent)
    for _name, payload in events:
        event_adapter.validate_python(payload)
    final = Response.model_validate(events[-1][1]["response"])
    assert final.output_text == "OK"
    assert final.tools[1].type == "namespace"
    assert final.reasoning.summary == "auto"
    rendered_messages, _template_kwargs = state.runtime.tokenizer.calls[0]
    assert rendered_messages[0]["role"] == "system"
    assert rendered_messages[0]["content"].startswith(body["instructions"])
    assert "<skills_instructions>" in rendered_messages[0]["content"]
    user_messages = [
        message for message in rendered_messages if message["role"] == "user"
    ]
    assert user_messages
    assert "# AGENTS.md instructions" in user_messages[-1]["content"]
    assert user_messages[-1]["content"].endswith("Reply with exactly OK.")


def test_representative_codex_xhigh_defers_effective_level_to_request_policy():
    body = _without_hosted_tools(_fixture(XHIGH_CODEX_FIXTURE))
    conversion = responses_api.translate_request(
        responses_api.ResponsesRequest.model_validate(body)
    )

    assert conversion.chat["reasoning_effort"] == "xhigh"
    assert conversion.chat["metadata"]["responses_reasoning_effort_requested"] == (
        "xhigh"
    )
    assert "responses_reasoning_effort_effective" not in conversion.chat["metadata"]
    assert "responses_reasoning_effort_downgraded" not in conversion.chat["metadata"]


@pytest.mark.parametrize(
    (
        "model_ref",
        "backend_id",
        "reasoning_parser",
        "expected_effective",
        "expected_downgraded",
    ),
    [
        (
            "models/Qwen3.6-30B-MTPLX-Optimized-Speed",
            "qwen3_next",
            "qwen3",
            None,
            True,
        ),
        (
            "models/Step-3.7-Flash-MTPLX-step3p5",
            "step3p5_mtp",
            "step3p5",
            "high",
            True,
        ),
        (
            "models/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "qwen3_next",
            "qwen3",
            "xhigh",
            False,
        ),
    ],
    ids=["qwen36-unsupported", "step35-clamped", "qwen38-preserved"],
)
def test_responses_reasoning_observability_uses_loaded_family_policy(
    monkeypatch,
    model_ref,
    backend_id,
    reasoning_parser,
    expected_effective,
    expected_downgraded,
):
    body = {
        "input": "Reply with exactly OK.",
        "reasoning": {"effort": "xhigh", "summary": "auto"},
    }

    state = _fake_state()
    state.args.model = model_ref
    state.args.backend_id = backend_id
    state.args.reasoning_parser = reasoning_parser
    state.model_id = model_ref
    state.args.stats_footer = False
    state.runtime.tokenizer = CaptureTokenizer()
    seen: dict = {}

    def capture_generation(*args, **kwargs):
        seen.update(kwargs)
        return _fake_generation("OK")

    monkeypatch.setattr(openai, "_run_generation", capture_generation)
    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json=body,
    )

    assert response.status_code == 200
    assert response.json()["reasoning"] == {"effort": "xhigh", "summary": "auto"}
    observability = seen["request_observability"]
    assert observability["request_reasoning_effort"] == expected_effective
    assert observability["request_responses_reasoning_effort_requested"] == "xhigh"
    assert (
        observability["request_responses_reasoning_effort_effective"]
        == expected_effective
    )
    assert (
        observability["request_responses_reasoning_effort_downgraded"]
        is expected_downgraded
    )


def test_namespace_flat_names_are_collision_safe_and_reversible():
    tools = [
        {
            "type": "function",
            "name": "foo__bar",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "type": "namespace",
            "name": "foo",
            "description": "Namespaced foo tools.",
            "tools": [
                {
                    "type": "function",
                    "name": "bar",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        },
    ]

    converted = responses_api.convert_tools(tools)
    flat_name = converted.namespace_flat_names[("foo", "bar")]

    assert flat_name != "foo__bar"
    assert len({tool["function"]["name"] for tool in converted.chat_tools}) == 2
    assert converted.namespace_functions[flat_name] == responses_api.NamespaceFunction(
        namespace="foo", name="bar"
    )
    output = responses_api.output_from_chat(
        {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_nested",
                                "type": "function",
                                "function": {
                                    "name": flat_name,
                                    "arguments": '{"value":1}',
                                },
                            }
                        ],
                    },
                }
            ]
        },
        namespace_functions=converted.namespace_functions,
    )
    assert output[0]["type"] == "function_call"
    assert output[0]["name"] == "bar"
    assert output[0]["namespace"] == "foo"
    assert "foo__bar" not in json.dumps(output)


def test_parallel_namespace_continuation_uses_original_names_and_matching_outputs():
    request = responses_api.ResponsesRequest.model_validate(
        {
            "tools": [
                {
                    "type": "namespace",
                    "name": "agents",
                    "description": "Agent lifecycle tools.",
                    "tools": [
                        {
                            "type": "function",
                            "name": "wait",
                            "parameters": {"type": "object", "properties": {}},
                        },
                        {
                            "type": "function",
                            "name": "close",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    ],
                }
            ],
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_wait",
                    "namespace": "agents",
                    "name": "wait",
                    "arguments": {"target": "a"},
                },
                {
                    "type": "function_call",
                    "call_id": "call_close",
                    "namespace": "agents",
                    "name": "close",
                    "arguments": {"target": "b"},
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_wait",
                    "output": "done",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_close",
                    "output": "closed",
                },
            ],
        }
    )

    converted = responses_api.translate_request(request)
    messages = converted.chat["messages"]

    assert [message["role"] for message in messages] == ["assistant", "tool", "tool"]
    assert [call["id"] for call in messages[0]["tool_calls"]] == [
        "call_wait",
        "call_close",
    ]
    assert [
        converted.namespace_functions[call["function"]["name"]]
        for call in messages[0]["tool_calls"]
    ] == [
        responses_api.NamespaceFunction("agents", "wait"),
        responses_api.NamespaceFunction("agents", "close"),
    ]
    assert [message["tool_call_id"] for message in messages[1:]] == [
        "call_wait",
        "call_close",
    ]


@pytest.mark.parametrize("tools", [None, []])
def test_undeclared_historical_namespace_call_matches_declared_flat_name(tools):
    declared_flat_name = responses_api.convert_tools(
        [
            {
                "type": "namespace",
                "name": "message_user",
                "description": "User messaging tools.",
                "tools": [
                    {
                        "type": "function",
                        "name": "request_user_input",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            }
        ]
    ).namespace_flat_names[("message_user", "request_user_input")]

    request = responses_api.ResponsesRequest.model_validate(
        {
            "model": "m",
            "tools": tools,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Continue."}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_15",
                    "namespace": "message_user",
                    "name": "request_user_input",
                    "arguments": '{"question":"proceed?"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_15",
                    "output": "yes",
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Summarize."}],
                },
            ],
        }
    )

    converted = responses_api.translate_request(request)
    messages = converted.chat["messages"]

    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert messages[1]["tool_calls"][0]["function"]["name"] == declared_flat_name
    assert messages[2]["tool_call_id"] == "call_15"
    assert messages[2]["content"] == "yes"
    assert converted.chat["tools"] == tools
    assert converted.namespace_functions == {}
    assert converted.custom_tool_names == set()


def test_undeclared_historical_namespace_calls_reuse_name_and_avoid_declared_collisions():
    base_flat_name = responses_api.convert_tools(
        [
            {
                "type": "namespace",
                "name": "message_user",
                "description": "User messaging tools.",
                "tools": [
                    {
                        "type": "function",
                        "name": "request_user_input",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            }
        ]
    ).namespace_flat_names[("message_user", "request_user_input")]

    declared_tools = [
        {
            "type": "function",
            "name": base_flat_name,
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "type": "namespace",
            "name": "agents",
            "description": "Agent lifecycle tools.",
            "tools": [
                {
                    "type": "function",
                    "name": "wait",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        },
    ]
    declared_agents_wait = responses_api.convert_tools(
        declared_tools
    ).namespace_flat_names[("agents", "wait")]

    request = responses_api.ResponsesRequest.model_validate(
        {
            "model": "m",
            "tools": declared_tools,
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_u1",
                    "namespace": "message_user",
                    "name": "request_user_input",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "call_u2",
                    "namespace": "message_user",
                    "name": "request_user_input",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "call_other",
                    "namespace": "multi_agent_v1",
                    "name": "wait_agent",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "call_declared",
                    "namespace": "agents",
                    "name": "wait",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_u1", "output": "a"},
                {"type": "function_call_output", "call_id": "call_u2", "output": "b"},
                {
                    "type": "function_call_output",
                    "call_id": "call_other",
                    "output": "c",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_declared",
                    "output": "d",
                },
            ],
        }
    )

    converted = responses_api.translate_request(request)
    tool_calls = converted.chat["messages"][0]["tool_calls"]
    by_id = {call["id"]: call["function"]["name"] for call in tool_calls}

    assert by_id["call_u1"] == by_id["call_u2"]
    assert by_id["call_u1"] != base_flat_name
    assert by_id["call_u1"] != by_id["call_other"]
    assert by_id["call_declared"] == declared_agents_wait
    assert converted.namespace_functions == {
        declared_agents_wait: responses_api.NamespaceFunction("agents", "wait")
    }
    assert len(converted.chat["tools"]) == 2
    assert {tool["function"]["name"] for tool in converted.chat["tools"]} == {
        base_flat_name,
        declared_agents_wait,
    }


def test_undeclared_historical_namespace_custom_tool_call_translates_without_exposing_tool():
    declared_flat_name = responses_api.convert_tools(
        [
            {
                "type": "namespace",
                "name": "functions",
                "description": "Editing tools.",
                "tools": [{"type": "custom", "name": "apply_patch"}],
            }
        ]
    ).namespace_flat_names[("functions", "apply_patch")]

    patch_text = "*** Begin Patch\n*** End Patch"
    request = responses_api.ResponsesRequest.model_validate(
        {
            "model": "m",
            "tools": [],
            "input": [
                {
                    "type": "custom_tool_call",
                    "call_id": "call_patch",
                    "namespace": "functions",
                    "name": "apply_patch",
                    "input": patch_text,
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_patch",
                    "output": "applied",
                },
            ],
        }
    )

    converted = responses_api.translate_request(request)
    messages = converted.chat["messages"]

    assert [message["role"] for message in messages] == ["assistant", "tool"]
    call = messages[0]["tool_calls"][0]
    assert call["function"]["name"] == declared_flat_name
    assert json.loads(call["function"]["arguments"]) == {"input": patch_text}
    assert messages[1]["tool_call_id"] == "call_patch"
    assert messages[1]["content"] == "applied"
    assert converted.chat["tools"] == []
    assert converted.custom_tool_names == set()
    assert converted.namespace_functions == {}


def test_namespace_stream_returns_official_namespace_qualified_output_item(
    monkeypatch,
):
    openai_sdk = pytest.importorskip("openai", minversion="3.76.1")
    from pydantic import TypeAdapter
    from openai.types.responses import (
        Response,
        ResponseFunctionCallArgumentsDoneEvent,
        ResponseFunctionToolCall,
        ResponseOutputItemAddedEvent,
        ResponseOutputItemDoneEvent,
        ResponseStreamEvent,
    )

    assert openai_sdk.__version__ == "3.76.1"
    tools = [
        {
            "type": "namespace",
            "name": "multi_agent_v1",
            "description": "Client-executed multi-agent tools.",
            "tools": [
                {
                    "type": "function",
                    "name": "close_agent",
                    "parameters": {
                        "type": "object",
                        "properties": {"target": {"type": "string"}},
                    },
                }
            ],
        }
    ]
    flat_name = responses_api.convert_tools(tools).namespace_flat_names[
        ("multi_agent_v1", "close_agent")
    ]
    state = _fake_state()
    state.args.stream_interval = 1
    state.args.stats_footer = False
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(
        openai,
        "_run_generation",
        _fake_streaming_generation(
            f"<tool_call>\n<function={flat_name}>\n"
            "<parameter=target>agent-1</parameter>\n</function>\n</tool_call>"
        ),
    )

    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={"input": "Close it.", "stream": True, "tools": tools},
    )

    assert response.status_code == 200
    events = _responses_events(response.text)
    event_adapter = TypeAdapter(ResponseStreamEvent)
    for _name, payload in events:
        event_adapter.validate_python(payload)
    added_payload = next(
        payload for name, payload in events if name == "response.output_item.added"
    )
    done_payload = next(
        payload for name, payload in events if name == "response.output_item.done"
    )
    arguments_done = next(
        payload
        for name, payload in events
        if name == "response.function_call_arguments.done"
    )
    ResponseOutputItemAddedEvent.model_validate(added_payload)
    ResponseOutputItemDoneEvent.model_validate(done_payload)
    ResponseFunctionCallArgumentsDoneEvent.model_validate(arguments_done)
    call = ResponseFunctionToolCall.model_validate(done_payload["item"])
    assert call.name == "close_agent"
    assert call.namespace == "multi_agent_v1"
    assert arguments_done["name"] == "close_agent"
    final = Response.model_validate(events[-1][1]["response"])
    assert final.output[0].namespace == "multi_agent_v1"
    assert flat_name not in response.text


def test_namespace_nonstream_restores_official_namespace_qualified_output_item(
    monkeypatch,
):
    openai_sdk = pytest.importorskip("openai", minversion="3.76.1")
    from openai.types.responses import Response

    assert openai_sdk.__version__ == "3.76.1"
    tools = [
        {
            "type": "namespace",
            "name": "multi_agent_v1",
            "description": "Client-executed multi-agent tools.",
            "tools": [
                {
                    "type": "function",
                    "name": "wait_agent",
                    "parameters": {
                        "type": "object",
                        "properties": {"targets": {"type": "array"}},
                    },
                }
            ],
        }
    ]
    flat_name = responses_api.convert_tools(tools).namespace_flat_names[
        ("multi_agent_v1", "wait_agent")
    ]
    state = _fake_state()
    state.runtime.tokenizer = CaptureTokenizer()
    monkeypatch.setattr(
        openai,
        "_run_generation",
        lambda *_a, **_k: _fake_generation(
            f"<tool_call>\n<function={flat_name}>\n"
            '<parameter=targets>["agent-1"]</parameter>\n'
            "</function>\n</tool_call>"
        ),
    )

    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={"input": "Wait.", "stream": False, "tools": tools},
    )

    assert response.status_code == 200
    parsed = Response.model_validate(response.json())
    call = parsed.output[0]
    assert call.type == "function_call"
    assert call.name == "wait_agent"
    assert call.namespace == "multi_agent_v1"
    assert flat_name not in response.text


def test_custom_tool_stream_preserves_freeform_responses_events(monkeypatch):
    state = _fake_state()
    state.args.stream_interval = 1
    state.args.stats_footer = False
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(
        openai,
        "_run_generation",
        _fake_streaming_generation(
            "<tool_call>\n<function=shell>\n"
            "<parameter=input>git status</parameter>\n</function>\n</tool_call>"
        ),
    )

    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "input": "Check status.",
            "stream": True,
            "tools": [{"type": "custom", "name": "shell"}],
        },
    )

    assert response.status_code == 200
    events = _responses_events(response.text)
    names = [name for name, _ in events]
    assert "response.custom_tool_call_input.delta" in names
    assert "response.custom_tool_call_input.done" in names
    assert "response.function_call_arguments.delta" not in names
    call = events[-1][1]["response"]["output"][0]
    assert call["type"] == "custom_tool_call"
    assert call["name"] == "shell"
    assert call["input"] == "git status"


def test_nonstream_text_response_reuses_chat_generation(monkeypatch):
    state = _fake_state()
    state.runtime.tokenizer = CaptureTokenizer()
    monkeypatch.setattr(
        openai, "_run_generation", lambda *_a, **_k: _fake_generation("Hello")
    )

    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "instructions": "Be concise.",
            "input": [{"role": "user", "content": "Say hi."}],
            "max_output_tokens": 12,
            "stream": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "completed"
    assert payload["output"][0]["content"][0]["text"] == "Hello"
    messages, _kwargs = state.runtime.tokenizer.calls[0]
    assert messages[0] == {"role": "system", "content": "Be concise."}


def test_nonstream_usage_preserves_bounded_reasoning_tokens(monkeypatch):
    state = _fake_state()
    state.runtime.tokenizer = CaptureTokenizer()

    def fake_run_generation(*_args, **_kwargs):
        generated = _fake_generation("done")
        generated["completion_tokens"] = 7
        generated["stats"]["reasoning_tokens"] = 99
        return generated

    monkeypatch.setattr(openai, "_run_generation", fake_run_generation)
    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={"input": "Summarize."},
    )

    assert response.status_code == 200
    assert response.json()["usage"]["output_tokens"] == 7
    assert response.json()["usage"]["output_tokens_details"] == {
        "reasoning_tokens": 7
    }


def test_stream_final_usage_preserves_bounded_reasoning_tokens():
    async def chat_sse():
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":"reasoned"},'
            '"finish_reason":null}]}\n\n'
        )
        yield (
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
            '"completion_tokens":8,"usage":{"prompt_tokens":3,'
            '"completion_tokens":8,"completion_tokens_details":'
            '{"reasoning_tokens":99}}}\n\n'
        )
        yield "data: [DONE]\n\n"

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_test",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
            )
        ]

    final = _responses_events("".join(asyncio.run(collect())))[-1][1]["response"]
    assert final["usage"]["output_tokens"] == len("reasoned")
    assert final["usage"]["output_tokens_details"] == {
        "reasoning_tokens": len("reasoned")
    }


def test_stream_emits_keepalive_event_while_prefill_runs():
    async def chat_sse():
        yield ": keep-alive\n\n"
        yield ": keep-alive\n\n"
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":"Hi"},'
            '"finish_reason":null}]}\n\n'
        )
        yield ('data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n')
        yield "data: [DONE]\n\n"

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_keepalive",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
            )
        ]

    events = _responses_events("".join(asyncio.run(collect())))
    names = [name for name, _payload in events]
    first_in_progress = names.index("response.in_progress")
    output_item_added = names.index("response.output_item.added")
    keepalives = names[first_in_progress + 1 : output_item_added]

    assert keepalives.count("response.in_progress") >= 1
    assert events[-1][0] == "response.completed"
    assert events[-1][1]["response"]["output"][0]["content"][0]["text"] == "Hi"


def test_stream_reuses_one_created_at_for_response_lifecycle():
    async def chat_sse():
        yield (
            'data: {"created":1,"choices":[{"index":0,'
            '"delta":{"content":"OK"},"finish_reason":null}]}\n\n'
        )
        yield (
            'data: {"created":1,"choices":[{"index":0,"delta":{},'
            '"finish_reason":"stop"}]}\n\n'
        )
        yield "data: [DONE]\n\n"

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_created_at",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
            )
        ]

    events = _responses_events("".join(asyncio.run(collect())))
    created_values = [
        payload["response"]["created_at"]
        for name, payload in events
        if name
        in {"response.created", "response.in_progress", "response.completed"}
    ]

    assert len(created_values) == 3
    assert len(set(created_values)) == 1
    assert created_values[0] != 1


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
def test_responses_suppresses_stats_footer_for_mtplx_ui_client(monkeypatch, stream):
    state = _fake_state()
    state.args.stats_footer = True
    state.args.stream_interval = 1
    state.runtime.tokenizer = CaptureTokenizer()
    state.runtime.tokenizer.encode = lambda text, **_kw: [
        ord(char) % 251 for char in str(text)
    ]
    if stream:
        monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
        generation = _fake_streaming_generation("visible")
    else:
        def generation(*_args, **_kwargs):
            return _fake_generation("visible")

    monkeypatch.setattr(openai, "_run_generation", generation)

    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={
            "x-mtplx-cache-mode": "bypass",
            "x-mtplx-client": "chat",
        },
        json={"input": "Reply.", "stream": stream},
    )

    assert response.status_code == 200
    assert openai.STATS_FOOTER_MARKER not in response.text


@pytest.mark.parametrize(
    "stream_options",
    [None, {"include_obfuscation": False}],
    ids=["default", "false"],
)
def test_include_obfuscation_false_or_default_remains_supported(stream_options):
    request = responses_api.ResponsesRequest.model_validate(
        {"input": "hi", "stream_options": stream_options}
    )

    conversion = responses_api.translate_request(request)

    assert conversion.chat["messages"] == [{"role": "user", "content": "hi"}]


def test_include_obfuscation_true_fails_closed():
    response = TestClient(create_app(_fake_state())).post(
        "/v1/responses",
        json={"input": "hi", "stream_options": {"include_obfuscation": True}},
    )

    assert response.status_code == 400
    assert "stream_options.include_obfuscation=true is not supported" in response.json()[
        "error"
    ]["message"]


def test_namespace_function_tool_choice_is_rejected_until_schema_can_qualify_it():
    base = {
        "input": "Wait.",
        "tools": [
            {
                "type": "namespace",
                "name": "agents",
                "description": "Agent lifecycle tools.",
                "tools": [
                    {
                        "type": "function",
                        "name": "wait",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
            }
        ],
    }
    client = TestClient(create_app(_fake_state()))

    unqualified = client.post(
        "/v1/responses",
        json={**base, "tool_choice": {"type": "function", "name": "wait"}},
    )
    invented_qualifier = client.post(
        "/v1/responses",
        json={
            **base,
            "tool_choice": {
                "type": "function",
                "namespace": "agents",
                "name": "wait",
            },
        },
    )

    assert unqualified.status_code == 400
    assert (
        "current Responses selector has no namespace field"
        in (unqualified.json()["error"]["message"])
    )
    assert invented_qualifier.status_code == 400
    assert (
        "schema has only type and name"
        in (invented_qualifier.json()["error"]["message"])
    )


def test_json_schema_format_reaches_existing_constrained_decode(monkeypatch):
    state = _fake_state()
    state.runtime.tokenizer = CaptureTokenizer()
    seen: dict = {}

    def fake_run_generation(*_args, **kwargs):
        seen.update(kwargs)
        return _fake_generation('{"ok":true}')

    monkeypatch.setattr(openai, "_run_generation", fake_run_generation)
    response = TestClient(create_app(state)).post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "input": "Return JSON.",
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                }
            },
        },
    )

    assert response.status_code == 200
    assert seen["constraint_spec"].source_type == "json_schema"
    assert response.json()["text"]["format"]["name"] == "answer"


def test_stream_length_and_failure_have_responses_terminal_events(monkeypatch):
    state = _fake_state()
    client = TestClient(create_app(state))
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_k: [1, 2, 3])
    monkeypatch.setattr(
        openai,
        "_run_generation",
        _fake_streaming_generation("cut", finish_reason="length"),
    )
    incomplete = client.post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={"input": "long", "stream": True, "max_output_tokens": 2},
    )
    incomplete_events = _responses_events(incomplete.text)
    assert incomplete_events[-1][0] == "response.incomplete"
    assert incomplete_events[-1][1]["response"]["incomplete_details"] == {
        "reason": "max_output_tokens"
    }

    def fail_generation(*_args, **_kwargs):
        raise RuntimeError("synthetic failure")

    monkeypatch.setattr(openai, "_run_generation", fail_generation)
    failed = client.post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={"input": "fail", "stream": True},
    )
    failed_events = _responses_events(failed.text)
    assert [name for name, _ in failed_events[-2:]] == ["error", "response.failed"]
    assert failed_events[-1][1]["response"]["status"] == "failed"


def _duplicate_tool(tool_type: str) -> dict:
    if tool_type == "custom":
        return {"type": "custom", "name": "duplicate"}
    if tool_type == "namespace":
        return {
            "type": "namespace",
            "name": "duplicate",
            "description": "Duplicate namespace.",
            "tools": [
                {
                    "type": "function",
                    "name": "nested",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
        }
    return {
        "type": "function",
        "name": "duplicate",
        "parameters": {"type": "object", "properties": {}},
    }


@pytest.mark.parametrize("stream", [False, True], ids=["nonstream", "stream"])
@pytest.mark.parametrize(
    ("first_type", "second_type"),
    [
        ("function", "custom"),
        ("function", "function"),
        ("custom", "custom"),
        ("function", "namespace"),
        ("namespace", "namespace"),
    ],
)
def test_duplicate_top_level_tool_names_fail_before_inference_or_reclassification(
    monkeypatch,
    stream,
    first_type,
    second_type,
):
    inference_called = False

    def unexpected_generation(*_args, **_kwargs):
        nonlocal inference_called
        inference_called = True
        return _fake_generation("must not run")

    monkeypatch.setattr(openai, "_run_generation", unexpected_generation)
    response = TestClient(create_app(_fake_state())).post(
        "/v1/responses",
        json={
            "input": "Use the duplicate tool.",
            "stream": stream,
            "tools": [
                _duplicate_tool(first_type),
                _duplicate_tool(second_type),
            ],
        },
    )

    assert response.status_code == 400
    assert inference_called is False
    message = response.json()["error"]["message"]
    assert "tools[1].name='duplicate' duplicates tools[0].name" in message
    assert f"({second_type} vs {first_type})" in message
    assert "top-level tool names must be unique" in message


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"input": "hi", "previous_response_id": "resp_old"}, "previous_response_id"),
        ({"input": "hi", "background": True}, "background=true"),
        ({"input": "hi", "store": True}, "store=true"),
        ({"input": "hi", "conversation": "conv_123"}, "unsupported field(s)"),
        (
            {"input": "hi", "tools": [{"type": "tool_search"}]},
            "hosted tool type(s) unavailable",
        ),
        (
            {"input": "hi", "max_output_tokens": 4, "max_tokens": 5},
            "disagree",
        ),
        (
            {
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": "call_old",
                        "output": "x",
                    }
                ]
            },
            "matching function_call",
        ),
    ],
)
def test_unsupported_or_stateful_requests_fail_precisely(body, message):
    response = TestClient(create_app(_fake_state())).post("/v1/responses", json=body)

    assert response.status_code == 400
    assert message in response.json()["error"]["message"]


@pytest.mark.parametrize("emit_done", [False, True], ids=["eof", "done_without_finish"])
def test_stream_partial_deltas_without_terminal_finish_reason_fails_closed(emit_done):
    errors: list[BaseException] = []

    async def chat_sse():
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":"partial"},'
            '"finish_reason":null}]}\n\n'
        )
        if emit_done:
            yield "data: [DONE]\n\n"

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_truncated",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
                on_error=errors.append,
            )
        ]

    events = _responses_events("".join(asyncio.run(collect())))
    names = [name for name, _ in events]
    assert "response.completed" not in names
    assert names[-2:] == ["error", "response.failed"]
    assert events[-1][1]["response"]["status"] == "failed"
    assert len(errors) == 1


def test_stream_trailing_usage_only_chunk_preserves_finish_reason_and_usage():
    errors: list[BaseException] = []

    async def chat_sse():
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":"cut"},'
            '"finish_reason":null}]}\n\n'
        )
        yield (
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n\n'
        )
        yield (
            'data: {"choices":[],"usage":{"prompt_tokens":5,'
            '"completion_tokens":2,"total_tokens":7}}\n\n'
        )
        yield "data: [DONE]\n\n"

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_trailing_usage",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
                on_error=errors.append,
            )
        ]

    events = _responses_events("".join(asyncio.run(collect())))
    assert errors == []
    assert events[-1][0] == "response.incomplete"
    final_resp = events[-1][1]["response"]
    assert final_resp["incomplete_details"] == {"reason": "max_output_tokens"}
    assert final_resp["usage"]["input_tokens"] == 5
    assert final_resp["usage"]["output_tokens"] == 2
    assert final_resp["usage"]["total_tokens"] == 7


def test_stream_upstream_error_propagates_code_and_logs_response_id(caplog):
    import logging

    async def chat_sse():
        yield (
            'data: {"error":{"code":"rate_limit_exceeded",'
            '"message":"too many requests"}}\n\n'
        )

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_custom_code",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
            )
        ]

    with caplog.at_level(logging.ERROR, logger="mtplx.server"):
        events = _responses_events("".join(asyncio.run(collect())))

    assert [name for name, _ in events[-2:]] == ["error", "response.failed"]
    assert events[-2][1]["code"] == "rate_limit_exceeded"
    assert events[-1][1]["response"]["error"] == {
        "code": "rate_limit_exceeded",
        "message": "too many requests",
    }
    assert any(
        "response_id=resp_custom_code" in r.getMessage()
        and "rate_limit_exceeded" in r.getMessage()
        for r in caplog.records
    )


def test_stream_malformed_trailing_usage_emits_error_and_failed_and_invokes_on_error():
    """Malformed trailing usage chunk (e.g. prompt_tokens='oops') must never
    escape finalization as an unhandled ValueError: it must emit error +
    response.failed and invoke on_error with tracked token counts."""
    recorded: list[tuple[BaseException, int, int]] = []

    def on_error(exc: BaseException, *, prompt_tokens: int = 0, completion_tokens: int = 0):
        recorded.append((exc, prompt_tokens, completion_tokens))

    async def chat_sse():
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":"hello"},'
            '"finish_reason":null}]}\n\n'
        )
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":" world"},'
            '"finish_reason":"stop"}]}\n\n'
        )
        yield (
            'data: {"choices":[],"usage":{"prompt_tokens":"oops",'
            '"completion_tokens":2,"total_tokens":7}}\n\n'
        )
        yield "data: [DONE]\n\n"

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_bad_usage",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
                prompt_tokens=19,
                on_error=on_error,
            )
        ]

    events = _responses_events("".join(asyncio.run(collect())))
    names = [name for name, _ in events]
    assert "response.completed" not in names
    assert "response.output_item.done" not in names
    assert names[-2:] == ["error", "response.failed"]
    assert events[-1][1]["response"]["status"] == "failed"
    assert len(recorded) == 1
    exc, pt, ct = recorded[0]
    assert isinstance(exc, ValueError)
    assert pt == 19
    assert ct == 2


def test_stream_premature_eof_reports_tracked_prompt_and_completion_tokens():
    """Premature EOF must pass real tracked prompt and completion token counts
    to on_error rather than hardcoding 0."""
    recorded: list[tuple[BaseException, int, int]] = []

    def on_error(exc: BaseException, *, prompt_tokens: int = 0, completion_tokens: int = 0):
        recorded.append((exc, prompt_tokens, completion_tokens))

    async def chat_sse():
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":"one"},'
            '"finish_reason":null}]}\n\n'
        )
        yield (
            'data: {"choices":[{"index":0,"delta":{"content":" two"},'
            '"finish_reason":null}],"mtplx_progress":{"completion_tokens":5}}\n\n'
        )

    async def collect() -> list[str]:
        return [
            frame
            async for frame in responses_api.stream_from_chat_sse(
                chat_sse(),
                response_id="resp_eof_tokens",
                model="mtplx",
                response_fields={},
                custom_tool_names=set(),
                namespace_functions={},
                prompt_tokens=42,
                on_error=on_error,
            )
        ]

    events = _responses_events("".join(asyncio.run(collect())))
    assert [name for name, _ in events[-2:]] == ["error", "response.failed"]
    assert len(recorded) == 1
    _exc, pt, ct = recorded[0]
    assert pt == 42
    assert ct == 5
