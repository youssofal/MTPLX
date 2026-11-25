"""Regression tests for Issue #584 (OpenCode screenshot vision turns + tool calling).

OpenCode's ``User-Agent`` selects ``tool_prompt_mode="compact"`` for text-only
coding turns, omitting the chat template's native ``# Tools`` JSON schema block.
When the conversation includes screenshot/image attachments, compact mode leaves
the model without the native schema block and parameter descriptions, causing
corrupted ``<parameter=...>`` tool-call output (such as ``<parameter=290>``
instead of ``<parameter=x>290</parameter>``).

On vision turns (Law 1), OpenCode requests automatically promote to ``hybrid``
(``source="client:opencode:vision"``), producing the exact same prompt rendering
and native tool schema anchoring as standard clients (e.g. ``Python-urllib``),
while text-only OpenCode turns remain on ``compact``.
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import pytest

from mtplx.server import openai
from mtplx.server.omlx_bridge.tool_calling import parse_tool_calls
from tests.test_server_openai import CaptureTokenizer, _fake_state


TINY_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)

TAKE_SCREENSHOT = {
    "type": "function",
    "function": {
        "name": "take_screenshot",
        "description": "Take a screenshot",
        "parameters": {"type": "object", "properties": {}},
    },
}

CLICK_XY = {
    "type": "function",
    "function": {
        "name": "click_xy",
        "description": "Click at x, y in CSS pixels",
        "parameters": {
            "type": "object",
            "required": ["x", "y"],
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
            },
        },
    },
}

REPRO_TOOLS = [TAKE_SCREENSHOT, CLICK_XY]


def _vision_repro_messages() -> list[openai.ChatMessage]:
    """Exact Issue #584 screenshot-then-click conversation structure."""
    return [
        openai.ChatMessage(role="system", content="You are a browser agent."),
        openai.ChatMessage(
            role="user",
            content="Click the Delete account button on the open page.",
        ),
        openai.ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "take_screenshot", "arguments": "{}"},
                }
            ],
        ),
        openai.ChatMessage(
            role="tool",
            tool_call_id="call_1",
            content="Screenshot taken",
        ),
        openai.ChatMessage(
            role="user",
            content=[
                {"type": "text", "text": "Attached media from tool result:"},
                {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URL}},
            ],
        ),
    ]


def _text_only_messages() -> list[openai.ChatMessage]:
    return [
        openai.ChatMessage(role="system", content="You are a coding agent."),
        openai.ChatMessage(role="user", content="Read app.py and summarize it."),
    ]


def test_messages_contain_vision_images_detects_all_multimodal_shapes() -> None:
    assert openai._messages_contain_vision_images(_text_only_messages()) is False
    assert openai._messages_contain_vision_images([]) is False
    assert openai._messages_contain_vision_images(None) is False

    # OpenAI chat completions image_url part
    assert openai._messages_contain_vision_images(_vision_repro_messages()) is True

    # Anthropic image block
    anthropic_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this screenshot"},
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": "AAAA",
                    },
                },
            ],
        }
    ]
    assert openai._messages_contain_vision_images(anthropic_msgs) is True

    # Responses API input_image block
    responses_msgs = [
        {
            "role": "user",
            "content": [{"type": "input_image", "image_url": TINY_PNG_DATA_URL}],
        }
    ]
    assert openai._messages_contain_vision_images(responses_msgs) is True

    # Nested tool_result image attachment
    nested_tool_msgs = [
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "call_1",
                    "content": [
                        {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URL}}
                    ],
                }
            ],
        }
    ]
    assert openai._messages_contain_vision_images(nested_tool_msgs) is True

    # Pre-flattened vision placeholder string
    placeholder_msgs = [
        openai.ChatMessage(
            role="user",
            content=f"Look here: {openai._VISION_PLACEHOLDER}",
        )
    ]
    assert openai._messages_contain_vision_images(placeholder_msgs) is True


def test_tool_prompt_mode_promotes_opencode_vision_to_hybrid_and_preserves_text_compact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_AGENT_REWRITES", raising=False)
    args = argparse.Namespace(tool_prompt_mode="hybrid", backend_id=None)
    backend = SimpleNamespace(backend_id="qwen3_5_native_mtp", required_tool_prompt_mode=None)
    headers = {"user-agent": "opencode/1.18.32"}

    # Text-only OpenCode turn keeps compact mode.
    mode_text, res_text = openai._tool_prompt_mode_for_request(
        args,
        headers=headers,
        metadata={},
        tools_active=True,
        backend=backend,
        has_vision_input=False,
    )
    assert mode_text == "compact"
    assert res_text["tool_prompt_mode_source"] == "client:opencode"

    # Vision OpenCode turn promotes to hybrid mode.
    mode_vis, res_vis = openai._tool_prompt_mode_for_request(
        args,
        headers=headers,
        metadata={},
        tools_active=True,
        backend=backend,
        has_vision_input=True,
    )
    assert mode_vis == "hybrid"
    assert res_vis["tool_prompt_mode_source"] == "client:opencode:vision"

    # Explicit request header override still outranks client vision promotion.
    mode_override, res_override = openai._tool_prompt_mode_for_request(
        args,
        headers={**headers, "x-mtplx-tool-prompt-mode": "compact"},
        metadata={},
        tools_active=True,
        backend=backend,
        has_vision_input=True,
    )
    assert mode_override == "compact"
    assert res_override["tool_prompt_mode_source"] == "request"

    # MTPLX_AGENT_REWRITES=off still outranks client vision promotion.
    monkeypatch.setenv("MTPLX_AGENT_REWRITES", "off")
    mode_off, res_off = openai._tool_prompt_mode_for_request(
        args,
        headers=headers,
        metadata={},
        tools_active=True,
        backend=backend,
        has_vision_input=True,
    )
    assert mode_off == "native"
    assert res_off["tool_prompt_mode_source"] == "agent_rewrites_off"


def test_resolve_request_policy_opencode_vision_matches_standard_client_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_AGENT_REWRITES", raising=False)
    state = _fake_state()
    vision_request = openai.ChatCompletionRequest(
        messages=_vision_repro_messages(),
        tools=REPRO_TOOLS,
    )

    opencode_policy = openai.resolve_request_policy(
        state,
        vision_request,
        headers={"user-agent": "opencode/1.18.32"},
        metadata={},
    )
    urllib_policy = openai.resolve_request_policy(
        state,
        vision_request,
        headers={"user-agent": "Python-urllib/3.12"},
        metadata={},
    )

    assert opencode_policy.tool_prompt_mode == "hybrid"
    assert opencode_policy.template_tool_prompt_mode == "hybrid"
    assert opencode_policy.postcommit_tool_prompt_mode == "hybrid"
    assert (
        opencode_policy.tool_prompt_mode_resolution["tool_prompt_mode_source"]
        == "client:opencode:vision"
    )
    assert urllib_policy.tool_prompt_mode == "hybrid"

    # Render both prompts through CaptureTokenizer and confirm OpenCode vision
    # delivers the exact same native tool schemas + messages as Python-urllib.
    tok_opencode = CaptureTokenizer()
    openai._encode_messages_uncached(
        tok_opencode,
        opencode_policy.messages_for_generation,
        enable_thinking=False,
        tools=opencode_policy.prompt_tool_specs,
        tool_prompt_mode=opencode_policy.template_tool_prompt_mode,
    )
    tok_urllib = CaptureTokenizer()
    openai._encode_messages_uncached(
        tok_urllib,
        urllib_policy.messages_for_generation,
        enable_thinking=False,
        tools=urllib_policy.prompt_tool_specs,
        tool_prompt_mode=urllib_policy.template_tool_prompt_mode,
    )

    rendered_oc, kwargs_oc = tok_opencode.calls[-1]
    rendered_ur, kwargs_ur = tok_urllib.calls[-1]
    # Native tool definitions (including descriptions and parameter schemas) are
    # handed directly to the chat template — NOT stripped to None as in compact.
    assert kwargs_oc.get("tools") == REPRO_TOOLS
    assert kwargs_oc == kwargs_ur
    assert rendered_oc == rendered_ur

    # Follow-up text turn in the same session (screenshot still in history)
    # stays on hybrid so the cached prefix does not flip back to compact.
    followup_messages = _vision_repro_messages() + [
        openai.ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "click_xy", "arguments": '{"x": 290, "y": 399}'},
                }
            ],
        ),
        openai.ChatMessage(role="tool", tool_call_id="call_2", content="Clicked"),
        openai.ChatMessage(role="user", content="Confirm the button was clicked."),
    ]
    followup_policy = openai.resolve_request_policy(
        state,
        openai.ChatCompletionRequest(messages=followup_messages, tools=REPRO_TOOLS),
        headers={"user-agent": "opencode/1.18.32"},
        metadata={},
    )
    assert followup_policy.tool_prompt_mode == "hybrid"
    assert (
        followup_policy.tool_prompt_mode_resolution["tool_prompt_mode_source"]
        == "client:opencode:vision"
    )

    # Text-only OpenCode turn (no screenshots in history) stays on compact.
    text_policy = openai.resolve_request_policy(
        state,
        openai.ChatCompletionRequest(messages=_text_only_messages(), tools=REPRO_TOOLS),
        headers={"user-agent": "opencode/1.18.32"},
        metadata={},
    )
    assert text_policy.tool_prompt_mode == "compact"
    assert (
        text_policy.tool_prompt_mode_resolution["tool_prompt_mode_source"]
        == "client:opencode"
    )


def test_resolve_request_policy_opencode_tool_result_image_promotes_to_hybrid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MTPLX_AGENT_REWRITES", raising=False)
    state = _fake_state()
    messages = [
        openai.ChatMessage(role="system", content="You are a browser agent."),
        openai.ChatMessage(role="user", content="Take a screenshot and click."),
        openai.ChatMessage(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "take_screenshot", "arguments": "{}"},
                }
            ],
        ),
        openai.ChatMessage(
            role="tool",
            tool_call_id="call_1",
            content=[
                {"type": "text", "text": "Screenshot attached"},
                {"type": "image_url", "image_url": {"url": TINY_PNG_DATA_URL}},
            ],
        ),
    ]
    policy = openai.resolve_request_policy(
        state,
        openai.ChatCompletionRequest(messages=messages, tools=REPRO_TOOLS),
        headers={"user-agent": "opencode/1.18.32"},
        metadata={},
    )
    assert policy.tool_prompt_mode == "hybrid"
    assert (
        policy.tool_prompt_mode_resolution["tool_prompt_mode_source"]
        == "client:opencode:vision"
    )


def test_well_formed_click_xy_xml_tool_call_parses_cleanly() -> None:
    raw = (
        "<tool_call>\n"
        "<function=click_xy>\n"
        "<parameter=x>\n290\n</parameter>\n"
        "<parameter=y>\n399\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    extracted = parse_tool_calls(raw, tokenizer=None, tools=REPRO_TOOLS)
    assert extracted.status == "parsed"
    assert extracted.tool_calls is not None and len(extracted.tool_calls) == 1
    fn = extracted.tool_calls[0]["function"]
    assert fn["name"] == "click_xy"
    args = json.loads(fn["arguments"])
    assert args == {"x": 290, "y": 399}
