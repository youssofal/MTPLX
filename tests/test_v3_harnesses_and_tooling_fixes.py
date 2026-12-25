"""Unit tests for MTPLX v3 agent harnesses, tool-calling integrity, prefix cache,
Overdrive safety, SmartFanController fence, and Forge/Catalog parity fixes.
"""

from __future__ import annotations

import hashlib
import io
import json
import signal
import subprocess
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mtplx import model_catalog, overdrive, release_gates, thermal
from mtplx.commands import forge_day_zero, forge_fp16, public
from mtplx.server import openai, responses as responses_api
from mtplx.tokenizers.qwen4_encoder import TOOL_CALL_CLOSE, TOOL_CALL_OPEN, encode_qwen4_chat
from tests.test_server_openai import CaptureTokenizer, _fake_state, _fake_streaming_generation


# ---------------------------------------------------------------------------
# 1. P0 Release Gates: V3 Agent Harnesses Enabled
# ---------------------------------------------------------------------------


def test_v3_agent_clients_release_gate_enabled():
    assert release_gates.V3_AGENT_CLIENTS is True
    for name in ("claude-code", "claude", "codex", "deepseek-harness", "deepseek", "dsh"):
        assert release_gates.offered(name) is True
    for client in ("claude-code", "codex", "deepseek-harness"):
        parsed = openai.parse_args(["--launch-agent-client", client])
        assert parsed.launch_agent_client == client


# ---------------------------------------------------------------------------
# 2. P0 Flash-Next (qwen4_exp) Hijack Fix
# ---------------------------------------------------------------------------


def test_flash_next_model_types_separated_from_released_qwen4(tmp_path: Path):
    for released in ("qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text"):
        assert openai._extract_qwen4_model_type_from_obj({"model_type": released}) == released

    for exp in ("qwen4_exp", "qwen4_exp_text"):
        assert openai._extract_qwen4_model_type_from_obj({"model_type": exp}) is None
        assert openai._extract_qwen4_model_type_from_obj({"model_type": exp}, include_exp=True) == exp

    # Flash-Next state with backend_id="qwen4_exp" and model_type="qwen4_exp" must NOT
    # be hijacked into the released Qwen4 clean-room encoder.
    flash_dir = tmp_path / "Qwen3.8-Flash-Next"
    flash_dir.mkdir()
    (flash_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    flash_state = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_exp"),
        runtime=SimpleNamespace(
            backend_id="qwen4_exp",
            model_path=flash_dir,
            config={"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}},
            tokenizer=CaptureTokenizer(),
        ),
    )
    assert openai._qwen4_model_type_for_state(flash_state) is None
    assert openai._is_qwen4_state(flash_state) is False

    # Even if config lacks model_type, backend_id="qwen4_exp" alone must not trigger
    # the released Qwen4 clean-room encoder.
    bare_exp_state = SimpleNamespace(
        args=SimpleNamespace(),
        runtime=SimpleNamespace(
            backend_id="qwen4_exp",
            model_path=tmp_path / "no-template",
            config={},
            tokenizer=CaptureTokenizer(),
        ),
    )
    assert openai._qwen4_model_type_for_state(bare_exp_state) is None

    # A model with its own chat_template.jinja is not hijacked either.
    jinja_state = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_moe"),
        runtime=SimpleNamespace(
            backend_id="qwen4_exp",
            model_path=flash_dir,
            config={"model_type": "qwen4_moe"},
            tokenizer=CaptureTokenizer(),
        ),
    )
    assert openai._qwen4_model_type_for_state(jinja_state) is None

    # Released Qwen4 without chat_template.jinja routes to the clean-room encoder.
    q4_dir = tmp_path / "Qwen4-35B-A3B"
    q4_dir.mkdir()
    released_state = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_moe"),
        runtime=SimpleNamespace(
            backend_id="qwen4_exp",
            model_path=q4_dir,
            config={"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}},
            tokenizer=CaptureTokenizer(),
        ),
    )
    assert openai._qwen4_model_type_for_state(released_state) == "qwen4_moe"
    assert openai._is_qwen4_state(released_state) is True


def _qwen4_own_jinja_state(tmp_path: Path) -> SimpleNamespace:
    """A released qwen4_moe pack that ships its own chat_template.jinja."""
    pack = tmp_path / "Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
    pack.mkdir()
    (pack / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (pack / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}),
        encoding="utf-8",
    )
    return SimpleNamespace(
        args=SimpleNamespace(
            model=str(pack),
            model_type=None,
            reasoning_effort=None,
            enable_thinking=True,
            reasoning_parser="qwen4",
        ),
        runtime=SimpleNamespace(
            model_type="qwen4_moe",
            model_path=pack,
            config={"model_type": "qwen4_moe"},
            tokenizer=CaptureTokenizer(),
        ),
    )


def test_the_served_pack_is_read_for_the_first_question_only(tmp_path: Path, monkeypatch):
    """A request asks some sixty times what model it is served by. The pack's
    config.json is parsed once, and again only when the server's model changes."""
    from mtplx.backends.descriptors import descriptor_from_runtime

    state = _qwen4_own_jinja_state(tmp_path)
    state.backend_descriptor = descriptor_from_runtime(state.runtime, state.args)
    parsed: list[str] = []
    parse = openai._served_model_config
    monkeypatch.setattr(openai, "_served_model_config", lambda args: parsed.append(args.model) or parse(args))

    def facts() -> tuple[Any, ...]:
        return (
            openai._released_qwen4_model_type_for_state(state),
            openai._model_family_for_state(state),
            openai._backend_descriptor(state),
        )

    first = facts()
    assert first[:2] == ("qwen4_moe", "qwen4_moe")
    assert [facts() for _ in range(20)] == [first] * 20 and len(parsed) == 1
    # The lane's depth ceiling belongs to the launch, not to the model: read every time.
    state.args._lane_depth_ceiling = first[2].draft_semantics.maximum + 2
    assert openai._backend_descriptor(state).draft_semantics.maximum == first[2].draft_semantics.maximum + 2
    # Another model on the same state: nothing of the old one answers.
    other = tmp_path / "Qwen3.8-27B"
    other.mkdir()
    state.runtime = SimpleNamespace(backend_id="qwen3_next", model_path=other, tokenizer=CaptureTokenizer())
    state.args.model = str(other)
    assert openai._released_qwen4_model_type_for_state(state) is None
    assert openai._model_family_for_state(state) == "qwen3_8" and len(parsed) == 2


def _qwen4_effort_pair(state: Any, effort: str | None) -> tuple[bool, str | None]:
    request = openai.ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort=effort,
    )
    thinking = openai._thinking_enabled_for_request(state, request)
    resolved = openai._reasoning_effort_for_state(
        state, thinking_enabled=thinking, request_effort=request.reasoning_effort
    )
    return thinking, resolved


def test_qwen4_own_jinja_pack_keeps_qwen4_effort_ladder(tmp_path: Path):
    state = _qwen4_own_jinja_state(tmp_path)
    # The pack still renders through its own Jinja template (encoder choice unchanged) ...
    assert openai._state_has_own_jinja_chat_template(state) is True
    assert openai._qwen4_model_type_for_state(state) is None
    # ... but the model is still Qwen4, so the Qwen4 effort ladder applies.
    assert openai._released_qwen4_model_type_for_state(state) == "qwen4_moe"
    assert openai._uses_qwen4_effort_ladder(state) is True


@pytest.mark.parametrize("effort", ["none", "off", "disable", "disabled", "NONE"])
def test_qwen4_own_jinja_pack_off_aliases_turn_thinking_off(tmp_path: Path, effort: str):
    state = _qwen4_own_jinja_state(tmp_path)
    thinking, resolved = _qwen4_effort_pair(state, effort)
    assert thinking is False
    # The pack template accepts enable_thinking=False only with effort "off" or none.
    assert resolved == "off"


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        ("low", "low"),
        ("minimal", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
        (None, "high"),
    ],
)
def test_qwen4_own_jinja_pack_thinking_efforts_unchanged(
    tmp_path: Path, effort: str | None, expected: str
):
    state = _qwen4_own_jinja_state(tmp_path)
    thinking, resolved = _qwen4_effort_pair(state, effort)
    assert thinking is True
    assert resolved == expected


def test_qwen4_own_jinja_pack_explicit_enable_thinking_false_still_wins(tmp_path: Path):
    state = _qwen4_own_jinja_state(tmp_path)
    request = openai.ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="low",
        chat_template_kwargs={"enable_thinking": False},
    )
    thinking = openai._thinking_enabled_for_request(state, request)
    assert thinking is False
    assert (
        openai._reasoning_effort_for_state(
            state, thinking_enabled=thinking, request_effort=request.reasoning_effort
        )
        == "off"
    )


def test_flash_next_qwen3_codec_stays_off_qwen4_effort_ladder(tmp_path: Path):
    from mtplx.profiles import FLASH_NEXT_BARE_SPEED_HF_MODEL_ID

    flash_dir = tmp_path / "Qwen3.8-Flash-Next"
    flash_dir.mkdir()
    (flash_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    exp_state = SimpleNamespace(
        args=SimpleNamespace(model_type="qwen4_exp"),
        runtime=SimpleNamespace(
            backend_id="qwen4_exp",
            model_path=flash_dir,
            config={"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}},
            tokenizer=CaptureTokenizer(),
        ),
    )
    assert openai._released_qwen4_model_type_for_state(exp_state) is None
    assert openai._uses_qwen4_effort_ladder(exp_state) is False

    args = openai.parse_args(["--model", FLASH_NEXT_BARE_SPEED_HF_MODEL_ID, "--warmup-tokens", "0"])
    openai._apply_backend_server_defaults(args, explicit_flags={"model"})
    state = SimpleNamespace(
        args=args,
        runtime=SimpleNamespace(model_path=Path(FLASH_NEXT_BARE_SPEED_HF_MODEL_ID)),
        model_id=FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    )
    assert openai._uses_qwen4_effort_ladder(state) is False
    assert openai._reasoning_effort_for_state(state, thinking_enabled=True) == "xhigh"
    assert (
        openai._reasoning_effort_for_state(state, thinking_enabled=True, request_effort="medium")
        == "medium"
    )
    assert (
        openai._reasoning_effort_for_state(state, thinking_enabled=True, request_effort="low")
        == "low"
    )
    assert openai._reasoning_effort_for_state(state, thinking_enabled=False) is None


# Effort block of the shipped Qwen4 pack template (chat_template.jinja lines
# 94-114), with the system line and the generation prompt of the same file.
_QWEN4_PACK_EFFORT_TEMPLATE = r"""
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking ' ~ enable_thinking ~ '. Expected true, false or none.') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\n' + 'Reasoning effort is set to ' + effort + '.' + '<|im_end|>\n' -}}
{%- for message in messages -%}
    {{- '<|im_start|>' + message['role'] + '\n' + (message.get('content') or '') + '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {{- '<think>' -}}
    {%- if effort == 'off' -%}
        {{- '</think>' -}}
    {%- endif -%}
{%- endif -%}
"""


class _Qwen4PackTemplateTokenizer:
    """Renders the Qwen4 pack effort block with jinja2, like the HF chat-template env."""

    def __init__(self):
        import jinja2
        import jinja2.sandbox

        env = jinja2.sandbox.ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        env.globals["raise_exception"] = raise_exception
        self.chat_template = _QWEN4_PACK_EFFORT_TEMPLATE
        self._template = env.from_string(_QWEN4_PACK_EFFORT_TEMPLATE)

    def apply_chat_template(self, messages, **kwargs):
        render_kwargs = {key: value for key, value in kwargs.items() if key != "tokenize"}
        rendered = self._template.render(messages=messages, **render_kwargs)
        if kwargs.get("tokenize"):
            return [ord(char) for char in rendered]
        return rendered

    def encode(self, text, **_kwargs):
        return [ord(char) for char in str(text)]

    def decode(self, tokens, **_kwargs):
        return "".join(chr(int(token)) for token in tokens)


@pytest.mark.parametrize(
    ("effort", "open_think", "directive"),
    [
        ("none", False, "Reasoning effort is set to off."),
        ("off", False, "Reasoning effort is set to off."),
        ("low", True, "Reasoning effort is set to low."),
    ],
)
def test_qwen4_own_jinja_pack_template_render_off_aliases_close_think(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, effort: str, open_think: bool, directive: str
):
    monkeypatch.setenv("MTPLX_CHAT_ENCODE_CACHE", "off")
    state = _qwen4_own_jinja_state(tmp_path)
    tokenizer = _Qwen4PackTemplateTokenizer()
    (Path(state.runtime.model_path) / "chat_template.jinja").write_text(
        _QWEN4_PACK_EFFORT_TEMPLATE, encoding="utf-8"
    )
    state.runtime.tokenizer = tokenizer
    request = openai.ChatCompletionRequest(
        model="m", messages=[{"role": "user", "content": "Say hi."}], reasoning_effort=effort
    )
    thinking, resolved = _qwen4_effort_pair(state, effort)
    # The Jinja pack keeps its own template: no clean-room encoder model type.
    assert openai._qwen4_model_type_for_state(state) is None
    ids = openai._encode_messages(
        tokenizer,
        list(request.messages),
        enable_thinking=thinking,
        reasoning_effort=resolved,
        qwen4_model_type=None,
    )
    text = tokenizer.decode(list(ids))
    tail = text[text.rfind("<|im_start|>assistant") :]
    assert (tail.rfind("<think>") > tail.rfind("</think>")) is open_think
    assert directive in text
    if not open_think:
        assert "Reasoning effort is set to low" not in text


def test_qwen4_own_jinja_pack_enable_thinking_true_with_off_resolves_high(tmp_path: Path):
    state = _qwen4_own_jinja_state(tmp_path)
    request = openai.ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="off",
        chat_template_kwargs={"enable_thinking": True},
    )
    # The request path (request_policy) calls these two functions. The pair
    # (True, "off") makes the pack template raise "Conflicting thinking
    # settings", so the conflict must resolve to the ladder default "high",
    # like resolve_qwen4_reasoning_effort does for the Qwen4 encoder.
    thinking = openai._thinking_enabled_for_request(state, request)
    resolved = openai._reasoning_effort_for_state(
        state, thinking_enabled=thinking, request_effort=request.reasoning_effort
    )
    assert (thinking, resolved) == (True, "high")


def test_qwen4_own_jinja_pack_server_default_off_stays_off(tmp_path: Path):
    state = _qwen4_own_jinja_state(tmp_path)
    state.args.reasoning_effort = "off"
    # A server started with --reasoning-effort off serves thinking off ...
    assert _qwen4_effort_pair(state, None) == (False, "off")
    # ... and health and settings report the served default "off".
    assert openai._resolved_reasoning_effort_for_state(state) == "off"
    # A client effort still overrides the server default.
    assert _qwen4_effort_pair(state, "low") == (True, "low")


def test_qwen4_own_jinja_pack_server_thinking_off(tmp_path: Path):
    state = _qwen4_own_jinja_state(tmp_path)
    state.args.enable_thinking = False
    thinking, resolved = _qwen4_effort_pair(state, None)
    # The pack template accepts enable_thinking=False only with effort "off" or none.
    assert (thinking, resolved) == (False, "off")
    # The served default (health, settings) stays None when the server has thinking off.
    assert openai._resolved_reasoning_effort_for_state(state) is None


def test_qwen4_own_jinja_pack_codex_default_reasoning_level_unchanged(tmp_path: Path):
    pack = _qwen4_own_jinja_state(tmp_path).runtime.model_path
    state = _fake_state()
    state.model_id = "mtplx-qwen4-own-jinja"
    state.args.model = str(pack)
    state.args.reasoning_effort = "auto"
    state.runtime.model_path = pack
    state.runtime.model_type = "qwen4_moe"
    state.runtime.config = {"model_type": "qwen4_moe"}
    assert openai._uses_qwen4_effort_ladder(state) is True
    client = TestClient(openai.create_app(state))
    body = client.get("/v1/models", headers={"x-mtplx-client": "codex"}).json()
    # Ladder default (QWEN4_DEFAULT_EFFORT) and qwen4 codec default are both "high".
    assert body["models"][0]["default_reasoning_level"] == "high"


def test_qwen4_own_jinja_pack_other_effort_codec_keeps_generic_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from mtplx.backends.descriptors import QWEN3_8_REASONING_CODEC, QWEN4_REASONING_CODEC

    state = _qwen4_own_jinja_state(tmp_path)
    monkeypatch.setattr(openai, "_reasoning_codec_for_state", lambda _state: QWEN4_REASONING_CODEC)
    assert openai._uses_qwen4_effort_ladder(state) is True
    # A pack Jinja whose family codec has another effort vocabulary keeps the generic path.
    monkeypatch.setattr(openai, "_reasoning_codec_for_state", lambda _state: QWEN3_8_REASONING_CODEC)
    assert openai._uses_qwen4_effort_ladder(state) is False


def test_flash_next_keeps_jinja_template_medium_effort_and_tool_response_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    flash_dir = tmp_path / "Qwen3.8-Flash-Next-MTPLX-Bare-Speed"
    flash_dir.mkdir()
    (flash_dir / "chat_template.jinja").write_text("jinja-template", encoding="utf-8")

    state = _fake_state()
    state.args.stats_footer = False
    state.args.model_type = "qwen4_exp"
    state.runtime.backend_id = "qwen4_exp"
    state.runtime.model_path = flash_dir
    state.runtime.config = {
        "model_type": "qwen4_exp",
        "text_config": {"model_type": "qwen4_exp_text"},
    }
    tokenizer = CaptureTokenizer()
    state.runtime.tokenizer = tokenizer

    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation("<think>ok</think>Done."))
    client = TestClient(openai.create_app(state))
    response = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass", "x-mtplx-client": "opencode"},
        json={
            "model": state.model_id,
            "messages": [
                {"role": "user", "content": "Inspect"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "print(1)"},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                    },
                }
            ],
            "reasoning_effort": "medium",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert not body["mtplx_stats"].get("qwen4_encoder_active")
    # CaptureTokenizer.apply_chat_template was invoked (Jinja path, not encode_qwen4_chat).
    assert tokenizer.calls, "Flash-Next must render through its Jinja chat_template path"
    messages, kwargs = tokenizer.calls[-1]
    assert kwargs["reasoning_effort"] == "medium"
    assert any(m.get("role") == "tool" for m in messages)


# ---------------------------------------------------------------------------
# 3A. P1 early_tool_cancel_used: Never Abort Parallel Tool Calls on Slow Rounds
# ---------------------------------------------------------------------------


def _two_read_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]


def _parse_sse(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("data: ") :])
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def test_parallel_streaming_tool_calls_survive_slow_inter_call_pause(
    monkeypatch: pytest.MonkeyPatch,
):
    state = _fake_state()
    state.args.stats_footer = False
    state.args.stream_interval = 1
    state.runtime.tokenizer = CaptureTokenizer()
    client = TestClient(openai.create_app(state))

    call_1 = "<tool_call>\n<function=read_file>\n<parameter=path>a.py</parameter>\n</function>\n</tool_call>\n"
    call_2 = "<tool_call>\n<function=read_file>\n<parameter=path>b.py</parameter>\n</function>\n</tool_call>"
    full_text = call_1 + call_2

    def slow_parallel_generation(_state, _prompt_ids, **kwargs):
        cb = kwargs["token_callback"]
        cancel_event = kwargs["cancel_event"]
        cb([ord(c) for c in call_1])
        # Pause longer than STREAM_TOOL_CALL_FINISH_GRACE_S (0.05s) to simulate
        # a slow long-context round (>0.25s) before the second parallel call arrives.
        time.sleep(0.15)
        assert not cancel_event.is_set(), "Parallel tool call must NOT be aborted by 50ms timer"
        cb([ord(c) for c in call_2])
        tokens = [ord(c) for c in full_text]
        return {
            "text": full_text,
            "tokens": tokens,
            "stats": {
                "generation_mode": kwargs["generation_mode"],
                "mtp_depth": kwargs["depth"],
                "completion_tokens": len(tokens),
            },
            "prompt_tokens": 3,
            "completion_tokens": len(tokens),
            "finish_reason": "stop",
        }

    monkeypatch.setattr(openai, "_run_generation", slow_parallel_generation)
    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Read both files."}],
            "tools": _two_read_tools(),
            "parallel_tool_calls": True,
            "stream": True,
            "max_tokens": 256,
        },
    ) as resp:
        body = "".join(resp.iter_text())

    assert resp.status_code == 200
    payloads = _parse_sse(body)
    by_index: dict[int, dict[str, str]] = {}
    for payload in payloads:
        for tc in payload["choices"][0].get("delta", {}).get("tool_calls", []):
            slot = by_index.setdefault(tc["index"], {"name": "", "arguments": ""})
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] += fn["name"]
            if fn.get("arguments"):
                slot["arguments"] += fn["arguments"]

    assert sorted(by_index) == [0, 1]
    assert json.loads(by_index[0]["arguments"]) == {"path": "a.py"}
    assert json.loads(by_index[1]["arguments"]) == {"path": "b.py"}
    final = [p for p in payloads if p["choices"][0]["finish_reason"]][-1]
    assert final["choices"][0]["finish_reason"] == "tool_calls"
    assert final["mtplx_stats"]["early_tool_cancel_used"] is False
    assert final["mtplx_stats"]["tool_call_count"] == 2


def test_parallel_tool_calls_false_still_cancels_after_first_call(
    monkeypatch: pytest.MonkeyPatch,
):
    state = _fake_state()
    state.args.stats_footer = False
    state.args.stream_interval = 1
    state.runtime.tokenizer = CaptureTokenizer()
    client = TestClient(openai.create_app(state))

    call_1 = "<tool_call>\n<function=read_file>\n<parameter=path>a.py</parameter>\n</function>\n</tool_call>\n"
    call_2 = "<tool_call>\n<function=read_file>\n<parameter=path>b.py</parameter>\n</function>\n</tool_call>"
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(call_1 + call_2))

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Read one file."}],
            "tools": _two_read_tools(),
            "parallel_tool_calls": False,
            "stream": True,
            "max_tokens": 256,
        },
    ) as resp:
        body = "".join(resp.iter_text())

    assert resp.status_code == 200
    payloads = _parse_sse(body)
    final = [p for p in payloads if p["choices"][0]["finish_reason"]][-1]
    assert final["mtplx_stats"]["early_tool_cancel_used"] is True
    assert final["mtplx_stats"]["tool_call_count"] == 1


# ---------------------------------------------------------------------------
# 3B. P1 Multi-Tool Fallback at Stream End
# ---------------------------------------------------------------------------


def test_stream_end_multi_tool_fallback_emits_missing_trailing_calls(
    monkeypatch: pytest.MonkeyPatch,
):
    state = _fake_state()
    state.args.stats_footer = False
    state.args.stream_interval = 4
    state.runtime.tokenizer = CaptureTokenizer()
    client = TestClient(openai.create_app(state))

    # Stream emits only Call 1 to the live translator, while final generated text
    # contains Call 1 + Call 2 (matching prefix). Server must recover and emit
    # Call 2 at first_index=1 using the real stream-end parser.
    call_1_text = "<tool_call>\n<function=read_file>\n<parameter=path>first.py</parameter>\n</function>\n</tool_call>"
    call_2_text = "<tool_call>\n<function=read_file>\n<parameter=path>second.py</parameter>\n</function>\n</tool_call>"
    full_text = f"{call_1_text}\n{call_2_text}"

    def _fake_partial_stream_gen(_state, _prompt_ids, **kwargs):
        token_callback = kwargs.get("token_callback")
        streamed_tokens = [ord(ch) for ch in call_1_text]
        if token_callback is not None:
            for i in range(0, len(streamed_tokens), 4):
                token_callback(streamed_tokens[i : i + 4])
        full_tokens = [ord(ch) for ch in full_text]
        return {
            "text": full_text,
            "tokens": full_tokens,
            "stats": {
                "generation_mode": kwargs.get("generation_mode", "ar"),
                "mtp_depth": kwargs.get("depth", 0),
                "completion_tokens": len(full_tokens),
            },
            "prompt_tokens": len(_prompt_ids),
            "completion_tokens": len(full_tokens),
            "finish_reason": "stop",
        }

    monkeypatch.setattr(openai, "_run_generation", _fake_partial_stream_gen)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Read both files."}],
            "tools": _two_read_tools(),
            "parallel_tool_calls": True,
            "stream": True,
            "max_tokens": 256,
        },
    ) as resp:
        body = "".join(resp.iter_text())

    assert resp.status_code == 200
    payloads = _parse_sse(body)
    by_index: dict[int, dict[str, str]] = {}
    for payload in payloads:
        for tc in payload["choices"][0].get("delta", {}).get("tool_calls", []):
            slot = by_index.setdefault(tc["index"], {"id": "", "name": "", "arguments": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                slot["name"] += fn["name"]
            if fn.get("arguments"):
                slot["arguments"] += fn["arguments"]

    assert sorted(by_index) == [0, 1]
    assert by_index[0]["id"] != by_index[1]["id"]
    assert json.loads(by_index[0]["arguments"]) == {"path": "first.py"}
    assert json.loads(by_index[1]["arguments"]) == {"path": "second.py"}
    final = [p for p in payloads if p["choices"][0]["finish_reason"]][-1]
    assert final["mtplx_stats"]["tool_call_count"] == 2
    assert final["mtplx_stats"]["tool_calls_emitted"] == 2


# ---------------------------------------------------------------------------
# 3C. P1 Qwen4 Compact <tool_call> Inside <think>
# ---------------------------------------------------------------------------


def test_qwen4_midline_tool_call_exits_thinking_without_leaking_into_reasoning():
    splitter = openai._ThinkingContentStreamSplitter(
        thinking_enabled=True,
        start_inside_thinking=True,
        tool_names=("read_file",),
        allow_midline_tool_call_exit=True,
    )
    text = (
        "Let me check the file now.<tool_call>\n"
        "<function=read_file>\n<parameter=path>x.py</parameter>\n</function>\n</tool_call>"
    )
    chunks: list[tuple[str, str]] = []
    for i in range(0, len(text), 5):
        chunks.extend(splitter.feed(text[i : i + 5]))
    chunks.extend(splitter.finish())

    reasoning = "".join(part for field, part in chunks if field == "reasoning_content")
    content = "".join(part for field, part in chunks if field == "content")
    assert "Let me check the file now." in reasoning
    assert "<tool_call>" not in reasoning
    assert "<function=read_file>" not in reasoning
    assert content.startswith("<tool_call>")
    assert "<function=read_file>" in content

    # JSON-body <tool_call> mid-line also exits cleanly.
    json_splitter = openai._ThinkingContentStreamSplitter(
        thinking_enabled=True,
        start_inside_thinking=True,
        tool_names=("read_file",),
        allow_midline_tool_call_exit=True,
    )
    json_text = 'Calling tool:<tool_call>{"name":"read_file","arguments":{"path":"x.py"}}</tool_call>'
    j_chunks = [*json_splitter.feed(json_text), *json_splitter.finish()]
    j_reasoning = "".join(p for f, p in j_chunks if f == "reasoning_content")
    j_content = "".join(p for f, p in j_chunks if f == "content")
    assert "<tool_call>" not in j_reasoning
    assert j_content.startswith("<tool_call>")

    # Inside a markdown code fence, <tool_call> MUST stay reasoning.
    fence_splitter = openai._ThinkingContentStreamSplitter(
        thinking_enabled=True,
        start_inside_thinking=True,
        tool_names=("read_file",),
        allow_midline_tool_call_exit=True,
    )
    fence_text = "Example:\n```xml\n<tool_call><function=read_file></function></tool_call>\n```\n</think>Done."
    f_chunks = [*fence_splitter.feed(fence_text), *fence_splitter.finish()]
    f_reasoning = "".join(p for f, p in f_chunks if f == "reasoning_content")
    f_content = "".join(p for f, p in f_chunks if f == "content")
    assert "<tool_call>" in f_reasoning
    assert f_content.strip() == "Done."

    # Prose mentioning <tool_call> NOT followed by <function= or { stays reasoning.
    prose_splitter = openai._ThinkingContentStreamSplitter(
        thinking_enabled=True,
        start_inside_thinking=True,
        tool_names=("read_file",),
        allow_midline_tool_call_exit=True,
    )
    prose_text = "The <tool_call> tag is XML.</think>Answer."
    p_chunks = [*prose_splitter.feed(prose_text), *prose_splitter.finish()]
    p_reasoning = "".join(p for f, p in p_chunks if f == "reasoning_content")
    p_content = "".join(p for f, p in p_chunks if f == "content")
    assert "<tool_call>" in p_reasoning
    assert p_content.strip() == "Answer."


# ---------------------------------------------------------------------------
# 3D. P1 Qwen4 BPE Boundary Parity (No \n< or }\n Cross-Boundary Merges)
# ---------------------------------------------------------------------------


class _BoundaryMergeTokenizer:
    """BPE-like stub that assigns distinct merged token IDs whenever ``\\n<`` or
    ``}\\n`` appear inside a single ``encode()`` call, exposing boundary merges.
    """

    SPECIALS = {
        "<|im_start|>": 1001,
        "<|im_end|>": 1002,
        "<think>": 1003,
        "</think>": 1004,
        TOOL_CALL_OPEN: 1005,
        TOOL_CALL_CLOSE: 1006,
        "<|endoftext|>": 1007,
    }
    MERGED_NL_LT = 99901
    MERGED_BRACE_NL = 99902

    def convert_tokens_to_ids(self, tok: str) -> int | None:
        return self.SPECIALS.get(tok)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("\n<", i):
                ids.append(self.MERGED_NL_LT)
                i += 2
            elif text.startswith("}\n{", i) or text.startswith("}\n<", i):
                ids.append(self.MERGED_BRACE_NL)
                i += 2
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids


def test_qwen4_encoder_preserves_bpe_boundaries_around_tool_call_and_tools_json():
    tok = _BoundaryMergeTokenizer()
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        },
    ]
    t1_msgs = [{"role": "user", "content": "Read a.py"}]
    t2_msgs = [
        {"role": "user", "content": "Read a.py"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "checking",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]

    t1 = encode_qwen4_chat(t1_msgs, tok, tools=tools, enable_thinking=True)
    t2 = encode_qwen4_chat(t2_msgs, tok, tools=tools, enable_thinking=True)
    t1_ids = t1.token_ids
    t2_ids = t2.token_ids

    # Verify explicit separate `"\n"` segments right after every tool JSON schema line
    # and right after every TOOL_CALL_OPEN control token.
    seg_pairs = [(s.kind, s.text) for s in t2.segments]
    tool_json_indices = [
        idx
        for idx, (kind, text) in enumerate(seg_pairs)
        if kind == "text" and text.startswith('{"type": "function"')
    ]
    assert len(tool_json_indices) == 2
    for idx in tool_json_indices:
        assert seg_pairs[idx + 1] == ("text", "\n")

    # Zero merged `}\n{` / `}\n<` tokens at `<tools>` JSON line boundaries!
    # Check each `<tools>` JSON segment directly so the literal `{parameter-value}\n</parameter>`
    # example prose doesn't trigger a false positive.
    for idx in tool_json_indices:
        seg_ids = tok.encode(seg_pairs[idx][1], add_special_tokens=False)
        assert _BoundaryMergeTokenizer.MERGED_BRACE_NL not in seg_ids
        assert seg_pairs[idx + 1] == ("text", "\n")
    # Also verify no merged `}\n{` across consecutive tools in the full token stream.
    assert _BoundaryMergeTokenizer.MERGED_NL_LT not in [
        t2_ids[pos + 1]
        for pos, tid in enumerate(t2_ids)
        if tid == tok.SPECIALS[TOOL_CALL_OPEN]
    ]

    # Right after every TOOL_CALL_OPEN token, the next segment & token must be standalone `\n`,
    # NEVER merged `\n<`!
    open_seg_indices = [
        idx for idx, (kind, text) in enumerate(seg_pairs) if kind == "control" and text == TOOL_CALL_OPEN
    ]
    assert len(open_seg_indices) == 2
    for idx in open_seg_indices:
        assert seg_pairs[idx + 1] == ("text", "\n")
    open_positions = [idx for idx, tid in enumerate(t2_ids) if tid == tok.SPECIALS[TOOL_CALL_OPEN]]
    assert len(open_positions) >= 2  # once in system tools example, once in assistant tool call
    for pos in open_positions:
        assert t2_ids[pos + 1] == ord("\n")
        assert t2_ids[pos + 1] != _BoundaryMergeTokenizer.MERGED_NL_LT

    # Turn 1 prompt (up to generation prompt) is an exact token-ID prefix of Turn 2!
    assert t2_ids[: len(t1_ids)] == t1_ids


# ---------------------------------------------------------------------------
# 3D. P1 Codex /v1/responses Fixes (reasoning items, effort aliases, inlined additional_tools)
# ---------------------------------------------------------------------------


def test_responses_accepts_reasoning_items_and_effort_aliases():
    # Opaque encrypted reasoning item is accepted cleanly without HTTP 400.
    req = responses_api.ResponsesRequest.model_validate(
        {
            "model": "m",
            "reasoning": {"effort": "off"},
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque-blob", "summary": []},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Next"}]},
            ],
        }
    )
    conv = responses_api.translate_request(req)
    assert conv.chat["enable_thinking"] is False
    assert conv.chat["reasoning_effort"] == "off"
    assert [m["role"] for m in conv.chat["messages"]] == ["user", "assistant", "user"]

    # "none" also disables thinking; "minimal" maps to "low".
    for raw, expected_effort, expected_thinking in (
        ("none", "off", False),
        ("off", "off", False),
        ("minimal", "low", None),
    ):
        r = responses_api.ResponsesRequest.model_validate(
            {"model": "m", "reasoning": {"effort": raw}, "input": "ping"}
        )
        c = responses_api.translate_request(r)
        assert c.chat["reasoning_effort"] == expected_effort
        if expected_thinking is False:
            assert c.chat.get("enable_thinking") is False

    # Reasoning item with summary text attaches reasoning_content to the following assistant turn.
    req_with_summary = responses_api.ResponsesRequest.model_validate(
        {
            "model": "m",
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Plan"}]},
                {
                    "type": "reasoning",
                    "summary": [{"type": "summary_text", "text": "Step 1 then step 2"}],
                },
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Done"}]},
            ],
        }
    )
    conv_summary = responses_api.translate_request(req_with_summary)
    assert conv_summary.chat["messages"][1]["reasoning_content"] == "Step 1 then step 2"


def test_responses_additional_tools_preserve_leading_tools_prefix_cache_and_parse_calls(
    monkeypatch: pytest.MonkeyPatch,
):
    state = _fake_state()
    state.args.stats_footer = False
    state.context_window = 65536
    tok = CaptureTokenizer()
    state.runtime.tokenizer = tok

    base_tool = {
        "type": "function",
        "name": "exec_command",
        "description": "Run command",
        "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
    }
    extra_tool = {
        "type": "function",
        "name": "late_tool",
        "description": "Added mid-conversation",
        "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
    }

    # Turn 1: base tool only.
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation("Ready."))
    client = TestClient(openai.create_app(state))
    r1 = client.post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": state.model_id,
            "tools": [base_tool],
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Start"}]}],
        },
    )
    assert r1.status_code == 200, r1.text
    t1_messages, t1_kwargs = tok.calls[-1]

    # Turn 2: model receives an additional_tools item mid-conversation AND calls late_tool!
    monkeypatch.setattr(
        openai,
        "_run_generation",
        _fake_streaming_generation(
            "<tool_call>\n<function=late_tool>\n<parameter=x>hello</parameter>\n</function>\n</tool_call>"
        ),
    )
    r2 = client.post(
        "/v1/responses",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": state.model_id,
            "tools": [base_tool],
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Start"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Ready."}]},
                {"type": "additional_tools", "role": "developer", "tools": [extra_tool]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Use late_tool"}]},
            ],
        },
    )
    assert r2.status_code == 200, r2.text
    t2_messages, t2_kwargs = tok.calls[-1]

    # Leading `<tools>` prompt block AND Turn 1 prefix [system_contract, user("Start")]
    # are BYTE-IDENTICAL between Turn 1 and Turn 2 (prefix cache intact!).
    assert t2_kwargs["tools"] == t1_kwargs["tools"]
    assert [t["function"]["name"] for t in t2_kwargs["tools"]] == ["exec_command"]
    assert t2_messages[: len(t1_messages)] == t1_messages
    # The additional_tools block is inlined in-place AFTER Turn 1's assistant message
    # (wrapped into the following user turn so single-leading-system templates accept it).
    assert any(
        "<tools>" in str(m.get("content", "")) and "late_tool" in str(m.get("content", ""))
        for m in t2_messages[len(t1_messages) :]
    )
    assert "late_tool" not in str(t2_messages[0].get("content", ""))
    # And the tool call to late_tool parsed and returned properly as a Responses function_call!
    output_items = r2.json()["output"]
    fn_calls = [item for item in output_items if item.get("type") == "function_call"]
    assert len(fn_calls) == 1
    assert fn_calls[0]["name"] == "late_tool"
    assert json.loads(fn_calls[0]["arguments"]) == {"x": "hello"}


# ---------------------------------------------------------------------------
# 3E. P1 Postcommit stored_reasoning & Sessionless Harness Context Hash
# ---------------------------------------------------------------------------


def test_qwen4_stored_reasoning_context_hash_prevents_sessionless_collisions():
    store = openai._Qwen4StoredReasoningStore()
    msgs_a = [openai.ChatMessage(role="user", content="Solve alpha")]
    msgs_b = [openai.ChatMessage(role="user", content="Solve beta")]

    # Sessionless harness (Hermes / DeepSeek Harness, session_id=None) produces identical
    # visible output "Done." on two different turns with different reasoning.
    store.record(
        session_id=None,
        content="Done.",
        tool_calls=None,
        reasoning="Secret reasoning for alpha",
        preceding_messages=msgs_a,
    )
    store.record(
        session_id=None,
        content="Done.",
        tool_calls=None,
        reasoning="Secret reasoning for beta",
        preceding_messages=msgs_b,
    )

    lookup_a = store.lookup_for_messages(
        [*msgs_a, openai.ChatMessage(role="assistant", content="Done.")],
        session_id=None,
    )
    lookup_b = store.lookup_for_messages(
        [*msgs_b, openai.ChatMessage(role="assistant", content="Done.")],
        session_id=None,
    )
    lookup_unseen = store.lookup_for_messages(
        [
            openai.ChatMessage(role="user", content="Solve gamma"),
            openai.ChatMessage(role="assistant", content="Done."),
        ],
        session_id=None,
    )

    assert lookup_a == {1: "Secret reasoning for alpha"}
    assert lookup_b == {1: "Secret reasoning for beta"}
    assert lookup_unseen == {}


def test_history_ids_for_postcommit_passes_stored_reasoning_into_qwen4_encode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    q4_dir = tmp_path / "Qwen4-35B-A3B"
    q4_dir.mkdir()
    state = _fake_state()
    state.args.model_type = "qwen4_moe"
    state.args.strip_assistant_reasoning_history = False
    state.args.preserve_thinking = "auto"
    state.runtime.model_path = q4_dir
    state.runtime.backend_id = "qwen4_exp"
    state.runtime.config = {"model_type": "qwen4_moe"}

    user_msg = openai.ChatMessage(role="user", content="Compute 6 * 7")
    openai._record_qwen4_stored_reasoning(
        state,
        session_id="sess-postcommit",
        content="42",
        tool_calls=None,
        reasoning="6 times 7 equals 42",
        preceding_messages=[user_msg],
    )

    captured_kwargs: dict[str, Any] = {}

    def spy_encode(_tokenizer, _messages, **kwargs):
        captured_kwargs.update(kwargs)
        return [1, 2, 3, 4]

    monkeypatch.setattr(openai, "_encode_messages", spy_encode)

    ids, splice = openai._history_ids_for_postcommit(
        state,
        messages=[user_msg],
        assistant_content="42",
        assistant_tool_calls=None,
        thinking_enabled=True,
        session_id="sess-postcommit",
    )
    assert ids == [1, 2, 3, 4]
    assert splice is None
    assert captured_kwargs.get("qwen4_model_type") == "qwen4_moe"
    assert captured_kwargs.get("stored_reasoning") == {1: "6 times 7 equals 42"}


# ---------------------------------------------------------------------------
# 4A. P1 Overdrive Safety: Signal Handler Deadlock Prevention & Zero Subprocess on Off
# ---------------------------------------------------------------------------


def test_overdrive_signal_handler_never_acquires_locks_or_deadlocks():
    chained: list[int] = []
    gov = overdrive.OverdriveGovernor(
        mode=overdrive.OVERDRIVE_MODE_MAX,
        pstates=overdrive.GPUPStateTable(
            pstates=(overdrive.GPUPState(1, 1620, 800),),
            floor_freq_mhz=1620,
            mid_freq_mhz=1620,
            max_freq_mhz=1620,
            source_property="test",
        ),
        chassis_class=overdrive.CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: overdrive.ThermalTelemetry(
            gpu_temp_c=60.0,
            fan_rpm=3000,
            fan_count=2,
            thermal_pressure="nominal",
            source="test",
        ),
        freq_reader=lambda: 1620,
        fan_setter=lambda _t: True,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    sampler = overdrive.IOReportGPUSampler()
    handler = gov._make_signal_handler(signal.SIGTERM, lambda s, _f: chained.append(s))

    # Simulate SIGTERM arriving while the main thread holds BOTH gov._lock AND sampler._lock.
    with gov._lock, sampler._lock:
        handler(signal.SIGTERM, None)
    assert gov._stop_event.is_set() is False
    assert chained == [signal.SIGTERM]

    # When previous is SIG_DFL, raises SystemExit(128 + sig) so atexit/lifespan runs stop().
    gov._stop_event.clear()
    dfl_handler = gov._make_signal_handler(signal.SIGTERM, signal.SIG_DFL)
    with pytest.raises(SystemExit) as exc:
        with gov._lock:
            dfl_handler(signal.SIGTERM, None)
    assert exc.value.code == 128 + int(signal.SIGTERM)
    assert gov._stop_event.is_set() is False


def test_overdrive_off_mode_skips_thermalforge_subprocesses_and_caches_negative_lookup(
    monkeypatch: pytest.MonkeyPatch,
):
    spawn_calls: list[Any] = []

    def record_subprocess(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", ())
        spawn_calls.append(cmd)
        if any("thermalforge" in str(part).lower() for part in (cmd if isinstance(cmd, (list, tuple)) else [cmd])):
            raise AssertionError("thermalforge subprocess must NOT be spawned in mode='off'")
        return SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", record_subprocess)
    monkeypatch.setattr(overdrive, "_read_applesmc_telemetry", lambda: None)
    monkeypatch.setattr(overdrive, "_read_iohid_die_temp_c", lambda: (None, None))

    gov = overdrive.OverdriveGovernor(
        mode=overdrive.OVERDRIVE_MODE_OFF,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert not any("thermalforge" in str(cmd).lower() for cmd in spawn_calls)
    # First /health call in mode="off" may perform the one-time cached High Power
    # capability check (`pmset -g cap`), NEVER thermalforge; subsequent /health calls
    # must spawn ZERO subprocesses of any kind!
    spawn_calls.clear()
    payload = gov.health_payload()
    assert payload["mode"] == "off"
    assert not any("thermalforge" in str(cmd).lower() for cmd in spawn_calls)
    assert spawn_calls in ([], [["/usr/bin/pmset", "-g", "cap"]])
    spawn_calls.clear()
    payload2 = gov.health_payload()
    assert payload2["mode"] == "off"
    assert spawn_calls == []

    # Verify negative lookup cache (>=60s TTL) prevents repeated subprocess storms.
    monkeypatch.setattr(overdrive, "_THERMALFORGE_NEGATIVE_UNTIL", 0.0)
    attempts = {"count": 0}
    now_box = {"t": 1000.0}

    monkeypatch.setattr(overdrive.time, "monotonic", lambda: now_box["t"])
    monkeypatch.setattr(overdrive.shutil, "which", lambda _name: "/usr/local/bin/thermalforge")

    def failing_run(*_args, **_kwargs):
        attempts["count"] += 1
        return SimpleNamespace(returncode=1, stdout="", stderr="failed")

    monkeypatch.setattr(subprocess, "run", failing_run)
    monkeypatch.setattr(thermal, "_daemon_socket_send", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {
            "available": True,
            "selected": {
                "kind": "thermalforge",
                "path": "/usr/local/bin/thermalforge",
                "supports_max_hold": True,
                "version": None,
            },
            "tools": [],
        },
    )
    # Safe to clear live-forbid env guards ONLY after subprocess.run, daemon socket,
    # and binary detection are fully mocked above (0 real subprocess/socket calls).
    monkeypatch.delenv(thermal.THERMALFORGE_FORBID_LIVE_ENV, raising=False)
    monkeypatch.delenv(thermal.NO_LIVE_THERMALFORGE_ENV, raising=False)

    assert overdrive._read_thermalforge_telemetry() is None
    first_attempts = attempts["count"]
    assert first_attempts >= 1
    # Within 60s window -> cached negative lookup, zero additional subprocess calls.
    now_box["t"] += 30.0
    assert overdrive._read_thermalforge_telemetry() is None
    assert attempts["count"] == first_attempts
    # After 60s TTL -> retries.
    now_box["t"] += 35.0
    assert overdrive._read_thermalforge_telemetry() is None
    assert attempts["count"] > first_attempts
    overdrive._THERMALFORGE_NEGATIVE_UNTIL = 0.0


# ---------------------------------------------------------------------------
# 4B. P1 SmartFanController Fence While Overdrive Is Active
# ---------------------------------------------------------------------------


def test_smart_fan_controller_fenced_when_overdrive_active(monkeypatch: pytest.MonkeyPatch):
    fan_events: list[str] = []

    class _SpySmartFans:
        def begin_request(self, req_id: str) -> None:
            fan_events.append(f"begin:{req_id}")

        def end_request(self, req_id: str, **_kwargs) -> None:
            fan_events.append(f"end:{req_id}")

        def detach(self) -> bool:
            fan_events.append("detach")
            return True

        def restore_now(self, **_kwargs) -> dict[str, Any]:
            fan_events.append("restore_now")
            return {}

    state = _fake_state()
    state.fan_mode = "smart"
    state.smart_fans = _SpySmartFans()
    state.overdrive = SimpleNamespace(mode="max", supported=True)
    state._smart_fan_fenced = openai._overdrive_owns_fans(state)

    assert state._smart_fan_fenced is True
    assert openai._begin_smart_fan_request(state, request_id="r1") is None
    openai._end_smart_fan_request(state, "r1")
    assert fan_events == []

    # HTTP /v1/mtplx/thermal/fan_mode must also refuse writes while Overdrive owns fans.
    import mtplx.thermal as thermal_mod

    monkeypatch.setattr(thermal_mod, "fan_summary", lambda: {"fans": []})
    monkeypatch.setattr(
        thermal_mod,
        "set_thermal_profile_verified",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not write fans")),
    )
    client = TestClient(openai.create_app(state))
    resp = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "max"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["verified"] is False
    assert data["ok"] is False
    assert "Overdrive" in data["message"]
    assert fan_events == []


# ---------------------------------------------------------------------------
# 4C. P1 CLI V3 Fixes in mtplx/commands/public.py
# ---------------------------------------------------------------------------


def test_cli_overdrive_explicit_off_from_settings_json_pops_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MTPLX_OVERDRIVE_MODE", "max")
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"overdrive_mode": "off"}), encoding="utf-8")

    import mtplx.app_settings as app_settings

    monkeypatch.setattr(
        app_settings,
        "read_app_settings",
        lambda *_a, **_kw: SimpleNamespace(
            raw={"overdrive_mode": "off"},
            overdrive_mode="off",
        ),
    )

    mode, explicit_off = public._resolve_overdrive_mode(SimpleNamespace(overdrive=None))
    assert mode == "off"
    assert explicit_off is True


def test_cli_v3_targets_and_desktop_dry_run_and_opencode_agent_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert set(public.AGENT_CLIENT_TARGETS) <= public._QUICKSTART_SPAWNING_TARGETS
    assert "deepseek-harness" in public._CLIENTS_SET_FROM_SERVED_WINDOW

    # Desktop --dry-run must NOT hardcode Codex for claude-code or deepseek-harness.
    for target, expected_phrase, forbidden_phrase in (
        ("codex", "Codex app", "DeepSeek Harness"),
        ("claude-code", "Claude app", "Codex app"),
        ("deepseek-harness", "DeepSeek Harness in the browser", "Codex app"),
    ):
        monkeypatch.setattr(
            public,
            "_agent_client_desktop_app_for_start",
            lambda _args, _client, _t=target: {"name": _t, "path": f"/Applications/{_t}.app"},
        )
        args = SimpleNamespace(
            target=target,
            model=public.QWEN4_35B_A3B_OPTIMIZED_SPEED_HF_MODEL_ID,
            model_id=public.QWEN4_35B_A3B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
            cache_dir=str(tmp_path),
            host="127.0.0.1",
            port=8000,
            profile="auto",
            dry_run=True,
            json=False,
            download=False,
            cli=False,
            max=False,
            overdrive="off",
            fan_mode="default",
            api_key=None,
            context_window=None,
            _cli_flags={"model"},
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = public.cmd_quickstart_public(args)
        assert rc == 0
        text = buf.getvalue()
        assert expected_phrase in text, text
        assert forbidden_phrase not in text, text

    # `mtplx connect opencode` must use reasoning_policy.agent_effort (not default_effort).
    import mtplx.opencode as opencode_mod

    opencode_cfg = tmp_path / "opencode.json"
    monkeypatch.setattr(opencode_mod, "opencode_config_path", lambda *_a, **_kw: opencode_cfg)
    monkeypatch.setattr(public, "_live_server_capabilities", lambda *_a, **_kw: {})
    monkeypatch.setattr(public, "_model_vision_enabled", lambda *_a, **_kw: False)

    fake_policy = SimpleNamespace(
        supported=True,
        default_effort="xhigh",
        agent_effort="medium",
        effort_levels=("low", "medium", "xhigh"),
    )
    monkeypatch.setattr(public, "reasoning_policy_for_model", lambda *_a, **_kw: fake_policy)

    connect_args = SimpleNamespace(
        integration="opencode",
        host="127.0.0.1",
        port=8000,
        model=None,
        model_id="mtplx-flash-next-bare-speed",
        api_key=None,
        api_key_env="MTPLX_API_KEY",
        profile="auto",
        context_window=32768,
        smoke=False,
        timeout=5.0,
        json=True,
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = public.cmd_integrate_public(connect_args)
    assert rc == 0
    payload = json.loads(buf.getvalue())
    model_cfg = payload["config"]["provider"]["mtplx"]["models"]["mtplx-flash-next-bare-speed"]
    assert model_cfg["options"]["reasoningEffort"] == "medium"
    written = json.loads(opencode_cfg.read_text(encoding="utf-8"))
    assert (
        written["provider"]["mtplx"]["models"]["mtplx-flash-next-bare-speed"]["options"][
            "reasoningEffort"
        ]
        == "medium"
    )


# ---------------------------------------------------------------------------
# 5. P1 Forge & Model Catalog Parity
# ---------------------------------------------------------------------------


def test_forge_fp16_derive_patches_bundled_block_drafter_config(tmp_path: Path):
    src = tmp_path / "Pack-BF16"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "torch_dtype": "bfloat16"}),
        encoding="utf-8",
    )
    drafter = src / "block_drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen4_block_drafter",
                "dtype": "bfloat16",
                "block_drafting": {"dtype": "bfloat16"},
            }
        ),
        encoding="utf-8",
    )
    dst = tmp_path / "Pack-FP16"
    receipt = forge_fp16.derive(src, dst)
    assert receipt["config_float_type_patched"] is True
    root_cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    drafter_cfg = json.loads((dst / "block_drafter" / "config.json").read_text(encoding="utf-8"))
    assert root_cfg["torch_dtype"] == "float16"
    # Bundled block_drafter must remain BF16 so SwiGLU activations (> 65504) do not overflow FP16.
    assert drafter_cfg["dtype"] == "bfloat16"
    assert drafter_cfg["block_drafting"]["dtype"] == "bfloat16"


def test_forge_day_zero_optimized_quality_stamps_turbo():
    recipe = forge_day_zero.HYPER_TRUNK_RECIPES[forge_day_zero.OPTIMIZED_QUALITY]
    assert recipe["recommended_profile"] == "turbo"


def test_qwen4_35b_a3b_catalog_and_turbo_defaults_parity():
    expected = (
        ("qwen4-35b-a3b-bare-speed", "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed", model_catalog.MODERN_TIER, 36.0),
        ("qwen4-35b-a3b-optimized-speed", "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed", model_catalog.MODERN_TIER, 48.0),
        ("qwen4-35b-a3b-optimized-quality", "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality", model_catalog.MODERN_TIER, 64.0),
        ("qwen4-35b-a3b-bare-speed-fp16", "Youssofal/Qwen4-35B-A3B-MTPLX-Bare-Speed-FP16", model_catalog.LEGACY_TIER, 36.0),
        ("qwen4-35b-a3b-optimized-speed-fp16", "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16", model_catalog.LEGACY_TIER, 48.0),
        ("qwen4-35b-a3b-optimized-quality-fp16", "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality-FP16", model_catalog.LEGACY_TIER, 64.0),
    )
    for catalog_id, hf_id, tier, peak_gib in expected:
        entry = model_catalog.catalog_model_with_id(catalog_id)
        assert entry is not None, catalog_id
        assert entry.hf_model_id == hf_id
        assert entry.recommended_tiers == frozenset({tier})
        assert entry.peak_memory_gib == pytest.approx(peak_gib)
        assert entry.vision_required is True
        public_id = f"mtplx-{catalog_id}"
        assert public_id in entry.aliases
        assert public_id in public._TURBO_DEFAULT_PUBLIC_MODEL_IDS
        assert public._model_ref_from_public_model_id(public_id) == hf_id
        assert public._public_model_id_for_ref(hf_id, default_model_id="fallback") == public_id
        args = SimpleNamespace(profile="sustained", model=hf_id, _cli_flags=set())
        assert public._apply_model_default_profile(args, public_id) is True
        assert args.profile == "turbo"


# ---------------------------------------------------------------------------
# 6. Harness and Tooling Regression Tests
# ---------------------------------------------------------------------------


def test_qwen4_stored_reasoning_isolates_distinct_images_and_explicit_sessions():
    store = openai._Qwen4StoredReasoningStore()

    img_a = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
    img_b = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="

    msgs_turn1_a = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this screenshot."},
                {"type": "image_url", "image_url": {"url": img_a}},
            ],
        }
    ]
    msgs_turn1_b = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this screenshot."},
                {"type": "image_url", "image_url": {"url": img_b}},
            ],
        }
    ]

    # Sessionless request A records private reasoning for image A with visible "OK".
    store.record(
        session_id=None,
        preceding_messages=msgs_turn1_a,
        content="OK",
        tool_calls=[],
        reasoning="SECRET_REASONING_FOR_SCREENSHOT_A",
    )

    # Sessionless follow-up with the SAME image A recovers its reasoning.
    followup_a = [
        *msgs_turn1_a,
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Next step?"},
    ]
    assert store.lookup_for_messages(followup_a, session_id=None) == {
        1: "SECRET_REASONING_FOR_SCREENSHOT_A"
    }

    # Sessionless follow-up with DIFFERENT image B and identical prompt text + "OK"
    # MUST NOT recover image A's private reasoning!
    followup_b = [
        *msgs_turn1_b,
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Next step?"},
    ]
    assert store.lookup_for_messages(followup_b, session_id=None) == {}

    # Explicit session boundaries: session A never leaks into session B or sessionless.
    text_prompt = [{"role": "user", "content": "Same text prompt."}]
    store.record(
        session_id="sess-alpha",
        preceding_messages=text_prompt,
        content="OK",
        tool_calls=[],
        reasoning="PRIVATE_SESSION_ALPHA",
    )
    text_followup = [
        *text_prompt,
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Continue."},
    ]
    assert store.lookup_for_messages(text_followup, session_id="sess-alpha") == {
        1: "PRIVATE_SESSION_ALPHA"
    }
    assert store.lookup_for_messages(text_followup, session_id="sess-beta") == {}
    assert store.lookup_for_messages(text_followup, session_id=None) == {}

    # Sessionless entries also never leak into explicit sessions.
    assert store.lookup_for_messages(followup_a, session_id="sess-alpha") == {}


def test_qwen4_inline_backtick_quoted_tool_call_inside_think_never_triggers_client_deltas(
    monkeypatch: pytest.MonkeyPatch,
):
    # 1. Unit check across tiny chunk splits for both single and double inline backticks.
    for tick in ("`", "``"):
        splitter = openai._ThinkingContentStreamSplitter(
            thinking_enabled=True,
            start_inside_thinking=True,
            tool_names=("read_file",),
            allow_midline_tool_call_exit=True,
        )
        text = (
            f"Do not emit {tick}<tool_call><function=read_file>"
            f"<parameter=path>a.py</parameter></function></tool_call>{tick} yet.\n"
            "Now execute the real call:<tool_call>\n"
            "<function=read_file>\n<parameter=path>real.py</parameter>\n</function>\n</tool_call>"
        )
        chunks: list[tuple[str, str]] = []
        for i in range(0, len(text), 3):
            chunks.extend(splitter.feed(text[i : i + 3]))
        chunks.extend(splitter.finish())
        reasoning = "".join(part for field, part in chunks if field == "reasoning_content")
        content = "".join(part for field, part in chunks if field == "content")
        assert "a.py" in reasoning
        assert "a.py" not in content
        assert content.startswith("<tool_call>")
        assert "real.py" in content

    # 2. Full streaming SSE test: backtick-quoted <tool_call> inside <think> followed by
    # </think> and a plain-text answer must produce ZERO tool_calls deltas!
    state = _fake_state()
    state.args.stats_footer = False
    state.args.stream_interval = 3
    state.runtime.tokenizer = CaptureTokenizer()
    state.runtime.model_type = "qwen4_moe"
    state.runtime.config = {"model_type": "qwen4_moe"}
    client = TestClient(openai.create_app(state))

    stream_text = (
        "<think>Example syntax: `<tool_call><function=read_file>"
        "<parameter=path>a.py</parameter></function></tool_call>` is just documentation.</think>"
        "No tool needed."
    )
    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_kw: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(stream_text))

    with client.stream(
        "POST",
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "messages": [{"role": "user", "content": "Explain the syntax."}],
            "tools": _two_read_tools(),
            "stream": True,
            "enable_thinking": True,
            "max_tokens": 256,
        },
    ) as resp:
        body = "".join(resp.iter_text())

    assert resp.status_code == 200
    payloads = _parse_sse(body)
    tool_deltas = [
        tc
        for payload in payloads
        for tc in payload["choices"][0].get("delta", {}).get("tool_calls", [])
    ]
    assert tool_deltas == []
    content = "".join(
        payload["choices"][0].get("delta", {}).get("content", "")
        for payload in payloads
    )
    assert "No tool needed." in content
    final = [p for p in payloads if p["choices"][0]["finish_reason"]][-1]
    assert final["choices"][0]["finish_reason"] == "stop"


def test_parallel_tool_calls_with_inter_call_prose_preserves_second_tool(
    monkeypatch: pytest.MonkeyPatch,
):
    inter_prose = "Now let me also inspect the second file before deciding."
    xml_stream_text = (
        "<tool_call>\n<function=read_file>\n<parameter=path>a.py</parameter>\n</function>\n</tool_call>\n"
        f"{inter_prose}\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>b.py</parameter>\n</function>\n</tool_call>"
    )
    json_stream_text = (
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>'
        f"{inter_prose}"
        '<tool_call>{"name": "read_file", "arguments": {"path": "b.py"}}</tool_call>'
    )

    # 1. End-to-end SSE streaming for BOTH split-chunk (interval=4) and single-chunk (interval=1000)
    #    with prose suppression disabled must preserve BOTH tool calls AND the exact inter-call prose.
    for stream_interval in (4, 1000):
        for stream_text in (xml_stream_text, json_stream_text):
            state = _fake_state()
            state.args.stats_footer = False
            state.args.stream_interval = stream_interval
            state.runtime.tokenizer = CaptureTokenizer()
            client = TestClient(openai.create_app(state))
            monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(stream_text))

            with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"x-mtplx-cache-mode": "bypass"},
                json={
                    "messages": [{"role": "user", "content": "Read both a.py and b.py."}],
                    "tools": _two_read_tools(),
                    "parallel_tool_calls": True,
                    "stream": True,
                    "max_tokens": 256,
                },
            ) as resp:
                body = "".join(resp.iter_text())

            assert resp.status_code == 200
            payloads = _parse_sse(body)
            by_index: dict[int, dict[str, str]] = {}
            streamed_content: list[str] = []
            for payload in payloads:
                delta = payload["choices"][0].get("delta", {})
                if delta.get("content"):
                    streamed_content.append(delta["content"])
                for tc in delta.get("tool_calls", []):
                    slot = by_index.setdefault(
                        tc["index"], {"id": "", "name": "", "arguments": ""}
                    )
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]

            assert sorted(by_index) == [0, 1]
            assert by_index[0]["name"] == "read_file"
            assert by_index[1]["name"] == "read_file"
            assert json.loads(by_index[0]["arguments"]) == {"path": "a.py"}
            assert json.loads(by_index[1]["arguments"]) == {"path": "b.py"}
            assert inter_prose in "".join(streamed_content)
            final = [p for p in payloads if p["choices"][0]["finish_reason"]][-1]
            assert final["choices"][0]["finish_reason"] == "tool_calls"
            assert final["mtplx_stats"]["early_tool_cancel_used"] is False
            assert final["mtplx_stats"]["tool_call_count"] == 2
            assert final["mtplx_stats"]["tool_calls_emitted"] == 2

    # 2. Direct translator check: suppress_tool_call_preamble=True still suppresses
    #    inter-call prose while delivering both tool calls cleanly (single & split chunk).
    for stream_text in (xml_stream_text, json_stream_text):
        for chunk_size in (len(stream_text), 7):
            tr = openai._ToolAwareContentStreamTranslator(
                tools=_two_read_tools(),
                argument_chunk_chars=8,
                tokenizer=CaptureTokenizer(),
                suppress_tool_call_preamble=True,
                allow_inter_call_prose=True,
            )
            deltas: list[dict[str, Any]] = []
            for pos in range(0, len(stream_text), chunk_size):
                deltas.extend(tr.feed("content", stream_text[pos : pos + chunk_size]))
            deltas.extend(tr.finish())
            deltas.extend(tr.resolve_deferred_content(has_tool_calls=bool(tr.tool_calls)))
            assert tr.tool_calls is not None and len(tr.tool_calls) == 2
            assert "".join(d.get("content", "") for d in deltas) == ""

    # 3. /v1/responses with parallel_tool_calls OMITTED (defaults to True per
    #    Responses API) must forward parallel_tool_calls=True into chat
    #    translation so BOTH tool calls AND inter-call prose stream cleanly.
    responses_tools = [
        {
            "type": "function",
            "name": "read_file",
            "description": "Read a file by path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        }
    ]
    for stream_interval in (4, 1000):
        state = _fake_state()
        state.args.stats_footer = False
        state.args.stream_interval = stream_interval
        state.runtime.tokenizer = CaptureTokenizer()
        client = TestClient(openai.create_app(state))
        monkeypatch.setattr(openai, "_run_generation", _fake_streaming_generation(xml_stream_text))

        with client.stream(
            "POST",
            "/v1/responses",
            headers={"x-mtplx-cache-mode": "bypass"},
            json={
                "model": "test-model",
                "input": "Read both a.py and b.py.",
                "tools": responses_tools,
                "stream": True,
                "max_output_tokens": 256,
            },
        ) as resp:
            body = "".join(resp.iter_text())

        assert resp.status_code == 200
        events: list[dict[str, Any]] = []
        for line in body.splitlines():
            if line.startswith("data: "):
                raw = line[6:].strip()
                if raw and raw != "[DONE]":
                    events.append(json.loads(raw))
        completed = [e for e in events if e.get("type") == "response.completed"][-1]
        assert completed["response"]["parallel_tool_calls"] is True
        output_items = completed["response"]["output"]
        fn_calls = [item for item in output_items if item.get("type") == "function_call"]
        assert len(fn_calls) == 2, f"expected 2 tool calls, got {fn_calls!r}"
        assert [json.loads(c["arguments"]) for c in fn_calls] == [
            {"path": "a.py"},
            {"path": "b.py"},
        ]
        text_deltas = "".join(
            e.get("delta", "") for e in events if e.get("type") == "response.output_text.delta"
        )
        assert inter_prose in text_deltas


def test_fan_mode_max_routes_through_overdrive_pin_max_fans_during_balanced(
    monkeypatch: pytest.MonkeyPatch,
):
    import mtplx.thermal as thermal_mod

    fan_cmds: list[str | int] = []
    gov = overdrive.OverdriveGovernor(
        mode=overdrive.OVERDRIVE_MODE_BALANCED,
        pstates=overdrive.GPUPStateTable(
            pstates=(),
            floor_freq_mhz=None,
            mid_freq_mhz=None,
            max_freq_mhz=None,
        ),
        chassis_class=overdrive.CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: overdrive.ThermalTelemetry(
            die_temp_c=60.0,
            fan_rpm=3000,
            fan_count=2,
            fan_min_rpm=2317,
            fan_max_rpm=7826,
            fan_mode="auto",
        ),
        freq_reader=lambda: 1200,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.evaluate_temperature(60.0, now=0.0)
    assert fan_cmds and fan_cmds[-1] != "max"

    state = _fake_state()
    state.fan_mode = "smart"
    state.overdrive = gov
    state._smart_fan_fenced = openai._overdrive_owns_fans(state)
    monkeypatch.setattr(thermal_mod, "fan_summary", lambda: {"fans": []})
    monkeypatch.setattr(
        thermal_mod,
        "set_thermal_profile_verified",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must route via overdrive")),
    )

    client = TestClient(openai.create_app(state))
    resp_max = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "max"})
    assert resp_max.status_code == 200
    body_max = resp_max.json()
    assert body_max["ok"] is True
    assert body_max["verified"] is True
    assert gov.pin_max_fans is True
    assert fan_cmds[-1] == "max"
    assert state.fan_mode == "max"

    resp_default = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "default"})
    assert resp_default.status_code == 200
    body_default = resp_default.json()
    assert body_default["ok"] is True
    assert body_default["verified"] is True
    assert gov.pin_max_fans is False
    assert fan_cmds[-1] != "max"


def test_qwen3_vl_tower_recognizes_single_file_weights_safetensors_and_visual_prefix(
    tmp_path: Path,
):
    import mlx.core as mx
    from mtplx.vision import qwen3_vl_tower

    model_dir = tmp_path / "single-file-vl"
    model_dir.mkdir()
    weights_path = model_dir / "weights.safetensors"
    mx.save_safetensors(
        str(weights_path),
        {
            "visual.patch_embed.proj.weight": mx.zeros((4, 3, 2, 2), dtype=mx.float16),
            "language_model.embed_tokens.weight": mx.zeros((8, 4), dtype=mx.float16),
        },
    )

    wmap = qwen3_vl_tower.checkpoint_weight_map(model_dir)
    assert "visual.patch_embed.proj.weight" in wmap
    assert wmap["visual.patch_embed.proj.weight"] == "weights.safetensors"
    assert qwen3_vl_tower.resolve_vision_prefix(wmap) == "visual."


def test_cli_ipv6_url_bracketing_and_bare_local_qwen4_pack_row_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. _live_server_capabilities brackets IPv6 hosts (e.g. ::1 -> http://[::1]:18080/health).
    seen_urls: list[str] = []

    def fake_get_json(url: str, *, timeout: float = 1.5, api_key: str | None = None):
        seen_urls.append(url)
        return {
            "ok": True,
            "model_id": "mtplx-qwen4-35b-a3b-bare-speed",
            "execution_window": {"tokens": 131072},
        }

    monkeypatch.setattr(public, "_http_json", fake_get_json)
    caps = public._live_server_capabilities("::1", 18080, api_key=None)
    assert caps["context_window"] == 131072
    assert seen_urls == ["http://[::1]:18080/health"]

    # 2. `mtplx connect deepseek-harness --host ::1 --port 18080` formats bracketed URLs.
    import mtplx.deepseek_harness as dsh_mod

    monkeypatch.setattr(dsh_mod, "resolve_executable", lambda *_a, **_kw: "/usr/local/bin/dsh")
    monkeypatch.setattr(dsh_mod, "check_composition", lambda *_a, **_kw: {"ok": True})
    monkeypatch.setattr(public, "_model_vision_enabled", lambda *_a, **_kw: False)
    connect_args = SimpleNamespace(
        integration="deepseek-harness",
        host="::1",
        port=18080,
        model=None,
        model_id="mtplx-qwen4-35b-a3b-bare-speed",
        api_key=None,
        api_key_env="MTPLX_API_KEY",
        profile="auto",
        context_window=131072,
        smoke=False,
        timeout=5.0,
        json=True,
    )
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = public.cmd_integrate_public(connect_args)
    assert rc == 0
    payload = json.loads(buf.getvalue())
    assert payload["base_url"] == "http://[::1]:18080"
    assert seen_urls == ["http://[::1]:18080/health", "http://[::1]:18080/health"]

    # 3. _model_row_identity resolves bare local Qwen4 pack folder to official catalog ID,
    # while refusing third-party qualified owner/repo IDs.
    bare_local_dir = tmp_path / "Qwen4-35B-A3B-MTPLX-Bare-Speed"
    bare_local_dir.mkdir()
    assert (
        public._model_row_identity({"path": str(bare_local_dir)})["id"]
        == "qwen4-35b-a3b-bare-speed"
    )
    assert (
        public._model_row_identity(
            {
                "repo_id": "alice/Qwen4-35B-A3B-MTPLX-Bare-Speed",
                "path": str(bare_local_dir),
            }
        )["id"]
        != "qwen4-35b-a3b-bare-speed"
    )


# ---------------------------------------------------------------------------
# 7. Reasoning Image Keying/Perf & Codex /v1/responses Regressions
# ---------------------------------------------------------------------------


def test_qwen4_stored_reasoning_mutable_url_keys_by_fetched_bytes(
    monkeypatch: pytest.MonkeyPatch,
):
    """Two different PNG payloads fetched from the EXACT same
    URL must produce distinct reasoning-context hashes and never leak reasoning."""
    import base64

    png_a = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+X2dIAAAAASUVORK5CYII="
    )
    png_b = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    assert png_a != png_b

    shared_url = "http://127.0.0.1:9999/live-screenshot.png"
    served_payload = {"bytes": png_a}
    monkeypatch.setattr(openai, "_image_bytes_from_url", lambda _url: served_payload["bytes"])

    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect this screenshot."},
                {"type": "image_url", "image_url": {"url": shared_url}},
            ],
        }
    ]

    store = openai._Qwen4StoredReasoningStore()

    # 1. Direct preceding_context_hash + record/lookup with mutable URL:
    hash_a = store.preceding_context_hash(msgs)
    store.record(
        session_id=None,
        preceding_messages=msgs,
        content="OK",
        tool_calls=[],
        reasoning="PRIVATE_FOR_URL_PNG_A",
    )

    served_payload["bytes"] = png_b
    hash_b = store.preceding_context_hash(msgs)
    assert hash_a != hash_b

    followup = [
        *msgs,
        {"role": "assistant", "content": "OK"},
        {"role": "user", "content": "Next?"},
    ]
    # When the URL now serves PNG B, sessionless lookup MUST NOT return PNG A's reasoning!
    assert store.lookup_for_messages(followup, session_id=None) == {}

    # When the URL serves PNG A again, lookup recovers PNG A's reasoning.
    served_payload["bytes"] = png_a
    assert store.lookup_for_messages(followup, session_id=None) == {
        1: "PRIVATE_FOR_URL_PNG_A"
    }

    # 2. Resolved-bytes path (matching chat_completions passing vision_images):
    #    distinct resolved bytes for the identical URL also yield distinct hashes,
    #    and match the exact hash computed directly without redundant URL fetches.
    hash_a_resolved = store.preceding_context_hash(msgs, resolved_images=[png_a])
    hash_b_resolved = store.preceding_context_hash(msgs, resolved_images=[png_b])
    assert hash_a_resolved == hash_a
    assert hash_b_resolved == hash_b
    assert store.lookup_for_messages(
        followup, session_id=None, resolved_images=[png_b]
    ) == {}
    assert store.lookup_for_messages(
        followup, session_id=None, resolved_images=[png_a]
    ) == {1: "PRIVATE_FOR_URL_PNG_A"}


def test_qwen4_stored_reasoning_64_turns_8_pngs_decodes_once_outside_lock(
    monkeypatch: pytest.MonkeyPatch,
):
    """A 64-turn conversation with 8 valid 1 MiB PNGs must
    perform <= 8 base64 decodes (not 288!) and 0 base64 decodes while holding
    the reasoning store lock."""
    import base64

    store = openai._Qwen4StoredReasoningStore()
    png_header = b"\x89PNG\r\n\x1a\n"
    raw_pngs = [
        png_header + bytes([idx]) + (bytes([idx ^ 0x5A]) * (1024 * 1024 - 9))
        for idx in range(8)
    ]
    data_urls = [
        "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        for raw in raw_pngs
    ]

    # Build a 64-message conversation (32 user + 32 stripped assistant turns) with
    # the 8 distinct 1 MiB PNGs distributed across the first 8 user turns.
    messages: list[dict[str, Any]] = []
    for turn in range(32):
        if turn < 8:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Inspect image {turn}"},
                        {"type": "image_url", "image_url": {"url": data_urls[turn]}},
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": f"Follow-up turn {turn}"})
        messages.append({"role": "assistant", "content": f"Reply {turn}"})

    # Record reasoning for the last assistant turn so lookup also verifies real hit.
    store.record(
        session_id=None,
        preceding_messages=messages[:-1],
        content="Reply 31",
        tool_calls=[],
        reasoning="VERIFIED_TURN_31_REASONING",
    )

    real_b64decode = base64.b64decode
    decode_calls = 0
    decodes_under_lock = 0

    def _counting_b64decode(*args: Any, **kwargs: Any) -> bytes:
        nonlocal decode_calls, decodes_under_lock
        decode_calls += 1
        if store._lock.locked():
            decodes_under_lock += 1
        return real_b64decode(*args, **kwargs)

    monkeypatch.setattr(base64, "b64decode", _counting_b64decode)

    # 1. Lookup without pre-resolved images: <= 8 decodes total (NOT 288!) and 0 under lock.
    found = store.lookup_for_messages(messages, session_id=None)
    assert found == {63: "VERIFIED_TURN_31_REASONING"}
    assert decode_calls == 8, f"expected 8 decodes, got {decode_calls}"
    assert decodes_under_lock == 0, f"expected 0 decodes under lock, got {decodes_under_lock}"

    # 2. Lookup with resolved_images (production chat_completions path): 0 base64 decodes!
    decode_calls = 0
    decodes_under_lock = 0
    found_resolved = store.lookup_for_messages(
        messages, session_id=None, resolved_images=raw_pngs
    )
    assert found_resolved == {63: "VERIFIED_TURN_31_REASONING"}
    assert decode_calls == 0
    assert decodes_under_lock == 0


def test_stored_reasoning_lookup_writes_out_each_message_once(
    monkeypatch: pytest.MonkeyPatch,
):
    """Every answer that came back without its thinking is looked up by the hash
    of the whole chat before it. One pass over the chat gives all of them: the
    same hashes, and no message is written out again for each later answer."""

    messages: list[dict[str, Any]] = []
    for turn in range(40):
        messages.append({"role": "user", "content": f"Größe {turn} " * 40})
        messages.append({"role": "assistant", "content": f"Reply {turn}"})
    store = openai._Qwen4StoredReasoningStore()
    items = store._canonicalize_ordered_messages(messages)

    def written_out(part: list[dict[str, Any]]) -> str:
        return json.dumps(
            part, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )

    assert list(store._prefix_hashes(items)) == [
        "",
        *(
            hashlib.sha256(written_out(items[:count]).encode("utf-8")).hexdigest()
            for count in range(1, len(items) + 1)
        ),
    ]

    whole_chat = len(written_out(items))
    characters = 0
    real_dumps = json.dumps

    def counting_dumps(*args: Any, **kwargs: Any) -> str:
        nonlocal characters
        text = real_dumps(*args, **kwargs)
        characters += len(text)
        return text

    monkeypatch.setattr(json, "dumps", counting_dumps)
    assert store.lookup_for_messages(messages, session_id="long-chat") == {}
    assert characters < 2 * whole_chat


def test_codex_v1_responses_tracks_active_generation_requests_without_double_count(
    monkeypatch: pytest.MonkeyPatch,
):
    """8 simultaneous Codex POST /v1/responses requests must
    increment state._http_active_generation_requests to 8 (not 0 and not 16!)
    and route Request 0 immediately into V3 via _Qwen4ConcurrencyGate."""
    import asyncio
    import httpx

    assert "/v1/responses" in openai._SMART_FAN_ARRIVAL_PATHS

    state = _fake_state()
    state.args.stats_footer = False
    state.runtime.tokenizer = CaptureTokenizer()
    state._http_active_generation_requests = 0

    # Dummy V3 adapter + concurrency gate to prove Request 0 enters V3 when count == 8.
    gate = openai._Qwen4ConcurrencyGate()
    dummy_adapter = SimpleNamespace(
        max_lanes=8,
        scheduler=SimpleNamespace(has_pending_work=lambda: False),
    )

    arrived_count = 0
    observed_counts: list[int] = []
    req0_entered_v3: list[bool] = []
    all_8_arrived = asyncio.Event()
    count_lock = asyncio.Lock()

    async def _fake_chat_dispatch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        return {
            "text": "ok",
            "tokens": [1],
            "prompt_tokens": 4,
            "completion_tokens": 1,
            "finish_reason": "stop",
            "elapsed_s": 0.01,
            "tok_s": 100.0,
            "stats": {
                "generation_mode": "mtp",
                "prompt_tokens": 4,
                "completion_tokens": 1,
                "finish_reason": "stop",
            },
        }

    # Barrier inside an async helper called by chat_completions so all 8 ASGI
    # /v1/responses requests overlap inside the handler simultaneously.
    orig_run_generation = openai._run_generation
    del orig_run_generation

    async def _run_concurrent_8() -> None:
        nonlocal arrived_count

        async def _barrier_wait() -> None:
            nonlocal arrived_count
            async with count_lock:
                arrived_count += 1
                if arrived_count >= 8:
                    all_8_arrived.set()
            await asyncio.wait_for(all_8_arrived.wait(), timeout=5.0)
            cur = int(getattr(state, "_http_active_generation_requests", 0) or 0)
            observed_counts.append(cur)
            if len(observed_counts) == 1:
                entered = gate.enter_if_concurrent(state, dummy_adapter, {})
                req0_entered_v3.append(entered)
                if entered:
                    gate.leave_v3()

        # Intercept _run_generation_dispatched on the worker thread via run_coroutine_threadsafe
        # OR wrap _SmartFanArrivalMiddleware's inner app directly around the real create_app routes.
        loop = asyncio.get_running_loop()

        def _sync_gen(st: Any, prompt_ids: Any, **kw: Any) -> dict[str, Any]:
            del st, prompt_ids, kw
            fut = asyncio.run_coroutine_threadsafe(_barrier_wait(), loop)
            fut.result(timeout=5.0)
            return {
                "text": "ok",
                "tokens": [1],
                "prompt_tokens": 4,
                "completion_tokens": 1,
                "finish_reason": "stop",
                "elapsed_s": 0.01,
                "tok_s": 100.0,
                "stats": {
                    "generation_mode": "mtp",
                    "prompt_tokens": 4,
                    "completion_tokens": 1,
                    "finish_reason": "stop",
                },
            }

        monkeypatch.setattr(openai, "_run_generation", _sync_gen)
        monkeypatch.setattr(openai, "_qwen4_concurrent_batch_enabled", lambda: True)
        monkeypatch.setattr(openai, "_qwen4_cohort_wait_seconds", lambda: 0.0)

        app = openai.create_app(state)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            tasks = [
                client.post(
                    "/v1/responses",
                    headers={"x-mtplx-cache-mode": "bypass"},
                    json={
                        "model": "fake-model",
                        "input": f"hello {i}",
                        "stream": False,
                        "max_output_tokens": 8,
                    },
                )
                for i in range(8)
            ]
            resps = await asyncio.gather(*tasks)
            for r in resps:
                assert r.status_code == 200, r.text

    asyncio.run(_run_concurrent_8())

    assert len(observed_counts) == 8
    assert max(observed_counts) == 8, f"expected peak 8, got {observed_counts}"
    assert all(c == 8 for c in observed_counts), f"expected all 8 simultaneous, got {observed_counts}"
    assert req0_entered_v3 == [True]
    assert int(getattr(state, "_http_active_generation_requests", -1)) == 0


