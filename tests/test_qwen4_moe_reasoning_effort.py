"""Qwen4 open series (qwen4_moe) reasoning effort must match its own template.

Qwen4-35B-A3B rides the Flash-Next (qwen4_exp) family key, but its chat
template takes only xhigh/high/low/off and raise_exceptions on anything else.
It used to inherit Flash-Next's xhigh/medium/low codec, so the coding-agent
default "medium" broke every render, and "high" was promoted to "xhigh".
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jinja2
import pytest

from mtplx.backends.descriptors import (
    QWEN3_NEXT_DESCRIPTOR,
    QWEN4_EXP_REASONING_CODEC,
    QWEN4_MOE_REASONING_CODEC,
    reasoning_policy_for_model,
)
from mtplx.profiles import (
    FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
)

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_moe"
TEMPLATE = FIXTURE / "tokenizer-compat" / "chat_template.jinja"
QWEN4_MOE_REFS = (
    "Qwen/Qwen4-35B-A3B",
    "mtplx-qwen4-35b-a3b-optimized-speed-fp16",
    str(FIXTURE),
)
FLASH_NEXT_REFS = (
    FLASH_NEXT_BARE_SPEED_HF_MODEL_ID,
    FLASH_NEXT_OPTIMIZED_SPEED_HF_MODEL_ID,
)


def _state(model_ref: str) -> SimpleNamespace:
    args = SimpleNamespace(
        model=model_ref,
        reasoning_effort=None,
        preserve_thinking="auto",
        strip_assistant_reasoning_history=False,
        enable_thinking=True,
        reasoning_parser="qwen3",
    )
    return SimpleNamespace(
        args=args,
        backend_descriptor=QWEN3_NEXT_DESCRIPTOR,
        model_id=model_ref,
        reasoning_history_scoped_capable=True,
    )


def _effort(model_ref: str, request_effort: str | None) -> str | None:
    from mtplx.server import openai as srv

    return srv._reasoning_effort_for_state(
        _state(model_ref), thinking_enabled=True, request_effort=request_effort
    )


def _render(**kwargs: object) -> str:
    """Render through transformers' own chat-template compiler (the
    apply_chat_template path the server uses; it knows {% generation %})."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = _compile_jinja_template(TEMPLATE.read_text())
    return template.render(
        messages=[{"role": "user", "content": "hi"}],
        add_generation_prompt=True,
        **kwargs,
    )


def test_fixture_config_is_qwen4_moe() -> None:
    config = json.loads((FIXTURE / "config.json").read_text())
    text = config.get("text_config") or {}
    assert "qwen4_moe" in {config.get("model_type"), text.get("model_type")}


@pytest.mark.parametrize("ref", QWEN4_MOE_REFS)
def test_qwen4_moe_selects_its_own_codec(ref: str) -> None:
    assert reasoning_policy_for_model(model_ref=ref) is QWEN4_MOE_REASONING_CODEC


@pytest.mark.parametrize("model_type", ["qwen4_moe", "qwen4_moe_text"])
def test_qwen4_moe_inspection_selects_its_own_codec(model_type: str) -> None:
    inspection = {"model_type": model_type}
    assert (
        reasoning_policy_for_model(inspection=inspection) is QWEN4_MOE_REASONING_CODEC
    )


@pytest.mark.parametrize("ref", FLASH_NEXT_REFS)
def test_flash_next_keeps_its_codec(ref: str) -> None:
    assert reasoning_policy_for_model(model_ref=ref) is QWEN4_EXP_REASONING_CODEC


def test_flash_next_inspection_and_pack_keep_their_codec(tmp_path: Path) -> None:
    assert (
        reasoning_policy_for_model(inspection={"model_type": "qwen4_exp"})
        is QWEN4_EXP_REASONING_CODEC
    )
    pack = tmp_path / "Qwen3.8-Flash-Next-local"
    pack.mkdir()
    (pack / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen4_exp", "text_config": {"model_type": "qwen4_exp_text"}}
        )
    )
    assert reasoning_policy_for_model(model_ref=str(pack)) is QWEN4_EXP_REASONING_CODEC


def test_flash_next_codec_unchanged() -> None:
    assert QWEN4_EXP_REASONING_CODEC.effort_levels == ("xhigh", "medium", "low")
    assert QWEN4_EXP_REASONING_CODEC.default_effort == "xhigh"
    assert QWEN4_EXP_REASONING_CODEC.agent_effort == "medium"


def test_qwen4_moe_codec_matches_template_fallback() -> None:
    codec = QWEN4_MOE_REASONING_CODEC
    assert codec.effort_levels == ("xhigh", "high", "low")
    assert codec.default_effort == "high"
    # The template's own fallback when no effort is passed.
    assert "Reasoning effort is set to high." in _render(enable_thinking=True)


def _qwen4_moe_emitted_efforts() -> set[str]:
    codec = QWEN4_MOE_REASONING_CODEC
    emitted = set(codec.effort_levels)
    emitted.update(e for e in (codec.default_effort, codec.agent_effort) if e)
    ref = QWEN4_MOE_REFS[0]
    for request in (None, "auto", "low", "medium", "high", "xhigh"):
        effort = _effort(ref, request)
        if effort is not None:
            emitted.add(effort)
    return emitted


def test_every_qwen4_moe_effort_renders() -> None:
    emitted = _qwen4_moe_emitted_efforts()
    assert {"xhigh", "high", "low"} <= emitted
    assert "medium" not in emitted
    for effort in sorted(emitted):
        rendered = _render(enable_thinking=True, reasoning_effort=effort)
        assert f"Reasoning effort is set to {effort}." in rendered


def test_template_still_rejects_medium() -> None:
    """Guard: the fixture is the strict template this codec exists for."""
    with pytest.raises(jinja2.exceptions.TemplateError):
        _render(enable_thinking=True, reasoning_effort="medium")


@pytest.mark.parametrize("ref", QWEN4_MOE_REFS)
def test_qwen4_moe_effort_mapping(ref: str) -> None:
    assert _effort(ref, "high") == "high"
    assert _effort(ref, "medium") == "high"
    assert _effort(ref, "low") == "low"
    assert _effort(ref, "xhigh") == "xhigh"
    assert _effort(ref, None) == "high"


@pytest.mark.parametrize("ref", FLASH_NEXT_REFS)
def test_flash_next_effort_mapping_unchanged(ref: str) -> None:
    assert _effort(ref, "high") == "xhigh"
    assert _effort(ref, "medium") == "medium"
    assert _effort(ref, "low") == "low"
    assert _effort(ref, None) == "xhigh"
