"""One predicate for the Qwen4 hyper-connection family.

Qwen 3.8 Flash Next ships as ``qwen4_exp``. The Qwen4 open series (for
example Qwen/Qwen4-35B-A3B) ships the same architecture as ``qwen4_moe``,
with only the sizes changed. Both run on ``mtplx.models.qwen4_exp``.
Every check that keys on the model_type string must use this module, so a
new spelling is added in one place.
"""

from __future__ import annotations

from typing import Any

QWEN4_FAMILY_MODEL_TYPES: frozenset[str] = frozenset(
    {"qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"}
)

QWEN4_MOE_MODEL_TYPES: frozenset[str] = frozenset({"qwen4_moe", "qwen4_moe_text"})

QWEN4_FAMILY_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Qwen4ExpForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
    }
)


def is_qwen4_family_model_type(model_type: Any) -> bool:
    """True when ``model_type`` is a known spelling of the Qwen4 family."""
    return str(model_type or "").strip().lower() in QWEN4_FAMILY_MODEL_TYPES


def is_qwen4_family_config(config: dict[str, Any] | None) -> bool:
    """True when the top-level or nested text model_type is in the family."""
    if not isinstance(config, dict):
        return False
    if is_qwen4_family_model_type(config.get("model_type")):
        return True
    text = config.get("text_config")
    return isinstance(text, dict) and is_qwen4_family_model_type(text.get("model_type"))


def is_qwen4_moe_config(config: dict[str, Any] | None) -> bool:
    """True when the top-level or nested text model_type is qwen4_moe."""
    if not isinstance(config, dict):
        return False
    names = [config.get("model_type")]
    text = config.get("text_config")
    if isinstance(text, dict):
        names.append(text.get("model_type"))
    return any(
        str(name or "").strip().lower() in QWEN4_MOE_MODEL_TYPES for name in names
    )
