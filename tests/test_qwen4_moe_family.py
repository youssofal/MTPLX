"""Qwen4 open series (qwen4_moe) is an alias of the qwen4_exp family."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx.backends import registry, signature
from mtplx.qwen4_family import (
    is_qwen4_family_config,
    is_qwen4_family_model_type,
)

# config.json of Qwen/Qwen4-35B-A3B, unchanged.
QWEN4_MOE_CONFIG = json.loads(
    (Path(__file__).parent / "fixtures" / "qwen4_moe" / "config.json").read_text()
)


def _cfg(top: str, text: str) -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": top,
        "text_config": {
            "model_type": text,
            "hc_count": 4,
            "hc_lowrank": 256,
            "linear_num_value_heads": 32,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
        },
    }


@pytest.mark.parametrize(
    "mt", ["qwen4_exp", "qwen4_exp_text", "qwen4_moe", "Qwen4_MOE_text"]
)
def test_model_type_predicate_accepts_family(mt):
    assert is_qwen4_family_model_type(mt)


@pytest.mark.parametrize("mt", [None, "", "qwen3_5", "qwen3_8", "qwen4_moe_vision"])
def test_model_type_predicate_rejects_others(mt):
    assert not is_qwen4_family_model_type(mt)


def test_config_predicate():
    assert is_qwen4_family_config(_cfg("qwen4_moe", "qwen4_moe_text"))
    assert is_qwen4_family_config(
        {"model_type": "x", "text_config": {"model_type": "qwen4_moe_text"}}
    )
    assert not is_qwen4_family_config({"model_type": "qwen3_5"})
    assert not is_qwen4_family_config(None)


def test_mtp_config_predicate():
    from mtplx.models.qwen4_exp import is_qwen4_exp_mtp_config

    assert is_qwen4_exp_mtp_config(_cfg("qwen4_moe", "qwen4_moe_text"))
    assert is_qwen4_exp_mtp_config(_cfg("qwen4_exp", "qwen4_exp_text"))
    assert not is_qwen4_exp_mtp_config({"model_type": "qwen3_5"})


def test_signature_verdict_matches_qwen4_exp():
    moe = signature.read(_cfg("qwen4_moe", "qwen4_moe_text"))
    exp = signature.read(_cfg("qwen4_exp", "qwen4_exp_text"))
    assert moe == exp
    assert moe.family == signature.QWEN4 and moe.named
    assert signature.is_qwen4(_cfg("qwen4_moe", "qwen4_moe_text"))


@pytest.mark.parametrize(
    ("arch", "mt"),
    [
        ("Qwen4MoeForConditionalGeneration", "qwen4_moe_text"),
        ("Qwen4MoeForCausalLM", "qwen4_moe"),
    ],
)
def test_registry_arch_id_matches_qwen4_exp(arch, mt):
    moe = SimpleNamespace(architecture=arch, model_type=mt, mtp_num_hidden_layers=0)
    exp = SimpleNamespace(
        architecture="Qwen4ExpForConditionalGeneration",
        model_type="qwen4_exp_text",
        mtp_num_hidden_layers=0,
    )
    assert (
        registry._detect_arch_id(moe) == registry._detect_arch_id(exp) == "qwen4-next"
    )
    assert (
        registry._native_construction_path(SimpleNamespace(model_type=mt)) is not None
    )


def test_runtime_loader_registered():
    from mtplx import runtime

    for mt in ("qwen4_moe", "qwen4_moe_text"):
        assert (
            runtime._model_classes_for_config({"model_type": mt})
            == runtime._qwen4_exp_model_classes()
        )


def test_mtp_head_layers_kwarg():
    from mtplx.models.qwen4_exp import Qwen4ExpMTP, TextArgs

    # The real qwen4_moe text config: MLX modules allocate lazily, so this is cheap.
    args = TextArgs.from_dict(QWEN4_MOE_CONFIG["text_config"])
    Qwen4ExpMTP(args)
    Qwen4ExpMTP(args, layers=None)
    Qwen4ExpMTP(args, layers=1)
    with pytest.raises(ValueError, match="exactly one decoder layer"):
        Qwen4ExpMTP(args, layers=2)
