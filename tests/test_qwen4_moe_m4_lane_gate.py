"""Gate the Qwen4 fixed-M4 lanes on supported model geometry.

The fixed-M4 verify route and the M4 stage-3 route admit supported Qwen4
geometries (Flash-Next qwen4_exp and Qwen4-35B-A3B qwen4_moe). A forced env
flag on an unsupported geometry must record a skip report, not hard-fail load.
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from mtplx import runtime
from mtplx.server import openai

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4_moe" / "config.json"
SKIP_REASON = "geometry is not a supported Qwen4 fixed-M4 lane geometry"


def _qwen4_moe_config() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text())


def _flash_next_config() -> dict[str, Any]:
    return {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_compress_ratio": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "ple_layer_ids": [2],
            "ngram_size": 3,
            "ngram_vocab_size_base": 20_000_000,
            "heads_per_ngram": 8,
            "ple_embed_dim": 2560,
            "ngram_sidecar": True,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "vocab_size": 248_320,
        },
    }


@pytest.mark.parametrize("ngram_sidecar", [False, True])
def test_qwen4_moe_geometry_is_supported_fixed_m4_lane(ngram_sidecar: bool) -> None:
    config = _qwen4_moe_config()
    assert config["model_type"] == "qwen4_moe"
    if ngram_sidecar:
        config["text_config"]["ngram_sidecar"] = True
    else:
        config["text_config"].pop("ngram_sidecar", None)
    assert runtime._qwen4_fixed_verify_lane_geometry(config) is True
    assert runtime._qwen4_m4_stage3_lane_geometry(config) is True
    assert runtime._qwen4_flash_next_lane_geometry(config) is True


def test_flash_next_geometry_is_supported_fixed_m4_lane() -> None:
    config = _flash_next_config()
    assert runtime._qwen4_fixed_verify_lane_geometry(config) is True
    assert runtime._qwen4_m4_stage3_lane_geometry(config) is True
    assert runtime._qwen4_flash_next_lane_geometry(config) is True


@pytest.mark.parametrize("config", [None, {}, {"text_config": None}])
def test_missing_config_is_not_fixed_m4_lane(config: Any) -> None:
    assert runtime._qwen4_fixed_verify_lane_geometry(config) is False
    assert runtime._qwen4_m4_stage3_lane_geometry(config) is False
    assert runtime._qwen4_flash_next_lane_geometry(config) is False


@pytest.mark.parametrize(
    ("section", "key", "value", "expected_fixed_verify"),
    [
        ("root", "model_type", "qwen3_5", False),
        ("text", "hidden_size", 2500, False),
        ("text", "hc_count", 2, False),
        ("text", "indexer_compress_ratio", 8, False),
        ("text", "linear_num_value_heads", 30, False),
        ("text", "ple_layer_ids", [], False),
        ("text", "moe_intermediate_size", 500, True),
        ("text", "num_experts", 250, True),
        ("text", "num_experts_per_tok", 6, True),
    ],
)
def test_invalid_geometry_is_rejected(
    section: str, key: str, value: Any, expected_fixed_verify: bool
) -> None:
    config = copy.deepcopy(_flash_next_config())
    if section == "root":
        config[key] = value
        config["text_config"]["model_type"] = value
    else:
        config["text_config"][key] = value
    assert runtime._qwen4_fixed_verify_lane_geometry(config) is expected_fixed_verify
    assert runtime._qwen4_m4_stage3_lane_geometry(config) is False


def test_lane_skip_report_shape(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger=runtime.logger.name):
        report = runtime._qwen4_flash_next_lane_skip("qwen4-M4-stage3")

    assert report == {"installed": False, "reason": SKIP_REASON}
    assert "[qwen4-M4-stage3] skipped: " + SKIP_REASON in caplog.text


def test_load_gates_both_installers_on_lane_geometry() -> None:
    # load() needs real weights, so check the call order in its source:
    # each geometry check runs before its installer, and each installer
    # call sits in a branch that its geometry flag guards with dual widths.
    source = "".join(inspect.getsource(runtime.load).split())
    verify_gate = "fixed_verify_lane_geometry=_qwen4_fixed_verify_lane_geometry(config)"
    stage3_gate = "m4_stage3_lane_geometry=_qwen4_m4_stage3_lane_geometry(config)"
    verify_call = (
        "install_qwen4_fixed_verify_route(runtime,"
        "verify_widths=fixed_verify_widths_for_config(config))"
    )
    stage3_call = "install_qwen4_m4_stage3(runtime,"
    assert source.count(verify_gate) == 1
    assert source.count(stage3_gate) == 1
    assert source.index(verify_gate) < source.index(verify_call)
    assert source.index(stage3_gate) < source.index(stage3_call)
    assert "rows_set=fixed_verify_widths_for_config(config)" in source[
        source.index(stage3_call) :
    ]
    assert "ifqwen4_fixed_verify_enabled():iffixed_verify_lane_geometry:" in source
    assert "ifm4_stage3_enabledandnotm4_stage3_lane_geometry:" in source
    assert '_qwen4_flash_next_lane_skip("qwen4-fixed-M4-verify")' in source
    assert '_qwen4_flash_next_lane_skip("qwen4-M4-stage3")' in source


def _stage3_quantization(num_layers: int) -> dict[str, Any]:
    quantization: dict[str, Any] = {
        "bits": 4,
        "group_size": 32,
        "mode": "affine",
        "language_model.lm_head": {"bits": 8, "group_size": 64, "mode": "affine"},
    }
    shared = {"bits": 8, "group_size": 64, "mode": "affine"}
    routed = {"bits": 4, "group_size": 32, "mode": "affine"}
    for layer in range(num_layers):
        prefix = f"language_model.model.layers.{layer}.mlp."
        quantization[prefix + "gate"] = dict(shared)
        quantization[prefix + "shared_expert_gate"] = dict(shared)
        for name in ("gate_proj", "up_proj", "down_proj"):
            quantization[prefix + "shared_expert." + name] = dict(shared)
            quantization[prefix + "switch_mlp." + name] = dict(routed)
    return quantization


def test_server_gates_qwen4_moe_fixed_m4_stage3_and_mtp_index_share(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "MTPLX_QWEN4_MTP_INDEX_SHARE" in openai._QWEN4_PORT_KEYS
    for key in (
        *openai._QWEN4_LANE_KEYS,
        "MTPLX_COMPILED_VERIFY",
        "MTPLX_QSA_GATHER",
        "MTPLX_FUSED_GATE_UP",
    ):
        monkeypatch.delenv(key, raising=False)

    model_dir = tmp_path / "qwen4-moe-stage3"
    model_dir.mkdir()
    config = _qwen4_moe_config()
    config["quantization"] = _stage3_quantization(40)
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    args = argparse.Namespace(
        model=str(model_dir),
        verify_strategy="batched",
        generation_mode="mtp",
        scheduler_mode="serial",
        load_mtp=True,
    )
    assert openai._served_model_is_qwen4_fixed_m4(args) is True
    assert openai._served_model_is_qwen4_m4_stage3(args) is True
    assert openai._served_model_pack_is_stage3_geometry(args) is True

    overrides = openai._server_runtime_env_overrides(args, {})
    assert overrides.get("MTPLX_QWEN4_FIXED_M4_VERIFY") == "1"
    assert overrides.get("MTPLX_COMPILED_VERIFY") == "1"
    assert overrides.get("MTPLX_QWEN4_M4_STAGE3") == "1"
    assert overrides.get("MTPLX_QWEN4_ROUTE_KERNEL") == "1"
    # MTP index share stays opt-in until A/B receipt earns default-ON.
    assert "MTPLX_QWEN4_MTP_INDEX_SHARE" not in overrides

    # Non-stage3 MoE geometry keeps fixed-verify ON while keeping stage-3 OFF.
    bad_stage3 = copy.deepcopy(config)
    bad_stage3["text_config"]["num_experts_per_tok"] = 6
    (model_dir / "config.json").write_text(json.dumps(bad_stage3), encoding="utf-8")
    overrides_no_stage3 = openai._server_runtime_env_overrides(args, {})
    assert overrides_no_stage3.get("MTPLX_QWEN4_FIXED_M4_VERIFY") == "1"
    assert "MTPLX_QWEN4_M4_STAGE3" not in overrides_no_stage3
