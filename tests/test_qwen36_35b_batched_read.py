"""The routed verifier batches the distributions of its actual full-vocabulary logits."""

from __future__ import annotations

import argparse
import json

import pytest

from mtplx.profiles import normalize_runtime_env_overrides
from mtplx.server.openai import _server_runtime_env_overrides

PAIR = {"MTPLX_BATCH_TARGET_ARRAYS": "1", "MTPLX_LAZY_TARGET_DISTRIBUTIONS": "0"}


def _pack(tmp_path, bits: int | None) -> str:
    model = tmp_path / f"a3b-{bits}"
    model.mkdir()
    config: dict = {"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text"}}
    if bits is not None:
        config["quantization"] = {"bits": bits, "group_size": 64, "mode": "affine"}
    (model / "config.json").write_text(json.dumps(config))
    return str(model)


def _args(model: str) -> argparse.Namespace:
    return argparse.Namespace(
        model=model, verify_strategy="capture_commit", generation_mode="mtp", scheduler_mode="serial"
    )


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    for name in ("MTPLX_COMPILED_VERIFY", *PAIR):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("bits", [4, 5, 6, 8, None])
def test_the_routed_body_reads_its_rows_at_once(tmp_path, bits):
    overrides = _server_runtime_env_overrides(_args(_pack(tmp_path, bits)), {})
    assert {key: overrides.get(key) for key in PAIR} == PAIR
    assert normalize_runtime_env_overrides(overrides) == overrides


def test_an_export_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "0")
    overrides = _server_runtime_env_overrides(_args(_pack(tmp_path, 4)), {})
    assert "MTPLX_BATCH_TARGET_ARRAYS" not in overrides
    assert overrides["MTPLX_LAZY_TARGET_DISTRIBUTIONS"] == "0"
