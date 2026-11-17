"""The 35B-A3B lane's batched distribution read, fenced to the body it was measured on.

The server pins the batched read (``MTPLX_BATCH_TARGET_ARRAYS=1`` with
``MTPLX_LAZY_TARGET_DISTRIBUTIONS=0``) for the 35B lane so the compiled verify
steps make the round's read themselves. Until the Balance pack's own
interleaved pair is measured, only the 4-bit body (the Speed pack and its FP16
sibling) gets it; an operator's export wins either way.
"""

from __future__ import annotations

import argparse
import json

import pytest

from mtplx.profiles import normalize_runtime_env_overrides
from mtplx.server.openai import _server_runtime_env_overrides, _served_trunk_quant_bits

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


def test_the_speed_body_reads_its_rows_at_once(tmp_path):
    overrides = _server_runtime_env_overrides(_args(_pack(tmp_path, 4)), {})
    assert {key: overrides.get(key) for key in PAIR} == PAIR
    assert normalize_runtime_env_overrides(overrides) == overrides


@pytest.mark.parametrize("bits", [6, 8, None])
def test_other_bodies_keep_the_per_row_read_until_measured(tmp_path, bits):
    overrides = _server_runtime_env_overrides(_args(_pack(tmp_path, bits)), {})
    assert not set(PAIR) & set(overrides)
    assert overrides["MTPLX_COMPILED_VERIFY"] == "1"  # the bank itself is not fenced here


def test_an_export_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_BATCH_TARGET_ARRAYS", "0")
    overrides = _server_runtime_env_overrides(_args(_pack(tmp_path, 4)), {})
    assert "MTPLX_BATCH_TARGET_ARRAYS" not in overrides
    assert overrides["MTPLX_LAZY_TARGET_DISTRIBUTIONS"] == "0"


def test_the_body_width_comes_from_the_pack_config(tmp_path):
    assert _served_trunk_quant_bits(_args(_pack(tmp_path, 6))) == 6
    assert _served_trunk_quant_bits(_args(_pack(tmp_path, None))) is None
