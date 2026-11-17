"""The 35B-A3B lane's long-context verify attention: the route the 27B packs ship.

From a dense KV capacity of 8,192 the verify window's attention reads each KV
head once for all of its rows (the tensor-unit head-dimension split and its
wider form, the scalar packed kernel where they decline) instead of one walk of
the whole history per query head and row. The server sets it for the 35B lane
on tensor-unit Macs, where it was measured (every body: the attention reads the
same keys and values whatever the expert bits); an operator's export wins, and
the keys pass the boot-time validator of model runtime overrides, without
which the lane's server would refuse to start.
"""

from __future__ import annotations

import argparse
import json

import pytest

from mtplx.profiles import apply_profile_env, normalize_runtime_env_overrides
from mtplx.server import openai as server

ROUTE = {
    "MTPLX_GQA_PACKED_SDPA": "1",
    "MTPLX_GQA_PACKED_SDPA_THRESHOLD": "8192",
    "MTPLX_NAX_FLASH_ROUTE": "1",
}


def _pack(tmp_path, model_type: str = "qwen3_5_moe", bits: int | None = 4) -> str:
    model = tmp_path / f"{model_type}-{bits}"
    model.mkdir()
    config: dict = {"model_type": model_type, "text_config": {"model_type": f"{model_type}_text"}}
    if bits is not None:
        config["quantization"] = {"bits": bits, "group_size": 64, "mode": "affine"}
    (model / "config.json").write_text(json.dumps(config))
    return str(model)


def _args(model: str, scheduler_mode: str = "serial") -> argparse.Namespace:
    return argparse.Namespace(
        model=model, verify_strategy="capture_commit", generation_mode="mtp", scheduler_mode=scheduler_mode
    )


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    for name in ("MTPLX_COMPILED_VERIFY", "MTPLX_BATCH_TARGET_ARRAYS", "MTPLX_LAZY_TARGET_DISTRIBUTIONS", *ROUTE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(server, "_qwen4_tensor_unit_gpu", lambda: True)


@pytest.mark.parametrize("bits", [4, 6, 8, None])
def test_every_35b_body_verifies_on_the_long_context_route(tmp_path, bits):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path, bits=bits)), {})
    assert {key: overrides.get(key) for key in ROUTE} == ROUTE


def test_the_keys_pass_the_boot_time_validator(tmp_path, monkeypatch):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path)), {})
    assert normalize_runtime_env_overrides(overrides) == overrides
    # And the server's own applier writes them (it validates the same way).
    environ: dict[str, str] = {}
    apply_profile_env("sustained", environ=environ, runtime_env_overrides=overrides)
    assert {key: environ.get(key) for key in ROUTE} == ROUTE


def test_an_export_wins_including_off(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_GQA_PACKED_SDPA", "0")
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path)), {})
    assert "MTPLX_GQA_PACKED_SDPA" not in overrides
    assert overrides["MTPLX_NAX_FLASH_ROUTE"] == "1"


def test_a_mac_without_tensor_units_keeps_mlx_attention(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "_qwen4_tensor_unit_gpu", lambda: False)
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path)), {})
    assert not set(ROUTE) & set(overrides)
    assert overrides["MTPLX_COMPILED_VERIFY"] == "1"  # the rest of the lane is unchanged


def test_the_batch_service_keeps_its_own_contract(tmp_path):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path), scheduler_mode="mtp_batch"), {})
    assert not set(ROUTE) & set(overrides)


def test_other_families_are_left_to_their_profiles(tmp_path):
    overrides = server._server_runtime_env_overrides(_args(_pack(tmp_path, model_type="qwen3_5")), {})
    assert not set(ROUTE) & set(overrides)
