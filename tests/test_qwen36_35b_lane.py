"""The Qwen 3.6 35B-A3B's lane: the server turns its compiled verify bank on.

``mtplx serve`` and ``start`` launch the Speed pack on capture-commit at depth 3
with the per-round depth (``tests/test_public_cli.py``); the app's preset says
the same (``MTPLXAppCoreTests``). The compiled bank, which that lane runs on, is
switched on inside the server process for this family, so the three surfaces
resolve one lane. These cases hold the fence: the family, the strategy, the
scheduler, and an operator's export.
"""

from __future__ import annotations

import argparse
import json

import pytest

from mtplx.profiles import normalize_runtime_env_overrides
from mtplx.server.openai import _server_runtime_env_overrides


def _pack(tmp_path, model_type: str):
    model = tmp_path / model_type
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps({"model_type": model_type, "text_config": {"model_type": f"{model_type}_text"}})
    )
    return str(model)


def _args(model: str, *, strategy: str = "capture_commit", scheduler: str = "serial", mode: str = "mtp"):
    return argparse.Namespace(
        model=model, verify_strategy=strategy, generation_mode=mode, scheduler_mode=scheduler
    )


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY", raising=False)


def test_the_35b_on_capture_commit_verifies_on_the_compiled_bank(tmp_path):
    overrides = _server_runtime_env_overrides(_args(_pack(tmp_path, "qwen3_5_moe")), {})
    assert overrides["MTPLX_COMPILED_VERIFY"] == "1"
    # Every key the server stamps passes the boot-time validator.
    assert normalize_runtime_env_overrides(overrides) == overrides


def test_a_pack_stamp_or_an_export_wins(tmp_path, monkeypatch):
    model = _pack(tmp_path, "qwen3_5_moe")
    stamped = _server_runtime_env_overrides(_args(model), {"MTPLX_COMPILED_VERIFY": "0"})
    assert stamped["MTPLX_COMPILED_VERIFY"] == "0"
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "0")
    assert "MTPLX_COMPILED_VERIFY" not in _server_runtime_env_overrides(_args(model), {})


@pytest.mark.parametrize("strategy", ["target_prefix", "batched"])
def test_another_strategy_keeps_its_own_verify(tmp_path, strategy):
    overrides = _server_runtime_env_overrides(_args(_pack(tmp_path, "qwen3_5_moe"), strategy=strategy), {})
    assert "MTPLX_COMPILED_VERIFY" not in overrides


@pytest.mark.parametrize(("typed", "expected"), [(False, "rounds"), (True, "expected_value")])
def test_a_client_tables_policy_gives_way_but_a_typed_one_stays(typed, expected):
    """`mtplx start pi` and `hermes` set the expected-value policy from their
    client table; on the 35B the pack's lane replaces it, as the app's 35B
    preset replaces its targets' policy. A policy the user typed stays."""
    from types import SimpleNamespace

    from mtplx.commands import public

    args = SimpleNamespace(
        _cli_flags={"adaptive-policy"} if typed else set(),
        adaptive_policy="expected_value",
        depth=3,
        verify_strategy="capture_commit",
        chat_template_profile="local_qwen36",
    )
    public._apply_qwen36_35b_optimized_speed_defaults(
        args, public.QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID
    )
    assert args.adaptive_policy == expected


def test_the_batch_service_keeps_its_own_contract():
    """`--scheduler-mode mtp_batch` serves this pack at target_prefix and depth 1
    (`_validate_mtp_batch_settings` refuses anything else), so the lane's
    defaults leave a batch launch as it was."""
    from types import SimpleNamespace

    from mtplx.commands import public

    args = SimpleNamespace(
        _cli_flags=set(),
        scheduler_mode="mtp_batch",
        adaptive_policy="none",
        depth=3,
        verify_strategy="capture_commit",
        chat_template_profile="local_qwen36",
    )
    public._apply_qwen36_35b_optimized_speed_defaults(
        args, public.QWEN36_35B_OPTIMIZED_SPEED_PUBLIC_MODEL_ID
    )
    assert (args.depth, args.verify_strategy, args.adaptive_policy) == (1, "target_prefix", "none")


def test_plain_decoding_and_other_families_are_untouched(tmp_path):
    moe = _pack(tmp_path, "qwen3_5_moe")
    assert "MTPLX_COMPILED_VERIFY" not in _server_runtime_env_overrides(_args(moe, mode="ar"), {})
    dense = _pack(tmp_path, "qwen3_5")
    assert "MTPLX_COMPILED_VERIFY" not in _server_runtime_env_overrides(_args(dense), {})
    unreadable = str(tmp_path / "missing")
    assert "MTPLX_COMPILED_VERIFY" not in _server_runtime_env_overrides(_args(unreadable), {})
