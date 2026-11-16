"""The speed and quality dial's surfaces: `--precision` on start and serve, the
server's resolution and request-log fields, `/health`, config and the probe."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from mtplx.cli import main
from mtplx.server import openai as server

DENSE_27B = "Qwen3.8-27B-MTPLX-Optimized-Speed"
FLASH_NEXT = "Qwen3.8-Flash-Next-MTPLX-Optimized-Speed"


@pytest.fixture(autouse=True)
def _no_tensor_units(monkeypatch):
    monkeypatch.setattr("mtplx.nax_detect.nax_available", lambda: False)


def _args(model: str, precision: str | None, kv: str = "off") -> SimpleNamespace:
    return SimpleNamespace(model=model, backend_id=None, precision=precision, paged_kv_quantization=kv)


def test_balanced_keeps_the_27b_history_in_eight_bits():
    args = _args(DENSE_27B, "balanced")
    resolved, _capability = server._resolve_precision(args)
    assert args.paged_kv_quantization == "q8"
    fields = server._precision_receipt(resolved, args.paged_kv_quantization)
    assert fields == {
        "precision": "balanced",
        "precision_effective": "balanced",
        "history_bits": 8,
        "operand_bits": 16,
        "lossless": False,
    }


def test_a_position_does_only_what_the_model_can_run():
    # Flash-Next has no quantized history route: Balanced runs as Quality.
    args = _args(FLASH_NEXT, "balanced")
    resolved, capability = server._resolve_precision(args)
    assert args.paged_kv_quantization == "off"
    assert server._precision_receipt(resolved, "off")["precision_effective"] == "quality"
    # Speed equals Balanced until a family has an 8-bit operand kernel.
    speed, _ = server._resolve_precision(_args(DENSE_27B, "speed"))
    assert speed.effective.value == "balanced"
    health = server._precision_health(
        SimpleNamespace(precision_capability=capability, precision_fields={"precision": "balanced"})
    )
    assert [row["precision_effective"] for row in health["positions"]] == ["quality"] * 3


def test_quality_is_the_default_and_leaves_an_explicit_kv_switch_alone():
    args = _args(DENSE_27B, None, kv="q8")
    resolved, _ = server._resolve_precision(args)
    assert resolved.requested.value == "quality" and args.paged_kv_quantization == "q8"
    fields = server._precision_receipt(resolved, "q8")
    assert fields["precision"] == "quality" and fields["precision_effective"] == "custom"
    assert fields["history_bits"] == 8 and fields["lossless"] is False
    quality, _ = server._resolve_precision(_args(DENSE_27B, None))
    assert server._precision_receipt(quality, "off")["lossless"] is True


def test_every_request_log_row_says_which_position_served_it():
    state = SimpleNamespace(precision_fields={"precision": "balanced", "history_bits": 8})
    record: dict = {"request_id": None, "warmup": True}
    server._record_request_metrics(
        SimpleNamespace(**vars(state), last_metrics=[], args=SimpleNamespace(), dashboard=None), record
    )
    assert record["precision"] == "balanced" and record["history_bits"] == 8


def test_start_forwards_the_position_to_the_server(capsys):
    code = main(
        ["start", "claude-code", "--dry-run", "--json", "--model", "models/example", "--yes",
         "--precision", "balanced"]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["agent_client"]["server_command"].endswith("--precision balanced")


def test_the_position_is_a_saved_setting(tmp_path, monkeypatch, capsys):
    from mtplx.config import load_user_config

    config = tmp_path / "config.toml"
    monkeypatch.setenv("MTPLX_CONFIG", str(config))
    assert main(["config", "set", "precision", "balanced"]) == 0
    assert load_user_config(config).precision == "balanced"
    with pytest.raises(SystemExit) as refused:
        main(["config", "set", "precision", "fast"])
    assert "quality, balanced, or speed" in str(refused.value)
    capsys.readouterr()


def test_the_probe_shows_what_each_position_does(capsys):
    assert main(["precision", "--model", DENSE_27B, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["default"] == "quality" and payload["tensor_units"] is False
    assert [row["does_something"] for row in payload["positions"]] == [True, True, False]
    assert main(["precision", "--model", FLASH_NEXT]) == 0
    out = capsys.readouterr().out
    assert "balanced  same as quality here" in out and "speed     same as quality here" in out


def test_a_lossy_position_is_part_of_the_cache_identity(monkeypatch):
    from mtplx import precision as dial

    def fingerprint(position):
        resolved = dial.resolve(dial.Position(position), dial.capability_for_model(DENSE_27B, tensor_units=False))
        state = SimpleNamespace(precision=resolved)
        parts = []
        dial_identity = getattr(getattr(getattr(state, "precision", None), "precision", None), "identity", "")
        if dial_identity:
            parts.append(f"precision={dial_identity}")
        return parts

    # The server's rule, read from the same attribute path _policy_fingerprint reads.
    assert fingerprint("quality") == []
    assert fingerprint("balanced") == ["precision=h8o16"]
    source = open(server.__file__, encoding="utf-8").read()
    assert 'parts.append(f"precision={dial_identity}")' in source
