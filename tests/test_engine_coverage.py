"""Which models the Metal engine serves on this Mac: the app's V3 badge."""

from __future__ import annotations

import json

from mtplx.engine import coverage
from mtplx.engine import runtime as engine_runtime


def test_the_engine_serves_its_backends_only_where_it_loads(monkeypatch):
    monkeypatch.delenv(engine_runtime.SWITCH_ENV, raising=False)
    monkeypatch.setattr(engine_runtime, "available", lambda: True)
    monkeypatch.setattr(engine_runtime, "module_version", lambda: "1.2")
    monkeypatch.setattr(engine_runtime, "module_api", lambda: 2)
    assert coverage.status() == {
        "mode": "auto",
        "active": True,
        "available": True,
        "api": 2,
        "serves": [
            "inkling2_loop",
            "qwen4_exp",
            "qwen4_moe",
            "qwen4",
            "qwen3_5_moe",
            "qwen3_5",
            "nemochonk",
        ],
        "reason": "",
        "module_version": "1.2",
        "dense_shapes": [[2560, 9216], [4096, 12288], [5120, 17408]],
    }
    monkeypatch.setattr(engine_runtime, "available", lambda: False)
    monkeypatch.setattr(engine_runtime, "unavailable", lambda: "module_missing")
    missing = coverage.status()
    assert missing["active"] is False and missing["serves"] == [] and missing["reason"] == "module_missing"


def test_switched_off_or_shadow_serves_nothing(monkeypatch):
    monkeypatch.setenv(engine_runtime.SWITCH_ENV, "0")
    monkeypatch.setattr(
        engine_runtime, "available", lambda: (_ for _ in ()).throw(AssertionError("off never loads"))
    )
    off = coverage.status()
    assert off["serves"] == [] and off["available"] is None and "switched off" in off["reason"]
    monkeypatch.setenv(engine_runtime.SWITCH_ENV, "shadow")
    monkeypatch.setattr(engine_runtime, "available", lambda: True)
    assert coverage.status()["serves"] == []


def test_hardware_inspect_tells_the_app(monkeypatch, capsys):
    from mtplx import cli

    monkeypatch.setattr("mtplx.hardware.inspect_hardware", lambda: {"chip": "Apple M5 Max"})
    monkeypatch.setattr(
        coverage,
        "status",
        lambda: {"mode": "auto", "available": True, "serves": ["qwen4_exp"], "reason": ""},
    )
    assert cli.main(["hardware", "inspect", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["native_engine"]["serves"] == ["qwen4_exp"]
    assert cli.main(["hardware", "inspect"]) == 0
    assert "Metal engine (V3): serves Qwen 3.8 Flash-Next" in capsys.readouterr().out


def test_dense_and_expert_trunks_are_listed_by_their_checkpoint_types():

    from mtplx.engine import sites_qwen35

    assert coverage.SERVED_BACKENDS[sites_qwen35.MODEL_TYPE] == "Qwen 3.6 35B-A3B"
    assert coverage.SERVED_BACKENDS[sites_qwen35.DENSE_MODEL_TYPE] == "Dense Qwen hybrid"
