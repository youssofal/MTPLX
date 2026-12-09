"""CPU-only verification of the NATIVE_API=2 contract and loud engine-off state."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from fastapi.testclient import TestClient

from mtplx.engine import coverage, runtime
from mtplx.server import inkling_streams, openai

_REPO_ROOT = Path(__file__).resolve().parents[2]
_NATIVE_VERSION = (_REPO_ROOT / "native" / "VERSION").read_text(encoding="utf-8").strip()


def _complete_fake_module(**overrides):
    class FakeEngine:
        pass

    for method in runtime.REQUIRED_ENGINE_METHODS:
        setattr(FakeEngine, method, lambda self, *a, **kw: None)

    attrs = {
        "NATIVE_API": runtime.NATIVE_API,
        "__version__": _NATIVE_VERSION,
        "BUILT_AGAINST_MLX": mx.__version__,
        "self_check": lambda: "",
        "abi_probe": lambda a: int(a.size),
        "Engine": FakeEngine,
    }
    for name in runtime.REQUIRED_NATIVE_SYMBOLS:
        attrs.setdefault(name, lambda *a, **kw: None)
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def test_native_api_version_and_source_constants():
    root = _REPO_ROOT
    assert runtime.NATIVE_API == 2
    native_version = (root / "native" / "VERSION").read_text(encoding="utf-8").strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", native_version), f"Invalid native/VERSION: {native_version!r}"
    mm = (root / "native" / "bindings" / "module.mm").read_text()
    assert "constexpr int kNativeApi = 2;" in mm


def test_check_module_accepts_complete_api2_module():
    mod = _complete_fake_module()
    assert runtime._check_module(mod) == ""


@pytest.mark.parametrize(
    "missing_symbol",
    ["commit_kv_pair", "launch_atomic", "write_history_rows_many", "write_scalar_inplace"],
)
def test_check_module_rejects_missing_required_module_symbol(missing_symbol):
    mod = _complete_fake_module()
    delattr(mod, missing_symbol)
    err = runtime._check_module(mod)
    assert "missing required native symbols" in err
    assert missing_symbol in err


@pytest.mark.parametrize("missing_method", ["step_round", "set_spin_lead_us", "release_idle_temporaries"])
def test_check_module_rejects_missing_required_engine_method(missing_method):
    mod = _complete_fake_module()
    delattr(mod.Engine, missing_method)
    err = runtime._check_module(mod)
    assert "missing required native symbols" in err
    assert f"Engine.{missing_method}" in err


def test_status_summary_reports_loud_off_states_and_active_state(monkeypatch):
    # 1. Explicitly switched off via env
    monkeypatch.setenv(runtime.SWITCH_ENV, "0")
    off = runtime.status_summary()
    assert off["native_engine_active"] is False
    assert off["native_engine_version"] is None
    assert off["native_engine_api"] is None
    assert "MTPLX_NATIVE_ENGINE=0" in (off["native_engine_reason"] or "")

    # 2. Unavailable module
    monkeypatch.delenv(runtime.SWITCH_ENV, raising=False)
    monkeypatch.setattr(runtime, "_NATIVE", None)
    monkeypatch.setattr(runtime, "_REASON", "module_missing")
    missing = runtime.status_summary()
    assert missing == {
        "native_engine_active": False,
        "native_engine_version": None,
        "native_engine_api": None,
        "native_engine_reason": "module_missing",
    }

    # 3. Shadow mode (loaded but not serving)
    fake = _complete_fake_module()
    monkeypatch.setattr(runtime, "_NATIVE", fake)
    monkeypatch.setattr(runtime, "_REASON", "")
    monkeypatch.setenv(runtime.SWITCH_ENV, "shadow")
    shadow = runtime.status_summary()
    assert shadow["native_engine_active"] is False
    assert shadow["native_engine_version"] == _NATIVE_VERSION
    assert shadow["native_engine_api"] == 2
    assert "shadow" in (shadow["native_engine_reason"] or "")

    # 4. Active serving mode
    monkeypatch.delenv(runtime.SWITCH_ENV, raising=False)
    active = runtime.status_summary()
    assert active == {
        "native_engine_active": True,
        "native_engine_version": _NATIVE_VERSION,
        "native_engine_api": 2,
        "native_engine_reason": None,
    }


def test_coverage_status_marks_inactive_when_switched_off(monkeypatch):
    monkeypatch.setenv(runtime.SWITCH_ENV, "0")
    cov = coverage.status()
    assert cov["active"] is False
    assert cov["serves"] == []
    assert cov["api"] is None


def test_health_endpoint_and_receipt_expose_native_engine_fields(monkeypatch):
    from tests.test_server_openai import _fake_state

    monkeypatch.setenv(runtime.SWITCH_ENV, "0")
    client = TestClient(openai.create_app(_fake_state()))
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["native_engine_active"] is False
    assert body["native_engine_version"] is None
    assert body["native_engine_api"] is None
    assert "MTPLX_NATIVE_ENGINE=0" in (body["native_engine_reason"] or "")

    # Receipt helper carries the exact same top-level status fields
    fields = openai._native_engine_status_fields()
    assert fields["native_engine_active"] is False
    assert "MTPLX_NATIVE_ENGINE=0" in (fields["native_engine_reason"] or "")


def test_cc_int_stream_engine_is_off_by_default_and_opt_in(monkeypatch):
    monkeypatch.delenv("MTPLX_INKLING_STREAMS", raising=False)
    reason = inkling_streams.stream_route_disabled_reason()
    assert reason is not None and "disabled by default" in reason

    monkeypatch.setenv("MTPLX_INKLING_STREAMS", "1")
    assert inkling_streams.stream_route_disabled_reason() is None
