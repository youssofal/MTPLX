"""The engine's start check can be forced to fail (``MTPLX_NATIVE_ENGINE_TEST_FAIL_START``), so a
release gate drives the fallback on an installed wheel without touching the installed files."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx

from mtplx.engine import runtime

_NATIVE_VERSION = (
    Path(__file__).resolve().parents[2] / "native" / "VERSION"
).read_text(encoding="utf-8").strip()


class _GoodEngine:
    pass


for _method in runtime.REQUIRED_ENGINE_METHODS:
    setattr(_GoodEngine, _method, staticmethod(lambda *_a, **_k: None))


class _GoodModule:
    NATIVE_API = runtime.NATIVE_API
    __version__ = _NATIVE_VERSION
    BUILT_AGAINST_MLX = mx.__version__
    Engine = _GoodEngine

    @staticmethod
    def self_check():
        return ""

    @staticmethod
    def abi_probe(array):
        return None


for _sym in runtime.REQUIRED_NATIVE_SYMBOLS:
    if not hasattr(_GoodModule, _sym):
        setattr(_GoodModule, _sym, staticmethod(lambda *_a, **_k: None))


def test_a_good_module_passes_the_start_check(monkeypatch):
    monkeypatch.delenv(runtime.TEST_FAIL_START_ENV, raising=False)
    assert runtime._check_module(_GoodModule) == ""


def test_the_forced_failure_reports_as_a_failed_self_check(monkeypatch):
    monkeypatch.setenv(runtime.TEST_FAIL_START_ENV, "1")
    problem = runtime._check_module(_GoodModule)
    assert "self check failed" in problem and runtime.TEST_FAIL_START_ENV in problem
    monkeypatch.setenv(runtime.TEST_FAIL_START_ENV, "0")
    assert runtime._check_module(_GoodModule) == ""
