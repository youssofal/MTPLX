"""Tests for X-MTPLX-Priority validation, warnings, and response propagation."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.model_scheduler import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_NORMAL,
    PRIORITY_WARNING_HEADER,
    normalize_priority,
    parse_request_priority,
    parse_request_priority_with_warning,
)
from mtplx.profiles import get_profile
from mtplx.server import openai
from mtplx.server.dashboard_state import DashboardState


class _ImmediateExecutor:
    def submit(self, fn, *args, **kwargs):
        future: Future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except BaseException as exc:  # pragma: no cover
            future.set_exception(exc)
        return future

    def shutdown(self, **_kwargs):
        return None


def _fake_openai_state():
    args = openai.parse_args(["--warmup-tokens", "0"])
    args.stats_footer = False
    return SimpleNamespace(
        args=args,
        model_id="mtplx-test-model",
        lock=Lock(),
        runtime=SimpleNamespace(
            model_path=Path("models/example"),
            mtp_enabled=True,
            tokenizer=SimpleNamespace(
                decode=lambda tokens, **_kwargs: "".join(
                    chr(int(token)) for token in tokens
                ),
            ),
        ),
        profile=get_profile(args.profile),
        context_window=4096,
        load_time_s=0.1,
        draft_lm_head={"installed": False, "reason": "test"},
        draft_head_identity="test-head",
        template_hash="test-template",
        main_system_prompt_hash=None,
        fast_path_env_status={},
        profile_env_status={},
        mlx_cache_limit_status={"configured": False},
        metal_memory_caps={"applied": False, "reason": "test"},
        mlx_runtime_status={"ok": True, "stock_pypi_layout": True},
        warmup_status={"enabled": False, "ran": False, "tokens": 0},
        last_metrics=[],
        rate_limiter=openai._RateLimiter(0),
        sessions=SimpleNamespace(
            list_sessions=lambda: {"sessions": [], "count": 0, "session_bank": {}},
            clear_session=lambda session_id: {"cleared": session_id},
            clear_all=lambda: {"cleared": True},
        ),
        generation_executor=_ImmediateExecutor(),
        dashboard=DashboardState(),
    )


def _fake_generation(text: str = "OK"):
    tokens = [ord(ch) for ch in text]

    def runner(_state, _prompt_ids, **kwargs):
        callback = kwargs.get("token_callback")
        if callback is not None:
            for token in tokens:
                callback([token])
        return {
            "text": text,
            "tokens": tokens,
            "stats": {
                "generation_mode": "ar",
                "mtp_depth": 0,
                "completion_tokens": len(tokens),
            },
            "prompt_tokens": 3,
            "completion_tokens": len(tokens),
            "finish_reason": "stop",
        }

    return runner


@pytest.mark.parametrize(
    ("headers", "metadata", "expected"),
    [
        (None, None, PRIORITY_NORMAL),
        ({}, None, PRIORITY_NORMAL),
        ({"X-MTPLX-Priority": ""}, None, PRIORITY_NORMAL),
        ({"X-MTPLX-Priority": "   "}, None, PRIORITY_NORMAL),
        ({"X-MTPLX-Priority": "high"}, None, PRIORITY_HIGH),
        ({"x-mtplx-priority": "HIGH"}, None, PRIORITY_HIGH),
        ({"X-Mtplx-Priority": " high "}, None, PRIORITY_HIGH),
        ({"x-mtplx-priority": "urgent"}, None, PRIORITY_HIGH),
        ({"x-mtplx-priority": "interactive"}, None, PRIORITY_HIGH),
        ({"x-mtplx-priority": "1"}, None, PRIORITY_HIGH),
        ({"x-mtplx-priority": "normal"}, None, PRIORITY_NORMAL),
        ({"x-mtplx-priority": "default"}, None, PRIORITY_NORMAL),
        ({"x-mtplx-priority": "standard"}, None, PRIORITY_NORMAL),
        ({"x-mtplx-priority": "0"}, None, PRIORITY_NORMAL),
        ({"x-mtplx-priority": "low"}, None, PRIORITY_LOW),
        ({"x-mtplx-priority": "background"}, None, PRIORITY_LOW),
        ({"x-mtplx-priority": "batch"}, None, PRIORITY_LOW),
        ({"x-mtplx-priority": "-1"}, None, PRIORITY_LOW),
        ({}, {"priority": "high"}, PRIORITY_HIGH),
        ({}, {"priority": "normal"}, PRIORITY_NORMAL),
        ({}, {"priority": "low"}, PRIORITY_LOW),
        ({"X-MTPLX-Priority": "high"}, {"priority": "critcal"}, PRIORITY_HIGH),
    ],
)
def test_valid_priorities_emit_no_warnings(caplog, headers, metadata, expected):
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        rank, warning = parse_request_priority_with_warning(headers, metadata)
        compat_rank = parse_request_priority(headers, metadata)

    assert rank == expected
    assert compat_rank == expected
    assert warning is None
    assert caplog.records == []


@pytest.mark.parametrize(
    "bad_value",
    ["critcal", "highest", "nonsense", "1.5", "bad\nvalue", "x" * 100],
)
def test_unrecognized_header_priority_logs_warning_and_defaults_normal(caplog, bad_value):
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        rank, warning = parse_request_priority_with_warning({"X-MTPLX-Priority": bad_value})

    assert rank == PRIORITY_NORMAL
    assert warning is not None
    assert "X-MTPLX-Priority" in warning
    assert "defaulting to normal" in warning
    assert "\n" not in warning
    assert "\r" not in warning
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert warning in caplog.records[0].getMessage()

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        assert parse_request_priority({"x-mtplx-priority": bad_value}) == PRIORITY_NORMAL
    assert len(caplog.records) == 1


@pytest.mark.parametrize("bad_value", ["critcal", "highest", True])
def test_unrecognized_metadata_priority_logs_warning_and_defaults_normal(caplog, bad_value):
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        rank, warning = parse_request_priority_with_warning({}, {"priority": bad_value})

    assert rank == PRIORITY_NORMAL
    assert warning is not None
    assert "metadata.priority" in warning
    assert len(caplog.records) == 1


def test_empty_header_falls_back_to_metadata_and_invalid_header_wins(caplog):
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        rank_empty, warn_empty = parse_request_priority_with_warning(
            {"X-MTPLX-Priority": "   "}, {"priority": "critcal"}
        )
    assert rank_empty == PRIORITY_NORMAL
    assert warn_empty is not None and "metadata.priority" in warn_empty
    assert len(caplog.records) == 1

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        rank_bad_hdr, warn_bad_hdr = parse_request_priority_with_warning(
            {"X-MTPLX-Priority": "critcal"}, {"priority": "high"}
        )
    assert rank_bad_hdr == PRIORITY_NORMAL
    assert warn_bad_hdr is not None and "X-MTPLX-Priority" in warn_bad_hdr
    assert len(caplog.records) == 1


def test_normalize_priority_warns_on_bool_and_invalid_strings(caplog):
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        assert normalize_priority(True) == PRIORITY_NORMAL
        assert normalize_priority("critcal") == PRIORITY_NORMAL
        assert normalize_priority(2) == 2

    assert len(caplog.records) == 2


def test_endpoints_surface_priority_warning_header_on_invalid_priority(monkeypatch, caplog):
    state = _fake_openai_state()
    captured: list[dict] = []
    runner = _fake_generation("OK")

    def fake_run_generation(st, prompt_ids, **kwargs):
        captured.append(dict(kwargs.get("request_observability") or {}))
        return runner(st, prompt_ids, **kwargs)

    monkeypatch.setattr(openai, "_encode_messages", lambda *_args, **_kwargs: [1, 2, 3])
    monkeypatch.setattr(openai, "_encode_prompt", lambda *_args, **_kwargs: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", fake_run_generation)
    client = TestClient(openai.create_app(state))

    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        ok_resp = client.post(
            "/v1/chat/completions",
            headers={"x-mtplx-cache-mode": "bypass", "X-MTPLX-Priority": "high"},
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        )
    assert ok_resp.status_code == 200
    assert PRIORITY_WARNING_HEADER not in ok_resp.headers
    assert captured[-1]["request_priority"] == PRIORITY_HIGH
    assert "request_priority_warning" not in captured[-1]
    assert caplog.records == []

    # Invalid header on non-streaming and streaming chat, responses, messages, completions.
    for path, body in (
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        ),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, "stream": True},
        ),
        (
            "/v1/responses",
            {"input": "hi", "max_output_tokens": 4},
        ),
        (
            "/v1/messages",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
        ),
        (
            "/v1/completions",
            {"prompt": "hi", "max_tokens": 4},
        ),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
            resp = client.post(
                path,
                headers={"x-mtplx-cache-mode": "bypass", "X-MTPLX-Priority": "critcal"},
                json=body,
            )
        assert resp.status_code == 200, (path, body)
        warning_hdr = resp.headers.get(PRIORITY_WARNING_HEADER)
        assert warning_hdr and "critcal" in warning_hdr, (path, resp.headers)
        assert "request_priority" not in captured[-1]
        assert captured[-1]["request_priority_warning"] == warning_hdr
        assert len(caplog.records) == 1


@pytest.mark.parametrize(
    "out_of_range",
    ["2", "-2", "999999", "-2000000000", 2, -2, 999_999, -2_000_000_000],
)
def test_out_of_range_numeric_priorities_warn_and_default_normal(caplog, out_of_range):
    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        hdr_rank, hdr_warn = parse_request_priority_with_warning(
            {"X-MTPLX-Priority": str(out_of_range)}
        )
        meta_rank, meta_warn = parse_request_priority_with_warning(
            {}, {"priority": out_of_range}
        )

    assert hdr_rank == PRIORITY_NORMAL
    assert meta_rank == PRIORITY_NORMAL
    assert hdr_warn is not None and "out-of-range" in hdr_warn and hdr_warn.isascii()
    assert meta_warn is not None and "out-of-range" in meta_warn and meta_warn.isascii()
    assert len(caplog.records) == 2


def test_internal_normalize_priority_clamps_away_from_no_pending_sentinel():
    from mtplx.model_scheduler import ModelWorkScheduler, _NO_PENDING_PRIORITY

    clamped_low = normalize_priority(-2_000_000_000)
    clamped_high = normalize_priority(2_000_000_000)
    assert clamped_low > _NO_PENDING_PRIORITY
    assert clamped_high < (1 << 30)

    sched = ModelWorkScheduler(name="test-priority-clamp")
    try:
        # Simulate an active task running at the clamped low priority with no
        # pending foreground work: _highest_pending_fg_priority == _NO_PENDING_PRIORITY
        # must stay strictly below clamped_low so has_higher_priority_pending() is False.
        sched._active_priority = clamped_low
        assert sched.has_higher_priority_pending() is False
    finally:
        sched.shutdown()


@pytest.mark.parametrize("bad_unicode", ["🚀", "高", "high\u2028bad"])
def test_non_latin1_unicode_priority_returns_200_with_ascii_warning_header(
    monkeypatch, caplog, bad_unicode
):
    state = _fake_openai_state()
    monkeypatch.setattr(openai, "_encode_messages", lambda *_args, **_kwargs: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", _fake_generation("OK"))
    client = TestClient(openai.create_app(state))

    for path, body in (
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "metadata": {"priority": bad_unicode},
            },
        ),
        (
            "/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "stream": True,
                "metadata": {"priority": bad_unicode},
            },
        ),
        (
            "/v1/responses",
            {
                "input": "hi",
                "max_output_tokens": 4,
                "metadata": {"priority": bad_unicode},
            },
        ),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
            resp = client.post(
                path,
                headers={"x-mtplx-cache-mode": "bypass"},
                json=body,
            )
        assert resp.status_code == 200, (path, bad_unicode, resp.text)
        warning_hdr = resp.headers.get(PRIORITY_WARNING_HEADER)
        assert warning_hdr is not None
        assert warning_hdr.isascii(), f"non-ASCII warning header: {warning_hdr!r}"
        assert "metadata.priority" in warning_hdr
        assert len(caplog.records) == 1


def test_huge_out_of_range_numeric_priority_warning_header_is_bounded(caplog):
    huge_digits = "9" * 4200
    huge_neg_digits = "-" + ("9" * 4200)
    # Also exceed Python's default 4,300-digit int_max_str_digits threshold!
    huge_python_int = (10**4500) - 1

    with caplog.at_level(logging.WARNING, logger="mtplx.model_scheduler"):
        r1, w1 = parse_request_priority_with_warning({"X-MTPLX-Priority": huge_digits})
        r2, w2 = parse_request_priority_with_warning(
            {"X-MTPLX-Priority": huge_neg_digits}
        )
        r3, w3 = parse_request_priority_with_warning({}, {"priority": huge_python_int})
        r4, w4 = parse_request_priority_with_warning({}, {"priority": -huge_python_int})

    for rank, warn in ((r1, w1), (r2, w2)):
        assert rank == PRIORITY_NORMAL
        assert warn is not None
        assert warn.isascii()
        assert "out-of-range" in warn
        assert "..." in warn
        assert len(warn) <= 200, f"unbounded warning header ({len(warn)} bytes): {warn!r}"
    for rank, warn in ((r3, w3), (r4, w4)):
        assert rank == PRIORITY_NORMAL
        assert warn is not None
        assert warn.isascii()
        assert "out-of-range" in warn
        assert "-bit int>" in warn
        assert len(warn) <= 200, f"unbounded warning header ({len(warn)} bytes): {warn!r}"
    assert len(caplog.records) == 4

