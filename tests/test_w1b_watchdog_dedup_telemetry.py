"""Targeted CPU unit tests for W1-B server watchdog, deduplication, telemetry,
settings patch discipline, hot-loop queue thread-id check, warmup sealing, and
4-tier fan_mode overdrive acceptance.

All tests run strictly without GPU model loading or live thermalforge calls.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
import re
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from mtplx.engine.contracts import ComputeMode
from mtplx.server import openai as srv
from mtplx.server.flight_recorder import FlightRecorder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_server_openai import _fake_state  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Watchdog rearm on token delivery (chat + completions streams)
# ---------------------------------------------------------------------------


def test_stall_probe_rearm_prevents_eos_finalize_abort_after_long_stream():
    now = [0.0]
    probe = srv._OwnerStallProbe(
        deadline_s=300.0,
        progress=lambda: 42,  # heartbeat unchanged
        clock=lambda: now[0],
    )
    # Stream delivers tokens past the 300s deadline without empty polls.
    for sec in (50.0, 150.0, 290.0, 420.0, 537.99):
        now[0] = sec
        probe.rearm(now[0])
    # Finalize pause of 0.31s (> 0.25s queue timeout) hits observe(): must NOT abort.
    now[0] = 538.30
    assert probe.observe(now[0]) is None
    # Genuine hang for full 300s after last token STILL aborts.
    now[0] = 537.99 + 299.9
    assert probe.observe(now[0]) is None
    now[0] = 537.99 + 300.0
    frozen = probe.observe(now[0])
    assert frozen is not None and frozen >= 300.0


def test_chat_and_completions_stream_token_branches_rearm_watchdog():
    source = inspect.getsource(srv.create_app)
    assert "owner_stall_probe.rearm(token_timestamp_s)" in source
    assert "owner_stall_probe.rearm(time.perf_counter())" in source


class _SimpleTokenizer:
    eos_token_id = 0
    eos_token_ids = {0}

    def apply_chat_template(self, messages, **_kwargs):
        return [1, 2, 3]

    def encode(self, text, **_kwargs):
        return [ord(ch) for ch in str(text)] or [1]

    def decode(self, tokens, **_kwargs):
        return "".join(chr(max(32, min(126, int(tok)))) for tok in tokens)


def test_chat_stream_rearms_probe_on_tokens_and_finishes_past_deadline(monkeypatch):
    """End-to-end streaming test: frozen progress heartbeat, tokens arriving past
    deadline_s, followed by a >0.25s EOS finalize pause completes cleanly."""
    state = _fake_state()
    state.runtime.tokenizer = _SimpleTokenizer()
    monkeypatch.setattr(srv, "STREAM_STALL_DEADLINE_S", 0.50)
    monkeypatch.setattr(srv.progress_heartbeat, "value", lambda: 99)

    def fake_run_gen(
        _state,
        prompt_ids,
        *,
        token_callback=None,
        **_kwargs,
    ):
        # Emit 5 tokens spaced 0.14s apart (~0.56s > 0.50s deadline) while
        # progress_heartbeat stays frozen and queue.get(0.25) never hits Empty.
        tokens = [65, 66, 67, 68, 69]
        for idx, tok in enumerate(tokens):
            if idx > 0:
                time.sleep(0.14)
            if token_callback is not None:
                token_callback([tok])
        # EOS finalize pause (> 0.25s queue poll so observe() runs, < 0.50s since last token).
        time.sleep(0.30)
        return {
            "text": "ABCDE",
            "tokens": tokens,
            "stats": {
                "generated_tokens": len(tokens),
                "decode_elapsed_s": 0.56,
                "decode_tok_s": 8.9,
                "finish_reason": "stop",
            },
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(tokens),
            "elapsed_s": 0.86,
            "tok_s": 8.9,
            "end_to_end_tok_s": 5.8,
            "finish_reason": "stop",
        }

    monkeypatch.setattr(srv, "_run_generation_dispatched", fake_run_gen)
    client = TestClient(srv.create_app(state))
    resp = client.post(
        "/v1/chat/completions",
        headers={"x-mtplx-cache-mode": "bypass"},
        json={
            "model": state.model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    body = resp.text
    assert "stream stall watchdog" not in body
    assert "[DONE]" in body


def test_chat_stream_still_aborts_genuinely_hung_owner(monkeypatch):
    state = _fake_state()
    state.runtime.tokenizer = _SimpleTokenizer()
    monkeypatch.setattr(srv, "STREAM_STALL_DEADLINE_S", 0.30)
    monkeypatch.setattr(srv.progress_heartbeat, "value", lambda: 77)
    release_worker = threading.Event()

    def hung_run_gen(_state, _prompt_ids, **_kwargs):
        release_worker.wait(timeout=3.0)
        raise srv._StreamCancelled("released")

    monkeypatch.setattr(srv, "_run_generation_dispatched", hung_run_gen)
    try:
        client = TestClient(srv.create_app(state))
        resp = client.post(
            "/v1/chat/completions",
            headers={"x-mtplx-cache-mode": "bypass"},
            json={
                "model": state.model_id,
                "messages": [{"role": "user", "content": "hang"}],
                "stream": True,
            },
        )
        assert resp.status_code == 200
        assert "stream stall watchdog" in resp.text
    finally:
        release_worker.set()


def test_completions_stream_rearms_probe_on_tokens_and_finishes_past_deadline(monkeypatch):
    state = _fake_state()
    state.runtime.tokenizer = _SimpleTokenizer()
    monkeypatch.setattr(srv, "STREAM_STALL_DEADLINE_S", 0.50)
    monkeypatch.setattr(srv.progress_heartbeat, "value", lambda: 55)

    def fake_run_gen(_state, prompt_ids, *, token_callback=None, **_kwargs):
        tokens = [72, 73, 33, 65, 66]
        for idx, tok in enumerate(tokens):
            if idx > 0:
                time.sleep(0.14)
            if token_callback is not None:
                token_callback([tok])
        time.sleep(0.30)
        return {
            "text": "HI!AB",
            "tokens": tokens,
            "stats": {
                "generated_tokens": len(tokens),
                "decode_elapsed_s": 0.56,
                "decode_tok_s": 8.9,
                "finish_reason": "stop",
            },
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(tokens),
            "elapsed_s": 0.86,
            "tok_s": 8.9,
            "end_to_end_tok_s": 5.8,
            "finish_reason": "stop",
        }

    monkeypatch.setattr(srv, "_run_generation_dispatched", fake_run_gen)
    client = TestClient(srv.create_app(state))
    resp = client.post(
        "/v1/completions",
        json={"model": state.model_id, "prompt": "hi", "stream": True},
    )
    assert resp.status_code == 200
    assert "stream stall watchdog" not in resp.text
    assert "[DONE]" in resp.text


# ---------------------------------------------------------------------------
# 2. Duplicate request-log row elimination (_StreamRows bounded LRU)
# ---------------------------------------------------------------------------


def test_stream_rows_deduplicates_late_worker_after_release(tmp_path, monkeypatch):
    log_path = tmp_path / "request-log.jsonl"
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )

    state = _fake_state()
    state.requests_completed = 0
    rid = "chatcmpl-dedup-race-001"

    srv._STREAM_ROWS.open(rid)
    err_ok = srv._record_request_metrics(
        state,
        {
            "request_id": rid,
            "completion_tokens": 61450,
            "stream_error": True,
            "error_detail": "stall timeout",
        },
    )
    assert err_ok is True
    assert not log_path.exists()

    srv._release_stream_row(state, rid, {"first_visible_kind": "reasoning"})
    lines_after_release = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines_after_release) == 1
    first_row = json.loads(lines_after_release[0])
    assert first_row["request_id"] == rid
    assert first_row["stream_error"] is True
    assert first_row["completion_tokens"] == 61450

    # Late worker arrives 80ms after release: must return False and write nothing.
    ring_before = len(getattr(state, "metrics", []) or [])
    late_ok = srv._record_request_metrics(
        state,
        {
            "request_id": rid,
            "completion_tokens": 61451,
            "stream_error": False,
        },
    )
    assert late_ok is False
    lines_after_late = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines_after_late) == 1
    assert len(getattr(state, "metrics", []) or []) == ring_before
    # Re-opening with the same ID does not remain permanently poisoned.
    srv._STREAM_ROWS.open(rid)
    assert srv._STREAM_ROWS.is_finalized(rid) is False
    srv._STREAM_ROWS.release(rid)
    # Empty release (no held row) does NOT mark finalized, so fallback error write still works.
    assert srv._STREAM_ROWS.is_finalized(rid) is False


def test_stream_rows_finalized_cache_is_bounded_to_cap():
    rows = srv._StreamRows(max_finalized=4)
    for i in range(6):
        rid = f"req-{i}"
        rows.open(rid)
        held, sup = rows.hold({"request_id": rid}, None)
        assert held is True and sup is None
        assert rows.release(rid) is not None
    assert rows.is_finalized("req-0") is False
    assert rows.is_finalized("req-1") is False
    for i in range(2, 6):
        assert rows.is_finalized(f"req-{i}") is True
    assert srv._StreamRows._DEFAULT_MAX_FINALIZED == 4096


def test_run_generation_guards_requests_completed_on_suppressed_duplicate():
    src = inspect.getsource(srv._run_generation_steps)
    assert "recorded = _record_request_metrics(state, dict(envelope))" in src
    assert "if recorded is not False:" in src


# ---------------------------------------------------------------------------
# 3. Truthful S-Mode telemetry, native_rounds, round_phases_ms, /health, settings
# ---------------------------------------------------------------------------


def test_native_rounds_block_drafter_derives_min_stage_and_real_declines():
    nr = srv._native_rounds(
        {
            "executed_speculation_mode": "block-drafter",
            "verify_calls": 14943,
            "draft_native_rounds": 14924,
            "draft_total_rounds": 14943,
            "verify_native_rounds": 14924,
            "verify_total_rounds": 14943,
            "decline_counters": {
                "block_draft_propose_compiled": 19,
                "block_draft_verify_compiled": 19,
            },
            "graphbank": {},
        }
    )
    assert nr is not None
    assert nr["rounds"] == 14943
    assert nr["native"] == 14924
    assert nr["mlx"] == 19
    assert nr["native_share"] == round(14924 / 14943, 4)
    assert nr["engine"] == "on"
    assert "no_compiled_lane" not in nr["mlx_reasons"]
    assert nr["mlx_reasons"] == {
        "block_draft_propose_compiled": 19,
        "block_draft_verify_compiled": 19,
    }

    # Draft lower than verify -> native = min(draft, verify), never verify-only!
    nr_asym = srv._native_rounds(
        {
            "verify_calls": 100,
            "draft_native_rounds": 80,
            "draft_total_rounds": 100,
            "verify_native_rounds": 98,
            "verify_total_rounds": 100,
            "graphbank": {},
        }
    )
    assert nr_asym is not None
    assert nr_asym["native"] == 80
    assert nr_asym["mlx"] == 20
    assert nr_asym["native_share"] == 0.8
    assert "no_compiled_lane" not in nr_asym["mlx_reasons"]

    # Zero rounds -> None (never 100.0!).
    assert srv._native_rounds({"executed_speculation_mode": "block-drafter", "verify_calls": 0}) is None


def test_round_phases_ms_fixes_native_share_deque_cap_and_fused_round():
    # Row [16] repro: 16,911 rounds, 16,810 native, timing deque capped at 8,192.
    phases_lossless = srv._round_phases_ms(
        {
            "verify_calls": 16911,
            "draft_time_s": 34.36,
            "verify_forward_time_s": 245.12,
            "verify_eval_time_s": 2.16,
            "graphbank": {
                "compiled_verify": {
                    "native_engine": {
                        "native": 16810,
                        "timing_ms": {
                            "samples": 8192,
                            "gpu": {"mean": 15.462},
                        },
                    }
                }
            },
        },
        decode_elapsed_s=289.67,
    )
    assert phases_lossless is not None
    assert phases_lossless["native_share"] == round(16810 / 16911, 4)
    assert phases_lossless["native_share"] == 0.994

    # Row [20] repro: block-drafter fused 1-CB puts round time into verify_time_s.
    phases_bd = srv._round_phases_ms(
        {
            "executed_speculation_mode": "block-drafter",
            "verify_calls": 14943,
            "draft_time_s": 0.0,
            "verify_forward_time_s": 0.0,
            "verify_eval_time_s": 0.0,
            "verify_time_s": 252.85,
            "commit_time_s": 0.135,
            "draft_native_rounds": 14924,
            "draft_total_rounds": 14943,
            "verify_native_rounds": 14924,
            "verify_total_rounds": 14943,
        },
        decode_elapsed_s=253.94,
    )
    assert phases_bd is not None
    assert phases_bd["fused_round"] == pytest.approx(252.85 * 1000.0 / 14943, abs=0.002)
    assert abs(phases_bd["unattributed"]) < 1.0
    assert phases_bd["native_share"] == round(14924 / 14943, 4)

    # Explicit fused_round_time_s also works directly.
    phases_explicit = srv._round_phases_ms(
        {"verify_calls": 10, "fused_round_time_s": 0.15, "verify_time_s": 0.15},
        decode_elapsed_s=0.152,
    )
    assert phases_explicit is not None
    assert phases_explicit["fused_round"] == 15.0
    assert phases_explicit["unattributed"] == pytest.approx(0.2, abs=0.001)


def test_metrics_envelope_and_record_metrics_block_drafter_and_lossless_false(tmp_path, monkeypatch):
    log_path = tmp_path / "req.jsonl"
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 88},
    )
    state = _fake_state()
    state.compute_mode = ComputeMode.SMODE_STANDARD
    # Simulate stale precision_fields claiming lossless=True.
    state.precision_fields = {"precision": "quality", "lossless": True}

    stats = {
        "executed_speculation_mode": "block-drafter",
        "generated_tokens": 500,
        "decode_elapsed_s": 2.5,
        "verify_calls": 200,
        "accepted_drafts": 300,
        "verify_time_s": 2.48,
        "draft_native_rounds": 197,
        "draft_total_rounds": 200,
        "verify_native_rounds": 197,
        "verify_total_rounds": 200,
        "decline_counters": {"block_draft_propose_compiled": 3, "block_draft_verify_compiled": 3},
        "compiled_verify_admission": {
            "block_drafter": {
                "active": True,
                "block_size": 8,
                "verify_width_counts": {"4": 140, "8": 60},
            }
        },
        "v3_smode": {
            "kv_quant_runtime_enabled": False,
            "kv_tiered_rot": {"active": False, "kv_mode": "rot_int8"},
        },
    }
    env = srv._metrics_envelope(
        stats=stats,
        prompt_tokens=40,
        completion_tokens=500,
        request_elapsed_s=2.6,
        token_times=[1.0, 3.5],
        request_started_s=0.9,
        lock_wait_time_s=0.0,
        session_id="s1",
        session_cache_hit=False,
        cache_miss_reason=None,
        session_restore_mode="cold",
        mtp_depth=2,
        generation_limits={},
        state=state,
    )
    assert env["generation_mode"] == "block-drafter"
    assert env["request_generation_mode"] == "block-drafter"
    assert env["mtp_depth"] is None
    assert env["request_effective_mtp_depth"] is None
    assert env["block_draft_width"] == 4
    assert env["verify_width_counts"] == {"4": 140, "8": 60}
    assert env["drafted_tokens"] == 140 * 3 + 60 * 7
    assert env["rejected_drafts"] == (140 * 3 + 60 * 7) - 300
    assert env["lossless"] is False
    assert env["smode_runtime"]["kv_quant_active"] == "off"
    assert env["smode_runtime"]["block_size"] == 8
    assert env["smode_runtime"]["active_block_width"] == 4
    assert env["smode_runtime"]["last_verify_width_counts"] == {"4": 140, "8": 60}

    # Companion check: Lossless + block-drafter MUST preserve lossless=True (never False!).
    state_lossless = _fake_state()
    state_lossless.compute_mode = ComputeMode.LOSSLESS
    state_lossless.precision_fields = {"precision": "quality", "lossless": True}
    state_lossless.block_drafter_active = True
    partial_lossless = srv._partial_stream_engine_fields(
        state_lossless, response_id="req-lossless-bd", request_observability={}
    )
    assert partial_lossless["compute_mode"] == "lossless"
    assert partial_lossless["generation_mode"] == "block-drafter"
    assert partial_lossless["lossless"] is True
    env_lossless = srv._metrics_envelope(
        stats=stats,
        prompt_tokens=40,
        completion_tokens=500,
        request_elapsed_s=2.6,
        token_times=[1.0, 3.5],
        request_started_s=0.9,
        lock_wait_time_s=0.0,
        session_id="s2",
        session_cache_hit=False,
        cache_miss_reason=None,
        session_restore_mode="cold",
        mtp_depth=2,
        generation_limits={},
        state=state_lossless,
    )
    assert env_lossless["generation_mode"] == "block-drafter"
    assert env_lossless["lossless"] is True
    env_lossless["request_id"] = "chatcmpl-lossless-bd-check"
    srv._record_request_metrics(state_lossless, dict(env_lossless))
    rows_after_lossless = [
        json.loads(line) for line in log_path.read_text(encoding="utf-8").strip().splitlines()
    ]
    assert rows_after_lossless[-1]["generation_mode"] == "block-drafter"
    assert rows_after_lossless[-1]["lossless"] is True
    log_path.unlink()

    env["request_id"] = "chatcmpl-smode-lossless-check"
    srv._record_request_metrics(state, dict(env))
    row = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[0])
    assert row["lossless"] is False
    assert row["power_source"] == "ac"
    assert row["battery_pct"] == 88


def test_kv_quant_active_reflects_tiered_rot_kv_session_and_qsa_off(monkeypatch):
    # Dead env var must NOT make QSA claim q8 when kv_quant_runtime_enabled=False.
    monkeypatch.setenv("MTPLX_SMODE_KV_QUANT", "q8")
    monkeypatch.delenv("MTPLX_PAGED_KV_QUANT", raising=False)
    monkeypatch.delenv("MTPLX_VLLM_METAL_PAGED_KV_QUANT", raising=False)

    qsa_session = SimpleNamespace(
        tiered_rot_kv_active=True,
        profile=SimpleNamespace(kv_quant_runtime_enabled=False, kv_mode="rot_int8"),
    )
    qsa_state = _fake_state()
    qsa_state.compute_mode = ComputeMode.SMODE_STANDARD
    qsa_state.runtime.smode_session = qsa_session
    rt_qsa = srv._build_smode_runtime_payload(
        qsa_state, resolved_mode=ComputeMode.SMODE_STANDARD
    )
    assert rt_qsa["kv_quant_active"] == "off"

    # Full-KV session above crossover: tiered_rot_kv_active=True -> "q8".
    full_kv_active = SimpleNamespace(
        tiered_rot_kv_active=True,
        profile=SimpleNamespace(kv_quant_runtime_enabled=True, kv_mode="rot_int8"),
    )
    full_state = _fake_state()
    full_state.compute_mode = ComputeMode.SMODE_STANDARD
    full_state.runtime.smode_session = full_kv_active
    rt_on = srv._build_smode_runtime_payload(
        full_state, resolved_mode=ComputeMode.SMODE_STANDARD
    )
    assert rt_on["kv_quant_active"] == "q8"

    # Full-KV session below crossover: tiered_rot_kv_active=False -> "off".
    full_kv_active.tiered_rot_kv_active = False
    rt_off = srv._build_smode_runtime_payload(
        full_state, resolved_mode=ComputeMode.SMODE_STANDARD
    )
    assert rt_off["kv_quant_active"] == "off"


def test_health_and_settings_report_block_drafter_truthfully(monkeypatch):
    monkeypatch.setenv("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES", "4,8")
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_WIDTH", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFT_ADAPTIVE_WIDTH", raising=False)

    state = _fake_state()
    state.compute_mode = ComputeMode.SMODE_STANDARD
    state.precision_fields = {"precision": "quality", "lossless": True}
    state.runtime.block_drafter = SimpleNamespace(spec=SimpleNamespace(block_size=8))
    state._last_block_draft_width_counts = {"4": 12, "8": 38}
    state._last_block_draft_active_width = 8
    client = TestClient(srv.create_app(state))

    h = client.get("/health").json()
    assert h["generation_mode"] == "block-drafter"
    assert h["lossless"] is False
    sr = h["smode_runtime"]
    assert sr["speculation_active"] == "block-drafter"
    assert sr["block_size"] == 8
    assert sr["depth_candidates"] == [4, 8]
    assert sr["active_block_width"] == 8
    assert sr["last_verify_width_counts"] == {"4": 12, "8": 38}

    s = client.get("/v1/mtplx/settings").json()
    assert s["generation_mode"] == "block-drafter"
    assert s["adaptive_depth_supported"] is False
    assert s["draft_control"] is None
    assert s["block_draft_width"] == 8
    assert s["block_draft_candidates"] == [4, 8]

    # Every returned settings GET key is classified (dashboard echo-back safety).
    classified = (
        set(srv.DASHBOARD_MUTABLE_SETTINGS_KEYS)
        | set(srv.DASHBOARD_READ_ONLY_SETTINGS_KEYS)
        | set(srv.DASHBOARD_RESTART_REQUIRED_KEYS)
    )
    assert sorted(set(s.keys()) - classified) == []

    # Echoing generation_mode="block-drafter" alongside a temperature update succeeds.
    post_echo = client.post(
        "/v1/mtplx/settings",
        json={"generation_mode": "block-drafter", "temperature": 1.0},
    )
    assert post_echo.status_code == 200, post_echo.text
    assert state.args.temperature == 1.0


def test_settings_post_minimal_patch_preserves_reasoning_effort_and_expected_value():
    state = _fake_state()
    state.args.reasoning_effort = "xhigh"
    state.args.temperature = 1.0
    state.args.top_p = 0.95
    state.args.top_k = 20
    state.args.adaptive_policy = "none"
    state.args._lane_adaptive_policy = "rounds"

    client = TestClient(srv.create_app(state))
    resp = client.post(
        "/v1/mtplx/settings",
        json={"adaptive_policy": "expected_value"},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    # Must NOT silently rewrite explicit expected_value -> rounds!
    assert state.args.adaptive_policy == "expected_value"
    assert body["applied"] == {"adaptive_policy": "expected_value"}
    # Untouched keys like reasoning_effort stay intact!
    assert state.args.reasoning_effort == "xhigh"
    assert state.args.temperature == 1.0
    assert state.args.top_p == 0.95
    assert state.args.top_k == 20


def test_prefill_routes_gdn_wide_recurrence_is_per_request_delta(tmp_path, monkeypatch):
    import mtplx.kernels.gdn_recurrence_wide as wide_mod

    counter = {"calls": 360, "checks": 10, "check_failures": 0, "fallbacks": 0, "unchecked_calls": 350}
    monkeypatch.setattr(wide_mod, "stats", lambda: dict(counter))
    monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(tmp_path / "req.jsonl"))
    monkeypatch.setattr(srv, "_STREAM_ROWS", srv._StreamRows())
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "ac", "battery_pct": 100},
    )
    state = _fake_state()
    srv._record_request_metrics(state, {"request_id": "gdn-wide-delta-r1"})
    counter["calls"] = 360  # no wide recurrence on short 40-tok turn 2
    srv._record_request_metrics(state, {"request_id": "gdn-wide-delta-r2"})
    counter["calls"] = 480  # +120 on turn 3
    srv._record_request_metrics(state, {"request_id": "gdn-wide-delta-r3"})

    rows = [json.loads(line) for line in (tmp_path / "req.jsonl").read_text().splitlines()]
    assert [r["prefill_routes"]["gdn_wide_recurrence"]["calls"] for r in rows] == [360, 0, 120]


# ---------------------------------------------------------------------------
# 4. Partial cancelled / error rows + non-blocking cached power telemetry
# ---------------------------------------------------------------------------


def test_cancelled_and_error_rows_populate_engine_fields_and_live_counters(monkeypatch):
    monkeypatch.setattr(
        srv._POWER_TELEMETRY_CACHE,
        "snapshot",
        lambda *, trigger=True: {"power_source": "battery", "battery_pct": 74},
    )
    rows: list[dict] = []
    monkeypatch.setattr(srv, "_record_request_metrics", lambda _s, r: rows.append(r) or True)

    state = _fake_state()
    state.compute_mode = ComputeMode.SMODE_STANDARD
    state.args.adaptive_policy = "expected_value"
    state.runtime.block_drafter = SimpleNamespace(spec=SimpleNamespace(block_size=8))
    state._last_block_draft_active_width = 4
    state.flight = FlightRecorder(None)
    state.flight._records["chatcmpl-cancel-1"] = SimpleNamespace(
        live_depth={
            "verify_calls": 321,
            "accepted_by_depth": [280, 140],
            "drafted_by_depth": [321, 321],
            "verify_time_s": 4.2,
            "decline_counters": {"block_draft_verify_compiled": 3},
        }
    )
    state.flight._records["chatcmpl-err-1"] = SimpleNamespace(
        live_depth={"verify_calls": 999, "verify_native_pct": 99.7}
    )

    srv._record_stream_cancellation_metric(
        state,
        response_id="chatcmpl-cancel-1",
        session_id="sess-1",
        prompt_tokens=41,
        streamed_completion_tokens=741,
        stream_started_s=time.perf_counter() - 5.0,
        reason="client_disconnected",
        request_observability={
            "request_id": "chatcmpl-cancel-1",
            "request_generation_mode": "mtp",
            "request_effective_mtp_depth": 2,
        },
        client_disconnected=True,
    )
    srv._record_stream_error_metric(
        state,
        response_id="chatcmpl-err-1",
        session_id="sess-1",
        prompt_tokens=41,
        streamed_completion_tokens=2000,
        stream_started_s=time.perf_counter() - 10.0,
        error=TimeoutError("stall"),
        request_observability={
            "request_id": "chatcmpl-err-1",
            "request_generation_mode": "mtp",
            "request_effective_mtp_depth": 2,
        },
    )
    assert len(rows) == 2
    cancel_row, err_row = rows
    for row in (cancel_row, err_row):
        assert row["compute_mode"] == "smode_std"
        assert row["generation_mode"] == "block-drafter"
        assert row["request_generation_mode"] == "block-drafter"
        assert row["mtp_depth"] is None
        assert row["request_effective_mtp_depth"] is None
        assert row["lossless"] is False
        assert row["adaptive_policy"] == "expected_value"
        assert row["power_source"] == "battery"
        assert row["battery_pct"] == 74
    assert cancel_row["verify_calls"] == 321
    assert cancel_row["accepted_drafts"] == 420
    assert cancel_row["drafted_tokens"] == 642
    assert cancel_row["decline_counters"] == {"block_draft_verify_compiled": 3}
    assert err_row["verify_calls"] == 999
    assert err_row["verify_native_pct"] == 99.7


def test_b2_composed_block_drafter_metrics_preserve_lossless_and_flag_smode(
    monkeypatch, tmp_path: Path
):
    """B2 regression test: _run_generation_steps, cancellation, and error paths
    all record lossless == True on Lossless DFlash2 and lossless == False on S-Mode DFlash2."""
    from mtplx.generation import GenerationOutput, GenerationStats

    def _run_case(mode: ComputeMode, *, expect_lossless: bool) -> None:
        state = _fake_state()
        log_path = tmp_path / f"metrics_{mode.wire_name}.jsonl"
        monkeypatch.setenv("MTPLX_REQUEST_LOG_JSONL", str(log_path))
        state.args.generation_mode = "mtp"
        state.args.depth = 3
        state.args.adaptive_policy = "expected_value"
        state.compute_mode = mode
        state.precision_fields = {"precision": "quality", "lossless": expect_lossless}
        state.block_drafter_active = True
        state.runtime.block_drafter = SimpleNamespace(spec=SimpleNamespace(block_size=8))
        state.runtime.mtp_enabled = True
        state.flight = FlightRecorder(None)
        state.begin_foreground = lambda: None
        state.end_foreground = lambda: None
        state.requests_completed = 0

        def fake_generate_mtpk(_rt, prompt_ids, **_kwargs):
            st = GenerationStats(
                mode="mtp",
                generated_tokens=8,
                elapsed_s=0.1,
                tok_s=80.0,
                prompt_eval_time_s=0.02,
                verify_calls=4,
                accepted_drafts=4,
                rejected_drafts=4,
                drafted_tokens=8,
                speculative_depth=0,
                executed_speculation_mode="block-drafter",
                draft_native_rounds=4,
                verify_native_rounds=4,
                draft_total_rounds=4,
                verify_total_rounds=4,
                compiled_verify_admission={
                    "block_drafter": {
                        "active": True,
                        "block_size": 8,
                        "verify_width_counts": {"4": 4},
                    }
                },
            )
            return GenerationOutput(
                tokens=[11, 12, 13, 14, 15, 16, 17, 18],
                text="ok",
                stats=st,
                finish_reason="stop",
            )

        monkeypatch.setattr(srv, "generate_mtpk", fake_generate_mtpk)
        monkeypatch.setattr(srv, "_auto_clear_mlx_cache_after_completed_request", lambda *_a, **_kw: None)
        monkeypatch.setattr(srv, "_mlx_allocator_public_stats", lambda: {})

        list(
            srv._run_generation_steps(
                state,
                [1, 2, 3, 4],
                max_tokens=16,
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                seed=0,
                request_observability={"request_id": f"req-run-{mode.wire_name}"},
            )
        )
        srv._record_stream_cancellation_metric(
            state,
            response_id=f"req-cancel-{mode.wire_name}",
            session_id="sess-b2",
            prompt_tokens=4,
            streamed_completion_tokens=4,
            stream_started_s=time.perf_counter() - 0.1,
            reason="client_disconnected",
            request_observability={"request_id": f"req-cancel-{mode.wire_name}"},
            client_disconnected=True,
        )
        srv._record_stream_error_metric(
            state,
            response_id=f"req-err-{mode.wire_name}",
            session_id="sess-b2",
            prompt_tokens=4,
            streamed_completion_tokens=4,
            stream_started_s=time.perf_counter() - 0.1,
            error=RuntimeError("boom"),
            request_observability={"request_id": f"req-err-{mode.wire_name}"},
        )

        rows = [
            json.loads(line)
            for line in log_path.read_text(encoding="utf-8").strip().splitlines()
        ]
        assert len(rows) == 3
        for row in rows:
            assert row["generation_mode"] == "block-drafter"
            assert "lossless" in row
            assert row["lossless"] is expect_lossless, (mode.wire_name, row.get("request_id"), row["lossless"])

    _run_case(ComputeMode.LOSSLESS, expect_lossless=True)
    _run_case(ComputeMode.SMODE_STANDARD, expect_lossless=False)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS answers here")
def test_power_source_and_charge_are_what_pmset_says_without_a_child_process(monkeypatch):
    said = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True, timeout=30).stdout
    monkeypatch.delenv("MTPLX_DISABLE_POWER_PROBE", raising=False)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: pytest.fail("a child process"))
    source, charge = srv._read_macos_power_telemetry()
    assert source == ("battery" if "'Battery Power'" in said else "ac")
    percent = re.search(r"InternalBattery.*?(\d{1,3})%", said, re.S)
    assert (charge is None) == (percent is None)
    if percent:
        assert abs(charge - int(percent.group(1))) <= 2


def test_non_blocking_power_cache():
    calls = [0]
    now = [100.0]

    def fake_reader():
        calls[0] += 1
        return ("ac", 95)

    cache = srv._PowerTelemetryCache(ttl_s=30.0, reader=fake_reader, clock=lambda: now[0])
    assert cache.refresh_sync() == {"power_source": "ac", "battery_pct": 95}
    assert calls[0] == 1
    # Within TTL: snapshot returns cached values without starting another probe.
    now[0] = 120.0
    assert cache.snapshot() == {"power_source": "ac", "battery_pct": 95}
    assert calls[0] == 1


# ---------------------------------------------------------------------------
# 5. Hot-loop _LoopFedStreamQueue.put uses O(1) thread-id comparison
# ---------------------------------------------------------------------------


def test_loop_fed_stream_queue_put_avoids_get_running_loop_on_worker_thread(monkeypatch):
    async def _run() -> None:
        loop = asyncio.get_running_loop()
        q = srv._LoopFedStreamQueue(loop, maxsize=4, backpressure_timeout_s=0.1)
        assert q._loop_thread_id == threading.get_ident()

        def forbid_get_running_loop():
            raise AssertionError("put() must not call asyncio.get_running_loop() when _loop_thread_id is known")

        monkeypatch.setattr(asyncio, "get_running_loop", forbid_get_running_loop)

        # Put from worker thread (both under capacity and full path check).
        def worker():
            q.put(("tokens", [1, 2]))
            q.put(("tokens", [3, 4]))

        t = threading.Thread(target=worker, daemon=True)
        t.start()
        t.join(timeout=2.0)
        assert await q.get(timeout=1.0) == ("tokens", [1, 2])
        assert await q.get(timeout=1.0) == ("tokens", [3, 4])
        q.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Warmup pt=2560 sealing bumps max_tokens to 16
# ---------------------------------------------------------------------------


def test_warmup_pt2560_uses_16_tokens_in_background_and_blocking(monkeypatch):
    seen: list[tuple[int, int]] = []

    def fake_run_gen(_state, prompt_ids, **kwargs):
        seen.append((len(prompt_ids), int(kwargs["max_tokens"])))
        return {"tok_s": 50.0, "completion_tokens": int(kwargs["max_tokens"])}

    state = _fake_state()
    state.runtime.tokenizer = _SimpleTokenizer()
    state.context_window = 32768
    monkeypatch.setattr(srv, "_run_generation", fake_run_gen)
    monkeypatch.setattr(srv, "_prewarm_gqa_packed_pipelines", lambda: True)
    monkeypatch.setenv("MTPLX_WARMUP_LADDER", "512,2560")

    warming = srv._BackgroundWarmup(state, {}, [1, 2, 3])
    warming._ladder_generation(512)
    warming._ladder_generation(2560)
    assert seen == [(512, 8), (2560, 16)]

    # Blocking extended warmup path (MTPLX_WARMUP_BACKGROUND=0).
    seen.clear()
    monkeypatch.delenv("MTPLX_WARMUP_EXTENDED", raising=False)
    monkeypatch.setenv("MTPLX_WARMUP_BACKGROUND", "0")
    class _DoneFuture:
        def __init__(self, val):
            self._val = val
        def result(self):
            return self._val
    monkeypatch.setattr(
        srv, "_submit_foreground_model_work", lambda _s, fn, **_kw: _DoneFuture(fn())
    )
    state.args.warmup_tokens = 16
    srv._run_startup_warmup(state)
    assert (2560, 16) in seen


# ---------------------------------------------------------------------------
# 7. Live POST /v1/mtplx/thermal/fan_mode accepts "overdrive" (4-tier)
# ---------------------------------------------------------------------------


def test_thermal_fan_mode_4tier_overdrive_transitions(monkeypatch):
    from mtplx import thermal

    state = _fake_state()
    client = TestClient(srv.create_app(state))
    events: list[str] = []

    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **_kw: events.append(f"set:{profile}") or {"ok": True},
    )
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_kw: events.append("restore:auto") or {"ok": True},
    )
    monkeypatch.setattr(thermal, "fan_summary", lambda: {"ok": True})

    # default -> overdrive
    r1 = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "overdrive"})
    assert r1.status_code == 200, r1.text
    assert r1.json()["verified"] is True
    assert r1.json()["current_mode"] == "overdrive"
    assert state.fan_mode == "overdrive"
    h1 = client.get("/health").json()
    assert h1["fan_mode"] == "overdrive"
    assert h1["fan_boost_active"] is True
    assert h1["thermal"]["max_requested"] is True

    # overdrive -> smart MUST restore auto first (just like max -> smart)
    r2 = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "smart"})
    assert r2.status_code == 200, r2.text
    assert r2.json()["verified"] is True
    assert r2.json()["current_mode"] == "smart"
    assert events[-1] == "restore:auto"

    # smart -> max -> overdrive -> default
    for target in ("max", "overdrive", "default"):
        r = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": target})
        assert r.status_code == 200, r.text
        assert r.json()["verified"] is True
        assert r.json()["current_mode"] == target
        assert state.fan_mode == target

    assert srv.parse_args(["--fan-mode", "overdrive"]).fan_mode == "overdrive"
