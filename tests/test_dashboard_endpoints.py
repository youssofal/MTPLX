"""Tests for the MTPLX dashboard HTTP surface.

These tests intentionally use the existing ``_fake_state`` helper from
``test_server_openai`` so they exercise the same FastAPI app the server
actually builds. They cover:

- The new ``/v1/mtplx/...`` endpoints (snapshot, prefill_history,
  settings, cancel, metrics/stream).
- ``/health`` additions (``machine_model``, ``unified_memory_bytes``).
- The dashboard static mount (or HTML fallback when the bundle is missing).
- Regression: ``GET /`` chat UI route is untouched.
- Regression: ``PUBLIC_MTPLX_STATS_KEYS`` keeps every previously exposed key.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import Future
from threading import Event, Thread
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.dashboard import has_static_bundle
from mtplx.benchmarks.runners.aime import AIMEProblem
from mtplx.server import openai
from mtplx.server.dashboard_state import (
    InFlightHandle,
    PrefillHistory,
    ProgressEventGate,
    TOGETHER,
    RollingMetrics,
)
from mtplx.server.openai import (
    DASHBOARD_MUTABLE_SETTINGS_KEYS,
    DASHBOARD_READ_ONLY_SETTINGS_KEYS,
    DASHBOARD_RESTART_REQUIRED_KEYS,
    DASHBOARD_SNAPSHOT_INTERVAL_DEFAULT_MS,
    DASHBOARD_SNAPSHOT_INTERVAL_IDLE_MIN_MS,
    DASHBOARD_SNAPSHOT_INTERVAL_MAX_MS,
    DASHBOARD_SNAPSHOT_INTERVAL_MIN_MS,
    PUBLIC_MTPLX_STATS_KEYS,
    _dashboard_snapshot_interval_for_activity_s,
    _dashboard_snapshot_interval_s,
    create_app,
)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from test_server_openai import _fake_state  # noqa: E402


# ---- regression: existing public surface ----------------------------------


def test_public_stats_keys_keep_previously_exposed_keys():
    """If this assertion fires, a contributor has removed a key from the
    public whitelist that downstream clients depend on. Adding keys is OK;
    removing them is a breaking change."""

    must_keep = {
        "mode",
        "generation_mode",
        "generated_tokens",
        "prompt_tokens",
        "completion_tokens",
        "elapsed_s",
        "tok_s",
        "prompt_eval_time_s",
        "prefill_tok_s",
        "ttft_s",
        "decode_elapsed_s",
        "request_elapsed_s",
        "request_tok_s",
        "decode_tok_s",
        "sliding_decode_tok_s_first_32",
        "sliding_decode_tok_s_first_64",
        "sliding_decode_tok_s_first_128",
        "sliding_decode_tok_s_first_256",
        "sliding_decode_tok_s_last_32",
        "sliding_decode_tok_s_last_64",
        "sliding_decode_tok_s_last_128",
        "sliding_decode_tok_s_last_256",
        "accepted_drafts",
        "rejected_drafts",
        "drafted_tokens",
        "verify_calls",
        "accepted_by_depth",
        "drafted_by_depth",
        "mean_accept_probability_by_depth",
        "correction_tokens",
        "bonus_tokens",
        "verify_time_s",
        "draft_time_s",
        "accept_time_s",
        "repair_time_s",
        "session_cache_hit",
        "cached_tokens",
        "new_prefill_tokens",
        "cache_miss_reason",
        "session_restore_mode",
        "session_id",
        "context_len",
        "lock_wait_time_s",
        "request_max_tokens",
        "server_max_response_tokens",
        "effective_max_tokens",
        "remaining_context_tokens",
        "server_cap_applied",
        "context_cap_applied",
        "server_elapsed_s",
        "server_tok_s",
        "server_seed",
        "server_attempts",
        "server_blank_retries",
        "server_blank_retry_suppressed",
        "mtp_depth",
        "speculative_depth",
        "peak_memory_bytes",
        "reasoning_reentries",
        "reasoning_tokens",
        "answer_tokens",
        "paged_active_array_time_s",
        "paged_kv_quant_dequant_calls",
        "paged_kv_quant_dequant_time_s",
        "paged_kv_quant_dequant_tokens",
    }
    missing = must_keep - set(PUBLIC_MTPLX_STATS_KEYS)
    assert not missing, f"public stats keys regressed; lost: {sorted(missing)}"


def test_public_stats_keys_expose_mtp_batch_execution_truth():
    assert {
        "mtp_batch_real_width",
        "mtp_batch_fixed_width",
        "mtp_batch_route_id",
        "target_verify_cycles",
        "mtp_batch_session_cache_bypass",
    } <= set(PUBLIC_MTPLX_STATS_KEYS)


def test_public_stats_keys_includes_verify_decomposition():
    new_keys = {
        "target_forward_time_s",
        "verify_forward_time_s",
        "verify_eval_time_s",
        "verify_logits_eval_time_s",
        "verify_hidden_eval_time_s",
        "verify_target_distribution_time_s",
        "verify_eval_unattributed_time_s",
        "mtp_history_policy",
        "mtp_history_window_tokens",
        "mtp_history_position_base",
        "snapshot_time_s",
        "commit_time_s",
        "capture_commit_time_s",
        "rollback_time_s",
        "graphbank",
        "repair_time_by_reject_depth_s",
        "mtp_history_materialize_every",
        "mtp_history_materialize_events",
        "clear_cache_every",
        "clear_cache_events",
        "clear_cache_time_s",
        "trunk_cache_materialize_every",
        "trunk_cache_materialize_events",
        "trunk_cache_materialize_time_s",
        "dirty_detach_components",
        "dirty_detach_mode",
        "dirty_detach_gdn_every",
        "dirty_detach_conv_every",
        "dirty_detach_attn_every",
        "dirty_detach_events",
        "dirty_detach_time_s",
        "dirty_detach_arrays",
        "dirty_detach_bytes",
        "live_output_detach_enabled",
        "live_output_detach_mode",
        "live_output_detach_events",
        "live_output_detach_time_s",
        "live_output_detach_arrays",
        "live_output_detach_bytes",
        "state_rebase_every",
        "state_rebase_events",
        "state_rebase_time_s",
        "state_root_eval_enabled",
        "state_root_eval_include_mtp",
        "state_root_eval_events",
        "state_root_eval_time_s",
        "state_root_eval_arrays",
        "capture_commit_detach_components",
        "capture_commit_detach_mode",
        "capture_commit_detach_gdn_every",
        "capture_commit_detach_conv_every",
        "capture_commit_detach_events",
        "capture_commit_detach_time_s",
        "capture_commit_detach_arrays",
        "capture_commit_detach_bytes",
        "trace_accounting_time_s",
        "dashboard_progress_published_events",
        "dashboard_progress_throttled_events",
        "dashboard_progress_last_completion_tokens",
        "dashboard_progress_decision_time_s",
        "dashboard_progress_registry_update_time_s",
        "dashboard_progress_rolling_update_time_s",
        "dashboard_progress_bus_publish_time_s",
    }
    missing = new_keys - set(PUBLIC_MTPLX_STATS_KEYS)
    assert not missing, f"verify-decomposition keys not whitelisted: {sorted(missing)}"


# ---- /health additions ----------------------------------------------------


def test_health_exposes_chip_machine_model_and_unified_memory_bytes():
    client = TestClient(create_app(_fake_state()))
    payload = client.get("/health").json()
    assert "chip" in payload
    assert "machine_model" in payload
    assert "unified_memory_bytes" in payload
    # On macOS dev workstations chip/machine_model are non-empty strings; on
    # CI runners these fields may be ``None`` — both shapes are acceptable.
    assert payload["chip"] is None or isinstance(payload["chip"], str)
    assert payload["machine_model"] is None or isinstance(payload["machine_model"], str)
    assert payload["unified_memory_bytes"] is None or isinstance(
        payload["unified_memory_bytes"], int
    )
    assert payload["scheduler"]["mode"] == "serial"
    assert payload["scheduler"]["preset"] == "latency"
    assert payload["scheduler"]["config"]["max_active_requests"] == 1
    assert payload["scheduler"]["config"]["decode_batch_max"] == 1
    assert payload["scheduler"]["config"]["batch_wait_ms"] == 0.0
    assert payload["scheduler"]["scheduler_policy"] == "solo_mtp_oracle"
    assert payload["scheduler"]["path_a"]["solo_mtp_protected"] is True


def test_health_counts_dashboard_in_flight_requests():
    state = _fake_state()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id="chatcmpl-active",
            cancel_event=Event(),
            started_s=time.time(),
            session_id="session-active",
            model="mtplx-test-model",
            prompt_preview="still working",
            prompt_tokens=12,
        )
    )
    client = TestClient(create_app(state))

    payload = client.get("/health").json()

    assert payload["foreground_active"] == 0
    assert payload["dashboard_active_requests"] == 1
    assert payload["active_requests"] == 1


# ---- /v1/mtplx/snapshot ---------------------------------------------------


def test_dashboard_snapshot_returns_expected_shape():
    client = TestClient(create_app(_fake_state()))
    payload = client.get("/v1/mtplx/snapshot").json()
    for required in (
        "ts",
        "model_id",
        "profile",
        "context_window",
        "active_requests",
        "in_flight",
        "latest",
        "recent",
        "rolling",
        "lifetime",
        "sessions",
        "session_bank",
        "mem",
        "settings",
        "scheduler",
        "machine",
        "uptime_s",
    ):
        assert required in payload, f"missing snapshot key: {required}"
    assert payload["model_id"] == "mtplx-test-model"
    assert payload["context_window"] == 4096
    assert payload["active_requests"] == 0
    assert isinstance(payload["in_flight"], list)
    assert isinstance(payload["rolling"], dict)
    assert payload["lifetime"]["requests_total"] == 0
    assert set(payload["settings"].keys()) >= set(DASHBOARD_MUTABLE_SETTINGS_KEYS)
    assert "chip" in payload["machine"]
    assert payload["scheduler"]["active_lane"] == "solo_mtp"
    assert payload["scheduler"]["path"] == "path_a"
    assert payload["scheduler"]["scheduler_policy"] == "solo_mtp_oracle"


# ---- /v1/mtplx/benchmarks/aime/start --------------------------------------


def test_aime_start_question_limit_uses_bounded_problem_slice(monkeypatch):
    from mtplx.benchmarks.runners import aime as aime_runner

    problems = [
        AIMEProblem(
            id=f"2026-I-{i}",
            set="AIME I",
            year=2026,
            index=i,
            problem=f"Q{i}",
            answer=i,
            source="test",
        )
        for i in range(1, 6)
    ]
    captured: dict[str, object] = {}

    monkeypatch.setattr(aime_runner, "load_dataset", lambda: problems)

    async def fake_start_run(*, year, problems=None, **kwargs):
        captured["year"] = year
        captured["problems"] = problems
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            run_id="aime-2026-quick-test",
            total=len(problems or []),
            model_id="mtplx-test-model",
            year=year,
            state=SimpleNamespace(value="running"),
            snapshot=lambda: {"started_at": "2026-06-06T10:15:00Z"},
        )

    monkeypatch.setattr(aime_runner, "start_run", fake_start_run)

    client = TestClient(create_app(_fake_state()))
    response = client.post(
        "/v1/mtplx/benchmarks/aime/start",
        json={"year": 2026, "question_limit": 3},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["total"] == 3
    assert captured["year"] == 2026
    assert [p.id for p in captured["problems"]] == [
        "2026-I-1",
        "2026-I-2",
        "2026-I-3",
    ]


def test_aime_start_rejects_invalid_question_limit():
    client = TestClient(create_app(_fake_state()))
    response = client.post(
        "/v1/mtplx/benchmarks/aime/start",
        json={"year": 2026, "question_limit": 0},
    )

    assert response.status_code == 400
    assert "question_limit must be between 1 and 30" in response.text


# ---- /v1/mtplx/prefill_history --------------------------------------------


def test_prefill_history_returns_capacity_and_history():
    state = _fake_state()
    state.dashboard.prefill_history.append(
        {"t": time.time(), "prefill_tok_s": 800.0, "ttft_s": 0.1}
    )
    client = TestClient(create_app(state))
    payload = client.get("/v1/mtplx/prefill_history").json()
    assert payload["capacity"] == state.dashboard.prefill_history.capacity()
    assert len(payload["history"]) == 1
    assert payload["history"][0]["prefill_tok_s"] == 800.0


# ---- /v1/mtplx/settings (mutate + restart-required guard) -----------------


def test_settings_post_mutates_mutable_keys():
    state = _fake_state()
    client = TestClient(create_app(state))
    response = client.post(
        "/v1/mtplx/settings",
        json={
            "generation_mode": "ar",
            "depth": 2,
            "temperature": 0.5,
            "top_k": 40,
            "prefill_chunk_tokens": 4096,
        },
    )
    assert response.status_code == 200
    body = response.json()
    # v0.3.7 release wraps the settings endpoint with reasoning metadata;
    # the dashboard-applied keys land under `applied`.
    assert body.get("applied") == {
        "generation_mode": "ar",
        "depth": 2,
        "temperature": 0.5,
        "top_k": 40,
        "prefill_chunk_tokens": 4096,
    }
    assert state.args.generation_mode == "ar"
    assert state.args.depth == 2
    assert state.args.temperature == 0.5
    assert state.args.top_k == 40
    assert state.args.prefill_chunk_tokens == 4096
    assert body["prefill_chunk_tokens"] == 4096
    assert body["generation_mode"] == "ar"


def test_settings_get_reports_an_unpinned_prefill_chunk_as_none(monkeypatch):
    # The served default is not a pin: echoing it back from the app pinned
    # 2,048 on every Flash-Next launch and skipped the family's wide chunk.
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE_DENSE", raising=False)
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_SIZE", raising=False)
    monkeypatch.setenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", "4096")
    state = _fake_state()
    state.args.prefill_chunk_tokens = None
    body = TestClient(create_app(state)).get("/v1/mtplx/settings").json()
    assert body["prefill_chunk_tokens"] is None
    assert body["prefill_chunk_tokens_default"] == 4096


def test_settings_post_zero_or_auto_unpins_the_prefill_chunk(monkeypatch):
    monkeypatch.delenv("MTPLX_QWEN4_PREFILL_WIDE_CHUNK", raising=False)
    for unpin in (0, "auto"):
        state = _fake_state()
        client = TestClient(create_app(state))
        assert client.post(
            "/v1/mtplx/settings", json={"prefill_chunk_tokens": 2048}
        ).status_code == 200
        assert state.args.prefill_chunk_tokens == 2048
        response = client.post(
            "/v1/mtplx/settings", json={"prefill_chunk_tokens": unpin}
        )
        assert response.status_code == 200
        assert state.args.prefill_chunk_tokens is None
        body = response.json()
        assert body["prefill_chunk_tokens"] is None
        assert body["prefill_chunk_tokens_default"] == 2048


def test_settings_post_rejects_restart_required_keys():
    client = TestClient(create_app(_fake_state()))
    response = client.post("/v1/mtplx/settings", json={"profile": "safe"})
    # Structured HTTPException details ride as error.detail and the
    # human message is the detail's own message (QA-105) — clients no
    # longer parse a repr out of error.message.
    assert response.status_code == 400
    error = response.json()["error"]
    assert "profile" in error["message"]
    assert error["detail"]["error"] == "restart_required"
    assert "profile" in error["detail"]["keys"]


def test_settings_post_rejects_unknown_keys():
    client = TestClient(create_app(_fake_state()))
    response = client.post("/v1/mtplx/settings", json={"banana": 7})
    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert "unknown_settings" in message
    assert "banana" in message


def test_settings_restart_keys_cover_protected_runtime_surface():
    # Sanity check the explicit policy; future contributors should think
    # twice before broadening the mutable surface.
    for protected in ("profile", "model", "host", "port", "load_mtp", "verify_core"):
        assert protected in DASHBOARD_RESTART_REQUIRED_KEYS
    assert "prefill_chunk_tokens" in DASHBOARD_MUTABLE_SETTINGS_KEYS
    assert "prefill_chunk_tokens" not in DASHBOARD_RESTART_REQUIRED_KEYS
    assert "generation_mode" in DASHBOARD_MUTABLE_SETTINGS_KEYS
    assert "generation_mode" not in DASHBOARD_RESTART_REQUIRED_KEYS


def test_settings_get_payload_keys_are_all_classified():
    """Every key the settings GET returns must be classified as mutable,
    read-only, or restart-required.

    The dashboard Settings page diffs its draft against the GET payload and
    POSTs the diff back. Object-valued keys always differ by reference after
    a store refresh, so ANY unclassified GET key eventually rides a POST and
    the all-or-nothing unknown_settings 400 silently kills the whole write
    (the 2026-07-02 presence-penalty-persistence flag). This test pins the
    contract so a new GET field cannot reintroduce the bug.
    """
    client = TestClient(create_app(_fake_state()))
    payload = client.get("/v1/mtplx/settings").json()
    classified = (
        set(DASHBOARD_MUTABLE_SETTINGS_KEYS)
        | set(DASHBOARD_READ_ONLY_SETTINGS_KEYS)
        | set(DASHBOARD_RESTART_REQUIRED_KEYS)
    )
    unclassified = sorted(set(payload.keys()) - classified)
    assert unclassified == [], (
        f"settings GET returns unclassified keys {unclassified}; add them to "
        "one of the DASHBOARD_*_SETTINGS_KEYS tuples (read-only for "
        "informational echo-back keys) or the dashboard settings POST 400s"
    )


def test_settings_post_tolerates_dashboard_echo_back_diff():
    """The dashboard-shaped write: one changed primitive + every
    object/array-valued GET key echoed back unchanged (reference-diff
    artifact). Must apply the primitive and drop the echoes — this is the
    exact payload that used to 400 and made presence_penalty (and every
    other dashboard settings write) silently non-persistent.
    """
    state = _fake_state()
    client = TestClient(create_app(state))
    snapshot = client.get("/v1/mtplx/settings").json()
    echo = {
        key: value
        for key, value in snapshot.items()
        if isinstance(value, (dict, list))
    }
    assert echo, "expected object/array-valued keys in the settings GET"
    response = client.post(
        "/v1/mtplx/settings", json={**echo, "presence_penalty": 0.5}
    )
    assert response.status_code == 200, response.text
    assert response.json().get("applied") == {"presence_penalty": 0.5}
    # presence/frequency penalties apply as server-side request DEFAULTS
    # (default_-prefixed on args), mirroring the completion-request override.
    assert state.args.default_presence_penalty == 0.5


def test_settings_post_rejects_invalid_depth_prefill_chunk_and_generation_mode():
    client = TestClient(create_app(_fake_state()))

    impossible_model_depth = client.post("/v1/mtplx/settings", json={"depth": 4})
    assert impossible_model_depth.status_code == 400
    assert "depth must be between 1 and 3 for the loaded model" in (
        impossible_model_depth.json()["error"]["message"]
    )

    bad_depth = client.post("/v1/mtplx/settings", json={"depth": 9})
    assert bad_depth.status_code == 400
    assert "depth must be between 1 and 8" in bad_depth.json()["error"]["message"]

    bad_prefill = client.post(
        "/v1/mtplx/settings", json={"prefill_chunk_tokens": 64}
    )
    assert bad_prefill.status_code == 400
    assert "prefill_chunk_tokens must be between 128 and 32768" in bad_prefill.json()[
        "error"
    ]["message"]

    bad_generation_mode = client.post(
        "/v1/mtplx/settings", json={"generation_mode": "off"}
    )
    assert bad_generation_mode.status_code == 400
    assert "generation_mode must be 'mtp' or 'ar'" in bad_generation_mode.json()[
        "error"
    ]["message"]


def test_settings_post_rejects_mtp_mode_when_runtime_has_no_mtp():
    state = _fake_state()
    state.runtime.mtp_enabled = False
    client = TestClient(create_app(state))

    ar_response = client.post("/v1/mtplx/settings", json={"generation_mode": "ar"})
    assert ar_response.status_code == 200
    assert state.args.generation_mode == "ar"

    mtp_response = client.post("/v1/mtplx/settings", json={"generation_mode": "mtp"})
    assert mtp_response.status_code == 400
    assert "requires a runtime loaded with MTP" in mtp_response.json()["error"][
        "message"
    ]


# ---- /v1/mtplx/cancel/{id} ------------------------------------------------


def test_cancel_endpoint_flips_handle_event():
    state = _fake_state()
    ev = Event()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id="r1",
            cancel_event=ev,
            started_s=time.time(),
            model="m",
            prompt_preview="hi",
            prompt_tokens=2,
        )
    )
    client = TestClient(create_app(state))
    response = client.post("/v1/mtplx/cancel/r1")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["cancelled"] is True
    assert ev.is_set()


def test_cancel_endpoint_returns_ok_false_for_unknown_request():
    client = TestClient(create_app(_fake_state()))
    response = client.post("/v1/mtplx/cancel/does-not-exist")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is False
    assert body["cancelled"] is False


# ---- /v1/mtplx/app/capabilities ------------------------------------------


def test_app_capabilities_returns_stable_native_backend_contract():
    client = TestClient(create_app(_fake_state()))
    response = client.get("/v1/mtplx/app/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert body["api_version"] == 1
    assert body["endpoints"]["snapshot"] == "/v1/mtplx/snapshot"
    assert body["endpoints"]["metrics_stream"] == "/v1/mtplx/metrics/stream"
    assert body["endpoints"]["settings"] == "/v1/mtplx/settings"
    assert body["endpoints"]["cancel"] == "/v1/mtplx/cancel/{request_id}"
    assert body["mutable_settings"] == list(DASHBOARD_MUTABLE_SETTINGS_KEYS)
    assert body["restart_required_settings"] == list(DASHBOARD_RESTART_REQUIRED_KEYS)
    assert body["features"]["sse_metrics"] is True
    assert body["features"]["request_cancel"] is True
    assert body["features"]["cache_clear"] is True
    assert body["features"]["ssd_session_cache"] is True
    assert body["features"]["ssd_cache_archive"] is True
    assert body["features"]["session_clear"] is True
    assert body["features"]["prefill_history"] is True
    assert body["features"]["thermal_polling"] is True
    assert body["features"]["scheduler_telemetry"] is True
    assert body["features"]["cooperative_scheduler_core"] is True
    assert body["features"]["ar_batching_live"] is True
    assert body["features"]["concurrent_mtp_ar_fallback"] is True
    assert body["features"]["mtp_cohorts_default_enabled"] is False
    assert body["scheduler"]["modes"] == [
        "serial",
        "cooperative",
        "ar_batch",
        "mtp_batch",
        "mtp_cohort_experimental",
    ]
    assert body["scheduler"]["default_ux"] == "coding_agents"
    assert body["scheduler"]["default_policy"] == "solo_mtp_oracle"
    assert body["snapshot_interval"]["default_ms"] == DASHBOARD_SNAPSHOT_INTERVAL_DEFAULT_MS
    assert body["snapshot_interval"]["min_ms"] == DASHBOARD_SNAPSHOT_INTERVAL_MIN_MS
    assert body["snapshot_interval"]["max_ms"] == DASHBOARD_SNAPSHOT_INTERVAL_MAX_MS
    assert body["snapshot_interval"]["idle_min_ms"] == DASHBOARD_SNAPSHOT_INTERVAL_IDLE_MIN_MS
    assert body["snapshot_interval"]["native_default_ms"] == 500
    assert body["snapshot_interval"]["performance_lock_ms"] == 1000


# ---- /v1/mtplx/metrics/stream --------------------------------------------


def test_metrics_stream_route_is_registered_and_streams():
    """The SSE endpoint is registered on the FastAPI app with the right
    media type. We deliberately do *not* iterate the body here because
    the SSE handler is an infinite loop and TestClient's sync
    ``stream(...)`` does not propagate disconnect into the coroutine
    fast enough to make per-iteration assertions reliable. Behavior of
    the underlying helpers (snapshot shape, bus deliveries) is covered
    by direct unit tests below."""

    app = create_app(_fake_state())
    routes = [(getattr(r, "path", None), getattr(r, "name", None)) for r in app.routes]
    assert ("/v1/mtplx/metrics/stream", "mtplx_metrics_stream") in routes


def test_metrics_stream_respects_api_key_auth_before_streaming():
    client = TestClient(create_app(_fake_state(api_key="test-key")))

    missing = client.get("/v1/mtplx/metrics/stream?snapshot_interval_ms=500")
    assert missing.status_code == 401
    assert missing.json()["error"]["type"] == "authentication_error"

    wrong = client.get(
        "/v1/mtplx/metrics/stream?snapshot_interval_ms=500",
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert wrong.status_code == 401
    assert wrong.json()["error"]["type"] == "authentication_error"


def test_metrics_stream_accepts_bounded_snapshot_interval():
    assert _dashboard_snapshot_interval_s(None) == 0.2
    assert _dashboard_snapshot_interval_s(500) == 0.5
    assert _dashboard_snapshot_interval_s(1000) == 1.0
    assert _dashboard_snapshot_interval_s(1) == 0.1
    assert _dashboard_snapshot_interval_s(999_999) == 5.0


def test_metrics_stream_relaxes_full_snapshots_only_while_idle():
    assert _dashboard_snapshot_interval_for_activity_s(0.1, active_requests=1) == 0.1
    assert _dashboard_snapshot_interval_for_activity_s(0.1, active_requests=0) == 1.0
    assert _dashboard_snapshot_interval_for_activity_s(2.0, active_requests=0) == 2.0


def test_metrics_bus_round_trips_completed_event():
    """Direct asyncio-level coverage of the bus + subscriber contract."""

    import asyncio

    state = _fake_state()
    bus = state.dashboard.bus

    async def scenario():
        bus.attach_loop(asyncio.get_running_loop())
        queue = bus.subscribe()
        try:
            assert bus.subscriber_count() == 1

            def publish_from_thread() -> None:
                # Mimics the generation-thread publish path used by
                # `_dashboard_record_completion`.
                bus.publish({"kind": "completed", "envelope": {"decode_tok_s": 42.0}})

            Thread(target=publish_from_thread, daemon=True).start()
            event = await asyncio.wait_for(queue.get(), timeout=2.0)
            assert event["kind"] == "completed"
            assert event["envelope"]["decode_tok_s"] == 42.0
        finally:
            bus.unsubscribe(queue)
            assert bus.subscriber_count() == 0

    asyncio.run(scenario())


# ---- Static mount --------------------------------------------------------


def test_dashboard_static_mount_responds_with_html():
    client = TestClient(create_app(_fake_state()))
    response = client.get("/dashboard/")
    assert response.status_code in (200, 307, 308)
    if response.status_code in (307, 308):
        # Follow the redirect to the index path.
        response = client.get(response.headers["location"])
        assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    text = response.text.lower()
    if has_static_bundle():
        assert "<div id=\"root\"" in response.text or "mtplx" in text
    else:
        assert "dashboard" in text
        assert "bun" in text or "bundle is missing" in text


# ---- Existing public surface untouched -----------------------------------


def test_dashboard_home_and_chat_are_separate():
    client = TestClient(create_app(_fake_state()))
    root = client.get("/")
    assert root.status_code == 200
    assert "MTPLX" in root.text
    assert 'id="messages"' not in root.text
    assert 'id="messages"' in client.get("/chat").text


def test_metrics_endpoint_unchanged_shape():
    client = TestClient(create_app(_fake_state()))
    payload = client.get("/metrics").json()
    assert "latest" in payload
    assert "recent" in payload


# ---- Helper-function unit coverage ---------------------------------------


def test_dashboard_record_completion_records_lifetime_and_rolling():
    state = _fake_state()
    envelope = {
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "cached_tokens": 10,
        "decode_tok_s": 55.0,
        "session_id": "sess-x",
        "new_prefill_tokens": 90,
        "prompt_eval_time_s": 0.1,
        "prefill_tok_s": 900.0,
        "ttft_s": 0.12,
        "context_len": 150,
    }
    openai._dashboard_record_completion(state, envelope=envelope, stats={})
    lifetime = state.dashboard.lifetime.snapshot()
    assert lifetime["requests_total"] == 1
    assert lifetime["prompt_tokens_total"] == 100
    assert lifetime["completion_tokens_total"] == 50
    rolling = state.dashboard.rolling.snapshot()
    assert rolling["count"] == 1
    assert rolling["sticky_all_time_max"] == 55.0
    assert state.dashboard.prefill_history.snapshot()[-1]["prefill_tok_s"] == 900.0


def test_first_token_from_prefill_does_not_set_a_decode_record() -> None:
    state = _fake_state()
    queue = state.dashboard.bus.subscribe()
    # A one-token request used to report 1 / 0.001183 = 845.31 tok/s.
    stats = {
        "executed_speculation_mode": "block-drafter",
        "generated_tokens": 1,
        "prompt_eval_time_s": 0.075212,
        "decode_elapsed_s": 0.001183,
        "verify_calls": 0,
    }
    envelope = openai._metrics_envelope(
        stats=stats, prompt_tokens=41, completion_tokens=1,
        request_elapsed_s=0.565876, token_times=[0.459042], request_started_s=0.0,
        lock_wait_time_s=0.0, session_id="probe", session_cache_hit=False,
        cache_miss_reason="new_session", session_restore_mode="cold",
        mtp_depth=0, generation_limits={},
    )
    openai._dashboard_record_completion(state, envelope=envelope, stats=stats)

    assert envelope["decode_tok_s"] is None
    assert envelope["display_decode_tok_s"] is None
    assert envelope["request_tok_s"] == pytest.approx(1.76717, abs=0.00001)
    assert envelope["ttft_s"] == 0.459042
    assert state.dashboard.lifetime.snapshot()["completion_tokens_total"] == 1
    assert state.dashboard.prefill_history.snapshot()[-1]["new_prefill_tokens"] == 41
    assert queue.get_nowait()["kind"] == "completed"
    assert queue.empty()
    assert state.dashboard.rolling.snapshot()["count"] == 0

    openai._dashboard_record_completion(
        state, envelope={"completion_tokens": 101, "decode_tok_s": 100.0}, stats={}
    )
    rolling = state.dashboard.rolling.snapshot()
    assert rolling["count"] == 1
    assert rolling["mean"] == rolling["sticky_all_time_max"] == 100.0
    assert queue.get_nowait()["kind"] == "completed"
    assert queue.get_nowait()["kind"] == "new_max_tps"


@pytest.mark.parametrize("tokens,rate", [(1, 845.3), (12, float("inf")), (12, float("nan")), (12, True)])
def test_dashboard_rejects_invalid_rates_from_legacy_receipts(tokens: int, rate: float) -> None:
    state = _fake_state()
    openai._dashboard_record_completion(
        state,
        envelope={"completion_tokens": tokens, "decode_tok_s": rate, "display_decode_tok_s": rate},
        stats={},
    )
    assert state.dashboard.rolling.snapshot()["count"] == 0
    assert state.dashboard.lifetime.snapshot()["requests_total"] == 1


def test_dashboard_record_completion_prefers_raw_decode_for_records():
    state = _fake_state()

    openai._dashboard_record_completion(
        state,
        envelope={
            "prompt_tokens": 16,
            "completion_tokens": 318,
            "decode_tok_s": 53.5,
            "display_decode_tok_s": 52.2,
            "session_id": "sess-chat",
        },
        stats={},
    )

    rolling = state.dashboard.rolling.snapshot()
    assert rolling["max"] == 53.5
    assert rolling["sticky_all_time_max"] == 53.5


def test_dashboard_progress_does_not_set_sticky_speed_record():
    state = _fake_state()
    queue = state.dashboard.bus.subscribe()

    openai._dashboard_publish_progress(
        state,
        request_id="chatcmpl-live",
        payload={
            "decode_tok_s": 85.8,
            "display_decode_tok_s": 64.7,
            "completion_tokens": 12,
            "session_id": "sess-live",
        },
    )

    rolling = state.dashboard.rolling.snapshot()
    assert rolling["sticky_all_time_max"] == 0.0
    assert rolling["live_history"][-1]["tok_s"] == 85.8
    assert queue.get_nowait()["kind"] == "progress"
    assert queue.empty()


def _agents_at_work(state, names):
    """Register requests that write, each feeding the dashboard as the server does."""
    for name in names:
        state.dashboard.in_flight.register(
            InFlightHandle(request_id=name, cancel_event=Event(), started_s=time.time(), session_id=f"s-{name}")
        )
    return {name: openai._DashboardDecodeProgress(state, name) for name in names}


def test_with_several_agents_the_dial_shows_what_they_write_together(monkeypatch):
    """25 Dec: five agents wrote 158 tokens a second and the dial, the chart and the menu bar showed 30."""
    state = _fake_state()
    frames = []
    monkeypatch.setattr(state.dashboard.bus, "publish", frames.append)
    monkeypatch.setattr(state.dashboard.progress_events, "should_publish", lambda *_a, **_kw: True)
    agents = _agents_at_work(state, "abcde")
    # Ten rounds a second, three tokens a round for each, for eight seconds. "a" then writes on alone.
    for tenth in range(80):
        for name, progress in agents.items():
            progress.on_tokens(3, 1000.0 + tenth / 10, session_id=f"s-{name}")
    live = [frame["progress"] for frame in frames[-5:]]
    assert {frame["request_id"] for frame in live} == set("abcde")
    for frame in live:
        assert frame["phase_tok_s"] == pytest.approx(30.0, abs=0.7)
        assert frame["together_tok_s"] == pytest.approx(150.0, abs=3.0)

    for name in "bcde":
        openai._dashboard_record_completion(
            state, envelope={"request_id": name, "completion_tokens": 240, "decode_tok_s": 30.0}, stats={}
        )
    rolling = state.dashboard.rolling.snapshot()
    assert [point["tok_s"] for point in rolling["history"]] == [pytest.approx(150.0, abs=3.0)] * 4
    assert rolling["mean"] == pytest.approx(150.0, abs=3.0)
    assert rolling["sticky_all_time_max"] == pytest.approx(150.0, abs=3.0)
    # The live chart has one line for all of them: 350 frames within 0.75 s are one point.
    assert [point["session_id"] for point in rolling["live_history"]].count("together") == 1

    # Alone again, the dial shows the one that writes: nothing of the others is left in its frame.
    for tenth in range(80, 120):
        agents["a"].on_tokens(9, 1000.0 + tenth / 10, session_id="s-a")
    assert frames[-1]["progress"]["together_tok_s"] is None
    assert frames[-1]["progress"]["phase_tok_s"] > 70.0


def test_agents_waiting_for_a_long_prompt_are_not_writing(monkeypatch):
    """A prompt read in one piece holds the others up. The app must not go on showing the speed they had."""
    state = _fake_state()
    frames = []
    clock = [3000.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(state.dashboard.bus, "publish", frames.append)
    monkeypatch.setattr(state.dashboard.progress_events, "should_publish", lambda *_a, **_kw: True)
    agents = _agents_at_work(state, ["one", "two"])

    def write(seconds):
        for _ in range(10 * seconds):
            clock[0] += 0.1
            for progress in agents.values():
                progress.on_tokens(5, clock[0], session_id=None)
        return frames[-1]["progress"]["together_tok_s"], writing()

    def writing():
        return [row["writing"] for row in state.dashboard.in_flight.snapshot()]

    assert writing() == [False, False]
    assert write(6) == (pytest.approx(100.0, abs=2.0), [True, True])
    clock[0] += 10.0
    assert writing() == [False, False]
    # Two of the last five seconds were written, not two of the last twelve.
    assert write(2) == (pytest.approx(40.0, abs=2.0), [True, True])
    assert write(4) == (pytest.approx(100.0, abs=2.0), [True, True])


def test_a_finished_turn_says_what_was_written_beside_it():
    """The app holds this figure when everybody is done. A turn written alone has only its own speed."""
    state = _fake_state()
    alone = _agents_at_work(state, ["alone"])["alone"]
    for tenth in range(30):
        alone.on_tokens(9, 2000.0 + tenth / 10, session_id="s")
    row = {"request_id": "alone", "completion_tokens": 270, "decode_tok_s": 90.0}
    openai._record_request_metrics(state, row)
    openai._dashboard_record_completion(state, envelope=dict(row), stats={})
    assert "together_tok_s" not in state.last_metrics[-1]
    assert state.dashboard.rolling.snapshot()["history"][-1]["tok_s"] == 90.0

    # An hour later. The silence is nobody's speed, and three words get the speed around them, not a guess from 0.1 s.
    agents = _agents_at_work(state, ["long", "short"])
    for tenth in range(40):
        agents["long"].on_tokens(3, 5600.0 + tenth / 10, session_id="s")
        if tenth >= 38:
            agents["short"].on_tokens(3, 5600.0 + tenth / 10, session_id="s")
    openai._record_request_metrics(state, {"request_id": "short", "completion_tokens": 6, "decode_tok_s": 30.0})
    assert state.last_metrics[-1]["together_tok_s"] == pytest.approx(31.0, abs=0.6)
    # Three words beside it do not make "long" one of several.
    openai._record_request_metrics(state, {"request_id": "long", "completion_tokens": 120, "decode_tok_s": 30.0})
    assert "together_tok_s" not in state.last_metrics[-1]


def test_the_words_a_stopped_client_never_read_are_nobodys_speed():
    """Two agents write 100 tokens a second. A third answer ends whose client had stopped reading: its last 3,000
    tokens stood in the dial as one instant, 700 tokens a second, and as the record until the next start."""
    state = _fake_state()
    in_flight = state.dashboard.in_flight
    agents = _agents_at_work(state, ["one", "two", "asleep"])
    in_flight.began("one", 10.0)
    for tenth in range(80):
        for name, progress in agents.items():
            if name != "asleep" or tenth < 20:
                progress.on_tokens(5, 7000.0 + tenth / 10, session_id=None)
        if tenth == 60:
            in_flight.deregister("asleep", 3_100)
    assert in_flight.together_tok_s("one") == pytest.approx(100.0, abs=2.0)
    assert in_flight.turn_together_tokens("one") == 2 * 80 * 5 + 3_100  # they cost energy all the same


def test_the_energy_of_a_token_counts_every_joule_once(monkeypatch):
    """26 Dec: the System page said 4.346 joules a token after five agents; the chip's counter said 0.25."""
    state = _fake_state()
    chip = {"energy_source": "ioreport", "energy_basis": "clpc_package", "energy_joules": 1000.0, "gpu_energy_joules": 0.0, "cpu_energy_joules": 0.0}
    monkeypatch.setattr(openai, "_request_energy_sample", lambda: dict(chip))
    clock, started, agents, spoken = [5000.0], {}, {}, {}

    def begin(*names):
        for name in names:
            agents.update(_agents_at_work(state, [name]))
            started[name], spoken[name] = openai._capture_request_telemetry_baseline(state, name), 0

    def work(seconds, *names, watts=60.0):
        """``names`` write 30 tokens a second each while the chip draws ``watts``."""
        for _ in range(10 * seconds):
            clock[0] += 0.1
            for key, share in (("energy_joules", 1.0), ("gpu_energy_joules", 0.6), ("cpu_energy_joules", 0.3)):
                chip[key] += share * watts / 10
            for name in names:
                spoken[name] += 3
                agents[name].on_tokens(3, clock[0], session_id=name)

    def finish(name, late=0):
        """The answer is done with ``late`` tokens still on their way to the dashboard."""
        row = {"request_id": name, "completion_tokens": spoken[name] + late, "decode_tok_s": 30.0, "runtime_receipt": {},
               **openai._request_energy_delta(started[name])}
        openai._stamp_request_energy(row)
        openai._dashboard_record_completion(state, envelope=row, stats={})
        openai._record_request_metrics(state, row)
        return state.last_metrics[-1]

    average = state.dashboard.in_flight.joules_per_token
    assert average() is None
    begin("j-alone")
    work(1)  # its prompt
    work(4, "j-alone")
    row = finish("j-alone", late=5)
    assert row["joules_per_token"] == pytest.approx(300 / 125) == average()
    work(600, watts=9.0)  # ten minutes in which nobody asks

    # Three at once. A row alone cannot say what a token cost: its joules wrote everybody's.
    begin("j-one", "j-two", "j-three")
    work(6, "j-one", "j-two", "j-three")
    row = finish("j-one")
    assert row["joules_per_token"] == row["runtime_receipt"]["joules_per_token"] == pytest.approx(360 / 540)
    assert row["gpu_joules_per_token"] == pytest.approx(0.6 * 360 / 540)
    # Right with the first of them, though two still write.
    assert average() == pytest.approx((300 + 360) / (125 + 540))

    # One reads a long prompt while two small answers come after each other: nobody writes beside another.
    openai._dashboard_record_completion(state, envelope={"request_id": "j-two", "completion_tokens": 180}, stats={})
    state.dashboard.in_flight.deregister("j-three")  # stopped
    begin("j-reader")
    for name in ("j-small", "j-next"):
        begin(name)
        work(5, name)
        finish(name)
    work(3, "j-reader")
    finish("j-reader")
    assert average() == pytest.approx((300 + 360 + 600 + 180) / (125 + 540 + 300 + 90))
    assert openai._mtplx_dashboard_snapshot(state)["lifetime"]["joules_per_token"] == average()


def test_the_record_follows_what_several_write_together(monkeypatch):
    """26 Dec: "ALL-TIME MAX 115" stood under a dial at 174 for as long as five agents wrote."""
    clock = [50.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    rolling = RollingMetrics()
    assert rolling.append(115.0, "sess-a") is True

    def write(tok_s, session_id, seconds):
        for _ in range(seconds):
            clock[0] += 1.0
            assert rolling.observe_progress(tok_s, session_id) is False  # nothing is announced meanwhile
        return rolling.snapshot()["sticky_all_time_max"]

    # One answer's burst is not a record, and neither are the first seconds of several.
    assert write(300.0, "sess-a", 20) == 115.0
    assert write(200.0, TOGETHER, 5) == 115.0
    assert write(90.0, "sess-a", 1) == 115.0
    assert write(200.0, TOGETHER, 5) == 115.0
    assert write(174.0, TOGETHER, 1) == 174.0
    assert write(160.0, TOGETHER, 3) == 174.0
    assert write(191.0, TOGETHER, 1) == 191.0
    snapshot = rolling.snapshot()
    assert (snapshot["sticky_all_time_max_session_id"], snapshot["max"]) == (None, 115.0)
    assert rolling.append(165.0, "sess-b") is False


def test_dashboard_live_history_is_bounded_and_downsampled():
    rolling = RollingMetrics()
    original_interval = rolling.LIVE_SAMPLE_MIN_INTERVAL_S
    try:
        rolling.LIVE_SAMPLE_MIN_INTERVAL_S = 0.0
        for idx in range(rolling.LIVE_HISTORY_MAX_POINTS + 75):
            rolling.observe_progress(40.0 + idx, "sess-live")
    finally:
        rolling.LIVE_SAMPLE_MIN_INTERVAL_S = original_interval

    live_history = rolling.snapshot()["live_history"]
    assert len(live_history) == rolling.LIVE_HISTORY_MAX_POINTS
    assert live_history[-1]["tok_s"] == 40.0 + rolling.LIVE_HISTORY_MAX_POINTS + 74


def test_dashboard_progress_events_are_ui_rate_limited():
    state = _fake_state()
    queue = state.dashboard.bus.subscribe()

    for token in range(1, 20):
        openai._dashboard_publish_progress(
            state,
            request_id="chatcmpl-live",
            payload={
                "decode_tok_s": 50.0,
                "completion_tokens": token,
                "session_id": "sess-live",
            },
        )

    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    assert [event["kind"] for event in events] == ["progress"]
    assert state.dashboard.in_flight.snapshot() == []


def test_dashboard_progress_publishes_early_token_milestones():
    state = _fake_state()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id="chatcmpl-live",
            cancel_event=Event(),
            started_s=time.time(),
            session_id="sess-live",
            model="mtplx-test-model",
            prompt_preview="aime",
            prompt_tokens=12,
        )
    )
    queue = state.dashboard.bus.subscribe()

    for token in (1, 7, 20, 32, 64, 80, 128, 256):
        openai._dashboard_publish_progress(
            state,
            request_id="chatcmpl-live",
            payload={
                "decode_tok_s": 50.0 + token,
                "completion_tokens": token,
                "session_id": "sess-live",
            },
        )

    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    published_tokens = [
        event["progress"]["completion_tokens"]
        for event in events
        if event["kind"] == "progress"
    ]
    assert published_tokens == [1, 32, 64, 128, 256]
    snapshot = state.dashboard.in_flight.snapshot()
    assert snapshot[0]["last_progress"]["completion_tokens"] == 256
    stats = state.dashboard.progress_events.stats_for("chatcmpl-live")
    assert stats["dashboard_progress_published_events"] == 5
    assert stats["dashboard_progress_throttled_events"] == 3


def test_dashboard_live_history_keys_stateless_requests_by_request_id():
    state = _fake_state()

    openai._dashboard_publish_progress(
        state,
        request_id="chatcmpl-stateless",
        payload={
            "decode_tok_s": 52.0,
            "completion_tokens": 12,
        },
    )

    live_history = state.dashboard.rolling.snapshot()["live_history"]
    assert live_history[-1]["session_id"] == "chatcmpl-stateless"


def test_dashboard_progress_gate_resets_per_request():
    gate = ProgressEventGate()

    assert gate.should_publish("chatcmpl-live", now=10.0)
    assert not gate.should_publish("chatcmpl-live", now=10.1)
    assert gate.should_publish("chatcmpl-live", now=10.21)

    gate.forget("chatcmpl-live")
    assert gate.should_publish("chatcmpl-live", now=10.22)


def test_dashboard_record_completion_deregisters_finished_request():
    state = _fake_state()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id="chatcmpl-finished",
            cancel_event=Event(),
            started_s=time.time(),
            session_id="sess-x",
            model="mtplx-test-model",
            prompt_preview="done",
            prompt_tokens=12,
        )
    )

    openai._dashboard_record_completion(
        state,
        envelope={
            "request_id": "chatcmpl-finished",
            "prompt_tokens": 12,
            "completion_tokens": 6,
            "decode_tok_s": 42.0,
            "session_id": "sess-x",
        },
        stats={},
    )

    assert state.dashboard.in_flight.count() == 0


def test_dashboard_prefill_chunk_exposes_live_and_cumulative_rates():
    state = _fake_state()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id="prefill-1",
            cancel_event=Event(),
            started_s=time.time(),
            session_id="sess-prefill",
        )
    )

    openai._dashboard_publish_prefill(
        state,
        request_id="prefill-1",
        session_id="sess-prefill",
        payload={
            "phase": "chunk",
            "tokens_done": 4096,
            "tokens_total": 10000,
            "elapsed_s": 16.0,
            "chunk_size": 2048,
            "chunk_elapsed_s": 4.0,
            "chunk_prefill_tok_s": 512.0,
        },
    )

    handle = state.dashboard.in_flight.get("prefill-1")
    assert handle is not None
    assert handle.prefill_state is not None
    assert handle.prefill_state["prefill_tok_s"] == 256.0
    assert handle.prefill_state["cumulative_prefill_tok_s"] == 256.0
    assert handle.prefill_state["prefill_wall_tok_s"] == 256.0
    assert handle.prefill_state["live_prefill_tok_s"] == 512.0


def test_prefill_card_summarizes_live_work_without_polling_duplicates():
    state = _fake_state()
    state.dashboard.in_flight.register(InFlightHandle(
        request_id="prefill-card", cancel_event=Event(), started_s=time.time(),
    ))
    for size, seconds in [(2048, 1.0), (4096, 3.0)]:
        openai._dashboard_publish_prefill(
            state, request_id="prefill-card", session_id="session",
            payload={"phase": "chunk", "chunk_size": size,
                     "chunk_elapsed_s": seconds, "tokens_done": 106144,
                     "cached_tokens": 100000, "elapsed_s": 15.0},
        )
    # Non-compute phases and repeated reads cannot inflate work or dilute it
    # with cache restoration, MTP history, queueing or the model's output.
    openai._dashboard_publish_prefill(
        state, request_id="prefill-card", session_id="session",
        payload={"phase": "completed", "prefill_tok_s": 400, "elapsed_s": 20.0},
    )
    first = openai._mtplx_dashboard_snapshot(state)["prefill_rates"]
    assert first == openai._mtplx_dashboard_snapshot(state)["prefill_rates"]
    assert first == {"tokens": 6144, "compute_time_s": 4.0,
                     "peak_tok_s": 2048.0, "samples": 2, "capacity": 100}


def test_prefill_chunk_window_is_bounded_and_ignores_invalid_samples():
    history = PrefillHistory(capacity=2)
    for size, seconds in [(100, 1), (200, 1), (300, 1), (1, 0), (1, float("nan"))]:
        history.record_chunk(size, seconds)
    assert history.rates() == {"tokens": 500, "compute_time_s": 2,
                              "peak_tok_s": 300, "samples": 2, "capacity": 2}


def test_dashboard_prompt_preview_truncates_long_messages():
    long_text = "abcdefghij" * 20
    request = type(
        "FakeReq",
        (),
        {
            "messages": [type("M", (), {"role": "user", "content": long_text})()],
            "prompt": None,
        },
    )()
    preview = openai._dashboard_prompt_preview(request, tokenizer=None, max_chars=40)
    assert len(preview) <= 40
    assert preview.endswith("...")
    assert preview.startswith("abc")


def test_rolling_metrics_per_session_map_is_lru_bounded():
    # Agent clients mint fresh session ids freely; the per-session max map is
    # copied whole into every dashboard snapshot, so it must stay bounded for
    # the daemon's lifetime (external review F5).
    metrics = RollingMetrics()
    for index in range(200):
        metrics.append(10.0 + index, f"session-{index}")
    snapshot = metrics.snapshot()
    per_session = snapshot["max_per_session"]
    assert len(per_session) == RollingMetrics.MAX_PER_SESSION_ENTRIES
    # Most-recent sessions survive; the oldest were evicted.
    assert "session-199" in per_session
    assert "session-0" not in per_session


def test_settings_post_toggles_adaptive_depth_policy_live():
    state = _fake_state()
    client = TestClient(create_app(state))
    supported = client.get("/v1/mtplx/settings").json()["adaptive_depth_supported"]
    off = client.post("/v1/mtplx/settings", json={"adaptive_policy": "none"})
    assert off.status_code == 200
    assert off.json()["adaptive_policy"] == "none"
    assert state.args.adaptive_policy == "none"
    on = client.post("/v1/mtplx/settings", json={"adaptive_policy": "expected_value"})
    if supported:
        assert on.status_code == 200
        assert state.args.adaptive_policy == "expected_value"
        assert on.json()["adaptive_policy"] == "expected_value"
    else:
        assert on.status_code == 400
        assert state.args.adaptive_policy == "none"
    assert client.post("/v1/mtplx/settings", json={"adaptive_policy": "always"}).status_code == 400


# ---- request-log row contract (issue #401) --------------------------------


def _request_envelope(stats: dict) -> dict:
    return openai._metrics_envelope(
        stats=stats,
        prompt_tokens=64,
        completion_tokens=32,
        request_elapsed_s=2.0,
        token_times=[],
        request_started_s=0.0,
        lock_wait_time_s=0.0,
        session_id="session-1",
        session_cache_hit=True,
        cache_miss_reason=None,
        session_restore_mode="near_prefix_clone",
        mtp_depth=3,
        generation_limits={},
    )


def test_request_envelope_carries_the_aggregate_draft_counters():
    """The dashboard's "N accepted of M drafted" line reads these two keys.

    They existed on GenerationStats and in the public stats block, but the
    dashboard envelope carried only the per-depth breakdown, so both cells
    rendered as dashes.
    """
    envelope = _request_envelope(
        {
            "verify_calls": 12,
            "accepted_drafts": 27,
            "rejected_drafts": 9,
            "drafted_tokens": 36,
            "accepted_by_depth": [12, 9, 6],
            "drafted_by_depth": [12, 12, 12],
        }
    )
    assert envelope["accepted_drafts"] == 27
    assert envelope["rejected_drafts"] == 9
    assert envelope["drafted_tokens"] == 36
    # The per-depth breakdown still has to agree with the aggregate.
    assert sum(envelope["accepted_by_depth"]) == envelope["accepted_drafts"]
    assert sum(envelope["drafted_by_depth"]) == envelope["drafted_tokens"]


def test_request_envelope_draft_counters_default_to_zero():
    envelope = _request_envelope({"verify_calls": 0})
    assert envelope["accepted_drafts"] == 0
    assert envelope["rejected_drafts"] == 0
    assert envelope["drafted_tokens"] == 0


def test_every_recorded_request_carries_a_wall_clock(monkeypatch, tmp_path):
    """The request log's `when` column needs an absolute time on every row."""
    monkeypatch.setattr(openai, "_STREAM_ROWS", openai._StreamRows())
    state = _fake_state()
    state.last_metrics = []
    before = time.time()
    openai._record_request_metrics(state, {"request_id": "r-wall-clock-stamped", "prompt_tokens": 1})
    after = time.time()

    row = state.last_metrics[-1]
    assert before <= row["completed_at_s"] <= after


def test_a_producer_supplied_wall_clock_is_kept(monkeypatch):
    monkeypatch.setattr(openai, "_STREAM_ROWS", openai._StreamRows())
    state = _fake_state()
    state.last_metrics = []
    openai._record_request_metrics(
        state, {"request_id": "r-wall-clock-kept", "completed_at_s": 1234.5}
    )
    assert state.last_metrics[-1]["completed_at_s"] == 1234.5


def test_metrics_endpoint_rows_carry_the_wall_clock_and_the_draft_totals(monkeypatch):
    """Wire contract for the request log (issue #401): the dashboard reads
    `recent` rows from GET /metrics, so the row served there, not only the
    envelope helper, has to carry `completed_at_s` and the draft totals."""
    monkeypatch.setattr(openai, "_STREAM_ROWS", openai._StreamRows())
    state = _fake_state()
    state.last_metrics = []
    before = time.time()
    openai._record_request_metrics(
        state,
        _request_envelope(
            {
                "verify_calls": 12,
                "accepted_drafts": 27,
                "rejected_drafts": 9,
                "drafted_tokens": 36,
                "accepted_by_depth": [12, 9, 6],
                "drafted_by_depth": [12, 12, 12],
            }
        ),
    )
    after = time.time()

    payload = TestClient(create_app(state)).get("/metrics").json()
    row = payload["recent"][-1]
    assert before <= row["completed_at_s"] <= after
    assert row["accepted_drafts"] == 27
    assert row["drafted_tokens"] == 36
    assert payload["latest"]["completed_at_s"] == row["completed_at_s"]


# ---- strict JSON on the SSE stream (found while checking issue #481) -------


def test_json_safe_turns_non_finite_floats_into_null():
    """JSON has no inf or nan. FastAPI's encoder already turns them into
    null on the routes; `_json_safe` feeds the SSE stream and the request
    log, which serialize with json.dumps directly, so it has to do the same
    or a browser's JSON.parse rejects the whole event."""
    assert openai._json_safe(float("inf")) is None
    assert openai._json_safe(float("-inf")) is None
    assert openai._json_safe(float("nan")) is None
    assert openai._json_safe(1.5) == 1.5
    assert openai._json_safe(0) == 0
    assert openai._json_safe(True) is True
    assert openai._json_safe({"a": [float("inf"), 2.0]}) == {"a": [None, 2.0]}


def test_dashboard_stream_snapshot_is_strict_json_with_the_idle_sweep_off(monkeypatch):
    """MTPLX_SESSION_BANK_IDLE_TTL_S=0 (issue #481, "keep entries until
    memory needs them") makes the bank's idle_ttl_s infinite. /health already
    rendered that as null; the dashboard stream serialized the same snapshot
    with a bare `Infinity` token, which JSON.parse in the browser rejects, so
    every snapshot event on the live dashboard was unparseable."""
    monkeypatch.setenv("MTPLX_SESSION_BANK_IDLE_TTL_S", "0")
    state = _fake_state()
    state.sessions = openai.EngineSessionManager()
    assert state.sessions.bank.idle_ttl_s == float("inf")

    snapshot = openai._mtplx_dashboard_snapshot(state)
    # Exactly what the SSE handler writes after "data: "; allow_nan=False is
    # the strict-JSON check a browser applies.
    wire = json.dumps(openai._json_safe(snapshot), allow_nan=False)
    assert json.loads(wire)["session_bank"]["idle_ttl_s"] is None


# ---- V3 prefill_callback contract (#753 / PR #754) ------------------------


def _assert_swift_prefill_state_contract(payload: dict) -> None:
    """Strict mirror of MTPLXApp's Swift `PrefillState` Codable schema."""
    import math

    # Required non-optional properties in DashboardModels.swift:450-453.
    assert isinstance(payload.get("phase"), str) and payload["phase"]
    assert isinstance(payload.get("tokens_total"), int) and not isinstance(
        payload.get("tokens_total"), bool
    )
    int_fields = (
        "tokens_done",
        "cached_tokens",
        "new_prefill_tokens",
        "chunk_size",
        "ssd_cached_tokens",
        "ssd_suffix_tokens",
    )
    float_fields = (
        "elapsed_s",
        "prompt_eval_time_s",
        "prefill_tok_s",
        "prefill_compute_tok_s",
        "prefill_wall_tok_s",
        "cumulative_prefill_tok_s",
        "live_prefill_tok_s",
        "chunk_elapsed_s",
        "chunk_prefill_tok_s",
        "ssd_restore_s",
        "started_s",
    )
    bool_fields = ("cache_hit", "ssd_cache_hit")
    str_fields = ("cache_source",)
    for key in int_fields:
        val = payload.get(key)
        if val is not None:
            assert isinstance(val, int) and not isinstance(val, bool), f"{key}={val!r}"
    for key in float_fields:
        val = payload.get(key)
        if val is not None:
            assert (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(float(val))
            ), f"{key}={val!r}"
    for key in bool_fields:
        val = payload.get(key)
        if val is not None:
            assert isinstance(val, bool), f"{key}={val!r}"
    for key in str_fields:
        val = payload.get(key)
        if val is not None:
            assert isinstance(val, str), f"{key}={val!r}"


@pytest.mark.parametrize("lane", ["runtime_v3", "qwen4_coordinator"])
def test_v3_prefill_chunk_emits_prefill_state_contract_and_clears_on_completion(lane):
    """V3 prefill callbacks must carry the `phase` and `tokens_total` fields
    required by MTPLXApp's `PrefillState` decoder, and must emit
    `phase="completed"` so decode-phase snapshots clear `prefill_state`."""
    from mtplx.batching.v3_scheduler import V3PrefillStepResult

    state = _fake_state()
    req_id = f"chatcmpl-v3-{lane}"
    cancel_ev = Event()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id=req_id,
            cancel_event=cancel_ev,
            started_s=time.time(),
            model="mtplx-test-model",
            prompt_tokens=1024,
        )
    )

    events = []

    def on_prefill(payload):
        events.append(dict(payload))
        openai._dashboard_publish_prefill(
            state, request_id=req_id, payload=payload, session_id="s-v3"
        )

    steps = iter(
        [
            V3PrefillStepResult(tokens_consumed=512, done_prefill=False),
            V3PrefillStepResult(tokens_consumed=512, done_prefill=True),
        ]
    )

    def fake_prefill_chunk(slot, *, token_budget, context):
        assert token_budget == 512
        return next(steps)

    hooks = openai._ServerV3SchedulerHooks(state)
    hooks.qwen4_coordinator = None
    if lane == "runtime_v3":
        state.runtime.v3_prefill_chunk = fake_prefill_chunk
    else:
        hooks.qwen4_coordinator = SimpleNamespace(prefill_chunk=fake_prefill_chunk)

    slot = SimpleNamespace(
        prompt_len=1024,
        prompt_tokens_done=0,
        cancel_event=cancel_ev,
        metadata={"prefill_callback": on_prefill},
    )

    client = TestClient(create_app(state))

    hooks.prefill_chunk(slot, token_budget=512, context=None)
    snap_mid = client.get("/v1/mtplx/snapshot").json()
    wire_mid = json.dumps(openai._json_safe(snap_mid), allow_nan=False)
    ps = json.loads(wire_mid)["in_flight"][0]["prefill_state"]
    assert ps is not None
    _assert_swift_prefill_state_contract(ps)
    assert ps["phase"] == "chunk"
    assert ps["tokens_total"] == 1024
    assert ps["tokens_done"] == 512
    assert ps["cached_tokens"] == 0
    assert ps["new_prefill_tokens"] == 1024
    assert ps["chunk_size"] == 512
    assert ps["prompt_tokens"] == 1024
    assert ps["processed_tokens"] == 512
    assert ps["chunk_tokens"] == 512

    # The SSE snapshot serializer must carry the exact same strict-JSON contract.
    sse_wire = json.dumps(
        openai._json_safe(openai._mtplx_dashboard_snapshot(state)), allow_nan=False
    )
    _assert_swift_prefill_state_contract(
        json.loads(sse_wire)["in_flight"][0]["prefill_state"]
    )

    slot.prompt_tokens_done = 512
    hooks.prefill_chunk(slot, token_budget=512, context=None)
    _assert_swift_prefill_state_contract(events[-1])
    assert events[-1]["phase"] == "completed"
    assert events[-1]["tokens_total"] == 1024
    assert events[-1]["tokens_done"] == 1024
    assert events[-1]["cache_hit"] is False
    assert events[-1]["cache_source"] == "none"
    snap_done = client.get("/v1/mtplx/snapshot").json()
    assert snap_done["in_flight"][0]["prefill_state"] is None


def test_v3_prefill_cached_prefix_completion_reports_cache_hit_and_new_tokens():
    from mtplx.batching.v3_scheduler import V3PrefillStepResult

    state = _fake_state()
    req_id = "chatcmpl-v3-cached"
    cancel_ev = Event()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id=req_id,
            cancel_event=cancel_ev,
            started_s=time.time(),
            model="mtplx-test-model",
            prompt_tokens=1000,
        )
    )
    events = []

    def on_prefill(payload):
        events.append(dict(payload))
        openai._dashboard_publish_prefill(
            state, request_id=req_id, payload=payload, session_id="s-cached"
        )

    hooks = openai._ServerV3SchedulerHooks(state)
    hooks.qwen4_coordinator = None
    state.runtime.v3_prefill_chunk = lambda slot, *, token_budget, context: (
        V3PrefillStepResult(tokens_consumed=200, done_prefill=True)
    )
    slot = SimpleNamespace(
        prompt_len=1000,
        prompt_tokens_done=800,
        prefix_restored_tokens=800,
        cancel_event=cancel_ev,
        metadata={
            "prefill_callback": on_prefill,
            "session_cache_hit": True,
            "session_cache_source": "ram",
        },
    )

    hooks.prefill_chunk(slot, token_budget=512, context=None)
    assert len(events) == 1
    _assert_swift_prefill_state_contract(events[0])
    assert events[0]["phase"] == "completed"
    assert events[0]["tokens_total"] == 1000
    assert events[0]["tokens_done"] == 1000
    assert events[0]["cached_tokens"] == 800
    assert events[0]["new_prefill_tokens"] == 200
    assert events[0]["cache_hit"] is True
    assert events[0]["cache_source"] == "ram"
    assert state.dashboard.in_flight.get(req_id).prefill_state is None


def test_a_prompt_read_beside_writers_shows_the_speed_of_the_reading(monkeypatch):
    """25 Dec: with five agents the app showed AVG PREFILL 997 while the engine read at about 3,000. The rows counted
    the rounds of the others as reading time."""
    from mtplx.batching.v3_scheduler import V3PrefillStepResult

    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(openai.time, "perf_counter", lambda: clock.now)
    state = _fake_state()
    state.context_window = 8192
    hooks = openai._ServerV3SchedulerHooks(state)
    stretches = iter(
        [
            V3PrefillStepResult(tokens_consumed=0, done_prefill=False, paused=True),
            # Of this chunk's 0.75 s, 0.25 s went into bringing back a saved chat.
            V3PrefillStepResult(tokens_consumed=2048, done_prefill=False, non_compute_elapsed_s=0.25),
            V3PrefillStepResult(tokens_consumed=0, done_prefill=False, paused=True),
            V3PrefillStepResult(tokens_consumed=2048, done_prefill=True),
        ]
    )
    seconds = iter([0.5, 0.25, 0.25, 0.25])

    def read(slot, *, token_budget, context):
        clock.now += next(seconds)
        return next(stretches)

    hooks.qwen4_coordinator = SimpleNamespace(prefill_chunk=read)
    frames = []

    def submit(spec):
        slot = SimpleNamespace(
            slot_id=1, prompt_len=4096, prompt_tokens_done=0, prefix_restored_tokens=0, cancel_event=Event(),
            admitted_s=clock.now, submitted_s=clock.now, emitted_tokens=[65, 66], prefill_chunks_run=2,
            metadata={"prefill_callback": lambda payload: frames.append(dict(payload)), "token_times": []},
        )
        for _ in range(4):
            res = hooks.prefill_chunk(slot, token_budget=2048, context=None)
            slot.prompt_tokens_done += res.tokens_consumed
            slot.first_token_s = clock.now
            clock.now += 1.0  # four writers take their round
        slot.finished_s = clock.now
        slot.metadata["token_times"] = [slot.first_token_s, slot.finished_s]
        done = Future()
        done.set_result(slot)
        return done

    state.v3_scheduler = SimpleNamespace(
        model_scheduler=SimpleNamespace(submit_foreground=lambda: None), submit_request=submit
    )
    row = openai._run_v3_scheduler_generation_dispatched(
        state, list(range(4096)), response_id="chatcmpl-beside", kwargs={"generation_mode": "mtp"}
    )["stats"]

    chunk, completed = frames
    assert chunk["chunk_elapsed_s"] == pytest.approx(0.5)
    assert chunk["chunk_prefill_tok_s"] == pytest.approx(4096.0)
    # 1.0 s of reading in 4.25 s: both are told, each under its own name.
    for told in (completed, row):
        assert told["prompt_eval_time_s"] == pytest.approx(1.0)
        assert told["prefill_tok_s"] == told["prefill_compute_tok_s"] == pytest.approx(4096.0)
        assert told["prefill_wall_tok_s"] == pytest.approx(4096 / 4.25)
    # The app's Avg Prefill tile.
    lifetime = state.dashboard.lifetime.snapshot()
    assert lifetime["prefill_reads_total"] == 1
    assert lifetime["prefill_read_tokens_total"] / lifetime["prefill_read_seconds_total"] == pytest.approx(4096.0)


def test_prompts_read_in_one_forward_share_its_time(monkeypatch):
    from mtplx.batching.v3_scheduler import V3PrefillStepResult

    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(openai.time, "perf_counter", lambda: clock.now)
    hooks = openai._ServerV3SchedulerHooks(_fake_state())
    waiting = V3PrefillStepResult(tokens_consumed=0, done_prefill=False, paused=True)
    outcomes = iter(
        [
            {1: waiting, 2: waiting},
            {
                1: V3PrefillStepResult(tokens_consumed=3000, done_prefill=True),
                2: V3PrefillStepResult(tokens_consumed=1000, done_prefill=True),
            },
        ]
    )

    def read(batch):
        clock.now += 0.5
        return next(outcomes)

    hooks.qwen4_coordinator = SimpleNamespace(prefill_packed_batch=read)
    frames = {}
    slots = tuple(
        SimpleNamespace(
            slot_id=sid, prompt_len=tokens, prompt_tokens_done=0, prefix_restored_tokens=0, cancel_event=Event(),
            metadata={"prefill_callback": lambda payload, sid=sid: frames.setdefault(sid, dict(payload))},
        )
        for sid, tokens in ((1, 3000), (2, 1000))
    )
    batch = SimpleNamespace(slots=slots, in_flight={})
    hooks.prefill_packed_batch(batch)
    assert frames == {}
    clock.now += 1.0
    hooks.prefill_packed_batch(batch)

    assert [frames[sid]["prompt_eval_time_s"] for sid in (1, 2)] == [pytest.approx(0.75), pytest.approx(0.25)]
    assert [frames[sid]["prefill_tok_s"] for sid in (1, 2)] == [pytest.approx(4000.0)] * 2
    assert frames[1]["prefill_wall_tok_s"] == pytest.approx(3000 / 2.0)


def test_dashboard_publish_prefill_normalizes_missing_required_keys():
    """Defensive guarantee: even a partial callback cannot emit a PrefillState
    that breaks MTPLXApp's strict Codable decoder."""
    state = _fake_state()
    state.dashboard.in_flight.register(
        InFlightHandle(
            request_id="req-partial",
            cancel_event=Event(),
            started_s=time.time(),
            prompt_tokens=256,
        )
    )
    openai._dashboard_publish_prefill(
        state,
        request_id="req-partial",
        session_id="s-partial",
        payload={"processed_tokens": 128},
    )
    ps = state.dashboard.in_flight.get("req-partial").prefill_state
    assert ps is not None
    _assert_swift_prefill_state_contract(ps)
    assert ps["phase"] == "chunk"
    assert ps["tokens_total"] == 256


@pytest.mark.parametrize("lane", ["runtime_v3", "qwen4_coordinator"])
def test_v3_prefill_chunk_sets_cancel_event_on_stream_cancelled(lane):
    from mtplx.batching.v3_scheduler import V3PrefillStepResult

    state = _fake_state()
    cancel_ev = Event()

    def raise_cancelled(_payload):
        raise openai._StreamCancelled("client disconnected")

    def fake_prefill_chunk(slot, *, token_budget, context):
        return V3PrefillStepResult(tokens_consumed=256, done_prefill=False)

    hooks = openai._ServerV3SchedulerHooks(state)
    hooks.qwen4_coordinator = None
    if lane == "runtime_v3":
        state.runtime.v3_prefill_chunk = fake_prefill_chunk
    else:
        hooks.qwen4_coordinator = SimpleNamespace(prefill_chunk=fake_prefill_chunk)

    slot = SimpleNamespace(
        prompt_len=1024,
        prompt_tokens_done=0,
        cancel_event=cancel_ev,
        metadata={"prefill_callback": raise_cancelled},
    )

    res = hooks.prefill_chunk(slot, token_budget=256, context=None)
    assert res.tokens_consumed == 256
    assert cancel_ev.is_set() is True
