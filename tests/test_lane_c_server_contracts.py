"""Targeted CPU regression tests for Lane C server contracts.

Covers:
1. Smart fan boost honesty in /health and _thermal_health_payload (idle/level 0
   Smart leases do NOT claim fan_boost_active or max_requested).
2. Smart fan lease registration fence across HTTP Max and Default mode switches.
3. prefill_window_bytes capability detection (no broad `except TypeError: pass`)
   and measured leased_ring_bytes plumbing through _admission_geometry /
   _admission_growth / _run_prefill_admission.
4. /v1/mtplx/flight cross-lane contract (active[].request_priority and live
   scheduler.telemetry matching /health).
5. Cold `start hermes --app` launch handoff via _resolve_hermes_opening and
   _launch_hermes_app with Terminal fallback when Hermes.app is missing.
6. Streaming terminal SSE `mtplx_stats` carries `first_visible_kind` and
   `first_visible_s`.
"""

from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mtplx.model_scheduler import (
    PRIORITY_HIGH,
    PRIORITY_LOW,
    PRIORITY_NORMAL,
    ModelWorkScheduler,
)
from mtplx.server import openai
from mtplx.server.openai import create_app

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_server_openai import _fake_state, _fake_streaming_session_state  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Smart fan boost honesty
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fan_mode", "smart_status", "expected"),
    [
        ("smart", {"active": False, "active_count": 1, "current_level": 0, "commanded_max": False}, False),
        ("smart", {"active": True, "active_count": 1, "current_level": 0, "commanded_max": False}, False),
        ("smart", {"active": False, "active_count": 0, "current_level": 0, "commanded_max": False}, False),
        ("smart", {"active": True, "active_count": 1, "current_level": 2, "commanded_max": False}, True),
        ("smart", {"active": False, "active_count": 1, "current_level": 0, "commanded_max": True}, True),
        ("default", {"active": True, "current_level": 3, "commanded_max": True}, False),
    ],
)
def test_smart_fan_boost_active_predicate(fan_mode, smart_status, expected):
    assert openai._smart_fan_boost_active(fan_mode, smart_status) is expected


def test_health_does_not_claim_fan_boost_when_smart_controller_is_idle_level_zero():
    state = _fake_state()
    state.fan_mode = openai.FAN_MODE_SMART
    state.args.fan_mode = openai.FAN_MODE_SMART
    state.smart_fans = SimpleNamespace(
        status=lambda: {
            "active": False,
            "active_count": 1,
            "current_level": 0,
            "commanded_max": False,
        }
    )
    client = TestClient(create_app(state))
    payload = client.get("/health").json()
    assert payload["fan_mode"] == "smart"
    assert payload["fan_boost_active"] is False
    assert payload["thermal"]["max_requested"] is False

    # Once a verified non-zero Smart boost level is active, /health reflects it.
    state.smart_fans = SimpleNamespace(
        status=lambda: {
            "active": True,
            "active_count": 1,
            "current_level": 2,
            "commanded_max": False,
        }
    )
    payload_active = client.get("/health").json()
    assert payload_active["fan_boost_active"] is True
    assert payload_active["thermal"]["max_requested"] is True


# ---------------------------------------------------------------------------
# 2. Smart fan lease fence across HTTP fan_mode switches
# ---------------------------------------------------------------------------


def test_http_max_fan_mode_switch_fences_smart_lease_registration(monkeypatch):
    import mtplx.thermal as thermal_mod

    state = _fake_state()
    state.fan_mode = openai.FAN_MODE_SMART
    state.args.fan_mode = openai.FAN_MODE_SMART
    events: list[str] = []

    class _FakeSmartFans:
        def begin_request(self, lease_id: str) -> None:
            events.append(f"begin:{lease_id}")

        def detach(self) -> None:
            events.append("detach")

        def restore_now(self, *, wait: bool = False) -> dict:
            events.append(f"restore:{wait}")
            return {"active": False}

        def status(self) -> dict:
            return {"active": False, "active_count": 0, "current_level": 0}

    state.smart_fans = _FakeSmartFans()
    concurrent_lease: list[str | None] = []

    def fake_set_verified(profile: str, **_kwargs):
        events.append(f"set_verified:{profile}")
        # Simulate a concurrent request attempting to start a Smart lease in
        # the window AFTER detach() and BEFORE state.fan_mode = FAN_MODE_MAX.
        concurrent_lease.append(
            openai._begin_smart_fan_request(state, request_id="racy-req")
        )
        return {"ok": True, "profile": profile, "verified": True}

    monkeypatch.setattr(thermal_mod, "set_thermal_profile_verified", fake_set_verified)
    monkeypatch.setattr(thermal_mod, "fan_summary", lambda **_kw: {"ok": True})
    client = TestClient(create_app(state))

    resp = client.post(
        "/v1/mtplx/thermal/fan_mode",
        json={"mode": "max", "require_actual_ramp": False},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["verified"] is True
    assert body["current_mode"] == "max"
    assert state.fan_mode == "max"
    assert state._smart_fan_fenced is False
    assert concurrent_lease == [None], "Smart lease must be fenced during Max switch"
    assert events == ["detach", "set_verified:performance"]


def test_http_max_fan_mode_switch_clears_fence_on_failure(monkeypatch):
    import mtplx.thermal as thermal_mod

    state = _fake_state()
    state.fan_mode = openai.FAN_MODE_SMART
    state.args.fan_mode = openai.FAN_MODE_SMART
    begins: list[str] = []
    state.smart_fans = SimpleNamespace(
        begin_request=begins.append,
        detach=lambda: None,
        restore_now=lambda **_kw: {"active": False},
        status=lambda: {"active": False, "active_count": 0, "current_level": 0},
    )

    def boom(_profile: str, **_kwargs):
        raise RuntimeError("smc helper failed")

    monkeypatch.setattr(thermal_mod, "set_thermal_profile_verified", boom)
    monkeypatch.setattr(thermal_mod, "fan_summary", lambda **_kw: {"ok": True})
    client = TestClient(create_app(state))

    resp = client.post(
        "/v1/mtplx/thermal/fan_mode",
        json={"mode": "max", "require_actual_ramp": False},
    )
    assert resp.status_code == 200
    assert resp.json()["verified"] is False
    assert state._smart_fan_fenced is False
    # Subsequent Smart requests can register leases again because the fence cleared.
    lease = openai._begin_smart_fan_request(state, request_id="after-fail")
    assert lease == "after-fail"
    assert begins == ["after-fail"]


def test_fan_mode_detach_timeout_fails_closed_and_max_to_smart_verifies_auto(
    monkeypatch,
):
    import threading
    import mtplx.thermal as thermal_mod

    # 1) detach() returning False fails closed on BOTH max and default without
    #    calling set/restore hardware helpers or flipping state.fan_mode.
    for target_mode in ("max", "default"):
        state = _fake_state()
        state.fan_mode = openai.FAN_MODE_SMART
        state.args.fan_mode = openai.FAN_MODE_SMART
        hw_calls: list[str] = []
        state.smart_fans = SimpleNamespace(
            begin_request=lambda _lid: None,
            detach=lambda: False,
            restore_now=lambda **_kw: {"active": False},
            status=lambda: {"active": False, "active_count": 0, "current_level": 0},
        )
        monkeypatch.setattr(
            thermal_mod,
            "set_thermal_profile_verified",
            lambda p, **_kw: (hw_calls.append(f"set:{p}") or {"ok": True}),
        )
        monkeypatch.setattr(
            thermal_mod,
            "restore_thermal_profile_verified",
            lambda **_kw: (hw_calls.append("restore") or {"ok": True}),
        )
        monkeypatch.setattr(thermal_mod, "fan_summary", lambda **_kw: {"ok": True})
        client = TestClient(create_app(state))

        resp = client.post(
            "/v1/mtplx/thermal/fan_mode",
            json={"mode": target_mode, "require_actual_ramp": False},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["verified"] is False
        assert body["current_mode"] is None
        assert state.fan_mode == openai.FAN_MODE_SMART
        assert state._smart_fan_fenced is False
        assert hw_calls == [], f"detach()=False must fail closed before HW write ({target_mode})"

    # 1b) Real SmartFanController race: POST /fan_mode {"mode":"max"} times out
    #     in detach() while set_fan_rpm(2695) is in flight -> refuses Max switch,
    #     retains Auto cleanup ownership, and restores hardware to Auto once the
    #     in-flight write exits (even with a non-zero restore_delay_s).
    entered = threading.Event()
    release = threading.Event()
    restored_auto = threading.Event()
    hw = {"mode": "auto", "rpm": 1200}
    monkeypatch.setattr(thermal_mod, "check_and_recover_stale_max", lambda: None)
    monkeypatch.setattr(thermal_mod, "_macos_limits_the_chip", lambda: False)
    monkeypatch.setattr(thermal_mod, "detect_thermal_control", lambda: {"selected": {"kind": "thermalforge"}})
    monkeypatch.setattr(
        thermal_mod,
        "soc_temperature_c",
        lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"},
    )
    monkeypatch.setattr(
        thermal_mod,
        "fan_summary",
        lambda **_kw: {
            "ok": True,
            "fans": [
                {
                    "mode": hw["mode"],
                    "target_rpm": hw["rpm"],
                    "raw": {"min_rpm": 1200, "max_rpm": 5600},
                }
            ],
        },
    )

    def _auto_cleanup():
        hw["mode"] = "auto"
        hw["rpm"] = 1200
        restored_auto.set()
        return {"ok": True, "profile": "silent"}

    monkeypatch.setattr(thermal_mod, "install_max_lifecycle_hooks", lambda: _auto_cleanup)
    monkeypatch.setattr(
        thermal_mod, "restore_thermal_profile_verified", lambda **_kw: _auto_cleanup()
    )

    def _slow_rpm(_rpm):
        hw["mode"] = "manual"
        hw["rpm"] = 2695
        entered.set()
        assert release.wait(timeout=5.0)
        return {"ok": True, "rpm": 2695}

    monkeypatch.setattr(thermal_mod, "set_fan_rpm", _slow_rpm)
    monkeypatch.setattr(
        thermal_mod,
        "set_thermal_profile_verified",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("Max hardware write must not run after timed-out detach()")
        ),
    )

    ctrl = thermal_mod.SmartFanController(restore_delay_s=30.0, desktop=False, quiet_start_s=0)
    ctrl._DETACH_DRAIN_TIMEOUT_S = 0.05
    try:
        state_race = _fake_state()
        state_race.fan_mode = openai.FAN_MODE_SMART
        state_race.args.fan_mode = openai.FAN_MODE_SMART
        state_race.smart_fans = ctrl
        client_race = TestClient(create_app(state_race))

        ctrl.begin_request("req-race-1")
        assert entered.wait(timeout=5.0)
        resp_race = client_race.post(
            "/v1/mtplx/thermal/fan_mode",
            json={"mode": "max", "require_actual_ramp": False},
        )
        assert resp_race.status_code == 200
        assert resp_race.json()["verified"] is False
        assert state_race.fan_mode == openai.FAN_MODE_SMART
        assert ctrl._hw_dirty is True

        release.set()
        assert restored_auto.wait(timeout=5.0), (
            "Failed Max handoff left hardware stuck at manual 2,695 RPM"
        )
        assert hw == {"mode": "auto", "rpm": 1200}
    finally:
        release.set()
        ctrl._shutdown = True
        with ctrl._cond:
            ctrl._cond.notify_all()

    # 2) FAN_MODE_MAX -> FAN_MODE_SMART must call restore_thermal_profile_verified()
    #    to verify Auto before returning verified=True (and fail closed if it fails).
    state = _fake_state()
    state.fan_mode = openai.FAN_MODE_MAX
    state.args.fan_mode = openai.FAN_MODE_MAX
    restore_calls: list[str] = []
    state.smart_fans = SimpleNamespace(
        begin_request=lambda _lid: None,
        detach=lambda: True,
        restore_now=lambda **_kw: (restore_calls.append("async_restore") or {"active": False}),
        status=lambda: {"active": False, "active_count": 0, "current_level": 0},
    )
    monkeypatch.setattr(
        thermal_mod,
        "restore_thermal_profile_verified",
        lambda **_kw: (restore_calls.append("verified_auto_fail") or {"ok": False, "message": "auto failed"}),
    )
    monkeypatch.setattr(thermal_mod, "fan_summary", lambda **_kw: {"ok": True})
    client = TestClient(create_app(state))

    fail_resp = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "smart"})
    assert fail_resp.status_code == 200
    assert fail_resp.json()["verified"] is False
    assert state.fan_mode == openai.FAN_MODE_MAX
    assert state._smart_fan_fenced is False
    assert restore_calls == ["verified_auto_fail"]

    restore_calls.clear()
    monkeypatch.setattr(
        thermal_mod,
        "restore_thermal_profile_verified",
        lambda **_kw: (restore_calls.append("verified_auto_ok") or {"ok": True, "profile": "auto"}),
    )
    ok_resp = client.post("/v1/mtplx/thermal/fan_mode", json={"mode": "smart"})
    assert ok_resp.status_code == 200
    assert ok_resp.json()["verified"] is True
    assert ok_resp.json()["current_mode"] == "smart"
    assert state.fan_mode == openai.FAN_MODE_SMART
    assert state._smart_fan_fenced is False
    assert restore_calls == ["verified_auto_ok"]

    # 3) Concurrent transitions serialize cleanly under _fan_transition_lock.
    state = _fake_state()
    state.fan_mode = openai.FAN_MODE_SMART
    state.args.fan_mode = openai.FAN_MODE_SMART
    state.smart_fans = SimpleNamespace(
        begin_request=lambda _lid: None,
        detach=lambda: True,
        restore_now=lambda **_kw: {"active": False},
        status=lambda: {"active": False, "active_count": 0, "current_level": 0},
    )
    entered_max = threading.Event()
    release_max = threading.Event()
    trace: list[str] = []

    def slow_set_max(profile: str, **_kw):
        trace.append(f"enter:set:{profile}")
        entered_max.set()
        assert release_max.wait(timeout=5.0)
        trace.append(f"exit:set:{profile}")
        return {"ok": True, "profile": profile, "verified": True}

    def traced_restore(**_kw):
        trace.append("enter:restore")
        trace.append("exit:restore")
        return {"ok": True, "profile": "auto"}

    monkeypatch.setattr(thermal_mod, "set_thermal_profile_verified", slow_set_max)
    monkeypatch.setattr(thermal_mod, "restore_thermal_profile_verified", traced_restore)
    monkeypatch.setattr(thermal_mod, "fan_summary", lambda **_kw: {"ok": True})
    app = create_app(state)
    results: dict[str, dict] = {}

    def run_max():
        results["max"] = TestClient(app).post(
            "/v1/mtplx/thermal/fan_mode",
            json={"mode": "max", "require_actual_ramp": False},
        ).json()

    def run_smart():
        results["smart"] = TestClient(app).post(
            "/v1/mtplx/thermal/fan_mode",
            json={"mode": "smart"},
        ).json()

    t1 = threading.Thread(target=run_max)
    t2 = threading.Thread(target=run_smart)
    t1.start()
    assert entered_max.wait(timeout=5.0)
    t2.start()
    # Give t2 a moment to queue behind the transition lock; it must NOT run
    # restore_thermal_profile_verified before t1 finishes setting max.
    threading.Event().wait(0.05)
    assert trace == ["enter:set:performance"]
    release_max.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert trace == [
        "enter:set:performance",
        "exit:set:performance",
        "enter:restore",
        "exit:restore",
    ]
    assert results["max"]["verified"] is True
    assert results["smart"]["verified"] is True
    assert state.fan_mode == openai.FAN_MODE_SMART


def test_openai_401_and_403_responses_emit_mtplx_server_identity_header():
    from fastapi import HTTPException

    state = _fake_state()
    state.args.api_key = "top-secret-key"
    app = create_app(state)

    @app.get("/_test/http-403")
    def _raise_403():
        raise HTTPException(status_code=403, detail="forbidden model")

    client = TestClient(app)

    # 1) _AuthRateLimitMiddleware 401
    r_auth = client.get("/v1/models")
    assert r_auth.status_code == 401
    assert r_auth.headers.get("x-mtplx-server") == "1"
    assert r_auth.headers.get("www-authenticate") == 'Bearer realm="mtplx"'

    # 2) _OriginPolicyMiddleware 403 (must carry X-MTPLX-Server: 1 and NO WWW-Authenticate)
    r_origin = client.get(
        "/v1/models",
        headers={
            "Authorization": "Bearer top-secret-key",
            "Origin": "https://evil.example",
        },
    )
    assert r_origin.status_code == 403
    assert r_origin.headers.get("x-mtplx-server") == "1"
    assert "www-authenticate" not in r_origin.headers

    # 3) browser_auth_sign_in 401
    r_signin = client.post("/_mtplx/auth", json={"api_key": "wrong-key"})
    assert r_signin.status_code == 401
    assert r_signin.headers.get("x-mtplx-server") == "1"
    assert r_signin.headers.get("www-authenticate") == 'Bearer realm="mtplx"'

    # 4) _browser_auth_rejection 401 (GET /_mtplx/auth with bad key)
    r_browser_get = client.get("/_mtplx/auth", params={"api_key": "wrong-key"})
    assert r_browser_get.status_code == 401
    assert r_browser_get.headers.get("x-mtplx-server") == "1"
    assert r_browser_get.headers.get("www-authenticate") == 'Bearer realm="mtplx"'

    # 5) HTTPException 403 handler
    r_403 = client.get(
        "/_test/http-403", headers={"Authorization": "Bearer top-secret-key"}
    )
    assert r_403.status_code == 403
    assert r_403.headers.get("x-mtplx-server") == "1"
    assert "www-authenticate" not in r_403.headers


# ---------------------------------------------------------------------------
# 3. prefill_window_bytes TypeError safety & leased_ring_bytes plumbing
# ---------------------------------------------------------------------------


def _memory_plan_stub(kv_bytes: int = 1024) -> SimpleNamespace:
    return SimpleNamespace(
        kv_bytes_per_token=kv_bytes,
        kv_bytes_per_token_effective=kv_bytes,
        aux_bytes_per_token=0,
        mtp_history_bytes_per_token=0,
        prefill_transient_bytes_per_token=0,
        runtime_transients_bytes=0,
        attention_kv_copy_bytes_per_token=0,
        model_weights_bytes=0,
    )


def test_prefill_window_bytes_internal_type_error_is_never_swallowed():
    state = _fake_state()
    state.memory_plan = _memory_plan_stub()
    state.runtime.prefill_kv_bytes_per_token = lambda: 1024

    def buggy_window_bytes(prompt, new, width, *, leased=False, leased_ring_bytes=None):
        raise TypeError("internal bug inside prefill_window_bytes")

    state.runtime.prefill_window_bytes = buggy_window_bytes
    geom = openai._admission_geometry(state, prefill_width=256)
    assert geom.prefill_windows is not None

    with pytest.raises(TypeError, match="internal bug inside prefill_window_bytes"):
        geom.prefill_windows(512, 128, leased=True, leased_ring_bytes=4096)

    with pytest.raises(TypeError, match="internal bug inside prefill_window_bytes"):
        openai._call_prefill_windows(
            geom.prefill_windows, 512, 128, leased=True, leased_ring_bytes=4096
        )


def test_admission_plumbs_leased_ring_bytes_and_handles_legacy_signatures():
    calls: list[dict] = []

    def modern_windows(prompt, new, width, *, leased=False, leased_ring_bytes=None):
        calls.append(
            {
                "prompt": prompt,
                "new": new,
                "width": width,
                "leased": leased,
                "leased_ring_bytes": leased_ring_bytes,
            }
        )
        return max(0, 10_000 - int(leased_ring_bytes or 0))

    state = _fake_state()
    state.memory_plan = _memory_plan_stub()
    state.runtime.prefill_kv_bytes_per_token = lambda: 1024
    state.runtime.prefill_window_bytes = modern_windows
    geom = openai._admission_geometry(state, prefill_width=256)

    growth = openai._admission_growth(
        geom,
        prompt_tokens=1024,
        reused_tokens=512,
        output_tokens=64,
        restore_copies_prefix=False,
        layout="contiguous_dense_decode",
        source_layout="contiguous_dense_decode",
        publish=False,
        scratch_bytes=0,
        leased_ring_bytes=4096,
    )
    assert calls[0] == {
        "prompt": 1024,
        "new": 512,
        "width": 256,
        "leased": True,
        "leased_ring_bytes": 4096,
    }
    assert growth["live_prefill_bytes"] == (10_000 - 4096) + 512 * 1024

    # Legacy 3-arg runtime without leased or leased_ring_bytes still works cleanly.
    legacy_calls: list[tuple] = []

    def legacy_windows(prompt, new, width):
        legacy_calls.append((prompt, new, width))
        return 8192

    state.runtime.prefill_window_bytes = legacy_windows
    legacy_geom = openai._admission_geometry(state, prefill_width=256)
    legacy_growth = openai._admission_growth(
        legacy_geom,
        prompt_tokens=1024,
        reused_tokens=512,
        output_tokens=64,
        restore_copies_prefix=False,
        layout="contiguous_dense_decode",
        source_layout="contiguous_dense_decode",
        publish=False,
        scratch_bytes=0,
        leased_ring_bytes=4096,
    )
    assert legacy_calls[0] == (1024, 512, 256)
    assert legacy_growth["live_prefill_bytes"] == 8192 + 512 * 1024


def test_run_prefill_admission_measures_leased_ring_bytes_and_zeros_for_checkpoint_replace(
    monkeypatch,
):
    import mtplx.generation as gen_mod
    from mtplx.system_memory import SystemMemory

    monkeypatch.setattr(
        gen_mod, "prefill_cache_layout", lambda _rt, _n: "contiguous_dense_decode"
    )
    state = _fake_state()
    # Tight enough that the cold worst-case check probes session_bank.restore_plan.
    state.metal_memory_caps = {"applied": True, "memory_limit_bytes": 10 * 1024**3}
    state.memory_plan = _memory_plan_stub(kv_bytes=4 * 1024**2)
    state.allow_swap = False

    seen_windows: list[dict] = []
    seen_ring_probes: list[object] = []

    def fake_prefill_window_bytes(
        prompt, new, width, *, leased=False, leased_ring_bytes=None
    ):
        seen_windows.append(
            {
                "prompt": prompt,
                "new": new,
                "width": width,
                "leased": leased,
                "leased_ring_bytes": leased_ring_bytes,
            }
        )
        return max(0, 64_000 - int(leased_ring_bytes or 0))

    def fake_leased_ring_bytes(cache_ref):
        seen_ring_probes.append(cache_ref)
        return 12_345

    state.runtime.prefill_kv_bytes_per_token = lambda: 4 * 1024**2
    state.runtime.prefill_window_bytes = fake_prefill_window_bytes
    state.runtime.leased_ring_bytes = fake_leased_ring_bytes

    monkeypatch.setattr(
        openai,
        "_mlx_memory_stats_live",
        lambda: {"ok": True, "active_memory_bytes": 8 * 1024**3, "cache_memory_bytes": 0},
    )
    monkeypatch.setattr(
        openai,
        "_read_system_memory",
        lambda: SystemMemory(
            available_bytes=96 * 1024**3,
            total_bytes=128 * 1024**3,
            level_percent=75,
        ),
    )

    sentinel_cache = ["live-ring-cache"]

    # Case 1: exact in-place live lease -> passes measured 12_345 bytes.
    exact_source = SimpleNamespace(
        token_ids=tuple(range(512)),
        cache_ref=sentinel_cache,
        has_recurrent=True,
        live_ref_only=True,
        session_id="s1",
        prefix_len=512,
        window_nbytes=None,
    )
    exact_bank = SimpleNamespace(
        per_session_max_bytes=0,
        restore_plan=lambda *_a, **_kw: {
            "reuse_tokens": 512,
            "mode": "exact",
            "source": exact_source,
            "keys": {exact_source.token_ids},
        },
    )
    openai._run_prefill_admission(
        state,
        prompt_ids=list(range(1024)),
        max_new_tokens=32,
        session_id="s1",
        session_bank=exact_bank,
        vision_splice=None,
        mtp_depth=0,
        restore_mode="reference",
        commit_prompt_prefix=False,
        prefill_chunk_tokens=512,
    )
    assert seen_ring_probes == [sentinel_cache]
    assert any(
        call["leased"] is True and call["leased_ring_bytes"] == 12_345
        for call in seen_windows
    )

    # Case 2: restoring an older recurrent checkpoint (reused < prefix_len) may
    # replace live rings -> passes 0 instead of trusting stale ring size.
    seen_windows.clear()
    seen_ring_probes.clear()
    checkpoint_source = SimpleNamespace(
        token_ids=tuple(range(800)),
        cache_ref=sentinel_cache,
        has_recurrent=True,
        live_ref_only=True,
        session_id="s1",
        prefix_len=800,
        window_nbytes=None,
    )
    checkpoint_bank = SimpleNamespace(
        per_session_max_bytes=0,
        restore_plan=lambda *_a, **_kw: {
            "reuse_tokens": 512,
            "mode": "near_prefix",
            "source": checkpoint_source,
            "keys": {checkpoint_source.token_ids},
        },
    )
    openai._run_prefill_admission(
        state,
        prompt_ids=list(range(1024)),
        max_new_tokens=32,
        session_id="s1",
        session_bank=checkpoint_bank,
        vision_splice=None,
        mtp_depth=0,
        restore_mode="reference",
        commit_prompt_prefix=False,
        prefill_chunk_tokens=512,
    )
    assert seen_ring_probes == []
    assert any(
        call["leased"] is True and call["leased_ring_bytes"] == 0
        for call in seen_windows
    )


# ---------------------------------------------------------------------------
# 4. /v1/mtplx/flight cross-lane contract (Lane E2 trace.py)
# ---------------------------------------------------------------------------


def test_flight_endpoint_exposes_request_priority_and_scheduler_telemetry(tmp_path):
    from mtplx.server.flight_recorder import FlightRecorder

    state = _fake_state()
    scheduler = ModelWorkScheduler(name="test-flight-telemetry")
    state.model_scheduler = scheduler
    flight = FlightRecorder(str(tmp_path / "flight.jsonl"))
    state.flight = flight
    flight.begin(
        request_id="req-high",
        session_id="s-high",
        model=state.model_id,
        prompt_tokens=16,
        stream=True,
        request_priority=PRIORITY_HIGH,
    )
    flight.begin(
        request_id="req-normal",
        session_id="s-normal",
        model=state.model_id,
        prompt_tokens=16,
        stream=False,
        request_priority=PRIORITY_NORMAL,
    )
    flight.begin(
        request_id="req-low",
        session_id="s-low",
        model=state.model_id,
        prompt_tokens=8,
        stream=False,
        request_priority=PRIORITY_LOW,
    )

    try:
        client = TestClient(create_app(state))
        flight_resp = client.get("/v1/mtplx/flight").json()
        health_resp = client.get("/health").json()

        active_by_id = {entry["rid"]: entry for entry in flight_resp["active"]}
        assert active_by_id["req-high"]["request_priority"] == 1
        assert active_by_id["req-normal"]["request_priority"] == 0
        assert active_by_id["req-low"]["request_priority"] == -1

        telemetry = flight_resp["scheduler"]["telemetry"]
        expected_keys = {
            "foreground_pending",
            "idle_pending",
            "persistence_pending",
            "active_priority",
            "active_queue_wait_s",
            "prefill_preemptions",
            "prefill_preemption_wait_s",
        }
        assert expected_keys.issubset(set(telemetry.keys()))
        assert set(telemetry.keys()) == set(health_resp["scheduler"]["telemetry"].keys())
    finally:
        for rid in ("req-high", "req-normal", "req-low"):
            flight.sweep(rid)
        flight._queue.put(None)
        scheduler.shutdown()


# ---------------------------------------------------------------------------
# 5. Cold `start hermes --app` launch handoff
# ---------------------------------------------------------------------------


def test_open_hermes_later_launches_app_and_falls_back_to_terminal(monkeypatch):
    import mtplx.commands.public as public_cmd
    import mtplx.pi as pi_mod

    class _ImmediateTimer:
        def __init__(self, _delay, fn):
            self._fn = fn
            self.daemon = False

        def start(self):
            self._fn()

    monkeypatch.setattr(openai, "Timer", _ImmediateTimer)
    lines: list[str] = []
    monkeypatch.setattr(openai, "_startup_line", lambda line="": lines.append(line))

    app_calls: list[str] = []
    terminal_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        public_cmd,
        "_launch_hermes_app",
        lambda path: (app_calls.append(path) or {"ok": True, "app": "Hermes"}),
    )
    monkeypatch.setattr(
        pi_mod,
        "launch_pi_in_terminal",
        lambda cmd, *, client="": (
            terminal_calls.append((cmd, client)) or {"ok": True, "terminal": "Terminal"}
        ),
    )

    openai._open_hermes_later(
        "hermes chat",
        app_path="/Applications/Hermes.app",
        surface="app",
    )
    assert app_calls == ["/Applications/Hermes.app"]
    assert terminal_calls == []
    assert any("Opened Hermes." in line for line in lines)

    # When _launch_hermes_app fails, fall back to launching the terminal command.
    app_calls.clear()
    terminal_calls.clear()
    lines.clear()
    monkeypatch.setattr(
        public_cmd,
        "_launch_hermes_app",
        lambda path: (app_calls.append(path) or {"ok": False, "error": "open failed"}),
    )
    openai._open_hermes_later(
        "hermes chat",
        app_path="/Applications/Hermes.app",
        surface="app",
    )
    assert app_calls == ["/Applications/Hermes.app"]
    assert terminal_calls == [("hermes chat", "hermes")]
    assert any("could not open Hermes app automatically" in line for line in lines)


def test_main_cold_launch_hermes_app_missing_warns_and_falls_back(monkeypatch):
    import mtplx.commands.public as public_cmd
    import uvicorn

    args = openai.parse_args(
        [
            "--warmup-tokens",
            "0",
            "--launch-hermes",
            "--agent-client-app",
            "--hermes-launch-command",
            "hermes chat",
        ]
    )
    monkeypatch.setattr(openai, "parse_args", lambda _argv=None: args)
    monkeypatch.setattr(openai, "validate_server_security_args", lambda _args: None)
    monkeypatch.setattr(openai, "_start_aime_parent_watchdog_from_env", lambda: None)
    monkeypatch.setattr(openai, "ServerState", lambda _args: _fake_state())
    monkeypatch.setattr(openai, "create_app", lambda _state: object())
    frozen: list[int] = []
    monkeypatch.setattr(uvicorn, "run", lambda *_a, **_kw: frozen.append(gc.get_freeze_count()))

    monkeypatch.setattr(
        public_cmd,
        "_resolve_hermes_opening",
        lambda _args: {
            "surface": "app",
            "opens_in": "Hermes",
            "app_path": None,
            "app_detected": {"installed": False, "path": None, "name": "Hermes"},
            "terminal_opening": None,
        },
    )

    lines: list[str] = []
    monkeypatch.setattr(openai, "_startup_line", lambda line="": lines.append(line))
    later_calls: list[dict] = []
    monkeypatch.setattr(
        openai,
        "_open_hermes_later",
        lambda command, **kwargs: later_calls.append({"command": command, **kwargs}),
    )

    try:
        openai.main([])
    finally:
        gc.unfreeze()
    # Python's collector no longer walks what the start has built: 200 ms in which nobody could write.
    assert frozen[0] > 50_000
    assert any("Hermes.app is not installed; falling back to Terminal" in l for l in lines)
    assert len(later_calls) == 1
    assert later_calls[0]["command"] == "hermes chat"
    assert later_calls[0]["surface"] == "terminal"


# ---------------------------------------------------------------------------
# 6. Streaming terminal SSE mtplx_stats carries first_visible_kind
# ---------------------------------------------------------------------------


def test_streaming_terminal_mtplx_stats_includes_first_visible_kind(monkeypatch):
    state = _fake_streaming_session_state()
    state.args.stream_interval = 1
    state.args.stats_footer = False

    def fake_run_generation(_st, _prompt_ids, **kwargs):
        cb = kwargs.get("token_callback")
        text = "Hello world"
        tokens = [ord(ch) for ch in text]
        if cb is not None:
            for tok in tokens:
                cb([tok])
        return {
            "text": text,
            "tokens": tokens,
            "prompt_tokens": 3,
            "completion_tokens": len(tokens),
            "finish_reason": "stop",
            "stats": {
                "generation_mode": "ar",
                "mtp_depth": 0,
                "completion_tokens": len(tokens),
            },
        }

    monkeypatch.setattr(openai, "_encode_messages", lambda *_a, **_kw: [1, 2, 3])
    monkeypatch.setattr(openai, "_run_generation", fake_run_generation)
    client = TestClient(create_app(state))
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
    stats_payload = None
    for line in resp.text.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[6:].strip()
        if raw == "[DONE]":
            continue
        parsed = json.loads(raw)
        if "mtplx_stats" in parsed:
            stats_payload = parsed["mtplx_stats"]
    assert stats_payload is not None
    assert stats_payload["first_visible_kind"] == "text"
