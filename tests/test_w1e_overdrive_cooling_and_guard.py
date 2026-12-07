"""Targeted non-live unit tests for W1-E thermal, cooling 4th tier, and overdrive guard.

All tests execute with zero live thermalforge, sudo, or pmset hardware calls.
"""

from __future__ import annotations

import json
import math
import socket
import struct
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import app_settings, fan_mode, overdrive, thermal, thermal_sidecar
from mtplx.fan_mode import (
    FAN_MODE_CHOICES,
    FAN_MODE_DEFAULT,
    FAN_MODE_MAX,
    FAN_MODE_OVERDRIVE,
    FAN_MODE_SMART,
    FAN_MODES,
    fan_mode_from_args,
    fan_mode_requires_max_fans,
    normalize_fan_mode,
)
from mtplx.overdrive import (
    ACTIVE_TIER_FLOOR,
    ACTIVE_TIER_MAX,
    ACTIVE_TIER_MID,
    ACTIVE_TIER_STOCK,
    CHASSIS_MACBOOK_PRO,
    CLOCK_CONTROL_READ_ONLY,
    EMERGENCY_RECOVERY_HOLD_S,
    GUARD_STATE_EMERGENCY_RELEASED,
    GUARD_STATE_INACTIVE,
    GUARD_STATE_NORMAL,
    GUARD_STATE_STEP_DOWN_FLOOR,
    GUARD_STATE_STEP_DOWN_MID,
    OVERDRIVE_MODE_BALANCED,
    OVERDRIVE_MODE_MAX,
    OVERDRIVE_MODE_OFF,
    TEMP_EMA_ALPHA,
    TEMP_HARD_SPIKE_RELEASE_C,
    GPUPStateTable,
    OverdriveGovernor,
    PowerModeController,
    ThermalTelemetry,
    active_pacing_delay_ms,
    parse_voltage_states_bytes,
    resolve_overdrive_mode,
)


@pytest.fixture(autouse=True)
def _reset_pacing_and_forbid_live(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Guarantee MTPLX_THERMALFORGE_FORBID_LIVE=1 and clean global pacing state."""
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    yield
    with overdrive._PACING_OWNER_LOCK:
        overdrive._ACTIVE_PACING_DELAY_MS = 0.0
        overdrive._ACTIVE_PACING_OWNER = None


def _make_m5_table() -> GPUPStateTable:
    entries = [
        (0, 125),
        (338_000_000, 605),
        (796_000_000, 735),
        (1_278_000_000, 865),
        (1_620_000_000, 1065),
    ]
    raw = b"".join(struct.pack("<II", f, v) for f, v in entries)
    return parse_voltage_states_bytes(raw)


class _StubPowerMode(PowerModeController):
    def __init__(self, *, supported: bool = True) -> None:
        super().__init__(recover_on_init=False)
        self._stub_supported = supported
        self.enable_calls = 0
        self.restore_calls = 0
        self.active = False

    def supports_high_power_mode(self) -> bool:
        return self._stub_supported

    def enable_high_power_mode(self) -> bool:
        self.enable_calls += 1
        if not self._stub_supported:
            return False
        self.active = True
        return True

    def restore(self) -> bool:
        if self.active:
            self.restore_calls += 1
            self.active = False
        return True


def _telemetry(
    temp_c: float | None = 60.0,
    *,
    fan_rpm: int | None = 7826,
    fan_count: int | None = 2,
    fan_min_rpm: int | None = 2317,
    fan_max_rpm: int | None = 7826,
    fan_mode_str: str | None = "manual",
    gpu_temp_avg_c: float | None = None,
    gpu_power_w: float | None = None,
    sensor: str | None = "Tg0j",
) -> ThermalTelemetry:
    return ThermalTelemetry(
        die_temp_c=temp_c,
        fan_rpm=fan_rpm,
        fan_count=fan_count,
        fan_min_rpm=fan_min_rpm,
        fan_max_rpm=fan_max_rpm,
        fan_mode=fan_mode_str,
        temp_sensor=sensor if temp_c is not None else None,
        source="stub",
        gpu_temp_avg_c=gpu_temp_avg_c,
        gpu_power_w=gpu_power_w,
    )


def _make_governor(
    *,
    mode: str = OVERDRIVE_MODE_MAX,
    fan_cmds: list[str | int] | None = None,
    restore_events: list[str] | None = None,
    power_ctrl: _StubPowerMode | None = None,
    clock_box: list[float] | None = None,
    pressure_box: list[str] | None = None,
    temp_c: float | None = 60.0,
    fan_rpm: int | None = 7826,
    **kwargs: Any,
) -> OverdriveGovernor:
    cmds = fan_cmds if fan_cmds is not None else []
    restores = restore_events if restore_events is not None else []
    pctrl = power_ctrl if power_ctrl is not None else _StubPowerMode(supported=True)
    now_box = clock_box if clock_box is not None else [100.0]
    p_box = pressure_box if pressure_box is not None else ["nominal"]
    return OverdriveGovernor(
        mode=mode,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _telemetry(
            temp_c,
            fan_rpm=fan_rpm,
            gpu_temp_avg_c=(temp_c - 2.0) if temp_c is not None else None,
        ),
        freq_reader=lambda: 1374,
        fan_setter=lambda target: (cmds.append(target) or True),
        power_mode_controller=pctrl,
        clock=lambda: now_box[0],
        thermal_pressure_reader=lambda: p_box[0],
        on_restore=lambda cause: restores.append(cause),
        register_lifecycle_hooks=False,
        platform="darwin",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 1. Unified 4th cooling tier ("overdrive") strictly above "max"
# ---------------------------------------------------------------------------


def test_fan_mode_overdrive_is_canonical_fourth_tier_above_max() -> None:
    assert FAN_MODE_OVERDRIVE == "overdrive"
    assert FAN_MODES == ("default", "smart", "max", "overdrive")
    assert FAN_MODE_CHOICES == FAN_MODES
    assert FAN_MODES.index(FAN_MODE_OVERDRIVE) > FAN_MODES.index(FAN_MODE_MAX)

    assert normalize_fan_mode("overdrive") == "overdrive"
    assert normalize_fan_mode("  OVERDRIVE ") == "overdrive"
    assert normalize_fan_mode("od") == "overdrive"
    assert normalize_fan_mode("max") == "max"
    assert normalize_fan_mode("smart") == "smart"
    assert normalize_fan_mode("default") == "default"

    assert fan_mode_requires_max_fans("default") is False
    assert fan_mode_requires_max_fans("smart") is False
    assert fan_mode_requires_max_fans("max") is True
    assert fan_mode_requires_max_fans("overdrive") is True

    with pytest.raises(ValueError, match="overdrive"):
        normalize_fan_mode("hyper-turbo")

    assert fan_mode_from_args(SimpleNamespace(fan_mode="overdrive", max=False)) == "overdrive"
    assert fan_mode_from_args(SimpleNamespace(fan_mode="default", max=True)) == "max"
    with pytest.raises(ValueError, match="--max cannot be combined"):
        fan_mode_from_args(SimpleNamespace(fan_mode="overdrive", max=True))

    # Backwards-compatible overdrive mode resolution with unified fan_mode.
    assert resolve_overdrive_mode(None, env={}, fan_mode="overdrive") == OVERDRIVE_MODE_MAX
    assert resolve_overdrive_mode(None, env={}, fan_mode="max") == OVERDRIVE_MODE_OFF
    assert (
        resolve_overdrive_mode(None, env={"MTPLX_OVERDRIVE_MODE": "balanced"}, fan_mode="overdrive")
        == OVERDRIVE_MODE_BALANCED
    )
    assert resolve_overdrive_mode("off", env={}, fan_mode="overdrive") == OVERDRIVE_MODE_OFF


def test_app_settings_4tier_fan_mode_and_legacy_overdrive_compat(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"

    # Legacy file: fan_mode="max" + overdrive_mode="max" -> resolved fan_mode="overdrive".
    path.write_text(json.dumps({"fan_mode": "max", "overdrive_mode": "max"}), encoding="utf-8")
    loaded = app_settings.read_app_settings(path)
    assert loaded is not None
    assert loaded.fan_mode == "overdrive"
    assert loaded.overdrive_mode == "max"
    assert app_settings.read_fan_mode(path) == "overdrive"
    assert app_settings.read_overdrive_mode(path) == "max"

    # Legacy file: fan_mode="max" + overdrive_mode="off" -> strictly "max" (NOT overdrive).
    path.write_text(json.dumps({"fan_mode": "max", "overdrive_mode": "off"}), encoding="utf-8")
    assert app_settings.read_fan_mode(path) == "max"
    assert app_settings.read_overdrive_mode(path) == "off"

    # Unified file: fan_mode="overdrive" without overdrive_mode -> overdrive_mode="max".
    path.write_text(json.dumps({"fan_mode": "overdrive", "port": 8000}), encoding="utf-8")
    assert app_settings.read_fan_mode(path) == "overdrive"
    assert app_settings.read_overdrive_mode(path) == "max"

    # Legacy balanced sub-mode is preserved across write_fan_mode("overdrive").
    path.write_text(json.dumps({"overdrive_mode": "balanced", "custom": 1}), encoding="utf-8")
    assert app_settings.write_fan_mode("overdrive", path=path) == "overdrive"
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["fan_mode"] == "overdrive"
    assert raw["overdrive_mode"] == "balanced"
    assert raw["custom"] == 1

    # Dropping back to "max" clears legacy overdrive_mode to "off" so round-trip stays "max".
    assert app_settings.write_fan_mode("max", path=path) == "max"
    assert app_settings.read_fan_mode(path) == "max"
    assert app_settings.read_overdrive_mode(path) == "off"

    # write_overdrive_mode keeps raw fan_mode untouched for backwards compat.
    path.write_text(json.dumps({"fan_mode": "smart"}), encoding="utf-8")
    assert app_settings.write_overdrive_mode("max", path=path) == "max"
    raw2 = json.loads(path.read_text(encoding="utf-8"))
    assert raw2["fan_mode"] == "smart"
    assert raw2["overdrive_mode"] == "max"

    # Invalid fan_mode fails closed on read and raises strictly on write.
    path.write_text(json.dumps({"fan_mode": "warp-speed"}), encoding="utf-8")
    assert app_settings.read_fan_mode(path) == FAN_MODE_DEFAULT
    with pytest.raises(ValueError, match="invalid fan mode"):
        app_settings.write_fan_mode("warp-speed", path=path)


# ---------------------------------------------------------------------------
# 2. EMA smoothing, >= 97 C hard raw spike cap, and non-latching auto-recovery
# ---------------------------------------------------------------------------


def test_ema_smooths_single_sample_spikes_and_97c_raw_trips_immediately() -> None:
    assert math.isclose(TEMP_EMA_ALPHA, 0.3, rel_tol=1e-6)
    assert math.isclose(TEMP_HARD_SPIKE_RELEASE_C, 97.0, rel_tol=1e-6)

    fan_cmds: list[str | int] = []
    restores: list[str] = []
    pctrl = _StubPowerMode(supported=True)
    gov = _make_governor(fan_cmds=fan_cmds, restore_events=restores, power_ctrl=pctrl)

    # Baseline 76 C -> normal.
    assert gov.evaluate_temperature(76.0, now=10.0) == GUARD_STATE_NORMAL
    assert pctrl.active is True

    # Single noisy spike to 86 C -> EMA = 0.3*86 + 0.7*76 = 79.0 C -> stays normal.
    assert gov.evaluate_temperature(86.0, now=12.0) == GUARD_STATE_NORMAL
    assert gov.health_payload(refresh_if_stale=False)["die_temp_ema_c"] == 79.0

    # Single noisy spike to 94 C (< 97 C hard cap) -> EMA = 0.3*94 + 0.7*79 = 83.5 C -> stays normal.
    assert gov.evaluate_temperature(94.0, now=14.0) == GUARD_STATE_NORMAL
    assert restores == []

    # Cool back down for a tick, then hit >= 97.0 C raw spike -> immediate emergency_released!
    assert gov.evaluate_temperature(74.0, now=16.0) == GUARD_STATE_NORMAL
    assert gov.evaluate_temperature(97.2, now=18.0) == GUARD_STATE_EMERGENCY_RELEASED
    assert pctrl.active is False
    assert fan_cmds[-1] == "max"
    assert restores == ["overtemp_emergency"]

    payload = gov.health_payload(refresh_if_stale=False)
    assert payload["emergency_cause"] == "overtemp_emergency"
    assert payload["fans_pinned_max"] is True
    assert payload["guard_level"] == "high_power_paused_max_fans"
    assert "apple's defaults" not in payload["guard_status_label"].lower()
    assert "max" in payload["guard_status_label"].lower()
    assert payload["last_transition"]["cause"] == "hard_spike_emergency"
    assert payload["last_transition"]["to"] == GUARD_STATE_EMERGENCY_RELEASED
    assert payload["clock_control"] == CLOCK_CONTROL_READ_ONLY


def test_overtemp_emergency_auto_recovers_after_30s_continuous_below_80c() -> None:
    assert math.isclose(EMERGENCY_RECOVERY_HOLD_S, 30.0, rel_tol=1e-6)

    fan_cmds: list[str | int] = []
    restores: list[str] = []
    pctrl = _StubPowerMode(supported=True)
    clock_box = [0.0]
    pressure_box = ["heavy"]
    gov = _make_governor(
        fan_cmds=fan_cmds,
        restore_events=restores,
        power_ctrl=pctrl,
        clock_box=clock_box,
        pressure_box=pressure_box,
    )

    # Sustained 94 C trips EMA >= 93 C emergency cutoff.
    clock_box[0] = 0.0
    assert gov.evaluate_temperature(94.0, now=0.0) == GUARD_STATE_EMERGENCY_RELEASED
    assert fan_cmds == ["max"]
    assert pctrl.active is False

    # Still hot (82 C >= 80 C): countdown not started.
    clock_box[0] = 5.0
    assert gov.evaluate_temperature(82.0, now=5.0) == GUARD_STATE_EMERGENCY_RELEASED
    h_hot = gov.health_payload(refresh_if_stale=False)
    assert h_hot["recovery_countdown_s"] is None
    assert h_hot["fans_pinned_max"] is True
    assert h_hot["thermal_pressure"] == "heavy"
    assert "apple's defaults" not in h_hot["guard_status_label"].lower()

    # Drops to 79.0 C at t=10 -> starts 30.0 s countdown.
    clock_box[0] = 10.0
    assert gov.evaluate_temperature(79.0, now=10.0) == GUARD_STATE_EMERGENCY_RELEASED
    assert gov.health_payload(refresh_if_stale=False)["recovery_countdown_s"] == 30.0

    # At t=39.0 (29s elapsed < 30s) -> still in emergency_released with 1.0 s left.
    clock_box[0] = 39.0
    assert gov.evaluate_temperature(79.0, now=39.0) == GUARD_STATE_EMERGENCY_RELEASED
    assert gov.health_payload(refresh_if_stale=False)["recovery_countdown_s"] == 1.0

    # Brief blip to 80.0 C (not strictly < 80.0 C) resets the continuous timer!
    clock_box[0] = 39.5
    assert gov.evaluate_temperature(80.0, now=39.5) == GUARD_STATE_EMERGENCY_RELEASED
    assert gov.health_payload(refresh_if_stale=False)["recovery_countdown_s"] is None

    # Restart cool hold at t=40.0; even at t=69.9 still latched.
    clock_box[0] = 40.0
    assert gov.evaluate_temperature(78.5, now=40.0) == GUARD_STATE_EMERGENCY_RELEASED
    clock_box[0] = 69.9
    assert gov.evaluate_temperature(78.5, now=69.9) == GUARD_STATE_EMERGENCY_RELEASED

    # At t=70.0 (30.0 s continuous < 80.0 C) -> auto-recovers cleanly to step_down_floor!
    clock_box[0] = 70.0
    pressure_box[0] = "nominal"
    assert gov.evaluate_temperature(78.5, now=70.0) == GUARD_STATE_STEP_DOWN_FLOOR
    assert gov.active_tier == ACTIVE_TIER_FLOOR
    h_rec = gov.health_payload(refresh_if_stale=False)
    assert h_rec["emergency_cause"] is None
    assert h_rec["recovery_countdown_s"] is None
    assert h_rec["guard_level"] == "stepped_down"
    assert h_rec["last_transition"]["from"] == GUARD_STATE_EMERGENCY_RELEASED
    assert h_rec["last_transition"]["to"] == GUARD_STATE_STEP_DOWN_FLOOR
    assert h_rec["last_transition"]["cause"] == "overtemp_auto_recovery"

    # Next cool tick promotes cleanly from step_down_floor -> normal & re-enables High Power!
    clock_box[0] = 72.0
    assert gov.evaluate_temperature(78.0, now=72.0) == GUARD_STATE_NORMAL
    assert gov.active_tier == ACTIVE_TIER_MAX
    assert pctrl.active is True
    h_norm = gov.health_payload(refresh_if_stale=False)
    assert h_norm["guard_level"] == "nominal"
    assert h_norm["high_power_mode_active"] is True
    assert h_norm["reason"] is None

    # Verify a subsequent overtemp emergency fires on_restore again (not permanently suppressed).
    clock_box[0] = 80.0
    assert gov.evaluate_temperature(98.0, now=80.0) == GUARD_STATE_EMERGENCY_RELEASED
    assert restores == ["overtemp_emergency", "overtemp_emergency"]

    # Clean shutdown returns fans to auto.
    gov.stop(reason="shutdown")
    assert fan_cmds[-1] == "auto"


def test_sensor_failure_restores_auto_and_auto_recovers_after_10s_valid_reads() -> None:
    fan_cmds: list[str | int] = []
    pctrl = _StubPowerMode(supported=True)
    clock_box = [0.0]
    gov = _make_governor(fan_cmds=fan_cmds, power_ctrl=pctrl, clock_box=clock_box)

    assert gov.evaluate_temperature(65.0, now=0.0) == GUARD_STATE_NORMAL
    assert fan_cmds == ["max"]

    # Missing > 10s -> emergency_released (sensor_failure) restores fans to auto.
    assert gov.evaluate_temperature(None, now=1.0) == GUARD_STATE_NORMAL
    assert gov.evaluate_temperature(None, now=11.5) == GUARD_STATE_EMERGENCY_RELEASED
    assert fan_cmds[-1] == "auto"
    h_fail = gov.health_payload(refresh_if_stale=False)
    assert h_fail["emergency_cause"] == "sensor_failure"
    assert h_fail["fans_pinned_max"] is False
    assert h_fail["guard_level"] == "tripped"
    assert "apple's defaults" in h_fail["guard_status_label"].lower()

    # Single valid reading at t=20 starts 10s timer; must NOT reassert max yet.
    clock_box[0] = 20.0
    assert gov.evaluate_temperature(66.0, now=20.0) == GUARD_STATE_EMERGENCY_RELEASED
    assert fan_cmds[-1] == "auto"
    assert gov.health_payload(refresh_if_stale=False)["recovery_countdown_s"] == 10.0

    # At t=29.0 still waiting.
    clock_box[0] = 29.0
    assert gov.evaluate_temperature(66.0, now=29.0) == GUARD_STATE_EMERGENCY_RELEASED
    assert fan_cmds[-1] == "auto"

    # At t=30.0 (10s continuous valid reads) -> cleanly recovers to normal!
    clock_box[0] = 30.0
    assert gov.evaluate_temperature(66.0, now=30.0) == GUARD_STATE_NORMAL
    assert fan_cmds[-1] == "max"
    assert pctrl.active is True
    assert gov.health_payload(refresh_if_stale=False)["last_transition"]["cause"] == "sensor_auto_recovery"


def test_sustained_ramp_steps_down_mid_floor_emergency_under_ema() -> None:
    gov = _make_governor()
    assert gov.evaluate_temperature(75.0, now=0.0) == GUARD_STATE_NORMAL

    seen: list[str] = []
    t = 2.0
    for _ in range(25):
        state = gov.evaluate_temperature(94.5, now=t)
        if not seen or seen[-1] != state:
            seen.append(state)
        t += 2.0
    assert seen == [
        GUARD_STATE_NORMAL,
        GUARD_STATE_STEP_DOWN_MID,
        GUARD_STATE_STEP_DOWN_FLOOR,
        GUARD_STATE_EMERGENCY_RELEASED,
    ]


# ---------------------------------------------------------------------------
# 3. Lock-free active_pacing_delay_ms() & opt-in stepped thermal modulator
# ---------------------------------------------------------------------------


def test_pacing_default_off_and_manual_override_lock_free() -> None:
    assert active_pacing_delay_ms() == 0.0
    gov = _make_governor(env={})
    payload = gov.health_payload(refresh_if_stale=False)
    assert payload["pacing_enabled"] is False
    assert payload["pacing_delay_ms"] == 0.0
    assert payload["pacing_engaged_count"] == 0
    assert payload["clock_control"] == "read_only_os_managed"

    # Even when hot, pacing stays 0.0 when opt-in env is OFF.
    gov.evaluate_temperature(91.0, now=1.0, thermal_pressure="heavy")
    assert gov.pacing_delay_ms() == 0.0
    assert active_pacing_delay_ms() == 0.0

    # Manual set_pacing_delay_ms clamps to [0.0, 250.0] and rejects NaN/negatives.
    assert gov.set_pacing_delay_ms(6.5) == 6.5
    assert gov.pacing_delay_ms() == 6.5
    assert active_pacing_delay_ms() == 6.5
    assert gov.set_pacing_delay_ms(999.0) == 250.0
    assert active_pacing_delay_ms() == 250.0
    assert gov.set_pacing_delay_ms(float("nan")) == 0.0
    assert active_pacing_delay_ms() == 0.0
    assert gov.set_pacing_delay_ms(-5.0) == 0.0
    assert active_pacing_delay_ms() == 0.0

    # Passive mode="off" governor never hijacks an active governor's pacing value.
    gov.set_pacing_delay_ms(4.0)
    passive = _make_governor(mode=OVERDRIVE_MODE_OFF, env={})
    passive.evaluate_temperature(70.0, now=2.0)
    assert active_pacing_delay_ms() == 4.0

    # Stopping the owning governor clears active_pacing_delay_ms() back to 0.0.
    gov.stop(reason="test_done")
    assert gov.pacing_delay_ms() == 0.0
    assert active_pacing_delay_ms() == 0.0


def test_stepped_thermal_pacing_env_opt_in_ramps_and_releases_immediately() -> None:
    env = {
        "MTPLX_OVERDRIVE_THERMAL_PACING": "1",
        "MTPLX_OVERDRIVE_TARGET_TEMP_C": "82.0",
        "MTPLX_OVERDRIVE_TARGET_GPU_W": "28.0",
        "MTPLX_OVERDRIVE_MAX_PACE_MS": "18.0",
    }
    gov = _make_governor(env=env, temp_ema_alpha=1.0)
    assert gov.health_payload(refresh_if_stale=False)["pacing_enabled"] is True

    # Cool (76 C, nominal, 20 W) -> 0.0 ms.
    gov.evaluate_temperature(76.0, now=0.0, gpu_power_w=20.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 0.0
    assert active_pacing_delay_ms() == 0.0

    # Rung 1 at target (82 C) -> 2.0 ms.
    gov.evaluate_temperature(82.0, now=2.0, gpu_power_w=24.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 2.0
    assert active_pacing_delay_ms() == 2.0

    # Rung 2 at +3 C (85 C) -> 6.0 ms.
    gov.evaluate_temperature(85.0, now=4.0, gpu_power_w=26.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 6.0

    # Rung 3 at +6 C (88 C) -> 12.0 ms.
    gov.evaluate_temperature(88.0, now=6.0, gpu_power_w=26.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 12.0

    # Rung 4 at +9 C (91 C) -> 18.0 ms (max_pace_ms).
    gov.evaluate_temperature(91.0, now=8.0, gpu_power_w=26.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 18.0
    assert active_pacing_delay_ms() == 18.0

    # Cooled to target - 4 C (78.0 C) with cool power -> releases IMMEDIATELY to 0.0 ms!
    gov.evaluate_temperature(78.0, now=10.0, gpu_power_w=20.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 0.0
    assert active_pacing_delay_ms() == 0.0

    # Power-cap trigger: cool temp (77 C) but GPU power 36 W (+8 W over 28 W) -> rung 3 (12.0 ms).
    gov.evaluate_temperature(77.0, now=12.0, gpu_power_w=36.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 12.0

    # Proactive mTPL=1 moderate trigger at warm 80 C -> rung 1 (2.0 ms).
    gov.evaluate_temperature(75.0, now=14.0, gpu_power_w=18.0, thermal_pressure="nominal")
    assert gov.pacing_delay_ms() == 0.0
    gov.evaluate_temperature(80.0, now=16.0, gpu_power_w=20.0, thermal_pressure="moderate")
    assert gov.pacing_delay_ms() == 2.0

    health = gov.health_payload(refresh_if_stale=False)
    assert health["pacing_enabled"] is True
    assert health["pacing_delay_ms"] == 2.0
    assert health["pacing_engaged_count"] == 6

    gov.stop()
    assert active_pacing_delay_ms() == 0.0


# ---------------------------------------------------------------------------
# 4. MaxSession 60s re-assert, reload lease handoff, sudo -n ordering
# ---------------------------------------------------------------------------


def test_max_session_background_reassert_and_clean_stop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "max-active.json"
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", marker)
    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {"available": True, "selected": {"kind": "thermalforge", "path": "/fake/thermalforge"}},
    )
    monkeypatch.setattr(thermal, "_spawn_thermal_sidecar", lambda _tok=None: None)

    reassert_event = threading.Event()
    calls: list[dict[str, Any]] = []

    def fake_set_verified(profile: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"profile": profile, "kwargs": kwargs})
        if len(calls) >= 3:
            reassert_event.set()
        return {"ok": True, "profile": profile, "set_result": {"ok": True}}

    restores: list[str] = []
    monkeypatch.setattr(thermal, "set_thermal_profile_verified", fake_set_verified)
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_k: (restores.append("auto") or {"ok": True}),
    )

    assert thermal.MAX_SESSION_REASSERT_INTERVAL_S == 60.0
    session = thermal.MaxSession(
        require_actual_ramp=True,
        reassert_interval_s=0.02,
        reassert_settle_seconds=0.0,
    )
    try:
        assert session.start() is True
        assert session.owner_token is not None
        assert reassert_event.wait(timeout=2.0), "MaxSession background re-assert did not fire"
        assert session.reassert_count >= 2
        # Verify initial ramp required actual RPM, re-asserts use require_actual_ramp=False (never watch).
        assert calls[0]["kwargs"]["require_actual_ramp"] is True
        assert calls[1]["kwargs"]["require_actual_ramp"] is False
    finally:
        res = session.stop()

    assert res["ok"] is True
    assert restores == ["auto"]
    count_after_stop = len(calls)
    # No thread left alive and reassert_once is a safe no-op after stop.
    assert session._reassert_thread is None
    assert session.reassert_once()["skipped"] is True
    assert len(calls) == count_after_stop


def test_max_session_reassert_skips_when_owner_token_changed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "max-active.json"
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", marker)
    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {"available": True, "selected": {"kind": "thermalforge", "path": "/fake/thermalforge"}},
    )
    monkeypatch.setattr(thermal, "_spawn_thermal_sidecar", lambda _tok=None: None)
    calls: list[str] = []
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **_k: (calls.append(profile) or {"ok": True}),
    )
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_k: {"ok": True},
    )

    session = thermal.MaxSession(reassert_interval_s=0.0)
    assert session.start() is True
    assert len(calls) == 1

    # Simulate newer daemon replacing max-active.json with its own owner_token.
    marker.write_text(json.dumps({"pid": 999999, "owner_token": "newer-lease"}), encoding="utf-8")
    skipped = session.reassert_once()
    assert skipped == {"ok": True, "skipped": True, "reason": "max_owner_changed"}
    assert len(calls) == 1

    stop_res = session.stop()
    assert stop_res["skipped"] is True
    assert stop_res["reason"] == "max_owner_changed"


def test_reload_lease_handoff_prevents_double_auto_reset_and_expires_safely(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    marker = tmp_path / "max-active.json"
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", marker)
    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {"available": True, "selected": {"kind": "thermalforge", "path": "/fake/thermalforge"}},
    )
    monkeypatch.setattr(thermal, "_spawn_thermal_sidecar", lambda _tok=None: None)
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **_k: {"ok": True, "profile": profile, "set_result": {"ok": True}},
    )
    restore_calls: list[str] = []
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_k: (restore_calls.append("auto") or {"ok": True}),
    )

    # Start old MaxSession + old OverdriveGovernor pinned at max.
    session = thermal.MaxSession(reassert_interval_s=0.0)
    assert session.start() is True
    old_token = session.owner_token
    assert old_token is not None

    gov_fan_cmds: list[str | int] = []
    gov = _make_governor(fan_cmds=gov_fan_cmds, marker_path=marker)
    assert gov.evaluate_temperature(65.0, now=1.0) == GUARD_STATE_NORMAL
    assert gov_fan_cmds == ["max"]

    # Arm reload handoff for an overdrive successor (grace capped at 60s).
    armed = thermal.arm_max_reload_handoff(
        next_mode="overdrive",
        grace_seconds=120.0,
        marker_path=marker,
    )
    assert armed["ok"] is True
    assert armed["grace_seconds"] == thermal.MAX_RELOAD_HANDOFF_GRACE_S
    assert thermal.has_active_reload_handoff(marker_path=marker) is True

    # 1. Old OverdriveGovernor.stop() preserves max fans (no "auto" write!).
    gov.stop(reason="reload")
    assert gov_fan_cmds == ["max"]

    # 2. Old MaxSession.stop() skips restore and keeps marker armed for crash safety.
    stop_res = session.stop()
    assert stop_res == {"ok": True, "skipped": True, "reason": "reload_handoff_active"}
    assert restore_calls == []
    assert marker.exists()

    # 3. Sidecar defers restore while reload_handoff is active.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        thermal_sidecar,
        "_restore_fans",
        lambda _b: (_ for _ in ()).throw(AssertionError("must defer while handoff active")),
    )
    assert thermal_sidecar._restore_owned_fans("/fake/thermalforge", str(marker), old_token) == 0
    assert marker.exists()

    # 4. Successor check_and_recover_stale_max() sees dead PID + active handoff -> skips auto!
    stale_data = json.loads(marker.read_text(encoding="utf-8"))
    stale_data["pid"] = 999_999_999
    marker.write_text(json.dumps(stale_data), encoding="utf-8")
    rec = thermal.check_and_recover_stale_max()
    assert rec["recovered"] is False
    assert rec["handoff_preserved"] is True
    assert restore_calls == []

    # 5. Once handoff expires, check_and_recover_stale_max() restores auto safely!
    expired = json.loads(marker.read_text(encoding="utf-8"))
    expired["reload_handoff"]["expires_at"] = time.time() - 1.0
    marker.write_text(json.dumps(expired), encoding="utf-8")
    assert thermal.has_active_reload_handoff(marker_path=marker) is False
    rec_after = thermal.check_and_recover_stale_max()
    assert rec_after["recovered"] is True
    assert restore_calls == ["auto"]
    assert not marker.exists()

    # Validation guards on arm_max_reload_handoff / clear_max_reload_handoff.
    with pytest.raises(ValueError):
        thermal.arm_max_reload_handoff(next_mode="default", marker_path=marker)
    tok = thermal.arm_max_reload_handoff(next_mode="max", grace_seconds=10.0, marker_path=marker)["token"]
    assert thermal.clear_max_reload_handoff(handoff_token="wrong", marker_path=marker) is False
    assert thermal.clear_max_reload_handoff(handoff_token=tok, marker_path=marker) is True
    assert not marker.exists()


def test_sudo_n_always_precedes_unprivileged_thermalforge_cli(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Even when a socket file path exists on disk, CLI candidates put sudo -n FIRST.
    fake_sock = tmp_path / "thermalforge.sock"
    fake_sock.write_text("", encoding="utf-8")
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", str(fake_sock))
    tool = {"kind": "thermalforge", "path": "/Users/test/.mtplx/bin/thermalforge"}

    for profile, verb in (("max", "max"), ("performance", "max"), ("silent", "auto")):
        cmds = thermal._profile_command_candidates(tool, profile)
        assert cmds == [
            ["sudo", "-n", "/Users/test/.mtplx/bin/thermalforge", verb],
            ["/Users/test/.mtplx/bin/thermalforge", verb],
        ]

    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {"available": True, "selected": tool, "instructions": ""},
    )
    dry = thermal.set_fan_rpm(5500, dry_run=True)
    assert dry["ok"] is True
    assert dry["command"] == ["sudo", "-n", "/Users/test/.mtplx/bin/thermalforge", "set", "5500"]


# ---------------------------------------------------------------------------
# 5. MTPLX_THERMALFORGE_FORBID_LIVE=1 hard fail-closed guard everywhere
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("truthy", ["1", "true", "TRUE", "yes", "Yes", "on", " ON "])
def test_forbid_live_blocks_every_thermalforge_sudo_and_socket_call(
    monkeypatch: pytest.MonkeyPatch, truthy: str
) -> None:
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", truthy)
    assert thermal.is_live_thermalforge_forbidden() is True

    spawned: list[Any] = []

    def spy_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        spawned.append(("run", cmd))
        raise AssertionError(f"subprocess.run must never be called under FORBID_LIVE: {cmd!r}")

    def spy_popen(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        spawned.append(("popen", cmd))
        raise AssertionError(f"subprocess.Popen must never be called under FORBID_LIVE: {cmd!r}")

    def spy_socket(*args: Any, **kwargs: Any) -> Any:
        spawned.append(("socket", args))
        raise AssertionError("socket.socket must never open under FORBID_LIVE")

    monkeypatch.setattr(subprocess, "run", spy_run)
    monkeypatch.setattr(subprocess, "Popen", spy_popen)
    monkeypatch.setattr(thermal.subprocess, "run", spy_run)
    monkeypatch.setattr(thermal.subprocess, "Popen", spy_popen)
    monkeypatch.setattr(overdrive.subprocess, "run", spy_run)
    monkeypatch.setattr(thermal_sidecar.subprocess, "run", spy_run)
    monkeypatch.setattr(thermal.socket, "socket", spy_socket)
    monkeypatch.setattr(overdrive.sys, "platform", "darwin")

    # mtplx.thermal entry points
    r_prof = thermal.set_thermal_profile("max")
    assert r_prof["ok"] is False and r_prof["forbidden"] is True
    r_ver = thermal.set_thermal_profile_verified("performance")
    assert r_ver["ok"] is False and r_ver["forbidden"] is True
    r_rest = thermal.restore_thermal_profile_verified()
    assert r_rest["ok"] is False and r_rest["forbidden"] is True
    r_rpm = thermal.set_fan_rpm(4500)
    assert r_rpm["ok"] is False and r_rpm["forbidden"] is True
    r_probe = thermal._run_probe(["sudo", "-n", "/Users/test/.mtplx/bin/thermalforge", "max"])
    assert r_probe["ok"] is False and r_probe["forbidden"] is True
    r_probe2 = thermal._run_probe(["/Users/test/.mtplx/bin/thermalforge", "auto"])
    assert r_probe2["ok"] is False and r_probe2["forbidden"] is True
    r_stream = thermal._run_streaming(["sudo", "-n", "thermalforge", "max"])
    assert r_stream["ok"] is False and r_stream["forbidden"] is True
    r_open = thermal.open_thermalforge_app()
    assert r_open["ok"] is False and r_open["forbidden"] is True
    assert thermal._daemon_socket_send("max") is None
    assert thermal._daemon_socket_send("auto") is None
    assert thermal._spawn_thermal_sidecar("tok") is None

    # mtplx.overdrive entry points
    assert overdrive._default_fan_setter("max") is False
    assert overdrive._default_fan_setter("auto") is False
    assert overdrive._default_fan_setter(5000) is False
    assert overdrive._read_thermalforge_telemetry() is None
    pm = PowerModeController(recover_on_init=False)
    assert pm._apply_pmset_ac_powermode_locked(2) is False
    assert "MTPLX_THERMALFORGE_FORBID_LIVE" in (pm.last_error or "")

    # mtplx.thermal_sidecar entry point
    ok, detail = thermal_sidecar._restore_fans("/Users/test/.mtplx/bin/thermalforge")
    assert ok is False
    assert "MTPLX_THERMALFORGE_FORBID_LIVE" in detail

    assert spawned == []


# ---------------------------------------------------------------------------
# 6. Structured fan-control JSONL audit log (~/.mtplx/logs/thermal-control.log)
# ---------------------------------------------------------------------------


def test_audit_log_skips_default_path_under_forbid_live_and_writes_redirected_jsonl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("MTPLX_THERMAL_CONTROL_LOG", raising=False)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")

    default_log = tmp_path / ".mtplx" / "logs" / "thermal-control.log"
    # Default path skipped under FORBID_LIVE=1.
    wrote_default = thermal.append_thermal_control_log(
        caller="test",
        action="max",
        use_sudo=True,
        rc=0,
        rpm_before=2317,
        rpm_after=7826,
        temp_c=74.25,
        mode_after="manual",
    )
    assert wrote_default is False
    assert not default_log.exists()

    # Redirected via env var writes exact single-line JSONL schema even when FORBID_LIVE=1.
    test_log = tmp_path / "audit" / "thermal-control.log"
    monkeypatch.setenv("MTPLX_THERMAL_CONTROL_LOG", str(test_log))
    wrote_redirected = thermal.append_thermal_control_log(
        caller="thermal.set_thermal_profile_verified",
        action="max",
        use_sudo=True,
        rc=0,
        rpm_before=2317,
        rpm_after=7826,
        temp_c=74.256,
        mode_after="manual",
    )
    assert wrote_redirected is True
    lines = test_log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert set(row.keys()) == {
        "ts_utc",
        "caller",
        "action",
        "use_sudo",
        "rc",
        "rpm_before",
        "rpm_after",
        "temp_c",
        "mode_after",
    }
    assert row["ts_utc"].endswith("Z")
    assert row["caller"] == "thermal.set_thermal_profile_verified"
    assert row["action"] == "max"
    assert row["use_sudo"] is True
    assert row["rc"] == 0
    assert row["rpm_before"] == 2317
    assert row["rpm_after"] == 7826
    assert row["temp_c"] == 74.26
    assert row["mode_after"] == "manual"


def test_audit_log_emits_single_record_per_verified_mutation_and_sidecar(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Exercise mocked mutation path with FORBID_LIVE temporarily disabled and all
    # subprocess/socket hooks mocked to guarantee zero live hardware contact.
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "0")
    audit_log = tmp_path / "thermal-control.log"
    monkeypatch.setenv("MTPLX_THERMAL_CONTROL_LOG", str(audit_log))
    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {"available": True, "selected": {"kind": "thermalforge", "path": "/fake/thermalforge"}},
    )
    monkeypatch.setattr(thermal, "_daemon_socket_send", lambda *a, **k: None)
    monkeypatch.setattr(thermal_sidecar, "_daemon_socket_send", lambda *a, **k: None)
    monkeypatch.setattr(
        thermal,
        "_run_probe",
        lambda cmd, **_k: {"command": cmd, "returncode": 0, "stdout": "", "stderr": "", "ok": True},
    )
    summaries = iter(
        [
            {
                "ok": True,
                "min_rpm": 2317,
                "max_rpm": 2320,
                "fans": [{"mode": "auto", "actual_rpm": 2320, "target_rpm": 2317, "max_capacity_rpm": 7826}],
            },
            {
                "ok": True,
                "min_rpm": 7826,
                "max_rpm": 7826,
                "target_min_rpm": 7826,
                "target_max_rpm": 7826,
                "actual_min_rpm": 7826,
                "actual_max_rpm": 7826,
                "fans": [{"mode": "max", "actual_rpm": 7826, "target_rpm": 7826, "max_capacity_rpm": 7826}],
            },
            {
                "ok": True,
                "min_rpm": 2317,
                "max_rpm": 2400,
                "fans": [{"mode": "auto", "actual_rpm": 2400, "target_rpm": 2317, "max_capacity_rpm": 7826}],
            },
        ]
    )
    monkeypatch.setattr(thermal, "fan_summary", lambda: next(summaries))

    res_max = thermal.set_thermal_profile_verified("performance", settle_seconds=0.0)
    assert res_max["ok"] is True

    res_auto = thermal.restore_thermal_profile_verified(settle_timeout_s=0.0)
    assert res_auto["ok"] is True

    # Sidecar mocked restore also writes one JSONL record.
    monkeypatch.setattr(thermal_sidecar, "wait_for_auto_fans", lambda **_k: True)
    monkeypatch.setattr(
        thermal_sidecar.subprocess,
        "run",
        lambda cmd, **_k: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    ok_sc, _ = thermal_sidecar._restore_fans("/fake/thermalforge")
    assert ok_sc is True

    rows = [json.loads(line) for line in audit_log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["caller"] == "thermal.set_thermal_profile_verified"
    assert rows[0]["action"] == "max"
    assert rows[0]["use_sudo"] is True
    assert rows[0]["rpm_before"] == 2320
    assert rows[0]["rpm_after"] == 7826
    assert rows[0]["mode_after"] == "manual"

    assert rows[1]["caller"] == "thermal.restore_thermal_profile_verified"
    assert rows[1]["action"] == "auto"
    assert rows[1]["use_sudo"] is True
    assert rows[1]["rpm_after"] == 2400
    assert rows[1]["mode_after"] == "auto"

    assert rows[2]["caller"] == "thermal_sidecar"
    assert rows[2]["action"] == "auto"
    assert rows[2]["use_sudo"] is True
    assert rows[2]["rc"] == 0
    assert rows[2]["mode_after"] == "auto"
