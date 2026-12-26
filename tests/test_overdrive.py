"""Unit and read-only hardware tests for mtplx.overdrive and server wiring."""

from __future__ import annotations

import json
import math
import plistlib
import struct
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import overdrive
from mtplx.overdrive import (
    ACTIVE_TIER_CHOICES,
    ACTIVE_TIER_FLOOR,
    ACTIVE_TIER_MAX,
    ACTIVE_TIER_MID,
    ACTIVE_TIER_STOCK,
    CHASSIS_CLASSES,
    CHASSIS_DESKTOP_STUDIO_MINI,
    CHASSIS_MACBOOK_AIR,
    CHASSIS_MACBOOK_PRO,
    CHASSIS_UNKNOWN,
    CONTROL_MODE_TELEMETRY_ONLY,
    CONTROL_MODE_THERMAL_HEADROOM,
    GUARD_STATE_ACTIVE,
    GUARD_STATE_CHOICES,
    GUARD_STATE_CLTM_CLAMPED,
    GUARD_STATE_EMERGENCY_RELEASED,
    GUARD_STATE_INACTIVE,
    GUARD_STATE_NORMAL,
    GUARD_STATE_OFF,
    OVERDRIVE_MODE_BALANCED,
    OVERDRIVE_MODE_CHOICES,
    OVERDRIVE_MODE_MAX,
    OVERDRIVE_MODE_OFF,
    GPUPStateTable,
    OverdriveGovernor,
    PowerModeController,
    ThermalTelemetry,
    _compute_weighted_gpu_freq_mhz,
    detect_chassis_class,
    discover_gpu_pstates,
    normalize_overdrive_mode,
    parse_pmset_ac_powermode,
    parse_voltage_states_bytes,
    read_thermal_telemetry,
    resolve_overdrive_mode,
    sample_gpu_freq_mhz,
)


@pytest.fixture(autouse=True)
def _isolate_live_fan_controls(monkeypatch, tmp_path):
    """Isolate unit tests from the host thermalforge-max.lock and FORBID_LIVE wrapper
    while forbidding unmocked thermalforge/pmset mutation commands."""
    monkeypatch.setenv("MTPLX_FAN_LOCK_PATH", str(tmp_path / "no-fan.lock"))
    monkeypatch.setenv("MTPLX_THERMAL_CONTROL_LOG", str(tmp_path / "thermal-control.log"))
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "0")


@pytest.fixture(autouse=True)
def _a_cool_mac(monkeypatch):
    """The governor reads macOS's live heat level; a hot Mac must not fail these tests."""
    monkeypatch.setattr("mtplx.overdrive._read_cached_thermal_pressure", lambda: "nominal")


def _pack_voltage_states(entries: list[tuple[int, int]]) -> bytes:
    return b"".join(struct.pack("<II", freq, volt) for freq, volt in entries)


def _make_m5_table() -> GPUPStateTable:
    raw = _pack_voltage_states(
        [
            (0, 125),
            (338_000_000, 605),
            (486_000_000, 655),
            (636_000_000, 680),
            (796_000_000, 735),
            (888_000_000, 745),
            (988_000_000, 785),
            (1_084_000_000, 810),
            (1_182_000_000, 830),
            (1_278_000_000, 865),
            (1_374_000_000, 905),
            (1_470_000_000, 950),
            (1_578_000_000, 1025),
            (1_620_000_000, 1065),
        ]
    )
    return parse_voltage_states_bytes(raw)


class _StubPowerModeController(PowerModeController):
    def __init__(self, *, supported: bool = True) -> None:
        super().__init__()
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


def _make_telemetry(
    temp_c: float | None = 45.0,
    *,
    fan_rpm: int | None = 0,
    fan_count: int | None = 2,
    fan_min_rpm: int | None = 2317,
    fan_max_rpm: int | None = 7826,
) -> ThermalTelemetry:
    return ThermalTelemetry(
        die_temp_c=temp_c,
        fan_rpm=fan_rpm,
        fan_count=fan_count,
        fan_min_rpm=fan_min_rpm,
        fan_max_rpm=fan_max_rpm,
        fan_mode="auto",
        temp_sensor="TCMb" if temp_c is not None else None,
        source="stub",
    )


# ---------------------------------------------------------------------------
# 1. Dynamic voltage-states9 binary parsing (M1 through M5 + malformed)
# ---------------------------------------------------------------------------


def test_parse_voltage_states_m1_without_leading_zero():
    # M1 GPU DVFS table (6 active states, no leading (0, mv) entry).
    raw = _pack_voltage_states(
        [
            (396_000_000, 565),
            (528_000_000, 610),
            (720_000_000, 675),
            (924_000_000, 760),
            (1_128_000_000, 860),
            (1_278_000_000, 960),
        ]
    )
    table = parse_voltage_states_bytes(raw)
    assert table.available is True
    assert len(table.pstates) == 6
    assert table.as_pairs() == [
        (396, 565),
        (528, 610),
        (720, 675),
        (924, 760),
        (1128, 860),
        (1278, 960),
    ]
    assert table.max_freq_mhz == 1278
    assert table.floor_freq_mhz == 720
    assert table.mid_freq_mhz == 924
    assert table.pstates[0].index == 1
    assert table.pstates[-1].index == 6


def test_parse_voltage_states_m2_table():
    raw = _pack_voltage_states(
        [
            (444_000_000, 575),
            (612_000_000, 625),
            (808_000_000, 690),
            (968_000_000, 750),
            (1_110_000_000, 815),
            (1_236_000_000, 880),
            (1_338_000_000, 945),
            (1_398_000_000, 1000),
        ]
    )
    table = parse_voltage_states_bytes(raw)
    assert table.available is True
    assert table.max_freq_mhz == 1398
    assert table.mid_freq_mhz == 1110  # 79.4% of 1398
    assert table.floor_freq_mhz in (612, 808)
    assert table.floor_freq_mhz < table.mid_freq_mhz < table.max_freq_mhz


def test_parse_voltage_states_m3_with_leading_zero():
    raw = _pack_voltage_states(
        [
            (0, 125),
            (338_000_000, 580),
            (618_000_000, 650),
            (796_000_000, 705),
            (924_000_000, 750),
            (1_056_000_000, 805),
            (1_152_000_000, 855),
            (1_266_000_000, 915),
            (1_338_000_000, 965),
            (1_398_000_000, 1020),
        ]
    )
    table = parse_voltage_states_bytes(raw)
    assert table.available is True
    assert len(table.pstates) == 9
    assert table.pstates[0].freq_mhz == 338
    assert table.max_freq_mhz == 1398
    assert table.mid_freq_mhz == 1056
    assert table.floor_freq_mhz in (618, 796)


def test_parse_voltage_states_m4_table():
    raw = _pack_voltage_states(
        [
            (0, 125),
            (338_000_000, 590),
            (498_000_000, 630),
            (668_000_000, 675),
            (848_000_000, 730),
            (956_000_000, 765),
            (1_068_000_000, 805),
            (1_170_000_000, 845),
            (1_280_000_000, 895),
            (1_398_000_000, 950),
            (1_500_000_000, 1005),
            (1_578_000_000, 1050),
        ]
    )
    table = parse_voltage_states_bytes(raw)
    assert table.available is True
    assert len(table.pstates) == 11
    assert table.max_freq_mhz == 1578
    assert table.mid_freq_mhz == 1280
    assert table.floor_freq_mhz == 668
    assert table.cltm_floor_freq_mhz == 668
    assert table.min_freq_mhz == 338


def test_parse_voltage_states_m5_max_exact_tiers():
    table = _make_m5_table()
    assert table.available is True
    assert len(table.pstates) == 13
    assert table.min_freq_mhz == 338
    assert table.floor_freq_mhz == 636
    assert table.cltm_floor_freq_mhz == 636
    assert table.mid_freq_mhz == 1278
    assert table.max_freq_mhz == 1620
    assert table.freq_for_state_name("OFF") == 0
    assert table.freq_for_state_name("P1") == 338
    assert table.freq_for_state_name("P3") == 636
    assert table.freq_for_state_name("P4") == 796
    assert table.freq_for_state_name("P9") == 1278
    assert table.freq_for_state_name("P13") == 1620
    assert table.freq_for_state_name("P15") is None  # unused padding slot


def test_parse_voltage_states_khz_unsorted_and_sentinel_voltage():
    # kHz representation, unsorted order, duplicate freq, 0xFFFFFFFF voltage sentinel.
    raw = _pack_voltage_states(
        [
            (1_200_000, 0xFFFFFFFF),
            (600_000, 700),
            (900_000, 820),
            (600_000, 710),
        ]
    )
    table = parse_voltage_states_bytes(raw)
    assert table.available is True
    assert table.as_pairs() == [(600, 700), (900, 820), (1200, 0)]
    assert table.floor_freq_mhz == 600
    assert table.mid_freq_mhz == 900
    assert table.max_freq_mhz == 1200


@pytest.mark.parametrize(
    "bad_raw",
    [
        b"",
        b"\x01\x02\x03",
        b"\x00" * 16,
        b"not-a-pstate-table",
        b"\xff" * 16,
        _pack_voltage_states([(1, 660), (1, 775), (1, 945)]),  # non-GPU placeholder rail
        _pack_voltage_states([(1_000_000_000, 999999)]),  # corrupt voltage
        None,
        "voltage-states9",
    ],
)
def test_parse_voltage_states_rejects_empty_and_malformed(bad_raw):
    table = parse_voltage_states_bytes(bad_raw)
    assert table.available is False
    assert table.pstates == ()
    assert table.floor_freq_mhz is None
    assert table.mid_freq_mhz is None
    assert table.max_freq_mhz is None


def test_discover_gpu_pstates_from_ioreg_plist_and_fallback():
    m5_bytes = _pack_voltage_states(
        [(0, 125), (400_000_000, 620), (800_000_000, 750), (1_200_000_000, 890), (1_500_000_000, 1020)]
    )
    plist_bytes = plistlib.dumps(
        [
            {
                "IORegistryEntryName": "Root",
                "IORegistryEntryChildren": [
                    {
                        "IORegistryEntryName": "pmgr",
                        "voltage-states9": m5_bytes,
                    }
                ],
            }
        ]
    )
    table = discover_gpu_pstates(ioreg_bytes=plist_bytes)
    assert table.available is True
    assert table.source_property == "voltage-states9"
    assert table.max_freq_mhz == 1500
    assert table.mid_freq_mhz == 1200
    assert table.floor_freq_mhz == 800

    # Fallback to voltage-states31 when voltage-states9 is missing.
    plist_fallback = plistlib.dumps(
        [{"IORegistryEntryName": "pmgr@80600000", "voltage-states31": m5_bytes}]
    )
    table_fb = discover_gpu_pstates(ioreg_bytes=plist_fallback)
    assert table_fb.available is True
    assert table_fb.source_property == "voltage-states31"

    # Malformed plist and non-macOS return empty cleanly.
    assert discover_gpu_pstates(ioreg_bytes=b"<<<not-plist>>>").available is False
    assert discover_gpu_pstates(platform="linux").available is False


# ---------------------------------------------------------------------------
# 2. Weighted IOReport residency calculation
# ---------------------------------------------------------------------------


def test_compute_weighted_gpu_freq_mhz():
    table = _make_m5_table()
    # Active mix: 50% P13 (1620 MHz) + 50% P9 (1278 MHz) plus 2000 ticks OFF.
    freq, ratio = _compute_weighted_gpu_freq_mhz(
        [("OFF", 2000), ("P9", 1000), ("P13", 1000), ("P14", 0)],
        table,
    )
    assert freq == 1449
    assert math.isclose(ratio, 0.5, rel_tol=1e-6)

    # 100% idle -> 0 MHz (not None).
    freq_idle, ratio_idle = _compute_weighted_gpu_freq_mhz(
        [("OFF", 3865024), ("P1", 0), ("P13", 0)],
        table,
    )
    assert freq_idle == 0
    assert ratio_idle == 0.0

    # Zero elapsed ticks -> None.
    freq_none, _ = _compute_weighted_gpu_freq_mhz([("OFF", 0), ("P1", 0)], table)
    assert freq_none is None


# ---------------------------------------------------------------------------
# 3. Closed-loop thermal state machine + hysteresis + emergency restore
# ---------------------------------------------------------------------------


def test_thermal_state_machine_hysteresis_and_emergency_release():
    fan_cmds: list[str | int] = []
    restore_events: list[str] = []
    power_ctrl = _StubPowerModeController(supported=True)
    now_box = [100.0]

    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(
            84.0, fan_rpm=5000 if fan_cmds and fan_cmds[-1] == "max" else 0
        ),
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        clock=lambda: now_box[0],
        on_restore=lambda cause: restore_events.append(cause),
        temp_ema_alpha=1.0,
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    # 84 C, 86 C, 90.5 C, 93.1 C all stay active under nominal pressure (85/90/93 C ladder deleted).
    assert gov.evaluate_temperature(84.0, now=100.0, thermal_pressure="nominal") == GUARD_STATE_ACTIVE
    assert gov.active_tier == ACTIVE_TIER_MAX
    assert fan_cmds == ["max"]
    assert power_ctrl.active is True

    for i, hot_c in enumerate((86.0, 90.5, 93.1, 98.0), start=1):
        assert gov.evaluate_temperature(hot_c, now=100.0 + 2.0 * i, thermal_pressure="nominal") == GUARD_STATE_ACTIVE
        assert gov.active_tier == ACTIVE_TIER_MAX
        assert power_ctrl.active is True

    # Moderate/Heavy macOS thermal pressure surfaces cltm_clamped while holding powermode & max fans.
    assert gov.evaluate_temperature(86.0, now=110.0, thermal_pressure="heavy") == GUARD_STATE_CLTM_CLAMPED
    assert gov.active_tier == ACTIVE_TIER_MAX
    assert power_ctrl.active is True

    # Critical trapping pressure triggers emergency_released while holding protective max fans.
    assert gov.evaluate_temperature(92.0, now=116.0, thermal_pressure="trapping") == GUARD_STATE_EMERGENCY_RELEASED
    assert gov.active_tier == ACTIVE_TIER_STOCK
    assert fan_cmds[-1] == "max"
    assert power_ctrl.active is False
    assert restore_events == ["critical_thermal_pressure"]

    # Recovers once trapping clears back to nominal.
    assert gov.evaluate_temperature(75.0, now=130.0, thermal_pressure="nominal") == GUARD_STATE_ACTIVE
    assert gov.active_tier == ACTIVE_TIER_MAX

    # Clean shutdown restores Apple auto fan control.
    gov.stop(reason="shutdown")
    assert fan_cmds[-1] == "auto"


def test_balanced_mode_fan_curve_and_clean_stop_restore():
    fan_cmds: list[str | int] = []
    restore_events: list[str] = []
    power_ctrl = _StubPowerModeController(supported=True)

    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_BALANCED,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(60.0, fan_min_rpm=2317, fan_max_rpm=7826),
        freq_reader=lambda: 1278,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        on_restore=lambda cause: restore_events.append(cause),
        temp_ema_alpha=1.0,
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    assert gov.evaluate_temperature(60.0, now=0.0) == GUARD_STATE_NORMAL
    assert gov.active_tier == ACTIVE_TIER_MID
    # Balanced uses ~80% of hardware max RPM (7826 * 0.80 = 6261) and skips High Power Mode.
    assert fan_cmds == [6261]
    assert power_ctrl.enable_calls == 0

    # Balanced holds steady ~80% RPM without premature 85 C step-down ladder.
    assert gov.evaluate_temperature(86.0, now=2.0, thermal_pressure="nominal") == GUARD_STATE_ACTIVE
    assert fan_cmds[-1] == 6261

    # Clean stop() restores Apple auto fans and calls restore callback.
    gov.stop(reason="shutdown")
    assert fan_cmds[-1] == "auto"
    assert restore_events == ["shutdown"]
    assert gov.thermal_guard_state == GUARD_STATE_INACTIVE
    assert gov.active_tier == ACTIVE_TIER_STOCK


def test_off_mode_never_touches_hardware_even_when_hot():
    fan_cmds: list[str | int] = []
    power_ctrl = _StubPowerModeController(supported=True)
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_OFF,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(95.0),
        freq_reader=lambda: 796,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov.start() is False
    assert gov.evaluate_temperature(95.0, now=1.0) == GUARD_STATE_INACTIVE
    assert gov.active_tier == ACTIVE_TIER_STOCK
    gov.stop()
    assert fan_cmds == []
    assert power_ctrl.enable_calls == 0


# ---------------------------------------------------------------------------
# 4. Sensor-failure fail-safe (> 10s stale/missing -> emergency_released)
# ---------------------------------------------------------------------------


def test_sensor_failure_exceeding_10s_triggers_emergency_release():
    fan_cmds: list[str | int] = []
    restore_events: list[str] = []
    power_ctrl = _StubPowerModeController(supported=True)

    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(
            65.0, fan_rpm=5000 if fan_cmds and fan_cmds[-1] == "max" else 0
        ),
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        on_restore=lambda cause: restore_events.append(cause),
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    assert gov.evaluate_temperature(65.0, now=0.0) == GUARD_STATE_NORMAL
    assert fan_cmds == ["max"]
    assert power_ctrl.active is True

    # Missing sensor readings up to 10.0s stay within grace window.
    assert gov.evaluate_temperature(None, now=10.0) == GUARD_STATE_NORMAL
    assert gov.evaluate_temperature(float("nan"), now=15.0) == GUARD_STATE_NORMAL
    assert gov.evaluate_temperature(-9199.0, now=20.0) == GUARD_STATE_NORMAL
    assert restore_events == []

    # Past 10.0s (20.1 - 10.0 = 10.1s > 10.0s) -> immediate emergency release!
    assert gov.evaluate_temperature(None, now=20.1) == GUARD_STATE_EMERGENCY_RELEASED
    assert gov.active_tier == ACTIVE_TIER_STOCK
    assert fan_cmds[-1] == "auto"
    assert power_ctrl.active is False
    assert restore_events == ["sensor_failure"]
    assert gov.reason is not None and "sensor" in gov.reason.lower()


def test_transient_sensor_glitch_resets_failsafe_timer():
    restore_events: list[str] = []
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(65.0),
        freq_reader=lambda: 1620,
        fan_setter=lambda _t: True,
        power_mode_controller=_StubPowerModeController(),
        on_restore=lambda cause: restore_events.append(cause),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov.evaluate_temperature(65.0, now=0.0) == GUARD_STATE_NORMAL
    # 7 seconds of missing sensor, then a good reading resets the timer.
    assert gov.evaluate_temperature(None, now=1.0) == GUARD_STATE_NORMAL
    assert gov.evaluate_temperature(None, now=8.0) == GUARD_STATE_NORMAL
    assert gov.evaluate_temperature(68.0, now=9.0) == GUARD_STATE_NORMAL
    # Another 8 seconds of missing sensor must still NOT trip (timer restarted at t=12).
    assert gov.evaluate_temperature(None, now=12.0) == GUARD_STATE_NORMAL
    assert gov.evaluate_temperature(None, now=20.0) == GUARD_STATE_NORMAL
    assert restore_events == []


# ---------------------------------------------------------------------------
# 5. Chassis classification & graceful fallbacks (Air, Desktop, Non-macOS)
# ---------------------------------------------------------------------------


def test_chassis_classification_all_classes():
    assert detect_chassis_class(platform="darwin", hw_model="Mac17,7") == CHASSIS_MACBOOK_PRO
    assert detect_chassis_class(platform="darwin", hw_model="MacBookPro18,2") == CHASSIS_MACBOOK_PRO
    assert detect_chassis_class(platform="darwin", hw_model="Mac15,12") == CHASSIS_MACBOOK_AIR
    assert detect_chassis_class(platform="darwin", hw_model="MacBookAir10,1") == CHASSIS_MACBOOK_AIR
    assert detect_chassis_class(platform="darwin", hw_model="Mac14,13") == CHASSIS_DESKTOP_STUDIO_MINI
    assert detect_chassis_class(platform="darwin", hw_model="MacStudio1,1") == CHASSIS_DESKTOP_STUDIO_MINI
    assert detect_chassis_class(platform="darwin", hw_model="Macmini9,1") == CHASSIS_DESKTOP_STUDIO_MINI
    # Unknown future models inferred from battery + fan count.
    assert (
        detect_chassis_class(platform="darwin", hw_model="Mac99,1", has_battery=True, fan_count=0)
        == CHASSIS_MACBOOK_AIR
    )
    assert (
        detect_chassis_class(platform="darwin", hw_model="Mac99,2", has_battery=True, fan_count=2)
        == CHASSIS_MACBOOK_PRO
    )
    assert (
        detect_chassis_class(platform="darwin", hw_model="Mac99,3", has_battery=False, fan_count=1)
        == CHASSIS_DESKTOP_STUDIO_MINI
    )
    assert detect_chassis_class(platform="linux", hw_model="x86_64") == CHASSIS_UNKNOWN


def test_fanless_macbook_air_graceful_fallback():
    fan_cmds: list[str | int] = []
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_AIR,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(52.0, fan_rpm=0, fan_count=0),
        freq_reader=lambda: 1278,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=_StubPowerModeController(supported=False),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov.supported is False
    assert gov.control_mode == CONTROL_MODE_TELEMETRY_ONLY
    assert gov.reason is not None and "fanless" in gov.reason.lower()
    assert gov.start() is False
    payload = gov.health_payload(refresh_if_stale=False)
    assert payload["chassis_class"] == CHASSIS_MACBOOK_AIR
    assert payload["supported"] is False
    assert payload["control_mode"] == CONTROL_MODE_TELEMETRY_ONLY
    assert payload["active_tier"] == ACTIVE_TIER_STOCK
    assert payload["thermal_guard_state"] == GUARD_STATE_INACTIVE
    assert payload["max_freq_mhz"] == 1620  # P-state telemetry still works!
    assert fan_cmds == []
    gov.stop()


def test_non_macos_graceful_fallback():
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        register_lifecycle_hooks=False,
        platform="linux",
    )
    assert gov.supported is False
    assert gov.control_mode == CONTROL_MODE_TELEMETRY_ONLY
    assert gov.chassis_class == CHASSIS_UNKNOWN
    assert gov.reason is not None and "macos" in gov.reason.lower()
    assert gov.start() is False
    payload = gov.health_payload(refresh_if_stale=False)
    assert payload["gpu_freq_mhz"] is None
    assert payload["max_freq_mhz"] is None
    assert payload["die_temp_c"] is None
    assert payload["fan_rpm"] is None
    assert payload["supported"] is False
    gov.stop()


def test_missing_thermalforge_falls_back_to_telemetry_only():
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_BALANCED,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=False,
        telemetry_reader=lambda: _make_telemetry(44.0, fan_rpm=0, fan_count=2),
        freq_reader=lambda: 796,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov.supported is False
    assert gov.control_mode == CONTROL_MODE_TELEMETRY_ONLY
    assert gov.reason is not None and "thermalforge" in gov.reason.lower()
    assert gov.start() is False
    gov.stop()


# ---------------------------------------------------------------------------
# 6. pmset High Power Mode parsing and safe restore
# ---------------------------------------------------------------------------


def test_parse_pmset_ac_powermode():
    sample = """
Battery Power:
 powermode            1
 standby              1
AC Power:
 powermode            0
 standby              1
"""
    assert parse_pmset_ac_powermode(sample) == 0
    assert parse_pmset_ac_powermode("AC Power:\n powermode 2\n") == 2
    assert parse_pmset_ac_powermode("Battery Power:\n powermode 1\n") is None


def test_power_mode_controller_preserves_preexisting_high_power_mode(monkeypatch):
    cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        cmds.append(list(cmd))
        if cmd[:3] == ["/usr/bin/pmset", "-g", "cap"]:
            return SimpleNamespace(returncode=0, stdout="Capabilities:\n highpowermode\n", stderr="")
        if cmd[:3] == ["/usr/bin/pmset", "-g", "custom"]:
            return SimpleNamespace(returncode=0, stdout="AC Power:\n powermode 2\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(overdrive.sys, "platform", "darwin")
    monkeypatch.setattr(overdrive.subprocess, "run", fake_run)

    ctrl = PowerModeController()
    assert ctrl.enable_high_power_mode() is True
    assert ctrl.restore() is True
    # Already powermode 2 -> must NOT run sudo pmset write or downgrade on restore.
    assert not any(c[0] == "sudo" for c in cmds)


def test_power_mode_controller_saves_and_restores_prior_ac_mode(monkeypatch, tmp_path):
    cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        cmds.append(list(cmd))
        if cmd[:3] == ["/usr/bin/pmset", "-g", "cap"]:
            return SimpleNamespace(returncode=0, stdout="Capabilities:\n highpowermode\n", stderr="")
        if cmd[:3] == ["/usr/bin/pmset", "-g", "custom"]:
            return SimpleNamespace(returncode=0, stdout="Battery Power:\n powermode 1\nAC Power:\n powermode 0\n", stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(overdrive.sys, "platform", "darwin")
    monkeypatch.setattr(overdrive.subprocess, "run", fake_run)

    # Never the file in the home folder: a server that runs beside the tests keeps the mode it has to restore there.
    backup_path = tmp_path / "overdrive-power-backup.json"
    ctrl = PowerModeController(backup_path=backup_path)
    assert ctrl.enable_high_power_mode() is True
    assert backup_path.exists()
    assert ["sudo", "-n", "/usr/bin/pmset", "-c", "powermode", "2"] in cmds
    assert ctrl.restore() is True
    assert not backup_path.exists()
    assert ["sudo", "-n", "/usr/bin/pmset", "-c", "powermode", "0"] in cmds


# ---------------------------------------------------------------------------
# 7. /health payload schema conformance & openai.py CLI/env wiring
# ---------------------------------------------------------------------------


EXPECTED_OVERDRIVE_HEALTH_KEYS = {
    "mode",
    "active_tier",
    "gpu_freq_mhz",
    "max_freq_mhz",
    "mid_freq_mhz",
    "floor_freq_mhz",
    "cltm_floor_freq_mhz",
    "min_freq_mhz",
    "die_temp_c",
    "die_temp_ema_c",
    "gpu_temp_avg_c",
    "gpu_die_c",
    "soc_hotspot_temp_c",
    "soc_hotspot_sensor",
    "tcmb_c",
    "temp_sensor",
    "gpu_active_residency_pct",
    "gpu_power_w",
    "gpu_w",
    "package_w",
    "gpu_cltm_clamped_pct",
    "gpu_cltm_pstate",
    "fan_rpm",
    "fan_max_rpm",
    "fan_mode",
    "fans_pinned_max",
    "last_fan_reassert_age_s",
    "thermal_guard_state",
    "guard_level",
    "guard_status_label",
    "emergency_cause",
    "recovery_countdown_s",
    "thermal_pressure",
    "live_powermode",
    "live_ac_powermode",
    "live_battery_powermode",
    "power_source",
    "powermode_paused_by_guard",
    "thermal_throttling_source",
    "high_power_mode_supported",
    "high_power_mode_active",
    "clock_control",
    "control_mode",
    "chassis_class",
    "supported",
    "reason",
    "last_transition",
    "transition_count",
    "pacing_enabled",
    "pacing_delay_ms",
    "pacing_engaged_count",
}


def test_health_payload_schema_conformance():
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_OFF,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(42.54, fan_rpm=0, fan_count=2),
        freq_reader=lambda: 1620,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.poll_once()
    payload = gov.health_payload(refresh_if_stale=False)

    assert set(payload.keys()) == EXPECTED_OVERDRIVE_HEALTH_KEYS
    assert payload["mode"] in OVERDRIVE_MODE_CHOICES
    assert payload["active_tier"] in ACTIVE_TIER_CHOICES
    assert payload["thermal_guard_state"] in GUARD_STATE_CHOICES
    assert payload["chassis_class"] in CHASSIS_CLASSES
    assert payload["control_mode"] in {CONTROL_MODE_THERMAL_HEADROOM, CONTROL_MODE_TELEMETRY_ONLY}
    assert isinstance(payload["supported"], bool)
    assert payload["gpu_freq_mhz"] == 1620
    assert payload["max_freq_mhz"] == 1620
    assert payload["mid_freq_mhz"] == 1278
    assert payload["floor_freq_mhz"] == 636
    assert payload["cltm_floor_freq_mhz"] == 636
    assert payload["min_freq_mhz"] == 338
    assert payload["die_temp_c"] == 42.5
    assert payload["fan_rpm"] == 0
    assert payload["reason"] is None
    # Must round-trip cleanly as JSON.
    assert json.loads(json.dumps(payload)) == payload


def test_normalize_and_resolve_overdrive_mode():
    assert normalize_overdrive_mode(None) == OVERDRIVE_MODE_OFF
    assert normalize_overdrive_mode("") == OVERDRIVE_MODE_OFF
    assert normalize_overdrive_mode("BALANCED") == OVERDRIVE_MODE_BALANCED
    assert normalize_overdrive_mode("max") == OVERDRIVE_MODE_MAX
    # Unknown non-strict fails closed to off.
    assert normalize_overdrive_mode("turbo") == OVERDRIVE_MODE_OFF
    with pytest.raises(ValueError):
        normalize_overdrive_mode("turbo", strict=True)

    assert resolve_overdrive_mode(None, env={}) == OVERDRIVE_MODE_OFF
    assert resolve_overdrive_mode(None, env={"MTPLX_OVERDRIVE_MODE": "max"}) == OVERDRIVE_MODE_MAX
    assert resolve_overdrive_mode(None, env={"MTPLX_OVERDRIVE_MODE": "bogus"}) == OVERDRIVE_MODE_OFF
    assert resolve_overdrive_mode("off", env={"MTPLX_OVERDRIVE_MODE": "max"}) == OVERDRIVE_MODE_OFF


def test_openai_server_cli_overdrive_flag_and_health_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from test_server_openai import _fake_state
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_OVERDRIVE_MODE", raising=False)
    args_default = openai.parse_args([])
    assert args_default.overdrive == "off"

    args_bal = openai.parse_args(["--overdrive", "balanced"])
    assert args_bal.overdrive == "balanced"

    args_max = openai.parse_args(["--overdrive", "max"])
    assert args_max.overdrive == "max"

    monkeypatch.setenv("MTPLX_OVERDRIVE_MODE", "balanced")
    assert openai.parse_args([]).overdrive == "balanced"
    assert openai.parse_args(["--overdrive", "off"]).overdrive == "off"

    monkeypatch.setenv("MTPLX_OVERDRIVE_MODE", "unknown-tier")
    assert openai.parse_args([]).overdrive == "off"

    # /health exposes exact overdrive schema without failing on stubbed ServerState.
    state = _fake_state()
    state.overdrive = OverdriveGovernor(
        mode=OVERDRIVE_MODE_OFF,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(44.2, fan_rpm=0, fan_count=2),
        freq_reader=lambda: 796,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    state.overdrive.poll_once()
    with TestClient(openai.create_app(state)) as client:
        health = client.get("/health").json()
    assert "overdrive" in health
    assert set(health["overdrive"].keys()) == EXPECTED_OVERDRIVE_HEALTH_KEYS
    assert health["overdrive"]["mode"] == "off"
    assert health["overdrive"]["active_tier"] == "stock"
    assert health["overdrive"]["max_freq_mhz"] == 1620
    assert health["overdrive"]["mid_freq_mhz"] == 1278
    assert health["overdrive"]["floor_freq_mhz"] == 636
    assert health["overdrive"]["cltm_floor_freq_mhz"] == 636
    assert health["overdrive"]["min_freq_mhz"] == 338


def test_lifespan_starts_and_stops_active_overdrive_governor():
    from fastapi.testclient import TestClient
    from test_server_openai import _fake_state
    from mtplx.server import openai

    fan_cmds: list[str | int] = []
    restore_events: list[str] = []
    power_ctrl = _StubPowerModeController(supported=True)

    state = _fake_state()
    state.overdrive = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(62.0, fan_rpm=5000, fan_count=2),
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        poll_interval_s=5.0,
        thermal_pressure_reader=lambda: "nominal",
        on_restore=lambda cause: restore_events.append(cause),
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    with TestClient(openai.create_app(state)) as client:
        health = client.get("/health").json()["overdrive"]
        assert health["mode"] == "max"
        assert health["active_tier"] == "max"
        assert health["thermal_guard_state"] == "active"
        assert fan_cmds == ["max"]
        assert power_ctrl.active is True

    # Exiting lifespan MUST restore fans and pmset cleanly.
    assert fan_cmds[-1] == "auto"
    assert power_ctrl.active is False
    assert restore_events == ["server_shutdown"]


def test_signal_handler_restores_hardware_and_chains_previous():
    import signal as _signal

    fan_cmds: list[str | int] = []
    chained: list[int] = []
    power_ctrl = _StubPowerModeController(supported=True)
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(
            60.0, fan_rpm=5000 if fan_cmds and fan_cmds[-1] == "max" else 0
        ),
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.evaluate_temperature(60.0, now=0.0)
    assert fan_cmds == ["max"]
    assert power_ctrl.active is True

    # Signal handler must NEVER call stop() or acquire ANY lock (including
    # threading.Event.set()) so SIGTERM arriving while the main thread holds
    # gov._lock or event locks can never deadlock; it simply chains previous
    # or raises SystemExit(128 + sig) on SIG_DFL.
    handler = gov._make_signal_handler(_signal.SIGTERM, lambda sig, _frame: chained.append(sig))
    with gov._lock:
        handler(_signal.SIGTERM, None)
    assert gov._stop_event.is_set() is False
    assert fan_cmds == ["max"]
    assert power_ctrl.active is True
    assert chained == [_signal.SIGTERM]

    dfl_handler = gov._make_signal_handler(_signal.SIGTERM, _signal.SIG_DFL)
    with pytest.raises(SystemExit) as exc_info:
        dfl_handler(_signal.SIGTERM, None)
    assert exc_info.value.code == 128 + int(_signal.SIGTERM)

    # Lifespan shutdown / atexit runs stop() outside signal context and restores hardware.
    gov.stop(reason="server_shutdown")
    assert fan_cmds[-1] == "auto"
    assert power_ctrl.active is False


def test_governor_reasserts_manual_fan_hold_periodically():
    """Active manual fan holds are periodically reasserted past macOS SMC timeout."""
    fan_cmds: list[str | int] = []
    power_ctrl = _StubPowerModeController(supported=True)
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(
            62.0, fan_rpm=5000 if fan_cmds and fan_cmds[-1] == "max" else 0
        ),
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        fan_reassert_interval_s=60.0,
        temp_ema_alpha=1.0,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.evaluate_temperature(62.0, now=0.0)
    assert fan_cmds == ["max"]

    # Within the 60s window: deduplicated, no redundant SMC write.
    gov.evaluate_temperature(64.0, now=30.0)
    gov.evaluate_temperature(65.0, now=59.9)
    assert fan_cmds == ["max"]

    # At >= 60s: reasserts "max" to keep manual SMC hold alive.
    gov.evaluate_temperature(65.0, now=60.0)
    assert fan_cmds == ["max", "max"]

    # 94 C alone stays active; critical trapping pressure releases High Power Mode
    # while CONTINUING periodic verified "max" fan reassertion across
    # fan_reassert_interval_s so long inference never outlasts manual SMC hold.
    gov.evaluate_temperature(94.0, now=65.0, thermal_pressure="nominal")
    assert fan_cmds == ["max", "max"]
    assert power_ctrl.active is True
    gov.evaluate_temperature(94.0, now=70.0, thermal_pressure="trapping")
    assert fan_cmds == ["max", "max"]
    assert power_ctrl.active is False
    gov.evaluate_temperature(88.0, now=200.0, thermal_pressure="trapping")
    assert fan_cmds == ["max", "max", "max"]
    assert power_ctrl.active is False
    gov.stop(reason="shutdown")
    assert fan_cmds == ["max", "max", "max", "auto"]


# ---------------------------------------------------------------------------
# 7B. Safety, Crash-Recovery, and Zero-Subprocess Fixes
# ---------------------------------------------------------------------------


def test_verified_cooling_before_boost_and_honest_restore_retry():
    """Item 10.1: High Power Mode is withheld if max-fan actuation fails, and
    failed auto-restore preserves failure state for retry and surfaces in health."""
    fan_results = {"max": False, "auto": False}
    fan_cmds: list[str | int] = []
    power_ctrl = _StubPowerModeController(supported=True)
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(
            60.0, fan_rpm=5000 if fan_results["max"] else 0
        ),
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (
            fan_cmds.append(target) or bool(fan_results.get(str(target), True))
        ),
        power_mode_controller=power_ctrl,
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    # Cooling fails -> High Power Mode MUST NOT be enabled!
    gov.evaluate_temperature(60.0, now=0.0)
    assert fan_cmds == ["max"]
    assert power_ctrl.active is False
    assert power_ctrl.enable_calls == 0
    assert "fan max command failed" in (gov.health_payload()["reason"] or "").lower()

    # Once cooling succeeds -> High Power Mode enables normally.
    fan_results["max"] = True
    gov.evaluate_temperature(60.0, now=5.0)
    assert fan_cmds == ["max", "max"]
    assert power_ctrl.active is True

    # Failed fan auto restore on stop() preserves _hw_mutated for retry and surfaces failure.
    gov.stop(reason="shutdown_attempt_1")
    assert fan_cmds[-1] == "auto"
    assert power_ctrl.active is False
    assert gov._hw_mutated is True
    assert "failed" in (gov.health_payload()["reason"] or "").lower()

    # Subsequent retry succeeds cleanly and clears _hw_mutated.
    fan_results["auto"] = True
    gov.stop(reason="shutdown_attempt_2")
    assert fan_cmds[-2:] == ["auto", "auto"]
    assert gov._hw_mutated is False


def test_sensor_failure_emergency_does_not_reassert_max_fans():
    """Item 10.2: sensor_failure latches emergency release WITHOUT reasserting max fans."""
    fan_cmds: list[str | int] = []
    power_ctrl = _StubPowerModeController(supported=True)
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(60.0),
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        fan_reassert_interval_s=60.0,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.evaluate_temperature(60.0, now=0.0)
    assert fan_cmds == ["max"]
    gov.evaluate_temperature(None, now=1.0)
    gov.evaluate_temperature(None, now=12.0)
    assert gov.health_payload()["thermal_guard_state"] == GUARD_STATE_EMERGENCY_RELEASED
    assert fan_cmds[-1] == "auto"
    before = list(fan_cmds)
    gov.evaluate_temperature(60.0, now=200.0)
    assert fan_cmds == before


def test_overdrive_mode_off_spawns_zero_subprocesses(monkeypatch: pytest.MonkeyPatch):
    """Item 10.4: OverdriveGovernor(mode='off') spawns zero subprocesses across
    init, start, health_payload, poll_once, and stop."""
    def _forbid_subprocess(*args, **kwargs):
        raise AssertionError(f"subprocess.run forbidden in mode='off': {args!r}")

    monkeypatch.setattr(overdrive.subprocess, "run", _forbid_subprocess)
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_OFF,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.start()
    payload = gov.health_payload()
    assert payload["mode"] == OVERDRIVE_MODE_OFF
    assert payload["thermal_guard_state"] == GUARD_STATE_INACTIVE
    gov.poll_once()
    gov.stop(reason="test_done")


def test_power_mode_controller_backup_survives_sigkill_and_restores(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
):
    """Item 10.5: PowerModeController persists saved AC powermode atomically
    only on mutation, deletes it on restore, and recovers orphaned backups after SIGKILL."""
    backup_path = tmp_path / "overdrive-power-backup.json"
    ac_state = {"mode": 0}
    pmset_writes: list[int] = []

    def _fake_run(cmd, **_kwargs):
        if cmd == ["/usr/bin/pmset", "-g", "cap"]:
            return SimpleNamespace(returncode=0, stdout="highpowermode\n", stderr="")
        if cmd == ["/usr/bin/pmset", "-g", "custom"]:
            return SimpleNamespace(
                returncode=0,
                stdout=f"AC Power:\n powermode            {ac_state['mode']}\n",
                stderr="",
            )
        if cmd[:4] == ["sudo", "-n", "/usr/bin/pmset", "-c"]:
            new_mode = int(cmd[5])
            pmset_writes.append(new_mode)
            ac_state["mode"] = new_mode
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected subprocess cmd: {cmd!r}")

    monkeypatch.setattr(overdrive.subprocess, "run", _fake_run)
    monkeypatch.setattr(overdrive.sys, "platform", "darwin")

    # 1. If AC powermode is ALREADY 2, no mutation and NO backup file written.
    ac_state["mode"] = 2
    ctrl_noop = PowerModeController(backup_path=backup_path, recover_on_init=False)
    assert ctrl_noop.enable_high_power_mode() is True
    assert pmset_writes == []
    assert not backup_path.exists()

    # 2. Mutating 0 -> 2 writes backup atomically, and normal restore() deletes it.
    ac_state["mode"] = 0
    ctrl1 = PowerModeController(backup_path=backup_path, recover_on_init=False)
    assert ctrl1.enable_high_power_mode() is True
    assert ac_state["mode"] == 2
    assert backup_path.is_file()
    saved = json.loads(backup_path.read_text(encoding="utf-8"))
    assert saved["saved_ac_powermode"] == 0

    assert ctrl1.restore() is True
    assert ac_state["mode"] == 0
    assert not backup_path.exists()

    # 3. Simulated SIGKILL: backup file remains with a dead PID; next controller init
    # detects dead PID, restores AC powermode 0, and removes backup file!
    ac_state["mode"] = 2
    backup_path.write_text(
        json.dumps({"pid": 999999, "saved_ac_powermode": 0}),
        encoding="utf-8",
    )
    monkeypatch.setattr(overdrive, "_pid_is_alive", lambda pid: False)
    _ctrl2 = PowerModeController(backup_path=backup_path, recover_on_init=True)
    assert ac_state["mode"] == 0
    assert not backup_path.exists()


def test_governor_live_set_pin_max_fans_during_balanced_overdrive():
    """Item 10.6: set_pin_max_fans(True/False) immediately toggles max fans live
    during Balanced Overdrive without restarting the daemon."""
    fan_cmds: list[str | int] = []
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_BALANCED,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(60.0),
        freq_reader=lambda: 1200,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.evaluate_temperature(60.0, now=0.0)
    assert gov.pin_max_fans is False
    assert isinstance(fan_cmds[-1], int)

    assert gov.set_pin_max_fans(True) is True
    assert gov.pin_max_fans is True
    assert fan_cmds[-1] == "max"

    assert gov.set_pin_max_fans(False) is True
    assert gov.pin_max_fans is False
    assert isinstance(fan_cmds[-1], int)


def test_overdrive_refuses_high_power_mode_when_fan_ack_succeeds_but_tachometer_reads_zero_rpm(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
):
    """Daemon fan ACK alone MUST NOT enable High Power Mode
    when live tachometer telemetry reports 0 RPM; RPM verification MUST run
    and pmset MUST NEVER be called until tachometer confirms spinning fans."""
    pmset_writes: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        if cmd == ["/usr/bin/pmset", "-g", "cap"]:
            return SimpleNamespace(returncode=0, stdout="highpowermode\n", stderr="")
        if cmd == ["/usr/bin/pmset", "-g", "custom"]:
            return SimpleNamespace(
                returncode=0,
                stdout="AC Power:\n powermode            0\n",
                stderr="",
            )
        if cmd[:4] == ["sudo", "-n", "/usr/bin/pmset", "-c"]:
            pmset_writes.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected subprocess call: {cmd!r}")

    monkeypatch.setattr(overdrive.subprocess, "run", _fake_run)
    monkeypatch.setattr(overdrive.sys, "platform", "darwin")

    backup_path = tmp_path / "overdrive-power-backup.json"
    power_ctrl = PowerModeController(backup_path=backup_path, recover_on_init=False)

    fan_cmds: list[str | int] = []
    rpm_state = {"rpm": 0, "reads": 0}

    def _read_telemetry() -> ThermalTelemetry:
        rpm_state["reads"] += 1
        return _make_telemetry(60.0, fan_rpm=rpm_state["rpm"], fan_count=2)

    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=_read_telemetry,
        freq_reader=lambda: 1620,
        fan_setter=lambda target: (fan_cmds.append(target) or True),
        power_mode_controller=power_ctrl,
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    reads_before = rpm_state["reads"]
    assert gov.evaluate_temperature(60.0, now=0.0) == GUARD_STATE_NORMAL
    # Daemon ACKed "max", tachometer check MUST have run after ACK, and 0 RPM
    # MUST refuse High Power Mode (pmset NEVER called, backup never written).
    assert fan_cmds == ["max"]
    assert rpm_state["reads"] > reads_before
    assert pmset_writes == []
    assert not backup_path.exists()
    assert gov._cooling_verified is False
    reason = (gov.health_payload(refresh_if_stale=False)["reason"] or "").lower()
    assert "0 rpm" in reason and "withheld" in reason

    # Still 0 RPM on next tick -> re-checks tachometer, still refuses pmset!
    reads_mid = rpm_state["reads"]
    gov.evaluate_temperature(61.0, now=2.0)
    assert rpm_state["reads"] > reads_mid
    assert pmset_writes == []

    # Once tachometer reports real spinning RPM -> verification passes and pmset enables!
    rpm_state["rpm"] = 4800
    gov.evaluate_temperature(62.0, now=4.0)
    assert gov._cooling_verified is True
    assert pmset_writes == [["sudo", "-n", "/usr/bin/pmset", "-c", "powermode", "2"]]
    assert gov.health_payload(refresh_if_stale=False)["reason"] is None

    # If tachometer stalls back to 0 RPM mid-run -> High Power Mode is immediately restored!
    rpm_state["rpm"] = 0
    gov.poll_once(now=6.0)
    assert gov._cooling_verified is False
    assert pmset_writes[-1] == ["sudo", "-n", "/usr/bin/pmset", "-c", "powermode", "0"]
    assert "0 rpm" in (gov.health_payload(refresh_if_stale=False)["reason"] or "").lower()


def test_overdrive_refuses_pmset_write_when_recovery_journal_unwritable(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
):
    """Recovery journal persistence is strictly fail-closed.
    If persisting/fsyncing the backup fails (unwritable parent or OSError),
    pmset MUST NEVER be called and a clean error MUST be surfaced."""
    pmset_writes: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        if cmd == ["/usr/bin/pmset", "-g", "cap"]:
            return SimpleNamespace(returncode=0, stdout="highpowermode\n", stderr="")
        if cmd == ["/usr/bin/pmset", "-g", "custom"]:
            return SimpleNamespace(
                returncode=0,
                stdout="AC Power:\n powermode            0\n",
                stderr="",
            )
        if cmd[:4] == ["sudo", "-n", "/usr/bin/pmset", "-c"]:
            pmset_writes.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected subprocess call: {cmd!r}")

    monkeypatch.setattr(overdrive.subprocess, "run", _fake_run)
    monkeypatch.setattr(overdrive.sys, "platform", "darwin")

    # Case 1: Parent path is an existing regular file -> mkdir/open raises OSError.
    blocker_file = tmp_path / "not-a-directory"
    blocker_file.write_text("blocker\n", encoding="utf-8")
    unwritable_backup = blocker_file / "overdrive-power-backup.json"

    logs: list[str] = []
    power_ctrl = PowerModeController(
        backup_path=unwritable_backup,
        recover_on_init=False,
        log=logs.append,
    )
    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_make_m5_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _make_telemetry(60.0, fan_rpm=5200, fan_count=2),
        freq_reader=lambda: 1620,
        fan_setter=lambda _t: True,
        power_mode_controller=power_ctrl,
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    assert gov.evaluate_temperature(60.0, now=0.0) == GUARD_STATE_NORMAL
    assert pmset_writes == []
    assert power_ctrl.last_error is not None
    assert "recovery journal" in power_ctrl.last_error.lower()
    assert "recovery journal" in (gov.health_payload(refresh_if_stale=False)["reason"] or "").lower()
    assert any("recovery journal" in line.lower() for line in logs)

    # Case 2: os.fsync raises OSError during atomic write -> refuses pmset & cleans temp file.
    import errno as _errno

    real_fsync = overdrive.os.fsync
    fsync_dir = tmp_path / "fsync-fail"
    fsync_dir.mkdir()
    fsync_backup = fsync_dir / "overdrive-power-backup.json"
    ctrl_fsync = PowerModeController(backup_path=fsync_backup, recover_on_init=False)
    monkeypatch.setattr(
        overdrive.os,
        "fsync",
        lambda _fd: (_ for _ in ()).throw(OSError("simulated fsync EIO")),
    )
    assert ctrl_fsync.enable_high_power_mode() is False
    assert pmset_writes == []
    assert not fsync_backup.exists()
    assert list(fsync_dir.iterdir()) == []  # no leaked .tmp file
    assert ctrl_fsync.last_error is not None
    assert "simulated fsync eio" in ctrl_fsync.last_error.lower()

    # Case 3: file fsync succeeds, but parent directory fsync raises EIO ->
    # must NOT swallow directory fsync failure or enable High Power Mode.
    dir_fsync_dir = tmp_path / "dir-fsync-fail"
    dir_fsync_dir.mkdir()
    dir_fsync_backup = dir_fsync_dir / "overdrive-power-backup.json"
    ctrl_dir_fsync = PowerModeController(
        backup_path=dir_fsync_backup, recover_on_init=False
    )
    fsync_calls = {"n": 0}

    def _fail_second_fsync(fd: int) -> None:
        fsync_calls["n"] += 1
        if fsync_calls["n"] == 1:
            real_fsync(fd)
            return
        raise OSError(_errno.EIO, "simulated dir fsync EIO")

    monkeypatch.setattr(overdrive.os, "fsync", _fail_second_fsync)
    assert ctrl_dir_fsync.enable_high_power_mode() is False
    assert fsync_calls["n"] == 2
    assert pmset_writes == []
    assert ctrl_dir_fsync.last_error is not None
    assert "simulated dir fsync eio" in ctrl_dir_fsync.last_error.lower()


def test_default_fan_setter_max_uses_verified_profile_not_bare_ack(
    monkeypatch: pytest.MonkeyPatch,
):
    """_default_fan_setter('max') calls set_thermal_profile_verified rather than
    accepting an unverified set_thermal_profile('max') ACK."""
    from mtplx import thermal as _thermal

    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(overdrive.sys, "platform", "darwin")
    monkeypatch.setattr(
        _thermal,
        "set_thermal_profile",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("bare unverified set_thermal_profile('max') must not be used")
        ),
    )
    monkeypatch.setattr(
        _thermal,
        "set_thermal_profile_verified",
        lambda profile, **kwargs: (
            calls.append((profile, kwargs)) or {"ok": False}
        ),
    )

    assert overdrive._default_fan_setter("max") is False
    assert len(calls) == 1
    assert calls[0][0] == "max"
    assert calls[0][1]["require_actual_ramp"] is False

    monkeypatch.setattr(
        _thermal,
        "set_thermal_profile_verified",
        lambda profile, **kwargs: (
            calls.append((profile, kwargs)) or {"ok": True}
        ),
    )
    assert overdrive._default_fan_setter("max") is True
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# 8. Live read-only macOS hardware verification (no GPU load, no sudo)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Silicon macOS hardware only")
def test_live_apple_silicon_pstates_and_ioreport_unprivileged():
    table = discover_gpu_pstates()
    assert table.available is True
    assert len(table.pstates) >= 4
    assert table.floor_freq_mhz is not None
    assert table.mid_freq_mhz is not None
    assert table.max_freq_mhz is not None
    assert table.floor_freq_mhz < table.mid_freq_mhz < table.max_freq_mhz

    freq = sample_gpu_freq_mhz(window_s=0.1, pstates=table)
    assert freq is not None
    assert 0 <= freq <= table.max_freq_mhz

    telemetry = read_thermal_telemetry()
    assert telemetry.die_temp_c is not None
    assert 5.0 <= telemetry.die_temp_c <= 130.0


@pytest.mark.skipif(sys.platform != "darwin", reason="Apple Silicon macOS hardware only")
def test_mode_off_discovers_pstates_and_populates_gpu_freq_without_subprocesses(
    monkeypatch,
):
    """Default cooling (mode='off') must still populate numeric gpu_freq_mhz
    in both /health and request-receipt snapshots using in-process IOKit +
    IOReport, with zero subprocesses spawned."""
    import time

    monkeypatch.setattr(overdrive, "_CACHED_DARWIN_PSTATES", None)
    monkeypatch.setattr(
        overdrive.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("mode='off' telemetry must not spawn subprocesses")
        ),
    )

    table = discover_gpu_pstates(allow_subprocess=False)
    assert table.available is True
    assert table.max_freq_mhz is not None and table.max_freq_mhz > 0

    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_OFF,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    try:
        assert gov.pstates.available is True
        assert gov._gpu_sampler is not None
        time.sleep(0.05)
        snap = gov.cached_telemetry_snapshot()
        assert snap["gpu_freq_mhz"] is not None
        assert 0 <= snap["gpu_freq_mhz"] <= gov.pstates.max_freq_mhz
        health = gov.health_payload(refresh_if_stale=True)
        assert health["gpu_freq_mhz"] is not None
        assert health["max_freq_mhz"] == gov.pstates.max_freq_mhz
    finally:
        gov.stop()


def test_passive_fan_controller_availability_finds_mtplx_bin_thermalforge(
    tmp_path, monkeypatch
):
    """Setup installs ~/.mtplx/bin/thermalforge; passive mode='off' must detect
    it even when GUI PATH omits ~/.mtplx/bin."""
    fake_home = tmp_path / "home"
    tf_bin = fake_home / ".mtplx" / "bin" / "thermalforge"
    tf_bin.parent.mkdir(parents=True)
    tf_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    tf_bin.chmod(0o755)

    monkeypatch.setattr(overdrive.sys, "platform", "darwin")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(overdrive.shutil, "which", lambda _name: None)
    real_isfile = overdrive.os.path.isfile
    monkeypatch.setattr(
        overdrive.os.path,
        "isfile",
        lambda p: real_isfile(p) if str(p).startswith(str(fake_home)) else False,
    )

    assert overdrive._default_fan_controller_available(allow_subprocess=False) is True

    tf_bin.unlink()
    assert overdrive._default_fan_controller_available(allow_subprocess=False) is False
