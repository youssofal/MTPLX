"""Unit tests for W1-OD (D1 Overdrive/thermal fixes, openai.py telemetry/cache-key fixes, CLI ram alias).

Strictly mocked: zero live thermalforge or pmset executions; runs cleanly under
``MTPLX_THERMALFORGE_FORBID_LIVE=1`` (and tests ``MTPLX_NO_LIVE_THERMALFORGE=1``).
"""

from __future__ import annotations

import fcntl
import logging
import os
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import overdrive, thermal
from mtplx.engine.contracts import ComputeMode, EnergySource
from mtplx.overdrive import (
    ACTIVE_TIER_MAX,
    ACTIVE_TIER_STOCK,
    CHASSIS_MACBOOK_PRO,
    GUARD_STATE_ACTIVE,
    GUARD_STATE_CLTM_CLAMPED,
    GUARD_STATE_EMERGENCY_RELEASED,
    GUARD_STATE_OFF,
    OVERDRIVE_MODE_MAX,
    OVERDRIVE_MODE_OFF,
    OverdriveGovernor,
    PowerModeController,
    ThermalTelemetry,
    _SMC_GPU_TEMP_KEYS,
    _compute_gpu_cltm_clamp,
    _extract_dual_temp_telemetry,
    active_pacing_delay_ms,
    parse_pmset_battery_powermode,
    parse_voltage_states_bytes,
)
from mtplx.profiles import (
    NGRAM_TABLE_CHOICES,
    NGRAM_TABLE_CLI_CHOICES,
    ngram_table_to_ple_gpu_env,
    normalize_ngram_table_mode,
)


def _pack_voltage_states(entries: list[tuple[int, int]]) -> bytes:
    return b"".join(struct.pack("<II", freq, volt) for freq, volt in entries)


def _m5_max_table():
    return parse_voltage_states_bytes(
        _pack_voltage_states(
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
    )


@pytest.fixture(autouse=True)
def _forbid_live_host_mutations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Enforce zero live thermalforge/pmset calls and isolated lock/log paths."""
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    monkeypatch.setenv("MTPLX_FAN_LOCK_PATH", str(tmp_path / "no-fan.lock"))
    monkeypatch.setenv("MTPLX_THERMAL_CONTROL_LOG", str(tmp_path / "thermal-control.log"))
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", tmp_path / "max-active.json")

    def _ban_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Unmocked subprocess.run forbidden in unit tests: {args!r}")

    monkeypatch.setattr(subprocess, "run", _ban_subprocess)


def _dual_telemetry(
    *,
    gpu_avg: float = 73.1,
    tcmb: float = 86.0,
    fan_rpm: int = 7826,
    fan_mode: str = "manual",
) -> ThermalTelemetry:
    return ThermalTelemetry(
        die_temp_c=gpu_avg,
        fan_rpm=fan_rpm,
        fan_count=2,
        fan_min_rpm=2317,
        fan_max_rpm=7826,
        fan_mode=fan_mode,
        temp_sensor="Tg_avg",
        source="stub",
        gpu_temp_avg_c=gpu_avg,
        soc_hotspot_temp_c=tcmb,
        soc_hotspot_sensor="TCMb",
        tcmb_c=tcmb,
    )


def test_forbid_live_honors_both_env_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MTPLX_THERMALFORGE_FORBID_LIVE", raising=False)
    monkeypatch.delenv("MTPLX_NO_LIVE_THERMALFORGE", raising=False)
    assert thermal.is_live_thermalforge_forbidden() is False
    monkeypatch.setenv("MTPLX_NO_LIVE_THERMALFORGE", "1")
    assert thermal.is_live_thermalforge_forbidden() is True
    monkeypatch.delenv("MTPLX_NO_LIVE_THERMALFORGE", raising=False)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    assert thermal.is_live_thermalforge_forbidden() is True


def test_premature_temp_ladder_deleted_and_no_default_pacing(tmp_path: Path) -> None:
    """Overdrive must NOT step down at 85/90/93/97/100 C and pacing stays 0.0."""
    for removed in (
        "TEMP_STEP_DOWN_MID_C",
        "TEMP_STEP_DOWN_FLOOR_C",
        "TEMP_EMERGENCY_RELEASE_C",
        "TEMP_HARD_SPIKE_RELEASE_C",
    ):
        assert not hasattr(overdrive, removed), f"legacy ladder constant {removed} must be removed"

    fan_cmds: list[str | int] = []
    pm_ctrl = PowerModeController(backup_path=tmp_path / "pm.json", recover_on_init=False)
    pm_ctrl._supported = True
    pm_ctrl._live_powermode = 2
    pm_ctrl.read_powermodes = lambda: (2, 2)  # type: ignore[method-assign]

    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(gpu_avg=88.0, tcmb=101.0),
        freq_reader=lambda: 1578,
        fan_setter=lambda t: (fan_cmds.append(t) or True),
        power_mode_controller=pm_ctrl,
        temp_ema_alpha=1.0,
        env={},
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    for idx, temp_c in enumerate((75.0, 86.0, 91.0, 94.0, 98.0, 102.0)):
        state = gov.evaluate_temperature(temp_c, now=float(idx * 2), thermal_pressure="nominal")
        assert state == GUARD_STATE_ACTIVE
        assert gov.active_tier == ACTIVE_TIER_MAX
        assert active_pacing_delay_ms() == 0.0

    assert fan_cmds == ["max"]
    payload = gov.health_payload(refresh_if_stale=False)
    assert payload["powermode_paused_by_guard"] is False
    assert payload["thermal_throttling_source"] == "none"
    assert payload["high_power_mode_active"] is True
    assert payload["pacing_enabled"] is False
    assert payload["pacing_delay_ms"] == 0.0


def test_false_high_power_paused_pill_fixed_unmutated_vs_mutated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Never claim 'High Power paused' when _mutated == False; report apple_cltm vs mtplx_paused."""
    # Case A: User already had powermode=2 (_mutated == False).
    pm_writes: list[list[str]] = []

    def _fake_pmset_already_2(cmd, **_kwargs):
        if cmd == ["/usr/bin/pmset", "-g", "cap"]:
            return SimpleNamespace(returncode=0, stdout="highpowermode\n", stderr="")
        if cmd == ["/usr/bin/pmset", "-g", "custom"]:
            return SimpleNamespace(
                returncode=0,
                stdout="Battery Power:\n powermode 2\nAC Power:\n powermode 2\n",
                stderr="",
            )
        pm_writes.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(overdrive.subprocess, "run", _fake_pmset_already_2)
    monkeypatch.setattr(overdrive.sys, "platform", "darwin")
    pm_unmutated = PowerModeController(
        backup_path=tmp_path / "pm-a.json", recover_on_init=False, manage_battery=True
    )
    gov_a = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(gpu_avg=73.08, tcmb=86.0),
        freq_reader=lambda: 658,
        cltm_reader=lambda: (86.0, "P3 \u00b7 636 MHz"),
        fan_setter=lambda _t: True,
        power_mode_controller=pm_unmutated,
        thermal_pressure_reader=lambda: "heavy",
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov_a.poll_once(now=10.0)
    h_heavy = gov_a.health_payload(refresh_if_stale=False)
    assert pm_writes == []
    assert pm_unmutated.mutated is False
    assert h_heavy["thermal_guard_state"] == GUARD_STATE_CLTM_CLAMPED
    assert h_heavy["powermode_paused_by_guard"] is False
    assert h_heavy["thermal_throttling_source"] == "apple_cltm"
    assert h_heavy["live_powermode"] == 2
    assert h_heavy["high_power_mode_active"] is True
    assert "High Power paused" not in h_heavy["guard_status_label"]
    assert h_heavy["gpu_cltm_clamped_pct"] == 86.0
    assert h_heavy["gpu_cltm_pstate"] == "P3 \u00b7 636 MHz"

    # Even under critical trapping pressure, unmutated powermode must NOT report High Power paused.
    assert gov_a.evaluate_temperature(88.0, now=12.0, thermal_pressure="trapping") == GUARD_STATE_EMERGENCY_RELEASED
    h_trap = gov_a.health_payload(refresh_if_stale=False)
    assert pm_writes == []
    assert h_trap["powermode_paused_by_guard"] is False
    assert h_trap["thermal_throttling_source"] == "apple_cltm"
    assert "High Power paused" not in h_trap["guard_status_label"]

    # Recovers cleanly once trapping pressure clears.
    assert gov_a.evaluate_temperature(80.0, now=14.0, thermal_pressure="heavy") == GUARD_STATE_CLTM_CLAMPED

    # Case B: User started from powermode=0 (AC & battery); MTPLX mutated -> trapping steps down.
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "0")
    pm_writes_b: list[list[str]] = []

    def _fake_pmset_from_0(cmd, **_kwargs):
        if cmd == ["/usr/bin/pmset", "-g", "cap"]:
            return SimpleNamespace(returncode=0, stdout="highpowermode\n", stderr="")
        if cmd == ["/usr/bin/pmset", "-g", "custom"]:
            return SimpleNamespace(
                returncode=0,
                stdout="Battery Power:\n powermode 0\nAC Power:\n powermode 0\n",
                stderr="",
            )
        if cmd[:3] == ["sudo", "-n", "/usr/bin/pmset"]:
            pm_writes_b.append(list(cmd))
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"Unexpected cmd: {cmd!r}")

    monkeypatch.setattr(overdrive.subprocess, "run", _fake_pmset_from_0)
    pm_mutated = PowerModeController(
        backup_path=tmp_path / "pm-b.json", recover_on_init=False, manage_battery=True
    )
    gov_b = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(gpu_avg=73.0, tcmb=86.0),
        freq_reader=lambda: 1578,
        fan_setter=lambda _t: True,
        power_mode_controller=pm_mutated,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov_b.evaluate_temperature(73.0, now=1.0, thermal_pressure="nominal") == GUARD_STATE_ACTIVE
    assert ["sudo", "-n", "/usr/bin/pmset", "-c", "powermode", "2"] in pm_writes_b
    assert ["sudo", "-n", "/usr/bin/pmset", "-b", "powermode", "2"] in pm_writes_b
    assert pm_mutated.mutated is True

    assert gov_b.evaluate_temperature(92.0, now=3.0, thermal_pressure="trapping") == GUARD_STATE_EMERGENCY_RELEASED
    assert ["sudo", "-n", "/usr/bin/pmset", "-c", "powermode", "0"] in pm_writes_b
    assert ["sudo", "-n", "/usr/bin/pmset", "-b", "powermode", "0"] in pm_writes_b
    h_b = gov_b.health_payload(refresh_if_stale=False)
    assert h_b["powermode_paused_by_guard"] is True
    assert h_b["thermal_throttling_source"] == "mtplx_paused"
    assert "High Power paused" in h_b["guard_status_label"]
    assert h_b["live_powermode"] == 0
    assert parse_pmset_battery_powermode("Battery Power:\n powermode 2\nAC Power:\n powermode 0\n") == 2


def test_dual_temperature_sensors_and_dropped_legacy_m5_keys() -> None:
    """Mean Tg** GPU die temp separated from TCMb hotspot; TG** & Tf** excluded."""
    for absent_key in ("Tg05", "Tg0D", "Tg0L", "Tg0T", "Tg0f", "Tg0n"):
        assert absent_key not in _SMC_GPU_TEMP_KEYS
    assert _SMC_GPU_TEMP_KEYS == ("Tg0j", "Tg08", "Tg0C", "Tg1x")

    readings = {
        "Tg0j": 73.0,
        "Tg08": 73.2,
        "Tg0C": 72.8,
        "Tg1x": 73.4,
        "TCMb": 86.0,
        "TCDX": 75.0,
        "TG0B": 33.6,   # Battery gas-gauge - MUST be excluded from Tg** avg
        "Tf16": 105.03, # Calibration register - MUST be excluded from max()
    }
    die_c, sensor, gpu_avg, hotspot_c, hotspot_sensor, tcmb_c = _extract_dual_temp_telemetry(readings)
    assert gpu_avg == 73.1
    assert die_c == 73.1
    assert sensor == "Tg_avg"
    assert hotspot_c == 86.0
    assert hotspot_sensor == "TCMb"
    assert tcmb_c == 86.0


def test_true_hw_cltm_p3_floor_and_gpu_cltm_parser() -> None:
    table = _m5_max_table()
    assert table.min_freq_mhz == 338
    assert table.cltm_floor_freq_mhz == 636
    assert table.floor_freq_mhz == 636
    assert table.mid_freq_mhz == 1278
    assert table.max_freq_mhz == 1620

    pct, label = _compute_gpu_cltm_clamp(
        [("OFF", 5000), ("NO_CLTM", 912), ("P3", 60), ("P4", 28)],
        table,
    )
    assert pct == 8.8
    assert label == "P3 \u00b7 636 MHz"

    pct0, label0 = _compute_gpu_cltm_clamp([("OFF", 100), ("NO_CLTM", 500)], table)
    assert pct0 == 0.0
    assert label0 is None

    pct_none, label_none = _compute_gpu_cltm_clamp([("OFF", 500)], table)
    assert pct_none is None
    assert label_none is None


def test_duplicate_60s_fan_writes_eliminated_and_external_lock_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **_k: (calls.append(profile) or {"ok": True}),
    )

    sess = thermal.MaxSession(reassert_interval_s=60.0, reassert_suspended=True)
    sess.active = True
    res_susp = sess.reassert_once()
    assert res_susp == {"ok": True, "skipped": True, "reason": "reassert_suspended"}
    assert calls == []

    # Even if unsuspended, active OverdriveGovernor marker owner skips duplicate writes.
    sess.suspend_reassert(False)
    marker = tmp_path / "max-active.json"
    assert thermal.set_overdrive_fan_owner(os.getpid(), marker_path=marker) is True
    res_od = sess.reassert_once()
    assert res_od == {"ok": True, "skipped": True, "reason": "overdrive_owns_fans"}
    assert calls == []

    assert thermal.clear_overdrive_fan_owner(os.getpid(), marker_path=marker) is True
    assert thermal.has_active_overdrive_fan_owner(marker_path=marker) is False

    # External thermalforge-max.lock blocks BOTH MaxSession.reassert_once() and OverdriveGovernor.stop().
    lock_file = tmp_path / "thermalforge-max.lock"
    lock_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("MTPLX_FAN_LOCK_PATH", str(lock_file))
    fd = os.open(str(lock_file), os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert thermal.has_external_fan_lock() is True
        res_lock = sess.reassert_once()
        assert res_lock == {"ok": True, "skipped": True, "reason": "external_fan_lock"}
        assert calls == []

        fan_cmds: list[str | int] = []
        gov = OverdriveGovernor(
            mode=OVERDRIVE_MODE_MAX,
            pstates=_m5_max_table(),
            chassis_class=CHASSIS_MACBOOK_PRO,
            fan_controller_available=True,
            telemetry_reader=lambda: _dual_telemetry(),
            freq_reader=lambda: 1620,
            fan_setter=lambda t: (fan_cmds.append(t) or True),
            power_mode_controller=SimpleNamespace(
                enable_high_power_mode=lambda: True,
                restore=lambda: True,
                last_error=None,
                live_powermode=2,
                _mutated=False,
                _mutated_battery=False,
            ),  # type: ignore[arg-type]
            marker_path=marker,
            register_lifecycle_hooks=False,
            platform="darwin",
        )
        gov.start()
        gov.stop(reason="shutdown")
        assert "auto" not in fan_cmds
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)

    # Fresh MTPLX_MAX_VERIFIED_AT suppresses paired 12s startup duplicate max write.
    import time as _time

    startup_cmds: list[str | int] = []
    gov_dup = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(fan_rpm=7826, fan_mode="manual"),
        freq_reader=lambda: 1620,
        fan_setter=lambda t: (startup_cmds.append(t) or True),
        power_mode_controller=SimpleNamespace(
            enable_high_power_mode=lambda: True,
            restore=lambda: True,
            last_error=None,
            live_powermode=2,
            _mutated=False,
            _mutated_battery=False,
        ),  # type: ignore[arg-type]
        env={
            "MTPLX_MAX_ACTUAL_RAMP_VERIFIED": "1",
            "MTPLX_MAX_VERIFIED_AT": str(_time.time() - 5.0),
        },
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov_dup.start()
    assert startup_cmds == []
    gov_dup.stop(reason="shutdown", preserve_max_fans=True)


def test_openai_power_reader_and_cache_identity_fixes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from mtplx import nax_detect
    from mtplx.kernels import moe_staged_nax, nax_q8_matmul
    from mtplx.server import openai as srv

    # 1. Live power reader computes delta watts without resetting cumulative sampler.
    t_box = [100.0]
    samples = [(True, 10.0, 25.0), (True, 25.0, 65.0)]
    fake_sampler = SimpleNamespace(
        sample_cumulative_breakdown=lambda: samples.pop(0) if samples else (True, 25.0, 65.0)
    )
    monkeypatch.setattr(srv.sys, "platform", "darwin")
    reader = srv._IOReportLivePowerReader(fake_sampler, clock=lambda: t_box[0], min_window_s=0.1)
    assert reader.read_gpu_w() is None
    t_box[0] = 102.0
    assert reader.read_gpu_w() == 7.5
    assert reader.read_package_w() == 20.0

    gov = OverdriveGovernor(
        mode=OVERDRIVE_MODE_OFF,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(gpu_avg=73.1, tcmb=86.0),
        freq_reader=lambda: 658,
        gpu_power_reader=lambda: 7.16,
        package_power_reader=lambda: 10.53,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    gov.poll_once(now=1.0)
    hp = gov.health_payload(refresh_if_stale=False)
    assert hp["gpu_power_w"] == 7.16
    assert hp["gpu_w"] == 7.16
    assert hp["package_w"] == 10.53
    assert hp["gpu_die_c"] == 73.1
    assert hp["tcmb_c"] == 86.0
    assert hp["soc_hotspot_temp_c"] == 86.0
    assert hp["soc_hotspot_sensor"] == "TCMb"

    # 2. ENV_MOE_STAGED_NAX typo fixed (was nonexistent ENV_ENABLE).
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    monkeypatch.setattr(nax_detect, "gpu_family_fallback_forced", lambda: False)
    monkeypatch.delenv(moe_staged_nax.ENV_MOE_STAGED_NAX, raising=False)
    srv._CACHE_IDENTITY_ERROR_COUNTERS.clear()
    srv._CACHE_IDENTITY_ERROR_WARNED.clear()
    assert srv._moe_staged_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is True
    assert srv._CACHE_IDENTITY_ERROR_COUNTERS == {}
    monkeypatch.setenv(moe_staged_nax.ENV_MOE_STAGED_NAX, "0")
    assert srv._moe_staged_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is False

    # 3. _q8_nax_smode_identity_active defaults True when unset, False when disabled.
    monkeypatch.delenv(nax_q8_matmul.ENV_SMODE_ENABLE, raising=False)
    assert srv._q8_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is True
    monkeypatch.setenv(nax_q8_matmul.ENV_SMODE_ENABLE, "0")
    assert srv._q8_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is False

    # 4. Silent except now increments counter and logs loud warning.
    monkeypatch.setattr(
        nax_detect,
        "nax_available",
        lambda: (_ for _ in ()).throw(RuntimeError("boom-probe")),
    )
    with caplog.at_level(logging.WARNING, logger="mtplx.server"):
        assert srv._moe_staged_nax_smode_identity_active(ComputeMode.SMODE_STANDARD) is False
    assert srv._CACHE_IDENTITY_ERROR_COUNTERS.get("profile_digest.moe_staged_nax", 0) >= 1
    assert any("cache identity probe failed" in rec.message for rec in caplog.records)


def test_kv_quant_active_live_qsa_int8_and_prefill_native_pct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from test_server_openai import _fake_state
    from mtplx.server import openai as srv

    monkeypatch.delenv("MTPLX_PAGED_KV_QUANT", raising=False)
    monkeypatch.delenv("MTPLX_VLLM_METAL_PAGED_KV_QUANT", raising=False)
    monkeypatch.setenv("MTPLX_SMODE_KV_QUANT", "q8")

    st = _fake_state()
    st.compute_mode = ComputeMode.SMODE_STANDARD
    # Dead env stamp with kv_quant_runtime_enabled=False and no live kv_i8 stays "off".
    st.runtime.smode_session = SimpleNamespace(
        tiered_rot_kv_active=True,
        profile=SimpleNamespace(kv_quant_runtime_enabled=False, kv_mode="rot_int8"),
    )
    assert (
        srv._resolve_smode_kv_quant_active(
            st, args=st.args, runtime=st.runtime, mode_wire="smode_std", stats=None
        )
        == "off"
    )
    # Live kv_int8_nax_attend launch cut reports "qsa-int8".
    assert (
        srv._resolve_smode_kv_quant_active(
            st,
            args=st.args,
            runtime=st.runtime,
            mode_wire="smode_std",
            stats={"launch_cuts": {"kv_int8_nax_attend": 12}},
        )
        == "qsa-int8"
    )
    # Live TensorOffsetQSACache with kv_i8 bank reports "qsa-int8".
    st.runtime.cache = [SimpleNamespace(kv_i8=object())]
    assert (
        srv._resolve_smode_kv_quant_active(
            st, args=st.args, runtime=st.runtime, mode_wire="smode_std", stats=None
        )
        == "qsa-int8"
    )
    # Lossless always returns paged_kv ("off").
    assert (
        srv._resolve_smode_kv_quant_active(
            st, args=st.args, runtime=st.runtime, mode_wire="lossless", stats=None
        )
        == "off"
    )

    # prefill_native_pct hunk #3: explicit int steps serialize exact %, 0/0 -> None.
    m_live = srv._compute_stage_native_metrics(
        None, stats={"prefill_native_steps": 3, "prefill_total_steps": 4}
    )
    assert m_live["prefill_native_pct"] == 75.0
    m_zero_int = srv._compute_stage_native_metrics(
        None,
        stats={"prefill_native_steps": 0, "prefill_total_steps": 4, "prefill_native_pct": None},
    )
    assert m_zero_int["prefill_native_steps"] == 0
    assert m_zero_int["prefill_native_pct"] == 0.0
    m_null = srv._compute_stage_native_metrics(
        None, stats={"prefill_native_steps": None, "prefill_total_steps": 4}
    )
    assert m_null["prefill_native_pct"] is None
    m_empty = srv._compute_stage_native_metrics(
        None, stats={"prefill_native_steps": 0, "prefill_total_steps": 0}
    )
    assert m_empty["prefill_native_pct"] is None


def test_prefix_reuse_splice_warn_and_cancel_flush(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from test_server_openai import _fake_state
    from mtplx.engine import sites
    from mtplx.server import openai as srv

    # /health reads the session's prefill steps only while the process-wide
    # counters are empty, and an earlier test's generation leaves them filled.
    sites.reset_prefill_steps()

    st = _fake_state()
    st.overdrive = OverdriveGovernor(
        mode=OVERDRIVE_MODE_OFF,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(gpu_avg=73.1, tcmb=86.0),
        freq_reader=lambda: 658,
        gpu_power_reader=lambda: 7.16,
        cltm_reader=lambda: (86.0, "P3 \u00b7 636 MHz"),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    st.overdrive.poll_once(now=1.0)

    # Replay D1 Step 1 (cold) -> Step 2 (100% reuse + new web_fetch tokens).
    r1 = {
        "request_id": "req-1",
        "session_id": "sess-d1",
        "prompt_tokens": 11624,
        "cached_tokens": 0,
        "completion_tokens": 10573,
        "prefill_native_steps": 6,
        "prefill_total_steps": 6,
        "draft_native_rounds": 99,
        "draft_total_rounds": 100,
        "verify_native_rounds": 100,
        "verify_total_rounds": 100,
    }
    srv._record_request_metrics(st, r1)
    assert r1["prefix_reuse_pct"] is None
    assert r1["prompt_cached_share_pct"] == 0.0
    assert r1["gpu_temp_avg_c"] == 73.1
    assert r1["soc_hotspot_temp_c"] == 86.0
    assert r1["soc_hotspot_sensor"] == "TCMb"
    assert r1["gpu_freq_mhz"] == 658
    assert r1["gpu_power_w"] == 7.16
    assert r1["gpu_cltm_clamped_pct"] == 86.0

    r2 = {
        "request_id": "req-2",
        "session_id": "sess-d1",
        "prompt_tokens": 39438,
        "cached_tokens": 22197,
        "completion_tokens": 248,
        "committed_reasoning_canonicalization": {
            "token_splice": {"spans": 8, "stopped_reason": "window_exceeded"}
        },
        "prefill_native_steps": 9,
        "prefill_total_steps": 10,
        "draft_native_rounds": 50,
        "draft_total_rounds": 50,
        "verify_native_rounds": 49,
        "verify_total_rounds": 50,
    }
    srv._record_request_metrics(st, r2)
    assert r2["prefix_reuse_pct"] == 100.0
    assert r2["prompt_cached_share_pct"] == round(22197 / 39438 * 100.0, 2)
    assert r2["cumulative_prefix_reuse_pct"] == 100.0
    assert r2["splice_span_count"] == 8
    assert r2["splice_stopped_reason"] == "window_exceeded"
    assert r2["session_native_round_pct_weighted"] == pytest.approx(149 / 150 * 100.0, abs=0.01)

    # /health receives accumulated prefill_native_pct.
    hf = srv._runtime_receipt_health_fields(st)
    assert hf["prefill_native_steps"] == 15
    assert hf["prefill_total_steps"] == 16
    assert hf["prefill_native_pct"] == pytest.approx(93.75, abs=0.01)

    # BPE splice stopped_reason + warn-once > 128 spans (default preserves legacy receipt).
    vocab = {1: "a", 2: "b", 3: "ab", 9: "X", 10: "Y"}
    tok = SimpleNamespace(decode=lambda ids: "".join(vocab[i] for i in ids))
    out_legacy, rec_legacy = srv._splice_committed_token_ids([1, 2, 9], [3, 10], tok)
    assert out_legacy == [3, 9]
    assert "stopped_reason" not in rec_legacy
    _, rec_win = srv._splice_committed_token_ids(
        [1, 2, 9], [3, 10], tok, include_stopped_reason=True
    )
    assert rec_win["stopped_reason"] == "window_exceeded"

    srv._COMMITTED_SPLICE_WARNED = False
    with caplog.at_level(logging.WARNING, logger="mtplx.server"):
        _, rec_cap = srv._splice_committed_token_ids(
            [1, 2] * 140,
            [3] * 140,
            tok,
            max_spans=130,
            include_stopped_reason=True,
        )
    assert rec_cap["spans"] == 130
    assert rec_cap["stopped_reason"] == "max_spans_exceeded"
    warn_lines = [r.message for r in caplog.records if "BPE token splice used" in r.message]
    assert len(warn_lines) == 1

    # Cancel flush on client_disconnected emits native % + decline_counters + energy_joules.
    energy_seq = [(EnergySource.IOREPORT, 100.0), (EnergySource.IOREPORT, 142.5)]
    monkeypatch.setattr(srv, "detect_energy_telemetry", lambda: energy_seq.pop(0))
    health_seq = [
        {"sites": {"qwen4.draft": {"native": 10}, "qwen4.verify": {"native": 10}}},
        {
            "sites": {
                "qwen4.draft": {"native": 30, "fallback": {"q4_draft": 5}},
                "qwen4.verify": {"native": 34, "fallback": {"resting": 1}},
            }
        },
    ]
    monkeypatch.setattr(srv, "_native_engine_health", lambda *_a, **_k: health_seq.pop(0))
    srv._capture_request_telemetry_baseline(st, "req-cancel-1")
    srv._record_stream_cancellation_metric(
        st,
        response_id="req-cancel-1",
        session_id="sess-d1",
        prompt_tokens=1000,
        streamed_completion_tokens=64,
        stream_started_s=0.0,
        reason="client_disconnected",
        request_observability={"draft_native_pct": None, "energy_joules": None},
        client_disconnected=True,
    )
    cancel_row = st.last_metrics[-1]
    assert cancel_row["cancellation_reason"] == "client_disconnected"
    assert cancel_row["energy_joules"] == 42.5
    assert cancel_row["draft_native_rounds"] == 20
    assert cancel_row["draft_total_rounds"] == 25
    assert cancel_row["draft_native_pct"] == 80.0
    assert cancel_row["verify_native_rounds"] == 24
    assert cancel_row["verify_total_rounds"] == 25
    assert cancel_row["verify_native_pct"] == 96.0
    assert cancel_row["native_round_pct"] == 80.0
    assert cancel_row["decline_counters"] == {"q4_draft": 5, "resting": 1}


def test_ngram_table_ram_alias_and_ssd_default() -> None:
    """ram -> gpu alias works everywhere and default is 'ssd' across all surfaces."""
    from mtplx import cli
    from mtplx.commands import public as pub
    from mtplx.server import openai as srv

    assert NGRAM_TABLE_CHOICES == ("auto", "gpu", "ssd")
    assert "ram" in NGRAM_TABLE_CLI_CHOICES
    assert normalize_ngram_table_mode(None) == "ssd"
    assert normalize_ngram_table_mode("") == "ssd"
    assert normalize_ngram_table_mode("auto") == "auto"
    assert normalize_ngram_table_mode("ram") == "gpu"
    assert normalize_ngram_table_mode("RAM") == "gpu"
    assert normalize_ngram_table_mode("gpu") == "gpu"
    assert normalize_ngram_table_mode("ssd") == "ssd"
    assert ngram_table_to_ple_gpu_env(None) == "0"
    assert ngram_table_to_ple_gpu_env("ram") == "1"
    assert ngram_table_to_ple_gpu_env("auto") == "auto"

    # Bare server parse_args defaults to 'ssd' and normalizes 'ram' -> 'gpu'.
    assert srv.parse_args([]).ngram_table == "ssd"
    assert srv.parse_args(["--ngram-table", "ram"]).ngram_table == "gpu"
    assert srv.parse_args(["--ngram-table", "auto"]).ngram_table == "auto"

    # CLI parser defaults to 'ssd' and accepts 'ram' on both `serve` and `start`.
    parser = cli.build_parser()
    ns_default = parser.parse_args(["serve", "--model", "dummy-model"])
    assert ns_default.ngram_table == "ssd"
    ns_ram = parser.parse_args(["serve", "--model", "dummy-model", "--ngram-table", "ram"])
    assert ns_ram.ngram_table == "ram"
    assert pub._normalize_ngram_table_public(ns_ram.ngram_table) == "gpu"
    ns_start = parser.parse_args(["start", "--ngram-table", "ram"])
    assert ns_start.ngram_table == "ram"
    assert pub._normalize_ngram_table_public(ns_start.ngram_table) == "gpu"


def test_p1_1_stale_max_recovery_preserves_live_bare_overdrive_owner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-1: pid-less max-active.json owned by live Overdrive must NOT restore fans to auto."""
    import json

    marker = tmp_path / "max-active.json"
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", marker)
    restores: list[str] = []
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_k: (restores.append("auto") or {"ok": True}),
    )

    assert thermal.set_overdrive_fan_owner(os.getpid(), owner_token="tok-live", marker_path=marker)
    raw = json.loads(marker.read_text(encoding="utf-8"))
    assert "pid" not in raw
    assert raw["overdrive_owner_pid"] == os.getpid()

    rec_live = thermal.check_and_recover_stale_max()
    assert rec_live == {"recovered": False, "stale_pid": os.getpid(), "still_running": True}
    assert restores == []
    assert marker.exists()

    # Once the Overdrive lease expires, stale recovery restores auto and removes the marker.
    raw["overdrive_owner_expires_at"] = 1.0
    marker.write_text(json.dumps(raw), encoding="utf-8")
    rec_expired = thermal.check_and_recover_stale_max()
    assert rec_expired["recovered"] is True
    assert restores == ["auto"]
    assert not marker.exists()


def test_p1_2_overdrive_fan_lease_eperm_ttl_refresh_and_handoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """P1-2: EPERM returns False; missing/expired TTL rejected; refresh + token + mode_change handoff."""
    import json

    marker = tmp_path / "max-active.json"
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", marker)

    # 1. PermissionError proves PID reuse by another UID -> dead.
    with monkeypatch.context() as mp:
        mp.setattr(
            thermal.os,
            "kill",
            lambda _pid, _sig: (_ for _ in ()).throw(PermissionError("EPERM")),
        )
        assert thermal._overdrive_owner_pid_alive(12345) is False
        assert thermal.set_overdrive_fan_owner(12345, owner_token="tok-a", now=100.0, marker_path=marker)
        assert thermal.has_active_overdrive_fan_owner(marker_path=marker, now=110.0) is False

    # 2. Missing or expired lease is rejected; MaxSession resumes reassert_once.
    marker.write_text(json.dumps({"overdrive_owner_pid": os.getpid()}), encoding="utf-8")
    assert thermal.has_active_overdrive_fan_owner(marker_path=marker) is False

    assert thermal.set_overdrive_fan_owner(
        os.getpid(), owner_token="tok-ttl", ttl_seconds=10.0, now=1000.0, marker_path=marker
    )
    assert thermal.has_active_overdrive_fan_owner(marker_path=marker, now=1005.0) is True
    assert thermal.has_active_overdrive_fan_owner(marker_path=marker, now=1010.0) is False

    calls: list[str] = []
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **_k: (calls.append(profile) or {"ok": True}),
    )
    sess = thermal.MaxSession(reassert_interval_s=60.0)
    sess.active = True
    assert sess.reassert_once()["ok"] is True
    assert calls == ["performance"]

    # 3. Token check blocks wrong token from clearing lease.
    assert thermal.clear_overdrive_fan_owner(os.getpid(), owner_token="wrong", marker_path=marker) is False
    assert marker.exists()
    assert thermal.clear_overdrive_fan_owner(os.getpid(), owner_token="tok-ttl", marker_path=marker) is True
    assert not marker.exists()

    # 4. Governor writes token + TTL, refreshes on manual fan re-assert, and preserves lease on mode_change.
    def _stub_pm() -> Any:
        return SimpleNamespace(
            enable_high_power_mode=lambda: True,
            restore=lambda: True,
            last_error=None,
            live_powermode=2,
            _mutated=False,
            _mutated_battery=False,
        )

    clock_box = [100.0]
    wall_box = [5000.0]
    monkeypatch.setattr(thermal.time, "time", lambda: wall_box[0])
    gov1 = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(),
        freq_reader=lambda: 1620,
        fan_setter=lambda _t: True,
        power_mode_controller=_stub_pm(),
        clock=lambda: clock_box[0],
        fan_reassert_interval_s=60.0,
        marker_path=marker,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov1.start() is True
    m1 = json.loads(marker.read_text(encoding="utf-8"))
    assert m1["overdrive_owner_token"] == gov1._marker_fan_owner_token
    assert m1["overdrive_owner_expires_at"] == pytest.approx(5150.0)

    # Re-assert after 60s refreshes overdrive_owner_expires_at.
    clock_box[0] = 165.0
    wall_box[0] = 5065.0
    gov1.evaluate_temperature(74.0, now=165.0, thermal_pressure="nominal")
    m1_refreshed = json.loads(marker.read_text(encoding="utf-8"))
    assert m1_refreshed["overdrive_owner_expires_at"] == pytest.approx(5215.0)

    # Same-process replacement: new_gov starts, then prev_gov stops with mode_change.
    gov2 = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: _dual_telemetry(),
        freq_reader=lambda: 1620,
        fan_setter=lambda _t: True,
        power_mode_controller=_stub_pm(),
        clock=lambda: clock_box[0],
        fan_reassert_interval_s=60.0,
        marker_path=marker,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov2.start() is True
    assert gov2._marker_fan_owner_token != gov1._marker_fan_owner_token
    gov1.stop(reason="mode_change", preserve_max_fans=True)
    m_after_handoff = json.loads(marker.read_text(encoding="utf-8"))
    assert m_after_handoff["overdrive_owner_token"] == gov2._marker_fan_owner_token
    assert thermal.has_active_overdrive_fan_owner(marker_path=marker, now=5066.0) is True

    # Failed replacement stop cannot wipe gov2's lease even if _owns_marker_fan_lease was set.
    gov_bad = OverdriveGovernor(
        mode=OVERDRIVE_MODE_MAX,
        pstates=_m5_max_table(),
        chassis_class=CHASSIS_MACBOOK_PRO,
        fan_controller_available=False,
        telemetry_reader=lambda: _dual_telemetry(),
        freq_reader=lambda: 1620,
        fan_setter=lambda _t: True,
        power_mode_controller=_stub_pm(),
        marker_path=marker,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    assert gov_bad.start() is False
    gov_bad._owns_marker_fan_lease = True
    gov_bad.stop(reason="activation_failed", preserve_max_fans=True)
    assert json.loads(marker.read_text(encoding="utf-8"))["overdrive_owner_token"] == gov2._marker_fan_owner_token

    gov2.stop(reason="shutdown")
    assert not marker.exists()


def test_p1_3_cancel_and_error_flush_preserve_decline_counters_and_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-3: partial_engine merges first; None and {} never clobber real values or decline_counters."""
    from test_server_openai import _fake_state
    from mtplx.server import openai as srv

    st = _fake_state()
    monkeypatch.setattr(
        srv,
        "_partial_stream_engine_fields",
        lambda *_a, **_k: {
            "compute_mode": "lossless",
            "generation_mode": "mtp",
            "lossless": True,
            "draft_native_pct": 88.0,
            "energy_joules": 12.5,
            "decline_counters": {},
        },
    )

    # 1. Cancel flush: request_observability non-empty decline_counters & explicit fields win,
    #    while None / {} in request_observability never clobber partial_engine real values.
    srv._record_stream_cancellation_metric(
        st,
        response_id="req-p13-cancel-obs",
        session_id="sess-p13",
        prompt_tokens=128,
        streamed_completion_tokens=16,
        stream_started_s=0.0,
        reason="client_disconnected",
        request_observability={
            "compute_mode": "smode_std",
            "draft_native_pct": None,
            "energy_joules": None,
            "decline_counters": {"vision_fallback": 2},
        },
        client_disconnected=True,
    )
    row_obs = st.last_metrics[-1]
    assert row_obs["compute_mode"] == "smode_std"
    assert row_obs["draft_native_pct"] == 88.0
    assert row_obs["energy_joules"] == 12.5
    assert row_obs["decline_counters"] == {"vision_fallback": 2}

    # 2. Cancel flush: prefill outcome decline_counters survives empty {} in both layers.
    st.dashboard.prefill_outcomes.put(
        "req-p13-cancel-out",
        {"decline_counters": {"prefill_eager": 3}},
    )
    srv._record_stream_cancellation_metric(
        st,
        response_id="req-p13-cancel-out",
        session_id="sess-p13",
        prompt_tokens=128,
        streamed_completion_tokens=8,
        stream_started_s=0.0,
        reason="stream_cancelled",
        request_observability={"decline_counters": {}},
        client_disconnected=False,
    )
    assert st.last_metrics[-1]["decline_counters"] == {"prefill_eager": 3}

    # 3. Error flush: same guarantee in _record_stream_error_metric.
    srv._record_stream_error_metric(
        st,
        response_id="req-p13-err",
        session_id="sess-p13",
        prompt_tokens=128,
        streamed_completion_tokens=4,
        stream_started_s=0.0,
        error=RuntimeError("boom"),
        request_observability={
            "compute_mode": "smode_std",
            "draft_native_pct": None,
            "decline_counters": {"verify_eager": 4},
        },
    )
    row_err = st.last_metrics[-1]
    assert row_err["compute_mode"] == "smode_std"
    assert row_err["draft_native_pct"] == 88.0
    assert row_err["decline_counters"] == {"verify_eager": 4}

    # 4. Partial engine non-empty decline_counters survives request_observability {}.
    monkeypatch.setattr(
        srv,
        "_partial_stream_engine_fields",
        lambda *_a, **_k: {"decline_counters": {"q4_draft": 7}},
    )
    srv._record_stream_error_metric(
        st,
        response_id="req-p13-err-partial",
        session_id="sess-p13",
        prompt_tokens=64,
        streamed_completion_tokens=2,
        stream_started_s=0.0,
        error=RuntimeError("boom2"),
        request_observability={"decline_counters": {}},
    )
    assert st.last_metrics[-1]["decline_counters"] == {"q4_draft": 7}

    # 5. compiled_verify_admission.block_drafter.qsa_kv_int8_active seam check.
    assert (
        srv._resolve_smode_kv_quant_active(
            st,
            args=st.args,
            runtime=st.runtime,
            mode_wire="smode_std",
            stats={"compiled_verify_admission": {"block_drafter": {"qsa_kv_int8_active": True}}},
        )
        == "qsa-int8"
    )
