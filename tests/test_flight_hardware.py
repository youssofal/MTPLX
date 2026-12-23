"""Flight telemetry with injected readers only. No hardware or governor thread."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mtplx import overdrive as od


@pytest.fixture
def hw(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected subprocess or fan command")

    monkeypatch.setattr(od.subprocess, "Popen", forbidden)
    sensor = Mock(
        return_value=od.ThermalTelemetry(
            die_temp_c=70,
            fan_rpm=7200,
            fan_count=2,
            fan_min_rpm=None,
            fan_max_rpm=None,
            fan_mode="manual",
            temp_sensor="Tg",
            source="private",
            gpu_temp_avg_c=70,
            soc_hotspot_temp_c=80,
        )
    )
    monkeypatch.setattr(od, "read_thermal_telemetry", sensor)
    clock = Mock(return_value=10.0)
    power = Mock(return_value=8.5)
    gpu = Mock()
    gpu.sample_since_last.return_value = (640, 0.94)
    gpu.sample_cltm_since_last.return_value = (90, "private")
    monkeypatch.setattr(od, "IOReportGPUSampler", Mock(return_value=gpu))
    args = dict(
        pstates=od.GPUPStateTable((od.GPUPState(1, 640, 680),), 640, 640, 640),
        platform="darwin",
        clock=clock,
        env={},
        chassis_class=od.CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        power_mode_controller=object(),
        fan_setter=forbidden,
        pin_max_fans=True,
        thermal_pressure_reader=lambda: "nominal",
        register_lifecycle_hooks=False,
        gpu_power_reader=power,
        package_power_reader=lambda: 23.5,
    )
    return SimpleNamespace(sensor=sensor, clock=clock, power=power, gpu=gpu, args=args)


def test_passive_flight_has_its_own_gpu_interval_and_fresh_sensors(hw):
    gov = od.OverdriveGovernor(**hw.args)
    request_gpu = hw.gpu
    od.IOReportGPUSampler.return_value = flight_gpu = Mock()
    flight_gpu.sample_since_last.return_value = (1500, 0.875)
    flight_gpu.sample_cltm_since_last.return_value = (0, None)
    assert "gpu_freq_mhz" not in gov.flight_telemetry_snapshot()  # prime the interval
    hw.clock.return_value += 1
    hw.sensor.return_value = replace(hw.sensor.return_value, fan_rpm=7800, gpu_temp_avg_c=73)
    assert gov.flight_telemetry_snapshot() == {
        "gpu_freq_mhz": 1500,
        "gpu_active_residency_pct": 87.5,
        "gpu_cltm_clamped_pct": 0,
        "gpu_power_w": 8.5,
        "package_w": 23.5,
        "gpu_temp_avg_c": 73,
        "soc_hotspot_temp_c": 80,
        "fan_rpm": 7800,
        "telemetry_age_s": 0,
    }
    hw.sensor.assert_called_with(allow_subprocess=False)
    request_gpu.sample_since_last.assert_not_called()
    health = gov.health_payload(refresh_if_stale=False)
    assert health["fan_rpm"] == 7200 and health["gpu_freq_mhz"] is None
    receipt = gov.cached_telemetry_snapshot()
    assert receipt["gpu_freq_mhz"] == 640 and receipt["gpu_temp_avg_c"] == 70
    hw.clock.return_value += 60
    assert "gpu_freq_mhz" not in gov.flight_telemetry_snapshot()


def test_active_flight_reads_only_the_latest_poll(hw):
    gov = od.OverdriveGovernor(mode="max", **hw.args)
    gov._refresh_passive_locked()
    hw.clock.return_value += 1
    row = gov.flight_telemetry_snapshot()
    assert row["telemetry_age_s"] == 1 and row["gpu_active_residency_pct"] == 94
    assert row["gpu_power_w"] == 8.5 and row["gpu_cltm_clamped_pct"] == 90
    assert hw.sensor.call_count == 2  # construction and one poll
    hw.gpu.sample_since_last.assert_called_once()
    hw.power.assert_called_once()
    hw.power.return_value = None
    hw.gpu.sample_since_last.return_value = (None, None)
    gov._refresh_passive_locked()
    row = gov.flight_telemetry_snapshot()
    assert set(row) == {
        "fan_rpm",
        "gpu_temp_avg_c",
        "soc_hotspot_temp_c",
        "package_w",
        "telemetry_age_s",
    }
    assert gov.health_payload(refresh_if_stale=False)["gpu_power_w"] == 8.5
    hw.clock.return_value += 30
    assert gov.flight_telemetry_snapshot() == {}


def test_missing_invalid_and_busy_readings(hw):
    hw.sensor.return_value = replace(
        hw.sensor.return_value,
        gpu_temp_avg_c=float("nan"),
        soc_hotspot_temp_c=float("inf"),
        fan_rpm=True,
    )
    hw.power.side_effect = OSError
    gov = od.OverdriveGovernor(freq_reader=lambda: 0, **hw.args)
    assert gov.flight_telemetry_snapshot() == {
        "gpu_freq_mhz": 0,
        "package_w": 23.5,
        "telemetry_age_s": 0,
    }
    gov._lock = Mock()
    gov._lock.acquire.return_value = False
    assert gov.flight_telemetry_snapshot() == {}
    gov._lock.acquire.assert_called_once_with(blocking=False)
