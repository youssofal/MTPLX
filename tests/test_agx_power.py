"""CPU-only unit tests for mtplx.agx_power (fake IOKit shim) and passive live_powermode.

Strictly zero live IOKit writes, zero live thermalforge calls, zero GPU runs.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mtplx import agx_power, overdrive
from mtplx.agx_power import (
    FORBID_LIVE_ENV,
    MIN_POWER_CAP_MW,
    UNCAP_SENTINEL_MW,
    AGXPowerCap,
    AGXPowerCapError,
    AGXPowerState,
    DarwinAGXIOKitBackend,
    assert_uncapped,
    probe_agx_power_support,
    validate_power_cap_mw,
)


@pytest.fixture(autouse=True)
def _forbid_all_live_hardware_writes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Guarantee zero live AGX IOKit or thermalforge writes during tests."""
    monkeypatch.setenv(FORBID_LIVE_ENV, "1")
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    monkeypatch.setenv("MTPLX_FAN_LOCK_PATH", str(tmp_path / "no-fan.lock"))
    monkeypatch.setenv("MTPLX_THERMAL_CONTROL_LOG", str(tmp_path / "thermal-control.log"))


class _FakeAGXIOKitShim:
    """Deterministic fake IOKit shim recording every AGXAccelerator property write."""

    def __init__(
        self,
        *,
        idle_ceiling_mw: int | None = 181_795,
        ppm_max_mw: int | None = 181_795,
        filtered_mw: int | None = 120,
        gpu_max_mw: int | None = 207_816,
        fail_writes: bool = False,
    ) -> None:
        self.idle_ceiling_mw = idle_ceiling_mw
        self.current_max_mw = idle_ceiling_mw
        self.ppm_max_mw = ppm_max_mw
        self.filtered_mw = filtered_mw
        self.gpu_max_mw = gpu_max_mw
        self.fail_writes = fail_writes
        self.writes: list[int] = []

    def read_properties(self) -> AGXPowerState:
        return AGXPowerState(
            max_gpu_abs_power_mw=self.current_max_mw,
            ppm_gpu_power_max_mw=self.ppm_max_mw,
            filtered_gpu_power_mw=self.filtered_mw,
            gpu_max_power_mw=self.gpu_max_mw,
        )

    def set_max_gpu_absolute_power_mw(self, target_mw: int) -> None:
        if self.fail_writes:
            raise AGXPowerCapError("simulated IOKit write failure")
        val = int(target_mw)
        self.writes.append(val)
        if val == UNCAP_SENTINEL_MW:
            self.current_max_mw = self.idle_ceiling_mw
        else:
            self.current_max_mw = val


class _FakeWatchdogProc:
    def __init__(self, pid: int = 424242) -> None:
        self.pid = pid
        self.terminated = False
        self._alive = True

    def poll(self) -> int | None:
        return None if self._alive else 0

    def terminate(self) -> None:
        self.terminated = True
        self._alive = False

    def wait(self, timeout: float | None = None) -> int:
        self._alive = False
        return 0


# ---------------------------------------------------------------------------
# 1. Boot probe & fanless / non-macOS fail-closed refusal
# ---------------------------------------------------------------------------


def test_boot_probe_refuses_fanless_and_non_macos_and_unreadable():
    shim = _FakeAGXIOKitShim()

    res_air = probe_agx_power_support(
        backend=shim, fan_count_reader=lambda: 0, platform="darwin"
    )
    assert res_air.supported is False
    assert res_air.fan_count == 0
    assert res_air.reason is not None and "fanless" in res_air.reason.lower()

    res_unknown_fans = probe_agx_power_support(
        backend=shim, fan_count_reader=lambda: None, platform="darwin"
    )
    assert res_unknown_fans.supported is False
    assert "fnum" in (res_unknown_fans.reason or "").lower()

    res_linux = probe_agx_power_support(
        backend=shim, fan_count_reader=lambda: 2, platform="linux"
    )
    assert res_linux.supported is False
    assert "macos" in (res_linux.reason or "").lower()

    unreadable_shim = _FakeAGXIOKitShim(idle_ceiling_mw=None)
    res_unreadable = probe_agx_power_support(
        backend=unreadable_shim, fan_count_reader=lambda: 2, platform="darwin"
    )
    assert res_unreadable.supported is False
    assert "unreadable" in (res_unreadable.reason or "").lower()

    res_ok = probe_agx_power_support(
        backend=shim, fan_count_reader=lambda: 2, platform="darwin"
    )
    assert res_ok.supported is True
    assert res_ok.reason is None
    assert res_ok.fan_count == 2
    assert res_ok.state.max_gpu_abs_power_mw == 181_795


def test_fanless_mac_refuses_cap_write_and_leaves_no_marker(tmp_path: Path):
    shim = _FakeAGXIOKitShim()
    lock_path = tmp_path / "agx-power-cap.lock"
    cap = AGXPowerCap(
        backend=shim,
        fan_count_reader=lambda: 0,
        lock_path=lock_path,
        watchdog_spawner=lambda **_kw: _FakeWatchdogProc(),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    with pytest.raises(AGXPowerCapError, match="Fanless"):
        cap.set_cap_mw(22_000)
    assert shim.writes == []
    assert not lock_path.exists()


# ---------------------------------------------------------------------------
# 2. Hard floor clamping (>= 15,000 mW) & strict 0 rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_val", [0, 0.0, -1, -1000, -50_000, False, True, float("nan"), float("inf")])
def test_zero_and_invalid_values_strictly_rejected(bad_val: Any):
    with pytest.raises(ValueError):
        validate_power_cap_mw(bad_val)


def test_zero_rejection_mentions_338_mhz_trap_and_never_writes(tmp_path: Path):
    shim = _FakeAGXIOKitShim()
    lock_path = tmp_path / "agx-power-cap.lock"
    cap = AGXPowerCap(
        backend=shim,
        fan_count_reader=lambda: 2,
        lock_path=lock_path,
        watchdog_spawner=lambda **_kw: _FakeWatchdogProc(),
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    with pytest.raises(ValueError, match="338 MHz"):
        cap.set_cap_mw(0)
    with pytest.raises(ValueError, match="338 MHz"):
        cap.set_cap_watts(0.0)
    assert shim.writes == []
    assert not lock_path.exists()


def test_floor_clamping_enforces_15000_mw_minimum(tmp_path: Path):
    shim = _FakeAGXIOKitShim()
    lock_path = tmp_path / "agx-power-cap.lock"
    spawned: list[_FakeWatchdogProc] = []

    def _spawn(**_kw: Any) -> _FakeWatchdogProc:
        wd = _FakeWatchdogProc()
        spawned.append(wd)
        return wd

    cap = AGXPowerCap(
        backend=shim,
        fan_count_reader=lambda: 2,
        lock_path=lock_path,
        watchdog_spawner=_spawn,
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    # Positive value below 15,000 mW is clamped up to 15,000 mW (never writes <15W).
    receipt = cap.set_cap_mw(8_000)
    assert receipt["applied_mw"] == MIN_POWER_CAP_MW
    assert receipt["clamped_to_floor"] is True
    assert shim.writes == [15_000]
    assert lock_path.is_file()
    marker = json.loads(lock_path.read_text(encoding="utf-8"))
    assert marker["cap_mw"] == 15_000
    assert marker["clamped_to_floor"] is True

    # Strict mode rejects < 15,000 mW instead of clamping.
    with pytest.raises(ValueError, match="hard safety floor"):
        cap.set_cap_mw(14_999, clamp_floor=False)

    # Normal cap >= 15,000 mW applies verbatim.
    receipt_22 = cap.set_cap_watts(22.0)
    assert receipt_22["applied_mw"] == 22_000
    assert receipt_22["clamped_to_floor"] is False
    assert shim.writes == [15_000, 22_000]

    # Uncap always writes -1000, removes marker, and stops watchdog.
    uncap_res = cap.uncap()
    assert uncap_res["sentinel_mw"] == UNCAP_SENTINEL_MW
    assert shim.writes == [15_000, 22_000, -1000]
    assert not lock_path.exists()
    assert spawned[0].terminated is True


def test_context_manager_uncaps_on_exception_and_rollback_on_write_failure(tmp_path: Path):
    shim = _FakeAGXIOKitShim()
    lock_path = tmp_path / "agx-ctx.lock"
    wd = _FakeWatchdogProc()

    with pytest.raises(RuntimeError, match="boom"):
        with AGXPowerCap(
            backend=shim,
            fan_count_reader=lambda: 2,
            lock_path=lock_path,
            watchdog_spawner=lambda **_kw: wd,
            register_lifecycle_hooks=False,
            platform="darwin",
        ) as cap:
            cap.set_cap_mw(22_000)
            assert lock_path.is_file()
            raise RuntimeError("boom")

    assert shim.writes == [22_000, UNCAP_SENTINEL_MW]
    assert not lock_path.exists()
    assert wd.terminated is True

    # Write failure rolls back marker and stops watchdog cleanly.
    fail_shim = _FakeAGXIOKitShim(fail_writes=True)
    wd_fail = _FakeWatchdogProc()
    lock_fail = tmp_path / "agx-fail.lock"
    cap_fail = AGXPowerCap(
        backend=fail_shim,
        fan_count_reader=lambda: 2,
        lock_path=lock_fail,
        watchdog_spawner=lambda **_kw: wd_fail,
        register_lifecycle_hooks=False,
        platform="darwin",
    )
    with pytest.raises(AGXPowerCapError, match="simulated IOKit write failure"):
        cap_fail.set_cap_mw(22_000)
    assert not lock_fail.exists()
    assert wd_fail.terminated is True


def test_darwin_backend_defense_in_depth_forbid_live_and_unsafe_floor(monkeypatch: pytest.MonkeyPatch):
    backend = DarwinAGXIOKitBackend()
    # Autouse fixture sets MTPLX_AGX_POWER_FORBID_LIVE=1 -> must refuse any live write.
    with pytest.raises(AGXPowerCapError, match=FORBID_LIVE_ENV):
        backend.set_max_gpu_absolute_power_mw(22_000)

    # Even if env guard is cleared, backend rejects 0 and < 15,000 mW before touching IOKit.
    monkeypatch.setenv(FORBID_LIVE_ENV, "0")
    with pytest.raises(ValueError, match="Refused unsafe AGX target"):
        backend.set_max_gpu_absolute_power_mw(0)
    with pytest.raises(ValueError, match="Refused unsafe AGX target"):
        backend.set_max_gpu_absolute_power_mw(14_999)


# ---------------------------------------------------------------------------
# 3. assert_uncapped() verification
# ---------------------------------------------------------------------------


def test_assert_uncapped_checks_marker_and_ceiling(tmp_path: Path):
    shim = _FakeAGXIOKitShim(idle_ceiling_mw=181_795, ppm_max_mw=181_795)
    lock_path = tmp_path / "agx-cap.lock"

    # Clean idle state passes both explicit and inferred ceiling.
    rec = assert_uncapped(expected_mw=181_795, lock_path=lock_path, backend=shim)
    assert rec["ok"] is True
    assert rec["max_gpu_abs_power_mw"] == 181_795
    assert rec["lock_marker_present"] is False

    rec_auto = assert_uncapped(lock_path=lock_path, backend=shim)
    assert rec_auto["expected_mw"] == 181_795

    # Stranded lock marker fails even if hardware reads 181,795 mW.
    lock_path.write_text('{"pid": 123, "cap_mw": 22000}\n', encoding="utf-8")
    with pytest.raises(AGXPowerCapError, match="lock marker still present"):
        assert_uncapped(expected_mw=181_795, lock_path=lock_path, backend=shim)
    lock_path.unlink()

    # Stranded cap / lower ceiling fails.
    shim.current_max_mw = 22_000
    with pytest.raises(AGXPowerCapError, match="below expected uncapped ceiling"):
        assert_uncapped(expected_mw=181_795, lock_path=lock_path, backend=shim)

    # Unreadable property fails closed.
    shim.current_max_mw = None
    with pytest.raises(AGXPowerCapError, match="Unable to read"):
        assert_uncapped(expected_mw=181_795, lock_path=lock_path, backend=shim)


# ---------------------------------------------------------------------------
# 4. Detached watchdog survives parent SIGKILL and emits -1000 uncap + cleanup
# ---------------------------------------------------------------------------


def test_detached_watchdog_survives_parent_sigkill_and_uncaps(tmp_path: Path):
    """Real detached watchdog subprocess (with --test-sink-file, zero live IOKit)
    detects SIGKILL of parent, writes -1000 uncap event, and deletes lock marker."""
    lock_path = tmp_path / "sigkill-agx.lock"
    sink_path = tmp_path / "watchdog-sink.json"
    ready_path = tmp_path / "parent-ready.json"

    parent_code = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "from mtplx.agx_power import AGXPowerCap, AGXPowerState\n"
        "class _Shim:\n"
        "    def read_properties(self):\n"
        "        return AGXPowerState(181795, 181795, 100, 207816)\n"
        "    def set_max_gpu_absolute_power_mw(self, v):\n"
        "        pass\n"
        "cap = AGXPowerCap(\n"
        "    backend=_Shim(),\n"
        "    fan_count_reader=lambda: 2,\n"
        "    lock_path=sys.argv[1],\n"
        "    watchdog_poll_s=0.1,\n"
        "    register_lifecycle_hooks=False,\n"
        "    platform='darwin',\n"
        "    test_sink_file=sys.argv[2],\n"
        ")\n"
        "res = cap.set_cap_mw(22000)\n"
        "Path(sys.argv[3]).write_text(json.dumps({'pid': os.getpid(), 'wd_pid': res['watchdog_pid']}))\n"
        "time.sleep(30)\n"
    )
    repo_root = str(Path(__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env[FORBID_LIVE_ENV] = "1"

    parent = subprocess.Popen(
        [sys.executable, "-P", "-c", parent_code, str(lock_path), str(sink_path), str(ready_path)],
        cwd=repo_root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not ready_path.exists() and time.monotonic() < deadline:
            if parent.poll() is not None:
                raise AssertionError(
                    f"Parent helper exited early rc={parent.returncode}: {parent.stderr.read()}"
                )
            time.sleep(0.05)
        assert ready_path.exists(), "Parent helper did not signal ready"
        info = json.loads(ready_path.read_text(encoding="utf-8"))
        assert lock_path.is_file()
        assert isinstance(info["wd_pid"], int) and info["wd_pid"] > 0

        # Hard-kill parent with SIGKILL (atexit/finally CANNOT run!).
        os.kill(parent.pid, signal.SIGKILL)
        parent.wait(timeout=5.0)

        # Detached watchdog must notice parent death, write -1000 to sink, and unlink lock.
        wd_deadline = time.monotonic() + 8.0
        while (not sink_path.exists() or lock_path.exists()) and time.monotonic() < wd_deadline:
            time.sleep(0.05)

        assert sink_path.is_file(), "Detached watchdog did not emit uncap event after SIGKILL"
        sink_doc = json.loads(sink_path.read_text(encoding="utf-8"))
        assert sink_doc["event"] == "watchdog_uncap"
        assert sink_doc["parent_pid"] == parent.pid
        assert sink_doc["sentinel_mw"] == UNCAP_SENTINEL_MW
        assert not lock_path.exists(), "Detached watchdog did not clear lock marker"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5.0)


def test_watchdog_exits_quietly_when_lock_cleared_normally(tmp_path: Path):
    """When parent uncaps cleanly (removing lock file), watchdog exits without extra uncap."""
    lock_path = tmp_path / "clean-agx.lock"
    sink_path = tmp_path / "clean-sink.json"
    lock_path.write_text('{"pid": 1, "cap_mw": 22000}\n', encoding="utf-8")

    # Remove lock before watchdog loop sees dead parent -> exits cleanly with no uncap write.
    lock_path.unlink()
    rc = agx_power._run_detached_watchdog(
        parent_pid=os.getpid(),
        lock_path=lock_path,
        poll_interval_s=0.05,
        test_sink_file=sink_path,
    )
    assert rc == 0
    assert not sink_path.exists()


# ---------------------------------------------------------------------------
# 5. Passive live_powermode verification in mtplx.overdrive (mode="off")
# ---------------------------------------------------------------------------


def test_decode_iokit_pm_section_powermode():
    assert overdrive._decode_iokit_pm_section_powermode(0, 0) == 0
    assert overdrive._decode_iokit_pm_section_powermode(1, 0) == 1
    assert overdrive._decode_iokit_pm_section_powermode(2, 0) == 2
    assert overdrive._decode_iokit_pm_section_powermode(0, 1) == 2
    assert overdrive._decode_iokit_pm_section_powermode(None, 1) == 2
    assert overdrive._decode_iokit_pm_section_powermode(None, 0) is None
    assert overdrive._decode_iokit_pm_section_powermode(None, None) is None


def test_overdrive_passive_mode_off_populates_live_powermode_zero_subprocesses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """In mode='off' (e.g. Max Fans), OverdriveGovernor probes live powermode
    with zero subprocesses so /health and request logs report powermode=2 accurately."""

    def _forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"subprocess.run forbidden in mode='off': {args!r}")

    pm_state = {"ac": 2, "batt": 2}
    monkeypatch.setattr(overdrive.subprocess, "run", _forbid_subprocess)
    monkeypatch.setattr(overdrive.sys, "platform", "darwin")
    monkeypatch.setattr(
        overdrive,
        "_read_powermodes_iokit",
        lambda: (pm_state["ac"], pm_state["batt"]),
    )

    pm_ctrl = overdrive.PowerModeController(
        backup_path=tmp_path / "pm.json",
        recover_on_init=False,
    )
    gov = overdrive.OverdriveGovernor(
        mode=overdrive.OVERDRIVE_MODE_OFF,
        chassis_class=overdrive.CHASSIS_MACBOOK_PRO,
        fan_controller_available=True,
        telemetry_reader=lambda: overdrive.ThermalTelemetry(
            die_temp_c=71.2,
            fan_rpm=7826,
            fan_count=2,
            fan_min_rpm=2317,
            fan_max_rpm=7826,
            fan_mode="manual",
            temp_sensor="Tg_avg",
            source="stub",
            gpu_temp_avg_c=71.2,
            soc_hotspot_temp_c=81.0,
            soc_hotspot_sensor="TCMb",
            tcmb_c=81.0,
        ),
        freq_reader=lambda: 650,
        power_mode_controller=pm_ctrl,
        thermal_pressure_reader=lambda: "heavy",
        register_lifecycle_hooks=False,
        platform="darwin",
    )

    # Populated immediately at init (even before poll_once / health_payload).
    snap = gov.cached_telemetry_snapshot()
    assert snap["powermode"] == 2
    hp = gov.health_payload(refresh_if_stale=False)
    assert hp["live_powermode"] == 2
    assert hp["high_power_mode_active"] is True
    assert hp["thermal_throttling_source"] == "apple_cltm"

    # Dynamically reflects user toggling High Power Mode -> Automatic (0) on refresh.
    pm_state["ac"] = 0
    pm_state["batt"] = 0
    gov.poll_once(now=10.0)
    hp_auto = gov.health_payload(refresh_if_stale=False)
    assert hp_auto["live_powermode"] == 0
    assert hp_auto["high_power_mode_active"] is False
    assert gov.cached_telemetry_snapshot()["powermode"] == 0
    gov.stop()


def test_overdrive_passive_mode_off_non_macos_stays_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    monkeypatch.setattr(
        overdrive,
        "_read_powermodes_iokit",
        lambda: (_ for _ in ()).throw(AssertionError("must not call darwin IOKit on linux")),
    )
    pm_ctrl = overdrive.PowerModeController(
        backup_path=tmp_path / "pm-linux.json",
        recover_on_init=False,
    )
    gov = overdrive.OverdriveGovernor(
        mode=overdrive.OVERDRIVE_MODE_OFF,
        power_mode_controller=pm_ctrl,
        register_lifecycle_hooks=False,
        platform="linux",
    )
    hp = gov.health_payload(refresh_if_stale=False)
    assert hp["live_powermode"] is None
    assert hp["high_power_mode_active"] is False
    gov.stop()
