from mtplx import thermal
import json
import os
import subprocess
import threading as _threading
import time as _time
from types import SimpleNamespace

import pytest

_REAL_DAEMON_SOCKET_SEND = thermal._daemon_socket_send
_DEFAULT_DAEMON_SOCKET = thermal.THERMALFORGE_DAEMON_SOCKET
_DEFAULT_LEGACY_DAEMON_SOCKET = thermal.THERMALFORGE_LEGACY_DAEMON_SOCKET


@pytest.fixture(autouse=True)
def _default_no_daemon_socket(monkeypatch, tmp_path):
    """Default every test to no live ThermalForge daemon socket, no live fan-lock file,
    and a fail-closed subprocess guard so mocked unit tests run under
    ``MTPLX_THERMALFORGE_FORBID_LIVE=1`` wrappers without ever touching live hardware."""
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", str(tmp_path / "no-v2.sock"))
    monkeypatch.setattr(
        thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", str(tmp_path / "no-v1.sock")
    )
    monkeypatch.setattr(thermal, "_daemon_socket_send", lambda *a, **k: None)
    monkeypatch.setenv("MTPLX_FAN_LOCK_PATH", str(tmp_path / "no-fan.lock"))
    monkeypatch.setenv("MTPLX_THERMAL_CONTROL_LOG", str(tmp_path / "thermal-control.log"))
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "0")

    def _forbid_unmocked_subprocess(*args, **kwargs):
        raise AssertionError(f"Unmocked live subprocess call in test_thermal.py: {args!r}")

    monkeypatch.setattr(subprocess, "run", _forbid_unmocked_subprocess)
    monkeypatch.setattr(subprocess, "Popen", _forbid_unmocked_subprocess)


def test_detect_thermal_control_reports_none_without_tools(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    # Must mock both the PATH lookup AND the MTPLX-private bin lookup —
    # detect_thermal_control checks ``~/.mtplx/bin/thermalforge`` first via
    # ``_find_thermalforge`` so a real install on the dev machine would
    # otherwise leak into the test.
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: None)
    monkeypatch.setattr(thermal.shutil, "which", lambda _name: None)

    detected = thermal.detect_thermal_control()

    assert detected["available"] is False
    assert detected["selected"] is None
    assert "mtplx max --install" in detected["instructions"]
    thermal.detect_thermal_control.cache_clear()


def test_set_thermal_profile_without_tool_is_actionable(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: None)
    monkeypatch.setattr(thermal.shutil, "which", lambda _name: None)

    result = thermal.set_thermal_profile("performance")

    assert result["ok"] is False
    assert result["profile"] == "performance"
    assert "mtplx max --install" in result["message"]
    thermal.detect_thermal_control.cache_clear()


_FAKE_THERMALFORGE_DETECTION = {
    "available": True,
    "selected": {"kind": "thermalforge", "path": "/usr/local/bin/thermalforge"},
    "instructions": "",
}


_AUTO_SUMMARY = {
    "ok": True,
    "fans": [
        {
            "mode": "auto",
            "target_rpm": 2317,
            "actual_rpm": 2320,
            "max_capacity_rpm": 7826,
        }
    ],
}


def test_set_thermal_profile_silent_prefers_daemon_socket(monkeypatch):
    """The fan reset goes through the daemon socket (no sudo, no app-kill) and
    does not fall back to the `auto` CLI when the socket accepts it AND the
    fan rows verify back on the auto curve (#201)."""
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)

    sent: list[str] = []

    def fake_socket(command, *, timeout_s=3.0):
        sent.append(command)
        return {"ok": True, "response": "ok", "command": ["<thermalforge-daemon-socket>", command]}

    monkeypatch.setattr(thermal, "_daemon_socket_send", fake_socket)
    monkeypatch.setattr(thermal, "fan_summary", lambda: _AUTO_SUMMARY)

    def no_cli(command, *, timeout_s=None, cwd=None):
        raise AssertionError(f"CLI should not run when the socket handles it: {command}")

    monkeypatch.setattr(thermal, "_run_probe", no_cli)

    result = thermal.set_thermal_profile("silent")

    assert result["ok"] is True
    assert sent == ["auto"]
    assert result["command"] == ["<thermalforge-daemon-socket>", "auto"]
    assert result["attempts"][0]["verified"] is True


def test_set_thermal_profile_silent_socket_ack_without_effect_falls_back_to_cli(monkeypatch):
    """#201 regression guard: a daemon that replies ok but leaves the fans
    pinned must not be trusted — the same call falls through to the CLI
    candidates instead of reporting a restore that never happened."""
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)
    monkeypatch.setattr(
        thermal,
        "_daemon_socket_send",
        lambda command, *, timeout_s=3.0: {
            "ok": True,
            "response": "ok",
            "command": ["<thermalforge-daemon-socket>", command],
        },
    )
    # Fans stay ramped no matter what the daemon claims.
    monkeypatch.setattr(thermal, "fan_summary", lambda: _RAMPED_SUMMARY)
    monkeypatch.setattr(thermal, "time", _FastTime())

    ran: list[list[str]] = []

    def fake_run(command, *, timeout_s=None, cwd=None):
        ran.append(command)
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.set_thermal_profile("silent")

    assert result["ok"] is True
    assert result["attempts"][0]["verified"] is False
    assert ran and ran[0][-1] == "auto"


class _FastTime:
    """time shim: monotonic advances 1s per call so bounded verify loops
    exhaust instantly and sleep is a no-op."""

    def __init__(self) -> None:
        self._now = 0.0

    def monotonic(self) -> float:
        self._now += 1.0
        return self._now

    def gmtime(self, secs=None):
        return _time.gmtime(0 if secs is None else secs)

    def strftime(self, fmt: str, t=None) -> str:
        return _time.strftime(fmt, self.gmtime() if t is None else t)

    def time(self) -> float:
        return self.monotonic()

    def sleep(self, _s: float) -> None:
        return None


def test_wait_for_auto_fans_polls_until_rows_report_auto(monkeypatch):
    """The shared #201 verification (used by set_thermal_profile and the fan
    sidecar) keeps polling through ramped and unreadable summaries and returns
    True the moment every fan row is back on auto."""
    summaries = iter([_RAMPED_SUMMARY, {"ok": False, "fans": []}, _AUTO_SUMMARY])
    polled = {"n": 0}

    def fake_summary():
        polled["n"] += 1
        return next(summaries)

    monkeypatch.setattr(thermal, "fan_summary", fake_summary)
    monkeypatch.setattr(thermal, "time", _FastTime())

    assert thermal.wait_for_auto_fans(timeout_s=10.0) is True
    assert polled["n"] == 3


def test_wait_for_auto_fans_gives_up_at_the_deadline(monkeypatch):
    monkeypatch.setattr(thermal, "fan_summary", lambda: _RAMPED_SUMMARY)
    monkeypatch.setattr(thermal, "time", _FastTime())

    assert thermal.wait_for_auto_fans(timeout_s=3.0) is False


def test_set_thermal_profile_silent_falls_back_to_cli_without_daemon(monkeypatch):
    """With no daemon socket reachable (the autouse default), the reset uses the
    `auto` CLI candidates."""
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)

    ran: list[list[str]] = []

    def fake_run(command, *, timeout_s=None, cwd=None):
        ran.append(command)
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.set_thermal_profile("silent")

    assert result["ok"] is True
    assert ran and ran[0][-1] == "auto"


_RAMPED_SUMMARY = {
    "ok": True,
    "fans": [
        {
            "mode": "manual",
            "target_rpm": 7826,
            "actual_rpm": 7800,
            "max_capacity_rpm": 7826,
        }
    ],
}


_MAY_TAKE_THE_FANS = thermal.SmartFanController._may_take_the_fans


@pytest.fixture(autouse=True)
def _calm_mac(monkeypatch):
    """Smart reads the chip and macOS itself; this Mac's own state must not decide a test."""
    monkeypatch.setattr(thermal, "_macos_limits_the_chip", lambda: False)
    monkeypatch.setattr(thermal.SmartFanController, "_may_take_the_fans", lambda self: True)


def _patch_smart_fan_hardware(monkeypatch, calls, *, set_results=None):
    """Stub every hardware touchpoint the SmartFanController worker uses."""

    results = list(set_results or [])

    def fake_set(profile):
        calls.append(profile)
        if results:
            return results.pop(0)
        return {"ok": True, "profile": profile}

    monkeypatch.setattr(thermal, "check_and_recover_stale_max", lambda: {"still_running": False})
    monkeypatch.setattr(
        thermal,
        "install_max_lifecycle_hooks",
        lambda: (lambda: calls.append("auto") or {"ok": True, "profile": "silent"}),
    )
    monkeypatch.setattr(thermal, "set_thermal_profile", fake_set)
    monkeypatch.setattr(thermal, "fan_summary", lambda: _RAMPED_SUMMARY)
    monkeypatch.setattr(thermal, "_macos_limits_the_chip", lambda: False)
    monkeypatch.setattr(thermal.SmartFanController, "_may_take_the_fans", lambda self: True)
    monkeypatch.setattr(
        thermal,
        "soc_temperature_c",
        lambda: {"ok": False, "celsius": None, "sensor": None},
    )


def test_smart_fan_controller_keeps_max_until_final_request(monkeypatch):
    calls: list[str] = []
    _patch_smart_fan_hardware(monkeypatch, calls)

    controller = thermal.SmartFanController(restore_delay_s=0, quiet_start_s=0)
    controller.begin_request("first")
    # begin_request is non-blocking; synchronize with the worker before
    # asserting on the hardware call log.
    assert controller.wait_for_ramp(5.0) is True
    controller.begin_request("second")

    assert calls == ["performance"]
    controller.end_request("first", wait_for_restore=True)
    assert calls == ["performance"]

    status = controller.end_request("second", wait_for_restore=True)

    assert calls == ["performance", "auto"]
    assert status["active"] is False
    assert status["active_count"] == 0
    assert status["commanded_max"] is False


def test_smart_fan_controller_begin_does_not_block_on_hardware(monkeypatch):
    """The whole point of the worker-thread overhaul: a slow fan daemon
    must not delay the request path. begin_request returns immediately
    even while the (stubbed) hardware command is still running."""
    import threading as _threading

    release = _threading.Event()
    calls: list[str] = []

    def slow_set(profile):
        release.wait(timeout=10.0)
        calls.append(profile)
        return {"ok": True, "profile": profile}

    monkeypatch.setattr(thermal, "check_and_recover_stale_max", lambda: None)
    monkeypatch.setattr(
        thermal,
        "install_max_lifecycle_hooks",
        lambda: (lambda: {"ok": True, "profile": "silent"}),
    )
    monkeypatch.setattr(thermal, "set_thermal_profile", slow_set)
    monkeypatch.setattr(thermal, "fan_summary", lambda: _RAMPED_SUMMARY)
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": False, "celsius": None, "sensor": None})

    controller = thermal.SmartFanController(restore_delay_s=0, quiet_start_s=0)
    import time as _time

    started = _time.monotonic()
    status = controller.begin_request("req")
    elapsed = _time.monotonic() - started

    assert elapsed < 0.5, f"begin_request blocked for {elapsed:.2f}s"
    assert status["active_count"] == 1
    assert status["active"] is False
    release.set()
    assert controller.wait_for_ramp(5.0) is True
    assert controller.status()["active"] is True
    controller.end_request("req", wait_for_restore=True)


def test_smart_fan_controller_retries_failed_ramp_once(monkeypatch):
    calls: list[str] = []
    _patch_smart_fan_hardware(
        monkeypatch,
        calls,
        set_results=[
            {"ok": False, "message": "daemon busy"},
            {"ok": True, "profile": "performance"},
        ],
    )

    controller = thermal.SmartFanController(restore_delay_s=0, quiet_start_s=0)
    controller.begin_request("req")

    assert controller.wait_for_ramp(5.0) is True
    status = controller.status()
    assert status["ramp_attempts"] == 2
    assert status["target_verified"] is True
    assert status["ramp_latency_s"] is not None
    controller.end_request("req", wait_for_restore=True)


def test_smart_fan_controller_reports_failure_without_hammering(monkeypatch):
    calls: list[str] = []
    _patch_smart_fan_hardware(
        monkeypatch,
        calls,
        set_results=[
            {"ok": False, "message": "no sudo"},
            {"ok": False, "message": "no sudo"},
        ],
    )

    controller = thermal.SmartFanController(restore_delay_s=0, quiet_start_s=0)
    controller.begin_request("req")

    assert controller.wait_for_ramp(5.0) is False
    status = controller.status()
    assert status["commanded_max"] is False
    assert "no sudo" in (status["last_error"] or "")
    # Initial attempt + exactly one retry — no further hammering while the
    # same lease generation stays active.
    assert calls == ["performance", "performance"]
    controller.end_request("req", wait_for_restore=True)


def test_smart_fan_controller_detach_never_touches_hardware(monkeypatch):
    calls: list[str] = []
    _patch_smart_fan_hardware(monkeypatch, calls)

    controller = thermal.SmartFanController(restore_delay_s=0, quiet_start_s=0)
    controller.begin_request("req")
    assert controller.wait_for_ramp(5.0) is True

    drained = controller.detach()

    assert drained is True
    status = controller.status()
    assert status["active"] is False
    assert status["commanded_max"] is False
    # detach() must NOT issue `thermalforge auto` — an external owner (Max
    # mode) is taking over and a delayed smart restore would silently drop
    # the new Max pin back to auto.
    import time as _time

    _time.sleep(0.2)
    assert calls == ["performance"]


def _wait_until(predicate, timeout_s=5.0, interval_s=0.02):
    import time as _time

    deadline = _time.monotonic() + timeout_s
    while _time.monotonic() < deadline:
        if predicate():
            return True
        _time.sleep(interval_s)
    return predicate()


def test_smart_fan_restore_retries_with_backoff_until_verified(monkeypatch):
    """#201: a restore that fails verification must be retried until the
    fans actually come back to auto — not marked restored and forgotten
    while the hardware stays pinned at max."""
    calls: list[str] = []
    monkeypatch.setattr(thermal, "check_and_recover_stale_max", lambda: None)
    monkeypatch.setattr(thermal, "set_thermal_profile", lambda profile: (
        calls.append(profile) or {"ok": True, "profile": profile}
    ))
    monkeypatch.setattr(thermal, "fan_summary", lambda: _RAMPED_SUMMARY)
    monkeypatch.setattr(thermal, "_clear_max_marker", lambda: None)
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": False, "celsius": None, "sensor": None})

    restore_results = [
        {"ok": False, "message": "socket ack without effect"},
        {"ok": False, "message": "socket ack without effect"},
        {"ok": True, "profile": "silent"},
    ]
    restore_calls: list[int] = []

    def fake_cleanup():
        restore_calls.append(1)
        return restore_results.pop(0)

    monkeypatch.setattr(thermal, "install_max_lifecycle_hooks", lambda: fake_cleanup)
    monkeypatch.setattr(
        thermal, "restore_thermal_profile_verified", lambda **_kw: fake_cleanup()
    )
    monkeypatch.setattr(
        thermal.SmartFanController, "_RESTORE_RETRY_BACKOFF_S", (0.05, 0.05, 0.05, 0.05)
    )

    controller = thermal.SmartFanController(restore_delay_s=0, quiet_start_s=0)
    controller.begin_request("req")
    assert controller.wait_for_ramp(5.0) is True
    controller.end_request("req", wait_for_restore=True)

    # First restore failed; the worker must keep retrying on its own with
    # backoff until the third attempt verifies.
    assert _wait_until(lambda: len(restore_calls) >= 3)
    assert _wait_until(lambda: controller.status()["restore_verified"] is True)
    status = controller.status()
    assert status["restore_failures"] == 0
    assert status["commanded_max"] is False
    controller._shutdown = True


def test_smart_fan_stale_lease_reconciler_drops_leaked_leases(monkeypatch):
    """#201: a lease held while the engine is continuously idle is a leak
    from a wedged request path — it must be dropped and fans restored
    instead of pinning the fans forever."""
    calls: list[str] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVITY_POLL_INTERVAL_S", 0.05)
    monkeypatch.setenv("MTPLX_SMART_FAN_STALE_LEASE_S", "0.2")

    controller = thermal.SmartFanController(
        restore_delay_s=0, quiet_start_s=0, activity_probe=lambda: False
    )
    controller.begin_request("leaked-lease")
    assert controller.wait_for_ramp(5.0) is True

    # Never end_request: the reconciler must clear it once the probe has
    # reported the engine idle past the stale window.
    assert _wait_until(lambda: controller.status()["active_count"] == 0)
    assert _wait_until(lambda: "auto" in calls)
    status = controller.status()
    assert status["stale_leases_reconciled"] == 1
    assert status["commanded_max"] is False
    controller._shutdown = True


def test_smart_fan_stale_lease_reconciler_never_fires_while_engine_busy(monkeypatch):
    """The reconciler must not drop leases while the activity probe reports
    model work — a long legitimate generation keeps its fan boost."""
    calls: list[str] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVITY_POLL_INTERVAL_S", 0.02)
    monkeypatch.setenv("MTPLX_SMART_FAN_STALE_LEASE_S", "0.1")

    controller = thermal.SmartFanController(
        restore_delay_s=0, quiet_start_s=0, activity_probe=lambda: True
    )
    controller.begin_request("long-generation")
    assert controller.wait_for_ramp(5.0) is True

    import time as _time

    _time.sleep(0.5)
    status = controller.status()
    assert status["active_count"] == 1
    assert status["stale_leases_reconciled"] == 0
    assert status["commanded_max"] is True
    controller.end_request("long-generation", wait_for_restore=True)
    controller._shutdown = True


def test_thermalforge_profile_candidates_match_real_cli():
    """ThermalForge's actual CLI is `thermalforge max` and `thermalforge auto`.
    Verified live (May 2026) that even with the privileged daemon running,
    fan-set commands require sudo (the daemon doesn't proxy SMC writes), so
    we try ``sudo -n`` first so cleanup can complete inside Terminal's short
    close window, while keeping the unprefixed form as a fallback for users
    who somehow set up their own daemon path."""

    max_cmds = thermal._profile_command_candidates(
        {"kind": "thermalforge", "path": "/usr/local/bin/thermalforge"},
        "max",
    )
    assert max_cmds == [
        ["sudo", "-n", "/usr/local/bin/thermalforge", "max"],
        ["/usr/local/bin/thermalforge", "max"],
    ]

    perf_cmds = thermal._profile_command_candidates(
        {"kind": "thermalforge", "path": "/usr/local/bin/thermalforge"},
        "performance",
    )
    assert perf_cmds == [
        ["sudo", "-n", "/usr/local/bin/thermalforge", "max"],
        ["/usr/local/bin/thermalforge", "max"],
    ]

    silent_cmds = thermal._profile_command_candidates(
        {"kind": "thermalforge", "path": "/usr/local/bin/thermalforge"},
        "silent",
    )
    assert silent_cmds == [
        ["sudo", "-n", "/usr/local/bin/thermalforge", "auto"],
        ["/usr/local/bin/thermalforge", "auto"],
    ]


def test_thermalforge_status_uses_native_status_command():
    cmds = thermal._status_command_candidates(
        {"kind": "thermalforge", "path": "/usr/local/bin/thermalforge"}
    )
    assert cmds == [["/usr/local/bin/thermalforge", "status"]]


def test_install_thermal_control_homebrew_without_brew(monkeypatch):
    monkeypatch.setattr(thermal.shutil, "which", lambda name: None)
    result = thermal.install_thermal_control(method="homebrew")
    assert result["ok"] is False
    assert result.get("needs_prereq") == "brew"
    assert "Homebrew" in result["message"]


def test_install_thermal_control_homebrew_runs_tap(monkeypatch, tmp_path):
    """The Homebrew path must shell out to the real upstream tap."""
    thermal.detect_thermal_control.cache_clear()

    def fake_which(name):
        if name == "brew":
            return "/opt/homebrew/bin/brew"
        if name == "thermalforge":
            return "/opt/homebrew/bin/thermalforge"
        return None

    monkeypatch.setattr(thermal.shutil, "which", fake_which)

    invocations: list[list[str]] = []

    def fake_run(command, *, timeout_s=None, cwd=None):
        invocations.append(command)
        return {"command": command, "returncode": 0, "ok": True}

    monkeypatch.setattr(thermal, "_run_streaming", fake_run)
    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.install_thermal_control(method="homebrew")

    assert result["ok"] is True
    assert any("ProducerGuy/tap/thermalforge" in tok for cmd in invocations for tok in cmd)
    assert any("install" in cmd for cmd in invocations)
    thermal.detect_thermal_control.cache_clear()


def test_install_thermal_control_source_installs_to_mtplx_bin(monkeypatch, tmp_path):
    """The source path must build with `swift build -c release` and copy the
    binary to ``~/.mtplx/bin/thermalforge`` so the install is owned end-to-end
    by MTPLX. It must NEVER touch ``/usr/local/bin/`` or run upstream's
    `setup.sh` / `thermalforge install` (which has a destructive cwd bug)."""
    thermal.detect_thermal_control.cache_clear()

    def fake_which(name):
        if name == "git":
            return "/usr/bin/git"
        if name == "swift":
            return "/usr/bin/swift"
        return None

    monkeypatch.setattr(thermal.shutil, "which", fake_which)
    build_dir = tmp_path / "ThermalForge"
    bin_dir = tmp_path / "mtplx-bin"
    monkeypatch.setattr(thermal, "THERMALFORGE_BUILD_DIR", str(build_dir))
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_DIR", str(bin_dir))
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_PATH", str(bin_dir / "thermalforge"))

    invocations: list[list[str]] = []

    def fake_run(command, *, timeout_s=None, cwd=None):
        invocations.append(command)
        if command[0] == "/usr/bin/git" and "clone" in command:
            build_dir.mkdir(parents=True, exist_ok=True)
            (build_dir / ".git").mkdir(exist_ok=True)
        if command[0] == "/usr/bin/swift" and "build" in command:
            release_dir = build_dir / ".build" / "release"
            release_dir.mkdir(parents=True, exist_ok=True)
            (release_dir / "thermalforge").write_text("#!/bin/sh\necho fake\n")
            (release_dir / "thermalforge").chmod(0o755)
        # Stub out passwordless-sudo install + visudo.
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_streaming", fake_run)
    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    # Stub the sudoers-rule install (writes via subprocess.run with stdin) and
    # the live verification (would otherwise call the fake CLI).
    monkeypatch.setattr(
        thermal,
        "install_passwordless_sudoers_rule",
        lambda **kw: {"ok": True, "step": "passwordless_sudoers", "message": "ok"},
    )
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **kw: {"ok": True, "message": "fans pinned"},
    )
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile",
        lambda profile, **kw: {"ok": True, "profile": profile},
    )

    result = thermal.install_thermal_control(method="source")

    assert result["ok"] is True, result
    assert result["method"] == "source"
    assert result["binary"] == str(bin_dir / "thermalforge")
    # We must never have invoked the upstream installer (`thermalforge install`)
    # or `setup.sh` — that's what the destructive cwd bug lives in.
    assert not any("install" in cmd and cmd[0].endswith("thermalforge") for cmd in invocations)
    assert not any(cmd[0] == "bash" and cmd[1].endswith("setup.sh") for cmd in invocations)
    # We DID build with swift.
    assert any(cmd[0] == "/usr/bin/swift" and "build" in cmd for cmd in invocations)
    # Binary actually landed at the MTPLX-private path.
    assert (bin_dir / "thermalforge").exists()
    thermal.detect_thermal_control.cache_clear()


def test_install_thermal_control_auto_uses_bundled_helper_before_source(monkeypatch, tmp_path):
    """The macOS app ships ThermalForge in its bundle. Fresh DMG users should
    copy that binary into MTPLX's private bin dir instead of needing git,
    Homebrew, or Xcode command-line tools during onboarding."""
    thermal.detect_thermal_control.cache_clear()
    bundled_dir = tmp_path / "AppResources" / "ThermalForge"
    bundled_dir.mkdir(parents=True)
    bundled = bundled_dir / "thermalforge"
    bundled.write_text("#!/bin/sh\necho bundled\n")
    bundled.chmod(0o755)

    bin_dir = tmp_path / "mtplx-bin"
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_DIR", str(bin_dir))
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_PATH", str(bin_dir / "thermalforge"))
    monkeypatch.setenv(thermal.BUNDLED_THERMALFORGE_ENV, str(bundled))

    invocations: list[list[str]] = []

    def fake_run(command, *, timeout_s=None, cwd=None):
        invocations.append(command)
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_streaming", fake_run)
    monkeypatch.setattr(thermal, "_run_probe", fake_run)
    monkeypatch.setattr(
        thermal,
        "install_passwordless_sudoers_rule",
        lambda **kw: {"ok": True, "step": "passwordless_sudoers", "message": "ok"},
    )
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **kw: {"ok": True, "message": "fans pinned"},
    )
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile",
        lambda profile, **kw: {"ok": True, "profile": profile},
    )

    result = thermal.install_thermal_control(method="auto")

    assert result["ok"] is True, result
    assert result["method"] == "bundled"
    assert result["binary"] == str(bin_dir / "thermalforge")
    assert (bin_dir / "thermalforge").read_text() == bundled.read_text()
    assert not any("git" in cmd[0] for cmd in invocations)
    assert not any("swift" in cmd[0] for cmd in invocations)
    assert result["steps"][0]["step"] == "copy_bundled_to_mtplx_bin"
    thermal.detect_thermal_control.cache_clear()


def test_install_thermal_control_auto_does_not_fall_back_to_homebrew(monkeypatch, tmp_path):
    """`auto` must NOT silently fall back to Homebrew. The upstream brew
    formula has been observed to fail mid-build (missing
    ``Scripts/generate-icon.swift`` in the tarball, May 2026), and when it
    does succeed it installs into ``/usr/local/bin`` which we can't keep
    stable. We pin source-only behaviour."""
    thermal.detect_thermal_control.cache_clear()
    invocations: list[list[str]] = []

    def fake_which(name):
        # No swift -> source install bails at the prereq check.
        if name == "git":
            return "/usr/bin/git"
        if name == "brew":
            return "/opt/homebrew/bin/brew"
        return None

    monkeypatch.setattr(thermal.shutil, "which", fake_which)

    def fake_run(command, *, timeout_s=None, cwd=None):
        invocations.append(command)
        return {"command": command, "returncode": 0, "ok": True}

    monkeypatch.setattr(thermal, "_run_streaming", fake_run)
    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.install_thermal_control(method="auto")

    assert result["ok"] is False
    assert result.get("needs_prereq") == "swift"
    # Crucially: no `brew install` ever ran.
    assert not any(
        cmd and cmd[0] == "/opt/homebrew/bin/brew" and "install" in cmd for cmd in invocations
    ), invocations
    thermal.detect_thermal_control.cache_clear()


def test_install_thermal_control_homebrew_alias_still_works(monkeypatch):
    """Backwards-compat: the old ``install_thermal_control_homebrew`` name
    still resolves (covers any external callers from earlier versions)."""
    assert thermal.install_thermal_control_homebrew is thermal.install_thermal_control


def _is_sudo_install(command) -> bool:
    return (
        command
        and command[0] == "sudo"
        and "/bin/sh" in command
        and thermal._PRIVILEGED_SUDOERS_SCRIPT in command
    )


def _is_security_install(command) -> bool:
    return command[:3] == ["/usr/bin/security", "execute-with-privileges", "/bin/sh"]


def _fake_probe_ok(command, *, timeout_s=None, cwd=None):
    """visudo pre-check and the final `sudo -n ... status` verification both pass."""
    return {"command": command, "returncode": 0, "ok": True, "stdout": "{}", "stderr": ""}


def test_passwordless_sudoers_rule_uses_security_prompt_when_gui_sudo_fails(monkeypatch):
    invocations: list[list[str]] = []

    def fake_which(name):
        if name == "security":
            return "/usr/bin/security"
        if name == "visudo":
            return "/usr/sbin/visudo"
        return None

    def fake_subprocess_run(command, **kwargs):
        invocations.append(command)
        if _is_sudo_install(command):
            return subprocess.CompletedProcess(
                command,
                1,
                stdout="",
                stderr="sudo: a terminal is required to read the password",
            )
        if _is_security_install(command):
            # The privileged script receives the finished rule line, never
            # the raw user name, so the escaping decided in Python is what
            # lands on disk.
            assert command[-3:] == [
                thermal.SUDOERS_FILE,
                "testuser ALL=(root) NOPASSWD: /tmp/mtplx-bin/thermalforge",
                "/tmp/mtplx-bin/thermalforge",
            ]
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess call: {command}")

    monkeypatch.setenv("USER", "testuser")
    monkeypatch.setattr(thermal, "_stdin_is_tty", lambda: False)
    monkeypatch.setattr(thermal.shutil, "which", fake_which)
    monkeypatch.setattr(thermal.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(thermal, "_run_probe", _fake_probe_ok)

    result = thermal.install_passwordless_sudoers_rule(
        binary_path="/tmp/mtplx-bin/thermalforge"
    )

    assert result["ok"] is True, result
    assert result["method"] == "security_execute_with_privileges"
    assert any(_is_security_install(command) for command in invocations)
    # Without a terminal the sudo attempt must be non-interactive so it can
    # never sit on a password prompt nobody can see.
    sudo_calls = [command for command in invocations if _is_sudo_install(command)]
    assert sudo_calls and sudo_calls[0][1] == "-n", sudo_calls


def test_passwordless_sudoers_rule_reports_security_prompt_failure(monkeypatch):
    def fake_which(name):
        if name == "security":
            return "/usr/bin/security"
        return None

    def fake_subprocess_run(command, **kwargs):
        if _is_sudo_install(command):
            return subprocess.CompletedProcess(
                command,
                1,
                stdout="",
                stderr="sudo: a terminal is required to read the password",
            )
        if _is_security_install(command):
            return subprocess.CompletedProcess(
                command,
                1,
                stdout="",
                stderr="The user canceled authorization.",
            )
        raise AssertionError(f"unexpected subprocess call: {command}")

    monkeypatch.setenv("USER", "testuser")
    monkeypatch.setattr(thermal, "_stdin_is_tty", lambda: False)
    monkeypatch.setattr(thermal.shutil, "which", fake_which)
    monkeypatch.setattr(thermal.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(thermal, "_run_probe", _fake_probe_ok)

    result = thermal.install_passwordless_sudoers_rule(
        binary_path="/tmp/mtplx-bin/thermalforge"
    )

    assert result["ok"] is False
    assert result["step"] == "sudo_install"
    assert "macOS admin authorization failed" in result["message"]
    # No terminal: the user is told where to type the password instead of
    # being left with a command that appears to hang.
    assert "Run `mtplx max --grant-sudo` in a terminal" in result["message"]


# -- sudoers rule construction (C-15) -----------------------------------------


def test_sudoers_rule_escapes_spaces_in_binary_path():
    """A home on a volume with a space used to produce a rule whose command was
    split at the space; visudo accepts that rule, so the install reported ok
    while `sudo -n thermalforge max` was refused and fans never ramped."""
    rule = thermal.sudoers_rule_for("testuser", "/Volumes/My Drive/.mtplx/bin/thermalforge")
    assert rule == "testuser ALL=(root) NOPASSWD: /Volumes/My\\ Drive/.mtplx/bin/thermalforge"
    # The other characters sudo's lexer accepts only when escaped.
    rule = thermal.sudoers_rule_for("testuser", "/tmp/a=b,c:d#e/thermalforge")
    assert rule == "testuser ALL=(root) NOPASSWD: /tmp/a\\=b\\,c\\:d\\#e/thermalforge"
    # A plain path is written verbatim.
    assert (
        thermal.sudoers_rule_for("test.user-2", "/Users/test/.mtplx/bin/thermalforge")
        == "test.user-2 ALL=(root) NOPASSWD: /Users/test/.mtplx/bin/thermalforge"
    )


@pytest.mark.parametrize(
    "binary_path",
    [
        "/tmp/mtplx-bin/thermalforge\nroot ALL=(ALL) NOPASSWD: ALL",
        "/tmp/mtplx-bin/thermal\rforge",
        '/tmp/my "quoted" dir/thermalforge',
        "/tmp/it's/thermalforge",
        "/tmp/mtplx-bin/*",
        "/tmp/mtplx-bin/thermalforge?",
        "/tmp/[bin]/thermalforge",
        "/tmp/back\\slash/thermalforge",
        "/tmp/tab\tdir/thermalforge",
        "relative/thermalforge",
    ],
)
def test_sudoers_rule_rejects_unsafe_binary_paths(binary_path):
    with pytest.raises(ValueError) as excinfo:
        thermal.sudoers_rule_for("testuser", binary_path)
    assert "sudoers rule" in str(excinfo.value) or "absolute" in str(excinfo.value)


@pytest.mark.parametrize("user", ["", "_unknown user", "-root", "%admin", "#0", "a,b", "bob\n"])
def test_sudoers_rule_rejects_unsafe_user_names(user):
    with pytest.raises(ValueError):
        thermal.sudoers_rule_for(user, "/tmp/mtplx-bin/thermalforge")


def test_install_passwordless_sudoers_rule_installs_nothing_when_visudo_rejects(monkeypatch):
    """The rule is parsed on a temporary file we own before any privileged
    call; a rejected rule ends the install with nothing written."""
    privileged: list[list[str]] = []

    def fake_probe(command, *, timeout_s=None, cwd=None):
        if command[1:3] == ["-c", "-f"]:
            assert command[-1] != thermal.SUDOERS_FILE
            return {
                "command": command,
                "returncode": 1,
                "ok": False,
                "stdout": "",
                "stderr": f"{command[-1]}:1:10: syntax error",
            }
        raise AssertionError(f"unexpected probe: {command}")

    def fake_subprocess_run(command, **kwargs):
        privileged.append(command)
        raise AssertionError(f"privileged call must not run: {command}")

    monkeypatch.setenv("USER", "testuser")
    monkeypatch.setattr(thermal, "_run_probe", fake_probe)
    monkeypatch.setattr(thermal.subprocess, "run", fake_subprocess_run)

    result = thermal.install_passwordless_sudoers_rule(binary_path="/tmp/mtplx-bin/thermalforge")

    assert result["ok"] is False
    assert result["step"] == "visudo_check"
    assert "nothing was installed" in result["message"]
    assert "syntax error" in result["message"]
    assert privileged == []


def test_install_passwordless_sudoers_rule_refuses_unsafe_path_before_any_call(monkeypatch):
    def fake_probe(command, *, timeout_s=None, cwd=None):
        raise AssertionError(f"no command may run: {command}")

    monkeypatch.setenv("USER", "testuser")
    monkeypatch.setattr(thermal, "_run_probe", fake_probe)
    monkeypatch.setattr(thermal.subprocess, "run", fake_probe)

    result = thermal.install_passwordless_sudoers_rule(
        binary_path="/tmp/mtplx-bin/thermalforge\nroot ALL=(ALL) NOPASSWD: ALL"
    )

    assert result["ok"] is False
    assert result["step"] == "build_rule"
    assert "cannot be written to a sudoers rule" in result["message"]


def test_install_passwordless_sudoers_rule_defaults_to_the_binary_fan_commands_use(
    monkeypatch, tmp_path
):
    """`mtplx max --grant-sudo` used to grant the PATH copy of thermalforge
    (or /usr/local/bin/thermalforge) while fan control ran MTPLX's own copy in
    ~/.mtplx/bin, so the grant never applied to the binary that needed it."""
    bin_dir = tmp_path / "mtplx bin"
    bin_dir.mkdir()
    own = bin_dir / "thermalforge"
    own.write_text("#!/bin/sh\nexit 0\n")
    own.chmod(0o755)
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_DIR", str(bin_dir))
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_PATH", str(own))
    monkeypatch.setattr(
        thermal.shutil,
        "which",
        lambda name: "/usr/local/bin/thermalforge" if name == "thermalforge" else None,
    )

    sudo_calls: list[list[str]] = []

    def fake_subprocess_run(command, **kwargs):
        assert _is_sudo_install(command), command
        assert "timeout" in kwargs and kwargs["timeout"], "sudo must be bounded"
        sudo_calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setenv("USER", "testuser")
    monkeypatch.setattr(thermal, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(thermal.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(thermal, "_run_probe", _fake_probe_ok)

    result = thermal.install_passwordless_sudoers_rule()

    assert result["ok"] is True, result
    assert result["method"] == "sudo"
    assert result["binary_path"] == str(own)
    assert result["rule"] == f"testuser ALL=(root) NOPASSWD: {tmp_path}/mtplx\\ bin/thermalforge"
    # Interactive terminal: plain `sudo` (may prompt), the script gets the
    # escaped rule and the raw path it must find executable.
    assert len(sudo_calls) == 1
    assert sudo_calls[0][1] == "/bin/sh"
    assert sudo_calls[0][-3:] == [thermal.SUDOERS_FILE, result["rule"], str(own)]


def test_install_passwordless_sudoers_rule_reports_missing_thermalforge(monkeypatch):
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: None)
    monkeypatch.setattr(
        thermal.subprocess, "run", lambda *a, **k: pytest.fail("no command may run")
    )

    result = thermal.install_passwordless_sudoers_rule()

    assert result["ok"] is False
    assert result["step"] == "locate_thermalforge"
    assert "mtplx max --install" in result["message"]


def test_install_passwordless_sudoers_rule_sudo_timeout_is_reported(monkeypatch):
    def fake_which(name):
        if name == "security":
            return "/usr/bin/security"
        return None

    def fake_subprocess_run(command, **kwargs):
        if _is_sudo_install(command):
            raise subprocess.TimeoutExpired(command, kwargs.get("timeout"))
        if _is_security_install(command):
            return subprocess.CompletedProcess(
                command, 1, stdout="", stderr="The user canceled authorization."
            )
        raise AssertionError(f"unexpected subprocess call: {command}")

    monkeypatch.setenv("USER", "testuser")
    monkeypatch.setattr(thermal, "_stdin_is_tty", lambda: True)
    monkeypatch.setattr(thermal.shutil, "which", fake_which)
    monkeypatch.setattr(thermal.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(thermal, "_run_probe", _fake_probe_ok)

    result = thermal.install_passwordless_sudoers_rule(binary_path="/tmp/mtplx-bin/thermalforge")

    assert result["ok"] is False
    assert result["step"] == "sudo_install"
    assert "did not finish within" in result["message"]


def test_fan_summary_parses_thermalforge_status_json(monkeypatch):
    """Verify-after-set relies on parsing `thermalforge status` JSON. Pin the
    parser against the *real* upstream shape (captured live from
    `thermalforge status` on macOS, May 2026) so a future schema drift is
    caught immediately. The original parser only knew about a flat ``rpm``
    field that doesn't exist in the actual output and silently returned
    ``ok=False`` — which is exactly the bug that made --max appear to do
    nothing."""
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(
        thermal.shutil,
        "which",
        lambda name: "/usr/local/bin/thermalforge" if name == "thermalforge" else None,
    )

    fake_status_json = (
        '{"fans": ['
        '{"actual_rpm": 5800, "target_rpm": 5800, "min_rpm": 2317, '
        '"max_rpm": 7826, "mode": "max", "index": 0},'
        '{"actual_rpm": 6100, "target_rpm": 6100, "min_rpm": 2317, '
        '"max_rpm": 7826, "mode": "max", "index": 1}'
        '], "temperatures": {"TCMb": 78.5}}'
    )

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            return {"command": command, "returncode": 0, "ok": True, "stdout": fake_status_json, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)
    monkeypatch.setattr(thermal, "_run_streaming", fake_run)

    summary = thermal.fan_summary()
    assert summary["ok"] is True
    assert summary["min_rpm"] == 5800
    assert summary["max_rpm"] == 6100
    # Verify we kept the rich fields so callers can reason about target vs
    # actual when, for example, fans are still ramping toward the target.
    assert summary["fans"][0]["target_rpm"] == 5800
    assert summary["fans"][0]["actual_rpm"] == 5800
    assert summary["fans"][0]["max_capacity_rpm"] == 7826
    assert summary["fans"][0]["mode"] == "max"
    thermal.detect_thermal_control.cache_clear()


def test_fan_summary_handles_no_tool(monkeypatch):
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: None)
    monkeypatch.setattr(thermal.shutil, "which", lambda name: None)
    thermal.detect_thermal_control.cache_clear()
    summary = thermal.fan_summary()
    assert summary["ok"] is False
    assert summary["min_rpm"] is None
    thermal.detect_thermal_control.cache_clear()


def test_a_partially_unreadable_fan_list_cannot_verify_a_manual_write(monkeypatch):
    assert thermal._int_or_none(float("inf")) is None
    assert thermal._int_or_none(float("-inf")) is None
    monkeypatch.setattr(
        thermal,
        "thermal_status",
        lambda: {
            "ok": True,
            "status": {"stdout": '{"fans":[{"mode":"manual","target_rpm":5000},{"index":1}]}'},
        },
    )
    summary = thermal.fan_summary()
    assert summary["ok"] is True
    assert len(summary["fans"]) == 2
    assert not thermal._verify_rpm_target(summary, 5000)
    assert not thermal._summary_indicates_max(summary)
    assert not thermal._summary_indicates_auto(summary)


def test_set_thermal_profile_verified_succeeds_when_daemon_commands_max(monkeypatch):
    """Happy path: ``thermalforge max`` is accepted and the daemon flips
    target_rpm + mode immediately. We must succeed even though actual_rpm
    is still climbing — Apple Silicon fans need ~15s to physically reach
    the target, and waiting that long during install is unacceptable.
    Pinning ``mode`` and ``target_rpm`` is what catches the regression
    that pinned the user's fans during install."""
    thermal.detect_thermal_control.cache_clear()
    thermal._find_thermalforge.__defaults__ if hasattr(thermal._find_thermalforge, "__defaults__") else None
    monkeypatch.setattr(
        thermal,
        "_find_thermalforge",
        lambda: "/usr/local/bin/thermalforge",
    )
    call_log: list[str] = []
    pre_status = (
        '{"fans": ['
        '{"actual_rpm": 1850, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 0},'
        '{"actual_rpm": 1900, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 1}'
        ']}'
    )
    # Note actual_rpm is still way below the old threshold (1900-2400),
    # but mode flipped to "manual" and target_rpm jumped to 7826. That's
    # the only reliable signal that the command was accepted.
    post_status = (
        '{"fans": ['
        '{"actual_rpm": 2380, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
        '{"actual_rpm": 2410, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
        ']}'
    )
    state = {"phase": "pre"}

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            stdout = pre_status if state["phase"] == "pre" else post_status
            return {"command": command, "returncode": 0, "ok": True, "stdout": stdout, "stderr": ""}
        if command and command[-1] == "max":
            state["phase"] = "post"
            return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)
    monkeypatch.setattr(thermal, "_run_streaming", fake_run)

    result = thermal.set_thermal_profile_verified(
        "performance",
        settle_seconds=0,
        log=call_log.append,
    )

    assert result["ok"] is True, result
    assert any("fans commanded" in line.lower() for line in call_log)
    assert "7826 RPM target" in result["message"]
    thermal.detect_thermal_control.cache_clear()


def test_set_thermal_profile_verified_does_not_report_zero_target_when_actual_is_zero(monkeypatch):
    """Regression: ThermalForge can command max immediately while actual_rpm is
    still 0. The message must report the target_rpm, not the actual fallback,
    or the CLI prints the nonsense "target 0 RPM" line."""

    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    call_log: list[str] = []
    statuses = [
        (
            '{"fans": ['
            '{"actual_rpm": 0, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 0},'
            '{"actual_rpm": 0, "target_rpm": 2502, "max_rpm": 7826, "mode": "auto", "index": 1}'
            ']}'
        ),
        (
            '{"fans": ['
            '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
            '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
            ']}'
        ),
    ]

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            stdout = statuses.pop(0) if statuses else (
                '{"fans": ['
                '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
                '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
                ']}'
            )
            return {"command": command, "returncode": 0, "ok": True, "stdout": stdout, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.set_thermal_profile_verified(
        "performance",
        settle_seconds=0,
        log=call_log.append,
    )

    assert result["ok"] is True, result
    assert result["after"]["actual_max_rpm"] == 0
    assert result["after"]["target_max_rpm"] == 7826
    assert "7826 RPM target" in result["message"]
    assert "target 0 RPM" not in "\n".join(call_log)
    thermal.detect_thermal_control.cache_clear()


def test_set_thermal_profile_verified_waits_for_actual_ramp_when_required(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    monkeypatch.setattr(thermal.time, "sleep", lambda _seconds: None)
    call_log: list[str] = []
    statuses = [
        (
            '{"fans": ['
            '{"actual_rpm": 2315, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 0},'
            '{"actual_rpm": 2501, "target_rpm": 2502, "max_rpm": 7826, "mode": "auto", "index": 1}'
            ']}'
        ),
        (
            '{"fans": ['
            '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
            '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
            ']}'
        ),
        (
            '{"fans": ['
            '{"actual_rpm": 4400, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
            '{"actual_rpm": 4500, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
            ']}'
        ),
        (
            '{"fans": ['
            '{"actual_rpm": 6900, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
            '{"actual_rpm": 7000, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
            ']}'
        ),
    ]

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            stdout = statuses.pop(0) if statuses else (
                '{"fans": ['
                '{"actual_rpm": 6900, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
                '{"actual_rpm": 7000, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
                ']}'
            )
            return {"command": command, "returncode": 0, "ok": True, "stdout": stdout, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.set_thermal_profile_verified(
        "performance",
        settle_seconds=0,
        require_actual_ramp=True,
        actual_ramp_timeout_s=5,
        actual_ramp_poll_interval_s=0.1,
        log=call_log.append,
    )

    assert result["ok"] is True, result
    assert result["after"]["actual_min_rpm"] == 6900
    assert "fans ramped to max" in result["message"]
    assert any("waiting for actual fans to ramp" in line for line in call_log)
    thermal.detect_thermal_control.cache_clear()


def test_set_thermal_profile_verified_fails_when_actual_ramp_is_required_but_stuck(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    stuck_max = (
        '{"fans": ['
        '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0},'
        '{"actual_rpm": 0, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 1}'
        ']}'
    )
    statuses = [
        (
            '{"fans": ['
            '{"actual_rpm": 2315, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 0},'
            '{"actual_rpm": 2501, "target_rpm": 2502, "max_rpm": 7826, "mode": "auto", "index": 1}'
            ']}'
        ),
        stuck_max,
    ]

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            stdout = statuses.pop(0) if statuses else stuck_max
            return {"command": command, "returncode": 0, "ok": True, "stdout": stdout, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.set_thermal_profile_verified(
        "performance",
        settle_seconds=0,
        require_actual_ramp=True,
        actual_ramp_timeout_s=0,
    )

    assert result["ok"] is False
    assert "actual fan RPM did not ramp" in result["message"]
    assert "Actual: 0 RPM" in result["message"]
    thermal.detect_thermal_control.cache_clear()


def test_set_thermal_profile_verified_fails_when_daemon_ignores_command(monkeypatch):
    """``thermalforge max`` returned 0 but the daemon's mode is still ``auto``
    (we got fooled into believing it worked). Verifier must catch this so
    we can roll back and surface a clear actionable error."""
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(
        thermal,
        "_find_thermalforge",
        lambda: "/usr/local/bin/thermalforge",
    )
    stuck_status = (
        '{"fans": ['
        '{"actual_rpm": 1850, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 0},'
        '{"actual_rpm": 1900, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 1}'
        ']}'
    )

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            return {"command": command, "returncode": 0, "ok": True, "stdout": stuck_status, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)
    monkeypatch.setattr(thermal, "_run_streaming", fake_run)

    result = thermal.set_thermal_profile_verified(
        "performance",
        settle_seconds=0,
    )

    assert result["ok"] is False
    assert "not commanding max" in result["message"]
    assert "ThermalForge.app" in (result.get("actionable") or "")
    thermal.detect_thermal_control.cache_clear()


def test_set_thermal_profile_verified_warns_not_to_run_tune_with_sudo(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    status = (
        '{"fans": ['
        '{"actual_rpm": 1850, "target_rpm": 2317, "max_rpm": 7826, "mode": "auto", "index": 0}'
        ']}'
    )

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            return {"command": command, "returncode": 0, "ok": True, "stdout": status, "stderr": ""}
        return {
            "command": command,
            "returncode": 1,
            "ok": False,
            "stdout": "",
            "stderr": "Error: Fan unlock failed: Failed to write Ftst=1. Run with sudo.",
        }

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.set_thermal_profile_verified("performance", settle_seconds=0)

    actionable = result.get("actionable") or ""
    assert result["ok"] is False
    assert "Do not run `sudo mtplx tune`" in actionable
    assert "mtplx max --grant-sudo" in actionable
    assert "Then re-run `mtplx tune` as your normal user" in actionable
    thermal.detect_thermal_control.cache_clear()


def test_set_thermal_profile_verified_handles_no_tool(monkeypatch):
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: None)
    monkeypatch.setattr(thermal.shutil, "which", lambda name: None)
    thermal.detect_thermal_control.cache_clear()
    result = thermal.set_thermal_profile_verified("performance", settle_seconds=0)
    assert result["ok"] is False
    assert "mtplx max --install" in (result.get("actionable") or "")
    thermal.detect_thermal_control.cache_clear()


def test_restore_thermal_profile_verified_requires_auto_status(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    auto_status = (
        '{"fans": ['
        '{"actual_rpm": 2400, "target_rpm": 2318, "max_rpm": 7826, "mode": "auto", "index": 0},'
        '{"actual_rpm": 2450, "target_rpm": 2503, "max_rpm": 7826, "mode": "auto", "index": 1}'
        ']}'
    )

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            return {"command": command, "returncode": 0, "ok": True, "stdout": auto_status, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.restore_thermal_profile_verified()

    assert result["ok"] is True
    assert result["message"] == "fan profile restored"
    thermal.detect_thermal_control.cache_clear()


def test_restore_thermal_profile_verified_fails_when_still_manual(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    manual_status = (
        '{"fans": ['
        '{"actual_rpm": 2400, "target_rpm": 7826, "max_rpm": 7826, "mode": "manual", "index": 0}'
        ']}'
    )

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            return {"command": command, "returncode": 0, "ok": True, "stdout": manual_status, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.restore_thermal_profile_verified()

    assert result["ok"] is False
    assert "not verified" in result["message"]
    thermal.detect_thermal_control.cache_clear()


def test_restore_thermal_profile_verified_accepts_auto_with_transient_max_target(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    suspicious_status = (
        '{"fans": ['
        '{"actual_rpm": 2400, "target_rpm": 7826, "max_rpm": 7826, "mode": "auto", "index": 0}'
        ']}'
    )

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            return {"command": command, "returncode": 0, "ok": True, "stdout": suspicious_status, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)

    result = thermal.restore_thermal_profile_verified(settle_timeout_s=0)

    assert result["ok"] is True
    assert result["message"] == "fan profile restored"
    thermal.detect_thermal_control.cache_clear()


def test_restore_thermal_profile_verified_waits_for_auto_target_to_settle(monkeypatch):
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: "/usr/local/bin/thermalforge")
    snapshots = [
        (
            '{"fans": ['
            '{"actual_rpm": 7400, "target_rpm": 7826, "max_rpm": 7826, "mode": "auto", "index": 0}'
            ']}'
        ),
        (
            '{"fans": ['
            '{"actual_rpm": 2400, "target_rpm": 2318, "max_rpm": 7826, "mode": "auto", "index": 0}'
            ']}'
        ),
    ]

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command and command[-1] == "status":
            stdout = snapshots.pop(0) if snapshots else (
                '{"fans": ['
                '{"actual_rpm": 2400, "target_rpm": 2318, "max_rpm": 7826, "mode": "auto", "index": 0}'
                ']}'
            )
            return {"command": command, "returncode": 0, "ok": True, "stdout": stdout, "stderr": ""}
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_run)
    monkeypatch.setattr(thermal.time, "sleep", lambda _seconds: None)

    result = thermal.restore_thermal_profile_verified(settle_timeout_s=2, poll_interval_s=0.1)

    assert result["ok"] is True
    assert result["message"] == "fan profile restored"
    thermal.detect_thermal_control.cache_clear()


def test_install_always_restores_fans_even_when_verification_fails(monkeypatch, tmp_path):
    """Regression: a previous bug pinned the user's fans because verification
    failed (settle window too short) and we skipped the restore call. The
    install path must ALWAYS run `thermalforge auto` on the way out."""
    thermal.detect_thermal_control.cache_clear()
    bin_dir = tmp_path / "mtplx-bin"
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_DIR", str(bin_dir))
    monkeypatch.setattr(thermal, "MTPLX_THERMALFORGE_PATH", str(bin_dir / "thermalforge"))
    monkeypatch.setattr(
        thermal.shutil,
        "which",
        lambda name: {"git": "/usr/bin/git", "swift": "/usr/bin/swift"}.get(name),
    )

    build_dir = tmp_path / "ThermalForge"
    monkeypatch.setattr(thermal, "THERMALFORGE_BUILD_DIR", str(build_dir))

    def fake_run(command, *, timeout_s=None, cwd=None):
        if command[0] == "/usr/bin/git" and "clone" in command:
            build_dir.mkdir(parents=True, exist_ok=True)
            (build_dir / ".git").mkdir(exist_ok=True)
        if command[0] == "/usr/bin/swift" and "build" in command:
            release_dir = build_dir / ".build" / "release"
            release_dir.mkdir(parents=True, exist_ok=True)
            (release_dir / "thermalforge").write_text("#!/bin/sh\nexit 0\n")
            (release_dir / "thermalforge").chmod(0o755)
        return {"command": command, "returncode": 0, "ok": True, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_streaming", fake_run)
    monkeypatch.setattr(thermal, "_run_probe", fake_run)
    monkeypatch.setattr(
        thermal,
        "install_passwordless_sudoers_rule",
        lambda **kw: {"ok": True, "step": "passwordless_sudoers", "message": "ok"},
    )
    # Force verification to FAIL — this is the bug-trigger scenario.
    monkeypatch.setattr(
        thermal,
        "set_thermal_profile_verified",
        lambda profile, **kw: {"ok": False, "message": "fans not commanding max"},
    )

    restored: list[str] = []

    def fake_set(profile, **kw):
        restored.append(profile)
        return {"ok": True, "profile": profile}

    monkeypatch.setattr(thermal, "set_thermal_profile", fake_set)

    result = thermal.install_thermal_control(method="source")

    assert result["ok"] is False
    # Critical: even though verification failed, we restored fans.
    assert "silent" in restored, restored
    thermal.detect_thermal_control.cache_clear()


# -- Smart's rule: quiet start, only up while working, hold until macOS is calm ---


def _wait_for(predicate, timeout_s: float = 5.0) -> bool:
    deadline = _time.monotonic() + timeout_s
    while _time.monotonic() < deadline:
        if predicate():
            return True
        _time.sleep(0.01)
    return False


def _smart(monkeypatch, calls, *, temp=95.0, limited=False, **kwargs):
    """A controller on stubbed hardware. Change ``mac["temp"]`` and ``mac["limited"]`` as it runs."""
    _patch_smart_fan_hardware(monkeypatch, calls)
    mac = {"temp": temp, "limited": limited}
    monkeypatch.setattr(
        thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": mac["temp"], "sensor": "TCMb"}
    )
    monkeypatch.setattr(thermal, "_macos_limits_the_chip", lambda: mac["limited"])
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVE_TEMP_POLL_S", 0.01)
    return thermal.SmartFanController(desktop=False, **kwargs), mac


def test_smart_fan_stays_silent_for_a_short_answer_on_a_hot_chip(monkeypatch):
    calls: list[str] = []
    controller, _mac = _smart(monkeypatch, calls, quiet_start_s=0.3)
    controller.begin_request("one line")
    _time.sleep(0.1)
    controller.end_request("one line", wait_for_restore=True)
    assert calls == []

    controller._active_started_at = None  # a new stretch of work
    controller.begin_request("long")
    _time.sleep(0.1)
    assert calls == []
    assert controller.wait_for_ramp(5.0) is True
    controller.end_request("long", wait_for_restore=True)
    assert calls == ["performance", "auto"]


def test_smart_fan_goes_to_full_at_once_when_macos_limits_the_chip(monkeypatch):
    calls: list[str] = []
    controller, _mac = _smart(monkeypatch, calls, temp=60.0, limited=True, quiet_start_s=60)
    controller.begin_request("next turn on a hot Mac")
    assert controller.wait_for_ramp(5.0) is True
    controller.end_request("next turn on a hot Mac", wait_for_restore=True)


def test_smart_fan_never_slows_down_while_a_model_works(monkeypatch):
    calls: list[str] = []
    controller, mac = _smart(monkeypatch, calls, restore_delay_s=0, quiet_start_s=0)
    controller.begin_request("long")
    assert controller.wait_for_ramp(5.0) is True
    mac["temp"] = 50.0  # the starved chip cools
    _time.sleep(0.1)
    assert controller.status()["current_level"] == 3
    assert calls == ["performance"]
    controller.end_request("long")
    assert _wait_for(lambda: calls == ["performance", "auto"]), calls


def test_smart_fan_holds_until_macos_is_calm_and_never_past_the_cap(monkeypatch):
    calls: list[str] = []
    controller, mac = _smart(monkeypatch, calls, limited=True, restore_delay_s=0.05, quiet_start_s=0)
    controller.begin_request("a")
    assert controller.wait_for_ramp(5.0) is True
    controller.end_request("a")
    _time.sleep(0.2)
    assert controller.status()["holding"] is True
    assert calls == ["performance"]
    mac["limited"] = False
    assert _wait_for(lambda: calls == ["performance", "auto"]), calls

    mac["limited"] = True
    monkeypatch.setattr(thermal.SmartFanController, "_HOLD_MAX_S", 0.2)
    controller.begin_request("b")
    assert controller.wait_for_ramp(5.0) is True
    controller.end_request("b")
    assert _wait_for(lambda: calls[-1] == "auto"), calls


def test_smart_fan_keeps_the_speed_through_the_gaps_of_an_agent_session(monkeypatch):
    calls: list[str] = []
    controller, _mac = _smart(monkeypatch, calls, restore_delay_s=1.0, quiet_start_s=0.2)
    for turn in range(4):  # turns shorter than the quiet start, closer than the hold
        controller.begin_request(str(turn))
        _time.sleep(0.1)
        controller.end_request(str(turn))
        _time.sleep(0.02)
    assert calls == ["performance"]
    controller.restore_now()
    assert calls == ["performance", "auto"]


def test_smart_fan_repeats_its_order_because_macos_takes_the_fans_back(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(thermal, "MAX_SESSION_REASSERT_INTERVAL_S", 0.05)
    controller, _mac = _smart(monkeypatch, calls, quiet_start_s=0)
    controller.begin_request("ten minutes")
    assert _wait_for(lambda: len(calls) >= 3), calls
    controller.end_request("ten minutes", wait_for_restore=True)
    assert set(calls[:-1]) == {"performance"} and calls[-1] == "auto"


def test_smart_fan_leaves_fans_alone_that_somebody_set_by_hand(monkeypatch):
    calls: list[str] = []
    said: list[str] = []
    controller, _mac = _smart(monkeypatch, calls, quiet_start_s=0, log=said.append)
    monkeypatch.setattr("mtplx.overdrive.detect_fan_count", lambda **_kw: 2)
    monkeypatch.setattr(thermal.SmartFanController, "_may_take_the_fans", _MAY_TAKE_THE_FANS)
    monkeypatch.setattr(thermal.SmartFanController, "_NOT_OURS_RECHECK_S", 0.01)
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)
    by_hand = {"ok": True, "fans": [{"mode": "manual", "target_rpm": 3000}]}
    monkeypatch.setattr(thermal, "fan_summary", lambda: by_hand)
    controller.begin_request("long")
    _time.sleep(0.1)
    controller.end_request("long", wait_for_restore=True)
    assert calls == []
    assert len(said) == 1 and "Smart did not set" in said[0]


def _play(monkeypatch, tmp_path, script, *, until=400.0, left_at_full_by=None, readings=None):
    """The real rule on pretend fans and a clock that jumps, so 8, 20 and 60 seconds cost nothing.

    ``script`` holds (second, action) pairs, and ``readings`` may garble what the fan helper reports.
    Returns the orders Smart sent as (second, what), and the fans, the lease file and the controller
    as they stood at the end.
    """
    start, script = 1000.0, sorted(script, key=lambda step: step[0])
    clock, orders = [start], []
    fans = {"mode": "auto", "target_rpm": 2317, "actual_rpm": 2317, "raw": {"min_rpm": 2317, "max_rpm": 7826}}
    marker = tmp_path / "max-active.json"

    def order(what, **state):
        orders.append((clock[0] - start, what))
        fans.update(state)
        return {"ok": True}

    def apple():
        return order("auto", mode="auto", target_rpm=2317)

    def hooks():
        token = thermal._write_max_marker()

        def cleanup():
            thermal._clear_max_marker(token)
            return apple()

        cleanup.owner_token = token
        return cleanup

    if left_at_full_by is not None:
        fans.update(mode="manual", target_rpm=7826)
        marker.write_text(json.dumps({"pid": left_at_full_by, "owner_token": "old"}))
    monkeypatch.setattr(thermal, "MAX_MARKER_FILE", marker)
    monkeypatch.setattr(thermal, "time", SimpleNamespace(
        monotonic=lambda: clock[0], time=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s)))
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)
    monkeypatch.setattr("mtplx.overdrive.detect_fan_count", lambda **_kw: 2)
    monkeypatch.setattr(thermal.SmartFanController, "_may_take_the_fans", _MAY_TAKE_THE_FANS)
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": 95.0, "sensor": "TCMb"})
    monkeypatch.setattr(thermal, "fan_summary", lambda: {
        "ok": True, "fans": [readings(clock[0] - start, dict(fans)) if readings else dict(fans)]})
    monkeypatch.setattr(thermal, "set_thermal_profile", lambda _p: order("full", mode="manual", target_rpm=7826))
    monkeypatch.setattr(thermal, "restore_thermal_profile_verified", lambda **_kw: apple())
    monkeypatch.setattr(thermal, "install_max_lifecycle_hooks", hooks)
    controller = thermal.SmartFanController(desktop=False)

    class Jump(_threading.Condition):
        def wait(self, timeout=None):
            if script and (timeout is None or script[0][0] + start <= clock[0] + timeout):
                clock[0] = max(clock[0], script[0][0] + start)
                script.pop(0)[1](controller, fans)
            elif timeout is None or clock[0] + timeout > start + until:
                controller._shutdown = True
            else:
                clock[0] += timeout

    controller._cond = Jump(controller._lock)
    controller._ensure_worker_locked = lambda: None
    controller._worker_loop()
    return SimpleNamespace(orders=orders, fans=fans, marker=marker, controller=controller)


def _answers(*spans):
    return [
        step
        for name, (begin, end) in enumerate(spans)
        for step in (
            (begin, lambda c, _f, name=name: c.begin_request(str(name))),
            (end, lambda c, _f, name=name: c.end_request(str(name))),
        )
    ]


def test_smart_fan_is_silent_for_every_short_answer_of_a_chat(monkeypatch, tmp_path):
    # Five answers of 4 s with 12 s to read each one.
    chat = _answers(*((16.0 * n, 16.0 * n + 4) for n in range(5)))
    assert _play(monkeypatch, tmp_path, chat).orders == []
    # Twelve agent steps of 4 s, 1 s apart, are one minute of work.
    agent = _answers(*((5.0 * n, 5.0 * n + 4) for n in range(12)))
    assert _play(monkeypatch, tmp_path, agent, until=100).orders == [(8, "full"), (79, "auto")]


@pytest.mark.parametrize("second", [14, 205])
def test_smart_fan_lets_go_when_somebody_sets_a_speed_after_it(monkeypatch, tmp_path, second):
    """During the answer or in the hold after it: no new order, no restore, and no lease left that would restore."""
    by_hand = (second, lambda _c, fans: fans.update(mode="manual", target_rpm=3000))
    day = _play(monkeypatch, tmp_path, [*_answers((0, 200)), by_hand])
    assert day.fans["target_rpm"] == 3000
    assert max(at for at, _what in day.orders) < second
    assert not day.marker.exists() and day.controller._cleanup is None
    assert day.controller.status()["active"] is False


def test_smart_fan_comes_back_once_the_fans_are_free_again(monkeypatch, tmp_path):
    by_hand = (14, lambda _c, fans: fans.update(mode="manual", target_rpm=3000))
    given_back = (100, lambda _c, fans: fans.update(mode="auto", target_rpm=2317))
    day = _play(monkeypatch, tmp_path, [*_answers((0, 200)), by_hand, given_back])
    assert day.orders[0] == (8, "full") and 100 < day.orders[1][0] <= 116
    assert day.orders[-1] == (220, "auto")


@pytest.mark.parametrize("garbled", [
    lambda at, fan: {**fan, "target_rpm": None} if at > 60 else fan,  # the target stays unreadable
    lambda at, fan: {**fan, "target_rpm": 0} if at in (68, 220) else fan,  # one wrong reading each time
])
def test_smart_fan_never_walks_away_from_its_own_speed_over_a_bad_reading(monkeypatch, tmp_path, garbled):
    day = _play(monkeypatch, tmp_path, _answers((0, 200)), readings=garbled)
    at, what = day.orders[-1]
    assert what == "auto" and 200 <= at <= 221  # an order it cannot verify gets no hold
    assert day.fans["mode"] == "auto" and not day.marker.exists()


def test_smart_fan_leaves_the_fans_to_another_mtplx_that_already_has_them(monkeypatch, tmp_path):
    # Two servers that both raise the fans would each take the other's speed for a hand setting.
    day = _play(monkeypatch, tmp_path, _answers((0, 200)), left_at_full_by=os.getppid())
    assert day.orders == [] and day.marker.exists()


def test_smart_fan_heals_full_speed_left_by_a_session_that_died(monkeypatch, tmp_path):
    day = _play(monkeypatch, tmp_path, _answers((0, 30)), left_at_full_by=99_999_999)
    assert day.orders == [(8, "auto"), (8, "full"), (50, "auto")]


def test_smart_fan_delay_counts_from_the_order_not_from_an_earlier_answer(monkeypatch, tmp_path):
    day = _play(monkeypatch, tmp_path, _answers((0, 4), (300, 350)), until=340)
    assert day.orders == [(308, "full")]
    assert day.controller.status()["ramp_latency_s"] < 1


def test_smart_fan_says_nothing_on_a_mac_without_fans(monkeypatch):
    from mtplx import overdrive

    calls: list[str] = []
    said: list[str] = []
    controller, _mac = _smart(monkeypatch, calls, quiet_start_s=0, log=said.append)
    monkeypatch.setattr(thermal.SmartFanController, "_may_take_the_fans", _MAY_TAKE_THE_FANS)
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: {"available": False, "selected": None})
    for fans, chassis in ((0, overdrive.CHASSIS_UNKNOWN), (None, overdrive.CHASSIS_MACBOOK_AIR)):
        monkeypatch.setattr(overdrive, "detect_fan_count", lambda fans=fans, **_kw: fans)
        monkeypatch.setattr(overdrive, "detect_chassis_class", lambda chassis=chassis, **_kw: chassis)
        controller.begin_request("long")
        _time.sleep(0.05)
        controller.end_request("long", wait_for_restore=True)
    assert calls == [] and said == [] and controller.status()["last_error"] is None


def test_smart_fan_without_a_fan_helper_says_so_once_and_stays_out(monkeypatch):
    calls: list[str] = []
    said: list[str] = []
    controller, _mac = _smart(monkeypatch, calls, quiet_start_s=0, log=said.append)
    monkeypatch.setattr("mtplx.overdrive.detect_fan_count", lambda **_kw: 2)
    monkeypatch.setattr(thermal.SmartFanController, "_may_take_the_fans", _MAY_TAKE_THE_FANS)
    monkeypatch.setattr(thermal.SmartFanController, "_NOT_OURS_RECHECK_S", 0.01)
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: {"available": False, "selected": None})
    monkeypatch.setattr(thermal, "_detect_v2_daemon_socket", lambda **_kw: None)
    for turn in ("a", "b"):
        controller.begin_request(turn)
        _time.sleep(0.05)
        controller.end_request(turn, wait_for_restore=True)
    assert calls == []
    assert len(said) == 1 and "mtplx max --install" in said[0]
    # What /health hands the app as smart_fan_last_error.
    assert controller.status()["last_error"] == "no fan helper installed"


def test_soc_temperature_reads_m5_in_process(monkeypatch):
    from mtplx import overdrive

    monkeypatch.setattr(
        overdrive, "read_thermal_telemetry", lambda **_kw: SimpleNamespace(tcmb_c=88.4)
    )
    monkeypatch.setattr(thermal, "thermal_status", lambda: pytest.fail("started the fan helper"))
    assert thermal.soc_temperature_c() == {"ok": True, "celsius": 88.4, "sensor": "TCMb"}


def _patch_status_temperatures(monkeypatch, temperatures):
    import json as _json
    from mtplx import overdrive

    monkeypatch.setattr(overdrive, "read_thermal_telemetry", lambda **_kw: SimpleNamespace(tcmb_c=None))
    monkeypatch.setattr(
        thermal,
        "thermal_status",
        lambda: {
            "ok": True,
            "status": {"stdout": _json.dumps({"fans": [], "temperatures": temperatures})},
        },
    )


def test_soc_temperature_prefers_hottest_cpu_die_sensor(monkeypatch):
    _patch_status_temperatures(
        monkeypatch,
        {"TCMb": 91.8, "TCDX": 60.9, "TB0T": 35.8, "Tp0C": 99.0},
    )

    reading = thermal.soc_temperature_c()

    assert reading["ok"] is True
    assert reading["sensor"] == "TCMb"
    assert reading["celsius"] == 91.8


def test_soc_temperature_filters_sentinel_values_and_falls_back(monkeypatch):
    _patch_status_temperatures(monkeypatch, {"TCMb": 0.0, "Tp0C": 61.7})

    reading = thermal.soc_temperature_c()

    assert reading["ok"] is True
    assert reading["sensor"] == "Tp0C"


def test_soc_temperature_without_temperature_data_is_not_ok(monkeypatch):
    _patch_status_temperatures(monkeypatch, {})

    assert thermal.soc_temperature_c()["ok"] is False


def test_is_desktop_mac_detects_studio_and_respects_override(monkeypatch):
    monkeypatch.delenv("MTPLX_DESKTOP_MAC", raising=False)
    for model_id in ("Mac13,1", "Mac14,14", "Mac15,14", "Mac16,9", "MacStudio1,1", "Macmini9,1"):
        monkeypatch.setattr(thermal, "_sysctl_hw_model", lambda m=model_id: m)
        assert thermal.is_desktop_mac() is True
    for model_id in ("Mac17,7", "Mac16,1", "Mac16,12", "MacBookPro18,2"):
        monkeypatch.setattr(thermal, "_sysctl_hw_model", lambda m=model_id: m)
        assert thermal.is_desktop_mac() is False
    # Unlisted future Mac IDs fall back to battery presence detection.
    monkeypatch.setattr(thermal, "_sysctl_hw_model", lambda: "Mac18,9")
    monkeypatch.setattr(thermal, "_has_internal_battery", lambda: False)
    assert thermal.is_desktop_mac() is True
    monkeypatch.setattr(thermal, "_has_internal_battery", lambda: True)
    assert thermal.is_desktop_mac() is False
    monkeypatch.setattr(thermal, "_has_internal_battery", lambda: None)
    assert thermal.is_desktop_mac() is False
    monkeypatch.setenv("MTPLX_DESKTOP_MAC", "1")
    assert thermal.is_desktop_mac() is True
    monkeypatch.setenv("MTPLX_DESKTOP_MAC", "0")
    assert thermal.is_desktop_mac() is False


def test_set_fan_rpm_prefers_daemon_socket_and_falls_back_to_cli(monkeypatch):
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)
    sent: list[str] = []
    current_target = [2600]

    def fake_sock(cmd, *, timeout_s=3.0):
        sent.append(cmd)
        return {"ok": True, "response": "ok", "command": ["<socket>", cmd]}

    monkeypatch.setattr(thermal, "_daemon_socket_send", fake_sock)
    monkeypatch.setattr(
        thermal,
        "fan_summary",
        lambda: {"ok": True, "fans": [{"mode": "manual", "target_rpm": current_target[0], "max_capacity_rpm": 5000}]},
    )

    res = thermal.set_fan_rpm(2600)
    assert res["ok"] is True
    assert res["rpm"] == 2600
    assert sent == ["set 2600"]

    # Socket absent -> CLI `set <rpm>` fallback must verify actual target_rpm
    monkeypatch.setattr(thermal, "_daemon_socket_send", lambda *a, **k: None)
    cli_cmds: list[list[str]] = []

    def fake_probe(cmd, *, timeout_s=3.0):
        cli_cmds.append(cmd)
        current_target[0] = int(cmd[-1])
        return {"ok": True, "command": cmd, "returncode": 0, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_probe)
    res2 = thermal.set_fan_rpm(2200)
    assert res2["ok"] is True
    assert cli_cmds[0][-2:] == ["set", "2200"]

    # CLI exit 0 without verified target RPM must fail closed.
    monkeypatch.setattr(
        thermal,
        "_run_probe",
        lambda cmd, *, timeout_s=3.0: {"ok": True, "command": cmd, "returncode": 0, "stdout": "", "stderr": ""},
    )
    monkeypatch.setattr(
        thermal,
        "fan_summary",
        lambda: {"ok": True, "fans": [{"mode": "auto", "target_rpm": 1200, "max_capacity_rpm": 5000}]},
    )
    res3 = thermal.set_fan_rpm(3000)
    assert res3["ok"] is False


def test_smart_fan_cool_turn_stays_on_auto_with_zero_hardware_calls(monkeypatch):
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    monkeypatch.setattr(thermal, "set_fan_rpm", lambda rpm: calls.append(("rpm", rpm)) or {"ok": True, "rpm": rpm})
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": 60.0, "sensor": "TCMb"})

    controller = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    controller.begin_request("cool")
    assert controller.wait_for_step(5.0) == 0
    assert controller.status()["current_level"] == 0
    assert calls == []

    status = controller.end_request("cool", wait_for_restore=True)
    assert status["current_level"] == 0
    assert calls == []
    controller._shutdown = True


def test_smart_fan_stepped_ramp_laptop_and_desktop(monkeypatch):
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    fan_mode = ["auto"]

    def track_profile(profile):
        calls.append(profile)
        fan_mode[0] = "max" if profile in ("performance", "max") else "auto"
        return {"ok": True, "profile": profile}

    monkeypatch.setattr(thermal, "set_thermal_profile", track_profile)
    monkeypatch.setattr(
        thermal,
        "install_max_lifecycle_hooks",
        lambda: (lambda: track_profile("auto")),
    )
    monkeypatch.setattr(
        thermal,
        "fan_summary",
        lambda: {
            "ok": True,
            "fans": [
                {"mode": fan_mode[0], "target_rpm": 5000 if fan_mode[0] == "max" else 1200, "actual_rpm": 1200, "max_capacity_rpm": 5000, "raw": {"min_rpm": 1000}},
            ],
        },
    )
    monkeypatch.setattr(
        thermal,
        "set_fan_rpm",
        lambda rpm: calls.append(("rpm", rpm)) or {"ok": True, "rpm": rpm},
    )
    current_temp = [65.0]
    monkeypatch.setattr(
        thermal,
        "soc_temperature_c",
        lambda: {"ok": True, "celsius": current_temp[0], "sensor": "TCMb"},
    )
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVE_TEMP_POLL_S", 0.02)

    controller = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    assert controller.status()["profile_kind"] == "laptop"
    controller.begin_request("r1")
    assert controller.wait_for_step(5.0) == 0

    # Warm to 72C -> level 1 (55% of 1000..5000 = 3200 RPM)
    current_temp[0] = 72.0
    assert _wait_until(lambda: controller.status()["current_level"] == 1)
    assert calls[-1] == ("rpm", 3200)

    # Cooler while it works: the step stays
    current_temp[0] = 69.0
    _time.sleep(0.08)
    assert controller.status()["current_level"] == 1

    # Climb to 84C -> level 2 (80% of 1000..5000 = 4200 RPM)
    current_temp[0] = 84.0
    assert _wait_until(lambda: controller.status()["current_level"] == 2)
    assert calls[-1] == ("rpm", 4200)

    # Peak at 92C -> level 3 (max/performance)
    current_temp[0] = 92.0
    assert _wait_until(lambda: controller.status()["current_level"] == 3 and controller.status()["commanded_max"] is True)

    controller.end_request("r1", wait_for_restore=True)
    controller._shutdown = True

    # Desktop profile (Mac Studio): higher thresholds and gentler RPM fractions
    desktop_ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=True, quiet_start_s=0)
    assert desktop_ctrl.status()["profile_kind"] == "desktop"
    assert desktop_ctrl._desired_level_for_temp(72.0, 0) == 0
    assert desktop_ctrl._desired_level_for_temp(77.0, 0) == 1
    assert desktop_ctrl._target_rpm_for_level(1) == 2800  # 1000 + 0.45 * 4000
    assert desktop_ctrl._desired_level_for_temp(87.0, 1) == 2
    assert desktop_ctrl._desired_level_for_temp(93.0, 2) == 3
    desktop_ctrl._shutdown = True


def test_smart_fan_without_a_sensor_is_quiet_on_a_short_turn(monkeypatch):
    calls: list[str] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    controller = thermal.SmartFanController(restore_delay_s=0, quiet_start_s=0.25)
    controller.begin_request("short")
    assert controller.wait_for_step(5.0) == 0
    assert calls == []
    controller.end_request("short", wait_for_restore=True)
    assert calls == []

    # Longer sensorless turn ramps once delay elapses
    controller.begin_request("long")
    assert controller.wait_for_ramp(5.0) is True
    assert calls == ["performance"]
    controller.end_request("long", wait_for_restore=True)
    assert calls == ["performance", "auto"]
    controller._shutdown = True


def test_smart_fan_step_active_detach_race_never_touches_hardware_or_restores(monkeypatch):
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)

    # Case 1: detach fires while soc_temperature_c() is in flight
    c1 = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    monkeypatch.setattr(c1, "_ensure_lifecycle_hooks", lambda *_a, **_k: calls.append("hooks") or True)
    monkeypatch.setattr(c1, "_ensure_worker_locked", lambda: None)
    c1.begin_request("r1")
    monkeypatch.setattr(
        thermal,
        "soc_temperature_c",
        lambda: (c1.detach(), {"ok": True, "celsius": 76.0, "sensor": "TCMb"})[1],
    )
    monkeypatch.setattr(thermal, "set_fan_rpm", lambda rpm: calls.append(("rpm", rpm)) or {"ok": True, "rpm": rpm})
    c1._do_step_active()
    assert calls == []
    status1 = c1.status()
    assert status1["current_level"] == 0
    assert status1["active"] is False
    assert status1["commanded_max"] is False
    c1._shutdown = True

    # Case 2: detach fires while set_fan_rpm() is in flight (hooks armed before write;
    # detach clears _cleanup and fences state updates without restoring auto)
    calls.clear()
    c2 = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    monkeypatch.setattr(c2, "_ensure_lifecycle_hooks", lambda *_a, **_k: calls.append("hooks") or True)
    monkeypatch.setattr(c2, "_ensure_worker_locked", lambda: None)
    c2.begin_request("r2")
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"})
    monkeypatch.setattr(
        thermal,
        "set_fan_rpm",
        lambda rpm: (c2.detach(), calls.append(("rpm", rpm)), {"ok": True, "rpm": rpm})[2],
    )
    c2._do_step_active()
    assert calls[0] == "hooks"
    assert len(calls) == 2 and calls[1][0] == "rpm"
    assert "auto" not in calls
    status2 = c2.status()
    assert status2["current_level"] == 0
    assert status2["active"] is False
    assert status2["commanded_max"] is False
    with c2._lock:
        assert c2._cleanup is None
        assert c2._hw_op_depth == 0
    c2._shutdown = True


def test_smart_fan_unsupported_and_failed_step_avoid_hook_leak_and_retry_storm(monkeypatch):
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    hook_calls: list[str] = []
    monkeypatch.setattr(thermal, "install_max_lifecycle_hooks", lambda: hook_calls.append("installed") or (lambda: {"ok": True}))
    current_temp = [76.0]
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": current_temp[0], "sensor": "TCMb"})
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVE_TEMP_POLL_S", 0.02)

    # Unsupported intermediate controller (e.g. TG Pro): falls back once to _do_ramp(),
    # and subsequent steady 76C polls must NOT re-issue performance repeatedly.
    rpm_attempts: list[int] = []
    monkeypatch.setattr(
        thermal,
        "set_fan_rpm",
        lambda rpm: (rpm_attempts.append(rpm), {"ok": False, "unsupported_controller": True, "rpm": rpm, "message": "unsupported"})[1],
    )
    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    ctrl.begin_request("u1")
    assert ctrl.wait_for_ramp(5.0) is True
    _time.sleep(0.08)  # multiple 20ms temp polls at steady 76C
    assert rpm_attempts == [rpm_attempts[0]]
    assert calls == ["performance"]
    assert hook_calls == ["installed"]
    ctrl.end_request("u1", wait_for_restore=True)
    ctrl._shutdown = True

    # ThermalForge intermediate RPM failure: hooks armed before write, bounded backoff
    # prevents a retry storm at 76C, AND temperature polling stays alive so rising to
    # 96C immediately escalates to level-3 max (`performance`).
    hook_calls.clear()
    calls.clear()
    rpm_attempts.clear()
    current_temp[0] = 76.0
    monkeypatch.setattr(
        thermal,
        "set_fan_rpm",
        lambda rpm: (
            rpm_attempts.append(rpm),
            {"ok": False, "rpm": rpm, "hw_mutated": False, "restore_verified": True, "message": "sudo denied"},
        )[1],
    )
    ctrl2 = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    ctrl2.begin_request("f1")
    assert ctrl2.wait_for_ramp(5.0) is False
    _time.sleep(0.06)
    assert len(rpm_attempts) == 2
    assert hook_calls == ["installed"]
    assert ctrl2.status()["active"] is False

    # Die heats up to 96C during the same request -> MUST still escalate to level-3 max!
    current_temp[0] = 96.0
    assert _wait_until(lambda: ctrl2.status()["current_level"] == 3 and ctrl2.status()["commanded_max"] is True)
    assert ctrl2.status()["active"] is True
    assert calls == ["performance"]
    ctrl2.end_request("f1", wait_for_restore=True)
    ctrl2._shutdown = True


def test_smart_fan_end_request_during_in_flight_set_fan_rpm_restores_auto(monkeypatch):
    """If end_request(..., wait_for_restore=True) fires while set_fan_rpm() is already
    in flight on hardware, wait_for_restore waits and _worker_loop restores Apple Auto
    once set_fan_rpm finishes (distinct from detach(), which leaves fans untouched)."""
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    fan_mode, ordered = ["auto"], [1200]

    def track_profile(profile):
        calls.append(profile)
        fan_mode[0] = "max" if profile in ("performance", "max") else "auto"
        return {"ok": True, "profile": profile}

    monkeypatch.setattr(thermal, "set_thermal_profile", track_profile)
    monkeypatch.setattr(
        thermal,
        "install_max_lifecycle_hooks",
        lambda: (lambda: track_profile("auto")),
    )
    monkeypatch.setattr(
        thermal,
        "fan_summary",
        lambda: {
            "ok": True,
            "fans": [
                {
                    "mode": fan_mode[0],
                    "target_rpm": {"max": 5000, "manual": ordered[0]}.get(fan_mode[0], 1200),
                    "actual_rpm": 1200,
                    "max_capacity_rpm": 5000,
                    "raw": {"min_rpm": 1000},
                }
            ],
        },
    )
    monkeypatch.setattr(
        thermal,
        "soc_temperature_c",
        lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"},
    )
    entered = _threading.Event()
    release = _threading.Event()

    def slow_set_fan_rpm(rpm):
        entered.set()
        assert release.wait(timeout=5.0)
        fan_mode[0], ordered[0] = "manual", rpm
        calls.append(("rpm", rpm))
        return {"ok": True, "rpm": rpm}

    monkeypatch.setattr(thermal, "set_fan_rpm", slow_set_fan_rpm)

    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    ctrl.begin_request("r1")
    assert entered.wait(timeout=5.0)

    end_result: list[dict[str, object]] = []
    ender = _threading.Thread(
        target=lambda: end_result.append(ctrl.end_request("r1", wait_for_restore=True))
    )
    ender.start()
    assert _wait_until(lambda: ctrl.status()["active_count"] == 0)
    release.set()
    ender.join(timeout=5.0)
    assert not ender.is_alive()

    assert fan_mode[0] == "auto"
    assert calls == [("rpm", 3200), "auto"]
    assert ctrl.status()["current_level"] == 0
    assert ctrl.status()["active"] is False
    assert end_result and end_result[0]["current_level"] == 0
    ctrl._shutdown = True


def test_summary_indicates_auto_and_max_verification_predicates():
    # _summary_indicates_auto: accepts explicit auto/system modes (even with transient high target),
    # rejects manual/max modes even when target_rpm < 4000, and rejects mixed multi-fan states.
    for mode in ("auto", "automatic", "default", "system"):
        assert thermal._summary_indicates_auto(
            {"ok": True, "fans": [{"mode": mode, "target_rpm": 7826}]}
        ) is True
    assert thermal._summary_indicates_auto(
        {"ok": True, "fans": [{"mode": "manual", "target_rpm": 2500}]}
    ) is False
    assert thermal._summary_indicates_auto(
        {"ok": True, "fans": [{"mode": "manual", "target_rpm": 3000}]}
    ) is False
    assert thermal._summary_indicates_auto(
        {"ok": True, "fans": [{"mode": "max", "target_rpm": 2500}]}
    ) is False
    assert thermal._summary_indicates_auto(
        {
            "ok": True,
            "fans": [
                {"mode": "auto", "target_rpm": 1200},
                {"mode": "manual", "target_rpm": 2500},
            ],
        }
    ) is False
    # Omitted mode falls back to target_rpm < 4000.
    assert thermal._summary_indicates_auto(
        {"ok": True, "fans": [{"mode": None, "target_rpm": 2200}]}
    ) is True
    assert thermal._summary_indicates_auto(
        {"ok": True, "fans": [{"mode": "", "target_rpm": 4500}]}
    ) is False

    # _summary_indicates_max: requires max/ramped target on ALL fans, never accepts manual 2500 RPM
    # or auto mode at high RPM.
    assert thermal._summary_indicates_max(
        {
            "ok": True,
            "fans": [
                {"mode": "manual", "target_rpm": 7826, "max_capacity_rpm": 7826},
                {"mode": "manual", "target_rpm": 7826, "max_capacity_rpm": 7826},
            ],
        }
    ) is True
    assert thermal._summary_indicates_max(
        {"ok": True, "fans": [{"mode": "max", "target_rpm": 5000, "max_capacity_rpm": 5000}]}
    ) is True
    assert thermal._summary_indicates_max(
        {"ok": True, "fans": [{"mode": "max", "target_rpm": None}]}
    ) is True
    assert thermal._summary_indicates_max(
        {"ok": True, "fans": [{"mode": "manual", "target_rpm": 2500, "max_capacity_rpm": 5000}]}
    ) is False
    assert thermal._summary_indicates_max(
        {"ok": True, "fans": [{"mode": "manual", "target_rpm": 2500}]}
    ) is False
    assert thermal._summary_indicates_max(
        {"ok": True, "fans": [{"mode": "auto", "target_rpm": 4800, "max_capacity_rpm": 5000}]}
    ) is False
    assert thermal._summary_indicates_max(
        {
            "ok": True,
            "fans": [
                {"mode": "manual", "target_rpm": 7826, "max_capacity_rpm": 7826},
                {"mode": "manual", "target_rpm": 2500, "max_capacity_rpm": 7826},
            ],
        }
    ) is False
    assert thermal._summary_indicates_max(
        {
            "ok": True,
            "fans": [
                {"mode": "manual", "target_rpm": 7826, "max_capacity_rpm": 7826},
                {"mode": "auto", "target_rpm": 1200, "max_capacity_rpm": 7826},
            ],
        }
    ) is False


def test_verify_rpm_target_all_fans_clamped_and_set_fan_rpm_settle_and_rollback(monkeypatch):
    # Partial manual fan update must fail verification (never accept any()).
    assert thermal._verify_rpm_target(
        {
            "ok": True,
            "fans": [
                {"mode": "manual", "target_rpm": 4000, "max_capacity_rpm": 5000, "raw": {"min_rpm": 1000}},
                {"mode": "auto", "target_rpm": 1100, "max_capacity_rpm": 5000, "raw": {"min_rpm": 1000}},
            ],
        },
        4000,
    ) is False
    assert thermal._verify_rpm_target(
        {
            "ok": True,
            "fans": [
                {"mode": "manual", "target_rpm": 4000, "max_capacity_rpm": 5000, "raw": {"min_rpm": 1000}},
                {"mode": "manual", "target_rpm": 1100, "max_capacity_rpm": 5000, "raw": {"min_rpm": 1000}},
            ],
        },
        4000,
    ) is False
    # Asymmetric dual-fan Mac: each fan verified against its clamped hardware envelope.
    assert thermal._verify_rpm_target(
        {
            "ok": True,
            "fans": [
                {"mode": "manual", "target_rpm": 4500, "max_capacity_rpm": 5500, "raw": {"min_rpm": 1000}},
                {"mode": "manual", "target_rpm": 3800, "max_capacity_rpm": 3800, "raw": {"min_rpm": 1000}},
            ],
        },
        4500,
    ) is True

    # Bounded settle/retry on CLI set_fan_rpm: lagging status updates verify within the settle window.
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)
    monkeypatch.setattr(thermal, "_daemon_socket_send", lambda *a, **k: None)
    monkeypatch.setattr(thermal, "time", _FastTime())
    cli_calls: list[list[str]] = []
    monkeypatch.setattr(
        thermal,
        "_run_probe",
        lambda cmd, *, timeout_s=3.0: (
            cli_calls.append(cmd),
            {"ok": True, "command": cmd, "returncode": 0, "stdout": "", "stderr": ""},
        )[1],
    )
    summaries = iter(
        [
            {"ok": True, "fans": [{"mode": "auto", "target_rpm": 1200, "max_capacity_rpm": 5000}]},
            {"ok": True, "fans": [{"mode": "auto", "target_rpm": 1200, "max_capacity_rpm": 5000}]},
            {"ok": True, "fans": [{"mode": "manual", "target_rpm": 2800, "max_capacity_rpm": 5000}]},
        ]
    )
    monkeypatch.setattr(thermal, "fan_summary", lambda: next(summaries))
    res_settled = thermal.set_fan_rpm(2800, verify_timeout_s=5.0, verify_poll_interval_s=0.1)
    assert res_settled["ok"] is True
    assert len(cli_calls) == 1

    # Failed verification after manual write MUST roll back to auto so hardware is never pinned.
    hw_mode = ["auto"]
    restores: list[str] = []

    def fake_probe_write(cmd, *, timeout_s=3.0):
        if "set" in cmd:
            hw_mode[0] = "manual"
            return {"ok": True, "command": cmd, "returncode": 0, "stdout": "", "stderr": ""}
        if "auto" in cmd:
            restores.append("auto")
            hw_mode[0] = "auto"
            return {"ok": True, "command": cmd, "returncode": 0, "stdout": "", "stderr": ""}
        return {"ok": False, "command": cmd, "returncode": 1, "stdout": "", "stderr": ""}

    monkeypatch.setattr(thermal, "_run_probe", fake_probe_write)
    # Fan0 is manual at 3200, fan1 stays auto at 1200 while manual -> verification fails, rollback runs.
    monkeypatch.setattr(
        thermal,
        "fan_summary",
        lambda: (
            {
                "ok": True,
                "fans": [
                    {"mode": "manual", "target_rpm": 3200, "max_capacity_rpm": 5000},
                    {"mode": "auto", "target_rpm": 1200, "max_capacity_rpm": 5000},
                ],
            }
            if hw_mode[0] == "manual"
            else {
                "ok": True,
                "fans": [
                    {"mode": "auto", "target_rpm": 1200, "max_capacity_rpm": 5000},
                    {"mode": "auto", "target_rpm": 1200, "max_capacity_rpm": 5000},
                ],
            }
        ),
    )
    res_rolled_back = thermal.set_fan_rpm(3200, verify_timeout_s=1.0, verify_poll_interval_s=0.1)
    assert res_rolled_back["ok"] is False
    assert res_rolled_back["hw_mutated"] is True
    assert res_rolled_back["restore_verified"] is True
    assert hw_mode[0] == "auto"
    assert restores == ["auto"]


def test_smart_fan_unverified_manual_write_retains_cleanup_until_restore_verifies(monkeypatch):
    """If set_fan_rpm mutates hardware and rollback fails to verify, SmartFanController
    keeps cleanup ownership even though current_level == 0 and end_request restores auto."""
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"})
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVE_TEMP_POLL_S", 0.02)

    restore_attempts: list[int] = []
    restore_outcomes = [
        {"ok": False, "message": "daemon busy"},
        {"ok": True, "profile": "silent"},
    ]

    def fake_cleanup():
        restore_attempts.append(1)
        return restore_outcomes.pop(0)

    monkeypatch.setattr(thermal, "install_max_lifecycle_hooks", lambda: fake_cleanup)
    monkeypatch.setattr(thermal, "restore_thermal_profile_verified", lambda **_k: fake_cleanup())
    monkeypatch.setattr(thermal.SmartFanController, "_RESTORE_RETRY_BACKOFF_S", (0.03, 0.03, 0.03))
    monkeypatch.setattr(
        thermal,
        "set_fan_rpm",
        lambda rpm: {
            "ok": False,
            "rpm": rpm,
            "hw_mutated": True,
            "restore_verified": False,
            "message": "manual write unverified and rollback failed",
        },
    )

    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    try:
        ctrl.begin_request("r1")
        assert ctrl.wait_for_ramp(5.0) is False
        assert ctrl.status()["current_level"] == 0
        assert ctrl.status()["active"] is False

        ctrl.end_request("r1", wait_for_restore=True)
        assert _wait_until(lambda: len(restore_attempts) >= 2)
        assert _wait_until(lambda: ctrl.status()["restore_verified"] is True)
        assert ctrl.status()["current_level"] == 0
    finally:
        ctrl._shutdown = True


def test_smart_fan_transient_step_failure_recovers_after_backoff(monkeypatch):
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"})
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVE_TEMP_POLL_S", 0.02)
    monkeypatch.setattr(thermal.SmartFanController, "_STEP_RETRY_BACKOFF_S", (0.05, 0.05))

    attempts = [0]

    def flaky_set_rpm(rpm):
        attempts[0] += 1
        if attempts[0] <= 2:
            return {"ok": False, "rpm": rpm, "hw_mutated": False, "restore_verified": True, "message": "busy"}
        return {"ok": True, "rpm": rpm, "hw_mutated": True}

    monkeypatch.setattr(thermal, "set_fan_rpm", flaky_set_rpm)
    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    try:
        ctrl.begin_request("transient")
        assert ctrl.wait_for_ramp(5.0) is False
        assert attempts[0] == 2
        # After backoff elapses, worker retries and succeeds at level 1.
        assert _wait_until(lambda: ctrl.status()["current_level"] == 1 and ctrl.status()["active"] is True)
        assert attempts[0] == 3
        ctrl.end_request("transient", wait_for_restore=True)
    finally:
        ctrl._shutdown = True


def test_smart_fan_detach_drains_in_flight_step_and_restore_before_max_mode(monkeypatch):
    """Cross-thread serialization: detach() waits for in-flight set_fan_rpm() and
    _do_restore() to finish and fences stale updates via _detach_epoch so switching
    from Smart to Max mode can never be overwritten back to 4000 RPM or auto."""
    # 1) In-flight set_fan_rpm(4000) vs detach() -> Max
    hw_state = ["auto"]
    entered = _threading.Event()
    release = _threading.Event()

    _patch_smart_fan_hardware(monkeypatch, [])
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"})

    def slow_rpm(rpm):
        entered.set()
        assert release.wait(timeout=5.0)
        hw_state[0] = f"manual:{rpm}"
        return {"ok": True, "rpm": rpm, "hw_mutated": True}

    monkeypatch.setattr(thermal, "set_fan_rpm", slow_rpm)

    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    try:
        ctrl.begin_request("r1")
        assert entered.wait(timeout=5.0)

        detach_done = _threading.Event()

        def switch_to_max():
            assert ctrl.detach(wait_s=5.0) is True
            hw_state[0] = "max"
            detach_done.set()

        switcher = _threading.Thread(target=switch_to_max)
        switcher.start()
        _time.sleep(0.05)
        # detach() MUST still be waiting while slow_rpm is in flight!
        assert not detach_done.is_set()
        release.set()
        switcher.join(timeout=5.0)
        assert detach_done.is_set()
        assert hw_state[0] == "max"
        status = ctrl.status()
        assert status["current_level"] == 0
        assert status["active"] is False
        assert status["commanded_max"] is False
    finally:
        ctrl._shutdown = True

    # 2) In-flight _do_restore() vs detach() -> Max (must drain, must NOT clear Max marker
    #    and must NOT re-arm _restore_unverified retries after detach)
    restore_entered = _threading.Event()
    restore_release = _threading.Event()
    marker_clears: list[str] = []

    monkeypatch.setattr(thermal, "_clear_max_marker", lambda: marker_clears.append("cleared"))

    def slow_failed_restore(**_kw):
        restore_entered.set()
        assert restore_release.wait(timeout=5.0)
        hw_state[0] = "auto"
        return {"ok": False, "message": "failed restore during mode switch"}

    monkeypatch.setattr(thermal, "restore_thermal_profile_verified", slow_failed_restore)
    monkeypatch.setattr(thermal.SmartFanController, "_RESTORE_RETRY_BACKOFF_S", (0.02, 0.02))

    ctrl2 = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    try:
        with ctrl2._cond:
            ctrl2._commanded_max = True
            ctrl2._current_level = 3
            ctrl2._target_verified = True
            ctrl2._idle_since = _time.monotonic() - 1.0
            ctrl2._release_now = True
            ctrl2._ensure_worker_locked()
            ctrl2._cond.notify_all()
        assert restore_entered.wait(timeout=5.0)

        detach2_done = _threading.Event()

        def switch_to_max_2():
            assert ctrl2.detach(wait_s=5.0) is True
            hw_state[0] = "max"
            detach2_done.set()

        t2 = _threading.Thread(target=switch_to_max_2)
        t2.start()
        _time.sleep(0.05)
        assert not detach2_done.is_set()
        restore_release.set()
        t2.join(timeout=5.0)
        assert detach2_done.is_set()
        _time.sleep(0.08)  # would trigger retry if _restore_unverified leaked past detach!
        assert hw_state[0] == "max"
        assert marker_clears == []
        assert ctrl2.status()["restore_verified"] is True
        assert ctrl2.status()["active"] is False
    finally:
        ctrl2._shutdown = True


def test_smart_fan_nested_step_to_ramp_preserves_hw_op_depth(monkeypatch):
    """Nested _do_step_active -> _do_ramp must use a depth counter so _hw_op_in_flight
    stays True until the outer _do_step_active finishes."""
    _patch_smart_fan_hardware(monkeypatch, [])
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"})
    monkeypatch.setattr(
        thermal,
        "set_fan_rpm",
        lambda rpm: {"ok": False, "unsupported_controller": True, "rpm": rpm},
    )

    depths_seen: list[int] = []
    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    monkeypatch.setattr(ctrl, "_ensure_worker_locked", lambda: None)

    def observe_profile(profile):
        with ctrl._lock:
            depths_seen.append(ctrl._hw_op_depth)
        return {"ok": True, "profile": profile}

    monkeypatch.setattr(thermal, "set_thermal_profile", observe_profile)
    orig_ramp = ctrl._do_ramp

    def wrapped_ramp(*args, **kwargs):
        orig_ramp(*args, **kwargs)
        with ctrl._lock:
            depths_seen.append(ctrl._hw_op_depth)

    monkeypatch.setattr(ctrl, "_do_ramp", wrapped_ramp)
    ctrl.begin_request("nested")
    ctrl._do_step_active()
    # Inside _do_ramp depth == 2; right after _do_ramp returns depth == 1 (still inside _do_step_active);
    # after _do_step_active finishes depth == 0.
    assert depths_seen == [2, 1]
    assert ctrl._hw_op_depth == 0
    assert ctrl._hw_op_in_flight is False
    assert ctrl.status()["active"] is True
    assert ctrl.status()["current_level"] == 3
    ctrl._shutdown = True


def test_smart_fan_status_active_reflects_verified_boost_only(monkeypatch):
    """status()['active'] strictly means verified active fan boost (level > 0),
    never True when idle or during a cool level-0 turn."""
    calls: list[object] = []
    _patch_smart_fan_hardware(monkeypatch, calls)
    current_temp = [60.0]
    monkeypatch.setattr(thermal, "soc_temperature_c", lambda: {"ok": True, "celsius": current_temp[0], "sensor": "TCMb"})
    monkeypatch.setattr(thermal, "set_fan_rpm", lambda rpm: calls.append(("rpm", rpm)) or {"ok": True, "rpm": rpm, "hw_mutated": True})
    monkeypatch.setattr(thermal.SmartFanController, "_ACTIVE_TEMP_POLL_S", 0.02)

    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    try:
        assert ctrl.status()["active"] is False
        assert ctrl.status()["active_count"] == 0

        # Cool turn: lease is active_count=1, but fans stayed on Apple auto -> active=False.
        ctrl.begin_request("cool")
        assert ctrl.wait_for_step(5.0) == 0
        s = ctrl.status()
        assert s["active_count"] == 1
        assert s["current_level"] == 0
        assert s["active"] is False

        # Warm to level 1 -> verified active boost.
        current_temp[0] = 74.0
        assert _wait_until(lambda: ctrl.status()["current_level"] == 1)
        s = ctrl.status()
        assert s["active"] is True
        assert s["active_count"] == 1
        assert s["commanded_max"] is False

        # Heat to level 3 -> verified max boost.
        current_temp[0] = 94.0
        assert _wait_until(lambda: ctrl.status()["current_level"] == 3 and ctrl.status()["commanded_max"] is True)
        assert ctrl.status()["active"] is True

        # End request -> restored to auto -> active=False.
        end_status = ctrl.end_request("cool", wait_for_restore=True)
        assert end_status["active"] is False
        assert end_status["active_count"] == 0
        assert end_status["current_level"] == 0
    finally:
        ctrl._shutdown = True


# -- ThermalForge v0.2+ daemon socket (/var/run/thermalforge.sock) & non-sudo CLI (#587) --


def _start_unix_socket_server(socket_path: str, handler):
    """Start a single-use mocked AF_UNIX server thread in a temp directory."""
    import socket as _socket

    server = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    server.bind(socket_path)
    server.listen(4)
    server.settimeout(5.0)
    ready = _threading.Event()
    errors: list[BaseException] = []

    def _serve():
        ready.set()
        try:
            conn, _ = server.accept()
            with conn:
                conn.settimeout(5.0)
                handler(conn)
        except BaseException as exc:  # pragma: no cover - surfaced by test assertion
            errors.append(exc)
        finally:
            server.close()

    thread = _threading.Thread(target=_serve, daemon=True)
    thread.start()
    assert ready.wait(timeout=2.0)
    return thread, errors


def _read_framed_json(conn) -> dict:
    import json as _json
    import struct as _struct

    header = thermal._recv_exact(conn, 4)
    assert header is not None and len(header) == 4
    length = _struct.unpack(">I", header)[0]
    body = thermal._recv_exact(conn, length)
    assert body is not None
    return _json.loads(body.decode("utf-8"))


def _write_framed_json(conn, payload: dict, *, chunk_size: int | None = None) -> None:
    import json as _json
    import struct as _struct

    body = _json.dumps(payload).encode("utf-8")
    frame = _struct.pack(">I", len(body)) + body
    if chunk_size is None:
        conn.sendall(frame)
        return
    for offset in range(0, len(frame), chunk_size):
        conn.sendall(frame[offset : offset + chunk_size])


def test_thermalforge_daemon_socket_defaults_to_var_run_with_tmp_legacy():
    """Module-level defaults point at v0.2+ `/var/run/thermalforge.sock` while
    retaining v0.1 `/tmp/thermalforge.sock` as the legacy fallback."""
    assert _DEFAULT_DAEMON_SOCKET == "/var/run/thermalforge.sock"
    assert _DEFAULT_LEGACY_DAEMON_SOCKET == "/tmp/thermalforge.sock"


@pytest.fixture()
def _short_sock_dir():
    """Short directory under /tmp so AF_UNIX paths stay well under macOS's 104-byte limit."""
    import shutil as _shutil
    import tempfile as _tempfile
    from pathlib import Path as _Path

    d = _tempfile.mkdtemp(prefix="tf-", dir="/tmp")
    try:
        yield _Path(d)
    finally:
        _shutil.rmtree(d, ignore_errors=True)


def test_daemon_socket_send_v2_framed_protocol_commands(monkeypatch, _short_sock_dir):
    """ThermalForge v0.2+ `/var/run/thermalforge.sock` uses 4-byte big-endian
    length-prefixed JSON frames with `v=1` and `oneshot=True` on hold verbs."""
    monkeypatch.setattr(thermal, "_daemon_socket_send", _REAL_DAEMON_SOCKET_SEND)
    sock_path = str(_short_sock_dir / "v2.sock")
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", sock_path)
    monkeypatch.setattr(
        thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", str(_short_sock_dir / "no.sock")
    )

    cases = [
        ("auto", {"v": 1, "verb": "auto", "oneshot": False}, {"v": 1, "ok": True}, True, "ok"),
        ("max", {"v": 1, "verb": "max", "oneshot": True}, {"v": 1, "ok": True}, True, "ok"),
        (
            "set 2600",
            {"v": 1, "verb": "set", "rpm": 2600, "oneshot": True},
            {"v": 1, "ok": True, "appliedRPM": 2600},
            True,
            "ok",
        ),
        (
            "status",
            {"v": 1, "verb": "status", "oneshot": False},
            {"v": 1, "ok": True, "statusJSON": '{"fans":[]}'},
            True,
            '{"fans":[]}',
        ),
        (
            "set 3000",
            {"v": 1, "verb": "set", "rpm": 3000, "oneshot": True},
            {"v": 1, "ok": False, "error": "rateLimited", "message": "too many fan commands"},
            False,
            "error: too many fan commands",
        ),
    ]

    for cmd, expected_req, reply, expected_ok, expected_resp in cases:
        if (_short_sock_dir / "v2.sock").exists():
            (_short_sock_dir / "v2.sock").unlink()
        seen: list[dict] = []

        def _handler(conn, *, _reply=reply, _seen=seen):
            _seen.append(_read_framed_json(conn))
            # Send in small chunks to exercise partial-read reassembly too.
            _write_framed_json(conn, _reply, chunk_size=3)

        thread, errors = _start_unix_socket_server(sock_path, _handler)
        result = thermal._daemon_socket_send(cmd, timeout_s=3.0)
        thread.join(timeout=3.0)

        assert not errors, errors
        assert seen == [expected_req]
        assert result is not None
        assert result["ok"] is expected_ok
        assert result["response"] == expected_resp
        assert result["protocol"] == "framed_v1"
        assert result["socket_path"] == sock_path
        assert result["command"] == ["<thermalforge-daemon-socket>", cmd]


def test_daemon_socket_send_rejects_oversized_v2_frame_header(monkeypatch, _short_sock_dir):
    """A hostile/corrupt frame length over 64 KiB is rejected at the header."""
    import struct as _struct

    monkeypatch.setattr(thermal, "_daemon_socket_send", _REAL_DAEMON_SOCKET_SEND)
    sock_path = str(_short_sock_dir / "big.sock")
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", sock_path)
    monkeypatch.setattr(
        thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", str(_short_sock_dir / "no.sock")
    )

    def _handler(conn):
        _read_framed_json(conn)
        # Non-ASCII first byte (0x01) + > 64 KiB declared length.
        conn.sendall(_struct.pack(">I", 0x01000001))

    thread, errors = _start_unix_socket_server(sock_path, _handler)
    result = thermal._daemon_socket_send("auto", timeout_s=2.0)
    thread.join(timeout=3.0)
    assert not errors, errors
    assert result is None


def test_daemon_socket_send_falls_back_to_v1_legacy_socket(monkeypatch, _short_sock_dir):
    """When `/var/run/thermalforge.sock` is absent, v0.1 `/tmp/thermalforge.sock`
    newline-delimited commands still work for `auto` and `set`, while `max` is
    not sent to the legacy socket (where it would expire on the 15s watchdog)."""
    monkeypatch.setattr(thermal, "_daemon_socket_send", _REAL_DAEMON_SOCKET_SEND)
    legacy_path = str(_short_sock_dir / "v1.sock")
    monkeypatch.setattr(
        thermal, "THERMALFORGE_DAEMON_SOCKET", str(_short_sock_dir / "no-v2.sock")
    )
    monkeypatch.setattr(thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", legacy_path)

    received: list[str] = []

    def _handler(conn):
        received.append(conn.recv(1024).decode("utf-8"))
        conn.sendall(b"ok\n")

    thread, errors = _start_unix_socket_server(legacy_path, _handler)
    res = thermal._daemon_socket_send("auto", timeout_s=3.0)
    thread.join(timeout=3.0)

    assert not errors, errors
    assert received == ["auto\n"]
    assert res is not None
    assert res["ok"] is True
    assert res["response"] == "ok"
    assert res["protocol"] == "legacy"
    assert res["socket_path"] == legacy_path

    # Plain "max" must not hit legacy v0.1 socket (would revert in 15s).
    assert thermal._daemon_socket_send("max", timeout_s=1.0) is None


def test_thermalforge_v2_daemon_prefers_non_sudo_cli_candidates(monkeypatch, tmp_path):
    """With the v0.2+ `/var/run/thermalforge.sock` present (or a v0.1.5+ binary
    with legacy daemon socket), CLI fallback candidates prefer plain
    daemon-routed `thermalforge max/auto/set` without `sudo -n` first."""
    v2_sock = tmp_path / "thermalforge-v2.sock"
    v2_sock.write_text("")
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", str(v2_sock))

    tool = {"kind": "thermalforge", "path": "/opt/homebrew/bin/thermalforge"}
    assert thermal._profile_command_candidates(tool, "max") == [
        ["sudo", "-n", "/opt/homebrew/bin/thermalforge", "max"],
        ["/opt/homebrew/bin/thermalforge", "max"],
    ]
    assert thermal._profile_command_candidates(tool, "performance") == [
        ["sudo", "-n", "/opt/homebrew/bin/thermalforge", "max"],
        ["/opt/homebrew/bin/thermalforge", "max"],
    ]
    assert thermal._profile_command_candidates(tool, "silent") == [
        ["sudo", "-n", "/opt/homebrew/bin/thermalforge", "auto"],
        ["/opt/homebrew/bin/thermalforge", "auto"],
    ]

    # set_fan_rpm dry_run also selects sudo -n `set <rpm>` first (matches V3 parity).
    monkeypatch.setattr(
        thermal,
        "detect_thermal_control",
        lambda: {"available": True, "selected": tool, "instructions": ""},
    )
    dry = thermal.set_fan_rpm(2800, dry_run=True)
    assert dry["ok"] is True
    assert dry["command"] == ["sudo", "-n", "/opt/homebrew/bin/thermalforge", "set", "2800"]

    # Legacy socket + v0.1.5+ CLI also tries sudo -n first, falling back to non-sudo.
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", str(tmp_path / "none.sock"))
    v1_sock = tmp_path / "thermalforge-v1.sock"
    v1_sock.write_text("")
    monkeypatch.setattr(thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", str(v1_sock))

    tool_v015 = {
        "kind": "thermalforge",
        "path": "/usr/local/bin/thermalforge",
        "version": {"ok": True, "stdout": "0.1.5"},
    }
    assert thermal._profile_command_candidates(tool_v015, "silent") == [
        ["sudo", "-n", "/usr/local/bin/thermalforge", "auto"],
        ["/usr/local/bin/thermalforge", "auto"],
    ]
    tool_v014 = {
        "kind": "thermalforge",
        "path": "/usr/local/bin/thermalforge",
        "version": {"ok": True, "stdout": "0.1.4"},
    }
    assert thermal._profile_command_candidates(tool_v014, "silent")[0] == [
        "sudo",
        "-n",
        "/usr/local/bin/thermalforge",
        "auto",
    ]


def test_set_thermal_profile_max_uses_v2_daemon_socket_without_sudo(monkeypatch):
    """When the v0.2+ framed daemon socket handles `max`, `set_thermal_profile`
    succeeds directly over the socket without spawning `sudo` or CLI."""
    monkeypatch.setattr(thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION)

    sent: list[str] = []

    def fake_socket(command, *, timeout_s=3.0):
        sent.append(command)
        return {
            "ok": True,
            "response": "ok",
            "command": ["<thermalforge-daemon-socket>", command],
            "protocol": "framed_v1",
        }

    monkeypatch.setattr(thermal, "_daemon_socket_send", fake_socket)

    def no_cli(command, *, timeout_s=None, cwd=None):
        raise AssertionError(f"CLI should not run when v0.2 socket handles max: {command}")

    monkeypatch.setattr(thermal, "_run_probe", no_cli)

    result = thermal.set_thermal_profile("performance")
    assert result["ok"] is True
    assert sent == ["max"]
    assert result["command"] == ["<thermalforge-daemon-socket>", "max"]


def test_smart_fan_detach_timeout_returns_false_and_fences_stale_writes(monkeypatch):
    """detach(timeout_s=...) MUST return False when an in-flight hardware write
    has not drained before timeout, True once drained, and fence all subsequent
    retries or fallback auto-restores after _detach_epoch increments."""
    entered = _threading.Event()
    release = _threading.Event()
    rpm_calls: list[int] = []
    restore_calls: list[str] = []

    _patch_smart_fan_hardware(monkeypatch, [])
    monkeypatch.setattr(
        thermal,
        "soc_temperature_c",
        lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"},
    )
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_kw: restore_calls.append("restore") or {"ok": True},
    )

    def wedged_set_rpm(rpm):
        rpm_calls.append(rpm)
        entered.set()
        assert release.wait(timeout=5.0)
        # Return failure so an unfenced worker would attempt retry #2!
        return {"ok": False, "rpm": rpm, "hw_mutated": True, "restore_verified": False}

    monkeypatch.setattr(thermal, "set_fan_rpm", wedged_set_rpm)

    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    try:
        ctrl.begin_request("r1")
        assert entered.wait(timeout=5.0)

        # Short timeout while wedged_set_rpm is still in flight MUST return False!
        assert ctrl.detach(timeout_s=0.05) is False

        # Release the in-flight write: worker must NOT retry and must NOT restore.
        release.set()
        assert ctrl.detach(timeout_s=2.0) is True
        _time.sleep(0.05)
        assert len(rpm_calls) == 1
        assert restore_calls == []
        status = ctrl.status()
        assert status["active"] is False
        assert status["commanded_max"] is False
        assert status["current_level"] == 0
    finally:
        release.set()
        ctrl._shutdown = True


def test_smart_fan_detach_fences_in_flight_set_fan_rpm_cli_retry_and_fallback_restore(
    monkeypatch,
):
    """If detach() fires while real set_fan_rpm() is waiting on socket RPM
    verification, neither CLI fallback retries nor the automatic rollback to
    Apple auto may fire after _detach_epoch increments."""
    monkeypatch.setattr(
        thermal, "detect_thermal_control", lambda: _FAKE_THERMALFORGE_DETECTION
    )
    monkeypatch.setattr(thermal, "check_and_recover_stale_max", lambda: None)
    monkeypatch.setattr(
        thermal, "install_max_lifecycle_hooks", lambda: (lambda: {"ok": True})
    )
    monkeypatch.setattr(
        thermal,
        "soc_temperature_c",
        lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"},
    )

    entered_verify = _threading.Event()
    release_verify = _threading.Event()
    cli_calls: list[list[str]] = []
    rollback_calls: list[str] = []

    def fake_socket(cmd, *, timeout_s=3.0):
        return {
            "ok": True,
            "response": "ok",
            "command": ["<thermalforge-daemon-socket>", cmd],
            "protocol": "framed_v1",
        }

    def slow_verify_target(target_rpm, *, timeout_s=0.6, poll_interval_s=0.15):
        entered_verify.set()
        release_verify.wait(timeout=5.0)
        return False

    monkeypatch.setattr(thermal, "_daemon_socket_send", fake_socket)
    monkeypatch.setattr(thermal, "wait_for_rpm_target", slow_verify_target)
    monkeypatch.setattr(
        thermal,
        "fan_summary",
        lambda: {
            "ok": True,
            "fans": [{"mode": "auto", "target_rpm": 1200, "raw": {"min_rpm": 1200, "max_rpm": 6000}}],
        },
    )
    monkeypatch.setattr(
        thermal,
        "_run_probe",
        lambda cmd, **_kw: cli_calls.append(list(cmd)) or {"ok": False, "stderr": "blocked"},
    )
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_kw: rollback_calls.append("auto") or {"ok": True},
    )

    ctrl = thermal.SmartFanController(restore_delay_s=0, desktop=False, quiet_start_s=0)
    try:
        ctrl.begin_request("r-fence")
        assert entered_verify.wait(timeout=5.0)
        # Timed out while verify callback is still blocked -> False
        assert ctrl.detach(timeout_s=0.05) is False
        release_verify.set()
        assert ctrl.detach(timeout_s=2.0) is True
        _time.sleep(0.05)
        # Zero CLI retries and zero fallback auto restores after detach!
        assert cli_calls == []
        assert rollback_calls == []
    finally:
        release_verify.set()
        ctrl._shutdown = True


def test_socket_only_v2_daemon_supports_detection_status_and_max_control_without_cli(
    monkeypatch, _short_sock_dir
):
    """When no thermalforge/tgpro CLI binary is present on PATH or ~/.mtplx/bin,
    a live verified v0.2 framed daemon socket still enables detect_thermal_control,
    thermal_status / fan_summary (max --status), set_thermal_profile (max & auto),
    and set_fan_rpm — matching Swift FanControlInstaller's max-hold contract."""
    import json as _json
    import socket as _socket

    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: None)
    monkeypatch.setattr(thermal.shutil, "which", lambda _name: None)
    monkeypatch.setattr(thermal, "_daemon_socket_send", _REAL_DAEMON_SOCKET_SEND)
    monkeypatch.setattr(
        thermal,
        "_run_probe",
        lambda cmd, **_kw: (_ for _ in ()).throw(
            AssertionError(f"CLI subprocess must not run in socket-only mode: {cmd}")
        ),
    )

    sock_path = str(_short_sock_dir / "v2.sock")
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", sock_path)
    monkeypatch.setattr(
        thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", str(_short_sock_dir / "no-v1.sock")
    )

    fan_state = {"mode": "auto", "target_rpm": 1800, "actual_rpm": 1800}
    seen_verbs: list[str] = []
    stop_event = _threading.Event()
    server = _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM)
    server.bind(sock_path)
    server.listen(16)
    server.settimeout(0.05)

    def _serve():
        while not stop_event.is_set():
            try:
                conn, _ = server.accept()
            except _socket.timeout:
                continue
            except OSError:
                break
            with conn:
                req = _read_framed_json(conn)
                verb = req["verb"]
                seen_verbs.append(verb)
                if verb == "version":
                    _write_framed_json(conn, {"v": 1, "ok": True, "version": "0.2.1"})
                elif verb == "status":
                    payload_json = _json.dumps(
                        {
                            "fans": [
                                {
                                    "index": 0,
                                    "mode": fan_state["mode"],
                                    "actual_rpm": fan_state["actual_rpm"],
                                    "target_rpm": fan_state["target_rpm"],
                                    "min_rpm": 1500,
                                    "max_rpm": 6000,
                                }
                            ],
                            "temperatures": {"TC0P": 62.5},
                        }
                    )
                    _write_framed_json(
                        conn, {"v": 1, "ok": True, "statusJSON": payload_json}
                    )
                elif verb == "max":
                    assert req["oneshot"] is True
                    fan_state.update({"mode": "max", "target_rpm": 6000, "actual_rpm": 5900})
                    _write_framed_json(conn, {"v": 1, "ok": True})
                elif verb == "set":
                    assert req["oneshot"] is True
                    rpm = int(req["rpm"])
                    fan_state.update({"mode": "manual", "target_rpm": rpm, "actual_rpm": rpm})
                    _write_framed_json(conn, {"v": 1, "ok": True, "appliedRPM": rpm})
                elif verb == "auto":
                    fan_state.update({"mode": "auto", "target_rpm": 1800, "actual_rpm": 1800})
                    _write_framed_json(conn, {"v": 1, "ok": True})

    srv_thread = _threading.Thread(target=_serve, daemon=True)
    srv_thread.start()
    try:
        # 1) Detection finds live verified v0.2 daemon socket without any CLI binary.
        detected = thermal.detect_thermal_control()
        assert detected["available"] is True
        assert detected["selected"]["kind"] == "thermalforge"
        assert detected["selected"]["path"] is None
        assert detected["selected"]["transport"] == "daemon_socket"
        assert detected["selected"]["supports_max_hold"] is True

        # 2) max --status / thermal_status() + fan_summary() succeed via socket.
        st = thermal.thermal_status()
        assert st["ok"] is True
        assert st["detection"]["available"] is True
        summary = thermal.fan_summary()
        assert summary["ok"] is True
        assert summary["fans"][0]["mode"] == "auto"

        # 3) Even if detect_thermal_control had cached unavailable earlier,
        #    set_thermal_profile("performance") does NOT bail before trying v0.2 socket.
        monkeypatch.setattr(
            thermal,
            "detect_thermal_control",
            lambda: {
                "available": False,
                "selected": None,
                "tools": [],
                "instructions": thermal.INSTALL_INSTRUCTIONS["none"],
            },
        )
        res_max = thermal.set_thermal_profile("performance")
        assert res_max["ok"] is True
        assert res_max["command"] == ["<thermalforge-daemon-socket>", "max"]
        assert thermal.fan_summary()["fans"][0]["mode"] == "max"

        # 4) Intermediate RPM set + restore to auto work socket-only too.
        res_rpm = thermal.set_fan_rpm(3600, verify_timeout_s=0.5, verify_poll_interval_s=0.05)
        assert res_rpm["ok"] is True
        assert res_rpm["command"] == ["<thermalforge-daemon-socket>", "set 3600"]

        res_auto = thermal.set_thermal_profile("silent")
        assert res_auto["ok"] is True
        assert res_auto["command"] == ["<thermalforge-daemon-socket>", "auto"]
        assert res_auto["attempts"][0]["verified"] is True

        # 5) Root ownership gate matches Swift FanControlInstaller: non-root socket
        #    is rejected when _REQUIRE_ROOT_DAEMON_SOCKET=True.
        monkeypatch.setattr(thermal, "_REQUIRE_ROOT_DAEMON_SOCKET", True)
        assert thermal._detect_v2_daemon_socket() is None
        assert thermal.set_thermal_profile("performance")["ok"] is False
    finally:
        stop_event.set()
        srv_thread.join(timeout=2.0)
        server.close()
        clear = getattr(thermal.detect_thermal_control, "cache_clear", None)
        if callable(clear):
            clear()


def test_socket_only_rejects_regular_file_symlink_and_legacy_v1_for_max_hold(
    monkeypatch, _short_sock_dir
):
    """Matches Swift FanControlInstaller: symlinks, regular files, and legacy
    v0.1 sockets without a CLI binary must NOT count as usable max-hold support."""
    thermal.detect_thermal_control.cache_clear()
    monkeypatch.setattr(thermal, "_find_thermalforge", lambda: None)
    monkeypatch.setattr(thermal.shutil, "which", lambda _name: None)
    monkeypatch.setattr(thermal, "_daemon_socket_send", _REAL_DAEMON_SOCKET_SEND)

    # Regular file at v2 socket path -> rejected.
    reg_file = _short_sock_dir / "reg.sock"
    reg_file.write_text("not a socket")
    monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", str(reg_file))
    monkeypatch.setattr(
        thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", str(_short_sock_dir / "no-v1.sock")
    )
    assert thermal.detect_thermal_control()["available"] is False
    thermal.detect_thermal_control.cache_clear()

    # Symlink to a real v2 socket -> rejected by lstat (non-symlink requirement).
    real_sock = str(_short_sock_dir / "real.sock")
    link_sock = _short_sock_dir / "link.sock"
    link_sock.symlink_to(real_sock)
    thread, errors = _start_unix_socket_server(
        real_sock,
        lambda conn: (_read_framed_json(conn), _write_framed_json(conn, {"v": 1, "ok": True, "version": "0.2.1"})),
    )
    try:
        monkeypatch.setattr(thermal, "THERMALFORGE_DAEMON_SOCKET", str(link_sock))
        assert thermal._is_v2_socket_inode_valid(str(link_sock)) is False
        assert thermal.detect_thermal_control()["available"] is False
    finally:
        # Connect once so the single-accept test server exits cleanly.
        import socket as _socket

        with _socket.socket(_socket.AF_UNIX, _socket.SOCK_STREAM) as c:
            c.connect(real_sock)
            _write_framed_json(c, {"v": 1, "verb": "version", "oneshot": False})
            _read_framed_json(c)
        thread.join(timeout=2.0)
        assert not errors
        thermal.detect_thermal_control.cache_clear()

    # Legacy v0.1 socket alone (no CLI, no v0.2 socket) -> NOT valid for max hold.
    v1_path = str(_short_sock_dir / "v1.sock")
    monkeypatch.setattr(
        thermal, "THERMALFORGE_DAEMON_SOCKET", str(_short_sock_dir / "absent-v2.sock")
    )
    monkeypatch.setattr(thermal, "THERMALFORGE_LEGACY_DAEMON_SOCKET", v1_path)
    t1, errs1 = _start_unix_socket_server(
        v1_path, lambda conn: (conn.recv(1024), conn.sendall(b"0.1.4\n"))
    )
    # Wait until the server is bound, then verify max-hold detection refuses v0.1.
    assert thermal._detect_v2_daemon_socket(timeout_s=1.0) is None
    t1.join(timeout=2.0)
    assert not errs1
    thermal.detect_thermal_control.cache_clear()


def test_smart_fan_failed_detach_retains_hw_dirty_and_auto_cleanup_ownership(
    monkeypatch,
):
    """When detach() times out (returns False) with set_fan_rpm(2695) still in
    flight, SmartFanController must NOT clear _hw_dirty or _cleanup. Once the
    in-flight write exits, verified Auto recovery MUST run so hardware is never
    left stuck at 2,695 RPM while Smart reports level 0 and clean."""
    entered = _threading.Event()
    release = _threading.Event()
    auto_restored = _threading.Event()
    hw_state = {"mode": "auto", "rpm": 1200}
    cleanup_calls: list[str] = []

    monkeypatch.setattr(thermal, "check_and_recover_stale_max", lambda: None)
    monkeypatch.setattr(
        thermal,
        "soc_temperature_c",
        lambda: {"ok": True, "celsius": 76.0, "sensor": "TCMb"},
    )
    monkeypatch.setattr(
        thermal,
        "fan_summary",
        lambda: {
            "ok": True,
            "fans": [
                {
                    "mode": hw_state["mode"],
                    "target_rpm": hw_state["rpm"],
                    "raw": {"min_rpm": 1200, "max_rpm": 5600},
                }
            ],
        },
    )

    def fake_cleanup():
        cleanup_calls.append("verified_auto")
        hw_state["mode"] = "auto"
        hw_state["rpm"] = 1200
        auto_restored.set()
        return {"ok": True, "profile": "silent"}

    monkeypatch.setattr(
        thermal, "install_max_lifecycle_hooks", lambda: fake_cleanup
    )
    monkeypatch.setattr(
        thermal,
        "restore_thermal_profile_verified",
        lambda **_kw: fake_cleanup(),
    )

    def slow_set_rpm(rpm):
        # Hardware actually transitions to manual RPM while detach() times out.
        hw_state["mode"] = "manual"
        hw_state["rpm"] = 2695
        entered.set()
        assert release.wait(timeout=5.0)
        return {"ok": True, "rpm": 2695}

    monkeypatch.setattr(thermal, "set_fan_rpm", slow_set_rpm)

    ctrl = thermal.SmartFanController(restore_delay_s=0.0, desktop=False, quiet_start_s=0)
    try:
        ctrl.begin_request("r-race")
        assert entered.wait(timeout=5.0)

        # Max handoff attempt times out while manual 2,695 RPM write is in flight.
        assert ctrl.detach(timeout_s=0.05) is False
        # Cleanup ownership and dirty flag MUST remain armed!
        assert ctrl._hw_dirty is True
        assert ctrl._cleanup is fake_cleanup
        assert hw_state == {"mode": "manual", "rpm": 2695}

        # Once the in-flight write finishes, Smart MUST recover hardware to Auto.
        release.set()
        assert auto_restored.wait(timeout=5.0), (
            "Smart failed to restore fans to Auto after timed-out detach()"
        )
        ctrl.end_request("r-race", wait_for_restore=True)
        assert cleanup_calls == ["verified_auto"]
        assert hw_state == {"mode": "auto", "rpm": 1200}
        assert ctrl._hw_dirty is False
        assert ctrl._cleanup is None
    finally:
        release.set()
        ctrl._shutdown = True
        with ctrl._cond:
            ctrl._cond.notify_all()

