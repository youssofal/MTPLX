"""Smoke tests for the quickstart onboarding flow.

Verifies state persistence, fallback labels, and the screen helpers don't
raise. The interactive ``run_onboarding_screens`` is exercised with a stubbed
``input`` so the test runs non-interactively.
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import pytest

from mtplx import default_models as default_models_module
from mtplx.default_models import QWEN38_FP16_SUFFIX, QWEN38_OPTIMIZED_SPEED_MODEL_ENV
from mtplx.profiles import (
    DEFAULT_FP16_HF_MODEL_ID,
    QWEN38_OPTIMIZED_SPEED_FP16_HF_MODEL_ID,
)
from mtplx.ui import onboarding

QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID = "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
QWEN4_35B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID = (
    "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed-FP16"
)


@pytest.fixture(autouse=True)
def _no_installed_qwen38(monkeypatch):
    # Pin the public policy: a complete local Qwen 3.8 build on this Mac is
    # legitimately preferred ("installed locally"); switch it off here so the
    # screens resolve the published repos unless a test installs its own.
    monkeypatch.setenv(QWEN38_OPTIMIZED_SPEED_MODEL_ENV, "off")
    monkeypatch.setattr(default_models_module, "_QWEN38_OPTIMIZED_SPEED_FP16_LOCAL_CANDIDATES", ())


def _select_rows(monkeypatch, *titles: str) -> None:
    """Answer the numbered model screen by row title, not by position.

    The row list depends on the machine (installed models, chip tier, memory
    tier, the Qwen 3.8 line-up), so tests name what a user would read on
    screen; free-text prompts (repo ids, paths) still come from ``input``.
    """

    wanted = list(titles)
    panels: list[list[tuple[str, str, str]]] = []
    real_panel = onboarding._step_panel

    def fake_panel(*, step, total, title, options):
        panels.append(list(options))
        return real_panel(step=step, total=total, title=title, options=options)

    def fake_choice(prompt, choices, default=None):
        if not wanted:
            raise AssertionError(f"unexpected numbered prompt {prompt!r} with choices {choices}")
        want = wanted.pop(0)
        options = panels[-1] if panels else []
        for number, title, _detail in options:
            if title.startswith(want) or want in title:
                return number
        raise AssertionError(f"row {want!r} not offered; rows: {[o[1] for o in options]}")

    monkeypatch.setattr(onboarding, "_step_panel", fake_panel)
    monkeypatch.setattr(onboarding, "_prompt_choice", fake_choice)


def test_state_load_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "missing.json"))
    assert onboarding.load_state() is None


def test_state_round_trip(tmp_path, monkeypatch):
    state_file = tmp_path / "quickstart.json"
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(state_file))

    onboarding.save_state(
        {
            "model": "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed",
            "profile": "performance-cold",
            "max": True,
            "target": "openwebui",
        }
    )
    loaded = onboarding.load_state()
    assert loaded is not None
    assert loaded["model"] == "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed"
    assert loaded["profile"] == "performance-cold"
    assert loaded["max"] is True
    assert loaded["target"] == "openwebui"
    assert "saved_at" in loaded
    # File on disk is valid JSON.
    with state_file.open("r", encoding="utf-8") as handle:
        json.load(handle)


def _pin_modern_64gib(monkeypatch):
    monkeypatch.setattr(
        default_models_module,
        "detect_apple_silicon",
        lambda: {
            "apple_silicon_generation": "m5",
            "chip": "Apple M5 Max",
            "memory_gib": 64.0,
        },
    )


def test_normalize_state_states_a_moved_default_once(monkeypatch):
    """A saved verified default follows the current default; when that moves
    the model, the panel is told what the user actually ran last time, and
    the note disappears once saved model and default agree again."""

    _pin_modern_64gib(monkeypatch)
    last = {"model": "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2", "target": "cli"}

    refreshed = onboarding._normalize_quickstart_state(last)

    assert refreshed["model"] == QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID
    assert refreshed["previous_default_model"] == (
        "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2"
    )
    note = onboarding._default_moved_note(refreshed)
    assert note is not None
    assert "Qwen3.6-27B-MTPLX-Optimized-Speed-V2" in note
    assert "moved here" in note

    # Next run: the saved model already is the default -> no note, key dropped.
    again = onboarding._normalize_quickstart_state(refreshed)
    assert again["model"] == QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID
    assert "previous_default_model" not in again
    assert onboarding._default_moved_note(again) is None


def test_normalize_state_leaves_custom_models_alone(monkeypatch):
    _pin_modern_64gib(monkeypatch)
    last = {"model": "someone/custom-model", "target": "cli"}
    assert onboarding._normalize_quickstart_state(last) is last
    assert onboarding._default_moved_note(last) is None


@pytest.mark.parametrize("with_runtime_contract", [False, True])
def test_normalize_state_does_not_warn_when_qwen4_default_downloads_locally(
    tmp_path, monkeypatch, capsys, with_runtime_contract
):
    """Downloading the saved 3.1 Qwen 4 35B-A3B default repo into the model
    library resolves the same default to a local path without a false
    'moved here' notice, while real default moves still warn and deliberate
    local choices remain untouched."""

    home = (tmp_path / "home").resolve()
    library = home / ".mtplx" / "models"
    library.mkdir(parents=True)
    state_file = home / ".mtplx" / "quickstart.json"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("MTPLX_MODEL_DIR", str(library))
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(state_file))
    monkeypatch.setenv("MTPLX_CONFIG", str(home / ".mtplx" / "config.toml"))
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(tmp_path / "no-app.json"))
    monkeypatch.setenv("MTPLX_START_ATTACH_PROBE", "off")
    monkeypatch.delenv("MTPLX_MODEL_DIRS", raising=False)
    monkeypatch.delenv(default_models_module.DEFAULT_MODEL_VARIANT_ENV, raising=False)
    monkeypatch.setattr(onboarding, "_console", lambda: None)
    _pin_modern_64gib(monkeypatch)

    # First run before download: choosing verified default saves the HF repo id
    # together with its selection record.
    first_answers = iter(["1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(first_answers))
    first = onboarding.run_quickstart_flow(fresh=True)
    assert first is not None
    assert first["model"] == QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID
    assert first["model_selection"]["model"] == QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID
    assert first["model_selection"]["hf_model"] == QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID

    # Simulate the downloaded local pack in ~/.mtplx/models.
    local_dir = library / "Youssofal--Qwen4-35B-A3B-MTPLX-Optimized-Speed"
    local_dir.mkdir(parents=True)
    minimal_safetensors = b"\x08\x00\x00\x00\x00\x00\x00\x00{}"
    (local_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen4MoeForConditionalGeneration"],
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "ngram_sidecar": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (local_dir / "model.safetensors").write_bytes(minimal_safetensors)
    (local_dir / "mtp.safetensors").write_bytes(minimal_safetensors)
    (local_dir / "ngram-table.safetensors").write_bytes(minimal_safetensors)
    if with_runtime_contract:
        (local_dir / "mtplx_runtime.json").write_text(
            json.dumps({"public_model_id": "mtplx-qwen4-35b-a3b-optimized-speed"}),
            encoding="utf-8",
        )

    resolved = default_models_module.select_default_model()
    assert resolved.model == str(local_dir)
    assert resolved.hf_model == QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID

    # Returning run: refreshes to the local path with no false "moved here" note.
    capsys.readouterr()
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")
    reused = onboarding.run_quickstart_flow(fresh=False)
    out = capsys.readouterr().out
    assert reused is not None
    assert reused["model"] == str(local_dir)
    assert reused["model_selection"]["model"] == str(local_dir)
    assert reused["model_selection"]["hf_model"] == QWEN4_35B_OPTIMIZED_SPEED_HF_MODEL_ID
    assert "previous_default_model" not in reused
    assert onboarding._default_moved_note(reused) is None
    assert "moved here" not in out
    persisted = onboarding.load_state()
    assert persisted is not None
    assert persisted["model"] == str(local_dir)
    assert "previous_default_model" not in persisted

    # Deliberate local choice (model_selection=None) is still left untouched
    # even when this Mac's default moves to another pack.
    monkeypatch.setattr(
        default_models_module,
        "detect_apple_silicon",
        lambda: {
            "apple_silicon_generation": "m5",
            "chip": "Apple M5 Max",
            "memory_gib": 256.0,
        },
    )
    deliberate_local = {
        "model": str(local_dir),
        "model_selection": None,
        "profile": onboarding.PROFILE_AUTO,
        "max": False,
        "target": "terminal",
    }
    assert onboarding._normalize_quickstart_state(deliberate_local) is deliberate_local

    # A genuine default move for a verified-default follower still sets the note.
    moved = onboarding._normalize_quickstart_state(reused)
    assert moved["model"] == "Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Quality"
    assert moved["previous_default_model"] == str(local_dir)
    note = onboarding._default_moved_note(moved)
    assert note is not None and "moved here" in note


def test_confirm_same_as_last_prints_the_moved_default_note(monkeypatch, capsys):
    monkeypatch.setattr(onboarding, "_console", lambda: None)
    monkeypatch.setattr(builtins, "input", lambda prompt="": "")
    last = {
        "model": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        "previous_default_model": "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2",
        "profile": "turbo",
        "target": "cli",
    }
    assert onboarding.confirm_same_as_last(last) is True
    out = capsys.readouterr().out
    assert "Qwen3.8-27B-MTPLX-Optimized-Speed" in out
    assert "moved here from Youssofal/Qwen3.6-27B-MTPLX-Optimized-Speed-V2" in out


def test_mode_label_covers_all_modes():
    """Mode labels explain runtime mechanics and hardware-neutral speed gain."""
    auto = onboarding.mode_label({"profile": onboarding.PROFILE_AUTO, "max": False})
    assert "Auto" in auto and "engine" in auto
    turbo = onboarding.mode_label({"profile": "turbo", "max": False})
    turbo_max = onboarding.mode_label({"profile": "turbo", "max": True})
    stable = onboarding.mode_label({"profile": "stable", "max": False})
    legacy = onboarding.mode_label({"profile": "performance-cold", "max": False})
    sustained = onboarding.mode_label({"profile": "sustained", "max": False})
    sustained_max = onboarding.mode_label({"profile": "sustained", "max": True})
    burst = onboarding.mode_label({"profile": "performance-cold", "max": True})
    assert "Turbo" in turbo and "normal fan controller" in turbo
    assert "Turbo Max" in turbo_max and "100%" in turbo_max
    assert "Stable" in stable and "exact/staged" in stable and "tok/s" not in stable
    assert "legacy" in legacy and "fan boost" in legacy
    assert "Sustained" in sustained and "long-context" in sustained
    assert "Sustained Max" in sustained_max and "100%" in sustained_max
    assert "Burst" in burst and "max 8K" in burst


def test_interface_label_covers_all_targets():
    assert "Web UI" in onboarding.interface_label("openwebui")
    assert "Web UI" in onboarding.interface_label("web")
    assert "API server" in onboarding.interface_label("server")
    assert "CLI" in onboarding.interface_label("cli")
    assert "CLI" in onboarding.interface_label("terminal")
    assert "Pi" in onboarding.interface_label("pi")
    assert "OpenCode" in onboarding.interface_label("opencode")
    assert "Hermes" in onboarding.interface_label("hermes")
    assert "Hermes" in onboarding.interface_label("hermes-agent")
    assert "Live Dashboard" in onboarding.interface_label("dashboard")


def test_run_onboarding_screens_with_stubbed_input(monkeypatch, capsys):
    """Walk all four screens with stubbed ``input`` answers.

    Screens: model, mode, interface, dashboard-companion (only asked for
    server-spawning targets; openwebui is one of them). The mode default is
    Auto: no profile pin, engine resolves per model.
    """
    answers = iter(["1", "1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    expected_model = onboarding._verified_default_model()

    state = onboarding.run_onboarding_screens()
    assert state["model"] == expected_model
    assert state["profile"] == onboarding.PROFILE_AUTO
    assert "profile_explicit" not in state
    assert state["max"] is False
    assert state["target"] == "openwebui"
    assert state["open_dashboard"] is False


def test_installed_model_picker_scans_configured_library_roots(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_scan(cache_dir=None, *, search_dirs=None):
        captured["cache_dir"] = cache_dir
        captured["search_dirs"] = search_dirs
        return ["library-model"]

    monkeypatch.setattr("mtplx.model_catalog.scan_installed_models", fake_scan)
    cache_dir = tmp_path / "cache"
    search_dirs = [tmp_path / "archive", tmp_path / "shared"]

    assert onboarding._installed_models_for_screen(
        cache_dir=cache_dir,
        search_dirs=search_dirs,
    ) == ["library-model"]
    assert captured == {"cache_dir": cache_dir, "search_dirs": search_dirs}


def test_screen_interface_uses_requested_port(monkeypatch):
    captured: dict[str, object] = {}

    def fake_step_panel(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(onboarding, "_step_panel", fake_step_panel)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "1")

    target = onboarding.screen_interface(host="127.0.0.1", port=8765)

    assert target == "openwebui"
    options = captured["options"]
    rendered = " ".join(str(item) for option in options for item in option)
    assert "http://127.0.0.1:8765/" in rendered
    assert "http://127.0.0.1:8000/" not in rendered


def test_screen_dashboard_companion_uses_requested_port(monkeypatch):
    captured: dict[str, object] = {}

    def fake_choice_panel(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(onboarding, "_choice_panel", fake_choice_panel)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "1")

    assert (
        onboarding.screen_dashboard_companion(
            "openwebui",
            host="127.0.0.1",
            port=8765,
        )
        is True
    )
    assert "Optional" in str(captured["heading"])
    options = captured["options"]
    rendered = " ".join(str(item) for option in options for item in option)
    assert "http://127.0.0.1:8765/dashboard" in rendered
    assert "http://127.0.0.1:8000/dashboard" not in rendered


def test_run_onboarding_screens_uses_fp16_default_when_policy_selects_it(monkeypatch):
    _pin_modern_64gib(monkeypatch)
    monkeypatch.setenv("MTPLX_DEFAULT_MODEL_VARIANT", "fp16")
    # 4 answers: model + mode + interface (openwebui) + dashboard companion.
    answers = iter(["1", "1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_onboarding_screens()

    # On 64 GiB Macs, the fp16 lane resolves the Qwen 4 35B-A3B Optimized Speed
    # FP16 sibling; older FP16 builds stay reachable through their own repos.
    assert state["model"] == QWEN4_35B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID
    assert state["model"] != DEFAULT_FP16_HF_MODEL_ID
    assert state["model"] != QWEN38_OPTIMIZED_SPEED_FP16_HF_MODEL_ID
    assert state["model_selection"]["variant"] == "fp16"
    assert QWEN38_FP16_SUFFIX in state["model_selection"]["precision"]


def test_run_onboarding_sustained_max_sets_max_flag_when_thermal_available(monkeypatch):
    """Picking Sustained Max + a working fan controller -> ``profile=sustained,max=True``."""
    answers = iter(["1", "3", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    monkeypatch.setattr(onboarding, "ensure_thermal_control_installed", lambda: True)
    state = onboarding.run_onboarding_screens()
    assert state["profile"] == "sustained"
    assert state["profile_explicit"] is True
    assert state["max"] is True
    assert state["target"] == "terminal"


def test_run_onboarding_fan_mode_falls_back_to_sustained_when_thermal_unavailable(monkeypatch):
    """Picking a fan-backed mode (Sustained Max) + declined install -> Sustained no-fan."""
    answers = iter(["1", "3", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    monkeypatch.setattr(onboarding, "ensure_thermal_control_installed", lambda: False)
    state = onboarding.run_onboarding_screens()
    assert state["profile"] == "sustained"
    assert state["profile_explicit"] is True
    assert state["max"] is False
    assert state["target"] == "terminal"


def test_run_onboarding_sustained_mode_is_explicit(monkeypatch):
    # Deliberate Sustained pick (mode 2). openwebui target → dashboard
    # companion prompt fires; answer "No" (2).
    answers = iter(["1", "2", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_onboarding_screens()

    assert state["profile"] == "sustained"
    assert state["profile_explicit"] is True
    assert state["max"] is False
    assert state["target"] == "openwebui"


def test_run_onboarding_can_select_pi(monkeypatch):
    answers = iter(["1", "1", "3", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_onboarding_screens()

    assert state["profile"] == onboarding.PROFILE_AUTO
    assert state["max"] is False
    assert state["target"] == "pi"
    assert state["open_dashboard"] is False


def test_run_onboarding_can_select_opencode(monkeypatch):
    answers = iter(["1", "1", "4", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_onboarding_screens()

    assert state["profile"] == onboarding.PROFILE_AUTO
    assert state["max"] is False
    assert state["target"] == "opencode"
    assert state["open_dashboard"] is False


def test_run_onboarding_opencode_can_open_dashboard_companion(monkeypatch):
    """User picks OpenCode AND yes to the dashboard companion."""
    answers = iter(["1", "1", "4", "1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_onboarding_screens()

    assert state["target"] == "opencode"
    assert state["open_dashboard"] is True


def test_run_onboarding_terminal_skips_dashboard_companion(monkeypatch):
    """Terminal/CLI target has no server, so no dashboard companion prompt."""
    # Only 3 answers: model, mode, interface (terminal). No 4th input
    # consumed since terminal target skips the companion question.
    answers = iter(["1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_onboarding_screens()

    assert state["target"] == "terminal"
    assert state["open_dashboard"] is False


def test_run_onboarding_dashboard_target_skips_companion(monkeypatch):
    """Picking 'Live Dashboard' as the target skips the companion prompt."""
    answers = iter(["1", "1", "6"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_onboarding_screens()

    assert state["target"] == "dashboard"
    # The companion question is only for non-dashboard server targets.
    assert state["open_dashboard"] is False


def test_run_serve_onboarding_screens_defaults_to_api_server(monkeypatch):
    answers = iter(["1", "1", "1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_serve_onboarding_screens(host="127.0.0.1", port=8765)
    assert state["model"] == onboarding._verified_default_model()
    assert state["profile"] == onboarding.PROFILE_AUTO
    assert "profile_explicit" not in state
    assert state["max"] is False
    assert state["target"] == "server"
    assert state["open_browser"] is False


def test_run_serve_onboarding_screens_can_open_browser(monkeypatch):
    # 4 answers: model + mode + server-surface (open chat=2) + dashboard
    # companion (No=2). When server-surface is "Open browser chat too",
    # the dashboard companion is asked too.
    answers = iter(["1", "1", "2", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_serve_onboarding_screens(host="127.0.0.1", port=8765)
    assert state["target"] == "openwebui"
    assert state["open_browser"] is True
    assert state["open_dashboard"] is False


def test_run_serve_flow_does_not_reuse_quickstart_state(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "serve.json"))
    onboarding.save_state(
        {
            "model": "mtplx/old",
            "profile": "performance-cold",
            "max": False,
            "target": "openwebui",
        }
    )
    answers = iter(["1", "1", "1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_serve_flow()
    assert state is not None
    assert state["model"] == onboarding._verified_default_model()
    assert state["target"] == "server"


def test_ensure_thermal_control_installed_returns_true_when_already_present(monkeypatch):
    monkeypatch.setattr(
        "mtplx.thermal.detect_thermal_control",
        lambda: {"available": True, "selected": {"kind": "thermalforge"}},
    )
    assert onboarding.ensure_thermal_control_installed() is True


def test_ensure_thermal_control_installed_user_picks_skip(monkeypatch):
    """Choosing option 2 (skip) returns False; consistent with the rest of the
    onboarding which is always numbered, never Y/N."""
    monkeypatch.setattr(
        "mtplx.thermal.detect_thermal_control",
        lambda: {"available": False, "instructions": "..."},
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "2")
    assert onboarding.ensure_thermal_control_installed() is False


def test_ensure_thermal_control_installed_user_picks_install_success(monkeypatch):
    monkeypatch.setattr(
        "mtplx.thermal.detect_thermal_control",
        lambda: {"available": False, "instructions": "..."},
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "1")

    def fake_install(*, install_daemon: bool = True, streaming: bool = True):
        return {
            "ok": True,
            "daemon_ok": True,
            "method": "source",
            "message": "ThermalForge installed and ready.",
            "steps": [],
            "detection": {"available": True},
        }

    monkeypatch.setattr("mtplx.thermal.install_thermal_control", fake_install)
    assert onboarding.ensure_thermal_control_installed() is True


def test_ensure_thermal_control_installed_install_fails(monkeypatch):
    monkeypatch.setattr(
        "mtplx.thermal.detect_thermal_control",
        lambda: {"available": False, "instructions": "..."},
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "1")

    def fake_install(*, install_daemon: bool = True, streaming: bool = True):
        return {
            "ok": False,
            "method": None,
            "message": "all install paths failed",
            "steps": [],
            "detection": {"available": False},
        }

    monkeypatch.setattr("mtplx.thermal.install_thermal_control", fake_install)
    assert onboarding.ensure_thermal_control_installed() is False


def test_ensure_thermal_control_install_uses_numbered_prompt_not_yn(monkeypatch, capsys):
    """Regression for the user complaint that the install offer asked Y/N
    while the rest of the onboarding asked for numbered choices."""
    monkeypatch.setattr(
        "mtplx.thermal.detect_thermal_control",
        lambda: {"available": False, "instructions": "..."},
    )
    captured: list[str] = []

    def fake_input(prompt: str = "") -> str:
        captured.append(prompt)
        return "2"  # skip

    monkeypatch.setattr(builtins, "input", fake_input)
    onboarding.ensure_thermal_control_installed()
    assert captured, "install prompt was never displayed"
    rendered = " ".join(captured).lower()
    assert "type" in rendered
    assert "press enter" in rendered
    assert "y/n" not in rendered
    assert "[y" not in rendered


def test_prompt_choice_uses_explicit_type_and_press_enter_phrasing(monkeypatch, capsys):
    """Regression for the user complaint that the old ``Select [1]:`` prompt
    didn't make it obvious you had to type a number and press Enter."""
    captured: list[str] = []

    def fake_input(prompt: str = "") -> str:
        captured.append(prompt)
        return "1"

    monkeypatch.setattr(builtins, "input", fake_input)
    onboarding._prompt_choice("ignored", ["1", "2", "3"], default="1")
    assert captured, "input prompt was never displayed"
    rendered = captured[0]
    assert "Type" in rendered
    assert "press Enter" in rendered
    assert "1-3" in rendered or "1, 2, 3" in rendered


def test_run_quickstart_flow_saves_state_on_first_run(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "first.json"))
    answers = iter(["1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_quickstart_flow(fresh=False)
    assert state is not None
    assert state["target"] == "terminal"
    # Persisted to disk.
    persisted = onboarding.load_state()
    assert persisted is not None
    assert persisted["target"] == "terminal"


def test_run_quickstart_flow_returning_user_says_same(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "returning.json"))
    onboarding.save_state(
            {
                "model": "mtplx/foo",
                "profile": "sustained",
                "max": False,
                "target": "pi",
            }
    )
    # Returning-user prompt: empty answer (default Y) should reuse last state.
    answers = iter([""])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_quickstart_flow(fresh=False)
    assert state is not None
    assert state["model"] == "mtplx/foo"
    assert state["target"] == "pi"


def test_run_quickstart_flow_returning_user_reuses_migrated_legacy_sustained(
    tmp_path, monkeypatch
):
    """Legacy wizard-default Sustained (no explicit marker) migrates to Auto
    once and is reused as Auto; the model/interface are untouched."""

    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "returning-sustained.json"))
    onboarding.save_state(
        {
            "model": "mtplx/foo",
            "profile": "sustained",
            "max": False,
            "target": "openwebui",
        }
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")

    state = onboarding.run_quickstart_flow(fresh=False)

    assert state is not None
    assert state["profile"] == onboarding.PROFILE_AUTO
    assert state["model"] == "mtplx/foo"
    persisted = onboarding.load_state()
    assert persisted is not None
    assert persisted["profile"] == onboarding.PROFILE_AUTO


def test_run_quickstart_flow_refreshes_saved_verified_default(tmp_path, monkeypatch):
    _pin_modern_64gib(monkeypatch)
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "refresh-default.json"))
    monkeypatch.setenv("MTPLX_DEFAULT_MODEL_VARIANT", "fp16")
    onboarding.save_state(
        {
            "model": onboarding.DEFAULT_HF_MODEL,
            "profile": "sustained",
            "max": False,
            "target": "terminal",
        }
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")

    state = onboarding.run_quickstart_flow(fresh=False)

    assert state is not None
    assert state["model"] == QWEN4_35B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID
    assert state["model_selection"]["variant"] == "fp16"


def test_run_quickstart_flow_legacy_stable_state_is_not_reused(tmp_path, monkeypatch):
    """Stable is still an explicit flag, but no longer a reusable Start mode."""

    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "legacy-stable.json"))
    onboarding.save_state(
        {
            "model": "mtplx/old-stable",
            "profile": "stable",
            "max": False,
            "target": "terminal",
        }
    )
    # 4 answers: model + mode + interface (openwebui) + dashboard companion (No).
    answers = iter(["1", "1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_quickstart_flow(fresh=False)
    assert state is not None
    assert state["model"] == onboarding._verified_default_model()
    assert state["profile"] == onboarding.PROFILE_AUTO
    assert state["max"] is False
    assert state["target"] == "openwebui"


def test_run_quickstart_flow_returning_user_with_stale_max_drops_max(
    tmp_path, monkeypatch
):
    """If saved state says max=True but ThermalForge has gone away (or was
    never actually installed), re-offer the install instead of silently
    boosting fans that can't be controlled."""
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "stale-max.json"))
    onboarding.save_state(
        {
            "model": "mtplx/foo",
            "profile": "performance-cold",
            "max": True,
            "target": "openwebui",
        }
    )
    # User accepts "same as last time" then declines the install offer.
    answers = iter(["", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    monkeypatch.setattr(
        "mtplx.thermal.detect_thermal_control",
        lambda: {"available": False, "instructions": "..."},
    )
    state = onboarding.run_quickstart_flow(fresh=False)
    assert state is not None
    assert state["profile"] == "sustained"
    assert state["max"] is False  # downgraded; honesty preserved
    # Persisted file is rewritten so the next run reflects reality.
    persisted = onboarding.load_state()
    assert persisted is not None and persisted["profile"] == "sustained"
    assert persisted["max"] is False


def test_run_quickstart_flow_returning_user_says_no(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "redo.json"))
    onboarding.save_state(
        {
            "model": "mtplx/old",
            "profile": "performance-cold",
            "max": False,
            "target": "terminal",
        }
    )
    # 'n' → walk onboarding again, then 4 screens (model + mode + openwebui + dashboard).
    answers = iter(["n", "1", "1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_quickstart_flow(fresh=False)
    assert state is not None
    assert state["model"] == onboarding._verified_default_model()
    assert state["profile"] == onboarding.PROFILE_AUTO
    assert state["target"] == "openwebui"


def test_screen_model_surfaces_configured_path_first(tmp_path, monkeypatch):
    """A user with a configured local path should see it as option 1 so the
    'verified default' choice doesn't trigger a needless re-download."""
    configured = "/Users/test/Documents/MTPLX/models/Qwen3.6-27B-MTPLX"
    answers = iter(["1"])  # accept option 1 = configured path
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    chosen = onboarding.screen_model(configured=configured)
    assert chosen == configured


def test_screen_model_picks_verified_default_when_configured_offered(monkeypatch):
    """With a configured path shown as option 1, option 2 still maps to the
    verified default, preferring an installed local artifact when present."""
    configured = "/Users/test/Documents/MTPLX/models/Qwen3.6-27B-MTPLX"
    answers = iter(["2"])  # explicit "verified default"
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    expected_model = onboarding._verified_default_model()

    chosen = onboarding.screen_model(configured=configured)
    assert chosen == expected_model


def test_screen_model_picks_hardware_default_when_configured_offered(monkeypatch):
    _pin_modern_64gib(monkeypatch)
    monkeypatch.setenv("MTPLX_DEFAULT_MODEL_VARIANT", "fp16")
    configured = "/Users/test/Documents/MTPLX/models/Qwen3.6-27B-MTPLX"
    _select_rows(monkeypatch, "verified default")  # explicit, not the configured row

    chosen = onboarding.screen_model(configured=configured)

    assert chosen == QWEN4_35B_OPTIMIZED_SPEED_FP16_HF_MODEL_ID


def test_screen_model_no_configured_uses_default_first(monkeypatch):
    """Without a configured path, option 1 maps to the hardware default."""
    answers = iter(["1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    expected_model = onboarding._verified_default_model()

    chosen = onboarding.screen_model(configured=None)
    assert chosen == expected_model


def test_screen_model_does_not_offer_oversized_36_quality(tmp_path, monkeypatch, capsys):
    _pin_modern_64gib(monkeypatch)
    monkeypatch.setattr(
        onboarding, "_verified_default_selection",
        lambda: default_models_module.select_default_model(hardware={
            "chip": "Apple M4", "apple_silicon_generation": "m4", "memory_gib": 24.0,
        }),
    )
    _select_rows(monkeypatch, "Bonsai 2 27B Optimized Speed")
    assert onboarding.screen_model(installed=[]) == "Youssofal/Ternary-Bonsai-2-27B-MTPLX-Optimized-Speed"
    output = capsys.readouterr().out
    assert "Qwen 3.6 27B Optimized Quality" not in output
    assert "Qwen 3.5 4B Optimized Quality" in output


def test_custom_hf_repo_rejects_pasted_terminal_output(monkeypatch, capsys):
    _select_rows(monkeypatch, "Custom Hugging Face repo")
    answers = iter(
        [
            "Last login: Mon May  4 00:55:41 on ttys000",
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        ]
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    chosen = onboarding.screen_model(configured=None)

    captured = capsys.readouterr().out
    assert chosen == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    assert "not a Hugging Face repo id" in captured


def test_custom_hf_repo_blank_after_invalid_does_not_accept_default(monkeypatch, capsys):
    _select_rows(monkeypatch, "Custom Hugging Face repo")
    answers = iter(
        [
            "Last login: Mon May  4 00:55:41 on ttys000",
            "",
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        ]
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    chosen = onboarding.screen_model(configured=None)

    captured = capsys.readouterr().out
    assert chosen == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    assert captured.count("Example: Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed") == 2


def test_custom_hf_repo_accepts_huggingface_url(monkeypatch):
    _select_rows(monkeypatch, "Custom Hugging Face repo")
    answers = iter(
        [
            "https://huggingface.co/Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed/tree/main",
        ]
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    chosen = onboarding.screen_model(configured=None)

    assert chosen == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"


def test_run_quickstart_flow_fresh_skips_returning_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "fresh.json"))
    onboarding.save_state(
        {
            "model": "mtplx/old",
            "profile": "stable",
            "max": False,
            "target": "terminal",
        }
    )
    # With fresh=True we go straight to the onboarding screens; 4 inputs
    # (model + mode + interface + dashboard-companion).
    answers = iter(["1", "1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    state = onboarding.run_quickstart_flow(fresh=True)
    assert state is not None
    assert state["target"] == "openwebui"


def test_run_quickstart_flow_returns_none_on_ctrlc(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "abort.json"))

    def raising_input(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr(builtins, "input", raising_input)
    state = onboarding.run_quickstart_flow(fresh=True)
    assert state is None


# ---------- regression: ~/.mtplx/config.toml must not silently skip the flow --
#
# The original bug report: ``mtplx start`` skipped the onboarding because
# ``apply_user_config`` had pre-filled ``args.model`` from ``~/.mtplx/config.toml``
# and the heuristic mistook that for an explicit ``--model`` on the command line.
# These tests pin the new flag-scan based detection so the regression can't
# come back.
def test_explicit_cli_flag_detection_ignores_config_file_defaults(tmp_path, monkeypatch):
    """Simulating a user with config.toml model + bare ``mtplx start`` must
    still allow onboarding (i.e. ``has_explicit_model`` must be False)."""
    from mtplx.cli import _explicit_cli_flags

    flags = _explicit_cli_flags(["start"])
    assert "model" not in flags
    assert "profile" not in flags
    assert "max" not in flags


def test_explicit_cli_flag_detection_picks_up_typed_flags():
    from mtplx.cli import _explicit_cli_flags

    flags = _explicit_cli_flags(["start", "cli", "--model", "foo", "--profile", "stable"])
    assert "model" in flags
    assert "profile" in flags

    flags_eq = _explicit_cli_flags(["start", "--model=foo"])
    assert "model" in flags_eq

    flags_max = _explicit_cli_flags(["start", "--max"])
    assert "max" in flags_max


def test_start_invokes_onboarding_when_no_explicit_flags(tmp_path, monkeypatch):
    """Bare ``mtplx start`` (with config.toml pre-filling model) must drop
    into ``run_quickstart_flow`` — this is the user-reported bug."""
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "regression.json"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    invocations: list[dict] = []

    def fake_flow(
        *,
        fresh: bool = False,
        configured_model: str | None = None,
        cache_dir: str | None = None,
        search_dirs=None,
        open_dashboard_override: bool | None = None,
        host: str = "127.0.0.1",
        port: int = 8000,
    ):
        invocations.append(
            {
                "fresh": fresh,
                "configured_model": configured_model,
                "cache_dir": cache_dir,
                "search_dirs": search_dirs,
                "open_dashboard_override": open_dashboard_override,
                "host": host,
                "port": port,
            }
        )
        return {
            "model": "mtplx/onboarded",
            "profile": "stable",
            "max": False,
            "target": "terminal",
        }

    monkeypatch.setattr("mtplx.ui.onboarding.run_quickstart_flow", fake_flow)

    # Simulate the post-config args object that start sees.
    import argparse

    args = argparse.Namespace(
        target=None,
        model="/some/configured/path",  # pre-filled from config.toml
        profile="sustained",  # parser default
        max=False,
        prompt=None,
        dry_run=False,
        yes=False,
        fresh=False,
        download=False,
        cache_dir=str(tmp_path / "cache"),
        model_search_dirs=[str(tmp_path / "archive")],
        unsafe_force_unverified=False,
        show_stats=True,
        host="127.0.0.1",
        port=8000,
        api_key=None,
        model_id="mtplx-test",
        warmup_tokens=16,
        stream_interval=1,
        rate_limit=0,
        max_response_tokens=None,
        reasoning_parser="qwen3",
        strict_warmup=False,
        strict_fast_path=False,
        json=False,
        max_tokens=None,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        depth=3,
        seed=0,
        system=None,
        _cli_flags=set(),  # no flags typed → must trigger onboarding
    )

    # Stub the downstream model resolution to avoid hitting MLX.
    def fake_resolve_model(model, *, cache_dir, search_dirs=None, download):
        return "/tmp/fake-runtime", {"model": model, "runtime_model": "/tmp/fake-runtime"}

    monkeypatch.setattr(
        "mtplx.commands.public._quickstart_resolve_model",
        fake_resolve_model,
    )

    def fake_gate(runtime_model, *, unsafe_force_unverified, yes):
        return {"runtime_contract": {"verified": True}, "compatibility": "verified"}, None

    monkeypatch.setattr("mtplx.commands.public._model_gate", fake_gate)

    def fake_run_openwebui(args, *, runtime_model, inspection):
        return 0

    monkeypatch.setattr(
        "mtplx.commands.public._quickstart_run_openwebui",
        fake_run_openwebui,
    )

    def fake_run_terminal(args, *, runtime_model, inspection):
        return 0

    monkeypatch.setattr(
        "mtplx.commands.public._quickstart_run_terminal_chat",
        fake_run_terminal,
    )
    monkeypatch.setattr("mtplx.ui.onboarding.screen_tuning_offer", lambda: False)

    from mtplx.commands.public import cmd_quickstart_public

    rc = cmd_quickstart_public(args)
    assert rc == 0
    assert len(invocations) == 1
    assert invocations[0]["configured_model"] == "/some/configured/path"
    assert invocations[0]["cache_dir"] == str(tmp_path / "cache")
    assert invocations[0]["search_dirs"] == [str(tmp_path / "archive")]
    assert invocations[0]["host"] == "127.0.0.1"
    assert invocations[0]["port"] == 8000
    assert args._onboarded is True
    assert args.model == "mtplx/onboarded"
    assert args.fan_mode == "default"


@pytest.mark.parametrize("answer, typed, fans", [
    ({"profile": "auto", "max": False}, None, "smart"),
    ({"profile": "auto", "max": False}, "default", "default"),  # start --fresh --fan-mode default
    ({"profile": "sustained", "max": False}, None, "default"),  # offered as "normal fan controller"
    ({"profile": "sustained", "max": True}, None, "max"),
])
def test_setup_gives_smart_fans_only_to_auto(answer, typed, fans):
    from types import SimpleNamespace

    from mtplx.commands.public import _apply_onboarding_fans, fan_mode_from_args

    args = SimpleNamespace(max=True, fan_mode=typed)  # --max left in a shell alias
    _apply_onboarding_fans(args, answer)
    assert fan_mode_from_args(args) == fans


def test_start_skips_onboarding_with_explicit_flags(tmp_path, monkeypatch):
    """Explicit ``--model`` (or any of the gating flags) must short-circuit
    the onboarding entirely."""
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "skipped.json"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)

    invocations: list[dict] = []

    def fake_flow(*, fresh: bool = False, configured_model: str | None = None):
        invocations.append({"fresh": fresh, "configured_model": configured_model})
        return {"model": "x", "profile": "stable", "max": False, "target": "terminal"}

    monkeypatch.setattr("mtplx.ui.onboarding.run_quickstart_flow", fake_flow)

    import argparse

    args = argparse.Namespace(
        target=None,
        model="custom/explicit",
        profile="performance-cold",
        max=False,
        prompt=None,
        dry_run=True,  # also short-circuits
        yes=False,
        fresh=False,
        download=False,
        cache_dir=None,
        unsafe_force_unverified=False,
        show_stats=True,
        host="127.0.0.1",
        port=8000,
        api_key=None,
        model_id="mtplx-test",
        warmup_tokens=16,
        stream_interval=1,
        rate_limit=0,
        max_response_tokens=None,
        reasoning_parser="qwen3",
        strict_warmup=False,
        strict_fast_path=False,
        json=True,
        max_tokens=None,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        depth=3,
        seed=0,
        system=None,
        _cli_flags={"model"},  # user typed --model
    )

    from mtplx.commands.public import cmd_quickstart_public

    rc = cmd_quickstart_public(args)
    assert rc == 0
    assert invocations == []  # onboarding was NOT invoked
    assert getattr(args, "_onboarded", False) is False


# ---------- local-folder scanning: typing a parent dir lists models -------
def _make_model_dir(parent, name, *, config: dict | None = None) -> Path:
    target = parent / name
    target.mkdir(parents=True, exist_ok=True)
    payload = {
        "architectures": ["Qwen3NextForCausalLM"],
        "model_type": "qwen3_next",
        "hidden_size": 5120,
        "num_hidden_layers": 64,
        "vocab_size": 248320,
        "mtp_num_hidden_layers": 1,
    }
    if config is not None:
        payload.update(config)
    (target / "config.json").write_text(json.dumps(payload), encoding="utf-8")
    return target


def test_scan_walks_lmstudio_publisher_layout(tmp_path):
    _make_model_dir(tmp_path, "lmstudio-community/Qwen2.5-7B-Instruct-MLX-4bit")
    _make_model_dir(tmp_path, "mlx-community/Qwen3.5-27B-4bit")
    _make_model_dir(tmp_path, "Youssofal/Qwen3.6-27B-MTPLX")

    found = onboarding._scan_for_models(tmp_path)

    assert sorted(p.name for p in found) == sorted(
        [
            "Qwen2.5-7B-Instruct-MLX-4bit",
            "Qwen3.5-27B-4bit",
            "Qwen3.6-27B-MTPLX",
        ]
    )


def test_scan_for_models_honors_timeout(tmp_path, monkeypatch):
    _make_model_dir(tmp_path, "pub/model")
    ticks = iter([0.0, 10.0])
    monkeypatch.setattr(onboarding.time, "monotonic", lambda: next(ticks, 10.0))

    found = onboarding._scan_for_models(tmp_path, timeout_s=1.0)

    assert found == []


def test_classify_scanned_model_qwen_config_only_marks_mtp_missing(tmp_path):
    target = _make_model_dir(tmp_path, "mlx-community/Qwen-config-only")

    result = onboarding._classify_scanned_model(target)

    assert result.tier == "mtp-missing"
    assert result.arch_id == "qwen3-next-mtp"
    label, _ = onboarding._tier_badge(result.tier)
    assert "MTP weights missing" in label


def test_classify_scanned_model_qwen_sidecar_without_contract_is_arch_compatible(tmp_path):
    target = _make_model_dir(tmp_path, "Youssofal/Qwen-sidecar")
    (target / "mtp.safetensors").write_bytes(b"placeholder")

    result = onboarding._classify_scanned_model(target)

    assert result.tier == "arch-compatible"
    assert result.arch_id == "qwen3-next-mtp"


def test_classify_scanned_model_glm_config_only_marks_mtp_missing(tmp_path):
    target = tmp_path / "GLM-config-only"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeLiteForCausalLM"],
                "model_type": "glm4_moe_lite",
                "num_hidden_layers": 47,
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )

    result = onboarding._classify_scanned_model(target)

    assert result.tier == "mtp-missing"
    assert result.arch_id == "glm4-moe-lite-mtp"


def test_classify_scanned_model_glm_sidecar_needs_verification(tmp_path):
    target = tmp_path / "GLM-sidecar-unverified"
    target.mkdir()
    (target / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Glm4MoeLiteForCausalLM"],
                "model_type": "glm4_moe_lite",
                "num_hidden_layers": 47,
                "num_nextn_predict_layers": 1,
            }
        ),
        encoding="utf-8",
    )
    (target / "mtp.safetensors").write_bytes(b"placeholder")

    result = onboarding._classify_scanned_model(target)

    assert result.tier == "needs-verification"
    assert result.arch_id == "glm4-moe-lite-mtp"


def test_tier_badges_distinguish_runnable_from_blocked():
    label, _ = onboarding._tier_badge("arch-compatible")
    assert "Runnable" in label
    label, _ = onboarding._tier_badge("needs-verification")
    assert "Needs MTPLX verification" in label
    label, _ = onboarding._tier_badge("mtp-invalid")
    assert "MTP weights invalid" in label
    label, _ = onboarding._tier_badge("backend-pending")
    assert "Backend not runnable yet" in label


def test_scan_and_pick_prints_candidate_progress_before_picker(tmp_path, monkeypatch, capsys):
    target = _make_model_dir(tmp_path, "lmstudio-community/Qwen-A")
    monkeypatch.setattr(
        onboarding,
        "_classify_scanned_model",
        lambda path: onboarding.ScannedModel(
            path=path,
            tier="arch-compatible",
            arch_id="qwen3-next-mtp",
            architecture="Qwen3NextForCausalLM",
        ),
    )
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "1")

    chosen = onboarding._scan_and_pick(tmp_path)

    captured = capsys.readouterr().out
    assert chosen == str(target)
    assert "Found 1 candidate model folder(s). Checking configs..." in captured


def test_screen_model_local_folder_routes_through_picker(tmp_path, monkeypatch):
    target = _make_model_dir(tmp_path, "Real")
    invocations: list[str | None] = []

    def fake_picker(*, default):
        invocations.append(default)
        return str(target)

    monkeypatch.setattr(onboarding, "_pick_local_model", fake_picker)
    _select_rows(monkeypatch, "Local folder")

    chosen = onboarding.screen_model(configured=None)

    assert chosen == str(target)
    assert invocations == [None]


def test_screen_tuning_offer_uses_numbered_choices(monkeypatch):
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")
    assert onboarding.screen_tuning_offer() is False

    monkeypatch.setattr(builtins, "input", lambda _prompt="": "1")
    assert onboarding.screen_tuning_offer() is False

    monkeypatch.setattr(builtins, "input", lambda _prompt="": "2")
    assert onboarding.screen_tuning_offer() is True


def test_quickstart_applies_saved_tuned_depth(monkeypatch):
    import argparse

    from mtplx.commands import public

    args = argparse.Namespace(depth=3, _explicit_depth=False, cache_dir=None)
    monkeypatch.setattr(public, "_apple_hardware_context", lambda: {"chip": "Apple M5"})
    monkeypatch.setattr(public, "_software_context", lambda: {"mtplx_version": "test", "mlx_version": "test"})
    monkeypatch.setattr(public, "_mlx_backend_context", lambda: {"stock_mlx_likely": True})
    monkeypatch.setattr(public, "_tune_state_key", lambda *_args, **_kwargs: ("key", {}))
    # The lookup now flows through the shared save-side key constructor,
    # which resolves and support-checks the model like a real tune would.
    monkeypatch.setattr(
        public, "_resolve_runtime_model_path", lambda model, cache_dir=None: (model, None)
    )
    monkeypatch.setattr(
        public, "_tune_support_payload", lambda model, **_kwargs: {"tune_supported": True}
    )
    monkeypatch.setattr(
        public,
        "_load_tune_record",
        lambda _key: {
            "payload": {
                "best": {
                    "mode": "D2",
                    "depth": 2,
                    "multiplier_vs_ar": 1.8,
                }
            }
        },
    )

    public._quickstart_apply_tuned_depth(
        args,
        runtime_model="/tmp/model",
        target="terminal",
        can_prompt=False,
    )

    assert args.depth == 2


def test_quickstart_tuning_prompt_can_save_and_apply(monkeypatch):
    import argparse

    from mtplx.commands import public

    args = argparse.Namespace(
        depth=3,
        _explicit_depth=False,
        cache_dir=None,
        unsafe_force_unverified=False,
    )
    monkeypatch.setattr(public, "_apple_hardware_context", lambda: {"chip": "Apple M5"})
    monkeypatch.setattr(public, "_software_context", lambda: {"mtplx_version": "test", "mlx_version": "test"})
    monkeypatch.setattr(public, "_mlx_backend_context", lambda: {"stock_mlx_likely": True})
    monkeypatch.setattr(public, "_tune_state_key", lambda *_args, **_kwargs: ("key", {}))
    # The lookup now flows through the shared save-side key constructor,
    # which resolves and support-checks the model like a real tune would.
    monkeypatch.setattr(
        public, "_resolve_runtime_model_path", lambda model, cache_dir=None: (model, None)
    )
    monkeypatch.setattr(
        public, "_tune_support_payload", lambda model, **_kwargs: {"tune_supported": True}
    )
    monkeypatch.setattr("mtplx.ui.onboarding.screen_tuning_offer", lambda: True)
    calls = []
    records = iter(
        [
            None,
            {
                "payload": {
                    "best": {
                        "mode": "D1",
                        "depth": 1,
                        "multiplier_vs_ar": 1.4,
                    }
                }
            },
        ]
    )
    monkeypatch.setattr(public, "_load_tune_record", lambda _key: next(records))

    def fake_tune(tune_args, **_kwargs):
        # Tune pins fans only when asked; the offer the user just accepted
        # says the fans may get loud, so the wizard asks.
        calls.append(public._tune_fans_requested(tune_args))
        return 0

    monkeypatch.setattr(public, "_cmd_tune", fake_tune)

    public._quickstart_apply_tuned_depth(
        args,
        runtime_model="/tmp/model",
        target="terminal",
        can_prompt=True,
    )

    assert calls == [True]
    assert args.depth == 1


def test_quickstart_explicit_depth_never_uses_tuning(monkeypatch):
    import argparse

    from mtplx.commands import public

    args = argparse.Namespace(depth=2, _explicit_depth=True, cache_dir=None)
    monkeypatch.setattr(
        public,
        "_load_tune_record",
        lambda _key: (_ for _ in ()).throw(AssertionError("should not load tuning")),
    )

    public._quickstart_apply_tuned_depth(
        args,
        runtime_model="/tmp/model",
        target="openwebui",
        can_prompt=True,
    )

    assert args.depth == 2


# ---------- app-aware model step + attach offer ------------------------------
def _write_installed_model(root: Path, name: str) -> Path:
    target = root / name
    target.mkdir(parents=True)
    (target / "config.json").write_text("{}", encoding="utf-8")
    (target / "model.safetensors").write_bytes(b"weights")
    return target


def test_screen_model_lists_installed_models_first(tmp_path, monkeypatch):
    from mtplx.model_catalog import scan_installed_models

    cache = tmp_path / "models"
    speed = _write_installed_model(
        cache, "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed"
    )
    installed = scan_installed_models(cache)
    assert installed

    answers = iter(["1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    chosen = onboarding.screen_model(configured=None, installed=installed)

    assert chosen == str(speed)


def test_screen_model_preselects_app_model_when_installed(tmp_path, monkeypatch, capsys):
    from mtplx.model_catalog import scan_installed_models

    cache = tmp_path / "models"
    _write_installed_model(cache, "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Speed")
    quality = _write_installed_model(
        cache, "Youssofal--Qwen3.6-27B-MTPLX-Optimized-Quality"
    )
    installed = scan_installed_models(cache)
    assert len(installed) == 2

    answers = iter([""])  # accept default
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    chosen = onboarding.screen_model(
        configured=None,
        installed=installed,
        app_model="Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality",
    )

    assert chosen == str(quality)
    output = capsys.readouterr().out
    assert "installed" in output


def test_screen_model_offers_qwen38_line_up_without_installed(monkeypatch):
    # No installed rows: verified default first, then the two Qwen 3.8
    # siblings, then the custom/local escapes (modern Mac, >= 33 GiB).
    from mtplx import default_models

    monkeypatch.setattr(
        onboarding,
        "_verified_default_selection",
        lambda: default_models.select_default_model(
            hardware={"chip": "Apple M5 Max", "apple_silicon_generation": "m5", "memory_gib": 128.0}
        ),
    )
    _select_rows(monkeypatch, "Qwen 3.8 27B Bare Speed")

    chosen = onboarding.screen_model(configured=None, installed=[])

    assert chosen == "Youssofal/Qwen3.8-27B-MTPLX-Bare-Speed"


def test_screen_model_offers_fp16_line_up_on_legacy_silicon(monkeypatch, capsys):
    # M1/M2 with 64 GiB: Qwen 4 35B-A3B FP16 leads as verified default,
    # followed by the stable Inkling 2 Mini FP16 trio, the Qwen 3.8 FP16 trio,
    # and the single Qwen 3.5 4B V2 FP16 legacy counterpart.
    from mtplx import default_models

    monkeypatch.setattr(
        onboarding,
        "_verified_default_selection",
        lambda: default_models.select_default_model(
            hardware={"chip": "Apple M2 Ultra", "apple_silicon_generation": "m2", "memory_gib": 64.0}
        ),
    )
    _select_rows(monkeypatch, "Qwen 3.8 27B Optimized Quality FP16")

    chosen = onboarding.screen_model(configured=None, installed=[])

    captured = capsys.readouterr().out
    assert chosen == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Quality-FP16"
    assert "Qwen 4 35B-A3B Optimized Speed FP16  ·  verified default" in captured
    assert "Qwen 4 35B-A3B Bare Speed FP16" in captured
    assert "Qwen 4 35B-A3B Optimized Quality FP16" in captured
    assert "Inkling 2 Mini Bare Speed FP16" in captured
    assert "Inkling 2 Mini Optimized Speed FP16" in captured
    assert "Inkling 2 Mini Optimized Quality FP16" in captured
    assert "Inkling 2 Mini V2" not in captured
    assert "Qwen 3.8 27B Optimized Speed FP16" in captured
    assert "Qwen 3.8 27B Bare Speed FP16" in captured
    assert "Qwen 3.5 4B Optimized Speed V2 FP16" in captured
    assert "Qwen 3.5 4B Optimized Quality FP16" not in captured
    assert QWEN38_FP16_SUFFIX in captured


def test_returning_user_can_pick_same_as_the_app(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "app-option.json"))
    app_settings = tmp_path / "app-settings.json"
    app_settings.write_text(
        json.dumps({"model": "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality"}),
        encoding="utf-8",
    )
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(app_settings))
    onboarding.save_state(
        {
            "model": "mtplx/foo",
            "profile": "sustained",
            "max": False,
            "target": "pi",
        }
    )
    answers = iter(["2"])  # pick "Same as the MTPLX app"
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_quickstart_flow(fresh=False)

    assert state is not None
    assert state["model"] == "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality"
    assert state["target"] == "pi"
    persisted = onboarding.load_state()
    assert persisted is not None
    assert persisted["model"] == "Youssofal/Qwen3.6-27B-MTPLX-Optimized-Quality"


def test_returning_user_keeps_yes_no_prompt_without_app_settings(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "no-app.json"))
    onboarding.save_state(
        {
            "model": "mtplx/foo",
            "profile": "sustained",
            "max": False,
            "target": "pi",
        }
    )
    answers = iter([""])  # default Y on the legacy confirm
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_quickstart_flow(fresh=False)

    assert state is not None
    assert state["model"] == "mtplx/foo"


def test_quickstart_flow_offers_attach_when_daemon_running(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "attach.json"))
    from types import SimpleNamespace

    daemon = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        model="mtplx-test-model",
        owned_by_app=True,
    )
    monkeypatch.setattr(onboarding, "_detect_running_daemon", lambda: daemon)
    answers = iter(["1"])  # take the attach offer
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_quickstart_flow(fresh=False)

    assert state == {
        "attach": {
            "host": "127.0.0.1",
            "port": 8000,
            "model": "mtplx-test-model",
            "owned_by_app": True,
        }
    }


def test_quickstart_flow_attach_declined_continues_to_setup(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_QUICKSTART_STATE", str(tmp_path / "attach-no.json"))
    from types import SimpleNamespace

    daemon = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        model="mtplx-test-model",
        owned_by_app=False,
    )
    monkeypatch.setattr(onboarding, "_detect_running_daemon", lambda: daemon)
    # Decline attach (2), then walk model + mode + interface + companion.
    answers = iter(["2", "1", "1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    state = onboarding.run_quickstart_flow(fresh=False)

    assert state is not None
    assert "attach" not in state
    assert state["model"] == onboarding._verified_default_model()


def test_classify_scanned_model_verifies_local_inkling2_loop(tmp_path):
    model_dir = tmp_path / "Inkling-2-Mini-MTPLX-Bare-Speed"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Inkling2LoopForConditionalGeneration"],
                "model_type": "inkling2_loop",
                "mtp_config": {"num_hidden_layers": 2},
                "text_config": {
                    "model_type": "inkling2_loop_text",
                    "hidden_size": 2048,
                    "num_hidden_layers": 16,
                    "vocab_size": 151936,
                },
            }
        ),
        encoding="utf-8",
    )
    (model_dir / "mtplx_runtime.json").write_text(
        json.dumps(
            {
                "mtplx_version": "2.13.3",
                "arch_id": "inkling2-loop",
                "mtp_depth_max": 3,
                "recommended_profile": "turbo",
                "exactness_baseline": {"status": "passed", "greedy_match": True},
                "verified_on": {"platform": "apple-silicon"},
            }
        ),
        encoding="utf-8",
    )
    for name in (
        "model-00001-of-00004.safetensors",
        "model.safetensors.index.json",
        "hf_quant_config.json",
        "processor_config.json",
        "tokenizer.json",
        "chat_template.jinja",
        "mtp.safetensors",
    ):
        (model_dir / name).write_text("{}", encoding="utf-8")

    scanned = onboarding._classify_scanned_model(model_dir)
    assert scanned.tier == "verified"
    assert scanned.arch_id == "inkling2-loop"


def test_screen_mode_omits_burst_and_offers_three_choices(monkeypatch, capsys):
    captured: dict[str, object] = {}

    def fake_step_panel(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(onboarding, "_step_panel", fake_step_panel)
    answers = iter(["4", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))

    profile, max_mode = onboarding.screen_mode()

    assert (profile, max_mode) == ("sustained", False)
    options = captured["options"]
    assert [opt[0] for opt in options] == ["1", "2", "3"]
    titles = [opt[1] for opt in options]
    assert titles[0].startswith("Auto (recommended)")
    assert titles[1].startswith("Sustained")
    assert titles[2].startswith("Sustained Max")
    rendered = " ".join(str(item) for opt in options for item in opt)
    assert "Burst" not in rendered
    assert "performance-cold" not in rendered
    assert "Please type one of: 1, 2, 3" in capsys.readouterr().out


def test_screen_interface_offers_hermes_and_clean_dashboard_copy(monkeypatch):
    captured: dict[str, object] = {}

    def fake_step_panel(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(onboarding, "_step_panel", fake_step_panel)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "5")

    target = onboarding.screen_interface(host="127.0.0.1", port=8000)

    assert target == "hermes"
    options = captured["options"]
    assert [opt[0] for opt in options] == ["1", "2", "3", "4", "5", "6"]
    assert options[4][1] == "Connect to Hermes [coding agent]"
    assert "Hermes Agent" in options[4][2]
    assert "OpenCode, Hermes" in options[5][2]
    assert "hermes" in onboarding.DASHBOARD_COMPANION_TARGETS
    assert len(onboarding.DASHBOARD_COMPANION_TARGETS) == 4


def test_run_onboarding_can_select_hermes_with_and_without_dashboard(monkeypatch):
    answers_no_dash = iter(["1", "1", "5", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers_no_dash))
    state_no_dash = onboarding.run_onboarding_screens()
    assert state_no_dash["target"] == "hermes"
    assert state_no_dash["open_dashboard"] is False

    answers_with_dash = iter(["1", "1", "5", "1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers_with_dash))
    state_with_dash = onboarding.run_onboarding_screens()
    assert state_with_dash["target"] == "hermes"
    assert state_with_dash["open_dashboard"] is True


def test_step_numbers_consistent_across_onboarding_paths(monkeypatch):
    recorded: list[tuple[int, int]] = []
    optional_headings: list[str] = []
    real_step_panel = onboarding._step_panel
    real_choice_panel = onboarding._choice_panel

    def spy_step_panel(*, step, total, title, options):
        recorded.append((step, total))
        return real_step_panel(step=step, total=total, title=title, options=options)

    def spy_choice_panel(*, heading, options, intro=None, border_style="cyan"):
        if heading.startswith("Optional"):
            optional_headings.append(heading)
        return real_choice_panel(
            heading=heading, options=options, intro=intro, border_style=border_style
        )

    monkeypatch.setattr(onboarding, "_step_panel", spy_step_panel)
    monkeypatch.setattr(onboarding, "_choice_panel", spy_choice_panel)

    # Full wizard to a server target (3 numbered steps + Optional dashboard companion)
    answers = iter(["1", "1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    onboarding.run_onboarding_screens()
    assert recorded == [(1, 3), (2, 3), (3, 3)]
    assert len(optional_headings) == 1 and "Optional" in optional_headings[0]

    # Wizard with --no-open-dashboard override (3 steps, no optional prompt)
    recorded.clear()
    optional_headings.clear()
    answers = iter(["1", "1", "1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    onboarding.run_onboarding_screens(open_dashboard_override=False)
    assert recorded == [(1, 3), (2, 3), (3, 3)]
    assert optional_headings == []

    # Wizard picking terminal skips optional dashboard prompt while keeping clean 1..3 of 3
    recorded.clear()
    optional_headings.clear()
    answers = iter(["1", "1", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    onboarding.run_onboarding_screens()
    assert recorded == [(1, 3), (2, 3), (3, 3)]
    assert optional_headings == []

    # Serve onboarding opening browser chat (3 numbered steps + Optional dashboard)
    recorded.clear()
    optional_headings.clear()
    answers = iter(["1", "1", "2", "2"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    onboarding.run_serve_onboarding_screens()
    assert recorded == [(1, 3), (2, 3), (3, 3)]
    assert len(optional_headings) == 1 and "Optional" in optional_headings[0]

    # Serve onboarding API server only (3 numbered steps, no optional prompt)
    recorded.clear()
    optional_headings.clear()
    answers = iter(["1", "1", "1"])
    monkeypatch.setattr(builtins, "input", lambda _prompt="": next(answers))
    onboarding.run_serve_onboarding_screens()
    assert recorded == [(1, 3), (2, 3), (3, 3)]
    assert optional_headings == []


def test_screen_tuning_offer_defaults_to_skip_and_omits_duplicate_step_number(monkeypatch):
    panels: list[dict[str, object]] = []

    def fake_choice_panel(**kwargs):
        panels.append(kwargs)

    monkeypatch.setattr(onboarding, "_choice_panel", fake_choice_panel)
    prompts: list[str] = []

    def enter_only(prompt: str = "") -> str:
        prompts.append(prompt)
        return ""

    monkeypatch.setattr(builtins, "input", enter_only)

    assert onboarding.screen_tuning_offer() is False
    assert len(panels) == 1
    heading = str(panels[0]["heading"])
    assert "Step " not in heading
    assert "Optional" in heading
    options = panels[0]["options"]
    assert [opt[0] for opt in options] == ["1", "2"]
    assert "Skip tuning and start chatting right away" in options[0][1]
    assert "Run quick tuning (~2-3 min, ramps fans)" in options[1][1]
    assert prompts == ["  Type 1-2 and press Enter [default 1]: "]

    monkeypatch.setattr(builtins, "input", lambda _prompt="": "2")
    assert onboarding.screen_tuning_offer() is True


def test_prompt_choice_and_yes_no_formatting(monkeypatch):
    choice_prompts: list[str] = []

    def capture_choice(prompt: str = "") -> str:
        choice_prompts.append(prompt)
        return ""

    monkeypatch.setattr(builtins, "input", capture_choice)
    assert onboarding._prompt_choice("Select", ["1", "2", "3"], default="1") == "1"
    assert choice_prompts == ["  Type 1-3 and press Enter [default 1]: "]

    yn_prompts: list[str] = []

    def capture_yn(prompt: str = "") -> str:
        yn_prompts.append(prompt)
        return ""

    monkeypatch.setattr(builtins, "input", capture_yn)
    assert onboarding._prompt_yes_no("Use the same configuration?", default=True) is True
    assert yn_prompts == ["  Use the same configuration? [Y/n] "]

