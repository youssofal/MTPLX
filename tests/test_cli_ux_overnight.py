"""Overnight CLI UX & cross-surface parity tests (2026-12-05).

Covers:
1. Shared cross-surface settings.json contract (hidden_models, model_order, overdrive_mode)
   with atomic writes and preservation of unknown macOS app keys.
2. Model Manager CLI parity (`mtplx models`, `list`, `hide`, `unhide`, `reorder`,
   `delete`/`rm`) including path-traversal guards, non-TTY confirmation safety,
   `--dry-run`, `--all`, `--json`, and settings cleanup on delete.
3. Experimental Overdrive Mode CLI parity (`--overdrive {off,balanced,max}` on
   `mtplx serve` and `mtplx start`, settings.json inheritance, explicit override,
   subprocess argv & MTPLX_OVERDRIVE_MODE forwarding, and `mtplx status` `/health`
   overdrive telemetry).
4. Coding-agent & non-TTY ergonomics (pure parseable JSON with zero ANSI or banner
   noise on both success and error paths; clean non-TTY degradation).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import app_settings, cli
from mtplx.commands import public

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _make_cached_model(cache_dir: Path, folder_name: str, payload_bytes: bytes = b"weights") -> Path:
    model_dir = cache_dir / folder_name
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text('{"model_type": "qwen3_next"}\n', encoding="utf-8")
    (model_dir / "weights.bin").write_bytes(payload_bytes)
    return model_dir


def _write_settings(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


class _HealthStubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *_args) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        payload = getattr(self.server, "health_payload", {"ok": True})
        if self.path == "/health":
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)


@contextlib.contextmanager
def _stub_health_server(health_payload: dict):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HealthStubHandler)
    server.health_payload = dict(health_payload)  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# 1. Shared cross-surface settings.json helpers (mtplx/app_settings.py)
# ---------------------------------------------------------------------------


def test_app_settings_reads_normalizes_and_fails_closed(tmp_path: Path) -> None:
    settings_file = _write_settings(
        tmp_path / "settings.json",
        {
            "port": 8000,
            "hidden_models": ["  alpha  ", "", 42, "alpha", "beta"],
            "model_order": ["beta", "  ", "alpha", "beta", None],
            "overdrive_mode": "  BALANCED ",
            "custom_unknown_key": {"nested": [1, 2, 3]},
        },
    )

    loaded = app_settings.read_app_settings(settings_file)
    assert loaded is not None
    assert loaded.hidden_models == ("alpha", "beta")
    assert loaded.model_order == ("beta", "alpha")
    assert loaded.overdrive_mode == "balanced"
    assert app_settings.read_hidden_models(settings_file) == ["alpha", "beta"]
    assert app_settings.read_model_order(settings_file) == ["beta", "alpha"]
    assert app_settings.read_overdrive_mode(settings_file) == "balanced"

    # Unknown / malformed overdrive_mode fails closed to "off".
    bad_mode = _write_settings(
        tmp_path / "bad_mode.json",
        {"overdrive_mode": "extreme-turbo", "hidden_models": "not-a-list"},
    )
    loaded_bad = app_settings.read_app_settings(bad_mode)
    assert loaded_bad is not None
    assert loaded_bad.overdrive_mode == "off"
    assert loaded_bad.hidden_models == ()
    assert loaded_bad.model_order == ()


def test_app_settings_atomic_write_preserves_unknown_keys_and_refuses_corrupt(
    tmp_path: Path,
) -> None:
    settings_file = _write_settings(
        tmp_path / "settings.json",
        {
            "model": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "port": 18083,
            "fan_mode": "smart",
            "custom_models": [{"id": "custom-acme--m1"}],
            "unknown_future_flag": True,
        },
    )

    written_hidden = app_settings.write_hidden_models(
        ["qwen35-4b-optimized-speed", "qwen35-4b-optimized-speed", " "],
        path=settings_file,
    )
    assert written_hidden == ["qwen35-4b-optimized-speed"]
    written_order = app_settings.write_model_order(
        ["qwen38-27b-optimized-speed", "acme/m1"],
        path=settings_file,
    )
    assert written_order == ["qwen38-27b-optimized-speed", "acme/m1"]
    written_mode = app_settings.write_overdrive_mode("max", path=settings_file)
    assert written_mode == "max"

    raw = json.loads(settings_file.read_text(encoding="utf-8"))
    assert raw["model"] == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
    assert raw["port"] == 18083
    assert raw["fan_mode"] == "smart"
    assert raw["custom_models"] == [{"id": "custom-acme--m1"}]
    assert raw["unknown_future_flag"] is True
    assert raw["hidden_models"] == ["qwen35-4b-optimized-speed"]
    assert raw["model_order"] == ["qwen38-27b-optimized-speed", "acme/m1"]
    assert raw["overdrive_mode"] == "max"
    # No leftover temporary files.
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]

    # Invalid overdrive_mode rejected strictly on write.
    with pytest.raises(ValueError, match="invalid overdrive mode"):
        app_settings.write_overdrive_mode("ludicrous", path=settings_file)

    # Corrupted settings file is never silently overwritten.
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        app_settings.write_hidden_models(["a"], path=corrupt)
    assert corrupt.read_text(encoding="utf-8") == "{not valid json"


def test_remove_model_from_settings_is_noop_when_missing_and_cleans_aliases(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "does-not-exist.json"
    noop = app_settings.remove_model_from_settings(["acme/m1"], path=missing)
    assert noop["updated"] is False
    assert not missing.exists()

    settings_file = _write_settings(
        tmp_path / "settings.json",
        {
            "port": 8000,
            "hidden_models": ["acme--m1", "other/m2"],
            "model_order": ["acme/m1", "other/m2"],
        },
    )
    cleaned = app_settings.remove_model_from_settings(["acme/m1"], path=settings_file)
    assert cleaned["updated"] is True
    assert cleaned["removed_from_hidden"] == ["acme--m1"]
    assert cleaned["removed_from_order"] == ["acme/m1"]
    raw = json.loads(settings_file.read_text(encoding="utf-8"))
    assert raw["port"] == 8000
    assert raw["hidden_models"] == ["other/m2"]
    assert raw["model_order"] == ["other/m2"]


# ---------------------------------------------------------------------------
# 2. Model Manager CLI parity (`mtplx models` subcommands & `mtplx remove`)
# ---------------------------------------------------------------------------


def test_models_list_respects_order_hidden_all_and_json_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "models"
    settings_file = tmp_path / "settings.json"
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(settings_file))
    _make_cached_model(cache, "acme--alpha", b"1111")
    _make_cached_model(cache, "acme--beta", b"222222")
    _make_cached_model(cache, "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed", b"33333333")

    _write_settings(
        settings_file,
        {
            "port": 8000,
            "hidden_models": ["acme/alpha"],
            "model_order": ["qwen38-27b-optimized-speed", "acme/beta"],
        },
    )

    # Default JSON list hides hidden models and follows model_order.
    rc = cli.main(["models", "--cache-dir", str(cache), "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert not ANSI_RE.search(out)
    payload = json.loads(out)
    assert payload["hidden_count"] == 1
    assert payload["showing_all"] is False
    ids = [m["id"] for m in payload["models"]]
    assert ids == ["qwen38-27b-optimized-speed", "acme/beta"]
    for idx, row in enumerate(payload["models"]):
        for key in ("id", "name", "path", "size_bytes", "hidden", "order_index"):
            assert key in row
        assert row["hidden"] is False
        assert row["order_index"] == idx
        assert row["size_bytes"] > 0

    # `models list --all --json` includes hidden models marked hidden=True.
    rc_all = cli.main(["models", "list", "--all", "--cache-dir", str(cache), "--json"])
    assert rc_all == 0
    payload_all = json.loads(capsys.readouterr().out)
    assert payload_all["showing_all"] is True
    assert [m["id"] for m in payload_all["models"]] == [
        "qwen38-27b-optimized-speed",
        "acme/beta",
        "acme/alpha",
    ]
    by_id = {m["id"]: m for m in payload_all["models"]}
    assert by_id["acme/alpha"]["hidden"] is True
    assert by_id["acme/alpha"]["order_index"] is None

    # Default human output hides alpha and prints footer note; --all marks [hidden].
    rc_human = cli.main(["models", "--cache-dir", str(cache)])
    assert rc_human == 0
    human_out = capsys.readouterr().out
    assert "acme/alpha" not in human_out
    assert "1 hidden — pass --all to show" in human_out

    rc_human_all = cli.main(["models", "--all", "--cache-dir", str(cache)])
    assert rc_human_all == 0
    human_all_out = capsys.readouterr().out
    assert "acme/alpha" in human_all_out
    assert "[hidden]" in human_all_out


def test_models_hide_unhide_and_reorder_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "models"
    settings_file = _write_settings(
        tmp_path / "settings.json",
        {"port": 8000, "preserve_me": "yes"},
    )
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(settings_file))
    _make_cached_model(cache, "acme--alpha")
    _make_cached_model(cache, "acme--beta")
    _make_cached_model(cache, "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed")

    # Hide by short basename ("alpha")
    rc = cli.main(["models", "hide", "alpha", "--cache-dir", str(cache), "--json"])
    assert rc == 0
    hide_out = json.loads(capsys.readouterr().out)
    assert hide_out["id"] == "acme/alpha"
    assert hide_out["hidden"] is True
    assert hide_out["already_hidden"] is False
    assert json.loads(settings_file.read_text(encoding="utf-8"))["preserve_me"] == "yes"

    # Hide by catalog id alias or basename
    rc_cat = cli.main(
        ["models", "hide", "Qwen3.8-27B-MTPLX-Optimized-Speed", "--cache-dir", str(cache), "--json"]
    )
    assert rc_cat == 0
    cat_out = json.loads(capsys.readouterr().out)
    assert cat_out["id"] == "qwen38-27b-optimized-speed"

    # Hide unknown model -> non-zero + suggestion + pure JSON
    rc_bad = cli.main(["models", "hide", "alphx", "--cache-dir", str(cache), "--json"])
    assert rc_bad == 1
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_out["error"] == "model_not_found"
    assert "acme/alpha" in bad_out["suggestions"]

    # Unhide by directory slug ("acme--alpha")
    rc_unhide = cli.main(["models", "unhide", "acme--alpha", "--cache-dir", str(cache), "--json"])
    assert rc_unhide == 0
    unhide_out = json.loads(capsys.readouterr().out)
    assert unhide_out["id"] == "acme/alpha"
    assert unhide_out["was_hidden"] is True
    assert "acme/alpha" not in unhide_out["hidden_models"]

    # Reorder models using mixed slug/catalog/basename selectors
    rc_reorder = cli.main(
        [
            "models",
            "reorder",
            "beta",
            "qwen38-27b-optimized-speed",
            "acme--alpha",
            "--cache-dir",
            str(cache),
            "--json",
        ]
    )
    assert rc_reorder == 0
    reorder_out = json.loads(capsys.readouterr().out)
    assert reorder_out["model_order"] == [
        "acme/beta",
        "qwen38-27b-optimized-speed",
        "acme/alpha",
    ]

    # Reorder with a bad model fails atomically without changing settings.json
    rc_reorder_bad = cli.main(
        ["models", "reorder", "beta", "nope-missing", "--cache-dir", str(cache), "--json"]
    )
    assert rc_reorder_bad == 1
    assert json.loads(capsys.readouterr().out)["error"] == "model_not_found"
    assert app_settings.read_model_order(settings_file) == [
        "acme/beta",
        "qwen38-27b-optimized-speed",
        "acme/alpha",
    ]

    # Reorder --reset clears custom order
    rc_reset = cli.main(["models", "reorder", "--reset", "--json"])
    assert rc_reset == 0
    reset_out = json.loads(capsys.readouterr().out)
    assert reset_out["reset"] is True
    assert reset_out["model_order"] == []
    assert app_settings.read_model_order(settings_file) == []

    # Invalid reorder combinations return exit 2 with clean JSON
    assert cli.main(["models", "reorder", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_arguments"
    assert cli.main(["models", "reorder", "--reset", "beta", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_arguments"


def test_models_delete_safety_dry_run_confirmation_and_settings_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outside = tmp_path / "outside-secret"
    outside.mkdir()
    secret_file = outside / "keep.txt"
    secret_file.write_text("do not delete", encoding="utf-8")

    cache = tmp_path / "models"
    target = _make_cached_model(cache, "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed", b"abcde")
    other = _make_cached_model(cache, "acme--keep-me", b"xyz")

    settings_file = _write_settings(
        tmp_path / "settings.json",
        {
            "port": 8000,
            "hidden_models": ["qwen38-27b-optimized-speed", "acme/keep-me"],
            "model_order": ["qwen38-27b-optimized-speed", "acme/keep-me"],
        },
    )
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(settings_file))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)

    # 1. Path traversal attempts are strictly refused even with --yes!
    for bad_ref in ("..", "../outside-secret", str(outside), "../../etc/passwd"):
        rc = cli.main(
            ["models", "delete", bad_ref, "--yes", "--cache-dir", str(cache), "--json"]
        )
        assert rc == 2
        err_payload = json.loads(capsys.readouterr().out)
        assert err_payload["error"] == "remove failed"
        assert secret_file.exists()
        assert target.exists()

    # 2. Non-TTY without --yes never calls input() and emits JSON confirmation_required.
    monkeypatch.setattr(
        "builtins.input",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not prompt in non-TTY")),
    )
    rc_no_yes = cli.main(
        ["models", "delete", "qwen38-27b-optimized-speed", "--cache-dir", str(cache), "--json"]
    )
    assert rc_no_yes == 1
    no_yes_payload = json.loads(capsys.readouterr().out)
    assert no_yes_payload["error"] == "confirmation_required"
    assert no_yes_payload["removed"] is False
    assert target.exists()

    # 3. --dry-run previews deletion & settings cleanup without touching disk or settings.json.
    rc_dry = cli.main(
        [
            "models",
            "delete",
            "qwen38-27b-optimized-speed",
            "--dry-run",
            "--cache-dir",
            str(cache),
            "--json",
        ]
    )
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["dry_run"] is True
    assert dry_payload["would_remove"] is True
    assert dry_payload["removed"] is False
    assert dry_payload["settings_cleanup"]["would_update"] is True
    assert "qwen38-27b-optimized-speed" in dry_payload["settings_cleanup"]["would_remove_from_hidden"]
    assert target.exists()
    assert "qwen38-27b-optimized-speed" in app_settings.read_hidden_models(settings_file)

    # 4. Alias `rm` with `-y` deletes target and cleans both hidden_models and model_order.
    rc_del = cli.main(
        [
            "models",
            "rm",
            "qwen38-27b-optimized-speed",
            "-y",
            "--cache-dir",
            str(cache),
            "--json",
        ]
    )
    assert rc_del == 0
    del_payload = json.loads(capsys.readouterr().out)
    assert del_payload["removed"] is True
    assert del_payload["id"] == "qwen38-27b-optimized-speed"
    assert del_payload["settings_cleanup"]["updated"] is True
    assert not target.exists()
    assert other.exists()
    assert secret_file.exists()
    raw_after = json.loads(settings_file.read_text(encoding="utf-8"))
    assert raw_after["port"] == 8000
    assert raw_after["hidden_models"] == ["acme/keep-me"]
    assert raw_after["model_order"] == ["acme/keep-me"]


# ---------------------------------------------------------------------------
# 3. Experimental Overdrive Mode CLI parity
# ---------------------------------------------------------------------------


def test_overdrive_help_is_clearly_labeled_experimental() -> None:
    parser = cli.build_parser()
    sub_actions = [a for a in parser._actions if isinstance(a, cli.argparse._SubParsersAction)]
    choices = sub_actions[0].choices
    serve_help = choices["serve"].format_help()
    start_help = choices["start"].format_help()
    assert "--overdrive" in serve_help
    assert "orthogonal to --s-mode" in serve_help
    assert "--overdrive" in start_help
    assert "orthogonal to --s-mode" in start_help


def test_serve_overdrive_defaults_settings_inheritance_and_cli_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(settings_file))
    monkeypatch.delenv("MTPLX_OVERDRIVE_MODE", raising=False)
    monkeypatch.setattr(
        public, "_resolve_runtime_model_path", lambda *_a, **_k: ("/models/stub", None)
    )
    monkeypatch.setattr(
        public, "_model_gate", lambda *_a, **_k: ({"compatibility": {}}, None)
    )

    def _run_serve(argv: list[str]) -> dict:
        rc = cli.main(["serve", "--model", "/models/stub", "--dry-run", "--json", *argv])
        assert rc == 0
        out = capsys.readouterr().out
        assert not ANSI_RE.search(out)
        return json.loads(out)

    # Untouched default -> OFF, no --overdrive flag, no env var
    default_payload = _run_serve([])
    assert default_payload["overdrive_mode"] == "off"
    assert "--overdrive" not in default_payload["argv"]
    assert "MTPLX_OVERDRIVE_MODE" not in default_payload["env"]

    # Inherit from settings.json ("balanced")
    _write_settings(settings_file, {"overdrive_mode": "balanced"})
    inherited_payload = _run_serve([])
    assert inherited_payload["overdrive_mode"] == "balanced"
    assert inherited_payload["argv"][inherited_payload["argv"].index("--overdrive") + 1] == "balanced"
    assert inherited_payload["env"]["MTPLX_OVERDRIVE_MODE"] == "balanced"

    # Explicit --overdrive max overrides settings.json
    max_payload = _run_serve(["--overdrive", "max"])
    assert max_payload["overdrive_mode"] == "max"
    assert max_payload["argv"][max_payload["argv"].index("--overdrive") + 1] == "max"
    assert max_payload["env"]["MTPLX_OVERDRIVE_MODE"] == "max"

    # Explicit --overdrive off overrides settings.json AND clears inherited env
    monkeypatch.setenv("MTPLX_OVERDRIVE_MODE", "max")
    off_payload = _run_serve(["--overdrive", "off"])
    assert off_payload["overdrive_mode"] == "off"
    assert "--overdrive" not in off_payload["argv"]
    assert "MTPLX_OVERDRIVE_MODE" not in off_payload["env"]


def test_start_overdrive_dry_run_and_server_policy_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(settings_file))
    _write_settings(settings_file, {"overdrive_mode": "balanced"})

    rc = cli.main(
        [
            "start",
            "opencode",
            "--model",
            "/tmp/nonexistent-stub",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["overdrive_mode"] == "balanced"
    assert "--overdrive balanced" in payload["opencode"]["server_command"]

    # _with_server_policy_args forwards explicit overdrive attr from start -> serve
    src = SimpleNamespace(overdrive="max", _cli_flags={"overdrive"})
    dst = SimpleNamespace()
    public._with_server_policy_args(dst, src)
    assert dst.overdrive == "max"


def test_status_surfaces_overdrive_telemetry_and_handles_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    overdrive_health = {
        "ok": True,
        "model": "stub-model",
        "overdrive": {
            "mode": "max",
            "active_tier": "mid",
            "gpu_freq_mhz": 1398.0,
            "die_temp_c": 74.5,
            "fan_rpm": 4200,
            "thermal_guard_state": "step_down_mid",
            "chassis_class": "macbook_pro",
            "supported": True,
        },
    }
    with _stub_health_server(overdrive_health) as port:
        rc_json = cli.main(
            [
                "status",
                "--port",
                str(port),
                "--model-cache",
                str(tmp_path / "empty-cache"),
                "--json",
            ]
        )
        assert rc_json == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["overdrive"]["mode"] == "max"
        assert payload["overdrive"]["active_tier"] == "mid"
        assert payload["overdrive"]["gpu_freq_mhz"] == 1398.0

        rc_human = cli.main(
            [
                "status",
                "--port",
                str(port),
                "--model-cache",
                str(tmp_path / "empty-cache"),
            ]
        )
        assert rc_human == 0
        human_out = capsys.readouterr().out
        assert "overdrive (experimental): max" in human_out
        assert "active=mid" in human_out
        assert "1398 MHz" in human_out
        assert "74.5 C" in human_out
        assert "4200 RPM" in human_out
        assert "guard=step down mid" in human_out

    # Without overdrive object in /health -> does not break and omits overdrive line
    with _stub_health_server({"ok": True, "model": "stub-model"}) as port_no_od:
        rc_absent = cli.main(
            [
                "status",
                "--port",
                str(port_no_od),
                "--model-cache",
                str(tmp_path / "empty-cache"),
                "--json",
            ]
        )
        assert rc_absent == 0
        absent_payload = json.loads(capsys.readouterr().out)
        assert "overdrive" not in absent_payload

        rc_absent_human = cli.main(
            [
                "status",
                "--port",
                str(port_no_od),
                "--model-cache",
                str(tmp_path / "empty-cache"),
            ]
        )
        assert rc_absent_human == 0
        assert "overdrive (experimental):" not in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 4. Agent & non-TTY ergonomics (pure JSON error envelopes, zero ANSI/banner)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "argv,expected_rc",
    [
        (["serve", "--model", "/tmp/mtplx-missing-model-xyz", "--json"], 1),
        (["serve", "--jit", "--dry-run", "--json"], 2),
        (["serve", "--depth", "99", "--json"], 2),
        (["serve", "--generation-mode", "mtp", "--no-load-mtp", "--json"], 2),
        (["inspect", "--json"], 2),
        (["bogus-command-xyz", "--json"], 2),
        (["start", "badtarget", "--json"], 2),
    ],
)
def test_agent_json_error_envelopes_are_pure_json_without_ansi(
    argv: list[str], expected_rc: int
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(
        [sys.executable, "-m", "mtplx.cli", *argv],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert proc.returncode == expected_rc, (proc.stdout, proc.stderr)
    assert not ANSI_RE.search(proc.stdout)
    assert not ANSI_RE.search(proc.stderr)
    assert "███╗" not in proc.stdout
    payload = json.loads(proc.stdout)
    assert isinstance(payload, dict)
    assert "error" in payload


def test_non_tty_help_and_serve_banner_omit_ascii_art_and_ansi(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys.stdout, "isatty", lambda: False)
    assert cli.main(["--help"]) == 0
    help_out = capsys.readouterr().out
    assert "███╗" not in help_out
    assert not ANSI_RE.search(help_out)
    assert "Start & Serve" in help_out
    assert "List, hide, reorder, update, or delete local models" in help_out

    args = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        profile="turbo",
        warmup_tokens=16,
        model_id="stub-model",
        model="/tmp/stub",
        api_key=None,
        max=False,
        overdrive="balanced",
    )
    public._print_serve_start_banner(args)
    banner_out = capsys.readouterr().out
    assert "███╗" not in banner_out
    assert "╭─" not in banner_out
    assert not ANSI_RE.search(banner_out)
    assert "Overdrive  balanced (experimental)" in banner_out
    assert "switch models:" in banner_out


def test_models_delete_tty_prompt_and_symlink_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "models"
    model = _make_cached_model(cache, "acme--tty-model", b"hello")
    external = tmp_path / "external-target"
    external.mkdir()
    marker = external / "safe.txt"
    marker.write_text("must survive", encoding="utf-8")
    link = cache / "acme--linked"
    link.symlink_to(external)

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *_a: "n")
    assert cli.main(["models", "delete", "acme/tty-model", "--cache-dir", str(cache)]) == 1
    assert model.exists()
    capsys.readouterr()

    monkeypatch.setattr("builtins.input", lambda *_a: "y")
    assert cli.main(["models", "delete", "acme/tty-model", "--cache-dir", str(cache)]) == 0
    assert not model.exists()
    capsys.readouterr()

    # Deleting a symlink inside cache unlinks the link only; external directory stays intact.
    assert (
        cli.main(
            ["models", "delete", "acme--linked", "-y", "--cache-dir", str(cache), "--json"]
        )
        == 0
    )
    res = json.loads(capsys.readouterr().out)
    assert res["removed"] is True
    assert not link.is_symlink()
    assert marker.read_text(encoding="utf-8") == "must survive"


def test_models_app_synthetic_ids_and_unhide_uninstalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cache = tmp_path / "models"
    _make_cached_model(cache, "acme--custom_pack")
    settings_file = _write_settings(
        tmp_path / "settings.json",
        {
            "hidden_models": ["custom-acme--custom-pack", "unplugged-drive-model"],
            "model_order": ["custom-acme--custom-pack"],
        },
    )
    monkeypatch.setenv("MTPLX_APP_SETTINGS_PATH", str(settings_file))

    assert cli.main(["models", "--all", "--cache-dir", str(cache), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["models"]) == 1
    row = payload["models"][0]
    assert row["id"] == "acme/custom_pack"
    assert row["hidden"] is True
    assert row["order_index"] == 0

    # Unhide an uninstalled/unplugged hidden id succeeds cleanly.
    assert (
        cli.main(
            ["models", "unhide", "unplugged-drive-model", "--cache-dir", str(cache), "--json"]
        )
        == 0
    )
    unhide_res = json.loads(capsys.readouterr().out)
    assert unhide_res["was_hidden"] is True
    assert "unplugged-drive-model" not in app_settings.read_hidden_models(settings_file)


def test_status_overdrive_unsupported_and_serve_json_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    unsupported_health = {
        "ok": True,
        "model": "stub",
        "overdrive": {
            "mode": "balanced",
            "supported": False,
            "reason": "fanless chassis",
        },
    }
    with _stub_health_server(unsupported_health) as port:
        assert (
            cli.main(
                [
                    "status",
                    "--port",
                    str(port),
                    "--model-cache",
                    str(tmp_path / "empty"),
                ]
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "overdrive (experimental): unsupported (fanless chassis)" in out

    # Serve port-busy with --json emits pure JSON (zero banner noise).
    monkeypatch.setattr(public, "_port_is_busy", lambda *_a, **_k: True)
    monkeypatch.setattr(
        "mtplx.daemon_client.classify_port_occupant",
        lambda *_a, **_k: SimpleNamespace(kind="other"),
    )
    monkeypatch.setattr(
        "mtplx.daemon_client.port_busy_advice", lambda *_a, **_k: ["port busy"]
    )
    rc_busy = public.cmd_serve_public(
        SimpleNamespace(
            command="serve",
            model="models/stub",
            host="127.0.0.1",
            port=8000,
            profile="sustained",
            json=True,
            _cli_flags=set(),
        )
    )
    assert rc_busy == 2
    busy_payload = json.loads(capsys.readouterr().out)
    assert busy_payload["error"] == "port_in_use"
    assert busy_payload["port"] == 8000

    # Serve model-gate failure with --json emits pure JSON.
    monkeypatch.setattr(public, "_port_is_busy", lambda *_a, **_k: False)
    monkeypatch.setattr(
        public, "_resolve_runtime_model_path", lambda *_a, **_k: ("/models/bad", None)
    )
    monkeypatch.setattr(
        public,
        "_model_gate",
        lambda *_a, **_k: (
            {
                "model_dir": "/models/bad",
                "compatibility": {
                    "tier": "incompatible-architecture",
                    "can_run": False,
                    "exit_code": 4,
                    "message": "unsupported arch",
                },
            },
            4,
        ),
    )
    rc_gate = public.cmd_serve_public(
        SimpleNamespace(
            command="serve",
            model="/models/bad",
            host="127.0.0.1",
            port=8000,
            profile="sustained",
            dry_run=True,
            json=True,
            _cli_flags=set(),
        )
    )
    assert rc_gate == 4
    gate_payload = json.loads(capsys.readouterr().out)
    assert gate_payload["error"] == "model failed MTPLX compatibility gate"


def test_help_flags_surfaces_overdrive_and_models_subcommands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["help", "flags"]) == 0
    out = capsys.readouterr().out
    assert "==SUPPRESS==" not in out
    assert "--overdrive" in out
    assert "models delete" in out
    assert "models hide" in out
    assert "models reorder" in out


def test_pi_attach_existing_entry_syncs_window_and_live_vision_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Astra C2 R2 P1 #6: Attaching an existing Pi entry with input=['text', 'image']
    to a live server reporting vision.enabled=false MUST update BOTH contextWindow
    (98304 -> 131072) AND input (['text', 'image'] -> ['text']) rather than
    returning early before syncing live_vision."""
    from mtplx.pi import pi_request_policy_extension_path, write_pi_models_config

    pi_path = tmp_path / "pi" / "models.json"
    monkeypatch.setenv("MTPLX_PI_MODELS_JSON", str(pi_path))
    model_id = "mtplx-qwen35-9b"
    base_url = "http://127.0.0.1:8000/v1"

    # Pre-existing Pi entry: contextWindow=98304, input=['text', 'image'].
    write_pi_models_config(
        base_url=base_url,
        model_id=model_id,
        context_window=98_304,
        vision=True,
        path=pi_path,
        keep_window=False,
    )
    before = json.loads(pi_path.read_text(encoding="utf-8"))["providers"]["mtplx"]["models"][0]
    assert before["contextWindow"] == 98_304
    assert before["maxTokens"] == 98_304
    assert before["input"] == ["text", "image"]

    attach_args = SimpleNamespace(
        host="127.0.0.1",
        port=8000,
        api_key=None,
        model_id=model_id,
    )

    # 1. Exact Astra probe: existing Pi entry attaches to server with window=131072, vision.enabled=false.
    public._quickstart_attach_client(
        "pi",
        attach_args,
        {
            "ok": True,
            "model": model_id,
            "execution_window": {"tokens": 131_072, "basis": "machine_fit"},
            "vision": {"enabled": False},
        },
        model_id=model_id,
    )
    after = json.loads(pi_path.read_text(encoding="utf-8"))["providers"]["mtplx"]["models"][0]
    assert after["contextWindow"] == 131_072
    assert after["maxTokens"] == 131_072
    assert after["input"] == ["text"]
    ext_text = pi_request_policy_extension_path(pi_path).read_text(encoding="utf-8")
    assert "const mtplxPiInjectedDefaultMaxTokens = 131072;" in ext_text
    assert "Pi window set to the 131,072 tokens this server serves." in capsys.readouterr().out

    # 2. Live server reports vision.enabled=true with NO execution_window (window <= 0):
    #    must still sync input -> ['text', 'image'] without clobbering contextWindow or extension.
    public._quickstart_attach_client(
        "pi",
        attach_args,
        {
            "ok": True,
            "model": model_id,
            "vision": {"enabled": True},
        },
        model_id=model_id,
    )
    after_vision_on = json.loads(pi_path.read_text(encoding="utf-8"))["providers"]["mtplx"]["models"][0]
    assert after_vision_on["contextWindow"] == 131_072
    assert after_vision_on["maxTokens"] == 131_072
    assert after_vision_on["input"] == ["text", "image"]
    ext_after = pi_request_policy_extension_path(pi_path).read_text(encoding="utf-8")
    assert "const mtplxPiInjectedDefaultMaxTokens = 131072;" in ext_after
    assert "0 tokens" not in capsys.readouterr().out

    # 3. Live server reports vision.enabled=false with window <= 0: drops 'image' cleanly.
    public._quickstart_attach_client(
        "pi",
        attach_args,
        {
            "ok": True,
            "model": model_id,
            "execution_window": {"tokens": 0},
            "vision": {"enabled": False},
        },
        model_id=model_id,
    )
    after_vision_off = json.loads(pi_path.read_text(encoding="utf-8"))["providers"]["mtplx"]["models"][0]
    assert after_vision_off["contextWindow"] == 131_072
    assert after_vision_off["input"] == ["text"]
    capsys.readouterr()

    # 4. Live server omits 'vision' (unknown / None): preserves existing input unchanged.
    #    Restore ['text', 'image'] first, then attach with unknown vision.
    write_pi_models_config(
        base_url=base_url,
        model_id=model_id,
        context_window=131_072,
        vision=True,
        path=pi_path,
        keep_window=True,
    )
    public._quickstart_attach_client(
        "pi",
        attach_args,
        {
            "ok": True,
            "model": model_id,
            "execution_window": {"tokens": 65_536},
        },
        model_id=model_id,
    )
    after_unknown = json.loads(pi_path.read_text(encoding="utf-8"))["providers"]["mtplx"]["models"][0]
    assert after_unknown["contextWindow"] == 65_536
    assert after_unknown["input"] == ["text", "image"]
