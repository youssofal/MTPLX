from __future__ import annotations

import builtins
import contextlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import cli, config as mtplx_config, daemon_client, profiles
from mtplx.commands import public
from mtplx.constants import DEFAULT_RUNTIME_MODEL_DIR
from mtplx.default_models import DefaultModelSelection
from mtplx.model_catalog import CatalogModel
from mtplx.profiles import DEFAULT_PROFILE_NAME, QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID


class _AuthStubHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *_args) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802 - stdlib signature
        cfg = self.server.cfg  # type: ignore[attr-defined]
        expected = cfg.get("api_key")
        if expected:
            auth = self.headers.get("Authorization") or ""
            x_key = self.headers.get("X-API-Key") or ""
            if auth != f"Bearer {expected}" and x_key != expected:
                body = json.dumps(
                    {
                        "error": {
                            "message": "missing or invalid API key",
                            "type": "authentication_error",
                        }
                    }
                ).encode("utf-8")
                self.send_response(401)
                self.send_header("WWW-Authenticate", 'Bearer realm="mtplx"')
                self.send_header("X-MTPLX-Server", "1")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        if self.path == "/health":
            payload = {
                "ok": True,
                "model": cfg.get("model", "stub-model"),
                "profile": {"name": "turbo"},
            }
        elif self.path == "/metrics":
            payload = {
                "latest": {
                    "tok_s": 55.2,
                    "completion_tokens": 128,
                    "verify_ms_per_call": 18.4,
                    "cache_ratio": 0.9,
                }
            }
        elif self.path == "/v1/mtplx/explain":
            payload = {"lane": "turbo", "demotions": []}
        else:
            self.send_error(404)
            return
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@contextlib.contextmanager
def _stub_http_server(**cfg):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _AuthStubHandler)
    server.cfg = dict(cfg)  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# 1. --profile auto & config.toml profile = "auto"


def test_profile_auto_flag_and_config_do_not_defeat_turbo_promotion(tmp_path):
    assert profiles.resolve_profile_name("auto") == "sustained"
    assert profiles.is_auto_profile_name("auto") is True
    assert profiles.is_auto_profile_name("sustained") is False

    cfg = tmp_path / "config.toml"
    cfg.write_text('profile = "auto"\n', encoding="utf-8")
    loaded = mtplx_config.load_user_config(cfg)
    assert loaded.profile == "auto"

    # config.toml profile = "auto" promotes flagship to turbo without _profile_from_config.
    args_cfg = SimpleNamespace(
        command="serve",
        profile="sustained",
        model="models/Qwen3.8-27B-MTPLX-Optimized-Speed",
        model_id=QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        _cli_flags=set(),
        json=True,
    )
    mtplx_config.apply_user_config(args_cfg, config_path=cfg)
    assert getattr(args_cfg, "_profile_from_config", None) is None
    assert getattr(args_cfg, "_profile_auto_requested", False) is True
    assert public._resolved_default_profile_name(args_cfg) == "turbo"
    public._apply_model_default_profile(args_cfg, QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID)
    assert args_cfg.profile == "turbo"

    # CLI --profile auto (both raw and pre-canonicalized) overrides even a concrete config pin.
    pinned_cfg = tmp_path / "pinned.toml"
    pinned_cfg.write_text('profile = "stable"\n', encoding="utf-8")
    args_cli = SimpleNamespace(
        command="serve",
        profile="sustained",
        model="models/Qwen3.8-27B-MTPLX-Optimized-Speed",
        model_id=QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        _cli_flags={"profile"},
        _raw_argv=["serve", "--profile", "auto"],
        json=True,
    )
    mtplx_config.apply_user_config(args_cli, config_path=pinned_cfg)
    assert args_cli._profile_auto_requested is True
    assert public._bench_run_profile_name(args_cli, suite="flappy") == "turbo"
    public._apply_model_default_profile(args_cli, QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID)
    assert args_cli.profile == "turbo"

    # Non-flagship under --profile auto stays sustained.
    args_other = SimpleNamespace(
        command="serve",
        profile="auto",
        model="custom/other-model",
        model_id="other-model",
        _cli_flags={"profile"},
        json=True,
    )
    mtplx_config.apply_user_config(args_other, config_path=tmp_path / "missing.toml")
    public._apply_model_default_profile(args_other, "other-model")
    assert args_other.profile == DEFAULT_PROFILE_NAME

    # Concrete config.toml pin ("sustained") stays pinned and does not promote.
    sustained_cfg = tmp_path / "sustained.toml"
    sustained_cfg.write_text('profile = "sustained"\n', encoding="utf-8")
    args_pinned = SimpleNamespace(
        command="serve",
        profile="sustained",
        model="models/Qwen3.8-27B-MTPLX-Optimized-Speed",
        model_id=QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        _cli_flags=set(),
        json=True,
    )
    mtplx_config.apply_user_config(args_pinned, config_path=sustained_cfg)
    assert args_pinned._profile_from_config == str(sustained_cfg)
    assert args_pinned._profile_auto_requested is False
    public._apply_model_default_profile(args_pinned, QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID)
    assert args_pinned.profile == "sustained"


# 2. mtplx config set / unset / reset preserving comments & validating keys


def test_config_set_unset_reset_preserves_comments_and_validates_keys(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        "# Keep this header\n"
        'profile = "stable"\n'
        "temperature = 0.7\n"
        "\n"
        "[custom]\n"
        'note = "untouched"\n',
        encoding="utf-8",
    )

    assert (
        public.cmd_config_public(
            SimpleNamespace(config_action="set", key="profile", value="auto", config=str(cfg))
        )
        == 0
    )
    capsys.readouterr()
    text = cfg.read_text(encoding="utf-8")
    assert "# Keep this header" in text
    assert 'profile = "auto"' in text
    assert "temperature = 0.7" in text
    assert '[custom]\nnote = "untouched"' in text

    # Dry-run unset leaves file unchanged.
    assert (
        public.cmd_config_public(
            SimpleNamespace(config_action="unset", key="profile", config=str(cfg), dry_run=True)
        )
        == 0
    )
    capsys.readouterr()
    assert 'profile = "auto"' in cfg.read_text(encoding="utf-8")

    # Live unset removes only profile, preserving comments, temperature, and table.
    assert (
        public.cmd_config_public(
            SimpleNamespace(
                config_action="unset",
                key="profile",
                config=str(cfg),
                dry_run=False,
                json=True,
            )
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["removed"] == "profile"
    assert out["existed"] is True
    after_unset = cfg.read_text(encoding="utf-8")
    assert "profile =" not in after_unset
    assert "# Keep this header" in after_unset
    assert "temperature = 0.7" in after_unset
    assert '[custom]\nnote = "untouched"' in after_unset

    # Invalid key produces helpful error listing valid keys.
    with pytest.raises(SystemExit) as exc_info:
        public.cmd_config_public(
            SimpleNamespace(config_action="unset", key="not_a_key", config=str(cfg))
        )
    assert "must be one of:" in str(exc_info.value)
    assert "profile" in str(exc_info.value)

    # Reset deletes config file cleanly when confirmed with --yes.
    assert (
        public.cmd_config_public(
            SimpleNamespace(
                config_action="reset",
                config=str(cfg),
                dry_run=False,
                yes=True,
                json=True,
            )
        )
        == 0
    )
    reset_out = json.loads(capsys.readouterr().out)
    assert reset_out["reset"] is True
    assert reset_out["existed"] is True
    assert not cfg.exists()


# 3. Removed Swival / reference-vllm / debug hotpath / "hippo" + Law 4 scrub


def test_removed_legacy_targets_and_copy(capsys):
    assert "swival" not in public.QUICKSTART_TARGETS
    assert "swival" not in public._QUICKSTART_SPAWNING_TARGETS
    assert "swival" not in public._CLIENT_SERVER_TARGETS
    assert 18084 not in daemon_client.DAEMON_PROBE_PORTS
    for dead_name in (
        "_quickstart_swival_payload",
        "_quickstart_print_swival_handoff",
        "_quickstart_run_swival",
        "_cmd_bench_reference_vllm",
        "_ssh_command",
        "_hotpath_boundary_report",
        "_source_contains",
    ):
        assert not hasattr(public, dead_name)

    assert (
        public.cmd_quickstart_public(SimpleNamespace(target="swival", _cli_flags=set()))
        == 2
    )
    assert "unknown start target" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="unknown integration: swival"):
        public.cmd_integrate_public(
            SimpleNamespace(
                integration="swival",
                host="127.0.0.1",
                port=8000,
                api_key_env="MTPLX_API_KEY",
            )
        )

    with pytest.raises(SystemExit, match="unknown bench action: reference-vllm"):
        public.cmd_bench_public(SimpleNamespace(bench_action="reference-vllm"))

    with pytest.raises(SystemExit, match="unknown debug action: hotpath"):
        public.cmd_debug_public(SimpleNamespace(debug_action="hotpath"))

    public._quickstart_print_dashboard_handoff(
        SimpleNamespace(host="127.0.0.1", port=8000), runtime_model="models/test"
    )
    handoff = capsys.readouterr().out
    assert "hippo" not in handoff.lower()
    assert "Web UI, Pi, OpenCode, Hermes, OpenAI SDK" in handoff


def test_clean_room_law4_scrub():
    root = Path(__file__).resolve().parent.parent
    profiles_text = (root / "mtplx" / "profiles.py").read_text(encoding="utf-8")
    daemon_text = (root / "mtplx" / "daemon_client.py").read_text(encoding="utf-8")
    assert "oMLX PR #3244" not in profiles_text
    assert "dflash-port" not in profiles_text
    assert "swival" not in daemon_text.lower()
    assert "18084" not in daemon_text


# 4. _apply_backend_serve_defaults ("default-top-k") & _explicit_max_response_tokens ("max-tokens")


def test_backend_serve_defaults_respects_default_top_k_and_max_tokens_alias():
    args = SimpleNamespace(
        top_k=42,
        temperature=0.6,
        top_p=0.95,
        _cli_flags={"default-top-k"},
    )
    inspection = {"model_type": "qwen3_8", "family": "qwen3_8"}
    public._apply_backend_serve_defaults(args, inspection)
    assert args.top_k == 42

    serve_args = SimpleNamespace(
        command="serve", max_response_tokens=2048, _cli_flags={"max-tokens"}
    )
    assert public._explicit_max_response_tokens(serve_args) == 2048

    chat_args = SimpleNamespace(
        command="chat", max_response_tokens=2048, _cli_flags={"max-tokens"}
    )
    assert public._explicit_max_response_tokens(chat_args) is None


# 5. Hermes, OpenCode, and agent-client printed server_command flags


def test_printed_server_commands_avoid_duplicate_and_contradictory_flags():
    hermes_args = SimpleNamespace(
        host="127.0.0.1",
        port=18085,
        model="models/test",
        profile="turbo",
        scheduler_mode="continuous",
        batching_preset="agent",
        no_mtp=True,
        draft_temperature=0.5,
        draft_top_p=0.9,
        draft_top_k=10,
        adaptive_policy="streak",
        reasoning="off",
        reasoning_effort="high",
        _cli_flags={"scheduler-mode", "batching-preset", "reasoning", "reasoning-effort"},
    )
    hermes_cmd = public._quickstart_hermes_payload(hermes_args)["server_command"]
    assert hermes_cmd.count("--scheduler-mode") == 1
    assert hermes_cmd.count("--batching-preset") == 1
    assert "--draft-temperature" not in hermes_cmd
    assert "--adaptive-policy" not in hermes_cmd
    assert "--reasoning-effort" not in hermes_cmd

    opencode_cmd = public._quickstart_opencode_payload(hermes_args)["server_command"]
    assert "--depth" not in opencode_cmd
    assert "--adaptive-policy" not in opencode_cmd
    assert "--reasoning-effort" not in opencode_cmd

    agent_cmd = public._quickstart_agent_client_payload(
        hermes_args, client="claude-code"
    )["server_command"]
    assert agent_cmd.count("--scheduler-mode") == 1
    assert agent_cmd.count("--batching-preset") == 1


# 6. mtplx start --fresh --max does NOT skip onboarding


def test_start_fresh_with_max_runs_onboarding(monkeypatch):
    calls: list[dict] = []

    def fake_onboarding(**kwargs):
        calls.append(kwargs)
        return None

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr("mtplx.ui.onboarding.run_quickstart_flow", fake_onboarding)

    args = SimpleNamespace(
        target=None,
        fresh=True,
        max=True,
        _cli_flags={"fresh", "max"},
        host="127.0.0.1",
        port=8000,
    )
    assert public.cmd_quickstart_public(args) == 130
    assert len(calls) == 1 and calls[0]["fresh"] is True


# 7 & 8. setup, pull with model=None, and _quickstart_choose_model catalog picks


def test_setup_and_pull_default_to_selected_model(tmp_path, monkeypatch, capsys):
    fake_selection = DefaultModelSelection(
        model="FakeOrg/Default-27B",
        hf_model="FakeOrg/Default-27B",
        variant="speed",
        precision="4-bit",
        chip_generation="m4",
        chip="Apple M4 Max",
        reason="Default for 64 GiB",
        auto_selected=True,
        memory_gib=64.0,
    )
    monkeypatch.setattr(
        "mtplx.default_models.select_default_model", lambda: fake_selection
    )
    pulled: list[str] = []
    monkeypatch.setattr(
        "mtplx.hf_loader.pull_model",
        lambda model, **_kwargs: (pulled.append(model) or {"repo_id": model, "path": "/tmp/m", "size_bytes": 100}),
    )

    cfg = tmp_path / "setup.toml"
    rc = cli.main(["setup", "--config", str(cfg), "--json"])
    assert rc == 0
    setup_out = json.loads(capsys.readouterr().out)
    assert setup_out["model"] == "FakeOrg/Default-27B"
    assert setup_out["profile"]["name"] == "auto"
    assert all("quickstart" not in step for step in setup_out["next_steps"])
    assert mtplx_config.load_user_config(cfg).profile == "auto"

    # Re-running setup without --force reports already_configured with modern next_steps.
    rc_again = cli.main(["setup", "--config", str(cfg), "--json"])
    assert rc_again == 0
    again_out = json.loads(capsys.readouterr().out)
    assert again_out["status"] == "already_configured"
    assert "mtplx start --port 8000" in again_out["next_steps"]
    assert all("quickstart" not in step for step in again_out["next_steps"])

    pull_rc = public.cmd_pull_public(
        SimpleNamespace(model=None, cache_dir=None, revision=None, json=True)
    )
    assert pull_rc == 0
    assert pulled == ["FakeOrg/Default-27B"]


def test_quickstart_choose_model_uses_recommended_models(monkeypatch, capsys):
    fake_selection = DefaultModelSelection(
        model="FakeOrg/Primary",
        hf_model="FakeOrg/Primary",
        variant="speed",
        precision="4-bit",
        chip_generation="m4",
        chip="Apple M4 Max",
        reason="Default",
        auto_selected=True,
        memory_gib=64.0,
    )
    alt_pack = CatalogModel(
        id="alt-model",
        display_name="Hardware Catalog Pick",
        detail="Dynamic fit for this Mac.",
        hf_model_id="FakeOrg/AltCatalogPick",
        size_bytes=10_000,
        peak_memory_gib=20.0,
        recommended_tiers=frozenset({"modern"}),
    )
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(public, "_select_default_model_or_exit", lambda: fake_selection)
    monkeypatch.setattr(public, "_quickstart_current_model", lambda _args: "FakeOrg/Primary")
    monkeypatch.setattr("mtplx.model_catalog.recommended_models", lambda **_k: [alt_pack])
    monkeypatch.setattr("mtplx.default_models.catalog_model_ref", lambda pack: pack.hf_model_id)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "2")

    chosen, should_download = public._quickstart_choose_model(
        SimpleNamespace(command="start", download=False)
    )
    out = capsys.readouterr().out
    assert "Hardware Catalog Pick (Dynamic fit for this Mac.)" in out
    assert "Flat8 target with INT8 MTP sidecar" not in out
    assert chosen == "FakeOrg/AltCatalogPick"
    assert should_download is True


# 9. Doctor --deep, opencode reasoning_field, and --explain auth/port discovery


def test_doctor_deep_opencode_and_explain(tmp_path, monkeypatch, capsys):
    public._render_doctor_report(
        SimpleNamespace(deep=True, summary=False),
        {
            "diagnostics": {"checks": []},
            "deep": {
                "launchers": {"global_launcher": "/opt/homebrew/bin/mtplx"},
                "config": {"path": str(tmp_path / "config.toml")},
            },
        },
    )
    out = capsys.readouterr().out
    assert "launcher: /opt/homebrew/bin/mtplx" in out
    assert f"config: {tmp_path / 'config.toml'}" in out

    oc_path = tmp_path / "opencode.json"
    monkeypatch.setattr("mtplx.opencode.opencode_config_path", lambda: oc_path)
    monkeypatch.setattr("mtplx.opencode.detect_opencode_desktop", lambda: {"installed": False})

    for model_cfg, expected_field in (
        ({"interleaved": {"field": "reasoning_content"}}, "reasoning_content"),
        ({"options": {"reasoningEffort": "medium"}}, "options.reasoningEffort"),
        ({"reasoning": True}, "reasoning"),
        ({}, None),
    ):
        oc_path.write_text(
            json.dumps(
                {
                    "model": "mtplx/m",
                    "provider": {"mtplx": {"models": {"m": model_cfg}, "options": {}}},
                }
            ),
            encoding="utf-8",
        )
        rep = public._opencode_doctor_report(SimpleNamespace())
        assert rep["reasoning_field"] == expected_field

    with _stub_http_server(api_key="doc-secret") as (_srv, port):
        monkeypatch.setattr("mtplx.daemon_client.default_probe_ports", lambda: (port,))
        monkeypatch.setattr(
            "mtplx.lane_explain.build_explain_report",
            lambda **kw: {"server": {"live_demotions": kw["health"], "server_url": kw["server_url"]}},
        )
        unauth = public._doctor_explain_report(
            SimpleNamespace(host="127.0.0.1"), cli_flags=set()
        )
        assert unauth["auth_required"] is True
        assert public._AUTH_REQUIRED_MESSAGE in unauth["demotions_note"]

        authed = public._doctor_explain_report(
            SimpleNamespace(host="127.0.0.1", api_key="doc-secret"),
            cli_flags={"api-key"},
        )
        assert authed.get("auth_required") is None
        assert authed["server"]["live_demotions"]["ok"] is True
        assert authed["server"]["live_demotions"]["model"] == "stub-model"


# 10. bench compare cold_tok_s_ge_59 with fallback to cold_tok_s_ge_55


def test_bench_compare_checks_59_gate_and_falls_back_to_55(tmp_path, monkeypatch, capsys):
    def run_for_gates(gates):
        def fake_bench_run(child):
            env_path = Path(child.output_dir) / child.run_id / "envelope.json"
            env_path.parent.mkdir(parents=True, exist_ok=True)
            env_path.write_text(
                json.dumps(
                    {
                        "quality": {"passed": True},
                        "strict_gates": gates,
                        "runtime": {},
                    }
                ),
                encoding="utf-8",
            )
            return 0

        monkeypatch.setattr(public, "_cmd_bench_run", fake_bench_run)
        args = SimpleNamespace(
            models=["models/a"],
            suite="cold-long-code-192",
            max_tokens=192,
            strict=False,
            strict_cold=True,
            dry_run=False,
            output_dir=str(tmp_path),
            output=None,
            run_id="cmp-test",
        )
        public._cmd_bench_compare(args)
        return json.loads(capsys.readouterr().out)["scorecards"][0]

    card59 = run_for_gates({"cold_tok_s_ge_59": False})
    assert card59["eligible"] is False
    assert card59["cold_tok_s_ge_59"] is False

    card55 = run_for_gates({"cold_tok_s_ge_55": False})
    assert card55["eligible"] is False
    assert card55["cold_tok_s_ge_55"] is False


# 11. dashboard & metrics port discovery and auth


def test_dashboard_and_metrics_port_discovery_and_auth(monkeypatch, capsys):
    secret = "dash-secret"
    with _stub_http_server(api_key=secret, model="live-m") as (_srv, port):
        monkeypatch.setattr("mtplx.daemon_client.default_probe_ports", lambda: (port,))

        assert (
            public.cmd_dashboard_public(
                SimpleNamespace(
                    host="127.0.0.1", port=None, no_browser=True, json=False
                )
            )
            == 1
        )
        assert public._AUTH_REQUIRED_MESSAGE in capsys.readouterr().out

        assert (
            public.cmd_dashboard_public(
                SimpleNamespace(
                    host="127.0.0.1",
                    port=None,
                    api_key=secret,
                    no_browser=True,
                    json=True,
                )
            )
            == 0
        )
        dash_json = json.loads(capsys.readouterr().out)
        assert dash_json["port"] == port and dash_json["model"] == "live-m"

        assert (
            public.cmd_metrics_public(
                SimpleNamespace(
                    metrics_action="watch",
                    url="http://127.0.0.1:8000",
                    port=None,
                    count=1,
                    interval=0.0,
                    _cli_flags=set(),
                    json=False,
                )
            )
            == 1
        )
        assert public._AUTH_REQUIRED_MESSAGE in capsys.readouterr().out

        assert (
            public.cmd_metrics_public(
                SimpleNamespace(
                    metrics_action="watch",
                    url="http://127.0.0.1:8000",
                    port=None,
                    count=1,
                    interval=0.0,
                    api_key=secret,
                    _cli_flags=set(),
                    json=True,
                )
            )
            == 0
        )
        metrics_json = json.loads(capsys.readouterr().out)
        assert metrics_json["ok"] is True
        assert f":{port}/metrics" in metrics_json["url"]


# 12. Hermes --cli / --app / hermes_opens_in


def test_hermes_cli_app_and_config_opening(tmp_path, monkeypatch):
    fake_app = tmp_path / "Hermes.app"
    fake_app.mkdir()
    monkeypatch.setattr(
        public,
        "_detect_hermes_app",
        lambda: {"installed": True, "path": str(fake_app), "name": "Hermes"},
    )
    monkeypatch.setattr("mtplx.client_opening.saved_choice", lambda _c: "app")

    cli_res = public._resolve_hermes_opening(
        SimpleNamespace(agent_client_cli=True, agent_client_app=False)
    )
    assert cli_res["surface"] == "terminal" and cli_res["app_path"] is None

    app_res = public._resolve_hermes_opening(
        SimpleNamespace(agent_client_cli=False, agent_client_app=False)
    )
    assert app_res["surface"] == "app" and app_res["app_path"] == str(fake_app)

    monkeypatch.setattr("mtplx.client_opening.saved_choice", lambda _c: "terminal")
    cfg_res = public._resolve_hermes_opening(
        SimpleNamespace(agent_client_cli=False, agent_client_app=False)
    )
    assert cfg_res["surface"] == "terminal"


# 13. mtplx connect uses mtplx serve & hardware-aware fallback model ID


def test_connect_uses_serve_and_hardware_aware_model_id(tmp_path, monkeypatch):
    monkeypatch.setenv("MTPLX_OPENCODE_CONFIG", str(tmp_path / "oc.json"))
    monkeypatch.setattr(
        "mtplx.commands.public._default_connect_public_model_id",
        lambda: "hardware-default-27b",
    )
    monkeypatch.setattr(
        "mtplx.commands.public._live_server_capabilities", lambda *_a, **_k: {}
    )
    for target in ("openwebui", "opencode"):
        payload_capture: list[dict] = []
        monkeypatch.setattr(public, "_print", lambda obj: payload_capture.append(obj))
        assert (
            public.cmd_integrate_public(
                SimpleNamespace(
                    integration=target,
                    host="127.0.0.1",
                    port=1,
                    api_key_env="MTPLX_API_KEY",
                    json=True,
                )
            )
            == 0
        )
        payload = payload_capture[0]
        assert payload["model_id"] == "hardware-default-27b"
        assert payload["server_command"].startswith("mtplx serve ")
        assert "quickstart" not in payload["server_command"]
        cli.build_parser().parse_args(payload["server_command"].split()[1:])


# 14. cmd_serve_public --memory-budget / --mlx-cache-limit / auto retry advice


def test_serve_forwards_memory_budget_mlx_cache_limit_and_auto_advice(monkeypatch, capsys):
    dry_payloads: list[dict] = []
    monkeypatch.setattr(public, "_print", lambda obj: dry_payloads.append(obj))
    monkeypatch.setattr(
        public,
        "_resolve_runtime_model_path",
        lambda *_a, **_k: ("models/stub", None),
    )
    monkeypatch.setattr(
        public,
        "_model_gate",
        lambda *_a, **_k: ({"compatibility": {}}, None),
    )
    rc = public.cmd_serve_public(
        SimpleNamespace(
            model="models/stub",
            host="127.0.0.1",
            port=8000,
            profile="sustained",
            memory_limit="48G",
            memory_budget="32G",
            mlx_cache_limit="2G",
            dry_run=True,
            json=True,
        )
    )
    assert rc == 0
    cmd = dry_payloads[0]["argv"]
    env = dry_payloads[0]["env"]
    assert cmd[cmd.index("--memory-limit") + 1] == "48G"
    assert cmd[cmd.index("--memory-budget") + 1] == "32G"
    assert cmd[cmd.index("--mlx-cache-limit") + 1] == "2G"
    assert env["MTPLX_MEMORY_BUDGET"] == "32G"
    assert env["MTPLX_MLX_CACHE_LIMIT"] == "2G"

    # Port-busy advice omits --profile sustained when --profile auto was requested.
    monkeypatch.setattr(public, "_port_is_busy", lambda *_a, **_k: True)
    monkeypatch.setattr(
        "mtplx.daemon_client.classify_port_occupant",
        lambda *_a, **_k: SimpleNamespace(kind="other"),
    )
    monkeypatch.setattr(
        "mtplx.daemon_client.port_busy_advice", lambda *_a, **_k: ["busy"]
    )
    busy_rc = public.cmd_serve_public(
        SimpleNamespace(
            model="models/stub",
            host="127.0.0.1",
            port=8000,
            profile="sustained",
            _profile_auto_requested=True,
            _cli_flags={"profile"},
        )
    )
    assert busy_rc == 2
    busy_out = capsys.readouterr().out
    assert "--profile sustained" not in busy_out


# 15. _research_script unavailability guards


def test_research_script_guards_return_exit_2_when_missing(monkeypatch, capsys):
    monkeypatch.setattr(public, "_research_script", lambda _name: None)
    monkeypatch.setattr(
        public,
        "_model_gate",
        lambda *_a, **_k: ({"compatibility": {"runtime_compatibility": "mtp"}}, None),
    )

    for call in (
        lambda: public.cmd_qa_public(SimpleNamespace(qa_action="exactness")),
        lambda: public.cmd_qa_public(SimpleNamespace(qa_action="distribution", suite="flappy")),
        lambda: public._cmd_profile_compile_audit(SimpleNamespace(model="models/stub")),
        lambda: public._cmd_bench_run_direct_http(
            SimpleNamespace(),
            model="models/stub",
            suite="flappy",
            run_id="r1",
            output_dir=Path("/tmp"),
            envelope_output=Path("/tmp/e.json"),
            exactness_smoke={},
            runtime_profile="turbo",
            runtime_env={},
            preflight={},
            model_inspection={},
            seed=42,
        ),
    ):
        assert call() == 2
        payload = json.loads(capsys.readouterr().out)
        assert payload["available"] is False


# 16. Cross-lane glue fixes (seed=None, max_idle_min=None, init --dry-run)


def test_quickstart_generate_handles_unpinned_seed_none(monkeypatch, tmp_path):
    import types

    seeds: list[int] = []
    chosen: list[bool] = []

    class TinyTokenizer:
        model_max_length = 100

        def apply_chat_template(self, *_args, **_kwargs):
            return list(range(12))

    fake_generation = types.ModuleType("mtplx.generation")

    def fake_generate_mtpk(*_args, **kwargs):
        seeds.append(kwargs["seed"])
        chosen.append(kwargs["seed_explicit"])
        return SimpleNamespace(
            text="ok",
            stats=SimpleNamespace(
                generated_tokens=1,
                tok_s=1.0,
                elapsed_s=1.0,
                prompt_eval_time_s=0.0,
                verify_time_s=0.0,
                target_forward_time_s=1.0,
                repair_time_s=0.0,
                draft_time_s=0.0,
                verify_calls=0,
                accepted_by_depth=[],
                drafted_by_depth=[],
                correction_tokens=0,
                bonus_tokens=0,
            ),
        )

    fake_generation.generate_mtpk = fake_generate_mtpk
    fake_generation.generate_ar = fake_generate_mtpk
    fake_sampling = types.ModuleType("mtplx.sampling")
    fake_sampling.SamplerConfig = lambda **kw: SimpleNamespace(**kw)

    monkeypatch.setitem(sys.modules, "mtplx.generation", fake_generation)
    monkeypatch.setitem(sys.modules, "mtplx.sampling", fake_sampling)

    assert cli.build_parser().parse_args(["start"]).seed is None

    rt = SimpleNamespace(tokenizer=TinyTokenizer(), model_path=tmp_path)
    base_kwargs = {
        "rt": rt,
        "inspection": {},
        "profile": SimpleNamespace(to_dict=lambda: {"name": "stable"}),
        "prompt": "hello",
        "history": [],
    }
    public._quickstart_generate(
        args=SimpleNamespace(
            system=None,
            max_tokens=None,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            depth=3,
            seed=None,
            verify_strategy="capture_commit",
        ),
        turn_index=0,
        **base_kwargs,
    )
    public._quickstart_generate(
        args=SimpleNamespace(
            system=None,
            max_tokens=None,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            depth=3,
            seed=7,
            verify_strategy="capture_commit",
        ),
        turn_index=2,
        **base_kwargs,
    )

    assert isinstance(seeds[0], int) and 0 <= seeds[0] < 2**31
    assert seeds[1] == 9
    assert chosen == [False, True]  # a seed nobody typed leaves the widths of a round to the clock


def test_max_idle_min_none_and_init_portable_hf_model(monkeypatch, tmp_path, capsys):
    assert public._resolve_max_idle_min(SimpleNamespace(max_idle_min=None)) == 15
    assert public._resolve_max_idle_min(SimpleNamespace(max_idle_min=0)) == 0
    assert public._resolve_max_idle_min(SimpleNamespace()) == 15

    monkeypatch.setattr(
        "mtplx.default_models.select_default_model",
        lambda *_a, **_k: SimpleNamespace(
            model=tmp_path / "cached-model",
            hf_model="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        ),
    )
    rc = cli.main(
        [
            "init",
            "--dry-run",
            "--json",
            "--config",
            str(tmp_path / "config.toml"),
            "--model-dir",
            str(tmp_path / "models"),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"

