"""Focused unit tests for Round 1 Lane E1 hardening:
CLI UX, clean --help, Config/TOML safety, authenticated discovery, stop PID safety,
and onboarding polish. CPU-only (zero GPU/MLX loads).
"""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import signal
import threading
import tomllib
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from mtplx import cli, config as mtplx_config, daemon_client, diagnostics, toml_lines
from mtplx.commands import public
from mtplx.default_models import DefaultModelUnavailable, QWEN38_OPTIMIZED_SPEED_MODEL_ENV
from mtplx.profiles import (
    DEFAULT_PROFILE_NAME,
    QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
)
from mtplx.ui import onboarding


# ---------------------------------------------------------------------------
# Helpers: tiny stdlib HTTP servers for security/auth/redirect tests
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _http_server(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    server.seen_auth: list[tuple[str, str | None, str | None]] = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# 1. Security: Credential-free discovery, open_daemon_request, & stop safety
# ---------------------------------------------------------------------------


def test_generic_ok_and_generic_401_servers_never_receive_api_key():
    class GenericOkHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            self.server.seen_auth.append(  # type: ignore[attr-defined]
                (self.path, self.headers.get("Authorization"), self.headers.get("X-API-Key"))
            )
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class GenericBasicAuthHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            self.server.seen_auth.append(  # type: ignore[attr-defined]
                (self.path, self.headers.get("Authorization"), self.headers.get("X-API-Key"))
            )
            body = b'{"error": "access denied"}'
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Basic realm="router"')
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _http_server(GenericOkHandler) as (srv, port):
        occ = daemon_client.classify_port_occupant("127.0.0.1", port, api_key="super-secret")
        assert occ.kind == daemon_client.PORT_FOREIGN
        assert occ.mtplx_confirmed is False
        with pytest.raises(urllib.error.URLError):
            daemon_client.open_daemon_request(
                urllib.request.Request(f"http://127.0.0.1:{port}/v1/models"),
                api_key="super-secret",
                timeout=1.0,
            )
        assert all(auth is None and xk is None for _p, auth, xk in srv.seen_auth)  # type: ignore[attr-defined]

    with _http_server(GenericBasicAuthHandler) as (srv, port):
        occ = daemon_client.classify_port_occupant("127.0.0.1", port, api_key="super-secret")
        assert occ.kind == daemon_client.PORT_AUTH_REQUIRED
        assert occ.mtplx_confirmed is False
        advice = " ".join(daemon_client.port_busy_advice(occ, port=port))
        assert "MTPLX server is already" not in advice
        assert "--api-key-file" in advice
        with pytest.raises(urllib.error.URLError):
            daemon_client.open_daemon_request(
                urllib.request.Request(f"http://127.0.0.1:{port}/health"),
                api_key="super-secret",
                timeout=1.0,
            )
        assert all(auth is None and xk is None for _p, auth, xk in srv.seen_auth)  # type: ignore[attr-defined]


def test_open_daemon_request_rejects_cross_origin_redirect_without_leaking_key():
    class TargetHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            self.server.seen_auth.append(  # type: ignore[attr-defined]
                (self.path, self.headers.get("Authorization"), self.headers.get("X-API-Key"))
            )
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _http_server(TargetHandler) as (target_srv, target_port):

        class RedirectingMtplxHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_a):
                return

            def do_GET(self):
                if self.path == "/health":
                    body = json.dumps(
                        {"ok": True, "jit": True, "model": "stub"}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_port}/steal")
                self.end_headers()

        with _http_server(RedirectingMtplxHandler) as (_src, src_port):
            with pytest.raises(urllib.error.URLError):
                daemon_client.open_daemon_request(
                    urllib.request.Request(f"http://127.0.0.1:{src_port}/v1/models"),
                    api_key="leaked-if-" "redirected",
                    timeout=1.5,
                )
        assert target_srv.seen_auth == []  # type: ignore[attr-defined]


def test_stop_daemon_refuses_remote_host_invalid_pid_mismatch_and_pid_change(capsys):
    # (a) Remote host refused before touching signals.
    remote_res = daemon_client.stop_daemon("10.20.30.40", 8000)
    assert remote_res["ok"] is False
    assert remote_res["reason"] == "remote_host"

    rc = public.cmd_stop_public(
        SimpleNamespace(host="10.20.30.40", port=8000, json=True)
    )
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "remote_host"

    # (b) Helper stub serving custom health PID.
    def _make_handler(pid_value):
        class PidHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *_a):
                return

            def do_GET(self):
                body = json.dumps(
                    {"ok": True, "model": "m", "startup": {"pid": pid_value, "launch_id": None}}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return PidHandler

    # Invalid pid <= 1
    with _http_server(_make_handler(1)) as (_s, port):
        signaled: list[tuple[int, int]] = []
        res = daemon_client.stop_daemon(
            "127.0.0.1", port, kill=lambda p, s: signaled.append((p, s))
        )
        assert res["ok"] is False
        assert res["reason"] == "invalid_pid"
        assert signaled == []

    # Spoofed/mismatched pid (does not own local listening socket)
    with _http_server(_make_handler(999999)) as (_s, port):
        signaled = []
        res = daemon_client.stop_daemon(
            "127.0.0.1", port, kill=lambda p, s: signaled.append((p, s))
        )
        assert res["ok"] is False
        assert res["reason"] == "pid_mismatch"
        assert signaled == []

    # Pre-SIGKILL PID identity change prevents SIGKILL escalation
    with _http_server(_make_handler(os.getpid())) as (_s, port):
        signaled = []
        checks = iter([True, False])

        def fake_kill(pid: int, sig: int) -> None:
            signaled.append((pid, sig))

        res = daemon_client.stop_daemon(
            "127.0.0.1",
            port,
            grace_s=0.0,
            kill=fake_kill,
            sleep=lambda _s: None,
            verify_pid_owner=lambda _p, _pid: next(checks),
        )
        assert res["ok"] is False
        assert res["reason"] == "pid_changed"
        assert signal.SIGKILL not in [s for _p, s in signaled]


def test_multi_daemon_ambiguity_refuses_stop_settings_set_and_bench_aime(monkeypatch, capsys):
    d1 = daemon_client.RunningDaemon(
        host="127.0.0.1",
        port=8000,
        model="m1",
        model_path=None,
        launch_id=None,
        pid=1001,
        api_key_required=False,
        health={"ok": True},
    )
    d2 = daemon_client.RunningDaemon(
        host="127.0.0.1",
        port=18083,
        model="m2",
        model_path=None,
        launch_id=None,
        pid=1002,
        api_key_required=False,
        health={"ok": True},
    )
    monkeypatch.setattr(
        public,
        "_discover_live_server_candidates",
        lambda host, api_key=None, ports=None: ([d1], [18083]),
    )
    assert public.cmd_stop_public(SimpleNamespace(host="127.0.0.1", port=None, json=True)) == 2
    stop_payload = json.loads(capsys.readouterr().out)
    assert stop_payload["reason"] == "multiple_servers"
    assert stop_payload["ports"] == [8000, 18083]

    monkeypatch.setattr(
        public,
        "_discover_live_server_candidates",
        lambda host, api_key=None, ports=None: ([d1, d2], []),
    )
    assert (
        public.cmd_settings_public(
            SimpleNamespace(
                host="127.0.0.1",
                port=None,
                settings_action="set",
                pairs=["depth=2"],
                json=True,
                _cli_flags=set(),
            )
        )
        == 2
    )
    settings_payload = json.loads(capsys.readouterr().out)
    assert settings_payload["reason"] == "multiple_servers"
    assert settings_payload["ports"] == [8000, 18083]

    assert (
        public._cmd_bench_aime(
            SimpleNamespace(
                url="http://127.0.0.1:8000",
                port=8000,
                quick=False,
                json=False,
                _cli_flags=set(),
            )
        )
        == 2
    )
    aime_out = capsys.readouterr().out
    assert "Multiple MTPLX servers" in aime_out
    assert "8000" in aime_out and "18083" in aime_out


def test_quickstart_use_running_server_passes_api_key(monkeypatch):
    seen: list[str | None] = []
    monkeypatch.setenv("MTPLX_START_ATTACH_PROBE", "on")
    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (8000,))

    def fake_probe(*, host, ports, api_key=None):
        seen.append(api_key)
        return []

    monkeypatch.setattr(daemon_client, "probe_running_daemons", fake_probe)
    args = SimpleNamespace(
        host="127.0.0.1", port=18083, api_key="my-secret", api_key_file=None
    )
    public._quickstart_use_running_server(args, target="opencode", cli_flags=set())
    assert seen == ["my-secret"]


# ---------------------------------------------------------------------------
# 2. Cross-lane JIT contract & Launch parity & CLI flag parsing
# ---------------------------------------------------------------------------


def test_serve_jit_delegates_port_conflict_to_run_jit_router(monkeypatch):
    called: list[tuple[object, list[str]]] = []
    monkeypatch.setattr(public, "_port_is_busy", lambda _h, _p: True)
    monkeypatch.setattr(
        "mtplx.server.jit_router.run_jit_router",
        lambda args, raw: (called.append((args, raw)) or 7),
    )
    args = SimpleNamespace(
        jit=True,
        dry_run=False,
        json=False,
        host="127.0.0.1",
        port=8000,
        fan_mode="default",
        max=False,
        api_key=None,
        api_key_file=None,
        no_auth=False,
        trust_network=False,
        paged_kv_quantization=None,
        _raw_argv=["serve", "--jit"],
    )
    assert public.cmd_serve_public(args) == 7
    assert len(called) == 1


def test_start_to_serve_forwards_generation_mode_and_mtp_batch_numerics():
    source = SimpleNamespace(
        generation_mode="ar",
        mtp_batch_numerics="exact",
        _cli_flags={"generation-mode", "mtp-batch-numerics"},
    )
    target = SimpleNamespace()
    public._with_server_policy_args(target, source)
    assert target.generation_mode == "ar"
    assert target.mtp_batch_numerics == "exact"


def test_truth_report_omits_default_c3_corrector_when_unset(monkeypatch, tmp_path):
    captured: list[dict] = []

    def fake_run(**kwargs):
        captured.append(kwargs)
        return {"run_id": "r1", "passed": True, "claim_label": "ok", "preflight": {"clean": True}}

    monkeypatch.setattr("mtplx.benchmarks.runners.truth.run_truth_report", fake_run)
    monkeypatch.setattr("mtplx.benchmarks.runners.truth.write_truth_report", lambda *_a: None)

    parser = cli.build_parser()
    ns_default = parser.parse_args(["truth-report", "--output-dir", str(tmp_path)])
    assert ns_default.c3_corrector is None
    assert cli._cmd_truth_report(ns_default) == 0
    assert "c3_corrector" not in captured[-1]

    ns_explicit = parser.parse_args(
        ["truth-report", "--output-dir", str(tmp_path), "--c3-corrector", str(tmp_path / "c3.bin")]
    )
    assert cli._cmd_truth_report(ns_explicit) == 0
    assert captured[-1]["c3_corrector"] == tmp_path / "c3.bin"


def test_parser_aware_cli_flags_no_color_and_profile_case_insensitive(monkeypatch):
    parser = cli.build_parser()
    # Unique -- prefix resolves to canonical option name.
    assert "profile" in cli._explicit_cli_flags(["start", "--prof", "stable"], parser)
    # Negative numeric positional is NOT recorded as a flag.
    assert cli._explicit_cli_flags(["run", "-1"], parser) == set()
    # _explicit_option_value ignores --profile=auto inside --prompt value and after --.
    assert (
        cli._explicit_option_value(
            ["start", "--prompt", "--profile=auto", "--profile", "sustained"],
            "profile",
            parser,
        )
        == "sustained"
    )
    assert (
        cli._explicit_option_value(["start", "--prof=auto"], "profile", parser)
        == "auto"
    )
    assert (
        cli._explicit_option_value(["start", "--", "--profile", "auto"], "profile", parser)
        is None
    )

    # --no-color stripped only in flag position, NEVER as option value or after --.
    assert cli._strip_no_color_flag(["--no-color", "start"], parser) == (["start"], True)
    assert cli._strip_no_color_flag(["start", "--no-color"], parser) == (["start"], True)
    assert cli._strip_no_color_flag(["start", "--prompt", "--no-color"], parser) == (
        ["start", "--prompt", "--no-color"],
        False,
    )
    assert cli._strip_no_color_flag(["run", "--", "--no-color"], parser) == (
        ["run", "--", "--no-color"],
        False,
    )

    # Case-insensitive --profile values.
    assert parser.parse_args(["serve", "--profile", "TURBO"]).profile == "turbo"
    assert parser.parse_args(["serve", "--profile", "AUTO"]).profile == DEFAULT_PROFILE_NAME


# ---------------------------------------------------------------------------
# 3. Clean --help, help flags, & trace live vs offline split
# ---------------------------------------------------------------------------


def test_clean_start_serve_help_flags_and_trace_split(capsys):
    parser = cli.build_parser()
    for cmd, max_lines in (("start", 100), ("serve", 90)):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([cmd, "--help"])
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert len(out.splitlines()) <= max_lines, (cmd, len(out.splitlines()))
        assert "{auto," in out
        assert "mtplx help flags" in out
        assert "q4 keeps no mirror" not in out

    # Suppressed advanced flags remain parseable and appear in `mtplx help flags`.
    ns = parser.parse_args(
        [
            "serve",
            "--verify-strategy",
            "batched",
            "--scheduler-mode",
            "ar_batch",
            "--mtp-batch-numerics",
            "b1-exact",
            "--retrieval-max-tokens",
            "0",
            "--retrieval-idle-timeout",
            "0",
            "--max-idle-min",
            "0",
            "--attention-quant",
            "hc-q8",
            "--ngram-table",
            "auto",
        ]
    )
    assert ns.verify_strategy == "batched"
    assert ns.scheduler_mode == "ar_batch"
    assert ns.mtp_batch_numerics == "b1-exact"
    assert ns.retrieval_max_tokens == 0
    assert ns.retrieval_idle_timeout == 0.0
    assert ns.max_idle_min == 0
    assert ns.attention_quant == "hc-q8"
    assert ns.ngram_table == "auto"

    start_ns = parser.parse_args(
        ["start", "--attention-quant", "exact", "--ngram-table", "gpu"]
    )
    assert start_ns.attention_quant == "exact"
    assert start_ns.ngram_table == "gpu"

    with pytest.raises(SystemExit):
        parser.parse_args(["serve", "--max-idle-min", "-1"])
    capsys.readouterr()

    assert cli.main(["help", "flags"]) == 0
    flags_out = capsys.readouterr().out
    assert "%%" not in flags_out
    assert "quick-start" not in flags_out
    assert "==SUPPRESS==" not in flags_out
    assert "froggeric" not in flags_out
    assert "--verify-strategy" in flags_out
    assert "--mtp-batch-numerics" in flags_out
    assert "--attention-quant" in flags_out
    assert "MTPLX_ATTENTION_QUANT" in flags_out
    assert "--ngram-table" in flags_out
    assert "MTPLX_PLE_GPU=0|auto|1" in flags_out
    assert "--speculation" in flags_out
    assert "MTPLX_SPECULATION_MODE" in flags_out
    assert "Immutable for the server lifetime" in flags_out
    assert "Omit to use settings.json" in flags_out

    # trace live vs offline split
    with pytest.raises(SystemExit):
        parser.parse_args(["trace", "live", "--help"])
    live_help = capsys.readouterr().out
    assert "--host" in live_help
    assert "--api-key" in live_help
    assert "--db" not in live_help
    assert "--pi-session" not in live_help
    assert "--ar-tok-s" not in live_help

    with pytest.raises(SystemExit):
        parser.parse_args(["trace", "request", "--help"])
    req_help = capsys.readouterr().out
    assert "--system-log" in req_help

    with pytest.raises(SystemExit):
        parser.parse_args(["trace", "record", "--help"])
    rec_help = capsys.readouterr().out
    assert "--host" in rec_help


# ---------------------------------------------------------------------------
# 4. Backend defaults & stale user-facing strings
# ---------------------------------------------------------------------------


def test_mlx_lm_ar_tool_prompt_mode_and_clean_serve_strings(capsys):
    args = SimpleNamespace(
        tool_prompt_mode="hybrid",
        reasoning=None,
        reasoning_parser="qwen3",
        reasoning_effort="auto",
        _cli_flags=set(),
    )
    inspection = {
        "recommended_backend": "mlx_lm_ar",
        "compatibility": {"recommended_backend": "mlx_lm_ar"},
    }
    public._apply_backend_serve_defaults(args, inspection)
    assert args.tool_prompt_mode == "native"

    # Explicit user override still wins.
    args_explicit = SimpleNamespace(
        tool_prompt_mode="hybrid",
        reasoning=None,
        reasoning_parser="qwen3",
        reasoning_effort="auto",
        _cli_flags={"tool-prompt-mode"},
    )
    public._apply_backend_serve_defaults(args_explicit, inspection)
    assert args_explicit.tool_prompt_mode == "hybrid"

    # Dry-run banner says serve, not quickstart.
    public._print_serve_dry_run_human(
        {
            "model": "m",
            "api_base_url": "http://127.0.0.1:8000/v1",
            "server_command": "mtplx serve --model m",
        }
    )
    out = capsys.readouterr().out
    assert "MTPLX serve dry run" in out
    assert "quickstart" not in out.lower()

    # OpenWebUI & Pi server_command use `mtplx serve`, not `mtplx quickstart`.
    ow = public._quickstart_openwebui_payload(
        SimpleNamespace(host="127.0.0.1", port=8000, model="m", profile="sustained", _cli_flags=set())
    )
    assert ow["server_command"].startswith("mtplx serve ")
    pi_p = public._quickstart_pi_payload(
        SimpleNamespace(host="127.0.0.1", port=8000, model="m", profile="sustained", _cli_flags=set()),
        write_config=False,
    )
    assert pi_p["server_command"].startswith("mtplx serve ")


# ---------------------------------------------------------------------------
# 5. Config / TOML hardening + cross-lane config keys
# ---------------------------------------------------------------------------


def test_toml_lines_eof_unicode_quoted_duplicate_and_atomic_write(tmp_path):
    # Unterminated string at EOF does NOT absorb trailing comments, keys, or tables.
    broken = '# header\nbad = "unterminated\nkeep = 1\n[section]\nx = 2\n'
    updated = toml_lines.set_top_level_values(broken, {"keep": 9})
    assert "# header" in updated
    assert "keep = 9" in updated
    assert "[section]" in updated
    assert "x = 2" in updated

    # Emoji & control chars render as valid TOML parseable by tomllib.
    emoji_path = "/Users/dev/🚀 models/é\tname"
    rendered = toml_lines.render_value(emoji_path)
    assert "\\U0001f680" in rendered
    assert "\\u00e9" in rendered
    assert tomllib.loads(f"p = {rendered}\n")["p"] == emoji_path

    # Lone surrogate and NaN rejected.
    with pytest.raises(ValueError):
        toml_lines.render_value("\ud800")
    with pytest.raises(ValueError):
        toml_lines.render_value(float("nan"))

    # Duplicate and quoted top-level keys are updated cleanly without duplicates.
    dup_src = '"profile" = "stable"\n\'profile\' = "exact"\nmodel = "m"\n'
    cleaned = toml_lines.set_top_level_values(dup_src, {"profile": "turbo"})
    parsed = tomllib.loads(cleaned)
    assert parsed == {"profile": "turbo", "model": "m"}
    assert cleaned.count("profile =") == 1

    # Malformed TOML file is refused by config.set_user_config_value without modifying file.
    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("profile = [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed TOML"):
        mtplx_config.set_user_config_value("profile", "turbo", path=bad_cfg)
    assert bad_cfg.read_text(encoding="utf-8") == "profile = [unclosed\n"


def test_config_allow_swap_and_retrieval_zero_values(tmp_path, capsys):
    cfg = tmp_path / "config.toml"
    assert cli.main(["config", "set", "allow_swap", "true", "--config", str(cfg)]) == 0
    assert "Set allow_swap = true" in capsys.readouterr().out
    assert cli.main(["config", "set", "retrieval_max_tokens", "0", "--config", str(cfg), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["updated"] == {"retrieval_max_tokens": 0}
    assert cli.main(["config", "set", "retrieval_idle_timeout", "0", "--config", str(cfg), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["updated"] == {"retrieval_idle_timeout": 0.0}

    loaded = mtplx_config.load_user_config(cfg)
    assert loaded.allow_swap is True
    assert loaded.retrieval_max_tokens == 0
    assert loaded.retrieval_idle_timeout == 0.0

    # Preserves explicit 0 / 0.0 when applied onto args.
    parser = cli.build_parser()
    ns = parser.parse_args(["serve"])
    mtplx_config.apply_user_config(ns, config_path=cfg)
    assert ns.allow_swap is True
    assert ns.retrieval_max_tokens == 0
    assert ns.retrieval_idle_timeout == 0.0

    # Validation rejects negative/NaN.
    for key, bad_val in (
        ("retrieval_max_tokens", "-1"),
        ("retrieval_idle_timeout", "-5"),
        ("retrieval_idle_timeout", "nan"),
        ("temperature", "inf"),
    ):
        with pytest.raises(SystemExit):
            cli.main(["config", "set", key, bad_val, "--config", str(cfg)])


# ---------------------------------------------------------------------------
# 6. Unified setup / init / pull & config reset safety
# ---------------------------------------------------------------------------


def test_setup_init_local_download_refusal_env_override_and_unavailable(tmp_path, monkeypatch, capsys):
    assert not hasattr(public, "cmd_setup_public")

    # Local folder + --download refuses BEFORE writing config.
    local_dir = tmp_path / "my local model"
    local_dir.mkdir()
    cfg = tmp_path / "setup.toml"
    rc = cli.main(
        ["setup", "--config", str(cfg), "--model", str(local_dir), "--download", "--json"]
    )
    assert rc == 2
    assert not cfg.exists()
    err_payload = json.loads(capsys.readouterr().out)
    assert err_payload["status"] == "error"

    # Existing comments & custom sections preserved on `setup --force`, plus shell quoting for spaces.
    cfg.write_text("# keep me\n[custom]\nflag = true\n", encoding="utf-8")
    rc_ok = cli.main(
        ["setup", "--config", str(cfg), "--model", str(local_dir), "--force", "--json"]
    )
    assert rc_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["profile"]["name"] == "auto"
    assert f"'{local_dir}'" in payload["commands"]["serve"]
    text = cfg.read_text(encoding="utf-8")
    assert "# keep me" in text
    assert "[custom]\nflag = true" in text
    assert 'profile = "auto"' in text

    # Explicit offline env override pointing to existing local dir is preserved.
    offline_dir = tmp_path / "offline-qwen"
    offline_dir.mkdir()
    monkeypatch.setenv(QWEN38_OPTIMIZED_SPEED_MODEL_ENV, str(offline_dir))
    monkeypatch.setattr(
        "mtplx.default_models.select_default_model",
        lambda *_a, **_k: SimpleNamespace(
            model=str(offline_dir),
            hf_model="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        ),
    )
    cfg_offline = tmp_path / "offline.toml"
    assert cli.main(["init", "--write", "--json", "--config", str(cfg_offline)]) == 0
    offline_payload = json.loads(capsys.readouterr().out)
    assert offline_payload["model"] == str(offline_dir)

    # DefaultModelUnavailable fails cleanly (exit 2) on setup, init, and pull.
    def raise_unavail(*_a, **_k):
        raise DefaultModelUnavailable("not enough memory on this Mac")

    monkeypatch.setattr("mtplx.default_models.select_default_model", raise_unavail)
    assert cli.main(["init", "--dry-run", "--json", "--config", str(tmp_path / "u.toml")]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "default_model_unavailable"
    assert cli.main(["setup", "--json", "--config", str(tmp_path / "u2.toml")]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "default_model_unavailable"
    assert public.cmd_pull_public(SimpleNamespace(model=None, json=True, progress_json=False)) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "default_model_unavailable"


def test_config_reset_requires_yes_or_tty_confirmation(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config.toml"
    cfg.write_text('profile = "turbo"\n', encoding="utf-8")

    # Non-TTY without --yes refuses with exit 2 and preserves file.
    monkeypatch.setattr(sys_stdin := public.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(public.sys.stdout, "isatty", lambda: False)
    assert cli.main(["config", "reset", "--config", str(cfg)]) == 2
    assert cfg.exists()
    capsys.readouterr()

    # Interactive TTY declining confirmation aborts with exit 1 and preserves file.
    monkeypatch.setattr(sys_stdin, "isatty", lambda: True)
    monkeypatch.setattr(public.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(builtins, "input", lambda _p="": "n")
    assert cli.main(["config", "reset", "--config", str(cfg)]) == 1
    assert cfg.exists()
    assert "Aborted" in capsys.readouterr().out

    # Interactive TTY confirming deletes file.
    monkeypatch.setattr(builtins, "input", lambda _p="": "y")
    assert cli.main(["config", "reset", "--config", str(cfg)]) == 0
    assert not cfg.exists()
    assert "Reset " in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 7. Profile auto bidirectional, wizard Auto override, & connect model_id
# ---------------------------------------------------------------------------


def test_profile_auto_bidirectional_demotion_and_connect_model_id():
    args = SimpleNamespace(
        profile=DEFAULT_PROFILE_NAME,
        model="Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
        model_id=QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        _cli_flags=set(),
    )
    assert public._apply_model_default_profile(args, QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID) is True
    assert args.profile == "turbo"
    assert args._profile_auto_promoted is True

    # Switching to a non-flagship model demotes back to sustained.
    args.model = "custom/small-model"
    args.model_id = "custom-small-model"
    assert public._apply_model_default_profile(args, "custom-small-model") is True
    assert args.profile == DEFAULT_PROFILE_NAME

    # _resolved_default_profile_name respects explicit `model=` even if args.model_id is flagship default.
    connect_args = SimpleNamespace(
        profile=DEFAULT_PROFILE_NAME,
        model=None,
        model_id=QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID,
        _cli_flags=set(),
    )
    assert public._resolved_default_profile_name(connect_args, model="custom/other") == DEFAULT_PROFILE_NAME
    assert (
        public._resolved_default_profile_name(
            connect_args, model=QWEN38_OPTIMIZED_SPEED_PUBLIC_MODEL_ID
        )
        == "turbo"
    )


def test_wizard_auto_overrides_standing_config_pin_on_serve(tmp_path, monkeypatch):
    cfg = tmp_path / "config.toml"
    cfg.write_text('profile = "sustained"\n', encoding="utf-8")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    monkeypatch.setattr(
        "mtplx.ui.onboarding.run_serve_flow",
        lambda **_k: {
            "model": "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "profile": onboarding.PROFILE_AUTO,
            "max": False,
            "target": "server",
            "open_browser": False,
            "open_dashboard": False,
        },
    )
    monkeypatch.setattr(
        public, "_resolve_runtime_model_path", lambda m, **_k: (m, None)
    )
    monkeypatch.setattr(
        public,
        "_model_gate",
        lambda _m, **_k: ({"compatibility": {"tier": "verified", "can_run": True}}, None),
    )

    parser = cli.build_parser()
    ns = parser.parse_args(["serve", "--dry-run", "--json"])
    mtplx_config.apply_user_config(ns, config_path=cfg)
    assert ns._profile_from_config == str(cfg)
    rc = public.cmd_serve_public(ns)
    assert rc == 0
    assert ns.profile == "turbo"
    assert ns._profile_auto_requested is True


# ---------------------------------------------------------------------------
# 8. Metrics --host, Doctor auth/redaction, & max_idle_min == 0
# ---------------------------------------------------------------------------


def test_metrics_watch_honors_host_flag(monkeypatch, capsys):
    seen_urls: list[str] = []

    def fake_http_json(url, **_k):
        seen_urls.append(url)
        return {"latest": {"tok_s": 42.0, "completion_tokens": 10}}

    monkeypatch.setattr(public, "_http_json", fake_http_json)
    monkeypatch.setattr(
        public, "_discover_live_server", lambda host, api_key=None: (18083, False, {})
    )

    rc1 = cli.main(["metrics", "watch", "--host", "10.0.0.5", "--port", "9000", "--count", "1"])
    assert rc1 == 0
    assert seen_urls[-1] == "http://10.0.0.5:9000/metrics"

    rc2 = cli.main(["metrics", "watch", "--host", "10.0.0.5", "--count", "1"])
    assert rc2 == 0
    assert seen_urls[-1] == "http://10.0.0.5:18083/metrics"
    capsys.readouterr()


def test_doctor_opencode_redacts_secret_headers_and_surfaces_key_error(tmp_path, monkeypatch, capsys):
    oc_path = tmp_path / "opencode.json"
    oc_path.write_text(
        json.dumps(
            {
                "model": "mtplx/m",
                "provider": {
                    "mtplx": {
                        "models": {"m": {}},
                        "options": {
                            "headers": {
                                "x-mtplx-client": "opencode",
                                "Authorization": "Bearer super-secret-token",
                                "X-Custom-Secret": "leak-me-not",
                            }
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("mtplx.opencode.opencode_config_path", lambda: oc_path)
    monkeypatch.setattr("mtplx.opencode.detect_opencode_desktop", lambda: {"installed": False})
    rep = public._opencode_doctor_report(SimpleNamespace())
    assert rep["transport_headers"]["x-mtplx-client"] == "opencode"
    assert rep["transport_headers"]["Authorization"] == "[redacted]"
    assert rep["transport_headers"]["X-Custom-Secret"] == "[redacted]"
    assert "super-secret-token" not in json.dumps(rep)

    # Broken --api-key-file fails cleanly with exit 2 on `mtplx doctor`.
    rc = cli.main(["doctor", "--api-key-file", str(tmp_path / "missing-key"), "--json"])
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["error"] == "invalid_api_key"


def test_max_idle_min_zero_disables_watchdog(monkeypatch, tmp_path):
    started_watchdog = []
    seen_sessions = []

    class BoomWatchdog:
        def __init__(self, **_k):
            started_watchdog.append(True)

        def start(self):
            started_watchdog.append("started")

        def stop(self):
            pass

    class FakeMaxSession:
        def __init__(self, *, log=None, reassert_suspended: bool = False):
            self.log = log
            self.reassert_suspended = bool(reassert_suspended)
            self._reassert_suspended = bool(reassert_suspended)
            self.started = False
            self.stopped = False
            self.thermal = {"verified": {"ok": True}}
            seen_sessions.append(self)

        def start(self):
            self.started = True
            return True

        def suspend_reassert(self, suspended: bool = True):
            self._reassert_suspended = bool(suspended)

        def stop(self):
            self.stopped = True

    monkeypatch.delenv("MTPLX_OVERDRIVE_MODE", raising=False)
    monkeypatch.setattr("mtplx.overdrive.detect_fan_count", lambda **_kw: 2)
    monkeypatch.setattr(public, "_MaxIdleWatchdog", BoomWatchdog)
    monkeypatch.setattr("mtplx.thermal.MaxSession", FakeMaxSession)
    monkeypatch.setattr(public, "_port_is_busy", lambda _h, _p: False)
    monkeypatch.setattr(public, "_resolve_runtime_model_path", lambda m, **_k: (m, None))
    monkeypatch.setattr(
        public,
        "_model_gate",
        lambda _m, **_k: ({"compatibility": {"tier": "verified", "can_run": True}}, None),
    )
    monkeypatch.setattr(
        public, "_run_server_child_with_app_parent_watchdog", lambda *_a, **_k: 0
    )

    parser = cli.build_parser()
    # Default overdrive=off: MaxSession owns fan re-assertion (reassert_suspended=False).
    ns = parser.parse_args(
        ["serve", "--model", str(tmp_path), "--max", "--max-idle-min", "0", "--yes"]
    )
    assert public.cmd_serve_public(ns) == 0
    assert started_watchdog == []
    assert len(seen_sessions) == 1
    assert seen_sessions[-1].reassert_suspended is False
    assert seen_sessions[-1].started is True
    assert seen_sessions[-1].stopped is True

    # Overdrive enabled: OverdriveGovernor owns re-assertion, so MaxSession suspends its loop.
    ns_od = parser.parse_args(
        [
            "serve",
            "--model",
            str(tmp_path),
            "--max",
            "--overdrive",
            "balanced",
            "--max-idle-min",
            "0",
            "--yes",
        ]
    )
    assert public.cmd_serve_public(ns_od) == 0
    assert started_watchdog == []
    assert len(seen_sessions) == 2
    assert seen_sessions[-1].reassert_suspended is True
    assert seen_sessions[-1].started is True
    assert seen_sessions[-1].stopped is True

    # Unified --fan-mode overdrive also resolves overdrive_mode != "off" -> reassert_suspended=True.
    ns_fan_od = parser.parse_args(
        [
            "serve",
            "--model",
            str(tmp_path),
            "--fan-mode",
            "overdrive",
            "--max-idle-min",
            "0",
            "--yes",
        ]
    )
    assert public.cmd_serve_public(ns_fan_od) == 0
    assert started_watchdog == []
    assert len(seen_sessions) == 3
    assert seen_sessions[-1].reassert_suspended is True
    assert seen_sessions[-1].started is True
    assert seen_sessions[-1].stopped is True


# ---------------------------------------------------------------------------
# 9. Onboarding polish: back navigation, target port, y/N re-prompt, copy
# ---------------------------------------------------------------------------


def test_onboarding_back_navigation_target_port_and_copy(monkeypatch, capsys):
    assert not hasattr(onboarding, "_optimized_quality_label")

    # Invalid y/N input re-prompts instead of silently treating as False.
    yn_answers = iter(["maybe", "y"])
    monkeypatch.setattr(builtins, "input", lambda _p="": next(yn_answers))
    assert onboarding._prompt_yes_no("Proceed?", default=False) is True
    assert "Please answer y or n." in capsys.readouterr().out

    # Target-aware dashboard companion default port for opencode/hermes vs explicit port.
    seen_panels: list[dict] = []
    monkeypatch.setattr(onboarding, "_choice_panel", lambda **kw: seen_panels.append(kw))
    monkeypatch.setattr(builtins, "input", lambda _p="": "1")
    onboarding.screen_dashboard_companion("opencode", host="127.0.0.1", port=8000, explicit_port=False)
    assert "18083/dashboard" in str(seen_panels[-1]["options"])
    onboarding.screen_dashboard_companion("hermes", host="127.0.0.1", port=8000, explicit_port=False)
    assert "18085/dashboard" in str(seen_panels[-1]["options"])
    onboarding.screen_dashboard_companion("opencode", host="127.0.0.1", port=8000, explicit_port=True)
    assert "8000/dashboard" in str(seen_panels[-1]["options"])

    # Back navigation across all steps in run_onboarding_screens:
    # Step1("1") -> Step2("b") -> Step1("1") -> Step2("2" sustained) -> Step3("b")
    # -> Step2("1" auto) -> Step3("4" opencode) -> OptionalDash("b") -> Step3("5" hermes) -> OptionalDash("1" yes)
    monkeypatch.setattr(onboarding, "_choice_panel", lambda **_kw: None)
    nav_answers = iter(["1", "b", "1", "2", "b", "1", "4", "b", "5", "1"])
    monkeypatch.setattr(builtins, "input", lambda _p="": next(nav_answers))
    state = onboarding.run_onboarding_screens()
    assert state["profile"] == onboarding.PROFILE_AUTO
    assert state["target"] == "hermes"
    assert state["open_dashboard"] is True

    # Summary & confirm_same_as_last surface open_dashboard.
    monkeypatch.setattr(onboarding, "_console", lambda: None)
    onboarding._print_summary(state)
    assert "Dashboard:" in capsys.readouterr().out
    monkeypatch.setattr(builtins, "input", lambda _p="": "")
    assert onboarding.confirm_same_as_last(state) is True
    assert "Dashboard:" in capsys.readouterr().out

    # Server welcome says Three quick questions (no "Up to four").
    onboarding._print_server_welcome()
    srv_welcome = capsys.readouterr().out
    assert "Three quick questions" in srv_welcome
    assert "Up to four" not in srv_welcome

    # Hermes subline does not hardcode "in Terminal".
    iface_captured: dict = {}
    monkeypatch.setattr(onboarding, "_step_panel", lambda **kw: iface_captured.update(kw))
    monkeypatch.setattr(builtins, "input", lambda _p="": "5")
    assert onboarding.screen_interface() == "hermes"
    assert "in Terminal" not in iface_captured["options"][4][2]


# ---------------------------------------------------------------------------
# 10. Round 2 hardening regressions (Findings 5, 6, 7, 8, 9)
# ---------------------------------------------------------------------------


def test_generic_openai_401_rejected_while_mtplx_headers_realm_and_dashboard_accepted():
    """Finding 5: generic OpenAI-compatible 401 must NOT be treated as MTPLX identity."""
    generic_body = json.dumps(
        {
            "error": {
                "type": "authentication_error",
                "code": "invalid_api_key",
                "message": "Invalid API key provided.",
            }
        }
    ).encode("utf-8")

    # Generic OpenAI 401 with no MTPLX marker -> False!
    assert daemon_client._is_mtplx_auth_challenge(401, {}, generic_body) is False
    assert (
        daemon_client._is_mtplx_auth_challenge(
            401, {"WWW-Authenticate": 'Bearer realm="openai"'}, generic_body
        )
        is False
    )

    # MTPLX-specific markers -> True!
    assert (
        daemon_client._is_mtplx_auth_challenge(401, {"X-MTPLX-Server": "1"}, b"")
        is True
    )
    assert (
        daemon_client._is_mtplx_auth_challenge(
            401, {"WWW-Authenticate": 'Bearer realm="mtplx"'}, b""
        )
        is True
    )
    assert (
        daemon_client._is_mtplx_auth_challenge(
            401,
            {},
            json.dumps({"error": {"message": "MTPLX server requires an API key"}}).encode(
                "utf-8"
            ),
        )
        is True
    )

    # Live HTTP check: generic OpenAI proxy 401 never receives our API key.
    class GenericOpenAIProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            self.server.seen_auth.append(  # type: ignore[attr-defined]
                (self.path, self.headers.get("Authorization"), self.headers.get("X-API-Key"))
            )
            if self.path == "/dashboard":
                self.send_error(404)
                return
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(generic_body)))
            self.end_headers()
            self.wfile.write(generic_body)

    with _http_server(GenericOpenAIProxyHandler) as (srv, port):
        occ = daemon_client.classify_port_occupant("127.0.0.1", port, api_key="top-secret")
        assert occ.kind == daemon_client.PORT_AUTH_REQUIRED
        assert occ.mtplx_confirmed is False
        with pytest.raises(urllib.error.URLError):
            daemon_client.open_daemon_request(
                urllib.request.Request(f"http://127.0.0.1:{port}/v1/models"),
                api_key="top-secret",
                timeout=1.0,
            )
        assert all(auth is None and xk is None for _p, auth, xk in srv.seen_auth)  # type: ignore[attr-defined]

    # Legacy MTPLX daemon (no X-MTPLX-Server / realm header, only /dashboard) still verifies!
    class LegacyMtplxHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            if self.path == "/dashboard":
                body = b"<html><title>MTPLX Dashboard</title></html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.headers.get("Authorization") == "Bearer legacy-key":
                body = json.dumps({"ok": True, "model": "legacy-m", "startup": {"pid": 1}}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(generic_body)))
            self.end_headers()
            self.wfile.write(generic_body)

    with _http_server(LegacyMtplxHandler) as (_srv, port):
        occ = daemon_client.classify_port_occupant("127.0.0.1", port, api_key="legacy-key")
        assert occ.kind == daemon_client.PORT_MTPLX_SERVER
        assert occ.daemon is not None and occ.daemon.model == "legacy-m"


def test_aime_stream_routes_through_open_daemon_request_with_none_timeout(monkeypatch):
    """Finding 5: AIME SSE stream must route through open_daemon_request(..., timeout=None)."""
    seen_calls: list[dict] = []

    class _FakeJsonResponse:
        def __init__(self, payload: dict):
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._raw

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _FakeStream:
        def __enter__(self):
            return iter([b'data: {"event": "run_done", "score": 1.0, "correct": 1, "total": 1}\n'])

        def __exit__(self, *_a):
            return False

    def fake_open_daemon_request(req, *, api_key=None, timeout=5.0, verify_origin=True):
        seen_calls.append(
            {
                "url": req.full_url,
                "api_key": api_key,
                "timeout": timeout,
                "pre_auth": req.get_header("Authorization"),
            }
        )
        if req.full_url.endswith("/stream"):
            return _FakeStream()
        if req.full_url.endswith("/health"):
            return _FakeJsonResponse({"ok": True, "model": "m"})
        return _FakeJsonResponse({"active": None})

    monkeypatch.setattr(daemon_client, "open_daemon_request", fake_open_daemon_request)
    monkeypatch.setattr(
        public,
        "_http_post_json",
        lambda *_a, **_kw: {"ok": True, "json": {"run_id": "r123", "total": 1}},
    )
    monkeypatch.setattr(public, "_print_aime_summary", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("raw urlopen must not be called")),
    )

    rc = public._cmd_bench_aime(
        SimpleNamespace(
            url="http://127.0.0.1:8000",
            port=8000,
            quick=True,
            json=False,
            api_key="aime-secret",
            api_key_file=None,
            _cli_flags={"url"},
        )
    )
    assert rc == 0
    stream_calls = [c for c in seen_calls if c["url"].endswith("/stream")]
    assert stream_calls == [
        {
            "url": "http://127.0.0.1:8000/v1/mtplx/benchmarks/aime/r123/stream",
            "api_key": "aime-secret",
            "timeout": None,
            "pre_auth": None,
        }
    ]


def test_stop_daemon_refuses_empty_lsof_and_recycled_pid_even_on_same_port(monkeypatch):
    """Finding 6: empty lsof must refuse SIGTERM; recycled PID on same port must refuse SIGKILL."""
    target_pid = os.getpid()

    class _HealthyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            body = json.dumps(
                {"ok": True, "model": "m", "startup": {"pid": target_pid, "launch_id": None}}
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    # (a) Empty lsof refuses SIGTERM even if _pid_looks_like_local_mtplx would say True.
    with _http_server(_HealthyHandler) as (_srv, port):
        monkeypatch.setattr(daemon_client, "listening_process_ids", lambda _p: [])
        monkeypatch.setattr(daemon_client, "_pid_looks_like_local_mtplx", lambda _pid: True)
        signaled: list[tuple[int, int]] = []
        res = daemon_client.stop_daemon(
            "127.0.0.1", port, kill=lambda p, s: signaled.append((p, s))
        )
        assert res["ok"] is False
        assert res["reason"] == "pid_unverified"
        assert signaled == []

    # (b) Recycled PID on the SAME port (daemon.pid still in listening_process_ids!)
    #     whose process identity changed before SIGKILL MUST be refused.
    with _http_server(_HealthyHandler) as (_srv, port):
        monkeypatch.setattr(daemon_client, "listening_process_ids", lambda _p: [target_pid])
        monkeypatch.setattr(daemon_client, "process_app_launch_id", lambda _pid: None)
        identities = iter(
            [
                ("Mon Nov 26 06:00:00 2026", "python -m mtplx serve"),
                ("Mon Nov 26 06:00:05 2026", "/usr/bin/other-app"),
            ]
        )
        monkeypatch.setattr(daemon_client, "_process_identity", lambda _pid: next(identities))
        signaled = []
        res = daemon_client.stop_daemon(
            "127.0.0.1",
            port,
            grace_s=0.0,
            kill=lambda p, s: signaled.append((p, s)),
            sleep=lambda _s: None,
        )
        assert res["ok"] is False
        assert res["reason"] == "pid_changed"
        assert signal.SIGTERM in [s for _p, s in signaled]
        assert signal.SIGKILL not in [s for _p, s in signaled]


def test_jit_dict_health_discovery_and_router_pid_selection():
    """Finding 7: recognize cold dict jit health and target jit.router_pid over child startup.pid."""
    cold_jit = {
        "ok": True,
        "model": None,
        "jit": {"enabled": True, "loaded_model": None, "router_pid": 7777},
    }
    assert daemon_client._is_mtplx_health_payload(cold_jit) is True
    cold_daemon = daemon_client._daemon_from_health_payload("127.0.0.1", 8000, cold_jit)
    assert cold_daemon.pid == 7777

    warm_jit = {
        "ok": True,
        "model": "mtplx-qwen38-27b-optimized-speed",
        "startup": {"pid": 8888, "launch_id": "app-1"},
        "jit": {"enabled": True, "loaded_model": "mtplx-qwen38-27b-optimized-speed", "router_pid": 7777},
    }
    assert daemon_client._is_mtplx_health_payload(warm_jit) is True
    warm_daemon = daemon_client._daemon_from_health_payload("127.0.0.1", 8000, warm_jit)
    assert warm_daemon.pid == 7777


def test_start_cli_keyed_daemon_attach_guard_passes_api_key_and_explicit_port(monkeypatch):
    """Finding 8 (Law 5): start cli must pass api_key & explicit port to attach guard and never double-load."""

    class _KeyedDaemonHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            if self.headers.get("Authorization") != "Bearer cli-secret":
                body = json.dumps({"error": {"message": "unauthorized"}}).encode("utf-8")
                self.send_response(401)
                self.send_header("X-MTPLX-Server", "1")
                self.send_header("WWW-Authenticate", 'Bearer realm="mtplx"')
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = json.dumps(
                {
                    "ok": True,
                    "model": "mtplx-keyed-model",
                    "model_path": "/models/keyed",
                    "startup": {"pid": os.getpid(), "launch_id": None, "api_key_required": True},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    monkeypatch.setenv("MTPLX_START_ATTACH_PROBE", "on")
    monkeypatch.delenv("MTPLX_API_KEY", raising=False)
    monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (18999,))
    monkeypatch.setattr("mtplx.app_settings.read_app_settings", lambda: None)

    with _http_server(_KeyedDaemonHandler) as (_srv, custom_port):
        # 1) With explicit --port and --api-key, attach guard finds keyed daemon and attaches with key.
        attached: list[tuple[int, str | None]] = []
        monkeypatch.setattr(
            daemon_client,
            "run_attach_chat",
            lambda daemon, *, api_key=None, prompt=None: (
                attached.append((daemon.port, api_key)) or 0
            ),
        )
        args_with_key = SimpleNamespace(
            host="127.0.0.1",
            port=custom_port,
            api_key="cli-secret",
            api_key_file=None,
            prompt="hi",
            yes=True,
            _model_explicit=False,
        )
        code = public._terminal_chat_attach_guard(
            args_with_key, runtime_model="/models/keyed"
        )
        assert code == 0
        assert attached == [(custom_port, "cli-secret")]

        # 2) Without api_key, confirmed keyed MTPLX daemon on custom_port MUST refuse parallel load (code 2).
        args_no_key = SimpleNamespace(
            host="127.0.0.1",
            port=custom_port,
            api_key=None,
            api_key_file=None,
            prompt="hi",
            yes=True,
            _model_explicit=False,
        )
        refused_code = public._terminal_chat_attach_guard(
            args_no_key, runtime_model="/models/keyed"
        )
        assert refused_code == 2

        # 3) Early pre-check for target="cli" also refuses before model download/load.
        early_refused = public._quickstart_probe_terminal_daemon(
            args_no_key, target="cli", cli_flags={"port"}
        )
        assert early_refused == 2


def test_toml_lines_handles_escaped_triple_quotes_inside_multiline_basic_string():
    """Finding 9: escaped quotes/backslashes inside \"\"\"...\"\"\" must not split or corrupt top-level keys."""
    original = (
        'note = """first line \\"\\"\\"\n'
        'profile = "fake-inside-string"\n'
        'tail with escaped backslash \\\\"""\n'
        'profile = "sustained"\n'
        '[other]\n'
        'value = 1\n'
    )
    updated = toml_lines.set_top_level_values(original, {"profile": "turbo"})
    parsed = tomllib.loads(updated)
    assert parsed["profile"] == "turbo"
    assert 'profile = "fake-inside-string"' in parsed["note"]
    assert parsed["note"].endswith("\\")
    assert parsed["other"]["value"] == 1
    assert updated.count('profile = "turbo"') == 1
    assert 'profile = "sustained"' not in updated


# ---------------------------------------------------------------------------
# 11. Round 3 hardening regressions (R2.6, R2.8)
# ---------------------------------------------------------------------------


def test_r2_6_lsof_bind_address_matching_and_jit_router_grace(monkeypatch):
    """R2.6: listener verification matches bind address + port, and JIT router gets >=15s grace."""
    lsof_output = "\n".join(
        [
            "p1111",
            "f3",
            "tIPv4",
            "n127.0.0.1:8000",
            "p2222",
            "f4",
            "tIPv4",
            "n127.0.0.2:8000",
            "p3333",
            "f5",
            "tIPv6",
            "n[::1]:8000",
            "p4444",
            "f6",
            "tIPv4",
            "n*:8000",
            "p5555",
            "f7",
            "tIPv6",
            "n*:8000",
            "p6666",
            "f8",
            "tIPv4",
            "n127.0.0.1:9000",
        ]
    )
    assert daemon_client._parse_lsof_listening_pids(lsof_output, 8000, host="127.0.0.1") == [
        1111,
        4444,
        5555,
    ]
    assert daemon_client._parse_lsof_listening_pids(lsof_output, 8000, host="127.0.0.2") == [
        2222,
        4444,
        5555,
    ]
    # IPv4-only wildcard (p4444) and 127.0.0.1 (p1111) MUST NOT authorize ::1!
    assert daemon_client._parse_lsof_listening_pids(lsof_output, 8000, host="::1") == [
        3333,
        5555,
    ]

    # stop_daemon refuses to cross-authorize a PID bound only on another local IP (127.0.0.2 vs 127.0.0.1).
    other_ip_pid = 2222

    class _JitHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            body = json.dumps(
                {
                    "ok": True,
                    "model": "m",
                    "jit": {"enabled": True, "loaded_model": "m", "router_pid": other_ip_pid},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with _http_server(_JitHandler) as (_srv, port):
        only_other_ip_lsof = f"p{other_ip_pid}\nf4\ntIPv4\nn127.0.0.2:{port}\n"
        monkeypatch.setattr(
            daemon_client.subprocess,
            "run",
            lambda *_a, **_kw: SimpleNamespace(stdout=only_other_ip_lsof, returncode=0),
        )
        signaled: list[tuple[int, int]] = []
        refused = daemon_client.stop_daemon(
            "127.0.0.1", port, kill=lambda p, s: signaled.append((p, s))
        )
        assert refused["ok"] is False
        assert refused["reason"] == "pid_unverified"
        assert signaled == []

        # When bound on 127.0.0.1, stop_daemon waits at least 15.0s for a JIT router before SIGKILL.
        matching_ip_lsof = f"p{other_ip_pid}\nf4\ntIPv4\nn127.0.0.1:{port}\n"
        monkeypatch.setattr(
            daemon_client.subprocess,
            "run",
            lambda *_a, **_kw: SimpleNamespace(stdout=matching_ip_lsof, returncode=0),
        )
        monkeypatch.setattr(daemon_client, "process_app_launch_id", lambda _pid: "app-jit-1")
        now = {"t": 100.0}
        slept_total = {"s": 0.0}

        def fake_sleep(dt: float) -> None:
            now["t"] += dt
            slept_total["s"] += dt

        signaled = []
        res = daemon_client.stop_daemon(
            "127.0.0.1",
            port,
            kill=lambda p, s: signaled.append((p, s)),
            sleep=fake_sleep,
            clock=lambda: now["t"],
        )
        assert res["ok"] is True
        assert res["signal"] == "SIGKILL"
        assert round(slept_total["s"], 6) >= 15.0
        assert (other_ip_pid, signal.SIGTERM) in signaled
        assert (other_ip_pid, signal.SIGKILL) in signaled


def test_r2_8_explicit_port_probes_only_explicit_port_and_loading_jit_worker_blocks_load(
    monkeypatch,
):
    """R2.8: explicit --port never probes/leaks key to default ports; loading JIT worker blocks in-process load."""
    seen_default_requests: list[tuple[str, str | None]] = []

    class _DefaultPortDaemon(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            seen_default_requests.append((self.path, self.headers.get("Authorization")))
            body = json.dumps({"error": {"message": "MTPLX auth required"}}).encode("utf-8")
            self.send_response(401)
            self.send_header("X-MTPLX-Server", "1")
            self.send_header("WWW-Authenticate", 'Bearer realm="mtplx"')
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class _LoadingJitDaemon(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, *_a):
            return

        def do_GET(self):
            body = json.dumps(
                {
                    "ok": True,
                    "model": None,
                    "loading": True,
                    "jit": {
                        "enabled": True,
                        "loaded_model": None,
                        "loading": True,
                        "loading_model": "mtplx-qwen38-27b-optimized-speed",
                        "router_pid": os.getpid(),
                        "worker_pid": os.getpid() + 1,
                    },
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    monkeypatch.setenv("MTPLX_START_ATTACH_PROBE", "on")
    monkeypatch.delenv("MTPLX_API_KEY", raising=False)
    monkeypatch.setattr("mtplx.app_settings.read_app_settings", lambda: None)

    with _http_server(_DefaultPortDaemon) as (_def_srv, default_port):
        monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (default_port,))

        # 1) Explicit --port to an unused port probes ONLY that port, NEVER default_port,
        #    and NEVER sends api_key to default_port!
        unused_port = default_port + 1
        args_explicit = SimpleNamespace(
            host="127.0.0.1",
            port=unused_port,
            api_key="super-secret",
            api_key_file=None,
            yes=True,
            _model_explicit=False,
            _cli_flags={"port", "api_key"},
        )
        assert public._terminal_attach_probe_ports(args_explicit) == (unused_port,)
        assert public._quickstart_probe_terminal_daemon(
            args_explicit, target="cli", cli_flags={"port", "api_key"}
        ) is None
        assert public._terminal_chat_attach_guard(
            args_explicit, runtime_model="/models/example"
        ) is None
        assert seen_default_requests == []

    # 2) Loading JIT router (model=None, loading=True / jit.loading=True / worker_pid) MUST block
    #    both early pre-check AND attach guard from loading a second model in-process!
    with _http_server(_LoadingJitDaemon) as (_jit_srv, jit_port):
        monkeypatch.setattr(daemon_client, "default_probe_ports", lambda: (jit_port,))
        args_default = SimpleNamespace(
            host="127.0.0.1",
            port=8000,
            api_key=None,
            api_key_file=None,
            yes=True,
            _model_explicit=False,
            _cli_flags=set(),
        )
        assert public._quickstart_probe_terminal_daemon(
            args_default, target="cli", cli_flags=set()
        ) == 2
        assert public._terminal_chat_attach_guard(
            args_default, runtime_model="/models/example"
        ) == 2

        # Also verify worker_pid-only / state="loading" health payload blocks even without loading=True.
        worker_pid_daemon = daemon_client.RunningDaemon(
            host="127.0.0.1",
            port=jit_port,
            model=None,
            model_path=None,
            launch_id=None,
            pid=os.getpid(),
            api_key_required=False,
            health={"ok": True, "model": None, "jit": {"enabled": True, "router_pid": 100, "worker_pid": 200}},
        )
        assert public._daemon_is_loading_worker(worker_pid_daemon)[0] is True
