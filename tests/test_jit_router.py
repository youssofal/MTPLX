"""`mtplx serve --jit`: the router swaps one `mtplx serve` child per model.

The child is a stand-in HTTP server, so nothing here loads a model.
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import signal
import subprocess
import sys
import textwrap
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from mtplx.memory_plan import GIB, NGRAM_TABLE_FILENAME
from mtplx.server import jit_router
from mtplx.server.jit_router import (
    JitError,
    JitModel,
    ModelSupervisor,
    child_serve_argv,
    child_serve_env,
)
from mtplx.system_memory import SystemMemory

FAKE_CHILD = textwrap.dedent(
    """
    import json, os, sys, time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit

    argv = sys.argv
    port = int(argv[argv.index("--port") + 1])
    model = argv[argv.index("--model") + 1]

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def _json(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            parsed = urlsplit(self.path)
            qs = parse_qs(parsed.query)
            if "sleep" in qs:
                time.sleep(float(qs["sleep"][0]))
            if parsed.path == "/health":
                self._json({"ok": True, "model": model, "pid": os.getpid()})
            elif parsed.path.startswith("/v1/models"):
                self._json({"object": "list", "data": [
                    {"id": model, "capability": "chat", "context_length": 4096}]})
            elif parsed.path == "/echo-headers":
                self._json({"headers": {k.lower(): v for k, v in self.headers.items()}})
            else:
                self._json({"path": parsed.path, "served_by": model})
        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            if req.get("echo_headers"):
                self._json({
                    "served_by": model,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                })
                return
            if req.get("fail_status"):
                self._json(
                    {"error": {"message": "upstream failure", "code": req.get("fail_code", "bad_request")}},
                    status=int(req["fail_status"]),
                )
                return
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for piece in ("a", "b"):
                    self.wfile.write(("data: " + json.dumps({"model": model, "t": piece}) + "\\n\\n").encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\\n\\n")
                self.close_connection = True
            else:
                time.sleep(req.get("sleep", 0))
                self._json({"served_by": model, "path": self.path})

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
    """
)


@pytest.fixture
def fake_script(tmp_path):
    path = tmp_path / "fake_child.py"
    path.write_text(FAKE_CHILD)
    return path


def _models():
    return [
        JitModel("Org/Alpha", "/m/alpha", 10.0, frozenset({"org/alpha", "alpha"})),
        JitModel("Org/Beta", "/m/beta", 20.0, frozenset({"org/beta", "beta"})),
        JitModel("Org/Huge", "/m/huge", 900.0, frozenset({"org/huge"})),
    ]


@pytest.fixture
def supervisor(fake_script):
    spawned: list[subprocess.Popen] = []

    def spawn(argv):
        # argv is the real `mtplx serve` command; run the stand-in instead.
        port = argv[argv.index("--port") + 1]
        model = argv[argv.index("--model") + 1]
        proc = subprocess.Popen(
            [sys.executable, str(fake_script), "--port", port, "--model", model],
            start_new_session=True,
        )
        spawned.append(proc)
        return proc

    sup = ModelSupervisor(
        raw_argv=["serve", "--jit", "--port", "8000", "--depth", "3"],
        discover=_models,
        spawn=spawn,
        ready_timeout_s=30.0,
        stop_grace_s=5.0,
        ram_gib=128.0,
    )
    sup.spawned = spawned
    yield sup
    sup.shutdown()


@pytest.fixture
def router(supervisor):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(supervisor, api_key=None)
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def _request(port, method, path, payload=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    body = json.dumps(payload).encode() if payload is not None else None
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, data


def _json(port, method, path, payload=None, headers=None):
    status, data = _request(port, method, path, payload, headers)
    return status, json.loads(data)


def _write_sparse_file(path: Path, size_bytes: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.truncate(size_bytes)


def _parse_sse_frames(text: str) -> list[tuple[str | None, str]]:
    frames: list[tuple[str | None, str]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        event: str | None = None
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            frames.append((event, "\n".join(data_lines)))
    return frames


# -- Original PR #659 behavior tests -----------------------------------------


def test_child_argv_keeps_user_flags_and_drops_router_flags():
    argv = child_serve_argv(
        [
            "serve",
            "--jit",
            "--jit-models=a,b",
            "--model",
            "x",
            "--host=0.0.0.0",
            "--port",
            "8000",
            "--api-key",
            "secret",
            "--api-key-file",
            "/tmp/key",
            "--no-auth",
            "--trust-network",
            "--depth",
            "3",
            "--no-stats-footer",
        ],
        model_ref="/m/alpha",
        port=5555,
    )
    assert argv[1:5] == ["-P", "-m", "mtplx.cli", "serve"]
    assert argv[5:] == [
        "--model",
        "/m/alpha",
        "--host",
        "127.0.0.1",
        "--port",
        "5555",
        "--no-auth",
        "--depth",
        "3",
        "--no-stats-footer",
    ]
    assert "secret" not in argv
    assert "/tmp/key" not in argv
    assert "--trust-network" not in argv
    assert argv.count("--no-auth") == 1


def test_first_request_loads_the_named_model(router, supervisor):
    status, body = _json(
        router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"}
    )
    assert status == 200
    assert body["served_by"] == "/m/alpha"
    assert supervisor.current.model_id == "Org/Alpha"


def test_switching_models_replaces_the_child(router, supervisor):
    _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})
    first = supervisor.spawned[0]
    status, body = _json(router, "POST", "/v1/chat/completions", {"model": "beta"})
    assert status == 200 and body["served_by"] == "/m/beta"
    assert first.poll() is not None, "the old child must be gone, not orphaned"
    assert len(supervisor.spawned) == 2
    # Same model again reuses the running child.
    _json(router, "POST", "/v1/chat/completions", {"model": "Org/Beta"})
    assert len(supervisor.spawned) == 2


def test_swap_waits_for_requests_in_flight(router, supervisor):
    results = {}

    def slow():
        results["slow"] = _json(
            router, "POST", "/v1/chat/completions", {"model": "Org/Alpha", "sleep": 1.5}
        )

    thread = threading.Thread(target=slow)
    thread.start()
    time.sleep(0.5)
    started = time.monotonic()
    status, body = _json(router, "POST", "/v1/chat/completions", {"model": "Org/Beta"})
    thread.join()
    assert status == 200 and body["served_by"] == "/m/beta"
    assert results["slow"][0] == 200, "the in-flight request must finish"
    assert results["slow"][1]["served_by"] == "/m/alpha"
    assert time.monotonic() - started > 0.8


def test_unknown_model_is_404_and_leaves_loaded_model_alone(router, supervisor):
    _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})
    status, body = _json(router, "POST", "/v1/chat/completions", {"model": "gpt-4"})
    assert status == 404
    assert body["error"]["code"] == "model_not_found"
    assert "Org/Alpha" in body["error"]["message"]
    assert supervisor.current.model_id == "Org/Alpha"


def test_model_too_big_is_refused_before_stopping_the_loaded_one(router, supervisor):
    _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})
    status, body = _json(router, "POST", "/v1/chat/completions", {"model": "Org/Huge"})
    assert status == 503 and body["error"]["code"] == "model_does_not_fit"
    assert supervisor.current.model_id == "Org/Alpha"
    status, _ = _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})
    assert status == 200 and len(supervisor.spawned) == 1


def test_model_less_request_uses_loaded_model_else_asks(router, supervisor):
    status, body = _json(router, "POST", "/v1/chat/completions", {})
    assert status == 400 and body["error"]["code"] == "model_required"
    _json(router, "POST", "/v1/chat/completions", {"model": "Org/Beta"})
    status, body = _json(router, "POST", "/v1/chat/completions", {})
    assert status == 200 and body["served_by"] == "/m/beta"


def test_idle_model_is_unloaded_and_reloaded_on_demand(fake_script, supervisor):
    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=_models,
        spawn=supervisor._spawn,
        ready_timeout_s=30.0,
        stop_grace_s=5.0,
        ram_gib=128.0,
        idle_unload_s=0.6,
    )
    try:
        model = sup.resolve("Org/Alpha")
        sup.acquire(model)
        first = supervisor.spawned[-1]
        time.sleep(1.2)
        assert sup.current == model, "a request in flight keeps the model loaded"
        sup.release()
        deadline = time.monotonic() + 10
        while sup.current is not None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert sup.current is None and first.poll() is not None
        sup.acquire(model)
        assert sup.current == model and supervisor.spawned[-1] is not first
        sup.release()
    finally:
        sup.shutdown()


def test_idle_flag_is_not_forwarded_to_children():
    argv = child_serve_argv(
        ["serve", "--jit", "--jit-idle-unload", "300", "--depth", "3"],
        model_ref="/m/a",
        port=1,
    )
    assert "--jit-idle-unload" not in argv and "300" not in argv


def test_streaming_request_gets_events_and_a_keepalive_while_loading(
    router, supervisor, monkeypatch
):
    monkeypatch.setattr(jit_router, "KEEPALIVE_INTERVAL_S", 0.2)
    status, data = _request(
        router, "POST", "/v1/chat/completions", {"model": "Org/Alpha", "stream": True}
    )
    text = data.decode()
    assert status == 200
    assert text.startswith(": loading model")
    assert '"t": "a"' in text and text.rstrip().endswith("data: [DONE]")


def test_streaming_load_failure_is_an_sse_error_frame(router, supervisor):
    supervisor._check_fits = lambda model: None
    supervisor._spawn = lambda argv: subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(3)"]
    )
    status, data = _request(
        router, "POST", "/v1/chat/completions", {"model": "Org/Alpha", "stream": True}
    )
    assert status == 200
    assert "model_failed_to_load" in data.decode()
    assert data.decode().rstrip().endswith("data: [DONE]")


def test_models_lists_every_installed_model_and_marks_the_loaded_one(router, supervisor):
    status, body = _json(router, "GET", "/v1/models")
    assert status == 200
    assert [m["id"] for m in body["data"]] == ["Org/Alpha", "Org/Beta", "Org/Huge"]
    assert not any(m["loaded"] for m in body["data"])
    _json(router, "POST", "/v1/chat/completions", {"model": "Org/Beta"})
    _, body = _json(router, "GET", "/v1/models")
    loaded = [m for m in body["data"] if m["loaded"]]
    assert [m["id"] for m in loaded] == ["Org/Beta"]
    assert loaded[0]["context_length"] == 4096


def test_health_reports_router_with_or_without_a_model(router, supervisor):
    _, body = _json(router, "GET", "/health")
    assert body["ok"] is True and body["model"] is None
    assert body["jit"]["loaded_model"] is None
    _json(router, "POST", "/v1/messages", {"model": "Org/Alpha"})
    _, body = _json(router, "GET", "/health")
    assert body["model"] == "/m/alpha" and body["jit"]["loaded_model"] == "Org/Alpha"


def test_other_paths_pass_through_once_a_model_is_loaded(router, supervisor):
    status, body = _json(router, "GET", "/metrics")
    assert status == 503 and body["error"]["code"] == "no_model_loaded"
    _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})
    status, body = _json(router, "GET", "/admin/sessions")
    assert status == 200 and body["path"] == "/admin/sessions"


def test_api_key_is_enforced_by_the_router(supervisor):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(supervisor, api_key="s3cret")
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _request(port, "GET", "/v1/models")[0] == 401
        assert _request(port, "GET", "/health")[0] == 200
        ok = _request(
            port, "GET", "/v1/models", headers={"Authorization": "Bearer s3cret"}
        )
        assert ok[0] == 200
    finally:
        server.shutdown()
        server.server_close()


def test_discover_lists_only_installed_models_and_honours_the_allowlist(tmp_path):
    for name in (
        "Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed",
        "Youssofal--Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
    ):
        (tmp_path / name).mkdir()
    from mtplx import model_catalog

    real = model_catalog._is_complete_install
    model_catalog._is_complete_install = lambda path: True
    try:
        found = jit_router.discover_models(cache_dir=str(tmp_path))
        ids = {m.model_id for m in found}
        assert ids == {
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed",
            "Youssofal/Qwen3.6-35B-A3B-MTPLX-Optimized-Balance",
        }
        speed = next(
            m for m in found if m.model_id.endswith("27B-MTPLX-Optimized-Speed")
        )
        assert "mtplx-qwen38-27b-optimized-speed" in speed.names
        limited = jit_router.discover_models(
            cache_dir=str(tmp_path),
            allow=["Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"],
        )
        assert [m.model_id for m in limited] == [
            "Youssofal/Qwen3.8-27B-MTPLX-Optimized-Speed"
        ]
    finally:
        model_catalog._is_complete_install = real


# -- Defect 1: Orphaned wired child on SIGTERM / shutdown during cold load ---


def test_shutdown_during_cold_load_terminates_loading_proc():
    spawned: list[subprocess.Popen] = []
    started = threading.Event()

    def slow_spawn(argv):
        # Never listens on the port, simulating a child mid-weight-load.
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            start_new_session=True,
        )
        spawned.append(proc)
        started.set()
        return proc

    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=_models,
        spawn=slow_spawn,
        ready_timeout_s=30.0,
        stop_grace_s=2.0,
        ram_gib=128.0,
    )
    errors: list[BaseException] = []

    def loader():
        try:
            sup.acquire(sup.resolve("Org/Alpha"))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=loader)
    thread.start()
    assert started.wait(timeout=5.0)
    # Wait until supervisor has recorded _loading_proc.
    deadline = time.monotonic() + 5.0
    while sup._loading_proc is None and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sup._loading_proc is spawned[0]
    assert sup._proc is None

    sup.shutdown()
    thread.join(timeout=5.0)

    assert not thread.is_alive()
    assert spawned[0].poll() is not None, "loading child must be terminated on shutdown"
    assert sup._loading_proc is None
    assert len(errors) == 1 and isinstance(errors[0], JitError)
    assert errors[0].code == "server_shutting_down"


# -- Defect 2: Swap starvation under continuous traffic to outgoing model ----


def _wait_leases(supervisor: ModelSupervisor, predicate, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate(supervisor._leases) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert predicate(supervisor._leases)


def test_pending_swap_blocks_new_leases_and_is_not_starved(router, supervisor):
    # Preload Org/Alpha and wait for its handler thread to release the lease.
    assert _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})[0] == 200
    _wait_leases(supervisor, lambda n: n == 0)

    order: list[str] = []
    results: dict[str, tuple[int, dict]] = {}
    order_lock = threading.Lock()

    def run_req(name: str, payload: dict):
        res = _json(router, "POST", "/v1/chat/completions", payload)
        with order_lock:
            results[name] = res
            order.append(name)

    # Start an in-flight request on Alpha that holds a lease for 1.0s.
    t_a1 = threading.Thread(
        target=run_req, args=("a1", {"model": "Org/Alpha", "sleep": 1.0})
    )
    t_a1.start()
    _wait_leases(supervisor, lambda n: n >= 1)

    # Queue a swap to Beta while a1 is still holding its lease on Alpha.
    t_beta = threading.Thread(
        target=run_req, args=("beta", {"model": "Org/Beta"})
    )
    t_beta.start()
    deadline = time.monotonic() + 5.0
    while supervisor._swapping_to != "Org/Beta" and time.monotonic() < deadline:
        time.sleep(0.02)
    assert (
        supervisor._swapping_to == "Org/Beta"
    ), "swap must reserve _swapping_to BEFORE waiting for _leases == 0"

    # Now fire new requests for Alpha while a1 is STILL running: they must NOT
    # sneak new leases onto Alpha and starve Beta.
    t_a2 = threading.Thread(
        target=run_req, args=("a2", {"model": "Org/Alpha"})
    )
    t_a3 = threading.Thread(
        target=run_req, args=("a3", {"model": "Org/Alpha"})
    )
    t_a2.start()
    t_a3.start()

    for t in (t_a1, t_beta, t_a2, t_a3):
        t.join(timeout=20.0)
        assert not t.is_alive()

    assert results["a1"] == (200, {"served_by": "/m/alpha", "path": "/v1/chat/completions"})
    assert results["beta"] == (200, {"served_by": "/m/beta", "path": "/v1/chat/completions"})
    assert results["a2"][0] == 200 and results["a3"][0] == 200
    assert order.index("a1") < order.index("beta")
    assert order.index("beta") < order.index("a2")
    assert order.index("beta") < order.index("a3")


# -- Defect 3: Auth leaks (--no-auth, env scrubbing, header stripping, timing)


def test_child_serve_env_scrubs_auth_variables(monkeypatch):
    monkeypatch.setenv("MTPLX_API_KEY", "top-secret-key")
    monkeypatch.setenv("MTPLX_AUTH", "legacy-secret")
    monkeypatch.setenv("MTPLX_API_KEY_FILE", "/tmp/secret-key-file")
    monkeypatch.setenv("MTPLX_CUSTOM_KEEP", "keep-me")

    env = child_serve_env()
    assert "MTPLX_API_KEY" not in env
    assert "MTPLX_AUTH" not in env
    assert "MTPLX_API_KEY_FILE" not in env
    assert env["MTPLX_CUSTOM_KEEP"] == "keep-me"


def test_spawn_child_passes_scrubbed_env_and_new_session(monkeypatch):
    captured: dict[str, object] = {}

    class DummyProc:
        pid = 12345

    def fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return DummyProc()

    monkeypatch.setenv("MTPLX_API_KEY", "env-secret")
    monkeypatch.setenv("MTPLX_AUTH", "legacy-secret")
    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    ModelSupervisor._spawn_child(["python", "-m", "mtplx.cli", "serve", "--no-auth"])
    env = captured["kwargs"]["env"]
    assert captured["kwargs"]["start_new_session"] is True
    assert "MTPLX_API_KEY" not in env
    assert "MTPLX_AUTH" not in env


def test_proxy_strips_authorization_and_x_api_key_headers(supervisor):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(supervisor, api_key="s3cret")
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        # Routed POST with Bearer token + X-API-Key + custom header.
        status, body = _json(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "Org/Alpha", "echo_headers": True},
            headers={
                "Authorization": "Bearer s3cret",
                "X-API-Key": "s3cret",
                "X-MTPLX-Client": "hermes",
            },
        )
        assert status == 200
        assert "authorization" not in body["headers"]
        assert "x-api-key" not in body["headers"]
        assert body["headers"]["x-mtplx-client"] == "hermes"

        # Passthrough GET must also strip auth headers.
        status, body = _json(
            port,
            "GET",
            "/echo-headers",
            headers={
                "Authorization": "Bearer s3cret",
                "X-API-Key": "s3cret",
                "X-Custom": "ok",
            },
        )
        assert status == 200
        assert "authorization" not in body["headers"]
        assert "x-api-key" not in body["headers"]
        assert body["headers"]["x-custom"] == "ok"
    finally:
        server.shutdown()
        server.server_close()


def test_authorized_uses_secrets_compare_digest_and_handles_edge_cases(
    supervisor, monkeypatch
):
    calls: list[tuple[bytes, bytes]] = []
    real_compare = secrets.compare_digest

    def spy_compare(a, b):
        calls.append((a, b))
        return real_compare(a, b)

    monkeypatch.setattr(jit_router.secrets, "compare_digest", spy_compare)

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(supervisor, api_key="s3cret")
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert (
            _request(port, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})[0]
            == 401
        )
        assert (
            _request(port, "GET", "/v1/models", headers={"x-api-key": "s3cret"})[0]
            == 200
        )
        assert (
            _request(port, "GET", "/v1/models", headers={"Authorization": "Bearer s3cret"})[0]
            == 200
        )
        assert len(calls) == 3
    finally:
        server.shutdown()
        server.server_close()


# -- Defect 4: Warm SSE streams + /v1/responses error frames -----------------


def test_warm_streaming_request_has_no_loading_comment_and_forwards_upstream_errors(
    router, supervisor
):
    # Warm up Org/Alpha first.
    assert _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})[0] == 200

    # Warm stream succeeds with NO injected ": loading model" keepalive comment.
    status, data = _request(
        router, "POST", "/v1/chat/completions", {"model": "Org/Alpha", "stream": True}
    )
    text = data.decode()
    assert status == 200
    assert ": loading model" not in text
    assert text.startswith("data: ")
    assert '"t": "a"' in text and text.rstrip().endswith("data: [DONE]")

    # Warm stream hitting upstream 400 / 503 / 507 must return the REAL status
    # code instead of masking it behind HTTP 200.
    for code in (400, 503, 507):
        status, body = _json(
            router,
            "POST",
            "/v1/chat/completions",
            {"model": "Org/Alpha", "stream": True, "fail_status": code},
        )
        assert status == code, f"warm stream swallowed upstream {code} behind {status}"
        assert body["error"]["message"] == "upstream failure"

    # Same for warm /v1/responses streaming errors.
    status, body = _json(
        router,
        "POST",
        "/v1/responses",
        {"model": "Org/Alpha", "stream": True, "fail_status": 507},
    )
    assert status == 507
    assert body["error"]["message"] == "upstream failure"


def test_cold_streaming_responses_load_failure_emits_responses_sse_error_frames(
    router, supervisor
):
    supervisor._check_fits = lambda model: None
    supervisor._spawn = lambda argv: subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.exit(4)"]
    )
    status, data = _request(
        router,
        "POST",
        "/v1/responses",
        {"model": "Org/Alpha", "input": "hello", "stream": True},
    )
    text = data.decode()
    assert status == 200
    assert text.startswith(": loading model")
    assert "data: [DONE]" not in text

    frames = _parse_sse_frames(text)
    assert [ev for ev, _ in frames] == ["error", "response.failed"]
    err_payload = json.loads(frames[0][1])
    failed_payload = json.loads(frames[1][1])
    assert err_payload["type"] == "error"
    assert err_payload["code"] == "model_failed_to_load"
    assert failed_payload["type"] == "response.failed"
    assert failed_payload["response"]["status"] == "failed"
    assert failed_payload["response"]["error"]["code"] == "model_failed_to_load"
    assert failed_payload["response"]["model"] == "Org/Alpha"


def test_cold_streaming_oversized_model_returns_503_before_sse_commit(
    router, supervisor
):
    status, body = _json(
        router, "POST", "/v1/responses", {"model": "Org/Huge", "stream": True}
    )
    assert status == 503
    assert body["error"]["code"] == "model_does_not_fit"


# -- Defect 5: Leased _passthrough_current & memory_plan-based _check_fits ---


def test_passthrough_current_holds_lease_during_concurrent_swap(router, supervisor):
    assert _json(router, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})[0] == 200
    _wait_leases(supervisor, lambda n: n == 0)

    passthrough_res: dict[str, tuple[int, dict]] = {}

    def slow_passthrough():
        passthrough_res["res"] = _json(router, "GET", "/admin/sessions?sleep=1.2")

    t_pass = threading.Thread(target=slow_passthrough)
    t_pass.start()
    _wait_leases(supervisor, lambda n: n >= 1)

    started = time.monotonic()
    swap_res: dict[str, tuple[int, dict]] = {}

    def do_swap():
        swap_res["res"] = _json(
            router, "POST", "/v1/chat/completions", {"model": "Org/Beta"}
        )

    t_swap = threading.Thread(target=do_swap)
    t_swap.start()
    deadline = time.monotonic() + 5.0
    while supervisor._swapping_to != "Org/Beta" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert supervisor._swapping_to == "Org/Beta"

    # A new passthrough arriving while a swap is draining must NOT starve the
    # swap or hit the outgoing child.
    mid_status, mid_body = _json(router, "GET", "/admin/sessions")
    assert mid_status == 503 and mid_body["error"]["code"] == "model_swapping"

    t_pass.join(timeout=10.0)
    t_swap.join(timeout=10.0)

    assert not t_pass.is_alive() and not t_swap.is_alive()
    assert passthrough_res["res"] == (
        200,
        {"path": "/admin/sessions", "served_by": "/m/alpha"},
    )
    swap_status, swap_body = swap_res["res"]
    assert swap_status == 200 and swap_body["served_by"] == "/m/beta"
    assert time.monotonic() - started >= 0.7


def test_passthrough_current_blocks_idle_unload(fake_script, supervisor):
    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=_models,
        spawn=supervisor._spawn,
        ready_timeout_s=30.0,
        stop_grace_s=5.0,
        ram_gib=128.0,
        idle_unload_s=0.5,
    )
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(sup, api_key=None)
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _json(port, "POST", "/v1/chat/completions", {"model": "Org/Alpha"})[0] == 200
        # A passthrough lasting longer than idle_unload_s must keep the child alive.
        status, body = _json(port, "GET", "/metrics?sleep=1.0")
        assert status == 200 and body["served_by"] == "/m/alpha"
    finally:
        server.shutdown()
        server.server_close()
        sup.shutdown()


def test_check_fits_uses_usable_engine_budget_not_raw_ram(monkeypatch):
    # A Mac whose owner raised the GPU memory limit has a larger budget than the ones below.
    monkeypatch.setattr("mtplx.memory_plan.detect_iogpu_wired_limit_bytes", lambda: None)
    # On a 32 GiB Mac, usable_engine_bytes is 24 GiB (75%). A 28 GiB model is
    # below raw 32 GiB RAM but above the 24 GiB usable budget -> must refuse!
    m28 = JitModel("Org/Model28", "/missing/28", 28.0, frozenset({"org/model28"}))
    m20 = JitModel("Org/Model20", "/missing/20", 20.0, frozenset({"org/model20"}))
    sup32 = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: [m28, m20],
        ram_gib=32.0,
    )
    try:
        sup32._check_fits(m20)
        with pytest.raises(JitError) as exc_info:
            sup32._check_fits(m28)
        assert exc_info.value.status == 503
        assert exc_info.value.code == "model_does_not_fit"
        assert "24.0 GiB" in exc_info.value.message
    finally:
        sup32.shutdown()

    # On a 128 GiB Mac, usable_engine_bytes is 90 GiB (desktop headroom).
    # A 100 GiB model must be refused by default, but admitted under --memory-limit max (112 GiB).
    m100 = JitModel("Org/Model100", "/missing/100", 100.0, frozenset({"org/model100"}))
    sup128 = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: [m100],
        ram_gib=128.0,
    )
    sup128_max = ModelSupervisor(
        raw_argv=["serve", "--jit", "--memory-limit", "max"],
        discover=lambda: [m100],
        ram_gib=128.0,
    )
    try:
        with pytest.raises(JitError) as exc_info:
            sup128._check_fits(m100)
        assert exc_info.value.code == "model_does_not_fit"
        sup128_max._check_fits(m100)
    finally:
        sup128.shutdown()
        sup128_max.shutdown()


def test_check_fits_checks_live_headroom_and_credits_outgoing_model():
    m_a = JitModel("Org/A", "/missing/a", 20.0, frozenset({"org/a"}))
    m_b = JitModel("Org/B", "/missing/b", 20.0, frozenset({"org/b"}))
    # 64 GiB Mac with desktop apps using most RAM -> only 15 GiB currently available.
    busy_reading = SystemMemory(
        available_bytes=15 * GIB,
        total_bytes=64 * GIB,
        level_percent=23,
        wired_bytes=25 * GIB,
    )
    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: [m_a, m_b],
        ram_gib=64.0,
        read_memory=lambda: busy_reading,
    )
    try:
        # With nothing loaded, 15 GiB available cannot fit a 20 GiB model.
        with pytest.raises(JitError) as exc_info:
            sup._check_fits(m_b)
        assert exc_info.value.code == "model_does_not_fit"
        assert "available memory headroom" in exc_info.value.message

        # Simulate m_a (20 GiB) already loaded in a live child: stopping it
        # releases 20 GiB -> projected available 35 GiB -> swapping to m_b fits!
        class AliveProc:
            def poll(self):
                return None

        sup._current = m_a
        sup._proc = AliveProc()
        sup._check_fits(m_b)
    finally:
        sup._proc = None
        sup.shutdown()


def test_check_fits_handles_non_catalog_local_models_and_hf_repos(tmp_path):
    # 1. Non-catalog local model too large for 32 GiB Mac (26 GiB safetensors > 24 GiB usable).
    big_local = tmp_path / "custom-big-model"
    _write_sparse_file(big_local / "model-00001-of-00001.safetensors", 26 * GIB)
    (big_local / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
            }
        ),
        encoding="utf-8",
    )

    # 2. Non-catalog local model that fits 32 GiB Mac (8 GiB safetensors) PLUS
    #    a 30 GiB streamed ngram-table.safetensors sidecar that must be excluded.
    small_local = tmp_path / "custom-small-model"
    _write_sparse_file(small_local / "model.safetensors", 8 * GIB)
    _write_sparse_file(small_local / NGRAM_TABLE_FILENAME, 30 * GIB)
    (small_local / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
            }
        ),
        encoding="utf-8",
    )

    # 3. Non-catalog local model with no safetensors (unknown weight size) ->
    #    must degrade gracefully rather than falsely rejecting.
    unknown_local = tmp_path / "custom-unknown-layout"
    unknown_local.mkdir()

    m_big = JitModel("custom-big-model", str(big_local), None, frozenset({"custom-big-model"}))
    m_small = JitModel("custom-small-model", str(small_local), None, frozenset({"custom-small-model"}))
    m_unknown = JitModel("custom-unknown-layout", str(unknown_local), None, frozenset({"custom-unknown-layout"}))

    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: [m_big, m_small, m_unknown],
        ram_gib=32.0,
    )
    try:
        with pytest.raises(JitError) as exc_info:
            sup._check_fits(m_big)
        assert exc_info.value.status == 503
        assert exc_info.value.code == "model_does_not_fit"

        # Small non-catalog model (with 30 GiB SSD sidecar excluded) fits cleanly.
        sup._check_fits(m_small)

        # Non-catalog model without measurable safetensors is not falsely rejected.
        sup._check_fits(m_unknown)
    finally:
        sup.shutdown()


def test_discover_models_supports_non_catalog_folders_and_allowlist_paths(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_model = cache_dir / "someone--custom-finetune"
    _write_sparse_file(cache_model / "model.safetensors", 4 * GIB)

    external_model = tmp_path / "external-local-model"
    _write_sparse_file(external_model / "weights.safetensors", 6 * GIB)

    from mtplx import model_catalog

    real = model_catalog._is_complete_install
    model_catalog._is_complete_install = lambda path: True
    try:
        found = jit_router.discover_models(cache_dir=str(cache_dir))
        assert len(found) == 1
        assert found[0].model_id == "someone--custom-finetune"
        assert found[0].peak_memory_gib is None
        assert found[0].weights_bytes == 4 * GIB
        assert "someone/custom-finetune" in found[0].names

        # Explicit local folder passed via --jit-models outside cache_dir.
        explicit = jit_router.discover_models(
            cache_dir=str(cache_dir), allow=[str(external_model)]
        )
        assert len(explicit) == 1
        assert explicit[0].ref == str(external_model.resolve())
        assert explicit[0].weights_bytes == 6 * GIB
    finally:
        model_catalog._is_complete_install = real


def test_sigterm_router_during_cold_load_kills_loading_child_process(tmp_path):
    """End-to-end SIGTERM test: killing the router while a child is cold-loading
    must terminate the child process group and leave no orphaned process."""
    child_pid_file = tmp_path / "child.pid"
    router_port = jit_router._free_port()
    runner = tmp_path / "run_router.py"
    runner.write_text(
        textwrap.dedent(
            f"""
            import subprocess, sys
            from types import SimpleNamespace
            from mtplx.server import jit_router

            def fake_spawn(self, argv):
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        "import os, pathlib, time; "
                        "pathlib.Path({str(child_pid_file)!r}).write_text(str(os.getpid())); "
                        "time.sleep(60)",
                    ],
                    start_new_session=True,
                )
                return proc

            jit_router.ModelSupervisor._spawn_child = staticmethod(
                lambda argv: fake_spawn(None, argv)
            )
            jit_router.discover_models = lambda **kw: [
                jit_router.JitModel("Org/Slow", "/m/slow", 10.0, frozenset({{"org/slow"}}))
            ]
            args = SimpleNamespace(
                host="127.0.0.1",
                port={router_port},
                no_auth=False,
                trust_network=False,
                api_key=None,
                jit_models="",
                cache_dir=None,
                model_search_dirs=None,
                _cli_flags=set(),
                jit_idle_unload=0.0,
            )
            raise SystemExit(jit_router.run_jit_router(args, ["serve", "--jit"]))
            """
        ),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    router_proc = subprocess.Popen(
        [sys.executable, str(runner)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    child_pid: int | None = None
    try:
        # Wait for router /health.
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if jit_router._child_healthy(router_port):
                break
            time.sleep(0.05)
        assert jit_router._child_healthy(router_port)

        # Trigger a cold load in a background thread.
        def trigger():
            try:
                _request(
                    router_port,
                    "POST",
                    "/v1/chat/completions",
                    {"model": "Org/Slow"},
                )
            except OSError:
                pass

        req_thread = threading.Thread(target=trigger, daemon=True)
        req_thread.start()

        # Wait until the slow child is running and has written its PID.
        deadline = time.monotonic() + 10.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert child_pid_file.exists(), "loading child never started"
        child_pid = int(child_pid_file.read_text().strip())

        # Send SIGTERM to the router mid-load.
        router_proc.send_signal(signal.SIGTERM)
        router_proc.wait(timeout=10.0)

        # Verify the loading child was terminated and is NOT orphaned.
        dead = False
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                dead = True
                break
            time.sleep(0.05)
        assert dead, f"loading child pid {child_pid} was orphaned after router SIGTERM"
    finally:
        if router_proc.poll() is None:
            router_proc.kill()
            router_proc.wait(timeout=5.0)
        if child_pid is not None:
            try:
                os.kill(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_discover_and_fit_check_for_symlinked_hf_cache_repo(tmp_path):
    """Non-catalog HF cache snapshots use symlinks from snapshots/<rev> to blobs/."""
    blobs = tmp_path / "models--Someone--Custom70B" / "blobs"
    snap = tmp_path / "models--Someone--Custom70B" / "snapshots" / "rev1"
    blob_file = blobs / "sha256_weights"
    _write_sparse_file(blob_file, 30 * GIB)
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(blob_file)
    (snap / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
            }
        ),
        encoding="utf-8",
    )

    from mtplx import model_catalog

    real = model_catalog._is_complete_install
    model_catalog._is_complete_install = lambda path: True
    try:
        found = jit_router.discover_models(cache_dir=str(tmp_path))
        assert len(found) == 1
        model = found[0]
        assert model.peak_memory_gib is None
        assert model.weights_bytes == 30 * GIB

        sup32 = ModelSupervisor(
            raw_argv=["serve", "--jit"],
            discover=lambda: [model],
            ram_gib=32.0,
        )
        sup64 = ModelSupervisor(
            raw_argv=["serve", "--jit"],
            discover=lambda: [model],
            ram_gib=64.0,
        )
        try:
            with pytest.raises(JitError) as exc_info:
                sup32._check_fits(model)
            assert exc_info.value.code == "model_does_not_fit"
            sup64._check_fits(model)
        finally:
            sup32.shutdown()
            sup64.shutdown()
    finally:
        model_catalog._is_complete_install = real


def test_cli_serve_jit_flags_and_dry_run_rejection(capsys):
    from mtplx.cli import build_parser
    from mtplx.commands.public import cmd_serve_public

    parser = build_parser()
    parsed = parser.parse_args(
        ["serve", "--jit", "--jit-models", "a,b", "--jit-idle-unload", "60"]
    )
    assert parsed.jit is True
    assert parsed.jit_models == "a,b"
    assert parsed.jit_idle_unload == 60.0

    parsed.dry_run = True
    rc = cmd_serve_public(parsed)
    assert rc == 2
    out = capsys.readouterr().out
    assert "--jit cannot be combined with --dry-run" in out


def test_memory_limit_overrides_and_falls_back_to_memory_budget(monkeypatch):
    # --memory-limit acts as the primary ceiling in _check_fits even when
    # MTPLX_MEMORY_BUDGET is set in the environment.
    monkeypatch.setenv("MTPLX_MEMORY_BUDGET", "16G")
    m20 = JitModel("Org/Model20", "/missing/20", 20.0, frozenset({"org/model20"}))
    m30 = JitModel("Org/Model30", "/missing/30", 30.0, frozenset({"org/model30"}))

    sup_limit = ModelSupervisor(
        raw_argv=["serve", "--jit", "--memory-limit=24G"],
        discover=lambda: [m20, m30],
        ram_gib=128.0,
    )
    sup_budget = ModelSupervisor(
        raw_argv=["serve", "--jit", "--memory-budget", "32G"],
        discover=lambda: [m20, m30],
        ram_gib=128.0,
    )
    try:
        sup_limit._check_fits(m20)
        with pytest.raises(JitError) as exc_limit:
            sup_limit._check_fits(m30)
        assert exc_limit.value.code == "model_does_not_fit"
        assert "24.0 GiB" in exc_limit.value.message

        sup_budget._check_fits(m20)
        with pytest.raises(JitError) as exc_budget:
            sup_budget._check_fits(m30)
        assert exc_budget.value.code == "model_does_not_fit"
        assert "24.0 GiB" in exc_budget.value.message
    finally:
        sup_limit.shutdown()
        sup_budget.shutdown()


def test_memory_limit_checked_on_disk_weights_before_load(tmp_path):
    model_dir = tmp_path / "local-22g"
    _write_sparse_file(model_dir / "model.safetensors", 22 * GIB)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "num_hidden_layers": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
            }
        ),
        encoding="utf-8",
    )
    model = JitModel("local-22g", str(model_dir), None, frozenset({"local-22g"}))
    sup = ModelSupervisor(
        raw_argv=["serve", "--jit", "--memory-limit", "20G"],
        discover=lambda: [model],
        ram_gib=128.0,
    )
    try:
        with pytest.raises(JitError) as exc_info:
            sup._check_fits(model)
        assert exc_info.value.code == "model_does_not_fit"
    finally:
        sup.shutdown()


def test_run_jit_router_eaddrinuse_reports_occupant_advice(monkeypatch, capsys):
    from http.server import BaseHTTPRequestHandler
    from types import SimpleNamespace

    seen_auth_headers: list[str | None] = []

    def start_occupant(mode: str):
        class OccupantHandler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                seen_auth_headers.append(self.headers.get("Authorization"))
                if mode == "mtplx" and self.path == "/health":
                    body = json.dumps(
                        {
                            "ok": True,
                            "model": "Org/Loaded",
                            "startup": {
                                "pid": os.getpid(),
                                "launch_id": "test-launch-1",
                                "api_key_required": False,
                            },
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif mode == "auth" and self.path == "/health":
                    self.send_response(401)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), OccupantHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv

    monkeypatch.setattr(jit_router, "discover_models", lambda **_kw: [])

    for mode, expected_fragments, forbidden_fragments in (
        (
            "mtplx",
            ("MTPLX is already running on port", "mtplx stop --port"),
            (),
        ),
        (
            "auth",
            ("already in use by a listener requiring authentication", "mtplx stop --port"),
            ("MTPLX is already running on port",),
        ),
        (
            "foreign",
            ("already in use", "another app"),
            ("MTPLX is already running on port",),
        ),
    ):
        seen_auth_headers.clear()
        occ = start_occupant(mode)
        port = occ.server_address[1]
        try:
            args = SimpleNamespace(
                host="127.0.0.1",
                port=port,
                no_auth=False,
                trust_network=False,
                api_key="secret-router-" "bearer-token",
                jit_models="",
                cache_dir=None,
                model_search_dirs=None,
                _cli_flags=set(),
                jit_idle_unload=0.0,
                open_browser=False,
            )
            rc = jit_router.run_jit_router(args, ["serve", "--jit", "--port", str(port)])
            assert rc == 2
            err = capsys.readouterr().err
            for fragment in expected_fragments:
                assert fragment in err, f"missing {fragment!r} for mode={mode}: {err!r}"
            for forbidden in forbidden_fragments:
                assert forbidden not in err, f"unexpected {forbidden!r} for mode={mode}: {err!r}"
            assert all(h is None for h in seen_auth_headers), (
                f"bind-conflict probe leaked Authorization header for mode={mode}: {seen_auth_headers!r}"
            )
        finally:
            occ.shutdown()
            occ.server_close()


def test_run_jit_router_open_browser_emits_clear_notice_and_strips_child_flag(
    monkeypatch, capsys
):
    from types import SimpleNamespace

    port = jit_router._free_port()
    monkeypatch.setattr(jit_router, "discover_models", lambda **_kw: [])
    monkeypatch.setattr(jit_router.ThreadingHTTPServer, "serve_forever", lambda self: None)

    args = SimpleNamespace(
        host="127.0.0.1",
        port=port,
        no_auth=False,
        trust_network=False,
        api_key=None,
        jit_models="",
        cache_dir=None,
        model_search_dirs=None,
        _cli_flags=set(),
        jit_idle_unload=0.0,
        open_browser=True,
    )
    raw_argv = ["serve", "--jit", "--port", str(port), "--open-browser"]
    rc = jit_router.run_jit_router(args, raw_argv)
    assert rc == 0
    err = capsys.readouterr().err
    assert "--open-browser is skipped under --jit" in err
    assert f"http://127.0.0.1:{port}/" in err
    assert "--open-browser" not in child_serve_argv(raw_argv, model_ref="/m/a", port=1)


def test_models_capability_embedding_and_rerank_before_chat_model_loads(tmp_path):
    sup_empty = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=_models,
        ram_gib=128.0,
    )
    srv_empty = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(sup_empty, api_key=None)
    )
    threading.Thread(target=srv_empty.serve_forever, daemon=True).start()
    port_empty = srv_empty.server_address[1]
    try:
        status, body = _json(port_empty, "GET", "/v1/models?capability=embedding")
        assert status == 200
        assert body == {"object": "list", "data": []}

        status_r, body_r = _json(port_empty, "GET", "/v1/models?capability=rerank")
        assert status_r == 200
        assert body_r == {"object": "list", "data": []}

        status_bad, body_bad = _json(port_empty, "GET", "/v1/models?capability=unknown")
        assert status_bad == 400
        assert body_bad["error"]["code"] == "invalid_capability"
    finally:
        srv_empty.shutdown()
        srv_empty.server_close()
        sup_empty.shutdown()

    # Create real resolvable local directories for retrieval models, plus one
    # unresolved reference that must be filtered out identically to openai.py.
    embed_base = tmp_path / "Embed-Base"
    embed_alt = tmp_path / "Embed-Alt"
    rerank_v1 = tmp_path / "Rerank-V1"
    for model_dir in (embed_base, embed_alt, rerank_v1):
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text('{"model_type": "bert"}', encoding="utf-8")
        (model_dir / "model.safetensors").write_bytes(b"weights")

    sup_configured = ModelSupervisor(
        raw_argv=[
            "serve",
            "--jit",
            "--embedding-model",
            str(embed_base),
            f"--embedding-model={embed_alt}=custom-embed",
            "--embedding-model",
            "Org/Unresolved-Embed-Does-Not-Exist",
            "--reranker-model",
            str(rerank_v1),
            "--retrieval-max-tokens",
            "4096",
        ],
        discover=_models,
        ram_gib=128.0,
    )
    srv_conf = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(sup_configured, api_key=None)
    )
    threading.Thread(target=srv_conf.serve_forever, daemon=True).start()
    port_conf = srv_conf.server_address[1]
    try:
        status, body = _json(port_conf, "GET", "/v1/models?capability=embedding")
        assert status == 200
        assert [(m["id"], m["capability"], m["root"], m["max_model_len"]) for m in body["data"]] == [
            ("Embed-Base", "embedding", str(embed_base), 4096),
            ("custom-embed", "embedding", str(embed_alt), 4096),
        ]
        # Schema matches openai.py: no fabricated "loaded" field.
        assert all("loaded" not in m for m in body["data"])

        # Repeated capability query param selects the last value (matching FastAPI).
        status_last, body_last = _json(
            port_conf, "GET", "/v1/models?capability=chat&capability=embedding"
        )
        assert status_last == 200
        assert [m["id"] for m in body_last["data"]] == ["Embed-Base", "custom-embed"]

        status_r, body_r = _json(port_conf, "GET", "/v1/models?capability=rerank")
        assert status_r == 200
        assert [(m["id"], m["capability"], m["root"]) for m in body_r["data"]] == [
            ("Rerank-V1", "rerank", str(rerank_v1)),
        ]
        assert all("loaded" not in m for m in body_r["data"])
    finally:
        srv_conf.shutdown()
        srv_conf.server_close()
        sup_configured.shutdown()


def test_child_serve_env_strips_mtplx_memory_budget_when_memory_limit_set():
    base = {
        "MTPLX_API_KEY": "secret",
        "MTPLX_MEMORY_BUDGET": "40G",
        "KEEP_ME": "1",
    }
    stripped = child_serve_env(
        base, raw_argv=["serve", "--jit", "--memory-limit", "20G"]
    )
    assert "MTPLX_API_KEY" not in stripped
    assert "MTPLX_MEMORY_BUDGET" not in stripped
    assert stripped["KEEP_ME"] == "1"

    kept = child_serve_env(
        base,
        raw_argv=["serve", "--jit", "--memory-limit", "20G", "--memory-budget", "18G"],
    )
    assert kept["MTPLX_MEMORY_BUDGET"] == "40G"


def test_check_fits_honors_allow_swap_flag_and_env(monkeypatch):
    huge = JitModel("Org/Huge", "/m/huge", 900.0, frozenset({"org/huge"}))
    sup_flag = ModelSupervisor(
        raw_argv=["serve", "--jit", "--allow-swap"],
        discover=lambda: [huge],
        ram_gib=32.0,
    )
    try:
        sup_flag._check_fits(huge)  # Must not raise with --allow-swap
    finally:
        sup_flag.shutdown()

    monkeypatch.setenv("MTPLX_ALLOW_SWAP", "1")
    sup_env = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=lambda: [huge],
        ram_gib=32.0,
    )
    try:
        sup_env._check_fits(huge)  # Must not raise with MTPLX_ALLOW_SWAP=1
    finally:
        sup_env.shutdown()


def test_swap_refuses_double_load_when_old_child_fails_to_exit(monkeypatch):
    spawn_calls: list[list[str]] = []

    class _UnkillableProc:
        pid = 999999

        def poll(self):
            return None

    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=_models,
        spawn=lambda argv: (spawn_calls.append(argv) or _UnkillableProc()),
        ram_gib=128.0,
    )
    old_proc = _UnkillableProc()
    sup._proc = old_proc
    sup._current = _models()[0]
    sup._port = 12345
    monkeypatch.setattr(sup, "_terminate", lambda _proc: False)
    try:
        with pytest.raises(JitError) as exc_info:
            sup._swap_to(_models()[1], None)
        assert exc_info.value.status == 503
        assert exc_info.value.code == "model_stop_timeout"
        assert spawn_calls == [], "must never spawn second model while old child is alive"
        assert sup._proc is old_proc, "must retain _proc ownership on stop timeout"
    finally:
        sup._proc = None
        sup.shutdown()


def test_run_jit_router_forwards_allow_swap_and_retrieval_flags_and_validates_specs(
    monkeypatch, capsys
):
    from types import SimpleNamespace

    captured_supervisors: list[ModelSupervisor] = []
    orig_init = ModelSupervisor.__init__

    def spy_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        captured_supervisors.append(self)

    monkeypatch.setattr(ModelSupervisor, "__init__", spy_init)
    monkeypatch.setattr(jit_router, "discover_models", lambda **_kw: [])
    monkeypatch.setattr(jit_router.ThreadingHTTPServer, "serve_forever", lambda self: None)

    port = jit_router._free_port()
    args = SimpleNamespace(
        host="127.0.0.1",
        port=port,
        no_auth=False,
        trust_network=False,
        api_key=None,
        jit_models="",
        cache_dir="/tmp/mtplx-cache",
        model_search_dirs=["/tmp/models-a"],
        allow_swap=True,
        retrieval_max_tokens=2048,
        retrieval_idle_timeout=0,
        retrieval_trust_remote_code=True,
        _cli_flags=set(),
        jit_idle_unload=0.0,
        open_browser=False,
    )
    rc = jit_router.run_jit_router(args, ["serve", "--jit", "--port", str(port)])
    assert rc == 0
    argv = captured_supervisors[-1]._raw_argv
    assert "--allow-swap" in argv
    assert "--retrieval-max-tokens" in argv and "2048" in argv
    assert "--retrieval-idle-timeout" in argv and "0" in argv
    assert "--retrieval-trust-remote-code" in argv
    assert "--cache-dir" in argv and "/tmp/mtplx-cache" in argv
    assert "--model-search-dir" in argv and "/tmp/models-a" in argv

    # Invalid retrieval spec fails fast with exit code 2 before binding.
    bad_args = SimpleNamespace(
        host="127.0.0.1",
        port=jit_router._free_port(),
        no_auth=False,
        trust_network=False,
        api_key=None,
        jit_models="",
        cache_dir=None,
        model_search_dirs=None,
        embedding_model=["=missing-ref"],
        _cli_flags=set(),
        jit_idle_unload=0.0,
        open_browser=False,
    )
    bad_rc = jit_router.run_jit_router(bad_args, ["serve", "--jit"])
    assert bad_rc == 2
    assert "error:" in capsys.readouterr().err


def test_run_jit_router_restores_signal_handlers_when_discovery_raises(monkeypatch):
    from types import SimpleNamespace

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)
    closed = {"server": False, "supervisor": False}

    orig_close = ThreadingHTTPServer.server_close
    orig_shutdown = ModelSupervisor.shutdown

    def spy_close(self):
        closed["server"] = True
        return orig_close(self)

    def spy_shutdown(self):
        closed["supervisor"] = True
        return orig_shutdown(self)

    monkeypatch.setattr(ThreadingHTTPServer, "server_close", spy_close)
    monkeypatch.setattr(ModelSupervisor, "shutdown", spy_shutdown)
    monkeypatch.setattr(
        jit_router,
        "discover_models",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("discovery boom")),
    )

    port = jit_router._free_port()
    args = SimpleNamespace(
        host="127.0.0.1",
        port=port,
        no_auth=False,
        trust_network=False,
        api_key=None,
        jit_models="",
        cache_dir=None,
        model_search_dirs=None,
        _cli_flags=set(),
        jit_idle_unload=0.0,
        open_browser=False,
    )
    with pytest.raises(RuntimeError, match="discovery boom"):
        jit_router.run_jit_router(args, ["serve", "--jit", "--port", str(port)])

    assert signal.getsignal(signal.SIGTERM) == prev_sigterm
    assert signal.getsignal(signal.SIGINT) == prev_sigint
    assert closed == {"server": True, "supervisor": True}


def test_cold_jit_stream_emits_ascii_priority_warning_header(router):
    conn = http.client.HTTPConnection("127.0.0.1", router, timeout=60)
    try:
        body = json.dumps(
            {
                "model": "Org/Alpha",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
                "metadata": {"priority": "🚀"},
            }
        ).encode()
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        raw = resp.read()
        warning_hdr = resp.getheader("X-MTPLX-Priority-Warning")
    finally:
        conn.close()

    assert resp.status == 200
    assert warning_hdr is not None and warning_hdr.isascii()
    assert "metadata.priority" in warning_hdr
    assert b"data: [DONE]" in raw


def test_startup_timeout_retains_loading_proc_when_terminate_fails_preventing_dual_child(
    monkeypatch,
):
    """Law 5: if _wait_ready times out AND _terminate(proc) fails (returns False),
    _loading_proc MUST stay retained so a subsequent acquire() refuses with
    model_stop_timeout instead of spawning a second child model."""
    spawn_calls: list[list[str]] = []

    class _StuckLoadingProc:
        pid = 888888

        def poll(self):
            return None

    stuck = _StuckLoadingProc()

    def fake_spawn(argv):
        spawn_calls.append(list(argv))
        return stuck

    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=_models,
        spawn=fake_spawn,
        ready_timeout_s=0.1,
        ram_gib=128.0,
    )
    monkeypatch.setattr(
        sup,
        "_wait_ready",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            JitError(503, "model_start_timeout", "child timed out")
        ),
    )
    monkeypatch.setattr(sup, "_terminate", lambda _proc: False)

    try:
        with pytest.raises(JitError) as first_exc:
            sup.acquire(_models()[0])
        assert first_exc.value.code == "model_start_timeout"
        assert len(spawn_calls) == 1
        assert sup._loading_proc is stuck, (
            "must retain live _loading_proc when _terminate returns False"
        )

        # A second acquire() must NOT spawn a second model while stuck is alive!
        with pytest.raises(JitError) as second_exc:
            sup.acquire(_models()[1])
        assert second_exc.value.status == 503
        assert second_exc.value.code == "model_stop_timeout"
        assert len(spawn_calls) == 1, "must never spawn a second child while loading proc is alive"
        assert sup._loading_proc is stuck
    finally:
        monkeypatch.setattr(sup, "_terminate", lambda _proc: True)
        sup.shutdown()
        assert sup._loading_proc is None


def test_child_serve_argv_strips_abbreviated_router_owned_flags():
    """Unambiguous argparse prefixes of router-owned flags (e.g. --por 8111 ->
    --port) must be stripped so they cannot leak into child serve argv and
    override the router's assigned child port or host."""
    from mtplx.cli import build_parser

    # Confirm argparse itself accepts --por as an unambiguous prefix of --port.
    parsed = build_parser().parse_args(["serve", "--jit", "--por", "8111"])
    assert parsed.port == 8111

    raw = [
        "serve",
        "--jit",
        "--por",
        "8111",
        "--por=9222",
        "--hos",
        "0.0.0.0",
        "--api-key-f",
        "/tmp/secret.key",
        "--no-au",
        "--open-b",
        "--jit-i",
        "60",
        "--jit-m",
        "Org/Alpha,Org/Beta",
        "--trust-n",
        "--dry",
        "--model-i",
        "custom-id",
        "--max-tokens",
        "256",
    ]
    child = child_serve_argv(raw, model_ref="/m/alpha", port=54321)
    assert "--por" not in child
    assert "8111" not in child
    assert "--por=9222" not in child
    assert "--hos" not in child
    assert "0.0.0.0" not in child
    assert "--api-key-f" not in child
    assert "/tmp/secret.key" not in child
    assert "--no-au" not in child
    assert "--open-b" not in child
    assert "--jit-i" not in child
    assert "--jit-m" not in child
    assert "--trust-n" not in child
    assert "--dry" not in child
    assert "--model-i" not in child
    assert "custom-id" not in child
    # Router's own child port/host and unrelated flags are preserved cleanly.
    port_indices = [i for i, tok in enumerate(child) if tok == "--port"]
    assert len(port_indices) == 1
    assert child[port_indices[0] + 1] == "54321"
    host_indices = [i for i, tok in enumerate(child) if tok == "--host"]
    assert len(host_indices) == 1
    assert child[host_indices[0] + 1] == "127.0.0.1"
    assert "--max-tokens" in child and "256" in child


def test_run_jit_router_rejects_unresolved_retrieval_models_before_binding(
    tmp_path, monkeypatch, capsys
):
    """Cold retrieval resolvability check must fail fast with exit code 1 BEFORE
    binding the HTTP socket or announcing readiness."""
    from types import SimpleNamespace

    bound_called = {"value": False}

    def fail_if_bound(*_args, **_kwargs):
        bound_called["value"] = True
        raise AssertionError("HTTP server must not bind when retrieval models are unresolved")

    monkeypatch.setattr(jit_router, "ThreadingHTTPServer", fail_if_bound)
    monkeypatch.setattr(jit_router, "discover_models", lambda **_kw: [])

    # 1) Missing local path fails fast with exit code 1 before binding.
    missing_local = str(tmp_path / "does-not-exist-embed")
    args = SimpleNamespace(
        host="127.0.0.1",
        port=jit_router._free_port(),
        no_auth=False,
        trust_network=False,
        api_key=None,
        jit_models="",
        cache_dir=str(tmp_path / "cache"),
        model_search_dirs=None,
        embedding_model=[missing_local],
        _cli_flags=set(),
        jit_idle_unload=0.0,
        open_browser=False,
    )
    rc = jit_router.run_jit_router(
        args, ["serve", "--jit", "--embedding-model", missing_local]
    )
    assert rc == 1
    assert bound_called["value"] is False
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--embedding-model" in err

    # 2) Unpulled HF repo id prints pull hint and fails fast with exit code 1.
    args.embedding_model = ["Org/Missing-Embed"]
    rc_repo = jit_router.run_jit_router(
        args, ["serve", "--jit", "--embedding-model", "Org/Missing-Embed"]
    )
    assert rc_repo == 1
    assert bound_called["value"] is False
    err_repo = capsys.readouterr().err
    assert "error:" in err_repo
    assert "--embedding-model" in err_repo
    assert "try: mtplx pull Org/Missing-Embed" in err_repo


def test_format_port_conflict_lines_confirmed_authenticated_mtplx_listener(monkeypatch):
    from types import SimpleNamespace
    import mtplx.daemon_client as dc

    confirmed = SimpleNamespace(
        kind=dc.PORT_AUTH_REQUIRED,
        daemon=None,
        mtplx_confirmed=True,
    )
    monkeypatch.setattr(dc, "classify_port_occupant", lambda *_a, **_kw: confirmed)
    lines = jit_router._format_port_conflict_lines("127.0.0.1", 8000)
    joined = "\n".join(lines)
    assert "MTPLX is already running on port 8000" in joined
    assert "mtplx stop --port 8000" in joined

    # Unconfirmed auth-required listener keeps generic non-MTPLX-assumed advice.
    unconfirmed = SimpleNamespace(
        kind=dc.PORT_AUTH_REQUIRED,
        daemon=None,
        mtplx_confirmed=False,
    )
    monkeypatch.setattr(dc, "classify_port_occupant", lambda *_a, **_kw: unconfirmed)
    lines_generic = jit_router._format_port_conflict_lines("127.0.0.1", 8000)
    joined_generic = "\n".join(lines_generic)
    assert "already in use by a listener requiring authentication" in joined_generic
    assert "MTPLX is already running on port 8000" not in joined_generic


def test_jit_router_401_emits_mtplx_server_and_www_authenticate_headers(supervisor):
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(supervisor, api_key="s3cret")
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        for method, path in (("GET", "/v1/models"), ("POST", "/v1/chat/completions")):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            try:
                conn.request(
                    method,
                    path,
                    body=b'{"model":"Org/Alpha"}' if method == "POST" else b"",
                    headers={"Authorization": "Bearer wrong"},
                )
                resp = conn.getresponse()
                resp.read()
                assert resp.status == 401
                assert resp.getheader("X-MTPLX-Server") == "1"
                assert resp.getheader("WWW-Authenticate") == 'Bearer realm="mtplx"'
            finally:
                conn.close()
    finally:
        server.shutdown()
        server.server_close()


def test_jit_child_stop_grace_is_coordinated_below_cli_stop_deadline(monkeypatch):
    """JIT router SIGTERM grace + SIGKILL reap wait must finish cleanly under
    `mtplx stop`'s wait for a router, so the router never dies while its worker
    process group is still alive holding wired model weights. The grace itself
    must be long enough for a model that is switched out to save its chats."""
    from mtplx import daemon_client
    from mtplx.server import openai

    monkeypatch.delenv("MTPLX_SHUTDOWN_SSD_FLUSH_S", raising=False)
    reaped_after = jit_router.CHILD_STOP_GRACE_S + jit_router._CHILD_SIGKILL_WAIT_S
    assert reaped_after < daemon_client.JIT_ROUTER_STOP_GRACE_S
    assert reaped_after < daemon_client.DEFAULT_STOP_GRACE_S
    assert jit_router.CHILD_STOP_GRACE_S > openai._shutdown_flush_timeout_s()


def test_jit_health_exposes_loading_state_and_model_while_worker_starts(monkeypatch):
    """GET /health must report top-level loading=True and jit.loading/loading_model
    while _loading_proc is alive/starting so `mtplx start cli` attach guard
    recognizes a live JIT worker mid-load and refuses to load a second model."""
    loading_started = threading.Event()
    allow_ready = threading.Event()
    ready_flag = {"ready": False}

    class _FakeLoadingProc:
        pid = 777777

        def __init__(self) -> None:
            self._rc: int | None = None

        def poll(self) -> int | None:
            return self._rc

        def wait(self, timeout: float | None = None) -> int:
            self._rc = 0
            return 0

        def send_signal(self, _sig: int) -> None:
            self._rc = 0

    fake_proc = _FakeLoadingProc()

    def fake_spawn(_argv):
        return fake_proc

    sup = ModelSupervisor(
        raw_argv=["serve", "--jit"],
        discover=_models,
        spawn=fake_spawn,
        ready_timeout_s=10.0,
        ram_gib=128.0,
    )

    def fake_wait_ready(_proc, _port, _tick):
        loading_started.set()
        assert allow_ready.wait(timeout=5.0)
        ready_flag["ready"] = True

    monkeypatch.setattr(sup, "_wait_ready", fake_wait_ready)
    monkeypatch.setattr(jit_router, "_child_json", lambda _port, _path: {"ok": True, "model": "/m/alpha"})

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), jit_router.make_handler(sup, api_key=None)
    )
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    acquire_done = threading.Event()
    acquire_err: list[BaseException] = []

    def _run_acquire():
        try:
            sup.acquire(_models()[0])
            sup.release()
        except BaseException as exc:  # noqa: BLE001
            acquire_err.append(exc)
        finally:
            acquire_done.set()

    t = threading.Thread(target=_run_acquire, daemon=True)
    try:
        # 1) Idle before any load: loading=False, loading_model=None.
        status0, body0 = _json(port, "GET", "/health")
        assert status0 == 200
        assert body0["loading"] is False
        assert body0["jit"]["loading"] is False
        assert body0["jit"]["loading_model"] is None
        assert body0["jit"]["loaded_model"] is None

        # 2) Mid-load while _loading_proc is alive/starting: loading=True + model id.
        t.start()
        assert loading_started.wait(timeout=5.0)
        status1, body1 = _json(port, "GET", "/health")
        assert status1 == 200
        assert body1["ok"] is True
        assert body1["loading"] is True
        assert body1["jit"]["enabled"] is True
        assert body1["jit"]["loading"] is True
        assert body1["jit"]["loading_model"] == "Org/Alpha"
        assert body1["jit"]["loaded_model"] is None

        # 3) Ready after load finishes: loading=False, loaded_model="Org/Alpha".
        allow_ready.set()
        assert acquire_done.wait(timeout=5.0)
        assert not acquire_err
        status2, body2 = _json(port, "GET", "/health")
        assert status2 == 200
        assert body2["loading"] is False
        assert body2["jit"]["loading"] is False
        assert body2["jit"]["loading_model"] is None
        assert body2["jit"]["loaded_model"] == "Org/Alpha"
    finally:
        allow_ready.set()
        t.join(timeout=5.0)
        sup.shutdown()
        server.shutdown()
        server.server_close()

