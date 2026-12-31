"""App-owned loopback dashboard. The Mac app retains ownership of the engine."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import signal
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import ClientDisconnect

from mtplx.app_settings import (
    app_settings_path,
    normalize_model_id_list,
    normalize_overdrive_mode,
    validate_fan_mode_setting,
)
from mtplx.app_settings import _atomic_write_json as _write_settings_json
from mtplx.runtime_options import resolve_api_key
from mtplx.server.openai import (
    _AuthRateLimitMiddleware,
    _mount_dashboard,
    _OriginPolicyMiddleware,
    _RateLimiter,
    _set_browser_auth_cookie,
)


class AppBridge:
    """One command at a time over private pipes inherited from the app."""

    def __init__(self) -> None:
        self.pending: asyncio.Task | None = None
        self.last: dict[str, Any] = {"state": "starting"}
        self.failure = False
        self.action = ""

    async def exchange(self, action: str, model: str | None) -> dict:
        print(json.dumps({"action": action, "model": model}), flush=True)
        line = await asyncio.to_thread(sys.stdin.readline)
        if not line:
            os.kill(os.getpid(), signal.SIGTERM)
            raise HTTPException(503, "App disconnected")
        self.last = json.loads(line)
        if action != "status":
            self.failure = not self.last.get("ok")
        return self.last

    async def send(self, action: str, model: str | None = None) -> dict:
        if self.pending and not self.pending.done():
            if self.action == "status":
                latest = await asyncio.shield(self.pending)
                if action == "status":
                    return latest
            elif action == "status":
                return {**self.last, "pending": True}
            else:
                raise HTTPException(409, "Busy")
        self.action = action
        self.pending = asyncio.create_task(self.exchange(action, model))
        # A browser disconnect must not leave an unread reply for the next command.
        return await asyncio.shield(self.pending)


async def cli(*args: str) -> Any:
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "mtplx",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        stdin=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), 60)
    except (TimeoutError, asyncio.CancelledError):
        if process.returncode is None:
            process.terminate()
        await process.wait()
        raise
    try:
        return json.loads(output)
    except ValueError as exc:
        raise HTTPException(502, "MTPLX command failed") from exc


async def installed() -> list[dict]:
    result = await cli("models", "--json")
    keys = ("id", "name", "path", "size_bytes", "recommended_profile")
    return [
        {k: row.get(k) for k in keys}
        for row in result["models"]
        if row.get("has_runtime_contract") and row.get("has_config")
    ]


def _directory_size(root: Path) -> int:
    total = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for name in filenames:
            path = Path(dirpath) / name
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                continue
    return total


def _verification(raw: dict) -> dict[str, Any]:
    """Mirror of ForgeVerification.fromRuntimeMetadata (ForgeFeatureState.swift)
    for the fields the My Models browser shows: winning depth, the AR ratio and
    the tok/s measured at build time."""
    evidence = raw.get("speed_evidence")
    if not isinstance(evidence, dict):
        return {}
    rows = evidence.get("forge_verify_rows") or []
    ar_tok_s = next(
        (row.get("tok_s") for row in rows
         if isinstance(row, dict) and row.get("depth") == 0),
        None,
    )
    if ar_tok_s is None:
        greedy = evidence.get("greedy_diagnostic")
        if isinstance(greedy, dict):
            ar_tok_s = greedy.get("tok_s")
    tok_s_by_depth = {
        row["depth"]: row["tok_s"]
        for row in rows
        if isinstance(row, dict) and isinstance(row.get("depth"), int)
        and row["depth"] > 0 and isinstance(row.get("tok_s"), (int, float))
    }
    best_depth = evidence.get("depth")
    if not isinstance(best_depth, int) and tok_s_by_depth:
        best_depth = max(tok_s_by_depth, key=tok_s_by_depth.get)
    best_tok_s = tok_s_by_depth.get(best_depth)
    multiplier = None
    if isinstance(ar_tok_s, (int, float)) and ar_tok_s > 0 and best_tok_s is not None:
        multiplier = best_tok_s / ar_tok_s
    return {"best_depth": best_depth, "multiplier": multiplier, "tok_s": best_tok_s}


def _sampler(raw: dict) -> dict[str, Any] | None:
    sampler = raw.get("sampler")
    if not isinstance(sampler, dict):
        return None
    values = {
        key: sampler.get(key)
        for key in ("temperature", "top_p", "top_k")
        if isinstance(sampler.get(key), (int, float))
    }
    return values or None


def scan_forged(roots: list[Path] | None = None) -> list[dict[str, Any]]:
    """Web mirror of ForgeLocalIndex.swift (the Mac app's My Models scanner):
    every model directory stamped `forge_provenance.forged_locally`, or carrying
    a Forge recipe without a download marker. Downloads (`.mtplx-source.json`,
    Hugging Face cache folders) are not forged builds and stay out, like the
    app's isDownload rule. The app additionally drops catalog packs and lists
    registered custom models; the web has neither, so a stamped local build is
    the admission rule here."""
    if roots is None:
        from mtplx.hf_loader import model_library_roots

        roots = []
        try:
            roots.extend(Path(root) for root in model_library_roots(None))
        except Exception:
            pass
        home = Path.home()
        roots += [home / "Documents/MTPLX/models", home / "Documents/MTPLX/hf-staging"]

    seen: set[str] = set()
    entries: list[dict[str, Any]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            current = Path(dirpath)
            names = set(filenames)
            recipe = "mtplx-pack.json" in names
            runtime_path = current / "mtplx_runtime.json"
            if not (recipe or runtime_path.exists()):
                continue
            dirnames[:] = []  # never descend into a model
            if current.name.startswith("models--"):
                continue  # Hugging Face cache: a download, not a build
            resolved = str(current.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            raw: dict[str, Any] = {}
            if runtime_path.exists():
                try:
                    loaded = json.loads(runtime_path.read_text())
                    if isinstance(loaded, dict):
                        raw = loaded
                except (OSError, ValueError):
                    raw = {}
            provenance = raw.get("forge_provenance")
            provenance = provenance if isinstance(provenance, dict) else {}
            downloaded = (current / ".mtplx-source.json").exists()
            # ForgeLocalIndex.swift: the download marker only vetoes the
            # recipe fallback — a `forged_locally` stamp outranks it, so a
            # stamped build stays listed even if a marker appears later.
            stamped = provenance.get("forged_locally")
            if stamped is None:
                forged_locally = bool(recipe) and not downloaded
            else:
                forged_locally = bool(stamped)
            if not forged_locally:
                continue
            published = provenance.get("published_to_hf")
            published = published if isinstance(published, dict) else None
            recipe_raw = provenance.get("forge_recipe")
            recipe_raw = recipe_raw if isinstance(recipe_raw, dict) else None
            verification = _verification(raw)
            # ForgeLocalEntry.swift: `verification?.bestDepth ?? mtpDepthMax` —
            # fall back only when the evidence carries no depth, never on 0.
            best_depth = verification.get("best_depth")
            entries.append({
                "id": resolved,
                "local_path": resolved,
                "directory_name": current.name,
                "branded_name": current.name,
                "source_repo": provenance.get("source_repo"),
                "forged_at": provenance.get("forged_at"),
                "published_repo": (published or {}).get("repo"),
                "size_on_disk": _directory_size(current),
                "depth": best_depth if best_depth is not None else raw.get("mtp_depth_max"),
                "multiplier": verification.get("multiplier"),
                "tok_s_at_build": verification.get("tok_s"),
                "base_trunk": raw.get("base_trunk"),
                "recipe": None if recipe_raw is None else {
                    "body_bits": recipe_raw.get("body_bits"),
                    "body_mode": recipe_raw.get("body_mode"),
                    "body_group_size": recipe_raw.get("body_group_size"),
                },
                "sampler": _sampler(raw),
                "profile": raw.get("recommended_profile"),
                "mtplx_version": provenance.get("mtplx_version"),
                "raw": raw,
            })
    entries.sort(key=lambda entry: entry["forged_at"] or "", reverse=True)
    return entries


_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


_SETTINGS_KEY_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def _settings_without_secret(raw: dict[str, Any]) -> dict[str, Any]:
    """The settings payload for the browser: never carries the API key."""

    return {key: value for key, value in raw.items() if key != "api_key"}


def _read_settings_raw() -> dict[str, Any]:
    path = app_settings_path()
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def app_settings_payload() -> dict[str, Any]:
    """GET body: the whole settings.json plus where it lives and the version."""

    raw = _read_settings_raw()
    try:
        from importlib.metadata import version

        app_version: str | None = version("mtplx")
    except Exception:
        app_version = None
    return {
        "path": str(app_settings_path()),
        "version": app_version,
        "has_api_key": bool(raw.get("api_key")),
        "raw": _settings_without_secret(raw),
    }


def _is_private_ipv4(ip: str) -> bool:
    """RFC1918 private ranges, so a public address is never shown as the
    LAN address by mistake — the app's MTPLXLocalAddress rule."""

    parts = ip.split(".")
    if len(parts) != 4 or not all(part.isdigit() and 0 <= int(part) <= 255 for part in parts):
        return False
    first, second = int(parts[0]), int(parts[1])
    if first == 10:
        return True
    if first == 172:
        return 16 <= second <= 31
    return first == 192 and second == 168


def _primary_lan_ipv4() -> str | None:
    """Best-effort primary LAN IPv4 of this Mac: the source address the
    kernel would use to reach off-link hosts. None when there is no route
    or the address is not private, so callers fall back to loopback —
    the app's MTPLXLocalAddress semantics, best-effort for the QR code."""

    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            # A connect on a UDP socket only picks the route; no packet
            # leaves the machine. TEST-NET-1 is guaranteed off-link.
            sock.connect(("192.0.2.1", 9))
        except OSError:
            return None
        ip = sock.getsockname()[0]
    return ip if _is_private_ipv4(ip) else None


def apply_app_settings_updates(updates: dict[str, Any]) -> dict[str, Any]:
    """POST body: merge ``updates`` into settings.json, one atomic write.

    A ``None`` value removes the key — the app reads an absent key as unset,
    and writing ``null`` would risk its strict decoders. ``fan_mode`` keeps
    the legacy ``overdrive_mode`` aligned exactly like ``write_fan_mode``;
    the model-ID lists normalize like ``update_app_settings``.
    """

    if len(updates) > 64 or len(json.dumps(updates)) > 65_536:
        raise ValueError("Too many keys in one write")
    path = app_settings_path()
    if path.exists():
        existing = _read_settings_raw()
        if not existing and path.stat().st_size > 0:
            raise ValueError(f"refusing to overwrite unreadable settings file {path}")
    else:
        existing = {}
    for key, value in updates.items():
        if not isinstance(key, str) or not _SETTINGS_KEY_RE.fullmatch(key):
            raise ValueError(f"Unexpected settings key {key!r}")
        if value is None:
            existing.pop(key, None)
        elif key == "fan_mode":
            validated = validate_fan_mode_setting(value)
            existing["fan_mode"] = validated
            if validated == "overdrive":
                prior = normalize_overdrive_mode(existing.get("overdrive_mode"))
                existing["overdrive_mode"] = prior if prior == "balanced" else "max"
            else:
                existing["overdrive_mode"] = "off"
        elif key in ("hidden_models", "model_order"):
            existing[key] = normalize_model_id_list(value)
        else:
            existing[key] = value
    _write_settings_json(path, existing)
    return existing


def create_panel(
    engine_port: int, key: str | None, bridge: AppBridge, lan: bool = False
) -> FastAPI:
    upstream = f"http://127.0.0.1:{engine_port}"
    jobs = Path.home() / ".mtplx" / "forge"
    build = None
    run_id = None
    pull = None
    pull_repo: str | None = None
    pull_log: Path | None = None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(None, connect=3), trust_env=False
        ) as client:
            app.state.client = client
            try:
                yield
            finally:
                if build and build.returncode is None:
                    await cli("forge", "cancel", run_id)
                if pull is not None and pull.returncode is None:
                    pull.terminate()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    auth = SimpleNamespace(
        args=SimpleNamespace(api_key=key), rate_limiter=_RateLimiter(0)
    )
    app.add_middleware(_AuthRateLimitMiddleware, state=auth)
    app.add_middleware(_OriginPolicyMiddleware, state=auth)
    # Loopback panels only answer localhost/127.0.0.1. A LAN panel is reached
    # by the Mac's address, so any Host header is accepted there; the API key
    # (when set) and the origin policy remain the gate.
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["*"] if lan else ["localhost", "127.0.0.1"],
    )
    _mount_dashboard(app)
    attempts = _RateLimiter(20)

    @app.post("/mtplx/browser-auth")
    async def login(request: Request, body: dict):
        if key and not attempts.check("browser")[0]:
            raise HTTPException(429, "Too many attempts")
        candidate = body.get("api_key")
        if key and (
            not isinstance(candidate, str)
            or not secrets.compare_digest(candidate.encode(), key.encode())
        ):
            raise HTTPException(401, "Unauthorized")
        response = JSONResponse({"ok": True, "next": "/"})
        if key:
            _set_browser_auth_cookie(response, request, key)
        return response

    @app.get("/admin/web/status")
    async def status():
        info = await bridge.send("status")
        steps = []
        if run_id:
            for path in sorted((jobs / run_id).glob("*.json")):
                try:
                    if path.is_symlink() or path.stat().st_size > 500_000:
                        continue
                    data = json.loads(path.read_text())
                except (OSError, ValueError):
                    # A half-written or corrupt progress file must not 500
                    # the whole status (the pull-log loop below guards too).
                    continue
                if isinstance(data, dict) and "progress" in data:
                    steps.append({"stage": path.stem, "progress": data["progress"]})
        download = None
        if pull is not None:
            download = {"exit": pull.returncode, "repo": pull_repo}
            if pull_log is not None and pull.returncode is None:
                try:
                    # The pull's --progress-json stream: the last event carries
                    # size/total/rate for the Discover card's progress readout.
                    tail = pull_log.read_bytes()[-8192:].splitlines()
                    for line in reversed(tail):
                        event = json.loads(line)
                        if isinstance(event, dict) and event.get("event") == "progress":
                            download["progress"] = {
                                "size_bytes": event.get("size_bytes"),
                                "total_bytes": event.get("total_bytes"),
                                "rate_bps": event.get("rate_bps"),
                            }
                            break
                except (OSError, ValueError):
                    pass
        return {
            **info,
            "failed": bridge.failure,
            "engine_port": engine_port,
            "forge": None if not build else {"exit": build.returncode, "steps": steps},
            "pull": download,
        }

    @app.get("/admin/web/models")
    async def models():
        return await installed()

    @app.get("/admin/web/forged")
    async def forged():
        return await asyncio.to_thread(scan_forged)

    @app.get("/admin/web/discover")
    async def discover(query: str = "MTPLX"):
        return await cli("forge", "discover", "--query=" + query[:100], "--json")

    @app.get("/admin/web/app-settings")
    async def app_settings_read():
        return await asyncio.to_thread(app_settings_payload)

    @app.get("/admin/web/local-address")
    async def local_address():
        # The Mac's LAN address for the settings QR code — a browser cannot
        # learn it on its own. Cheap: a UDP connect picks a route, nothing
        # is sent, so no thread hop.
        return {"ipv4": _primary_lan_ipv4()}

    # Registered before the generic /admin/web/{action} route so the panel's
    # settings editor writes settings.json without touching the engine bridge.
    @app.post("/admin/web/app-settings")
    async def app_settings_write(request: Request, body: dict):
        if request.headers.get("x-mtplx-panel") != "1":
            raise HTTPException(403, "Dashboard only")
        updates = body.get("updates")
        if not isinstance(updates, dict):
            raise HTTPException(400, "Expected an updates object")
        try:
            merged = await asyncio.to_thread(apply_app_settings_updates, updates)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "raw": _settings_without_secret(merged)}

    lock = asyncio.Lock()

    @app.post("/admin/web/{action}")
    async def control(action: str, request: Request, body: dict):
        nonlocal build, run_id, pull, pull_repo, pull_log
        if request.headers.get("x-mtplx-panel") != "1":
            raise HTTPException(403, "Dashboard only")
        if lock.locked():
            raise HTTPException(409, "Busy")
        async with lock:
            if action == "cancel":
                if run_id and build and build.returncode is None:
                    await cli("forge", "cancel", run_id)
                    return {"ok": True}
                if pull is not None and pull.returncode is None:
                    pull.terminate()
                    return {"ok": True}
                raise HTTPException(404)
            if build and build.returncode is None:
                raise HTTPException(409, "Forge is running")
            if action in ("start", "restart", "stop"):
                model = body.get("model")
                if model is not None and model not in [
                    m["path"] for m in await installed()
                ]:
                    raise HTTPException(400, "Unknown model")
                if not (await bridge.send(action, model)).get("ok"):
                    raise HTTPException(409, "App could not apply this action")
                return {"ok": True}
            if action == "hide":
                model = body.get("model")
                if not isinstance(model, str) or not re.fullmatch(
                    r"[\w.-]{1,120}", model, re.ASCII
                ):
                    raise HTTPException(400, "Expected a model id or folder name")
                return await cli("models", "hide", model, "--json")
            if action == "pull":
                repo = body.get("repo")
                if (
                    not isinstance(repo, str)
                    or not re.fullmatch(
                        r"[a-zA-Z0-9_][\w.-]{0,95}/[a-zA-Z0-9_][\w.-]{0,95}", repo, re.ASCII
                    )
                    or ".." in repo
                ):
                    raise HTTPException(400, "Expected owner/repository")
                if pull is not None and pull.returncode is None:
                    raise HTTPException(409, "A download is already running")
                pull_repo = repo
                pull_log = jobs / f"pull-{uuid.uuid4().hex}.jsonl"
                jobs.mkdir(parents=True, exist_ok=True)
                with pull_log.open("wb") as stream:
                    pull = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-m",
                        "mtplx",
                        "pull",
                        repo,
                        "--progress-json",
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=stream,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                return {"ok": True}
            if action not in ("probe", "build"):
                raise HTTPException(404)
            repo = body.get("repo")
            if (
                not isinstance(repo, str)
                or not re.fullmatch(
                    r"[a-zA-Z0-9_][\w.-]{0,95}/[a-zA-Z0-9_][\w.-]{0,95}", repo, re.ASCII
                )
                or ".." in repo
                or Path(repo).exists()
            ):
                raise HTTPException(400, "Expected owner/repository")
            if action == "probe":
                return await cli("forge", "probe", repo, "--json")
            if (await bridge.send("status")).get("state") != "stopped":
                raise HTTPException(409, "Stop the model before building")
            run_id = uuid.uuid4().hex
            name = repo.split("/")[1] + "-MTPLX-" + run_id[:8]
            build = await asyncio.create_subprocess_exec(
                sys.executable,
                "-m",
                "mtplx",
                "forge",
                "build",
                "--repo",
                repo,
                "--out",
                str(jobs),
                "--run-id",
                run_id,
                "--branded-name",
                name,
                "--json",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            return {"ok": True, "run_id": run_id}

    @app.api_route(
        "/{path:path}", methods=["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"]
    )
    async def proxy(request: Request, path: str):
        if path.startswith("admin/web/"):
            raise HTTPException(404)
        # Never pass client credentials to a different service reusing the
        # engine port while the app has no active daemon.
        info = await bridge.send("status")
        if info.get("state") != "running" or info.get("pending"):
            raise HTTPException(503, "Engine unavailable")
        raw = request.scope["raw_path"].decode("ascii")
        url = httpx.URL(upstream + raw).copy_with(
            query=request.scope["query_string"] or None
        )
        if url.host != "127.0.0.1" or url.port != engine_port:
            raise HTTPException(400)
        headers = [(k, v) for k, v in request.headers.items() if k.lower() not in _HOP]
        outgoing = httpx.Request(
            request.method, url, headers=headers, content=request.stream()
        )
        try:
            response = await app.state.client.send(outgoing, stream=True)
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Engine unavailable") from exc
        except ClientDisconnect:
            # The browser hung up mid-body: a chat Stop or a closed tab.
            # Nobody is left to read a reply, so end quietly instead of
            # letting the disconnect surface as a server error trace.
            raise HTTPException(400, "Client disconnected") from None
        result = StreamingResponse(
            response.aiter_raw(),
            status_code=response.status_code,
            background=BackgroundTask(response.aclose),
        )
        result.raw_headers = [
            (k, v) for k, v in response.headers.raw if k.decode().lower() not in _HOP
        ]
        return result

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--engine-port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--api-key-file")
    args = parser.parse_args()
    if args.port == args.engine_port or not all(
        0 < p <= 65535 for p in (args.port, args.engine_port)
    ):
        parser.error("Choose two distinct TCP ports")
    key = resolve_api_key(api_key_file=args.api_key_file).value
    lan = args.host.strip().lower() not in ("127.0.0.1", "localhost", "::1", "")
    config = uvicorn.Config(
        create_panel(args.engine_port, key, AppBridge(), lan=lan),
        host=args.host,
        port=args.port,
        access_log=False,
        proxy_headers=False,
        timeout_graceful_shutdown=3,
    )
    server = uvicorn.Server(config)
    parent = os.getppid()

    async def serve():
        task = asyncio.create_task(server.serve())
        while not task.done():
            if os.getppid() != parent:
                server.should_exit = True
            await asyncio.sleep(1)
        await task

    asyncio.run(serve())


if __name__ == "__main__":
    main()
