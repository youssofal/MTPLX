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


def create_panel(
    engine_port: int, key: str | None, bridge: AppBridge, lan: bool = False
) -> FastAPI:
    upstream = f"http://127.0.0.1:{engine_port}"
    jobs = Path.home() / ".mtplx" / "forge"
    build = None
    run_id = None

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
                if path.is_symlink() or path.stat().st_size > 500_000:
                    continue
                data = json.loads(path.read_text())
                if isinstance(data, dict) and "progress" in data:
                    steps.append({"stage": path.stem, "progress": data["progress"]})
        return {
            **info,
            "failed": bridge.failure,
            "engine_port": engine_port,
            "forge": None if not build else {"exit": build.returncode, "steps": steps},
        }

    @app.get("/admin/web/models")
    async def models():
        return await installed()

    @app.get("/admin/web/discover")
    async def discover(query: str = "MTPLX"):
        return await cli("forge", "discover", "--query=" + query[:100], "--json")

    lock = asyncio.Lock()

    @app.post("/admin/web/{action}")
    async def control(action: str, request: Request, body: dict):
        nonlocal build, run_id
        if request.headers.get("x-mtplx-panel") != "1":
            raise HTTPException(403, "Dashboard only")
        if lock.locked():
            raise HTTPException(409, "Busy")
        async with lock:
            if action == "cancel" and run_id and build and build.returncode is None:
                await cli("forge", "cancel", run_id)
                return {"ok": True}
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
