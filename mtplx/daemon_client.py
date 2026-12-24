"""Client-side helpers for cooperating with an already-running MTPLX daemon.

``mtplx start`` historically assumed it owned the machine: it loaded models
in-process and treated a busy port as a fatal error. With the macOS app
keeping a daemon alive, the CLI must instead detect that daemon, attach to
it for chat, classify who actually owns a busy port, and stop daemons
cleanly. Everything here is stdlib-only (urllib/http.client) because these
paths must work in every install flavor, including the minimal venv the app
bootstraps.
"""

from __future__ import annotations

import http.client
import inspect
import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping

# The app daemon's default port plus the per-target defaults `mtplx start`
# assigns (opencode/hermes).
DAEMON_PROBE_PORTS: tuple[int, ...] = (8000, 18083, 18085)
ATTACH_PROBE_ENV = "MTPLX_START_ATTACH_PROBE"
_PROBE_DISABLED_VALUES = frozenset({"0", "off", "no", "false", "disabled"})
# Attached chat runs against a daemon on this machine, so the TCP connect
# either succeeds at once or the daemon is gone.
ATTACH_CHAT_CONNECT_TIMEOUT_S = 5.0
# A healthy streamed request never goes quiet for long: the server writes an
# SSE keep-alive comment every 5 s before the first token (10 s progress
# chunks fill any later gap), and its own stall watchdog fails a frozen model
# owner with an error frame well inside 300 s. Only a daemon that is wedged
# (or a dead connection) puts nothing on the wire for this long, so waiting
# it out never trips on a slow prefill of a large prompt.
ATTACH_CHAT_INACTIVITY_TIMEOUT_S = 120.0
# The longest clean exit of a server: up to 5 s until open streams are closed,
# then up to 10 s to write the chats it has not saved yet to the SSD. Killed
# before that, each of them is read again in full after the restart.
DEFAULT_STOP_GRACE_S = 16.0
JIT_ROUTER_STOP_GRACE_S = 15.0


def _format_host_port(host: str, port: int) -> str:
    clean = str(host or "").strip()
    if ":" in clean and not (clean.startswith("[") and clean.endswith("]")):
        return f"[{clean}]:{int(port)}"
    return f"{clean}:{int(port)}"


@dataclass(frozen=True)
class RunningDaemon:
    """A healthy MTPLX server discovered over ``/health``."""

    host: str
    port: int
    model: str | None
    model_path: str | None
    launch_id: str | None
    pid: int | None
    api_key_required: bool
    health: Mapping[str, Any]

    @property
    def base_url(self) -> str:
        return f"http://{_format_host_port(self.host, self.port)}"

    @property
    def owned_by_app(self) -> bool:
        return bool(self.launch_id)

    @property
    def owner_label(self) -> str:
        return "the MTPLX app" if self.owned_by_app else "another MTPLX server"


def _connect_host(host: str) -> str:
    return "127.0.0.1" if host in {"0.0.0.0", "::"} else host


def is_loopback_host(host: str | None) -> bool:
    """Return True iff ``host`` names this local machine (loopback or local bind)."""

    raw = str(host or "").strip().lower()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    if not raw:
        return False
    if raw in {"localhost", "0.0.0.0", "::"}:
        return True
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return addr.ipv4_mapped.is_loopback
    return False


def _origin_tuple(url: str) -> tuple[str, str, int] | None:
    parsed = urllib.parse.urlsplit(str(url or ""))
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        return None
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    return (scheme, hostname, int(port))


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse cross-origin HTTP redirects so credentials never leak to another host/port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        src_origin = _origin_tuple(req.full_url)
        dst_origin = _origin_tuple(resolved)
        if src_origin is None or dst_origin is None or src_origin != dst_origin:
            raise urllib.error.URLError(
                f"refused cross-origin redirect from {req.full_url} to {resolved}"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _open_same_origin(
    request: urllib.request.Request, *, timeout: float | None
) -> Any:
    opener = urllib.request.build_opener(_SameOriginRedirectHandler())
    return opener.open(request, timeout=timeout)


def _is_mtplx_health_payload(payload: Any) -> bool:
    """Return True iff a ``/health`` JSON document genuinely identifies MTPLX."""

    if not isinstance(payload, dict) or payload.get("ok") is not True:
        return False
    if isinstance(payload.get("startup"), dict):
        return True
    jit = payload.get("jit")
    if jit is True or isinstance(jit, dict):
        return True
    if "model" in payload and any(
        key in payload
        for key in (
            "model_path",
            "profile",
            "settings",
            "scheduler",
            "backend",
            "runtime_mode",
            "execution_window",
            "mtp_depth",
            "mtplx_version",
        )
    ):
        return True
    return False


def _www_authenticate_has_mtplx_realm(www_auth: str) -> bool:
    """True when ``WWW-Authenticate`` is a Bearer challenge with ``realm="mtplx"``."""

    lowered = www_auth.strip().lower()
    if not lowered.startswith("bearer"):
        return False
    params = lowered[len("bearer") :].strip()
    if not params:
        return False
    for part in params.split(","):
        token = part.strip()
        key, sep, val = token.partition("=")
        if sep and key.strip() == "realm":
            cleaned = val.strip().strip('"').strip("'").strip()
            if cleaned == "mtplx":
                return True
    return False


def _is_mtplx_auth_challenge(status: int, headers: Any, body: bytes) -> bool:
    """Confirm whether an HTTP 401/403 response came from an MTPLX auth gate.

    Requires MTPLX-specific identity (an ``X-MTPLX-*`` response header,
    ``WWW-Authenticate: Bearer realm="mtplx"``, or explicit ``"mtplx"`` text in
    the error payload) — never generic OpenAI-compatible ``authentication_error``
    or ``invalid_api_key`` strings that third-party proxies also emit.
    """

    if status not in (401, 403):
        return False
    www_auth = ""
    if headers is not None:
        try:
            www_auth = str(headers.get("WWW-Authenticate") or "").strip()
        except Exception:
            www_auth = ""
        try:
            for key in headers.keys():
                if str(key).lower().startswith("x-mtplx-"):
                    return True
        except Exception:
            pass
    if www_auth:
        if not www_auth.lower().startswith("bearer"):
            # Basic / Digest / NTLM / etc. challenges never come from MTPLX.
            return False
        if _www_authenticate_has_mtplx_realm(www_auth):
            return True
    if not body:
        return False
    try:
        payload = json.loads(body.decode("utf-8", errors="replace"))
    except (ValueError, UnicodeDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    err = payload.get("error")
    if isinstance(err, dict):
        err_msg = str(err.get("message") or "").strip().lower()
        err_detail = str(err.get("detail") or "").strip().lower()
        if "mtplx" in err_msg or "mtplx" in err_detail:
            return True
    elif isinstance(err, str) and "mtplx" in err.lower():
        return True
    return False


def _probe_mtplx_dashboard_identity(
    scheme: str,
    netloc: str,
    *,
    timeout: float = 1.0,
) -> bool:
    """Credential-free probe of ``/dashboard`` (served unauthenticated by MTPLX)."""

    url = f"{scheme}://{netloc}/dashboard"
    request = urllib.request.Request(url)
    try:
        with _open_same_origin(request, timeout=min(float(timeout), 1.0)) as response:
            headers = getattr(response, "headers", None)
            if headers is not None:
                for key in headers.keys():
                    if str(key).lower().startswith("x-mtplx-"):
                        return True
            snippet = response.read(4096).decode("utf-8", errors="replace")
            return "mtplx" in snippet.lower()
    except Exception:
        return False


def _verify_mtplx_origin(
    scheme: str,
    netloc: str,
    *,
    timeout: float = 1.5,
) -> bool:
    """Confirm that ``scheme://netloc`` is an MTPLX server without sending credentials."""

    health_url = f"{scheme}://{netloc}/health"
    request = urllib.request.Request(health_url)
    try:
        with _open_same_origin(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return _is_mtplx_health_payload(payload)
    except urllib.error.HTTPError as exc:
        body = b""
        with suppress(Exception):
            body = exc.read(4096)
        headers = getattr(exc, "headers", None)
        code = int(exc.code)
        with suppress(Exception):
            exc.close()
        if code in (401, 403):
            return _is_mtplx_auth_challenge(code, headers, body) or _probe_mtplx_dashboard_identity(
                scheme, netloc, timeout=timeout
            )
        return False
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError,
    ):
        return False


def open_daemon_request(
    request: urllib.request.Request,
    *,
    api_key: str | None = None,
    timeout: float | None = 5.0,
    verify_origin: bool = True,
) -> Any:
    """Open an HTTP request against an MTPLX daemon safely.

    - Rejects cross-origin redirects so bearer tokens can never be forwarded to
      another host or port.
    - When credentials are present (``api_key`` or an existing Authorization /
      X-API-Key header) and ``verify_origin`` is True, verifies the target
      origin speaks MTPLX via a credential-free probe BEFORE attaching or
      sending credentials.
    """

    parsed = urllib.parse.urlsplit(request.full_url)
    origin = _origin_tuple(request.full_url)
    if origin is None:
        raise urllib.error.URLError(f"unsupported daemon request URL: {request.full_url}")

    has_existing_auth = request.has_header("Authorization") or request.has_header("X-api-key")
    has_credentials = bool(api_key) or has_existing_auth
    if has_credentials and verify_origin:
        probe_timeout = 2.0 if timeout is None else min(float(timeout), 2.0)
        if not _verify_mtplx_origin(parsed.scheme.lower(), parsed.netloc, timeout=probe_timeout):
            raise urllib.error.URLError(
                f"refused to send API key to unverified non-MTPLX server at {parsed.scheme}://{parsed.netloc}"
            )

    headers = dict(request.header_items())
    if api_key:
        if not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {api_key}"
        if not any(k.lower() == "x-api-key" for k in headers):
            headers["X-API-Key"] = api_key

    outgoing = urllib.request.Request(
        request.full_url,
        data=request.data,
        headers=headers,
        method=request.get_method(),
    )
    return _open_same_origin(outgoing, timeout=timeout)


def port_is_open(host: str, port: int, *, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((_connect_host(host), int(port)), timeout=timeout):
            return True
    except OSError:
        return False


@dataclass(frozen=True)
class _HealthProbeResult:
    daemon: RunningDaemon | None = None
    auth_required: bool = False
    mtplx_confirmed: bool = False
    auth_status: int | None = None


def _daemon_from_health_payload(host: str, port: int, payload: Mapping[str, Any]) -> RunningDaemon:
    startup = payload.get("startup")
    startup = startup if isinstance(startup, dict) else {}
    jit = payload.get("jit")
    jit_dict = jit if isinstance(jit, dict) else {}
    launch_id = startup.get("launch_id") or jit_dict.get("launch_id")
    # When a JIT router fronts a loaded child model, the router owns the public
    # listening socket while startup.pid belongs to the child worker; stop must
    # target jit.router_pid.
    raw_router_pid = jit_dict.get("router_pid")
    if isinstance(raw_router_pid, int) and not isinstance(raw_router_pid, bool):
        pid: int | None = int(raw_router_pid)
    else:
        raw_pid = startup.get("pid")
        pid = int(raw_pid) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
    model_val = payload.get("model") or jit_dict.get("loaded_model")
    return RunningDaemon(
        host=_connect_host(host),
        port=int(port),
        model=(str(model_val) if model_val else None),
        model_path=(
            str(payload.get("model_path")) if payload.get("model_path") else None
        ),
        launch_id=(str(launch_id) if launch_id else None),
        pid=pid,
        api_key_required=bool(
            startup.get("api_key_required") or jit_dict.get("api_key_required")
        ),
        health=payload,
    )


def _probe_daemon_health(
    host: str,
    port: int,
    *,
    timeout: float = 1.5,
    api_key: str | None = None,
) -> _HealthProbeResult:
    """Query ``/health`` on ``host:port`` credential-free first, then authenticate
    only after confirming MTPLX identity."""

    connect_host = _connect_host(host)
    netloc = _format_host_port(connect_host, port)
    url = f"http://{netloc}/health"

    # Phase 1: Always probe without credentials so an API key is never sent
    # to a non-MTPLX listener or across a redirect.
    try:
        with _open_same_origin(urllib.request.Request(url), timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = b""
        with suppress(Exception):
            body = exc.read(4096)
        headers = getattr(exc, "headers", None)
        code = int(exc.code)
        with suppress(Exception):
            exc.close()
        if code not in (401, 403):
            return _HealthProbeResult()
        confirmed = _is_mtplx_auth_challenge(code, headers, body) or _probe_mtplx_dashboard_identity(
            "http", netloc, timeout=timeout
        )
        if not confirmed or not api_key:
            return _HealthProbeResult(
                auth_required=True,
                mtplx_confirmed=confirmed,
                auth_status=code,
            )
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError,
    ):
        return _HealthProbeResult()
    else:
        if not _is_mtplx_health_payload(payload):
            return _HealthProbeResult()
        return _HealthProbeResult(
            daemon=_daemon_from_health_payload(host, port, payload),
            mtplx_confirmed=True,
        )

    # Phase 2: Target confirmed as an authenticated MTPLX server and we have a key.
    auth_request = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
    )
    try:
        with _open_same_origin(auth_request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        with suppress(Exception):
            exc.close()
        return _HealthProbeResult(
            auth_required=code in (401, 403),
            mtplx_confirmed=True,
            auth_status=code if code in (401, 403) else None,
        )
    except (
        urllib.error.URLError,
        TimeoutError,
        json.JSONDecodeError,
        UnicodeDecodeError,
        OSError,
    ):
        return _HealthProbeResult()
    if not _is_mtplx_health_payload(payload):
        return _HealthProbeResult()
    return _HealthProbeResult(
        daemon=_daemon_from_health_payload(host, port, payload),
        mtplx_confirmed=True,
    )


def fetch_daemon_health(
    host: str,
    port: int,
    *,
    timeout: float = 1.5,
    api_key: str | None = None,
) -> RunningDaemon | None:
    """Return the daemon behind ``host:port`` or ``None`` when it is not one."""

    return _probe_daemon_health(host, port, timeout=timeout, api_key=api_key).daemon


def attach_probe_enabled() -> bool:
    raw = str(os.environ.get(ATTACH_PROBE_ENV) or "").strip().lower()
    return raw not in _PROBE_DISABLED_VALUES


def probe_running_daemons(
    *,
    host: str = "127.0.0.1",
    ports: tuple[int, ...] = DAEMON_PROBE_PORTS,
    timeout: float = 1.0,
    api_key: str | None = None,
) -> list[RunningDaemon]:
    """All healthy MTPLX daemons on the given ports, probe order preserved."""

    daemons: list[RunningDaemon] = []
    for port in ports:
        if not port_is_open(host, port):
            continue
        daemon = fetch_daemon_health(host, port, timeout=timeout, api_key=api_key)
        if daemon is not None:
            daemons.append(daemon)
    return daemons


def _app_persisted_port() -> int | None:
    """The MTPLX app's persisted daemon port, if any.

    The app's port preflight can bump the daemon off 8000 and persist
    the new port; CLI lanes that only probe the static defaults then
    miss a perfectly attachable daemon (QA-121/QA-122).
    """

    try:
        from mtplx.app_settings import read_app_settings

        port = int(getattr(read_app_settings(), "port", 0) or 0)
        return port if port > 0 else None
    except Exception:
        return None


def default_probe_ports() -> tuple[int, ...]:
    """Static probe ports plus the app's persisted (possibly bumped) port."""

    app_port = _app_persisted_port()
    if app_port and app_port not in DAEMON_PROBE_PORTS:
        return (app_port, *DAEMON_PROBE_PORTS)
    return DAEMON_PROBE_PORTS


def detect_attachable_daemon(
    *,
    host: str = "127.0.0.1",
    ports: tuple[int, ...] | None = None,
    api_key: str | None = None,
) -> RunningDaemon | None:
    """First attachable daemon, honoring the ``MTPLX_START_ATTACH_PROBE`` kill switch."""

    if not attach_probe_enabled():
        return None
    if ports is None:
        ports = default_probe_ports()
    daemons = probe_running_daemons(host=host, ports=ports, api_key=api_key)
    return daemons[0] if daemons else None


# ---------- port classification ---------------------------------------------

PORT_FREE = "free"
PORT_APP_DAEMON = "app_daemon"
PORT_MTPLX_SERVER = "mtplx_server"
PORT_AUTH_REQUIRED = "auth_required"
PORT_FOREIGN = "foreign"


@dataclass(frozen=True)
class PortOccupant:
    kind: str  # free | app_daemon | mtplx_server | auth_required | foreign
    daemon: RunningDaemon | None = None
    mtplx_confirmed: bool = False
    auth_status: int | None = None


def classify_port_occupant(
    host: str,
    port: int,
    *,
    timeout: float = 1.5,
    api_key: str | None = None,
) -> PortOccupant:
    """Identify who owns a port so error copy can be actionable.

    ``app_daemon``: a healthy MTPLX server launched by the macOS app
    (``startup.launch_id`` present). ``mtplx_server``: a healthy MTPLX
    server without a launch id (an older CLI ``mtplx serve`` terminal).
    ``auth_required``: a server on the port answered HTTP 401/403 to ``/health``
    (check ``mtplx_confirmed`` before naming it MTPLX).
    ``foreign``: something is listening but does not speak MTPLX health.
    """

    if not port_is_open(host, port):
        return PortOccupant(kind=PORT_FREE)
    probe = _probe_daemon_health(host, port, timeout=timeout, api_key=api_key)
    if probe.auth_required:
        return PortOccupant(
            kind=PORT_AUTH_REQUIRED,
            mtplx_confirmed=probe.mtplx_confirmed,
            auth_status=probe.auth_status,
        )
    daemon = probe.daemon
    if daemon is None:
        return PortOccupant(kind=PORT_FOREIGN)
    if daemon.owned_by_app:
        return PortOccupant(kind=PORT_APP_DAEMON, daemon=daemon, mtplx_confirmed=True)
    return PortOccupant(kind=PORT_MTPLX_SERVER, daemon=daemon, mtplx_confirmed=True)


def app_configured_port() -> int | None:
    """The port the macOS app has persisted, or None when there is no app
    setting. Public alias so caller lanes can ask "did the user configure
    this port?" without reaching into a private helper."""

    return _app_persisted_port()


# A stopping MTPLX server keeps its listener while it drains, but its
# /health stops answering first, so classify_port_occupant reads it as
# PORT_FOREIGN for those few seconds. Issue #409: every stop/start cycle
# then tripped the "in use by another app" fallback and silently moved a
# configured 1234 to 1235. Long enough to cover a normal drain, short
# enough that a genuinely foreign listener does not stall a launch.
PORT_SETTLE_TIMEOUT_S = 5.0
PORT_SETTLE_POLL_S = 0.25


def wait_for_port_settle(
    host: str,
    port: int,
    *,
    timeout_s: float = PORT_SETTLE_TIMEOUT_S,
    poll_s: float = PORT_SETTLE_POLL_S,
    api_key: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> PortOccupant:
    """Re-classify a foreign-looking port until it settles, or time out.

    Returns the last classification. Anything other than PORT_FOREIGN is
    terminal and returns immediately.

    This does NOT claim to identify the owning process; it separates a
    TRANSIENT occupant that clears on its own (our own draining server,
    a socket in the tail of TIME_WAIT, a listener mid-restart) from a
    STEADY foreign listener that is still there after the window. That is
    the distinction the caller's decision actually needs, and it needs no
    lsof, no psutil, and no new dependency.
    """

    deadline = clock() + max(0.0, float(timeout_s))
    occupant = classify_port_occupant(host, port, api_key=api_key)
    while occupant.kind == PORT_FOREIGN and clock() < deadline:
        sleep(max(0.0, float(poll_s)))
        occupant = classify_port_occupant(host, port, api_key=api_key)
    return occupant


@dataclass(frozen=True)
class ForeignListener:
    """Who holds a port that does not answer ``/health`` (issue #503).

    ``launch_id`` is the ``MTPLX_APP_LAUNCH_ID`` the macOS app gave the
    process at launch: set, the "foreign" listener is one of our own daemons
    that wedged (socket alive, ``/health`` dead); None, it is a stranger's
    process or a CLI-started server. SYNC PAIR: PortPreflight.appOwnedListener
    in the app resolves the same identity and reaps its own wedged daemon in
    place; the CLI names it and leaves the process alone.
    """

    pid: int
    launch_id: str | None

    @property
    def owned_by_app(self) -> bool:
        return bool(self.launch_id)


def _parse_lsof_listen_endpoint(name: str) -> tuple[str, int] | None:
    """Parse an ``lsof -nP -F n`` TCP LISTEN endpoint into ``(bind_host, port)``."""
    text = str(name or "").strip()
    if not text or "->" in text:
        return None
    if text.startswith("["):
        host_part, sep, port_part = text[1:].partition("]:")
        if not sep:
            return None
    else:
        host_part, sep, port_part = text.rpartition(":")
        if not sep:
            return None
    try:
        parsed_port = int(port_part)
    except ValueError:
        return None
    if parsed_port <= 0 or not host_part:
        return None
    return host_part, parsed_port


def _resolve_target_local_ips(
    host: str, port: int
) -> set[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Resolve the addressed local host into concrete IP address objects."""
    raw = _connect_host(str(host or "").strip())
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1]
    raw = raw.split("%", 1)[0].strip()
    if not raw:
        return set()
    try:
        addr = ipaddress.ip_address(raw)
    except ValueError:
        resolved: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = set()
        try:
            for _fam, _socktype, _proto, _canon, sockaddr in socket.getaddrinfo(
                raw, int(port), type=socket.SOCK_STREAM
            ):
                if not sockaddr:
                    continue
                ip_text = str(sockaddr[0]).split("%", 1)[0]
                try:
                    ip_obj = ipaddress.ip_address(ip_text)
                except ValueError:
                    continue
                resolved.add(ip_obj)
                if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
                    resolved.add(ip_obj.ipv4_mapped)
        except OSError:
            pass
        if not resolved and raw.lower() == "localhost":
            return {ipaddress.IPv4Address("127.0.0.1"), ipaddress.IPv6Address("::1")}
        return resolved
    out: set[ipaddress.IPv4Address | ipaddress.IPv6Address] = {addr}
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        out.add(addr.ipv4_mapped)
    return out


def _listen_endpoint_matches_target_ips(
    sock_type: str | None,
    bind_host: str,
    target_ips: set[ipaddress.IPv4Address | ipaddress.IPv6Address],
) -> bool:
    """True iff a TCP listener bound to ``(sock_type, bind_host)`` can serve ``target_ips``."""
    if not target_ips:
        return False
    clean_bind = bind_host.strip()
    if clean_bind.startswith("[") and clean_bind.endswith("]"):
        clean_bind = clean_bind[1:-1]
    clean_bind = clean_bind.split("%", 1)[0].strip()
    if not clean_bind:
        return False
    has_v4 = any(ip.version == 4 for ip in target_ips)
    has_v6 = any(ip.version == 6 for ip in target_ips)
    norm_type = str(sock_type or "").strip().lower()
    if clean_bind == "*":
        if norm_type == "ipv4":
            return has_v4
        if norm_type == "ipv6":
            # Dual-stack IPv6 wildcard (`::` / `*:port`) serves IPv6 and may
            # also accept IPv4 connections when IPV6_V6ONLY=0.
            return has_v6 or has_v4
        return True
    try:
        bind_ip = ipaddress.ip_address(clean_bind)
    except ValueError:
        return False
    if bind_ip == ipaddress.IPv4Address("0.0.0.0"):
        return has_v4
    if bind_ip == ipaddress.IPv6Address("::"):
        return has_v6 or has_v4
    if isinstance(bind_ip, ipaddress.IPv6Address) and bind_ip.ipv4_mapped is not None:
        return bind_ip in target_ips or bind_ip.ipv4_mapped in target_ips
    return bind_ip in target_ips


def _parse_lsof_listening_pids(
    stdout: str,
    port: int,
    *,
    host: str | None = None,
) -> list[int]:
    """Parse ``lsof -nP -iTCP:<port> -sTCP:LISTEN -F ptn`` output, matching both bind address and port."""
    target_port = int(port)
    target_ips = _resolve_target_local_ips(host, target_port) if host is not None else None
    pids: list[int] = []
    seen: set[int] = set()
    current_pid: int | None = None
    current_type: str | None = None
    for raw_line in stdout.splitlines():
        if not raw_line:
            continue
        tag, value = raw_line[0], raw_line[1:].strip()
        if tag == "p":
            current_type = None
            try:
                parsed_pid = int(value)
            except ValueError:
                current_pid = None
                continue
            current_pid = parsed_pid if parsed_pid > 1 else None
        elif tag == "f":
            current_type = None
        elif tag == "t":
            current_type = value
        elif tag == "n" and current_pid is not None:
            endpoint = _parse_lsof_listen_endpoint(value)
            if endpoint is None:
                continue
            bind_host, bind_port = endpoint
            if bind_port != target_port:
                continue
            if target_ips is not None and not _listen_endpoint_matches_target_ips(
                current_type, bind_host, target_ips
            ):
                continue
            if current_pid not in seen:
                seen.add(current_pid)
                pids.append(current_pid)
    return pids


def listening_process_ids(port: int, *, host: str | None = None) -> list[int]:
    """PIDs with a TCP listener on ``port`` (optionally filtered to ``host``'s local address)."""

    lsof_bin = "/usr/sbin/lsof" if os.path.exists("/usr/sbin/lsof") else shutil.which("lsof")
    if not lsof_bin:
        return []
    try:
        proc = subprocess.run(
            [lsof_bin, "-nP", f"-iTCP:{int(port)}", "-sTCP:LISTEN", "-F", "ptn"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return _parse_lsof_listening_pids(proc.stdout, int(port), host=host)


_listening_pids_on_port = listening_process_ids


def _call_listening_process_ids(port: int, *, host: str | None = None) -> list[int]:
    if host is None:
        return listening_process_ids(port)
    try:
        params = inspect.signature(listening_process_ids).parameters
        accepts_host = "host" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        accepts_host = True
    if accepts_host:
        return listening_process_ids(port, host=host)
    return listening_process_ids(port)


def process_app_launch_id(pid: int) -> str | None:
    """The ``MTPLX_APP_LAUNCH_ID`` in ``pid``'s environment, or None.

    Read from the kernel's own argv/env image (``KERN_PROCARGS2``), never
    from ``ps`` text, so an argument that merely contains the token cannot
    pass as ownership. None off macOS, for another user's process, or for a
    process without the marker.
    """

    if sys.platform != "darwin":
        return None
    try:
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        ctl_kern, kern_procargs2 = 1, 49
        mib = (ctypes.c_int * 3)(ctl_kern, kern_procargs2, int(pid))
        size = ctypes.c_size_t(0)
        if libc.sysctl(mib, 3, None, ctypes.byref(size), None, 0) != 0:
            return None
        buffer = ctypes.create_string_buffer(max(1, size.value))
        if libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0) != 0:
            return None
        raw = buffer.raw[: size.value]
    except (OSError, AttributeError, ValueError):
        return None
    if len(raw) < 4:
        return None
    argc = int.from_bytes(raw[:4], "little", signed=True)
    if argc < 0:
        return None
    cursor = 4

    def skip_cstring(at: int) -> int | None:
        end = raw.find(b"\0", at)
        return None if end < 0 else end + 1

    nxt = skip_cstring(cursor)  # the exec path
    if nxt is None:
        return None
    cursor = nxt
    while cursor < len(raw) and raw[cursor] == 0:
        cursor += 1
    for _ in range(argc):
        nxt = skip_cstring(cursor)
        if nxt is None:
            return None
        cursor = nxt
    prefix = b"MTPLX_APP_LAUNCH_ID="
    while cursor < len(raw):
        while cursor < len(raw) and raw[cursor] == 0:
            cursor += 1
        if cursor >= len(raw):
            break
        end = raw.find(b"\0", cursor)
        if end < 0:
            end = len(raw)
        entry = raw[cursor:end]
        cursor = end + 1
        if entry.startswith(prefix):
            value = entry[len(prefix):].decode("utf-8", "replace").strip()
            return value or None
    return None


def describe_foreign_listener(port: int) -> ForeignListener | None:
    """Identity of the process holding a foreign-looking ``port``, or None."""

    pids = listening_process_ids(port)
    if not pids:
        return None
    for pid in pids:
        launch_id = process_app_launch_id(pid)
        if launch_id:
            return ForeignListener(pid=pid, launch_id=launch_id)
    return ForeignListener(pid=pids[0], launch_id=None)


def port_busy_advice(
    occupant: PortOccupant,
    *,
    port: int,
    listener: ForeignListener | None = None,
) -> list[str]:
    """Actionable, occupant-aware copy for a busy port.

    ``listener`` (``describe_foreign_listener``) turns the generic "another
    app" line into the truth when the port is held by a daemon the macOS app
    launched that stopped answering (issue #503): the pid, and how to clear
    it, instead of a hunt through other apps.
    """

    if occupant.kind == PORT_APP_DAEMON:
        model = occupant.daemon.model if occupant.daemon else None
        suffix = f" (model: {model})" if model else ""
        return [
            f"Port {port} is the MTPLX app's running server{suffix}.",
            "Use the app's Stop button, or run: "
            f"mtplx stop --port {port}",
        ]
    if occupant.kind == PORT_MTPLX_SERVER:
        return [
            f"Port {port} is an MTPLX server started outside the app.",
            "Press Ctrl-C in that server's terminal, or run: "
            f"mtplx stop --port {port}",
        ]
    if occupant.kind == PORT_AUTH_REQUIRED:
        if occupant.mtplx_confirmed:
            return [
                f"Port {port} is a running MTPLX server that requires an API key.",
                f"Stop it with: mtplx stop --port {port} --api-key-file <path> "
                "(or --api-key <key>).",
            ]
        status_text = f"HTTP {occupant.auth_status}" if occupant.auth_status else "HTTP 401/403"
        return [
            f"Port {port} returned {status_text} (authentication required), and its "
            "identity could not be confirmed as MTPLX.",
            f"If it is an authenticated MTPLX server, pass --api-key-file <path> "
            f"or --api-key <key> (e.g. mtplx stop --port {port} --api-key-file <path>).",
        ]
    if listener is not None and listener.owned_by_app:
        return [
            (
                f"Port {port} is held by pid {listener.pid}, an MTPLX daemon "
                "the app launched that is no longer answering (it wedged)."
            ),
            (
                "Press Stop in the MTPLX app (or quit the app), or run: "
                f"kill {listener.pid}"
            ),
        ]
    if listener is not None:
        return [
            f"Port {port} is in use by another app (not MTPLX): pid {listener.pid}.",
        ]
    return [
        f"Port {port} is in use by another app (not MTPLX).",
    ]


def find_free_port(
    host: str,
    start_port: int,
    *,
    attempts: int = 50,
) -> int | None:
    """First bindable port at or above ``start_port``; ``None`` when exhausted."""

    bind_host = _connect_host(host)
    for candidate in range(int(start_port), int(start_port) + int(attempts)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((bind_host, candidate))
            return candidate
        except OSError:
            continue
    return None


# ---------- stopping a daemon -------------------------------------------------


def _process_identity(pid: int) -> tuple[str | None, str | None]:
    """Snapshot ``(start_time, command)`` for ``pid`` to detect PID recycling."""

    try:
        proc = subprocess.run(
            ["/bin/ps", "-o", "lstart=,command=", "-p", str(int(pid))],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (None, None)
    if proc.returncode != 0:
        return (None, None)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return (None, None)
    line = lines[0]
    parts = line.split(None, 5)
    if len(parts) >= 6:
        return (" ".join(parts[:5]), parts[5])
    return (line, None)


def _pid_looks_like_local_mtplx(pid: int) -> bool:
    if process_app_launch_id(pid):
        return True
    _lstart, command = _process_identity(pid)
    if command:
        lowered = command.lower()
        return "mtplx" in lowered and ("openai" in lowered or "serve" in lowered or "jit_router" in lowered)
    return False


def _is_jit_router_daemon(daemon: RunningDaemon) -> bool:
    jit = daemon.health.get("jit") if isinstance(daemon.health, Mapping) else None
    return bool(jit is True or (isinstance(jit, Mapping) and jit.get("enabled")))


def _verify_local_pid_owns_port(
    pid: int, port: int, *, host: str | None = None
) -> tuple[bool, str]:
    """Confirm that local ``pid`` owns the TCP listener on ``host:port`` before signaling.

    Requires verified local socket ownership from ``lsof`` matching BOTH the
    addressed local IP/host (or compatible wildcard) and port; never falls back
    to command-line text matching when listening-socket discovery is empty or fails.
    """

    listening = _call_listening_process_ids(port, host=host)
    if not listening:
        return False, "pid_unverified"
    if pid in listening:
        return True, "ok"
    return False, "pid_mismatch"


def stop_daemon(
    host: str,
    port: int,
    *,
    grace_s: float | None = None,
    timeout: float = 1.5,
    api_key: str | None = None,
    kill: Callable[[int, int], None] = os.kill,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    verify_pid_owner: Callable[[int, int], bool] | None = None,
) -> dict[str, Any]:
    """Stop the local MTPLX daemon on ``host:port`` via its verified local pid.

    Refuses non-loopback hosts outright (never passes a remote server's PID
    to local ``os.kill``). On loopback, verifies the PID is ``> 1`` and owns
    the local listening socket on ``host:port`` before ``SIGTERM`` and rechecks
    ownership/identity before escalating to ``SIGKILL``.
    """

    if not is_loopback_host(host):
        return {
            "ok": False,
            "reason": "remote_host",
            "host": str(host),
            "port": int(port),
        }

    occupant = classify_port_occupant(host, port, timeout=timeout, api_key=api_key)
    if occupant.kind == PORT_FREE:
        return {"ok": False, "reason": "no_server", "port": int(port)}
    if occupant.kind == PORT_AUTH_REQUIRED:
        result: dict[str, Any] = {
            "ok": False,
            "reason": "auth_required",
            "port": int(port),
            "mtplx_confirmed": occupant.mtplx_confirmed,
        }
        if occupant.auth_status is not None:
            result["status"] = occupant.auth_status
        return result
    if occupant.kind == PORT_FOREIGN:
        return {"ok": False, "reason": "not_mtplx", "port": int(port)}
    daemon = occupant.daemon
    if daemon is None or daemon.pid is None:
        return {"ok": False, "reason": "no_pid", "port": int(port)}
    if isinstance(daemon.pid, bool) or not isinstance(daemon.pid, int) or daemon.pid <= 1:
        return {
            "ok": False,
            "reason": "invalid_pid",
            "pid": daemon.pid,
            "port": int(port),
        }

    if verify_pid_owner is not None:
        owner_ok = bool(verify_pid_owner(daemon.pid, int(port)))
        owner_reason = "ok" if owner_ok else "pid_mismatch"
    else:
        owner_ok, owner_reason = _verify_local_pid_owns_port(
            daemon.pid, int(port), host=host
        )
    if not owner_ok:
        return {
            "ok": False,
            "reason": owner_reason,
            "pid": daemon.pid,
            "port": int(port),
        }

    is_jit_router = _is_jit_router_daemon(daemon)
    if grace_s is None:
        effective_grace_s = DEFAULT_STOP_GRACE_S
    else:
        effective_grace_s = max(0.0, float(grace_s))
        if is_jit_router and effective_grace_s > 0.0:
            effective_grace_s = max(effective_grace_s, JIT_ROUTER_STOP_GRACE_S)

    pre_launch_id = process_app_launch_id(daemon.pid)
    pre_identity = _process_identity(daemon.pid)

    def process_alive() -> bool:
        try:
            kill(daemon.pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True

    def _same_process_identity() -> bool:
        checked = False
        if pre_launch_id is not None:
            if process_app_launch_id(daemon.pid) != pre_launch_id:
                return False
            checked = True
        if pre_identity != (None, None):
            if _process_identity(daemon.pid) != pre_identity:
                return False
            checked = True
        return checked

    def still_same_target_before_sigkill() -> bool:
        if verify_pid_owner is not None:
            if not bool(verify_pid_owner(daemon.pid, int(port))):
                return False
            if pre_launch_id is not None or pre_identity != (None, None):
                return _same_process_identity()
            return True
        listening = _call_listening_process_ids(int(port), host=host)
        if listening and daemon.pid not in listening:
            # Another process now owns this host:port — refuse to SIGKILL old PID.
            return False
        # Always verify the captured pre-SIGTERM process identity (lstart/command
        # and/or app launch id) before escalating to SIGKILL — even when daemon.pid
        # still appears in listening_process_ids — so a recycled PID is never killed.
        return _same_process_identity()

    try:
        kill(daemon.pid, signal.SIGTERM)
    except ProcessLookupError:
        return {
            "ok": True,
            "pid": daemon.pid,
            "port": int(port),
            "signal": "none",
            "reason": "already_exited",
        }
    except PermissionError:
        return {
            "ok": False,
            "reason": "permission_denied",
            "pid": daemon.pid,
            "port": int(port),
        }
    deadline = clock() + effective_grace_s
    while clock() < deadline:
        if not process_alive():
            return {
                "ok": True,
                "pid": daemon.pid,
                "port": int(port),
                "signal": "SIGTERM",
            }
        sleep(0.2)
    if not process_alive():
        return {
            "ok": True,
            "pid": daemon.pid,
            "port": int(port),
            "signal": "SIGTERM",
        }
    if not still_same_target_before_sigkill():
        return {
            "ok": False,
            "reason": "pid_changed",
            "pid": daemon.pid,
            "port": int(port),
        }
    try:
        kill(daemon.pid, signal.SIGKILL)
    except ProcessLookupError:
        return {
            "ok": True,
            "pid": daemon.pid,
            "port": int(port),
            "signal": "SIGTERM",
        }
    return {
        "ok": True,
        "pid": daemon.pid,
        "port": int(port),
        "signal": "SIGKILL",
    }


# ---------- attach chat REPL ---------------------------------------------------


class AttachChatError(RuntimeError):
    pass


@dataclass
class _TurnResult:
    content: str
    reasoning: str
    finish_reason: str | None
    stats: Mapping[str, Any] | None
    cancelled: bool = False


def _sse_events(response: Any) -> Iterator[dict[str, Any]]:
    """Decode ``data:`` SSE frames from a streaming HTTP response."""

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:") :].strip()
        if data == "[DONE]":
            return
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            yield payload


class AttachChatSession:
    """Streaming chat client against a running daemon's OpenAI endpoint.

    History is client-side: the daemon stays stateless from the CLI's point
    of view and its session cache keys off the transcript like any other
    OpenAI client.
    """

    def __init__(
        self,
        daemon: RunningDaemon,
        *,
        api_key: str | None = None,
        connect_timeout: float = ATTACH_CHAT_CONNECT_TIMEOUT_S,
        inactivity_timeout: float = ATTACH_CHAT_INACTIVITY_TIMEOUT_S,
    ) -> None:
        self.daemon = daemon
        self.api_key = api_key
        self.connect_timeout = float(connect_timeout)
        self.inactivity_timeout = float(inactivity_timeout)
        self.history: list[dict[str, str]] = []
        self.last_stats: Mapping[str, Any] | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def run_turn(
        self,
        prompt: str,
        *,
        on_reasoning: Callable[[str], None] | None = None,
        on_content: Callable[[str], None] | None = None,
    ) -> _TurnResult:
        messages = [*self.history, {"role": "user", "content": prompt}]
        body = json.dumps(
            {
                "model": self.daemon.model,
                "messages": messages,
                "stream": True,
            }
        )
        connection = http.client.HTTPConnection(
            self.daemon.host,
            self.daemon.port,
            timeout=self.connect_timeout,
        )
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        stats: Mapping[str, Any] | None = None
        cancelled = False
        try:
            try:
                connection.connect()
            except TimeoutError:
                raise AttachChatError(
                    f"could not connect to the server within {self.connect_timeout:.0f}s"
                ) from None
            # The short timeout above governed the TCP connect only. From here
            # on the socket waits at most the inactivity deadline for the
            # response headers and then between SSE frames: a wedged daemon
            # used to leave this loop blocked forever with a blank answer.
            connection.sock.settimeout(self.inactivity_timeout)
            connection.request(
                "POST", "/v1/chat/completions", body=body, headers=self._headers()
            )
            response = connection.getresponse()
            if response.status != 200:
                detail = response.read().decode("utf-8", errors="replace")
                raise AttachChatError(
                    f"server returned HTTP {response.status}: {detail[:300]}"
                )
            try:
                for payload in _sse_events(response):
                    choices = payload.get("choices") or []
                    choice = choices[0] if choices else {}
                    delta = choice.get("delta") or {}
                    reasoning_text = delta.get("reasoning_content")
                    if isinstance(reasoning_text, str) and reasoning_text:
                        reasoning_parts.append(reasoning_text)
                        if on_reasoning is not None:
                            on_reasoning(reasoning_text)
                    content_text = delta.get("content")
                    if isinstance(content_text, str) and content_text:
                        content_parts.append(content_text)
                        if on_content is not None:
                            on_content(content_text)
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    if isinstance(payload.get("mtplx_stats"), dict):
                        stats = payload["mtplx_stats"]
                    if isinstance(payload.get("error"), dict):
                        message = str(
                            payload["error"].get("message") or "server error"
                        )
                        raise AttachChatError(message)
            except KeyboardInterrupt:
                # Closing the connection triggers the server's
                # disconnect-cancel path, so generation stops promptly.
                cancelled = True
        except TimeoutError:
            raise AttachChatError(
                "server stopped responding "
                f"(nothing received for {self.inactivity_timeout:.0f}s)"
            ) from None
        finally:
            try:
                connection.close()
            except Exception:
                pass
        content = "".join(content_parts)
        if not cancelled:
            self.history.append({"role": "user", "content": prompt})
            self.history.append({"role": "assistant", "content": content})
            if stats is not None:
                self.last_stats = stats
        return _TurnResult(
            content=content,
            reasoning="".join(reasoning_parts),
            finish_reason=finish_reason,
            stats=stats,
            cancelled=cancelled,
        )


def _stats_line_fields(stats: Mapping[str, Any]) -> dict[str, Any]:
    def _float(key: str) -> float | None:
        value = stats.get(key)
        return float(value) if isinstance(value, (int, float)) else None

    depth = stats.get("mtp_depth")
    return {
        "tok_s": _float("decode_tok_s" if "decode_tok_s" in stats else "tok_s"),
        "accept_rate": _float("accept_rate"),
        "depth": int(depth) if isinstance(depth, int) else None,
        "time_to_first_token_s": _float("ttft_s"),
        "elapsed_s": _float("request_elapsed_s") or _float("elapsed_s"),
    }


def run_attach_chat(
    daemon: RunningDaemon,
    *,
    api_key: str | None = None,
    prompt: str | None = None,
    input_fn: Callable[[str], str] = input,
    printer: Any | None = None,
) -> int:
    """Interactive (or one-shot) chat attached to a running daemon.

    The model never loads a second time: every turn is an HTTP streaming
    request against the daemon that already holds it.
    """

    if printer is None:
        from mtplx.ui.chat_printer import ChatPrinter

        printer = ChatPrinter()
    session = AttachChatSession(daemon, api_key=api_key)
    printer.print_info(
        f"Attached to {daemon.owner_label} on port {daemon.port}"
        + (f"  ·  model {daemon.model}" if daemon.model else ""),
        dim=True,
    )

    def render_turn(text: str) -> int:
        reasoning_open = False
        assistant_open = False

        def on_reasoning(chunk: str) -> None:
            nonlocal reasoning_open
            if not reasoning_open:
                printer.begin_reasoning()
                reasoning_open = True
            printer.stream_reasoning_chunk(chunk)

        def on_content(chunk: str) -> None:
            nonlocal reasoning_open, assistant_open
            if reasoning_open:
                printer.end_reasoning()
                reasoning_open = False
            if not assistant_open:
                printer.begin_assistant()
                assistant_open = True
            printer.stream_chunk(chunk)

        try:
            result = session.run_turn(
                text,
                on_reasoning=on_reasoning,
                on_content=on_content,
            )
        except AttachChatError as exc:
            if reasoning_open:
                printer.end_reasoning()
            if assistant_open:
                printer.end_assistant()
            printer.print_error(str(exc))
            return 1
        except OSError as exc:
            if reasoning_open:
                printer.end_reasoning()
            if assistant_open:
                printer.end_assistant()
            printer.print_error(f"lost connection to the server: {exc}")
            return 1
        if reasoning_open:
            printer.end_reasoning()
        if assistant_open:
            printer.end_assistant()
        if result.cancelled:
            printer.print_info("(cancelled)", dim=True)
            return 0
        if not assistant_open and result.content:
            printer.begin_assistant()
            printer.stream_chunk(result.content)
            printer.end_assistant()
        if result.stats is not None:
            printer.print_stats(**_stats_line_fields(result.stats))
        return 0

    if prompt is not None:
        return render_turn(str(prompt))

    printer.print_info(
        "Chat is ready. Type /stats for the last turn's speed, /exit to leave.",
        dim=True,
    )
    exit_code = 0
    while True:
        try:
            text = input_fn("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            printer.print_info("bye", dim=True)
            return exit_code
        if not text:
            continue
        lowered = text.lower()
        if lowered in {"/exit", "exit", "/quit", "quit"}:
            printer.print_info("bye", dim=True)
            return exit_code
        if lowered in {"/stats", "stats"}:
            if session.last_stats is None:
                printer.print_info("No stats yet.", dim=True)
            else:
                printer.print_stats(**_stats_line_fields(session.last_stats))
            continue
        exit_code = max(exit_code, render_turn(text))
