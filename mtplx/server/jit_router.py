"""Just-in-time model loading for ``mtplx serve --jit``.

One MTPLX server process owns one model: its Metal buffers are wired, its
family patches are process-global, and a 20-70 GB pack cannot be released
reliably inside a live interpreter. So switching models means switching
processes. This module is a small front door that owns the public port,
reads the ``model`` field of each request, and keeps exactly one ordinary
``mtplx serve`` child running for the model that was asked for. A request
for a different model reserves the swap, drains the requests in flight,
stops the old child (whole process group, so the wrapper cannot orphan the
wired server), starts the new one through the same ``mtplx serve --model``
path a user would type, and replays the request against it.

Stdlib only (plus MLX-free MTPLX planning helpers): the router must run in
every install flavor and must never import MLX.
"""

from __future__ import annotations

import errno
import functools
import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.parse import parse_qs

# Bodies that carry a ``model`` the router must route on.
MODEL_ROUTED_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/responses",
        "/v1/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
    }
)
# Cadence of SSE comments while a streaming request waits for a model load,
# well under the 120 s client inactivity timeout and the 5 s the server itself
# uses before its first token.
KEEPALIVE_INTERVAL_S = 5.0
CHILD_READY_TIMEOUT_S = 900.0
# A model that is switched out has no open request left, so its longest clean
# exit is the 10 s it may take to write unsaved chats to the SSD. With the
# SIGKILL reap on top this stays under the shortest wait of `mtplx stop` for a
# router, so the router always reaps its worker process group before `mtplx stop`
# escalates to SIGKILL on the router.
CHILD_STOP_GRACE_S = 12.0
_CHILD_SIGKILL_WAIT_S = 2.0
_CATALOG_TTL_S = 10.0
# Idle unload stays opt-in / OFF by default so users never hit unexpected cold
# reloads after a short pause; explicit ``--jit-idle-unload SECONDS`` or
# ``MTPLX_JIT_IDLE_UNLOAD`` enables it (300 s preset when toggled on).
DEFAULT_IDLE_UNLOAD_S = 0.0
OPT_IN_IDLE_UNLOAD_S = 300.0
IDLE_UNLOAD_ENV = "MTPLX_JIT_IDLE_UNLOAD"
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
    }
)
# Headers owned by the router that must never be forwarded to the loopback child.
_STRIPPED_PROXY_HEADERS = frozenset({"host", "authorization", "x-api-key"})
# Environment variables that configure API-key auth on a child server; the
# supervisor proxy owns auth and runs its loopback child with ``--no-auth``.
_CHILD_SCRUBBED_ENV_KEYS = frozenset(
    {"MTPLX_API_KEY", "MTPLX_AUTH", "MTPLX_API_KEY_FILE"}
)
# serve flags the router owns and must not forward to a child. Every one
# takes a value except the ones in _JIT_VALUELESS_FLAGS.
_JIT_STRIPPED_VALUE_FLAGS = frozenset(
    {
        "--model",
        "--model-id",
        "--host",
        "--port",
        "--jit-models",
        "--jit-idle-unload",
        "--api-key",
        "--api-key-file",
    }
)
_JIT_VALUELESS_FLAGS = frozenset(
    # --open-browser is handled by run_jit_router; child servers bind internal
    # loopback ports and swap on demand, so they must not launch browser tabs.
    {"--jit", "--open-browser", "--dry-run", "--no-auth", "--trust-network"}
)
_JIT_ALL_ROUTER_FLAGS = _JIT_STRIPPED_VALUE_FLAGS | _JIT_VALUELESS_FLAGS
_GIB = 1024**3
_LOCALHOST_BINDS = frozenset({"", "127.0.0.1", "::1", "localhost"})


class JitError(Exception):
    """A request the router can answer without touching a child."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


@dataclass(frozen=True)
class JitModel:
    """One model the router can load, as a client names it."""

    model_id: str
    ref: str
    peak_memory_gib: float | None
    names: frozenset[str]
    weights_bytes: int | None = None


def _key(value: str) -> str:
    return value.strip().lower().replace("\\", "/").replace("--", "/")


def _model_weights_bytes(model_path: str | Path) -> int | None:
    """Wired ``*.safetensors`` bytes under ``model_path``, excluding SSD sidecars.

    Mirrors ``engine_session.model_weights_bytes`` without importing MLX.
    Follows symlinks (e.g. Hugging Face Hub snapshot trees) while deduplicating
    inodes and guarding against directory symlink cycles.
    """
    from mtplx.memory_plan import NGRAM_TABLE_FILENAME, expert_placement_for_pack

    try:
        root = Path(str(model_path)).expanduser()
        if not root.is_dir():
            return None
        total = 0
        seen_dirs: set[tuple[int, int]] = set()
        seen_files: set[tuple[int, int]] = set()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
            try:
                dir_stat = os.stat(dirpath)
                dir_key = (dir_stat.st_dev, dir_stat.st_ino)
            except OSError:
                dirnames.clear()
                continue
            if dir_key in seen_dirs:
                dirnames.clear()
                continue
            seen_dirs.add(dir_key)
            for filename in filenames:
                if not filename.endswith(".safetensors"):
                    continue
                if filename == NGRAM_TABLE_FILENAME:
                    continue
                try:
                    file_stat = os.stat(os.path.join(dirpath, filename))
                except OSError:
                    continue
                file_key = (file_stat.st_dev, file_stat.st_ino)
                if file_key in seen_files:
                    continue
                seen_files.add(file_key)
                total += int(file_stat.st_size)
        placement = expert_placement_for_pack(root, total)
        if placement is not None:
            total = placement.resident_bytes
        return total if total > 0 else None
    except Exception:
        return None


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError):
        return None


def _local_pack_uses_speculation(
    model_dir: Path,
    config: dict[str, Any],
    contract: dict[str, Any] | None,
    raw_argv: Iterable[str],
) -> bool:
    """Return True unless ``model_dir`` is positively confirmed AR-only.

    Conservative by design: any block drafter, MTP sidecar, MTP contract flag,
    embedded MTP key, or unindexed MTP-declaring config keeps the full 3 GiB
    ``RUNTIME_TRANSIENTS_BYTES`` reserve.
    """
    if _argv_flag_value(raw_argv, "--block-drafter"):
        return True
    if (model_dir / "drafter").is_dir():
        return True
    if isinstance(contract, dict) and (
        contract.get("mtp_enabled") is True
        or contract.get("has_mtp") is True
        or bool(contract.get("block_drafter"))
    ):
        return True
    try:
        from mtplx.artifacts import (
            _num_mtp_layers,
            expected_mtp_file,
            mtp_weights_present_on_disk,
        )

        if expected_mtp_file(model_dir, config).exists():
            return True
        if (model_dir / "model.safetensors.index.json").is_file():
            return bool(mtp_weights_present_on_disk(model_dir, config))
        return int(_num_mtp_layers(config) or 0) > 0
    except Exception:
        return True


def _parse_byte_size(raw: str | None) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if not text:
        return None
    suffixes = (("T", 1024**4), ("G", _GIB), ("M", 1024**2), ("K", 1024))
    scale = 1
    for suffix, factor in suffixes:
        if text.endswith(suffix + "IB"):
            text, scale = text[:-3], factor
            break
        if text.endswith(suffix + "B"):
            text, scale = text[:-2], factor
            break
        if text.endswith(suffix):
            text, scale = text[:-1], factor
            break
    try:
        value = int(float(text) * scale)
    except (ValueError, OverflowError):
        return None
    return value if value > 0 else None


@functools.lru_cache(maxsize=1)
def _serve_option_strings() -> frozenset[str]:
    """All ``--long`` option names registered on ``mtplx serve`` (no MLX import)."""
    try:
        from mtplx.cli import build_parser

        parser = build_parser()
        for action in parser._actions:
            choices = getattr(action, "choices", None)
            if isinstance(choices, dict) and "serve" in choices:
                serve_parser = choices["serve"]
                return frozenset(
                    opt
                    for act in serve_parser._actions
                    for opt in act.option_strings
                    if opt.startswith("--")
                )
    except Exception:
        pass
    return _JIT_ALL_ROUTER_FLAGS


def _canonicalize_serve_flag(
    flag: str, *, candidates: Iterable[str] | None = None
) -> str:
    """Resolve an unambiguous ``argparse`` prefix (e.g. ``--por`` -> ``--port``)."""
    if not flag.startswith("--") or flag == "--":
        return flag
    candidate_set = tuple(candidates) if candidates is not None else None
    if candidate_set is not None:
        if flag in candidate_set:
            return flag
        if not any(target.startswith(flag) for target in candidate_set):
            return flag
    known = _serve_option_strings()
    if flag in known:
        return flag
    matches = [opt for opt in known if opt.startswith(flag)]
    if len(matches) == 1:
        return matches[0]
    return flag


def _argv_flag_value(raw_argv: Iterable[str], flag: str) -> str | None:
    tokens = list(raw_argv)
    found: str | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token == "--":
            break
        head, sep, value = token.partition("=")
        canonical = _canonicalize_serve_flag(head, candidates=(flag,))
        if canonical == flag:
            if sep:
                found = value
            elif index < len(tokens):
                found = tokens[index]
                index += 1
    return found


def _argv_flag_values(raw_argv: Iterable[str], flag: str) -> list[str]:
    tokens = list(raw_argv)
    found: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token == "--":
            break
        head, sep, value = token.partition("=")
        canonical = _canonicalize_serve_flag(head, candidates=(flag,))
        if canonical == flag:
            if sep:
                found.append(value)
            elif index < len(tokens):
                found.append(tokens[index])
                index += 1
    return found


def _argv_has_flag(raw_argv: Iterable[str], flag: str) -> bool:
    for token in raw_argv:
        if token == "--":
            break
        if "=" in token:
            continue
        if _canonicalize_serve_flag(token, candidates=(flag,)) == flag:
            return True
    return False


def _allow_swap_enabled(raw_argv: Iterable[str]) -> bool:
    if _argv_has_flag(raw_argv, "--allow-swap"):
        return True
    raw = os.environ.get("MTPLX_ALLOW_SWAP", "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _local_model_supports_vision(model_ref: str | None) -> bool:
    """True when a cold local model folder carries a servable vision tower.

    Uses the same ``vision_spec_for_model_dir`` probe as ``mtplx/commands/public.py``
    so cold custom folders outside the official catalog advertise image input
    consistently before their child server starts.
    """
    if not model_ref:
        return False
    try:
        from mtplx.vision import vision_spec_for_model_dir

        candidate = Path(str(model_ref)).expanduser()
        if candidate.is_dir():
            return vision_spec_for_model_dir(str(candidate)) is not None
        from mtplx.hf_loader import resolve_model_path

        return vision_spec_for_model_dir(str(resolve_model_path(str(model_ref)))) is not None
    except Exception:
        return False


def discover_models(
    *,
    cache_dir: str | None = None,
    search_dirs: Iterable[str] | None = None,
    allow: Iterable[str] | None = None,
) -> list[JitModel]:
    """Complete local installs, optionally limited to an allowlist.

    Only models that are on disk are listed: advertising a model the daemon
    cannot load ends in a 400 or a download in the middle of a request.
    """

    from mtplx.default_models import public_model_id_for_ref
    from mtplx.model_catalog import (
        _is_complete_install,
        catalog_model_matching,
        scan_installed_models,
    )

    allow_list = [str(ref).strip() for ref in allow if str(ref).strip()] if allow else []
    allowed: set[str] | None = None
    if allow_list:
        allowed = set()
        for ref in allow_list:
            catalog = catalog_model_matching(ref)
            allowed.add(_key(ref))
            if catalog is not None:
                allowed.add(_key(catalog.hf_model_id))
                allowed.add(_key(catalog.id))
            expanded = Path(ref).expanduser()
            if expanded.exists():
                allowed.add(_key(str(expanded.resolve(strict=False))))

    models: list[JitModel] = []
    seen_paths: set[str] = set()
    for installed in scan_installed_models(cache_dir, search_dirs=search_dirs):
        catalog = installed.catalog
        model_id = catalog.hf_model_id if catalog else installed.name
        names = {
            _key(model_id),
            _key(installed.name),
            _key(installed.display_name),
            _key(str(installed.path)),
            _key(str(installed.path.resolve(strict=False))),
            _key(installed.path.name),
            _key(public_model_id_for_ref(installed.path)),
        }
        if catalog is not None:
            names.update(
                {
                    _key(catalog.id),
                    _key(catalog.display_name),
                    *(_key(alias) for alias in catalog.aliases),
                    _key(public_model_id_for_ref(catalog.hf_model_id)),
                }
            )
        if allowed is not None and not (names & allowed):
            continue
        identity = os.path.normcase(str(installed.path.resolve(strict=False)))
        seen_paths.add(identity)
        models.append(
            JitModel(
                model_id=model_id,
                ref=str(installed.path),
                peak_memory_gib=catalog.peak_memory_gib if catalog else None,
                names=frozenset(names),
                weights_bytes=_model_weights_bytes(installed.path),
            )
        )

    # Also admit explicit local model folders named in --jit-models even when
    # they live outside the configured cache/search directories.
    for ref in allow_list:
        candidate = Path(ref).expanduser()
        if not candidate.is_dir():
            continue
        resolved = candidate.resolve(strict=False)
        identity = os.path.normcase(str(resolved))
        if identity in seen_paths:
            continue
        if not _is_complete_install(resolved):
            continue
        catalog = catalog_model_matching(resolved)
        model_id = catalog.hf_model_id if catalog else resolved.name
        names = {
            _key(ref),
            _key(model_id),
            _key(str(candidate)),
            _key(str(resolved)),
            _key(resolved.name),
            _key(public_model_id_for_ref(resolved)),
        }
        if catalog is not None:
            names.update(
                {
                    _key(catalog.id),
                    _key(catalog.display_name),
                    *(_key(alias) for alias in catalog.aliases),
                    _key(public_model_id_for_ref(catalog.hf_model_id)),
                }
            )
        seen_paths.add(identity)
        models.append(
            JitModel(
                model_id=model_id,
                ref=str(resolved),
                peak_memory_gib=catalog.peak_memory_gib if catalog else None,
                names=frozenset(names),
                weights_bytes=_model_weights_bytes(resolved),
            )
        )
    return models


def child_serve_argv(
    raw_argv: Iterable[str], *, model_ref: str, port: int
) -> list[str]:
    """``mtplx serve`` for one model: the user's flags minus the router's."""

    passthrough: list[str] = []
    tokens = list(raw_argv)
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if token == "--":
            passthrough.extend(tokens[index - 1 :])
            break
        head, sep, _val = token.partition("=")
        canonical = _canonicalize_serve_flag(head, candidates=_JIT_ALL_ROUTER_FLAGS)
        if canonical in _JIT_STRIPPED_VALUE_FLAGS:
            if not sep:
                index += 1
            continue
        if not sep and canonical in _JIT_VALUELESS_FLAGS:
            continue
        passthrough.append(token)
    if passthrough and passthrough[0] == "serve":
        passthrough = passthrough[1:]
    return [
        sys.executable,
        "-P",
        "-m",
        "mtplx.cli",
        "serve",
        "--model",
        model_ref,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-auth",
        *passthrough,
    ]


def resolve_idle_unload_seconds(
    args: Any, env: Mapping[str, str] | None = None
) -> float:
    """Resolve effective JIT idle-unload timeout (default OFF / 0.0 s).

    Explicit ``--jit-idle-unload SECONDS`` takes precedence; otherwise
    ``MTPLX_JIT_IDLE_UNLOAD`` opts in (``1``/``on``/``true``/``yes`` selects
    the 300 s preset, or pass a positive number of seconds).
    """

    raw_cli = getattr(args, "jit_idle_unload", None)
    if raw_cli is not None:
        cli_val = float(raw_cli)
        if cli_val > 0.0:
            return cli_val
    cli_flags = getattr(args, "_cli_flags", None)
    if cli_flags is not None and "jit_idle_unload" in cli_flags:
        return DEFAULT_IDLE_UNLOAD_S
    source_env = os.environ if env is None else env
    raw_env = str(source_env.get(IDLE_UNLOAD_ENV, "") or "").strip().lower()
    if not raw_env or raw_env in {"0", "off", "false", "no"}:
        return DEFAULT_IDLE_UNLOAD_S
    if raw_env in {"1", "on", "true", "yes", "default"}:
        return OPT_IN_IDLE_UNLOAD_S
    try:
        parsed = float(raw_env)
    except ValueError:
        return DEFAULT_IDLE_UNLOAD_S
    return parsed if parsed > 0.0 else DEFAULT_IDLE_UNLOAD_S


def _same_model_ref(a: JitModel | None, b: JitModel | None) -> bool:
    """Compare models by ``ref`` so metadata rescans (e.g. disk size) do not trigger reloads."""

    return a is not None and b is not None and a.ref == b.ref


def child_serve_env(
    base_env: Mapping[str, str] | None = None,
    *,
    raw_argv: Iterable[str] | None = None,
    parent_pid: int | None = None,
) -> dict[str, str]:
    """Environment for the internal loopback child, with auth env vars scrubbed.

    When ``--memory-limit`` is explicitly set without ``--memory-budget``,
    strip ``MTPLX_MEMORY_BUDGET`` so the child's memory planner enforces the
    exact same usable budget as the router's fit check.

    Also points both parent-PID watchdogs (``MTPLX_APP_PARENT_PID`` and
    ``MTPLX_AIME_PARENT_PID``) at the router process so a child running in its
    own session exits promptly if the router crashes or receives SIGKILL.
    """

    env = dict(os.environ if base_env is None else base_env)
    for key in _CHILD_SCRUBBED_ENV_KEYS:
        env.pop(key, None)
    if raw_argv is not None:
        cli_limit = _argv_flag_value(raw_argv, "--memory-limit")
        cli_budget = _argv_flag_value(raw_argv, "--memory-budget")
        if (
            cli_limit is not None
            and str(cli_limit).strip()
            and not (cli_budget is not None and str(cli_budget).strip())
        ):
            env.pop("MTPLX_MEMORY_BUDGET", None)
    router_pid = str(os.getpid() if parent_pid is None else int(parent_pid))
    env["MTPLX_APP_PARENT_PID"] = router_pid
    env["MTPLX_AIME_PARENT_PID"] = router_pid
    return env


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _total_ram_gib() -> float | None:
    try:
        from mtplx.memory_plan import detect_total_ram_bytes

        total = detect_total_ram_bytes()
    except Exception:
        return None
    return float(total) / float(_GIB) if total else None


def _default_read_system_memory() -> Any:
    try:
        from mtplx.system_memory import read_system_memory

        return read_system_memory()
    except Exception:
        return None


class ModelSupervisor:
    """Keeps at most one ``mtplx serve`` child, swapping it on demand."""

    def __init__(
        self,
        *,
        raw_argv: list[str],
        discover: Callable[[], list[JitModel]],
        default_ref: str | None = None,
        spawn: Callable[[list[str]], subprocess.Popen[Any]] | None = None,
        ready_timeout_s: float = CHILD_READY_TIMEOUT_S,
        stop_grace_s: float = CHILD_STOP_GRACE_S,
        ram_gib: float | None = None,
        read_memory: Callable[[], Any] | None = None,
        idle_unload_s: float = 0.0,
        cache_dir: str | None = None,
        search_dirs: Iterable[str] | None = None,
    ) -> None:
        self._raw_argv = raw_argv
        self._discover = discover
        self._default_ref = default_ref
        self._cache_dir = cache_dir
        self._search_dirs = tuple(search_dirs) if search_dirs is not None else ()
        self._spawn = spawn or self._spawn_child
        self._ready_timeout_s = ready_timeout_s
        self._stop_grace_s = stop_grace_s
        self._ram_gib = ram_gib if ram_gib is not None else _total_ram_gib()
        # Only consult live host kernel memory by default when running against
        # the real machine's RAM; tests that simulate a machine with ``ram_gib``
        # stay deterministic unless they explicitly pass ``read_memory``.
        self._read_memory = (
            read_memory
            if read_memory is not None
            else (_default_read_system_memory if ram_gib is None else None)
        )
        self._cond = threading.Condition()
        self._spawn_lock = threading.Lock()
        self._catalog: list[JitModel] = []
        self._catalog_at = 0.0
        self._current: JitModel | None = None
        self._proc: subprocess.Popen[Any] | None = None
        self._loading_proc: subprocess.Popen[Any] | None = None
        self._loading_model: JitModel | None = None
        self._port: int | None = None
        self._leases = 0
        # Reserved BEFORE awaiting ``_leases == 0`` so continuous traffic to
        # the outgoing model queues behind the pending swap instead of
        # starving it.
        self._swapping_to: str | None = None
        self._shutting_down = False
        self._idle_unload_s = max(0.0, float(idle_unload_s))
        self._last_active = time.monotonic()
        self._reaper_stop = threading.Event()
        if self._idle_unload_s > 0:
            threading.Thread(
                target=self._reap_idle, name="mtplx-jit-reaper", daemon=True
            ).start()

    # -- model resolution -------------------------------------------------

    def models(self, *, refresh: bool = False) -> list[JitModel]:
        with self._cond:
            if refresh or time.monotonic() - self._catalog_at > _CATALOG_TTL_S:
                self._catalog = self._discover()
                self._catalog_at = time.monotonic()
            return list(self._catalog)

    def resolve(self, requested: str | None) -> JitModel:
        wanted = (requested or "").strip()
        if not wanted:
            loaded = self.current
            wanted = loaded.model_id if loaded else (self._default_ref or "")
        if not wanted:
            raise JitError(
                400,
                "model_required",
                "this server loads models on demand, so the request must name one "
                "in its 'model' field; see GET /v1/models",
            )
        key = _key(wanted)
        for refresh in (False, True):
            for model in self.models(refresh=refresh):
                if key in model.names:
                    return model
        available = ", ".join(model.model_id for model in self.models()) or "none"
        raise JitError(
            404,
            "model_not_found",
            f"model {wanted!r} is not installed; installed models: {available}. "
            "Install one with: mtplx pull <repo>",
        )

    # -- state ------------------------------------------------------------

    @property
    def current(self) -> JitModel | None:
        with self._cond:
            return self._current if self._alive() else None

    @property
    def port(self) -> int | None:
        with self._cond:
            return self._port if self._alive() else None

    def snapshot(self) -> tuple[JitModel | None, int | None]:
        with self._cond:
            if self._alive():
                return self._current, self._port
            return None, None

    def _alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _loading_alive(self) -> bool:
        return self._loading_proc is not None and self._loading_proc.poll() is None

    def loading_snapshot(self) -> tuple[bool, str | None]:
        """Whether a child worker is currently starting/loading, and its model id."""
        with self._cond:
            if self._loading_alive():
                model_id = (
                    self._loading_model.model_id
                    if self._loading_model is not None
                    else (
                        self._swapping_to
                        if self._swapping_to
                        and not self._swapping_to.startswith("<")
                        else None
                    )
                )
                return True, model_id
            if (
                self._swapping_to is not None
                and not self._swapping_to.startswith("<")
            ):
                return True, self._swapping_to
            return False, None

    # -- leases -----------------------------------------------------------

    def acquire_current(self) -> int:
        """Lease whichever model is currently loaded without triggering a load."""

        with self._cond:
            if self._shutting_down:
                raise JitError(503, "server_shutting_down", "router is shutting down")
            if self._alive() and self._swapping_to is None and self._port is not None:
                self._leases += 1
                return self._port
            if self._swapping_to is not None:
                raise JitError(
                    503,
                    "model_swapping",
                    "a model swap is in progress; retry once the model is ready",
                )
            raise JitError(
                503,
                "no_model_loaded",
                "no model is loaded yet; send a request that names one",
            )

    def acquire(
        self,
        model: JitModel,
        *,
        tick: Callable[[], None] | None = None,
        on_wait: Callable[[], None] | None = None,
    ) -> int:
        """Load ``model`` if needed and lease it; returns the child's port.

        ``on_wait`` runs at most once, only when a load, swap, or drain wait
        is actually needed (never on a warm hit or an immediate fit refusal).
        ``tick`` runs about every KEEPALIVE_INTERVAL_S while this waits, so a
        streaming caller can keep its connection warm.
        """

        # Fast-path warm hit: zero waiting, zero early SSE header commit.
        with self._cond:
            if self._shutting_down:
                raise JitError(503, "server_shutting_down", "router is shutting down")
            if (
                self._alive()
                and _same_model_ref(self._current, model)
                and self._swapping_to is None
            ):
                self._leases += 1
                assert self._port is not None
                return self._port

        # Refuse an oversized model before reserving a swap slot, pausing
        # active traffic, or committing SSE 200 headers.
        self._check_fits(model)

        reserved = False
        notified_wait = False
        next_tick = time.monotonic() + KEEPALIVE_INTERVAL_S

        def _notify_wait_unlocked() -> None:
            nonlocal notified_wait, next_tick
            if on_wait is not None and not notified_wait:
                notified_wait = True
                next_tick = time.monotonic() + KEEPALIVE_INTERVAL_S
                self._cond.release()
                try:
                    on_wait()
                finally:
                    self._cond.acquire()

        try:
            with self._cond:
                while True:
                    if self._shutting_down:
                        raise JitError(
                            503, "server_shutting_down", "router is shutting down"
                        )
                    if (
                        not reserved
                        and self._alive()
                        and _same_model_ref(self._current, model)
                        and self._swapping_to is None
                    ):
                        self._leases += 1
                        assert self._port is not None
                        return self._port
                    # Reserve the swap BEFORE waiting for ``_leases == 0`` so
                    # new requests targeting the outgoing model queue behind
                    # this swap rather than starving it.
                    if not reserved and self._swapping_to is None:
                        self._swapping_to = model.model_id
                        reserved = True
                    # Commit SSE headers only now that a load or wait is real.
                    _notify_wait_unlocked()
                    if self._shutting_down:
                        raise JitError(
                            503, "server_shutting_down", "router is shutting down"
                        )
                    if reserved and self._leases == 0:
                        break
                    self._cond.wait(timeout=max(0.05, next_tick - time.monotonic()))
                    if tick is not None and time.monotonic() >= next_tick:
                        next_tick = time.monotonic() + KEEPALIVE_INTERVAL_S
                        self._cond.release()
                        try:
                            tick()
                        finally:
                            self._cond.acquire()
            self._swap_to(model, tick)
            with self._cond:
                if self._shutting_down:
                    raise JitError(
                        503, "server_shutting_down", "router is shutting down"
                    )
                self._swapping_to = None
                reserved = False
                self._leases += 1
                self._cond.notify_all()
                assert self._port is not None
                return self._port
        except BaseException:
            if reserved:
                with self._cond:
                    if self._swapping_to == model.model_id:
                        self._swapping_to = None
                    self._cond.notify_all()
            raise

    def release(self) -> None:
        with self._cond:
            self._leases = max(0, self._leases - 1)
            self._last_active = time.monotonic()
            self._cond.notify_all()

    # -- swap -------------------------------------------------------------

    def _swap_to(self, model: JitModel, tick: Callable[[], None] | None) -> None:
        self._check_fits(model)
        with self._cond:
            if self._shutting_down:
                raise JitError(503, "server_shutting_down", "router is shutting down")
        self._stop_child(raise_on_failure=True)
        with self._cond:
            if self._shutting_down:
                raise JitError(503, "server_shutting_down", "router is shutting down")
        port = _free_port()
        argv = child_serve_argv(self._raw_argv, model_ref=model.ref, port=port)
        print(f"[mtplx-jit] loading {model.model_id}", file=sys.stderr, flush=True)
        with self._spawn_lock:
            with self._cond:
                if self._shutting_down:
                    raise JitError(
                        503, "server_shutting_down", "router is shutting down"
                    )
            proc = self._spawn(argv)
            with self._cond:
                self._loading_proc = proc
                self._loading_model = model
        try:
            self._wait_ready(proc, port, tick)
        except BaseException:
            # Never clear _loading_proc before confirming termination: if a
            # timed-out or failed child refuses to exit, retain its handle so a
            # subsequent acquire() cannot spawn a second model (Law 5).
            exited = self._terminate(proc)
            if exited:
                with self._cond:
                    if self._loading_proc is proc:
                        self._loading_proc = None
                        self._loading_model = None
            raise
        with self._cond:
            if self._shutting_down:
                aborted = True
            else:
                if self._loading_proc is proc:
                    self._loading_proc = None
                    self._loading_model = None
                self._proc, self._port, self._current = proc, port, model
                self._last_active = time.monotonic()
                aborted = False
        if aborted:
            exited = self._terminate(proc)
            if exited:
                with self._cond:
                    if self._loading_proc is proc:
                        self._loading_proc = None
                        self._loading_model = None
            raise JitError(503, "server_shutting_down", "router is shutting down")
        print(f"[mtplx-jit] {model.model_id} ready", file=sys.stderr, flush=True)

    def _memory_overrides(
        self, total_ram_bytes: int
    ) -> tuple[int | None, int | None, bool]:
        """Resolve ``--memory-limit`` (and ``--memory-budget`` fallback) with env counterparts."""
        from mtplx.memory_plan import max_engine_bytes

        cli_limit_raw = _argv_flag_value(self._raw_argv, "--memory-limit")
        if cli_limit_raw is not None and not str(cli_limit_raw).strip():
            cli_limit_raw = None
        cli_budget_raw = _argv_flag_value(self._raw_argv, "--memory-budget")
        if cli_budget_raw is not None and not str(cli_budget_raw).strip():
            cli_budget_raw = None

        budget_raw = cli_budget_raw or (
            None if cli_limit_raw is not None else os.environ.get("MTPLX_MEMORY_BUDGET")
        )
        budget_bytes = _parse_byte_size(budget_raw)
        planning_ram = (
            min(total_ram_bytes, budget_bytes)
            if budget_bytes is not None
            else total_ram_bytes
        )

        limit_raw = cli_limit_raw or os.environ.get("MTPLX_MEMORY_LIMIT_BYTES")
        limit_override: int | None = None
        limit_explicit = False
        if limit_raw is not None and str(limit_raw).strip():
            token = str(limit_raw).strip().lower()
            if token in {"max", "all"}:
                limit_override = max_engine_bytes(planning_ram)
                limit_explicit = True
            else:
                parsed = _parse_byte_size(limit_raw)
                if parsed is not None:
                    limit_override = parsed
                    limit_explicit = True
        return budget_bytes, limit_override, limit_explicit

    def _retrieval_registry(self) -> Any | None:
        """Build a metadata-only RetrievalRegistry matching ``openai.py``."""
        from types import SimpleNamespace
        from mtplx.retrieval import registry_from_args

        embedding_models = _argv_flag_values(self._raw_argv, "--embedding-model")
        reranker_models = _argv_flag_values(self._raw_argv, "--reranker-model")
        if not embedding_models and not reranker_models:
            return None
        cache_dir = _argv_flag_value(self._raw_argv, "--cache-dir") or self._cache_dir
        search_dirs = list(_argv_flag_values(self._raw_argv, "--model-search-dir"))
        if not search_dirs and self._search_dirs:
            search_dirs = list(self._search_dirs)
        max_tokens_raw = _argv_flag_value(self._raw_argv, "--retrieval-max-tokens")
        max_tokens = 0
        if max_tokens_raw is not None:
            try:
                parsed_tokens = int(str(max_tokens_raw).strip())
                if parsed_tokens > 0:
                    max_tokens = parsed_tokens
            except ValueError:
                pass
        idle_raw = _argv_flag_value(self._raw_argv, "--retrieval-idle-timeout")
        idle_timeout = 0.0
        if idle_raw is not None:
            try:
                idle_timeout = max(0.0, float(str(idle_raw).strip()))
            except ValueError:
                pass
        ns = SimpleNamespace(
            embedding_model=embedding_models,
            reranker_model=reranker_models,
            retrieval_max_tokens=max_tokens,
            retrieval_idle_timeout=idle_timeout,
            retrieval_trust_remote_code=_argv_has_flag(
                self._raw_argv, "--retrieval-trust-remote-code"
            ),
            cache_dir=cache_dir,
            model_search_dirs=search_dirs,
        )
        return registry_from_args(ns)

    def retrieval_models(self, role: str) -> list[dict[str, Any]]:
        """Resolvable configured embedding or reranker models from CLI flags.

        Used by ``GET /v1/models?capability=embedding|rerank`` before a chat
        child has loaded so clients see the exact same schema and resolvability
        filtering as ``openai.py`` without hitting ``503 no_model_loaded``.
        """
        registry = self._retrieval_registry()
        if registry is None:
            return []
        now = int(time.time())
        entries: list[dict[str, Any]] = []
        for descriptor in registry.descriptors():
            if descriptor["role"] != role:
                continue
            if not descriptor.get("resolved", True):
                continue
            entries.append(
                {
                    "id": descriptor["id"],
                    "object": "model",
                    "created": now,
                    "owned_by": "mtplx",
                    "capability": descriptor["role"],
                    "root": descriptor["model_ref"],
                    "max_model_len": descriptor["max_tokens"],
                }
            )
        return entries

    def _model_footprint_bytes(self, model: JitModel | None) -> int:
        if model is None:
            return 0
        weights = (
            model.weights_bytes
            if model.weights_bytes is not None
            else _model_weights_bytes(model.ref)
        )
        if weights is not None and weights > 0:
            return int(weights)
        if model.peak_memory_gib is not None and model.peak_memory_gib > 0:
            return int(model.peak_memory_gib * _GIB)
        return 0

    def _check_fits(self, model: JitModel) -> None:
        """Check ``model`` against usable engine budget and live headroom.

        Runs before stopping the loaded child so a refused swap always leaves
        the working model serving. Reuses ``mtplx.memory_plan`` and
        ``mtplx.system_memory`` rather than comparing against raw physical RAM,
        and measures on-disk weights so non-catalog local models and cached HF
        repos are sized accurately without false rejections.
        """
        from mtplx.memory_plan import (
            CONTEXT_FLOOR_TOKENS,
            DEFAULT_DENSE_KV_BYTES_PER_TOKEN,
            RUNTIME_TRANSIENTS_BYTES,
            ar_only_runtime_transients_bytes,
            dense_kv_bytes_per_token_from_config,
            measured_on_tight_machine,
            measured_runtime_transients_bytes,
            plan_memory,
            qsa_aux_bytes_per_token_from_config,
            usable_engine_bytes,
        )
        from mtplx.system_memory import system_memory_floors

        if self._ram_gib is None or self._ram_gib <= 0:
            return
        if _allow_swap_enabled(self._raw_argv):
            return
        total_ram_bytes = int(self._ram_gib * _GIB)
        budget_bytes, limit_override, limit_explicit = self._memory_overrides(
            total_ram_bytes
        )
        weights_bytes = (
            model.weights_bytes
            if model.weights_bytes is not None
            else _model_weights_bytes(model.ref)
        )

        needed_bytes: int | None = None
        if weights_bytes is not None and weights_bytes > 0:
            model_dir = Path(model.ref).expanduser()
            config = _read_json_dict(model_dir / "config.json")
            contract = _read_json_dict(model_dir / "mtplx_runtime.json")
            kv_bpt = (
                dense_kv_bytes_per_token_from_config(config)
                or DEFAULT_DENSE_KV_BYTES_PER_TOKEN
            )
            aux_bpt = qsa_aux_bytes_per_token_from_config(config)
            tight_measured = measured_on_tight_machine(contract, weights_bytes)
            tight_transients: int | None = None
            runtime_transients: int | None = None
            resident_floor_bytes: int | None = None
            if isinstance(config, dict):
                text_cfg = (
                    config.get("text_config")
                    if isinstance(config.get("text_config"), dict)
                    else config
                )
                model_type = str(config.get("model_type") or "").strip().lower()
                if model_type == "inkling2_loop":
                    tight_measured = True
                    tight_transients = 1 * _GIB
                elif model_type == "laguna" or (
                    isinstance(text_cfg.get("indexer_n_heads"), int)
                    and int(text_cfg["indexer_n_heads"]) > 0
                ):
                    resident_floor_bytes = weights_bytes + RUNTIME_TRANSIENTS_BYTES
                elif aux_bpt == 0 and model_dir.is_dir():
                    ar_transients = ar_only_runtime_transients_bytes(config)
                    if ar_transients is not None and not _local_pack_uses_speculation(
                        model_dir, config, contract, self._raw_argv
                    ):
                        runtime_transients = ar_transients
            if runtime_transients is None:
                runtime_transients = measured_runtime_transients_bytes(
                    config, total_ram_bytes, budget_bytes
                )
            plan = plan_memory(
                total_ram_bytes=total_ram_bytes,
                model_weights_bytes=weights_bytes,
                kv_bytes_per_token=kv_bpt,
                aux_bytes_per_token=aux_bpt,
                memory_budget_bytes=budget_bytes,
                usable_bytes_override=limit_override,
                usable_bytes_explicit=limit_explicit,
                resident_floor_bytes=resident_floor_bytes,
                runtime_transients_bytes=runtime_transients,
                tight_machine_measured=tight_measured,
                tight_runtime_transients_bytes=tight_transients,
            )
            if plan.available and not plan.model_fits:
                min_needed_bytes = (
                    weights_bytes
                    + plan.fixed_cache_bytes
                    + plan.runtime_transients_bytes
                    + plan.bank_floor_bytes
                    + (plan.kv_bytes_per_token_effective + plan.aux_bytes_per_token)
                    * CONTEXT_FLOOR_TOKENS
                )
                raise JitError(
                    503,
                    "model_does_not_fit",
                    f"{model.model_id} needs about {min_needed_bytes / _GIB:.1f} GiB "
                    f"(weights {weights_bytes / _GIB:.1f} GiB) and the usable engine "
                    f"memory budget is {plan.usable_bytes / _GIB:.1f} GiB "
                    f"(of {self._ram_gib:.0f} GiB RAM)",
                )
            needed_bytes = (
                weights_bytes
                + plan.runtime_transients_bytes
                + (plan.kv_bytes_per_token_effective + plan.aux_bytes_per_token)
                * CONTEXT_FLOOR_TOKENS
            )
        elif model.peak_memory_gib is not None:
            planning_ram = (
                min(total_ram_bytes, budget_bytes)
                if budget_bytes is not None
                else total_ram_bytes
            )
            usable_bytes = (
                min(limit_override, planning_ram)
                if (limit_explicit and limit_override is not None)
                else usable_engine_bytes(planning_ram)
            )
            usable_gib = usable_bytes / float(_GIB)
            if model.peak_memory_gib > usable_gib:
                raise JitError(
                    503,
                    "model_does_not_fit",
                    f"{model.model_id} needs about {model.peak_memory_gib:.1f} GiB "
                    f"and the usable engine memory budget is {usable_gib:.1f} GiB "
                    f"(of {self._ram_gib:.0f} GiB RAM)",
                )
            needed_bytes = int(model.peak_memory_gib * _GIB)
        else:
            # Non-catalog model with neither measurable safetensors on disk
            # nor a catalog peak estimate: degrade gracefully rather than
            # issuing a false refusal.
            return

        # Live headroom check: account for memory other desktop apps hold right
        # now while crediting what stopping the outgoing child will release.
        if self._read_memory is not None and needed_bytes is not None:
            try:
                reading = self._read_memory()
            except Exception:
                reading = None
            if reading is not None and getattr(reading, "total_bytes", 0) > 0:
                current_loaded = self.current
                reclaimable = (
                    self._model_footprint_bytes(current_loaded)
                    if current_loaded is not None
                    else 0
                )
                reading_total = int(reading.total_bytes)
                projected_available = min(
                    reading_total,
                    int(reading.available_bytes) + reclaimable,
                )
                projected_wired = (
                    max(0, int(getattr(reading, "wired_bytes", 0) or 0) - reclaimable)
                    + needed_bytes
                )
                _shed_floor, abort_floor = system_memory_floors(
                    reading_total, projected_wired
                )
                headroom_bytes = max(0, projected_available - abort_floor)
                if needed_bytes > headroom_bytes:
                    raise JitError(
                        503,
                        "model_does_not_fit",
                        f"{model.model_id} needs about {needed_bytes / _GIB:.1f} GiB "
                        f"but only {headroom_bytes / _GIB:.1f} GiB of available memory "
                        "headroom remains on this Mac",
                    )

    @staticmethod
    def _spawn_child(argv: list[str]) -> subprocess.Popen[Any]:
        # Own session: the `mtplx serve` wrapper and the server module it
        # spawns die together on killpg. Killing the wrapper alone leaves the
        # module holding the whole model wired.
        return subprocess.Popen(
            argv,
            env=child_serve_env(raw_argv=argv),
            start_new_session=True,
        )

    def _wait_ready(
        self,
        proc: subprocess.Popen[Any],
        port: int,
        tick: Callable[[], None] | None,
    ) -> None:
        deadline = time.monotonic() + self._ready_timeout_s
        next_tick = time.monotonic() + KEEPALIVE_INTERVAL_S
        while True:
            if self._shutting_down or self._reaper_stop.is_set():
                raise JitError(503, "server_shutting_down", "router is shutting down")
            code = proc.poll()
            if code is not None:
                raise JitError(
                    502,
                    "model_failed_to_load",
                    f"the model server exited with status {code} while loading; "
                    "its output is in the router's terminal",
                )
            if _child_healthy(port):
                return
            if time.monotonic() > deadline:
                raise JitError(
                    504,
                    "model_load_timeout",
                    f"the model did not become ready within {self._ready_timeout_s:.0f}s",
                )
            if tick is not None and time.monotonic() >= next_tick:
                tick()
                next_tick = time.monotonic() + KEEPALIVE_INTERVAL_S
            self._reaper_stop.wait(0.5)

    def _reap_idle(self) -> None:
        interval = min(5.0, max(0.05, self._idle_unload_s / 4))
        while not self._reaper_stop.wait(interval):
            with self._cond:
                if (
                    self._shutting_down
                    or not self._alive()
                    or self._leases
                    or self._swapping_to is not None
                    or time.monotonic() - self._last_active < self._idle_unload_s
                ):
                    continue
                # Claim the swap slot so a request arriving mid-stop waits
                # for the unload, then loads the model afresh.
                self._swapping_to = "<idle-unload>"
                name = self._current.model_id if self._current else "model"
            print(
                f"[mtplx-jit] unloading {name} after {self._idle_unload_s:.0f}s idle",
                file=sys.stderr,
                flush=True,
            )
            try:
                self._stop_child()
            finally:
                with self._cond:
                    if self._swapping_to == "<idle-unload>":
                        self._swapping_to = None
                    self._cond.notify_all()

    def _stop_child(self, *, raise_on_failure: bool = False) -> bool:
        with self._cond:
            proc = self._proc
            loading_proc = self._loading_proc
        handles: list[tuple[str, subprocess.Popen[Any]]] = []
        if proc is not None:
            handles.append(("proc", proc))
        if loading_proc is not None and loading_proc is not proc:
            handles.append(("loading", loading_proc))
        if not handles:
            return True
        all_exited = True
        for kind, handle in handles:
            exited = self._terminate(handle)
            if exited:
                with self._cond:
                    if kind == "proc" and self._proc is handle:
                        self._proc = None
                        self._port = None
                        self._current = None
                    elif kind == "loading" and self._loading_proc is handle:
                        self._loading_proc = None
                        self._loading_model = None
            else:
                all_exited = False
        if all_exited:
            return True
        if raise_on_failure:
            raise JitError(
                503,
                "model_stop_timeout",
                "previous model server did not exit; refusing to load a second model",
            )
        return False

    def _terminate(self, proc: subprocess.Popen[Any]) -> bool:
        if proc.poll() is not None:
            return True
        self._signal_group(proc, signal.SIGTERM)
        try:
            proc.wait(timeout=self._stop_grace_s)
            return True
        except subprocess.TimeoutExpired:
            self._signal_group(proc, signal.SIGKILL)
            try:
                proc.wait(timeout=_CHILD_SIGKILL_WAIT_S)
                return True
            except subprocess.TimeoutExpired:
                return proc.poll() is not None

    @staticmethod
    def _signal_group(proc: subprocess.Popen[Any], sig: int) -> None:
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, PermissionError, OSError):
            pgid = None
        if pgid is not None and pgid == proc.pid and pgid != os.getpgrp():
            try:
                os.killpg(pgid, sig)
                return
            except (ProcessLookupError, PermissionError, OSError):
                pass
        try:
            proc.send_signal(sig)
        except (ProcessLookupError, OSError):
            pass

    def shutdown(self) -> None:
        self._reaper_stop.set()
        with self._cond:
            self._shutting_down = True
            self._cond.notify_all()
        with self._spawn_lock:
            with self._cond:
                procs: list[subprocess.Popen[Any]] = []
                if self._proc is not None:
                    procs.append(self._proc)
                if self._loading_proc is not None and self._loading_proc not in procs:
                    procs.append(self._loading_proc)
                self._cond.notify_all()
        for proc in procs:
            exited = self._terminate(proc)
            if exited:
                with self._cond:
                    if self._proc is proc:
                        self._proc = None
                        self._port = None
                        self._current = None
                    if self._loading_proc is proc:
                        self._loading_proc = None
                        self._loading_model = None


def _child_healthy(port: int) -> bool:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
        try:
            conn.request("GET", "/health")
            return conn.getresponse().status == 200
        finally:
            conn.close()
    except OSError:
        return False


def _error_body(status: int, code: str, message: str) -> bytes:
    return json.dumps(
        {"error": {"message": message, "type": code, "code": code}}
    ).encode("utf-8")


def _responses_error_sse(
    code: str, message: str, *, model_id: str | None = None
) -> str:
    """Valid Responses SSE error + terminal ``response.failed`` events."""
    error_payload = {
        "type": "error",
        "sequence_number": 1,
        "code": code,
        "message": message,
        "param": None,
    }
    failed_payload = {
        "type": "response.failed",
        "sequence_number": 2,
        "response": {
            "id": "resp_" + uuid.uuid4().hex,
            "object": "response",
            "created_at": int(time.time()),
            "status": "failed",
            "error": {"code": code, "message": message},
            "incomplete_details": None,
            "model": model_id,
            "output": [],
        },
    }
    return (
        f"event: error\ndata: {json.dumps(error_payload)}\n\n"
        f"event: response.failed\ndata: {json.dumps(failed_payload)}\n\n"
    )


def make_handler(
    supervisor: ModelSupervisor, *, api_key: str | None
) -> type[BaseHTTPRequestHandler]:
    expected_key_bytes = api_key.encode("utf-8") if api_key else None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "mtplx-jit"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        # -- plumbing -----------------------------------------------------

        def _authorized(self) -> bool:
            if expected_key_bytes is None:
                return True
            bearer = self.headers.get("Authorization", "")
            scheme, _, token = bearer.partition(" ")
            supplied = token if scheme.lower() == "bearer" and token else None
            if not supplied:
                supplied = self.headers.get("x-api-key") or None
            if not supplied:
                return False
            return secrets.compare_digest(supplied.encode("utf-8"), expected_key_bytes)

        def _send_json(
            self,
            status: int,
            payload: Any,
            *,
            headers: Mapping[str, str] | None = None,
        ) -> None:
            body = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if status in (401, 403):
                self.send_header("X-MTPLX-Server", "1")
                if status == 401 and (
                    not headers
                    or not any(k.lower() == "www-authenticate" for k in headers)
                ):
                    self.send_header("WWW-Authenticate", 'Bearer realm="mtplx"')
            if headers:
                for key, value in headers.items():
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_error(self, error: JitError) -> None:
            self._send_json(
                error.status, _error_body(error.status, error.code, error.message)
            )

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length else b""

        # -- routes -------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802
            self._dispatch(b"")

        def do_DELETE(self) -> None:  # noqa: N802
            self._dispatch(b"")

        def do_POST(self) -> None:  # noqa: N802
            self._dispatch(self._read_body())

        def _dispatch(self, body: bytes) -> None:
            path = self.path.split("?", 1)[0]
            # /health stays open like the server's own, so supervisors and
            # `mtplx` can probe the daemon without a key.
            if path != "/health" and not self._authorized():
                self._send_json(
                    401, _error_body(401, "invalid_api_key", "invalid API key")
                )
                return
            try:
                if self.command == "GET" and path == "/v1/models":
                    self._models()
                elif self.command == "GET" and path == "/health":
                    self._health()
                elif self.command == "POST" and path in MODEL_ROUTED_PATHS:
                    self._routed(path, body)
                else:
                    self._passthrough_current(body)
            except JitError as error:
                self._send_error(error)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def _models(self) -> None:
            from mtplx.server.codex_models import (
                build_codex_model_info,
                is_codex_models_request,
                resolve_model_catalog_and_display,
            )

            query = self.path.partition("?")[2]
            qs = parse_qs(query, keep_blank_values=True)
            raw_capability = qs["capability"][-1] if "capability" in qs else None
            client_version = (
                qs["client_version"][-1] if "client_version" in qs else None
            )
            codex_request = is_codex_models_request(
                client_header=self.headers.get("x-mtplx-client"),
                client_version=client_version,
            )
            capability = (
                raw_capability.strip().lower() if raw_capability is not None else None
            )
            if capability is not None and capability not in {
                "chat",
                "embedding",
                "rerank",
            }:
                raise JitError(
                    400,
                    "invalid_capability",
                    f"unknown capability {raw_capability!r}; "
                    "expected 'chat', 'embedding', or 'rerank'",
                )
            if capability in {"embedding", "rerank"}:
                _, port = supervisor.snapshot()
                if port is not None:
                    try:
                        self._passthrough_current(b"")
                        return
                    except JitError as err:
                        if err.code not in {"no_model_loaded", "model_swapping"}:
                            raise
                retrieval_payload: dict[str, Any] = {
                    "object": "list",
                    "data": supervisor.retrieval_models(capability),
                }
                if codex_request:
                    retrieval_payload["models"] = []
                self._send_json(200, retrieval_payload)
                return
            loaded, port = supervisor.snapshot()
            child_entry: dict[str, Any] = {}
            child_codex_entry: dict[str, Any] = {}
            if port is not None:
                child_entry = _child_chat_entry(port)
                if codex_request:
                    child_codex_entry = _child_codex_model_entry(port)
            now = int(time.time())
            data = []
            installed_models = supervisor.models(refresh=True)
            has_loaded_in_list = any(
                _same_model_ref(loaded, model) for model in installed_models
            )
            default_assigned = False
            resolved_meta: dict[str, tuple[str, str, bool]] = {}
            for model in installed_models:
                is_loaded = _same_model_ref(loaded, model)
                ref_path = Path(str(model.ref)).expanduser()
                display_name, description, catalog_vision = (
                    resolve_model_catalog_and_display(
                        model_id=model.model_id,
                        model_path=ref_path if ref_path.is_dir() else None,
                        model_ref=model.ref,
                    )
                )
                if is_loaded and child_entry.get("display_name"):
                    display_name = str(child_entry["display_name"])
                if is_loaded and "supports_vision" in child_entry:
                    supports_vision = bool(child_entry["supports_vision"])
                elif catalog_vision is not None:
                    supports_vision = bool(catalog_vision)
                else:
                    supports_vision = _local_model_supports_vision(model.ref)
                resolved_meta[model.model_id] = (
                    display_name,
                    description,
                    supports_vision,
                )
                is_default = is_loaded or (
                    not has_loaded_in_list and not default_assigned
                )
                if is_default:
                    default_assigned = True
                entry: dict[str, Any] = {
                    "id": model.model_id,
                    "object": "model",
                    "created": now,
                    "owned_by": "mtplx",
                    "capability": "chat",
                    "display_name": display_name,
                    "anthropic_family_tier": "opus",
                    "is_family_default": is_default,
                    "loaded": is_loaded,
                    "supports_vision": supports_vision,
                    "modalities": ["text", "image"] if supports_vision else ["text"],
                }
                if is_loaded:
                    for field in (
                        "supports_vision",
                        "modalities",
                        "context_length",
                        "max_context_length",
                        "max_model_len",
                        "max_input_tokens",
                    ):
                        if field in child_entry:
                            entry[field] = child_entry[field]
                    if (
                        "max_input_tokens" not in entry
                        and "context_length" in child_entry
                    ):
                        entry["max_input_tokens"] = child_entry["context_length"]
                data.append(entry)
            payload: dict[str, Any] = {"object": "list", "data": data}
            if codex_request:
                codex_models: list[dict[str, Any]] = []
                next_priority = 1 if has_loaded_in_list else 0
                for model in installed_models:
                    is_loaded = _same_model_ref(loaded, model)
                    if is_loaded and child_codex_entry:
                        codex_item = dict(child_codex_entry)
                        codex_item["slug"] = model.model_id
                        codex_item["priority"] = 0
                        codex_models.append(codex_item)
                        continue
                    display_name, description, supports_vision = resolved_meta[
                        model.model_id
                    ]
                    context_window = (
                        child_entry.get("context_length") if is_loaded else None
                    )
                    priority = 0 if is_loaded else next_priority
                    if not is_loaded:
                        next_priority += 1
                    codex_models.append(
                        build_codex_model_info(
                            slug=model.model_id,
                            display_name=display_name,
                            description=description,
                            context_window=context_window,
                            supports_vision=supports_vision,
                            priority=priority,
                        )
                    )
                codex_models.sort(key=lambda item: int(item.get("priority", 0)))
                payload["models"] = codex_models
            self._send_json(200, payload)

        def _health(self) -> None:
            loaded, port = supervisor.snapshot()
            loading, loading_model = supervisor.loading_snapshot()
            payload: dict[str, Any] = {}
            if port is not None:
                payload = _child_json(port, "/health") or {}
            payload.setdefault("ok", True)
            payload.setdefault("model", loaded.model_id if loaded else None)
            if loading:
                payload["loading"] = True
            else:
                payload.setdefault("loading", False)
            payload["jit"] = {
                "enabled": True,
                "loaded_model": loaded.model_id if loaded else None,
                "loading": loading,
                "loading_model": loading_model,
                "router_pid": os.getpid(),
            }
            self._send_json(200, payload)

        def _passthrough_current(self, body: bytes) -> None:
            port = supervisor.acquire_current()
            try:
                self._proxy(port, body, committed=False)
            finally:
                supervisor.release()

        def _routed(self, path: str, body: bytes) -> None:
            try:
                parsed = json.loads(body) if body else {}
            except ValueError:
                parsed = {}
            requested = parsed.get("model") if isinstance(parsed, dict) else None
            streaming = bool(isinstance(parsed, dict) and parsed.get("stream"))
            model = supervisor.resolve(requested if isinstance(requested, str) else None)
            committed = False

            def begin_stream() -> None:
                nonlocal committed
                if committed:
                    return
                from mtplx.model_scheduler import (
                    PRIORITY_WARNING_HEADER,
                    parse_request_priority_with_warning,
                )

                _rank, priority_warning = parse_request_priority_with_warning(
                    self.headers,
                    parsed.get("metadata") if isinstance(parsed, dict) else None,
                )
                # Only open the event stream early when a cold load or model
                # swap is actually waiting; warm streams forward upstream
                # status and headers directly.
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                if priority_warning:
                    self.send_header(PRIORITY_WARNING_HEADER, priority_warning)
                self.end_headers()
                self.close_connection = True
                committed = True
                self.wfile.write(b": loading model\n\n")
                self.wfile.flush()

            def tick() -> None:
                # A client that hung up must not abort a load other
                # requests are waiting on.
                if committed:
                    try:
                        self.wfile.write(b": loading model\n\n")
                        self.wfile.flush()
                    except OSError:
                        pass

            try:
                port = supervisor.acquire(
                    model,
                    tick=tick if streaming else None,
                    on_wait=begin_stream if streaming else None,
                )
            except JitError as error:
                if not committed:
                    raise
                self._stream_error(
                    path, error.code, error.message, model_id=model.model_id
                )
                return
            try:
                self._proxy(
                    port,
                    body,
                    committed=committed,
                    path=path,
                    model_id=model.model_id,
                )
            finally:
                supervisor.release()

        def _stream_error(
            self,
            path: str,
            code: str,
            message: str,
            *,
            model_id: str | None = None,
        ) -> None:
            if path == "/v1/responses" or path.startswith("/v1/responses/"):
                frame = _responses_error_sse(code, message, model_id=model_id)
            elif path.startswith("/v1/messages"):
                frame = (
                    "event: error\n"
                    f"data: {json.dumps({'type': 'error', 'error': {'type': code, 'message': message}})}\n\n"
                )
            else:
                payload = json.dumps(
                    {"error": {"message": message, "type": code, "code": code}}
                )
                frame = f"data: {payload}\n\ndata: [DONE]\n\n"
            self.wfile.write(frame.encode("utf-8"))
            self.wfile.flush()

        def _proxy(
            self,
            port: int,
            body: bytes,
            *,
            committed: bool,
            path: str = "",
            model_id: str | None = None,
        ) -> None:
            connection_tokens = {
                token.strip().lower()
                for header_val in self.headers.get_all("Connection", [])
                for token in header_val.split(",")
                if token.strip()
            }
            blocked = _HOP_BY_HOP | _STRIPPED_PROXY_HEADERS | connection_tokens
            headers = {
                k: v for k, v in self.headers.items() if k.lower() not in blocked
            }
            if body:
                headers["Content-Length"] = str(len(body))
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=None)
            try:
                try:
                    conn.request(
                        self.command, self.path, body=body or None, headers=headers
                    )
                    upstream = conn.getresponse()
                except OSError as exc:
                    error = JitError(
                        502, "model_unreachable", f"model server unreachable: {exc}"
                    )
                    if committed:
                        self._stream_error(
                            path, error.code, error.message, model_id=model_id
                        )
                        return
                    raise error from exc
                if committed:
                    if upstream.status != 200:
                        detail = upstream.read().decode("utf-8", "replace")
                        self._stream_error(
                            path, "upstream_error", detail, model_id=model_id
                        )
                        return
                else:
                    self.send_response(upstream.status)
                    for name, value in upstream.getheaders():
                        if name.lower() not in _HOP_BY_HOP:
                            self.send_header(name, value)
                    length = upstream.getheader("Content-Length")
                    if length is not None:
                        self.send_header("Content-Length", length)
                    else:
                        self.send_header("Connection", "close")
                        self.close_connection = True
                    self.end_headers()
                while True:
                    chunk = upstream.read1(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            finally:
                conn.close()

    return Handler


def _child_json(port: int, path: str) -> dict[str, Any] | None:
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
        try:
            conn.request("GET", path)
            response = conn.getresponse()
            data = json.loads(response.read())
            return data if isinstance(data, dict) else None
        finally:
            conn.close()
    except (OSError, ValueError):
        return None


def _child_chat_entry(port: int) -> dict[str, Any]:
    listing = _child_json(port, "/v1/models") or {}
    for entry in listing.get("data") or []:
        if isinstance(entry, dict) and entry.get("capability") == "chat":
            return entry
    return {}


def _child_codex_model_entry(port: int) -> dict[str, Any]:
    listing = _child_json(port, "/v1/models?client_version=1") or {}
    for entry in listing.get("models") or []:
        if isinstance(entry, dict) and entry.get("slug"):
            return dict(entry)
    return {}


def _format_port_conflict_lines(
    host: str, port: int, *, api_key: str | None = None
) -> list[str]:
    """Return actionable stderr lines when ``host:port`` fails with EADDRINUSE.

    Probes strictly without credentials so a configured bearer key is never
    disclosed to an unidentified process listening on ``host:port``.
    """
    _ = api_key  # Never transmit credentials during an unverified bind-conflict probe.
    probe_host = "127.0.0.1" if host in {"", "0.0.0.0", "::", "::0"} else host
    try:
        from mtplx.daemon_client import (
            PORT_APP_DAEMON,
            PORT_AUTH_REQUIRED,
            PORT_FOREIGN,
            PORT_MTPLX_SERVER,
            classify_port_occupant,
            describe_foreign_listener,
            port_busy_advice,
        )

        occupant = classify_port_occupant(probe_host, port)
        listener = None
        if occupant.kind == PORT_FOREIGN:
            try:
                listener = describe_foreign_listener(port)
            except Exception:
                listener = None
        if occupant.kind in {PORT_APP_DAEMON, PORT_MTPLX_SERVER}:
            return [
                f"error: MTPLX is already running on port {port}",
                *port_busy_advice(occupant, port=port, listener=listener),
            ]
        if occupant.kind == PORT_AUTH_REQUIRED:
            if getattr(occupant, "mtplx_confirmed", False) or bool(
                getattr(occupant, "daemon", None)
            ):
                return [
                    f"error: MTPLX is already running on port {port}",
                    *port_busy_advice(occupant, port=port, listener=listener),
                ]
            return [
                f"error: port {port} is already in use by a listener requiring authentication",
                f"If it is an authenticated MTPLX server, stop it with: mtplx stop --port {port} --api-key <key>",
                f"Otherwise try another port with: mtplx serve --jit --port {port + 1}",
            ]
        if occupant.kind == PORT_FOREIGN:
            return [
                f"error: port {port} is already in use",
                *port_busy_advice(occupant, port=port, listener=listener),
                f"Try another port with: mtplx serve --jit --port {port + 1}",
            ]
    except Exception:
        pass
    return [
        f"error: port {port} is already in use on {host}",
        f"If MTPLX is running on that port, stop it with: mtplx stop --port {port}",
    ]


def run_jit_router(args: Any, raw_argv: list[str]) -> int:
    """Serve the router on ``--host``/``--port`` until interrupted."""

    host = str(getattr(args, "host", "127.0.0.1"))
    port = int(getattr(args, "port", 8000))
    no_auth = bool(getattr(args, "no_auth", False))
    trust_network = bool(getattr(args, "trust_network", False))
    # cmd_serve_public already resolved the key (flag, file, env) onto args,
    # except --no-auth overrides env-provided keys at the server layer.
    api_key = None if no_auth else (getattr(args, "api_key", None) or None)
    if (
        host.strip().lower().strip("[]") not in _LOCALHOST_BINDS
        and not api_key
        and not (no_auth and trust_network)
    ):
        print(
            "error: --api-key or --api-key-file is required when --host is not localhost",
            file=sys.stderr,
        )
        return 2
    effective_argv = list(raw_argv)
    memory_limit_arg = getattr(args, "memory_limit", None)
    if (
        memory_limit_arg is not None
        and str(memory_limit_arg).strip()
        and _argv_flag_value(effective_argv, "--memory-limit") is None
    ):
        effective_argv.extend(["--memory-limit", str(memory_limit_arg).strip()])
    if bool(getattr(args, "allow_swap", False)) and not _argv_has_flag(
        effective_argv, "--allow-swap"
    ):
        effective_argv.append("--allow-swap")
    for attr_name, flag_name in (
        ("embedding_model", "--embedding-model"),
        ("reranker_model", "--reranker-model"),
    ):
        existing = set(_argv_flag_values(effective_argv, flag_name))
        for item in getattr(args, attr_name, None) or []:
            text = str(item).strip()
            if text and text not in existing:
                effective_argv.extend([flag_name, text])
                existing.add(text)
    retrieval_max_tokens = getattr(args, "retrieval_max_tokens", None)
    if (
        retrieval_max_tokens is not None
        and int(retrieval_max_tokens) > 0
        and _argv_flag_value(effective_argv, "--retrieval-max-tokens") is None
    ):
        effective_argv.extend(["--retrieval-max-tokens", str(int(retrieval_max_tokens))])
    retrieval_idle_timeout = getattr(args, "retrieval_idle_timeout", None)
    if (
        retrieval_idle_timeout is not None
        and _argv_flag_value(effective_argv, "--retrieval-idle-timeout") is None
    ):
        timeout_val = float(retrieval_idle_timeout)
        timeout_str = str(int(timeout_val)) if timeout_val.is_integer() else str(timeout_val)
        effective_argv.extend(["--retrieval-idle-timeout", timeout_str])
    if bool(getattr(args, "retrieval_trust_remote_code", False)) and not _argv_has_flag(
        effective_argv, "--retrieval-trust-remote-code"
    ):
        effective_argv.append("--retrieval-trust-remote-code")
    allow = [
        m for m in str(getattr(args, "jit_models", "") or "").split(",") if m.strip()
    ]
    cache_dir = getattr(args, "cache_dir", None)
    if (
        cache_dir is not None
        and str(cache_dir).strip()
        and _argv_flag_value(effective_argv, "--cache-dir") is None
    ):
        effective_argv.extend(["--cache-dir", str(cache_dir).strip()])
    search_dirs = getattr(args, "model_search_dirs", None)
    if search_dirs:
        existing_dirs = set(_argv_flag_values(effective_argv, "--model-search-dir"))
        for item in search_dirs:
            text = str(item).strip()
            if text and text not in existing_dirs:
                effective_argv.extend(["--model-search-dir", text])
                existing_dirs.add(text)
    cli_flags = getattr(args, "_cli_flags", set()) or set()
    default_ref = str(args.model) if "model" in cli_flags else None
    # The child runs on loopback with --no-auth and auth env vars scrubbed, so
    # a key-protected router is the single place the key is checked.
    supervisor = ModelSupervisor(
        raw_argv=effective_argv,
        discover=lambda: discover_models(
            cache_dir=cache_dir, search_dirs=search_dirs, allow=allow or None
        ),
        default_ref=default_ref,
        idle_unload_s=resolve_idle_unload_seconds(args),
        cache_dir=cache_dir,
        search_dirs=search_dirs,
    )
    try:
        retrieval_registry = supervisor._retrieval_registry()
    except ValueError as exc:
        supervisor.shutdown()
        print(f"error: {exc}", file=sys.stderr, flush=True)
        return 2
    if retrieval_registry is not None:
        failures = retrieval_registry.unresolved()
        if failures:
            from mtplx.hf_loader import repo_id_from_model_ref

            flags = {"embedding": "--embedding-model", "rerank": "--reranker-model"}
            for spec, reason in failures:
                print(f"error: {reason}", file=sys.stderr, flush=True)
                print(
                    f"flag: {flags.get(spec.role, spec.role)} {spec.model_ref}",
                    file=sys.stderr,
                    flush=True,
                )
                repo_id = repo_id_from_model_ref(spec.model_ref)
                if repo_id:
                    print(f"try: mtplx pull {repo_id}", file=sys.stderr, flush=True)
            supervisor.shutdown()
            return 1
    try:
        server = ThreadingHTTPServer(
            (host, port), make_handler(supervisor, api_key=api_key)
        )
    except OSError as exc:
        supervisor.shutdown()
        if exc.errno == errno.EADDRINUSE:
            for line in _format_port_conflict_lines(host, port):
                print(line, file=sys.stderr, flush=True)
            return 2
        raise
    server.daemon_threads = True
    stopping = threading.Event()

    def stop(*_: Any) -> None:
        if stopping.is_set():
            return
        stopping.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    prev_sigterm: Any = None
    prev_sigint: Any = None
    prev_sighup: Any = None
    signals_installed = False
    try:
        if threading.current_thread() is threading.main_thread():
            prev_sigterm = signal.signal(signal.SIGTERM, stop)
            prev_sigint = signal.signal(signal.SIGINT, stop)
            # Closing the terminal sends SIGHUP; unhandled it terminates the
            # router without running supervisor.shutdown() to stop the child.
            if hasattr(signal, "SIGHUP"):
                prev_sighup = signal.signal(signal.SIGHUP, stop)
            signals_installed = True
        installed = supervisor.models(refresh=True)
        print(
            f"[mtplx-jit] listening on http://{host}:{port} "
            f"({len(installed)} installed model(s); loaded on first request)",
            file=sys.stderr,
            flush=True,
        )
        for model in installed:
            print(f"[mtplx-jit]   {model.model_id}", file=sys.stderr, flush=True)
        if bool(getattr(args, "open_browser", False)) or _argv_has_flag(
            raw_argv, "--open-browser"
        ):
            connect_host = "127.0.0.1" if host in {"", "0.0.0.0", "::", "::0"} else host
            print(
                f"[mtplx-jit] note: --open-browser is skipped under --jit because no model "
                f"is loaded at startup; open http://{connect_host}:{port}/ once a model loads",
                file=sys.stderr,
                flush=True,
            )
        server.serve_forever()
    finally:
        if signals_installed:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)
            if hasattr(signal, "SIGHUP") and prev_sighup is not None:
                signal.signal(signal.SIGHUP, prev_sighup)
        server.server_close()
        supervisor.shutdown()
    return 0
