"""Disk cache for load-time Metal kernel self-check verdicts.

Persists passing self-check results to ``~/.mtplx/cache/kernel_selfchecks.json``
via atomic ``NamedTemporaryFile`` + ``os.replace`` writes so warm/cold server
restarts skip redundant synthetic GPU probes when nothing affecting kernel
correctness has changed.

Safety invariants:
- Keyed by a strict 7-tuple fingerprint:
  ``(mtplx_version, mlx_version, macos_version, gpu_arch_or_chip,
  kernel_source_sha256, check_id, dtype_sig)``.
- Any fingerprint mismatch automatically invalidates (cache miss).
- Failing verdicts (exception, non-finite ``dmax``, ``dmax > tolerance``, or
  status != ``"ok"``) are NEVER written to disk and NEVER served from disk.
- Corrupt JSON, wrong schema, or read-only/unwritable filesystems degrade
  gracefully to a cache miss without ever blocking model load or serving.
- Enabled by default; bypass with ``MTPLX_KERNEL_SELFCHECK_CACHE=0``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import platform
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
CACHE_ENV_VAR = "MTPLX_KERNEL_SELFCHECK_CACHE"
CACHE_PATH_ENV_VAR = "MTPLX_KERNEL_SELFCHECK_CACHE_PATH"
DEFAULT_CACHE_PATH = Path.home() / ".mtplx" / "cache" / "kernel_selfchecks.json"
MAX_CACHE_ENTRIES = 512

_FALSY = frozenset({"0", "false", "off", "no", "disable", "disabled"})
_FINGERPRINT_FIELDS = (
    "mtplx_version",
    "mlx_version",
    "macos_version",
    "gpu_arch_or_chip",
    "kernel_source_sha256",
    "check_id",
    "dtype_sig",
)


def selfcheck_cache_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True unless ``MTPLX_KERNEL_SELFCHECK_CACHE`` explicitly disables it."""
    source = os.environ if env is None else env
    raw = source.get(CACHE_ENV_VAR)
    if raw is None:
        return True
    token = str(raw).strip().lower()
    if not token:
        return True
    return token not in _FALSY


def default_cache_path(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the on-disk self-check cache path."""
    source = os.environ if env is None else env
    override = str(source.get(CACHE_PATH_ENV_VAR) or "").strip()
    if override:
        return Path(override).expanduser()
    return DEFAULT_CACHE_PATH


def detect_mtplx_version() -> str:
    try:
        from ..version import __version__ as version

        if version:
            return str(version)
    except Exception:
        pass
    try:
        import mtplx

        version = getattr(mtplx, "__version__", None)
        if version:
            return str(version)
    except Exception:
        pass
    return "unknown"


def detect_mlx_version() -> str:
    try:
        import mlx.core as mx

        version = getattr(mx, "__version__", None)
        if version:
            return str(version)
    except Exception:
        pass
    try:
        from importlib import metadata

        return str(metadata.version("mlx"))
    except Exception:
        return "unknown"


def detect_macos_version() -> str:
    try:
        mac_ver = platform.mac_ver()[0] or ""
    except Exception:
        mac_ver = ""
    try:
        release = platform.release() or ""
    except Exception:
        release = ""
    if mac_ver and release:
        return f"{mac_ver}/{release}"
    if mac_ver:
        return mac_ver
    return platform.platform() or "unknown"


def detect_os_build() -> str:
    """Return exact macOS version + build identifier (e.g. ``27.0.1/26A434``)."""
    from .verdict_table import detect_os_build as _detect_os_build

    return _detect_os_build()


def detect_native_api_version() -> int:
    """Return the active native engine ABI/API version integer."""
    from .verdict_table import (
        detect_native_api_version as _detect_native_api_version,
    )

    return _detect_native_api_version()


def detect_gpu_arch_or_chip() -> str:
    try:
        from ..nax_detect import gpu_architecture

        arch = gpu_architecture()
        if arch:
            return str(arch)
    except Exception:
        pass
    try:
        machine = platform.machine() or ""
        processor = platform.processor() or ""
        combined = "/".join(part for part in (machine, processor) if part)
        if combined:
            return combined
    except Exception:
        pass
    return "unknown"


def callable_is_cacheable(fn: Any) -> bool:
    """True when ``fn`` is a real ``mtplx.*`` function, not a test stub/lambda."""
    if not callable(fn):
        return False
    mod = getattr(fn, "__module__", None)
    name = getattr(fn, "__name__", None)
    if not isinstance(mod, str) or not mod.startswith("mtplx."):
        return False
    if not isinstance(name, str) or name == "<lambda>":
        return False
    return True


def _hash_callable(hasher: "hashlib._Hash", fn: Any) -> None:
    mod = str(getattr(fn, "__module__", "") or "")
    qual = str(getattr(fn, "__qualname__", getattr(fn, "__name__", "")) or "")
    hasher.update(b"callable:")
    hasher.update(mod.encode("utf-8", errors="replace"))
    hasher.update(b":")
    hasher.update(qual.encode("utf-8", errors="replace"))
    hasher.update(b"\0")
    code = getattr(fn, "__code__", None)
    if code is not None:
        hasher.update(code.co_code)
        for const in code.co_consts:
            if isinstance(const, (int, float, str, bytes, bool, type(None))):
                hasher.update(repr(const).encode("utf-8", errors="replace"))
                hasher.update(b"|")


def compute_kernel_source_sha256(
    *,
    source_paths: Sequence[str | os.PathLike[str]] = (),
    module_names: Sequence[str] = (),
    extra_texts: Sequence[str] = (),
    callables: Sequence[Callable[..., Any]] = (),
) -> str:
    """Compute a deterministic SHA-256 over kernel source files and callables.

    A module stands for its ``.metal`` file too: that is where its kernels are written.
    """
    hasher = hashlib.sha256()
    resolved_paths: list[Path] = []
    seen: set[str] = set()

    def _add_path(raw_path: str | os.PathLike[str]) -> None:
        try:
            path = Path(raw_path).resolve()
        except Exception:
            path = Path(raw_path)
        key = str(path)
        if key not in seen:
            seen.add(key)
            resolved_paths.append(path)
            if path.suffix == ".py" and path.with_suffix(".metal").is_file():
                _add_path(path.with_suffix(".metal"))

    for path in source_paths:
        _add_path(path)

    for mod_name in module_names:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            hasher.update(f"missing_module:{mod_name}\0".encode("utf-8"))
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file:
            _add_path(mod_file)
        else:
            hasher.update(f"no_file_module:{mod_name}\0".encode("utf-8"))

    for path in sorted(resolved_paths, key=lambda p: str(p)):
        hasher.update(b"file:")
        hasher.update(path.name.encode("utf-8", errors="replace"))
        hasher.update(b"\0")
        try:
            data = path.read_bytes()
        except OSError:
            hasher.update(b"<unreadable>\0")
        else:
            hasher.update(data)
            hasher.update(b"\0")

    for text in extra_texts:
        hasher.update(b"text:")
        hasher.update(str(text).encode("utf-8", errors="replace"))
        hasher.update(b"\0")

    for fn in callables:
        _hash_callable(hasher, fn)

    return hasher.hexdigest()


@dataclass(frozen=True)
class SelfCheckFingerprint:
    """Strict 7-field key for a cached kernel self-check verdict."""

    mtplx_version: str
    mlx_version: str
    macos_version: str
    gpu_arch_or_chip: str
    kernel_source_sha256: str
    check_id: str
    dtype_sig: str

    def as_tuple(self) -> tuple[str, str, str, str, str, str, str]:
        return (
            self.mtplx_version,
            self.mlx_version,
            self.macos_version,
            self.gpu_arch_or_chip,
            self.kernel_source_sha256,
            self.check_id,
            self.dtype_sig,
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "mtplx_version": self.mtplx_version,
            "mlx_version": self.mlx_version,
            "macos_version": self.macos_version,
            "gpu_arch_or_chip": self.gpu_arch_or_chip,
            "kernel_source_sha256": self.kernel_source_sha256,
            "check_id": self.check_id,
            "dtype_sig": self.dtype_sig,
        }

    def cache_key(self) -> str:
        encoded = json.dumps(
            list(self.as_tuple()),
            separators=(",", ":"),
            ensure_ascii=True,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CachedVerdict:
    status: str
    dmax: float
    recorded_at: float


def make_fingerprint(
    *,
    check_id: str,
    dtype_sig: str,
    kernel_source_sha256: str,
    mtplx_version: str | None = None,
    mlx_version: str | None = None,
    macos_version: str | None = None,
    gpu_arch_or_chip: str | None = None,
) -> SelfCheckFingerprint:
    return SelfCheckFingerprint(
        mtplx_version=(
            detect_mtplx_version() if mtplx_version is None else str(mtplx_version)
        ),
        mlx_version=detect_mlx_version() if mlx_version is None else str(mlx_version),
        macos_version=(
            detect_macos_version() if macos_version is None else str(macos_version)
        ),
        gpu_arch_or_chip=(
            detect_gpu_arch_or_chip()
            if gpu_arch_or_chip is None
            else str(gpu_arch_or_chip)
        ),
        kernel_source_sha256=str(kernel_source_sha256),
        check_id=str(check_id),
        dtype_sig=str(dtype_sig),
    )


def _valid_passing_dmax(dmax: Any, max_dmax: float | None = None) -> float | None:
    if isinstance(dmax, bool):
        return None
    try:
        value = float(dmax)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0.0:
        return None
    if max_dmax is not None and value > float(max_dmax):
        return None
    return value


def _fingerprint_matches(raw: Any, expected: SelfCheckFingerprint) -> bool:
    if not isinstance(raw, Mapping):
        return False
    expected_map = expected.to_dict()
    for field in _FINGERPRINT_FIELDS:
        if raw.get(field) != expected_map[field]:
            return False
    return True


class KernelSelfCheckCache:
    """Atomic, corruption-tolerant disk cache for passing kernel self-checks."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        max_entries: int = MAX_CACHE_ENTRIES,
    ) -> None:
        self.path = Path(path).expanduser() if path is not None else default_cache_path()
        self.max_entries = max(1, int(max_entries))

    def _read_entries(self) -> dict[str, dict[str, Any]]:
        try:
            raw_text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except OSError as exc:
            logger.debug("[mtplx] selfcheck cache read skipped (%s): %s", self.path, exc)
            return {}
        try:
            payload = json.loads(raw_text)
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.warning(
                "[mtplx] selfcheck cache corrupt (%s); ignoring and rebuilding: %s",
                self.path,
                exc,
            )
            return {}
        if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
            return {}
        entries = payload.get("entries")
        if not isinstance(entries, dict):
            return {}
        clean: dict[str, dict[str, Any]] = {}
        for key, entry in entries.items():
            if not isinstance(key, str) or not isinstance(entry, dict):
                continue
            if entry.get("status") != "ok":
                # Never trust or retain non-passing verdicts.
                continue
            dmax_val = _valid_passing_dmax(entry.get("dmax"))
            fp = entry.get("fingerprint")
            if dmax_val is None or not isinstance(fp, dict):
                continue
            if any(not isinstance(fp.get(f), str) for f in _FINGERPRINT_FIELDS):
                continue
            clean[key] = entry
        return clean

    def _write_entries_atomic(self, entries: dict[str, dict[str, Any]]) -> bool:
        if len(entries) > self.max_entries:
            ordered = sorted(
                entries.items(),
                key=lambda kv: float(kv[1].get("recorded_at", 0.0)),
                reverse=True,
            )
            entries = dict(ordered[: self.max_entries])

        payload = {
            "schema_version": SCHEMA_VERSION,
            "entries": entries,
        }
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        tmp_path: str | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(self.path.parent),
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = handle.name
                handle.write(serialized)
                handle.flush()
                try:
                    os.fsync(handle.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, self.path)
            tmp_path = None
            return True
        except OSError as exc:
            logger.debug(
                "[mtplx] selfcheck cache write skipped (%s): %s",
                self.path,
                exc,
            )
            return False
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def lookup(
        self,
        fingerprint: SelfCheckFingerprint,
        *,
        max_dmax: float | None = None,
        entries: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> CachedVerdict | None:
        """Return a cached passing verdict matching ``fingerprint`` or ``None``."""
        table = self._read_entries() if entries is None else entries
        entry = table.get(fingerprint.cache_key())
        if not isinstance(entry, Mapping):
            return None
        if entry.get("status") != "ok":
            return None
        if not _fingerprint_matches(entry.get("fingerprint"), fingerprint):
            return None
        dmax_val = _valid_passing_dmax(entry.get("dmax"), max_dmax=max_dmax)
        if dmax_val is None:
            return None
        try:
            recorded_at = float(entry.get("recorded_at", 0.0))
        except (TypeError, ValueError):
            recorded_at = 0.0
        return CachedVerdict(status="ok", dmax=dmax_val, recorded_at=recorded_at)

    def load_snapshot(self) -> dict[str, dict[str, Any]]:
        """Load the current valid cache table once for batch lookups."""
        return self._read_entries()

    def store_pass(
        self,
        fingerprint: SelfCheckFingerprint,
        *,
        dmax: float,
        tolerance: float | None = None,
        status: str = "ok",
    ) -> bool:
        """Persist a single passing verdict. Refuses any non-passing verdict."""
        return self.store_passes(
            [(fingerprint, dmax, tolerance, status)]
        )

    def store_passes(
        self,
        items: Sequence[tuple[SelfCheckFingerprint, float, float | None, str]],
    ) -> bool:
        """Atomically persist a batch of passing verdicts; skips non-passing ones."""
        valid_updates: dict[str, dict[str, Any]] = {}
        now = time.time()
        for fingerprint, dmax, tolerance, status in items:
            if status != "ok":
                continue
            dmax_val = _valid_passing_dmax(dmax, max_dmax=tolerance)
            if dmax_val is None:
                continue
            valid_updates[fingerprint.cache_key()] = {
                "fingerprint": fingerprint.to_dict(),
                "status": "ok",
                "dmax": dmax_val,
                "recorded_at": now,
            }
        if not valid_updates:
            return False
        entries = self._read_entries()
        entries.update(valid_updates)
        return self._write_entries_atomic(entries)


def run_cached_selfcheck(
    *,
    check_id: str,
    dtype_sig: str,
    tolerance: float,
    probe: Callable[[], float],
    source_paths: Sequence[str | os.PathLike[str]] = (),
    module_names: Sequence[str] = (),
    extra_texts: Sequence[str] = (),
    callables: Sequence[Callable[..., Any]] = (),
    cache: KernelSelfCheckCache | None = None,
    cache_path: str | os.PathLike[str] | None = None,
    mtplx_version: str | None = None,
    mlx_version: str | None = None,
    macos_version: str | None = None,
    gpu_arch_or_chip: str | None = None,
) -> tuple[bool, float, bool]:
    """Run ``probe`` with disk caching of passing verdicts.

    Returns ``(passed, dmax, from_cache)``. Passing verdicts are persisted only
    when ``selfcheck_cache_enabled()`` is True and ``probe() <= tolerance``.
    Failing verdicts (exception or ``dmax > tolerance``) are never cached.
    """
    use_cache = selfcheck_cache_enabled()
    resolved_cache = (
        cache
        if cache is not None
        else (KernelSelfCheckCache(cache_path) if use_cache else None)
    )
    fingerprint: SelfCheckFingerprint | None = None
    if use_cache and resolved_cache is not None:
        source_sha = compute_kernel_source_sha256(
            source_paths=source_paths,
            module_names=module_names,
            extra_texts=extra_texts,
            callables=callables,
        )
        fingerprint = make_fingerprint(
            check_id=check_id,
            dtype_sig=dtype_sig,
            kernel_source_sha256=source_sha,
            mtplx_version=mtplx_version,
            mlx_version=mlx_version,
            macos_version=macos_version,
            gpu_arch_or_chip=gpu_arch_or_chip,
        )
        hit = resolved_cache.lookup(fingerprint, max_dmax=tolerance)
        if hit is not None:
            return True, hit.dmax, True

    try:
        value = float(probe())
    except Exception:
        return False, float("inf"), False

    if not math.isfinite(value) or value < 0.0 or value > float(tolerance):
        return False, value, False

    if use_cache and resolved_cache is not None and fingerprint is not None:
        resolved_cache.store_pass(
            fingerprint,
            dmax=value,
            tolerance=tolerance,
            status="ok",
        )
    return True, value, False


def source_path_of(obj: Any) -> Path | None:
    """Best-effort source file path for a module or callable."""
    try:
        raw = inspect.getsourcefile(obj)
        return Path(raw) if raw else None
    except (TypeError, OSError):
        return None


def fingerprint_to_verdict_key(
    fingerprint: SelfCheckFingerprint,
    *,
    os_build: str | None = None,
    native_api_version: int | None = None,
):
    """Bridge a legacy 7-field ``SelfCheckFingerprint`` to a v3 ``VerdictKey``."""
    from .verdict_table import VerdictKey

    return VerdictKey(
        gpu_family=fingerprint.gpu_arch_or_chip,
        os_build=detect_os_build() if os_build is None else str(os_build),
        mlx_version=fingerprint.mlx_version,
        kernel_source_hash=fingerprint.kernel_source_sha256,
        native_api_version=(
            detect_native_api_version()
            if native_api_version is None
            else int(native_api_version)
        ),
        kernel_id=fingerprint.check_id,
        profile_sig=fingerprint.dtype_sig,
    )


__all__ = [
    "CACHE_ENV_VAR",
    "CACHE_PATH_ENV_VAR",
    "CachedVerdict",
    "DEFAULT_CACHE_PATH",
    "KernelSelfCheckCache",
    "MAX_CACHE_ENTRIES",
    "SCHEMA_VERSION",
    "SelfCheckFingerprint",
    "callable_is_cacheable",
    "compute_kernel_source_sha256",
    "default_cache_path",
    "detect_gpu_arch_or_chip",
    "detect_macos_version",
    "detect_mlx_version",
    "detect_mtplx_version",
    "detect_native_api_version",
    "detect_os_build",
    "fingerprint_to_verdict_key",
    "make_fingerprint",
    "run_cached_selfcheck",
    "selfcheck_cache_enabled",
    "source_path_of",
]
