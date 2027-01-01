"""Opt-in MongrelKV v1/v2 (.mkkv, MHSP, CHSP) integration for MTPLX.

Consumes the canonical ``mongrelkv`` Python package and ``mongrelkv-mlx``
hydration adapter with zero duplicated wire codec logic.

Security & Runtime Invariants:
- Disabled by default; activated only via ``--enable-mongrel-kv-dir``.
- Confined descriptor-pinned file reads (``O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC``),
  mandatory HMAC + ``.raw`` sidecar binding when an HMAC key is configured,
  ``system_prompt_sha256`` binding (unconditionally blocked on ``/v1/completions``),
  and local ``mindfall_base_fingerprint.json`` verification.
- Zero MLX array allocations or GPU/Metal work on the FastAPI asyncio event loop;
  all pre-flight checks run in pure Python/NumPy before streaming begins, and all
  MLX cache hydration runs strictly on the generation worker thread.
- Strict solo autoregressive isolation: MongrelKV requests force AR mode, bypass
  MTP/speculative/block-draft/batched lanes, never read or write ``SessionBank``
  or SSD session cache, and enforce ``enable_thinking == false``.
"""

from __future__ import annotations

import errno
import hmac
import importlib.util
import inspect
import json
import math
import os
import re
import stat
import sys
import threading
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import mongrelkv as _mongrelkv_mod
    from mongrelkv import CascadeStatePage as CHSPPage
    from mongrelkv import (
        LoadedMongrelKVPage,
        MongrelKVCompatibilityError,
        MongrelKVError,
        MongrelKVPage,
        MongrelKVSecurityError,
        MongrelKVValidationError,
        compute_prefix_cache_isolation_salt,
        escape_standard_cache_salt,
        extract_chat_system_prompt,
        load_mongrelkv_page,
        scope_has_local_layers,
        verify_effective_system_prompt,
        verify_local_model_base_fingerprint,
    )
    from mongrelkv import Qwen4StatePage as MHSPPage

    MONGRELKV_AVAILABLE = True
except ImportError:
    _mongrelkv_mod = None
    MONGRELKV_AVAILABLE = False

    class MongrelKVError(Exception):
        """Fallback base error when the optional mongrelkv package is absent."""

    class MongrelKVValidationError(MongrelKVError):
        pass

    class MongrelKVSecurityError(MongrelKVError):
        pass

    class MongrelKVCompatibilityError(MongrelKVError):
        pass

    LoadedMongrelKVPage = Any  # type: ignore[assignment,misc]
    MongrelKVPage = Any  # type: ignore[assignment,misc]
    MHSPPage = Any  # type: ignore[assignment,misc]
    CHSPPage = Any  # type: ignore[assignment,misc]


_MAX_HMAC_KEY_FILE_BYTES = 4096
_HEX8_RE = re.compile(r"^[0-9a-fA-F]{8}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DEFAULT_DIGEST_CACHE_MAX_ENTRIES = 256
_DEFAULT_DIGEST_CACHE_MAX_BYTES = 64 * 1024 * 1024
_DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES = 256
_DEFAULT_IMMUTABLE_CACHE_MAX_BYTES = 64 * 1024 * 1024
_DEFAULT_HYDRATED_CACHE_MAX_ENTRIES = 16
_DEFAULT_HYDRATED_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024
_MONGRELKV_REQUEST_FIELDS = frozenset(
    {
        "mongrel_kv",
        "mongrel_kv_page",
        "mongrel_kv_pages",
        "mongrel_kv_pos_offset",
        "mongrel_kv_crc32",
        "mongrel_kv_sha256",
        "mongrel_kv_expected_crc32",
        "mongrel_kv_expected_sha256",
    }
)
_ALLOWED_MONGRELKV_OBJECT_KEYS = frozenset(
    {"page", "pos_offset", "expected_crc32", "expected_sha256", "crc32", "sha256"}
)
_BUDGET_FIELDS = (
    "thinking_budget",
    "thinking_token_budget",
    "max_thinking_tokens",
    "reasoning_budget",
    "budget_tokens",
)
_DISABLED_EFFORT_VALUES = frozenset({"none", "off"})
_MULTIMODAL_PART_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "audio",
        "audio_url",
        "input_audio",
        "video",
        "video_url",
        "input_video",
        "document",
        "file",
    }
)
_MONGRELKV_SALT_PREFIX = "mongrelkv:"
_STANDARD_SALT_ESCAPE_PREFIX = "standard:"
_SUPPORTED_ROPE_TYPES = frozenset({"default", "linear", "proportional"})


def _require_mongrelkv() -> None:
    if not MONGRELKV_AVAILABLE:
        raise MongrelKVCompatibilityError(
            "MongrelKV support requires the optional 'mongrelkv' and 'mongrelkv-mlx' packages "
            "(install with: pip install 'mtplx[mongrelkv]')."
        )


def _load_mongrelkv_mlx_hydrate() -> Any:
    """Load canonical ``mongrelkv_mlx.hydrate`` without duplicating hydration logic.

    ``mongrelkv_mlx/__init__.py`` eagerly imports its stock ``mlx-lm`` CLI/server
    wrappers (which reference ``mlx_lm.processors`` / ``mlx_lm.server._apply_stop_words``).
    MTPLX targets ``mlx-lm 0.31.x`` and uses only ``mongrelkv_mlx.hydrate`` (which
    depends solely on ``mlx.core``, ``mlx_lm.models.cache``, and canonical ``mongrelkv``).
    """
    _require_mongrelkv()
    if "mongrelkv_mlx.hydrate" in sys.modules:
        mod = sys.modules["mongrelkv_mlx.hydrate"]
        _sync_hydrate_arrays_cache_binding(mod)
        return mod
    try:
        from mongrelkv_mlx import hydrate as hydrate_mod

        _sync_hydrate_arrays_cache_binding(hydrate_mod)
        return hydrate_mod
    except (ImportError, ModuleNotFoundError) as exc:
        err_text = str(exc)
        if "mlx_lm.processors" not in err_text and "mlx_lm.server" not in err_text:
            raise MongrelKVCompatibilityError(
                f"Failed to import canonical mongrelkv-mlx hydration adapter: {exc}"
            ) from exc

    spec = importlib.util.find_spec("mongrelkv_mlx")
    if spec is None or not spec.submodule_search_locations:
        raise MongrelKVCompatibilityError(
            "The optional 'mongrelkv-mlx' package is required for MLX cache hydration."
        )
    hydrate_path = Path(next(iter(spec.submodule_search_locations))) / "hydrate.py"
    if not hydrate_path.is_file():
        raise MongrelKVCompatibilityError(
            "Installed 'mongrelkv-mlx' package is missing hydrate.py."
        )

    created_pkg = False
    pkg = sys.modules.get("mongrelkv_mlx")
    if pkg is None:
        pkg = types.ModuleType("mongrelkv_mlx")
        pkg.__path__ = list(spec.submodule_search_locations)
        pkg.__package__ = "mongrelkv_mlx"
        sys.modules["mongrelkv_mlx"] = pkg
        created_pkg = True

    hspec = importlib.util.spec_from_file_location("mongrelkv_mlx.hydrate", hydrate_path)
    if hspec is None or hspec.loader is None:
        if created_pkg:
            sys.modules.pop("mongrelkv_mlx", None)
        raise MongrelKVCompatibilityError("Unable to load mongrelkv_mlx.hydrate module spec.")

    mod = importlib.util.module_from_spec(hspec)
    sys.modules["mongrelkv_mlx.hydrate"] = mod
    try:
        hspec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop("mongrelkv_mlx.hydrate", None)
        if created_pkg:
            sys.modules.pop("mongrelkv_mlx", None)
        raise
    _sync_hydrate_arrays_cache_binding(mod)
    return mod


def _sync_hydrate_arrays_cache_binding(hydrate_mod: Any) -> None:
    """Keep mongrelkv_mlx.hydrate aligned with MTPLX's FixedArraysCache patch."""
    import mlx_lm.models.cache as _cache_mod

    current = getattr(_cache_mod, "ArraysCache", None)
    if current is not None and getattr(hydrate_mod, "ArraysCache", None) is not current:
        hydrate_mod.ArraysCache = current


def escape_mtplx_cache_salt(salt: str) -> str:
    """Escape untrusted standard cache/session keys attempting to spoof ``mongrelkv:``."""
    if MONGRELKV_AVAILABLE:
        return escape_standard_cache_salt(salt)
    if salt.startswith(_MONGRELKV_SALT_PREFIX):
        return f"{_STANDARD_SALT_ESCAPE_PREFIX}{salt}"
    return salt


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC secret from a confined, owner-only regular file (<= 4096 B).

    Enforces ``O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC``, ``S_ISREG``, and POSIX
    permissions ``0600`` or stricter (``mode & 0o077 == 0``).
    """
    raw_path = str(path or "").strip()
    if not raw_path:
        raise MongrelKVSecurityError("--mongrel-kv-hmac-key-file must be a non-empty path")
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(raw_path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"HMAC key file must not be a symlink: {raw_path}"
            ) from exc
        raise MongrelKVSecurityError(f"Unable to open HMAC key file {raw_path!r}: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVSecurityError(
                f"HMAC key file must be a regular file (refused special file): {raw_path}"
            )
        if os.name == "posix" and (stat.S_IMODE(st.st_mode) & 0o077) != 0:
            raise MongrelKVSecurityError(
                f"HMAC key file {raw_path!r} permissions are too permissive "
                f"(mode {oct(stat.S_IMODE(st.st_mode))}); require 0600 or stricter"
            )
        if st.st_size > _MAX_HMAC_KEY_FILE_BYTES:
            raise MongrelKVSecurityError(
                f"HMAC key file exceeds {_MAX_HMAC_KEY_FILE_BYTES} bytes: {raw_path}"
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, _MAX_HMAC_KEY_FILE_BYTES + 1 - total)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_HMAC_KEY_FILE_BYTES:
                raise MongrelKVSecurityError(
                    f"HMAC key file exceeds {_MAX_HMAC_KEY_FILE_BYTES} bytes: {raw_path}"
                )
            chunks.append(chunk)
    finally:
        os.close(fd)

    secret = b"".join(chunks).rstrip(b"\r\n")
    if not secret:
        raise MongrelKVSecurityError(f"HMAC key file is empty: {raw_path}")
    return secret


def _parse_expected_crc32_pin(value: Any, *, field_name: str = "expected_crc32") -> int:
    """Strictly parse a CRC32 pin as uint32 int or 8-char hex string."""
    if isinstance(value, bool):
        raise MongrelKVValidationError(f"{field_name} must be a uint32 int or 8-char hex string")
    if isinstance(value, int):
        if value < 0 or value > 0xFFFF_FFFF:
            raise MongrelKVValidationError(f"{field_name} out of uint32 range: {value}")
        return int(value)
    if isinstance(value, str):
        if "\x00" in value:
            raise MongrelKVSecurityError(f"{field_name} must not contain NUL bytes")
        norm = value.strip()
        if norm.lower().startswith("0x"):
            norm = norm[2:]
        if not _HEX8_RE.match(norm):
            raise MongrelKVValidationError(f"Invalid {field_name} hex string: {value!r}")
        return int(norm, 16)
    raise MongrelKVValidationError(f"{field_name} must be a uint32 int or 8-char hex string")


def _parse_expected_sha256_pin(value: Any, *, field_name: str = "expected_sha256") -> str:
    """Strictly parse a SHA-256 pin as lowercase 64-char hex string."""
    if not isinstance(value, str):
        raise MongrelKVValidationError(f"{field_name} must be a 64-char hex string")
    if "\x00" in value:
        raise MongrelKVSecurityError(f"{field_name} must not contain NUL bytes")
    norm = value.strip().lower()
    if not _HEX64_RE.match(norm):
        raise MongrelKVValidationError(f"Invalid {field_name} hex digest: {value!r}")
    return norm


def _parse_nonneg_int_setting(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MongrelKVValidationError(f"{name} must be an integer >= 0, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class MongrelKVServerPolicy:
    """Server-wide opt-in MongrelKV confinement, authentication, and caching policy."""

    enabled: bool = False
    allowed_dir: str | None = None
    hmac_key: bytes | None = None
    immutable_page_cache: bool = False
    digest_cache_max_entries: int = _DEFAULT_DIGEST_CACHE_MAX_ENTRIES
    digest_cache_max_bytes: int = _DEFAULT_DIGEST_CACHE_MAX_BYTES
    immutable_cache_max_entries: int = _DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES
    immutable_cache_max_bytes: int = _DEFAULT_IMMUTABLE_CACHE_MAX_BYTES
    hydrated_cache_max_entries: int = _DEFAULT_HYDRATED_CACHE_MAX_ENTRIES
    hydrated_cache_max_bytes: int = _DEFAULT_HYDRATED_CACHE_MAX_BYTES
    expected_crc32: int | None = None
    expected_sha256: str | None = None

    @classmethod
    def disabled(cls) -> MongrelKVServerPolicy:
        return cls(enabled=False, allowed_dir=None, hmac_key=None)

    @classmethod
    def from_cli(
        cls,
        *,
        enable_dir: str | Path | None = None,
        hmac_key: str | bytes | None = None,
        hmac_key_file: str | Path | None = None,
        immutable_page_cache: bool = False,
        digest_cache_max_entries: int = _DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
        digest_cache_max_bytes: int = _DEFAULT_DIGEST_CACHE_MAX_BYTES,
        immutable_cache_max_entries: int = _DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES,
        immutable_cache_max_bytes: int = _DEFAULT_IMMUTABLE_CACHE_MAX_BYTES,
        hydrated_cache_max_entries: int = _DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
        hydrated_cache_max_bytes: int = _DEFAULT_HYDRATED_CACHE_MAX_BYTES,
        expected_crc32: int | str | None = None,
        expected_sha256: str | None = None,
    ) -> MongrelKVServerPolicy:
        dir_str = str(enable_dir).strip() if enable_dir is not None else ""
        has_inline_key = hmac_key is not None and (
            (isinstance(hmac_key, bytes) and len(hmac_key) > 0)
            or (isinstance(hmac_key, str) and len(hmac_key) > 0)
        )
        key_file_str = str(hmac_key_file).strip() if hmac_key_file is not None else ""
        if not isinstance(immutable_page_cache, bool):
            raise MongrelKVValidationError("immutable_page_cache must be a bool")

        if has_inline_key and key_file_str:
            raise MongrelKVValidationError(
                "Specify at most one of --mongrel-kv-hmac-key or --mongrel-kv-hmac-key-file"
            )
        if not dir_str:
            if has_inline_key or key_file_str:
                raise MongrelKVValidationError(
                    "--mongrel-kv-hmac-key and --mongrel-kv-hmac-key-file require "
                    "--enable-mongrel-kv-dir"
                )
            return cls.disabled()

        canonical_dir = os.path.realpath(os.path.expanduser(dir_str))
        if not os.path.isdir(canonical_dir):
            raise MongrelKVSecurityError(
                f"--enable-mongrel-kv-dir does not exist or is not a directory: {dir_str}"
            )

        resolved_key: bytes | None = None
        if key_file_str:
            resolved_key = load_hmac_key_file(os.path.expanduser(key_file_str))
        elif has_inline_key:
            resolved_key = (
                bytes(hmac_key) if isinstance(hmac_key, bytes) else str(hmac_key).encode("utf-8")
            )
            if not resolved_key:
                raise MongrelKVSecurityError("--mongrel-kv-hmac-key must not be empty")

        parsed_crc = (
            _parse_expected_crc32_pin(expected_crc32, field_name="mongrel_kv_crc32")
            if expected_crc32 is not None
            else None
        )
        parsed_sha = (
            _parse_expected_sha256_pin(expected_sha256, field_name="mongrel_kv_sha256")
            if expected_sha256 is not None
            else None
        )

        return cls(
            enabled=True,
            allowed_dir=canonical_dir,
            hmac_key=resolved_key,
            immutable_page_cache=bool(immutable_page_cache),
            digest_cache_max_entries=_parse_nonneg_int_setting(
                digest_cache_max_entries, name="digest_cache_max_entries"
            ),
            digest_cache_max_bytes=_parse_nonneg_int_setting(
                digest_cache_max_bytes, name="digest_cache_max_bytes"
            ),
            immutable_cache_max_entries=_parse_nonneg_int_setting(
                immutable_cache_max_entries, name="immutable_cache_max_entries"
            ),
            immutable_cache_max_bytes=_parse_nonneg_int_setting(
                immutable_cache_max_bytes, name="immutable_cache_max_bytes"
            ),
            hydrated_cache_max_entries=_parse_nonneg_int_setting(
                hydrated_cache_max_entries, name="hydrated_cache_max_entries"
            ),
            hydrated_cache_max_bytes=_parse_nonneg_int_setting(
                hydrated_cache_max_bytes, name="hydrated_cache_max_bytes"
            ),
            expected_crc32=parsed_crc,
            expected_sha256=parsed_sha,
        )

    @classmethod
    def from_args(cls, args: Any) -> MongrelKVServerPolicy:
        if args is None:
            return cls.disabled()
        hc_entries = getattr(args, "mongrel_kv_hydrated_cache_entries", None)
        hc_bytes = getattr(args, "mongrel_kv_hydrated_cache_bytes", None)
        return cls.from_cli(
            enable_dir=getattr(args, "enable_mongrel_kv_dir", None),
            hmac_key=getattr(args, "mongrel_kv_hmac_key", None),
            hmac_key_file=getattr(args, "mongrel_kv_hmac_key_file", None),
            immutable_page_cache=bool(
                getattr(args, "mongrel_kv_immutable_page_cache", False)
            ),
            hydrated_cache_max_entries=(
                _DEFAULT_HYDRATED_CACHE_MAX_ENTRIES if hc_entries is None else hc_entries
            ),
            hydrated_cache_max_bytes=(
                _DEFAULT_HYDRATED_CACHE_MAX_BYTES if hc_bytes is None else hc_bytes
            ),
            expected_crc32=getattr(args, "mongrel_kv_crc32", None),
            expected_sha256=getattr(args, "mongrel_kv_sha256", None),
        )


@dataclass(frozen=True)
class MongrelKVRequestParams:
    """Validated per-request MongrelKV selector."""

    page: str
    pos_offset: int = 0
    expected_crc32: int | None = None
    expected_sha256: str | None = None


@dataclass
class PreparedMongrelKV:
    """Event-loop-validated MongrelKV bundle ready for worker-thread hydration.

    Strictly holds pure-Python / NumPy data — zero MLX arrays or GPU objects.
    """

    request_params: MongrelKVRequestParams
    loaded_page: LoadedMongrelKVPage
    resolved_path: Path
    format_name: str
    injected_tokens: int
    pos_offset: int
    captured_token_origin: int
    cache_salt: str
    rope_overrides: dict[str, Any] = field(default_factory=dict)
    page_cache: Any | None = None
    raw_blob: bytes | None = None
    policy_digest: str = ""
    tenant_id: str = ""
    allowed_dir: str | None = None
    summary: Any | None = None

    @property
    def delta_pos(self) -> int:
        return int(self.pos_offset) - int(self.captured_token_origin)


def _request_field_dict(request: Any) -> dict[str, Any]:
    """Collect declared attributes and Pydantic ``model_extra`` into one dict."""
    if isinstance(request, Mapping):
        return dict(request)
    out: dict[str, Any] = {}
    extra = getattr(request, "model_extra", None)
    if isinstance(extra, Mapping):
        out.update(extra)
    for attr in (
        "mongrel_kv",
        "mongrel_kv_page",
        "mongrel_kv_pages",
        "mongrel_kv_pos_offset",
        "mongrel_kv_crc32",
        "mongrel_kv_sha256",
        "mongrel_kv_expected_crc32",
        "mongrel_kv_expected_sha256",
        "enable_thinking",
        "thinking",
        "reasoning",
        "reasoning_effort",
        "effort",
        "output_config",
        "thinking_budget",
        "thinking_token_budget",
        "max_thinking_tokens",
        "reasoning_budget",
        "budget_tokens",
        "preserve_thinking",
        "chat_template_kwargs",
        "chat_template_args",
        "echo",
        "logprobs",
        "metadata",
    ):
        if hasattr(request, attr):
            val = getattr(request, attr)
            if attr not in out or val is not None:
                out[attr] = val
    return out


def request_has_mongrel_kv_fields(request: Any) -> bool:
    fields = _request_field_dict(request)
    return any(fields.get(k) is not None for k in _MONGRELKV_REQUEST_FIELDS)


def extract_mongrel_kv_request_params(request: Any) -> MongrelKVRequestParams | None:
    """Parse and validate MongrelKV request fields, or return None when absent."""
    fields = _request_field_dict(request)
    raw_obj = fields.get("mongrel_kv")
    raw_page = fields.get("mongrel_kv_page")
    raw_pages = fields.get("mongrel_kv_pages")
    raw_offset = fields.get("mongrel_kv_pos_offset")
    raw_flat_crc = fields.get("mongrel_kv_crc32")
    raw_flat_exp_crc = fields.get("mongrel_kv_expected_crc32")
    raw_flat_sha = fields.get("mongrel_kv_sha256")
    raw_flat_exp_sha = fields.get("mongrel_kv_expected_sha256")
    has_flat = any(
        v is not None
        for v in (
            raw_page,
            raw_offset,
            raw_flat_crc,
            raw_flat_exp_crc,
            raw_flat_sha,
            raw_flat_exp_sha,
        )
    )

    if raw_pages is not None:
        raise MongrelKVValidationError(
            "mongrel_kv_pages (multi-page composition) is not supported; pass a single page"
        )

    if raw_obj is None and not has_flat:
        return None

    if raw_obj is not None and has_flat:
        raise MongrelKVValidationError(
            "Specify either 'mongrel_kv' object or flat 'mongrel_kv_*' fields, not both"
        )

    raw_crc32: Any = None
    raw_sha256: Any = None
    if raw_obj is not None:
        if not isinstance(raw_obj, Mapping):
            raise MongrelKVValidationError("'mongrel_kv' must be a JSON object")
        unknown = sorted(set(raw_obj.keys()) - _ALLOWED_MONGRELKV_OBJECT_KEYS)
        if unknown:
            raise MongrelKVValidationError(
                f"Unknown key(s) in 'mongrel_kv': {', '.join(unknown)}"
            )
        page_val = raw_obj.get("page")
        offset_val = raw_obj.get("pos_offset", 0)
        obj_crc = raw_obj.get("crc32")
        obj_exp_crc = raw_obj.get("expected_crc32")
        if obj_crc is not None and obj_exp_crc is not None:
            raise MongrelKVValidationError(
                "Specify at most one of 'mongrel_kv.crc32' or 'mongrel_kv.expected_crc32'"
            )
        raw_crc32 = obj_exp_crc if obj_exp_crc is not None else obj_crc
        obj_sha = raw_obj.get("sha256")
        obj_exp_sha = raw_obj.get("expected_sha256")
        if obj_sha is not None and obj_exp_sha is not None:
            raise MongrelKVValidationError(
                "Specify at most one of 'mongrel_kv.sha256' or 'mongrel_kv.expected_sha256'"
            )
        raw_sha256 = obj_exp_sha if obj_exp_sha is not None else obj_sha
    else:
        if raw_page is None:
            raise MongrelKVValidationError(
                "Flat 'mongrel_kv_*' options require 'mongrel_kv_page'"
            )
        if raw_flat_crc is not None and raw_flat_exp_crc is not None:
            raise MongrelKVValidationError(
                "Specify at most one of 'mongrel_kv_crc32' or 'mongrel_kv_expected_crc32'"
            )
        if raw_flat_sha is not None and raw_flat_exp_sha is not None:
            raise MongrelKVValidationError(
                "Specify at most one of 'mongrel_kv_sha256' or 'mongrel_kv_expected_sha256'"
            )
        page_val = raw_page
        offset_val = 0 if raw_offset is None else raw_offset
        raw_crc32 = raw_flat_exp_crc if raw_flat_exp_crc is not None else raw_flat_crc
        raw_sha256 = raw_flat_exp_sha if raw_flat_exp_sha is not None else raw_flat_sha

    if not isinstance(page_val, str) or not page_val.strip():
        raise MongrelKVValidationError("MongrelKV page path must be a non-empty string")
    if "\x00" in page_val:
        raise MongrelKVSecurityError("MongrelKV page path must not contain NUL bytes")
    if (
        isinstance(offset_val, bool)
        or not isinstance(offset_val, int)
        or offset_val < 0
        or offset_val > 0xFFFF_FFFF
    ):
        raise MongrelKVValidationError(
            f"MongrelKV pos_offset must be an integer in 0..=4294967295, got {offset_val!r}"
        )
    parsed_crc = (
        _parse_expected_crc32_pin(raw_crc32, field_name="expected_crc32")
        if raw_crc32 is not None
        else None
    )
    parsed_sha = (
        _parse_expected_sha256_pin(raw_sha256, field_name="expected_sha256")
        if raw_sha256 is not None
        else None
    )
    return MongrelKVRequestParams(
        page=page_val.strip(),
        pos_offset=int(offset_val),
        expected_crc32=parsed_crc,
        expected_sha256=parsed_sha,
    )


def _check_thinking_mapping(container: Mapping[str, Any], *, source: str) -> None:
    if "enable_thinking" in container and container["enable_thinking"] is not None:
        val = container["enable_thinking"]
        if not isinstance(val, bool) or val is not False:
            raise MongrelKVCompatibilityError(
                f"MongrelKV requires thinking disabled; rejected {source}.enable_thinking={val!r}"
            )

    if "preserve_thinking" in container and container["preserve_thinking"] is not None:
        val = container["preserve_thinking"]
        if not isinstance(val, bool) or val is not False:
            raise MongrelKVCompatibilityError(
                f"MongrelKV requires thinking disabled; rejected {source}.preserve_thinking={val!r}"
            )

    for effort_key in ("reasoning_effort", "effort"):
        if effort_key in container and container[effort_key] is not None:
            val = container[effort_key]
            if not isinstance(val, str) or val.strip().lower() not in _DISABLED_EFFORT_VALUES:
                raise MongrelKVCompatibilityError(
                    f"MongrelKV requires thinking disabled; rejected {source}.{effort_key}={val!r}"
                )

    if "thinking" in container and container["thinking"] is not None:
        tval = container["thinking"]
        if not isinstance(tval, Mapping):
            raise MongrelKVCompatibilityError(
                f"MongrelKV requires thinking disabled; rejected {source}.thinking={tval!r}"
            )
        ttype = tval.get("type")
        if not isinstance(ttype, str) or ttype.strip().lower() != "disabled":
            raise MongrelKVCompatibilityError(
                f"MongrelKV requires thinking disabled; rejected {source}.thinking.type={ttype!r}"
            )
        for bk in _BUDGET_FIELDS:
            if bk in tval and tval[bk] is not None:
                bval = tval[bk]
                if isinstance(bval, bool) or not isinstance(bval, int) or bval != 0:
                    raise MongrelKVCompatibilityError(
                        f"MongrelKV requires thinking disabled; rejected {source}.thinking.{bk}={bval!r}"
                    )
        extra_tkeys = set(tval.keys()) - {"type", *_BUDGET_FIELDS}
        if extra_tkeys:
            raise MongrelKVCompatibilityError(
                f"MongrelKV rejected unsupported key(s) in {source}.thinking: "
                + ", ".join(sorted(str(k) for k in extra_tkeys))
            )

    if "reasoning" in container and container["reasoning"] is not None:
        rval = container["reasoning"]
        if not isinstance(rval, Mapping):
            raise MongrelKVCompatibilityError(
                f"MongrelKV requires thinking disabled; rejected {source}.reasoning={rval!r}"
            )
        allowed_rkeys = {"effort", "enabled", "summary", "context"}
        extra_rkeys = set(rval.keys()) - allowed_rkeys
        if extra_rkeys:
            raise MongrelKVCompatibilityError(
                f"MongrelKV requires thinking disabled; rejected {source}.reasoning key(s): "
                + ", ".join(sorted(str(k) for k in extra_rkeys))
            )
        if (
            "enabled" in rval
            and rval["enabled"] is not None
            and (not isinstance(rval["enabled"], bool) or rval["enabled"] is not False)
        ):
            raise MongrelKVCompatibilityError(
                f"MongrelKV requires thinking disabled; rejected {source}.reasoning.enabled={rval['enabled']!r}"
            )
        if "effort" in rval and rval["effort"] is not None:
            eff = rval["effort"]
            if not isinstance(eff, str) or eff.strip().lower() not in _DISABLED_EFFORT_VALUES:
                raise MongrelKVCompatibilityError(
                    f"MongrelKV requires thinking disabled; rejected {source}.reasoning.effort={eff!r}"
                )

    if "output_config" in container and container["output_config"] is not None:
        oval = container["output_config"]
        if not isinstance(oval, Mapping):
            raise MongrelKVCompatibilityError(
                f"MongrelKV rejected non-object {source}.output_config={oval!r}"
            )
        if "effort" in oval and oval["effort"] is not None:
            eff = oval["effort"]
            if not isinstance(eff, str) or eff.strip().lower() not in _DISABLED_EFFORT_VALUES:
                raise MongrelKVCompatibilityError(
                    f"MongrelKV requires thinking disabled; rejected {source}.output_config.effort={eff!r}"
                )

    for bk in _BUDGET_FIELDS:
        if bk in container and container[bk] is not None:
            bval = container[bk]
            if isinstance(bval, bool) or not isinstance(bval, int) or bval != 0:
                raise MongrelKVCompatibilityError(
                    f"MongrelKV requires thinking disabled; rejected {source}.{bk}={bval!r}"
                )


def enforce_mongrel_kv_thinking_disabled(
    request: Any,
    *,
    server_args: Any | None = None,
) -> None:
    """Fail closed if any thinking/reasoning control is enabled on a MongrelKV request."""
    fields = _request_field_dict(request)
    _check_thinking_mapping(fields, source="request")

    for kw_key in ("chat_template_kwargs", "chat_template_args"):
        if kw_key in fields and fields[kw_key] is not None:
            kw_val = fields[kw_key]
            if not isinstance(kw_val, dict):
                raise MongrelKVCompatibilityError(
                    f"MongrelKV requires {kw_key} to be a JSON object when provided"
                )
            _check_thinking_mapping(kw_val, source=f"request.{kw_key}")

    if server_args is not None:
        for attr in ("chat_template_kwargs", "chat_template_args"):
            srv_kw = getattr(server_args, attr, None)
            if isinstance(srv_kw, str) and srv_kw.strip():
                try:
                    srv_kw = json.loads(srv_kw)
                except json.JSONDecodeError as exc:
                    raise MongrelKVCompatibilityError(
                        f"Invalid server {attr} JSON: {exc}"
                    ) from exc
            if isinstance(srv_kw, Mapping):
                _check_thinking_mapping(srv_kw, source=f"server.{attr}")


def _part_is_multimodal(part: Any) -> bool:
    if not isinstance(part, Mapping):
        return False
    ptype = str(part.get("type") or "").strip().lower()
    if ptype in _MULTIMODAL_PART_TYPES:
        return True
    for media_key in (
        "image_url",
        "image",
        "input_audio",
        "audio",
        "video",
        "video_url",
        "source",
    ):
        if part.get(media_key) is not None:
            return True
    return bool(ptype != "text" and part.get("media_type") is not None)


def reject_mongrel_kv_multimodal_messages(messages: Sequence[Any] | None) -> None:
    """Reject any multimodal media parts on MongrelKV requests before vision decode."""
    for idx, msg in enumerate(messages or ()):
        content = msg.get("content") if isinstance(msg, Mapping) else getattr(msg, "content", None)
        if isinstance(content, list):
            for p_idx, part in enumerate(content):
                if _part_is_multimodal(part):
                    raise MongrelKVCompatibilityError(
                        f"MongrelKV does not support multimodal content (messages[{idx}].content[{p_idx}])"
                    )
        elif isinstance(content, Mapping) and _part_is_multimodal(content):
            raise MongrelKVCompatibilityError(
                f"MongrelKV does not support multimodal content (messages[{idx}].content)"
            )


def extract_anthropic_system_prompt_strict(system: Any) -> str:
    """Strictly extract Anthropic ``system`` text, failing closed on non-text blocks."""
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for idx, block in enumerate(system):
            if not isinstance(block, Mapping):
                raise MongrelKVValidationError(
                    f"Anthropic system[{idx}] must be a text block object for MongrelKV requests"
                )
            btype = str(block.get("type") or "").strip().lower()
            if btype != "text":
                raise MongrelKVValidationError(
                    f"Anthropic system[{idx}] has non-text type {btype!r}; "
                    "MongrelKV requires text-only system blocks"
                )
            text = block.get("text")
            if not isinstance(text, str):
                raise MongrelKVValidationError(
                    f"Anthropic system[{idx}].text must be a string"
                )
            parts.append(text)
        return "\n".join(parts)
    raise MongrelKVValidationError("Anthropic 'system' must be a string or list of text blocks")


def _messages_to_plain_dicts(messages: Sequence[Any]) -> list[dict[str, Any]]:
    plain: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, Mapping):
            plain.append(dict(msg))
        else:
            plain.append(
                {
                    "role": getattr(msg, "role", None),
                    "content": getattr(msg, "content", None),
                }
            )
    return plain


def _extract_model_config_dict(state: Any) -> dict[str, Any]:
    """Read model config purely in Python (no MLX ops)."""
    runtime = getattr(state, "runtime", None)
    model = getattr(runtime, "model", None) if runtime is not None else None
    candidates = [
        getattr(runtime, "config", None),
        getattr(runtime, "model_config", None),
        getattr(model, "args", None),
        getattr(model, "config", None),
    ]
    lm = getattr(model, "language_model", None) if model is not None else None
    if lm is not None:
        candidates.extend(
            [
                getattr(lm, "args", None),
                getattr(lm, "config", None),
                getattr(getattr(lm, "model", None), "config", None),
            ]
        )
    target = getattr(runtime, "target", None) if runtime is not None else None
    if target is not None:
        candidates.extend(
            [
                getattr(getattr(target, "text_model", None), "config", None),
                getattr(getattr(target, "language_model", None), "args", None),
                getattr(getattr(target, "target_model", None), "args", None),
            ]
        )

    merged: dict[str, Any] = {}
    for cand in candidates:
        if cand is None:
            continue
        if isinstance(cand, Mapping):
            for k, v in cand.items():
                merged.setdefault(k, v)
        elif hasattr(cand, "__dict__"):
            for k, v in vars(cand).items():
                if not k.startswith("_"):
                    merged.setdefault(k, v)
    text_cfg = merged.get("text_config")
    if isinstance(text_cfg, Mapping):
        for k, v in text_cfg.items():
            merged.setdefault(k, v)
    elif text_cfg is not None and hasattr(text_cfg, "__dict__"):
        for k, v in vars(text_cfg).items():
            if not k.startswith("_"):
                merged.setdefault(k, v)

    # Fall back to on-disk config.json if config fields were not attached to the model object.
    model_path = _resolve_state_model_path(state)
    if model_path is not None and not merged.get("num_hidden_layers"):
        cfg_file = model_path / "config.json"
        if cfg_file.is_file():
            try:
                disk_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(disk_cfg, Mapping):
                    for k, v in disk_cfg.items():
                        merged.setdefault(k, v)
                    disk_text = disk_cfg.get("text_config")
                    if isinstance(disk_text, Mapping):
                        for k, v in disk_text.items():
                            merged.setdefault(k, v)
            except (OSError, ValueError):
                pass
    return merged


def _resolve_state_model_path(state: Any) -> Path | None:
    runtime = getattr(state, "runtime", None)
    for raw in (
        getattr(runtime, "model_path", None),
        getattr(getattr(runtime, "config", None), "target_model_path", None),
        getattr(getattr(state, "args", None), "model", None),
    ):
        if raw is not None and str(raw).strip():
            return Path(str(raw).strip())
    return None


def _resolve_rope_config_from_model_cfg(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Extract RoPE metadata from BOTH flat and nested ``rope_parameters``/``rope_scaling``."""
    rope_entry: Mapping[str, Any] = {}
    for container_key in ("rope_parameters", "rope_scaling"):
        val = cfg.get(container_key)
        if not isinstance(val, Mapping):
            continue
        nested_full = val.get("full_attention")
        if isinstance(nested_full, Mapping):
            rope_entry = nested_full
            break
        rope_entry = val
        break

    rope_type_raw = rope_entry.get("rope_type") or rope_entry.get("type") or "default"
    rope_type = str(rope_type_raw).strip().lower()
    rope_theta = rope_entry.get("rope_theta")
    if rope_theta is None:
        rope_theta = cfg.get("rope_theta")
    if rope_theta is None:
        rope_theta = cfg.get("rope_global_base_freq")
    factor = rope_entry.get("factor")
    partial_factor = rope_entry.get("partial_rotary_factor")
    if partial_factor is None:
        partial_factor = cfg.get("partial_rotary_factor")
    def _parse_opt_float(val: Any, name: str) -> float | None:
        if val is None:
            return None
        if isinstance(val, bool):
            raise MongrelKVCompatibilityError(
                f"Invalid boolean RoPE parameter {name}={val!r}"
            )
        try:
            parsed = float(val)
        except (TypeError, ValueError) as exc:
            raise MongrelKVCompatibilityError(
                f"Invalid non-numeric RoPE parameter {name}={val!r}"
            ) from exc
        if not math.isfinite(parsed):
            raise MongrelKVCompatibilityError(
                f"Invalid non-finite RoPE parameter {name}={val!r}"
            )
        return parsed

    ext_factor_val = _parse_opt_float(rope_entry.get("ext_factor"), "ext_factor")
    mscale_val = _parse_opt_float(rope_entry.get("mscale"), "mscale")
    mscale_all_dim_val = _parse_opt_float(
        rope_entry.get("mscale_all_dim"), "mscale_all_dim"
    )
    return {
        "rope_type": rope_type,
        "rope_theta": _parse_opt_float(rope_theta, "rope_theta"),
        "factor": _parse_opt_float(factor, "factor"),
        "partial_rotary_factor": _parse_opt_float(
            partial_factor, "partial_rotary_factor"
        ),
        "k_norm_after_rope": bool(cfg.get("k_norm_after_rope", False)),
        "ext_factor": 0.0 if ext_factor_val is None else ext_factor_val,
        "mscale": 1.0 if mscale_val is None else mscale_val,
        "mscale_all_dim": 1.0 if mscale_all_dim_val is None else mscale_all_dim_val,
        "has_yarn_betas": (
            rope_entry.get("beta_fast") is not None or rope_entry.get("beta_slow") is not None
        ),
    }


def _check_runtime_mode_compatibility(state: Any) -> None:
    """Reject active lossy KV quantization or S-Mode on MongrelKV requests."""
    args = getattr(state, "args", None)
    kv_quant = str(getattr(args, "paged_kv_quantization", "off") or "off").strip().lower()
    if kv_quant != "off":
        raise MongrelKVCompatibilityError(
            f"MongrelKV is incompatible with active paged KV quantization ({kv_quant!r}); "
            "run with --paged-kv-quantization off"
        )
    env_kv_quant = str(os.environ.get("MTPLX_PAGED_KV_QUANTIZATION", "off") or "off").strip().lower()
    if env_kv_quant not in {"", "off", "none", "0", "false"}:
        raise MongrelKVCompatibilityError(
            f"MongrelKV is incompatible with active MTPLX_PAGED_KV_QUANTIZATION={env_kv_quant!r}"
        )

    compute_mode = getattr(state, "compute_mode", None)
    wire_name = str(getattr(compute_mode, "wire_name", "lossless") or "lossless").strip().lower()
    if wire_name != "lossless":
        raise MongrelKVCompatibilityError(
            f"MongrelKV requires lossless compute mode (active compute_mode={wire_name!r})"
        )
    if getattr(state, "smode_runtime_context", None) is not None:
        raise MongrelKVCompatibilityError(
            "MongrelKV is incompatible with active S-Mode runtime context"
        )


def validate_mtplx_mongrelkv_compatibility(
    state: Any,
    loaded: LoadedMongrelKVPage,
    *,
    pos_offset: int,
    captured_token_origin: int,
) -> dict[str, Any]:
    """Pure-Python/NumPy pre-flight check against MTPLX runtime & model geometry.

    Returns any resolved RoPE overrides to pass into worker-thread hydration.
    NEVER touches ``mlx.core`` or allocates Metal/GPU buffers.
    """
    _require_mongrelkv()
    _check_runtime_mode_compatibility(state)

    inner = loaded.page
    cfg = _extract_model_config_dict(state)
    rope_overrides: dict[str, Any] = {}

    if isinstance(inner, MongrelKVPage):
        delta_pos = int(pos_offset) - int(captured_token_origin)
        has_local = (
            any(not l.is_global for l in inner.layers)
            if inner.scope == "generic_global"
            else scope_has_local_layers(inner.scope)
        )
        if (pos_offset > 0 or delta_pos != 0) and has_local:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or RoPE delta is unsupported for MKKV scopes containing "
                "local sliding-window attention layers"
            )
        n_layers = cfg.get("num_hidden_layers")
        if isinstance(n_layers, int) and n_layers > 0:
            for layer in inner.layers:
                if int(layer.layer_id) >= n_layers:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer_id {layer.layer_id} out of range for model with "
                        f"{n_layers} layers"
                    )
        # If the model declares explicit layer_types, verify all global layers are
        # covered, layer is_global symmetry holds, and local SWA layers are either
        # all covered or completely omitted.
        layer_types = cfg.get("layer_types")
        if isinstance(layer_types, (list, tuple)) and layer_types:
            num_shared = cfg.get("num_kv_shared_layers", 0)
            if isinstance(num_shared, int) and 0 < num_shared < len(layer_types):
                owned_layer_types = layer_types[: len(layer_types) - num_shared]
            else:
                owned_layer_types = layer_types
            for layer in inner.layers:
                lid = int(layer.layer_id)
                if lid >= len(owned_layer_types):
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer_id {lid} exceeds model cache-owning layer count "
                        f"{len(owned_layer_types)}"
                    )
                model_is_global = str(owned_layer_types[lid]) == "full_attention"
                if bool(layer.is_global) != model_is_global:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is_global={bool(layer.is_global)} conflicts with "
                        f"model layer_types[{lid}]={owned_layer_types[lid]!r}"
                    )
            page_ids = {int(layer.layer_id) for layer in inner.layers}
            expected_global = {
                idx
                for idx, lt in enumerate(owned_layer_types)
                if str(lt) == "full_attention"
            }
            expected_local = {
                idx
                for idx, lt in enumerate(owned_layer_types)
                if str(lt) != "full_attention"
            }
            if expected_global and not expected_global.issubset(page_ids):
                missing = sorted(expected_global - page_ids)
                raise MongrelKVCompatibilityError(
                    f"MKKV page is missing required global attention layer(s): {missing}"
                )
            covered_local = page_ids & expected_local
            if covered_local and covered_local != expected_local:
                raise MongrelKVCompatibilityError(
                    "MKKV page has partial local SWA layer coverage; local layers must be "
                    "either all covered or omitted"
                )
        n_kv_heads = cfg.get("num_global_key_value_heads") or cfg.get("num_key_value_heads")
        if (
            isinstance(n_kv_heads, int)
            and n_kv_heads > 0
            and int(inner.n_kv_heads) != n_kv_heads
        ):
            raise MongrelKVCompatibilityError(
                f"MKKV n_kv_heads={inner.n_kv_heads} does not match model "
                f"num_key_value_heads={n_kv_heads}"
            )
        global_hd = cfg.get("global_head_dim") or cfg.get("head_dim")
        if isinstance(global_hd, int) and global_hd > 0:
            for layer in inner.layers:
                if layer.is_global and int(layer.head_dim) != global_hd:
                    raise MongrelKVCompatibilityError(
                        f"MKKV global layer {layer.layer_id} head_dim={layer.head_dim} "
                        f"does not match model global_head_dim={global_hd}"
                    )

        rope_info = _resolve_rope_config_from_model_cfg(cfg)
        if delta_pos != 0:
            if rope_info["k_norm_after_rope"]:
                raise MongrelKVCompatibilityError(
                    "Non-zero RoPE rebasing is unsupported for models with k_norm_after_rope"
                )
            if (
                rope_info["ext_factor"] != 0.0
                or rope_info["mscale"] != 1.0
                or rope_info["mscale_all_dim"] != 1.0
                or rope_info["has_yarn_betas"]
            ):
                raise MongrelKVCompatibilityError(
                    "Non-zero RoPE rebasing is unsupported for extended YaRN/mscale RoPE configs"
                )
            rtype = rope_info["rope_type"]
            if rtype not in _SUPPORTED_ROPE_TYPES:
                raise MongrelKVCompatibilityError(
                    f"Unsupported rope_type {rtype!r} for non-zero MongrelKV RoPE rebasing"
                )
            factor = rope_info.get("factor")
            if rtype == "default" and factor is not None and factor != 1.0:
                raise MongrelKVCompatibilityError(
                    f"Unsupported default RoPE factor {factor!r} != 1.0 for non-zero rebasing"
                )
            if rtype == "linear" and (
                factor is None or not math.isfinite(factor) or factor <= 0.0
            ):
                raise MongrelKVCompatibilityError(
                    f"Linear RoPE scaling requires finite factor > 0, got {factor!r}"
                )
        return rope_overrides

    if isinstance(inner, (MHSPPage, CHSPPage)):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for hybrid MHSP/CHSP pages"
            )
        if captured_token_origin != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero captured_token_origin is unsupported for hybrid MHSP/CHSP pages"
            )
        if isinstance(inner, MHSPPage):
            if getattr(inner.header, "enable_thinking", 0):
                raise MongrelKVCompatibilityError(
                    "MHSP page declares enable_thinking=true; MongrelKV requires enable_thinking=false"
                )
            loop_cfg = cfg.get("loop")
            num_loop_passes = cfg.get("num_loop_passes") or cfg.get("loop_count")
            if (
                (isinstance(loop_cfg, Mapping) and bool(loop_cfg.get("active")))
                or (isinstance(num_loop_passes, int) and num_loop_passes > 1)
            ):
                raise MongrelKVCompatibilityError(
                    "MHSP hydration is unsupported on looped Qwen4 architectures with extra loop passes"
                )
            n_layers = cfg.get("num_hidden_layers")
            if (
                isinstance(n_layers, int)
                and n_layers > 0
                and int(inner.header.n_layers) != n_layers
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP n_layers={inner.header.n_layers} does not match model "
                    f"num_hidden_layers={n_layers}"
                )
            n_kv_heads = cfg.get("num_key_value_heads")
            if (
                isinstance(n_kv_heads, int)
                and n_kv_heads > 0
                and int(inner.header.n_kv_heads) != n_kv_heads
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP n_kv_heads={inner.header.n_kv_heads} does not match model "
                    f"num_key_value_heads={n_kv_heads}"
                )
        else:
            n_kv_heads = cfg.get("num_key_value_heads")
            if (
                isinstance(n_kv_heads, int)
                and n_kv_heads > 0
                and int(inner.header.n_kv_heads) != n_kv_heads
            ):
                raise MongrelKVCompatibilityError(
                    f"CHSP n_kv_heads={inner.header.n_kv_heads} does not match model "
                    f"num_key_value_heads={n_kv_heads}"
                )
            pattern = cfg.get("hybrid_override_pattern")
            if isinstance(pattern, str) and pattern:
                m_count = pattern.count("M")
                a_count = pattern.count("*") + pattern.count("A")
                if m_count != int(inner.header.n_mamba) or a_count != int(inner.header.n_attn):
                    raise MongrelKVCompatibilityError(
                        f"CHSP layer counts (mamba={inner.header.n_mamba}, attn={inner.header.n_attn}) "
                        f"do not match model hybrid_override_pattern (M={m_count}, A/*={a_count})"
                    )
        return rope_overrides

    raise MongrelKVValidationError(f"Unsupported MongrelKV page type: {type(inner).__name__}")


def _parse_mkkv_scope8_compat(
    blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
    decode_tensors: bool = True,
    validate_numeric: bool = True,
) -> MongrelKVPage:
    """Parse canonical MKKV v1/v2 scope_id = 8 ('generic_global') pages."""
    import struct as _struct

    from mongrelkv import mkkv as _mk_mkkv
    from mongrelkv import security as _mk_sec

    _resolve_blob = getattr(_mk_sec, "resolve_max_blob_bytes", None)
    _max_blob = int(_resolve_blob()) if callable(_resolve_blob) else int(_mk_sec.MAX_MONGREL_KV_BLOB_BYTES)
    _resolve_decoded = getattr(_mk_sec, "resolve_max_decoded_bytes", None)
    _max_decoded = int(_resolve_decoded()) if callable(_resolve_decoded) else int(_mk_sec.MAX_DECODED_BYTES)
    if len(blob) > _max_blob:
        _hard_max = int(getattr(_mk_sec, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        _hint = (
            f"exceeds hard maximum {_hard_max} bytes"
            if len(blob) > _hard_max
            else f"set MONGRELKV_MAX_BLOB_BYTES to at least {len(blob)} to override"
        )
        raise MongrelKVValidationError(
            f"MKKV blob length {len(blob)} exceeds {_max_blob} bytes ({_hint})"
        )
    if len(blob) < _mk_mkkv.MKKV_HEADER_BYTES:
        raise MongrelKVValidationError("MKKV blob truncated before header")
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = _struct.unpack_from(_mk_mkkv.MKKV_HEADER_FMT, blob, 0)
    if magic != _mk_mkkv.MKKV_MAGIC or scope_id != 8:
        raise MongrelKVValidationError(f"Expected MKKV scope_id=8, got magic={magic!r} scope_id={scope_id}")
    if strict_bolt_geometry:
        raise MongrelKVValidationError(
            "MKKV scope_id 8 ('generic_global') is incompatible with strict_bolt_geometry=True"
        )
    if flags != 0:
        raise MongrelKVValidationError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    if n_tokens == 0 or n_kv_heads == 0 or n_layers < 1 or n_layers > 64:
        raise MongrelKVValidationError(
            f"Invalid MKKV generic_global geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads} n_layers={n_layers}"
        )
    KvQuantKind = _mk_mkkv.KvQuantKind
    if version == _mk_mkkv.MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise MongrelKVValidationError("MKKV v1 group_size mismatch")
        desc_size = _mk_mkkv.MKKV_V1_LAYER_DESC_BYTES
    elif version == _mk_mkkv.MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = KvQuantKind.BF16
        if quant_byte != _mk_mkkv.MKKV_QUANT_MIXED_V2 or group_size != 0:
            raise MongrelKVValidationError("MKKV v2 header quant_id/group_size invalid")
        desc_size = _mk_mkkv.MKKV_V2_LAYER_DESC_BYTES
    else:
        raise MongrelKVValidationError(f"Unsupported MKKV version {version}")

    pos = _mk_mkkv.MKKV_HEADER_BYTES
    mv = memoryview(blob)
    total_decoded = 0
    prev_lid = -1
    specs = []
    for idx in range(n_layers):
        if pos + desc_size > len(blob):
            raise MongrelKVValidationError(f"MKKV truncated layer descriptor at index {idx}")
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = _struct.unpack_from(
                _mk_mkkv.MKKV_V1_LAYER_DESC_FMT, blob, pos
            )
            if is_glob_b != 1 or res != 0:
                raise MongrelKVValidationError(
                    f"MKKV v1 generic_global layer {lid} requires is_global=1 and reserved=0"
                )
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = _struct.unpack_from(
                _mk_mkkv.MKKV_V2_LAYER_DESC_FMT, blob, pos
            )
            lq = KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size or res0 != 0 or res1 != 0:
                raise MongrelKVValidationError(f"MKKV v2 layer {lid} invalid group_size or reserved bytes")
        pos += desc_size
        if lid <= prev_lid:
            raise MongrelKVValidationError(
                f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly ascending after {prev_lid}"
            )
        prev_lid = lid
        exp_dlen, exp_slen = _mk_mkkv._expected_mkkv_layer_lengths(lq, n_tokens, n_kv_heads, hd)
        if k_len != exp_dlen or v_len != exp_dlen or ks_len != exp_slen or vs_len != exp_slen:
            raise MongrelKVValidationError(f"MKKV layer {lid} payload/scale byte length mismatch")
        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(blob):
            raise MongrelKVValidationError(f"MKKV layer {lid} truncated payload")
        total_decoded += n_tokens * n_kv_heads * hd * 8
        k_s = pos
        v_s = k_s + k_len
        ks_s = v_s + v_len
        vs_s = ks_s + ks_len
        pos = vs_s + vs_len
        specs.append((lid, hd, lq, k_s, k_len, v_s, v_len, ks_s, ks_len, vs_s, vs_len))
    if pos != len(blob):
        raise MongrelKVValidationError("MKKV trailing bytes after payload")
    if total_decoded > _max_decoded:
        _hard_max = int(getattr(_mk_sec, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        _hint = (
            f"exceeds hard maximum {_hard_max} bytes"
            if total_decoded > _hard_max
            else f"set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded} to override"
        )
        raise MongrelKVValidationError(
            f"MKKV decoded FP32 size {total_decoded} exceeds {_max_decoded} bytes ({_hint})"
        )

    layers = []
    for lid, hd, lq, k_s, k_len, v_s, v_len, ks_s, ks_len, vs_s, vs_len in specs:
        shape = (n_tokens, n_kv_heads, hd)
        k_view = mv[k_s : k_s + k_len]
        v_view = mv[v_s : v_s + v_len]
        ks_view = mv[ks_s : ks_s + ks_len]
        vs_view = mv[vs_s : vs_s + vs_len]
        if decode_tensors:
            k_arr = _mk_mkkv.dequantize_mkkv_tensor(k_view, ks_view, lq, shape)
            v_arr = _mk_mkkv.dequantize_mkkv_tensor(v_view, vs_view, lq, shape)
        else:
            if validate_numeric:
                _mk_mkkv.validate_mkkv_tensor_bytes(k_view, ks_view, lq, shape)
                _mk_mkkv.validate_mkkv_tensor_bytes(v_view, vs_view, lq, shape)
            k_arr = None
            v_arr = None
        layers.append(
            _mk_mkkv.MongrelKVLayer(
                layer_id=lid,
                head_dim=hd,
                is_global=True,
                quant=lq,
                k=k_arr,
                v=v_arr,
                k_data=k_view,
                v_data=v_view,
                k_scales_f16=ks_view,
                v_scales_f16=vs_view,
            )
        )
    return _mk_mkkv.MongrelKVPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope="generic_global",
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
    )


def _read_confined_bundle_compat(
    path: str | Path,
    *,
    allowed_dir: str | Path | None = None,
) -> tuple[bytes, bytes | None, bytes | None, Path]:
    """Confined dirfd-pinned bundle reader matching canonical ``mongrelkv.security``."""
    from mongrelkv import security as _mk_sec

    _resolve_blob = getattr(_mk_sec, "resolve_max_blob_bytes", None)
    _max_blob = int(_resolve_blob()) if callable(_resolve_blob) else int(_mk_sec.MAX_MONGREL_KV_BLOB_BYTES)
    raw_manifest: bytes | None = None
    raw_sidecar_bytes: bytes | None = None
    if allowed_dir is not None:
        parent_fd, leaf, resolved = _mk_sec._open_confined_parent_dirfd(
            allowed_dir, str(path)
        )
        try:
            page_bytes = _mk_sec._read_confined_leaf(
                parent_fd,
                leaf,
                _max_blob,
                str(path),
                optional=False,
            )
            assert page_bytes is not None
            stem = Path(leaf).stem
            raw_sidecar_bytes = _mk_sec._read_confined_leaf(
                parent_fd,
                f"{stem}.raw",
                _max_blob,
                f"{stem}.raw",
                optional=True,
            )
            raw_manifest = _mk_sec._read_confined_leaf(
                parent_fd,
                f"{stem}.manifest.json",
                _mk_sec.MAX_MANIFEST_BYTES,
                f"{stem}.manifest.json",
                optional=True,
            )
            if raw_manifest is None:
                raw_manifest = _mk_sec._read_confined_leaf(
                    parent_fd,
                    f"{leaf}.manifest.json",
                    _mk_sec.MAX_MANIFEST_BYTES,
                    f"{leaf}.manifest.json",
                    optional=True,
                )
        finally:
            os.close(parent_fd)
        return page_bytes, raw_manifest, raw_sidecar_bytes, resolved

    resolved = Path(path)
    try:
        st = os.lstat(resolved)
    except OSError as exc:
        raise MongrelKVValidationError(f"MongrelKV page not found: {path}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked file: {path}")
    page_bytes = _mk_sec._read_bounded_regular_file(
        resolved, _max_blob
    )
    mpath, rpath = _mk_sec._discover_sidecar_manifest(resolved)
    if mpath is not None:
        try:
            mst = os.lstat(mpath)
        except OSError as exc:
            raise MongrelKVSecurityError(f"Sidecar manifest not found: {mpath}") from exc
        if stat.S_ISLNK(mst.st_mode):
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked sidecar manifest: {mpath}"
            )
        raw_manifest = _mk_sec._read_bounded_regular_file(
            mpath, _mk_sec.MAX_MANIFEST_BYTES
        )
    if rpath is not None:
        try:
            rst = os.lstat(rpath)
        except OSError as exc:
            raise MongrelKVSecurityError(f"Sidecar .raw file not found: {rpath}") from exc
        if stat.S_ISLNK(rst.st_mode):
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked sidecar .raw file: {rpath}"
            )
        raw_sidecar_bytes = _mk_sec._read_bounded_regular_file(
            rpath, _max_blob
        )
    return page_bytes, raw_manifest, raw_sidecar_bytes, resolved


def _load_mongrelkv_page_compat(
    path: str | Path,
    *,
    allowed_dir: str | Path | None = None,
    hmac_key: bytes | None = None,
    expected_crc32: int | str | None = None,
    expected_sha256: str | None = None,
    require_manifest: bool = False,
    require_checksum: bool = False,
    strict_bolt_geometry: bool = False,
    decode_tensors: bool = False,
    decode_recurrent_states: bool = False,
    validate_numeric: bool = True,
) -> LoadedMongrelKVPage:
    """Load and verify a MongrelKV page, supporting canonical scope_id=8 ('generic_global')."""
    load_kw: dict[str, Any] = {
        "allowed_dir": allowed_dir,
        "hmac_key": hmac_key,
        "expected_crc32": expected_crc32,
        "expected_sha256": expected_sha256,
        "require_manifest": require_manifest,
        "require_checksum": require_checksum,
        "strict_bolt_geometry": strict_bolt_geometry,
    }
    try:
        sig = inspect.signature(load_mongrelkv_page)
        if "decode_tensors" in sig.parameters:
            load_kw["decode_tensors"] = decode_tensors
        if "decode_recurrent_states" in sig.parameters:
            load_kw["decode_recurrent_states"] = decode_recurrent_states
        if "validate_numeric" in sig.parameters:
            load_kw["validate_numeric"] = validate_numeric
    except (TypeError, ValueError):
        pass
    try:
        return load_mongrelkv_page(path, **load_kw)
    except MongrelKVValidationError as exc:
        if "Unknown MKKV scope_id 8" not in str(exc):
            raise
    from mongrelkv import security as _mk_sec

    page_bytes, manifest_bytes, raw_sidecar_bytes, resolved = (
        _read_confined_bundle_compat(path, allowed_dir=allowed_dir)
    )
    if len(page_bytes) < 20 or page_bytes[:4] != b"MKKV" or page_bytes[6] != 8:
        raise MongrelKVValidationError("Unexpected MKKV scope_id=8 fallback invocation")
    page = _parse_mkkv_scope8_compat(
        page_bytes,
        strict_bolt_geometry=strict_bolt_geometry,
        decode_tensors=decode_tensors,
        validate_numeric=validate_numeric,
    )
    manifest = None
    if manifest_bytes is not None:
        manifest = _mk_sec.parse_strict_json_object(manifest_bytes, "manifest")
    blob_sha256, blob_crc32 = _mk_sec.verify_page_security(
        page_bytes,
        page,
        manifest=manifest,
        raw_sidecar_bytes=raw_sidecar_bytes,
        expected_crc32=expected_crc32,
        expected_sha256=expected_sha256,
        hmac_key=hmac_key,
        require_manifest=require_manifest,
        require_checksum=require_checksum,
    )
    return LoadedMongrelKVPage(
        page=page,
        sha256=blob_sha256,
        crc32=blob_crc32,
        nbytes=len(page_bytes),
        manifest=manifest,
        source_path=resolved,
    )


_MTPLX_CACHE_LOCK = threading.Lock()


def get_mtplx_mongrel_kv_cache(state: Any) -> Any | None:
    """Return or lazily construct the server-scoped ``MongrelKVPageCache`` on ``state``.

    Uses zero MLX array operations so it is safe to call from the asyncio event loop.
    """
    existing = getattr(state, "mongrel_kv_cache", None)
    if existing is not None:
        return existing
    if not MONGRELKV_AVAILABLE:
        return None
    try:
        hydrate_mod = _load_mongrelkv_mlx_hydrate()
    except MongrelKVError:
        return None
    cache_cls = getattr(hydrate_mod, "MongrelKVPageCache", None)
    if cache_cls is None:
        return None
    policy = getattr(state, "mongrel_kv_policy", None)
    if policy is None:
        policy = MongrelKVServerPolicy.from_args(getattr(state, "args", None))
    with _MTPLX_CACHE_LOCK:
        existing = getattr(state, "mongrel_kv_cache", None)
        if existing is not None:
            return existing
        cache = cache_cls(
            immutable_page_cache=bool(getattr(policy, "immutable_page_cache", False)),
            digest_cache_max_entries=int(
                getattr(policy, "digest_cache_max_entries", _DEFAULT_DIGEST_CACHE_MAX_ENTRIES)
            ),
            digest_cache_max_bytes=int(
                getattr(policy, "digest_cache_max_bytes", _DEFAULT_DIGEST_CACHE_MAX_BYTES)
            ),
            immutable_cache_max_entries=int(
                getattr(policy, "immutable_cache_max_entries", _DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES)
            ),
            immutable_cache_max_bytes=int(
                getattr(policy, "immutable_cache_max_bytes", _DEFAULT_IMMUTABLE_CACHE_MAX_BYTES)
            ),
            hydrated_cache_max_entries=int(
                getattr(policy, "hydrated_cache_max_entries", _DEFAULT_HYDRATED_CACHE_MAX_ENTRIES)
            ),
            hydrated_cache_max_bytes=int(
                getattr(policy, "hydrated_cache_max_bytes", _DEFAULT_HYDRATED_CACHE_MAX_BYTES)
            ),
        )
        try:
            state.mongrel_kv_cache = cache
        except (AttributeError, TypeError):
            pass
        return cache


def invalidate_mtplx_mongrel_kv_caches(state: Any) -> None:
    """Clear digest, immutable path, and hydrated MLX caches attached to ``state``."""
    cache = getattr(state, "mongrel_kv_cache", None)
    if cache is not None:
        cache.clear()


def invalidate_mtplx_immutable_page_cache(state: Any) -> int:
    """Bump generation and clear the opt-in immutable path cache on ``state``."""
    cache = getattr(state, "mongrel_kv_cache", None)
    if cache is None:
        return 0
    return int(cache.invalidate_immutable_page_cache())


def invalidate_mtplx_hydrated_cache(state: Any) -> int:
    """Bump generation and clear the bounded hydrated MLX array cache on ``state``."""
    cache = getattr(state, "mongrel_kv_cache", None)
    if cache is None:
        return 0
    return int(cache.invalidate_hydrated_cache())


def warmup_mtplx_mongrel_kv_mlx(
    *,
    dtypes: Sequence[Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Warm up MLX MongrelKV dequantization ops on tiny synthetic shapes at startup.

    Delegates to canonical ``mongrelkv_mlx.hydrate.warmup_mongrelkv_mlx`` when
    available, with a local MLX fallback so Req 0 does not incur Metal/MLX JIT
    compile latency. Must run on the model worker thread, never the asyncio loop.
    """
    if not MONGRELKV_AVAILABLE:
        return {"mlx_available": False, "warmed": False, "dtypes": [], "kernels": []}
    hydrate_mod = _load_mongrelkv_mlx_hydrate()
    canonical_warmup = getattr(hydrate_mod, "warmup_mongrelkv_mlx", None)
    if callable(canonical_warmup):
        return dict(canonical_warmup(dtypes=dtypes, force=force))
    try:
        import mlx.core as mx
    except ImportError:
        return {"mlx_available": False, "warmed": False, "dtypes": [], "kernels": []}
    target_dtypes = (
        tuple(dtypes) if dtypes is not None else (mx.bfloat16, mx.float16, mx.float32)
    )
    q = mx.zeros((1, 32), dtype=mx.int8)
    s = mx.full((1, 1), 0x3C00, dtype=mx.uint16).view(mx.float16)
    out = q.astype(mx.float32) * s.astype(mx.float32)
    evals = [out] + [out.astype(dt) for dt in target_dtypes if dt != mx.float32]
    mx.eval(*evals)
    return {
        "mlx_available": True,
        "warmed": True,
        "dtypes": [str(dt) for dt in target_dtypes],
        "kernels": ["fallback_dequant"],
    }


def _manifest_get(manifest: Any, key: str, default: Any = None) -> Any:
    if manifest is None:
        return default
    if isinstance(manifest, Mapping):
        return manifest.get(key, default)
    return getattr(manifest, key, default)


def _resolve_captured_token_origin(loaded: LoadedMongrelKVPage) -> int:
    manifest = getattr(loaded, "manifest", None)
    if manifest is None:
        return 0
    raw = _manifest_get(manifest, "captured_token_origin")
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise MongrelKVValidationError(
            f"Manifest captured_token_origin must be an integer >= 0, got {raw!r}"
        )
    return int(raw)


def _page_injected_tokens(loaded: LoadedMongrelKVPage) -> int:
    inner = loaded.page
    if isinstance(inner, MongrelKVPage):
        return int(inner.n_tokens)
    return int(inner.envelope.n_pos)


def _page_format_name(loaded: LoadedMongrelKVPage) -> str:
    inner = loaded.page
    if isinstance(inner, MongrelKVPage):
        return "mkkv"
    if isinstance(inner, MHSPPage):
        return "mhsp"
    if isinstance(inner, CHSPPage):
        return "chsp"
    return "unknown"


def _resolve_effective_pin_crc32(
    policy: MongrelKVServerPolicy, params: MongrelKVRequestParams
) -> int | None:
    srv_crc = getattr(policy, "expected_crc32", None)
    req_crc = params.expected_crc32
    if srv_crc is not None and req_crc is not None and int(srv_crc) != int(req_crc):
        raise MongrelKVSecurityError(
            f"Request expected_crc32 (0x{req_crc:08x}) conflicts with server policy "
            f"(0x{int(srv_crc):08x})"
        )
    return req_crc if req_crc is not None else srv_crc


def _resolve_effective_pin_sha256(
    policy: MongrelKVServerPolicy, params: MongrelKVRequestParams
) -> str | None:
    srv_sha = getattr(policy, "expected_sha256", None)
    req_sha = params.expected_sha256
    if srv_sha is not None and req_sha is not None:
        if not hmac.compare_digest(str(srv_sha).lower(), str(req_sha).lower()):
            raise MongrelKVSecurityError(
                "Request expected_sha256 conflicts with server policy"
            )
    return req_sha if req_sha is not None else srv_sha


def prepare_route_mongrel_kv(
    state: Any,
    request: Any,
    *,
    endpoint: str,
    messages: Sequence[Any] | None = None,
    raw_anthropic_system: Any = None,
    has_raw_anthropic_system: bool = False,
    tenant_id: str | None = None,
) -> PreparedMongrelKV | None:
    """Complete pure-Python/NumPy pre-flight for a server route (zero MLX ops).

    Returns ``None`` immediately if the request carries no MongrelKV fields.
    Raises ``MongrelKVError`` (caller maps to HTTP 400 before streaming begins)
    on any security, validation, or compatibility failure.
    """
    params = extract_mongrel_kv_request_params(request)
    if params is None:
        return None

    _require_mongrelkv()
    policy = getattr(state, "mongrel_kv_policy", None)
    if policy is None:
        policy = MongrelKVServerPolicy.from_args(getattr(state, "args", None))
    if not getattr(policy, "enabled", False) or not getattr(policy, "allowed_dir", None):
        raise MongrelKVSecurityError(
            "MongrelKV page injection is disabled on this server; start with "
            "--enable-mongrel-kv-dir <DIR> to opt in"
        )

    if endpoint == "responses":
        raise MongrelKVCompatibilityError(
            "MongrelKV page injection is not supported on /v1/responses; "
            "use /v1/chat/completions, /v1/messages, or /v1/completions"
        )

    if endpoint == "completions":
        fields = _request_field_dict(request)
        if bool(fields.get("echo")) and fields.get("logprobs") is not None:
            raise MongrelKVCompatibilityError(
                "MongrelKV is not supported with /v1/completions echo+logprobs prompt scoring"
            )

    enforce_mongrel_kv_thinking_disabled(request, server_args=getattr(state, "args", None))
    reject_mongrel_kv_multimodal_messages(messages)

    effective_system_prompt: str | None = None
    if endpoint == "messages" and has_raw_anthropic_system:
        effective_system_prompt = extract_anthropic_system_prompt_strict(raw_anthropic_system)
    elif endpoint in {"chat", "messages"}:
        plain_msgs = _messages_to_plain_dicts(messages or ())
        effective_system_prompt = extract_chat_system_prompt(plain_msgs)

    hmac_key = policy.hmac_key
    effective_crc32 = _resolve_effective_pin_crc32(policy, params)
    effective_sha256 = _resolve_effective_pin_sha256(policy, params)
    tenant_str = str(tenant_id or "")

    page_cache = get_mtplx_mongrel_kv_cache(state)
    raw_blob: bytes | None = None
    policy_digest = ""
    summary: Any | None = None

    if page_cache is not None:
        try:
            summary, raw_blob, policy_digest = page_cache.load_verified_summary(
                params.page,
                tenant_id=tenant_str,
                allowed_dir=policy.allowed_dir,
                expected_crc32=effective_crc32,
                expected_sha256=effective_sha256,
                hmac_key=hmac_key,
                require_manifest=hmac_key is not None,
                require_checksum=hmac_key is not None,
            )
            loaded = summary.to_loaded_page()
        except MongrelKVValidationError as exc:
            if "Unknown MKKV scope_id 8" not in str(exc):
                raise
            page_cache = None
            loaded = _load_mongrelkv_page_compat(
                params.page,
                allowed_dir=policy.allowed_dir,
                hmac_key=hmac_key,
                expected_crc32=effective_crc32,
                expected_sha256=effective_sha256,
                require_manifest=hmac_key is not None,
                require_checksum=hmac_key is not None,
                decode_tensors=False,
                decode_recurrent_states=False,
                validate_numeric=True,
            )
    else:
        loaded = _load_mongrelkv_page_compat(
            params.page,
            allowed_dir=policy.allowed_dir,
            hmac_key=hmac_key,
            expected_crc32=effective_crc32,
            expected_sha256=effective_sha256,
            require_manifest=hmac_key is not None,
            require_checksum=hmac_key is not None,
            decode_tensors=False,
            decode_recurrent_states=False,
            validate_numeric=True,
        )

    resolved_path = loaded.source_path if loaded.source_path is not None else Path(params.page)

    manifest = getattr(loaded, "manifest", None)
    manifest_et = _manifest_get(manifest, "enable_thinking")
    if manifest_et is not None and (not isinstance(manifest_et, bool) or manifest_et is not False):
        raise MongrelKVCompatibilityError(
            f"MongrelKV manifest declares enable_thinking={manifest_et!r}; "
            "serving requires enable_thinking=false"
        )

    manifest_sys_sha = _manifest_get(manifest, "system_prompt_sha256")
    if endpoint == "completions":
        if manifest_sys_sha is not None:
            raise MongrelKVSecurityError(
                "Pages bound to system_prompt_sha256 cannot be served on /v1/completions "
                "(no trusted system-prompt channel); use /v1/chat/completions or /v1/messages"
            )
    else:
        verify_effective_system_prompt(loaded, effective_system_prompt or "")

    model_path = _resolve_state_model_path(state)
    if model_path is not None:
        verify_local_model_base_fingerprint(loaded, model_path)

    captured_origin = _resolve_captured_token_origin(loaded)
    rope_overrides = validate_mtplx_mongrelkv_compatibility(
        state,
        loaded,
        pos_offset=params.pos_offset,
        captured_token_origin=captured_origin,
    )

    base_fp_obj = _manifest_get(manifest, "base_fingerprint")
    base_fp_hex = _manifest_get(base_fp_obj, "vo_basis_sha256")
    cache_salt = compute_prefix_cache_isolation_salt(
        tenant_str,
        [loaded.sha256],
        pos_offset=params.pos_offset,
        system_prompt_sha256=manifest_sys_sha,
        base_fingerprint=base_fp_hex,
    )

    return PreparedMongrelKV(
        request_params=params,
        loaded_page=loaded,
        resolved_path=resolved_path,
        format_name=_page_format_name(loaded),
        injected_tokens=_page_injected_tokens(loaded),
        pos_offset=params.pos_offset,
        captured_token_origin=captured_origin,
        cache_salt=cache_salt,
        rope_overrides=rope_overrides,
        page_cache=page_cache,
        raw_blob=raw_blob,
        policy_digest=policy_digest,
        tenant_id=tenant_str,
        allowed_dir=policy.allowed_dir,
        summary=summary,
    )


def _clear_expired_prewindow_swa_caches(
    cache: Sequence[Any],
    *,
    injected_tokens: int,
    pos_offset: int,
) -> None:
    """Defense-in-depth reset of SWA RotatingKVCache entries expired by injected page span."""
    if pos_offset <= 0 or injected_tokens <= 0:
        return
    from mlx_lm.models.cache import RotatingKVCache

    for layer_cache in cache:
        if layer_cache is None:
            continue
        is_rotating = isinstance(layer_cache, RotatingKVCache) or (
            hasattr(layer_cache, "max_size") and hasattr(layer_cache, "offset")
        )
        if is_rotating:
            max_size = getattr(layer_cache, "max_size", None)
            if isinstance(max_size, int) and max_size > 0 and injected_tokens >= max_size:
                layer_cache.keys = None
                layer_cache.values = None
                layer_cache.offset = 0
                if hasattr(layer_cache, "_idx"):
                    layer_cache._idx = 0
                if hasattr(layer_cache, "_last_update"):
                    layer_cache._last_update = None


def hydrate_mtplx_prompt_cache(
    model: Any,
    prompt_ids: Sequence[int],
    prepared: PreparedMongrelKV,
    *,
    prebuilt_cache: list[Any] | None = None,
    prefix_prefill_fn: Callable[[list[int], list[Any]], None] | None = None,
    prefill_step_size: int = 2048,
    dtype: Any | None = None,
) -> tuple[list[Any], list[int], Any]:
    """Hydrate ``prepared`` into a fresh MLX prompt cache on the worker thread.

    Delegates all binary dequantization, FP64 RoPE rebasing, and cache population
    to canonical ``mongrelkv_mlx.hydrate`` using bounded hydrated MLX caching.
    """
    hydrate_mod = _load_mongrelkv_mlx_hydrate()
    tokens = [int(t) for t in prompt_ids]
    pos_offset = int(prepared.pos_offset)
    origin = int(prepared.captured_token_origin)
    if pos_offset > 0 and len(tokens) <= pos_offset:
        raise MongrelKVValidationError(
            f"Prompt token length ({len(tokens)}) must exceed pos_offset ({pos_offset}) "
            "to leave at least 1 continuation token"
        )
    if not tokens:
        raise MongrelKVValidationError("prompt_ids must not be empty for MongrelKV hydration")

    rope_kw: dict[str, Any] = {}
    if "rope_base" in prepared.rope_overrides:
        rope_kw["rope_base"] = prepared.rope_overrides["rope_base"]
    if "rope_type" in prepared.rope_overrides:
        rope_kw["rope_type"] = prepared.rope_overrides["rope_type"]
    if "rope_dim" in prepared.rope_overrides:
        rope_kw["rope_dim"] = prepared.rope_overrides["rope_dim"]

    cache_kw: dict[str, Any] = {}
    target_fn = (
        hydrate_mod.hydrate_prompt_cache
        if prebuilt_cache is not None
        else hydrate_mod.prepare_and_hydrate_prompt_cache
    )
    try:
        target_params = inspect.signature(target_fn).parameters
    except (TypeError, ValueError):
        target_params = {}
    if "page_cache" in target_params and prepared.page_cache is not None:
        cache_kw["page_cache"] = prepared.page_cache
        cache_kw["raw_blob"] = prepared.raw_blob
        if prepared.raw_blob is None and prepared.summary is not None:
            _pc = prepared.page_cache
            _pg = prepared.request_params.page
            _sm = prepared.summary
            _ad = prepared.allowed_dir
            cache_kw["raw_blob_loader"] = lambda: _pc.load_pinned_blob(
                _pg, _sm, allowed_dir=_ad
            )
        cache_kw["tenant_id"] = prepared.tenant_id
        cache_kw["policy_digest"] = prepared.policy_digest
        cache_kw["model_key"] = id(model) if model is not None else None
    elif (
        "raw_blob" in target_params
        and prepared.raw_blob is not None
    ):
        cache_kw["raw_blob"] = prepared.raw_blob

    if prebuilt_cache is not None:
        cache = prebuilt_cache
        if pos_offset > 0:
            prefix = tokens[:pos_offset]
            if prefix_prefill_fn is not None:
                prefix_prefill_fn(prefix, cache)
            else:
                import mlx.core as mx

                step = max(1, int(prefill_step_size))
                y = mx.array(prefix, dtype=mx.int32)
                for start in range(0, len(prefix), step):
                    chunk = y[start : start + step]
                    model(chunk[None], cache=cache)
                    mx.eval([c.state for c in cache])
            continuation = tokens[pos_offset:]
        else:
            continuation = tokens
        hydration = hydrate_mod.hydrate_prompt_cache(
            model,
            cache,
            prepared.loaded_page,
            pos_offset=pos_offset,
            captured_token_origin=origin,
            dtype=dtype,
            _allow_verified_prefilled_swa=(pos_offset > 0),
            **rope_kw,
            **cache_kw,
        )
    else:
        cache, continuation, hydration = hydrate_mod.prepare_and_hydrate_prompt_cache(
            model,
            tokens,
            prepared.loaded_page,
            pos_offset=pos_offset,
            captured_token_origin=origin,
            prefill_step_size=prefill_step_size,
            dtype=dtype,
            **rope_kw,
            **cache_kw,
        )

    if prepared.format_name == "mkkv":
        _clear_expired_prewindow_swa_caches(
            cache,
            injected_tokens=int(hydration.n_tokens),
            pos_offset=pos_offset,
        )

    return cache, continuation, hydration
