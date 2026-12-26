"""Hugging Face model resolution and local cache helpers."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import importlib
import json
import os
import random
import re
import secrets
import shutil
import socket
import ssl
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable, Iterator
from urllib.parse import urlsplit, urlunsplit

from mtplx import range_download
from mtplx.artifacts import _hf_repo_id_from_ref
from mtplx.system_trust import use_system_trust_store
from mtplx.models.laguna_config import (
    LAGUNA_S_2_1_REPO_ID,
    LAGUNA_S_2_1_REPO_BYTES,
    LAGUNA_S_2_1_REQUIRED_FILES,
    LAGUNA_S_2_1_REVISION,
    laguna_s_2_1_artifact_integrity_errors,
)


DEFAULT_MODEL_CACHE = Path("~/.mtplx/models").expanduser()
DownloadProgressCallback = Callable[[dict[str, Any]], None]
REQUIRED_MTPLX_MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors.index.json",
    "mtplx_runtime.json",
)
MTP_SIDECAR_FALLBACKS = (
    "mtp.safetensors",
    "mtp/weights.safetensors",
    "model-mtp.safetensors",
)
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
DEFAULT_DOWNLOAD_MAX_RETRIES = 8
DEFAULT_RETRY_BASE_DELAY_S = 1.0
DEFAULT_RETRY_MAX_DELAY_S = 30.0
DEFAULT_RETRY_AFTER_CAP_S = 60.0
RETRYABLE_HTTP_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_SIGNED_REDIRECT_403_MAX_REFRESHES = 1
_CANCEL_WAIT_SLICE_S = 0.2
_URL_WITH_QUERY_RE = re.compile(r"(https?://[^\s\"'<>?#]+)\?[^\s\"'<>#]*")
_URL_USERINFO_RE = re.compile(r"(https?://)[^\s/@\"'<>]+@")
_BEARER_TOKEN_RE = re.compile(r"(?i)\b(authorization\s*[:=]\s*bearer\s+|bearer\s+)[A-Za-z0-9._\-~+/]+=*")
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+|\*)/(\d+|\*)$", re.IGNORECASE)
_SHARD_PAIR_RE = re.compile(r"^(\d+)-of-(\d+)$")
_NGRAM_LAYER_SHARD_RE = re.compile(r"^(\d+)-shard-(.+)$")
_SIGNED_QUERY_MARKERS = (
    "x-amz-",
    "signature=",
    "sig=",
    "expires=",
    "x-goog-",
    "token=",
    "policy=",
    "key-pair-id=",
)
_TRANSIENT_ERRNOS = frozenset(
    code
    for name in (
        "ECONNRESET",
        "ECONNABORTED",
        "EPIPE",
        "ETIMEDOUT",
        "ENETDOWN",
        "ENETUNREACH",
        "EHOSTUNREACH",
        "ECONNREFUSED",
        "EAGAIN",
    )
    if (code := getattr(errno, name, None)) is not None
)
_PERMANENT_ERRNOS = frozenset(
    code
    for name in ("ENOSPC", "EDQUOT", "EACCES", "EPERM", "EROFS")
    if (code := getattr(errno, name, None)) is not None
)
_RETRYABLE_EXC_CLASS_NAMES = frozenset(
    {
        "TimeoutException",
        "ReadTimeout",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "NetworkError",
        "ReadError",
        "WriteError",
        "ConnectError",
        "RemoteProtocolError",
        "LocalProtocolError",
        "ProtocolError",
        "ChunkedEncodingError",
        "IncompleteRead",
        "RemoteDisconnected",
        "ConnectionError",
        "ConnectTimeoutError",
        "ReadTimeoutError",
        "MaxRetryError",
        "SSLEOFError",
    }
)
SOURCE_MARKER_FILE = ".mtplx-source.json"
#: Written for the duration of a pull: which blob each file is fetched from.
TRANSFER_MARKER_FILE = ".mtplx-transfer.json"
_COMMIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "tekken.json",
)


def _is_commit_sha(value: str | None) -> bool:
    return isinstance(value, str) and bool(_COMMIT_SHA_RE.fullmatch(value.strip()))


def _is_nonzero_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


_SAFETENSORS_MAX_HEADER_BYTES = 100 * 1024 * 1024


def _safetensors_file_has_valid_header(
    path: Path,
    *,
    required_keys: Iterable[str] = (),
) -> bool:
    """Fast O(1) validation of a ``.safetensors`` 8-byte prefix + JSON header."""
    try:
        if not path.is_file():
            return False
        file_size = path.stat().st_size
        if file_size < 8:
            return False
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return False
            header_len = int.from_bytes(prefix, "little")
            if header_len <= 0 or header_len > _SAFETENSORS_MAX_HEADER_BYTES:
                return False
            header_end = 8 + header_len
            if header_end > file_size:
                return False
            raw_header = handle.read(header_len)
            if len(raw_header) != header_len:
                return False
        header = json.loads(raw_header.decode("utf-8"))
        if not isinstance(header, dict):
            return False
        payload_size = file_size - header_end
        for tensor_name, meta in header.items():
            if tensor_name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                return False
            dtype = meta.get("dtype")
            shape = meta.get("shape")
            offsets = meta.get("data_offsets")
            if (
                not isinstance(dtype, str)
                or not dtype
                or not isinstance(shape, list)
                or not isinstance(offsets, list)
                or len(offsets) != 2
            ):
                return False
            start, end = offsets
            if (
                isinstance(start, bool)
                or isinstance(end, bool)
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end < start
                or end > payload_size
            ):
                return False
        for key in required_keys:
            if key == "__metadata__" or key not in header:
                return False
        return True
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
        return False


def _optional_drafter_dir_has_valid_weights(directory: Path) -> bool:
    """Return True iff every required ``.safetensors`` weight file has a valid header."""
    if not directory.is_dir():
        return False
    index_path = directory / "model.safetensors.index.json"
    if index_path.exists() or index_path.is_symlink():
        data = _read_json_dict(index_path)
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return False
        tensors_by_shard: dict[str, list[str]] = {}
        for tensor_key, raw_name in weight_map.items():
            if (
                not isinstance(tensor_key, str)
                or not tensor_key.strip()
                or not isinstance(raw_name, str)
                or not raw_name.strip()
            ):
                return False
            shard_name = raw_name.strip()
            rel = Path(shard_name)
            if rel.is_absolute() or ".." in rel.parts:
                return False
            tensors_by_shard.setdefault(shard_name, []).append(tensor_key)
        if not tensors_by_shard:
            return False
        for shard_name, req_keys in tensors_by_shard.items():
            if not _safetensors_file_has_valid_header(
                directory / shard_name, required_keys=req_keys
            ):
                return False
        return True
    try:
        candidates = [
            p for p in directory.glob("*.safetensors") if not p.name.startswith("._")
        ]
    except OSError:
        return False
    if not candidates:
        return False
    return all(_safetensors_file_has_valid_header(p) for p in candidates)


def _optional_drafter_dir_has_unfinished_transfer(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if (directory / TRANSFER_MARKER_FILE).exists():
        return True
    try:
        for entry in directory.iterdir():
            if entry.name.startswith("._"):
                continue
            if entry.name.endswith(".incomplete"):
                return True
    except OSError:
        return True
    return False


def _optional_drafter_dir_is_valid(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if _optional_drafter_dir_has_unfinished_transfer(directory):
        return False
    if _read_json_dict(directory / "config.json") is None:
        return False
    source_marker = directory / SOURCE_MARKER_FILE
    if source_marker.exists() and _read_json_dict(source_marker) is None:
        return False
    return _optional_drafter_dir_has_valid_weights(directory)


def _optional_component_file_healthy_for_seed(
    src_file: Path,
    repo_file: RepoFile,
    *,
    required_keys: Iterable[str] = (),
) -> bool:
    """Confirm an existing optional-component file is structurally valid before seeding."""
    if repo_file.path in {"config.json", "model.safetensors.index.json"}:
        doc = _read_json_dict(src_file)
        if doc is None:
            return False
        if repo_file.path == "model.safetensors.index.json":
            weight_map = doc.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
        if repo_file.sha256:
            actual_sha = _file_sha256(src_file)
            if actual_sha is None or actual_sha != repo_file.sha256.strip().lower():
                return False
        elif repo_file.blob_id and _is_commit_sha(repo_file.blob_id):
            actual_git_sha = _file_git_blob_sha1(src_file)
            if actual_git_sha is None or actual_git_sha != repo_file.blob_id.strip().lower():
                return False
        return True
    if repo_file.path.lower().endswith(".safetensors"):
        return _safetensors_file_has_valid_header(src_file, required_keys=required_keys)
    return True


def _snapshot_commit_sha(
    path: Path, path_marker: dict[str, Any] | None = None
) -> str | None:
    recorded = (path_marker or {}).get("resolved_sha")
    if isinstance(recorded, str) and recorded.strip():
        return recorded.strip()
    if path.parent.name == "snapshots" and _is_commit_sha(path.name):
        return path.name.lower()
    return None


def _hf_snapshot_matches_ref(snapshot: Path, ref_name: str) -> bool:
    if snapshot.parent.name != "snapshots":
        return False
    name = str(ref_name or "").strip()
    if not name or "/" in name or "\\" in name or name in {".", ".."}:
        return False
    ref_file = snapshot.parent.parent / "refs" / name
    if not ref_file.is_file():
        return False
    try:
        target = ref_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return False
    return bool(target) and target.lower() == snapshot.name.lower()


def _has_tokenizer_files(path: Path) -> bool:
    if (path / "mtplx_pair.json").is_file():
        try:
            from mtplx.gemma4_pair import resolve_gemma4_pair_paths
        except Exception:
            return False
        resolved = resolve_gemma4_pair_paths(path)
        if not resolved:
            return False
        target = resolved.get("target_model")
        assistant = resolved.get("assistant_model")
        return bool(
            target
            and assistant
            and _has_tokenizer_files(Path(target))
            and _has_tokenizer_files(Path(assistant))
        )
    return any(_is_nonzero_file(path / name) for name in _TOKENIZER_FILENAMES)


@dataclass(frozen=True)
class RepoFile:
    path: str
    size_bytes: int | None
    blob_id: str | None = None
    sha256: str | None = None


def _effective_model_revision(repo_id: str, revision: str | None) -> str | None:
    if repo_id.casefold() == LAGUNA_S_2_1_REPO_ID.casefold():
        if revision is not None and revision != LAGUNA_S_2_1_REVISION:
            raise ValueError(
                "Laguna-S-2.1 support is pinned to revision "
                f"{LAGUNA_S_2_1_REVISION}"
            )
        return LAGUNA_S_2_1_REVISION
    return revision


def read_source_marker(path: Path) -> dict[str, Any] | None:
    """Best-effort read of the pull provenance marker (``.mtplx-source.json``).

    Written on every successful pull since 2.9.0; older caches may have no
    marker (pre-2.9 pulls) or a two-key Laguna pin marker. Callers must treat
    a missing/short marker as "provenance unknown", never as an error.
    """

    try:
        payload = json.loads((path / SOURCE_MARKER_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _marker_commit_sha_consistent(
    path: Path,
    payload: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    """Validate commit-SHA consistency across ``.mtplx-source.json`` and snapshot path.

    Returns ``(is_consistent, local_sha)``. Contradictory metadata (for example
    ``revision == SHA_B`` while ``resolved_sha == SHA_A != SHA_B``, or a
    ``snapshots/<SHA_A>`` folder whose marker claims ``SHA_B``) returns
    ``(False, None)`` so offline reuse never accepts the wrong commit.
    """

    recorded_sha_raw = payload.get("resolved_sha") if isinstance(payload, dict) else None
    recorded_sha = (
        recorded_sha_raw.strip().lower()
        if isinstance(recorded_sha_raw, str) and recorded_sha_raw.strip()
        else None
    )
    recorded_rev_raw = payload.get("revision") if isinstance(payload, dict) else None
    recorded_rev = (
        recorded_rev_raw.strip().lower()
        if isinstance(recorded_rev_raw, str) and recorded_rev_raw.strip()
        else None
    )
    dir_sha = (
        path.name.lower()
        if path.parent.name == "snapshots" and _is_commit_sha(path.name)
        else None
    )

    if recorded_sha is not None and dir_sha is not None and recorded_sha != dir_sha:
        return False, None
    if (
        recorded_sha is not None
        and recorded_rev is not None
        and _is_commit_sha(recorded_rev)
        and recorded_rev != recorded_sha
    ):
        return False, None
    if (
        dir_sha is not None
        and recorded_rev is not None
        and _is_commit_sha(recorded_rev)
        and recorded_rev != dir_sha
    ):
        return False, None
    return True, (recorded_sha or dir_sha)


def _path_has_publisher_evidence(
    path: Path,
    repo_id: str,
    payload: dict[str, Any] | None = None,
) -> bool:
    """True when ``path`` carries explicit evidence it belongs to ``repo_id``'s publisher.

    Required before bare-basename fallback reuses a local directory for a
    ``Publisher/Repo`` ID so an unmarked folder cannot be silently attributed
    to an unrelated publisher.
    """
    marker = read_source_marker(path) if payload is None else payload
    if isinstance(marker, dict):
        recorded_repo = marker.get("repo_id")
        if (
            isinstance(recorded_repo, str)
            and recorded_repo.strip()
            and recorded_repo.strip().casefold() == repo_id.casefold()
        ):
            return True
    expected_safe = safe_model_name(repo_id).casefold()
    candidates = [path]
    try:
        resolved = path.resolve()
        if resolved != path:
            candidates.append(resolved)
    except OSError:
        pass
    for candidate in candidates:
        if candidate.name.casefold() == expected_safe:
            return True
        if candidate.parent.name == "snapshots":
            hub_repo = hf_repo_id_from_cache_dir(candidate.parent.parent, candidate)
            if hub_repo is not None and hub_repo.casefold() == repo_id.casefold():
                return True
    return False


def _source_marker_matches(
    destination: Path,
    *,
    repo_id: str,
    revision: str | None,
    require_publisher_evidence: bool = False,
) -> bool:
    payload = read_source_marker(destination)
    if repo_id.casefold() == LAGUNA_S_2_1_REPO_ID.casefold():
        if payload is None:
            return False
        try:
            expected_rev = _effective_model_revision(repo_id, revision)
        except ValueError:
            return False
        # Subset compare: 2.9.0 markers carry provenance fields (resolved_sha,
        # pulled_at, files) on top of the original two-key pin payload.
        if payload.get("repo_id") != repo_id or payload.get("revision") != expected_rev:
            return False
        recorded_sha = payload.get("resolved_sha")
        if recorded_sha is not None and (
            not isinstance(recorded_sha, str)
            or recorded_sha.strip().lower() != LAGUNA_S_2_1_REVISION.lower()
        ):
            return False
        return True
    if payload is not None:
        recorded_repo = payload.get("repo_id")
        if (
            isinstance(recorded_repo, str)
            and recorded_repo.strip()
            and recorded_repo.casefold() != repo_id.casefold()
        ):
            return False
    if require_publisher_evidence and "/" in repo_id:
        if not _path_has_publisher_evidence(destination, repo_id, payload):
            return False
    consistent, local_sha = _marker_commit_sha_consistent(destination, payload)
    if not consistent:
        return False
    if revision is not None:
        requested = str(revision).strip()
        if _is_commit_sha(requested):
            if local_sha is not None:
                return local_sha.lower() == requested.lower()
            recorded_rev = (payload or {}).get("revision")
            return bool(
                isinstance(recorded_rev, str)
                and recorded_rev.strip().lower() == requested.lower()
            )
    return True


def _write_source_marker(
    destination: Path,
    *,
    repo_id: str,
    revision: str | None,
    resolved_sha: str | None = None,
    files: dict[str, dict[str, Any]] | None = None,
) -> None:
    payload: dict[str, Any] = {"repo_id": repo_id, "revision": revision}
    if resolved_sha:
        payload["resolved_sha"] = resolved_sha
        payload["pulled_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            from mtplx.version import __version__ as _engine_version

            payload["engine_version"] = _engine_version
        except Exception:
            pass
        if files:
            payload["files"] = files
    (destination / SOURCE_MARKER_FILE).write_text(
        json.dumps(payload, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _query_repo_snapshot(
    repo_id: str,
    *,
    revision: str | None = None,
    timeout: float | None = None,
) -> tuple[str | None, dict[str, dict[str, Any]] | None]:
    """Resolve the remote commit sha and per-file metadata for a repo.

    One API call serves three consumers: freshness (sha compare against the
    pull marker), download pinning (every file fetched from one commit), and
    the marker's per-file blob map (exact delta detection on update, even for
    sidecars like mtp.safetensors that the weight index never lists).
    Network failures return (None, None) so offline flows keep working.
    """

    try:
        from huggingface_hub import HfApi

        info, _token = _model_info_with_anonymous_fallback(
            HfApi(), repo_id=repo_id, revision=revision, timeout=timeout
        )
    except Exception:
        return None, None
    sha = getattr(info, "sha", None)
    files: dict[str, dict[str, Any]] = {}
    for sibling in getattr(info, "siblings", None) or []:
        name = getattr(sibling, "rfilename", None) or getattr(sibling, "path", None)
        if not isinstance(name, str) or not name.strip():
            continue
        entry: dict[str, Any] = {}
        size = getattr(sibling, "size", None)
        if isinstance(size, int):
            entry["size"] = size
        blob_id = getattr(sibling, "blob_id", None)
        if isinstance(blob_id, str) and blob_id:
            entry["blob_id"] = blob_id
        sha256 = _sibling_lfs_sha256(sibling)
        if sha256:
            entry["sha256"] = sha256
        files[name] = entry
    return (sha if isinstance(sha, str) and sha else None), (files or None)


def _sibling_lfs_sha256(sibling: Any) -> str | None:
    """The Hub's sha256 of an LFS blob, or None for a plain git file."""

    lfs = getattr(sibling, "lfs", None)
    if lfs is None:
        return None
    value = lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)
    return value if isinstance(value, str) and value else None


def _validate_pinned_laguna_files(destination: Path, repo_id: str) -> None:
    if repo_id.casefold() != LAGUNA_S_2_1_REPO_ID.casefold():
        return
    missing_or_wrong = laguna_s_2_1_artifact_integrity_errors(destination)
    if missing_or_wrong:
        raise RuntimeError(
            "pinned Laguna snapshot is incomplete or differs from revision "
            f"{LAGUNA_S_2_1_REVISION}: "
            + ", ".join(sorted(missing_or_wrong))
        )


def _pull_validation(path: Path, repo_id: str) -> dict[str, Any]:
    validation = validate_mtplx_model_files(path)
    if repo_id.casefold() != LAGUNA_S_2_1_REPO_ID.casefold():
        return validation
    _validate_pinned_laguna_files(path, repo_id)
    return {
        **validation,
        "ok": True,
        "missing_files": [],
        "contract_error": None,
        "required_files": sorted(LAGUNA_S_2_1_REQUIRED_FILES),
        "mtp_supported": False,
        "runtime_compatibility": "native-ar-only",
    }


class DownloadCancelledError(KeyboardInterrupt):
    """Raised when an active download or retry backoff is cancelled explicitly."""

    def __init__(
        self,
        message: str = "download cancelled",
        *,
        cancel_origin: str = "cancel_event",
        phase: str | None = None,
        file: str | None = None,
        elapsed_since_last_bytes_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.cancel_origin = cancel_origin
        self.phase = phase
        self.file = file
        self.elapsed_since_last_bytes_s = elapsed_since_last_bytes_s


class PullTransferError(RuntimeError):
    """Structured terminal download failure preserving sanitized diagnostics."""

    def __init__(
        self,
        message: str,
        *,
        phase: str = "download",
        file: str | None = None,
        http_status: int | None = None,
        elapsed_since_last_bytes_s: float | None = None,
        cancel_origin: str | None = None,
        attempts: int = 1,
    ) -> None:
        super().__init__(sanitize_download_text(message))
        self.phase = phase
        self.file = file
        self.http_status = http_status
        self.elapsed_since_last_bytes_s = elapsed_since_last_bytes_s
        self.cancel_origin = cancel_origin
        self.attempts = int(attempts)


class _ShortDownloadBodyError(RuntimeError):
    """Premature EOF before the expected shard byte length arrived."""


class _RangeMismatchError(RuntimeError):
    """HTTP 206 Content-Range start offset or total did not match the partial."""


def sanitize_download_text(text: Any) -> str:
    """Strip signed URL query strings and credentials from error/progress strings."""

    cleaned = str(text or "")
    cleaned = _URL_WITH_QUERY_RE.sub(r"\1", cleaned)
    cleaned = _URL_USERINFO_RE.sub(r"\1<redacted>@", cleaned)
    cleaned = _BEARER_TOKEN_RE.sub(r"\1<redacted>", cleaned)
    cleaned = _HF_TOKEN_RE.sub("hf_<redacted>", cleaned)
    return cleaned


def pull_error_metadata(
    exc: BaseException,
    *,
    default_phase: str = "download",
) -> dict[str, Any]:
    """Return sanitized diagnostic metadata for terminal failed/cancelled events."""

    if isinstance(exc, DownloadCancelledError):
        return {
            "phase": exc.phase or default_phase,
            "file": exc.file,
            "http_status": None,
            "elapsed_since_last_bytes_s": (
                round(float(exc.elapsed_since_last_bytes_s), 3)
                if exc.elapsed_since_last_bytes_s is not None
                else None
            ),
            "cancel_origin": exc.cancel_origin or "cancel_event",
        }
    if isinstance(exc, KeyboardInterrupt):
        return {
            "phase": default_phase,
            "file": None,
            "http_status": None,
            "elapsed_since_last_bytes_s": None,
            "cancel_origin": "signal_or_interrupt",
        }
    if isinstance(exc, PullTransferError):
        return {
            "phase": exc.phase or default_phase,
            "file": exc.file,
            "http_status": exc.http_status,
            "elapsed_since_last_bytes_s": (
                round(float(exc.elapsed_since_last_bytes_s), 3)
                if exc.elapsed_since_last_bytes_s is not None
                else None
            ),
            "cancel_origin": exc.cancel_origin,
        }
    return {
        "phase": default_phase,
        "file": None,
        "http_status": _hub_status_code(exc),
        "elapsed_since_last_bytes_s": None,
        "cancel_origin": None,
    }


def _header_value_ci(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    target = name.lower()
    if isinstance(headers, Mapping):
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == target and value is not None:
                return str(value).strip()
        return None
    getter = getattr(headers, "get", None)
    if callable(getter):
        raw = getter(name)
        if raw is None:
            raw = getter(target)
        if raw is not None:
            return str(raw).strip()
    return None


def _parse_retry_after_seconds(
    response: Any,
    *,
    cap_s: float = DEFAULT_RETRY_AFTER_CAP_S,
) -> float | None:
    raw = _header_value_ci(getattr(response, "headers", None), "Retry-After")
    if not raw:
        return None
    try:
        parsed = float(raw)
    except ValueError:
        return None
    if parsed < 0 or parsed != parsed:  # NaN check
        return None
    return min(parsed, cap_s)


def _compute_retry_delay_s(
    attempt: int,
    *,
    retry_after_s: float | None = None,
    base_s: float = DEFAULT_RETRY_BASE_DELAY_S,
    max_s: float = DEFAULT_RETRY_MAX_DELAY_S,
    cap_s: float = DEFAULT_RETRY_AFTER_CAP_S,
) -> float:
    if retry_after_s is not None:
        return max(0.0, min(float(retry_after_s), cap_s))
    raw = min(max_s, base_s * (2 ** max(0, int(attempt) - 1)))
    return max(0.0, raw * random.uniform(0.75, 1.0))


def _retry_sleep(seconds: float) -> None:
    time.sleep(seconds)


def _check_cancel(
    cancel_event: threading.Event | None,
    *,
    phase: str,
    file_path: str | None = None,
    last_bytes_at: float | None = None,
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        elapsed = (
            max(0.0, time.monotonic() - last_bytes_at)
            if last_bytes_at is not None
            else None
        )
        raise DownloadCancelledError(
            "download cancelled",
            cancel_origin="cancel_event",
            phase=phase,
            file=file_path,
            elapsed_since_last_bytes_s=elapsed,
        )


def _wait_retry_backoff(
    delay_s: float,
    *,
    cancel_event: threading.Event | None = None,
    phase: str = "download",
    file_path: str | None = None,
    last_bytes_at: float | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> None:
    _check_cancel(
        cancel_event,
        phase=phase,
        file_path=file_path,
        last_bytes_at=last_bytes_at,
    )
    remaining = max(0.0, float(delay_s))
    if remaining <= 0.0:
        return
    if sleep_fn is not None:
        while remaining > 0.0:
            _check_cancel(
                cancel_event,
                phase=phase,
                file_path=file_path,
                last_bytes_at=last_bytes_at,
            )
            step = min(_CANCEL_WAIT_SLICE_S, remaining)
            sleep_fn(step)
            remaining -= step
        _check_cancel(
            cancel_event,
            phase=phase,
            file_path=file_path,
            last_bytes_at=last_bytes_at,
        )
        return
    deadline = time.monotonic() + remaining
    while True:
        _check_cancel(
            cancel_event,
            phase=phase,
            file_path=file_path,
            last_bytes_at=last_bytes_at,
        )
        left = deadline - time.monotonic()
        if left <= 0.0:
            return
        step = min(_CANCEL_WAIT_SLICE_S, left)
        if cancel_event is not None:
            if cancel_event.wait(timeout=step):
                _check_cancel(
                    cancel_event,
                    phase=phase,
                    file_path=file_path,
                    last_bytes_at=last_bytes_at,
                )
        else:
            _retry_sleep(step)


def _is_signed_redirect_403(response: Any, canonical_url: str) -> bool:
    if response is None:
        return False
    status_code = getattr(response, "status_code", None)
    if status_code != 403:
        return False
    history = getattr(response, "history", None)
    if history:
        return True
    raw_url = getattr(response, "url", None)
    if raw_url is None:
        return False
    resp_url = str(raw_url).strip()
    if not resp_url:
        return False
    canon = urlsplit(str(canonical_url).strip())
    actual = urlsplit(resp_url)
    query_lower = actual.query.lower()
    if any(marker in query_lower for marker in _SIGNED_QUERY_MARKERS):
        return True
    if canon.netloc and actual.netloc and canon.netloc.lower() != actual.netloc.lower():
        return True
    canon_base = urlunsplit((canon.scheme, canon.netloc, canon.path, "", ""))
    actual_base = urlunsplit((actual.scheme, actual.netloc, actual.path, "", ""))
    return bool(canon_base and actual_base and canon_base != actual_base)


def _parse_content_range(raw: str) -> tuple[int, int | None, int | None] | None:
    match = _CONTENT_RANGE_RE.fullmatch(raw.strip())
    if not match:
        return None
    start = int(match.group(1))
    end = None if match.group(2) == "*" else int(match.group(2))
    total = None if match.group(3) == "*" else int(match.group(3))
    if end is not None and end < start:
        return None
    if total is not None and end is not None and end >= total:
        return None
    return start, end, total


def _iter_exception_chain(exc: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    cursor: BaseException | None = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        yield cursor
        cursor = cursor.__cause__ or cursor.__context__


def _is_permanent_download_error(exc: BaseException) -> bool:
    if isinstance(exc, (KeyboardInterrupt, SystemExit, DownloadCancelledError)):
        return True
    if _certificate_verify_failure(exc) is not None:
        return True
    status = _hub_status_code(exc)
    if status in {401, 403, 404, 410, 451}:
        return True
    for item in _iter_exception_chain(exc):
        if isinstance(item, OSError) and item.errno in _PERMANENT_ERRNOS:
            return True
    return False


def _is_retryable_download_exception(exc: BaseException) -> bool:
    if _is_permanent_download_error(exc):
        return False
    status = _hub_status_code(exc)
    if status is not None:
        return status in RETRYABLE_HTTP_STATUS_CODES
    if isinstance(exc, (_ShortDownloadBodyError, _RangeMismatchError)):
        return True
    for item in _iter_exception_chain(exc):
        if isinstance(
            item,
            (
                TimeoutError,
                socket.timeout,
                ConnectionError,
                EOFError,
                http.client.IncompleteRead,
                http.client.RemoteDisconnected,
                ssl.SSLEOFError,
            ),
        ):
            return True
        if isinstance(item, OSError) and item.errno in _TRANSIENT_ERRNOS:
            return True
        if any(cls.__name__ in _RETRYABLE_EXC_CLASS_NAMES for cls in type(item).__mro__):
            return True
    return False


def _require_download_disk_headroom(
    root: Path,
    *,
    total_bytes: int | None,
    started_size_bytes: int,
    headroom_bytes: int = 5 * 1024**3,
) -> None:
    if total_bytes is None or total_bytes <= 0:
        return
    remaining = max(0, int(total_bytes) - max(0, int(started_size_bytes)))
    headroom = max(0, int(headroom_bytes))
    try:
        free = int(shutil.disk_usage(root).free)
    except OSError:
        return
    required = remaining + headroom
    if free < required:
        raise PullTransferError(
            "insufficient free disk space for model download: "
            f"need {required / 1024**3:.1f} GiB including headroom, "
            f"have {free / 1024**3:.1f} GiB",
            phase="disk_preflight",
        )


def _query_repo_files(repo_id: str, *, revision: str | None = None) -> list[RepoFile]:
    """Return downloadable files with Hub-reported sizes when available."""

    try:
        hf_hub = importlib.import_module("huggingface_hub")
        api = hf_hub.HfApi()
    except Exception:
        return []
    try:
        info, _token = _model_info_with_anonymous_fallback(
            api, repo_id=repo_id, revision=revision
        )
    except Exception:
        return []
    siblings = getattr(info, "siblings", None) or []
    files: list[RepoFile] = []
    for sibling in siblings:
        name = getattr(sibling, "rfilename", None) or getattr(sibling, "path", None)
        if not isinstance(name, str) or not name.strip():
            continue
        size = getattr(sibling, "size", None)
        files.append(RepoFile(path=name, size_bytes=size if isinstance(size, int) else None))
    return files


def _query_repo_total_bytes(repo_id: str, *, revision: str | None = None) -> int | None:
    """Best-effort estimate of the remote repo's total size."""

    total = 0
    for repo_file in _query_repo_files(repo_id, revision=revision):
        if isinstance(repo_file.size_bytes, int) and repo_file.size_bytes > 0:
            total += repo_file.size_bytes
    return total or None


@contextlib.contextmanager
def _suppress_hf_hub_progress() -> Iterator[None]:
    """Suppress Hugging Face tqdm bars while MTPLX owns download progress."""

    previous_env = os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    disabled_via_helper = False
    try:
        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
            disabled_via_helper = True
        except Exception:
            pass
        yield
    finally:
        if disabled_via_helper:
            try:
                from huggingface_hub.utils import enable_progress_bars

                enable_progress_bars()
            except Exception:
                pass
        if previous_env is None:
            os.environ.pop("HF_HUB_DISABLE_PROGRESS_BARS", None)
        else:
            os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = previous_env


def model_cache_dir(value: str | Path | None = None) -> Path:
    if value:
        return Path(value).expanduser()
    env = os.environ.get("MTPLX_MODEL_DIR")
    if env:
        return Path(env).expanduser()
    return DEFAULT_MODEL_CACHE


def model_library_roots(
    cache_dir: str | Path | None = None,
    *,
    search_dirs: Iterable[str | Path] | None = None,
) -> tuple[Path, ...]:
    """Ordered, canonical model roots with the writable cache first.

    ``cache_dir`` retains the existing explicit/config/``MTPLX_MODEL_DIR``
    primary-root contract. Additional roots are discovery-only and come from
    the caller followed by the platform path-list in ``MTPLX_MODEL_DIRS``.
    """

    if isinstance(search_dirs, (str, Path)):
        caller_dirs: Iterable[str | Path] = (search_dirs,)
    else:
        caller_dirs = search_dirs or ()
    env_dirs = os.environ.get("MTPLX_MODEL_DIRS", "").split(os.pathsep)
    candidates: Iterable[str | Path] = (
        model_cache_dir(cache_dir),
        *caller_dirs,
        *(entry for entry in env_dirs if entry.strip()),
    )
    roots: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        text = str(candidate).strip()
        if not text:
            continue
        root = Path(text).expanduser().resolve(strict=False)
        key = os.path.normcase(str(root))
        if key in seen:
            continue
        seen.add(key)
        roots.append(root)
    return tuple(roots)


def ensure_model_root(root: str | Path) -> Path:
    """Create the writable model root, naming the real problem when it cannot be.

    A library kept on an external drive that is not connected resolves to a
    path under ``/Volumes`` that no user process may create, and a read-only
    location fails the same way. The bare ``PermissionError`` names whichever
    parent refused, not the setting the user has to change, so downloads and
    Forge builds say which model directory is unavailable and why.
    """

    path = Path(root).expanduser()
    if path.is_symlink() and not path.exists():
        # The #466 layout: ~/.mtplx/models is a symlink onto an external
        # drive. Unplugged, mkdir raises FileExistsError for the link itself.
        raise RuntimeError(
            f"model directory {path} is not available: it links to "
            f"{os.readlink(path)}, whose volume is not mounted. Reconnect the "
            "drive or choose another model directory."
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except PermissionError as exc:
        raise RuntimeError(
            f"model directory {path} is not available: its volume is not "
            f"mounted or the location is not writable ({exc.strerror}: "
            f"{exc.filename}). Reconnect the drive or choose another model "
            "directory."
        ) from exc
    return path


def safe_model_name(repo_id: str) -> str:
    return repo_id.strip("/").replace("/", "--")


def repo_id_from_model_ref(value: str) -> str | None:
    return _hf_repo_id_from_ref(value)


def cached_model_path(repo_id: str, *, cache_dir: str | Path | None = None) -> Path:
    return model_cache_dir(cache_dir) / safe_model_name(repo_id)


def hf_token_for_download() -> str | bool:
    """The Hugging Face token every MTPLX Hub call sends; ``False`` is anonymous.

    One policy for pull, update checks, and inspect, and it is the library's
    own: ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` first, then the token
    stored by ``hf auth login``. ``mtplx doctor`` reports the same resolution
    through :func:`hf_token_source`, so what it says is what pull does.
    Public repos never need a token, and a stored token the Hub rejects is
    retried anonymously (see :func:`_call_hub_with_anonymous_fallback`), so a
    stale login can never break a public pull.
    """

    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_token:
        return env_token
    try:
        from huggingface_hub import get_token
    except Exception:
        return False
    try:
        return get_token() or False
    except Exception:
        return False


def hf_token_source() -> str | None:
    """Where :func:`hf_token_for_download` found its token: ``"environment"``,
    ``"login"`` (``hf auth login``), or ``None`` when pulls are anonymous."""

    if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"):
        return "environment"
    return "login" if hf_token_for_download() else None


def _hub_status_code(exc: BaseException) -> int | None:
    # huggingface_hub errors carry a requests response; urllib's HTTPError
    # carries the status as ``code``.
    code = getattr(getattr(exc, "response", None), "status_code", None)
    if code is None:
        code = getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _call_hub_with_anonymous_fallback(
    call: Callable[[str | bool], Any], token: str | bool
) -> tuple[Any, str | bool]:
    """Run ``call(token)``; if the Hub refuses a stored token, try anonymously.

    A revoked or expired login token makes the Hub answer 401 even for public
    repos, which must not turn a public pull into "access denied". Returns the
    result with the token that actually worked, so every later request of the
    same operation sends the same credential. When the anonymous attempt fails
    too the repo really is gated or private and the original refusal is what
    the user needs to see.
    """

    try:
        return call(token), token
    except Exception as exc:
        if not (token and _hub_status_code(exc) in {401, 403}):
            raise
        try:
            return call(False), False
        except Exception:
            raise exc from None


def _model_info_with_anonymous_fallback(
    api: Any,
    *,
    repo_id: str,
    revision: str | None,
    timeout: float | None = None,
) -> tuple[Any, str | bool]:
    info_kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "files_metadata": True,
    }
    if timeout is not None:
        info_kwargs["timeout"] = float(timeout)
    return _call_hub_with_anonymous_fallback(
        lambda token: api.model_info(**info_kwargs, token=token),
        hf_token_for_download(),
    )


def _complete_indexed_weights(path: Path, index_name: str) -> bool:
    index = path / index_name
    if not _is_nonzero_file(index):
        return False
    try:
        data = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    weight_map = data.get("weight_map") if isinstance(data, dict) else None
    if not isinstance(weight_map, dict):
        return False
    filenames = {
        name
        for name in weight_map.values()
        if isinstance(name, str) and name.strip()
    }
    if not filenames:
        return False
    for name in filenames:
        shard = path / name
        if not _is_nonzero_file(shard):
            return False
    return True


_SHARD_FILENAME_RE = re.compile(r"-\d+-of-\d+", re.IGNORECASE)


_WEIGHT_INDEX_FILENAMES = (
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
    "pytorch_model.bin.index.json",
)


def _has_valid_mistral_params_layout(path: Path) -> bool:
    """Validated publisher Mistral 5 Nano layout (params.json + consolidated index)."""
    params_path = path / "params.json"
    index_path = path / "consolidated.safetensors.index.json"
    if not (_is_nonzero_file(params_path) and _is_nonzero_file(index_path)):
        return False
    params = _read_json_dict(params_path)
    return bool(
        isinstance(params, dict)
        and isinstance(params.get("gdp"), dict)
        and isinstance(params.get("dsa"), dict)
        and (
            isinstance(params.get("hybrid_layer_pattern"), str)
            or isinstance(params.get("residual"), dict)
        )
    )


def _indexed_weight_files(path: Path) -> set[str] | None:
    """Relative names of the files the weight index needs, or None when the
    checkpoint has no index."""

    for index_name in _WEIGHT_INDEX_FILENAMES:
        index = path / index_name
        if not index.is_file():
            continue
        try:
            data = json.loads(index.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return set()
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        names = {
            name
            for name in (weight_map.values() if isinstance(weight_map, dict) else [])
            if isinstance(name, str) and name.strip()
        }
        names.add(index_name)
        return names
    return None


def _has_incomplete_transfers(path: Path) -> bool:
    """An interrupted transfer of a file the model needs.

    Downloads stage in-flight files as ``*.incomplete``. A partial blocks
    only when its final file has not landed and the checkpoint needs it:
    markers inside the hub's ``.cache`` bookkeeping tree, partials next to
    a landed final file (an older attempt's leftover; the downloader
    replaces its partial into the final atomically and unlinks a stale
    final before refetching) and partials of files the current weight
    index does not list (an earlier revision's shard names) are not
    transfers. Treating every stray marker as "partial" kept a
    byte-complete folder on an endless Retry.
    """

    needed = _indexed_weight_files(path)
    try:
        for marker in path.rglob("*.incomplete"):
            relative = marker.relative_to(path)
            if ".cache" in relative.parts:
                continue
            final = marker.with_name(marker.name[: -len(".incomplete")])
            try:
                if final.is_file() and final.stat().st_size > 0:
                    continue
            except OSError:
                continue
            if needed is None:
                if _complete_unindexed_weights(path):
                    continue
            elif str(final.relative_to(path)) not in needed:
                continue
            return True
    except OSError:
        pass
    return False


def _is_mtp_sidecar_filename(
    name: str, config: dict[str, Any] | None = None
) -> bool:
    lower = name.lower()
    if lower in {"mtp.safetensors", "model-mtp.safetensors"}:
        return True
    configured = _configured_mtp_file(None, config)
    if configured and Path(configured).name.lower() == lower:
        return True
    return False


def _index_contains_embedded_mtp(path: Path) -> bool:
    for index_name in ("model.safetensors.index.json", "consolidated.safetensors.index.json"):
        index = path / index_name
        data = _read_json_dict(index) if index.is_file() else None
        weight_map = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(weight_map, dict):
            continue
        if any(
            isinstance(key, str)
            and key.startswith(("mtp.", "language_model.mtp.", "model.mtp_layers."))
            for key in weight_map
        ):
            return True
        if "mtp_linear.weight" in weight_map and any(
            isinstance(key, str) and key.startswith("mtp_layers.0.")
            for key in weight_map
        ):
            return True
    return False


def _pack_declares_mtp_sidecar(path: Path) -> bool:
    config = _read_json_dict(path / "config.json")
    contract = _read_json_dict(path / "mtplx_runtime.json")
    if _configured_mtp_file(contract, config):
        return True
    if isinstance(config, dict) and config.get("model_type") == "inkling2_loop":
        mtp_cfg = config.get("mtp_config")
        if isinstance(mtp_cfg, dict) and int(mtp_cfg.get("num_hidden_layers") or 0) > 0:
            return True
    if isinstance(contract, dict):
        arch_id = str(contract.get("arch_id") or "").strip().lower()
        if arch_id in {"qwen3-next-mtp", "qwen4-next", "inkling2-loop"}:
            return True
    return False


def _complete_unindexed_weights(path: Path) -> bool:
    config = _read_json_dict(path / "config.json")
    for pattern in ("*.safetensors", "*.bin", "*.gguf"):
        for candidate in path.glob(pattern):
            if _is_mtp_sidecar_filename(candidate.name, config):
                continue
            if not _is_nonzero_file(candidate):
                continue
            # A shard-named file implies a weight index the download has not
            # reached yet; shard names can sort before the index (e.g.
            # "model.safetensors-00001-of-00039.safetensors" precedes
            # "model.safetensors.index.json"), so treat the copy as partial
            # rather than as a complete single-file model.
            if _SHARD_FILENAME_RE.search(candidate.name):
                return False
            return True
    return False


def _is_complete_shard_set(suffixes: list[str]) -> bool:
    if not suffixes:
        return True
    parsed: list[tuple[int, int]] = []
    for suffix in suffixes:
        match = _SHARD_PAIR_RE.fullmatch(suffix.strip())
        if not match:
            return False
        index, total = int(match.group(1)), int(match.group(2))
        if total <= 0 or index < 1 or index > total:
            return False
        parsed.append((index, total))
    totals = {total for _idx, total in parsed}
    if len(totals) != 1:
        return False
    expected_total = next(iter(totals))
    return {idx for idx, _t in parsed} == set(range(1, expected_total + 1))


def declared_ngram_sidecar_paths(path: Path) -> tuple[str | None, bool]:
    """Return ``(declared_rel_path, required)`` for an external n-gram table."""

    declared: str | None = None
    required = False
    for filename in ("config.json", "mtplx_runtime.json"):
        data = _read_json_dict(path / filename)
        if not isinstance(data, dict):
            continue
        extra = data.get("mlx_lm_extra_tensors")
        if isinstance(extra, dict):
            raw_ngram = extra.get("ngram_file")
            if isinstance(raw_ngram, str) and raw_ngram.strip() and declared is None:
                declared = raw_ngram.strip()
        text_cfg = data.get("text_config")
        if (isinstance(text_cfg, dict) and text_cfg.get("ngram_sidecar") is True) or (
            data.get("ngram_sidecar") is True
        ):
            required = True
    return declared, required


def missing_ngram_sidecar_files(path: Path) -> list[str]:
    """Fast-``stat()`` check for a declared out-of-index n-gram sidecar (matches Swift)."""

    declared, required = declared_ngram_sidecar_paths(path)
    if declared is None and not required:
        return []
    primary_name = declared or "ngram-table.safetensors"
    try:
        names = [entry.name for entry in path.iterdir()]
    except OSError:
        return [primary_name]
    split = sorted(
        name
        for name in names
        if (
            name.startswith("ngram-table-shard-")
            or name.startswith("ngram-table-layer-")
        )
        and name.endswith(".safetensors")
    )
    if not split:
        return [] if _is_nonzero_file(path / primary_name) else [primary_name]
    missing: list[str] = []
    for name in split:
        if not _is_nonzero_file(path / name):
            missing.append(name)
    shared_shards: list[str] = []
    layer_shards: dict[int, list[str]] = {}
    for name in split:
        stem = name[: -len(".safetensors")]
        if stem.startswith("ngram-table-shard-"):
            shared_shards.append(stem[len("ngram-table-shard-") :])
            continue
        rest = stem[len("ngram-table-layer-") :]
        layer_match = _NGRAM_LAYER_SHARD_RE.fullmatch(rest)
        if not layer_match:
            continue
        layer = int(layer_match.group(1))
        layer_shards.setdefault(layer, []).append(layer_match.group(2))
    if not _is_complete_shard_set(shared_shards):
        totals = {
            int(m.group(2))
            for s in shared_shards
            if (m := _SHARD_PAIR_RE.fullmatch(s.strip())) and int(m.group(2)) > 0
        }
        present = {
            int(m.group(1))
            for s in shared_shards
            if (m := _SHARD_PAIR_RE.fullmatch(s.strip()))
        }
        if len(totals) == 1:
            width = max((len(s.split("-of-")[0]) for s in shared_shards if "-of-" in s), default=5)
            total = next(iter(totals))
            for idx in range(1, total + 1):
                if idx not in present:
                    missing.append(
                        f"ngram-table-shard-{idx:0{width}d}-of-{total:0{width}d}.safetensors"
                    )
        else:
            missing.append(primary_name)
    for layer, shards in sorted(layer_shards.items()):
        if not _is_complete_shard_set(shards):
            totals = {
                int(m.group(2))
                for s in shards
                if (m := _SHARD_PAIR_RE.fullmatch(s.strip())) and int(m.group(2)) > 0
            }
            present = {
                int(m.group(1))
                for s in shards
                if (m := _SHARD_PAIR_RE.fullmatch(s.strip()))
            }
            if len(totals) == 1:
                width = max((len(s.split("-of-")[0]) for s in shards if "-of-" in s), default=5)
                total = next(iter(totals))
                for idx in range(1, total + 1):
                    if idx not in present:
                        missing.append(
                            f"ngram-table-layer-{layer}-shard-{idx:0{width}d}-of-{total:0{width}d}.safetensors"
                        )
            else:
                missing.append(f"ngram-table-layer-{layer}.safetensors")
    return sorted(dict.fromkeys(missing))


def has_declared_ngram_sidecar(path: Path) -> bool:
    return not missing_ngram_sidecar_files(path)


def inspect_required_pack_files(
    path: Path,
    *,
    marker: dict[str, Any] | None = None,
    remote_files: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fast-``stat()`` validation of every required file in a local pack.

    Checks ``config.json``, indexed trunk shards, declared MTP sidecars,
    out-of-index declared n-gram sidecars, and files recorded in
    ``.mtplx-source.json`` without hashing weights on launch.
    """

    missing_files: list[str] = []
    wrong_size_files: list[str] = []
    details_by_path: dict[str, dict[str, Any]] = {}

    if not path.is_dir():
        return {
            "ok": False,
            "missing_files": ("config.json",),
            "wrong_size_files": (),
            "repair_files": ("config.json",),
            "file_details": [
                {
                    "path": "config.json",
                    "reason": "missing",
                    "expected_bytes": None,
                    "actual_bytes": None,
                }
            ],
            "repair_bytes": None,
        }

    if (path / "mtplx_pair.json").is_file():
        try:
            from mtplx.gemma4_pair import resolve_gemma4_pair_paths

            resolved_pair = resolve_gemma4_pair_paths(path)
        except Exception:
            resolved_pair = None
        if not resolved_pair:
            return {
                "ok": False,
                "missing_files": ("mtplx_pair.json",),
                "wrong_size_files": (),
                "repair_files": ("mtplx_pair.json",),
                "file_details": [
                    {
                        "path": "mtplx_pair.json",
                        "reason": "missing",
                        "expected_bytes": None,
                        "actual_bytes": None,
                    }
                ],
                "repair_bytes": None,
            }
        for key in ("target_model", "assistant_model"):
            half_raw = resolved_pair.get(key)
            if not half_raw:
                continue
            half_path = Path(half_raw)
            try:
                prefix = str(half_path.relative_to(path))
            except ValueError:
                prefix = key
            sub = inspect_required_pack_files(half_path)
            for item in sub["file_details"]:
                rel = f"{prefix}/{item['path']}" if prefix and prefix != "." else item["path"]
                details_by_path[rel] = {**item, "path": rel}
                if item["reason"] == "missing":
                    missing_files.append(rel)
                else:
                    wrong_size_files.append(rel)

    marker_files = (
        marker.get("files")
        if isinstance(marker, dict) and isinstance(marker.get("files"), dict)
        else {}
    )
    remote_map = remote_files if isinstance(remote_files, dict) else {}

    def _expected_size(rel: str) -> int | None:
        for mapping in (remote_map, marker_files):
            entry = mapping.get(rel)
            if isinstance(entry, dict) and isinstance(entry.get("size"), int):
                return int(entry["size"])
        return None

    def _record_issue(rel: str, reason: str, expected: int | None, actual: int | None) -> None:
        if rel in details_by_path:
            if details_by_path[rel]["expected_bytes"] is None and expected is not None:
                details_by_path[rel]["expected_bytes"] = expected
            return
        details_by_path[rel] = {
            "path": rel,
            "reason": reason,
            "expected_bytes": expected,
            "actual_bytes": actual,
        }
        if reason == "missing":
            missing_files.append(rel)
        else:
            wrong_size_files.append(rel)

    def _check_file(rel: str, *, require_nonzero: bool = True) -> None:
        expected = _expected_size(rel)
        try:
            target = _safe_destination_for_repo_file(
                path,
                RepoFile(path=rel, size_bytes=expected),
                allow_hf_cache_symlinks=True,
            )
        except RuntimeError:
            _record_issue(rel, "missing", expected, None)
            return
        try:
            if not target.is_file():
                _record_issue(rel, "missing", expected, None)
                return
            actual = int(target.stat().st_size)
        except OSError:
            _record_issue(rel, "missing", expected, None)
            return
        if expected is not None and actual != expected:
            _record_issue(rel, "wrong_size", expected, actual)
        elif require_nonzero and actual <= 0:
            _record_issue(rel, "empty", expected, actual)

    if not (path / "mtplx_pair.json").is_file():
        if not (path / "config.json").is_file() and _has_valid_mistral_params_layout(path):
            _check_file("params.json", require_nonzero=True)
        else:
            _check_file("config.json", require_nonzero=True)

        indexed = _indexed_weight_files(path)
        if indexed is not None:
            if not indexed:
                for index_name in _WEIGHT_INDEX_FILENAMES:
                    if (path / index_name).is_file():
                        _record_issue(index_name, "wrong_size", _expected_size(index_name), None)
            else:
                for rel in sorted(indexed):
                    _check_file(rel, require_nonzero=True)

        if _pack_declares_mtp_sidecar(path) and not _index_contains_embedded_mtp(path):
            config = _read_json_dict(path / "config.json")
            contract = _read_json_dict(path / "mtplx_runtime.json")
            configured_mtp = _configured_mtp_file(contract, config)
            if configured_mtp:
                _check_file(configured_mtp, require_nonzero=True)
            else:
                candidates = _mtp_sidecar_candidates(path, contract)
                present_candidate = next(
                    (rel for rel in candidates if _is_nonzero_file(path / rel)),
                    None,
                )
                if present_candidate is None:
                    _check_file(candidates[0], require_nonzero=True)
                else:
                    _check_file(present_candidate, require_nonzero=True)

        for rel in missing_ngram_sidecar_files(path):
            _check_file(rel, require_nonzero=True)
        declared_ngram, ngram_required = declared_ngram_sidecar_paths(path)
        if declared_ngram or ngram_required:
            primary_ngram = declared_ngram or "ngram-table.safetensors"
            if (path / primary_ngram).is_file():
                _check_file(primary_ngram, require_nonzero=True)

    for rel in sorted(marker_files):
        if not isinstance(rel, str) or not rel.strip():
            continue
        if rel.startswith(".") or "/." in rel:
            continue
        lower = rel.lower()
        is_weight = lower.endswith((".safetensors", ".bin", ".gguf"))
        _check_file(rel, require_nonzero=is_weight)

    repair_sorted = tuple(sorted(details_by_path))
    file_details = [details_by_path[rel] for rel in repair_sorted]
    repair_bytes: int | None = None
    if repair_sorted:
        total = 0
        all_sized = True
        for item in file_details:
            exp = item["expected_bytes"]
            if isinstance(exp, int) and exp >= 0:
                total += exp
            else:
                all_sized = False
                break
        if all_sized:
            repair_bytes = total

    return {
        "ok": not repair_sorted,
        "missing_files": tuple(sorted(dict.fromkeys(missing_files))),
        "wrong_size_files": tuple(sorted(dict.fromkeys(wrong_size_files))),
        "repair_files": repair_sorted,
        "file_details": file_details,
        "repair_bytes": repair_bytes,
    }


def cached_model_is_complete(path: Path) -> bool:
    """Return whether a Hub cache directory is ready to run.

    ``snapshot_download(local_dir=...)`` creates the destination early. An
    interrupted pull can therefore leave config/tokenizer files plus an index,
    which looks cached even though the weight shards are missing.
    """

    if not path.is_dir():
        return False
    if _has_incomplete_transfers(path):
        return False
    # Assistant-pair bundles (Gemma 4) have no top-level config.json — the
    # weights live under target/ and assistant/ with an mtplx_pair.json
    # marker. Require both halves to be complete (QA-112).
    if (path / "mtplx_pair.json").is_file():
        return _pair_bundle_is_complete(path)
    if not (_is_nonzero_file(path / "config.json") or _has_valid_mistral_params_layout(path)):
        return False
    if any((path / name).is_file() for name in _WEIGHT_INDEX_FILENAMES):
        trunk_ok = any(_complete_indexed_weights(path, name) for name in _WEIGHT_INDEX_FILENAMES)
    else:
        trunk_ok = _complete_unindexed_weights(path)
    if not trunk_ok:
        return False
    if not has_declared_ngram_sidecar(path):
        return False
    if _pack_declares_mtp_sidecar(path) and not _index_contains_embedded_mtp(path):
        contract = _read_json_dict(path / "mtplx_runtime.json")
        if not _mtp_sidecar_exists(path, contract):
            return False
    return True


def _pair_bundle_is_complete(path: Path) -> bool:
    """Completeness for an assistant-pair bundle (target/ + assistant/).

    Resolves the half-paths from the pair marker's declared layout and
    checks each half exactly the way a single model is checked.
    """

    try:
        from mtplx.gemma4_pair import resolve_gemma4_pair_paths
    except Exception:
        return False
    resolved = resolve_gemma4_pair_paths(path)
    if not resolved:
        return False
    for key in ("target_model", "assistant_model"):
        half = resolved.get(key)
        if not half or not cached_model_is_complete(Path(half)):
            return False
    return True


def _repo_requires_qwen_mtplx_payload(repo_id: str) -> bool:
    lower = repo_id.lower()
    return lower.startswith("youssofal/qwen3.") and "mtplx" in lower


def _repo_requires_mtplx_mtp_sidecar(repo_id: str) -> bool:
    if _repo_requires_qwen_mtplx_payload(repo_id):
        return True
    try:
        from mtplx.model_catalog import catalog_model_for_repo
    except Exception:
        return False
    entry = catalog_model_for_repo(repo_id)
    if entry is None:
        return False
    return (not entry.ar_only) and entry.id != "gemma4-optimized-speed"


def _cached_model_ready_for_repo(
    path: Path,
    repo_id: str,
    *,
    revision: str | None = None,
    require_publisher_evidence: bool = False,
) -> bool:
    if not cached_model_is_complete(path):
        return False
    if path.parent.name == "snapshots":
        if not _has_tokenizer_files(path):
            return False
        if _repo_requires_mtplx_mtp_sidecar(repo_id) and not _index_contains_embedded_mtp(path):
            contract = _read_json_dict(path / "mtplx_runtime.json")
            if not _mtp_sidecar_exists(path, contract):
                return False
    if repo_id.casefold() == LAGUNA_S_2_1_REPO_ID.casefold():
        if not _source_marker_matches(
            path,
            repo_id=repo_id,
            revision=LAGUNA_S_2_1_REVISION,
            require_publisher_evidence=require_publisher_evidence,
        ):
            return False
        try:
            _validate_pinned_laguna_files(path, repo_id)
        except RuntimeError:
            return False
    else:
        if not _source_marker_matches(
            path,
            repo_id=repo_id,
            revision=revision,
            require_publisher_evidence=require_publisher_evidence,
        ):
            return False
    if _repo_requires_qwen_mtplx_payload(repo_id) and not validate_mtplx_model_files(path).get("ok"):
        return False
    return _repo_folder_identity_problem(path, repo_id) is None


def _repo_folder_identity_problem(path: Path, repo_id: str) -> str | None:
    """Why a complete folder under ``repo_id``'s name is another build of it, or None.

    The catalog pins what some packs must say about themselves (their own
    mtplx-pack.json), because a name alone served a research build as the
    published pack. Imported here because the catalog imports this module.
    """

    from mtplx.model_catalog import repo_folder_identity_problem

    return repo_folder_identity_problem(path, repo_id)


def _hf_home_reuse_disabled() -> bool:
    return (os.environ.get("MTPLX_DISABLE_HF_HOME_REUSE") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _hf_home_env_set() -> bool:
    return any(
        bool((os.environ.get(name) or "").strip())
        for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME")
    )


def hf_hub_cache_dir() -> Path:
    """Resolve the shared Hugging Face hub cache root dynamically."""
    for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        raw = (os.environ.get(env_name) or "").strip()
        if raw:
            return Path(raw).expanduser()
    hf_home = (os.environ.get("HF_HOME") or "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    try:
        from huggingface_hub import constants

        hub_cache = getattr(constants, "HF_HUB_CACHE", None)
        if hub_cache:
            return Path(hub_cache).expanduser()
    except Exception:
        pass
    return Path.home() / ".cache" / "huggingface" / "hub"


def _hf_cache_overridden() -> bool:
    if _hf_home_env_set():
        return True
    try:
        from huggingface_hub import constants

        default = str((Path.home() / ".cache" / "huggingface" / "hub").expanduser())
        current = str(Path(getattr(constants, "HF_HUB_CACHE", "")).expanduser())
        return bool(current) and os.path.normcase(current) != os.path.normcase(default)
    except Exception:
        return False


def _should_scan_hf_hub_cache(cache_dir: str | Path | None) -> bool:
    if _hf_home_reuse_disabled():
        return False
    if cache_dir is None or _hf_cache_overridden():
        return True
    try:
        return (
            Path(cache_dir).expanduser().resolve(strict=False)
            == model_cache_dir(None).expanduser().resolve(strict=False)
        )
    except OSError:
        return False


def _resolve_hf_dir_snapshot(
    repo_root: Path,
    repo_id: str | None = None,
    *,
    require_complete: bool = True,
    revision: str | None = None,
    complete_fn: Callable[[Path], bool] | None = None,
) -> Path | None:
    if not repo_root.is_dir():
        return None
    snapshots_dir = repo_root / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    candidates: list[Path] = []
    seen: set[str] = set()
    refs_dir = repo_root / "refs"
    requested_rev = str(revision).strip() if revision is not None else ""
    if requested_rev:
        if "/" in requested_rev or "\\" in requested_rev or requested_rev in {".", ".."}:
            return None
        ref_file = refs_dir / requested_rev
        if ref_file.is_file():
            try:
                rev = ref_file.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                rev = ""
            if rev and "/" not in rev and "\\" not in rev and rev not in {".", ".."}:
                snap = snapshots_dir / rev
                key = os.path.normcase(str(snap))
                if key not in seen:
                    seen.add(key)
                    candidates.append(snap)
        direct_snap = snapshots_dir / requested_rev
        key = os.path.normcase(str(direct_snap))
        if key not in seen:
            seen.add(key)
            candidates.append(direct_snap)
    else:
        ref_files: list[Path] = []
        if refs_dir.is_dir():
            main_ref = refs_dir / "main"
            if main_ref.is_file():
                ref_files.append(main_ref)
            ref_files.extend(
                p
                for p in sorted(refs_dir.iterdir())
                # macOS leaves binary AppleDouble sidecars beside real files on
                # exFAT/FAT volumes (refs/._main next to refs/main); they are
                # not refs and are not UTF-8.
                if p.is_file() and p.name != "main" and not p.name.startswith(".")
            )
        for ref_file in ref_files:
            try:
                rev = ref_file.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                continue
            if not rev or "/" in rev or "\\" in rev or rev in {".", ".."}:
                continue
            snap = snapshots_dir / rev
            key = os.path.normcase(str(snap))
            if key not in seen:
                seen.add(key)
                candidates.append(snap)
        try:
            snapshot_dirs = sorted(
                (p for p in snapshots_dir.iterdir() if p.is_dir() and not p.name.startswith(".")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            snapshot_dirs = []
        for snap in snapshot_dirs:
            key = os.path.normcase(str(snap))
            if key not in seen:
                seen.add(key)
                candidates.append(snap)

    for snap in candidates:
        if not snap.is_dir():
            continue
        if not require_complete:
            return snap
        if complete_fn is not None:
            if not complete_fn(snap):
                continue
            if repo_id is not None:
                if _repo_requires_mtplx_mtp_sidecar(repo_id) and not _index_contains_embedded_mtp(snap):
                    contract = _read_json_dict(snap / "mtplx_runtime.json")
                    if not _mtp_sidecar_exists(snap, contract):
                        continue
                if repo_id.casefold() == LAGUNA_S_2_1_REPO_ID.casefold():
                    if not _source_marker_matches(
                        snap, repo_id=repo_id, revision=LAGUNA_S_2_1_REVISION
                    ):
                        continue
                    try:
                        _validate_pinned_laguna_files(snap, repo_id)
                    except RuntimeError:
                        continue
                elif revision is not None and not _source_marker_matches(
                    snap, repo_id=repo_id, revision=revision
                ):
                    continue
                if _repo_requires_qwen_mtplx_payload(repo_id) and not validate_mtplx_model_files(snap).get("ok"):
                    continue
                if _repo_folder_identity_problem(snap, repo_id) is not None:
                    continue
            return snap
        if repo_id is not None:
            ready = (
                _cached_model_ready_for_repo(snap, repo_id)
                if revision is None
                else _cached_model_ready_for_repo(snap, repo_id, revision=revision)
            )
            if ready:
                return snap
        elif cached_model_is_complete(snap) and _has_tokenizer_files(snap):
            return snap
    return None


def resolve_hf_repo_snapshot(
    repo_id: str,
    hub_cache: str | Path | None = None,
    *,
    require_complete: bool = True,
    revision: str | None = None,
) -> Path | None:
    """Resolve ``repo_id`` inside a Hugging Face hub cache (`models--Org--Repo/snapshots/<rev>`)."""
    root = Path(hub_cache).expanduser() if hub_cache is not None else hf_hub_cache_dir()
    repo_dir = root / f"models--{safe_model_name(repo_id)}"
    return _resolve_hf_dir_snapshot(
        repo_dir,
        repo_id,
        require_complete=require_complete,
        revision=revision,
    )


def hf_repo_id_from_cache_dir(repo_root: Path, snapshot: Path | None = None) -> str | None:
    if snapshot is not None:
        marker = read_source_marker(snapshot)
        recorded = (marker or {}).get("repo_id")
        if isinstance(recorded, str) and "/" in recorded:
            return recorded
    name = repo_root.name
    if not name.startswith("models--"):
        return None
    rest = name[len("models--") :]
    if "--" not in rest:
        return None
    org, repo = rest.split("--", 1)
    if not org or not repo:
        return None
    return f"{org}/{repo}"


def iter_hf_cache_models(
    hub_cache: str | Path | None = None,
    *,
    require_complete: bool = True,
) -> list[tuple[str, Path]]:
    """Return ``(repo_id, snapshot_path)`` pairs discovered under a Hugging Face hub cache."""
    root = Path(hub_cache).expanduser() if hub_cache is not None else hf_hub_cache_dir()
    if not root.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    try:
        children = sorted(root.iterdir())
    except OSError:
        return []
    for child in children:
        if not child.is_dir() or not child.name.startswith("models--"):
            continue
        inferred_repo = hf_repo_id_from_cache_dir(child)
        snap = _resolve_hf_dir_snapshot(child, inferred_repo, require_complete=require_complete)
        if snap is None:
            continue
        repo_id = hf_repo_id_from_cache_dir(child, snap)
        if not repo_id:
            continue
        if require_complete and not _cached_model_ready_for_repo(snap, repo_id):
            continue
        found.append((repo_id, snap))
    return found


def huggingface_cache_path(repo_id: str, *, revision: str | None = None) -> Path | None:
    """Locate ``repo_id`` in the shared Hugging Face cache, or return ``None``.

    Honors ``HF_HUB_CACHE``, ``HUGGINGFACE_HUB_CACHE``, ``HF_HOME``, and
    ``~/.cache/huggingface/hub`` dynamically without network access.
    """

    if _hf_home_reuse_disabled():
        return None
    hub_cache = hf_hub_cache_dir()
    direct = resolve_hf_repo_snapshot(repo_id, hub_cache=hub_cache, revision=revision)
    if direct is not None:
        return direct
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        return None
    try:
        resolved = Path(
            snapshot_download(
                repo_id,
                revision=revision,
                local_files_only=True,
                cache_dir=str(hub_cache),
            )
        )
    except Exception:
        return None
    if not resolved.is_dir():
        return None
    ready = (
        _cached_model_ready_for_repo(resolved, repo_id)
        if revision is None
        else _cached_model_ready_for_repo(resolved, repo_id, revision=revision)
    )
    return resolved if ready else None


def resolve_model_path(
    model_ref: str,
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
) -> Path:
    local = Path(model_ref).expanduser()
    if local.exists():
        return local
    repo_id = repo_id_from_model_ref(model_ref)
    if repo_id is None:
        raise FileNotFoundError(f"Model path is not available locally: {local}")
    for root in model_library_roots(cache_dir, search_dirs=search_dirs):
        cached = root / safe_model_name(repo_id)
        if _cached_model_ready_for_repo(cached, repo_id):
            return cached
        # Branded local builds (forge output, `mtplx models` rows) live under
        # the bare repo basename. Require explicit publisher evidence (pull
        # marker, publisher-qualified target, or resolved Hub snapshot) so a
        # Publisher/Repo lookup never reuses an unmarked folder from another
        # publisher.
        if "/" in repo_id:
            branded = root / repo_id.split("/", 1)[1]
            if branded != cached and _cached_model_ready_for_repo(
                branded, repo_id, require_publisher_evidence=True
            ):
                return branded
        hf_in_root = resolve_hf_repo_snapshot(repo_id, hub_cache=root)
        if hf_in_root is not None:
            return hf_in_root
    # Last local step before the download hint: the machine-wide Hugging Face
    # cache. MTPLX's own library roots stay first so existing installs resolve
    # where they always did, and the shared snapshot is held to the same
    # contract gate, so a half-downloaded copy is skipped rather than served.
    shared = huggingface_cache_path(repo_id)
    if shared is not None and _cached_model_ready_for_repo(shared, repo_id):
        return shared
    # A complete folder under this name that is another build was passed over:
    # say so, so its owner knows why the download is asked for.
    others: list[str] = []
    for root in model_library_roots(cache_dir, search_dirs=search_dirs):
        names = [safe_model_name(repo_id)] + ([repo_id.split("/", 1)[1]] if "/" in repo_id else [])
        for name in dict.fromkeys(names):
            folder = root / name
            if cached_model_is_complete(folder):
                problem = _repo_folder_identity_problem(folder, repo_id)
                if problem:
                    others.append(f"{folder} is not served: {problem}.")
    raise FileNotFoundError(
        " ".join([f"Model {repo_id} is not cached.", *others, f"Run: mtplx pull {repo_id}"])
    )


def _configured_mtp_file(contract: dict[str, Any] | None, config: dict[str, Any] | None) -> str | None:
    for source in (config, contract):
        extra = source.get("mlx_lm_extra_tensors", {}) if isinstance(source, dict) else {}
        if isinstance(extra, dict) and extra.get("mtp_file"):
            return str(extra["mtp_file"])
    if isinstance(contract, dict):
        for key in ("mtp_file", "mtp_sidecar_file"):
            value = contract.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return None


def _mtp_sidecar_candidates(path: Path, contract: dict[str, Any] | None = None) -> list[str]:
    config: dict[str, Any] | None = None
    config_path = path / "config.json"
    if config_path.exists():
        try:
            loaded = json.loads(config_path.read_text(encoding="utf-8"))
            config = loaded if isinstance(loaded, dict) else None
        except Exception:
            config = None
    candidates: list[str] = []
    configured = _configured_mtp_file(contract, config)
    if configured:
        candidates.append(configured)
    candidates.extend(MTP_SIDECAR_FALLBACKS)
    result: list[str] = []
    for rel in candidates:
        if rel not in result:
            result.append(rel)
    return result


def _mtp_sidecar_exists(path: Path, contract: dict[str, Any] | None = None) -> bool:
    for rel in _mtp_sidecar_candidates(path, contract):
        if _is_nonzero_file(path / rel):
            return True
    return False


def validate_mtplx_model_files(path: Path) -> dict[str, Any]:
    from mtplx.tokenizers.qwen4_encoder import resolve_tokenizer_json_path

    missing = []
    for name in REQUIRED_MTPLX_MODEL_FILES:
        if name == "tokenizer.json":
            if resolve_tokenizer_json_path(path) is None:
                missing.append(name)
        elif not _is_nonzero_file(path / name):
            missing.append(name)
    contract: dict[str, Any] | None = None
    contract_error: str | None = None
    contract_path = path / "mtplx_runtime.json"
    if contract_path.exists():
        try:
            loaded = json.loads(contract_path.read_text(encoding="utf-8"))
            contract = loaded if isinstance(loaded, dict) else None
        except Exception as exc:
            contract_error = str(exc)
    sidecar_candidates = _mtp_sidecar_candidates(path, contract)
    if not _mtp_sidecar_exists(path, contract):
        missing.append("mtp sidecar")
    ngram_missing = missing_ngram_sidecar_files(path)
    for rel in ngram_missing:
        if rel not in missing:
            missing.append(rel)
    required_files = list(REQUIRED_MTPLX_MODEL_FILES) + [sidecar_candidates[0]]
    declared_ngram, ngram_required = declared_ngram_sidecar_paths(path)
    if declared_ngram or ngram_required:
        primary_ngram = declared_ngram or "ngram-table.safetensors"
        if primary_ngram not in required_files:
            required_files.append(primary_ngram)
    return {
        "ok": not missing and contract_error is None,
        "required_files": required_files,
        "mtp_sidecar_candidates": sidecar_candidates,
        "missing_files": missing,
        "contract_present": contract_path.exists(),
        "contract_arch_id": contract.get("arch_id") if isinstance(contract, dict) else None,
        "contract_error": contract_error,
    }


def directory_size_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return total
    for child in path.rglob("*"):
        try:
            if child.is_file() or child.is_symlink():
                total += child.stat().st_size
        except OSError:
            continue
    return total


def manifest_bytes_on_disk(destination: Path, repo_files: Iterable[RepoFile]) -> int:
    """Bytes already landed for the files this download ships.

    Download progress used to be the byte count of the whole destination
    folder, so anything the folder held beyond the current manifest (shards
    from a superseded revision, staging leftovers from an interrupted hub
    transfer) counted as downloaded: the app showed more bytes than the repo
    has, at 100 percent, while still downloading. Only manifest files count
    here. A landed file counts when its size matches the Hub's (a mismatch is
    a stale copy the download discards and refetches), an in-flight
    ``*.incomplete`` partial counts up to its expected size, nothing else.
    """

    total = 0
    for repo_file in repo_files:
        try:
            target = _safe_destination_for_repo_file(
                destination, repo_file, allow_hf_cache_symlinks=True
            )
        except RuntimeError:
            continue
        expected = (
            repo_file.size_bytes
            if isinstance(repo_file.size_bytes, int) and repo_file.size_bytes >= 0
            else None
        )
        try:
            partial = target.with_name(target.name + ".incomplete")
            use_target = False
            if target.is_file():
                target_size = target.stat().st_size
                if expected is None or target_size == expected:
                    use_target = True
                    size = target_size
            if not use_target:
                size = partial.stat().st_size if partial.is_file() else 0
                if expected is not None:
                    size = min(size, expected)
        except OSError:
            continue
        total += size
    return total


def _repo_files_from_snapshot(
    remote_files: dict[str, dict[str, Any]] | None,
) -> list[RepoFile]:
    if not remote_files:
        return []
    return [
        RepoFile(
            path=name,
            size_bytes=entry.get("size") if isinstance(entry.get("size"), int) else None,
            blob_id=entry.get("blob_id") if isinstance(entry.get("blob_id"), str) else None,
            sha256=entry.get("sha256") if isinstance(entry.get("sha256"), str) else None,
        )
        for name, entry in remote_files.items()
    ]


# Stat-keyed digest memoization: avoids re-hashing 70+ GB of unchanged shards
# up to 5x across disk-headroom prediction, superseded-transfer pruning, and
# download skip checks during a single pull. Any change to size, mtime_ns, or
# inode invalidates the entry immediately.
_DIGEST_CACHE_LOCK = threading.Lock()
_DIGEST_CACHE_MAX = 512
_DIGEST_CACHE: dict[tuple[str, str, int, int, int], str] = {}


def _stat_digest_key(kind: str, path: Path) -> tuple[str, str, int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (kind, os.fspath(path), int(st.st_size), int(st.st_mtime_ns), int(st.st_ino))


def _digest_cache_get(key: tuple[str, str, int, int, int] | None) -> str | None:
    if key is None:
        return None
    with _DIGEST_CACHE_LOCK:
        return _DIGEST_CACHE.get(key)


def _digest_cache_put(key: tuple[str, str, int, int, int] | None, value: str) -> None:
    if key is None:
        return
    with _DIGEST_CACHE_LOCK:
        _DIGEST_CACHE[key] = value
        if len(_DIGEST_CACHE) > _DIGEST_CACHE_MAX:
            oldest = next(iter(_DIGEST_CACHE))
            _DIGEST_CACHE.pop(oldest, None)


def _file_sha256(path: Path) -> str | None:
    key = _stat_digest_key("sha256", path)
    cached = _digest_cache_get(key)
    if cached is not None:
        return cached
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(DOWNLOAD_CHUNK_SIZE), b""):
                digest.update(block)
        hex_digest = digest.hexdigest().lower()
    except OSError:
        return None
    _digest_cache_put(key, hex_digest)
    return hex_digest


def _file_git_blob_sha1(path: Path) -> str | None:
    key = _stat_digest_key("git_sha1", path)
    cached = _digest_cache_get(key)
    if cached is not None:
        return cached
    try:
        size = path.stat().st_size
        digest = hashlib.sha1()
        digest.update(f"blob {size}\0".encode("ascii"))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(DOWNLOAD_CHUNK_SIZE), b""):
                digest.update(block)
        hex_digest = digest.hexdigest().lower()
    except OSError:
        return None
    _digest_cache_put(key, hex_digest)
    return hex_digest


def _recorded_marker_file_identities(
    marker_path: Path,
    repo_id: str,
) -> dict[str, tuple[str | None, str | None]]:
    """Return ``{repo_rel_path: (blob_id, sha256)}`` recorded in a marker file."""

    try:
        recorded = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(recorded, dict):
        return {}
    recorded_repo = recorded.get("repo_id")
    if not isinstance(recorded_repo, str) or recorded_repo.casefold() != repo_id.casefold():
        return {}
    files = recorded.get("files")
    if not isinstance(files, dict):
        return {}
    out: dict[str, tuple[str | None, str | None]] = {}
    for path, entry in files.items():
        if not isinstance(entry, dict):
            continue
        blob_id = entry.get("blob_id")
        sha256 = entry.get("sha256")
        clean_blob = blob_id.strip() if isinstance(blob_id, str) and blob_id.strip() else None
        clean_sha = sha256.strip().lower() if isinstance(sha256, str) and sha256.strip() else None
        if clean_blob or clean_sha:
            out[path] = (clean_blob, clean_sha)
    return out


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _recorded_file_identities(
    destination: Path,
    repo_id: str,
    *,
    for_partial: bool = False,
) -> dict[str, tuple[str | None, str | None]]:
    """Per-file identities vouched by ``.mtplx-source.json`` and ``.mtplx-transfer.json``.

    Completed pulls remove ``.mtplx-transfer.json`` and persist per-file blob/sha256
    records in ``.mtplx-source.json``. When an update keeps old working finals on
    disk while streaming replacements into ``*.incomplete``, ``.mtplx-transfer.json``
    records ``"landed"`` with only the files whose verified replacement has actually
    been published via ``os.replace()``. ``for_partial=True`` consults all planned
    transfer files so ``*.incomplete`` partials resume safely; ``for_partial=False``
    never claims the replacement identity over an unreplaced or rolled-back final.
    """

    identities = _recorded_marker_file_identities(destination / SOURCE_MARKER_FILE, repo_id)
    transfer_path = destination / TRANSFER_MARKER_FILE
    transfer_ids = _recorded_marker_file_identities(transfer_path, repo_id)
    if not transfer_ids:
        return identities
    if for_partial:
        identities.update(transfer_ids)
        return identities
    raw_transfer = _read_json_dict(transfer_path)
    if isinstance(raw_transfer, dict) and "landed" in raw_transfer:
        landed = raw_transfer.get("landed")
        landed_set = {
            item for item in (landed if isinstance(landed, list) else [])
            if isinstance(item, str)
        }
        for rel_path, entry in transfer_ids.items():
            if rel_path in landed_set:
                identities[rel_path] = entry
        return identities
    identities.update(transfer_ids)
    return identities


def _recorded_transfer_blobs(destination: Path, repo_id: str) -> dict[str, str]:
    """Blob ids the transfer marker vouches for, by repo path."""

    return {
        path: blob_id
        for path, (blob_id, _sha256) in _recorded_marker_file_identities(
            destination / TRANSFER_MARKER_FILE, repo_id
        ).items()
        if blob_id
    }


def _identity_matches_repo_file(
    recorded: tuple[str | None, str | None] | None,
    repo_file: RepoFile,
) -> bool:
    if recorded is None:
        return False
    rec_blob, rec_sha256 = recorded
    target_sha256 = repo_file.sha256.strip().lower() if repo_file.sha256 else None
    target_blob = repo_file.blob_id.strip() if repo_file.blob_id else None
    if target_sha256:
        if rec_sha256:
            if rec_sha256 != target_sha256:
                return False
            if target_blob and rec_blob and rec_blob != target_blob:
                return False
            return True
        return bool(target_blob and rec_blob and rec_blob == target_blob)
    if target_blob:
        return bool(rec_blob and rec_blob == target_blob)
    return False


def normalize_repair_files(
    repair_files: Iterable[str] | None,
) -> tuple[str, ...]:
    """Validate and normalize pack-relative POSIX paths for ``--repair-file``.

    Strips redundant leading ``./`` segments and rejects empty paths,
    absolute paths, backslashes, trailing slashes, and ``..`` traversal.
    """

    if not repair_files:
        return ()
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in repair_files:
        if not isinstance(raw, str):
            raise ValueError(f"invalid --repair-file path: {raw!r}")
        text = raw.strip()
        if not text or "\x00" in text or "\\" in text:
            raise ValueError(f"invalid --repair-file path: {raw!r}")
        if (
            text.startswith("/")
            or text.startswith("~")
            or text.endswith("/")
            or bool(PureWindowsPath(text).drive)
        ):
            raise ValueError(
                f"--repair-file must be a relative path inside the pack root: {raw!r}"
            )
        raw_parts = text.split("/")
        if any(part == ".." for part in raw_parts):
            raise ValueError(
                f"--repair-file must not contain '..' path traversal: {raw!r}"
            )
        parts = [part for part in raw_parts if part not in ("", ".")]
        if not parts:
            raise ValueError(
                f"--repair-file must name a file inside the pack root: {raw!r}"
            )
        clean = "/".join(parts)
        if clean not in seen:
            seen.add(clean)
            normalized.append(clean)
    return tuple(normalized)


def _validate_repair_files_published(
    repair_files: Sequence[str],
    published_names: Iterable[str],
    *,
    repo_id: str,
    revision: str | None = None,
) -> None:
    """Fail closed if any requested ``--repair-file`` is absent from the remote revision."""
    if not repair_files:
        return
    available = set(published_names)
    missing = [rel for rel in repair_files if rel not in available]
    if not missing:
        return
    rev_note = f" (revision {revision})" if revision else ""
    joined = ", ".join(missing)
    raise PullTransferError(
        f"{repo_id}{rev_note}: requested --repair-file target(s) are not published "
        f"in the remote revision: {joined}",
        phase="metadata",
        file=missing[0],
    )


def _landed_file_matches_repo_file(
    target: Path,
    repo_file: RepoFile,
    *,
    recorded: tuple[str | None, str | None] | None,
    allow_unvouched_without_digest: bool = True,
    force_repair: bool = False,
) -> bool:
    """Confirm whether an already-landed file matches ``repo_file``'s identity.

    Prevents same-size updated shards from being silently skipped after a
    previous completed pull removed ``.mtplx-transfer.json``.
    """

    if force_repair:
        return False
    try:
        actual_size = target.stat().st_size
    except OSError:
        return False
    if repo_file.size_bytes is not None and actual_size != repo_file.size_bytes:
        return False
    if repo_file.size_bytes is None and actual_size <= 0:
        return False

    has_target_identity = bool(repo_file.sha256 or repo_file.blob_id)
    if not has_target_identity:
        return True
    if recorded is not None:
        return _identity_matches_repo_file(recorded, repo_file)
    if repo_file.sha256:
        actual_sha = _file_sha256(target)
        return actual_sha is not None and actual_sha == repo_file.sha256.strip().lower()
    if repo_file.blob_id and _is_commit_sha(repo_file.blob_id):
        actual_git_sha = _file_git_blob_sha1(target)
        return (
            actual_git_sha is not None
            and actual_git_sha == repo_file.blob_id.strip().lower()
        )
    return allow_unvouched_without_digest


def _predict_kept_manifest_bytes(
    destination: Path,
    *,
    repo_id: str,
    repo_files: Iterable[RepoFile],
    discard_unvouched: bool = False,
    repair_files: Iterable[str] = (),
) -> int:
    """Compute bytes already on disk that will survive ``_discard_superseded_transfers``.

    Pure read-only preflight helper so disk-headroom checks can run BEFORE
    deleting any existing revision's working shards.
    """

    if not destination.is_dir():
        return 0
    repair_set = set(repair_files)
    landed_recorded = _recorded_file_identities(destination, repo_id, for_partial=False)
    partial_recorded = _recorded_file_identities(destination, repo_id, for_partial=True)
    total = 0
    for repo_file in repo_files:
        if repo_file.path in repair_set:
            continue
        try:
            target = _safe_destination_for_repo_file(destination, repo_file)
        except RuntimeError:
            continue
        if target.is_file() and _landed_file_matches_repo_file(
            target,
            repo_file,
            recorded=landed_recorded.get(repo_file.path),
            allow_unvouched_without_digest=not discard_unvouched,
        ):
            try:
                total += target.stat().st_size
            except OSError:
                pass
            continue
        partial = target.with_name(target.name + ".incomplete")
        if partial.is_file() and _identity_matches_repo_file(
            partial_recorded.get(repo_file.path), repo_file
        ):
            try:
                total += partial.stat().st_size
            except OSError:
                pass
    return total


def _verify_candidate_against_source_manifest(
    candidate: Path,
    path_marker: dict[str, Any] | None,
    *,
    repo_id: str,
) -> bool:
    """Verify every file recorded in ``.mtplx-source.json`` against real on-disk digests.

    Used when an interrupted ``.mtplx-transfer.json`` marker coexists with a
    previously completed ``.mtplx-source.json``: an interrupted update to
    revision B may already have overwritten one or more of revision A's shards,
    so revision A may only be reused if every file in A's manifest is proven
    intact on disk by content digest (SHA-256 or Git blob SHA-1) and no extra
    files from B were left behind.
    """

    if not isinstance(path_marker, dict):
        return False
    files = path_marker.get("files")
    if not isinstance(files, dict) or not files:
        return False
    transfer_marker = _read_json_dict(candidate / TRANSFER_MARKER_FILE)
    if not isinstance(transfer_marker, dict):
        return False
    transfer_repo = transfer_marker.get("repo_id")
    if (
        isinstance(transfer_repo, str)
        and transfer_repo.strip()
        and transfer_repo.casefold() != repo_id.casefold()
    ):
        return False

    for rel_path, entry in files.items():
        if not isinstance(rel_path, str) or not isinstance(entry, dict):
            return False
        size = entry.get("size")
        try:
            target = _safe_destination_for_repo_file(
                candidate,
                RepoFile(
                    path=rel_path,
                    size_bytes=size if isinstance(size, int) else None,
                ),
                allow_hf_cache_symlinks=True,
            )
        except RuntimeError:
            return False
        if not target.is_file():
            return False
        try:
            actual_size = target.stat().st_size
        except OSError:
            return False
        if isinstance(size, int) and actual_size != size:
            return False
        sha256 = entry.get("sha256")
        blob_id = entry.get("blob_id")
        if isinstance(sha256, str) and sha256.strip():
            actual_sha = _file_sha256(target)
            if actual_sha is None or actual_sha != sha256.strip().lower():
                return False
        elif isinstance(blob_id, str) and _is_commit_sha(blob_id):
            actual_git_sha = _file_git_blob_sha1(target)
            if actual_git_sha is None or actual_git_sha != blob_id.strip().lower():
                return False
        else:
            # No verifiable content digest for this file — cannot prove the
            # interrupted transfer did not overwrite it with same-size bytes.
            return False

    transfer_files = transfer_marker.get("files")
    if isinstance(transfer_files, dict):
        for extra_rel in transfer_files:
            if not isinstance(extra_rel, str) or extra_rel in files:
                continue
            try:
                extra_target = _safe_destination_for_repo_file(
                    candidate,
                    RepoFile(path=extra_rel, size_bytes=None),
                    allow_hf_cache_symlinks=True,
                )
            except RuntimeError:
                return False
            if extra_target.exists():
                return False
    return True


def _discard_superseded_transfers(
    destination: Path,
    *,
    repo_id: str,
    repo_files: Iterable[RepoFile],
    discard_unvouched: bool = False,
    keep_landed: bool = True,
    repair_files: Iterable[str] = (),
) -> None:
    """Drop stale ``*.incomplete`` partials that do not belong to this snapshot.

    By default (``keep_landed=True``), already-landed working files stay readable
    on disk while replacements stream into sibling ``*.incomplete`` files and are
    atomically swapped in via ``os.replace()`` only after size + digest verify.
    """

    if not destination.is_dir():
        return
    repair_set = set(repair_files)
    partial_recorded = _recorded_file_identities(destination, repo_id, for_partial=True)
    landed_recorded = (
        None
        if keep_landed
        else _recorded_file_identities(destination, repo_id, for_partial=False)
    )
    for repo_file in repo_files:
        try:
            target = _safe_destination_for_repo_file(destination, repo_file)
        except RuntimeError:
            continue
        force_repair = repo_file.path in repair_set
        partial = target.with_name(target.name + ".incomplete")
        same_partial_identity = _identity_matches_repo_file(
            partial_recorded.get(repo_file.path), repo_file
        )
        if partial.is_file() and (force_repair or not same_partial_identity):
            partial.unlink()
        if force_repair:
            partial.with_name(partial.name + ".aria2").unlink(missing_ok=True)
        if (
            not keep_landed
            and landed_recorded is not None
            and target.is_file()
            and not _landed_file_matches_repo_file(
                target,
                repo_file,
                recorded=landed_recorded.get(repo_file.path),
                allow_unvouched_without_digest=not discard_unvouched,
                force_repair=force_repair,
            )
        ):
            target.unlink()


def _record_transfer(
    destination: Path,
    *,
    repo_id: str,
    revision: str | None,
    repo_files: Iterable[RepoFile],
    repair_files: Iterable[str] = (),
) -> None:
    """Write the transfer marker: which blob/sha256 every file of this pull comes from.

    ``files`` vouches for in-flight ``*.incomplete`` partials; ``landed`` lists only
    paths whose verified replacement has been atomically renamed onto the final file,
    so an interrupted update never vouches for replacement bytes over an untouched
    or rolled-back final file.
    """

    repair_set = set(repair_files)
    files: dict[str, dict[str, str]] = {}
    for repo_file in repo_files:
        entry: dict[str, str] = {}
        if repo_file.blob_id:
            entry["blob_id"] = repo_file.blob_id
        if repo_file.sha256:
            entry["sha256"] = repo_file.sha256
        if entry:
            files[repo_file.path] = entry
    transfer_path = destination / TRANSFER_MARKER_FILE
    existing = _read_json_dict(transfer_path)
    preserved_landed: list[str] = []
    if (
        isinstance(existing, dict)
        and isinstance(existing.get("repo_id"), str)
        and existing["repo_id"].casefold() == repo_id.casefold()
        and isinstance(existing.get("landed"), list)
        and isinstance(existing.get("files"), dict)
    ):
        old_files = existing["files"]
        for rel in existing["landed"]:
            if (
                isinstance(rel, str)
                and rel not in repair_set
                and rel in files
                and old_files.get(rel) == files[rel]
            ):
                preserved_landed.append(rel)
    _write_json_atomic(
        transfer_path,
        {
            "schema": 2,
            "repo_id": repo_id,
            "revision": revision,
            "files": files,
            "landed": sorted(set(preserved_landed)),
        },
    )


def _mark_transfer_file_landed(destination: Path, rel_path: str) -> None:
    transfer_path = destination / TRANSFER_MARKER_FILE
    payload = _read_json_dict(transfer_path)
    if not isinstance(payload, dict):
        return
    landed_raw = payload.get("landed")
    landed = [p for p in (landed_raw if isinstance(landed_raw, list) else []) if isinstance(p, str)]
    if rel_path in landed:
        return
    landed.append(rel_path)
    payload["schema"] = 2
    payload["landed"] = sorted(set(landed))
    _write_json_atomic(transfer_path, payload)


def scrub_transfer_marker_for_restored(
    destination: Path,
    restored_paths: Iterable[str],
) -> None:
    """Remove rolled-back files from ``.mtplx-transfer.json`` landed/vouched state.

    Guarantees a rollback never leaves a transfer marker claiming replacement
    identity over restored pre-update bytes.
    """

    transfer_path = destination / TRANSFER_MARKER_FILE
    payload = _read_json_dict(transfer_path)
    if not isinstance(payload, dict):
        return
    restored = {str(rel) for rel in restored_paths if str(rel).strip()}
    if not restored:
        return
    files = payload.get("files")
    if not isinstance(files, dict):
        files = {}
    else:
        files = dict(files)
    landed_raw = payload.get("landed")
    landed = [
        p
        for p in (landed_raw if isinstance(landed_raw, list) else [])
        if isinstance(p, str) and p not in restored
    ]
    for rel in restored:
        try:
            target = _safe_destination_for_repo_file(
                destination, RepoFile(path=rel, size_bytes=None)
            )
            partial_exists = target.with_name(target.name + ".incomplete").is_file()
        except RuntimeError:
            partial_exists = False
        if not partial_exists:
            files.pop(rel, None)
    if not files and not landed:
        transfer_path.unlink(missing_ok=True)
        return
    payload["schema"] = 2
    payload["files"] = files
    payload["landed"] = sorted(set(landed))
    _write_json_atomic(transfer_path, payload)


def stale_transient_bytes(destination: Path, repo_files: Iterable[RepoFile]) -> tuple[int, int]:
    """Leftover transients under ``destination`` as (bytes, file count).

    ``*.incomplete`` partials that belong to no manifest file, and anything
    under the hub cache's ``.cache`` staging tree. They are what inflated the
    download panel; they are reported so the user knows the folder holds
    them, never removed here.
    """

    if not destination.is_dir():
        return 0, 0
    manifest: set[Path] = set()
    for repo_file in repo_files:
        try:
            target = _safe_destination_for_repo_file(
                destination, repo_file, allow_hf_cache_symlinks=True
            )
        except RuntimeError:
            continue
        manifest.add(target)
        manifest.add(target.with_name(target.name + ".incomplete"))
    total = 0
    count = 0
    for child in destination.rglob("*"):
        try:
            if not child.is_file() or child in manifest:
                continue
            parts = child.relative_to(destination).parts
            if child.suffix != ".incomplete" and ".cache" not in parts:
                continue
            total += child.stat().st_size
            count += 1
        except OSError:
            continue
    return total, count


def _model_bytes_without_transients(path: Path) -> int:
    """The folder's bytes minus the ``.cache`` staging tree and partials, for
    caches whose manifest is unknown (pulls older than the 2.9 marker)."""

    if not path.exists():
        return 0
    total = 0
    for child in path.rglob("*"):
        try:
            if ".cache" in child.relative_to(path).parts:
                continue
            if child.is_file() and child.suffix != ".incomplete":
                total += child.stat().st_size
        except OSError:
            continue
    return total


def _emit_download_progress(callback: DownloadProgressCallback | None, payload: dict[str, Any]) -> None:
    if callback is None:
        return
    try:
        callback(payload)
    except Exception:
        # Progress reporting must never break a model download.
        return


def _hub_runtime() -> tuple[Any, Callable[..., str], Callable[[], Any], Callable[..., dict[str, str]], Callable[[Any], None]]:
    """Import the small Hub surface used by the app installer.

    Tests often patch ``huggingface_hub`` with a lightweight module object, so
    this helper keeps the imports forgiving while still using the official Hub
    helpers when they are available.
    """

    try:
        hf_hub = importlib.import_module("huggingface_hub")
    except Exception as exc:
        raise RuntimeError(f"huggingface_hub is required for mtplx pull: {exc}") from exc

    try:
        from huggingface_hub.utils import build_hf_headers, hf_raise_for_status
    except Exception:

        def build_hf_headers(**_kwargs: Any) -> dict[str, str]:
            return {}

        def hf_raise_for_status(response: Any) -> None:
            raise_for_status = getattr(response, "raise_for_status", None)
            if callable(raise_for_status):
                raise_for_status()
            elif int(getattr(response, "status_code", 200)) >= 400:
                raise RuntimeError(f"Hugging Face request failed with HTTP {response.status_code}")

    required = ["hf_hub_url", "get_session", "HfApi"]
    missing = [name for name in required if not hasattr(hf_hub, name)]
    if missing:
        raise RuntimeError(
            "huggingface_hub is too old for structured mtplx pull "
            f"(missing {', '.join(missing)})"
        )
    return (
        hf_hub.HfApi,
        hf_hub.hf_hub_url,
        hf_hub.get_session,
        build_hf_headers,
        hf_raise_for_status,
    )


def _classify_pull_error(
    exc: BaseException,
    repo_id: str,
    *,
    status_code: int | None = None,
) -> str:
    if status_code is None:
        status_code = _hub_status_code(exc)
    if status_code in {401, 403}:
        return (
            f"Hugging Face denied access to {repo_id}. "
            "Sign in with an access token or request access, then retry."
        )
    if status_code == 404:
        return f"Hugging Face could not find {repo_id}. Check the model name, then retry."
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "Not enough disk space to finish the model download. Free space, then retry."
    certificate_failure = _certificate_verify_failure(exc)
    if certificate_failure is not None:
        return (
            "The secure connection to Hugging Face could not be verified. This "
            "usually means a company proxy inspects HTTPS traffic and signs it "
            "with its own certificate. macOS, Safari and curl trust that "
            "certificate through the keychain, and MTPLX reads the keychain too, "
            "so the proxy's root certificate is missing there or not trusted. "
            "Ask your IT team to install it, or for the certificate as a .pem "
            "file: set SSL_CERT_FILE and REQUESTS_CA_BUNDLE to its path and retry. "
            # The wrapped error's own text, not the outermost wrapper's: a bug
            # report needs the line that names the certificate problem.
            f"Details: {sanitize_download_text(certificate_failure)}"
        )
    return sanitize_download_text(str(exc))


def _certificate_verify_failure(exc: BaseException) -> BaseException | None:
    """The TLS certificate verification failure in ``exc``'s chain, if any (#495).

    httpx and huggingface_hub wrap the ``ssl`` error, sometimes more than
    once, and some wrappers keep only its text.
    """

    import ssl

    seen: set[int] = set()
    cursor: BaseException | None = exc
    while cursor is not None and id(cursor) not in seen:
        seen.add(id(cursor))
        if isinstance(cursor, ssl.SSLCertVerificationError):
            return cursor
        if "CERTIFICATE_VERIFY_FAILED" in str(cursor):
            return cursor
        cursor = cursor.__cause__ or cursor.__context__
    return None


def _hf_cache_blobs_root(canonical_destination: Path) -> Path | None:
    """Return ``<repo_cache>/blobs`` if ``canonical_destination`` is inside an HF cache snapshot."""
    found: Path | None = None
    for candidate in (canonical_destination, *canonical_destination.parents):
        snapshots_dir = candidate.parent
        if snapshots_dir.name != "snapshots":
            continue
        repo_cache_root = snapshots_dir.parent
        if not repo_cache_root.name.startswith("models--"):
            continue
        raw_blobs = repo_cache_root / "blobs"
        if raw_blobs.is_symlink():
            continue
        blobs_dir = raw_blobs.resolve(strict=False)
        if blobs_dir.is_dir():
            # Prefer the outermost HF repo root so a nested subdir cannot spoof blobs/.
            found = blobs_dir
    return found


def _is_valid_hf_cache_blob_symlink(link_path: Path, canonical_destination: Path) -> bool:
    """Return True iff ``link_path`` is a leaf symlink resolving inside this HF repo's ``blobs/``.

    Since huggingface_hub 1.32 a large file lies once for all repos in the cache's own
    ``blobs/<2 hex>/<hash>``, and the repo's blob is a link to it.
    """
    blobs_root = _hf_cache_blobs_root(canonical_destination)
    if blobs_root is None:
        return False
    try:
        resolved = link_path.resolve(strict=False)
    except OSError:
        return False
    stores = (blobs_root, blobs_root.parent.parent / "blobs")
    return any(store in resolved.parents for store in stores)


def _safe_destination_for_repo_file(
    destination: Path,
    repo_file: RepoFile,
    *,
    allow_hf_cache_symlinks: bool = False,
) -> Path:
    raw = str(repo_file.path)
    posix = PurePosixPath(raw)
    windows = PureWindowsPath(raw)
    if (
        not raw.strip()
        or posix.is_absolute()
        or windows.is_absolute()
        or ".." in posix.parts
        or ".." in windows.parts
    ):
        raise RuntimeError(f"unsafe file path in Hugging Face repo: {repo_file.path}")
    target = destination.joinpath(*posix.parts)
    if destination.is_symlink():
        raise RuntimeError(f"unsafe model destination symlink: {destination}")
    canonical_destination = destination.resolve(strict=False)
    cursor = destination
    last_idx = len(posix.parts) - 1
    for idx, part in enumerate(posix.parts):
        cursor = cursor / part
        if cursor.is_symlink():
            if (
                allow_hf_cache_symlinks
                and idx == last_idx
                and _is_valid_hf_cache_blob_symlink(cursor, canonical_destination)
            ):
                continue
            raise RuntimeError(
                f"unsafe symlink component in Hugging Face repo path: {repo_file.path}"
            )
    try:
        target.parent.resolve(strict=False).relative_to(canonical_destination)
    except ValueError as exc:
        raise RuntimeError(
            f"unsafe file path in Hugging Face repo: {repo_file.path}"
        ) from exc
    return target


def _emit_current_download_size(
    callback: DownloadProgressCallback | None,
    *,
    repo_id: str,
    destination: Path,
    total_bytes: int | None,
    started_at: float,
    last_emit_at: float,
    last_emit_size: int,
    file_path: str | None = None,
    measure: Callable[[], int] | None = None,
) -> tuple[float, int]:
    now = time.monotonic()
    current_size = measure() if measure is not None else directory_size_bytes(destination)
    interval = max(0.001, now - last_emit_at)
    delta = current_size - last_emit_size
    reported_size = min(current_size, total_bytes) if total_bytes else current_size
    _emit_download_progress(
        callback,
        {
            "event": "progress",
            "repo_id": repo_id,
            "path": str(destination),
            "file": file_path,
            "size_bytes": reported_size,
            "total_bytes": total_bytes,
            "delta_bytes": delta,
            "rate_bps": float(max(0, delta)) / interval,
            "elapsed_s": now - started_at,
            "interval_s": interval,
            "stalled_s": 0,
            "message": "Downloading model files",
        },
    )
    return now, current_size


def _open_hub_stream(session: Any, url: str, headers: dict[str, str]) -> Any:
    stream = getattr(session, "stream", None)
    if callable(stream):
        return stream(
            "GET",
            url,
            headers=headers,
            follow_redirects=True,
            timeout=60,
        )
    return session.get(url, headers=headers, stream=True, timeout=(10, 60))


def _iter_response_bytes(response: Any) -> Iterator[bytes]:
    iter_content = getattr(response, "iter_content", None)
    if callable(iter_content):
        yield from iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE)
        return
    iter_bytes = getattr(response, "iter_bytes", None)
    if callable(iter_bytes):
        yield from iter_bytes(chunk_size=DOWNLOAD_CHUNK_SIZE)
        return
    raise RuntimeError("Hugging Face response does not support byte streaming")


def _range_source(
    session: Any,
    response: Any,
    hub_url: str,
    hub_headers: dict[str, str],
    hf_raise_for_status: Callable[[Any], None],
) -> Callable[[int, int], Iterator[bytes]]:
    """Reads ranges of the file behind ``response``.

    At the address the hub sent that request on to, which saves asking the hub for every range.
    Such an address expires: a range it refuses, and those after it, go through the hub again.
    """

    address = str(getattr(response, "url", None) or hub_url)
    same_host = urlsplit(address).netloc.lower() == urlsplit(hub_url).netloc.lower()
    # The token belongs to the hub, never to where it keeps its files.
    headers = {k: v for k, v in hub_headers.items() if same_host or k.lower() != "authorization"}
    source = [(address, headers)]

    def read(first: int, last: int) -> Iterator[bytes]:
        url, headers = source[0]
        with _open_hub_stream(session, url, {**headers, "Range": f"bytes={first}-{last}"}) as part:
            served = _parse_content_range(_header_value_ci(part.headers, "Content-Range") or "")
            if part.status_code != 206 or served is None or served[0] != first:
                source[0] = (hub_url, hub_headers)
                hf_raise_for_status(part)
                raise _RangeMismatchError(f"asked for bytes {first}-{last}, got HTTP {part.status_code}")
            yield from _iter_response_bytes(part)

    return read


def _download_repo_file(
    repo_file: RepoFile,
    *,
    repo_id: str,
    revision: str | None,
    destination: Path,
    session: Any,
    hf_hub_url: Callable[..., str],
    build_hf_headers: Callable[..., dict[str, str]],
    hf_raise_for_status: Callable[[Any], None],
    callback: DownloadProgressCallback | None,
    total_bytes: int | None,
    started_at: float,
    progress_interval_s: float,
    last_emit_at: float,
    last_emit_size: int,
    measure: Callable[[], int] | None = None,
    token: str | bool | None = None,
    recorded_identities: dict[str, tuple[str | None, str | None]] | None = None,
    repair_files: Iterable[str] = (),
    max_retries: int = DEFAULT_DOWNLOAD_MAX_RETRIES,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> tuple[float, int]:
    if token is None:
        token = hf_token_for_download()
    target = _safe_destination_for_repo_file(destination, repo_file)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_size = repo_file.size_bytes
    force_repair = repo_file.path in repair_files
    if target.exists() and _landed_file_matches_repo_file(
        target,
        repo_file,
        recorded=(recorded_identities or {}).get(repo_file.path),
        allow_unvouched_without_digest=(recorded_identities is None),
        force_repair=force_repair,
    ):
        return last_emit_at, last_emit_size

    # Keep any existing working ``target`` readable on disk while streaming the
    # replacement into its sibling ``*.incomplete`` path; only atomic replace
    # once size + digest verify.
    partial = target.with_name(target.name + ".incomplete")
    if force_repair and partial.exists():
        partial.unlink(missing_ok=True)
    existing = partial.stat().st_size if partial.exists() else 0
    if expected_size is not None and existing > expected_size:
        partial.unlink()
        existing = 0

    digest: Any = None
    hashed_bytes = -1

    def _sync_digest(current_size: int) -> None:
        nonlocal digest, hashed_bytes
        if not repo_file.sha256:
            digest = None
            hashed_bytes = current_size
            return
        if digest is not None and hashed_bytes == current_size:
            return
        new_digest = hashlib.sha256()
        seen = 0
        if current_size > 0 and partial.exists():
            with partial.open("rb") as handle:
                for block in iter(lambda: handle.read(DOWNLOAD_CHUNK_SIZE), b""):
                    new_digest.update(block)
                    seen += len(block)
        digest = new_digest
        hashed_bytes = seen

    ranges: range_download.RangeReader | None = None

    def _measure_with_memory() -> int:
        on_disk = measure() if measure is not None else directory_size_bytes(destination)
        return on_disk + (ranges.waiting if ranges is not None else 0)

    def _land(landed: Path, *, last_bytes_at: float, attempts: int) -> None:
        actual_size = landed.stat().st_size
        _sync_digest(actual_size)
        if digest is not None and digest.hexdigest().lower() != repo_file.sha256.strip().lower():
            landed.unlink(missing_ok=True)
            raise PullTransferError(
                f"corrupt download for {repo_file.path}: the bytes on disk do not "
                "match the file on Hugging Face. The partial was discarded; run the pull again.",
                phase="verify",
                file=repo_file.path,
                elapsed_since_last_bytes_s=max(0.0, time.monotonic() - last_bytes_at),
                attempts=attempts,
            )
        if digest is None and repo_file.blob_id and _is_commit_sha(repo_file.blob_id):
            actual_git_sha = _file_git_blob_sha1(landed)
            if actual_git_sha is None or actual_git_sha != repo_file.blob_id.strip().lower():
                landed.unlink(missing_ok=True)
                raise PullTransferError(
                    f"corrupt download for {repo_file.path}: the bytes on disk do not "
                    "match the Git blob digest on Hugging Face. The partial was discarded; "
                    "run the pull again.",
                    phase="verify",
                    file=repo_file.path,
                    elapsed_since_last_bytes_s=max(0.0, time.monotonic() - last_bytes_at),
                    attempts=attempts,
                )
        landed.replace(target)
        _mark_transfer_file_landed(destination, repo_file.path)

    _sync_digest(existing)
    max_retries = max(0, int(max_retries))
    retries_used = 0
    signed_403_refreshes = 0
    last_bytes_at = time.monotonic()

    while True:
        _check_cancel(
            cancel_event,
            phase="download",
            file_path=repo_file.path,
            last_bytes_at=last_bytes_at,
        )
        existing = partial.stat().st_size if partial.exists() else 0
        if expected_size is not None and existing > expected_size:
            partial.unlink(missing_ok=True)
            existing = 0
        _sync_digest(existing)

        headers = dict(build_hf_headers(token=token) or {})
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        # Always reopen the canonical Hub resolve URL so expired presigned CDN
        # redirect URLs refresh cleanly on every retry.
        canonical_url = hf_hub_url(
            repo_id=repo_id, filename=repo_file.path, revision=revision
        )
        attempt_status: int | None = None
        retry_after_s: float | None = None
        signed_redirect_403 = False
        response_expected_size: int | None = expected_size
        range_end_inclusive: int | None = None
        has_verifiable_digest = bool(
            repo_file.sha256 or (repo_file.blob_id and _is_commit_sha(repo_file.blob_id))
        )
        try:
            response_stream = _open_hub_stream(session, canonical_url, headers)
            with response_stream as response:
                status_code = int(getattr(response, "status_code", 200))
                attempt_status = status_code
                retry_after_s = _parse_retry_after_seconds(response)
                resp_headers = getattr(response, "headers", None)
                if status_code == 403 and _is_signed_redirect_403(response, canonical_url):
                    signed_redirect_403 = True
                    hf_raise_for_status(response)
                    raise RuntimeError("HTTP 403 from redirected signed URL")
                if status_code == 200:
                    if existing > 0:
                        partial.unlink(missing_ok=True)
                        existing = 0
                        if repo_file.sha256:
                            digest = hashlib.sha256()
                        hashed_bytes = 0
                    if response_expected_size is None and resp_headers is not None:
                        content_encoding = (_header_value_ci(resp_headers, "Content-Encoding") or "").strip().lower()
                        if not content_encoding or content_encoding == "identity":
                            raw_length = _header_value_ci(resp_headers, "Content-Length")
                            if raw_length is not None and raw_length.strip().isdigit():
                                response_expected_size = int(raw_length.strip())
                elif status_code == 206:
                    raw_range = (
                        _header_value_ci(resp_headers, "Content-Range")
                        if resp_headers is not None
                        else None
                    )
                    parsed_range = _parse_content_range(raw_range) if raw_range else None
                    invalid_range = (
                        parsed_range is None
                        or parsed_range[0] != existing
                        or (
                            expected_size is not None
                            and parsed_range[2] is not None
                            and parsed_range[2] != expected_size
                        )
                    )
                    if resp_headers is None and expected_size is not None:
                        invalid_range = False
                    if invalid_range:
                        partial.unlink(missing_ok=True)
                        existing = 0
                        digest = hashlib.sha256() if repo_file.sha256 else None
                        hashed_bytes = 0
                        raise _RangeMismatchError(
                            f"invalid 206 Content-Range for {repo_file.path}: "
                            f"expected start {headers.get('Range') or f'bytes={existing}-'}, got {raw_range!r}"
                        )
                    if parsed_range is not None:
                        if parsed_range[1] is not None:
                            range_end_inclusive = parsed_range[1]
                        if parsed_range[2] is not None:
                            if expected_size is None:
                                expected_size = parsed_range[2]
                            response_expected_size = expected_size
                        elif expected_size is None and not has_verifiable_digest:
                            partial.unlink(missing_ok=True)
                            existing = 0
                            digest = None
                            hashed_bytes = 0
                            raise _RangeMismatchError(
                                f"indeterminate 206 Content-Range total for {repo_file.path}: "
                                f"{raw_range!r} without manifest size or digest"
                            )
                elif existing > 0 and status_code == 416:
                    if expected_size is not None and existing == expected_size:
                        _land(
                            partial,
                            last_bytes_at=last_bytes_at,
                            attempts=retries_used + 1,
                        )
                        return _emit_current_download_size(
                            callback,
                            repo_id=repo_id,
                            destination=destination,
                            total_bytes=total_bytes,
                            started_at=started_at,
                            last_emit_at=last_emit_at,
                            last_emit_size=last_emit_size,
                            file_path=repo_file.path,
                            measure=_measure_with_memory,
                        )
                    partial.unlink(missing_ok=True)
                    existing = 0
                    digest = hashlib.sha256() if repo_file.sha256 else None
                    hashed_bytes = 0
                    raise _RangeMismatchError(
                        f"HTTP 416 Range Not Satisfiable for {repo_file.path} at offset {headers.get('Range')}"
                    )
                elif status_code in RETRYABLE_HTTP_STATUS_CODES:
                    hf_raise_for_status(response)
                    raise RuntimeError(f"HTTP {status_code} for {repo_file.path}")
                hf_raise_for_status(response)
                ranges = None
                if (
                    expected_size is not None
                    and expected_size - existing >= 2 * range_download.PART_BYTES
                    # After an error the rest comes over one connection.
                    and retries_used == 0
                    and (status_code == 206 or _header_value_ci(resp_headers, "Accept-Ranges") == "bytes")
                ):
                    hub_headers = {k: v for k, v in headers.items() if k != "Range"}
                    ranges = range_download.RangeReader(
                        _range_source(session, response, canonical_url, hub_headers, hf_raise_for_status),
                        start=existing,
                        size=expected_size,
                    )
                    response.close()
                mode = "ab" if existing > 0 else "wb"
                chunks = _iter_response_bytes(response) if ranges is None else iter(ranges)
                with partial.open(mode) as handle, contextlib.closing(chunks):
                    for chunk in chunks:
                        _check_cancel(
                            cancel_event,
                            phase="download",
                            file_path=repo_file.path,
                            last_bytes_at=last_bytes_at,
                        )
                        now = time.monotonic()
                        if chunk:
                            handle.write(chunk)
                            handle.flush()  # progress reads the size of the file
                            if digest is not None:
                                digest.update(chunk)
                            hashed_bytes += len(chunk)
                            last_bytes_at = now
                        if now - last_emit_at >= progress_interval_s:
                            last_emit_at, last_emit_size = _emit_current_download_size(
                                callback,
                                repo_id=repo_id,
                                destination=destination,
                                total_bytes=total_bytes,
                                started_at=started_at,
                                last_emit_at=last_emit_at,
                                last_emit_size=last_emit_size,
                                file_path=repo_file.path,
                                measure=_measure_with_memory,
                            )
            actual_size = partial.stat().st_size if partial.exists() else 0
            effective_expected = (
                expected_size if expected_size is not None else response_expected_size
            )
            if range_end_inclusive is not None and actual_size < range_end_inclusive + 1:
                raise _ShortDownloadBodyError(
                    f"incomplete 206 range for {repo_file.path}: "
                    f"expected at least {range_end_inclusive + 1} bytes, got {actual_size}"
                )
            if effective_expected is not None and actual_size != effective_expected:
                if actual_size < effective_expected:
                    raise _ShortDownloadBodyError(
                        f"incomplete download for {repo_file.path}: "
                        f"expected {effective_expected} bytes, got {actual_size}"
                    )
                partial.unlink(missing_ok=True)
                digest = hashlib.sha256() if repo_file.sha256 else None
                hashed_bytes = 0
                raise _ShortDownloadBodyError(
                    f"oversized download for {repo_file.path}: "
                    f"expected {effective_expected} bytes, got {actual_size}"
                )
            _land(partial, last_bytes_at=last_bytes_at, attempts=retries_used + 1)
            return _emit_current_download_size(
                callback,
                repo_id=repo_id,
                destination=destination,
                total_bytes=total_bytes,
                started_at=started_at,
                last_emit_at=last_emit_at,
                last_emit_size=last_emit_size,
                file_path=repo_file.path,
                measure=_measure_with_memory,
            )
        except DownloadCancelledError:
            raise
        except KeyboardInterrupt as exc:
            raise DownloadCancelledError(
                "download cancelled",
                cancel_origin="signal_or_interrupt",
                phase="download",
                file=repo_file.path,
                elapsed_since_last_bytes_s=max(0.0, time.monotonic() - last_bytes_at),
            ) from exc
        except PullTransferError:
            raise
        except Exception as exc:
            exc_response = getattr(exc, "response", None)
            exc_status = _hub_status_code(exc)
            error_status = (
                exc_status
                if exc_status is not None
                else (
                    attempt_status
                    if attempt_status is not None and attempt_status >= 400
                    else None
                )
            )
            if retry_after_s is None and exc_response is not None:
                retry_after_s = _parse_retry_after_seconds(exc_response)
            if not signed_redirect_403 and exc_response is not None:
                signed_redirect_403 = _is_signed_redirect_403(exc_response, canonical_url)

            can_retry = False
            reason_text = sanitize_download_text(
                f"HTTP {error_status}: {exc}"
                if error_status is not None and str(error_status) not in str(exc)
                else str(exc) or type(exc).__name__
            )
            if signed_redirect_403:
                if (
                    signed_403_refreshes < _SIGNED_REDIRECT_403_MAX_REFRESHES
                    and retries_used < max_retries
                ):
                    signed_403_refreshes += 1
                    can_retry = True
                    reason_text = (
                        "HTTP 403 from signed redirect URL; refreshing canonical URL"
                    )
            elif (
                retries_used < max_retries
                and (
                    error_status in RETRYABLE_HTTP_STATUS_CODES
                    or _is_retryable_download_exception(exc)
                )
                and not _is_permanent_download_error(exc)
            ):
                can_retry = True

            now = time.monotonic()
            stalled_s = max(0.0, now - last_bytes_at)
            if not can_retry:
                message = _classify_pull_error(
                    exc, repo_id, status_code=error_status
                )
                raise PullTransferError(
                    message,
                    phase="download",
                    file=repo_file.path,
                    http_status=error_status,
                    elapsed_since_last_bytes_s=stalled_s,
                    attempts=retries_used + 1,
                ) from exc

            retries_used += 1
            delay_s = _compute_retry_delay_s(
                retries_used,
                retry_after_s=retry_after_s,
            )
            byte_offset = partial.stat().st_size if partial.exists() else 0
            _emit_download_progress(
                callback,
                {
                    "event": "retrying",
                    "repo_id": repo_id,
                    "path": str(destination),
                    "phase": "download",
                    "file": repo_file.path,
                    "attempt": retries_used,
                    "max_attempts": max_retries,
                    "byte_offset": byte_offset,
                    "http_status": error_status,
                    "reason": reason_text,
                    "next_delay_s": round(delay_s, 3),
                    "stalled_s": round(stalled_s, 3),
                    "elapsed_s": round(now - started_at, 3),
                },
            )
            _wait_retry_backoff(
                delay_s,
                cancel_event=cancel_event,
                phase="download",
                file_path=repo_file.path,
                last_bytes_at=last_bytes_at,
                sleep_fn=sleep_fn,
            )


def _resolve_download_backend(requested: str) -> tuple[str, str | None]:
    backend = requested.strip().lower()
    if backend not in {"auto", "python", "aria2"}:
        raise ValueError(
            "download backend must be one of: auto, python, aria2"
        )
    aria2c = shutil.which("aria2c")
    if backend == "python":
        return "python", None
    if aria2c:
        return "aria2", aria2c
    if backend == "aria2":
        raise RuntimeError(
            "aria2 download backend requested, but aria2c is not installed. "
            "Install it with `brew install aria2` or use --download-backend python."
        )
    return "python", None


def _download_repo_files_with_aria2(
    repo_files: list[RepoFile],
    *,
    executable: str,
    repo_id: str,
    revision: str | None,
    destination: Path,
    hf_hub_url: Callable[..., str],
    build_hf_headers: Callable[..., dict[str, str]],
    token: str | bool | None,
    callback: DownloadProgressCallback | None,
    total_bytes: int | None,
    started_at: float,
    progress_interval_s: float,
    last_emit_at: float,
    last_emit_size: int,
    recorded_identities: dict[str, tuple[str | None, str | None]] | None = None,
    repair_files: Iterable[str] = (),
) -> tuple[float, int]:
    from mtplx.aria2_downloader import Aria2Download, run_aria2_downloads

    repair_set = set(repair_files)
    headers = tuple(
        f"{name}: {value}" for name, value in build_hf_headers(token=token).items()
    )
    downloads: list[Aria2Download] = []
    repo_files_by_output: dict[Path, RepoFile] = {}
    settled_bytes = 0
    for repo_file in repo_files:
        target = _safe_destination_for_repo_file(destination, repo_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        expected_size = repo_file.size_bytes
        force_repair = repo_file.path in repair_set
        if target.exists() and _landed_file_matches_repo_file(
            target,
            repo_file,
            recorded=(recorded_identities or {}).get(repo_file.path),
            allow_unvouched_without_digest=(recorded_identities is None),
            force_repair=force_repair,
        ):
            settled_bytes += (
                expected_size if expected_size is not None else target.stat().st_size
            )
            continue

        partial = target.with_name(target.name + ".incomplete")
        if force_repair:
            partial.unlink(missing_ok=True)
            partial.with_name(partial.name + ".aria2").unlink(missing_ok=True)
        elif (
            expected_size is not None
            and partial.exists()
            and partial.stat().st_size > expected_size
        ):
            partial.unlink()
        downloads.append(
            Aria2Download(
                url=hf_hub_url(
                    repo_id=repo_id,
                    filename=repo_file.path,
                    revision=revision,
                ),
                output=partial,
                headers=headers,
                expected_size=expected_size,
                sha256=repo_file.sha256,
                display_name=repo_file.path,
            )
        )
        repo_files_by_output[partial] = repo_file

    def report(completed: int, rate_bps: float, file_path: str | None) -> None:
        nonlocal last_emit_at, last_emit_size
        now = time.monotonic()
        current_size = settled_bytes + completed
        interval = max(0.001, now - last_emit_at)
        reported_size = min(current_size, total_bytes) if total_bytes else current_size
        _emit_download_progress(
            callback,
            {
                "event": "progress",
                "repo_id": repo_id,
                "path": str(destination),
                "file": file_path,
                "size_bytes": reported_size,
                "total_bytes": total_bytes,
                "delta_bytes": current_size - last_emit_size,
                "rate_bps": max(0.0, rate_bps),
                "elapsed_s": now - started_at,
                "interval_s": interval,
                "stalled_s": 0,
                "message": "Downloading model files with aria2c",
            },
        )
        last_emit_at = now
        last_emit_size = current_size

    run_aria2_downloads(
        downloads,
        executable=executable,
        progress_callback=report if callback is not None else None,
        progress_interval_s=progress_interval_s,
    )
    for download in downloads:
        partial = download.output
        if not partial.is_file():
            raise RuntimeError(
                f"aria2c did not produce a completed file for {download.display_name}"
            )
        if (
            download.expected_size is not None
            and partial.stat().st_size != download.expected_size
        ):
            raise RuntimeError(
                f"incomplete download for {download.display_name}: expected "
                f"{download.expected_size} bytes, got {partial.stat().st_size}"
            )
        repo_file = repo_files_by_output[partial]
        if (
            not repo_file.sha256
            and repo_file.blob_id
            and _is_commit_sha(repo_file.blob_id)
        ):
            actual_git_sha = _file_git_blob_sha1(partial)
            if (
                actual_git_sha is None
                or actual_git_sha != repo_file.blob_id.strip().lower()
            ):
                partial.unlink(missing_ok=True)
                partial.with_name(partial.name + ".aria2").unlink(missing_ok=True)
                raise PullTransferError(
                    f"corrupt download for {download.display_name}: the bytes on disk do not "
                    "match the Git blob digest on Hugging Face. The partial was discarded; "
                    "run the pull again.",
                    phase="verify",
                    file=download.display_name,
                )
        target = partial.with_name(partial.name.removesuffix(".incomplete"))
        partial.replace(target)
        _mark_transfer_file_landed(destination, download.display_name)
    return _emit_current_download_size(
        callback,
        repo_id=repo_id,
        destination=destination,
        total_bytes=total_bytes,
        started_at=started_at,
        last_emit_at=last_emit_at,
        last_emit_size=last_emit_size,
        measure=lambda: manifest_bytes_on_disk(destination, repo_files),
    )


def _fetch_model_info_with_retry(
    api: Any,
    *,
    repo_id: str,
    revision: str | None,
    destination: Path | None = None,
    callback: DownloadProgressCallback | None = None,
    max_retries: int = DEFAULT_DOWNLOAD_MAX_RETRIES,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> tuple[Any, str | bool]:
    started_at = time.monotonic()
    retries_used = 0
    max_retries = max(0, int(max_retries))
    while True:
        _check_cancel(cancel_event, phase="metadata", last_bytes_at=started_at)
        try:
            return _model_info_with_anonymous_fallback(
                api, repo_id=repo_id, revision=revision
            )
        except DownloadCancelledError:
            raise
        except KeyboardInterrupt as exc:
            raise DownloadCancelledError(
                "download cancelled",
                cancel_origin="signal_or_interrupt",
                phase="metadata",
                elapsed_since_last_bytes_s=max(0.0, time.monotonic() - started_at),
            ) from exc
        except Exception as exc:
            status = _hub_status_code(exc)
            now = time.monotonic()
            stalled_s = max(0.0, now - started_at)
            if retries_used >= max_retries or not _is_retryable_download_exception(exc):
                raise PullTransferError(
                    _classify_pull_error(exc, repo_id),
                    phase="metadata",
                    http_status=status,
                    elapsed_since_last_bytes_s=stalled_s,
                    attempts=retries_used + 1,
                ) from exc
            retries_used += 1
            retry_after_s = _parse_retry_after_seconds(getattr(exc, "response", None))
            delay_s = _compute_retry_delay_s(retries_used, retry_after_s=retry_after_s)
            _emit_download_progress(
                callback,
                {
                    "event": "retrying",
                    "repo_id": repo_id,
                    "path": str(destination) if destination is not None else None,
                    "phase": "metadata",
                    "file": None,
                    "attempt": retries_used,
                    "max_attempts": max_retries,
                    "byte_offset": 0,
                    "http_status": status,
                    "reason": sanitize_download_text(str(exc) or type(exc).__name__),
                    "next_delay_s": round(delay_s, 3),
                    "stalled_s": round(stalled_s, 3),
                    "elapsed_s": round(stalled_s, 3),
                },
            )
            _wait_retry_backoff(
                delay_s,
                cancel_event=cancel_event,
                phase="metadata",
                last_bytes_at=started_at,
                sleep_fn=sleep_fn,
            )


def _download_snapshot_with_structured_progress(
    *,
    repo_id: str,
    revision: str | None,
    destination: Path,
    progress_callback: DownloadProgressCallback | None,
    progress_interval_s: float,
    download_backend: str = "python",
    aria2c_path: str | None = None,
    headroom_bytes: int = 5 * 1024**3,
    max_retries: int = DEFAULT_DOWNLOAD_MAX_RETRIES,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    repair_files: Sequence[str] = (),
) -> tuple[Path, int | None]:
    normalized_repairs = normalize_repair_files(repair_files)
    repair_set = set(normalized_repairs)
    HfApi, hf_hub_url, get_session, build_hf_headers, hf_raise_for_status = _hub_runtime()
    # The metadata call settles which credential this pull uses (the
    # resolved token, or anonymous after a rejected stored token); every
    # file below sends the same one.
    info, token = _fetch_model_info_with_retry(
        HfApi(),
        repo_id=repo_id,
        revision=revision,
        destination=destination,
        callback=progress_callback,
        max_retries=max_retries,
        cancel_event=cancel_event,
        sleep_fn=sleep_fn,
    )
    siblings = getattr(info, "siblings", None) or []
    repo_files: list[RepoFile] = []
    for sibling in siblings:
        name = getattr(sibling, "rfilename", None) or getattr(sibling, "path", None)
        if not isinstance(name, str) or not name.strip():
            continue
        size = getattr(sibling, "size", None)
        blob_id = getattr(sibling, "blob_id", None)
        repo_files.append(
            RepoFile(
                path=name,
                size_bytes=size if isinstance(size, int) else None,
                blob_id=blob_id if isinstance(blob_id, str) and blob_id else None,
                sha256=_sibling_lfs_sha256(sibling),
            )
        )
    if not repo_files:
        raise PullTransferError(
            f"Hugging Face repo {repo_id} did not return downloadable files.",
            phase="metadata",
        )
    for repo_file in repo_files:
        _safe_destination_for_repo_file(destination, repo_file)
    if normalized_repairs:
        _validate_repair_files_published(
            normalized_repairs,
            (rf.path for rf in repo_files),
            repo_id=repo_id,
            revision=revision,
        )
    total_bytes = sum(
        repo_file.size_bytes
        for repo_file in repo_files
        if isinstance(repo_file.size_bytes, int) and repo_file.size_bytes > 0
    ) or None
    predicted_kept = _predict_kept_manifest_bytes(
        destination,
        repo_id=repo_id,
        repo_files=repo_files,
        discard_unvouched=True,
        repair_files=repair_set,
    )
    disk_root = destination.parent if destination.parent.exists() else destination
    _require_download_disk_headroom(
        disk_root,
        total_bytes=total_bytes,
        started_size_bytes=predicted_kept,
        headroom_bytes=headroom_bytes,
    )
    pre_identities = _recorded_file_identities(destination, repo_id, for_partial=False)
    _discard_superseded_transfers(
        destination,
        repo_id=repo_id,
        repo_files=repo_files,
        discard_unvouched=True,
        keep_landed=True,
        repair_files=repair_set,
    )
    destination.mkdir(parents=True, exist_ok=True)
    _record_transfer(
        destination,
        repo_id=repo_id,
        revision=revision,
        repo_files=repo_files,
        repair_files=repair_set,
    )

    session = get_session()

    def measure() -> int:
        return manifest_bytes_on_disk(destination, repo_files)

    started_at = time.monotonic()
    last_emit_at = started_at
    last_emit_size = measure()
    if download_backend == "aria2":
        if not aria2c_path:
            raise RuntimeError("aria2 download backend has no aria2c executable")
        try:
            _download_repo_files_with_aria2(
                repo_files,
                executable=aria2c_path,
                repo_id=repo_id,
                revision=revision,
                destination=destination,
                hf_hub_url=hf_hub_url,
                build_hf_headers=build_hf_headers,
                token=token,
                callback=progress_callback,
                total_bytes=total_bytes,
                started_at=started_at,
                progress_interval_s=max(0.1, progress_interval_s),
                last_emit_at=last_emit_at,
                last_emit_size=last_emit_size,
                recorded_identities=pre_identities,
                repair_files=repair_set,
            )
        except PullTransferError:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            raise PullTransferError(
                _classify_pull_error(exc, repo_id),
                phase="download",
                http_status=_hub_status_code(exc),
            ) from exc
        return destination, total_bytes

    for repo_file in repo_files:
        try:
            last_emit_at, last_emit_size = _download_repo_file(
                repo_file,
                repo_id=repo_id,
                revision=revision,
                destination=destination,
                session=session,
                hf_hub_url=hf_hub_url,
                build_hf_headers=build_hf_headers,
                hf_raise_for_status=hf_raise_for_status,
                token=token,
                callback=progress_callback,
                total_bytes=total_bytes,
                started_at=started_at,
                progress_interval_s=max(0.1, progress_interval_s),
                last_emit_at=last_emit_at,
                last_emit_size=last_emit_size,
                measure=measure,
                recorded_identities=pre_identities,
                repair_files=repair_set,
                max_retries=max_retries,
                cancel_event=cancel_event,
                sleep_fn=sleep_fn,
            )
        except (PullTransferError, DownloadCancelledError):
            raise
        except Exception as exc:
            raise PullTransferError(
                _classify_pull_error(exc, repo_id),
                phase="download",
                file=repo_file.path,
                http_status=_hub_status_code(exc),
            ) from exc
    return destination, total_bytes


def _hardlink_or_copy_file(src: Path, dst: Path) -> None:
    """Link ``src`` to ``dst`` without extra disk bytes when possible, else copy."""
    if src.is_symlink() or dst.is_symlink():
        raise RuntimeError(f"refusing to stage through symlink: {src} -> {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


_DIR_LOCKS_GUARD = threading.Lock()
_DIR_LOCKS: dict[str, threading.Lock] = {}
_ACTIVE_PRIMARY_STAGES: set[str] = set()


def _open_lockfile_fd(lock_path: Path) -> int:
    if lock_path.is_symlink():
        raise RuntimeError(f"refusing to lock through symlink: {lock_path}")
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    return os.open(lock_path, flags, 0o600)


@contextlib.contextmanager
def _directory_update_lock(lock_path: Path) -> Iterator[None]:
    """Serialize directory swap/recovery across threads and processes via flock."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve(strict=False))
    with _DIR_LOCKS_GUARD:
        thread_lock = _DIR_LOCKS.get(key)
        if thread_lock is None:
            thread_lock = threading.Lock()
            _DIR_LOCKS[key] = thread_lock
    try:
        import fcntl as _fcntl
    except ImportError:
        _fcntl = None
    with thread_lock:
        fd = _open_lockfile_fd(lock_path)
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_EX)
            try:
                yield
            finally:
                if _fcntl is not None:
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)


@contextlib.contextmanager
def _acquire_staging_dir(destination: Path, suffix: str) -> Iterator[Path]:
    """Claim the resumable primary staging dir, or isolate a unique sibling if busy."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    primary = destination.parent / f".{destination.name}.{suffix}"
    if primary.is_symlink():
        raise RuntimeError(f"refusing to stage through symlink: {primary}")
    stage_lock = destination.parent / f".{destination.name}.{suffix}.lock"
    key = str(primary.resolve(strict=False))
    try:
        import fcntl as _fcntl
    except ImportError:
        _fcntl = None
    claimed_primary = False
    fd: int | None = None
    with _DIR_LOCKS_GUARD:
        if key not in _ACTIVE_PRIMARY_STAGES:
            _ACTIVE_PRIMARY_STAGES.add(key)
            claimed_primary = True
    if claimed_primary:
        try:
            fd = _open_lockfile_fd(stage_lock)
            if _fcntl is not None:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    fd = None
                    with _DIR_LOCKS_GUARD:
                        _ACTIVE_PRIMARY_STAGES.discard(key)
                    claimed_primary = False
        except BaseException:
            if fd is not None:
                os.close(fd)
            with _DIR_LOCKS_GUARD:
                _ACTIVE_PRIMARY_STAGES.discard(key)
            raise
    if claimed_primary:
        try:
            yield primary
        finally:
            try:
                if fd is not None:
                    if _fcntl is not None:
                        _fcntl.flock(fd, _fcntl.LOCK_UN)
                    os.close(fd)
            finally:
                with _DIR_LOCKS_GUARD:
                    _ACTIVE_PRIMARY_STAGES.discard(key)
    else:
        unique = (
            destination.parent
            / f".{destination.name}.{suffix}.{os.getpid()}.{secrets.token_hex(6)}"
        )
        yield unique


def _recover_interrupted_directory_swap(destination: Path, backup: Path) -> None:
    """Restore ``backup`` -> ``destination`` if a crash interrupted an atomic swap."""
    if not destination.exists() and backup.is_dir() and not backup.is_symlink():
        os.replace(backup, destination)


def _atomic_swap_directory(staging: Path, destination: Path, backup: Path) -> None:
    """Atomically swap verified ``staging`` dir into ``destination`` with rollback."""
    if destination.is_symlink() or staging.is_symlink() or backup.is_symlink():
        raise RuntimeError(f"refusing atomic directory swap involving symlink: {destination}")
    moved_old = False
    if destination.exists():
        if backup.exists():
            shutil.rmtree(backup)
        os.replace(destination, backup)
        moved_old = True
    try:
        os.replace(staging, destination)
    except BaseException:
        if moved_old and not destination.exists() and backup.exists():
            os.replace(backup, destination)
        raise
    if moved_old and backup.exists():
        shutil.rmtree(backup, ignore_errors=True)


def _directory_has_resumable_partials(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    try:
        for candidate in directory.rglob("*.incomplete"):
            if candidate.is_file() and candidate.stat().st_size > 0:
                return True
    except OSError:
        return False
    return False


def _verify_staged_manifest_files(
    staging: Path,
    repo_files: Iterable[RepoFile],
) -> None:
    """Verify every manifest entry landed inside ``staging`` with size & digest."""
    for repo_file in repo_files:
        target = _safe_destination_for_repo_file(staging, repo_file)
        if not target.is_file():
            raise PullTransferError(
                f"staged download is incomplete: missing {repo_file.path}",
                phase="verify",
                file=repo_file.path,
            )
        actual_size = target.stat().st_size
        if repo_file.size_bytes is not None and actual_size != repo_file.size_bytes:
            raise PullTransferError(
                f"staged download size mismatch for {repo_file.path}: "
                f"expected {repo_file.size_bytes}, got {actual_size}",
                phase="verify",
                file=repo_file.path,
            )
        if repo_file.sha256:
            actual_sha = _file_sha256(target)
            if actual_sha is None or actual_sha != repo_file.sha256.strip().lower():
                raise PullTransferError(
                    f"staged download digest mismatch for {repo_file.path}",
                    phase="verify",
                    file=repo_file.path,
                )
        elif repo_file.blob_id and _is_commit_sha(repo_file.blob_id):
            actual_git_sha = _file_git_blob_sha1(target)
            if actual_git_sha is None or actual_git_sha != repo_file.blob_id.strip().lower():
                raise PullTransferError(
                    f"staged download Git blob digest mismatch for {repo_file.path}",
                    phase="verify",
                    file=repo_file.path,
                )


def pull_optional_component(
    repo_id: str,
    *,
    destination: Path,
    revision: str | None = None,
    progress_callback: DownloadProgressCallback | None = None,
    progress_interval_s: float = 0.4,
    download_backend: str = "python",
    headroom_bytes: int = 512 * 1024**2,
    max_retries: int = DEFAULT_DOWNLOAD_MAX_RETRIES,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Download/sync an optional sidecar component (e.g. DFlash2) into ``destination``.

    Stages every changed file inside a sibling hidden staging directory, verifies
    the complete revision, and only then atomically swaps the directory into
    ``destination`` so an interrupted update never mixes new config beside old
    weights or publishes a config-only drafter directory.
    """

    canonical_repo = repo_id_from_model_ref(repo_id) or repo_id
    use_system_trust_store()
    dest = Path(destination).expanduser().absolute()
    if dest.is_symlink():
        raise RuntimeError(f"refusing to write optional drafter through symlink: {dest}")
    backup_dir = dest.parent / f".{dest.name}.backup"
    swap_lock = dest.parent / f".{dest.name}.lock"
    if backup_dir.is_symlink() or swap_lock.is_symlink():
        raise RuntimeError(
            f"refusing to stage optional drafter through symlink: {backup_dir}"
        )
    if dest.parent.exists():
        with _directory_update_lock(swap_lock):
            _recover_interrupted_directory_swap(dest, backup_dir)
    selected_backend, aria2c_path = _resolve_download_backend(download_backend)
    remote_sha, remote_files = _query_repo_snapshot(canonical_repo, revision=revision)
    manifest = _repo_files_from_snapshot(remote_files)
    download_revision = (
        revision if _is_commit_sha(revision) else (remote_sha or revision)
    )
    total_bytes = (
        sum(
            entry["size"]
            for entry in (remote_files or {}).values()
            if isinstance(entry.get("size"), int) and entry["size"] > 0
        )
        or None
    )
    with _acquire_staging_dir(dest, "staging") as staging_dir:
        existing_dest_kept = (
            _predict_kept_manifest_bytes(
                dest,
                repo_id=canonical_repo,
                repo_files=manifest,
                discard_unvouched=True,
            )
            if manifest and dest.is_dir()
            else 0
        )
        existing_stage_kept = (
            _predict_kept_manifest_bytes(
                staging_dir,
                repo_id=canonical_repo,
                repo_files=manifest,
                discard_unvouched=True,
            )
            if manifest and staging_dir.is_dir()
            else 0
        )
        started_size = max(existing_dest_kept, existing_stage_kept)
        disk_root = dest.parent if dest.parent.exists() else dest
        _require_download_disk_headroom(
            disk_root,
            total_bytes=total_bytes,
            started_size_bytes=started_size,
            headroom_bytes=headroom_bytes,
        )
        resumed_existing = (dest.is_dir() or staging_dir.is_dir()) and started_size > 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        if staging_dir.exists():
            stage_transfer = _read_json_dict(staging_dir / TRANSFER_MARKER_FILE)
            stage_rev = stage_transfer.get("revision") if isinstance(stage_transfer, dict) else None
            stage_repo = stage_transfer.get("repo_id") if isinstance(stage_transfer, dict) else None
            same_stage = (
                isinstance(stage_repo, str)
                and stage_repo.casefold() == canonical_repo.casefold()
                and (download_revision is None or stage_rev == download_revision)
            )
            if not same_stage or not _directory_has_resumable_partials(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        if dest.is_dir() and manifest:
            # Hardlink unchanged matching files from live dest so unchanged shards
            # are neither re-downloaded nor modified in place.
            dest_identities = _recorded_file_identities(dest, canonical_repo, for_partial=False)
            dest_marker = read_source_marker(dest) or {}
            dest_marker_files = (
                dest_marker.get("files") if isinstance(dest_marker.get("files"), dict) else {}
            )
            dest_index_tensors: dict[str, list[str]] = {}
            dest_index_doc = _read_json_dict(dest / "model.safetensors.index.json")
            if isinstance(dest_index_doc, dict) and isinstance(
                dest_index_doc.get("weight_map"), dict
            ):
                for tkey, raw_shard in dest_index_doc["weight_map"].items():
                    if (
                        isinstance(tkey, str)
                        and tkey.strip()
                        and isinstance(raw_shard, str)
                        and raw_shard.strip()
                    ):
                        dest_index_tensors.setdefault(raw_shard.strip(), []).append(tkey)
            seeded_marker_files: dict[str, Any] = {}
            for repo_file in manifest:
                src_file = _safe_destination_for_repo_file(dest, repo_file)
                dst_file = _safe_destination_for_repo_file(staging_dir, repo_file)
                if (
                    not dst_file.exists()
                    and src_file.is_file()
                    and _landed_file_matches_repo_file(
                        src_file,
                        repo_file,
                        recorded=dest_identities.get(repo_file.path),
                        allow_unvouched_without_digest=False,
                    )
                    and _optional_component_file_healthy_for_seed(
                        src_file,
                        repo_file,
                        required_keys=dest_index_tensors.get(repo_file.path, ()),
                    )
                ):
                    _hardlink_or_copy_file(src_file, dst_file)
                    if isinstance(dest_marker_files.get(repo_file.path), dict):
                        seeded_marker_files[repo_file.path] = dict(dest_marker_files[repo_file.path])
            if seeded_marker_files:
                _write_source_marker(
                    staging_dir,
                    repo_id=canonical_repo,
                    revision=dest_marker.get("revision"),
                    resolved_sha=dest_marker.get("resolved_sha"),
                    files=seeded_marker_files,
                )

        pre_existing_stage_paths: set[str] = {
            repo_file.path
            for repo_file in manifest
            if _safe_destination_for_repo_file(staging_dir, repo_file).is_file()
        }

        def _rewritten_progress(event: dict[str, Any]) -> None:
            if progress_callback is None:
                return
            if event.get("event") == "complete":
                # Final complete event is emitted only after verification and atomic swap.
                return
            if event.get("path") == str(staging_dir):
                event = {**event, "path": str(dest)}
            progress_callback(event)

        cb_for_stage = _rewritten_progress if progress_callback is not None else None
        _emit_download_progress(
            progress_callback,
            {
                "event": "resume" if resumed_existing else "start",
                "repo_id": canonical_repo,
                "path": str(dest),
                "size_bytes": started_size,
                "total_bytes": total_bytes,
            },
        )
        progress_suppression = (
            _suppress_hf_hub_progress()
            if progress_callback is not None
            else contextlib.nullcontext()
        )
        try:
            with progress_suppression:
                resolved_stage, dl_total = _download_snapshot_with_structured_progress(
                    repo_id=canonical_repo,
                    revision=download_revision,
                    destination=staging_dir,
                    progress_callback=cb_for_stage,
                    progress_interval_s=progress_interval_s,
                    download_backend=selected_backend,
                    aria2c_path=aria2c_path,
                    headroom_bytes=headroom_bytes,
                    max_retries=max_retries,
                    cancel_event=cancel_event,
                    sleep_fn=sleep_fn,
                )
                verified_stage_paths: set[str] = set()
                if manifest and pre_existing_stage_paths:
                    refetch_paths: list[str] = []
                    for repo_file in manifest:
                        if repo_file.path not in pre_existing_stage_paths:
                            continue
                        try:
                            _verify_staged_manifest_files(resolved_stage, (repo_file,))
                        except PullTransferError as exc:
                            if exc.phase == "verify" and exc.file == repo_file.path:
                                refetch_paths.append(repo_file.path)
                            else:
                                raise
                        else:
                            verified_stage_paths.add(repo_file.path)
                    if refetch_paths:
                        resolved_stage, dl_total_retry = (
                            _download_snapshot_with_structured_progress(
                                repo_id=canonical_repo,
                                revision=download_revision,
                                destination=resolved_stage,
                                progress_callback=cb_for_stage,
                                progress_interval_s=progress_interval_s,
                                download_backend=selected_backend,
                                aria2c_path=aria2c_path,
                                headroom_bytes=headroom_bytes,
                                max_retries=max_retries,
                                cancel_event=cancel_event,
                                sleep_fn=sleep_fn,
                                repair_files=refetch_paths,
                            )
                        )
                        if dl_total_retry:
                            dl_total = dl_total_retry
            if dl_total:
                total_bytes = dl_total
            trunk_lock = dest.parent.parent / f".{dest.parent.name}.update.lock"
            with _directory_update_lock(trunk_lock), _directory_update_lock(swap_lock):
                _recover_interrupted_directory_swap(dest, backup_dir)
                if manifest:
                    remaining_manifest = [
                        rf for rf in manifest if rf.path not in verified_stage_paths
                    ]
                    if remaining_manifest:
                        _verify_staged_manifest_files(resolved_stage, remaining_manifest)
                if (
                    _read_json_dict(resolved_stage / "config.json") is None
                    or not _optional_drafter_dir_has_valid_weights(resolved_stage)
                ):
                    raise PullTransferError(
                        f"downloaded optional drafter {canonical_repo} is incomplete or corrupt: "
                        "invalid config.json or .safetensors weight file",
                        phase="verify",
                    )
                _write_source_marker(
                    resolved_stage,
                    repo_id=canonical_repo,
                    revision=revision,
                    resolved_sha=remote_sha,
                    files=remote_files,
                )
                (resolved_stage / TRANSFER_MARKER_FILE).unlink(missing_ok=True)
                _atomic_swap_directory(resolved_stage, dest, backup_dir)
        except BaseException:
            if staging_dir.exists() and not _directory_has_resumable_partials(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
    resolved = dest
    final_size = (
        manifest_bytes_on_disk(resolved, manifest)
        if manifest
        else _model_bytes_without_transients(resolved)
    )
    _emit_download_progress(
        progress_callback,
        {
            "event": "complete",
            "repo_id": canonical_repo,
            "path": str(resolved),
            "size_bytes": final_size,
            "total_bytes": total_bytes or final_size,
            "delta_bytes": max(0, final_size - started_size),
        },
    )
    return {
        "repo_id": canonical_repo,
        "path": str(resolved),
        "revision": revision,
        "resolved_sha": remote_sha,
        "resumed_existing": resumed_existing,
        "started_size_bytes": started_size,
        "size_bytes": final_size,
        "delta_bytes": max(0, final_size - started_size),
    }


@dataclass(frozen=True)
class CachedModel:
    repo_id: str
    path: Path
    size_bytes: int
    has_runtime_contract: bool
    has_config: bool
    validation: dict[str, Any]
    root: Path | None = None
    root_index: int = 0
    is_primary: bool = True

    def to_dict(self) -> dict[str, Any]:
        # Per-model launch resolution promotes the quantized flagships to
        # turbo; a flat DEFAULT_PROFILE_NAME here reported "sustained" for
        # artifacts the engine never launches on sustained. Lazy import:
        # core module, resolver lives in the CLI layer.
        from mtplx.commands.public import resolved_default_profile_name_for_ref

        return {
            "repo_id": self.repo_id,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "size_gb": round(self.size_bytes / 1_000_000_000, 3),
            "has_runtime_contract": self.has_runtime_contract,
            "has_config": self.has_config,
            "validation": self.validation,
            "root": str(self.root or self.path.parent),
            "root_index": self.root_index,
            "is_primary": self.is_primary,
            "recommended_profile": (
                resolved_default_profile_name_for_ref(self.path)
                if self.validation.get("ok")
                else None
            ),
            "delete_command": f"mtplx remove {self.repo_id}",
        }


def list_cached_models(
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
    include_hf_cache: bool | None = None,
) -> list[CachedModel]:
    rows: list[CachedModel] = []
    seen: set[str] = set()
    roots = model_library_roots(cache_dir, search_dirs=search_dirs)
    for root_index, root in enumerate(roots):
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            if child.name.startswith("models--"):
                inferred_repo = hf_repo_id_from_cache_dir(child)
                snap = _resolve_hf_dir_snapshot(child, inferred_repo, require_complete=True)
                if snap is None:
                    continue
                repo_id = hf_repo_id_from_cache_dir(child, snap)
                if not repo_id:
                    continue
                if not _cached_model_ready_for_repo(snap, repo_id):
                    continue
                target = snap
            else:
                target = child
                repo_id = child.name.replace("--", "/")
            identity = os.path.normcase(str(target.resolve(strict=False)))
            if identity in seen:
                continue
            seen.add(identity)
            rows.append(
                CachedModel(
                    repo_id=repo_id,
                    path=target,
                    size_bytes=directory_size_bytes(target),
                    has_runtime_contract=(target / "mtplx_runtime.json").exists(),
                    has_config=(target / "config.json").exists(),
                    validation=validate_mtplx_model_files(target),
                    root=root,
                    root_index=root_index,
                    is_primary=root_index == 0,
                )
            )
    scan_hf = (
        (cache_dir is None and not _hf_home_reuse_disabled())
        if include_hf_cache is None
        else (include_hf_cache and not _hf_home_reuse_disabled())
    )
    if scan_hf:
        hf_hub = hf_hub_cache_dir()
        hf_index = len(roots)
        for repo_id, snap in iter_hf_cache_models(hf_hub, require_complete=True):
            identity = os.path.normcase(str(snap.resolve(strict=False)))
            if identity in seen:
                continue
            seen.add(identity)
            rows.append(
                CachedModel(
                    repo_id=repo_id,
                    path=snap,
                    size_bytes=directory_size_bytes(snap),
                    has_runtime_contract=(snap / "mtplx_runtime.json").exists(),
                    has_config=(snap / "config.json").exists(),
                    validation=validate_mtplx_model_files(snap),
                    root=hf_hub,
                    root_index=hf_index,
                    is_primary=False,
                )
            )
    return rows


def _local_matches_remote_index(
    path: Path, repo_id: str, revision: str | None
) -> bool:
    """Best-effort remote freshness check for an explicit pull.

    A pull is a stated intent to sync, so a locally-complete copy must
    still pick up files added to the repo after the first download
    (restored vision towers, repaired contracts). The weight index is
    the cheap proxy: when it changed upstream, fall through to the
    download branch and let snapshot_download fetch only the delta.
    Network failures err on reuse so offline pulls keep working.
    """

    local_index = path / "model.safetensors.index.json"
    if not local_index.is_file():
        return True
    try:
        from huggingface_hub import hf_hub_download

        remote, _token = _call_hub_with_anonymous_fallback(
            lambda token: hf_hub_download(
                repo_id,
                "model.safetensors.index.json",
                revision=revision,
                token=token,
            ),
            hf_token_for_download(),
        )
        return Path(remote).read_bytes() == local_index.read_bytes()
    except Exception:
        return True


def pull_model(
    model_ref: str,
    *,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    progress_callback: DownloadProgressCallback | None = None,
    progress_interval_s: float = 10.0,
    force_sync: bool = False,
    destination: Path | None = None,
    download_backend: str = "python",
    max_retries: int = DEFAULT_DOWNLOAD_MAX_RETRIES,
    cancel_event: threading.Event | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    repair_files: Sequence[str] = (),
) -> dict[str, Any]:
    normalized_repairs = normalize_repair_files(repair_files)
    repair_set = set(normalized_repairs)
    repo_id = repo_id_from_model_ref(model_ref)
    if repo_id is None:
        raise ValueError(f"pull requires a Hugging Face repo id or URL, got: {model_ref}")
    # Before the first request of any kind (the freshness query below is one).
    use_system_trust_store()
    raw_cache_dir = cache_dir
    explicit_destination = destination is not None
    revision = _effective_model_revision(repo_id, revision)
    root = ensure_model_root(model_cache_dir(cache_dir).expanduser().absolute())
    if destination is None:
        destination = cached_model_path(repo_id, cache_dir=root)
    destination = Path(destination).expanduser().absolute()
    if destination.parent.resolve() != root.resolve():
        raise ValueError(f"pull destination must be a direct child of {root}")
    if destination.is_symlink():
        raise RuntimeError(
            f"refusing to write model through top-level symlink: {destination}"
        )

    started_size = directory_size_bytes(destination)
    started_disk_bytes = started_size
    marker = read_source_marker(destination)
    remote_sha: str | None = None
    remote_files: dict[str, dict[str, Any]] | None = None
    snapshot_resolved = False

    def _resolve_remote_snapshot() -> None:
        nonlocal remote_sha, remote_files, snapshot_resolved
        if not snapshot_resolved:
            remote_sha, remote_files = _query_repo_snapshot(repo_id, revision=revision)
            snapshot_resolved = True

    def _offline_revision_verified(path: Path, path_marker: dict[str, Any] | None) -> bool:
        consistent, local_sha = _marker_commit_sha_consistent(path, path_marker)
        if not consistent:
            return False
        recorded_rev = (path_marker or {}).get("revision")
        if revision is not None:
            requested = str(revision).strip()
            if _is_commit_sha(requested):
                if local_sha is not None:
                    return local_sha.lower() == requested.lower()
                return bool(
                    isinstance(recorded_rev, str)
                    and recorded_rev.strip().lower() == requested.lower()
                )
            if _hf_snapshot_matches_ref(path, requested):
                return True
            if isinstance(recorded_rev, str) and recorded_rev.strip() == requested:
                return True
            if requested == "main" and path_marker is not None and recorded_rev is None:
                return True
            return False
        if path.parent.name == "snapshots":
            if _hf_snapshot_matches_ref(path, "main"):
                return True
            # If any ref file exists (e.g. refs/main pointing elsewhere or only
            # a non-main branch ref like refs/v2), never substitute it for main.
            refs_dir = path.parent.parent / "refs"
            if refs_dir.is_dir():
                try:
                    has_any_ref = any(
                        p.is_file()
                        and not any(
                            part.startswith(".") for part in p.relative_to(refs_dir).parts
                        )
                        for p in refs_dir.rglob("*")
                    )
                except OSError:
                    has_any_ref = True
                if has_any_ref:
                    return False
            # Copied or external-SSD HF cache with no refs/ metadata at all:
            # allow offline reuse when there is a single unambiguous snapshot
            # and no conflicting non-main revision recorded in .mtplx-source.json.
            try:
                snapshot_dirs = [
                    p
                    for p in path.parent.iterdir()
                    if p.is_dir() and not p.name.startswith(".")
                ]
            except OSError:
                return False
            if len(snapshot_dirs) != 1:
                return False
            return recorded_rev in (None, "main")
        if recorded_rev not in (None, "main"):
            return False
        return True

    def _fresh_against_remote(path: Path, path_marker: dict[str, Any] | None) -> bool:
        # A pull is a stated intent to sync. Prefer the exact commit-sha
        # compare against the pull marker — it sees every changed file,
        # including sidecars the weight index never lists (mtp.safetensors
        # head swaps were invisible to the index-only check). Legacy caches
        # without a sha marker keep the index-byte compare. Offline pulls
        # require an explicit pin or verified ref match and never silently
        # substitute commit A for commit B or a non-main branch for main.
        local_sha = _snapshot_commit_sha(path, path_marker)
        if isinstance(local_sha, str) and local_sha:
            _resolve_remote_snapshot()
            if remote_sha is not None:
                return remote_sha.lower() == local_sha.lower()
            return _offline_revision_verified(path, path_marker)
        if revision is not None:
            _resolve_remote_snapshot()
            if remote_sha is None:
                return _offline_revision_verified(path, path_marker)
            recorded_rev = (path_marker or {}).get("revision")
            if recorded_rev is not None and recorded_rev != revision:
                return False
        elif path.parent.name == "snapshots" and not _hf_snapshot_matches_ref(path, "main"):
            _resolve_remote_snapshot()
            if remote_sha is None:
                return _offline_revision_verified(path, path_marker)
        # An explicit sync of a legacy install has no revision to compare.
        # Gemma has no root index, and a precision repair can leave Qwen's
        # index byte-identical. Check the published image shard directly.
        if repo_id.casefold().startswith("youssofal/"):
            _resolve_remote_snapshot()
            for shard in _repo_files_from_snapshot(remote_files):
                if shard.path in {"model-vision.safetensors", "target/model-vision.safetensors"}:
                    if not _landed_file_matches_repo_file(path / shard.path, shard, recorded=None):
                        return False
        return _local_matches_remote_index(path, repo_id, revision)

    def _try_reuse(candidate: Path, path_marker: dict[str, Any] | None, *, writable: bool) -> dict[str, Any] | None:
        if not (
            candidate.exists()
            and _cached_model_ready_for_repo(candidate, repo_id)
            and inspect_required_pack_files(candidate, marker=path_marker)["ok"]
            and _source_marker_matches(
                candidate,
                repo_id=repo_id,
                revision=revision,
            )
            and _fresh_against_remote(candidate, path_marker)
        ):
            return None
        transfer_marker_path = candidate / TRANSFER_MARKER_FILE
        if transfer_marker_path.exists():
            # An interrupted update (.mtplx-transfer.json) may have already
            # overwritten one or more files of the previously completed
            # revision recorded in .mtplx-source.json. Never return
            # reused_existing=True or delete the transfer marker unless every
            # file in the source manifest verifies cleanly on disk.
            if not _verify_candidate_against_source_manifest(
                candidate, path_marker, repo_id=repo_id
            ):
                return None
            if writable:
                transfer_marker_path.unlink(missing_ok=True)
        validation = validate_mtplx_model_files(candidate)
        _validate_pinned_laguna_files(candidate, repo_id)
        if repo_id.lower().startswith("youssofal/qwen3.6-27b-mtplx") and not validation["ok"]:
            raise RuntimeError(
                "cached MTPLX model is incomplete: "
                + ", ".join(validation["missing_files"] or [str(validation.get("contract_error"))])
            )
        reuse_manifest = _repo_files_from_snapshot((path_marker or {}).get("files"))
        model_bytes = (
            manifest_bytes_on_disk(candidate, reuse_manifest)
            if reuse_manifest
            else _model_bytes_without_transients(candidate)
        )
        disk = directory_size_bytes(candidate)
        stale_b, stale_f = stale_transient_bytes(candidate, reuse_manifest)
        return {
            "resolved": candidate,
            "marker": path_marker,
            "model_bytes": model_bytes,
            "started_size": model_bytes,
            "disk_bytes": disk,
            "stale_bytes": stale_b,
            "stale_files": stale_f,
        }

    reused_info: dict[str, Any] | None = None
    if not force_sync and not repair_set:
        reused_info = _try_reuse(destination, marker, writable=True)
        if (
            reused_info is None
            and not explicit_destination
            and _should_scan_hf_hub_cache(raw_cache_dir)
        ):
            hf_candidate = (
                huggingface_cache_path(repo_id)
                if revision is None
                else huggingface_cache_path(repo_id, revision=revision)
            )
            if hf_candidate is not None and hf_candidate != destination:
                reused_info = _try_reuse(
                    hf_candidate,
                    read_source_marker(hf_candidate),
                    writable=False,
                )

    if reused_info is not None:
        resolved = reused_info["resolved"]
        marker = reused_info["marker"]
        model_bytes = reused_info["model_bytes"]
        started_size = reused_info["started_size"]
        disk_bytes = reused_info["disk_bytes"]
        stale_bytes = reused_info["stale_bytes"]
        stale_files = reused_info["stale_files"]
        reused_existing = True
        resumed_existing = False
        _emit_download_progress(
            progress_callback,
            {
                "event": "complete",
                "repo_id": repo_id,
                "path": str(resolved),
                "size_bytes": model_bytes,
                "total_bytes": model_bytes,
                "disk_bytes": disk_bytes,
                "stale_bytes": stale_bytes,
                "stale_files": stale_files,
                "delta_bytes": 0,
                "reused_existing": True,
            },
        )
    else:
        reused_existing = False
        selected_backend, aria2c_path = _resolve_download_backend(download_backend)
        # Pin the whole download to one resolved commit so every file comes
        # from the same snapshot even if the repo is pushed to mid-download.
        _resolve_remote_snapshot()
        manifest = _repo_files_from_snapshot(remote_files)
        download_revision = (
            revision if _is_commit_sha(revision) else (remote_sha or revision)
        )
        use_structured_pull = (
            progress_callback is not None
            or selected_backend == "aria2"
            or bool(repair_set)
        )
        if repo_id.casefold() == LAGUNA_S_2_1_REPO_ID.casefold():
            total_bytes: int | None = LAGUNA_S_2_1_REPO_BYTES
        elif remote_files:
            total_bytes = (
                sum(
                    entry["size"]
                    for entry in remote_files.values()
                    if isinstance(entry.get("size"), int) and entry["size"] > 0
                )
                or None
            )
        elif progress_callback is not None:
            total_bytes = _query_repo_total_bytes(repo_id, revision=download_revision)
        else:
            total_bytes = None
        for name, entry in (remote_files or {}).items():
            _safe_destination_for_repo_file(
                destination,
                RepoFile(path=name, size_bytes=entry.get("size")),
            )
        if normalized_repairs and remote_files is not None:
            _validate_repair_files_published(
                normalized_repairs,
                remote_files.keys(),
                repo_id=repo_id,
                revision=download_revision,
            )
        # Check disk space BEFORE discarding any superseded revision's files so
        # a low-disk update never destroys an existing working cache on disk.
        predicted_started_size = (
            _predict_kept_manifest_bytes(
                destination,
                repo_id=repo_id,
                repo_files=manifest,
                discard_unvouched=use_structured_pull,
                repair_files=repair_set,
            )
            if manifest
            else started_size
        )
        _require_download_disk_headroom(
            root,
            total_bytes=total_bytes,
            started_size_bytes=predicted_started_size,
        )
        if manifest:
            # Disk check passed: discard only stale *.incomplete partials while
            # keeping working landed files intact until replacements verify and
            # atomically swap via os.replace().
            _discard_superseded_transfers(
                destination,
                repo_id=repo_id,
                repo_files=manifest,
                discard_unvouched=use_structured_pull,
                keep_landed=True,
                repair_files=repair_set,
            )
            started_size = _predict_kept_manifest_bytes(
                destination,
                repo_id=repo_id,
                repo_files=manifest,
                discard_unvouched=use_structured_pull,
                repair_files=repair_set,
            )
            started_disk_bytes = directory_size_bytes(destination)
        resumed_existing = destination.exists() and started_size > 0

        def _landed_bytes(path: Path) -> int:
            if not manifest:
                return directory_size_bytes(path)
            landed = manifest_bytes_on_disk(path, manifest)
            return min(landed, total_bytes) if total_bytes else landed

        destination.mkdir(parents=True, exist_ok=True)
        _emit_download_progress(
            progress_callback,
            {
                "event": "resume" if resumed_existing else "start",
                "repo_id": repo_id,
                "path": str(destination),
                "size_bytes": started_size,
                "total_bytes": total_bytes,
                "disk_bytes": started_disk_bytes,
                "stale_bytes": stale_transient_bytes(destination, manifest)[0],
                "stale_files": stale_transient_bytes(destination, manifest)[1],
            },
        )
        progress_suppression = (
            _suppress_hf_hub_progress()
            if progress_callback is not None
            else contextlib.nullcontext()
        )
        with progress_suppression:
            if use_structured_pull:
                resolved, total_bytes_from_download = _download_snapshot_with_structured_progress(
                    repo_id=repo_id,
                    revision=download_revision,
                    destination=destination,
                    progress_callback=progress_callback,
                    progress_interval_s=progress_interval_s,
                    download_backend=selected_backend,
                    aria2c_path=aria2c_path,
                    max_retries=max_retries,
                    cancel_event=cancel_event,
                    sleep_fn=sleep_fn,
                    repair_files=normalized_repairs,
                )
                if total_bytes_from_download:
                    total_bytes = total_bytes_from_download
            else:
                try:
                    from huggingface_hub import snapshot_download
                except Exception as exc:
                    raise RuntimeError(
                        f"huggingface_hub is required for mtplx pull: {exc}"
                    ) from exc
                path, _token = _call_hub_with_anonymous_fallback(
                    lambda token: snapshot_download(
                        repo_id=repo_id,
                        repo_type="model",
                        revision=download_revision,
                        local_dir=str(destination),
                        token=token,
                    ),
                    hf_token_for_download(),
                )
                resolved = Path(path)
        _emit_download_progress(
            progress_callback,
            {
                "event": "verifying",
                "repo_id": repo_id,
                "path": str(resolved),
                "size_bytes": _landed_bytes(resolved),
                "total_bytes": total_bytes,
            },
        )
        validation = validate_mtplx_model_files(resolved)
        if not cached_model_is_complete(resolved):
            raise RuntimeError(
                "downloaded model is incomplete: weight shards are missing or still partial"
            )
        if repo_id.lower().startswith("youssofal/qwen3.6-27b-mtplx") and not validation["ok"]:
            raise RuntimeError(
                "downloaded MTPLX model is incomplete: "
                + ", ".join(validation["missing_files"] or [str(validation.get("contract_error"))])
            )
        _validate_pinned_laguna_files(resolved, repo_id)
        # Provenance marker on every pull (2.9.0): records the exact commit
        # and per-file blob map this cache was synced to, so update checks
        # can compare revisions instead of guessing from the weight index.
        _write_source_marker(
            resolved,
            repo_id=repo_id,
            revision=revision,
            resolved_sha=remote_sha,
            files=remote_files,
        )
        (resolved / TRANSFER_MARKER_FILE).unlink(missing_ok=True)
        final_size = _landed_bytes(resolved)
        model_bytes = final_size
        disk_bytes = directory_size_bytes(resolved)
        stale_bytes, stale_files = stale_transient_bytes(resolved, manifest)
        _emit_download_progress(
            progress_callback,
            {
                "event": "complete",
                "repo_id": repo_id,
                "path": str(resolved),
                "size_bytes": final_size,
                "total_bytes": total_bytes if total_bytes else final_size,
                "disk_bytes": disk_bytes,
                "stale_bytes": stale_bytes,
                "stale_files": stale_files,
                "delta_bytes": final_size - started_size,
            },
        )
    return {
        "repo_id": repo_id,
        "path": str(resolved),
        "cache_dir": str(root),
        "revision": revision,
        "resolved_sha": (
            _snapshot_commit_sha(resolved, marker) if reused_existing else remote_sha
        ),
        "reused_existing": reused_existing,
        "resumed_existing": resumed_existing,
        "started_size_bytes": started_size,
        "size_bytes": model_bytes,
        "disk_bytes": disk_bytes,
        "stale_bytes": stale_bytes,
        "stale_files": stale_files,
        "has_runtime_contract": (resolved / "mtplx_runtime.json").exists(),
        "has_config": (resolved / "config.json").exists(),
        "validation": _pull_validation(resolved, repo_id),
    }


def _names_existing_cache_entry(name: str, root: Path) -> bool:
    """True when ``name`` is exactly one existing direct child of ``root``."""
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or name.startswith(".")
    ):
        return False
    return os.path.lexists(root / name)


def resolve_cached_model_target(
    model_ref: str,
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
    explicit_root: bool = False,
) -> tuple[str, Path]:
    """Resolve one unambiguous, primary-root cache entry without deleting it.

    ``explicit_root`` means the caller named ``cache_dir`` on purpose (the
    CLI's ``--cache-dir``, which the app always passes). Removal only ever
    acts on the primary root, so a named root is the whole answer: copies in
    the additional folders are not candidates and cannot make the ref
    ambiguous. Without it, the "multiple installed copies ... select one
    root explicitly with --cache-dir" refusal could not be satisfied when the
    additional folders came from ``MTPLX_MODEL_DIRS`` or ``model_dirs`` in
    the config file, because those are appended whatever the caller passes.
    """

    raw_ref = str(model_ref).strip()
    roots = model_library_roots(cache_dir, search_dirs=search_dirs)
    if explicit_root:
        roots = roots[:1]
    # A ref that spells an existing entry's directory name means that entry.
    # `mtplx models` and the app both hand back entries by name, and the
    # public-id alias table must never redirect a delete from the folder the
    # user pointed at onto a first-party repo's folder (a hand-named
    # "qwen3.8-27b-mtplx-optimized-speed" resolved to
    # Youssofal--Qwen3.8-27B-MTPLX-Optimized-Speed and would have taken the
    # wrong 60 GB). The literal name then goes through the same multi-root
    # checks as any other ref.
    literal_entry = any(_names_existing_cache_entry(raw_ref, root) for root in roots)
    repo_id = None if literal_entry else repo_id_from_model_ref(raw_ref)
    if repo_id is None:
        # Not a Hugging Face id: only a cached directory name ("Org--Name" or
        # a bare branded name) is accepted. Anything carrying a path
        # separator is refused outright, so no traversal spelling needs to
        # be reasoned about individually.
        if not raw_ref or "/" in raw_ref or "\\" in raw_ref:
            raise ValueError(
                f"refusing to remove model ref {model_ref!r}: "
                "invalid cached model reference"
            )
        repo_id = raw_ref.replace("--", "/")
    if any(not segment or segment in {".", ".."} for segment in repo_id.split("/")):
        raise ValueError(
            f"refusing to remove model ref {model_ref!r}: "
            "invalid cached model reference"
        )

    matches: list[tuple[int, Path]] = []
    seen: set[str] = set()
    for root_index, root in enumerate(roots):
        if literal_entry:
            names = [raw_ref]
        else:
            names = [safe_model_name(repo_id)]
            if "/" in repo_id:
                names.append(repo_id.split("/", 1)[1])
        for name in names:
            path = root / name
            if path == root or path.parent.resolve() != root.resolve():
                raise ValueError(
                    f"refusing to remove {path}: model ref {model_ref!r} does "
                    f"not name a model directory inside {root}"
                )
            key = os.path.normcase(str(path.absolute()))
            if key in seen or not (path.exists() or path.is_symlink()):
                continue
            if (
                not literal_entry
                and path.is_dir()
                and not path.is_symlink()
                and _repo_folder_identity_problem(path, repo_id) is not None
            ):
                continue
            seen.add(key)
            matches.append((root_index, path))

    default_path = roots[0] / safe_model_name(repo_id)
    if len(matches) > 1:
        paths = ", ".join(str(path) for _, path in matches)
        raise ValueError(
            f"multiple installed copies match {repo_id}: {paths}; "
            "select one root explicitly with --cache-dir"
        )
    if not matches:
        return repo_id, default_path
    root_index, path = matches[0]
    if root_index != 0:
        raise ValueError(
            f"model is installed in discovery-only root {path.parent}; "
            "select that root explicitly with --cache-dir to remove it"
        )
    return repo_id, path


def remove_cached_model(
    model_ref: str,
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
    explicit_root: bool = False,
) -> dict[str, Any]:
    repo_id, path = resolve_cached_model_target(
        model_ref,
        cache_dir=cache_dir,
        search_dirs=search_dirs,
        explicit_root=explicit_root,
    )
    if not (path.exists() or path.is_symlink()):
        return {
            "repo_id": repo_id,
            "path": str(path),
            "removed": False,
            "size_bytes_removed": 0,
        }
    if path.is_symlink():
        size = 0
        path.unlink()
    elif path.is_dir():
        size = directory_size_bytes(path)
        shutil.rmtree(path)
    else:
        raise ValueError(f"cached model entry is not a directory: {path}")
    return {
        "repo_id": repo_id,
        "path": str(path),
        "removed": True,
        "size_bytes_removed": size,
    }


def hf_cache_report(
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
) -> dict[str, Any]:
    root = model_cache_dir(cache_dir)
    roots = model_library_roots(cache_dir, search_dirs=search_dirs)
    # The same resolver pull uses, so doctor can never report a token that
    # pull then ignores (or the other way round).
    token_source = hf_token_source()
    token_present = token_source is not None
    try:
        usage = shutil.disk_usage(root if root.exists() else root.parent)
        free_bytes: int | None = usage.free
    except OSError:
        free_bytes = None
    return {
        "cache_dir": str(root),
        "model_roots": [str(candidate) for candidate in roots],
        "cache_exists": root.exists(),
        "cache_writable": os.access(root if root.exists() else root.parent, os.W_OK),
        "disk_free_bytes": free_bytes,
        "disk_free_gb": round(free_bytes / 1_000_000_000, 3) if free_bytes is not None else None,
        "cached_models": len(
            list_cached_models(
                cache_dir=root,
                search_dirs=roots[1:],
                include_hf_cache=False,
            )
        ),
        "token_present": token_present,
        "token_source": token_source,
        "token_used_by_pull": token_present,
        "token_policy": (
            "mtplx pull sends the HF_TOKEN / HUGGING_FACE_HUB_TOKEN token, else the "
            "`hf auth login` token, else nothing; public models never need one"
        ),
    }
