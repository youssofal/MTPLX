"""Model-pack update checks: pull provenance vs published revisions.

The Sparkle counterpart for model packs. Every ``mtplx pull`` records what it
actually downloaded (``.mtplx-source.json``: repo, resolved commit sha,
per-file blob map). This module compares those markers against the published
models manifest (``https://mtplx.com/releases/models.json``) with a Hugging
Face API fallback, so ``mtplx models --check`` and the desktop app can offer
one-click delta updates when a pack is re-published — including sidecar-only
changes (a re-quantized ``mtp.safetensors`` head) that never touch the weight
index and were previously invisible to cached installs.

Design constraints:
- Offline-first: every network failure degrades to "no update information",
  never to an error that blocks serving or listing.
- The manifest is a bless-list, not a protocol: it pins the exact commit a
  given engine version should update into (``min_engine_version`` gates packs
  that need a newer loader). Repos absent from the manifest fall back to the
  repo's current main revision on the Hub.
- Updates ride the ordinary pull path, which already skips size-identical
  files — so a head swap costs the head, not the trunk.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from mtplx.drafter_choice import choose_drafter
from mtplx.hf_loader import (
    SOURCE_MARKER_FILE,
    TRANSFER_MARKER_FILE,
    PullTransferError,
    RepoFile,
    _acquire_staging_dir,
    _atomic_swap_directory,
    _directory_has_resumable_partials,
    _directory_update_lock,
    _hardlink_or_copy_file,
    _optional_drafter_dir_has_unfinished_transfer,
    _optional_drafter_dir_has_valid_weights,
    _optional_drafter_dir_is_valid,
    _query_repo_snapshot,
    _read_json_dict,
    _recover_interrupted_directory_swap,
    _repo_files_from_snapshot,
    _safe_destination_for_repo_file,
    _validate_repair_files_published,
    _verify_staged_manifest_files,
    _write_source_marker,
    cached_model_is_complete,
    cached_model_path,
    inspect_required_pack_files,
    model_cache_dir,
    model_library_roots,
    normalize_repair_files,
    pull_model,
    pull_optional_component,
    read_source_marker,
    repo_id_from_model_ref,
    resolve_model_path,
    safe_model_name,
    scrub_transfer_marker_for_restored,
    use_system_trust_store,
)
from mtplx.version import __version__ as ENGINE_VERSION

DEFAULT_MANIFEST_URL = "https://mtplx.com/releases/models.json"
MANIFEST_URL_ENV = "MTPLX_MODELS_MANIFEST_URL"
MANIFEST_TIMEOUT_S = 5.0
MANIFEST_SCHEMA = 1

# A size-identical file whose blob changed is set aside under this suffix
# (same directory, one atomic rename) while the pull fetches its replacement,
# and removed only once the pull has finished and the pack is complete. An
# interrupted update renames it back, so the installed pack never loses a
# file it had.
STALE_SUFFIX = ".stale"

STATE_CURRENT = "current"
STATE_UPDATE_AVAILABLE = "update-available"
STATE_REPAIR_NEEDED = "repair-needed"
STATE_ENGINE_UPDATE_REQUIRED = "engine-update-required"
STATE_UNKNOWN = "unknown"


@dataclass(frozen=True)
class OptionalDrafterSpec:
    family: str
    kind: str  # "dflash2" | "block_drafter"
    repo_id: str | None
    target_subdir: str  # "drafter" | "block_drafter"
    approx_bytes: int | None = None
    revision: str | None = None
    fallback_repo_ids: tuple[str, ...] = ()


_OPTIONAL_DRAFTER_REGISTRY: dict[str, OptionalDrafterSpec] = {
    "inkling2_loop": OptionalDrafterSpec(
        family="inkling2_loop",
        kind="dflash2",
        repo_id="incoai/Inkling-2-Mini-DFlash2",
        target_subdir="drafter",
        approx_bytes=989_975_616,
        revision="4f9088ea66c21f2b99ed657d1941c306b03e84d2",
    ),
    "qwen4_moe": OptionalDrafterSpec(
        family="qwen4_moe",
        kind="block_drafter",
        repo_id="RadixArk/Qwen4-35B-A3B-Dflash2",
        target_subdir="block_drafter",
        approx_bytes=790_333_844,
        revision="162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
    ),
    "qwen3_8": OptionalDrafterSpec(
        family="qwen3_8",
        kind="block_drafter",
        repo_id="incoai/Qwen3.8-27B-DFlash2",
        target_subdir="block_drafter",
        approx_bytes=3_849_113_004,
        revision="015e795645c74b1a0eeef3b570031fb62e769bc5",
    ),
    "nemochonk": OptionalDrafterSpec(
        family="nemochonk",
        kind="block_drafter",
        repo_id="TensorFold/NemoChonk-Nano-95B-A7B-DFlash2",
        target_subdir="block_drafter",
        approx_bytes=1_843_000_000,
        revision="58774b4a72a121a0ed1dfdb33de1504649b11a3f",
        fallback_repo_ids=("lindend/NemoChonk-Nano-95B-A7B-DFlash2-A4g64",),
    ),
}


def optional_drafter_repos_for_family(family: str | None) -> tuple[str, ...]:
    """Return registered optional drafter repo IDs for ``family``."""
    spec = _OPTIONAL_DRAFTER_REGISTRY.get(str(family or "").strip().lower())
    if spec is None:
        return ()
    repos: list[str] = []
    if spec.repo_id:
        repos.append(spec.repo_id)
    for extra in spec.fallback_repo_ids:
        if extra and extra not in repos:
            repos.append(extra)
    return tuple(repos)


def _detect_optional_drafter_family(
    pack_dir: Path,
    *,
    repo_id: str | None = None,
    model_type: str | None = None,
) -> str | None:
    def _normalize(value: Any) -> str:
        return str(value or "").strip().lower().replace("-", "_")

    candidates: list[str] = []
    if model_type:
        candidates.append(_normalize(model_type))
    config = _read_json_dict(pack_dir / "config.json") if pack_dir.is_dir() else None
    if config is None and pack_dir.is_dir():
        config = _read_json_dict(pack_dir / "params.json")
    num_hidden_layers: int | None = None
    if isinstance(config, dict):
        from mtplx.backends import signature as _sig

        if _sig.is_nemochonk(config):
            return "nemochonk"
        candidates.append(_normalize(config.get("model_type")))
        text_cfg = config.get("text_config")
        if isinstance(text_cfg, dict):
            candidates.append(_normalize(text_cfg.get("model_type")))
            raw_layers = text_cfg.get("num_hidden_layers")
        else:
            raw_layers = None
        if raw_layers is None:
            raw_layers = config.get("num_hidden_layers")
        if isinstance(raw_layers, int) and not isinstance(raw_layers, bool):
            num_hidden_layers = raw_layers
    runtime = _read_json_dict(pack_dir / "mtplx_runtime.json") if pack_dir.is_dir() else None
    if isinstance(runtime, dict):
        candidates.append(_normalize(runtime.get("model_family")))
        candidates.append(_normalize(runtime.get("arch_id")))
        candidates.append(_normalize(runtime.get("backend_id")))
        candidates.append(_normalize(runtime.get("model_type")))

    for cand in candidates:
        if cand in {"inkling2_loop", "inkling2", "inkling2_loop_text"}:
            return "inkling2_loop"
        if cand in {"qwen4_moe", "qwen4_moe_text", "qwen4_35b_a3b"}:
            return "qwen4_moe"
        if cand in {
            "nemochonk",
            "nemochonk_text",
            "nemochonk_mtp",
            "nemochonk_nano",
            "mistral_large5",
            "mistral_large5_text",
        }:
            return "nemochonk"

    name_hints: list[str] = []
    if repo_id:
        name_hints.append(str(repo_id))
    if pack_dir:
        name_hints.append(pack_dir.name)
        if pack_dir.parent.name == "snapshots" and pack_dir.parent.parent.name:
            name_hints.append(pack_dir.parent.parent.name)
        if pack_dir.is_dir():
            source_marker = read_source_marker(pack_dir)
            if isinstance(source_marker, dict) and isinstance(source_marker.get("repo_id"), str):
                name_hints.append(source_marker["repo_id"])

    lower_hints = [hint.lower() for hint in name_hints if hint]
    for lower in lower_hints:
        if "inkling-2-mini" in lower or "inkling2" in lower:
            return "inkling2_loop"
        if "qwen4-35b-a3b" in lower or "qwen4_35b_a3b" in lower:
            return "qwen4_moe"
        if "nemochonk" in lower or "mistral-5-nano" in lower:
            return "nemochonk"

    # Never pair the Qwen3.8-27B drafter with Bonsai / prism-hadamard or Qwen 3.5/3.6 27B packs.
    is_excluded_27b = any(
        "prism_hadamard" in cand or "bonsai" in cand for cand in candidates
    ) or any(
        any(
            marker in lower
            for marker in ("bonsai", "qwen3.6", "qwen3_6", "qwen36", "qwen3.5", "qwen3_5", "qwen35")
        )
        for lower in lower_hints
    )
    if is_excluded_27b:
        return None

    for cand in candidates:
        if cand == "qwen3_8_27b" and (num_hidden_layers is None or num_hidden_layers == 64):
            return "qwen3_8"
        if cand == "qwen3_8" and num_hidden_layers == 64:
            return "qwen3_8"
    for lower in lower_hints:
        if any(
            marker in lower
            for marker in ("qwen3.8-27b", "qwen3_8_27b", "qwen3.8_27b", "qwen38-27b", "qwen-3.8-27b")
        ):
            if num_hidden_layers is None or num_hidden_layers == 64:
                return "qwen3_8"
    return None


def _dir_has_nonzero_safetensors(directory: Path) -> bool:
    return _optional_drafter_dir_has_valid_weights(directory)


def optional_drafter_status(
    pack_dir: str | Path,
    *,
    repo_id: str | None = None,
    model_type: str | None = None,
    manifest_entry: dict[str, Any] | None = None,
    check_hf_cache: bool = True,
) -> dict[str, Any] | None:
    """Return optional S-Mode drafter status for families that support one."""

    root = Path(pack_dir)
    family = _detect_optional_drafter_family(
        root, repo_id=repo_id, model_type=model_type
    )
    base_spec = _OPTIONAL_DRAFTER_REGISTRY.get(family or "")

    override: dict[str, Any] = {}
    for source in (
        _read_json_dict(root / "config.json") if root.is_dir() else None,
        _read_json_dict(root / "mtplx_runtime.json") if root.is_dir() else None,
        manifest_entry if isinstance(manifest_entry, dict) else None,
    ):
        raw = source.get("optional_drafter") if isinstance(source, dict) else None
        if isinstance(raw, dict):
            override.update({k: v for k, v in raw.items() if v is not None})

    if base_spec is None and not override:
        return None

    kind = str(override.get("kind") or (base_spec.kind if base_spec else "block_drafter"))
    drafter_repo = override.get("repo_id")
    if not isinstance(drafter_repo, str) or not drafter_repo.strip():
        drafter_repo = base_spec.repo_id if base_spec else None
    else:
        drafter_repo = drafter_repo.strip()
    target_subdir = str(
        override.get("target_subdir")
        or (base_spec.target_subdir if base_spec else ("drafter" if kind == "dflash2" else "block_drafter"))
    ).strip().strip("/")
    raw_bytes = override.get("approx_bytes")
    approx_bytes = (
        int(raw_bytes)
        if isinstance(raw_bytes, int) and not isinstance(raw_bytes, bool) and raw_bytes > 0
        else (base_spec.approx_bytes if base_spec else None)
    )
    revision = override.get("revision")
    revision = revision.strip() if isinstance(revision, str) and revision.strip() else (
        base_spec.revision if base_spec else None
    )

    subdir_path = root / target_subdir
    has_valid_config = _read_json_dict(subdir_path / "config.json") is not None
    has_valid_weights = _optional_drafter_dir_has_valid_weights(subdir_path)
    has_unfinished_transfer = _optional_drafter_dir_has_unfinished_transfer(subdir_path)
    source_marker_path = subdir_path / SOURCE_MARKER_FILE
    source_marker_corrupt = bool(
        (source_marker_path.exists() or source_marker_path.is_symlink())
        and _read_json_dict(source_marker_path) is None
    )
    in_dir_installed = bool(
        has_valid_config
        and has_valid_weights
        and not has_unfinished_transfer
        and not source_marker_corrupt
    )
    has_any_weight_entry = False
    if subdir_path.is_dir():
        try:
            index_entry = subdir_path / "model.safetensors.index.json"
            has_any_weight_entry = (
                index_entry.exists()
                or index_entry.is_symlink()
                or any(
                    not p.name.startswith("._")
                    for p in subdir_path.glob("*.safetensors")
                )
            )
        except OSError:
            has_any_weight_entry = True
    config_only = bool(
        has_valid_config
        and not has_any_weight_entry
        and not has_unfinished_transfer
        and not source_marker_corrupt
    )
    config_entry = subdir_path / "config.json"
    in_dir_corrupt = bool(
        subdir_path.is_dir()
        and not in_dir_installed
        and not config_only
        and (
            config_entry.exists()
            or config_entry.is_symlink()
            or has_any_weight_entry
            or has_unfinished_transfer
            or source_marker_corrupt
        )
    )
    hf_cache_path: Path | None = None
    if (
        not in_dir_installed
        and not in_dir_corrupt
        and check_hf_cache
        and kind in {"dflash2", "block_drafter"}
        and drafter_repo
    ):
        if kind == "dflash2":
            try:
                from mtplx.models.inkling.dflash2.config import (
                    resolve_hf_cache_snapshot,
                )

                snap = resolve_hf_cache_snapshot(repo_id=drafter_repo)
                if snap is not None and _optional_drafter_dir_is_valid(snap):
                    hf_cache_path = snap
            except Exception:
                hf_cache_path = None
        else:
            try:
                from mtplx.block_draft.serve_loop import (
                    resolve_hf_cache_block_drafter_snapshot,
                )

                snap = resolve_hf_cache_block_drafter_snapshot(repo_id=drafter_repo)
                if snap is not None and _optional_drafter_dir_is_valid(snap):
                    hf_cache_path = snap
            except Exception:
                hf_cache_path = None

    installed = bool(in_dir_installed or hf_cache_path is not None)
    location = (
        "pack_subdir"
        if in_dir_installed
        else ("hf_cache" if hf_cache_path is not None else None)
    )
    target_label = repo_id if (repo_id and "/" in repo_id) else str(root)
    quoted_target = shlex.quote(target_label)
    payload: dict[str, Any] = {
        "available": bool(drafter_repo),
        "installed": installed,
        "kind": kind,
        "repo_id": drafter_repo,
        "target_subdir": target_subdir,
        "approx_bytes": approx_bytes,
        # The table's answer for this Mac: does an untouched launch draft with it?
        "default_in_lossless": choose_drafter(family).uses_block,
        "default_in_s_mode": choose_drafter(family, s_mode=True).uses_block,
        "install_command": f"mtplx models --install-drafter {quoted_target}",
        "target_path": str(subdir_path),
        "config_only": config_only,
        "location": location,
    }
    if family:
        payload["family"] = family
    if revision:
        payload["revision"] = revision
    if hf_cache_path is not None:
        payload["cached_path"] = str(hf_cache_path)
    return payload


def _resolve_drafter_target_pack(
    target_ref: str,
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
) -> tuple[Path, str | None]:
    raw = str(target_ref or "").strip()
    if not raw:
        raise ValueError("--install-drafter requires a cached repo id or local model directory")
    local = Path(raw).expanduser()
    if local.exists():
        if local.is_symlink():
            raise ValueError(f"refusing to install drafter through top-level symlink: {local}")
        if not local.is_dir():
            raise ValueError(f"model target is not a directory: {local}")
        return local.resolve(), _cached_pack_repo_id(local)
    resolved = resolve_model_path(raw, cache_dir=cache_dir, search_dirs=search_dirs)
    if resolved.is_symlink():
        raise ValueError(f"refusing to install drafter through top-level symlink: {resolved}")
    repo_id = repo_id_from_model_ref(raw) or _cached_pack_repo_id(resolved)
    return resolved, repo_id


def install_optional_drafter(
    target_ref: str,
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
    manifest: dict[str, Any] | None | str = "auto",
    revision: str | None = None,
    dry_run: bool = False,
    progress_callback: Any = None,
    progress_interval_s: float = 0.4,
    download_backend: str = "python",
    cancel_event: Any = None,
    sleep_fn: Any = None,
) -> dict[str, Any]:
    """Download ONLY the optional S-Mode drafter into ``<model_dir>/<subdir>``.

    Never re-downloads or alters the enclosing trunk weights.
    """

    pack_dir, repo_id = _resolve_drafter_target_pack(
        target_ref, cache_dir=cache_dir, search_dirs=search_dirs
    )
    if manifest == "auto":
        manifest = fetch_models_manifest() if not dry_run else None
    entry = (
        _manifest_entry(manifest if isinstance(manifest, dict) else None, repo_id)
        if repo_id
        else None
    )
    status = optional_drafter_status(
        pack_dir, repo_id=repo_id, manifest_entry=entry, check_hf_cache=True
    )
    if status is None:
        raise RuntimeError(
            f"No optional drafter is registered for model at {pack_dir}"
            + (f" ({repo_id})" if repo_id else "")
            + "."
        )
    drafter_repo = status.get("repo_id")
    if not drafter_repo:
        raise RuntimeError(
            f"No published optional {status['kind']} repository is registered yet for "
            f"{repo_id or pack_dir}."
        )
    target_subdir = str(status["target_subdir"])
    dest = _safe_destination_for_repo_file(
        pack_dir, RepoFile(path=target_subdir, size_bytes=None)
    )
    effective_revision = revision or status.get("revision")
    already_in_subdir = bool(status.get("location") == "pack_subdir")

    if dry_run:
        return {
            "action": "install_drafter",
            "dry_run": True,
            "model_ref": target_ref,
            "model_repo_id": repo_id,
            "model_path": str(pack_dir),
            "kind": status["kind"],
            "drafter_repo_id": drafter_repo,
            "revision": effective_revision,
            "target_subdir": target_subdir,
            "destination": str(dest),
            "approx_bytes": status.get("approx_bytes"),
            "already_installed": already_in_subdir,
            "config_only": bool(status.get("config_only")),
            "trunk_redownload": False,
        }

    pull_result = pull_optional_component(
        drafter_repo,
        destination=dest,
        revision=effective_revision,
        progress_callback=progress_callback,
        progress_interval_s=progress_interval_s,
        download_backend=download_backend,
        cancel_event=cancel_event,
        sleep_fn=sleep_fn,
    )
    return {
        "action": "install_drafter",
        "dry_run": False,
        "model_ref": target_ref,
        "model_repo_id": repo_id,
        "model_path": str(pack_dir),
        "kind": status["kind"],
        "drafter_repo_id": pull_result["repo_id"],
        "revision": effective_revision,
        "resolved_sha": pull_result.get("resolved_sha"),
        "target_subdir": target_subdir,
        "destination": pull_result["path"],
        "size_bytes": pull_result.get("size_bytes"),
        "delta_bytes": pull_result.get("delta_bytes"),
        "resumed_existing": bool(pull_result.get("resumed_existing")),
        "trunk_redownload": False,
        "optional_drafter": optional_drafter_status(
            pack_dir, repo_id=repo_id, manifest_entry=entry, check_hf_cache=True
        ),
    }


def models_manifest_url() -> str:
    return os.environ.get(MANIFEST_URL_ENV) or DEFAULT_MANIFEST_URL


def fetch_models_manifest(url: str | None = None) -> dict[str, Any] | None:
    """Fetch and validate the published models manifest.

    Returns None on any failure (offline, HTTP error, malformed payload) —
    callers fall back to the Hub or report unknown.
    """

    use_system_trust_store()
    target = url or models_manifest_url()
    try:
        request = urllib.request.Request(
            target,
            headers={"User-Agent": f"mtplx/{ENGINE_VERSION}"},
        )
        with urllib.request.urlopen(request, timeout=MANIFEST_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    if payload.get("schema") != MANIFEST_SCHEMA:
        return None
    models = payload.get("models")
    if not isinstance(models, dict):
        return None
    return payload


def _version_tuple(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in str(value).split("."):
        digits = "".join(ch for ch in chunk if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts or [0])


def engine_satisfies(min_version: str | None) -> bool:
    if not min_version:
        return True
    return _version_tuple(ENGINE_VERSION) >= _version_tuple(min_version)


@dataclass(frozen=True)
class ModelUpdateStatus:
    repo_id: str
    path: str
    state: str
    local_revision: str | None
    remote_revision: str | None
    source: str  # "manifest" | "hub" | "none"
    note: str | None = None
    min_engine_version: str | None = None
    update_bytes: int | None = None
    changed_files: tuple[str, ...] = ()
    root: str | None = None
    root_index: int = 0
    is_primary: bool = True
    missing_files: tuple[str, ...] = ()
    wrong_size_files: tuple[str, ...] = ()
    optional_drafter: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id,
            "path": self.path,
            "state": self.state,
            "local_revision": self.local_revision,
            "remote_revision": self.remote_revision,
            "source": self.source,
            "note": self.note,
            "min_engine_version": self.min_engine_version,
            "update_bytes": self.update_bytes,
            "changed_files": list(self.changed_files),
            "missing_files": list(self.missing_files),
            "wrong_size_files": list(self.wrong_size_files),
            "optional_drafter": self.optional_drafter,
            "root": self.root or str(Path(self.path).parent),
            "root_index": self.root_index,
            "is_primary": self.is_primary,
        }


def _manifest_entry(manifest: dict[str, Any] | None, repo_id: str) -> dict[str, Any] | None:
    if not manifest:
        return None
    models = manifest.get("models")
    if not isinstance(models, dict):
        return None
    for key, value in models.items():
        if isinstance(key, str) and key.casefold() == repo_id.casefold():
            return value if isinstance(value, dict) else None
    return None


def _diff_against_remote(
    marker: dict[str, Any] | None,
    remote_files: dict[str, dict[str, Any]] | None,
) -> tuple[int | None, tuple[str, ...]]:
    """Estimate the delta a sync would download (changed/new remote files)."""

    if not remote_files:
        return None, ()
    local_files = (marker or {}).get("files")
    if not isinstance(local_files, dict):
        return None, ()
    changed: list[str] = []
    total = 0
    sized = True
    for path, entry in remote_files.items():
        local = local_files.get(path)
        remote_blob = entry.get("blob_id")
        remote_size = entry.get("size")
        if isinstance(local, dict):
            local_blob = local.get("blob_id")
            local_size = local.get("size")
            if remote_blob and local_blob and remote_blob == local_blob:
                continue
            if not remote_blob and isinstance(remote_size, int) and remote_size == local_size:
                continue
        changed.append(path)
        if isinstance(remote_size, int):
            total += remote_size
        else:
            sized = False
    return (total if sized and changed else None), tuple(sorted(changed))


def _diff_against_local_dir(
    pack_dir: Path,
    remote_files: dict[str, dict[str, Any]] | None,
) -> tuple[int | None, tuple[str, ...]]:
    """Size-diff a markerless (pre-2.9) cache dir against the remote listing.

    A missing file or size mismatch PROVES the cache differs from the blessed
    revision, so ``update-available`` is safe to report. Equal sizes prove
    nothing (a size-identical content change is invisible without blob ids),
    so callers must keep reporting ``unknown`` in that case — never a false
    ``current``.
    """

    if not remote_files:
        return None, ()
    changed: list[str] = []
    total = 0
    sized = True
    for path, entry in remote_files.items():
        local_path = _safe_destination_for_repo_file(
            pack_dir, RepoFile(path=path, size_bytes=None)
        )
        if path.startswith(".") or "/." in path:
            # Git plumbing (.gitattributes): present in listings, not pack
            # content, and not something a sync should trigger on.
            continue
        remote_size = entry.get("size")
        try:
            local_size: int | None = local_path.stat().st_size
        except OSError:
            local_size = None
        if local_size is not None and isinstance(remote_size, int) and local_size == remote_size:
            continue
        changed.append(path)
        if isinstance(remote_size, int):
            total += remote_size
        else:
            sized = False
    return (total if sized and changed else None), tuple(sorted(changed))


def _cached_pack_repo_id(path: Path) -> str | None:
    """Best-effort repo id for a cache directory.

    Priority: the pull marker (authoritative), then the ``owner--name``
    directory convention, then the official catalog (matches bare pack names
    against each entry's Hub id tail).
    """

    marker = read_source_marker(path)
    repo_id = (marker or {}).get("repo_id")
    if isinstance(repo_id, str) and "/" in repo_id:
        return repo_id
    from mtplx.model_catalog import OFFICIAL_CATALOG, pack_identity_problem, repo_folder_identity_problem

    if "--" in path.name:
        candidate = path.name.replace("--", "/")
        if repo_id_from_model_ref(candidate):
            if path.is_dir() and repo_folder_identity_problem(path, candidate):
                return None
            return candidate
    for entry in OFFICIAL_CATALOG:
        hub_id = entry.hf_model_id
        if path.name.casefold() == hub_id.split("/", 1)[-1].casefold():
            if path.is_dir() and pack_identity_problem(path, entry):
                continue
            return hub_id
    return None


def check_model_updates(
    *,
    cache_dir: str | Path | None = None,
    search_dirs: Iterable[str | Path] | None = None,
    manifest: dict[str, Any] | None | str = "auto",
    use_hub_fallback: bool = True,
    include_current: bool = True,
) -> list[ModelUpdateStatus]:
    """Compare every tracked cached pack against its published revision."""

    # Metadata clients must inherit system trust before their SSL context is cached.
    use_system_trust_store()
    if manifest == "auto":
        manifest = fetch_models_manifest()
    rows: list[ModelUpdateStatus] = []
    for root_index, root in enumerate(
        model_library_roots(cache_dir, search_dirs=search_dirs)
    ):
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name.startswith(".") or child.is_symlink():
                continue
            repo_id = _cached_pack_repo_id(child)
            if not repo_id:
                continue
            marker = read_source_marker(child)
            local_sha = (marker or {}).get("resolved_sha")
            local_sha = local_sha if isinstance(local_sha, str) and local_sha else None

            entry = _manifest_entry(
                manifest if isinstance(manifest, dict) else None, repo_id
            )
            note = None
            min_engine = None
            remote_sha: str | None = None
            remote_files: dict[str, dict[str, Any]] | None = None
            source = "none"
            if entry:
                source = "manifest"
                revision = entry.get("revision")
                remote_sha = revision if isinstance(revision, str) and revision else None
                raw_note = entry.get("note")
                note = raw_note if isinstance(raw_note, str) else None
                raw_min = entry.get("min_engine_version")
                min_engine = raw_min if isinstance(raw_min, str) else None
            elif use_hub_fallback and local_sha:
                # Only tracked packs are worth a Hub round-trip without a
                # manifest entry: untracked ones would report unknown anyway.
                remote_sha, remote_files = _query_repo_snapshot(repo_id)
                source = "hub" if remote_sha else "none"

            update_bytes: int | None = None
            changed: tuple[str, ...] = ()
            missing_files: tuple[str, ...] = ()
            wrong_size_files: tuple[str, ...] = ()
            if entry and not engine_satisfies(min_engine):
                state = STATE_ENGINE_UPDATE_REQUIRED
            elif remote_sha and local_sha:
                state = (
                    STATE_CURRENT
                    if remote_sha == local_sha
                    else STATE_UPDATE_AVAILABLE
                )
                if state == STATE_UPDATE_AVAILABLE:
                    if remote_files is None:
                        _, remote_files = _query_repo_snapshot(
                            repo_id, revision=remote_sha
                        )
                    update_bytes, changed = _diff_against_remote(marker, remote_files)
                else:
                    # Fast-stat every required component (index shards, MTP
                    # sidecar, out-of-index n-gram sidecars, marker files)
                    # before reporting a same-revision install as current.
                    req = inspect_required_pack_files(
                        child, marker=marker, remote_files=remote_files
                    )
                    if not req["ok"]:
                        if (
                            req["repair_bytes"] is None
                            and use_hub_fallback
                            and remote_files is None
                        ):
                            _, remote_files = _query_repo_snapshot(
                                repo_id, revision=remote_sha
                            )
                            if remote_files:
                                req = inspect_required_pack_files(
                                    child, marker=marker, remote_files=remote_files
                                )
                        state = STATE_REPAIR_NEEDED
                        changed = req["repair_files"]
                        update_bytes = req["repair_bytes"]
                        missing_files = req["missing_files"]
                        wrong_size_files = req["wrong_size_files"]
            elif remote_sha and marker is None:
                # Pre-2.9 cache: a size diff can prove staleness. Equal sizes
                # still prove nothing and remain unknown.
                if remote_files is None:
                    _, remote_files = _query_repo_snapshot(repo_id, revision=remote_sha)
                update_bytes, changed = _diff_against_local_dir(child, remote_files)
                state = STATE_UPDATE_AVAILABLE if changed else STATE_UNKNOWN
            else:
                # No remote revision or no local provenance: still surface a
                # missing/wrong-size required component as repair-needed rather
                # than hiding a broken folder behind unknown.
                req = inspect_required_pack_files(child, marker=marker)
                if not req["ok"]:
                    state = STATE_REPAIR_NEEDED
                    changed = req["repair_files"]
                    update_bytes = req["repair_bytes"]
                    missing_files = req["missing_files"]
                    wrong_size_files = req["wrong_size_files"]
                else:
                    state = STATE_UNKNOWN

            if state == STATE_CURRENT and not include_current:
                continue
            drafter_info = optional_drafter_status(
                child, repo_id=repo_id, manifest_entry=entry
            )
            rows.append(
                ModelUpdateStatus(
                    repo_id=repo_id,
                    path=str(child),
                    state=state,
                    local_revision=local_sha,
                    remote_revision=remote_sha,
                    source=source,
                    note=note,
                    min_engine_version=min_engine,
                    update_bytes=update_bytes,
                    changed_files=changed,
                    root=str(root),
                    root_index=root_index,
                    is_primary=root_index == 0,
                    missing_files=missing_files,
                    wrong_size_files=wrong_size_files,
                    optional_drafter=drafter_info,
                )
            )
    return rows


def update_cached_model(
    model_ref: str,
    *,
    cache_dir: str | Path | None = None,
    destination_path: str | Path | None = None,
    manifest: dict[str, Any] | None | str = "auto",
    progress_callback: Any = None,
    progress_interval_s: float = 10.0,
    download_backend: str = "python",
    repair_files: Sequence[str] = (),
) -> dict[str, Any]:
    """Sync one cached pack to its published revision via the pull path.

    Rides the ordinary delta download (size-identical files are skipped).
    Size-identical files whose blob changed are set aside as ``<name>.stale``
    first so the delta stays exact even when a re-published file keeps its
    byte length; the copies are removed only after the pull returned and the
    pack verifies complete, and renamed back if anything goes wrong, so the
    working install never loses a file before its replacement has landed.
    When ``repair_files`` is non-empty, those relative paths are always
    re-downloaded into staging and atomically swapped in even if local and
    remote revisions match.
    """

    # Waiting until pull_model() is too late for the metadata requests below.
    use_system_trust_store()
    normalized_repairs = normalize_repair_files(repair_files)
    repair_set = set(normalized_repairs)
    repo_id = repo_id_from_model_ref(model_ref) or model_ref
    if manifest == "auto":
        manifest = fetch_models_manifest()
    entry = _manifest_entry(manifest if isinstance(manifest, dict) else None, repo_id)
    if entry and not engine_satisfies(entry.get("min_engine_version")):
        raise RuntimeError(
            f"{repo_id} requires MTPLX >= {entry.get('min_engine_version')} "
            f"(this is {ENGINE_VERSION}); update MTPLX first."
        )
    target_revision: str | None = None
    if entry:
        revision = entry.get("revision")
        if isinstance(revision, str) and revision:
            target_revision = revision

    cache_root = model_cache_dir(cache_dir).expanduser().resolve()
    if destination_path is not None:
        destination = Path(destination_path).expanduser().absolute()
        if destination.is_symlink():
            raise ValueError(
                f"refusing to update through top-level symlink: {destination}"
            )
        if destination.resolve().parent != cache_root:
            raise ValueError(
                f"update path must be a directory directly inside {cache_root} "
                f"(resolved to {destination.resolve()})"
            )
        backup_dir = cache_root / f".{destination.name}.update-backup"
        swap_lock = cache_root / f".{destination.name}.update.lock"
        if backup_dir.is_symlink() or swap_lock.is_symlink():
            raise ValueError(
                f"refusing to stage model update through symlink: {backup_dir}"
            )
        if cache_root.is_dir():
            with _directory_update_lock(swap_lock):
                _recover_interrupted_directory_swap(destination, backup_dir)
        if not destination.is_dir():
            raise FileNotFoundError(f"installed model path does not exist: {destination}")
        installed_repo = _cached_pack_repo_id(destination)
        if not installed_repo or installed_repo.casefold() != repo_id.casefold():
            raise ValueError(
                f"installed model path {destination} does not match {repo_id}"
            )
    else:
        destination = cached_model_path(repo_id, cache_dir=cache_dir)
        canonical_backup = cache_root / f".{destination.name}.update-backup"
        canonical_populated = (destination.exists() and any(destination.iterdir())) or (
            canonical_backup.is_dir() and not canonical_backup.is_symlink()
        )
        if not canonical_populated:
            # Fall back to the bare pack-name directory (forge-built or legacy
            # layouts) so an update never creates a duplicate copy of a pack.
            # An EMPTY canonical dir counts as absent: callers sometimes
            # pre-create it, and letting it win would turn a delta into a full
            # re-download while the populated legacy dir stays stale.
            bare = cache_root / safe_model_name(repo_id).split("--")[-1]
            bare_backup = cache_root / f".{bare.name}.update-backup"
            from mtplx.model_catalog import repo_folder_identity_problem

            restoring = bare_backup.is_dir() and not bare_backup.is_symlink()
            existing = bare if bare.exists() else bare_backup
            if (bare.exists() or restoring) and not repo_folder_identity_problem(existing, repo_id):
                destination = bare
        if destination.is_symlink():
            raise ValueError(
                f"refusing to update through top-level symlink: {destination}"
            )
        backup_dir = cache_root / f".{destination.name}.update-backup"
        swap_lock = cache_root / f".{destination.name}.update.lock"
        if backup_dir.is_symlink() or swap_lock.is_symlink():
            raise ValueError(
                f"refusing to stage model update through symlink: {backup_dir}"
            )
        if cache_root.is_dir():
            with _directory_update_lock(swap_lock):
                _recover_interrupted_directory_swap(destination, backup_dir)
    primary_staging = cache_root / f".{destination.name}.update-staging"
    if primary_staging.is_symlink():
        raise ValueError(
            f"refusing to stage model update through symlink: {primary_staging}"
        )
    if not destination.exists():
        pull_kwargs: dict[str, Any] = {
            "cache_dir": cache_dir,
            "revision": target_revision,
            "progress_callback": progress_callback,
            "progress_interval_s": progress_interval_s,
            "download_backend": download_backend,
            "force_sync": True,
            "destination": None,
        }
        if normalized_repairs:
            pull_kwargs["repair_files"] = normalized_repairs
        return pull_model(repo_id, **pull_kwargs)

    _recover_stale_copies(destination)
    marker = read_source_marker(destination)
    marker_files = (
        marker.get("files")
        if isinstance(marker, dict) and isinstance(marker.get("files"), dict)
        else {}
    )
    remote_sha, remote_files = _query_repo_snapshot(repo_id, revision=target_revision)
    if normalized_repairs:
        if not remote_files:
            raise PullTransferError(
                f"{repo_id}: cannot verify --repair-file target(s) "
                f"({', '.join(normalized_repairs)}): remote revision file listing is unavailable",
                phase="metadata",
                file=normalized_repairs[0],
            )
        _validate_repair_files_published(
            normalized_repairs,
            remote_files.keys(),
            repo_id=repo_id,
            revision=target_revision or remote_sha,
        )
    changed_set: set[str] = set(repair_set)
    if remote_files:
        for name in remote_files:
            _safe_destination_for_repo_file(
                destination, RepoFile(path=name, size_bytes=None)
            )
        if marker_files:
            _, changed = _diff_against_remote(marker, remote_files)
            changed_set.update(changed)

    expected_stage_rev = target_revision or remote_sha
    deferred_complete: list[dict[str, Any]] = []
    with _acquire_staging_dir(destination, "update-staging") as staging_dir:
        if staging_dir.exists():
            stage_transfer = _read_json_dict(staging_dir / TRANSFER_MARKER_FILE)
            stage_rev = (
                stage_transfer.get("revision") if isinstance(stage_transfer, dict) else None
            )
            stage_repo = (
                stage_transfer.get("repo_id") if isinstance(stage_transfer, dict) else None
            )
            same_stage = (
                isinstance(stage_repo, str)
                and stage_repo.casefold() == repo_id.casefold()
                and (expected_stage_rev is None or stage_rev == expected_stage_rev)
            )
            if not same_stage or not _directory_has_resumable_partials(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        for rel in repair_set:
            staged_target = _safe_destination_for_repo_file(
                staging_dir, RepoFile(path=rel, size_bytes=None)
            )
            staged_target.unlink(missing_ok=True)
            staged_partial = staged_target.with_name(staged_target.name + ".incomplete")
            staged_partial.unlink(missing_ok=True)
            staged_partial.with_name(staged_partial.name + ".aria2").unlink(missing_ok=True)

        # Seed unchanged files and local-only sidecars (e.g. optional drafter/)
        # via hardlinks so unchanged shards are neither re-downloaded nor copied,
        # while ALL changed files (same-size, resized, and new) download strictly
        # into staging_dir without ever mutating the live installed pack.
        old_manifest_names = set(marker_files)
        remote_names = set(remote_files) if remote_files else set()
        seeded_marker_files: dict[str, Any] = {}
        for entry_path in sorted(destination.rglob("*")):
            if entry_path.is_dir() or entry_path.is_symlink():
                continue
            if entry_path.name.startswith(".") and entry_path.name.endswith(".lock"):
                continue
            rel = entry_path.relative_to(destination).as_posix()
            if (
                rel in {SOURCE_MARKER_FILE, TRANSFER_MARKER_FILE}
                or rel.endswith(".incomplete")
                or rel.endswith(STALE_SUFFIX)
                or rel.endswith(".aria2")
            ):
                continue
            if rel in changed_set:
                continue
            if remote_files and rel in old_manifest_names and rel not in remote_names:
                continue
            dst_path = _safe_destination_for_repo_file(
                staging_dir, RepoFile(path=rel, size_bytes=None)
            )
            if not dst_path.exists():
                _hardlink_or_copy_file(entry_path, dst_path)
            if isinstance(marker_files.get(rel), dict):
                seeded_marker_files[rel] = dict(marker_files[rel])
        if seeded_marker_files and isinstance(marker, dict):
            _write_source_marker(
                staging_dir,
                repo_id=repo_id,
                revision=marker.get("revision"),
                resolved_sha=marker.get("resolved_sha"),
                files=seeded_marker_files,
            )

        def _rewritten_progress(event: dict[str, Any]) -> None:
            if progress_callback is None:
                return
            if event.get("path") == str(staging_dir):
                event = {**event, "path": str(destination)}
            if event.get("event") == "complete":
                # Defer complete event until final manifest verification + atomic swap succeed.
                deferred_complete.append(dict(event))
                return
            progress_callback(event)

        try:
            stage_pull_kwargs: dict[str, Any] = {
                "cache_dir": cache_dir,
                "revision": target_revision,
                "progress_callback": _rewritten_progress if progress_callback is not None else None,
                "progress_interval_s": progress_interval_s,
                "download_backend": download_backend,
                "force_sync": True,
                "destination": staging_dir,
            }
            if normalized_repairs:
                stage_pull_kwargs["repair_files"] = normalized_repairs
            result = pull_model(repo_id, **stage_pull_kwargs)
            with _directory_update_lock(swap_lock):
                _recover_interrupted_directory_swap(destination, backup_dir)
                # Refresh any local-only optional drafter subdirs (e.g. installed concurrently
                # while this trunk update was downloading) so the trunk swap never clobbers them.
                for sidecar_name in ("drafter", "block_drafter"):
                    live_sidecar = destination / sidecar_name
                    if not live_sidecar.is_dir() or live_sidecar.is_symlink():
                        continue
                    prefix = f"{sidecar_name}/"
                    if any(r.startswith(prefix) for r in remote_names):
                        continue
                    staged_sidecar = staging_dir / sidecar_name
                    if staged_sidecar.exists():
                        shutil.rmtree(staged_sidecar, ignore_errors=True)
                    for sc_entry in sorted(live_sidecar.rglob("*")):
                        if sc_entry.is_dir() or sc_entry.is_symlink():
                            continue
                        if sc_entry.name.startswith(".") and sc_entry.name.endswith(".lock"):
                            continue
                        rel_sc = sc_entry.relative_to(destination).as_posix()
                        dst_sc = _safe_destination_for_repo_file(
                            staging_dir, RepoFile(path=rel_sc, size_bytes=None)
                        )
                        _hardlink_or_copy_file(sc_entry, dst_sc)
                if remote_files:
                    _verify_staged_manifest_files(
                        staging_dir, _repo_files_from_snapshot(remote_files)
                    )
                req_check = inspect_required_pack_files(
                    staging_dir,
                    marker=read_source_marker(staging_dir),
                    remote_files=remote_files,
                )
                if not cached_model_is_complete(staging_dir) or not req_check["ok"]:
                    raise RuntimeError(
                        f"{repo_id}: the update did not produce a complete model; "
                        "the previously installed files were preserved"
                    )
                _atomic_swap_directory(staging_dir, destination, backup_dir)
        except BaseException:
            if staging_dir.exists() and not _directory_has_resumable_partials(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            raise
    if progress_callback is not None:
        for complete_event in deferred_complete:
            progress_callback(complete_event)
    if isinstance(result, dict):
        result = {**result, "path": str(destination)}
    return result


def _restore_stale_copies(
    staged: list[tuple[Path, Path]],
    *,
    destination: Path | None = None,
) -> None:
    restored_rels: list[str] = []
    for original, aside in staged:
        if aside.exists():
            os.replace(aside, original)
            if destination is not None:
                try:
                    restored_rels.append(original.relative_to(destination).as_posix())
                except ValueError:
                    restored_rels.append(original.name)
    if destination is not None and restored_rels:
        scrub_transfer_marker_for_restored(destination, restored_rels)


def _recover_stale_copies(destination: Path) -> None:
    """Undo the staging of an update that was killed before it could roll back.

    A ``<name>.stale`` whose original is missing is that original (the kill
    landed before the pull refetched it): rename it back and scrub any stale
    transfer marker entry claiming replacement identity over it. One whose
    original is present again is superseded: remove it.
    """

    restored_rels: list[str] = []
    for aside in destination.rglob(f"*{STALE_SUFFIX}"):
        if not aside.is_file():
            continue
        original = aside.with_name(aside.name[: -len(STALE_SUFFIX)])
        if original.exists():
            aside.unlink()
        else:
            os.replace(aside, original)
            try:
                restored_rels.append(original.relative_to(destination).as_posix())
            except ValueError:
                restored_rels.append(original.name)
    if restored_rels:
        scrub_transfer_marker_for_restored(destination, restored_rels)
