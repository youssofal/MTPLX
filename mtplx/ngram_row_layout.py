"""Optional bit-exact interleaved n-gram cache (David Tai's proposal, #449).

Create with ``python -m mtplx.ngram_row_layout SOURCE --out CACHE`` or via
``optimize_ngram_for_model(model_dir)``. The original pack stays intact. Set
``MTPLX_NGRAM_ROW_FILE`` to CACHE to force an explicit cache, or let auto-
discovery pick up a validated external cache under ``MTPLX_NGRAM_CACHE_DIR``
(default ``~/.mtplx/ngram-cache``). This local derived cache is bound to the
exact source file identity, not a portable replacement for a published pack.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import fcntl
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import threading
import time
from typing import Any, Literal
import uuid

import numpy as np

logger = logging.getLogger(__name__)

DTYPES = {"U32": np.dtype("<u4"), "BF16": np.dtype("<u2"), "F16": np.dtype("<u2")}
FORMAT = "mtplx_ngram_rows_v1"
NGRAM_ROW_FILE_ENV = "MTPLX_NGRAM_ROW_FILE"
NGRAM_CACHE_DIR_ENV = "MTPLX_NGRAM_CACHE_DIR"
DEFAULT_MIN_FREE_GIB = 60
MANIFEST_FILENAME = "ngram-cache-manifest.json"
_GIB = 1024**3
_HEADER_OVERHEAD_RESERVE_BYTES = 64 * 1024

_BYPASS_LOCK = threading.Lock()
_BYPASS_WARNINGS: list[dict[str, Any]] = []


class NgramOptimizationLockError(RuntimeError):
    """Raised when another interleaved n-gram conversion already holds the lock."""


class NgramDiskSpaceError(OSError):
    """Raised when destination free space would drop below the required floor."""


def interleaved_bypass_warnings() -> list[dict[str, Any]]:
    """Return recorded auto-discovery bypass warnings (stale/truncated caches)."""
    with _BYPASS_LOCK:
        return [dict(item) for item in _BYPASS_WARNINGS]


def reset_interleaved_bypass_warnings() -> None:
    """Clear recorded auto-discovery bypass warnings (for tests)."""
    with _BYPASS_LOCK:
        _BYPASS_WARNINGS.clear()


def _record_bypass_warning(cache_path: Path, source_path: Path, reason: str) -> str:
    msg = (
        f"[mtplx] WARNING: bypassing invalid interleaved n-gram cache "
        f"{cache_path} for {source_path}: {reason}"
    )
    with _BYPASS_LOCK:
        _BYPASS_WARNINGS.append(
            {
                "cache_path": str(cache_path),
                "source_path": str(source_path),
                "reason": str(reason),
                "message": msg,
            }
        )
    logger.warning(msg)
    try:
        print(msg, file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass
    return msg


def header(path: Path) -> tuple[dict, int]:
    with path.open("rb") as f:
        raw_size = f.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"Truncated n-gram safetensors header prefix in {path}")
        size = struct.unpack("<Q", raw_size)[0]
        if size <= 0 or size > 16 * 1024 * 1024:
            raise ValueError(f"N-gram header size invalid ({size} B) in {path}")
        raw_hdr = f.read(size)
        if len(raw_hdr) != size:
            raise ValueError(f"Truncated n-gram safetensors JSON header in {path}")
        parsed = json.loads(raw_hdr)
        if not isinstance(parsed, dict):
            raise ValueError(f"Invalid n-gram safetensors header object in {path}")
        return parsed, 8 + size


def identity(path: Path) -> dict:
    stat = path.stat()
    h, _ = header(path)
    return {
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "ctime_ns": stat.st_ctime_ns,
        "device": stat.st_dev,
        "inode": stat.st_ino,
        "header_sha256": hashlib.sha256(
            json.dumps(h, sort_keys=True).encode()
        ).hexdigest(),
    }


def _parts(h: dict) -> list[tuple[str, dict]]:
    return [
        (name, h["ngram." + name])
        for name in ("weight", "scales", "biases")
        if "ngram." + name in h
    ]


def _is_segmented_ngram_name(name: str) -> bool:
    return (
        name.startswith("ngram-table-shard-")
        or (name.startswith("ngram-table-layer-") and "-shard-" in name)
    )


def default_cache_dir(output_dir: Path | str | None = None) -> Path:
    """Return the external cache directory for derived interleaved n-gram tables."""
    if output_dir is not None:
        return Path(output_dir).expanduser().resolve()
    raw = (os.environ.get(NGRAM_CACHE_DIR_ENV) or "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.home() / ".mtplx" / "ngram-cache").resolve()


def cache_path_for_source(
    source: Path,
    *,
    output_dir: Path | str | None = None,
) -> tuple[Path, dict]:
    """Return deterministic ``(cache_path, source_identity)`` for ``source``."""
    src = Path(source).expanduser().resolve()
    ident = identity(src)
    hdr_tag = str(ident["header_sha256"])[:12]
    dev_ino_tag = hashlib.sha256(
        f"{ident['device']}:{ident['inode']}".encode("utf-8")
    ).hexdigest()[:12]
    cache_dir = default_cache_dir(output_dir)
    return cache_dir / f"ngram-rows-{hdr_tag}-{dev_ino_tag}.safetensors", ident


def _load_manifest(cache_dir: Path) -> dict[str, Any]:
    manifest_path = cache_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {"version": 1, "format": FORMAT, "entries": {}}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("entries"), dict):
            return raw
    except (OSError, ValueError, TypeError):
        pass
    return {"version": 1, "format": FORMAT, "entries": {}}


def _update_manifest(
    cache_dir: Path,
    source: Path,
    cache_file: Path,
    source_identity: dict[str, Any],
) -> None:
    manifest = _load_manifest(cache_dir)
    entries = dict(manifest.get("entries") or {})
    entries[str(source.resolve())] = {
        "cache_path": str(cache_file.resolve()),
        "source": dict(source_identity),
        "updated_at": time.time(),
    }
    payload = {"version": 1, "format": FORMAT, "entries": entries}
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f".{MANIFEST_FILENAME}.tmp-{uuid.uuid4().hex}"
    try:
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        with tmp.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, cache_dir / MANIFEST_FILENAME)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def find_model_ngram_source(model_dir: Path | str) -> dict[str, Any]:
    """Discover a model's n-gram sidecar source(s) without loading weights.

    Distinguishes single planar ``ngram-table.safetensors`` from segmented or
    multi-shard layouts so segmented sources are always preserved intact.
    """
    raw_target = Path(model_dir).expanduser()
    target = raw_target.resolve()
    if target.is_file():
        raw_parent = raw_target.parent.resolve()
        if _is_segmented_ngram_name(raw_target.name) or _is_segmented_ngram_name(target.name):
            return {
                "kind": "segmented",
                "model_dir": raw_parent,
                "resolved_model_dir": target.parent,
                "path": None,
                "paths": (target,),
            }
        for check_name, check_dir in (
            (raw_target.name, raw_parent),
            (target.name, target.parent),
        ):
            if check_name.startswith("ngram-table-layer-"):
                sibling_layers = sorted(check_dir.glob("ngram-table-layer-*.safetensors"))
                if len(sibling_layers) > 1:
                    return {
                        "kind": "segmented",
                        "model_dir": raw_parent,
                        "resolved_model_dir": target.parent,
                        "path": None,
                        "paths": tuple(p.resolve() for p in sibling_layers),
                    }
        return {
            "kind": "planar",
            "model_dir": raw_parent,
            "resolved_model_dir": target.parent,
            "path": target,
            "paths": (target,),
        }
    if not target.is_dir():
        return {"kind": "missing", "model_dir": target, "path": None, "paths": ()}

    layer_shards = sorted(target.glob("ngram-table-layer-*-shard-*.safetensors"))
    if layer_shards:
        return {
            "kind": "segmented",
            "model_dir": target,
            "path": None,
            "paths": tuple(p.resolve() for p in layer_shards),
        }
    shared_shards = sorted(target.glob("ngram-table-shard-*.safetensors"))
    if shared_shards:
        return {
            "kind": "segmented",
            "model_dir": target,
            "path": None,
            "paths": tuple(p.resolve() for p in shared_shards),
        }
    per_layer = sorted(target.glob("ngram-table-layer-*.safetensors"))
    if len(per_layer) > 1:
        return {
            "kind": "segmented",
            "model_dir": target,
            "path": None,
            "paths": tuple(p.resolve() for p in per_layer),
        }
    if len(per_layer) == 1:
        single = per_layer[0].resolve()
        return {
            "kind": "planar",
            "model_dir": target,
            "path": single,
            "paths": (single,),
        }
    default_path = target / "ngram-table.safetensors"
    if default_path.is_file():
        resolved = default_path.resolve()
        return {
            "kind": "planar",
            "model_dir": target,
            "path": resolved,
            "paths": (resolved,),
        }
    return {"kind": "missing", "model_dir": target, "path": None, "paths": ()}


def _validate_interleaved_cache(cache: Path, source: Path, entries: dict):
    """Validate interleaved cache identity/geometry and return ``(start, rows, stride, parts)``."""
    if not cache.is_file():
        raise FileNotFoundError(f"Interleaved n-gram cache does not exist: {cache}")
    h, start = header(cache)
    meta = h.get("__metadata__")
    if not isinstance(meta, dict):
        raise ValueError("Interleaved n-gram cache is missing metadata header")
    if meta.get("format") != FORMAT or "source" not in meta or "parts" not in meta:
        raise ValueError(
            "Interleaved n-gram cache is stale or incompatible; rebuild it from this pack"
        )
    try:
        recorded_source = json.loads(meta["source"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Interleaved n-gram cache has corrupt source identity: {exc}") from None
    if recorded_source != identity(source):
        raise ValueError(
            "Interleaved n-gram cache is stale or incompatible; rebuild it from this pack"
        )
    try:
        parts = json.loads(meta["parts"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Interleaved n-gram cache has corrupt parts metadata: {exc}") from None
    if not isinstance(parts, list):
        raise ValueError("Interleaved n-gram cache parts metadata must be a list")
    expected = {name: info for name, (info, _) in entries.items()}
    try:
        parts_dict = dict(parts)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Interleaved n-gram cache parts malformed: {exc}") from None
    if parts_dict != expected:
        raise ValueError("Interleaved n-gram cache geometry differs from the source")
    rec_info = h.get("ngram.records")
    if not isinstance(rec_info, dict) or not isinstance(rec_info.get("shape"), list) or len(rec_info["shape"]) != 2:
        raise ValueError("Interleaved n-gram cache is missing valid ngram.records shape")
    rows, stride = int(rec_info["shape"][0]), int(rec_info["shape"][1])
    if rows < 0 or stride <= 0:
        raise ValueError("Invalid interleaved n-gram record geometry")
    actual_size = cache.stat().st_size
    expected_size = start + rows * stride
    if actual_size != expected_size:
        raise ValueError(
            f"Interleaved n-gram cache is incomplete or truncated "
            f"(actual={actual_size} B, expected={expected_size} B)"
        )
    offset = 0
    for _name, info in parts:
        if not isinstance(info, dict) or info.get("dtype") not in DTYPES:
            raise ValueError("Invalid n-gram part dtype")
        dtype = DTYPES[info["dtype"]]
        shape = tuple(info["shape"])
        if shape[0] != rows or len(shape) != 2:
            raise ValueError("Invalid n-gram matrix shape")
        offset += shape[1] * dtype.itemsize
    if offset != stride:
        raise ValueError("Invalid interleaved row stride")
    return start, int(rows), int(stride), parts


def _entries_from_source_header(source: Path) -> dict[str, tuple[dict, int]]:
    h, start = header(source)
    parts = _parts(h)
    if not parts:
        raise ValueError(f"Source {source} contains no n-gram table entries")
    return {name: (info, start) for name, info in parts}


def discover_interleaved_cache(
    source: Path,
    entries: dict | None = None,
    *,
    cache_dir: Path | str | None = None,
) -> tuple[Path | None, str | None]:
    """Auto-discover a validated external interleaved cache for ``source``.

    Visibly warns and bypasses stale, truncated, or corrupted artifacts instead
    of crashing or silently returning corrupt mappings. Never runs on segmented
    multi-shard sources.
    """
    src = Path(source).expanduser()
    if not src.is_file() or _is_segmented_ngram_name(src.name):
        return None, None
    src_resolved = src.resolve()
    resolved_cache_dir = default_cache_dir(cache_dir)
    if not resolved_cache_dir.is_dir():
        return None, None

    try:
        src_entries = _entries_from_source_header(src_resolved) if entries is None else entries
        primary_candidate, _ident = cache_path_for_source(
            src_resolved, output_dir=resolved_cache_dir
        )
    except (OSError, ValueError):
        return None, None

    candidates: list[Path] = [primary_candidate]
    manifest = _load_manifest(resolved_cache_dir)
    manifest_rec = (manifest.get("entries") or {}).get(str(src_resolved))
    if isinstance(manifest_rec, dict) and manifest_rec.get("cache_path"):
        mp = Path(str(manifest_rec["cache_path"])).expanduser()
        if mp not in candidates:
            candidates.append(mp)

    last_warning: str | None = None
    for cand in candidates:
        if not cand.exists():
            continue
        try:
            _validate_interleaved_cache(cand, src_resolved, src_entries)
        except (OSError, ValueError) as exc:
            last_warning = _record_bypass_warning(cand, src_resolved, str(exc))
            continue
        return cand.resolve(), None
    return None, last_warning


def resolve_interleaved_cache(
    source: Path,
    entries: dict | None = None,
    *,
    explicit_path: str | Path | None = None,
    cache_dir: Path | str | None = None,
) -> tuple[Path | None, Literal["planar", "interleaved"], str | None]:
    """Resolve explicit or auto-discovered interleaved cache for ``source``.

    - Explicit paths (``explicit_path`` or ``MTPLX_NGRAM_ROW_FILE``) fail loudly
      when missing, stale, truncated, corrupt, or paired with a segmented source.
    - Auto-discovery validates external caches and visibly warns & bypasses any
      stale/truncated artifact back to ``"planar"``.
    """
    src = Path(source).expanduser()
    raw_explicit = (
        str(explicit_path).strip()
        if explicit_path is not None
        else (os.environ.get(NGRAM_ROW_FILE_ENV) or "").strip()
    )
    if raw_explicit:
        if _is_segmented_ngram_name(src.name):
            raise ValueError(
                f"Explicit {NGRAM_ROW_FILE_ENV} cannot be used with segmented n-gram shard {src}"
            )
        if not src.is_file():
            raise FileNotFoundError(f"Source n-gram table does not exist: {src}")
        cand = Path(raw_explicit).expanduser()
        if not cand.is_file():
            raise FileNotFoundError(
                f"Explicit interleaved n-gram cache does not exist: {cand}"
            )
        src_resolved = src.resolve()
        src_entries = _entries_from_source_header(src_resolved) if entries is None else entries
        _validate_interleaved_cache(cand, src_resolved, src_entries)
        return cand.resolve(), "interleaved", None

    found, warning = discover_interleaved_cache(src, entries, cache_dir=cache_dir)
    if found is not None:
        return found, "interleaved", None
    return None, "planar", warning


def open_rows(cache: Path, source: Path, entries: dict):
    """Return the same raw matrices with a shared record stride and one IO span."""
    start, rows, stride, parts = _validate_interleaved_cache(cache, source, entries)
    mm = np.memmap(cache, mode="r", dtype=np.uint8, offset=start, shape=(rows, stride))
    from mtplx.ple_row_gather import madvise_choice

    try:
        mm._mmap.madvise(madvise_choice()[1])
    except (AttributeError, OSError, ValueError):
        pass
    maps = {}
    offset = 0
    for name, info in parts:
        dtype = DTYPES[info["dtype"]]
        shape = tuple(info["shape"])
        maps[name] = (
            np.ndarray(
                shape,
                dtype=dtype,
                buffer=mm,
                offset=offset,
                strides=(stride, dtype.itemsize),
            ),
            info["dtype"],
        )
        offset += shape[1] * dtype.itemsize
    return maps, (start, stride)


def open_native_rows(
    cache: Path,
    source: Path,
    entries: dict,
    *,
    bits: int,
    group_size: int = 32,
    pin_metadata: bool | None = None,
    madvise_value: int | None = None,
    disable_readahead: bool = True,
    nocache: bool | None = None,
    small_mincore_limit: int | None = None,
    hot_cache_mb: int | None = None,
    pin_reason: str | None = None,
):
    """Open an interleaved cache with ``mtplx._engine.PleSsdTable`` (or ``None``).

    When ``pin_metadata=True``, scales and biases are extracted and pinned in
    contiguous unified RAM at open; when ``pin_metadata=False``, the native
    table preserves single-IO interleaved record reads.
    """
    start, rows, stride, parts = _validate_interleaved_cache(cache, source, entries)
    from mtplx.ple_row_gather import (
        DEFAULT_SMALL_MINCORE_LIMIT,
        active_ple_pin_decision,
        get_native_ple_ssd_cls,
        hot_cache_mb_default,
        log_ple_table_open,
        madvise_choice,
        nocache_enabled,
        pin_metadata_enabled,
    )

    cls = get_native_ple_ssd_cls()
    if cls is None:
        return None

    tag_map = {"U32": "u32", "BF16": "bf16", "F16": "f16", "F32": "f32"}
    part_offsets: dict[str, tuple[int, dict, int]] = {}
    offset = 0
    for name, info in parts:
        dtype = DTYPES[info["dtype"]]
        row_bytes = int(info["shape"][1]) * dtype.itemsize
        part_offsets[name] = (start + offset, info, row_bytes)
        offset += row_bytes

    w_off, w_info, w_rb = part_offsets["weight"]
    w_cols = int(w_info["shape"][1])
    w_nb = 0 if rows == 0 else (rows - 1) * stride + w_rb
    adv = madvise_choice()[1] if madvise_value is None else int(madvise_value)
    nc = nocache_enabled() if nocache is None else bool(nocache)
    hc_mb = hot_cache_mb_default() if hot_cache_mb is None else int(hot_cache_mb)
    sml = DEFAULT_SMALL_MINCORE_LIMIT if small_mincore_limit is None else int(small_mincore_limit)
    bits_i = int(bits)
    if bits_i == 0 or "scales" not in part_offsets or "biases" not in part_offsets:
        tbl = cls(
            str(cache),
            w_off,
            w_nb,
            stride,
            rows,
            w_cols,
            0,
            1,
            0,
            0,
            0,
            0,
            tag_map[str(w_info["dtype"])],
            False,
            madvise_mode=adv,
            disable_readahead=bool(disable_readahead),
            nocache=nc,
            small_mincore_limit=sml,
            hot_cache_mb=hc_mb,
        )
        log_ple_table_open(
            layout="interleaved",
            pin_metadata=False,
            reason=pin_reason or "no_quant_metadata",
            meta_bytes=0,
            pinned_bytes=0,
            path=cache,
        )
        return tbl

    s_off, s_info, s_rb = part_offsets["scales"]
    b_off, _b_info, b_rb = part_offsets["biases"]
    s_nb = 0 if rows == 0 else (rows - 1) * stride + s_rb
    b_nb = 0 if rows == 0 else (rows - 1) * stride + b_rb
    dim = (w_cols * 32) // bits_i
    active = active_ple_pin_decision()
    if pin_metadata is None:
        pin = pin_metadata_enabled()
        eff_reason = pin_reason or (active.reason if active is not None else "resolved_policy")
    else:
        pin = bool(pin_metadata)
        if pin_reason is not None:
            eff_reason = pin_reason
        elif active is not None and bool(active.pin_metadata) == pin:
            eff_reason = active.reason
        else:
            eff_reason = "caller_override"
    meta_bytes = int(rows) * (int(s_rb) + int(b_rb))
    tbl = cls(
        str(cache),
        w_off,
        w_nb,
        stride,
        rows,
        dim,
        bits_i,
        int(group_size),
        s_off,
        s_nb,
        b_off,
        b_nb,
        tag_map[str(s_info["dtype"])],
        pin,
        scales_stride_bytes=stride,
        biases_stride_bytes=stride,
        madvise_mode=adv,
        disable_readahead=bool(disable_readahead),
        nocache=nc,
        small_mincore_limit=sml,
        hot_cache_mb=hc_mb,
    )
    pinned_actual = int(getattr(tbl, "pinned_meta_bytes", meta_bytes if pin else 0))
    log_ple_table_open(
        layout="interleaved",
        pin_metadata=pin,
        reason=eff_reason,
        meta_bytes=meta_bytes,
        pinned_bytes=pinned_actual,
        path=cache,
    )
    return tbl


def convert(
    source: Path,
    output: Path,
    *,
    chunk_rows: int = 262144,
    replace_existing: bool = False,
    should_cancel: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict:
    """Bounded-memory conversion; compare every row bit-for-bit before activation."""
    raw_source = Path(source).expanduser()
    source = raw_source.resolve()
    output = output.absolute()
    if _is_segmented_ngram_name(raw_source.name) or _is_segmented_ngram_name(source.name):
        raise ValueError(
            f"Segmented n-gram shard {raw_source} cannot be converted individually; "
            "segmented sources are preserved unchanged"
        )
    if output == source:
        raise FileExistsError("Output path must differ from source")
    if not replace_existing and output.exists():
        raise FileExistsError(
            "Choose a new output path; existing files are never overwritten"
        )
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    original = identity(source)
    h, start = header(source)
    parts = _parts(h)
    if not parts:
        raise ValueError("Source contains no n-gram table")
    maps = {}
    rows = parts[0][1]["shape"][0]
    stride = 0
    for name, info in parts:
        dtype = DTYPES[info["dtype"]]
        shape = tuple(info["shape"])
        if len(shape) != 2 or shape[0] != rows:
            raise ValueError("N-gram matrices must have identical row counts")
        maps[name] = np.memmap(
            source,
            mode="r",
            dtype=dtype,
            offset=start + info["data_offsets"][0],
            shape=shape,
        )
        stride += shape[1] * dtype.itemsize
    meta = {
        "format": FORMAT,
        "source": json.dumps(original),
        "parts": json.dumps(parts),
    }
    encoded = json.dumps(
        {
            "__metadata__": meta,
            "ngram.records": {
                "dtype": "U8",
                "shape": [rows, stride],
                "data_offsets": [0, rows * stride],
            },
        }
    ).encode()
    encoded += b" " * (-len(encoded) % 8)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name(output.name + ".partial-" + uuid.uuid4().hex)
    began = time.monotonic()
    committed = False
    try:
        with stage.open("xb") as f:
            f.write(struct.pack("<Q", len(encoded)))
            f.write(encoded)
            f.truncate(8 + len(encoded) + rows * stride)
        dest = np.memmap(
            stage, mode="r+", dtype=np.uint8, offset=8 + len(encoded), shape=(rows, stride)
        )
        try:
            for lo in range(0, rows, chunk_rows):
                if should_cancel is not None and should_cancel():
                    raise InterruptedError("Interleaved n-gram conversion cancelled")
                hi = min(rows, lo + chunk_rows)
                offset = 0
                for name, info in parts:
                    source_rows = np.ascontiguousarray(maps[name][lo:hi]).view(np.uint8)
                    width = source_rows.shape[1]
                    dest[lo:hi, offset : offset + width] = source_rows
                    if not np.array_equal(dest[lo:hi, offset : offset + width], source_rows):
                        raise ValueError(f"Bit parity failed in {name} at row {lo}")
                    offset += width
                if progress_cb is not None:
                    progress_cb(hi, rows)
            dest.flush()
        finally:
            try:
                mm_handle = getattr(dest, "_mmap", None)
                if mm_handle is not None:
                    mm_handle.close()
            except Exception:
                pass
        with stage.open("rb") as f:
            os.fsync(f.fileno())
        if identity(source) != original:
            raise ValueError(
                "Source changed during conversion; staged output discarded"
            )
        if replace_existing:
            os.replace(stage, output)
        else:
            if output.exists():
                raise FileExistsError(output)
            stage.rename(output)
        committed = True
    finally:
        if not committed:
            try:
                stage.unlink(missing_ok=True)
            except OSError:
                pass
    return {
        "rows": rows,
        "row_bytes": stride,
        "bytes": rows * stride,
        "elapsed_s": time.monotonic() - began,
        "all_rows_bit_exact": True,
        "output": str(output),
        "source": original,
    }


def _nearest_existing_dir(path: Path) -> Path:
    cur = path
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def _is_within_dir(candidate: Path, root: Path) -> bool:
    cand_res = candidate.expanduser().resolve()
    root_res = root.expanduser().resolve()
    return cand_res == root_res or root_res in cand_res.parents


def _validate_min_free_gib(min_free_gib: float) -> float:
    try:
        value = float(min_free_gib)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"min_free_gib must be a finite number >= {DEFAULT_MIN_FREE_GIB}, "
            f"got {min_free_gib!r}"
        ) from exc
    if not math.isfinite(value) or value < float(DEFAULT_MIN_FREE_GIB):
        raise ValueError(
            f"min_free_gib must be >= {DEFAULT_MIN_FREE_GIB} GiB, got {min_free_gib!r}"
        )
    return value


def optimize_ngram_for_model(
    model_dir: Path | str,
    *,
    output_dir: Path | str | None = None,
    output_path: Path | str | None = None,
    dry_run: bool = False,
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    chunk_rows: int = 262144,
    should_cancel: Callable[[], bool] | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Convert a model's planar n-gram table into a verified external interleaved cache.

    Handles BOTH model pack directories and direct planar n-gram file inputs
    through one shared preflight:
    - Hard-enforces destination free-space floor (``>= 60 GiB`` both before and
      after staging); rejects ``min_free_gib < 60``.
    - Honors ``dry_run=True`` before creating any files, directories, or locks.
    - Original model directory and weights are never modified; destination paths
      inside the model pack directory are always rejected.
    - Segmented/sharded packs are preserved untouched; direct shard filenames
      are rejected.
    - Atomic rename, abandoned-stage cleanup, exclusive lock guard, and
      dedicated ``ngram-cache-manifest.json`` bookkeeping (never touching any
      unrelated ``manifest.json``).
    """
    min_free_gib_f = _validate_min_free_gib(min_free_gib)
    if output_dir is not None and output_path is not None:
        raise ValueError("Specify at most one of output_dir or output_path")

    target_input = Path(model_dir).expanduser()
    found = find_model_ngram_source(target_input)
    if found["kind"] == "missing":
        raise FileNotFoundError(
            f"No ngram-table.safetensors found in {target_input}"
        )
    if found["kind"] == "segmented":
        if target_input.is_file():
            raise ValueError(
                f"Segmented n-gram shard {target_input.resolve()} cannot be converted "
                "individually; segmented sources are preserved unchanged"
            )
        return {
            "status": "skipped_segmented",
            "optimized": False,
            "reused": False,
            "dry_run": bool(dry_run),
            "reason": "segmented_source_preserved",
            "source": None,
            "sources": [str(p) for p in found["paths"]],
            "output": None,
            "estimated_output_bytes": 0,
            "min_free_gib": min_free_gib_f,
        }

    source: Path = found["path"].resolve()
    pack_dir: Path = found["model_dir"].resolve()
    resolved_pack_dir: Path = Path(
        found.get("resolved_model_dir") or source.parent
    ).resolve()
    protected_dirs = (
        (pack_dir,)
        if resolved_pack_dir == pack_dir
        else (pack_dir, resolved_pack_dir)
    )
    if output_path is not None:
        explicit_out = Path(output_path).expanduser().resolve()
        if explicit_out.exists() and explicit_out.is_dir():
            raise ValueError(
                f"output_path must be a file path, not a directory: {explicit_out}"
            )
        if any(_is_within_dir(explicit_out, d) for d in protected_dirs) or explicit_out == source:
            raise ValueError(
                f"Interleaved n-gram cache must be placed outside model_dir ({pack_dir}), "
                f"got {explicit_out}"
            )
        cache_file = explicit_out
        cache_dir = explicit_out.parent
        src_ident = identity(source)
    else:
        cache_dir = default_cache_dir(output_dir)
        if any(_is_within_dir(cache_dir, d) for d in protected_dirs):
            raise ValueError(
                f"Interleaved n-gram cache must be placed outside model_dir ({pack_dir}), "
                f"got {cache_dir}"
            )
        cache_file, src_ident = cache_path_for_source(source, output_dir=cache_dir)

    h, start = header(source)
    parts = _parts(h)
    if not parts:
        raise ValueError(f"Source {source} contains no n-gram table")
    rows = int(parts[0][1]["shape"][0])
    stride = sum(int(info["shape"][1]) * DTYPES[info["dtype"]].itemsize for _n, info in parts)
    payload_bytes = rows * stride
    estimated_output_bytes = payload_bytes + _HEADER_OVERHEAD_RESERVE_BYTES
    entries = {name: (info, start) for name, info in parts}

    replacing_stale = False
    stale_reason: str | None = None
    if cache_file.exists():
        try:
            _validate_interleaved_cache(cache_file, source, entries)
        except (OSError, ValueError) as exc:
            if output_path is not None:
                raise FileExistsError(
                    f"Output path already exists and is not a valid interleaved cache "
                    f"for {source}: {cache_file} ({exc})"
                ) from exc
            replacing_stale = True
            stale_reason = str(exc)
        else:
            if not dry_run and os.access(cache_dir, os.W_OK):
                _update_manifest(cache_dir, source, cache_file, src_ident)
            return {
                "status": "already_optimized",
                "optimized": True,
                "reused": True,
                "dry_run": bool(dry_run),
                "source": str(source),
                "output": str(cache_file),
                "cache_dir": str(cache_dir),
                "rows": rows,
                "row_bytes": stride,
                "bytes": payload_bytes,
                "estimated_output_bytes": int(cache_file.stat().st_size),
                "all_rows_bit_exact": True,
                "source_identity": src_ident,
                "min_free_gib": min_free_gib_f,
            }

    probe_dir = _nearest_existing_dir(cache_dir)
    free_bytes = int(shutil.disk_usage(probe_dir).free)
    floor_bytes = int(min_free_gib_f * _GIB)
    free_after_bytes = free_bytes - estimated_output_bytes
    writable = bool(os.access(probe_dir, os.W_OK))
    sufficient_disk_space = (free_bytes >= floor_bytes) and (free_after_bytes >= floor_bytes)

    if dry_run:
        return {
            "status": "dry_run" if (sufficient_disk_space and writable) else "dry_run_blocked",
            "optimized": False,
            "reused": False,
            "dry_run": True,
            "source": str(source),
            "output": str(cache_file),
            "cache_dir": str(cache_dir),
            "rows": rows,
            "row_bytes": stride,
            "bytes": payload_bytes,
            "estimated_output_bytes": estimated_output_bytes,
            "free_bytes": free_bytes,
            "free_after_bytes": free_after_bytes,
            "min_free_bytes": floor_bytes,
            "min_free_gib": min_free_gib_f,
            "sufficient_disk_space": sufficient_disk_space,
            "writable": writable,
            "replacing_stale": replacing_stale,
            "stale_reason": stale_reason,
            "source_identity": src_ident,
        }

    if not writable:
        raise PermissionError(
            f"Destination cache directory is not writable (read-only media?): {probe_dir}"
        )
    if not sufficient_disk_space:
        raise NgramDiskSpaceError(
            f"Insufficient free disk space on {probe_dir}: "
            f"free={free_bytes / _GIB:.2f} GiB, need={estimated_output_bytes / _GIB:.2f} GiB "
            f"+ floor={min_free_gib_f:.1f} GiB "
            f"(free_after={free_after_bytes / _GIB:.2f} GiB)"
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cache_dir / f".{cache_file.name}.lock"
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise NgramOptimizationLockError(
                f"Another interleaved n-gram conversion is already running (lock: {lock_path})"
            ) from exc

        # Re-check inside lock in case a concurrent worker just completed it.
        if cache_file.exists():
            try:
                _validate_interleaved_cache(cache_file, source, entries)
            except (OSError, ValueError) as exc:
                if output_path is not None:
                    raise FileExistsError(
                        f"Output path already exists and is not a valid interleaved cache "
                        f"for {source}: {cache_file} ({exc})"
                    ) from exc
                replacing_stale = True
            else:
                _update_manifest(cache_dir, source, cache_file, src_ident)
                return {
                    "status": "already_optimized",
                    "optimized": True,
                    "reused": True,
                    "dry_run": False,
                    "source": str(source),
                    "output": str(cache_file),
                    "cache_dir": str(cache_dir),
                    "rows": rows,
                    "row_bytes": stride,
                    "bytes": payload_bytes,
                    "estimated_output_bytes": int(cache_file.stat().st_size),
                    "all_rows_bit_exact": True,
                    "source_identity": src_ident,
                    "min_free_gib": min_free_gib_f,
                }

        live_free = int(shutil.disk_usage(cache_dir).free)
        if live_free < floor_bytes or (live_free - estimated_output_bytes) < floor_bytes:
            raise NgramDiskSpaceError(
                f"Insufficient free disk space on {cache_dir}: "
                f"free={live_free / _GIB:.2f} GiB, need={estimated_output_bytes / _GIB:.2f} GiB "
                f"+ floor={min_free_gib_f:.1f} GiB"
            )

        receipt = convert(
            source,
            cache_file,
            chunk_rows=chunk_rows,
            replace_existing=(output_path is None),
            should_cancel=should_cancel,
            progress_cb=progress_cb,
        )
        _validate_interleaved_cache(cache_file, source, entries)
        _update_manifest(cache_dir, source, cache_file, src_ident)
        return {
            "status": "optimized",
            "optimized": True,
            "reused": False,
            "dry_run": False,
            "source": str(source),
            "output": str(cache_file),
            "cache_dir": str(cache_dir),
            "rows": int(receipt["rows"]),
            "row_bytes": int(receipt["row_bytes"]),
            "bytes": int(receipt["bytes"]),
            "estimated_output_bytes": int(cache_file.stat().st_size),
            "elapsed_s": float(receipt["elapsed_s"]),
            "all_rows_bit_exact": bool(receipt["all_rows_bit_exact"]),
            "replacing_stale": replacing_stale,
            "free_bytes_before": live_free,
            "min_free_gib": min_free_gib_f,
            "source_identity": receipt["source"],
        }
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(lock_fd)
        except OSError:
            pass


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--min-free-gib", type=float, default=DEFAULT_MIN_FREE_GIB)
    args = parser.parse_args(argv)
    out_dir: Path | None = None
    out_file: Path | None = None
    if args.out is not None:
        out_candidate = args.out.expanduser()
        if out_candidate.is_dir() or (
            args.source.expanduser().is_dir()
            and out_candidate.suffix.lower() != ".safetensors"
        ):
            out_dir = out_candidate
        else:
            out_file = out_candidate
    result = optimize_ngram_for_model(
        args.source,
        output_dir=out_dir,
        output_path=out_file,
        dry_run=args.dry_run,
        min_free_gib=args.min_free_gib,
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
