"""Page-residency-aware row gathers for the PLE n-gram sidecar.

Pure Python + NumPy + ctypes: no MLX import, nothing here runs on the GPU,
and every function is safe on a worker thread (the memmaps are read-only and
``mincore``/``madvise`` go through ``ctypes.CDLL``, which releases the GIL).

Why this module exists
----------------------
``_SidecarGather.prepare_rows_np`` opens every big gather with a threaded
``os.pread`` warm pass, then does the real read as one NumPy fancy index over
the memmaps.  On a page-cache-warm table the warm pass is the whole cost:

===============================  ==========  =========
formulation (32,768 rows)        pread warm  memmap fx
===============================  ==========  =========
shipped (step<=64, 512 tasks)      164.8 ms    0.62 ms
**no warm, memmap only**           **0 ms**    0.44 ms
===============================  ==========  =========

That is ~5 us of GIL-contended Python per ``os.pread``, times three maps times
the chunk's unique rows -- the syscall count IS the cost, so no batching or
page-dedup formulation moves it (measured J/W4).

Dropping the warm pass unconditionally is not safe.  Demand-faulting an mmap
is FLAT at 1.40 GiB/s however many threads touch it, while pooled ``pread``
saturates at 12.9 GiB/s (measured 2026-07-11, `mmap-willneed-unwired`): on a
COLD table the fancy index degenerates into serial faults *with the GIL held*,
which stalls the generation thread as well.  The 2026-08-26 receipt puts that
at ~36 s serial vs ~7.5 s pooled for a cold 100k-token prefill.

So the choice is measured, not assumed: :func:`warm_decision` samples the rows
this gather will actually read and asks ``mincore(2)`` whether their pages are
already in core.  A false "cold" costs nothing (it takes the shipped pread
path); a false "warm" is the expensive mistake, so the threshold is high and
an unavailable/erroring probe answers "pread".
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
from collections.abc import Sequence
import ctypes
import ctypes.util
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import struct
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

__all__ = [
    "ENV_FLAG",
    "HOT_CACHE_MB_ENV",
    "MADVISE_ENV",
    "NATIVE_SSD_ENV",
    "NOCACHE_ENV",
    "PIN_META_ENV",
    "PLE_PIN_METADATA_AUTO_OFF_RAM_BYTES",
    "PLE_PIN_SCOPED_UNPIN_META_BYTES",
    "PLE_PIN_SCOPED_UNPIN_MAX_RAM_BYTES",
    "PLE_PREWARM_TIGHTEN_RAM_FRACTION",
    "PLE_PREWARM_TIGHTENED_MARGIN_BYTES",
    "PLE_PREWARM_CAP_UNBOUNDED",
    "PLE_NOCACHE_AUTO_ON_RAM_BYTES",
    "DEFAULT_HOT_CACHE_MB",
    "DEFAULT_SMALL_MINCORE_LIMIT",
    "PREFILL_WARM_ENV",
    "PREWARM_AT_LOAD_ENV",
    "PREWARM_ENV",
    "PREWARM_CHUNK_BYTES",
    "DEFAULT_MAX_SEGMENT_BYTES",
    "MINCORE_INCORE",
    "PAGE_SIZE",
    "RESIDENT_FRACTION_THRESHOLD",
    "SAMPLE_ROWS",
    "PLEBudgetExhaustedError",
    "PLEBudgetLease",
    "PLEBudgetManager",
    "PLEFileRevision",
    "PLEFileRevisionError",
    "PLESegment",
    "PlePinDecision",
    "SegmentedPLETable",
    "active_ple_pin_decision",
    "assert_file_revision",
    "clear_active_ple_pin_decision",
    "close_cached_native_ple_tables",
    "compute_file_revision",
    "default_ple_budget_manager",
    "detect_max_buffer_length",
    "enabled",
    "gather_matrices",
    "gather_rows_native",
    "get_native_ple_ssd_cls",
    "last_opened_ple_info",
    "last_prewarm",
    "log_ple_table_open",
    "madvise_choice",
    "mode_text",
    "native_ple_ssd_stats",
    "native_ssd_decline_counters",
    "native_ssd_enabled",
    "nocache_enabled",
    "hot_cache_mb_default",
    "open_native_ple_table",
    "open_native_ple_table_from_safetensors",
    "pin_metadata_enabled",
    "prefill_warm_choice",
    "apply_prewarm_choice",
    "cold_map_names",
    "prewarm_at_load_enabled",
    "prewarm_file",
    "prewarm_skipped",
    "prewarm_source",
    "read_ngram_header_meta_bytes",
    "record_prewarm",
    "reset_native_ssd_decline_counters",
    "resolve_ple_pin_policy",
    "set_active_ple_pin_decision",
    "free_memory_bytes",
    "parse_prewarm_mode",
    "plan_hot_runs",
    "plan_small_maps_first",
    "prewarm_mode_setting",
    "prewarm_prefix",
    "resolve_budget",
    "run_prewarm",
    "set_prewarm_reservation",
    "load_hotness_order",
    "hotness_path_for",
    "format_prewarm_plan",
    "format_prewarm_result",
    "prewarm_reservation",
    "read_runs",
    "resident_fraction",
    "touch_rows",
    "verify_file_revision",
    "warm_decision",
    "advise_rows",
]

_GIB = 1024**3
ENV_FLAG = "MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY"
NATIVE_SSD_ENV = "MTPLX_PLE_NATIVE_SSD"
PIN_META_ENV = "MTPLX_PLE_PIN_META"
NOCACHE_ENV = "MTPLX_PLE_NOCACHE"
HOT_CACHE_MB_ENV = "MTPLX_PLE_HOT_CACHE_MB"
PLE_PIN_METADATA_AUTO_OFF_RAM_BYTES = 32 * _GIB
PLE_PIN_SCOPED_UNPIN_META_BYTES = 4 * _GIB
PLE_PIN_SCOPED_UNPIN_MAX_RAM_BYTES = 128 * _GIB
PLE_PREWARM_TIGHTEN_RAM_FRACTION = 0.55
PLE_PREWARM_TIGHTENED_MARGIN_BYTES = 16 * _GIB
PLE_PREWARM_CAP_UNBOUNDED: int | None = None
PLE_NOCACHE_AUTO_ON_RAM_BYTES = 36 * _GIB
PLE_HOT_CACHE_96G_RAM_BYTES = 96 * _GIB
PLE_HOT_CACHE_192G_RAM_BYTES = 192 * _GIB
DEFAULT_SMALL_MINCORE_LIMIT = 512
DEFAULT_HOT_CACHE_MB = 64
DEFAULT_HOT_CACHE_MB_96G = 256
DEFAULT_HOT_CACHE_MB_192G = 512

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})

PAGE_SIZE = os.sysconf("SC_PAGESIZE")
MINCORE_INCORE = 0x1

#: How many of the gather's rows to probe.  ~1.9 us per probe on the M5 Max
#: (measured 2026-09-02), so 256 probes is ~0.5 ms against the 165 ms warm
#: pass it decides -- and 256 draws put the sampling error well under the
#: margin between the two regimes this has to tell apart (a prewarmed table
#: probes at 1.00, a cold one at 0.00; there is no realistic middle).
SAMPLE_ROWS = 256

#: Accept the vectorised path only at essentially full residency.  At 1% cold
#: the fancy index pays ~650 serial faults (~40 ms) with the GIL held; below
#: that the pread pool is strictly better, and taking it is never wrong.
RESIDENT_FRACTION_THRESHOLD = 0.99


@lru_cache(maxsize=1)
def enabled() -> bool:
    """Resolve :data:`ENV_FLAG` once.  Unparseable values raise."""

    raw = (os.environ.get(ENV_FLAG) or "").strip().lower()
    if raw in _FALSE:
        return False
    if raw in _TRUE:
        return True
    accepted = sorted((_TRUE | _FALSE) - {""})
    raise ValueError(
        f"{ENV_FLAG} must be one of {accepted}, got {os.environ.get(ENV_FLAG)!r}"
    )


class _Libc:
    """``mincore(2)`` through ctypes, resolved once and never re-raised."""

    _instance: "_Libc | None" = None
    _resolved = False

    def __init__(self) -> None:
        name = ctypes.util.find_library("c")
        if name is None:
            raise OSError("cannot locate libc")
        lib = ctypes.CDLL(name, use_errno=True)
        lib.mincore.restype = ctypes.c_int
        lib.mincore.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_char_p,
        ]
        lib.madvise.restype = ctypes.c_int
        lib.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib = lib

    @classmethod
    def get(cls) -> "_Libc | None":
        if not cls._resolved:
            cls._resolved = True
            try:
                cls._instance = cls()
            except Exception:
                cls._instance = None
        return cls._instance


def _row_address(memmap, row: int) -> tuple[int, int]:
    """(byte address, byte length) of one row of a 2-D numpy memmap."""

    stride = int(memmap.strides[0])
    return int(memmap.ctypes.data) + int(row) * stride, stride


def resident_fraction(memmap, rows, *, sample: int = SAMPLE_ROWS):
    """Fraction of the sampled rows' pages already in core, or None.

    ``rows`` is any 1-D integer array of row indices.  The sample is a fixed
    stride through it rather than a random draw: the answer must not move
    run to run for the same gather, or an A/B could not attribute a delta to
    the code instead of to the sampler.
    """

    libc = _Libc.get()
    if libc is None:
        return None
    total = int(len(rows))
    if total <= 0:
        return None
    step = max(1, total // max(1, int(sample)))
    pages = 0
    resident = 0
    buffer = ctypes.create_string_buffer(8)
    try:
        for i in range(0, total, step):
            address, length = _row_address(memmap, int(rows[i]))
            start = (address // PAGE_SIZE) * PAGE_SIZE
            end = -(-(address + length) // PAGE_SIZE) * PAGE_SIZE
            span = end - start
            count = span // PAGE_SIZE
            if count > len(buffer):
                buffer = ctypes.create_string_buffer(count)
            if libc.lib.mincore(ctypes.c_void_p(start), span, buffer) != 0:
                return None
            pages += count
            resident += sum(
                1 for byte in buffer.raw[:count] if byte & MINCORE_INCORE
            )
    except Exception:
        return None
    if pages <= 0:
        return None
    return resident / pages


def warm_decision(memmaps, rows, *, sample: int = SAMPLE_ROWS):
    """``("vectorized" | "pread", fraction_or_None)`` for this gather.

    Every map is probed, and the WORST answers: the gather reads all three,
    so one cold map is a cold gather.
    """

    worst = None
    for memmap in memmaps:
        fraction = resident_fraction(memmap, rows, sample=sample)
        if fraction is None:
            return "pread", None
        worst = fraction if worst is None else min(worst, fraction)
    if worst is None:
        return "pread", None
    if worst >= RESIDENT_FRACTION_THRESHOLD:
        return "vectorized", worst
    return "pread", worst


def cold_map_names(memmaps: dict, rows, *, sample: int = SAMPLE_ROWS):
    """Names of the maps this gather would fault on, or None when unknown.

    The warm pass is one ``pread`` per row PER MAP, and its cost is the syscall
    count, not the I/O (module docstring).  Residency is a per-map fact: once
    the pre-read has filled the two small maps (scales and biases, 3 GiB each)
    they stay in core, and only the 24 GiB weight map is cold for a text the
    engine has not seen.  Warming just the cold maps is a third of the
    syscalls.  An empty list means every map is in core (the vectorised
    gather needs no warm pass at all); None means residency could not be read
    and the caller warms everything, as before.
    """

    cold = []
    for name, memmap in memmaps.items():
        fraction = resident_fraction(memmap, rows, sample=sample)
        if fraction is None:
            return None
        if fraction < RESIDENT_FRACTION_THRESHOLD:
            cold.append(name)
    return cold


# ---------------------------------------------------------------------------
# Native C++/ObjC++ SSD n-gram gather wiring (mtplx._engine.PleSsdTable)
# ---------------------------------------------------------------------------

_NATIVE_DECLINE_LOCK = threading.Lock()
_NATIVE_DECLINE_COUNTERS: dict[str, int] = {}
_NATIVE_WARNED_REASONS: set[str] = set()

_NATIVE_CACHE_LOCK = threading.Lock()
_NATIVE_TABLE_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_NATIVE_TABLE_CACHE_MAX = 4
_NATIVE_EVICTED_STATS: dict[str, float | int] = {
    "native_calls": 0,
    "total_rows": 0,
    "unique_rows": 0,
    "warm_mmap_rows": 0,
    "mmap_warm_rows": 0,
    "hot_cache_hits": 0,
    "hot_cache_misses": 0,
    "cold_pread_rows": 0,
    "coalesced_pread_calls": 0,
    "total_gather_us": 0.0,
    "async_calls": 0,
    "dequant_calls": 0,
}

_SAFETENSORS_DTYPE_TO_NATIVE = {
    "BF16": "bf16",
    "F16": "f16",
    "F32": "f32",
    "U32": "u32",
    "U16": "u16",
    "U8": "u8",
}


_POLICY_LOCK = threading.Lock()
_ACTIVE_PLE_PIN_DECISION: "PlePinDecision | None" = None
_LAST_OPENED_PLE_INFO: dict[str, Any] = {}

_SAFETENSORS_ITEMSIZE = {
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "U16": 2,
    "I16": 2,
    "U8": 1,
    "I8": 1,
}


@dataclass(frozen=True)
class PlePinDecision:
    """Authoritative pre-load PLE metadata pin, layout, and prewarm decision."""

    pin_metadata: bool
    reason: str
    source_identity: dict[str, Any]
    meta_bytes: int
    layout: Literal["planar", "interleaved"]
    interleaved_path: Path | None
    prewarm_cap_bytes: int | None
    layout_source: Literal["none", "auto", "explicit"] = "none"

    def __post_init__(self) -> None:
        if self.prewarm_cap_bytes is not None:
            cap_i = int(self.prewarm_cap_bytes)
            object.__setattr__(
                self,
                "prewarm_cap_bytes",
                None if cap_i < 0 else cap_i,
            )
        if self.layout_source not in ("none", "auto", "explicit"):
            raise ValueError(
                "PlePinDecision.layout_source must be 'none', 'auto', or 'explicit', "
                f"got {self.layout_source!r}"
            )

    @property
    def pinned_bytes(self) -> int:
        return int(self.meta_bytes) if self.pin_metadata else 0

    @property
    def prewarm_tightened(self) -> bool:
        return self.prewarm_cap_bytes is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pin_metadata": bool(self.pin_metadata),
            "reason": str(self.reason),
            "source_identity": dict(self.source_identity),
            "meta_bytes": int(self.meta_bytes),
            "pinned_bytes": int(self.pinned_bytes),
            "layout": str(self.layout),
            "layout_source": str(self.layout_source),
            "interleaved_path": (
                None if self.interleaved_path is None else str(self.interleaved_path)
            ),
            "prewarm_cap_bytes": (
                None
                if self.prewarm_cap_bytes is None
                else int(self.prewarm_cap_bytes)
            ),
            "prewarm_tightened": bool(self.prewarm_tightened),
        }


def set_active_ple_pin_decision(
    decision: PlePinDecision | None,
) -> PlePinDecision | None:
    """Publish the active pre-load PLE pin policy for this process."""
    global _ACTIVE_PLE_PIN_DECISION
    with _POLICY_LOCK:
        _ACTIVE_PLE_PIN_DECISION = decision
    return decision


def active_ple_pin_decision() -> PlePinDecision | None:
    """Return the active pre-load :class:`PlePinDecision`, or ``None``."""
    with _POLICY_LOCK:
        return _ACTIVE_PLE_PIN_DECISION


def clear_active_ple_pin_decision() -> None:
    """Clear the published pre-load PLE pin policy (for tests and reloads)."""
    set_active_ple_pin_decision(None)


def log_ple_table_open(
    *,
    layout: str,
    pin_metadata: bool,
    reason: str,
    meta_bytes: int,
    pinned_bytes: int,
    path: Path | str | None = None,
) -> dict[str, Any]:
    """Record and clearly log the actual opened PLE table layout and pin state."""
    rec = {
        "layout": str(layout),
        "pin_metadata": bool(pin_metadata),
        "reason": str(reason),
        "meta_bytes": max(0, int(meta_bytes)),
        "pinned_bytes": max(0, int(pinned_bytes)),
        "path": None if path is None else str(path),
    }
    with _POLICY_LOCK:
        _LAST_OPENED_PLE_INFO.clear()
        _LAST_OPENED_PLE_INFO.update(rec)
    msg = (
        "[mtplx] PLE n-gram table opened: "
        f"layout={rec['layout']} pin_metadata={rec['pin_metadata']} "
        f"reason={rec['reason']} "
        f"meta_bytes={rec['meta_bytes']} ({rec['meta_bytes'] / _GIB:.3f} GiB) "
        f"pinned_bytes={rec['pinned_bytes']} ({rec['pinned_bytes'] / _GIB:.3f} GiB)"
        + (f" path={rec['path']}" if rec["path"] else "")
    )
    logger.info(msg)
    try:
        print(msg, flush=True)
    except (OSError, ValueError):
        pass
    return rec


def last_opened_ple_info() -> dict[str, Any]:
    """Return metadata recorded from the most recently opened native PLE table."""
    with _POLICY_LOCK:
        return dict(_LAST_OPENED_PLE_INFO)


def _detect_total_ram_bytes() -> int | None:
    try:
        import psutil

        total = int(psutil.virtual_memory().total)
        if total > 0:
            return total
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            total = int(
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "hw.memsize"],
                    text=True,
                ).strip()
            )
            if total > 0:
                return total
        except Exception:
            pass
    try:
        total = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        return total if total > 0 else None
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _parse_bool_value(raw: str | bool | None, *, key: str) -> bool | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text == "":
        return None
    if text in _FALSE:
        return False
    if text in _TRUE:
        return True
    accepted = sorted((_TRUE | _FALSE) - {""})
    raise ValueError(f"{key} must be one of {accepted}, got {raw!r}")


def _tensor_header_nbytes(info: dict[str, Any]) -> int:
    offsets = info.get("data_offsets")
    if isinstance(offsets, (list, tuple)) and len(offsets) == 2:
        span = int(offsets[1]) - int(offsets[0])
        if span >= 0:
            return span
    shape = info.get("shape") or ()
    itemsize = _SAFETENSORS_ITEMSIZE.get(str(info.get("dtype") or ""), 0)
    elems = 1
    for dim in shape:
        elems *= int(dim)
    return max(0, elems * itemsize)


@dataclass(frozen=True)
class _NgramHeaderInspection:
    kind: Literal["missing", "planar", "interleaved", "segmented"]
    primary_path: Path | None
    meta_bytes: int
    has_quant_meta: bool
    source_identity: dict[str, Any]
    entries: dict[str, tuple[dict[str, Any], int]] | None


def _inspect_single_safetensors_header(
    path: Path, *, prefix: str = "ngram."
) -> _NgramHeaderInspection:
    from mtplx import ngram_row_layout

    resolved = path.expanduser().resolve()
    hdr, data_start = ngram_row_layout.header(resolved)
    ident = ngram_row_layout.identity(resolved)
    meta = hdr.get("__metadata__") if isinstance(hdr.get("__metadata__"), dict) else {}

    if "ngram.records" in hdr and meta.get("format") == ngram_row_layout.FORMAT:
        parts = json.loads(meta["parts"])
        meta_bytes = 0
        has_quant_meta = False
        for name, info in parts:
            if name in ("scales", "biases"):
                has_quant_meta = True
                shape = info.get("shape") or ()
                itemsize = _SAFETENSORS_ITEMSIZE.get(str(info.get("dtype") or ""), 0)
                if len(shape) == 2 and itemsize > 0:
                    meta_bytes += int(shape[0]) * int(shape[1]) * itemsize
        rec_shape = hdr["ngram.records"].get("shape")
        if not isinstance(rec_shape, list) or len(rec_shape) != 2:
            raise ValueError(f"Invalid interleaved n-gram header in {resolved}")
        rows, stride = int(rec_shape[0]), int(rec_shape[1])
        expected_size = data_start + rows * stride
        actual_size = resolved.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"Interleaved n-gram cache {resolved} is truncated "
                f"(actual={actual_size} B, expected={expected_size} B)"
            )
        return _NgramHeaderInspection(
            kind="interleaved",
            primary_path=resolved,
            meta_bytes=int(meta_bytes),
            has_quant_meta=has_quant_meta,
            source_identity=ident,
            entries=None,
        )

    entries: dict[str, tuple[dict[str, Any], int]] = {}
    for name in ("weight", "scales", "biases"):
        key = prefix + name
        if key in hdr and isinstance(hdr[key], dict):
            entries[name] = (hdr[key], data_start)
    meta_bytes = 0
    has_quant_meta = "scales" in entries and "biases" in entries
    for name in ("scales", "biases"):
        if name in entries:
            meta_bytes += _tensor_header_nbytes(entries[name][0])
    is_seg = ngram_row_layout._is_segmented_ngram_name(resolved.name)
    return _NgramHeaderInspection(
        kind="segmented" if is_seg else "planar",
        primary_path=resolved,
        meta_bytes=int(meta_bytes),
        has_quant_meta=has_quant_meta,
        source_identity=ident,
        entries=entries or None,
    )


def _inspect_ngram_source(
    ngram_path: Path | str | Sequence[Path | str] | None,
    *,
    prefix: str = "ngram.",
) -> _NgramHeaderInspection:
    from mtplx import ngram_row_layout

    if ngram_path is None:
        return _NgramHeaderInspection("missing", None, 0, False, {}, None)

    if isinstance(ngram_path, (list, tuple)):
        paths = [Path(p).expanduser() for p in ngram_path if p is not None]
        if not paths:
            return _NgramHeaderInspection("missing", None, 0, False, {}, None)
        if len(paths) == 1:
            return _inspect_ngram_source(paths[0], prefix=prefix)
        total_meta = 0
        has_quant = False
        shard_idents = []
        for sp in paths:
            if not sp.is_file():
                continue
            insp = _inspect_single_safetensors_header(sp, prefix=prefix)
            total_meta += insp.meta_bytes
            has_quant = has_quant or insp.has_quant_meta
            shard_idents.append(insp.source_identity)
        if not shard_idents:
            return _NgramHeaderInspection("missing", None, 0, False, {}, None)
        return _NgramHeaderInspection(
            kind="segmented",
            primary_path=None,
            meta_bytes=int(total_meta),
            has_quant_meta=has_quant,
            source_identity={"kind": "segmented", "shards": shard_idents},
            entries=None,
        )

    p = Path(ngram_path).expanduser()
    if p.is_dir():
        found = ngram_row_layout.find_model_ngram_source(p)
        if found["kind"] == "missing":
            return _NgramHeaderInspection("missing", None, 0, False, {}, None)
        if found["kind"] == "segmented":
            return _inspect_ngram_source(found["paths"], prefix=prefix)
        return _inspect_single_safetensors_header(found["path"], prefix=prefix)

    if not p.is_file():
        return _NgramHeaderInspection("missing", None, 0, False, {}, None)
    return _inspect_single_safetensors_header(p, prefix=prefix)


def read_ngram_header_meta_bytes(
    ngram_path: Path | str | Sequence[Path | str] | None,
    *,
    prefix: str = "ngram.",
) -> tuple[int, dict[str, Any]]:
    """Return ``(meta_bytes, source_identity)`` by reading safetensors headers only."""
    insp = _inspect_ngram_source(ngram_path, prefix=prefix)
    return int(insp.meta_bytes), dict(insp.source_identity)


def _resolve_effective_engine_limit_bytes(
    total_ram_bytes: int,
    memory_limit_bytes: int | None,
) -> int:
    if memory_limit_bytes is not None:
        return max(0, int(memory_limit_bytes))
    try:
        from mtplx.memory_plan import parse_memory_limit_bytes, usable_engine_bytes

        cap = parse_memory_limit_bytes(os.environ.get("MTPLX_MEMORY_LIMIT_BYTES"))
        if cap is not None:
            return max(0, int(cap))
        return max(0, int(usable_engine_bytes(int(total_ram_bytes))))
    except Exception:
        return max(0, int(total_ram_bytes * 0.75))


def resolve_ple_pin_policy(
    *,
    total_ram_bytes: int | None,
    model_weights_bytes: int | None,
    ngram_path: Path | str | Sequence[Path | str] | None,
    explicit_env: str | bool | None = None,
    allow_scoped_auto_unpin: bool = True,
    memory_limit_bytes: int | None = None,
    cache_dir: Path | str | None = None,
    row_file_env: str | Path | None = None,
) -> PlePinDecision:
    """Authoritative pre-load resolver for PLE metadata pinning, layout, and prewarm cap.

    Reads safetensors headers only (never loads or mmaps model or n-gram weights).
    Rules in precedence order:
    1. Explicit ``MTPLX_PLE_PIN_META`` / ``explicit_env`` override always wins.
    2. Small Macs (``<= 32 GiB``) auto-disable metadata pinning.
    3. Unquantized tables with no scales/biases do not pin metadata.
    4. When ``allow_scoped_auto_unpin=True`` (default after Stage G3), unpin when
       ``source_meta_bytes >= 4 GiB`` and ``total_ram_bytes <= 128 GiB``.
       Scale that metadata threshold with RAM when weights and metadata
       already take at least 55% of the engine budget.
    5. Prewarm reserve tightens when
       ``model_weights_bytes + source_meta_bytes >= 0.55 * total_ram_bytes``;
       otherwise ``prewarm_cap_bytes is None`` (``PLE_PREWARM_CAP_UNBOUNDED``).
    """
    from mtplx import ngram_row_layout

    if explicit_env is None:
        explicit_pin = _parse_bool_value(os.environ.get(PIN_META_ENV), key=PIN_META_ENV)
    else:
        explicit_pin = _parse_bool_value(explicit_env, key=PIN_META_ENV)

    ram_bytes = (
        _detect_total_ram_bytes()
        if total_ram_bytes is None
        else int(total_ram_bytes)
    )
    weights_bytes = 0 if model_weights_bytes is None else max(0, int(model_weights_bytes))

    insp = _inspect_ngram_source(ngram_path)

    raw_row_file = (
        str(row_file_env).strip()
        if row_file_env is not None
        else (
            (os.environ.get(ngram_row_layout.NGRAM_ROW_FILE_ENV) or "").strip()
            if ngram_path is not None
            else ""
        )
    )
    layout: Literal["planar", "interleaved"] = "planar"
    layout_source: Literal["none", "auto", "explicit"] = "none"
    interleaved_path: Path | None = None
    if raw_row_file:
        if insp.kind == "segmented":
            raise ValueError(
                f"Explicit {ngram_row_layout.NGRAM_ROW_FILE_ENV} cannot be used "
                "with segmented multi-shard PLE sources"
            )
        if insp.kind == "missing" or insp.primary_path is None:
            raise FileNotFoundError(
                f"Explicit {ngram_row_layout.NGRAM_ROW_FILE_ENV}={raw_row_file!r} "
                "requires an existing planar n-gram source table"
            )
        resolved_cache, resolved_layout, _warn = ngram_row_layout.resolve_interleaved_cache(
            insp.primary_path,
            insp.entries,
            explicit_path=raw_row_file,
            cache_dir=cache_dir,
        )
        layout = resolved_layout
        layout_source = "explicit" if resolved_layout == "interleaved" else "none"
        interleaved_path = resolved_cache
    elif insp.kind == "interleaved" and insp.primary_path is not None:
        layout = "interleaved"
        layout_source = "explicit"
        interleaved_path = insp.primary_path
    elif insp.kind == "planar" and insp.primary_path is not None:
        found_cache, _warn = ngram_row_layout.discover_interleaved_cache(
            insp.primary_path,
            insp.entries,
            cache_dir=cache_dir,
        )
        if found_cache is not None:
            layout = "interleaved"
            layout_source = "auto"
            interleaved_path = found_cache

    meta_bytes = int(insp.meta_bytes)
    scoped_candidate = (
        meta_bytes >= PLE_PIN_SCOPED_UNPIN_META_BYTES
        and ram_bytes is not None
        and 0 < ram_bytes <= PLE_PIN_SCOPED_UNPIN_MAX_RAM_BYTES
    )
    if explicit_pin is not None:
        pin_metadata = bool(explicit_pin)
        reason = "explicit_env_on" if pin_metadata else "explicit_env_off"
    elif ram_bytes is not None and 0 < ram_bytes <= PLE_PIN_METADATA_AUTO_OFF_RAM_BYTES:
        pin_metadata = False
        reason = f"small_mac_auto_off(ram={ram_bytes / _GIB:.0f}GiB<=32GiB)"
    elif insp.kind != "missing" and not insp.has_quant_meta:
        pin_metadata = False
        reason = "no_quant_metadata"
    elif allow_scoped_auto_unpin and scoped_candidate:
        pin_metadata = False
        reason = (
            f"scoped_auto_unpin(meta={meta_bytes / _GIB:.3f}GiB>=4GiB,"
            f"ram={ram_bytes / _GIB:.0f}GiB<=128GiB)"
        )
    elif (
        allow_scoped_auto_unpin
        and ram_bytes and 0 < ram_bytes < PLE_PIN_SCOPED_UNPIN_MAX_RAM_BYTES
        and weights_bytes > 0
        and meta_bytes * PLE_PIN_SCOPED_UNPIN_MAX_RAM_BYTES >= ram_bytes * PLE_PIN_SCOPED_UNPIN_META_BYTES
        and (weights_bytes + meta_bytes) * 100
        >= 55 * _resolve_effective_engine_limit_bytes(ram_bytes, memory_limit_bytes)
    ):
        pin_metadata = False
        reason = "scoped_auto_unpin_budget"
    else:
        pin_metadata = True
        if scoped_candidate and not allow_scoped_auto_unpin:
            reason = (
                f"default_pin_on_g3_gated(meta={meta_bytes / _GIB:.3f}GiB,"
                f"ram={ram_bytes / _GIB:.0f}GiB)"
            )
        else:
            reason = "default_pin_on"

    prewarm_tightened = (
        ram_bytes is not None
        and ram_bytes > 0
        and weights_bytes > 0
        and (weights_bytes + meta_bytes) * 100 >= ram_bytes * 55
    )
    prewarm_cap_bytes: int | None
    if not prewarm_tightened:
        prewarm_cap_bytes = PLE_PREWARM_CAP_UNBOUNDED
    elif pin_metadata:
        prewarm_cap_bytes = 0
    else:
        eff_limit = _resolve_effective_engine_limit_bytes(ram_bytes, memory_limit_bytes)
        tight_headroom = max(
            0,
            ram_bytes - max(eff_limit, weights_bytes) - PLE_PREWARM_TIGHTENED_MARGIN_BYTES,
        )
        prewarm_cap_bytes = min(meta_bytes, tight_headroom) if meta_bytes > 0 else 0

    return PlePinDecision(
        pin_metadata=pin_metadata,
        reason=reason,
        source_identity=dict(insp.source_identity),
        meta_bytes=meta_bytes,
        layout=layout,
        interleaved_path=interleaved_path,
        prewarm_cap_bytes=(
            None if prewarm_cap_bytes is None else int(prewarm_cap_bytes)
        ),
        layout_source=layout_source,
    )


def native_ssd_enabled() -> bool:
    """True unless ``MTPLX_PLE_NATIVE_SSD`` explicitly opts out (ABBA switch)."""

    parsed = _parse_bool_env(NATIVE_SSD_ENV)
    return True if parsed is None else bool(parsed)


def pin_metadata_enabled(total_memory_bytes: int | None = None) -> bool:
    """Authoritative pin-metadata check backed by :func:`resolve_ple_pin_policy`.

    Explicit ``MTPLX_PLE_PIN_META`` always wins. When unset and an active
    pre-load :class:`PlePinDecision` is published (with ``total_memory_bytes``
    not overridden), returns that decision; otherwise resolves via
    :func:`resolve_ple_pin_policy` (auto-OFF on ``<= 32 GiB`` Macs).
    """

    raw = os.environ.get(PIN_META_ENV)
    if raw is not None and raw.strip() != "":
        return resolve_ple_pin_policy(
            total_ram_bytes=total_memory_bytes,
            model_weights_bytes=0,
            ngram_path=None,
            explicit_env=raw,
        ).pin_metadata
    if total_memory_bytes is None:
        active = active_ple_pin_decision()
        if active is not None:
            return bool(active.pin_metadata)
    return resolve_ple_pin_policy(
        total_ram_bytes=total_memory_bytes,
        model_weights_bytes=0,
        ngram_path=None,
    ).pin_metadata


def nocache_enabled(total_memory_bytes: int | None = None) -> bool:
    """True when ``PleSsdTable`` should set ``F_NOCACHE=1`` on backing fds.

    Auto-ON on Macs with <= 36 GiB physical RAM (avoiding page-cache pressure
    against model weights), auto-OFF on >= 48 GiB Macs so OS page cache serves
    warm hits without GPU-wired RAM. ``MTPLX_PLE_NOCACHE`` always overrides.
    """

    parsed = _parse_bool_env(NOCACHE_ENV)
    if parsed is not None:
        return bool(parsed)
    if total_memory_bytes is not None:
        mem_bytes = int(total_memory_bytes)
    else:
        try:
            mem_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        except (AttributeError, OSError, TypeError, ValueError):
            mem_bytes = 0
    if mem_bytes > 0 and mem_bytes <= PLE_NOCACHE_AUTO_ON_RAM_BYTES:
        return True
    return False


def hot_cache_mb_default(total_memory_bytes: int | None = None) -> int:
    """Default C++ direct-mapped hot-row cache budget in MiB (0 disables).

    Scales with unified memory headroom when ``MTPLX_PLE_HOT_CACHE_MB`` is unset:
    - ``<= 64 GiB`` (or unknown): ``64 MiB`` (zero RAM regression on tight Macs)
    - ``96..191 GiB`` (e.g. 128 GB M5 Max): ``256 MiB`` (4x hot-row cache)
    - ``>= 192 GiB``: ``512 MiB``
    """

    raw = os.environ.get(HOT_CACHE_MB_ENV)
    if raw is not None and raw.strip() != "":
        val = int(raw.strip())
        if val < 0:
            raise ValueError(f"{HOT_CACHE_MB_ENV} must be non-negative, got {raw!r}")
        return val
    if total_memory_bytes is not None:
        mem_bytes = int(total_memory_bytes)
    else:
        try:
            mem_bytes = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
        except (AttributeError, OSError, TypeError, ValueError):
            mem_bytes = 0
    if mem_bytes >= PLE_HOT_CACHE_192G_RAM_BYTES:
        return DEFAULT_HOT_CACHE_MB_192G
    if mem_bytes >= PLE_HOT_CACHE_96G_RAM_BYTES:
        return DEFAULT_HOT_CACHE_MB_96G
    return DEFAULT_HOT_CACHE_MB


def _record_native_decline(reason: str, detail: str = "") -> None:
    """Increment decline counter and emit one loud warning per reason."""

    emit = False
    with _NATIVE_DECLINE_LOCK:
        _NATIVE_DECLINE_COUNTERS[reason] = _NATIVE_DECLINE_COUNTERS.get(reason, 0) + 1
        if reason not in _NATIVE_WARNED_REASONS:
            _NATIVE_WARNED_REASONS.add(reason)
            emit = True
    if emit:
        suffix = f": {detail}" if detail else ""
        try:
            print(
                f"[mtplx] WARNING: native PLE SSD gather fell back to Python/NumPy "
                f"(reason={reason}{suffix})",
                file=sys.stderr,
                flush=True,
            )
        except (OSError, ValueError):
            pass


def native_ssd_decline_counters() -> dict[str, int]:
    """Copy of explicit native PLE SSD decline counters for telemetry/health."""

    with _NATIVE_DECLINE_LOCK:
        return dict(_NATIVE_DECLINE_COUNTERS)


def reset_native_ssd_decline_counters() -> None:
    """Clear decline counters and once-per-reason warning flags (for tests)."""

    with _NATIVE_DECLINE_LOCK:
        _NATIVE_DECLINE_COUNTERS.clear()
        _NATIVE_WARNED_REASONS.clear()


def get_native_ple_ssd_cls():
    """Return ``mtplx._engine.PleSsdTable`` or ``None`` with loud decline telemetry.

    Returns ``None`` silently only when ``MTPLX_PLE_NATIVE_SSD=0`` explicitly
    opts out.  Never imports ``mlx.core`` at module load time; the native
    module is resolved lazily on first use.
    """

    if not native_ssd_enabled():
        return None
    existing = sys.modules.get("mtplx._engine")
    if existing is not None:
        cls = getattr(existing, "PleSsdTable", None)
        if cls is not None:
            return cls
        _record_native_decline(
            "symbol_missing",
            "loaded mtplx._engine does not export PleSsdTable; rebuild via native/build.sh",
        )
        return None
    try:
        from mtplx.engine import runtime as engine_runtime

        mod = engine_runtime.native_module()
    except Exception as exc:
        _record_native_decline("engine_unavailable", str(exc))
        return None
    cls = getattr(mod, "PleSsdTable", None)
    if cls is None:
        _record_native_decline(
            "symbol_missing",
            "mtplx._engine does not export PleSsdTable; rebuild via native/build.sh",
        )
        return None
    return cls


def _accumulate_closed_stats(tbl) -> None:
    try:
        st = tbl.stats()
    except Exception:
        return
    for key in (
        "native_calls",
        "total_rows",
        "unique_rows",
        "warm_mmap_rows",
        "mmap_warm_rows",
        "hot_cache_hits",
        "hot_cache_misses",
        "cold_pread_rows",
        "coalesced_pread_calls",
        "async_calls",
        "dequant_calls",
    ):
        _NATIVE_EVICTED_STATS[key] = int(_NATIVE_EVICTED_STATS[key]) + int(st.get(key, 0))
    _NATIVE_EVICTED_STATS["total_gather_us"] = float(
        _NATIVE_EVICTED_STATS["total_gather_us"]
    ) + float(st.get("total_gather_us", 0.0))


def close_cached_native_ple_tables() -> int:
    """Close and release all cached native ``PleSsdTable`` instances."""

    with _NATIVE_CACHE_LOCK:
        items = list(_NATIVE_TABLE_CACHE.values())
        _NATIVE_TABLE_CACHE.clear()
        for tbl in items:
            _accumulate_closed_stats(tbl)
            try:
                tbl.close()
            except Exception:
                pass
        return len(items)


atexit.register(close_cached_native_ple_tables)


def native_ple_ssd_stats() -> dict:
    """Aggregate native PLE SSD stats across cached and closed tables."""

    with _NATIVE_CACHE_LOCK:
        totals = dict(_NATIVE_EVICTED_STATS)
        pinned = 0
        hot_bytes = 0
        last_us = 0.0
        for tbl in _NATIVE_TABLE_CACHE.values():
            try:
                st = tbl.stats()
            except Exception:
                continue
            for key in (
                "native_calls",
                "total_rows",
                "unique_rows",
                "warm_mmap_rows",
                "mmap_warm_rows",
                "hot_cache_hits",
                "hot_cache_misses",
                "cold_pread_rows",
                "coalesced_pread_calls",
                "async_calls",
                "dequant_calls",
            ):
                totals[key] = int(totals[key]) + int(st.get(key, 0))
            totals["total_gather_us"] = float(totals["total_gather_us"]) + float(
                st.get("total_gather_us", 0.0)
            )
            pinned += int(st.get("pinned_meta_bytes", 0))
            hot_bytes += int(st.get("hot_cache_bytes", 0))
            last_us = float(st.get("last_gather_us", 0.0))
        cached_count = len(_NATIVE_TABLE_CACHE)
    totals["hits_memmap"] = totals["warm_mmap_rows"]
    totals["reads_pread"] = totals["cold_pread_rows"]
    totals["pinned_meta_bytes"] = pinned
    totals["hot_cache_bytes"] = hot_bytes
    totals["last_gather_us"] = last_us
    totals["cached_tables"] = cached_count
    totals["enabled"] = native_ssd_enabled()
    totals["pin_metadata_default"] = pin_metadata_enabled()
    totals["nocache_default"] = nocache_enabled()
    totals["hot_cache_mb_default"] = hot_cache_mb_default()
    totals["decline_counters"] = native_ssd_decline_counters()
    active = active_ple_pin_decision()
    totals["active_policy"] = None if active is None else active.to_dict()
    totals["last_opened"] = last_opened_ple_info()
    return totals


def _raw_dtype_tag_for_np(dtype) -> str | None:
    import numpy as np

    dt = np.dtype(dtype)
    if dt.byteorder == ">":
        return None
    if dt == np.float32:
        return "f32"
    if dt == np.float16:
        return "f16"
    if dt.itemsize == 4:
        return "u32"
    if dt.itemsize == 2:
        return "u16"
    if dt.itemsize == 1:
        return "u8"
    return None


def _memmap_file_extent(arr):
    """Return file-backed extent metadata for a 2-D ``np.memmap`` or view, else ``None``."""

    import numpy as np

    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        return None
    rows, cols = int(arr.shape[0]), int(arr.shape[1])
    itemsize = int(arr.dtype.itemsize)
    if itemsize <= 0 or cols < 0 or rows < 0:
        return None
    if cols > 1 and int(arr.strides[1]) != itemsize:
        return None
    row_stride = int(arr.strides[0]) if rows > 1 else cols * itemsize
    row_bytes = cols * itemsize
    if row_stride < row_bytes:
        return None

    base = arr
    while base is not None and not isinstance(base, np.memmap):
        base = getattr(base, "base", None)
    if not isinstance(base, np.memmap):
        return None
    filename = getattr(base, "filename", None)
    if not filename:
        return None
    delta = int(arr.ctypes.data) - int(base.ctypes.data)
    if delta < 0:
        return None
    offset = int(base.offset) + delta
    if offset < 0:
        return None
    nbytes = 0 if rows == 0 else (rows - 1) * row_stride + row_bytes
    return (str(filename), offset, nbytes, row_stride, rows, cols, np.dtype(arr.dtype))


def _stat_key(path: str, stat_cache: dict[str, tuple]) -> tuple | None:
    cached = stat_cache.get(path)
    if cached is not None:
        return cached
    try:
        st = os.stat(path)
    except OSError:
        return None
    fp = (int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))
    stat_cache[path] = fp
    return fp


def _get_cached_table(cache_key: tuple, factory):
    with _NATIVE_CACHE_LOCK:
        tbl = _NATIVE_TABLE_CACHE.get(cache_key)
        if tbl is not None and not tbl.closed:
            _NATIVE_TABLE_CACHE.move_to_end(cache_key)
            return tbl
        if tbl is not None:
            _NATIVE_TABLE_CACHE.pop(cache_key, None)
    # Open outside the cache lock so metadata pread does not stall other tables.
    created = factory()
    with _NATIVE_CACHE_LOCK:
        existing = _NATIVE_TABLE_CACHE.get(cache_key)
        if existing is not None and not existing.closed:
            _NATIVE_TABLE_CACHE.move_to_end(cache_key)
            try:
                created.close()
            except Exception:
                pass
            return existing
        _NATIVE_TABLE_CACHE[cache_key] = created
        _NATIVE_TABLE_CACHE.move_to_end(cache_key)
        while len(_NATIVE_TABLE_CACHE) > _NATIVE_TABLE_CACHE_MAX:
            _old_key, old_tbl = _NATIVE_TABLE_CACHE.popitem(last=False)
            _accumulate_closed_stats(old_tbl)
            try:
                old_tbl.close()
            except Exception:
                pass
        return created


def _infer_quant_geometry(w_cols: int, m_cols: int) -> tuple[int, int, int] | None:
    """Pick any valid ``(dim, bits, group_size)`` matching packed raw widths."""

    if w_cols <= 0 or m_cols <= 0:
        return None
    for bits in (4, 8, 2):
        if (w_cols * 32) % bits != 0:
            continue
        dim = (w_cols * 32) // bits
        if dim % m_cols == 0:
            return dim, bits, dim // m_cols
    return None


def _resolve_quant_triplet_table(cls, extents: dict, *, pin_meta: bool, stat_cache: dict):
    """Build or fetch a single 3-map ``PleSsdTable`` when extents form a valid triplet."""

    import numpy as np

    ew = extents["weight"]
    es = extents["scales"]
    eb = extents["biases"]
    w_path, w_off, w_nb, w_st, w_rows, w_cols, w_dt = ew
    s_path, s_off, s_nb, s_st, s_rows, s_cols, s_dt = es
    b_path, b_off, b_nb, b_st, b_rows, b_cols, b_dt = eb
    if w_rows != s_rows or w_rows != b_rows or s_cols != b_cols:
        return None
    if w_dt != np.uint32 or s_dt != b_dt:
        return None
    if s_dt == np.float32:
        s_tag = "f32"
    elif s_dt == np.float16:
        s_tag = "f16"
    elif s_dt == np.uint16:
        s_tag = "bf16"
    else:
        return None
    geom = _infer_quant_geometry(w_cols, s_cols)
    if geom is None:
        return None
    dim, bits, group_size = geom
    fp_w = _stat_key(w_path, stat_cache)
    fp_s = _stat_key(s_path, stat_cache)
    fp_b = _stat_key(b_path, stat_cache)
    if fp_w is None or fp_s is None or fp_b is None:
        return None
    nc = nocache_enabled()
    hc_mb = hot_cache_mb_default()
    key = (
        "triplet",
        w_path, fp_w, w_off, w_nb, w_st,
        s_path, fp_s, s_off, s_nb, s_st,
        b_path, fp_b, b_off, b_nb, b_st,
        w_rows, dim, bits, group_size, s_tag, bool(pin_meta),
        bool(nc), int(hc_mb),
    )

    def _make():
        _name, adv = madvise_choice()
        return cls(
            w_path,
            w_off,
            w_nb,
            w_st,
            w_rows,
            dim,
            bits,
            group_size,
            s_off,
            s_nb,
            b_off,
            b_nb,
            s_tag,
            bool(pin_meta),
            scales_path="" if s_path == w_path else s_path,
            biases_path="" if b_path == w_path else b_path,
            scales_stride_bytes=s_st,
            biases_stride_bytes=b_st,
            madvise_mode=adv,
            disable_readahead=True,
            nocache=bool(nc),
            small_mincore_limit=DEFAULT_SMALL_MINCORE_LIMIT,
            hot_cache_mb=int(hc_mb),
        )

    return _get_cached_table(key, _make)


def _resolve_raw_map_table(cls, ext: tuple, *, stat_cache: dict):
    """Build or fetch a single-map raw ``bits=0`` ``PleSsdTable``."""

    path, off, nb, stride, rows, cols, dt = ext
    tag = _raw_dtype_tag_for_np(dt)
    if tag is None:
        return None
    fp = _stat_key(path, stat_cache)
    if fp is None:
        return None
    nc = nocache_enabled()
    hc_mb = hot_cache_mb_default()
    key = ("raw", path, fp, off, nb, stride, rows, cols, tag, bool(nc), int(hc_mb))

    def _make():
        _name, adv = madvise_choice()
        return cls(
            path,
            off,
            nb,
            stride,
            rows,
            cols,
            0,
            1,
            0,
            0,
            0,
            0,
            tag,
            False,
            madvise_mode=adv,
            disable_readahead=True,
            nocache=bool(nc),
            small_mincore_limit=DEFAULT_SMALL_MINCORE_LIMIT,
            hot_cache_mb=int(hc_mb),
        )

    return _get_cached_table(key, _make)


def open_native_ple_table(
    path,
    entries: dict[str, tuple[dict, int]],
    *,
    bits: int,
    group_size: int = 32,
    pin_metadata: bool | None = None,
    madvise_value: int | None = None,
    scales_path=None,
    biases_path=None,
    coalesce_gap_bytes: int = 4096,
    max_coalesce_span_bytes: int = 262144,
    disable_readahead: bool = True,
    nocache: bool | None = None,
    small_mincore_limit: int = DEFAULT_SMALL_MINCORE_LIMIT,
    hot_cache_mb: int | None = None,
    pin_reason: str | None = None,
):
    """Open a native ``_engine.PleSsdTable`` from safetensors header ``entries``.

    Returns ``None`` when native SSD gather is disabled or unavailable (recording
    a decline counter + single loud warning when unavailable).
    """

    cls = get_native_ple_ssd_cls()
    if cls is None:
        return None
    w_info, w_start = entries["weight"]
    w_shape = tuple(int(x) for x in w_info["shape"])
    if len(w_shape) != 2:
        raise ValueError(f"weight tensor must be 2-D, got {w_shape}")
    num_rows, w_cols = w_shape
    w_dtype_tag = str(w_info["dtype"])
    w_off = int(w_start) + int(w_info["data_offsets"][0])
    w_nb = int(w_info["data_offsets"][1]) - int(w_info["data_offsets"][0])

    bits_i = int(bits)
    gs_i = int(group_size)
    adv = madvise_choice()[1] if madvise_value is None else int(madvise_value)
    active = active_ple_pin_decision()
    if pin_metadata is None:
        pin = pin_metadata_enabled()
        eff_reason = pin_reason or (
            active.reason if active is not None else "resolved_policy"
        )
    else:
        pin = bool(pin_metadata)
        if pin_reason is not None:
            eff_reason = pin_reason
        elif active is not None and bool(active.pin_metadata) == pin:
            eff_reason = active.reason
        else:
            eff_reason = "caller_override"
    nc = nocache_enabled() if nocache is None else bool(nocache)
    hc_mb = hot_cache_mb_default() if hot_cache_mb is None else int(hot_cache_mb)

    if bits_i == 0:
        native_dt = _SAFETENSORS_DTYPE_TO_NATIVE.get(w_dtype_tag)
        if native_dt is None:
            raise ValueError(f"Unsupported unquantized weight dtype: {w_dtype_tag!r}")
        itemsize = 4 if native_dt in ("u32", "f32") else (2 if native_dt in ("bf16", "f16", "u16") else 1)
        tbl = cls(
            str(path),
            w_off,
            w_nb,
            w_cols * itemsize,
            num_rows,
            w_cols,
            0,
            1,
            0,
            0,
            0,
            0,
            native_dt,
            False,
            madvise_mode=adv,
            coalesce_gap_bytes=int(coalesce_gap_bytes),
            max_coalesce_span_bytes=int(max_coalesce_span_bytes),
            disable_readahead=bool(disable_readahead),
            nocache=nc,
            small_mincore_limit=int(small_mincore_limit),
            hot_cache_mb=hc_mb,
        )
        log_ple_table_open(
            layout="planar",
            pin_metadata=False,
            reason=pin_reason or "no_quant_metadata",
            meta_bytes=0,
            pinned_bytes=0,
            path=path,
        )
        return tbl

    s_info, s_start = entries["scales"]
    b_info, b_start = entries["biases"]
    s_tag = _SAFETENSORS_DTYPE_TO_NATIVE.get(str(s_info["dtype"]))
    if s_tag not in ("bf16", "f16", "f32"):
        raise ValueError(f"Unsupported scales dtype: {s_info['dtype']!r}")
    if str(b_info["dtype"]) != str(s_info["dtype"]):
        raise ValueError(
            f"scales/biases dtype mismatch: {s_info['dtype']!r} vs {b_info['dtype']!r}"
        )
    dim = (w_cols * 32) // bits_i
    s_off = int(s_start) + int(s_info["data_offsets"][0])
    s_nb = int(s_info["data_offsets"][1]) - int(s_info["data_offsets"][0])
    b_off = int(b_start) + int(b_info["data_offsets"][0])
    b_nb = int(b_info["data_offsets"][1]) - int(b_info["data_offsets"][0])
    tbl = cls(
        str(path),
        w_off,
        w_nb,
        w_cols * 4,
        num_rows,
        dim,
        bits_i,
        gs_i,
        s_off,
        s_nb,
        b_off,
        b_nb,
        s_tag,
        pin,
        scales_path="" if scales_path is None else str(scales_path),
        biases_path="" if biases_path is None else str(biases_path),
        madvise_mode=adv,
        coalesce_gap_bytes=int(coalesce_gap_bytes),
        max_coalesce_span_bytes=int(max_coalesce_span_bytes),
        disable_readahead=bool(disable_readahead),
        nocache=nc,
        small_mincore_limit=int(small_mincore_limit),
        hot_cache_mb=hc_mb,
    )
    meta_bytes = max(0, int(s_nb) + int(b_nb))
    pinned_actual = int(getattr(tbl, "pinned_meta_bytes", meta_bytes if pin else 0))
    log_ple_table_open(
        layout="planar",
        pin_metadata=pin,
        reason=eff_reason,
        meta_bytes=meta_bytes,
        pinned_bytes=pinned_actual,
        path=path,
    )
    return tbl


def open_native_ple_table_from_safetensors(
    path,
    *,
    pin_metadata: bool | None = None,
    madvise_value: int | None = None,
    bits: int | None = None,
    group_size: int | None = None,
    prefix: str = "ngram.",
    disable_readahead: bool = True,
    nocache: bool | None = None,
    small_mincore_limit: int = DEFAULT_SMALL_MINCORE_LIMIT,
    hot_cache_mb: int | None = None,
    pin_reason: str | None = None,
):
    """Read only the 8-byte length prefix + JSON header and open ``PleSsdTable``."""

    p = Path(path)
    with p.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header prefix in {p}")
        hdr_len = int(struct.unpack("<Q", raw_len)[0])
        if hdr_len <= 0 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {p}")
        hdr_bytes = fh.read(hdr_len)
        if len(hdr_bytes) != hdr_len:
            raise ValueError(f"Truncated safetensors JSON header in {p}")
    hdr = json.loads(hdr_bytes.decode("utf-8"))
    data_start = 8 + hdr_len
    meta = hdr.get("__metadata__") or {}

    if "ngram.records" in hdr and meta.get("format") == "mtplx_ngram_rows_v1":
        cls = get_native_ple_ssd_cls()
        if cls is None:
            return None
        parts = json.loads(meta["parts"])
        rows, stride = (int(x) for x in hdr["ngram.records"]["shape"])
        offsets: dict[str, tuple[int, dict]] = {}
        cur = 0
        for name, info in parts:
            dt_tag = str(info["dtype"])
            itemsize = 4 if dt_tag in ("U32", "F32") else (2 if dt_tag in ("BF16", "F16", "U16") else 1)
            offsets[name] = (data_start + cur, info)
            cur += int(info["shape"][1]) * itemsize
        w_off, w_info = offsets["weight"]
        w_cols = int(w_info["shape"][1])
        has_sb = "scales" in offsets and "biases" in offsets
        eff_bits = int(meta.get("ngram_bits", 4 if has_sb else 0)) if bits is None else int(bits)
        eff_gs = int(meta.get("ngram_group_size", 32)) if group_size is None else int(group_size)
        adv = madvise_choice()[1] if madvise_value is None else int(madvise_value)
        active = active_ple_pin_decision()
        if pin_metadata is None:
            pin = pin_metadata_enabled()
            eff_reason = pin_reason or (
                active.reason if active is not None else "resolved_policy"
            )
        else:
            pin = bool(pin_metadata)
            if pin_reason is not None:
                eff_reason = pin_reason
            elif active is not None and bool(active.pin_metadata) == pin:
                eff_reason = active.reason
            else:
                eff_reason = "caller_override"
        nc = nocache_enabled() if nocache is None else bool(nocache)
        hc_mb = hot_cache_mb_default() if hot_cache_mb is None else int(hot_cache_mb)
        w_item = 4 if eff_bits > 0 else (4 if w_info["dtype"] in ("U32", "F32") else 2)
        w_nb = 0 if rows == 0 else (rows - 1) * stride + w_cols * w_item
        if not has_sb or eff_bits == 0:
            ndt = _SAFETENSORS_DTYPE_TO_NATIVE[str(w_info["dtype"])]
            tbl = cls(
                str(p), w_off, w_nb, stride, rows, w_cols, 0, 1,
                0, 0, 0, 0, ndt, False, madvise_mode=adv,
                disable_readahead=bool(disable_readahead),
                nocache=nc,
                small_mincore_limit=int(small_mincore_limit),
                hot_cache_mb=hc_mb,
            )
            log_ple_table_open(
                layout="interleaved",
                pin_metadata=False,
                reason=pin_reason or "no_quant_metadata",
                meta_bytes=0,
                pinned_bytes=0,
                path=p,
            )
            return tbl
        s_off, s_info = offsets["scales"]
        b_off, b_info = offsets["biases"]
        s_tag = _SAFETENSORS_DTYPE_TO_NATIVE[str(s_info["dtype"])]
        m_item = 4 if s_tag == "f32" else 2
        m_cols = int(s_info["shape"][1])
        m_nb = 0 if rows == 0 else (rows - 1) * stride + m_cols * m_item
        dim = (w_cols * 32) // eff_bits
        if group_size is None and "ngram_group_size" not in meta and m_cols > 0 and dim % m_cols == 0:
            eff_gs = dim // m_cols
        tbl = cls(
            str(p), w_off, w_nb, stride, rows, dim, eff_bits, eff_gs,
            s_off, m_nb, b_off, m_nb, s_tag, pin,
            scales_stride_bytes=stride, biases_stride_bytes=stride, madvise_mode=adv,
            disable_readahead=bool(disable_readahead),
            nocache=nc,
            small_mincore_limit=int(small_mincore_limit),
            hot_cache_mb=hc_mb,
        )
        meta_bytes = int(rows) * int(m_cols) * int(m_item) * 2
        pinned_actual = int(getattr(tbl, "pinned_meta_bytes", meta_bytes if pin else 0))
        log_ple_table_open(
            layout="interleaved",
            pin_metadata=pin,
            reason=eff_reason,
            meta_bytes=meta_bytes,
            pinned_bytes=pinned_actual,
            path=p,
        )
        return tbl

    entries: dict[str, tuple[dict, int]] = {}
    for name in ("weight", "scales", "biases"):
        key = prefix + name
        if key in hdr:
            entries[name] = (hdr[key], data_start)
    if "weight" not in entries:
        raise ValueError(f"Safetensors file {p} missing {prefix + 'weight'!r}")
    has_sb = "scales" in entries and "biases" in entries
    if bits is None:
        raw_bits = meta.get("ngram_bits")
        if raw_bits is not None:
            eff_bits = int(raw_bits)
        elif has_sb:
            raw_dim = meta.get("dim")
            w_cols = int(entries["weight"][0]["shape"][1])
            eff_bits = (w_cols * 32) // int(raw_dim) if raw_dim else 4
        else:
            eff_bits = 0
    else:
        eff_bits = int(bits)
    if group_size is None:
        raw_gs = meta.get("ngram_group_size")
        if raw_gs is not None:
            eff_gs = int(raw_gs)
        elif has_sb and eff_bits > 0:
            dim = (int(entries["weight"][0]["shape"][1]) * 32) // eff_bits
            eff_gs = dim // int(entries["scales"][0]["shape"][1])
        else:
            eff_gs = 32
    else:
        eff_gs = int(group_size)
    return open_native_ple_table(
        p,
        entries,
        bits=eff_bits,
        group_size=eff_gs,
        pin_metadata=pin_metadata,
        madvise_value=madvise_value,
        disable_readahead=disable_readahead,
        nocache=nocache,
        small_mincore_limit=small_mincore_limit,
        hot_cache_mb=hot_cache_mb,
        pin_reason=pin_reason,
    )


def _match_orig_dtype(arr, orig_dtype):
    import numpy as np

    tgt = np.dtype(orig_dtype)
    if arr.dtype == tgt:
        return arr
    return arr.view(tgt)


def gather_rows_native(
    memmaps: dict,
    flat_rows,
    names=None,
    *,
    pin_metadata: bool | None = None,
) -> dict:
    """Gather ``flat_rows`` via zero-GIL native ``PleSsdTable`` when file-backed.

    Falls back cleanly to NumPy fancy indexing with explicit decline telemetry
    if ``_engine.PleSsdTable`` is unavailable.
    """

    import numpy as np

    req_names = tuple(memmaps.keys()) if names is None else tuple(names)
    flat = np.ascontiguousarray(np.asarray(flat_rows, dtype=np.int64).reshape(-1))
    if not req_names:
        return {}
    if flat.size == 0:
        return {
            name: np.empty((0, int(memmaps[name].shape[1])), dtype=memmaps[name].dtype)
            for name in req_names
        }
    extents = {name: _memmap_file_extent(memmaps[name]) for name in req_names}
    if all(v is not None for v in extents.values()):
        cls = get_native_ple_ssd_cls()
        if cls is not None:
            pin = pin_metadata_enabled() if pin_metadata is None else bool(pin_metadata)
            stat_cache: dict[str, tuple] = {}
            try:
                if set(req_names) == {"weight", "scales", "biases"}:
                    tbl = _resolve_quant_triplet_table(
                        cls, extents, pin_meta=pin, stat_cache=stat_cache
                    )
                    if tbl is not None:
                        w_out, s_out, b_out = tbl.gather_u4_sync(flat)
                        raw_map = {"weight": w_out, "scales": s_out, "biases": b_out}
                        return {
                            name: _match_orig_dtype(raw_map[name], memmaps[name].dtype)
                            for name in req_names
                        }
                out = {}
                ok = True
                for name in req_names:
                    tbl = _resolve_raw_map_table(cls, extents[name], stat_cache=stat_cache)
                    if tbl is None:
                        ok = False
                        break
                    w_out, _s, _b = tbl.gather_u4_sync(flat)
                    out[name] = _match_orig_dtype(w_out, memmaps[name].dtype)
                if ok:
                    return out
            except IndexError:
                raise
            except Exception as exc:
                _record_native_decline("gather_error", repr(exc))
    uniq, inverse = np.unique(flat, return_inverse=True)
    return {
        name: np.ascontiguousarray(memmaps[name][uniq])[inverse]
        for name in req_names
    }


def gather_matrices(memmaps: dict, uniq, inverse, names) -> dict:
    """Gather deduplicated rows and scatter by ``inverse`` (Class A bit-exact).

    Routes file-backed ``np.memmap`` tables (both planar single/multi-file and
    interleaved record views) through zero-GIL ``mtplx._engine.PleSsdTable``
    with optional RAM-pinned scales/biases unless ``MTPLX_PLE_NATIVE_SSD=0``.
    In-memory arrays and explicit opt-outs run the equivalent NumPy expression.
    """

    import numpy as np

    req_names = tuple(names)
    if not req_names:
        return {}
    extents = {name: _memmap_file_extent(memmaps[name]) for name in req_names}
    if all(v is not None for v in extents.values()):
        cls = get_native_ple_ssd_cls()
        if cls is not None:
            pin = pin_metadata_enabled()
            stat_cache: dict[str, tuple] = {}
            try:
                if set(req_names) == {"weight", "scales", "biases"}:
                    tbl = _resolve_quant_triplet_table(
                        cls, extents, pin_meta=pin, stat_cache=stat_cache
                    )
                    if tbl is not None:
                        w_out, s_out, b_out = tbl.gather_indexed_sync(
                            uniq, inverse, True, True, True
                        )
                        raw_map = {"weight": w_out, "scales": s_out, "biases": b_out}
                        return {
                            name: _match_orig_dtype(raw_map[name], memmaps[name].dtype)
                            for name in req_names
                        }
                out = {}
                ok = True
                for name in req_names:
                    tbl = _resolve_raw_map_table(cls, extents[name], stat_cache=stat_cache)
                    if tbl is None:
                        ok = False
                        break
                    w_out, _s, _b = tbl.gather_indexed_sync(
                        uniq, inverse, True, False, False
                    )
                    out[name] = _match_orig_dtype(w_out, memmaps[name].dtype)
                if ok:
                    return out
            except IndexError:
                raise
            except Exception as exc:
                _record_native_decline("gather_error", repr(exc))

    return {
        name: np.ascontiguousarray(memmaps[name][uniq])[inverse]
        for name in req_names
    }


def touch_rows(memmaps, rows, *, block: int = 1 << 18) -> int:
    """Fault ``rows`` of every map into the page cache, ascending, in blocks.

    The madvise(WILLNEED) equivalent for a hash-scattered row set: WILLNEED
    over the whole mapping would be readahead on rows this prompt never
    touches, and per-row advice is the syscall count the pread loop already
    proved is the cost.  Reading the rows themselves in ASCENDING order is
    what the kernel can actually coalesce, and it leaves exactly the pages a
    later chunk's fancy index wants.

    Returns the number of rows touched.  Blocked so the temporary copy stays
    bounded (a 262k-token prompt hashes to 4.2M rows = ~420 MB if read whole).
    """

    import numpy as np

    ordered = np.asarray(rows, dtype=np.int64).reshape(-1)
    if ordered.size == 0:
        return 0
    ordered = np.sort(ordered)
    step = max(1, int(block))
    for memmap in memmaps:
        for start in range(0, ordered.size, step):
            chunk = ordered[start : start + step]
            # `.sum()` keeps the read from being optimised away and costs one
            # pass over bytes already in L2; the point is the fault, not the
            # value.
            int(np.asarray(memmap[chunk]).view(np.uint8).sum(dtype=np.int64))
    return int(ordered.size)


#: ``madvise`` advice: the pages will be needed soon (the same value on macOS
#: and Linux).
MADV_WILLNEED = 3


def advise_rows(memmaps, rows):
    """Ask the kernel to read ``rows`` of every map now, and do not wait.

    ``madvise(MADV_WILLNEED)`` over each run of pages the rows touch: the
    kernel issues the reads itself and the call returns at once.  No thread
    reads a row and no core spins on a ``pread`` loop, which is what the
    16-thread pool costs for the same pages (a 64K cold prompt on a table 57%
    in core: P-cores at 100% and 35 to 42 W of CPU for 7.6 s, while the GPU
    needs the same heat budget for the forward).  Rows are deduplicated by
    page and neighbouring pages are asked for as one run.

    Returns the number of runs asked for, or ``None`` where the maps cannot be
    advised (no libc, a map that is not a plain two-dimensional mapping, a
    refused call): the caller then reads the rows through the pread pool, as
    before.  Nothing is produced here, so no gathered byte can differ.
    """

    import numpy as np

    libc = _Libc.get()
    if libc is None:
        return None
    ordered = np.unique(np.asarray(rows, dtype=np.int64).reshape(-1))
    if ordered.size == 0:
        return 0
    asked = 0
    try:
        for memmap in memmaps:
            if getattr(memmap, "ndim", 0) != 2 or not memmap.flags.c_contiguous:
                return None
            stride = int(memmap.strides[0])
            first_byte = int(memmap.ctypes.data) + ordered * stride
            pages = np.unique(
                np.concatenate(
                    (first_byte // PAGE_SIZE, (first_byte + (stride - 1)) // PAGE_SIZE)
                )
            )
            cut = np.flatnonzero(np.diff(pages) > 1) + 1
            starts = pages[np.concatenate(([0], cut))].tolist()
            ends = pages[np.concatenate((cut - 1, [pages.size - 1]))].tolist()
            for start, end in zip(starts, ends):
                if (
                    libc.lib.madvise(
                        ctypes.c_void_p(start * PAGE_SIZE),
                        (end - start + 1) * PAGE_SIZE,
                        MADV_WILLNEED,
                    )
                    != 0
                ):
                    return None
                asked += 1
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return asked


# ---------------------------------------------------------------------------
# Mapping advice, and the load-time sequential prewarm
# ---------------------------------------------------------------------------

MADVISE_ENV = "MTPLX_QWEN4_NGRAM_MADVISE"

#: How the prefill lookahead worker brings in the cold rows of the chunks
#: after the first.  ``advise`` (the default) asks the kernel for their pages
#: (``advise_rows``) and gathers at once: the gather waits only for pages still
#: on their way, on the worker thread, with the GIL released.  ``pool`` reads
#: every row first on the sidecar's sixteen pread threads, as before
#: 2026-11-12: one Python loop and one syscall per row per map, which on a cold
#: 131K prompt kept the server at 21 to 62 s of CPU and 8 to 22 million
#: syscalls (outputs/metal-overnight-20261109/n4/PREFILL-ENERGY.md).  The first
#: chunk keeps the pool either way: it runs at request arrival, ahead of every
#: forward, where the pool's faster read is the time to first token.
PREFILL_WARM_ENV = "MTPLX_NGRAM_PREFILL_WARM"
_PREFILL_WARM_CHOICES = ("advise", "pool")


def prefill_warm_choice() -> str:
    """``advise`` or ``pool`` (:data:`PREFILL_WARM_ENV`); read once, when the
    sidecar is built, so a bad value stops the load instead of a request."""

    raw = (os.environ.get(PREFILL_WARM_ENV) or "").strip().lower()
    if not raw:
        return "advise"
    if raw not in _PREFILL_WARM_CHOICES:
        raise ValueError(
            f"{PREFILL_WARM_ENV} must be one of {list(_PREFILL_WARM_CHOICES)}, "
            f"got {raw!r}"
        )
    return raw


#: The official knob.  The n-gram pre-read is not an experiment any more: it
#: is on by default and it is what `mtplx serve --ngram-prewarm /
#: --no-ngram-prewarm` sets, so it lives in the MTPLX_* namespace with the
#: other runtime keys (mtplx/profiles.py MODEL_RUNTIME_ENV_OVERRIDE_KEYS)
#: rather than in the PR #391 benchmark namespace.
PREWARM_ENV = "MTPLX_NGRAM_PREWARM"

#: Deprecated alias, honoured with a one-line warning so branches and scripts
#: that already set it keep working.
PREWARM_AT_LOAD_ENV = "MTPLX_QWEN4_NGRAM_PREWARM_AT_LOAD"

#: 64 MiB, the same unit the PR #391 driver's ``--prewarm-ngram-table`` uses, so
#: the two receipts' GiB/s are directly comparable.
PREWARM_CHUNK_BYTES = 64 * 1024 * 1024

MADV_NORMAL = 0
MADV_RANDOM = 1
MADV_SEQUENTIAL = 2

_ADVICE = {
    "normal": MADV_NORMAL,
    "random": MADV_RANDOM,
    "sequential": MADV_SEQUENTIAL,
}


_MADVISE_FULL_RESIDENCY_MIN_RAM_BYTES = 64 * 1024**3


def _can_hold_full_table_in_ubc(
    *,
    total_ram_bytes: int | None = None,
    table_bytes: int | None = None,
) -> bool:
    """True only when unified RAM can hold full PLE table residency in UBC.

    On <= 64 GiB Macs (24/32/36/48/64 GB) or when the table cannot fit inside
    available unified buffer cache, ``MADV_NORMAL`` triggers XNU sequential
    readahead around hash-scattered misses and thrashes UBC; keep
    ``MADV_RANDOM`` there.
    """

    ram = total_ram_bytes
    if ram is None:
        try:
            from mtplx.memory_plan import detect_total_ram_bytes

            ram = detect_total_ram_bytes()
        except Exception:
            ram = None
    if ram is None or int(ram) <= _MADVISE_FULL_RESIDENCY_MIN_RAM_BYTES:
        return False
    eff_ram = int(ram)
    from mtplx.memory_plan import parse_memory_limit_bytes

    cap = parse_memory_limit_bytes(os.environ.get("MTPLX_MEMORY_LIMIT_BYTES"))
    if cap is not None:
        eff_ram = min(eff_ram, cap)
        if eff_ram <= _MADVISE_FULL_RESIDENCY_MIN_RAM_BYTES:
            return False
    if table_bytes is not None and int(table_bytes) > 0:
        if int(table_bytes) > eff_ram // 2:
            return False
        free_b, _src = free_memory_bytes()
        if free_b is not None and int(table_bytes) > int(free_b):
            return False
    return True


def madvise_choice(
    *,
    total_ram_bytes: int | None = None,
    table_bytes: int | None = None,
) -> tuple[str, int]:
    """Which ``madvise`` advice the n-gram maps should carry, and why.

    The shipped advice is ``MADV_RANDOM``, on the argument that the rows are
    hash-scattered so readahead around a fault is wasted IO.  That argument is
    about MAPPING FAULTS only -- ``pread(2)`` does not consult it at all, so it
    never governed the pread pool the comment credits it to -- and under
    MTPLX_QWEN4_PLE_FIRST_GATHER_EARLY the mapping faults are exactly the two
    cases readahead helps: the ascending-order pre-touch of the whole prompt's
    rows, and the vectorised gather's residual faults on a partly-cold table.
    So the flag flips it to the kernel default ONLY when system RAM can hold
    full-table UBC residency (> 64 GiB and table fits in UBC); on <= 64 GiB
    Macs it keeps ``MADV_RANDOM`` to prevent XNU sequential readahead from
    thrashing UBC.

    ``MTPLX_QWEN4_NGRAM_MADVISE=random|normal|sequential`` overrides either
    way, so the choice is A/B-able without a code change.  It is applied once,
    at construction, and recorded on the sidecar.
    """

    raw = (os.environ.get(MADVISE_ENV) or "").strip().lower()
    if raw:
        if raw not in _ADVICE:
            raise ValueError(
                f"{MADVISE_ENV} must be one of {sorted(_ADVICE)}, got {raw!r}"
            )
        return raw, _ADVICE[raw]
    if enabled() and _can_hold_full_table_in_ubc(
        total_ram_bytes=total_ram_bytes,
        table_bytes=table_bytes,
    ):
        name = "normal"
    else:
        name = "random"
    return name, _ADVICE[name]


def _parse_bool_env(key: str):
    """``True``/``False`` for a set key, ``None`` for an unset one; else raise."""

    raw = os.environ.get(key)
    if raw is None:
        return None
    text = raw.strip().lower()
    if text == "":
        return None
    if text in _FALSE:
        return False
    if text in _TRUE:
        return True
    accepted = sorted((_TRUE | _FALSE) - {""})
    raise ValueError(f"{key} must be one of {accepted}, got {raw!r}")


_DEPRECATION_WARNED = False


def prewarm_source() -> tuple[bool, str]:
    """``(enabled, source)`` for the n-gram pre-read, and what decided it.

    Precedence: :data:`PREWARM_ENV` (which is what the CLI stamps, so
    ``--ngram-prewarm`` wins over a shell-set value), then the deprecated
    PR #391 alias, then the default.

    Default ON, in ``auto`` mode.  The as-found page-cache state is what
    production actually serves at, and a benchmark harness reads the table
    itself (the PR #391 driver's ``--prewarm-ngram-table``) so its receipts
    never showed the difference -- while the daemon, which had no equivalent,
    did: the w22 window measured a 1.9 s vs 4.4 s first prefill chunk,
    perfectly concordant with the prewarm read's own throughput, and cold
    sidecar rows cost 56 vs 68.8 tok/s on decode.
    """

    mode, source = prewarm_mode_setting()
    return mode != "off", source


def _warn_deprecated_alias() -> None:
    global _DEPRECATION_WARNED

    if _DEPRECATION_WARNED:
        return
    _DEPRECATION_WARNED = True
    try:
        print(
            f"[mtplx] {PREWARM_AT_LOAD_ENV} is deprecated; "
            f"use {PREWARM_ENV} (or mtplx serve --ngram-prewarm off)",
            flush=True,
        )
    except (OSError, ValueError):
        pass


def prewarm_at_load_enabled() -> bool:
    """Whether to read the n-gram table sequentially at model load."""

    return prewarm_source()[0]


def mode_text(mode) -> str:
    """The canonical spelling of a parsed mode, for stamping into the env."""

    if isinstance(mode, tuple) and mode and mode[0] == "bytes":
        return f"{int(mode[1]) / 1024**3:.6g}gib"
    return str(mode)


def apply_prewarm_choice(cli_value) -> str:
    """Stamp an explicit CLI choice into :data:`PREWARM_ENV`; return the source.

    ``None`` means the flag was not given, so the environment (or the
    default) decides.  Stamping is what makes "CLI wins over env" true for
    the whole process, including the model load that happens later and any
    subprocess.  Booleans are accepted for the older ``--no-ngram-prewarm``
    spelling and mean ``all`` / ``off``.
    """

    if cli_value is None:
        return prewarm_mode_setting()[1]
    if isinstance(cli_value, bool):
        cli_value = "all" if cli_value else "off"
    mode = parse_prewarm_mode(cli_value, key="--ngram-prewarm")
    if mode is None:
        return prewarm_mode_setting()[1]
    os.environ[PREWARM_ENV] = mode_text(mode)
    return "cli"


def prewarm_file(path, *, chunk_bytes: int = PREWARM_CHUNK_BYTES) -> dict:
    """Read a whole file sequentially into the page cache; return the receipt.

    Sequential ``read(2)`` into ONE reusable buffer: the unified buffer cache
    is shared between the vnode's read path and every mapping of it, so pages
    landed this way are the pages ``mincore`` then reports resident through
    the memmaps -- which is what makes the vectorised gather engage at all.
    """

    import time

    size = os.path.getsize(path)
    buffer = memoryview(bytearray(int(chunk_bytes)))
    started = time.perf_counter()
    total = 0
    with open(path, "rb", buffering=0) as handle:
        while True:
            read = handle.readinto(buffer)
            if not read:
                break
            total += read
    elapsed = time.perf_counter() - started
    return {
        "path": str(path),
        "bytes": int(total),
        "file_bytes": int(size),
        "complete": bool(total == size),
        "seconds": float(elapsed),
        "chunk_bytes": int(chunk_bytes),
        "gib_per_s": (total / 1024**3) / elapsed if elapsed > 0 else None,
        "skipped_reason": None,
    }


def prewarm_skipped(reason: str) -> dict:
    """The same receipt shape for a prewarm that did not run.

    One shape either way: a reader that has to tell ``None`` (the field was
    never written) from "it ran and read nothing" is a reader that will get it
    wrong.
    """

    return {
        "path": None,
        "bytes": 0,
        "file_bytes": None,
        "complete": False,
        "seconds": 0.0,
        "chunk_bytes": None,
        "gib_per_s": None,
        "skipped_reason": str(reason),
    }


#: The last n-gram pre-read this process performed, published by
#: ``_SidecarGather.__init__`` and read by ``/health``.  A module-level fact
#: rather than a walk from the server down to the sidecar: the server would
#: have to know the model's internal shape to find it, and that walk is
#: exactly what made the PLE lookahead inert on 2026-09-01.
_LAST_PREWARM: dict = {}


def record_prewarm(receipt: dict, *, enabled: bool, source: str) -> dict:
    """Publish one pre-read receipt for ``/health`` and return it."""

    published = dict(receipt)
    published["enabled"] = bool(enabled)
    published["source"] = str(source)
    _LAST_PREWARM.clear()
    _LAST_PREWARM.update(published)
    return published


def last_prewarm() -> dict:
    """The published pre-read receipt, or an unknown-shaped one before load."""

    if _LAST_PREWARM:
        return dict(_LAST_PREWARM)
    enabled, source = prewarm_source()
    unknown = prewarm_skipped("no_model_loaded")
    unknown["enabled"] = bool(enabled)
    unknown["source"] = str(source)
    return unknown


# ---------------------------------------------------------------------------
# How much of the table to pre-read, and in what order
# ---------------------------------------------------------------------------

ORDER_ENV = "MTPLX_NGRAM_PREWARM_ORDER"

#: The name a model directory may carry next to ``ngram-table.safetensors``.
HOTNESS_FILENAME = "ngram-hotness.npy"

#: Headroom left untouched by an ``auto`` budget.  The pre-read competes with
#: the KV cache, the session bank and macOS itself for the same unified pool,
#: and being wrong here is a swap storm rather than a slow first token, so the
#: margin is a documented constant instead of a fraction: 6 GiB is roughly the
#: working set macOS keeps for the window server and the compositor plus one
#: 4 GiB MLX allocator cache round.
AUTO_MARGIN_BYTES = 6 * 1024**3

#: Modes with no numeric argument.
PREWARM_MODES = ("auto", "all", "off")

_LEGACY_TRUE = frozenset({"true", "yes", "on"})
_LEGACY_FALSE = frozenset({"false", "no", "none", "off"})
_GIB_SUFFIXES = ("gib", "gb", "g")


def parse_prewarm_mode(text, *, key: str = "MTPLX_NGRAM_PREWARM"):
    """``"auto" | "all" | "off" | ("bytes", n)`` from one setting's value.

    Grammar: ``auto`` (default), ``all``, ``off``, or a byte budget written
    as a plain number of GiB (``12``) or with a unit (``12GiB``, ``12G``).
    ``true``/``yes``/``on`` mean ``all`` and ``false``/``no``/``none`` mean
    ``off``, because that is what the boolean spelling used to mean; ``0``
    means ``off`` for the same reason a zero budget does.

    A bare ``1`` is ONE GiB, not "on".  The number grammar has to be
    consistent to be usable at all, and the setting is new enough
    (unreleased) that no one can be relying on the boolean reading of it --
    the deprecated PR #391 alias, which only ever had a boolean reading, is
    parsed separately by :func:`_parse_bool_env`.
    """

    raw = "" if text is None else str(text).strip().lower()
    if raw == "":
        return None
    if raw in PREWARM_MODES:
        return raw
    if raw in _LEGACY_TRUE:
        return "all"
    if raw in _LEGACY_FALSE:
        return "off"
    number = raw
    for suffix in _GIB_SUFFIXES:
        if number.endswith(suffix):
            number = number[: -len(suffix)].strip()
            break
    try:
        gib = float(number)
    except ValueError:
        raise ValueError(
            f"{key} must be one of {list(PREWARM_MODES)}, or a budget in GiB "
            f'(for example "12" or "12GiB"), got {text!r}'
        ) from None
    if gib < 0:
        raise ValueError(f"{key} budget must not be negative, got {text!r}")
    if gib == 0:
        return "off"
    return ("bytes", int(gib * 1024**3))


def free_memory_bytes() -> tuple[int, str]:
    """Reclaimable RAM right now, and how it was measured.

    ``vm_stat`` free + inactive + purgeable, per the plan's own definition.
    Two caveats, stated rather than hidden: Darwin counts purgeable pages
    inside active/inactive as well, so the sum is slightly optimistic, and
    ``speculative`` (file-cache readahead) is deliberately excluded even
    though it is reclaimable -- it is largely the very page cache a pre-read
    would be competing with.  :data:`AUTO_MARGIN_BYTES` absorbs both.
    """

    import re
    import subprocess

    try:
        out = subprocess.run(
            ["/usr/bin/vm_stat"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except Exception as error:
        return 0, f"unavailable: {error!r}"
    header = re.search(r"page size of (\d+) bytes", out)
    page = int(header.group(1)) if header else PAGE_SIZE
    counts = {}
    for line in out.splitlines():
        match = re.match(r'^"?Pages ([a-z ]+?)"?:\s+(\d+)\.', line.strip())
        if match:
            counts[match.group(1).strip()] = int(match.group(2))
    wanted = ("free", "inactive", "purgeable")
    if not all(name in counts for name in wanted):
        return 0, f"unavailable: vm_stat missing {sorted(set(wanted) - set(counts))}"
    total = sum(counts[name] for name in wanted) * page
    return int(total), "vm_stat(free+inactive+purgeable)"


def resolve_budget(
    mode,
    *,
    table_bytes: int,
    free_bytes: int,
    reserved_bytes: int,
    margin_bytes: int = AUTO_MARGIN_BYTES,
    cap_bytes: int | None = None,
) -> dict:
    """Bytes of the table to pre-read, with every input that decided it."""

    table_bytes = max(0, int(table_bytes))
    decision = {
        "mode": mode if isinstance(mode, str) else "bytes",
        "table_bytes": table_bytes,
        "free_bytes": int(free_bytes),
        "reserved_bytes": int(reserved_bytes),
        "margin_bytes": int(margin_bytes),
        "requested_bytes": None,
        "cap_bytes": None if (cap_bytes is None or int(cap_bytes) < 0) else int(cap_bytes),
    }
    if mode == "off":
        decision["budget_bytes"] = 0
        return decision
    if mode == "all":
        decision["budget_bytes"] = table_bytes
        return decision
    if isinstance(mode, tuple) and mode and mode[0] == "bytes":
        decision["requested_bytes"] = int(mode[1])
        decision["budget_bytes"] = min(table_bytes, int(mode[1]))
        return decision
    if mode != "auto":
        raise ValueError(f"unknown prewarm mode {mode!r}")
    headroom = int(free_bytes) - int(reserved_bytes) - int(margin_bytes)
    decision["headroom_bytes"] = headroom
    budget = max(0, min(table_bytes, headroom))
    if decision["cap_bytes"] is not None:
        budget = min(budget, int(decision["cap_bytes"]))
    decision["budget_bytes"] = budget
    return decision


def load_hotness_order(path):
    """Row ids in descending gather frequency, or None.

    The file is a plain ``.npy`` of int64 row ids, most-gathered first --
    built by ``tests/ngram_row_hotness.py``.  Unreadable or
    wrong-shaped files are ignored (the prefix order still warms something);
    they are never a reason a model fails to load.
    """

    import numpy as np

    if path is None:
        return None
    try:
        rows = np.load(str(path), allow_pickle=False)
    except Exception:
        return None
    rows = np.asarray(rows).reshape(-1)
    if rows.size == 0 or not np.issubdtype(rows.dtype, np.integer):
        return None
    return rows.astype(np.int64, copy=False)


def hotness_path_for(table_path, override=None):
    """Where the hotness file for this table lives, or None."""

    from pathlib import Path

    if override:
        candidate = Path(str(override))
        return candidate if candidate.exists() else None
    candidate = Path(str(table_path)).parent / HOTNESS_FILENAME
    return candidate if candidate.exists() else None


def _page_runs(offsets, lengths, *, page: int = PAGE_SIZE):
    """Coalesce byte ranges into sorted, page-aligned (offset, length) runs."""

    import numpy as np

    starts = (np.asarray(offsets, dtype=np.int64) // page) * page
    ends = -(-(np.asarray(offsets, dtype=np.int64) + np.asarray(lengths, dtype=np.int64)) // page) * page
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    runs = []
    run_start, run_end = int(starts[0]), int(ends[0])
    for start, end in zip(starts[1:].tolist(), ends[1:].tolist()):
        if start <= run_end:
            run_end = max(run_end, end)
        else:
            runs.append((run_start, run_end - run_start))
            run_start, run_end = start, end
    runs.append((run_start, run_end - run_start))
    return runs


def plan_hot_runs(rows, row_meta, budget_bytes: int, *, page: int = PAGE_SIZE):
    """Page-aligned read runs for the hottest ``rows`` that fit ``budget_bytes``.

    Returns ``(runs, rows_taken)``.

    At a given budget both orders warm the SAME number of pages -- a 16 KiB
    page holds ~200 of the table's ~100 byte rows, and the rows are
    hash-scattered, so a hot row costs a whole page either way.  What the
    hotness order changes is WHICH pages: the ones the model will actually
    gather, instead of whichever ones happen to sit at the front of the file.
    The price is random reads instead of sequential ones, so the caller logs
    the run count and the achieved GiB/s rather than assuming.

    The row count that fills the budget is SEARCHED, not estimated: coalescing
    makes the bytes-per-row wildly non-linear (adjacent hot rows share a page,
    scattered ones do not), and a single estimate left 97% of the budget
    unspent in the first cut of this function.
    """

    import numpy as np

    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    row_meta = tuple(row_meta)
    if rows.size == 0 or budget_bytes <= 0 or not row_meta:
        return [], 0

    def _cost(take: int):
        head = rows[:take]
        offsets = np.concatenate(
            [base + head * row_bytes for base, row_bytes in row_meta]
        )
        lengths = np.concatenate(
            [
                np.full(head.size, row_bytes, dtype=np.int64)
                for _, row_bytes in row_meta
            ]
        )
        runs = _page_runs(offsets, lengths, page=page)
        return runs, sum(length for _, length in runs)

    # One row must fit, or there is nothing to plan.
    runs, total = _cost(1)
    if total > budget_bytes:
        return [], 0
    # Double until it does not fit (or the rows run out), then bisect.
    low, best = 1, (runs, 1)
    high = None
    take = 2
    while take <= rows.size:
        runs, total = _cost(take)
        if total > budget_bytes:
            high = take
            break
        low, best = take, (runs, take)
        take *= 2
    if high is None:
        return best[0], best[1]
    while high - low > 1:
        mid = (low + high) // 2
        runs, total = _cost(mid)
        if total > budget_bytes:
            high = mid
        else:
            low, best = mid, (runs, mid)
    return best[0], best[1]


def plan_small_maps_first(
    map_extents,
    budget_bytes: int,
    *,
    page: int = PAGE_SIZE,
    chunk_bytes: int = PREWARM_CHUNK_BYTES,
):
    """Read runs that fill whole maps in ascending size order.

    Returns ``(runs, maps_complete)``.

    Row ids are hash-uniform, so a gather of never-seen rows costs one cold
    page per row in every map that is not resident.  A byte of budget spent
    on a map of ``size`` bytes therefore avoids ``1 / size`` cold reads per
    row, which makes the smallest map the best purchase and the file prefix
    nearly the worst one: the shipped table is laid out weight (23.8 GiB),
    scales (3.0 GiB), biases (3.0 GiB), so a 6.5 GiB prefix covers 27% of the
    weights and nothing else (2.73 cold reads per new row), while the same
    budget covers scales and biases completely (0.98 cold reads per new row).

    Runs are cut at ``chunk_bytes`` so the pread pool can take them side by
    side; the last map the budget reaches gets a prefix of what is left.
    """

    extents = sorted(
        ((int(offset), int(nbytes)) for offset, nbytes in map_extents if int(nbytes) > 0),
        key=lambda extent: (extent[1], extent[0]),
    )
    remaining = int(budget_bytes)
    runs: list[tuple[int, int]] = []
    complete = 0
    for offset, nbytes in extents:
        if remaining < page:
            break
        start = (offset // page) * page
        end = -(-(offset + nbytes) // page) * page
        take = min(end - start, (remaining // page) * page)
        if take <= 0:
            break
        if take >= end - start:
            complete += 1
        cursor = start
        while cursor < start + take:
            length = min(int(chunk_bytes), start + take - cursor)
            runs.append((cursor, length))
            cursor += length
        remaining -= take
    return runs, complete


def read_runs(fd: int, runs, *, submit=None) -> int:
    """Fault ``runs`` into the page cache with ``pread``; return bytes read."""

    total = 0
    chunk = 8 * 1024 * 1024

    def _read(run):
        offset, length = run
        read = 0
        while read < length:
            block = os.pread(fd, min(chunk, length - read), offset + read)
            if not block:
                break
            read += len(block)
        return read

    if submit is None:
        for run in runs:
            total += _read(run)
        return total
    futures = [submit(_read, run) for run in runs]
    for future in futures:
        total += int(future.result() or 0)
    return total


def prewarm_prefix(path, budget_bytes: int, *, chunk_bytes: int = PREWARM_CHUNK_BYTES) -> int:
    """Sequentially read the first ``budget_bytes`` of ``path``; return bytes."""

    if budget_bytes <= 0:
        return 0
    buffer = memoryview(bytearray(int(chunk_bytes)))
    total = 0
    with open(path, "rb", buffering=0) as handle:
        while total < budget_bytes:
            want = min(int(chunk_bytes), int(budget_bytes) - total)
            read = handle.readinto(buffer[:want])
            if not read:
                break
            total += read
    return total


#: KV/session reservation the server publishes before the model load, so the
#: ``auto`` budget can subtract memory that is spoken for but not yet
#: allocated.  Module-level for the same reason `last_prewarm` is: the sidecar
#: is five getattrs below the server and must not have to walk back up.
_RESERVATION: dict = {"bytes": 0, "source": "unset"}


def estimate_engine_growth_bytes(model_dir) -> tuple[int, str]:
    """Bytes the engine may still take after the weights: its budget minus the weights on disk.

    The pre-read fills the page cache, and the kernel evicts that cache as the
    engine grows toward its budget on a long prompt.  A pre-read larger than
    what survives that growth is wasted at best; at 206k on a 128 GB Mac it
    left the kernel with no free pages (2026-09-03 crash receipt).  So the
    reservation the pre-read subtracts is the engine's whole remaining growth,
    not the KV estimate alone: budget (the allocator cap when one is set,
    otherwise the machine's engine envelope) minus the weights the pack loads
    (every safetensors file except the streamed n-gram table).

    Returns ``(0, reason)`` when an input is unknown; the caller then keeps the
    KV estimate.
    """

    from pathlib import Path

    try:
        from mtplx.memory_plan import (
            NGRAM_TABLE_FILENAME,
            detect_total_ram_bytes,
            parse_memory_limit_bytes,
            usable_engine_bytes,
        )

        total = detect_total_ram_bytes()
        if not total:
            return 0, "ram_unknown"
        budget = int(usable_engine_bytes(int(total)))
        cap = parse_memory_limit_bytes(os.environ.get("MTPLX_MEMORY_LIMIT_BYTES"))
        if cap is not None:
            budget = cap
        weights = 0
        for f in Path(model_dir).glob("*.safetensors"):
            if f.name == NGRAM_TABLE_FILENAME:
                continue
            weights += f.stat().st_size
        if weights <= 0:
            return 0, "weights_unknown"
        growth = max(0, budget - weights)
        return growth, f"engine_growth(budget={budget // 1024**3}GiB,weights={weights // 1024**3}GiB)"
    except Exception as error:
        return 0, f"unavailable: {error!r}"


def set_prewarm_reservation(reserved_bytes: int, source: str) -> None:
    _RESERVATION["bytes"] = max(0, int(reserved_bytes))
    _RESERVATION["source"] = str(source)


def prewarm_reservation() -> tuple[int, str]:
    return int(_RESERVATION["bytes"]), str(_RESERVATION["source"])


def prewarm_mode_setting() -> tuple[object, str]:
    """``(mode, source)`` for the pre-read, honouring the whole precedence.

    :data:`PREWARM_ENV` (which the CLI stamps) then the deprecated boolean
    alias then the default ``auto``.
    """

    mode = parse_prewarm_mode(os.environ.get(PREWARM_ENV), key=PREWARM_ENV)
    if mode is not None:
        return mode, "env"
    legacy = _parse_bool_env(PREWARM_AT_LOAD_ENV)
    if legacy is not None:
        _warn_deprecated_alias()
        return ("all" if legacy else "off"), "deprecated_env"
    return "auto", "default"


def run_prewarm(
    *,
    table_path,
    row_meta=(),
    fd=None,
    submit=None,
    order_override=None,
    map_extents=(),
    prewarm_cap_bytes: int | None = None,
) -> dict:
    """Pre-read as much of the n-gram table as the budget allows.

    Returns the full receipt; never raises.  The order is the hotness file
    when one exists (rows the model actually gathers, read as coalesced
    page-aligned runs).  Without one, a caller that names the byte extents
    of the table's maps gets the smallest maps first
    (:func:`plan_small_maps_first`), and anyone else gets the file prefix --
    at the same budget all three warm the same number of pages, so the only
    question is which ones.

    When ``prewarm_cap_bytes`` is supplied (a non-negative byte cap, including
    ``0``), auto-mode prewarm tightens BOTH the live headroom reserve to
    :data:`PLE_PREWARM_TIGHTENED_MARGIN_BYTES` (16 GiB) and the byte cap to
    ``prewarm_cap_bytes``; ``None`` leaves prewarm unbounded unless an active
    :class:`PlePinDecision` tightens it.
    """

    import time

    mode, source = prewarm_mode_setting()
    try:
        table_bytes = os.path.getsize(table_path)
    except OSError as error:
        receipt = prewarm_skipped(repr(error))
        receipt.update({"mode": "unknown", "source": source})
        return receipt
    free_bytes, free_source = free_memory_bytes()
    reserved_bytes, reserved_source = prewarm_reservation()
    explicit_cap = (
        None
        if (prewarm_cap_bytes is None or int(prewarm_cap_bytes) < 0)
        else int(prewarm_cap_bytes)
    )
    active_policy = active_ple_pin_decision()
    if explicit_cap is not None:
        tightened = True
        eff_cap: int | None = explicit_cap
    elif active_policy is not None and active_policy.prewarm_tightened:
        tightened = True
        eff_cap = active_policy.prewarm_cap_bytes
    else:
        tightened = False
        eff_cap = None
    eff_margin = (
        PLE_PREWARM_TIGHTENED_MARGIN_BYTES if tightened else AUTO_MARGIN_BYTES
    )
    plan = resolve_budget(
        mode,
        table_bytes=table_bytes,
        free_bytes=free_bytes,
        reserved_bytes=reserved_bytes,
        margin_bytes=eff_margin,
        cap_bytes=eff_cap,
    )
    plan.update(
        {
            "source": source,
            "free_source": free_source,
            "reserved_source": reserved_source,
            "path": str(table_path),
            "file_bytes": table_bytes,
            "prewarm_tightened": bool(tightened),
        }
    )
    budget = int(plan["budget_bytes"])
    if budget <= 0:
        reason = "disabled" if mode == "off" else "no_headroom"
        receipt = prewarm_skipped(reason)
        receipt.update(plan)
        receipt["order"] = "none"
        receipt["warmed_bytes"] = 0
        receipt["bytes"] = 0
        receipt["runs"] = 0
        return receipt

    if order_override is None:
        order_override = os.environ.get(ORDER_ENV) or None
    hotness = load_hotness_order(hotness_path_for(table_path, order_override))
    started = time.perf_counter()
    order = "prefix"
    runs = 0
    try:
        # A budget that covers the table has nothing to prioritise, and the
        # sequential read is strictly faster than the same pages fetched at
        # random, so full coverage always takes the prefix path.
        if budget >= table_bytes:
            hotness = None
        if hotness is not None and fd is not None and row_meta:
            plan_runs, rows_taken = plan_hot_runs(hotness, row_meta, budget)
            if plan_runs:
                order = "hotness"
                runs = len(plan_runs)
                warmed = read_runs(fd, plan_runs, submit=submit)
                plan["hot_rows"] = int(rows_taken)
            else:
                warmed = prewarm_prefix(table_path, budget)
        elif budget < table_bytes and fd is not None and len(tuple(map_extents)) > 1:
            plan_runs, maps_complete = plan_small_maps_first(map_extents, budget)
            order = "small_maps_first"
            runs = len(plan_runs)
            warmed = read_runs(fd, plan_runs, submit=submit)
            plan["maps_complete"] = int(maps_complete)
        else:
            warmed = prewarm_prefix(table_path, budget)
    except OSError as error:
        receipt = prewarm_skipped(repr(error))
        receipt.update(plan)
        receipt["order"] = order
        receipt["warmed_bytes"] = 0
        receipt["bytes"] = 0
        receipt["runs"] = runs
        return receipt
    elapsed = time.perf_counter() - started

    receipt = dict(plan)
    receipt.update(
        {
            "bytes": int(warmed),
            "warmed_bytes": int(warmed),
            "complete": bool(warmed >= table_bytes),
            "seconds": float(elapsed),
            "chunk_bytes": PREWARM_CHUNK_BYTES,
            "gib_per_s": (warmed / 1024**3) / elapsed if elapsed > 0 else None,
            "skipped_reason": None,
            "order": order,
            "runs": runs,
        }
    )
    return receipt


def format_prewarm_plan(receipt: dict) -> str:
    """The decision line: every input that chose the budget."""

    gib = 1024**3

    def _g(key):
        value = receipt.get(key)
        return "?" if value is None else f"{value / gib:.1f}"

    return (
        "[mtplx] n-gram table pre-read plan: "
        f"mode={receipt.get('mode')} source={receipt.get('source')} "
        f"table={_g('table_bytes')} GiB free={_g('free_bytes')} GiB "
        f"reserved={_g('reserved_bytes')} GiB margin={_g('margin_bytes')} GiB "
        f"budget={_g('budget_bytes')} GiB order={receipt.get('order', 'none')}"
    )


def format_prewarm_result(receipt: dict) -> str:
    """The result line, in the shape the startup log has always had."""

    if receipt.get("skipped_reason"):
        return (
            "[mtplx] n-gram table pre-read skipped: "
            f"{receipt['skipped_reason']}"
        )
    rate = receipt.get("gib_per_s")
    return (
        "[mtplx] n-gram table pre-read "
        f"{receipt.get('warmed_bytes', 0) / 1024**3:.1f} GiB in "
        f"{receipt.get('seconds', 0.0):.1f} s "
        f"({'?' if rate is None else f'{rate:.1f}'} GiB/s)"
    )


def estimate_kv_reservation_bytes(model_dir, context_tokens: int) -> tuple[int, str]:
    """KV+aux bytes the server will reserve for ``context_tokens``, from disk.

    The server's own ``MemoryPlan`` is the authority, but it is built ~350
    lines AFTER the model load -- and the pre-read happens INSIDE that load,
    so the number cannot be read from it.  What CAN be read before the load is
    every input the plan derives it from: `mtplx.memory_plan` is runtime-free
    and computes bytes/token straight out of ``config.json``.  So this is the
    same arithmetic on the same inputs, not a second policy:

        (dense KV bytes/token * quant factor + QSA aux bytes/token) * tokens

    Returns ``(0, reason)`` whenever any input is unknown; the caller then
    leans on :data:`AUTO_MARGIN_BYTES` instead of inventing a number.
    """

    import json
    from pathlib import Path

    tokens = int(context_tokens or 0)
    if tokens <= 0:
        return 0, "no_context_window"
    try:
        from mtplx.memory_plan import (
            KV_QUANT_BYTE_FACTOR,
            dense_kv_bytes_per_token_from_config,
            qsa_aux_bytes_per_token_from_config,
        )

        config = json.loads((Path(model_dir) / "config.json").read_text("utf-8"))
    except Exception as error:
        return 0, f"unavailable: {error!r}"
    per_token = dense_kv_bytes_per_token_from_config(config)
    if not per_token:
        return 0, "config_uninformative"
    try:
        from mtplx.kv_quant import paged_kv_quant_mode_from_env

        quant = paged_kv_quant_mode_from_env()
    except Exception:
        quant = (os.environ.get("MTPLX_PAGED_KV_QUANT") or "off").strip().lower()
    factor = KV_QUANT_BYTE_FACTOR.get(quant, 1.0)
    aux = qsa_aux_bytes_per_token_from_config(config) or 0
    total = int(tokens * (per_token * factor + aux))
    return total, f"config(kv={quant},tokens={tokens})"


# ---------------------------------------------------------------------------
# V3 Segmented, maxBufferLength-safe, file-revision-checked PLE storage &
# per-table memory budget leases
# ---------------------------------------------------------------------------

#: Default ceiling per mapped segment (2 GiB). Automatically clamped against
#: Metal ``maxBufferLength`` when available so flagship 45B-row / 512-shard
#: tables never create a single buffer exceeding hardware/driver limits.
DEFAULT_MAX_SEGMENT_BYTES = 2 * 1024**3

#: Maximum safetensors JSON header size hashed for revision fingerprints.
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024

#: Head/tail sample windows for non-safetensors raw files.
_RAW_HEAD_DIGEST_BYTES = 64 * 1024
_RAW_TAIL_DIGEST_BYTES = 4 * 1024

_DTYPE_TAG_TO_NP = {
    "U32": "uint32",
    "BF16": "uint16",
    "F16": "uint16",
    "F32": "float32",
    "U16": "uint16",
    "U8": "uint8",
    "I32": "int32",
}


class PLEFileRevisionError(RuntimeError):
    """Raised when an on-disk PLE table/shard changes beneath a live mapping."""


class PLEBudgetExhaustedError(RuntimeError):
    """Raised when a PLE table's minimum required lease cannot be satisfied."""


@dataclass(frozen=True)
class PLEFileRevision:
    """Immutable on-disk fingerprint of a PLE sidecar or shard file.

    Captures stat metadata (``size_bytes``, ``mtime_ns``, ``inode``) plus a
    SHA-256 ``header_digest`` over the safetensors length prefix + JSON header
    (or head/tail sample for raw interleaved files).
    """

    path: str
    size_bytes: int
    mtime_ns: int
    inode: int
    header_digest: str
    format_kind: str = "safetensors"

    def to_dict(self) -> dict:
        return {
            "path": self.path,
            "size_bytes": int(self.size_bytes),
            "mtime_ns": int(self.mtime_ns),
            "inode": int(self.inode),
            "header_digest": self.header_digest,
            "format_kind": self.format_kind,
        }


def compute_file_revision(path) -> PLEFileRevision:
    """Compute ``(size_bytes, mtime_ns, inode, header_digest)`` for ``path``."""

    resolved = str(Path(path).resolve())
    st = os.stat(resolved)
    size_bytes = int(st.st_size)
    mtime_ns = int(st.st_mtime_ns)
    inode = int(st.st_ino)
    hasher = hashlib.sha256()
    format_kind = "raw"

    with open(resolved, "rb") as fh:
        prefix = fh.read(8)
        is_safetensors = False
        header_len = 0
        if len(prefix) == 8:
            header_len = int(struct.unpack("<Q", prefix)[0])
            if 0 < header_len <= min(_MAX_SAFETENSORS_HEADER_BYTES, max(0, size_bytes - 8)):
                first_byte = fh.read(1)
                if first_byte == b"{":
                    is_safetensors = True
                    format_kind = "safetensors"
                    hasher.update(prefix)
                    hasher.update(first_byte)
                    remaining = header_len - 1
                    while remaining > 0:
                        chunk = fh.read(min(65536, remaining))
                        if not chunk:
                            break
                        hasher.update(chunk)
                        remaining -= len(chunk)
        if not is_safetensors:
            fh.seek(0)
            head = fh.read(min(size_bytes, _RAW_HEAD_DIGEST_BYTES))
            hasher.update(head)
            if size_bytes > _RAW_HEAD_DIGEST_BYTES:
                tail_pos = max(0, size_bytes - _RAW_TAIL_DIGEST_BYTES)
                fh.seek(tail_pos)
                hasher.update(fh.read(_RAW_TAIL_DIGEST_BYTES))

    return PLEFileRevision(
        path=resolved,
        size_bytes=size_bytes,
        mtime_ns=mtime_ns,
        inode=inode,
        header_digest=hasher.hexdigest(),
        format_kind=format_kind,
    )


def verify_file_revision(
    expected: PLEFileRevision,
    *,
    check_header_digest: bool = False,
) -> tuple[bool, str]:
    """Check whether ``expected.path`` still matches its mapped revision.

    Fast path checks ``stat(2)`` (size + mtime_ns + inode). When
    ``check_header_digest=True``, also re-hashes the file header to detect
    in-place header mutations with preserved timestamps/sizes.
    """

    try:
        st = os.stat(expected.path)
    except OSError as exc:
        return False, f"file_unavailable({expected.path}: {exc})"

    if int(st.st_size) != int(expected.size_bytes):
        return (
            False,
            f"size_mismatch({expected.path}: expected={expected.size_bytes}, actual={st.st_size})",
        )
    if int(st.st_mtime_ns) != int(expected.mtime_ns):
        return (
            False,
            f"mtime_mismatch({expected.path}: expected={expected.mtime_ns}, actual={st.st_mtime_ns})",
        )
    if int(st.st_ino) != int(expected.inode):
        return (
            False,
            f"inode_mismatch({expected.path}: expected={expected.inode}, actual={st.st_ino})",
        )
    if check_header_digest:
        current = compute_file_revision(expected.path)
        if current.header_digest != expected.header_digest:
            return (
                False,
                f"header_digest_mismatch({expected.path}: "
                f"expected={expected.header_digest[:16]}, actual={current.header_digest[:16]})",
            )
    return True, "ok"


def assert_file_revision(
    expected: PLEFileRevision,
    *,
    check_header_digest: bool = False,
) -> None:
    """Verify ``expected`` or raise :class:`PLEFileRevisionError`."""

    ok, reason = verify_file_revision(expected, check_header_digest=check_header_digest)
    if not ok:
        raise PLEFileRevisionError(
            f"PLE backing file changed beneath live mapping: {reason}"
        )


def detect_max_buffer_length(fallback_bytes: int = DEFAULT_MAX_SEGMENT_BYTES) -> int:
    """Query Metal ``max_buffer_length`` if MLX is already loaded, without importing MLX."""

    mlx_mod = sys.modules.get("mlx.core")
    if mlx_mod is not None:
        info = None
        for getter in (
            getattr(mlx_mod, "device_info", None),
            getattr(getattr(mlx_mod, "metal", None), "device_info", None),
        ):
            if callable(getter):
                try:
                    info = getter()
                    break
                except Exception:
                    info = None
        if isinstance(info, dict):
            raw = info.get("max_buffer_length")
            if isinstance(raw, int) and raw > 0:
                return int(raw)
    return int(fallback_bytes)


class PLEBudgetLease:
    """Active per-table RAM budget lease held by one PLE table."""

    def __init__(
        self,
        manager: "PLEBudgetManager",
        table_key: tuple[int, str],
        *,
        requested_bytes: int,
        granted_bytes: int,
        generation: int,
    ) -> None:
        self._manager = manager
        self.table_key = (int(table_key[0]), str(table_key[1]))
        self.requested_bytes = max(0, int(requested_bytes))
        self.granted_bytes = max(0, int(granted_bytes))
        self.generation = int(generation)
        self._active = True

    @property
    def layer_idx(self) -> int:
        return self.table_key[0]

    @property
    def table_name(self) -> str:
        return self.table_key[1]

    @property
    def active(self) -> bool:
        return self._active

    def release(self) -> int:
        """Release this lease back to its :class:`PLEBudgetManager`."""

        if not self._active:
            return 0
        self._active = False
        return self._manager.release(self)

    def resize(self, new_requested_bytes: int, *, min_bytes: int = 0) -> "PLEBudgetLease":
        """Atomically re-acquire this table's lease with a new byte target."""

        return self._manager.acquire(
            self.table_key,
            int(new_requested_bytes),
            min_bytes=int(min_bytes),
        )

    def __enter__(self) -> "PLEBudgetLease":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()

    def to_dict(self) -> dict:
        return {
            "layer_idx": self.layer_idx,
            "table_name": self.table_name,
            "requested_bytes": self.requested_bytes,
            "granted_bytes": self.granted_bytes,
            "active": self._active,
            "generation": self.generation,
        }


class PLEBudgetManager:
    """Thread-safe per-table RAM budget coordinator for multi-PLE isolation.

    Enforces ``sum(active_lease.granted_bytes) <= total_budget_bytes`` across
    all PLE layers ``(layer_idx, table_name)`` so multi-PLE models and reloads
    can never double-spend RAM or starve KV / OS headroom.
    """

    def __init__(self, total_budget_bytes: int) -> None:
        self._lock = threading.Lock()
        self._total_budget_bytes = max(0, int(total_budget_bytes))
        self._leases: dict[tuple[int, str], PLEBudgetLease] = {}
        self._generation = 0

    @property
    def total_budget_bytes(self) -> int:
        with self._lock:
            return self._total_budget_bytes

    def set_total_budget_bytes(self, total_budget_bytes: int) -> None:
        with self._lock:
            self._total_budget_bytes = max(0, int(total_budget_bytes))

    @property
    def leased_bytes(self) -> int:
        with self._lock:
            return sum(l.granted_bytes for l in self._leases.values() if l.active)

    @property
    def available_bytes(self) -> int:
        with self._lock:
            used = sum(l.granted_bytes for l in self._leases.values() if l.active)
            return max(0, self._total_budget_bytes - used)

    def acquire(
        self,
        table_key: tuple[int, str],
        requested_bytes: int,
        *,
        min_bytes: int = 0,
    ) -> PLEBudgetLease:
        """Acquire or replace a per-table memory budget lease."""

        norm_key = (int(table_key[0]), str(table_key[1]))
        req = max(0, int(requested_bytes))
        floor = max(0, int(min_bytes))
        if floor > req:
            raise ValueError(f"min_bytes ({floor}) exceeds requested_bytes ({req})")

        with self._lock:
            existing = self._leases.get(norm_key)
            used_other = sum(
                lease.granted_bytes
                for k, lease in self._leases.items()
                if k != norm_key and lease.active
            )
            avail = max(0, self._total_budget_bytes - used_other)
            if avail < floor:
                raise PLEBudgetExhaustedError(
                    f"PLE budget exhausted for {norm_key}: need min {floor} B, "
                    f"available {avail} B (total={self._total_budget_bytes} B)"
                )
            granted = min(req, avail)
            if existing is not None:
                existing._active = False
            self._generation += 1
            lease = PLEBudgetLease(
                self,
                norm_key,
                requested_bytes=req,
                granted_bytes=granted,
                generation=self._generation,
            )
            self._leases[norm_key] = lease
            return lease

    def release(self, lease: PLEBudgetLease) -> int:
        """Release ``lease`` if it is still the active lease for its table key."""

        with self._lock:
            current = self._leases.get(lease.table_key)
            if current is lease:
                del self._leases[lease.table_key]
                freed = lease.granted_bytes
                lease._active = False
                return freed
            lease._active = False
            return 0

    def rebalance_fair(
        self, requests: dict[tuple[int, str], int]
    ) -> dict[tuple[int, str], PLEBudgetLease]:
        """Water-filling fair budget allocation across multiple PLE tables."""

        norm_reqs = {
            (int(k[0]), str(k[1])): max(0, int(v)) for k, v in requests.items()
        }
        with self._lock:
            # Preserve existing lease objects so owning tables' lease handles stay live
            # and release cleanly on close().
            preserved: dict[tuple[int, str], PLEBudgetLease] = {}
            for k in norm_reqs:
                old = self._leases.pop(k, None)
                if old is not None:
                    preserved[k] = old
            used_other = sum(
                l.granted_bytes for l in self._leases.values() if l.active
            )
            remaining = max(0, self._total_budget_bytes - used_other)
            grants: dict[tuple[int, str], int] = {k: 0 for k in norm_reqs}
            pending = sorted(norm_reqs.keys())
            while pending and remaining > 0:
                share = remaining // len(pending)
                if share == 0:
                    # Distribute remaining single bytes deterministically in key order.
                    for k in pending:
                        if remaining <= 0:
                            break
                        if grants[k] < norm_reqs[k]:
                            grants[k] += 1
                            remaining -= 1
                    break
                next_pending = []
                for k in pending:
                    want = norm_reqs[k] - grants[k]
                    take = min(want, share)
                    grants[k] += take
                    remaining -= take
                    if grants[k] < norm_reqs[k]:
                        next_pending.append(k)
                pending = next_pending

            out: dict[tuple[int, str], PLEBudgetLease] = {}
            for k in sorted(norm_reqs.keys()):
                self._generation += 1
                lease = preserved.get(k)
                if lease is not None:
                    lease.requested_bytes = norm_reqs[k]
                    lease.granted_bytes = grants[k]
                    lease.generation = self._generation
                    lease._active = True
                else:
                    lease = PLEBudgetLease(
                        self,
                        k,
                        requested_bytes=norm_reqs[k],
                        granted_bytes=grants[k],
                        generation=self._generation,
                    )
                self._leases[k] = lease
                out[k] = lease
            return out

    def snapshot(self) -> dict:
        with self._lock:
            active = {
                f"layer_{k[0]}:{k[1]}": l.to_dict()
                for k, l in sorted(self._leases.items())
                if l.active
            }
            leased = sum(l["granted_bytes"] for l in active.values())
            return {
                "total_budget_bytes": self._total_budget_bytes,
                "leased_bytes": leased,
                "available_bytes": max(0, self._total_budget_bytes - leased),
                "active_tables": len(active),
                "leases": active,
            }


_DEFAULT_PLE_BUDGET_LOCK = threading.Lock()
_DEFAULT_PLE_BUDGET_MANAGER: PLEBudgetManager | None = None


def default_ple_budget_manager() -> PLEBudgetManager:
    """Process-wide PLE memory budget manager (lazy, never imports MLX)."""

    global _DEFAULT_PLE_BUDGET_MANAGER
    with _DEFAULT_PLE_BUDGET_LOCK:
        if _DEFAULT_PLE_BUDGET_MANAGER is None:
            override = (os.environ.get("MTPLX_PLE_BUDGET_BYTES") or "").strip()
            if override.isdigit():
                budget = int(override)
            else:
                free_b, _ = free_memory_bytes()
                reserved_b, _ = prewarm_reservation()
                budget = max(0, free_b - reserved_b - AUTO_MARGIN_BYTES)
            _DEFAULT_PLE_BUDGET_MANAGER = PLEBudgetManager(budget)
        return _DEFAULT_PLE_BUDGET_MANAGER


class PLESegment:
    """One ``maxBufferLength``-safe contiguous row slice of a PLE backing file.

    Isolated by ``(layer_idx, shard_idx, map_name, segment_idx)`` and guarded
    by an immutable :class:`PLEFileRevision` fingerprint.
    """

    def __init__(
        self,
        *,
        layer_idx: int,
        shard_idx: int,
        segment_idx: int,
        map_name: str,
        path: str,
        row_start: int,
        row_end: int,
        byte_offset: int,
        byte_length: int,
        cols: int,
        dtype_tag: str,
        revision: PLEFileRevision,
        madvise_value: int | None = None,
    ) -> None:
        import numpy as np

        self.layer_idx = int(layer_idx)
        self.shard_idx = int(shard_idx)
        self.segment_idx = int(segment_idx)
        self.map_name = str(map_name)
        self.path = str(path)
        self.row_start = int(row_start)
        self.row_end = int(row_end)
        self.num_rows = self.row_end - self.row_start
        self.byte_offset = int(byte_offset)
        self.byte_length = int(byte_length)
        self.cols = int(cols)
        self.dtype_tag = str(dtype_tag)
        self.np_dtype = np.dtype(_DTYPE_TAG_TO_NP[self.dtype_tag])
        self.row_bytes = int(self.cols) * int(self.np_dtype.itemsize)
        self.revision = revision
        self._madvise_value = madvise_value
        self._memmap = None
        self._fd: int | None = None
        self._native_table = None

    @property
    def isolation_key(self) -> tuple[int, int, str, int]:
        return (self.layer_idx, self.shard_idx, self.map_name, self.segment_idx)

    def native_table(self):
        """Lazily open a segment-scoped raw ``PleSsdTable`` (or ``None``)."""

        if self._native_table is not None and not self._native_table.closed:
            return self._native_table
        cls = get_native_ple_ssd_cls()
        if cls is None:
            return None
        tag = _SAFETENSORS_DTYPE_TO_NATIVE.get(self.dtype_tag)
        if tag is None:
            tag = _raw_dtype_tag_for_np(self.np_dtype)
        if tag is None:
            return None
        adv = MADV_RANDOM if self._madvise_value is None else int(self._madvise_value)
        try:
            self._native_table = cls(
                self.path,
                self.byte_offset,
                self.byte_length,
                self.row_bytes,
                self.num_rows,
                self.cols,
                0,
                1,
                0,
                0,
                0,
                0,
                tag,
                False,
                madvise_mode=adv,
            )
        except Exception as exc:
            _record_native_decline("segment_open_failed", repr(exc))
            self._native_table = None
        return self._native_table

    def memmap(self):
        """Lazily open the read-only NumPy memmap for this segment only."""

        if self._memmap is None:
            import numpy as np

            mm = np.memmap(
                self.path,
                mode="r",
                dtype=self.np_dtype,
                offset=self.byte_offset,
                shape=(self.num_rows, self.cols),
            )
            if self._madvise_value is not None:
                try:
                    mm._mmap.madvise(self._madvise_value)
                except (AttributeError, OSError, ValueError):
                    pass
            self._memmap = mm
        return self._memmap

    def fd(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        return self._fd

    def read_rows_pread(self, local_rows) -> "object":
        """Read ``local_rows`` directly via ``os.pread`` (cold-table SSD path)."""

        import numpy as np

        arr = np.empty((len(local_rows), self.cols), dtype=self.np_dtype)
        fd = self.fd()
        rb = self.row_bytes
        base = self.byte_offset
        for i, r in enumerate(local_rows):
            raw = os.pread(fd, rb, base + int(r) * rb)
            if len(raw) != rb:
                raise PLEFileRevisionError(
                    f"Short pread on {self.path} segment {self.isolation_key}: "
                    f"expected {rb} B, got {len(raw)} B"
                )
            arr[i] = np.frombuffer(raw, dtype=self.np_dtype)
        return arr

    def close(self) -> None:
        if self._native_table is not None:
            try:
                self._native_table.close()
            except Exception:
                pass
            self._native_table = None
        if self._memmap is not None:
            try:
                handle = getattr(self._memmap, "_mmap", None)
                if handle is not None:
                    handle.close()
            except Exception:
                pass
            self._memmap = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


class SegmentedPLETable:
    """Segmented, ``maxBufferLength``-safe, file-revision-checked PLE storage.

    Preserves the low-RAM SSD row-gather path cleanly for 45B-row / 512-shard
    flagship tables while enforcing:
      1. Every segment satisfies ``segment.byte_length <= max_segment_bytes``
         (clamped by Metal ``maxBufferLength``).
      2. Every backing file is fingerprinted by ``(size, mtime_ns, inode,
         header_digest)`` and verified against silent replacement/corruption.
      3. Strict ``(layer_idx, shard_idx)`` isolation across multi-PLE layers.
      4. Optional per-table :class:`PLEBudgetLease` tracking so multi-PLE tables
         share the system RAM budget without oversubscription.
    """

    def __init__(
        self,
        *,
        layer_idx: int,
        table_name: str,
        segments_by_map: dict[str, list[PLESegment]],
        revisions: dict[str, PLEFileRevision],
        max_segment_bytes: int,
        lease: PLEBudgetLease | None = None,
    ) -> None:
        import numpy as np

        self.layer_idx = int(layer_idx)
        self.table_name = str(table_name)
        self.table_key = (self.layer_idx, self.table_name)
        self.segments_by_map = {
            name: sorted(segs, key=lambda s: s.row_start)
            for name, segs in segments_by_map.items()
        }
        self.revisions = dict(revisions)
        self.max_segment_bytes = int(max_segment_bytes)
        self.lease = lease

        # Validate contiguous, non-overlapping row ranges and consistent total_rows across maps.
        self._row_ends: dict[str, np.ndarray] = {}
        totals = set()
        shard_pairs: set[tuple[int, int]] = set()
        for name, segs in self.segments_by_map.items():
            if not segs:
                raise ValueError(f"PLE map {name!r} has zero segments")
            cursor = 0
            ends = []
            for seg in segs:
                if seg.layer_idx != self.layer_idx:
                    raise ValueError(
                        f"Cross-layer segment isolation violation: segment layer {seg.layer_idx} "
                        f"!= table layer {self.layer_idx}"
                    )
                if seg.row_start != cursor:
                    raise ValueError(
                        f"Non-contiguous PLE segment for map {name!r}: expected row_start={cursor}, "
                        f"got {seg.row_start}"
                    )
                if seg.byte_length > self.max_segment_bytes and seg.num_rows > 1:
                    raise ValueError(
                        f"PLE segment {seg.isolation_key} exceeds max_segment_bytes "
                        f"({seg.byte_length} > {self.max_segment_bytes})"
                    )
                cursor = seg.row_end
                ends.append(seg.row_end)
                shard_pairs.add((seg.layer_idx, seg.shard_idx))
            self._row_ends[name] = np.asarray(ends, dtype=np.int64)
            totals.add(cursor)
        if len(totals) != 1:
            raise ValueError(f"Mismatched total row counts across PLE maps: {totals}")
        self.total_rows = int(next(iter(totals)))
        self.shard_keys = tuple(sorted(shard_pairs))

        # Explicit route & audit counters.
        self.revision_checks = 0
        self.revision_failures = 0
        self.segment_gathers = 0
        self.native_gathers = 0
        self.vectorized_gathers = 0
        self.advised_gathers = 0
        self.pread_gathers = 0

    @staticmethod
    def _effective_segment_cap(
        max_segment_bytes: int | None,
        max_buffer_length: int | None,
    ) -> int:
        hw_cap = (
            int(max_buffer_length)
            if max_buffer_length is not None
            else detect_max_buffer_length(DEFAULT_MAX_SEGMENT_BYTES)
        )
        req_cap = (
            DEFAULT_MAX_SEGMENT_BYTES
            if max_segment_bytes is None
            else int(max_segment_bytes)
        )
        cap = min(max(1, req_cap), max(1, hw_cap))
        return cap

    @classmethod
    def from_safetensors(
        cls,
        path,
        entries: dict[str, tuple[dict, int]],
        *,
        layer_idx: int = 0,
        shard_idx: int = 0,
        table_name: str = "ngram",
        max_segment_bytes: int | None = None,
        max_buffer_length: int | None = None,
        madvise_value: int | None = None,
        budget_manager: PLEBudgetManager | None = None,
        requested_lease_bytes: int = 0,
        min_lease_bytes: int = 0,
    ) -> "SegmentedPLETable":
        """Build a segmented table from one safetensors file's header entries."""

        shard_spec = {
            "shard_idx": int(shard_idx),
            "path": path,
            "entries": entries,
        }
        return cls.from_shards(
            [shard_spec],
            layer_idx=layer_idx,
            table_name=table_name,
            max_segment_bytes=max_segment_bytes,
            max_buffer_length=max_buffer_length,
            madvise_value=madvise_value,
            budget_manager=budget_manager,
            requested_lease_bytes=requested_lease_bytes,
            min_lease_bytes=min_lease_bytes,
        )

    @classmethod
    def from_shards(
        cls,
        shard_specs: list[dict],
        *,
        layer_idx: int = 0,
        table_name: str = "ngram",
        max_segment_bytes: int | None = None,
        max_buffer_length: int | None = None,
        madvise_value: int | None = None,
        budget_manager: PLEBudgetManager | None = None,
        requested_lease_bytes: int = 0,
        min_lease_bytes: int = 0,
    ) -> "SegmentedPLETable":
        """Build a segmented table over 1..512+ shards with strict ``(layer_idx, shard_idx)`` isolation."""

        import numpy as np

        if not shard_specs:
            raise ValueError("shard_specs must be non-empty")
        cap = cls._effective_segment_cap(max_segment_bytes, max_buffer_length)
        ordered_specs = sorted(shard_specs, key=lambda s: int(s["shard_idx"]))
        seen_shards: set[int] = set()
        revisions: dict[str, PLEFileRevision] = {}
        segments_by_map: dict[str, list[PLESegment]] = {}
        row_cursors: dict[str, int] = {}

        for spec in ordered_specs:
            s_idx = int(spec["shard_idx"])
            if s_idx in seen_shards:
                raise ValueError(
                    f"Duplicate PLE shard_idx={s_idx} for layer_idx={layer_idx}"
                )
            seen_shards.add(s_idx)
            resolved_path = str(Path(spec["path"]).resolve())
            if resolved_path not in revisions:
                revisions[resolved_path] = compute_file_revision(resolved_path)
            rev = revisions[resolved_path]

            entries = spec["entries"]
            for name, (info, data_start) in entries.items():
                dtype_tag = str(info["dtype"])
                shape = tuple(int(x) for x in info["shape"])
                if len(shape) != 2:
                    raise ValueError(
                        f"PLE map {name!r} in shard {s_idx} must be 2D, got {shape}"
                    )
                shard_rows, cols = shape
                itemsize = int(np.dtype(_DTYPE_TAG_TO_NP[dtype_tag]).itemsize)
                row_bytes = cols * itemsize
                base_off = int(data_start) + int(info["data_offsets"][0])

                rows_per_seg = max(1, cap // max(1, row_bytes))
                global_cursor = row_cursors.get(name, 0)
                seg_list = segments_by_map.setdefault(name, [])

                local_row = 0
                seg_local_idx = 0
                while local_row < shard_rows:
                    take = min(rows_per_seg, shard_rows - local_row)
                    seg_off = base_off + local_row * row_bytes
                    seg_len = take * row_bytes
                    seg_list.append(
                        PLESegment(
                            layer_idx=layer_idx,
                            shard_idx=s_idx,
                            segment_idx=seg_local_idx,
                            map_name=name,
                            path=resolved_path,
                            row_start=global_cursor,
                            row_end=global_cursor + take,
                            byte_offset=seg_off,
                            byte_length=seg_len,
                            cols=cols,
                            dtype_tag=dtype_tag,
                            revision=rev,
                            madvise_value=madvise_value,
                        )
                    )
                    global_cursor += take
                    local_row += take
                    seg_local_idx += 1
                row_cursors[name] = global_cursor

        lease = None
        if budget_manager is not None and requested_lease_bytes > 0:
            lease = budget_manager.acquire(
                (int(layer_idx), str(table_name)),
                int(requested_lease_bytes),
                min_bytes=int(min_lease_bytes),
            )

        return cls(
            layer_idx=layer_idx,
            table_name=table_name,
            segments_by_map=segments_by_map,
            revisions=revisions,
            max_segment_bytes=cap,
            lease=lease,
        )

    def verify_revisions(self, *, check_header_digest: bool = False) -> None:
        """Verify every backing shard's file revision; fail loudly on drift."""

        self.revision_checks += 1
        for rev in self.revisions.values():
            ok, reason = verify_file_revision(
                rev, check_header_digest=check_header_digest
            )
            if not ok:
                self.revision_failures += 1
                raise PLEFileRevisionError(
                    f"PLE table layer={self.layer_idx} ({self.table_name}) stale mapping: {reason}"
                )

    def segment_count(self, map_name: str | None = None) -> int:
        if map_name is not None:
            return len(self.segments_by_map[map_name])
        return sum(len(segs) for segs in self.segments_by_map.values())

    def max_segment_bytes_actual(self) -> int:
        return max(
            (seg.byte_length for segs in self.segments_by_map.values() for seg in segs),
            default=0,
        )

    def gather_rows(
        self,
        flat_rows,
        names=None,
        *,
        verify_revision: bool = True,
        check_header_digest: bool = False,
        warm_mode: str = "advise",
    ) -> dict:
        """Low-RAM SSD row gather across segmented, revision-checked shards."""

        import numpy as np

        if verify_revision:
            self.verify_revisions(check_header_digest=check_header_digest)

        map_names = tuple(self.segments_by_map.keys()) if names is None else tuple(names)
        flat = np.asarray(flat_rows, dtype=np.int64).reshape(-1)
        if flat.size == 0:
            return {
                name: np.empty(
                    (0, self.segments_by_map[name][0].cols),
                    dtype=self.segments_by_map[name][0].np_dtype,
                )
                for name in map_names
            }
        if int(flat.min()) < 0 or int(flat.max()) >= self.total_rows:
            raise IndexError(
                f"PLE row index out of bounds [0, {self.total_rows}): "
                f"min={int(flat.min())}, max={int(flat.max())}"
            )

        uniq, inverse = np.unique(flat, return_inverse=True)
        out: dict[str, np.ndarray] = {}
        for name in map_names:
            segs = self.segments_by_map[name]
            ends = self._row_ends[name]
            seg_ids = np.searchsorted(ends, uniq, side="right")
            result_uniq = np.empty((uniq.size, segs[0].cols), dtype=segs[0].np_dtype)

            for seg_idx in np.unique(seg_ids).tolist():
                seg = segs[int(seg_idx)]
                mask = seg_ids == seg_idx
                local_rows = uniq[mask] - seg.row_start
                self.segment_gathers += 1

                native_tbl = seg.native_table() if native_ssd_enabled() else None
                if native_tbl is not None:
                    before_cold = int(native_tbl.stats()["cold_pread_rows"])
                    try:
                        gathered, _s, _b = native_tbl.gather_u4_sync(local_rows)
                    except IndexError:
                        raise
                    except Exception as exc:
                        raise PLEFileRevisionError(
                            f"Native pread failure on {seg.path} segment {seg.isolation_key}: {exc}"
                        ) from exc
                    after_cold = int(native_tbl.stats()["cold_pread_rows"])
                    self.native_gathers += 1
                    if after_cold > before_cold:
                        self.pread_gathers += 1
                    else:
                        self.vectorized_gathers += 1
                    result_uniq[mask] = _match_orig_dtype(gathered, seg.np_dtype)
                    continue

                if warm_mode == "pread":
                    self.pread_gathers += 1
                    result_uniq[mask] = seg.read_rows_pread(local_rows)
                    continue

                mm = seg.memmap()
                path, _frac = warm_decision([mm], local_rows)
                if path == "vectorized":
                    self.vectorized_gathers += 1
                    result_uniq[mask] = np.ascontiguousarray(mm[local_rows])
                elif warm_mode == "advise" and advise_rows([mm], local_rows) is not None:
                    self.advised_gathers += 1
                    result_uniq[mask] = np.ascontiguousarray(mm[local_rows])
                else:
                    self.pread_gathers += 1
                    result_uniq[mask] = seg.read_rows_pread(local_rows)

            out[name] = result_uniq[inverse]
        return out

    def receipt(self) -> dict:
        return {
            "layer_idx": self.layer_idx,
            "table_name": self.table_name,
            "total_rows": self.total_rows,
            "shards": len(self.shard_keys),
            "segments": {k: len(v) for k, v in self.segments_by_map.items()},
            "max_segment_bytes_cap": self.max_segment_bytes,
            "max_segment_bytes_actual": self.max_segment_bytes_actual(),
            "revision_checks": self.revision_checks,
            "revision_failures": self.revision_failures,
            "segment_gathers": self.segment_gathers,
            "native_gathers": self.native_gathers,
            "vectorized_gathers": self.vectorized_gathers,
            "advised_gathers": self.advised_gathers,
            "pread_gathers": self.pread_gathers,
            "lease": None if self.lease is None else self.lease.to_dict(),
        }

    def close(self) -> None:
        for segs in self.segments_by_map.values():
            for seg in segs:
                seg.close()
        if self.lease is not None:
            self.lease.release()

    def __enter__(self) -> "SegmentedPLETable":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
