# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fast decode/verify PLE n-gram gather, dequantize, and post-gather fusion.

Why stock ``ple_embedding(x4, cache[1], NGRAM_IDX)`` burns ~0.81 ms for 64 rows
-------------------------------------------------------------------------------
For ``S=4`` tokens and ``16`` n-gram heads (``64`` rows, ~5 KiB packed q4/g32):

1. Unstaged ``NGramEmbedding._graph_path`` builds ~35 tiny MLX GPU ops just to
   hash 4 token IDs, and ``_SidecarGather.__call__`` then calls ``np.asarray``
   on the GPU tensor — forcing a mid-forward GPU synchronization (~0.20 ms).
2. ``SegmentedPLETable.gather_rows`` runs ``os.stat`` revision checks,
   ``np.unique``, ``np.searchsorted``, and per-row ctypes ``mincore(2)`` probes
   across every map (~192 syscalls = ~0.37 ms).
3. Planar ``_SidecarGather._rows_matrices`` runs ``np.unique``, per-row Python
   ``OrderedDict`` LRU lookups and ``move_to_end``, per-row tuple allocations,
   and three ``np.stack(...)`` + ``[inverse]`` copy chains (~0.25–0.45 ms).
4. ``gather_np`` builds three separate ``mx.array`` objects plus ``.view`` ops
   and launches ``mx.dequantize`` (adding ~0.16 ms standalone command-buffer
   round-trip latency when evaluated on its own).

What this module provides (Class-A bit-exact gather & dequantize)
-----------------------------------------------------------------
* :func:`fast_ngram_rows_np`: zero-allocation small-batch n-gram row hashing on
  CPU, bit-identical to ``_ngram_rows_np`` and ``NGramEmbedding._graph_path``.
* :class:`FlatPLEHotCache`: optional flat contiguous-array direct-mapped hot
  cache (zero ``OrderedDict``, zero per-row tuples, zero ``np.stack``,
  collision-safe and bit-exact by construction).
* :func:`fast_gather_sidecar_rows_np`: direct C-level vectorized ``np.memmap``
  gather across planar, interleaved, and multi-segment ``SegmentedPLETable``
  sidecars — skipping ``np.unique``, ``mincore``, and threadpool overhead for
  small decode/verify batches (``rows <= 256``).
* :func:`cpu_dequantize_ple_rows_np` and :func:`metal_dequantize_ple_rows`:
  bit-exact ``bits in (0, 2, 4, 8)`` arbitrary ``group_size`` dequantization
  directly into ``[B, S, ple_embed_dim]`` BF16/FP16.
* :func:`fast_decode_ple_gather`: unified fast decode/verify entry point for
  ``NGramEmbedding`` (cuts ``S=4`` from ~0.8 ms to <0.06 ms standalone and
  ~0.02 ms in-pipeline).
* :func:`fused_ple_post_gather` and :func:`fast_decode_ple_layer`: 2-launch
  Metal fusion of ``PLELayer``'s post-projection chain (``norm_key``,
  ``norm_query``, dot-product gate, ``sqrt(max(|g|,1e-6))*sign(g)``,
  ``attention_gate``, ``norm_conv``, dilated depthwise ``conv1d``, ``silu``,
  residual add, and conv-state update).
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
import math
import os
import sys
import threading
import time
from typing import Any, Optional, Sequence
import weakref

import mlx.core as mx
import numpy as np

__all__ = [
    "AsyncPLEStager",
    "DEFAULT_HOT_CACHE_BUDGET_MB",
    "DEFAULT_MAX_BATCH_FAST_ROWS",
    "DEFAULT_MAX_FAST_ROWS",
    "DEFAULT_MAX_FAST_SEQ_LEN",
    "FlatPLEHotCache",
    "MAX_METAL_GRID_TGS",
    "PLE_PREFILL_MIN_ROWS",
    "PleFastDecodeTelemetry",
    "compiled_ple_prefill_gvn",
    "compiled_ple_prefill_tail",
    "cpu_dequantize_ple_rows_np",
    "deduplicated_pread_rows",
    "fast_decode_ple_gather",
    "fast_decode_ple_layer",
    "fast_gather_sidecar_rows_np",
    "fast_ngram_rows_np",
    "fast_sidecar_gather_rows",
    "fused_ple_post_gather",
    "invalidate_segmented_view_cache",
    "metal_dequantize_ple_rows",
    "ple_dispatch_geometry",
    "ple_fast_decode_batched_eligible",
    "ple_fast_decode_eligible",
    "ple_fast_decode_telemetry",
    "ple_prefill_2closure",
    "reset_ple_fast_decode_telemetry",
    "reverse_chunk_ranges",
]

DEFAULT_MAX_FAST_SEQ_LEN = 16
DEFAULT_MAX_FAST_ROWS = 256
DEFAULT_MAX_BATCH_FAST_ROWS = 4096
DEFAULT_HOT_CACHE_BUDGET_MB = 160.0  # 128-198 MiB default hot row cache for SSD n-gram mode
PLE_PREFILL_MIN_ROWS = 17
MAX_METAL_GRID_TGS = 65535
_CTX_RING_CAPACITY = 32

_SUPPORTED_BITS = (0, 2, 4, 8)
_SUPPORTED_OUT_DTYPES = (mx.bfloat16, mx.float16)

# L1-resident unpack lookup tables for fast exact CPU dequantization.
# 4-bit: 256 x 2 float32 = 2 KiB; 2-bit: 256 x 4 float32 = 4 KiB.
_NIBBLE_LUT = np.empty((256, 2), dtype=np.float32)
_NIBBLE_LUT[:, 0] = (np.arange(256, dtype=np.uint32) & np.uint32(0xF)).astype(np.float32)
_NIBBLE_LUT[:, 1] = (np.arange(256, dtype=np.uint32) >> np.uint32(4)).astype(np.float32)

_CRUMB_LUT = np.empty((256, 4), dtype=np.float32)
for _shift in range(4):
    _CRUMB_LUT[:, _shift] = (
        (np.arange(256, dtype=np.uint32) >> np.uint32(2 * _shift)) & np.uint32(0x3)
    ).astype(np.float32)

# Lock-protected weak cache of flattened per-map segment metadata (ends, starts,
# PLESegment descriptors) for SegmentedPLETable.  Memmaps are resolved lazily via
# ``seg.memmap()`` so unused shards are never mapped and table ``close()`` + reopen
# never dereferences a stale closed memmap.
_SEGMENTED_VIEW_LOCK = threading.RLock()
_SEGMENTED_VIEW_CACHE: "weakref.WeakKeyDictionary[Any, dict[str, tuple[np.ndarray, np.ndarray, tuple[Any, ...]]]]" = (
    weakref.WeakKeyDictionary()
)
_CTX_RING_LOCK = threading.RLock()

_perf_counter_ns = time.perf_counter_ns

_NATIVE_COUNTER_KEYS = (
    "coalesced_pread_calls",
    "weight_pread_calls",
    "meta_pread_calls",
    "cold_pread_rows",
    "meta_cold_pread_rows",
    "warm_mmap_rows",
    "hot_cache_hits",
    "hot_cache_misses",
    "total_gather_us",
)


def _safe_sidecar_ref(obj: Any):
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return lambda _o=obj: _o


def _read_native_ssd_counters(sidecar: Any) -> tuple[dict[str, Any] | None, str, bool | None, int]:
    layout = str(getattr(sidecar, "row_layout", "unknown") or "unknown")
    native_ssd = getattr(sidecar, "_native_ssd", None)
    if native_ssd is not None and not getattr(native_ssd, "closed", False):
        stats_fn = getattr(native_ssd, "stats", None)
        if callable(stats_fn):
            try:
                st = stats_fn()
            except Exception:
                st = None
            if isinstance(st, dict):
                pin = st.get("pin_metadata")
                if pin is None and hasattr(native_ssd, "pin_metadata"):
                    pin = bool(getattr(native_ssd, "pin_metadata"))
                pinned_b = int(
                    st.get("pinned_meta_bytes", getattr(native_ssd, "pinned_meta_bytes", 0)) or 0
                )
                return st, layout, (None if pin is None else bool(pin)), pinned_b
    pin_fallback = None
    if native_ssd is not None and hasattr(native_ssd, "pin_metadata"):
        pin_fallback = bool(getattr(native_ssd, "pin_metadata"))
    pinned_fallback = (
        int(getattr(native_ssd, "pinned_meta_bytes", 0) or 0)
        if native_ssd is not None
        else 0
    )
    return None, layout, pin_fallback, pinned_fallback


class PleFastDecodeTelemetry:
    """Zero-allocation hot-path telemetry for ``fast_sidecar_gather_rows``.

    Hot calls perform only integer increments and ``perf_counter_ns`` timing.
    Hardware SSD/cache counters are read lazily from ``native_ssd.stats()`` on
    :meth:`snapshot` so Stage G3 reports exact IO numbers with zero hot-loop
    dict allocations or C++ boundary crossings.
    """

    __slots__ = (
        "calls",
        "direct_native_mlx_calls",
        "fallback_gather_calls",
        "total_rows",
        "total_wait_ns",
        "layout",
        "pin_metadata",
        "pinned_meta_bytes",
        "_sidecar_id",
        "_sidecar_ref",
        "_native_baseline",
        "_py_baseline",
    )

    def __init__(self) -> None:
        self.calls = 0
        self.direct_native_mlx_calls = 0
        self.fallback_gather_calls = 0
        self.total_rows = 0
        self.total_wait_ns = 0
        self.layout = "unknown"
        self.pin_metadata: bool | None = None
        self.pinned_meta_bytes = 0
        self._sidecar_id = 0
        self._sidecar_ref = None
        self._native_baseline: dict[str, float | int] = {}
        self._py_baseline: dict[str, int] = {}

    def record(
        self,
        sidecar: Any,
        num_rows: int,
        wait_ns: int,
        *,
        direct_native_mlx: bool,
    ) -> None:
        self.calls += 1
        if direct_native_mlx:
            self.direct_native_mlx_calls += 1
        else:
            self.fallback_gather_calls += 1
        self.total_rows += int(num_rows)
        self.total_wait_ns += max(0, int(wait_ns))
        sid = id(sidecar)
        if sid != self._sidecar_id:
            self._sidecar_id = sid
            self._sidecar_ref = _safe_sidecar_ref(sidecar)
            self.layout = str(getattr(sidecar, "row_layout", "unknown") or "unknown")
            native_ssd = getattr(sidecar, "_native_ssd", None)
            if native_ssd is not None and not getattr(native_ssd, "closed", False):
                if hasattr(native_ssd, "pin_metadata"):
                    self.pin_metadata = bool(getattr(native_ssd, "pin_metadata"))
                self.pinned_meta_bytes = int(getattr(native_ssd, "pinned_meta_bytes", 0) or 0)
            else:
                self.pin_metadata = None
                self.pinned_meta_bytes = 0
            self._native_baseline = {}
            self._py_baseline = {}

    def reset(self, sidecar: Any = None) -> None:
        self.calls = 0
        self.direct_native_mlx_calls = 0
        self.fallback_gather_calls = 0
        self.total_rows = 0
        self.total_wait_ns = 0
        target = sidecar if sidecar is not None else (
            self._sidecar_ref() if self._sidecar_ref is not None else None
        )
        if target is None:
            self.layout = "unknown"
            self.pin_metadata = None
            self.pinned_meta_bytes = 0
            self._sidecar_id = 0
            self._sidecar_ref = None
            self._native_baseline = {}
            self._py_baseline = {}
            return
        self._sidecar_id = id(target)
        self._sidecar_ref = _safe_sidecar_ref(target)
        st, layout, pin, pinned_b = _read_native_ssd_counters(target)
        self.layout = layout
        self.pin_metadata = pin
        self.pinned_meta_bytes = pinned_b
        self._native_baseline = (
            {k: st.get(k, 0) for k in _NATIVE_COUNTER_KEYS} if st is not None else {}
        )
        self._py_baseline = {
            "pread_gathers": int(getattr(target, "pread_gathers", 0) or 0),
            "hot_hits": int(getattr(target, "hot_hits", 0) or 0),
            "hot_misses": int(getattr(target, "hot_misses", 0) or 0),
        }

    def snapshot(self) -> dict[str, Any]:
        sidecar = self._sidecar_ref() if self._sidecar_ref is not None else None
        layout = self.layout
        pin_meta = self.pin_metadata
        pinned_b = self.pinned_meta_bytes
        ssd_reads = 0
        weight_preads = 0
        meta_preads = 0
        cold_misses = 0
        meta_cold_misses = 0
        warm_mmap_rows = 0
        hot_hits = 0
        hot_misses = 0
        native_gather_us = 0.0
        native_active = False

        if sidecar is not None:
            st, live_layout, live_pin, live_pinned = _read_native_ssd_counters(sidecar)
            layout = live_layout
            if live_pin is not None:
                pin_meta = live_pin
            pinned_b = live_pinned
            if st is not None:
                native_active = True
                base = self._native_baseline

                def _di(k: str) -> int:
                    cur = int(st.get(k, 0) or 0)
                    b = int(base.get(k, 0) or 0)
                    return max(0, cur - b) if cur >= b else cur

                def _df(k: str) -> float:
                    cur = float(st.get(k, 0.0) or 0.0)
                    b = float(base.get(k, 0.0) or 0.0)
                    return max(0.0, cur - b) if cur >= b else cur

                ssd_reads = _di("coalesced_pread_calls")
                weight_preads = _di("weight_pread_calls")
                meta_preads = _di("meta_pread_calls")
                cold_misses = _di("cold_pread_rows")
                meta_cold_misses = _di("meta_cold_pread_rows")
                warm_mmap_rows = _di("warm_mmap_rows")
                hot_hits = _di("hot_cache_hits")
                hot_misses = _di("hot_cache_misses")
                native_gather_us = _df("total_gather_us")
            else:
                pbase = self._py_baseline
                ssd_reads = max(
                    0, int(getattr(sidecar, "pread_gathers", 0) or 0) - int(pbase.get("pread_gathers", 0))
                )
                hot_hits = max(
                    0, int(getattr(sidecar, "hot_hits", 0) or 0) - int(pbase.get("hot_hits", 0))
                )
                hot_misses = max(
                    0, int(getattr(sidecar, "hot_misses", 0) or 0) - int(pbase.get("hot_misses", 0))
                )

        total_wait_us = self.total_wait_ns * 1e-3
        avg_wait_us = (total_wait_us / self.calls) if self.calls > 0 else 0.0
        return {
            "calls": int(self.calls),
            "direct_native_mlx_calls": int(self.direct_native_mlx_calls),
            "fallback_gather_calls": int(self.fallback_gather_calls),
            "total_rows": int(self.total_rows),
            "layout": layout,
            "pin_metadata": pin_meta,
            "pinned_meta_bytes": int(pinned_b),
            "native_ssd_active": native_active,
            "ssd_reads": int(ssd_reads),
            "weight_pread_calls": int(weight_preads),
            "meta_pread_calls": int(meta_preads),
            "cold_misses": int(cold_misses),
            "meta_cold_misses": int(meta_cold_misses),
            "warm_mmap_rows": int(warm_mmap_rows),
            "hot_cache_hits": int(hot_hits),
            "hot_cache_misses": int(hot_misses),
            "native_gather_us": float(native_gather_us),
            "total_wait_us": float(total_wait_us),
            "avg_wait_us": float(avg_wait_us),
        }


_PLE_FAST_DECODE_TELEMETRY = PleFastDecodeTelemetry()


def ple_fast_decode_telemetry() -> dict[str, Any]:
    """Return lightweight PLE fast-decode IO/wait telemetry snapshot."""
    return _PLE_FAST_DECODE_TELEMETRY.snapshot()


def reset_ple_fast_decode_telemetry(sidecar: Any = None) -> None:
    """Reset PLE fast-decode telemetry counters (and re-baseline ``sidecar``)."""
    _PLE_FAST_DECODE_TELEMETRY.reset(sidecar=sidecar)

_U64_MASK = (1 << 64) - 1
_I64_SIGN = 1 << 63
_I64_MOD = 1 << 64


def _s64(val: int) -> int:
    """Wrap arbitrary Python integer to signed 64-bit two's complement."""

    v = val & _U64_MASK
    return v - _I64_MOD if v >= _I64_SIGN else v


def ple_fast_decode_eligible(
    batch_size: int,
    seq_len: int,
    ngram_heads: int,
    *,
    max_seq_len: int = DEFAULT_MAX_FAST_SEQ_LEN,
    max_rows: int = DEFAULT_MAX_FAST_ROWS,
) -> bool:
    """Return True when a PLE gather falls in the small decode/verify regime."""

    b = int(batch_size)
    s = int(seq_len)
    h = int(ngram_heads)
    if b <= 0 or s <= 0 or h <= 0:
        return False
    return s <= int(max_seq_len) and (b * s * h) <= int(max_rows)


def ple_fast_decode_batched_eligible(
    batch_size: int,
    seq_len: int,
    ngram_heads: int,
    *,
    max_batch: int = 16,
    max_seq_len: int = DEFAULT_MAX_FAST_SEQ_LEN,
    max_rows: int = DEFAULT_MAX_BATCH_FAST_ROWS,
) -> bool:
    """Return True when a concurrent batched PLE decode/verify gather (B=1..16, M=1..16) is eligible."""

    b = int(batch_size)
    s = int(seq_len)
    h = int(ngram_heads)
    if b <= 0 or b > int(max_batch) or s <= 0 or h <= 0:
        return False
    return s <= int(max_seq_len) and (b * s * h) <= int(max_rows)


def fast_ngram_rows_np(
    ids_np: np.ndarray,
    prev_np: np.ndarray,
    *,
    mult: np.ndarray | Sequence[int],
    sizes: np.ndarray,
    offs: np.ndarray,
    eos: int,
    ngram_size: int,
    heads_per_ngram: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact small-batch CPU n-gram row IDs and updated history.

    Bit-identical to ``qwen4_exp._ngram_rows_np`` and ``NGramEmbedding._graph_path``,
    avoiding the ~25 temporary NumPy allocations of ``shift()`` on tiny decode
    and speculative-verify windows (``B=1, S=1..16``).
    """

    ids_arr = np.asarray(ids_np, dtype=np.int64)
    prev_arr = np.asarray(prev_np, dtype=np.int64)
    B, S = int(ids_arr.shape[0]), int(ids_arr.shape[1])
    ctx = int(ngram_size) - 1
    n_heads_per = int(heads_per_ngram)
    n_groups = ctx
    total_heads = n_groups * n_heads_per
    eos_i = int(eos)

    if B == 1 and S <= 32 and ngram_size >= 2:
        p_list = prev_arr[0].tolist()
        i_list = ids_arr[0].tolist()
        hist = p_list + i_list
        L = len(hist)
        start_t = L - S

        # Distance from the start of the current EOS-delimited segment.
        seg_pos = [0] * L
        last_eos = -1
        for idx in range(L):
            seg_pos[idx] = idx - (last_eos + 1)
            if hist[idx] == eos_i:
                last_eos = idx

        mult_t = tuple(int(m) for m in (mult.tolist() if isinstance(mult, np.ndarray) else mult))
        m0 = mult_t[0]
        mixed = np.empty((S, n_groups), dtype=np.int64)
        for j in range(S):
            idx = start_t + j
            sp = seg_pos[idx]
            acc = _s64(hist[idx] * m0)
            for p in range(1, ngram_size):
                tok = hist[idx - p] if (sp >= p and idx >= p) else eos_i
                acc = acc ^ _s64(tok * mult_t[p])
                mixed[j, p - 1] = acc

        out = np.empty((S, total_heads), dtype=np.int64)
        for g in range(n_groups):
            st = g * n_heads_per
            en = st + n_heads_per
            np.remainder(mixed[:, g : g + 1], sizes[st:en], out=out[:, st:en])
            out[:, st:en] += offs[st:en]

        new_hist = np.asarray([hist[-ctx:]], dtype=np.int64) if ctx > 0 else np.empty((1, 0), dtype=np.int64)
        return out.reshape(1, S, total_heads), new_hist

    # General batched fallback (exact same semantics).
    hist_arr = np.concatenate([prev_arr, ids_arr], axis=1)
    L = int(hist_arr.shape[1])
    pos = np.arange(L, dtype=np.int64)[None, :]
    eos_pos = np.where(hist_arr == eos_i, pos, np.int64(-1))
    prev_incl = np.maximum.accumulate(eos_pos, axis=1)
    prev_eos = np.concatenate(
        [np.full((B, 1), -1, dtype=np.int64), prev_incl[:, :-1]], axis=1
    )
    pos_in_seg = pos - (prev_eos + 1)

    mult_arr = np.asarray(mult, dtype=np.int64)
    shifted = [hist_arr]
    for s in range(1, ngram_size):
        src = np.maximum(pos - s, 0)
        sh = np.take_along_axis(hist_arr, src, axis=1)
        valid = (pos_in_seg >= s) & (pos - s >= 0)
        shifted.append(np.where(valid, sh, np.int64(eos_i)))

    blocks = []
    for ngram in range(2, ngram_size + 1):
        st = (ngram - 2) * n_heads_per
        en = st + n_heads_per
        acc_arr = shifted[0] * mult_arr[0]
        for p in range(1, ngram):
            acc_arr = acc_arr ^ (shifted[p] * mult_arr[p])
        blocks.append(np.remainder(acc_arr[..., None], sizes[st:en]) + offs[st:en])
    rows = np.concatenate(blocks, axis=-1)[:, -S:]
    new_hist = hist_arr[:, -ctx:] if ctx > 0 else np.empty((B, 0), dtype=np.int64)
    return rows, new_hist


class FlatPLEHotCache:
    """Thread-safe, fixed-memory direct-mapped hot-row cache for PLE decode/verify.

    Replaces per-row Python ``OrderedDict`` + tuple + ``np.stack`` bookkeeping
    with pure C-level NumPy indexing over contiguous 2-D row buffers.  Every
    slot stores its exact row ID in ``keys[slot]``; misses fetch outside the
    cache lock so concurrent SSD reads do not serialize cache hits, and every
    returned array is an independent buffer (zero torn reads or shared-buffer
    mutation races across concurrent ``B=2..16`` lanes).
    """

    def __init__(
        self,
        capacity_rows: int,
        map_specs: dict[str, tuple[int, np.dtype]],
    ) -> None:
        cap = int(capacity_rows)
        if cap <= 0 or (cap & (cap - 1)) != 0:
            # Round up to next power of 2 for single-cycle bitmask indexing.
            cap = 1 << max(1, (max(1, cap) - 1).bit_length())
        self.capacity = cap
        self._mask = np.int64(cap - 1)
        self._lock = threading.RLock()
        self._keys = np.full((cap,), -1, dtype=np.int64)
        self._buffers: dict[str, np.ndarray] = {
            name: np.empty((cap, int(cols)), dtype=np.dtype(dt))
            for name, (cols, dt) in map_specs.items()
        }
        self._names = tuple(self._buffers.keys())
        self.hits = 0
        self.misses = 0

    @classmethod
    def from_sidecar(
        cls,
        sidecar: Any,
        *,
        capacity_rows: int = 16384,
        names: Optional[Sequence[str]] = None,
    ) -> "FlatPLEHotCache":
        """Build a flat hot cache sized to ``sidecar``'s map shapes and dtypes."""

        map_names = (
            tuple(names)
            if names is not None
            else (("weight",) if int(sidecar.bits) == 0 else ("weight", "scales", "biases"))
        )
        specs: dict[str, tuple[int, np.dtype]] = {}
        seg_table = getattr(sidecar, "_segmented_table", None)
        sidecar_maps = getattr(sidecar, "_maps", None)
        if getattr(sidecar, "_use_segmented_gather", False) and seg_table is not None:
            for name in map_names:
                seg0 = seg_table.segments_by_map[name][0]
                specs[name] = (int(seg0.cols), seg0.np_dtype)
        elif sidecar_maps is not None and all(
            name in sidecar_maps and sidecar_maps[name][0] is not None for name in map_names
        ):
            for name in map_names:
                mm = sidecar_maps[name][0]
                specs[name] = (int(mm.shape[1]), mm.dtype)
        elif seg_table is not None:
            for name in map_names:
                seg0 = seg_table.segments_by_map[name][0]
                specs[name] = (int(seg0.cols), seg0.np_dtype)
        else:
            raise RuntimeError(f"Cannot infer FlatPLEHotCache specs for maps {map_names}")
        return cls(capacity_rows, specs)

    @classmethod
    def from_sidecar_budget(
        cls,
        sidecar: Any,
        *,
        budget_mb: float = DEFAULT_HOT_CACHE_BUDGET_MB,
        names: Optional[Sequence[str]] = None,
    ) -> "FlatPLEHotCache":
        """Build a power-of-2 direct-mapped hot cache strictly within ``budget_mb`` MiB.

        Typical 128-198 MiB budgets fit ``1M-2M`` hot 4-bit n-gram rows in RAM
        for fast SSD-streamed n-gram serving on 36 GB Macs.
        """
        budget_bytes = int(max(1.0, float(budget_mb)) * 1024.0 * 1024.0)
        probe = cls.from_sidecar(sidecar, capacity_rows=1, names=names)
        bytes_per_row = max(1, probe.memory_bytes)
        max_rows = max(1, budget_bytes // bytes_per_row)
        # Largest power of 2 <= max_rows so resident memory never exceeds budget_mb.
        cap = 1 << (max_rows.bit_length() - 1)
        specs = {name: (int(buf.shape[1]), buf.dtype) for name, buf in probe._buffers.items()}
        return cls(cap, specs)

    def __len__(self) -> int:
        with self._lock:
            return int(np.count_nonzero(self._keys >= 0))

    def __bool__(self) -> bool:
        return len(self) > 0

    def __contains__(self, row: object) -> bool:
        try:
            row_i = int(row)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        if row_i < 0:
            return False
        slot = row_i & int(self._mask)
        with self._lock:
            return int(self._keys[slot]) == row_i

    @property
    def memory_bytes(self) -> int:
        """Exact fixed resident byte footprint of the hot cache buffers."""

        return int(self._keys.nbytes) + sum(int(buf.nbytes) for buf in self._buffers.values())

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self.hits + self.misses
            return {
                "capacity": self.capacity,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": round(self.hits / total, 6) if total > 0 else 0.0,
                "memory_bytes": self.memory_bytes,
            }

    def clear(self) -> None:
        with self._lock:
            self._keys.fill(-1)
            self.hits = 0
            self.misses = 0

    def gather(
        self,
        flat: np.ndarray,
        fetch_fn,
        names: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """Gather ``flat`` row IDs via the flat cache, fetching misses via ``fetch_fn``."""

        slots = flat & self._mask
        n_total = int(flat.size)
        if n_total == 0:
            return {
                name: np.empty((0, self._buffers[name].shape[1]), dtype=self._buffers[name].dtype)
                for name in names
            }

        with self._lock:
            hits = self._keys[slots] == flat
            if bool(hits.all()):
                self.hits += n_total
                # Fancy indexing copies into fresh arrays while holding the lock.
                return {name: self._buffers[name][slots] for name in names}
            miss_pos = np.flatnonzero(~hits)
            n_miss = int(miss_pos.size)
            miss_rows = flat[miss_pos]
            miss_slots = slots[miss_pos]
            if n_miss < n_total:
                hit_pos = np.flatnonzero(hits)
                hit_slots = slots[hit_pos]
                hit_vals = {name: self._buffers[name][hit_slots] for name in names}
            else:
                hit_pos = None
                hit_vals = None

        # Fetch missing rows outside the lock so SSD I/O never blocks concurrent cache hits.
        fetched = fetch_fn(miss_rows, names)

        with self._lock:
            self.hits += n_total - n_miss
            self.misses += n_miss
            for name in names:
                self._buffers[name][miss_slots] = fetched[name]
            self._keys[miss_slots] = miss_rows

        if hit_pos is None or hit_vals is None:
            return fetched

        out: dict[str, np.ndarray] = {}
        for name in names:
            buf = self._buffers[name]
            arr = np.empty((n_total, buf.shape[1]), dtype=buf.dtype)
            arr[hit_pos] = hit_vals[name]
            arr[miss_pos] = fetched[name]
            out[name] = arr
        return out


def reverse_chunk_ranges(total_tokens: int, chunk_size: int) -> list[tuple[int, int]]:
    """Return remainder-first ``(start, end)`` chunk spans for overlapped SSD staging.

    Partitioning ``total_tokens`` from the back puts the smaller remainder chunk
    first (e.g. ``5000`` at ``2048`` -> ``[(0, 904), (904, 2952), (2952, 5000)]``)
    so chunk 0 requires fewer SSD seeks and lowers time-to-first-GPU-submission
    while chunk 1 stages asynchronously alongside chunk 0 GPU prefill.
    """
    tot = int(total_tokens)
    cs = int(chunk_size)
    if tot < 0 or cs <= 0:
        raise ValueError(f"total_tokens={tot} must be >= 0 and chunk_size={cs} must be > 0")
    if tot == 0:
        return []
    rem = tot % cs
    spans: list[tuple[int, int]] = []
    pos = 0
    if rem > 0:
        spans.append((0, rem))
        pos = rem
    while pos < tot:
        spans.append((pos, pos + cs))
        pos += cs
    return spans


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    """Read exactly ``size`` bytes from ``fd`` at ``offset`` via ``os.pread``."""
    data = os.pread(fd, size, offset)
    if len(data) == size:
        return data
    chunks = [data]
    got = len(data)
    while got < size:
        part = os.pread(fd, size - got, offset + got)
        if not part:
            raise EOFError(f"short pread at offset={offset + got}: wanted {size}, got {got}")
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def deduplicated_pread_rows(
    fd: int,
    row_ids: np.ndarray,
    *,
    row_bytes: int,
    base_offset: int = 0,
    dtype: Any = np.uint8,
    cols: Optional[int] = None,
    executor: Optional[ThreadPoolExecutor] = None,
    parallel_threshold: int = 16,
) -> np.ndarray:
    """Deduplicated, optionally parallel ``os.pread`` row gather (thread-safe, zero ``lseek``).

    Deduplicates repeated hashed n-gram row IDs before issuing SSD ``pread``
    syscalls, then scatters back into the caller's exact row order.
    """
    ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
    rb = int(row_bytes)
    dt = np.dtype(dtype)
    if rb <= 0 or (rb % dt.itemsize) != 0:
        raise ValueError(f"row_bytes={rb} must be positive and divisible by {dt.itemsize}")
    n_cols = (rb // dt.itemsize) if cols is None else int(cols)
    if n_cols * dt.itemsize != rb:
        raise ValueError(f"cols={n_cols} * itemsize={dt.itemsize} != row_bytes={rb}")
    n = int(ids.size)
    if n == 0:
        return np.empty((0, n_cols), dtype=dt)
    if int(ids.min()) < 0:
        raise IndexError(f"negative row id {int(ids.min())}")

    uniq, inv = np.unique(ids, return_inverse=True)
    n_uniq = int(uniq.size)
    raw = bytearray(n_uniq * rb)
    mv = memoryview(raw)
    base = int(base_offset)

    def _read_slice(start_i: int, end_i: int) -> None:
        for i in range(start_i, end_i):
            r = int(uniq[i])
            off = base + r * rb
            mv[i * rb : (i + 1) * rb] = _pread_exact(fd, rb, off)

    if executor is not None and n_uniq >= int(parallel_threshold):
        workers = max(1, min(8, getattr(executor, "_max_workers", 4), n_uniq))
        step = (n_uniq + workers - 1) // workers
        futs = [
            executor.submit(_read_slice, i, min(n_uniq, i + step))
            for i in range(0, n_uniq, step)
        ]
        for fut in futs:
            fut.result()
    else:
        _read_slice(0, n_uniq)

    uniq_arr = np.frombuffer(raw, dtype=dt).reshape((n_uniq, n_cols))
    if n_uniq == n and np.array_equal(uniq, ids):
        return uniq_arr.copy()
    return uniq_arr[inv]


class AsyncPLEStager:
    """Bounded background threadpool overlapping SSD PLE row staging with GPU Layer 0."""

    def __init__(self, max_workers: int = 4) -> None:
        self._max_workers = max(1, int(max_workers))
        self._pool = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="mtplx-ple-stage",
        )
        self._closed = False

    def submit_gather(
        self,
        sidecar: Any,
        flat_rows: np.ndarray,
        *,
        out_shape: Optional[tuple[int, ...]] = None,
        out_dtype: Optional[mx.Dtype] = None,
        hot_cache: Optional[FlatPLEHotCache] = None,
        verify_revision: bool = False,
    ) -> "Future[dict[str, np.ndarray]]":
        """Stage raw sidecar row arrays on CPU while the GPU stays active on Layer 0."""
        _ = (out_shape, out_dtype)
        rows_copy = np.ascontiguousarray(flat_rows, dtype=np.int64).reshape(-1)
        return self._pool.submit(
            fast_gather_sidecar_rows_np,
            sidecar,
            rows_copy,
            hot_cache=hot_cache,
            verify_revision=verify_revision,
        )

    def submit_pread(
        self,
        fd: int,
        row_ids: np.ndarray,
        *,
        row_bytes: int,
        base_offset: int = 0,
        dtype: Any = np.uint8,
        cols: Optional[int] = None,
    ) -> "Future[np.ndarray]":
        """Stage deduplicated ``os.pread`` rows asynchronously on the staging pool."""
        rows_copy = np.ascontiguousarray(row_ids, dtype=np.int64).reshape(-1)
        return self._pool.submit(
            deduplicated_pread_rows,
            fd,
            rows_copy,
            row_bytes=row_bytes,
            base_offset=base_offset,
            dtype=dtype,
            cols=cols,
        )

    @staticmethod
    def join(future: "Future[Any]") -> Any:
        """Await a staged future right before Layer 1 PLE gather."""
        return future.result()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True)

    def __enter__(self) -> "AsyncPLEStager":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _ple_silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


@lru_cache(maxsize=16)
def compiled_ple_prefill_gvn(eps: float):
    """Closure 1 of 2-closure PLE prefill: ``value * sigmoid(gate)`` + per-stream RMSNorm.

    Returns ``(gate_sig [B, S, HC, 1], gvn [B, S, HC * H])`` without writing
    the ``[B, S, HC * H]`` intermediate ``gated`` tensor to DRAM across conv.
    """
    eps_f = float(eps)

    def _gvn(value: mx.array, gate: mx.array, norm_conv_weight: mx.array):
        gate_sig = mx.sigmoid(gate)
        gv = value[..., None, :] * gate_sig
        normed = mx.fast.rms_norm(gv, None, eps_f)
        gvn = mx.flatten(normed, -2, -1) * norm_conv_weight
        return gate_sig, gvn

    return mx.compile(_gvn, shapeless=True)


@lru_cache(maxsize=8)
def compiled_ple_prefill_tail(kernel_size: int):
    """Closure 2 of 2-closure PLE prefill: causal dilated depthwise conv1d + SiLU + inline residual."""
    k_taps = int(kernel_size)

    def _tail(value: mx.array, gate_sig: mx.array, *taps_and_weights: mx.array):
        taps = taps_and_weights[:k_taps]
        ws = taps_and_weights[k_taps:]
        acc = taps[0].astype(mx.float32) * ws[0].astype(mx.float32)
        for k in range(1, k_taps):
            acc = acc + taps[k].astype(mx.float32) * ws[k].astype(mx.float32)
        conv_dtype = mx.result_type(value.dtype, taps[0].dtype, ws[0].dtype)
        conv_silu = _ple_silu(acc.astype(conv_dtype))
        gv = mx.flatten(value[..., None, :] * gate_sig, -2, -1)
        return gv + conv_silu

    return mx.compile(_tail, shapeless=True)


def ple_prefill_2closure(
    value: mx.array,
    gate: mx.array,
    norm_conv_weight: mx.array,
    conv_weight: mx.array,
    conv_state: Optional[mx.array],
    *,
    kernel_size: int = 4,
    dilation: int = 3,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """2-closure PLE prefill avoiding the ``[B, S, HC * H]`` gated intermediate DRAM write.

    Splits around the unfused causal history ``concatenate([state, gvn], axis=1)``:
    1. :func:`compiled_ple_prefill_gvn` computes ``(sigmoid(gate), norm_conv(gv))``.
    2. Unfused ``mx.concatenate([state, gvn], axis=1)`` updates trailing ``conv_state``.
    3. :func:`compiled_ple_prefill_tail` fuses dilated depthwise conv, SiLU, and
       recomputed ``value * gate_sig`` residual addition.
    """
    k_i = int(kernel_size)
    d_i = int(dilation)
    state_len = (k_i - 1) * d_i
    gate_sig, gvn = compiled_ple_prefill_gvn(float(eps))(value, gate, norm_conv_weight)
    bsz, seq_len, channels = (int(gvn.shape[0]), int(gvn.shape[1]), int(gvn.shape[2]))
    if conv_state is None:
        state = mx.zeros((bsz, state_len, channels), dtype=gvn.dtype)
    else:
        state = conv_state.astype(gvn.dtype) if conv_state.dtype != gvn.dtype else conv_state
    window = mx.concatenate([state, gvn], axis=1)
    new_state = window[:, -state_len:, :] if state_len > 0 else mx.zeros((bsz, 0, channels), dtype=gvn.dtype)
    cw_2d = conv_weight.reshape((channels, k_i))
    taps = tuple(window[:, k * d_i : k * d_i + seq_len, :] for k in range(k_i))
    ws = tuple(cw_2d[:, k] for k in range(k_i))
    out = compiled_ple_prefill_tail(k_i)(value, gate_sig, *taps, *ws)
    return out, new_state


def invalidate_segmented_view_cache(seg_table: Optional[Any] = None) -> None:
    """Clear cached segment metadata for one ``SegmentedPLETable`` or all tables."""

    with _SEGMENTED_VIEW_LOCK:
        if seg_table is None:
            _SEGMENTED_VIEW_CACHE.clear()
        else:
            _SEGMENTED_VIEW_CACHE.pop(seg_table, None)


def _segmented_fast_views(
    seg_table: Any,
    names: Sequence[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, tuple[Any, ...]]]:
    """Return thread-safe cached ``(ends, starts, segments)`` per map for ``SegmentedPLETable``.

    Stores segment descriptors (NOT eagerly opened ``np.memmap`` handles) so
    only touched shards are mapped and ``SegmentedPLETable.close()`` + reopen
    never dereferences a stale closed memmap.
    """

    with _SEGMENTED_VIEW_LOCK:
        cached = _SEGMENTED_VIEW_CACHE.get(seg_table)
        if cached is not None and all(name in cached for name in names):
            return cached
        views: dict[str, tuple[np.ndarray, np.ndarray, tuple[Any, ...]]] = {}
        for name, segs in seg_table.segments_by_map.items():
            ends = seg_table._row_ends[name]
            starts = np.asarray([int(s.row_start) for s in segs], dtype=np.int64)
            views[name] = (ends, starts, tuple(segs))
        try:
            _SEGMENTED_VIEW_CACHE[seg_table] = views
        except TypeError:
            pass
        return views


def _memmap_is_open(mm: Any) -> bool:
    if mm is None:
        return False
    raw = getattr(mm, "_mmap", None)
    if raw is not None and getattr(raw, "closed", False):
        return False
    return True


def _direct_memmap_fetch(
    sidecar: Any,
    flat: np.ndarray,
    names: Sequence[str],
    *,
    verify_revision: bool = False,
    _already_verified: bool = False,
) -> dict[str, np.ndarray]:
    """Vectorized C-level memmap fetch bypassing ``mincore``, ``np.unique``, and LRU."""

    seg_table = getattr(sidecar, "_segmented_table", None)
    use_seg = bool(getattr(sidecar, "_use_segmented_gather", False) and seg_table is not None)
    do_verify = (not _already_verified) and bool(
        verify_revision or getattr(sidecar, "_verify_revision_on_gather", False)
    )
    if do_verify and seg_table is not None:
        seg_table.verify_revisions()

    # Single-file planar/interleaved/segmented sidecars already hold a contiguous
    # whole-table memmap in ``sidecar._maps[name][0]``.  Using it directly avoids
    # per-segment Python dispatch loops while remaining 100% bit-identical to
    # ``SegmentedPLETable.gather_rows`` (which maps slices of the exact same file).
    sidecar_maps = getattr(sidecar, "_maps", None)
    if sidecar_maps is not None and all(
        name in sidecar_maps and _memmap_is_open(sidecar_maps[name][0]) for name in names
    ):
        out: dict[str, np.ndarray] = {}
        for name in names:
            mm = sidecar_maps[name][0]
            arr = mm[flat]
            out[name] = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
        return out

    if use_seg:
        if flat.size == 0:
            return {
                name: np.empty(
                    (0, seg_table.segments_by_map[name][0].cols),
                    dtype=seg_table.segments_by_map[name][0].np_dtype,
                )
                for name in names
            }
        min_r = int(flat.min())
        max_r = int(flat.max())
        if min_r < 0 or max_r >= int(seg_table.total_rows):
            raise IndexError(
                f"PLE row index out of bounds [0, {seg_table.total_rows}): "
                f"min={min_r}, max={max_r}"
            )
        views = _segmented_fast_views(seg_table, names)
        out = {}
        for name in names:
            ends, starts, segs = views[name]
            if len(segs) == 1:
                arr = segs[0].memmap()[flat]
                out[name] = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
                continue
            # Fast single-segment check (very common when rows cluster or small table).
            s_min = int(np.searchsorted(ends, min_r, side="right"))
            s_max = int(np.searchsorted(ends, max_r, side="right"))
            if s_min == s_max:
                local = flat if starts[s_min] == 0 else (flat - starts[s_min])
                arr = segs[s_min].memmap()[local]
                out[name] = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
                continue
            seg_ids = np.searchsorted(ends, flat, side="right")
            seg0 = segs[0]
            res = np.empty((flat.size, int(seg0.cols)), dtype=seg0.np_dtype)
            # Lazily resolve memmaps ONLY for the segments touched by this batch.
            for seg_idx in np.unique(seg_ids).tolist():
                mask = seg_ids == seg_idx
                st = int(starts[seg_idx])
                local = flat[mask] if st == 0 else (flat[mask] - st)
                res[mask] = segs[seg_idx].memmap()[local]
            out[name] = res
        return out

    raise RuntimeError(f"Unsupported PLE sidecar layout for maps {tuple(names)}")


def _fetch_sidecar_rows_native(
    sidecar: Any,
    flat: np.ndarray,
    names: Sequence[str],
) -> Optional[dict[str, np.ndarray]]:
    """Fetch ``flat`` rows via zero-GIL native ``PleSsdTable`` when available."""

    if getattr(sidecar, "_use_segmented_gather", False):
        return None
    native_ssd = getattr(sidecar, "_native_ssd", None)
    if native_ssd is None or getattr(native_ssd, "closed", False):
        return None
    gather_fn = getattr(native_ssd, "gather_u4_sync", None)
    if not callable(gather_fn):
        return None
    bits = int(getattr(sidecar, "bits", 0) or 0)
    allowed = ("weight",) if bits == 0 else ("weight", "scales", "biases")
    if not all(name in allowed for name in names):
        return None
    flat_c = np.ascontiguousarray(flat, dtype=np.int64).reshape(-1)
    try:
        w_out, s_out, b_out = gather_fn(flat_c)
    except IndexError:
        raise
    except Exception as exc:
        from mtplx.ple_row_gather import _record_native_decline

        _record_native_decline("fast_decode_gather_error", repr(exc))
        return None
    if hasattr(sidecar, "native_gathers"):
        try:
            sidecar.native_gathers += 1
        except Exception:
            pass
    raw_map = {"weight": w_out, "scales": s_out, "biases": b_out}
    sidecar_maps = getattr(sidecar, "_maps", None)
    out: dict[str, np.ndarray] = {}
    for name in names:
        arr = raw_map[name]
        if arr is None:
            return None
        if sidecar_maps is not None and name in sidecar_maps:
            mm = sidecar_maps[name][0]
            if mm is not None and arr.dtype != mm.dtype:
                arr = arr.view(mm.dtype)
        out[name] = arr
    return out


def _sidecar_fetch_rows(
    sidecar: Any,
    flat: np.ndarray,
    names: Sequence[str],
    *,
    verify_revision: bool = False,
    _already_verified: bool = False,
) -> dict[str, np.ndarray]:
    """Prefer native batched ``PleSsdTable`` pread over serial ``mm[flat]`` faults."""

    do_verify = (not _already_verified) and bool(
        verify_revision or getattr(sidecar, "_verify_revision_on_gather", False)
    )
    if do_verify:
        seg_table = getattr(sidecar, "_segmented_table", None)
        if seg_table is not None:
            seg_table.verify_revisions()
    native_out = _fetch_sidecar_rows_native(sidecar, flat, names)
    if native_out is not None:
        return native_out
    return _direct_memmap_fetch(
        sidecar,
        flat,
        names,
        verify_revision=False,
        _already_verified=True,
    )


def fast_gather_sidecar_rows_np(
    sidecar: Any,
    flat: np.ndarray,
    names: Optional[Sequence[str]] = None,
    *,
    hot_cache: Optional[FlatPLEHotCache] = None,
    verify_revision: bool = False,
) -> dict[str, np.ndarray]:
    """Gather raw sidecar row matrices for small decode/verify ``flat`` indices.

    Bit-identical to ``sidecar._rows_matrices(flat, names)``. Routes uncached
    rows and ``hot_cache`` misses through ``native_ssd.gather_u4_sync`` when
    an open ``PleSsdTable`` is attached instead of serial ``mm[flat]`` faults.
    """

    flat_arr = np.asarray(flat, dtype=np.int64).reshape(-1)
    map_names = (
        tuple(names)
        if names is not None
        else (("weight",) if int(sidecar.bits) == 0 else ("weight", "scales", "biases"))
    )
    do_verify = bool(verify_revision or getattr(sidecar, "_verify_revision_on_gather", False))
    if do_verify:
        seg_table = getattr(sidecar, "_segmented_table", None)
        if seg_table is not None:
            seg_table.verify_revisions()
    if hot_cache is not None:
        return hot_cache.gather(
            flat_arr,
            lambda miss_rows, req_names: _sidecar_fetch_rows(
                sidecar,
                miss_rows,
                req_names,
                verify_revision=False,
                _already_verified=True,
            ),
            map_names,
        )
    return _sidecar_fetch_rows(
        sidecar,
        flat_arr,
        map_names,
        verify_revision=False,
        _already_verified=True,
    )


_IS_LITTLE_ENDIAN = sys.byteorder == "little"


def _u16_bf16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_u16_bf16_rtne(arr_f32: np.ndarray, *, inplace: bool = False) -> np.ndarray:
    """Exact IEEE-754 round-to-nearest-even float32 -> bfloat16 raw uint16 bits."""

    if inplace and arr_f32.dtype == np.float32 and arr_f32.flags.c_contiguous:
        u32 = arr_f32.view(np.uint32)
        u32 += np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        if _IS_LITTLE_ENDIAN:
            return np.ascontiguousarray(u32.view(np.uint16)[..., 1::2])
        return (u32 >> np.uint32(16)).astype(np.uint16)
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)


def cpu_dequantize_ple_rows_np(
    w_np: np.ndarray,
    s_np: Optional[np.ndarray],
    b_np: Optional[np.ndarray],
    *,
    bits: int,
    group_size: int,
    dtype_tag: str,
    out_dtype: Optional[mx.Dtype] = None,
) -> tuple[np.ndarray, mx.Dtype]:
    """Exact vectorized CPU dequantization matching ``mx.dequantize`` bit-for-bit.

    Returns ``(raw_u16_array, target_mlx_dtype)`` ready for zero-kernel
    ``mx.array(raw_u16).view(target_mlx_dtype)``.
    """

    src_dt = mx.bfloat16 if dtype_tag == "BF16" else mx.float16
    tgt_dt = src_dt if out_dtype is None else out_dtype
    if tgt_dt not in _SUPPORTED_OUT_DTYPES:
        raise ValueError(f"Unsupported PLE target dtype: {tgt_dt}")

    n_rows = int(w_np.shape[0])
    bits_i = int(bits)
    if bits_i == 0:
        raw_u16 = (
            w_np
            if (w_np.dtype == np.uint16 and w_np.flags.c_contiguous)
            else np.ascontiguousarray(w_np, dtype=np.uint16)
        )
        if tgt_dt == src_dt:
            return raw_u16, tgt_dt
        if src_dt == mx.bfloat16:
            f32 = _u16_bf16_to_f32(raw_u16)
            return f32.astype(np.float16).view(np.uint16), tgt_dt
        f32 = raw_u16.view(np.float16).astype(np.float32)
        return _f32_to_u16_bf16_rtne(f32, inplace=True), tgt_dt

    if bits_i not in (2, 4, 8):
        raise ValueError(f"Unsupported quantization bits={bits_i}; expected one of (0, 2, 4, 8)")
    gs = int(group_size)
    if gs <= 0:
        raise ValueError(f"group_size must be positive, got {gs}")
    if s_np is None or b_np is None:
        raise ValueError("scales and biases are required when bits > 0")

    head_dim = (int(w_np.shape[1]) * 32) // bits_i
    n_groups = head_dim // gs
    if head_dim % gs != 0:
        raise ValueError(f"head_dim={head_dim} is not divisible by group_size={gs}")

    if n_rows == 0:
        return np.empty((0, head_dim), dtype=np.uint16), tgt_dt

    w_c = (
        w_np
        if (w_np.dtype == np.uint32 and w_np.flags.c_contiguous)
        else np.ascontiguousarray(w_np, dtype=np.uint32)
    )
    w_u8 = w_c.view(np.uint8)
    if bits_i == 4:
        q = _NIBBLE_LUT[w_u8].reshape(n_rows, n_groups, gs)
    elif bits_i == 2:
        q = _CRUMB_LUT[w_u8].reshape(n_rows, n_groups, gs)
    else:
        q = w_u8.astype(np.float32).reshape(n_rows, n_groups, gs)

    s_u16 = (
        s_np
        if (s_np.dtype == np.uint16 and s_np.flags.c_contiguous)
        else np.ascontiguousarray(s_np, dtype=np.uint16)
    )
    b_u16 = (
        b_np
        if (b_np.dtype == np.uint16 and b_np.flags.c_contiguous)
        else np.ascontiguousarray(b_np, dtype=np.uint16)
    )
    if src_dt == mx.bfloat16:
        s_f32 = _u16_bf16_to_f32(s_u16)
        b_f32 = _u16_bf16_to_f32(b_u16)
    else:
        s_f32 = s_u16.view(np.float16).astype(np.float32)
        b_f32 = b_u16.view(np.float16).astype(np.float32)

    # In-place scale + bias directly on the freshly allocated LUT output buffer.
    q *= s_f32[:, :, None]
    q += b_f32[:, :, None]

    # Preserve exact intermediate rounding to src_dt before optional cast to tgt_dt.
    if src_dt == mx.bfloat16:
        out_u16 = _f32_to_u16_bf16_rtne(q, inplace=True).reshape(n_rows, head_dim)
        if tgt_dt == mx.bfloat16:
            return out_u16, tgt_dt
        return _u16_bf16_to_f32(out_u16).astype(np.float16).view(np.uint16), tgt_dt

    out_f16 = q.astype(np.float16).reshape(n_rows, head_dim)
    if tgt_dt == mx.float16:
        return out_f16.view(np.uint16), tgt_dt
    return _f32_to_u16_bf16_rtne(out_f16.astype(np.float32), inplace=True), tgt_dt


_METAL_HEADER = """
#include <metal_stdlib>
using namespace metal;
"""


def _dtype_tag(dtype: mx.Dtype) -> str:
    return "bf16" if dtype == mx.bfloat16 else "f16"


@lru_cache(maxsize=64)
def _dequantize_ple_kernel(
    head_dim: int,
    bits: int,
    group_size: int,
    src_dtype: mx.Dtype,
    out_dtype: mx.Dtype,
):
    w_cols = (head_dim * bits) // 32
    g_cols = head_dim // group_size
    vals_per_word = 32 // bits
    q_mask = (1 << bits) - 1

    header = (
        _METAL_HEADER
        + f"constant constexpr uint HEAD_DIM = {head_dim}u;\n"
        + f"constant constexpr uint W_COLS = {w_cols}u;\n"
        + f"constant constexpr uint G_COLS = {g_cols}u;\n"
        + f"constant constexpr uint BITS = {bits}u;\n"
        + f"constant constexpr uint GROUP_SIZE = {group_size}u;\n"
        + f"constant constexpr uint VALS_PER_WORD = {vals_per_word}u;\n"
        + f"constant constexpr uint Q_MASK = {q_mask}u;\n"
    )
    source = """
        const size_t n_rows = (size_t)meta[0];
        const size_t total = n_rows * (size_t)HEAD_DIM;
        const size_t stride = (size_t)threads_per_grid.x;
        for (size_t idx = (size_t)thread_position_in_grid.x; idx < total; idx += stride) {
            const size_t row = idx / (size_t)HEAD_DIM;
            const uint col = uint(idx - row * (size_t)HEAD_DIM);
            const uint word_idx = col / VALS_PER_WORD;
            const uint shift = (col - word_idx * VALS_PER_WORD) * BITS;
            const uint word = w[row * (size_t)W_COLS + word_idx];
            const uint q = (word >> shift) & Q_MASK;
            const uint g = col / GROUP_SIZE;
            const SrcT sc = as_type<SrcT>(s[row * (size_t)G_COLS + g]);
            const SrcT bi = as_type<SrcT>(b[row * (size_t)G_COLS + g]);
            const SrcT deq = static_cast<SrcT>(float(q) * float(sc) + float(bi));
            out[idx] = static_cast<OutT>(deq);
        }
    """
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_ple_deq_d{head_dim}_b{bits}_g{group_size}_"
            f"{_dtype_tag(src_dtype)}_{_dtype_tag(out_dtype)}"
        ),
        input_names=["w", "s", "b", "meta"],
        output_names=["out"],
        header=header,
        source=source,
    )


def metal_dequantize_ple_rows(
    w: mx.array,
    s: mx.array,
    b: mx.array,
    *,
    bits: int,
    group_size: int,
    out_shape: tuple[int, ...],
    src_dtype: mx.Dtype = mx.bfloat16,
    out_dtype: Optional[mx.Dtype] = None,
) -> mx.array:
    """Single-launch Metal dequantize + reshape for PLE rows.

    Accepts raw ``uint32`` ``w`` and raw ``uint16`` (or ``bfloat16``/``float16``)
    ``s`` and ``b`` directly without intermediate ``.view()`` dispatches, and
    writes directly into ``out_shape`` (typically ``(B, S, ple_embed_dim)``).
    Clamps grid threadgroups strictly ``<= 65,535`` with 64-bit ``size_t``
    indexing, matching ``mx.dequantize(...).astype(out_dtype).reshape(out_shape)``
    bit-for-bit.
    """

    bits_i = int(bits)
    gs = int(group_size)
    if bits_i not in (2, 4, 8):
        raise ValueError(f"Unsupported bits={bits_i}; expected one of (2, 4, 8)")
    if src_dtype not in _SUPPORTED_OUT_DTYPES:
        raise ValueError(f"Unsupported src_dtype={src_dtype}")
    tgt_dt = src_dtype if out_dtype is None else out_dtype
    if tgt_dt not in _SUPPORTED_OUT_DTYPES:
        raise ValueError(f"Unsupported out_dtype={tgt_dt}")
    if w.ndim != 2:
        raise ValueError(f"w must be 2-D [rows, w_cols], got {tuple(w.shape)}")

    n_rows = int(w.shape[0])
    head_dim = (int(w.shape[1]) * 32) // bits_i
    total = n_rows * head_dim
    if total == 0:
        return mx.zeros(out_shape, dtype=tgt_dt)

    s_u16 = s if s.dtype == mx.uint16 else s.view(mx.uint16)
    b_u16 = b if b.dtype == mx.uint16 else b.view(mx.uint16)
    kernel = _dequantize_ple_kernel(head_dim, bits_i, gs, src_dtype, tgt_dt)
    tg = min(256, max(32, ((total + 31) // 32) * 32))
    tgs_x = min((total + tg - 1) // tg, MAX_METAL_GRID_TGS)
    grid_x = tgs_x * tg
    (out,) = kernel(
        inputs=[
            mx.contiguous(w),
            mx.contiguous(s_u16),
            mx.contiguous(b_u16),
            mx.array([n_rows], dtype=mx.uint32),
        ],
        template=[("SrcT", src_dtype), ("OutT", tgt_dt)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[tuple(int(x) for x in out_shape)],
        output_dtypes=[tgt_dt],
    )
    return out


def _sidecar_src_tag(sidecar: Any, bits: int) -> str:
    key = "weight" if int(bits) == 0 else "scales"
    sidecar_maps = getattr(sidecar, "_maps", None)
    if sidecar_maps is not None and key in sidecar_maps and len(sidecar_maps[key]) >= 2:
        return str(sidecar_maps[key][1])
    seg_table = getattr(sidecar, "_segmented_table", None)
    if seg_table is not None and key in getattr(seg_table, "segments_by_map", {}):
        seg0 = seg_table.segments_by_map[key][0]
        return str(getattr(seg0, "dtype_tag", "BF16"))
    return str(getattr(sidecar, "dtype_tag", "BF16"))


def fast_sidecar_gather_rows(
    sidecar: Any,
    flat: np.ndarray,
    *,
    out_shape: Optional[tuple[int, ...]] = None,
    out_dtype: Optional[mx.Dtype] = None,
    dequant_backend: str = "auto",
    hot_cache: Optional[FlatPLEHotCache] = None,
    verify_revision: bool = False,
) -> mx.array:
    """Gather + dequantize ``flat`` rows from a ``_SidecarGather`` with minimal overhead.

    ``dequant_backend``:
      * ``"cpu"``: vectorized NumPy LUT dequantize + zero-launch ``mx.array(...).view()``
        (fastest for tiny decode calls ``rows <= 128``, especially standalone).
      * ``"metal"``: direct memmap gather + single-launch fused Metal dequantize
        directly into ``out_shape`` (fastest inside a GPU forward pipeline).
      * ``"auto"``: ``"cpu"`` for ``rows <= 128`` (zero GPU command-buffer overhead),
        ``"metal"`` when Metal GPU is available for larger batches.
    """

    t0_ns = _perf_counter_ns()
    flat_arr = np.asarray(flat, dtype=np.int64).reshape(-1)
    bits = int(sidecar.bits)
    do_verify = bool(verify_revision or getattr(sidecar, "_verify_revision_on_gather", False))
    native_ssd = getattr(sidecar, "_native_ssd", None)
    use_direct_native_mlx = (
        native_ssd is not None
        and not getattr(sidecar, "_use_segmented_gather", False)
        and bits in (0, 2, 4, 8)
        and int(flat_arr.size) <= 512
        and str(dequant_backend).strip().lower() in ("auto", "cpu")
        and callable(getattr(native_ssd, "gather_dequant_mlx_sync", None))
        and not getattr(native_ssd, "closed", False)
        and (
            hot_cache is None
            or (
                hot_cache is getattr(sidecar, "_flat_hot", None)
                and int(getattr(native_ssd, "hot_cache_slots", 0) or 0) > 0
            )
        )
    )
    if use_direct_native_mlx:
        if do_verify:
            seg_table = getattr(sidecar, "_segmented_table", None)
            if seg_table is not None:
                seg_table.verify_revisions()
        src_tag_n = _sidecar_src_tag(sidecar, bits)
        if src_tag_n in ("BF16", "F16"):
            src_dt_n = mx.bfloat16 if src_tag_n == "BF16" else mx.float16
            tgt_dt_n = src_dt_n if out_dtype is None else out_dtype
            dt_str = (
                "bfloat16"
                if tgt_dt_n == mx.bfloat16
                else ("float16" if tgt_dt_n == mx.float16 else None)
            )
            if dt_str is not None:
                flat_c = np.ascontiguousarray(flat_arr, dtype=np.int64)
                try:
                    arr = native_ssd.gather_dequant_mlx_sync(flat_c, dt_str)
                except IndexError:
                    raise
                except Exception as exc:
                    from mtplx.ple_row_gather import _record_native_decline

                    _record_native_decline("fast_decode_dequant_mlx_error", repr(exc))
                else:
                    if hasattr(sidecar, "native_gathers"):
                        try:
                            sidecar.native_gathers += 1
                        except Exception:
                            pass
                    _PLE_FAST_DECODE_TELEMETRY.record(
                        sidecar,
                        int(flat_arr.size),
                        _perf_counter_ns() - t0_ns,
                        direct_native_mlx=True,
                    )
                    return arr if out_shape is None else arr.reshape(out_shape)
    names = ("weight",) if bits == 0 else ("weight", "scales", "biases")
    mats = fast_gather_sidecar_rows_np(
        sidecar,
        flat_arr,
        names=names,
        hot_cache=hot_cache,
        verify_revision=verify_revision,
    )

    src_tag = _sidecar_src_tag(sidecar, bits)
    src_dt = mx.bfloat16 if src_tag == "BF16" else mx.float16
    tgt_dt = src_dt if out_dtype is None else out_dtype

    if bits == 0:
        head_dim = int(mats["weight"].shape[1])
        shape = (int(flat_arr.size), head_dim) if out_shape is None else out_shape
        out_u16, res_dt = cpu_dequantize_ple_rows_np(
            mats["weight"],
            None,
            None,
            bits=0,
            group_size=1,
            dtype_tag=src_tag,
            out_dtype=tgt_dt,
        )
        out_arr = mx.array(out_u16.reshape(shape)).view(res_dt)
        _PLE_FAST_DECODE_TELEMETRY.record(
            sidecar,
            int(flat_arr.size),
            _perf_counter_ns() - t0_ns,
            direct_native_mlx=False,
        )
        return out_arr

    head_dim = (int(mats["weight"].shape[1]) * 32) // bits
    shape = (int(flat_arr.size), head_dim) if out_shape is None else out_shape

    backend = str(dequant_backend).strip().lower()
    if backend == "auto":
        use_metal = (
            int(flat_arr.size) > 128
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
            and bits in (2, 4, 8)
            and tgt_dt in _SUPPORTED_OUT_DTYPES
        )
    elif backend == "metal":
        use_metal = (
            mx.metal.is_available()
            and mx.default_device() == mx.gpu
            and bits in (2, 4, 8)
            and tgt_dt in _SUPPORTED_OUT_DTYPES
        )
    elif backend == "cpu":
        use_metal = False
    else:
        raise ValueError(f"Unknown dequant_backend={dequant_backend!r}; expected 'auto', 'cpu', or 'metal'")

    if use_metal:
        out_arr = metal_dequantize_ple_rows(
            mx.array(mats["weight"]),
            mx.array(mats["scales"]),
            mx.array(mats["biases"]),
            bits=bits,
            group_size=int(sidecar.group_size),
            out_shape=shape,
            src_dtype=src_dt,
            out_dtype=tgt_dt,
        )
        _PLE_FAST_DECODE_TELEMETRY.record(
            sidecar,
            int(flat_arr.size),
            _perf_counter_ns() - t0_ns,
            direct_native_mlx=False,
        )
        return out_arr

    out_u16, res_dt = cpu_dequantize_ple_rows_np(
        mats["weight"],
        mats["scales"],
        mats["biases"],
        bits=bits,
        group_size=int(sidecar.group_size),
        dtype_tag=src_tag,
        out_dtype=tgt_dt,
    )
    out_arr = mx.array(out_u16.reshape(shape)).view(res_dt)
    _PLE_FAST_DECODE_TELEMETRY.record(
        sidecar,
        int(flat_arr.size),
        _perf_counter_ns() - t0_ns,
        direct_native_mlx=False,
    )
    return out_arr


def _embedding_host_consts(
    ple_embedding: Any,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
    cached = getattr(ple_embedding, "_fast_ple_consts_cache", None)
    if cached is not None:
        return cached
    mult, sizes, offs = ple_embedding._np_consts()
    entry = (tuple(int(x) for x in mult.tolist()), sizes, offs)
    try:
        object.__setattr__(ple_embedding, "_fast_ple_consts_cache", entry)
    except (AttributeError, TypeError):
        pass
    return entry


def _lookup_ctx_ring(ple_embedding: Any, cached_slot: Any) -> Optional[np.ndarray]:
    with _CTX_RING_LOCK:
        ring = getattr(ple_embedding, "_fast_ple_ctx_ring", None)
        if ring is None:
            return None
        entry = ring.get(id(cached_slot))
        if entry is not None and entry[0] is cached_slot:
            ring.move_to_end(id(cached_slot))
            return entry[1]
        return None


def _store_ctx_ring(ple_embedding: Any, slot_mx: Any, hist_np: np.ndarray) -> None:
    ro = hist_np.copy()
    ro.flags.writeable = False
    with _CTX_RING_LOCK:
        ring = getattr(ple_embedding, "_fast_ple_ctx_ring", None)
        if ring is None:
            ring = OrderedDict()
            try:
                object.__setattr__(ple_embedding, "_fast_ple_ctx_ring", ring)
            except (AttributeError, TypeError):
                return
        key = id(slot_mx)
        ring[key] = (slot_mx, ro)
        ring.move_to_end(key)
        while len(ring) > _CTX_RING_CAPACITY:
            ring.popitem(last=False)


def fast_decode_ple_gather(
    ple_embedding: Any,
    input_ids: mx.array | np.ndarray,
    cache: Optional[Any],
    state_idx: int,
    *,
    out_dtype: Optional[mx.Dtype] = None,
    dequant_backend: str = "auto",
    hot_cache: Optional[FlatPLEHotCache] = None,
    max_seq_len: int = DEFAULT_MAX_FAST_SEQ_LEN,
    max_rows: Optional[int] = None,
    allow_batched: bool = False,
    verify_revision: bool = False,
) -> Optional[mx.array]:
    """Fast Class-A bit-exact decode/verify gather for ``NGramEmbedding``.

    Returns the ``[B, S, ple_embed_dim]`` embedding and updates ``cache[state_idx]``
    identically to ``NGramEmbedding.__call__``, or returns ``None`` when the
    call falls outside the small decode/verify envelope (or has no sidecar),
    signalling the caller to use the standard path.
    """

    sidecar = getattr(ple_embedding.ngram_embedding, "_sidecar", None)
    if sidecar is None:
        return None

    ids_np = np.asarray(input_ids, dtype=np.int64)
    if ids_np.ndim != 2:
        return None
    B, S = int(ids_np.shape[0]), int(ids_np.shape[1])
    eff_max_rows = (
        int(max_rows)
        if max_rows is not None
        else (DEFAULT_MAX_BATCH_FAST_ROWS if allow_batched else DEFAULT_MAX_FAST_ROWS)
    )
    if allow_batched:
        eligible = ple_fast_decode_batched_eligible(
            B,
            S,
            int(ple_embedding.ngram_heads),
            max_seq_len=max_seq_len,
            max_rows=eff_max_rows,
        )
    else:
        eligible = ple_fast_decode_eligible(
            B,
            S,
            int(ple_embedding.ngram_heads),
            max_seq_len=max_seq_len,
            max_rows=eff_max_rows,
        )
    if not eligible:
        return None

    if cache is not None and cache[state_idx] is not None:
        cached_slot = cache[state_idx]
        ring_hit = _lookup_ctx_ring(ple_embedding, cached_slot)
        if ring_hit is not None:
            prev_np = ring_hit
        else:
            prev_np = np.asarray(cached_slot, dtype=np.int64)
    else:
        prev_np = np.full(
            (B, int(ple_embedding.context_len)),
            int(ple_embedding.eos_id),
            dtype=np.int64,
        )

    mult_t, sizes, offs = _embedding_host_consts(ple_embedding)
    rows, new_hist = fast_ngram_rows_np(
        ids_np,
        prev_np,
        mult=mult_t,
        sizes=sizes,
        offs=offs,
        eos=int(ple_embedding.eos_id),
        ngram_size=int(ple_embedding.ngram_size),
        heads_per_ngram=int(ple_embedding.heads_per_ngram),
    )

    if cache is not None:
        new_hist_mx = mx.array(new_hist)
        cache[state_idx] = new_hist_mx
        _store_ctx_ring(ple_embedding, new_hist_mx, new_hist)

    flat = rows.reshape(-1)
    head_dim = int(ple_embedding.ngram_embedding.dim)
    ple_embed_dim = int(ple_embedding.ngram_heads) * head_dim
    return fast_sidecar_gather_rows(
        sidecar,
        flat,
        out_shape=(B, S, ple_embed_dim),
        out_dtype=out_dtype,
        dequant_backend=dequant_backend,
        hot_cache=hot_cache,
        verify_revision=verify_revision,
    )


# ---------------------------------------------------------------------------
# Fused decode/verify PLELayer post-gather Metal kernels (B = 1..16, M = 1..16)
# ---------------------------------------------------------------------------
#
# After key_proj(emb) and value_proj(emb), PLELayer.__call__ executes:
#   1. norm_key(key)                  [GroupedRMSNorm, 2 dispatches]
#   2. norm_query(hidden)             [GroupedRMSNorm, 2 dispatches]
#   3. gate = (key*query).sum(-1) / sqrt(H)
#   4. gate = sqrt(max(|gate|, 1e-6)) * sign(gate)
#   5. gated = value * sigmoid(gate)  [attention_gate]
#   6. norm_conv(gated)               [GroupedRMSNorm, 2 dispatches]
#   7. _short_conv(normed, cache)     [concat + slice + conv1d + slice + silu]
#   8. gated + conv_out               [residual add]
#
# The two Metal kernels below fuse steps 1-6 into Launch 1 and steps 7-8
# (including conv-state update) into Launch 2 — collapsing ~17 dispatches into
# 2 launches for single-user or batched decode/verify windows (B=1..16, S=1..16).


_EXACT_SIGMOID_HELPER = """
template <typename T>
inline T mtplx_exact_sigmoid(T v) {
    const T one = static_cast<T>(1.0f);
    const T yv = one / (one + static_cast<T>(metal::precise::exp(metal::abs(float(v)))));
    return (v < static_cast<T>(0.0f)) ? yv : (one - yv);
}
"""


@lru_cache(maxsize=32)
def _ple_norm_gate_norm_kernel(
    hc_count: int,
    hidden_size: int,
    eps: float,
    dtype: mx.Dtype,
    max_tg_threads: int = 512,
):
    inv_sqrt_h = 1.0 / math.sqrt(float(hidden_size))
    # Match MLX rms_single_row logical reduction geometry (up to 512 logical
    # lanes, N_READS=4 contiguous elements/lane), while clamping physical launch
    # width to <= 256 threads on M1/M2 (Apple7/Apple8 register pressure) and
    # <= 512 on M3+. Virtual simdgroup passes keep FP32/FP16 sums bit-identical
    # between 256-thread and 512-thread launches.
    logical_tg = min(512, max(32, ((hidden_size + 127) // 128) * 32))
    logical_sg = logical_tg // 32
    cap = max(32, min(512, (int(max_tg_threads) // 32) * 32))
    tg_threads = min(cap, logical_tg)
    num_sg = tg_threads // 32
    header = (
        _METAL_HEADER
        + _EXACT_SIGMOID_HELPER
        + f"constant constexpr uint HC = {hc_count}u;\n"
        + f"constant constexpr uint H = {hidden_size}u;\n"
        + f"constant constexpr float RMS_EPS = {float(eps)!r}f;\n"
        + f"constant constexpr float INV_SQRT_H = {float(inv_sqrt_h)!r}f;\n"
        + f"constant constexpr uint LOGICAL_TG = {logical_tg}u;\n"
        + f"constant constexpr uint LOGICAL_SG = {logical_sg}u;\n"
        + f"constant constexpr uint TG_THREADS = {tg_threads}u;\n"
        + f"constant constexpr uint NUM_SG = {num_sg}u;\n"
        + "constant constexpr uint N_READS = 4u;\n"
    )
    source = """
        const uint unit = threadgroup_position_in_grid.x;
        const uint batch = threadgroup_position_in_grid.y;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint S_ROWS = hidden_in_shape[1];
        const uint s = unit / HC;
        const uint g = unit - s * HC;
        const size_t seq_idx = (size_t)batch * S_ROWS + s;
        const size_t group_off = (seq_idx * HC + g) * H;
        const size_t val_off = seq_idx * H;
        const size_t w_off = (size_t)g * H;

        threadgroup float tg_k[32];
        threadgroup float tg_q[32];
        threadgroup float tg_scalars[4];

        // Pass 1: exact rms_single_row statistics (N_READS=4 contiguous/logical lane)
        // for key & hidden, preserving the 512-lane reduction tree at 256 threads.
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
            tg_q[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * NUM_SG < LOGICAL_SG; ++pass) {
            const uint lsg = pass * NUM_SG + sg;
            float sum_k = 0.0f;
            float sum_q = 0.0f;
            if (lsg < LOGICAL_SG) {
                const uint lt = lsg * 32u + lane;
                for (uint r = 0u; r < H; r += LOGICAL_TG * N_READS) {
                    const uint base = r + lt * N_READS;
                    #pragma unroll
                    for (uint i = 0u; i < N_READS; ++i) {
                        const uint d = base + i;
                        if (d < H) {
                            const float kv = float(key_in[group_off + d]);
                            const float qv = float(hidden_in[group_off + d]);
                            sum_k += kv * kv;
                            sum_q += qv * qv;
                        }
                    }
                }
            }
            sum_k = simd_sum(sum_k);
            sum_q = simd_sum(sum_q);
            if (lane == 0u && lsg < LOGICAL_SG) {
                tg_k[lsg] = sum_k;
                tg_q[lsg] = sum_q;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float rk = simd_sum(tg_k[lane]);
            const float rq = simd_sum(tg_q[lane]);
            if (lane == 0u) {
                tg_scalars[0] = metal::precise::rsqrt(rk / float(H) + RMS_EPS);
                tg_scalars[1] = metal::precise::rsqrt(rq / float(H) + RMS_EPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_k = tg_scalars[0];
        const float inv_q = tg_scalars[1];

        // Pass 2: GroupedRMSNorm(key) * GroupedRMSNorm(hidden) dot product,
        // preserving the logical 512-lane reduction tree.
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * NUM_SG < LOGICAL_SG; ++pass) {
            const uint lsg = pass * NUM_SG + sg;
            float dot = 0.0f;
            if (lsg < LOGICAL_SG) {
                const uint lt = lsg * 32u + lane;
                for (uint r = 0u; r < H; r += LOGICAL_TG * N_READS) {
                    const uint base = r + lt * N_READS;
                    #pragma unroll
                    for (uint i = 0u; i < N_READS; ++i) {
                        const uint d = base + i;
                        if (d < H) {
                            const T nk = static_cast<T>(float(key_in[group_off + d]) * inv_k) * norm_key_w[w_off + d];
                            const T nq = static_cast<T>(float(hidden_in[group_off + d]) * inv_q) * norm_query_w[w_off + d];
                            const T prod = nk * nq;
                            dot += float(prod);
                        }
                    }
                }
            }
            dot = simd_sum(dot);
            if (lane == 0u && lsg < LOGICAL_SG) {
                tg_k[lsg] = dot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float rd = simd_sum(tg_k[lane]);
            if (lane == 0u) {
                const T dot_t = static_cast<T>(rd);
                const T g0 = static_cast<T>(float(dot_t) * INV_SQRT_H);
                const float gf = float(g0);
                const T mag_t = static_cast<T>(metal::sqrt(metal::max(metal::abs(gf), 1e-6f)));
                const T sgn_t = (gf > 0.0f) ? static_cast<T>(1.0f) : ((gf < 0.0f) ? static_cast<T>(-1.0f) : static_cast<T>(0.0f));
                const T g_shaped = mag_t * sgn_t;
                const T sig = mtplx_exact_sigmoid(g_shaped);
                tg_scalars[2] = float(sig);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const T sig_t = static_cast<T>(tg_scalars[2]);
        if (tid == 0u) {
            gate_sig_out[seq_idx * HC + g] = sig_t;
        }

        // Pass 3: exact rms_single_row sum for norm_conv(value * sig_t),
        // preserving the logical 512-lane reduction tree without DRAM spill.
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pass = 0u; pass * NUM_SG < LOGICAL_SG; ++pass) {
            const uint lsg = pass * NUM_SG + sg;
            float sum_c = 0.0f;
            if (lsg < LOGICAL_SG) {
                const uint lt = lsg * 32u + lane;
                for (uint r = 0u; r < H; r += LOGICAL_TG * N_READS) {
                    const uint base = r + lt * N_READS;
                    #pragma unroll
                    for (uint i = 0u; i < N_READS; ++i) {
                        const uint d = base + i;
                        if (d < H) {
                            const T gv = value_in[val_off + d] * sig_t;
                            const float gf = float(gv);
                            sum_c += gf * gf;
                        }
                    }
                }
            }
            sum_c = simd_sum(sum_c);
            if (lane == 0u && lsg < LOGICAL_SG) {
                tg_k[lsg] = sum_c;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float rc = simd_sum(tg_k[lane]);
            if (lane == 0u) {
                tg_scalars[3] = metal::precise::rsqrt(rc / float(H) + RMS_EPS);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_c = tg_scalars[3];

        // Pass 4: normed_gated = GroupedRMSNorm(value * sig_t) * norm_conv_w
        // (recomputes value_in * sig_t identically in registers; zero [B,S,C] read/write).
        for (uint r = 0u; r < H; r += TG_THREADS * N_READS) {
            const uint base = r + tid * N_READS;
            #pragma unroll
            for (uint i = 0u; i < N_READS; ++i) {
                const uint d = base + i;
                if (d < H) {
                    const T gv = value_in[val_off + d] * sig_t;
                    normed_out[group_off + d] =
                        static_cast<T>(float(gv) * inv_c) * norm_conv_w[w_off + d];
                }
            }
        }
    """
    return (
        mx.fast.metal_kernel(
            name=(
                f"mtplx_ple_norm_gate_norm_hc{hc_count}_h{hidden_size}_"
                f"tg{tg_threads}_{_dtype_tag(dtype)}"
            ),
            input_names=[
                "key_in",
                "value_in",
                "hidden_in",
                "norm_key_w",
                "norm_query_w",
                "norm_conv_w",
            ],
            output_names=["gate_sig_out", "normed_out"],
            header=header,
            source=source,
        ),
        tg_threads,
    )


@lru_cache(maxsize=32)
def _ple_conv_silu_add_kernel(
    hc_count: int,
    hidden_size: int,
    seq_len: int,
    kernel_size: int,
    dilation: int,
    dtype: mx.Dtype,
):
    channels = hc_count * hidden_size
    state_len = (kernel_size - 1) * dilation
    header = (
        _METAL_HEADER
        + _EXACT_SIGMOID_HELPER
        + f"constant constexpr uint HC = {hc_count}u;\n"
        + f"constant constexpr uint H = {hidden_size}u;\n"
        + f"constant constexpr uint C = {channels}u;\n"
        + f"constant constexpr uint S = {seq_len}u;\n"
        + f"constant constexpr uint K = {kernel_size}u;\n"
        + f"constant constexpr uint DILATION = {dilation}u;\n"
        + f"constant constexpr uint STATE_LEN = {state_len}u;\n"
    )
    source = """
        const uint c = thread_position_in_grid.x;
        const uint batch = thread_position_in_grid.y;
        if (c >= C) return;

        const uint g = c / H;
        const uint h_col = c - g * H;
        const size_t state_base = (size_t)batch * STATE_LEN * C;
        const size_t seq_base = (size_t)batch * S * C;
        const size_t val_base = (size_t)batch * S * H + h_col;
        const size_t sig_base = (size_t)batch * S * HC + g;

        float w[K];
        for (uint k = 0u; k < K; ++k) {
            w[k] = float(conv_weight[(size_t)c * K + k]);
        }

        // Compute dilated depthwise conv1d + silu + bit-exact inline (value * gate_sig) add.
        for (uint s = 0u; s < S; ++s) {
            const uint win_pos = STATE_LEN + s;
            float acc = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const uint tap = win_pos - (K - 1u - k) * DILATION;
                const T xval = (tap < STATE_LEN)
                    ? conv_state[state_base + (size_t)tap * C + c]
                    : normed_in[seq_base + (size_t)(tap - STATE_LEN) * C + c];
                acc += float(xval) * w[k];
            }
            const T conv_t = static_cast<T>(acc);
            const T silu_t = conv_t * mtplx_exact_sigmoid(conv_t);
            const T gv = value_in[val_base + (size_t)s * H] * gate_sig_in[sig_base + (size_t)s * HC];
            out[seq_base + (size_t)s * C + c] = gv + silu_t;
        }

        // Write updated trailing conv state [B, STATE_LEN, C].
        for (uint j = 0u; j < STATE_LEN; ++j) {
            const uint src = S + j;
            new_state[state_base + (size_t)j * C + c] = (src < STATE_LEN)
                ? conv_state[state_base + (size_t)src * C + c]
                : normed_in[seq_base + (size_t)(src - STATE_LEN) * C + c];
        }
    """
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_ple_conv_silu_add_hc{hc_count}_h{hidden_size}_s{seq_len}_"
            f"k{kernel_size}_d{dilation}_{_dtype_tag(dtype)}"
        ),
        input_names=["conv_state", "normed_in", "value_in", "gate_sig_in", "conv_weight"],
        output_names=["out", "new_state"],
        header=header,
        source=source,
    )


def fused_ple_post_gather(
    key: mx.array,
    value: mx.array,
    hidden: mx.array,
    *,
    norm_key_weight: mx.array,
    norm_query_weight: mx.array,
    norm_conv_weight: mx.array,
    conv_weight: mx.array,
    conv_state: Optional[mx.array],
    hc_count: int,
    hidden_size: int,
    conv_kernel_size: int = 4,
    conv_dilation: int = 3,
    eps: float = 1e-6,
) -> tuple[mx.array, mx.array]:
    """2-launch Metal fusion of ``PLELayer``'s post-projection norm/gate/conv chain.

    Supports both single-sequence (``B=1``) and concurrent batched (``B=1..64``)
    decode/verify steps:
      * ``key``: ``[B, S, hc_count * hidden_size]`` (output of ``key_proj(emb)``)
      * ``value``: ``[B, S, hidden_size]`` (output of ``value_proj(emb)``)
      * ``hidden``: ``[B, S, hc_count * hidden_size]``
      * ``conv_state``: ``[B, (K-1)*dilation, hc_count * hidden_size]`` or ``None``

    Returns ``(ple_out, new_conv_state)`` with identical shapes and dtypes to
    ``PLELayer.__call__`` + ``cache[CONV_IDX]``.  Fully static-shape and
    ``mx.compile`` / ``ReplaySite`` compatible.
    """

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("fused_ple_post_gather requires an available Metal GPU")
    dtype = hidden.dtype
    if dtype not in _SUPPORTED_OUT_DTYPES:
        raise TypeError(f"fused_ple_post_gather supports bf16/fp16, got {dtype}")
    if hidden.ndim != 3 or int(hidden.shape[0]) < 1:
        raise ValueError(f"hidden must have shape [B, S, C] with B >= 1, got {tuple(hidden.shape)}")

    B = int(hidden.shape[0])
    S = int(hidden.shape[1])
    C = int(hidden.shape[2])
    hc = int(hc_count)
    H = int(hidden_size)
    K = int(conv_kernel_size)
    dil = int(conv_dilation)
    if C != hc * H:
        raise ValueError(f"hidden last dim {C} != hc_count({hc}) * hidden_size({H})")
    if tuple(int(x) for x in key.shape) != (B, S, C):
        raise ValueError(f"key must have shape {(B, S, C)}, got {tuple(key.shape)}")
    if tuple(int(x) for x in value.shape) != (B, S, H):
        raise ValueError(f"value must have shape {(B, S, H)}, got {tuple(value.shape)}")

    state_len = (K - 1) * dil
    if conv_state is None:
        state_in = mx.zeros((B, state_len, C), dtype=dtype)
    else:
        if tuple(int(x) for x in conv_state.shape) != (B, state_len, C):
            raise ValueError(
                f"conv_state must have shape {(B, state_len, C)}, got {tuple(conv_state.shape)}"
            )
        state_in = conv_state.astype(dtype) if conv_state.dtype != dtype else conv_state

    k_in = key.astype(dtype) if key.dtype != dtype else key
    v_in = value.astype(dtype) if value.dtype != dtype else value
    nkw = norm_key_weight.astype(dtype) if norm_key_weight.dtype != dtype else norm_key_weight
    nqw = norm_query_weight.astype(dtype) if norm_query_weight.dtype != dtype else norm_query_weight
    ncw = norm_conv_weight.astype(dtype) if norm_conv_weight.dtype != dtype else norm_conv_weight
    cw = conv_weight.astype(dtype) if conv_weight.dtype != dtype else conv_weight

    from .hc_prefill import device_high_register_threadgroup_cap

    max_tg = min(512, int(device_high_register_threadgroup_cap()))
    k1, k1_tg = _ple_norm_gate_norm_kernel(hc, H, float(eps), dtype, max_tg_threads=max_tg)
    if S * hc > MAX_METAL_GRID_TGS or B > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"fused_ple_post_gather grid {(S * hc, B, 1)} exceeds Metal 65,535 threadgroup limit"
        )
    v_contig = mx.contiguous(v_in)
    gate_sig, normed_gated = k1(
        inputs=[
            mx.contiguous(k_in),
            v_contig,
            mx.contiguous(hidden),
            mx.contiguous(nkw),
            mx.contiguous(nqw),
            mx.contiguous(ncw),
        ],
        template=[("T", dtype)],
        grid=(S * hc * k1_tg, B, 1),
        threadgroup=(k1_tg, 1, 1),
        output_shapes=[(B, S, hc), (B, S, C)],
        output_dtypes=[dtype, dtype],
    )

    k2 = _ple_conv_silu_add_kernel(hc, H, S, K, dil, dtype)
    tgs_c = (C + 255) // 256
    if tgs_c > MAX_METAL_GRID_TGS or B > MAX_METAL_GRID_TGS:
        raise ValueError(
            f"fused_ple_post_gather conv grid {(tgs_c, B, 1)} exceeds Metal 65,535 limit"
        )
    out, new_state = k2(
        inputs=[
            mx.contiguous(state_in),
            normed_gated,
            v_contig,
            gate_sig,
            mx.contiguous(cw.reshape(C, K)),
        ],
        template=[("T", dtype)],
        grid=(tgs_c * 256, B, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(B, S, C), (B, state_len, C)],
        output_dtypes=[dtype, dtype],
    )
    return out, new_state


def fast_decode_ple_layer(
    ple_layer: Any,
    hidden: mx.array,
    input_ids: mx.array | np.ndarray,
    cache: Optional[Any],
    *,
    dequant_backend: str = "auto",
    hot_cache: Optional[FlatPLEHotCache] = None,
    verify_revision: bool = False,
) -> mx.array:
    """Fast end-to-end decode/verify execution of ``PLELayer`` (``B = 1..16, M = 1..16``).

    Combines :func:`fast_decode_ple_gather` with :func:`fused_ple_post_gather`.
    Falls back cleanly to ``ple_layer(hidden, input_ids, cache)`` if outside
    the decode/verify envelope or unsupported dtype/layout.
    """

    if (
        hidden.ndim != 3
        or not (1 <= int(hidden.shape[0]) <= 16)
        or hidden.dtype not in _SUPPORTED_OUT_DTYPES
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
    ):
        return ple_layer(hidden, input_ids, cache)

    emb = fast_decode_ple_gather(
        ple_layer.ple_embedding,
        input_ids,
        cache,
        ple_layer.NGRAM_IDX,
        out_dtype=hidden.dtype,
        dequant_backend=dequant_backend,
        hot_cache=hot_cache,
        allow_batched=True,
        verify_revision=verify_revision,
    )
    if emb is None:
        return ple_layer(hidden, input_ids, cache)

    key = ple_layer.key_proj(emb)
    value = ple_layer.value_proj(emb)
    conv_state = None if cache is None else cache[ple_layer.CONV_IDX]
    out, new_state = fused_ple_post_gather(
        key,
        value,
        hidden,
        norm_key_weight=ple_layer.norm_key.weight,
        norm_query_weight=ple_layer.norm_query.weight,
        norm_conv_weight=ple_layer.norm_conv.weight,
        conv_weight=ple_layer.conv_weight,
        conv_state=conv_state,
        hc_count=int(ple_layer.hc_count),
        hidden_size=int(ple_layer.hidden_size),
        conv_kernel_size=int(ple_layer.conv_kernel_size),
        conv_dilation=int(ple_layer.conv_dilation),
        eps=float(ple_layer.norm_key.eps),
    )
    if cache is not None:
        cache[ple_layer.CONV_IDX] = new_state
    return out


def ple_dispatch_geometry(
    *,
    batch_size: int,
    seq_len: int,
    ngram_heads: int = 16,
    head_dim: int = 128,
    hc_count: int = 4,
    hidden_size: int = 2048,
    bits: int = 4,
    group_size: int = 32,
    hot_cache_rows: int = 16384,
) -> dict[str, Any]:
    """Pure-arithmetic Metal dispatch & memory-footprint audit for PLE decode/verify."""

    b = int(batch_size)
    s = int(seq_len)
    h = int(ngram_heads)
    d = int(head_dim)
    hc = int(hc_count)
    hs = int(hidden_size)
    c = hc * hs
    n_rows = b * s * h
    total_elems = n_rows * d

    deq_tg = min(256, max(32, ((max(1, total_elems) + 31) // 32) * 32))
    deq_tgs_x = min((total_elems + deq_tg - 1) // deq_tg, MAX_METAL_GRID_TGS) if total_elems > 0 else 0
    k1_tgs = (s * hc, b, 1)
    k2_tgs = ((c + 255) // 256, b, 1)
    max_tg = max(deq_tgs_x, *k1_tgs, *k2_tgs)

    cap = 1 << max(1, (max(1, int(hot_cache_rows)) - 1).bit_length())
    if int(bits) == 0:
        row_bytes = d * 2
    else:
        w_cols = (d * int(bits)) // 32
        g_cols = d // int(group_size)
        row_bytes = w_cols * 4 + g_cols * 2 * 2
    hot_cache_bytes = cap * (8 + row_bytes)

    return {
        "batch_size": b,
        "seq_len": s,
        "n_rows": n_rows,
        "total_dequant_elems": total_elems,
        "dequant_tgs": (deq_tgs_x, 1, 1),
        "norm_gate_norm_tgs": k1_tgs,
        "conv_silu_add_tgs": k2_tgs,
        "max_grid_dim_tgs": max_tg,
        "within_metal_grid_limit": max_tg <= MAX_METAL_GRID_TGS,
        "uses_size_t_offsets": True,
        "batched_eligible": ple_fast_decode_batched_eligible(b, s, h),
        "hot_cache_capacity_rows": cap,
        "hot_cache_fixed_bytes": hot_cache_bytes,
    }
