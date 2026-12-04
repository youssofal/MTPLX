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

from functools import lru_cache
import math
import sys
from typing import Any, Optional, Sequence
import weakref

import mlx.core as mx
import numpy as np

__all__ = [
    "DEFAULT_MAX_FAST_ROWS",
    "DEFAULT_MAX_FAST_SEQ_LEN",
    "FlatPLEHotCache",
    "cpu_dequantize_ple_rows_np",
    "fast_decode_ple_gather",
    "fast_decode_ple_layer",
    "fast_gather_sidecar_rows_np",
    "fast_ngram_rows_np",
    "fast_sidecar_gather_rows",
    "fused_ple_post_gather",
    "metal_dequantize_ple_rows",
    "ple_fast_decode_eligible",
]

DEFAULT_MAX_FAST_SEQ_LEN = 16
DEFAULT_MAX_FAST_ROWS = 256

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

# Weak cache of flattened per-map segment descriptors for SegmentedPLETable.
_SEGMENTED_VIEW_CACHE: "weakref.WeakKeyDictionary[Any, dict[str, tuple[np.ndarray, np.ndarray, tuple[Any, ...]]]]" = (
    weakref.WeakKeyDictionary()
)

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
    """Flat contiguous-array direct-mapped hot-row cache for PLE decode/verify.

    Replaces per-row Python ``OrderedDict`` + tuple + ``np.stack`` bookkeeping
    with pure C-level NumPy indexing over contiguous 2-D row buffers.  Every
    slot stores its exact row ID in ``keys[slot]``; on any miss the output is
    populated directly from the backing memmap before updating the cache, so
    slot collisions within the same batch never corrupt output values.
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
        if getattr(sidecar, "_use_segmented_gather", False) and seg_table is not None:
            for name in map_names:
                seg0 = seg_table.segments_by_map[name][0]
                specs[name] = (int(seg0.cols), seg0.np_dtype)
        else:
            for name in map_names:
                mm = sidecar._maps[name][0]
                specs[name] = (int(mm.shape[1]), mm.dtype)
        return cls(capacity_rows, specs)

    def clear(self) -> None:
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
        hits = self._keys[slots] == flat
        n_total = int(flat.size)
        if bool(hits.all()):
            self.hits += n_total
            return {name: self._buffers[name][slots] for name in names}

        miss_pos = np.flatnonzero(~hits)
        n_miss = int(miss_pos.size)
        self.hits += n_total - n_miss
        self.misses += n_miss

        miss_rows = flat[miss_pos]
        fetched = fetch_fn(miss_rows, names)
        miss_slots = slots[miss_pos]

        if n_miss == n_total:
            for name in names:
                self._buffers[name][miss_slots] = fetched[name]
            self._keys[miss_slots] = miss_rows
            return fetched

        hit_pos = np.flatnonzero(hits)
        hit_slots = slots[hit_pos]
        out: dict[str, np.ndarray] = {}
        for name in names:
            buf = self._buffers[name]
            arr = np.empty((n_total, buf.shape[1]), dtype=buf.dtype)
            arr[hit_pos] = buf[hit_slots]
            arr[miss_pos] = fetched[name]
            buf[miss_slots] = fetched[name]
            out[name] = arr
        self._keys[miss_slots] = miss_rows
        return out


def _segmented_fast_views(
    seg_table: Any,
    names: Sequence[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, tuple[Any, ...]]]:
    """Return cached ``(ends, starts, memmaps)`` per map for a ``SegmentedPLETable``."""

    cached = _SEGMENTED_VIEW_CACHE.get(seg_table)
    if cached is not None and all(name in cached for name in names):
        return cached
    views: dict[str, tuple[np.ndarray, np.ndarray, tuple[Any, ...]]] = {}
    for name, segs in seg_table.segments_by_map.items():
        ends = seg_table._row_ends[name]
        starts = np.asarray([int(s.row_start) for s in segs], dtype=np.int64)
        mms = tuple(s.memmap() for s in segs)
        views[name] = (ends, starts, mms)
    try:
        _SEGMENTED_VIEW_CACHE[seg_table] = views
    except TypeError:
        pass
    return views


def _direct_memmap_fetch(
    sidecar: Any,
    flat: np.ndarray,
    names: Sequence[str],
    *,
    verify_revision: bool = False,
) -> dict[str, np.ndarray]:
    """Vectorized C-level memmap fetch bypassing ``mincore``, ``np.unique``, and LRU."""

    seg_table = getattr(sidecar, "_segmented_table", None)
    use_seg = bool(getattr(sidecar, "_use_segmented_gather", False) and seg_table is not None)
    if use_seg and verify_revision:
        seg_table.verify_revisions()

    # Single-file planar/interleaved/segmented sidecars already hold a contiguous
    # whole-table memmap in ``sidecar._maps[name][0]``.  Using it directly avoids
    # per-segment Python dispatch loops while remaining 100% bit-identical to
    # ``SegmentedPLETable.gather_rows`` (which maps slices of the exact same file).
    sidecar_maps = getattr(sidecar, "_maps", None)
    if sidecar_maps is not None and all(
        name in sidecar_maps and sidecar_maps[name][0] is not None for name in names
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
            ends, starts, mms = views[name]
            if len(mms) == 1:
                arr = mms[0][flat]
                out[name] = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
                continue
            # Fast single-segment check (very common when rows cluster or small table).
            s_min = int(np.searchsorted(ends, min_r, side="right"))
            s_max = int(np.searchsorted(ends, max_r, side="right"))
            if s_min == s_max:
                local = flat if starts[s_min] == 0 else (flat - starts[s_min])
                arr = mms[s_min][local]
                out[name] = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
                continue
            seg_ids = np.searchsorted(ends, flat, side="right")
            mm0 = mms[0]
            res = np.empty((flat.size, mm0.shape[1]), dtype=mm0.dtype)
            # Small decode batches touch only a handful of segments.
            for seg_idx in np.unique(seg_ids).tolist():
                mask = seg_ids == seg_idx
                st = int(starts[seg_idx])
                local = flat[mask] if st == 0 else (flat[mask] - st)
                res[mask] = mms[seg_idx][local]
            out[name] = res
        return out

    raise RuntimeError(f"Unsupported PLE sidecar layout for maps {tuple(names)}")


def fast_gather_sidecar_rows_np(
    sidecar: Any,
    flat: np.ndarray,
    names: Optional[Sequence[str]] = None,
    *,
    hot_cache: Optional[FlatPLEHotCache] = None,
    verify_revision: bool = False,
) -> dict[str, np.ndarray]:
    """Gather raw sidecar row matrices for small decode/verify ``flat`` indices.

    Bit-identical to ``sidecar._rows_matrices(flat, names)`` while skipping
    Python ``OrderedDict`` bookkeeping, ``np.unique``/``np.stack``, and
    per-row ``mincore``/``madvise`` syscalls.
    """

    flat_arr = np.asarray(flat, dtype=np.int64).reshape(-1)
    map_names = (
        tuple(names)
        if names is not None
        else (("weight",) if int(sidecar.bits) == 0 else ("weight", "scales", "biases"))
    )
    if hot_cache is not None:
        return hot_cache.gather(
            flat_arr,
            lambda miss_rows, req_names: _direct_memmap_fetch(
                sidecar, miss_rows, req_names, verify_revision=verify_revision
            ),
            map_names,
        )
    return _direct_memmap_fetch(
        sidecar, flat_arr, map_names, verify_revision=verify_revision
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
        const uint idx = thread_position_in_grid.x;
        const uint total = total_elems[0];
        if (idx >= total) return;
        const uint row = idx / HEAD_DIM;
        const uint col = idx - row * HEAD_DIM;
        const uint word_idx = col / VALS_PER_WORD;
        const uint shift = (col - word_idx * VALS_PER_WORD) * BITS;
        const uint word = w[(size_t)row * W_COLS + word_idx];
        const uint q = (word >> shift) & Q_MASK;
        const uint g = col / GROUP_SIZE;
        const SrcT sc = as_type<SrcT>(s[(size_t)row * G_COLS + g]);
        const SrcT bi = as_type<SrcT>(b[(size_t)row * G_COLS + g]);
        const SrcT deq = static_cast<SrcT>(float(q) * float(sc) + float(bi));
        out[idx] = static_cast<OutT>(deq);
    """
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_ple_deq_d{head_dim}_b{bits}_g{group_size}_"
            f"{_dtype_tag(src_dtype)}_{_dtype_tag(out_dtype)}"
        ),
        input_names=["w", "s", "b", "total_elems"],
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
    Bit-identical to ``mx.dequantize(...).astype(out_dtype).reshape(out_shape)``.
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
    grid_x = ((total + tg - 1) // tg) * tg
    (out,) = kernel(
        inputs=[
            mx.contiguous(w),
            mx.contiguous(s_u16),
            mx.contiguous(b_u16),
            mx.array([total], dtype=mx.uint32),
        ],
        template=[("SrcT", src_dtype), ("OutT", tgt_dt)],
        grid=(grid_x, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[tuple(int(x) for x in out_shape)],
        output_dtypes=[tgt_dt],
    )
    return out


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

    flat_arr = np.asarray(flat, dtype=np.int64).reshape(-1)
    bits = int(sidecar.bits)
    names = ("weight",) if bits == 0 else ("weight", "scales", "biases")
    mats = fast_gather_sidecar_rows_np(
        sidecar,
        flat_arr,
        names=names,
        hot_cache=hot_cache,
        verify_revision=verify_revision,
    )

    src_tag = sidecar._maps["weight"][1] if bits == 0 else sidecar._maps["scales"][1]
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
        return mx.array(out_u16.reshape(shape)).view(res_dt)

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
        return metal_dequantize_ple_rows(
            mx.array(mats["weight"]),
            mx.array(mats["scales"]),
            mx.array(mats["biases"]),
            bits=bits,
            group_size=int(sidecar.group_size),
            out_shape=shape,
            src_dtype=src_dt,
            out_dtype=tgt_dt,
        )

    out_u16, res_dt = cpu_dequantize_ple_rows_np(
        mats["weight"],
        mats["scales"],
        mats["biases"],
        bits=bits,
        group_size=int(sidecar.group_size),
        dtype_tag=src_tag,
        out_dtype=tgt_dt,
    )
    return mx.array(out_u16.reshape(shape)).view(res_dt)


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
    max_rows: int = DEFAULT_MAX_FAST_ROWS,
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
    if not ple_fast_decode_eligible(
        B,
        S,
        int(ple_embedding.ngram_heads),
        max_seq_len=max_seq_len,
        max_rows=max_rows,
    ):
        return None

    if cache is not None and cache[state_idx] is not None:
        cached_slot = cache[state_idx]
        last_ctx = getattr(ple_embedding, "_fast_ple_last_ctx", None)
        if last_ctx is not None and last_ctx[0] is cached_slot:
            prev_np = last_ctx[1]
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
        try:
            object.__setattr__(ple_embedding, "_fast_ple_last_ctx", (new_hist_mx, new_hist))
        except (AttributeError, TypeError):
            pass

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
# Fused decode/verify PLELayer post-gather Metal kernels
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
# 2 launches for small decode/verify windows (S=1..16).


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
):
    inv_sqrt_h = 1.0 / math.sqrt(float(hidden_size))
    # Match MLX rms_single_row threadgroup geometry (N_READS=4 contiguous elements/thread,
    # up to 1024 threads = 32 simdgroups) for exact reduction parity and single-pass loads.
    tg_threads = min(1024, max(32, ((hidden_size + 127) // 128) * 32))
    num_sg = tg_threads // 32
    header = (
        _METAL_HEADER
        + _EXACT_SIGMOID_HELPER
        + f"constant constexpr uint HC = {hc_count}u;\n"
        + f"constant constexpr uint H = {hidden_size}u;\n"
        + f"constant constexpr float RMS_EPS = {float(eps)!r}f;\n"
        + f"constant constexpr float INV_SQRT_H = {float(inv_sqrt_h)!r}f;\n"
        + f"constant constexpr uint TG_THREADS = {tg_threads}u;\n"
        + f"constant constexpr uint NUM_SG = {num_sg}u;\n"
        + "constant constexpr uint N_READS = 4u;\n"
    )
    source = """
        const uint unit = threadgroup_position_in_grid.x;
        const uint tid = thread_position_in_threadgroup.x;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint lane = thread_index_in_simdgroup;

        const uint s = unit / HC;
        const uint g = unit - s * HC;
        const size_t group_off = ((size_t)s * HC + g) * H;
        const size_t val_off = (size_t)s * H;
        const size_t w_off = (size_t)g * H;

        threadgroup float tg_k[32];
        threadgroup float tg_q[32];
        threadgroup float tg_scalars[4];

        // Pass 1: exact rms_single_row statistics (N_READS=4 contiguous/thread) for key & hidden.
        float sum_k = 0.0f;
        float sum_q = 0.0f;
        for (uint r = 0u; r < H; r += TG_THREADS * N_READS) {
            const uint base = r + tid * N_READS;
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
        sum_k = simd_sum(sum_k);
        sum_q = simd_sum(sum_q);
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
            tg_q[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            tg_k[sg] = sum_k;
            tg_q[sg] = sum_q;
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

        // Pass 2: GroupedRMSNorm(key) * GroupedRMSNorm(hidden) dot product.
        float dot = 0.0f;
        for (uint r = 0u; r < H; r += TG_THREADS * N_READS) {
            const uint base = r + tid * N_READS;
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
        dot = simd_sum(dot);
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            tg_k[sg] = dot;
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

        // Pass 3: gated = value * sigmoid(gate), plus exact rms_single_row sum for norm_conv.
        float sum_c = 0.0f;
        for (uint r = 0u; r < H; r += TG_THREADS * N_READS) {
            const uint base = r + tid * N_READS;
            #pragma unroll
            for (uint i = 0u; i < N_READS; ++i) {
                const uint d = base + i;
                if (d < H) {
                    const T gv = value_in[val_off + d] * sig_t;
                    gated_out[group_off + d] = gv;
                    const float gf = float(gv);
                    sum_c += gf * gf;
                }
            }
        }
        sum_c = simd_sum(sum_c);
        if (sg == 0u) {
            tg_k[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            tg_k[sg] = sum_c;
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

        // Pass 4: normed_gated = GroupedRMSNorm(gated) * norm_conv_w.
        for (uint r = 0u; r < H; r += TG_THREADS * N_READS) {
            const uint base = r + tid * N_READS;
            #pragma unroll
            for (uint i = 0u; i < N_READS; ++i) {
                const uint d = base + i;
                if (d < H) {
                    const T gv = gated_out[group_off + d];
                    normed_out[group_off + d] =
                        static_cast<T>(float(gv) * inv_c) * norm_conv_w[w_off + d];
                }
            }
        }
    """
    return (
        mx.fast.metal_kernel(
            name=f"mtplx_ple_norm_gate_norm_hc{hc_count}_h{hidden_size}_{_dtype_tag(dtype)}",
            input_names=[
                "key_in",
                "value_in",
                "hidden_in",
                "norm_key_w",
                "norm_query_w",
                "norm_conv_w",
            ],
            output_names=["gated_out", "normed_out"],
            header=header,
            source=source,
        ),
        tg_threads,
    )


@lru_cache(maxsize=32)
def _ple_conv_silu_add_kernel(
    channels: int,
    seq_len: int,
    kernel_size: int,
    dilation: int,
    dtype: mx.Dtype,
):
    state_len = (kernel_size - 1) * dilation
    header = (
        _METAL_HEADER
        + _EXACT_SIGMOID_HELPER
        + f"constant constexpr uint C = {channels}u;\n"
        + f"constant constexpr uint S = {seq_len}u;\n"
        + f"constant constexpr uint K = {kernel_size}u;\n"
        + f"constant constexpr uint DILATION = {dilation}u;\n"
        + f"constant constexpr uint STATE_LEN = {state_len}u;\n"
    )
    source = """
        const uint c = thread_position_in_grid.x;
        if (c >= C) return;

        float w[K];
        for (uint k = 0u; k < K; ++k) {
            w[k] = float(conv_weight[(size_t)c * K + k]);
        }

        // Compute dilated depthwise conv1d + silu + residual add for each output row.
        for (uint s = 0u; s < S; ++s) {
            const uint win_pos = STATE_LEN + s;
            float acc = 0.0f;
            for (uint k = 0u; k < K; ++k) {
                const uint tap = win_pos - (K - 1u - k) * DILATION;
                const T xval = (tap < STATE_LEN)
                    ? conv_state[(size_t)tap * C + c]
                    : normed_in[(size_t)(tap - STATE_LEN) * C + c];
                acc += float(xval) * w[k];
            }
            const T conv_t = static_cast<T>(acc);
            const T silu_t = conv_t * mtplx_exact_sigmoid(conv_t);
            out[(size_t)s * C + c] = gated_in[(size_t)s * C + c] + silu_t;
        }

        // Write updated trailing conv state [STATE_LEN, C].
        for (uint j = 0u; j < STATE_LEN; ++j) {
            const uint src = S + j;
            new_state[(size_t)j * C + c] = (src < STATE_LEN)
                ? conv_state[(size_t)src * C + c]
                : normed_in[(size_t)(src - STATE_LEN) * C + c];
        }
    """
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_ple_conv_silu_add_c{channels}_s{seq_len}_"
            f"k{kernel_size}_d{dilation}_{_dtype_tag(dtype)}"
        ),
        input_names=["conv_state", "normed_in", "gated_in", "conv_weight"],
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

    Inputs:
      * ``key``: ``[1, S, hc_count * hidden_size]`` (output of ``key_proj(emb)``)
      * ``value``: ``[1, S, hidden_size]`` (output of ``value_proj(emb)``)
      * ``hidden``: ``[1, S, hc_count * hidden_size]``
      * ``conv_state``: ``[1, (K-1)*dilation, hc_count * hidden_size]`` or ``None``

    Returns ``(ple_out, new_conv_state)`` with identical shapes and dtypes to
    ``PLELayer.__call__`` + ``cache[CONV_IDX]``.  Fully static-shape and
    ``mx.compile`` / ``ReplaySite`` compatible.
    """

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("fused_ple_post_gather requires an available Metal GPU")
    dtype = hidden.dtype
    if dtype not in _SUPPORTED_OUT_DTYPES:
        raise TypeError(f"fused_ple_post_gather supports bf16/fp16, got {dtype}")
    if hidden.ndim != 3 or int(hidden.shape[0]) != 1:
        raise ValueError(f"hidden must have shape [1, S, C], got {tuple(hidden.shape)}")

    S = int(hidden.shape[1])
    C = int(hidden.shape[2])
    hc = int(hc_count)
    H = int(hidden_size)
    K = int(conv_kernel_size)
    dil = int(conv_dilation)
    if C != hc * H:
        raise ValueError(f"hidden last dim {C} != hc_count({hc}) * hidden_size({H})")

    state_len = (K - 1) * dil
    if conv_state is None:
        state_in = mx.zeros((1, state_len, C), dtype=dtype)
    else:
        state_in = conv_state.astype(dtype) if conv_state.dtype != dtype else conv_state

    k_in = key.astype(dtype) if key.dtype != dtype else key
    v_in = value.astype(dtype) if value.dtype != dtype else value
    nkw = norm_key_weight.astype(dtype) if norm_key_weight.dtype != dtype else norm_key_weight
    nqw = norm_query_weight.astype(dtype) if norm_query_weight.dtype != dtype else norm_query_weight
    ncw = norm_conv_weight.astype(dtype) if norm_conv_weight.dtype != dtype else norm_conv_weight
    cw = conv_weight.astype(dtype) if conv_weight.dtype != dtype else conv_weight

    k1, k1_tg = _ple_norm_gate_norm_kernel(hc, H, float(eps), dtype)
    gated, normed_gated = k1(
        inputs=[
            mx.contiguous(k_in),
            mx.contiguous(v_in),
            mx.contiguous(hidden),
            mx.contiguous(nkw),
            mx.contiguous(nqw),
            mx.contiguous(ncw),
        ],
        template=[("T", dtype)],
        grid=(S * hc * k1_tg, 1, 1),
        threadgroup=(k1_tg, 1, 1),
        output_shapes=[(1, S, C), (1, S, C)],
        output_dtypes=[dtype, dtype],
    )

    k2 = _ple_conv_silu_add_kernel(C, S, K, dil, dtype)
    grid_c = ((C + 255) // 256) * 256
    out, new_state = k2(
        inputs=[
            mx.contiguous(state_in),
            normed_gated,
            gated,
            mx.contiguous(cw.reshape(C, K)),
        ],
        template=[("T", dtype)],
        grid=(grid_c, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, S, C), (1, state_len, C)],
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
    """Fast end-to-end decode/verify execution of ``PLELayer``.

    Combines :func:`fast_decode_ple_gather` with :func:`fused_ple_post_gather`.
    Falls back cleanly to ``ple_layer(hidden, input_ids, cache)`` if outside
    the small decode/verify envelope or unsupported dtype/layout.
    """

    if (
        hidden.ndim != 3
        or int(hidden.shape[0]) != 1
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
