"""Clean-room pure-Metal paged causal GQA attention for MTPLX v3 (Class C).

Provides a unified, zero-realloc paged grouped-query attention kernel family
supporting every MTPLX v3 dense and QSA model on Apple Silicon (M1 through M5
Ultra), with:

* **Dual KV page layouts** over ordinary pre-reserved paged buffers (macOS
  14-27 baseline, zero mid-stream ``_grow`` reallocations, tagged with
  ``BANK_SCHEMA_VERSION`` from ``mtplx.engine.contracts``):
  - ``KvLayout.DIM_MAJOR_V`` (dense full-KV models: 4B, 9B, 27B, 35B, Qwen4
    Dense): ``k_pages [num_pages, Hkv, page_size, D]`` and
    ``v_pages [num_pages, Hkv, D, page_size]`` (unit-stride along ``page_size``
    so both Metal 4.0 NAX ``trans_b=true`` and M1-M4 ``simdgroup_load(...,
    transpose=true)`` read contiguous value slices).
  - ``KvLayout.TOKEN_MAJOR`` (indexed QSA models and contiguous dense views):
    ``k_pages [num_pages, Hkv, page_size, D]`` and
    ``v_pages [num_pages, Hkv, page_size, D]``.
* **Arbitrary runtime geometry:** ``D in {64, 128, 256}``, arbitrary GQA ratio
  ``Hq // Hkv >= 1``, verify widths ``W in 1..16`` (both chain causal and
  arbitrary tree ancestor bitmasks), arbitrary ``page_size >= 1``, and
  partial/ragged tail pages.
* **Lazy-rescale mask-free interior splits (Class C):** full tiles strictly
  inside the committed prefix ``[0, seq_len - W)`` execute with zero causal/tree
  mask branches and skip accumulator rescaling whenever ``tile_max <= m_run``.
* **Lock-free ``split_kv`` + cooperative log2 LSE merge:** exposes
  ``>= 80`` threadgroups on single-die Max GPUs and ``>= 160`` threadgroups on
  dual-die Ultra GPUs (1.2 TB/s UltraFusion) with zero cross-die global atomics.
* **Dual hardware backends:**
  - Metal 4.0 NAX/MPP (``mpp::tensor_ops::matmul2d``) on M5+ GPUs
    (``nax_detect.nax_available()``).
  - Portable ``simdgroup_matrix`` SIMD (``simdgroup_float8x8``) on M1-M4 GPUs
    and during ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` rehearsal.
* **Capability fences & route counters:** explicitly preserves M1/M2 FP16
  long-attention winners (``older_fp16_long``) and Bonsai/MiMo small-Mac routes.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
import os
import struct
from threading import Lock
from typing import Any

import mlx.core as mx

from mtplx import nax_detect
from mtplx.engine.contracts import BANK_SCHEMA_VERSION, KvLayout, parse_kv_layout
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

CUT = "v3_gqa_paged_attend"
ENV_SWITCH = "MTPLX_V3_GQA_PAGED_ATTEND"
BACKEND_ENV = "MTPLX_V3_GQA_PAGED_BACKEND"

SUPPORTED_HEAD_DIMS = (64, 128, 256)
MAX_VERIFY_WIDTH = 16
SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

SINGLE_DIE_TARGET_TGS = 80
DUAL_DIE_TARGET_TGS = 160
MAX_AUTO_SPLITS = 64
MIN_TOKENS_PER_SPLIT = 64

LONG_FP16_ROWS = 65536
LOG2E = 1.4426950408889634
DEFAULT_KL_BOUND = 5e-4
DEFAULT_MAX_ABS_BOUND = 2e-2

_SMALL_MAC_PRESERVED_FAMILIES = frozenset({"bonsai", "mimo", "mimo_mtp"})
_OFF_VALUES = frozenset({"0", "off", "false", "no"})

_ROUTE_LOCK = Lock()
_ROUTE_COUNTS: Counter[str] = Counter()


def _count(name: str, n: int = 1) -> None:
    with _ROUTE_LOCK:
        _ROUTE_COUNTS[name] += n


def route_counts() -> dict[str, int]:
    """Snapshot of process-wide ``v3_gqa_paged_attend`` route and decline counters."""
    with _ROUTE_LOCK:
        return dict(_ROUTE_COUNTS)


def reset_route_counts() -> None:
    """Reset process-wide route counters (intended for tests and harnesses)."""
    with _ROUTE_LOCK:
        _ROUTE_COUNTS.clear()


def _f32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def enabled() -> bool:
    """Whether ``v3_gqa_paged_attend`` is enabled by environment switch (default True)."""
    return os.environ.get(ENV_SWITCH, "1").strip().lower() not in _OFF_VALUES


def requested_backend() -> str:
    """Preferred backend from ``MTPLX_V3_GQA_PAGED_BACKEND`` (``auto``, ``nax``, ``simd``)."""
    raw = os.environ.get(BACKEND_ENV, "auto").strip().lower()
    if raw in ("nax", "mpp", "metal4"):
        return "nax"
    if raw in ("simd", "portable", "m1", "m4"):
        return "simd"
    return "auto"


def resolve_backend(backend: str = "auto") -> str:
    """Resolve effective Metal backend (``'nax'`` or ``'simd'``) honoring capability & rehearsal."""
    choice = requested_backend() if backend == "auto" else str(backend).strip().lower()
    if choice in ("simd", "portable"):
        return "simd"
    if choice in ("nax", "mpp"):
        return "nax" if nax_detect.nax_available() else "simd"
    return "nax" if nax_detect.nax_available() else "simd"


def older_fp16_long_winner(
    heads: int,
    kv_heads: int,
    dim: int,
    dtype: Any,
    valid_len: int,
    *,
    is_nax: bool | None = None,
) -> bool:
    """True for the measured M1-M4 FP16 64K+ dense attention winner (16/4/256 FP16)."""
    has_nax = nax_detect.nax_available() if is_nax is None else bool(is_nax)
    return (
        int(valid_len) >= LONG_FP16_ROWS
        and dtype == mx.float16
        and (int(heads), int(kv_heads), int(dim)) == (16, 4, 256)
        and not has_nax
    )


def capability_fence(
    heads: int,
    kv_heads: int,
    dim: int,
    verify_width: int,
    dtype: Any,
    valid_len: int,
    *,
    model_family: str | None = None,
    is_nax: bool | None = None,
    named_override: bool = False,
) -> tuple[bool, str | None]:
    """Explicit capability fence preserving M1/M2 FP16 winners & Bonsai/MiMo small-Mac routes.

    Returns ``(admitted, decline_reason)``.
    """
    h = int(heads)
    hkv = int(kv_heads)
    d = int(dim)
    w = int(verify_width)
    vlen = int(valid_len)
    has_nax = nax_detect.nax_available() if is_nax is None else bool(is_nax)

    if dtype not in SUPPORTED_DTYPES:
        return False, f"unsupported_dtype_{dtype}"
    if d not in SUPPORTED_HEAD_DIMS:
        return False, f"unsupported_head_dim_{d}"
    if not (1 <= w <= MAX_VERIFY_WIDTH):
        return False, f"unsupported_verify_width_{w}"
    if h <= 0 or hkv <= 0 or (h % hkv) != 0:
        return False, f"invalid_gqa_{h}_{hkv}"
    if vlen <= 0:
        return False, "empty_kv"

    if not named_override:
        if older_fp16_long_winner(h, hkv, d, dtype, vlen, is_nax=has_nax):
            return False, "older_fp16_long_preserved"
        fam = (model_family or "").strip().lower()
        if fam in _SMALL_MAC_PRESERVED_FAMILIES and not has_nax and dtype == mx.float16:
            return False, f"small_mac_{fam}_preserved"
    return True, None


def threadgroup_count(
    batch_size: int,
    heads: int,
    kv_heads: int,
    verify_width: int,
    split_kv: int,
    *,
    backend: str = "auto",
) -> int:
    """Total Stage-1 threadgroups launched for the given geometry and ``split_kv``."""
    b = max(1, int(batch_size))
    hkv = max(1, int(kv_heads))
    gqa = max(1, int(heads) // hkv)
    w = max(1, int(verify_width))
    sp = max(1, int(split_kv))
    resolved = resolve_backend(backend)
    if resolved == "nax":
        q_blocks = (gqa * w + 15) // 16
        return sp * hkv * b * q_blocks
    q_blocks = (gqa * w + 7) // 8
    qb = min(q_blocks, 4)
    z_groups = (q_blocks + qb - 1) // qb
    return sp * hkv * b * z_groups


def choose_split_kv(
    max_seq_len: int,
    batch_size: int,
    heads: int,
    kv_heads: int,
    verify_width: int,
    *,
    backend: str = "auto",
    dual_die: bool | None = None,
    target_tgs: int | None = None,
) -> int:
    """Choose lock-free ``split_kv`` saturating single-die (>=80 TGs) or dual-die (>=160 TGs)."""
    vlen = max(1, int(max_seq_len))
    if vlen <= 256:
        return 1
    is_dual = nax_detect.dual_die_gpu() if dual_die is None else bool(dual_die)
    goal_tgs = int(target_tgs) if target_tgs is not None else (
        DUAL_DIE_TARGET_TGS if is_dual else SINGLE_DIE_TARGET_TGS
    )
    base_tgs = max(1, threadgroup_count(batch_size, heads, kv_heads, verify_width, 1, backend=backend))
    want_splits = (goal_tgs + base_tgs - 1) // base_tgs
    max_useful = max(1, min(MAX_AUTO_SPLITS, vlen // MIN_TOKENS_PER_SPLIT))
    return max(1, min(want_splits, max_useful))


# ---------------------------------------------------------------------------
# Ordinary Pre-Reserved Paged KV Buffer Container (macOS 14-27 Baseline)
# ---------------------------------------------------------------------------


def pack_kv_pages(
    keys: mx.array,
    values: mx.array,
    *,
    page_size: int = 64,
    layout: KvLayout | str = KvLayout.DIM_MAJOR_V,
    seq_lens: mx.array | list[int] | tuple[int, ...] | None = None,
    page_order: list[int] | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Pack contiguous ``(B, Hkv, S, D)`` K/V tensors into paged buffers.

    Returns ``(k_pages, v_pages, page_table, seq_lens_arr)`` where:
      - ``k_pages`` has shape ``(num_pages, Hkv, page_size, D)``
      - ``v_pages`` has shape ``(num_pages, Hkv, D, page_size)`` when
        ``layout == KvLayout.DIM_MAJOR_V``, else ``(num_pages, Hkv, page_size, D)``
      - ``page_table`` has shape ``(B, max_pages)`` ``int32``
      - ``seq_lens_arr`` has shape ``(B,)`` ``int32``
    """
    kv_layout = parse_kv_layout(layout)
    if kv_layout not in (KvLayout.TOKEN_MAJOR, KvLayout.DIM_MAJOR_V):
        raise ValueError(f"pack_kv_pages supports TOKEN_MAJOR or DIM_MAJOR_V, got {kv_layout}")
    if keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError(f"Expected 4D matching K/V, got {tuple(keys.shape)} vs {tuple(values.shape)}")
    ps = int(page_size)
    if ps <= 0:
        raise ValueError(f"page_size must be positive, got {ps}")

    bsz, hkv, total_s, dim = (int(x) for x in keys.shape)
    if seq_lens is None:
        lens = [total_s] * bsz
    elif isinstance(seq_lens, mx.array):
        lens = [int(x) for x in seq_lens.tolist()]
    else:
        lens = [int(x) for x in seq_lens]
    if len(lens) != bsz or any(n <= 0 or n > total_s for n in lens):
        raise ValueError(f"Invalid seq_lens {lens} for total_s={total_s}, B={bsz}")

    max_pages = max(1, (max(lens) + ps - 1) // ps)
    total_pages = bsz * max_pages
    if page_order is not None:
        if len(page_order) < total_pages:
            raise ValueError("page_order shorter than required physical pages")
        num_pages = max(max(page_order) + 1, total_pages)
    else:
        page_order = list(range(total_pages))
        num_pages = total_pages

    padded_s = max_pages * ps
    if padded_s > total_s:
        pad_k = mx.zeros((bsz, hkv, padded_s - total_s, dim), dtype=keys.dtype)
        pad_v = mx.zeros((bsz, hkv, padded_s - total_s, dim), dtype=values.dtype)
        k_pad = mx.concatenate([keys, pad_k], axis=2)
        v_pad = mx.concatenate([values, pad_v], axis=2)
    else:
        k_pad = keys[:, :, :padded_s, :]
        v_pad = values[:, :, :padded_s, :]

    # Reshape to (B * max_pages, Hkv, ps, D)
    k_blocks = k_pad.reshape(bsz, hkv, max_pages, ps, dim).transpose(0, 2, 1, 3, 4).reshape(
        total_pages, hkv, ps, dim
    )
    v_blocks = v_pad.reshape(bsz, hkv, max_pages, ps, dim).transpose(0, 2, 1, 3, 4).reshape(
        total_pages, hkv, ps, dim
    )
    if kv_layout == KvLayout.DIM_MAJOR_V:
        v_blocks = mx.contiguous(v_blocks.transpose(0, 1, 3, 2))
    else:
        v_blocks = mx.contiguous(v_blocks)
    k_blocks = mx.contiguous(k_blocks)

    if page_order == list(range(total_pages)) and num_pages == total_pages:
        k_pages = k_blocks
        v_pages = v_blocks
    else:
        k_pages = mx.zeros((num_pages, hkv, ps, dim), dtype=keys.dtype)
        v_shape = (num_pages, hkv, dim, ps) if kv_layout == KvLayout.DIM_MAJOR_V else (num_pages, hkv, ps, dim)
        v_pages = mx.zeros(v_shape, dtype=values.dtype)
        order_mx = mx.array(page_order[:total_pages], dtype=mx.int32)
        k_pages[order_mx] = k_blocks
        v_pages[order_mx] = v_blocks

    table = mx.array(page_order[:total_pages], dtype=mx.int32).reshape(bsz, max_pages)
    seq_lens_arr = mx.array(lens, dtype=mx.int32)
    return k_pages, v_pages, table, seq_lens_arr


def contiguous_as_paged(
    keys: mx.array,
    values: mx.array,
    valid_len: int | mx.array,
    *,
    layout: KvLayout | str = KvLayout.TOKEN_MAJOR,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Zero-copy view of contiguous ``(B, Hkv, cap, D)`` K/V as a single-page-per-slot bank."""
    kv_layout = parse_kv_layout(layout)
    if keys.ndim != 4 or values.ndim != 4:
        raise ValueError("contiguous_as_paged expects 4D keys and values")
    bsz = int(keys.shape[0])
    page_table = mx.arange(bsz, dtype=mx.int32).reshape(bsz, 1)
    if isinstance(valid_len, mx.array):
        seq_lens = valid_len.astype(mx.int32).reshape(bsz)
    else:
        seq_lens = mx.full((bsz,), int(valid_len), dtype=mx.int32)
    return keys, values, page_table, seq_lens


class PagedKvBank:
    """Ordinary pre-reserved paged KV pool (macOS 14-27 baseline, zero mid-stream reallocs)."""

    def __init__(
        self,
        *,
        num_pages: int,
        kv_heads: int,
        page_size: int,
        head_dim: int,
        dtype: Any = mx.bfloat16,
        layout: KvLayout | str = KvLayout.DIM_MAJOR_V,
        max_slots: int = 24,
    ) -> None:
        kv_layout = parse_kv_layout(layout)
        if kv_layout not in (KvLayout.TOKEN_MAJOR, KvLayout.DIM_MAJOR_V):
            raise ValueError(f"Unsupported PagedKvBank layout: {kv_layout}")
        self.schema_version = BANK_SCHEMA_VERSION
        self.layout = kv_layout
        self.num_pages = int(num_pages)
        self.kv_heads = int(kv_heads)
        self.page_size = int(page_size)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.max_slots = int(max_slots)

        self.k_pages = mx.zeros((self.num_pages, self.kv_heads, self.page_size, self.head_dim), dtype=dtype)
        v_shape = (
            (self.num_pages, self.kv_heads, self.head_dim, self.page_size)
            if kv_layout == KvLayout.DIM_MAJOR_V
            else (self.num_pages, self.kv_heads, self.page_size, self.head_dim)
        )
        self.v_pages = mx.zeros(v_shape, dtype=dtype)
        self._free_pages: list[int] = list(range(self.num_pages - 1, -1, -1))
        self._slot_pages: dict[int, list[int]] = {}
        self._slot_lens: dict[int, int] = {}
        self.realloc_count = 0

    def reserve_slot(self, slot_id: int, max_tokens: int) -> list[int]:
        """Pre-reserve all physical pages needed for ``slot_id`` at admission (zero _grow)."""
        need_pages = max(1, (int(max_tokens) + self.page_size - 1) // self.page_size)
        existing = self._slot_pages.setdefault(int(slot_id), [])
        add = need_pages - len(existing)
        if add > len(self._free_pages):
            raise RuntimeError(
                f"PagedKvBank exhausted: need {add} more pages, only {len(self._free_pages)} free"
            )
        for _ in range(max(0, add)):
            existing.append(self._free_pages.pop())
        self._slot_lens.setdefault(int(slot_id), 0)
        return list(existing)

    def release_slot(self, slot_id: int) -> None:
        pages = self._slot_pages.pop(int(slot_id), ())
        self._slot_lens.pop(int(slot_id), None)
        self._free_pages.extend(reversed(pages))

    def append(self, slot_id: int, new_k: mx.array, new_v: mx.array) -> int:
        """Write ``(1, Hkv, T, D)`` K/V tokens into pre-reserved pages without reallocating."""
        sid = int(slot_id)
        if sid not in self._slot_pages:
            raise KeyError(f"slot {sid} not pre-reserved at admission")
        t_new = int(new_k.shape[2])
        cur = self._slot_lens[sid]
        pages = self._slot_pages[sid]
        if cur + t_new > len(pages) * self.page_size:
            raise RuntimeError(
                f"slot {sid} exceeded pre-reserved capacity ({cur + t_new} > {len(pages) * self.page_size})"
            )
        written = 0
        while written < t_new:
            pos = cur + written
            p_idx = pos // self.page_size
            off = pos % self.page_size
            take = min(self.page_size - off, t_new - written)
            phys = pages[p_idx]
            self.k_pages[phys, :, off : off + take, :] = new_k[0, :, written : written + take, :]
            if self.layout == KvLayout.DIM_MAJOR_V:
                self.v_pages[phys, :, :, off : off + take] = new_v[
                    0, :, written : written + take, :
                ].transpose(0, 2, 1)
            else:
                self.v_pages[phys, :, off : off + take, :] = new_v[0, :, written : written + take, :]
            written += take
        self._slot_lens[sid] = cur + t_new
        return self._slot_lens[sid]

    def batch_metadata(self, slot_ids: list[int] | tuple[int, ...]) -> tuple[mx.array, mx.array]:
        """Build ``(page_table [B, max_pages], seq_lens [B])`` for active batch slots."""
        sids = [int(s) for s in slot_ids]
        max_p = max(len(self._slot_pages[s]) for s in sids)
        rows = [
            self._slot_pages[s] + [0] * (max_p - len(self._slot_pages[s]))
            for s in sids
        ]
        lens = [self._slot_lens[s] for s in sids]
        return mx.array(rows, dtype=mx.int32), mx.array(lens, dtype=mx.int32)


# ---------------------------------------------------------------------------
# Clean-Room Pure-Metal Shaders:
#   1) Metal 4.0 NAX/MPP (mpp::tensor_ops::matmul2d)
#   2) M1-M4 Portable simdgroup_matrix SIMD (simdgroup_float8x8)
#   3) Shared Lock-Free Cooperative LSE Split-KV Merge
# ---------------------------------------------------------------------------

_NAX_HEADER = r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_NAX_CORE = _METAL["_NAX_CORE"]

_NAX_EPILOGUE_DIRECT = _METAL["_NAX_EPILOGUE_DIRECT"]

_NAX_EPILOGUE_SPLIT = _METAL["_NAX_EPILOGUE_SPLIT"]

_SIMD_HEADER = r"""
#include <metal_simdgroup_matrix>
"""

_SIMD_CORE = _METAL["_SIMD_CORE"]

_SIMD_EPILOGUE_DIRECT = _METAL["_SIMD_EPILOGUE_DIRECT"]

_SIMD_EPILOGUE_SPLIT = _METAL["_SIMD_EPILOGUE_SPLIT"]

_MERGE_SOURCE = _METAL["_MERGE_SOURCE"]

_NAX_DIRECT_SOURCE = _NAX_CORE + _NAX_EPILOGUE_DIRECT
_NAX_SPLIT_SOURCE = _NAX_CORE + _NAX_EPILOGUE_SPLIT
_SIMD_DIRECT_SOURCE = _SIMD_CORE + _SIMD_EPILOGUE_DIRECT
_SIMD_SPLIT_SOURCE = _SIMD_CORE + _SIMD_EPILOGUE_SPLIT


@lru_cache(maxsize=1)
def _nax_direct_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_gqa_paged_nax_direct",
        input_names=["q", "k_pages", "v_pages", "page_table", "seq_lens", "tree_mask"],
        output_names=["out"],
        header=_NAX_HEADER,
        source=_NAX_DIRECT_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _nax_split_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_gqa_paged_nax_split",
        input_names=["q", "k_pages", "v_pages", "page_table", "seq_lens", "tree_mask"],
        output_names=["part_o", "part_ml"],
        header=_NAX_HEADER,
        source=_NAX_SPLIT_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _simd_direct_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_gqa_paged_simd_direct",
        input_names=["q", "k_pages", "v_pages", "page_table", "seq_lens", "tree_mask"],
        output_names=["out"],
        header=_SIMD_HEADER,
        source=_SIMD_DIRECT_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _simd_split_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_gqa_paged_simd_split",
        input_names=["q", "k_pages", "v_pages", "page_table", "seq_lens", "tree_mask"],
        output_names=["part_o", "part_ml"],
        header=_SIMD_HEADER,
        source=_SIMD_SPLIT_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=1)
def _merge_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_v3_gqa_paged_merge",
        input_names=["part_o", "part_ml"],
        output_names=["out"],
        source=_MERGE_SOURCE,
        ensure_row_contiguous=False,
    )


def _normalize_tree_mask(tree_mask: mx.array | None, bsz: int, rows: int) -> tuple[mx.array, bool]:
    if tree_mask is None:
        return mx.zeros((1,), dtype=mx.uint32), False
    if tree_mask.dtype == mx.bool_:
        # Accept (W, W) or (B, W, W) boolean tail mask -> pack into (B, W) uint32 bitmasks.
        if tree_mask.ndim == 2:
            if tuple(tree_mask.shape) != (rows, rows):
                raise ValueError(f"Expected (W, W) boolean tree_mask, got {tuple(tree_mask.shape)}")
            tm = mx.broadcast_to(tree_mask[None, :, :], (bsz, rows, rows))
        elif tree_mask.ndim == 3 and tuple(tree_mask.shape) == (bsz, rows, rows):
            tm = tree_mask
        else:
            raise ValueError(f"Unsupported boolean tree_mask shape {tuple(tree_mask.shape)}")
        bits = (mx.array(1, dtype=mx.uint32) << mx.arange(rows, dtype=mx.uint32)).reshape(1, 1, rows)
        packed = mx.sum(tm.astype(mx.uint32) * bits, axis=-1).astype(mx.uint32)
        return mx.contiguous(packed), True
    if tree_mask.ndim == 1 and int(tree_mask.shape[0]) == rows:
        packed = mx.broadcast_to(tree_mask.astype(mx.uint32)[None, :], (bsz, rows))
        return mx.contiguous(packed), True
    if tree_mask.ndim == 2 and tuple(tree_mask.shape) == (bsz, rows):
        return mx.contiguous(tree_mask.astype(mx.uint32)), True
    raise ValueError(f"Unsupported tree_mask shape {tuple(tree_mask.shape)} for B={bsz}, W={rows}")


def paged_gqa_attention(
    q: mx.array,
    k_pages: mx.array,
    v_pages: mx.array,
    page_table: mx.array,
    seq_lens: mx.array,
    *,
    scale: float | None = None,
    layout: KvLayout | str = KvLayout.DIM_MAJOR_V,
    tree_mask: mx.array | None = None,
    split_kv: int | None = None,
    backend: str = "auto",
    model_family: str | None = None,
    named_override: bool = False,
    max_seq_len_hint: int | None = None,
) -> mx.array:
    """Run clean-room pure-Metal paged causal/tree GQA attention (Class C).

    Args:
        q: ``(B, Hq, W, D)`` query tensor in ``bfloat16`` or ``float16``.
        k_pages: ``(num_pages, Hkv, page_size, D)`` key pages.
        v_pages: ``(num_pages, Hkv, D, page_size)`` for ``KvLayout.DIM_MAJOR_V``
            or ``(num_pages, Hkv, page_size, D)`` for ``KvLayout.TOKEN_MAJOR``.
        page_table: ``(B, max_pages)`` ``int32`` logical-to-physical page map.
        seq_lens: ``(B,)`` ``int32`` total valid KV tokens per slot (including ``W``).
        scale: attention logit scale (default ``D ** -0.5``).
        layout: ``KvLayout.DIM_MAJOR_V`` or ``KvLayout.TOKEN_MAJOR``.
        tree_mask: optional ``(B, W)`` / ``(W,)`` ``uint32`` ancestor bitmask or
            ``(B, W, W)`` / ``(W, W)`` boolean tail mask over the last ``W`` keys.
        split_kv: explicit lock-free split count (default auto-chosen to expose
            ``>= 80`` TGs on single-die or ``>= 160`` TGs on dual-die Ultra).
        backend: ``"auto"``, ``"nax"``, or ``"simd"``.
        model_family: optional family tag for explicit small-Mac capability fences.
        named_override: allow overriding capability fence for benchmarking.
        max_seq_len_hint: optional host-side length hint to avoid reading ``seq_lens``
            back to host when computing auto ``split_kv``.
    """
    kv_layout = parse_kv_layout(layout)
    if kv_layout not in (KvLayout.TOKEN_MAJOR, KvLayout.DIM_MAJOR_V):
        raise ValueError(f"v3_gqa_paged_attend supports TOKEN_MAJOR/DIM_MAJOR_V, got {kv_layout}")
    if q.ndim != 4 or k_pages.ndim != 4 or v_pages.ndim != 4:
        raise ValueError("q, k_pages, v_pages must all be 4D tensors")
    bsz, hq, rows, dim = (int(x) for x in q.shape)
    num_pages, hkv, page_size, k_dim = (int(x) for x in k_pages.shape)
    if k_dim != dim:
        raise ValueError(f"k_pages head_dim {k_dim} != q head_dim {dim}")
    dim_major_v = kv_layout == KvLayout.DIM_MAJOR_V
    exp_v_shape = (num_pages, hkv, dim, page_size) if dim_major_v else (num_pages, hkv, page_size, dim)
    if tuple(int(x) for x in v_pages.shape) != exp_v_shape:
        raise ValueError(f"v_pages shape {tuple(v_pages.shape)} != expected {exp_v_shape} for {kv_layout}")
    if k_pages.dtype != q.dtype or v_pages.dtype != q.dtype:
        raise ValueError(f"Mismatched KV dtypes: q={q.dtype}, k={k_pages.dtype}, v={v_pages.dtype}")
    if page_table.ndim != 2 or int(page_table.shape[0]) != bsz:
        raise ValueError(f"page_table must have shape (B, max_pages), got {tuple(page_table.shape)}")

    seq_lens_i32 = mx.contiguous(seq_lens.astype(mx.int32).reshape(bsz))
    page_table_i32 = mx.contiguous(page_table.astype(mx.int32))
    max_len = (
        int(max_seq_len_hint)
        if max_seq_len_hint is not None
        else int(mx.max(seq_lens_i32).item())
    )

    admitted, decline_reason = capability_fence(
        hq,
        hkv,
        dim,
        rows,
        q.dtype,
        max_len,
        model_family=model_family,
        named_override=named_override,
    )
    if not admitted:
        _count(f"declined.{decline_reason}")
        raise ValueError(f"v3_gqa_paged_attend capability fence declined: {decline_reason}")

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        _count("declined.no_metal_gpu")
        return reference_paged_gqa_attention(
            q,
            k_pages,
            v_pages,
            page_table_i32,
            seq_lens_i32,
            scale=scale,
            layout=kv_layout,
            tree_mask=tree_mask,
        )

    gqa = hq // hkv
    attn_scale = (dim ** -0.5) if scale is None else float(scale)
    scale_log2_bits = _f32_bits(attn_scale * LOG2E)
    tmask_arr, has_tree_mask = _normalize_tree_mask(tree_mask, bsz, rows)

    resolved = resolve_backend(backend)
    ns = (
        max(1, int(split_kv))
        if split_kv is not None
        else choose_split_kv(max_len, bsz, hq, hkv, rows, backend=resolved)
    )
    # Never launch more splits than ceil(max_len / 1)
    ns = max(1, min(ns, max(1, max_len)))

    _count(f"dispatched.{resolved}.{kv_layout.wire_name}")
    _count("mode.direct" if ns == 1 else "mode.split_kv")
    _count("mask.tree" if has_tree_mask else "mask.chain")

    inputs = [q, k_pages, v_pages, page_table_i32, seq_lens_i32, tmask_arr]
    if resolved == "nax":
        d_seg = 64 if dim == 64 else 128
        d_splits = dim // d_seg
        q_blocks = (gqa * rows + 15) // 16
        tg_threads = 32 * d_splits
        template = [
            ("T", q.dtype),
            ("D", dim),
            ("D_SEG", d_seg),
            ("GQA", gqa),
            ("W", rows),
            ("DIM_MAJOR_V", bool(dim_major_v)),
            ("HAS_TREE_MASK", bool(has_tree_mask)),
            ("SCALE_LOG2", scale_log2_bits),
        ]
        if ns == 1:
            (out,) = _nax_direct_kernel()(
                inputs=inputs,
                template=template,
                grid=(tg_threads, hkv, bsz * q_blocks),
                threadgroup=(tg_threads, 1, 1),
                output_shapes=[(bsz, hq, rows, dim)],
                output_dtypes=[q.dtype],
            )
            return out
        part_o, part_ml = _nax_split_kernel()(
            inputs=inputs,
            template=template,
            grid=(tg_threads * ns, hkv, bsz * q_blocks),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[(bsz, ns, hq, rows, dim), (bsz, ns, hq, rows, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )
    else:
        q_blocks = (gqa * rows + 7) // 8
        qb = min(q_blocks, 4)
        z_groups = (q_blocks + qb - 1) // qb
        tg_threads = 32 * qb
        template = [
            ("T", q.dtype),
            ("D", dim),
            ("GQA", gqa),
            ("W", rows),
            ("QB", qb),
            ("DIM_MAJOR_V", bool(dim_major_v)),
            ("HAS_TREE_MASK", bool(has_tree_mask)),
            ("SCALE_LOG2", scale_log2_bits),
        ]
        if ns == 1:
            (out,) = _simd_direct_kernel()(
                inputs=inputs,
                template=template,
                grid=(tg_threads, hkv, bsz * z_groups),
                threadgroup=(tg_threads, 1, 1),
                output_shapes=[(bsz, hq, rows, dim)],
                output_dtypes=[q.dtype],
            )
            return out
        part_o, part_ml = _simd_split_kernel()(
            inputs=inputs,
            template=template,
            grid=(tg_threads * ns, hkv, bsz * z_groups),
            threadgroup=(tg_threads, 1, 1),
            output_shapes=[(bsz, ns, hq, rows, dim), (bsz, ns, hq, rows, 2)],
            output_dtypes=[mx.float32, mx.float32],
        )

    (out,) = _merge_kernel()(
        inputs=[part_o, part_ml],
        template=[("T", q.dtype), ("D", dim)],
        grid=(dim * hq, rows, bsz),
        threadgroup=(dim, 1, 1),
        output_shapes=[(bsz, hq, rows, dim)],
        output_dtypes=[q.dtype],
    )
    return out


# ---------------------------------------------------------------------------
# FP32 Reference Oracle & Class-C Parity / KL Measurement
# ---------------------------------------------------------------------------


def reference_paged_gqa_attention(
    q: mx.array,
    k_pages: mx.array,
    v_pages: mx.array,
    page_table: mx.array,
    seq_lens: mx.array,
    *,
    scale: float | None = None,
    layout: KvLayout | str = KvLayout.DIM_MAJOR_V,
    tree_mask: mx.array | None = None,
) -> mx.array:
    """Exact FP32 MLX reference oracle for paged causal/tree GQA attention."""
    kv_layout = parse_kv_layout(layout)
    bsz, hq, rows, dim = (int(x) for x in q.shape)
    hkv = int(k_pages.shape[1])
    page_size = int(k_pages.shape[2])
    gqa = hq // hkv
    attn_scale = (dim ** -0.5) if scale is None else float(scale)
    tmask_arr, has_tree_mask = _normalize_tree_mask(tree_mask, bsz, rows)

    lens = [int(x) for x in seq_lens.reshape(-1).tolist()]
    ptable = page_table.tolist()
    outs: list[mx.array] = []
    for b in range(bsz):
        vlen = lens[b]
        n_pages = (vlen + page_size - 1) // page_size
        phys = mx.array(ptable[b][:n_pages], dtype=mx.int32)
        k_sel = k_pages[phys].transpose(1, 0, 2, 3).reshape(hkv, n_pages * page_size, dim)[:, :vlen, :]
        if kv_layout == KvLayout.DIM_MAJOR_V:
            v_sel = v_pages[phys].transpose(1, 0, 3, 2).reshape(hkv, n_pages * page_size, dim)[:, :vlen, :]
        else:
            v_sel = v_pages[phys].transpose(1, 0, 2, 3).reshape(hkv, n_pages * page_size, dim)[:, :vlen, :]
        k_exp = mx.repeat(k_sel, gqa, axis=0).astype(mx.float32)  # (Hq, vlen, D)
        v_exp = mx.repeat(v_sel, gqa, axis=0).astype(mx.float32)  # (Hq, vlen, D)
        qb = q[b].astype(mx.float32)  # (Hq, W, D)
        scores = (qb @ k_exp.transpose(0, 2, 1)) * attn_scale  # (Hq, W, vlen)

        prefix = max(0, vlen - rows)
        k_idx = mx.arange(vlen, dtype=mx.int32)[None, :]
        if has_tree_mask:
            pref_ok = k_idx < prefix
            tail_j = mx.maximum(k_idx - prefix, 0)
            tm_b = tmask_arr[b].reshape(rows, 1)
            tail_ok = (k_idx >= prefix) & (((tm_b >> tail_j.astype(mx.uint32)) & mx.array(1, dtype=mx.uint32)) != 0)
            vis = pref_ok | tail_ok
        else:
            q_lim = (prefix + mx.arange(rows, dtype=mx.int32))[:, None]
            vis = k_idx <= q_lim
        scores = mx.where(vis[None, :, :], scores, mx.array(-1e30, dtype=mx.float32))
        probs = mx.softmax(scores, axis=-1, precise=True)
        out_b = (probs @ v_exp).astype(q.dtype)
        outs.append(out_b)
    return mx.stack(outs, axis=0)


def attention_kl_divergence(candidate: mx.array, reference: mx.array) -> float:
    """Symmetric softmax-projection KL proxy over the feature axis (head_dim) for Class C checks."""
    c = candidate.astype(mx.float32)
    r = reference.astype(mx.float32)
    p = mx.softmax(r, axis=-1, precise=True)
    log_p = mx.log(mx.maximum(p, 1e-12))
    q = mx.softmax(c, axis=-1, precise=True)
    log_q = mx.log(mx.maximum(q, 1e-12))
    kl_pq = mx.sum(p * (log_p - log_q), axis=-1)
    kl_qp = mx.sum(q * (log_q - log_p), axis=-1)
    return float(mx.max(0.5 * (kl_pq + kl_qp)).item())


def verify_paged_gqa_parity(
    candidate: mx.array,
    reference: mx.array,
    *,
    max_abs_bound: float = DEFAULT_MAX_ABS_BOUND,
    kl_bound: float = DEFAULT_KL_BOUND,
) -> dict[str, Any]:
    """Compare candidate paged attention output against FP32 reference oracle."""
    _count("oracle.checked")
    diff = mx.abs(candidate.astype(mx.float32) - reference.astype(mx.float32))
    max_abs = float(mx.max(diff).item())
    rms_err = float(mx.sqrt(mx.mean(diff * diff)).item())
    kl = attention_kl_divergence(candidate, reference)
    finite = bool(mx.all(mx.isfinite(candidate)).item())
    passed = finite and (max_abs <= max_abs_bound) and (kl <= kl_bound)
    _count("oracle.passed" if passed else "oracle.failed")
    return {
        "passed": passed,
        "finite": finite,
        "max_abs_err": max_abs,
        "rms_err": rms_err,
        "kl": kl,
        "max_abs_bound": max_abs_bound,
        "kl_bound": kl_bound,
    }


def metal_sources_for_syntax_check() -> dict[str, tuple[str, str]]:
    """Return ``{name: (header, body)}`` for offline Metal 3.1/4.0 syntax verification."""
    return {
        "nax_direct": (_NAX_HEADER, _NAX_DIRECT_SOURCE),
        "nax_split": (_NAX_HEADER, _NAX_SPLIT_SOURCE),
        "simd_direct": (_SIMD_HEADER, _SIMD_DIRECT_SOURCE),
        "simd_split": (_SIMD_HEADER, _SIMD_SPLIT_SOURCE),
        "merge": ("", _MERGE_SOURCE),
    }


__all__ = [
    "BACKEND_ENV",
    "BANK_SCHEMA_VERSION",
    "CUT",
    "DEFAULT_KL_BOUND",
    "DEFAULT_MAX_ABS_BOUND",
    "DUAL_DIE_TARGET_TGS",
    "ENV_SWITCH",
    "KvLayout",
    "MAX_VERIFY_WIDTH",
    "PagedKvBank",
    "SINGLE_DIE_TARGET_TGS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_HEAD_DIMS",
    "attention_kl_divergence",
    "capability_fence",
    "choose_split_kv",
    "contiguous_as_paged",
    "enabled",
    "metal_sources_for_syntax_check",
    "older_fp16_long_winner",
    "pack_kv_pages",
    "paged_gqa_attention",
    "reference_paged_gqa_attention",
    "requested_backend",
    "reset_route_counts",
    "resolve_backend",
    "route_counts",
    "threadgroup_count",
    "verify_paged_gqa_parity",
]
