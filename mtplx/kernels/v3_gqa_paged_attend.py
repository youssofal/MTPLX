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
        max_slots: int = 16,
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

_NAX_CORE = r"""
    constexpr int BK_TILE = 32;
    constexpr int D_SPLITS = D / D_SEG;
    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int bz = int(threadgroup_position_in_grid.z);
    const int ds = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;

    constexpr int M_TOTAL = GQA * W;
    constexpr int Q_BLOCKS = (M_TOTAL + 15) / 16;
    const int b = bz / Q_BLOCKS;
    const int qb = bz - b * Q_BLOCKS;
    const int m_base = qb * 16;
    const int n_splits = int(threadgroups_per_grid.x);

    const int valid_len = int(seq_lens[b]);
    const int prefix_len = metal::max(0, valid_len - W);
    const int page_size = DIM_MAJOR_V ? int(v_pages_shape[3]) : int(k_pages_shape[2]);
    const int max_pages = int(page_table_shape[1]);

    // Cooperative-tensor lane map for 16x32 NAX tile:
    // Each lane owns rows (fm, fm + 8) and 4 contiguous columns (fn .. fn + 3) per 16-wide half.
    const short fm = short(((lane >> 2) & 4u) | ((lane >> 1) & 3u));
    const short fn = short((((lane >> 2) & 2u) | (lane & 1u)) * 4u);
    const int ra = int(fm);
    const int rb = int(fm) + 8;
    const int ma = m_base + ra;
    const int mb = m_base + rb;
    const bool oka = (ma < M_TOTAL);
    const bool okb = (mb < M_TOTAL);
    const int q_row[2] = {oka ? (ma % W) : 0, okb ? (mb % W) : 0};

    uint tmask[2] = {0u, 0u};
    if constexpr (HAS_TREE_MASK) {
        if (oka) tmask[0] = tree_mask[b * W + q_row[0]];
        if (okb) tmask[1] = tree_mask[b * W + q_row[1]];
    } else {
        (void)tree_mask;
    }

    // Shared TG workspace <= 12 KiB even for D=256 (D_SPLITS=2, D_SEG=128):
    //   - q_tg: [D_SPLITS][16 * D_SEG] T -> <= 8 KiB
    //   - exch: [2][32 * 16] float -> 4 KiB (only used for D_SPLITS == 2 score sum)
    threadgroup T q_tg[D_SPLITS][16 * D_SEG];
    threadgroup float exch[D_SPLITS > 1 ? 2 : 1][D_SPLITS > 1 ? (32 * 16) : 1];

    // Stage packed 16 x D_SEG query block into threadgroup memory once before KV walk.
    const int d_off = ds * D_SEG;
    for (int idx = int(lane); idx < 16 * D_SEG; idx += 32) {
        const int r_loc = idx / D_SEG;
        const int d_loc = idx - r_loc * D_SEG;
        const int m_idx = m_base + r_loc;
        T qv = T(0);
        if (m_idx < M_TOTAL) {
            const int qh = kv_head * GQA + (m_idx / W);
            const int qr = m_idx % W;
            qv = q[int64_t(b) * q_strides[0]
                 + int64_t(qh) * q_strides[1]
                 + int64_t(qr) * q_strides[2]
                 + int64_t(d_off + d_loc) * q_strides[3]];
        }
        q_tg[ds][idx] = qv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    using ext2 = metal::dextents<int32_t, 2>;
    using str2 = metal::array<int32_t, 2>;
    using dtensor = metal::tensor<device T, ext2, metal::tensor_inline>;
    using ttensor = metal::tensor<threadgroup T, ext2, metal::tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(
        16, BK_TILE, D_SEG, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(
        16, D_SEG, BK_TILE, false, DIM_MAJOR_V, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
    matmul2d<pv_desc, metal::execution_simdgroup> pv_op;

    ttensor tQ_tg(q_tg[ds], ext2{D_SEG, 16}, str2{1, D_SEG});
    auto Qc = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    Qc.load(tQ_tg.template slice<D_SEG, 16>(0, 0));

    using qct_t = metal::remove_addrspace_t<decltype(Qc)>;
    using kslice_t = decltype(dtensor(const_cast<device T*>(k_pages), ext2{D_SEG, BK_TILE}, str2{1, D})
                              .template slice<D_SEG, BK_TILE>(0, 0));
    using pct_t = decltype(pv_op.template get_left_input_cooperative_tensor<T, T, float>(
        metal::declval<thread decltype(qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>())&>()));
    using vslice_t = decltype(dtensor(const_cast<device T*>(v_pages),
                                      ext2{DIM_MAJOR_V ? BK_TILE : D_SEG, DIM_MAJOR_V ? D_SEG : BK_TILE},
                                      str2{1, DIM_MAJOR_V ? 32 : D})
                              .template slice<DIM_MAJOR_V ? BK_TILE : D_SEG, DIM_MAJOR_V ? D_SEG : BK_TILE>(0, 0));
    auto Oc = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, vslice_t, float>();

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
        Oc[i] = 0.0f;
    }

    // Split logical range [0 .. valid_len) across n_splits lock-free partitions.
    const int raw_chunk = (valid_len + n_splits - 1) / n_splits;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int k_beg = split * chunk_c;
    const int k_end = metal::min(k_beg + chunk_c, valid_len);

    const float scale_log2 = as_type<float>(uint(SCALE_LOG2));
    float m[2] = {-INFINITY, -INFINITY};
    float den[2] = {0.0f, 0.0f};

    const int64_t kp_s0 = k_pages_strides[0];
    const int64_t kp_s1 = k_pages_strides[1];
    const int64_t kp_s2 = k_pages_strides[2];
    const int64_t kp_s3 = k_pages_strides[3];
    const int64_t vp_s0 = v_pages_strides[0];
    const int64_t vp_s1 = v_pages_strides[1];
    const int64_t vp_s2 = v_pages_strides[2];
    const int64_t vp_s3 = v_pages_strides[3];

    for (int tok = k_beg; tok < k_end; ) {
        const int log_page = tok / page_size;
        const int in_page = tok - log_page * page_size;
        const int phys_page = int(page_table[b * max_pages + log_page]);
        const int page_avail = metal::min(page_size - in_page, k_end - tok);
        const int tile_len = metal::min(BK_TILE, page_avail);
        const bool is_full = (tile_len == BK_TILE);
        const bool is_interior = is_full && ((tok + BK_TILE) <= prefix_len);

        const device T* k_ptr = k_pages
            + int64_t(phys_page) * kp_s0
            + int64_t(kv_head) * kp_s1
            + int64_t(in_page) * kp_s2
            + int64_t(d_off) * kp_s3;
        dtensor tK(const_cast<device T*>(k_ptr), ext2{D_SEG, tile_len}, str2{int32_t(kp_s3), int32_t(kp_s2)});

        auto Sc = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, float>();
        if (is_full) {
            auto ks = tK.template slice<D_SEG, BK_TILE>(0, 0);
            qk_op.run(Qc, ks, Sc);
        } else {
            auto ks = tK.slice(0, 0);
            qk_op.run(Qc, ks, Sc);
        }

        // For D = 256 (D_SPLITS == 2), combine both 128-dim half-dot scores across the 2 simdgroups.
        if constexpr (D_SPLITS > 1) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                exch[ds][int(lane) * 16 + i] = Sc[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int other = 1 - ds;
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                Sc[i] += exch[other][int(lane) * 16 + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float tile_max[2] = {-INFINITY, -INFINITY};
        if (is_interior) {
            // Mask-free interior fast path (Class C): zero causal/tree branches or bounds checks.
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const float e = okr ? (Sc[i] * scale_log2) : -INFINITY;
                Sc[i] = e;
                tile_max[h] = metal::max(tile_max[h], e);
            }
        } else {
            // Boundary / partial-page / causal-or-tree tail path.
            #pragma clang loop unroll(full)
            for (int i = 0; i < BK_TILE / 2; ++i) {
                const int h = (i >> 2) & 1;
                const bool okr = (h != 0) ? okb : oka;
                const int k_local = (i >> 3) * 16 + int(fn) + (i & 3);
                float e = -INFINITY;
                if (okr && k_local < tile_len) {
                    const int k_pos = tok + k_local;
                    bool vis = false;
                    if constexpr (HAS_TREE_MASK) {
                        if (k_pos < prefix_len) {
                            vis = true;
                        } else if (k_pos < valid_len) {
                            vis = (((tmask[h] >> uint(k_pos - prefix_len)) & 1u) != 0u);
                        }
                    } else {
                        vis = (k_pos <= (prefix_len + q_row[h]));
                    }
                    if (vis) {
                        e = Sc[i] * scale_log2;
                    }
                }
                Sc[i] = e;
                tile_max[h] = metal::max(tile_max[h], e);
            }
        }

        float m_new[2];
        float alpha[2];
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
            tile_max[r] = metal::max(tile_max[r], simd_shuffle_xor(tile_max[r], 1));
            tile_max[r] = metal::max(tile_max[r], simd_shuffle_xor(tile_max[r], 8));
            m_new[r] = metal::max(m[r], tile_max[r]);
            if (m[r] == -INFINITY) {
                alpha[r] = (m_new[r] == -INFINITY) ? 1.0f : 0.0f;
            } else if (m_new[r] == m[r]) {
                alpha[r] = 1.0f;
            } else {
                alpha[r] = metal::fast::exp2(m[r] - m_new[r]);
            }
            m[r] = m_new[r];
        }

        float sum[2] = {0.0f, 0.0f};
        auto Ph = qk_op.template get_destination_cooperative_tensor<qct_t, kslice_t, T>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < BK_TILE / 2; ++i) {
            const int h = (i >> 2) & 1;
            const float s_val = Sc[i];
            const float p = (s_val == -INFINITY || m_new[h] == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(s_val - m_new[h]);
            Ph[i] = T(p);
            sum[h] += p;
        }
        #pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
            sum[r] += simd_shuffle_xor(sum[r], 1);
            sum[r] += simd_shuffle_xor(sum[r], 8);
            den[r] = metal::fma(den[r], alpha[r], sum[r]);
        }

        // Lazy-rescale (Class C): skip O scaling completely whenever running max did not grow.
        if (!simd_all((alpha[0] == 1.0f) && (alpha[1] == 1.0f))) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < D_SEG / 2; ++i) {
                Oc[i] *= alpha[(i >> 2) & 1];
            }
        }

        auto Pc = pv_op.template get_left_input_cooperative_tensor<T, T, float>(Ph);
        if constexpr (DIM_MAJOR_V) {
            const device T* v_ptr = v_pages
                + int64_t(phys_page) * vp_s0
                + int64_t(kv_head) * vp_s1
                + int64_t(d_off) * vp_s2
                + int64_t(in_page) * vp_s3;
            dtensor tV(const_cast<device T*>(v_ptr), ext2{tile_len, D_SEG}, str2{int32_t(vp_s3), int32_t(vp_s2)});
            if (is_full) {
                auto vs = tV.template slice<BK_TILE, D_SEG>(0, 0);
                pv_op.run(Pc, vs, Oc);
            } else {
                auto vs = tV.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        } else {
            const device T* v_ptr = v_pages
                + int64_t(phys_page) * vp_s0
                + int64_t(kv_head) * vp_s1
                + int64_t(in_page) * vp_s2
                + int64_t(d_off) * vp_s3;
            dtensor tV(const_cast<device T*>(v_ptr), ext2{D_SEG, tile_len}, str2{int32_t(vp_s3), int32_t(vp_s2)});
            if (is_full) {
                auto vs = tV.template slice<D_SEG, BK_TILE>(0, 0);
                pv_op.run(Pc, vs, Oc);
            } else {
                auto vs = tV.slice(0, 0);
                pv_op.run(Pc, vs, Oc);
            }
        }

        tok += tile_len;
    }
"""

_NAX_EPILOGUE_DIRECT = r"""
    // Direct epilogue (split_kv == 1): normalize into q_tg[ds] (16 x D_SEG of T) and scatter
    // strictly active rows m_idx < M_TOTAL to OUT [B, Hq, W, D].
    const float inv[2] = {
        (den[0] > 0.0f) ? (1.0f / den[0]) : 0.0f,
        (den[1] > 0.0f) ? (1.0f / den[1]) : 0.0f,
    };
    auto Oh = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<pct_t>, vslice_t, T>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < D_SEG / 2; ++i) {
        Oh[i] = static_cast<T>(Oc[i] * inv[(i >> 2) & 1]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto os = tQ_tg.template slice<D_SEG, 16>(0, 0);
        Oh.store(os);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < 16 * D_SEG; idx += 32) {
        const int r_loc = idx / D_SEG;
        const int d_loc = idx - r_loc * D_SEG;
        const int m_idx = m_base + r_loc;
        if (m_idx < M_TOTAL) {
            const int qh = kv_head * GQA + (m_idx / W);
            const int qr = m_idx % W;
            const size_t at = ((size_t(b) * size_t(kv_head * 0 + GQA * int(k_pages_shape[1])) + size_t(qh))
                               * size_t(W) + size_t(qr)) * size_t(D) + size_t(d_off + d_loc);
            out[at] = q_tg[ds][idx];
        }
    }
"""

_NAX_EPILOGUE_SPLIT = r"""
    // Lock-free split-KV epilogue (split_kv > 1): scatter FP32 Oc via compact 16x32 TG chunks
    // (<= 4 KiB total) to PART_O [B, NSPLITS, Hq, W, D] and write float2(m, den) to PART_ML.
    const int Hq = GQA * int(k_pages_shape[1]);
    const size_t split_base = (size_t(b) * size_t(n_splits) + size_t(split)) * size_t(Hq) * size_t(W);

    // Cooperative store Oc in 32-column chunks into o_tg[ds] (each chunk = 16x32 floats = 2 KiB).
    // Note: Oc holds D_SEG columns; in NAX cooperative layout, store Oc to o_tg via direct
    // lane-indexed scatter matching NAX's (fm, fn) fragment coordinates!
    // Each lane owns 2 rows (ra=fm, rb=fm+8) and 4 cols per 16-wide sub-block:
    // element i in [0 .. D_SEG/2 - 1] maps to row h=(i>>2)&1, col=(i>>3)*16 + fn + (i&3).
    #pragma clang loop unroll(full)
    for (int i = 0; i < D_SEG / 2; ++i) {
        const int h = (i >> 2) & 1;
        const bool okr = (h != 0) ? okb : oka;
        if (okr) {
            const int m_idx = (h != 0) ? mb : ma;
            const int qh = kv_head * GQA + (m_idx / W);
            const int qr = m_idx % W;
            const int col = (i >> 3) * 16 + int(fn) + (i & 3);
            const size_t at = (split_base + size_t(qh) * size_t(W) + size_t(qr)) * size_t(D)
                            + size_t(d_off + col);
            part_o[at] = Oc[i];
        }
    }
    if (ds == 0 && fn == 0) {
        if (oka) {
            const int qh0 = kv_head * GQA + (ma / W);
            const int qr0 = ma % W;
            const size_t idx0 = split_base + size_t(qh0) * size_t(W) + size_t(qr0);
            *reinterpret_cast<device float2*>(part_ml + idx0 * 2u) =
                float2((den[0] > 0.0f) ? m[0] : -INFINITY, den[0]);
        }
        if (okb) {
            const int qh1 = kv_head * GQA + (mb / W);
            const int qr1 = mb % W;
            const size_t idx1 = split_base + size_t(qh1) * size_t(W) + size_t(qr1);
            *reinterpret_cast<device float2*>(part_ml + idx1 * 2u) =
                float2((den[1] > 0.0f) ? m[1] : -INFINITY, den[1]);
        }
    }
"""

_SIMD_HEADER = r"""
#include <metal_simdgroup_matrix>
"""

_SIMD_CORE = r"""
    constexpr int BK_TILE = 8;
    constexpr int D_CHUNK = 64;
    constexpr int N_DCHUNKS = D / D_CHUNK;
    constexpr int M_TOTAL = GQA * W;
    constexpr int Q_BLOCKS = (M_TOTAL + 7) / 8;
    constexpr int Z_GROUPS = (Q_BLOCKS + QB - 1) / QB;
    constexpr int NTHREADS = 32 * QB;

    const int split = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const int bz = int(threadgroup_position_in_grid.z);
    const int b = bz / Z_GROUPS;
    const int zg = bz - b * Z_GROUPS;
    const int sgi = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const int n_splits = int(threadgroups_per_grid.x);
    const int Hkv = int(k_pages_shape[1]);
    const int Hq = GQA * Hkv;

    const int qb = zg * QB + sgi;
    const int m_base = qb * 8;
    const bool block_live = (m_base < M_TOTAL);

    const int valid_len = int(seq_lens[b]);
    const int prefix_len = metal::max(0, valid_len - W);
    const int page_size = DIM_MAJOR_V ? int(v_pages_shape[3]) : int(k_pages_shape[2]);
    const int max_pages = int(page_table_shape[1]);

    // Compact TG staging (<= 7 KiB total across all D in {64, 128, 256}):
    //   ks_vs_buf: 8 * 64 = 512 floats (2 KiB) for K chunk, 8 * 64 (2 KiB) for V chunk
    //   tile/prob/fac per simdgroup: 3 * QB * 64 floats <= 3 KiB
    threadgroup float ks[8 * D_CHUNK];
    threadgroup float vs[8 * D_CHUNK];
    threadgroup float tile_all[QB][64];
    threadgroup float prob_all[QB][64];
    threadgroup float fac_all[QB][64];
    threadgroup float* tl = tile_all[sgi];
    threadgroup float* pt = prob_all[sgi];
    threadgroup float* fc = fac_all[sgi];

    const float scale_log2 = as_type<float>(uint(SCALE_LOG2));

    // Load Q into per-simdgroup transposed simdgroup_float8x8 registers (qt[D/8]).
    simdgroup_float8x8 qt[D / 8];
    for (int dc = 0; dc < N_DCHUNKS; ++dc) {
        const int d_off = dc * D_CHUNK;
        for (int s2 = 0; s2 < QB; ++s2) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int m_b2 = (zg * QB + s2) * 8;
            for (uint i = tid; i < uint(8 * D_CHUNK); i += uint(NTHREADS)) {
                const int qi2 = int(i / uint(D_CHUNK));
                const int dl = int(i - uint(qi2 * D_CHUNK));
                const int m_idx = m_b2 + qi2;
                float qv = 0.0f;
                if (m_idx < M_TOTAL) {
                    const int qh = kv_head * GQA + (m_idx / W);
                    const int qr = m_idx % W;
                    qv = scale_log2 * float(
                        q[int64_t(b) * q_strides[0]
                        + int64_t(qh) * q_strides[1]
                        + int64_t(qr) * q_strides[2]
                        + int64_t(d_off + dl) * q_strides[3]]
                    );
                }
                ks[i] = qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s2 == sgi) {
                #pragma clang loop unroll(full)
                for (int blk = 0; blk < D_CHUNK / 8; ++blk) {
                    simdgroup_load(qt[dc * (D_CHUNK / 8) + blk], ks + 8 * blk, D_CHUNK, ulong2(0, 0), true);
                }
            }
        }
    }

    simdgroup_float8x8 acc_o[D / 8];
    #pragma clang loop unroll(full)
    for (int b_i = 0; b_i < D / 8; ++b_i) {
        acc_o[b_i] = simdgroup_float8x8(0.0f);
    }

    const uint qi = lane >> 2;
    const uint kp2 = 2u * (lane & 3u);
    const int my_m = m_base + int(qi);
    const bool my_ok = (my_m < M_TOTAL);
    const int my_row = my_ok ? (my_m % W) : 0;
    uint my_tmask = 0u;
    if (HAS_TREE_MASK) {
        if (my_ok) my_tmask = tree_mask[b * W + my_row];
    } else {
        (void)tree_mask;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    const int raw_chunk = (valid_len + n_splits - 1) / n_splits;
    const int chunk_c = (raw_chunk > 0) ? (((raw_chunk + BK_TILE - 1) / BK_TILE) * BK_TILE) : 0;
    const int k_beg = split * chunk_c;
    const int k_end = metal::min(k_beg + chunk_c, valid_len);

    const int64_t kp_s0 = k_pages_strides[0];
    const int64_t kp_s1 = k_pages_strides[1];
    const int64_t kp_s2 = k_pages_strides[2];
    const int64_t kp_s3 = k_pages_strides[3];
    const int64_t vp_s0 = v_pages_strides[0];
    const int64_t vp_s1 = v_pages_strides[1];
    const int64_t vp_s2 = v_pages_strides[2];
    const int64_t vp_s3 = v_pages_strides[3];

    for (int tok = k_beg; tok < k_end; ) {
        const int log_page = tok / page_size;
        const int in_page = tok - log_page * page_size;
        const int phys_page = int(page_table[b * max_pages + log_page]);
        const int page_avail = metal::min(page_size - in_page, k_end - tok);
        const int tile_len = metal::min(BK_TILE, page_avail);
        const bool is_full = (tile_len == BK_TILE);
        const bool is_interior = is_full && ((tok + BK_TILE) <= prefix_len);

        const device T* k_page_base = k_pages + int64_t(phys_page) * kp_s0 + int64_t(kv_head) * kp_s1;
        const device T* v_page_base = v_pages + int64_t(phys_page) * vp_s0 + int64_t(kv_head) * vp_s1;

        // 1. Score S^T = K_tile @ Q^T accumulated across D_CHUNK chunks.
        simdgroup_float8x8 s_t = simdgroup_float8x8(0.0f);
        for (int dc = 0; dc < N_DCHUNKS; ++dc) {
            const int d_off = dc * D_CHUNK;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < uint(8 * D_CHUNK); i += uint(NTHREADS)) {
                const int kt = int(i / uint(D_CHUNK));
                const int dl = int(i - uint(kt * D_CHUNK));
                float kv = 0.0f;
                if (kt < tile_len) {
                    kv = float(k_page_base[int64_t(in_page + kt) * kp_s2 + int64_t(d_off + dl) * kp_s3]);
                }
                ks[i] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                #pragma clang loop unroll(full)
                for (int blk = 0; blk < D_CHUNK / 8; ++blk) {
                    simdgroup_float8x8 kb;
                    simdgroup_load(kb, ks + 8 * blk, D_CHUNK);
                    simdgroup_multiply_accumulate(s_t, kb, qt[dc * (D_CHUNK / 8) + blk], s_t);
                }
            }
        }

        // 2. Online softmax + lazy rescale.
        bool skip_scale = true;
        if (block_live) {
            simdgroup_store(s_t, tl, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float e0 = -INFINITY;
            float e1 = -INFINITY;
            if (is_interior) {
                if (my_ok) {
                    e0 = tl[kp2 * 8u + qi];
                    e1 = tl[(kp2 + 1u) * 8u + qi];
                }
            } else if (my_ok) {
                for (int pair = 0; pair < 2; ++pair) {
                    const int k_local = int(kp2) + pair;
                    if (k_local < tile_len) {
                        const int k_pos = tok + k_local;
                        bool vis = false;
                        if (HAS_TREE_MASK) {
                            if (k_pos < prefix_len) {
                                vis = true;
                            } else if (k_pos < valid_len) {
                                vis = (((my_tmask >> uint(k_pos - prefix_len)) & 1u) != 0u);
                            }
                        } else {
                            vis = (k_pos <= (prefix_len + my_row));
                        }
                        if (vis) {
                            if (pair == 0) e0 = tl[kp2 * 8u + qi];
                            else e1 = tl[(kp2 + 1u) * 8u + qi];
                        }
                    }
                }
            }

            float tile_max = metal::max(e0, e1);
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(1)));
            tile_max = metal::max(tile_max, simd_shuffle_xor(tile_max, ushort(2)));
            const float m_new = metal::max(m_run, tile_max);
            float alpha = 1.0f;
            if (m_run == -INFINITY) {
                alpha = (m_new == -INFINITY) ? 1.0f : 0.0f;
            } else if (m_new != m_run) {
                alpha = metal::fast::exp2(m_run - m_new);
            }
            const float p0 = (e0 == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::fast::exp2(e0 - m_new);
            const float p1 = (e1 == -INFINITY || m_new == -INFINITY) ? 0.0f : metal::fast::exp2(e1 - m_new);
            float part_sum = p0 + p1;
            part_sum += simd_shuffle_xor(part_sum, ushort(1));
            part_sum += simd_shuffle_xor(part_sum, ushort(2));
            l_run = metal::fma(l_run, alpha, part_sum);
            m_run = m_new;
            pt[qi * 8u + kp2] = p0;
            pt[qi * 8u + kp2 + 1u] = p1;
            skip_scale = simd_all(alpha == 1.0f);
            if (!skip_scale) {
                fc[qi * 8u + kp2] = alpha;
                fc[qi * 8u + kp2 + 1u] = alpha;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3. Accumulate O += P @ V across D_CHUNK chunks (DIM_MAJOR_V uses coalesced loads + HW transpose).
        simdgroup_float8x8 p8, f8;
        if (block_live) {
            simdgroup_load(p8, pt, 8);
            if (!skip_scale) {
                simdgroup_load(f8, fc, 8);
            }
        }
        for (int dc = 0; dc < N_DCHUNKS; ++dc) {
            const int d_off = dc * D_CHUNK;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (DIM_MAJOR_V) {
                // Coalesced loads along page_size (innermost stride vp_s3 == 1):
                // store vs as [D_CHUNK, 8] so simdgroup_load(..., transpose=true) yields [8, 8].
                for (uint i = tid; i < uint(D_CHUNK * 8); i += uint(NTHREADS)) {
                    const int dl = int(i >> 3);
                    const int vt = int(i & 7u);
                    float vv = 0.0f;
                    if (vt < tile_len) {
                        vv = float(v_page_base[int64_t(d_off + dl) * vp_s2 + int64_t(in_page + vt) * vp_s3]);
                    }
                    vs[i] = vv;
                }
            } else {
                // Token-major V: coalesced loads along D (vp_s3 == 1) into vs [8, D_CHUNK].
                for (uint i = tid; i < uint(8 * D_CHUNK); i += uint(NTHREADS)) {
                    const int vt = int(i / uint(D_CHUNK));
                    const int dl = int(i - uint(vt * D_CHUNK));
                    float vv = 0.0f;
                    if (vt < tile_len) {
                        vv = float(v_page_base[int64_t(in_page + vt) * vp_s2 + int64_t(d_off + dl) * vp_s3]);
                    }
                    vs[i] = vv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (block_live) {
                #pragma clang loop unroll(full)
                for (int blk = 0; blk < D_CHUNK / 8; ++blk) {
                    simdgroup_float8x8 vb;
                    if (DIM_MAJOR_V) {
                        simdgroup_load(vb, vs + (8 * blk) * 8, 8, ulong2(0, 0), true);
                    } else {
                        simdgroup_load(vb, vs + 8 * blk, D_CHUNK);
                    }
                    const int ob = dc * (D_CHUNK / 8) + blk;
                    if (!skip_scale) {
                        acc_o[ob].thread_elements()[0] *= f8.thread_elements()[0];
                        acc_o[ob].thread_elements()[1] *= f8.thread_elements()[1];
                    }
                    simdgroup_multiply_accumulate(acc_o[ob], p8, vb, acc_o[ob]);
                }
            }
        }

        tok += tile_len;
    }
"""

_SIMD_EPILOGUE_DIRECT = r"""
    if (!block_live) return;
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (int blk = 0; blk < D / 8; ++blk) {
        simdgroup_store(acc_o[blk], tl, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_ok) {
            const int qh = kv_head * GQA + (my_m / W);
            const int qr = my_m % W;
            const size_t base = ((size_t(b) * size_t(Hq) + size_t(qh)) * size_t(W) + size_t(qr)) * size_t(D)
                              + size_t(blk * 8);
            out[base + kp2] = static_cast<T>(tl[qi * 8u + kp2] * inv_l);
            out[base + kp2 + 1u] = static_cast<T>(tl[qi * 8u + kp2 + 1u] * inv_l);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

_SIMD_EPILOGUE_SPLIT = r"""
    if (!block_live) return;
    const size_t split_base = (size_t(b) * size_t(n_splits) + size_t(split)) * size_t(Hq) * size_t(W);
    for (int blk = 0; blk < D / 8; ++blk) {
        simdgroup_store(acc_o[blk], tl, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_ok) {
            const int qh = kv_head * GQA + (my_m / W);
            const int qr = my_m % W;
            const size_t base = (split_base + size_t(qh) * size_t(W) + size_t(qr)) * size_t(D)
                              + size_t(blk * 8);
            part_o[base + kp2] = tl[qi * 8u + kp2];
            part_o[base + kp2 + 1u] = tl[qi * 8u + kp2 + 1u];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if ((lane & 3u) == 0u && my_ok) {
        const int qh = kv_head * GQA + (my_m / W);
        const int qr = my_m % W;
        const size_t idx = split_base + size_t(qh) * size_t(W) + size_t(qr);
        *reinterpret_cast<device float2*>(part_ml + idx * 2u) =
            float2((l_run > 0.0f) ? m_run : -INFINITY, l_run);
    }
"""

_MERGE_SOURCE = r"""
    // Lock-free cooperative log2-domain LSE merge across split_kv partitions.
    // Grid: (D * Hq, W, B); Threadgroup: (D, 1, 1) with D in {64, 128, 256}.
    constexpr int MAX_TG_SPLITS = 128;
    constexpr int NSG = (D + 31) / 32;
    const int hq = int(threadgroup_position_in_grid.x);
    const int qr = int(threadgroup_position_in_grid.y);
    const int b = int(threadgroup_position_in_grid.z);
    const int d = int(thread_position_in_threadgroup.x);
    if (d >= D) return;

    const int n_splits = int(part_ml_shape[1]);
    const int Hq = int(part_ml_shape[2]);
    const int W_rows = int(part_ml_shape[3]);
    const size_t stride_s = size_t(Hq) * size_t(W_rows);
    const size_t base_bh = (size_t(b) * size_t(n_splits)) * stride_s
                         + size_t(hq) * size_t(W_rows) + size_t(qr);

    threadgroup float tg_w[MAX_TG_SPLITS];
    threadgroup float tg_m[NSG];
    threadgroup float tg_l[NSG];

    float denom = 0.0f;
    float acc = 0.0f;

    if (n_splits <= MAX_TG_SPLITS && (D % 32) == 0) {
        const int sg = d >> 5;
        const int lane = d & 31;
        float local_m = -INFINITY;
        for (int s = d; s < n_splits; s += D) {
            local_m = metal::max(local_m, part_ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        local_m = simd_max(local_m);
        if (lane == 0) tg_m[sg] = local_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float big = -INFINITY;
        for (int g = 0; g < NSG; ++g) {
            big = metal::max(big, tg_m[g]);
        }

        float local_l = 0.0f;
        for (int s = d; s < n_splits; s += D) {
            const float2 ms = *reinterpret_cast<const device float2*>(
                part_ml + (base_bh + size_t(s) * stride_s) * 2u
            );
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            tg_w[s] = w;
            local_l = metal::fma(ms.y, w, local_l);
        }
        local_l = simd_sum(local_l);
        if (lane == 0) tg_l[sg] = local_l;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int g = 0; g < NSG; ++g) {
            denom += tg_l[g];
        }
        for (int s = 0; s < n_splits; ++s) {
            const float w = tg_w[s];
            if (w != 0.0f) {
                acc = metal::fma(part_o[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    } else {
        float big = -INFINITY;
        for (int s = 0; s < n_splits; ++s) {
            big = metal::max(big, part_ml[(base_bh + size_t(s) * stride_s) * 2u]);
        }
        for (int s = 0; s < n_splits; ++s) {
            const float2 ms = *reinterpret_cast<const device float2*>(
                part_ml + (base_bh + size_t(s) * stride_s) * 2u
            );
            const float w = (ms.x == -INFINITY || big == -INFINITY)
                ? 0.0f
                : metal::fast::exp2(ms.x - big);
            if (w != 0.0f) {
                denom = metal::fma(ms.y, w, denom);
                acc = metal::fma(part_o[(base_bh + size_t(s) * stride_s) * size_t(D) + size_t(d)], w, acc);
            }
        }
    }

    const size_t at = ((size_t(b) * size_t(Hq) + size_t(hq)) * size_t(W_rows) + size_t(qr)) * size_t(D) + size_t(d);
    out[at] = static_cast<T>((denom > 0.0f) ? (acc / denom) : 0.0f);
"""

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
