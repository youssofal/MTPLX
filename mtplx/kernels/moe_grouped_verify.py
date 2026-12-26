# Portions of this file are adapted from MLX.
# Copyright (c) 2024 Apple Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Class-A bit-exact expert-coalesced + shared-fused MoE verify kernels.

Fuses routed experts, shared expert (``gate+up+SwiGLU``, ``shared_expert_gate``
sigmoid, and ``down``), weighted routed combine, and optional hyper-connection
residual write across decode and speculative verify widths ``M = 1..16``:

* **Narrow widths (``M <= 3``, ``E % 128 == 0``, ``E <= 512``) — 3 launches/layer:**
  1. ``route_logits``: router logits ``[M, E]`` (+ ``shared_logits [M]``).
  2. ``folded_route_glu_shared``: per-row inline ``softmax + top-k + renorm``
     (zero CSR overhead) + split routed ``gate+up+SwiGLU`` + appended
     lightweight shared ``gate+up+SwiGLU`` TGs on a 2D grid.
  3. ``fused_routed_down_shared``: single-launch routed down + parallel shared
     down SG + exact stride-8 combine + gated shared add + optional hyper
     residual write.
* **Verify widths (``4 <= M <= 10``) — 4 launches/layer:**
  1. ``route_logits`` (high-occupancy 1–4 rows/TG saturating all GPU cores).
  2. ``route_tail_grouped`` (single-TG fused softmax + top-K + CSR, including
     2-pass looping for ``E = 512`` at ``M = 9..16`` with zero extra launch).
  3. ``grouped_routed_glu_shared``: coalesced unique-expert routed
     ``gate+up+SwiGLU`` + appended lightweight shared ``gate+up+SwiGLU`` TGs.
  4. ``fused_routed_down_shared``: single-launch routed + shared down + combine
     + optional residual write (works across Q4/Q8, g32/g64, fast/plain,
     BF16/FP16, with or without residual or shared expert).
* **Wide copy-window widths (``11 <= M <= 16``) — 5 launches/layer:**
  Uses coalesced ``grouped_routed_down`` + ``reduce_shared_residual`` so each
  active expert's down weights are read once across all sharing rows.
* **Zero-copy 1-expert view binding (``one_expert_view``):**
  Binds ``mx.contiguous(w)[:1]`` (same ``MTLBuffer``, offset 0, full backing
  length) on 3D stacked ``[E, ...]`` expert tensors so MLX's command-buffer size
  limiter never fragments MoE layers into 40–87 command buffers on eager/fallback
  paths while preserving full pinned buffers inside native ``ReplaySite``.
* **Clean shared-expert fallback:**
  Automatically fuses shared expert weights when present and supported
  (including independent ``shared_expert_gate`` quantization), and cleanly runs
  routed-only fused kernels + stock shared fallback when a block has no shared
  expert or a differently quantized shared expert.

Preserves MLX 0.32.2's exact ``qmv_fast_impl`` / ``qmv_impl`` (at ``M = 1`` and
routed experts), ``qmv_wide_impl`` (at ``M >= 2`` router/shared),
``col_reduce_small`` stride-8 reduction, and 16-bit rounding boundaries
bit-for-bit (Class A, including ``-0.0`` sign and sharp cancelling inputs).

Supported architectures and packings:
* ``Qwen4-35B-A3B`` (``H=2048, I=512, shared_I=512, E=256, K=8``)
* ``Qwen3.8-Flash-Next`` (``H=2560, I=640/1024, shared_I=640/1024, E=512, K=10``)
* General ``(H, I, E, K)`` with ``H % 64 == 0``, ``I % 8 == 0``,
  ``1 <= K <= 16``, ``1 <= M <= 16``, ``M * K <= 256``
* ``bits in (4, 8)``, ``group_size in (32, 64)`` across ``bfloat16`` & ``float16``.
"""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any, Iterator, NamedTuple, Optional, Sequence

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect
from mtplx.engine import builder as _engine_builder
from mtplx.kernels import launch_cuts, one_read_group, one_read_rows, rotated_rows
from mtplx.kernels.first_use import loading, of_this_load
from mtplx.kernels import moe_persistent_m27 as _m27
from mtplx.kernels import qwen4_m4_stage3 as _stage3_k
from mtplx.kernels.qwen4_stream_dtype import (
    SUPPORTED_STREAM_DTYPES as SUPPORTED_DTYPES,
    check_stream_dtype,
    kernel_suffix,
    specialize,
)

CUT = "moe_grouped_verify"

MIN_ROWS = 1
MAX_ROWS = 64
MIN_TOP_K = 1
MAX_TOP_K = 16
MAX_PAIRS = 640
#: Maximum width at which ``softmax + top-k`` folds directly into ``gate+up``.
FOLD_ROUTE_MAX_ROWS = 3
#: Row chunk width processed per register pass inside coalesced QMV kernels.
_CHUNK = 4

SUPPORTED_BITS = (4, 8)
SUPPORTED_GROUPS = (32, 64)
SUPPORTED_MODES = ("affine", "lut4_lm")
LM4_MAG_EXACT: tuple[float, ...] = (
    0.12841796875,
    0.387939453125,
    0.65673828125,
    0.9423828125,
    1.255859375,
    1.6181640625,
    2.068359375,
    2.732421875,
)

_ATTR = "_mtplx_moe_grouped_verify"
_PACKING_ATTR = "_mtplx_moe_grouped_packing"
_GEOM_ATTR = "_mtplx_moe_grouped_geom"
_DTYPE_ATTR = "_mtplx_moe_grouped_dtype"
_DOWN_MODE_ATTR = "_mtplx_moe_grouped_down_mode"
#: Widths above ``PIECE`` that have been through their check, whatever it said.
_CHECKED_ATTR = "_mtplx_moe_grouped_checked"
#: Every width up to here is checked when the model loads. A wider one is the idle server's to check
#: (``batching/group_rehearsal.py``): on 4-bit experts that takes seconds, and nobody waits for it.
PIECE = 16
_VIEW1_ATTR = "_mtplx_moe_grouped_view1"
_STAGED_NAX_ROWS_ATTR = "_mtplx_moe_staged_nax_rows"
_STAGED_NAX_OK_ATTR = "_mtplx_moe_staged_nax_ok"
_STAGED_NAX_DECLINED_ATTR = "_mtplx_moe_staged_nax_declined"
_WIDE_FUSED_ROUTE_ROWS_ATTR = "_mtplx_moe_wide_fused_route_rows"
_WIDE_FUSED_ROUTE_DECLINED_ATTR = "_mtplx_moe_wide_fused_route_declined"
#: Minimum row width for unlocking FP32-accumulated M5+ NAX grouped MoE in Lossless mode.
#: Narrow/solo Lossless widths (M <= 16) stay strictly on the exact Class-A fused path.
LOSSLESS_STAGED_NAX_MIN_ROWS = 17

_ENGAGED: set[tuple[int, str, str]] = set()
_REPORT: dict[str, Any] = {}


class GroupedMoePacking(NamedTuple):
    """Quantization packing of an MoE block served by ``moe_grouped_verify``."""

    routed_bits: int = 4
    routed_group: int = 32
    shared_bits: int = 8
    shared_group: int = 64
    router_bits: int = 8
    router_group: int = 64
    shared_gate_bits: int = 0
    shared_gate_group: int = 0
    has_shared: bool = True
    routed_down_bits: Optional[int] = None
    routed_down_group: Optional[int] = None
    routed_mode: str = "affine"
    routed_down_mode: str = "affine"
    routed_h32: bool = False
    routed_down_h32: bool = False

    @property
    def eff_shared_gate_bits(self) -> int:
        return int(self.shared_gate_bits) if int(self.shared_gate_bits) else int(self.shared_bits)

    @property
    def eff_shared_gate_group(self) -> int:
        return int(self.shared_gate_group) if int(self.shared_gate_group) else int(self.shared_group)

    @property
    def eff_routed_down_bits(self) -> int:
        return int(self.routed_bits) if self.routed_down_bits is None else int(self.routed_down_bits)

    @property
    def eff_routed_down_group(self) -> int:
        return int(self.routed_group) if self.routed_down_group is None else int(self.routed_down_group)

    @property
    def eff_routed_down_mode(self) -> str:
        return str(self.routed_down_mode)

    @property
    def has_lut4(self) -> bool:
        return self.routed_mode == "lut4_lm" or self.eff_routed_down_mode == "lut4_lm"


BARE_SPEED = GroupedMoePacking(
    routed_bits=4, routed_group=64, shared_bits=4, shared_group=64
)
OPTIMIZED_SPEED = GroupedMoePacking(
    routed_bits=4, routed_group=32, shared_bits=8, shared_group=64
)
OPTIMIZED_QUALITY = GroupedMoePacking(
    routed_bits=8, routed_group=64, shared_bits=8, shared_group=64
)


class GroupedMoeGeometry(NamedTuple):
    """Static geometry of a verified MoE block."""

    hidden: int = 2048
    num_experts: int = 256
    top_k: int = 8
    inter: int = 512
    shared_inter: int = 512
    hc_count: int = 4
    norm_topk_prob: bool = True


class ExpertGroups(NamedTuple):
    """Compact CSR expert-grouping tables produced on GPU with static shapes."""

    unique_experts: mx.array  # [P] uint32
    pair_offsets: mx.array    # [P + 1] uint32
    pair_indices: mx.array    # [P] uint32 (flat pair_idx = row * K + k_slot)
    num_unique: mx.array      # [1] uint32
    indirect_grid: Optional[mx.array] = None  # optional [6] uint32 MtplxMoeIndirectGrid (24 B)


# One thread per expert. Each bit records an original (token, choice) position.
# Enumerating set bits in order makes the sort stable even for repeated IDs.
_WIDE_SCHEDULE_SOURCE = r"""
    const uint e = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint WORDS = (PAIRS + 31) / 32;
    threadgroup atomic_uint slots[WORDS][256];
    threadgroup uint2 totals[8];
    static_assert(sizeof(slots) + sizeof(totals) <= 24576u, "wide schedule TG SRAM exceeds 24 KiB");
    for (uint w = 0u; w < WORDS; ++w)
        atomic_store_explicit(&slots[w][e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = e; p < uint(PAIRS); p += 256u) {
        const uint eid = ids[p];
        if (eid < 256u) {
            atomic_fetch_or_explicit(&slots[p >> 5u][eid], 1u << (p & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask[WORDS], count = 0u;
    for (uint w = 0u; w < WORDS; ++w) {
        mask[w] = atomic_load_explicit(&slots[w][e], memory_order_relaxed);
        count += popcount(mask[w]);
    }
    const uint2 size = uint2((count + 63u) / 64u, count);
    uint2 base = simd_prefix_exclusive_sum(size);
    const uint2 subtotal = simd_sum(size);
    if (thread_index_in_simdgroup == 0u) totals[sg] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0u; i < sg; ++i) base += totals[i];
    tile_start[e] = int(base.x);
    row_start[e] = int(base.y);
    if (e == 255u) {
        tile_start[256] = int(base.x + size.x);
        row_start[256] = int(base.y + size.y);
    }
    uint dst = base.y;
    for (uint w = 0u; w < WORDS; ++w) {
        for (uint bits = mask[w]; bits != 0u; bits &= bits - 1u) {
            const uint src = (w << 5u) + ctz(bits);
            row_map[dst] = src >> 3u;
            sorted_ids[dst] = e;
            inverse[src] = dst++;
        }
    }
"""


_WIDE_DIRECT_SCHEDULE_SOURCE = r"""
    const uint e = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    constexpr uint WORDS = (PAIRS + 31) / 32;
    threadgroup atomic_uint slots[WORDS][256];
    threadgroup uint2 totals[8];
    static_assert(sizeof(slots) + sizeof(totals) <= 24576u, "wide direct schedule TG SRAM exceeds 24 KiB");
    for (uint w = 0u; w < WORDS; ++w)
        atomic_store_explicit(&slots[w][e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = e; p < uint(PAIRS); p += 256u) {
        const uint eid = ids[p];
        if (eid < 256u) {
            atomic_fetch_or_explicit(&slots[p >> 5u][eid], 1u << (p & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask[WORDS];
    uint count = 0u;
    for (uint w = 0u; w < WORDS; ++w) {
        mask[w] = atomic_load_explicit(&slots[w][e], memory_order_relaxed);
        count += popcount(mask[w]);
    }
    const uint nt = (count + 31u) >> 5u;
    const uint2 size = uint2(nt, count);
    uint2 base = simd_prefix_exclusive_sum(size);
    const uint2 subtotal = simd_sum(size);
    if (thread_index_in_simdgroup == 0u) totals[sg] = subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint active = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        if (i < sg) {
            base += totals[i];
        }
        active += totals[i].x;
    }
    for (uint t = 0u; t < nt; ++t) {
        const uint row0 = base.y + (t << 5u);
        const uint trows = min(32u, count - (t << 5u));
        reinterpret_cast<device uint4*>(tile_desc)[base.x + t] = uint4(row0, e, trows, 0u);
    }
    if (e == 0u) {
        tile_count[0] = active;
        indirect_grid[0] = 16u;
        indirect_grid[1] = active;
        indirect_grid[2] = 1u;
        indirect_grid[3] = 32u;
        indirect_grid[4] = active;
        indirect_grid[5] = 1u;
    }
    for (uint z = active + e; z < uint(PAIRS); z += 256u) {
        reinterpret_cast<device uint4*>(tile_desc)[z] = uint4(0u, 0u, 0u, 0u);
    }
    uint dst = base.y;
    for (uint w = 0u; w < WORDS; ++w) {
        for (uint bits = mask[w]; bits != 0u; bits &= bits - 1u) {
            const uint src = (w << 5u) + ctz(bits);
            row_map[dst] = src >> 3u;
            sorted_ids[dst] = e;
            inverse[src] = dst++;
        }
    }
"""


@lru_cache(maxsize=1)
def _wide_schedule_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_moe_wide_schedule",
        input_names=["ids"],
        output_names=["row_map", "sorted_ids", "inverse", "tile_start", "row_start"],
        source=_WIDE_SCHEDULE_SOURCE,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _wide_direct_schedule_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_moe_wide_direct_schedule",
        input_names=["ids"],
        output_names=[
            "row_map", "sorted_ids", "inverse", "tile_desc", "tile_count", "indirect_grid",
        ],
        source=_WIDE_DIRECT_SCHEDULE_SOURCE,
        ensure_row_contiguous=True,
    )


def wide_schedule(indices: mx.array):
    """Stable expert order and tile schedule for a wide depth-two Qwen4 verify."""
    if indices.dtype != mx.uint32 or indices.shape not in ((6, 3, 8), (7, 3, 8), (8, 3, 8)):
        raise ValueError("expected depth-two Qwen4 verification with 6 to 8 sessions")
    pairs = int(indices.size)
    from mtplx.attention_context import current_attention_phase
    from mtplx.kernels import prefill_moe_tiles

    if current_attention_phase() == "decode_verify" and prefill_moe_tiles._verify_wide_direct_ready():
        row_map, ids, inverse, tile_desc, tile_count, indirect_grid = _wide_direct_schedule_kernel()(
            inputs=[indices],
            template=[("PAIRS", pairs)],
            grid=(256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(pairs,), (pairs,), (pairs,), (pairs, 4), (1,), (6,)],
            output_dtypes=[mx.uint32] * 6,
        )
        sched = prefill_moe_tiles.DirectTileSchedule(
            tile_desc=tile_desc,
            tile_count=tile_count,
            indirect_grid=indirect_grid,
            bm=32,
            experts=256,
            rows=pairs,
            max_tiles=pairs,
            col_gu=16,
            col_dn=32,
            idx=ids,
        )
        return row_map, ids, inverse, sched
    row_map, ids, inverse, tiles, rows = _wide_schedule_kernel()(
        inputs=[indices],
        template=[("PAIRS", pairs)],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(pairs,)] * 3 + [(257,)] * 2,
        output_dtypes=[mx.uint32] * 3 + [mx.int32] * 2,
    )
    return row_map, ids, inverse, (tiles, rows)


_STAGED_NAX_MOD: Any = None


def _staged_nax() -> Any:
    """Return cached ``mtplx.kernels.moe_staged_nax`` module without per-call import cost."""

    global _STAGED_NAX_MOD
    if _STAGED_NAX_MOD is None:
        from mtplx.kernels import moe_staged_nax as _mod

        _STAGED_NAX_MOD = _mod
    return _STAGED_NAX_MOD


_FWHT32_INLINE_HDR = """
    constant constexpr float kMgvInvSqrt32 = 0.17677669529663687f;

    inline float mgv_fwht32_lane(float v, uint lane) {
        #pragma clang loop unroll(full)
        for (uint step = 0u; step < 5u; ++step) {
            const uint mask = 1u << step;
            const float peer = simd_shuffle_xor(v, ushort(mask));
            v = ((lane & mask) != 0u) ? (peer - v) : (v + peer);
        }
        return v * kMgvInvSqrt32;
    }
"""


# ---------------------------------------------------------------------------
# Zero-copy 1-expert view binding (avoids MLX 50 MB CB fragmentation)
# ---------------------------------------------------------------------------


def one_expert_view(arr: mx.array) -> mx.array:
    """Return a zero-copy 1-expert slice ``arr[:1]`` over a contiguous 3D tensor.

    Ensures ``arr`` is row-contiguous *before* taking ``[:1]`` so MLX never
    materializes a truncated 1-expert copy of a strided/transposed tensor.
    For an already-contiguous ``[E, N, K]`` weight tensor, ``mx.contiguous`` is
    a zero-launch metadata no-op and ``[:1]`` shares the exact same ``MTLBuffer``
    at offset 0 with full backing buffer length (preserving ``ReplaySite``
    weight pinning while reducing MLX's command-buffer byte accounting by ``E``x).
    """

    if arr.ndim < 3 or int(arr.shape[0]) <= 1:
        return arr
    return mx.contiguous(arr)[:1]


def _routed_gu_tensors(routed: Any) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    if str(getattr(routed, "mode", "affine")) == "lut4_lm":
        return routed.gu_lut4_weight, routed.gu_scales, None
    return routed.gu_weight, routed.gu_scales, routed.gu_biases


def _routed_down_tensors(down_proj: Any) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    if str(getattr(down_proj, "mode", "affine")) == "lut4_lm":
        return down_proj.lut4_weight, down_proj.scales, None
    return down_proj.weight, down_proj.scales, down_proj.biases


def _maybe_view1(
    w: mx.array, s: mx.array, b: Optional[mx.array], *, use_one_expert_view: bool = True
) -> tuple[mx.array, mx.array, Optional[mx.array]]:
    if not use_one_expert_view:
        return w, s, b
    return one_expert_view(w), one_expert_view(s), (None if b is None else one_expert_view(b))


def _cached_routed_views(
    block: Any,
    *,
    use_one_expert_view: bool = True,
) -> tuple[tuple[mx.array, mx.array, Optional[mx.array]], tuple[mx.array, mx.array, Optional[mx.array]]]:
    """Return (gu_pack, down_pack) for ``block.switch_mlp``, caching evaluated ``[:1]`` views."""

    routed = block.switch_mlp
    raw_gu = _routed_gu_tensors(routed)
    raw_dn = _routed_down_tensors(routed.down_proj)
    if not use_one_expert_view:
        return raw_gu, raw_dn
    key = tuple(0 if t is None else id(t) for t in (*raw_gu, *raw_dn))
    cached = getattr(block, _VIEW1_ATTR, None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    gu_v1 = tuple(None if t is None else one_expert_view(t) for t in raw_gu)
    dn_v1 = tuple(None if t is None else one_expert_view(t) for t in raw_dn)
    return gu_v1, dn_v1  # type: ignore[return-value]


def _prime_routed_views(block: Any) -> None:
    """Pre-evaluate and cache ``[:1]`` views at install time (zero per-step slice ops)."""

    routed = block.switch_mlp
    raw_gu = _routed_gu_tensors(routed)
    raw_dn = _routed_down_tensors(routed.down_proj)
    gu_v1 = tuple(None if t is None else one_expert_view(t) for t in raw_gu)
    dn_v1 = tuple(None if t is None else one_expert_view(t) for t in raw_dn)
    to_eval = [t for t in (*gu_v1, *dn_v1) if t is not None]
    if to_eval:
        mx.eval(*to_eval)
    key = tuple(0 if t is None else id(t) for t in (*raw_gu, *raw_dn))
    setattr(block, _VIEW1_ATTR, (key, gu_v1, dn_v1))


# ---------------------------------------------------------------------------
# Activation and shared-gate lookup tables (exact at all 65,536 16-bit values)
# ---------------------------------------------------------------------------


def _all_16bit(dtype: Any) -> mx.array:
    check_stream_dtype(dtype, "moe_grouped_verify table dtype")
    return mx.view(mx.arange(1 << 16, dtype=mx.uint32).astype(mx.uint16), dtype)


@lru_cache(maxsize=4)
def silu_table(dtype: Any = mx.bfloat16, *, compiled: bool = True) -> mx.array:
    """``silu(gate)`` at every 16-bit input of ``dtype`` for the requested lowering."""

    values = _all_16bit(dtype)
    ones = mx.ones((1 << 16,), dtype=dtype)
    fn = (
        mx.compile(lambda g, u: nn.silu(g) * u)
        if compiled
        else (lambda g, u: nn.silu(g) * u)
    )
    table = fn(values, ones)
    mx.eval(table)
    return table


@lru_cache(maxsize=2)
def _silu_tables_agree(dtype: Any) -> bool:
    return launch_cuts.bits_equal(
        silu_table(dtype, compiled=True),
        silu_table(dtype, compiled=False),
    )


@lru_cache(maxsize=4)
def gate_table(dtype: Any = mx.bfloat16, *, fused: bool = True) -> mx.array:
    """Shared-expert gate sigmoid at every 16-bit input of ``dtype``."""

    values = _all_16bit(dtype)
    if fused:
        ones = mx.ones((1 << 16,), dtype=dtype)
        table = mx.compile(lambda x, o: mx.sigmoid(x) * o)(values, ones)
    else:
        table = mx.sigmoid(values)
    mx.eval(table)
    return table


def _tables_for_context(dtype: Any, context: Optional[str]) -> tuple[mx.array, mx.array]:
    if context is None:
        context = launch_cuts.call_context() or launch_cuts.COMPILED
    compiled = context == launch_cuts.COMPILED
    silu = silu_table(dtype, compiled=(True if _silu_tables_agree(dtype) else compiled))
    fused_gate = context != launch_cuts.EAGER_PLAIN
    gates = gate_table(dtype, fused=fused_gate)
    return silu, gates


# ---------------------------------------------------------------------------
# Geometry, packing, and capability helpers
# ---------------------------------------------------------------------------


def routed_uses_fast(in_dim: int, out_dim: int, bits: int) -> bool:
    """True when MLX 0.32.2's affine ``gather_qmm`` / ``qmv`` picks ``qmv_fast_impl``."""

    fast_block = 512 if int(bits) == 4 else 256
    return int(in_dim) % fast_block == 0 and int(out_dim) % 8 == 0


def can_fold_route(rows: int, num_experts: int) -> bool:
    """True when ``softmax + top-k`` folds directly into the ``gate+up`` launch."""

    m, e = int(rows), int(num_experts)
    return 1 <= m <= FOLD_ROUTE_MAX_ROWS and e % 128 == 0 and 128 <= e <= 512


def supported(
    hidden: int,
    intermediate: int,
    num_experts: int,
    top_k: int,
    *,
    rows: int = 4,
    routed_bits: int = 4,
    routed_group: int = 32,
    routed_down_bits: Optional[int] = None,
    routed_down_group: Optional[int] = None,
    routed_mode: str = "affine",
    routed_down_mode: Optional[str] = None,
    routed_h32: bool = False,
    routed_down_h32: bool = False,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_inter: Optional[int] = None,
    router_bits: int = 8,
    router_group: int = 64,
    shared_gate_bits: Optional[int] = None,
    shared_gate_group: Optional[int] = None,
    has_shared: bool = True,
    hc_count: int = 4,
    dtype: Any = mx.bfloat16,
) -> bool:
    """Capability gate for coalesced + shared-fused MoE verify kernels."""

    h = int(hidden)
    inter = int(intermediate)
    e = int(num_experts)
    k = int(top_k)
    m = int(rows)
    rb, rg = int(routed_bits), int(routed_group)
    rdb = rb if routed_down_bits is None else int(routed_down_bits)
    rdg = rg if routed_down_group is None else int(routed_down_group)
    rm = str(routed_mode)
    rdm = rm if routed_down_mode is None else str(routed_down_mode)
    rtb, rtg = int(router_bits), int(router_group)
    hc = int(hc_count)

    if dtype not in SUPPORTED_DTYPES:
        return False
    if rm not in SUPPORTED_MODES or rdm not in SUPPORTED_MODES:
        return False
    if rm == "lut4_lm" and rb != 4:
        return False
    if rdm == "lut4_lm" and rdb != 4:
        return False
    if routed_h32 and rm != "lut4_lm":
        return False
    if routed_down_h32 and rdm != "lut4_lm":
        return False
    if not (MIN_ROWS <= m <= MAX_ROWS):
        return False
    if not (MIN_TOP_K <= k <= MAX_TOP_K):
        return False
    if e <= 0 or k > e or m * k > MAX_PAIRS:
        return False
    if h <= 0 or h % 64 != 0:
        return False
    if inter <= 0 or inter % 8 != 0:
        return False
    if routed_h32 and h % 32 != 0:
        return False
    if routed_down_h32 and inter % 32 != 0:
        return False
    if hc < 1:
        return False
    if rb not in SUPPORTED_BITS or rg not in SUPPORTED_GROUPS:
        return False
    if rdb not in SUPPORTED_BITS or rdg not in SUPPORTED_GROUPS:
        return False
    if rtb not in SUPPORTED_BITS or rtg not in SUPPORTED_GROUPS:
        return False
    if h % rg != 0 or inter % rdg != 0:
        return False
    if h % rtg != 0:
        return False
    if has_shared:
        si = inter if shared_inter is None else int(shared_inter)
        sb, sg = int(shared_bits), int(shared_group)
        sgb = sb if (shared_gate_bits is None or int(shared_gate_bits) == 0) else int(shared_gate_bits)
        sgg = sg if (shared_gate_group is None or int(shared_gate_group) == 0) else int(shared_gate_group)
        if si <= 0 or si % 8 != 0:
            return False
        if sb not in SUPPORTED_BITS or sg not in SUPPORTED_GROUPS:
            return False
        if sgb not in SUPPORTED_BITS or sgg not in SUPPORTED_GROUPS:
            return False
        if h % sg != 0 or si % sg != 0 or h % sgg != 0:
            return False
    return True


def _detect_shared_packing(block: Any, hidden: int, dtype: Any) -> tuple[bool, int, int, int, int, int]:
    """Detect whether ``block``'s shared expert + gate satisfy the fused contract.

    Returns ``(has_shared, shared_bits, shared_group, shared_gate_bits,
    shared_gate_group, shared_inter)``.  Returns ``has_shared=False`` cleanly
    whenever the shared expert is absent or quantized differently so the block
    still uses fused routed kernels with a stock shared fallback.
    """

    shared = getattr(block, "shared_expert", None)
    s_gate = getattr(block, "shared_expert_gate", None)
    if shared is None or s_gate is None:
        return (False, 8, 64, 8, 64, 0)
    sgu_w = getattr(shared, "gu_weight", None)
    sgu_s = getattr(shared, "gu_scales", None)
    sgu_b = getattr(shared, "gu_biases", None)
    s_down = getattr(shared, "down_proj", None)
    if sgu_w is None or sgu_s is None or sgu_b is None or s_down is None:
        return (False, 8, 64, 8, 64, 0)
    if getattr(sgu_w, "ndim", 0) != 2:
        return (False, 8, 64, 8, 64, 0)
    for owner in (shared, s_down, s_gate):
        if str(getattr(owner, "mode", "")) != "affine":
            return (False, 8, 64, 8, 64, 0)
        if isinstance(owner, nn.Module) and "bias" in owner:
            return (False, 8, 64, 8, 64, 0)
        if getattr(owner, "bias", None) is not None:
            return (False, 8, 64, 8, 64, 0)

    sb = int(getattr(shared, "bits", 0) or 0)
    sg = int(getattr(shared, "group_size", 0) or 0)
    if int(getattr(s_down, "bits", 0) or 0) != sb or int(getattr(s_down, "group_size", 0) or 0) != sg:
        return (False, 8, 64, 8, 64, 0)
    sgb = int(getattr(s_gate, "bits", 0) or 0)
    sgg = int(getattr(s_gate, "group_size", 0) or 0)
    if sb not in SUPPORTED_BITS or sg not in SUPPORTED_GROUPS:
        return (False, 8, 64, 8, 64, 0)
    if sgb not in SUPPORTED_BITS or sgg not in SUPPORTED_GROUPS:
        return (False, 8, 64, 8, 64, 0)

    si = int(sgu_w.shape[0]) // 2
    if si <= 0 or si % 8 != 0 or hidden % sg != 0 or si % sg != 0 or hidden % sgg != 0:
        return (False, 8, 64, 8, 64, 0)

    sg_w = getattr(s_gate, "weight", None)
    sg_s = getattr(s_gate, "scales", None)
    sg_b = getattr(s_gate, "biases", None)
    sd_w = getattr(s_down, "weight", None)
    sd_s = getattr(s_down, "scales", None)
    sd_b = getattr(s_down, "biases", None)
    if any(t is None for t in (sg_w, sg_s, sg_b, sd_w, sd_s, sd_b)):
        return (False, 8, 64, 8, 64, 0)

    checks = (
        (sg_w, (1, hidden * sgb // 32), mx.uint32),
        (sg_s, (1, hidden // sgg), dtype),
        (sg_b, (1, hidden // sgg), dtype),
        (sgu_w, (2 * si, hidden * sb // 32), mx.uint32),
        (sgu_s, (2 * si, hidden // sg), dtype),
        (sgu_b, (2 * si, hidden // sg), dtype),
        (sd_w, (hidden, si * sb // 32), mx.uint32),
        (sd_s, (hidden, si // sg), dtype),
        (sd_b, (hidden, si // sg), dtype),
    )
    for arr, want_shape, want_dtype in checks:
        if tuple(arr.shape) != want_shape or arr.dtype != want_dtype:
            return (False, 8, 64, 8, 64, 0)
    return (True, sb, sg, sgb, sgg, si)


def packing_of(block: Any) -> GroupedMoePacking:
    """Read ``GroupedMoePacking`` from a ``SparseMoeBlock``."""

    recorded = getattr(block, _PACKING_ATTR, None)
    if isinstance(recorded, GroupedMoePacking):
        return recorded
    routed = getattr(block, "switch_mlp", None)
    router = getattr(block, "gate", None)
    if routed is None or router is None:
        raise ValueError("moe_grouped_verify: block is missing switch_mlp or gate")
    routed_bits = int(getattr(routed, "bits", 0) or 0)
    routed_group = int(getattr(routed, "group_size", 0) or 0)
    routed_mode = str(getattr(routed, "mode", "affine"))
    down_proj = getattr(routed, "down_proj", None)
    if down_proj is None:
        raise ValueError("moe_grouped_verify: switch_mlp has no down_proj")
    down_bits = int(getattr(down_proj, "bits", 0) or 0)
    down_group = int(getattr(down_proj, "group_size", 0) or 0)
    down_mode = str(getattr(down_proj, "mode", "affine"))
    router_bits = int(getattr(router, "bits", 0) or 0)
    router_group = int(getattr(router, "group_size", 0) or 0)
    if (
        routed_mode not in SUPPORTED_MODES
        or down_mode not in SUPPORTED_MODES
        or routed_bits not in SUPPORTED_BITS
        or routed_group not in SUPPORTED_GROUPS
        or down_bits not in SUPPORTED_BITS
        or down_group not in SUPPORTED_GROUPS
        or router_bits not in SUPPORTED_BITS
        or router_group not in SUPPORTED_GROUPS
        or (routed_mode == "lut4_lm" and routed_bits != 4)
        or (down_mode == "lut4_lm" and down_bits != 4)
    ):
        raise ValueError(
            f"moe_grouped_verify: unsupported routed/down/router packing "
            f"(gate_up {routed_mode} {routed_bits}b/g{routed_group}, "
            f"down {down_mode} {down_bits}b/g{down_group}, "
            f"router {router_bits}b/g{router_group})"
        )

    if routed_mode == "lut4_lm":
        rgu_w = getattr(routed, "gu_lut4_weight", None)
        if rgu_w is None or rgu_w.ndim != 3:
            raise ValueError("moe_grouped_verify: lut4_lm switch_mlp lacks fused 3D gu_lut4_weight")
        rgu_hblock = int(getattr(routed, "hadamard_block", 32) or 0)
        if rgu_hblock not in (0, 32):
            raise ValueError(f"moe_grouped_verify: unsupported gate_up hadamard_block={rgu_hblock}")
        routed_h32 = rgu_hblock == 32
    else:
        rgu_w = getattr(routed, "gu_weight", None)
        if rgu_w is None or rgu_w.ndim != 3:
            raise ValueError("moe_grouped_verify: switch_mlp lacks fused 3D gu_weight")
        routed_h32 = False

    if down_mode == "lut4_lm":
        dn_hblock = int(getattr(down_proj, "hadamard_block", 32) or 0)
        if dn_hblock not in (0, 32):
            raise ValueError(f"moe_grouped_verify: unsupported down hadamard_block={dn_hblock}")
        down_h32 = dn_hblock == 32
    else:
        down_h32 = False

    hidden = int(rgu_w.shape[2]) * (32 // routed_bits)
    dtype = _stream_dtype_of(block)
    has_shared, sb, sg, sgb, sgg, _si = _detect_shared_packing(block, hidden, dtype)
    return GroupedMoePacking(
        routed_bits=routed_bits,
        routed_group=routed_group,
        shared_bits=sb,
        shared_group=sg,
        router_bits=router_bits,
        router_group=router_group,
        shared_gate_bits=sgb,
        shared_gate_group=sgg,
        has_shared=has_shared,
        routed_down_bits=None if down_bits == routed_bits else down_bits,
        routed_down_group=None if down_group == routed_group else down_group,
        routed_mode=routed_mode,
        routed_down_mode=down_mode,
        routed_h32=routed_h32,
        routed_down_h32=down_h32,
    )


def geometry_of(
    block: Any,
    layer: Any = None,
    *,
    hc_count: Optional[int] = None,
) -> GroupedMoeGeometry:
    """Read ``GroupedMoeGeometry`` from a ``SparseMoeBlock``."""

    recorded = getattr(block, _GEOM_ATTR, None)
    if isinstance(recorded, GroupedMoeGeometry):
        if hc_count is not None and int(hc_count) != recorded.hc_count:
            return recorded._replace(hc_count=int(hc_count))
        return recorded
    packing = packing_of(block)
    routed = block.switch_mlp
    rgu_w = getattr(
        routed,
        "gu_lut4_weight" if packing.routed_mode == "lut4_lm" else "gu_weight",
        None,
    )
    if rgu_w is None or rgu_w.ndim != 3:
        wname = "gu_lut4_weight" if packing.routed_mode == "lut4_lm" else "gu_weight"
        raise ValueError(f"moe_grouped_verify: switch_mlp lacks fused 3D {wname}")
    num_experts = int(getattr(block, "num_experts", int(rgu_w.shape[0])))
    inter = int(rgu_w.shape[1]) // 2
    hidden = int(rgu_w.shape[2]) * (32 // packing.routed_bits)
    if packing.has_shared:
        shared_inter = int(block.shared_expert.gu_weight.shape[0]) // 2
    else:
        shared_inter = 0
    top_k = int(getattr(block, "top_k", 8))
    norm_topk = bool(getattr(block, "norm_topk_prob", True))
    if hc_count is not None:
        hc = int(hc_count)
    else:
        hc = int(getattr(getattr(layer, "mlp_hyper_connection", None), "hc_count", 4))
    return GroupedMoeGeometry(
        hidden=hidden,
        num_experts=num_experts,
        top_k=top_k,
        inter=inter,
        shared_inter=shared_inter,
        hc_count=hc,
        norm_topk_prob=norm_topk,
    )


def _stream_dtype_of(block: Any) -> Any:
    recorded = getattr(block, _DTYPE_ATTR, None)
    if recorded is not None:
        return recorded
    dtype = block.gate.scales.dtype
    return check_stream_dtype(dtype, "moe_grouped_verify block stream dtype")


def _block_contract_reason(block: Any, layer: Any = None, *, rows: int = 4) -> Optional[str]:
    """Return None when ``block`` satisfies all shape/dtype/mode contracts, else a reason."""

    if getattr(block, "sharding_group", None) is not None:
        return "sharded MoE block is unsupported"
    try:
        packing = packing_of(block)
        geom = geometry_of(block, layer=layer)
        dtype = _stream_dtype_of(block)
    except (AttributeError, TypeError, ValueError) as exc:
        return str(exc)

    if not supported(
        geom.hidden,
        geom.inter,
        geom.num_experts,
        geom.top_k,
        rows=rows,
        routed_bits=packing.routed_bits,
        routed_group=packing.routed_group,
        routed_down_bits=packing.eff_routed_down_bits,
        routed_down_group=packing.eff_routed_down_group,
        routed_mode=packing.routed_mode,
        routed_down_mode=packing.eff_routed_down_mode,
        routed_h32=packing.routed_h32,
        routed_down_h32=packing.routed_down_h32,
        shared_bits=packing.shared_bits,
        shared_group=packing.shared_group,
        shared_inter=geom.shared_inter if packing.has_shared else None,
        router_bits=packing.router_bits,
        router_group=packing.router_group,
        shared_gate_bits=packing.eff_shared_gate_bits,
        shared_gate_group=packing.eff_shared_gate_group,
        has_shared=packing.has_shared,
        hc_count=geom.hc_count,
        dtype=dtype,
    ):
        return f"unsupported geometry/packing ({geom}, {packing}, rows={rows}, dtype={dtype})"

    routed = block.switch_mlp
    if str(getattr(block.gate, "mode", "")) != "affine":
        return "gate is not affine quantized"
    for name, owner, allowed_modes in (
        ("gate", block.gate, ("affine",)),
        ("switch_mlp", routed, SUPPORTED_MODES),
        ("switch_mlp.down_proj", routed.down_proj, SUPPORTED_MODES),
    ):
        if str(getattr(owner, "mode", "")) not in allowed_modes:
            return f"{name} has unsupported quantization mode {getattr(owner, 'mode', None)!r}"
        if isinstance(owner, nn.Module) and "bias" in owner:
            return f"{name} has an additive bias"
        if getattr(owner, "bias", None) is not None:
            return f"{name} has an additive bias"

    h, e, inter = geom.hidden, geom.num_experts, geom.inter
    checks: list[tuple[str, Any, tuple[int, ...], Any]] = [
        ("gate.weight", block.gate.weight, (e, h * packing.router_bits // 32), mx.uint32),
        ("gate.scales", block.gate.scales, (e, h // packing.router_group), dtype),
        ("gate.biases", block.gate.biases, (e, h // packing.router_group), dtype),
    ]
    if packing.routed_mode == "lut4_lm":
        if getattr(routed, "gu_weight", None) is not None:
            return "lut4_lm switch_mlp must not expose gu_weight"
        if getattr(routed, "gu_biases", None) is not None:
            return "lut4_lm switch_mlp must have gu_biases=None"
        if packing.routed_h32 and str(getattr(routed, "sign_mode", "pre")) != "pre":
            return f"lut4_lm switch_mlp sign_mode={getattr(routed, 'sign_mode', None)!r} != 'pre'"
        gu_signs = getattr(routed, "gu_hadamard_in_signs", None)
        if gu_signs is not None:
            if not packing.routed_h32:
                return "lut4_lm switch_mlp has gu_hadamard_in_signs with hadamard_block != 32"
            if tuple(gu_signs.shape) != (h,) or gu_signs.dtype != mx.int8:
                return f"routed.gu_hadamard_in_signs is {tuple(gu_signs.shape)} {gu_signs.dtype}, want {(h,)} int8"
        checks.append(
            ("routed.gu_lut4_weight", routed.gu_lut4_weight, (e, 2 * inter, h // 8), mx.uint32)
        )
        if (
            tuple(routed.gu_scales.shape) != (e, 2 * inter, h // packing.routed_group)
            or routed.gu_scales.dtype not in SUPPORTED_DTYPES
        ):
            return (
                f"routed.gu_scales is {tuple(routed.gu_scales.shape)} {routed.gu_scales.dtype}, "
                f"want {(e, 2 * inter, h // packing.routed_group)} float16/bfloat16"
            )
    else:
        checks.extend([
            ("routed.gu_weight", routed.gu_weight, (e, 2 * inter, h * packing.routed_bits // 32), mx.uint32),
            ("routed.gu_scales", routed.gu_scales, (e, 2 * inter, h // packing.routed_group), dtype),
            ("routed.gu_biases", routed.gu_biases, (e, 2 * inter, h // packing.routed_group), dtype),
        ])

    dn = routed.down_proj
    if packing.eff_routed_down_mode == "lut4_lm":
        if getattr(dn, "weight", None) is not None:
            return "lut4_lm down_proj must not expose weight"
        if getattr(dn, "biases", None) is not None:
            return "lut4_lm down_proj must have biases=None"
        if packing.routed_down_h32 and str(getattr(dn, "sign_mode", "pre")) != "pre":
            return f"lut4_lm down_proj sign_mode={getattr(dn, 'sign_mode', None)!r} != 'pre'"
        dn_signs = getattr(dn, "hadamard_in_signs", None)
        if dn_signs is not None:
            if not packing.routed_down_h32:
                return "lut4_lm down_proj has hadamard_in_signs with hadamard_block != 32"
            if tuple(dn_signs.shape) != (inter,) or dn_signs.dtype != mx.int8:
                return f"routed.down.hadamard_in_signs is {tuple(dn_signs.shape)} {dn_signs.dtype}, want {(inter,)} int8"
        checks.append(
            ("routed.down.lut4_weight", dn.lut4_weight, (e, h, inter // 8), mx.uint32)
        )
        if (
            tuple(dn.scales.shape) != (e, h, inter // packing.eff_routed_down_group)
            or dn.scales.dtype not in SUPPORTED_DTYPES
        ):
            return (
                f"routed.down.scales is {tuple(dn.scales.shape)} {dn.scales.dtype}, "
                f"want {(e, h, inter // packing.eff_routed_down_group)} float16/bfloat16"
            )
    else:
        checks.extend([
            ("routed.down.weight", dn.weight, (e, h, inter * packing.eff_routed_down_bits // 32), mx.uint32),
            ("routed.down.scales", dn.scales, (e, h, inter // packing.eff_routed_down_group), dtype),
            ("routed.down.biases", dn.biases, (e, h, inter // packing.eff_routed_down_group), dtype),
        ])
    for field, arr, want_shape, want_dtype in checks:
        if arr is None or tuple(arr.shape) != want_shape or arr.dtype != want_dtype:
            got_desc = "None" if arr is None else f"{tuple(arr.shape)} {arr.dtype}"
            return f"{field} is {got_desc}, want {want_shape} {want_dtype}"
    return None


# ---------------------------------------------------------------------------
# Shared Metal code-generation primitives (register-lean & bit-exact)
# ---------------------------------------------------------------------------

_COMMON_HEADER = """
    #include <metal_atomic>
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
"""

_ROUTE_TAIL_HEADER = """
    #include <metal_atomic>
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;

    inline uint route_sort_key(bfloat v, uint idx) {
        const ushort u = as_type<ushort>(v);
        const ushort k = (u & 0x8000u) ? ushort(~u) : ushort(u | 0x8000u);
        return (uint(k) << 16) | idx;
    }
    inline bfloat decode_sort_key(uint key) {
        const ushort k = ushort(key >> 16);
        const ushort u = (k & 0x8000u) ? ushort(k & 0x7FFFu) : ushort(~k);
        return as_type<bfloat>(u);
    }
"""


def _qmv_wide_load_word(bits: int, wrow: str, k0: str, var: str) -> str:
    """Load 8 packed weights into 1-2 scalar uint registers (zero float[8] array!)."""

    if bits == 8:
        return f"const uint2 {var} = *(const device uint2*)({wrow} + {k0});"
    return f"const uint {var} = *(const device uint*)({wrow} + ({k0}) / 2u);"


def _qmv_wide_dot8_from_word(bits: int, var: str, sc: str, bi: str, xc: str, dst: str) -> str:
    """Accumulate an exact 8-element ``qmv_wide_impl`` dot from scalar packed word."""

    if bits == 8:
        return f"""{{
            float _a = 0.0f;
            _a += float({xc}[0]) * float({sc} * uchar({var}.x & 0xffu) + {bi});
            _a += float({xc}[1]) * float({sc} * uchar(({var}.x >> 8) & 0xffu) + {bi});
            _a += float({xc}[2]) * float({sc} * uchar(({var}.x >> 16) & 0xffu) + {bi});
            _a += float({xc}[3]) * float({sc} * uchar(({var}.x >> 24) & 0xffu) + {bi});
            _a += float({xc}[4]) * float({sc} * uchar({var}.y & 0xffu) + {bi});
            _a += float({xc}[5]) * float({sc} * uchar(({var}.y >> 8) & 0xffu) + {bi});
            _a += float({xc}[6]) * float({sc} * uchar(({var}.y >> 16) & 0xffu) + {bi});
            _a += float({xc}[7]) * float({sc} * uchar(({var}.y >> 24) & 0xffu) + {bi});
            {dst} += _a;
        }}"""
    return f"""{{
            const float _s1 = {sc} / 16.0f;
            const uchar _b0 = uchar({var} & 0xffu), _b1 = uchar(({var} >> 8) & 0xffu);
            const uchar _b2 = uchar(({var} >> 16) & 0xffu), _b3 = uchar(({var} >> 24) & 0xffu);
            float _a = 0.0f;
            _a += float({xc}[0]) * float({sc} * (_b0 & 0x0fu) + {bi});
            _a += float({xc}[1]) * float(_s1 * (_b0 & 0xf0u) + {bi});
            _a += float({xc}[2]) * float({sc} * (_b1 & 0x0fu) + {bi});
            _a += float({xc}[3]) * float(_s1 * (_b1 & 0xf0u) + {bi});
            _a += float({xc}[4]) * float({sc} * (_b2 & 0x0fu) + {bi});
            _a += float({xc}[5]) * float(_s1 * (_b2 & 0xf0u) + {bi});
            _a += float({xc}[6]) * float({sc} * (_b3 & 0x0fu) + {bi});
            _a += float({xc}[7]) * float(_s1 * (_b3 & 0xf0u) + {bi});
            {dst} += _a;
        }}"""


def _vec_lanes_for_rows(rows: int) -> int:
    """Vector lanes sharing a simdgroup in multi-row router kernels.

    Pads odd and non-multiple-of-4 widths (e.g. M=3, 9, 13, 15) to 4 vector
    lanes instead of collapsing to 1 lane with RV=M accumulators/thread and
    4x fewer threadgroups. Callers guard ``v < RROWS`` (Class-A bit-exact).
    """

    r = int(rows)
    if r >= 3:
        return 4
    if r == 2:
        return 2
    return 1


def _stream_qmv_helpers(bits: int, fast: bool, *, prefix: str = "") -> str:
    """Bit-exact streaming dot helpers matching MLX 0.32.2 ``qmv_fast_impl`` / ``qmv_impl``.

    Avoids holding a 16-float ``x_thread`` array across multi-row chunks,
    keeping register pressure low (~24-36 registers) while reading each active
    weight block once per chunk.
    """

    p = prefix
    if bits == 4 and fast:
        return f"""
    inline void {p}qdot_pair(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb
    ) {{
        const ushort a0 = ushort(wa.x & 0xffffu), a1 = ushort(wa.x >> 16);
        const ushort a2 = ushort(wa.y & 0xffffu), a3 = ushort(wa.y >> 16);
        const ushort b0 = ushort(wb.x & 0xffffu), b1 = ushort(wb.x >> 16);
        const ushort b2 = ushort(wb.y & 0xffffu), b3 = ushort(wb.y >> 16);
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
            ab += (x0 * (b1 & 0x000fu) + x1 * (b1 & 0x00f0u) + x2 * (b1 & 0x0f00u) + x3 * (b1 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[8], v1 = x[9], v2 = x[10], v3 = x[11];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a2 & 0x000fu) + x1 * (a2 & 0x00f0u) + x2 * (a2 & 0x0f00u) + x3 * (a2 & 0xf000u));
            ab += (x0 * (b2 & 0x000fu) + x1 * (b2 & 0x00f0u) + x2 * (b2 & 0x0f00u) + x3 * (b2 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[12], v1 = x[13], v2 = x[14], v3 = x[15];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a3 & 0x000fu) + x1 * (a3 & 0x00f0u) + x2 * (a3 & 0x0f00u) + x3 * (a3 & 0xf000u));
            ab += (x0 * (b3 & 0x000fu) + x1 * (b3 & 0x00f0u) + x2 * (b3 & 0x0f00u) + x3 * (b3 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.x & 0xffffu), qb = ushort(wb.x & 0xffffu);
            const ushort qc = ushort(wc.x & 0xffffu), qd = ushort(wd.x & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.x >> 16), qb = ushort(wb.x >> 16);
            const ushort qc = ushort(wc.x >> 16), qd = ushort(wd.x >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[8], v1 = x[9], v2 = x[10], v3 = x[11];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.y & 0xffffu), qb = ushort(wb.y & 0xffffu);
            const ushort qc = ushort(wc.y & 0xffffu), qd = ushort(wd.y & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[12], v1 = x[13], v2 = x[14], v3 = x[15];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa.y >> 16), qb = ushort(wb.y >> 16);
            const ushort qc = ushort(wc.y >> 16), qd = ushort(wd.y >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """

    if bits == 4 and not fast:
        return f"""
    inline void {p}qdot_one(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        const ushort a0 = ushort(wa & 0xffffu), a1 = ushort(wa >> 16);
        float sum = 0.0f, aa = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_one_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        if (count >= 8) {{
            {p}qdot_one(x, wa, sca, bia, ra);
            return;
        }}
        float sum = 0.0f, aa = 0.0f;
        if (count >= 4) {{
            const ushort a0 = ushort(wa & 0xffffu);
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_pair(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        const ushort a0 = ushort(wa & 0xffffu), a1 = ushort(wa >> 16);
        const ushort b0 = ushort(wb & 0xffffu), b1 = ushort(wb >> 16);
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a1 & 0x000fu) + x1 * (a1 & 0x00f0u) + x2 * (a1 & 0x0f00u) + x3 * (a1 & 0xf000u));
            ab += (x0 * (b1 & 0x000fu) + x1 * (b1 & 0x00f0u) + x2 * (b1 & 0x0f00u) + x3 * (b1 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_pair_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        if (count >= 8) {{
            {p}qdot_pair(x, wa, sca, bia, ra, wb, scb, bib, rb);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        if (count >= 4) {{
            const ushort a0 = ushort(wa & 0xffffu), b0 = ushort(wb & 0xffffu);
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            aa += (x0 * (a0 & 0x000fu) + x1 * (a0 & 0x00f0u) + x2 * (a0 & 0x0f00u) + x3 * (a0 & 0xf000u));
            ab += (x0 * (b0 & 0x000fu) + x1 * (b0 & 0x00f0u) + x2 * (b0 & 0x0f00u) + x3 * (b0 & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa & 0xffffu), qb = ushort(wb & 0xffffu);
            const ushort qc = ushort(wc & 0xffffu), qd = ushort(wd & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        {{
            const bfloat v0 = x[4], v1 = x[5], v2 = x[6], v3 = x[7];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa >> 16), qb = ushort(wb >> 16);
            const ushort qc = ushort(wc >> 16), qd = ushort(wd >> 16);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}

    inline void {p}qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        if (count >= 8) {{
            {p}qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        if (count >= 4) {{
            const bfloat v0 = x[0], v1 = x[1], v2 = x[2], v3 = x[3];
            sum += v0 + v1 + v2 + v3;
            const float x0 = v0, x1 = v1 / 16.0f, x2 = v2 / 256.0f, x3 = v3 / 4096.0f;
            const ushort qa = ushort(wa & 0xffffu), qb = ushort(wb & 0xffffu);
            const ushort qc = ushort(wc & 0xffffu), qd = ushort(wd & 0xffffu);
            aa += (x0 * (qa & 0x000fu) + x1 * (qa & 0x00f0u) + x2 * (qa & 0x0f00u) + x3 * (qa & 0xf000u));
            ab += (x0 * (qb & 0x000fu) + x1 * (qb & 0x00f0u) + x2 * (qb & 0x0f00u) + x3 * (qb & 0xf000u));
            ac += (x0 * (qc & 0x000fu) + x1 * (qc & 0x00f0u) + x2 * (qc & 0x0f00u) + x3 * (qc & 0xf000u));
            ad += (x0 * (qd & 0x000fu) + x1 * (qd & 0x00f0u) + x2 * (qd & 0x0f00u) + x3 * (qd & 0xf000u));
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """

    if bits == 8 and fast:
        return f"""
    inline void {p}qdot_pair(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        sum += x[4]; sum += x[5]; sum += x[6]; sum += x[7];
        aa += x0 * uchar(wa.x & 0xffu); aa += x1 * uchar((wa.x >> 8) & 0xffu);
        aa += x2 * uchar((wa.x >> 16) & 0xffu); aa += x3 * uchar((wa.x >> 24) & 0xffu);
        aa += x4 * uchar(wa.y & 0xffu); aa += x5 * uchar((wa.y >> 8) & 0xffu);
        aa += x6 * uchar((wa.y >> 16) & 0xffu); aa += x7 * uchar((wa.y >> 24) & 0xffu);
        ab += x0 * uchar(wb.x & 0xffu); ab += x1 * uchar((wb.x >> 8) & 0xffu);
        ab += x2 * uchar((wb.x >> 16) & 0xffu); ab += x3 * uchar((wb.x >> 24) & 0xffu);
        ab += x4 * uchar(wb.y & 0xffu); ab += x5 * uchar((wb.y >> 8) & 0xffu);
        ab += x6 * uchar((wb.y >> 16) & 0xffu); ab += x7 * uchar((wb.y >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint2 wa, float sca, float bia, thread float& ra,
        uint2 wb, float scb, float bib, thread float& rb,
        uint2 wc, float scc, float bic, thread float& rc,
        uint2 wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        const float x4 = x[4], x5 = x[5], x6 = x[6], x7 = x[7];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        sum += x[4]; sum += x[5]; sum += x[6]; sum += x[7];
        aa += x0 * uchar(wa.x & 0xffu); aa += x1 * uchar((wa.x >> 8) & 0xffu);
        aa += x2 * uchar((wa.x >> 16) & 0xffu); aa += x3 * uchar((wa.x >> 24) & 0xffu);
        aa += x4 * uchar(wa.y & 0xffu); aa += x5 * uchar((wa.y >> 8) & 0xffu);
        aa += x6 * uchar((wa.y >> 16) & 0xffu); aa += x7 * uchar((wa.y >> 24) & 0xffu);
        ab += x0 * uchar(wb.x & 0xffu); ab += x1 * uchar((wb.x >> 8) & 0xffu);
        ab += x2 * uchar((wb.x >> 16) & 0xffu); ab += x3 * uchar((wb.x >> 24) & 0xffu);
        ab += x4 * uchar(wb.y & 0xffu); ab += x5 * uchar((wb.y >> 8) & 0xffu);
        ab += x6 * uchar((wb.y >> 16) & 0xffu); ab += x7 * uchar((wb.y >> 24) & 0xffu);
        ac += x0 * uchar(wc.x & 0xffu); ac += x1 * uchar((wc.x >> 8) & 0xffu);
        ac += x2 * uchar((wc.x >> 16) & 0xffu); ac += x3 * uchar((wc.x >> 24) & 0xffu);
        ac += x4 * uchar(wc.y & 0xffu); ac += x5 * uchar((wc.y >> 8) & 0xffu);
        ac += x6 * uchar((wc.y >> 16) & 0xffu); ac += x7 * uchar((wc.y >> 24) & 0xffu);
        ad += x0 * uchar(wd.x & 0xffu); ad += x1 * uchar((wd.x >> 8) & 0xffu);
        ad += x2 * uchar((wd.x >> 16) & 0xffu); ad += x3 * uchar((wd.x >> 24) & 0xffu);
        ad += x4 * uchar(wd.y & 0xffu); ad += x5 * uchar((wd.y >> 8) & 0xffu);
        ad += x6 * uchar((wd.y >> 16) & 0xffu); ad += x7 * uchar((wd.y >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """

    # bits == 8 and not fast: VPT=4, 4 bytes per lane = uint
    return f"""
    inline void {p}qdot_one(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        float sum = 0.0f, aa = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_one_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra
    ) {{
        if (count >= 4) {{
            {p}qdot_one(x, wa, sca, bia, ra);
            return;
        }}
        float sum = 0.0f, aa = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
    }}

    inline void {p}qdot_pair(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_pair_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb
    ) {{
        if (count >= 4) {{
            {p}qdot_pair(x, wa, sca, bia, ra, wb, scb, bib, rb);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        const float x0 = x[0], x1 = x[1], x2 = x[2], x3 = x[3];
        sum += x[0]; sum += x[1]; sum += x[2]; sum += x[3];
        aa += x0 * uchar(wa & 0xffu); aa += x1 * uchar((wa >> 8) & 0xffu);
        aa += x2 * uchar((wa >> 16) & 0xffu); aa += x3 * uchar((wa >> 24) & 0xffu);
        ab += x0 * uchar(wb & 0xffu); ab += x1 * uchar((wb >> 8) & 0xffu);
        ab += x2 * uchar((wb >> 16) & 0xffu); ab += x3 * uchar((wb >> 24) & 0xffu);
        ac += x0 * uchar(wc & 0xffu); ac += x1 * uchar((wc >> 8) & 0xffu);
        ac += x2 * uchar((wc >> 16) & 0xffu); ac += x3 * uchar((wc >> 24) & 0xffu);
        ad += x0 * uchar(wd & 0xffu); ad += x1 * uchar((wd >> 8) & 0xffu);
        ad += x2 * uchar((wd >> 16) & 0xffu); ad += x3 * uchar((wd >> 24) & 0xffu);
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}

    inline void {p}qdot_quad_safe(
        const device bfloat* x, int count,
        uint wa, float sca, float bia, thread float& ra,
        uint wb, float scb, float bib, thread float& rb,
        uint wc, float scc, float bic, thread float& rc,
        uint wd, float scd, float bid, thread float& rd
    ) {{
        if (count >= 4) {{
            {p}qdot_quad(x, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            return;
        }}
        float sum = 0.0f, aa = 0.0f, ab = 0.0f, ac = 0.0f, ad = 0.0f;
        for (int i = 0; i < count; ++i) {{
            const float xv = x[i];
            sum += x[i];
            aa += xv * uchar((wa >> (8 * i)) & 0xffu);
            ab += xv * uchar((wb >> (8 * i)) & 0xffu);
            ac += xv * uchar((wc >> (8 * i)) & 0xffu);
            ad += xv * uchar((wd >> (8 * i)) & 0xffu);
        }}
        ra += sca * aa + sum * bia;
        rb += scb * ab + sum * bib;
        rc += scc * ac + sum * bic;
        rd += scd * ad + sum * bid;
    }}
    """


def _specialize_with_rscale(
    source: str, dtype: Any, scale_dtype: Optional[Any] = None
) -> str:
    """Specialize stream dtype (``bfloat``/``half``) and optional independent routed scale dtype."""

    out = specialize(source, dtype)
    if scale_dtype is not None:
        check_stream_dtype(scale_dtype, "moe_grouped_verify routed scale dtype")
        out = out.replace("__R_SCALE_T__", "half" if scale_dtype == mx.float16 else "bfloat")
    return out


def _scale_tag(scale_dtype: Any, stream_dtype: Any) -> str:
    if scale_dtype is None or scale_dtype == stream_dtype:
        return ""
    return "_sf16" if scale_dtype == mx.float16 else "_sbf16"


def _stream_lut4_helpers(
    fast: bool,
    *,
    h32: bool = True,
    has_signs: bool = True,
    prefix: str = "",
) -> str:
    """Scale-only Gaussian Lloyd-Max 4-bit (``lut4_lm``) streaming dot helpers + inline H32.

    Decodes each 4-bit nibble (bit 3 = sign, bits 0..2 = mag index 0..7) via a
    zero-TG-memory ``constant half kLm4Lut16[16]`` lookup (exact FP16 symmetric
    unit-Gaussian Lloyd-Max codebook; avoids slow cross-lane ``simd_shuffle`` on
    every nibble). Drops ``sum(x)`` and ``sum * bias`` completely (scale-only).

    When ``h32=True``, applies orthonormal block-32 Sylvester Walsh-Hadamard
    rotation ``Q = H_32 D_s`` (``sign_mode = "pre"``) in registers with zero
    threadgroup memory and zero barriers:
    - ``fast=True`` (``VPT=16``, ``BLK=512``): lanes ``{2b, 2b+1}`` own elements
      ``[0..15]`` and ``[16..31]`` of block ``b``. Four register butterflies
      (strides ``1, 2, 4, 8``) + one ``simd_shuffle_xor(..., 1u)`` (stride ``16``)
      + ``* kInvSqrt32``.
    - ``fast=False`` (``VPT=8``, ``BLK=256``): lanes ``{4b..4b+3}`` own elements
      ``[0..7], [8..15], [16..23], [24..31]`` of block ``b``. Three register
      butterflies (strides ``1, 2, 4``) + ``simd_shuffle_xor(..., 1u)`` (stride ``8``)
      + ``simd_shuffle_xor(..., 2u)`` (stride ``16``) + ``* kInvSqrt32``.
      All 32 lanes participate convergently even on tail iterations.
    """

    p = prefix
    use_signs = bool(h32 and has_signs)
    sign_param = "const device int8_t* sg," if use_signs else ""
    sign_mul = " * float(sg[i])" if use_signs else ""
    common = f"""
    #ifndef MTPLX_LM4_MAG_DEFINED
    #define MTPLX_LM4_MAG_DEFINED
    constant half kLm4Mag[8] = {{
        0.12841796875h, 0.387939453125h, 0.65673828125h, 0.9423828125h,
        1.255859375h,   1.6181640625h,   2.068359375h,   2.732421875h
    }};
    constant half kLm4Lut16[16] = {{
        0.12841796875h,  0.387939453125h,  0.65673828125h,  0.9423828125h,
        1.255859375h,    1.6181640625h,    2.068359375h,    2.732421875h,
       -0.12841796875h, -0.387939453125h, -0.65673828125h, -0.9423828125h,
       -1.255859375h,   -1.6181640625h,   -2.068359375h,   -2.732421875h
    }};
    constant constexpr float kInvSqrt32 = 0.17677669529663687f;
    #endif

    inline half {p}lm4_decode_nibble(ushort my_mag, uint q) {{
        (void)my_mag;
        return kLm4Lut16[q & 15u];
    }}

    inline float {p}lm4_dot8(uint word, const thread float* xv, ushort my_mag) {{
        float acc = 0.0f;
        acc = fma(xv[0], float({p}lm4_decode_nibble(my_mag, word)), acc);
        acc = fma(xv[1], float({p}lm4_decode_nibble(my_mag, word >> 4u)), acc);
        acc = fma(xv[2], float({p}lm4_decode_nibble(my_mag, word >> 8u)), acc);
        acc = fma(xv[3], float({p}lm4_decode_nibble(my_mag, word >> 12u)), acc);
        acc = fma(xv[4], float({p}lm4_decode_nibble(my_mag, word >> 16u)), acc);
        acc = fma(xv[5], float({p}lm4_decode_nibble(my_mag, word >> 20u)), acc);
        acc = fma(xv[6], float({p}lm4_decode_nibble(my_mag, word >> 24u)), acc);
        acc = fma(xv[7], float({p}lm4_decode_nibble(my_mag, word >> 28u)), acc);
        return acc;
    }}
    """

    if fast:
        bfly = """
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; i += 2u) {
            const float a = xt[i], b = xt[i + 1u];
            xt[i] = a + b; xt[i + 1u] = a - b;
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 16u; base += 4u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 2u];
                xt[base + j] = a + b; xt[base + j + 2u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 16u; base += 8u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 4u];
                xt[base + j] = a + b; xt[base + j + 4u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float a = xt[j], b = xt[j + 8u];
            xt[j] = a + b; xt[j + 8u] = a - b;
        }
        const bool is_hi = (lane & 1u) != 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) {
            const float v = xt[j];
            const float peer = simd_shuffle_xor(v, ushort(1u));
            xt[j] = (is_hi ? (peer - v) : (v + peer)) * kInvSqrt32;
        }""" if h32 else ""
        sign_arg_fwd = "sg," if use_signs else ""
        return common + f"""
    inline void {p}load_x(
        const device bfloat* x,
        {sign_param}
        uint lane,
        thread float* xt
    ) {{
        (void)lane;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 16u; ++i) {{
            xt[i] = float(x[i]){sign_mul};
        }}
        {bfly}
    }}

    inline float {p}lm4_dot16(uint2 w, const thread float* xt, ushort my_mag) {{
        return {p}lm4_dot8(w.x, xt, my_mag) + {p}lm4_dot8(w.y, xt + 8, my_mag);
    }}

    inline void {p}qdot_pair(
        const device bfloat* x,
        {sign_param}
        uint lane, ushort my_mag,
        uint2 wa, float sca, thread float& ra,
        uint2 wb, float scb, thread float& rb
    ) {{
        float xt[16];
        {p}load_x(x, {sign_arg_fwd} lane, xt);
        ra = fma(sca, {p}lm4_dot16(wa, xt, my_mag), ra);
        rb = fma(scb, {p}lm4_dot16(wb, xt, my_mag), rb);
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        {sign_param}
        uint lane, ushort my_mag,
        uint2 wa, float sca, thread float& ra,
        uint2 wb, float scb, thread float& rb,
        uint2 wc, float scc, thread float& rc,
        uint2 wd, float scd, thread float& rd
    ) {{
        float xt[16];
        {p}load_x(x, {sign_arg_fwd} lane, xt);
        ra = fma(sca, {p}lm4_dot16(wa, xt, my_mag), ra);
        rb = fma(scb, {p}lm4_dot16(wb, xt, my_mag), rb);
        rc = fma(scc, {p}lm4_dot16(wc, xt, my_mag), rc);
        rd = fma(scd, {p}lm4_dot16(wd, xt, my_mag), rd);
    }}
    """

    # fast == False: VPT = 8, BLK = 256, 4 lanes per 32-element H32 block.
    bfly8 = """
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; i += 2u) {
            const float a = xt[i], b = xt[i + 1u];
            xt[i] = a + b; xt[i + 1u] = a - b;
        }
        #pragma clang loop unroll(full)
        for (uint base = 0u; base < 8u; base += 4u) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j) {
                const float a = xt[base + j], b = xt[base + j + 2u];
                xt[base + j] = a + b; xt[base + j + 2u] = a - b;
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) {
            const float a = xt[j], b = xt[j + 4u];
            xt[j] = a + b; xt[j + 4u] = a - b;
        }
        const bool is_hi8 = (lane & 1u) != 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float v = xt[j];
            const float peer = simd_shuffle_xor(v, ushort(1u));
            xt[j] = is_hi8 ? (peer - v) : (v + peer);
        }
        const bool is_hi16 = (lane & 2u) != 0u;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            const float v = xt[j];
            const float peer = simd_shuffle_xor(v, ushort(2u));
            xt[j] = (is_hi16 ? (peer - v) : (v + peer)) * kInvSqrt32;
        }""" if h32 else ""
    sign_arg_fwd = "sg," if use_signs else ""
    return common + f"""
    inline void {p}load_x_masked(
        const device bfloat* x,
        {sign_param}
        bool live,
        uint lane,
        thread float* xt
    ) {{
        (void)lane;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {{
            xt[i] = live ? (float(x[i]){sign_mul}) : 0.0f;
        }}
        {bfly8}
    }}

    inline void {p}qdot_pair(
        const device bfloat* x,
        {sign_param}
        uint lane, ushort my_mag,
        uint wa, float sca, thread float& ra,
        uint wb, float scb, thread float& rb
    ) {{
        float xt[8];
        {p}load_x_masked(x, {sign_arg_fwd} true, lane, xt);
        ra = fma(sca, {p}lm4_dot8(wa, xt, my_mag), ra);
        rb = fma(scb, {p}lm4_dot8(wb, xt, my_mag), rb);
    }}

    inline void {p}qdot_pair_masked(
        const device bfloat* x,
        {sign_param}
        bool live, uint lane, ushort my_mag,
        uint wa, float sca, thread float& ra,
        uint wb, float scb, thread float& rb
    ) {{
        float xt[8];
        {p}load_x_masked(x, {sign_arg_fwd} live, lane, xt);
        const float da = {p}lm4_dot8(wa, xt, my_mag);
        const float db = {p}lm4_dot8(wb, xt, my_mag);
        if (live) {{
            ra = fma(sca, da, ra);
            rb = fma(scb, db, rb);
        }}
    }}

    inline void {p}qdot_quad(
        const device bfloat* x,
        {sign_param}
        uint lane, ushort my_mag,
        uint wa, float sca, thread float& ra,
        uint wb, float scb, thread float& rb,
        uint wc, float scc, thread float& rc,
        uint wd, float scd, thread float& rd
    ) {{
        float xt[8];
        {p}load_x_masked(x, {sign_arg_fwd} true, lane, xt);
        ra = fma(sca, {p}lm4_dot8(wa, xt, my_mag), ra);
        rb = fma(scb, {p}lm4_dot8(wb, xt, my_mag), rb);
        rc = fma(scc, {p}lm4_dot8(wc, xt, my_mag), rc);
        rd = fma(scd, {p}lm4_dot8(wd, xt, my_mag), rd);
    }}

    inline void {p}qdot_quad_masked(
        const device bfloat* x,
        {sign_param}
        bool live, uint lane, ushort my_mag,
        uint wa, float sca, thread float& ra,
        uint wb, float scb, thread float& rb,
        uint wc, float scc, thread float& rc,
        uint wd, float scd, thread float& rd
    ) {{
        float xt[8];
        {p}load_x_masked(x, {sign_arg_fwd} live, lane, xt);
        const float da = {p}lm4_dot8(wa, xt, my_mag);
        const float db = {p}lm4_dot8(wb, xt, my_mag);
        const float dc = {p}lm4_dot8(wc, xt, my_mag);
        const float dd = {p}lm4_dot8(wd, xt, my_mag);
        if (live) {{
            ra = fma(sca, da, ra);
            rb = fma(scb, db, rb);
            rc = fma(scc, dc, rc);
            rd = fma(scd, dd, rd);
        }}
    }}
    """


def _q4_fast_single_row_helpers(prefix: str = "") -> str:
    """Single-row 4-bit fast QMV helper (loads x once, streams 1 weight row at a time)."""

    p = prefix
    return f"""
    inline float {p}load_q4_16(const device bfloat* x, thread float* xt) {{
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 16; i += 4) {{
            sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
            xt[i]     = x[i];
            xt[i + 1] = x[i + 1] / 16.0f;
            xt[i + 2] = x[i + 2] / 256.0f;
            xt[i + 3] = x[i + 3] / 4096.0f;
        }}
        return sum;
    }}
    inline float {p}qdot_q4_16(
        const device uchar* w,
        const thread float* xt,
        float sc,
        float bi,
        float sum
    ) {{
        const uint2 w2 = mtplx_stream_load((const device uint2*)w);
        const ushort ws[4] = {{
            ushort(w2.x & 0xffffu),
            ushort(w2.x >> 16),
            ushort(w2.y & 0xffffu),
            ushort(w2.y >> 16),
        }};
        float acc = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
            acc += (xt[4 * i]     * (ws[i] & 0x000fu) +
                    xt[4 * i + 1] * (ws[i] & 0x00f0u) +
                    xt[4 * i + 2] * (ws[i] & 0x0f00u) +
                    xt[4 * i + 3] * (ws[i] & 0xf000u));
        }}
        return sc * acc + sum * bi;
    }}
    """


# ---------------------------------------------------------------------------
# Kernel 1: Fast Metal Expert-Grouping Pre-pass (CSR over unique experts)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _group_expert_pairs_kernel(pairs: int):
    p = int(pairs)
    threads = ((p + 31) // 32) * 32
    simds = threads // 32
    source = f"""
    constexpr uint P = {p}u;
    constexpr uint SIMDS = {simds}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup uint ids_tg[P];
    threadgroup uint sg_tmp[SIMDS];
    threadgroup uint grp_cnt[P];
    threadgroup uint grp_off[P + 1];

    if (tid < P) {{
        ids_tg[tid] = uint(expert_ids[tid]);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool is_first = false;
    uint my_e = 0u;
    if (tid < P) {{
        my_e = ids_tg[tid];
        is_first = true;
        for (uint i = 0u; i < tid; ++i) {{
            if (ids_tg[i] == my_e) {{
                is_first = false;
                break;
            }}
        }}
    }}

    uint rank = simd_prefix_exclusive_sum(uint(is_first));
    const uint local_cnt = simd_sum(uint(is_first));
    if (lane == 0u) {{
        sg_tmp[sg] = local_cnt;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    uint total_unique = 0u;
    for (uint s = 0u; s < SIMDS; ++s) {{
        if (s < sg) sg_base += sg_tmp[s];
        total_unique += sg_tmp[s];
    }}
    rank += sg_base;

    if (tid == 0u) {{
        num_unique[0] = total_unique;
    }}

    if (is_first) {{
        uint cnt = 0u;
        for (uint i = tid; i < P; ++i) {{
            cnt += uint(ids_tg[i] == my_e);
        }}
        unique_experts[rank] = my_e;
        grp_cnt[rank] = cnt;
    }}
    if (tid < P && tid >= total_unique) {{
        unique_experts[tid] = 0u;
        grp_cnt[tid] = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_val = (tid < total_unique) ? grp_cnt[tid] : 0u;
    const uint c_pre = simd_prefix_exclusive_sum(c_val);
    const uint c_sum = simd_sum(c_val);
    if (lane == 0u) {{
        sg_tmp[sg] = c_sum;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c_base = 0u;
    for (uint s = 0u; s < sg; ++s) {{
        c_base += sg_tmp[s];
    }}
    if (tid < P) {{
        const uint off = c_pre + c_base;
        grp_off[tid] = off;
        pair_offsets[tid] = off;
    }}
    if (tid == 0u) {{
        pair_offsets[P] = P;
        grp_off[P] = P;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_first) {{
        uint pos = grp_off[rank];
        for (uint i = tid; i < P; ++i) {{
            if (ids_tg[i] == my_e) {{
                pair_indices[pos++] = i;
            }}
        }}
    }}
    """
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_pairs_p{p}",
        input_names=["expert_ids"],
        output_names=["unique_experts", "pair_offsets", "pair_indices", "num_unique"],
        header=_COMMON_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )
    return kernel, threads


def _group_expert_pairs_bitmask_source(pairs: int, num_experts: int) -> tuple[str, int]:
    """Build 256-thread bitmask CSR source for ``pairs <= 640`` (<= 24 KiB TG SRAM)."""
    p = int(pairs)
    e = int(num_experts)
    words = (p + 31) // 32
    chunk_e = 256 if (e <= 256 and words * 256 * 4 + 64 <= 24576) else 128
    chunk_shift = 8 if chunk_e == 256 else 7
    chunk_mask = chunk_e - 1
    chunk_sgs = chunk_e // 32
    threads = 256
    source = f"""
    constexpr uint P = {p}u;
    constexpr uint EXPERTS = {e}u;
    constexpr uint WORDS = {words}u;
    constexpr uint CHUNK_E = {chunk_e}u;
    constexpr uint CHUNK_SGS = {chunk_sgs}u;
    constexpr uint TOTAL_THREADS = {threads}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    threadgroup atomic_uint slots[WORDS][CHUNK_E];
    threadgroup uint sg_u[CHUNK_SGS];
    threadgroup uint sg_c[CHUNK_SGS];
    static_assert(
        sizeof(slots) + sizeof(sg_u) + sizeof(sg_c) <= 24576u,
        "group_expert_pairs bitmask TG SRAM exceeds 24 KiB");

    uint running_u = 0u;
    uint running_c = 0u;
    for (uint e_base = 0u; e_base < EXPERTS; e_base += CHUNK_E) {{
        for (uint idx = tid; idx < WORDS * CHUNK_E; idx += TOTAL_THREADS) {{
            atomic_store_explicit(&slots[idx >> {chunk_shift}u][idx & {chunk_mask}u], 0u, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint e_end = min(e_base + CHUNK_E, EXPERTS);
        for (uint pos = tid; pos < P; pos += TOTAL_THREADS) {{
            const uint eid = uint(expert_ids[pos]);
            if (eid >= e_base && eid < e_end) {{
                atomic_fetch_or_explicit(
                    &slots[pos >> 5u][eid - e_base], 1u << (pos & 31u), memory_order_relaxed);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint mask[WORDS];
        uint cnt = 0u;
        if (tid < CHUNK_E && (e_base + tid) < EXPERTS) {{
            for (uint w = 0u; w < WORDS; ++w) {{
                mask[w] = atomic_load_explicit(&slots[w][tid], memory_order_relaxed);
                cnt += popcount(mask[w]);
            }}
        }}
        const uint active = uint(cnt > 0u);
        const uint u_pre = simd_prefix_exclusive_sum(active);
        const uint u_sum = simd_sum(active);
        const uint c_pre = simd_prefix_exclusive_sum(cnt);
        const uint c_sum = simd_sum(cnt);
        if (lane == 0u && sg < CHUNK_SGS) {{
            sg_u[sg] = u_sum;
            sg_c[sg] = c_sum;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_base = running_u;
        uint c_base = running_c;
        uint chunk_u = 0u;
        uint chunk_c = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < CHUNK_SGS; ++s) {{
            if (s < sg) {{
                u_base += sg_u[s];
                c_base += sg_c[s];
            }}
            chunk_u += sg_u[s];
            chunk_c += sg_c[s];
        }}
        if (active) {{
            const uint rank = u_base + u_pre;
            uint pos = c_base + c_pre;
            unique_experts[rank] = e_base + tid;
            pair_offsets[rank] = pos;
            for (uint w = 0u; w < WORDS; ++w) {{
                uint b = mask[w];
                while (b != 0u) {{
                    const uint bit = ctz(b);
                    pair_indices[pos++] = (w << 5u) + bit;
                    b &= (b - 1u);
                }}
            }}
        }}
        running_u += chunk_u;
        running_c += chunk_c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (tid == 0u) {{
        num_unique[0] = running_u;
        pair_offsets[P] = P;
    }}
    for (uint z = running_u + tid; z < P; z += TOTAL_THREADS) {{
        unique_experts[z] = 0u;
        pair_offsets[z] = P;
    }}
    """
    return source, threads


@lru_cache(maxsize=64)
def _group_expert_pairs_bitmask_kernel(pairs: int, num_experts: int):
    source, threads = _group_expert_pairs_bitmask_source(pairs, num_experts)
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_pairs_bm_p{int(pairs)}_e{int(num_experts)}",
        input_names=["expert_ids"],
        output_names=["unique_experts", "pair_offsets", "pair_indices", "num_unique"],
        header=_COMMON_HEADER,
        source=source,
        ensure_row_contiguous=True,
    )
    return kernel, threads


def group_expert_pairs_standalone_metal(pairs: int, num_experts: int) -> str:
    """Emit a standalone compilable ``.metal`` unit for bitmask CSR ``group_expert_pairs``."""
    body, threads = _group_expert_pairs_bitmask_source(pairs, num_experts)
    return (
        f"{_COMMON_HEADER}\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        "void mtplx_moe_grouped_pairs_bm_check(\n"
        "    const device uint* expert_ids [[buffer(0)]],\n"
        "    device uint* unique_experts [[buffer(1)]],\n"
        "    device uint* pair_offsets [[buffer(2)]],\n"
        "    device uint* pair_indices [[buffer(3)]],\n"
        "    device uint* num_unique [[buffer(4)]],\n"
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]\n"
        ") {\n"
        + body
        + "\n}\n"
    )


def group_expert_pairs(expert_ids: mx.array, num_experts: int) -> ExpertGroups:
    """Compact ``[M, K]`` routed expert IDs into static-shape CSR expert groups."""

    if expert_ids.ndim != 2:
        raise ValueError(f"group_expert_pairs expects 2D [M, K] expert_ids, got {tuple(expert_ids.shape)}")
    rows, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    pairs = rows * top_k
    if rows <= 0 or top_k <= 0 or pairs > MAX_PAIRS:
        raise ValueError(
            f"group_expert_pairs requires 1 <= M * K <= {MAX_PAIRS}, got M={rows}, K={top_k}"
        )
    if int(num_experts) <= 0:
        raise ValueError(f"group_expert_pairs requires num_experts > 0, got {num_experts}")
    ids_u32 = expert_ids if expert_ids.dtype == mx.uint32 else expert_ids.astype(mx.uint32)
    if pairs <= 256:
        kernel, threads = _group_expert_pairs_kernel(pairs)
    else:
        kernel, threads = _group_expert_pairs_bitmask_kernel(pairs, int(num_experts))
    unique_experts, pair_offsets, pair_indices, num_unique = kernel(
        inputs=[ids_u32],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(pairs,), (pairs + 1,), (pairs,), (1,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32, mx.uint32],
    )
    return ExpertGroups(unique_experts, pair_offsets, pair_indices, num_unique)


# ---------------------------------------------------------------------------
# Kernel 2a: High-occupancy Router Logits (+ optional Shared-Expert Gate)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _route_logits_kernel(
    rows: int,
    hidden: int,
    num_experts: int,
    router_bits: int,
    router_group: int,
    has_shared_gate: bool,
    shared_gate_bits: int,
    shared_gate_group: int,
    dtype: Any,
    prerotate_h32: bool = False,
    has_h32_signs: bool = False,
    any_rows: bool = False,
):
    """Compute ``logits [M, E]`` (and optional ``shared_logits [M]``) in 1 launch.

    Uses 1 simdgroup (32 threads) per TG so all GPU cores stay saturated even at
    ``E = 256``, zero ``float[8]`` dequant arrays, exact ``qmv_fast``/``qmv`` at
    ``M = 1`` and exact ``qmv_wide`` at ``M >= 2``.

    ``any_rows`` reads the row count from ``x`` instead of carrying it in the name, for
    the same bits: one kernel for up to 8 rows, one for up to 12 and one for more, so a
    group that grows has nothing to compile.
    """

    r, h, e = int(rows), int(hidden), int(num_experts)
    rtb, rtg = int(router_bits), int(router_group)
    sgb, sgg = int(shared_gate_bits), int(shared_gate_group)

    if r == 1:
        # At M=1, MLX uses qmv_fast (when H % fast_blk == 0 and E % 8 == 0) or qmv
        # for router, and ALWAYS qmv (non-fast, since N=1) for shared_expert_gate.
        rt_fast = routed_uses_fast(h, e, rtb)
        rt_vpt = (16 if rt_fast else 8) if rtb == 4 else (8 if rt_fast else 4)
        rt_blk = rt_vpt * 32
        rt_wbytes = h * rtb // 8
        rt_gprow = h // rtg
        rt_bpt = rt_vpt * rtb // 8
        rt_sdiv = rtg // rt_vpt
        rt_wtype = "uint2" if rt_fast else "uint"

        sg_vpt = 8 if sgb == 4 else 4
        sg_blk = sg_vpt * 32
        sg_wbytes = h * sgb // 8
        sg_gprow = h // sgg
        sg_bpt = sg_vpt * sgb // 8
        sg_sdiv = sgg // sg_vpt

        header = _COMMON_HEADER + _stream_qmv_helpers(rtb, rt_fast, prefix="rt_")
        if has_shared_gate:
            header += _stream_qmv_helpers(sgb, False, prefix="sg_")

        if rt_fast:
            rt_loop = f"""
            for (uint k = 0u; k < {h}u; k += {rt_blk}u) {{
                const {rt_wtype} wa = *(const device {rt_wtype}*)w_p;
                const {rt_wtype} wb = *(const device {rt_wtype}*)(w_p + w_row1_off);
                rt_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[s_row1_off]), float(b_p[s_row1_off]), rb);
                w_p += {rt_blk * rtb // 8}u;
                s_p += {rt_blk // rtg}u;
                b_p += {rt_blk // rtg}u;
            }}"""
        else:
            rt_loop = f"""
            int k = 0;
            for (; k < {h - rt_blk}; k += {rt_blk}) {{
                const {rt_wtype} wa = *(const device {rt_wtype}*)w_p;
                const {rt_wtype} wb = *(const device {rt_wtype}*)(w_p + w_row1_off);
                rt_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[s_row1_off]), float(b_p[s_row1_off]), rb);
                w_p += {rt_blk * rtb // 8}u;
                s_p += {rt_blk // rtg}u;
                b_p += {rt_blk // rtg}u;
            }}
            const int rem = clamp({h} - k - int(lane * {rt_vpt}u), 0, {rt_vpt});
            if (rem > 0) {{
                const {rt_wtype} wa = *(const device {rt_wtype}*)w_p;
                const {rt_wtype} wb = *(const device {rt_wtype}*)(w_p + w_row1_off);
                rt_qdot_pair_safe(x_p + k, rem, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[s_row1_off]), float(b_p[s_row1_off]), rb);
            }}"""

        rt_blocks = (e + 1) // 2
        total_blocks = rt_blocks + (1 if has_shared_gate else 0)
        sg_branch = ""
        if has_shared_gate:
            sg_branch = f"""
        if (blk == {rt_blocks}u) {{
            const device bfloat* x_p = x + lane * {sg_vpt}u;
            const device uchar* w_p = (const device uchar*)gate_weights + lane * {sg_bpt}u;
            auto s_p = gate_scales + lane / {sg_sdiv}u;
            auto b_p = gate_biases + lane / {sg_sdiv}u;
            float ra = 0.0f;
            int k = 0;
            for (; k < {h - sg_blk}; k += {sg_blk}) {{
                const uint wa = *(const device uint*)w_p;
                sg_qdot_one(x_p + k, wa, float(*s_p), float(*b_p), ra);
                w_p += {sg_blk * sgb // 8}u;
                s_p += {sg_blk // sgg}u;
                b_p += {sg_blk // sgg}u;
            }}
            const int rem = clamp({h} - k - int(lane * {sg_vpt}u), 0, {sg_vpt});
            if (rem > 0) {{
                const uint wa = *(const device uint*)w_p;
                sg_qdot_one_safe(x_p + k, rem, wa, float(*s_p), float(*b_p), ra);
            }}
            ra = simd_sum(ra);
            if (lane == 0u) shared_logits[0] = bfloat(ra);
            return;
        }}"""

        source = f"""
        const uint blk = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        {sg_branch}
        const uint row0 = blk * 2u;
        const bool has_row1 = (row0 + 1u < {e}u);
        const uint row1 = has_row1 ? (row0 + 1u) : row0;
        const size_t w_row1_off = has_row1 ? {rt_wbytes}u : 0u;
        const size_t s_row1_off = has_row1 ? {rt_gprow}u : 0u;
        const device bfloat* x_p = x + lane * {rt_vpt}u;
        const device uchar* w_p = (const device uchar*)router_weights + (size_t)row0 * {rt_wbytes}u + lane * {rt_bpt}u;
        auto s_p = router_scales + (size_t)row0 * {rt_gprow}u + lane / {rt_sdiv}u;
        auto b_p = router_biases + (size_t)row0 * {rt_gprow}u + lane / {rt_sdiv}u;
        float ra = 0.0f, rb = 0.0f;
        {rt_loop}
        ra = simd_sum(ra);
        rb = simd_sum(rb);
        if (lane == 0u) {{
            logits[row0] = bfloat(ra);
            if (row0 + 1u < {e}u) logits[row1] = bfloat(rb);
        }}
        """
        input_names = ["x", "router_weights", "router_scales", "router_biases"]
        output_names = ["logits"]
        if has_shared_gate:
            input_names.extend(["gate_weights", "gate_scales", "gate_biases"])
            output_names.append("shared_logits")
        tag = f"sg{sgb}g{sgg}" if has_shared_gate else "nosg"
        kernel = mx.fast.metal_kernel(
            name=f"mtplx_moe_grouped_rlog_m1_h{h}_e{e}_rb{rtb}g{rtg}_{tag}" + kernel_suffix(dtype),
            input_names=input_names,
            output_names=output_names,
            header=specialize(header, dtype),
            source=specialize(source, dtype),
            ensure_row_contiguous=True,
        )
        return kernel, ((total_blocks * 32, 1, 1), (32, 1, 1))

    # M >= 2: exact qmv_wide_impl, 1 SG (32 threads) per TG for full GPU core occupancy.
    # For M > 16, tile M on grid.y with rpy=16 (vl=4, RV=4) matching M=16 registers while
    # halving weight L2 traffic and dequant work vs rpy=8.
    rpy = next((n for n in (8, 12) if any_rows and r <= n), 16) if any_rows or r > 16 else r
    y_tiles = (r + rpy - 1) // rpy
    vl = _vec_lanes_for_rows(rpy)
    rv = (rpy + vl - 1) // vl
    rpr = 8 * vl
    rps = 32 // rpr
    ntot = e + (1 if has_shared_gate else 0)
    total_blocks = (ntot + rps - 1) // rps

    r_w_stride = h * rtb // 8
    r_ng = h // rtg
    r_sub_cnt = rtg // 8
    sg_w_stride = h * sgb // 8
    sg_ng = h // sgg
    sg_sub_cnt = sgg // 8

    r_load = _qmv_wide_load_word(rtb, "wrow", "k0", "ww")
    r_dot = _qmv_wide_dot8_from_word(rtb, "ww", "scale", "bias", "xc", "result[j]")
    sg_load = _qmv_wide_load_word(sgb, "wrow", "k0", "ww")
    sg_dot = _qmv_wide_dot8_from_word(sgb, "ww", "scale", "bias", "xc", "result[j]")

    if has_shared_gate:
        load_s_shared = "float(gate_scales[g])"
        load_b_shared = "float(gate_biases[g])"
        load_s_router = f"float(router_scales[(size_t)row * {r_ng}u + g])"
        load_b_router = f"float(router_biases[(size_t)row * {r_ng}u + g])"
        load_s_any = f"(is_shared ? {load_s_shared} : {load_s_router})"
        load_b_any = f"(is_shared ? {load_b_shared} : {load_b_router})"
    else:
        load_s_shared = load_b_shared = "0.0f"
        load_s_router = f"float(router_scales[(size_t)row * {r_ng}u + g])"
        load_b_router = f"float(router_biases[(size_t)row * {r_ng}u + g])"
        load_s_any = load_s_router
        load_b_any = load_b_router

    # A lane past the last row of an ``any_rows`` tile reads the last row again and writes nothing:
    # with the count known only at run time, a test here would run at every step of the loop.
    v_row, v_test = ("min(r0 + v_lane * RV + j, RROWS - 1u)", "") if any_rows else ("r0 + v_lane * RV + j", "if (v < RROWS) ")
    if (not has_shared_gate) or (rtb, rtg) == (sgb, sgg):
        loop_body = f"""
        for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
            const float scale = {load_s_any};
            const float bias = {load_b_any};
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                const uint k0 = g * {rtg}u + sc * 8u;
                {r_load}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {{
                    const uint v = {v_row};
                    {v_test}{{
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        {r_dot}
                    }}
                }}
            }}
        }}"""
    else:
        loop_body = f"""
        if (is_shared) {{
            for (uint g = k_lane; g < {sg_ng}u; g += 8u) {{
                const float scale = {load_s_shared};
                const float bias = {load_b_shared};
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {sg_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {sgg}u + sc * 8u;
                    {sg_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = {v_row};
                        {v_test}{{
                            const device bfloat* xc = x + (size_t)v * RK + k0;
                            {sg_dot}
                        }}
                    }}
                }}
            }}
        }} else {{
            for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
                const float scale = {load_s_router};
                const float bias = {load_b_router};
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {rtg}u + sc * 8u;
                    {r_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = {v_row};
                        {v_test}{{
                            const device bfloat* xc = x + (size_t)v * RK + k0;
                            {r_dot}
                        }}
                    }}
                }}
            }}
        }}"""

    if has_shared_gate:
        ptr_setup = f"""
        const bool is_shared = (row == RNEXP);
        const device uchar* wrow = is_shared
            ? ((const device uchar*)gate_weights)
            : ((const device uchar*)router_weights + (size_t)row * {r_w_stride}u);"""
        write_stmt = """
                if (is_shared) {
                    shared_logits[v] = bfloat(result[j]);
                } else {
                    logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);
                }"""
    else:
        ptr_setup = f"""
        const device uchar* wrow = (const device uchar*)router_weights + (size_t)row * {r_w_stride}u;"""
        write_stmt = """
                logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);"""

    h32_active = bool(prerotate_h32)
    h32_signs_active = bool(h32_active and has_h32_signs)
    h32_blocks_per_row = h // 32
    h32_extra_blocks = ((rpy if any_rows else r) * h32_blocks_per_row) if h32_active else 0
    if h32_active:
        h32_sign_stmt = "hv *= float(h32_signs[hcol]);" if h32_signs_active else ""
        h32_y_guard = "if (threadgroup_position_in_grid.y > 0u) return;\n        " if y_tiles > 1 and not any_rows else ""
        # With any_rows each tile rotates its own rows, so the launch is as wide for every group.
        h32_row = f"r0 + hb / {h32_blocks_per_row}u;\n        if (hrow >= RROWS) return" if any_rows else f"hb / {h32_blocks_per_row}u"
        h32_branch = f"""
    if (blk >= {total_blocks}u) {{
        {h32_y_guard}const uint hb = blk - {total_blocks}u;
        const uint hrow = {h32_row};
        const uint hblk = hb % {h32_blocks_per_row}u;
        const uint hcol = hblk * 32u + slid;
        const size_t hoff = (size_t)hrow * {h}u + hcol;
        float hv = float(x[hoff]);
        {h32_sign_stmt}
        const float rv = mgv_fwht32_lane(hv, slid);
        x_rot[hoff] = half(isfinite(rv) ? clamp(rv, -65504.0f, 65504.0f) : rv);
        return;
    }}"""
    else:
        h32_branch = ""

    r0_expr = f"threadgroup_position_in_grid.y * {rpy}u" if any_rows or y_tiles > 1 else "0u"
    rows_decl = "const uint RROWS = uint(x_shape[0]);" if any_rows else f"constexpr uint RROWS = {r}u;"
    source = f"""
    {rows_decl}
    constexpr uint RK = {h}u;
    constexpr uint RNEXP = {e}u;
    constexpr uint RNTOT = {ntot}u;
    constexpr uint RV = {rv}u;
    constexpr uint RPR = {rpr}u;
    constexpr uint RPS = {rps}u;

    const uint blk = threadgroup_position_in_grid.x;
    const uint r0 = {r0_expr};
    const uint slid = thread_index_in_simdgroup;
    {h32_branch}
    const uint out_row = blk * RPS + slid / RPR;
    const uint rem = slid % RPR;
    const uint v_lane = rem / 8u;
    const uint k_lane = rem % 8u;
    const uint row = out_row < RNTOT ? out_row : (RNTOT - 1u);
    {ptr_setup}

    float result[RV];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RV; ++j) result[j] = 0.0f;
    if (r0 + v_lane * RV < RROWS) {{
        {loop_body}
    }}

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RV; ++j) {{
        result[j] += simd_shuffle_down(result[j], 4);
        result[j] += simd_shuffle_down(result[j], 2);
        result[j] += simd_shuffle_down(result[j], 1);
    }}
    if (k_lane == 0u && out_row < RNTOT) {{
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            const uint v = r0 + v_lane * RV + j;
            if (v < RROWS) {{
                {write_stmt}
            }}
        }}
    }}
    """
    input_names = ["x", "router_weights", "router_scales", "router_biases"]
    output_names = ["logits"]
    if has_shared_gate:
        input_names.extend(["gate_weights", "gate_scales", "gate_biases"])
        output_names.append("shared_logits")
    if h32_signs_active:
        input_names.append("h32_signs")
    if h32_active:
        output_names.append("x_rot")
    tag = f"sg{sgb}g{sgg}" if has_shared_gate else "nosg"
    h32_tag = f"_h32{'sg' if h32_signs_active else ''}" if h32_active else ""
    hdr = (_COMMON_HEADER + _FWHT32_INLINE_HDR) if h32_active else _COMMON_HEADER
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_rlog_{f'any{rpy}' if any_rows else f'r{r}'}_h{h}_e{e}_rb{rtb}g{rtg}_{tag}{h32_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=output_names,
        header=specialize(hdr, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, (((total_blocks + h32_extra_blocks) * 32, y_tiles, 1), (32, 1, 1))


@lru_cache(maxsize=64)
def _shared_glu_epilogue_kernel(shared_inter: int, dtype: Any):
    """Pure-elementwise SwiGLU epilogue for the shared gate+up QMM output of any number of rows."""
    si = int(shared_inter)
    source = f"""
    const uint idx = thread_position_in_grid.x;
    const uint total = uint(gu_raw_shape[0]) * {si}u;
    if (idx >= total) return;
    const uint r = idx / {si}u;
    const uint c = idx - r * {si}u;
    const size_t base = (size_t)r * {2 * si}u + c;
    const bfloat gv = gu_raw[base];
    const bfloat uv = gu_raw[base + {si}u];
    const float silu = float(silu_table[as_type<ushort>(gv)]);
    shared_h[idx] = bfloat(silu * float(uv));
    """
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_sglu_epi_si{si}" + kernel_suffix(dtype),
        input_names=["gu_raw", "silu_table"],
        output_names=["shared_h"],
        header=specialize(_COMMON_HEADER, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )


def _shared_glu_epilogue(gu_raw: mx.array, silu_tbl: mx.array) -> mx.array:
    rows = int(gu_raw.shape[0])
    si = int(gu_raw.shape[1]) // 2
    dtype = gu_raw.dtype
    threads = 256
    grid_x = ((rows * si + threads - 1) // threads) * threads
    kern = _shared_glu_epilogue_kernel(si, dtype)
    (out,) = kern(
        inputs=[gu_raw, silu_tbl],
        grid=(grid_x, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, si)],
        output_dtypes=[dtype],
    )
    return out


def route_logits(
    x: mx.array,
    router: tuple[mx.array, mx.array, mx.array],
    gate: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    *,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    allow_wide_fused: bool = True,
    any_rows: bool = False,
) -> tuple[mx.array, Optional[mx.array]]:
    """Compute ``(logits [M, E], shared_logits [M] | None)`` in one launch (M <= 64 on GPU, any M with ``any_rows``)."""

    rows = int(x.shape[0])
    dtype = x.dtype
    has_sg = gate is not None
    use_qmm_wide = not any_rows and rows > 16 and (
        not allow_wide_fused
        or rows > MAX_ROWS
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    )
    if use_qmm_wide:
        logits = mx.quantized_matmul(
            x,
            *router,
            transpose=True,
            group_size=packing.router_group,
            bits=packing.router_bits,
            mode="affine",
        )
        if has_sg:
            assert gate is not None
            shared_logits = mx.quantized_matmul(
                x,
                *gate,
                transpose=True,
                group_size=packing.eff_shared_gate_group,
                bits=packing.eff_shared_gate_bits,
                mode="affine",
            ).reshape(rows)
            return logits, shared_logits
        return logits, None
    kernel, (grid, tg) = _route_logits_kernel(
        rows,
        geom.hidden,
        geom.num_experts,
        packing.router_bits,
        packing.router_group,
        has_sg,
        packing.eff_shared_gate_bits,
        packing.eff_shared_gate_group,
        dtype,
        any_rows=any_rows,
    )
    if has_sg:
        logits, shared_logits = kernel(
            inputs=[x, *router, *gate],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(rows, geom.num_experts), (rows,)],
            output_dtypes=[dtype, dtype],
        )
        return logits, shared_logits
    (logits,) = kernel(
        inputs=[x, *router],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, geom.num_experts)],
        output_dtypes=[dtype],
    )
    return logits, None


def route_logits_prerotate(
    x: mx.array,
    router: tuple[mx.array, mx.array, mx.array],
    gate: Optional[tuple[mx.array, mx.array, mx.array]],
    h32_signs: Optional[mx.array],
    *,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    allow_wide_fused: bool = True,
    any_rows: bool = False,
) -> tuple[mx.array, Optional[mx.array], mx.array]:
    """Compute ``(logits, shared_logits | None, x_rot_fp16)`` in a single Metal launch."""

    rows = int(x.shape[0])
    dtype = x.dtype
    use_unfused = rows == 1 or (
        not any_rows
        and rows > 16
        and (
            not allow_wide_fused
            or rows > MAX_ROWS
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        )
    )
    if use_unfused:
        logits, shared_logits = route_logits(
            x, router, gate, packing=packing, geom=geom, allow_wide_fused=allow_wide_fused
        )
        return logits, shared_logits, _staged_nax().fwht32_prerotate_rows(x, h32_signs, out_dtype=mx.float16)
    has_sg = gate is not None
    has_signs = h32_signs is not None
    kernel, (grid, tg) = _route_logits_kernel(
        rows,
        geom.hidden,
        geom.num_experts,
        packing.router_bits,
        packing.router_group,
        has_sg,
        packing.eff_shared_gate_bits,
        packing.eff_shared_gate_group,
        dtype,
        prerotate_h32=True,
        has_h32_signs=has_signs,
        any_rows=any_rows,
    )
    inputs: list[mx.array] = [x, *router]
    out_shapes = [(rows, geom.num_experts)]
    out_dtypes: list[Any] = [dtype]
    if has_sg:
        assert gate is not None
        inputs.extend(gate)
        out_shapes.append((rows,))
        out_dtypes.append(dtype)
    if has_signs:
        assert h32_signs is not None
        inputs.append(h32_signs)
    out_shapes.append((rows, geom.hidden))
    out_dtypes.append(mx.float16)
    outs = kernel(
        inputs=inputs,
        grid=grid,
        threadgroup=tg,
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    if has_sg:
        return outs[0], outs[1], outs[2]
    return outs[0], None, outs[1]


def _route_logits_shared_sources(
    rows: int,
    hidden: int,
    num_experts: int,
    shared_inter: int,
    router_bits: int,
    router_group: int,
    shared_bits: int,
    shared_group: int,
    shared_gate_bits: int,
    shared_gate_group: int,
    dtype: Any,
    *,
    prerotate_h32: bool = False,
    has_h32_signs: bool = False,
) -> tuple[str, str, tuple[int, int, int], tuple[int, int, int], list[str], list[str], str]:
    """Build specialized Metal header, body, grid, TG, and ABI for ``route_logits_shared``."""

    r, h, e, si = int(rows), int(hidden), int(num_experts), int(shared_inter)
    rtb, rtg = int(router_bits), int(router_group)
    sb, sg = int(shared_bits), int(shared_group)
    sgb, sgg = int(shared_gate_bits), int(shared_gate_group)

    # Tile M > 16 on grid.y with rpy=16 (vl=4, RV=4, threads=256 <= 704 M1 limit)
    # matching M=16's register footprint while cutting L2 weight reads 2x vs rpy=8.
    rpy = 16 if r > 16 else r
    y_tiles = (r + rpy - 1) // rpy
    vl = _vec_lanes_for_rows(rpy)
    rv = (rpy + vl - 1) // vl
    rpr = 8 * vl
    rps = 32 // rpr
    router_blocks = (e + 1 + 7) // 8
    pair_blocks = (si + 7) // 8
    threads = 64 * vl

    r_w_stride = h * rtb // 8
    sgate_w_stride = h * sgb // 8
    sgu_w_stride = h * sb // 8
    r_ng = h // rtg
    sgate_ng = h // sgg
    sgu_ng = h // sg
    r_sub_cnt = rtg // 8
    sgate_sub_cnt = sgg // 8
    sgu_sub_cnt = sg // 8

    r_load = _qmv_wide_load_word(rtb, "wrow", "k0", "ww")
    r_dot = _qmv_wide_dot8_from_word(rtb, "ww", "scale", "bias", "xc", "result[j]")
    sgate_load = _qmv_wide_load_word(sgb, "wrow", "k0", "ww")
    sgate_dot = _qmv_wide_dot8_from_word(sgb, "ww", "scale", "bias", "xc", "result[j]")
    pg_load = _qmv_wide_load_word(sb, "gate_row", "k0", "gw")
    pg_dot = _qmv_wide_dot8_from_word(sb, "gw", "gate_scale", "gate_bias", "xc", "gate_result[j]")
    pu_load = _qmv_wide_load_word(sb, "up_row", "k0", "uw")
    pu_dot = _qmv_wide_dot8_from_word(sb, "uw", "up_scale", "up_bias", "xc", "up_result[j]")

    r_load_s_any = f"(is_shared ? float(gate_scales[g]) : float(router_scales[(size_t)row * {r_ng}u + g]))"
    r_load_b_any = f"(is_shared ? float(gate_biases[g]) : float(router_biases[(size_t)row * {r_ng}u + g]))"
    r_load_s_router = f"float(router_scales[(size_t)row * {r_ng}u + g])"
    r_load_b_router = f"float(router_biases[(size_t)row * {r_ng}u + g])"

    if (rtb, rtg) == (sgb, sgg):
        router_loop = f"""
        for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
            const float scale = {r_load_s_any};
            const float bias = {r_load_b_any};
            #pragma clang loop unroll(full)
            for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                const uint k0 = g * {rtg}u + sc * 8u;
                {r_load}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < RV; ++j) {{
                    const uint v = r0 + v_lane * RV + j;
                    if (v < RROWS) {{
                        const device bfloat* xc = x + (size_t)v * RK + k0;
                        {r_dot}
                    }}
                }}
            }}
        }}"""
    else:
        router_loop = f"""
        if (is_shared) {{
            for (uint g = k_lane; g < {sgate_ng}u; g += 8u) {{
                const float scale = float(gate_scales[g]);
                const float bias = float(gate_biases[g]);
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {sgate_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {sgg}u + sc * 8u;
                    {sgate_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = r0 + v_lane * RV + j;
                        if (v < RROWS) {{
                            const device bfloat* xc = x + (size_t)v * RK + k0;
                            {sgate_dot}
                        }}
                    }}
                }}
            }}
        }} else {{
            for (uint g = k_lane; g < {r_ng}u; g += 8u) {{
                const float scale = {r_load_s_router};
                const float bias = {r_load_b_router};
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {r_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {rtg}u + sc * 8u;
                    {r_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = r0 + v_lane * RV + j;
                        if (v < RROWS) {{
                            const device bfloat* xc = x + (size_t)v * RK + k0;
                            {r_dot}
                        }}
                    }}
                }}
            }}
        }}"""

    h32_active = bool(prerotate_h32)
    h32_signs_active = bool(h32_active and has_h32_signs)
    base_blocks = router_blocks + pair_blocks
    sgs_per_tg = threads // 32
    h32_num_blks = h // 32
    h32_tgs_per_row = (h32_num_blks + sgs_per_tg - 1) // sgs_per_tg
    h32_extra_blocks = (r * h32_tgs_per_row) if h32_active else 0
    if h32_active:
        h32_sign_stmt = "hv *= float(h32_signs[hcol]);" if h32_signs_active else ""
        h32_y_guard = "if (threadgroup_position_in_grid.y > 0u) return;\n        " if y_tiles > 1 else ""
        h32_branch = f"""
    if (moe_block >= {base_blocks}u) {{
        {h32_y_guard}const uint hb = moe_block - {base_blocks}u;
        const uint hrow = hb / {h32_tgs_per_row}u;
        const uint hblk = (hb % {h32_tgs_per_row}u) * {sgs_per_tg}u + sgid;
        if (hblk < {h32_num_blks}u) {{
            const uint hcol = hblk * 32u + slid;
            const size_t hoff = (size_t)hrow * RK + hcol;
            float hv = float(x[hoff]);
            {h32_sign_stmt}
            const float rv = mgv_fwht32_lane(hv, slid);
            x_rot[hoff] = half(isfinite(rv) ? clamp(rv, -65504.0f, 65504.0f) : rv);
        }}
        return;
    }}"""
    else:
        h32_branch = ""

    r0_expr = f"threadgroup_position_in_grid.y * {rpy}u" if y_tiles > 1 else "0u"
    source = f"""
    constexpr uint RROWS = {r}u;
    constexpr uint ROUTER_BLOCKS = {router_blocks}u;
    constexpr uint RK = {h}u;
    constexpr uint RNEXP = {e}u;
    constexpr uint RNTOT = {e + 1}u;
    constexpr uint SI = {si}u;
    constexpr uint RV = {rv}u;
    constexpr uint RPR = {rpr}u;
    constexpr uint RPS = {rps}u;

    const uint moe_block = threadgroup_position_in_grid.x;
    const uint r0 = {r0_expr};
    const uint sgid = simdgroup_index_in_threadgroup;
    const uint slid = thread_index_in_simdgroup;
    {h32_branch}
    const uint row_in_tg = sgid * RPS + slid / RPR;
    const uint rem = slid % RPR;
    const uint v_lane = rem / 8u;
    const uint k_lane = rem % 8u;

    if (moe_block < ROUTER_BLOCKS) {{
        const uint out_row = moe_block * 8u + row_in_tg;
        const uint row = out_row < RNTOT ? out_row : (RNTOT - 1u);
        const bool is_shared = (row == RNEXP);
        const device uchar* wrow = is_shared
            ? ((const device uchar*)gate_weights)
            : ((const device uchar*)router_weights + (size_t)row * {r_w_stride}u);

        float result[RV];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) result[j] = 0.0f;
        if (r0 + v_lane * RV < RROWS) {{
            {router_loop}
        }}

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            result[j] += simd_shuffle_down(result[j], 4);
            result[j] += simd_shuffle_down(result[j], 2);
            result[j] += simd_shuffle_down(result[j], 1);
        }}
        if (k_lane == 0u && out_row < RNTOT) {{
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RV; ++j) {{
                const uint v = r0 + v_lane * RV + j;
                if (v < RROWS) {{
                    if (is_shared) {{
                        shared_logits[v] = bfloat(result[j]);
                    }} else {{
                        logits[(size_t)v * RNEXP + out_row] = bfloat(result[j]);
                    }}
                }}
            }}
        }}
    }} else {{
        const uint raw_pair = (moe_block - ROUTER_BLOCKS) * 8u + row_in_tg;
        const uint pair = raw_pair < SI ? raw_pair : (SI - 1u);
        const device uchar* gate_row = (const device uchar*)gu_weights + (size_t)pair * {sgu_w_stride}u;
        const device uchar* up_row = (const device uchar*)gu_weights + (size_t)(SI + pair) * {sgu_w_stride}u;
        const device bfloat* gate_srow = gu_scales + (size_t)pair * {sgu_ng}u;
        const device bfloat* gate_brow = gu_biases + (size_t)pair * {sgu_ng}u;
        const device bfloat* up_srow = gu_scales + (size_t)(SI + pair) * {sgu_ng}u;
        const device bfloat* up_brow = gu_biases + (size_t)(SI + pair) * {sgu_ng}u;

        float gate_result[RV];
        float up_result[RV];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            gate_result[j] = 0.0f;
            up_result[j] = 0.0f;
        }}

        if (r0 + v_lane * RV < RROWS) {{
            for (uint g = k_lane; g < {sgu_ng}u; g += 8u) {{
                const float gate_scale = float(gate_srow[g]);
                const float gate_bias = float(gate_brow[g]);
                const float up_scale = float(up_srow[g]);
                const float up_bias = float(up_brow[g]);
                #pragma clang loop unroll(full)
                for (uint sc = 0u; sc < {sgu_sub_cnt}u; ++sc) {{
                    const uint k0 = g * {sg}u + sc * 8u;
                    {pg_load}
                    {pu_load}
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < RV; ++j) {{
                        const uint v = r0 + v_lane * RV + j;
                        if (v < RROWS) {{
                            const device bfloat* xc = x + (size_t)v * RK + k0;
                            {pg_dot}
                            {pu_dot}
                        }}
                    }}
                }}
            }}
        }}

        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RV; ++j) {{
            gate_result[j] += simd_shuffle_down(gate_result[j], 4);
            gate_result[j] += simd_shuffle_down(gate_result[j], 2);
            gate_result[j] += simd_shuffle_down(gate_result[j], 1);
            up_result[j] += simd_shuffle_down(up_result[j], 4);
            up_result[j] += simd_shuffle_down(up_result[j], 2);
            up_result[j] += simd_shuffle_down(up_result[j], 1);
        }}

        if (k_lane == 0u && raw_pair < SI) {{
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RV; ++j) {{
                const uint v = r0 + v_lane * RV + j;
                if (v < RROWS) {{
                    const bfloat gv = bfloat(gate_result[j]);
                    const bfloat uv = bfloat(up_result[j]);
                    const float silu = float(silu_table[as_type<ushort>(gv)]);
                    shared_h[(size_t)v * SI + raw_pair] = bfloat(silu * float(uv));
                }}
            }}
        }}
    }}
    """
    h32_tag = f"_h32{'sg' if h32_signs_active else ''}" if h32_active else ""
    name = (
        f"mtplx_moe_grouped_logits_r{r}_h{h}_e{e}_si{si}"
        f"_rb{rtb}g{rtg}_sb{sb}g{sg}_sgb{sgb}g{sgg}{h32_tag}" + kernel_suffix(dtype)
    )
    input_names = [
        "x",
        "router_weights", "router_scales", "router_biases",
        "gate_weights", "gate_scales", "gate_biases",
        "gu_weights", "gu_scales", "gu_biases",
        "silu_table",
    ]
    output_names = ["logits", "shared_logits", "shared_h"]
    if h32_signs_active:
        input_names.append("h32_signs")
    if h32_active:
        output_names.append("x_rot")
    hdr = (_COMMON_HEADER + _FWHT32_INLINE_HDR) if h32_active else _COMMON_HEADER
    total_blocks = base_blocks + h32_extra_blocks
    grid = (threads * total_blocks, y_tiles, 1)
    tg = (threads, 1, 1)
    return specialize(hdr, dtype), specialize(source, dtype), grid, tg, input_names, output_names, name


def route_logits_shared_standalone_metal(
    rows: int,
    hidden: int,
    num_experts: int,
    shared_inter: int,
    *,
    router_bits: int = 8,
    router_group: int = 64,
    shared_bits: int = 8,
    shared_group: int = 64,
    shared_gate_bits: int = 8,
    shared_gate_group: int = 64,
    dtype: Any = mx.bfloat16,
    prerotate_h32: bool = False,
    has_h32_signs: bool = False,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    """Emit a standalone compilable ``.metal`` unit and ``(grid, tg)`` for ``route_logits_shared``."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    hdr, body, grid, tg, input_names, output_names, name = _route_logits_shared_sources(
        rows,
        hidden,
        num_experts,
        shared_inter,
        router_bits,
        router_group,
        shared_bits,
        shared_group,
        shared_gate_bits,
        shared_gate_group,
        dtype,
        prerotate_h32=prerotate_h32,
        has_h32_signs=has_h32_signs,
    )
    dt = "bfloat" if dtype == mx.bfloat16 else "half"
    u32_inputs = {"router_weights", "gate_weights", "gu_weights"}
    params: list[str] = []
    slot = 0
    for nm in input_names:
        if nm in u32_inputs:
            params.append(f"    const device uint* {nm} [[buffer({slot})]]")
        elif nm == "h32_signs":
            params.append(f"    const device char* {nm} [[buffer({slot})]]")
        else:
            params.append(f"    const device {dt}* {nm} [[buffer({slot})]]")
        slot += 1
    for nm in output_names:
        out_t = "half" if nm == "x_rot" else dt
        params.append(f"    device {out_t}* {nm} [[buffer({slot})]]")
        slot += 1
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    src = f"{hdr}\nkernel void {name}(\n" + ",\n".join(params) + "\n) {\n" + body + "\n}\n"
    return src, grid, tg


@lru_cache(maxsize=64)
def _route_logits_shared_kernel(
    rows: int,
    hidden: int,
    num_experts: int,
    shared_inter: int,
    router_bits: int,
    router_group: int,
    shared_bits: int,
    shared_group: int,
    shared_gate_bits: int,
    shared_gate_group: int,
    dtype: Any,
    prerotate_h32: bool = False,
    has_h32_signs: bool = False,
):
    """Combined router logits + shared gate + shared gate/up + SwiGLU (M = 2..64)."""

    hdr, body, grid, tg, input_names, output_names, name = _route_logits_shared_sources(
        rows,
        hidden,
        num_experts,
        shared_inter,
        router_bits,
        router_group,
        shared_bits,
        shared_group,
        shared_gate_bits,
        shared_gate_group,
        dtype,
        prerotate_h32=prerotate_h32,
        has_h32_signs=has_h32_signs,
    )
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=output_names,
        header=hdr,
        source=body,
        ensure_row_contiguous=True,
    )
    return kernel, (grid, tg)


def route_logits_shared(
    x: mx.array,
    router: tuple[mx.array, mx.array, mx.array],
    gate: tuple[mx.array, mx.array, mx.array],
    shared_gu: tuple[mx.array, mx.array, mx.array],
    silu_tbl: mx.array,
    *,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    allow_wide_fused: bool = True,
) -> tuple[mx.array, mx.array, mx.array]:
    """Compute ``(logits [M, E], shared_logits [M], shared_h [M, SI])`` in 1 launch (M=2..64 on GPU)."""

    rows = int(x.shape[0])
    dtype = x.dtype
    if rows == 1:
        logits, shared_logits = route_logits(x, router, gate, packing=packing, geom=geom)
        gu = mx.quantized_matmul(
            x, *shared_gu, transpose=True, group_size=packing.shared_group, bits=packing.shared_bits, mode="affine"
        )
        g, u = mx.split(gu, 2, axis=-1)
        shared_h = (silu_tbl[g.view(mx.uint16)].astype(mx.float32) * u.astype(mx.float32)).astype(dtype)
        return logits, shared_logits, shared_h
    use_qmm_wide = rows > 16 and (
        not allow_wide_fused
        or rows > MAX_ROWS
        or mx.default_device() != mx.gpu
        or not mx.metal.is_available()
    )
    if use_qmm_wide:
        logits, shared_logits = route_logits(
            x, router, gate, packing=packing, geom=geom, allow_wide_fused=False
        )
        assert shared_logits is not None
        gu = mx.quantized_matmul(
            x, *shared_gu, transpose=True, group_size=packing.shared_group, bits=packing.shared_bits, mode="affine"
        )
        shared_h = _shared_glu_epilogue(gu, silu_tbl)
        return logits, shared_logits, shared_h
    kernel, (grid, tg) = _route_logits_shared_kernel(
        rows,
        geom.hidden,
        geom.num_experts,
        geom.shared_inter,
        packing.router_bits,
        packing.router_group,
        packing.shared_bits,
        packing.shared_group,
        packing.eff_shared_gate_bits,
        packing.eff_shared_gate_group,
        dtype,
    )
    return kernel(
        inputs=[x, *router, *gate, *shared_gu, silu_tbl],
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, geom.num_experts), (rows,), (rows, geom.shared_inter)],
        output_dtypes=[dtype, dtype, dtype],
    )


def route_logits_shared_prerotate(
    x: mx.array,
    router: tuple[mx.array, mx.array, mx.array],
    gate: tuple[mx.array, mx.array, mx.array],
    shared_gu: tuple[mx.array, mx.array, mx.array],
    silu_tbl: mx.array,
    h32_signs: Optional[mx.array],
    *,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    allow_wide_fused: bool = True,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Compute ``(logits, shared_logits, shared_h, x_rot_fp16)`` in ONE Metal launch (M=2..64 on GPU)."""

    rows = int(x.shape[0])
    dtype = x.dtype
    use_unfused = rows == 1 or (
        rows > 16
        and (
            not allow_wide_fused
            or rows > MAX_ROWS
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
        )
    )
    if use_unfused:
        logits, shared_logits, shared_h = route_logits_shared(
            x, router, gate, shared_gu, silu_tbl,
            packing=packing, geom=geom, allow_wide_fused=allow_wide_fused,
        )
        return logits, shared_logits, shared_h, _staged_nax().fwht32_prerotate_rows(x, h32_signs, out_dtype=mx.float16)
    has_signs = h32_signs is not None
    kernel, (grid, tg) = _route_logits_shared_kernel(
        rows,
        geom.hidden,
        geom.num_experts,
        geom.shared_inter,
        packing.router_bits,
        packing.router_group,
        packing.shared_bits,
        packing.shared_group,
        packing.eff_shared_gate_bits,
        packing.eff_shared_gate_group,
        dtype,
        prerotate_h32=True,
        has_h32_signs=has_signs,
    )
    inputs: list[mx.array] = [x, *router, *gate, *shared_gu, silu_tbl]
    if has_signs:
        assert h32_signs is not None
        inputs.append(h32_signs)
    return kernel(
        inputs=inputs,
        grid=grid,
        threadgroup=tg,
        output_shapes=[(rows, geom.num_experts), (rows,), (rows, geom.shared_inter), (rows, geom.hidden)],
        output_dtypes=[dtype, dtype, dtype, mx.float16],
    )


# ---------------------------------------------------------------------------
# Kernel 2b: Single-TG Fused Route Tail + CSR Grouping (supports multi-pass!)
# ---------------------------------------------------------------------------


def _route_tail_max_tg_threads() -> int:
    """Cap threadgroup size: 256 on M1/M2/unknown/fallback, 512 on M3/M4, 1024 on NAX."""
    if nax_detect.nax_available():
        return 1024
    from mtplx.kernels.hc_prefill import device_high_register_threadgroup_cap

    if device_high_register_threadgroup_cap() < 1024:
        return 256
    return 512


def _route_tail_shared_down_snippet(
    rows: int,
    total_threads: int,
    hidden: int,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
) -> tuple[str, int]:
    """Build coalesced, zero-barrier ``shared_down`` work on idle cores alongside TG 0.

    Uses 32 lanes/col (1 col/SG) when ``shared_inter`` is a multiple of 256
    (e.g. 35B ``si=512`` -> 256 TGs at 256 threads, filling all 80 M5 Ultra
    cores with 3.2 TGs/core and coalesced 256B/128B row reads), 16 lanes/col
    when a multiple of 128 (e.g. Flash-Next ``si=640`` -> 160 TGs), else 8.
    Hoists weight dequantization outside the row loop and uses ``uint4`` loads
    for ``shared_h`` so M=6/8 stays low-register with zero local spills.
    """

    sgs_per_tg = total_threads // 32
    if shared_inter >= 256 and (shared_inter % 256) == 0 and shared_group >= 8:
        lpc = 32
    elif shared_inter >= 128 and (shared_inter % 128) == 0 and shared_group >= 8 and (hidden % 2) == 0:
        lpc = 16
    else:
        lpc = 8
    cols_per_sg = 32 // lpc
    cols_per_tg = sgs_per_tg * cols_per_sg
    x_tiles = (hidden + cols_per_tg - 1) // cols_per_tg
    rpy = 8 if rows > 16 else (rows if rows <= 8 else 4)
    y_tiles = (rows + rpy - 1) // rpy
    dng = shared_inter // shared_group
    k_step = lpc * 8
    w_stride = shared_inter * shared_bits // 8
    if shared_bits == 8:
        deq_code = """const uint2 sww = *(const device uint2*)(wrow + k);
                    const float4 wf0 = fma(float4(as_type<uchar4>(sww.x)), float4(sc), float4(bi));
                    const float4 wf1 = fma(float4(as_type<uchar4>(sww.y)), float4(sc), float4(bi));"""
        dot_code = """const uint4 xv = *(const device uint4*)(shared_h + (size_t)(r0 + j) * {si}u + k);
                        const float4 x0 = float4(as_type<vec<bfloat, 4>>(xv.xy));
                        const float4 x1 = float4(as_type<vec<bfloat, 4>>(xv.zw));
                        const float4 dp = fma(x0, wf0, x1 * wf1);
                        sh_res[j] += (dp.x + dp.y) + (dp.z + dp.w);""".format(si=shared_inter)
    else:
        deq_code = """const uint sww = *(const device uint*)(wrow + (k >> 1u));
                    const uchar4 wbb = as_type<uchar4>(sww);
                    const float4 wfe = fma(float4(wbb & uchar4(0x0fu)), float4(sc), float4(bi));
                    const float4 wfo = fma(float4(wbb >> 4u), float4(sc), float4(bi));"""
        dot_code = """const uint4 xv = *(const device uint4*)(shared_h + (size_t)(r0 + j) * {si}u + k);
                        const float4 x0 = float4(as_type<vec<bfloat, 4>>(xv.xy));
                        const float4 x1 = float4(as_type<vec<bfloat, 4>>(xv.zw));
                        const float4 xe = float4(x0.x, x0.z, x1.x, x1.z);
                        const float4 xo = float4(x0.y, x0.w, x1.y, x1.w);
                        const float4 dp = fma(xe, wfe, xo * wfo);
                        sh_res[j] += (dp.x + dp.y) + (dp.z + dp.w);""".format(si=shared_inter)

    if lpc == 32:
        lane_addr = f"const uint k_lane = lane;\n            const uint col_sh = sh_tx * {cols_per_tg}u + sg;"
        reduce_code = "sh_res[j] = simd_sum(sh_res[j]);"
    elif lpc == 16:
        lane_addr = (
            "const uint sg_row = lane >> 4u;\n"
            "            const uint k_lane = lane & 15u;\n"
            f"            const uint col_sh = sh_tx * {cols_per_tg}u + sg * 2u + sg_row;"
        )
        reduce_code = (
            "sh_res[j] += simd_shuffle_down(sh_res[j], 8);\n"
            "                    sh_res[j] += simd_shuffle_down(sh_res[j], 4);\n"
            "                    sh_res[j] += simd_shuffle_down(sh_res[j], 2);\n"
            "                    sh_res[j] += simd_shuffle_down(sh_res[j], 1);"
        )
    else:
        lane_addr = (
            "const uint sg_row = lane >> 3u;\n"
            "            const uint k_lane = lane & 7u;\n"
            f"            const uint col_sh = sh_tx * {cols_per_tg}u + sg * 4u + sg_row;"
        )
        reduce_code = (
            "sh_res[j] += simd_shuffle_down(sh_res[j], 4);\n"
            "                    sh_res[j] += simd_shuffle_down(sh_res[j], 2);\n"
            "                    sh_res[j] += simd_shuffle_down(sh_res[j], 1);"
        )

    if y_tiles == 1:
        tile_addr = "const uint sh_tx = sh_id;\n            const uint r0 = 0u;"
        row_loop = f"""#pragma clang loop unroll(full)
                    for (uint j = 0u; j < {rpy}u; ++j) {{
                        {dot_code}
                    }}"""
        store_loop = f"""#pragma clang loop unroll(full)
                    for (uint j = 0u; j < {rpy}u; ++j) {{
                        const bfloat gval = gate_table[as_type<ushort>(shared_logits[j])];
                        shared_y[(size_t)j * {hidden}u + col_sh] = bfloat(float(gval) * float(bfloat(sh_res[j])));
                    }}"""
    else:
        tile_addr = (
            f"const uint sh_tx = sh_id % {x_tiles}u;\n"
            f"            const uint sh_ty = sh_id / {x_tiles}u;\n"
            f"            const uint r0 = sh_ty * {rpy}u;\n"
            f"            const uint rcnt = min({rpy}u, {rows}u - r0);"
        )
        row_loop = f"""#pragma clang loop unroll(full)
                    for (uint j = 0u; j < {rpy}u; ++j) {{
                        if (j < rcnt) {{
                            {dot_code}
                        }}
                    }}"""
        store_loop = f"""#pragma clang loop unroll(full)
                    for (uint j = 0u; j < {rpy}u; ++j) {{
                        if (j < rcnt) {{
                            const uint rr = r0 + j;
                            const bfloat gval = gate_table[as_type<ushort>(shared_logits[rr])];
                            shared_y[(size_t)rr * {hidden}u + col_sh] = bfloat(float(gval) * float(bfloat(sh_res[j])));
                        }}
                    }}"""

    k_guard_open = "" if (shared_inter % k_step) == 0 else f"if (k < {shared_inter}u) {{"
    k_guard_close = "" if (shared_inter % k_step) == 0 else "}"
    snippet = f"""
        if (threadgroup_position_in_grid.x > 0u) {{
            const uint sh_id = threadgroup_position_in_grid.x - 1u;
            {tile_addr}
            {lane_addr}
            if (col_sh < {hidden}u) {{
                const device uchar* wrow = (const device uchar*)shared_w + (size_t)col_sh * {w_stride}u;
                const device bfloat* srow = shared_s + (size_t)col_sh * {dng}u;
                const device bfloat* brow = shared_b + (size_t)col_sh * {dng}u;
                float sh_res[{rpy}];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < {rpy}u; ++j) sh_res[j] = 0.0f;
                for (uint k0 = 0u; k0 < {shared_inter}u; k0 += {k_step}u) {{
                    const uint k = k0 + k_lane * 8u;
                    {k_guard_open}
                    const uint g = k / {shared_group}u;
                    const float sc = float(srow[g]);
                    const float bi = float(brow[g]);
                    {deq_code}
                    {row_loop}
                    {k_guard_close}
                }}
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < {rpy}u; ++j) {{
                    {reduce_code}
                }}
                if (k_lane == 0u) {{
                    {store_loop}
                }}
            }}
            return;
        }}"""
    return snippet, x_tiles * y_tiles

def _route_tail_grouped_kernel(
    rows: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    has_shared: bool,
    dtype: Any,
    max_tg_threads: Optional[int] = None,
    col_tiles_gu: int = 0,
    col_tiles_dn: int = 0,
    shared_down_cfg: Optional[tuple[int, int, int, int]] = None,
    live: bool = False,
):
    cap = (
        _route_tail_max_tg_threads()
        if max_tg_threads is None
        else int(max_tg_threads)
    )
    if shared_down_cfg is not None:
        # Keep TG <= 512 when appending shared_down TGs (stays <= Apple7 704 cap & avoids high-reg abort).
        cap = min(cap, 512)
    return _route_tail_grouped_kernel_cached(
        int(rows),
        int(num_experts),
        int(top_k),
        bool(norm_topk),
        bool(has_shared),
        dtype,
        cap,
        int(col_tiles_gu),
        int(col_tiles_dn),
        shared_down_cfg,
        bool(live),
    )


def _can_fused_route_tail(rows: int, num_experts: int, top_k: int, cap: int) -> bool:
    """True when the fused single-TG route-tail + CSR kernel supports ``(rows, E, K)``."""

    m, e, k = int(rows), int(num_experts), int(top_k)
    p = m * k
    if m < 1 or k < 1 or p > MAX_PAIRS or e <= 0 or e >= 65536:
        return False
    if e % 32 == 0 and 32 <= e <= 256 and int(cap) >= 256:
        return True
    if e % 128 == 0 and 32 <= (e // 4) <= int(cap):
        return True
    return False


def _edited(source: str, edits: Sequence[tuple[str, str]], what: str) -> str:
    """``source`` with each text of ``edits`` replaced where it stands, which must be exactly once."""

    for old, new in edits:
        if source.count(old) != 1:
            raise RuntimeError(f"{what}: {source.count(old)} places for {old.strip()[:60]!r}")
        source = source.replace(old, new)
    return source


#: A check in which some rows do not count (``live_rows`` 0): the routing lists no expert for them ...
_LIVE_ROUTE_EDITS = (
    ("if (slot < 32u) {", "if (live_rows[row] == 0) {\n                    } else if (slot < 32u) {"),
    ("uint u_base = 0u, c_base = 0u, u_tot = 0u;", "uint u_base = 0u, c_base = 0u, u_tot = 0u, c_tot = 0u;"),
    ("u_tot += sg_u[s];", "u_tot += sg_u[s];\n            c_tot += sg_c[s];"),
    ("pair_offsets[P] = P;", "pair_offsets[P] = c_tot;"),
    ("pair_offsets[tid] = P;", "pair_offsets[tid] = c_tot;"),
)
#: ... and the down step reads none: such a row gets zero from the experts.
_LIVE_DOWN_EDITS = (
    ("    const uint lane = thread_index_in_simdgroup;\n", "    const uint lane = thread_index_in_simdgroup;\n    const bool counts = live_rows[row] != 0;\n"),
    ("for (uint slot = sg; slot < TOP_K; slot += ROUTED_SGS) {", "for (uint slot = sg; counts && slot < TOP_K; slot += ROUTED_SGS) {"),
    ("for (uint first = 0u; first < min(TOP_K, 8u); ++first) {", "for (uint first = 0u; counts && first < min(TOP_K, 8u); ++first) {"),
)


def serves_live_rows(rows: int, num_experts: int, top_k: int) -> bool:
    """Whether a check of ``rows`` can be told which of its rows count."""

    m, e, k = int(rows), int(num_experts), int(top_k)
    return FOLD_ROUTE_MAX_ROWS < m <= 10 and e % 32 == 0 and 32 <= e <= 256 and m * k <= 64 and max(m * 32, e) <= _route_tail_max_tg_threads()


def _route_tail_grouped_sources(
    rows: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    has_shared: bool,
    dtype: Any,
    max_tg_threads: int,
    col_tiles_gu: int = 0,
    col_tiles_dn: int = 0,
    shared_down_cfg: Optional[tuple[int, int, int, int]] = None,
    live: bool = False,
) -> tuple[str, str, int, list[str], list[str], str]:
    """Generate ``(header, source, total_threads, input_names, output_names, name)``."""

    m, e, k = int(rows), int(num_experts), int(top_k)
    cap = int(max_tg_threads)
    p = m * k
    emit_indirect = int(col_tiles_gu) > 0 and int(col_tiles_dn) > 0
    has_sdown = bool(has_shared and shared_down_cfg is not None and m >= 2)
    ig_tag = f"_ig{col_tiles_gu}x{col_tiles_dn}" if emit_indirect else ""
    sd_tag = (
        f"_sdh{shared_down_cfg[0]}i{shared_down_cfg[1]}b{shared_down_cfg[2]}g{shared_down_cfg[3]}"
        if has_sdown and shared_down_cfg is not None
        else ""
    )
    ig_write_u = (
        f"""
            indirect_grid[0] = {int(col_tiles_gu)}u;
            indirect_grid[1] = u_tot;
            indirect_grid[2] = 1u;
            indirect_grid[3] = {int(col_tiles_dn)}u;
            indirect_grid[4] = u_tot;
            indirect_grid[5] = 1u;"""
        if emit_indirect
        else ""
    )
    ig_write_tot = (
        f"""
            indirect_grid[0] = {int(col_tiles_gu)}u;
            indirect_grid[1] = total_unique;
            indirect_grid[2] = 1u;
            indirect_grid[3] = {int(col_tiles_dn)}u;
            indirect_grid[4] = total_unique;
            indirect_grid[5] = 1u;"""
        if emit_indirect
        else ""
    )

    input_names = ["logits"]
    output_names = ["expert_ids", "route_scores"]
    if has_shared:
        input_names.extend(["shared_logits", "gate_table"])
        output_names.append("shared_factor")
    output_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    if emit_indirect:
        output_names.append("indirect_grid")
    if has_sdown:
        input_names.extend(["shared_h", "shared_w", "shared_s", "shared_b"])
        output_names.append("shared_y")
    sh_tag = "sh" if has_shared else "nosh"

    use_1sg_per_row = (
        e % 32 == 0
        and 32 <= e <= 256
        and 1 <= m <= 16
        and m * 32 <= cap
        and p <= m * 32
    )
    use_bitmask_csr = (
        use_1sg_per_row
        and p <= 64
        and e <= 256
        and max(m * 32, e) <= cap
    )
    if use_bitmask_csr:
        total_threads = max(m * 32, e)
        total_simds = total_threads // 32
        ept = e // 32
        sdown_code = ""
        if has_sdown and shared_down_cfg is not None:
            sdown_code, _ = _route_tail_shared_down_snippet(m, total_threads, *shared_down_cfg)
        renorm_1sg = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept_reg[j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j] / total;
        """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j];
        """
        shared_factor_1sg = (
            "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
            if has_shared
            else ""
        )
        source = f"""
        constexpr uint ROWS = {m}u;
        constexpr uint EXPERTS = {e}u;
        constexpr uint TOP_K = {k}u;
        constexpr uint P = {p}u;
        constexpr uint EPT = {ept}u;
        constexpr uint TOTAL_SIMDS = {total_simds}u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        {sdown_code}

        threadgroup atomic_uint mask_lo[EXPERTS];
        threadgroup atomic_uint mask_hi[EXPERTS];
        threadgroup uint sg_u[TOTAL_SIMDS];
        threadgroup uint sg_c[TOTAL_SIMDS];

        if (tid < EXPERTS) {{
            atomic_store_explicit(&mask_lo[tid], 0u, memory_order_relaxed);
            atomic_store_explicit(&mask_hi[tid], 0u, memory_order_relaxed);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < ROWS) {{
            const uint row = sg;
            const device bfloat* in = logits + (size_t)row * EXPERTS;
            float ld[EPT];
            float maxval = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float v = float(in[i * 32u + lane]);
                ld[i] = v;
                maxval = (maxval < v) ? v : maxval;
            }}
            maxval = simd_max(maxval);
            float normalizer = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float ev = fast::exp(ld[i] - maxval);
                ld[i] = ev;
                normalizer += ev;
            }}
            normalizer = simd_sum(normalizer);
            const float inv_norm = 1.0f / normalizer;
            uint candidates[EPT];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const bfloat g = bfloat(ld[i] * inv_norm);
                candidates[i] = route_sort_key(g, i * 32u + lane);
            }}
            bfloat kept_reg[TOP_K];
            for (uint s = 0u; s < TOP_K; ++s) {{
                uint best = 0u;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) best = max(best, candidates[i]);
                const uint winner = simd_max(best);
                const uint kslot = TOP_K - 1u - s;
                if (lane == 0u) {{
                    const uint slot = row * TOP_K + kslot;
                    const uint idx = winner & 0xFFFFu;
                    expert_ids[slot] = idx;
                    kept_reg[kslot] = decode_sort_key(winner);
                    if (slot < 32u) {{
                        atomic_fetch_or_explicit(&mask_lo[idx], 1u << slot, memory_order_relaxed);
                    }} else {{
                        atomic_fetch_or_explicit(&mask_hi[idx], 1u << (slot - 32u), memory_order_relaxed);
                    }}
                }}
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {{
                    if (candidates[i] == winner) candidates[i] = 0u;
                }}
            }}
            if (lane == 0u) {{
                {renorm_1sg}
                {shared_factor_1sg}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint mlo = (tid < EXPERTS) ? atomic_load_explicit(&mask_lo[tid], memory_order_relaxed) : 0u;
        const uint mhi = (tid < EXPERTS) ? atomic_load_explicit(&mask_hi[tid], memory_order_relaxed) : 0u;
        const uint cnt = popcount(mlo) + popcount(mhi);
        const uint active = uint(cnt > 0u);

        const uint u_pre = simd_prefix_exclusive_sum(active);
        const uint u_sum = simd_sum(active);
        const uint c_pre = simd_prefix_exclusive_sum(cnt);
        const uint c_sum = simd_sum(cnt);
        if (lane == 0u) {{
            sg_u[sg] = u_sum;
            sg_c[sg] = c_sum;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_base = 0u, c_base = 0u, u_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < TOTAL_SIMDS; ++s) {{
            if (s < sg) {{ u_base += sg_u[s]; c_base += sg_c[s]; }}
            u_tot += sg_u[s];
        }}

        if (tid == 0u) {{
            num_unique[0] = u_tot;
            pair_offsets[P] = P;{ig_write_u}
        }}
        if (active) {{
            const uint rank = u_base + u_pre;
            uint pos = c_base + c_pre;
            unique_experts[rank] = tid;
            pair_offsets[rank] = pos;
            uint b = mlo;
            while (b != 0u) {{
                const uint bit = ctz(b);
                pair_indices[pos++] = bit;
                b &= (b - 1u);
            }}
            b = mhi;
            while (b != 0u) {{
                const uint bit = ctz(b);
                pair_indices[pos++] = 32u + bit;
                b &= (b - 1u);
            }}
        }}
        if (tid < P && tid >= u_tot) {{
            unique_experts[tid] = 0u;
            pair_offsets[tid] = P;
        }}
        """
        if live:
            source = _edited(source, _LIVE_ROUTE_EDITS, "routing of a check with live rows")
            input_names.append("live_rows")
        name = f"mtplx_moe_grouped_route_tailbm_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}{ig_tag}{sd_tag}{'_live' if live else ''}" + kernel_suffix(dtype)
        return specialize(_ROUTE_TAIL_HEADER, dtype), specialize(source, dtype), total_threads, input_names, output_names, name

    if live:
        raise ValueError(f"no routing with live rows for {m} rows of {e} experts")
    if use_1sg_per_row:
        total_threads = m * 32
        total_simds = m
        ept = e // 32
        sdown_code = ""
        if has_sdown and shared_down_cfg is not None:
            sdown_code, _ = _route_tail_shared_down_snippet(m, total_threads, *shared_down_cfg)
        renorm_1sg = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept_reg[j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j] / total;
        """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j];
        """
        shared_factor_1sg = (
            "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
            if has_shared
            else ""
        )
        source = f"""
        constexpr uint ROWS = {m}u;
        constexpr uint EXPERTS = {e}u;
        constexpr uint TOP_K = {k}u;
        constexpr uint P = {p}u;
        constexpr uint EPT = {ept}u;
        constexpr uint TOTAL_SIMDS = {total_simds}u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        {sdown_code}

        threadgroup uint winners[P];
        threadgroup uint sg_tmp[TOTAL_SIMDS];
        threadgroup uint grp_cnt[P];
        threadgroup uint grp_off[P + 1];

        if (sg < ROWS) {{
            const uint row = sg;
            const device bfloat* in = logits + (size_t)row * EXPERTS;
            float ld[EPT];
            float maxval = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float v = float(in[i * 32u + lane]);
                ld[i] = v;
                maxval = (maxval < v) ? v : maxval;
            }}
            maxval = simd_max(maxval);
            float normalizer = 0.0f;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const float ev = fast::exp(ld[i] - maxval);
                ld[i] = ev;
                normalizer += ev;
            }}
            normalizer = simd_sum(normalizer);
            const float inv_norm = 1.0f / normalizer;
            uint candidates[EPT];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < EPT; ++i) {{
                const bfloat g = bfloat(ld[i] * inv_norm);
                candidates[i] = route_sort_key(g, i * 32u + lane);
            }}
            bfloat kept_reg[TOP_K];
            for (uint s = 0u; s < TOP_K; ++s) {{
                uint best = 0u;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) best = max(best, candidates[i]);
                const uint winner = simd_max(best);
                const uint kslot = TOP_K - 1u - s;
                if (lane == 0u) {{
                    const uint slot = row * TOP_K + kslot;
                    const uint idx = winner & 0xFFFFu;
                    winners[slot] = idx;
                    expert_ids[slot] = idx;
                    kept_reg[kslot] = decode_sort_key(winner);
                }}
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {{
                    if (candidates[i] == winner) candidates[i] = 0u;
                }}
            }}
            if (lane == 0u) {{
                {renorm_1sg}
                {shared_factor_1sg}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool is_first = false;
        uint my_e = 0u;
        if (tid < P) {{
            my_e = winners[tid];
            is_first = true;
            for (uint i = 0u; i < tid; ++i) {{
                if (winners[i] == my_e) {{
                    is_first = false;
                    break;
                }}
            }}
        }}

        uint rank = simd_prefix_exclusive_sum(uint(is_first));
        const uint local_cnt = simd_sum(uint(is_first));
        if (lane == 0u) sg_tmp[sg] = local_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_base = 0u;
        uint total_unique = 0u;
        for (uint s = 0u; s < TOTAL_SIMDS; ++s) {{
            if (s < sg) sg_base += sg_tmp[s];
            total_unique += sg_tmp[s];
        }}
        rank += sg_base;

        if (tid == 0u) {{
            num_unique[0] = total_unique;{ig_write_tot}
        }}
        if (is_first) {{
            uint cnt = 0u;
            for (uint i = tid; i < P; ++i) cnt += uint(winners[i] == my_e);
            unique_experts[rank] = my_e;
            grp_cnt[rank] = cnt;
        }}
        if (tid < P && tid >= total_unique) {{
            unique_experts[tid] = 0u;
            grp_cnt[tid] = 0u;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_val = (tid < total_unique) ? grp_cnt[tid] : 0u;
        const uint c_pre = simd_prefix_exclusive_sum(c_val);
        const uint c_sum = simd_sum(c_val);
        if (lane == 0u) sg_tmp[sg] = c_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint c_base = 0u;
        for (uint s = 0u; s < sg; ++s) c_base += sg_tmp[s];
        if (tid < P) {{
            const uint off = c_pre + c_base;
            grp_off[tid] = off;
            pair_offsets[tid] = off;
        }}
        if (tid == 0u) {{
            pair_offsets[P] = P;
            grp_off[P] = P;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (is_first) {{
            uint pos = grp_off[rank];
            for (uint i = tid; i < P; ++i) {{
                if (winners[i] == my_e) pair_indices[pos++] = i;
            }}
        }}
        """
        name = f"mtplx_moe_grouped_route_tail1sg_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}{ig_tag}{sd_tag}" + kernel_suffix(dtype)
        return specialize(_ROUTE_TAIL_HEADER, dtype), specialize(source, dtype), total_threads, input_names, output_names, name

    # Wide 1-SG-per-row bitmask CSR (E <= 256, P <= 640, M = 17..64 or narrow cap):
    # 256 threads (8 simdgroups, <= 704 M1 safe), <= 20.1 KiB TG SRAM.
    if e % 32 == 0 and 32 <= e <= 256 and cap >= 256 and p <= MAX_PAIRS:
        total_threads = 256
        total_simds = 8
        ept = e // 32
        words = (p + 31) // 32
        sdown_code = ""
        if has_sdown and shared_down_cfg is not None:
            sdown_code, _ = _route_tail_shared_down_snippet(m, total_threads, *shared_down_cfg)
        renorm_1sg = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept_reg[j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j] / total;
        """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept_reg[j];
        """
        shared_factor_1sg = (
            "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
            if has_shared
            else ""
        )
        source = f"""
        constexpr uint ROWS = {m}u;
        constexpr uint EXPERTS = {e}u;
        constexpr uint TOP_K = {k}u;
        constexpr uint P = {p}u;
        constexpr uint WORDS = {words}u;
        constexpr uint EPT = {ept}u;
        constexpr uint TOTAL_THREADS = {total_threads}u;
        constexpr uint TOTAL_SIMDS = {total_simds}u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        {sdown_code}

        threadgroup atomic_uint slots[WORDS][EXPERTS];
        threadgroup uint sg_u[TOTAL_SIMDS];
        threadgroup uint sg_c[TOTAL_SIMDS];
        static_assert(
            sizeof(slots) + sizeof(sg_u) + sizeof(sg_c) <= 24576u,
            "wide 1-SG route tail bitmask exceeds 24 KiB TG SRAM"
        );

        if (tid < EXPERTS) {{
            for (uint w = 0u; w < WORDS; ++w) {{
                atomic_store_explicit(&slots[w][tid], 0u, memory_order_relaxed);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r_base = 0u; r_base < ROWS; r_base += TOTAL_SIMDS) {{
            const uint row = r_base + sg;
            if (row < ROWS) {{
                const device bfloat* in = logits + (size_t)row * EXPERTS;
                float ld[EPT];
                float maxval = -metal::numeric_limits<float>::max();
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {{
                    const float v = float(in[i * 32u + lane]);
                    ld[i] = v;
                    maxval = (maxval < v) ? v : maxval;
                }}
                maxval = simd_max(maxval);
                float normalizer = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {{
                    const float ev = fast::exp(ld[i] - maxval);
                    ld[i] = ev;
                    normalizer += ev;
                }}
                normalizer = simd_sum(normalizer);
                const float inv_norm = 1.0f / normalizer;
                uint candidates[EPT];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < EPT; ++i) {{
                    const bfloat g = bfloat(ld[i] * inv_norm);
                    candidates[i] = route_sort_key(g, i * 32u + lane);
                }}
                bfloat kept_reg[TOP_K];
                for (uint s = 0u; s < TOP_K; ++s) {{
                    uint best = 0u;
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < EPT; ++i) best = max(best, candidates[i]);
                    const uint winner = simd_max(best);
                    const uint kslot = TOP_K - 1u - s;
                    if (lane == 0u) {{
                        const uint slot = row * TOP_K + kslot;
                        const uint idx = winner & 0xFFFFu;
                        expert_ids[slot] = idx;
                        kept_reg[kslot] = decode_sort_key(winner);
                        atomic_fetch_or_explicit(
                            &slots[slot >> 5u][idx],
                            1u << (slot & 31u),
                            memory_order_relaxed
                        );
                    }}
                    #pragma clang loop unroll(full)
                    for (uint i = 0u; i < EPT; ++i) {{
                        if (candidates[i] == winner) candidates[i] = 0u;
                    }}
                }}
                if (lane == 0u) {{
                    {renorm_1sg}
                    {shared_factor_1sg}
                }}
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = 0u;
        if (tid < EXPERTS) {{
            for (uint w = 0u; w < WORDS; ++w) {{
                cnt += popcount(atomic_load_explicit(&slots[w][tid], memory_order_relaxed));
            }}
        }}
        const uint active = uint(cnt > 0u);
        const uint u_pre = simd_prefix_exclusive_sum(active);
        const uint u_sum = simd_sum(active);
        const uint c_pre = simd_prefix_exclusive_sum(cnt);
        const uint c_sum = simd_sum(cnt);
        if (lane == 0u) {{
            sg_u[sg] = u_sum;
            sg_c[sg] = c_sum;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint u_base = 0u, c_base = 0u, u_tot = 0u;
        #pragma clang loop unroll(full)
        for (uint s = 0u; s < TOTAL_SIMDS; ++s) {{
            if (s < sg) {{ u_base += sg_u[s]; c_base += sg_c[s]; }}
            u_tot += sg_u[s];
        }}

        if (tid == 0u) {{
            num_unique[0] = u_tot;
            pair_offsets[P] = P;{ig_write_u}
        }}
        if (active) {{
            const uint rank = u_base + u_pre;
            uint pos = c_base + c_pre;
            unique_experts[rank] = tid;
            pair_offsets[rank] = pos;
            for (uint w = 0u; w < WORDS; ++w) {{
                uint b = atomic_load_explicit(&slots[w][tid], memory_order_relaxed);
                while (b != 0u) {{
                    const uint bit = ctz(b);
                    pair_indices[pos++] = (w << 5u) + bit;
                    b &= (b - 1u);
                }}
            }}
        }}
        for (uint z = u_tot + tid; z < P; z += TOTAL_THREADS) {{
            unique_experts[z] = 0u;
            pair_offsets[z] = P;
        }}
        """
        name = f"mtplx_moe_grouped_route_tailwbm_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}{ig_tag}{sd_tag}" + kernel_suffix(dtype)
        return specialize(_ROUTE_TAIL_HEADER, dtype), specialize(source, dtype), total_threads, input_names, output_names, name

    row_threads = e // 4
    row_warps = row_threads // 32
    assert e % 128 == 0 and row_threads <= cap and e < 65536 and p <= MAX_PAIRS
    orig_rows_per_pass = min(m, cap // row_threads)
    orig_total_threads = orig_rows_per_pass * row_threads
    use_wide_multipass = (m > 16) or (p > orig_total_threads)
    if use_wide_multipass:
        eff_cap = min(cap, 512) if row_threads <= 512 else cap
        rows_per_pass = max(1, min(m, eff_cap // row_threads))
        total_threads = rows_per_pass * row_threads
        words = (p + 31) // 32
        chunk_e = min(128, e, total_threads)
        chunk_simds = chunk_e // 32
        assert e % chunk_e == 0 and chunk_e % 32 == 0
        sdown_code = ""
        if has_sdown and shared_down_cfg is not None:
            sdown_code, _ = _route_tail_shared_down_snippet(m, total_threads, *shared_down_cfg)
        renorm_mp = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept[slot_row][j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[slot_row][j] / total;
        """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[slot_row][j];
        """
        shared_factor_mp = (
            "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
            if has_shared
            else ""
        )
        source = f"""
        constexpr uint ROWS = {m}u;
        constexpr uint ROWS_PER_PASS = {rows_per_pass}u;
        constexpr uint EXPERTS = {e}u;
        constexpr uint TOP_K = {k}u;
        constexpr uint P = {p}u;
        constexpr uint WORDS = {words}u;
        constexpr uint CHUNK_E = {chunk_e}u;
        constexpr uint CHUNK_SIMDS = {chunk_simds}u;
        constexpr uint ROW_THREADS = {row_threads}u;
        constexpr uint ROW_WARPS = {row_warps}u;
        constexpr uint TOTAL_THREADS = {total_threads}u;

        const uint tid = thread_position_in_threadgroup.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        {sdown_code}
        const uint slot_row = tid / ROW_THREADS;
        const uint local = tid % ROW_THREADS;
        const uint row_warp = local / 32u;

        threadgroup float local_max[ROWS_PER_PASS][32];
        threadgroup float local_norm[ROWS_PER_PASS][32];
        threadgroup uint row_partial[ROWS_PER_PASS * ROW_WARPS];
        threadgroup bfloat kept[ROWS_PER_PASS][TOP_K];
        threadgroup uint winners[P];
        threadgroup atomic_uint slots[WORDS][CHUNK_E];
        threadgroup uint sg_u[CHUNK_SIMDS];
        threadgroup uint sg_c[CHUNK_SIMDS];
        threadgroup uint chunk_u_off;
        threadgroup uint chunk_c_off;
        static_assert(
            sizeof(local_max) + sizeof(local_norm) + sizeof(row_partial)
            + sizeof(kept) + sizeof(winners) + sizeof(slots)
            + sizeof(sg_u) + sizeof(sg_c) + 8u <= 24576u,
            "wide multi-pass route tail exceeds 24 KiB TG SRAM"
        );

        for (uint r_base = 0u; r_base < ROWS; r_base += ROWS_PER_PASS) {{
            const uint row = r_base + slot_row;
            const bool active = row < ROWS;

            float ld[4];
            if (active) {{
                const device bfloat* in = logits + (size_t)row * EXPERTS + local * 4u;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);
            }} else {{
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) ld[i] = 0.0f;
            }}

            if (row_warp == 0u) {{
                local_max[slot_row][lane] = -metal::numeric_limits<float>::infinity();
                local_norm[slot_row][lane] = 0.0f;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {{
                float maxval = -metal::numeric_limits<float>::max();
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
                maxval = simd_max(maxval);
                if (lane == 0u) local_max[slot_row][row_warp] = maxval;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active && row_warp == 0u) {{
                float maxval = simd_max(local_max[slot_row][lane]);
                if (lane == 0u) local_max[slot_row][0] = maxval;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active) {{
                const float maxval = local_max[slot_row][0];
                float normalizer = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {{
                    const float ev = fast::exp(ld[i] - maxval);
                    ld[i] = ev;
                    normalizer += ev;
                }}
                normalizer = simd_sum(normalizer);
                if (lane == 0u) local_norm[slot_row][row_warp] = normalizer;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active && row_warp == 0u) {{
                float normalizer = simd_sum(local_norm[slot_row][lane]);
                if (lane == 0u) local_norm[slot_row][0] = normalizer;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint candidates[4] = {{0u, 0u, 0u, 0u}};
            if (active) {{
                const float inv_norm = 1.0f / local_norm[slot_row][0];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {{
                    const bfloat g = bfloat(ld[i] * inv_norm);
                    candidates[i] = route_sort_key(g, local * 4u + i);
                }}
            }}

            for (uint s = 0u; s < TOP_K; ++s) {{
                if (active) {{
                    uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
                    best = simd_max(best);
                    if (lane == 0u) row_partial[slot_row * ROW_WARPS + row_warp] = best;
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (active) {{
                    uint winner = row_partial[slot_row * ROW_WARPS];
                    for (uint w = 1u; w < ROW_WARPS; ++w) {{
                        winner = max(winner, row_partial[slot_row * ROW_WARPS + w]);
                    }}
                    if (local == 0u) {{
                        const uint kslot = TOP_K - 1u - s;
                        const uint slot = row * TOP_K + kslot;
                        const uint idx = winner & 0xFFFFu;
                        winners[slot] = idx;
                        expert_ids[slot] = idx;
                        kept[slot_row][kslot] = decode_sort_key(winner);
                    }}
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < 4; ++i) {{
                        if (candidates[i] == winner) candidates[i] = 0u;
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            if (active && local == 0u) {{
                {renorm_mp}
                {shared_factor_mp}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (tid == 0u) {{
            chunk_u_off = 0u;
            chunk_c_off = 0u;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint e_base = 0u; e_base < EXPERTS; e_base += CHUNK_E) {{
            if (tid < CHUNK_E) {{
                for (uint w = 0u; w < WORDS; ++w) {{
                    atomic_store_explicit(&slots[w][tid], 0u, memory_order_relaxed);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint p = tid; p < P; p += TOTAL_THREADS) {{
                const uint ex = winners[p];
                if (ex >= e_base && ex < e_base + CHUNK_E) {{
                    atomic_fetch_or_explicit(
                        &slots[p >> 5u][ex - e_base],
                        1u << (p & 31u),
                        memory_order_relaxed
                    );
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint cnt = 0u;
            uint active = 0u;
            uint u_pre = 0u;
            uint c_pre = 0u;
            if (tid < CHUNK_E) {{
                for (uint w = 0u; w < WORDS; ++w) {{
                    cnt += popcount(atomic_load_explicit(&slots[w][tid], memory_order_relaxed));
                }}
                active = uint(cnt > 0u);
                u_pre = simd_prefix_exclusive_sum(active);
                const uint u_sum = simd_sum(active);
                c_pre = simd_prefix_exclusive_sum(cnt);
                const uint c_sum = simd_sum(cnt);
                if (lane == 0u) {{
                    sg_u[sg] = u_sum;
                    sg_c[sg] = c_sum;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint base_u_chunk = chunk_u_off;
            const uint base_c_chunk = chunk_c_off;
            uint u_base = 0u, c_base = 0u, u_chunk = 0u, c_chunk = 0u;
            #pragma clang loop unroll(full)
            for (uint s = 0u; s < CHUNK_SIMDS; ++s) {{
                if (s < sg) {{ u_base += sg_u[s]; c_base += sg_c[s]; }}
                u_chunk += sg_u[s];
                c_chunk += sg_c[s];
            }}
            if (tid < CHUNK_E && active) {{
                const uint rank = base_u_chunk + u_base + u_pre;
                uint pos = base_c_chunk + c_base + c_pre;
                unique_experts[rank] = e_base + tid;
                pair_offsets[rank] = pos;
                for (uint w = 0u; w < WORDS; ++w) {{
                    uint b = atomic_load_explicit(&slots[w][tid], memory_order_relaxed);
                    while (b != 0u) {{
                        const uint bit = ctz(b);
                        pair_indices[pos++] = (w << 5u) + bit;
                        b &= (b - 1u);
                    }}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {{
                chunk_u_off = base_u_chunk + u_chunk;
                chunk_c_off = base_c_chunk + c_chunk;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        const uint total_unique = chunk_u_off;
        if (tid == 0u) {{
            num_unique[0] = total_unique;
            pair_offsets[P] = P;{ig_write_tot}
        }}
        for (uint z = total_unique + tid; z < P; z += TOTAL_THREADS) {{
            unique_experts[z] = 0u;
            pair_offsets[z] = P;
        }}
        """
        tg_tag = f"_tg{total_threads}"
        name = f"mtplx_moe_grouped_route_tailmp_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}{tg_tag}{ig_tag}{sd_tag}" + kernel_suffix(dtype)
        return specialize(_ROUTE_TAIL_HEADER, dtype), specialize(source, dtype), total_threads, input_names, output_names, name

    rows_per_pass = orig_rows_per_pass
    total_threads = orig_total_threads
    total_simds = total_threads // 32
    sdown_code = ""
    if has_sdown and shared_down_cfg is not None:
        sdown_code, _ = _route_tail_shared_down_snippet(m, total_threads, *shared_down_cfg)

    renorm_code = """
            bfloat total = bfloat(0.0f);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) total = kept[row * TOP_K + j] + total;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[row * TOP_K + j] / total;
    """ if norm_topk else """
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < TOP_K; ++j) route_scores[row * TOP_K + j] = kept[row * TOP_K + j];
    """
    shared_factor_stmt = (
        "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
        if has_shared
        else ""
    )

    source = f"""
    constexpr uint ROWS = {m}u;
    constexpr uint ROWS_PER_PASS = {rows_per_pass}u;
    constexpr uint EXPERTS = {e}u;
    constexpr uint TOP_K = {k}u;
    constexpr uint P = {p}u;
    constexpr uint ROW_THREADS = {row_threads}u;
    constexpr uint ROW_WARPS = {row_warps}u;
    constexpr uint TOTAL_SIMDS = {total_simds}u;

    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    {sdown_code}
    const uint slot_row = tid / ROW_THREADS;
    const uint local = tid % ROW_THREADS;
    const uint row_warp = local / 32u;

    threadgroup float local_max[ROWS_PER_PASS][32];
    threadgroup float local_norm[ROWS_PER_PASS][32];
    threadgroup uint row_partial[ROWS_PER_PASS * ROW_WARPS];
    threadgroup uint winners[P];
    threadgroup bfloat kept[P];
    threadgroup uint sg_tmp[TOTAL_SIMDS];
    threadgroup uint grp_cnt[P];
    threadgroup uint grp_off[P + 1];

    for (uint r_base = 0u; r_base < ROWS; r_base += ROWS_PER_PASS) {{
        const uint row = r_base + slot_row;
        const bool active = row < ROWS;

        float ld[4];
        if (active) {{
            const device bfloat* in = logits + (size_t)row * EXPERTS + local * 4u;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);
        }} else {{
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) ld[i] = 0.0f;
        }}

        if (row_warp == 0u) {{
            local_max[slot_row][lane] = -metal::numeric_limits<float>::infinity();
            local_norm[slot_row][lane] = 0.0f;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {{
            float maxval = -metal::numeric_limits<float>::max();
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
            maxval = simd_max(maxval);
            if (lane == 0u) local_max[slot_row][row_warp] = maxval;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && row_warp == 0u) {{
            float maxval = simd_max(local_max[slot_row][lane]);
            if (lane == 0u) local_max[slot_row][0] = maxval;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {{
            const float maxval = local_max[slot_row][0];
            float normalizer = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {{
                const float ev = fast::exp(ld[i] - maxval);
                ld[i] = ev;
                normalizer += ev;
            }}
            normalizer = simd_sum(normalizer);
            if (lane == 0u) local_norm[slot_row][row_warp] = normalizer;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active && row_warp == 0u) {{
            float normalizer = simd_sum(local_norm[slot_row][lane]);
            if (lane == 0u) local_norm[slot_row][0] = normalizer;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint candidates[4] = {{0u, 0u, 0u, 0u}};
        if (active) {{
            const float inv_norm = 1.0f / local_norm[slot_row][0];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {{
                const bfloat g = bfloat(ld[i] * inv_norm);
                candidates[i] = route_sort_key(g, local * 4u + i);
            }}
        }}

        for (uint s = 0u; s < TOP_K; ++s) {{
            if (active) {{
                uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
                best = simd_max(best);
                if (lane == 0u) row_partial[slot_row * ROW_WARPS + row_warp] = best;
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {{
                uint winner = row_partial[slot_row * ROW_WARPS];
                for (uint w = 1u; w < ROW_WARPS; ++w) {{
                    winner = max(winner, row_partial[slot_row * ROW_WARPS + w]);
                }}
                if (local == 0u) {{
                    const uint slot = row * TOP_K + (TOP_K - 1u - s);
                    const uint idx = winner & 0xFFFFu;
                    winners[slot] = idx;
                    expert_ids[slot] = idx;
                    kept[slot] = decode_sort_key(winner);
                }}
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {{
                    if (candidates[i] == winner) candidates[i] = 0u;
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        if (active && local == 0u) {{
            {renorm_code}
            {shared_factor_stmt}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    // CSR expert grouping directly on TG-resident winners[0..P-1] (zero extra launch!)
    bool is_first = false;
    uint my_e = 0u;
    if (tid < P) {{
        my_e = winners[tid];
        is_first = true;
        for (uint i = 0u; i < tid; ++i) {{
            if (winners[i] == my_e) {{
                is_first = false;
                break;
            }}
        }}
    }}

    uint rank = simd_prefix_exclusive_sum(uint(is_first));
    const uint local_cnt = simd_sum(uint(is_first));
    if (lane == 0u) sg_tmp[sg] = local_cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base = 0u;
    uint total_unique = 0u;
    for (uint s = 0u; s < TOTAL_SIMDS; ++s) {{
        if (s < sg) sg_base += sg_tmp[s];
        total_unique += sg_tmp[s];
    }}
    rank += sg_base;

    if (tid == 0u) {{
        num_unique[0] = total_unique;{ig_write_tot}
    }}
    if (is_first) {{
        uint cnt = 0u;
        for (uint i = tid; i < P; ++i) cnt += uint(winners[i] == my_e);
        unique_experts[rank] = my_e;
        grp_cnt[rank] = cnt;
    }}
    if (tid < P && tid >= total_unique) {{
        unique_experts[tid] = 0u;
        grp_cnt[tid] = 0u;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c_val = (tid < total_unique) ? grp_cnt[tid] : 0u;
    const uint c_pre = simd_prefix_exclusive_sum(c_val);
    const uint c_sum = simd_sum(c_val);
    if (lane == 0u) sg_tmp[sg] = c_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c_base = 0u;
    for (uint s = 0u; s < sg; ++s) c_base += sg_tmp[s];
    if (tid < P) {{
        const uint off = c_pre + c_base;
        grp_off[tid] = off;
        pair_offsets[tid] = off;
    }}
    if (tid == 0u) {{
        pair_offsets[P] = P;
        grp_off[P] = P;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (is_first) {{
        uint pos = grp_off[rank];
        for (uint i = tid; i < P; ++i) {{
            if (winners[i] == my_e) pair_indices[pos++] = i;
        }}
    }}
    """
    tg_tag = "" if cap >= 1024 else f"_tg{cap}"
    name = f"mtplx_moe_grouped_route_tail_{sh_tag}_m{m}_e{e}_k{k}_n{int(norm_topk)}{tg_tag}{ig_tag}{sd_tag}" + kernel_suffix(dtype)
    return specialize(_ROUTE_TAIL_HEADER, dtype), specialize(source, dtype), total_threads, input_names, output_names, name


@lru_cache(maxsize=128)
def _route_tail_grouped_kernel_cached(
    rows: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    has_shared: bool,
    dtype: Any,
    max_tg_threads: int,
    col_tiles_gu: int = 0,
    col_tiles_dn: int = 0,
    shared_down_cfg: Optional[tuple[int, int, int, int]] = None,
    live: bool = False,
):
    """Single-launch fused softmax + stable top-K + renorm + gate lookup + CSR grouping."""

    header, source, total_threads, input_names, output_names, name = _route_tail_grouped_sources(
        rows,
        num_experts,
        top_k,
        norm_topk,
        has_shared,
        dtype,
        max_tg_threads,
        col_tiles_gu=col_tiles_gu,
        col_tiles_dn=col_tiles_dn,
        shared_down_cfg=shared_down_cfg,
        live=live,
    )
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=output_names,
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )
    return kernel, total_threads


def route_tail_grouped_standalone_metal(
    rows: int,
    num_experts: int,
    top_k: int,
    *,
    norm_topk: bool = True,
    has_shared: bool = True,
    dtype: Any = mx.bfloat16,
    max_tg_threads: int = 512,
    col_tiles_gu: int = 16,
    col_tiles_dn: int = 64,
    shared_down_cfg: Optional[tuple[int, int, int, int]] = None,
) -> tuple[str, int]:
    """Emit ``(metal_source, total_threads)`` for offline AIR compiler verification."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    header, body, total_threads, input_names, output_names, _name = _route_tail_grouped_sources(
        rows,
        num_experts,
        top_k,
        norm_topk,
        has_shared,
        dtype,
        max_tg_threads,
        col_tiles_gu=col_tiles_gu,
        col_tiles_dn=col_tiles_dn,
        shared_down_cfg=shared_down_cfg,
    )
    st = "bfloat" if dtype == mx.bfloat16 else "half"
    in_types = {
        "logits": f"const device {st}*",
        "shared_logits": f"const device {st}*",
        "gate_table": f"const device {st}*",
        "shared_h": f"const device {st}*",
        "shared_w": "const device uint*",
        "shared_s": f"const device {st}*",
        "shared_b": f"const device {st}*",
    }
    out_types = {
        "expert_ids": "device uint*",
        "route_scores": f"device {st}*",
        "shared_factor": f"device {st}*",
        "unique_experts": "device uint*",
        "pair_offsets": "device uint*",
        "pair_indices": "device uint*",
        "num_unique": "device uint*",
        "indirect_grid": "device uint*",
        "shared_y": f"device {st}*",
    }
    params: list[str] = []
    slot = 0
    for nm in input_names:
        params.append(f"    {in_types[nm]} {nm} [[buffer({slot})]]")
        slot += 1
    for nm in output_names:
        params.append(f"    {out_types[nm]} {nm} [[buffer({slot})]]")
        slot += 1
    params.extend(
        [
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
    )
    full = (
        f"{header}\n"
        f"[[kernel, max_total_threads_per_threadgroup({total_threads})]]\n"
        "void mtplx_moe_route_tail_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return full, total_threads


def wide_direct_schedule_standalone_metal(
    pairs: int,
    *,
    num_experts: int = 256,
    col_tiles_gu: int = 16,
    col_tiles_dn: int = 64,
    emit_indirect: bool = True,
) -> tuple[str, int]:
    """Emit ``(metal_source, threads)`` for ``_WIDE_DIRECT_SCHEDULE_SOURCE`` verification."""

    _ = (col_tiles_gu, col_tiles_dn)
    p = int(pairs)
    e = int(num_experts)
    if not (1 <= p <= MAX_PAIRS) or e != 256:
        raise ValueError(f"wide_direct_schedule requires 1 <= pairs <= {MAX_PAIRS} and E=256, got P={p}, E={e}")
    defs = (
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup>\n"
        "#include <metal_atomic>\n"
        "using namespace metal;\n"
        f"constant constexpr int PAIRS = {p};\n"
    )
    if emit_indirect:
        params = [
            "    const device uint* ids [[buffer(0)]]",
            "    device uint* row_map [[buffer(1)]]",
            "    device uint* sorted_ids [[buffer(2)]]",
            "    device uint* inverse [[buffer(3)]]",
            "    device uint* tile_desc [[buffer(4)]]",
            "    device uint* tile_count [[buffer(5)]]",
            "    device uint* indirect_grid [[buffer(6)]]",
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
        body = _WIDE_DIRECT_SCHEDULE_SOURCE
    else:
        params = [
            "    const device uint* ids [[buffer(0)]]",
            "    device uint* row_map [[buffer(1)]]",
            "    device uint* sorted_ids [[buffer(2)]]",
            "    device uint* inverse [[buffer(3)]]",
            "    device int* tile_start [[buffer(4)]]",
            "    device int* row_start [[buffer(5)]]",
            "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
        body = _WIDE_SCHEDULE_SOURCE
    full = (
        f"{defs}\n"
        "[[kernel, max_total_threads_per_threadgroup(256)]]\n"
        "void mtplx_moe_wide_schedule_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return full, 256


def _build_indirect_grid_fallback(num_unique: mx.array, col_tiles_gu: int, col_tiles_dn: int) -> mx.array:
    return mx.concatenate(
        [
            mx.array([int(col_tiles_gu)], dtype=mx.uint32),
            num_unique,
            mx.array([1, int(col_tiles_dn)], dtype=mx.uint32),
            num_unique,
            mx.array([1], dtype=mx.uint32),
        ],
        axis=0,
    )


def route_tail_grouped(
    logits: mx.array,
    shared_logits: Optional[mx.array],
    gate_tbl: Optional[mx.array],
    *,
    top_k: int,
    norm_topk_prob: bool = True,
    col_tiles_gu: int = 0,
    col_tiles_dn: int = 0,
    live_rows: Optional[mx.array] = None,
) -> tuple[mx.array, mx.array, Optional[mx.array], ExpertGroups]:
    """Compute ``(expert_ids, route_scores, shared_factor, groups)``.

    Fuses routing tail + CSR expert grouping (+ optional 24-byte
    ``MtplxMoeIndirectGrid`` when ``col_tiles_gu > 0 and col_tiles_dn > 0``)
    into ONE Metal launch for ``E <= 256`` (``E % 32 == 0``) and ``E % 128 == 0``
    across ``1 <= M <= 64`` and ``P <= 640``.
    """

    rows, num_experts = int(logits.shape[0]), int(logits.shape[1])
    k = int(top_k)
    dtype = logits.dtype
    pairs = rows * k
    has_shared = shared_logits is not None and gate_tbl is not None
    emit_indirect = int(col_tiles_gu) > 0 and int(col_tiles_dn) > 0

    max_tg_threads = _route_tail_max_tg_threads()
    if _can_fused_route_tail(rows, num_experts, k, max_tg_threads):
        kernel, total_threads = _route_tail_grouped_kernel(
            rows,
            num_experts,
            k,
            bool(norm_topk_prob),
            has_shared,
            dtype,
            max_tg_threads,
            col_tiles_gu=int(col_tiles_gu) if emit_indirect else 0,
            col_tiles_dn=int(col_tiles_dn) if emit_indirect else 0,
            **({"live": True} if live_rows is not None else {}),
        )
        inputs = [logits, shared_logits, gate_tbl] if has_shared else [logits]
        if live_rows is not None:
            inputs.append(live_rows)
        out_shapes = [(rows, k), (rows, k)]
        out_dtypes: list[Any] = [mx.uint32, dtype]
        if has_shared:
            out_shapes.append((rows,))
            out_dtypes.append(dtype)
        out_shapes.extend([(pairs,), (pairs + 1,), (pairs,), (1,)])
        out_dtypes.extend([mx.uint32, mx.uint32, mx.uint32, mx.uint32])
        if emit_indirect:
            out_shapes.append((6,))
            out_dtypes.append(mx.uint32)
        outs = kernel(
            inputs=inputs,
            grid=(total_threads, 1, 1),
            threadgroup=(total_threads, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )
        eids, scores = outs[0], outs[1]
        idx = 2
        sfactor = outs[idx] if has_shared else None
        if has_shared:
            idx += 1
        uexp, poff, pidx, nuniq = outs[idx : idx + 4]
        ig = outs[idx + 4] if emit_indirect else None
        return eids, scores, sfactor, ExpertGroups(uexp, poff, pidx, nuniq, ig)

    # General fallback for arbitrary num_experts (still exact + static shapes).
    gates = mx.softmax(logits, axis=-1, precise=True)
    eids = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:].astype(mx.uint32)
    scores = mx.take_along_axis(gates, eids, axis=-1)
    if norm_topk_prob:
        scores = scores / scores.sum(axis=-1, keepdims=True)
    sfactor = gate_tbl[shared_logits.view(mx.uint16)].astype(dtype) if has_shared else None
    groups = group_expert_pairs(eids, num_experts)
    if emit_indirect:
        ig = _build_indirect_grid_fallback(groups.num_unique, col_tiles_gu, col_tiles_dn)
        groups = ExpertGroups(groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique, ig)
    return eids, scores.astype(dtype), sfactor, groups


def route_tail_grouped_with_shared_down(
    logits: mx.array,
    shared_logits: Optional[mx.array],
    gate_tbl: Optional[mx.array],
    shared_h: Optional[mx.array],
    shared_down: Optional[tuple[mx.array, mx.array, mx.array]],
    *,
    top_k: int,
    norm_topk_prob: bool,
    col_tiles_gu: int,
    col_tiles_dn: int,
    hidden: int,
    shared_bits: int,
    shared_group: int,
) -> tuple[mx.array, mx.array, Optional[mx.array], ExpertGroups, Optional[mx.array]]:
    """Run ``route_tail_grouped`` (with 24-byte ``indirect_grid``) plus ``shared_down`` on idle cores."""

    rows, num_experts = int(logits.shape[0]), int(logits.shape[1])
    k = int(top_k)
    dtype = logits.dtype
    pairs = rows * k
    has_shared = (
        shared_logits is not None
        and gate_tbl is not None
        and shared_h is not None
        and shared_down is not None
    )
    cap = min(_route_tail_max_tg_threads(), 512)
    si = int(shared_h.shape[-1]) if (has_shared and shared_h is not None) else 0
    if (
        has_shared
        and rows >= 2
        and si > 0
        and si % int(shared_group) == 0
        and int(hidden) % 32 == 0
        and int(col_tiles_gu) > 0
        and int(col_tiles_dn) > 0
        and _can_fused_route_tail(rows, num_experts, k, cap)
    ):
        assert shared_logits is not None and gate_tbl is not None
        assert shared_h is not None and shared_down is not None
        cfg = (int(hidden), si, int(shared_bits), int(shared_group))
        kernel, total_threads = _route_tail_grouped_kernel(
            rows,
            num_experts,
            k,
            bool(norm_topk_prob),
            True,
            dtype,
            cap,
            col_tiles_gu=int(col_tiles_gu),
            col_tiles_dn=int(col_tiles_dn),
            shared_down_cfg=cfg,
        )
        _, extra_tgs = _route_tail_shared_down_snippet(rows, total_threads, *cfg)
        outs = kernel(
            inputs=[logits, shared_logits, gate_tbl, shared_h, *shared_down],
            grid=((1 + extra_tgs) * total_threads, 1, 1),
            threadgroup=(total_threads, 1, 1),
            output_shapes=[
                (rows, k),
                (rows, k),
                (rows,),
                (pairs,),
                (pairs + 1,),
                (pairs,),
                (1,),
                (6,),
                (rows, int(hidden)),
            ],
            output_dtypes=[
                mx.uint32,
                dtype,
                dtype,
                mx.uint32,
                mx.uint32,
                mx.uint32,
                mx.uint32,
                mx.uint32,
                dtype,
            ],
        )
        eids, scores, sfactor, uexp, poff, pidx, nuniq, ig, shared_y = outs
        return eids, scores, sfactor, ExpertGroups(uexp, poff, pidx, nuniq, ig), shared_y

    eids, scores, sfactor, groups = route_tail_grouped(
        logits,
        shared_logits,
        gate_tbl,
        top_k=k,
        norm_topk_prob=norm_topk_prob,
        col_tiles_gu=int(col_tiles_gu),
        col_tiles_dn=int(col_tiles_dn),
    )
    return eids, scores, sfactor, groups, None


# ---------------------------------------------------------------------------
# Kernel 3: Coalesced Paired Routed Gate/Up + SwiGLU
#   + Appended Shared Expert Gate/Up + SwiGLU (zero routed register bloat!)
#   + Optional Folded Softmax + Top-K (+ CSR) for narrow widths M <= 3
# ---------------------------------------------------------------------------


def _shared_glu_tg_snippet(
    rows: int,
    hidden: int,
    shared_inter: int,
    sb: int,
    sg: int,
    s_tile_expr: str,
    *,
    up_tg_name: str = "up_tg",
    pass_rows: int = 2,
) -> tuple[str, int]:
    """Return ``(metal_snippet, shared_tgs)`` for shared gate+up+SwiGLU TGs (4 SGs, 128 threads).

    Reuses the caller's ``threadgroup bfloat {up_tg_name}[2][...][pass_rows]`` buffer.
    When ``pass_rows == min(rows, 8)`` in ``_grouped_routed_glu_kernel``, reads
    ``shared_gu_w`` ONCE across all ``M <= 8`` verify rows (instead of 4x) while
    staying within the routed branch's 8-accumulator register budget.
    """

    m, h, si = int(rows), int(hidden), int(shared_inter)
    if m == 1:
        # M=1: exact qmv_fast / qmv matching MLX's quantized_matmul(x[1, H], shared_gu)
        s_fast = routed_uses_fast(h, 2 * si, sb)
        s_vpt = (16 if s_fast else 8) if sb == 4 else (8 if s_fast else 4)
        s_blk = s_vpt * 32
        s_wbytes = h * sb // 8
        s_gprow = h // sg
        s_bpt = s_vpt * sb // 8
        s_sdiv = sg // s_vpt
        s_wtype = "uint2" if s_fast else "uint"
        if s_fast:
            s_loop = f"""
            for (uint k = 0u; k < {h}u; k += {s_blk}u) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                s_qdot_pair(sx_p + k, wa, float(*ss_p), float(*sb_p), sr0a, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sr0b);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}"""
        else:
            s_loop = f"""
            int k = 0;
            for (; k < {h - s_blk}; k += {s_blk}) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                s_qdot_pair(sx_p + k, wa, float(*ss_p), float(*sb_p), sr0a, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sr0b);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}
            const int s_rem = clamp({h} - k - int(lane * {s_vpt}u), 0, {s_vpt});
            if (s_rem > 0) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                s_qdot_pair_safe(sx_p + k, s_rem, wa, float(*ss_p), float(*sb_p), sr0a, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sr0b);
            }}"""
        snippet = f"""
        const uint s_tile = {s_tile_expr};
        if (s_tile >= {si // 4}u) return;
        const uint scol0 = s_tile * 4u + sg * 2u;
        const uint srow_off = (is_up ? {si}u : 0u) + scol0;
        const device bfloat* sx_p = value + lane * {s_vpt}u;
        const device uchar* sw_p = (const device uchar*)shared_gu_w + (size_t)srow_off * {s_wbytes}u + lane * {s_bpt}u;
        const device bfloat* ss_p = shared_gu_s + (size_t)srow_off * {s_gprow}u + lane / {s_sdiv}u;
        const device bfloat* sb_p = shared_gu_b + (size_t)srow_off * {s_gprow}u + lane / {s_sdiv}u;
        float sr0a = 0.0f, sr0b = 0.0f;
        {s_loop}
        if (is_up) {{
            float ua = simd_sum(sr0a), ub = simd_sum(sr0b);
            if (lane == 0u) {{ {up_tg_name}[sg][0][0] = bfloat(ua); {up_tg_name}[sg][0][1] = bfloat(ub); }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_up) {{
            float ga = simd_sum(sr0a), gb = simd_sum(sr0b);
            if (lane == 0u) {{
                shared_h[scol0]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float({up_tg_name}[sg][0][0]));
                shared_h[scol0 + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float({up_tg_name}[sg][0][1]));
            }}
        }}
        return;
        """
        return snippet, si // 4

    # M >= 2: exact qmv_wide_impl, 2 gate SGs + 2 up SGs = 8 pairs/TG (4 rows/SG x 8 k_lanes).
    s_wstride = h * sb // 8
    s_ng = h // sg
    s_sub = sg // 8
    pr = max(2, min(m, int(pass_rows)))
    s_load = _qmv_wide_load_word(sb, "sw_row", "k0", "sww")
    s_dot = _qmv_wide_dot8_from_word(sb, "sww", "s_sc", "s_bi", "sxc", "sres[j]")
    snippet = f"""
        const uint s_tile = {s_tile_expr};
        if (s_tile >= {si // 8}u) return;
        const uint row_in_sg = lane / 8u;
        const uint k_lane = lane % 8u;
        const uint pair_col = s_tile * 8u + sg * 4u + row_in_sg;
        const uint srow = (is_up ? {si}u : 0u) + pair_col;
        const device uchar* sw_row = (const device uchar*)shared_gu_w + (size_t)srow * {s_wstride}u;
        const device bfloat* ss_row = shared_gu_s + (size_t)srow * {s_ng}u;
        const device bfloat* sb_row = shared_gu_b + (size_t)srow * {s_ng}u;

        for (uint r_base = 0u; r_base < {m}u; r_base += {pr}u) {{
            float sres[{pr}];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < {pr}u; ++j) sres[j] = 0.0f;
            for (uint g = k_lane; g < {s_ng}u; g += 8u) {{
                const float s_sc = float(ss_row[g]);
                const float s_bi = float(sb_row[g]);
                for (uint sc = 0u; sc < {s_sub}u; ++sc) {{
                    const uint k0 = g * {sg}u + sc * 8u;
                    {s_load}
                    for (uint j = 0u; j < {pr}u; ++j) {{
                        const uint r_idx = r_base + j;
                        if (r_idx < {m}u) {{
                            const device bfloat* sxc = value + (size_t)r_idx * {h}u + k0;
                            {s_dot}
                        }}
                    }}
                }}
            }}
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < {pr}u; ++j) {{
                sres[j] += simd_shuffle_down(sres[j], 4);
                sres[j] += simd_shuffle_down(sres[j], 2);
                sres[j] += simd_shuffle_down(sres[j], 1);
            }}
            if (is_up && k_lane == 0u) {{
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < {pr}u; ++j) {{
                    {up_tg_name}[sg][row_in_sg][j] = bfloat(sres[j]);
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!is_up && k_lane == 0u) {{
                for (uint j = 0u; j < {pr}u; ++j) {{
                    const uint r_idx = r_base + j;
                    if (r_idx < {m}u) {{
                        const bfloat gv = bfloat(sres[j]);
                        const float silu = float(silu_table[as_type<ushort>(gv)]);
                        shared_h[(size_t)r_idx * {si}u + pair_col] = bfloat(silu * float({up_tg_name}[sg][row_in_sg][j]));
                    }}
                }}
            }}
            if (r_base + {pr}u < {m}u) {{
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}
        return;
    """
    return snippet, si // 8


def _slice_indirect_grid(
    indirect_grid: Optional[mx.array],
    *,
    is_down: bool,
    op_name: str,
) -> Optional[mx.array]:
    if indirect_grid is None:
        return None
    if indirect_grid.dtype != mx.uint32 or indirect_grid.ndim != 1:
        raise ValueError(
            f"{op_name}: indirect_grid must be 1D uint32 (3,) or (6,), "
            f"got {tuple(indirect_grid.shape)} {indirect_grid.dtype}"
        )
    n = int(indirect_grid.shape[0])
    if n == 3:
        return indirect_grid
    if n == 6:
        return indirect_grid[3:6] if is_down else indirect_grid[:3]
    raise ValueError(f"{op_name}: indirect_grid must have length 3 or 6, got {n}")


def grouped_glu_col_tiles(inter: int, *, single_pass_gu: Optional[bool] = None) -> int:
    """Return ``grid.x`` threadgroup count for ``grouped_routed_glu``."""

    ni = int(inter)
    use_sp = _m27.single_pass_gu_enabled() if single_pass_gu is None else bool(single_pass_gu)
    sp = use_sp and (ni % 8 == 0)
    return (ni // 8) if sp else (ni // 4)


def grouped_down_col_tiles(hidden: int) -> int:
    """Return ``grid.x`` threadgroup count for ``grouped_routed_down``."""

    return int(hidden) // 8


def _grouped_routed_glu_sources(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    group_size: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    *,
    single_pass_gu: bool = False,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    use_indirect: bool = False,
) -> tuple[str, str, int, int, bool]:
    """Generate ``(header, source, col_tiles, shared_y, fast)`` for grouped routed GLU.

    When ``single_pass_gu=True`` (default ON for non-NAX M1-M4 Macs, toggleable
    via ``MTPLX_MOE_SINGLE_PASS_GU=0|1``), each of the 4 simdgroups (128 threads/TG,
    well below M1's 704-thread ceiling) evaluates 2 paired ``(gate, up)`` outputs
    ``(gate0, gate1, up0, up1)`` via ``r_qdot_quad`` -- computing row activation
    pre-scaling ``(xv, xsum)`` (or inline ``H_32`` rotation for ``lut4_lm``) **once**
    across both ``gate_proj`` and ``up_proj`` and executing SwiGLU inline with zero
    ``up_tg`` staging and zero routed loop ``threadgroup_barrier``s.
    """

    m, h, ni, tk = int(rows), int(hidden), int(inter), int(top_k)
    b, gs = int(bits), int(group_size)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    is_lut4 = str(routed_mode) == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    if use_indirect and has_shared:
        raise ValueError("grouped_routed_glu: use_indirect=True requires has_shared=False")
    if is_lut4 and b != 4:
        raise ValueError(f"lut4_lm requires bits=4, got {b}")
    group_guard = (
        "if (group_idx >= indirect_grid[1] || group_idx >= num_unique[0]) return;"
        if use_indirect
        else "if (group_idx >= num_unique[0]) return;"
    )
    sp = bool(single_pass_gu) and (ni % 8 == 0)
    chunk = min(m, _CHUNK)
    up_tg_rows = 4 if (has_shared and m >= 2) else chunk
    fast = routed_uses_fast(h, 2 * ni, b)
    vpt = (16 if fast else 8) if b == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = h * b // 8
    gprow = h // gs
    bpt = vpt * b // 8
    scale_div = gs // vpt
    wtype = "uint2" if fast else "uint"
    col_tiles = (ni // 8) if sp else (ni // 4)
    pairs = m * tk
    r_helpers = (
        _stream_lut4_helpers(fast, h32=use_h32, has_signs=use_signs, prefix="r_")
        if is_lut4
        else _stream_qmv_helpers(b, fast, prefix="r_")
    )
    r_sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    sign_decl = "const device int8_t* sg_p = gu_signs + lane * VPT;" if use_signs else ""
    sign_arg = "sg_p + k, " if use_signs else ""
    my_mag_decl = "const ushort my_mag = as_type<ushort>(kLm4Mag[lane & 7u]);" if is_lut4 else ""

    header = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {_m27.stream_load_metal_header(stream_hint)}
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint FUSED_OUT = {2 * ni}u;
    constant constexpr uint TOP_K = {tk}u;
    constant constexpr uint GROUP_SIZE = {gs}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    {r_helpers}
    """
    if has_shared and m == 1:
        s_fast = routed_uses_fast(h, 2 * si, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    p_loads = "\n        ".join(
        f"const uint p{c} = {('pair_indices[base]' if c == 0 else f'(cnt > {c}u) ? pair_indices[base + {c}u] : p0')};"
        for c in range(chunk)
    )
    x_ptrs = "\n        ".join(
        f"const device bfloat* x{c} = value + (size_t)(p{c} / TOP_K) * HIDDEN + lane * VPT;"
        for c in range(chunk)
    )

    shared_branch = ""
    shared_y = 0
    sh_pass = min(m, 8) if (has_shared and m >= 2) else 2
    up_tg_cols = max(2, sh_pass)
    if has_shared:
        s_code, shared_tgs = _shared_glu_tg_snippet(
            m, h, si, sb, sg, f"(group_idx - {pairs}u) * {col_tiles}u + col_tile",
            pass_rows=sh_pass,
        )
        shared_y = (shared_tgs + col_tiles - 1) // col_tiles
        shared_branch = f"""
    if (group_idx >= {pairs}u) {{
        {s_code}
    }}"""

    if sp:
        acc_decls = "\n        ".join(
            f"float g{c}a = 0.0f, g{c}b = 0.0f, u{c}a = 0.0f, u{c}b = 0.0f;"
            for c in range(chunk)
        )
        glu_writes = "\n        ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}WRITE_SP_GLU2(p{c}, g{c}a, g{c}b, u{c}a, u{c}b);"
            for c in range(chunk)
        )
        if is_lut4:
            qdot_calls = "\n            ".join(
                f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_quad(x{c} + k, {sign_arg}lane, my_mag, wg0, sg0, g{c}a, wg1, sg1, g{c}b, wu0, su0, u{c}a, wu1, su1, u{c}b);"
                for c in range(chunk)
            )
            qdot_masked_calls = "\n            ".join(
                f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_quad_masked(x{c} + k, {sign_arg}live, lane, my_mag, wg0, sg0, g{c}a, wg1, sg1, g{c}b, wu0, su0, u{c}a, wu1, su1, u{c}b);"
                for c in range(chunk)
            )
            if fast:
                k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p);
            const float sg1 = float(gs_p[GPROW]);
            const float su0 = float(*us_p);
            const float su1 = float(us_p[GPROW]);
            {qdot_calls}
            gw_p += BLK * {b}u / 8u;
            uw_p += BLK * {b}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
        }}"""
            else:
                k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p);
            const float sg1 = float(gs_p[GPROW]);
            const float su0 = float(*us_p);
            const float su1 = float(us_p[GPROW]);
            {qdot_calls}
            gw_p += BLK * {b}u / 8u;
            uw_p += BLK * {b}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
        }}
        {{
            const bool live = (int(HIDDEN) - k - int(lane * VPT)) > 0;
            const {wtype} wg0 = live ? mtplx_stream_load((const device {wtype}*)gw_p) : 0u;
            const {wtype} wg1 = live ? mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES)) : 0u;
            const {wtype} wu0 = live ? mtplx_stream_load((const device {wtype}*)uw_p) : 0u;
            const {wtype} wu1 = live ? mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES)) : 0u;
            const float sg0 = live ? float(*gs_p) : 0.0f;
            const float sg1 = live ? float(gs_p[GPROW]) : 0.0f;
            const float su0 = live ? float(*us_p) : 0.0f;
            const float su1 = live ? float(us_p[GPROW]) : 0.0f;
            {qdot_masked_calls}
        }}"""
            sp_bias_row_decls = ""
            sp_bias_p_decls = ""
        else:
            qdot_calls = "\n            ".join(
                f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_quad(x{c} + k, wg0, sg0, bg0, g{c}a, wg1, sg1, bg1, g{c}b, wu0, su0, bu0, u{c}a, wu1, su1, bu1, u{c}b);"
                for c in range(chunk)
            )
            qdot_safe_calls = "\n            ".join(
                f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_quad_safe(x{c} + k, remaining, wg0, sg0, bg0, g{c}a, wg1, sg1, bg1, g{c}b, wu0, su0, bu0, u{c}a, wu1, su1, bu1, u{c}b);"
                for c in range(chunk)
            )
            if fast:
                k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p), bg0 = float(*gb_p);
            const float sg1 = float(gs_p[GPROW]), bg1 = float(gb_p[GPROW]);
            const float su0 = float(*us_p), bu0 = float(*ub_p);
            const float su1 = float(us_p[GPROW]), bu1 = float(ub_p[GPROW]);
            {qdot_calls}
            gw_p += BLK * {b}u / 8u;
            uw_p += BLK * {b}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
            ub_p += BLK / GROUP_SIZE;
        }}"""
            else:
                k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p), bg0 = float(*gb_p);
            const float sg1 = float(gs_p[GPROW]), bg1 = float(gb_p[GPROW]);
            const float su0 = float(*us_p), bu0 = float(*ub_p);
            const float su1 = float(us_p[GPROW]), bu1 = float(ub_p[GPROW]);
            {qdot_calls}
            gw_p += BLK * {b}u / 8u;
            uw_p += BLK * {b}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
            ub_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            const float sg0 = float(*gs_p), bg0 = float(*gb_p);
            const float sg1 = float(gs_p[GPROW]), bg1 = float(gb_p[GPROW]);
            const float su0 = float(*us_p), bu0 = float(*ub_p);
            const float su1 = float(us_p[GPROW]), bu1 = float(ub_p[GPROW]);
            {qdot_safe_calls}
        }}"""
            sp_bias_row_decls = f"""const device bfloat* gb_row0 = biases + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
    const device bfloat* ub_row0 = biases + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;"""
            sp_bias_p_decls = """const device bfloat* gb_p = gb_row0;
        const device bfloat* ub_p = ub_row0;"""
        shared_preamble = (
            f"""const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    threadgroup bfloat up_tg[2][{up_tg_rows}][{up_tg_cols}];
    {shared_branch}"""
            if has_shared
            else ""
        )
        source = f"""
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint group_idx = threadgroup_position_in_grid.y;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    {shared_preamble}

    {group_guard}
    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    // Single-pass gate+up: each simdgroup owns 2 (gate, up) pairs sharing (xv, xsum),
    // zero up_tg staging, zero threadgroup_barrier inside the routed loop.
    const uint col0 = col_tile * 8u + sg_full * 2u;
    const uint expert = unique_experts[group_idx];
    {my_mag_decl}
    {sign_decl}

    const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
    const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
    const device uchar* gw_row0 = (const device uchar*)weights + exp_w + (size_t)col0 * WBYTES + lane * BPT;
    const device uchar* uw_row0 = (const device uchar*)weights + exp_w + (size_t)(INTER + col0) * WBYTES + lane * BPT;
    const device {r_sc_t}* gs_row0 = scales + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
    const device {r_sc_t}* us_row0 = scales + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;
    {sp_bias_row_decls}

    for (uint base = start; base < end; base += {chunk}u) {{
        const uint cnt = min({chunk}u, end - base);
        (void)cnt;
        {p_loads}
        {x_ptrs}

        const device uchar* gw_p = gw_row0;
        const device uchar* uw_p = uw_row0;
        const device {r_sc_t}* gs_p = gs_row0;
        const device {r_sc_t}* us_p = us_row0;
        {sp_bias_p_decls}

        {acc_decls}
        {k_loop}

        #define WRITE_SP_GLU2(pvar, ga_v, gb_v, ua_v, ub_v) {{ \\
            const float ga = simd_sum(ga_v), gb = simd_sum(gb_v); \\
            const float ua = simd_sum(ua_v), ub = simd_sum(ub_v); \\
            if (lane == 0u) {{ \\
                const size_t dst = (size_t)(pvar) * INTER + col0; \\
                routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(bfloat(ua))); \\
                routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(bfloat(ub))); \\
            }} \\
        }}
        {glu_writes}
        #undef WRITE_SP_GLU2
    }}
    """
        return header, source, col_tiles, shared_y, fast

    acc_decls = "\n        ".join(
        f"float r{c}a = 0.0f, r{c}b = 0.0f;" for c in range(chunk)
    )
    up_writes = "\n            ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}{{ float ua = simd_sum(r{c}a), ub = simd_sum(r{c}b); if (lane == 0u) {{ up_tg[sg][{c}][0] = bfloat(ua); up_tg[sg][{c}][1] = bfloat(ub); }} }}"
        for c in range(chunk)
    )
    glu_writes = "\n            ".join(
        f"{'' if c == 0 else f'if (cnt > {c}u) '}WRITE_GLU2({c}, p{c}, r{c}a, r{c}b);"
        for c in range(chunk)
    )

    if is_lut4:
        qdot_calls = "\n            ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_pair(x{c} + k, {sign_arg}lane, my_mag, wa, sca, r{c}a, wb, scb, r{c}b);"
            for c in range(chunk)
        )
        qdot_masked_calls = "\n            ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_pair_masked(x{c} + k, {sign_arg}live, lane, my_mag, wa, sca, r{c}a, wb, scb, r{c}b);"
            for c in range(chunk)
        )
        if fast:
            k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p);
            const float scb = float(s_p[GPROW]);
            {qdot_calls}
            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
        }}"""
        else:
            k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p);
            const float scb = float(s_p[GPROW]);
            {qdot_calls}
            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
        }}
        {{
            const bool live = (int(HIDDEN) - k - int(lane * VPT)) > 0;
            const {wtype} wa = live ? mtplx_stream_load((const device {wtype}*)w_p) : 0u;
            const {wtype} wb = live ? mtplx_stream_load((const device {wtype}*)(w_p + WBYTES)) : 0u;
            const float sca = live ? float(*s_p) : 0.0f;
            const float scb = live ? float(s_p[GPROW]) : 0.0f;
            {qdot_masked_calls}
        }}"""
        bias_row_decl = ""
        bias_p_decl = ""
    else:
        qdot_calls = "\n            ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_pair(x{c} + k, wa, sca, bia, r{c}a, wb, scb, bib, r{c}b);"
            for c in range(chunk)
        )
        qdot_safe_calls = "\n            ".join(
            f"{'' if c == 0 else f'if (cnt > {c}u) '}r_qdot_pair_safe(x{c} + k, remaining, wa, sca, bia, r{c}a, wb, scb, bib, r{c}b);"
            for c in range(chunk)
        )
        if fast:
            k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            {qdot_calls}
            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}"""
        else:
            k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            {qdot_calls}
            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            {qdot_safe_calls}
        }}"""
        bias_row_decl = f"const device bfloat* b_row0 = biases + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;"
        bias_p_decl = "const device bfloat* b_p = b_row0;"

    source = f"""
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint group_idx = threadgroup_position_in_grid.y;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    const uint lane = thread_index_in_simdgroup;
    threadgroup bfloat up_tg[2][{up_tg_rows}][{up_tg_cols}];
    {shared_branch}

    {group_guard}
    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    const uint col0 = col_tile * 4u + sg * 2u;
    const uint row_off = (is_up ? INTER : 0u) + col0;
    const uint expert = unique_experts[group_idx];
    {my_mag_decl}
    {sign_decl}

    const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
    const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
    const device uchar* w_row0 = (const device uchar*)weights + exp_w + (size_t)row_off * WBYTES + lane * BPT;
    const device {r_sc_t}* s_row0 = scales + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;
    {bias_row_decl}

    for (uint base = start; base < end; base += {chunk}u) {{
        const uint cnt = min({chunk}u, end - base);
        (void)cnt;
        {p_loads}
        {x_ptrs}

        const device uchar* w_p = w_row0;
        const device {r_sc_t}* s_p = s_row0;
        {bias_p_decl}

        {acc_decls}
        {k_loop}

        if (is_up) {{
            {up_writes}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!is_up) {{
            #define WRITE_GLU2(idx, pvar, ra, rb) {{ \\
                float ga = simd_sum(ra), gb = simd_sum(rb); \\
                if (lane == 0u) {{ \\
                    const size_t dst = (size_t)(pvar) * INTER + col0; \\
                    routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(up_tg[sg][idx][0])); \\
                    routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(up_tg[sg][idx][1])); \\
                }} \\
            }}
            {glu_writes}
            #undef WRITE_GLU2
        }}
        if (base + {chunk}u < end) {{
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}
    }}
    """
    return header, source, col_tiles, shared_y, fast


def grouped_routed_glu_standalone_metal(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    group_size: int,
    *,
    has_shared: bool = False,
    shared_inter: int = 512,
    shared_bits: int = 8,
    shared_group: int = 64,
    single_pass_gu: bool = True,
    stream_hint: bool = True,
    dtype: Any = mx.bfloat16,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
    use_indirect: bool = False,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for offline compiler verification."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    is_lut4 = str(routed_mode) == "lut4_lm"
    eff_sd = dtype if scale_dtype is None else check_stream_dtype(scale_dtype, "moe_grouped_verify scale")
    use_signs = bool(is_lut4 and routed_h32 and has_signs)
    hdr, body, _, _, _ = _grouped_routed_glu_sources(
        rows, hidden, inter, top_k, bits, group_size,
        has_shared, shared_inter, shared_bits, shared_group,
        single_pass_gu=single_pass_gu, stream_hint=stream_hint,
        routed_mode=routed_mode, routed_h32=routed_h32, has_signs=use_signs,
        use_indirect=use_indirect,
    )
    sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    params = [
        "    const device bfloat* value [[buffer(0)]]",
        "    const device uint* weights [[buffer(1)]]",
        f"    const device {sc_t}* scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device bfloat* biases [[buffer({slot})]]")
        slot += 1
    params.extend(
        [
            f"    const device uint* unique_experts [[buffer({slot})]]",
            f"    const device uint* pair_offsets [[buffer({slot + 1})]]",
            f"    const device uint* pair_indices [[buffer({slot + 2})]]",
            f"    const constant uint* num_unique [[buffer({slot + 3})]]",
            f"    const device bfloat* silu_table [[buffer({slot + 4})]]",
        ]
    )
    slot += 5
    if use_signs:
        params.append(f"    const device int8_t* gu_signs [[buffer({slot})]]")
        slot += 1
    if has_shared:
        params.extend(
            [
                f"    const device uint* shared_gu_w [[buffer({slot})]]",
                f"    const device bfloat* shared_gu_s [[buffer({slot + 1})]]",
                f"    const device bfloat* shared_gu_b [[buffer({slot + 2})]]",
            ]
        )
        slot += 3
    if use_indirect:
        params.append(f"    const constant uint* indirect_grid [[buffer({slot})]]")
        slot += 1
    params.append(f"    device bfloat* routed_h [[buffer({slot})]]")
    slot += 1
    if has_shared:
        params.append(f"    device bfloat* shared_h [[buffer({slot})]]")
    params.extend(
        [
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
    )
    full = (
        f"{hdr}\n"
        "[[kernel, max_total_threads_per_threadgroup(128)]]\n"
        "void mtplx_moe_grouped_glu_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return _specialize_with_rscale(full, dtype, eff_sd if is_lut4 else None)


@lru_cache(maxsize=128)
def _grouped_routed_glu_kernel(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    bits: int,
    group_size: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    dtype: Any,
    single_pass_gu: bool = False,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
    use_indirect: bool = False,
):
    """Coalesced routed gate/up + SwiGLU, optionally with appended shared expert TGs on a 2D grid."""

    m, h, ni, tk = int(rows), int(hidden), int(inter), int(top_k)
    b, gs = int(bits), int(group_size)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    eff_sd = dtype if scale_dtype is None else scale_dtype
    sp = bool(single_pass_gu) and (ni % 8 == 0)
    sh = bool(stream_hint)
    ig = bool(use_indirect)
    pairs = m * tk
    header, source, col_tiles, shared_y, fast = _grouped_routed_glu_sources(
        m, h, ni, tk, b, gs, has_shared, si, sb, sg,
        single_pass_gu=sp, stream_hint=sh,
        routed_mode=rm, routed_h32=use_h32, has_signs=use_signs,
        use_indirect=ig,
    )
    tag = "fast" if fast else "plain"
    input_names = ["value", "weights", "scales"]
    if not is_lut4:
        input_names.append("biases")
    input_names.extend([
        "unique_experts", "pair_offsets", "pair_indices", "num_unique",
        "silu_table",
    ])
    if use_signs:
        input_names.append("gu_signs")
    output_names = ["routed_h"]
    sh_tag = ""
    if has_shared:
        input_names.extend(["shared_gu_w", "shared_gu_s", "shared_gu_b"])
        output_names.append("shared_h")
        sh_tag = f"_sh_si{si}_sb{sb}g{sg}"
    ig_tag = ""
    if ig:
        grid_slot = len(input_names)
        input_names.append("indirect_grid")
        ig_tag = "_ig"
    mode_tag = f"_lm4{'_h32' if use_h32 else ''}{'_sg' if use_signs else ''}{_scale_tag(eff_sd, dtype)}" if is_lut4 else ""
    sp_tag = "_sp" if sp else ""
    st_tag = "_st" if sh else ""
    name = f"mtplx_moe_grouped_glu_{tag}_m{m}_h{h}_i{ni}_k{tk}_b{b}g{gs}{mode_tag}{sh_tag}{sp_tag}{st_tag}{ig_tag}" + kernel_suffix(dtype)
    rotated = use_signs and fast and rotated_rows.serves(m)
    if ig:
        _engine_builder.register_indirect_grid(name + "_rotated" * rotated, grid_slot, (128, 1, 1))
    kernel = (rotated_rows.kernel if rotated else mx.fast.metal_kernel)(
        name=name,
        input_names=input_names,
        output_names=output_names,
        header=_specialize_with_rscale(header, dtype, eff_sd if is_lut4 else None),
        source=_specialize_with_rscale(source, dtype, eff_sd if is_lut4 else None),
        ensure_row_contiguous=True,
    )
    return kernel, (col_tiles * 128, pairs + shared_y, 1)


def grouped_routed_glu(
    value: mx.array,
    weights: mx.array,
    scales: mx.array,
    biases: Optional[mx.array],
    groups: ExpertGroups,
    *,
    top_k: int,
    bits: int = 4,
    group_size: int = 32,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    signs: Optional[mx.array] = None,
    silu_tbl: Optional[mx.array] = None,
    use_one_expert_view: bool = True,
    single_pass_gu: Optional[bool] = None,
    stream_hint: Optional[bool] = None,
    indirect_grid: Optional[mx.array] = None,
) -> mx.array:
    """Coalesced paired routed gate/up + exact SwiGLU, returning ``[M, K, I]``."""

    rows = int(value.shape[0])
    hidden = int(value.shape[1])
    inter = int(weights.shape[1]) // 2
    tk = int(top_k)
    dtype = value.dtype
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    if is_lut4 and biases is not None:
        raise ValueError("lut4_lm grouped_routed_glu requires biases=None")
    if not is_lut4 and biases is None:
        raise ValueError("affine grouped_routed_glu requires non-None biases")
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and signs is not None)
    tbl = silu_table(dtype, compiled=True) if silu_tbl is None else silu_tbl
    w_in, s_in, b_in = _maybe_view1(weights, scales, biases, use_one_expert_view=use_one_expert_view)
    use_sp = _m27.single_pass_gu_enabled() if single_pass_gu is None else bool(single_pass_gu)
    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)
    ig_view = _slice_indirect_grid(indirect_grid, is_down=False, op_name="grouped_routed_glu")
    use_ig = ig_view is not None
    kernel, grid = _grouped_routed_glu_kernel(
        rows, hidden, inter, tk, int(bits), int(group_size), False, 0, 8, 64, dtype,
        use_sp, use_st, rm, use_h32, use_signs, scales.dtype if is_lut4 else None,
        use_ig,
    )
    inputs: list[mx.array] = [value, w_in, s_in]
    if not is_lut4:
        assert b_in is not None
        inputs.append(b_in)
    inputs.extend([
        groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique,
        tbl,
    ])
    if use_signs:
        assert signs is not None
        inputs.append(signs)
    call_kwargs: dict[str, Any] = {}
    if use_ig:
        assert ig_view is not None
        inputs.append(ig_view)
        call_kwargs["template"] = [("IG", 1)]
    (routed_h,) = kernel(
        inputs=inputs,
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, tk, inter)],
        output_dtypes=[dtype],
        **call_kwargs,
    )
    return routed_h


def grouped_routed_glu_shared(
    value: mx.array,
    routed_gu: tuple[mx.array, mx.array, Optional[mx.array]],
    groups: ExpertGroups,
    shared_gu: Optional[tuple[mx.array, mx.array, mx.array]],
    *,
    top_k: int,
    routed_bits: int = 4,
    routed_group: int = 32,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    routed_signs: Optional[mx.array] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    silu_tbl: Optional[mx.array] = None,
    use_one_expert_view: bool = True,
    single_pass_gu: Optional[bool] = None,
    stream_hint: Optional[bool] = None,
) -> tuple[mx.array, Optional[mx.array]]:
    """Coalesced routed gate/up + SwiGLU with appended shared-expert TGs in 1 launch."""

    rows = int(value.shape[0])
    hidden = int(value.shape[1])
    w, s, b = routed_gu
    inter = int(w.shape[1]) // 2
    tk = int(top_k)
    dtype = value.dtype
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    if is_lut4 and b is not None:
        raise ValueError("lut4_lm grouped_routed_glu_shared requires biases=None")
    if not is_lut4 and b is None:
        raise ValueError("affine grouped_routed_glu_shared requires non-None biases")
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and routed_signs is not None)
    tbl = silu_table(dtype, compiled=True) if silu_tbl is None else silu_tbl
    w_in, s_in, b_in = _maybe_view1(w, s, b, use_one_expert_view=use_one_expert_view)
    use_sp = _m27.single_pass_gu_enabled() if single_pass_gu is None else bool(single_pass_gu)
    use_st = _m27.stream_weight_hint_enabled() if stream_hint is None else bool(stream_hint)

    if shared_gu is None:
        rh = grouped_routed_glu(
            value, w_in, s_in, b_in, groups,
            top_k=tk, bits=routed_bits, group_size=routed_group,
            routed_mode=rm, routed_h32=use_h32, signs=routed_signs,
            silu_tbl=tbl,
            use_one_expert_view=False,
            single_pass_gu=use_sp,
            stream_hint=use_st,
        )
        return rh, None

    si = int(shared_gu[0].shape[0]) // 2
    kernel, grid = _grouped_routed_glu_kernel(
        rows, hidden, inter, tk, int(routed_bits), int(routed_group),
        True, si, int(shared_bits), int(shared_group), dtype,
        use_sp, use_st, rm, use_h32, use_signs, s.dtype if is_lut4 else None,
    )
    inputs: list[mx.array] = [value, w_in, s_in]
    if not is_lut4:
        assert b_in is not None
        inputs.append(b_in)
    inputs.extend([
        groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique,
        tbl,
    ])
    if use_signs:
        assert routed_signs is not None
        inputs.append(routed_signs)
    inputs.extend(shared_gu)
    routed_h, shared_h = kernel(
        inputs=inputs,
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, tk, inter), (rows, si)],
        output_dtypes=[dtype, dtype],
    )
    return routed_h, shared_h


# ---------------------------------------------------------------------------
# Kernel 3-Folded (M <= 3): Per-Row Softmax + Top-K + Routed GLU + Shared GLU
# ---------------------------------------------------------------------------


def _folded_route_glu_shared_sources(
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    routed_bits: int,
    routed_group: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    *,
    single_pass_gu: bool = False,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
) -> tuple[str, str, int, int, int, bool]:
    m, h, ni, e, tk = int(rows), int(hidden), int(inter), int(num_experts), int(top_k)
    rb, rg = int(routed_bits), int(routed_group)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    is_lut4 = str(routed_mode) == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    if is_lut4 and rb != 4:
        raise ValueError(f"lut4_lm requires bits=4, got {rb}")
    sp = bool(single_pass_gu) and (ni % 8 == 0)
    sh = bool(stream_hint)
    assert can_fold_route(m, e)
    splits = 2 if (tk >= 4 and tk % 2 == 0) else 1
    slots_per_tg = tk // splits
    col_tiles = (ni // 8) if sp else (ni // 4)
    routed_y = m * splits
    row_threads = e // 4
    row_warps = row_threads // 32
    up_tg_rows = 4 if (has_shared and m >= 2) else 1

    fast = routed_uses_fast(h, 2 * ni, rb)
    vpt = (16 if fast else 8) if rb == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = h * rb // 8
    gprow = h // rg
    bpt = vpt * rb // 8
    scale_div = rg // vpt
    wtype = "uint2" if fast else "uint"
    r_helpers = (
        _stream_lut4_helpers(fast, h32=use_h32, has_signs=use_signs, prefix="r_")
        if is_lut4
        else _stream_qmv_helpers(rb, fast, prefix="r_")
    )
    r_sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    sign_decl = "const device int8_t* sg_p = gu_signs + lane * VPT;" if use_signs else ""
    sign_arg = "sg_p + k, " if use_signs else ""
    my_mag_decl = "const ushort my_mag = as_type<ushort>(kLm4Mag[lane & 7u]);" if is_lut4 else ""

    header = f"""
    {_ROUTE_TAIL_HEADER}
    {_m27.stream_load_metal_header(sh)}
    constant constexpr uint ROWS = {m}u;
    constant constexpr uint EXPERTS = {e}u;
    constant constexpr uint ROW_WARPS = {row_warps}u;
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint FUSED_OUT = {2 * ni}u;
    constant constexpr uint TOP_K = {tk}u;
    constant constexpr uint SPLITS = {splits}u;
    constant constexpr uint SLOTS_PER_TG = {slots_per_tg}u;
    constant constexpr uint GROUP_SIZE = {rg}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    {r_helpers}
    """
    if has_shared and m == 1:
        s_fast = routed_uses_fast(h, 2 * si, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    shared_branch = ""
    shared_y = 0
    if has_shared:
        s_code, shared_tgs = _shared_glu_tg_snippet(
            m, h, si, sb, sg, f"(y_id - {routed_y}u) * {col_tiles}u + col_tile"
        )
        shared_y = (shared_tgs + col_tiles - 1) // col_tiles
        shared_branch = f"""
    if (y_id >= {routed_y}u) {{
        {s_code}
    }}"""

    renorm_code = """
        bfloat total = bfloat(0.0f);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) total = kept[j] + total;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) {
            expert_ids[row * TOP_K + j] = winners[j];
            route_scores[row * TOP_K + j] = kept[j] / total;
        }
    """ if norm_topk else """
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < TOP_K; ++j) {
            expert_ids[row * TOP_K + j] = winners[j];
            route_scores[row * TOP_K + j] = kept[j];
        }
    """

    shared_factor_write = (
        "shared_factor[row] = gate_table[as_type<ushort>(shared_logits[row])];"
        if has_shared
        else ""
    )

    if sp:
        if is_lut4:
            if fast:
                sp_k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, {sign_arg}lane, my_mag, wg0, float(*gs_p), ga, wg1, float(gs_p[GPROW]), gb, wu0, float(*us_p), ua, wu1, float(us_p[GPROW]), ub);
            gw_p += BLK * {rb}u / 8u; uw_p += BLK * {rb}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
        }}"""
            else:
                sp_k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, {sign_arg}lane, my_mag, wg0, float(*gs_p), ga, wg1, float(gs_p[GPROW]), gb, wu0, float(*us_p), ua, wu1, float(us_p[GPROW]), ub);
            gw_p += BLK * {rb}u / 8u; uw_p += BLK * {rb}u / 8u;
            gs_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE;
        }}
        {{
            const bool live = (int(HIDDEN) - k - int(lane * VPT)) > 0;
            const {wtype} wg0 = live ? mtplx_stream_load((const device {wtype}*)gw_p) : 0u;
            const {wtype} wg1 = live ? mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES)) : 0u;
            const {wtype} wu0 = live ? mtplx_stream_load((const device {wtype}*)uw_p) : 0u;
            const {wtype} wu1 = live ? mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES)) : 0u;
            r_qdot_quad_masked(x_p + k, {sign_arg}live, lane, my_mag, wg0, live ? float(*gs_p) : 0.0f, ga, wg1, live ? float(gs_p[GPROW]) : 0.0f, gb, wu0, live ? float(*us_p) : 0.0f, ua, wu1, live ? float(us_p[GPROW]) : 0.0f, ub);
        }}"""
            sp_b_decls = ""
        else:
            if fast:
                sp_k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, wg0, float(*gs_p), float(*gb_p), ga, wg1, float(gs_p[GPROW]), float(gb_p[GPROW]), gb, wu0, float(*us_p), float(*ub_p), ua, wu1, float(us_p[GPROW]), float(ub_p[GPROW]), ub);
            gw_p += BLK * {rb}u / 8u; uw_p += BLK * {rb}u / 8u;
            gs_p += BLK / GROUP_SIZE; gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE; ub_p += BLK / GROUP_SIZE;
        }}"""
            else:
                sp_k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad(x_p + k, wg0, float(*gs_p), float(*gb_p), ga, wg1, float(gs_p[GPROW]), float(gb_p[GPROW]), gb, wu0, float(*us_p), float(*ub_p), ua, wu1, float(us_p[GPROW]), float(ub_p[GPROW]), ub);
            gw_p += BLK * {rb}u / 8u; uw_p += BLK * {rb}u / 8u;
            gs_p += BLK / GROUP_SIZE; gb_p += BLK / GROUP_SIZE;
            us_p += BLK / GROUP_SIZE; ub_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wg0 = mtplx_stream_load((const device {wtype}*)gw_p);
            const {wtype} wg1 = mtplx_stream_load((const device {wtype}*)(gw_p + WBYTES));
            const {wtype} wu0 = mtplx_stream_load((const device {wtype}*)uw_p);
            const {wtype} wu1 = mtplx_stream_load((const device {wtype}*)(uw_p + WBYTES));
            r_qdot_quad_safe(x_p + k, remaining, wg0, float(*gs_p), float(*gb_p), ga, wg1, float(gs_p[GPROW]), float(gb_p[GPROW]), gb, wu0, float(*us_p), float(*ub_p), ua, wu1, float(us_p[GPROW]), float(ub_p[GPROW]), ub);
        }}"""
            sp_b_decls = f"""const device bfloat* gb_p = biases + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
        const device bfloat* ub_p = biases + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;"""
        routed_slot_loop = f"""
    const uint col0 = col_tile * 8u + sg_full * 2u;
    const device bfloat* x_p = value + (size_t)row * HIDDEN + lane * VPT;
    {my_mag_decl}
    {sign_decl}
    const uint slot_begin = split * SLOTS_PER_TG;
    for (uint s = 0u; s < SLOTS_PER_TG; ++s) {{
        const uint slot = slot_begin + s;
        const uint expert = winners[slot];
        const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
        const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
        const device uchar* gw_p = (const device uchar*)weights + exp_w + (size_t)col0 * WBYTES + lane * BPT;
        const device uchar* uw_p = (const device uchar*)weights + exp_w + (size_t)(INTER + col0) * WBYTES + lane * BPT;
        const device {r_sc_t}* gs_p = scales + exp_m + (size_t)col0 * GPROW + lane / {scale_div}u;
        const device {r_sc_t}* us_p = scales + exp_m + (size_t)(INTER + col0) * GPROW + lane / {scale_div}u;
        {sp_b_decls}
        float ga = 0.0f, gb = 0.0f, ua = 0.0f, ub = 0.0f;
        {sp_k_loop}
        ga = simd_sum(ga); gb = simd_sum(gb); ua = simd_sum(ua); ub = simd_sum(ub);
        if (lane == 0u) {{
            const size_t dst = (size_t)(row * TOP_K + slot) * INTER + col0;
            routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(bfloat(ua)));
            routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(bfloat(ub)));
        }}
    }}"""
    else:
        if is_lut4:
            if fast:
                k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair(x_p + k, {sign_arg}lane, my_mag, wa, float(*s_p), ra, wb, float(s_p[GPROW]), rb);
            w_p += BLK * {rb}u / 8u;
            s_p += BLK / GROUP_SIZE;
        }}"""
            else:
                k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair(x_p + k, {sign_arg}lane, my_mag, wa, float(*s_p), ra, wb, float(s_p[GPROW]), rb);
            w_p += BLK * {rb}u / 8u;
            s_p += BLK / GROUP_SIZE;
        }}
        {{
            const bool live = (int(HIDDEN) - k - int(lane * VPT)) > 0;
            const {wtype} wa = live ? mtplx_stream_load((const device {wtype}*)w_p) : 0u;
            const {wtype} wb = live ? mtplx_stream_load((const device {wtype}*)(w_p + WBYTES)) : 0u;
            r_qdot_pair_masked(x_p + k, {sign_arg}live, lane, my_mag, wa, live ? float(*s_p) : 0.0f, ra, wb, live ? float(s_p[GPROW]) : 0.0f, rb);
        }}"""
            pair_b_decl = ""
        else:
            if fast:
                k_loop = f"""
        for (uint k = 0u; k < HIDDEN; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[GPROW]), float(b_p[GPROW]), rb);
            w_p += BLK * {rb}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}"""
            else:
                k_loop = f"""
        int k = 0;
        for (; k < int(HIDDEN) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair(x_p + k, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[GPROW]), float(b_p[GPROW]), rb);
            w_p += BLK * {rb}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(HIDDEN) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            r_qdot_pair_safe(x_p + k, remaining, wa, float(*s_p), float(*b_p), ra, wb, float(s_p[GPROW]), float(b_p[GPROW]), rb);
        }}"""
            pair_b_decl = f"const device bfloat* b_p = biases + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;"
        routed_slot_loop = f"""
    const uint col0 = col_tile * 4u + sg * 2u;
    const uint row_off = (is_up ? INTER : 0u) + col0;
    const device bfloat* x_p = value + (size_t)row * HIDDEN + lane * VPT;
    {my_mag_decl}
    {sign_decl}

    const uint slot_begin = split * SLOTS_PER_TG;
    for (uint s = 0u; s < SLOTS_PER_TG; ++s) {{
        const uint slot = slot_begin + s;
        const uint expert = winners[slot];
        const size_t exp_w = (size_t)expert * FUSED_OUT * WBYTES;
        const size_t exp_m = (size_t)expert * FUSED_OUT * GPROW;
        const device uchar* w_p = (const device uchar*)weights + exp_w + (size_t)row_off * WBYTES + lane * BPT;
        const device {r_sc_t}* s_p = scales + exp_m + (size_t)row_off * GPROW + lane / {scale_div}u;
        {pair_b_decl}
        float ra = 0.0f, rb = 0.0f;
        {k_loop}
        if (is_up) {{
            float ua = simd_sum(ra), ub = simd_sum(rb);
            if (lane == 0u) {{ up_tg[sg][0][0] = bfloat(ua); up_tg[sg][0][1] = bfloat(ub); }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_up) {{
            float ga = simd_sum(ra), gb = simd_sum(rb);
            if (lane == 0u) {{
                const size_t dst = (size_t)(row * TOP_K + slot) * INTER + col0;
                routed_h[dst]      = bfloat(float(silu_table[as_type<ushort>(bfloat(ga))]) * float(up_tg[sg][0][0]));
                routed_h[dst + 1u] = bfloat(float(silu_table[as_type<ushort>(bfloat(gb))]) * float(up_tg[sg][0][1]));
            }}
        }}
        if (s + 1u < SLOTS_PER_TG) threadgroup_barrier(mem_flags::mem_threadgroup);
    }}"""

    source = f"""
    const uint col_tile = threadgroup_position_in_grid.x;
    const uint y_id = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg_full = simdgroup_index_in_threadgroup;
    const bool is_up = sg_full >= 2u;
    const uint sg = sg_full & 1u;
    const uint lane = thread_index_in_simdgroup;
    threadgroup bfloat up_tg[2][{up_tg_rows}][2];
    {shared_branch}

    const uint row = y_id / SPLITS;
    const uint split = y_id % SPLITS;

    // Per-row exact softmax + stable top-K (zero CSR, 15-30x less routing ALU)
    threadgroup float local_max[32];
    threadgroup float local_norm[32];
    threadgroup uint row_partial[ROW_WARPS];
    threadgroup uint winners[TOP_K];
    threadgroup bfloat kept[TOP_K];

    const bool rt_active = sg_full < ROW_WARPS;
    float ld[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
    if (rt_active) {{
        const device bfloat* in = logits + (size_t)row * EXPERTS + tid * 4u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) ld[i] = float(in[i]);
    }}
    if (sg_full == 0u) {{
        local_max[lane] = -metal::numeric_limits<float>::infinity();
        local_norm[lane] = 0.0f;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rt_active) {{
        float maxval = -metal::numeric_limits<float>::max();
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) maxval = (maxval < ld[i]) ? ld[i] : maxval;
        maxval = simd_max(maxval);
        if (lane == 0u) local_max[sg_full] = maxval;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_full == 0u) {{
        float maxval = simd_max(local_max[lane]);
        if (lane == 0u) local_max[0] = maxval;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (rt_active) {{
        const float maxval = local_max[0];
        float normalizer = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {{
            const float ev = fast::exp(ld[i] - maxval);
            ld[i] = ev;
            normalizer += ev;
        }}
        normalizer = simd_sum(normalizer);
        if (lane == 0u) local_norm[sg_full] = normalizer;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_full == 0u) {{
        float normalizer = simd_sum(local_norm[lane]);
        if (lane == 0u) local_norm[0] = normalizer;
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint candidates[4] = {{0u, 0u, 0u, 0u}};
    if (rt_active) {{
        const float inv_norm = 1.0f / local_norm[0];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {{
            const bfloat g = bfloat(ld[i] * inv_norm);
            candidates[i] = route_sort_key(g, tid * 4u + i);
        }}
    }}
    for (uint s = 0u; s < TOP_K; ++s) {{
        if (rt_active) {{
            uint best = max(max(candidates[0], candidates[1]), max(candidates[2], candidates[3]));
            best = simd_max(best);
            if (lane == 0u) row_partial[sg_full] = best;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rt_active) {{
            uint winner = row_partial[0];
            for (uint w = 1u; w < ROW_WARPS; ++w) winner = max(winner, row_partial[w]);
            if (tid == 0u) {{
                const uint slot = TOP_K - 1u - s;
                winners[slot] = winner & 0xFFFFu;
                kept[slot] = decode_sort_key(winner);
            }}
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {{
                if (candidates[i] == winner) candidates[i] = 0u;
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (col_tile == 0u && split == 0u && tid == 0u) {{
        {renorm_code}
        {shared_factor_write}
    }}

    {routed_slot_loop}
    """
    return header, source, col_tiles, routed_y, shared_y, fast


def folded_route_glu_shared_standalone_metal(
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    routed_bits: int,
    routed_group: int,
    *,
    norm_topk: bool = True,
    has_shared: bool = True,
    shared_inter: int = 512,
    shared_bits: int = 8,
    shared_group: int = 64,
    single_pass_gu: bool = True,
    stream_hint: bool = False,
    dtype: Any = mx.bfloat16,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``folded_route_glu_shared``."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    is_lut4 = str(routed_mode) == "lut4_lm"
    eff_sd = dtype if scale_dtype is None else check_stream_dtype(scale_dtype, "moe_grouped_verify scale")
    use_signs = bool(is_lut4 and routed_h32 and has_signs)
    hdr, body, _, _, _, _ = _folded_route_glu_shared_sources(
        rows, hidden, inter, num_experts, top_k, norm_topk,
        routed_bits, routed_group, has_shared, shared_inter, shared_bits, shared_group,
        single_pass_gu=single_pass_gu, stream_hint=stream_hint,
        routed_mode=routed_mode, routed_h32=routed_h32, has_signs=use_signs,
    )
    sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    params = [
        "    const device bfloat* value [[buffer(0)]]",
        "    const device bfloat* logits [[buffer(1)]]",
        "    const device uint* weights [[buffer(2)]]",
        f"    const device {sc_t}* scales [[buffer(3)]]",
    ]
    slot = 4
    if not is_lut4:
        params.append(f"    const device bfloat* biases [[buffer({slot})]]")
        slot += 1
    params.append(f"    const device bfloat* silu_table [[buffer({slot})]]")
    slot += 1
    if use_signs:
        params.append(f"    const device int8_t* gu_signs [[buffer({slot})]]")
        slot += 1
    if has_shared:
        params.extend([
            f"    const device bfloat* shared_logits [[buffer({slot})]]",
            f"    const device uint* shared_gu_w [[buffer({slot + 1})]]",
            f"    const device bfloat* shared_gu_s [[buffer({slot + 2})]]",
            f"    const device bfloat* shared_gu_b [[buffer({slot + 3})]]",
            f"    const device bfloat* gate_table [[buffer({slot + 4})]]",
        ])
        slot += 5
    params.extend([
        f"    device bfloat* routed_h [[buffer({slot})]]",
        f"    device uint* expert_ids [[buffer({slot + 1})]]",
        f"    device bfloat* route_scores [[buffer({slot + 2})]]",
    ])
    slot += 3
    if has_shared:
        params.extend([
            f"    device bfloat* shared_h [[buffer({slot})]]",
            f"    device bfloat* shared_factor [[buffer({slot + 1})]]",
        ])
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    full = (
        f"{hdr}\n"
        "[[kernel, max_total_threads_per_threadgroup(128)]]\n"
        "void mtplx_moe_folded_rglu_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return _specialize_with_rscale(full, dtype, eff_sd if is_lut4 else None)


@lru_cache(maxsize=128)
def _folded_route_glu_shared_kernel(
    rows: int,
    hidden: int,
    inter: int,
    num_experts: int,
    top_k: int,
    norm_topk: bool,
    routed_bits: int,
    routed_group: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    dtype: Any,
    single_pass_gu: bool = False,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
):
    """Single launch for narrow widths ``M <= 3``: per-row inline ``softmax + top-k``
    (zero CSR overhead) + split routed GLU + appended lightweight shared GLU."""

    m, h, ni, e, tk = int(rows), int(hidden), int(inter), int(num_experts), int(top_k)
    rb, rg = int(routed_bits), int(routed_group)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    eff_sd = dtype if scale_dtype is None else scale_dtype
    sp = bool(single_pass_gu) and (ni % 8 == 0)
    sh = bool(stream_hint)
    header, source, col_tiles, routed_y, shared_y, fast = _folded_route_glu_shared_sources(
        m, h, ni, e, tk, norm_topk, rb, rg, has_shared, si, sb, sg,
        single_pass_gu=sp, stream_hint=sh,
        routed_mode=rm, routed_h32=use_h32, has_signs=use_signs,
    )
    input_names = ["value", "logits", "weights", "scales"]
    if not is_lut4:
        input_names.append("biases")
    input_names.append("silu_table")
    if use_signs:
        input_names.append("gu_signs")
    output_names = ["routed_h", "expert_ids", "route_scores"]
    if has_shared:
        input_names.extend(["shared_logits", "shared_gu_w", "shared_gu_s", "shared_gu_b", "gate_table"])
        output_names.extend(["shared_h", "shared_factor"])
    tag = "fast" if fast else "plain"
    sh_tag = f"_sh_si{si}_sb{sb}g{sg}" if has_shared else "_nosh"
    mode_tag = f"_lm4{'_h32' if use_h32 else ''}{'_sg' if use_signs else ''}{_scale_tag(eff_sd, dtype)}" if is_lut4 else ""
    sp_tag = "_sp" if sp else ""
    st_tag = "_st" if sh else ""
    kernel = (rotated_rows.kernel if use_h32 and rotated_rows.serves(m) else mx.fast.metal_kernel)(
        name=f"mtplx_moe_folded_rglu_{tag}_m{m}_h{h}_i{ni}_e{e}_k{tk}_n{int(norm_topk)}_b{rb}g{rg}{mode_tag}{sh_tag}{sp_tag}{st_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=output_names,
        header=_specialize_with_rscale(header, dtype, eff_sd if is_lut4 else None),
        source=_specialize_with_rscale(source, dtype, eff_sd if is_lut4 else None),
        ensure_row_contiguous=True,
    )
    return kernel, (col_tiles * 128, routed_y + shared_y, 1)


def folded_route_glu_shared(
    value: mx.array,
    logits: mx.array,
    routed_gu: tuple[mx.array, mx.array, Optional[mx.array]],
    shared_logits: Optional[mx.array],
    shared_gu: Optional[tuple[mx.array, mx.array, mx.array]],
    silu_tbl: mx.array,
    gate_tbl: Optional[mx.array],
    *,
    top_k: int,
    norm_topk_prob: bool = True,
    routed_bits: int = 4,
    routed_group: int = 32,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    routed_signs: Optional[mx.array] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    use_one_expert_view: bool = True,
) -> tuple[mx.array, mx.array, mx.array, Optional[mx.array], Optional[mx.array]]:
    """Single-launch per-row folded ``softmax + top-k`` + routed GLU + shared GLU for ``M <= 3``."""

    rows, hidden = int(value.shape[0]), int(value.shape[1])
    num_experts = int(logits.shape[1])
    w, s, b = routed_gu
    inter = int(w.shape[1]) // 2
    tk = int(top_k)
    dtype = value.dtype
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    if is_lut4 and b is not None:
        raise ValueError("lut4_lm folded_route_glu_shared requires biases=None")
    if not is_lut4 and b is None:
        raise ValueError("affine folded_route_glu_shared requires non-None biases")
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and routed_signs is not None)
    has_shared = shared_gu is not None and shared_logits is not None and gate_tbl is not None
    si = int(shared_gu[0].shape[0]) // 2 if has_shared else 0
    w_in, s_in, b_in = _maybe_view1(w, s, b, use_one_expert_view=use_one_expert_view)

    kernel, grid = _folded_route_glu_shared_kernel(
        rows, hidden, inter, num_experts, tk, bool(norm_topk_prob),
        int(routed_bits), int(routed_group),
        has_shared, si, int(shared_bits), int(shared_group),
        dtype,
        _m27.single_pass_gu_enabled(),
        _m27.stream_weight_hint_enabled(),
        rm, use_h32, use_signs, s.dtype if is_lut4 else None,
    )
    inputs: list[mx.array] = [value, logits, w_in, s_in]
    if not is_lut4:
        assert b_in is not None
        inputs.append(b_in)
    inputs.append(silu_tbl)
    if use_signs:
        assert routed_signs is not None
        inputs.append(routed_signs)
    out_shapes: list[tuple[int, ...]] = [(rows, tk, inter), (rows, tk), (rows, tk)]
    out_dtypes: list[Any] = [dtype, mx.uint32, dtype]
    if has_shared:
        inputs.extend([shared_logits, *shared_gu, gate_tbl])
        out_shapes.extend([(rows, si), (rows,)])
        out_dtypes.extend([dtype, dtype])

    outs = kernel(
        inputs=inputs,
        grid=grid,
        threadgroup=(128, 1, 1),
        output_shapes=out_shapes,
        output_dtypes=out_dtypes,
    )
    routed_h, expert_ids, route_scores = outs[0], outs[1], outs[2]
    if has_shared:
        return routed_h, expert_ids, route_scores, outs[3], outs[4]
    return routed_h, expert_ids, route_scores, None, None


# ---------------------------------------------------------------------------
# Kernel 4a (Single-Launch Fused Down + Shared Down + Combine + Residual)
# ---------------------------------------------------------------------------


def _is_dual_die_80c(gpu_cores: Optional[int] = None) -> bool:
    """True on high-core dual-die Apple Silicon (e.g. 80-core M5 Ultra)."""
    if gpu_cores is not None:
        return int(gpu_cores) >= 65
    try:
        return int(_m27.gpu_core_count()) >= 65
    except Exception:
        return False


def _fused_down_routed_sgs(
    top_k: int,
    *,
    has_shared: bool = True,
    gpu_cores: Optional[int] = None,
) -> int:
    """Select routed simdgroup count per TG for ``fused_routed_down_shared``.

    Class A bit-exact for any ``1 <= routed_sgs <= top_k`` because each slot
    writes its independent ``dots[slot][0..3]`` before the barrier and SG 0
    combines slots ``0..TOP_K-1`` in identical sequential order.

    Default keeps ``5`` routed simdgroups for ``top_k == 10`` across all
    Apple Silicon tiers (measured faster than 10 SGs on 80-core hardware
    due to higher threadgroup occupancy) while exposing
    ``MTPLX_MOE_FUSED_DOWN_ROUTED_SGS`` for diagnostic sweeps.
    """
    from mtplx.backends.fences import M1_MAX_THREADS_PER_THREADGROUP

    tk = max(1, int(top_k))
    max_sgs = min(tk, (M1_MAX_THREADS_PER_THREADGROUP // 32) - (1 if has_shared else 0))
    raw = (os.environ.get("MTPLX_MOE_FUSED_DOWN_ROUTED_SGS") or "").strip()
    if raw:
        try:
            forced = int(raw)
            if 1 <= forced <= max_sgs:
                return forced
        except ValueError:
            pass
    return 5 if tk == 10 else min(tk, 4)


def _fused_routed_down_shared_sources(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    routed_bits: int,
    routed_group: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    hc_count: int,
    has_residual: bool,
    use_gate_table: bool,
    *,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    routed_sgs: Optional[int] = None,
) -> tuple[str, str, int]:
    m, h, ni, tk = int(rows), int(hidden), int(inter), int(top_k)
    rb, rg = int(routed_bits), int(routed_group)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    hc = int(hc_count)
    is_lut4 = str(routed_mode) == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    if is_lut4 and rb != 4:
        raise ValueError(f"lut4_lm requires bits=4, got {rb}")

    fast = routed_uses_fast(ni, h, rb)
    vpt = (16 if fast else 8) if rb == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = ni * rb // 8
    gprow = ni // rg
    bpt = vpt * rb // 8
    scale_div = rg // vpt
    wtype = "uint2" if fast else "uint"

    eff_routed_sgs = (
        int(routed_sgs)
        if routed_sgs is not None
        else _fused_down_routed_sgs(tk, has_shared=has_shared)
    )
    total_sgs = eff_routed_sgs + (1 if has_shared else 0)
    threads = total_sgs * 32

    use_q4_load = (not is_lut4) and (rb == 4 and fast)
    r_sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    sign_decl = "const device int8_t* sg_p = down_signs + lane * VPT;" if use_signs else ""
    sign_arg = "sg_p + k, " if use_signs else ""
    my_mag_decl = "const ushort my_mag = as_type<ushort>(kLm4Mag[lane & 7u]);" if is_lut4 else ""

    header = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {_m27.stream_load_metal_header(bool(stream_hint))}
    constant constexpr uint ROWS = {m}u;
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint TOP_K = {tk}u;
    constant constexpr uint GROUP_SIZE = {rg}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    constant constexpr uint ROUTED_SGS = {eff_routed_sgs}u;
    """
    if is_lut4:
        header += _stream_lut4_helpers(fast, h32=use_h32, has_signs=use_signs, prefix="r_")
    elif use_q4_load:
        header += _q4_fast_single_row_helpers(prefix="r_")
    else:
        header += _stream_qmv_helpers(rb, fast, prefix="r_")

    if has_shared and m == 1:
        s_fast = routed_uses_fast(si, h, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    if is_lut4 and fast:
        routed_body = f"""
            float res[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint k = 0u; k < INTER; k += 512u) {{
                float xt[16];
                r_load_x(x_p + k, {sign_arg}lane, xt);
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) {{
                    const uint2 w2 = mtplx_stream_load((const device uint2*)(w_p + out * WBYTES));
                    res[out] = fma(float(s_p[out * GPROW]), r_lm4_dot16(w2, xt, my_mag), res[out]);
                }}
                w_p += 256u;
                s_p += 512u / GROUP_SIZE;
            }}
            #pragma clang loop unroll(full)
            for (uint out = 0u; out < 4u; ++out) res[out] = simd_sum(res[out]);
            if (lane == 0u) {{
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) dots[slot][out] = bfloat(res[out]);
            }}"""
    elif is_lut4:
        routed_body = f"""
            float ra = 0.0f, rb = 0.0f, rc = 0.0f, rd = 0.0f;
            int k = 0;
            for (; k < int(INTER) - int(BLK); k += int(BLK)) {{
                const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
                const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
                const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
                const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p);
                const float scb = float(s_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]);
                r_qdot_quad(x_p + k, {sign_arg}lane, my_mag, wa, sca, ra, wb, scb, rb, wc, scc, rc, wd, scd, rd);
                w_p += BLK * {rb}u / 8u;
                s_p += BLK / GROUP_SIZE;
            }}
            {{
                const bool live = (int(INTER) - k - int(lane * VPT)) > 0;
                const {wtype} wa = live ? mtplx_stream_load((const device {wtype}*)w_p) : 0u;
                const {wtype} wb = live ? mtplx_stream_load((const device {wtype}*)(w_p + WBYTES)) : 0u;
                const {wtype} wc = live ? mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES)) : 0u;
                const {wtype} wd = live ? mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES)) : 0u;
                const float sca = live ? float(*s_p) : 0.0f;
                const float scb = live ? float(s_p[GPROW]) : 0.0f;
                const float scc = live ? float(s_p[2u * GPROW]) : 0.0f;
                const float scd = live ? float(s_p[3u * GPROW]) : 0.0f;
                r_qdot_quad_masked(x_p + k, {sign_arg}live, lane, my_mag, wa, sca, ra, wb, scb, rb, wc, scc, rc, wd, scd, rd);
            }}
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd);
            if (lane == 0u) {{
                dots[slot][0] = bfloat(da); dots[slot][1] = bfloat(db);
                dots[slot][2] = bfloat(dc); dots[slot][3] = bfloat(dd);
            }}"""
    elif use_q4_load:
        routed_body = f"""
            float res[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
            for (uint k = 0u; k < INTER; k += 512u) {{
                float xt[16];
                float sum = r_load_q4_16(x_p + k, xt);
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) {{
                    res[out] += r_qdot_q4_16(w_p + out * WBYTES, xt, float(s_p[out * GPROW]), float(b_p[out * GPROW]), sum);
                }}
                w_p += 256u;
                s_p += 512u / GROUP_SIZE;
                b_p += 512u / GROUP_SIZE;
            }}
            #pragma clang loop unroll(full)
            for (uint out = 0u; out < 4u; ++out) res[out] = simd_sum(res[out]);
            if (lane == 0u) {{
                #pragma clang loop unroll(full)
                for (uint out = 0u; out < 4u; ++out) dots[slot][out] = bfloat(res[out]);
            }}"""
    elif fast:
        routed_body = f"""
            float ra = 0.0f, rb = 0.0f, rc = 0.0f, rd = 0.0f;
            for (uint k = 0u; k < INTER; k += BLK) {{
                const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
                const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
                const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
                const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p), bia = float(*b_p);
                const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);
                r_qdot_quad(x_p + k, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
                w_p += BLK * {rb}u / 8u;
                s_p += BLK / GROUP_SIZE;
                b_p += BLK / GROUP_SIZE;
            }}
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd);
            if (lane == 0u) {{
                dots[slot][0] = bfloat(da); dots[slot][1] = bfloat(db);
                dots[slot][2] = bfloat(dc); dots[slot][3] = bfloat(dd);
            }}"""
    else:
        routed_body = f"""
            float ra = 0.0f, rb = 0.0f, rc = 0.0f, rd = 0.0f;
            int k = 0;
            for (; k < int(INTER) - int(BLK); k += int(BLK)) {{
                const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
                const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
                const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
                const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p), bia = float(*b_p);
                const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);
                r_qdot_quad(x_p + k, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
                w_p += BLK * {rb}u / 8u;
                s_p += BLK / GROUP_SIZE;
                b_p += BLK / GROUP_SIZE;
            }}
            const int remaining = clamp(int(INTER) - k - int(lane * VPT), 0, int(VPT));
            if (remaining > 0) {{
                const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
                const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
                const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
                const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
                const float sca = float(*s_p), bia = float(*b_p);
                const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
                const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
                const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);
                r_qdot_quad_safe(x_p + k, remaining, wa, sca, bia, ra, wb, scb, bib, rb, wc, scc, bic, rc, wd, scd, bid, rd);
            }}
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd);
            if (lane == 0u) {{
                dots[slot][0] = bfloat(da); dots[slot][1] = bfloat(db);
                dots[slot][2] = bfloat(dc); dots[slot][3] = bfloat(dd);
            }}"""

    bias_p_decl = "" if is_lut4 else f"const device bfloat* b_p = biases + row_base * GPROW + lane / {scale_div}u;"
    shared_decl = "threadgroup bfloat sh_dots[4];" if has_shared else ""
    shared_sg_code = ""
    if has_shared:
        if m == 1:
            s_fast = routed_uses_fast(si, h, sb)
            s_vpt = (16 if s_fast else 8) if sb == 4 else (8 if s_fast else 4)
            s_blk = s_vpt * 32
            s_wbytes = si * sb // 8
            s_gprow = si // sg
            s_bpt = s_vpt * sb // 8
            s_sdiv = sg // s_vpt
            s_wtype = "uint2" if s_fast else "uint"
            if s_fast:
                s_kloop = f"""
            for (uint k = 0u; k < {si}u; k += {s_blk}u) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
                const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
                s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}"""
            else:
                s_kloop = f"""
            int k = 0;
            for (; k < {si - s_blk}; k += {s_blk}) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
                const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
                s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
                sw_p += {s_blk * sb // 8}u;
                ss_p += {s_blk // sg}u;
                sb_p += {s_blk // sg}u;
            }}
            const int s_rem = clamp({si} - k - int(lane * {s_vpt}u), 0, {s_vpt});
            if (s_rem > 0) {{
                const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
                const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
                const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
                const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
                s_qdot_quad_safe(sx_p + k, s_rem, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
            }}"""
            shared_sg_code = f"""
    }} else {{
        const device bfloat* sx_p = shared_h + lane * {s_vpt}u;
        const device uchar* sw_p = (const device uchar*)shared_w + (size_t)col0 * {s_wbytes}u + lane * {s_bpt}u;
        const device bfloat* ss_p = shared_s + (size_t)col0 * {s_gprow}u + lane / {s_sdiv}u;
        const device bfloat* sb_p = shared_b + (size_t)col0 * {s_gprow}u + lane / {s_sdiv}u;
        float sa = 0.0f, sbb = 0.0f, sc = 0.0f, sd = 0.0f;
        {s_kloop}
        sa = simd_sum(sa); sbb = simd_sum(sbb); sc = simd_sum(sc); sd = simd_sum(sd);
        if (lane == 0u) {{
            sh_dots[0] = bfloat(sa); sh_dots[1] = bfloat(sbb);
            sh_dots[2] = bfloat(sc); sh_dots[3] = bfloat(sd);
        }}"""
        else:
            dng = si // sg
            sub_cnt = sg // 8
            sw_stride = si * sb // 8
            sh_load = _qmv_wide_load_word(sb, "wrow", "k0", "sww")
            sh_dot = _qmv_wide_dot8_from_word(sb, "sww", "sc", "bi", "xc", "sh_res")
            shared_sg_code = f"""
    }} else {{
        const uint d_out = lane / 8u;
        const uint k_lane = lane % 8u;
        const uint col_sh = col0 + d_out;
        const device uchar* wrow = (const device uchar*)shared_w + (size_t)col_sh * {sw_stride}u;
        const device bfloat* srow = shared_s + (size_t)col_sh * {dng}u;
        const device bfloat* brow = shared_b + (size_t)col_sh * {dng}u;
        const device bfloat* x_sh = shared_h + (size_t)row * {si}u;
        float sh_res = 0.0f;
        for (uint g = k_lane; g < {dng}u; g += 8u) {{
            const float sc = float(srow[g]);
            const float bi = float(brow[g]);
            #pragma clang loop unroll(full)
            for (uint sub = 0u; sub < {sub_cnt}u; ++sub) {{
                const uint k0 = g * {sg}u + sub * 8u;
                const device bfloat* xc = x_sh + k0;
                {sh_load}
                {sh_dot}
            }}
        }}
        sh_res += simd_shuffle_down(sh_res, 4);
        sh_res += simd_shuffle_down(sh_res, 2);
        sh_res += simd_shuffle_down(sh_res, 1);
        if (k_lane == 0u) sh_dots[d_out] = bfloat(sh_res);"""

    if has_shared:
        factor_expr = (
            "gate_table[as_type<ushort>(shared_factor[row])]"
            if use_gate_table
            else "shared_factor[row]"
        )
        combine_shared_code = f"""
        const bfloat gate_val = {factor_expr};
        const bfloat gated_shared = bfloat(float(gate_val) * float(sh_dots[out]));
        const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));"""
    else:
        combine_shared_code = """
        const bfloat block_out = routed_value;"""

    if has_residual:
        write_code = f"""
        for (uint stream = 0u; stream < {hc}u; ++stream) {{
            const size_t h_idx = ((size_t)row * {hc}u + stream) * HIDDEN + col;
            const bfloat prod = bfloat(float(block_out) * float(inject[row * {hc}u + stream]));
            output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
        }}"""
    else:
        write_code = """
        output[(size_t)row * HIDDEN + col] = block_out;"""

    source = f"""
    const uint col0 = threadgroup_position_in_grid.x * 4u;
    const uint row = threadgroup_position_in_grid.y;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup bfloat dots[TOP_K][4];
    {shared_decl}

    if (sg < ROUTED_SGS) {{
        {my_mag_decl}
        {sign_decl}
        for (uint slot = sg; slot < TOP_K; slot += ROUTED_SGS) {{
            const uint pair = row * TOP_K + slot;
            const uint expert = expert_ids[pair];
            const device bfloat* x_p = routed_h + (size_t)pair * INTER + lane * VPT;
            const size_t row_base = (size_t)expert * HIDDEN + col0;
            const device uchar* w_p = (const device uchar*)weights + row_base * WBYTES + lane * BPT;
            const device {r_sc_t}* s_p = scales + row_base * GPROW + lane / {scale_div}u;
            {bias_p_decl}
            {routed_body}
        }}
    {shared_sg_code}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out = sg * 32u + lane;
    if (out < 4u) {{
        bfloat routed_value = bfloat(0.0f);
        for (uint first = 0u; first < min(TOP_K, 8u); ++first) {{
            bfloat part = bfloat(0.0f);
            for (uint slot = first; slot < TOP_K; slot += 8u) {{
                const bfloat prod = bfloat(float(dots[slot][out]) * float(route_scores[row * TOP_K + slot]));
                part = bfloat(float(prod) + float(part));
            }}
            routed_value = (first == 0u) ? part : bfloat(float(part) + float(routed_value));
        }}
        {combine_shared_code}
        const uint col = col0 + out;
        {write_code}
    }}
    """
    return header, source, threads


def fused_routed_down_shared_standalone_metal(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    routed_bits: int,
    routed_group: int,
    *,
    has_shared: bool = True,
    shared_inter: int = 512,
    shared_bits: int = 8,
    shared_group: int = 64,
    hc_count: int = 4,
    has_residual: bool = True,
    use_gate_table: bool = False,
    stream_hint: bool = False,
    dtype: Any = mx.bfloat16,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
    routed_sgs: Optional[int] = None,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``fused_routed_down_shared``."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    is_lut4 = str(routed_mode) == "lut4_lm"
    eff_sd = dtype if scale_dtype is None else check_stream_dtype(scale_dtype, "moe_grouped_verify scale")
    use_signs = bool(is_lut4 and routed_h32 and has_signs)
    hdr, body, threads = _fused_routed_down_shared_sources(
        rows, hidden, inter, top_k, routed_bits, routed_group,
        has_shared, shared_inter, shared_bits, shared_group,
        hc_count, has_residual, use_gate_table,
        stream_hint=stream_hint, routed_mode=routed_mode,
        routed_h32=routed_h32, has_signs=use_signs,
        routed_sgs=routed_sgs,
    )
    sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    params = [
        "    const device bfloat* routed_h [[buffer(0)]]",
        "    const device uint* weights [[buffer(1)]]",
        f"    const device {sc_t}* scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device bfloat* biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint* expert_ids [[buffer({slot})]]",
        f"    const device bfloat* route_scores [[buffer({slot + 1})]]",
    ])
    slot += 2
    if use_signs:
        params.append(f"    const device int8_t* down_signs [[buffer({slot})]]")
        slot += 1
    if has_shared:
        params.extend([
            f"    const device bfloat* shared_h [[buffer({slot})]]",
            f"    const device uint* shared_w [[buffer({slot + 1})]]",
            f"    const device bfloat* shared_s [[buffer({slot + 2})]]",
            f"    const device bfloat* shared_b [[buffer({slot + 3})]]",
            f"    const device bfloat* shared_factor [[buffer({slot + 4})]]",
        ])
        slot += 5
        if use_gate_table:
            params.append(f"    const device bfloat* gate_table [[buffer({slot})]]")
            slot += 1
    if has_residual:
        params.extend([
            f"    const device bfloat* hyper [[buffer({slot})]]",
            f"    const device bfloat* inject [[buffer({slot + 1})]]",
        ])
        slot += 2
    params.append(f"    device bfloat* output [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    full = (
        f"{hdr}\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        "void mtplx_moe_fused_down_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return _specialize_with_rscale(full, dtype, eff_sd if is_lut4 else None)


@lru_cache(maxsize=128)
def _fused_routed_down_shared_kernel(
    rows: int,
    hidden: int,
    inter: int,
    top_k: int,
    routed_bits: int,
    routed_group: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    hc_count: int,
    has_residual: bool,
    use_gate_table: bool,
    dtype: Any,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
    routed_sgs: Optional[int] = None,
    live: bool = False,
):
    """Single-launch fused routed down + parallel shared down SG + exact combine + residual."""

    m, h, ni, tk = int(rows), int(hidden), int(inter), int(top_k)
    rb, rg = int(routed_bits), int(routed_group)
    si, sb, sg = int(shared_inter), int(shared_bits), int(shared_group)
    hc = int(hc_count)
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    eff_sd = dtype if scale_dtype is None else scale_dtype
    eff_sgs = (
        int(routed_sgs)
        if routed_sgs is not None
        else _fused_down_routed_sgs(tk, has_shared=has_shared)
    )

    header, source, threads = _fused_routed_down_shared_sources(
        m, h, ni, tk, rb, rg, has_shared, si, sb, sg, hc, has_residual, use_gate_table,
        stream_hint=bool(stream_hint), routed_mode=rm, routed_h32=use_h32, has_signs=use_signs,
        routed_sgs=eff_sgs,
    )
    input_names = ["routed_h", "weights", "scales"]
    if not is_lut4:
        input_names.append("biases")
    input_names.extend(["expert_ids", "route_scores"])
    if use_signs:
        input_names.append("down_signs")
    if has_shared:
        input_names.extend(["shared_h", "shared_w", "shared_s", "shared_b", "shared_factor"])
        if use_gate_table:
            input_names.append("gate_table")
    if has_residual:
        input_names.extend(["hyper", "inject"])
    if live:
        source = _edited(source, _LIVE_DOWN_EDITS, "down step of a check with live rows")
        input_names.append("live_rows")
    tag = f"res{hc}" if has_residual else "blk"
    sh_tag = f"_si{si}_sb{sb}g{sg}{'_gt' if use_gate_table else ''}" if has_shared else "_nosh"
    m_tag = "m1" if m == 1 else "mwlive" if live else "mw"
    mode_tag = f"_lm4{'_h32' if use_h32 else ''}{'_sg' if use_signs else ''}{_scale_tag(eff_sd, dtype)}" if is_lut4 else ""
    st_tag = "_st" if bool(stream_hint) else ""
    sg_tag = f"_rsg{eff_sgs}" if eff_sgs != (5 if tk == 10 else min(tk, 4)) else ""
    kernel = (rotated_rows.kernel if use_h32 and rotated_rows.serves(m) else mx.fast.metal_kernel)(
        name=f"mtplx_moe_fused_down_{tag}_{m_tag}_h{h}_i{ni}_k{tk}_b{rb}g{rg}{mode_tag}{sh_tag}{st_tag}{sg_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=["output"],
        header=_specialize_with_rscale(header, dtype, eff_sd if is_lut4 else None),
        source=_specialize_with_rscale(source, dtype, eff_sd if is_lut4 else None),
        ensure_row_contiguous=True,
    )
    return kernel, threads


def fused_routed_down_shared(
    routed_h: mx.array,
    routed_down: tuple[mx.array, mx.array, Optional[mx.array]],
    expert_ids: mx.array,
    route_scores: mx.array,
    shared_h: Optional[mx.array] = None,
    shared_down: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    shared_factor: Optional[mx.array] = None,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    routed_bits: int = 4,
    routed_group: int = 32,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    routed_signs: Optional[mx.array] = None,
    shared_bits: int = 8,
    shared_group: int = 64,
    gate_tbl: Optional[mx.array] = None,
    use_one_expert_view: bool = True,
    live_rows: Optional[mx.array] = None,
) -> mx.array:
    """Single-launch fused routed down + shared down + combine + optional hyper residual."""

    rows, top_k, inter = int(routed_h.shape[0]), int(routed_h.shape[1]), int(routed_h.shape[2])
    w, s, b = routed_down
    hidden = int(w.shape[1])
    dtype = routed_h.dtype
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    if is_lut4 and b is not None:
        raise ValueError("lut4_lm fused_routed_down_shared requires biases=None")
    if not is_lut4 and b is None:
        raise ValueError("affine fused_routed_down_shared requires non-None biases")
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and routed_signs is not None)
    has_shared = shared_h is not None and shared_down is not None and shared_factor is not None
    shared_inter = int(shared_h.shape[-1]) if has_shared else 0
    has_residual = hyper is not None and inject is not None
    hc_count = int(inject.shape[-1]) if has_residual else 1
    use_gate_table = has_shared and gate_tbl is not None
    w_in, s_in, b_in = _maybe_view1(w, s, b, use_one_expert_view=use_one_expert_view)

    eff_sgs = _fused_down_routed_sgs(top_k, has_shared=has_shared)
    kernel, threads = _fused_routed_down_shared_kernel(
        rows, hidden, inter, top_k,
        int(routed_bits), int(routed_group),
        has_shared, shared_inter, int(shared_bits), int(shared_group),
        hc_count, has_residual, use_gate_table, dtype,
        _m27.stream_weight_hint_enabled(),
        rm, use_h32, use_signs, s.dtype if is_lut4 else None,
        eff_sgs,
        **({"live": True} if live_rows is not None else {}),
    )
    inputs: list[mx.array] = [routed_h, w_in, s_in]
    if not is_lut4:
        assert b_in is not None
        inputs.append(b_in)
    inputs.extend([expert_ids, route_scores])
    if use_signs:
        assert routed_signs is not None
        inputs.append(routed_signs)
    if has_shared:
        inputs.extend([shared_h, *shared_down, shared_factor])
        if use_gate_table:
            inputs.append(gate_tbl)
    if has_residual:
        inputs.extend([hyper, inject])
        out_shape = (rows, hc_count * hidden)
    else:
        out_shape = (rows, hidden)
    if live_rows is not None:
        inputs.append(live_rows)

    (output,) = kernel(
        inputs=inputs,
        grid=((hidden // 4) * threads, rows, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )
    return output.reshape(*hyper.shape) if has_residual else output


# ---------------------------------------------------------------------------
# Kernel 4b: Coalesced Routed Down Projection (for wide copy windows M >= 11)
# ---------------------------------------------------------------------------


def _grouped_routed_down_sources(
    hidden: int,
    inter: int,
    bits: int,
    group_size: int,
    *,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    use_indirect: bool = False,
) -> tuple[str, str, bool]:
    h, ni = int(hidden), int(inter)
    b, gs = int(bits), int(group_size)
    is_lut4 = str(routed_mode) == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    if is_lut4 and b != 4:
        raise ValueError(f"lut4_lm requires bits=4, got {b}")
    group_guard = (
        "if (group_idx >= indirect_grid[1] || group_idx >= num_unique[0]) return;"
        if use_indirect
        else "if (group_idx >= num_unique[0]) return;"
    )
    fast = routed_uses_fast(ni, h, b)
    vpt = (16 if fast else 8) if b == 4 else (8 if fast else 4)
    blk = vpt * 32
    wbytes = ni * b // 8
    gprow = ni // gs
    bpt = vpt * b // 8
    scale_div = gs // vpt
    wtype = "uint2" if fast else "uint"
    helpers = (
        _stream_lut4_helpers(fast, h32=use_h32, has_signs=use_signs)
        if is_lut4
        else _stream_qmv_helpers(b, fast)
    )
    r_sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    sign_decl = "const device int8_t* sg_p = down_signs + lane * VPT;" if use_signs else ""
    sign_arg = "sg_p + k, " if use_signs else ""
    my_mag_decl = "const ushort my_mag = as_type<ushort>(kLm4Mag[lane & 7u]);" if is_lut4 else ""

    header = f"""
    #include <metal_simdgroup>
    #include <metal_stdlib>
    using namespace metal;
    {_m27.stream_load_metal_header(bool(stream_hint))}
    constant constexpr uint HIDDEN = {h}u;
    constant constexpr uint INTER = {ni}u;
    constant constexpr uint GROUP_SIZE = {gs}u;
    constant constexpr uint VPT = {vpt}u;
    constant constexpr uint BLK = {blk}u;
    constant constexpr uint WBYTES = {wbytes}u;
    constant constexpr uint GPROW = {gprow}u;
    constant constexpr uint BPT = {bpt}u;
    {helpers}
    """

    if is_lut4:
        if fast:
            k_loop = f"""
        for (uint k = 0u; k < INTER; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p);
            const float scb = float(s_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]);

            qdot_quad(x0 + k, {sign_arg}lane, my_mag, wa, sca, r0a, wb, scb, r0b, wc, scc, r0c, wd, scd, r0d);
            if (cnt > 1u) qdot_quad(x1 + k, {sign_arg}lane, my_mag, wa, sca, r1a, wb, scb, r1b, wc, scc, r1c, wd, scd, r1d);
            if (cnt > 2u) qdot_quad(x2 + k, {sign_arg}lane, my_mag, wa, sca, r2a, wb, scb, r2b, wc, scc, r2c, wd, scd, r2d);
            if (cnt > 3u) qdot_quad(x3 + k, {sign_arg}lane, my_mag, wa, sca, r3a, wb, scb, r3b, wc, scc, r3c, wd, scd, r3d);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
        }}"""
        else:
            k_loop = f"""
        int k = 0;
        for (; k < int(INTER) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p);
            const float scb = float(s_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]);

            qdot_quad(x0 + k, {sign_arg}lane, my_mag, wa, sca, r0a, wb, scb, r0b, wc, scc, r0c, wd, scd, r0d);
            if (cnt > 1u) qdot_quad(x1 + k, {sign_arg}lane, my_mag, wa, sca, r1a, wb, scb, r1b, wc, scc, r1c, wd, scd, r1d);
            if (cnt > 2u) qdot_quad(x2 + k, {sign_arg}lane, my_mag, wa, sca, r2a, wb, scb, r2b, wc, scc, r2c, wd, scd, r2d);
            if (cnt > 3u) qdot_quad(x3 + k, {sign_arg}lane, my_mag, wa, sca, r3a, wb, scb, r3b, wc, scc, r3c, wd, scd, r3d);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
        }}
        {{
            const bool live = (int(INTER) - k - int(lane * VPT)) > 0;
            const {wtype} wa = live ? mtplx_stream_load((const device {wtype}*)w_p) : 0u;
            const {wtype} wb = live ? mtplx_stream_load((const device {wtype}*)(w_p + WBYTES)) : 0u;
            const {wtype} wc = live ? mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES)) : 0u;
            const {wtype} wd = live ? mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES)) : 0u;
            const float sca = live ? float(*s_p) : 0.0f;
            const float scb = live ? float(s_p[GPROW]) : 0.0f;
            const float scc = live ? float(s_p[2u * GPROW]) : 0.0f;
            const float scd = live ? float(s_p[3u * GPROW]) : 0.0f;

            qdot_quad_masked(x0 + k, {sign_arg}live, lane, my_mag, wa, sca, r0a, wb, scb, r0b, wc, scc, r0c, wd, scd, r0d);
            if (cnt > 1u) qdot_quad_masked(x1 + k, {sign_arg}live, lane, my_mag, wa, sca, r1a, wb, scb, r1b, wc, scc, r1c, wd, scd, r1d);
            if (cnt > 2u) qdot_quad_masked(x2 + k, {sign_arg}live, lane, my_mag, wa, sca, r2a, wb, scb, r2b, wc, scc, r2c, wd, scd, r2d);
            if (cnt > 3u) qdot_quad_masked(x3 + k, {sign_arg}live, lane, my_mag, wa, sca, r3a, wb, scb, r3b, wc, scc, r3c, wd, scd, r3d);
        }}"""
        bias_row_decl = ""
        bias_p_decl = ""
    else:
        if fast:
            k_loop = f"""
        for (uint k = 0u; k < INTER; k += BLK) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);

            qdot_quad(x0 + k, wa, sca, bia, r0a, wb, scb, bib, r0b, wc, scc, bic, r0c, wd, scd, bid, r0d);
            if (cnt > 1u) qdot_quad(x1 + k, wa, sca, bia, r1a, wb, scb, bib, r1b, wc, scc, bic, r1c, wd, scd, bid, r1d);
            if (cnt > 2u) qdot_quad(x2 + k, wa, sca, bia, r2a, wb, scb, bib, r2b, wc, scc, bic, r2c, wd, scd, bid, r2d);
            if (cnt > 3u) qdot_quad(x3 + k, wa, sca, bia, r3a, wb, scb, bib, r3b, wc, scc, bic, r3c, wd, scd, bid, r3d);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}"""
        else:
            k_loop = f"""
        int k = 0;
        for (; k < int(INTER) - int(BLK); k += int(BLK)) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);

            qdot_quad(x0 + k, wa, sca, bia, r0a, wb, scb, bib, r0b, wc, scc, bic, r0c, wd, scd, bid, r0d);
            if (cnt > 1u) qdot_quad(x1 + k, wa, sca, bia, r1a, wb, scb, bib, r1b, wc, scc, bic, r1c, wd, scd, bid, r1d);
            if (cnt > 2u) qdot_quad(x2 + k, wa, sca, bia, r2a, wb, scb, bib, r2b, wc, scc, bic, r2c, wd, scd, bid, r2d);
            if (cnt > 3u) qdot_quad(x3 + k, wa, sca, bia, r3a, wb, scb, bib, r3b, wc, scc, bic, r3c, wd, scd, bid, r3d);

            w_p += BLK * {b}u / 8u;
            s_p += BLK / GROUP_SIZE;
            b_p += BLK / GROUP_SIZE;
        }}
        const int remaining = clamp(int(INTER) - k - int(lane * VPT), 0, int(VPT));
        if (remaining > 0) {{
            const {wtype} wa = mtplx_stream_load((const device {wtype}*)w_p);
            const {wtype} wb = mtplx_stream_load((const device {wtype}*)(w_p + WBYTES));
            const {wtype} wc = mtplx_stream_load((const device {wtype}*)(w_p + 2u * WBYTES));
            const {wtype} wd = mtplx_stream_load((const device {wtype}*)(w_p + 3u * WBYTES));
            const float sca = float(*s_p), bia = float(*b_p);
            const float scb = float(s_p[GPROW]), bib = float(b_p[GPROW]);
            const float scc = float(s_p[2u * GPROW]), bic = float(b_p[2u * GPROW]);
            const float scd = float(s_p[3u * GPROW]), bid = float(b_p[3u * GPROW]);

            qdot_quad_safe(x0 + k, remaining, wa, sca, bia, r0a, wb, scb, bib, r0b, wc, scc, bic, r0c, wd, scd, bid, r0d);
            if (cnt > 1u) qdot_quad_safe(x1 + k, remaining, wa, sca, bia, r1a, wb, scb, bib, r1b, wc, scc, bic, r1c, wd, scd, bid, r1d);
            if (cnt > 2u) qdot_quad_safe(x2 + k, remaining, wa, sca, bia, r2a, wb, scb, bib, r2b, wc, scc, bic, r2c, wd, scd, bid, r2d);
            if (cnt > 3u) qdot_quad_safe(x3 + k, remaining, wa, sca, bia, r3a, wb, scb, bib, r3b, wc, scc, bic, r3c, wd, scd, bid, r3d);
        }}"""
        bias_row_decl = f"const device bfloat* b_row0 = biases + row_base * GPROW + lane / {scale_div}u;"
        bias_p_decl = "const device bfloat* b_p = b_row0;"

    source = f"""
    const uint group_idx = threadgroup_position_in_grid.y;
    {group_guard}

    const uint start = pair_offsets[group_idx];
    const uint end = pair_offsets[group_idx + 1u];
    if (start >= end) return;

    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint col0 = threadgroup_position_in_grid.x * 8u + sg * 4u;
    const uint expert = unique_experts[group_idx];
    {my_mag_decl}
    {sign_decl}

    const size_t row_base = (size_t)expert * HIDDEN + col0;
    const device uchar* w_row0 = (const device uchar*)weights + row_base * WBYTES + lane * BPT;
    const device {r_sc_t}* s_row0 = scales + row_base * GPROW + lane / {scale_div}u;
    {bias_row_decl}

    for (uint base = start; base < end; base += 4u) {{
        const uint cnt = min(4u, end - base);
        const uint p0 = pair_indices[base];
        const uint p1 = (cnt > 1u) ? pair_indices[base + 1u] : p0;
        const uint p2 = (cnt > 2u) ? pair_indices[base + 2u] : p0;
        const uint p3 = (cnt > 3u) ? pair_indices[base + 3u] : p0;
        const device bfloat* x0 = routed_h + (size_t)p0 * INTER + lane * VPT;
        const device bfloat* x1 = routed_h + (size_t)p1 * INTER + lane * VPT;
        const device bfloat* x2 = routed_h + (size_t)p2 * INTER + lane * VPT;
        const device bfloat* x3 = routed_h + (size_t)p3 * INTER + lane * VPT;

        const device uchar* w_p = w_row0;
        const device {r_sc_t}* s_p = s_row0;
        {bias_p_decl}

        float r0a = 0.0f, r0b = 0.0f, r0c = 0.0f, r0d = 0.0f;
        float r1a = 0.0f, r1b = 0.0f, r1c = 0.0f, r1d = 0.0f;
        float r2a = 0.0f, r2b = 0.0f, r2c = 0.0f, r2d = 0.0f;
        float r3a = 0.0f, r3b = 0.0f, r3c = 0.0f, r3d = 0.0f;
        {k_loop}

        #define WRITE_DN4(pvar, ra, rb, rc, rd) {{ \\
            float da = simd_sum(ra), db = simd_sum(rb), dc = simd_sum(rc), dd = simd_sum(rd); \\
            if (lane == 0u) {{ \\
                const size_t dst = (size_t)(pvar) * HIDDEN + col0; \\
                down_buf[dst]      = bfloat(da); \\
                down_buf[dst + 1u] = bfloat(db); \\
                down_buf[dst + 2u] = bfloat(dc); \\
                down_buf[dst + 3u] = bfloat(dd); \\
            }} \\
        }}
        WRITE_DN4(p0, r0a, r0b, r0c, r0d);
        if (cnt > 1u) WRITE_DN4(p1, r1a, r1b, r1c, r1d);
        if (cnt > 2u) WRITE_DN4(p2, r2a, r2b, r2c, r2d);
        if (cnt > 3u) WRITE_DN4(p3, r3a, r3b, r3c, r3d);
        #undef WRITE_DN4
    }}
    """
    return header, source, fast


def grouped_routed_down_standalone_metal(
    hidden: int,
    inter: int,
    bits: int,
    group_size: int,
    *,
    stream_hint: bool = False,
    dtype: Any = mx.bfloat16,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
    use_indirect: bool = False,
) -> str:
    """Emit a standalone compilable ``.metal`` unit for ``grouped_routed_down``."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    is_lut4 = str(routed_mode) == "lut4_lm"
    eff_sd = dtype if scale_dtype is None else check_stream_dtype(scale_dtype, "moe_grouped_verify scale")
    use_signs = bool(is_lut4 and routed_h32 and has_signs)
    hdr, body, _ = _grouped_routed_down_sources(
        hidden, inter, bits, group_size,
        stream_hint=stream_hint, routed_mode=routed_mode,
        routed_h32=routed_h32, has_signs=use_signs,
        use_indirect=use_indirect,
    )
    sc_t = "__R_SCALE_T__" if is_lut4 else "bfloat"
    params = [
        "    const device bfloat* routed_h [[buffer(0)]]",
        "    const device uint* weights [[buffer(1)]]",
        f"    const device {sc_t}* scales [[buffer(2)]]",
    ]
    slot = 3
    if not is_lut4:
        params.append(f"    const device bfloat* biases [[buffer({slot})]]")
        slot += 1
    params.extend([
        f"    const device uint* unique_experts [[buffer({slot})]]",
        f"    const device uint* pair_offsets [[buffer({slot + 1})]]",
        f"    const device uint* pair_indices [[buffer({slot + 2})]]",
        f"    const constant uint* num_unique [[buffer({slot + 3})]]",
    ])
    slot += 4
    if use_signs:
        params.append(f"    const device int8_t* down_signs [[buffer({slot})]]")
        slot += 1
    if use_indirect:
        params.append(f"    const constant uint* indirect_grid [[buffer({slot})]]")
        slot += 1
    params.append(f"    device bfloat* down_buf [[buffer({slot})]]")
    params.extend([
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
    ])
    full = (
        f"{hdr}\n"
        "[[kernel, max_total_threads_per_threadgroup(64)]]\n"
        "void mtplx_moe_grouped_down_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return _specialize_with_rscale(full, dtype, eff_sd if is_lut4 else None)


@lru_cache(maxsize=64)
def _grouped_routed_down_kernel(
    hidden: int,
    inter: int,
    bits: int,
    group_size: int,
    dtype: Any,
    stream_hint: bool = False,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    has_signs: bool = False,
    scale_dtype: Optional[Any] = None,
    use_indirect: bool = False,
):
    """2 SGs (64 threads, 8 outputs/TG, 4 outputs/SG) coalesced routed down."""

    h, ni = int(hidden), int(inter)
    b, gs = int(bits), int(group_size)
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and has_signs)
    eff_sd = dtype if scale_dtype is None else scale_dtype
    ig = bool(use_indirect)
    header, source, fast = _grouped_routed_down_sources(
        h, ni, b, gs, stream_hint=bool(stream_hint),
        routed_mode=rm, routed_h32=use_h32, has_signs=use_signs,
        use_indirect=ig,
    )
    input_names = ["routed_h", "weights", "scales"]
    if not is_lut4:
        input_names.append("biases")
    input_names.extend(["unique_experts", "pair_offsets", "pair_indices", "num_unique"])
    if use_signs:
        input_names.append("down_signs")
    ig_tag = ""
    if ig:
        grid_slot = len(input_names)
        input_names.append("indirect_grid")
        ig_tag = "_ig"
    tag = "fast" if fast else "plain"
    mode_tag = f"_lm4{'_h32' if use_h32 else ''}{'_sg' if use_signs else ''}{_scale_tag(eff_sd, dtype)}" if is_lut4 else ""
    st_tag = "_st" if bool(stream_hint) else ""
    name = f"mtplx_moe_grouped_down_{tag}_h{h}_i{ni}_b{b}_g{gs}{mode_tag}{st_tag}{ig_tag}" + kernel_suffix(dtype)
    rotated = use_signs and fast and rotated_rows.serves(_CHUNK)  # one kernel for every row count, used by groups only
    if ig:
        _engine_builder.register_indirect_grid(name + "_rotated" * rotated, grid_slot, (64, 1, 1))
    return (rotated_rows.kernel if rotated else mx.fast.metal_kernel)(
        name=name,
        input_names=input_names,
        output_names=["down_buf"],
        header=_specialize_with_rscale(header, dtype, eff_sd if is_lut4 else None),
        source=_specialize_with_rscale(source, dtype, eff_sd if is_lut4 else None),
        ensure_row_contiguous=True,
    )


def grouped_routed_down(
    routed_h: mx.array,
    weights: mx.array,
    scales: mx.array,
    biases: Optional[mx.array],
    groups: ExpertGroups,
    *,
    bits: int = 4,
    group_size: int = 32,
    routed_mode: str = "affine",
    routed_h32: bool = False,
    signs: Optional[mx.array] = None,
    use_one_expert_view: bool = True,
    indirect_grid: Optional[mx.array] = None,
) -> mx.array:
    """Coalesced routed down projection, returning ``down_buf [M, K, H]``."""

    rows, top_k, inter = int(routed_h.shape[0]), int(routed_h.shape[1]), int(routed_h.shape[2])
    hidden = int(weights.shape[1])
    pairs = rows * top_k
    dtype = routed_h.dtype
    rm = str(routed_mode)
    is_lut4 = rm == "lut4_lm"
    if is_lut4 and biases is not None:
        raise ValueError("lut4_lm grouped_routed_down requires biases=None")
    if not is_lut4 and biases is None:
        raise ValueError("affine grouped_routed_down requires non-None biases")
    use_h32 = bool(is_lut4 and routed_h32)
    use_signs = bool(use_h32 and signs is not None)
    w_in, s_in, b_in = _maybe_view1(weights, scales, biases, use_one_expert_view=use_one_expert_view)
    ig_view = _slice_indirect_grid(indirect_grid, is_down=True, op_name="grouped_routed_down")
    use_ig = ig_view is not None
    kernel = _grouped_routed_down_kernel(
        hidden, inter, int(bits), int(group_size), dtype, _m27.stream_weight_hint_enabled(),
        rm, use_h32, use_signs, scales.dtype if is_lut4 else None,
        use_ig,
    )
    inputs: list[mx.array] = [routed_h, w_in, s_in]
    if not is_lut4:
        assert b_in is not None
        inputs.append(b_in)
    inputs.extend([groups.unique_experts, groups.pair_offsets, groups.pair_indices, groups.num_unique])
    if use_signs:
        assert signs is not None
        inputs.append(signs)
    call_kwargs: dict[str, Any] = {}
    if use_ig:
        assert ig_view is not None
        inputs.append(ig_view)
        call_kwargs["template"] = [("IG", 1)]
    (down_buf,) = kernel(
        inputs=inputs,
        grid=((hidden // 8) * 64, pairs, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, top_k, hidden)],
        output_dtypes=[dtype],
        **call_kwargs,
    )
    return down_buf


# ---------------------------------------------------------------------------
# Kernel 5: Coalesced Reduce + Inline Shared Down + Optional Residual Write
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _reduce_shared_residual_kernel(
    rows: int,
    hidden: int,
    top_k: int,
    has_shared: bool,
    shared_inter: int,
    shared_bits: int,
    shared_group: int,
    hc_count: int,
    has_residual: bool,
    use_gate_table: bool,
    dtype: Any,
):
    """Coalesced 32-column TG: inline shared down + exact col_reduce_small + residual.

    Supports ``M = 1`` (exact ``qmv_fast``/``qmv`` for shared down), ``M = 2..16``
    (zero-array ``qmv_wide`` for shared down), and ``has_shared = False``!
    """

    m, h, tk, si = int(rows), int(hidden), int(top_k), int(shared_inter)
    sb, sg, hc = int(shared_bits), int(shared_group), int(hc_count)
    rows_per_y = m if m <= 8 else 4
    y_tiles = (m + rows_per_y - 1) // rows_per_y

    header = _COMMON_HEADER
    if has_shared and m == 1:
        s_fast = routed_uses_fast(si, h, sb)
        header += _stream_qmv_helpers(sb, s_fast, prefix="s_")

    if has_residual:
        write_code = f"""
        for (uint stream = 0u; stream < {hc}u; ++stream) {{
            const size_t h_idx = ((size_t)r * {hc}u + stream) * HIDDEN + col;
            const bfloat prod = bfloat(float(block_out) * float(inject[r * {hc}u + stream]));
            output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
        }}"""
    else:
        write_code = """
        output[(size_t)r * HIDDEN + col] = block_out;"""

    if has_shared:
        factor_expr = (
            "gate_table[as_type<ushort>(shared_factor[r])]"
            if use_gate_table
            else "shared_factor[r]"
        )
        if m == 1:
            s_fast = routed_uses_fast(si, h, sb)
            s_vpt = (16 if s_fast else 8) if sb == 4 else (8 if s_fast else 4)
            s_blk = s_vpt * 32
            s_wbytes = si * sb // 8
            s_gprow = si // sg
            s_bpt = s_vpt * sb // 8
            s_sdiv = sg // s_vpt
            s_wtype = "uint2" if s_fast else "uint"
            if s_fast:
                s_kloop = f"""
    for (uint k = 0u; k < {si}u; k += {s_blk}u) {{
        const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
        const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
        const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
        const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
        s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
        sw_p += {s_blk * sb // 8}u;
        ss_p += {s_blk // sg}u;
        sb_p += {s_blk // sg}u;
    }}"""
            else:
                s_kloop = f"""
    int k = 0;
    for (; k < {si - s_blk}; k += {s_blk}) {{
        const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
        const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
        const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
        const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
        s_qdot_quad(sx_p + k, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
        sw_p += {s_blk * sb // 8}u;
        ss_p += {s_blk // sg}u;
        sb_p += {s_blk // sg}u;
    }}
    const int s_rem = clamp({si} - k - int(lane * {s_vpt}u), 0, {s_vpt});
    if (s_rem > 0) {{
        const {s_wtype} wa = *(const device {s_wtype}*)sw_p;
        const {s_wtype} wb = *(const device {s_wtype}*)(sw_p + {s_wbytes}u);
        const {s_wtype} wc = *(const device {s_wtype}*)(sw_p + 2u * {s_wbytes}u);
        const {s_wtype} wd = *(const device {s_wtype}*)(sw_p + 3u * {s_wbytes}u);
        s_qdot_quad_safe(sx_p + k, s_rem, wa, float(*ss_p), float(*sb_p), sa, wb, float(ss_p[{s_gprow}u]), float(sb_p[{s_gprow}u]), sbb, wc, float(ss_p[2u * {s_gprow}u]), float(sb_p[2u * {s_gprow}u]), sc, wd, float(ss_p[3u * {s_gprow}u]), float(sb_p[3u * {s_gprow}u]), sd);
    }}"""
            shared_compute = f"""
    threadgroup bfloat sh_tg[1][32];
    const uint col_sh0 = tg * 32u + sg * 4u;
    const device bfloat* sx_p = shared_h + lane * {s_vpt}u;
    const device uchar* sw_p = (const device uchar*)shared_w + (size_t)col_sh0 * {s_wbytes}u + lane * {s_bpt}u;
    const device bfloat* ss_p = shared_s + (size_t)col_sh0 * {s_gprow}u + lane / {s_sdiv}u;
    const device bfloat* sb_p = shared_b + (size_t)col_sh0 * {s_gprow}u + lane / {s_sdiv}u;
    float sa = 0.0f, sbb = 0.0f, sc = 0.0f, sd = 0.0f;
    {s_kloop}
    sa = simd_sum(sa); sbb = simd_sum(sbb); sc = simd_sum(sc); sd = simd_sum(sd);
    if (lane == 0u) {{
        sh_tg[0][sg * 4u]      = bfloat(sa);
        sh_tg[0][sg * 4u + 1u] = bfloat(sbb);
        sh_tg[0][sg * 4u + 2u] = bfloat(sc);
        sh_tg[0][sg * 4u + 3u] = bfloat(sd);
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        else:
            dng = si // sg
            sub_cnt = sg // 8
            w_stride = si * sb // 8
            sh_load = _qmv_wide_load_word(sb, "wrow", "k0", "sww")
            sh_dot = _qmv_wide_dot8_from_word(sb, "sww", "sc", "bi", "xc", "sh_res[j]")
            shared_compute = f"""
    const uint sg_row = lane / 8u;
    const uint k_lane = lane % 8u;
    const uint local_col = sg * 4u + sg_row;
    const uint col_sh = tg * 32u + local_col;

    const device uchar* wrow = (const device uchar*)shared_w + (size_t)col_sh * {w_stride}u;
    const device bfloat* srow = shared_s + (size_t)col_sh * {dng}u;
    const device bfloat* brow = shared_b + (size_t)col_sh * {dng}u;

    threadgroup bfloat sh_tg[RPY][32];
    float sh_res[RPY];
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RPY; ++j) sh_res[j] = 0.0f;

    for (uint g = k_lane; g < {dng}u; g += 8u) {{
        const float sc = float(srow[g]);
        const float bi = float(brow[g]);
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < {sub_cnt}u; ++sub) {{
            const uint k0 = g * {sg}u + sub * 8u;
            {sh_load}
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < RPY; ++j) {{
                if (j < rcnt) {{
                    const device bfloat* xc = shared_h + (size_t)(r0 + j) * {si}u + k0;
                    {sh_dot}
                }}
            }}
        }}
    }}

    #pragma clang loop unroll(full)
    for (uint j = 0u; j < RPY; ++j) {{
        sh_res[j] += simd_shuffle_down(sh_res[j], 4);
        sh_res[j] += simd_shuffle_down(sh_res[j], 2);
        sh_res[j] += simd_shuffle_down(sh_res[j], 1);
    }}
    if (k_lane == 0u) {{
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < RPY; ++j) {{
            if (j < rcnt) sh_tg[j][local_col] = bfloat(sh_res[j]);
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
        shared_combine = f"""
        const bfloat gate_val = {factor_expr};
        const bfloat gated_shared = bfloat(float(gate_val) * float(sh_tg[sg][lane]));
        const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));"""
    else:
        shared_compute = ""
        shared_combine = """
        const bfloat block_out = routed_value;"""

    source = f"""
    constexpr uint ROWS = {m}u;
    constexpr uint RPY = {rows_per_y}u;
    constexpr uint HIDDEN = {h}u;
    constexpr uint TOP_K = {tk}u;

    const uint tg = threadgroup_position_in_grid.x;
    const uint r0 = threadgroup_position_in_grid.y * RPY;
    const uint rcnt = min(RPY, ROWS - r0);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    {shared_compute}

    // Coalesced across lane 0..31 -> 32 consecutive columns (64B cache line) per simdgroup.
    const uint col = tg * 32u + lane;
    if (sg < rcnt) {{
        const uint r = r0 + sg;
        bfloat routed_value = bfloat(0.0f);
        for (uint first = 0u; first < min(TOP_K, 8u); ++first) {{
            bfloat part = bfloat(0.0f);
            for (uint slot = first; slot < TOP_K; slot += 8u) {{
                const uint pair = r * TOP_K + slot;
                const bfloat dv = down_buf[(size_t)pair * HIDDEN + col];
                const bfloat prod = bfloat(float(dv) * float(route_scores[pair]));
                part = bfloat(float(prod) + float(part));
            }}
            routed_value = (first == 0u) ? part : bfloat(float(part) + float(routed_value));
        }}
        {shared_combine}
        {write_code}
    }}
    """
    input_names = ["down_buf", "route_scores"]
    if has_shared:
        input_names.extend(["shared_h", "shared_w", "shared_s", "shared_b", "shared_factor"])
        if use_gate_table:
            input_names.append("gate_table")
    if has_residual:
        input_names.extend(["hyper", "inject"])
    tag = f"res{hc}" if has_residual else "blk"
    sh_tag = f"_si{si}_sb{sb}g{sg}{'_gt' if use_gate_table else ''}" if has_shared else "_nosh"
    kernel = mx.fast.metal_kernel(
        name=f"mtplx_moe_grouped_reduce_{tag}_m{m}_h{h}_k{tk}{sh_tag}" + kernel_suffix(dtype),
        input_names=input_names,
        output_names=["output"],
        header=specialize(header, dtype),
        source=specialize(source, dtype),
        ensure_row_contiguous=True,
    )
    return kernel, y_tiles


def reduce_shared_residual(
    down_buf: mx.array,
    route_scores: mx.array,
    shared_h: Optional[mx.array] = None,
    shared_down: Optional[tuple[mx.array, mx.array, mx.array]] = None,
    shared_factor: Optional[mx.array] = None,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    shared_bits: int = 8,
    shared_group: int = 64,
    gate_tbl: Optional[mx.array] = None,
) -> mx.array:
    """Exact ``col_reduce_small`` + optional inline ``shared_down`` + optional hyper residual."""

    rows, top_k, hidden = int(down_buf.shape[0]), int(down_buf.shape[1]), int(down_buf.shape[2])
    has_shared = shared_h is not None and shared_down is not None and shared_factor is not None
    shared_inter = int(shared_h.shape[-1]) if has_shared else 0
    dtype = down_buf.dtype
    has_residual = hyper is not None and inject is not None
    hc_count = int(inject.shape[-1]) if has_residual else 1
    use_gate_table = has_shared and gate_tbl is not None

    kernel, y_tiles = _reduce_shared_residual_kernel(
        rows, hidden, top_k,
        has_shared, shared_inter, int(shared_bits), int(shared_group),
        hc_count, has_residual, use_gate_table, dtype,
    )
    inputs: list[mx.array] = [down_buf, route_scores]
    if has_shared:
        inputs.extend([shared_h, *shared_down, shared_factor])
        if use_gate_table:
            inputs.append(gate_tbl)
    if has_residual:
        inputs.extend([hyper, inject])
        out_shape = (rows, hc_count * hidden)
    else:
        out_shape = (rows, hidden)

    (output,) = kernel(
        inputs=inputs,
        grid=((hidden // 32) * 256, y_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )
    return output.reshape(*hyper.shape) if has_residual else output


def _reduce_precomputed_shared_residual_sources(
    rows: int,
    hidden: int,
    top_k: int,
    has_shared_y: bool,
    hc_count: int,
    has_residual: bool,
    dtype: Any,
    *,
    down_buf_fp32: bool = False,
    has_shared_factor: bool = False,
    exact_col_reduce: bool = False,
) -> tuple[str, str, int, int, list[str], str]:
    """Generate ``(header, source, threads, y_tiles, input_names, name)``."""

    m, h, tk, hc = int(rows), int(hidden), int(top_k), int(hc_count)
    rows_per_y = m if m <= 8 else 4
    y_tiles = (m + rows_per_y - 1) // rows_per_y
    threads = rows_per_y * 32  # <= 256 (well under Apple7 704-thread cap)
    use_sf = bool(has_shared_y and has_shared_factor)
    if exact_col_reduce:
        if has_shared_y and use_sf:
            combine_code = """
    const bfloat gated_shared = bfloat(float(shared_factor[r]) * float(shared_y[(size_t)r * HIDDEN + col]));
    const bfloat block_out = bfloat(float(routed_value) + float(gated_shared));"""
        elif has_shared_y:
            combine_code = """
    const bfloat block_out = bfloat(float(routed_value) + float(shared_y[(size_t)r * HIDDEN + col]));"""
        else:
            combine_code = """
    const bfloat block_out = routed_value;"""
        reduce_body = f"""
    bfloat routed_value = bfloat(0.0f);
    for (uint first = 0u; first < min(TOP_K, 8u); ++first) {{
        bfloat part = bfloat(0.0f);
        for (uint slot = first; slot < TOP_K; slot += 8u) {{
            const uint pair = r * TOP_K + slot;
            const bfloat dv = bfloat(down_buf[(size_t)pair * HIDDEN + col]);
            const bfloat prod = bfloat(float(dv) * float(route_scores[pair]));
            part = bfloat(float(prod) + float(part));
        }}
        routed_value = (first == 0u) ? part : bfloat(float(part) + float(routed_value));
    }}{combine_code}"""
        if has_residual:
            write_code = f"""
    #pragma clang loop unroll(full)
    for (uint stream = 0u; stream < {hc}u; ++stream) {{
        const size_t h_idx = ((size_t)r * {hc}u + stream) * HIDDEN + col;
        const bfloat prod = bfloat(float(block_out) * float(inject[r * {hc}u + stream]));
        output[h_idx] = bfloat(float(hyper[h_idx]) + float(prod));
    }}"""
        else:
            write_code = """
    output[(size_t)r * HIDDEN + col] = block_out;"""
    else:
        if has_shared_y and use_sf:
            add_sh = "acc += float(shared_factor[r]) * float(shared_y[(size_t)r * HIDDEN + col]);"
        elif has_shared_y:
            add_sh = "acc += float(shared_y[(size_t)r * HIDDEN + col]);"
        else:
            add_sh = ""
        reduce_body = f"""
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (uint slot = 0u; slot < TOP_K; ++slot) {{
        const uint pair = r * TOP_K + slot;
        acc = fma(float(down_buf[(size_t)pair * HIDDEN + col]), float(route_scores[pair]), acc);
    }}
    {add_sh}
    const bfloat block_out = bfloat(acc);"""
        if has_residual:
            write_code = f"""
    #pragma clang loop unroll(full)
    for (uint stream = 0u; stream < {hc}u; ++stream) {{
        const size_t h_idx = ((size_t)r * {hc}u + stream) * HIDDEN + col;
        const float prod = float(block_out) * float(inject[r * {hc}u + stream]);
        output[h_idx] = bfloat(float(hyper[h_idx]) + prod);
    }}"""
        else:
            write_code = """
    output[(size_t)r * HIDDEN + col] = block_out;"""

    source = f"""
    constexpr uint ROWS = {m}u;
    constexpr uint RPY = {rows_per_y}u;
    constexpr uint HIDDEN = {h}u;
    constexpr uint TOP_K = {tk}u;

    const uint col = threadgroup_position_in_grid.x * 32u + thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.y * RPY + simdgroup_index_in_threadgroup;
    if (r >= ROWS) return;
    {reduce_body}
    {write_code}
    """
    input_names = ["down_buf", "route_scores"]
    if has_shared_y:
        input_names.append("shared_y")
        if use_sf:
            input_names.append("shared_factor")
    if has_residual:
        input_names.extend(["hyper", "inject"])
    tag = f"res{hc}" if has_residual else "blk"
    sh_tag = ("shyg" if use_sf else "shy") if has_shared_y else "nosh"
    db_tag = "_dbf32" if down_buf_fp32 else ""
    ex_tag = "_exact" if exact_col_reduce else ""
    name = f"mtplx_moe_snax_reduce_{tag}_{sh_tag}{db_tag}{ex_tag}_m{m}_h{h}_k{tk}" + kernel_suffix(dtype)
    return specialize(_COMMON_HEADER, dtype), specialize(source, dtype), threads, y_tiles, input_names, name


def reduce_precomputed_standalone_metal(
    rows: int,
    hidden: int,
    top_k: int,
    *,
    has_shared_y: bool = True,
    has_shared_factor: bool = True,
    hc_count: int = 4,
    has_residual: bool = True,
    dtype: Any = mx.bfloat16,
    down_buf_fp32: bool = False,
    exact_col_reduce: bool = True,
) -> tuple[str, int]:
    """Emit ``(metal_source, threads)`` for ``reduce_precomputed_shared_residual``."""

    dtype = check_stream_dtype(dtype, "moe_grouped_verify")
    header, body, threads, _yt, input_names, _name = _reduce_precomputed_shared_residual_sources(
        rows,
        hidden,
        top_k,
        has_shared_y,
        hc_count,
        has_residual,
        dtype,
        down_buf_fp32=down_buf_fp32,
        has_shared_factor=has_shared_factor,
        exact_col_reduce=exact_col_reduce,
    )
    st = "bfloat" if dtype == mx.bfloat16 else "half"
    db_t = "float" if down_buf_fp32 else st
    sf_space = "constant" if int(rows) < 8 else "device"
    type_map = {
        "down_buf": f"const device {db_t}*",
        "route_scores": f"const device {st}*",
        "shared_y": f"const device {st}*",
        "shared_factor": f"const {sf_space} {st}*",
        "hyper": f"const device {st}*",
        "inject": f"const device {st}*",
    }
    params = [f"    {type_map[nm]} {nm} [[buffer({i})]]" for i, nm in enumerate(input_names)]
    params.append(f"    device {st}* output [[buffer({len(input_names)})]]")
    params.extend(
        [
            "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]",
            "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]",
            "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]",
        ]
    )
    full = (
        f"{header}\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        "void mtplx_moe_reduce_precomputed_check(\n"
        + ",\n".join(params)
        + "\n) {\n"
        + body
        + "\n}\n"
    )
    return full, threads


@lru_cache(maxsize=128)
def _reduce_precomputed_shared_residual_kernel(
    rows: int,
    hidden: int,
    top_k: int,
    has_shared_y: bool,
    hc_count: int,
    has_residual: bool,
    dtype: Any,
    down_buf_fp32: bool = False,
    has_shared_factor: bool = False,
    exact_col_reduce: bool = False,
):
    """Lightweight reduction of ``down_buf [M, K, H]`` + optional ``shared_y`` + HC residual."""

    header, source, threads, y_tiles, input_names, name = _reduce_precomputed_shared_residual_sources(
        rows,
        hidden,
        top_k,
        has_shared_y,
        hc_count,
        has_residual,
        dtype,
        down_buf_fp32=down_buf_fp32,
        has_shared_factor=has_shared_factor,
        exact_col_reduce=exact_col_reduce,
    )
    kernel = mx.fast.metal_kernel(
        name=name,
        input_names=input_names,
        output_names=["output"],
        header=header,
        source=source,
        ensure_row_contiguous=True,
    )
    return kernel, threads, y_tiles


def reduce_precomputed_shared_residual(
    down_buf: mx.array,
    route_scores: mx.array,
    shared_y: Optional[mx.array] = None,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    shared_factor: Optional[mx.array] = None,
    out_dtype: Optional[Any] = None,
    exact_col_reduce: bool = False,
) -> mx.array:
    """Weighted combine of ``down_buf [M, K, H]`` with precomputed ``shared_y`` + HC residual.

    Accepts ``float32`` ``down_buf`` (preserving full precision before summing
    across ``K`` experts) as well as stream-dtype ``bfloat16``/``float16``.
    When ``shared_factor`` is provided alongside ``shared_y``, applies the
    per-row gate factor inline without an extra dispatch.
    """

    rows, top_k, hidden = int(down_buf.shape[0]), int(down_buf.shape[1]), int(down_buf.shape[2])
    down_buf_fp32 = down_buf.dtype == mx.float32
    if out_dtype is not None:
        dtype = out_dtype
    elif down_buf_fp32:
        if shared_y is not None:
            dtype = shared_y.dtype
        elif hyper is not None:
            dtype = hyper.dtype
        else:
            dtype = route_scores.dtype
    else:
        dtype = down_buf.dtype
    has_shared_y = shared_y is not None
    has_shared_factor = bool(has_shared_y and shared_factor is not None)
    has_residual = hyper is not None and inject is not None
    hc_count = int(inject.shape[-1]) if has_residual else 1
    kernel, threads, y_tiles = _reduce_precomputed_shared_residual_kernel(
        rows, hidden, top_k, has_shared_y, hc_count, has_residual, dtype,
        down_buf_fp32=down_buf_fp32,
        has_shared_factor=has_shared_factor,
        exact_col_reduce=bool(exact_col_reduce),
    )
    inputs: list[mx.array] = [down_buf, route_scores]
    if has_shared_y:
        assert shared_y is not None
        inputs.append(shared_y)
        if has_shared_factor:
            assert shared_factor is not None
            inputs.append(shared_factor)
    if has_residual:
        assert hyper is not None and inject is not None
        inputs.extend([hyper, inject])
        out_shape = (rows, hc_count * hidden)
    else:
        out_shape = (rows, hidden)
    (output,) = kernel(
        inputs=inputs,
        grid=((hidden // 32) * threads, y_tiles, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[dtype],
    )
    return output.reshape(*hyper.shape) if has_residual else output


# ---------------------------------------------------------------------------
# High-level forward, stock oracle, install, and serves APIs
# ---------------------------------------------------------------------------


def _fused_down_max_m(
    packing: GroupedMoePacking,
    *,
    gpu_cores: Optional[int] = None,
) -> int:
    """Upper row width ``M`` that prefers single-launch ``fused_routed_down_shared``.

    On 80-core dual-die hardware, single-launch ``fused_routed_down_shared``
    stays faster through ``M <= 16`` on 4-bit packs and ``M <= 12`` on 8-bit
    packs (switching to 2-launch coalesced ``grouped_routed_down`` at
    ``M >= 13`` on 8-bit); M5 Max and M1-M4 keep the exact ``M <= 10``
    crossover unchanged.  Both thresholds are
    env-tunable via ``MTPLX_MOE_GROUPED_FUSED_MAX_M`` and
    ``MTPLX_MOE_GROUPED_FUSED_MAX_M_Q8``.
    """
    is_q8 = int(packing.eff_routed_down_bits) >= 8
    if is_q8:
        raw_q8 = (os.environ.get("MTPLX_MOE_GROUPED_FUSED_MAX_M_Q8") or "").strip()
        if raw_q8:
            try:
                return max(0, int(raw_q8))
            except ValueError:
                pass
    raw = (os.environ.get("MTPLX_MOE_GROUPED_FUSED_MAX_M") or "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    if _is_dual_die_80c(gpu_cores):
        # Measured on 80-core dual-die Apple Silicon (1.2 TB/s):
        # - 4-bit: 1-launch fused_routed_down_shared beats 2-launch grouped through M=16 (-1.3 to -1.5 ms/48L).
        # - 8-bit: 1-launch fused beats 2-launch grouped through M=12 (-0.47 ms at M=9); grouped wins at M>=13.
        return 12 if is_q8 else 16
    return 10


def _resolve_down_mode(
    down_mode: str,
    rows: int,
    packing: GroupedMoePacking,
    geom: GroupedMoeGeometry,
    dtype: Any,
    has_residual: bool,
    *,
    gpu_cores: Optional[int] = None,
) -> str:
    """Select ``"fused"`` (1-launch) or ``"grouped"`` (2-launch coalesced) for down + combine."""

    mode = str(down_mode).lower()
    if mode not in ("auto", "fused", "hybrid", "grouped"):
        raise ValueError(f"moe_grouped_verify: invalid down_mode={down_mode!r}")
    if mode == "grouped":
        return "grouped"
    if mode in ("fused", "hybrid"):
        return "fused"
    if int(rows) > 16:
        return "grouped"
    if int(rows) <= _fused_down_max_m(packing, gpu_cores=gpu_cores):
        return "fused"
    return "grouped"


def _stock_shared_fallback(block: Any, x: mx.array, context: Optional[str]) -> Optional[mx.array]:
    """Compute stock shared expert output when ``packing.has_shared`` is False."""

    shared = getattr(block, "shared_expert", None)
    if shared is None:
        return None
    shared_out = shared(x)
    s_gate = getattr(block, "shared_expert_gate", None)
    if s_gate is None:
        return shared_out
    if context is None:
        context = launch_cuts.call_context() or launch_cuts.COMPILED
    if context != launch_cuts.EAGER_PLAIN:
        from mtplx.attention_math import attention_gate

        return attention_gate(shared_out, s_gate(x))
    return mx.sigmoid(s_gate(x)) * shared_out


def forward(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    context: Optional[str] = None,
    down_mode: str = "auto",
    use_one_expert_view: bool = True,
    allow_staged_nax: bool = True,
    force_staged_nax: bool = False,
    allow_wide_fused_route: Optional[bool] = None,
    live_rows: Optional[mx.array] = None,
) -> mx.array:
    """Run an MoE block (plus optional hyper-connection residual write).

    ``live_rows``: an int32 for each row, 0 for one that does not count. It reads no experts and gets zero from
    them; every bit of the others stays. Where that is not served all rows are computed.

    - ``M <= 3`` (with ``E % 128 == 0, E <= 512``): **3 Metal launches**
      (``route_logits`` -> ``folded_route_glu_shared`` -> ``fused_routed_down_shared``).
    - ``4 <= M <= 10``: **4 Metal launches**
      (``route_logits`` -> ``route_tail_grouped`` -> ``grouped_routed_glu_shared``
      -> ``fused_routed_down_shared``).
    - ``11 <= M <= 16`` (or ``down_mode="grouped"``): **5 Metal launches**
      (coalesced ``grouped_routed_down`` + ``reduce_shared_residual``).
    - Clean fallback when ``shared_expert`` is absent or quantized differently.
    """

    hc_override = int(inject.shape[-1]) if (hyper is not None and inject is not None) else None
    geom = geometry_of(block, hc_count=hc_override)
    packing = packing_of(block)
    dtype = x.dtype
    rows = int(x.size // geom.hidden)
    flat_x = x.reshape(rows, geom.hidden)
    silu_tbl, gate_tbl = _tables_for_context(dtype, context)

    router_pack = (block.gate.weight, block.gate.scales, block.gate.biases)
    rgu_pack, rdown_pack = _cached_routed_views(block, use_one_expert_view=use_one_expert_view)
    rgu_signs = (
        getattr(block.switch_mlp, "gu_hadamard_in_signs", None)
        if packing.routed_h32
        else None
    )
    rdown_signs = (
        getattr(block.switch_mlp.down_proj, "hadamard_in_signs", None)
        if packing.routed_down_h32
        else None
    )

    # An M1 or M2 runs the rows of the router and the shared expert one by one, and the fused launches add them in the
    # order every library uses from M3 on.  There both are the library's own calls (``one_read_rows`` lets them share a
    # read), beside the routed launches, whose pairs it runs one by one on every Mac: every bit stays the library's.
    row_by_row = 1 < rows <= 16 and not packing.has_lut4 and one_read_rows.library_repeats_reads()
    if row_by_row:
        packing = packing._replace(has_shared=False)
    has_shared = bool(packing.has_shared)
    has_unfused_shared = (not has_shared) and (getattr(block, "shared_expert", None) is not None)
    if has_shared:
        shared = block.shared_expert
        sgate_pack: Optional[tuple[mx.array, mx.array, mx.array]] = (
            block.shared_expert_gate.weight,
            block.shared_expert_gate.scales,
            block.shared_expert_gate.biases,
        )
        sgu_pack: Optional[tuple[mx.array, mx.array, mx.array]] = (
            shared.gu_weight,
            shared.gu_scales,
            shared.gu_biases,
        )
        sdown_pack: Optional[tuple[mx.array, mx.array, mx.array]] = (
            shared.down_proj.weight,
            shared.down_proj.scales,
            shared.down_proj.biases,
        )
        smode_gu = getattr(shared, "_mtplx_smode_q4_gu_pack", None)
        smode_dn = getattr(shared, "_mtplx_smode_q4_down_pack", None)
        if smode_gu is not None and smode_dn is not None:
            from mtplx.kernels.nax_verify_qmm import smode_nax_verify_active

            if smode_nax_verify_active():
                sgu_pack = (smode_gu[0], smode_gu[1], smode_gu[2])
                sdown_pack = (smode_dn[0], smode_dn[1], smode_dn[2])
                q4_gs = int(smode_gu[3])
                packing = packing._replace(shared_bits=4, shared_group=q4_gs)
    else:
        sgate_pack = None
        sgu_pack = None
        sdown_pack = None

    has_residual = hyper is not None and inject is not None
    # Optional runtime-gated macOS 27 single-dispatch persistent MoE fast path.
    # Strictly OFF by default (MTPLX_MOE_PERSISTENT_M27=0; checked inside
    # persistent_moe_available). Note: moe_persistent_m27 is affine-only (no
    # lut4_lm kernel yet), so keep the not-has_lut4 guard here; lut4_lm runs
    # via indirect staged NAX below.
    if (
        down_mode == "auto"
        and not has_unfused_shared
        and not packing.has_lut4
        and _m27.persistent_moe_available(
            geom.hidden,
            geom.inter,
            geom.num_experts,
            geom.top_k,
            rows=rows,
            routed_bits=packing.routed_bits,
            routed_group=packing.routed_group,
            routed_down_bits=packing.eff_routed_down_bits,
            routed_down_group=packing.eff_routed_down_group,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
            shared_inter=geom.shared_inter,
            router_bits=packing.router_bits,
            router_group=packing.router_group,
            shared_gate_bits=packing.eff_shared_gate_bits,
            shared_gate_group=packing.eff_shared_gate_group,
            has_shared=has_shared,
            hc_count=geom.hc_count,
            dtype=dtype,
        )
    ):
        out = _m27.forward_tensors(
            flat_x,
            router_pack,
            rgu_pack,
            rdown_pack,
            silu_tbl,
            num_experts=geom.num_experts,
            top_k=geom.top_k,
            inter=geom.inter,
            norm_topk=geom.norm_topk_prob,
            routed_bits=packing.routed_bits,
            routed_group=packing.routed_group,
            routed_down_bits=packing.eff_routed_down_bits,
            routed_down_group=packing.eff_routed_down_group,
            router_bits=packing.router_bits,
            router_group=packing.router_group,
            sgate_pack=sgate_pack if has_shared else None,
            sgu_pack=sgu_pack if has_shared else None,
            sdn_pack=sdown_pack if has_shared else None,
            gate_tbl=gate_tbl if has_shared else None,
            shared_inter=geom.shared_inter if has_shared else 0,
            shared_bits=packing.shared_bits,
            shared_group=packing.shared_group,
            shared_gate_bits=packing.eff_shared_gate_bits,
            shared_gate_group=packing.eff_shared_gate_group,
            hyper=hyper if has_residual else None,
            inject=inject if has_residual else None,
        )
        launch_cuts.engaged(CUT)
        return out if has_residual else out.reshape(*x.shape)

    # When falling back to a separate stock shared expert, fuse residual after adding shared_y.
    fuse_res_in_down = has_residual and not has_unfused_shared
    chosen = getattr(block, _DOWN_MODE_ATTR, None) if down_mode == "auto" else None
    resolved = _resolve_down_mode(
        chosen or down_mode, rows, packing, geom, dtype, fuse_res_in_down
    )
    if live_rows is not None and not (resolved == "fused" and serves_live_rows(rows, geom.num_experts, geom.top_k)):
        live_rows = None

    # Staged-dequant Metal 4 NAX MoE verify path (Class C on Apple10/M5+ NAX):
    # - S-Mode: M >= moe_staged_nax.min_rows() (default 5)
    # - Lossless: high-batch concurrency M >= LOSSLESS_STAGED_NAX_MIN_ROWS (17..64),
    #   using FP32-accumulated NAX gate+up and down (use_int8_nax=False) only when
    #   install()/extend() recorded an explicit passing per-width verification verdict.
    # - M <= 16 Lossless (solo B=1 / B=4 / narrow MTP) stays untouched on the exact
    #   Class-A fused grouped-verify path; M1-M4 / non-NAX stay on scalar SIMT.
    _snax = _staged_nax()
    _snax_min_rows = _snax.min_rows()
    _lossless_wide_nax = (
        rows >= LOSSLESS_STAGED_NAX_MIN_ROWS
        and _snax.enabled(smode=True)
    )
    _use_snax = False
    if (
        allow_staged_nax
        and rows >= _snax_min_rows
        and down_mode == "auto"
        and (force_staged_nax or _staged_nax_serves_row(block, rows))
        and not has_unfused_shared
    ):
        if (
            (force_staged_nax and _snax.available())
            or _snax.enabled()
            or _lossless_wide_nax
        ) and _snax.serves(
            rows,
            geom.hidden,
            geom.inter,
            geom.top_k,
            routed_mode=packing.routed_mode,
            routed_bits=packing.routed_bits,
            routed_group=packing.routed_group,
            down_mode=packing.eff_routed_down_mode,
            down_bits=packing.eff_routed_down_bits,
            down_group=packing.eff_routed_down_group,
            dtype=dtype,
        ):
            _use_snax = True

    if _use_snax:
        snax_wide_fused = True if allow_wide_fused_route is None else bool(allow_wide_fused_route)
        need_in_h32 = bool(packing.routed_mode == "lut4_lm" and packing.routed_h32)
        shared_h = None
        # Launch 1: router logits + shared gate + shared gate/up/SwiGLU (+ fused FWHT-32 x_rot).
        if has_shared and sgate_pack is not None and sgu_pack is not None and geom.shared_inter > 0:
            if need_in_h32:
                logits, shared_logits, shared_h, x_in = route_logits_shared_prerotate(
                    flat_x,
                    router_pack,
                    sgate_pack,
                    sgu_pack,
                    silu_tbl,
                    rgu_signs,
                    packing=packing,
                    geom=geom,
                    allow_wide_fused=snax_wide_fused,
                )
            else:
                logits, shared_logits, shared_h = route_logits_shared(
                    flat_x,
                    router_pack,
                    sgate_pack,
                    sgu_pack,
                    silu_tbl,
                    packing=packing,
                    geom=geom,
                    allow_wide_fused=snax_wide_fused,
                )
                x_in = flat_x
        else:
            if need_in_h32:
                logits, shared_logits, x_in = route_logits_prerotate(
                    flat_x,
                    router_pack,
                    sgate_pack,
                    rgu_signs,
                    packing=packing,
                    geom=geom,
                    allow_wide_fused=snax_wide_fused,
                )
            else:
                logits, shared_logits = route_logits(
                    flat_x,
                    router_pack,
                    sgate_pack,
                    packing=packing,
                    geom=geom,
                    allow_wide_fused=snax_wide_fused,
                )
                x_in = flat_x
            if has_shared and sgu_pack is not None:
                s_gu = mx.quantized_matmul(
                    flat_x,
                    sgu_pack[0],
                    sgu_pack[1],
                    sgu_pack[2],
                    transpose=True,
                    group_size=packing.shared_group,
                    bits=packing.shared_bits,
                )
                sg_part, su_part = mx.split(s_gu, 2, axis=-1)
                sg_f = sg_part.astype(mx.float32)
                shared_h = ((sg_f * mx.sigmoid(sg_f)) * su_part.astype(mx.float32)).astype(dtype)

        gu_col_tiles = _snax.gate_up_col_tiles(geom.inter)
        dn_col_tiles = _snax.down_col_tiles(geom.hidden)
        shared_y_needs_factor = False
        if rows <= 16:
            # Launch 2: route tail + CSR + 24-byte MtplxMoeIndirectGrid (+ overlapped shared_down on idle cores).
            expert_ids, route_scores, shared_factor, groups, shared_y = route_tail_grouped_with_shared_down(
                logits,
                shared_logits,
                gate_tbl if has_shared else None,
                shared_h if has_shared else None,
                sdown_pack if has_shared else None,
                top_k=geom.top_k,
                norm_topk_prob=geom.norm_topk_prob,
                col_tiles_gu=gu_col_tiles,
                col_tiles_dn=dn_col_tiles,
                hidden=geom.hidden,
                shared_bits=packing.shared_bits,
                shared_group=packing.shared_group,
            )
        else:
            # Wide M = 17..64: bitmask CSR + indirect_grid in 1 launch, and 1x-weight-read
            # quantized_matmul for shared_down (gated inline during final reduce).
            expert_ids, route_scores, shared_factor, groups = route_tail_grouped(
                logits,
                shared_logits,
                gate_tbl if has_shared else None,
                top_k=geom.top_k,
                norm_topk_prob=geom.norm_topk_prob,
                col_tiles_gu=gu_col_tiles,
                col_tiles_dn=dn_col_tiles,
            )
            if has_shared and shared_h is not None and sdown_pack is not None:
                shared_y = mx.quantized_matmul(
                    shared_h,
                    sdown_pack[0],
                    sdown_pack[1],
                    sdown_pack[2],
                    transpose=True,
                    group_size=packing.shared_group,
                    bits=packing.shared_bits,
                )
                shared_y_needs_factor = True
            else:
                shared_y = None
        cm = 2
        dn_is_bf16_aff8 = (
            dtype == mx.bfloat16
            and packing.eff_routed_down_mode == "affine"
            and packing.eff_routed_down_bits == 8
        )
        h_out_dtype = mx.bfloat16 if dn_is_bf16_aff8 else x_in.dtype
        # Launch 3: indirect device-A gate+up+SwiGLU (+ optional inline out_h32).
        h_grouped = _snax.moe_staged_nax_gate_up_glu(
            x_in,
            rgu_pack[0],
            rgu_pack[1],
            rgu_pack[2],
            groups.unique_experts,
            groups.pair_offsets,
            groups.pair_indices,
            groups.num_unique,
            top_k=geom.top_k,
            inter=geom.inter,
            mode=packing.routed_mode,
            bits=packing.routed_bits,
            group_size=packing.routed_group,
            out_h32=bool(packing.eff_routed_down_mode == "lut4_lm" and packing.routed_down_h32),
            out_h32_signs=rdown_signs if packing.eff_routed_down_mode == "lut4_lm" else None,
            column_max_rows=cm,
            out_dtype=h_out_dtype,
            indirect_grid=groups.indirect_grid,
        )
        can_use_precomputed = (not has_shared) or (shared_y is not None)
        can_use_fused_down = (
            can_use_precomputed
            and (not shared_y_needs_factor)
            and rows <= min(_snax.fused_down_max_rows(), _snax.DOWN_FUSED_MAX_ROWS)
            and (rows * geom.top_k) <= _snax.DOWN_FUSED_MAX_PAIRS
        )
        if can_use_fused_down:
            # Launch 4 (final, 4L/layer total): single-launch deterministic FP32
            # weighted down projection + optional shared_y + optional HC residual.
            # Eliminates the 5th reduce launch and intermediate BF16 down_buf rounding.
            out = _snax.moe_staged_nax_down_fused(
                h_grouped,
                rdown_pack[0],
                rdown_pack[1],
                rdown_pack[2],
                groups.unique_experts,
                groups.pair_offsets,
                groups.pair_indices,
                groups.num_unique,
                route_scores,
                shared_y=shared_y if has_shared else None,
                hyper=hyper if fuse_res_in_down else None,
                inject=inject if fuse_res_in_down else None,
                rows=rows,
                top_k=geom.top_k,
                hidden=geom.hidden,
                mode=packing.eff_routed_down_mode,
                bits=packing.eff_routed_down_bits,
                group_size=packing.eff_routed_down_group,
                out_dtype=dtype,
                column_max_rows=cm,
            )
        elif can_use_precomputed:
            # Launch 4: indirect device-A grouped down projection in exact FP32
            # (M >= 9; avoids intermediate BF16 down_buf truncation before K-way sum).
            down_buf = _snax.moe_staged_nax_down(
                h_grouped,
                rdown_pack[0],
                rdown_pack[1],
                rdown_pack[2],
                groups.unique_experts,
                groups.pair_offsets,
                groups.pair_indices,
                groups.num_unique,
                route_scores,
                rows=rows,
                top_k=geom.top_k,
                hidden=geom.hidden,
                mode=packing.eff_routed_down_mode,
                bits=packing.eff_routed_down_bits,
                group_size=packing.eff_routed_down_group,
                out_dtype=mx.float32,
                accumulate="grouped_buf",
                use_int8_nax=False,
                column_max_rows=cm,
                indirect_grid=groups.indirect_grid,
            )
            # Launch 5: lightweight FP32 weighted combine (+ precomputed shared_y + HC residual).
            out = reduce_precomputed_shared_residual(
                down_buf,
                route_scores,
                shared_y if has_shared else None,
                hyper if fuse_res_in_down else None,
                inject if fuse_res_in_down else None,
                shared_factor=(shared_factor if (has_shared and shared_y_needs_factor) else None),
                out_dtype=dtype,
            )
        else:
            # Rare fallback when num_experts % 128 != 0 prevented fused shared_down.
            down_buf = _snax.moe_staged_nax_down(
                h_grouped,
                rdown_pack[0],
                rdown_pack[1],
                rdown_pack[2],
                groups.unique_experts,
                groups.pair_offsets,
                groups.pair_indices,
                groups.num_unique,
                route_scores,
                rows=rows,
                top_k=geom.top_k,
                hidden=geom.hidden,
                mode=packing.eff_routed_down_mode,
                bits=packing.eff_routed_down_bits,
                group_size=packing.eff_routed_down_group,
                out_dtype=dtype,
                accumulate="grouped_buf",
                use_int8_nax=False,
                column_max_rows=cm,
                indirect_grid=groups.indirect_grid,
            )
            out = reduce_shared_residual(
                down_buf,
                route_scores,
                shared_h,
                sdown_pack,
                shared_factor,
                hyper if fuse_res_in_down else None,
                inject if fuse_res_in_down else None,
                shared_bits=packing.shared_bits,
                shared_group=packing.shared_group,
            )
        launch_cuts.engaged(CUT)
        launch_cuts.engaged("moe_staged_nax")
        return out if has_residual else out.reshape(*x.shape)

    # Wide exact lossless path (M = 17..64, Q4 + Q8 affine + lut4_lm, BF16 + FP16):
    # - 1x weight-read mx.quantized_matmul for router + shared gate/up/down
    # - single-TG bitmask CSR route_tail emitting indirect_grid[6]
    # - indirect coalesced grouped_routed_glu + grouped_routed_down firing ONLY active experts
    # - exact stride-8 col_reduce_small + inline gated shared_y + HC residual
    if rows > 16:
        wide_fused_route = (
            _wide_fused_route_serves_row(block, rows)
            if allow_wide_fused_route is None
            else bool(allow_wide_fused_route)
        )
        if has_shared and sgate_pack is not None and sgu_pack is not None and geom.shared_inter > 0:
            logits, shared_logits, shared_h = route_logits_shared(
                flat_x,
                router_pack,
                sgate_pack,
                sgu_pack,
                silu_tbl,
                packing=packing,
                geom=geom,
                allow_wide_fused=wide_fused_route,
            )
        else:
            logits, shared_logits = route_logits(
                flat_x,
                router_pack,
                sgate_pack,
                packing=packing,
                geom=geom,
                allow_wide_fused=wide_fused_route,
            )
            shared_h = None

        use_sp = _m27.single_pass_gu_enabled()
        gu_col_tiles = grouped_glu_col_tiles(geom.inter, single_pass_gu=use_sp)
        dn_col_tiles = grouped_down_col_tiles(geom.hidden)
        expert_ids, route_scores, shared_factor, groups = route_tail_grouped(
            logits,
            shared_logits,
            gate_tbl if has_shared else None,
            top_k=geom.top_k,
            norm_topk_prob=geom.norm_topk_prob,
            col_tiles_gu=gu_col_tiles,
            col_tiles_dn=dn_col_tiles,
        )
        routed_h = grouped_routed_glu(
            flat_x,
            rgu_pack[0],
            rgu_pack[1],
            rgu_pack[2],
            groups,
            top_k=geom.top_k,
            bits=packing.routed_bits,
            group_size=packing.routed_group,
            routed_mode=packing.routed_mode,
            routed_h32=packing.routed_h32,
            signs=rgu_signs,
            silu_tbl=silu_tbl,
            use_one_expert_view=False,
            single_pass_gu=use_sp,
            indirect_grid=groups.indirect_grid,
        )
        if resolved == "fused":
            out = fused_routed_down_shared(
                routed_h,
                rdown_pack,
                expert_ids,
                route_scores,
                shared_h if has_shared else None,
                sdown_pack if has_shared else None,
                shared_factor if has_shared else None,
                hyper if fuse_res_in_down else None,
                inject if fuse_res_in_down else None,
                routed_bits=packing.eff_routed_down_bits,
                routed_group=packing.eff_routed_down_group,
                routed_mode=packing.eff_routed_down_mode,
                routed_h32=packing.routed_down_h32,
                routed_signs=rdown_signs,
                shared_bits=packing.shared_bits,
                shared_group=packing.shared_group,
                use_one_expert_view=False,
            )
        else:
            shared_y = (
                mx.quantized_matmul(
                    shared_h,
                    sdown_pack[0],
                    sdown_pack[1],
                    sdown_pack[2],
                    transpose=True,
                    group_size=packing.shared_group,
                    bits=packing.shared_bits,
                )
                if (has_shared and shared_h is not None and sdown_pack is not None)
                else None
            )
            down_buf = grouped_routed_down(
                routed_h,
                *rdown_pack,
                groups,
                bits=packing.eff_routed_down_bits,
                group_size=packing.eff_routed_down_group,
                routed_mode=packing.eff_routed_down_mode,
                routed_h32=packing.routed_down_h32,
                signs=rdown_signs,
                use_one_expert_view=False,
                indirect_grid=groups.indirect_grid,
            )
            out = reduce_precomputed_shared_residual(
                down_buf,
                route_scores,
                shared_y if has_shared else None,
                hyper if fuse_res_in_down else None,
                inject if fuse_res_in_down else None,
                shared_factor=shared_factor if has_shared else None,
                out_dtype=dtype,
                exact_col_reduce=True,
            )
    else:
        # Launch 1: high-occupancy router logits (+ optional shared_expert_gate logit).
        if row_by_row:
            logits, shared_logits = block.gate(flat_x), None
        else:
            logits, shared_logits = route_logits(
                flat_x, router_pack, sgate_pack, packing=packing, geom=geom
            )

        # Narrow widths M <= 3 in fused mode: fold per-row softmax + top-k directly into gate+up!
        groups: Optional[ExpertGroups] = None
        if resolved == "fused" and can_fold_route(rows, geom.num_experts):
            routed_h, expert_ids, route_scores, shared_h, shared_factor = folded_route_glu_shared(
                flat_x,
                logits,
                rgu_pack,
                shared_logits,
                sgu_pack,
                silu_tbl,
                gate_tbl if has_shared else None,
                top_k=geom.top_k,
                norm_topk_prob=geom.norm_topk_prob,
                routed_bits=packing.routed_bits,
                routed_group=packing.routed_group,
                routed_mode=packing.routed_mode,
                routed_h32=packing.routed_h32,
                routed_signs=rgu_signs,
                shared_bits=packing.shared_bits,
                shared_group=packing.shared_group,
                use_one_expert_view=False,  # already viewed via _cached_routed_views
            )
        else:
            # Launch 2: single-TG fused softmax + top-K + renorm + shared gate + CSR grouping.
            expert_ids, route_scores, shared_factor, groups = route_tail_grouped(
                logits,
                shared_logits,
                gate_tbl if has_shared else None,
                top_k=geom.top_k,
                norm_topk_prob=geom.norm_topk_prob,
                live_rows=live_rows,
            )
            # Launch 3: coalesced paired routed gate/up + SwiGLU + appended shared expert TGs.
            routed_h, shared_h = grouped_routed_glu_shared(
                flat_x,
                rgu_pack,
                groups,
                sgu_pack,
                top_k=geom.top_k,
                routed_bits=packing.routed_bits,
                routed_group=packing.routed_group,
                routed_mode=packing.routed_mode,
                routed_h32=packing.routed_h32,
                routed_signs=rgu_signs,
                shared_bits=packing.shared_bits,
                shared_group=packing.shared_group,
                silu_tbl=silu_tbl,
                use_one_expert_view=False,  # already viewed via _cached_routed_views
            )

        if resolved == "fused":
            # Launch 3 (M <= 3) or Launch 4 (M >= 4): single-launch down + shared + combine + residual.
            out = fused_routed_down_shared(
                routed_h,
                rdown_pack,
                expert_ids,
                route_scores,
                shared_h if has_shared else None,
                sdown_pack if has_shared else None,
                shared_factor if has_shared else None,
                hyper if fuse_res_in_down else None,
                inject if fuse_res_in_down else None,
                routed_bits=packing.eff_routed_down_bits,
                routed_group=packing.eff_routed_down_group,
                routed_mode=packing.eff_routed_down_mode,
                routed_h32=packing.routed_down_h32,
                routed_signs=rdown_signs,
                shared_bits=packing.shared_bits,
                shared_group=packing.shared_group,
                use_one_expert_view=False,  # already viewed via _cached_routed_views
                live_rows=live_rows,
            )
        else:
            assert groups is not None
            down_buf = grouped_routed_down(
                routed_h,
                *rdown_pack,
                groups,
                bits=packing.eff_routed_down_bits,
                group_size=packing.eff_routed_down_group,
                routed_mode=packing.eff_routed_down_mode,
                routed_h32=packing.routed_down_h32,
                signs=rdown_signs,
                use_one_expert_view=False,
            )
            out = reduce_shared_residual(
                down_buf,
                route_scores,
                shared_h if has_shared else None,
                sdown_pack if has_shared else None,
                shared_factor if has_shared else None,
                hyper if fuse_res_in_down else None,
                inject if fuse_res_in_down else None,
                shared_bits=packing.shared_bits,
                shared_group=packing.shared_group,
            )

    if has_unfused_shared:
        shared_y = _stock_shared_fallback(block, x, context)
        if has_residual:
            launch_cuts.engaged(CUT)
            return _stage3_k.bind_add_residual(
                rows=rows, hidden=geom.hidden, hc_count=geom.hc_count
            )(out, shared_y, hyper, inject)
        block_out = out.reshape(*x.shape) + shared_y
        launch_cuts.engaged(CUT)
        return block_out

    launch_cuts.engaged(CUT)
    return out if has_residual else out.reshape(*x.shape)


def _fwht32_pre_f32(x: mx.array, signs: Optional[mx.array]) -> mx.array:
    """Exact float32 block-32 orthonormal Sylvester WHT with pre-signs (for self-check only)."""

    import math

    y = x.astype(mx.float32)
    if signs is not None:
        y = y * signs.astype(mx.float32)
    dim = int(y.shape[-1])
    lead = y.shape[:-1]
    nb = dim // 32
    y = y.reshape(*lead, nb, 32)
    stride = 1
    while stride < 32:
        y = y.reshape(*lead, nb, 32 // (2 * stride), 2, stride)
        left, right = y[..., 0, :], y[..., 1, :]
        y = mx.stack([left + right, left - right], axis=-2).reshape(*lead, nb, 32)
        stride *= 2
    return y.reshape(x.shape) * (1.0 / math.sqrt(32.0))


def _dequant_lm4_subset_f32(
    lut4_w: mx.array, scales: mx.array, group_size: int
) -> mx.array:
    """Exact float32 dequantizer for ``lut4_lm`` subset ``[U, out, in//8]``."""

    mag = mx.array(LM4_MAG_EXACT, dtype=mx.float16).astype(mx.float32)
    lut = mx.concatenate([mag, -mag], axis=0)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    codes = ((lut4_w[..., None] >> shifts) & mx.array(0xF, dtype=mx.uint32)).astype(mx.int32)
    lead = lut4_w.shape[:-1]
    k = int(lut4_w.shape[-1]) * 8
    gs = int(group_size)
    return (
        mx.take(lut, codes.reshape(*lead, k), axis=0).reshape(*lead, k // gs, gs)
        * scales.astype(mx.float32)[..., None]
    ).reshape(*lead, k)


def _lut4_indexed_mm_f32(
    x_f32: mx.array,
    lut4_w: mx.array,
    scales: mx.array,
    expert_ids_list: list[int],
    group_size: int,
    *,
    expert_chunk: int = 8,
) -> mx.array:
    """Compute ``y[p] = x_f32[p] @ dequant(lut4_w[expert_ids_list[p]]).T`` in bounded memory."""

    out_dim = int(lut4_w.shape[1])
    total_pairs = len(expert_ids_list)
    by_expert: dict[int, list[int]] = {}
    for p, e in enumerate(expert_ids_list):
        by_expert.setdefault(int(e), []).append(p)
    uniq = sorted(by_expert.keys())
    pieces: list[tuple[list[int], mx.array]] = []
    for c0 in range(0, len(uniq), expert_chunk):
        sub_e = uniq[c0 : c0 + expert_chunk]
        u_idx = mx.array(sub_e, dtype=mx.int32)
        w_sub = _dequant_lm4_subset_f32(lut4_w[u_idx], scales[u_idx], group_size)
        for local_i, e in enumerate(sub_e):
            ps = by_expert[e]
            p_arr = mx.array(ps, dtype=mx.int32)
            yp = x_f32[p_arr] @ w_sub[local_i].T
            pieces.append((ps, yp))
        mx.eval(*(yp for _, yp in pieces[-len(sub_e):]))
    out_rows: list[Optional[mx.array]] = [None] * total_pairs
    for ps, yp in pieces:
        for j, p in enumerate(ps):
            out_rows[p] = yp[j]
    return mx.stack(out_rows, axis=0) if total_pairs else mx.zeros((0, out_dim), dtype=mx.float32)


def _lut4_block_reference(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
) -> mx.array:
    """Independent exact float32 reference for ``lut4_lm`` / mixed ``SparseMoeBlock`` self-checks."""

    from mtplx.attention_math import attention_gate
    from mtplx.models.qwen4_exp import _hyper_residual_write

    dtype = x.dtype
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = int(block.top_k)
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if bool(getattr(block, "norm_topk_prob", True)):
        scores = scores / scores.sum(axis=-1, keepdims=True)
    mx.eval(inds, scores)

    flat_x = x.reshape(-1, int(x.shape[-1]))
    rows = int(flat_x.shape[0])
    eids_list = [int(v) for v in inds.reshape(rows * k).tolist()]

    routed = block.switch_mlp
    dn = routed.down_proj
    if str(getattr(routed, "mode", "affine")) == "lut4_lm":
        hblock = int(getattr(routed, "hadamard_block", 32) or 0)
        gu_signs = getattr(routed, "gu_hadamard_in_signs", None) if hblock == 32 else None
        x_in = _fwht32_pre_f32(flat_x, gu_signs) if hblock == 32 else flat_x.astype(mx.float32)
        row_ids = mx.repeat(mx.arange(rows, dtype=mx.int32), k)
        gu_f = _lut4_indexed_mm_f32(
            x_in[row_ids],
            routed.gu_lut4_weight,
            routed.gu_scales,
            eids_list,
            int(routed.group_size),
        )
        g_t, u_t = mx.split(gu_f.astype(dtype), 2, axis=-1)
        h_act = (nn.silu(g_t) * u_t).reshape(rows, k, -1)
    else:
        gu = mx.gather_qmm(
            mx.expand_dims(flat_x, (-2, -3)),
            routed.gu_weight,
            routed.gu_scales,
            routed.gu_biases,
            rhs_indices=inds.reshape(rows, k),
            transpose=True,
            group_size=int(routed.group_size),
            bits=int(routed.bits),
            mode="affine",
            sorted_indices=False,
        )
        g_t, u_t = mx.split(gu.squeeze(-2), 2, axis=-1)
        h_act = nn.silu(g_t) * u_t

    if str(getattr(dn, "mode", "affine")) == "lut4_lm":
        dn_hblock = int(getattr(dn, "hadamard_block", 32) or 0)
        dn_signs = getattr(dn, "hadamard_in_signs", None) if dn_hblock == 32 else None
        h_flat = h_act.reshape(rows * k, -1)
        h_in = _fwht32_pre_f32(h_flat, dn_signs) if dn_hblock == 32 else h_flat.astype(mx.float32)
        y = _lut4_indexed_mm_f32(
            h_in,
            dn.lut4_weight,
            dn.scales,
            eids_list,
            int(dn.group_size),
        ).astype(dtype).reshape(rows, k, -1)
    else:
        y = mx.gather_qmm(
            mx.expand_dims(h_act, -2),
            dn.weight,
            dn.scales,
            dn.biases,
            rhs_indices=inds.reshape(rows, k),
            transpose=True,
            group_size=int(dn.group_size),
            bits=int(dn.bits),
            mode="affine",
            sorted_indices=False,
        ).squeeze(-2)

    y = y.reshape(*inds.shape, -1)
    block_out = (y * scores[..., None]).sum(axis=-2)
    if getattr(block, "shared_expert", None) is not None:
        block_out = block_out + attention_gate(block.shared_expert(x), block.shared_expert_gate(x))
    if hyper is not None and inject is not None:
        return _hyper_residual_write(hyper, block_out, inject)
    return block_out


def _in_steps(reference, block: Any, x: mx.array, hyper: Optional[mx.array], inject: Optional[mx.array]) -> mx.array:
    """``reference`` for ``x [1, rows, H]``, asked for as many rows at a time as keep each row's bits.

    With many rows the library takes a product that rounds each weight to 16 bits first, and then picks another
    expert than with few now and then. Our step gives a row the same bits whatever rides along. An M3 or M4 changes
    over after twelve rows, and an M1 or M2 after five, nine or thirteen, by the size of the matrix. The tensor units
    of an M5 take only larger matrices than these. (Plain experts on an M1 or M2 go through the library's own dense
    products in our step too, so there it is asked for all rows at once.)
    """

    rows = int(x.shape[1])
    if one_read_rows.library_repeats_reads():
        step = 5 if reference is _lut4_block_reference else rows
    else:
        step = rows if nax_detect.nax_available() else one_read_group.ANY
    if rows <= step:
        return reference(block, x, hyper, inject)
    parts = [
        reference(block, *(a if a is None else a[:, first : first + step] for a in (x, hyper, inject)))
        for first in range(0, rows, step)
    ]
    return mx.concatenate(parts, axis=1)


def _lut4_outputs_close(want: mx.array, got: mx.array, dtype: Any) -> Optional[str]:
    """Return None if ``got`` matches ``want`` within strict Class-C ``lut4_lm`` bounds."""

    if tuple(want.shape) != tuple(got.shape) or want.dtype != got.dtype:
        return f"shape/dtype mismatch: got {tuple(got.shape)} {got.dtype}, want {tuple(want.shape)} {want.dtype}"
    if not bool(mx.all(mx.isfinite(got)).item()):
        return "non-finite output detected"
    wf = want.astype(mx.float32).reshape(-1)
    gf = got.astype(mx.float32).reshape(-1)
    diff = gf - wf
    wn = float(mx.sqrt(mx.sum(wf * wf)).item())
    gn = float(mx.sqrt(mx.sum(gf * gf)).item())
    dn = float(mx.sqrt(mx.sum(diff * diff)).item())
    if wn < 1e-6:
        max_abs = float(mx.max(mx.abs(diff)).item())
        return None if max_abs <= 1e-3 else f"zero-ref max_abs={max_abs:.4g} > 1e-3"
    cos = float(mx.sum(wf * gf).item()) / max(wn * gn, 1e-12)
    rel = dn / wn
    min_cos = 0.9995 if dtype == mx.bfloat16 else 0.9999
    max_rel = 0.03 if dtype == mx.bfloat16 else 0.01
    # NaN from the reference or the reduction must never become a cached pass.
    if not (cos >= min_cos and rel <= max_rel):
        return f"cos={cos:.6f} (min {min_cos}), rel_l2={rel:.5f} (max {max_rel})"
    return None


def _stock_block_forward_unsorted(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
) -> mx.array:
    """Diagnostic-only unsorted FP32-accumulated ``gather_qmm`` MoE reference.

    Used strictly to annotate Class-A mismatch diagnostics at ``M > 16`` (where
    stock ``SparseMoeBlock`` sorts at ``P >= 64``); never used to approve rows.
    """

    from mtplx.attention_math import attention_gate
    from mtplx.models.qwen4_exp import _hyper_residual_write

    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = int(block.top_k)
    inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if bool(getattr(block, "norm_topk_prob", True)):
        scores = scores / scores.sum(axis=-1, keepdims=True)
    routed = block.switch_mlp
    dn = routed.down_proj
    gu = mx.gather_qmm(
        mx.expand_dims(x, (-2, -3)),
        routed.gu_weight,
        routed.gu_scales,
        routed.gu_biases,
        rhs_indices=inds,
        transpose=True,
        group_size=int(routed.group_size),
        bits=int(routed.bits),
        mode="affine",
        sorted_indices=False,
    )
    g_t, u_t = mx.split(gu, 2, axis=-1)
    h_act = nn.silu(g_t) * u_t
    y = mx.gather_qmm(
        h_act,
        dn.weight,
        dn.scales,
        dn.biases,
        rhs_indices=inds,
        transpose=True,
        group_size=int(dn.group_size),
        bits=int(dn.bits),
        mode="affine",
        sorted_indices=False,
    ).squeeze(-2)
    block_out = (y * scores[..., None]).sum(axis=-2)
    if getattr(block, "shared_expert", None) is not None:
        block_out = block_out + attention_gate(block.shared_expert(x), block.shared_expert_gate(x))
    if hyper is not None and inject is not None:
        return _hyper_residual_write(hyper, block_out, inject)
    return block_out


def _stock_block_forward(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
) -> mx.array:
    from mtplx.models.qwen4_exp import SparseMoeBlock, _hyper_residual_write

    routed = getattr(block, "switch_mlp", None)
    dn = getattr(routed, "down_proj", None)
    if (
        str(getattr(routed, "mode", "affine")) == "lut4_lm"
        or str(getattr(dn, "mode", "affine")) == "lut4_lm"
    ):
        return _lut4_block_reference(block, x, hyper, inject)
    if getattr(block, "shared_expert", None) is None:
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        k = int(block.top_k)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if bool(getattr(block, "norm_topk_prob", True)):
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = block.switch_mlp(x, inds)
        block_out = (y * scores[..., None]).sum(axis=-2)
    else:
        block_out = SparseMoeBlock.__call__(block, x)
    if hyper is not None and inject is not None:
        return _hyper_residual_write(hyper, block_out, inject)
    return block_out


def _run_in_context(context: str, fn, *args):
    from mtplx.attention_context import attention_phase
    from mtplx.compile_state import compiled_step_body

    # Self-check against stock MLX quantized_matmul (bypassing any non-bit-exact
    # QuantizedLinear monkey-patch installed for turbo verify widths M=4..6).
    prev_qlinear_call = None
    try:
        from mtplx.nax_verify import _QLINEAR_PATCH

        orig_qlinear = _QLINEAR_PATCH.get("original")
        if _QLINEAR_PATCH.get("installed") and callable(orig_qlinear):
            prev_qlinear_call = nn.QuantizedLinear.__call__
            nn.QuantizedLinear.__call__ = orig_qlinear
    except Exception:
        prev_qlinear_call = None

    try:
        if context == launch_cuts.COMPILED:
            with attention_phase("decode_verify"), compiled_step_body():
                out = mx.compile(fn)(*args)
                mx.eval(out)
            return out
        phase = "decode_verify" if context == launch_cuts.EAGER_VERIFY else "ar_decode"
        with attention_phase(phase):
            out = fn(*args)
            mx.eval(out)
        return out
    finally:
        if prev_qlinear_call is not None:
            nn.QuantizedLinear.__call__ = prev_qlinear_call


def _lut4_check(block, x, hyper, inject, proofs, key):
    """Run every candidate. Reuse only a successful comparison of these exact bytes."""
    from hashlib import sha256
    from mtplx.kernels.first_use import Incomplete

    reference = None
    inputs = None

    def digest(array):
        # The probe already evaluated these tensors. Only strided views need a copy.
        view = memoryview(array)
        return sha256(view if view.c_contiguous else view.tobytes()).hexdigest()

    def check(lane, got):
        nonlocal inputs
        raised: BaseException | None = None

        def compare():
            nonlocal reference, raised
            try:
                if reference is None:
                    ref = _in_steps(_lut4_block_reference, block, x, hyper, inject)
                    mx.eval(ref)
                    reference = ref
                error = _lut4_outputs_close(reference, got, x.dtype)
            except Exception as exc:  # noqa: BLE001
                raised = exc
                return None, Incomplete(f"{type(exc).__name__}: {exc}")
            return (None, error) if error else (True, None)

        if proofs is None or proofs.directory is None:
            _, reason = compare()
            if raised is not None:
                raise raised
            return reason
        if inputs is None:
            inputs = tuple(digest(a) for a in (x, hyper, inject) if a is not None)
        shape = (key, lane, inputs, got.shape, str(got.dtype), digest(got))
        plan, reason = proofs.decide("moe_lut4", shape, compare)
        if raised is not None:
            raise raised
        if plan is None and isinstance(reason, Incomplete):
            raise RuntimeError(reason.removeprefix("RuntimeError: "))
        return reason

    return check


def _staged_nax_serves_row(block: Any, rows: int) -> bool:
    """Return True iff ``block`` has a passing staged-NAX verdict for ``rows``."""

    staged_rows = getattr(block, _STAGED_NAX_ROWS_ATTR, None)
    if staged_rows is not None:
        return int(rows) in staged_rows
    return bool(getattr(block, _STAGED_NAX_OK_ATTR, False))


def _wide_fused_route_serves_row(block: Any, rows: int) -> bool:
    """Return True when ``rows > 16`` scalar SIMT fallback may use fused 1-launch ``route_logits_shared``."""

    r = int(rows)
    if r <= 16:
        return True
    approved = getattr(block, _WIDE_FUSED_ROUTE_ROWS_ATTR, None)
    if approved is not None:
        return r in approved
    return True


def _existing_wide_fused_route_rows(block: Any) -> frozenset[int]:
    approved = getattr(block, _WIDE_FUSED_ROUTE_ROWS_ATTR, None)
    if approved is not None:
        return frozenset(int(r) for r in approved)
    return frozenset()


def _existing_staged_nax_rows(block: Any, existing_rows: tuple[int, ...]) -> frozenset[int]:
    """Return the set of widths with a passing staged-NAX verdict on ``block``."""

    staged_rows = getattr(block, _STAGED_NAX_ROWS_ATTR, None)
    if staged_rows is not None:
        return frozenset(int(r) for r in staged_rows)
    if bool(getattr(block, _STAGED_NAX_OK_ATTR, False)):
        snax_min = _staged_nax().min_rows()
        return frozenset(int(r) for r in existing_rows if int(r) >= snax_min)
    return frozenset()


_WIDE_FUSED_ROUTE_BUILD_MARKERS = (
    "unable to build metal library",
    "unable to load kernel",
    "unable to load function",
    "metal library",
    "compute pipeline",
    "pipeline",
    "thread group size",
    "threadgroup",
    "compile",
    "compilation",
)


def _is_recoverable_wide_fused_route_exc(exc: BaseException) -> bool:
    """Return True only for recognized wide fused-router compile/pipeline/TG build refusals."""

    if not isinstance(exc, (RuntimeError, ValueError)):
        return False
    from mtplx.errors import is_allocation_failure

    if is_allocation_failure(exc):
        return False
    msg = str(exc).lower()
    if any(
        tok in msg
        for tok in (
            "command buffer",
            "execution failed",
            "timed out",
            "timeout",
            "gpu fault",
            "page fault",
            "device removed",
            "metal abort",
        )
    ):
        return False
    return any(tok in msg for tok in _WIDE_FUSED_ROUTE_BUILD_MARKERS)


def _clone_report_snapshot(src: dict[str, Any]) -> dict[str, Any]:
    snap = dict(src)
    for key in ("declined", "partial_rows_declined", "staged_nax_declined", "wide_fused_route_declined"):
        if isinstance(snap.get(key), dict):
            snap[key] = dict(snap[key])
    return snap


class _Verdicts(NamedTuple):
    """What a layer's check said, width by width: the lists ``install`` fills while it runs."""

    passing: list
    staged: set
    wide_route: set
    failures: tuple[dict, dict, dict]


def _widths_to_check(
    rows: list[int], schedule, first: _Verdicts | None, own: _Verdicts, layer: list | None = None
) -> Iterator[int]:
    """The widths at which a layer runs its check, once per Mac, build and pack (``first_use.loading``).

    A later start still runs the first layer of a kind at one width of every schedule. If that says
    what it said, every layer keeps the verdicts it got then; if not, all of them are made again.
    """

    proofs = of_this_load() if layer else None
    before = None if proofs is None else proofs.recall("moe_rows", layer)
    if before is not None:
        passing, staged, wide_route, failures = before
        before = _Verdicts(passing, set(staged), set(wide_route), tuple({m: why for m, why in kind} for kind in failures))
        if first is not None and not proofs.forgotten:
            own.passing[:] = before.passing
            own.staged.update(before.staged)
            own.wide_route.update(before.wide_route)
            for mine, theirs in zip(own.failures, before.failures):
                mine.update(theirs)
            return
    yield from _widths_of_a_kind(rows, schedule, first or before, own)
    own.passing.sort()
    if proofs is None:
        return
    proofs.forgotten = proofs.forgotten or (first is None and before is not None and own != before)
    if (before is None or own != before) and all("mismatch" in why for kind in own.failures for why in kind.values()):
        proofs.keep("moe_rows", layer, [own.passing, sorted(own.staged), sorted(own.wide_route),
                                        [sorted(kind.items()) for kind in own.failures]])


def _widths_of_a_kind(rows: list[int], schedule, first: _Verdicts | None, own: _Verdicts) -> Iterator[int]:
    """The widths at which a layer runs its check when no start before this one has.

    A width is the kernel's: every layer of one packing and shape runs the same code at it. The
    weights are the layer's. So the first layer of a kind is checked at every width. Each one
    after it shows at one width of every schedule that its own weights are read right, and is
    checked wherever the first one was refused. If all it shows passes, it takes the first one's
    word for the widths left; if anything does not, it is checked at every one of them.
    """

    if first is None:
        yield from rows
        return
    refused = {m for failures in first.failures for m in failures}
    asked = {schedule(m): m for m in reversed(rows) if m not in refused}.values()
    asked = [m for m in rows if m in refused or m in asked]
    yield from asked
    left = [m for m in rows if m not in asked]
    if any(m in failures for failures in own.failures for m in asked if m not in refused):
        yield from left
        return
    own.passing[:] = [m for m in rows if m in own.passing or m in left]
    own.staged.update(first.staged.intersection(left))
    own.wide_route.update(first.wide_route.intersection(left))


def install(
    layers,
    *,
    rows: tuple[int, ...] = (4,),
    down_mode: str = "auto",
    proofs=None,
) -> dict[str, Any]:
    """Validate and self-check each layer's own packs, binding passing layers.

    Automatically fuses shared expert weights when present and supported, and
    cleanly binds routed-only fused kernels + stock shared fallback when shared
    expert weights are absent or quantized differently.
    """

    layers_t = tuple(layers)
    rows_t = tuple(int(r) for r in rows)
    report: dict[str, Any] = {
        "cut": CUT,
        "layers": len(layers_t),
        "bound": 0,
        "shared_fused": 0,
        "shared_fallback": 0,
        "rows": rows_t,
        "down_mode": str(down_mode),
        "declined": {},
    }
    if not layers_t:
        return report
    if not launch_cuts.on_gpu():
        report["declined"]["Metal GPU unavailable"] = len(layers_t)
        return report

    kinds: dict[tuple, _Verdicts] = {}
    common_bound_rows: set[int] | None = None
    common_staged_nax_rows: set[int] | None = None
    for index, layer in enumerate(layers_t):
        block = getattr(layer, "mlp", layer)
        has_hc = getattr(layer, "mlp_hyper_connection", None) is not None
        contract_ok_rows: list[int] = []
        row_failures: dict[int, str] = {}
        for m in rows_t:
            contract_why = _block_contract_reason(block, layer=layer, rows=m)
            if contract_why is not None:
                row_failures[m] = contract_why
            else:
                contract_ok_rows.append(m)

        passing_rows: list[int] = []
        staged_nax_rows: set[int] = set()
        wide_fused_route_rows: set[int] = set()
        snax_failures: dict[int, str] = {}
        wfr_failures: dict[int, str] = {}
        packing = None
        geom = None
        dtype = None
        setattr(block, _STAGED_NAX_ROWS_ATTR, frozenset())
        setattr(block, _STAGED_NAX_OK_ATTR, False)
        setattr(block, _WIDE_FUSED_ROUTE_ROWS_ATTR, frozenset())
        setattr(block, _WIDE_FUSED_ROUTE_DECLINED_ATTR, {})

        if contract_ok_rows:
            packing = packing_of(block)
            geom = geometry_of(block, layer=layer)
            dtype = _stream_dtype_of(block)
            has_unfused_shared = (
                not bool(packing.has_shared)
                and getattr(block, "shared_expert", None) is not None
            )

            def schedule(m: int) -> tuple:
                return can_fold_route(m, geom.num_experts), _resolve_down_mode(down_mode, m, packing, geom, dtype, has_hc)

            kind = (packing, geom, str(dtype), has_hc, has_unfused_shared, str(down_mode), tuple(contract_ok_rows))
            verdicts = _Verdicts(passing_rows, staged_nax_rows, wide_fused_route_rows, (row_failures, snax_failures, wfr_failures))
            name = [len(layers_t), index, *map(str, kind)]
            for m in _widths_to_check(contract_ok_rows, schedule, kinds.get(kind), verdicts, name):
                keys = mx.random.split(mx.random.key(6100 + index * 19 + m), 3)
                x = (mx.random.normal((1, m, geom.hidden), key=keys[0]) * 2.0).astype(dtype)
                if has_hc:
                    hyper = mx.random.normal((1, m, geom.hc_count * geom.hidden), key=keys[1]).astype(dtype)
                    inject = mx.random.normal((1, m, geom.hc_count), key=keys[2]).astype(dtype)
                else:
                    hyper, inject = None, None
                try:
                    check_raw = None
                    if packing.has_lut4:
                        check = _lut4_check(
                            block, x, hyper, inject, proofs, (index, m, packing, geom, down_mode)
                        )
                        if has_hc and m > 16:
                            check_raw = _lut4_check(
                                block, x, None, None, proofs, (index, m, packing, geom, down_mode, "raw")
                            )
                    else:
                        want = _run_in_context(
                            launch_cuts.COMPILED,
                            lambda a, b, c: _in_steps(_stock_block_forward, block, a, b, c),
                            x, hyper, inject,
                        )
                    wide_fused_err: Optional[str] = None
                    got = None
                    try:
                        got = _run_in_context(
                            launch_cuts.COMPILED,
                            lambda a, b, c: forward(
                                block,
                                a,
                                b,
                                c,
                                context=launch_cuts.COMPILED,
                                down_mode=down_mode,
                                allow_staged_nax=False,
                                allow_wide_fused_route=True,
                            ),
                            x, hyper, inject,
                        )
                    except Exception as exc:  # noqa: BLE001
                        if m > 16 and _is_recoverable_wide_fused_route_exc(exc):
                            wide_fused_err = f"{type(exc).__name__}: {exc}"
                        else:
                            raise

                    if wide_fused_err is None:
                        assert got is not None
                        if packing.has_lut4:
                            tol_err = check("grouped", got)
                            if tol_err is None and check_raw is not None:
                                try:
                                    got_raw = _run_in_context(
                                        launch_cuts.COMPILED,
                                        lambda a: forward(
                                            block,
                                            a,
                                            None,
                                            None,
                                            context=launch_cuts.COMPILED,
                                            down_mode=down_mode,
                                            allow_staged_nax=False,
                                            allow_wide_fused_route=True,
                                        ),
                                        x,
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    if _is_recoverable_wide_fused_route_exc(exc):
                                        wide_fused_err = f"{type(exc).__name__}: {exc}"
                                    else:
                                        raise
                                else:
                                    raw_tol_err = check_raw("grouped_raw", got_raw)
                                    if raw_tol_err is not None:
                                        tol_err = f"raw expert output {raw_tol_err}"
                            if wide_fused_err is None:
                                if tol_err is None:
                                    if m > 16:
                                        wide_fused_route_rows.add(m)
                                else:
                                    wide_fused_err = f"lut4_lm mismatch: {tol_err}"
                        elif launch_cuts.bits_equal(want, got):
                            if m > 16:
                                wide_fused_route_rows.add(m)
                        else:
                            wide_fused_err = "bit mismatch"

                    if wide_fused_err is not None:
                        # At M > 16, wide fused route_logits_shared / route_logits may
                        # diverge from stock tiled qmm_t (on affine or lut4_lm) or hit a
                        # recoverable Metal build refusal. Retry the verified split/QMM
                        # router on the exact same inputs before abandoning grouped MoE.
                        passed_fallback = False
                        if m > 16:
                            got_fb = _run_in_context(
                                launch_cuts.COMPILED,
                                lambda a, b, c: forward(
                                    block,
                                    a,
                                    b,
                                    c,
                                    context=launch_cuts.COMPILED,
                                    down_mode=down_mode,
                                    allow_staged_nax=False,
                                    allow_wide_fused_route=False,
                                ),
                                x, hyper, inject,
                            )
                            if packing.has_lut4:
                                fb_err = check("grouped_unfused_route", got_fb)
                                if fb_err is None and check_raw is not None:
                                    got_fb_raw = _run_in_context(
                                        launch_cuts.COMPILED,
                                        lambda a: forward(
                                            block,
                                            a,
                                            None,
                                            None,
                                            context=launch_cuts.COMPILED,
                                            down_mode=down_mode,
                                            allow_staged_nax=False,
                                            allow_wide_fused_route=False,
                                        ),
                                        x,
                                    )
                                    fb_raw_err = check_raw("grouped_unfused_route_raw", got_fb_raw)
                                    if fb_raw_err is not None:
                                        fb_err = f"raw expert output {fb_raw_err}"
                                if fb_err is None:
                                    passed_fallback = True
                                else:
                                    wide_fused_err = f"lut4_lm mismatch: {fb_err}"
                            elif launch_cuts.bits_equal(want, got_fb):
                                passed_fallback = True
                            else:
                                got = got_fb
                        if passed_fallback:
                            wfr_failures[m] = (
                                f"wide_fused_route declined at M={m} ({down_mode}): {wide_fused_err}"
                            )
                        else:
                            if packing.has_lut4:
                                row_failures[m] = (
                                    f"lut4_lm mismatch at M={m} ({down_mode}): "
                                    f"{wide_fused_err.removeprefix('lut4_lm mismatch: ')}"
                                )
                            else:
                                diag = ""
                                if m > 16 and got is not None and _lut4_outputs_close(want, got, dtype) is None:
                                    try:
                                        want_unsorted = _run_in_context(
                                            launch_cuts.COMPILED,
                                            lambda a, b, c: _stock_block_forward_unsorted(block, a, b, c),
                                            x, hyper, inject,
                                        )
                                        if launch_cuts.bits_equal(want_unsorted, got):
                                            diag = " (diagnostic: matches unsorted gather_qmm only, not stock)"
                                    except Exception:  # noqa: BLE001
                                        pass
                                row_failures[m] = f"bit mismatch at M={m} ({down_mode}){diag}"
                            continue
                except Exception as exc:  # noqa: BLE001
                    row_failures[m] = f"{type(exc).__name__}: {exc}"
                    continue
                passing_rows.append(m)
                if down_mode == "auto" and not has_unfused_shared:
                    try:
                        _snax = _staged_nax()
                        _snax_min = _snax.min_rows()
                        if m >= _snax_min and _snax.enabled(smode=True) and _snax.serves(
                            m,
                            geom.hidden,
                            geom.inter,
                            geom.top_k,
                            routed_mode=packing.routed_mode,
                            routed_bits=packing.routed_bits,
                            routed_group=packing.routed_group,
                            down_mode=packing.eff_routed_down_mode,
                            down_bits=packing.eff_routed_down_bits,
                            down_group=packing.eff_routed_down_group,
                            dtype=dtype,
                        ):
                            got_snax = _run_in_context(
                                launch_cuts.COMPILED,
                                lambda a, b, c: forward(
                                    block,
                                    a,
                                    b,
                                    c,
                                    context=launch_cuts.COMPILED,
                                    down_mode=down_mode,
                                    allow_staged_nax=True,
                                    force_staged_nax=True,
                                    allow_wide_fused_route=True,
                                ),
                                x, hyper, inject,
                            )
                            snax_err = (
                                check("staged_nax", got_snax)
                                if packing.has_lut4 else _lut4_outputs_close(want, got_snax, dtype)
                            )
                            # In wide Lossless (M >= LOSSLESS_STAGED_NAX_MIN_ROWS), DecoderLayer
                            # defaults to defer_combine=True and requests raw expert output
                            # (hyper=None, inject=None). Verify the raw output BEFORE adding
                            # the residual so residual magnitude cannot mask a real BF16/FP16
                            # discrepancy or fused-router outlier.
                            if (
                                snax_err is None
                                and has_hc
                                and m >= LOSSLESS_STAGED_NAX_MIN_ROWS
                            ):
                                got_snax_raw = _run_in_context(
                                    launch_cuts.COMPILED,
                                    lambda a: forward(
                                        block,
                                        a,
                                        None,
                                        None,
                                        context=launch_cuts.COMPILED,
                                        down_mode=down_mode,
                                        allow_staged_nax=True,
                                        force_staged_nax=True,
                                        allow_wide_fused_route=True,
                                    ),
                                    x,
                                )
                                if packing.has_lut4:
                                    if check_raw is None:
                                        check_raw = _lut4_check(
                                            block,
                                            x,
                                            None,
                                            None,
                                            proofs,
                                            (index, m, packing, geom, down_mode, "raw"),
                                        )
                                    raw_err = check_raw("staged_nax_raw", got_snax_raw)
                                else:
                                    want_raw = _run_in_context(
                                        launch_cuts.COMPILED,
                                        lambda a: _stock_block_forward(block, a, None, None),
                                        x,
                                    )
                                    raw_err = _lut4_outputs_close(want_raw, got_snax_raw, dtype)
                                if raw_err is not None:
                                    snax_err = f"raw expert output {raw_err}"
                            if snax_err is not None:
                                snax_failures[m] = f"staged_nax mismatch at M={m}: {snax_err}"
                            else:
                                staged_nax_rows.add(m)
                    except Exception as exc:  # noqa: BLE001
                        snax_failures[m] = f"staged_nax probe {type(exc).__name__}: {exc}"
            kinds.setdefault(kind, verdicts)

        if passing_rows:
            bound_rows = tuple(passing_rows)
            bound_snax_rows = frozenset(staged_nax_rows)
            bound_wfr_rows = frozenset(wide_fused_route_rows)
            setattr(block, _ATTR, bound_rows)
            setattr(block, _STAGED_NAX_ROWS_ATTR, bound_snax_rows)
            setattr(block, _STAGED_NAX_OK_ATTR, bool(bound_snax_rows))
            setattr(block, _STAGED_NAX_DECLINED_ATTR, dict(snax_failures))
            setattr(block, _WIDE_FUSED_ROUTE_ROWS_ATTR, bound_wfr_rows)
            setattr(block, _WIDE_FUSED_ROUTE_DECLINED_ATTR, dict(wfr_failures))
            if snax_failures:
                sdecl = report.setdefault("staged_nax_declined", {})
                for fail_why in snax_failures.values():
                    sdecl[fail_why] = sdecl.get(fail_why, 0) + 1
                    launch_cuts.declined(CUT, fail_why, at_install=True)
            if wfr_failures:
                wdecl = report.setdefault("wide_fused_route_declined", {})
                for fail_why in wfr_failures.values():
                    wdecl[fail_why] = wdecl.get(fail_why, 0) + 1
                    launch_cuts.declined(CUT, fail_why, at_install=True)
            if row_failures:
                pdecl = report.setdefault("partial_rows_declined", {})
                for fail_why in row_failures.values():
                    pdecl[fail_why] = pdecl.get(fail_why, 0) + 1
                    launch_cuts.declined(CUT, fail_why, at_install=True)
            setattr(block, _PACKING_ATTR, packing)
            setattr(block, _GEOM_ATTR, geom)
            setattr(block, _DTYPE_ATTR, dtype)
            setattr(block, _DOWN_MODE_ATTR, str(down_mode))
            _prime_routed_views(block)
            report["bound"] += 1
            common_bound_rows = (
                set(bound_rows)
                if common_bound_rows is None
                else (common_bound_rows & set(bound_rows))
            )
            common_staged_nax_rows = (
                set(bound_snax_rows)
                if common_staged_nax_rows is None
                else (common_staged_nax_rows & set(bound_snax_rows))
            )
            if packing.has_shared:
                report["shared_fused"] += 1
            else:
                report["shared_fallback"] += 1
        else:
            setattr(block, _ATTR, None)
            setattr(block, _STAGED_NAX_ROWS_ATTR, frozenset())
            setattr(block, _STAGED_NAX_OK_ATTR, False)
            setattr(block, _STAGED_NAX_DECLINED_ATTR, {})
            setattr(block, _WIDE_FUSED_ROUTE_ROWS_ATTR, frozenset())
            setattr(block, _WIDE_FUSED_ROUTE_DECLINED_ATTR, {})
            why = next(iter(row_failures.values()), "no supported rows")
            report["declined"][why] = report["declined"].get(why, 0) + 1
            launch_cuts.declined(CUT, why, at_install=True)

    if common_bound_rows is not None:
        report["bound_rows"] = tuple(sorted(common_bound_rows))
    if common_staged_nax_rows is not None:
        report["staged_nax_rows"] = tuple(sorted(common_staged_nax_rows))
    _REPORT.clear()
    _REPORT.update(_clone_report_snapshot(report))
    return report


def extend(
    layers,
    *,
    rows: tuple[int, ...],
    down_mode: Optional[str] = None,
    proofs=None,
    should_stop=None,
) -> dict[str, Any]:
    """Prove additional widths on already-bound layers and append passing ones.

    ``should_stop`` is asked before every layer. The report then says ``stopped``; the layers that are
    through stay so, and the next call goes on with the rest."""

    layers_t = tuple(layers)
    asked = tuple(sorted({int(r) for r in rows}))
    report: dict[str, Any] = {
        "cut": CUT,
        "layers": len(layers_t),
        "asked": asked,
        "extended": 0,
        "declined": {},
        "staged_nax_declined": {},
        "wide_fused_route_declined": {},
    }
    if not layers_t or not asked or not launch_cuts.on_gpu():
        return report

    saved_report = _clone_report_snapshot(_REPORT) if _REPORT else {}
    common_bound_rows: set[int] | None = None
    common_staged_nax_rows: set[int] | None = None
    for index, layer in enumerate(layers_t):
        block = getattr(layer, "mlp", layer)
        existing = tuple(getattr(block, _ATTR, None) or ())
        if not existing:
            continue
        prev_snax_rows = _existing_staged_nax_rows(block, existing)
        prev_snax_decl = dict(getattr(block, _STAGED_NAX_DECLINED_ATTR, None) or {})
        prev_wfr_rows = _existing_wide_fused_route_rows(block)
        prev_wfr_decl = dict(getattr(block, _WIDE_FUSED_ROUTE_DECLINED_ATTR, None) or {})
        missing = tuple(r for r in asked if not checked(block, r))
        if missing and should_stop is not None and should_stop():
            report["stopped"] = True
            common_bound_rows = common_staged_nax_rows = None  # not every layer was looked at
            break
        if not missing:
            common_bound_rows = (
                set(existing) if common_bound_rows is None else (common_bound_rows & set(existing))
            )
            common_staged_nax_rows = (
                set(prev_snax_rows)
                if common_staged_nax_rows is None
                else (common_staged_nax_rows & set(prev_snax_rows))
            )
            continue
        eff_mode = str(down_mode if down_mode is not None else getattr(block, _DOWN_MODE_ATTR, "auto"))
        if hasattr(block, _STAGED_NAX_ROWS_ATTR):
            setattr(block, _STAGED_NAX_ROWS_ATTR, None)
        with loading(None):  # one layer at a time carries no name to remember it by
            sub = install([layer], rows=missing, down_mode=eff_mode, proofs=proofs)
        setattr(block, _CHECKED_ATTR, frozenset(getattr(block, _CHECKED_ATTR, None) or ()) | set(missing))
        added = tuple(getattr(block, _ATTR, None) or ())
        added_snax_rows = _existing_staged_nax_rows(block, added)
        added_snax_decl = dict(getattr(block, _STAGED_NAX_DECLINED_ATTR, None) or {})
        added_wfr_rows = _existing_wide_fused_route_rows(block)
        added_wfr_decl = dict(getattr(block, _WIDE_FUSED_ROUTE_DECLINED_ATTR, None) or {})
        merged = tuple(sorted(set(existing) | set(added)))
        merged_snax_rows = prev_snax_rows | added_snax_rows
        merged_wfr_rows = prev_wfr_rows | added_wfr_rows
        merged_snax_decl = {
            m: why for m, why in prev_snax_decl.items() if m not in added_snax_rows
        }
        merged_snax_decl.update(added_snax_decl)
        merged_wfr_decl = {
            m: why for m, why in prev_wfr_decl.items() if m not in added_wfr_rows
        }
        merged_wfr_decl.update(added_wfr_decl)
        setattr(block, _ATTR, merged)
        setattr(block, _STAGED_NAX_ROWS_ATTR, merged_snax_rows)
        setattr(block, _STAGED_NAX_OK_ATTR, bool(merged_snax_rows))
        setattr(block, _STAGED_NAX_DECLINED_ATTR, merged_snax_decl)
        setattr(block, _WIDE_FUSED_ROUTE_ROWS_ATTR, merged_wfr_rows)
        setattr(block, _WIDE_FUSED_ROUTE_DECLINED_ATTR, merged_wfr_decl)
        common_bound_rows = (
            set(merged) if common_bound_rows is None else (common_bound_rows & set(merged))
        )
        common_staged_nax_rows = (
            set(merged_snax_rows)
            if common_staged_nax_rows is None
            else (common_staged_nax_rows & set(merged_snax_rows))
        )
        if added:
            report["extended"] += 1
        for k_why, cnt in (sub.get("declined") or {}).items():
            report["declined"][k_why] = report["declined"].get(k_why, 0) + cnt
        for k_why, cnt in (sub.get("partial_rows_declined") or {}).items():
            report["declined"][k_why] = report["declined"].get(k_why, 0) + cnt
        for k_why, cnt in (sub.get("staged_nax_declined") or {}).items():
            report["staged_nax_declined"][k_why] = (
                report["staged_nax_declined"].get(k_why, 0) + cnt
            )
        for k_why, cnt in (sub.get("wide_fused_route_declined") or {}).items():
            report["wide_fused_route_declined"][k_why] = (
                report["wide_fused_route_declined"].get(k_why, 0) + cnt
            )
    if common_bound_rows is not None:
        report["bound_rows"] = tuple(sorted(common_bound_rows))
    if common_staged_nax_rows is not None:
        report["staged_nax_rows"] = tuple(sorted(common_staged_nax_rows))
    if saved_report:
        _REPORT.clear()
        _REPORT.update(saved_report)
        if int(_REPORT.get("layers") or 0) == len(layers_t):
            if common_bound_rows is not None:
                merged_common = tuple(sorted(common_bound_rows))
                _REPORT["bound_rows"] = merged_common
                _REPORT["rows"] = tuple(sorted(set(_REPORT.get("rows") or ()) | set(merged_common)))
            if common_staged_nax_rows is not None:
                _REPORT["staged_nax_rows"] = tuple(sorted(common_staged_nax_rows))
            if report["declined"]:
                pdecl = dict(_REPORT.get("partial_rows_declined") or {})
                for k_why, cnt in report["declined"].items():
                    pdecl[k_why] = pdecl.get(k_why, 0) + cnt
                _REPORT["partial_rows_declined"] = pdecl
            if report["staged_nax_declined"]:
                sdecl = dict(_REPORT.get("staged_nax_declined") or {})
                for k_why, cnt in report["staged_nax_declined"].items():
                    sdecl[k_why] = sdecl.get(k_why, 0) + cnt
                _REPORT["staged_nax_declined"] = sdecl
            if report["wide_fused_route_declined"]:
                wdecl = dict(_REPORT.get("wide_fused_route_declined") or {})
                for k_why, cnt in report["wide_fused_route_declined"].items():
                    wdecl[k_why] = wdecl.get(k_why, 0) + cnt
                _REPORT["wide_fused_route_declined"] = wdecl
    else:
        _REPORT.clear()
        _REPORT.update(_clone_report_snapshot(report))
    return report


def serves(block: Any, rows: Optional[int] = None, dtype: Any = None) -> bool:
    """True when ``block`` was bound by :func:`install` and supports ``(rows, dtype)``."""

    bound_rows = getattr(block, _ATTR, None)
    if not bound_rows:
        return False
    if rows is not None and int(rows) not in bound_rows:
        return False
    if dtype is not None and dtype != getattr(block, _DTYPE_ATTR, None):
        return False
    return launch_cuts.on_gpu()


def checked(block: Any, rows: int) -> bool:
    """Whether this width has been through its check here, passed or refused."""

    return int(rows) in (getattr(block, _ATTR, None) or ()) or int(rows) in (getattr(block, _CHECKED_ATTR, None) or ())


def serves_in_pieces(block: Any, rows: int, dtype: Any = None) -> bool:
    """Whether a wide check can run ``PIECE`` rows at a time on the kernels proven at load."""

    rest = int(rows) % PIECE
    return PIECE < int(rows) <= MAX_ROWS and serves(block, PIECE, dtype) and (not rest or serves(block, rest, dtype))


def in_pieces(
    block: Any,
    x: mx.array,
    hyper: Optional[mx.array] = None,
    inject: Optional[mx.array] = None,
    *,
    down_mode: str = "auto",
) -> mx.array:
    """A wide check on the kernels proven at load, ``PIECE`` rows at a time. No row depends on another, so
    these are the bits the same rows get in a narrow check."""

    flat = [a if a is None else a.reshape(1, -1, a.shape[-1]) for a in (x, hyper, inject)]
    parts = [
        forward(block, *(a if a is None else a[:, first : first + PIECE] for a in flat), down_mode=down_mode)
        for first in range(0, int(flat[0].shape[1]), PIECE)
    ]
    return mx.concatenate(parts, axis=1).reshape(*(x if hyper is None else hyper).shape)


def reset_state() -> None:
    _ENGAGED.clear()
    _REPORT.clear()


def _probe() -> Optional[str]:
    """Lightweight synthetic probe verifying CSR grouping + coalesced GLU/down/reduce."""

    keys = mx.random.split(mx.random.key(6201), 6)
    m, h, inter, e, k = 4, 2048, 512, 16, 8
    eids = mx.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 8, 9, 10, 11, 12],
            [0, 2, 4, 6, 8, 10, 12, 14],
            [1, 3, 5, 7, 9, 11, 13, 15],
        ],
        dtype=mx.uint32,
    )
    groups = group_expert_pairs(eids, e)
    mx.eval(groups.num_unique)
    if int(groups.num_unique.item()) != 16:
        return f"grouping num_unique={int(groups.num_unique.item())}, expected 16"
    x = (mx.random.normal((m, h), key=keys[0]) * 2.0).astype(mx.bfloat16)
    gu_w = mx.random.randint(-(2**31), 2**31 - 1, (e, 2 * inter, h // 8), dtype=mx.int32, key=keys[1]).view(mx.uint32)
    gu_s = (mx.random.uniform(shape=(e, 2 * inter, h // 32), key=keys[2]) * 0.05).astype(mx.bfloat16)
    gu_b = (-mx.random.uniform(shape=(e, 2 * inter, h // 32), key=keys[3]) * 0.05).astype(mx.bfloat16)
    got_rh = grouped_routed_glu(x, gu_w, gu_s, gu_b, groups, top_k=k, bits=4, group_size=32)
    gu_ref = mx.gather_qmm(
        x[:, None, None, :], gu_w, gu_s, gu_b,
        rhs_indices=eids, transpose=True, group_size=32, bits=4, mode="affine", sorted_indices=False,
    )
    g_ref, u_ref = mx.split(gu_ref, 2, axis=-1)
    want_rh = (nn.silu(g_ref) * u_ref).reshape(m, k, inter)
    mx.eval(got_rh, want_rh)
    if not launch_cuts.bits_equal(want_rh, got_rh):
        return "coalesced routed GLU differs from stock gather_qmm + silu"
    # Verify wide E=512, M=8 single-TG route_tail_grouped dispatch (tests the
    # 512-thread non-NAX cap on M1/M2 and 1024-thread NAX path on M5).
    for probe_dtype in SUPPORTED_DTYPES:
        rt_logits = (mx.random.normal((8, 512), key=keys[4]) * 1.5).astype(probe_dtype)
        rt_ids, rt_scores, _, rt_groups = route_tail_grouped(
            rt_logits, None, None, top_k=10, norm_topk_prob=True
        )
        ref_gates = mx.softmax(rt_logits, axis=-1, precise=True)
        ref_ids = mx.argpartition(ref_gates, kth=-10, axis=-1)[..., -10:].astype(mx.uint32)
        ref_scores = mx.take_along_axis(ref_gates, ref_ids, axis=-1)
        ref_scores = (ref_scores / ref_scores.sum(axis=-1, keepdims=True)).astype(probe_dtype)
        mx.eval(rt_ids, rt_scores, rt_groups.num_unique, ref_ids, ref_scores)
        if not launch_cuts.bits_equal(ref_ids, rt_ids):
            return f"route_tail_grouped (e=512, m=8, {probe_dtype}) expert_ids differ from stock"
        if not launch_cuts.bits_equal(ref_scores, rt_scores):
            return f"route_tail_grouped (e=512, m=8, {probe_dtype}) route_scores differ from stock"
    return None


launch_cuts.register(
    CUT,
    "A",
    "expert-coalesced + shared-fused MoE verify kernels (3L M<=3, 4L M=4..10, 5L M=11..16, indirect M=17..64)",
    _probe,
)


__all__ = [
    "BARE_SPEED",
    "CUT",
    "ExpertGroups",
    "FOLD_ROUTE_MAX_ROWS",
    "GroupedMoeGeometry",
    "GroupedMoePacking",
    "LOSSLESS_STAGED_NAX_MIN_ROWS",
    "MAX_PAIRS",
    "MAX_ROWS",
    "MAX_TOP_K",
    "MIN_ROWS",
    "MIN_TOP_K",
    "OPTIMIZED_QUALITY",
    "OPTIMIZED_SPEED",
    "SUPPORTED_BITS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_GROUPS",
    "can_fold_route",
    "checked",
    "extend",
    "folded_route_glu_shared",
    "forward",
    "fused_routed_down_shared",
    "gate_table",
    "geometry_of",
    "group_expert_pairs",
    "group_expert_pairs_standalone_metal",
    "grouped_down_col_tiles",
    "grouped_glu_col_tiles",
    "grouped_routed_down",
    "grouped_routed_down_standalone_metal",
    "grouped_routed_glu",
    "grouped_routed_glu_shared",
    "grouped_routed_glu_standalone_metal",
    "in_pieces",
    "install",
    "one_expert_view",
    "packing_of",
    "reduce_precomputed_shared_residual",
    "reduce_precomputed_standalone_metal",
    "reduce_shared_residual",
    "reset_state",
    "route_logits",
    "route_logits_shared",
    "route_logits_shared_standalone_metal",
    "route_tail_grouped",
    "route_tail_grouped_standalone_metal",
    "routed_uses_fast",
    "serves",
    "serves_in_pieces",
    "silu_table",
    "supported",
    "wide_direct_schedule_standalone_metal",
]
