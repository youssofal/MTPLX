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

"""Flash-Next's routed experts at prefill chunk width: both products on per-expert tiles.

A prefill chunk routes every token to ten experts, sorts the routed rows by
expert and runs two quantized products over them: gate/up (2,560 to 1,280,
then ``silu(gate) * up``) and down (640 to 2,560).  Together they are four
fifths of the experts block, and the block is three tenths of a long prompt's
prefill.  Four things in how those products are tiled cost time that is not
arithmetic:

* **The down product crosses expert boundaries.**  MLX's sorted gather cuts
  the sorted rows into 64-row tiles wherever they fall.  A tile that holds
  rows of two experts dequantizes a full weight tile for each and runs its
  32-row halves once for each.  Here every tile holds rows of ONE expert (an
  expert's run is cut into its own tiles), as the shipped gate/up kernel
  already does.
* **A weight tile serves 64 rows whatever the expert holds.**  An expert with
  80 rows dequantizes every weight tile twice, and its packed weights (2.5 MB
  for gate/up) are read from memory twice.  Here a threadgroup holds ``RG``
  row groups, and every row group multiplies against the one dequantized
  weight tile, so one dequantize and one read of the weights serve more rows.
* **Every product pays for two operand loads.**  The tensor units multiply a
  16-row token fragment by two 16-column weight fragments at a time.  With a
  32 by 32 output tile per simdgroup, each such product needs one token
  fragment and one weight fragment loaded; those loads are as much of the
  kernel as the products.  Here a simdgroup's output tile is ``16 * TM`` rows
  by ``16 * TN`` columns (32 or 64 each way): at 64 columns a token fragment
  is loaded once for two products, at 64 rows a weight fragment is.
* **Dequantize and multiply take turns.**  Each 64-deep K block was
  dequantize, barrier, multiply, barrier.  Here the weight tile can be
  double-buffered: while the tensor units multiply block ``k`` the loading
  threads dequantize block ``k + 1`` into the other buffer, with one barrier
  per block.

Two smaller ones: a partial tile computes only its live 16-row fragments
(a half with five live rows used to compute 32), and a gate value and its up
value are accumulated by the same lane, so the activation needs no hand-off
through threadgroup memory.

None of this touches the arithmetic.  Every output element is still the same
dot product: weights dequantized by MLX's own ``dequantize`` (one scale and
bias per quantization group, as its loader calls it), activations and weights
fed to MLX's own tensor-unit multiply-accumulate in 16-wide K fragments in
ascending order, accumulated in float32 and rounded to the activation dtype
once at the end; for gate/up the epilogue applies MLX's own ``Sigmoid`` and
``Multiply`` functors with a rounding after each, as ``nn.silu(gate) * up``
does.  The templates are compiled from the installed MLX's headers (read at
first use by ``moe_sorted_gather_nax``; nothing of MLX is copied into this
tree).  The result is bit-identical to ``mx.gather_qmm(...,
sorted_indices=True)`` and to the shipped gate/up kernel.  That is proven per
process, not assumed: the first call of every compiled instantiation in each
row regime runs both ways on the caller's own rows, the tile kernel and the
shipped chain, and compares every bit; a mismatch or a compile failure turns
that instantiation off for the process, printed once and counted, and the
shipped path serves.

Where it runs: affine weights of 4 or 8 bits in groups of 32, 64 or 128, bf16
or fp16 rows, K and N multiples of 64, and calls of at least :func:`min_rows`
routed rows.  It never looks at what a row holds, so text rows, image rows
and a short last chunk take the same path.

**Without tensor units (M1 to M4)** the same idea runs on MLX's simdgroup
matrix templates (``_SIMD_SOURCE``).  There the shipped path is MLX's own
sorted gather, which works in tiles of 16 rows by 32 columns: every 16 rows
dequantize their expert's weight tile again, a tile that holds rows of two
experts runs its whole K loop once for each, and the token rows are first
copied in sorted order (210 MB at a 4,096-row chunk).  Here a tile is one
expert's rows, 64 to 128 of them, against one dequantized 64-row weight tile,
with 32 by 32 outputs a simdgroup (16 multiply-accumulates per operand load
where the 16 by 16 tile has four), and the token rows are read in place
through the row map.  The arithmetic is MLX's for that path: its block
multiply-accumulate over 8-wide K fragments in ascending order into float32,
one rounding at the end; for gate/up the lane that holds a gate value holds
its up value, and the same epilogue as on tensor units applies MLX's own
``Sigmoid`` and ``Multiply`` functors, so the full-width gate/up output
(105 MB at a 4,096-row chunk) is never written there either.  Proven per
process the same way.

Switches (unset: both on where the GPU has tensor units, both off on an M1 to
M4 Mac, see ``_DEFAULT_ON``; ``0`` turns a lever off, ``1`` turns it on):

``MTPLX_QWEN4_PREFILL_MOE_DOWN_TILES=1``
    the down product on this kernel instead of MLX's sorted gather.
``MTPLX_QWEN4_PREFILL_MOE_GATEUP_TILES=1``
    the gate/up product on this kernel instead of the shipped 64-row one.
``MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN``
    a measuring knob, never a product setting: ``tm=2,tn=4,rg=3,db=1,tx=0``
    forces the tiling of both products (see :class:`Plan`); unset,
    :func:`plan` picks it from rows per expert.
"""

from __future__ import annotations

import contextlib
import os
import sys
import weakref
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Iterator, NamedTuple

import mlx.core as mx
import numpy as np

from mtplx import nax_detect

__all__ = [
    "DirectTileSchedule",
    "ENV_FUSED_OUT_H32",
    "ENV_ONE_EXPERT_VIEW",
    "ENV_SMODE_MOE_A8",
    "ENV_SMODE_MOE_A8_MIN_ROWS",
    "direct_max_tiles",
    "direct_tile_schedule_from_sorted",
    "down",
    "down_enabled",
    "fused_out_h32_enabled",
    "gate_up",
    "gate_up_a8",
    "gate_up_a8_applies",
    "gate_up_enabled",
    "min_rows",
    "moe_a8_min_rows",
    "moe_a8_reference_np",
    "one_expert_view_enabled",
    "one_expert_view_if_aliased",
    "plan",
    "prefill_moe_tiles_nax_standalone_metal",
    "prefill_moe_tiles_simd_standalone_metal",
    "quantize_tokens_a8",
    "smode_moe_a8_enabled",
    "smode_moe_a8_prefill_active",
    "smode_moe_a8_prefill_scope",
    "stats",
    "switch_down",
    "switch_gate_up",
    "warmup_lut4_canary",
]

ENV_DOWN = "MTPLX_QWEN4_PREFILL_MOE_DOWN_TILES"
ENV_GATE_UP = "MTPLX_QWEN4_PREFILL_MOE_GATEUP_TILES"
ENV_PLAN = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN"
ENV_PLAN_GATEUP = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_GATEUP"
ENV_PLAN_DOWN = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN_DOWN"
#: A diagnostic of its own (mtplx.kernels.prefill_moe_route_stats), read here
#: because this is the one place the model hands over the sorted routing.
ENV_ROUTE_STATS = "MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS"
#: Opt-in S-Mode dynamic per-group INT8 activation MoE Gate+Up prefill (Q4/Q6/Q8).
ENV_SMODE_MOE_A8 = "MTPLX_SMODE_MOE_A8_PREFILL"
ENV_SMODE_MOE_A8_MIN_ROWS = "MTPLX_SMODE_MOE_A8_MIN_ROWS"
#: Fused output block-32 FWHT epilogue inside ``switch_gate_up`` feeding ``lut4_lm`` ``down_proj``.
ENV_FUSED_OUT_H32 = "MTPLX_PREFILL_MOE_FUSED_OUT_H32"
#: Optional one-expert ``w[:1]`` view binding to avoid MLX's 50 MB CB split cap.
ENV_ONE_EXPERT_VIEW = "MTPLX_MOE_ONE_EXPERT_VIEW_BIND"
_PREROTATED_H: ContextVar[tuple[Any, Any, Any, int, str] | None] = ContextVar(
    "mtplx_prefill_moe_prerotated_h", default=None
)
_VERIFY_SCHEDULE: ContextVar["DirectTileSchedule | None"] = ContextVar(
    "mtplx_prefill_moe_verify_schedule", default=None
)
_VERIFY_WIDE_EXPERTS = 256
_VERIFY_WIDE_MIN_ROWS = 136  # strictly above moe_grouped_verify MAX_ROWS=16 * top_k=8 = 128
_VERIFY_WIDE_MAX_ROWS = 1023  # < 4 * 256 routed pairs (mean < 4 rows/expert)
_VERIFY_WIDE_HIDDEN = 2048
_VERIFY_WIDE_INTER = 512
_SIGN_DTYPES = (mx.int8, mx.bfloat16, mx.float16, mx.float32)
_ONE_EXPERT_VIEW_MIN_BYTES = 50 * 1024 * 1024
_A8_BITS = (4, 6, 8)
_A8_GROUPS = (32, 64, 128)
_A8_BM = 64
_A8_BM_WIDE = 96
_A8_BN = 64
_A8_BK = 64
_A8_THREADS = 128  # 4 simdgroups (6 -> 192 wide), <= 704 M1 ceiling
_A8_DEFAULT_MIN_ROWS = 1024
_A8_MIN_ROUTES_PER_EXPERT = 6
_FALSY = frozenset({"0", "false", "no", "off", "disabled"})
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_SMODE_MOE_A8_ACTIVE: ContextVar[bool] = ContextVar(
    "mtplx_smode_moe_a8_prefill_active", default=False
)
_ALIAS_VERIFIED_IDS: dict[int, tuple[Any, tuple[int, ...], str, bool]] = {}

BN = 64
BK = 64
_BITS = (4, 8)
_GROUPS = (32, 64, 128)
_LUT4_GROUPS = (32, 64)
_LUT4_MODES = ("affine", "lut4_lm")
_DTYPES = (mx.bfloat16, mx.float16)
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
_LUT4_HEADER = r"""
#ifndef MTPLX_PREFILL_LM4_DEFINED
#define MTPLX_PREFILL_LM4_DEFINED
constant half kMtplxLm4Mag[8] = {
    0.12841796875h, 0.387939453125h, 0.65673828125h, 0.9423828125h,
    1.255859375h,   1.6181640625h,   2.068359375h,   2.732421875h
};

template <typename T, typename ST, int CH_BYTES>
inline void mtplx_dequantize_lut4_tg256(
    const device uint8_t* src,
    const ST scale_val,
    const threadgroup half2* lut2,
    threadgroup T* dst
) {
    if constexpr (CH_BYTES == 16) {
        const uint4 p = *reinterpret_cast<const device uint4*>(src);
        const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
        if constexpr (metal::is_same<T, half>::value && metal::is_same<ST, half>::value) {
            const half2 sc = half2(scale_val);
            threadgroup half2* d2 = reinterpret_cast<threadgroup half2*>(dst);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = ws[w];
                d2[w * 4 + 0] = lut2[v & 0xFFu] * sc;
                d2[w * 4 + 1] = lut2[(v >> 8u) & 0xFFu] * sc;
                d2[w * 4 + 2] = lut2[(v >> 16u) & 0xFFu] * sc;
                d2[w * 4 + 3] = lut2[v >> 24u] * sc;
            }
        } else {
            const float sc = float(scale_val);
            threadgroup vec<T, 2>* d2 = reinterpret_cast<threadgroup vec<T, 2>*>(dst);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = ws[w];
                const half2 q0 = lut2[v & 0xFFu];
                const half2 q1 = lut2[(v >> 8u) & 0xFFu];
                const half2 q2 = lut2[(v >> 16u) & 0xFFu];
                const half2 q3 = lut2[v >> 24u];
                d2[w * 4 + 0] = vec<T, 2>(static_cast<T>(float(q0.x) * sc), static_cast<T>(float(q0.y) * sc));
                d2[w * 4 + 1] = vec<T, 2>(static_cast<T>(float(q1.x) * sc), static_cast<T>(float(q1.y) * sc));
                d2[w * 4 + 2] = vec<T, 2>(static_cast<T>(float(q2.x) * sc), static_cast<T>(float(q2.y) * sc));
                d2[w * 4 + 3] = vec<T, 2>(static_cast<T>(float(q3.x) * sc), static_cast<T>(float(q3.y) * sc));
            }
        }
    } else if constexpr ((CH_BYTES & 3) == 0) {
        const device uint32_t* wp = reinterpret_cast<const device uint32_t*>(src);
        threadgroup vec<T, 2>* d2 = reinterpret_cast<threadgroup vec<T, 2>*>(dst);
        if constexpr (metal::is_same<T, half>::value && metal::is_same<ST, half>::value) {
            const half2 sc = half2(scale_val);
            #pragma unroll
            for (int w = 0; w < CH_BYTES / 4; ++w) {
                const uint32_t v = wp[w];
                d2[w * 4 + 0] = lut2[v & 0xFFu] * sc;
                d2[w * 4 + 1] = lut2[(v >> 8u) & 0xFFu] * sc;
                d2[w * 4 + 2] = lut2[(v >> 16u) & 0xFFu] * sc;
                d2[w * 4 + 3] = lut2[v >> 24u] * sc;
            }
        } else {
            const float sc = float(scale_val);
            #pragma unroll
            for (int w = 0; w < CH_BYTES / 4; ++w) {
                const uint32_t v = wp[w];
                const half2 q0 = lut2[v & 0xFFu];
                const half2 q1 = lut2[(v >> 8u) & 0xFFu];
                const half2 q2 = lut2[(v >> 16u) & 0xFFu];
                const half2 q3 = lut2[v >> 24u];
                d2[w * 4 + 0] = vec<T, 2>(static_cast<T>(float(q0.x) * sc), static_cast<T>(float(q0.y) * sc));
                d2[w * 4 + 1] = vec<T, 2>(static_cast<T>(float(q1.x) * sc), static_cast<T>(float(q1.y) * sc));
                d2[w * 4 + 2] = vec<T, 2>(static_cast<T>(float(q2.x) * sc), static_cast<T>(float(q2.y) * sc));
                d2[w * 4 + 3] = vec<T, 2>(static_cast<T>(float(q3.x) * sc), static_cast<T>(float(q3.y) * sc));
            }
        }
    } else {
        const float sc = float(scale_val);
        #pragma unroll
        for (int i = 0; i < CH_BYTES; ++i) {
            const half2 p = lut2[src[i]];
            dst[2 * i]     = static_cast<T>(float(p.x) * sc);
            dst[2 * i + 1] = static_cast<T>(float(p.y) * sc);
        }
    }
}
template <typename OST>
inline float4 mtplx_ld_sign4(const device OST* p) {
    return float4(*reinterpret_cast<const device vec<OST, 4>*>(p));
}

template <typename OST>
inline float4 mtplx_ld_sign4(const constant OST* p) {
    return float4(*reinterpret_cast<const constant vec<OST, 4>*>(p));
}

inline float4 mtplx_fwht16_nax(float4 v, short coord_x) {
    const float4 a(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    const float4 b(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    const float4 p4 = metal::simd_shuffle_xor(b, ushort(1));
    const bool s4 = (coord_x & 4) != 0;
    const float4 c = s4 ? (p4 - b) : (b + p4);
    const float4 p8 = metal::simd_shuffle_xor(c, ushort(8));
    const bool s8 = (coord_x & 8) != 0;
    return s8 ? (p8 - c) : (c + p8);
}

inline void mtplx_fwht32_quad(thread float4& v0, thread float4& v1, uint sub) {
    const float4 a0(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    const float4 a1(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    const float4 b0(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    const float4 b1(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    const float4 p4_0 = metal::simd_shuffle_xor(b0, ushort(1));
    const float4 p4_1 = metal::simd_shuffle_xor(b1, ushort(1));
    const bool s4 = (sub & 1u) != 0u;
    const float4 c0 = s4 ? (p4_0 - b0) : (b0 + p4_0);
    const float4 c1 = s4 ? (p4_1 - b1) : (b1 + p4_1);
    const float4 p8_0 = metal::simd_shuffle_xor(c0, ushort(2));
    const float4 p8_1 = metal::simd_shuffle_xor(c1, ushort(2));
    const bool s8 = (sub & 2u) != 0u;
    const float4 d0 = s8 ? (p8_0 - c0) : (c0 + p8_0);
    const float4 d1 = s8 ? (p8_1 - c1) : (c1 + p8_1);
    constexpr float INV_SQRT32 = 0.17677669529663689f;
    v0 = (d0 + d1) * INV_SQRT32;
    v1 = (d0 - d1) * INV_SQRT32;
}
#endif
"""
_STATS: dict[str, int] = {
    "down_calls": 0,
    "gate_up_calls": 0,
    "gate_up_a8_calls": 0,
    "fused_out_h32_calls": 0,
    "one_expert_views_bound": 0,
    "direct_tile_scans": 0,
    "direct_tile_launches": 0,
    "direct_tile_indirect_launches": 0,
    "direct_schedule_reuses": 0,
    "fallbacks": 0,
    "checks": 0,
    "check_failures": 0,
}
_CHECKED: dict[tuple, bool] = {}


class DirectTileSchedule(NamedTuple):
    """Single-launch direct per-expert BM=32 tile descriptors and 24-byte indirect grid."""

    tile_desc: mx.array      # [max_tiles, 4] uint32: (row0, expert, tile_rows, 0), tail-zeroed
    tile_count: mx.array     # [1] uint32: active tile count
    indirect_grid: mx.array  # [6] uint32: (col_gu, active, 1, col_dn, active, 1)
    bm: int
    experts: int
    rows: int
    max_tiles: int
    col_gu: int
    col_dn: int
    idx: mx.array | None = None


def direct_max_tiles(rows: int, experts: int, bm: int) -> int:
    """Tight worst-case tile count across ``experts`` for ``rows`` routed pairs and tile height ``bm``."""

    p, e, h = int(rows), int(experts), int(bm)
    if p <= 0 or e <= 0 or h <= 0:
        raise ValueError(f"direct_max_tiles requires positive rows/experts/bm, got {(p, e, h)}")
    present = min(e, p)
    return present + (p - present) // h


class Plan(NamedTuple):
    """How one product is tiled.

    A simdgroup holds an output tile of ``16 * tm`` rows by ``16 * tn``
    columns (``tm`` and ``tn`` are 2 or 4).  A threadgroup stages 64 weight
    rows, so it has ``4 // tn`` column groups and ``rg`` row groups: its
    tile is ``16 * tm * rg`` rows tall.  ``db``: the weight tile is
    double-buffered.  ``tx``: tiles across the grid's x axis (0 = output
    columns across x, one tile per grid row).
    """

    tm: int
    tn: int
    rg: int
    db: bool
    tx: int

    @property
    def tile_rows(self) -> int:
        return 16 * self.tm * self.rg

    @property
    def threads(self) -> int:
        return 32 * self.rg * (4 // self.tn)

    @property
    def loading_threads(self) -> int:
        """The threads that dequantize: the largest power of two the
        threadgroup holds, at most 256 (each then owns a whole number of
        packed bytes of the 64-row weight tile)."""

        lt = 32
        while lt * 2 <= min(self.threads, 256):
            lt *= 2
        return lt

    def valid(self) -> bool:
        return (
            self.tm in (2, 4)
            and self.tn in (2, 4)
            and 1 <= self.rg <= 16
            and 32 <= self.threads <= 1024
            and self.tx >= 0
        )


_VERIFY_WIDE_PLAN = Plan(2, 2, 1, False, 0)
_VERIFY_WIDE_COL_GU = _VERIFY_WIDE_INTER // (BN // 2)
_VERIFY_WIDE_COL_DN = _VERIFY_WIDE_HIDDEN // BN


def stats() -> dict[str, int]:
    return dict(_STATS)


#: Levers that are on when their switch is unset, per kernel path.  A switch
#: set to 0 always turns its lever off (the A/B arm), a switch set to 1 always
#: turns it on.  The two paths have their own sets: a lever proven on tensor
#: units is not thereby proven on an M1 to M4 Mac.  On tensor units both
#: products run on per-expert tiles.  The M1 to M4 set is empty until the tiles
#: have been through a real-pack boot under the rehearsal switch.
_DEFAULT_ON: dict[str, frozenset[str]] = {
    "tensor_units": frozenset(
        {"MTPLX_QWEN4_PREFILL_MOE_DOWN_TILES", "MTPLX_QWEN4_PREFILL_MOE_GATEUP_TILES"}
    ),
    "simd": frozenset(),
}


def _truthy(name: str) -> bool:
    raw = (os.environ.get(name) or "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw or not (_DEFAULT_ON["tensor_units"] or _DEFAULT_ON["simd"]):
        return False
    return name in _DEFAULT_ON["tensor_units" if nax_detect.nax_available() else "simd"]


def down_enabled(*, mode: str = "affine") -> bool:
    if str(mode) == "lut4_lm":
        return True
    return _truthy(ENV_DOWN)


def gate_up_enabled(*, mode: str = "affine") -> bool:
    if str(mode) == "lut4_lm":
        return True
    return _truthy(ENV_GATE_UP)


def fused_out_h32_enabled() -> bool:
    """True when ``switch_gate_up`` fuses ``down_proj``'s block-32 FWHT into its epilogue."""

    raw = (os.environ.get(ENV_FUSED_OUT_H32) or "").strip().lower()
    if raw in _FALSY:
        return False
    return True


def _verify_wide_direct_ready() -> bool:
    """True on GPU NAX when no explicit plan override forces a non-BM=32 plan."""

    if not mx.metal.is_available():
        return False
    try:
        on_gpu = mx.default_device() == mx.gpu
    except Exception:
        return False
    return on_gpu and _path() == "tensor_units" and _forced_plan(paired=True) is None and _forced_plan(paired=False) is None


def _verify_wide_lut4_applies(
    rows: int, experts: int, *, paired: bool, k: int, out_cols: int,
    bits: int, group_size: int, dtype: Any, is_lut4: bool, up: Any = None, row_map: Any = None,
) -> bool:
    """True strictly for the shipping Qwen4-35B NAX wide ``lut4_lm`` ``decode_verify`` class."""

    if (
        not is_lut4 or int(bits) != 4 or int(group_size) != 32 or dtype not in _DTYPES
        or int(experts) != _VERIFY_WIDE_EXPERTS
        or not (_VERIFY_WIDE_MIN_ROWS <= int(rows) <= _VERIFY_WIDE_MAX_ROWS)
    ):
        return False
    if paired:
        if up is not None or int(k) != _VERIFY_WIDE_HIDDEN or int(out_cols) != _VERIFY_WIDE_INTER:
            return False
    elif row_map is not None or int(k) != _VERIFY_WIDE_INTER or int(out_cols) != _VERIFY_WIDE_HIDDEN:
        return False
    if not _verify_wide_direct_ready():
        return False
    from mtplx.attention_context import current_attention_phase

    return current_attention_phase() == "decode_verify"


def min_rows(*, mode: str = "affine") -> int:
    """The fewest routed rows a call needs (1 for ``lut4_lm``, shipped floor for affine)."""

    if str(mode) == "lut4_lm":
        return 1
    from mtplx.kernels import moe_sorted_gather_nax

    return moe_sorted_gather_nax.min_rows()


def _parse_plan_env(env_name: str) -> Plan | None:
    raw = (os.environ.get(env_name) or "").strip().lower()
    if not raw:
        return None
    fields: dict[str, int | None] = {"tm": 2, "tn": 2, "rg": None, "db": 1, "tx": 0}
    try:
        for part in raw.split(","):
            key, _, value = part.partition("=")
            if key.strip() not in fields:
                return None
            fields[key.strip()] = int(value)
    except ValueError:
        return None
    if fields["rg"] is None:
        return None
    forced = Plan(
        int(fields["tm"] or 2),
        int(fields["tn"] or 2),
        int(fields["rg"]),
        bool(fields["db"]),
        int(fields["tx"] or 0),
    )
    return forced if forced.valid() else None


def _forced_plan(*, paired: bool | None = None) -> Plan | None:
    if paired is True:
        specific = _parse_plan_env(ENV_PLAN_GATEUP)
        if specific is not None:
            return specific
    elif paired is False:
        specific = _parse_plan_env(ENV_PLAN_DOWN)
        if specific is not None:
            return specific
    return _parse_plan_env(ENV_PLAN)


def _gpu_core_count() -> int:
    try:
        from mtplx.kernels.moe_persistent_m27 import gpu_core_count

        return int(gpu_core_count())
    except Exception:
        return 0


def _is_dual_die_80c(gpu_cores: int | None = None) -> bool:
    """True on high-core tensor-unit Apple Silicon (e.g. 80-core M5 Ultra)."""
    if gpu_cores is not None:
        return int(gpu_cores) >= 65
    return nax_detect.nax_available() and _gpu_core_count() >= 65


def plan(
    rows: int,
    experts: int,
    *,
    paired: bool,
    bits: int = 4,
    gpu_cores: int | None = None,
    lut4: bool = False,
    verify: bool = False,
) -> Plan:
    """The tiling for a call of ``rows`` routed rows over ``experts`` experts.

    Tile height follows mean rows per expert: a taller tile shares one
    dequantized weight tile between more rows, and leaves row groups waiting
    when an expert holds few.  The host cannot see the real spread without
    waiting for the router, so the mean decides.

    On 80-core dual-die Apple Silicon (``gpu_cores >= 65``), both 4-bit and
    8-bit routed MoE prefill tiles scale up to 256-thread (``LT=256``) plans
    so every thread participates in weight dequantization (halving 8-bit
    dequantize bytes per loader thread from 32 B to 16 B and eliminating the
    64 idle loader threads of ``rg=3``) and amortizing weight reads across
    wider tiles on 4K/8K prefill chunks.  M5 Max (40 cores) and M1-M4 keep
    their exact measured plans unchanged.
    """

    forced = _forced_plan(paired=paired)
    if forced is not None:
        return forced
    per_expert = rows // max(1, experts)
    if lut4 and verify and per_expert < 4:
        return _VERIFY_WIDE_PLAN
    if not _is_dual_die_80c(gpu_cores):
        if per_expert < 48:
            return Plan(2, 2, 2, True, 32)
        if paired:
            return Plan(2, 2, 3, True, 0)
        # The down product is ten K blocks deep and 2,560 columns wide: a simdgroup
        # that holds 64 columns loads each row fragment once for two products.
        return Plan(2, 4, 4, True, 32)

    b = int(bits)
    if per_expert < 48:
        return Plan(2, 2, 2, True, 32)
    if paired:
        # Measured 80c dual-die gate/up winners (Class A bit-exact, tx=32 L2 swizzle):
        # - 8b 8K/16K chunks (per_expert >= 128): BM=256, LT=256, tx=32 (+3.5% 16K PP).
        # - 4b (4K-16K) and 8b 4K: BM=128, LT=256, tx=32 (beats rg=8 on skewed real 4b 16K routing).
        if b >= 8 and per_expert >= 128:
            return Plan(2, 4, 8, True, 32)
        return Plan(2, 2, 4, True, 32)
    # Measured 80c dual-die down winners (Class A bit-exact, tx=32 L2 swizzle):
    # - 8b 8K/16K (per_expert >= 128): rg=8 (BM=256, LT=256); 8b 4K: wn=2 (rg=4, LT=256).
    # - 4b (4K-16K): wn=4 (tn=4, rg=4, tx=32) beats rg=6 on real 4b 16K prefill.
    if b >= 8:
        return Plan(2, 4, 8, True, 32) if per_expert >= 128 else Plan(2, 2, 4, True, 32)
    return Plan(2, 4, 4, True, 32)


# Template constants: T (row dtype), GS, BITS, KD (the reduction width), ND
# (rows of w per expert), UD and UOFF (rows per expert of wu and where its up
# rows start), OUTC (output columns), ED (experts), PAIR (gate/up with the
# activation), MAPPED (rows read through row_map), TMF, TNF, RG, DB, TX (see
# Plan) and LT (the threads that dequantize).
_SOURCE = r"""
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr short SK = 32;
    constexpr short TK = SK / 16;
    constexpr int WN = 4 / TNF;    // column groups over the staged 64 weight rows
    constexpr int SMR = 16 * TMF;  // rows a simdgroup holds
    constexpr int BM = SMR * RG;
    constexpr int PACK = get_pack_factor<BITS, 8>();
    constexpr int PACK_BYTES = get_bytes_per_pack<BITS>();
    constexpr int BK_PAD = BK + 16 / sizeof(T);
    constexpr int TILE = BN * BK_PAD;
    constexpr int ROW_BYTES = KD * PACK_BYTES / PACK;
    constexpr int ROW_GROUPS = KD / GS;
    constexpr int K_IT = KD / BK;
    // The weight tile of one K block is BN rows of BKB packed bytes.  Each
    // loading thread owns PER of them, in NCH chunks of CH bytes; a chunk
    // lies in one row and one quantization group.
    constexpr int BKB = BK * PACK_BYTES / PACK;
    constexpr int PER = BN * BKB / LT;
    constexpr int GB = GS * PACK_BYTES / PACK;
    constexpr int CH0 = PER < GB ? PER : GB;
    constexpr int CH = CH0 < BKB ? CH0 : BKB;
    constexpr int NCH = PER / CH;
    constexpr int CH_VALUES = CH * PACK / PACK_BYTES;
    // A threadgroup's 64 weight rows are 64 output columns, or (PAIR) 32 gate
    // rows and the 32 matching up rows: 32 output columns.
    constexpr int OUT_STEP = PAIR ? BN / 2 : BN;
    constexpr int COLS = OUTC / OUT_STEP;
    constexpr int THREADS = RG * WN * 32;

    alignas(16) threadgroup T w_tile[(DB ? 2 : 1) * TILE];
    threadgroup half2 lut2[LUT4 ? 256 : 1];

    int tile;
    int ct;
    if (TX > 0) {
        ct = int(threadgroup_position_in_grid.y) % COLS;
        tile = (int(threadgroup_position_in_grid.y) / COLS) * TX
            + int(threadgroup_position_in_grid.x);
    } else {
        ct = int(threadgroup_position_in_grid.x);
        tile = int(threadgroup_position_in_grid.y);
    }
    int expert;
    int row0;
    int tile_rows;
    if constexpr (DIRECT_TILES) {
        __MTPLX_DIRECT_BOUNDS_GUARD__
        // MLX binds short tables in constant memory. Preserve the address
        // space even when this branch is compiled out for prefix tables.
        row0 = int(tile_start[4 * tile]);
        expert = int(tile_start[4 * tile + 1]);
        tile_rows = int(tile_start[4 * tile + 2]);
        if (tile_rows <= 0) {
            return;
        }
    } else {
        if (tile >= int(tile_start[ED])) {
            return;
        }
        // The one expert whose rows this tile holds: the last expert whose first
        // tile is at or before it.
        int lo = 0;
        int hi = ED - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (int(tile_start[mid]) <= tile) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        expert = lo;
        row0 = int(row_start[expert]) + (tile - int(tile_start[expert])) * BM;
        tile_rows = min(int(BM), int(row_start[expert + 1]) - row0);
    }

    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const short rg = short(sg / WN);  // this simdgroup's rows of the tile
    const short cg = short(sg % WN);  // and its share of the 64 weight rows
    const short rows = short(clamp(tile_rows - int(rg) * SMR, 0, SMR));
    const short frags = short((rows + 15) / 16);

    // What this thread dequantizes in every K block (MLX's dequantize, one
    // scale and bias per chunk, or LUT4 TG-256 scale-only decode).
    const int slot = int(sg) * 32 + int(lane);
    if constexpr (LUT4) {
        for (int li = slot; li < 256; li += THREADS) {
            const uint lo_q = uint(li) & 0xFu;
            const uint hi_q = (uint(li) >> 4u) & 0xFu;
            const ushort lo_m = as_type<ushort>(kMtplxLm4Mag[lo_q & 7u]) | ushort((lo_q & 8u) << 12u);
            const ushort hi_m = as_type<ushort>(kMtplxLm4Mag[hi_q & 7u]) | ushort((hi_q & 8u) << 12u);
            lut2[li] = half2(as_type<half>(lo_m), as_type<half>(hi_m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const bool loads = slot < LT;
    const device uint8_t* ld_src[NCH];
    const device ST* ld_scale[NCH];
    const device T* ld_bias[NCH];
    int ld_value[NCH];
    int ld_dst[NCH];
    for (short c = 0; c < NCH; c++) {
        const int f = (loads ? slot : 0) * PER + int(c) * CH;
        const int r = f / BKB;
        const int b = f % BKB;
        const device uint8_t* w_src = (const device uint8_t*)w;
        const device ST* s_src = scales;
        const device T* b_src = nullptr;
        if constexpr (!LUT4) {
            b_src = biases;
        }
        size_t w_row = size_t(expert) * ND + size_t(ct) * BN + size_t(r);
        if (PAIR) {
            const size_t col = size_t(ct) * (BN / 2) + size_t(r % (BN / 2));
            if (r >= BN / 2) {
                w_src = (const device uint8_t*)wu;
                s_src = scales_u;
                if constexpr (!LUT4) {
                    b_src = biases_u;
                }
                w_row = size_t(expert) * UD + size_t(UOFF) + col;
            } else {
                w_row = size_t(expert) * ND + col;
            }
        }
        ld_src[c] = w_src + w_row * ROW_BYTES + b;
        ld_scale[c] = s_src + w_row * ROW_GROUPS;
        if constexpr (!LUT4) {
            ld_bias[c] = b_src + w_row * ROW_GROUPS;
        } else {
            ld_bias[c] = nullptr;
        }
        ld_value[c] = b * PACK / PACK_BYTES;
        ld_dst[c] = r * BK_PAD + ld_value[c];
    }
    const auto load_block = [&](const int k, threadgroup T* dst) {
        for (short c = 0; c < NCH; c++) {
            const int group = (k * BK + ld_value[c]) / GS;
            if constexpr (LUT4) {
                mtplx_dequantize_lut4_tg256<T, ST, CH>(
                    ld_src[c] + size_t(k) * BKB,
                    ld_scale[c][group],
                    lut2,
                    dst + ld_dst[c]);
            } else {
                dequantize<T, CH_VALUES, BITS>(
                    ld_src[c] + size_t(k) * BKB,
                    static_cast<T>(ld_scale[c][group]),
                    ld_bias[c][group],
                    dst + ld_dst[c]);
            }
        }
    };

    // The 16 staged weight rows behind each of this simdgroup's output
    // fragments.  PAIR: even fragments are gate rows, the next odd fragment the
    // matching up rows.
    short b_row[TNF];
    for (short n = 0; n < TNF; n++) {
        if (PAIR) {
            b_row[n] = short((n & 1) * (BN / 2) + int(cg) * 8 * TNF + (n / 2) * 16);
        } else {
            b_row[n] = short(int(cg) * 16 * TNF + n * 16);
        }
    }

    NAXTile<float, TMF, TNF> acc;
    acc.clear();

    // A lane holds rows (y, y + 8) and four consecutive columns from x of every
    // 16x16 fragment (MLX's fragment coordinates).  Its rows are fixed for the
    // whole K loop; rows past the tile read as zero.
    const short2 coord = BaseNAXFrag::get_coord();
    const device T* lane_rows[TMF][2];
    bool lane_live[TMF][2];
    for (short i = 0; i < TMF; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            lane_live[i][r] = local < rows;
            const int sorted_row = row0 + int(rg) * SMR + int(local);
            int source = 0;
            if (lane_live[i][r]) {
                if constexpr (MAPPED) {
                    source = int(row_map[sorted_row]);
                } else {
                    source = sorted_row;
                }
            }
            lane_rows[i][r] = x + size_t(source) * KD + coord.x;
        }
    }

    if constexpr (DB) {
        if (loads) {
            load_block(0, w_tile);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The K loop, compiled twice: for a simdgroup whose rows are all live (no
    // bounds) and for a partial or empty one.
    dispatch_bool(rows == SMR, [&](auto full) {
        for (int k = 0; k < K_IT; k++) {
            const threadgroup T* wb = w_tile;
            if constexpr (DB) {
                // Block k + 1 goes into the other buffer while block k is
                // multiplied; the barrier below closes both.
                if (loads && k + 1 < K_IT) {
                    load_block(k + 1, w_tile + ((k + 1) & 1) * TILE);
                }
                wb = w_tile + (k & 1) * TILE;
            } else {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (loads) {
                    load_block(k, w_tile);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            STEEL_PRAGMA_NO_UNROLL
            for (short kk = 0; kk < BK; kk += SK) {
                if (decltype(full)::value || frags > 0) {
                    NAXTile<T, TNF, TK> b;
                    volatile int keep_order;
                    const int col = k * BK + kk;
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TNF; n++) {
                        STEEL_PRAGMA_UNROLL
                        for (short j = 0; j < TK; j++) {
                            BaseNAXFrag::load(
                                b.frag_at(n, j),
                                wb + int(b_row[n]) * BK_PAD + kk,
                                int(BK_PAD),
                                Int<1>{},
                                short(0),
                                short(j * 16));
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short i = 0; i < TMF; i++) {
                        if (decltype(full)::value || i < frags) {
                            NAXTile<T, 1, TK> a;
                            STEEL_PRAGMA_UNROLL
                            for (short j = 0; j < TK; j++) {
                                thread auto& frag = a.frag_at(0, j);
                                STEEL_PRAGMA_UNROLL
                                for (short r = 0; r < 2; r++) {
                                    const device T* src = lane_rows[i][r] + col + j * 16;
                                    if constexpr (decltype(full)::value) {
                                        const vec<T, 4> tv = *reinterpret_cast<const device vec<T, 4>*>(src);
                                        frag[r * 4 + 0] = tv.x;
                                        frag[r * 4 + 1] = tv.y;
                                        frag[r * 4 + 2] = tv.z;
                                        frag[r * 4 + 3] = tv.w;
                                    } else if (lane_live[i][r]) {
                                        const vec<T, 4> tv = *reinterpret_cast<const device vec<T, 4>*>(src);
                                        frag[r * 4 + 0] = tv.x;
                                        frag[r * 4 + 1] = tv.y;
                                        frag[r * 4 + 2] = tv.z;
                                        frag[r * 4 + 3] = tv.w;
                                    } else {
                                        frag[r * 4 + 0] = T(0);
                                        frag[r * 4 + 1] = T(0);
                                        frag[r * 4 + 2] = T(0);
                                        frag[r * 4 + 3] = T(0);
                                    }
                                }
                            }
                            // Per output fragment: ascending 16-wide K fragments
                            // into float32, the order MLX's own tile product uses.
                            STEEL_PRAGMA_UNROLL
                            for (short n = 0; n < TNF; n += 2) {
                                STEEL_PRAGMA_UNROLL
                                for (short j = 0; j < TK; j++) {
                                    BaseNAXFrag::mma(
                                        acc.frag_at(i, n),
                                        acc.frag_at(i, n + 1),
                                        a.frag_at(0, j),
                                        metal::bool_constant<false>{},
                                        b.frag_at(n, j),
                                        b.frag_at(n + 1, j),
                                        metal::bool_constant<true>{});
                                }
                            }
                        }
                    }
                    (void)keep_order;
                }
            }

            if constexpr (DB) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    });

    if constexpr (PAIR && OUT_H32) {
        // Fuse block-32 Sylvester FWHT (with optional pre-rotation signs) directly into
        // the SwiGLU epilogue so downstream lut4_lm down_proj skips a standalone DRAM pass.
        // Every threadgroup covers OUT_STEP == BN / 2 == 32 contiguous output columns.
        // Bit-identical to storing T SwiGLU output then running mtplx_prefill_fwht32_vec.
        constexpr float INV_SQRT32 = 0.17677669529663689f;
        const int col_base = ct * (BN / 2);
        device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC + size_t(col_base);
        if constexpr (TNF == 4) {
            // WN == 1: one simdgroup holds all 32 columns (n=0: 0..15, n=2: 16..31).
            // Zero threadgroup memory and zero barriers required.
            if (rows > 0) {
                float4 s0(1.0f);
                float4 s1(1.0f);
                if constexpr (HAS_OUT_SIGNS) {
                    s0 = mtplx_ld_sign4(out_signs + col_base + coord.x);
                    s1 = mtplx_ld_sign4(out_signs + col_base + 16 + coord.x);
                }
                for (short i = 0; i < TMF; i++) {
                    for (short r = 0; r < 2; r++) {
                        const short row = i * 16 + coord.y + r * 8;
                        vec<T, 4> ov0, ov1;
                        for (short c = 0; c < 4; c++) {
                            const short e = r * 4 + c;
                            const T g0 = static_cast<T>(acc.frag_at(i, 0)[e]);
                            const T u0 = static_cast<T>(acc.frag_at(i, 1)[e]);
                            ov0[c] = Multiply()(Multiply()(g0, Sigmoid()(g0)), u0);
                            const T g1 = static_cast<T>(acc.frag_at(i, 2)[e]);
                            const T u1 = static_cast<T>(acc.frag_at(i, 3)[e]);
                            ov1[c] = Multiply()(Multiply()(g1, Sigmoid()(g1)), u1);
                        }
                        float4 v0 = float4(ov0);
                        float4 v1 = float4(ov1);
                        if constexpr (HAS_OUT_SIGNS) {
                            v0 *= s0;
                            v1 *= s1;
                        }
                        const float4 d0 = mtplx_fwht16_nax(v0, coord.x);
                        const float4 d1 = mtplx_fwht16_nax(v1, coord.x);
                        if (row < rows) {
                            *reinterpret_cast<device vec<T, 4>*>(out + size_t(row) * OUTC + coord.x) =
                                vec<T, 4>((d0 + d1) * INV_SQRT32);
                            *reinterpret_cast<device vec<T, 4>*>(out + size_t(row) * OUTC + 16 + coord.x) =
                                vec<T, 4>((d0 - d1) * INV_SQRT32);
                        }
                    }
                }
            }
        } else {
            // WN == 2 (TNF == 2): cg=0 holds cols 0..15, cg=1 holds cols 16..31.
            // Reuse dead w_tile to exchange only the final stride-16 half-block.
            // Barriers run unconditionally across all row groups (including rows == 0).
            if constexpr (!DB) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup float* h_s = reinterpret_cast<threadgroup float*>(w_tile);
            constexpr int W_TILE_FLOATS = ((DB ? 2 : 1) * TILE * int(sizeof(T))) / 4;
            const int half_off = int(cg) * 16;
            const int peer_off = (1 - int(cg)) * 16;
            float4 s_half(1.0f);
            if constexpr (HAS_OUT_SIGNS) {
                s_half = mtplx_ld_sign4(out_signs + col_base + half_off + coord.x);
            }
            if constexpr (RG * SMR * 36 <= W_TILE_FLOATS) {
                // Fast path (covers all default plans): single barrier for the whole tile.
                constexpr int H_STRIDE = 36;
                float4 d_loc[TMF][2];
                if (rows > 0) {
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            vec<T, 4> ov;
                            for (short c = 0; c < 4; c++) {
                                const short e = r * 4 + c;
                                const T gate = static_cast<T>(acc.frag_at(i, 0)[e]);
                                const T up = static_cast<T>(acc.frag_at(i, 1)[e]);
                                ov[c] = Multiply()(Multiply()(gate, Sigmoid()(gate)), up);
                            }
                            float4 v = float4(ov);
                            if constexpr (HAS_OUT_SIGNS) {
                                v *= s_half;
                            }
                            const float4 d = mtplx_fwht16_nax(v, coord.x);
                            d_loc[i][r] = d;
                            if (row < rows) {
                                *reinterpret_cast<threadgroup float4*>(
                                    h_s + (int(rg) * SMR + int(row)) * H_STRIDE + half_off + coord.x
                                ) = d;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rows > 0) {
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            if (row < rows) {
                                const float4 peer = *reinterpret_cast<const threadgroup float4*>(
                                    h_s + (int(rg) * SMR + int(row)) * H_STRIDE + peer_off + coord.x
                                );
                                const float4 comb = (cg == 0) ? (d_loc[i][r] + peer) : (peer - d_loc[i][r]);
                                *reinterpret_cast<device vec<T, 4>*>(
                                    out + size_t(row) * OUTC + half_off + coord.x
                                ) = vec<T, 4>(comb * INV_SQRT32);
                            }
                        }
                    }
                }
            } else {
                // Slabbed fallback for oversized forced plans (RG batched if needed).
                constexpr int MAX_RG_BATCH = W_TILE_FLOATS / 256;
                for (int rg0 = 0; rg0 < RG; rg0 += MAX_RG_BATCH) {
                    const bool in_batch = int(rg) >= rg0 && int(rg) < rg0 + MAX_RG_BATCH;
                    const int rg_loc = int(rg) - rg0;
                    for (short i = 0; i < TMF; i++) {
                        for (short r = 0; r < 2; r++) {
                            const short row = i * 16 + coord.y + r * 8;
                            float4 d(0.0f);
                            if (in_batch && rows > 0) {
                                vec<T, 4> ov;
                                for (short c = 0; c < 4; c++) {
                                    const short e = r * 4 + c;
                                    const T gate = static_cast<T>(acc.frag_at(i, 0)[e]);
                                    const T up = static_cast<T>(acc.frag_at(i, 1)[e]);
                                    ov[c] = Multiply()(Multiply()(gate, Sigmoid()(gate)), up);
                                }
                                float4 v = float4(ov);
                                if constexpr (HAS_OUT_SIGNS) {
                                    v *= s_half;
                                }
                                d = mtplx_fwht16_nax(v, coord.x);
                                if (row < rows) {
                                    *reinterpret_cast<threadgroup float4*>(
                                        h_s + (rg_loc * 8 + int(coord.y)) * 32 + half_off + coord.x
                                    ) = d;
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            if (in_batch && rows > 0 && row < rows) {
                                const float4 peer = *reinterpret_cast<const threadgroup float4*>(
                                    h_s + (rg_loc * 8 + int(coord.y)) * 32 + peer_off + coord.x
                                );
                                const float4 comb = (cg == 0) ? (d + peer) : (peer - d);
                                *reinterpret_cast<device vec<T, 4>*>(
                                    out + size_t(row) * OUTC + half_off + coord.x
                                ) = vec<T, 4>(comb * INV_SQRT32);
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
            }
        }
    } else if (rows > 0) {
        if constexpr (PAIR) {
            // An even fragment holds gate values and the next one the up values
            // of the same outputs.  Each is rounded to T as the stock gather's
            // output is, then silu(gate) * up with MLX's own functors, rounding
            // to T after each op as the stock chain does.
            device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC
                + size_t(ct * (BN / 2) + int(cg) * 8 * TNF);
            for (short i = 0; i < TMF; i++) {
                for (short r = 0; r < 2; r++) {
                    const short row = i * 16 + coord.y + r * 8;
                    if (row >= rows) {
                        continue;
                    }
                    for (short n = 0; n < TNF; n += 2) {
                        vec<T, 4> ov;
                        for (short c = 0; c < 4; c++) {
                            const short e = r * 4 + c;
                            const T gate = static_cast<T>(acc.frag_at(i, n)[e]);
                            const T up = static_cast<T>(acc.frag_at(i, n + 1)[e]);
                            const T act = Multiply()(gate, Sigmoid()(gate));
                            ov[c] = Multiply()(act, up);
                        }
                        *reinterpret_cast<device vec<T, 4>*>(
                            out + size_t(row) * OUTC + (n / 2) * 16 + coord.x
                        ) = ov;
                    }
                }
            }
        } else {
            device T* out = y + size_t(row0 + int(rg) * SMR) * OUTC
                + size_t(ct * BN + int(cg) * 16 * TNF);
            if (rows == SMR) {
                acc.store(out, OUTC);
            } else {
                acc.store_safe(out, OUTC, short2(16 * TNF, rows));
            }
        }
    }
"""


# The same tiles without tensor units.  Template constants: T, GS, BITS, KD,
# ND, OUTC, ED, MAPPED as above; RG (row groups of 32 rows a threadgroup
# holds: its tile is 32 * RG rows), WN (simdgroups across the staged weight
# rows: 32 * WN of them) and LT (the threads that dequantize).  A K block is
# 32 values: every thread copies its share of the tile's token rows into
# threadgroup memory (neighbouring values of one row, through the row map),
# the loading threads dequantize the weight block beside it, and each
# simdgroup multiplies its 32 rows by its 32 columns with MLX's block
# multiply-accumulate.  PAIR (gate/up with the activation): the staged rows
# are 16 * WN gate rows and the matching up rows; a simdgroup's column
# fragments interleave across the staged rows, so its fragment j holds gate
# columns and fragment j + TN / 2 the up values of the same outputs, and the
# lane that holds a gate value holds its up value.
_SIMD_SOURCE = r"""
    constexpr int BN = 32 * WN;
    constexpr int BK = 32;
    constexpr int SM = 32;
    constexpr int BM = SM * RG;
    constexpr int PACK = get_pack_factor<BITS, 8>();
    constexpr int PACK_BYTES = get_bytes_per_pack<BITS>();
    constexpr int BK_PAD = BK + 16 / sizeof(T);
    constexpr int ROW_BYTES = KD * PACK_BYTES / PACK;
    constexpr int ROW_GROUPS = KD / GS;
    constexpr int K_IT = KD / BK;
    constexpr int THREADS = RG * WN * 32;
    constexpr int BKB = BK * PACK_BYTES / PACK;
    constexpr int PER = BN * BKB / LT;
    constexpr int GB = GS * PACK_BYTES / PACK;
    constexpr int CH0 = PER < GB ? PER : GB;
    constexpr int CH = CH0 < BKB ? CH0 : BKB;
    constexpr int NCH = PER / CH;
    constexpr int CH_VALUES = CH * PACK / PACK_BYTES;
    constexpr int XV = BM * BK / THREADS;

    using mma_t = BlockMMA<T, T, SM, BN, BK, 1, WN, false, true, BK_PAD, BK_PAD>;

    alignas(16) threadgroup T x_tile[BM * BK_PAD];
    threadgroup T w_tile[BN * BK_PAD];
    threadgroup half2 lut2[LUT4 ? 256 : 1];
    static_assert(!LUT4 || THREADS <= 256, "LUT4 SIMD threadgroup must not exceed 256 threads");
    static_assert(
        !LUT4 || (sizeof(x_tile) + sizeof(w_tile) + sizeof(lut2)) <= 18432ul,
        "LUT4 SIMD threadgroup SRAM must not exceed 18 KiB");

    const int ct = int(threadgroup_position_in_grid.x);
    const int tile = int(threadgroup_position_in_grid.y);
    if (tile >= tile_start[ED]) {
        return;
    }
    // The one expert whose rows this tile holds: the last expert whose first
    // tile is at or before it.
    int lo = 0;
    int hi = ED - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_start[mid] <= tile) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    const int expert = lo;
    const int row0 = row_start[expert] + (tile - tile_start[expert]) * BM;
    const int tile_rows = min(BM, row_start[expert + 1] - row0);

    const int sg = int(simdgroup_index_in_threadgroup);
    const int lane = int(thread_index_in_simdgroup);
    const int rg = sg / WN;
    const int cg = sg % WN;
    const short rows = short(clamp(tile_rows - rg * SM, 0, SM));
    const int slot = sg * 32 + lane;

    // What this thread dequantizes in every K block (MLX's dequantize, one
    // scale and bias per chunk, or LUT4 TG-256 scale-only decode).
    if constexpr (LUT4) {
        for (int li = slot; li < 256; li += THREADS) {
            const uint lo_q = uint(li) & 0xFu;
            const uint hi_q = (uint(li) >> 4u) & 0xFu;
            const ushort lo_m = as_type<ushort>(kMtplxLm4Mag[lo_q & 7u]) | ushort((lo_q & 8u) << 12u);
            const ushort hi_m = as_type<ushort>(kMtplxLm4Mag[hi_q & 7u]) | ushort((hi_q & 8u) << 12u);
            lut2[li] = half2(as_type<half>(lo_m), as_type<half>(hi_m));
        }
    }
    const bool loads = slot < LT;
    const device uint8_t* ld_src[NCH];
    const device ST* ld_scale[NCH];
    const device T* ld_bias[NCH];
    int ld_value[NCH];
    int ld_dst[NCH];
    for (short c = 0; c < NCH; c++) {
        const int f = (loads ? slot : 0) * PER + int(c) * CH;
        const int r = f / BKB;
        const int b = f % BKB;
        const device uint8_t* w_src = (const device uint8_t*)w;
        const device ST* s_src = scales;
        const device T* b_src = nullptr;
        if constexpr (!LUT4) {
            b_src = biases;
        }
        size_t w_row = size_t(expert) * ND + size_t(ct) * BN + size_t(r);
        if constexpr (PAIR) {
            const size_t col = size_t(ct) * (BN / 2) + size_t(r % (BN / 2));
            if (r >= BN / 2) {
                w_src = (const device uint8_t*)wu;
                s_src = scales_u;
                if constexpr (!LUT4) {
                    b_src = biases_u;
                }
                w_row = size_t(expert) * UD + size_t(UOFF) + col;
            } else {
                w_row = size_t(expert) * ND + col;
            }
        }
        ld_src[c] = w_src + w_row * ROW_BYTES + b;
        ld_scale[c] = s_src + w_row * ROW_GROUPS;
        if constexpr (!LUT4) {
            ld_bias[c] = b_src + w_row * ROW_GROUPS;
        } else {
            ld_bias[c] = nullptr;
        }
        ld_value[c] = b * PACK / PACK_BYTES;
        ld_dst[c] = r * BK_PAD + ld_value[c];
    }

    // And the token values it stages: XV neighbouring values of one row of
    // the tile, read where the token lives.  Rows past the tile are zero.
    const int xr = (slot * XV) / BK;
    const int xk = (slot * XV) % BK;
    const bool x_live = xr < tile_rows;
    int source = 0;
    if (x_live) {
        if constexpr (MAPPED) {
            source = int(row_map[row0 + xr]);
        } else {
            source = row0 + xr;
        }
    }
    const device T* x_src = x + size_t(source) * KD + xk;
    threadgroup T* x_dst = x_tile + xr * BK_PAD + xk;

    const ushort mma_group = ushort(cg);
    const ushort mma_lane = ushort(lane);
    mma_t mma_op(mma_group, mma_lane);

    for (int k = 0; k < K_IT; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short v = 0; v < XV; v++) {
            x_dst[v] = x_live ? x_src[k * BK + v] : T(0);
        }
        if (loads) {
            for (short c = 0; c < NCH; c++) {
                const int group = (k * BK + ld_value[c]) / GS;
                if constexpr (LUT4) {
                    mtplx_dequantize_lut4_tg256<T, ST, CH>(
                        ld_src[c] + size_t(k) * BKB, ld_scale[c][group], lut2, w_tile + ld_dst[c]);
                } else {
                    dequantize<T, CH_VALUES, BITS>(
                        ld_src[c] + size_t(k) * BKB,
                        static_cast<T>(ld_scale[c][group]),
                        ld_bias[c][group],
                        w_tile + ld_dst[c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Ascending 8-wide K fragments into float32: the order of MLX's own
        // products on this path.  A row group with no rows of the tile waits.
        if (rows > 0) {
            mma_op.mma(x_tile + rg * SM * BK_PAD, w_tile);
        }
    }

    if constexpr (PAIR && OUT_H32) {
        static_assert((BN / 2) % 32 == 0, "OUT_H32 requires BN / 2 divisible by 32");
        constexpr int HALF_BN = BN / 2;
        constexpr int BPR = HALF_BN / 32;
        constexpr short TMS = SM / 8;
        constexpr short TNS = BN / (8 * WN);
        const int col_base = ct * HALF_BN;
        device T* out = y + size_t(row0 + rg * SM) * OUTC + size_t(col_base);
        threadgroup float* h_s = reinterpret_cast<threadgroup float*>(x_tile);
        const int rg_tid = cg * 32 + lane;
        const int blk = rg_tid >> 2;
        const uint sub = uint(rg_tid) & 3u;
        const bool active_blk = blk < 8 * BPR;
        const short r_in_slab = short(active_blk ? (blk / BPR) : 0);
        const int b_in_row = active_blk ? (blk % BPR) : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short i = 0; i < TMS; i++) {
            if (rows > 0) {
                const short row = mma_op.sm + i * 8;
                if (row < rows) {
                    for (short j = 0; j < TNS / 2; j++) {
                        for (short e = 0; e < 2; e++) {
                            const T gate = static_cast<T>(mma_op.Ctile.frag_at(i, j)[e]);
                            const T up = static_cast<T>(mma_op.Ctile.frag_at(i, j + TNS / 2)[e]);
                            const T act = Multiply()(gate, Sigmoid()(gate));
                            const T ov = Multiply()(act, up);
                            h_s[(rg * 8 + int(mma_op.sm)) * HALF_BN + int(mma_op.sn) + int(j) * 8 * WN + int(e)] =
                                float(ov);
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const short out_row = i * 8 + r_in_slab;
            const bool live_row = active_blk && (out_row < rows);
            float4 v0(0.0f);
            float4 v1(0.0f);
            if (live_row) {
                const int s_off = (rg * 8 + int(r_in_slab)) * HALF_BN + b_in_row * 32 + int(sub) * 4;
                v0 = *reinterpret_cast<const threadgroup float4*>(h_s + s_off);
                v1 = *reinterpret_cast<const threadgroup float4*>(h_s + s_off + 16);
                if constexpr (HAS_OUT_SIGNS) {
                    const int g_off = col_base + b_in_row * 32 + int(sub) * 4;
                    v0 *= mtplx_ld_sign4(out_signs + g_off);
                    v1 *= mtplx_ld_sign4(out_signs + g_off + 16);
                }
            }
            mtplx_fwht32_quad(v0, v1, sub);
            if (live_row) {
                const size_t d_off = size_t(out_row) * OUTC + size_t(b_in_row * 32 + int(sub) * 4);
                *reinterpret_cast<device vec<T, 4>*>(out + d_off) = vec<T, 4>(v0);
                *reinterpret_cast<device vec<T, 4>*>(out + d_off + 16) = vec<T, 4>(v1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (rows > 0) {
        if constexpr (PAIR) {
            // Each value rounded to T as the gather's own store rounds it,
            // then silu(gate) * up with MLX's functors, a rounding after each
            // op as the stock chain makes.
            device T* out = y + size_t(row0 + rg * SM) * OUTC + size_t(ct) * (BN / 2);
            constexpr short TMS = SM / 8;
            constexpr short TNS = BN / (8 * WN);
            for (short i = 0; i < TMS; i++) {
                const short row = mma_op.sm + i * 8;
                if (row >= rows) {
                    continue;
                }
                for (short j = 0; j < TNS / 2; j++) {
                    for (short e = 0; e < 2; e++) {
                        const T gate = static_cast<T>(mma_op.Ctile.frag_at(i, j)[e]);
                        const T up = static_cast<T>(mma_op.Ctile.frag_at(i, j + TNS / 2)[e]);
                        const T act = Multiply()(gate, Sigmoid()(gate));
                        out[size_t(row) * OUTC + size_t(mma_op.sn + j * 8 * WN + e)] = Multiply()(act, up);
                    }
                }
            }
        } else {
            device T* out = y + size_t(row0 + rg * SM) * OUTC + size_t(ct) * BN;
            if (rows == SM) {
                mma_op.store_result(out, OUTC);
            } else {
                mma_op.store_result_safe(out, OUTC, short2(BN, rows));
            }
        }
    }
"""

_SIMD_HEADERS = (
    "mlx/backend/metal/kernels/steel/gemm/gemm.h",
    "mlx/backend/metal/kernels/quantized_utils.h",
    "mlx/backend/metal/kernels/quantized.h",
)
_SIMD_WN = 2


@lru_cache(maxsize=1)
def _simd_headers() -> str | None:
    """The installed MLX's simdgroup-matrix product templates and quantized
    helpers as one header string (read at first use; None when this install
    ships no kernel headers)."""

    from mtplx.kernels import moe_sorted_gather_nax as shipped

    try:
        root = shipped._include_root()
        if root is None or any(not (root / rel).is_file() for rel in _SIMD_HEADERS):
            return None
        seen: set[str] = set()
        shipped._closure(root, shipped._PREAMBLE_HEADER, seen)  # already in every custom kernel
        out: list[str] = []
        for rel in _SIMD_HEADERS:
            shipped._inline(root, rel, seen, out)
        sigmoid = shipped._functor(root, "mlx/backend/metal/kernels/unary_ops.h", "Sigmoid")
        multiply = shipped._functor(root, "mlx/backend/metal/kernels/binary_ops.h", "Multiply")
    except Exception:  # unreadable or unexpected headers: the stock path runs
        return None
    if sigmoid is None or multiply is None:
        return None
    return "\n".join([*out, sigmoid, multiply]) + "\nusing namespace mlx::steel;\n" + _LUT4_HEADER


@lru_cache(maxsize=1)
def _simd_kernel():
    headers = _simd_headers()
    if headers is None:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_moe_tiles_simd",
        input_names=[
            "x", "w", "scales", "biases", "wu", "scales_u", "biases_u",
            "tile_start", "row_start", "row_map", "out_signs",
        ],
        output_names=["y"],
        source=_SIMD_SOURCE,
        header=headers,
        ensure_row_contiguous=True,
    )


def _simd_row_groups(rows: int, experts: int, *, lut4: bool = False, wn: int = _SIMD_WN) -> int:
    """Row groups of 32 rows a tile holds on the simdgroup-matrix path."""

    max_rg = max(1, 256 // (32 * int(wn))) if lut4 else 8
    forced = _forced_plan()
    if forced is not None:
        return max(1, min(max_rg, forced.rg))
    per_expert = rows // max(1, experts)
    if per_expert < 48:
        rg = 2
    else:
        rg = 3 if per_expert < 112 else 4
    return min(rg, max_rg)


def _launch_simd(
    x,
    row_map,
    w,
    scales,
    biases,
    idx,
    *,
    group_size,
    bits,
    rg: int,
    wn: int = _SIMD_WN,
    paired: bool = False,
    lut4: bool = False,
    up=None,
    out_h32: bool = False,
    out_signs: mx.array | None = None,
    _experts_override: int | None = None,
):
    """One product on the simdgroup-matrix kernel: ``gather_qmm`` of the
    expert-sorted rows, ``[rows, 1, N]``; ``paired``: ``w`` is a fused
    ``[gate | up]`` weight (``up`` None, ``[rows, 1, N / 2]``) or the gate
    weight with ``up`` the up projection's ``(weight, scales, biases)``
    (``[rows, 1, N]``).  ``wn``: simdgroups across a threadgroup's staged
    weight rows (2 or 4: 64 or 128 of them)."""

    rows = int(idx.shape[0])
    experts = int(w.shape[0]) if _experts_override is None else int(_experts_override)
    n = int(w.shape[1])
    k = int(w.shape[2]) * 32 // int(bits)
    b_buf = _no_bias(x.dtype) if lut4 else biases
    if not paired:
        wu, su, bu, up_rows, up_offset, out_cols, cols_n = w, scales, b_buf, n, 0, n, n
    elif up is None:
        wu, su, bu, up_rows, up_offset, out_cols, cols_n = w, scales, b_buf, n, n // 2, n // 2, n
    else:
        wu, su, bu_raw = up
        bu = _no_bias(x.dtype) if lut4 else bu_raw
        up_rows, up_offset, out_cols, cols_n = int(wu.shape[1]), 0, n, 2 * n
    if cols_n % (32 * wn):
        wn = _SIMD_WN
    if lut4:
        rg = min(int(rg), max(1, 256 // (32 * wn)))
    bm = 32 * rg
    threads = 32 * rg * wn
    loading = 32
    while loading * 2 <= min(threads, 256):
        loading *= 2
    tile_start, row_start = _schedule(idx, experts, bm)
    tiles = (rows + bm - 1) // bm + experts  # every expert adds at most one partial tile
    mapped = row_map is not None
    use_out_h32 = bool(paired and out_h32)
    has_out_signs = bool(use_out_h32 and out_signs is not None)
    os_in = out_signs if has_out_signs else _no_signs()
    (y,) = _simd_kernel()(
        inputs=[
            x.reshape(-1, k), w, scales, b_buf, wu, su, bu,
            tile_start, row_start, row_map if mapped else _no_map(), os_in,
        ],
        template=[
            ("T", x.dtype),
            ("ST", scales.dtype),
            ("OST", os_in.dtype),
            ("GS", int(group_size)),
            ("BITS", int(bits)),
            ("KD", k),
            ("ND", n),
            ("UD", up_rows),
            ("UOFF", up_offset),
            ("OUTC", out_cols),
            ("ED", experts),
            ("MAPPED", bool(mapped)),
            ("PAIR", bool(paired)),
            ("LUT4", bool(lut4)),
            ("OUT_H32", use_out_h32),
            ("HAS_OUT_SIGNS", has_out_signs),
            ("RG", int(rg)),
            ("WN", int(wn)),
            ("LT", loading),
        ],
        grid=((cols_n // (32 * wn)) * threads, tiles, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, out_cols)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(rows, 1, out_cols)


_BASE_INPUT_NAMES = [
    "x", "w", "scales", "biases", "wu", "scales_u", "biases_u",
    "tile_start", "row_start", "row_map", "out_signs",
]
_INDIRECT_GRID_SLOT = len(_BASE_INPUT_NAMES)  # buffer(11)
_SOURCE_DIRECT_STATIC = _SOURCE.replace(
    "__MTPLX_DIRECT_BOUNDS_GUARD__",
    "if (tile >= int(row_start[0])) {\n            return;\n        }",
)
_SOURCE_DIRECT_INDIRECT = _SOURCE.replace(
    "__MTPLX_DIRECT_BOUNDS_GUARD__",
    "if (tile >= int(grid_args[1])) {\n            return;\n        }",
)

# Zero-atomic single-launch BM=32 direct tile descriptor builder for 256-expert
# sorted IDs (one 256-thread group, 2.0 KiB TG SRAM, 3 barriers).
_TILE_SCAN_SOURCE = r"""
    constexpr uint TG = 256u;
    threadgroup uint run_start[256];
    threadgroup uint run_end[256];
    threadgroup uint sg_totals[8];
    const uint e = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    run_start[e] = 0u;
    run_end[e] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = e; i < uint(ROWS); i += TG) {
        const uint cur = idx[i];
        if (cur < 256u) {
            if (i == 0u || idx[i - 1u] != cur) {
                run_start[cur] = i;
            }
            if (i + 1u == uint(ROWS) || idx[i + 1u] != cur) {
                run_end[cur] = i + 1u;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint rs = run_start[e];
    const uint re = run_end[e];
    const uint cnt = (re > rs) ? (re - rs) : 0u;
    const uint nt = (cnt + 31u) >> 5u;
    uint off = simd_prefix_exclusive_sum(nt);
    const uint s_tot = simd_sum(nt);
    if (lane == 0u) {
        sg_totals[sg] = s_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint active = 0u;
    for (uint s = 0u; s < 8u; ++s) {
        if (s < sg) {
            off += sg_totals[s];
        }
        active += sg_totals[s];
    }
    for (uint t = 0u; t < nt; ++t) {
        const uint row0 = rs + (t << 5u);
        const uint trows = min(32u, re - row0);
        reinterpret_cast<device uint4*>(tile_desc)[off + t] = uint4(row0, e, trows, 0u);
    }
    if (e == 0u) {
        tile_count[0] = active;
        indirect_grid[0] = uint(COL_GU);
        indirect_grid[1] = active;
        indirect_grid[2] = 1u;
        indirect_grid[3] = uint(COL_DN);
        indirect_grid[4] = active;
        indirect_grid[5] = 1u;
    }
    for (uint t = active + e; t < uint(MAX_TILES); t += TG) {
        reinterpret_cast<device uint4*>(tile_desc)[t] = uint4(0u, 0u, 0u, 0u);
    }
"""


@lru_cache(maxsize=1)
def _tile_scan_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_prefill_moe_tile_scan",
        input_names=["idx"],
        output_names=["tile_desc", "tile_count", "indirect_grid"],
        source=_TILE_SCAN_SOURCE,
        ensure_row_contiguous=True,
    )


def direct_tile_schedule_from_sorted(
    idx: mx.array, experts: int = _VERIFY_WIDE_EXPERTS, bm: int = 32, *, col_gu: int = 0, col_dn: int = 0,
) -> DirectTileSchedule:
    """Build direct BM=32 per-expert tile descriptors and 24-byte indirect grid in one GPU launch."""

    if idx.ndim != 1 or idx.dtype != mx.uint32:
        raise ValueError(f"direct_tile_schedule_from_sorted requires 1D uint32 idx, got {idx.shape} {idx.dtype}")
    rows, e, h = int(idx.shape[0]), int(experts), int(bm)
    if e != _VERIFY_WIDE_EXPERTS or h != _VERIFY_WIDE_PLAN.tile_rows:
        raise ValueError(f"direct_tile_schedule_from_sorted requires experts=256, bm=32, got {(e, h)}")
    mt = direct_max_tiles(rows, e, h)
    tile_desc, tile_count, indirect_grid = _tile_scan_kernel()(
        inputs=[idx],
        template=[("ROWS", rows), ("MAX_TILES", mt), ("COL_GU", int(col_gu)), ("COL_DN", int(col_dn))],
        grid=(256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(mt, 4), (1,), (6,)],
        output_dtypes=[mx.uint32, mx.uint32, mx.uint32],
    )
    _STATS["direct_tile_scans"] += 1
    return DirectTileSchedule(tile_desc, tile_count, indirect_grid, h, e, rows, mt, int(col_gu), int(col_dn), idx)


@lru_cache(maxsize=1)
def _kernel():
    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    if headers is None:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_moe_tiles",
        input_names=_BASE_INPUT_NAMES,
        output_names=["y"],
        source=_SOURCE_DIRECT_STATIC,
        header=headers + "\n" + _LUT4_HEADER,
        ensure_row_contiguous=True,
    )


@lru_cache(maxsize=1)
def _kernel_indirect():
    from mtplx.engine import builder as engine_builder
    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    if headers is None:
        return None
    tg = _VERIFY_WIDE_PLAN.threads
    name = f"mtplx_prefill_moe_tiles_ind{tg}"
    engine_builder.register_indirect_grid(name, _INDIRECT_GRID_SLOT, (tg, 1, 1))
    return mx.fast.metal_kernel(
        name=name,
        input_names=[*_BASE_INPUT_NAMES, "grid_args"],
        output_names=["y"],
        source=_SOURCE_DIRECT_INDIRECT,
        header=headers + "\n" + _LUT4_HEADER,
        ensure_row_contiguous=True,
    )


def _metal_type_name(dtype: Any) -> str:
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat"
    raise ValueError(f"Unsupported prefill_moe_tiles dtype={dtype!r}")


def _sign_metal_type_name(dtype: Any) -> str:
    if dtype == mx.int8:
        return "char"
    if dtype == mx.float16:
        return "half"
    if dtype == mx.bfloat16:
        return "bfloat"
    if dtype == mx.float32:
        return "float"
    raise ValueError(f"Unsupported prefill_moe_tiles sign dtype={dtype!r}")


def _mlx_preamble_text() -> str:
    from mtplx.kernels import moe_sorted_gather_nax as shipped

    root = shipped._include_root()
    if root is None:
        raise RuntimeError("MLX Metal headers not found")
    seen: set[str] = set()
    out: list[str] = []
    shipped._inline(root, shipped._PREAMBLE_HEADER, seen, out)
    return "\n".join(out) + "\n"


def prefill_moe_tiles_simd_standalone_metal(
    *,
    dtype: Any = mx.bfloat16,
    scale_dtype: Any = mx.float16,
    group_size: int = 32,
    bits: int = 4,
    kd: int = 2048,
    nd: int = 1024,
    ud: int | None = None,
    uoff: int | None = None,
    outc: int | None = None,
    ed: int = 256,
    mapped: bool = True,
    paired: bool = True,
    lut4: bool = True,
    rg: int = 2,
    wn: int = 2,
    out_h32: bool = False,
    has_out_signs: bool = False,
    out_sign_dtype: Any = mx.int8,
) -> str:
    """Emit a standalone compilable Metal 3.1 unit for ``_SIMD_SOURCE``."""

    headers = _simd_headers()
    if headers is None:
        raise RuntimeError("MLX SIMD Metal headers unavailable")
    preamble = _mlx_preamble_text()
    t_str = _metal_type_name(dtype)
    st_str = _metal_type_name(scale_dtype)
    ost_str = _sign_metal_type_name(out_sign_dtype)
    use_out_h32 = bool(paired and out_h32)
    use_out_signs = bool(use_out_h32 and has_out_signs)
    ud_v = nd if ud is None else int(ud)
    uoff_v = (nd // 2 if paired else 0) if uoff is None else int(uoff)
    outc_v = (nd // 2 if paired else nd) if outc is None else int(outc)
    threads = 32 * int(rg) * int(wn)
    lt = 32
    while lt * 2 <= min(threads, 256):
        lt *= 2
    return (
        f"{preamble}\n{headers}\n"
        f"using T = {t_str};\n"
        f"using ST = {st_str};\n"
        f"using OST = {ost_str};\n"
        f"constant constexpr int GS = {int(group_size)};\n"
        f"constant constexpr int BITS = {int(bits)};\n"
        f"constant constexpr int KD = {int(kd)};\n"
        f"constant constexpr int ND = {int(nd)};\n"
        f"constant constexpr int UD = {ud_v};\n"
        f"constant constexpr int UOFF = {uoff_v};\n"
        f"constant constexpr int OUTC = {outc_v};\n"
        f"constant constexpr int ED = {int(ed)};\n"
        f"constant constexpr bool MAPPED = {'true' if mapped else 'false'};\n"
        f"constant constexpr bool PAIR = {'true' if paired else 'false'};\n"
        f"constant constexpr bool LUT4 = {'true' if lut4 else 'false'};\n"
        f"constant constexpr bool OUT_H32 = {'true' if use_out_h32 else 'false'};\n"
        f"constant constexpr bool HAS_OUT_SIGNS = {'true' if use_out_signs else 'false'};\n"
        f"constant constexpr int RG = {int(rg)};\n"
        f"constant constexpr int WN = {int(wn)};\n"
        f"constant constexpr int LT = {lt};\n"
        f"[[kernel, max_total_threads_per_threadgroup({threads})]]\n"
        "void mtplx_prefill_moe_tiles_simd_check(\n"
        f"    const device {t_str}* x [[buffer(0)]],\n"
        "    const device uint* w [[buffer(1)]],\n"
        f"    const device {st_str}* scales [[buffer(2)]],\n"
        f"    const device {t_str}* biases [[buffer(3)]],\n"
        "    const device uint* wu [[buffer(4)]],\n"
        f"    const device {st_str}* scales_u [[buffer(5)]],\n"
        f"    const device {t_str}* biases_u [[buffer(6)]],\n"
        "    const device int* tile_start [[buffer(7)]],\n"
        "    const device int* row_start [[buffer(8)]],\n"
        "    const device uint* row_map [[buffer(9)]],\n"
        f"    const device {ost_str}* out_signs [[buffer(10)]],\n"
        f"    device {t_str}* y [[buffer(11)]],\n"
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n"
        ") {\n"
        f"{_SIMD_SOURCE}\n"
        "}\n"
    )


def prefill_moe_tiles_nax_standalone_metal(
    *,
    dtype: Any = mx.bfloat16,
    scale_dtype: Any = mx.float16,
    group_size: int = 32,
    bits: int = 4,
    kd: int = 2048,
    nd: int = 1024,
    ud: int | None = None,
    uoff: int | None = None,
    outc: int | None = None,
    ed: int = 256,
    mapped: bool = True,
    paired: bool = True,
    lut4: bool = True,
    tiling: Plan | None = None,
    out_h32: bool = False,
    has_out_signs: bool = False,
    out_sign_dtype: Any = mx.int8,
    direct_tiles: bool = False,
    use_indirect: bool = False,
) -> str:
    """Emit a standalone compilable Metal 4.0 unit for ``_SOURCE`` (NAX)."""

    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    if headers is None:
        raise RuntimeError("MLX NAX Metal headers unavailable")
    preamble = _mlx_preamble_text()
    t_str = _metal_type_name(dtype)
    st_str = _metal_type_name(scale_dtype)
    ost_str = _sign_metal_type_name(out_sign_dtype)
    use_out_h32 = bool(paired and out_h32)
    use_out_signs = bool(use_out_h32 and has_out_signs)
    use_dir = bool(direct_tiles)
    use_ind = bool(use_dir and use_indirect)
    pl = Plan(2, 2, 2, True, 0) if tiling is None else tiling
    ud_v = nd if ud is None else int(ud)
    uoff_v = (nd // 2 if paired else 0) if uoff is None else int(uoff)
    outc_v = (nd // 2 if paired else nd) if outc is None else int(outc)
    ts_t = "uint" if use_dir else "int"
    ind_param = "    const device uint* grid_args [[buffer(11)]],\n" if use_ind else ""
    y_slot = 12 if use_ind else 11
    src_body = _SOURCE_DIRECT_INDIRECT if use_ind else _SOURCE_DIRECT_STATIC
    return (
        f"{preamble}\n{headers}\n{_LUT4_HEADER}\n"
        f"using T = {t_str};\n"
        f"using ST = {st_str};\n"
        f"using OST = {ost_str};\n"
        f"constant constexpr int GS = {int(group_size)};\n"
        f"constant constexpr int BITS = {int(bits)};\n"
        f"constant constexpr int KD = {int(kd)};\n"
        f"constant constexpr int ND = {int(nd)};\n"
        f"constant constexpr int UD = {ud_v};\n"
        f"constant constexpr int UOFF = {uoff_v};\n"
        f"constant constexpr int OUTC = {outc_v};\n"
        f"constant constexpr int ED = {int(ed)};\n"
        f"constant constexpr bool PAIR = {'true' if paired else 'false'};\n"
        f"constant constexpr bool MAPPED = {'true' if mapped else 'false'};\n"
        f"constant constexpr bool LUT4 = {'true' if lut4 else 'false'};\n"
        f"constant constexpr bool OUT_H32 = {'true' if use_out_h32 else 'false'};\n"
        f"constant constexpr bool HAS_OUT_SIGNS = {'true' if use_out_signs else 'false'};\n"
        f"constant constexpr bool DIRECT_TILES = {'true' if use_dir else 'false'};\n"
        f"constant constexpr int TMF = {int(pl.tm)};\n"
        f"constant constexpr int TNF = {int(pl.tn)};\n"
        f"constant constexpr int RG = {int(pl.rg)};\n"
        f"constant constexpr bool DB = {'true' if pl.db else 'false'};\n"
        f"constant constexpr int TX = {int(pl.tx)};\n"
        f"constant constexpr int LT = {int(pl.loading_threads)};\n"
        f"[[kernel, max_total_threads_per_threadgroup({pl.threads})]]\n"
        "void mtplx_prefill_moe_tiles_nax_check(\n"
        f"    const device {t_str}* x [[buffer(0)]],\n"
        "    const device uint* w [[buffer(1)]],\n"
        f"    const device {st_str}* scales [[buffer(2)]],\n"
        f"    const device {t_str}* biases [[buffer(3)]],\n"
        "    const device uint* wu [[buffer(4)]],\n"
        f"    const device {st_str}* scales_u [[buffer(5)]],\n"
        f"    const device {t_str}* biases_u [[buffer(6)]],\n"
        f"    const device {ts_t}* tile_start [[buffer(7)]],\n"
        f"    const device {ts_t}* row_start [[buffer(8)]],\n"
        "    const device uint* row_map [[buffer(9)]],\n"
        f"    const device {ost_str}* out_signs [[buffer(10)]],\n"
        f"{ind_param}"
        f"    device {t_str}* y [[buffer({y_slot})]],\n"
        "    uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],\n"
        "    uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
        "    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]\n"
        ") {\n"
        f"{src_body}\n"
        "}\n"
    )


def _path() -> str | None:
    """Which kernel serves on this GPU: the tensor-unit one, the
    simdgroup-matrix one, or none (MLX's kernel headers are not installed)."""

    if nax_detect.nax_available():
        return "tensor_units" if _kernel() is not None else None
    return "simd" if _simd_kernel() is not None else None


def _enabled_here() -> bool:
    return _path() is not None


def _applies(x, w, scales, biases, idx, *, group_size, bits, mode, rows_of_x, up=None) -> bool:
    """Shape, dtype and device checks (metadata only)."""

    m_str = str(mode)
    is_lut4 = m_str == "lut4_lm"
    if m_str not in _LUT4_MODES:
        return False
    if is_lut4:
        if int(bits) != 4 or int(group_size) not in _LUT4_GROUPS:
            return False
    elif int(bits) not in _BITS or int(group_size) not in _GROUPS:
        return False
    if x.dtype not in _DTYPES or x.ndim != 3 or x.shape[1] != 1:
        return False
    if is_lut4:
        if biases is not None or scales.dtype not in _DTYPES:
            return False
    else:
        if biases is None or scales.dtype != x.dtype or biases.dtype != x.dtype:
            return False
    if up is not None:
        wu, su, bu = up
        if tuple(wu.shape) != tuple(w.shape) or wu.dtype != w.dtype:
            return False
        if tuple(su.shape) != tuple(scales.shape) or su.dtype != scales.dtype:
            return False
        if is_lut4:
            if bu is not None:
                return False
        elif bu is None or tuple(bu.shape) != tuple(biases.shape) or bu.dtype != biases.dtype:
            return False
    if idx is None or idx.ndim != 1 or idx.dtype != mx.uint32:
        return False
    rows = int(idx.shape[0])
    if rows < min_rows(mode=m_str) or (rows_of_x is not None and int(x.shape[0]) != rows_of_x):
        return False
    if w.ndim != 3 or w.dtype != mx.uint32:
        return False
    n = int(w.shape[1])
    k = int(w.shape[2]) * 32 // int(bits)
    n_align = (BN // 2) if up is not None else BN
    if n % n_align or k % BK or int(x.shape[-1]) != k or k % int(group_size):
        return False
    if is_lut4:
        if not mx.metal.is_available():
            return False
        try:
            if mx.default_device() != mx.gpu:
                return False
        except Exception:
            return False
    return _enabled_here()


def _schedule(idx: mx.array, experts: int, bm: int) -> tuple[mx.array, mx.array]:
    """Exclusive prefix sums of ``bm``-row tiles and of rows per expert, [E + 1] each."""

    counts = mx.zeros((experts,), dtype=mx.int32).at[idx].add(1)
    zero = mx.zeros((1,), dtype=mx.int32)
    row_start = mx.concatenate([zero, mx.cumsum(counts)])
    tile_start = mx.concatenate([zero, mx.cumsum((counts + (bm - 1)) // bm)])
    return tile_start, row_start


_NO_MAP = None
_NO_BIAS: dict[Any, mx.array] = {}


def _no_map() -> mx.array:
    global _NO_MAP
    if _NO_MAP is None:
        # The kernel's row_map argument must be bound; the direct-row form never reads it.
        _NO_MAP = mx.zeros((16,), dtype=mx.uint32)
    return _NO_MAP


def _no_bias(dtype: Any) -> mx.array:
    arr = _NO_BIAS.get(dtype)
    if arr is None:
        # Bound only when LUT4=true (never dereferenced inside the kernel).
        arr = mx.zeros((1,), dtype=dtype)
        _NO_BIAS[dtype] = arr
    return arr


def _launch(
    x,
    row_map,
    w,
    scales,
    biases,
    idx,
    *,
    group_size,
    bits,
    paired,
    tiling: Plan,
    lut4: bool = False,
    up=None,
    out_h32: bool = False,
    out_signs: mx.array | None = None,
    _experts_override: int | None = None,
    verify_schedule: tuple[mx.array, mx.array] | None = None,
):
    """One product.  ``paired``: ``w`` is a fused [gate | up] weight (``up`` None)
    or the gate weight with ``up`` the up projection's (weight, scales, biases)."""

    rows = int(idx.shape[0])
    experts = int(w.shape[0]) if _experts_override is None else int(_experts_override)
    n = int(w.shape[1])
    k = int(w.shape[2]) * 32 // int(bits)
    b_buf = _no_bias(x.dtype) if lut4 else biases
    if not paired:
        wu, su, bu, up_rows, up_offset, out_cols = w, scales, b_buf, n, 0, n
    elif up is None:
        wu, su, bu, up_rows, up_offset, out_cols = w, scales, b_buf, n, n // 2, n // 2
    else:
        wu, su, bu_raw = up
        bu = _no_bias(x.dtype) if lut4 else bu_raw
        up_rows, up_offset, out_cols = int(wu.shape[1]), 0, n
    bm = tiling.tile_rows
    threads = tiling.threads
    cols = out_cols // (BN // 2 if paired else BN)
    direct_tiles = False
    ig_slice: mx.array | None = None
    if (
        isinstance(verify_schedule, DirectTileSchedule)
        and verify_schedule.bm == bm
        and verify_schedule.experts == experts
        and verify_schedule.rows == rows
    ):
        direct_tiles = True
        tile_start = verify_schedule.tile_desc
        row_start = verify_schedule.tile_count
        tiles = verify_schedule.max_tiles
        expected_cols = verify_schedule.col_gu if paired else verify_schedule.col_dn
        if (
            tiling == _VERIFY_WIDE_PLAN
            and expected_cols == cols
            and verify_schedule.indirect_grid is not None
        ):
            ig_slice = (
                verify_schedule.indirect_grid[0:3]
                if paired
                else verify_schedule.indirect_grid[3:6]
            )
    elif (
        isinstance(verify_schedule, tuple)
        and len(verify_schedule) == 2
        and bm == 64
        and experts == 256
        and rows in (144, 168, 192)
    ):
        tile_start, row_start = verify_schedule
        tiles = rows  # Every active tile contains at least one routed pair.
    else:
        tile_start, row_start = _schedule(idx, experts, bm)
        tiles = (rows + bm - 1) // bm + experts  # every expert adds at most one partial tile
    if tiling.tx > 0:
        grid = (tiling.tx * threads, ((tiles + tiling.tx - 1) // tiling.tx) * cols, 1)
    else:
        grid = (cols * threads, tiles, 1)
    mapped = row_map is not None
    use_out_h32 = bool(paired and out_h32)
    has_out_signs = bool(use_out_h32 and out_signs is not None)
    os_in = out_signs if has_out_signs else _no_signs()
    w_bind, _keep_w = one_expert_view_if_aliased(w)
    wu_bind, _keep_wu = (w_bind, _keep_w) if wu is w else one_expert_view_if_aliased(wu)
    inputs = [
        x.reshape(-1, k), w_bind, scales, b_buf, wu_bind, su, bu, tile_start, row_start,
        row_map if mapped else _no_map(), os_in,
    ]
    if ig_slice is not None:
        kern = _kernel_indirect()
        inputs.append(ig_slice)
        _STATS["direct_tile_indirect_launches"] += 1
    else:
        kern = _kernel()
    if direct_tiles:
        _STATS["direct_tile_launches"] += 1
    (y,) = kern(
        inputs=inputs,
        template=[
            ("T", x.dtype),
            ("ST", scales.dtype),
            ("OST", os_in.dtype),
            ("GS", int(group_size)),
            ("BITS", int(bits)),
            ("KD", k),
            ("ND", n),
            ("UD", up_rows),
            ("UOFF", up_offset),
            ("OUTC", out_cols),
            ("ED", experts),
            ("PAIR", bool(paired)),
            ("MAPPED", bool(mapped)),
            ("LUT4", bool(lut4)),
            ("OUT_H32", use_out_h32),
            ("HAS_OUT_SIGNS", has_out_signs),
            ("DIRECT_TILES", bool(direct_tiles)),
            ("TMF", int(tiling.tm)),
            ("TNF", int(tiling.tn)),
            ("RG", int(tiling.rg)),
            ("DB", bool(tiling.db)),
            ("TX", int(tiling.tx)),
            ("LT", int(tiling.loading_threads)),
        ],
        grid=grid,
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, out_cols)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(rows, 1, out_cols)


def _same_bits(a: mx.array, b: mx.array) -> bool:
    """Equal bit for bit (so +0.0 and -0.0, or two NaN payloads, differ)."""

    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    return bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())


def _regime(rows: int, experts: int) -> str:
    """MLX picks its sorted kernel's row tile from rows per expert; each regime
    gets its own first-use check."""

    return "wide" if rows >= 64 * experts else "narrow"


def _fail(key: tuple, reason: str) -> None:
    _CHECKED[key] = False
    _STATS["check_failures"] += 1
    print(
        f"[prefill-moe-tiles] off for {key}: {reason}; the shipped path runs instead",
        file=sys.stderr,
        flush=True,
    )


def _checked(key: tuple, ours_fn, shipped_fn) -> tuple[bool, mx.array | None]:
    """First call of an instantiation and regime: both paths on the caller's own
    rows, compared bit for bit.  Returns whether the kernel may run and, on
    that first call, its checked output."""

    passed = _CHECKED.get(key)
    if passed is not None:
        return passed, None
    _STATS["checks"] += 1
    try:
        ours = ours_fn()
        shipped = shipped_fn()
        mx.eval(ours, shipped)
        same = _same_bits(ours, shipped)
    except Exception as exc:  # a compile or dispatch failure on this GPU
        _fail(key, f"{type(exc).__name__}: {exc}")
        return False, None
    if not same:
        _fail(key, "output differs from the shipped path, bit for bit, on its first call")
        return False, None
    _CHECKED[key] = True
    print(
        f"[prefill-moe-tiles] on for {key}: its first call equals the shipped path bit for bit",
        file=sys.stderr,
        flush=True,
    )
    return True, ours


_FWHT32_VEC_SRC = r"""
    // 4 consecutive lanes cooperatively transform one 32-element Sylvester FWHT block:
    // each lane holds 2 x vec4 (elements sub*4..+3 and 16 + sub*4..+3), executing
    // strides 1, 2, and 16 in registers and strides 4 (lane^1) and 8 (lane^2) via shuffle.
    // Threadgroup size 256 (8 simdgroups, <= 704 Apple7 ceiling), works on M1-M5.
    const uint64_t tid_g = uint64_t(thread_position_in_grid.x);
    const uint64_t blk_g = tid_g >> 2u;
    const uint64_t blks_per_row = uint64_t(x_shape[1]) >> 5u;
    const uint64_t total_blks = uint64_t(x_shape[0]) * blks_per_row;
    if (blk_g >= total_blks) {
        return;
    }
    const uint sub = uint(tid_g) & 3u;
    const uint64_t base = blk_g * 32u + uint64_t(sub) * 4u;
    float4 v0 = float4(*reinterpret_cast<const device vec<T, 4>*>(x + base));
    float4 v1 = float4(*reinterpret_cast<const device vec<T, 4>*>(x + base + 16u));
    if constexpr (HAS_SIGNS) {
        const uint blk_in_row = uint(blk_g % blks_per_row);
        const uint s_off = blk_in_row * 32u + sub * 4u;
        v0 *= float4(*reinterpret_cast<const device vec<ST, 4>*>(signs + s_off));
        v1 *= float4(*reinterpret_cast<const device vec<ST, 4>*>(signs + s_off + 16u));
    }
    const float4 a0(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    const float4 a1(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    const float4 b0(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    const float4 b1(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    const float4 p4_0 = simd_shuffle_xor(b0, ushort(1));
    const float4 p4_1 = simd_shuffle_xor(b1, ushort(1));
    const bool s4 = (sub & 1u) != 0u;
    const float4 c0 = s4 ? (p4_0 - b0) : (b0 + p4_0);
    const float4 c1 = s4 ? (p4_1 - b1) : (b1 + p4_1);
    const float4 p8_0 = simd_shuffle_xor(c0, ushort(2));
    const float4 p8_1 = simd_shuffle_xor(c1, ushort(2));
    const bool s8 = (sub & 2u) != 0u;
    const float4 d0 = s8 ? (p8_0 - c0) : (c0 + p8_0);
    const float4 d1 = s8 ? (p8_1 - c1) : (c1 + p8_1);
    constexpr float INV_SQRT32 = 0.17677669529663689f;
    *reinterpret_cast<device vec<T, 4>*>(y + base) = vec<T, 4>((d0 + d1) * INV_SQRT32);
    *reinterpret_cast<device vec<T, 4>*>(y + base + 16u) = vec<T, 4>((d0 - d1) * INV_SQRT32);
"""

_NO_SIGNS: mx.array | None = None


def _no_signs() -> mx.array:
    global _NO_SIGNS
    if _NO_SIGNS is None:
        _NO_SIGNS = mx.ones((4,), dtype=mx.int8)
    return _NO_SIGNS


@lru_cache(maxsize=1)
def _fwht32_vec_kernel():
    return mx.fast.metal_kernel(
        name="mtplx_prefill_fwht32_vec",
        input_names=["x", "signs"],
        output_names=["y"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=_FWHT32_VEC_SRC,
        ensure_row_contiguous=True,
    )


def _rotate_lut4_input(
    x: mx.array,
    *,
    signs: mx.array | None,
    hadamard_block: int,
    sign_mode: str,
) -> mx.array:
    hb = int(hadamard_block)
    if hb == 0:
        if signs is not None:
            raise ValueError("lut4_lm received signs with hadamard_block=0")
        return x
    if hb != 32:
        raise ValueError(f"lut4_lm requires hadamard_block in (0, 32), got {hb}")
    if str(sign_mode) != "pre":
        raise ValueError(f"lut4_lm requires sign_mode='pre', got {sign_mode!r}")
    k_dim = int(x.shape[-1])
    if (
        x.size > 0
        and k_dim >= 32
        and (k_dim % 32) == 0
        and x.dtype in _DTYPES
        and (
            signs is None
            or (
                isinstance(signs, mx.array)
                and signs.ndim == 1
                and int(signs.shape[0]) == k_dim
                and signs.dtype in (mx.int8, mx.bfloat16, mx.float16, mx.float32)
            )
        )
        and mx.metal.is_available()
        and mx.default_device() == mx.gpu
    ):
        n_rows = int(x.size) // k_dim
        total_threads = n_rows * (k_dim // 32) * 4
        tg = 256 if total_threads >= 256 else max(32, ((total_threads + 31) // 32) * 32)
        grid_x = ((total_threads + tg - 1) // tg) * tg
        has_signs = signs is not None
        s_in = signs if has_signs else _no_signs()
        (y,) = _fwht32_vec_kernel()(
            inputs=[x.reshape(n_rows, k_dim), s_in],
            template=[
                ("T", x.dtype),
                ("ST", s_in.dtype),
                ("HAS_SIGNS", bool(has_signs)),
            ],
            grid=(grid_x, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[tuple(int(d) for d in x.shape)],
            output_dtypes=[x.dtype],
        )
        return y
    from mtplx.quant_hadamard import fwht_block

    return fwht_block(x, 32, signs, sign_mode="pre")


def _dequant_lut4_rows_f32(w_sub: mx.array, s_sub: mx.array, group_size: int) -> mx.array:
    mag = mx.array(LM4_MAG_EXACT, dtype=mx.float16).astype(mx.float32)
    lut = mx.concatenate([mag, -mag], axis=0)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    codes = ((w_sub[..., None] >> shifts) & mx.array(0xF, dtype=mx.uint32)).astype(mx.int32)
    lead = w_sub.shape[:-1]
    k = int(w_sub.shape[-1]) * 8
    gs = int(group_size)
    return (
        mx.take(lut, codes.reshape(*lead, k), axis=0).reshape(*lead, k // gs, gs)
        * s_sub.astype(mx.float32)[..., None]
    ).reshape(*lead, k)


def _validate_out_h32(
    out_hadamard_block: int,
    out_signs: mx.array | None,
    out_sign_mode: str,
    out_cols: int,
) -> tuple[bool, mx.array | None]:
    hb = int(out_hadamard_block)
    if hb == 0:
        if out_signs is not None:
            raise ValueError("prefill_moe_tiles received out_signs with out_hadamard_block=0")
        return False, None
    if hb != 32:
        raise ValueError(f"prefill_moe_tiles requires out_hadamard_block in (0, 32), got {hb}")
    if str(out_sign_mode) != "pre":
        raise ValueError(f"prefill_moe_tiles requires out_sign_mode='pre', got {out_sign_mode!r}")
    if out_cols % 32 != 0:
        raise ValueError(
            f"prefill_moe_tiles out_hadamard_block=32 requires out_cols % 32 == 0, got {out_cols}"
        )
    if out_signs is not None and (
        not isinstance(out_signs, mx.array)
        or out_signs.ndim != 1
        or int(out_signs.shape[0]) != out_cols
        or out_signs.dtype not in _SIGN_DTYPES
    ):
        raise ValueError(
            f"prefill_moe_tiles out_signs must be 1D ({out_cols},) in {_SIGN_DTYPES}, "
            f"got {type(out_signs).__name__} {getattr(out_signs, 'shape', None)} "
            f"{getattr(out_signs, 'dtype', None)}"
        )
    return True, out_signs


def _lut4_canary_key(
    op: str,
    dtype: mx.Dtype,
    scale_dtype: mx.Dtype,
    group_size: int,
    bits: int,
    w_shape: tuple[int, ...],
    extra_flag: bool,
    tiling: Any,
    out_h32: bool = False,
    out_sign_dtype: Any = None,
    direct: bool = False,
) -> tuple:
    # Regime-independent key: lut4_lm does not compare against MLX's sorted affine
    # kernel, so one verified canary covers both wide and narrow tail chunks.
    base = (
        op,
        "lut4_lm",
        dtype,
        scale_dtype,
        int(group_size),
        int(bits),
        tuple(int(d) for d in w_shape),
        bool(extra_flag),
        tiling,
    )
    if out_h32:
        base = (*base, True, None if out_sign_dtype is None else str(out_sign_dtype))
    if direct:
        return (*base, "direct")
    return base


def warmup_lut4_canary(
    *,
    dtype: mx.Dtype = mx.bfloat16,
    scale_dtype: mx.Dtype | None = None,
    group_size: int = 32,
    bits: int = 4,
    experts: int = 256,
    hidden_size: int = 2048,
    inter_size: int = 512,
    rows_samples: tuple[int, ...] = (2048 * 8, 256 * 8),
    in_sign_dtypes: tuple[mx.Dtype | None, ...] = (mx.int8, None),
    out_h32_specs: tuple[tuple[bool, mx.Dtype | None], ...] = ((False, None), (True, mx.int8)),
    warm_down: bool = True,
) -> int:
    """Pre-compile and verify ``lut4_lm`` prefill tile kernels outside cold TTFT.

    Runs a tiny 1-expert, 2-row synthetic canary (<= 2 MB temp RAM) for each
    distinct tiling plan reached by ``rows_samples`` across requested
    ``gate_up`` ``out_h32_specs`` (and ``down`` when ``warm_down`` is True),
    plus ``mtplx_prefill_fwht32_vec`` for each requested ``in_sign_dtypes``
    (both ``HAS_SIGNS=True`` and ``HAS_SIGNS=False``). Returns the number of
    newly verified keys latched into ``_CHECKED``.
    """
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return 0
    sdt = dtype if scale_dtype is None else scale_dtype
    gs = int(group_size)
    b = int(bits)
    if b != 4 or gs not in _LUT4_GROUPS or dtype not in _DTYPES or sdt not in _DTYPES:
        return 0
    if (2 * inter_size) % BN != 0 or hidden_size % BN != 0:
        return 0
    if hidden_size % BK != 0 or inter_size % BK != 0:
        return 0
    mode_path = _path()
    if mode_path is None:
        return 0
    verified = 0
    # Tiny 2-row input/output check against 1-expert slices avoids ~300 MB temp RAM.
    rng = mx.random.key(17)
    raw_h = (mx.random.normal((2, 1, hidden_size), key=rng) * 0.1).astype(dtype)
    seen_in_keys: set[str | None] = set()
    seen_in_sdt: list[mx.Dtype | None] = []
    for isdt in in_sign_dtypes:
        if isdt is not None and isdt not in _SIGN_DTYPES:
            continue
        ikey = None if isdt is None else str(isdt)
        if ikey not in seen_in_keys:
            seen_in_keys.add(ikey)
            seen_in_sdt.append(isdt)
    if not seen_in_sdt:
        seen_in_sdt = [None]
    rot_samples: list[mx.array] = []
    for isdt in seen_in_sdt:
        s_vec = None if isdt is None else mx.ones((hidden_size,), dtype=isdt)
        rot_samples.append(
            _rotate_lut4_input(raw_h, signs=s_vec, hadamard_block=32, sign_mode="pre")
        )
    mx.eval(*rot_samples)
    x_h = rot_samples[0]
    x_i = (mx.random.normal((2, 1, inter_size), key=rng) * 0.1).astype(dtype)
    rm = mx.array([0, 1], dtype=mx.uint32)
    idx_s = mx.array([0, 0], dtype=mx.uint32)
    w_gu = mx.random.randint(0, 0x7FFFFFFF, (1, 2 * inter_size, hidden_size // 8), key=rng).astype(mx.uint32)
    s_gu = (mx.abs(mx.random.normal((1, 2 * inter_size, hidden_size // gs), key=rng)) * 0.05).astype(sdt)
    w_dn = mx.random.randint(0, 0x7FFFFFFF, (1, hidden_size, inter_size // 8), key=rng).astype(mx.uint32)
    s_dn = (mx.abs(mx.random.normal((1, hidden_size, inter_size // gs), key=rng)) * 0.05).astype(sdt)
    out_sign_bufs: dict[str, mx.array] = {}
    seen_spec_keys: set[tuple[bool, str | None]] = set()
    norm_specs: list[tuple[bool, mx.Dtype | None]] = []
    for use_h32, osdt in out_h32_specs:
        flag = bool(use_h32)
        sdt_opt = osdt if flag else None
        if sdt_opt is not None and sdt_opt not in _SIGN_DTYPES:
            continue
        skey = (flag, None if sdt_opt is None else str(sdt_opt))
        if skey not in seen_spec_keys:
            seen_spec_keys.add(skey)
            norm_specs.append((flag, sdt_opt))
    if not norm_specs:
        norm_specs = [(False, None)]
    for use_h32, osdt in norm_specs:
        if use_h32 and osdt is not None and str(osdt) not in out_sign_bufs:
            vals = (mx.random.randint(0, 2, (inter_size,), key=rng) * 2 - 1).astype(osdt)
            out_sign_bufs[str(osdt)] = vals
    for r_cnt in rows_samples:
        if mode_path == "simd":
            tg = ("simd", _simd_row_groups(r_cnt, experts, lut4=True))
            td = ("simd", _simd_row_groups(r_cnt, experts, lut4=True))
        else:
            tg = plan(r_cnt, experts, paired=True, bits=b)
            td = plan(r_cnt, experts, paired=False, bits=b)
        for use_h32, osdt in norm_specs:
            os_arr = out_sign_bufs[str(osdt)] if (use_h32 and osdt is not None) else None
            if mode_path == "simd":
                fn_g = lambda tg=tg, uh=use_h32, oa=os_arr: _launch_simd(
                    x_h, rm, w_gu, s_gu, None, idx_s, group_size=gs, bits=b,
                    rg=tg[1], paired=True, lut4=True, out_h32=uh, out_signs=oa,
                    _experts_override=experts,
                )
            else:
                fn_g = lambda tg=tg, uh=use_h32, oa=os_arr: _launch(
                    x_h, rm, w_gu, s_gu, None, idx_s, group_size=gs, bits=b,
                    paired=True, tiling=tg, lut4=True, out_h32=uh, out_signs=oa,
                    _experts_override=experts,
                )
            kg = _lut4_canary_key(
                "gate_up", dtype, sdt, gs, b, (experts, 2 * inter_size, hidden_size // 8),
                False, tg, out_h32=use_h32, out_sign_dtype=osdt,
            )
            if _CHECKED.get(kg) is None:
                _checked_lut4(
                    kg, fn_g, x_rot=x_h, row_map=rm, w=w_gu, scales=s_gu, idx=idx_s,
                    group_size=gs, paired=True, out_h32=use_h32, out_signs=os_arr,
                )
                verified += 1
        if warm_down:
            if mode_path == "simd":
                fn_d = lambda td=td: _launch_simd(
                    x_i, None, w_dn, s_dn, None, idx_s, group_size=gs, bits=b,
                    rg=td[1], lut4=True, _experts_override=experts,
                )
            else:
                fn_d = lambda td=td: _launch(
                    x_i, None, w_dn, s_dn, None, idx_s, group_size=gs, bits=b,
                    paired=False, tiling=td, lut4=True, _experts_override=experts,
                )
            kd_key = _lut4_canary_key("down", dtype, sdt, gs, b, (experts, hidden_size, inter_size // 8), False, td)
            if _CHECKED.get(kd_key) is None:
                _checked_lut4(kd_key, fn_d, x_rot=x_i, row_map=None, w=w_dn, scales=s_dn, idx=idx_s, group_size=gs, paired=False)
                verified += 1
    if (
        mode_path == "tensor_units" and experts == _VERIFY_WIDE_EXPERTS
        and hidden_size == _VERIFY_WIDE_HIDDEN and inter_size == _VERIFY_WIDE_INTER
        and gs == 32 and b == 4 and _forced_plan(paired=True) is None and _forced_plan(paired=False) is None
    ):
        v_plan = _VERIFY_WIDE_PLAN
        v_sched = direct_tile_schedule_from_sorted(
            idx_s, experts, v_plan.tile_rows, col_gu=_VERIFY_WIDE_COL_GU,
            col_dn=_VERIFY_WIDE_COL_DN if warm_down else 0,
        )
        for use_h32, osdt in norm_specs:
            os_arr = out_sign_bufs[str(osdt)] if (use_h32 and osdt is not None) else None
            kg_v = _lut4_canary_key(
                "gate_up", dtype, sdt, gs, b, (experts, 2 * inter_size, hidden_size // 8),
                False, v_plan, out_h32=use_h32, out_sign_dtype=osdt, direct=True,
            )
            if _CHECKED.get(kg_v) is None:
                _checked_lut4(
                    kg_v,
                    lambda uh=use_h32, oa=os_arr: _launch(
                        x_h, rm, w_gu, s_gu, None, idx_s, group_size=gs, bits=b, paired=True, tiling=v_plan,
                        lut4=True, out_h32=uh, out_signs=oa, _experts_override=experts, verify_schedule=v_sched,
                    ),
                    x_rot=x_h, row_map=rm, w=w_gu, scales=s_gu, idx=idx_s,
                    group_size=gs, paired=True, out_h32=use_h32, out_signs=os_arr,
                )
                verified += 1
        if warm_down:
            kd_v = _lut4_canary_key(
                "down", dtype, sdt, gs, b, (experts, hidden_size, inter_size // 8), False, v_plan, direct=True,
            )
            if _CHECKED.get(kd_v) is None:
                _checked_lut4(
                    kd_v,
                    lambda: _launch(
                        x_i, None, w_dn, s_dn, None, idx_s, group_size=gs, bits=b, paired=False, tiling=v_plan,
                        lut4=True, _experts_override=experts, verify_schedule=v_sched,
                    ),
                    x_rot=x_i, row_map=None, w=w_dn, scales=s_dn, idx=idx_s, group_size=gs, paired=False,
                )
                verified += 1
    return verified


def warmup_affine_canary(
    *,
    dtype: mx.Dtype = mx.bfloat16,
    group_size: int = 64,
    bits: int = 4,
    experts: int = 512,
    hidden_size: int = 2560,
    inter_size: int = 640,
    rows_samples: tuple[int, ...] = (256 * 10, 4096 * 10, 8192 * 10),
    warm_down: bool = True,
) -> int:
    """Pre-compile and bit-exact verify affine prefill tile kernels outside cold TTFT.

    Runs tiny 1-expert synthetic canaries (32 rows for MLX's ``narrow`` sorted
    regime and 64 rows for MLX's ``wide`` sorted regime, <= 4 MB temp RAM) for
    each distinct tiling plan reached by ``rows_samples`` across ``gate_up``
    and ``down``, latching the exact production ``_CHECKED`` keys so the first
    real 4K+ prefill pays zero verification overhead.
    """
    if not (mx.metal.is_available() and mx.default_device() == mx.gpu):
        return 0
    gs = int(group_size)
    b = int(bits)
    if b not in _BITS or gs not in _GROUPS or dtype not in _DTYPES:
        return 0
    if (2 * inter_size) % BN != 0 or hidden_size % BN != 0:
        return 0
    if hidden_size % BK != 0 or inter_size % BK != 0:
        return 0
    mode_path = _path()
    if mode_path is None:
        return 0
    if not (gate_up_enabled(mode="affine") or (warm_down and down_enabled(mode="affine"))):
        return 0

    from mtplx import moe_sorted_gather

    pack_factor = 32 // b
    if hidden_size % pack_factor != 0 or inter_size % pack_factor != 0:
        return 0
    rng = mx.random.key(29)
    # 64 rows on 1 expert genuinely exercises MLX's wide (BM=64) gather_qmm
    # kernel; 32 rows on 1 expert exercises MLX's narrow (BM=32) kernel.
    max_canary_rows = 64
    x_h_full = (mx.random.normal((max_canary_rows, 1, hidden_size), key=rng) * 0.1).astype(dtype)
    x_i_full = (mx.random.normal((max_canary_rows, 1, inter_size), key=rng) * 0.1).astype(dtype)
    w_gu = mx.random.randint(
        0, 0x7FFFFFFF, (1, 2 * inter_size, hidden_size // pack_factor), key=rng
    ).astype(mx.uint32)
    s_gu = (mx.abs(mx.random.normal((1, 2 * inter_size, hidden_size // gs), key=rng)) * 0.05).astype(dtype)
    b_gu = (mx.random.normal((1, 2 * inter_size, hidden_size // gs), key=rng) * 0.02).astype(dtype)
    w_dn = mx.random.randint(
        0, 0x7FFFFFFF, (1, hidden_size, inter_size // pack_factor), key=rng
    ).astype(mx.uint32)
    s_dn = (mx.abs(mx.random.normal((1, hidden_size, inter_size // gs), key=rng)) * 0.05).astype(dtype)
    b_dn = (mx.random.normal((1, hidden_size, inter_size // gs), key=rng) * 0.02).astype(dtype)
    mx.eval(x_h_full, x_i_full, w_gu, s_gu, b_gu, w_dn, s_dn, b_dn)

    def _plan_for(r_cnt: int, *, paired: bool) -> Any:
        if mode_path == "simd":
            return ("simd", _simd_row_groups(r_cnt, experts, lut4=False))
        try:
            return plan(r_cnt, experts, paired=paired, bits=b)
        except TypeError:
            return plan(r_cnt, experts, paired=paired)

    verified = 0
    for r_cnt in rows_samples:
        reg = _regime(int(r_cnt), experts)
        c_rows = 64 if reg == "wide" else 32
        rm = mx.arange(c_rows, dtype=mx.uint32)
        idx_s = mx.zeros((c_rows,), dtype=mx.uint32)
        x_h = x_h_full[:c_rows]
        x_i = x_i_full[:c_rows]

        if gate_up_enabled(mode="affine"):
            tg = _plan_for(int(r_cnt), paired=True)
            kg = (
                "gate_up",
                dtype,
                gs,
                b,
                (experts, 2 * inter_size, hidden_size // pack_factor),
                tg,
                reg,
            )
            if _CHECKED.get(kg) is None:
                if mode_path == "simd":
                    ours_g = lambda tg=tg, x_h=x_h, rm=rm, idx_s=idx_s: _launch_simd(
                        x_h, rm, w_gu, s_gu, b_gu, idx_s,
                        group_size=gs, bits=b, rg=tg[1], paired=True, lut4=False,
                        _experts_override=experts,
                    )
                else:
                    ours_g = lambda tg=tg, x_h=x_h, rm=rm, idx_s=idx_s: _launch(
                        x_h, rm, w_gu, s_gu, b_gu, idx_s,
                        group_size=gs, bits=b, paired=True, tiling=tg, lut4=False,
                        _experts_override=experts,
                    )
                shipped_g = lambda x_h=x_h, rm=rm, idx_s=idx_s: moe_sorted_gather.swiglu_rows(
                    x_h, rm, w_gu, s_gu, b_gu, idx_s, group_size=gs, bits=b, mode="affine"
                )
                passed, _ = _checked(kg, ours_g, shipped_g)
                if passed:
                    verified += 1

        if warm_down and down_enabled(mode="affine"):
            td = _plan_for(int(r_cnt), paired=False)
            kd = (
                "down",
                dtype,
                gs,
                b,
                (experts, hidden_size, inter_size // pack_factor),
                td,
                reg,
            )
            if _CHECKED.get(kd) is None:
                if mode_path == "simd":
                    ours_d = lambda td=td, x_i=x_i, idx_s=idx_s: _launch_simd(
                        x_i, None, w_dn, s_dn, b_dn, idx_s,
                        group_size=gs, bits=b, rg=td[1], lut4=False,
                        _experts_override=experts,
                    )
                else:
                    ours_d = lambda td=td, x_i=x_i, idx_s=idx_s: _launch(
                        x_i, None, w_dn, s_dn, b_dn, idx_s,
                        group_size=gs, bits=b, paired=False, tiling=td, lut4=False,
                        _experts_override=experts,
                    )
                shipped_d = lambda x_i=x_i, idx_s=idx_s: moe_sorted_gather.gather_qmm(
                    x_i, w_dn, s_dn, b_dn, rhs_indices=idx_s, transpose=True,
                    group_size=gs, bits=b, mode="affine", sorted_indices=True,
                )
                passed, _ = _checked(kd, ours_d, shipped_d)
                if passed:
                    verified += 1

    return verified


_LUT4_CANARY_MAX_COLS = 128


def _checked_lut4(
    key: tuple,
    ours_fn,
    *,
    x_rot: mx.array,
    row_map: mx.array | None,
    w: mx.array,
    scales: mx.array,
    idx: mx.array,
    group_size: int,
    paired: bool,
    up=None,
    out_h32: bool = False,
    out_signs: mx.array | None = None,
) -> mx.array:
    """Fast, bounded-memory first-use canary for ``lut4_lm`` (fails closed on mismatch).

    Samples at most 2 boundary positions (first, last) and at most 128 output
    columns (<= 2 MB temp RAM instead of 32 MB full-expert FP32 dequant),
    latching the verdict per regime-independent kernel key so cold tail chunks
    do not stall mid-graph.
    """

    from mtplx.compile_state import in_compiled_step_body

    passed = _CHECKED.get(key)
    if passed is True:
        return ours_fn()
    if passed is False:
        raise RuntimeError(f"prefill_moe_tiles lut4_lm kernel previously failed canary for {key}")
    if in_compiled_step_body():
        return ours_fn()
    _STATS["checks"] += 1
    try:
        ours = ours_fn()
        rows = int(idx.shape[0])
        cand_pos = [0] if rows <= 1 else [0, rows - 1]
        pos_arr = mx.array(cand_pos, dtype=mx.int32)
        e_arr = idx[pos_arr].astype(mx.int32)
        tok_arr = row_map[pos_arr].astype(mx.int32) if row_map is not None else pos_arr
        x_flat = x_rot.reshape(-1, int(x_rot.shape[-1]))
        dtype = x_rot.dtype
        out_c = int(ours.shape[-1])
        c_chk = min(out_c, _LUT4_CANARY_MAX_COLS)
        xv = mx.take(x_flat, tok_arr, axis=0).astype(mx.float32)  # [P, K]
        import mlx.nn as nn

        if paired:
            if up is None:
                half_n = int(w.shape[1]) // 2
                wg_s = mx.take(w[:, :c_chk, :], e_arr, axis=0)
                sg_s = mx.take(scales[:, :c_chk, :], e_arr, axis=0)
                wu_s = mx.take(w[:, half_n : half_n + c_chk, :], e_arr, axis=0)
                su_s = mx.take(scales[:, half_n : half_n + c_chk, :], e_arr, axis=0)
            else:
                wg_s = mx.take(w[:, :c_chk, :], e_arr, axis=0)
                sg_s = mx.take(scales[:, :c_chk, :], e_arr, axis=0)
                wu_s = mx.take(up[0][:, :c_chk, :], e_arr, axis=0)
                su_s = mx.take(up[1][:, :c_chk, :], e_arr, axis=0)
            wg_f = _dequant_lut4_rows_f32(wg_s, sg_s, int(group_size))  # [P, c_chk, K]
            wu_f = _dequant_lut4_rows_f32(wu_s, su_s, int(group_size))
            g_t = mx.sum(wg_f * xv[:, None, :], axis=-1).astype(dtype)
            u_t = mx.sum(wu_f * xv[:, None, :], axis=-1).astype(dtype)
            want = nn.silu(g_t) * u_t
            if out_h32:
                os_slice = out_signs[:c_chk] if out_signs is not None else None
                want = _rotate_lut4_input(want, signs=os_slice, hadamard_block=32, sign_mode="pre")
        else:
            w_s = mx.take(w[:, :c_chk, :], e_arr, axis=0)
            s_s = mx.take(scales[:, :c_chk, :], e_arr, axis=0)
            w_f = _dequant_lut4_rows_f32(w_s, s_s, int(group_size))
            want = mx.sum(w_f * xv[:, None, :], axis=-1).astype(dtype)
        got = ours[pos_arr, 0, :c_chk]
        wf = want.astype(mx.float32).reshape(-1)
        gf = got.astype(mx.float32).reshape(-1)
        diff = gf - wf
        finite_ok = mx.all(mx.isfinite(ours))
        wn_a = mx.sqrt(mx.sum(wf * wf))
        gn_a = mx.sqrt(mx.sum(gf * gf))
        dn_a = mx.sqrt(mx.sum(diff * diff))
        dot_a = mx.sum(wf * gf)
        max_a = mx.max(mx.abs(diff))
        mx.eval(ours, finite_ok, wn_a, gn_a, dn_a, dot_a, max_a)
        if not bool(finite_ok.item()):
            raise RuntimeError("non-finite output in lut4_lm prefill tile kernel")
        wn = float(wn_a.item())
        gn = float(gn_a.item())
        dn = float(dn_a.item())
        if wn < 1e-6:
            max_abs = float(max_a.item())
            if max_abs > 1e-3:
                raise RuntimeError(f"zero-ref max_abs={max_abs:.4g} > 1e-3")
        else:
            cos = float(dot_a.item()) / max(wn * gn, 1e-12)
            rel = dn / wn
            min_cos = 0.9995 if dtype == mx.bfloat16 else 0.9999
            max_rel = 0.03 if dtype == mx.bfloat16 else 0.01
            if cos < min_cos or rel > max_rel:
                raise RuntimeError(f"cos={cos:.6f} (min {min_cos}), rel_l2={rel:.5f} (max {max_rel})")
    except Exception as exc:
        _CHECKED[key] = False
        _STATS["check_failures"] += 1
        raise RuntimeError(f"[prefill-moe-tiles] lut4_lm canary failed for {key}: {exc}") from exc
    _CHECKED[key] = True
    return ours


def _resolve_nax_verify(
    idx: mx.array, rows: int, experts: int, *, paired: bool, k: int, out_cols: int,
    bits: int, group_size: int, dtype: Any, is_lut4: bool, verify_schedule: Any,
    up: Any = None, row_map: Any = None,
) -> tuple[Plan, Any, bool]:
    use_verify = _verify_wide_lut4_applies(
        rows, experts, paired=paired, k=k, out_cols=out_cols, bits=bits, group_size=group_size,
        dtype=dtype, is_lut4=is_lut4, up=up, row_map=row_map,
    )
    tiling = plan(rows, experts, paired=paired, bits=int(bits), lut4=is_lut4, verify=use_verify)
    active_sched = verify_schedule
    sched_matches = (
        isinstance(active_sched, DirectTileSchedule)
        and active_sched.bm == tiling.tile_rows and active_sched.experts == experts and active_sched.rows == rows
    )
    if use_verify and tiling == _VERIFY_WIDE_PLAN and not sched_matches:
        active_sched = direct_tile_schedule_from_sorted(
            idx, experts, tiling.tile_rows,
            col_gu=_VERIFY_WIDE_COL_GU if paired else 0, col_dn=0 if paired else _VERIFY_WIDE_COL_DN,
        )
        sched_matches = True
    return tiling, active_sched, bool(sched_matches)


def gate_up(
    tokens,
    row_map,
    w,
    scales,
    biases,
    idx,
    *,
    group_size,
    bits,
    mode="affine",
    shipped=None,
    up=None,
    signs: mx.array | None = None,
    hadamard_block: int = 0,
    sign_mode: str = "pre",
    out_hadamard_block: int = 0,
    out_signs: mx.array | None = None,
    out_sign_mode: str = "pre",
    verify_schedule: tuple[mx.array, mx.array] | None = None,
):
    """``silu(gate) * up`` of the fused ``[gate | up]`` (or separate ``up``) sorted
    gather over ``tokens[row_map]``, as ``[rows, 1, OUTC]``; None when the shipped
    affine path must run.

    For ``mode == "lut4_lm"``, forced ON across both NAX (M5) and SIMD (M1-M4)
    with ``min_rows=1``; optionally rotates ``tokens`` once via ``fwht_block``
    when ``hadamard_block == 32``. When ``out_hadamard_block == 32`` (for both
    ``lut4_lm`` and ``affine``), fuses block-32 FWHT (with optional ``out_signs``)
    directly into the SwiGLU epilogue, bit-identical to a standalone FWHT-32 pass.
    """

    m_str = str(mode)
    is_lut4 = m_str == "lut4_lm"
    if not gate_up_enabled(mode=m_str):
        return None
    if row_map is None or row_map.ndim != 1 or row_map.dtype != mx.uint32:
        return None
    if idx is None or int(row_map.shape[0]) != int(idx.shape[0]):
        return None
    if not _applies(
        tokens, w, scales, biases, idx,
        group_size=group_size, bits=bits, mode=m_str, rows_of_x=None, up=up,
    ):
        return None
    out_cols = int(w.shape[1]) if up is not None else int(w.shape[1]) // 2
    use_out_h32, valid_out_signs = _validate_out_h32(
        out_hadamard_block, out_signs, out_sign_mode, out_cols
    )
    out_sign_dt = valid_out_signs.dtype if (use_out_h32 and valid_out_signs is not None) else None
    x_in = (
        _rotate_lut4_input(tokens, signs=signs, hadamard_block=hadamard_block, sign_mode=sign_mode)
        if is_lut4
        else tokens
    )
    rows, experts = int(idx.shape[0]), int(w.shape[0])
    k_dim = int(w.shape[2]) * 32 // int(bits)
    if _path() == "simd":
        tiling = ("simd", _simd_row_groups(rows, experts, lut4=is_lut4))
        use_direct_key = False

        def ours():
            return _launch_simd(
                x_in, row_map, w, scales, biases, idx,
                group_size=int(group_size), bits=int(bits), rg=tiling[1],
                paired=True, lut4=is_lut4, up=up,
                out_h32=use_out_h32, out_signs=valid_out_signs,
            )
    else:
        tiling, active_sched, use_direct_key = _resolve_nax_verify(
            idx, rows, experts, paired=True, k=k_dim, out_cols=out_cols,
            bits=int(bits), group_size=int(group_size), dtype=x_in.dtype,
            is_lut4=is_lut4, verify_schedule=verify_schedule, up=up,
        )
        kw = dict(
            group_size=int(group_size), bits=int(bits), paired=True, tiling=tiling,
            lut4=is_lut4, up=up, out_h32=use_out_h32, out_signs=valid_out_signs,
        )

        def ours():
            return _launch(x_in, row_map, w, scales, biases, idx, verify_schedule=active_sched, **kw)

    if is_lut4:
        key = _lut4_canary_key(
            "gate_up", x_in.dtype, scales.dtype, int(group_size), int(bits),
            tuple(w.shape), up is not None, tiling,
            out_h32=use_out_h32, out_sign_dtype=out_sign_dt, direct=use_direct_key,
        )
        out = _checked_lut4(
            key, ours, x_rot=x_in, row_map=row_map, w=w, scales=scales,
            idx=idx, group_size=int(group_size), paired=True, up=up,
            out_h32=use_out_h32, out_signs=valid_out_signs,
        )
        _STATS["gate_up_calls"] += 1
        return out

    if shipped is None:
        def shipped():
            from mtplx import moe_sorted_gather

            base = moe_sorted_gather.swiglu_rows(
                tokens, row_map, w, scales, biases, idx, group_size=group_size, bits=bits, mode=mode
            )
            if use_out_h32:
                return _rotate_lut4_input(
                    base, signs=valid_out_signs, hadamard_block=32, sign_mode="pre"
                )
            return base

    key_base = ("gate_up", tokens.dtype, int(group_size), int(bits), tuple(w.shape), tiling, _regime(rows, experts))
    out_sign_key = None if out_sign_dt is None else str(out_sign_dt)
    key = (*key_base, "h32", out_sign_key) if use_out_h32 else key_base
    passed, first = _checked(key, ours, shipped)
    if not passed:
        _STATS["fallbacks"] += 1
        return None
    _STATS["gate_up_calls"] += 1
    return first if first is not None else ours()


def down(
    h,
    w,
    scales,
    biases,
    idx,
    *,
    group_size,
    bits,
    mode="affine",
    shipped=None,
    row_map: mx.array | None = None,
    signs: mx.array | None = None,
    hadamard_block: int = 0,
    sign_mode: str = "pre",
    verify_schedule: tuple[mx.array, mx.array] | None = None,
):
    """``gather_qmm(h, w, ..., rhs_indices=idx, sorted_indices=True)`` for
    expert-sorted rows ``h`` ``[rows, 1, K]`` (or mapped via ``row_map``), as
    ``[rows, 1, N]``; None when the shipped affine path must run.

    For ``mode == "lut4_lm"``, forced ON across both NAX (M5) and SIMD (M1-M4)
    with ``min_rows=1``; optionally rotates ``h`` once via ``fwht_block`` when
    ``hadamard_block == 32``.
    """

    m_str = str(mode)
    is_lut4 = m_str == "lut4_lm"
    if not down_enabled(mode=m_str):
        return None
    if row_map is not None:
        if row_map.ndim != 1 or row_map.dtype != mx.uint32:
            return None
        if idx is None or int(row_map.shape[0]) != int(idx.shape[0]):
            return None
    expected_rows = None if row_map is not None else (int(idx.shape[0]) if idx is not None else None)
    if not _applies(
        h, w, scales, biases, idx,
        group_size=group_size, bits=bits, mode=m_str, rows_of_x=expected_rows,
    ):
        return None
    h_in = (
        _rotate_lut4_input(h, signs=signs, hadamard_block=hadamard_block, sign_mode=sign_mode)
        if is_lut4
        else h
    )
    rows, experts = int(idx.shape[0]), int(w.shape[0])
    k_dim = int(w.shape[2]) * 32 // int(bits)
    out_cols = int(w.shape[1])
    if _path() == "simd":
        tiling = ("simd", _simd_row_groups(rows, experts, lut4=is_lut4))
        use_direct_key = False

        def ours():
            return _launch_simd(
                h_in, row_map, w, scales, biases, idx,
                group_size=int(group_size), bits=int(bits), rg=tiling[1], lut4=is_lut4,
            )
    else:
        tiling, active_sched, use_direct_key = _resolve_nax_verify(
            idx, rows, experts, paired=False, k=k_dim, out_cols=out_cols,
            bits=int(bits), group_size=int(group_size), dtype=h_in.dtype,
            is_lut4=is_lut4, verify_schedule=verify_schedule, row_map=row_map,
        )
        kw = dict(group_size=int(group_size), bits=int(bits), paired=False, tiling=tiling, lut4=is_lut4)

        def ours():
            return _launch(h_in, row_map, w, scales, biases, idx, verify_schedule=active_sched, **kw)

    if is_lut4:
        key = _lut4_canary_key(
            "down", h_in.dtype, scales.dtype, int(group_size), int(bits),
            tuple(w.shape), row_map is not None, tiling, direct=use_direct_key,
        )
        out = _checked_lut4(
            key, ours, x_rot=h_in, row_map=row_map, w=w, scales=scales,
            idx=idx, group_size=int(group_size), paired=False,
        )
        _STATS["down_calls"] += 1
        return out

    if shipped is None:
        def shipped():
            from mtplx import moe_sorted_gather

            src = h[row_map] if row_map is not None else h
            return moe_sorted_gather.gather_qmm(
                src, w, scales, biases, rhs_indices=idx, transpose=True,
                group_size=group_size, bits=bits, mode=mode, sorted_indices=True,
            )

    key = ("down", h.dtype, int(group_size), int(bits), tuple(w.shape), tiling, _regime(rows, experts))
    passed, first = _checked(key, ours, shipped)
    if not passed:
        _STATS["fallbacks"] += 1
        return None
    _STATS["down_calls"] += 1
    return first if first is not None else ours()


def _prefill_forward() -> bool:
    """A prefill chunk's eager forward: never a decode or verify round, never
    the body of a compiled step (whose trace cannot run the first-use check)."""

    from mtplx.attention_context import current_attention_phase
    from mtplx.compile_state import in_compiled_step_body

    return current_attention_phase() == "prefill" and not in_compiled_step_body()


def _down_proj_h32_spec(
    module: Any, out_cols: int, dtype: mx.Dtype
) -> tuple[Any, mx.array | None] | None:
    """Return ``(down_proj, signs)`` when ``module.down_proj`` will consume a
    pre-rotated block-32 FWHT activation directly inside :func:`switch_down`."""

    dp = getattr(module, "down_proj", None)
    if dp is None or str(getattr(dp, "mode", "affine")) != "lut4_lm":
        return None
    if not down_enabled(mode="lut4_lm") or dtype not in _DTYPES:
        return None
    try:
        if "bias" in dp:
            return None
    except TypeError:
        pass
    if getattr(dp, "biases", None) is not None:
        return None
    if int(getattr(dp, "bits", 0) or 0) != 4:
        return None
    dp_gs = int(getattr(dp, "group_size", 0) or 0)
    if dp_gs not in _LUT4_GROUPS or out_cols % dp_gs != 0:
        return None
    if int(getattr(dp, "hadamard_block", 0) or 0) != 32:
        return None
    if str(getattr(dp, "sign_mode", "pre")) != "pre":
        return None
    dp_w = getattr(dp, "lut4_weight", None)
    dp_s = getattr(dp, "scales", None)
    if not isinstance(dp_w, mx.array) or dp_w.ndim != 3 or dp_w.dtype != mx.uint32:
        return None
    if not isinstance(dp_s, mx.array) or dp_s.dtype not in _DTYPES:
        return None
    if int(dp_w.shape[1]) % BN != 0 or int(dp_w.shape[2]) * 8 != out_cols or out_cols % BK != 0:
        return None
    dp_signs = getattr(dp, "hadamard_in_signs", None)
    if dp_signs is not None and (
        not isinstance(dp_signs, mx.array)
        or dp_signs.ndim != 1
        or int(dp_signs.shape[0]) != out_cols
        or dp_signs.dtype not in _SIGN_DTYPES
    ):
        return None
    return dp, dp_signs


def switch_gate_up(module, tokens, row_map, idx, *, out_h32: bool | None = None, verify_schedule=None):
    """The model's call site for gate/up: ``module`` is the fused gate/up switch
    block (``gu_weight`` or ``gu_lut4_weight``, ``gu_scales``, ``gu_biases``,
    ``group_size``, ``bits``, ``mode``)."""

    _PREROTATED_H.set(None)
    _VERIFY_SCHEDULE.set(None)
    allow_h32 = fused_out_h32_enabled() if out_h32 is None else bool(out_h32)
    mod_mode = str(getattr(module, "mode", "affine"))
    if mod_mode == "lut4_lm":
        w = module.gu_lut4_weight
        if os.environ.get(ENV_ROUTE_STATS) and _prefill_forward():
            from mtplx.kernels import prefill_moe_route_stats

            prefill_moe_route_stats.note(idx, int(w.shape[0]), int(tokens.shape[0]))
        out_cols = int(w.shape[1]) // 2
        dp_spec = _down_proj_h32_spec(module, out_cols, tokens.dtype) if allow_h32 else None
        shared_sched = verify_schedule
        if (
            shared_sched is None and idx is not None and idx.ndim == 1 and idx.dtype == mx.uint32
            and _verify_wide_lut4_applies(
                int(idx.shape[0]), int(w.shape[0]), paired=True, k=int(w.shape[2]) * 8,
                out_cols=out_cols, bits=int(module.bits), group_size=int(module.group_size),
                dtype=tokens.dtype, is_lut4=True,
            )
        ):
            dp = getattr(module, "down_proj", None)
            dp_w = (
                getattr(dp, "lut4_weight", None)
                if dp is not None and str(getattr(dp, "mode", "affine")) == "lut4_lm"
                and int(getattr(dp, "bits", 0) or 0) == 4 and int(getattr(dp, "group_size", 0) or 0) == 32
                else None
            )
            col_dn = (
                _VERIFY_WIDE_COL_DN
                if isinstance(dp_w, mx.array)
                and tuple(int(d) for d in dp_w.shape) == (_VERIFY_WIDE_EXPERTS, _VERIFY_WIDE_HIDDEN, _VERIFY_WIDE_INTER // 8)
                else 0
            )
            shared_sched = direct_tile_schedule_from_sorted(
                idx, _VERIFY_WIDE_EXPERTS, _VERIFY_WIDE_PLAN.tile_rows,
                col_gu=_VERIFY_WIDE_COL_GU, col_dn=col_dn,
            )
        out = gate_up(
            tokens,
            row_map,
            w,
            module.gu_scales,
            None,
            idx,
            group_size=module.group_size,
            bits=module.bits,
            mode="lut4_lm",
            signs=getattr(module, "gu_hadamard_in_signs", None),
            hadamard_block=int(getattr(module, "hadamard_block", 32) or 0),
            sign_mode=str(getattr(module, "sign_mode", "pre")),
            out_hadamard_block=32 if dp_spec is not None else 0,
            out_signs=dp_spec[1] if dp_spec is not None else None,
            out_sign_mode="pre",
            verify_schedule=shared_sched,
        )
        if out is not None:
            if dp_spec is not None:
                _PREROTATED_H.set((out, dp_spec[0], dp_spec[1], 32, "pre"))
            if (
                verify_schedule is None
                and isinstance(shared_sched, DirectTileSchedule)
                and shared_sched.col_dn > 0
            ):
                _VERIFY_SCHEDULE.set(shared_sched)
        return out
    if os.environ.get(ENV_ROUTE_STATS) and _prefill_forward():
        from mtplx.kernels import prefill_moe_route_stats

        prefill_moe_route_stats.note(idx, int(module.gu_weight.shape[0]), int(tokens.shape[0]))
    if not _prefill_forward():
        return None
    if smode_moe_a8_enabled():
        a8_out = gate_up_a8(
            tokens,
            row_map,
            module.gu_weight,
            module.gu_scales,
            module.gu_biases,
            idx,
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
        )
        if a8_out is not None:
            return a8_out
    if not gate_up_enabled():
        return None
    dp_spec = (
        _down_proj_h32_spec(module, int(module.gu_weight.shape[1]) // 2, tokens.dtype)
        if allow_h32
        else None
    )
    out = gate_up(
        tokens, row_map, module.gu_weight, module.gu_scales, module.gu_biases, idx,
        group_size=module.group_size, bits=module.bits, mode=module.mode,
        out_hadamard_block=32 if dp_spec is not None else 0,
        out_signs=dp_spec[1] if dp_spec is not None else None,
        out_sign_mode="pre",
    )
    if out is not None and dp_spec is not None:
        _PREROTATED_H.set((out, dp_spec[0], dp_spec[1], 32, "pre"))
    return out


# ---------------------------------------------------------------------------
# Safe One-Expert View Binding (MLX 50 MB CB Split Cap)
# ---------------------------------------------------------------------------


def _metal_validation_active() -> bool:
    for var in ("MTL_SHADER_VALIDATION", "METAL_DEVICE_WRAPPER_TYPE", "MTL_DEBUG_LAYER"):
        raw = (os.environ.get(var) or "").strip().lower()
        if raw and raw not in _FALSY:
            return True
    return False


def one_expert_view_enabled(*, default: bool = False) -> bool:
    """True when ``w[:1]`` zero-copy view binding is allowed for >50 MB weight banks."""
    if _metal_validation_active():
        return False
    raw = (os.environ.get(ENV_ONE_EXPERT_VIEW) or "").strip().lower()
    if not raw:
        return default
    return raw not in _FALSY


def _expected_c_strides(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    strides = [0] * len(shape)
    running = int(itemsize)
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = running
        running *= max(1, int(shape[i]))
    return tuple(strides)


def _buffer_data_ptr(arr: mx.array) -> int:
    raw = np.asarray(arr.view(mx.uint16)) if arr.dtype == mx.bfloat16 else np.asarray(arr)
    return int(raw.__array_interface__["data"][0])


def _verify_contiguous_expert_alias(arr: mx.array) -> bool:
    """Return True iff ``arr`` has strictly C-contiguous packed experts and ``arr[:1]`` aliases it."""
    shape = tuple(int(d) for d in arr.shape)
    experts = shape[0]
    if experts <= 1:
        return False
    total_bytes = int(arr.nbytes)
    if total_bytes <= 0 or (total_bytes % experts) != 0:
        return False
    expert_bytes = total_bytes // experts

    mv_full = memoryview(arr)
    if not mv_full.c_contiguous or int(mv_full.nbytes) != total_bytes:
        return False
    if len(mv_full.strides) != len(shape):
        return False
    # Explicitly verify axis-0 expert stride even when inner dims equal 1
    # (e.g. a fused gate/up slice of shape (E, 1, K) has stride[0] = 2 * K * itemsize).
    if int(mv_full.strides[0]) != expert_bytes:
        return False
    exp_strides = _expected_c_strides(shape, int(mv_full.itemsize))
    for dim, got_st, want_st in zip(shape, mv_full.strides, exp_strides):
        if dim > 1 and int(got_st) != want_st:
            return False

    view0 = arr[:1]
    view1 = arr[1:2]
    mv_v0 = memoryview(view0)
    mv_v1 = memoryview(view1)
    if not mv_v0.c_contiguous or not mv_v1.c_contiguous:
        return False

    ptr_full = _buffer_data_ptr(arr)
    ptr_v0 = _buffer_data_ptr(view0)
    ptr_v1 = _buffer_data_ptr(view1)
    return (
        ptr_full != 0
        and ptr_v0 == ptr_full
        and ptr_v1 == ptr_full + expert_bytes
    )


def one_expert_view_if_aliased(
    arr: mx.array,
    *,
    force: bool = False,
    min_bytes: int = _ONE_EXPERT_VIEW_MIN_BYTES,
) -> tuple[mx.array, mx.array]:
    """Return ``(view, owner)`` using ``arr[:1]`` when contiguous aliasing is verified.

    Binding a full multi-expert weight bank (e.g. 256 experts = ~450 MB) to a
    custom ``mx.fast.metal_kernel`` charges the entire bank against MLX's ~50 MB
    per-command-buffer byte threshold, splitting command buffers prematurely.
    When Metal shader validation is off, ``arr`` is strictly C-contiguous across
    every expert (never a strided gate/up or column slice), ``arr[:1]`` shares
    offset 0, and ``arr[1:2]`` sits exactly ``expert_bytes`` after offset 0,
    passing ``arr[:1]`` keeps the owner strongly referenced while reporting only
    ``1/E`` bytes to MLX's CB heuristic.

    Always returns ``(arr, arr)`` when disabled, under Metal validation, below
    ``min_bytes``, on any strided/broadcast/sliced view, or if contiguous
    aliasing cannot be verified.
    """
    if not (force and not _metal_validation_active()) and not one_expert_view_enabled():
        return arr, arr
    if not isinstance(arr, mx.array) or arr.ndim < 2 or int(arr.shape[0]) <= 1:
        return arr, arr
    if int(arr.nbytes) < int(min_bytes):
        return arr, arr
    key = id(arr)
    sig = (tuple(int(d) for d in arr.shape), str(arr.dtype))
    cached = _ALIAS_VERIFIED_IDS.get(key)
    if (
        cached is not None
        and cached[0]() is arr
        and cached[1] == sig[0]
        and cached[2] == sig[1]
    ):
        if cached[3]:
            _STATS["one_expert_views_bound"] += 1
            return arr[:1], arr
        return arr, arr
    try:
        aliased = _verify_contiguous_expert_alias(arr)
    except Exception:
        aliased = False
    if len(_ALIAS_VERIFIED_IDS) > 4096:
        _ALIAS_VERIFIED_IDS.clear()
    try:
        ref: Any = weakref.ref(arr)
    except TypeError:
        ref = None
    if ref is not None:
        _ALIAS_VERIFIED_IDS[key] = (ref, sig[0], sig[1], aliased)
    if aliased:
        _STATS["one_expert_views_bound"] += 1
        return arr[:1], arr
    return arr, arr


# ---------------------------------------------------------------------------
# Clean-Room Opt-In S-Mode Q4/Q6/Q8 MoE A8 Gate+Up Prefill (M5+ NAX ONLY)
# ---------------------------------------------------------------------------


def smode_moe_a8_prefill_active() -> bool:
    """True strictly inside an opt-in S-Mode prefill scope."""
    return bool(_SMODE_MOE_A8_ACTIVE.get())


@contextlib.contextmanager
def smode_moe_a8_prefill_scope(active: bool = True) -> Iterator[None]:
    """Activate S-Mode Q4/Q6/Q8 MoE A8 Gate+Up prefill strictly for this block."""
    token = _SMODE_MOE_A8_ACTIVE.set(bool(active))
    try:
        yield
    finally:
        _SMODE_MOE_A8_ACTIVE.reset(token)


def smode_moe_a8_enabled() -> bool:
    """True ONLY in opt-in S-Mode (or explicit ``MTPLX_SMODE_MOE_A8_PREFILL=1``).

    ALWAYS False in default lossless mode with unset env.
    """
    raw = (os.environ.get(ENV_SMODE_MOE_A8) or "").strip().lower()
    if raw in _FALSY:
        return False
    if raw in _TRUTHY:
        return True
    return smode_moe_a8_prefill_active()


def moe_a8_min_rows() -> int:
    """Minimum routed rows for S-Mode Q4/Q6/Q8 MoE A8 prefill (default 1024)."""
    raw = (os.environ.get(ENV_SMODE_MOE_A8_MIN_ROWS) or "").strip()
    if raw:
        try:
            return max(64, int(raw))
        except ValueError:
            pass
    return _A8_DEFAULT_MIN_ROWS


@lru_cache(maxsize=16)
def _quantize_tokens_a8_kernel(dtype: mx.Dtype, gs: int):
    elems = gs // 32
    dt_tag = "bf16" if dtype == mx.bfloat16 else "fp16"
    in_t = "bfloat" if dtype == mx.bfloat16 else "half"
    if elems == 1:
        load_and_store = """
  const float v0 = float(x[base]);
  const bool lnan = isnan(v0);
  const float lmax = lnan ? 0.0f : fabs(v0);
  const float gmax = simd_max(lmax);
  const bool any_nan = simd_any(lnan);
  const float sc = any_nan ? NAN : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
  const float inv = (any_nan || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);
  const int8_t q0 = (!any_nan && inv > 0.0f) ? int8_t(clamp(rint(v0 * inv), -127.0f, 127.0f)) : int8_t(0);
  qa[base] = q0;
  const int32_t rsum = simd_sum(int32_t(q0));"""
    elif elems == 2:
        load_and_store = f"""
  const float2 vf = float2(*reinterpret_cast<const device vec<{in_t}, 2>*>(x + base));
  const bool lnan = isnan(vf.x) || isnan(vf.y);
  const float lmax = lnan ? 0.0f : max(fabs(vf.x), fabs(vf.y));
  const float gmax = simd_max(lmax);
  const bool any_nan = simd_any(lnan);
  const float sc = any_nan ? NAN : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
  const float inv = (any_nan || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);
  char2 q(0, 0);
  if (!any_nan && inv > 0.0f) {{
    q.x = int8_t(clamp(rint(vf.x * inv), -127.0f, 127.0f));
    q.y = int8_t(clamp(rint(vf.y * inv), -127.0f, 127.0f));
  }}
  *reinterpret_cast<device char2*>(qa + base) = q;
  const int32_t rsum = simd_sum(int32_t(q.x) + int32_t(q.y));"""
    else:
        load_and_store = f"""
  const float4 vf = float4(*reinterpret_cast<const device vec<{in_t}, 4>*>(x + base));
  const bool lnan = isnan(vf.x) || isnan(vf.y) || isnan(vf.z) || isnan(vf.w);
  const float lmax = lnan ? 0.0f : max(max(fabs(vf.x), fabs(vf.y)), max(fabs(vf.z), fabs(vf.w)));
  const float gmax = simd_max(lmax);
  const bool any_nan = simd_any(lnan);
  const float sc = any_nan ? NAN : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
  const float inv = (any_nan || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);
  char4 q(0, 0, 0, 0);
  if (!any_nan && inv > 0.0f) {{
    q.x = int8_t(clamp(rint(vf.x * inv), -127.0f, 127.0f));
    q.y = int8_t(clamp(rint(vf.y * inv), -127.0f, 127.0f));
    q.z = int8_t(clamp(rint(vf.z * inv), -127.0f, 127.0f));
    q.w = int8_t(clamp(rint(vf.w * inv), -127.0f, 127.0f));
  }}
  *reinterpret_cast<device char4*>(qa + base) = q;
  const int32_t rsum = simd_sum(int32_t(q.x) + int32_t(q.y) + int32_t(q.z) + int32_t(q.w));"""
    src = f"""
  const uint32_t ng = uint32_t(K) / {gs}u;
  const uint32_t g = threadgroup_position_in_grid.x * 4u + simdgroup_index_in_threadgroup;
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t lane = thread_index_in_simdgroup;
  if (row >= uint32_t(x_shape[0]) || g >= ng) return;

  const uint64_t base = uint64_t(row) * uint64_t(K) + uint64_t(g) * {gs}u + uint64_t(lane) * {elems}u;
  {load_and_store}
  if (lane == 0u) {{
    const uint64_t soff = uint64_t(row) * uint64_t(ng) + uint64_t(g);
    sa[soff] = sc;
    ra[soff] = rsum;
  }}
"""
    return mx.fast.metal_kernel(
        name=f"mtplx_moe_prefill_quant_a8_{dt_tag}_g{gs}",
        input_names=["x"],
        output_names=["qa", "sa", "ra"],
        header="#include <metal_stdlib>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


def quantize_tokens_a8(
    tokens: mx.array, *, group_size: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Quantize unique token rows ``[n_tokens, K]`` once to per-group symmetric INT8.

    Returns ``(qa [n_tokens, K] int8, sa [n_tokens, K//gs] float32,
    ra [n_tokens, K//gs] int32)`` avoiding top-k activation replication.
    """
    gs = int(group_size)
    if gs not in _A8_GROUPS:
        raise ValueError(f"unsupported group_size={gs}; expected one of {_A8_GROUPS}")
    k = int(tokens.shape[-1])
    x2 = tokens.reshape(-1, k)
    n_tokens = int(x2.shape[0])
    ng = k // gs
    kern = _quantize_tokens_a8_kernel(x2.dtype, gs)
    qa, sa, ra = kern(
        inputs=[x2],
        template=[("K", k)],
        grid=(((ng + 3) // 4) * 128, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, k), (n_tokens, ng), (n_tokens, ng)],
        output_dtypes=[mx.int8, mx.float32, mx.int32],
    )
    return qa, sa, ra


@lru_cache(maxsize=64)
def _moe_a8_gate_up_kernel(dtype: mx.Dtype, bits: int, gs: int, rg: int = 4):
    """Double-buffered direct-A 16x32x32 NAX INT8 MoE Gate+Up+SwiGLU kernel.

    Supports affine ``bits in (4, 6, 8)`` and ``group_size in (32, 64, 128)``:
    - ``bits == 4``: unsigned nibbles ``[0..15]`` fit directly in signed ``int8``
      (``z_w = 0``), unpacked via SWAR word shifts into ``uint4`` TG stores.
    - ``bits == 6``: unsigned 6-bit codes ``[0..63]`` fit directly in signed
      ``int8`` (``z_w = 0``), unpacked LSB-first in native checkpoint K order.
    - ``bits == 8``: unsigned bytes ``[0..255]`` mapped to signed ``int8``
      ``[-128..127]`` via ``XOR 0x80``, compensated by exact ``+128 * ra`` in
      ``int32``.

    Each simdgroup owns 16 rows x 32 output columns (32 gate + 32 up) using the
    high-throughput ``matmul2d(16, 32, 32)`` INT8 NAX descriptor, reading ``qa``
    directly from device memory, double-buffering the 64x64 INT8 weight tile
    plus group scales/biases in threadgroup memory (1 barrier per 64-K step),
    and folding scales via analytic coordinates (zero ``get_multidimensional_index``).
    Uses ``rg * 32`` threads/TG (128 or 192, well below Apple7's 704 ceiling)
    and is gated strictly behind ``nax_detect.nax_available()``.
    """
    is_bf16 = dtype == mx.bfloat16
    out_t = "bfloat" if is_bf16 else "half"
    zw = 0 if bits in (4, 6) else 128
    bm_val = 16 * int(rg)
    n_sub_sc = 2 if gs == 32 else 1

    if bits == 4:
        row_bytes_expr = "size_t(KD) / 2u"
        w_unpack = """
      const uint4 p = *reinterpret_cast<const device uint4*>(w_ptr + (k0 >> 1u));
      threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst);
      auto up4 = [](uint32_t xv) -> uint32_t {
        return (xv & 0x000Fu) | ((xv & 0x00F0u) << 4u) | ((xv & 0x0F00u) << 8u) | ((xv & 0xF000u) << 12u);
      };
      wd4[0] = uint4(up4(p.x), up4(p.x >> 16u), up4(p.y), up4(p.y >> 16u));
      wd4[1] = uint4(up4(p.z), up4(p.z >> 16u), up4(p.w), up4(p.w >> 16u));"""
    elif bits == 6:
        row_bytes_expr = "(size_t(KD) * 3u) / 4u"
        w_unpack = """
      const device uint8_t* src = w_ptr + ((k0 * 3u) >> 2u);
      #pragma unroll
      for (uint32_t ti = 0u; ti < 8u; ++ti) {
        const uint8_t b0 = src[ti * 3u + 0u];
        const uint8_t b1 = src[ti * 3u + 1u];
        const uint8_t b2 = src[ti * 3u + 2u];
        dst[ti * 4u + 0u] = int8_t(b0 & 0x3Fu);
        dst[ti * 4u + 1u] = int8_t(((b0 >> 6u) & 0x03u) | ((b1 & 0x0Fu) << 2u));
        dst[ti * 4u + 2u] = int8_t(((b1 >> 4u) & 0x0Fu) | ((b2 & 0x03u) << 4u));
        dst[ti * 4u + 3u] = int8_t((b2 >> 2u) & 0x3Fu);
      }"""
    else:
        row_bytes_expr = "size_t(KD)"
        w_unpack = """
      const device uint4* wp = reinterpret_cast<const device uint4*>(w_ptr + k0);
      threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(dst);
      wd4[0] = wp[0] ^ uint4(0x80808080u);
      wd4[1] = wp[1] ^ uint4(0x80808080u);"""

    if gs == 32:
        sc_load = """
      if (w_half == 0u) {
        const uint32_t g0 = ki * 2u;
        sw_buf[buf_idx][0][w_r] = float(sc_ptr[g0]);
        bw_buf[buf_idx][0][w_r] = float(bi_ptr[g0]);
        sw_buf[buf_idx][1][w_r] = float(sc_ptr[g0 + 1u]);
        bw_buf[buf_idx][1][w_r] = float(bi_ptr[g0 + 1u]);
      }"""
    elif gs == 64:
        sc_load = """
      if (w_half == 0u) {
        sw_buf[buf_idx][0][w_r] = float(sc_ptr[ki]);
        bw_buf[buf_idx][0][w_r] = float(bi_ptr[ki]);
      }"""
    else:
        sc_load = """
      if (w_half == 0u && (ki & 1u) == 1u) {
        const uint32_t g0 = ki >> 1u;
        sw_buf[buf_idx][0][w_r] = float(sc_ptr[g0]);
        bw_buf[buf_idx][0][w_r] = float(bi_ptr[g0]);
      }"""

    def _fold(slot_idx: int, g_expr: str) -> str:
        ug = "float(ct_g[e])" if zw == 0 else "float(ct_g[e] + 128 * rv)"
        uu = "float(ct_u[e])" if zw == 0 else "float(ct_u[e] + 128 * rv)"
        return f"""
      {{
        const uint32_t g_i = {g_expr};
        const float4 swg0 = *reinterpret_cast<const threadgroup float4*>(&sw_buf[cur][{slot_idx}][lx]);
        const float4 swg1 = *reinterpret_cast<const threadgroup float4*>(&sw_buf[cur][{slot_idx}][lx + 16]);
        const float4 bwg0 = *reinterpret_cast<const threadgroup float4*>(&bw_buf[cur][{slot_idx}][lx]);
        const float4 bwg1 = *reinterpret_cast<const threadgroup float4*>(&bw_buf[cur][{slot_idx}][lx + 16]);
        const float4 swu0 = *reinterpret_cast<const threadgroup float4*>(&sw_buf[cur][{slot_idx}][32 + lx]);
        const float4 swu1 = *reinterpret_cast<const threadgroup float4*>(&sw_buf[cur][{slot_idx}][32 + lx + 16]);
        const float4 bwu0 = *reinterpret_cast<const threadgroup float4*>(&bw_buf[cur][{slot_idx}][32 + lx]);
        const float4 bwu1 = *reinterpret_cast<const threadgroup float4*>(&bw_buf[cur][{slot_idx}][32 + lx + 16]);
        const float s0 = r0_ok ? sa0[g_i] : 0.0f;
        const float s1 = r1_ok ? sa1[g_i] : 0.0f;
        const int32_t r0v = r0_ok ? ra0[g_i] : 0;
        const int32_t r1v = r1_ok ? ra1[g_i] : 0;
        const float rf0 = float(r0v);
        const float rf1 = float(r1v);
        const bool nan0 = isnan(s0);
        const bool nan1 = isnan(s1);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {{
          if (nan0) {{
            acc_g[c] = s0; acc_u[c] = s0;
            acc_g[8 + c] = s0; acc_u[8 + c] = s0;
          }} else {{
            const int32_t rv = r0v;
            {{ const int e = c;
               acc_g[e] = fma(s0, fma(swg0[c], {ug}, bwg0[c] * rf0), acc_g[e]);
               acc_u[e] = fma(s0, fma(swu0[c], {uu}, bwu0[c] * rf0), acc_u[e]); }}
            {{ const int e = 8 + c;
               acc_g[e] = fma(s0, fma(swg1[c], {ug}, bwg1[c] * rf0), acc_g[e]);
               acc_u[e] = fma(s0, fma(swu1[c], {uu}, bwu1[c] * rf0), acc_u[e]); }}
          }}
          if (nan1) {{
            acc_g[4 + c] = s1; acc_u[4 + c] = s1;
            acc_g[12 + c] = s1; acc_u[12 + c] = s1;
          }} else {{
            const int32_t rv = r1v;
            {{ const int e = 4 + c;
               acc_g[e] = fma(s1, fma(swg0[c], {ug}, bwg0[c] * rf1), acc_g[e]);
               acc_u[e] = fma(s1, fma(swu0[c], {uu}, bwu0[c] * rf1), acc_u[e]); }}
            {{ const int e = 12 + c;
               acc_g[e] = fma(s1, fma(swg1[c], {ug}, bwg1[c] * rf1), acc_g[e]);
               acc_u[e] = fma(s1, fma(swu1[c], {uu}, bwu1[c] * rf1), acc_u[e]); }}
          }}
        }}
      }}"""

    if gs == 32:
        k_body = f"""
      ld_a(k0);
      mm_set.run(ct_a, wg0, ct_g);
      mm_set.run(ct_a, wu0, ct_u);
      {_fold(0, "ki * 2u")}
      ld_a(k0 + 32u);
      mm_set.run(ct_a, wg1, ct_g);
      mm_set.run(ct_a, wu1, ct_u);
      {_fold(1, "ki * 2u + 1u")}"""
    elif gs == 64:
        k_body = f"""
      ld_a(k0);
      mm_set.run(ct_a, wg0, ct_g);
      mm_set.run(ct_a, wu0, ct_u);
      ld_a(k0 + 32u);
      mm_acc.run(ct_a, wg1, ct_g);
      mm_acc.run(ct_a, wu1, ct_u);
      {_fold(0, "ki")}"""
    else:
        k_body = f"""
      ld_a(k0);
      if ((ki & 1u) == 0u) {{
        mm_set.run(ct_a, wg0, ct_g);
        mm_set.run(ct_a, wu0, ct_u);
      }} else {{
        mm_acc.run(ct_a, wg0, ct_g);
        mm_acc.run(ct_a, wu0, ct_u);
      }}
      ld_a(k0 + 32u);
      mm_acc.run(ct_a, wg1, ct_g);
      mm_acc.run(ct_a, wu1, ct_u);
      if ((ki & 1u) == 1u) {{
        {_fold(0, "ki >> 1u")}
      }}"""

    src = f"""
  constexpr uint32_t BM = {bm_val}u;
  constexpr uint32_t NG = uint32_t(KD) / {gs}u;
  constexpr size_t ROW_BYTES = {row_bytes_expr};
  constexpr uint32_t K_IT = uint32_t(KD) / 64u;

  const int ct = int(threadgroup_position_in_grid.x);
  const int tile = int(threadgroup_position_in_grid.y);
  if (tile >= int(tile_start[ED])) return;

  int lo = 0;
  int hi = ED - 1;
  while (lo < hi) {{
    const int mid = (lo + hi + 1) >> 1;
    if (int(tile_start[mid]) <= tile) {{
      lo = mid;
    }} else {{
      hi = mid - 1;
    }}
  }}
  const int expert = lo;
  const int row0 = int(row_start[expert]) + (tile - int(tile_start[expert])) * int(BM);
  const int tile_rows = min(int(BM), int(row_start[expert + 1]) - row0);
  if (tile_rows <= 0) return;

  const uint32_t sg = simdgroup_index_in_threadgroup;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t lid = sg * 32u + lane;

  alignas(16) threadgroup int8_t w_buf[2][64 * 64];
  alignas(16) threadgroup float sw_buf[2][{n_sub_sc}][64];
  alignas(16) threadgroup float bw_buf[2][{n_sub_sc}][64];

  const bool loads = lid < 128u;
  const uint32_t w_r = (loads ? lid : 0u) >> 1u;
  const uint32_t w_half = (loads ? lid : 0u) & 1u;
  const uint32_t is_up = w_r >> 5u;
  const size_t w_col = size_t(ct) * 32u + size_t(w_r & 31u);
  const size_t w_row_idx = (is_up != 0u)
      ? (size_t(expert) * size_t(UD) + size_t(UOFF) + w_col)
      : (size_t(expert) * size_t(ND) + w_col);
  const device uint8_t* w_ptr = ((is_up != 0u)
      ? reinterpret_cast<const device uint8_t*>(wu)
      : reinterpret_cast<const device uint8_t*>(w))
      + w_row_idx * ROW_BYTES + size_t(w_half) * size_t({bits * 4}u);
  const device {out_t}* sc_ptr = ((is_up != 0u) ? scales_u : scales) + w_row_idx * size_t(NG);
  const device {out_t}* bi_ptr = ((is_up != 0u) ? biases_u : biases) + w_row_idx * size_t(NG);

  const auto load_w = [&](uint32_t ki, uint32_t buf_idx) {{
    if (!loads) return;
    const uint32_t k0 = ki * 64u;
    threadgroup int8_t* dst = &w_buf[buf_idx][w_r * 64u + w_half * 32u];
    {w_unpack}
    {sc_load}
  }};

  load_w(0u, 0u);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int ly = int(((lane >> 1u) & 3u) | ((lane >> 2u) & 4u));
  const int lx = int(((lane & 1u) | ((lane >> 2u) & 2u)) * 4u);
  const int sg_r0 = int(sg * 16u);
  const bool sg_live = sg_r0 < tile_rows;
  const bool r0_ok = (sg_r0 + ly) < tile_rows;
  const bool r1_ok = (sg_r0 + ly + 8) < tile_rows;
  const uint32_t tok0 = r0_ok ? row_map[row0 + sg_r0 + ly] : 0u;
  const uint32_t tok1 = r1_ok ? row_map[row0 + sg_r0 + ly + 8] : 0u;
  const device int8_t* qa0 = qa + uint64_t(tok0) * uint64_t(KD) + uint64_t(lx);
  const device int8_t* qa1 = qa + uint64_t(tok1) * uint64_t(KD) + uint64_t(lx);
  const device float* sa0 = sa + uint64_t(tok0) * uint64_t(NG);
  const device float* sa1 = sa + uint64_t(tok1) * uint64_t(NG);
  const device int32_t* ra0 = ra + uint64_t(tok0) * uint64_t(NG);
  const device int32_t* ra1 = ra + uint64_t(tok1) * uint64_t(NG);

  constexpr auto d_set = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
  constexpr auto d_acc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<d_set, execution_simdgroup> mm_set;
  mpp::tensor_ops::matmul2d<d_acc, execution_simdgroup> mm_acc;

  auto ct_a = mm_set.get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto tW_d = tensor<threadgroup int8_t, extents<int, 32, 32>, tensor_inline>(
      &w_buf[0][0], extents<int, 32, 32>());
  auto ct_g = mm_set.get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>, decltype(tW_d), int32_t>();
  auto ct_u = ct_g;

  const auto ld_a = [&](uint32_t k_off) {{
    const char4 v0l = r0_ok ? as_type<char4>(*reinterpret_cast<const device uint32_t*>(qa0 + k_off)) : char4(0);
    const char4 v1l = r1_ok ? as_type<char4>(*reinterpret_cast<const device uint32_t*>(qa1 + k_off)) : char4(0);
    const char4 v0h = r0_ok ? as_type<char4>(*reinterpret_cast<const device uint32_t*>(qa0 + k_off + 16u)) : char4(0);
    const char4 v1h = r1_ok ? as_type<char4>(*reinterpret_cast<const device uint32_t*>(qa1 + k_off + 16u)) : char4(0);
    ct_a[0] = v0l.x; ct_a[1] = v0l.y; ct_a[2] = v0l.z; ct_a[3] = v0l.w;
    ct_a[4] = v1l.x; ct_a[5] = v1l.y; ct_a[6] = v1l.z; ct_a[7] = v1l.w;
    ct_a[8] = v0h.x; ct_a[9] = v0h.y; ct_a[10] = v0h.z; ct_a[11] = v0h.w;
    ct_a[12] = v1h.x; ct_a[13] = v1h.y; ct_a[14] = v1h.z; ct_a[15] = v1h.w;
  }};

  float acc_g[16];
  float acc_u[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) {{
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
  }}

  for (uint32_t ki = 0u; ki < K_IT; ++ki) {{
    const uint32_t cur = ki & 1u;
    const uint32_t k0 = ki * 64u;
    if (ki + 1u < K_IT) {{
      load_w(ki + 1u, cur ^ 1u);
    }}
    if (sg_live) {{
      auto tWg = tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline>(
          &w_buf[cur][0], extents<int, 64, 32>());
      auto tWu = tensor<threadgroup int8_t, extents<int, 64, 32>, tensor_inline>(
          &w_buf[cur][32 * 64], extents<int, 64, 32>());
      auto wg0 = tWg.slice<32, 32>(0, 0);
      auto wu0 = tWu.slice<32, 32>(0, 0);
      auto wg1 = tWg.slice<32, 32>(32, 0);
      auto wu1 = tWu.slice<32, 32>(32, 0);
      {k_body}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }}

  if (r0_ok) {{
    device {out_t}* op = y + size_t(row0 + sg_r0 + ly) * size_t(OUTC) + size_t(ct) * 32u + size_t(lx);
    float4 v0, v1;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {{
      const float g0 = acc_g[c], u0 = acc_u[c];
      const float g1 = acc_g[8 + c], u1 = acc_u[8 + c];
      v0[c] = (g0 / (1.0f + metal::exp(-g0))) * u0;
      v1[c] = (g1 / (1.0f + metal::exp(-g1))) * u1;
    }}
    *reinterpret_cast<device vec<{out_t}, 4>*>(op) = vec<{out_t}, 4>(v0);
    *reinterpret_cast<device vec<{out_t}, 4>*>(op + 16) = vec<{out_t}, 4>(v1);
  }}
  if (r1_ok) {{
    device {out_t}* op = y + size_t(row0 + sg_r0 + ly + 8) * size_t(OUTC) + size_t(ct) * 32u + size_t(lx);
    float4 v0, v1;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {{
      const float g0 = acc_g[4 + c], u0 = acc_u[4 + c];
      const float g1 = acc_g[12 + c], u1 = acc_u[12 + c];
      v0[c] = (g0 / (1.0f + metal::exp(-g0))) * u0;
      v1[c] = (g1 / (1.0f + metal::exp(-g1))) * u1;
    }}
    *reinterpret_cast<device vec<{out_t}, 4>*>(op) = vec<{out_t}, 4>(v0);
    *reinterpret_cast<device vec<{out_t}, 4>*>(op + 16) = vec<{out_t}, 4>(v1);
  }}
"""
    dt_tag = "bf16" if is_bf16 else "fp16"
    return mx.fast.metal_kernel(
        name=f"mtplx_prefill_moe_a8_gu_{dt_tag}_b{bits}_g{gs}_r{int(rg)}",
        input_names=[
            "qa", "sa", "ra",
            "w", "scales", "biases",
            "wu", "scales_u", "biases_u",
            "tile_start", "row_start", "row_map",
        ],
        output_names=["y"],
        header="#include <metal_stdlib>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal;\n",
        source=src,
        ensure_row_contiguous=True,
    )


def gate_up_a8_applies(
    tokens: Any,
    row_map: Any,
    w: Any,
    scales: Any,
    biases: Any,
    idx: Any,
    *,
    group_size: int,
    bits: int,
    mode: str = "affine",
    up: tuple[Any, Any, Any] | None = None,
    min_rows_override: int | None = None,
) -> bool:
    """Metadata-only check for S-Mode Q4/Q6/Q8 MoE A8 Gate+Up prefill."""
    if not nax_detect.nax_available():
        return False
    if not mx.metal.is_available():
        return False
    try:
        if mx.default_device() != mx.gpu:
            return False
    except Exception:
        return False
    b = int(bits)
    gs = int(group_size)
    if str(mode or "affine").lower() != "affine" or b not in _A8_BITS or gs not in _A8_GROUPS:
        return False
    if tokens.dtype not in _DTYPES or tokens.ndim != 3 or int(tokens.shape[1]) != 1:
        return False
    if biases is None or scales.dtype != tokens.dtype or biases.dtype != tokens.dtype:
        return False
    if idx is None or idx.ndim != 1 or idx.dtype != mx.uint32:
        return False
    if row_map is None or row_map.ndim != 1 or row_map.dtype != mx.uint32:
        return False
    if w.ndim != 3 or w.dtype != mx.uint32:
        return False
    rows = int(idx.shape[0])
    experts = int(w.shape[0])
    if min_rows_override is not None:
        floor = int(min_rows_override)
    elif (os.environ.get(ENV_SMODE_MOE_A8_MIN_ROWS) or "").strip():
        floor = moe_a8_min_rows()
    else:
        floor = max(moe_a8_min_rows(), _A8_MIN_ROUTES_PER_EXPERT * experts)
    if rows < floor or int(row_map.shape[0]) != rows:
        return False
    n = int(w.shape[1])
    k_bits = int(w.shape[2]) * 32
    if k_bits % b != 0:
        return False
    k = k_bits // b
    k_align = max(_A8_BK, gs)
    if k < k_align or (k % k_align) != 0 or int(tokens.shape[-1]) != k:
        return False
    if up is None:
        if n % _A8_BN != 0:
            return False
    else:
        wu, su, bu = up
        if n % (_A8_BN // 2) != 0:
            return False
        if tuple(int(d) for d in wu.shape) != tuple(int(d) for d in w.shape) or wu.dtype != w.dtype:
            return False
        if tuple(int(d) for d in su.shape) != tuple(int(d) for d in scales.shape) or su.dtype != scales.dtype:
            return False
        if bu is None or tuple(int(d) for d in bu.shape) != tuple(int(d) for d in biases.shape) or bu.dtype != biases.dtype:
            return False
    return True


def gate_up_a8(
    tokens: mx.array,
    row_map: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array | None,
    idx: mx.array,
    *,
    group_size: int,
    bits: int,
    mode: str = "affine",
    up: tuple[mx.array, mx.array, mx.array] | None = None,
    min_rows_override: int | None = None,
) -> mx.array | None:
    """Execute S-Mode Q4/Q6/Q8 MoE A8 Gate+Up+SwiGLU prefill, or ``None`` if ineligible."""
    if not gate_up_a8_applies(
        tokens,
        row_map,
        w,
        scales,
        biases,
        idx,
        group_size=group_size,
        bits=bits,
        mode=mode,
        up=up,
        min_rows_override=min_rows_override,
    ):
        return None
    assert biases is not None
    b = int(bits)
    gs = int(group_size)
    rows = int(idx.shape[0])
    experts = int(w.shape[0])
    n = int(w.shape[1])
    k = (int(w.shape[2]) * 32) // b
    if up is None:
        wu, su, bu, up_rows, up_offset, out_cols = w, scales, biases, n, n // 2, n // 2
    else:
        wu, su, bu = up
        up_rows, up_offset, out_cols = int(wu.shape[1]), 0, n
    qa, sa, ra = quantize_tokens_a8(tokens, group_size=gs)
    rg = 6 if (experts > 0 and rows >= 48 * experts) else 4
    bm = 16 * rg
    threads = 32 * rg
    tile_start, row_start = _schedule(idx, experts, bm)
    tiles = (rows + bm - 1) // bm + experts
    cols = out_cols // (_A8_BN // 2)
    # Default-ON one-expert view binding inside S-Mode A8 prefill (when validation off)
    # avoids MLX splitting command buffers at the 50 MB buffer-accountant cap.
    use_view = one_expert_view_enabled(default=True)
    w_bind, _keep_w = one_expert_view_if_aliased(w, force=use_view)
    wu_bind, _keep_wu = (
        (w_bind, _keep_w)
        if wu is w
        else one_expert_view_if_aliased(wu, force=use_view)
    )
    kern = _moe_a8_gate_up_kernel(tokens.dtype, b, gs, rg=rg)
    (y,) = kern(
        inputs=[qa, sa, ra, w_bind, scales, biases, wu_bind, su, bu, tile_start, row_start, row_map],
        template=[
            ("KD", k),
            ("ND", n),
            ("UD", up_rows),
            ("UOFF", up_offset),
            ("OUTC", out_cols),
            ("ED", experts),
        ],
        grid=(cols * threads, tiles, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, out_cols)],
        output_dtypes=[tokens.dtype],
    )
    _STATS["gate_up_a8_calls"] += 1
    return y.reshape(rows, 1, out_cols)


def _unpack_affine_u32_np(w_u32: np.ndarray, *, bits: int, k: int) -> np.ndarray:
    """Unpack LSB-first MLX affine ``uint32`` codes (4, 6, or 8 bits) to unsigned ``int32``."""
    raw_bytes = np.ascontiguousarray(w_u32, dtype=np.uint32).view(np.uint8)
    lead = w_u32.shape[:-1]
    flat = raw_bytes.reshape(-1, raw_bytes.shape[-1])
    if bits == 4:
        lo = (flat & 0x0F).astype(np.int32)
        hi = ((flat >> 4) & 0x0F).astype(np.int32)
        out = np.empty((flat.shape[0], k), dtype=np.int32)
        out[:, 0::2] = lo
        out[:, 1::2] = hi
        return out.reshape(*lead, k)
    if bits == 6:
        triples = flat.reshape(flat.shape[0], k // 4, 3).astype(np.int32)
        b0, b1, b2 = triples[..., 0], triples[..., 1], triples[..., 2]
        out = np.empty((flat.shape[0], k // 4, 4), dtype=np.int32)
        out[..., 0] = b0 & 0x3F
        out[..., 1] = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
        out[..., 2] = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
        out[..., 3] = (b2 >> 2) & 0x3F
        return out.reshape(*lead, k)
    if bits == 8:
        return flat.astype(np.int32).reshape(*lead, k)
    raise ValueError(f"unsupported bits={bits}")


def moe_a8_reference_np(
    tokens_f32: np.ndarray,
    row_map: np.ndarray,
    w_u32: np.ndarray,
    scales_f32: np.ndarray,
    biases_f32: np.ndarray,
    idx: np.ndarray,
    *,
    group_size: int,
    bits: int,
    up: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Pure-CPU NumPy oracle matching ``_moe_a8_gate_up_kernel`` integer arithmetic.

    Verifies Q4 (``-8`` + ``8*ra``), Q6 (direct unsigned ``[0..63]``), and Q8
    (``XOR 0x80`` + ``128*ra``) recentering identities plus FP32 SwiGLU.
    """
    b = int(bits)
    gs = int(group_size)
    x2 = np.asarray(tokens_f32, dtype=np.float32)
    if x2.ndim == 3:
        x2 = x2[:, 0, :]
    n_tok, k = x2.shape
    ng = k // gs
    xg = x2.reshape(n_tok, ng, gs)
    has_nan = np.isnan(xg).any(axis=-1)
    safe = np.where(np.isnan(xg), 0.0, np.abs(xg))
    gmax = safe.max(axis=-1)
    sa = np.where(has_nan, np.nan, np.where(gmax > 0.0, gmax / 127.0, 0.0)).astype(np.float32)
    inv = np.where(has_nan | (gmax <= 0.0), 0.0, 127.0 / np.where(gmax > 0.0, gmax, 1.0))
    qa = np.where(
        has_nan[..., None],
        0,
        np.clip(np.rint(xg * inv[..., None]), -127.0, 127.0),
    ).astype(np.int8)
    ra = qa.astype(np.int32).sum(axis=-1)  # [n_tok, ng]

    wu_all = _unpack_affine_u32_np(w_u32, bits=b, k=k)
    if up is None:
        half_n = wu_all.shape[1] // 2
        wg_u, wu_u = wu_all[:, :half_n, :], wu_all[:, half_n:, :]
        sg, su = scales_f32[:, :half_n, :], scales_f32[:, half_n:, :]
        bg, bu = biases_f32[:, :half_n, :], biases_f32[:, half_n:, :]
    else:
        wg_u = wu_all
        wu_u = _unpack_affine_u32_np(up[0], bits=b, k=k)
        sg, bg = scales_f32, biases_f32
        su, bu = up[1], up[2]

    def _to_signed(u: np.ndarray) -> tuple[np.ndarray, int]:
        if b == 4:
            return (u - 8).astype(np.int8), 8
        if b == 6:
            return u.astype(np.int8), 0
        # Exact XOR 0x80 bijective map [0..255] -> [-128..127].
        return (u.astype(np.uint8) ^ np.uint8(0x80)).view(np.int8), 128

    wg_s, zw = _to_signed(wg_u)
    wu_s, _ = _to_signed(wu_u)

    rows = int(idx.shape[0])
    out_c = wg_s.shape[1]
    out = np.zeros((rows, out_c), dtype=np.float32)
    for r in range(rows):
        t = int(row_map[r])
        e = int(idx[r])
        acc_g = np.zeros((out_c,), dtype=np.float32)
        acc_u = np.zeros((out_c,), dtype=np.float32)
        for g in range(ng):
            sav = float(sa[t, g])
            if np.isnan(sav):
                acc_g[:] = np.nan
                acc_u[:] = np.nan
                continue
            rav = int(ra[t, g])
            q_vec = qa[t, g].astype(np.int32)
            dg = wg_s[e, :, g * gs : (g + 1) * gs].astype(np.int32) @ q_vec + zw * rav
            du = wu_s[e, :, g * gs : (g + 1) * gs].astype(np.int32) @ q_vec + zw * rav
            acc_g += sav * (sg[e, :, g] * dg.astype(np.float32) + bg[e, :, g] * float(rav))
            acc_u += sav * (su[e, :, g] * du.astype(np.float32) + bu[e, :, g] * float(rav))
        neg = acc_g < 0.0
        pos_g = np.where(neg, 0.0, acc_g)
        neg_g = np.where(neg, acc_g, 0.0)
        exp_neg = np.exp(neg_g)
        silu_g = np.where(
            neg,
            neg_g * (exp_neg / (1.0 + exp_neg)),
            pos_g / (1.0 + np.exp(-pos_g)),
        )
        silu_g = np.where(np.isnan(acc_g), np.nan, silu_g)
        out[r] = silu_g * acc_u
    return out.reshape(rows, 1, out_c)


def switch_down(down_proj, h, idx, *, verify_schedule=None):
    """The model's call site for the down product: ``down_proj`` is the block's
    quantized switch linear (affine or ``lut4_lm``)."""

    entry = _PREROTATED_H.get()
    if entry is not None:
        _PREROTATED_H.set(None)
    cached_sched = _VERIFY_SCHEDULE.get()
    if cached_sched is not None:
        _VERIFY_SCHEDULE.set(None)
    dp_mode = str(getattr(down_proj, "mode", "affine"))
    if dp_mode == "lut4_lm":
        if "bias" in down_proj:
            return None
        if getattr(down_proj, "biases", None) is not None:
            raise ValueError("lut4_lm down_proj must have biases=None")
        dp_signs = getattr(down_proj, "hadamard_in_signs", None)
        dp_hb = int(getattr(down_proj, "hadamard_block", 32) or 0)
        dp_sm = str(getattr(down_proj, "sign_mode", "pre"))
        already_rotated = (
            entry is not None
            and entry[0] is h
            and entry[1] is down_proj
            and entry[2] is dp_signs
            and entry[3] == dp_hb
            and entry[4] == dp_sm
        )
        active_sched = verify_schedule
        if (
            active_sched is None
            and isinstance(cached_sched, DirectTileSchedule)
            and cached_sched.idx is idx
            and cached_sched.rows == int(idx.shape[0])
            and cached_sched.col_dn == int(down_proj.lut4_weight.shape[1]) // BN
        ):
            active_sched = cached_sched
            _STATS["direct_schedule_reuses"] += 1
        out = down(
            h,
            down_proj.lut4_weight,
            down_proj.scales,
            None,
            idx,
            group_size=down_proj.group_size,
            bits=down_proj.bits,
            mode="lut4_lm",
            signs=None if already_rotated else dp_signs,
            hadamard_block=0 if already_rotated else dp_hb,
            sign_mode=dp_sm,
            verify_schedule=active_sched,
        )
        if already_rotated and out is not None:
            _STATS["fused_out_h32_calls"] += 1
        return out
    if not down_enabled() or not _prefill_forward():
        return None
    if "scales" not in down_proj or "bias" in down_proj or down_proj.get("biases") is None:
        return None

    def shipped():
        from mtplx import moe_sorted_gather

        return moe_sorted_gather.switch_linear(down_proj, h, idx, sorted_indices=True)

    return down(
        h, down_proj.weight, down_proj.scales, down_proj.biases, idx,
        group_size=down_proj.group_size, bits=down_proj.bits,
        mode=dp_mode, shipped=shipped,
    )
