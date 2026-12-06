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
    "ENV_ONE_EXPERT_VIEW",
    "ENV_SMODE_MOE_A8",
    "ENV_SMODE_MOE_A8_MIN_ROWS",
    "down",
    "down_enabled",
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
    "quantize_tokens_a8",
    "smode_moe_a8_enabled",
    "smode_moe_a8_prefill_active",
    "smode_moe_a8_prefill_scope",
    "stats",
    "switch_down",
    "switch_gate_up",
]

ENV_DOWN = "MTPLX_QWEN4_PREFILL_MOE_DOWN_TILES"
ENV_GATE_UP = "MTPLX_QWEN4_PREFILL_MOE_GATEUP_TILES"
ENV_PLAN = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN"
#: A diagnostic of its own (mtplx.kernels.prefill_moe_route_stats), read here
#: because this is the one place the model hands over the sorted routing.
ENV_ROUTE_STATS = "MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS"
#: Opt-in S-Mode dynamic per-group INT8 activation MoE Gate+Up prefill (Q4/Q6/Q8).
ENV_SMODE_MOE_A8 = "MTPLX_SMODE_MOE_A8_PREFILL"
ENV_SMODE_MOE_A8_MIN_ROWS = "MTPLX_SMODE_MOE_A8_MIN_ROWS"
#: Optional one-expert ``w[:1]`` view binding to avoid MLX's 50 MB CB split cap.
ENV_ONE_EXPERT_VIEW = "MTPLX_MOE_ONE_EXPERT_VIEW_BIND"
_ONE_EXPERT_VIEW_MIN_BYTES = 50 * 1024 * 1024
_A8_BITS = (4, 6, 8)
_A8_GROUPS = (32, 64, 128)
_A8_BM = 32
_A8_BN = 64
_A8_BK = 64
_A8_THREADS = 128  # 4 simdgroups <= 704 M1 ceiling
_A8_DEFAULT_MIN_ROWS = 1024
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
_DTYPES = (mx.bfloat16, mx.float16)
_STATS: dict[str, int] = {
    "down_calls": 0,
    "gate_up_calls": 0,
    "gate_up_a8_calls": 0,
    "one_expert_views_bound": 0,
    "fallbacks": 0,
    "checks": 0,
    "check_failures": 0,
}
_CHECKED: dict[tuple, bool] = {}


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


def down_enabled() -> bool:
    return _truthy(ENV_DOWN)


def gate_up_enabled() -> bool:
    return _truthy(ENV_GATE_UP)


def min_rows() -> int:
    """The fewest routed rows a call needs (the shipped gate/up kernel's own floor)."""

    from mtplx.kernels import moe_sorted_gather_nax

    return moe_sorted_gather_nax.min_rows()


def _forced_plan() -> Plan | None:
    raw = (os.environ.get(ENV_PLAN) or "").strip().lower()
    if not raw:
        return None
    fields = {"tm": 2, "tn": 2, "rg": None, "db": 1, "tx": 0}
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
    forced = Plan(int(fields["tm"]), int(fields["tn"]), int(fields["rg"]), bool(fields["db"]), int(fields["tx"]))
    return forced if forced.valid() else None


def plan(rows: int, experts: int, *, paired: bool) -> Plan:
    """The tiling for a call of ``rows`` routed rows over ``experts`` experts.

    Tile height follows mean rows per expert: a taller tile shares one
    dequantized weight tile between more rows, and leaves row groups waiting
    when an expert holds few.  The host cannot see the real spread without
    waiting for the router, so the mean decides.
    """

    forced = _forced_plan()
    if forced is not None:
        return forced
    per_expert = rows // max(1, experts)
    if per_expert < 48:
        return Plan(2, 2, 2, True, 32)
    if paired:
        return Plan(2, 2, 3, True, 0)
    # The down product is ten K blocks deep and 2,560 columns wide: a simdgroup
    # that holds 64 columns loads each row fragment once for two products.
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

    threadgroup T w_tile[(DB ? 2 : 1) * TILE];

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

    const ushort sg = ushort(simdgroup_index_in_threadgroup);
    const ushort lane = ushort(thread_index_in_simdgroup);
    const short rg = short(sg / WN);  // this simdgroup's rows of the tile
    const short cg = short(sg % WN);  // and its share of the 64 weight rows
    const short rows = short(clamp(tile_rows - int(rg) * SMR, 0, SMR));
    const short frags = short((rows + 15) / 16);

    // What this thread dequantizes in every K block (MLX's dequantize, one
    // scale and bias per chunk, written where MLX's loader writes it).
    const int slot = int(sg) * 32 + int(lane);
    const bool loads = slot < LT;
    const device uint8_t* ld_src[NCH];
    const device T* ld_scale[NCH];
    const device T* ld_bias[NCH];
    int ld_value[NCH];
    int ld_dst[NCH];
    for (short c = 0; c < NCH; c++) {
        const int f = (loads ? slot : 0) * PER + int(c) * CH;
        const int r = f / BKB;
        const int b = f % BKB;
        const device uint8_t* w_src = (const device uint8_t*)w;
        const device T* s_src = scales;
        const device T* b_src = biases;
        size_t w_row = size_t(expert) * ND + size_t(ct) * BN + size_t(r);
        if (PAIR) {
            const size_t col = size_t(ct) * (BN / 2) + size_t(r % (BN / 2));
            if (r >= BN / 2) {
                w_src = (const device uint8_t*)wu;
                s_src = scales_u;
                b_src = biases_u;
                w_row = size_t(expert) * UD + size_t(UOFF) + col;
            } else {
                w_row = size_t(expert) * ND + col;
            }
        }
        ld_src[c] = w_src + w_row * ROW_BYTES + b;
        ld_scale[c] = s_src + w_row * ROW_GROUPS;
        ld_bias[c] = b_src + w_row * ROW_GROUPS;
        ld_value[c] = b * PACK / PACK_BYTES;
        ld_dst[c] = r * BK_PAD + ld_value[c];
    }
    const auto load_block = [&](const int k, threadgroup T* dst) {
        for (short c = 0; c < NCH; c++) {
            const int group = (k * BK + ld_value[c]) / GS;
            dequantize<T, CH_VALUES, BITS>(
                ld_src[c] + size_t(k) * BKB,
                ld_scale[c][group],
                ld_bias[c][group],
                dst + ld_dst[c]);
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
                                    STEEL_PRAGMA_UNROLL
                                    for (short c = 0; c < 4; c++) {
                                        if constexpr (decltype(full)::value) {
                                            frag[r * 4 + c] = src[c];
                                        } else {
                                            frag[r * 4 + c] = lane_live[i][r] ? src[c] : T(0);
                                        }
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

    if (rows > 0) {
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
                        for (short c = 0; c < 4; c++) {
                            const short e = r * 4 + c;
                            const T gate = static_cast<T>(acc.frag_at(i, n)[e]);
                            const T up = static_cast<T>(acc.frag_at(i, n + 1)[e]);
                            const T act = Multiply()(gate, Sigmoid()(gate));
                            out[size_t(row) * OUTC + (n / 2) * 16 + coord.x + c] = Multiply()(act, up);
                        }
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

    threadgroup T x_tile[BM * BK_PAD];
    threadgroup T w_tile[BN * BK_PAD];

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
    // scale and bias per chunk; a chunk lies in one row and one group).
    const bool loads = slot < LT;
    const device uint8_t* ld_src[NCH];
    const device T* ld_scale[NCH];
    const device T* ld_bias[NCH];
    int ld_value[NCH];
    int ld_dst[NCH];
    for (short c = 0; c < NCH; c++) {
        const int f = (loads ? slot : 0) * PER + int(c) * CH;
        const int r = f / BKB;
        const int b = f % BKB;
        size_t w_row = size_t(expert) * ND + size_t(ct) * BN + size_t(r);
        if constexpr (PAIR) {
            const size_t col = size_t(ct) * (BN / 2) + size_t(r % (BN / 2));
            w_row = size_t(expert) * ND + (r >= BN / 2 ? size_t(ND / 2) : size_t(0)) + col;
        }
        ld_src[c] = (const device uint8_t*)w + w_row * ROW_BYTES + b;
        ld_scale[c] = scales + w_row * ROW_GROUPS;
        ld_bias[c] = biases + w_row * ROW_GROUPS;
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
                dequantize<T, CH_VALUES, BITS>(
                    ld_src[c] + size_t(k) * BKB, ld_scale[c][group], ld_bias[c][group], w_tile + ld_dst[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Ascending 8-wide K fragments into float32: the order of MLX's own
        // products on this path.  A row group with no rows of the tile waits.
        if (rows > 0) {
            mma_op.mma(x_tile + rg * SM * BK_PAD, w_tile);
        }
    }

    if (rows > 0) {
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
    return "\n".join([*out, sigmoid, multiply]) + "\nusing namespace mlx::steel;\n"


@lru_cache(maxsize=1)
def _simd_kernel():
    headers = _simd_headers()
    if headers is None:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_moe_tiles_simd",
        input_names=["x", "w", "scales", "biases", "tile_start", "row_start", "row_map"],
        output_names=["y"],
        source=_SIMD_SOURCE,
        header=headers,
        ensure_row_contiguous=True,
    )


def _simd_row_groups(rows: int, experts: int) -> int:
    """Row groups of 32 rows a tile holds on the simdgroup-matrix path."""

    forced = _forced_plan()
    if forced is not None:
        return max(1, min(8, forced.rg))
    per_expert = rows // max(1, experts)
    if per_expert < 48:
        return 2
    return 3 if per_expert < 112 else 4


def _launch_simd(
    x, row_map, w, scales, biases, idx, *, group_size, bits, rg: int, wn: int = _SIMD_WN, paired: bool = False
):
    """One product on the simdgroup-matrix kernel: ``gather_qmm`` of the
    expert-sorted rows, ``[rows, 1, N]``; ``paired``: ``w`` is a fused
    ``[gate | up]`` weight and the result is ``silu(gate) * up``,
    ``[rows, 1, N / 2]``.  ``wn``: simdgroups across a threadgroup's staged
    weight rows (2 or 4: 64 or 128 of them)."""

    rows = int(idx.shape[0])
    experts = int(w.shape[0])
    n = int(w.shape[1])
    k = int(w.shape[2]) * 32 // int(bits)
    bm = 32 * rg
    if n % (32 * wn):
        wn = _SIMD_WN
    threads = 32 * rg * wn
    loading = 32
    while loading * 2 <= min(threads, 256):
        loading *= 2
    tile_start, row_start = _schedule(idx, experts, bm)
    tiles = (rows + bm - 1) // bm + experts  # every expert adds at most one partial tile
    mapped = row_map is not None
    out_cols = n // 2 if paired else n
    (y,) = _simd_kernel()(
        inputs=[x.reshape(-1, k), w, scales, biases, tile_start, row_start, row_map if mapped else _no_map()],
        template=[
            ("T", x.dtype),
            ("GS", int(group_size)),
            ("BITS", int(bits)),
            ("KD", k),
            ("ND", n),
            ("OUTC", out_cols),
            ("ED", experts),
            ("MAPPED", bool(mapped)),
            ("PAIR", bool(paired)),
            ("RG", int(rg)),
            ("WN", int(wn)),
            ("LT", loading),
        ],
        grid=((n // (32 * wn)) * threads, tiles, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(rows, out_cols)],
        output_dtypes=[x.dtype],
    )
    return y.reshape(rows, 1, out_cols)


@lru_cache(maxsize=1)
def _kernel():
    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    if headers is None:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_moe_tiles",
        input_names=[
            "x", "w", "scales", "biases", "wu", "scales_u", "biases_u",
            "tile_start", "row_start", "row_map",
        ],
        output_names=["y"],
        source=_SOURCE,
        header=headers,
        ensure_row_contiguous=True,
    )


def _path() -> str | None:
    """Which kernel serves on this GPU: the tensor-unit one, the
    simdgroup-matrix one, or none (MLX's kernel headers are not installed)."""

    if nax_detect.nax_available():
        return "tensor_units" if _kernel() is not None else None
    return "simd" if _simd_kernel() is not None else None


def _enabled_here() -> bool:
    return _path() is not None


def _applies(x, w, scales, biases, idx, *, group_size, bits, mode, rows_of_x) -> bool:
    """Shape, dtype and device checks (metadata only)."""

    if mode != "affine" or bits not in _BITS or group_size not in _GROUPS:
        return False
    if x.dtype not in _DTYPES or x.ndim != 3 or x.shape[1] != 1:
        return False
    if biases is None or scales.dtype != x.dtype or biases.dtype != x.dtype:
        return False
    if idx is None or idx.ndim != 1 or idx.dtype != mx.uint32:
        return False
    rows = int(idx.shape[0])
    if rows < min_rows() or (rows_of_x is not None and int(x.shape[0]) != rows_of_x):
        return False
    if w.ndim != 3 or w.dtype != mx.uint32:
        return False
    n = int(w.shape[1])
    k = int(w.shape[2]) * 32 // int(bits)
    if n % BN or k % BK or int(x.shape[-1]) != k or k % group_size:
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


def _no_map() -> mx.array:
    global _NO_MAP
    if _NO_MAP is None:
        # The kernel's row_map argument must be bound; the direct-row form never reads it.
        _NO_MAP = mx.zeros((16,), dtype=mx.uint32)
    return _NO_MAP


def _launch(x, row_map, w, scales, biases, idx, *, group_size, bits, paired, tiling: Plan, up=None):
    """One product.  ``paired``: ``w`` is a fused [gate | up] weight (``up`` None)
    or the gate weight with ``up`` the up projection's (weight, scales, biases)."""

    rows = int(idx.shape[0])
    experts = int(w.shape[0])
    n = int(w.shape[1])
    k = int(w.shape[2]) * 32 // int(bits)
    if not paired:
        wu, su, bu, up_rows, up_offset, out_cols = w, scales, biases, n, 0, n
    elif up is None:
        wu, su, bu, up_rows, up_offset, out_cols = w, scales, biases, n, n // 2, n // 2
    else:
        wu, su, bu = up
        up_rows, up_offset, out_cols = int(wu.shape[1]), 0, n
    bm = tiling.tile_rows
    threads = tiling.threads
    tile_start, row_start = _schedule(idx, experts, bm)
    tiles = (rows + bm - 1) // bm + experts  # every expert adds at most one partial tile
    cols = out_cols // (BN // 2 if paired else BN)
    if tiling.tx > 0:
        grid = (tiling.tx * threads, ((tiles + tiling.tx - 1) // tiling.tx) * cols, 1)
    else:
        grid = (cols * threads, tiles, 1)
    mapped = row_map is not None
    w_bind, _keep_w = one_expert_view_if_aliased(w)
    wu_bind, _keep_wu = (w_bind, _keep_w) if wu is w else one_expert_view_if_aliased(wu)
    (y,) = _kernel()(
        inputs=[
            x.reshape(-1, k), w_bind, scales, biases, wu_bind, su, bu, tile_start, row_start,
            row_map if mapped else _no_map(),
        ],
        template=[
            ("T", x.dtype),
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


def gate_up(tokens, row_map, w, scales, biases, idx, *, group_size, bits, mode="affine", shipped=None):
    """``silu(gate) * up`` of the fused ``[gate | up]`` sorted gather over
    ``tokens[row_map]``, as ``[rows, 1, N / 2]``; None when the shipped path
    must run (switch unset, another shape or GPU, a failed first-use check).

    ``shipped`` is the caller's own chain, a function of no arguments, used
    once per instantiation and regime as the reference of the bit check
    (default: ``moe_sorted_gather.swiglu_rows``).
    """

    if not gate_up_enabled():
        return None
    if row_map is None or row_map.ndim != 1 or row_map.dtype != mx.uint32:
        return None
    if idx is None or int(row_map.shape[0]) != int(idx.shape[0]):
        return None
    if not _applies(tokens, w, scales, biases, idx, group_size=group_size, bits=bits, mode=mode, rows_of_x=None):
        return None
    rows, experts = int(idx.shape[0]), int(w.shape[0])
    if _path() == "simd":
        tiling = ("simd", _simd_row_groups(rows, experts))

        def ours():
            return _launch_simd(
                tokens, row_map, w, scales, biases, idx,
                group_size=int(group_size), bits=int(bits), rg=tiling[1], paired=True,
            )
    else:
        tiling = plan(rows, experts, paired=True)
        kw = dict(group_size=int(group_size), bits=int(bits), paired=True, tiling=tiling)

        def ours():
            return _launch(tokens, row_map, w, scales, biases, idx, **kw)

    if shipped is None:
        def shipped():
            from mtplx import moe_sorted_gather

            return moe_sorted_gather.swiglu_rows(
                tokens, row_map, w, scales, biases, idx, group_size=group_size, bits=bits, mode=mode
            )

    key = ("gate_up", tokens.dtype, int(group_size), int(bits), tuple(w.shape), tiling, _regime(rows, experts))
    passed, first = _checked(key, ours, shipped)
    if not passed:
        _STATS["fallbacks"] += 1
        return None
    _STATS["gate_up_calls"] += 1
    return first if first is not None else ours()


def down(h, w, scales, biases, idx, *, group_size, bits, mode="affine", shipped=None):
    """``gather_qmm(h, w, ..., rhs_indices=idx, sorted_indices=True)`` for
    expert-sorted rows ``h`` ``[rows, 1, K]``, as ``[rows, 1, N]``; None when
    the shipped path must run."""

    if not down_enabled():
        return None
    if not _applies(h, w, scales, biases, idx, group_size=group_size, bits=bits, mode=mode,
                    rows_of_x=int(idx.shape[0]) if idx is not None else None):
        return None
    rows, experts = int(idx.shape[0]), int(w.shape[0])
    if _path() == "simd":
        tiling = ("simd", _simd_row_groups(rows, experts))

        def ours():
            return _launch_simd(h, None, w, scales, biases, idx, group_size=int(group_size), bits=int(bits), rg=tiling[1])
    else:
        tiling = plan(rows, experts, paired=False)
        kw = dict(group_size=int(group_size), bits=int(bits), paired=False, tiling=tiling)

        def ours():
            return _launch(h, None, w, scales, biases, idx, **kw)

    if shipped is None:
        def shipped():
            from mtplx import moe_sorted_gather

            return moe_sorted_gather.gather_qmm(
                h, w, scales, biases, rhs_indices=idx, transpose=True,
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


def switch_gate_up(module, tokens, row_map, idx):
    """The model's call site for gate/up: ``module`` is the fused gate/up switch
    block (``gu_weight``, ``gu_scales``, ``gu_biases``, ``group_size``, ``bits``,
    ``mode``).  None, after one environment lookup, unless the switch is set."""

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
    return gate_up(
        tokens, row_map, module.gu_weight, module.gu_scales, module.gu_biases, idx,
        group_size=module.group_size, bits=module.bits, mode=module.mode,
    )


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
    src = f"""
  const uint32_t g = threadgroup_position_in_grid.x;
  const uint32_t row = threadgroup_position_in_grid.y;
  const uint32_t lane = thread_index_in_simdgroup;
  const uint32_t ng = uint32_t(K) / {gs}u;
  if (row >= uint32_t(M) || g >= ng) return;

  const uint64_t base = uint64_t(row) * uint64_t(K) + uint64_t(g) * {gs}u + uint64_t(lane) * {elems}u;
  float vals[{elems}];
  float lmax = 0.0f;
  bool lnan = false;
  #pragma unroll
  for (uint32_t e = 0u; e < {elems}u; ++e) {{
    const float v = float(x[base + e]);
    vals[e] = v;
    if (isnan(v)) {{
      lnan = true;
    }} else {{
      lmax = max(lmax, fabs(v));
    }}
  }}
  const float gmax = simd_max(lmax);
  const bool any_nan = simd_any(lnan);
  const float sc = any_nan ? NAN : ((gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 0.0f);
  const float inv = (any_nan || gmax <= 0.0f) ? 0.0f : (127.0f / gmax);

  int32_t lsum = 0;
  #pragma unroll
  for (uint32_t e = 0u; e < {elems}u; ++e) {{
    int8_t q = int8_t(0);
    if (!any_nan && inv > 0.0f) {{
      q = int8_t(clamp(rint(vals[e] * inv), -127.0f, 127.0f));
    }}
    qa[base + e] = q;
    lsum += int32_t(q);
  }}
  const int32_t rsum = simd_sum(lsum);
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
        template=[("M", n_tokens), ("K", k)],
        grid=(ng * 32, n_tokens, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(n_tokens, k), (n_tokens, ng), (n_tokens, ng)],
        output_dtypes=[mx.int8, mx.float32, mx.int32],
    )
    return qa, sa, ra


@lru_cache(maxsize=32)
def _moe_a8_gate_up_kernel(dtype: mx.Dtype, bits: int, gs: int):
    """Clean-room BM=32, BN=64, BK=64 M5 NAX INT8 MoE Gate+Up+SwiGLU kernel.

    Supports affine ``bits in (4, 6, 8)`` and ``group_size in (32, 64, 128)``:
    - ``bits == 4``: unsigned nibbles ``[0..15]`` recentered by ``-8``,
      compensated by exact ``+8 * ra`` in ``int32``.
    - ``bits == 6``: unsigned 6-bit codes ``[0..63]`` fit directly in signed
      ``int8`` (``z_w = 0``), unpacked LSB-first in native checkpoint K order.
    - ``bits == 8``: unsigned bytes ``[0..255]`` mapped to signed ``int8``
      ``[-128..127]`` via ``XOR 0x80``, compensated by exact ``+128 * ra`` in
      ``int32``.

    Pairs 16 gate + 16 up rows per column simdgroup (32 output columns/TG),
    computing SwiGLU directly in FP32 accumulators with zero TG handoff.
    Uses 128 threads/TG (4 simdgroups, well below Apple7's 704-thread ceiling)
    and is gated strictly behind ``nax_detect.nax_available()``.
    """
    from mtplx.kernels.v3_affine_panel import _v3_preamble

    is_bf16 = dtype == mx.bfloat16
    out_t = "bfloat" if is_bf16 else "half"
    zw = 8 if bits == 4 else (0 if bits == 6 else 128)

    if bits == 4:
        row_bytes_expr = "size_t(KD) / 2u"
        w_unpack = """
      const device uint4* wp = reinterpret_cast<const device uint4*>(w_row_ptr + (k0 >> 1u) + half_r * 16u);
      const uint4 p = wp[0];
      const uint32_t ws[4] = {p.x, p.y, p.z, p.w};
      #pragma unroll
      for (uint32_t wi = 0u; wi < 4u; ++wi) {
        const uint32_t word = ws[wi];
        wdst[wi * 8u + 0u] = int8_t(int32_t((word >> 0u) & 0xFu) - 8);
        wdst[wi * 8u + 1u] = int8_t(int32_t((word >> 4u) & 0xFu) - 8);
        wdst[wi * 8u + 2u] = int8_t(int32_t((word >> 8u) & 0xFu) - 8);
        wdst[wi * 8u + 3u] = int8_t(int32_t((word >> 12u) & 0xFu) - 8);
        wdst[wi * 8u + 4u] = int8_t(int32_t((word >> 16u) & 0xFu) - 8);
        wdst[wi * 8u + 5u] = int8_t(int32_t((word >> 20u) & 0xFu) - 8);
        wdst[wi * 8u + 6u] = int8_t(int32_t((word >> 24u) & 0xFu) - 8);
        wdst[wi * 8u + 7u] = int8_t(int32_t((word >> 28u) & 0xFu) - 8);
      }"""
    elif bits == 6:
        row_bytes_expr = "(size_t(KD) * 3u) / 4u"
        # 32 6-bit codes = 24 consecutive bytes (8 triples of 3 bytes -> 4 codes each).
        w_unpack = """
      const device uint8_t* src = w_row_ptr + ((k0 * 3u) >> 2u) + half_r * 24u;
      #pragma unroll
      for (uint32_t ti = 0u; ti < 8u; ++ti) {
        const uint8_t b0 = src[ti * 3u + 0u];
        const uint8_t b1 = src[ti * 3u + 1u];
        const uint8_t b2 = src[ti * 3u + 2u];
        wdst[ti * 4u + 0u] = int8_t(b0 & 0x3Fu);
        wdst[ti * 4u + 1u] = int8_t(((b0 >> 6u) & 0x03u) | ((b1 & 0x0Fu) << 2u));
        wdst[ti * 4u + 2u] = int8_t(((b1 >> 4u) & 0x0Fu) | ((b2 & 0x03u) << 4u));
        wdst[ti * 4u + 3u] = int8_t((b2 >> 2u) & 0x3Fu);
      }"""
    else:
        row_bytes_expr = "size_t(KD)"
        # Exact unsigned [0..255] -> signed [-128..127] via XOR 0x80;
        # compensated in exact int32 by +128 * ra[m, g].
        w_unpack = """
      const device uint4* wp = reinterpret_cast<const device uint4*>(w_row_ptr + k0 + half_r * 32u);
      threadgroup uint4* wd4 = reinterpret_cast<threadgroup uint4*>(wdst);
      wd4[0] = wp[0] ^ uint4(0x80808080u);
      wd4[1] = wp[1] ^ uint4(0x80808080u);"""

    def _accum_body(g_expr: str) -> str:
        udot_g = "ct_g[i]" if zw == 0 else f"(ct_g[i] + {zw} * rav)"
        udot_u = "ct_u[i]" if zw == 0 else f"(ct_u[i] + {zw} * rav)"
        return f"""
      const uint32_t g = {g_expr};
      if (lid < 32u) {{
        if (lid < uint32_t(tile_rows)) {{
          const uint64_t aoff = uint64_t(tg.tok_ids[lid]) * uint64_t(NG) + uint64_t(g);
          tg.sa[lid] = sa[aoff];
          tg.ra[lid] = ra[aoff];
        }} else {{
          tg.sa[lid] = 0.0f;
          tg.ra[lid] = 0;
        }}
      }}
      if (lid < 64u) {{
        const uint32_t cg_r = lid >> 5u;
        const uint32_t is_up = (lid >> 4u) & 1u;
        const uint32_t c_loc = lid & 15u;
        const size_t col = size_t(ct) * 32u + size_t(cg_r * 16u + c_loc);
        if (is_up != 0u) {{
          const size_t wr = size_t(expert) * size_t(UD) + size_t(UOFF) + col;
          const size_t off = wr * size_t(NG) + size_t(g);
          tg.sw[lid] = float(scales_u[off]);
          tg.bw[lid] = float(biases_u[off]);
        }} else {{
          const size_t wr = size_t(expert) * size_t(ND) + col;
          const size_t off = wr * size_t(NG) + size_t(g);
          tg.sw[lid] = float(scales[off]);
          tg.bw[lid] = float(biases[off]);
        }}
      }}
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) {{
        if (ct_g.is_valid_element(i)) {{
          const auto coord = ct_g.get_multidimensional_index(i);
          const uint32_t ln = uint32_t(coord[0]);
          const uint32_t lm = rg * 16u + uint32_t(coord[1]);
          const float sav = tg.sa[lm];
          const int32_t rav = tg.ra[lm];
          const uint32_t gi = cg * 32u + ln;
          const uint32_t ui = cg * 32u + 16u + ln;
          if (isnan(sav)) {{
            acc_g[i] = sav;
            acc_u[i] = sav;
          }} else {{
            const int32_t ug = {udot_g};
            const int32_t uu = {udot_u};
            acc_g[i] = fma(sav, fma(tg.sw[gi], float(ug), tg.bw[gi] * float(rav)), acc_g[i]);
            acc_u[i] = fma(sav, fma(tg.sw[ui], float(uu), tg.bw[ui] * float(rav)), acc_u[i]);
          }}
        }}
      }}"""

    if gs == 32:
        k_body = f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) {{
      if (ct_g.is_valid_element(i)) {{ ct_g[i] = 0; ct_u[i] = 0; }}
    }}
    mm.run(sA_lo, sBg_lo, ct_g);
    mm.run(sA_lo, sBu_lo, ct_u);
    {{ {_accum_body("k0 / 32u")} }}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) {{
      if (ct_g.is_valid_element(i)) {{ ct_g[i] = 0; ct_u[i] = 0; }}
    }}
    mm.run(sA_hi, sBg_hi, ct_g);
    mm.run(sA_hi, sBu_hi, ct_u);
    {{ {_accum_body("(k0 + 32u) / 32u")} }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
    elif gs == 64:
        k_body = f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) {{
      if (ct_g.is_valid_element(i)) {{ ct_g[i] = 0; ct_u[i] = 0; }}
    }}
    mm.run(sA_lo, sBg_lo, ct_g);
    mm.run(sA_lo, sBu_lo, ct_u);
    mm.run(sA_hi, sBg_hi, ct_g);
    mm.run(sA_hi, sBu_hi, ct_u);
    {{ {_accum_body("k0 / 64u")} }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""
    else:
        k_body = f"""
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((k0 & 64u) == 0u) {{
      #pragma unroll
      for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) {{
        if (ct_g.is_valid_element(i)) {{ ct_g[i] = 0; ct_u[i] = 0; }}
      }}
    }}
    mm.run(sA_lo, sBg_lo, ct_g);
    mm.run(sA_lo, sBu_lo, ct_u);
    mm.run(sA_hi, sBg_hi, ct_g);
    mm.run(sA_hi, sBu_hi, ct_u);
    if ((k0 & 64u) == 64u) {{
      {_accum_body("k0 / 128u")}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);"""

    src = f"""
  constexpr uint32_t BM = 32u;
  constexpr uint32_t NG = uint32_t(KD) / {gs}u;
  constexpr size_t ROW_BYTES = {row_bytes_expr};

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
  const uint32_t rg = sg >> 1u;
  const uint32_t cg = sg & 1u;

  struct TgMem {{
    int8_t a[32 * 64];
    int8_t w[64 * 64];
    float sw[64];
    float bw[64];
    float sa[32];
    int32_t ra[32];
    uint32_t tok_ids[32];
  }};
  threadgroup TgMem tg;

  if (lid < 32u) {{
    tg.tok_ids[lid] = (int(lid) < tile_rows) ? row_map[row0 + int(lid)] : 0u;
  }}
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto mm_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 16, 32, false, true, false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<mm_desc, execution_simdgroup> mm;

  auto tA = tensor<threadgroup int8_t, extents<int, 64, 16>, tensor_inline>(
      &tg.a[rg * 16u * 64u], extents<int, 64, 16>());
  auto tBg = tensor<threadgroup int8_t, extents<int, 64, 16>, tensor_inline>(
      &tg.w[cg * 32u * 64u], extents<int, 64, 16>());
  auto tBu = tensor<threadgroup int8_t, extents<int, 64, 16>, tensor_inline>(
      &tg.w[(cg * 32u + 16u) * 64u], extents<int, 64, 16>());
  auto sA_lo = tA.slice<32, 16>(0, 0);
  auto sA_hi = tA.slice<32, 16>(32, 0);
  auto sBg_lo = tBg.slice<32, 16>(0, 0);
  auto sBg_hi = tBg.slice<32, 16>(32, 0);
  auto sBu_lo = tBu.slice<32, 16>(0, 0);
  auto sBu_hi = tBu.slice<32, 16>(32, 0);
  auto ct_g = mm.get_destination_cooperative_tensor<decltype(sA_lo), decltype(sBg_lo), int32_t>();
  auto ct_u = mm.get_destination_cooperative_tensor<decltype(sA_lo), decltype(sBu_lo), int32_t>();

  float acc_g[16];
  float acc_u[16];
  #pragma unroll
  for (uint16_t i = 0u; i < 16u; ++i) {{
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
  }}

  const uint32_t w_r = lid >> 1u;     // 0..63
  const uint32_t half_r = lid & 1u;   // 0..1 (32 values each)
  const uint32_t w_cg = w_r >> 5u;
  const uint32_t w_is_up = (w_r >> 4u) & 1u;
  const uint32_t w_cloc = w_r & 15u;
  const size_t w_col = size_t(ct) * 32u + size_t(w_cg * 16u + w_cloc);
  const device uint8_t* w_row_ptr = (w_is_up != 0u)
      ? (reinterpret_cast<const device uint8_t*>(wu)
         + (size_t(expert) * size_t(UD) + size_t(UOFF) + w_col) * ROW_BYTES)
      : (reinterpret_cast<const device uint8_t*>(w)
         + (size_t(expert) * size_t(ND) + w_col) * ROW_BYTES);
  threadgroup int8_t* wdst = &tg.w[w_r * 64u + half_r * 32u];

  const uint32_t a_r = lid >> 2u;     // 0..31
  const uint32_t a_c = (lid & 3u) * 16u;
  const bool a_live = int(a_r) < tile_rows;
  const device int8_t* a_row_ptr = qa + uint64_t(tg.tok_ids[a_r]) * uint64_t(KD) + uint64_t(a_c);
  threadgroup uint4* a_dst = reinterpret_cast<threadgroup uint4*>(&tg.a[a_r * 64u + a_c]);

  for (uint32_t k0 = 0u; k0 < uint32_t(KD); k0 += 64u) {{
    *a_dst = a_live
        ? *reinterpret_cast<const device uint4*>(a_row_ptr + k0)
        : uint4(0u);
    {{
      {w_unpack}
    }}
    {k_body}
  }}

  const int sg_rows = clamp(tile_rows - int(rg * 16u), 0, 16);
  if (sg_rows > 0) {{
    device {out_t}* out_base = y
        + size_t(row0 + int(rg * 16u)) * size_t(OUTC)
        + size_t(ct) * 32u + size_t(cg * 16u);
    #pragma unroll
    for (uint16_t i = 0u; i < ct_g.get_capacity(); ++i) {{
      if (ct_g.is_valid_element(i)) {{
        const auto coord = ct_g.get_multidimensional_index(i);
        const int lc = int(coord[0]);
        const int lr = int(coord[1]);
        if (lr < sg_rows) {{
          const float gv = acc_g[i];
          const float uv = acc_u[i];
          const float act = gv / (1.0f + metal::exp(-gv));
          out_base[size_t(lr) * size_t(OUTC) + size_t(lc)] = {out_t}(act * uv);
        }}
      }}
    }}
  }}
"""
    dt_tag = "bf16" if is_bf16 else "fp16"
    return mx.fast.metal_kernel(
        name=f"mtplx_prefill_moe_a8_gu_{dt_tag}_b{bits}_g{gs}",
        input_names=[
            "qa", "sa", "ra",
            "w", "scales", "biases",
            "wu", "scales_u", "biases_u",
            "tile_start", "row_start", "row_map",
        ],
        output_names=["y"],
        header=_v3_preamble(use_mpp=True, dtype=dtype),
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
    rows = int(idx.shape[0])
    floor = moe_a8_min_rows() if min_rows_override is None else int(min_rows_override)
    if rows < floor or int(row_map.shape[0]) != rows:
        return False
    if w.ndim != 3 or w.dtype != mx.uint32:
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
    tile_start, row_start = _schedule(idx, experts, _A8_BM)
    tiles = (rows + _A8_BM - 1) // _A8_BM + experts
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
    kern = _moe_a8_gate_up_kernel(tokens.dtype, b, gs)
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
        grid=(cols * _A8_THREADS, tiles, 1),
        threadgroup=(_A8_THREADS, 1, 1),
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


def switch_down(down_proj, h, idx):
    """The model's call site for the down product: ``down_proj`` is the block's
    quantized switch linear.  None, after one environment lookup, unless the
    switch is set; a projection with a bias or dense weights keeps its own call."""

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
        mode=getattr(down_proj, "mode", "affine"), shipped=shipped,
    )
