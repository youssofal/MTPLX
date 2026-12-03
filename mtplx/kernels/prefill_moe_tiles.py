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

import os
import sys
from functools import lru_cache
from typing import NamedTuple

import mlx.core as mx

from mtplx import nax_detect

__all__ = [
    "down", "down_enabled", "gate_up", "gate_up_enabled", "min_rows", "plan", "stats",
    "switch_down", "switch_gate_up",
]

ENV_DOWN = "MTPLX_QWEN4_PREFILL_MOE_DOWN_TILES"
ENV_GATE_UP = "MTPLX_QWEN4_PREFILL_MOE_GATEUP_TILES"
ENV_PLAN = "MTPLX_QWEN4_PREFILL_MOE_TILE_PLAN"
#: A diagnostic of its own (mtplx.kernels.prefill_moe_route_stats), read here
#: because this is the one place the model hands over the sorted routing.
ENV_ROUTE_STATS = "MTPLX_QWEN4_PREFILL_MOE_ROUTE_STATS"

BN = 64
BK = 64
_BITS = (4, 8)
_GROUPS = (32, 64, 128)
_DTYPES = (mx.bfloat16, mx.float16)
_STATS: dict[str, int] = {
    "down_calls": 0,
    "gate_up_calls": 0,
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
    (y,) = _kernel()(
        inputs=[
            x.reshape(-1, k), w, scales, biases, wu, su, bu, tile_start, row_start,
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
    if not gate_up_enabled() or not _prefill_forward():
        return None
    return gate_up(
        tokens, row_map, module.gu_weight, module.gu_scales, module.gu_biases, idx,
        group_size=module.group_size, bits=module.bits, mode=module.mode,
    )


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
