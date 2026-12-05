"""The hyper-connection read at prefill chunk width with fewer passes over its stream.

A read of the four hyper-connection streams (``[rows, 4 * 2,560]`` bf16: 84 MB
at a 4,096-row chunk, 168 MB at 8,192) runs 96 times per prefill forward.  As
shipped, each read and the write before it touch a stream-sized array eight
times: the write reads the stream and writes it; the normalize reads it and
writes ``normed``; the down product, the inject product and the mix each read
``normed``; the up product writes ``up`` (stream-sized again) and the mix
reads it.  ``normed`` and ``up`` are 168 MB of temporaries per read at 4,096
rows, alive until the command buffer that used them completes, in every one
of the layers MLX has encoded ahead of the GPU.

Five levers here, each behind its own switch, all class A:

``MTPLX_QWEN4_PREFILL_HC_MIX_FUSED=1``: **the up product and the mix as one
kernel.**  The mix needs, for every output column, the up product's value in
each of the four streams, passed through a sigmoid, multiplied by ``normed``
and averaged.  A tensor-unit kernel computes the up product for those four
columns in one simdgroup (16 columns of each stream side by side) and applies
the mix to its accumulators before anything is stored, so ``up`` is never
written: one launch instead of two, 84 MB less temporary per read and 168 MB
less memory traffic at 4,096 rows.  The product is MLX's own arithmetic for
this shape (its dense tensor-unit product accumulates ascending 16-wide K
fragments in float32 and rounds once; this kernel is compiled from the same
installed templates and does the same), the sigmoid is a table made by the
installed MLX's sigmoid over every bf16 value, and the mix rounds where the
eager chain rounds.  Tensor-unit GPUs only.

``MTPLX_QWEN4_PREFILL_HC_WRITE_FOLD=1``: **the pending write inside the
normalize.**  When the model hands the read its pending write (the attention
block's output and gate: half of a forward's writes), the normalize kernel
computes each written value, stores it to the stream and normalizes it in the
same pass, instead of a write kernel followed by a normalize that reads the
stream back.  One launch and one read of the stream less.  The kernel is the
shipped normalize with one statement replaced at build time (its source is
taken from ``mtplx.kernels.hc_prefill`` when the kernel is built; if that
source ever changes shape the lever declines), plain SIMD, every GPU.

``MTPLX_QWEN4_PREFILL_HC_NORM_ON_LOAD=1``: **the read with no stream-sized
temporary at all.**  ``normed`` exists only to be read three times.  Here the
normalize kernel keeps its reduction and stores one number per row and stream
(the inverse RMS it computed) instead of the normalized stream; the down and
inject products run as one tensor-unit kernel that normalizes each block of
rows into threadgroup memory as it loads it (the same two roundings the
normalize makes), and the fused mix normalizes the values it multiplies the
same way.  The inject product stops being a pass of its own over a
stream-sized array.  The products keep MLX's arithmetic for their shape:
at 3,414 rows and more its dense tensor-unit product is one float32
accumulation over ascending 16-wide K fragments; below that MLX 0.32 splits K
into partitions of 4,096, accumulates each from zero and adds them in order,
and this kernel does exactly that (the rule is the installed MLX's and is
re-proven for every row count: see the check below).  Tensor-unit GPUs only.
With the write fold also set, a pending write is done inside the reduction.

``MTPLX_QWEN4_PREFILL_HC_REDUCE_IN_PRODUCT=1``: **the same read with the
reduction inside the product kernel.**  Each threadgroup of the product
kernel first reduces its own 32 rows (the shipped normalize's reduction in
its order: a lane's four squares added in turn, a 32-lane sum per 128 values,
the twenty sums in one last 32-lane sum), and then multiplies them, so the
stream is read from memory once for the reduction and the products together
and once by the mix: two launches and the two small elementwise ops for a
read, where the shipped read is six launches.  With the write fold set the
pending write is computed and stored by the same kernel.

``MTPLX_QWEN4_PREFILL_HC_ONE_PASS=1``: **the whole read as one kernel, one
pass over the stream.**  A threadgroup takes 32 rows through all of it: the
reduction, the down and inject products, ``silu`` of the low-rank result
(kept in threadgroup memory: 20 KB), then the up product and the mix for
every output column, reading its rows of the stream again from the cache it
just filled.  Nothing stream-sized and nothing low-rank is written to
memory; the stream comes from memory once.  One launch, then the inject
gate's two small elementwise ops.

Each lever proves itself per process: its first call runs the shipped stage
on the same inputs and compares every bit; a mismatch or a build failure
turns the lever off for the process, printed once and counted, and the
shipped stage serves.  The read without ``normed`` is proven once per row
count, with and without a write, with and without the inject product, since
MLX picks the product's summation order by the row count.  With every switch
unset the model's call site gets None after five environment lookups.  It serves prefill forwards only (never a
decode or verify round, never a compiled step body), any hardware-capable bf16
hyper-connection geometry (including 4 streams of 2,048 with rank 256 and 4
streams of 2,560 with rank 320, dense mix weights), and the row counts the
shipped prefill read serves.  It never looks at what a row holds, so text rows,
image rows and a short last chunk take the same path.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from mtplx import nax_detect
from mtplx.kernels.qwen4_stream_dtype import SUPPORTED_STREAM_DTYPES

__all__ = [
    "mix_fused_enabled",
    "norm_on_load_enabled",
    "one_pass_enabled",
    "reduce_in_product_enabled",
    "stats",
    "switch_read",
    "write_fold_enabled",
]

ENV_MIX = "MTPLX_QWEN4_PREFILL_HC_MIX_FUSED"
ENV_WRITE = "MTPLX_QWEN4_PREFILL_HC_WRITE_FOLD"
ENV_ON_LOAD = "MTPLX_QWEN4_PREFILL_HC_NORM_ON_LOAD"
ENV_REDUCE = "MTPLX_QWEN4_PREFILL_HC_REDUCE_IN_PRODUCT"
ENV_ONE_PASS = "MTPLX_QWEN4_PREFILL_HC_ONE_PASS"

# Reference defaults for single-argument helpers (e.g. _split_k(rows));
# all live dispatches read (hc, hidden, rank) dynamically from owner.
_HC = 4
_HIDDEN = 2560
_RANK = 320
_TG_MEM_LIMIT = 32768
_MAX_TG_THREADS = 1024


def _owner_geometry(owner) -> tuple[int, int, int] | None:
    """Read ``(hc, hidden, rank)`` dynamically from a ``GatedResidual`` owner."""

    try:
        down_shape = tuple(int(d) for d in owner.input_mix_weight_down.weight.shape)
    except Exception:
        return None
    if len(down_shape) != 2 or down_shape[0] <= 0 or down_shape[1] <= 0:
        return None
    rank, width = down_shape
    if "block_inject_weight" in owner:
        try:
            inject_shape = tuple(int(d) for d in owner.block_inject_weight.weight.shape)
        except Exception:
            return None
        if len(inject_shape) != 2 or inject_shape[1] != width or inject_shape[0] <= 0:
            return None
        hc = inject_shape[0]
        if getattr(owner, "hc_count", hc) != hc:
            return None
    else:
        hc = int(getattr(owner, "hc_count", 0))
    if hc <= 0 or width % hc != 0:
        return None
    hidden = width // hc
    if getattr(owner, "hidden_size", hidden) != hidden:
        return None
    return hc, hidden, rank


def _require_owner_geometry(owner) -> tuple[int, int, int]:
    geom = _owner_geometry(owner)
    if geom is None:
        raise ValueError("prefill_hc_read owner has invalid or inconsistent HC weight shapes")
    return geom

_STATS: dict[str, int] = {
    "reads": 0,
    "mix_fused": 0,
    "write_folded": 0,
    "norm_on_load": 0,
    "reduce_in_product": 0,
    "one_pass": 0,
    "fallbacks": 0,
    "checks": 0,
    "check_failures": 0,
}
_CHECKED: dict[object, bool] = {}
_LEVERS = ("write_fold", "mix_fused", "norm_on_load", "reduce_in_product", "one_pass")


def stats() -> dict[str, int]:
    return dict(_STATS)


#: Levers that are on when their switch is unset, per kernel path.  A switch
#: set to 0 always turns its lever off (the A/B arm), a switch set to 1 always
#: turns it on.  The two paths have their own sets: a lever proven on tensor
#: units is not thereby proven on an M1 to M4 Mac.  On tensor units: the read
#: with no stream-sized temporary, the fused mix behind it (it serves if the
#: first ever declines) and the pending write folded into the reduction.  The
#: M1 to M4 set is empty until the fold has been through a real-pack boot under
#: the rehearsal switch.
_DEFAULT_ON: dict[str, frozenset[str]] = {
    "tensor_units": frozenset(
        {
            "MTPLX_QWEN4_PREFILL_HC_NORM_ON_LOAD",
            "MTPLX_QWEN4_PREFILL_HC_MIX_FUSED",
            "MTPLX_QWEN4_PREFILL_HC_WRITE_FOLD",
        }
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


def mix_fused_enabled() -> bool:
    return _truthy(ENV_MIX)


def write_fold_enabled() -> bool:
    return _truthy(ENV_WRITE)


def norm_on_load_enabled() -> bool:
    return _truthy(ENV_ON_LOAD)


def reduce_in_product_enabled() -> bool:
    return _truthy(ENV_REDUCE)


def one_pass_enabled() -> bool:
    return _truthy(ENV_ONE_PASS)


# --- the up product and the mix ------------------------------------------------------------------------

# Template constants: T (bf16), HC (streams, even), H (hidden), KD (the low
# rank), SGS (simdgroups per threadgroup).  One simdgroup: 32 rows by 16
# output columns.  The up product for those columns is computed two streams
# at a time (a 32 by 32 output tile, the shape the tensor units are fed best
# at), and each pair's terms go into the mix before the next pair's product.
_MIX_SOURCE = r"""
    constexpr short TM = 2;
    constexpr short TK = 2;
    constexpr short SK = 32;
    constexpr int COLS = H / 16;

    const int cg = int(threadgroup_position_in_grid.x) * SGS + int(simdgroup_index_in_threadgroup);
    const int row0 = int(threadgroup_position_in_grid.y) * 32;
    const int total_rows = int(rows);
    if (cg >= COLS || row0 >= total_rows) {
        return;
    }
    const int c0 = cg * 16;
    const short live = short(min(32, total_rows - row0));
    const short frags = short((live + 15) / 16);
    const short2 coord = BaseNAXFrag::get_coord();

    // This lane's rows of the low-rank input (fixed for the whole kernel) and
    // its eight outputs: rows (y, y + 8) of each 16-row fragment, four columns.
    const device T* lane_rows[TM][2];
    bool lane_live[TM][2];
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            lane_live[i][r] = local < live;
            lane_rows[i][r] = small + size_t(row0 + (lane_live[i][r] ? int(local) : 0)) * KD + coord.x;
        }
    }
    T total[TM][8];

    for (short h0 = 0; h0 < HC; h0 += 2) {
        NAXTile<float, TM, 2> acc;
        acc.clear();

        // The up product of streams h0 and h0 + 1, as MLX's dense tensor-unit
        // product computes it: ascending 16-wide K fragments into float32.
        STEEL_PRAGMA_NO_UNROLL
        for (int k = 0; k < KD; k += SK) {
            NAXTile<T, 2, TK> b;
            volatile int keep_order;
            STEEL_PRAGMA_UNROLL
            for (short n = 0; n < 2; n++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < TK; j++) {
                    BaseNAXFrag::load(
                        b.frag_at(n, j),
                        up_weight + size_t(int(h0 + n) * H + c0) * KD + k,
                        int(KD),
                        Int<1>{},
                        short(0),
                        short(j * 16));
                }
            }
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TM; i++) {
                if (i < frags) {
                    NAXTile<T, 1, TK> a;
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        thread auto& frag = a.frag_at(0, j);
                        STEEL_PRAGMA_UNROLL
                        for (short r = 0; r < 2; r++) {
                            const device T* src = lane_rows[i][r] + k + j * 16;
                            STEEL_PRAGMA_UNROLL
                            for (short c = 0; c < 4; c++) {
                                frag[r * 4 + c] = lane_live[i][r] ? src[c] : T(0);
                            }
                        }
                    }
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        BaseNAXFrag::mma(
                            acc.frag_at(i, 0),
                            acc.frag_at(i, 1),
                            a.frag_at(0, j),
                            metal::bool_constant<false>{},
                            b.frag_at(0, j),
                            b.frag_at(1, j),
                            metal::bool_constant<true>{});
                    }
                }
            }
            (void)keep_order;
        }

        // These two streams' terms of the mix, with the eager chain's
        // roundings: the up value rounded to T as the product's output is;
        // sigmoid by the table; gate * normed rounded to T; the streams
        // reduced the way MLX reduces a short column (each stream's term
        // starts from +0, then the terms are added in ascending stream order,
        // in T).
        // The gates first (a lookup per value), then the stream values they
        // multiply, four neighbouring columns at a time.
        T gates[2][TM][8];
        for (short n = 0; n < 2; n++) {
            for (short i = 0; i < TM; i++) {
                for (short e = 0; e < 8; e++) {
                    const T up = static_cast<T>(acc.frag_at(i, n)[e]);
                    gates[n][i][e] = sigmoid_table[as_type<ushort>(up)];
                }
            }
        }
        for (short i = 0; i < TM; i++) {
            for (short r = 0; r < 2; r++) {
                if (!lane_live[i][r]) {
                    continue;
                }
                const size_t row = size_t(row0 + i * 16 + coord.y + r * 8);
                for (short n = 0; n < 2; n++) {
                    const short h = h0 + n;
                    const device T* stream_row = normed + (row * HC + h) * H + size_t(c0 + coord.x);
                    for (short c = 0; c < 4; c++) {
                        const short e = r * 4 + c;
                        const T product = T(float(gates[n][i][e]) * float(stream_row[c]));
                        const T term = T(float(product) + 0.0f);
                        total[i][e] = h == 0 ? term : T(float(term) + float(total[i][e]));
                    }
                }
            }
        }
    }

    // The mean as a multiply by the reciprocal rounded to T, as mx.mean does.
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            if (!lane_live[i][r]) {
                continue;
            }
            const size_t row = size_t(row0 + i * 16 + coord.y + r * 8);
            for (short c = 0; c < 4; c++) {
                out[row * H + size_t(c0 + coord.x + c)] =
                    T(float(total[i][r * 4 + c]) * float(T(1.0f / float(HC))));
            }
        }
    }
"""

#: Simdgroups per threadgroup of the fused mix (they share nothing; a larger
#: threadgroup only gives the scheduler fewer, fuller groups).
_MIX_SIMDGROUPS = 4


@lru_cache(maxsize=1)
def _mix_kernel():
    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    if headers is None:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_hc_up_mix",
        input_names=["small", "up_weight", "normed", "sigmoid_table", "rows"],
        output_names=["out"],
        source=_MIX_SOURCE,
        header=headers,
        ensure_row_contiguous=True,
    )


def _fused_mix(owner, small, normed):
    """``mean(sigmoid(up(small)) * normed, streams)`` as ``[..., hidden]``."""

    from mtplx.kernels import hc_prefill

    hc, hidden, rank = _require_owner_geometry(owner)
    dtype = normed.dtype
    width = hc * hidden
    rows = int(normed.size // width)
    sgs = _MIX_SIMDGROUPS
    cols = hidden // 16
    (out,) = _mix_kernel()(
        inputs=[
            small.reshape(rows, rank),
            owner.input_mix_weight_up.weight,
            normed.reshape(rows, width),
            hc_prefill._sigmoid_table(dtype),
            rows,
        ],
        template=[("T", dtype), ("HC", hc), ("H", hidden), ("KD", rank), ("SGS", sgs)],
        grid=(((cols + sgs - 1) // sgs) * 32 * sgs, (rows + 31) // 32, 1),
        threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(*normed.shape[:-1], hidden)],
        output_dtypes=[dtype],
    )
    return out


def _shipped_mix(owner, small, normed):
    from mtplx.kernels import hc_prefill

    hc, hidden, _rank = _require_owner_geometry(owner)
    return hc_prefill._mix(owner.input_mix_weight_up(small), normed, hc=hc, hidden=hidden)


# --- the write inside the normalize ---------------------------------------------------------------------

# The one statement of the shipped normalize that reads a stream value; the
# fold computes the written value in its place, stores it and normalizes it.
_NORM_READ = "values[i] = float(x[size_t(row) * H + base + i]);"
_NORM_WRITE = (
    "const size_t at = size_t(row) * H + base + i;\n"
    "                const T delta = T(float(block_out[size_t(row / HC) * H + base + i]) * float(inject[row]));\n"
    "                const T written = T(float(x[at]) + float(delta));\n"
    "                stream[at] = written;\n"
    "                values[i] = float(written);"
)
_NORM_READ_WIDE = "const float v = float(x[size_t(row) * H + base + i]);"
_NORM_WRITE_WIDE = (
    "const size_t at = size_t(row) * H + base + i;\n"
    "                const T delta = T(float(block_out[size_t(row / HC) * H + base + i]) * float(inject[row]));\n"
    "                const T written = T(float(x[at]) + float(delta));\n"
    "                stream[at] = written;\n"
    "                const float v = float(written);"
)
_NORM_REREAD_WIDE = "const float v = float(stream[size_t(row) * H + base + i]);"


def _apply_write_fold(source: str) -> str:
    source = source.replace(_NORM_READ, _NORM_WRITE, 1)
    if source.count(_NORM_READ_WIDE) == 2:
        source = source.replace(_NORM_READ_WIDE, _NORM_WRITE_WIDE, 1)
        source = source.replace(_NORM_READ_WIDE, _NORM_REREAD_WIDE, 1)
    return source


@lru_cache(maxsize=1)
def _write_norm_kernel():
    from mtplx.kernels import hc_prefill

    source = getattr(hc_prefill, "_NORM_SOURCE", "")
    if source.count(_NORM_READ) != 1:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_hc_write_norm",
        input_names=["x", "w", "eps", "block_out", "inject"],
        output_names=["out", "stream"],
        source=_apply_write_fold(source),
        ensure_row_contiguous=True,
    )


def _folded_write_norm(owner, hyper, block_out, inject):
    """``(stream, normed)``: ``hyper + block_out * inject`` per stream, and its
    grouped RMS normalization, from one pass."""

    from mtplx.kernels import hc_prefill

    hc, hidden, _rank = _require_owner_geometry(owner)
    dtype = hyper.dtype
    groups = hyper.size // hidden
    threads = hc_prefill._norm_tg_threads(hidden)
    normed, stream = _write_norm_kernel()(
        inputs=[hyper, owner.hc_norm.weight, owner.hc_norm.eps, block_out, inject],
        template=[("T", dtype), ("HC", hc), ("H", hidden), ("TG_THREADS", threads)],
        grid=(groups * threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[hyper.shape, hyper.shape],
        output_dtypes=[dtype, dtype],
    )
    return stream, normed


def _shipped_write_norm(owner, hyper, block_out, inject):
    from mtplx.kernels import hc_prefill
    from mtplx.models import qwen4_exp

    hc, hidden, _rank = _require_owner_geometry(owner)
    stream = qwen4_exp._hyper_residual_write(hyper, block_out, inject)
    return stream, hc_prefill._normalize(stream, owner.hc_norm.weight, owner.hc_norm.eps, hc=hc, hidden=hidden)


# --- the read without ``normed`` ------------------------------------------------------------------------

# The one statement of the shipped normalize that stores a normalized value;
# the scale kernel stores the row's inverse RMS in its place, once.
_NORM_STORE = (
    "out[size_t(row) * H + base + i] =\n"
    "                    T(float(normalized) * float(w[h * H + base + i]));"
)
_SCALE_STORE = "if (t == 0 && i == 0 && base == 0u) {\n                    scale[row] = inverse;\n                }"


@lru_cache(maxsize=2)
def _scale_kernel(fold: bool):
    """The shipped normalize reduced to its reduction: one float per row and
    stream.  ``fold``: the pending write done in the same pass (the stream is a
    second output)."""

    from mtplx.kernels import hc_prefill

    source = getattr(hc_prefill, "_NORM_SOURCE", "")
    if source.count(_NORM_STORE) not in (1, 2) or source.count(_NORM_READ) != 1:
        return None
    source = source.replace(_NORM_STORE, _SCALE_STORE)
    if fold:
        source = _apply_write_fold(source)
    return mx.fast.metal_kernel(
        name="mtplx_prefill_hc_write_scale" if fold else "mtplx_prefill_hc_scale",
        input_names=["x", "eps", "block_out", "inject"] if fold else ["x", "eps"],
        output_names=["scale", "stream"] if fold else ["scale"],
        source=source,
        ensure_row_contiguous=True,
    )


# Template constants: T (bf16), HC, H, ND (the low rank: output columns of the
# down product), NI (output columns of the inject product, 0 for a mixer
# without one), PART (0, or the K partition MLX's split product uses), TNF
# (16-column fragments a simdgroup holds: 2 or 4).
#
# One threadgroup: 32 rows of the stream.  ND / (16 * TNF) simdgroups take the
# down columns and one more takes the inject columns.  A lane holds two rows
# and four neighbouring K values of every fragment; it reads them from the
# stream and normalizes them as it loads them (the shipped normalize's two
# roundings), so no normalized copy exists anywhere: not in memory, not in
# threadgroup memory.  (A first form staged normalized blocks in threadgroup
# memory behind a barrier per block; the barriers cost more than
# normalizing in every simdgroup does.)
_DOWN_SOURCE = r"""
    constexpr short TM = 2;
    constexpr short TN = TNF;
    constexpr short TK = 2;
    constexpr short SK = 32;
    constexpr int KD = HC * H;
    constexpr int RT = 16 * TM;
    constexpr int SGD = ND / (16 * TN);
    constexpr int SGS = SGD + (NI > 0 ? 1 : 0);

    const int row0 = int(threadgroup_position_in_grid.y) * RT;
    const short live = short(clamp(int(rows) - row0, 0, RT));
    const short frags = short((live + 15) / 16);
    const int sg = int(simdgroup_index_in_threadgroup);
    const short2 coord = BaseNAXFrag::get_coord();

    // This lane's rows (fixed for the whole kernel) and where their inverse
    // RMS values are.  A lane past the tile's last row reads the tile's first
    // row instead: an output depends on its own row only, and that lane's
    // outputs are never stored.
    const device T* lane_rows[TM][2];
    bool lane_live[TM][2];
    const device float* lane_scale[TM][2];
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            lane_live[i][r] = local < live;
            const size_t row = size_t(row0 + (lane_live[i][r] ? int(local) : 0));
            lane_rows[i][r] = x + row * KD + coord.x;
            lane_scale[i][r] = scale + row * HC;
        }
    }

    // This simdgroup's output columns: weight rows of the down projection, or
    // the inject projection's NI rows followed by zeros.
    const bool inject_sg = NI > 0 && sg == SGD;
    const device T* b_rows = down_weight + size_t(min(sg, SGD - 1)) * (16 * TN) * KD;

    NAXTile<float, TM, TN> acc;
    acc.clear();
    NAXTile<float, TM, TN> parts;
    parts.clear();

    STEEL_PRAGMA_NO_UNROLL
    for (int k = 0; k < KD; k += SK) {
        if (frags > 0) {
            NAXTile<T, TN, TK> b;
            volatile int keep_order;
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < TK; j++) {
                if (inject_sg) {
                    // NI weight rows, then zeros (a row limit of 0 loads nothing)
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TN; n++) {
                        BaseNAXFrag::load_rows(
                            b.frag_at(n, j),
                            inject_weight + k,
                            int(KD),
                            Int<1>{},
                            short(n == 0 ? NI : 0),
                            short(0),
                            short(j * 16));
                    }
                } else {
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TN; n++) {
                        BaseNAXFrag::load(
                            b.frag_at(n, j), b_rows + size_t(n * 16) * KD + k, int(KD), Int<1>{}, short(0), short(j * 16));
                    }
                }
            }
            // A step of 32 K values lies in one stream.
            const int h = k / H;
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < TM; i++) {
                if (i < frags) {
                    NAXTile<T, 1, TK> a;
                    STEEL_PRAGMA_UNROLL
                    for (short j = 0; j < TK; j++) {
                        thread auto& frag = a.frag_at(0, j);
                        const device T* weight = w + k + j * 16 + coord.x;
                        STEEL_PRAGMA_UNROLL
                        for (short r = 0; r < 2; r++) {
                            const device T* src = lane_rows[i][r] + k + j * 16;
                            const float inverse = lane_scale[i][r][h];
                            STEEL_PRAGMA_UNROLL
                            for (short c = 0; c < 4; c++) {
                                const T normalized = T(float(src[c]) * inverse);
                                frag[r * 4 + c] = T(float(normalized) * float(weight[c]));
                            }
                        }
                    }
                    // Ascending 16-wide K fragments into float32: the order
                    // of MLX's dense tensor-unit product.
                    STEEL_PRAGMA_UNROLL
                    for (short n = 0; n < TN; n += 2) {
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

        if constexpr (PART > 0) {
            // MLX's split product: each K partition accumulated from zero,
            // the partitions then added in ascending order, from zero.
            if ((k + SK) % PART == 0 || k + SK == KD) {
                for (short i = 0; i < TM; i++) {
                    for (short n = 0; n < TN; n++) {
                        for (short e = 0; e < 8; e++) {
                            parts.frag_at(i, n)[e] = parts.frag_at(i, n)[e] + acc.frag_at(i, n)[e];
                        }
                    }
                }
                acc.clear();
            }
        }
    }

    // One rounding to T, as the product's own store makes.
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            if (local >= live) {
                continue;
            }
            const size_t row = size_t(row0 + int(local));
            for (short n = 0; n < TN; n++) {
                for (short c = 0; c < 4; c++) {
                    const short e = r * 4 + c;
                    float value = acc.frag_at(i, n)[e];
                    if constexpr (PART > 0) {
                        value = parts.frag_at(i, n)[e];
                    }
                    const int column = int(n) * 16 + int(coord.x) + int(c);
                    if (inject_sg) {
                        if (column < NI) {
                            inject_out[row * size_t(NI) + size_t(column)] = static_cast<T>(value);
                        }
                    } else {
                        down_out[row * size_t(ND) + size_t(sg * 16 * TN + column)] = static_cast<T>(value);
                    }
                }
            }
        }
    }
"""

#: 16-column fragments a simdgroup of the product kernel holds (2: eleven
#: simdgroups a threadgroup; 4: six, and half as many lanes normalizing the
#: same values).  ``MTPLX_QWEN4_PREFILL_HC_DOWN_TN`` overrides it for a sweep.
_DOWN_TN = 2
ENV_DOWN_TN = "MTPLX_QWEN4_PREFILL_HC_DOWN_TN"


def _down_tn(rank: int = _RANK, has_inject: bool = True) -> int:
    def _fits(tn: int) -> bool:
        step = 16 * tn
        if rank <= 0 or rank % step != 0:
            return False
        sgs = rank // step + (1 if has_inject else 0)
        return 1 <= sgs <= (_MAX_TG_THREADS // 32)

    forced = (os.environ.get(ENV_DOWN_TN) or "").strip()
    if forced in {"2", "4"} and _fits(int(forced)):
        return int(forced)
    if _fits(_DOWN_TN):
        return _DOWN_TN
    other = 4 if _DOWN_TN == 2 else 2
    return other if _fits(other) else _DOWN_TN


def _write_fold_supported(hc: int, hidden: int) -> bool:
    return hc >= 2 and hidden > 0 and hidden % 4 == 0


def _mix_fused_supported(hc: int, hidden: int, rank: int) -> bool:
    return hc >= 2 and hc % 2 == 0 and hidden > 0 and hidden % 16 == 0 and rank > 0 and rank % 32 == 0


def _norm_on_load_supported(hc: int, hidden: int, rank: int, has_inject: bool) -> bool:
    if not _mix_fused_supported(hc, hidden, rank):
        return False
    if hidden % 32 != 0:
        return False
    if has_inject and hc > 16:
        return False
    tn = _down_tn(rank, has_inject)
    step = 16 * tn
    if rank % step != 0:
        return False
    sgs = rank // step + (1 if has_inject else 0)
    return 1 <= sgs <= (_MAX_TG_THREADS // 32)


def _reduce_in_product_supported(hc: int, hidden: int, rank: int, has_inject: bool) -> bool:
    if not _norm_on_load_supported(hc, hidden, rank, has_inject):
        return False
    return hidden % 128 == 0 and hidden <= 4096 and (32 * hc * 4) <= _TG_MEM_LIMIT


def _one_pass_supported(hc: int, hidden: int, rank: int, has_inject: bool) -> bool:
    if not _reduce_in_product_supported(hc, hidden, rank, has_inject):
        return False
    tg_bytes = (32 * hc * 4) + (32 * rank * 2)
    return tg_bytes <= _TG_MEM_LIMIT


# The product kernel with the reduction inside.  The declaration of the
# lanes' inverse-RMS pointers is replaced by the reduction of the tile's rows
# into threadgroup memory, and the pointers then point there.  ``@READ@`` is
# the statement that produces a stream value; with a pending write it
# computes the written value and stores it, and the loads compute it again.
_DOWN_SCALE_DECL = "    const device float* lane_scale[TM][2];\n"
_DOWN_SCALE_PTR = "            lane_scale[i][r] = scale + row * HC;\n"
_DOWN_VALUE = "const T normalized = T(float(src[c]) * inverse);"
_DOWN_SRC = "const device T* src = lane_rows[i][r] + k + j * 16;\n"
_REDUCE_BLOCK = r"""    // The shipped normalize's reduction for this tile's rows and streams, in
    // its order: a lane's four squares added in turn, a 32-lane sum per 128
    // values, the twenty sums in lanes 0 to 19 of one last 32-lane sum.
    threadgroup float tg_scale[RT * HC];
    const int r_lane = int(thread_index_in_simdgroup);
    for (int p = sg; p < RT * HC; p += SGS) {
        const int r = p / HC;
        const int h = p % HC;
        const bool on = r < int(live);
        const size_t g_row = size_t(row0 + (on ? r : 0));
        float mine = 0;
        for (int c = 0; c < H / 128; c++) {
            float values[4], total = 0;
            for (uint i = 0; i < 4; ++i) {
                const size_t in_stream = size_t(c * 128 + r_lane * 4) + i;
                const size_t at = g_row * KD + size_t(h) * H + in_stream;
                @READ@
                total += values[i] * values[i];
            }
            total = simd_sum(total);
            if (r_lane == c) {
                mine = total;
            }
        }
        const float total = simd_sum(mine);
        const float inverse = metal::precise::rsqrt(total / float(H) + eps);
        if (r_lane == 0) {
            tg_scale[p] = inverse;
            @SCALE_OUT@
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const threadgroup float* lane_scale[TM][2];
"""
_REDUCE_SCALE_OUT = (
    "if (on) {\n"
    "                scale_out[g_row * HC + size_t(h)] = inverse;\n"
    "            }"
)
_REDUCE_SCALE_PTR = "            lane_scale[i][r] = tg_scale + (lane_live[i][r] ? int(local) : 0) * HC;\n"
_REDUCE_READ = "values[i] = float(x[at]);"
_REDUCE_WRITE = (
    "const T delta = T(float(block_out[g_row * H + in_stream]) * float(gate[g_row * HC + size_t(h)]));\n"
    "                const T written = T(float(x[at]) + float(delta));\n"
    "                if (on) {\n"
    "                    stream_out[at] = written;\n"
    "                }\n"
    "                values[i] = float(written);"
)
# With a pending write the loads compute the written value again from the
# lane's rows of the block output and the gate.
_LOAD_WRITE_PTRS = (
    "            lane_block[i][r] = block_out + row * H + coord.x;\n"
    "            lane_gate[i][r] = gate + row * HC;\n"
)
_LOAD_WRITE_DECL = "    const device T* lane_block[TM][2];\n    const device T* lane_gate[TM][2];\n"
_LOAD_WRITE_SRC = (
    _DOWN_SRC
    + "                            const device T* blk = lane_block[i][r] + (k - h * H) + j * 16;\n"
    + "                            const float gate_value = float(lane_gate[i][r][h]);\n"
)
_LOAD_WRITE_VALUE = (
    "const T delta = T(float(blk[c]) * gate_value);\n"
    "                                const T written = T(float(src[c]) + float(delta));\n"
    "                                const T normalized = T(float(written) * inverse);"
)


def _reduce_down_source(write: bool, scale_out: bool = True) -> str | None:
    anchors = (_DOWN_SCALE_DECL, _DOWN_SCALE_PTR, _DOWN_VALUE, _DOWN_SRC)
    if any(_DOWN_SOURCE.count(anchor) != 1 for anchor in anchors):
        return None
    reduce = _REDUCE_BLOCK.replace("@READ@", _REDUCE_WRITE if write else _REDUCE_READ)
    reduce = reduce.replace("@SCALE_OUT@", _REDUCE_SCALE_OUT if scale_out else "")
    source = _DOWN_SOURCE.replace(_DOWN_SCALE_DECL, reduce + (_LOAD_WRITE_DECL if write else ""))
    source = source.replace(_DOWN_SCALE_PTR, _REDUCE_SCALE_PTR + (_LOAD_WRITE_PTRS if write else ""))
    if write:
        source = source.replace(_DOWN_SRC, _LOAD_WRITE_SRC).replace(_DOWN_VALUE, _LOAD_WRITE_VALUE)
    return source


@lru_cache(maxsize=2)
def _reduce_down_kernel(write: bool):
    """The product kernel that reduces its own rows first.  ``write``: it also
    computes and stores the pending write."""

    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    source = _reduce_down_source(write)
    if headers is None or source is None:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_hc_write_reduce_down" if write else "mtplx_prefill_hc_reduce_down",
        input_names=["x", "eps", "w", "down_weight", "inject_weight", "rows", *(["block_out", "gate"] if write else [])],
        output_names=["down_out", "inject_out", "scale_out", *(["stream_out"] if write else [])],
        source=source,
        header=headers,
        ensure_row_contiguous=True,
    )


# The fused mix reading the stream itself: the two statements that touch
# ``normed`` normalize the value they read instead.
_MIX_STREAM_ROW = "const device T* stream_row = normed + (row * HC + h) * H + size_t(c0 + coord.x);"
_MIX_PRODUCT = "const T product = T(float(gates[n][i][e]) * float(stream_row[c]));"
_MIX_ON_LOAD_SOURCE = _MIX_SOURCE.replace(
    _MIX_STREAM_ROW,
    "const device T* stream_row = x + (row * HC + h) * H + size_t(c0 + coord.x);\n"
    "                    const device T* weight_row = w + size_t(h) * H + size_t(c0 + coord.x);\n"
    "                    const float inverse = scale[row * HC + size_t(h)];",
).replace(
    _MIX_PRODUCT,
    "const T normalized = T(float(stream_row[c]) * inverse);\n"
    "                        const T value = T(float(normalized) * float(weight_row[c]));\n"
    "                        const T product = T(float(gates[n][i][e]) * float(value));",
)


@lru_cache(maxsize=1)
def _on_load_kernels():
    """``(scale, down, mix)`` kernels of the read without ``normed``, or None
    when one cannot be built here."""

    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    scale = _scale_kernel(False)
    if headers is None or scale is None:
        return None
    if _MIX_SOURCE.count(_MIX_STREAM_ROW) != 1 or _MIX_SOURCE.count(_MIX_PRODUCT) != 1:
        return None
    down = mx.fast.metal_kernel(
        name="mtplx_prefill_hc_norm_down",
        input_names=["x", "scale", "w", "down_weight", "inject_weight", "rows"],
        output_names=["down_out", "inject_out"],
        source=_DOWN_SOURCE,
        header=headers,
        ensure_row_contiguous=True,
    )
    mix = mx.fast.metal_kernel(
        name="mtplx_prefill_hc_up_mix_norm",
        input_names=["small", "up_weight", "x", "scale", "w", "sigmoid_table", "rows"],
        output_names=["out"],
        source=_MIX_ON_LOAD_SOURCE,
        header=headers,
        ensure_row_contiguous=True,
    )
    return scale, down, mix


# The whole read as one kernel: the reducing product kernel up to its store,
# then the low-rank result through silu into threadgroup memory, then the
# fused mix's own body for every output column this simdgroup takes, reading
# the low-rank rows from threadgroup memory and the inverse RMS values from
# the reduction.
_DOWN_STORE = "    // One rounding to T, as the product's own store makes.\n"
_MIX_BODY = "    // This lane's rows of the low-rank input (fixed for the whole kernel) and\n"
_ONE_PASS_SMALL = r"""    // The mix's low-rank input, with the eager chain's roundings: the product
    // rounded to T, divided by the stream count in T, times its sigmoid (MLX's
    // own functors) in T.  The inject columns go out as the product gives them.
    threadgroup T tg_small[RT * ND];
    for (short i = 0; i < TM; i++) {
        for (short r = 0; r < 2; r++) {
            const short local = i * 16 + coord.y + r * 8;
            if (local >= live) {
                continue;
            }
            const size_t row = size_t(row0 + int(local));
            for (short n = 0; n < TN; n++) {
                for (short c = 0; c < 4; c++) {
                    const short e = r * 4 + c;
                    float value = acc.frag_at(i, n)[e];
                    if constexpr (PART > 0) {
                        value = parts.frag_at(i, n)[e];
                    }
                    const int column = int(n) * 16 + int(coord.x) + int(c);
                    if (inject_sg) {
                        if (column < NI) {
                            inject_out[row * size_t(NI) + size_t(column)] = static_cast<T>(value);
                        }
                    } else {
                        const T quarter = static_cast<T>(value) / T(HC);
                        tg_small[int(local) * ND + sg * 16 * TN + column] = Multiply()(quarter, Sigmoid()(quarter));
                    }
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr int COLS = H / 16;
    for (int cg = sg; cg < COLS; cg += SGS) {
        const int c0 = cg * 16;
"""
_ONE_PASS_SWAPS = (
    ("const device T* lane_rows[TM][2];", "const threadgroup T* lane_rows[TM][2];"),
    (
        "lane_rows[i][r] = small + size_t(row0 + (lane_live[i][r] ? int(local) : 0)) * KD + coord.x;",
        "lane_rows[i][r] = tg_small + (lane_live[i][r] ? int(local) : 0) * KD + coord.x;",
    ),
    ("const device T* src = lane_rows[i][r] + k + j * 16;", "const threadgroup T* src = lane_rows[i][r] + k + j * 16;"),
    ("const float inverse = scale[row * HC + size_t(h)];", "const float inverse = tg_scale[int(row - size_t(row0)) * HC + int(h)];"),
)
_ONE_PASS_VALUE = "const T normalized = T(float(stream_row[c]) * inverse);"
_ONE_PASS_WRITTEN = (
    "const T delta = T(float(block_out[row * H + size_t(c0 + coord.x + c)]) * float(gate[row * HC + size_t(h)]));\n"
    "                        const T written = T(float(stream_row[c]) + float(delta));\n"
    "                        const T normalized = T(float(written) * inverse);"
)


def _one_pass_source(write: bool) -> str | None:
    base = _reduce_down_source(write, scale_out=False)
    if base is None or base.count(_DOWN_STORE) != 1 or _MIX_ON_LOAD_SOURCE.count(_MIX_BODY) != 1:
        return None
    mix = _MIX_ON_LOAD_SOURCE[_MIX_ON_LOAD_SOURCE.index(_MIX_BODY) :]
    swaps = _ONE_PASS_SWAPS + (((_ONE_PASS_VALUE, _ONE_PASS_WRITTEN),) if write else ())
    for old, new in swaps:
        if mix.count(old) != 1:
            return None
        mix = mix.replace(old, new)
    # In the mix's text KD is the low rank; here that is ND (KD is the stream width).
    mix = mix.replace("KD", "ND")
    return base[: base.index(_DOWN_STORE)] + _ONE_PASS_SMALL + mix + "    }\n"


@lru_cache(maxsize=2)
def _one_pass_kernel(write: bool):
    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    source = _one_pass_source(write)
    if headers is None or source is None:
        return None
    return mx.fast.metal_kernel(
        name="mtplx_prefill_hc_write_read" if write else "mtplx_prefill_hc_read",
        input_names=[
            "x", "eps", "w", "down_weight", "inject_weight", "up_weight", "sigmoid_table", "rows",
            *(["block_out", "gate"] if write else []),
        ],
        output_names=["out", "inject_out", *(["stream_out"] if write else [])],
        source=source,
        header=headers,
        ensure_row_contiguous=True,
    )


def _one_pass_read(owner, hyper_input, pending, fold: bool):
    """The whole read as one launch: ``(mixed, stream, inject)``, or
    ``(mixed,)`` for a mixer without a combine."""

    from mtplx.kernels import hc_prefill

    hc, hidden, rank = _require_owner_geometry(owner)
    dtype = hyper_input.dtype
    width = hc * hidden
    rows = int(hyper_input.size // width)
    lead = tuple(hyper_input.shape[:-1])
    has_inject = "block_inject_weight" in owner
    tn = _down_tn(rank, has_inject)
    simdgroups = rank // (16 * tn) + (1 if has_inject else 0)
    down_weight = owner.input_mix_weight_down.weight
    write = pending is not None and fold

    stream = hyper_input
    if pending is not None and not write:
        from mtplx.models import qwen4_exp

        stream = qwen4_exp._hyper_residual_write(hyper_input, *pending)
    inputs = [
        stream.reshape(rows, width),
        owner.hc_norm.eps,
        owner.hc_norm.weight,
        down_weight,
        owner.block_inject_weight.weight if has_inject else down_weight,
        owner.input_mix_weight_up.weight,
        hc_prefill._sigmoid_table(dtype),
        rows,
    ]
    shapes = [(*lead, hidden), (*lead, hc) if has_inject else (1,)]
    dtypes = [dtype, dtype]
    if write:
        inputs += [pending[0], pending[1]]
        shapes.append(hyper_input.shape)
        dtypes.append(dtype)
    out = _one_pass_kernel(write)(
        inputs=inputs,
        template=[
            ("T", dtype), ("HC", hc), ("H", hidden), ("ND", rank), ("NI", hc if has_inject else 0),
            ("PART", _split_k(rows, hc=hc, hidden=hidden, rank=rank)), ("TNF", tn),
        ],
        grid=(32 * simdgroups, (rows + 31) // 32, 1),
        threadgroup=(32 * simdgroups, 1, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )
    mixed = out[0]
    if write:
        stream = out[2]
    if not has_inject:
        return (mixed,)
    inject = 2.0 * mx.sigmoid(out[1] / owner.hc_count)
    return mixed, stream, inject


def _split_k_for_n(rows: int, k: int, n: int) -> int:
    """MLX 0.32's dense tensor-unit split-K partition size for ``[rows, k] @ [k, n]``."""

    wide = max(rows, n)
    if not (k >= 3 * wide or (wide <= 1024 and k > 2 * wide)):
        return 0
    for part in (4096, 2048, 1024, 512):
        if k > part:
            return part
    return 0


def _split_k(rows: int, *, hc: int = _HC, hidden: int = _HIDDEN, rank: int = _RANK) -> int:
    """The K partition MLX 0.32's dense tensor-unit product uses for
    ``[rows, hc * hidden] @ [hc * hidden, rank]`` (0: one accumulation over all of K).

    READ at v0.32.2, ``mlx/backend/metal/matmul.cpp``: the split product runs
    when K is at least three times the larger of the row and column counts (or
    more than twice it when that is at most 1,024), in partitions of 4,096
    for a K above 4,096 (and the largest power of two below K otherwise).
    A different rule in another MLX is caught by the per-row-count check,
    which turns the lever off; it cannot change an answer.
    """

    return _split_k_for_n(rows, hc * hidden, rank)


def _on_load_read(owner, hyper_input, pending, fold: bool, inline: bool = False):
    """The whole read with no stream-sized temporary: ``(mixed, stream,
    inject)``, or ``(mixed,)`` for a mixer without a combine.  ``fold``: a
    pending write is done inside the reduction.  ``inline``: the reduction is
    done by the product kernel."""

    from mtplx.kernels import hc_prefill

    scale_kernel, down_kernel, mix_kernel = _on_load_kernels()
    hc, hidden, rank = _require_owner_geometry(owner)
    dtype = hyper_input.dtype
    width = hc * hidden
    rows = int(hyper_input.size // width)
    groups = rows * hc
    lead = tuple(hyper_input.shape[:-1])
    template = [("T", dtype), ("HC", hc), ("H", hidden)]
    threads = hc_prefill._norm_tg_threads(hidden)
    has_inject = "block_inject_weight" in owner
    columns = hc if has_inject else 0
    tn = _down_tn(rank, has_inject)
    simdgroups = rank // (16 * tn) + (1 if has_inject else 0)
    down_weight = owner.input_mix_weight_down.weight
    inject_weight = owner.block_inject_weight.weight if has_inject else down_weight
    product = dict(
        template=[*template, ("ND", rank), ("NI", columns), ("PART", _split_k(rows, hc=hc, hidden=hidden, rank=rank)), ("TNF", tn)],
        grid=(32 * simdgroups, (rows + 31) // 32, 1),
        threadgroup=(32 * simdgroups, 1, 1),
    )
    product_shapes = [(*lead, rank), (*lead, hc) if has_inject else (1,)]
    write = pending is not None and fold

    stream = hyper_input
    if pending is not None and not write:
        from mtplx.models import qwen4_exp

        stream = qwen4_exp._hyper_residual_write(hyper_input, *pending)

    if inline:
        inputs = [stream.reshape(rows, width), owner.hc_norm.eps, owner.hc_norm.weight, down_weight, inject_weight, rows]
        shapes = [*product_shapes, (groups,)]
        dtypes = [dtype, dtype, mx.float32]
        if write:
            inputs += [pending[0], pending[1]]
            shapes.append(hyper_input.shape)
            dtypes.append(dtype)
        out = _reduce_down_kernel(write)(inputs=inputs, output_shapes=shapes, output_dtypes=dtypes, **product)
        down, inject_pre, scale = out[0], out[1], out[2]
        if write:
            stream = out[3]
    else:
        scale_template = [*template, ("TG_THREADS", threads)]
        if write:
            scale, stream = _scale_kernel(True)(
                inputs=[hyper_input, owner.hc_norm.eps, pending[0], pending[1]],
                template=scale_template,
                grid=(groups * threads, 1, 1),
                threadgroup=(threads, 1, 1),
                output_shapes=[(groups,), hyper_input.shape],
                output_dtypes=[mx.float32, dtype],
            )
        else:
            (scale,) = scale_kernel(
                inputs=[stream, owner.hc_norm.eps],
                template=scale_template,
                grid=(groups * threads, 1, 1),
                threadgroup=(threads, 1, 1),
                output_shapes=[(groups,)],
                output_dtypes=[mx.float32],
            )
        down, inject_pre = down_kernel(
            inputs=[stream.reshape(rows, width), scale, owner.hc_norm.weight, down_weight, inject_weight, rows],
            output_shapes=product_shapes,
            output_dtypes=[dtype, dtype],
            **product,
        )
    small = nn.silu(down / owner.hc_count)

    sgs = _MIX_SIMDGROUPS
    cols = hidden // 16
    (mixed,) = mix_kernel(
        inputs=[
            small.reshape(rows, rank),
            owner.input_mix_weight_up.weight,
            stream.reshape(rows, width),
            scale,
            owner.hc_norm.weight,
            hc_prefill._sigmoid_table(dtype),
            rows,
        ],
        template=[*template, ("KD", rank), ("SGS", sgs)],
        grid=(((cols + sgs - 1) // sgs) * 32 * sgs, (rows + 31) // 32, 1),
        threadgroup=(32 * sgs, 1, 1),
        output_shapes=[(*lead, hidden)],
        output_dtypes=[dtype],
    )
    if not has_inject:
        return (mixed,)
    inject = 2.0 * mx.sigmoid(inject_pre / owner.hc_count)
    return mixed, stream, inject


def _shipped_read(owner, hyper_input, pending):
    """The shipped stages, as one tuple shaped like ``_on_load_read``'s."""

    from mtplx.kernels import hc_prefill

    hc, hidden, _rank = _require_owner_geometry(owner)
    stream = hyper_input
    if pending is not None:
        from mtplx.models import qwen4_exp

        stream = qwen4_exp._hyper_residual_write(hyper_input, *pending)
    normed = hc_prefill._normalize(stream, owner.hc_norm.weight, owner.hc_norm.eps, hc=hc, hidden=hidden)
    small = nn.silu(owner.input_mix_weight_down(normed) / owner.hc_count)
    mixed = _shipped_mix(owner, small, normed)
    if "block_inject_weight" not in owner:
        return (mixed,)
    inject = 2.0 * mx.sigmoid(owner.block_inject_weight(normed) / owner.hc_count)
    return mixed, stream, inject


# --- first-use checks ---------------------------------------------------------------------------------


def _same_bits(a: mx.array, b: mx.array) -> bool:
    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return False
    return bool(mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item())


def _fail(lever: str, reason: str) -> None:
    _CHECKED[lever] = False
    _STATS["check_failures"] += 1
    print(
        f"[prefill-hc-read] {lever} off: {reason}; the shipped stage runs instead",
        file=sys.stderr,
        flush=True,
    )


def _checked(lever: str, ours_fn, shipped_fn, key=None):
    """The lever's verdict and, on its first call (its first call per ``key``
    when one is given), its checked outputs (a tuple of arrays) or the shipped
    ones when it failed.  One failure turns the lever off for every key."""

    if _CHECKED.get(lever) is False:
        return False, None
    slot = lever if key is None else (lever, key)
    if _CHECKED.get(slot):
        return True, None
    first = not any(k == lever or (isinstance(k, tuple) and k[0] == lever) for k in _CHECKED)
    _STATS["checks"] += 1
    shipped = None
    try:
        shipped = shipped_fn()
        mx.eval(*shipped)
        ours = ours_fn()
        mx.eval(*ours)
        same = all(_same_bits(a, b) for a, b in zip(ours, shipped, strict=True))
    except Exception as exc:  # a compile or dispatch failure on this GPU
        _fail(lever, f"{type(exc).__name__}: {exc}")
        return False, shipped
    if not same:
        _fail(lever, "output differs from the shipped stage, bit for bit, on its first call")
        return False, shipped
    _CHECKED[slot] = True
    if first:
        print(
            f"[prefill-hc-read] {lever} on: its first call equals the shipped stage bit for bit",
            file=sys.stderr,
            flush=True,
        )
    return True, ours


# --- the read -----------------------------------------------------------------------------------------


def _serves(owner, hyper_input, pending) -> bool:
    """The shipped prefill read's own admission (dynamic HC geometry, dtypes,
    dense bf16 mix weights), plus a pending write of the stream's dtype and shape."""

    from mtplx.kernels import hc_prefill

    if not hc_prefill.enabled():
        return False
    geom = _owner_geometry(owner)
    if geom is None:
        return False
    hc, hidden, rank = geom
    width = hc * hidden
    if hc_prefill._geometry(hyper_input.shape, hc, hidden) is None:
        return False
    dtype = hyper_input.dtype
    if dtype not in SUPPORTED_STREAM_DTYPES or not mx.metal.is_available() or mx.default_device() != mx.gpu:
        return False
    norm = owner.hc_norm
    if norm.weight.dtype != dtype or norm.weight.shape != (width,) or norm.group_size != hidden:
        return False
    projections = [
        (owner.input_mix_weight_down, (rank, width)),
        (owner.input_mix_weight_up, (width, rank)),
    ]
    if "block_inject_weight" in owner:
        projections.append((owner.block_inject_weight, (hc, width)))
    for proj, shape in projections:
        if hasattr(proj, "scales") or getattr(proj, "bias", None) is not None:
            return False
        if proj.weight.dtype != dtype or proj.weight.shape != shape:
            return False
    if pending is not None:
        block_out, inject = pending
        lead = tuple(hyper_input.shape[:-1])
        if block_out.dtype != dtype or inject.dtype != dtype:
            return False
        if tuple(block_out.shape) != lead + (hidden,) or tuple(inject.shape) != lead + (hc,):
            return False
    return True


def _prefill_forward() -> bool:
    from mtplx.attention_context import current_attention_phase
    from mtplx.compile_state import in_compiled_step_body

    return current_attention_phase() == "prefill" and not in_compiled_step_body()


def switch_read(owner, hyper_input, pending=None):
    """The model's call site: what ``GatedResidual.__call__`` returns for a
    prefill-width read (``(mixed, stream, inject)``, or ``mixed`` for a mixer
    without a combine), or None when the shipped path must run (every switch
    unset, another phase, shape, dtype or GPU)."""

    fold = write_fold_enabled()
    fuse = mix_fused_enabled()
    on_load = norm_on_load_enabled()
    inline = reduce_in_product_enabled()
    one = one_pass_enabled()
    if not (fold or fuse or on_load or inline or one) or not _prefill_forward():
        return None
    if not _serves(owner, hyper_input, pending):
        return None
    from mtplx.kernels import hc_prefill

    hc, hidden, rank = _require_owner_geometry(owner)
    width = hc * hidden
    rows = int(hyper_input.size // width)
    has_inject = "block_inject_weight" in owner
    tensor_units = nax_detect.nax_available()
    fold = (
        fold
        and pending is not None
        and _write_fold_supported(hc, hidden)
        and _CHECKED.get("write_fold") is not False
        and _write_norm_kernel() is not None
    )
    fuse = (
        fuse
        and tensor_units
        and _mix_fused_supported(hc, hidden, rank)
        and _CHECKED.get("mix_fused") is not False
        and _mix_kernel() is not None
    )
    # The read without ``normed``: as one kernel when that switch is set and
    # still proven; else with its reduction inside the product kernel; else
    # with the reduction as a kernel of its own.
    split_agrees = (not has_inject) or (_split_k_for_n(rows, width, rank) == _split_k_for_n(rows, width, hc))
    lean = None
    if tensor_units and split_agrees and _on_load_kernels() is not None:
        if (
            one
            and _one_pass_supported(hc, hidden, rank, has_inject)
            and _CHECKED.get("one_pass") is not False
            and _one_pass_kernel(False) is not None
        ):
            lean = "one_pass"
        elif (
            inline
            and _reduce_in_product_supported(hc, hidden, rank, has_inject)
            and _CHECKED.get("reduce_in_product") is not False
            and _reduce_down_kernel(False) is not None
        ):
            lean = "reduce_in_product"
        elif (
            on_load
            and _norm_on_load_supported(hc, hidden, rank, has_inject)
            and _CHECKED.get("norm_on_load") is not False
        ):
            lean = "norm_on_load"
    if not (fold or fuse or lean):
        if any(_CHECKED.get(lever) is False for lever in _LEVERS):
            _STATS["fallbacks"] += 1
        return None
    _STATS["reads"] += 1

    if lean:
        # Proven against the shipped stages once per geometry, row count, write
        # and inject product.
        reduces = lean == "reduce_in_product"
        if lean == "one_pass":
            folded = fold and _one_pass_kernel(True) is not None

            def ours():
                return _one_pass_read(owner, hyper_input, pending, folded)
        else:
            folded = fold and (_reduce_down_kernel(True) if reduces else _scale_kernel(True)) is not None

            def ours():
                return _on_load_read(owner, hyper_input, pending, folded, reduces)

        passed, first = _checked(
            lean,
            ours,
            lambda: _shipped_read(owner, hyper_input, pending),
            key=(hc, hidden, rank, rows, pending is not None, folded, has_inject, hyper_input.dtype),
        )
        if passed:
            out = first if first is not None else ours()
            _STATS[lean] += 1
            if folded:
                _STATS["write_folded"] += 1
            return out[0] if len(out) == 1 else out
        _STATS["fallbacks"] += 1
        if first is not None:
            return first[0] if len(first) == 1 else first
        if not (fold or fuse):
            return None

    stream = hyper_input
    normed = None
    if fold:
        block_out, inject_in = pending
        passed, first = _checked(
            "write_fold",
            lambda: _folded_write_norm(owner, hyper_input, block_out, inject_in),
            lambda: _shipped_write_norm(owner, hyper_input, block_out, inject_in),
            key=(hc, hidden, hyper_input.dtype),
        )
        if first is not None:
            stream, normed = first
        elif passed:
            stream, normed = _folded_write_norm(owner, hyper_input, block_out, inject_in)
        if passed:
            _STATS["write_folded"] += 1
        else:
            _STATS["fallbacks"] += 1
    if normed is None:
        if pending is not None:
            from mtplx.models import qwen4_exp

            stream = qwen4_exp._hyper_residual_write(hyper_input, *pending)
        normed = hc_prefill._normalize(stream, owner.hc_norm.weight, owner.hc_norm.eps, hc=hc, hidden=hidden)

    small = nn.silu(owner.input_mix_weight_down(normed) / owner.hc_count)
    mixed = None
    if fuse:
        passed, first = _checked(
            "mix_fused",
            lambda: (_fused_mix(owner, small, normed),),
            lambda: (_shipped_mix(owner, small, normed),),
            key=(hc, hidden, rank, hyper_input.dtype),
        )
        if first is not None:
            (mixed,) = first
        elif passed:
            mixed = _fused_mix(owner, small, normed)
        if passed:
            _STATS["mix_fused"] += 1
        else:
            _STATS["fallbacks"] += 1
    if mixed is None:
        mixed = _shipped_mix(owner, small, normed)

    if not has_inject:
        return mixed
    inject = 2.0 * mx.sigmoid(owner.block_inject_weight(normed) / owner.hc_count)
    return mixed, stream, inject
