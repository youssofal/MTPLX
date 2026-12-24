"""The fixed QSA bank's pooled-key row at verify widths, in one kernel.

Each verify, every QSA layer's indexer brings its pooled-key bank up to date
(``QSAIndexer._extend_pooled_fixed``): the block that may have just completed
is averaged over its ``ratio`` raw keys, RMS-normed with ``k_layernorm``,
rotated at the block's first position, and written into the bank if it really
completed. Inside a compiled verify body the stock spelling is about sixteen
graph nodes around the one bank write (two dynamic slices, the float32 cast,
the column sum, the mean, the norm, the position arithmetic, the rotary table's
multiply, cos and sin, the two rotation halves, the concatenation and the
select), in each of Flash-Next's 12 QSA layers. ``pooled_row`` computes the row
the bank write stores in one dispatch; the write itself stays the stock
``mx.slice_update``.

EXACTNESS. The kernel repeats the stock arithmetic in its order:

* the block's raw keys summed per value in float32, as the library's small
  column reduce sums them (from +0, rows in order; a split-row spelling is kept
  for the probe to choose), times ``1 / ratio`` (a power of two, exact), cast
  to the element type;
* the RMS norm as the library's single-row kernel does it for a 128-value row:
  32 lanes of four consecutive values, squares summed in order, a ``simd_sum``,
  a second ``simd_sum`` over the one partial, IEEE division by the width,
  precise ``rsqrt``, the cast to the element type before the weight multiply;
* the rotation at ``float(start + delta) * inv_freq``, precise ``cos`` and
  ``sin`` (the library's standalone kernels), the amplitude multiply when it is
  not 1, and each half's two products and sum spelled as the compiled graph's
  fused kernel evaluates them (``ROTATIONS``: separate products, or a fused
  multiply-add on either product); install picks the spelling that matches;
* the select: the new row where the block completed, else the bank's own row.

``install`` compares the kernel with the stock update compiled on this GPU,
bank for bank, as stored bits, on several positions (inside a block, on block
boundaries, both select outcomes, with and without a rotary delta), before the
first verify trace; a difference or a build failure leaves the stock update
serving with a printed reason.

Rollback: ``MTPLX_QWEN4_QSA_POOLED_ROW=0`` keeps the stock update.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Iterable, Optional

import mlx.core as mx
import numpy as np

from mtplx.float32_operand import float32_operand

ENV = "MTPLX_QWEN4_QSA_POOLED_ROW"

#: The row width the single-row norm spelling covers: 32 lanes of 4 values.
HEAD_DIM = 128
_LANES = 32
MAX_BATCH = 64
_MAX_METAL_GRID_TGS = 65_535

#: How the compiled graph's fused rotation kernel may evaluate
#: ``a * c + b * s`` (a, b the rotated values in float32, c, s the table):
ROTATIONS = {
    0: "two products, then the sum",
    1: "fused multiply-add on the cos product",
    2: "fused multiply-add on the sin product",
}
#: How the library's column reduce may sum the block's rows.
SUMS = {0: "rows in order from +0", 1: "even and odd rows apart, then combined"}

_STATE: dict[str, Any] = {
    "installed": False,
    "disabled_reason": None,
    "geometry": None,
    "spelling": None,
    "batched_installed": False,
    "batched_disabled_reason": None,
    "batched_spelling": None,
    "probing": False,
}
_COUNTS: dict[str, int] = {"installs": 0, "probe_cases": 0, "probe_failures": 0, "traces": 0}
_ENGAGED: set[str] = set()


_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const int b = int(threadgroup_position_in_grid.y);
    threadgroup T normed_row[D];
    const int block_index = block[0];
    // The bank's capacity is read from its shape, so one build serves every
    // bank size.  When NUM_BLOCKS > 1, one simdgroup per y-group covers each
    // consecutive slot starting at clamp(block_index, 0, cap - NUM_BLOCKS).
    const int cap = int(pooled_shape[1]);
    const int base = max(0, min(block_index, cap - NUM_BLOCKS));
    const int blk = base + b;
    const int start = blk * RATIO;

    // The block's mean, per value, then its sum of squares in lane order.
    T cand[4];
    float squares = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
#if POOL_SUM == 1
        float even = 0.0f;
        float odd = 0.0f;
        for (int r = 0; r < RATIO; r += 2) {
            even = float(raw[(size_t)(start + r) * D + d]) + even;
            odd = float(raw[(size_t)(start + r + 1) * D + d]) + odd;
        }
        const float sum = odd + even;
#else
        float sum = 0.0f;
        for (int r = 0; r < RATIO; ++r) {
            sum = float(raw[(size_t)(start + r) * D + d]) + sum;
        }
#endif
        cand[i] = static_cast<T>(sum * MEAN_SCALE);
        const float f = float(cand[i]);
        squares += f * f;
    }
    // One simdgroup covers the row: its sum, then the sum of that one partial
    // with the idle partial slots (+0).
    const float first = simd_sum(squares);
    const float total = simd_sum(lane == 0 ? first : 0.0f);
    const float inv = metal::precise::rsqrt(metal::precise::divide(total, float(D)) + NORM_EPS);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const T unit = static_cast<T>(float(cand[i]) * inv);
        normed_row[d] = gamma[d] * unit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float position = float(start + delta[0]);
    const int eff_idx = (blk == cap - 1) ? max(block_index, blk) : blk;
    const bool completed = (eff_idx >= block_index) && (nb_total[0] > eff_idx);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        T value = normed_row[d];
        if (d < 2u * HALF) {
            const uint j = d < HALF ? d : d - HALF;
            const float angle = position * inv_freq[j];
#if POOL_AMP
            const float c = metal::precise::cos(angle) * amp[0];
            const float s = metal::precise::sin(angle) * amp[0];
#else
            const float c = metal::precise::cos(angle);
            const float s = metal::precise::sin(angle);
#endif
            // First half: x1 * cos + (-x2) * sin; second: x2 * cos + x1 * sin.
            const float a = float(normed_row[d]);
            const float b_val = d < HALF ? float(-normed_row[d + HALF]) : float(normed_row[j]);
#if POOL_ROTATION == 1
            const float rotated = metal::fma(a, c, b_val * s);
#elif POOL_ROTATION == 2
            const float rotated = metal::fma(b_val, s, a * c);
#else
            const float cos_part = a * c;
            const float sin_part = b_val * s;
            const float rotated = cos_part + sin_part;
#endif
            value = static_cast<T>(rotated);
        }
        row[(size_t)b * D + d] = completed ? value : pooled[(size_t)blk * D + d];
    }
"""


#: Launch cut ``qsa_pooled_inplace``: the row(s) of block(s) known at trace time
#: to complete (every block a window of ``num_blocks * ratio`` rows fills).
#: The select always takes the new row there, so this form does not read the
#: bank at all: no old row, and the capacity comes as a scalar.  The bank then
#: has one reader in the step, its own ``slice_update``, and MLX writes the
#: row(s) into it in place instead of copying the whole bank first (it does not
#: write into a buffer an earlier launch of the same command buffer read).
#: Each edit must apply exactly once.
_ALWAYS_EDITS = (
    (
        "const int cap = int(pooled_shape[1]);",
        "const int cap = capacity[0];",
    ),
    (
        "    const int eff_idx = (blk == cap - 1) ? max(block_index, blk) : blk;\n"
        "    const bool completed = (eff_idx >= block_index) && (nb_total[0] > eff_idx);\n",
        "",
    ),
    (
        "row[(size_t)b * D + d] = completed ? value : pooled[(size_t)blk * D + d];",
        "row[(size_t)b * D + d] = value;",
    ),
)


def _always_source() -> str:
    source = _SOURCE
    for before, after in _ALWAYS_EDITS:
        if source.count(before) != 1:
            raise RuntimeError("qsa pooled row: an in-place edit no longer applies once")
        source = source.replace(before, after)
    return source


_BATCHED_SOURCE = r"""
    const uint lane = thread_position_in_threadgroup.x;
    const uint b = threadgroup_position_in_grid.y;
    threadgroup T normed_row[D];
    const int blk = block[(size_t)b * (size_t)block_strides[0]];
    const int start = blk * RATIO;
    const int raw_cap = int(raw_shape[1]);
    const int safe_start = max(0, min(start, max(0, raw_cap - RATIO)));
    const size_t raw_b_off = (size_t)b * (size_t)raw_strides[0];
    const size_t raw_t_stride = (size_t)raw_strides[1];
    const size_t raw_d_stride = (size_t)raw_strides[2];
    const size_t gamma_stride = (size_t)gamma_strides[0];
    const size_t freq_stride = (size_t)inv_freq_strides[0];

    // The block's mean, per value, then its sum of squares in lane order.
    T cand[4];
    float squares = 0.0f;
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const size_t d_off = (size_t)d * raw_d_stride;
#if POOL_SUM == 1
        float even = 0.0f;
        float odd = 0.0f;
        for (int r = 0; r < RATIO; r += 2) {
            even = float(raw[raw_b_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + even;
            odd = float(raw[raw_b_off + (size_t)(safe_start + r + 1) * raw_t_stride + d_off]) + odd;
        }
        const float sum = odd + even;
#else
        float sum = 0.0f;
        for (int r = 0; r < RATIO; ++r) {
            sum = float(raw[raw_b_off + (size_t)(safe_start + r) * raw_t_stride + d_off]) + sum;
        }
#endif
        cand[i] = static_cast<T>(sum * MEAN_SCALE);
        const float f = float(cand[i]);
        squares += f * f;
    }
    const float first = simd_sum(squares);
    const float total = simd_sum(lane == 0 ? first : 0.0f);
    const float inv = metal::precise::rsqrt(metal::precise::divide(total, float(D)) + NORM_EPS);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        const T unit = static_cast<T>(float(cand[i]) * inv);
        normed_row[d] = gamma[(size_t)d * gamma_stride] * unit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if POOL_DELTA
    const int pos_i = start + delta[(size_t)b * (size_t)delta_strides[0]];
#else
    const int pos_i = start;
#endif
    const float position = float(pos_i);
    for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        T value = normed_row[d];
        if (d < 2u * HALF) {
            const uint j = d < HALF ? d : d - HALF;
            const float angle = position * inv_freq[(size_t)j * freq_stride];
#if POOL_AMP
            const float c = metal::precise::cos(angle) * amp[0];
            const float s = metal::precise::sin(angle) * amp[0];
#else
            const float c = metal::precise::cos(angle);
            const float s = metal::precise::sin(angle);
#endif
            const float a = float(normed_row[d]);
            const float b_val = d < HALF ? float(-normed_row[d + HALF]) : float(normed_row[j]);
#if POOL_ROTATION == 1
            const float rotated = metal::fma(a, c, b_val * s);
#elif POOL_ROTATION == 2
            const float rotated = metal::fma(b_val, s, a * c);
#else
            const float cos_part = a * c;
            const float sin_part = b_val * s;
            const float rotated = cos_part + sin_part;
#endif
            value = static_cast<T>(rotated);
        }
        row[(size_t)b * (size_t)D + (size_t)d] = value;
    }
"""


def batched_dispatch_geometry(
    batch_size: int,
    head_dim: int,
    half: int,
    ratio: int,
) -> dict[str, Any]:
    """Pure-CPU dispatch geometry and Apple Silicon safety check (M1 to M5)."""

    from mtplx.backends.fences import M1_MAX_THREADS_PER_THREADGROUP

    b = int(batch_size)
    d = int(head_dim)
    h = int(half)
    r = int(ratio)
    sram_bytes = max(0, d) * 2
    within_metal_grid = 1 <= b <= _MAX_METAL_GRID_TGS
    m1_to_m5_safe = _LANES <= M1_MAX_THREADS_PER_THREADGROUP and sram_bytes <= 32 * 1024
    supported = (
        1 <= b <= MAX_BATCH
        and d == HEAD_DIM
        and r in (2, 4, 8)
        and 0 < 2 * h <= d
        and within_metal_grid
        and m1_to_m5_safe
    )
    return {
        "batch_size": b,
        "head_dim": d,
        "half": h,
        "ratio": r,
        "threads_per_tg": _LANES,
        "grid": (_LANES, max(0, b), 1),
        "threadgroup": (_LANES, 1, 1),
        "sram_bytes": sram_bytes,
        "within_metal_grid_limit": within_metal_grid,
        "m1_to_m5_safe": m1_to_m5_safe,
        "supported": supported,
    }


@lru_cache(maxsize=None)
def _batched_kernel(
    dtype_name: str,
    head_dim: int,
    half: int,
    ratio: int,
    eps: float,
    amp: bool,
    has_delta: bool,
    sum_spelling: int,
    rotation: int,
):
    header = (
        f"#define D {int(head_dim)}u\n"
        f"#define HALF {int(half)}u\n"
        f"#define RATIO {int(ratio)}\n"
        f"#define MEAN_SCALE {1.0 / int(ratio)!r}f\n"
        f"#define NORM_EPS {float(np.float32(eps))!r}f\n"
        f"#define POOL_AMP {1 if amp else 0}\n"
        f"#define POOL_DELTA {1 if has_delta else 0}\n"
        f"#define POOL_SUM {int(sum_spelling)}\n"
        f"#define POOL_ROTATION {int(rotation)}\n"
    )
    inputs = ["raw", "block", "gamma", "inv_freq"]
    if has_delta:
        inputs.append("delta")
    if amp:
        inputs.append("amp")
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_pooled_row_batched_{dtype_name}_d{head_dim}_h{half}_r{ratio}"
            f"_s{sum_spelling}_o{rotation}{'_d' if has_delta else ''}{'_amp' if amp else ''}"
        ),
        input_names=inputs,
        output_names=["row"],
        header=header,
        source=_BATCHED_SOURCE,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _kernel(
    dtype_name: str,
    head_dim: int,
    half: int,
    ratio: int,
    eps: float,
    amp: bool,
    sum_spelling: int,
    rotation: int,
    always: bool = False,
    num_blocks: int = 1,
):
    nb = max(1, int(num_blocks))
    header = (
        f"#define D {int(head_dim)}u\n"
        f"#define HALF {int(half)}u\n"
        f"#define RATIO {int(ratio)}\n"
        f"#define NUM_BLOCKS {nb}\n"
        f"#define MEAN_SCALE {1.0 / int(ratio)!r}f\n"
        f"#define NORM_EPS {float(np.float32(eps))!r}f\n"
        f"#define POOL_AMP {1 if amp else 0}\n"
        f"#define POOL_SUM {int(sum_spelling)}\n"
        f"#define POOL_ROTATION {int(rotation)}\n"
    )
    if always:
        inputs = ["raw", "capacity", "block", "delta", "gamma", "inv_freq"]
    else:
        inputs = ["raw", "pooled", "block", "nb_total", "delta", "gamma", "inv_freq"]
    if amp:
        inputs.append("amp")
    blk_tag = f"_b{nb}" if nb > 1 else ""
    return mx.fast.metal_kernel(
        name=(
            f"mtplx_qsa_pooled_row_{dtype_name}_d{head_dim}_h{half}_r{ratio}"
            f"_s{sum_spelling}_o{rotation}{'_amp' if amp else ''}{'_w' if always else ''}{blk_tag}"
        ),
        input_names=inputs,
        output_names=["row"],
        header=header,
        source=_always_source() if always else _SOURCE,
        ensure_row_contiguous=True,
    )


def _scalar_int32(value: Any) -> mx.array:
    array = value if isinstance(value, mx.array) else mx.array(int(value), dtype=mx.int32)
    if array.dtype != mx.int32:
        array = array.astype(mx.int32)
    return array.reshape((1,))


def pooled_row(
    raw_keys: mx.array,
    pooled: mx.array,
    block: Any,
    nb_total: Any,
    delta: Any,
    gamma: mx.array,
    inv_freq: mx.array,
    *,
    ratio: int,
    eps: float,
    amplitude: float = 1.0,
    spelling: Optional[tuple[int, int]] = None,
    always: bool = False,
    num_blocks: int = 1,
) -> mx.array:
    """The ``[1, num_blocks, head_dim]`` row slice the stock update writes at
    ``max(0, min(block, capacity - num_blocks))``: each pooled, normed, rotated
    block when completed, else the bank's own row there.

    ``always`` is for blocks the caller knows all complete
    (``nb_total >= block + num_blocks`` for every offset): the same rows,
    computed without reading ``pooled``, whose shape and dtype are all that is
    used of it.
    """

    if spelling is None:
        spelling = _STATE["spelling"] or (0, 0)
    nb = max(1, int(num_blocks))
    head_dim = int(pooled.shape[-1])
    half = int(inv_freq.shape[-1])
    amp = float(amplitude) != 1.0
    kernel = _kernel(
        str(pooled.dtype).split(".")[-1], head_dim, half, int(ratio),
        float(eps), amp, int(spelling[0]), int(spelling[1]), bool(always), nb,
    )
    frequencies = inv_freq.astype(mx.float32) if inv_freq.dtype != mx.float32 else inv_freq
    if always:
        inputs = [
            raw_keys,
            _scalar_int32(int(pooled.shape[1])),
            _scalar_int32(block),
            _scalar_int32(0 if delta is None else delta),
            gamma,
            frequencies,
        ]
    else:
        inputs = [
            raw_keys,
            pooled,
            _scalar_int32(block),
            _scalar_int32(nb_total),
            _scalar_int32(0 if delta is None else delta),
            gamma,
            frequencies,
        ]
    if amp:
        inputs.append(float32_operand(float(amplitude)))
    (row,) = kernel(
        inputs=inputs,
        template=[("T", pooled.dtype)],
        grid=(_LANES, nb, 1),
        threadgroup=(_LANES, 1, 1),
        output_shapes=[(1, nb, head_dim)],
        output_dtypes=[pooled.dtype],
    )
    return row


def pooled_row_batched(
    raw_keys: mx.array,
    block: mx.array,
    delta: Optional[mx.array],
    gamma: mx.array,
    inv_freq: mx.array,
    *,
    ratio: int,
    eps: float,
    amplitude: float = 1.0,
    spelling: Optional[tuple[int, int]] = None,
) -> mx.array:
    """Fused batched pooled-key row ``[B, head_dim]`` for ``_GraphCache.compiled_pool``.

    Computes the mean over each stream's ``ratio`` raw keys at ``block[b] * ratio``,
    applies ``k_layernorm`` and partial RoPE (with optional per-stream ``delta[b]``
    read in place even when strided, e.g. ``cursor[:, 3]``), in one launch without
    reading the pooled bank.
    """

    if raw_keys.ndim != 3:
        raise ValueError(f"pooled_row_batched expects 3D raw_keys [B, T, D], got {raw_keys.shape}")
    batch = int(raw_keys.shape[0])
    head_dim = int(raw_keys.shape[2])
    half = int(inv_freq.shape[-1])
    r = int(ratio)
    geom = batched_dispatch_geometry(batch, head_dim, half, r)
    if not geom["supported"]:
        raise ValueError(f"unsupported batched qsa_pooled_row geometry: {geom}")
    if int(raw_keys.shape[1]) < r:
        raise ValueError(f"raw_keys length {raw_keys.shape[1]} < ratio {r}")
    if block.ndim != 1 or int(block.shape[0]) != batch:
        raise ValueError(f"block must have shape ({batch},), got {block.shape}")
    has_delta = delta is not None
    if has_delta and (delta.ndim != 1 or int(delta.shape[0]) != batch):
        raise ValueError(f"delta must have shape ({batch},), got {delta.shape}")
    if spelling is None:
        spelling = _STATE["batched_spelling"] or _STATE["spelling"] or (0, 0)
    amp = float(amplitude) != 1.0
    kernel = _batched_kernel(
        str(raw_keys.dtype).split(".")[-1],
        head_dim,
        half,
        r,
        float(eps),
        amp,
        has_delta,
        int(spelling[0]),
        int(spelling[1]),
    )
    blk_arr = block if block.dtype == mx.int32 else block.astype(mx.int32)
    frequencies = inv_freq.astype(mx.float32) if inv_freq.dtype != mx.float32 else inv_freq
    inputs = [raw_keys, blk_arr, gamma, frequencies]
    if has_delta:
        delta_arr = delta if delta.dtype == mx.int32 else delta.astype(mx.int32)
        inputs.append(delta_arr)
    if amp:
        inputs.append(float32_operand(float(amplitude)))
    (row,) = kernel(
        inputs=inputs,
        template=[("T", raw_keys.dtype)],
        grid=(_LANES, batch, 1),
        threadgroup=(_LANES, 1, 1),
        output_shapes=[(batch, head_dim)],
        output_dtypes=[raw_keys.dtype],
    )
    return row


def switched_on() -> bool:
    raw = (os.environ.get(ENV) or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _geometry(indexer: Any, dtype) -> Optional[tuple]:
    try:
        norm = indexer.k_layernorm
        return (
            int(indexer.head_dim),
            int(indexer.ratio),
            int(indexer._inv_freq.shape[-1]),
            float(np.float32(norm.eps)),
            float(indexer._rope_attention_scaling),
            str(norm.weight.dtype),
            str(dtype),
        )
    except (AttributeError, TypeError, ValueError, IndexError):
        return None


def serves(indexer: Any, pooled: mx.array, raw_keys: mx.array) -> bool:
    """True when ``install`` proved the row for this indexer and bank dtype."""

    if not _STATE["installed"]:
        return False
    if pooled.dtype != raw_keys.dtype or int(raw_keys.shape[1]) < int(pooled.shape[1]) * int(indexer.ratio):
        return False
    return _geometry(indexer, pooled.dtype) == _STATE["geometry"]


def serves_batched(indexer: Any, pooled: mx.array, raw_keys: mx.array) -> bool:
    """True when ``install`` proved the batched row for this indexer and bank layout."""

    if not _STATE["batched_installed"] or _STATE["batched_spelling"] is None:
        return False
    if raw_keys.ndim != 3 or pooled.ndim != 3:
        return False
    batch = int(raw_keys.shape[0])
    if batch != int(pooled.shape[0]) or not (1 <= batch <= MAX_BATCH):
        return False
    ratio = int(indexer.ratio)
    if pooled.dtype != raw_keys.dtype or int(raw_keys.shape[1]) < max(ratio, int(pooled.shape[1]) * ratio):
        return False
    return _geometry(indexer, pooled.dtype) == _STATE["geometry"]


def note_engaged(lane: str = "fixed bank") -> None:
    """Counts traced rows; the first leaves one log line (never the probe's)."""

    if _STATE["probing"]:
        return
    _COUNTS["traces"] += 1
    if lane not in _ENGAGED:
        _ENGAGED.add(lane)
        if lane == "fixed bank":
            print(
                "[mtplx] QSA pooled-key row engaged in a compiled verify trace "
                "(one dispatch before the bank write)",
                flush=True,
            )
        else:
            print(
                f"[mtplx] QSA pooled-key row engaged in {lane} "
                "(one dispatch before the bank write)",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Install: the first-use canary
# ---------------------------------------------------------------------------


class _ProbeBank:
    fixed_capacity = True

    def __init__(self, raw_keys, pooled, offset, rows, delta):
        self.raw_keys = raw_keys
        self.pooled = pooled
        self.offset = offset
        self._last_write_rows = rows
        self.rope_delta = delta


def _probe_update(
    indexer: Any,
    raw_keys,
    pooled,
    offset,
    total,
    rows,
    delta,
    *,
    compiled_cache: Optional[dict[tuple[int, Any], Any]] = None,
) -> mx.array:
    from mtplx.compile_state import compiled_step_body

    cache_key = (int(rows), delta)
    fn = compiled_cache.get(cache_key) if compiled_cache is not None else None
    if fn is None:
        def update(raw_keys, pooled, offset, total):
            bank = _ProbeBank(raw_keys, pooled, offset, rows, delta)
            out = indexer._extend_pooled_fixed(bank, total)
            if bank.pooled is not out:
                raise RuntimeError("_extend_pooled_fixed did not update cache.pooled")
            return bank.pooled

        fn = mx.compile(update)
        if compiled_cache is not None:
            compiled_cache[cache_key] = fn

    with compiled_step_body():
        return fn(raw_keys, pooled, offset, total)


def _bits(a: mx.array) -> np.ndarray:
    if a.dtype in (mx.bfloat16, mx.float16):
        return np.array(mx.view(a, mx.uint16))
    return np.array(a).view(np.uint8)


def _probe_cases(indexer: Any, dtype, seed: int):
    """Banks and positions: single-row select outcomes plus multi-block verify
    widths M=4, 8, 12, 16 across all ``offset % ratio`` phases and bank-tail
    boundaries, partial multi-block windows, with and without a rotary delta;
    values with a wide exponent range."""

    head_dim, ratio = int(indexer.head_dim), int(indexer.ratio)
    blocks = 96
    keys = mx.random.split(mx.random.key(seed), 3)
    raw = (
        mx.random.normal((1, blocks * ratio, head_dim), key=keys[0])
        * mx.exp(1.5 * mx.random.normal((1, blocks * ratio, head_dim), key=keys[1]))
    ).astype(dtype)
    pooled = mx.random.normal((1, blocks, head_dim), key=keys[2]).astype(dtype)
    mx.eval(raw, pooled)
    pairs: list[tuple[int, int]] = [
        (37 * ratio + 1, 1),
        (40 * ratio - 1, 1),
    ]
    for width in (4, 8, 12, 16):
        base_blk = 40 + width
        for phase in range(ratio):
            pairs.append((base_blk * ratio + phase, width))
        pairs.append((blocks * ratio - width, width))
    # Partial multi-block width (max_new > rows // ratio, exercises always=False).
    if ratio >= 2:
        partial = ratio + max(1, ratio // 2)
        pairs.append((51 * ratio, partial))
        pairs.append((51 * ratio + (ratio - 1), partial))
    cases = []
    for offset, rows in pairs:
        for delta in (None, 7):
            cases.append((raw, pooled, offset, rows, delta))
    return cases


def install(model: Any, *, dtype=None) -> dict:
    """Prove the row on this GPU against the stock update, then enable it.

    ``dtype`` is the banks' dtype (default: the indexer's key-norm weight
    dtype, which is the model's activation dtype); banks of another dtype keep
    the stock update.
    """

    reset_state()
    _COUNTS["installs"] += 1
    report: dict[str, Any] = {}

    def _off(reason: str, *, failure: bool = False) -> dict:
        _STATE["disabled_reason"] = reason
        if failure:
            _COUNTS["probe_failures"] += 1
        print(f"[mtplx] QSA pooled-key row off: {reason}; the stock update serves", flush=True)
        report.update(engagement())
        return report

    if not switched_on():
        return _off(f"{ENV}=0")
    if not mx.metal.is_available():
        return _off("no Metal GPU")
    indexer = None
    for layer in list(getattr(model, "layers", ()) or ()):
        candidate = getattr(getattr(layer, "self_attn", None), "indexer", None)
        if candidate is not None:
            indexer = candidate
            break
    if indexer is None:
        return _off("the model has no QSA indexer")
    if dtype is None:
        dtype = getattr(getattr(getattr(indexer, "k_layernorm", None), "weight", None), "dtype", None)
    if dtype not in (mx.bfloat16, mx.float16):
        return _off(f"bank dtype {dtype} is not bfloat16 or float16")
    geometry = _geometry(indexer, dtype)
    if geometry is None:
        return _off("unreadable QSA indexer geometry")
    head_dim, ratio, half = geometry[0], geometry[1], geometry[2]
    if geometry[5] != str(dtype):
        return _off(f"key-norm weight dtype {geometry[5]} differs from the bank dtype {dtype}")
    if head_dim != HEAD_DIM or ratio not in (2, 4, 8) or not 0 < 2 * half <= head_dim:
        return _off(f"geometry head_dim={head_dim}, ratio={ratio}, rotary half={half} is not the one the row covers")

    # Stage 1, a float32 twin of the indexer: at float32 the spellings part
    # on a large share of values (at bfloat16 the final cast hides most of
    # them), so this stage decides which ones the compiled update uses.
    # Stage 2 proves the chosen spelling at the bank dtype.
    twin = _float32_twin(indexer)
    stages = (
        ("float32", twin, mx.float32, _geometry(twin, mx.float32)),
        (str(dtype).split(".")[-1], indexer, dtype, geometry),
    )
    # In the order they are likely: the search ends at the first that matches, and every
    # other one would cost a first start sixteen more kernels.
    candidates = [(s, r) for s in SUMS for r in ROTATIONS]
    differing: dict[tuple[int, int], int] = {}
    stage_case_counts: list[int] = []
    for stage, owner, stage_dtype, stage_geometry in stages:
        cases = _probe_cases(owner, stage_dtype, 20260929)
        stage_case_counts.append(len(cases))
        wants = []
        stock_cache: dict[tuple[int, Any], Any] = {}
        try:
            _STATE.update(installed=False, geometry=stage_geometry)
            for raw, pooled, offset, rows, delta in cases:
                off = mx.array(offset, dtype=mx.int32)
                tot = mx.array(offset + rows, dtype=mx.int32)
                want = _probe_update(
                    owner, raw, pooled, off, tot, rows, delta, compiled_cache=stock_cache
                )
                mx.eval(want)
                wants.append(_bits(want))
        except Exception as exc:  # the stock update itself failed: leave it alone
            _STATE.update(geometry=None)
            return _off(f"stock update probe ({stage}): {type(exc).__name__}: {exc}", failure=True)
        matching = []
        for spelling in candidates:
            _STATE.update(spelling=spelling, installed=True, probing=True)
            fused_cache: dict[tuple[int, Any], Any] = {}
            wrong = 0
            try:
                for (raw, pooled, offset, rows, delta), want in zip(cases, wants):
                    _COUNTS["probe_cases"] += 1
                    off = mx.array(offset, dtype=mx.int32)
                    tot = mx.array(offset + rows, dtype=mx.int32)
                    got = _probe_update(
                        owner, raw, pooled, off, tot, rows, delta, compiled_cache=fused_cache
                    )
                    mx.eval(got)
                    wrong += int(np.count_nonzero(_bits(got) != want))
            except Exception as exc:  # a build failure or a refused dispatch
                _STATE.update(installed=False, probing=False, spelling=None, geometry=None)
                return _off(f"{type(exc).__name__}: {exc}", failure=True)
            finally:
                _STATE.update(probing=False, installed=False)
            if stage == "float32":
                differing[spelling] = wrong
            if wrong == 0:
                matching.append(spelling)
                break
        if not matching:
            _STATE.update(spelling=None, geometry=None)
            return _off(
                f"no sum and rotation spelling reproduces the stock pooled-key update at {stage}",
                failure=True,
            )
        candidates = matching

    chosen = candidates[0]
    _STATE.update(installed=True, spelling=chosen, geometry=geometry, disabled_reason=None)
    report["float32_differing_values"] = {f"{s}/{r}": n for (s, r), n in differing.items()}
    others = [n for spelling, n in differing.items() if spelling != chosen]
    refused = f"; {len(others)} spellings before it differ on {min(others)} to {max(others)} float32 values" if others else ""
    n_f32, n_bank = stage_case_counts[0], stage_case_counts[1]
    print(
        f"[mtplx] QSA pooled-key row on: {n_f32} float32 and {n_bank} {stages[1][0]} probe cases bit-equal to the "
        f"compiled stock update (sum {SUMS[chosen[0]]}, rotation {ROTATIONS[chosen[1]]}{refused})",
        flush=True,
    )
    _install_batched(stages, chosen)
    report.update(engagement())
    return report


def _batched_probe_cases(indexer: Any, dtype, seed: int):
    """Batched banks and ragged block indices (B=1, B=4) with None and strided delta."""

    head_dim, ratio = int(indexer.head_dim), int(indexer.ratio)
    blocks = 64
    cases = []
    for batch, blk_vals, delta_vals in (
        (1, [0], [0]),
        (1, [blocks - 1], [7]),
        (4, [0, 17, 39, blocks - 1], [0, 7, -12, 19]),
        (4, [5, 5, 62, 1], [3, 0, -4, 11]),
    ):
        keys = mx.random.split(mx.random.key(seed + batch * 97 + blk_vals[0]), 2)
        raw = (
            mx.random.normal((batch, blocks * ratio, head_dim), key=keys[0])
            * mx.exp(1.5 * mx.random.normal((batch, blocks * ratio, head_dim), key=keys[1]))
        ).astype(dtype)
        blk = mx.array(blk_vals, dtype=mx.int32)
        cursor = mx.zeros((batch, 4), dtype=mx.int32)
        cursor[:, 3] = mx.array(delta_vals, dtype=mx.int32)
        mx.eval(raw, blk, cursor)
        cases.append((raw, blk, None))
        cases.append((raw, blk, cursor[:, 3]))
    return cases


def _install_batched(stages, preferred: tuple[int, int]) -> None:
    """Prove the batched kernel against compiled ``_GraphCache.compiled_pool`` math."""

    from mtplx.compile_state import compiled_step_body
    from mtplx.models import qwen4_exp as q4

    candidates = [preferred] + [
        (s, r) for s in SUMS for r in ROTATIONS if (s, r) != preferred
    ]
    for stage, owner, stage_dtype, _stage_geometry in stages:
        cases = _batched_probe_cases(owner, stage_dtype, 20261213)
        r = int(owner.ratio)
        eps = float(owner.k_layernorm.eps)
        amp = float(owner._rope_attention_scaling)
        wants = []
        stock_cache: dict[tuple[int, bool], Any] = {}
        try:
            for raw, blk, delta in cases:
                has_delta = delta is not None
                key = (int(blk.shape[0]), has_delta)
                fn = stock_cache.get(key)
                if fn is None:
                    def _stock(raw_in, blk_in, *opt_delta, _has_delta=has_delta):
                        rows = mx.arange(int(blk_in.shape[0]), dtype=mx.int32)
                        start = blk_in * r
                        gathered = raw_in[rows[:, None], start[:, None] + mx.arange(r, dtype=mx.int32)]
                        avg = gathered.astype(mx.float32).mean(axis=1, keepdims=True).astype(gathered.dtype)
                        pos = start + opt_delta[0] if _has_delta else start
                        return q4._apply_partial_rope_batched(
                            owner.k_layernorm(avg),
                            pos[:, None],
                            owner._inv_freq,
                            amp,
                        )[:, 0, :]

                    fn = mx.compile(_stock)
                    stock_cache[key] = fn
                with compiled_step_body():
                    want = fn(raw, blk, delta) if has_delta else fn(raw, blk)
                mx.eval(want)
                wants.append(_bits(want))
        except Exception as exc:  # noqa: BLE001
            _STATE.update(
                batched_installed=False,
                batched_spelling=None,
                batched_disabled_reason=f"batched stock probe ({stage}): {type(exc).__name__}: {exc}",
            )
            print(
                f"[mtplx] QSA batched pooled-key row off: {_STATE['batched_disabled_reason']}; "
                "portable compiled_pool serves",
                flush=True,
            )
            return

        matching = []
        for spelling in candidates:
            fused_cache: dict[tuple[int, bool], Any] = {}
            wrong = 0
            try:
                for (raw, blk, delta), want in zip(cases, wants):
                    _COUNTS["probe_cases"] += 1
                    has_delta = delta is not None
                    key = (int(blk.shape[0]), has_delta)
                    fn = fused_cache.get(key)
                    if fn is None:
                        def _fused(raw_in, blk_in, *opt_delta, _has_delta=has_delta, _sp=spelling):
                            return pooled_row_batched(
                                raw_in,
                                blk_in,
                                opt_delta[0] if _has_delta else None,
                                owner.k_layernorm.weight,
                                owner._inv_freq,
                                ratio=r,
                                eps=eps,
                                amplitude=amp,
                                spelling=_sp,
                            )

                        fn = mx.compile(_fused)
                        fused_cache[key] = fn
                    with compiled_step_body():
                        got = fn(raw, blk, delta) if has_delta else fn(raw, blk)
                    mx.eval(got)
                    wrong += int(np.count_nonzero(_bits(got) != want))
            except Exception as exc:  # noqa: BLE001
                _STATE.update(
                    batched_installed=False,
                    batched_spelling=None,
                    batched_disabled_reason=f"batched kernel ({stage}): {type(exc).__name__}: {exc}",
                )
                print(
                    f"[mtplx] QSA batched pooled-key row off: {_STATE['batched_disabled_reason']}; "
                    "portable compiled_pool serves",
                    flush=True,
                )
                return
            if wrong == 0:
                matching.append(spelling)
                if spelling == preferred:
                    break
        if not matching:
            _STATE.update(
                batched_installed=False,
                batched_spelling=None,
                batched_disabled_reason=f"no sum and rotation spelling reproduces batched compiled_pool at {stage}",
            )
            print(
                f"[mtplx] QSA batched pooled-key row off: {_STATE['batched_disabled_reason']}; "
                "portable compiled_pool serves",
                flush=True,
            )
            return
        candidates = matching

    batched_chosen = candidates[0]
    _STATE.update(
        batched_installed=True,
        batched_spelling=batched_chosen,
        batched_disabled_reason=None,
    )
    print(
        f"[mtplx] QSA batched pooled-key row on: bit-equal to compiled_pool "
        f"(sum {SUMS[batched_chosen[0]]}, rotation {ROTATIONS[batched_chosen[1]]})",
        flush=True,
    )


def _float32_twin(indexer: Any):
    """The indexer's pooled-key update with a float32 key norm, for the probe."""

    import mlx.nn as nn

    cls = type(indexer)
    twin_cls = type(
        "_Float32Twin",
        (),
        {
            "_extend_pooled_fixed": cls._extend_pooled_fixed,
            "_pooled_row_applies": cls._pooled_row_applies,
        },
    )
    twin = twin_cls()
    twin.ratio = int(indexer.ratio)
    twin.head_dim = int(indexer.head_dim)
    norm = nn.RMSNorm(int(indexer.head_dim), eps=indexer.k_layernorm.eps)
    norm.weight = indexer.k_layernorm.weight.astype(mx.float32)
    mx.eval(norm.weight)
    twin.k_layernorm = norm
    twin._inv_freq = indexer._inv_freq
    twin._rope_attention_scaling = indexer._rope_attention_scaling
    return twin


def engagement() -> dict:
    return {
        "installed": bool(_STATE["installed"]),
        "disabled_reason": _STATE["disabled_reason"],
        "geometry": _STATE["geometry"],
        "spelling": _STATE["spelling"],
        "batched_installed": bool(_STATE["batched_installed"]),
        "batched_disabled_reason": _STATE["batched_disabled_reason"],
        "batched_spelling": _STATE["batched_spelling"],
        "engaged": tuple(sorted(_ENGAGED)),
        **dict(_COUNTS),
    }


def reset_state() -> None:
    _STATE.update(
        installed=False,
        disabled_reason=None,
        geometry=None,
        spelling=None,
        batched_installed=False,
        batched_disabled_reason=None,
        batched_spelling=None,
        probing=False,
    )
    _ENGAGED.clear()


def reset_for_tests() -> None:
    reset_state()
    for key in _COUNTS:
        _COUNTS[key] = 0


__all__ = [
    "ENV",
    "HEAD_DIM",
    "MAX_BATCH",
    "ROTATIONS",
    "SUMS",
    "batched_dispatch_geometry",
    "engagement",
    "install",
    "note_engaged",
    "pooled_row",
    "pooled_row_batched",
    "reset_for_tests",
    "reset_state",
    "serves",
    "serves_batched",
    "switched_on",
]



def _inplace_probe() -> Optional[str]:
    """The always-completing row against the selecting one where the block completes, in the
    spelling the model's install has found, or in each of them before one is."""

    from mtplx.kernels import gdn_conv_norm, launch_cuts

    head_dim, half, ratio = HEAD_DIM, 32, 4
    inv_freq = 1.0 / (10_000_000.0 ** (mx.arange(0, 2 * half, 2, dtype=mx.float32) / (2 * half)))
    spellings = (_STATE["spelling"],) if _STATE["installed"] else ((0, 0), (0, 1), (0, 2), (1, 0))
    for dtype in gdn_conv_norm.gdn_probe_dtypes():
        for capacity_blocks in (7, 23, 2048):
            keys = mx.random.split(mx.random.key(611 + capacity_blocks), 3)
            raw = (mx.random.normal((1, capacity_blocks * ratio, head_dim), key=keys[0]) * 2.0).astype(dtype)
            bank = mx.random.normal((1, capacity_blocks, head_dim), key=keys[1]).astype(dtype)
            gamma = (1.0 + 0.1 * mx.random.normal((head_dim,), key=keys[2])).astype(dtype)
            for spelling in spellings:
                for num_blocks in (1, 2, 3, 4):
                    if capacity_blocks < num_blocks:
                        continue
                    test_pts = [
                        (0, 0),
                        (min(3, capacity_blocks - num_blocks), 0),
                        (capacity_blocks - num_blocks, 0),
                        (min(5, capacity_blocks - num_blocks), -12),
                    ]
                    if num_blocks == 1:
                        test_pts.append((capacity_blocks + 2, 7))
                    for block, delta in test_pts:
                        common = dict(
                            ratio=ratio,
                            eps=1e-6,
                            amplitude=1.0,
                            spelling=spelling,
                            num_blocks=num_blocks,
                        )
                        want = pooled_row(
                            raw, bank, block, block + num_blocks, delta, gamma, inv_freq, **common
                        )
                        got = pooled_row(
                            raw,
                            bank,
                            block,
                            block + num_blocks,
                            delta,
                            gamma,
                            inv_freq,
                            always=True,
                            **common,
                        )
                        mx.eval(want, got)
                        if not launch_cuts.bits_equal(want, got):
                            return (
                                f"row differs at block {block}, num_blocks {num_blocks}, "
                                f"delta {delta}, {capacity_blocks} blocks, spelling {spelling}, {dtype}"
                            )
    return None


def _register_cuts() -> None:
    from mtplx.kernels import launch_cuts

    launch_cuts.register(
        "qsa_pooled_inplace",
        "A",
        "pooled-key row of a completing block written into the bank in place (the whole bank was copied per layer per forward)",
        _inplace_probe,
    )


_register_cuts()
