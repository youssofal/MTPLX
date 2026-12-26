# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A prompt's attention through a selection mask, on a Mac without tensor units (M1 to M4), without the dark tiles.

Flash-Next and the 35B attend to 2,048 chosen tokens and the causal tail.  Where nothing reads the chosen tokens
directly, a prompt goes through a mask over its whole history.  At 256 numbers a head the library then multiplies
every row by every key, overwrites the masked scores, takes the softmax and multiplies every value again: at 16,384
tokens of history seven eighths of both products are thrown away.

Neighbouring rows choose alike.  In tiles of 8 rows by 8 keys, 58% hold a visible pair at 8,192 tokens of history,
40% at 16,384 and fewer beyond (a real prompt, all ten layers).  So both products walk the lit tiles only, eight query
heads at a time from one simdgroup's registers.

Every bit is the library's.  A masked score never depended on its product.  A masked probability is exactly zero, so
the tile it would have added changes nothing.  What is left runs in the library's order with its own 8 by 8 block
product, and the softmax between the two is the library's own launch.  ``proven`` checks that on the running GPU before
the first use; a GPU that differs keeps the library, with a warning, and ``/health`` names it.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts, prompt_rows

log = logging.getLogger(__name__)

CUT = "prompt_attention"
_DIM = 256
_MIN_ROWS = 32
#: What the library writes over a masked score: the lowest number of the type.
_MASKED = {mx.float16: -65504.0, mx.bfloat16: -3.3895313892515355e38}

_LIT = r"""
    // One simdgroup lists the blocks of 8 keys that any of its 8 rows sees, in the order the library adds them: first
    // what is left over after its steps of 16 keys, then the steps from the start.
    const int S = mask_shape[0], T = mask_shape[1], BLOCKS = (T + 7) / 8, STEPS = T / 16 * 2;
    const int r = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    int found = 0;
    for (int i = lane; i < BLOCKS + lane; i += 32) {
        const int block = (i + STEPS) % BLOCKS;
        bool lit = false;
        if (i < BLOCKS) {
            for (int row = 8 * r; row < min(8 * r + 8, S); ++row) {
                for (int key = 8 * block; key < min(8 * block + 8, T); ++key) lit = lit || mask[size_t(row) * T + key];
            }
        }
        const int at = found + simd_prefix_exclusive_sum(int(lit));
        if (lit) tiles[size_t(r) * BLOCKS + at] = ushort(block);
        found += simd_sum(int(lit));
    }
    if (lane == 0) count[r] = found;
"""

_SCORES = r"""
    // F query heads of one key head by 32 keys, for 8 rows.  Past the last row, the last key or the last lit block a lane
    // repeats it: the same operands give the same score, so every store is right and none needs a branch.
    constexpr int C = 4;
    const int S = q_shape[2], T = k_shape[2], BLOCKS = (T + 7) / 8;
    const int r = int(threadgroup_position_in_grid.y);
    const int first = int(threadgroup_position_in_grid.x) * C;
    const int lit = count[r];
    if (first >= lit) return;
    const int head = int(threadgroup_position_in_grid.z) * F;
    const ushort2 at = ushort2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    const int row = min(8 * r + int(at.y), S - 1);
    const device T_* query = q + (size_t(head) * S + row) * DIM + at.x;
    const uint next = uint(S) * DIM;  // from a head to the one after it
    int key[C], after[C];
    const device T_* keys[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        key[c] = min(8 * int(tiles[size_t(r) * BLOCKS + min(first + c, lit - 1)]) + int(at.x), T - 1);
        after[c] = min(key[c] + 1, T - 1) - key[c];
        keys[c] = k + (size_t(head / REPEAT) * T + key[c]) * DIM + at.y;
    }
    mtplx_prompt::frag2 acc[F][C] = {};
    #pragma clang loop unroll(disable)
    for (int d = 0; d < DIM; d += 8) {
        mtplx_prompt::frag2 x[F], w[C];
        #pragma unroll
        for (int f = 0; f < F; ++f) x[f] = mtplx_prompt::frag2(float(query[f * next]), float(query[f * next + 1]));
        #pragma unroll
        for (int c = 0; c < C; ++c) w[c] = mtplx_prompt::frag2(float(keys[c][d]), float(keys[c][after[c] * DIM + d]));
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            #pragma unroll
            for (int i = 0; i < C; ++i) {
                const int c = (f & 1) ? C - 1 - i : i;
                mtplx_prompt::Frag::mma(acc[f][c], x[f], w[c], acc[f][c]);
            }
        }
        query += 8;
    }
    const device bool* sees = mask + size_t(row) * T;
    device T_* out = plane + (size_t(head) * S + row) * T;
    const uint step = uint(S) * uint(T);
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const bool2 seen = bool2(sees[key[c]], sees[key[c] + after[c]]);
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            const vec<T_, 2> score = select(vec<T_, 2>(Limits<T_>::finite_min), vec<T_, 2>(acc[f][c]), seen);
            out[f * step + key[c]] = score.x;
            out[f * step + key[c] + after[c]] = score.y;
        }
    }
"""

_VALUES = r"""
    // F query heads of one key head by 32 numbers of the value, for 8 rows, over their lit keys.
    constexpr int C = 4;
    const int S = p_shape[2], T = p_shape[3], BLOCKS = (T + 7) / 8;
    const int r = int(threadgroup_position_in_grid.y);
    const int column = int(threadgroup_position_in_grid.x) * 8 * C;
    const int head = int(threadgroup_position_in_grid.z) * F;
    const ushort2 at = ushort2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    const int row = 8 * r + int(at.y);
    const int lit = count[r];
    const device T_* chance = p + (size_t(head) * S + min(row, S - 1)) * T;
    const uint next = uint(S) * uint(T);  // from a head to the one after it
    const device T_* values = v + size_t(head / REPEAT) * T * DIM + column + at.x;
    mtplx_prompt::frag2 acc[F][C] = {};
    #pragma clang loop unroll(disable)
    for (int i = 0; i < lit; ++i) {
        const int block = 8 * int(tiles[size_t(r) * BLOCKS + i]);
        const int2 key = min(block + int(at.x) + int2(0, 1), T - 1);
        const int own = block + int(at.y);
        const float real = float(own < T);  // the history may end inside a block
        const device T_* value = values + size_t(min(own, T - 1)) * DIM;
        mtplx_prompt::frag2 x[F], w[C];
        #pragma unroll
        for (int f = 0; f < F; ++f) x[f] = mtplx_prompt::frag2(float(chance[f * next + key.x]), float(chance[f * next + key.y]));
        #pragma unroll
        for (int c = 0; c < C; ++c) w[c] = real * mtplx_prompt::frag2(float(value[8 * c]), float(value[8 * c + 1]));
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            #pragma unroll
            for (int j = 0; j < C; ++j) {
                const int c = (f & 1) ? C - 1 - j : j;
                mtplx_prompt::Frag::mma(acc[f][c], x[f], w[c], acc[f][c]);
            }
        }
    }
    if (row >= S) return;
    #pragma unroll
    for (int f = 0; f < F; ++f) {
        device T_* out = y + (size_t(head + f) * S + row) * DIM + column + at.x;
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            out[8 * c] = static_cast<T_>(acc[f][c].x);
            out[8 * c + 1] = static_cast<T_>(acc[f][c].y);
        }
    }
"""


@lru_cache(maxsize=1)
def _kernels():
    make, header = mx.fast.metal_kernel, prompt_rows.header()
    return (
        make(name="mtplx_prompt_attention_lit", input_names=["mask"], output_names=["tiles", "count"], source=_LIT),
        make(name="mtplx_prompt_attention_scores", input_names=["q", "k", "mask", "tiles", "count"], output_names=["plane"], header=header, source=_SCORES),
        make(name="mtplx_prompt_attention_values", input_names=["p", "v", "tiles", "count"], output_names=["y"], header=header, source=_VALUES),
    )


def _heads_together(repeat: int) -> int:
    """Query heads one simdgroup takes: all that share a key head, or half of Flash-Next's twelve."""

    return repeat if repeat <= 8 else repeat // 2


def attend(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: mx.array) -> mx.array:
    """``mx.fast.scaled_dot_product_attention`` for the calls ``fits`` accepts, bit for bit."""

    heads, rows, keys = int(q.shape[1]), int(q.shape[2]), int(k.shape[2])
    repeat = heads // int(k.shape[1])
    together, blocks, real = _heads_together(repeat), -(-keys // 8), q.dtype
    find, score, gather = _kernels()
    seen = mx.contiguous(mask.reshape(rows, keys))
    tiles, count = find(
        inputs=[seen], grid=(32, -(-rows // 8), 1), threadgroup=(32, 1, 1),
        output_shapes=[(-(-rows // 8), blocks), (-(-rows // 8),)], output_dtypes=[mx.uint16, mx.int32],
    )
    shape = dict(template=[("T_", real), ("DIM", _DIM), ("REPEAT", repeat), ("F", together)], threadgroup=(32, 1, 1), output_dtypes=[real])
    (plane,) = score(
        inputs=[mx.array(scale, dtype=real) * q, k, seen, tiles, count], init_value=_MASKED[real],
        grid=(32 * -(-blocks // 4), -(-rows // 8), heads // together), output_shapes=[(1, heads, rows, keys)], **shape,
    )
    (out,) = gather(
        inputs=[mx.softmax(plane, axis=-1, precise=True), v, tiles, count],
        grid=(32 * (_DIM // 32), -(-rows // 8), heads // together), output_shapes=[(1, heads, rows, _DIM)], **shape,
    )
    return out


def fits(q: mx.array, k: mx.array, v: mx.array, mask) -> bool:
    """The calls the library answers with its two full products: 256 numbers a head, one prompt, a mask of rows by keys.
    Every row of a prompt sees at least itself; for one that saw nothing the library would return the mean of all values."""

    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_ or q.ndim != 4 or k.ndim != 4 or q.dtype not in _MASKED:
        return False
    one, heads, rows, dim = (int(d) for d in q.shape)
    shared, keys = int(k.shape[1]), int(k.shape[2])
    repeat = heads // shared
    return (
        one == 1 and dim == _DIM and tuple(k.shape) == tuple(v.shape) == (1, shared, keys, _DIM)
        and q.dtype == k.dtype == v.dtype and heads == repeat * shared and (repeat <= 8 or repeat in (10, 12, 14, 16))
        and tuple(mask.shape) == (1, 1, rows, keys) and rows >= _MIN_ROWS and 2 <= keys < 8 * 65536
    )


def _differs(repeat: int, dtype: mx.Dtype) -> str | None:
    """None when a small attention with a chosen, a causal and a full part gives the library's bits."""

    rows, keys, shared = 77, 603, 2
    keys_ = mx.random.split(mx.random.key(repeat), 5)
    q = mx.random.normal((1, repeat * shared, rows, _DIM), key=keys_[0]).astype(dtype)
    k, v = (mx.random.normal((1, shared, keys, _DIM), key=key).astype(dtype) for key in keys_[1:3])
    chosen = mx.repeat(mx.random.uniform(shape=(rows, -(-keys // 4)), key=keys_[3]) < 0.1, 4, axis=1)[:, :keys]
    causal = mx.arange(keys)[None] <= mx.arange(rows)[:, None] + keys - rows
    mask = ((chosen | (mx.arange(keys)[None] > keys - rows - 9)) & causal)[None, None]
    want = mx.fast.scaled_dot_product_attention(q, k, v, scale=_DIM**-0.5, mask=mask)
    if not launch_cuts.bits_equal(attend(q, k, v, scale=_DIM**-0.5, mask=mask), want):
        return f"{repeat} query heads a key head, {str(dtype).rpartition('.')[2]}: other bits than the library"
    return None


_PROVEN: dict[tuple, bool] = {}


def proven(repeat: int, dtype: mx.Dtype) -> bool:
    """The library's bits on this GPU, checked once for each count of heads."""

    key = (repeat, dtype)
    if key not in _PROVEN:
        try:
            why = _differs(*key)
        except Exception as exc:  # noqa: BLE001 - a kernel that cannot be built leaves the library serving
            why = f"{type(exc).__name__}: {exc}"
        _PROVEN[key] = launch_cuts.model_verdict(CUT, why)
        if why:
            log.warning("[prompt-attention] refused, so the library multiplies every key: %s", why)
    return _PROVEN[key]


def prompt(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask) -> mx.array | None:
    """``attend`` for a prompt on a Mac without tensor units, once its bits are proven there.  None: the library's turn."""

    if nax_detect.nax_available() or not launch_cuts.on_gpu() or not fits(q, k, v, mask):
        return None
    if CUT not in launch_cuts.CUTS:  # a Mac with tensor units never lists it
        launch_cuts.register(CUT, "A", "M1 to M4: a prompt's masked attention multiplies only the tiles a row sees", None, replay_markers=("mtplx_prompt_attention_",))
    if not launch_cuts.requested(CUT) or not proven(int(q.shape[1]) // int(k.shape[1]), q.dtype):
        return None
    launch_cuts.engaged(CUT)
    return attend(q, k, v, scale=scale, mask=mask)
