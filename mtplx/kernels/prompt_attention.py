# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A prompt's attention through a selection mask, on a Mac without tensor units (M1 to M4), without the dark keys.

Flash-Next and the 35B attend to 2,048 chosen tokens and the causal tail.  Where nothing reads the chosen tokens
directly, a prompt goes through a mask over its whole history.  At 256 numbers a head the library then multiplies
every row by every key, overwrites the masked scores, takes the softmax and multiplies every value again: at 16,384
tokens of history seven eighths of all three are thrown away.

Neighbouring rows choose alike, and they choose 4 keys at a time.  Of the blocks of 8 rows by 4 keys a third holds a
visible pair at 8,192 tokens of history, a quarter at 16,384 and fewer beyond.  So the scores of the lit blocks are
stored side by side and nothing else is: both products walk the lit blocks only, eight query heads at a time from one
simdgroup's registers, and so does the softmax between them.

Every bit is the library's.  A masked score never depended on its product.  A masked probability is exactly zero, so
the block it would have added changes nothing.  What is left runs in the library's order, the softmax thread by thread
as the library deals out the keys.  ``proven`` checks that on the running GPU before the first use.  Whether the 8 terms
of one step of the block product may come from two blocks is up to the GPU: one that adds them in another order gets
blocks of 8 keys, and one that differs there too keeps the library, with a warning, and ``/health`` names it.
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
#: The library takes the softmax of a longer row in turns of its largest thread group.
_ONE_TURN = 4096
#: The largest group the softmax takes, as the library's own does. Other kernels of ours get only 704 threads on an M1;
#: this one gets all from the M1 on (Apple's compiler, asked for every chip), and ``proven`` starts it at this width first.
M1_MAX_THREADS = 1024

_HEADER = f"""
constant constexpr ushort DARK = 65535;  // no row of the eight sees the block
constant constexpr int ONE_TURN = {_ONE_TURN};
"""

_LIT = r"""
    // One simdgroup lists the blocks of B keys that any of its 8 rows sees, in the order the library adds them: first
    // what is left over after its steps of 16 keys, then the steps from the start.  `place` is the way back.
    const int S = mask_shape[0], T = mask_shape[1], BLOCKS = (T + B - 1) / B, STEPS = T / 16 * (16 / B);
    const int r = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    int found = 0;
    for (int i = lane; i < BLOCKS + lane; i += 32) {
        const int turned = i + STEPS, block = min(turned < BLOCKS ? turned : turned - BLOCKS, BLOCKS - 1);
        uint any = 0;  // all answers are asked for at once: a loop that stops at the first one waits for memory after each
        #pragma unroll
        for (int row = 0; row < 8; ++row) {
            const device bool* sees = mask + size_t(min(8 * r + row, S - 1)) * T;
            #pragma unroll
            for (int key = 0; key < B; ++key) any |= uint(sees[min(B * block + key, T - 1)]);
        }
        const bool real = i < BLOCKS, lit = any != 0 && real;
        const int at = found + simd_prefix_exclusive_sum(int(lit));
        if (lit) blocks[size_t(r) * BLOCKS + at] = ushort(block);
        if (real) place[size_t(r) * BLOCKS + block] = lit ? ushort(at) : DARK;
        found += simd_sum(int(lit));
    }
    if (lane == 0) count[r] = found;
"""

_SCORES = r"""
    // F query heads of one key head by 32 lit keys, for 8 rows.  Past the last row, the last key or the last lit block a
    // lane repeats it: the same operands give the same score, so every store is right and none needs a branch.
    constexpr int C = 4, EACH = 8 / B;
    const int S = q_shape[2], T = k_shape[2], BLOCKS = (T + B - 1) / B, WIDE = (T + 7) / 8 * 8;
    const int r = int(threadgroup_position_in_grid.y);
    const int first = int(threadgroup_position_in_grid.x) * C;
    const int lit = count[r], full = (lit + EACH - 1) / EACH;
    if (first >= full) return;
    const int head = int(threadgroup_position_in_grid.z) * F;
    const int2 at = int2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    const int row = min(8 * r + at.y, S - 1);
    const device T_* query = q + (size_t(head) * S + row) * DIM + at.x;
    const uint next = uint(S) * DIM;  // from a head to the one after it
    int tile[C], key[C], after[C];
    bool2 real[C];
    const device T_* keys[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        tile[c] = min(first + c, full - 1);
        const int own = B * int(blocks[size_t(r) * BLOCKS + min(EACH * tile[c] + at.x / B, lit - 1)]) + at.x % B;
        real[c] = bool2(own < T, own + 1 < T);
        key[c] = min(own, T - 1);
        after[c] = min(own + 1, T - 1) - key[c];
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
    device T_* out = plane + (size_t(head) * S + row) * WIDE;
    const uint step = uint(S) * uint(WIDE);
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const bool2 seen = real[c] && bool2(sees[key[c]], sees[key[c] + after[c]]);
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            const vec<T_, 2> score = select(vec<T_, 2>(Limits<T_>::finite_min), vec<T_, 2>(acc[f][c]), seen);
            out[f * step + 8 * tile[c] + at.x] = score.x;
            out[f * step + 8 * tile[c] + at.x + 1] = score.y;
        }
    }
"""

_CHANCES = r"""
    // The softmax of one row over its lit blocks.  As in the library every thread has 4 keys of each turn.  A row of one
    // turn finds its largest score first and adds up after that.  In a longer one each thread adds up beside the largest
    // score it has met so far, and the sums are brought together at the end.  A dark key would add exactly zero.
    const int S = plane_shape[2], WIDE = plane_shape[3], BLOCKS = place_shape[1], FOURS = BLOCKS * (B / 4);
    const bool turns = FOURS > ONE_TURN / 4;
    const int line = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup), group = int(simdgroup_index_in_threadgroup);
    const bool met = lane < int(simdgroups_per_threadgroup);
    const device ushort* where = place + size_t((line % S) / 8) * BLOCKS;
    const device T_* in = plane + size_t(line) * WIDE;
    device T_* out = chances + size_t(line) * WIDE;
    threadgroup float tops[32], sums[32];
    const int mine = int(thread_position_in_threadgroup.x), threads = int(threads_per_threadgroup.x);
    float top = Limits<float>::finite_min, sum = 0.0f;
    for (int four = mine; four < FOURS; four += threads) {
        const ushort at = where[4 * four / B];
        if (at == DARK) continue;
        const device T_* from = in + B * int(at) + 4 * four % B;
        const float4 x = float4(from[0], from[1], from[2], from[3]);
        const float before = top;
        top = max(max(max(max(top, x[0]), x[1]), x[2]), x[3]);
        if (!turns) continue;
        sum *= fast::exp(before - top);
        #pragma unroll
        for (int i = 0; i < 4; ++i) sum += fast::exp(x[i] - top);
    }
    const float own = top;
    top = simd_max(top);
    if (turns) sum = simd_sum(sum * fast::exp(own - top));
    const float ours = top;
    if (lane == 0) tops[group] = top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top = simd_max(met ? tops[lane] : Limits<float>::finite_min);
    if (turns) {
        sum *= fast::exp(ours - top);
    } else {
        const ushort at = mine < FOURS ? where[4 * mine / B] : DARK;
        if (at != DARK) {
            const device T_* from = in + B * int(at) + 4 * mine % B;
            #pragma unroll
            for (int i = 0; i < 4; ++i) sum += fast::exp(float(from[i]) - top);
        }
        sum = simd_sum(sum);
    }
    if (lane == 0) sums[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float share = 1 / simd_sum(met ? sums[lane] : 0.0f);
    for (int four = mine; four < FOURS; four += threads) {
        const ushort at = where[4 * four / B];
        if (at == DARK) continue;
        const int first = B * int(at) + 4 * four % B;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out[first + i] = T_(fast::exp(float(in[first + i]) - top) * share);
    }
"""

_VALUES = r"""
    // F query heads of one key head by 32 numbers of the value, for 8 rows, over their lit keys.
    constexpr int C = 4, EACH = 8 / B;
    const int S = p_shape[2], WIDE = p_shape[3], T = v_shape[2], BLOCKS = (T + B - 1) / B;
    const int r = int(threadgroup_position_in_grid.y);
    const int column = int(threadgroup_position_in_grid.x) * 8 * C;
    const int head = int(threadgroup_position_in_grid.z) * F;
    const int2 at = int2(mtplx_prompt::Frag::get_coord(ushort(thread_index_in_simdgroup)));
    const int row = 8 * r + at.y;
    const int lit = count[r];
    const device ushort* mine = blocks + size_t(r) * BLOCKS;
    const device T_* chance = p + (size_t(head) * S + min(row, S - 1)) * WIDE;
    const uint next = uint(S) * uint(WIDE);  // from a head to the one after it
    const device T_* values = v + size_t(head / REPEAT) * T * DIM + column + at.x;
    mtplx_prompt::frag2 acc[F][C] = {};
    #pragma clang loop unroll(disable)
    for (int i = 0; i < lit; i += EACH) {
        const int seat = min(i + at.x / B, lit - 1), from = B * seat + at.x % B;
        const int own = B * int(mine[seat]) + at.x % B;
        // The list may end inside a step and the history inside a block: nothing there has a chance.
        const float2 real = float2(bool2(own < T, own + 1 < T) && i + at.x / B < lit);
        const device T_* value = values + size_t(min(B * int(mine[min(i + at.y / B, lit - 1)]) + at.y % B, T - 1)) * DIM;
        mtplx_prompt::frag2 x[F], w[C];
        #pragma unroll
        for (int f = 0; f < F; ++f) {
            const float2 seen = float2(float(chance[f * next + from]), float(chance[f * next + from + 1]));
            x[f] = select(float2(0.0f), seen, real != 0.0f);
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) w[c] = mtplx_prompt::frag2(float(value[8 * c]), float(value[8 * c + 1]));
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
    make, header = mx.fast.metal_kernel, prompt_rows.header() + _HEADER
    return (
        make(name="mtplx_prompt_attention_lit", input_names=["mask"], output_names=["blocks", "count", "place"], header=_HEADER, source=_LIT),
        make(name="mtplx_prompt_attention_scores", input_names=["q", "k", "mask", "blocks", "count"], output_names=["plane"], header=header, source=_SCORES),
        make(name="mtplx_prompt_attention_chances", input_names=["plane", "place"], output_names=["chances"], header=_HEADER, source=_CHANCES),
        make(name="mtplx_prompt_attention_values", input_names=["p", "v", "blocks", "count"], output_names=["y"], header=header, source=_VALUES),
    )  # fmt: skip


def _heads_together(repeat: int) -> int:
    """Query heads one simdgroup takes: all that share a key head, or half of Flash-Next's twelve."""

    return repeat if repeat <= 8 else repeat // 2


def attend(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: mx.array, block: int = 4) -> mx.array:
    """``mx.fast.scaled_dot_product_attention`` for the calls ``fits`` accepts, bit for bit.  ``block``: see ``proven``."""

    heads, rows, keys, real = int(q.shape[1]), int(q.shape[2]), int(k.shape[2]), q.dtype
    repeat = heads // int(k.shape[1])
    together, eights, blocks, wide = _heads_together(repeat), -(-rows // 8), -(-keys // block), -(-keys // 8) * 8
    find, score, chances, gather = _kernels()
    seen = mx.contiguous(mask.reshape(rows, keys))
    lit, count, place = find(
        inputs=[seen], template=[("B", block)], grid=(32, eights, 1), threadgroup=(32, 1, 1),
        output_shapes=[(eights, blocks), (eights,), (eights, blocks)], output_dtypes=[mx.uint16, mx.int32, mx.uint16],
    )  # fmt: skip
    shape = dict(
        template=[("T_", real), ("DIM", _DIM), ("REPEAT", repeat), ("F", together), ("B", block)],
        threadgroup=(32, 1, 1), output_dtypes=[real],
    )  # fmt: skip
    (plane,) = score(
        inputs=[mx.array(scale, dtype=real) * q, k, seen, lit, count],
        grid=(32 * -(-keys // 32), eights, heads // together), output_shapes=[(1, heads, rows, wide)], **shape,
    )  # fmt: skip
    threads = M1_MAX_THREADS if keys > _ONE_TURN else 32 * -(-keys // 128)
    (p,) = chances(
        inputs=[plane, place], template=[("T_", real), ("B", block)], grid=(threads, heads * rows, 1),
        threadgroup=(threads, 1, 1), output_shapes=[plane.shape], output_dtypes=[real],
    )  # fmt: skip
    (out,) = gather(
        inputs=[p, v, lit, count],
        grid=(_DIM, eights, heads // together), output_shapes=[(1, heads, rows, _DIM)], **shape,
    )  # fmt: skip
    return out


def fits(q: mx.array, k: mx.array, v: mx.array, mask) -> bool:
    """The calls the library answers with its two full products: 256 numbers a head, one prompt, a mask of rows by keys.
    Every row of a prompt sees at least itself; for one that saw nothing the library would return the mean of all values."""

    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_ or q.ndim != 4 or k.ndim != 4 or q.dtype not in (mx.float16, mx.bfloat16):
        return False
    one, heads, rows, dim = (int(d) for d in q.shape)
    shared, keys = int(k.shape[1]), int(k.shape[2])
    repeat = heads // shared
    return (
        one == 1 and dim == _DIM and tuple(k.shape) == tuple(v.shape) == (1, shared, keys, _DIM)
        and q.dtype == k.dtype == v.dtype and heads == repeat * shared and (repeat <= 8 or repeat in (10, 12, 14, 16))
        and tuple(mask.shape) == (1, 1, rows, keys) and rows >= _MIN_ROWS and 2 <= keys < 4 * 65535
    )


def _differs(repeat: int, dtype: mx.Dtype, block: int) -> str | None:
    """None when two small attentions with a chosen, a causal and a full part give the library's bits, one for each way
    its softmax has."""

    for rows, keys in ((77, 603), (40, _ONE_TURN + 903)):
        a, b, c, d = mx.random.split(mx.random.key(repeat), 4)
        q = mx.random.normal((1, 2 * repeat, rows, _DIM), key=a).astype(dtype)
        k, v = (mx.random.normal((1, 2, keys, _DIM), key=key).astype(dtype) for key in (b, c))
        chosen = mx.repeat(mx.random.uniform(shape=(rows, -(-keys // 4)), key=d) < 0.1, 4, axis=1)[:, :keys]
        back = mx.arange(rows)[:, None] + keys - rows - mx.arange(keys)[None]
        mask = ((chosen | (back < rows - 9)) & (back >= 0))[None, None]
        want = mx.fast.scaled_dot_product_attention(q, k, v, scale=_DIM**-0.5, mask=mask)
        if not launch_cuts.bits_equal(attend(q, k, v, scale=_DIM**-0.5, mask=mask, block=block), want):
            return f"{repeat} query heads a key head, {str(dtype).rpartition('.')[2]}: other bits than the library at {keys} keys"
    return None


#: Keys a block for each count of heads and type, 0 for the library's turn.
_PROVEN: dict[tuple, int] = {}


def proven(repeat: int, dtype: mx.Dtype) -> int:
    """The smallest block with the library's bits on this GPU, checked once for each count of heads.

    Two blocks of 4 keys that were not neighbours share the 8 terms of a step.  That keeps the bits where a GPU adds them
    one after the other.  Blocks of 8 keys are the library's own steps."""

    key = (repeat, dtype)
    if key not in _PROVEN:
        why, block = None, 0
        for block in (4, 8):
            try:
                why = _differs(*key, block)
            except Exception as exc:  # noqa: BLE001 - a kernel that cannot be built leaves the library serving
                why = f"{type(exc).__name__}: {exc}"
            if why is None:
                break
        _PROVEN[key] = block if launch_cuts.model_verdict(CUT, why) else 0
        if why:
            log.warning("[prompt-attention] refused, so the library multiplies every key: %s", why)
    return _PROVEN[key]


def block_for(repeat: int, dtype: mx.Dtype) -> int:
    """Keys a block on this Mac, 0 for the library's turn."""

    if nax_detect.nax_available() or not launch_cuts.on_gpu():
        return 0
    if CUT not in launch_cuts.CUTS:  # a Mac with tensor units never lists it
        launch_cuts.register(CUT, "A", "M1 to M4: a prompt's masked attention reads only the keys its rows see", None, replay_markers=("mtplx_prompt_attention_",))
    return proven(repeat, dtype) if launch_cuts.requested(CUT) else 0


def prove_at_load(layers, dtype: mx.Dtype) -> None:
    """Build and prove what these layers will ask for, so that the first prompt does not wait for it."""

    for layer in layers:
        one = getattr(layer, "self_attn", None)
        if getattr(one, "indexer", None) is not None and one.head_dim == _DIM:
            block_for(one.n_heads // one.n_kv_heads, dtype)


def prompt(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask) -> mx.array | None:
    """``attend`` for a prompt on a Mac without tensor units, once its bits are proven there.  None: the library's turn."""

    if nax_detect.nax_available() or not fits(q, k, v, mask):
        return None
    if not (block := block_for(int(q.shape[1]) // int(k.shape[1]), q.dtype)):
        return None
    launch_cuts.engaged(CUT)
    return attend(q, k, v, scale=scale, mask=mask, block=block)
