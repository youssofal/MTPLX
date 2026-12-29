# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""A short prompt piece in a chat of 4,096 words and more, on the M5: attention to the words its rows see, and no others.

The 35B and Flash-Next let a row look at 512 blocks of four words and at its own open block. Reads of 2,048 rows and more take
those blocks directly. A shorter one, every tool result and every question, went through a mask over the whole chat: MLX
multiplies each row by each key, writes the scores of all heads as one table (268 MB for 512 words in a chat of 16,384), goes
over it for the mask and again for the softmax, and multiplies all of it by the values. The first layer of a piece also waits
until that much memory has been found and cleared.

Here the table holds only what a row sees (34 MB, however long the chat is), and both products take only what one of 16
neighbouring rows sees. Every bit is MLX's. An unseen score never depended on its product; an unseen chance is exactly zero, so
a step of 16 keys that nobody sees adds nothing; what is left runs in MLX's steps and order. ``prompt_attention`` does the same
for a Mac without tensor units. The softmax is told from the seen scores in the lanes MLX would have given them.

``proven`` compares a small attention with MLX's on this GPU before the first use. If it differs, MLX serves, and says so.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import mlx.core as mx

from mtplx import nax_detect
from mtplx.kernels import launch_cuts
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)
log = logging.getLogger(__name__)

CUT = "prompt_seen"
_DIM = 256
#: Below this many rows a check's attention serves; MLX reads up to 4,096 keys with another softmax, and its table is small there.
MIN_ROWS, MIN_KEYS, MAX_KEYS = 32, 4096, 65536
#: Query heads that share a key head and one SIMD group: their sums fill the registers.
TOGETHER = 2


@lru_cache(maxsize=1)
def _kernels():
    from mtplx.kernels import moe_sorted_gather_nax

    headers = moe_sorted_gather_nax._mlx_headers()
    if headers is None:
        return None
    make = mx.fast.metal_kernel
    return (
        make(name="mtplx_prompt_seen_lists", input_names=["mask"], output_names=["place", "seen", "seen_count", "blocks", "steps", "lit_count"], source=_METAL["lists.source"]),
        make(name="mtplx_prompt_seen_scores", input_names=["q", "k", "mask", "place", "blocks", "lit_count"], output_names=["plane"], header=headers, source=_METAL["scores.source"], ensure_row_contiguous=False),
        make(name="mtplx_prompt_seen_chances", input_names=["plane", "seen", "seen_count"], output_names=["chances"], header=headers, source=_METAL["chances.source"]),
        make(name="mtplx_prompt_seen_values", input_names=["chances", "v", "place", "steps", "lit_count"], output_names=["y"], header=headers, source=_METAL["values.source"], ensure_row_contiguous=False),
    )  # fmt: skip


def _width(most_blocks: int) -> int:
    """Seats of a row in both tables: its blocks, in steps of eight."""

    return -(-int(most_blocks) // 8) * 8


def attend(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: mx.array, most_blocks: int) -> mx.array:
    """``mx.fast.scaled_dot_product_attention`` for the calls ``fits`` accepts, bit for bit. No row may see more than
    ``most_blocks`` blocks of four keys."""

    heads, rows, keys = int(q.shape[1]), int(q.shape[2]), int(k.shape[2])
    repeat, width, real = heads // int(k.shape[1]), _width(most_blocks), q.dtype
    tiles, blocks, groups = -(-rows // 16), -(-keys // 4), heads // TOGETHER
    lists, scores, chances, values = _kernels()
    seen_mask = mx.contiguous(mask.reshape(rows, keys))
    place, seen, count, lit_blocks, lit_steps, lit = lists(
        inputs=[seen_mask], template=[("WIDTH", width), ("WORDS", 512)], grid=(512 * tiles, 1, 1), threadgroup=(512, 1, 1),
        output_shapes=[(rows, blocks), (rows, width), (rows,), (tiles, blocks), (tiles, -(-keys // 16)), (tiles, 2)],
        output_dtypes=[mx.uint16, mx.uint16, mx.uint32, mx.uint16, mx.uint16, mx.uint32],
    )  # fmt: skip
    shape = [("T_", real), ("REPEAT", repeat), ("F", TOGETHER), ("WIDTH", width)]
    table = dict(output_shapes=[(1, heads, rows, 4 * width)], output_dtypes=[real])
    (plane,) = scores(
        inputs=[mx.contiguous(mx.array(scale, dtype=real) * q), k, seen_mask, place, lit_blocks, lit], template=shape,
        grid=(256 * -(-blocks // 64), tiles, groups), threadgroup=(256, 1, 1), **table,
    )  # fmt: skip
    (chance,) = chances(inputs=[plane, seen, count], template=[("T_", real), ("WIDTH", width)], grid=(128 * heads * rows, 1, 1), threadgroup=(128, 1, 1), **table)
    (out,) = values(
        inputs=[chance, v, place, lit_steps, lit], template=shape, grid=(_DIM, tiles, groups), threadgroup=(_DIM, 1, 1),
        output_shapes=[(1, heads, rows, _DIM)], output_dtypes=[real],
    )  # fmt: skip
    return out


def fits(q: mx.array, k: mx.array, v: mx.array, mask) -> bool:
    """The calls MLX before 0.32.3 answers with a whole table of scores: 256 numbers a head, one prompt, a mask of rows by keys."""

    from mtplx.kernels.prefill_dense_rows import mlx_before_fused_masked_256

    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_ or q.ndim != 4 or k.ndim != 4 or q.dtype not in (mx.bfloat16, mx.float16):
        return False
    one, heads, rows, dim = (int(d) for d in q.shape)
    shared, keys = int(k.shape[1]), int(k.shape[2])
    return (
        one == 1 and dim == _DIM and tuple(k.shape) == tuple(v.shape) == (1, shared, keys, _DIM) and q.dtype == k.dtype == v.dtype
        and heads % shared == 0 and heads // shared % TOGETHER == 0 and tuple(mask.shape) == (1, 1, rows, keys)
        and rows >= MIN_ROWS and MIN_KEYS < keys <= MAX_KEYS and mlx_before_fused_masked_256()
    )  # fmt: skip


def _differs(repeat: int, dtype: mx.Dtype) -> str | None:
    """None when two small attentions, each row with 512 chosen blocks and its open one, give MLX's bits."""

    for rows, keys in ((77, 5003), (35, 9218)):
        parts = mx.random.split(mx.random.key(repeat + rows), 4)
        q = mx.random.normal((1, 2 * repeat, rows, _DIM), key=parts[0]).astype(dtype)
        k, v = (mx.random.normal((1, 2, keys, _DIM), key=key).astype(dtype) for key in parts[1:3])
        mask = chosen(rows, keys, parts[3])
        want = mx.fast.scaled_dot_product_attention(q, k, v, scale=_DIM**-0.5, mask=mask)
        if not launch_cuts.bits_equal(attend(q, k, v, scale=_DIM**-0.5, mask=mask, most_blocks=513), want):
            return f"{repeat} query heads a key head, {str(dtype).rpartition('.')[2]}: other bits than MLX"
    return None


def chosen(rows: int, keys: int, key: mx.array, budget: int = 512) -> mx.array:
    """A mask as the 35B makes them, for proofs: the last ``rows`` rows of a chat, ``budget`` of the whole blocks before each
    (neighbours choose alike) and its own open block."""

    one, two = mx.random.split(key)
    at, now = mx.arange(keys), mx.arange(rows)[:, None] + keys - rows
    blocks = keys // 4
    liked = mx.repeat(mx.random.uniform(shape=(-(-rows // 8), blocks), key=one), 8, axis=0)[:rows] + 0.5 * mx.random.uniform(shape=(rows, blocks), key=two)
    whole = mx.arange(blocks)[None] < (now + 1) // 4
    picked = mx.argpartition(mx.where(whole, -liked, 9.0), kth=budget - 1, axis=-1)[:, :budget]
    sees = mx.repeat(mx.put_along_axis(mx.zeros((rows, blocks), dtype=mx.bool_), picked, mx.array(True), axis=-1) & whole, 4, axis=1)
    sees = mx.concatenate([sees, mx.zeros((rows, keys - 4 * blocks), dtype=mx.bool_)], axis=1)
    return ((sees | (at[None] >= (now + 1) // 4 * 4)) & (at[None] <= now))[None, None]


_PROVEN: dict[tuple, bool] = {}


def proven(repeat: int, dtype: mx.Dtype) -> bool:
    """MLX's bits on this GPU, checked once for each count of heads."""

    key = (repeat, dtype)
    if key not in _PROVEN:
        try:
            why = _differs(*key)
        except Exception as exc:  # noqa: BLE001 - a kernel that cannot be built leaves MLX serving
            why = f"{type(exc).__name__}: {exc}"
        _PROVEN[key] = launch_cuts.model_verdict(CUT, why)
        if why:
            log.warning("[prompt-seen] refused, so MLX multiplies the whole chat: %s", why)
    return _PROVEN[key]


def ready(repeat: int, dtype: mx.Dtype) -> bool:
    """Whether a prompt's rows take ``attend`` here. The first question pays for the proof; a model load asks it."""

    if not nax_detect.nax_available() or not launch_cuts.on_gpu() or repeat % TOGETHER or _kernels() is None:
        return False
    if CUT not in launch_cuts.CUTS:  # a Mac without tensor units never lists it
        launch_cuts.register(CUT, "A", "M5: a short read's masked attention multiplies only what its rows see", None, replay_markers=("mtplx_prompt_seen_",))
    return launch_cuts.requested(CUT) and proven(repeat, dtype)


def table_bytes(heads: int, shared: int, rows: int, keys: int, most_blocks: int, dtype: mx.Dtype) -> int | None:
    """What one of ``rows`` rows holds in both tables, or None where MLX serves with one table as wide as the chat. Asks what
    the load has proven and starts nothing: a memory bill reads this before a prompt."""

    if rows < MIN_ROWS or not MIN_KEYS < keys <= MAX_KEYS or not _PROVEN.get((heads // shared, dtype)):
        return None
    return 4 * heads * 4 * _width(most_blocks)


def prompt(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask, most_blocks: int) -> mx.array | None:
    """``attend`` for a prompt's rows on a Mac with tensor units. None: MLX's turn."""

    if not fits(q, k, v, mask) or not ready(int(q.shape[1]) // int(k.shape[1]), q.dtype):
        return None
    launch_cuts.engaged(CUT)
    return attend(q, k, v, scale=scale, mask=mask, most_blocks=most_blocks)
