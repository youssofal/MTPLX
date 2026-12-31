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
from mtplx.metal_files import metal_beside

_METAL = metal_beside(__file__)

log = logging.getLogger(__name__)

CUT = "prompt_attention"
_DIM = 256
_MIN_ROWS = 32
#: The library takes the softmax of a longer row in turns of its largest thread group.
_ONE_TURN = 4096
#: A block's number has 16 bits and the last one means none.  So blocks of 4 keys reach histories of 262,139 tokens and
#: blocks of 8 keys 524,279.  Past that the library multiplies every key, with a table as wide as the history.
_BLOCK_NUMBERS = 65535
#: The largest group the softmax takes, as the library's own does. Other kernels of ours get only 704 threads on an M1;
#: this one gets all from the M1 on (Apple's compiler, asked for every chip), and ``proven`` starts it at this width first.
M1_MAX_THREADS = 1024

_HEADER = f"""
constant constexpr ushort DARK = 65535;  // no row of the eight sees the block
constant constexpr int ONE_TURN = {_ONE_TURN};
"""

_LIT = _METAL["_LIT"]

_SCORES = _METAL["_SCORES"]

_CHANCES = _METAL["_CHANCES"]

_VALUES = _METAL["_VALUES"]


@lru_cache(maxsize=1)
def _kernels():
    make, header = mx.fast.metal_kernel, prompt_rows.header() + _HEADER
    in_place = dict(ensure_row_contiguous=False)  # a chat's keys and values, copied for every slice otherwise
    return (
        make(name="mtplx_prompt_attention_lit", input_names=["mask"], output_names=["blocks", "count", "place"], header=_HEADER, source=_LIT),
        make(name="mtplx_prompt_attention_scores", input_names=["q", "k", "mask", "blocks", "count", "wide"], output_names=["plane"], header=header, source=_SCORES, **in_place),
        make(name="mtplx_prompt_attention_chances", input_names=["plane", "place"], output_names=["chances"], header=_HEADER, source=_CHANCES),
        make(name="mtplx_prompt_attention_values", input_names=["p", "v", "blocks", "count"], output_names=["y"], header=header, source=_VALUES, **in_place),
    )  # fmt: skip


def _heads_together(repeat: int) -> int:
    """Query heads one simdgroup takes: all that share a key head, or half of Flash-Next's twelve."""

    return repeat if repeat <= 8 else repeat // 2


def least_block(keys: int) -> int | None:
    """Keys a block needs at least to number a history of ``keys``.  None: no block does, the library takes its turn."""

    return next((block for block in (4, 8) if keys < block * _BLOCK_NUMBERS), None)


def widest(keys: int, block: int, most_blocks: int | None) -> int:
    """Columns of both tables: what eight rows light together when each sees at most ``most_blocks`` blocks."""

    return -(-(keys if most_blocks is None else min(keys, 8 * most_blocks * block)) // 8) * 8


def attend(
    q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask: mx.array, block: int = 4, most_blocks: int | None = None
) -> mx.array:
    """``mx.fast.scaled_dot_product_attention`` for the calls ``fits`` accepts, bit for bit.  ``block``: see ``proven``.

    ``most_blocks``: no row sees more blocks of 4 keys than that.  Eight rows then light at most eight times as many, and
    both tables are that wide instead of as wide as the history: for the 35B 16,416 keys, however long the chat is.  Of
    ``k`` and ``v`` the numbers of a row must lie next to each other, as in every cache; heads and rows may have gaps."""

    heads, rows, keys, real = int(q.shape[1]), int(q.shape[2]), int(k.shape[2]), q.dtype
    repeat = heads // int(k.shape[1])
    together, eights, blocks = _heads_together(repeat), -(-rows // 8), -(-keys // block)
    wide = widest(keys, block, most_blocks)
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
        inputs=[mx.contiguous(mx.array(scale, dtype=real) * q), k, seen, lit, count, wide],
        grid=(32 * -(-wide // 32), eights, heads // together), output_shapes=[(1, heads, rows, wide)], **shape,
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
    Every row of a prompt sees at least itself; for one that saw nothing the library would return the mean of all values.
    With a single key head it takes all query heads as rows of one product, and adds in another order."""

    if not isinstance(mask, mx.array) or mask.dtype != mx.bool_ or q.ndim != 4 or k.ndim != 4 or q.dtype not in (mx.float16, mx.bfloat16):
        return False
    one, heads, rows, dim = (int(d) for d in q.shape)
    shared, keys = int(k.shape[1]), int(k.shape[2])
    repeat = heads // shared
    return (
        one == 1 and dim == _DIM and tuple(k.shape) == tuple(v.shape) == (1, shared, keys, _DIM)
        and q.dtype == k.dtype == v.dtype and shared > 1 and heads == repeat * shared and (repeat <= 8 or repeat in (10, 12, 14, 16))
        and tuple(mask.shape) == (1, 1, rows, keys) and rows >= _MIN_ROWS and keys >= 2 and least_block(keys) is not None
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


#: Keys a block for each count of heads, type and least block, 0 for the library's turn.
_PROVEN: dict[tuple, int] = {}


def proven(repeat: int, dtype: mx.Dtype, least: int = 4) -> int:
    """The smallest block of ``least`` keys or more with the library's bits on this GPU, checked once for each count of heads.

    Two blocks of 4 keys that were not neighbours share the 8 terms of a step.  That keeps the bits where a GPU adds them
    one after the other.  Blocks of 8 keys are the library's own steps."""

    key = (repeat, dtype, least)
    if key not in _PROVEN:
        why, block = None, 0
        for block in (4, 8)[least > 4 :]:
            try:
                why = _differs(repeat, dtype, block)
            except Exception as exc:  # noqa: BLE001 - a kernel that cannot be built leaves the library serving
                why = f"{type(exc).__name__}: {exc}"
            if why is None:
                break
        _PROVEN[key] = block if launch_cuts.model_verdict(CUT, why) else 0
        if why:
            log.warning("[prompt-attention] refused, so the library multiplies every key: %s", why)
    return _PROVEN[key]


def block_for(repeat: int, dtype: mx.Dtype, least: int = 4) -> int:
    """Keys a block on this Mac, 0 for the library's turn."""

    if nax_detect.nax_available() or not launch_cuts.on_gpu():
        return 0
    if CUT not in launch_cuts.CUTS:  # a Mac with tensor units never lists it
        launch_cuts.register(CUT, "A", "M1 to M4: a prompt's masked attention reads only the keys its rows see", None, replay_markers=("mtplx_prompt_attention_",))
    return proven(repeat, dtype, least) if launch_cuts.requested(CUT) else 0


def table_bytes(heads: int, shared: int, keys: int, most_blocks: int | None, dtype: mx.Dtype) -> int | None:
    """What one row of a prompt holds in both tables on this Mac.  None: the library's turn, with one table as wide as the
    history.  Asks what the load has proven and starts nothing: a memory bill reads this before a prompt."""

    least = least_block(keys)
    if least is None or nax_detect.nax_available() or not launch_cuts.on_gpu() or CUT in launch_cuts.CUTS and not launch_cuts.requested(CUT):
        return None
    block = _PROVEN.get((heads // shared, dtype, least), least)
    return 4 * heads * widest(keys, block, most_blocks) if block else None


def prove_at_load(layers, dtype: mx.Dtype) -> None:
    """Build and prove what these layers will ask for, so that the first prompt does not wait for it."""

    for layer in layers:
        one = getattr(layer, "self_attn", None)
        if getattr(one, "indexer", None) is not None and one.head_dim == _DIM:
            block_for(one.n_heads // one.n_kv_heads, dtype)


def prompt(q: mx.array, k: mx.array, v: mx.array, *, scale: float, mask, most_blocks: int | None = None) -> mx.array | None:
    """``attend`` for a prompt on a Mac without tensor units, once its bits are proven there.  None: the library's turn."""

    if nax_detect.nax_available() or not fits(q, k, v, mask):
        return None
    if not (block := block_for(int(q.shape[1]) // int(k.shape[1]), q.dtype, least_block(int(k.shape[2])))):
        return None
    launch_cuts.engaged(CUT)
    return attend(q, k, v, scale=scale, mask=mask, block=block, most_blocks=most_blocks)
