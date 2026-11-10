"""Block-sparse prefill attention for groups of neighbouring query rows.

The per-row kernel (``mtplx.kernels.qsa_prefill_flash``) serves one query row
and one KV head at a time: every product is twelve heads against a 32-token
tile, which keeps the tensor units far below what they reach on a large
product (measured alone: 8.6 to 9.7 microseconds a row, and still 6.7 when
every row selects the same blocks).  Neighbouring rows of a prompt select
mostly the same blocks.  So this lane takes ``group`` neighbouring rows, forms
the union of the blocks they selected, gathers that union's keys and values
once, and runs one masked attention for the whole group: a row still attends
exactly its own selected blocks and its own causal tail, only the products are
large.

Everything here is stock MLX: two sorts and two scatters build the unions and
the masks on the GPU, one gather brings the keys and values, and
``mx.fast.scaled_dot_product_attention`` does the attention with the twelve
heads of a KV head folded into the row axis.  Scores are therefore computed
the way the dense lane below the sparse crossover computes them (in the
input dtype), not in the per-row kernel's float32 accumulators: the result is
within rounding of the per-row kernel, never bit-identical to it (class C).

A row's selection is taken as a set of blocks, which is what the indexer's
top-k produces; a block named twice in one row counts once here (the per-row
kernel would count it twice).

Off by default.  ``MTPLX_QWEN4_PREFILL_SPARSE_GROUPS=<rows>`` names the group
size (16 or 32 are the ones measured) and the per-row kernel's call site
offers each sparse prefill forward to :func:`attend` first; whatever it
declines the per-row kernel serves as before.  What group size pays depends
on how much neighbouring rows of a real prompt agree, which
``MTPLX_QWEN4_PREFILL_SELECT_STATS`` measures.

A product is as wide as the widest union among the groups computed together,
so one group whose rows disagree widens its neighbours' products.
``max_union_blocks`` bounds that: past it the function returns ``None`` and
the caller keeps the per-row kernel.  The groups are computed ``slice_rows``
query rows at a time, each slice evaluated before the next is built, so the
gathered keys and values and the score matrix of one slice are all that is
alive (measured alone at 4,096 rows and groups of 16: 2.6 GB for the whole
forward at once); it must therefore not be called while a graph is traced.
"""

from __future__ import annotations

import os

import mlx.core as mx

_ENV = "MTPLX_QWEN4_PREFILL_SPARSE_GROUPS"
_ENV_MAX_UNION = "MTPLX_QWEN4_PREFILL_SPARSE_GROUPS_MAX_UNION"
_ENV_SLICE = "MTPLX_QWEN4_PREFILL_SPARSE_GROUPS_SLICE_ROWS"
_STATS: dict[str, int] = {"served": 0, "declined": 0}

BLOCK_TOKENS = 4
TOP_K_BLOCKS = 512
GQA = 12
_BIG = 1 << 30


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def stats() -> dict[str, int]:
    """Sparse prefill forwards this lane served, and those it handed back."""

    return dict(_STATS)


def attend(queries, keys, values, block_ids, block_valid, *, pos_start, total_tokens, scale):
    """The model's entry: :func:`sparse_groups` under the switches, for a
    prefill forward that is not being traced; ``None`` hands the forward back."""

    group = _env_int(_ENV, 0)
    if group < 2:
        return None
    from mtplx.attention_context import current_attention_phase
    from mtplx.compile_state import in_compiled_step_body

    out = None
    if current_attention_phase() == "prefill" and not in_compiled_step_body():
        out = sparse_groups(
            queries, keys, values, block_ids, block_valid,
            pos_start=int(pos_start), total_tokens=int(total_tokens), scale=float(scale),
            group=group,
            max_union_blocks=_env_int(_ENV_MAX_UNION, 1024),
            slice_rows=_env_int(_ENV_SLICE, 1024),
        )
    _STATS["served" if out is not None else "declined"] += 1
    return out


def union_blocks(block_ids: mx.array, block_valid: mx.array, *, pos_start: int, group: int):
    """Per group of ``group`` rows: the sorted distinct selected blocks.

    Returns ``(union [groups, cap], sizes [groups])`` with ``union`` padded by
    a large sentinel.  A slot counts only where it is valid and names a block
    that is complete at its row (the per-row kernel's own rule).
    """

    rows = int(block_ids.shape[0])
    groups = rows // group
    positions = pos_start + mx.arange(rows)
    complete = ((positions + 1) // BLOCK_TOKENS)[:, None]
    ok = block_valid & (block_ids >= 0) & (block_ids < complete)
    ids = mx.where(ok, block_ids, _BIG)
    flat = mx.sort(ids.reshape(groups, group * int(block_ids.shape[1])), axis=1)
    first = mx.concatenate(
        [mx.ones((groups, 1), dtype=mx.bool_), flat[:, 1:] != flat[:, :-1]], axis=1
    ) & (flat < _BIG)
    sizes = first.sum(axis=1)
    union = mx.sort(mx.where(first, flat, _BIG), axis=1)
    return union, sizes, ids


def sparse_groups(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    block_ids: mx.array,
    block_valid: mx.array,
    *,
    pos_start: int,
    total_tokens: int,
    scale: float,
    group: int = 16,
    max_union_blocks: int = 1024,
    slice_rows: int = 1024,
):
    """The per-row kernel's result for ``[1, 24, S, 256]`` queries, computed a
    group of rows at a time, or ``None`` when it does not apply (rows not a
    multiple of the group, or a group whose union passes the bound)."""

    _, heads, rows, dim = (int(x) for x in queries.shape)
    kv_heads = int(keys.shape[1])
    if group < 2 or rows % group or heads != kv_heads * GQA:
        return None
    union, sizes, ids = union_blocks(block_ids, block_valid, pos_start=pos_start, group=group)
    mx.eval(union, sizes, ids)
    widest = int(sizes.max().item())
    if widest == 0 or widest > max_union_blocks:
        return None
    per_slice = max(1, int(slice_rows) // group)
    groups = rows // group
    outs = []
    for g0 in range(0, groups, per_slice):
        g1 = min(groups, g0 + per_slice)
        out = _slice(
            queries[:, :, g0 * group : g1 * group],
            keys,
            values,
            union[g0:g1],
            int(sizes[g0:g1].max().item()),
            ids[g0 * group : g1 * group],
            pos_start=pos_start + g0 * group,
            total_tokens=total_tokens,
            scale=scale,
            group=group,
        )
        mx.eval(out)
        outs.append(out)
    return outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)


def _slice(queries, keys, values, union, width, ids, *, pos_start, total_tokens, scale, group):
    _, heads, rows, dim = (int(x) for x in queries.shape)
    kv_heads = int(keys.shape[1])
    groups = rows // group
    width = max(1, width)
    union = union[:, :width]
    live = union < _BIG

    # Where each block sits in its group's union, as a table over blocks; the
    # last column takes every invalid slot.
    n_blocks = (int(total_tokens) + BLOCK_TOKENS - 1) // BLOCK_TOKENS + 1
    table = mx.full((groups, n_blocks + 1), width, dtype=mx.int32)
    table = mx.put_along_axis(
        table,
        mx.where(live, union, n_blocks),
        # a padded union slot writes the "nowhere" column into the table's
        # own last entry, so an invalid slot can never land on a real one
        mx.where(live, mx.arange(width, dtype=mx.int32)[None, :], width),
        axis=1,
    )
    slots = int(ids.shape[1])
    lookup = mx.where(ids < _BIG, ids, n_blocks).reshape(groups, group * slots)
    where = mx.take_along_axis(table, lookup, axis=1).reshape(groups, group, slots)
    selected = mx.put_along_axis(
        mx.zeros((groups, group, width + 1), dtype=mx.bool_),
        where,
        mx.ones((groups, group, slots), dtype=mx.bool_),
        axis=2,
    )[:, :, :width]
    block_mask = mx.repeat(selected, BLOCK_TOKENS, axis=2)  # [groups, group, width*4]

    # The causal tail: tokens of the block a row is still inside.  For a group
    # they lie in one short span after the group's first complete block.
    positions = (pos_start + mx.arange(rows)).reshape(groups, group)
    tail_start = ((positions + 1) // BLOCK_TOKENS) * BLOCK_TOKENS
    span = group + BLOCK_TOKENS - 1
    tail_tokens = tail_start[:, :1] + mx.arange(span)[None, :]  # [groups, span]
    tail_mask = (
        (tail_tokens[:, None, :] >= tail_start[:, :, None])
        & (tail_tokens[:, None, :] <= positions[:, :, None])
        & (tail_tokens[:, None, :] < int(total_tokens))
    )

    block_tokens = (
        mx.where(live, union, 0)[:, :, None] * BLOCK_TOKENS + mx.arange(BLOCK_TOKENS)[None, None, :]
    ).reshape(groups, width * BLOCK_TOKENS)
    tokens = mx.concatenate(
        [block_tokens, mx.minimum(tail_tokens, int(total_tokens) - 1)], axis=1
    ).astype(mx.int32)
    mask = mx.concatenate([block_mask, tail_mask], axis=2)  # [groups, group, n_keys]
    n_keys = int(tokens.shape[1])

    # keys/values [1, kv, capacity, dim] -> [groups, kv, n_keys, dim]
    flat_tokens = tokens.reshape(-1)
    k_sel = mx.take(keys[0], flat_tokens, axis=1).reshape(kv_heads, groups, n_keys, dim).transpose(1, 0, 2, 3)
    v_sel = mx.take(values[0], flat_tokens, axis=1).reshape(kv_heads, groups, n_keys, dim).transpose(1, 0, 2, 3)

    # the twelve heads of a KV head ride in the row axis
    q = queries[0].reshape(kv_heads, GQA, groups, group, dim).transpose(2, 0, 1, 3, 4)
    q = q.reshape(groups, kv_heads, GQA * group, dim)
    wide_mask = mx.broadcast_to(mask[:, None, None, :, :], (groups, 1, GQA, group, n_keys))
    wide_mask = wide_mask.reshape(groups, 1, GQA * group, n_keys)
    out = mx.fast.scaled_dot_product_attention(q, k_sel, v_sel, scale=scale, mask=wide_mask)
    out = out.reshape(groups, kv_heads, GQA, group, dim).transpose(1, 2, 0, 3, 4)
    return out.reshape(1, heads, rows, dim)
