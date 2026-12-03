"""Launch cut ``qsa_draft_rows``: a draft step's attention over its visible rows only (12 Nov 2026).

Past 32K rows a draft step of Flash-Next's draft head attends at one row over
2,051 visible rows of its history with a boolean mask, and the stock call
walks every row to read the mask. The cut runs MLX's own two passes (read
from the installed header) over a list of the visible rows. This file pins:

* the block count MLX picks, as measured on the M5 Max;
* the lists: every visible row once, in the block that owns it, ascending;
* the row-list attention gives the stock call's bits at both block counts the
  cut meets (512 to 64K rows, 1,024 above), at the head's own shape;
* a draft step of the head's attention module (its geometry, random weights,
  its own cache filled past 32K rows) gives the same bits with the cut and
  without it, and counts the step; below 32K rows the cut leaves the step to
  the stock call; the mask the cut falls back to is the indexer's own mask.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.utils
import numpy as np
import pytest

from mtplx.kernels import launch_cuts
from mtplx.kernels import qsa_draft_rows as rows

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="the cut is a Metal kernel")


def test_the_block_count_is_the_one_mlx_picks_on_the_m5_max():
    table = {1024: 64, 2048: 128, 8192: 128, 8193: 256, 32768: 256, 32769: 512, 65536: 512, 65537: 1024,
             131072: 1024, 262144: 1024}
    for n, blocks in table.items():
        assert rows.blocks_for(n, 12, "applegpu_g17s") == blocks, n
    # Few query heads a KV head: the short walk at every length.
    assert rows.blocks_for(131072, 4, "applegpu_g17s") == 64


def _selection(rng, total, count=512):
    whole = total // 4
    chosen = np.sort(rng.choice(whole, count, replace=False)).astype(np.int32)
    return chosen, whole * 4


@gpu
def test_the_lists_hold_every_visible_row_once_in_its_block_ascending():
    rng = np.random.default_rng(3)
    total = 40003
    chosen, tail_start = _selection(rng, total)
    blocks = rows.blocks_for(total, 12, "applegpu_g17s")
    bucket, _first, _second, list_max = rows._kernels(blocks, len(chosen), 4)
    lists, counts = bucket(
        inputs=[mx.array(chosen), mx.array([tail_start, total], dtype=mx.int32)],
        output_shapes=[(blocks * list_max,), (blocks,)],
        output_dtypes=[mx.int32, mx.int32],
        grid=(blocks, 1, 1),
        threadgroup=(256, 1, 1),
        template=[("BLOCKS", blocks), ("SELECTED", len(chosen)), ("RATIO", 4), ("LIST_MAX", list_max)],
    )
    lists = np.asarray(lists).reshape(blocks, list_max)
    counts = np.asarray(counts)
    visible = sorted({4 * int(j) + r for j in chosen for r in range(4)} | set(range(tail_start, total)))
    seen = []
    for b in range(blocks):
        mine = list(lists[b, : counts[b]])
        assert mine == sorted(mine)
        assert all(t % blocks == b for t in mine)
        seen += mine
    assert sorted(seen) == visible


@gpu
@pytest.mark.parametrize("total", [32769, 65537], ids=["512_blocks", "1024_blocks"])
def test_the_row_list_attention_gives_the_stock_bits(total):
    rng = np.random.default_rng(total)
    hkv = 2 if total < 65536 else 1
    keys = mx.random.normal((1, hkv, total + 61, 256), dtype=mx.bfloat16, key=mx.random.key(1))
    values = mx.random.normal((1, hkv, total + 61, 256), dtype=mx.bfloat16, key=mx.random.key(2))
    q = mx.random.normal((1, 12 * hkv, 1, 256), dtype=mx.bfloat16, key=mx.random.key(3))
    chosen, tail_start = _selection(rng, total)
    visible = np.zeros(total, dtype=bool)
    for j in chosen:
        visible[4 * j : 4 * j + 4] = True
    visible[tail_start:] = True
    mask = rows.dense_mask(mx.array(chosen), tail_start, total, 4)
    assert np.array_equal(np.asarray(mask).reshape(-1), visible)
    scale = 256 ** -0.5
    stock = mx.fast.scaled_dot_product_attention(
        q, keys[:, :, :total, :], values[:, :, :total, :], scale=scale, mask=mask
    )
    got = rows.attention(q, keys, values, mx.array(chosen), tail_start, total, scale)
    assert launch_cuts.bits_equal(got, stock)


def _head_attention():
    from mtplx.models import qwen4_exp as Q

    text = Q.TextArgs(hidden_size=256)
    mx.random.seed(0)
    attn = Q.Attention(text)
    attn.update(mlx.utils.tree_map(lambda p: (p * 0.05).astype(mx.bfloat16), attn.parameters()))
    attn.eval()
    mx.eval(attn.parameters())
    return Q, attn


def _filled_cache(Q, attn, total: int):
    from mtplx.attention_context import attention_phase

    cache = Q.QSACache(compress_ratio=4)
    done = 0
    with attention_phase("prefill"):
        while done < total:
            n = min(4096, total - done)
            x = mx.random.normal((1, n, 256), dtype=mx.bfloat16, key=mx.random.key(done + 7))
            token = Q._QSA_HISTORY_ONLY.set(True)
            try:
                attn(x, cache)
            finally:
                Q._QSA_HISTORY_ONLY.reset(token)
            mx.eval(cache.kv.keys, cache.kv.values, cache.raw_keys, cache.pooled, cache.pooled_f32_t)
            done += n
    return cache


def _step(attn, cache, x):
    out = attn(x, cache)
    mx.eval(out)
    cache.trim(1)
    return out


@gpu
def test_a_draft_step_gives_the_stock_bits_and_short_histories_keep_the_stock_call(monkeypatch):
    Q, attn = _head_attention()
    x = mx.random.normal((1, 1, 256), dtype=mx.bfloat16, key=mx.random.key(99))
    launch_cuts.reset_for_tests()
    for total, expect_cut in ((32771, True), (32000, False)):
        cache = _filled_cache(Q, attn, total)
        monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "0")
        stock = _step(attn, cache, x)
        monkeypatch.setenv("MTPLX_QWEN4_LAUNCH_CUTS", "a,+qsa_draft_rows")
        before = launch_cuts.report().get(rows.CUT, {}).get("engaged", 0)
        cut = _step(attn, cache, x)
        after = launch_cuts.report()[rows.CUT]
        assert after["proven"] is True, after
        assert launch_cuts.bits_equal(cut, stock), total
        assert after["engaged"] - before == (1 if expect_cut else 0), (total, after)
        del cache
        mx.clear_cache()


@gpu
def test_the_fallback_mask_is_the_indexers_own_mask(monkeypatch):
    Q, attn = _head_attention()
    total = 32775
    cache = _filled_cache(Q, attn, total - 1)
    x = mx.random.normal((1, 1, 256), dtype=mx.bfloat16, key=mx.random.key(5))
    indexer = attn.indexer
    pos = cache.offset
    mask = indexer(x, pos, cache)
    # The same call (the indexer writes its key row and leaves the offset) with
    # the cut asking: the selection, then the mask made from it.
    token = Q._QSA_DRAFT_ROWS.set(True)
    try:
        selection = indexer(x, pos, cache)
    finally:
        Q._QSA_DRAFT_ROWS.reset(token)
    assert isinstance(selection, tuple) and selection[0] == "draft_rows"
    _, chosen, tail_start = selection
    rebuilt = rows.dense_mask(chosen, tail_start, total, 4)
    assert tuple(rebuilt.shape) == tuple(mask.shape)
    assert bool(mx.all(rebuilt == mask).item())
