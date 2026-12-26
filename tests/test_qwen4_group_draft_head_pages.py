"""The draft head's context on pages drafts and repairs exactly like one rectangle per group."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx.batching import penalties
from mtplx.batching.qwen4_mtp_graph import RoundGraph
from mtplx.engine.site import ReadPastItsRows, load_early
from mtplx.models import qwen4_exp as q4
from tests.test_v321_w2a3_native_ar_64lane import _build_mini_qwen4_lm

# The engine must see every kernel this process compiles, or it refuses the steps that launch it.
load_early()

PAGE = 16


def _single(rows: int, seed: int, dtype) -> q4.QSACache:
    cache = q4.QSACache(4)
    keys = mx.random.split(mx.random.key(seed), 4)
    cache.kv.keys = mx.random.normal((1, 2, rows, 32), key=keys[0]).astype(dtype)
    cache.kv.values = mx.random.normal((1, 2, rows, 32), key=keys[1]).astype(dtype)
    cache.raw_keys = mx.random.normal((1, rows, 32), key=keys[2]).astype(dtype)
    cache.pooled = mx.random.normal((1, rows // 4, 32), key=keys[3]).astype(dtype)
    cache.kv.offset, cache.pooled_len = rows, rows // 4
    return cache


def _rows(cache, slot: int, upto: int) -> list[np.ndarray]:
    one = q4.extract_qwen4_slot_cache([cache], slot)[0]
    return [np.array(a.astype(mx.float32)) for a in (one.kv.keys[:, :, :upto], one.kv.values[:, :, :upto], one.raw_keys[:, :upto])]


@pytest.mark.parametrize("lengths", [(40, 46, 31), (9, 14, 15)], ids=["block scores", "short"])
@pytest.mark.parametrize("depth", [1, 3])
def test_a_paged_head_drafts_what_a_rectangle_drafts(lengths, depth) -> None:
    lm = _build_mini_qwen4_lm(page_budget=16)
    lm.set_dtype(mx.float32)
    n, width = len(lengths), depth + 1
    mx.random.seed(5)
    hidden = mx.random.normal((n, 1, lm.args.hidden_size * lm.args.hc_count))
    draws = penalties.beside(mx.random.uniform(shape=(n, 3, width)), penalties.laws([None] * n), (), (), 0)
    cursor = mx.array([[7 + i, 0, rows, 0] for i, rows in enumerate(lengths)], dtype=mx.int32)
    singles = [_single(rows, 20 + i, mx.float32) for i, rows in enumerate(lengths)]
    long = max(lengths) + width > 16

    def run(paged: bool):
        head = q4.merge_qwen4_caches([[c] for c in singles], paged=paged, page_size=PAGE)[0]
        head.indexer_budget = 16
        if paged:
            pages = (head.replay_page_table(), *head.ensure_tail_pages_writable(width))
            pages = (head.replay_page_table(), *pages[1:])
            table = int(pages[0].shape[1])
            graph = RoundGraph(
                lm, depth, 0, table * head.bpp if long else 0,
                paged_page_size=PAGE, paged_dense_cap=PAGE, draft_dense_cap=min(table * PAGE, 16 + PAGE),
            )
            leaves = head.k_pages, head.v_pages, head.raw_pages, head.pooled_pages
        else:
            pages = ()
            head._ensure_kv_capacity(64, head.keys, head.values)
            head._ensure_raw_capacity(64, head.raw_keys)
            head._ensure_pooled_capacity(16, head.raw_keys)
            graph = RoundGraph(lm, depth, 0, int(head.pooled.shape[1]) if long else 0)
            leaves = head.keys, head.values, head.raw_keys, head.pooled
        ids, *rest = graph.draft(cursor, hidden, draws, *leaves, *pages)
        bank = rest[-4:]
        # The check's repair: the same rows again from the target's hidden states, one row on.
        cache = graph._head_cache(tuple(bank), cursor[:, 2] + 1, cursor[:, 2], pages)
        wide = mx.random.normal((n, depth, hidden.shape[-1]), key=mx.random.key(9))
        graph._history(cache, wide, ids[:, 1:])
        bank = cache.leaves()
        mx.eval(ids, bank)
        for name, leaf in zip(("k_pages", "v_pages", "raw_pages", "pooled_pages") if paged else ("keys", "values", "raw_keys", "pooled"), bank):
            setattr(head, name, leaf)
        head.offsets = [rows + width for rows in lengths]
        head.pooled_lens = [rows // 4 for rows in lengths]
        return np.array(ids), [_rows(head, i, rows + width) for i, rows in enumerate(lengths)]

    ids, banks = run(False)
    paged_ids, paged_banks = run(True)
    assert (ids == paged_ids).all()
    for a, b in zip(banks, paged_banks):
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, atol=1e-5)


@pytest.mark.parametrize("paged", [False, True], ids=["rectangle", "pages"])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_one_stage_round_can_be_checked_on_the_banks_it_wrote(paged, depth) -> None:
    """The engine's first replay of a step writes the live banks, and MLX then computes the reference on them.
    One bank must be the replay's own: a third draft may open an index block, whose key covers raw rows that
    the repair writes at the end of the same step."""

    lm = _build_mini_qwen4_lm(page_budget=16)
    lm.set_dtype(mx.float32)
    hidden = mx.random.normal((1, 1, lm.args.hidden_size * lm.args.hc_count), key=mx.random.key(1))
    draws = penalties.beside(mx.random.uniform(shape=(1, 3, depth + 1), key=mx.random.key(2)), penalties.laws([None]), (), (), 0)
    wide = mx.random.normal((1, depth, hidden.shape[-1]), key=mx.random.key(9))
    changed = []
    for rows in (40, 41, 42, 43):  # every place in a block of four
        head = q4.merge_qwen4_caches([[_single(rows, 20, mx.float32)]], paged=paged, page_size=PAGE)[0]
        head.indexer_budget, pages = 16, ()
        if paged:
            tail = head.ensure_tail_pages_writable(depth + 1)
            pages = head.replay_page_table(), *tail
            table = int(pages[0].shape[1])
            graph = RoundGraph(lm, depth, 0, table * head.bpp, paged_page_size=PAGE, paged_dense_cap=PAGE,
                               draft_dense_cap=min(table * PAGE, 16 + PAGE))
            banks = [head.k_pages, head.v_pages, head.raw_pages, head.pooled_pages]
        else:
            head._ensure_kv_capacity(64, head.keys, head.values)
            head._ensure_raw_capacity(64, head.raw_keys)
            head._ensure_pooled_capacity(16, head.raw_keys)
            graph = RoundGraph(lm, depth, 0, int(head.pooled.shape[1]))
            banks = [head.keys, head.values, head.raw_keys, head.pooled]
        cursor = mx.array([[7, 0, rows, 0]], dtype=mx.int32)
        # What earlier rounds left past the end of the history.
        banks[2] = mx.where(banks[2] == 0, mx.random.normal(banks[2].shape, key=mx.random.key(3)), banks[2])
        mx.eval(banks)

        def run(leaves):
            ids, *rest = graph.draft(cursor, hidden, draws, *(mx.array(np.array(a)) for a in leaves), *pages)
            cache = graph._head_cache(tuple(rest[-4:]), cursor[:, 2] + 1, cursor[:, 2], pages)
            graph._history(cache, wide, ids[:, 1:])
            return [np.array(a) for a in (ids, *cache.leaves())]

        first = run(banks)
        left = [mx.array(a) for a in first[1:]]
        same = [np.array_equal(a, b) for a, b in zip(first, run([*left[:2], banks[2], left[3]]))]
        assert all(same), (rows, same)
        changed.append([int((a != b).sum()) for a, b in zip(first, run(left))])
    assert changed == [[0] * 5, [0] * 5, [0, 0, 0, 0, 32 if depth == 3 else 0], [0] * 5]
    assert [w[0] for w in graph._windows("round") if isinstance(w, ReadPastItsRows)] == [6]
    assert not any(isinstance(w, ReadPastItsRows) for w in graph._windows("draft") + graph._windows("verify"))


@pytest.mark.skipif(mx.default_device() != mx.gpu, reason="the engine replays on the GPU")
@pytest.mark.parametrize("rows", [40, 9], ids=["block scores", "short"])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_a_draft_on_pages_is_served_by_the_engine_and_keeps_its_program_when_the_pool_grows(rows, depth) -> None:
    from mtplx.batching.qwen4_mtp import _Runner
    from mtplx.sampling import SamplerConfig

    lm, n, width = _build_mini_qwen4_lm(page_budget=16), 3, depth + 1
    runner = _Runner(lm)
    assert runner.disabled is None
    head = q4.merge_qwen4_caches([[_single(rows - i, 20 + i, mx.bfloat16)] for i in range(n)], paged=True, page_size=PAGE)[0]
    head.indexer_budget = 16
    law = penalties.laws([SamplerConfig(temperature=1.0, top_k=20, top_p=0.95)] * n)
    long, key, served = rows > 16, None, []
    hidden = mx.random.normal((n, 1, lm.args.hidden_size * lm.args.hc_count)).astype(mx.bfloat16)
    for step in range(9):
        if step == 6:
            head._grow_pool(head.pool_cap + 64, exact=True)
            mx.eval(q4.qwen4_cache_arrays(head))
        first, second = head.ensure_tail_pages_writable(width, bucket_pool=True)
        table = head.replay_page_table()
        if key is None:
            blocks = int(table.shape[1]) * head.bpp if long else 0
            program = RoundGraph(
                lm, depth, blocks, blocks, paged_page_size=PAGE, paged_dense_cap=2 * PAGE,
                draft_dense_cap=min(int(table.shape[1]) * PAGE, 16 + PAGE),
            ).compile("draft")
            key = n, depth, blocks, blocks, "trunk", int(table.shape[1]), False, (4, width, False), False
        cursor = mx.array([[7 + i, 0, o, 0] for i, o in enumerate(head.offsets)], dtype=mx.int32)
        stages = {}
        runner._execute("draft", key, program, [cursor, hidden, penalties.beside(mx.random.uniform(shape=(n, 3, width)), law, (), (), 0)], [head], None, stages,
                        extra_inputs=(table, first, second))
        served.append(stages["draft_replay"])
        head.offsets = [o + 1 for o in head.offsets]
        head.pooled_lens = [o // 4 for o in head.offsets]
    site = runner.sites["draft"]
    assert served[-1] == 1 and sum(served) >= 5, (served, site.report())
    assert served[6:] == [1, 1, 1], "a pool that grows keeps its program"
