"""Nano's chats, and the start-up warm-up before them, share a few cache sizes, so their programs are already recorded."""

import mlx.core as mx
import pytest

from mtplx.graphbank import SPARSE_CAPACITY_STEP as STEP
from mtplx.graphbank import promote_kv_cache_offsets, verify_growth_grant
from mtplx.models.nemochonk import NemoChonkDSACache


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch):
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", raising=False)
    with mx.stream(mx.cpu):
        yield


def _promote(tokens, budget=4096):
    cache = NemoChonkDSACache(head_dim=256, index_head_dim=128, dense_limit=2048)
    cache.append_indexer_rows(mx.ones((1, tokens, cache.idx_row_width), dtype=mx.uint8))
    cache.append_kv_rows(mx.ones((1, tokens, cache.kv_row_width), dtype=mx.uint8))
    grant = verify_growth_grant(6, budget)
    assert promote_kv_cache_offsets([cache], reserve_tokens=3, initial_reserve_tokens=grant) == (1, {})
    return cache


def _write_until(cache, tokens):
    """The round that would check rows ``tokens`` to ``tokens + 2``."""
    cache.offset = cache.idx_offset = tokens
    assert promote_kv_cache_offsets([cache], reserve_tokens=3) == (0, {})
    assert cache.capacity == cache.idx_k_cache.shape[1]
    return cache.capacity


def test_every_short_chat_starts_at_the_size_the_warm_up_recorded():
    # The start-up ladder reads 512 and 2,560 tokens and writes a few.
    dense, sparse = _promote(512, budget=8), _promote(2560, budget=8)
    assert (dense.capacity, sparse.capacity) == (2048, STEP)
    assert {_promote(n).capacity for n in (1, 22, 64, 191, 700, 1068, 1536)} == {2048}
    assert {_promote(n).capacity for n in (1537, 2049, 9000, STEP - 512)} == {STEP}
    assert [a.shape for a in dense.state_leaves] == [a.shape for a in _promote(22).state_leaves]


def test_a_long_answer_grows_by_whole_steps_and_keeps_its_rows():
    chat = _promote(22)
    sizes = [_write_until(chat, n) for n in (532, 1066, 2045, 2046, STEP - 3, STEP - 2, 3 * STEP + 5)]
    assert sizes == [2048, 2048, 2048, STEP, STEP, 2 * STEP, 4 * STEP]
    chat.demote_tensor_offset()
    assert chat.capacity == 4 * STEP and chat.offset == chat.idx_offset == 3 * STEP + 5
    assert all(mx.all(a[:, :22, :] == 1).item() for a in chat.state)


@pytest.mark.parametrize("tokens", [300, 2100, STEP + 7])
def test_a_saved_chat_holds_its_own_rows_and_no_spare_ones(tokens):
    chat = _promote(tokens)
    before = [mx.array(a[:, :tokens, :]) for a in chat.state_leaves[:2]]
    mx.eval(before)
    chat.demote_tensor_offset(compact=True)
    saved = [a[...] for a in chat.state]  # how the session bank keeps a chat
    assert (chat.offset, chat.idx_offset, chat.capacity) == (tokens, tokens, tokens)
    assert all(mx.array_equal(a, b).item() for a, b in zip(saved, before))
    del before, chat
    held = mx.get_active_memory()
    del saved
    assert held - mx.get_active_memory() < tokens * (528 + 132) + 65536
