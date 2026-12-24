"""Nano's chats, and the start-up warm-up before them, share a few cache sizes, so their programs are already recorded."""

import mlx.core as mx
import pytest

from mtplx.cache_state import restore_cache, snapshot_cache
from mtplx.graphbank import SPARSE_CAPACITY_STEP as STEP
from mtplx.graphbank import promote_kv_cache_offsets, verify_growth_grant
from mtplx.models.nemochonk import NemoChonkDSACache


@pytest.fixture(autouse=True)
def _on_the_cpu(monkeypatch):
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", raising=False)
    with mx.stream(mx.cpu):
        yield


def _chat():
    return NemoChonkDSACache(head_dim=256, index_head_dim=128, dense_limit=2048)


def _read(cache, tokens, rows=None):
    """``tokens`` more prompt tokens; every row is ones, or the given row bytes."""
    rows = mx.ones((1, tokens, 1), dtype=mx.uint8) if rows is None else rows
    cache.append_indexer_rows(mx.broadcast_to(rows, (1, tokens, cache.idx_row_width)))
    cache.append_kv_rows(mx.broadcast_to(rows, (1, tokens, cache.kv_row_width)))
    return cache


def _open(cache, budget=4096):
    grant = verify_growth_grant(6, budget)
    assert promote_kv_cache_offsets([cache], reserve_tokens=3, initial_reserve_tokens=grant) == (1, {})
    return cache


def _promote(tokens, budget=4096):
    return _open(_read(_chat(), tokens), budget)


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


@pytest.mark.parametrize(
    "saved, shared, new, size",
    [
        # The chat goes on.
        (1160, 1160, 40, 2048),
        (13300, 13300, 60, STEP),
        (61800, 61800, 60, 4 * STEP),
        # Only the start is shared: a new chat behind the same system prompt, a compaction, an edited message.
        (3200, 900, 40, 2048),
        (4 * STEP, 10500, 300, STEP),
        (4 * STEP, 3 * STEP, 5000, 4 * STEP),
    ],
)
def test_a_later_turn_opens_at_the_size_of_a_new_chat_of_its_length(saved, shared, new, size):
    old, added = ((mx.arange(n) % 125 + first).astype(mx.uint8)[None, :, None] for n, first in ((saved, 0), (new, 125)))
    bank = snapshot_cache([_read(_chat(), saved, old)])
    turn = _chat()
    restore_cache([turn], bank)  # the bank hands back the whole chat, then trims it
    turn.trim(saved - shared)
    _read(turn, new, added)
    fresh = _read(_chat(), shared + new)
    assert (turn.capacity, turn.idx_k_cache.shape[1]) == (fresh.capacity, fresh.capacity)  # the draft head opens from this
    assert _open(turn).capacity == _open(fresh).capacity == size
    text = mx.concatenate([old[:, :shared], added], axis=1)
    for rows in (turn.kv_cache, turn.idx_k_cache):
        assert mx.all(rows[:, : shared + new] == text).item()
    assert mx.all(bank.states[0][0] == old).item()
