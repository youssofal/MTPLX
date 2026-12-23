"""Nano MTP can reuse a checked graph without changing the attention reduction."""

import mlx.core as mx

from mtplx.graphbank import SPARSE_CAPACITY_STEP, promote_kv_cache_offsets, verify_growth_grant
from mtplx.kernels import nemochonk_dsa as dsa
from mtplx.models.nemochonk import NemoChonkDSACache


def _promote(tokens, budget, *, dense_limit=2048):
    cache = NemoChonkDSACache(head_dim=256, index_head_dim=128, dense_limit=dense_limit)
    cache.append_indexer_rows(mx.ones((1, tokens, cache.idx_row_width), dtype=mx.uint8))
    cache.append_kv_rows(mx.ones((1, tokens, cache.kv_row_width), dtype=mx.uint8))
    grant = verify_growth_grant(6, budget)
    assert promote_kv_cache_offsets(
        [cache], reserve_tokens=3, initial_reserve_tokens=grant
    ) == (1, {})
    return cache


def test_short_chat_reuses_background_verify_layout(monkeypatch):
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", raising=False)
    with mx.stream(mx.cpu):
        warm = _promote(512, 8)
        chat = _promote(22, 4096)
        assert [a.shape for a in warm.state_leaves] == [a.shape for a in chat.state_leaves]
        assert warm.capacity == chat.capacity == 575
        assert _promote(64, 4096).capacity > chat.capacity
        assert _promote(22, 4096, dense_limit=530).capacity == SPARSE_CAPACITY_STEP
        for dual in (False, True):
            monkeypatch.setattr(dsa.nax_detect, "dual_die_gpu", lambda: dual)
            for width in range(1, 7):
                splits = dsa._choose_split_kv(width, chat.capacity, None)
                assert splits == dsa._choose_split_kv(width, 526, None)
                assert splits == dsa._choose_split_kv(width, 534, None)
        warm.demote_tensor_offset()
        assert warm.capacity == warm.idx_k_cache.shape[1] == 526
        assert warm.offset == warm.idx_offset == 512


def test_padding_preserves_original_growth_and_rows(monkeypatch):
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", raising=False)
    with mx.stream(mx.cpu):
        chat = _promote(22, 4096)
        chat.offset = chat.idx_offset = 532
        assert promote_kv_cache_offsets([chat], reserve_tokens=3) == (0, {})
        assert chat.capacity == chat.idx_k_cache.shape[1] == 2 * 534
        chat.demote_tensor_offset()
        assert chat.capacity == 2 * 534 and chat.offset == chat.idx_offset == 532
        assert all(mx.all(a[:, :22, :] == 1).item() for a in chat.state)


def test_long_chats_grow_by_whole_steps_and_turns_share_one_size(monkeypatch):
    """Doubling cost another 0.5 GB at 100K, and every turn's own size recorded its programs again."""
    monkeypatch.delenv("MTPLX_COMPILED_VERIFY_GROWTH_RESERVE", raising=False)
    step = SPARSE_CAPACITY_STEP
    with mx.stream(mx.cpu):
        assert {_promote(n, 4096).capacity for n in (2049, 2560, 9000, step - 512)} == {step}
        assert _promote(step - 511, 4096).capacity == 2 * step
        chat = _promote(2 * step + 100, 4096)
        assert chat.capacity == 3 * step
        for full in (3, 4):  # the last rows of a step, then one round more
            chat.offset = chat.idx_offset = full * step - 3
            assert promote_kv_cache_offsets([chat], reserve_tokens=3) == (0, {})
            assert chat.capacity == full * step
            chat.offset = chat.idx_offset = full * step - 2
            assert promote_kv_cache_offsets([chat], reserve_tokens=3) == (0, {})
            assert chat.capacity == chat.idx_k_cache.shape[1] == (full + 1) * step
        chat.demote_tensor_offset()
        assert all(mx.all(a[:, : 2 * step + 100, :] == 1).item() for a in chat.state)
        # Leaving the dense phase goes straight to one whole step.
        short = _promote(22, 4096)
        short.offset = short.idx_offset = 532
        promote_kv_cache_offsets([short], reserve_tokens=3)
        short.offset = short.idx_offset = 1066
        promote_kv_cache_offsets([short], reserve_tokens=3)
        assert short.capacity == step
