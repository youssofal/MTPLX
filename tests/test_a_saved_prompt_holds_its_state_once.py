"""A saved prompt keeps its recurrent state in memory once.

The prompt is saved with a checkpoint at its end, which is its own state, and took a copy of that state besides: 64 MB
on Qwen4 35B for every saved prompt, and five agents leave dozens of them (26 December 2026).
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
import test_qwen4_batch_retry as chats
from mlx_lm.models.cache import ArraysCache

from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.models.qwen4_exp import QSACache
from mtplx.session_bank import SessionBank


@pytest.fixture(autouse=True)
def _on_the_processor():
    with mx.stream(mx.cpu):
        yield


def _buffers(state):
    return [np.array(leaf, copy=False).__array_interface__["data"][0] for leaf in state]


def _nbytes(state):
    return sum(leaf.nbytes for leaf in state)


def test_a_group_saves_a_prompt_and_the_state_at_its_end_in_one_buffer(monkeypatch):
    request = chats.V3RequestSpec

    def long_enough_to_be_saved(**asked):
        asked["metadata"]["generation_kwargs"]["commit_prompt_prefix_to_bank"] = True
        return request(**asked)

    monkeypatch.setattr(chats, "V3RequestSpec", long_enough_to_be_saved)
    with chats._stream() as (driver, bank, prefill, ids, _):
        prompts = {1: ids + [1] * 60, 2: ids + [3] * 90}
        for sid, prompt in prompts.items():
            prefill(sid, prompt, owner=f"main:agent:{sid}")
        saved = {len(entry.token_ids): entry for entry in bank._entries.values()}
        assert sorted(saved) == sorted(map(len, prompts.values()))
        for tokens, entry in saved.items():
            own, (_, point, _) = entry.cache_snapshot.states[1], entry.gdn_boundaries[-1]
            assert entry.gdn_boundaries[-1][0] == tokens and _buffers(own) == _buffers(point.states[1])

        # Both write on. Neither the prompts' states nor their restores hear of it.
        driver._sync_active_cohort((1, 2))
        for leaf in range(2):
            driver._active_cache[1][leaf] = driver._active_cache[1][leaf] * 0 - 1
        for tokens, entry in saved.items():
            assert [leaf.flatten()[0].item() for leaf in entry.cache_snapshot.states[1]] == [tokens, tokens]
        for sid, prompt in prompts.items():
            back = bank.restore(
                driver.state.runtime, prompt, mode="clone", session_id=f"main:agent:{sid}", allow_cold_fallback=False,
                cache_factory=driver.model.make_cache, mtp_cache_factory=driver.model.make_mtp_cache, require_mtp_history=False,
                hidden_variant=saved[len(prompt)].hidden_variant,
                mtp_history_policy=saved[len(prompt)].mtp_history_policy,
                template_hash="template", draft_head_identity="head", policy_fingerprint="policy",
            )
            assert back is not None and back.entry is saved[len(prompt)]
            assert not set(_buffers(back.cache[1].state)) & set(_buffers(saved[len(prompt)].cache_snapshot.states[1]))


def _chat(tokens):
    """A cache that has read ``tokens`` tokens, its rows small beside its state, as in a short prompt."""

    cache = [QSACache(4), ArraysCache(size=1)]
    rows = mx.zeros((1, 1, tokens, 4))
    cache[0].kv.update_and_fetch(rows, rows)
    cache[1][0] = mx.full((1, 1, 64, 64), float(tokens))
    return cache


def _put(bank, tokens, records, cache):
    return bank.put(
        runtime=SimpleNamespace(model_path="tiny", mtp_enabled=False), token_ids=[1 + i % 90 for i in range(tokens)],
        cache=cache, logits=mx.zeros((1, 8)), hidden=None, session_id="chat", gdn_boundaries=records,
    )


def test_the_state_at_the_end_counts_once_and_is_not_shed():
    cache = _chat(300)
    records = [(at, snapshot_untrimmable_cache(_chat(at)), None) for at in (100, 200)]
    end = (300, snapshot_untrimmable_cache(cache), None)
    state = _nbytes(end[1].states[1])

    roomy = SessionBank(max_entries=8, max_bytes=1 << 30, per_session_max_bytes=1 << 30)
    whole, without = _put(roomy, 300, [*records, end], cache), _put(roomy, 299, records, _chat(299))
    assert _buffers(whole.cache_snapshot.states[1]) == _buffers(end[1].states[1])
    assert whole.nbytes - without.nbytes < state / 8  # one token's rows

    # Room for the rows and one state: the older checkpoints go, and the one at the end costs nothing.
    base = whole.nbytes - 2 * state
    tight = SessionBank(max_entries=8, max_bytes=base + state // 2, per_session_max_bytes=1 << 30)
    entry = _put(tight, 300, [*records, end], cache)
    assert not entry.live_ref_only and [at for at, *_ in entry.gdn_boundaries] == [300] and entry.nbytes == base
