"""Somebody starts beside a chat that is writing its answer alone, with the same system prompt and tools.

The only copy of that chat is the cache the answer is written into, and it used to be closed for everybody until the
answer ended: a second OpenCode read 22,223 tokens again that were in memory (26 December 2026). CPU only, the real bank
and the verifier's own cache.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation as gen
from mtplx.graphbank import TensorOffsetQSACache
from mtplx.session_bank import SessionBank
from tests.test_block_draft_memory_lease import _cpu_device, _make_qsa_hybrid_cache, _make_stub_runtime  # noqa: F401

CHAT = list(range(3000))
ROWS = 4096


def rows(seed):
    return mx.random.normal((1, 1, ROWS, 8), key=mx.random.key(seed)).astype(mx.bfloat16)


@pytest.fixture
def writing(monkeypatch):
    """A chat of 3,000 tokens with checkpoints at 700, 1,900 and its end, and 40 tokens of its answer written."""
    monkeypatch.setenv("MTPLX_ONE_COPY", "1")
    runtime, bank = _make_stub_runtime(one_copy=True), SessionBank(max_bytes=128 << 20, per_session_max_bytes=64 << 20)
    cache = _make_qsa_hybrid_cache(len(CHAT), capacity=ROWS)
    plain = cache[0]
    plain.kv.keys, plain.kv.values, plain.raw_keys, plain.pooled = rows(1), rows(2), rows(3)[0], rows(4)[0][:, : ROWS // 4]
    mx.eval(plain.kv.keys, plain.kv.values, plain.raw_keys, plain.pooled)
    entry = bank.put(
        runtime=runtime, token_ids=CHAT, cache=cache, logits=mx.ones((1, 16)), hidden=None, hidden_variant="post_norm",
        keep_live_ref=True, session_id="chat", mtp_history_policy="cycle", snapshot_epoch=len(CHAT),
        gdn_boundaries=[(p, gen.snapshot_untrimmable_cache(_make_qsa_hybrid_cache(p)), None) for p in (700, 1900, len(CHAT))],
    )
    entry.being_written = True
    cache[0] = TensorOffsetQSACache.from_qsa_cache(plain, reserve_tokens=100, capacity_bucket=512)
    cache[0].kv.cache[2] = mx.array(len(CHAT) + 40, dtype=mx.int32)
    return bank, runtime, entry, cache


def take(bank, runtime, entry, prefix, session):
    return bank.restore_entry_prefix_cache(
        runtime, entry, prefix, mode="reference", session_id=session, cache_factory=lambda: _make_qsa_hybrid_cache(0)
    )


def test_a_second_chat_goes_on_from_the_shared_beginning(writing):
    bank, runtime, entry, cache = writing
    prompt = CHAT[:2100] + list(range(5000, 5400))
    found = bank.near_prefix_candidates(prompt, model_path=runtime.model_path, mtp_enabled=True, hidden_variant="post_norm", mtp_history_policy="cycle")
    assert [(who is entry, shared) for who, shared in found] == [(True, 2100)]
    copy, _draft, _mode, point, _hidden = take(bank, runtime, entry, 2100, "second")
    assert point == 1900 and copy[0].offset == 1900
    keys, values, raw, pooled = copy[0].state
    writer = cache[0]
    for mine, theirs in ((keys, writer.kv.keys[:, :, :1900]), (values, writer.kv.values[:, :, :1900]), (raw, writer.raw_keys[:, :1900]), (pooled, writer.pooled[:, :475])):
        assert mx.array_equal(mine, theirs).item()
    assert float(copy[1].state[0][0, 0]) == 1900.0  # the recurrent state of that checkpoint, not of the answer
    assert entry.cache_ref is cache and cache[0] is writer  # the chat keeps its place


def test_the_writer_still_writes_in_place(writing):
    """A second reader of its buffers would turn the next round into a copy of the whole chat."""
    bank, runtime, entry, cache = writing
    where = lambda: np.asarray(cache[0].kv.cache[0].view(mx.uint8)).__array_interface__["data"][0]
    before, borrowed = where(), take(bank, runtime, entry, 2100, "second")
    cache[0].kv.cache[0] = mx.slice_update(cache[0].kv.cache[0], mx.ones((1, 1, 1, 8), dtype=mx.bfloat16), mx.array(3040), axes=(2,))
    mx.eval(cache[0].kv.cache[0])
    assert where() == before and borrowed is not None


def test_a_cache_that_a_failed_round_left_behind_serves_nobody(writing):
    bank, runtime, entry, _cache = writing
    entry.being_written = False
    assert take(bank, runtime, entry, 2100, "second") is None
