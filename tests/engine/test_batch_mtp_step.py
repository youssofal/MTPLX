"""Host-side checks of the Qwen4 shared round at its scheduler boundary."""

from threading import Event
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.batching.qwen4_mtp import _STOP, request_stats
from mtplx.batching.v3_scheduler import V3DecodeStepResult


@pytest.mark.parametrize("all_copy", [False, True])
def test_cancelled_publication_and_private_terminal_logits(all_copy):
    from mtplx import _engine

    slots = tuple(
        SimpleNamespace(slot_id=i, metadata={}, decode_rounds_run=1, cancel_event=Event())
        for i in range(2)
    )
    slots[0].cancel_event.set()
    states = tuple(
        SimpleNamespace(extra=dict(pending_token=2, committed_tokens=[], capture_final_state=True))
        for _ in slots
    )
    # The second stream hit its budget after accepting one proposal.
    packet = mx.array([[1, 2, 2, 0, 5, 3, 5], [1, 2, 1, 2, 6, 4, -1]])
    logits = mx.arange(2 * 2 * 64).reshape(2, 2, 64)
    if all_copy:
        logits = logits[..., ::2]
    mx.eval(packet, logits)
    stages = {"verify_replay": 1, "copy_rounds" if all_copy else "draft_replay": 1}
    results, _ = _engine.batch_mtp_publish(
        states, slots, [], [], packet, mx.zeros((2, 1, 4)), logits, V3DecodeStepResult,
        _STOP, stages, 0 if all_copy else 1,
    )
    assert results[0].stop_reason == _STOP[3] and not results[0].emitted_token_ids
    assert not states[0].extra["committed_tokens"] and "last_logits" not in states[0].extra
    stats = request_stats(slots[0])
    assert not stats["context_copy_active"] and not stats["context_copy_drafted_tokens"]
    assert stats["draft_total_rounds"] == stats["draft_native_rounds"] == int(not all_copy)
    row = states[1].extra["last_logits"]
    np.testing.assert_array_equal(np.asarray(row), np.asarray(logits)[1:2, 1:2, :])
    assert not np.shares_memory(np.asarray(row), np.asarray(logits))
