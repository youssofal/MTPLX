"""Rounds of several Inkling chats are proved while the server is idle, so that a group finds all of them ready."""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx import rehearsal
from mtplx.engine import runtime as engine
from mtplx.models.inkling import batch_generation as batch, group_rehearsal
from mtplx.models.inkling.dflash2 import DFlash2Bridge, batch_decision
from mtplx.models.inkling.dflash2.bridge import GPU_VERIFY_ENV
from mtplx.models.inkling.dflash2.model import DRAFT_REPLAY_ENV
from mtplx.models.inkling.fast.batch_kernels import _choose_attention_splits
from mtplx.models.inkling.fast.state import BANK_STEP, round_up
from mtplx.sampling import SamplerConfig
from tests.test_inkling_w8_batch_dflash2_cpu import (
    _TinyInklingRuntime, _make_tiny_dflash2_drafter, _make_tiny_inkling_model,
)


def _state(rt=None, *, chats=8, window=1 << 20):
    rt = rt or SimpleNamespace(dflash2=SimpleNamespace(max_tree_width=16))
    return SimpleNamespace(
        runtime=rt, context_window=window, lock=nullcontext(),
        inkling_mtp_batch_service=SimpleNamespace(decode_batch_max=chats, unproved=None))


@pytest.mark.parametrize("nax", [True, False])
def test_the_plan_holds_every_round_a_group_can_meet(nax):
    budget = SimpleNamespace(nax=nax, long_global_tiled=True)  # as every Mac loads it
    rt = SimpleNamespace(dflash2=SimpleNamespace(max_tree_width=16, budget=budget))
    key = lambda chats, longest, width: (
        chats, round_up(longest + width, BANK_STEP), _choose_attention_splits(longest, 0, batch_size=chats), width)
    plan = group_rehearsal.steps(rt, 8, 1 << 20)
    proved = {key(s.chats, s.longest, s.width) for s in plan}
    assert len(proved) == len(plan) and all(key(*s[::2], s.width)[1] == s.bank for s in plan)
    for chats in range(1, 9):
        for longest in range(1, 8 * BANK_STEP - 8 if chats <= 4 else 4 * BANK_STEP - 8):
            assert key(chats, longest, group_rehearsal._width(rt, chats, longest)) in proved, (chats, longest)
    opening = [group_rehearsal._opening(s) for s in plan]  # what the first group needs, first
    assert opening == sorted(opening, reverse=True) and [(s.chats, s.bank) for s in plan[:3]] == [(2, BANK_STEP)] * 3
    assert {(s.chats, s.bank // BANK_STEP) for s in plan[: sum(opening)]} == {(n, k) for n in (1, 2, 3, 4) for k in (1, 4)}
    assert {s.chats for s in group_rehearsal.steps(rt, 3, 6000)} == {1, 2, 3}  # no larger group, no longer chat
    assert max(s.bank for s in group_rehearsal.steps(rt, 3, 6000)) == 2 * BANK_STEP


def test_a_request_comes_first_and_the_plan_goes_on_where_it_was(monkeypatch):
    left, seen = [True, True, None, True], []
    monkeypatch.setattr(group_rehearsal, "_prove", lambda rt, step, stop: seen.append(step) or (left.pop(0) if left else True))
    monkeypatch.setattr(group_rehearsal, "estimate_inkling_batch_kv_bytes", lambda rt, lengths, **_: {
        "total_peak_delta_bytes": sum(lengths)})
    monkeypatch.setattr(group_rehearsal.engine_runtime, "enabled", lambda: True)
    monkeypatch.setattr(rehearsal, "STEPS", [])
    group_rehearsal.add(lambda _state: 1 << 40)
    first, rest = rehearsal.STEPS
    assert first.order < 10 < rest.order  # before and after the sizes a chat alone grows through
    state = _state(chats=2, window=5000)
    assert first.run(state, lambda: False) is False
    assert len(seen) == 3 and state.inkling_mtp_batch_service.unproved[0] == seen[2]
    assert first.run(state, lambda: False) is True and seen[3] == seen[2] and {s.bank for s in seen} == {BANK_STEP}
    assert rest.run(state, lambda: False) is True and max(s.bank for s in seen) == 2 * BANK_STEP
    assert not state.inkling_mtp_batch_service.unproved
    # A Mac without room for two chats of 4,096 tokens proves the shorter ones.
    seen.clear()
    assert group_rehearsal.run(state := _state(chats=2, window=5000), lambda: False, lambda _state: 4096) is True
    assert seen and all(sum([s.longest] * s.chats) <= 4096 for s in seen)
    state.runtime.dflash2 = None
    state.inkling_mtp_batch_service.unproved = None
    assert group_rehearsal.run(state, lambda: False, lambda _state: 0) is True  # no drafter: other rounds


gpu = pytest.mark.skipif(
    os.environ.get("MLX_DEFAULT_DEVICE", "").lower() == "cpu" or not (mx.metal.is_available() and engine.available()),
    reason="requires the native engine and a GPU (MLX_DEFAULT_DEVICE != cpu)")


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_a_groups_probabilities_have_the_bits_of_each_chat_alone(dtype):
    vocab, trees = 201_024, [group_rehearsal._chain(1, 6)] * 4
    logits = (mx.random.normal((4, 6, vocab), key=mx.random.key(3)) * 3).astype(dtype)
    nodes = [batch_decision._build_node_support(t, row, vocab) if t.children_of[row] else None for t in trees for row in range(6)]
    probs, _ = batch_decision._read_rows(logits, list(range(24)), trees, nodes, [0.5] * 24, [1] * 24, ())
    for i, node in enumerate(nodes):
        if node:
            row = logits.reshape(24, vocab)[i].astype(mx.float32)
            mass = mx.exp(row - mx.max(row))
            assert probs[i, 0] == mass[int(node[0][0])].item() / mx.sum(mass).item(), i


@gpu
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_no_round_of_a_group_leaves_the_engine_and_the_words_stay_the_same(monkeypatch, dtype):
    model, cfg = _make_tiny_inkling_model(dtype=dtype)
    drafter = _make_tiny_dflash2_drafter(cfg["text_config"], sliding_window=64, dtype=dtype)
    rt = _TinyInklingRuntime(model, DFlash2Bridge(drafter, max_tree_width=8, nax=False))
    state = _state(rt, chats=4, window=4096)
    assert group_rehearsal.run(state, lambda: False, lambda _state: 1 << 40) is True

    # Chats of different lengths that end one after the other: groups of four, three and two, then one alone. Words the
    # small model knows: a number beyond its table reads whatever memory lies behind it.
    vocab = int(cfg["text_config"]["vocab_size"])
    law = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)
    asked = [
        batch.InklingBatchRequest(
            str(i), tuple(np.random.default_rng(i).integers(1, vocab, 39 + 130 * i).tolist()), 12 + 9 * i, law, seed=5 + i,
            stop_token_ids=frozenset())
        for i in range(4)
    ]
    answers = batch.generate_batch(rt, asked)
    monkeypatch.setenv(DRAFT_REPLAY_ENV, "off")  # drafted by Python, each chat's words decided alone
    monkeypatch.setenv(GPU_VERIFY_ENV, "off")
    assert [a.tokens for a in answers] == [a.tokens for a in batch.generate_batch(rt, asked)]
    for answer in answers:
        stats = answer.stats
        assert set(stats.inkling_draft_sampling["decisions"]) == {"shared_unfiltered"}
        assert stats.draft_total_rounds and stats.draft_native_rounds == stats.draft_total_rounds, stats.decline_counters
        assert stats.verify_total_rounds and stats.verify_native_rounds == stats.verify_total_rounds, stats.decline_counters
