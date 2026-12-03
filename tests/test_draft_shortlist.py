"""MTPLX_DRAFT_SHORTLIST: draft steps propose from a shortlist of the vocabulary.

Class B: the tokens of a seed change, the law of the answer must not. The
tests here are the set's own rules, the proposal being a distribution over
the shortlist and zero outside it, and the law of a scripted model whose
every transition probability is known, over 1,000 seeded runs.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import draft_shortlist
from mtplx import qwen4_draft_device_chain as chain
from mtplx.draft_shortlist import DraftShortlist
from mtplx.fast_sampling import sparse_distribution_from_mlx_logits
from mtplx.sampling import SamplerConfig

VOCAB = 96
WIDTH = 128
TOP_K = 8
SAMPLER = SamplerConfig(temperature=1.0, top_p=0.95, top_k=TOP_K)


def _table() -> np.ndarray:
    return np.random.default_rng(101).normal(0, 2.0, size=(VOCAB, VOCAB)).astype(np.float32)


def _packed_head() -> nn.QuantizedLinear:
    """An 8-bit head whose row v, fed the one-hot of token t, gives about table[t][v]:
    a draft that agrees with the scripted target up to its packing."""

    linear = nn.Linear(WIDTH, VOCAB, bias=False)
    weight = np.zeros((VOCAB, WIDTH), dtype=np.float32)
    weight[:, :VOCAB] = _table().T
    linear.weight = mx.array(weight)
    head = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=8)
    mx.eval(head.parameters())
    return head


class _Head:
    """The compact head's surface: its logits, and the stash of row and input."""

    def __init__(self, packed: nn.QuantizedLinear):
        self.packed = packed
        self._ids = mx.arange(VOCAB, dtype=mx.int32)
        self._vocab_rows = VOCAB
        self._last = None

    def __call__(self, x):
        dense = self.packed(x)
        self._last = (dense, dense, x)
        return dense

    def arm_prescatter_capture(self, enabled: bool) -> None:
        self._last = None

    def take_prescatter_row(self, dense):
        last, self._last = self._last, None
        return None if last is None or last[0] is not dense else last[1]

    def take_prescatter_input(self, dense):
        last, self._last = self._last, None
        return None if last is None or last[0] is not dense else last[2]


def _plan(head: _Head, *, top_p: float = 0.95):
    ids = np.arange(VOCAB, dtype=np.int64)
    return chain.SampledChainPlan(
        head=head, ids_np=ids, ids_mx=head._ids, rows=VOCAB, vocab_rows=VOCAB,
        top_k=TOP_K, temperature=1.0, top_p=top_p,
    )


def _one_hot(token: int):
    x = np.zeros((1, 1, WIDTH), dtype=np.float32)
    x[0, 0, token] = 1.0
    return mx.array(x)


def _shortlist(**sizes) -> tuple[DraftShortlist, _Head, nn.QuantizedLinear]:
    packed = _packed_head()
    head = _Head(packed)
    sizes = {"floor": 16, "cap": 32, "target_rounds": 4, **sizes}
    return DraftShortlist(_plan(head), packed, **sizes), head, packed


# ------------------------------------------------------------------ the set


def test_the_switch_is_off_unless_set(monkeypatch):
    monkeypatch.delenv(draft_shortlist.ENV, raising=False)
    assert not draft_shortlist.enabled()
    assert draft_shortlist.open_for(SimpleNamespace(model=None), object(), [1, 2, 3]) is None
    monkeypatch.setenv(draft_shortlist.ENV, "1")
    assert draft_shortlist.enabled()


def test_below_the_floor_the_usual_head_drafts():
    shortlist, _head, _packed = _shortlist()
    shortlist.note_context(range(10))
    assert shortlist.plan([]) is shortlist.base
    shortlist.note_round(3, 2)
    assert shortlist.report()["draft_steps"] == {"shortlist": 0, "whole_head": 3}
    assert shortlist.report()["accepted_drafts"] == {"shortlist": 0, "whole_head": 2}
    shortlist.note_context(range(10, 20))
    plan = shortlist.plan([])
    assert plan is not shortlist.base and plan.head is shortlist and not plan.ascending
    shortlist.note_round(3, 1)
    assert shortlist.report()["draft_steps"] == {"shortlist": 3, "whole_head": 3}
    assert shortlist.report()["size"] == 20


def test_the_newest_ids_are_kept_at_the_cap():
    shortlist, _head, _packed = _shortlist()
    shortlist.note_context(range(40))
    assert sorted(shortlist.ids().tolist()) == list(range(8, 40))
    shortlist.note_context([9])  # seen again: 9 is now the newest
    shortlist.note_context([50, 51])
    assert sorted(shortlist.ids().tolist()) == [9, *range(11, 40), 50, 51]
    assert len(shortlist) == 32 and shortlist.report()["rows"] == 32


def test_target_ids_expire_and_context_ids_do_not():
    shortlist, _head, _packed = _shortlist()
    shortlist.note_context(range(16))
    generated: list[int] = []
    shortlist.plan(generated)
    shortlist.note_targets(np.array([[60, 61], [62, 0]]))  # 0 is a context id too
    for _ in range(4):
        assert {60, 61, 62} <= set(shortlist.ids().tolist())
        shortlist.plan(generated)
    shortlist.note_targets(np.array([[61]]))  # read again: stays four more rounds
    shortlist.plan(generated)
    assert set(shortlist.ids().tolist()) == set(range(16)) | {61}
    generated.append(60)  # a generated token is context from the next round on
    shortlist.plan(generated)
    for _ in range(8):
        shortlist.plan(generated)
    assert set(shortlist.ids().tolist()) == set(range(16)) | {60}


def test_the_set_of_a_round_is_fixed_before_its_first_draft_step():
    shortlist, head, _packed = _shortlist()
    shortlist.note_context(range(16))
    plan = shortlist.plan([])
    table = plan.ids_np.copy()
    row = plan.head.take_prescatter_row(head(_one_hot(3)))
    shortlist.note_targets(np.array([[70, 71, 72]]))  # this round's verify read
    assert shortlist._plan is plan and np.array_equal(plan.ids_np, table)
    mx.eval(row)
    live = np.isfinite(np.asarray(row.astype(mx.float32)))
    assert sorted(plan.ids_np[live].tolist()) == list(range(16))  # 70..72 not yet
    later = shortlist.plan([])
    row = later.head.take_prescatter_row(head(_one_hot(3)))
    live = np.isfinite(np.asarray(row.astype(mx.float32)))
    assert sorted(later.ids_np[live].tolist()) == [*range(16), 70, 71, 72]


# ------------------------------------------------------------ the proposal


def test_the_rows_are_the_heads_own_rows():
    shortlist, head, packed = _shortlist()
    wanted = [5, 90, 17, 3, 44, 61, 2, 8, 30, 31, 32, 33, 70, 71, 72, 73, 12]
    shortlist.note_context(wanted)
    plan = shortlist.plan([])
    for token in (3, 50):
        x = _one_hot(token)
        row = plan.head.take_prescatter_row(head(x))
        full = packed(x).reshape(-1)
        mx.eval(row, full)
        row_np, full_np = np.asarray(row.astype(mx.float32)), np.asarray(full.astype(mx.float32))
        assert row_np.shape == (plan.rows,)
        for slot in range(plan.rows):
            if np.isfinite(row_np[slot]):
                assert abs(row_np[slot] - full_np[plan.ids_np[slot]]) <= 1e-4 * max(1.0, abs(full_np[plan.ids_np[slot]]))
        assert sorted(plan.ids_np[np.isfinite(row_np)].tolist()) == sorted(wanted)


@pytest.mark.parametrize("top_p", [0.95, 1.0])
def test_the_proposal_is_a_distribution_over_the_shortlist_and_zero_outside(top_p):
    packed = _packed_head()
    head = _Head(packed)
    shortlist = DraftShortlist(_plan(head, top_p=top_p), packed, floor=16, cap=32, target_rounds=4)
    members = list(range(0, 96, 4))[:20]
    shortlist.note_context(members)
    plan = shortlist.plan([])
    rng = np.random.default_rng(5)
    for token in (0, 7, 33, 95):
        support = chain.device_support(plan, head(_one_hot(token)))
        uniform = float(rng.random())
        predicted = chain.device_predict(plan, *support, mx.array(uniform, dtype=mx.float32))
        mx.eval(*support, predicted)
        q = chain.host_distribution(plan, *(np.asarray(leaf) for leaf in support))
        assert q is not None and abs(float(q.probs.sum()) - 1.0) < 1e-12
        assert set(q.token_ids.tolist()) <= set(members)
        for outside in set(range(VOCAB)) - set(members):
            assert q.probability(outside) == 0.0
        # The recorded probability is the restricted, renormalized one: the
        # draft sampler on the head's logits over the shortlist alone.
        logits = np.full(VOCAB, -np.inf, dtype=np.float32)
        full = np.asarray(packed(_one_hot(token)).reshape(-1).astype(mx.float32))
        logits[members] = full[members]
        want = sparse_distribution_from_mlx_logits(
            mx.array(logits), SamplerConfig(temperature=1.0, top_p=top_p, top_k=TOP_K)
        )
        assert np.array_equal(q.token_ids, want.token_ids)
        assert np.allclose(q.probs, want.probs, rtol=1e-6, atol=1e-9)
        host = chain.host_pick(q, uniform)
        cdf = np.cumsum(q.probs)
        if np.min(np.abs(cdf / cdf[-1] - uniform)) > 1e-5:
            assert int(predicted.item()) == host  # the table is not id-ascending


# ------------------------------------------------------------------ the law


def _runtime(head: _Head):
    """The draft chain tests' bigram model: the next token's law is the
    sampler's law of ``table[last token]``; the draft is the packed head."""

    from mtplx.mtp_patch import MTPContract
    from mtplx.runtime import MTPLXRuntime

    target = mx.array(_table())
    one_hot = mx.eye(WIDTH, dtype=mx.float32)

    class Tokenizer:
        def decode(self, tokens, **_kwargs):
            return " ".join(str(int(token)) for token in tokens)

    class Model:
        def __init__(self):
            self.mtp = SimpleNamespace(_mtplx_lora_targets=[])

        def make_cache(self):
            return []

        def make_mtp_cache(self):
            return []

        def _logits(self, input_ids):
            return mx.take(target, input_ids.astype(mx.int32), axis=0)

        def __call__(self, input_ids, *, cache=None, return_hidden=False, hidden_variant=None, **_kwargs):
            hidden = mx.zeros((1, int(input_ids.shape[1]), 2), dtype=mx.float32)
            return (self._logits(input_ids), hidden) if return_hidden else self._logits(input_ids)

        def mtp_forward(self, hidden_states, next_token_ids, *, mtp_cache=None, concat_order=None,
                        return_hidden=False, mtp_hidden_variant=None, position_offset=None):
            hidden = mx.zeros((1, int(next_token_ids.shape[1]), 2), dtype=mx.float32)
            logits = head(mx.take(one_hot, next_token_ids.astype(mx.int32), axis=0))
            return (logits, hidden) if return_hidden else logits

        def mtp_update_cache(self, hidden_states, next_token_ids, **_kwargs):
            return hidden_states

    model = Model()
    rt = MTPLXRuntime(model=model, tokenizer=Tokenizer(), model_path=Path("tiny"), mtp_enabled=True,
                      contract=MTPContract())
    rt.qwen4_relaxed_draft_ties = True

    def capture_stub(input_ids, cache=None, return_hidden=False, hidden_variant=None, capture_backend=None):
        hidden = mx.zeros((1, int(input_ids.shape[1]), 2), dtype=mx.float32)
        if return_hidden:
            return model._logits(input_ids), hidden, {}
        return model._logits(input_ids), {}

    rt.forward_ar_capture = capture_stub
    return rt


def _transition_law() -> np.ndarray:
    law = np.zeros((VOCAB, VOCAB))
    table = _table()
    for last in range(VOCAB):
        dist = sparse_distribution_from_mlx_logits(mx.array(table[last]), SAMPLER)
        law[last, dist.token_ids] = dist.probs
    return law


def _runs(monkeypatch, *, shortlist: bool, seeds: int, max_tokens: int = 48):
    import mtplx.generation as generation

    monkeypatch.delenv("MTPLX_DROP_EVENTS", raising=False)
    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "1")
    packed = _packed_head()
    head = _Head(packed)
    plan = _plan(head)
    monkeypatch.setattr(generation._qwen4_sampled_chain, "claim", lambda rt, sampler: (plan, None))
    made: list[DraftShortlist] = []

    def open_for(rt, base, prompt_ids):
        if not shortlist:
            return None
        state = DraftShortlist(base, packed, floor=12, cap=24, target_rounds=6)
        state.note_context(prompt_ids)
        made.append(state)
        return state

    monkeypatch.setattr(generation._draft_shortlist, "open_for", open_for)
    rt = _runtime(head)
    counts = np.zeros((VOCAB, VOCAB))
    stats = {"shortlist": 0, "whole_head": 0, "accepted_shortlist": 0, "accepted_whole": 0, "chain": 0}
    for seed in range(seeds):
        out = generation.generate_mtpk(
            rt, [3, 11, 40, 7], max_tokens=max_tokens, sampler=SAMPLER, speculative_depth=3,
            mtp_history_policy="committed", verify_strategy="capture_commit", stop_token_ids=set(), seed=seed,
        )
        assert out.stats.sampled_draft_chain_status == "installed"
        stats["chain"] += out.stats.sampled_draft_chain_rounds
        last = 7
        for token in out.tokens:
            counts[last, int(token)] += 1
            last = int(token)
    for state in made:
        report = state.report()
        stats["shortlist"] += report["draft_steps"]["shortlist"]
        stats["whole_head"] += report["draft_steps"]["whole_head"]
        stats["accepted_shortlist"] += report["accepted_drafts"]["shortlist"]
        stats["accepted_whole"] += report["accepted_drafts"]["whole_head"]
    return counts, stats


def _worst_cell(counts: np.ndarray, law: np.ndarray) -> tuple[float, tuple[int, int]]:
    """The largest deviation of an observed transition frequency from the law, in standard errors."""

    worst, where = 0.0, (-1, -1)
    for last in range(VOCAB):
        n = counts[last].sum()
        if n < 200:
            continue
        assert counts[last][law[last] == 0].sum() == 0, f"a token outside the law after {last}"
        for token in np.nonzero(law[last])[0]:
            p = law[last, token]
            z = abs(counts[last, token] / n - p) / max((p * (1 - p) / n) ** 0.5, 1e-12)
            if z > worst:
                worst, where = z, (last, int(token))
    return worst, where


@pytest.mark.parametrize("shortlist", [False, True])
def test_the_law_of_every_transition_is_the_models_with_the_shortlist(monkeypatch, shortlist):
    # 1,000 seeded runs of 48 tokens through the product loop. Every emitted token's law given
    # the token before it is known exactly; with drafts proposed from a shortlist of at most 24
    # of the 96 tokens, every transition frequency must stay within 4.5 standard errors of it
    # (about 700 cells, so a true law fails this one time in several hundred), and no token
    # outside the law may ever appear. The run without the shortlist is the same check on the
    # shipped path, for reference.
    counts, stats = _runs(monkeypatch, shortlist=shortlist, seeds=1000)
    worst, where = _worst_cell(counts, _transition_law())
    print(f"\n[shortlist={shortlist}] {int(counts.sum())} tokens, worst cell {where} at {worst:.2f} standard errors, {stats}")
    assert worst < 4.5, (worst, where)
    if shortlist:
        assert stats["shortlist"] > 3 * stats["whole_head"] > 0
        assert stats["accepted_shortlist"] > 0
    else:
        assert stats["shortlist"] == stats["whole_head"] == 0 and stats["chain"] > 0


def test_tokens_of_a_seed_are_unchanged_with_the_switch_off(monkeypatch):
    import mtplx.generation as generation

    monkeypatch.delenv(draft_shortlist.ENV, raising=False)
    packed = _packed_head()
    head = _Head(packed)
    plan = _plan(head)
    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", "1")
    monkeypatch.setattr(generation._qwen4_sampled_chain, "claim", lambda rt, sampler: (plan, None))
    rt = _runtime(head)

    def run():
        return generation.generate_mtpk(
            rt, [3, 11, 40, 7], max_tokens=40, sampler=SAMPLER, speculative_depth=3,
            mtp_history_policy="committed", verify_strategy="capture_commit", stop_token_ids=set(), seed=9,
        )

    first = run()
    report = ((first.stats.graphbank or {}).get("compiled_verify") or {})
    assert "draft_shortlist" not in report
    assert list(first.tokens) == list(run().tokens)
