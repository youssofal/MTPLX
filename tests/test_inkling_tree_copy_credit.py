"""Only retained deterministic edges belong to the copy proposer."""

import json
from threading import Event

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import batch_generation as batch
from mtplx.models.inkling.copy_draft import PromptCopy
from mtplx.models.inkling.dflash2.tree import splice_copy_chain, verify_tree_greedy
from mtplx.sampling import SamplerConfig
from tests.test_inkling_dflash2_history import _tiny, _generate
from tests.test_inkling_dflash2_integration_cpu import _make_branching_tree


def known_words_beside_the_tree(monkeypatch, target):
    """The lane finds the right words every round and never makes them a round of their own."""

    def beside(self, words, constraint=None):
        self._way = "beside"
        return target[self.at : self.at + words]

    def propose(self, tokens, remaining, constraint=None):
        self.at = len(tokens)

    def shared(self, tokens, remaining, constraint=None):
        self.at = len(tokens)
        return beside(self, remaining)

    for name, call in (("propose", propose), ("beside", beside), ("shared", shared)):
        monkeypatch.setattr(PromptCopy, name, call)


def test_winning_neural_branch_partial_rejection_and_stop():
    base = _make_branching_tree([0, 1, 2], [-1, 0, 1])
    guesses = [1, 3, 4, 5]
    tree = splice_copy_chain(base, guesses)
    scores = np.full((tree.width, 8), -10., dtype=np.float32)
    scores[np.arange(tree.width), [1, 2, 7, 4, 5, 6]] = 10.
    ordinary = verify_tree_greedy(tree, scores)
    assert ordinary.accepted_count == 2
    credit = tree.copy_credit(guesses, ordinary.path_rows)
    assert (credit.agreed, credit.verified, credit.committed) == (1, 3, 0)
    scores[1, 3] = 20.
    cut = verify_tree_greedy(tree, scores, stop_token_ids={4})
    assert cut.emitted_tokens == [1, 3, 4]
    assert tree.copy_credit(guesses, cut.path_rows).committed == 1
    assert tree.copy_credit(guesses, [0]).committed == 0
    scores[4, 7] = 20.
    partial = verify_tree_greedy(tree, scores)
    assert partial.emitted_tokens == [1, 3, 4, 7]
    assert tree.copy_credit(guesses, partial.path_rows).committed == 2
    assert base.copy_credit([1, 2], [0, 1, 2]).verified == 0


@pytest.mark.parametrize("shared", [False, True])
def test_positive_copy_through_real_generation_and_shared_commits(monkeypatch, shared):
    with mx.stream(mx.cpu):
        rt = _tiny()
        ids = list(range(12))
        target = _generate(rt, ids, max_tokens=12).tokens
        # Force a known lookup hit. The real drafter, splicing, verification,
        # stopping, target commit, callbacks, and feedback run unmodified.
        known_words_beside_the_tree(monkeypatch, target)
        streamed = []
        if shared:
            requests = [
                batch.InklingBatchRequest(str(i), tuple(ids), len(target), SamplerConfig(temperature=0),
                                          stop_token_ids=frozenset(), token_callback=streamed.extend if not i else None)
                for i in range(2)
            ]
            result = batch.generate_batch(rt, requests)[0]
        else:
            result = _generate(rt, ids, max_tokens=len(target), token_callback=streamed.extend)
        assert streamed == result.tokens == target
        stats = json.loads(json.dumps(result.stats.to_dict()))
        source = stats["inkling_draft_sampling"]["copy"]["beside"]
        assert source["verified"] == stats["context_copy_drafted_tokens"]
        assert 0 < source["committed"] == source["streamed"] == stats["context_copy_accepted_tokens"]
        assert source["committed"] <= stats["accepted_drafts"]


def test_thinking_guard_cuts_a_matching_branch_before_commit(monkeypatch):
    from mtplx.thinking_guard import ThinkingGuardConfig
    from tests.test_inkling_one_copy_store import _bank

    with mx.stream(mx.cpu):
        rt = _tiny()
        ids = list(range(12))
        target = _generate(rt, ids, max_tokens=6).tokens
        close = next(i for i in range(1, 90) if i not in target)

        known_words_beside_the_tree(monkeypatch, target)
        guard = ThinkingGuardConfig(enabled=True, budget_tokens=2, starts_in_think=True,
                                    think_close_token=close, forced_close_ids=(close,), reentry_ban_tokens=1)
        output = _generate(rt, ids, _bank(), max_tokens=3, thinking_guard=guard)
        assert output.tokens == [*target[:2], close]
        final = output.final_state
        assert final.final_block_draft_ring["end"] == final.final_trunk_cache[0].offset == len(ids) + 3
        assert output.stats.context_copy_accepted_tokens == 0


def test_cancel_during_commit_and_calibrate_only_the_surviving_parent(monkeypatch):
    with mx.stream(mx.cpu):
        rt, ids = _tiny(), list(range(12))
        expected = _generate(rt, ids, max_tokens=4).tokens
        left = Event()
        slots, outputs = [], [[], []]
        for i in range(2):
            req = batch.InklingBatchRequest(
                str(i), tuple(ids), 5, SamplerConfig(temperature=0),
                cancel_event=left if i == 0 else None, token_callback=outputs[i].extend,
            )
            slot = batch._BatchSlot(req, stop_tokens=frozenset())
            batch._prefill_slot(rt, slot)
            slot.stop = {expected[1]}
            slots.append(slot)
        # Reject the first sibling, then accept a stop. The grandchild is past the cut.
        tree = _make_branching_tree([expected[0], (expected[1] + 1) % 90, *expected[1:3]], [-1, 0, 0, 2])
        monkeypatch.setattr(batch, "build_draft_tree", lambda *a, **kw: tree)
        commit = batch.batch_tree_commit_step
        def cancel_on_commit(*args, **kwargs):
            commit(*args, **kwargs)
            left.set()
        monkeypatch.setattr(batch, "batch_tree_commit_step", cancel_on_commit)
        cache = batch.merge_inkling_caches([s.cache for s in slots])
        survivors, done = batch._step_batch_round(rt, slots, cache, effective_depth=2)
        assert not survivors and done == slots
        assert outputs == [expected[:1], expected[:1]]  # A stop ID is never streamed.
        assert [s.tokens for s in slots] == [expected[:1], expected[:2]]
        assert slots[0].cancelled and slots[0].dflash2_verify_total == 1
        assert not slots[0].dflash_decisions and slots[0].copy.verify_calls == 0
        assert [s.dflash_calib.updates for s in slots] == [0, 2]
        assert slots[1].rejects == 1


def test_solo_cancel_after_commit_withholds_private_tail(monkeypatch):
    with mx.stream(mx.cpu):
        rt, streamed, left = _tiny(), [], Event()
        step = rt.dflash2.step
        def cancel_on_commit(**kwargs):
            out = step(**kwargs)
            left.set()
            return out
        monkeypatch.setattr(rt.dflash2, "step", cancel_on_commit)
        result = _generate(rt, list(range(12)), token_callback=streamed.extend, abort_check=left.is_set)
        assert len(streamed) == 1 and result.tokens == streamed
        assert result.final_state is None and not result.stats.context_copy_accepted_tokens
