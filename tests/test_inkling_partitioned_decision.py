"""Ragged, reordered and drained sampled cohorts keep independent draw cursors."""

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling.dflash2 import batch_decision as decision
from mtplx.models.inkling.dflash2.tree import verify_tree
from tests.test_inkling_shared_decision import _case
from tests.test_inkling_w8_batch_dflash2_cpu import _make_tree


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
def test_single_read_on_partitioned_sampler(monkeypatch, dtype):
    with mx.stream(mx.cpu):
        trees, logits = _case(8, 5)
        logits = logits.astype(dtype)
        logits[1, :, :] = mx.nan  # belongs to a different sampler
        for b, tree in enumerate(trees):
            if tree.width < logits.shape[1]:
                logits[b, tree.width:, :] = -mx.inf
        refs = [np.random.default_rng(215 + i) for i in range(8)]
        gens = [np.random.default_rng(215 + i) for i in range(8)]
        for g in refs + gens:
            g.integers(0, 10)  # leave the second uint32 buffered
        reads = []
        evaluate = mx.eval

        def read(*args):
            reads.append(1)
            return evaluate(*args)

        for slots in ([7, 0, 2, 3], [2], [3, 0], [0], [7, 0, 2, 3]):
            expected = [verify_tree(
                trees[b], logits[b, :trees[b].width], temperature=1., rng=refs[b],
                stop_token_ids={41}, remaining=4,
            ) for b in slots]
            with monkeypatch.context() as patch:
                patch.setattr(mx, "eval", read)
                actual = decision.verify_unfiltered_batch(
                    [trees[b] for b in slots], logits, slots=slots, rngs=[gens[b] for b in slots],
                    stop_token_ids=[{41}] * len(slots), remainings=[4] * len(slots),
                )
            assert reads == [1]
            reads.clear()
            assert actual == expected
            assert [g.bit_generator.state for g in gens] == [g.bit_generator.state for g in refs]


def test_memory_refusal_and_wrong_exit_restore_every_stream(monkeypatch):
    with mx.stream(mx.cpu):
        trees = [_make_tree([1], [-1]), _make_tree([1, 2], [-1, 0])]
        gens = [np.random.default_rng(5), np.random.default_rng(6)]
        before = [g.bit_generator.state for g in gens]
        options = dict(rngs=gens, stop_token_ids=[set(), set()], remainings=[3, 3])
        huge = mx.broadcast_to(mx.array(0.), (2, 2, 4_000_000))
        assert decision.verify_unfiltered_batch(trees, huge, **options) is None

        # The second tree must accept its only child. Force a wrong prediction
        # after the first stream would already have consumed its bonus key.
        logits = mx.zeros((2, 2, 8))
        logits[1, 0, 2] = 100.
        monkeypatch.setattr(decision, "_gpu_ready", lambda _: True)
        monkeypatch.setattr(decision, "_predict_exits", lambda *_: mx.array([0, 1]))
        assert decision.verify_unfiltered_batch(trees, logits, **options) is None
        assert [g.bit_generator.state for g in gens] == before
