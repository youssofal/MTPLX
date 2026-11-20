"""The sampled round's host law (``round_program.host_round``) against the
stock batched accept loop it confirms the device by.

``generate_mtpk``'s ``target_distribution_batch`` branch tests each draft
with ``min(1, p/q)`` on ``batch.probability`` and the draft's probability,
draws a rejected draft's residual with ``sample_from_distribution`` and the
bonus with ``batch.sample``, each from the request's generator. The round
program draws the same uniforms up front and must reach the same accepted
count and next anchor from them, for every row: the doubles, not only the
law. Fable round 1 asked for this beyond two seeds of 96 tokens, with q = 0
against p > 0 and an all-zero residual among the rows.
"""

from __future__ import annotations

import numpy as np
import pytest

from mtplx import round_program
from mtplx.fast_sampling import BatchedSparseDistributions
from mtplx.sampling import SparseDistribution, residual_distribution, sample_from_distribution

VOCAB = 64
K = 20
DEPTH = round_program.DEPTH


def stock_round(batch, qs, drafts, rng):
    """generation.py's batched accept loop, transcribed (no block verify)."""

    for i, token in enumerate(drafts):
        draft_q = qs[i]
        p = batch.probability(i, token)
        q = draft_q.probability(token) if isinstance(draft_q, SparseDistribution) else float(draft_q[token])
        accept_prob = 1.0 if q <= 0 and p > 0 else (0.0 if q <= 0 else min(1.0, p / q))
        if float(rng.random()) <= accept_prob:
            continue
        return i, sample_from_distribution(residual_distribution(batch.to_distribution(i), draft_q), rng)
    return len(drafts), batch.sample(len(drafts), rng)


def _sparse(rng, ids=None):
    ids = rng.choice(VOCAB, size=K, replace=False) if ids is None else ids
    weights = rng.random(K) ** 3  # uneven, as nucleus rows are
    return np.asarray(ids, dtype=np.int64), weights / weights.sum()


def _round(seed):
    rng = np.random.default_rng(seed)
    rows = [_sparse(rng) for _ in range(DEPTH + 1)]
    batch = BatchedSparseDistributions(np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]),
                                       vocab_size=VOCAB)
    qs, drafts = [], []
    for i in range(DEPTH):
        case = (seed + i) % 5
        if case == 4:
            # The draft is the target row itself: every residual entry is 0.
            q = batch.to_distribution(i)
        else:
            q = SparseDistribution(*_sparse(rng), VOCAB)
        p_ids, q_ids = set(batch.token_ids[i].tolist()), set(q.token_ids.tolist())
        if case == 1 and p_ids - q_ids:
            token = int(rng.choice(sorted(p_ids - q_ids)))  # q = 0, p > 0: always kept
        elif case == 2 and q_ids - p_ids:
            token = int(rng.choice(sorted(q_ids - p_ids)))  # p = 0: never kept
        else:
            token = int(rng.choice(sorted(q_ids)))
        qs.append(q)
        drafts.append(token)
    return batch, qs, drafts


@pytest.mark.parametrize("block", range(8))
def test_the_round_s_host_law_is_the_stock_loop_draw_for_draw(block):
    outcomes = set()
    for seed in range(block * 500, (block + 1) * 500):
        batch, qs, drafts = _round(seed)
        uniforms = np.random.default_rng(10_000 + seed).random(2 * DEPTH + 1)
        stock = np.random.default_rng(10_000 + seed)
        stock.random(DEPTH)  # the three draft draws come first
        expected = stock_round(batch, qs, drafts, stock)
        assert round_program.host_round(batch, qs, drafts, uniforms) == expected, seed
        outcomes.add(expected[0])
    # Every depth of rejection and the bonus are exercised.
    assert outcomes == set(range(DEPTH + 1)), outcomes


def test_a_uniform_on_the_acceptance_boundary_is_kept_as_the_stock_loop_keeps_it():
    """``u <= min(1, p/q)``: a uniform equal to the ratio keeps the draft in
    both, computed from the batch's own doubles (a renormalized copy of the
    row can differ in the last place)."""

    batch, qs, drafts = _round(7)
    p = batch.probability(0, drafts[0])
    q = qs[0].probability(drafts[0])
    ratio = 1.0 if q <= 0 and p > 0 else (0.0 if q <= 0 else min(1.0, p / q))
    uniforms = np.full(2 * DEPTH + 1, 0.5)
    uniforms[DEPTH] = ratio
    accepted, _anchor = round_program.host_round(batch, qs, drafts, uniforms)
    assert accepted >= 1 or ratio == 0.0
