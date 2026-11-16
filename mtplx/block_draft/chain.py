"""From a block proposal to committed tokens, keeping the target's distribution.

Drafting walks the proposal's transition table one row at a time, sampling
each token from an explicit distribution ``q`` over that row's candidates.
Checking uses chain rejection sampling against the target's processed
distribution ``p`` at each verified row: accept a drafted token with
probability ``min(1, p/q)``, replace the first rejected one with a sample from
``max(p - q, 0)``, and when every draft is accepted take one more token from
``p`` at the last row. Committed tokens then follow the target's distribution
for any proposal (exactness class B; class A at temperature 0, where ``p`` and
``q`` are one-hot).
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ..sampling import (
    SparseDistribution,
    acceptance_probability,
    apply_top_p_top_k,
    residual_distribution,
    sample_from_distribution,
    softmax,
)
from .model import BlockProposal


@dataclass(frozen=True)
class Sampler:
    temperature: float
    top_p: float
    top_k: int

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0


@dataclass(frozen=True)
class ChainOutcome:
    #: Drafted tokens the target accepted, from the left.
    accepted: int
    #: The replacement for the first rejected draft, or the token after the
    #: last accepted one: the next anchor.
    next_token: int
    #: ``min(1, p/q)`` of every drafted token along the drafted chain.
    accept_probabilities: tuple[float, ...]


def draft_chain(
    proposal: BlockProposal, sampler: Sampler, rng: np.random.Generator
) -> tuple[list[int], list[SparseDistribution]]:
    """Sample one path through the proposal; return its tokens and each row's ``q``."""

    candidates, table = proposal.candidates, proposal.transitions
    tokens: list[int] = []
    q_rows: list[SparseDistribution] = []
    sender = 0
    for row in range(candidates.shape[0]):
        logits = table[row, sender]
        if sampler.greedy:
            probs = np.zeros(logits.shape[0], dtype=np.float64)
            probs[int(np.argmax(logits))] = 1.0
        else:
            probs = softmax(logits, temperature=sampler.temperature)
            if proposal.nucleus:
                probs = apply_top_p_top_k(probs, top_p=sampler.top_p, top_k=0)
        pick = int(np.argmax(probs)) if sampler.greedy else int(rng.choice(probs.shape[0], p=probs))
        tokens.append(int(candidates[row, pick]))
        q_rows.append(SparseDistribution(candidates[row], probs, proposal.vocab_size))
        sender = pick
    return tokens, q_rows


def target_rows(logits: mx.array, sampler: Sampler) -> list[SparseDistribution]:
    """The target's processed distribution at each row of a verify.

    The same distribution the product's sampler builds (``sampling.
    distribution_from_logits``: temperature, then top-p over the full
    softmax, then top-k), computed on the device and handed back sparse.
    """

    rows, vocab = int(logits.shape[0]), int(logits.shape[-1])
    if sampler.greedy:
        best = np.array(mx.argmax(logits, axis=-1)).reshape(-1)
        return [SparseDistribution.one_hot(int(token), vocab) for token in best]
    if sampler.top_k <= 0:
        raise ValueError("the sparse target distribution needs the request's top-k")
    scaled = logits.reshape(rows, vocab).astype(mx.float32) / float(sampler.temperature)
    log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
    width = min(int(sampler.top_k), vocab)
    ids = mx.argpartition(-scaled, kth=width - 1, axis=-1)[:, :width]
    order = mx.argsort(-mx.take_along_axis(scaled, ids, axis=-1), axis=-1)
    ids = mx.take_along_axis(ids, order, axis=-1)
    probs = mx.exp(mx.take_along_axis(scaled, ids, axis=-1) - log_total)
    mx.eval(ids, probs)
    ids_np, probs_np = np.array(ids, dtype=np.int64), np.array(probs, dtype=np.float64)
    out = []
    for row in range(rows):
        p = probs_np[row]
        before = np.cumsum(p) - p
        keep = before < sampler.top_p if 0 < sampler.top_p < 1.0 else np.ones_like(p, dtype=bool)
        out.append(SparseDistribution(ids_np[row][keep], p[keep], vocab))
    return out


def accept_chain(
    tokens: list[int],
    q_rows: list[SparseDistribution],
    p_rows: list[SparseDistribution],
    rng: np.random.Generator,
) -> ChainOutcome:
    """Check a drafted chain against the target rows ``p_rows`` (one more row than tokens)."""

    if len(p_rows) != len(tokens) + 1:
        raise ValueError(f"{len(tokens)} drafts need {len(tokens) + 1} target rows, got {len(p_rows)}")
    accept = tuple(acceptance_probability(p, q, t) for p, q, t in zip(p_rows, q_rows, tokens))
    for row, token in enumerate(tokens):
        if rng.random() >= accept[row]:
            replacement = residual_distribution(p_rows[row], q_rows[row])
            return ChainOutcome(row, sample_from_distribution(replacement, rng), accept)
    return ChainOutcome(len(tokens), sample_from_distribution(p_rows[-1], rng), accept)
