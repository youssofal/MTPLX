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

from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from ..engine.contracts import MAX_PATH_ROWS, ProposalSource, RngCounter, RoundSlotInput
from ..engine.v3_verifier import (
    SpeculativeTree,
    V3SpeculativeVerifier,
    V3VerifyResult,
)
from ..fast_sampling import philox_uniform_f32_scalar
from ..sampling import (
    SamplerConfig,
    SparseDistribution,
    acceptance_probability,
    apply_top_p_top_k,
    min_p_filter,
    residual_distribution,
    sample_from_distribution,
    softmax,
)
from .model import BlockProposal

#: Dedicated Philox substream for block-draft proposal draws so draft sampling is
#: strictly independent of verifier acceptance coins (substream 0).
_BLOCK_DRAFT_PRNG_SUBSTREAM: int = 0x424C4B44


@dataclass(frozen=True)
class Sampler:
    temperature: float
    top_p: float
    top_k: int
    min_p: float = 0.0

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0


def draft_params(sampler: Sampler, *, nucleus: bool) -> list[float]:
    """The five numbers a compiled draft step reads (``kernels.sampled_chain_walk``): 1/temperature,
    top-p, whether top-p cuts the drafter's rows, min-p and top-k.

    Any proposal keeps the answer's law; one shaped like the request's own law is accepted more
    often. ``nucleus`` is the head's rule at the sampler it was made for (top-p 0.95). A request that
    keeps less than that gets less from the drafter too. Temperature 0 is top-k 1.
    """

    if sampler.greedy:
        return [1.0, 1.0, 0.0, 0.0, 1.0]
    cut = nucleus or 0.0 < float(sampler.top_p) < 0.95
    return [1.0 / max(float(sampler.temperature), 1e-6), float(sampler.top_p), float(cut),
            float(sampler.min_p), float(max(0, int(sampler.top_k)))]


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
            if float(sampler.min_p) > 0.0:
                probs = min_p_filter(probs, float(sampler.min_p))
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
    min_p = float(sampler.min_p)
    out = []
    for row in range(rows):
        p = probs_np[row]
        before = np.cumsum(p) - p
        keep = before < sampler.top_p if 0 < sampler.top_p < 1.0 else np.ones_like(p, dtype=bool)
        dist = SparseDistribution(ids_np[row][keep], p[keep], vocab)
        if min_p > 0.0:
            dist = min_p_filter(dist, min_p)
        out.append(dist)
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


def _sample_index_from_probs(probs: np.ndarray, u: float) -> int:
    cdf = np.cumsum(probs, dtype=np.float64)
    hits = np.flatnonzero((probs > 0.0) & (cdf > u))
    if hits.size > 0:
        return int(hits[0])
    nz = np.flatnonzero(probs > 0.0)
    return int(nz[-1]) if nz.size > 0 else 0


def build_block_draft_tree(
    proposal: BlockProposal,
    anchor_token: int,
    sampler: Sampler | SamplerConfig,
    rng: RngCounter,
    *,
    branch_factor: int = 1,
    max_nodes: int = MAX_PATH_ROWS,
) -> SpeculativeTree:
    """Build a C2/C4-compatible ``SpeculativeTree`` from a ``BlockProposal``.

    Strategy ``ProposalSource.BLOCK_DRAFT`` is selected *before* drawing
    (``selected_before_draw=True``). Uses counter-based Philox PRNG
    on a dedicated draft substream so trees are 100% batch-size invariant and
    statistically independent from target verification coins.

    With ``branch_factor == 1`` this builds a single chain; with
    ``branch_factor >= 2`` it expands a multi-child tree sampled without
    replacement, recording exact base draft laws ``q_base`` per parent node.
    """
    b_factor = max(1, int(branch_factor))
    node_cap = min(max(1, int(max_nodes)), MAX_PATH_ROWS)
    temperature = float(sampler.temperature)
    top_p = float(sampler.top_p)
    top_k = int(sampler.top_k)
    min_p = float(getattr(sampler, "min_p", 0.0) or 0.0)
    greedy = temperature <= 0.0

    candidates = np.asarray(proposal.candidates, dtype=np.int64)
    table = np.asarray(proposal.transitions, dtype=np.float32)
    n_rows, k_width = int(candidates.shape[0]), int(candidates.shape[1])

    tokens: list[int] = [int(anchor_token)]
    parents: list[int] = [-1]
    node_is_copy: list[bool] = [False]
    node_sender: list[int] = [0]
    node_depth: list[int] = [0]
    parent_draft_ids: dict[int, np.ndarray] = {}
    parent_draft_probs: dict[int, np.ndarray] = {}

    cursor = 0
    while cursor < len(tokens) and len(tokens) < node_cap:
        row = node_depth[cursor]
        if row >= n_rows:
            cursor += 1
            continue
        sender = node_sender[cursor]
        logits = table[row, sender]
        cand_row = candidates[row]
        avail = min(b_factor, node_cap - len(tokens), k_width)

        if greedy:
            order = np.lexsort((cand_row, -logits.astype(np.float64)))
            seen_toks: set[int] = set()
            for pick_raw in order:
                if len(seen_toks) >= avail or len(tokens) >= node_cap:
                    break
                pick = int(pick_raw)
                tok = int(cand_row[pick])
                if tok in seen_toks:
                    continue
                seen_toks.add(tok)
                tokens.append(tok)
                parents.append(cursor)
                node_is_copy.append(True)
                node_sender.append(pick)
                node_depth.append(row + 1)
        else:
            probs = softmax(logits, temperature=temperature)
            if proposal.nucleus:
                probs = apply_top_p_top_k(probs, top_p=top_p, top_k=0)
            if min_p > 0.0:
                probs = min_p_filter(probs, min_p)
            rem = probs.astype(np.float64, copy=True)
            picked_indices: list[int] = []
            picked_tokens: set[int] = set()
            for sib in range(avail):
                if len(tokens) >= node_cap:
                    break
                total = float(rem.sum())
                if total <= 1e-15:
                    break
                rem_norm = rem / total
                u_draw = philox_uniform_f32_scalar(
                    rng.seed,
                    rng.position + row,
                    cursor * b_factor + sib,
                    substream=_BLOCK_DRAFT_PRNG_SUBSTREAM,
                )
                pick = _sample_index_from_probs(rem_norm, u_draw)
                tok = int(cand_row[pick])
                rem[cand_row == tok] = 0.0
                if tok in picked_tokens:
                    continue
                picked_indices.append(pick)
                picked_tokens.add(tok)
                tokens.append(tok)
                parents.append(cursor)
                node_is_copy.append(False)
                node_sender.append(pick)
                node_depth.append(row + 1)
            if picked_indices:
                parent_draft_ids[cursor] = cand_row.astype(np.int64, copy=True)
                parent_draft_probs[cursor] = probs.astype(np.float64, copy=True)
        cursor += 1

    return SpeculativeTree.from_edges(
        tokens,
        parents,
        proposal_source=ProposalSource.BLOCK_DRAFT,
        parent_draft_ids=parent_draft_ids,
        parent_draft_probs=parent_draft_probs,
        node_is_copy=node_is_copy,
        selected_before_draw=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )


def verify_block_proposal(
    proposal: BlockProposal,
    anchor_token: int,
    target_logits_fn: Callable[[SpeculativeTree], mx.array],
    slot_input: RoundSlotInput,
    sampler_config: SamplerConfig,
    *,
    branch_factor: int = 1,
    max_nodes: int = MAX_PATH_ROWS,
    verifier: V3SpeculativeVerifier | None = None,
    grammar_bitmask: mx.array | None = None,
    stop_token_ids: frozenset[int] = frozenset(),
    commit_epoch: int = 0,
) -> tuple[SpeculativeTree, V3VerifyResult]:
    """Build a block-draft tree and verify it through ``V3SpeculativeVerifier`` (C2 -> C4)."""
    tree = build_block_draft_tree(
        proposal,
        anchor_token,
        sampler_config,
        slot_input.rng,
        branch_factor=branch_factor,
        max_nodes=max_nodes,
    )
    target_logits = target_logits_fn(tree)
    active_verifier = V3SpeculativeVerifier() if verifier is None else verifier
    result = active_verifier.verify_tree(
        tree,
        target_logits,
        slot_input,
        sampler_config,
        grammar_bitmask=grammar_bitmask,
        stop_token_ids=stop_token_ids,
        commit_epoch=commit_epoch,
    )
    return tree, result
