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


def batched_target_distributions(
    logits: mx.array,
    sampler: Sampler,
) -> tuple[mx.array, mx.array]:
    """Compute filtered sparse target distributions ``(p_ids, p_probs)`` in one batched graph.

    Applies temperature scaling, full-vocabulary ``logsumexp``, top-k truncation,
    nucleus ``top_p`` masking, and row renormalization across all verify rows
    without any host synchronization or per-row Python loop.
    """
    rows, vocab = int(logits.shape[0]), int(logits.shape[-1])
    if sampler.greedy:
        best = mx.argmax(logits.reshape(rows, vocab), axis=-1).astype(mx.int32)[:, None]
        ones = mx.ones((rows, 1), dtype=mx.float32)
        return best, ones
    if sampler.top_k <= 0:
        raise ValueError("batched_target_distributions requires sampler.top_k > 0")
    scaled = logits.reshape(rows, vocab).astype(mx.float32) / float(sampler.temperature)
    log_total = mx.logsumexp(scaled, axis=-1, keepdims=True)
    width = min(int(sampler.top_k), vocab)
    ids = mx.argpartition(-scaled, kth=width - 1, axis=-1)[:, :width]
    vals = mx.take_along_axis(scaled, ids, axis=-1)
    order = mx.argsort(-vals, axis=-1)
    sorted_ids = mx.take_along_axis(ids, order, axis=-1).astype(mx.int32)
    sorted_vals = mx.take_along_axis(vals, order, axis=-1)
    raw_probs = mx.exp(sorted_vals - log_total)
    return _filter_and_renorm_top_p(
        sorted_ids,
        raw_probs,
        top_p=float(sampler.top_p),
        min_p=float(sampler.min_p),
    )


def _filter_and_renorm_top_p(
    sorted_ids: mx.array,
    raw_probs: mx.array,
    *,
    top_p: float,
    min_p: float = 0.0,
) -> tuple[mx.array, mx.array]:
    probs_f32 = raw_probs.astype(mx.float32)
    first_col = mx.arange(int(probs_f32.shape[-1]), dtype=mx.int32)[None, :] == 0
    if 0.0 < top_p < 1.0:
        before = mx.cumsum(probs_f32, axis=-1) - probs_f32
        keep = before < mx.array(float(top_p), dtype=mx.float32)
        # Always retain rank-0 token even if floating rounding pushes before >= top_p.
        masked = mx.where(mx.logical_or(keep, first_col), probs_f32, mx.array(0.0, dtype=mx.float32))
    else:
        masked = probs_f32
    if float(min_p) > 0.0:
        p_max = mx.max(masked, axis=-1, keepdims=True)
        keep_mp = masked >= (mx.array(float(min_p), dtype=mx.float32) * p_max)
        masked = mx.where(
            mx.logical_or(keep_mp, first_col),
            masked,
            mx.array(0.0, dtype=mx.float32),
        )
    totals = mx.sum(masked, axis=-1, keepdims=True)
    normed = mx.where(totals > 0.0, masked / mx.maximum(totals, mx.array(1e-30, dtype=mx.float32)), masked)
    return sorted_ids.astype(mx.int32), normed.astype(mx.float32)


def batched_stochastic_accept(
    draft_ids: mx.array,
    q_ids: mx.array,
    q_probs: mx.array,
    p_ids: mx.array,
    p_probs: mx.array,
    u_accept: mx.array,
    u_sample: mx.array,
    *,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array]:
    """Batched GPU/CPU Class-B exact speculative rejection sampling.

    Eliminates per-position host synchronizations and Python dict allocations.
    Uses the single-launch 32-thread Metal kernel ``batched_sparse_accept`` on
    Metal GPU for ``W_Q, W_P <= 128``, and a pure-MLX vectorized graph on CPU
    or wider supports.

    Returns lazy ``(decision [2] int32 = (accepted, next_token), accept_probs [D] float32)``.
    """
    drafts = int(draft_ids.shape[0])
    if drafts == 0:
        p0 = p_probs.reshape(1, -1)[0].astype(mx.float32)
        id0 = p_ids.reshape(1, -1)[0].astype(mx.int32)
        tok = _mlx_sample_row(id0, p0, u_sample.reshape(-1)[0].astype(mx.float32))
        return mx.stack([mx.array(0, dtype=mx.int32), tok], axis=0), mx.zeros((0,), dtype=mx.float32)

    w_q = int(q_ids.shape[1])
    w_p = int(p_ids.shape[1])
    want_metal = (
        (mx.metal.is_available() and mx.default_device() == mx.gpu)
        if use_metal is None
        else bool(use_metal)
    )
    if want_metal and w_q <= 128 and w_p <= 128:
        from .kernels import batched_sparse_accept

        return batched_sparse_accept(
            draft_ids, q_ids, q_probs, p_ids, p_probs, u_accept, u_sample
        )

    d_ids = draft_ids.reshape(drafts).astype(mx.int32)
    qi = q_ids.reshape(drafts, w_q).astype(mx.int32)
    qp = q_probs.reshape(drafts, w_q).astype(mx.float32)
    pi = p_ids.reshape(drafts + 1, w_p).astype(mx.int32)
    pp = p_probs.reshape(drafts + 1, w_p).astype(mx.float32)
    ua = u_accept.reshape(drafts).astype(mx.float32)
    us = u_sample.reshape(-1)[0].astype(mx.float32)

    p_tok = mx.sum(mx.where(pi[:drafts] == d_ids[:, None], pp[:drafts], 0.0), axis=-1)
    q_tok = mx.sum(mx.where(qi == d_ids[:, None], qp, 0.0), axis=-1)
    ratio = mx.minimum(
        mx.array(1.0, dtype=mx.float32),
        p_tok / mx.maximum(q_tok, mx.array(1e-30, dtype=mx.float32)),
    )
    alpha = mx.where(
        q_tok > 0.0,
        ratio,
        mx.where(p_tok > 0.0, mx.array(1.0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32)),
    )
    rejected = ua >= alpha
    positions = mx.arange(drafts, dtype=mx.int32)
    accepted = mx.min(mx.where(rejected, positions, mx.array(drafts, dtype=mx.int32)))

    # Select row `min(accepted, drafts - 1)` for residual, or `drafts` for bonus.
    rej_row = mx.minimum(accepted, mx.array(drafts - 1, dtype=mx.int32))
    p_id_r = pi[rej_row]  # [W_P]
    p_pr_r = pp[rej_row]  # [W_P]
    q_id_r = qi[rej_row]  # [W_Q]
    q_pr_r = qp[rej_row]  # [W_Q]
    q_at_p = mx.sum(
        mx.where(p_id_r[:, None] == q_id_r[None, :], q_pr_r[None, :], 0.0),
        axis=-1,
    )
    res = mx.maximum(p_pr_r - q_at_p, mx.array(0.0, dtype=mx.float32))
    res_sum = mx.sum(res)
    res_norm = mx.where(
        res_sum > 0.0,
        res / mx.maximum(res_sum, mx.array(1e-30, dtype=mx.float32)),
        p_pr_r,
    )
    is_bonus = accepted == drafts
    draw_ids = mx.where(is_bonus, pi[drafts], p_id_r)
    draw_probs = mx.where(is_bonus, pp[drafts], res_norm)
    next_tok = _mlx_sample_row(draw_ids, draw_probs, us)
    decision = mx.stack([accepted.astype(mx.int32), next_tok.astype(mx.int32)], axis=0)
    return decision, alpha.astype(mx.float32)


def _mlx_sample_row(ids: mx.array, probs: mx.array, u: mx.array) -> mx.array:
    width = int(probs.shape[0])
    total = mx.sum(probs)
    normed = mx.where(total > 0.0, probs / mx.maximum(total, mx.array(1e-30, dtype=mx.float32)), probs)
    cdf = mx.cumsum(normed, axis=0)
    nz = normed > 0.0
    hits = mx.logical_and(nz, cdf > u)
    idx_arr = mx.arange(width, dtype=mx.int32)
    first_hit = mx.min(mx.where(hits, idx_arr, mx.array(width, dtype=mx.int32)))
    last_nz = mx.max(mx.where(nz, idx_arr, mx.array(0, dtype=mx.int32)))
    pick = mx.where(first_hit < width, first_hit, last_nz)
    return ids[pick].astype(mx.int32)


def batched_stochastic_accept_from_step_read(
    draft_ids: mx.array,
    q_ids: mx.array,
    q_probs: mx.array,
    read_out: tuple[mx.array, ...],
    read_plan: tuple[int, float, bool],
    sampler: Sampler,
    u_accept: mx.array,
    u_sample: mx.array,
    *,
    vocab_size: int,
    use_metal: bool | None = None,
) -> tuple[mx.array, mx.array, mx.array] | None:
    """Run batched GPU stochastic accept directly on ``step_read`` output arrays.

    Returns lazy ``(decision [2] int32, accept_probs [D] float32, valid scalar bool)``,
    or ``None`` if ``read_out`` does not match ``read_plan``. Caller evaluates
    ``(decision, valid)`` in a single tiny host sync; if ``valid`` is False
    (non-finite logits or cutoff tie), caller falls back to full-vocab ``target_rows``.
    """
    k, _temperature, top_p_active = read_plan
    expected_len = 4 if top_p_active else 3
    if len(read_out) != expected_len:
        return None
    drafts = int(draft_ids.shape[0])
    top_idx = read_out[0]
    top_vals = read_out[1]
    reach = read_out[-1]
    if int(top_idx.shape[0]) < drafts + 1:
        return None
    top_idx_s = top_idx[: drafts + 1]
    top_vals_s = top_vals[: drafts + 1].astype(mx.float32)
    reach_s = reach[: drafts + 1]
    tie_bound = min(max(4 * int(k), int(k)), int(vocab_size))

    finite_ok = mx.all(mx.isfinite(top_vals_s))
    if top_p_active:
        raw_probs = read_out[2][: drafts + 1].astype(mx.float32)
        finite_ok = mx.logical_and(finite_ok, mx.all(mx.isfinite(raw_probs)))
    else:
        max_v = mx.max(top_vals_s, axis=-1, keepdims=True)
        ex = mx.exp(top_vals_s - max_v)
        raw_probs = ex / mx.maximum(mx.sum(ex, axis=-1, keepdims=True), mx.array(1e-30, dtype=mx.float32))
    tie_ok = mx.all(reach_s < tie_bound)
    valid = mx.logical_and(finite_ok, tie_ok)

    p_ids, p_probs = _filter_and_renorm_top_p(
        top_idx_s,
        raw_probs,
        top_p=float(sampler.top_p) if top_p_active else 1.0,
        min_p=float(sampler.min_p),
    )
    decision, accept_probs = batched_stochastic_accept(
        draft_ids,
        q_ids,
        q_probs,
        p_ids,
        p_probs,
        u_accept,
        u_sample,
        use_metal=use_metal,
    )
    return decision, accept_probs, valid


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
