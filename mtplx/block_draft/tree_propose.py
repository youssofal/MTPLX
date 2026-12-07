# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static-budget branching tree proposal builder for parallel block drafters.

Turns ``block_size=8`` (7 draft depth rows) parallel block-draft top-k
``SparseDistribution`` proposals into fixed static-budget ``B in (8, 12, 16)``
speculative draft trees with optional prompt-lookup continuation injection.

Exactness (Class B lossless):
- In parallel block drafting, ``proposal_q_rows[d]`` predicts depth ``d + 1``
  conditioned on ``[anchor, mask, ..., mask]``. To avoid conditional-mismatch
  independence bugs, only the primary main-chain node at depth ``d`` extends to
  depth ``d + 1`` using ``proposal_q_rows[d + 1]``; alternate sibling tokens
  (``rank >= 1``) added at high-entropy slots terminate as clean valid leaves.
- Default top-k frontier expansion marks every drafted and lookup node
  ``node_is_deterministic=True`` so :func:`verify_tree_stochastic` verifies
  each sibling with exact point-mass sequential residual updates
  ``alpha = p_rem[tok]``, ``p_rem[tok] = 0; p_rem /= sum(p_rem)``.
- When ``stochastic=True`` (and ``not greedy``), drafted siblings under each
  parent are drawn without replacement from ``proposal_q_rows[d]`` *before* any
  deterministic lookup child is attached to that parent, and marked
  ``node_is_deterministic=False`` so :func:`verify_tree_stochastic` applies the
  exact sequential conditional rejection ratio ``min(1, p_rem[tok] / q_cond[tok])``
  and normalized residual ``norm(max(0, p_rem - q_cond))``.
- Active nodes live strictly in ``0 .. live_node_count - 1`` so verification
  ignores padded tail slots ``live_node_count .. B - 1``, while ``padded_*``
  tuples and :meth:`BudgetDraftTree.to_verify_layout` supply exact fixed ``[B]``
  shapes so compiled replay sites compile one shape per budget ``B``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import heapq
import math
from typing import Any

import mlx.core as mx
import numpy as np

from ..sampling import NonFiniteLogitsError, SparseDistribution
from .tree import (
    DEFAULT_TREE_BUDGET,
    MAX_TREE_DEPTH,
    DraftTree,
    _inject_lookup_chain,
    _sample_categorical_np,
    find_prompt_lookup_continuation,
)
from .tree_verify_state import SUPPORTED_TREE_BUDGETS, TreeVerifyLayout

DEFAULT_BRANCH_ENTROPY_THRESHOLD: float = 0.6


@dataclass(frozen=True)
class BudgetDraftTree(DraftTree):
    """``DraftTree`` carrying exact static-budget ``[B]`` padding metadata.

    ``size == live_node_count <= budget`` keeps active nodes directly usable by
    :func:`verify_tree_greedy` and :func:`verify_tree_stochastic` even when
    passed full static ``[1, B, V]`` or ``[B, V]`` target logits. Padded tail
    slots ``live_node_count .. B - 1`` are exposed on ``padded_*`` fields (with
    ``padded_parent_idx[j] == 0`` dummy root tails ignored during verification)
    and via :meth:`to_verify_layout`.
    """

    live_node_count: int = 0
    padded_count: int = 0
    pad_token_id: int = 0
    padded_token_ids: tuple[int, ...] = ()
    padded_parent_idx: tuple[int, ...] = ()
    padded_position_offsets: tuple[int, ...] = ()
    padded_valid_mask: tuple[bool, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.budget not in SUPPORTED_TREE_BUDGETS:
            raise ValueError(
                f"BudgetDraftTree.budget must be in {SUPPORTED_TREE_BUDGETS}, got {self.budget}"
            )
        live = len(self.token_ids)
        pad_n = self.budget - live
        if self.live_node_count != live:
            raise ValueError(
                f"live_node_count={self.live_node_count} != active size {live}"
            )
        if self.padded_count != pad_n:
            raise ValueError(
                f"padded_count={self.padded_count} != budget - live ({pad_n})"
            )
        for name in (
            "padded_token_ids",
            "padded_parent_idx",
            "padded_position_offsets",
            "padded_valid_mask",
        ):
            if len(getattr(self, name)) != self.budget:
                raise ValueError(
                    f"BudgetDraftTree.{name} length {len(getattr(self, name))} != budget {self.budget}"
                )

    def to_verify_layout(self) -> TreeVerifyLayout:
        """Convert to a static-shape ``[B]`` :class:`TreeVerifyLayout`."""

        return TreeVerifyLayout.from_draft_tree(
            self, budget=self.budget, pad_token_id=self.pad_token_id
        )

    def padded_token_ids_array(self) -> mx.array:
        """Return static-shape ``[B] int32`` token IDs for target verify forward."""

        return mx.array(self.padded_token_ids, dtype=mx.int32)

    def padded_position_offsets_array(self) -> mx.array:
        """Return static-shape ``[B] int32`` position offsets for target forward."""

        return mx.array(self.padded_position_offsets, dtype=mx.int32)

    def padded_attention_mask(self, dtype: mx.Dtype = mx.float32) -> mx.array:
        """Return static ``[B, B]`` additive mask (self-only on pad rows; no NaN)."""

        return self.to_verify_layout().additive_attn_mask_mx(dtype=dtype)


def _normalize_sparse_row(row: Any, *, row_index: int) -> SparseDistribution:
    """Coerce a duck-typed sparse proposal row into a sorted ``SparseDistribution``."""

    if isinstance(row, tuple) and len(row) == 2:
        raw_ids, raw_probs = row
        raw_vocab = None
    elif hasattr(row, "token_ids") and hasattr(row, "probs"):
        raw_ids = row.token_ids
        raw_probs = row.probs
        raw_vocab = getattr(row, "vocab_size", None)
    else:
        raise TypeError(
            f"proposal_q_rows[{row_index}] must expose .token_ids and .probs, "
            f"got {type(row).__name__}"
        )

    ids_arr = np.asarray(raw_ids, dtype=np.int64).reshape(-1)
    probs_arr = np.asarray(raw_probs, dtype=np.float64).reshape(-1)
    if ids_arr.shape[0] != probs_arr.shape[0]:
        raise ValueError(
            f"proposal_q_rows[{row_index}] token_ids length {ids_arr.shape[0]} "
            f"!= probs length {probs_arr.shape[0]}"
        )
    if ids_arr.shape[0] == 0:
        raise ValueError(f"proposal_q_rows[{row_index}] cannot be empty")
    if not np.all(np.isfinite(probs_arr)):
        raise NonFiniteLogitsError(
            f"proposal_q_rows[{row_index}] contains non-finite probabilities"
        )
    if np.any(probs_arr < 0.0):
        raise ValueError(
            f"proposal_q_rows[{row_index}] probabilities must be non-negative"
        )

    # Deduplicate repeated token IDs by summing probability mass cleanly.
    merged: dict[int, float] = {}
    max_tok = 0
    for tok_raw, p_raw in zip(ids_arr.tolist(), probs_arr.tolist()):
        tok = int(tok_raw)
        if tok < 0:
            raise ValueError(
                f"proposal_q_rows[{row_index}] contains negative token_id {tok}"
            )
        if tok > max_tok:
            max_tok = tok
        pf = float(p_raw)
        if pf > 0.0:
            merged[tok] = merged.get(tok, 0.0) + pf

    if not merged:
        raise NonFiniteLogitsError(
            f"proposal_q_rows[{row_index}] has zero positive probability mass"
        )

    uniq_ids = np.fromiter(merged.keys(), dtype=np.int64, count=len(merged))
    uniq_probs = np.fromiter(merged.values(), dtype=np.float64, count=len(merged))
    total = float(np.sum(uniq_probs))
    if not math.isfinite(total) or total <= 0.0:
        raise NonFiniteLogitsError(
            f"proposal_q_rows[{row_index}] has invalid probability sum {total}"
        )
    uniq_probs /= total
    order = np.lexsort((uniq_ids, -uniq_probs))
    sorted_ids = uniq_ids[order]
    sorted_probs = uniq_probs[order]

    min_vocab = max_tok + 1
    vocab_size = max(min_vocab, int(raw_vocab)) if raw_vocab is not None else min_vocab
    return SparseDistribution(
        token_ids=sorted_ids,
        probs=sorted_probs,
        vocab_size=vocab_size,
    )


def row_entropy_nats(row: Any) -> float:
    """Return Shannon entropy in nats ``-sum(p * ln(p))`` for a sparse proposal row."""

    dist = row if isinstance(row, SparseDistribution) else _normalize_sparse_row(row, row_index=0)
    p = dist.probs
    nz = p[p > 0.0]
    if nz.size <= 1:
        return 0.0
    return float(max(0.0, -np.sum(nz * np.log(nz))))


def _make_budget_tree(
    tokens: Sequence[int],
    parents: Sequence[int],
    *,
    node_is_lookup: Sequence[bool],
    node_is_deterministic: Sequence[bool],
    budget: int,
    max_depth: int,
    pad_token_id: int,
) -> BudgetDraftTree:
    toks = tuple(int(t) for t in tokens)
    pars = tuple(int(p) for p in parents)
    n = len(toks)
    depths = [0] * n
    children: list[list[int]] = [[] for _ in range(n)]
    for j in range(1, n):
        p = pars[j]
        if not (0 <= p < j):
            raise ValueError(
                f"node {j} parent_idx={p} violates topological order 0 <= parent < j"
            )
        depths[j] = depths[p] + 1
        children[p].append(j)
    depth_t = tuple(depths)
    pad_n = int(budget) - n
    pad_tok = int(pad_token_id)
    return BudgetDraftTree(
        token_ids=toks,
        parent_idx=pars,
        depth=depth_t,
        position_offsets=depth_t,
        children_of=tuple(tuple(c) for c in children),
        node_is_lookup=tuple(bool(x) for x in node_is_lookup),
        node_is_deterministic=tuple(bool(x) for x in node_is_deterministic),
        budget=int(budget),
        max_depth=int(max_depth),
        live_node_count=n,
        padded_count=pad_n,
        pad_token_id=pad_tok,
        padded_token_ids=toks + (pad_tok,) * pad_n,
        padded_parent_idx=pars + (0,) * pad_n,
        padded_position_offsets=depth_t + (0,) * pad_n,
        padded_valid_mask=(True,) * n + (False,) * pad_n,
    )


def _lookup_continuation(
    history: list[int],
    anchor: int,
    extra_suffix: Sequence[int],
    *,
    max_len: int,
    min_ngram: int,
    max_ngram: int,
) -> tuple[int, ...]:
    if max_len <= 0 or len(history) < min_ngram + 1:
        return ()
    base_suffix: tuple[int, ...] = () if history[-1] == anchor else (anchor,)
    suffix = base_suffix + tuple(int(t) for t in extra_suffix)
    return find_prompt_lookup_continuation(
        history,
        suffix_tokens=suffix,
        max_len=max_len,
        min_ngram=min_ngram,
        max_ngram=max_ngram,
    )


def _make_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(0 if rng is None else int(rng))


def build_dflash_budget_tree(
    anchor: int,
    proposal_q_rows: Sequence[Any],
    *,
    budget: int = DEFAULT_TREE_BUDGET,
    max_depth: int = MAX_TREE_DEPTH,
    history_tail: Sequence[int] = (),
    enable_lookup: bool = True,
    branch_entropy_threshold: float = DEFAULT_BRANCH_ENTROPY_THRESHOLD,
    greedy: bool = False,
    pad_token_id: int | None = None,
    stochastic: bool = False,
    rng: np.random.Generator | int | None = None,
    lookup_min_ngram: int = 2,
    lookup_max_ngram: int = 6,
) -> tuple[BudgetDraftTree, dict[int, SparseDistribution]]:
    """Build a static-budget ``B in (8, 12, 16)`` branching tree from parallel block proposals.

    Expands a globally optimal caterpillar frontier (main chain up to
    ``min(max_depth, len(proposal_q_rows))`` plus high-entropy alternate sibling
    leaves) ordered by cumulative reach probability ``P(reach parent) * q(tok)``,
    injects deterministic prompt-lookup continuations when ``history_tail``
    matches (chain tail, high-confidence prefix suffix, and root), and pads
    metadata cleanly to exact static budget ``B``.

    Returns ``(tree, parent_q_map)`` where ``tree`` is a :class:`BudgetDraftTree`
    (subclass of :class:`DraftTree`) and ``parent_q_map`` maps each active parent
    node that owns drafted children to its normalized :class:`SparseDistribution`.
    """

    eff_budget = int(budget)
    if eff_budget not in SUPPORTED_TREE_BUDGETS:
        raise ValueError(
            f"budget must be in {SUPPORTED_TREE_BUDGETS}, got {eff_budget}"
        )
    eff_max_depth = int(max_depth)
    if not (1 <= eff_max_depth <= MAX_TREE_DEPTH):
        raise ValueError(
            f"max_depth must be in [1, {MAX_TREE_DEPTH}], got {eff_max_depth}"
        )
    ent_thresh = float(branch_entropy_threshold)
    if not math.isfinite(ent_thresh) or ent_thresh < 0.0:
        raise ValueError(
            f"branch_entropy_threshold must be finite and >= 0.0, got {branch_entropy_threshold}"
        )

    anchor_id = int(anchor)
    eff_pad_id = anchor_id if pad_token_id is None else int(pad_token_id)
    use_stochastic = bool(stochastic) and not bool(greedy)
    min_ng = max(1, int(lookup_min_ngram))
    max_ng = max(min_ng, int(lookup_max_ngram))

    rows: list[SparseDistribution] = [
        _normalize_sparse_row(raw_row, row_index=i)
        for i, raw_row in enumerate(proposal_q_rows)
    ]
    chain_limit = min(eff_max_depth, len(rows))
    entropies = [row_entropy_nats(r) for r in rows[:chain_limit]]
    branch_eligible = [entropies[d] > ent_thresh for d in range(chain_limit)]

    history = [int(t) for t in history_tail] if (enable_lookup and history_tail) else []
    root_lookup: tuple[int, ...] = ()
    if history:
        root_lookup = _lookup_continuation(
            history,
            anchor_id,
            (),
            max_len=min(eff_max_depth, eff_budget - 1),
            min_ngram=min_ng,
            max_ngram=max_ng,
        )

    # Reserve slots so genuine root lookup hits are not starved by low-prob leaves;
    # any unused slots (e.g. shared prefixes) flow right back into frontier expansion.
    if root_lookup and chain_limit > 0:
        lookup_reserve = min(len(root_lookup), max(1, (eff_budget - 2) // 2))
    elif root_lookup:
        lookup_reserve = min(len(root_lookup), eff_budget - 1)
    else:
        lookup_reserve = 0
    primary_budget = max(1, eff_budget - lookup_reserve)

    tokens: list[int] = [anchor_id]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    is_lookup: list[bool] = [False]
    is_det: list[bool] = [True]
    children_map: list[dict[int, int]] = [{}]
    parent_q_map: dict[int, SparseDistribution] = {}

    # Main chain node index per depth 0..chain_limit (filled as rank=0 edges pop).
    chain_nodes: list[int] = [0]
    chain_tokens: list[int] = []
    chain_log_probs: list[float] = [0.0]

    # Per-depth candidate ordering and deterministic structural heap probabilities.
    # For stochastic=True, heap priorities MUST use the fixed sorted rank
    # probabilities rows[d].probs[rank] (never the realized draw's probability)
    # so deciding whether to include rank r never peeks at the sampled token,
    # keeping without-replacement sibling verification Class B exact.
    row_orders: list[tuple[tuple[int, ...], tuple[float, ...]]] = []
    gen = _make_rng(rng) if use_stochastic else None
    for d in range(chain_limit):
        dist = rows[d]
        sorted_probs = tuple(float(p) for p in dist.probs.tolist())
        if use_stochastic:
            assert gen is not None
            rem = dist.probs.copy()
            max_draws = min(int(dist.token_ids.shape[0]), eff_budget - 1)
            if not branch_eligible[d]:
                max_draws = 1
            drawn_ids: list[int] = []
            for _ in range(max_draws):
                total_rem = float(np.sum(rem))
                if total_rem <= 1e-15:
                    break
                slot = _sample_categorical_np(rem / total_rem, float(gen.random()))
                drawn_ids.append(int(dist.token_ids[slot]))
                rem[slot] = 0.0
            row_orders.append((tuple(drawn_ids), sorted_probs[: len(drawn_ids)]))
        else:
            row_orders.append(
                (
                    tuple(int(t) for t in dist.token_ids.tolist()),
                    sorted_probs,
                )
            )

    # Heap entries: (-log_reach_prob, depth, rank, token_id, parent_node)
    heap: list[tuple[float, int, int, int, int]] = []
    if chain_limit > 0 and row_orders[0][0]:
        t0 = row_orders[0][0][0]
        p0 = max(row_orders[0][1][0], 1e-300)
        heapq.heappush(heap, (-math.log(p0), 0, 0, t0, 0))

    # Track parents that received lookup children so stochastic phase-3 expansion
    # never collides with a deterministic lookup token (preserving exact q_cond).
    lookup_touched_parents: set[int] = set()

    def _expand_until(limit: int, *, respect_lookup_parents: bool) -> None:
        while heap and len(tokens) < limit:
            neg_lp, d, rank, tok, parent = heapq.heappop(heap)
            if respect_lookup_parents and use_stochastic and parent in lookup_touched_parents:
                continue
            if tok in children_map[parent]:
                continue
            child_idx = len(tokens)
            tokens.append(tok)
            parents.append(parent)
            depths.append(d + 1)
            is_lookup.append(False)
            is_det.append(not use_stochastic)
            children_map[parent][tok] = child_idx
            children_map.append({})
            parent_q_map[parent] = rows[d]

            ids_d, probs_d = row_orders[d]
            if rank == 0:
                # Primary chain edge unlocked: extend chain_nodes and optionally unlock siblings.
                child_lp = -neg_lp
                chain_nodes.append(child_idx)
                chain_tokens.append(tok)
                chain_log_probs.append(child_lp)
                if d + 1 < chain_limit and row_orders[d + 1][0]:
                    nt = row_orders[d + 1][0][0]
                    np_val = max(row_orders[d + 1][1][0], 1e-300)
                    heapq.heappush(
                        heap,
                        (-(child_lp + math.log(np_val)), d + 1, 0, nt, child_idx),
                    )
                if branch_eligible[d] and len(ids_d) > 1 and probs_d[1] > 0.0:
                    sib_lp = chain_log_probs[d] + math.log(max(probs_d[1], 1e-300))
                    heapq.heappush(heap, (-sib_lp, d, 1, ids_d[1], parent))
            else:
                # Alternate sibling leaves never expand depth d + 1 under parallel block drafting.
                next_r = rank + 1
                if next_r < len(ids_d) and probs_d[next_r] > 0.0:
                    sib_lp = chain_log_probs[d] + math.log(max(probs_d[next_r], 1e-300))
                    heapq.heappush(heap, (-sib_lp, d, next_r, ids_d[next_r], parent))

    def _attach_lookup(start_node: int, cont: Sequence[int]) -> int:
        before = len(tokens)
        added = _inject_lookup_chain(
            tokens,
            parents,
            depths,
            is_lookup,
            is_det,
            children_map,
            start_node,
            cont,
            budget=eff_budget,
            max_depth=eff_max_depth,
        )
        for new_idx in range(before, len(tokens)):
            lookup_touched_parents.add(parents[new_idx])
        return added

    # Phase 1: primary cumulative-probability frontier expansion.
    _expand_until(primary_budget, respect_lookup_parents=False)

    # Phase 2: prompt-lookup continuation injection (tail, high-confidence prefix, root).
    if history and len(tokens) < eff_budget:
        if chain_tokens and depths[chain_nodes[-1]] < eff_max_depth:
            tail_cont = _lookup_continuation(
                history,
                anchor_id,
                chain_tokens,
                max_len=eff_max_depth - depths[chain_nodes[-1]],
                min_ngram=min_ng,
                max_ngram=max_ng,
            )
            if tail_cont:
                _attach_lookup(chain_nodes[-1], tail_cont)

        # High-confidence prefix suffix (longest leading low-entropy prefix shorter than tail).
        if len(tokens) < eff_budget and len(chain_tokens) >= 2:
            conf_len = 0
            while conf_len < len(chain_tokens) and not branch_eligible[conf_len]:
                conf_len += 1
            if 1 <= conf_len < len(chain_tokens):
                pref_node = chain_nodes[conf_len]
                pref_cont = _lookup_continuation(
                    history,
                    anchor_id,
                    chain_tokens[:conf_len],
                    max_len=eff_max_depth - depths[pref_node],
                    min_ngram=min_ng,
                    max_ngram=max_ng,
                )
                if pref_cont:
                    _attach_lookup(pref_node, pref_cont)

        if root_lookup and len(tokens) < eff_budget:
            _attach_lookup(0, root_lookup)

    # Phase 3: reclaim any unused reserved budget (e.g. when lookup shared prefix nodes).
    if len(tokens) < eff_budget and heap:
        _expand_until(eff_budget, respect_lookup_parents=True)

    # Final chain-tail lookup pass if phase 3 extended the chain further and space remains.
    if (
        history
        and len(tokens) < eff_budget
        and chain_tokens
        and depths[chain_nodes[-1]] < eff_max_depth
    ):
        tail_cont = _lookup_continuation(
            history,
            anchor_id,
            chain_tokens,
            max_len=eff_max_depth - depths[chain_nodes[-1]],
            min_ngram=min_ng,
            max_ngram=max_ng,
        )
        if tail_cont:
            _attach_lookup(chain_nodes[-1], tail_cont)

    tree = _make_budget_tree(
        tokens,
        parents,
        node_is_lookup=is_lookup,
        node_is_deterministic=is_det,
        budget=eff_budget,
        max_depth=eff_max_depth,
        pad_token_id=eff_pad_id,
    )
    return tree, parent_q_map


def build_linear_chain_tree(
    anchor: int,
    proposal_q_rows: Sequence[Any],
    *,
    width: int,
    budget: int | None = None,
) -> DraftTree:
    """Build a top-1 deterministic linear chain ``DraftTree`` of total width ``M``."""

    w = int(width)
    if w < 1 or w > MAX_TREE_DEPTH + 1:
        raise ValueError(f"linear width must be in [1, {MAX_TREE_DEPTH + 1}], got {w}")
    rows = [
        _normalize_sparse_row(raw_row, row_index=i)
        for i, raw_row in enumerate(proposal_q_rows[: max(0, w - 1)])
    ]
    tokens = [int(anchor)] + [int(r.token_ids[0]) for r in rows]
    parents = [-1] + list(range(len(rows)))
    eff_budget = len(tokens) if budget is None else int(budget)
    return DraftTree.from_parents(
        tokens,
        parents,
        node_is_deterministic=[True] * len(tokens),
        budget=eff_budget,
        max_depth=max(1, len(rows)),
    )


def estimate_expected_tokens_per_round(
    proposal_q_rows: Sequence[Any],
    tree: DraftTree | TreeVerifyLayout,
    *,
    lookup_hit_prob: float = 0.0,
) -> float:
    """Exact analytical ``E[tokens/round] = sum_n P(reach n)`` under ``proposal_q_rows``.

    Evaluates deterministic distinct-sibling acceptance across active nodes
    ``0 .. active_nodes - 1`` assuming calibrated per-depth marginals equal to
    ``proposal_q_rows[depth(parent)]``. Root contributes ``1.0`` (the mandatory
    replacement or bonus token). Lookup nodes extending past ``len(proposal_q_rows)``
    use ``lookup_hit_prob`` (default ``0.0``).
    """

    lh = float(lookup_hit_prob)
    if not (0.0 <= lh <= 1.0):
        raise ValueError(f"lookup_hit_prob must be in [0, 1], got {lookup_hit_prob}")

    rows = [
        r if isinstance(r, SparseDistribution) else _normalize_sparse_row(r, row_index=i)
        for i, r in enumerate(proposal_q_rows)
    ]
    if isinstance(tree, TreeVerifyLayout):
        n = tree.active_nodes
        token_ids = tree.token_ids
        parent_idx = tree.parent_idx
        depths = tree.depth
        lookup_flags = tree.node_is_lookup
    elif isinstance(tree, DraftTree):
        n = tree.size
        token_ids = tree.token_ids
        parent_idx = tree.parent_idx
        depths = tree.depth
        lookup_flags = tree.node_is_lookup
    else:
        raise TypeError(
            f"tree must be DraftTree or TreeVerifyLayout, got {type(tree).__name__}"
        )

    reach = np.zeros((n,), dtype=np.float64)
    reach[0] = 1.0
    for j in range(1, n):
        p_idx = int(parent_idx[j])
        d_parent = int(depths[p_idx])
        tok = int(token_ids[j])
        if d_parent < len(rows):
            step_p = rows[d_parent].probability(tok)
        elif bool(lookup_flags[j]):
            step_p = lh
        else:
            step_p = 0.0
        reach[j] = reach[p_idx] * step_p
    return float(np.sum(reach))


__all__ = [
    "BudgetDraftTree",
    "DEFAULT_BRANCH_ENTROPY_THRESHOLD",
    "SUPPORTED_TREE_BUDGETS",
    "build_dflash_budget_tree",
    "build_linear_chain_tree",
    "estimate_expected_tokens_per_round",
    "row_entropy_nats",
]
