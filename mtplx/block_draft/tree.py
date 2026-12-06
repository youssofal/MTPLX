# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Clean-room packed speculative draft trees and Class B exact verification.

Implements:
- ``DraftTree``: flat topological packed tree (``budget <= 16``,
  ``max_depth <= 8``) carrying ``token_ids``, ``parent_idx`` (``-1`` for root),
  ``depth``, ``position_offsets``, and deterministic/lookup flags.
- ``build_tree_attention_mask``: exact ancestor-causal additive attention mask
  ``[N, N]`` (``0.0`` where ``i`` is an ancestor of ``j`` or ``i == j``,
  ``-inf`` otherwise).
- ``find_prompt_lookup_continuation`` & ``build_topk_branch_tree``: cumulative
  probability frontier expansion with optional n-gram prompt-lookup candidate
  branch injection (huge win on repetitive coding edits).
- ``verify_tree_greedy``: exact Class A argmax longest-matching path walk.
- ``verify_tree_stochastic``: exact Class B multi-branch speculative tree
  rejection sampling with sequential normalized residual updates
  ``norm(max(0, p_rem - q_cond))`` across siblings so marginal token emissions
  match the target distribution identically for both deterministic (top-k /
  prompt-lookup point-mass) and stochastic (without-replacement / independent)
  draft trees.
- ``retained_path_mask_u32``: compact uint32 bitmask of accepted node rows for
  downstream GDN/PLE/QSA cache compaction.
"""

from __future__ import annotations

import heapq
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np

from ..sampling import NonFiniteLogitsError

MAX_TREE_BUDGET: int = 16
MAX_TREE_DEPTH: int = 8
DEFAULT_TREE_BUDGET: int = 8
DEFAULT_BRANCH_WIDTHS: tuple[int, ...] = (2, 2, 1, 1, 1, 1, 1, 1)

ENV_TREE_ENABLED: str = "MTPLX_BLOCK_DRAFT_TREE"
ENV_TREE_BUDGET: str = "MTPLX_BLOCK_DRAFT_TREE_BUDGET"
ENV_TREE_MAX_DEPTH: str = "MTPLX_BLOCK_DRAFT_TREE_MAX_DEPTH"
ENV_TREE_LOOKUP: str = "MTPLX_BLOCK_DRAFT_TREE_LOOKUP"

_ENABLE_TOKENS = frozenset({"1", "on", "true", "yes"})
_DISABLE_TOKENS = frozenset({"0", "off", "false", "no", "none", "disabled"})


def tree_mode_enabled(*, default: bool = False) -> bool:
    """True when ``MTPLX_BLOCK_DRAFT_TREE`` explicitly enables opt-in tree mode."""

    raw = (os.environ.get(ENV_TREE_ENABLED) or "").strip().lower()
    if not raw:
        return bool(default)
    if raw in _ENABLE_TOKENS:
        return True
    if raw in _DISABLE_TOKENS:
        return False
    raise ValueError(f"invalid {ENV_TREE_ENABLED}={raw!r}; expected 1/0/true/false")


def resolve_tree_budget(
    budget: int | None = None,
    *,
    default: int = DEFAULT_TREE_BUDGET,
    respect_env: bool = True,
) -> int:
    """Resolve effective tree node budget in ``[2, MAX_TREE_BUDGET]``."""

    if budget is not None:
        val = int(budget)
    elif respect_env and (raw := (os.environ.get(ENV_TREE_BUDGET) or "").strip()):
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"invalid {ENV_TREE_BUDGET}={raw!r}; expected integer in 2..{MAX_TREE_BUDGET}"
            ) from exc
    else:
        val = int(default)
    if val < 1 or val > MAX_TREE_BUDGET:
        raise ValueError(
            f"tree budget must be in [1, {MAX_TREE_BUDGET}], got {val}"
        )
    return val


def resolve_tree_max_depth(
    max_depth: int | None = None,
    *,
    default: int = MAX_TREE_DEPTH,
    respect_env: bool = True,
) -> int:
    """Resolve effective tree maximum depth in ``[1, MAX_TREE_DEPTH]``."""

    if max_depth is not None:
        val = int(max_depth)
    elif respect_env and (raw := (os.environ.get(ENV_TREE_MAX_DEPTH) or "").strip()):
        try:
            val = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"invalid {ENV_TREE_MAX_DEPTH}={raw!r}; expected integer in 1..{MAX_TREE_DEPTH}"
            ) from exc
    else:
        val = int(default)
    if val < 1 or val > MAX_TREE_DEPTH:
        raise ValueError(
            f"tree max_depth must be in [1, {MAX_TREE_DEPTH}], got {val}"
        )
    return val


def tree_lookup_enabled(*, default: bool = True) -> bool:
    """True unless ``MTPLX_BLOCK_DRAFT_TREE_LOOKUP=0``."""

    raw = (os.environ.get(ENV_TREE_LOOKUP) or "").strip().lower()
    if not raw:
        return bool(default)
    return raw not in _DISABLE_TOKENS


@dataclass(frozen=True)
class DraftTree:
    """Flat topological packed speculative draft tree (root at index 0).

    Every non-root node ``j`` satisfies ``0 <= parent_idx[j] < j`` and
    ``depth[j] == depth[parent_idx[j]] + 1 <= max_depth <= 8``. Sibling
    children of any parent carry strictly distinct token IDs.

    ``node_is_deterministic[j]`` distinguishes deterministic candidates
    (top-k frontier picks or prompt-lookup copies, whose exact conditional
    proposal law is the point mass ``delta_{token_ids[j]}``) from stochastic
    candidates drawn from a parent draft distribution ``q`` (verified with
    sequential conditional rejection sampling).
    """

    token_ids: tuple[int, ...]
    parent_idx: tuple[int, ...]
    depth: tuple[int, ...]
    position_offsets: tuple[int, ...]
    children_of: tuple[tuple[int, ...], ...]
    node_is_lookup: tuple[bool, ...]
    node_is_deterministic: tuple[bool, ...]
    budget: int = DEFAULT_TREE_BUDGET
    max_depth: int = MAX_TREE_DEPTH

    def __post_init__(self) -> None:
        n = len(self.token_ids)
        if n < 1 or n > MAX_TREE_BUDGET:
            raise ValueError(
                f"DraftTree node count must be in [1, {MAX_TREE_BUDGET}], got {n}"
            )
        if self.budget < n or self.budget > MAX_TREE_BUDGET:
            raise ValueError(
                f"DraftTree budget must be in [{n}, {MAX_TREE_BUDGET}], got {self.budget}"
            )
        if self.max_depth < 0 or self.max_depth > MAX_TREE_DEPTH:
            raise ValueError(
                f"DraftTree max_depth must be in [0, {MAX_TREE_DEPTH}], got {self.max_depth}"
            )
        for field_name, seq in (
            ("parent_idx", self.parent_idx),
            ("depth", self.depth),
            ("position_offsets", self.position_offsets),
            ("children_of", self.children_of),
            ("node_is_lookup", self.node_is_lookup),
            ("node_is_deterministic", self.node_is_deterministic),
        ):
            if len(seq) != n:
                raise ValueError(
                    f"DraftTree.{field_name} length {len(seq)} != token_ids length {n}"
                )
        if self.parent_idx[0] != -1:
            raise ValueError(f"root parent_idx[0] must be -1, got {self.parent_idx[0]}")
        if self.depth[0] != 0 or self.position_offsets[0] != 0:
            raise ValueError("root depth and position_offset must both be 0")

        expected_children: list[list[int]] = [[] for _ in range(n)]
        sibling_tokens: list[set[int]] = [set() for _ in range(n)]
        for j in range(1, n):
            p = int(self.parent_idx[j])
            if not (0 <= p < j):
                raise ValueError(
                    f"node {j} parent_idx={p} violates topological order 0 <= parent < j"
                )
            exp_d = self.depth[p] + 1
            if self.depth[j] != exp_d:
                raise ValueError(
                    f"node {j} depth={self.depth[j]} != parent depth + 1 ({exp_d})"
                )
            if exp_d > self.max_depth:
                raise ValueError(
                    f"node {j} depth={exp_d} exceeds max_depth={self.max_depth}"
                )
            if self.position_offsets[j] != exp_d:
                raise ValueError(
                    f"node {j} position_offset={self.position_offsets[j]} != depth {exp_d}"
                )
            tok = int(self.token_ids[j])
            if tok in sibling_tokens[p]:
                raise ValueError(
                    f"duplicate sibling token {tok} under parent {p} at node {j}"
                )
            sibling_tokens[p].add(tok)
            expected_children[p].append(j)
            if self.node_is_lookup[j] and not self.node_is_deterministic[j]:
                raise ValueError(
                    f"lookup node {j} must be marked node_is_deterministic=True"
                )
        for i in range(n):
            if tuple(expected_children[i]) != self.children_of[i]:
                raise ValueError(f"children_of[{i}] does not match parent_idx edges")

    @property
    def size(self) -> int:
        return len(self.token_ids)

    @property
    def lookup_count(self) -> int:
        return sum(1 for flag in self.node_is_lookup[1:] if flag)

    @property
    def is_linear_chain(self) -> bool:
        return all(self.parent_idx[j] == j - 1 for j in range(1, len(self.token_ids)))

    def attention_mask(self, dtype: mx.Dtype = mx.float32) -> mx.array:
        return build_tree_attention_mask(self.parent_idx, dtype=dtype)

    def path_to(self, node_idx: int) -> tuple[int, ...]:
        idx = int(node_idx)
        if not (0 <= idx < len(self.token_ids)):
            raise IndexError(f"node_idx {idx} out of range for size {len(self.token_ids)}")
        rev: list[int] = []
        cur = idx
        while cur != -1:
            rev.append(cur)
            cur = self.parent_idx[cur]
        rev.reverse()
        return tuple(rev)

    def token_ids_array(self) -> mx.array:
        return mx.array(self.token_ids, dtype=mx.int32)

    def position_offsets_array(self) -> mx.array:
        return mx.array(self.position_offsets, dtype=mx.int32)

    @classmethod
    def from_parents(
        cls,
        token_ids: Sequence[int],
        parent_idx: Sequence[int],
        *,
        node_is_lookup: Sequence[bool] | None = None,
        node_is_deterministic: Sequence[bool] | None = None,
        budget: int | None = None,
        max_depth: int = MAX_TREE_DEPTH,
    ) -> "DraftTree":
        """Build a validated :class:`DraftTree` from flat ``token_ids`` and ``parent_idx``."""

        toks = tuple(int(t) for t in token_ids)
        parents = tuple(int(p) for p in parent_idx)
        n = len(toks)
        if n == 0:
            raise ValueError("DraftTree requires at least the root node")
        if len(parents) != n:
            raise ValueError(f"parent_idx length {len(parents)} != token_ids length {n}")
        if parents[0] != -1:
            raise ValueError(f"root parent_idx[0] must be -1, got {parents[0]}")

        depths: list[int] = [0] * n
        children: list[list[int]] = [[] for _ in range(n)]
        for j in range(1, n):
            p = parents[j]
            if not (0 <= p < j):
                raise ValueError(
                    f"node {j} parent_idx={p} violates topological order 0 <= parent < j"
                )
            depths[j] = depths[p] + 1
            children[p].append(j)

        lookup_flags = (
            tuple(False for _ in range(n))
            if node_is_lookup is None
            else tuple(bool(x) for x in node_is_lookup)
        )
        if node_is_deterministic is None:
            det_flags = tuple(True if (j == 0 or lookup_flags[j]) else False for j in range(n))
        else:
            det_flags = tuple(
                bool(d) or bool(lookup_flags[j]) or (j == 0)
                for j, d in enumerate(node_is_deterministic)
            )
        eff_budget = n if budget is None else int(budget)
        depth_t = tuple(depths)
        return cls(
            token_ids=toks,
            parent_idx=parents,
            depth=depth_t,
            position_offsets=depth_t,
            children_of=tuple(tuple(c) for c in children),
            node_is_lookup=lookup_flags,
            node_is_deterministic=det_flags,
            budget=eff_budget,
            max_depth=int(max_depth),
        )


def build_tree_attention_mask(
    parent_idx: Sequence[int] | mx.array | np.ndarray,
    dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Return exact ancestor-causal additive attention mask ``[N, N]``.

    Entry ``[j, i]`` is ``0.0`` if node ``i`` is an ancestor of node ``j`` or
    ``i == j`` (with root ``0`` visible to every node), and ``-inf`` otherwise.
    Disjoint sibling subtrees never attend to each other.
    """

    if isinstance(parent_idx, mx.array):
        parents = [int(x) for x in np.asarray(parent_idx).reshape(-1).tolist()]
    elif isinstance(parent_idx, np.ndarray):
        parents = [int(x) for x in parent_idx.reshape(-1).tolist()]
    else:
        parents = [int(x) for x in parent_idx]

    n = len(parents)
    if n == 0:
        raise ValueError("parent_idx must be non-empty")
    if n > MAX_TREE_BUDGET:
        raise ValueError(
            f"tree attention mask supports at most {MAX_TREE_BUDGET} nodes, got {n}"
        )
    if parents[0] != -1:
        raise ValueError(f"root parent_idx[0] must be -1, got {parents[0]}")

    allowed = np.zeros((n, n), dtype=bool)
    allowed[0, 0] = True
    for j in range(1, n):
        p = parents[j]
        if not (0 <= p < j):
            raise ValueError(
                f"node {j} parent_idx={p} violates topological order 0 <= parent < j"
            )
        allowed[j] = allowed[p]
        allowed[j, j] = True

    if dtype == mx.bool_:
        return mx.array(allowed, dtype=mx.bool_)
    mask_np = np.where(allowed, 0.0, -np.inf).astype(np.float32)
    mask_mx = mx.array(mask_np, dtype=mx.float32)
    return mask_mx if dtype == mx.float32 else mask_mx.astype(dtype)


def find_prompt_lookup_continuation(
    context_tokens: Sequence[int],
    suffix_tokens: Sequence[int] = (),
    *,
    max_len: int = 6,
    min_ngram: int = 2,
    max_ngram: int = 6,
    search_window: int = 8192,
) -> tuple[int, ...]:
    """Find the most recent n-gram suffix match inside ``context_tokens``.

    Searches from longest n-gram (``max_ngram``) down to ``min_ngram``, picking
    the rightmost strictly earlier match so recent edits/code blocks win first.
    Purely deterministic function of prior tokens (safe for Class B point-mass
    verification).
    """

    cap_len = max(0, int(max_len))
    if cap_len == 0:
        return ()
    lo_n = max(1, int(min_ngram))
    hi_n = max(lo_n, int(max_ngram))
    ctx_len = len(context_tokens)
    if ctx_len < lo_n + 1:
        return ()

    if search_window > 0 and ctx_len > search_window:
        ctx = [int(t) for t in context_tokens[-search_window:]]
    else:
        ctx = [int(t) for t in context_tokens]
    suffix = [int(t) for t in suffix_tokens]
    query_src = ctx + suffix if suffix else ctx
    n_ctx = len(ctx)
    n_query = len(query_src)
    hi_eff = min(hi_n, n_query, n_ctx - 1)
    if hi_eff < lo_n:
        return ()

    # Exclude matching the query suffix against its exact own tail in `ctx`.
    max_start_limit = (n_ctx - 1) if suffix else (n_ctx - 1)
    for n_gram in range(hi_eff, lo_n - 1, -1):
        needle = query_src[n_query - n_gram :]
        last_tok = needle[-1]
        # Candidate start `s` must have at least 1 continuation token at `s + n_gram < n_ctx`,
        # and if suffix is empty `s < n_ctx - n_gram` is already guaranteed by `s + n_gram < n_ctx`.
        upper = min(n_ctx - n_gram - 1, max_start_limit - n_gram)
        for start in range(upper, -1, -1):
            if ctx[start + n_gram - 1] != last_tok:
                continue
            if ctx[start : start + n_gram] == needle:
                cont_start = start + n_gram
                cont_end = min(n_ctx, cont_start + cap_len)
                return tuple(ctx[cont_start:cont_end])
    return ()


def _shape_distribution_np(
    values: np.ndarray,
    *,
    is_logits: bool,
    temperature: float,
    top_p: float,
    top_k: int,
) -> np.ndarray:
    """Convert raw 1D logits or probabilities into a normalized float64 distribution.

    Applies MTPLX's exact sampler filter order on logits: temperature scaling,
    full-support softmax, full-support top-p nucleus cutoff, and top-k cap.
    """

    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    vocab = arr.shape[0]
    if vocab == 0:
        raise ValueError("distribution vocabulary must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise NonFiniteLogitsError("non-finite values in speculative tree logits/probs")

    if is_logits:
        temp = float(temperature)
        if temp <= 0.0:
            out = np.zeros(vocab, dtype=np.float64)
            out[int(np.argmax(arr))] = 1.0
            return out
        scaled = arr / temp
        scaled = scaled - float(np.max(scaled))
        ex = np.exp(scaled)
        probs = ex / float(np.sum(ex))
    else:
        probs = np.where(arr > 0.0, arr, 0.0)
        total = float(np.sum(probs))
        if total <= 0.0:
            out = np.zeros(vocab, dtype=np.float64)
            out[0] = 1.0
            return out
        probs = probs / total

    apply_p = 0.0 < float(top_p) < 1.0
    apply_k = 0 < int(top_k) < vocab
    if not apply_p and not apply_k:
        return probs

    # Deterministic descending sort (tie-break by lower token ID).
    # When top_k < vocab, O(V) partition reproduces full lexsort bit-identically.
    if apply_k:
        k = int(top_k)
        kth_val = float(np.partition(probs, vocab - k)[vocab - k])
        above = np.flatnonzero(probs > kth_val)
        need_tied = k - int(above.shape[0])
        if need_tied > 0:
            tied = np.flatnonzero(probs == kth_val)[:need_tied]
            top_idx = np.concatenate([above, tied])
        else:
            top_idx = above[:k]
        sub_order = np.lexsort((top_idx, -probs[top_idx]))
        order = top_idx[sub_order]
        sorted_p = probs[order]
    else:
        order = np.lexsort((np.arange(vocab, dtype=np.int64), -probs))
        sorted_p = probs[order]
    keep = np.ones(sorted_p.shape[0], dtype=bool)
    if apply_p:
        before = np.cumsum(sorted_p) - sorted_p
        keep &= before < float(top_p)
        keep[0] = True

    filtered = np.zeros(vocab, dtype=np.float64)
    kept_idx = order[keep]
    kept_p = sorted_p[keep]
    total_kept = float(np.sum(kept_p))
    if total_kept <= 0.0:
        filtered[int(order[0])] = 1.0
        return filtered
    filtered[kept_idx] = kept_p / total_kept
    return filtered


def _infer_is_logits(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    if not np.all(np.isfinite(arr)):
        return True
    if float(np.min(arr)) < -1e-5:
        return True
    row_sums = np.sum(arr, axis=-1)
    if np.all(np.abs(row_sums - 1.0) <= 1e-2):
        return False
    return True


def _uniform_draws(
    rng_key: mx.array | np.random.Generator | int | None,
    count: int,
) -> np.ndarray:
    n = max(1, int(count))
    if rng_key is None:
        return np.random.default_rng(0).random(n)
    if isinstance(rng_key, np.random.Generator):
        return rng_key.random(n)
    if isinstance(rng_key, mx.array):
        draws = mx.random.uniform(shape=(n,), dtype=mx.float32, key=rng_key)
        mx.eval(draws)
        return np.asarray(draws, dtype=np.float64)
    if isinstance(rng_key, (int, np.integer)):
        key = mx.random.key(int(rng_key))
        draws = mx.random.uniform(shape=(n,), dtype=mx.float32, key=key)
        mx.eval(draws)
        return np.asarray(draws, dtype=np.float64)
    raise TypeError(
        f"rng_key must be mx.array key, np.random.Generator, int, or None; got {type(rng_key).__name__}"
    )


def _sample_categorical_np(probs: np.ndarray, u: float) -> int:
    total = float(np.sum(probs))
    if total <= 0.0:
        return 0
    normed = probs / total
    cdf = np.cumsum(normed, dtype=np.float64)
    hits = np.flatnonzero((normed > 0.0) & (cdf > u))
    if hits.size > 0:
        return int(hits[0])
    nz = np.flatnonzero(normed > 0.0)
    return int(nz[-1]) if nz.size > 0 else 0


def _inject_lookup_chain(
    tokens: list[int],
    parents: list[int],
    depths: list[int],
    is_lookup: list[bool],
    is_det: list[bool],
    children_map: list[dict[int, int]],
    start_node: int,
    continuation: Sequence[int],
    *,
    budget: int,
    max_depth: int,
) -> int:
    """Attach a deterministic lookup continuation starting at ``start_node``, sharing prefixes."""

    cur = int(start_node)
    added = 0
    for raw_tok in continuation:
        if depths[cur] >= max_depth:
            break
        tok = int(raw_tok)
        existing = children_map[cur].get(tok)
        if existing is not None:
            cur = existing
            continue
        if len(tokens) >= budget:
            break
        new_idx = len(tokens)
        tokens.append(tok)
        parents.append(cur)
        depths.append(depths[cur] + 1)
        is_lookup.append(True)
        is_det.append(True)
        children_map[cur][tok] = new_idx
        children_map.append({})
        cur = new_idx
        added += 1
    return added


def build_topk_branch_tree(
    draft_probs_or_logits: Any,
    budget: int = DEFAULT_TREE_BUDGET,
    max_depth: int = MAX_TREE_DEPTH,
    branch_widths: Sequence[int] = DEFAULT_BRANCH_WIDTHS,
    *,
    anchor_token: int = 0,
    candidate_ids: mx.array | np.ndarray | None = None,
    is_logits: bool | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    stochastic: bool = False,
    rng_key: mx.array | np.random.Generator | int | None = None,
    context_tokens: Sequence[int] | None = None,
    lookup_min_ngram: int = 2,
    lookup_max_ngram: int = 6,
    lookup_max_len: int | None = None,
) -> DraftTree:
    """Build a packed :class:`DraftTree` expanding highest cumulative-probability frontier nodes.

    Accepts:
    - A ``BlockProposal`` (``candidates [D, K]``, ``transitions [D, K, K]``).
    - A 2D ``[D, V]`` array of per-depth draft probabilities or logits (or
      ``[D, K]`` with explicit ``candidate_ids [D, K]``).
    - A 3D ``[D, K, K]`` transition tensor with ``candidate_ids [D, K]``.

    When ``context_tokens`` is supplied and contains a recent n-gram suffix
    match, injects a deterministic prompt-lookup candidate branch (sharing any
    matching prefix nodes) with ``node_is_lookup=True`` and
    ``node_is_deterministic=True`` so Class B verification stays exact.
    """

    eff_budget = resolve_tree_budget(budget, respect_env=False)
    eff_max_depth = resolve_tree_max_depth(max_depth, respect_env=False)

    # Unwrap BlockProposal cleanly without creating a circular hard import.
    if hasattr(draft_probs_or_logits, "candidates") and hasattr(
        draft_probs_or_logits, "transitions"
    ):
        cand_arr = np.asarray(draft_probs_or_logits.candidates, dtype=np.int64)
        raw_arr = np.asarray(draft_probs_or_logits.transitions, dtype=np.float64)
        inferred_logits = True if is_logits is None else bool(is_logits)
        apply_nucleus = bool(getattr(draft_probs_or_logits, "nucleus", True))
        eff_top_p = float(top_p) if apply_nucleus else 1.0
    else:
        raw_arr = np.asarray(draft_probs_or_logits, dtype=np.float64)
        cand_arr = None if candidate_ids is None else np.asarray(candidate_ids, dtype=np.int64)
        inferred_logits = _infer_is_logits(raw_arr) if is_logits is None else bool(is_logits)
        eff_top_p = float(top_p)

    if raw_arr.ndim == 2:
        n_rows, row_width = int(raw_arr.shape[0]), int(raw_arr.shape[1])
        is_transition = False
        if cand_arr is not None and cand_arr.shape != (n_rows, row_width):
            raise ValueError(
                f"candidate_ids shape {cand_arr.shape} != draft shape {raw_arr.shape}"
            )
    elif raw_arr.ndim == 3:
        n_rows, n_senders, row_width = raw_arr.shape
        if cand_arr is None or cand_arr.shape != (n_rows, row_width):
            raise ValueError(
                f"3D transition table {raw_arr.shape} requires candidate_ids [D, K]"
            )
        if n_senders < 1:
            raise ValueError("transition table must have at least 1 sender")
        is_transition = True
    else:
        raise ValueError(
            f"draft_probs_or_logits must be 2D or 3D (or BlockProposal), got shape {raw_arr.shape}"
        )

    eff_widths = tuple(max(1, int(w)) for w in branch_widths) if branch_widths else (1,)

    def width_at(d: int) -> int:
        return eff_widths[d] if d < len(eff_widths) else eff_widths[-1]

    def row_probs_and_ids(row: int, sender: int) -> tuple[np.ndarray, np.ndarray]:
        vec = raw_arr[row, sender] if is_transition else raw_arr[row]
        probs = _shape_distribution_np(
            vec,
            is_logits=inferred_logits,
            temperature=temperature,
            top_p=eff_top_p,
            top_k=top_k,
        )
        ids = (
            cand_arr[row]
            if cand_arr is not None
            else np.arange(probs.shape[0], dtype=np.int64)
        )
        return ids, probs

    # Compute optional root-anchored prompt-lookup continuation BEFORE drafting
    # so lookup branch injection never collides with stochastic draw validity.
    lookup_cont: tuple[int, ...] = ()
    if context_tokens is not None and len(context_tokens) >= lookup_min_ngram + 1:
        cap_lookup = (
            min(eff_max_depth, max(1, eff_budget - 1))
            if lookup_max_len is None
            else min(int(lookup_max_len), eff_max_depth, max(1, eff_budget - 1))
        )
        ctx_list = [int(t) for t in context_tokens]
        if ctx_list[-1] == int(anchor_token):
            lookup_cont = find_prompt_lookup_continuation(
                ctx_list,
                max_len=cap_lookup,
                min_ngram=lookup_min_ngram,
                max_ngram=lookup_max_ngram,
            )
        else:
            lookup_cont = find_prompt_lookup_continuation(
                ctx_list,
                suffix_tokens=(int(anchor_token),),
                max_len=cap_lookup,
                min_ngram=lookup_min_ngram,
                max_ngram=lookup_max_ngram,
            )

    # Reserve enough slots so a genuine lookup match isn't squeezed out by low-prob leaves,
    # while keeping at least the root + top-1 draft chain anchor slot available.
    lookup_reserve = (
        min(len(lookup_cont), max(0, eff_budget - 2))
        if (lookup_cont and eff_budget >= 3 and n_rows > 0)
        else (min(len(lookup_cont), max(0, eff_budget - 1)) if lookup_cont else 0)
    )
    primary_budget = max(1, eff_budget - lookup_reserve)

    tokens: list[int] = [int(anchor_token)]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    is_lookup: list[bool] = [False]
    is_det: list[bool] = [True]
    children_map: list[dict[int, int]] = [{}]

    # Each stochastic iteration appends a node (<= eff_budget - 1 draws total).
    draws = _uniform_draws(rng_key, max(4, eff_budget * 2)) if stochastic else None
    draw_cursor = 0

    # Max-heap via (-log_cum_prob, node_idx, sender_slot) so highest cumulative-prob
    # frontier nodes expand first, tie-breaking deterministically by node index.
    frontier: list[tuple[float, int, int]] = [(0.0, 0, 0)]
    deferred_candidates: list[tuple[float, int, int, int]] = []

    def expand_node(node_idx: int, sender: int, neg_log_p: float, limit: int) -> None:
        nonlocal draw_cursor
        d = depths[node_idx]
        if d >= eff_max_depth or d >= n_rows or len(tokens) >= limit:
            return
        ids, probs = row_probs_and_ids(d, sender)
        branch = min(width_at(d), probs.shape[0])
        if stochastic:
            assert draws is not None
            rem = probs.copy()
            # Exclude tokens already attached as children of node_idx.
            for existing_tok in children_map[node_idx]:
                rem[ids == existing_tok] = 0.0
            picked = 0
            while picked < branch and len(tokens) < limit:
                total_rem = float(np.sum(rem))
                if total_rem <= 1e-15:
                    break
                if draw_cursor >= draws.shape[0]:
                    if isinstance(rng_key, mx.array):
                        rng_key, sub_key = mx.random.split(rng_key)
                        draws = _uniform_draws(sub_key, draws.shape[0])
                    else:
                        draws = _uniform_draws(rng_key, draws.shape[0])
                    draw_cursor = 0
                u = float(draws[draw_cursor])
                draw_cursor += 1
                slot = _sample_categorical_np(rem / total_rem, u)
                tok = int(ids[slot])
                p_tok = max(float(probs[slot]), 1e-30)
                rem[ids == tok] = 0.0
                if tok in children_map[node_idx]:
                    continue
                child_idx = len(tokens)
                tokens.append(tok)
                parents.append(node_idx)
                depths.append(d + 1)
                is_lookup.append(False)
                is_det.append(False)
                children_map[node_idx][tok] = child_idx
                children_map.append({})
                child_nlp = neg_log_p - math.log(p_tok)
                if d + 1 < eff_max_depth and d + 1 < n_rows:
                    heapq.heappush(frontier, (child_nlp, child_idx, slot))
                picked += 1
        else:
            order = np.lexsort((ids, -probs))
            picked = 0
            for raw_slot in order:
                if picked >= branch:
                    break
                slot = int(raw_slot)
                tok = int(ids[slot])
                p_tok = float(probs[slot])
                if tok in children_map[node_idx]:
                    continue
                if p_tok <= 0.0 and picked > 0:
                    break
                child_nlp = neg_log_p - math.log(max(p_tok, 1e-30))
                if len(tokens) < limit:
                    child_idx = len(tokens)
                    tokens.append(tok)
                    parents.append(node_idx)
                    depths.append(d + 1)
                    is_lookup.append(False)
                    is_det.append(True)
                    children_map[node_idx][tok] = child_idx
                    children_map.append({})
                    if d + 1 < eff_max_depth and d + 1 < n_rows:
                        heapq.heappush(frontier, (child_nlp, child_idx, slot))
                else:
                    deferred_candidates.append((child_nlp, node_idx, tok, slot))
                picked += 1

    while frontier and len(tokens) < primary_budget:
        nlp, node_idx, sender = heapq.heappop(frontier)
        expand_node(node_idx, sender, nlp, primary_budget)

    # Inject root-anchored prompt-lookup branch (sharing any matching prefix nodes).
    if lookup_cont:
        _inject_lookup_chain(
            tokens,
            parents,
            depths,
            is_lookup,
            is_det,
            children_map,
            0,
            lookup_cont,
            budget=eff_budget,
            max_depth=eff_max_depth,
        )

    # Spend any unused budget left over (e.g. when lookup shared prefix nodes).
    if len(tokens) < eff_budget and deferred_candidates:
        deferred_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for child_nlp, node_idx, tok, slot in deferred_candidates:
            if len(tokens) >= eff_budget:
                break
            d = depths[node_idx]
            if d >= eff_max_depth or tok in children_map[node_idx]:
                continue
            child_idx = len(tokens)
            tokens.append(tok)
            parents.append(node_idx)
            depths.append(d + 1)
            is_lookup.append(False)
            is_det.append(True)
            children_map[node_idx][tok] = child_idx
            children_map.append({})
            if d + 1 < eff_max_depth and d + 1 < n_rows:
                heapq.heappush(frontier, (child_nlp, child_idx, slot))

    while frontier and len(tokens) < eff_budget:
        nlp, node_idx, sender = heapq.heappop(frontier)
        expand_node(node_idx, sender, nlp, eff_budget)

    return DraftTree.from_parents(
        tokens,
        parents,
        node_is_lookup=is_lookup,
        node_is_deterministic=is_det,
        budget=eff_budget,
        max_depth=eff_max_depth,
    )


def _normalize_target_logits_2d(
    target_logits: mx.array | np.ndarray,
    expected_nodes: int,
) -> np.ndarray:
    arr = np.asarray(target_logits, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError(
            f"target_logits must have shape [N, V] or [1, N, V], got {arr.shape}"
        )
    if arr.shape[0] < expected_nodes:
        raise ValueError(
            f"target_logits has {arr.shape[0]} rows, need at least {expected_nodes}"
        )
    return arr[:expected_nodes]


def verify_tree_greedy(
    tree: DraftTree,
    target_logits: mx.array | np.ndarray,
) -> tuple[list[int], list[int], int]:
    """Exact Class A greedy longest-matching path walk over ``tree``.

    Returns ``(accepted_token_ids, accepted_node_indices, bonus_token_id)``:
    - ``accepted_token_ids``: accepted draft tokens (excluding root anchor ``0``).
    - ``accepted_node_indices``: retained node rows starting with ``0`` (root
      anchor), so ``len(accepted_node_indices) == len(accepted_token_ids) + 1``.
    - ``bonus_token_id``: target argmax token at the terminal accepted node
      (replacement on miss, or bonus token after leaf accept).
    """

    logits_np = _normalize_target_logits_2d(target_logits, tree.size)
    accepted_tokens: list[int] = []
    accepted_nodes: list[int] = [0]
    cur = 0
    while True:
        row = logits_np[cur]
        if not np.all(np.isfinite(row)):
            raise NonFiniteLogitsError(f"non-finite target logits at tree node {cur}")
        best_tok = int(np.argmax(row))
        matched_child: int | None = None
        for child in tree.children_of[cur]:
            if tree.token_ids[child] == best_tok:
                matched_child = child
                break
        if matched_child is None:
            return accepted_tokens, accepted_nodes, best_tok
        accepted_tokens.append(best_tok)
        accepted_nodes.append(matched_child)
        cur = matched_child


def _extract_parent_draft_law(
    draft_probs: Any,
    parent: int,
    vocab_size: int,
    prior_stochastic_tokens: Sequence[int],
    *,
    with_replacement: bool,
) -> np.ndarray:
    """Resolve normalized float64 conditional draft distribution ``q_cond`` over ``vocab_size``."""

    if isinstance(draft_probs, Mapping):
        if parent not in draft_probs:
            raise ValueError(
                f"stochastic child of parent {parent} missing entry in draft_probs mapping"
            )
        entry = draft_probs[parent]
        if isinstance(entry, tuple) and len(entry) == 2:
            ids = np.asarray(entry[0], dtype=np.int64).reshape(-1)
            probs = np.asarray(entry[1], dtype=np.float64).reshape(-1)
            q = np.zeros(vocab_size, dtype=np.float64)
            valid = (ids >= 0) & (ids < vocab_size) & np.isfinite(probs) & (probs > 0.0)
            np.add.at(q, ids[valid], probs[valid])
        elif hasattr(entry, "token_ids") and hasattr(entry, "probs"):
            ids = np.asarray(entry.token_ids, dtype=np.int64).reshape(-1)
            probs = np.asarray(entry.probs, dtype=np.float64).reshape(-1)
            q = np.zeros(vocab_size, dtype=np.float64)
            valid = (ids >= 0) & (ids < vocab_size) & np.isfinite(probs) & (probs > 0.0)
            np.add.at(q, ids[valid], probs[valid])
        else:
            raw = np.asarray(entry, dtype=np.float64).reshape(-1)
            if raw.shape[0] != vocab_size:
                raise ValueError(
                    f"parent {parent} draft_probs length {raw.shape[0]} != vocab {vocab_size}"
                )
            q = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)
    else:
        arr = np.asarray(draft_probs, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != vocab_size:
            raise ValueError(
                f"draft_probs array must have shape [N, {vocab_size}], got {arr.shape}"
            )
        if parent >= arr.shape[0]:
            raise ValueError(
                f"parent {parent} out of bounds for draft_probs with {arr.shape[0]} rows"
            )
        raw = arr[parent]
        q = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)

    if not with_replacement and prior_stochastic_tokens:
        for prev_tok in prior_stochastic_tokens:
            if 0 <= prev_tok < vocab_size:
                q[prev_tok] = 0.0

    total = float(np.sum(q))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(
            f"conditional draft distribution at parent {parent} has zero remaining mass"
        )
    q /= total
    return q


def verify_tree_stochastic(
    tree: DraftTree,
    draft_probs: Any,
    target_logits: mx.array | np.ndarray,
    temperature: float,
    top_p: float,
    top_k: int,
    rng_key: mx.array | np.random.Generator | int | None,
    *,
    with_replacement: bool = False,
) -> tuple[list[int], list[int], int]:
    """Exact Class B multi-branch speculative tree rejection sampling.

    At each visited parent node ``u``, starts with ``p_rem = p_target(u)``
    (exact temperature + full-vocab top-p + top-k target distribution) and
    tests each sibling child ``c`` sequentially against its true conditional
    proposal law ``q_c``:
    - Deterministic / prompt-lookup nodes (``tree.node_is_deterministic[c]`` or
      ``draft_probs is None``): ``q_c = delta_{tok}``, so ``alpha = p_rem[tok]``
      and rejection zeroes ``tok`` and renormalizes ``p_rem``.
    - Stochastic drafted nodes: ``q_c`` is the parent's base distribution
      renormalized after masking already-tested stochastic siblings (unless
      ``with_replacement=True``), ``alpha = min(1, p_rem[tok] / q_c[tok])``,
      and rejection updates ``p_rem <- norm(max(0, p_rem - q_c))``.

    By induction over siblings and tree depth, the marginal distribution of
    every emitted token equals ``p_target`` identically (Class B exact; delegates
    to :func:`verify_tree_greedy` when ``temperature <= 0.0``).

    Returns ``(accepted_token_ids, accepted_node_indices, bonus_token_id)``
    matching :func:`verify_tree_greedy`.
    """

    temp = float(temperature)
    if temp <= 0.0:
        return verify_tree_greedy(tree, target_logits)

    logits_np = _normalize_target_logits_2d(target_logits, tree.size)
    vocab_size = int(logits_np.shape[1])

    # Pre-draw enough independent uniform(0, 1) variates for worst-case walk:
    # at most (tree.size - 1) acceptance tests + 1 residual/bonus categorical draw.
    draws = _uniform_draws(rng_key, tree.size + 1)
    draw_idx = 0

    accepted_tokens: list[int] = []
    accepted_nodes: list[int] = [0]
    cur = 0

    while True:
        p_rem = _shape_distribution_np(
            logits_np[cur],
            is_logits=True,
            temperature=temp,
            top_p=float(top_p),
            top_k=int(top_k),
        )
        children = tree.children_of[cur]
        if not children:
            bonus = _sample_categorical_np(p_rem, float(draws[draw_idx]))
            return accepted_tokens, accepted_nodes, bonus

        accepted_child: int | None = None
        prior_stochastic: list[int] = []
        for child in children:
            tok = int(tree.token_ids[child])
            if not (0 <= tok < vocab_size):
                continue
            u_acc = float(draws[draw_idx])
            draw_idx += 1

            is_det_child = bool(tree.node_is_deterministic[child]) or (draft_probs is None)
            if is_det_child:
                p_tok = float(p_rem[tok])
                alpha = min(1.0, max(0.0, p_tok))
                if u_acc < alpha:
                    accepted_child = child
                    break
                res = p_rem.copy()
                res[tok] = 0.0
                res_sum = float(np.sum(res))
                if res_sum <= 1e-15:
                    # Floating-point tie when alpha ~= 1.0: accept tok cleanly.
                    accepted_child = child
                    break
                p_rem = res / res_sum
            else:
                q_cond = _extract_parent_draft_law(
                    draft_probs,
                    cur,
                    vocab_size,
                    prior_stochastic,
                    with_replacement=with_replacement,
                )
                prior_stochastic.append(tok)
                q_tok = float(q_cond[tok])
                p_tok = float(p_rem[tok])
                if q_tok > 0.0:
                    alpha = min(1.0, p_tok / q_tok)
                else:
                    alpha = 1.0 if p_tok > 0.0 else 0.0
                if u_acc < alpha:
                    accepted_child = child
                    break
                res = np.maximum(0.0, p_rem - q_cond)
                res_sum = float(np.sum(res))
                if res_sum <= 1e-15:
                    # Numerical tie when p_rem == q_cond (alpha == 1.0 everywhere).
                    accepted_child = child
                    break
                p_rem = res / res_sum

        if accepted_child is None:
            replacement = _sample_categorical_np(p_rem, float(draws[draw_idx]))
            return accepted_tokens, accepted_nodes, replacement

        accepted_tokens.append(int(tree.token_ids[accepted_child]))
        accepted_nodes.append(int(accepted_child))
        cur = int(accepted_child)


def retained_path_mask_u32(accepted_node_indices: Sequence[int]) -> int:
    """Pack accepted tree node indices into an exact unsigned 32-bit bitmask.

    Bit ``k`` is ``1`` iff node index ``k`` lies on the committed root-to-leaf
    path, matching downstream GDN/PLE/QSA cache compaction contracts.
    """

    mask = 0
    for raw_idx in accepted_node_indices:
        idx = int(raw_idx)
        if idx < 0 or idx >= 32:
            raise ValueError(
                f"retained_path_mask_u32 node index must be in [0, 31], got {idx}"
            )
        mask |= 1 << idx
    return int(mask & 0xFFFFFFFF)


__all__ = [
    "DEFAULT_BRANCH_WIDTHS",
    "DEFAULT_TREE_BUDGET",
    "DraftTree",
    "ENV_TREE_BUDGET",
    "ENV_TREE_ENABLED",
    "ENV_TREE_LOOKUP",
    "ENV_TREE_MAX_DEPTH",
    "MAX_TREE_BUDGET",
    "MAX_TREE_DEPTH",
    "build_topk_branch_tree",
    "build_tree_attention_mask",
    "find_prompt_lookup_continuation",
    "resolve_tree_budget",
    "resolve_tree_max_depth",
    "retained_path_mask_u32",
    "tree_lookup_enabled",
    "tree_mode_enabled",
    "verify_tree_greedy",
    "verify_tree_stochastic",
]
