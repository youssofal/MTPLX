"""Best-first DFlash2 speculative trees, context-aware adaptive sizing, copy splicing,
and 100% mathematically lossless multi-child tree verification.

Exactness invariant (multi-child rejection sampling without replacement):
At any tree node ``u`` with exact target distribution ``p`` (after temperature, top-k,
top-p, min-p shaping) and ordered children ``c_1, ..., c_C`` with tokens ``x_1, ..., x_C``:

1. Initialize ``p_rem = p``.
2. For each child ``i = 1 .. C``:
   - Let ``q_i`` be the exact conditional draft distribution that generated ``x_i``
     given ``(x_1, ..., x_{i-1})``:
       * For stochastic DFlash2 children drawn without replacement from ``q_base``,
         ``q_i`` is ``q_base`` masked on prior stochastic siblings ``{x_1, ..., x_{i-1}}``
         and renormalized.
       * For deterministic / copy-lane children (``node_is_copy=True``), ``q_i`` is the
         exact point mass ``delta_{x_i}``.
   - Accept ``x_i`` with probability ``alpha_i = min(1, p_rem(x_i) / q_i(x_i))``.
     If accepted, emit ``x_i`` and descend to node ``c_i``.
   - If rejected, update ``p_rem <- max(p_rem - q_i, 0) / Z_i`` where
     ``Z_i = sum_y max(p_rem(y) - q_i(y), 0)``.
3. If all children are rejected (or ``u`` is a leaf), draw the bonus/correction token
   from ``p_rem`` and terminate the walk.

Because ``p_rem`` after rejecting ``x_1`` depends only on ``(p, q_1)`` (not on the realized
value of ``x_1``), induction over ``C`` proves that the output marginal at every tree node
equals ``p`` identically, whether children are stochastic without replacement, deterministic
copy splices, or a hybrid of both.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Sequence

import mlx.core as mx
import numpy as np

from mtplx.sampling import apply_top_p_top_k, min_p_filter, softmax
from .config import configured_tree_width_cap


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _logit(p: float, eps: float = 1e-6) -> float:
    clipped = min(1.0 - eps, max(eps, float(p)))
    return math.log(clipped / (1.0 - clipped))


def _softmax_1d(scores: np.ndarray, *, temperature: float = 1.0, tau: float = 1.0) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    if arr.size == 0:
        return arr
    scale = max(float(temperature), 1e-6) * max(float(tau), 1e-6)
    scaled = arr / scale
    scaled = scaled - np.max(scaled)
    ex = np.exp(scaled)
    total = float(ex.sum())
    if not math.isfinite(total) or total <= 0.0:
        return np.full(arr.shape, 1.0 / arr.size, dtype=np.float64)
    return ex / total


def _shape_proposal_q(
    scores: np.ndarray,
    *,
    temperature: float = 1.0,
    tau: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Shape candidate proposal probabilities ``q_base`` with temperature and optional filters.

    Any valid distribution supported on ``candidates`` is 100% mathematically lossless under
    multi-child without-replacement rejection sampling; matching the target's ``top_k``,
    ``top_p``, and ``min_p`` filters eliminates wasted out-of-nucleus branches and strictly
    improves acceptance rate.
    """
    q = _softmax_1d(scores, temperature=temperature, tau=tau)
    if q.size <= 1:
        return q
    k_lim = int(top_k or 0)
    tp = float(top_p)
    mp = float(min_p)
    if not ((0 < k_lim < q.size) or (0.0 < tp < 1.0) or mp > 0.0):
        return q

    order = np.argsort(-q, kind="mergesort")
    keep = np.ones(q.size, dtype=bool)
    if 0 < k_lim < q.size:
        k_mask = np.zeros(q.size, dtype=bool)
        k_mask[order[:k_lim]] = True
        keep &= k_mask
    if 0.0 < tp < 1.0:
        sorted_q = q[order]
        cum_before = np.concatenate(([0.0], np.cumsum(sorted_q)[:-1]))
        p_keep_sorted = cum_before < tp
        if not np.any(p_keep_sorted):
            p_keep_sorted[0] = True
        p_mask = np.zeros(q.size, dtype=bool)
        p_mask[order[p_keep_sorted]] = True
        keep &= p_mask
    if mp > 0.0:
        p_max = float(q[order[0]])
        m_mask = q >= mp * p_max
        if np.any(m_mask & keep):
            keep &= m_mask
    if not np.any(keep):
        keep[order[0]] = True
    out = np.where(keep, q, 0.0)
    total = float(out.sum())
    if not math.isfinite(total) or total <= 0.0:
        out = np.zeros_like(q)
        out[order[0]] = 1.0
        return out
    return out / total


# ---------------------------------------------------------------------------
# Online Per-Depth Calibration
# ---------------------------------------------------------------------------


class TreeCalib:
    """Online damped logistic calibrator mapping raw draft confidence to acceptance odds.

    Model: ``logit(p_cal) = slope * logit(q) + intercept[depth]``
    Updated online via bounded SGD after every verified tree round.
    """

    def __init__(
        self,
        max_depth: int = 16,
        *,
        slope: float = 0.85,
        lr: float = 0.04,
        copy_prior: float = 0.88,
    ):
        self.max_depth = int(max_depth)
        self.slope = float(slope)
        self.lr = float(lr)
        self.intercepts = np.array(
            [-0.10 - 0.12 * d for d in range(self.max_depth)], dtype=np.float64
        )
        self.copy_rate = float(copy_prior)
        self.updates = 0

    def predict(self, q_prob: float, depth: int, *, is_copy: bool = False) -> float:
        """Calibrated acceptance probability for a node at ``depth`` (1-indexed)."""
        if is_copy:
            decay = 0.985 ** max(0, int(depth) - 1)
            return min(0.99, max(0.05, self.copy_rate * decay))
        idx = min(max(0, int(depth) - 1), self.max_depth - 1)
        z = self.slope * _logit(q_prob) + float(self.intercepts[idx])
        return min(0.995, max(0.005, _sigmoid(z)))

    def observe(
        self,
        q_prob: float,
        depth: int,
        accepted: bool,
        *,
        is_copy: bool = False,
    ) -> None:
        """Update online calibration from one verified node outcome."""
        y = 1.0 if accepted else 0.0
        if is_copy:
            self.copy_rate = 0.92 * self.copy_rate + 0.08 * y
            self.updates += 1
            return
        idx = min(max(0, int(depth) - 1), self.max_depth - 1)
        x = _logit(q_prob)
        pred = _sigmoid(self.slope * x + float(self.intercepts[idx]))
        err = y - pred
        self.slope = float(np.clip(self.slope + self.lr * err * np.clip(x, -4.0, 4.0) * 0.25, 0.2, 2.5))
        self.intercepts[idx] = float(np.clip(self.intercepts[idx] + self.lr * err, -3.5, 3.5))
        self.updates += 1


# ---------------------------------------------------------------------------
# Candidate Lattice & Speculative Tree Structures
# ---------------------------------------------------------------------------


@dataclass
class CandidateLattice:
    """Host-side selector lattice over ``m`` future positions and ``k`` candidates per position."""

    candidates: np.ndarray  # [m, k] int32
    unary: np.ndarray  # [m, k] float32
    scores0: np.ndarray  # [k] float32 (anchor -> pos 0)
    scores_edges: np.ndarray  # [m-1, k, k] float32 (pos t-1 cand a -> pos t cand b)
    anchor_id: int

    @property
    def num_positions(self) -> int:
        return int(self.candidates.shape[0])

    @property
    def top_k(self) -> int:
        return int(self.candidates.shape[1])

    @classmethod
    def from_mlx(cls, lattice_dict: dict[str, mx.array], anchor_id: int) -> CandidateLattice:
        cands_mx = lattice_dict["candidates"]
        unary_mx = lattice_dict["unary"]
        s0_mx = lattice_dict["scores0"]
        se_mx = lattice_dict["scores_edges"]
        if cands_mx.dtype != mx.int32:
            cands_mx = cands_mx.astype(mx.int32)
        if unary_mx.dtype != mx.float32:
            unary_mx = unary_mx.astype(mx.float32)
        if s0_mx.dtype != mx.float32:
            s0_mx = s0_mx.astype(mx.float32)
        if se_mx.dtype != mx.float32:
            se_mx = se_mx.astype(mx.float32)
        # Single batched evaluation for the tiny <= 4 KB lattice tensors (zero extra syncs).
        mx.eval(cands_mx, unary_mx, s0_mx, se_mx)
        return cls(
            candidates=np.asarray(cands_mx),
            unary=np.asarray(unary_mx),
            scores0=np.asarray(s0_mx),
            scores_edges=np.asarray(se_mx),
            anchor_id=int(anchor_id),
        )


@dataclass(frozen=True, slots=True)
class CopyCredit:
    matched: int
    agreed: int
    verified: int
    committed: int


@dataclass
class DraftTree:
    """Preorder speculative verify tree rooted at row 0 (the committed anchor token).

    Invariants:
      - ``tokens[0] == anchor_id``, ``parents[0] == -1``, ``depths[0] == 0``.
      - For every node ``i > 0``, ``0 <= parents[i] < i`` and ``depths[i] == depths[parents[i]] + 1``.
      - ``ancestor_masks[i]`` has bit ``j`` set iff node ``j`` is an ancestor of ``i`` (including ``i``).
      - ``children_of[u]`` lists children of ``u`` in the exact sampling / verification order.
      - For every expanded parent ``u`` with stochastic children, ``parent_candidates[u]`` and
        ``parent_q_base[u]`` give the exact discrete base draft law ``q_u`` (summing to 1).
    """

    tokens: np.ndarray  # [W] int32
    parents: np.ndarray  # [W] int32
    depths: np.ndarray  # [W] int32
    ancestor_masks: np.ndarray  # [W] uint32
    children_of: list[list[int]]
    parent_candidates: dict[int, np.ndarray] = field(default_factory=dict)
    parent_q_base: dict[int, np.ndarray] = field(default_factory=dict)
    node_q_cond: np.ndarray = field(default_factory=lambda: np.ones(1, dtype=np.float32))
    node_cal_prob: np.ndarray = field(default_factory=lambda: np.ones(1, dtype=np.float32))
    node_is_copy: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=bool))
    is_stochastic: bool = False

    @property
    def width(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def max_depth(self) -> int:
        return int(self.depths.max()) if self.width else 0

    @property
    def has_copy_nodes(self) -> bool:
        return bool(np.any(self.node_is_copy))

    def copy_credit(self, copy_ids, kept_path) -> CopyCredit | None:
        """Count only added edges in the verified tree and on the final committed path.
        A shared prefix keeps its learned proposal law. The root and bonus own no edge.
        """
        if not copy_ids:
            return None
        agreed = parent = 0
        for token in copy_ids:
            for child in self.children_of[parent]:
                if self.tokens[child] == token and not self.node_is_copy[child]:
                    parent = child
                    agreed += 1
                    break
            else:
                break
        return CopyCredit(
            len(copy_ids), agreed, int(np.count_nonzero(self.node_is_copy)),
            sum(int(self.node_is_copy[row]) for row in kept_path[1:]),
        )

    def prefix(self, width: int) -> DraftTree:
        """Return a valid preorder sub-tree containing the first ``width`` nodes (``1 <= width <= W``)."""
        w = max(1, min(int(width), self.width))
        if w == self.width:
            return self
        children_of = [[c for c in self.children_of[u] if c < w] for u in range(w)]
        parent_cands = {u: v for u, v in self.parent_candidates.items() if u < w and children_of[u]}
        parent_q = {u: v for u, v in self.parent_q_base.items() if u < w and children_of[u]}
        mask_clip = (1 << w) - 1
        return DraftTree(
            tokens=self.tokens[:w].copy(),
            parents=self.parents[:w].copy(),
            depths=self.depths[:w].copy(),
            ancestor_masks=(self.ancestor_masks[:w] & np.uint32(mask_clip)).copy(),
            children_of=children_of,
            parent_candidates=parent_cands,
            parent_q_base=parent_q,
            node_q_cond=self.node_q_cond[:w].copy(),
            node_cal_prob=self.node_cal_prob[:w].copy(),
            node_is_copy=self.node_is_copy[:w].copy(),
            is_stochastic=self.is_stochastic,
        )

    def best_first_prune(self, width: int) -> DraftTree:
        """Prune ``self`` to its highest-reach connected subtree of size ``width``, in DFS preorder."""
        w = max(1, min(int(width), self.width))
        if w == self.width:
            return self
        reach = self.node_reach_probs()
        # Always include root 0; greedily add highest-reach node whose parent is already kept.
        kept: set[int] = {0}
        while len(kept) < w:
            best_u = -1
            best_r = -1.0
            for u in range(1, self.width):
                if u in kept:
                    continue
                if int(self.parents[u]) in kept and float(reach[u]) > best_r:
                    best_r = float(reach[u])
                    best_u = u
            if best_u < 0:
                break
            kept.add(best_u)
        # Keep nodes in existing DFS preorder (preserves sibling ordering and consecutive best path!).
        ordered = [u for u in range(self.width) if u in kept]
        old_to_new = {old: new for new, old in enumerate(ordered)}
        new_tokens = np.array([int(self.tokens[o]) for o in ordered], dtype=np.int32)
        new_parents = np.array(
            [-1 if int(self.parents[o]) < 0 else old_to_new[int(self.parents[o])] for o in ordered],
            dtype=np.int32,
        )
        new_depths = np.array([int(self.depths[o]) for o in ordered], dtype=np.int32)
        new_children = [
            [old_to_new[c] for c in self.children_of[o] if c in old_to_new] for o in ordered
        ]
        new_pcands = {
            old_to_new[u]: arr
            for u, arr in self.parent_candidates.items()
            if u in old_to_new and new_children[old_to_new[u]]
        }
        new_pq = {
            old_to_new[u]: arr
            for u, arr in self.parent_q_base.items()
            if u in old_to_new and new_children[old_to_new[u]]
        }
        return DraftTree(
            tokens=new_tokens,
            parents=new_parents,
            depths=new_depths,
            ancestor_masks=_compute_ancestor_masks(new_parents),
            children_of=new_children,
            parent_candidates=new_pcands,
            parent_q_base=new_pq,
            node_q_cond=np.array([float(self.node_q_cond[o]) for o in ordered], dtype=np.float32),
            node_cal_prob=np.array([float(self.node_cal_prob[o]) for o in ordered], dtype=np.float32),
            node_is_copy=np.array([bool(self.node_is_copy[o]) for o in ordered], dtype=bool),
            is_stochastic=self.is_stochastic,
        )

    def node_reach_probs(self) -> np.ndarray:
        """Exact per-node reach probability ``P_reach(u)`` with sibling exclusivity clamped <= 1."""
        w = self.width
        reach = np.zeros(w, dtype=np.float64)
        reach[0] = 1.0
        child_prob_sum = np.zeros(w, dtype=np.float64)
        for u in range(1, w):
            p = int(self.parents[u])
            if p < 0 or p >= u:
                continue
            avail = max(0.0, 1.0 - child_prob_sum[p])
            step_p = min(avail, max(0.0, float(self.node_cal_prob[u])))
            child_prob_sum[p] += step_p
            reach[u] = reach[p] * step_p
        return reach

    def path_to_root(self, node: int) -> list[int]:
        """Return node indices from root ``0`` down to ``node`` inclusive."""
        path: list[int] = []
        cur = int(node)
        while cur >= 0:
            path.append(cur)
            cur = int(self.parents[cur])
        path.reverse()
        return path

    def conv_ancestor_indices(self, kernel_size: int) -> np.ndarray:
        """Return ``[W, kernel_size]`` lag indices for tree-aware causal short convolutions.

        Entry ``[r, lag]`` is:
          - ``>= 0``: tree row index of the ``lag``-th ancestor of node ``r`` (``lag=0`` is ``r``).
          - ``< 0``: negative offset ``-(lag - depth[r])`` indexing into committed pre-anchor
            conv history (``-1`` = most recent committed row, ``-2`` = second most recent, ...).
        """
        w = self.width
        k = int(kernel_size)
        out = np.empty((w, k), dtype=np.int32)
        for r in range(w):
            cur = r
            past = 0
            for lag in range(k):
                if cur >= 0:
                    out[r, lag] = cur
                    cur = int(self.parents[cur])
                else:
                    past += 1
                    out[r, lag] = -past
        return out

    def verify_attention_mask(
        self,
        ctx_len: int,
        *,
        window: int = 0,
    ) -> np.ndarray:
        """Return boolean ``[W, ctx_len + W]`` visibility mask for target tree verification.

        Committed keys occupy columns ``[0, ctx_len)`` at chronological distances
        ``(ctx_len - c) + depth[r]``. Tree keys occupy columns ``[ctx_len, ctx_len + W)``
        and column ``ctx_len + j`` is visible to row ``r`` iff ``j`` is an ancestor of ``r``
        (including ``j == r``) within ``window``.
        """
        w = self.width
        ctx = int(ctx_len)
        mask = np.zeros((w, ctx + w), dtype=bool)
        if ctx > 0:
            c_idx = np.arange(ctx, dtype=np.int32)[None, :]
            d_ctx = (ctx - c_idx) + self.depths[:, None]
            mask[:, :ctx] = (d_ctx < window) if window > 0 else True
        for r in range(w):
            bits = int(self.ancestor_masks[r])
            for j in range(w):
                if (bits >> j) & 1:
                    dist = int(self.depths[r] - self.depths[j])
                    if window <= 0 or dist < window:
                        mask[r, ctx + j] = True
        return mask


def _compute_ancestor_masks(parents: np.ndarray) -> np.ndarray:
    w = int(parents.shape[0])
    if w > 32:
        raise ValueError(f"Tree width {w} exceeds 32-bit ancestor bitmask capacity")
    masks = np.zeros(w, dtype=np.uint32)
    for i in range(w):
        p = int(parents[i])
        masks[i] = np.uint32(1 << i) | (masks[p] if p >= 0 else np.uint32(0))
    return masks


def _preorder_nodes(
    tokens: list[int],
    parents: list[int],
    depths: list[int],
    q_cond: list[float],
    cal_prob: list[float],
    is_copy: list[bool],
    parent_cands: dict[int, np.ndarray],
    parent_q: dict[int, np.ndarray],
    is_stochastic: bool,
) -> DraftTree:
    """Renumber tree nodes in DFS preorder preserving sibling creation order.

    Ensures the highest-priority path occupies consecutive rows ``0, 1, 2, ...``
    so common-case commits require zero KV-row relocation.
    """
    n = len(tokens)
    raw_children: list[list[int]] = [[] for _ in range(n)]
    for i in range(1, n):
        raw_children[parents[i]].append(i)

    order: list[int] = []
    stack = [0]
    while stack:
        u = stack.pop()
        order.append(u)
        for c in reversed(raw_children[u]):
            stack.append(c)

    old_to_new = {old: new for new, old in enumerate(order)}
    new_tokens = np.array([tokens[o] for o in order], dtype=np.int32)
    new_parents = np.array(
        [-1 if parents[o] < 0 else old_to_new[parents[o]] for o in order], dtype=np.int32
    )
    new_depths = np.array([depths[o] for o in order], dtype=np.int32)
    new_q_cond = np.array([q_cond[o] for o in order], dtype=np.float32)
    new_cal = np.array([cal_prob[o] for o in order], dtype=np.float32)
    new_copy = np.array([is_copy[o] for o in order], dtype=bool)
    new_children: list[list[int]] = [[] for _ in range(n)]
    for old_u in order:
        nu = old_to_new[old_u]
        new_children[nu] = [old_to_new[c] for c in raw_children[old_u]]

    new_pcands = {
        old_to_new[u]: arr for u, arr in parent_cands.items() if u in old_to_new and new_children[old_to_new[u]]
    }
    new_pq = {
        old_to_new[u]: arr for u, arr in parent_q.items() if u in old_to_new and new_children[old_to_new[u]]
    }

    return DraftTree(
        tokens=new_tokens,
        parents=new_parents,
        depths=new_depths,
        ancestor_masks=_compute_ancestor_masks(new_parents),
        children_of=new_children,
        parent_candidates=new_pcands,
        parent_q_base=new_pq,
        node_q_cond=new_q_cond,
        node_cal_prob=new_cal,
        node_is_copy=new_copy,
        is_stochastic=is_stochastic,
    )


# ---------------------------------------------------------------------------
# Best-First Speculative Tree Builder + Copy-Lane Splicing
# ---------------------------------------------------------------------------


def build_draft_tree(
    lattice: CandidateLattice,
    *,
    max_width: int = 16,
    max_children: int = 4,
    temperature: float = 0.0,
    tau: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    deterministic: bool = False,
    preview_temperature: float | None = None,
    calib: TreeCalib | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> DraftTree:
    """Build a preorder best-first speculative tree from ``lattice``.

    In greedy mode (``temperature <= 0`` or ``deterministic=True``), deterministically expands
    highest-probability nodes (using shaped ``preview_temperature``/``temperature`` ``q_base``
    when positive so preview width estimation matches the real sampling distribution without
    consuming RNG!). In sampled mode (``temperature > 0`` and ``not deterministic``), slot
    priority depends strictly on already-realized parent distributions (never peeking at the
    random draw of a newly added child), and each child is drawn **without replacement** from
    its parent's remaining shaped draft distribution ``q_u^{(r)}`` — preserving 100%
    unbiasedness for lossless multi-child rejection sampling.
    """
    cap_w = max(1, min(int(max_width), 32))
    m = lattice.num_positions
    k = lattice.top_k
    max_ch = max(1, min(int(max_children), k))
    temp_pos = float(temperature) > 0.0
    shape_temp = (
        float(preview_temperature)
        if (preview_temperature is not None and float(preview_temperature) > 0.0)
        else (float(temperature) if temp_pos else 0.0)
    )
    stochastic = temp_pos and not bool(deterministic)
    if stochastic and rng is None:
        rng = np.random.default_rng(seed)
    cal = calib if calib is not None else TreeCalib()

    tokens = [int(lattice.anchor_id)]
    parents = [-1]
    depths = [0]
    q_conds = [1.0]
    cal_probs = [1.0]
    is_copy = [False]
    cand_indices = [-1]  # candidate slot index within its depth row
    reach_probs = [1.0]

    parent_cands: dict[int, np.ndarray] = {}
    parent_q: dict[int, np.ndarray] = {}
    used_slots: list[set[int]] = []
    used_tokens: list[set[int]] = []
    rem_mass: list[float] = []

    def _init_parent(node_idx: int, next_depth: int, pred_cand_slot: int) -> None:
        used_slots.append(set())
        used_tokens.append(set())
        if next_depth >= m:
            rem_mass.append(0.0)
            return
        scores = (
            lattice.scores0
            if next_depth == 0
            else lattice.scores_edges[next_depth - 1, pred_cand_slot]
        )
        if shape_temp > 0.0:
            q_base = _shape_proposal_q(
                scores,
                temperature=shape_temp,
                tau=tau,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
            )
        else:
            q_base = _softmax_1d(scores, temperature=1.0, tau=tau)
        cands_row = lattice.candidates[next_depth].astype(np.int32)
        parent_cands[node_idx] = cands_row
        parent_q[node_idx] = q_base
        rem_mass.append(1.0)

    _init_parent(0, 0, -1)

    while len(tokens) < cap_w:
        best_u = -1
        best_priority = -1.0
        for u in range(len(tokens)):
            d_u = depths[u]
            if d_u >= m or u not in parent_q:
                continue
            if len(used_slots[u]) >= max_ch or rem_mass[u] <= 1e-9:
                continue
            q_u = parent_q[u]
            # Deterministic expected marginal priority of the next child slot of u
            # (depends ONLY on u's already-known q_u and already-realized siblings).
            max_rem_q = 0.0
            for b in range(k):
                if b not in used_slots[u]:
                    qv = float(q_u[b])
                    if qv > max_rem_q:
                        max_rem_q = qv
            if max_rem_q <= 0.0:
                continue
            p_est = cal.predict(max_rem_q, d_u + 1)
            prio = reach_probs[u] * p_est
            if prio > best_priority:
                best_priority = prio
                best_u = u

        if best_u < 0 or best_priority <= 0.0:
            break

        q_u = parent_q[best_u]
        cands_u = parent_cands[best_u]
        avail = [
            b
            for b in range(k)
            if b not in used_slots[best_u]
            and int(cands_u[b]) not in used_tokens[best_u]
            and float(q_u[b]) > 0.0
        ]
        if not avail:
            rem_mass[best_u] = 0.0
            continue

        avail_probs = np.array([q_u[b] for b in avail], dtype=np.float64)
        avail_sum = float(avail_probs.sum())
        if avail_sum <= 1e-12:
            rem_mass[best_u] = 0.0
            continue
        cond_probs = avail_probs / avail_sum

        if stochastic:
            pick_offset = int(rng.choice(len(avail), p=cond_probs))
            chosen_slot = avail[pick_offset]
            chosen_cond_q = float(cond_probs[pick_offset])
        else:
            pick_offset = int(np.argmax(avail_probs))
            chosen_slot = avail[pick_offset]
            chosen_cond_q = float(cond_probs[pick_offset])

        base_q = float(q_u[chosen_slot])
        tok = int(cands_u[chosen_slot])
        used_slots[best_u].add(chosen_slot)
        used_tokens[best_u].add(tok)
        rem_mass[best_u] = max(0.0, rem_mass[best_u] - base_q)

        next_depth = depths[best_u] + 1
        p_cal = cal.predict(base_q, next_depth)
        new_idx = len(tokens)
        tokens.append(tok)
        parents.append(best_u)
        depths.append(next_depth)
        q_conds.append(chosen_cond_q)
        cal_probs.append(p_cal)
        is_copy.append(False)
        cand_indices.append(chosen_slot)
        reach_probs.append(reach_probs[best_u] * p_cal)
        _init_parent(new_idx, next_depth, chosen_slot)

    return _preorder_nodes(
        tokens,
        parents,
        depths,
        q_conds,
        cal_probs,
        is_copy,
        parent_cands,
        parent_q,
        stochastic,
    )


def splice_copy_chain(
    tree: DraftTree,
    copy_ids: Sequence[int],
    *,
    max_width: int = 16,
    calib: TreeCalib | None = None,
) -> DraftTree:
    """Splice a deterministic copy-lane continuation ``copy_ids`` into ``tree``.

    Follows any existing matching prefix starting from root ``0`` and appends remaining
    copy tokens as deterministic point-mass nodes (``node_is_copy=True``) up to
    ``max_width``. Never introduces duplicate sibling tokens under the same parent,
    preserving 100% lossless verification.
    """
    copy_seq = [int(t) for t in copy_ids]
    if not copy_seq:
        return tree
    cap_w = max(tree.width, min(int(max_width), 32))
    cal = calib if calib is not None else TreeCalib()

    tokens = tree.tokens.tolist()
    parents = tree.parents.tolist()
    depths = tree.depths.tolist()
    q_conds = tree.node_q_cond.tolist()
    cal_probs = tree.node_cal_prob.tolist()
    is_copy = tree.node_is_copy.tolist()
    # After the first inserted edge the rest is a new linear tail. The source
    # tree and its proposal arrays stay immutable, including on a full match.
    cur = 0
    for tok in copy_seq:
        if cur < tree.width:
            existing = next((c for c in tree.children_of[cur] if tokens[c] == tok), None)
            if existing is not None:
                cal_probs[existing] = max(cal_probs[existing], cal.predict(1.0, depths[existing], is_copy=True))
                cur = existing
                continue
        if len(tokens) >= cap_w:
            break
        d = depths[cur] + 1
        tokens.append(tok)
        parents.append(cur)
        depths.append(d)
        q_conds.append(1.0)
        cal_probs.append(cal.predict(1.0, d, is_copy=True))
        is_copy.append(True)
        cur = len(tokens) - 1

    return _preorder_nodes(
        tokens,
        parents,
        depths,
        q_conds,
        cal_probs,
        is_copy,
        tree.parent_candidates,
        tree.parent_q_base,
        tree.is_stochastic,
    )


# ---------------------------------------------------------------------------
# Context-Aware Adaptive Tree Budget Controller (Zero Regression at 16K-200K!)
# ---------------------------------------------------------------------------


def max_tree_width_for_context(
    context_len: int,
    *,
    max_width: int = 16,
    nax: bool = True,
    copy_active: bool = False,
    long_global_tiled: bool = False,
) -> int:
    """Smooth, monotonic context-aware ceiling on DFlash2 verify tree width ``W``.

    Solves long-context tree over-verification (where verifying a fixed 16-node tree
    at >=16K context crosses a second global KV-cache pass across Inkling's 8 global
    visits and regresses decode throughput).

    - ``0 .. 6K``: up to 16 on NAX (8 non-NAX) — full short-context multi-regime win.
    - ``8K``: shrinks to 12 (8 non-NAX).
    - ``16K``: shrinks to 8 (fits inside 1 single 8-row KV-sharing tile!).
    - ``32K .. 200K+``: with ``long_global_tiled=True`` (Class C tiled matrix-unit
      global tree attention, 1 KV pass for W<=8), stays at ``<= 8`` across the full
      window; without tiled long-global attention, shrinks ``6 -> 5 -> 4 -> 3``.
    - When a high-confidence verbatim copy chain is active, permits up to 8 rows at long
      context (1 single KV-sharing tile) so verbatim recall still accelerates.
    """
    env_cap = configured_tree_width_cap()
    hw_cap = int(max_width) if nax else min(int(max_width), 8)
    if env_cap is not None:
        hw_cap = min(hw_cap, env_cap)
    hw_cap = max(2, min(hw_cap, 32))

    ctx = max(0, int(context_len))
    if ctx < 6_144:
        ctx_cap = hw_cap
    elif ctx < 12_288:
        ctx_cap = min(hw_cap, 12)
    elif ctx < 24_576 or long_global_tiled:
        # 16K+ with tiled long-global attention: stay within 1 single 8-row KV-sharing tile!
        ctx_cap = min(hw_cap, 8)
    elif ctx < 49_152:
        ctx_cap = min(hw_cap, 6)
    elif ctx < 98_304:
        ctx_cap = min(hw_cap, 5)
    elif ctx < 150_000:
        ctx_cap = min(hw_cap, 4)
    else:
        ctx_cap = min(hw_cap, 3)

    if copy_active:
        # Copy chains have high acceptance; staying inside 1 KV tile (<=8) pays off even at 150K.
        ctx_cap = max(ctx_cap, min(hw_cap, 8))
    return max(2, ctx_cap)


DEFAULT_TREE_BUCKETS: tuple[int, ...] = (4, 5, 6, 8, 10, 12, 16, 32)
_COARSE_ANCHOR_BUCKETS: tuple[int, ...] = (4, 8, 12, 16, 32)


class AdaptiveTreeBudget:
    """Principled context-aware throughput maximizer selecting optimal tree width ``W*``.

    Models round time across both short and ultra-long (16K-200K) contexts:
        ``C(W, L) = c_draft(W>1) + c_base(W) + c_kv_tile * ceil(W / G_kv) * (L/1024)
                    + c_kv_row * W * (L/1024)``
    and chooses ``W* = argmax_{1 <= W <= W_cap(L)} E[tokens(T_W)] / C(W, L)`` with a
    2% tie preference for smaller ``W``, bucket-fill upgrade when padding to a wider
    bucket is free, and exponential backoff on high-entropy stalls.
    """

    def __init__(
        self,
        *,
        max_width: int = 16,
        nax: bool = True,
        kv_tile_width: int | None = None,
        draft_cost_ms: float | None = None,
        base_verify_ms: Sequence[float] | None = None,
        kv_tile_ms_per_1k: float = 0.55,
        kv_row_ms_per_1k: float = 0.08,
        tie_margin: float = 0.02,
        long_global_tiled: bool = False,
    ):
        self.max_width = max(2, min(int(max_width), 32))
        self.nax = bool(nax)
        self.long_global_tiled = bool(long_global_tiled)
        try:
            from mtplx.kernels.moe_persistent_m27 import gpu_core_count

            dual_80c = bool(self.nax and gpu_core_count() >= 65)
        except Exception:
            dual_80c = False
        if kv_tile_width is None:
            # 16-row NAX global KV tile width when tiled NAX global attention is active
            # (so W=6..8 and even W=12 stay inside 1 single NAX global KV pass at 16K & 150K!).
            self.kv_tile_width = 16 if (self.nax and self.long_global_tiled) else 8
        else:
            self.kv_tile_width = max(1, int(kv_tile_width))
        if draft_cost_ms is None:
            if dual_80c:
                self.draft_cost_ms = 1.6
            else:
                self.draft_cost_ms = 3.5 if (self.nax and self.long_global_tiled) else 5.5
        else:
            self.draft_cost_ms = float(draft_cost_ms)
        self.kv_tile_ms_per_1k = float(0.28 if (dual_80c and kv_tile_ms_per_1k == 0.55) else kv_tile_ms_per_1k)
        self.kv_row_ms_per_1k = float(0.04 if (dual_80c and kv_row_ms_per_1k == 0.08) else kv_row_ms_per_1k)
        self.tie_margin = float(tie_margin)
        self._buckets: tuple[int, ...] = DEFAULT_TREE_BUCKETS
        self.calibrated_buckets: dict[int, float] = {}
        if base_verify_ms is not None:
            self._base_ms = [float(x) for x in base_verify_ms]
        else:
            ladder = [0.0]
            for w in range(1, 33):
                if dual_80c:
                    cost = 10.5 if w == 1 else (11.5 + 0.72 * (w - 1))
                elif self.nax and self.long_global_tiled:
                    # Flatter PANEL_V2 + attend_nax marginal scaling on NAX Macs.
                    cost = 18.0 if w == 1 else (18.5 + 1.35 * (w - 1))
                elif w == 1:
                    cost = 19.0 if self.nax else 24.0
                elif self.nax:
                    cost = 20.0 + 2.2 * (w - 1)
                else:
                    cost = 25.0 + 3.2 * (w - 1) + (4.0 if w > 8 else 0.0) + (8.0 if w > 16 else 0.0)
                ladder.append(cost)
            self._base_ms = ladder

        self._stall_period = 1
        self._stall_cooldown = 0
        self.choices: list[int] = []

    def calibrate_from_buckets(
        self,
        bucket_ms: dict[int, float],
        *,
        draft_cost_ms: float | None = None,
        w1_ms: float | None = None,
        buckets: Sequence[int] | None = None,
    ) -> None:
        """Calibrate ``_base_ms[1..32]`` directly from real measured native replay bucket times.

        Maps every width ``w in 2..32`` to the measured GPU cost of its padded replay bucket
        (``bucket_ms[_replay_bucket(w)]``), cleanly supporting fine buckets such as
        ``(4, 6, 8, 12)`` or ``(4, 5, 6, 8, 10, 12, 16, 32)`` as well as coarse
        ``(4, 8, 12, 16, 32)`` buckets.
        """
        cleaned: dict[int, float] = {}
        measured_w1: float | None = None
        for k, v in (bucket_ms or {}).items():
            try:
                ki = int(k)
                vf = float(v)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(vf) or vf <= 0.0:
                continue
            if ki == 1:
                measured_w1 = vf
            elif ki >= 2:
                cleaned[ki] = vf
        if not cleaned:
            return

        # Enforce non-decreasing measured costs across ascending buckets despite timing jitter.
        measured: list[tuple[int, float]] = []
        for b in sorted(cleaned):
            val = cleaned[b]
            if measured and val < measured[-1][1]:
                val = measured[-1][1]
            measured.append((b, val))
        measured_map = dict(measured)

        b_min, t_min = measured[0]
        b_max, t_max = measured[-1]
        if len(measured) >= 2:
            b_prev, t_prev = measured[-2]
            extrap_slope = max(0.5, (t_max - t_prev) / max(1, b_max - b_prev))
        else:
            extrap_slope = max(0.5, t_max / max(1, b_max))

        # Estimate w==1 cost (prefer explicit w1_ms / measured bucket 1, else min(t4 * 0.78, 20.0)).
        ref_t4 = measured_map.get(4, t_min)
        if w1_ms is not None and math.isfinite(float(w1_ms)) and float(w1_ms) > 0.0:
            cost_1 = float(w1_ms)
        elif measured_w1 is not None:
            cost_1 = measured_w1
        else:
            cost_1 = min(ref_t4 * 0.78, 20.0)

        base_buckets = _COARSE_ANCHOR_BUCKETS if buckets is None else buckets
        sorted_buckets = tuple(sorted({int(b) for b in base_buckets if int(b) >= 2} | set(measured_map.keys())))
        bucket_cost: dict[int, float] = {}
        for b in sorted_buckets:
            if b in measured_map:
                bucket_cost[b] = measured_map[b]
            elif b < b_min:
                frac = (b - 1) / max(1, b_min - 1)
                bucket_cost[b] = cost_1 + frac * max(0.0, t_min - cost_1)
            elif b > b_max:
                bucket_cost[b] = t_max + extrap_slope * (b - b_max)
            else:
                # Interior unmeasured bucket: linear interpolation between bracketing measured buckets.
                lo_b, lo_t = b_min, t_min
                hi_b, hi_t = b_max, t_max
                for mb, mt in measured:
                    if mb <= b:
                        lo_b, lo_t = mb, mt
                    if mb >= b:
                        hi_b, hi_t = mb, mt
                        break
                frac = (b - lo_b) / max(1, hi_b - lo_b)
                bucket_cost[b] = lo_t + frac * (hi_t - lo_t)

        # If bucket 4 was synthesized via interpolation above and w1_ms was unspecified, honor t4 * 0.78.
        if (
            w1_ms is None
            and measured_w1 is None
            and 4 in bucket_cost
            and 4 not in measured_map
        ):
            cost_1 = min(bucket_cost[4] * 0.78, 20.0)

        ladder = [0.0, cost_1]
        for w in range(2, 33):
            target_b = sorted_buckets[-1]
            for b in sorted_buckets:
                if w <= b:
                    target_b = b
                    break
            ladder.append(bucket_cost[target_b])
        self._base_ms = ladder
        self._buckets = tuple(sorted_buckets)
        self.calibrated_buckets = dict(measured_map)
        if draft_cost_ms is not None and math.isfinite(float(draft_cost_ms)) and float(draft_cost_ms) >= 0.0:
            self.draft_cost_ms = float(draft_cost_ms)

    def _bucket_width(self, width: int) -> int:
        w = max(1, int(width))
        if w == 1:
            return 1
        for b in self._buckets:
            if w <= b:
                return b
        return int(self._buckets[-1])

    def fill_bucket_width(
        self,
        width: int,
        tree: DraftTree,
        context_len: int,
        *,
        remaining: int | None = None,
        copy_active: bool = False,
        replay_buckets: Sequence[int] | None = None,
    ) -> int:
        """Upgrade ``width`` to fill its padded replay bucket when positive marginal nodes exist.

        When ``width`` would be padded to bucket ``B`` with dummy copies of root 0, verifying real
        extra draft branches up to ``min(B, ctx_cap, remaining, tree.width)`` costs the exact same
        milliseconds while increasing expected accepted tokens.
        """
        w = int(width)
        if w <= 1:
            return w
        bucket_b = self._bucket_width(w)
        if replay_buckets:
            rb_sorted = sorted(int(b) for b in replay_buckets if int(b) >= 2)
            if rb_sorted:
                rb = next((b for b in rb_sorted if w <= b), rb_sorted[-1])
                bucket_b = max(bucket_b, rb)
        ctx_cap = max_tree_width_for_context(
            context_len,
            max_width=self.max_width,
            nax=self.nax,
            copy_active=bool(copy_active),
            long_global_tiled=self.long_global_tiled,
        )
        upper = min(bucket_b, ctx_cap, tree.width)
        if remaining is not None:
            upper = min(upper, int(remaining))
        if upper <= w:
            return w
        filled = w
        best_exp = self.expected_tokens(tree, filled)
        for cand_w in range(w + 1, upper + 1):
            exp_c = self.expected_tokens(tree, cand_w)
            if exp_c > best_exp + 1e-9:
                filled = cand_w
                best_exp = exp_c
        return filled

    def row_groups_for_width(self, width: int) -> int:
        """Number of global-KV row-sharing passes (``ceil(bucket(width) / kv_tile_width)``)."""
        bw = self._bucket_width(width)
        return max(1, (bw + self.kv_tile_width - 1) // self.kv_tile_width)

    def is_in_cooldown(self) -> bool:
        """True when exponential stall backoff currently forces a plain W=1 round."""
        return self._stall_cooldown > 0

    def try_bypass_draft(
        self,
        context_len: int,
        *,
        remaining: int | None = None,
        copy_active: bool = False,
        allow_plain_fallback: bool = True,
    ) -> bool:
        """Check before running the drafter whether ``W=1`` is already predetermined.

        When True, consumes one stall-cooldown tick (if applicable), records ``1`` in
        ``self.choices``, and allows the caller to skip ``draft_lattice`` completely.
        """
        if remaining is not None and int(remaining) <= 1:
            self.choices.append(1)
            return True
        has_copy = bool(copy_active)
        if allow_plain_fallback and not has_copy and self._stall_cooldown > 0:
            self._stall_cooldown -= 1
            self.choices.append(1)
            return True
        ctx_cap = max_tree_width_for_context(
            context_len,
            max_width=self.max_width,
            nax=self.nax,
            copy_active=has_copy,
            long_global_tiled=self.long_global_tiled,
        )
        if ctx_cap <= 1:
            self.choices.append(1)
            return True
        return False

    def round_cost_ms(
        self,
        width: int,
        context_len: int,
        *,
        draft_already_ran: bool = False,
    ) -> float:
        """Estimated total round wall time in ms for verify width ``width`` at ``context_len``.

        At ``context_len >= 8192``, global attention scans ``context_len`` keys
        ``n_row_groups = ceil(bucket(width) / kv_tile_width)`` times, scaling the long-context
        KV scan cost accordingly. When ``draft_already_ran=True``, ``draft_cost_ms`` is already
        sunk and included for ``W == 1`` as well so post-draft width selection compares true
        marginal verify cost.
        """
        w = max(1, int(width))
        base = self._base_ms[w] if w < len(self._base_ms) else (
            self._base_ms[-1] + 2.0 * (w - (len(self._base_ms) - 1))
        )
        draft = self.draft_cost_ms if (w > 1 or draft_already_ran) else 0.0
        ctx = max(0, int(context_len))
        ctx_k = ctx / 1024.0
        n_row_groups = self.row_groups_for_width(w)
        if self.long_global_tiled and ctx >= 12_288:
            # Measured M5 Max tiled matrix-unit global tree attention (attend_nax / tiled global):
            # 16-row NAX tile keeps W=6..8..16 inside 1 single global KV pass across 16K..200K.
            bw = self._bucket_width(w) if self.calibrated_buckets else w
            attn_ms = (n_row_groups * 0.085 + bw * 0.004) * ctx_k
        elif ctx >= 8_192:
            short_k = 8.0
            extra_k = ctx_k - short_k
            attn_ms = (
                (n_row_groups * self.kv_tile_ms_per_1k + w * self.kv_row_ms_per_1k) * short_k
                + (n_row_groups * self.kv_tile_ms_per_1k * 1.35 + w * self.kv_row_ms_per_1k) * extra_k
            )
        else:
            attn_ms = (n_row_groups * self.kv_tile_ms_per_1k + w * self.kv_row_ms_per_1k) * ctx_k
        return base + draft + attn_ms

    @staticmethod
    def expected_tokens(tree: DraftTree, width: int | None = None) -> float:
        """Exact expected emitted tokens ``1 + sum_{u in T_W} P_reach(u)`` for best-first size ``width``."""
        w = tree.width if width is None else max(1, min(int(width), tree.width))
        reach = tree.node_reach_probs()
        if w == tree.width:
            return float(1.0 + reach[1:].sum())
        if w <= 1:
            return 1.0
        # Exact best-first connected subtree of size w (matches build_draft_tree(..., max_width=w)!).
        kept: set[int] = {0}
        total = 1.0
        while len(kept) < w:
            best_u = -1
            best_r = -1.0
            for u in range(1, tree.width):
                if u in kept:
                    continue
                if int(tree.parents[u]) in kept and float(reach[u]) > best_r:
                    best_r = float(reach[u])
                    best_u = u
            if best_u < 0 or best_r <= 0.0:
                break
            kept.add(best_u)
            total += best_r
        return float(total)

    def choose_width(
        self,
        tree: DraftTree,
        context_len: int,
        *,
        remaining: int | None = None,
        copy_active: bool | None = None,
        allow_plain_fallback: bool = True,
        draft_already_ran: bool = False,
    ) -> int:
        """Pick throughput-maximizing tree width ``W*`` in ``[1, min(tree.width, ctx_cap)]``."""
        if remaining is not None and int(remaining) <= 1:
            self.choices.append(1)
            return 1

        has_copy = tree.has_copy_nodes if copy_active is None else bool(copy_active)
        if allow_plain_fallback and not has_copy and self._stall_cooldown > 0:
            self._stall_cooldown -= 1
            self.choices.append(1)
            return 1

        ctx_cap = max_tree_width_for_context(
            context_len,
            max_width=self.max_width,
            nax=self.nax,
            copy_active=has_copy,
            long_global_tiled=self.long_global_tiled,
        )
        upper = min(tree.width, ctx_cap)
        if remaining is not None:
            upper = min(upper, int(remaining))
        if upper <= 1:
            self.choices.append(1)
            return 1

        start_w = 1 if allow_plain_fallback else 2
        rates: list[tuple[int, float, float, float]] = []
        for w in range(start_w, upper + 1):
            exp_toks = 1.0 if w == 1 else self.expected_tokens(tree, w)
            cost = self.round_cost_ms(w, context_len, draft_already_ran=draft_already_ran)
            rates.append((w, exp_toks / max(cost, 1e-6), exp_toks, cost))

        # Find true global max throughput, then pick smallest width within tie_margin of max.
        max_rate = max(r for _, r, _, _ in rates)
        threshold = max_rate * (1.0 - self.tie_margin)
        best_w, _best_r, best_exp, best_cost = next(item for item in rates if item[1] >= threshold)

        # Never starve a paid-for bucket via tie_margin: if wider widths inside the SAME
        # replay bucket cost no extra ms and add strictly positive expected tokens, fill them!
        if best_w > 1 and self.calibrated_buckets:
            bucket_b = self._bucket_width(best_w)
            fill_upper = min(bucket_b, upper)
            for cand_w, _cand_r, cand_exp, cand_cost in rates:
                if best_w < cand_w <= fill_upper and cand_cost <= best_cost * 1.005 and cand_exp > best_exp + 1e-9:
                    best_w = cand_w
                    best_exp = cand_exp

        if best_w == 1 and allow_plain_fallback:
            self._stall_cooldown = self._stall_period
            self._stall_period = min(self._stall_period * 2, 16)
        else:
            self._stall_period = 1
            self._stall_cooldown = 0

        self.choices.append(best_w)
        return best_w


# ---------------------------------------------------------------------------
# Target Logit Shaping & 100% Mathematically Lossless Tree Verification
# ---------------------------------------------------------------------------


def shape_target_probs(
    logits_row: np.ndarray,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
) -> np.ndarray:
    """Compute exact FP64 target probability vector matching ``mtplx.sampling``.

    Applies temperature softmax, then ``apply_top_p_top_k`` on full softmax probabilities
    (without renormalizing ``top_k`` before ``top_p``), then ``min_p_filter``.
    """
    row = np.asarray(logits_row, dtype=np.float64).reshape(-1)
    if row.size == 0:
        raise ValueError("Empty target logits row")
    if not np.all(np.isfinite(row)):
        raise ValueError("Target logits contain non-finite values")
    temp = float(temperature)
    if temp <= 0.0:
        out = np.zeros_like(row, dtype=np.float64)
        out[int(np.argmax(row))] = 1.0
        return out

    probs = softmax(row, temperature=temp)
    probs = apply_top_p_top_k(probs, top_p=float(top_p), top_k=int(top_k or 0))
    if float(min_p) > 0.0:
        probs = min_p_filter(probs, float(min_p))
    return probs


@dataclass(frozen=True)
class TreeVerificationResult:
    """Outcome of verifying a draft tree against target logits."""

    accepted_count: int
    path_rows: list[int]
    emitted_tokens: list[int]
    stopped: bool
    kept_rows: int
    node_outcomes: list[tuple[int, int, float, bool, bool]] = field(default_factory=list)
    # Each node_outcome is (node_idx, depth, q_prob, accepted, is_copy) for TreeCalib.


def _apply_stop_and_budget(
    path_rows: list[int],
    emitted: list[int],
    *,
    stop_token_ids: Iterable[int] = (),
    remaining: int | None = None,
) -> tuple[list[int], list[int], bool, int]:
    """Truncate emitted tokens and committed path rows cleanly at stop token or budget."""
    stops = set(int(s) for s in stop_token_ids)
    max_emit = len(emitted) if remaining is None else max(0, min(len(emitted), int(remaining)))
    out_tokens: list[int] = []
    stopped = False
    for tok in emitted[:max_emit]:
        out_tokens.append(int(tok))
        if int(tok) in stops:
            stopped = True
            break
    # Emitted token i (0 <= i < len(out_tokens)) was produced by verifying path_rows[i].
    # If emitted[i] was an accepted draft token, path_rows[i+1] was verified for it, so if we
    # stop/truncate at index i (making len(out_tokens) = L), we keep at most min(len(path_rows), L)
    # rows if the last token was a stop/bonus, or L rows when committing the anchor + L-1 accepted drafts.
    # Specifically:
    #   - Every accepted draft token corresponds to an edge path_rows[k] -> path_rows[k+1].
    #   - When the final emitted token is the bonus/correction token (never verified as a row),
    #     accepted_count = len(out_tokens) - 1, and kept_rows = accepted_count + 1 = len(out_tokens).
    #   - When truncated early on a stop token or budget cap at the j-th accepted draft token
    #     (1-indexed, j = len(out_tokens)), the anchor + j - 1 prior accepted drafts were already
    #     verified (or j rows including the stopping row if caller continues). Keeping
    #     min(len(path_rows), max(1, len(out_tokens))) rows guarantees kept_rows >= 1 and never
    #     commits unemitted future tree nodes.
    kept_rows = min(len(path_rows), max(1, len(out_tokens)))
    return path_rows[:kept_rows], out_tokens, stopped, max(0, kept_rows - 1)


def verify_tree_greedy(
    tree: DraftTree,
    target_logits: np.ndarray | mx.array,
    *,
    stop_token_ids: Iterable[int] = (),
    remaining: int | None = None,
) -> TreeVerificationResult:
    """Exact greedy tree verification: argmax at each visited node + exact stop/budget cutoff."""
    if isinstance(target_logits, mx.array):
        if target_logits.ndim != 2 or int(target_logits.shape[0]) < tree.width:
            raise ValueError(f"Expected target_logits [>={tree.width}, V], got {target_logits.shape}")
        sub = target_logits[: tree.width]
        # Avoid transferring [W, 200K] float64 logits to host on greedy rounds: check finiteness
        # and argmax directly on device (only W int32 IDs + 1 bool synced).
        finite = mx.all(mx.isfinite(sub))
        argm = mx.argmax(sub, axis=-1)
        mx.eval(finite, argm)
        if not bool(finite.item()):
            raise ValueError("Target logits contain non-finite values")
        row_argmax = [int(v) for v in argm.tolist()]
    else:
        logits = np.asarray(target_logits, dtype=np.float64)
        if logits.ndim != 2 or logits.shape[0] < tree.width:
            raise ValueError(f"Expected target_logits [>={tree.width}, V], got {logits.shape}")
        if not np.all(np.isfinite(logits[: tree.width])):
            raise ValueError("Target logits contain non-finite values")
        row_argmax = [int(np.argmax(logits[r])) for r in range(tree.width)]

    cur = 0
    path_rows = [0]
    emitted: list[int] = []
    outcomes: list[tuple[int, int, float, bool, bool]] = []

    while True:
        target_tok = row_argmax[cur]
        emitted.append(target_tok)
        matched_child = None
        for child in tree.children_of[cur]:
            if int(tree.tokens[child]) == target_tok:
                matched_child = child
                outcomes.append(
                    (
                        child,
                        int(tree.depths[child]),
                        float(tree.node_q_cond[child]),
                        True,
                        bool(tree.node_is_copy[child]),
                    )
                )
                break
            else:
                outcomes.append(
                    (
                        child,
                        int(tree.depths[child]),
                        float(tree.node_q_cond[child]),
                        False,
                        bool(tree.node_is_copy[child]),
                    )
                )
        if matched_child is None:
            break
        cur = matched_child
        path_rows.append(cur)

    kept_path, final_tokens, stopped, acc_count = _apply_stop_and_budget(
        path_rows, emitted, stop_token_ids=stop_token_ids, remaining=remaining
    )
    return TreeVerificationResult(
        accepted_count=acc_count,
        path_rows=kept_path,
        emitted_tokens=final_tokens,
        stopped=stopped,
        kept_rows=len(kept_path),
        node_outcomes=outcomes,
    )


def _gpu_metal_available() -> bool:
    return bool(mx.default_device() == mx.gpu and mx.metal.is_available())


_FP32_TOP_P_EPS = 5e-5
_FP32_MIN_P_EPS = 1e-5


def _shape_sparse_topk_row_checked(
    top_ids: np.ndarray,
    top_vals: np.ndarray,
    raw_max: float,
    row_sum_exp: float | None,
    *,
    temperature: float,
    top_p: float,
    min_p: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Exact FP64 shaping on pre-extracted descending top-K ``(ids, logits)`` with boundary audit.

    Preserves exact ``mtplx.sampling.apply_top_p_top_k`` semantics (full-vocab softmax
    probabilities before ``top_p`` cutoff — never renormalizing ``top_k`` before ``top_p``),
    followed by ``min_p`` filtering. Returns ``(ids, probs, ambiguous)`` where ``ambiguous``
    flags rare rows whose FP32 ``row_sum_exp`` or filter threshold lies within FP32 rounding
    epsilon of a support boundary so callers can recompute ONLY that row via FP64
    ``shape_target_probs``.
    """
    ids = np.asarray(top_ids, dtype=np.int64).reshape(-1)
    vals = np.asarray(top_vals, dtype=np.float64).reshape(-1)
    temp = float(temperature)
    scaled = vals / temp
    scaled = scaled - float(raw_max) / temp
    ex = np.exp(scaled)
    ambiguous = False
    top_p_f = float(top_p)
    min_p_f = float(min_p)
    if row_sum_exp is not None and 0.0 < top_p_f < 1.0:
        denom = float(row_sum_exp)
        if not math.isfinite(denom) or denom <= 0.0:
            raise ValueError("Target logits contain non-finite values")
        sum_k = float(ex.sum())
        p_full_k = ex / denom
        cumulative = np.cumsum(p_full_k)
        cumulative_before = np.concatenate(([0.0], cumulative[:-1]))
        if cumulative_before.size > 1:
            shortfall = (sum_k - denom) / max(sum_k, 1e-30) if denom < sum_k else 0.0
            top_p_tol = max(_FP32_TOP_P_EPS, shortfall)
            if bool(np.any(np.abs(cumulative_before[1:] - top_p_f) <= top_p_tol)):
                ambiguous = True
        keep = cumulative_before < top_p_f
        if not np.any(keep):
            keep[0] = True
        ids = ids[keep]
        vals = vals[keep]
        probs = p_full_k[keep]
    else:
        probs = ex
    total = float(probs.sum())
    if not math.isfinite(total) or total <= 0.0:
        ids = ids[:1]
        vals = vals[:1]
        probs = np.array([1.0], dtype=np.float64)
    else:
        probs = probs / total
    if min_p_f > 0.0:
        p_max = float(probs.max())
        if min_p_f >= 1.0:
            if probs.size > 1 and bool(np.any((vals[1:] < vals[0]) & (probs[1:] >= p_max * (1.0 - _FP32_MIN_P_EPS)))):
                ambiguous = True
            m_keep = vals >= vals[0]
        else:
            if probs.size > 1 and bool(np.any(np.abs(probs[1:] - min_p_f * p_max) <= _FP32_MIN_P_EPS * max(p_max, 1e-30))):
                ambiguous = True
            m_keep = probs >= min_p_f * p_max
        if np.any(m_keep):
            ids = ids[m_keep]
            probs = probs[m_keep]
            probs = probs / float(probs.sum())
    return ids, probs, ambiguous


def _shape_sparse_topk_row(
    top_ids: np.ndarray,
    top_vals: np.ndarray,
    raw_max: float,
    row_sum_exp: float | None,
    *,
    temperature: float,
    top_p: float,
    min_p: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact FP64 shaping on pre-extracted descending top-K ``(ids, logits)``."""
    ids, probs, _ = _shape_sparse_topk_row_checked(
        top_ids,
        top_vals,
        raw_max,
        row_sum_exp,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
    )
    return ids, probs


def _extract_topk_device_batch(
    sub_logits: mx.array,
    top_k: int,
    *,
    temperature: float,
    top_p: float,
) -> tuple[mx.array, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None, mx.array | None]:
    """Extract top-K IDs and logits for all ``W`` tree rows in ONE device evaluation.

    Transfers only ``O(W * top_k)`` values (~2.8 KB for ``W=16, top_k=20``) instead of the
    full ``[W, 200K]`` logits matrix (12.8 MB). Uses the compiled Metal ``topk_logits_sharded``
    kernel on GPU for ``top_k <= 32`` (exact lower-ID tie-breaking built in), and pure MLX
    ``argpartition`` + exact boundary tie counter otherwise.
    """
    k = int(top_k)
    need_z = 0.0 < float(top_p) < 1.0
    temp = float(temperature)

    if (
        _gpu_metal_available()
        and 1 <= k <= 32
        and sub_logits.dtype in (mx.bfloat16, mx.float16, mx.float32)
    ):
        from .kernels import topk_logits_sharded

        finite_mx = mx.all(mx.isfinite(sub_logits))
        top_ids_mx, top_vals_mx = topk_logits_sharded(sub_logits, k=k, use_metal=True)
        raw_max_mx = top_vals_mx[:, 0:1]
        if need_z:
            row_sum_exp_mx = mx.sum(
                mx.exp((sub_logits.astype(mx.float32) - raw_max_mx) / temp), axis=-1
            )
            mx.eval(finite_mx, top_ids_mx, top_vals_mx, row_sum_exp_mx)
            row_sum_np = np.asarray(row_sum_exp_mx, dtype=np.float64)
        else:
            mx.eval(finite_mx, top_ids_mx, top_vals_mx)
            row_sum_np = None
        if not bool(finite_mx.item()):
            raise ValueError("Target logits contain non-finite values")
        top_ids_np = np.asarray(top_ids_mx, dtype=np.int64)
        top_vals_np = np.asarray(top_vals_mx, dtype=np.float64)
        raw_max_np = top_vals_np[:, 0]
        return sub_logits, top_ids_np, top_vals_np, raw_max_np, row_sum_np, None, None, None

    sub_f32 = sub_logits.astype(mx.float32)
    finite_mx = mx.all(mx.isfinite(sub_f32))
    part_idx_mx = mx.argpartition(-sub_f32, kth=k - 1, axis=-1)[:, :k]
    part_vals_mx = mx.take_along_axis(sub_f32, part_idx_mx, axis=-1)
    raw_max_mx = mx.max(part_vals_mx, axis=-1, keepdims=True)
    kth_val_mx = mx.min(part_vals_mx, axis=-1, keepdims=True)
    n_ge_kth_mx = mx.sum(sub_f32 >= kth_val_mx, axis=-1)
    if need_z:
        row_sum_exp_mx = mx.sum(mx.exp((sub_f32 - raw_max_mx) / temp), axis=-1)
        mx.eval(
            finite_mx,
            part_idx_mx,
            part_vals_mx,
            raw_max_mx,
            kth_val_mx,
            n_ge_kth_mx,
            row_sum_exp_mx,
        )
        row_sum_np = np.asarray(row_sum_exp_mx, dtype=np.float64)
    else:
        mx.eval(finite_mx, part_idx_mx, part_vals_mx, raw_max_mx, kth_val_mx, n_ge_kth_mx)
        row_sum_np = None
    if not bool(finite_mx.item()):
        raise ValueError("Target logits contain non-finite values")
    return (
        sub_f32,
        np.asarray(part_idx_mx, dtype=np.int64),
        np.asarray(part_vals_mx, dtype=np.float64),
        np.asarray(raw_max_mx, dtype=np.float64).reshape(-1),
        row_sum_np,
        np.asarray(kth_val_mx, dtype=np.float64).reshape(-1),
        np.asarray(n_ge_kth_mx, dtype=np.int64).reshape(-1),
        kth_val_mx,
    )


def _resolve_topk_row(
    row_idx: int,
    top_k: int,
    vocab: int,
    sub_f32: mx.array,
    part_idx_np: np.ndarray,
    part_vals_np: np.ndarray,
    kth_val_np: np.ndarray | None,
    n_ge_kth_np: np.ndarray | None,
    kth_val_mx: mx.array | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact descending ``(ids, vals)`` with ascending token-ID tie-breaking for ``row_idx``."""
    raw_ids = part_idx_np[row_idx]
    raw_vals = part_vals_np[row_idx]
    if n_ge_kth_np is None:
        # Already sorted with lower-ID tie-breaking by topk_logits_sharded.
        return raw_ids, raw_vals
    if int(n_ge_kth_np[row_idx]) == int(top_k):
        order = np.lexsort((raw_ids, -raw_vals))
        return raw_ids[order], raw_vals[order]
    # Exact tie at the K-th logit: keep all strictly-greater entries and pick lowest IDs on device.
    kv = float(kth_val_np[row_idx])
    gt_mask = raw_vals > kv
    gt_ids = raw_ids[gt_mask]
    gt_vals = raw_vals[gt_mask]
    need = int(top_k) - int(gt_ids.size)
    eq_ids_mx = mx.where(
        sub_f32[row_idx] == kth_val_mx[row_idx, 0],
        mx.arange(vocab, dtype=mx.int32),
        mx.array(vocab, dtype=mx.int32),
    )
    tie_pick_mx = mx.argpartition(eq_ids_mx, kth=need - 1)[:need]
    mx.eval(tie_pick_mx)
    tie_ids = np.sort(np.asarray(tie_pick_mx, dtype=np.int64))
    tie_vals = np.full(need, kv, dtype=np.float64)
    comb_ids = np.concatenate([gt_ids, tie_ids])
    comb_vals = np.concatenate([gt_vals, tie_vals])
    order = np.lexsort((comb_ids, -comb_vals))
    return comb_ids[order], comb_vals[order]


def shape_target_probs_sparse_device(
    logits_row: mx.array,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 20,
    min_p: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Device-native sparse top-K target shaper returning ``(token_ids, probs)`` matching ``shape_target_probs``."""
    row_2d = logits_row.reshape(1, -1) if logits_row.ndim == 1 else logits_row[:1]
    vocab = int(row_2d.shape[1])
    k = int(top_k or 0)
    if k <= 0 or k >= vocab:
        dense = shape_target_probs(
            np.asarray(row_2d[0].astype(mx.float32), dtype=np.float64),
            temperature=temperature,
            top_p=top_p,
            top_k=k,
            min_p=min_p,
        )
        nz = np.flatnonzero(dense > 0.0).astype(np.int64)
        return nz, dense[nz]
    sub_f32, pidx, pvals, rmax, rsum, kval_np, nge_np, kval_mx = _extract_topk_device_batch(
        row_2d, k, temperature=temperature, top_p=top_p
    )
    t_ids, t_vals = _resolve_topk_row(0, k, vocab, sub_f32, pidx, pvals, kval_np, nge_np, kval_mx)
    ids_out, probs_out, ambiguous = _shape_sparse_topk_row_checked(
        t_ids,
        t_vals,
        float(rmax[0]),
        None if rsum is None else float(rsum[0]),
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
    )
    if ambiguous:
        dense = shape_target_probs(
            np.asarray(row_2d[0].astype(mx.float32), dtype=np.float64),
            temperature=temperature,
            top_p=top_p,
            top_k=k,
            min_p=min_p,
        )
        nz = np.flatnonzero(dense > 0.0).astype(np.int64)
        return nz, dense[nz]
    return ids_out, probs_out


def _sample_categorical(probs: np.ndarray, rng: np.random.Generator) -> int:
    total = float(probs.sum())
    if total <= 0.0 or not math.isfinite(total):
        raise ValueError("Cannot sample from degenerate probability vector")
    cdf = np.cumsum(probs)
    u = float(rng.random()) * float(cdf[-1])
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, probs.size - 1)


def _device_draw(log_weights: mx.array, rng: np.random.Generator) -> tuple[mx.array, mx.array]:
    """Build the terminal draw lazily so independent rows can be submitted together."""
    draw_seed = int(rng.integers(0, (1 << 31) - 1))
    has_valid = mx.any(mx.isfinite(log_weights))
    safe_log = mx.where(has_valid, log_weights, mx.zeros_like(log_weights))
    return mx.random.categorical(safe_log, key=mx.random.key(draw_seed)), has_valid


def _sample_device_categorical(
    log_weights: mx.array,
    rng: np.random.Generator,
) -> tuple[int, bool]:
    """Draw one categorical token on device via an explicit per-stream seed."""
    tok_mx, has_valid = _device_draw(log_weights, rng)
    mx.eval(has_valid, tok_mx)
    return int(tok_mx.item()), bool(has_valid.item())


def _build_node_support(
    tree: DraftTree,
    cur: int,
    vocab: int,
    extra_ids: Sequence[int] | np.ndarray = (),
) -> tuple[np.ndarray, dict[int, int], bool, np.ndarray, np.ndarray]:
    """Build compact support ``S_u`` (candidate support U children U optional sparse target IDs)."""
    support_list: list[int] = []
    support_index: dict[int, int] = {}
    has_stochastic_q = cur in tree.parent_candidates and cur in tree.parent_q_base
    if has_stochastic_q:
        cands_u = tree.parent_candidates[cur]
        q_base_u = np.asarray(tree.parent_q_base[cur], dtype=np.float64)
        for tok in cands_u:
            t = int(tok)
            if 0 <= t < vocab and t not in support_index:
                support_index[t] = len(support_list)
                support_list.append(t)
    else:
        cands_u = np.empty(0, dtype=np.int32)
        q_base_u = np.empty(0, dtype=np.float64)

    for c in tree.children_of[cur]:
        t = int(tree.tokens[c])
        if 0 <= t < vocab and t not in support_index:
            support_index[t] = len(support_list)
            support_list.append(t)

    for tok in extra_ids:
        t = int(tok)
        if 0 <= t < vocab and t not in support_index:
            support_index[t] = len(support_list)
            support_list.append(t)

    support_arr = np.array(support_list, dtype=np.int32)
    q_base_aligned = np.zeros(len(support_list), dtype=np.float64)
    if has_stochastic_q:
        for tok, qv in zip(cands_u, q_base_u):
            idx = support_index.get(int(tok))
            if idx is not None:
                q_base_aligned[idx] += float(qv)
        qb_sum = float(q_base_aligned.sum())
        if qb_sum > 0.0:
            q_base_aligned /= qb_sum

    return support_arr, support_index, has_stochastic_q, q_base_aligned, cands_u


def _run_node_rejection_loop(
    tree: DraftTree,
    cur: int,
    support_index: dict[int, int],
    has_stochastic_q: bool,
    q_base_aligned: np.ndarray,
    p_rem_in: np.ndarray,
    out_mass: float,
    rng: np.random.Generator,
    outcomes: list[tuple[int, int, float, bool, bool]],
) -> tuple[int | None, np.ndarray, float]:
    """Run exact multi-child without-replacement rejection over ``tree.children_of[cur]``."""
    accepted_child = None
    used_stochastic_slots: set[int] = set()
    n_sup = int(p_rem_in.size)

    for c in tree.children_of[cur]:
        tok = int(tree.tokens[c])
        tok_slot = support_index[tok]
        is_copy_node = bool(tree.node_is_copy[c])

        if is_copy_node or not has_stochastic_q or not tree.is_stochastic:
            q_vec = np.zeros(n_sup, dtype=np.float64)
            q_vec[tok_slot] = 1.0
            q_tok = 1.0
        else:
            q_vec = q_base_aligned.copy()
            for prev_slot in used_stochastic_slots:
                q_vec[prev_slot] = 0.0
            q_sum = float(q_vec.sum())
            if q_sum <= 1e-15:
                q_vec[:] = 0.0
                q_vec[tok_slot] = 1.0
                q_tok = 1.0
            else:
                q_vec /= q_sum
                q_tok = float(q_vec[tok_slot])
            used_stochastic_slots.add(tok_slot)

        p_tok = float(p_rem_in[tok_slot])
        alpha = (
            1.0
            if (q_tok <= 0.0 and p_tok > 0.0)
            else (0.0 if q_tok <= 0.0 else min(1.0, p_tok / q_tok))
        )
        u_draw = float(rng.random())

        if u_draw < alpha:
            accepted_child = c
            outcomes.append((c, int(tree.depths[c]), float(q_tok), True, is_copy_node))
            break

        outcomes.append((c, int(tree.depths[c]), float(q_tok), False, is_copy_node))
        r_in = np.maximum(p_rem_in - q_vec, 0.0)
        z_total = out_mass + float(r_in.sum())
        if z_total > 1e-15:
            p_rem_in = r_in / z_total
            out_mass = out_mass / z_total

    return accepted_child, p_rem_in, out_mass


def _verify_node_sparse_target(
    tree: DraftTree,
    cur: int,
    target_ids: np.ndarray,
    target_probs: np.ndarray,
    vocab: int,
    rng: np.random.Generator,
    outcomes: list[tuple[int, int, float, bool, bool]],
) -> tuple[int | None, int]:
    """Exact verification at node ``cur`` given the complete sparse target support ``(target_ids, target_probs)``.

    Because ``target_ids`` covers 100% of the positive-probability support of ``p_target``,
    ``out_mass == 0.0`` identically and every draft/copy token outside ``target_ids`` has
    ``p_target[tok] == 0.0``. Returns ``(accepted_child_or_None, emitted_token)``.
    """
    children = tree.children_of[cur]
    if not children:
        pick = int(target_ids[_sample_categorical(target_probs, rng)])
        return None, pick

    support_arr, support_index, has_stochastic_q, q_base_aligned, _ = _build_node_support(
        tree, cur, vocab, extra_ids=target_ids
    )
    p_rem_in = np.zeros(support_arr.size, dtype=np.float64)
    for tok, prob in zip(target_ids, target_probs):
        slot = support_index.get(int(tok))
        if slot is not None:
            p_rem_in[slot] += float(prob)

    accepted_child, p_rem_in, _ = _run_node_rejection_loop(
        tree, cur, support_index, has_stochastic_q, q_base_aligned, p_rem_in, 0.0, rng, outcomes
    )
    if accepted_child is not None:
        return accepted_child, int(tree.tokens[accepted_child])

    if float(p_rem_in.sum()) > 1e-15:
        bonus = int(support_arr[_sample_categorical(p_rem_in, rng)])
    else:
        bonus = int(target_ids[_sample_categorical(target_probs, rng)])
    return None, bonus


def _verify_node_dense_np(
    tree: DraftTree,
    cur: int,
    p_full: np.ndarray,
    vocab: int,
    rng: np.random.Generator,
    outcomes: list[tuple[int, int, float, bool, bool]],
) -> tuple[int | None, int]:
    """Exact verification at node ``cur`` against dense FP64 target probabilities ``p_full``."""
    children = tree.children_of[cur]
    if not children:
        return None, _sample_categorical(p_full, rng)

    support_arr, support_index, has_stochastic_q, q_base_aligned, _ = _build_node_support(
        tree, cur, vocab
    )
    p_rem_in = p_full[support_arr].copy()
    out_mass = max(0.0, float(1.0 - p_rem_in.sum()))

    accepted_child, p_rem_in, out_mass = _run_node_rejection_loop(
        tree, cur, support_index, has_stochastic_q, q_base_aligned, p_rem_in, out_mass, rng, outcomes
    )
    if accepted_child is not None:
        return accepted_child, int(tree.tokens[accepted_child])

    in_total = float(p_rem_in.sum())
    total = in_total + out_mass
    if total <= 1e-15:
        bonus = _sample_categorical(p_full, rng)
    else:
        pick_out = float(rng.random()) * total >= in_total
        if pick_out and out_mass > 0.0:
            p_out = p_full.copy()
            p_out[support_arr] = 0.0
            if float(p_out.sum()) > 1e-15:
                bonus = _sample_categorical(p_out, rng)
            else:
                bonus = int(support_arr[_sample_categorical(p_rem_in, rng)])
        else:
            bonus = int(support_arr[_sample_categorical(p_rem_in, rng)])
    return None, bonus


def verify_tree_sampled(
    tree: DraftTree,
    target_logits: np.ndarray | mx.array,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    stop_token_ids: Iterable[int] = (),
    remaining: int | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> TreeVerificationResult:
    """100% mathematically lossless multi-child tree rejection sampling without replacement.

    When ``target_logits`` is an ``mx.array``, runs heavy vocabulary-wide shaping directly
    on device to eliminate full ``[W, V]`` host transfers and CPU NumPy softmax/sorts:
      - For ``0 < top_k <= 256`` (including native ``top_k=20, top_p=0.95``), extracts only
        ``[W, top_k]`` IDs/logits + per-row ``sum_exp`` in ONE device op (~2.8 KB vs 12.8 MB)
        and executes exact FP64 ``top_p``/``min_p`` + sparse rejection over ``<= K + 20`` IDs.
      - For ``top_k == 0`` (pure temperature / ``top_p`` / ``min_p``), computes softmax and
        filtering on device, transfers only the tiny candidate support (or compact nucleus),
        and performs any outside-support residual draw on device via ``mx.random.categorical``.
    """
    if float(temperature) <= 0.0:
        return verify_tree_greedy(
            tree, target_logits, stop_token_ids=stop_token_ids, remaining=remaining
        )
    if rng is None:
        rng = np.random.default_rng(seed)

    is_mx = isinstance(target_logits, mx.array)
    if is_mx:
        if target_logits.ndim != 2 or int(target_logits.shape[0]) < tree.width:
            raise ValueError(f"Expected target_logits [>={tree.width}, V], got {target_logits.shape}")
        vocab = int(target_logits.shape[1])
        logits_mx = target_logits
        logits_np = None
    else:
        logits_np = np.asarray(target_logits, dtype=np.float64)
        if logits_np.ndim != 2 or logits_np.shape[0] < tree.width:
            raise ValueError(f"Expected target_logits [>={tree.width}, V], got {logits_np.shape}")
        vocab = int(logits_np.shape[1])
        logits_mx = None

    top_k_int = int(top_k or 0)
    top_k_eff = top_k_int if (0 < top_k_int < vocab) else 0
    temp_f = float(temperature)
    top_p_f = float(top_p)
    min_p_f = float(min_p)

    cur = 0
    path_rows = [0]
    emitted: list[int] = []
    outcomes: list[tuple[int, int, float, bool, bool]] = []

    if is_mx and 0 < top_k_eff <= 256:
        # Fast Case A: batched device top-K extraction (~2.8 KB transfer total across all W rows).
        (
            sub_f32,
            part_idx_np,
            part_vals_np,
            raw_max_np,
            row_sum_np,
            kth_val_np,
            n_ge_kth_np,
            kth_val_mx,
        ) = _extract_topk_device_batch(
            logits_mx[: tree.width], top_k_eff, temperature=temp_f, top_p=top_p_f
        )
        while True:
            t_ids, t_vals = _resolve_topk_row(
                cur,
                top_k_eff,
                vocab,
                sub_f32,
                part_idx_np,
                part_vals_np,
                kth_val_np,
                n_ge_kth_np,
                kth_val_mx,
            )
            target_ids, target_probs, ambiguous = _shape_sparse_topk_row_checked(
                t_ids,
                t_vals,
                float(raw_max_np[cur]),
                None if row_sum_np is None else float(row_sum_np[cur]),
                temperature=temp_f,
                top_p=top_p_f,
                min_p=min_p_f,
            )
            if ambiguous:
                row_vec = np.asarray(sub_f32[cur].astype(mx.float32), dtype=np.float64)
                p_full = shape_target_probs(
                    row_vec,
                    temperature=temp_f,
                    top_p=top_p_f,
                    top_k=top_k_eff,
                    min_p=min_p_f,
                )
                nz = np.flatnonzero(p_full > 0.0).astype(np.int64)
                target_ids, target_probs = nz, p_full[nz]
            accepted_child, tok_out = _verify_node_sparse_target(
                tree, cur, target_ids, target_probs, vocab, rng, outcomes
            )
            emitted.append(tok_out)
            if accepted_child is None:
                break
            cur = accepted_child
            path_rows.append(cur)

    elif is_mx and top_k_eff == 0:
        # Fast Case B: device-native softmax + min_p / top_p + sparse support gather & device bonus draw.
        sub_f32 = logits_mx[: tree.width].astype(mx.float32)
        finite_mx = mx.all(mx.isfinite(sub_f32))
        raw_max_mx = mx.max(sub_f32, axis=-1, keepdims=True)
        mx.eval(finite_mx, raw_max_mx)
        if not bool(finite_mx.item()):
            raise ValueError("Target logits contain non-finite values")

        while True:
            scaled_r = (sub_f32[cur] - raw_max_mx[cur]) / temp_f
            if 0.0 < top_p_f < 1.0:
                probs_r = mx.softmax(scaled_r, axis=-1)
                order_r = mx.argsort(-probs_r)
                sorted_p = probs_r[order_r]
                cum = mx.cumsum(sorted_p)
                cum_before = mx.concatenate([mx.zeros((1,), dtype=mx.float32), cum[:-1]], axis=0)
                keep_sorted = cum_before < top_p_f
                n_keep_mx = mx.sum(keep_sorted)
                mx.eval(n_keep_mx)
                n_keep = max(1, int(n_keep_mx.item()))
                has_tie_mx = (
                    (sorted_p[n_keep - 1] == sorted_p[n_keep])
                    if n_keep < vocab
                    else mx.array(False)
                )
                near_lo_mx = (
                    (mx.abs(cum_before[n_keep - 1] - top_p_f) <= _FP32_TOP_P_EPS)
                    if n_keep > 1
                    else mx.array(False)
                )
                near_hi_mx = (
                    (mx.abs(cum_before[n_keep] - top_p_f) <= _FP32_TOP_P_EPS)
                    if n_keep < vocab
                    else mx.array(False)
                )
                top_p_ambig_mx = has_tie_mx | near_lo_mx | near_hi_mx
                if n_keep <= 512:
                    top_ids_r = order_r[:n_keep]
                    top_logits_r = sub_f32[cur][top_ids_r]
                    mx.eval(top_p_ambig_mx, top_ids_r, top_logits_r)
                    if not bool(top_p_ambig_mx.item()):
                        t_ids = np.asarray(top_ids_r, dtype=np.int64)
                        t_vals = np.asarray(top_logits_r, dtype=np.float64)
                        v_max = float(t_vals.max())
                        t_scaled = t_vals / temp_f - v_max / temp_f
                        t_ex = np.exp(t_scaled)
                        t_probs = t_ex / float(t_ex.sum())
                        min_p_ambig = False
                        if min_p_f > 0.0:
                            p_max = float(t_probs.max())
                            if min_p_f >= 1.0:
                                if t_probs.size > 1 and bool(
                                    np.any((t_vals < v_max) & (t_probs >= p_max * (1.0 - _FP32_MIN_P_EPS)))
                                ):
                                    min_p_ambig = True
                                m_keep = t_vals >= v_max
                            else:
                                non_max = t_vals < v_max
                                if bool(
                                    np.any(
                                        non_max
                                        & (np.abs(t_probs - min_p_f * p_max) <= _FP32_MIN_P_EPS * max(p_max, 1e-30))
                                    )
                                ):
                                    min_p_ambig = True
                                m_keep = t_probs >= min_p_f * p_max
                            if not min_p_ambig and np.any(m_keep):
                                t_ids = t_ids[m_keep]
                                t_probs = t_probs[m_keep]
                                t_probs = t_probs / float(t_probs.sum())
                        if min_p_ambig:
                            row_vec = np.asarray(sub_f32[cur], dtype=np.float64)
                            p_full = shape_target_probs(
                                row_vec, temperature=temp_f, top_p=top_p_f, top_k=0, min_p=min_p_f
                            )
                            accepted_child, tok_out = _verify_node_dense_np(
                                tree, cur, p_full, vocab, rng, outcomes
                            )
                        else:
                            accepted_child, tok_out = _verify_node_sparse_target(
                                tree, cur, t_ids, t_probs, vocab, rng, outcomes
                            )
                    else:
                        row_vec = np.asarray(sub_f32[cur], dtype=np.float64)
                        p_full = shape_target_probs(
                            row_vec, temperature=temp_f, top_p=top_p_f, top_k=0, min_p=min_p_f
                        )
                        accepted_child, tok_out = _verify_node_dense_np(
                            tree, cur, p_full, vocab, rng, outcomes
                        )
                else:
                    if 0.0 < min_p_f < 1.0:
                        min_p_ambig_mx = mx.any(
                            keep_sorted
                            & (mx.arange(vocab, dtype=mx.int32) > 0)
                            & (mx.abs(sorted_p - min_p_f * sorted_p[0]) <= _FP32_MIN_P_EPS * sorted_p[0])
                        )
                    else:
                        min_p_ambig_mx = mx.array(False)
                    need_fp64_mx = top_p_ambig_mx | min_p_ambig_mx
                    mx.eval(need_fp64_mx)
                    if bool(need_fp64_mx.item()):
                        row_vec = np.asarray(sub_f32[cur], dtype=np.float64)
                        p_full = shape_target_probs(
                            row_vec, temperature=temp_f, top_p=top_p_f, top_k=0, min_p=min_p_f
                        )
                        accepted_child, tok_out = _verify_node_dense_np(
                            tree, cur, p_full, vocab, rng, outcomes
                        )
                    else:
                        if min_p_f >= 1.0:
                            keep_all = keep_sorted & (sub_f32[cur][order_r] >= raw_max_mx[cur])
                        elif min_p_f > 0.0:
                            keep_all = keep_sorted & (sorted_p >= min_p_f * sorted_p[0])
                        else:
                            keep_all = keep_sorted
                        kept_p = mx.where(keep_all, sorted_p, mx.array(0.0, dtype=mx.float32))
                        p_vocab = mx.zeros((vocab,), dtype=mx.float32).at[order_r].add(kept_p)
                        p_vocab = p_vocab / mx.sum(p_vocab)
                        log_vocab = mx.where(
                            p_vocab > 0.0,
                            mx.log(mx.maximum(p_vocab, mx.array(1e-38, dtype=mx.float32))),
                            mx.array(-float("inf"), dtype=mx.float32),
                        )
                        children = tree.children_of[cur]
                        if not children:
                            tok_out, _ = _sample_device_categorical(log_vocab, rng)
                            accepted_child = None
                        else:
                            support_arr, support_index, has_stochastic_q, q_base_aligned, _ = (
                                _build_node_support(tree, cur, vocab)
                            )
                            sup_mx = mx.array(support_arr, dtype=mx.int32)
                            sup_p_mx = p_vocab[sup_mx]
                            mx.eval(sup_p_mx)
                            p_rem_in = np.asarray(sup_p_mx, dtype=np.float64)
                            out_mass = max(0.0, float(1.0 - p_rem_in.sum()))
                            accepted_child, p_rem_in, out_mass = _run_node_rejection_loop(
                                tree,
                                cur,
                                support_index,
                                has_stochastic_q,
                                q_base_aligned,
                                p_rem_in,
                                out_mass,
                                rng,
                                outcomes,
                            )
                            if accepted_child is not None:
                                tok_out = int(tree.tokens[accepted_child])
                            else:
                                in_total = float(p_rem_in.sum())
                                total = in_total + out_mass
                                if total <= 1e-15:
                                    tok_out, _ = _sample_device_categorical(log_vocab, rng)
                                elif float(rng.random()) * total >= in_total and out_mass > 0.0:
                                    in_sup = mx.zeros((vocab,), dtype=mx.int32).at[sup_mx].add(1) > 0
                                    out_log = mx.where(
                                        in_sup,
                                        mx.array(-float("inf"), dtype=mx.float32),
                                        log_vocab,
                                    )
                                    tok_dev, ok_dev = _sample_device_categorical(out_log, rng)
                                    tok_out = (
                                        tok_dev
                                        if ok_dev
                                        else int(support_arr[_sample_categorical(p_rem_in, rng)])
                                    )
                                else:
                                    tok_out = int(support_arr[_sample_categorical(p_rem_in, rng)])
            else:
                # Pure temperature + optional min_p on device (zero full-vocab transfer!).
                ambig_min_p_mx = None
                if min_p_f >= 1.0:
                    # Compare raw logits directly against max_logit so FP32 exp() rounding
                    # (e.g. exp(-2^-26) == 1.0f) never admits strictly sub-maximal tokens.
                    keep_r = sub_f32[cur] >= raw_max_mx[cur]
                    unnorm_r = mx.where(
                        keep_r, mx.array(1.0, dtype=mx.float32), mx.array(0.0, dtype=mx.float32)
                    )
                    log_r = mx.where(
                        keep_r,
                        mx.array(0.0, dtype=mx.float32),
                        mx.array(-float("inf"), dtype=mx.float32),
                    )
                else:
                    unnorm_r = mx.exp(scaled_r)
                    if min_p_f > 0.0:
                        ambig_min_p_mx = mx.any(mx.abs(unnorm_r - min_p_f) <= _FP32_MIN_P_EPS)
                        keep_r = unnorm_r >= min_p_f
                        unnorm_r = mx.where(keep_r, unnorm_r, mx.array(0.0, dtype=mx.float32))
                        log_r = mx.where(keep_r, scaled_r, mx.array(-float("inf"), dtype=mx.float32))
                    else:
                        log_r = scaled_r
                children = tree.children_of[cur]
                if not children:
                    if ambig_min_p_mx is not None:
                        draw_seed = int(rng.integers(0, (1 << 31) - 1))
                        has_valid = mx.any(mx.isfinite(log_r))
                        safe_log = mx.where(has_valid, log_r, mx.zeros_like(log_r))
                        tok_mx = mx.random.categorical(safe_log, key=mx.random.key(draw_seed))
                        mx.eval(ambig_min_p_mx, has_valid, tok_mx)
                        if bool(ambig_min_p_mx.item()):
                            row_vec = np.asarray(sub_f32[cur], dtype=np.float64)
                            p_full = shape_target_probs(
                                row_vec, temperature=temp_f, top_p=top_p_f, top_k=0, min_p=min_p_f
                            )
                            accepted_child, tok_out = _verify_node_dense_np(
                                tree, cur, p_full, vocab, rng, outcomes
                            )
                        else:
                            tok_out = int(tok_mx.item())
                            accepted_child = None
                    else:
                        tok_out, _ = _sample_device_categorical(log_r, rng)
                        accepted_child = None
                else:
                    support_arr, support_index, has_stochastic_q, q_base_aligned, _ = (
                        _build_node_support(tree, cur, vocab)
                    )
                    sup_mx = mx.array(support_arr, dtype=mx.int32)
                    z_r = mx.sum(unnorm_r)
                    sup_unnorm = unnorm_r[sup_mx]
                    if ambig_min_p_mx is not None:
                        mx.eval(z_r, sup_unnorm, ambig_min_p_mx)
                        use_fp64_b3 = bool(ambig_min_p_mx.item())
                    else:
                        mx.eval(z_r, sup_unnorm)
                        use_fp64_b3 = False
                    if use_fp64_b3:
                        row_vec = np.asarray(sub_f32[cur], dtype=np.float64)
                        p_full = shape_target_probs(
                            row_vec, temperature=temp_f, top_p=top_p_f, top_k=0, min_p=min_p_f
                        )
                        accepted_child, tok_out = _verify_node_dense_np(
                            tree, cur, p_full, vocab, rng, outcomes
                        )
                    else:
                        z_val = float(z_r.item())
                        p_rem_in = np.asarray(sup_unnorm, dtype=np.float64) / z_val
                        out_mass = max(0.0, float(1.0 - p_rem_in.sum()))
                        accepted_child, p_rem_in, out_mass = _run_node_rejection_loop(
                            tree,
                            cur,
                            support_index,
                            has_stochastic_q,
                            q_base_aligned,
                            p_rem_in,
                            out_mass,
                            rng,
                            outcomes,
                        )
                        if accepted_child is not None:
                            tok_out = int(tree.tokens[accepted_child])
                        else:
                            in_total = float(p_rem_in.sum())
                            total = in_total + out_mass
                            if total <= 1e-15:
                                tok_out, _ = _sample_device_categorical(log_r, rng)
                            elif float(rng.random()) * total >= in_total and out_mass > 0.0:
                                in_sup = mx.zeros((vocab,), dtype=mx.int32).at[sup_mx].add(1) > 0
                                out_log = mx.where(
                                    in_sup, mx.array(-float("inf"), dtype=mx.float32), log_r
                                )
                                tok_dev, ok_dev = _sample_device_categorical(out_log, rng)
                                tok_out = (
                                    tok_dev
                                    if ok_dev
                                    else int(support_arr[_sample_categorical(p_rem_in, rng)])
                                )
                            else:
                                tok_out = int(support_arr[_sample_categorical(p_rem_in, rng)])

            emitted.append(tok_out)
            if accepted_child is None:
                break
            cur = accepted_child
            path_rows.append(cur)

    else:
        # Exact host FP64 path (NumPy inputs or top_k > 256).
        while True:
            row_vec = (
                np.asarray(logits_mx[cur].astype(mx.float32), dtype=np.float64)
                if is_mx
                else logits_np[cur]
            )
            p_full = shape_target_probs(
                row_vec,
                temperature=temp_f,
                top_p=top_p_f,
                top_k=top_k_int,
                min_p=min_p_f,
            )
            accepted_child, tok_out = _verify_node_dense_np(
                tree, cur, p_full, vocab, rng, outcomes
            )
            emitted.append(tok_out)
            if accepted_child is None:
                break
            cur = accepted_child
            path_rows.append(cur)

    kept_path, final_tokens, stopped, acc_count = _apply_stop_and_budget(
        path_rows, emitted, stop_token_ids=stop_token_ids, remaining=remaining
    )
    return TreeVerificationResult(
        accepted_count=acc_count,
        path_rows=kept_path,
        emitted_tokens=final_tokens,
        stopped=stopped,
        kept_rows=len(kept_path),
        node_outcomes=outcomes,
    )


def verify_tree(
    tree: DraftTree,
    target_logits: np.ndarray | mx.array,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    stop_token_ids: Iterable[int] = (),
    remaining: int | None = None,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
) -> TreeVerificationResult:
    """Unified lossless tree verification entrypoint (greedy or multi-child sampled)."""
    if float(temperature) <= 0.0:
        return verify_tree_greedy(
            tree,
            target_logits,
            stop_token_ids=stop_token_ids,
            remaining=remaining,
        )
    return verify_tree_sampled(
        tree,
        target_logits,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        stop_token_ids=stop_token_ids,
        remaining=remaining,
        rng=rng,
        seed=seed,
    )


def verify_multi_child_batch_np(
    p_target: np.ndarray,
    q_base: np.ndarray,
    num_children: int,
    num_trials: int,
    *,
    copy_token: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Vectorized exact multi-child rejection sampling without replacement over ``num_trials``.

    Implements the EXACT same mathematical algorithm as ``verify_tree_sampled`` for one
    branching parent node across ``num_trials`` independent draws so statistical proofs
    with 100,000+ Monte Carlo trials run in milliseconds on CPU.

    Returns ``(emitted_tokens [num_trials], acceptance_rate)``.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    p = np.asarray(p_target, dtype=np.float64).reshape(-1)
    q0 = np.asarray(q_base, dtype=np.float64).reshape(-1)
    vocab = p.size
    n = int(num_trials)
    c_stoch = int(num_children)

    # Draw c_stoch children without replacement via Gumbel-top-C (exact Plackett-Luce law!).
    # Note: for q0[j] == 0, log(q0[j]) = -inf so zero-prob tokens are never drawn.
    with np.errstate(divide="ignore"):
        log_q0 = np.log(q0)
    u_g = rng.uniform(1e-15, 1.0 - 1e-15, size=(n, vocab))
    gumbels = -np.log(-np.log(u_g))
    keys = log_q0[None, :] + gumbels
    # Top c_stoch indices in exact descending Gumbel-key order.
    if c_stoch > 0:
        part = np.argpartition(-keys, kth=c_stoch - 1, axis=1)[:, :c_stoch]
        part_vals = np.take_along_axis(keys, part, axis=1)
        order = np.argsort(-part_vals, axis=1)
        children = np.take_along_axis(part, order, axis=1)  # [n, c_stoch]
    else:
        children = np.empty((n, 0), dtype=np.int64)

    p_rem = np.broadcast_to(p[None, :], (n, vocab)).copy()
    q_cur_unnorm = np.broadcast_to(q0[None, :], (n, vocab)).copy()
    alive = np.ones(n, dtype=bool)
    out = np.full(n, -1, dtype=np.int64)
    accepted_any = np.zeros(n, dtype=bool)
    row_idx = np.arange(n)

    for i in range(c_stoch):
        if not np.any(alive):
            break
        xi = children[:, i]
        q_sum = q_cur_unnorm.sum(axis=1, keepdims=True)
        valid_q = q_sum[:, 0] > 1e-15
        q_i = np.where(valid_q[:, None], q_cur_unnorm / np.maximum(q_sum, 1e-30), 0.0)
        q_xi = q_i[row_idx, xi]
        p_xi = p_rem[row_idx, xi]

        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = np.where(q_xi > 0.0, np.minimum(1.0, p_xi / q_xi), np.where(p_xi > 0.0, 1.0, 0.0))
        u_acc = rng.random(n)
        acc = alive & valid_q & (u_acc < alpha)
        out[acc] = xi[acc]
        accepted_any |= acc
        alive &= ~acc

        # Update residual p_rem <- max(p_rem - q_i, 0) / Z for remaining alive trials.
        if np.any(alive):
            r = np.maximum(p_rem[alive] - q_i[alive], 0.0)
            z = r.sum(axis=1, keepdims=True)
            good_z = z[:, 0] > 1e-15
            new_p = np.where(good_z[:, None], r / np.maximum(z, 1e-30), p_rem[alive])
            p_rem[alive] = new_p
            # Mask xi out of q_cur_unnorm for next without-replacement sibling.
            q_cur_unnorm[row_idx, xi] = 0.0

    # Optional deterministic copy-lane child (spliced only if not already tried as a sibling).
    if copy_token is not None and np.any(alive):
        ct = int(copy_token)
        already_tried = np.any(children == ct, axis=1) if c_stoch > 0 else np.zeros(n, dtype=bool)
        try_copy = alive & ~already_tried
        if np.any(try_copy):
            alpha_c = np.minimum(1.0, p_rem[:, ct])
            acc_c = try_copy & (rng.random(n) < alpha_c)
            out[acc_c] = ct
            accepted_any |= acc_c
            alive &= ~acc_c
            rej_c = try_copy & ~acc_c
            if np.any(rej_c):
                r = p_rem[rej_c].copy()
                r[:, ct] = 0.0
                z = r.sum(axis=1, keepdims=True)
                good_z = z[:, 0] > 1e-15
                p_rem[rej_c] = np.where(good_z[:, None], r / np.maximum(z, 1e-30), p_rem[rej_c])

    # Remaining alive trials draw their bonus/correction token from p_rem.
    if np.any(alive):
        rem_idx = np.flatnonzero(alive)
        cdf = np.cumsum(p_rem[rem_idx], axis=1)
        u_bon = rng.random(rem_idx.size) * cdf[:, -1]
        # Vectorized searchsorted along each row:
        draws = (cdf < u_bon[:, None]).sum(axis=1)
        draws = np.minimum(draws, vocab - 1)
        out[rem_idx] = draws

    return out, float(accepted_any.mean())


__all__ = [
    "AdaptiveTreeBudget",
    "CandidateLattice",
    "DraftTree",
    "TreeCalib",
    "TreeVerificationResult",
    "build_draft_tree",
    "max_tree_width_for_context",
    "shape_target_probs",
    "shape_target_probs_sparse_device",
    "splice_copy_chain",
    "verify_multi_child_batch_np",
    "verify_tree",
    "verify_tree_greedy",
    "verify_tree_sampled",
]
