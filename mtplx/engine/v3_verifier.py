"""MTPLX v3 Exact Tree & Chain Speculative Verifier (C2 -> C4 ABI).

Enforces unbiased pre-draw proposal selection and implements opt-in S-Mode Extreme relaxed
speculative acceptance with exact per-round KL accounting:

1. **Explicit Path-Row Commit (C4 ``DecisionCommitABI``):** Commits by per-slot
   ordered ``path_row_indices[32]`` (never a bare scalar accepted count),
   explicitly separating ``consumed_input_count``, ``emitted_output_count``,
   ``accepted_draft_count``, ``bonus_token_id``, ``pending_input_token_id``,
   ``rng_draw_advance``, ``rng_position_after``, ``stop_reason``, and atomic
   leaf publication epochs.
2. **Unbiased Proposal Selection Rule:** Proposal strategy
   (``ProposalSource``: ``MTP_CHAIN``, ``MTP_TREE``, ``LOOKUP_COPY``,
   ``BLOCK_DRAFT``) must be selected *before* drawing stochastic proposals
   (``selected_before_draw=True``). Post-hoc selection (e.g. picking the
   "best of two random draws" without exact joint-law importance weighting)
   is forbidden in ``LOSSLESS`` and ``SMODE_STANDARD``.
3. **Full-Support Residual Sampling (Class B):** Uses stateless counter-based
   Philox-4x32-10 Metal GPU sampling keyed strictly by ``(seed, position, draw)``
   and samples rejected residuals from ``norm(max(0, p_target - p_draft))``
   over the *entire* target vocabulary support (never truncated to draft top-k).
4. **Opt-In S-Mode Extreme Relaxed Acceptance (Founder Approved T4):** Strictly
   OFF in ``ComputeMode.LOSSLESS`` and ``ComputeMode.SMODE_STANDARD`` (hard
   assertion). In ``ComputeMode.SMODE_EXTREME``, supports KL-bounded ratio
   (``p_target / p_draft >= tau``) and log-margin (``log(p_target) >= max - delta``)
   relaxed acceptance with an exact analytic per-round KL divergence receipt.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import mlx.core as mx
import numpy as np

from ..fast_sampling import (
    apply_grammar_bitmask_gpu,
    apply_penalties_batched_gpu,
    argmax_deterministic_gpu,
    dense_draft_probs_gpu,
    philox_uniform_f32_gpu,
    philox_uniform_f64_scalar,
    sample_categorical_counter_gpu,
    sample_residual_counter_gpu,
    shape_target_probs_gpu,
)
from ..sampling import SamplerConfig, SparseDistribution, softmax
from .contracts import (
    MAX_PATH_ROWS,
    AtomicPublicationEpochs,
    ComputeMode,
    DecisionCommit,
    DecisionCommitABI,
    ProposalLaw,
    ProposalSource,
    RngCounter,
    RoundSlotInput,
    StopReason,
    parse_compute_mode,
)


class ProposalLawViolationError(ValueError):
    """Raised when a speculative proposal or acceptance rule violates exactness."""


_PROPOSAL_SOURCE_ALIASES: dict[str, ProposalSource] = {
    "none": ProposalSource.NONE,
    "mtp": ProposalSource.MTP_CHAIN,
    "mtp_chain": ProposalSource.MTP_CHAIN,
    "mtp_tree": ProposalSource.MTP_TREE,
    "lookup": ProposalSource.LOOKUP_COPY,
    "lookup_chain": ProposalSource.LOOKUP_COPY,
    "lookup_copy": ProposalSource.LOOKUP_COPY,
    "block_draft": ProposalSource.BLOCK_DRAFT,
    "block": ProposalSource.BLOCK_DRAFT,
    "mixed": ProposalSource.MIXED,
}


def normalize_proposal_source(source: ProposalSource | str | int) -> ProposalSource:
    """Normalize a proposal source enum or string alias into frozen ``ProposalSource``."""
    if isinstance(source, ProposalSource):
        return source
    if isinstance(source, int) and not isinstance(source, bool):
        return ProposalSource(source)
    key = str(source).strip().lower().replace("-", "_")
    if key in _PROPOSAL_SOURCE_ALIASES:
        return _PROPOSAL_SOURCE_ALIASES[key]
    raise ValueError(f"unknown proposal source: {source!r}")


@dataclass(frozen=True)
class ProposalStrategyPlan:
    """Pre-draw proposal strategy selection (enforces unbiased speculative law)."""

    source: ProposalSource
    selected_before_draw: bool = True
    point_mass_copy: bool = False
    max_width: int = MAX_PATH_ROWS
    reason: str = ""

    def __post_init__(self) -> None:
        src = normalize_proposal_source(self.source)
        object.__setattr__(self, "source", src)
        if src == ProposalSource.LOOKUP_COPY and not self.point_mass_copy:
            object.__setattr__(self, "point_mass_copy", True)
        if not 1 <= int(self.max_width) <= MAX_PATH_ROWS:
            raise ValueError(f"max_width must be in [1, {MAX_PATH_ROWS}], got {self.max_width}")


def select_proposal_strategy(
    *,
    has_lookup_hit: bool = False,
    has_block_drafter: bool = False,
    has_mtp: bool = False,
    tree_enabled: bool = False,
    preferred_source: ProposalSource | str | None = None,
    max_width: int = MAX_PATH_ROWS,
) -> ProposalStrategyPlan:
    """Choose the speculative proposal strategy strictly *before* drawing proposals.

    Deterministic policy selection without inspecting any stochastic draw output,
    satisfying the unbiased conditional-law precondition.
    """
    width = min(max(1, int(max_width)), MAX_PATH_ROWS)
    if preferred_source is not None:
        src = normalize_proposal_source(preferred_source)
        return ProposalStrategyPlan(
            source=src,
            selected_before_draw=True,
            point_mass_copy=(src == ProposalSource.LOOKUP_COPY),
            max_width=width,
            reason="explicit_pre_draw_selection",
        )
    if has_lookup_hit:
        return ProposalStrategyPlan(
            source=ProposalSource.LOOKUP_COPY,
            selected_before_draw=True,
            point_mass_copy=True,
            max_width=width,
            reason="lookup_hit_before_draw",
        )
    if has_block_drafter:
        return ProposalStrategyPlan(
            source=ProposalSource.BLOCK_DRAFT,
            selected_before_draw=True,
            point_mass_copy=False,
            max_width=width,
            reason="block_drafter_before_draw",
        )
    if has_mtp:
        return ProposalStrategyPlan(
            source=ProposalSource.MTP_TREE if tree_enabled else ProposalSource.MTP_CHAIN,
            selected_before_draw=True,
            point_mass_copy=False,
            max_width=width,
            reason="mtp_before_draw",
        )
    return ProposalStrategyPlan(
        source=ProposalSource.NONE,
        selected_before_draw=True,
        point_mass_copy=False,
        max_width=1,
        reason="target_only_ar",
    )


@dataclass(frozen=True)
class RelaxedAcceptancePolicy:
    """Opt-in S-Mode Extreme KL-bounded relaxed speculative acceptance (Founder T4).

    Strictly forbidden in ``ComputeMode.LOSSLESS`` and ``ComputeMode.SMODE_STANDARD``.
    In ``ComputeMode.SMODE_EXTREME``:
      * ``mode == "ratio"``: accept draft token ``x`` if ``p_target(x) / p_draft(x) >= tau``.
      * ``mode == "log_margin"``: accept draft token ``x`` if
        ``log(p_target(x)) >= max_v log(p_target(v)) - delta`` (or raw logit margin in greedy).
      * ``mode == "hybrid"``: accept if either ratio or log-margin threshold holds.
      * Never accepts tokens with ``p_target(x) == 0`` or below ``min_target_prob``
        (grammar masks and hard zero-support cuts remain strictly enforced).
      * Optional ``max_round_kl`` clamps per-round cumulative KL divergence by falling
        back to exact acceptance on any step that would breach the ceiling.
    """

    enabled: bool = False
    mode: str = "ratio"
    tau: float = 0.5
    delta: float = 1.0
    max_round_kl: float | None = None
    min_target_prob: float = 1e-6

    def __post_init__(self) -> None:
        mode_norm = str(self.mode).strip().lower()
        if mode_norm not in ("ratio", "log_margin", "hybrid"):
            raise ValueError(f"unsupported relaxed acceptance mode: {self.mode!r}")
        object.__setattr__(self, "mode", mode_norm)
        if not math.isfinite(self.tau) or not (0.0 < float(self.tau) <= 1.0):
            raise ValueError(f"tau must be in (0, 1], got {self.tau}")
        if not math.isfinite(self.delta) or float(self.delta) < 0.0:
            raise ValueError(f"delta must be finite >= 0, got {self.delta}")
        if not math.isfinite(self.min_target_prob) or float(self.min_target_prob) < 0.0:
            raise ValueError(f"min_target_prob must be finite >= 0, got {self.min_target_prob}")
        if self.max_round_kl is not None and (
            not math.isfinite(self.max_round_kl) or float(self.max_round_kl) < 0.0
        ):
            raise ValueError(f"max_round_kl must be None or finite >= 0, got {self.max_round_kl}")

    @classmethod
    def disabled(cls) -> "RelaxedAcceptancePolicy":
        return cls(enabled=False, mode="ratio", tau=1.0, delta=0.0)

    @classmethod
    def ratio(
        cls,
        tau: float = 0.5,
        *,
        max_round_kl: float | None = None,
        min_target_prob: float = 1e-6,
    ) -> "RelaxedAcceptancePolicy":
        return cls(
            enabled=True,
            mode="ratio",
            tau=float(tau),
            delta=0.0,
            max_round_kl=max_round_kl,
            min_target_prob=float(min_target_prob),
        )

    @classmethod
    def log_margin(
        cls,
        delta: float = 1.0,
        *,
        max_round_kl: float | None = None,
        min_target_prob: float = 1e-6,
    ) -> "RelaxedAcceptancePolicy":
        return cls(
            enabled=True,
            mode="log_margin",
            tau=1.0,
            delta=float(delta),
            max_round_kl=max_round_kl,
            min_target_prob=float(min_target_prob),
        )

    @classmethod
    def hybrid(
        cls,
        tau: float = 0.5,
        delta: float = 1.0,
        *,
        max_round_kl: float | None = None,
        min_target_prob: float = 1e-6,
    ) -> "RelaxedAcceptancePolicy":
        return cls(
            enabled=True,
            mode="hybrid",
            tau=float(tau),
            delta=float(delta),
            max_round_kl=max_round_kl,
            min_target_prob=float(min_target_prob),
        )

    def validate(self, compute_mode: ComputeMode) -> None:
        """Enforce that relaxed acceptance is strictly OFF outside ``SMODE_EXTREME``."""
        mode = parse_compute_mode(compute_mode)
        if self.enabled and mode != ComputeMode.SMODE_EXTREME:
            raise ProposalLawViolationError(
                f"RelaxedAcceptancePolicy is strictly forbidden in compute_mode={mode.wire_name!r}; "
                "relaxed speculative acceptance is only allowed in ComputeMode.SMODE_EXTREME"
            )


@dataclass(frozen=True)
class RelaxedAcceptanceReceipt:
    """Exact per-round quality accounting for speculative acceptance."""

    compute_mode: ComputeMode
    policy_active: bool
    mode: str
    tau: float
    delta: float
    measured_kl_nats: float
    per_step_kl_nats: tuple[float, ...]
    max_step_kl_nats: float
    mean_tv_distance: float
    relaxed_accepts: int
    exact_accepts: int
    kl_budget_clamps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "compute_mode": self.compute_mode.wire_name,
            "policy_active": bool(self.policy_active),
            "mode": str(self.mode),
            "tau": float(self.tau),
            "delta": float(self.delta),
            "measured_kl_nats": float(self.measured_kl_nats),
            "per_step_kl_nats": [float(x) for x in self.per_step_kl_nats],
            "max_step_kl_nats": float(self.max_step_kl_nats),
            "mean_tv_distance": float(self.mean_tv_distance),
            "relaxed_accepts": int(self.relaxed_accepts),
            "exact_accepts": int(self.exact_accepts),
            "kl_budget_clamps": int(self.kl_budget_clamps),
        }


@dataclass(frozen=True)
class SpeculativeTree:
    """Preorder speculative verify tree rooted at row 0 (committed anchor token).

    Invariants:
      * ``1 <= len(tokens) <= MAX_PATH_ROWS (32)``
      * ``parents[0] == -1`` and ``depths[0] == 0``
      * For every ``u > 0``, ``0 <= parents[u] < u`` and ``depths[u] == depths[parents[u]] + 1``
      * ``children_of[u]`` lists the ordered children of node ``u`` for sequential
        without-replacement verification.
      * Each parent ``u`` with stochastic children supplies its exact base draft
        distribution via ``parent_draft_dense[u]`` or ``(parent_draft_ids[u], parent_draft_probs[u])``.
      * Copy / deterministic children have ``node_is_copy[c] == True`` (exact point mass).
    """

    tokens: tuple[int, ...]
    parents: tuple[int, ...]
    depths: tuple[int, ...]
    children_of: tuple[tuple[int, ...], ...]
    proposal_source: ProposalSource = ProposalSource.MTP_CHAIN
    selected_before_draw: bool = True
    node_is_copy: tuple[bool, ...] = ()
    parent_draft_ids: Mapping[int, np.ndarray] = field(default_factory=dict)
    parent_draft_probs: Mapping[int, np.ndarray] = field(default_factory=dict)
    parent_draft_dense: Mapping[int, mx.array | np.ndarray] = field(default_factory=dict)
    proposal_temperature: float = 0.0
    proposal_top_p: float = 1.0
    proposal_top_k: int = 0

    def __post_init__(self) -> None:
        src = normalize_proposal_source(self.proposal_source)
        object.__setattr__(self, "proposal_source", src)
        w = len(self.tokens)
        if not 1 <= w <= MAX_PATH_ROWS:
            raise ValueError(f"SpeculativeTree width must be in [1, {MAX_PATH_ROWS}], got {w}")
        if len(self.parents) != w or len(self.depths) != w or len(self.children_of) != w:
            raise ValueError("tokens, parents, depths, and children_of must have identical length")
        if int(self.parents[0]) != -1 or int(self.depths[0]) != 0:
            raise ValueError("root node 0 must have parent=-1 and depth=0")
        for u in range(1, w):
            p = int(self.parents[u])
            if not (0 <= p < u):
                raise ValueError(f"preorder violation at node {u}: parent={p}")
            if int(self.depths[u]) != int(self.depths[p]) + 1:
                raise ValueError(f"depth violation at node {u}: depth={self.depths[u]} != {self.depths[p] + 1}")
        if not self.node_is_copy:
            default_copy = src == ProposalSource.LOOKUP_COPY
            object.__setattr__(
                self,
                "node_is_copy",
                tuple(False if i == 0 else default_copy for i in range(w)),
            )
        elif len(self.node_is_copy) != w:
            raise ValueError(f"node_is_copy length {len(self.node_is_copy)} != width {w}")

    @property
    def width(self) -> int:
        return len(self.tokens)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0

    @property
    def has_copy_nodes(self) -> bool:
        return any(self.node_is_copy[1:])

    def path_to_root(self, node: int) -> tuple[int, ...]:
        path: list[int] = []
        cur = int(node)
        while cur >= 0:
            path.append(cur)
            cur = int(self.parents[cur])
        path.reverse()
        return tuple(path)

    def ancestor_masks(self) -> np.ndarray:
        masks = np.zeros(self.width, dtype=np.uint32)
        for u in range(self.width):
            p = int(self.parents[u])
            masks[u] = np.uint32(1 << u) if p < 0 else (masks[p] | np.uint32(1 << u))
        return masks

    def verify_attention_mask(self, ctx_len: int, *, window: int = 0) -> np.ndarray:
        """Boolean ``[W, ctx_len + W]`` causal tree visibility mask for target verify."""
        w = self.width
        ctx = int(ctx_len)
        mask = np.zeros((w, ctx + w), dtype=bool)
        if ctx > 0:
            c_idx = np.arange(ctx, dtype=np.int32)[None, :]
            depths_arr = np.asarray(self.depths, dtype=np.int32)[:, None]
            d_ctx = (ctx - c_idx) + depths_arr
            mask[:, :ctx] = (d_ctx < window) if window > 0 else True
        anc = self.ancestor_masks()
        for r in range(w):
            bits = int(anc[r])
            for j in range(w):
                if (bits >> j) & 1:
                    if window <= 0 or (self.depths[r] - self.depths[j]) < window:
                        mask[r, ctx + j] = True
        return mask

    @classmethod
    def from_edges(
        cls,
        tokens: Sequence[int],
        parents: Sequence[int],
        *,
        proposal_source: ProposalSource | str = ProposalSource.MTP_TREE,
        parent_draft_ids: Mapping[int, np.ndarray] | None = None,
        parent_draft_probs: Mapping[int, np.ndarray] | None = None,
        parent_draft_dense: Mapping[int, mx.array | np.ndarray] | None = None,
        node_is_copy: Sequence[bool] | None = None,
        selected_before_draw: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> "SpeculativeTree":
        toks = tuple(int(t) for t in tokens)
        pars = tuple(int(p) for p in parents)
        w = len(toks)
        depths: list[int] = [0] * w
        children: list[list[int]] = [[] for _ in range(w)]
        for u in range(1, w):
            p = pars[u]
            if not (0 <= p < u):
                raise ValueError(f"preorder parent violation at node {u}: parent={p}")
            depths[u] = depths[p] + 1
            children[p].append(u)
        src = normalize_proposal_source(proposal_source)
        copies = (
            tuple(bool(x) for x in node_is_copy)
            if node_is_copy is not None
            else tuple(False if i == 0 else (src == ProposalSource.LOOKUP_COPY) for i in range(w))
        )
        return cls(
            tokens=toks,
            parents=pars,
            depths=tuple(depths),
            children_of=tuple(tuple(c) for c in children),
            proposal_source=src,
            selected_before_draw=bool(selected_before_draw),
            node_is_copy=copies,
            parent_draft_ids=dict(parent_draft_ids or {}),
            parent_draft_probs=dict(parent_draft_probs or {}),
            parent_draft_dense=dict(parent_draft_dense or {}),
            proposal_temperature=float(temperature),
            proposal_top_p=float(top_p),
            proposal_top_k=int(top_k),
        )

    @classmethod
    def from_chain(
        cls,
        anchor_token: int,
        draft_tokens: Sequence[int],
        *,
        proposal_source: ProposalSource | str = ProposalSource.MTP_CHAIN,
        draft_distributions: Sequence[SparseDistribution | np.ndarray | mx.array | None] | None = None,
        is_copy: bool = False,
        selected_before_draw: bool = True,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
    ) -> "SpeculativeTree":
        tokens = [int(anchor_token), *(int(t) for t in draft_tokens)]
        parents = [-1, *range(len(draft_tokens))]
        src = normalize_proposal_source(proposal_source)
        copy_flag = bool(is_copy or src == ProposalSource.LOOKUP_COPY)
        node_is_copy = [False] + [copy_flag] * len(draft_tokens)
        p_ids: dict[int, np.ndarray] = {}
        p_probs: dict[int, np.ndarray] = {}
        p_dense: dict[int, mx.array | np.ndarray] = {}
        if draft_distributions is not None:
            if len(draft_distributions) != len(draft_tokens):
                raise ValueError(
                    f"draft_distributions length {len(draft_distributions)} != {len(draft_tokens)}"
                )
            for idx, dist in enumerate(draft_distributions):
                if dist is None:
                    node_is_copy[idx + 1] = True
                elif isinstance(dist, SparseDistribution):
                    p_ids[idx] = np.asarray(dist.token_ids, dtype=np.int64)
                    p_probs[idx] = np.asarray(dist.probs, dtype=np.float64)
                else:
                    p_dense[idx] = dist
        return cls.from_edges(
            tokens,
            parents,
            proposal_source=src,
            parent_draft_ids=p_ids,
            parent_draft_probs=p_probs,
            parent_draft_dense=p_dense,
            node_is_copy=node_is_copy,
            selected_before_draw=selected_before_draw,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )


@dataclass(frozen=True)
class V3VerifyResult:
    """Complete verification output carrying C4 Python + binary ABI commits & receipts."""

    commit: DecisionCommit
    commit_abi: DecisionCommitABI
    emitted_tokens: tuple[int, ...]
    accepted_tokens: tuple[int, ...]
    accept_probabilities: tuple[float, ...]
    relaxed_receipt: RelaxedAcceptanceReceipt
    fp64_confirmations: int = 0


def _conditional_draft_distribution_np(
    tree: SpeculativeTree,
    parent: int,
    child: int,
    prior_stochastic_tokens: Sequence[int],
    vocab_size: int,
) -> tuple[np.ndarray, int]:
    """Exact conditional draft law ``q_i`` (dense float64 ``[V]``) and support size."""
    tok = int(tree.tokens[child])
    if tree.node_is_copy[child]:
        q = np.zeros(vocab_size, dtype=np.float64)
        q[tok] = 1.0
        return q, 1

    if parent in tree.parent_draft_dense:
        raw = tree.parent_draft_dense[parent]
        if isinstance(raw, mx.array):
            mx.eval(raw)
        q = np.asarray(raw, dtype=np.float64).reshape(-1).copy()
        if q.shape[0] != vocab_size:
            raise ValueError(f"parent {parent} dense draft size {q.shape[0]} != vocab {vocab_size}")
        q = np.where(np.isfinite(q) & (q > 0.0), q, 0.0)
    elif parent in tree.parent_draft_ids and parent in tree.parent_draft_probs:
        ids = np.asarray(tree.parent_draft_ids[parent], dtype=np.int64).reshape(-1)
        probs = np.asarray(tree.parent_draft_probs[parent], dtype=np.float64).reshape(-1)
        q = np.zeros(vocab_size, dtype=np.float64)
        valid = (ids >= 0) & (ids < vocab_size) & np.isfinite(probs) & (probs > 0.0)
        np.add.at(q, ids[valid], probs[valid])
    else:
        raise ProposalLawViolationError(
            f"stochastic child {child} of parent {parent} has no conditional draft distribution q; "
            "mark node_is_copy=True for deterministic/copy proposals or supply parent_draft_ids/probs"
        )

    if prior_stochastic_tokens:
        for prev_tok in prior_stochastic_tokens:
            if 0 <= int(prev_tok) < vocab_size:
                q[int(prev_tok)] = 0.0

    total = float(q.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ProposalLawViolationError(
            f"conditional draft distribution for child {child} of parent {parent} has zero remaining mass"
        )
    q /= total
    return q, int(np.count_nonzero(q > 0.0))


def _compute_relaxed_step_law(
    p_rem: np.ndarray,
    q_cond: np.ndarray,
    policy: RelaxedAcceptancePolicy,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact acceptance vector, relaxed acceptance vector, exact KL, and TV.

    Induced marginal under acceptance vector ``alpha_rel(v)`` and exact full-support
    residual ``r(v) = norm(max(0, p_rem(v) - q_cond(v)))`` is:
        ``p_ind(v) = q_cond(v) * alpha_rel(v) + R_rel * r(v)``
    where ``R_rel = 1 - sum_w q_cond(w) * alpha_rel(w)``.
    Because ``supp(p_ind) <= supp(p_rem)``, ``D_KL(p_ind || p_rem)`` is finite,
    exact, ``0.0`` when exact acceptance is used, and strictly ``> 0.0`` when
    relaxation lifts acceptance on any token with ``p_rem(v) < q_cond(v)``.
    """
    pos_q = q_cond > 0.0
    safe_q = np.where(pos_q, q_cond, 1.0)
    alpha_exact = np.where(pos_q, np.minimum(1.0, p_rem / safe_q), 0.0)

    valid = pos_q & (p_rem > 0.0) & (p_rem >= policy.min_target_prob)
    alpha_rel = alpha_exact.copy()
    if policy.mode in ("ratio", "hybrid"):
        ratio_ok = valid & ((p_rem / safe_q) >= policy.tau)
        alpha_rel = np.where(ratio_ok, 1.0, alpha_rel)
    if policy.mode in ("log_margin", "hybrid"):
        p_max = float(p_rem.max())
        margin_thresh = p_max * math.exp(-policy.delta)
        margin_ok = valid & (p_rem >= margin_thresh)
        alpha_rel = np.where(margin_ok, 1.0, alpha_rel)

    diff = np.maximum(p_rem - q_cond, 0.0)
    z = float(diff.sum())
    r_dist = (diff / z) if (math.isfinite(z) and z > 0.0) else p_rem

    accept_mass = float(np.sum(q_cond * alpha_rel))
    reject_mass = max(0.0, 1.0 - accept_mass)
    p_ind = q_cond * alpha_rel + reject_mass * r_dist
    ind_sum = float(p_ind.sum())
    if ind_sum > 0.0:
        p_ind = p_ind / ind_sum

    nz = p_ind > 0.0
    kl_val = float(np.sum(p_ind[nz] * np.log(p_ind[nz] / p_rem[nz])))
    kl_val = max(0.0, kl_val) if math.isfinite(kl_val) else 0.0
    tv_val = 0.5 * float(np.sum(np.abs(p_ind - p_rem)))
    return alpha_exact, alpha_rel, kl_val, tv_val


def _expand_per_row_history(
    tree: SpeculativeTree,
    seen_token_ids: Sequence[int] | None,
    completion_token_counts: Mapping[int, int] | None,
) -> tuple[list[list[int]] | None, list[dict[int, int]] | None]:
    """Expand prompt/completion history along each tree node's exact ancestor path."""
    per_row_seen: list[list[int]] | None = None
    if seen_token_ids is not None:
        base_seen = [int(t) for t in seen_token_ids]
        per_row_seen = []
        for u in range(tree.width):
            path = tree.path_to_root(u)
            extra = [int(tree.tokens[node]) for node in path[1:]]
            per_row_seen.append(base_seen + extra)

    per_row_counts: list[dict[int, int]] | None = None
    if completion_token_counts is not None:
        base_counts = {int(k): int(v) for k, v in completion_token_counts.items()}
        per_row_counts = []
        for u in range(tree.width):
            row_map = dict(base_counts)
            for node in tree.path_to_root(u)[1:]:
                tok = int(tree.tokens[node])
                row_map[tok] = row_map.get(tok, 0) + 1
            per_row_counts.append(row_map)

    return per_row_seen, per_row_counts


class V3SpeculativeVerifier:
    """Exact Metal-GPU tree & chain verifier populating C4 ``DecisionCommitABI``."""

    def __init__(
        self,
        *,
        compute_mode: ComputeMode | str = ComputeMode.LOSSLESS,
        relaxed_policy: RelaxedAcceptancePolicy | None = None,
        fp64_boundary_eps: float = 1e-5,
    ) -> None:
        self.compute_mode = parse_compute_mode(compute_mode)
        self.relaxed_policy = (
            RelaxedAcceptancePolicy.disabled() if relaxed_policy is None else relaxed_policy
        )
        self.relaxed_policy.validate(self.compute_mode)
        self.fp64_boundary_eps = float(fp64_boundary_eps)

    def _build_commit(
        self,
        *,
        slot_input: RoundSlotInput,
        tree: SpeculativeTree,
        path_row_indices: tuple[int, ...],
        proposal_support_size: int,
        target_support_size: int,
        sampler_config: SamplerConfig,
        emitted_tokens: tuple[int, ...],
        accepted_tokens: tuple[int, ...],
        bonus_token_id: int | None,
        pending_input_token_id: int | None,
        rng_draw_advance: int,
        stop_reason: StopReason,
        commit_epoch: int,
        fp64_confirmed: bool,
        undo_required: bool,
    ) -> tuple[DecisionCommit, DecisionCommitABI]:
        consumed = len(path_row_indices)
        epoch = int(commit_epoch)
        epochs = AtomicPublicationEpochs(
            kv=epoch,
            gdn=epoch,
            qsa_tail_mirror=epoch,
            mtp=epoch,
            undo_snapshot=epoch,
        )
        proposal_law = ProposalLaw(
            source=tree.proposal_source,
            proposal_support_size=int(proposal_support_size),
            target_support_size=int(target_support_size),
            temperature=float(
                np.float32(
                    tree.proposal_temperature
                    if tree.proposal_temperature > 0.0
                    else sampler_config.temperature
                )
            ),
            top_p=float(
                np.float32(
                    tree.proposal_top_p if tree.proposal_top_p < 1.0 else sampler_config.top_p
                )
            ),
            top_k=int(tree.proposal_top_k if tree.proposal_top_k > 0 else sampler_config.top_k),
            selected_before_draw=bool(tree.selected_before_draw),
            full_target_residual=True,
            point_mass_copy=bool(tree.has_copy_nodes),
            fp64_confirmed=bool(fp64_confirmed),
        )
        commit = DecisionCommit(
            slot_id=int(slot_input.slot_id),
            generation=int(slot_input.generation),
            path_row_indices=path_row_indices,
            proposal_law=proposal_law,
            consumed_input_count=consumed,
            emitted_output_count=len(emitted_tokens),
            accepted_draft_count=len(accepted_tokens),
            bonus_token_id=bonus_token_id,
            pending_input_token_id=pending_input_token_id,
            rng_draw_advance=int(rng_draw_advance),
            rng_position_after=int(slot_input.rng.position) + len(emitted_tokens),
            stop_reason=stop_reason,
            epochs=epochs,
            committed_offset_after=int(slot_input.committed_base_offset) + consumed,
            undo_required=bool(undo_required),
        )
        return commit, commit.to_abi()

    def verify_tree(
        self,
        tree: SpeculativeTree,
        target_logits: mx.array,
        slot_input: RoundSlotInput,
        sampler_config: SamplerConfig,
        *,
        grammar_bitmask: mx.array | None = None,
        seen_token_ids: Sequence[int] | None = None,
        completion_token_counts: Mapping[int, int] | None = None,
        penalty_overlay: Mapping[int, float] | None = None,
        stop_token_ids: frozenset[int] = frozenset(),
        commit_epoch: int = 0,
        omit_bonus: bool = False,
        cancelled: bool = False,
        _precomputed_probs: mx.array | None = None,
        _precomputed_supports: mx.array | None = None,
        _precomputed_argmax: mx.array | None = None,
        _precomputed_masked_logits: mx.array | None = None,
    ) -> V3VerifyResult:
        """Verify one speculative tree against target logits on Metal GPU.

        Returns ``V3VerifyResult`` containing both ``DecisionCommit`` and the exact
        192-byte ``DecisionCommitABI`` C4 struct plus the exact KL receipt.
        """
        # Hard enforcement of pre-draw proposal law and S-Mode Extreme policy gates.
        self.relaxed_policy.validate(self.compute_mode)
        if not tree.selected_before_draw and self.compute_mode != ComputeMode.SMODE_EXTREME:
            raise ProposalLawViolationError(
                "Proposal law violation: proposal strategy must be selected before drawing "
                "stochastic proposals in LOSSLESS and SMODE_STANDARD"
            )

        relaxed_active = bool(
            self.relaxed_policy.enabled and self.compute_mode == ComputeMode.SMODE_EXTREME
        )
        w = tree.width
        vocab = int(target_logits.shape[-1])
        logits_2d = target_logits.reshape(-1, vocab)[:w]
        if int(logits_2d.shape[0]) < w:
            raise ValueError(f"target_logits has {logits_2d.shape[0]} rows; tree width is {w}")

        # Early cancellation or exhausted token budget.
        max_out = int(slot_input.max_output_tokens)
        remaining_budget = (
            max(0, max_out - int(slot_input.emitted_tokens)) if max_out > 0 else None
        )
        if cancelled or remaining_budget == 0:
            stop = StopReason.CANCELLED if cancelled else StopReason.MAX_TOKENS
            receipt = RelaxedAcceptanceReceipt(
                compute_mode=self.compute_mode,
                policy_active=relaxed_active,
                mode=self.relaxed_policy.mode if relaxed_active else "disabled",
                tau=float(self.relaxed_policy.tau),
                delta=float(self.relaxed_policy.delta),
                measured_kl_nats=0.0,
                per_step_kl_nats=(),
                max_step_kl_nats=0.0,
                mean_tv_distance=0.0,
                relaxed_accepts=0,
                exact_accepts=0,
                kl_budget_clamps=0,
            )
            commit, commit_abi = self._build_commit(
                slot_input=slot_input,
                tree=tree,
                path_row_indices=(),
                proposal_support_size=0,
                target_support_size=0,
                sampler_config=sampler_config,
                emitted_tokens=(),
                accepted_tokens=(),
                bonus_token_id=None,
                pending_input_token_id=None,
                rng_draw_advance=0,
                stop_reason=stop,
                commit_epoch=commit_epoch,
                fp64_confirmed=False,
                undo_required=bool(cancelled),
            )
            return V3VerifyResult(
                commit=commit,
                commit_abi=commit_abi,
                emitted_tokens=(),
                accepted_tokens=(),
                accept_probabilities=(),
                relaxed_receipt=receipt,
                fp64_confirmations=0,
            )

        greedy = float(sampler_config.temperature) <= 0.0
        per_row_seen, per_row_counts = _expand_per_row_history(
            tree, seen_token_ids, completion_token_counts
        )
        bm_rows = None
        if grammar_bitmask is not None:
            bm_rows = grammar_bitmask.reshape(-1, grammar_bitmask.shape[-1])
            if int(bm_rows.shape[0]) > w:
                bm_rows = bm_rows[:w]

        if greedy:
            if _precomputed_masked_logits is not None and _precomputed_argmax is not None:
                masked_logits = _precomputed_masked_logits
                argmax_gpu = _precomputed_argmax
            else:
                masked_logits = apply_penalties_batched_gpu(
                    logits_2d,
                    sampler_config,
                    seen_token_ids=per_row_seen,
                    completion_token_counts=per_row_counts,
                    penalty_overlays=penalty_overlay,
                )
                if bm_rows is not None:
                    masked_logits = apply_grammar_bitmask_gpu(masked_logits, bm_rows)
                argmax_gpu = argmax_deterministic_gpu(masked_logits, check_finite=True)
            mx.eval(argmax_gpu)
            argmax_np = np.asarray(argmax_gpu, dtype=np.int32)
            masked_np = None
            if relaxed_active:
                mx.eval(masked_logits)
                masked_np = np.asarray(masked_logits, dtype=np.float64)
            p_target_gpu = None
            p_target_np = None
            target_supports_np = np.ones((w,), dtype=np.uint32)
        else:
            if _precomputed_probs is not None and _precomputed_supports is not None:
                p_target_gpu = _precomputed_probs
                supports_gpu = _precomputed_supports
            else:
                p_target_gpu, supports_gpu = shape_target_probs_gpu(
                    logits_2d,
                    sampler_config,
                    grammar_bitmask=bm_rows,
                    seen_token_ids=per_row_seen,
                    completion_token_counts=per_row_counts,
                    penalty_overlays=penalty_overlay,
                    check_finite=True,
                )
            mx.eval(p_target_gpu, supports_gpu)
            p_target_np = np.asarray(p_target_gpu, dtype=np.float64)
            target_supports_np = np.asarray(supports_gpu, dtype=np.uint32)
            argmax_np = None
            masked_np = None

        seed = int(slot_input.rng.seed)
        base_pos = int(slot_input.rng.position)
        base_draw = int(slot_input.rng.draw)

        cur = 0
        path_rows: list[int] = [0]
        accepted_tokens: list[int] = []
        emitted_tokens: list[int] = []
        accept_probs: list[float] = []
        step_kls: list[float] = []
        step_tvs: list[float] = []
        relaxed_accepts = 0
        exact_accepts = 0
        kl_budget_clamps = 0
        cumulative_kl = 0.0
        total_rng_draws = 0
        fp64_confirmations = 0
        max_proposal_support = 0
        max_target_support = int(target_supports_np[0])
        stop_reason = StopReason.NONE
        bonus_token_id: int | None = None
        pending_input_token_id: int | None = None
        stopped_on_draft = False

        while True:
            depth = int(tree.depths[cur])
            tok_pos = base_pos + depth
            draw_cursor = base_draw if depth == 0 else 0
            children = tree.children_of[cur]
            max_target_support = max(max_target_support, int(target_supports_np[cur]))

            if greedy:
                assert argmax_np is not None
                best_tok = int(argmax_np[cur])
                accepted_child: int | None = None
                # First prefer an exact greedy match (0 KL) among all children.
                for child in children:
                    max_proposal_support = max(max_proposal_support, 1)
                    if int(tree.tokens[child]) == best_tok:
                        accepted_child = child
                        accept_probs.append(1.0)
                        exact_accepts += 1
                        step_kls.append(0.0)
                        step_tvs.append(0.0)
                        break
                # Only if no child matches argmax, consider S-Mode Extreme log-margin relaxation.
                if (
                    accepted_child is None
                    and relaxed_active
                    and self.relaxed_policy.mode in ("log_margin", "hybrid")
                    and masked_np is not None
                ):
                    row_l = masked_np[cur]
                    l_max = float(row_l[best_tok])
                    best_rel_child: int | None = None
                    best_rel_logit = -float("inf")
                    for child in children:
                        x_i = int(tree.tokens[child])
                        l_x = float(row_l[x_i])
                        if (
                            math.isfinite(l_x)
                            and l_x >= l_max - self.relaxed_policy.delta
                            and l_x > best_rel_logit
                        ):
                            best_rel_logit = l_x
                            best_rel_child = child
                    if best_rel_child is not None:
                        x_i = int(tree.tokens[best_rel_child])
                        gap = max(0.0, l_max - best_rel_logit)
                        if (
                            self.relaxed_policy.max_round_kl is not None
                            and cumulative_kl + gap > self.relaxed_policy.max_round_kl
                        ):
                            kl_budget_clamps += 1
                        else:
                            accepted_child = best_rel_child
                            accept_probs.append(1.0)
                            relaxed_accepts += 1
                            cumulative_kl += gap
                            step_kls.append(gap)
                            p_ref = softmax(row_l, temperature=1.0)
                            step_tvs.append(float(max(0.0, 1.0 - p_ref[x_i])))
                if accepted_child is not None:
                    tok_acc = int(tree.tokens[accepted_child])
                    accepted_tokens.append(tok_acc)
                    emitted_tokens.append(tok_acc)
                    path_rows.append(accepted_child)
                    if tok_acc in stop_token_ids:
                        stop_reason = StopReason.EOS
                        stopped_on_draft = True
                        break
                    if remaining_budget is not None and len(emitted_tokens) >= remaining_budget:
                        stop_reason = StopReason.MAX_TOKENS
                        stopped_on_draft = True
                        break
                    cur = accepted_child
                    continue
                # No child matched greedy target -> emit target argmax as bonus/correction.
                if omit_bonus and accepted_tokens:
                    pending_input_token_id = accepted_tokens[-1]
                    path_rows = path_rows[:-1]
                    bonus_token_id = None
                    break
                bonus_token_id = best_tok
                emitted_tokens.append(best_tok)
                if best_tok in stop_token_ids:
                    stop_reason = StopReason.EOS
                    pending_input_token_id = None
                elif remaining_budget is not None and len(emitted_tokens) >= remaining_budget:
                    stop_reason = StopReason.MAX_TOKENS
                    pending_input_token_id = None
                else:
                    pending_input_token_id = best_tok
                break

            # --- Sampled verification (Class B exact, or S-Mode Extreme relaxed) ---
            assert p_target_gpu is not None and p_target_np is not None
            p_rem_gpu = p_target_gpu[cur : cur + 1]
            p_rem_np = p_target_np[cur].copy()
            # Ensure float64 sum is cleanly 1.0 for exact boundary/KL arithmetic
            p_rem_sum = float(p_rem_np.sum())
            if p_rem_sum > 0.0:
                p_rem_np /= p_rem_sum

            accepted_child = None
            prior_stochastic: list[int] = []
            last_q_gpu: mx.array | None = None
            single_child_rejected = False

            if children:
                # Batch generate all acceptance coins for this node's children on Metal GPU.
                child_count = len(children)
                u_coins_gpu = philox_uniform_f32_gpu(
                    mx.full((child_count,), seed, dtype=mx.uint64),
                    mx.full((child_count,), tok_pos, dtype=mx.uint64),
                    mx.arange(draw_cursor, draw_cursor + child_count, dtype=mx.uint32),
                )
                mx.eval(u_coins_gpu)
                u_coins_np = np.asarray(u_coins_gpu, dtype=np.float32)

                for c_idx, child in enumerate(children):
                    x_i = int(tree.tokens[child])
                    q_np, q_sup = _conditional_draft_distribution_np(
                        tree, cur, child, prior_stochastic, vocab
                    )
                    max_proposal_support = max(max_proposal_support, q_sup)
                    q_x = float(q_np[x_i])
                    p_x = float(p_rem_np[x_i])

                    if q_x <= 0.0:
                        alpha_exact_x = 1.0 if p_x > 0.0 else 0.0
                    else:
                        alpha_exact_x = min(1.0, p_x / q_x)

                    alpha_used = alpha_exact_x
                    step_kl = 0.0
                    step_tv = 0.0
                    used_relaxation = False

                    if relaxed_active:
                        _ae_vec, ar_vec, cand_kl, cand_tv = _compute_relaxed_step_law(
                            p_rem_np, q_np, self.relaxed_policy
                        )
                        if (
                            self.relaxed_policy.max_round_kl is not None
                            and cumulative_kl + cand_kl > self.relaxed_policy.max_round_kl
                        ):
                            kl_budget_clamps += 1
                            alpha_used = alpha_exact_x
                            step_kl = 0.0
                            step_tv = 0.0
                        else:
                            alpha_used = float(ar_vec[x_i])
                            step_kl = cand_kl
                            step_tv = cand_tv
                            used_relaxation = alpha_used > alpha_exact_x

                    u_val = float(u_coins_np[c_idx])
                    total_rng_draws += 1
                    # Boundary FP64 confirmation prevents FP32 rounding flips near u == alpha.
                    if abs(u_val - alpha_used) <= self.fp64_boundary_eps:
                        u_val = philox_uniform_f64_scalar(seed, tok_pos, draw_cursor + c_idx)
                        fp64_confirmations += 1

                    accept_probs.append(float(alpha_used))
                    cumulative_kl += step_kl
                    step_kls.append(step_kl)
                    step_tvs.append(step_tv)

                    if u_val < alpha_used:
                        accepted_child = child
                        if used_relaxation and u_val >= alpha_exact_x:
                            relaxed_accepts += 1
                        else:
                            exact_accepts += 1
                        break

                    # Rejected child: update p_rem over the FULL target vocabulary support!
                    q_gpu = mx.array(q_np.astype(np.float32))[None, :]
                    if len(children) == 1:
                        last_q_gpu = q_gpu
                        single_child_rejected = True
                    else:
                        diff_gpu = mx.maximum(p_rem_gpu - q_gpu, mx.array(0.0, dtype=mx.float32))
                        z_gpu = mx.sum(diff_gpu, axis=-1, keepdims=True)
                        p_rem_gpu = mx.where(
                            z_gpu > 0.0,
                            diff_gpu / mx.maximum(z_gpu, mx.array(1e-30, dtype=mx.float32)),
                            p_rem_gpu,
                        )
                    diff_np = np.maximum(p_rem_np - q_np, 0.0)
                    z_np = float(diff_np.sum())
                    if math.isfinite(z_np) and z_np > 0.0:
                        p_rem_np = diff_np / z_np
                    if not tree.node_is_copy[child]:
                        prior_stochastic.append(x_i)

            if accepted_child is not None:
                tok_acc = int(tree.tokens[accepted_child])
                accepted_tokens.append(tok_acc)
                emitted_tokens.append(tok_acc)
                path_rows.append(accepted_child)
                if tok_acc in stop_token_ids:
                    stop_reason = StopReason.EOS
                    stopped_on_draft = True
                    break
                if remaining_budget is not None and len(emitted_tokens) >= remaining_budget:
                    stop_reason = StopReason.MAX_TOKENS
                    stopped_on_draft = True
                    break
                cur = accepted_child
                continue

            # All children rejected (or leaf node): emit exact full-support residual / bonus token on GPU.
            if omit_bonus and accepted_tokens:
                pending_input_token_id = accepted_tokens[-1]
                path_rows = path_rows[:-1]
                bonus_token_id = None
                break

            res_draw_idx = draw_cursor + len(children)
            if single_child_rejected and last_q_gpu is not None:
                tok_mx = sample_residual_counter_gpu(
                    p_rem_gpu,
                    last_q_gpu,
                    seed,
                    tok_pos,
                    res_draw_idx,
                )
            else:
                tok_mx = sample_categorical_counter_gpu(
                    p_rem_gpu,
                    seed,
                    tok_pos,
                    res_draw_idx,
                )
            mx.eval(tok_mx)
            total_rng_draws += 1
            tok_out = int(np.asarray(tok_mx).reshape(-1)[0])
            bonus_token_id = tok_out
            emitted_tokens.append(tok_out)
            if tok_out in stop_token_ids:
                stop_reason = StopReason.EOS
                pending_input_token_id = None
            elif remaining_budget is not None and len(emitted_tokens) >= remaining_budget:
                stop_reason = StopReason.MAX_TOKENS
                pending_input_token_id = None
            else:
                pending_input_token_id = tok_out
            break

        receipt = RelaxedAcceptanceReceipt(
            compute_mode=self.compute_mode,
            policy_active=relaxed_active,
            mode=self.relaxed_policy.mode if relaxed_active else "disabled",
            tau=float(self.relaxed_policy.tau),
            delta=float(self.relaxed_policy.delta),
            measured_kl_nats=float(cumulative_kl),
            per_step_kl_nats=tuple(float(k) for k in step_kls),
            max_step_kl_nats=float(max(step_kls)) if step_kls else 0.0,
            mean_tv_distance=float(np.mean(step_tvs)) if step_tvs else 0.0,
            relaxed_accepts=int(relaxed_accepts),
            exact_accepts=int(exact_accepts),
            kl_budget_clamps=int(kl_budget_clamps),
        )
        commit, commit_abi = self._build_commit(
            slot_input=slot_input,
            tree=tree,
            path_row_indices=tuple(int(r) for r in path_rows),
            proposal_support_size=max_proposal_support,
            target_support_size=max_target_support,
            sampler_config=sampler_config,
            emitted_tokens=tuple(emitted_tokens),
            accepted_tokens=tuple(accepted_tokens),
            bonus_token_id=bonus_token_id,
            pending_input_token_id=pending_input_token_id,
            rng_draw_advance=total_rng_draws,
            stop_reason=stop_reason,
            commit_epoch=commit_epoch,
            fp64_confirmed=(fp64_confirmations > 0),
            undo_required=bool(stopped_on_draft and stop_reason != StopReason.NONE),
        )
        return V3VerifyResult(
            commit=commit,
            commit_abi=commit_abi,
            emitted_tokens=tuple(emitted_tokens),
            accepted_tokens=tuple(accepted_tokens),
            accept_probabilities=tuple(accept_probs),
            relaxed_receipt=receipt,
            fp64_confirmations=fp64_confirmations,
        )

    def verify_batch(
        self,
        trees: Sequence[SpeculativeTree],
        target_logits: mx.array | Sequence[mx.array],
        slot_inputs: Sequence[RoundSlotInput],
        sampler_configs: SamplerConfig | Sequence[SamplerConfig],
        *,
        grammar_bitmasks: Sequence[mx.array | None] | mx.array | None = None,
        seen_token_ids: Sequence[Sequence[int] | None] | None = None,
        completion_token_counts: Sequence[Mapping[int, int] | None] | None = None,
        penalty_overlays: Sequence[Mapping[int, float] | None] | None = None,
        stop_token_ids: frozenset[int] | Sequence[frozenset[int]] = frozenset(),
        commit_epoch: int = 0,
        omit_bonus: bool = False,
    ) -> list[V3VerifyResult]:
        """Verify a batch of ``B`` slots sharing one Metal GPU target-shaping pass.

        Because every Metal kernel is strictly row-local and Philox RNG is keyed
        strictly by ``(slot.rng.seed, slot.rng.position + depth, draw)``, each
        slot's ``V3VerifyResult`` is 100% bit-identical across batch sizes
        ``B=1..16`` and round padding widths ``W=1..32``.
        """
        batch_size = len(trees)
        if len(slot_inputs) != batch_size:
            raise ValueError(f"slot_inputs length {len(slot_inputs)} != batch size {batch_size}")
        if batch_size == 0:
            return []

        if isinstance(sampler_configs, SamplerConfig):
            cfg_list = [sampler_configs] * batch_size
            uniform_cfg = True
        else:
            cfg_list = list(sampler_configs)
            uniform_cfg = len({cfg for cfg in cfg_list}) == 1
        if len(cfg_list) != batch_size:
            raise ValueError(f"sampler_configs length {len(cfg_list)} != batch size {batch_size}")

        if isinstance(target_logits, mx.array):
            if target_logits.ndim == 2 and batch_size == 1:
                logits_list = [target_logits[: trees[0].width]]
            elif target_logits.ndim == 3:
                if int(target_logits.shape[0]) != batch_size:
                    raise ValueError(
                        f"target_logits batch {target_logits.shape[0]} != {batch_size}"
                    )
                logits_list = [target_logits[b, : trees[b].width] for b in range(batch_size)]
            else:
                raise ValueError(f"unexpected target_logits shape {target_logits.shape}")
        else:
            logits_list = [arr.reshape(-1, arr.shape[-1])[: trees[b].width] for b, arr in enumerate(target_logits)]

        if grammar_bitmasks is None:
            bm_list: list[mx.array | None] = [None] * batch_size
        elif isinstance(grammar_bitmasks, mx.array):
            if grammar_bitmasks.ndim == 2 and batch_size == 1:
                bm_list = [grammar_bitmasks[: trees[0].width]]
            elif grammar_bitmasks.ndim == 3:
                bm_list = [grammar_bitmasks[b, : trees[b].width] for b in range(batch_size)]
            else:
                raise ValueError(f"unexpected grammar_bitmasks shape {grammar_bitmasks.shape}")
        else:
            bm_list = list(grammar_bitmasks)

        seen_list = [None] * batch_size if seen_token_ids is None else list(seen_token_ids)
        counts_list = (
            [None] * batch_size
            if completion_token_counts is None
            else list(completion_token_counts)
        )
        overlay_list = [None] * batch_size if penalty_overlays is None else list(penalty_overlays)
        if isinstance(stop_token_ids, frozenset):
            stop_list = [stop_token_ids] * batch_size
        else:
            stop_list = list(stop_token_ids)

        # Fast batched GPU shaping when all slots share one SamplerConfig and compatible grammar masks.
        can_batch_gpu = (
            uniform_cfg
            and all(bm is None for bm in bm_list)
            and all(s is None for s in seen_list)
            and all(c is None for c in counts_list)
            and all(o is None for o in overlay_list)
        )
        pre_probs: list[mx.array | None] = [None] * batch_size
        pre_sups: list[mx.array | None] = [None] * batch_size
        pre_argmax: list[mx.array | None] = [None] * batch_size
        pre_masked: list[mx.array | None] = [None] * batch_size

        if can_batch_gpu:
            cfg0 = cfg_list[0]
            flat_logits = mx.concatenate(logits_list, axis=0)
            offsets: list[tuple[int, int]] = []
            cursor = 0
            for t in trees:
                offsets.append((cursor, cursor + t.width))
                cursor += t.width
            if float(cfg0.temperature) <= 0.0:
                flat_masked = apply_penalties_batched_gpu(flat_logits, cfg0)
                flat_arg = argmax_deterministic_gpu(flat_masked, check_finite=True)
                mx.eval(flat_arg)
                for b, (lo, hi) in enumerate(offsets):
                    pre_masked[b] = flat_masked[lo:hi]
                    pre_argmax[b] = flat_arg[lo:hi]
            else:
                flat_probs, flat_sups = shape_target_probs_gpu(
                    flat_logits, cfg0, check_finite=True
                )
                mx.eval(flat_probs, flat_sups)
                for b, (lo, hi) in enumerate(offsets):
                    pre_probs[b] = flat_probs[lo:hi]
                    pre_sups[b] = flat_sups[lo:hi]

        results: list[V3VerifyResult] = []
        for b in range(batch_size):
            results.append(
                self.verify_tree(
                    trees[b],
                    logits_list[b],
                    slot_inputs[b],
                    cfg_list[b],
                    grammar_bitmask=bm_list[b],
                    seen_token_ids=seen_list[b],
                    completion_token_counts=counts_list[b],
                    penalty_overlay=overlay_list[b],
                    stop_token_ids=stop_list[b],
                    commit_epoch=commit_epoch,
                    omit_bonus=omit_bonus,
                    _precomputed_probs=pre_probs[b],
                    _precomputed_supports=pre_sups[b],
                    _precomputed_argmax=pre_argmax[b],
                    _precomputed_masked_logits=pre_masked[b],
                )
            )
        return results


def commit_state_by_path(
    state_rows: mx.array,
    commit: DecisionCommit | DecisionCommitABI,
) -> mx.array:
    """Gather exact committed rows ``path_row_indices[0..path_len]`` from verify state.

    Works identically on both Python ``DecisionCommit`` and binary ``DecisionCommitABI``
    (never slices ``[:keep]`` using a bare scalar count, preventing sibling-row
    corruption).
    """
    if isinstance(commit, DecisionCommitABI):
        path_len = min(int(commit.path_len), MAX_PATH_ROWS)
        indices = [int(commit.path_row_indices[i]) for i in range(path_len)]
    else:
        indices = [int(r) for r in commit.path_row_indices]
    if not indices:
        return state_rows[:0]
    idx_mx = mx.array(indices, dtype=mx.int32)
    return mx.take(state_rows, idx_mx, axis=0)


__all__ = [
    "ProposalLawViolationError",
    "ProposalStrategyPlan",
    "RelaxedAcceptancePolicy",
    "RelaxedAcceptanceReceipt",
    "SpeculativeTree",
    "V3SpeculativeVerifier",
    "V3VerifyResult",
    "commit_state_by_path",
    "normalize_proposal_source",
    "select_proposal_strategy",
]
