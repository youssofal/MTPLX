# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static-shape multi-branch tree verify state helpers (Stage 6 research).

Clean-room, fixed-budget (``B in {8, 12, 16}``) building blocks designed so a
single-command-buffer replay site can verify arbitrary branching draft trees
without recompiling per tree topology:

1. ``TreeVerifyLayout``: pads ``DraftTree`` (from ``build_topk_branch_tree``)
   to fixed static shape ``[B]`` with ``parent_idx``, ``depth``, ``pos_offset``,
   ancestor ``attn_mask: [B, B] bool``, breadth-first ``topo_order: [B] int32``,
   and CSR ``wave_offsets`` for sibling-parallel depth waves.
2. Exact GDN delta-state and causal (optionally dilated) depthwise conv1d
   ancestor-state gather / wave-step and zero-recompute accepted-path commit
   helpers (pure NumPy + MLX references and compact offline-validated Metal
   kernel source ``TREE_VERIFY_METAL_SOURCE``), covering both GDN
   (``dilation=1``) and PLE (``dilation=ngram_size``) layers, plus QSA KV slot
   compaction.
3. Class B exact multi-branch tree rejection sampling verification helper
   (``verify_tree_path_exact_np``) plus exact analytical expected
   ``tokens/round`` and Monte Carlo TVD / chi-square diagnostics.
4. Top-likelihood tree node n-gram row ID planner (``plan_tree_ngram_prefetch``)
   matching Qwen4's exact 64-bit SplitMix64 XOR rolling hash with ``eos_id``
   segment resets and full deduplication across shared ancestor paths and
   convergent branches.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from .tree import (
    MAX_TREE_DEPTH,
    DraftTree,
    _extract_parent_draft_law,
    _sample_categorical_np,
    _shape_distribution_np,
    retained_path_mask_u32,
)
from ..sampling import NonFiniteLogitsError

SUPPORTED_TREE_BUDGETS: tuple[int, ...] = (8, 12, 16)
STATIC_WAVE_OFFSET_LEN: int = MAX_TREE_DEPTH + 2

_MASK64: int = (1 << 64) - 1
_SPLITMIX_GAMMA: int = 0x9E3779B97F4A7C15
_SPLITMIX_M1: int = 0xBF58476D1CE4E5B9
_SPLITMIX_M2: int = 0x94D049BB133111EB
_PRIME_1: int = 10007


def _import_mlx() -> Any:
    import mlx.core as mx

    return mx


def select_static_budget(node_count: int, budget: int | None = None) -> int:
    """Choose or validate a fixed static tree budget in ``{8, 12, 16}``."""

    n = int(node_count)
    if n < 1:
        raise ValueError(f"tree node_count must be >= 1, got {n}")
    if budget is not None:
        b = int(budget)
        if b not in SUPPORTED_TREE_BUDGETS:
            raise ValueError(
                f"static tree budget must be in {SUPPORTED_TREE_BUDGETS}, got {b}"
            )
        if n > b:
            raise ValueError(
                f"tree has {n} active nodes, exceeding static budget {b}"
            )
        return b
    for b in SUPPORTED_TREE_BUDGETS:
        if n <= b:
            return b
    raise ValueError(
        f"tree has {n} active nodes, exceeding max static budget {SUPPORTED_TREE_BUDGETS[-1]}"
    )


def _freeze_array(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr)
    out.flags.writeable = False
    return out


@dataclass(frozen=True)
class TreeVerifyLayout:
    """Padded static-shape ``[B]`` verification layout for a packed ``DraftTree``.

    All arrays carry fixed leading dimension ``B in {8, 12, 16}`` so a single
    compiled/recorded replay program serves arbitrary tree topologies:

    - Root sits at index ``0`` with ``parent_idx[0] == -1``, ``depth[0] == 0``,
      ``pos_offset[0] == 0``.
    - Active nodes ``0 .. active_nodes - 1`` preserve original ``DraftTree``
      indices in topological order (``0 <= parent_idx[j] < j``).
    - Padded slots ``active_nodes .. B - 1`` have ``valid_mask[j] == False``,
      ``parent_idx[j] == -1``, ``depth[j] == -1``, ``pos_offset[j] == 0``, and
      self-only attention ``attn_mask[j, j] == True`` (so active nodes never
      attend to padded slots and padded SDPA rows never softmax all ``-inf``
      into ``NaN``).
    - ``topo_order`` is a complete permutation of ``0 .. B - 1`` ordering
      active nodes in breadth-first depth waves ``(depth[j], j)``, followed by
      padded slot indices ``active_nodes .. B - 1``.
    - ``wave_offsets`` (length ``max_depth + 2``) and ``static_wave_offsets``
      (fixed length ``MAX_TREE_DEPTH + 2 = 10``) give CSR slices into
      ``topo_order`` for depth waves ``d = 0 .. max_depth``. Every node in wave
      ``d`` reads only ``S_0`` (when ``d == 0``) or states written in wave
      ``d - 1``, so all siblings at depth ``d`` step in parallel.
    """

    budget: int
    active_nodes: int
    max_depth: int
    token_ids: np.ndarray
    parent_idx: np.ndarray
    depth: np.ndarray
    pos_offset: np.ndarray
    attn_mask: np.ndarray
    topo_order: np.ndarray
    valid_mask: np.ndarray
    wave_offsets: np.ndarray
    static_wave_offsets: np.ndarray
    children_of: tuple[tuple[int, ...], ...]
    node_is_lookup: np.ndarray
    node_is_deterministic: np.ndarray

    def __post_init__(self) -> None:
        b = int(self.budget)
        n = int(self.active_nodes)
        md = int(self.max_depth)
        if b not in SUPPORTED_TREE_BUDGETS:
            raise ValueError(
                f"TreeVerifyLayout.budget must be in {SUPPORTED_TREE_BUDGETS}, got {b}"
            )
        if not (1 <= n <= b):
            raise ValueError(
                f"TreeVerifyLayout.active_nodes must be in [1, {b}], got {n}"
            )
        if not (0 <= md <= MAX_TREE_DEPTH):
            raise ValueError(
                f"TreeVerifyLayout.max_depth must be in [0, {MAX_TREE_DEPTH}], got {md}"
            )

        object.__setattr__(self, "token_ids", _freeze_array(np.asarray(self.token_ids, dtype=np.int32)))
        object.__setattr__(self, "parent_idx", _freeze_array(np.asarray(self.parent_idx, dtype=np.int32)))
        object.__setattr__(self, "depth", _freeze_array(np.asarray(self.depth, dtype=np.int32)))
        object.__setattr__(self, "pos_offset", _freeze_array(np.asarray(self.pos_offset, dtype=np.int32)))
        object.__setattr__(self, "attn_mask", _freeze_array(np.asarray(self.attn_mask, dtype=np.bool_)))
        object.__setattr__(self, "topo_order", _freeze_array(np.asarray(self.topo_order, dtype=np.int32)))
        object.__setattr__(self, "valid_mask", _freeze_array(np.asarray(self.valid_mask, dtype=np.bool_)))
        object.__setattr__(self, "wave_offsets", _freeze_array(np.asarray(self.wave_offsets, dtype=np.int32)))
        object.__setattr__(
            self,
            "static_wave_offsets",
            _freeze_array(np.asarray(self.static_wave_offsets, dtype=np.int32)),
        )
        object.__setattr__(
            self,
            "node_is_lookup",
            _freeze_array(np.asarray(self.node_is_lookup, dtype=np.bool_)),
        )
        object.__setattr__(
            self,
            "node_is_deterministic",
            _freeze_array(np.asarray(self.node_is_deterministic, dtype=np.bool_)),
        )

        for name, expected_shape in (
            ("token_ids", (b,)),
            ("parent_idx", (b,)),
            ("depth", (b,)),
            ("pos_offset", (b,)),
            ("attn_mask", (b, b)),
            ("topo_order", (b,)),
            ("valid_mask", (b,)),
            ("wave_offsets", (md + 2,)),
            ("static_wave_offsets", (STATIC_WAVE_OFFSET_LEN,)),
            ("node_is_lookup", (b,)),
            ("node_is_deterministic", (b,)),
        ):
            actual = getattr(self, name).shape
            if actual != expected_shape:
                raise ValueError(
                    f"TreeVerifyLayout.{name} shape {actual} != expected {expected_shape}"
                )

        if int(self.parent_idx[0]) != -1 or int(self.depth[0]) != 0 or int(self.pos_offset[0]) != 0:
            raise ValueError("root node 0 must have parent_idx=-1, depth=0, pos_offset=0")
        for j in range(1, n):
            p = int(self.parent_idx[j])
            if not (0 <= p < j):
                raise ValueError(
                    f"node {j} parent_idx={p} violates topological order 0 <= parent < j"
                )
            exp_d = int(self.depth[p]) + 1
            if int(self.depth[j]) != exp_d or int(self.pos_offset[j]) != exp_d:
                raise ValueError(
                    f"node {j} depth/pos_offset ({int(self.depth[j])}/{int(self.pos_offset[j])}) "
                    f"!= parent depth + 1 ({exp_d})"
                )
        if len(self.children_of) != n:
            raise ValueError(
                f"children_of length {len(self.children_of)} != active_nodes {n}"
            )
        if not np.array_equal(np.sort(self.topo_order), np.arange(b, dtype=np.int32)):
            raise ValueError("topo_order must be a permutation of 0..budget-1")
        if int(self.wave_offsets[0]) != 0 or int(self.wave_offsets[-1]) != n:
            raise ValueError("wave_offsets must span [0, active_nodes]")

    @classmethod
    def from_draft_tree(
        cls,
        tree: DraftTree,
        *,
        budget: int | None = None,
        pad_token_id: int = 0,
    ) -> "TreeVerifyLayout":
        """Convert a ``DraftTree`` (e.g. from ``build_topk_branch_tree``) to static shape ``[B]``."""

        n = tree.size
        b = select_static_budget(n, budget)
        max_d = max(int(d) for d in tree.depth)

        token_ids = np.full((b,), int(pad_token_id), dtype=np.int32)
        parent_idx = np.full((b,), -1, dtype=np.int32)
        depth = np.full((b,), -1, dtype=np.int32)
        pos_offset = np.zeros((b,), dtype=np.int32)
        valid_mask = np.zeros((b,), dtype=np.bool_)
        node_is_lookup = np.zeros((b,), dtype=np.bool_)
        node_is_deterministic = np.ones((b,), dtype=np.bool_)

        token_ids[:n] = np.asarray(tree.token_ids, dtype=np.int32)
        parent_idx[:n] = np.asarray(tree.parent_idx, dtype=np.int32)
        depth[:n] = np.asarray(tree.depth, dtype=np.int32)
        pos_offset[:n] = np.asarray(tree.position_offsets, dtype=np.int32)
        valid_mask[:n] = True
        node_is_lookup[:n] = np.asarray(tree.node_is_lookup, dtype=np.bool_)
        node_is_deterministic[:n] = np.asarray(tree.node_is_deterministic, dtype=np.bool_)

        attn_mask = np.zeros((b, b), dtype=np.bool_)
        attn_mask[0, 0] = True
        for j in range(1, n):
            p = int(parent_idx[j])
            attn_mask[j] = attn_mask[p]
            attn_mask[j, j] = True
        for j in range(n, b):
            # Self-only mask on padded query rows avoids all-(-inf) softmax NaN.
            attn_mask[j, j] = True

        buckets: list[list[int]] = [[] for _ in range(max_d + 1)]
        for j in range(n):
            buckets[int(depth[j])].append(j)

        topo_list: list[int] = []
        wave_offs = [0]
        for d in range(max_d + 1):
            topo_list.extend(buckets[d])
            wave_offs.append(len(topo_list))
        topo_list.extend(range(n, b))

        wave_offsets = np.asarray(wave_offs, dtype=np.int32)
        static_wave_offsets = np.full((STATIC_WAVE_OFFSET_LEN,), n, dtype=np.int32)
        static_wave_offsets[: len(wave_offs)] = wave_offsets

        return cls(
            budget=b,
            active_nodes=n,
            max_depth=max_d,
            token_ids=token_ids,
            parent_idx=parent_idx,
            depth=depth,
            pos_offset=pos_offset,
            attn_mask=attn_mask,
            topo_order=np.asarray(topo_list, dtype=np.int32),
            valid_mask=valid_mask,
            wave_offsets=wave_offsets,
            static_wave_offsets=static_wave_offsets,
            children_of=tree.children_of,
            node_is_lookup=node_is_lookup,
            node_is_deterministic=node_is_deterministic,
        )

    @classmethod
    def from_parents(
        cls,
        token_ids: Sequence[int],
        parent_idx: Sequence[int],
        *,
        budget: int | None = None,
        pad_token_id: int = 0,
        node_is_lookup: Sequence[bool] | None = None,
        node_is_deterministic: Sequence[bool] | None = None,
        max_depth: int = MAX_TREE_DEPTH,
    ) -> "TreeVerifyLayout":
        """Build a validated static-shape layout directly from ``token_ids`` and ``parent_idx``."""

        eff_budget = select_static_budget(len(token_ids), budget)
        tree = DraftTree.from_parents(
            token_ids,
            parent_idx,
            node_is_lookup=node_is_lookup,
            node_is_deterministic=node_is_deterministic,
            budget=eff_budget,
            max_depth=max_depth,
        )
        return cls.from_draft_tree(tree, budget=eff_budget, pad_token_id=pad_token_id)

    @property
    def num_waves(self) -> int:
        return self.max_depth + 1

    @property
    def padded_count(self) -> int:
        return self.budget - self.active_nodes

    def depth_waves(self) -> tuple[tuple[int, ...], ...]:
        """Return breadth-first depth waves ``(wave_0, ..., wave_max_depth)``."""

        return tuple(
            tuple(int(x) for x in self.topo_order[self.wave_offsets[d] : self.wave_offsets[d + 1]])
            for d in range(self.max_depth + 1)
        )

    def path_to(self, node_idx: int) -> tuple[int, ...]:
        """Return root-to-node active index chain ``(0, ..., node_idx)``."""

        idx = int(node_idx)
        if not (0 <= idx < self.active_nodes):
            raise IndexError(
                f"node_idx {idx} out of range for active_nodes={self.active_nodes}"
            )
        rev: list[int] = []
        cur = idx
        while cur != -1:
            rev.append(cur)
            cur = int(self.parent_idx[cur])
        rev.reverse()
        return tuple(rev)

    def additive_attn_mask_np(self, dtype: np.dtype | type = np.float32) -> np.ndarray:
        """Return ``[B, B]`` additive mask (``0.0`` allowed, ``-inf`` masked)."""

        return np.where(self.attn_mask, 0.0, -np.inf).astype(dtype)

    def additive_attn_mask_mx(self, dtype: Any | None = None) -> Any:
        """Return MLX ``[B, B]`` additive attention mask on the caller's default device."""

        mx = _import_mlx()
        target_dtype = mx.float32 if dtype is None else dtype
        out = mx.array(self.additive_attn_mask_np(np.float32), dtype=mx.float32)
        return out if target_dtype == mx.float32 else out.astype(target_dtype)

    def to_mlx(self) -> dict[str, Any]:
        """Convert fixed-shape ``[B]`` layout arrays to MLX arrays (zero dynamic shapes)."""

        mx = _import_mlx()
        return {
            "token_ids": mx.array(self.token_ids, dtype=mx.int32),
            "parent_idx": mx.array(self.parent_idx, dtype=mx.int32),
            "depth": mx.array(self.depth, dtype=mx.int32),
            "pos_offset": mx.array(self.pos_offset, dtype=mx.int32),
            "attn_mask": mx.array(self.attn_mask, dtype=mx.bool_),
            "topo_order": mx.array(self.topo_order, dtype=mx.int32),
            "valid_mask": mx.array(self.valid_mask, dtype=mx.bool_),
            "static_wave_offsets": mx.array(self.static_wave_offsets, dtype=mx.int32),
        }

    def ancestor_conv_indices(
        self,
        kernel_size: int,
        *,
        dilation: int = 1,
    ) -> np.ndarray:
        """Return ``[B, kernel_size] int32`` gather indices into ``[conv_state0, node_x]``.

        Handles both standard causal depthwise conv (GDN: ``dilation=1``) and
        dilated causal depthwise conv (PLE: ``dilation=ngram_size``).
        ``state_len = (kernel_size - 1) * dilation``. Padded slots safely point
        at root's indices so out-of-bounds reads never occur.
        """

        k = int(kernel_size)
        d = int(dilation)
        if k < 1:
            raise ValueError(f"kernel_size must be >= 1, got {k}")
        if d < 1:
            raise ValueError(f"dilation must be >= 1, got {d}")
        state_len = (k - 1) * d
        out = np.zeros((self.budget, k), dtype=np.int32)
        for node in range(self.budget):
            if node >= self.active_nodes:
                out[node] = out[0]
                continue
            anc_back: list[int] = []
            cur = node
            while cur >= 0 and len(anc_back) <= state_len:
                anc_back.append(cur)
                cur = int(self.parent_idx[cur])
            n_anc = len(anc_back)
            for tap in range(k):
                back = (k - 1 - tap) * d
                if back < n_anc:
                    out[node, tap] = state_len + anc_back[back]
                else:
                    pre_back = back - n_anc
                    out[node, tap] = state_len - 1 - pre_back
        return out


def build_tree_verify_layout(
    tree: DraftTree,
    *,
    budget: int | None = None,
    pad_token_id: int = 0,
) -> TreeVerifyLayout:
    """Pad a ``DraftTree`` into a static-shape ``TreeVerifyLayout`` (``B in {8, 12, 16}``)."""

    return TreeVerifyLayout.from_draft_tree(tree, budget=budget, pad_token_id=pad_token_id)


def _as_layout(
    tree_or_layout: TreeVerifyLayout | DraftTree,
    *,
    budget: int | None = None,
) -> TreeVerifyLayout:
    if isinstance(tree_or_layout, TreeVerifyLayout):
        if budget is not None and int(budget) != tree_or_layout.budget:
            raise ValueError(
                f"layout budget {tree_or_layout.budget} != requested budget {budget}"
            )
        return tree_or_layout
    if isinstance(tree_or_layout, DraftTree):
        return TreeVerifyLayout.from_draft_tree(tree_or_layout, budget=budget)
    raise TypeError(
        f"expected TreeVerifyLayout or DraftTree, got {type(tree_or_layout).__name__}"
    )


def validate_accepted_path(
    layout: TreeVerifyLayout,
    accepted_nodes: Sequence[int] | np.ndarray,
) -> tuple[int, ...]:
    """Validate ``accepted_nodes`` is empty or a root-anchored active ancestor path."""

    path = tuple(int(x) for x in np.asarray(accepted_nodes, dtype=np.int64).reshape(-1).tolist())
    if not path:
        return ()
    if path[0] != 0:
        raise ValueError(f"non-empty accepted_nodes must start at root 0, got {path[0]}")
    if len(path) - 1 > layout.max_depth:
        raise ValueError(
            f"accepted_nodes depth {len(path) - 1} exceeds layout.max_depth={layout.max_depth}"
        )
    for pos, node in enumerate(path):
        if not (0 <= node < layout.active_nodes):
            raise ValueError(
                f"accepted_nodes[{pos}]={node} out of active range [0, {layout.active_nodes})"
            )
        if pos > 0 and int(layout.parent_idx[node]) != path[pos - 1]:
            raise ValueError(
                f"accepted_nodes[{pos}]={node} has parent {int(layout.parent_idx[node])}, "
                f"expected {path[pos - 1]}"
            )
    return path


# ---------------------------------------------------------------------------
# 2A. GDN delta-state breadth-first wave step & zero-recompute commit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GDNTreeWaveResult:
    """Outputs of a breadth-first GDN tree wave pass over static budget ``B``."""

    node_states: Any  # [B, Hv, Dv, Dk] float32
    outputs: Any | None  # [B, Hv, Dv] float32 when q is supplied, else None


def _validate_gdn_shapes(
    s0_shape: tuple[int, ...],
    layout: TreeVerifyLayout,
    k_shape: tuple[int, ...],
    v_shape: tuple[int, ...],
    decay_shape: tuple[int, ...],
    beta_shape: tuple[int, ...],
    q_shape: tuple[int, ...] | None,
) -> tuple[int, int, int, int, int]:
    if len(s0_shape) != 3:
        raise ValueError(f"s0 must have shape [Hv, Dv, Dk], got {s0_shape}")
    hv, dv, dk = (int(x) for x in s0_shape)
    b = layout.budget
    if len(k_shape) != 3 or k_shape[0] != b or k_shape[2] != dk:
        raise ValueError(f"k must have shape [{b}, Hk, {dk}], got {k_shape}")
    hk = int(k_shape[1])
    if hk <= 0 or hv % hk != 0:
        raise ValueError(f"Hv={hv} must be a positive multiple of Hk={hk}")
    if v_shape != (b, hv, dv):
        raise ValueError(f"v must have shape {(b, hv, dv)}, got {v_shape}")
    if decay_shape != (b, hv):
        raise ValueError(f"decay must have shape {(b, hv)}, got {decay_shape}")
    if beta_shape != (b, hv):
        raise ValueError(f"beta must have shape {(b, hv)}, got {beta_shape}")
    if q_shape is not None and q_shape != (b, hk, dk):
        raise ValueError(f"q must have shape {(b, hk, dk)}, got {q_shape}")
    return hv, hk, dv, dk, hv // hk


def gdn_tree_wave_step_np(
    s0: np.ndarray,
    layout: TreeVerifyLayout,
    k: np.ndarray,
    v: np.ndarray,
    decay: np.ndarray,
    beta: np.ndarray,
    q: np.ndarray | None = None,
) -> GDNTreeWaveResult:
    """Exact breadth-first depth-wave GDN recurrence in NumPy (float32).

    At each depth wave ``d = 0 .. layout.max_depth``, all sibling nodes at
    depth ``d`` gather ``S[parent[node]]`` (or ``s0`` at root ``0``) and apply
    the exact delta-rule update in parallel:

    - ``s_dec = s_prev * decay``
    - ``kv_mem = sum_dk(s_dec * k)``
    - ``delta = (v - kv_mem) * beta``
    - ``s_new = s_dec + delta[:, :, None] * k``
    - ``y = sum_dk(s_new * q)`` (when ``q`` is supplied)

    Zero sibling bleed and zero mutation of ``s0``.
    """

    s0_f = np.asarray(s0, dtype=np.float32)
    k_f = np.asarray(k, dtype=np.float32)
    v_f = np.asarray(v, dtype=np.float32)
    decay_f = np.asarray(decay, dtype=np.float32)
    beta_f = np.asarray(beta, dtype=np.float32)
    q_f = None if q is None else np.asarray(q, dtype=np.float32)

    hv, _hk, dv, dk, repeat = _validate_gdn_shapes(
        s0_f.shape,
        layout,
        k_f.shape,
        v_f.shape,
        decay_f.shape,
        beta_f.shape,
        None if q_f is None else q_f.shape,
    )
    if repeat > 1:
        k_exp = np.repeat(k_f, repeat, axis=1)
        q_exp = None if q_f is None else np.repeat(q_f, repeat, axis=1)
    else:
        k_exp = k_f
        q_exp = q_f

    b = layout.budget
    node_states = np.zeros((b, hv, dv, dk), dtype=np.float32)
    outputs = None if q_exp is None else np.zeros((b, hv, dv), dtype=np.float32)

    for d in range(layout.max_depth + 1):
        lo = int(layout.wave_offsets[d])
        hi = int(layout.wave_offsets[d + 1])
        if lo == hi:
            continue
        wave = layout.topo_order[lo:hi]
        if d == 0:
            s_prev = np.broadcast_to(s0_f[None, ...], (wave.shape[0], hv, dv, dk))
        else:
            parents = layout.parent_idx[wave]
            s_prev = node_states[parents]

        s_dec = s_prev * decay_f[wave, :, None, None]
        k_w = k_exp[wave, :, None, :]
        kv_mem = np.sum(s_dec * k_w, axis=-1, dtype=np.float32)
        delta = (v_f[wave] - kv_mem) * beta_f[wave, :, None]
        s_new = s_dec + delta[..., None] * k_w
        node_states[wave] = s_new
        if outputs is not None and q_exp is not None:
            outputs[wave] = np.sum(s_new * q_exp[wave, :, None, :], axis=-1, dtype=np.float32)

    return GDNTreeWaveResult(node_states=node_states, outputs=outputs)


def gdn_tree_wave_step_mx(
    s0: Any,
    layout: TreeVerifyLayout,
    k: Any,
    v: Any,
    decay: Any,
    beta: Any,
    q: Any | None = None,
) -> GDNTreeWaveResult:
    """Exact breadth-first depth-wave GDN recurrence in MLX (float32)."""

    mx = _import_mlx()
    s0_f = s0.astype(mx.float32)
    k_f = k.astype(mx.float32)
    v_f = v.astype(mx.float32)
    decay_f = decay.astype(mx.float32)
    beta_f = beta.astype(mx.float32)
    q_f = None if q is None else q.astype(mx.float32)

    hv, _hk, dv, dk, repeat = _validate_gdn_shapes(
        tuple(int(x) for x in s0_f.shape),
        layout,
        tuple(int(x) for x in k_f.shape),
        tuple(int(x) for x in v_f.shape),
        tuple(int(x) for x in decay_f.shape),
        tuple(int(x) for x in beta_f.shape),
        None if q_f is None else tuple(int(x) for x in q_f.shape),
    )
    if repeat > 1:
        k_exp = mx.repeat(k_f, repeat, axis=1)
        q_exp = None if q_f is None else mx.repeat(q_f, repeat, axis=1)
    else:
        k_exp = k_f
        q_exp = q_f

    b = layout.budget
    node_states = mx.zeros((b, hv, dv, dk), dtype=mx.float32)
    outputs = None if q_exp is None else mx.zeros((b, hv, dv), dtype=mx.float32)

    for d in range(layout.max_depth + 1):
        lo = int(layout.wave_offsets[d])
        hi = int(layout.wave_offsets[d + 1])
        if lo == hi:
            continue
        wave_np = layout.topo_order[lo:hi]
        wave_mx = mx.array(wave_np, dtype=mx.int32)
        if d == 0:
            s_prev = mx.broadcast_to(s0_f[None, ...], (int(wave_np.shape[0]), hv, dv, dk))
        else:
            parents_mx = mx.array(layout.parent_idx[wave_np], dtype=mx.int32)
            s_prev = mx.take(node_states, parents_mx, axis=0)

        decay_w = mx.take(decay_f, wave_mx, axis=0)[:, :, None, None]
        beta_w = mx.take(beta_f, wave_mx, axis=0)[:, :, None]
        k_w = mx.take(k_exp, wave_mx, axis=0)[:, :, None, :]
        v_w = mx.take(v_f, wave_mx, axis=0)

        s_dec = s_prev * decay_w
        kv_mem = mx.sum(s_dec * k_w, axis=-1)
        delta = (v_w - kv_mem) * beta_w
        s_new = s_dec + delta[..., None] * k_w
        node_states = node_states.at[wave_mx].add(s_new)
        if outputs is not None and q_exp is not None:
            q_w = mx.take(q_exp, wave_mx, axis=0)[:, :, None, :]
            y_w = mx.sum(s_new * q_w, axis=-1)
            outputs = outputs.at[wave_mx].add(y_w)

    return GDNTreeWaveResult(node_states=node_states, outputs=outputs)


def gdn_commit_accepted_state_np(
    s0: np.ndarray,
    node_states: np.ndarray,
    accepted_nodes: Sequence[int] | np.ndarray,
    *,
    layout: TreeVerifyLayout | None = None,
) -> np.ndarray:
    """Select ``node_states[accepted_nodes[-1]]`` (or ``s0`` if empty) with 0 recompute."""

    if layout is not None:
        path = validate_accepted_path(layout, accepted_nodes)
    else:
        path = tuple(int(x) for x in np.asarray(accepted_nodes, dtype=np.int64).reshape(-1).tolist())
    if not path:
        return np.array(s0, dtype=np.float32, copy=True)
    term = path[-1]
    if not (0 <= term < int(node_states.shape[0])):
        raise IndexError(
            f"terminal node {term} out of range for node_states shape {node_states.shape}"
        )
    return np.array(node_states[term], dtype=np.float32, copy=True)


def gdn_commit_accepted_state_mx(
    s0: Any,
    node_states: Any,
    accepted_nodes: Sequence[int] | np.ndarray,
    *,
    layout: TreeVerifyLayout | None = None,
) -> Any:
    """MLX zero-recompute commit selecting ``node_states[accepted_nodes[-1]]``."""

    mx = _import_mlx()
    if layout is not None:
        path = validate_accepted_path(layout, accepted_nodes)
    else:
        path = tuple(int(x) for x in np.asarray(accepted_nodes, dtype=np.int64).reshape(-1).tolist())
    if not path:
        return mx.contiguous(s0.astype(mx.float32))
    term = path[-1]
    if not (0 <= term < int(node_states.shape[0])):
        raise IndexError(
            f"terminal node {term} out of range for node_states shape {node_states.shape}"
        )
    return mx.contiguous(node_states[term])


# ---------------------------------------------------------------------------
# 2B. Causal (dilated) depthwise conv1d wave step & commit (GDN + PLE)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvTreeWaveResult:
    """Outputs of a breadth-first depthwise conv1d tree pass over static budget ``B``."""

    node_states: Any  # [B, state_len, C] rolling pre/post states
    outputs: Any  # [B, C] depthwise conv1d (+ optional bias + optional SiLU)


def _silu_f32_np(x: np.ndarray) -> np.ndarray:
    """Overflow-free float32 SiLU ``x * sigmoid(x)``."""

    xf = np.asarray(x, dtype=np.float32)
    pos = xf >= 0.0
    neg_exp = np.exp(np.where(pos, -xf, xf), dtype=np.float32)
    return np.where(pos, xf / (1.0 + neg_exp), (xf * neg_exp) / (1.0 + neg_exp)).astype(
        np.float32
    )


def _normalize_conv_weight_shape(weight_shape: tuple[int, ...], channels: int) -> int:
    if len(weight_shape) == 3 and weight_shape[2] == 1:
        c, k, _ = weight_shape
    elif len(weight_shape) == 2:
        c, k = weight_shape
    else:
        raise ValueError(f"weight must have shape [C, K] or [C, K, 1], got {weight_shape}")
    if int(c) != channels:
        raise ValueError(f"weight channels {c} != node_x channels {channels}")
    if int(k) < 1:
        raise ValueError(f"kernel_size must be >= 1, got {k}")
    return int(k)


def conv_tree_wave_step_np(
    conv_state0: np.ndarray,
    layout: TreeVerifyLayout,
    node_x: np.ndarray,
    weight: np.ndarray,
    *,
    bias: np.ndarray | None = None,
    dilation: int = 1,
    apply_silu: bool = True,
) -> ConvTreeWaveResult:
    """Exact breadth-first causal depthwise conv1d over tree nodes (GDN & PLE).

    Supports both ``dilation=1`` (GDN short conv, ``state_len = K - 1``) and
    ``dilation=ngram_size`` (PLE dilated conv, ``state_len = (K - 1) * dilation``).
    Each node in depth wave ``d`` reads ``conv_states[parent[node]]`` (or
    ``conv_state0`` at root ``0``), taps indices ``0, d, ..., (K - 2) * d`` plus
    ``node_x[node]``, and shifts its rolling state window without sibling bleed.
    """

    d_step = int(dilation)
    if d_step < 1:
        raise ValueError(f"dilation must be >= 1, got {d_step}")
    x_arr = np.asarray(node_x)
    out_dtype = x_arr.dtype
    if x_arr.ndim != 2 or x_arr.shape[0] != layout.budget:
        raise ValueError(
            f"node_x must have shape [{layout.budget}, C], got {x_arr.shape}"
        )
    channels = int(x_arr.shape[1])
    w_arr = np.asarray(weight, dtype=np.float32)
    k = _normalize_conv_weight_shape(w_arr.shape, channels)
    w_2d = w_arr.reshape(channels, k)
    state_len = (k - 1) * d_step

    s0_arr = np.asarray(conv_state0, dtype=out_dtype)
    if s0_arr.shape != (state_len, channels):
        raise ValueError(
            f"conv_state0 must have shape {(state_len, channels)}, got {s0_arr.shape}"
        )
    b_arr = None if bias is None else np.asarray(bias, dtype=np.float32).reshape(-1)
    if b_arr is not None and b_arr.shape != (channels,):
        raise ValueError(f"bias must have shape ({channels},), got {b_arr.shape}")

    b = layout.budget
    node_states = np.zeros((b, state_len, channels), dtype=out_dtype)
    outputs = np.zeros((b, channels), dtype=out_dtype)
    tap_offsets = [tap * d_step for tap in range(k - 1)]

    for depth_idx in range(layout.max_depth + 1):
        lo = int(layout.wave_offsets[depth_idx])
        hi = int(layout.wave_offsets[depth_idx + 1])
        if lo == hi:
            continue
        wave = layout.topo_order[lo:hi]
        w_len = int(wave.shape[0])
        x_w = x_arr[wave]

        acc = np.zeros((w_len, channels), dtype=np.float32)
        if state_len > 0:
            if depth_idx == 0:
                prev = np.broadcast_to(s0_arr[None, :, :], (w_len, state_len, channels))
            else:
                prev = node_states[layout.parent_idx[wave]]
            for tap, off in enumerate(tap_offsets):
                acc += prev[:, off, :].astype(np.float32) * w_2d[None, :, tap]
            if state_len > 1:
                node_states[wave, :-1, :] = prev[:, 1:, :]
            node_states[wave, -1, :] = x_w

        acc += x_w.astype(np.float32) * w_2d[None, :, k - 1]
        if b_arr is not None:
            acc += b_arr[None, :]
        if apply_silu:
            acc = _silu_f32_np(acc)
        outputs[wave] = acc.astype(out_dtype)

    return ConvTreeWaveResult(node_states=node_states, outputs=outputs)


def conv_tree_wave_step_mx(
    conv_state0: Any,
    layout: TreeVerifyLayout,
    node_x: Any,
    weight: Any,
    *,
    bias: Any | None = None,
    dilation: int = 1,
    apply_silu: bool = True,
) -> ConvTreeWaveResult:
    """MLX exact breadth-first causal depthwise conv1d wave step (GDN & PLE)."""

    mx = _import_mlx()
    d_step = int(dilation)
    if d_step < 1:
        raise ValueError(f"dilation must be >= 1, got {d_step}")
    out_dtype = node_x.dtype
    if node_x.ndim != 2 or int(node_x.shape[0]) != layout.budget:
        raise ValueError(
            f"node_x must have shape [{layout.budget}, C], got {tuple(node_x.shape)}"
        )
    channels = int(node_x.shape[1])
    k = _normalize_conv_weight_shape(tuple(int(x) for x in weight.shape), channels)
    w_2d = weight.astype(mx.float32).reshape(channels, k)
    state_len = (k - 1) * d_step
    s0_arr = conv_state0.astype(out_dtype)
    if tuple(int(x) for x in s0_arr.shape) != (state_len, channels):
        raise ValueError(
            f"conv_state0 must have shape {(state_len, channels)}, got {tuple(s0_arr.shape)}"
        )
    b_arr = None if bias is None else bias.astype(mx.float32).reshape(-1)
    if b_arr is not None and tuple(int(x) for x in b_arr.shape) != (channels,):
        raise ValueError(f"bias must have shape ({channels},), got {tuple(b_arr.shape)}")

    b = layout.budget
    node_states = mx.zeros((b, state_len, channels), dtype=out_dtype)
    outputs = mx.zeros((b, channels), dtype=out_dtype)
    tap_offsets = [tap * d_step for tap in range(k - 1)]

    for depth_idx in range(layout.max_depth + 1):
        lo = int(layout.wave_offsets[depth_idx])
        hi = int(layout.wave_offsets[depth_idx + 1])
        if lo == hi:
            continue
        wave_np = layout.topo_order[lo:hi]
        wave_mx = mx.array(wave_np, dtype=mx.int32)
        w_len = int(wave_np.shape[0])
        x_w = mx.take(node_x, wave_mx, axis=0)

        acc = mx.zeros((w_len, channels), dtype=mx.float32)
        if state_len > 0:
            if depth_idx == 0:
                prev = mx.broadcast_to(s0_arr[None, :, :], (w_len, state_len, channels))
            else:
                parents_mx = mx.array(layout.parent_idx[wave_np], dtype=mx.int32)
                prev = mx.take(node_states, parents_mx, axis=0)
            for tap, off in enumerate(tap_offsets):
                acc = acc + prev[:, off, :].astype(mx.float32) * w_2d[None, :, tap]
            next_state = (
                mx.concatenate([prev[:, 1:, :], x_w[:, None, :]], axis=1)
                if state_len > 1
                else x_w[:, None, :]
            )
            node_states = node_states.at[wave_mx].add(next_state)

        acc = acc + x_w.astype(mx.float32) * w_2d[None, :, k - 1]
        if b_arr is not None:
            acc = acc + b_arr[None, :]
        if apply_silu:
            acc = acc * mx.sigmoid(acc)
        y_w = acc.astype(out_dtype)
        outputs = outputs.at[wave_mx].add(y_w)

    return ConvTreeWaveResult(node_states=node_states, outputs=outputs)


def conv_commit_accepted_state_np(
    conv_state0: np.ndarray,
    node_states: np.ndarray,
    accepted_nodes: Sequence[int] | np.ndarray,
    *,
    layout: TreeVerifyLayout | None = None,
) -> np.ndarray:
    """Zero-recompute conv state commit selecting ``node_states[accepted_nodes[-1]]``."""

    if layout is not None:
        path = validate_accepted_path(layout, accepted_nodes)
    else:
        path = tuple(int(x) for x in np.asarray(accepted_nodes, dtype=np.int64).reshape(-1).tolist())
    if not path:
        return np.array(conv_state0, copy=True)
    term = path[-1]
    if not (0 <= term < int(node_states.shape[0])):
        raise IndexError(
            f"terminal node {term} out of range for node_states shape {node_states.shape}"
        )
    return np.array(node_states[term], copy=True)


def conv_commit_accepted_state_mx(
    conv_state0: Any,
    node_states: Any,
    accepted_nodes: Sequence[int] | np.ndarray,
    *,
    layout: TreeVerifyLayout | None = None,
) -> Any:
    """MLX zero-recompute conv state commit selecting ``node_states[accepted_nodes[-1]]``."""

    mx = _import_mlx()
    if layout is not None:
        path = validate_accepted_path(layout, accepted_nodes)
    else:
        path = tuple(int(x) for x in np.asarray(accepted_nodes, dtype=np.int64).reshape(-1).tolist())
    if not path:
        return mx.contiguous(conv_state0)
    term = path[-1]
    if not (0 <= term < int(node_states.shape[0])):
        raise IndexError(
            f"terminal node {term} out of range for node_states shape {node_states.shape}"
        )
    return mx.contiguous(node_states[term])


def conv_gather_ancestor_windows_np(
    conv_state0: np.ndarray,
    layout: TreeVerifyLayout,
    node_x: np.ndarray,
    *,
    kernel_size: int,
    dilation: int = 1,
) -> np.ndarray:
    """Direct static-shape ``[B, K, C]`` ancestor-chain conv tap gather (zero sibling bleed)."""

    state_len = (int(kernel_size) - 1) * int(dilation)
    s0 = np.asarray(conv_state0)
    x = np.asarray(node_x)
    if x.ndim != 2 or x.shape[0] != layout.budget:
        raise ValueError(f"node_x must have shape [{layout.budget}, C], got {x.shape}")
    if s0.shape != (state_len, x.shape[1]):
        raise ValueError(
            f"conv_state0 must have shape {(state_len, x.shape[1])}, got {s0.shape}"
        )
    stream = np.concatenate([s0.astype(x.dtype, copy=False), x], axis=0)
    idx = layout.ancestor_conv_indices(kernel_size, dilation=dilation)
    return stream[idx]


def conv_gather_committed_tail_np(
    conv_state0: np.ndarray,
    node_x: np.ndarray,
    accepted_nodes: Sequence[int] | np.ndarray,
    *,
    state_len: int,
    layout: TreeVerifyLayout | None = None,
) -> np.ndarray:
    """Direct reference tail ``[conv_state0, node_x[accepted_nodes]][-state_len:]``."""

    sl = int(state_len)
    if layout is not None:
        path = validate_accepted_path(layout, accepted_nodes)
    else:
        path = tuple(int(x) for x in np.asarray(accepted_nodes, dtype=np.int64).reshape(-1).tolist())
    s0 = np.asarray(conv_state0)
    x = np.asarray(node_x)
    if sl == 0:
        return np.empty((0, x.shape[1]), dtype=x.dtype)
    if not path:
        return np.array(s0, dtype=x.dtype, copy=True)
    sel = x[np.asarray(path, dtype=np.int64)]
    stream = np.concatenate([s0.astype(x.dtype, copy=False), sel], axis=0)
    return np.array(stream[-sl:], copy=True)


# ---------------------------------------------------------------------------
# 2C. QSA KV cache slot compaction & unified round commit
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QSACompactPlan:
    """Static-shape ``[B]`` compaction map for accepted QSA KV slots."""

    src_slots: np.ndarray  # [B] int32; entries >= keep_count are -1
    keep_count: int
    new_prefix_len: int
    retained_mask_u32: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "src_slots", _freeze_array(np.asarray(self.src_slots, dtype=np.int32))
        )


def build_qsa_compact_plan(
    accepted_nodes: Sequence[int] | np.ndarray,
    *,
    budget: int,
    prefix_len: int = 0,
    layout: TreeVerifyLayout | None = None,
) -> QSACompactPlan:
    """Build static-shape ``[B] int32`` gather map + bitmask for accepted tree KV slots."""

    b = int(budget)
    if b not in SUPPORTED_TREE_BUDGETS:
        raise ValueError(f"budget must be in {SUPPORTED_TREE_BUDGETS}, got {b}")
    pref = int(prefix_len)
    if pref < 0:
        raise ValueError(f"prefix_len must be >= 0, got {pref}")
    if layout is not None:
        if layout.budget != b:
            raise ValueError(f"layout.budget {layout.budget} != budget {b}")
        path = validate_accepted_path(layout, accepted_nodes)
    else:
        path = tuple(int(x) for x in np.asarray(accepted_nodes, dtype=np.int64).reshape(-1).tolist())
        for idx in path:
            if not (0 <= idx < b):
                raise ValueError(f"accepted node {idx} out of range [0, {b})")
        if len(set(path)) != len(path):
            raise ValueError(f"accepted_nodes contains duplicate indices: {path}")

    src_slots = np.full((b,), -1, dtype=np.int32)
    if path:
        src_slots[: len(path)] = np.asarray(path, dtype=np.int32)
    return QSACompactPlan(
        src_slots=src_slots,
        keep_count=len(path),
        new_prefix_len=pref + len(path),
        retained_mask_u32=retained_path_mask_u32(path),
    )


def _normalize_axis(axis: int, ndim: int) -> int:
    ax = int(axis)
    if ax < 0:
        ax += ndim
    if not (0 <= ax < ndim):
        raise ValueError(f"seq_axis {axis} out of range for ndim={ndim}")
    return ax


def qsa_compact_kv_slots_np(
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    *,
    prefix_len: int,
    accepted_nodes: Sequence[int] | np.ndarray,
    budget: int,
    seq_axis: int = -2,
    layout: TreeVerifyLayout | None = None,
    zero_rejected: bool = False,
    in_place: bool = False,
) -> tuple[np.ndarray, np.ndarray, QSACompactPlan]:
    """Compact accepted tree KV rows ``[prefix_len + n_i]`` into ``[prefix_len + i]``.

    Reads accepted rows via a conflict-free snapshot before writing so sibling
    compaction can never overwrite an unread source slot.
    """

    plan = build_qsa_compact_plan(
        accepted_nodes, budget=budget, prefix_len=prefix_len, layout=layout
    )
    k_out = k_cache if in_place else np.array(k_cache, copy=True)
    v_out = v_cache if in_place else np.array(v_cache, copy=True)
    ax = _normalize_axis(seq_axis, k_out.ndim)
    if v_out.shape != k_out.shape:
        raise ValueError(f"v_cache shape {v_out.shape} != k_cache shape {k_out.shape}")
    cap = int(k_out.shape[ax])
    end_spec = int(prefix_len) + int(budget)
    if end_spec > cap:
        raise ValueError(
            f"prefix_len + budget ({end_spec}) exceeds KV cache capacity {cap} along axis {ax}"
        )

    keep = plan.keep_count
    if keep > 0:
        src_idx = int(prefix_len) + plan.src_slots[:keep].astype(np.int64)
        k_gathered = np.array(np.take(k_out, src_idx, axis=ax), copy=True)
        v_gathered = np.array(np.take(v_out, src_idx, axis=ax), copy=True)
        dst_slice = [slice(None)] * k_out.ndim
        dst_slice[ax] = slice(int(prefix_len), int(prefix_len) + keep)
        k_out[tuple(dst_slice)] = k_gathered
        v_out[tuple(dst_slice)] = v_gathered

    if zero_rejected and keep < int(budget):
        rej_slice = [slice(None)] * k_out.ndim
        rej_slice[ax] = slice(int(prefix_len) + keep, end_spec)
        k_out[tuple(rej_slice)] = 0
        v_out[tuple(rej_slice)] = 0

    return k_out, v_out, plan


def qsa_compact_kv_slots_mx(
    k_cache: Any,
    v_cache: Any,
    *,
    prefix_len: int,
    accepted_nodes: Sequence[int] | np.ndarray,
    budget: int,
    seq_axis: int = -2,
    layout: TreeVerifyLayout | None = None,
    zero_rejected: bool = False,
) -> tuple[Any, Any, QSACompactPlan]:
    """MLX race-free compaction of accepted tree KV slots along ``seq_axis``."""

    mx = _import_mlx()
    plan = build_qsa_compact_plan(
        accepted_nodes, budget=budget, prefix_len=prefix_len, layout=layout
    )
    if tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"v_cache shape {tuple(v_cache.shape)} != k_cache shape {tuple(k_cache.shape)}"
        )
    ax = _normalize_axis(seq_axis, k_cache.ndim)
    cap = int(k_cache.shape[ax])
    pref = int(prefix_len)
    b = int(budget)
    end_spec = pref + b
    if end_spec > cap:
        raise ValueError(
            f"prefix_len + budget ({end_spec}) exceeds KV cache capacity {cap} along axis {ax}"
        )

    keep = plan.keep_count

    def _compact_one(arr: Any) -> Any:
        parts = []
        if pref > 0:
            sl = [slice(None)] * arr.ndim
            sl[ax] = slice(0, pref)
            parts.append(arr[tuple(sl)])
        if keep > 0:
            src_mx = mx.array(pref + plan.src_slots[:keep], dtype=mx.int32)
            parts.append(mx.take(arr, src_mx, axis=ax))
        rem = b - keep
        if rem > 0:
            if zero_rejected:
                z_shape = list(arr.shape)
                z_shape[ax] = rem
                parts.append(mx.zeros(tuple(z_shape), dtype=arr.dtype))
            else:
                sl = [slice(None)] * arr.ndim
                sl[ax] = slice(pref + keep, end_spec)
                parts.append(arr[tuple(sl)])
        if end_spec < cap:
            sl = [slice(None)] * arr.ndim
            sl[ax] = slice(end_spec, cap)
            parts.append(arr[tuple(sl)])
        return mx.concatenate(parts, axis=ax) if len(parts) > 1 else parts[0]

    return _compact_one(k_cache), _compact_one(v_cache), plan


# ---------------------------------------------------------------------------
# 2D. Compact Metal kernel source (offline-validated with xcrun metal)
# ---------------------------------------------------------------------------

TREE_VERIFY_METAL_SOURCE: str = r"""
#include <metal_stdlib>
using namespace metal;

struct TreeGDNWaveParams {
    uint hv;
    uint hk;
    uint dv;
    uint dk;
    uint wave_start;
    uint wave_len;
    uint write_y;
};

struct TreeConvWaveParams {
    uint channels;
    uint kernel_size;
    uint dilation;
    uint state_len;
    uint wave_start;
    uint wave_len;
    uint has_bias;
    uint apply_silu;
};

struct TreeQSACompactParams {
    uint h_kv;
    uint budget;
    uint cap;
    uint head_dim;
    uint prefix_len;
    uint keep_count;
    uint zero_rejected;
};

inline float mtplx_silu_f32(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + exp(-x));
    }
    float ex = exp(x);
    return (x * ex) / (1.0f + ex);
}

// Breadth-first wave step for GDN recurrent states.
// Grid: (hv, wave_len, 1) threadgroups; threadgroup_size.x <= 256 (M1-safe).
// Sibling nodes within the same depth wave execute in parallel reading S[parent[node]].
kernel void mtplx_tree_gdn_wave_step(
    device const float* s0 [[buffer(0)]],
    device float* node_states [[buffer(1)]],
    device const int* parent_idx [[buffer(2)]],
    device const int* topo_order [[buffer(3)]],
    device const float* k_buf [[buffer(4)]],
    device const float* v_buf [[buffer(5)]],
    device const float* decay_buf [[buffer(6)]],
    device const float* beta_buf [[buffer(7)]],
    device const float* q_buf [[buffer(8)]],
    device float* y_out [[buffer(9)]],
    constant TreeGDNWaveParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]
) {
    const uint hv_idx = tgid.x;
    const uint wave_pos = tgid.y;
    if (hv_idx >= p.hv || wave_pos >= p.wave_len) {
        return;
    }
    const int node = topo_order[p.wave_start + wave_pos];
    if (node < 0) {
        return;
    }
    const uint u_node = static_cast<uint>(node);
    const int parent = parent_idx[u_node];
    const uint repeat = p.hv / p.hk;
    const uint hk_idx = hv_idx / repeat;

    const ulong head_elems = static_cast<ulong>(p.dv) * static_cast<ulong>(p.dk);
    const ulong state_stride = static_cast<ulong>(p.hv) * head_elems;
    device const float* s_prev_head = (parent < 0)
        ? (s0 + static_cast<ulong>(hv_idx) * head_elems)
        : (node_states + static_cast<ulong>(parent) * state_stride
           + static_cast<ulong>(hv_idx) * head_elems);
    device float* s_dst_head = node_states
        + static_cast<ulong>(u_node) * state_stride
        + static_cast<ulong>(hv_idx) * head_elems;

    device const float* k_vec = k_buf
        + (static_cast<ulong>(u_node) * p.hk + hk_idx) * p.dk;
    device const float* q_vec = (p.write_y != 0u)
        ? (q_buf + (static_cast<ulong>(u_node) * p.hk + hk_idx) * p.dk)
        : nullptr;
    device const float* v_vec = v_buf
        + (static_cast<ulong>(u_node) * p.hv + hv_idx) * p.dv;
    device float* y_vec = (p.write_y != 0u)
        ? (y_out + (static_cast<ulong>(u_node) * p.hv + hv_idx) * p.dv)
        : nullptr;

    const float g = decay_buf[u_node * p.hv + hv_idx];
    const float beta = beta_buf[u_node * p.hv + hv_idx];

    for (uint dv_idx = tid.x; dv_idx < p.dv; dv_idx += tg_size.x) {
        const ulong row_off = static_cast<ulong>(dv_idx) * p.dk;
        float kv_mem = 0.0f;
        for (uint dk_idx = 0; dk_idx < p.dk; ++dk_idx) {
            kv_mem += (s_prev_head[row_off + dk_idx] * g) * k_vec[dk_idx];
        }
        const float delta = (v_vec[dv_idx] - kv_mem) * beta;
        float y_acc = 0.0f;
        for (uint dk_idx = 0; dk_idx < p.dk; ++dk_idx) {
            const float s_new = s_prev_head[row_off + dk_idx] * g + delta * k_vec[dk_idx];
            s_dst_head[row_off + dk_idx] = s_new;
            if (p.write_y != 0u) {
                y_acc += s_new * q_vec[dk_idx];
            }
        }
        if (p.write_y != 0u) {
            y_vec[dv_idx] = y_acc;
        }
    }
}

// Zero-recompute commit: select node_states[terminal_node] (or s0 if terminal_node < 0).
kernel void mtplx_tree_gdn_commit_select(
    device const float* s0 [[buffer(0)]],
    device const float* node_states [[buffer(1)]],
    device float* committed_state [[buffer(2)]],
    device const int* terminal_node_ptr [[buffer(3)]],
    constant ulong& total_elems [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong idx = static_cast<ulong>(gid);
    if (idx >= total_elems) {
        return;
    }
    const int term = terminal_node_ptr[0];
    if (term < 0) {
        committed_state[idx] = s0[idx];
    } else {
        committed_state[idx] = node_states[static_cast<ulong>(term) * total_elems + idx];
    }
}

// Breadth-first wave step for causal depthwise conv1d (GDN dilation=1, PLE dilation=ngram_size).
// Grid: (channels, wave_len, 1).
kernel void mtplx_tree_conv_wave_step(
    device const float* conv_state0 [[buffer(0)]],
    device float* node_conv_states [[buffer(1)]],
    device const int* parent_idx [[buffer(2)]],
    device const int* topo_order [[buffer(3)]],
    device const float* node_x [[buffer(4)]],
    device const float* weight [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    device float* y_out [[buffer(7)]],
    constant TreeConvWaveParams& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint wave_pos = gid.y;
    if (c >= p.channels || wave_pos >= p.wave_len) {
        return;
    }
    const int node = topo_order[p.wave_start + wave_pos];
    if (node < 0) {
        return;
    }
    const uint u_node = static_cast<uint>(node);
    const int parent = parent_idx[u_node];
    const ulong state_stride = static_cast<ulong>(p.state_len) * p.channels;

    device const float* prev_state = (parent < 0)
        ? conv_state0
        : (node_conv_states + static_cast<ulong>(parent) * state_stride);
    device float* dst_state = node_conv_states + static_cast<ulong>(u_node) * state_stride;
    device const float* w_row = weight + static_cast<ulong>(c) * p.kernel_size;

    const float x_cur = node_x[static_cast<ulong>(u_node) * p.channels + c];
    float acc = 0.0f;
    if (p.state_len > 0u) {
        for (uint tap = 0; tap + 1u < p.kernel_size; ++tap) {
            const uint off = tap * p.dilation;
            acc += prev_state[static_cast<ulong>(off) * p.channels + c] * w_row[tap];
        }
        for (uint r = 0; r + 1u < p.state_len; ++r) {
            dst_state[static_cast<ulong>(r) * p.channels + c] =
                prev_state[static_cast<ulong>(r + 1u) * p.channels + c];
        }
        dst_state[static_cast<ulong>(p.state_len - 1u) * p.channels + c] = x_cur;
    }
    acc += x_cur * w_row[p.kernel_size - 1u];
    if (p.has_bias != 0u) {
        acc += bias[c];
    }
    if (p.apply_silu != 0u) {
        acc = mtplx_silu_f32(acc);
    }
    y_out[static_cast<ulong>(u_node) * p.channels + c] = acc;
}

// Zero-recompute commit for rolling depthwise conv state.
kernel void mtplx_tree_conv_commit_select(
    device const float* conv_state0 [[buffer(0)]],
    device const float* node_conv_states [[buffer(1)]],
    device float* committed_conv_state [[buffer(2)]],
    device const int* terminal_node_ptr [[buffer(3)]],
    constant ulong& total_elems [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const ulong idx = static_cast<ulong>(gid);
    if (idx >= total_elems) {
        return;
    }
    const int term = terminal_node_ptr[0];
    if (term < 0) {
        committed_conv_state[idx] = conv_state0[idx];
    } else {
        committed_conv_state[idx] = node_conv_states[static_cast<ulong>(term) * total_elems + idx];
    }
}

// Race-free parallel QSA KV compaction from speculative staging [h_kv, budget, head_dim]
// into committed cache [h_kv, cap, head_dim] starting at prefix_len.
// Grid: (head_dim, budget, h_kv).
kernel void mtplx_tree_qsa_compact_kv(
    device const half* k_spec [[buffer(0)]],
    device const half* v_spec [[buffer(1)]],
    device half* k_cache [[buffer(2)]],
    device half* v_cache [[buffer(3)]],
    device const int* src_slots [[buffer(4)]],
    constant TreeQSACompactParams& p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x;
    const uint slot = gid.y;
    const uint h = gid.z;
    if (d >= p.head_dim || slot >= p.budget || h >= p.h_kv) {
        return;
    }
    const uint dst_pos = p.prefix_len + slot;
    if (dst_pos >= p.cap) {
        return;
    }
    const ulong dst_off = (static_cast<ulong>(h) * p.cap + dst_pos) * p.head_dim + d;
    if (slot < p.keep_count) {
        const int src = src_slots[slot];
        if (src < 0 || static_cast<uint>(src) >= p.budget) {
            return;
        }
        const ulong src_off = (static_cast<ulong>(h) * p.budget + static_cast<uint>(src))
            * p.head_dim + d;
        k_cache[dst_off] = k_spec[src_off];
        v_cache[dst_off] = v_spec[src_off];
    } else if (p.zero_rejected != 0u) {
        k_cache[dst_off] = half(0.0h);
        v_cache[dst_off] = half(0.0h);
    }
}
"""


@dataclass(frozen=True)
class MetalCompileReceipt:
    """Offline ``xcrun -sdk macosx metal`` compilation receipt."""

    ok: bool
    returncode: int
    std: str
    output_path: str
    output_bytes: int
    stderr: str
    command: tuple[str, ...]


def compile_tree_verify_metal_offline(
    output_air_path: str | Path | None = None,
    *,
    std: str = "metal3.1",
    warnings_as_errors: bool = True,
) -> MetalCompileReceipt:
    """Compile ``TREE_VERIFY_METAL_SOURCE`` offline via ``xcrun -sdk macosx metal``.

    Pipes source over stdin and writes AIR either to ``output_air_path`` or
    ``/dev/null`` (zero GPU load and zero ``/tmp`` scratch writes).
    """

    out_str = "/dev/null" if output_air_path is None else str(Path(output_air_path))
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        "-x",
        "metal",
        f"-std={std}",
        "-Wall",
        "-Wextra",
    ]
    if warnings_as_errors:
        cmd.append("-Werror")
    cmd.extend(["-c", "-", "-o", out_str])

    proc = subprocess.run(
        cmd,
        input=TREE_VERIFY_METAL_SOURCE.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    out_bytes = 0
    if proc.returncode == 0 and output_air_path is not None:
        p = Path(output_air_path)
        if p.is_file():
            out_bytes = int(p.stat().st_size)
    return MetalCompileReceipt(
        ok=proc.returncode == 0,
        returncode=int(proc.returncode),
        std=std,
        output_path=out_str,
        output_bytes=out_bytes,
        stderr=proc.stderr.decode("utf-8", errors="replace").strip(),
        command=tuple(cmd),
    )


# ---------------------------------------------------------------------------
# 3. Class B exact tree rejection sampling & expected tok/rd analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TreeVerifySampleResult:
    """Result of one exact Class B tree rejection sampling walk."""

    accepted_tokens: tuple[int, ...]
    accepted_nodes: tuple[int, ...]
    bonus_token: int
    emitted_tokens: tuple[int, ...]
    terminal_node: int
    retained_mask_u32: int


def _normalize_prob_row_fast(row: np.ndarray) -> np.ndarray:
    arr = np.asarray(row, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise NonFiniteLogitsError("non-finite values in target probabilities")
    if float(np.min(arr)) < -1e-12:
        raise ValueError(f"target probability row contains negative value {float(np.min(arr))}")
    clipped = np.where(arr > 0.0, arr, 0.0)
    total = float(np.sum(clipped))
    if total <= 0.0:
        raise ValueError("target probability row sums to zero")
    return clipped if abs(total - 1.0) <= 1e-12 else (clipped / total)


def verify_tree_path_exact_np(
    tree_or_layout: TreeVerifyLayout | DraftTree,
    target_probs_or_logits: np.ndarray,
    *,
    draft_probs: Any = None,
    is_logits: bool = False,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    rng: np.random.Generator | int | None = None,
    uniform_draws: np.ndarray | Sequence[float] | None = None,
    with_replacement: bool = False,
) -> TreeVerifySampleResult:
    """Exact Class B multi-branch tree rejection sampler (pure NumPy float64).

    Walks from root ``0`` over either a ``TreeVerifyLayout`` (static ``[B]``
    padded) or a ``DraftTree``. At each visited parent ``u``, tests sibling
    children sequentially against their exact conditional proposal law:

    - Deterministic / prompt-lookup siblings (``node_is_deterministic[c]`` or
      ``draft_probs is None``): point mass ``delta_{tok}``, accept with
      probability ``p_rem[tok]``; on reject zero ``tok`` and renormalize
      ``p_rem``.
    - Stochastic siblings: accept with ``min(1, p_rem[tok] / q_cond[tok])``
      where ``q_cond`` masks previously rejected stochastic siblings when
      ``with_replacement=False``; on reject update
      ``p_rem <- norm(max(0, p_rem - q_cond))``.

    If ``temperature <= 0.0``, performs exact Class A argmax path matching.
    Preserves the target marginal distribution identically at every emitted
    token position.
    """

    if isinstance(tree_or_layout, TreeVerifyLayout):
        n_active = tree_or_layout.active_nodes
        token_ids = tree_or_layout.token_ids
        children_of = tree_or_layout.children_of
        det_flags = tree_or_layout.node_is_deterministic
    elif isinstance(tree_or_layout, DraftTree):
        n_active = tree_or_layout.size
        token_ids = tree_or_layout.token_ids
        children_of = tree_or_layout.children_of
        det_flags = tree_or_layout.node_is_deterministic
    else:
        raise TypeError(
            f"expected TreeVerifyLayout or DraftTree, got {type(tree_or_layout).__name__}"
        )

    arr = np.asarray(target_probs_or_logits, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 1:
        stationary = True
        vocab_size = int(arr.shape[0])
    elif arr.ndim == 2:
        if arr.shape[0] < n_active:
            raise ValueError(
                f"target_probs_or_logits has {arr.shape[0]} rows, need >= {n_active}"
            )
        stationary = False
        vocab_size = int(arr.shape[1])
    else:
        raise ValueError(
            f"target_probs_or_logits must be 1D, 2D, or [1, N, V], got shape {arr.shape}"
        )
    if vocab_size == 0:
        raise ValueError("vocabulary must be non-empty")

    temp = float(temperature)
    if temp <= 0.0:
        accepted_tokens: list[int] = []
        accepted_nodes: list[int] = [0]
        cur = 0
        while True:
            row = arr if stationary else arr[cur]
            if not np.all(np.isfinite(row)):
                raise NonFiniteLogitsError(f"non-finite target row at tree node {cur}")
            best_tok = int(np.argmax(row))
            hit: int | None = None
            for child in children_of[cur]:
                if int(token_ids[child]) == best_tok:
                    hit = int(child)
                    break
            if hit is None:
                acc_t = tuple(accepted_tokens)
                acc_n = tuple(accepted_nodes)
                return TreeVerifySampleResult(
                    accepted_tokens=acc_t,
                    accepted_nodes=acc_n,
                    bonus_token=best_tok,
                    emitted_tokens=acc_t + (best_tok,),
                    terminal_node=cur,
                    retained_mask_u32=retained_path_mask_u32(acc_n),
                )
            accepted_tokens.append(best_tok)
            accepted_nodes.append(hit)
            cur = hit

    need_shape = is_logits or (0.0 < float(top_p) < 1.0) or (0 < int(top_k) < vocab_size)

    def _row_target_probs(node: int) -> np.ndarray:
        raw = arr if stationary else arr[node]
        if need_shape:
            return _shape_distribution_np(
                raw,
                is_logits=is_logits,
                temperature=temp,
                top_p=float(top_p),
                top_k=int(top_k),
            )
        return _normalize_prob_row_fast(raw)

    stationary_p = _row_target_probs(0) if stationary else None

    if uniform_draws is not None:
        draws = np.asarray(uniform_draws, dtype=np.float64).reshape(-1)
        if draws.shape[0] < n_active:
            raise ValueError(
                f"uniform_draws length {draws.shape[0]} < required {n_active}"
            )
        gen = None
    elif isinstance(rng, np.random.Generator):
        draws = None
        gen = rng
    else:
        draws = None
        gen = np.random.default_rng(0 if rng is None else int(rng))
    draw_idx = 0

    def _next_u() -> float:
        nonlocal draw_idx
        if draws is not None:
            val = float(draws[draw_idx])
            draw_idx += 1
            return val
        assert gen is not None
        return float(gen.random())

    accepted_tokens = []
    accepted_nodes = [0]
    cur = 0

    while True:
        p_rem = stationary_p.copy() if stationary_p is not None else _row_target_probs(cur).copy()
        children = children_of[cur]
        if not children:
            bonus = _sample_categorical_np(p_rem, _next_u())
            acc_t = tuple(accepted_tokens)
            acc_n = tuple(accepted_nodes)
            return TreeVerifySampleResult(
                accepted_tokens=acc_t,
                accepted_nodes=acc_n,
                bonus_token=bonus,
                emitted_tokens=acc_t + (bonus,),
                terminal_node=cur,
                retained_mask_u32=retained_path_mask_u32(acc_n),
            )

        accepted_child: int | None = None
        prior_stochastic: list[int] = []
        for child in children:
            tok = int(token_ids[child])
            if not (0 <= tok < vocab_size):
                continue
            u_acc = _next_u()
            is_det_child = bool(det_flags[child]) or (draft_probs is None)
            if is_det_child:
                alpha = min(1.0, max(0.0, float(p_rem[tok])))
                if u_acc < alpha:
                    accepted_child = int(child)
                    break
                p_rem[tok] = 0.0
                res_sum = float(np.sum(p_rem))
                if res_sum <= 1e-15:
                    accepted_child = int(child)
                    break
                p_rem /= res_sum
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
                    accepted_child = int(child)
                    break
                res = np.maximum(0.0, p_rem - q_cond)
                res_sum = float(np.sum(res))
                if res_sum <= 1e-15:
                    accepted_child = int(child)
                    break
                p_rem = res / res_sum

        if accepted_child is None:
            replacement = _sample_categorical_np(p_rem, _next_u())
            acc_t = tuple(accepted_tokens)
            acc_n = tuple(accepted_nodes)
            return TreeVerifySampleResult(
                accepted_tokens=acc_t,
                accepted_nodes=acc_n,
                bonus_token=replacement,
                emitted_tokens=acc_t + (replacement,),
                terminal_node=cur,
                retained_mask_u32=retained_path_mask_u32(acc_n),
            )

        accepted_tokens.append(int(token_ids[accepted_child]))
        accepted_nodes.append(accepted_child)
        cur = accepted_child


def geometric_target_probs_np(
    p: float,
    vocab_size: int = 32,
    *,
    truncate_renorm: bool = False,
) -> np.ndarray:
    """Construct rank-ordered geometric target distribution ``q(r) = p (1 - p)^r``.

    When ``truncate_renorm=False`` (default), folds the remaining tail mass
    ``(1 - p)^(vocab_size - 1)`` into the final bucket so every rank
    ``0 <= r < vocab_size - 1`` carries the exact infinite-support mass
    ``p (1 - p)^r``. When ``truncate_renorm=True``, truncates and renormalizes.
    """

    pf = float(p)
    v = int(vocab_size)
    if not (0.0 < pf < 1.0):
        raise ValueError(f"p must be in (0, 1), got {pf}")
    if v < 2:
        raise ValueError(f"vocab_size must be >= 2, got {v}")
    ranks = np.arange(v, dtype=np.float64)
    q = pf * np.power(1.0 - pf, ranks)
    if truncate_renorm:
        q /= float(np.sum(q))
    else:
        q[-1] = max(0.0, 1.0 - float(np.sum(q[:-1])))
    return q


def build_optimal_geometric_tree(
    p: float,
    budget: int,
    *,
    max_depth: int = MAX_TREE_DEPTH,
    vocab_size: int = 32,
    anchor_token: int = 0,
    truncate_renorm: bool = False,
) -> tuple[DraftTree, np.ndarray]:
    """Build the maximum-expected-acceptance deterministic tree for geometric ``q(r)``.

    Expands one candidate edge at a time via a max-heap over cumulative reach
    probability ``P(reach parent) * q(rank)``, which maximizes
    ``E[tokens/round] = sum_n P(reach n)`` globally over all trees of size
    ``budget`` and depth ``<= max_depth``.

    Returns ``(tree, node_log_probs)`` where ``node_log_probs`` has shape
    ``[tree.size] float64``.
    """

    eff_budget = int(budget)
    eff_max_depth = int(max_depth)
    if eff_budget < 1 or eff_budget > SUPPORTED_TREE_BUDGETS[-1]:
        raise ValueError(
            f"budget must be in [1, {SUPPORTED_TREE_BUDGETS[-1]}], got {eff_budget}"
        )
    if eff_max_depth < 1 or eff_max_depth > MAX_TREE_DEPTH:
        raise ValueError(
            f"max_depth must be in [1, {MAX_TREE_DEPTH}], got {eff_max_depth}"
        )

    q = geometric_target_probs_np(p, vocab_size=vocab_size, truncate_renorm=truncate_renorm)
    log_q = np.log(np.maximum(q, 1e-300))

    tokens: list[int] = [int(anchor_token)]
    parents: list[int] = [-1]
    depths: list[int] = [0]
    node_log_probs: list[float] = [0.0]

    # Heap entries: (-log_reach_prob, parent_idx, child_rank)
    heap: list[tuple[float, int, int]] = [(-float(log_q[0]), 0, 0)]

    while heap and len(tokens) < eff_budget:
        neg_lp, parent, rank = heapq.heappop(heap)
        child_idx = len(tokens)
        child_depth = depths[parent] + 1
        child_lp = -neg_lp
        tokens.append(rank)
        parents.append(parent)
        depths.append(child_depth)
        node_log_probs.append(child_lp)

        # Push next sibling rank under the same parent.
        if rank + 1 < vocab_size and q[rank + 1] > 0.0:
            sib_lp = node_log_probs[parent] + float(log_q[rank + 1])
            heapq.heappush(heap, (-sib_lp, parent, rank + 1))

        # Push rank-0 child under the newly added node if depth allows.
        if child_depth < eff_max_depth:
            first_lp = child_lp + float(log_q[0])
            heapq.heappush(heap, (-first_lp, child_idx, 0))

    tree = DraftTree.from_parents(
        tokens,
        parents,
        node_is_deterministic=[True] * len(tokens),
        budget=eff_budget,
        max_depth=eff_max_depth,
    )
    return tree, np.asarray(node_log_probs, dtype=np.float64)


def expected_linear_tokens_per_round(p: float, draft_tokens: int) -> float:
    """Exact expected tokens/round for a linear chain with ``draft_tokens`` drafts.

    With 1 anchor root and ``M = draft_tokens`` draft tokens (total verify
    width ``M + 1``), returns ``sum_{i=0}^{M} p^i = (1 - p^(M+1)) / (1 - p)``.
    """

    pf = float(p)
    m = int(draft_tokens)
    if not (0.0 <= pf <= 1.0):
        raise ValueError(f"p must be in [0, 1], got {pf}")
    if m < 0:
        raise ValueError(f"draft_tokens must be >= 0, got {m}")
    if pf == 1.0:
        return float(m + 1)
    return float((1.0 - pf ** (m + 1)) / (1.0 - pf))


def expected_tree_tokens_per_round(
    tree_or_layout: TreeVerifyLayout | DraftTree,
    target_probs: np.ndarray,
) -> float:
    """Exact ``E[tokens/round] = sum_n P(reach n)`` for a deterministic distinct-sibling tree.

    Accepts either stationary ``[V]`` or per-node ``[N, V]`` normalized target
    probabilities. Root contributes ``P(reach 0) = 1.0`` (the mandatory
    correction or bonus token), and each active non-root node contributes its
    exact cumulative acceptance probability along its ancestor path.
    """

    layout = _as_layout(tree_or_layout)
    arr = np.asarray(target_probs, dtype=np.float64)
    stationary = arr.ndim == 1
    if not stationary and (arr.ndim != 2 or arr.shape[0] < layout.active_nodes):
        raise ValueError(
            f"target_probs must have shape [V] or [>={layout.active_nodes}, V], got {arr.shape}"
        )

    reach = np.zeros((layout.active_nodes,), dtype=np.float64)
    reach[0] = 1.0
    for d in range(1, layout.max_depth + 1):
        lo = int(layout.wave_offsets[d])
        hi = int(layout.wave_offsets[d + 1])
        for node in layout.topo_order[lo:hi]:
            u_node = int(node)
            parent = int(layout.parent_idx[u_node])
            tok = int(layout.token_ids[u_node])
            row = arr if stationary else arr[parent]
            if 0 <= tok < row.shape[0]:
                reach[u_node] = reach[parent] * float(row[tok])
    return float(np.sum(reach))


def _chi2_survival_prob(chi2_stat: float, dof: int) -> float:
    """Upper-tail survival probability ``P(Chi2_dof >= chi2_stat)`` via regularized gamma."""

    if dof <= 0:
        return 1.0
    if chi2_stat <= 0.0:
        return 1.0
    a = 0.5 * float(dof)
    x = 0.5 * float(chi2_stat)
    log_pref = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        # Series for P(a, x), return Q(a, x) = 1 - P(a, x).
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(400):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-13:
                break
        p_lower = total * math.exp(log_pref)
        return float(min(1.0, max(0.0, 1.0 - p_lower)))

    # Lentz continued fraction for Q(a, x).
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / max(abs(b), tiny)
    h = d
    for i in range(1, 400):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-13:
            break
    return float(min(1.0, max(0.0, math.exp(log_pref) * h)))


@dataclass(frozen=True)
class MarginalFitStats:
    """Empirical vs target marginal goodness-of-fit diagnostics."""

    total_draws: int
    tvd: float
    max_abs_err: float
    chi2: float
    dof: int
    chi2_per_dof: float
    p_value: float


def evaluate_marginal_fit_np(
    counts: np.ndarray,
    target_probs: np.ndarray,
    *,
    min_expected: float = 5.0,
) -> MarginalFitStats:
    """Compute exact TVD, max-abs error, and tail-pooled Pearson chi-square."""

    obs = np.asarray(counts, dtype=np.float64).reshape(-1)
    probs = _normalize_prob_row_fast(np.asarray(target_probs, dtype=np.float64).reshape(-1))
    if obs.shape != probs.shape:
        raise ValueError(f"counts shape {obs.shape} != target_probs shape {probs.shape}")
    total = float(np.sum(obs))
    if total <= 0.0:
        raise ValueError("counts must sum to a positive number of draws")

    emp = obs / total
    diff = np.abs(emp - probs)
    tvd = 0.5 * float(np.sum(diff))
    max_abs = float(np.max(diff))

    expected = probs * total
    keep = expected >= float(min_expected)
    pooled_obs = list(obs[keep].tolist())
    pooled_exp = list(expected[keep].tolist())
    tail_exp = float(np.sum(expected[~keep]))
    tail_obs = float(np.sum(obs[~keep]))
    if tail_exp > 0.0:
        if tail_exp < float(min_expected) and pooled_exp:
            pooled_obs[-1] += tail_obs
            pooled_exp[-1] += tail_exp
        else:
            pooled_obs.append(tail_obs)
            pooled_exp.append(tail_exp)

    po = np.asarray(pooled_obs, dtype=np.float64)
    pe = np.asarray(pooled_exp, dtype=np.float64)
    chi2 = float(np.sum(np.square(po - pe) / pe))
    dof = max(1, int(po.shape[0]) - 1)
    return MarginalFitStats(
        total_draws=int(round(total)),
        tvd=tvd,
        max_abs_err=max_abs,
        chi2=chi2,
        dof=dof,
        chi2_per_dof=chi2 / float(dof),
        p_value=_chi2_survival_prob(chi2, dof),
    )


# ---------------------------------------------------------------------------
# 4. Top-likelihood tree node n-gram row IDs (deduplicated SSD prefetch)
# ---------------------------------------------------------------------------


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    for d in range(3, math.isqrt(v) + 1, 2):
        if v % d == 0:
            return False
    return True


def _build_qwen4_multipliers(vocab: int, ngram_size: int, ple_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    half_bound = max(1, (max_long // max(int(vocab), 1)) // 2)
    base_seed = int(seed) + _PRIME_1 * int(ple_index)
    out: list[int] = []
    for i in range(int(ngram_size)):
        v = (base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64
        out.append(2 * (_splitmix64(v) % half_bound) + 1)
    return out


def _build_qwen4_head_layout(base: int, heads: int, ple_index: int) -> tuple[list[int], list[int]]:
    sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    prime = int(base) - 1
    start_h = int(ple_index) * int(heads)
    for h in range(start_h + int(heads)):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        if h >= start_h:
            sizes.append(prime)
            offsets.append(total)
            total += prime
    return sizes, offsets


@dataclass(frozen=True)
class NgramHashSpec:
    """Exact Qwen4 hashed n-gram table parameters for tree prefetch planning."""

    multipliers: np.ndarray  # [ngram_size] int64
    head_vocab_sizes: np.ndarray  # [num_heads] int64
    head_offsets: np.ndarray  # [num_heads] int64
    eos_id: int
    ngram_size: int
    heads_per_ngram: int

    def __post_init__(self) -> None:
        ng = int(self.ngram_size)
        hpn = int(self.heads_per_ngram)
        if ng < 2:
            raise ValueError(f"ngram_size must be >= 2, got {ng}")
        if hpn < 1:
            raise ValueError(f"heads_per_ngram must be >= 1, got {hpn}")
        total_heads = (ng - 1) * hpn
        mult = _freeze_array(np.asarray(self.multipliers, dtype=np.int64).reshape(-1))
        sizes = _freeze_array(np.asarray(self.head_vocab_sizes, dtype=np.int64).reshape(-1))
        offs = _freeze_array(np.asarray(self.head_offsets, dtype=np.int64).reshape(-1))
        if mult.shape != (ng,):
            raise ValueError(f"multipliers shape {mult.shape} != ({ng},)")
        if sizes.shape != (total_heads,) or offs.shape != (total_heads,):
            raise ValueError(
                f"head_vocab_sizes/offsets must have shape ({total_heads},), "
                f"got {sizes.shape} and {offs.shape}"
            )
        if np.any(sizes <= 0):
            raise ValueError("head_vocab_sizes entries must be strictly positive")
        object.__setattr__(self, "multipliers", mult)
        object.__setattr__(self, "head_vocab_sizes", sizes)
        object.__setattr__(self, "head_offsets", offs)

    @property
    def num_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @classmethod
    def for_qwen4_layer(
        cls,
        vocab_size: int,
        *,
        ple_index: int = 0,
        ngram_size: int = 3,
        heads_per_ngram: int = 8,
        vocab_size_base: int = 20_000_000,
        eos_id: int = 0,
        seed: int = 1234,
    ) -> "NgramHashSpec":
        """Build default hash spec matching Qwen4's ``NGramEmbedding`` buffer layout."""

        num_heads = (int(ngram_size) - 1) * int(heads_per_ngram)
        mult = _build_qwen4_multipliers(vocab_size, ngram_size, ple_index, seed)
        sizes, offs = _build_qwen4_head_layout(vocab_size_base, num_heads, ple_index)
        return cls(
            multipliers=np.asarray(mult, dtype=np.int64),
            head_vocab_sizes=np.asarray(sizes, dtype=np.int64),
            head_offsets=np.asarray(offs, dtype=np.int64),
            eos_id=int(eos_id),
            ngram_size=int(ngram_size),
            heads_per_ngram=int(heads_per_ngram),
        )


def compute_node_log_probs_np(
    tree_or_layout: TreeVerifyLayout | DraftTree,
    step_probs_or_log_probs: np.ndarray,
    *,
    is_log_probs: bool = False,
) -> np.ndarray:
    """Compute cumulative root-to-node log-probabilities ``[B] float64`` for draft trees."""

    layout = _as_layout(tree_or_layout)
    arr = np.asarray(step_probs_or_log_probs, dtype=np.float64)
    stationary = arr.ndim == 1
    if not stationary and (arr.ndim != 2 or arr.shape[0] < layout.active_nodes):
        raise ValueError(
            f"step_probs_or_log_probs must be [V] or [>={layout.active_nodes}, V], "
            f"got {arr.shape}"
        )
    out = np.full((layout.budget,), -np.inf, dtype=np.float64)
    out[0] = 0.0
    for d in range(1, layout.max_depth + 1):
        lo = int(layout.wave_offsets[d])
        hi = int(layout.wave_offsets[d + 1])
        for node in layout.topo_order[lo:hi]:
            u_node = int(node)
            parent = int(layout.parent_idx[u_node])
            tok = int(layout.token_ids[u_node])
            row = arr if stationary else arr[parent]
            val = float(row[tok])
            step_lp = val if is_log_probs else math.log(max(val, 1e-300))
            out[u_node] = out[parent] + step_lp
    return out


def _node_shifted_tokens(
    layout: TreeVerifyLayout,
    prev_tail: np.ndarray,
    *,
    ngram_size: int,
    eos_id: int,
) -> np.ndarray:
    """Return ``[B, ngram_size] int64`` causal shifted tokens with ``eos_id`` resets.

    Bit-identical to ``qwen4_exp._ngram_rows_np`` run independently on every
    ``prev_tail + path_to(node)`` sequence.
    """

    n_prev = int(prev_tail.shape[0])
    shifted = np.full((layout.budget, ngram_size), int(eos_id), dtype=np.int64)
    for node in range(layout.active_nodes):
        anc_back: list[int] = []
        cur = node
        while cur >= 0 and len(anc_back) < ngram_size:
            anc_back.append(int(layout.token_ids[cur]))
            cur = int(layout.parent_idx[cur])
        # Build window newest-first [t_0, t_{-1}, ..., t_{-(ngram_size-1)}].
        shifted[node, 0] = anc_back[0]
        hit_eos = False
        for s in range(1, ngram_size):
            if hit_eos:
                shifted[node, s] = int(eos_id)
                continue
            if s < len(anc_back):
                tok = anc_back[s]
            else:
                pre_idx = n_prev - 1 - (s - len(anc_back))
                tok = int(prev_tail[pre_idx]) if pre_idx >= 0 else int(eos_id)
            if tok == int(eos_id):
                hit_eos = True
                shifted[node, s] = int(eos_id)
            else:
                shifted[node, s] = tok
    return shifted


def _hash_shifted_rows_np(
    shifted: np.ndarray,
    *,
    active_nodes: int,
    budget: int,
    hash_spec: NgramHashSpec,
) -> np.ndarray:
    rows = np.full((budget, hash_spec.num_heads), -1, dtype=np.int64)
    act_shift = shifted[:active_nodes]
    mult = hash_spec.multipliers
    sizes = hash_spec.head_vocab_sizes
    offs = hash_spec.head_offsets
    hpn = hash_spec.heads_per_ngram

    for ngram in range(2, hash_spec.ngram_size + 1):
        start = (ngram - 2) * hpn
        end = start + hpn
        mixed = act_shift[:, 0] * mult[0]
        for p in range(1, ngram):
            mixed = mixed ^ (act_shift[:, p] * mult[p])
        rows[:active_nodes, start:end] = (mixed[:, None] % sizes[start:end]) + offs[start:end]
    return rows


def compute_tree_node_ngram_rows_np(
    tree_or_layout: TreeVerifyLayout | DraftTree,
    prev_tokens: Sequence[int] | np.ndarray,
    hash_spec: NgramHashSpec,
) -> np.ndarray:
    """Compute exact ``[B, num_heads] int64`` n-gram table row IDs per tree node.

    Padded slots ``active_nodes .. B - 1`` are filled with ``-1``.
    """

    layout = _as_layout(tree_or_layout)
    prev_arr = np.asarray(prev_tokens, dtype=np.int64).reshape(-1)
    ctx_len = hash_spec.ngram_size - 1
    prev_tail = prev_arr[-ctx_len:] if prev_arr.shape[0] > ctx_len else prev_arr

    shifted = _node_shifted_tokens(
        layout,
        prev_tail,
        ngram_size=hash_spec.ngram_size,
        eos_id=hash_spec.eos_id,
    )
    return _hash_shifted_rows_np(
        shifted,
        active_nodes=layout.active_nodes,
        budget=layout.budget,
        hash_spec=hash_spec,
    )


@dataclass(frozen=True)
class TreeNgramPrefetchPlan:
    """Deduplicated, likelihood-prioritized SSD n-gram prefetch plan for a draft tree."""

    selected_nodes: tuple[int, ...]
    node_priorities: np.ndarray  # [B] float64
    node_row_ids: np.ndarray  # [B, num_heads] int64 (-1 on padded)
    node_to_unique_idx: np.ndarray  # [B, num_heads] int32 (-1 on padded/skipped)
    unique_row_ids: np.ndarray  # [U] int64, strictly unique, descending priority
    unique_row_ids_io_order: np.ndarray  # [U] int64, ascending offset order for SSD IO
    unique_row_priority: np.ndarray  # [U] float64
    unique_ngrams: tuple[tuple[int, ...], ...]
    naive_path_lookups: int
    selected_node_lookups: int
    duplicate_reads_saved_vs_paths: int
    duplicate_reads_saved_vs_nodes: int


def plan_tree_ngram_prefetch(
    tree_or_layout: TreeVerifyLayout | DraftTree,
    prev_tokens: Sequence[int] | np.ndarray,
    hash_spec: NgramHashSpec,
    *,
    node_log_probs: Sequence[float] | np.ndarray | None = None,
    top_k_nodes: int | None = None,
    include_ancestors: bool = True,
    max_unique_rows: int | None = None,
) -> TreeNgramPrefetchPlan:
    """Plan exact, zero-duplicate SSD n-gram row prefetches for top-likelihood tree nodes.

    Orders active tree nodes by descending cumulative log-likelihood (defaulting
    to ``-depth[node]`` when ``node_log_probs`` is omitted), optionally selects
    the top ``top_k_nodes`` (closing over shared ancestor chains when
    ``include_ancestors=True``), hashes each node once with exact Qwen4
    ``eos_id`` segment-reset arithmetic, and deduplicates all row IDs across
    shared ancestor paths and convergent/colliding branches.
    """

    layout = _as_layout(tree_or_layout)
    n = layout.active_nodes
    b = layout.budget
    num_heads = hash_spec.num_heads

    priorities = np.full((b,), -np.inf, dtype=np.float64)
    if node_log_probs is None:
        priorities[:n] = -layout.depth[:n].astype(np.float64)
    else:
        lp = np.asarray(node_log_probs, dtype=np.float64).reshape(-1)
        if lp.shape[0] not in (n, b):
            raise ValueError(
                f"node_log_probs length {lp.shape[0]} must match active_nodes ({n}) or budget ({b})"
            )
        if not np.all(np.isfinite(lp[:n])):
            raise ValueError("active node_log_probs must be finite")
        priorities[:n] = lp[:n]

    ranked_all = sorted(range(n), key=lambda idx: (-float(priorities[idx]), int(layout.depth[idx]), idx))
    if top_k_nodes is None:
        chosen_set = set(ranked_all)
    else:
        k_lim = int(top_k_nodes)
        if k_lim < 0:
            raise ValueError(f"top_k_nodes must be >= 0, got {k_lim}")
        seeds = ranked_all[:k_lim]
        chosen_set = set(seeds)
        if include_ancestors:
            for node in seeds:
                cur = int(layout.parent_idx[node])
                while cur >= 0 and cur not in chosen_set:
                    chosen_set.add(cur)
                    cur = int(layout.parent_idx[cur])

    selected_nodes = tuple(idx for idx in ranked_all if idx in chosen_set)

    prev_arr = np.asarray(prev_tokens, dtype=np.int64).reshape(-1)
    ctx_len = hash_spec.ngram_size - 1
    prev_tail = prev_arr[-ctx_len:] if prev_arr.shape[0] > ctx_len else prev_arr
    shifted = _node_shifted_tokens(
        layout,
        prev_tail,
        ngram_size=hash_spec.ngram_size,
        eos_id=hash_spec.eos_id,
    )
    node_row_ids = _hash_shifted_rows_np(
        shifted,
        active_nodes=n,
        budget=b,
        hash_spec=hash_spec,
    )

    if max_unique_rows is not None and int(max_unique_rows) < 0:
        raise ValueError(f"max_unique_rows must be >= 0, got {max_unique_rows}")
    row_cap = None if max_unique_rows is None else int(max_unique_rows)

    row_to_uid: dict[int, int] = {}
    unique_rows: list[int] = []
    unique_prio: list[float] = []
    node_to_unique = np.full((b, num_heads), -1, dtype=np.int32)

    seen_ngrams: set[tuple[int, ...]] = set()
    unique_ngrams: list[tuple[int, ...]] = []

    for node in selected_nodes:
        prio = float(priorities[node])
        for ngram in range(2, hash_spec.ngram_size + 1):
            # Chronological tuple (oldest -> newest ending at node).
            gram = tuple(int(shifted[node, s]) for s in range(ngram - 1, -1, -1))
            if gram not in seen_ngrams:
                seen_ngrams.add(gram)
                unique_ngrams.append(gram)
        for h in range(num_heads):
            rid = int(node_row_ids[node, h])
            uid = row_to_uid.get(rid)
            if uid is None:
                if row_cap is not None and len(unique_rows) >= row_cap:
                    continue
                uid = len(unique_rows)
                row_to_uid[rid] = uid
                unique_rows.append(rid)
                unique_prio.append(prio)
            node_to_unique[node, h] = uid

    # Naive root-to-leaf path lookup count over the selected induced node set.
    selected_leaves = [
        node
        for node in selected_nodes
        if not any(child in chosen_set for child in layout.children_of[node])
    ]
    naive_node_visits = 0
    naive_prefetched_hits = 0
    per_node_hits = np.sum(node_to_unique[:n] >= 0, axis=1, dtype=np.int64)
    for leaf in selected_leaves:
        for anc in layout.path_to(leaf):
            if anc in chosen_set:
                naive_node_visits += 1
                naive_prefetched_hits += int(per_node_hits[anc])
    naive_path_lookups = naive_node_visits * num_heads
    selected_node_lookups = len(selected_nodes) * num_heads
    prefetched_node_lookups = int(np.sum(per_node_hits))
    u_count = len(unique_rows)

    unique_arr = np.asarray(unique_rows, dtype=np.int64)
    io_order = np.sort(unique_arr) if u_count > 0 else np.empty((0,), dtype=np.int64)
    prio_arr = np.asarray(unique_prio, dtype=np.float64)

    return TreeNgramPrefetchPlan(
        selected_nodes=selected_nodes,
        node_priorities=_freeze_array(priorities),
        node_row_ids=_freeze_array(node_row_ids),
        node_to_unique_idx=_freeze_array(node_to_unique),
        unique_row_ids=_freeze_array(unique_arr),
        unique_row_ids_io_order=_freeze_array(io_order),
        unique_row_priority=_freeze_array(prio_arr),
        unique_ngrams=tuple(unique_ngrams),
        naive_path_lookups=naive_path_lookups,
        selected_node_lookups=selected_node_lookups,
        duplicate_reads_saved_vs_paths=max(0, naive_prefetched_hits - u_count),
        duplicate_reads_saved_vs_nodes=max(0, prefetched_node_lookups - u_count),
    )


__all__ = [
    "ConvTreeWaveResult",
    "GDNTreeWaveResult",
    "MarginalFitStats",
    "MetalCompileReceipt",
    "NgramHashSpec",
    "QSACompactPlan",
    "STATIC_WAVE_OFFSET_LEN",
    "SUPPORTED_TREE_BUDGETS",
    "TREE_VERIFY_METAL_SOURCE",
    "TreeNgramPrefetchPlan",
    "TreeVerifyLayout",
    "TreeVerifySampleResult",
    "build_optimal_geometric_tree",
    "build_qsa_compact_plan",
    "build_tree_verify_layout",
    "compile_tree_verify_metal_offline",
    "compute_node_log_probs_np",
    "compute_tree_node_ngram_rows_np",
    "conv_commit_accepted_state_mx",
    "conv_commit_accepted_state_np",
    "conv_gather_ancestor_windows_np",
    "conv_gather_committed_tail_np",
    "conv_tree_wave_step_mx",
    "conv_tree_wave_step_np",
    "evaluate_marginal_fit_np",
    "expected_linear_tokens_per_round",
    "expected_tree_tokens_per_round",
    "gdn_commit_accepted_state_mx",
    "gdn_commit_accepted_state_np",
    "gdn_tree_wave_step_mx",
    "gdn_tree_wave_step_np",
    "geometric_target_probs_np",
    "plan_tree_ngram_prefetch",
    "qsa_compact_kv_slots_mx",
    "qsa_compact_kv_slots_np",
    "select_static_budget",
    "validate_accepted_path",
    "verify_tree_path_exact_np",
]
