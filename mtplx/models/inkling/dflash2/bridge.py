"""Self-contained Inkling target integration bridge for DFlash2 speculative tree decode.

Provides:
1. Tree-aware Inkling target primitives:
   - ``tree_relative_bias``: relative attention bias with ancestor-bitmask visibility and
     per-node chronological distances ``depth[r] - depth[j]``.
   - ``tree_short_conv``: causal static/dynamic short convolution along each node's exact
     tree-ancestor chain (matching serial 1-token-at-a-time AR bit-for-bit on every path!).
   - ``compact_tree_kv_and_conv``: compacts accepted ``path_rows`` into contiguous KV slots
     and updates each visit's 4 convolution tails to the exact accepted path tail.
2. ``DFlash2Bridge``: clean adapter that drives draft -> tree build -> copy splice ->
   context-aware adaptive width sizing -> target tree verify -> lossless verification ->
   KV/conv/ContextKv commit, with minimal ~20-line hooks into ``runtime.py`` / ``model.py``
   / ``generation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Sequence

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache, RotatingKVCache
import numpy as np

from .config import DFlash2Config, resolve_dflash2_dir
from .model import ContextKv, DFlash2Drafter
from .tree import (
    AdaptiveTreeBudget,
    CandidateLattice,
    DraftTree,
    TreeCalib,
    TreeVerificationResult,
    build_draft_tree,
    splice_copy_chain,
    verify_tree,
)


# ---------------------------------------------------------------------------
# Tree-Aware Target Attention, Short Convolution & Cache Compaction
# ---------------------------------------------------------------------------


def tree_relative_bias(
    profiles: mx.array,
    sink: mx.array,
    ctx_len: int,
    tree: DraftTree,
    window: int,
) -> mx.array:
    """Build exact relative attention bias ``[B, H, W, ctx_len + W + 1]`` for a verify tree.

    Args:
        profiles: ``[B, W, H, extent]`` relative bias profiles for the ``W`` tree queries.
        sink: ``[B, W, H]`` per-query sink logits.
        ctx_len: number of pre-anchor committed keys currently in the KV cache.
        tree: preorder ``DraftTree`` of width ``W``.
        window: sliding window size (``0`` for global attention).
    """
    bsz, rows, heads, extent = profiles.shape
    if rows != tree.width:
        raise ValueError(f"profiles rows ({rows}) != tree.width ({tree.width})")
    dtype = profiles.dtype
    neg_inf = mx.array(-float("inf"), dtype=dtype)
    zero = mx.array(0.0, dtype=dtype)

    # Chronological distances for committed context keys [0 .. ctx_len - 1]
    # and tree keys [ctx_len .. ctx_len + W - 1].
    w = tree.width
    total_keys = int(ctx_len) + w
    dist_np = np.full((w, total_keys), -1, dtype=np.int32)
    valid_np = np.zeros((w, total_keys), dtype=bool)

    if ctx_len > 0:
        c_idx = np.arange(ctx_len, dtype=np.int32)[None, :]
        d_ctx = (ctx_len - c_idx) + tree.depths[:, None]
        dist_np[:, :ctx_len] = d_ctx
        valid_np[:, :ctx_len] = (d_ctx < window) if window > 0 else True

    for r in range(w):
        bits = int(tree.ancestor_masks[r])
        dr = int(tree.depths[r])
        for j in range(w):
            if (bits >> j) & 1:
                dj = dr - int(tree.depths[j])
                dist_np[r, ctx_len + j] = dj
                if window <= 0 or dj < window:
                    valid_np[r, ctx_len + j] = True

    dist_mx = mx.array(dist_np, dtype=mx.int32)
    valid_mx = mx.array(valid_np, dtype=mx.bool_)
    clipped = mx.clip(dist_mx, 0, extent - 1)[None, None, :, :]
    vals = mx.take_along_axis(profiles.transpose(0, 2, 1, 3), clipped, axis=-1)
    vals = mx.where(dist_mx[None, None, :, :] >= extent, zero, vals)
    key_bias = mx.where(valid_mx[None, None, :, :], vals, neg_inf)
    sink_col = sink.transpose(0, 2, 1)[..., None]
    return mx.concatenate([key_bias, sink_col], axis=-1)


def tree_short_conv(
    x: mx.array,
    prev_tail: mx.array | None,
    weight: mx.array,
    tree: DraftTree,
    *,
    dynamic_weight: mx.array | None = None,
    drive: mx.array | None = None,
    add: mx.array | None = None,
    out_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array]:
    """Run Inkling's causal short convolution along exact tree-ancestor paths.

    Matches serial 1-token-at-a-time ``Convolution`` along every root-to-leaf path in
    ``tree``. Returns ``(conv_out, combined_history)`` where ``combined_history`` has shape
    ``[B, (size - 1) + W, C]`` so ``compact_tree_kv_and_conv`` can extract the exact
    ``(size - 1)`` conv tail along the winning ``path_rows`` after verification.
    """
    bsz, width, channels = x.shape
    if width != tree.width:
        raise ValueError(f"x width ({width}) != tree.width ({tree.width})")
    size = int(weight.shape[0])
    keep = size - 1
    xf = x.astype(mx.float32)
    if prev_tail is None:
        prev = mx.zeros((bsz, keep, channels), dtype=mx.float32)
    else:
        prev = prev_tail.astype(mx.float32)
    # Combined table: [0 .. keep-1] = committed tail; [keep .. keep+W-1] = tree rows 0..W-1.
    history = mx.concatenate([prev, xf], axis=1)
    anc = tree.conv_ancestor_indices(size)  # [W, size]: >=0 tree row, <0 offset into prev
    # Map anc to indices inside ``history``:
    #   anc >= 0 -> keep + anc
    #   anc < 0  -> keep + anc (since -1 -> keep-1, -2 -> keep-2, ..., -keep -> 0)
    hist_idx = np.clip(keep + anc, 0, keep + width - 1).astype(np.int32)

    if dynamic_weight is None:
        # Static depthwise conv: weighted[r] = sum_{lag=0..size-1} weight[lag] * history[hist_idx[r, lag]]
        # Note: in stock Inkling Convolution, conv1d applies weight[size - 1 - lag] to lag `lag`,
        # wait — verify: stock `conv1d(history, weight.T[:, :, None])` multiplies history[t - (size-1) + p]
        # by weight[p], so lag=0 (current token, p=size-1) uses weight[size-1] and lag=k uses weight[size-1-k]!
        weighted = mx.zeros((bsz, width, channels), dtype=mx.float32)
        for lag in range(size):
            rows_lag = history[:, mx.array(hist_idx[:, lag]), :]
            coeff = weight[size - 1 - lag].astype(mx.float32)
            weighted = weighted + rows_lag * coeff[None, None, :]
        divisor = math.sqrt(size + 1)
    else:
        if drive is None:
            raise ValueError("Dynamic short convolution requires drive tensor")
        change = (
            drive.astype(mx.float32) @ dynamic_weight.astype(mx.float32).T
            if isinstance(dynamic_weight, mx.array)
            else dynamic_weight.product(drive).astype(mx.float32)
        )
        heads = int(change.shape[-1]) // size
        head_ch = channels // heads
        change = change.reshape(bsz, width, heads, size)
        weighted = mx.zeros((bsz, width, heads, head_ch), dtype=mx.float32)
        for lag in range(size):
            rows_lag = history[:, mx.array(hist_idx[:, lag]), :].reshape(
                bsz, width, heads, head_ch
            )
            coeff = weight[lag].astype(mx.float32).reshape(heads, head_ch) + change[..., lag, None]
            weighted = weighted + rows_lag * coeff
        weighted = weighted.reshape(bsz, width, channels)
        divisor = math.sqrt(2 * size + 1)

    out = ((xf + weighted) / divisor).astype(x.dtype)
    if out_dtype is not None:
        joined = out.astype(mx.float32)
        if add is not None:
            joined = joined + add.astype(mx.float32)
        out = joined.astype(out_dtype)
    return out, history


def compact_tree_kv_and_conv(
    target_cache: list[Any],
    conv_histories: list[dict[int, mx.array]],
    path_rows: Sequence[int],
    tree_width: int,
) -> None:
    """Compact target KV caches and 4 short-conv tails per visit onto ``path_rows``.

    After verifying ``tree_width`` tree rows appended after ``ctx_len`` committed rows,
    keeps ONLY the ``len(path_rows)`` winning path rows in consecutive chronological slots
    and restores each visit's 4 conv tails to the exact trailing ``(size - 1)`` elements
    along ``[prev_tail..., path_rows[0], ..., path_rows[-1]]``.
    """
    rows = [int(r) for r in path_rows]
    kept = len(rows)
    total = int(tree_width)
    if kept < 1 or kept > total:
        raise ValueError(f"Invalid kept count {kept} for tree_width {total}")

    num_visits = len(conv_histories)
    for visit in range(num_visits):
        kv = target_cache[2 * visit]
        conv = target_cache[2 * visit + 1]
        if isinstance(kv, RotatingKVCache):
            # Multi-row verify appended ``total`` rows onto chronological buffer.
            # Extract pre-anchor window + chosen path rows in chronological order.
            full_k = kv._temporal_order(kv.keys)
            full_v = kv._temporal_order(kv.values)
            cur_len = int(full_k.shape[2])
            pre_len = cur_len - total
            pre_k = full_k[:, :, :pre_len, :]
            pre_v = full_v[:, :, :pre_len, :]
            idx = mx.array([pre_len + r for r in rows], dtype=mx.int32)
            sel_k = full_k[:, :, idx, :]
            sel_v = full_v[:, :, idx, :]
            merged_k = mx.concatenate([pre_k, sel_k], axis=2)
            merged_v = mx.concatenate([pre_v, sel_v], axis=2)
            if int(merged_k.shape[2]) > kv.max_size:
                merged_k = merged_k[:, :, -kv.max_size :, :]
                merged_v = merged_v[:, :, -kv.max_size :, :]
            kv.keys = mx.contiguous(merged_k)
            kv.values = mx.contiguous(merged_v)
            kv.offset = kv.offset - (total - kept)
            kv._idx = int(kv.keys.shape[2])
        elif isinstance(kv, KVCache):
            pre_len = int(kv.offset) - total
            if rows != list(range(kept)):
                idx = mx.array([pre_len + r for r in rows], dtype=mx.int32)
                kv.keys[:, :, pre_len : pre_len + kept, :] = kv.keys[:, :, idx, :]
                kv.values[:, :, pre_len : pre_len + kept, :] = kv.values[:, :, idx, :]
            kv.trim(total - kept)

        for slot, history in conv_histories[visit].items():
            # history has shape [B, keep_tail + total, C]
            keep_tail = int(history.shape[1]) - total
            if keep_tail <= 0:
                continue
            # Last ``keep_tail`` entries of [history[:, :keep_tail], history[:, keep_tail + path_rows]]
            seq_indices = list(range(keep_tail)) + [keep_tail + r for r in rows]
            tail_idx = mx.array(seq_indices[-keep_tail:], dtype=mx.int32)
            conv[slot] = mx.contiguous(history[:, tail_idx, :])


# ---------------------------------------------------------------------------
# High-Level Adapter Interface (DFlash2Bridge)
# ---------------------------------------------------------------------------


@dataclass
class DFlash2RoundOutput:
    """Telemetry and token output for one DFlash2 speculative tree round."""

    emitted_tokens: list[int]
    accepted_drafts: int
    tree_width: int
    proposed_nodes: int
    kept_rows: int
    stopped: bool
    copy_spliced: bool
    path_rows: list[int]
    draft_s: float = 0.0
    verify_forward_s: float = 0.0
    verify_s: float = 0.0
    last_logits: mx.array | None = None
    kept_captures: list[mx.array] | None = None


class DFlash2Bridge:
    """Self-contained runtime adapter connecting ``DFlash2Drafter`` to Inkling's decode loop.

    Keeps all DFlash2 state (``DFlash2Drafter``, ``TreeCalib``, ``AdaptiveTreeBudget``)
    isolated inside ``mtplx/models/inkling/dflash2/`` so wiring into ``runtime.py`` and
    ``generation.py`` requires only a ~20-line hook.
    """

    def __init__(
        self,
        drafter: DFlash2Drafter,
        *,
        max_tree_width: int = 16,
        max_children: int = 4,
        nax: bool = True,
        budget: AdaptiveTreeBudget | None = None,
        calib: TreeCalib | None = None,
    ):
        self.drafter = drafter
        self.max_tree_width = int(max_tree_width)
        self.max_children = int(max_children)
        self.calib = calib if calib is not None else TreeCalib()
        if budget is not None:
            self.budget = budget
        else:
            from . import fast_verify as _fv

            self.budget = AdaptiveTreeBudget(
                max_width=self.max_tree_width,
                nax=nax,
                long_global_tiled=bool(_fv.long_global_tiled_enabled()),
            )
        self.capture_ids: tuple[int, ...] = drafter.target_layer_ids

    @classmethod
    def attach_from_dir(
        cls,
        target_text_config: dict[str, Any],
        model_dir: str | Path | None = None,
        *,
        explicit_path: str | Path | None = None,
        allow_hf_cache: bool = False,
        quant_bits: int | None = None,
        target_unembed: Any = None,
        nax: bool = True,
    ) -> DFlash2Bridge | None:
        """Auto-detect and load a compatible DFlash2 sidecar, or return ``None`` if absent."""
        sidecar_dir = resolve_dflash2_dir(
            model_dir,
            explicit_path=explicit_path,
            allow_hf_cache=allow_hf_cache,
        )
        if sidecar_dir is None:
            return None
        drafter = DFlash2Drafter.from_pretrained(
            sidecar_dir,
            target_text_config=target_text_config,
            quant_bits=quant_bits,
            target_unembed=target_unembed,
        )
        return cls(drafter, nax=nax)

    def make_context(self, *, dtype: mx.Dtype | None = None) -> ContextKv:
        return self.drafter.make_cache(dtype=dtype)

    def observe_committed(
        self,
        captures: Sequence[mx.array],
        ctx: ContextKv,
        *,
        first_pos: int | None = None,
        record_undo: bool = True,
    ) -> None:
        """Ingest committed target taps ``[5, 23, 41, final_norm]`` into ``ContextKv``."""
        self.drafter.observe(list(captures), ctx, first_pos=first_pos, record_undo=record_undo)

    def step(
        self,
        *,
        target_verify_fn: Callable[[DraftTree], tuple[mx.array, Sequence[mx.array], Callable[[Sequence[int]], None]]],
        embed_fn: Callable[[mx.array], mx.array],
        target_unembed: Any,
        anchor_id: int,
        ctx: ContextKv,
        context_len: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        copy_ids: Sequence[int] | None = None,
        stop_token_ids: Iterable[int] = (),
        remaining: int | None = None,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        edge_weight: float = 1.0,
        use_metal: bool = True,
    ) -> DFlash2RoundOutput:
        """Execute one complete lossless DFlash2 tree speculative decode round.

        ``target_verify_fn(tree)`` must run the Inkling target trunk over ``tree`` (using
        ``tree.tokens``, ``tree.ancestor_masks``, ``tree.depths``, ``tree.parents``) and return:
          - ``target_logits``: ``[W, vocab]`` float/bf16 logits for the ``W`` tree nodes.
          - ``captures``: 4 target tap tensors ``[1, W, H]`` for visits ``[5, 23, 41, final_norm]``.
          - ``commit_target_fn(path_rows)``: callback that compacts target KV and conv tails to
            ``path_rows``.
        """
        if float(presence_penalty or 0.0) != 0.0 or float(frequency_penalty or 0.0) != 0.0:
            raise ValueError(
                "DFlash2Bridge.step does not apply presence_penalty/frequency_penalty; "
                "route count-penalized requests through the exact count-aware sampler path"
            )
        if remaining is not None and int(remaining) <= 0:
            return DFlash2RoundOutput([], 0, 0, 0, 0, False, False, [])
        # Instantiate ONE generator per step when rng is omitted so proposal draws and
        # verification acceptance draws are strictly independent.
        if rng is None:
            rng = np.random.default_rng(seed)

        t_draft_start = perf_counter()
        # 1. Bypass the 5-layer drafter completely when W=1 is already predetermined
        #    (last remaining token, exponential stall cooldown without copy rescue, or ctx cap <= 1).
        if self.budget.try_bypass_draft(
            int(context_len),
            remaining=remaining,
            copy_active=bool(copy_ids),
        ):
            active_tree = DraftTree(
                tokens=np.array([int(anchor_id)], dtype=np.int32),
                parents=np.array([-1], dtype=np.int32),
                depths=np.array([0], dtype=np.int32),
                ancestor_masks=np.array([1], dtype=np.uint32),
                children_of=[[]],
                node_q_cond=np.array([1.0], dtype=np.float32),
                node_cal_prob=np.array([1.0], dtype=np.float32),
                node_is_copy=np.array([False], dtype=bool),
                is_stochastic=False,
            )
            copy_spliced = False
        else:
            # 1b. Parallel 5-layer draft forward + selector candidate lattice.
            raw_lat = self.drafter.draft_lattice(
                embed_fn,
                target_unembed,
                int(anchor_id),
                ctx,
                anchor_pos=ctx.logical_len,
                edge_weight=edge_weight,
                use_metal=use_metal,
            )
            lattice = CandidateLattice.from_mlx(raw_lat, anchor_id=int(anchor_id))

            # 2. Choose context-aware adaptive tree budget BEFORE drawing stochastic children
            #    (using deterministic expected preview tree so width selection NEVER conditions
            #    on realized stochastic draft draws — preserving 100% lossless exactness!).
            preview_tree = build_draft_tree(
                lattice,
                max_width=self.max_tree_width,
                max_children=self.max_children,
                temperature=0.0,
                calib=self.calib,
            )
            copy_spliced = False
            if copy_ids:
                # Allow temporary room above max_tree_width so best_first_prune(chosen_w)
                # competes the high-confidence copy chain directly against DFlash2 branches!
                splice_cap = min(32, preview_tree.width + len(copy_ids))
                preview_tree = splice_copy_chain(
                    preview_tree, copy_ids, max_width=splice_cap, calib=self.calib
                )
                copy_spliced = preview_tree.has_copy_nodes

            chosen_w = self.budget.choose_width(
                preview_tree,
                context_len=int(context_len),
                remaining=remaining,
                copy_active=copy_spliced,
                draft_already_ran=True,
            )

            # 3. Build active verify tree at the chosen width (greedy prunes in best-first order;
            #    sampled draws unbiased without-replacement children within chosen_w).
            if float(temperature) <= 0.0 or chosen_w <= 1:
                active_tree = preview_tree.best_first_prune(chosen_w)
                copy_spliced = active_tree.has_copy_nodes
            else:
                copy_reserve = (
                    min(len(copy_ids), max(1, chosen_w // 2))
                    if (copy_ids and chosen_w > 1)
                    else 0
                )
                active_tree = build_draft_tree(
                    lattice,
                    max_width=max(1, chosen_w - copy_reserve),
                    max_children=self.max_children,
                    temperature=temperature,
                    calib=self.calib,
                    rng=rng,
                    seed=None,
                )
                if copy_ids:
                    active_tree = splice_copy_chain(
                        active_tree, copy_ids, max_width=chosen_w, calib=self.calib
                    )
                copy_spliced = active_tree.has_copy_nodes
        t_verify_start = perf_counter()

        # 4. Target verifies all W* tree rows in one parallel forward.
        target_logits, captures, commit_target_fn = target_verify_fn(active_tree)
        t_verify_fwd_done = perf_counter()

        # 5. 100% mathematically lossless greedy or multi-child without-replacement verification.
        ver: TreeVerificationResult = verify_tree(
            active_tree,
            target_logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            stop_token_ids=stop_token_ids,
            remaining=remaining,
            rng=rng,
            seed=None,
        )

        # 6. Commit ONLY the accepted path rows into target KV/conv AND DFlash2 ContextKv.
        # Chain commit + observe lazily without a blocking mx.eval sync so GPU work overlaps
        # with calibration, streaming, and next-round Python tree preparation.
        commit_target_fn(ver.path_rows)
        kept_n = len(ver.path_rows)
        if ver.path_rows == list(range(kept_n)):
            kept_captures = [cap[:, :kept_n, :] for cap in captures]
        else:
            kept_idx = mx.array(ver.path_rows, dtype=mx.int32)
            kept_captures = [cap[:, kept_idx, :] for cap in captures]
        self.observe_committed(
            kept_captures, ctx, first_pos=ctx.logical_len, record_undo=False
        )
        ctx_bufs = [
            arr
            for pair in zip(ctx._keys, ctx._values)
            for arr in pair
            if arr is not None
        ]
        if ctx_bufs:
            mx.async_eval(*ctx_bufs)
        last_logits = target_logits[ver.path_rows[-1]][None, None] if ver.path_rows else None

        # 7. Update online TreeCalib from verified node outcomes.
        for _node_idx, depth, q_prob, accepted, is_copy in ver.node_outcomes:
            self.calib.observe(q_prob, depth, accepted, is_copy=is_copy)
        t_verify_end = perf_counter()

        return DFlash2RoundOutput(
            emitted_tokens=ver.emitted_tokens,
            accepted_drafts=ver.accepted_count,
            tree_width=active_tree.width,
            proposed_nodes=active_tree.width - 1,
            kept_rows=ver.kept_rows,
            stopped=ver.stopped,
            copy_spliced=copy_spliced,
            path_rows=ver.path_rows,
            draft_s=max(0.0, t_verify_start - t_draft_start),
            verify_forward_s=max(0.0, t_verify_fwd_done - t_verify_start),
            verify_s=max(0.0, t_verify_end - t_verify_start),
            last_logits=last_logits,
            kept_captures=kept_captures,
        )


# Exact minimal ~20-line integration hook template for Inkling runtime/model/generation:
INTEGRATION_HOOK_GUIDE = """
Minimal Inkling integration hooks (~20 lines total across runtime.py, model.py, generation.py):

1. runtime.py (InklingRuntime.__init__):
   from .dflash2 import DFlash2Bridge
   self.dflash2 = DFlash2Bridge.attach_from_dir(
       config["text_config"], path, target_unembed=model.unembed
   )
   # Target already sets capture_ids = (5, 23, 41, 48) matching DFlash2!

2. model.py (Layer.attention & Layer.__call__ optional `tree=None` kwarg):
   - In Layer.attention: when `tree is not None`, compute global tau at
     `pos = mx.array(tree.depths) + kv.offset + 1`, call `tree_short_conv` for
     `k_sconv`/`v_sconv`, and call `tree_relative_bias(profiles, sink, ctx_len, tree, window)`.
   - In Layer.__call__: pass `tree` into `attn_sconv`/`mlp_sconv` via `tree_short_conv`.

3. generation.py (decode loop when `rt.dflash2 is not None`):
   - After prompt prefill: `rt.dflash2.observe_committed(prompt_captures, dflash_ctx)`
   - Per decode round: `out = rt.dflash2.step(target_verify_fn=..., embed_fn=rt.model.embed_tokens,
       target_unembed=rt.model.unembed, anchor_id=tokens[-1], ctx=dflash_ctx,
       context_len=len(prompt_ids) + len(tokens), temperature=sampler.temperature,
       top_p=sampler.top_p, top_k=sampler.top_k, copy_ids=copied, stop_token_ids=stop,
       remaining=max_tokens - len(tokens), rng=rng)`
"""


__all__ = [
    "DFlash2Bridge",
    "DFlash2RoundOutput",
    "INTEGRATION_HOOK_GUIDE",
    "compact_tree_kv_and_conv",
    "tree_relative_bias",
    "tree_short_conv",
]
