"""Batched speculative decoding and continuous batching for Inkling 2 Mini.

When a single request is active (``B == 1``), callers stay on the untouched solo
fast path (``generation.generate`` + ``FastDecoder``). When ``B >= 2``
concurrent requests are active, this module shares every model and drafter
weight read across all active slots in one forward pass while maintaining exact
per-row KV, sliding-window ring, short-convolution, and drafter state through
per-row ragged rollback.
"""

from __future__ import annotations

from collections import Counter
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Event
import time
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np

from mtplx.generation import (
    ClientControlledDraw,
    GenerationStats,
    PostcommitAbort,
    _commit_ar_prompt_state,
    _default_stop_tokens,
    _eval as settle_owner_work,
    _finish_reason_from_tokens,
    _prefill_chunk_size,
    _sample_from_logits,
    restore_or_prefill_prompt_state,
)
from mtplx.one_copy import one_copy_store
from mtplx.sampling import (
    SamplerConfig,
    SparseDistribution,
    client_controls,
    distribution_from_logits,
    sample_from_distribution,
    verify_one_token,
)
from mtplx.thinking_guard import ThinkingGuard

from . import default_draft_depth
from .cache import (
    estimate_inkling_batch_kv_bytes,
    extend_inkling_batch_cache,
    filter_inkling_batch_cache,
    materialize_inkling_batch_cache,
    merge_inkling_caches,
    prompt_rows,
)
from .copy_draft import PromptCopy, SessionPromptIndexes
from .customer_controls import RepetitionOutput
from .fast.batch_kernels import (
    MAX_FAST_BATCH_ROWS,
    batch_commit_step,
    batch_fast_verify_enabled,
    batch_fast_verify_forced,
    batch_verify_step,
)
from .protocol import completion_text


@dataclass
class InklingBatchRequest:
    """One concurrent Inkling 2 Mini generation request."""

    request_id: str
    prompt_ids: tuple[int, ...]
    max_tokens: int
    sampler: SamplerConfig
    draft_sampler: SamplerConfig | None = None
    seed: int | None = None
    stop_token_ids: frozenset[int] | None = None
    depth: int | None = None
    token_callback: Callable[[list[int]], None] | None = None
    prefill_callback: Callable[[dict[str, Any]], None] | None = None
    cancel_event: Event | None = None
    session_bank: Any = None
    session_id: str | None = None
    session_restore_mode: str = "clone"
    session_template_hash: str | None = None
    session_draft_head_identity: str | None = None
    session_policy_fingerprint: str | None = None
    commit_prompt_state_to_bank: bool = True
    vision_splice: Any = None
    constraint: Any = None
    thinking_guard: Any = None
    repetition_stop: bool = False
    request_observability: dict[str, Any] = field(default_factory=dict)
    generation_limits: dict[str, Any] = field(default_factory=dict)
    solo_runner: Callable[[], dict[str, Any]] | None = None
    cancel_error: Callable[["InklingBatchRequest"], BaseException] | None = None

    def __post_init__(self) -> None:
        self.prompt_ids = tuple(int(t) for t in self.prompt_ids)
        self.max_tokens = max(0, int(self.max_tokens))
        if self.stop_token_ids is not None:
            self.stop_token_ids = frozenset(int(t) for t in self.stop_token_ids)

    def cancel_requested(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())


@dataclass
class InklingBatchResult:
    """Completed per-request output from batched Inkling speculative decoding."""

    request_id: str
    tokens: list[int]
    text: str
    finish_reason: str
    stats: GenerationStats
    token_times: list[float]
    prompt_tokens: int
    elapsed_s: float
    decode_elapsed_s: float
    prompt_eval_time_s: float
    max_batch_size_observed: int = 1


class _BatchSlot:
    """Per-request mutable state held inside an active Inkling batch."""

    def __init__(
        self,
        request: InklingBatchRequest,
        *,
        stop_tokens: frozenset[int],
        verify_rows: int,
        prompt_indexes: SessionPromptIndexes | None,
    ) -> None:
        self.request = request
        self.prompt_ids = list(request.prompt_ids)
        self.stop = stop_tokens
        self.rng = np.random.default_rng(request.seed)
        draft_seed = None if request.seed is None else int(request.seed) ^ 0x5A17D5A9
        self.draft_rng = np.random.default_rng(draft_seed)
        self.sampler = request.sampler
        self.draft_sampler = request.draft_sampler or request.sampler
        self.controls = (
            ClientControlledDraw(self.sampler, self.prompt_ids)
            if client_controls(self.sampler)
            else None
        )
        self.has_penalties = bool(
            float(getattr(self.sampler, "presence_penalty", 0.0) or 0.0)
            or float(getattr(self.sampler, "frequency_penalty", 0.0) or 0.0)
        )
        self.is_greedy = (
            float(self.sampler.temperature) <= 0.0
            and not self.has_penalties
            and self.controls is None
            and request.constraint is None
        )
        self.is_draft_greedy = float(self.draft_sampler.temperature) <= 0.0
        self.guard = (
            ThinkingGuard(request.thinking_guard)
            if request.thinking_guard is not None
            and getattr(request.thinking_guard, "enabled", False)
            else None
        )
        self.repetition = (
            RepetitionOutput(request.token_callback, self.stop)
            if request.repetition_stop and request.constraint is None
            else None
        )
        self.copy = PromptCopy(
            self.prompt_ids,
            session_id=request.session_id,
            verify_rows=verify_rows,
            image_pad=getattr(request.vision_splice, "image_pad_token_id", None),
            indexes=prompt_indexes if request.session_id else None,
        )
        self.tokens: list[int] = []
        self.token_times: list[float] = []
        self.counts: Counter[int] = Counter()
        self.cache: list[Any] | None = None
        self.created_s = time.perf_counter()
        self.prefill_started_s = self.created_s
        self.decode_started_s: float | None = None
        self.prompt_eval_time_s = 0.0
        self.cached_tokens = 0
        self.suffix_tokens = len(self.prompt_ids)
        self.cache_hit = False
        self.cache_source = "none"
        self.ssd_cache_hit = False
        self.ssd_cached_tokens = 0
        self.ssd_restore_s = 0.0
        self.cache_restore_time_s = 0.0
        self.cache_miss_reason: str | None = None
        self.restore_mode = "cold"
        self.prompt_commit: dict[str, Any] = {}
        self.drafted = 0
        self.accepted = 0
        self.rejects = 0
        self.rounds = 0
        self.draft_s = 0.0
        self.verify_s = 0.0
        self.verify_forward_s = 0.0
        self.max_batch_size_observed = 1
        self.finished = False
        self.cancelled = False
        self.callback_error: BaseException | None = None

    @property
    def remaining(self) -> int:
        return max(0, self.request.max_tokens - len(self.tokens))

    @property
    def steer_active(self) -> bool:
        return self.guard is not None and self.guard.steering_active

    def overlay_for(self, working: list[int] | None = None):
        if self.guard is None or not self.guard.steering_active:
            return None
        return self.guard.overlay_for(self.tokens if working is None else working)

    def target_distribution(
        self, row_logits: mx.array, *, working: list[int] | None = None
    ) -> np.ndarray:
        row = row_logits
        if self.request.constraint is not None:
            row = self.request.constraint.mask_logits_row(row)
        overlay = self.overlay_for(working)
        if self.controls is not None:
            row_np = np.asarray(self.controls.rows(row.reshape(1, -1))[0].astype(mx.float32))
            return distribution_from_logits(
                row_np,
                self.sampler,
                token_counts=self.counts,
                penalty_overlay=overlay,
            )
        row_np = np.asarray(row.astype(mx.float32))
        return distribution_from_logits(
            row_np,
            self.sampler,
            token_counts=self.counts if self.has_penalties else None,
            penalty_overlay=overlay,
        )

    def draw_from_logits(
        self, row_logits: mx.array, *, working: list[int] | None = None
    ) -> int:
        row = row_logits
        if self.request.constraint is not None:
            row = self.request.constraint.mask_logits_row(row)
        overlay = self.overlay_for(working)
        if self.is_greedy and overlay is None:
            token = int(mx.argmax(row).item())
        elif self.controls is not None:
            token = self.controls.draw(
                row, self.rng, token_counts=self.counts, penalty_overlay=overlay
            )
        else:
            token, _ = _sample_from_logits(
                row,
                self.sampler,
                self.rng,
                token_counts=self.counts if self.has_penalties else None,
                penalty_overlay=overlay,
            )
        self.observe_emitted(token)
        return int(token)

    def observe_emitted(self, token: int) -> None:
        token = int(token)
        if self.request.constraint is not None:
            self.request.constraint.advance(token)
        self.counts[token] += 1
        if self.controls is not None:
            self.controls.observe(token)

    def stream(self, emitted: list[int]) -> None:
        now = time.perf_counter()
        self.token_times.extend([now] * len(emitted))
        if self.repetition is not None:
            self.repetition.stream(self.tokens)
        elif self.request.token_callback is not None:
            visible = [t for t in emitted if t not in self.stop]
            if visible:
                try:
                    self.request.token_callback(visible)
                except BaseException as exc:
                    self.callback_error = exc
                    self.cancelled = True
                    if self.request.cancel_event is not None:
                        self.request.cancel_event.set()

    def should_stop(self) -> bool:
        if self.cancelled or self.request.cancel_requested():
            self.cancelled = True
            return True
        if self.repetition is not None and self.repetition.result is not None:
            return True
        if len(self.tokens) >= self.request.max_tokens:
            return True
        if self.tokens and self.tokens[-1] in self.stop:
            return True
        if self.request.constraint is not None and self.request.constraint.stopped:
            return True
        return False

    def finalize(self, rt: Any, *, effective_depth: int) -> InklingBatchResult:
        if self.repetition is not None:
            self.repetition.stream(self.tokens, flush=True)
            if self.guard is not None:
                self.guard.observe(self.tokens)
        control_stats = self.repetition.stats() if self.repetition is not None else {}
        repeated = bool(control_stats)
        if (
            self.request.constraint is not None
            and self.request.constraint.stopped
            and self.tokens
            and self.tokens[-1] not in self.stop
        ):
            control_stats["finish_stop_origin"] = "grammar_terminal"
        if self.cancelled:
            finish = "cancelled"
        elif repeated or (
            self.request.constraint is not None and self.request.constraint.stopped
        ):
            finish = "stop"
        else:
            finish = _finish_reason_from_tokens(
                self.tokens,
                stop_token_ids=self.stop,
                max_tokens=self.request.max_tokens,
            )
        completed_s = time.perf_counter()
        elapsed_s = max(0.0, completed_s - self.created_s)
        decode_start = self.decode_started_s or completed_s
        decode_s = max(0.0, completed_s - decode_start)
        stats = GenerationStats(
            mode="mtp" if rt.drafter is not None else "ar",
            generated_tokens=len(self.tokens),
            elapsed_s=elapsed_s,
            tok_s=len(self.tokens) / max(elapsed_s, 1e-9),
            decode_elapsed_s=decode_s,
            decode_tok_s=len(self.tokens) / max(decode_s, 1e-9),
            end_to_end_tok_s=len(self.tokens) / max(elapsed_s, 1e-9),
            runtime_mtp_enabled=rt.drafter is not None,
            draft_head_installed=rt.drafter is not None,
            drafted_tokens=self.drafted,
            accepted_drafts=self.accepted,
            rejected_drafts=self.rejects,
            draft_time_s=self.draft_s,
            verify_time_s=self.verify_s,
            verify_forward_time_s=self.verify_forward_s,
            verify_calls=self.rounds,
            speculative_depth=effective_depth if rt.drafter is not None else 0,
            prompt_eval_time_s=self.prompt_eval_time_s,
            prompt_tps=self.suffix_tokens / max(self.prompt_eval_time_s, 1e-9),
            cached_tokens=self.cached_tokens,
            new_prefill_tokens=self.suffix_tokens,
            prefill_chunk_size=_prefill_chunk_size(),
            session_cache_hit=self.cache_hit,
            cache_source=self.cache_source,
            ssd_cache_hit=self.ssd_cache_hit,
            ssd_cached_tokens=self.ssd_cached_tokens,
            ssd_restore_s=self.ssd_restore_s,
            ssd_suffix_tokens=self.suffix_tokens if self.ssd_cache_hit else 0,
            cache_restore_time_s=self.cache_restore_time_s,
            cache_miss_reason=self.cache_miss_reason,
            session_restore_mode=self.restore_mode,
            session_prompt_prefix_bank_commit=dict(self.prompt_commit),
            constraint_active=self.request.constraint is not None,
            constraint_completed=getattr(self.request.constraint, "completed", None),
            constraint_masked_steps=getattr(self.request.constraint, "masked_steps", 0),
            constraint_mask_time_s=getattr(self.request.constraint, "mask_time_s", 0.0),
            thinking_guard=(self.guard.summary() if self.guard is not None else {}),
            **control_stats,
            **self.copy.finish(len(self.tokens)),
        )
        tokenizer = getattr(rt, "tokenizer", None)
        visible_tokens = [t for t in self.tokens if t not in self.stop]
        if tokenizer is not None and hasattr(tokenizer, "decode"):
            text = completion_text(tokenizer, visible_tokens)
        else:
            text = ""
        return InklingBatchResult(
            request_id=self.request.request_id,
            tokens=list(self.tokens),
            text=text,
            finish_reason=finish,
            stats=stats,
            token_times=list(self.token_times),
            prompt_tokens=len(self.prompt_ids),
            elapsed_s=elapsed_s,
            decode_elapsed_s=decode_s,
            prompt_eval_time_s=self.prompt_eval_time_s,
            max_batch_size_observed=self.max_batch_size_observed,
        )


def _prefill_slot(
    rt: Any,
    slot: _BatchSlot,
    *,
    abort_check: Callable[[], bool] | None = None,
) -> None:
    """Prefill (or session-bank restore) one slot on its solo cache and emit token 0."""
    req = slot.request
    slot.prefill_started_s = time.perf_counter()
    if req.cancel_requested():
        slot.cancelled = True
        slot.finished = True
        return

    def _slot_abort_check() -> bool:
        if req.cancel_requested():
            return True
        return bool(abort_check is not None and abort_check())

    if getattr(rt, "tokenizer", None) is not None and hasattr(rt, "forward_ar"):
        try:
            with prompt_rows(len(slot.prompt_ids)):
                prompt = restore_or_prefill_prompt_state(
                    rt,
                    slot.prompt_ids,
                    mtp_history_policy="cycle",
                    session_bank=req.session_bank,
                    session_id=req.session_id,
                    restore_mode=req.session_restore_mode,
                    template_hash=req.session_template_hash,
                    draft_head_identity=req.session_draft_head_identity,
                    policy_fingerprint=req.session_policy_fingerprint,
                    prefill_callback=req.prefill_callback,
                    capture_hidden=(req.session_bank is not None),
                    store_prefix_snapshot=False,
                    vision_splice=req.vision_splice,
                    abort_check=_slot_abort_check,
                )
        except PostcommitAbort:
            if req.cancel_requested():
                slot.cancelled = True
                slot.finished = True
                slot.cache = None
                return
            raise
        if (
            req.commit_prompt_state_to_bank
            and req.session_bank is not None
            and (
                (req.session_id and prompt.suffix_tokens)
                or (
                    one_copy_store(rt)
                    and str(prompt.restore_mode).endswith("reference_lease")
                )
            )
            and not prompt.prefill_store_snapshot.get("stored")
        ):
            # Re-bank the restored/prefilled prompt boundary BEFORE merging into
            # a batched cache: ``merge_inkling_caches`` copies into new batch
            # buffers without mutating ``prompt.trunk_cache``, so the next turn
            # keeps its warm lease instead of falling back to cold re-prefill.
            slot.prompt_commit = _commit_ar_prompt_state(
                rt,
                slot.prompt_ids,
                prompt,
                session_bank=req.session_bank,
                session_id=req.session_id,
                template_hash=req.session_template_hash,
                draft_head_identity=req.session_draft_head_identity,
                policy_fingerprint=req.session_policy_fingerprint,
                vision_splice=req.vision_splice,
            )
        slot.cache = prompt.trunk_cache
        logits = prompt.logits
        slot.prompt_eval_time_s = float(prompt.prompt_eval_time_s)
        slot.cached_tokens = int(prompt.cached_tokens)
        slot.suffix_tokens = int(prompt.suffix_tokens)
        slot.cache_hit = bool(prompt.cache_hit)
        slot.cache_source = str(prompt.cache_source or "none")
        slot.ssd_cache_hit = bool(prompt.ssd_cache_hit)
        slot.ssd_cached_tokens = int(prompt.ssd_cached_tokens)
        slot.ssd_restore_s = float(prompt.ssd_restore_s)
        slot.cache_restore_time_s = float(prompt.cache_restore_time_s)
        slot.cache_miss_reason = prompt.cache_miss_reason
        slot.restore_mode = str(prompt.restore_mode or "cold")
    else:
        t0 = time.perf_counter()
        cache = rt.make_cache()
        logits = rt.forward_ar(
            mx.array([slot.prompt_ids], dtype=mx.int32),
            cache=cache,
            logits_keep=1,
        )
        settle_owner_work(logits)
        slot.cache = cache
        slot.prompt_eval_time_s = time.perf_counter() - t0
    slot.decode_started_s = time.perf_counter()
    if req.max_tokens > 0 and not req.cancel_requested():
        row = logits.reshape(-1, logits.shape[-1])[-1]
        if slot.is_greedy and slot.overlay_for(slot.tokens) is None:
            tok0 = int(mx.argmax(row).item())
            slot.observe_emitted(tok0)
        else:
            settle_owner_work(row)
            tok0 = slot.draw_from_logits(row, working=slot.tokens)
        slot.tokens.append(tok0)
        if slot.guard is not None:
            slot.guard.observe(slot.tokens)
        if slot.repetition is not None:
            slot.repetition.observe([], slot.tokens)
        slot.stream([tok0])
    if slot.should_stop():
        slot.finished = True


def _resolve_batch_depth(rt: Any, depth: int | None) -> int:
    if rt.drafter is None:
        return 0
    if depth is None:
        d = default_draft_depth()
        depth = 3 if d is None else int(d)
    depth = int(depth)
    if not 1 <= depth < rt.drafter.width:
        raise ValueError(
            f"Inkling batched speculative depth must be in 1..{rt.drafter.width - 1}; got {depth}"
        )
    return depth


def _use_fast_batch_verify(rt: Any, batch_size: int, width: int) -> bool:
    """Whether this batched verify round should run on the compiled-Metal fast-verify engine.

    Default ON on Metal GPU (``MTPLX_INKLING_BATCH_FAST_VERIFY=0`` rolls back cleanly to
    ``rt.verify_batch`` / ``rt.commit_batch``). On CPU, falls back to ``rt.verify_batch``
    unless ``MTPLX_INKLING_BATCH_FAST_VERIFY=force`` is set for orchestration tests.
    """
    if not batch_fast_verify_enabled():
        return False
    if batch_size * width > MAX_FAST_BATCH_ROWS:
        return False
    model = getattr(rt, "model", None)
    if (
        model is None
        or not hasattr(model, "visit_order")
        or not hasattr(model, "layers")
        or not hasattr(model, "embed_tokens")
    ):
        return False
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        return True
    return batch_fast_verify_forced()


def _step_batch_round(
    rt: Any,
    active: list[_BatchSlot],
    batch_cache: list[Any],
    *,
    effective_depth: int,
) -> tuple[list[_BatchSlot], list[_BatchSlot]]:
    """Run one shared-weight speculative (or AR) round across ``active`` slots.

    Returns ``(still_active, newly_finished)``. Mutates ``batch_cache`` in place
    with per-row ragged rollback and filters out any finished/cancelled slots.
    """
    round_started = time.perf_counter()
    B = len(active)
    for slot in active:
        slot.max_batch_size_observed = max(slot.max_batch_size_observed, B)
    anchors = [slot.tokens[-1] for slot in active]

    # AR-only fallback (e.g. runtime loaded with --no-mtp): batched 1-row step.
    if rt.drafter is None or effective_depth <= 0:
        blocks = mx.array([[a] for a in anchors], dtype=mx.int32)
        use_fast = _use_fast_batch_verify(rt, B, 1)
        all_plain_greedy = all(slot.is_greedy and not slot.steer_active for slot in active)
        vf_start = time.perf_counter()
        if use_fast:
            logits, features, pending = batch_verify_step(
                rt.model, blocks, batch_cache, capture_ids=()
            )
        else:
            materialize_inkling_batch_cache(batch_cache)
            logits, features, tapes = rt.verify_batch(blocks, batch_cache)
        if all_plain_greedy:
            argmax_ar = mx.argmax(logits[:, 0], axis=-1)
            settle_owner_work(argmax_ar)
            greedy_toks = [int(t) for t in argmax_ar.tolist()]
        else:
            settle_owner_work(logits)
            greedy_toks = None
        vf_s = time.perf_counter() - vf_start
        if use_fast:
            batch_commit_step(
                batch_cache,
                features,
                pending,
                [1] * B,
                drafter=None,
                trunk_entries=rt.trunk_entries,
            )
        else:
            rt.commit_batch(batch_cache, features, tapes, [1] * B, 1)
        still_active: list[_BatchSlot] = []
        finished: list[_BatchSlot] = []
        keep_indices: list[int] = []
        for idx, slot in enumerate(active):
            slot.rounds += 1
            slot.verify_forward_s += vf_s
            slot.verify_s += vf_s
            if slot.should_stop():
                slot.finished = True
                finished.append(slot)
                continue
            if greedy_toks is not None:
                tok = greedy_toks[idx]
                slot.observe_emitted(tok)
            else:
                tok = slot.draw_from_logits(logits[idx, 0], working=slot.tokens)
            slot.tokens.append(tok)
            if slot.guard is not None:
                slot.guard.observe(slot.tokens)
            if slot.repetition is not None:
                slot.repetition.observe(slot.tokens[:-1], [tok])
            slot.stream([tok])
            if slot.should_stop():
                slot.finished = True
                finished.append(slot)
            else:
                still_active.append(slot)
                keep_indices.append(idx)
        if still_active and len(still_active) < B:
            filter_inkling_batch_cache(batch_cache, keep_indices)
        return still_active, finished

    # Speculative round: probe each slot's copy lane (prompt + intra-turn),
    # then run ONE batched DSpark proposal across slots that need it.
    max_rem = max(slot.remaining for slot in active)
    draft_k = max(1, min(effective_depth, rt.drafter.width - 1, max_rem))
    copied_by_row: list[list[int] | None] = [
        None
        if slot.steer_active
        else slot.copy.propose(slot.tokens, slot.remaining, slot.request.constraint)
        for slot in active
    ]
    all_copied = all(c is not None and len(c) >= 1 for c in copied_by_row)
    draft_modes: list[str] = ["dspark"] * B
    draft_dists: list[list[np.ndarray | SparseDistribution | None]] = [
        [] for _ in range(B)
    ]

    anchor_arr = mx.array(anchors, dtype=mx.int32)
    proposals_list: list[list[int]] | None = None
    if all_copied:
        proposal_k = min(len(c) for c in copied_by_row if c is not None)
        proposal_k = max(1, min(proposal_k, max_rem))
        proposals_list = [
            [int(t) for t in (copied_by_row[b] or [])[:proposal_k]] for b in range(B)
        ]
        draft_modes = ["copy"] * B
        blocks = mx.array(
            [[anchors[b], *proposals_list[b]] for b in range(B)],
            dtype=mx.int32,
        )
    else:
        proposal_k = draft_k
        all_greedy_drafts = all(
            slot.is_greedy or slot.is_draft_greedy for slot in active
        )
        select_fn = None
        if not all_greedy_drafts:
            def select_fn(step_idx: int, scores_bxv: mx.array) -> mx.array:
                settle_owner_work(scores_bxv)
                chosen = []
                for b, slot in enumerate(active):
                    if slot.is_greedy or slot.is_draft_greedy:
                        tok = int(mx.argmax(scores_bxv[b]).item())
                        draft_dists[b].append(None)
                    else:
                        row_np = np.asarray(scores_bxv[b].astype(mx.float32))
                        q = distribution_from_logits(row_np, slot.draft_sampler)
                        tok = sample_from_distribution(q, slot.draft_rng)
                        draft_dists[b].append(q)
                    chosen.append(tok)
                return mx.array(chosen, dtype=mx.int32)

        proposed_arr = rt.drafter.propose_batch(
            rt.model,
            anchor_arr,
            batch_cache[rt.trunk_entries :],
            proposal_k,
            select_tokens=select_fn,
        )
        # Splice any per-row copy-lane overrides lazily without breaking the GPU stream!
        copy_override_rows = [
            (b, [int(t) for t in copied[:proposal_k]])
            for b, copied in enumerate(copied_by_row)
            if copied is not None and len(copied) >= proposal_k
        ]
        if copy_override_rows:
            rows_cat = [proposed_arr[b : b + 1] for b in range(B)]
            for b, c_toks in copy_override_rows:
                rows_cat[b] = mx.array([c_toks], dtype=mx.int32)
                draft_modes[b] = "copy"
            proposed_arr = mx.concatenate(rows_cat, axis=0)
        blocks = mx.concatenate([anchor_arr[:, None], proposed_arr], axis=1)

    proposal_s = max(0.0, time.perf_counter() - round_started)
    total_width = 1 + proposal_k
    use_fast = _use_fast_batch_verify(rt, B, total_width)
    all_plain_greedy = all(slot.is_greedy and not slot.steer_active for slot in active)

    verify_started = time.perf_counter()
    if use_fast:
        logits, features, pending = batch_verify_step(
            rt.model,
            blocks,
            batch_cache,
            capture_ids=rt.model.capture_ids if rt.drafter is not None else (),
        )
    else:
        materialize_inkling_batch_cache(batch_cache)
        logits, features, tapes = rt.verify_batch(blocks, batch_cache)

    # Single GPU sync point per round:
    # - When all active slots are plain greedy, reduce logits -> argmax [B, W] on GPU
    #   and read back only (argmax_ids, blocks) (tens of bytes) in ONE sync!
    # - Otherwise compute argmax_ids for greedy rows while settling logits + blocks once.
    any_plain_greedy = any(slot.is_greedy and not slot.steer_active for slot in active)
    argmax_grid: list[list[int]] | None = None
    if all_plain_greedy:
        argmax_arr = mx.argmax(logits, axis=-1)
        if proposals_list is None:
            settle_owner_work(argmax_arr, blocks)
            proposals_list = [[int(t) for t in row[1:]] for row in blocks.tolist()]
        else:
            settle_owner_work(argmax_arr)
        argmax_grid = [[int(t) for t in row] for row in argmax_arr.tolist()]
    else:
        if any_plain_greedy:
            argmax_arr = mx.argmax(logits, axis=-1)
            if proposals_list is None:
                settle_owner_work(logits, argmax_arr, blocks)
                proposals_list = [[int(t) for t in row[1:]] for row in blocks.tolist()]
            else:
                settle_owner_work(logits, argmax_arr)
            argmax_grid = [[int(t) for t in row] for row in argmax_arr.tolist()]
        else:
            if proposals_list is None:
                settle_owner_work(logits, blocks)
                proposals_list = [[int(t) for t in row[1:]] for row in blocks.tolist()]
            else:
                settle_owner_work(logits)
    verify_forward_s = max(0.0, time.perf_counter() - verify_started)

    emitted_by_row: list[list[int]] = [[] for _ in range(B)]
    kept_by_row: list[int] = [1] * B
    accepted_by_row: list[int] = [0] * B
    rejected_by_row: list[int] = [0] * B

    for b, slot in enumerate(active):
        if slot.request.cancel_requested():
            slot.cancelled = True
            continue
        emitted: list[int] = []
        accepted_b = 0
        rejected_b = 0
        kept_b = 1
        stopped_b = False
        row_logits = logits[b]
        row_argmax = argmax_grid[b] if argmax_grid is not None else None
        guesses = proposals_list[b]

        for pos in range(proposal_k):
            if len(slot.tokens) + len(emitted) >= slot.request.max_tokens:
                stopped_b = True
                break
            if slot.request.cancel_requested():
                slot.cancelled = True
                stopped_b = True
                break
            working = [*slot.tokens, *emitted]
            d_tok = guesses[pos]
            overlay = slot.overlay_for(working)
            if slot.is_greedy and overlay is None:
                t_tok = (
                    row_argmax[pos]
                    if row_argmax is not None
                    else int(mx.argmax(row_logits[pos]).item())
                )
                if t_tok == d_tok:
                    token = d_tok
                    was_accepted = True
                else:
                    token = t_tok
                    was_accepted = False
            else:
                target_p = slot.target_distribution(row_logits[pos], working=working)
                if draft_modes[b] == "copy":
                    draft_q: np.ndarray | SparseDistribution = SparseDistribution.one_hot(
                        d_tok, len(target_p)
                    )
                else:
                    recorded = (
                        draft_dists[b][pos]
                        if pos < len(draft_dists[b])
                        else None
                    )
                    draft_q = (
                        recorded
                        if recorded is not None
                        else SparseDistribution.one_hot(d_tok, len(target_p))
                    )
                decision = verify_one_token(target_p, draft_q, d_tok, slot.rng)
                token = int(decision.token_id)
                was_accepted = bool(decision.accepted)

            slot.observe_emitted(token)
            emitted.append(token)
            repeated = (
                slot.repetition is not None
                and slot.repetition.observe(slot.tokens, emitted) is not None
            )
            engaged_now = False
            if slot.guard is not None:
                slot.guard.observe([*slot.tokens, *emitted])
                engaged_now = slot.guard.steering_active
            stopping = (
                repeated
                or token in slot.stop
                or (slot.request.constraint is not None and slot.request.constraint.stopped)
                or len(slot.tokens) + len(emitted) >= slot.request.max_tokens
            )
            if was_accepted:
                if engaged_now and not stopping:
                    # Thinking-budget steering engaged: leave this final emitted
                    # token pending (uncommitted in kept_b) so the next round
                    # feeds it once as anchor with steering active.
                    stopped_b = True
                    break
                accepted_b += 1
                kept_b += 1
            else:
                rejected_b += 1
                stopped_b = True
                break
            if stopping:
                stopped_b = True
                break

        # All proposals accepted without hitting a stop or budget -> draw bonus token.
        if (
            not stopped_b
            and not slot.cancelled
            and len(slot.tokens) + len(emitted) < slot.request.max_tokens
        ):
            working = [*slot.tokens, *emitted]
            overlay = slot.overlay_for(working)
            if slot.is_greedy and overlay is None and row_argmax is not None:
                bonus = row_argmax[proposal_k]
                slot.observe_emitted(bonus)
            else:
                bonus = slot.draw_from_logits(row_logits[proposal_k], working=working)
            emitted.append(bonus)
            if slot.repetition is not None:
                slot.repetition.observe(slot.tokens, emitted)
            if slot.guard is not None:
                slot.guard.observe([*slot.tokens, *emitted])

        emitted_by_row[b] = emitted
        kept_by_row[b] = kept_b
        accepted_by_row[b] = accepted_b
        rejected_by_row[b] = rejected_b

    # Per-row ragged rollback of KV, rotating windows, conv tails, and drafter state
    # (submitted lazily so commit + drafter observe chain straight into the next round!).
    if use_fast:
        batch_commit_step(
            batch_cache,
            features,
            pending,
            kept_by_row,
            drafter=rt.drafter,
            trunk_entries=rt.trunk_entries,
        )
    else:
        rt.commit_batch(batch_cache, features, tapes, kept_by_row, total_width)

    round_s = max(0.0, time.perf_counter() - round_started)
    verify_s = max(0.0, time.perf_counter() - verify_started)
    still_active = []
    finished = []
    keep_indices = []
    for b, slot in enumerate(active):
        emitted = emitted_by_row[b]
        slot.tokens.extend(emitted)
        slot.rounds += 1
        slot.drafted += proposal_k
        slot.accepted += accepted_by_row[b]
        slot.rejects += rejected_by_row[b]
        slot.draft_s += proposal_s
        slot.verify_forward_s += verify_forward_s
        slot.verify_s += verify_s
        copy_offered = proposal_k if draft_modes[b] == "copy" else 0
        slot.copy.observe(copy_offered, accepted_by_row[b], len(slot.tokens), round_s)
        if emitted:
            slot.stream(emitted)
        if slot.should_stop():
            slot.finished = True
            finished.append(slot)
        else:
            still_active.append(slot)
            keep_indices.append(b)

    if still_active and len(still_active) < B:
        filter_inkling_batch_cache(batch_cache, keep_indices)
    return still_active, finished


def generate_batch(
    rt: Any,
    requests: Sequence[InklingBatchRequest],
    *,
    depth: int | None = None,
) -> list[InklingBatchResult]:
    """Run concurrent Inkling 2 Mini requests in one shared-weight speculative batch.

    Returns results in the same order as ``requests``.
    """
    reqs = list(requests)
    if not reqs:
        return []
    effective_depth = _resolve_batch_depth(rt, depth)
    tokenizer = getattr(rt, "tokenizer", None)
    default_stops = (
        frozenset(_default_stop_tokens(tokenizer))
        if tokenizer is not None
        else frozenset()
    )
    verify_rows = rt.drafter.width if rt.drafter is not None else 1
    prompt_indexes = SessionPromptIndexes.for_runtime(rt)

    slots: list[_BatchSlot] = []
    for req in reqs:
        stops = default_stops if req.stop_token_ids is None else req.stop_token_ids
        slots.append(
            _BatchSlot(
                req,
                stop_tokens=stops,
                verify_rows=verify_rows,
                prompt_indexes=prompt_indexes,
            )
        )

    results: list[InklingBatchResult | None] = [None] * len(reqs)
    slot_index: dict[int, int] = {id(slot): idx for idx, slot in enumerate(slots)}
    active: list[_BatchSlot] = []
    for idx, slot in enumerate(slots):
        _prefill_slot(rt, slot)
        if slot.finished:
            slot.cache = None
            results[idx] = slot.finalize(rt, effective_depth=effective_depth)
        else:
            active.append(slot)

    if active:
        batch_cache = merge_inkling_caches([slot.cache for slot in active])
        for slot in active:
            slot.cache = None
        while active:
            active, newly_finished = _step_batch_round(
                rt, active, batch_cache, effective_depth=effective_depth
            )
            for done_slot in newly_finished:
                results[slot_index[id(done_slot)]] = done_slot.finalize(
                    rt, effective_depth=effective_depth
                )

    return [res for res in results if res is not None]


@dataclass
class _ServiceJob:
    request: InklingBatchRequest
    future: Future = field(default_factory=Future)
    created_s: float = field(default_factory=time.perf_counter)
    admitted_s: float | None = None


class InklingMTPBatchService:
    """Continuous-batching speculative decode service for Inkling 2 Mini.

    - Lone requests (``B == 1``) execute on ``request.solo_runner`` (the
      untouched single-user ``FastDecoder`` + ``round_program`` path) with zero
      added overhead.
    - Concurrent requests (``B >= 2``) execute in shared-weight speculative
      batches with DSpark + intra-turn copy drafting and per-row ragged
      rollback, dynamically admitting new arrivals between rounds and retiring
      finished slots immediately.
    """

    def __init__(
        self,
        state: Any,
        *,
        decode_batch_max: int = 8,
        batch_wait_s: float = 0.01,
        depth: int | None = None,
        auto_schedule: bool = True,
        admission_check: Callable[..., bool | tuple[bool, Any]] | None = None,
        pressure_abort_check: Callable[[], bool] | None = None,
    ) -> None:
        self.state = state
        self.decode_batch_max = max(2, int(decode_batch_max))
        self.batch_wait_s = max(0.0, float(batch_wait_s))
        self.depth = depth
        self.auto_schedule = bool(auto_schedule)
        self._admission_check = admission_check
        self._pressure_abort_check = pressure_abort_check
        self._condition = Condition()
        self._pending: list[_ServiceJob] = []
        self._active_count = 0
        self._pump_scheduled = False
        self._shutdown = False
        self._last_batch_size = 0
        self._last_error: str | None = None
        self._batch_histogram: Counter[int] = Counter()
        self._solo_runs = 0
        self._batched_runs = 0
        self._verify_rounds = 0
        self._accepted_drafts = 0
        self._rejected_drafts = 0
        self._admission_deferred = 0

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {
                "pending": len(self._pending),
                "active": int(self._active_count),
                "pump_scheduled": bool(self._pump_scheduled),
                "decode_batch_max": int(self.decode_batch_max),
                "last_batch_size": int(self._last_batch_size),
                "last_error": self._last_error,
                "solo_runs": int(self._solo_runs),
                "batched_runs": int(self._batched_runs),
                "verify_rounds": int(self._verify_rounds),
                "accepted_draft_tokens": int(self._accepted_drafts),
                "rejected_draft_tokens": int(self._rejected_drafts),
                "admission_deferred": int(self._admission_deferred),
                "batch_histogram": {
                    str(k): int(v) for k, v in sorted(self._batch_histogram.items())
                },
            }

    def submit(self, request: InklingBatchRequest) -> Future:
        job = _ServiceJob(request=request)
        schedule = False
        with self._condition:
            if self._shutdown:
                job.future.set_exception(
                    RuntimeError("Inkling MTP batch service is shut down")
                )
                return job.future
            self._pending.append(job)
            if self.auto_schedule and not self._pump_scheduled:
                self._pump_scheduled = True
                schedule = True
            self._condition.notify_all()
        if schedule:
            self._schedule_pump()
        return job.future

    def _schedule_pump(self) -> None:
        scheduler = getattr(self.state, "model_scheduler", None)
        if scheduler is None or not hasattr(scheduler, "submit_foreground"):
            self._fail_pending(
                RuntimeError("Inkling MTP batch service requires model_scheduler")
            )
            return
        scheduler.submit_foreground(self._pump, batch_key="inkling_mtp_batch.pump")

    def _cancel_exc(self, req: InklingBatchRequest) -> BaseException:
        if req.cancel_error is not None:
            return req.cancel_error(req)
        return RuntimeError(f"request {req.request_id} cancelled")

    def _pop_pending(self, limit: int, *, wait: bool) -> list[_ServiceJob]:
        cancelled: list[_ServiceJob] = []
        selected: list[_ServiceJob] = []
        with self._condition:
            if self._shutdown:
                return []
            if wait and self.batch_wait_s > 0 and len(self._pending) < limit:
                deadline = time.perf_counter() + self.batch_wait_s
                while len(self._pending) < limit and not self._shutdown:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    self._condition.wait(timeout=min(rem, 0.002))
            keep: list[_ServiceJob] = []
            for job in self._pending:
                if job.request.cancel_requested() or job.future.cancelled():
                    cancelled.append(job)
                elif len(selected) < limit:
                    job.admitted_s = time.perf_counter()
                    selected.append(job)
                else:
                    keep.append(job)
            self._pending = keep
        for job in cancelled:
            if not job.future.done():
                job.future.set_exception(self._cancel_exc(job.request))
        return selected

    def _publish_result(self, job: _ServiceJob, res: InklingBatchResult) -> None:
        if job.future.done():
            return
        if res.finish_reason == "cancelled" or job.request.cancel_requested():
            job.future.set_exception(self._cancel_exc(job.request))
            return
        stats_dict = res.stats.to_dict() if hasattr(res.stats, "to_dict") else dict(res.stats)
        stats_dict.update(
            {
                "scheduler_lane": "inkling_mtp_batch",
                "scheduler_mode": str(
                    getattr(getattr(self.state, "args", None), "scheduler_mode", "mtp_batch")
                ),
                "scheduler_policy": f"inkling_dynamic_mtp_batch_max_{self.decode_batch_max}",
                "active_batch_size": int(res.max_batch_size_observed),
                "mtp_batch_real_width": int(res.max_batch_size_observed),
                "mtp_disabled_reason": None,
                "request_id": job.request.request_id,
                "queue_wait_s": max(
                    0.0,
                    (job.admitted_s or job.created_s)
                    - float(
                        job.request.request_observability.get("request_started_s")
                        or job.created_s
                    ),
                ),
            }
        )
        obs = dict(job.request.request_observability or {})
        obs["scheduler_lane"] = "inkling_mtp_batch"
        obs["active_batch_size"] = int(res.max_batch_size_observed)
        obs["mtp_disabled_reason"] = None
        stats_dict.update(obs)
        job.future.set_result(
            {
                "request_id": job.request.request_id,
                "text": res.text,
                "tokens": list(res.tokens),
                "stats": stats_dict,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": len(res.tokens),
                "elapsed_s": res.elapsed_s,
                "request_elapsed_s": res.elapsed_s,
                "tok_s": float(res.stats.decode_tok_s),
                "end_to_end_tok_s": float(res.stats.end_to_end_tok_s),
                "_final_state": None,
                "_token_times": list(res.token_times),
                "_generation_limits": dict(job.request.generation_limits),
                "finish_reason": res.finish_reason,
            }
        )

    def _run_solo(self, job: _ServiceJob) -> None:
        with self._condition:
            self._solo_runs += 1
            self._active_count = 1
            self._last_batch_size = 1
            self._batch_histogram[1] += 1
        try:
            if job.request.cancel_requested():
                raise self._cancel_exc(job.request)
            if job.request.solo_runner is not None:
                result = dict(job.request.solo_runner())
                result["_inkling_mtp_batch_solo"] = True
                if not job.future.done():
                    job.future.set_result(result)
            else:
                res = generate_batch(self.state.runtime, [job.request], depth=self.depth)[0]
                self._publish_result(job, res)
        except BaseException as exc:
            if not job.future.done():
                job.future.set_exception(exc)
        finally:
            with self._condition:
                self._active_count = 0

    def _requeue_front(self, jobs: list[_ServiceJob]) -> None:
        if not jobs:
            return
        with self._condition:
            if self._shutdown:
                to_cancel = list(jobs)
            else:
                self._pending = list(jobs) + self._pending
                self._admission_deferred += len(jobs)
                self._condition.notify_all()
                return
        for job in to_cancel:
            if not job.future.done():
                job.future.set_exception(self._cancel_exc(job.request))

    @staticmethod
    def _batch_cache_max_len(
        batch_cache: list[Any] | None,
        active_pairs: list[tuple[_ServiceJob, _BatchSlot]],
    ) -> int:
        max_len = max(
            (len(slot.prompt_ids) + len(slot.tokens) for _, slot in active_pairs),
            default=0,
        )
        if batch_cache:
            for entry in batch_cache:
                keys = getattr(entry, "keys", None)
                if keys is not None and not hasattr(entry, "max_size"):
                    try:
                        max_len = max(max_len, int(keys.shape[2]))
                    except Exception:
                        pass
        return max_len

    def _can_admit_concurrent(
        self,
        new_jobs: list[_ServiceJob],
        *,
        existing_batch_size: int = 0,
        existing_max_len: int = 0,
    ) -> bool:
        if not new_jobs:
            return True
        new_lens = [len(job.request.prompt_ids) for job in new_jobs]
        max_new = max((int(job.request.max_tokens) for job in new_jobs), default=0)
        if self._admission_check is not None:
            verdict = self._admission_check(
                new_prompt_lengths=new_lens,
                existing_batch_size=existing_batch_size,
                existing_max_len=existing_max_len,
                max_new_tokens=max_new,
            )
            if isinstance(verdict, tuple):
                return bool(verdict[0])
            return bool(verdict)
        if bool(getattr(self.state, "allow_swap", False)):
            return True
        caps = getattr(self.state, "metal_memory_caps", None)
        limit = int(caps.get("memory_limit_bytes") or 0) if isinstance(caps, dict) else 0
        if limit <= 0:
            return True
        if self._pressure_abort_check is not None and self._pressure_abort_check():
            return False
        try:
            active = int(mx.get_active_memory())
        except Exception:
            active = 0
        if active <= 0:
            return True
        est = estimate_inkling_batch_kv_bytes(
            self.state.runtime,
            new_lens,
            existing_batch_size=existing_batch_size,
            existing_max_len=existing_max_len,
            decode_headroom_tokens=min(max(0, max_new), 512),
        )
        threshold = int(limit * 0.97)
        return (active + int(est["total_peak_delta_bytes"])) <= threshold

    def _run_continuous(self, initial_jobs: list[_ServiceJob]) -> None:
        owned_jobs: list[_ServiceJob] = list(initial_jobs)
        active_pairs: list[tuple[_ServiceJob, _BatchSlot]] = []
        batch_cache: list[Any] | None = None

        try:
            rt = self.state.runtime
            effective_depth = _resolve_batch_depth(rt, self.depth)
            tokenizer = getattr(rt, "tokenizer", None)
            default_stops = (
                frozenset(_default_stop_tokens(tokenizer))
                if tokenizer is not None
                else frozenset()
            )
            verify_rows = rt.drafter.width if rt.drafter is not None else 1
            prompt_indexes = SessionPromptIndexes.for_runtime(rt)

            def build_slots(jobs: list[_ServiceJob]) -> list[tuple[_ServiceJob, _BatchSlot]]:
                built: list[tuple[_ServiceJob, _BatchSlot]] = []
                for job in jobs:
                    if job.request.cancel_requested() or job.future.cancelled():
                        if not job.future.done():
                            job.future.set_exception(self._cancel_exc(job.request))
                        continue
                    stops = (
                        default_stops
                        if job.request.stop_token_ids is None
                        else job.request.stop_token_ids
                    )
                    slot = _BatchSlot(
                        job.request,
                        stop_tokens=stops,
                        verify_rows=verify_rows,
                        prompt_indexes=prompt_indexes,
                    )
                    try:
                        _prefill_slot(
                            rt,
                            slot,
                            abort_check=self._pressure_abort_check,
                        )
                    except BaseException as slot_exc:
                        slot.cache = None
                        if job.request.cancel_requested() or isinstance(
                            slot_exc, PostcommitAbort
                        ):
                            if not job.future.done():
                                exc_out = (
                                    self._cancel_exc(job.request)
                                    if job.request.cancel_requested()
                                    else slot_exc
                                )
                                job.future.set_exception(exc_out)
                            continue
                        raise
                    if slot.finished or slot.cancelled or job.request.cancel_requested():
                        slot.cache = None
                        if slot.callback_error is not None:
                            if not job.future.done():
                                job.future.set_exception(slot.callback_error)
                        elif slot.cancelled or job.request.cancel_requested():
                            if not job.future.done():
                                job.future.set_exception(self._cancel_exc(job.request))
                        else:
                            res = slot.finalize(rt, effective_depth=effective_depth)
                            self._publish_result(job, res)
                    else:
                        built.append((job, slot))
                return built

            active_pairs = build_slots(initial_jobs)
            if not active_pairs:
                return
            with self._condition:
                self._batched_runs += 1
            batch_cache = merge_inkling_caches([slot.cache for _, slot in active_pairs])
            for _, slot in active_pairs:
                slot.cache = None

            while active_pairs:
                # Dynamically admit newly arriving requests up to decode_batch_max,
                # pricing the padded batch merge delta before admitting each arrival.
                room = self.decode_batch_max - len(active_pairs)
                if room > 0:
                    candidates = self._pop_pending(room, wait=False)
                    if candidates:
                        cur_max_len = self._batch_cache_max_len(batch_cache, active_pairs)
                        admitted_arrivals: list[_ServiceJob] = []
                        deferred_arrivals: list[_ServiceJob] = []
                        for cand in candidates:
                            if self._can_admit_concurrent(
                                admitted_arrivals + [cand],
                                existing_batch_size=len(active_pairs),
                                existing_max_len=cur_max_len,
                            ):
                                admitted_arrivals.append(cand)
                            else:
                                deferred_arrivals.append(cand)
                        if deferred_arrivals:
                            self._requeue_front(deferred_arrivals)
                        if admitted_arrivals:
                            owned_jobs.extend(admitted_arrivals)
                            new_pairs = build_slots(admitted_arrivals)
                            if new_pairs:
                                new_cache = merge_inkling_caches(
                                    [slot.cache for _, slot in new_pairs]
                                )
                                try:
                                    for _, slot in new_pairs:
                                        slot.cache = None
                                    extend_inkling_batch_cache(batch_cache, new_cache)
                                finally:
                                    new_cache = None
                                active_pairs.extend(new_pairs)

                B = len(active_pairs)
                with self._condition:
                    self._active_count = B
                    self._last_batch_size = B
                    self._batch_histogram[B] += 1

                job_by_slot = {id(slot): job for job, slot in active_pairs}
                slots_in = [slot for _, slot in active_pairs]
                still_active, newly_finished = _step_batch_round(
                    rt, slots_in, batch_cache, effective_depth=effective_depth
                )
                with self._condition:
                    self._verify_rounds += 1
                for done_slot in newly_finished:
                    done_job = job_by_slot[id(done_slot)]
                    res = done_slot.finalize(rt, effective_depth=effective_depth)
                    with self._condition:
                        self._accepted_drafts += int(done_slot.accepted)
                        self._rejected_drafts += int(done_slot.rejects)
                    if done_slot.callback_error is not None:
                        if not done_job.future.done():
                            done_job.future.set_exception(done_slot.callback_error)
                    else:
                        self._publish_result(done_job, res)
                active_pairs = [(job_by_slot[id(s)], s) for s in still_active]
        except BaseException as exc:
            with self._condition:
                self._last_error = f"{type(exc).__name__}: {exc}"
            for job in owned_jobs:
                if not job.future.done():
                    job.future.set_exception(exc)
            raise
        finally:
            batch_cache = None
            for _, slot in active_pairs:
                slot.cache = None
            for job in owned_jobs:
                if not job.future.done():
                    if job.request.cancel_requested():
                        job.future.set_exception(self._cancel_exc(job.request))
                    else:
                        job.future.set_exception(
                            RuntimeError(
                                f"Inkling batch job {job.request.request_id} ended without result"
                            )
                        )
            with self._condition:
                self._active_count = 0

    def pump_once(self, *, wait: bool = False) -> bool:
        jobs = self._pop_pending(self.decode_batch_max, wait=wait)
        if not jobs:
            return False
        if len(jobs) == 1:
            self._run_solo(jobs[0])
            return True
        # Price the padded batch merge before admitting concurrent slots; any
        # candidate that would exceed safe memory headroom stays queued to run
        # serially after the current batch/solo turn finishes.
        admitted: list[_ServiceJob] = [jobs[0]]
        deferred: list[_ServiceJob] = []
        for cand in jobs[1:]:
            if self._can_admit_concurrent(
                admitted + [cand],
                existing_batch_size=0,
                existing_max_len=0,
            ):
                admitted.append(cand)
            else:
                deferred.append(cand)
        if deferred:
            self._requeue_front(deferred)
        if len(admitted) == 1:
            self._run_solo(admitted[0])
        else:
            self._run_continuous(admitted)
        return True

    def _pump(self) -> None:
        try:
            while self.pump_once(wait=True):
                continue
        finally:
            schedule = False
            with self._condition:
                self._pump_scheduled = False
                if self._pending and not self._shutdown:
                    self._pump_scheduled = True
                    schedule = True
                self._condition.notify_all()
            if schedule:
                self._schedule_pump()

    def _fail_pending(self, exc: BaseException) -> None:
        with self._condition:
            pending = list(self._pending)
            self._pending.clear()
            self._pump_scheduled = False
            self._last_error = f"{type(exc).__name__}: {exc}"
        for job in pending:
            if not job.future.done():
                job.future.set_exception(exc)

    def shutdown(self) -> None:
        with self._condition:
            self._shutdown = True
            pending = list(self._pending)
            self._pending.clear()
            self._condition.notify_all()
        for job in pending:
            if job.request.cancel_event is not None:
                job.request.cancel_event.set()
            if not job.future.done():
                job.future.set_exception(self._cancel_exc(job.request))
