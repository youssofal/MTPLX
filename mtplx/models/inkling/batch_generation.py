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
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
import logging
import os
from threading import Condition, Event
import time
from typing import Any, Callable, Sequence

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache

from mtplx.attention_context import attention_phase
from mtplx.context_copy import JoinedTokens
from mtplx.decode_timing import decode_rate
from mtplx.engine.site import private_copy
from mtplx.model_scheduler import current_owner_scheduler
from mtplx.generation import (
    ClientControlledDraw,
    GenerationFinalState,
    GenerationStats,
    PostcommitAbort,
    _commit_ar_prompt_state,
    _default_stop_tokens,
    _eval as settle_owner_work,
    _finish_reason_from_tokens,
    _prefill_chunk_size,
    _sample_from_logits,
    prefill_chunk_size_override,
    restore_or_prefill_prompt_state,
)
from mtplx.one_copy import one_copy_store
from mtplx.token_ids import token_id_bytes
from mtplx.sampling import (
    NonFiniteLogitsError,
    SamplerConfig,
    SparseDistribution,
    client_controls,
    distribution_from_logits,
    min_p_filter,
    sample_from_distribution,
    verify_one_token,
)
from mtplx.thinking_guard import ThinkingGuard

from . import default_draft_depth
from .cache import (
    _inkling_global_kv_bytes_per_token,
    _inkling_slot_fixed_bytes,
    cache_arrays,
    commit_fast_batch_kv,
    ensure_fast_batch_kv,
    estimate_batch_kv_growth_bytes,
    estimate_inkling_batch_kv_bytes,
    extend_inkling_batch_cache,
    extract_inkling_batch_cache,
    filter_inkling_batch_cache,
    materialize_inkling_batch_cache,
    merge_inkling_caches,
    prompt_rows,
    resolve_inkling_batch_prefill_chunk,
)

# Relative/absolute tolerance for detecting FP32 nucleus/cutoff boundary rounding
# (e.g. logits [0, 0, -20] at top_p=0.5 where FP32 rounds 2+exp(-20) to 2.0).
_FP32_TOP_P_BOUNDARY_EPS = 1e-5
# Largest top_k kept on the compact host-sparse lane; larger valid top_k values
# route to the GPU full-vocab lane so huge candidate lists never cross to CPU.
_MAX_SPARSE_TOPK = 512
from .copy_draft import PromptCopy, SessionPromptIndexes
from .customer_controls import RepetitionOutput
from .dflash2.config import configured_tree_width_cap, dflash2_mode
from .dflash2.history import DraftPromptBank, finish_prefill, measure_prefill, prompt_bank, record_prefill
from .dflash2.batch_decision import verify_unfiltered_batch
from .dflash2.bridge import GPU_VERIFY_ENV, gpu_verify_enabled
from .dflash2.batch_replay import batch_draft_candidate, qualified_batch_default, replay_draft_batch
from .dflash2.model import DFlash2Drafter
from .dflash2.tree import (
    CandidateLattice,
    DraftTree,
    TreeCalib,
    build_draft_tree,
    max_tree_width_for_context,
    splice_copy_chain,
    verify_tree,
    verify_tree_greedy,
)
from .fast.batch_kernels import (
    MAX_FAST_BATCH_ROWS,
    _observe_dflash2_batch_committed,
    batch_commit_step,
    batch_fast_verify_enabled,
    batch_fast_verify_forced,
    batch_native_replay_enabled,
    batch_tree_commit_step,
    batch_tree_verify_step,
    batch_verify_step,
    pregrow_fast_batch_kv,
)
from .fast.state import BANK_STEP, round_up
from .protocol import completion_text
from .runtime import observe_dflash2_prefill

_LOG = logging.getLogger(__name__)

BATCH_DFLASH2_ENV = "MTPLX_INKLING_BATCH_DFLASH2"
BATCH_DFLASH2_WIDTH_ENV = "MTPLX_INKLING_BATCH_DFLASH2_WIDTH"
MAX_BATCH_DFLASH2_SLOTS = 8
_BATCH_DFLASH2_OFF_VALUES = ("0", "off", "false", "no")


def batch_dflash2_enabled() -> bool:
    """Whether batched DFlash2 tree speculative decoding is enabled (default ON)."""
    if os.environ.get(BATCH_DFLASH2_ENV, "1").strip().lower() in _BATCH_DFLASH2_OFF_VALUES:
        return False
    return dflash2_mode() != "off"


def _batch_dflash2_width_override() -> int | None:
    raw = os.environ.get(BATCH_DFLASH2_WIDTH_ENV, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    return max(2, min(val, 32))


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
    speculation_callback: Callable[[str | None], None] | None = None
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
    defer_reply: bool = False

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
    final_state: GenerationFinalState | _InklingReply | None = None


@dataclass(slots=True)
class _InklingReply:
    """One detached row. Only the stream writer can consume a deferred reply."""

    cache: list[Any] | None
    bank: DraftPromptBank
    prompt_ids: list[int]
    vision_splice: Any
    generated_token_ids: tuple[int, ...]
    finish_reason: str
    prompt_boundary_logits: Any
    prompt_gdn_boundaries: tuple

    @property
    def safe_to_commit(self):
        # The history gate checks the written ids before the owner runs the
        # pending anchor. Only the completed GenerationFinalState can be banked.
        return self.cache is not None

    def finish_inkling_reply(self, rt, *, logits=None, hidden=None, peers=True, cancel=None):
        cache, self.cache = self.cache, None
        if cache is None:
            return None, "already_consumed"
        if logits is None:
            with attention_phase("decode_verify"), observe_dflash2_prefill(self.bank.ctx):
                logits, hidden = rt.forward_ar(
                    mx.array([[self.generated_token_ids[-1]]]), cache=cache, logits_keep=1, return_hidden=True
                )
        if logits is None or hidden is None:
            return None, "missing_final_row"
        if peers:
            mx.async_eval(logits, hidden, cache_arrays(cache))
        else:
            settle_owner_work(logits, hidden, cache_arrays(cache))
        if cancel is not None and cancel.is_set():
            return None, "cancelled"
        end = len(self.prompt_ids) + len(self.generated_token_ids)
        ring = self.bank.final_snapshot(self.prompt_ids, self.vision_splice, self.generated_token_ids)
        if ring is None or any(getattr(c, "offset", end) != end for c in cache):
            return None, "unpaired_state"
        return GenerationFinalState(
            cache, logits, hidden, None, self.generated_token_ids, True, self.finish_reason,
            prompt_boundary_logits=self.prompt_boundary_logits,
            prompt_gdn_boundaries=self.prompt_gdn_boundaries,
            final_block_draft_ring=ring,
        ), None


class _BatchSlot:
    """Per-request mutable state held inside an active Inkling batch."""

    def __init__(
        self,
        request: InklingBatchRequest,
        *,
        stop_tokens: frozenset[int],
        verify_rows: int,
        prompt_indexes: SessionPromptIndexes | None,
        prompt_copy: PromptCopy | None = None,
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
        self.copy = prompt_copy or PromptCopy(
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
        self.slot_error: BaseException | None = None
        self.isolate_errors: bool = False
        self.defer_prompt_commit: bool = False
        self.prefill_chunk_size: int | None = None
        self.prefill_steps = []
        self._pending_prompt_commit: Any = None
        self.reply_bank: DraftPromptBank | None = None
        self.prompt_boundary_logits = None
        self.prompt_boundaries = ()
        self.reply_growth_check = None
        self.final_state: GenerationFinalState | _InklingReply | None = None
        self.dflash_ctx: Any = None
        self.dflash_history: dict[str, Any] = {}
        self.dflash_calib: TreeCalib | None = None
        self.dflash2_rounds_run: int = 0
        self.dflash_decisions = Counter()
        self.dflash_widths = Counter()
        self.dflash_native_widths = Counter()
        self.dflash_verify_widths = Counter()
        self.dflash_native_verify_widths = Counter()
        self.dflash2_draft_native: int = 0
        self.dflash2_draft_total: int = 0
        self.dflash2_verify_native: int = 0
        self.dflash2_verify_total: int = 0
        self.dflash2_decline_counters: dict[str, int] = {}
        self.live_speculation_mode: str | None = None

    def adopt_prompt(self, prompt) -> None:
        self.cache = prompt.trunk_cache
        self.prompt_eval_time_s = float(prompt.prompt_eval_time_s)
        self.cached_tokens = int(prompt.cached_tokens)
        self.suffix_tokens = int(prompt.suffix_tokens)
        self.cache_hit = bool(prompt.cache_hit)
        self.cache_source = str(prompt.cache_source or "none")
        self.ssd_cache_hit = bool(prompt.ssd_cache_hit)
        self.ssd_cached_tokens = int(prompt.ssd_cached_tokens)
        self.ssd_restore_s = float(prompt.ssd_restore_s)
        self.cache_restore_time_s = float(prompt.cache_restore_time_s)
        self.cache_miss_reason = prompt.cache_miss_reason
        self.restore_mode = str(prompt.restore_mode or "cold")

    @property
    def remaining(self) -> int:
        return max(0, self.request.max_tokens - len(self.tokens))

    @property
    def steer_active(self) -> bool:
        return self.guard is not None and self.guard.steering_active

    @property
    def is_standard_sampled(self) -> bool:
        """True for standard temperature (+ optional top_k/top_p/min_p) sampling
        with no constraint, additive/repetition penalties, logit_bias, or active steering."""
        return (
            float(self.sampler.temperature) > 0.0
            and self.request.constraint is None
            and not self.has_penalties
            and not self.steer_active
            and (self.controls is None or self.controls.names == ("min_p",))
        )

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
            row_np = np.asarray(
                self.controls.rows(row.reshape(1, -1), defer_min_p=True)[0].astype(mx.float32)
            )
            probs = distribution_from_logits(
                row_np,
                self.sampler,
                token_counts=self.counts,
                penalty_overlay=overlay,
            )
            if float(self.sampler.min_p or 0.0) > 0.0 and float(self.sampler.temperature) > 0.0:
                probs = min_p_filter(probs, float(self.sampler.min_p))
            return probs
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

    def draw_exact_fp64(
        self, row_logits: mx.array, *, working: list[int] | None = None
    ) -> int:
        """Draw one token using the exact FP64 reference distribution."""
        probs = self.target_distribution(row_logits, working=working)
        token = sample_from_distribution(probs, self.rng)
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
        if self.request.cancel_requested():
            self.cancelled = True
            return
        now = time.perf_counter()
        self.token_times.extend([now] * len(emitted))
        if self.repetition is not None:
            try:
                self.repetition.stream(self.tokens)
            except BaseException as exc:
                self.callback_error = exc
                self.cancelled = True
                if self.request.cancel_event is not None:
                    self.request.cancel_event.set()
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

    def set_speculation_mode(self, mode: str | None) -> None:
        self.live_speculation_mode = mode
        cb = self.request.speculation_callback
        if cb is not None and not self.request.cancel_requested():
            cb(mode)

    def should_stop(self) -> bool:
        if self.slot_error is not None or self.callback_error is not None:
            return True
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

    def flush_prompt_commit(self, rt: Any) -> None:
        """Publish a deferred prompt-boundary bank lease once caches are merged/isolated."""
        if self._pending_prompt_commit is None:
            return
        prompt, bank = self._pending_prompt_commit
        self._pending_prompt_commit = None
        req = self.request
        # Cancellation must return a consumed lease. Its frozen prompt is safe,
        # but an unowned cancelled request has nothing to publish.
        if (self.cancelled or req.cancel_requested() or self.callback_error or self.slot_error) and not (
            one_copy_store(rt) and self.restore_mode.endswith("reference_lease")
        ):
            return
        self.prompt_commit = _commit_ar_prompt_state(
            rt,
            self.prompt_ids,
            prompt,
            session_bank=bank,
            session_id=req.session_id,
            template_hash=req.session_template_hash,
            draft_head_identity=req.session_draft_head_identity,
            policy_fingerprint=req.session_policy_fingerprint,
            vision_splice=req.vision_splice,
        )
        if isinstance(bank, DraftPromptBank) and bank.saved_prompt_boundaries:
            self.prompt_boundaries = bank.saved_prompt_boundaries
            if isinstance(self.final_state, (_InklingReply, GenerationFinalState)):
                self.final_state.prompt_gdn_boundaries = self.prompt_boundaries
                if isinstance(self.final_state, GenerationFinalState):
                    bank.refresh_reply_anchor(self.final_state.final_block_draft_ring, len(self.tokens))

    def capture_reply(self, rt, cache, *, logits=None, hidden=None, peers=False):
        """Finish the pending token exactly once, as in the single-stream decoder."""
        if self.request.cancel_requested():
            self.cancelled = True
            return
        ctx = self.dflash_ctx
        end = len(self.prompt_ids) + len(self.tokens)
        offset = end - int(logits is None)
        if ctx.logical_len != offset or any(getattr(c, "offset", offset) != offset for c in cache):
            self.decline_reply("offset_mismatch")
            return
        reply = _InklingReply(
            cache, self.reply_bank, self.prompt_ids, self.request.vision_splice, tuple(self.tokens),
            _finish_reason_from_tokens(self.tokens, stop_token_ids=self.stop, max_tokens=self.request.max_tokens),
            self.prompt_boundary_logits, self.prompt_boundaries,
        )
        if peers and logits is None and self.request.defer_reply:
            # Enqueue the private copy before filtering. Native replay waits
            # for its inputs, so leave the anchor to the existing final writer.
            mx.async_eval(cache_arrays(cache))
            self.final_state = reply
            self.dflash_history["reply_pending"] = True
            return
        self.final_state, reason = reply.finish_inkling_reply(
            rt, logits=logits, hidden=hidden, peers=peers, cancel=self.request.cancel_event
        )
        if reason == "cancelled":
            self.cancelled = True
        elif reason:
            self.decline_reply(reason)

    def decline_reply(self, reason):
        self.dflash_history["reply_decline"] = reason
        self.dflash2_decline_counters["dflash2_reply_" + reason] = 1
        _LOG.warning("Inkling batch reply checkpoint declined: %s", reason)

    def finalize(self, rt: Any, *, effective_depth: int) -> InklingBatchResult:
        if (
            self.repetition is not None
            and not self.cancelled
            and self.callback_error is None
            and self.slot_error is None
        ):
            try:
                self.repetition.stream(self.tokens, flush=True)
            except BaseException as exc:
                self.callback_error = exc
                self.cancelled = True
                if self.request.cancel_event is not None:
                    self.request.cancel_event.set()
            if self.guard is not None and self.callback_error is None:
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
        if self.cache is not None and self.can_capture_reply():
            self.capture_reply(rt, self.cache)
        if self.cancelled or self.request.cancel_requested():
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
        final_state = self.final_state if self.can_capture_reply() else None
        self.reply_bank = self.final_state = None
        completed_s = time.perf_counter()
        elapsed_s = max(0.0, completed_s - self.created_s)
        decode_start = self.decode_started_s or completed_s
        decode_s = max(0.0, completed_s - decode_start)
        has_spec = rt.drafter is not None or self.dflash2_rounds_run > 0
        spec_depth = (
            effective_depth
            if (rt.drafter is not None and effective_depth > 0)
            else (
                max(1, int(getattr(getattr(rt, "dflash2", None), "max_tree_width", 2)) - 1)
                if self.dflash2_rounds_run > 0
                else 0
            )
        )
        dflash2_batch_stage: dict[str, Any] = {}
        if self.dflash2_rounds_run > 0:
            from mtplx.engine.contracts import (
                compute_native_round_pct as _compute_native_round_pct,
                compute_stage_native_pct as _compute_stage_native_pct,
            )

            dn = int(self.dflash2_draft_native)
            dt = int(self.dflash2_draft_total)
            vn = int(self.dflash2_verify_native)
            vt = int(self.dflash2_verify_total)
            dp = _compute_stage_native_pct(dn, dt)
            vp = _compute_stage_native_pct(vn, vt)
            op = _compute_native_round_pct(
                draft_native_rounds=dn,
                draft_total_rounds=dt,
                verify_native_rounds=vn,
                verify_total_rounds=vt,
                require_draft=True,
            )
            declines = dict(sorted(self.dflash2_decline_counters.items()))
            top_decline = max(declines, key=lambda k: declines[k]) if declines else None
            draft_pct = round(dp, 4) if dp is not None else None
            verify_pct = round(vp, 4) if vp is not None else None
            overall_pct = round(op, 4) if op is not None else None
            dflash2_batch_stage = {
                "executed_speculation_mode": "block-drafter",
                "inkling_target_draw": "dflash2_tree_verify",
                "total_rounds": vt,
                "native_rounds": min(dn, vn) if (dt > 0 and vt > 0) else 0,
                "native_round_pct": overall_pct,
                "draft_native_rounds": dn,
                "draft_total_rounds": dt,
                "draft_native_pct": draft_pct,
                "verify_native_rounds": vn,
                "verify_total_rounds": vt,
                "verify_native_pct": verify_pct,
                "decline_counters": declines,
                "round_decline_counters": dict(declines),
                "top_decline_reason": top_decline,
                "v3_runtime_receipt": {
                    "executed_speculation_mode": "block-drafter",
                    "draft_native_rounds": dn,
                    "draft_total_rounds": dt,
                    "draft_native_pct": draft_pct,
                    "verify_native_rounds": vn,
                    "verify_total_rounds": vt,
                    "verify_native_pct": verify_pct,
                    "native_round_pct": overall_pct,
                    "decline_counters": dict(declines),
                    "top_decline_reason": top_decline,
                },
                "inkling_draft_sampling": {
                    "drafter": "dflash2", "history": self.dflash_history, "copy": self.copy.tree_sources,
                    "decisions": dict(self.dflash_decisions),
                    "widths": dict(self.dflash_widths), "native_draft_widths": dict(self.dflash_native_widths),
                    "verify_widths": dict(self.dflash_verify_widths),
                    "native_verify_widths": dict(self.dflash_native_verify_widths),
                },
            }
        elif self.dflash_history:
            dflash2_batch_stage["inkling_draft_sampling"] = {"history": self.dflash_history}
            declines = dict(self.dflash2_decline_counters)
            if self.dflash_history.get("decline"):
                declines.setdefault("dflash2_" + self.dflash_history["decline"], 1)
            if declines:
                dflash2_batch_stage.update(
                    decline_counters=declines, round_decline_counters=dict(declines),
                    top_decline_reason=max(declines, key=declines.get),
                )
        stats = GenerationStats(
            mode="mtp" if has_spec else "ar",
            generated_tokens=len(self.tokens),
            elapsed_s=elapsed_s,
            tok_s=len(self.tokens) / max(elapsed_s, 1e-9),
            decode_elapsed_s=decode_s,
            decode_tok_s=decode_rate(len(self.tokens), decode_s, initial_tokens=0) or 0.0,
            end_to_end_tok_s=len(self.tokens) / max(elapsed_s, 1e-9),
            runtime_mtp_enabled=has_spec,
            draft_head_installed=has_spec,
            drafted_tokens=self.drafted,
            accepted_drafts=self.accepted,
            rejected_drafts=self.rejects,
            draft_time_s=self.draft_s,
            verify_time_s=self.verify_s,
            verify_forward_time_s=self.verify_forward_s,
            verify_calls=self.rounds,
            speculative_depth=spec_depth,
            prompt_eval_time_s=self.prompt_eval_time_s,
            prompt_tps=self.suffix_tokens / max(self.prompt_eval_time_s, 1e-9),
            cached_tokens=self.cached_tokens,
            new_prefill_tokens=self.suffix_tokens,
            prefill_chunk_size=(
                int(self.prefill_chunk_size)
                if self.prefill_chunk_size is not None
                else _prefill_chunk_size()
            ),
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
            inkling_output_ids_sha256=(
                hashlib.sha256(token_id_bytes(self.tokens)).hexdigest()
                if os.environ.get("MTPLX_INKLING_RECEIPT_TOKEN_HASH") == "1" else None
            ),
            constraint_active=self.request.constraint is not None,
            constraint_completed=getattr(self.request.constraint, "completed", None),
            constraint_masked_steps=getattr(self.request.constraint, "masked_steps", 0),
            constraint_mask_time_s=getattr(self.request.constraint, "mask_time_s", 0.0),
            thinking_guard=(self.guard.summary() if self.guard is not None else {}),
            **dflash2_batch_stage,
            **control_stats,
            **self.copy.finish(len(self.tokens)),
        )
        record_prefill(stats, self.prefill_steps)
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
            final_state=final_state,
        )

    def can_capture_reply(self) -> bool:
        return (
            self.reply_bank is not None and self.dflash_ctx is not None and bool(self.tokens)
            and not self.cancelled and not self.request.cancel_requested()
            and self.callback_error is None and self.slot_error is None
            and (self.repetition is None or self.repetition.result is None)
        )


def _slot_dflash2_eligible(slot: _BatchSlot) -> bool:
    """Whether ``slot`` supports exact lossless batched DFlash2 tree decode."""
    return (
        slot.request.constraint is None
        and not slot.has_penalties
        and not slot.steer_active
        and slot.request.draft_sampler is None
        and (slot.controls is None or slot.controls.names == ("min_p",))
    )


def _batch_can_use_dflash2(rt: Any, active: Sequence[_BatchSlot]) -> bool:
    """Whether the current active batch should run on batched DFlash2 tree decode."""
    if not active or len(active) > MAX_BATCH_DFLASH2_SLOTS:
        return False
    if not batch_dflash2_enabled():
        return False
    dflash2 = getattr(rt, "dflash2", None)
    if dflash2 is None or getattr(dflash2, "drafter", None) is None:
        return False
    model = getattr(rt, "model", None)
    if (
        model is None
        or not hasattr(model, "visit_order")
        or not hasattr(model, "layers")
        or not hasattr(model, "embed_tokens")
        or not hasattr(model, "unembed")
    ):
        return False
    return all(
        slot.dflash_ctx is not None and _slot_dflash2_eligible(slot)
        for slot in active
    )


def _choose_batch_dflash2_width(
    dflash2: Any,
    active: Sequence[_BatchSlot],
    *,
    copy_active: bool = False,
) -> int:
    """Select per-slot DFlash2 tree width ``W_slot`` keeping ``B * W_slot <= 32``."""
    B = max(1, len(active))
    max_rem = max((slot.remaining for slot in active), default=0)
    if max_rem <= 1:
        return 1

    dflash2_cap = max(2, min(int(getattr(dflash2, "max_tree_width", 16)), 32))
    override = _batch_dflash2_width_override()
    if override is not None:
        base_w = override
    elif B == 1:
        base_w = min(dflash2_cap, 8)
    elif B == 2:
        base_w = 8
    elif B == 3:
        base_w = 6
    elif B == 4:
        base_w = 6
    elif B <= 8:
        base_w = 4
    else:
        base_w = max(2, min(32, MAX_FAST_BATCH_ROWS) // B)

    max_rows_w = max(1, min(32, MAX_FAST_BATCH_ROWS) // B)
    env_cap = configured_tree_width_cap()
    max_ctx = max((len(slot.prompt_ids) + len(slot.tokens) for slot in active), default=0)
    budget = getattr(dflash2, "budget", None)
    ctx_cap = max_tree_width_for_context(
        max_ctx,
        max_width=dflash2_cap,
        nax=bool(getattr(budget, "nax", True)),
        copy_active=bool(copy_active),
        long_global_tiled=bool(getattr(budget, "long_global_tiled", False)),
    )
    cap = min(base_w, max_rows_w, dflash2_cap, ctx_cap)
    if env_cap is not None:
        cap = min(cap, int(env_cap))
    return max(2, cap) if max_rows_w >= 2 else 1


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

    admitted_width, explicit_width, _max_exec_rows = resolve_inkling_batch_prefill_chunk(
        rt, len(slot.prompt_ids)
    )
    slot.prefill_chunk_size = int(admitted_width)

    dflash2 = getattr(rt, "dflash2", None)
    want_dflash2 = (
        dflash2 is not None
        and getattr(dflash2, "drafter", None) is not None
        and batch_dflash2_enabled()
        and _slot_dflash2_eligible(slot)
    )
    if want_dflash2:
        slot.dflash_ctx = dflash2.make_context()
        slot.dflash_calib = TreeCalib()

    prompt = None
    if req.vision_splice is not None or (getattr(rt, "tokenizer", None) is not None and hasattr(rt, "forward_ar")):
        if req.vision_splice is not None and req.vision_splice.cursor:
            req.vision_splice.reset()
        bank = prompt_bank(rt, req.session_bank, slot.dflash_ctx, len(slot.prompt_ids), slot.dflash_history)
        try:
            prefill_obs = (
                observe_dflash2_prefill(slot.dflash_ctx, total_tokens=len(slot.prompt_ids))
                if slot.dflash_ctx is not None
                else nullcontext()
            )
            with (
                prompt_rows(len(slot.prompt_ids)),
                prefill_chunk_size_override(admitted_width, explicit=explicit_width),
                prefill_obs,
                measure_prefill(slot.dflash_ctx, req.prefill_callback) as (progress, slot.prefill_steps),
            ):
                prompt = restore_or_prefill_prompt_state(
                    rt,
                    slot.prompt_ids,
                    mtp_history_policy="cycle",
                    session_bank=bank,
                    session_id=req.session_id,
                    restore_mode=req.session_restore_mode,
                    template_hash=req.session_template_hash,
                    draft_head_identity=req.session_draft_head_identity,
                    policy_fingerprint=req.session_policy_fingerprint,
                    prefill_callback=progress,
                    capture_hidden=(req.session_bank is not None or slot.dflash_ctx is not None),
                    store_prefix_snapshot=False,
                    vision_splice=req.vision_splice,
                    abort_check=_slot_abort_check,
                )
        except PostcommitAbort:
            if req.cancel_requested():
                slot.cancelled = True
                slot.finished = True
                slot.cache = None
                slot.dflash_ctx = None
                return
            raise
        slot.adopt_prompt(prompt)
        logits = prompt.logits
        hidden = prompt.hidden
    else:
        t0 = time.perf_counter()
        cache = rt.make_cache()
        prefill_obs = (
            observe_dflash2_prefill(slot.dflash_ctx, total_tokens=len(slot.prompt_ids))
            if slot.dflash_ctx is not None
            else nullcontext()
        )
        with prompt_rows(len(slot.prompt_ids)), prefill_obs:
            if slot.dflash_ctx is not None:
                res = rt.forward_ar(
                    mx.array([slot.prompt_ids], dtype=mx.int32),
                    cache=cache,
                    return_hidden=True,
                    logits_keep=1,
                )
                if isinstance(res, tuple) and len(res) == 2:
                    logits, hidden = res
                else:
                    logits, hidden = res, None
            else:
                logits = rt.forward_ar(
                    mx.array([slot.prompt_ids], dtype=mx.int32),
                    cache=cache,
                    logits_keep=1,
                )
                hidden = None
        settle_owner_work(logits, cache_arrays(cache))
        slot.cache = cache
        slot.prompt_eval_time_s = time.perf_counter() - t0
    slot.dflash_ctx = finish_prefill(
        rt, slot.dflash_ctx, hidden, len(slot.prompt_ids), slot.cached_tokens,
        slot.suffix_tokens, slot.dflash_history,
    )
    prefill_async = (
        cache_arrays(slot.cache[rt.trunk_entries :])
        if rt.drafter is not None and slot.cache and len(slot.cache) > rt.trunk_entries
        else []
    )
    if isinstance(hidden, mx.array):
        prefill_async.append(hidden)
    if prefill_async:
        mx.async_eval(*prefill_async)
    if (prompt is not None and slot.dflash_ctx is not None and req.session_id
            and isinstance(bank, DraftPromptBank)):
        slot.reply_bank = bank
        slot.prompt_boundary_logits = prompt.logits
        slot.prompt_boundaries = bank.reply_prompt_boundaries(prompt.gdn_boundaries)
    if (
        prompt is not None
        and req.commit_prompt_state_to_bank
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
        # Re-bank the restored/prefilled prompt boundary. When batching
        # multiple slots together (``defer_prompt_commit=True``), defer
        # publishing the live cache until ``merge_inkling_caches`` has
        # captured each slot's independent state (and past active multi-slot
        # decode to avoid postcommit contention).
        if slot.defer_prompt_commit and isinstance(bank, DraftPromptBank):
            bank.freeze()
        slot._pending_prompt_commit = prompt, bank
        if not slot.defer_prompt_commit:
            slot.flush_prompt_commit(rt)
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
    if (
        slot.reply_bank is not None
        and not slot.finished
        and not slot.cancelled
        and not req.cancel_requested()
    ):
        slot.reply_bank.capture_reply_anchor(slot.prompt_boundaries, req.max_tokens)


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


def _sparse_distribution_from_topk_candidates(
    cand_ids_1d: np.ndarray,
    cand_vals_1d: np.ndarray,
    *,
    vocab_size: int,
    config: SamplerConfig,
    sum_exp_full: float | None,
) -> SparseDistribution | None:
    """Build an exact ``SparseDistribution`` from ``k_fetch`` GPU top-K candidates.

    Returns ``None`` on tie spillover at the K-th cutoff (when ``k_fetch < vocab_size``
    and the smallest fetched candidate ties the K-th value) or non-finite mass, so the
    caller falls back cleanly to full-vocab ``target_distribution`` on that row.
    """
    k_fetch = int(cand_ids_1d.shape[0])
    k = min(max(int(config.top_k or 0), 1), vocab_size)
    ids = np.asarray(cand_ids_1d, dtype=np.int64)
    vals = np.asarray(cand_vals_1d, dtype=np.float64)
    if np.any(np.isnan(vals)):
        return None
    v_max_raw = float(np.max(vals))
    if not np.isfinite(v_max_raw):
        return None

    # Exact deterministic tie-breaking: value desc, then vocab id asc.
    order = np.lexsort((ids, -vals))
    ids = ids[order]
    vals = vals[order]

    # Argpartition guarantees every unfetched token has logit <= vals[-1].
    # If vals[-1] < vals[k - 1] strictly, no unfetched token can tie the K-th value.
    if k_fetch < vocab_size and (k_fetch <= k or vals[-1] >= vals[k - 1]):
        return None

    top_ids = ids[:k]
    top_vals = vals[:k]
    temp = float(config.temperature)
    top_p = float(config.top_p)
    min_p = float(getattr(config, "min_p", 0.0) or 0.0)

    v_max = float(top_vals[0])
    shifted = (top_vals - v_max) / temp
    exp_k = np.exp(shifted)

    if 0.0 < top_p < 1.0:
        if sum_exp_full is None or not np.isfinite(sum_exp_full) or sum_exp_full <= 0.0:
            return None
        full_probs_k = exp_k / float(sum_exp_full)
        cum_before = np.empty(k, dtype=np.float64)
        cum_before[0] = 0.0
        if k > 1:
            np.cumsum(full_probs_k[:-1], out=cum_before[1:])
            # FP32 sum_exp_full rounding can flip a nucleus boundary tie (e.g.
            # logits [0, 0, -20] at top_p=0.5); fall back to exact FP64 for
            # those rare boundary rows only.
            if bool(np.any(np.abs(cum_before[1:] - top_p) <= _FP32_TOP_P_BOUNDARY_EPS)):
                return None
        keep = cum_before < top_p
        keep[0] = True
    else:
        keep = np.ones(k, dtype=bool)

    kept_ids = top_ids[keep]
    kept_exp = exp_k[keep]
    pos = np.isfinite(kept_exp) & (kept_exp > 0.0)
    if not np.any(pos):
        return None
    kept_ids = kept_ids[pos]
    kept_exp = kept_exp[pos]
    total = float(kept_exp.sum())
    if not np.isfinite(total) or total <= 0.0:
        return None
    probs = kept_exp / total

    if min_p > 0.0:
        keep_m = probs >= min_p * float(probs.max())
        kept_ids = kept_ids[keep_m]
        probs = probs[keep_m]
        total_m = float(probs.sum())
        if not np.isfinite(total_m) or total_m <= 0.0:
            return None
        probs = probs / total_m

    id_order = np.argsort(kept_ids)
    return SparseDistribution(kept_ids[id_order], probs[id_order], vocab_size)


def _verify_sparse_target_with_q_subset(
    target_p: SparseDistribution,
    q_d: float,
    q_on_target: np.ndarray,
    draft_token: int,
    rng: np.random.Generator,
) -> tuple[int, bool]:
    """Exact ``verify_one_token`` for sparse ``target_p`` given only ``q(d_tok)`` and
    ``q(x)`` on ``supp(target_p)`` (since ``max(p(x) - q(x), 0) == 0`` outside support)."""
    p_d = target_p.probability(draft_token)
    if q_d <= 0.0:
        accept_p = 1.0 if p_d > 0.0 else 0.0
    else:
        accept_p = min(1.0, p_d / q_d)
    if float(rng.random()) <= accept_p:
        return int(draft_token), True
    residual = np.maximum(target_p.probs - np.asarray(q_on_target, dtype=np.float64), 0.0)
    residual = np.where(np.isfinite(residual) & (residual > 0.0), residual, 0.0)
    total = float(residual.sum())
    if not np.isfinite(total) or total <= 0.0:
        return sample_from_distribution(target_p, rng), False
    keep = residual > 0.0
    res_dist = SparseDistribution(
        target_p.token_ids[keep], residual[keep] / total, target_p.vocab_size
    )
    return sample_from_distribution(res_dist, rng), False


def _extract_gpu_topk_target(
    logits: mx.array,
    topk_slots: list[tuple[int, _BatchSlot]],
) -> tuple[mx.array, mx.array, mx.array | None, mx.array]:
    """Lazily extract compact ``[N, W, k_fetch]`` top-K candidates on GPU for all
    standard-sampled ``top_k > 0`` slots in ONE vectorized pass (zero syncs)."""
    B = int(logits.shape[0])
    V = int(logits.shape[-1])
    idxs = [b for b, _ in topk_slots]
    if len(idxs) == B and idxs == list(range(B)):
        sel = logits
    else:
        sel = logits[mx.array(idxs, dtype=mx.int32)]

    k_max = max(int(s.sampler.top_k) for _, s in topk_slots)
    k_fetch = min(V, k_max + 4)

    z_max = mx.max(sel, axis=-1, keepdims=True)
    row_bad = mx.logical_or(mx.any(mx.isnan(sel), axis=-1), mx.isinf(z_max[..., 0]))

    if k_fetch < V:
        top_ids = mx.argpartition(-sel, kth=k_fetch - 1, axis=-1)[..., :k_fetch]
        top_vals = mx.take_along_axis(sel, top_ids, axis=-1).astype(mx.float32)
    else:
        top_ids = mx.broadcast_to(
            mx.arange(V, dtype=mx.uint32)[None, None, :], sel.shape
        )
        top_vals = sel.astype(mx.float32)

    need_top_p = any(0.0 < float(s.sampler.top_p) < 1.0 for _, s in topk_slots)
    if need_top_p:
        inv_t = mx.array(
            [1.0 / float(s.sampler.temperature) for _, s in topk_slots],
            dtype=mx.float32,
        )[:, None, None]
        shifted = (sel.astype(mx.float32) - z_max.astype(mx.float32)) * inv_t
        sum_exp = mx.sum(mx.exp(shifted), axis=-1)
    else:
        sum_exp = None

    return top_ids, top_vals, sum_exp, row_bad


def _gpu_full_probs_from_logits(
    sel: mx.array,
    configs: list[SamplerConfig],
    *,
    return_ambiguous: bool = False,
) -> tuple[mx.array, mx.array] | tuple[mx.array, mx.array, mx.array]:
    """Lazily compute exact full-vocab filtered probabilities on GPU for standard
    samplers (``temperature > 0``, optional ``top_k``, optional ``top_p < 1.0``,
    optional ``min_p > 0.0``).

    ``sel`` has shape ``[N, V]`` (2D) or ``[N, W, V]`` (3D). Returns ``(probs, row_bad)``,
    or ``(probs, row_bad, row_ambig)`` when ``return_ambiguous=True`` so rare rows near
    an FP32 ``top_p`` / ``top_k`` / ``min_p`` cutoff boundary fall back to exact FP64.
    """
    V = int(sel.shape[-1])
    ndim = sel.ndim
    row_f32 = sel.astype(mx.float32)
    z_max = mx.max(row_f32, axis=-1, keepdims=True)
    row_bad = mx.logical_or(mx.any(mx.isnan(row_f32), axis=-1), mx.isinf(z_max[..., 0]))
    inv_t_vals = [1.0 / max(float(c.temperature), 1e-12) for c in configs]
    inv_t = mx.array(inv_t_vals, dtype=mx.float32)
    inv_t = inv_t[:, None] if ndim == 2 else inv_t[:, None, None]
    probs = mx.softmax((row_f32 - z_max) * inv_t, axis=-1)
    row_ambig = mx.zeros(row_bad.shape, dtype=mx.bool_)

    need_top_p = any(0.0 < float(c.top_p) < 1.0 for c in configs)
    need_top_k = any(0 < int(c.top_k or 0) < V for c in configs)
    if need_top_p or need_top_k:
        pos_idx = mx.arange(V, dtype=mx.int32)
        pos_idx = pos_idx[None, :] if ndim == 2 else pos_idx[None, None, :]
        order = mx.argsort(-probs, axis=-1)
        sorted_p = mx.take_along_axis(probs, order, axis=-1)
        prev_sorted_p = mx.concatenate([sorted_p[..., :1], sorted_p[..., :-1]], axis=-1)
        keep_s = mx.ones(probs.shape, dtype=mx.bool_)

        if need_top_k:
            k_arr = mx.array(
                [int(c.top_k) if 0 < int(c.top_k or 0) < V else V for c in configs],
                dtype=mx.int32,
            )
            k_arr = k_arr[:, None] if ndim == 2 else k_arr[:, None, None]
            keep_k = pos_idx < k_arr
            keep_s = mx.logical_and(keep_s, keep_k)
            if return_ambiguous:
                at_k_cut = mx.logical_and(k_arr < V, pos_idx == k_arr)
                k_tie = mx.any(
                    mx.logical_and(
                        at_k_cut,
                        (prev_sorted_p - sorted_p)
                        <= _FP32_TOP_P_BOUNDARY_EPS * mx.maximum(prev_sorted_p, 1e-30),
                    ),
                    axis=-1,
                )
                row_ambig = mx.logical_or(row_ambig, k_tie)
        else:
            keep_k = mx.ones(probs.shape, dtype=mx.bool_)

        if need_top_p:
            top_p_arr = mx.array([float(c.top_p) for c in configs], dtype=mx.float32)
            need_p = mx.array(
                [0.0 < float(c.top_p) < 1.0 for c in configs], dtype=mx.bool_
            )
            if ndim == 2:
                top_p_arr = top_p_arr[:, None]
                need_p = need_p[:, None]
            else:
                top_p_arr = top_p_arr[:, None, None]
                need_p = need_p[:, None, None]
            first_mask = pos_idx == 0
            cum_before = mx.cumsum(sorted_p, axis=-1) - sorted_p
            keep_p = mx.where(
                need_p, mx.logical_or(first_mask, cum_before < top_p_arr), True
            )
            keep_s = mx.logical_and(keep_s, keep_p)
            if return_ambiguous:
                after_first = mx.logical_and(keep_k, mx.logical_not(first_mask))
                near_p_cut = mx.logical_and(
                    after_first,
                    mx.abs(cum_before - top_p_arr) <= _FP32_TOP_P_BOUNDARY_EPS,
                )
                prev_keep_p = mx.concatenate(
                    [mx.ones_like(keep_p[..., :1]), keep_p[..., :-1]], axis=-1
                )
                at_p_cut = mx.logical_and(
                    after_first, mx.logical_and(prev_keep_p, mx.logical_not(keep_p))
                )
                tie_p_cut = mx.logical_and(
                    at_p_cut,
                    (prev_sorted_p - sorted_p)
                    <= _FP32_TOP_P_BOUNDARY_EPS * mx.maximum(prev_sorted_p, 1e-30),
                )
                p_ambig = mx.any(
                    mx.logical_and(need_p, mx.logical_or(near_p_cut, tie_p_cut)),
                    axis=-1,
                )
                row_ambig = mx.logical_or(row_ambig, p_ambig)

        kept_s = mx.where(keep_s, sorted_p, 0.0)
        filtered = mx.put_along_axis(mx.zeros_like(probs), order, kept_s, axis=-1)
        probs = filtered / mx.maximum(mx.sum(filtered, axis=-1, keepdims=True), 1e-38)

    if any(float(getattr(c, "min_p", 0.0) or 0.0) > 0.0 for c in configs):
        min_p_arr = mx.array(
            [float(getattr(c, "min_p", 0.0) or 0.0) for c in configs],
            dtype=mx.float32,
        )
        min_p_arr = min_p_arr[:, None] if ndim == 2 else min_p_arr[:, None, None]
        p_max = mx.max(probs, axis=-1, keepdims=True)
        thresh = min_p_arr * p_max
        if return_ambiguous:
            near_min_p = mx.any(
                mx.logical_and(
                    mx.logical_and(min_p_arr > 0.0, probs > 0.0),
                    mx.abs(probs - thresh)
                    <= _FP32_TOP_P_BOUNDARY_EPS * mx.maximum(p_max, 1e-30),
                ),
                axis=-1,
            )
            row_ambig = mx.logical_or(row_ambig, near_min_p)
        probs = mx.where(probs >= thresh, probs, 0.0)
        probs = probs / mx.maximum(mx.sum(probs, axis=-1, keepdims=True), 1e-38)

    if return_ambiguous:
        return probs, row_bad, row_ambig
    return probs, row_bad


def _gpu_sample_topk_draft_step(
    scores_2d: mx.array,
    configs: list[SamplerConfig],
    u_vals: list[float],
    *,
    return_bad: bool = False,
) -> tuple[mx.array, mx.array, mx.array] | tuple[mx.array, mx.array, mx.array, mx.array]:
    """Lazily compute exact top-K (+ top-P / min-P) draft distributions and draw one
    token per row on GPU with ZERO host syncs.

    Returns ``(top_ids [N, k_eff], q_probs [N, k_eff], chosen_tok [N])``, or
    ``(..., row_bad [N])`` when ``return_bad=True`` so non-finite draft rows are
    caught cleanly without silently emitting token 0.
    """
    N, V = int(scores_2d.shape[0]), int(scores_2d.shape[1])
    k_max = max(int(c.top_k) for c in configs)
    k_eff = min(V, k_max)

    scores_f32 = scores_2d.astype(mx.float32)
    z_max = mx.max(scores_f32, axis=-1, keepdims=True)
    raw_bad = mx.logical_or(mx.any(mx.isnan(scores_f32), axis=-1), mx.isinf(z_max[:, 0]))

    if k_eff < V:
        cand_ids = mx.argpartition(-scores_f32, kth=k_eff - 1, axis=-1)[:, :k_eff]
        cand_vals = mx.take_along_axis(scores_f32, cand_ids, axis=-1)
    else:
        cand_ids = mx.broadcast_to(mx.arange(V, dtype=mx.uint32)[None, :], (N, V))
        cand_vals = scores_f32

    ord_k = mx.argsort(-cand_vals, axis=-1)
    top_ids = mx.take_along_axis(cand_ids, ord_k, axis=-1)
    top_vals = mx.take_along_axis(cand_vals, ord_k, axis=-1)

    inv_t = mx.array(
        [1.0 / max(float(c.temperature), 1e-12) for c in configs], dtype=mx.float32
    )[:, None]
    top_k_arr = mx.array(
        [min(int(c.top_k), k_eff) for c in configs], dtype=mx.int32
    )[:, None]
    row_max = top_vals[:, :1]
    exp_k = mx.exp((top_vals - row_max) * inv_t)
    pos_range = mx.arange(k_eff, dtype=mx.int32)[None, :]
    keep = pos_range < top_k_arr

    if any(0.0 < float(c.top_p) < 1.0 for c in configs):
        top_p_arr = mx.array([float(c.top_p) for c in configs], dtype=mx.float32)[:, None]
        sum_exp = mx.sum(
            mx.exp((scores_f32 - row_max) * inv_t),
            axis=-1,
            keepdims=True,
        )
        full_p_k = exp_k / mx.maximum(sum_exp, 1e-38)
        cum_before = mx.cumsum(full_p_k, axis=-1) - full_p_k
        p_keep = mx.logical_or(pos_range == 0, cum_before < top_p_arr)
        keep = mx.logical_and(keep, p_keep)

    if any(float(getattr(c, "min_p", 0.0) or 0.0) > 0.0 for c in configs):
        min_p_arr = mx.array(
            [float(getattr(c, "min_p", 0.0) or 0.0) for c in configs],
            dtype=mx.float32,
        )[:, None]
        unnorm = mx.where(keep, exp_k, 0.0)
        keep = mx.logical_and(keep, unnorm >= min_p_arr * unnorm[:, :1])

    w = mx.where(keep, exp_k, 0.0)
    w_sum = mx.sum(w, axis=-1, keepdims=True)
    valid = mx.logical_and(mx.isfinite(w_sum), w_sum > 0.0)
    row_bad = mx.logical_or(raw_bad, mx.logical_not(valid[:, 0]))
    fallback_one_hot = mx.where(pos_range == 0, 1.0, 0.0)
    safe_w = mx.where(mx.logical_not(row_bad[:, None]), w, fallback_one_hot)
    q_probs = safe_w / mx.sum(safe_w, axis=-1, keepdims=True)

    # Exact inverse-CDF draw over contiguous positive prefix 0..last_pos using slot.draft_rng.
    cdf = mx.cumsum(q_probs, axis=-1)
    u_arr = mx.array(u_vals, dtype=mx.float32)[:, None]
    last_pos = mx.max(mx.where(q_probs > 0.0, pos_range, 0), axis=-1)
    chosen_pos = mx.minimum(
        mx.sum((cdf <= u_arr * cdf[:, -1:]).astype(mx.int32), axis=-1),
        last_pos,
    )
    chosen_tok = mx.take_along_axis(top_ids, chosen_pos[:, None], axis=-1)[:, 0].astype(
        mx.int32
    )
    if return_bad:
        return top_ids, q_probs, chosen_tok, row_bad
    return top_ids, q_probs, chosen_tok


def _build_lazy_gpu_draft_selector(
    active: list[_BatchSlot],
    draft_modes: list[str],
    proposal_k: int,
) -> tuple[Callable[[int, mx.array], mx.array] | None, dict[str, Any]]:
    """Build a 100% lazy GPU ``select_tokens`` callback for ``Drafter.propose_batch``.

    Executes ZERO mid-draft host syncs and transfers ZERO full-vocab draft logits:
    - Copy-override and greedy-draft slots use ``argmax`` (``one_hot``).
    - Sampled ``0 < top_k <= _MAX_SPARSE_TOPK`` slots draw lazily from compact ``[N, k_eff]`` distributions.
    - Sampled ``top_k == 0`` or large ``top_k > _MAX_SPARSE_TOPK`` slots draw lazily via GPU categorical
      from ``[N, V]`` probs that stay on device for GPU-side verification.
    Each slot draws exclusively from its own independent ``slot.draft_rng`` and tracks
    a lazy per-slot ``row_bad`` flag carried through the single round sync.
    """
    B = len(active)
    row_kind: list[str] = []
    sparse_rows: list[int] = []
    full_rows: list[int] = []
    one_hot_rows: list[int] = []
    for b, slot in enumerate(active):
        if draft_modes[b] == "copy" or slot.is_greedy or slot.is_draft_greedy:
            row_kind.append("one_hot")
            one_hot_rows.append(b)
        elif 0 < int(slot.draft_sampler.top_k or 0) <= _MAX_SPARSE_TOPK:
            row_kind.append("sparse_topk")
            sparse_rows.append(b)
        else:
            row_kind.append("full_gpu")
            full_rows.append(b)

    state: dict[str, Any] = {
        "row_kind": row_kind,
        "sparse_rows": sparse_rows,
        "sparse_pos": {b: i for i, b in enumerate(sparse_rows)},
        "full_rows": full_rows,
        "full_pos": {b: i for i, b in enumerate(full_rows)},
        "sparse_steps": [],      # list[(top_ids [N_s, k_eff], q_probs [N_s, k_eff])]
        "sparse_bad_steps": [],  # list[row_bad [N_s]]
        "full_steps": [],        # list[q_full [N_f, V]]
        "full_bad_steps": [],    # list[row_bad [N_f]]
    }
    if not sparse_rows and not full_rows:
        return None, state

    sparse_cfgs = [active[b].draft_sampler for b in sparse_rows]
    full_cfgs = [active[b].draft_sampler for b in full_rows]
    # Pre-draw per-slot independent RNG values on CPU so select_fn stays 100% lazy.
    sparse_u_steps = [
        [float(active[b].draft_rng.random()) for b in sparse_rows]
        for _ in range(proposal_k)
    ]
    full_seed_steps = [
        [int(active[b].draft_rng.integers(0, (1 << 63) - 1, dtype=np.int64)) for b in full_rows]
        for _ in range(proposal_k)
    ]

    all_sparse = len(sparse_rows) == B
    all_full = len(full_rows) == B
    sparse_idx_arr = None if all_sparse else (mx.array(sparse_rows, dtype=mx.int32) if sparse_rows else None)
    full_idx_arr = None if all_full else (mx.array(full_rows, dtype=mx.int32) if full_rows else None)
    one_hot_idx_arr = mx.array(one_hot_rows, dtype=mx.int32) if one_hot_rows else None

    def select_fn(step_idx: int, scores_bxv: mx.array) -> mx.array:
        chosen_by_row: dict[int, mx.array] = {}
        if all_sparse:
            t_ids, q_probs, chosen, s_bad = _gpu_sample_topk_draft_step(
                scores_bxv, sparse_cfgs, sparse_u_steps[step_idx], return_bad=True
            )
            state["sparse_steps"].append((t_ids, q_probs))
            state["sparse_bad_steps"].append(s_bad)
            return chosen

        if all_full:
            q_full, row_bad = _gpu_full_probs_from_logits(scores_bxv, full_cfgs)
            q_sum = mx.sum(q_full, axis=-1)
            f_bad = mx.logical_or(
                row_bad, mx.logical_or(mx.logical_not(mx.isfinite(q_sum)), q_sum <= 0.0)
            )
            safe_q = mx.where(
                f_bad[:, None],
                mx.where(mx.arange(int(scores_bxv.shape[-1]), dtype=mx.int32)[None, :] == 0, 1.0, 0.0),
                q_full,
            )
            state["full_steps"].append(safe_q)
            state["full_bad_steps"].append(f_bad)
            log_q = mx.where(safe_q > 0.0, mx.log(mx.maximum(safe_q, 1e-45)), -mx.inf)
            toks = [
                mx.random.categorical(
                    log_q[i : i + 1], key=mx.random.key(full_seed_steps[step_idx][i])
                ).astype(mx.int32)
                for i in range(B)
            ]
            return mx.concatenate(toks, axis=0)

        # Mixed batch: handle each subset lazily and stitch back into [B].
        if sparse_rows:
            s_scores = scores_bxv[sparse_idx_arr]
            t_ids, q_probs, s_chosen, s_bad = _gpu_sample_topk_draft_step(
                s_scores, sparse_cfgs, sparse_u_steps[step_idx], return_bad=True
            )
            state["sparse_steps"].append((t_ids, q_probs))
            state["sparse_bad_steps"].append(s_bad)
            for i, b in enumerate(sparse_rows):
                chosen_by_row[b] = s_chosen[i : i + 1]

        if full_rows:
            f_scores = scores_bxv[full_idx_arr]
            q_full, row_bad = _gpu_full_probs_from_logits(f_scores, full_cfgs)
            q_sum = mx.sum(q_full, axis=-1)
            f_bad = mx.logical_or(
                row_bad, mx.logical_or(mx.logical_not(mx.isfinite(q_sum)), q_sum <= 0.0)
            )
            safe_q = mx.where(
                f_bad[:, None],
                mx.where(mx.arange(int(scores_bxv.shape[-1]), dtype=mx.int32)[None, :] == 0, 1.0, 0.0),
                q_full,
            )
            state["full_steps"].append(safe_q)
            state["full_bad_steps"].append(f_bad)
            log_q = mx.where(safe_q > 0.0, mx.log(mx.maximum(safe_q, 1e-45)), -mx.inf)
            for i, b in enumerate(full_rows):
                chosen_by_row[b] = mx.random.categorical(
                    log_q[i : i + 1], key=mx.random.key(full_seed_steps[step_idx][i])
                ).astype(mx.int32)

        if one_hot_rows:
            g_chosen = mx.argmax(scores_bxv[one_hot_idx_arr], axis=-1).astype(mx.int32)
            for i, b in enumerate(one_hot_rows):
                chosen_by_row[b] = g_chosen[i : i + 1]

        return mx.concatenate([chosen_by_row[b] for b in range(B)], axis=0)

    return select_fn, state


def _make_root_only_tree(anchor_id: int) -> DraftTree:
    return DraftTree(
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


def _coerce_batch_lattices(
    raw_batch: Any,
    anchor_ids: Sequence[int],
    *,
    max_positions: int | None = None,
) -> list[CandidateLattice]:
    """Normalize return values from an optional ``drafter.draft_lattice_batch`` hook."""
    B = len(anchor_ids)
    if isinstance(raw_batch, dict):
        cands = raw_batch["candidates"]
        unary = raw_batch["unary"]
        s0 = raw_batch["scores0"]
        se = raw_batch["scores_edges"]
        mx.eval(cands, unary, s0, se)
        c_np = np.asarray(cands, dtype=np.int32)
        u_np = np.asarray(unary, dtype=np.float32)
        s0_np = np.asarray(s0, dtype=np.float32)
        se_np = np.asarray(se, dtype=np.float32)
        if max_positions is not None and int(max_positions) < c_np.shape[1]:
            m_use = max(1, int(max_positions))
            c_np = c_np[:, :m_use, :]
            u_np = u_np[:, :m_use, :]
            se_np = se_np[:, : max(0, m_use - 1), :, :]
        return [
            CandidateLattice(
                candidates=c_np[b],
                unary=u_np[b],
                scores0=s0_np[b],
                scores_edges=se_np[b],
                anchor_id=int(anchor_ids[b]),
            )
            for b in range(B)
        ]
    items = list(raw_batch)
    if len(items) != B:
        raise ValueError(f"draft_lattice_batch returned {len(items)} lattices for batch size {B}")
    if all(isinstance(x, CandidateLattice) for x in items):
        if max_positions is None:
            return items
        m_use = max(1, int(max_positions))
        return [
            CandidateLattice(
                candidates=x.candidates[:m_use],
                unary=x.unary[:m_use],
                scores0=x.scores0,
                scores_edges=x.scores_edges[: max(0, m_use - 1)],
                anchor_id=int(x.anchor_id),
            )
            if x.num_positions > m_use
            else x
            for x in items
        ]
    to_eval: list[mx.array] = []
    for d in items:
        for key in ("candidates", "unary", "scores0", "scores_edges"):
            if isinstance(d[key], mx.array):
                to_eval.append(d[key])
    if to_eval:
        settle_owner_work(*to_eval)
    out_list: list[CandidateLattice] = []
    for b in range(B):
        c_b = np.asarray(items[b]["candidates"], dtype=np.int32)
        u_b = np.asarray(items[b]["unary"], dtype=np.float32)
        s0_b = np.asarray(items[b]["scores0"], dtype=np.float32)
        se_b = np.asarray(items[b]["scores_edges"], dtype=np.float32)
        if max_positions is not None and int(max_positions) < c_b.shape[0]:
            m_use = max(1, int(max_positions))
            c_b = c_b[:m_use]
            u_b = u_b[:m_use]
            se_b = se_b[: max(0, m_use - 1)]
        out_list.append(
            CandidateLattice(
                candidates=c_b,
                unary=u_b,
                scores0=s0_b,
                scores_edges=se_b,
                anchor_id=int(anchor_ids[b]),
            )
        )
    return out_list


def _draft_lattices_batch(
    dflash2: Any,
    embed_fn: Callable[[mx.array], mx.array],
    target_unembed: Any,
    anchor_ids: Sequence[int],
    ctxs: Sequence[Any],
    *,
    max_positions: int | None = None,
    edge_weight: float = 1.0,
    use_metal: bool = True,
    replay_default: bool = False,
) -> list[CandidateLattice]:
    """Run a single weight-shared draft forward. Only the validated site counts as replay."""
    drafter = getattr(dflash2, "drafter", dflash2)
    if not anchor_ids:
        return []
    if len(ctxs) != len(anchor_ids):
        raise ValueError(f"Expected {len(anchor_ids)} ContextKv objects, got {len(ctxs)}")
    raw = None
    if (len(ctxs) > 1 and isinstance(drafter, DFlash2Drafter)
            and batch_native_replay_enabled() and batch_draft_candidate(replay_default)):
        raw = replay_draft_batch(
            drafter, embed_fn, target_unembed, anchor_ids, ctxs,
            max_positions=max_positions, edge_weight=edge_weight, use_metal=use_metal,
        )
    if raw is None:
        raw = drafter.draft_lattice_batch(
            embed_fn, target_unembed, anchor_ids, ctxs,
            edge_weight=edge_weight, use_metal=use_metal,
        )
    return _coerce_batch_lattices(raw, anchor_ids, max_positions=max_positions)


def _walk_greedy_tree_from_argmax(
    tree: DraftTree,
    row_argmax: Sequence[int],
    *,
    stop_token_ids: frozenset[int],
    remaining: int,
):
    """Exact greedy tree verification walk using pre-synced ``argmax`` IDs."""
    from .dflash2.tree import TreeVerificationResult, _apply_stop_and_budget

    cur = 0
    path_rows = [0]
    emitted: list[int] = []
    outcomes: list[tuple[int, int, float, bool, bool]] = []
    while True:
        target_tok = int(row_argmax[cur])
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


def _observe_bundled_tree(rt, cache, features, paths):
    """Keep the bundled draft layers in the same lease without shifting whole KV banks."""
    kept = [len(p) for p in paths]
    width = max(kept)
    # Repeat the last kept row for the Markov state. Only real rows reach KV.
    rows = mx.array([p + [p[-1]] * (width - len(p)) for p in paths], dtype=mx.int32)
    taps = [mx.take_along_axis(f, rows[..., None], axis=1) for f in features]
    drafter = rt.drafter
    updates, scatter = [], {}
    for i, block in enumerate(drafter.blocks):
        kv = cache[i]
        mixed = drafter.mix(taps, i, block.w["dflare_norm.weight"])
        k, v = block.project_kv_ctx(mixed)
        ensure_fast_batch_kv(kv, len(paths), k.shape[1], k.shape[-1], k.dtype)
        k = block.rotate(block.normalize(k, "self_attn.k_norm_ctx"), kv.offset)
        commit_fast_batch_kv(kv, k, v, kept, scatter_cache=scatter)
        updates.extend((kv.keys, kv.values))
    cache[-1][0] = drafter.mix([h[:, -1:] for h in taps], -1, drafter.markov["dflare_norm.weight"])
    updates.append(cache[-1][0])
    return updates


def _movable_bank(entry, capacity):
    return (getattr(entry, "_mtplx_bank_start", None) == [0]
            and entry.keys.shape[0] == 1 and entry.keys.shape[2] == capacity)


def _reply_cache(cache, i, capacity, *, transfer=False):
    """Unpad the global rows directly into private solo banks with room for the last token."""
    solo = []
    for entry in cache:
        if not hasattr(entry, "_mtplx_bank_start"):
            solo.extend(extract_inkling_batch_cache([entry], i))
            continue
        start, end = entry._mtplx_bank_start[i], entry._mtplx_bank_end[i]
        kv = KVCache()
        kv.step = BANK_STEP
        kv.offset = entry._mtplx_offset_list[i]
        if end - start != kv.offset or kv.offset > capacity:
            return None
        if transfer and _movable_bank(entry, capacity):
            kv.keys, kv.values = entry.keys, entry.values
            entry.keys = entry.values = None
        elif kv.offset == capacity:
            # Zero padding can be a view retaining every peer's allocation.
            kv.keys = private_copy(entry.keys[i : i + 1, :, start:end])
            kv.values = private_copy(entry.values[i : i + 1, :, start:end])
        else:
            pad = [(0, 0), (0, 0), (0, capacity - kv.offset), (0, 0)]
            kv.keys = mx.pad(entry.keys[i : i + 1, :, start:end], pad)
            kv.values = mx.pad(entry.values[i : i + 1, :, start:end], pad)
        solo.append(kv)
    return solo


def _retire_rows(rt, active, cache, keep, *, logits=None, features=None, kept=None):
    """Take only finished rows, before filtering renumbers or releases their caches."""
    if len(keep) == len(active):
        return
    for i, slot in enumerate(active):
        if not slot.finished or not slot.can_capture_reply():
            continue
        end = len(slot.prompt_ids) + len(slot.tokens)
        capacity = round_up(end, BANK_STEP)
        transfer = not keep and len(active) == 1
        if slot.reply_growth_check is not None:
            growth = capacity * _inkling_global_kv_bytes_per_token(rt)
            if transfer:
                growth -= sum(e.keys.nbytes + e.values.nbytes for e in cache if _movable_bank(e, capacity))
            size = _inkling_slot_fixed_bytes(rt) + max(0, growth) + slot.dflash_ctx.nbytes
            verdict = slot.reply_growth_check(size)
            if slot.request.cancel_requested():
                slot.cancelled = True
                continue
            if not (verdict[0] if isinstance(verdict, tuple) else verdict):
                slot.decline_reply("memory_limit")
                continue
        try:
            solo = _reply_cache(cache, i, capacity, transfer=transfer)
            if solo is None:
                slot.decline_reply("offset_mismatch")
            elif kept is not None and slot.dflash_ctx.logical_len == end:
                # A bundled proposal accepted at the stop already committed the last token.
                last = kept[i] - 1
                hidden = mx.concatenate([f[i : i + 1, last : last + 1] for f in features], axis=-1)
                row = private_copy(logits[i : i + 1, last : last + 1])
                slot.capture_reply(rt, solo, logits=row, hidden=hidden, peers=bool(keep))
            else:
                slot.capture_reply(rt, solo, peers=bool(keep))
        except Exception as exc:
            # The answer is already complete. Isolate a failed optional checkpoint to this slot.
            slot.decline_reply(type(exc).__name__)
            _LOG.exception("Failed to capture Inkling batch reply")
    if keep:
        filter_inkling_batch_cache(cache, keep)


def _step_batch_dflash2_round(
    rt: Any,
    active: list[_BatchSlot],
    batch_cache: list[Any],
    *,
    isolate_slot_errors: bool = False,
) -> tuple[list[_BatchSlot], list[_BatchSlot]]:
    """Run one shared-weight batched DFlash2 tree speculative decode round across ``active``.

    Shares every DFlash2 draft weight read, target trunk weight read (via ``PANEL_V2`` /
    ``PANEL`` MoE on ``B * W`` rows), target LM head read, and ``ContextKv`` context
    projection across all active slots, while preserving 100% lossless per-slot tree
    verification and zero cross-slot contamination.
    """
    with attention_phase("decode_verify"):
        return _step_batch_dflash2_round_body(
            rt,
            active,
            batch_cache,
            isolate_slot_errors=isolate_slot_errors,
        )


def _step_batch_dflash2_round_body(
    rt: Any,
    active: list[_BatchSlot],
    batch_cache: list[Any],
    *,
    isolate_slot_errors: bool = False,
) -> tuple[list[_BatchSlot], list[_BatchSlot]]:
    round_started = time.perf_counter()
    B = len(active)
    for slot in active:
        slot.max_batch_size_observed = max(slot.max_batch_size_observed, B)

    dflash2 = rt.dflash2
    anchors = [slot.tokens[-1] for slot in active]
    copied_by_row: list[list[int] | None] = [
        None
        if slot.steer_active
        else slot.copy.propose(slot.tokens, slot.remaining, slot.request.constraint)
        for slot in active
    ]
    any_copy = any(bool(c) for c in copied_by_row)
    w_round = _choose_batch_dflash2_width(dflash2, active, copy_active=any_copy)
    use_metal = bool(mx.default_device() == mx.gpu and mx.metal.is_available())
    # Keep the shared decision on a draining survivor, without changing a solo launch.
    shared_default = (
        active[0].max_batch_size_observed > 1
        and qualified_batch_default(rt, B, use_metal=use_metal)
        and batch_native_replay_enabled() and batch_fast_verify_enabled()
    )

    # 1. Batched 5-layer DFlash2 draft forward + per-slot tree construction.
    trees: list[DraftTree] = []
    drafter_obj = getattr(dflash2, "drafter", None)
    draft_stats_before = (
        drafter_obj.draft_replay_stats()
        if drafter_obj is not None and callable(getattr(drafter_obj, "draft_replay_stats", None))
        else {}
    )
    draft_native_before = int(draft_stats_before.get("native_rounds", 0) or 0)
    raw_declines_before = draft_stats_before.get("decline_counts")
    draft_declines_before = (
        dict(raw_declines_before) if isinstance(raw_declines_before, dict) else {}
    )
    round_draft_ran = False
    round_draft_native = False
    round_draft_declines: dict[str, int] = {}
    if w_round <= 1:
        trees = [_make_root_only_tree(a) for a in anchors]
    else:
        round_draft_ran = True
        lattices = _draft_lattices_batch(
            dflash2,
            rt.model.embed_tokens,
            rt.model.unembed,
            anchors,
            [slot.dflash_ctx for slot in active],
            max_positions=w_round - 1,
            use_metal=use_metal,
            replay_default=shared_default,
        )
        if drafter_obj is not None and callable(getattr(drafter_obj, "draft_replay_stats", None)):
            draft_stats_after = drafter_obj.draft_replay_stats()
            round_draft_native = (
                int(draft_stats_after.get("native_rounds", 0) or 0) > draft_native_before
            )
            raw_declines_after = draft_stats_after.get("decline_counts")
            if isinstance(raw_declines_after, dict):
                for rk, rv in raw_declines_after.items():
                    diff = max(0, int(rv or 0) - int(draft_declines_before.get(rk, 0) or 0))
                    if diff > 0:
                        k = str(rk)
                        round_draft_declines[k] = round_draft_declines.get(k, 0) + diff
        if not round_draft_native and not round_draft_declines:
            fallback_reason = "batch_multi_slot_eager" if B >= 2 else "non_native"
            fallback_key = f"dflash2_draft_{fallback_reason}"
            round_draft_declines[fallback_key] = round_draft_declines.get(fallback_key, 0) + 1
            record_decline = getattr(drafter_obj, "_record_draft_decline", None)
            if callable(record_decline):
                record_decline(fallback_reason)
        if (
            B >= 2
            and not round_draft_native
            and not bool(getattr(drafter_obj, "_warned_batch_multi_slot_eager", False))
            and not bool(getattr(rt, "_warned_batch_multi_slot_eager", False))
        ):
            for target_obj in (drafter_obj, rt):
                if target_obj is not None:
                    try:
                        object.__setattr__(target_obj, "_warned_batch_multi_slot_eager", True)
                    except (AttributeError, TypeError):
                        pass
            _LOG.warning(
                "Inkling DFlash2 shared draft has not replayed natively (slots=%d, reasons=%s)",
                B, round_draft_declines,
            )
        max_children = int(getattr(dflash2, "max_children", 4))
        for b, slot in enumerate(active):
            slot_w = 1 if slot.remaining <= 1 else w_round
            if slot_w <= 1:
                trees.append(_make_root_only_tree(anchors[b]))
                continue
            temp = float(slot.sampler.temperature or 0.0)
            cal = slot.dflash_calib if slot.dflash_calib is not None else dflash2.calib
            copy_ids = copied_by_row[b]
            if temp <= 0.0:
                tree = build_draft_tree(
                    lattices[b],
                    max_width=slot_w,
                    max_children=max_children,
                    temperature=0.0,
                    calib=cal,
                )
                if copy_ids:
                    splice_cap = min(32, tree.width + len(copy_ids))
                    tree = splice_copy_chain(tree, copy_ids, max_width=splice_cap, calib=cal)
                    tree = tree.best_first_prune(slot_w)
            else:
                copy_reserve = (
                    min(len(copy_ids), max(1, slot_w // 2))
                    if (copy_ids and slot_w > 1)
                    else 0
                )
                tree = build_draft_tree(
                    lattices[b],
                    max_width=max(1, slot_w - copy_reserve),
                    max_children=max_children,
                    temperature=temp,
                    calib=cal,
                    rng=slot.draft_rng,
                    seed=None,
                )
                if copy_ids:
                    tree = splice_copy_chain(tree, copy_ids, max_width=slot_w, calib=cal)
            trees.append(tree)
    for slot, tree in zip(active, trees):
        slot_mode = "block-drafter" if tree.width > 1 else "off"
        if slot.live_speculation_mode != slot_mode:
            slot.set_speculation_mode(slot_mode)
    draft_s = max(0.0, time.perf_counter() - round_started)

    # 2. ONE shared target tree verify forward across all B slots (B * W_pad <= 32 rows).
    verify_started = time.perf_counter()
    capture_ids = tuple(
        getattr(dflash2, "capture_ids", ()) or getattr(rt.model, "capture_ids", ())
    )
    btv_site = getattr(rt.model, "_mtplx_inkling_batch_tree_verify_site", None)
    btv_counters_before = getattr(btv_site, "counters", None) or {}
    verify_calls_before = int(btv_counters_before.get("calls", 0) or 0)
    verify_native_before = int(btv_counters_before.get("native", 0) or 0)
    raw_btv_fb_before = btv_counters_before.get("fallback")
    verify_fallback_before = (
        dict(raw_btv_fb_before) if isinstance(raw_btv_fb_before, dict) else {}
    )
    logits, features, pending = batch_tree_verify_step(
        rt.model,
        trees,
        batch_cache,
        capture_ids=capture_ids,
    )
    btv_site_after = getattr(rt.model, "_mtplx_inkling_batch_tree_verify_site", None)
    btv_counters_after = getattr(btv_site_after, "counters", None) or {}
    round_verify_native = (
        int(btv_counters_after.get("native", 0) or 0) > verify_native_before
    )
    round_verify_declines: dict[str, int] = {}
    if not round_verify_native:
        raw_btv_fb_after = btv_counters_after.get("fallback")
        if isinstance(raw_btv_fb_after, dict):
            for rk, rv in raw_btv_fb_after.items():
                diff = max(0, int(rv or 0) - int(verify_fallback_before.get(rk, 0) or 0))
                if diff > 0:
                    norm_k = str(rk).strip().lower().replace(" ", "_")
                    if not norm_k.startswith("dflash2_verify_"):
                        norm_k = f"dflash2_verify_{norm_k}"
                    round_verify_declines[norm_k] = round_verify_declines.get(norm_k, 0) + diff
        if not round_verify_declines:
            used_site = int(btv_counters_after.get("calls", 0) or 0) > verify_calls_before
            raw_reason = getattr(btv_site_after, "last_decline", None) if used_site else "site_not_called"
            if raw_reason:
                norm_k = str(raw_reason).strip().lower().replace(" ", "_")
                if not norm_k.startswith("dflash2_verify_"):
                    norm_k = f"dflash2_verify_{norm_k}"
                round_verify_declines[norm_k] = 1
            else:
                round_verify_declines["dflash2_verify_non_native"] = 1
    V = int(logits.shape[-1])

    # 3. 100% mathematically lossless per-slot tree verification.
    ver_by_row: list[Any] = [None] * B
    batch_ver_hook = getattr(dflash2, "verify_trees_batch", None)
    used_batch_ver_hook = False
    if callable(batch_ver_hook) and not any(slot.request.cancel_requested() for slot in active):
        try:
            hook_out = batch_ver_hook(
                trees,
                logits,
                temperatures=[float(s.sampler.temperature or 0.0) for s in active],
                top_ps=[float(s.sampler.top_p) for s in active],
                top_ks=[int(s.sampler.top_k or 0) for s in active],
                min_ps=[float(getattr(s.sampler, "min_p", 0.0) or 0.0) for s in active],
                stop_token_ids=[s.stop for s in active],
                remainings=[s.remaining for s in active],
                rngs=[s.rng for s in active],
            )
            if hook_out is not None and len(hook_out) == B:
                ver_by_row = list(hook_out)
                used_batch_ver_hook = True
        except (TypeError, NotImplementedError):
            used_batch_ver_hook = False

    greedy_mask = [bool(slot.is_greedy and not slot.steer_active) for slot in active]
    decision_routes = ["custom"] * B if used_batch_ver_hook else [
        "greedy_grid" if greedy else "per_slot" for greedy in greedy_mask
    ]
    greedy_argmax_grid = greedy_finite_list = None
    if not used_batch_ver_hook:
        greedy_reads = ()
        if any(greedy_mask):
            greedy_reads = mx.all(mx.isfinite(logits), axis=-1), mx.argmax(logits, axis=-1)
        sampled = []
        if (shared_default and gpu_verify_enabled()) or os.getenv(GPU_VERIFY_ENV, "").strip().lower() == "force":
            sampled = [
                b for b, s in enumerate(active)
                if float(s.sampler.temperature or 0.0) == 1.0 and s.is_standard_sampled
                and float(s.sampler.top_p) == 1.0
                and not s.sampler.top_k and not getattr(s.sampler, "min_p", 0.0)
                and not s.request.cancel_requested()
            ]
        decisions = None
        if sampled:
            decisions = verify_unfiltered_batch(
                [trees[b] for b in sampled], logits, slots=sampled, also_eval=greedy_reads,
                rngs=[active[b].rng for b in sampled], stop_token_ids=[active[b].stop for b in sampled],
                remainings=[active[b].remaining for b in sampled],
            )
            if decisions is None:
                _LOG.warning("Inkling shared sampling declined for %d slots, verifying separately", len(sampled))
                for b in sampled:
                    declines = active[b].dflash2_decline_counters
                    key = "dflash2_decision_declined"
                    declines[key] = declines.get(key, 0) + 1
            else:
                for b, decision in zip(sampled, decisions, strict=True):
                    ver_by_row[b] = decision
                    decision_routes[b] = "shared_unfiltered"
        if greedy_reads:
            if decisions is None:
                settle_owner_work(*greedy_reads)
            greedy_finite_list = greedy_reads[0].tolist()
            greedy_argmax_grid = greedy_reads[1].tolist()

    verify_forward_s = max(0.0, time.perf_counter() - verify_started)

    emitted_by_row: list[list[int]] = [[] for _ in range(B)]
    path_rows_by_row: list[list[int]] = [[0] for _ in range(B)]
    accepted_by_row: list[int] = [0] * B
    outcomes_by_row: list[list[tuple[int, int, float, bool, bool]]] = [[] for _ in range(B)]

    for b, slot in enumerate(active):
        if slot.request.cancel_requested():
            slot.cancelled = True
            continue
        tree_b = trees[b]
        try:
            ver = ver_by_row[b]
            if ver is None:
                if greedy_mask[b] and greedy_argmax_grid is not None and greedy_finite_list is not None:
                    if not all(greedy_finite_list[b][:tree_b.width]):
                        raise NonFiniteLogitsError(
                            "Target logits contain non-finite values",
                            vocab_size=V,
                        )
                    ver = _walk_greedy_tree_from_argmax(
                        tree_b,
                        greedy_argmax_grid[b][: tree_b.width],
                        stop_token_ids=slot.stop,
                        remaining=slot.remaining,
                    )
                else:
                    try:
                        ver = verify_tree(
                            tree_b,
                            logits[b, : tree_b.width],
                            temperature=float(slot.sampler.temperature or 0.0),
                            top_p=float(slot.sampler.top_p),
                            top_k=int(slot.sampler.top_k or 0),
                            min_p=float(getattr(slot.sampler, "min_p", 0.0) or 0.0),
                            stop_token_ids=slot.stop,
                            remaining=slot.remaining,
                            rng=slot.rng,
                            seed=None,
                        )
                    except ValueError as val_exc:
                        if "non-finite" in str(val_exc).lower():
                            raise NonFiniteLogitsError(str(val_exc), vocab_size=V) from val_exc
                        raise

            raw_emitted = [int(t) for t in ver.emitted_tokens]
            raw_path = [int(r) for r in ver.path_rows]
            kept_emitted: list[int] = []
            for idx_tok, tok in enumerate(raw_emitted):
                slot.observe_emitted(tok)
                kept_emitted.append(tok)
                repeated = (
                    slot.repetition is not None
                    and slot.repetition.observe(slot.tokens, kept_emitted) is not None
                )
                engaged_now = False
                if slot.guard is not None:
                    slot.guard.observe(JoinedTokens(slot.tokens, kept_emitted))
                    engaged_now = slot.guard.steering_active
                stopping = (
                    repeated
                    or tok in slot.stop
                    or len(slot.tokens) + len(kept_emitted) >= slot.request.max_tokens
                )
                if stopping or (engaged_now and idx_tok + 1 < len(raw_emitted)):
                    break

            kept_n = min(len(raw_path), max(1, len(kept_emitted)))
            final_path = raw_path[:kept_n]
            acc_b = max(0, kept_n - 1)
            emitted_by_row[b] = kept_emitted
            path_rows_by_row[b] = final_path
            accepted_by_row[b] = acc_b
            outcomes_by_row[b] = ver.node_outcomes
        except Exception as slot_exc:
            if not (isolate_slot_errors or slot.isolate_errors):
                raise
            slot.slot_error = slot_exc
            slot.finished = True
            emitted_by_row[b] = []
            path_rows_by_row[b] = [0]
            accepted_by_row[b] = 0
            outcomes_by_row[b] = []

    # 4. Batched tree commit: KV + 4 short-conv tails + shared batched ContextKv update.
    bundled = ()
    if (rt.drafter is not None and len(batch_cache) > rt.trunk_entries
            and any(s.reply_bank is not None for s in active)):
        bundled = _observe_bundled_tree(rt, batch_cache[rt.trunk_entries:], features, path_rows_by_row)
    batch_tree_commit_step(
        batch_cache,
        features,
        pending,
        path_rows_by_row,
        dflash2=dflash2,
        dflash_ctxs=[slot.dflash_ctx for slot in active],
        extra_async_arrays=bundled,
    )

    round_s = max(0.0, time.perf_counter() - round_started)
    verify_s = max(0.0, time.perf_counter() - verify_started)
    still_active: list[_BatchSlot] = []
    finished: list[_BatchSlot] = []
    keep_indices: list[int] = []

    for b, slot in enumerate(active):
        if slot.slot_error is not None:
            slot.finished = True
            finished.append(slot)
            continue
        slot.rounds += 1
        slot.dflash2_rounds_run += 1
        if round_draft_ran:
            slot.dflash2_draft_total += 1
            slot.dflash_widths[B] += 1
            if round_draft_native:
                slot.dflash2_draft_native += 1
                slot.dflash_native_widths[B] += 1
            for dk, dv in round_draft_declines.items():
                slot.dflash2_decline_counters[dk] = (
                    slot.dflash2_decline_counters.get(dk, 0) + dv
                )
        slot.dflash2_verify_total += 1
        slot.dflash_verify_widths[B] += 1
        if round_verify_native:
            slot.dflash2_verify_native += 1
            slot.dflash_native_verify_widths[B] += 1
        else:
            for vk, vv in round_verify_declines.items():
                slot.dflash2_decline_counters[vk] = (
                    slot.dflash2_decline_counters.get(vk, 0) + vv
                )
        slot.draft_s += draft_s
        slot.verify_forward_s += verify_forward_s
        slot.verify_s += verify_s
        # The submitted work still counts if the client left during the commit.
        if slot.cancelled or slot.request.cancel_requested():
            slot.cancelled = slot.finished = True
            finished.append(slot)
            continue
        emitted = emitted_by_row[b]
        if emitted:
            slot.tokens.extend(emitted)
            slot.drafted += max(0, trees[b].width - 1)
            slot.accepted += accepted_by_row[b]
            decision = decision_routes[b]
            slot.dflash_decisions[decision] += 1
            # The last kept parent can reject siblings before accepting the pending token.
            cal = slot.dflash_calib if slot.dflash_calib is not None else dflash2.calib
            for node, depth_n, q_prob, acc_flag, is_cp in outcomes_by_row[b]:
                if int(trees[b].parents[node]) in path_rows_by_row[b]:
                    cal.observe(q_prob, depth_n, acc_flag, is_copy=is_cp)
                    slot.rejects += int(not acc_flag)
            slot.stream(emitted)
            if not slot.cancelled and not slot.request.cancel_requested():
                slot.copy.observe_tree(
                    trees[b].copy_credit(copied_by_row[b], path_rows_by_row[b]),
                    trees[b].width, len(slot.tokens), round_s,
                    streamed=slot.request.token_callback is not None and slot.repetition is None,
                )
        if slot.should_stop():
            slot.finished = True
            finished.append(slot)
        else:
            still_active.append(slot)
            keep_indices.append(b)

    _retire_rows(rt, active, batch_cache, keep_indices)
    return still_active, finished


def _observe_mixed_round(rt, active, features, kept):
    """A penalized peer or a thinking guard may temporarily prevent shared tree decode."""
    ctxs = [slot.dflash_ctx for slot in active]
    if not any(ctxs):
        return
    if len(features) != len(rt.dflash2.capture_ids):
        _LOG.warning("Inkling mixed batch missing draft captures. Disabling stale histories.")
        for slot in active:
            if slot.dflash_ctx is not None:
                slot.dflash_ctx = None
                slot.dflash_history.update(actual="ar", decline="missing_batch_taps")
                slot.dflash2_decline_counters["dflash2_missing_batch_taps"] = 1
        return
    paths = [list(range(count)) if ctx is not None else [] for count, ctx in zip(kept, ctxs)]
    updated = _observe_dflash2_batch_committed(rt.dflash2, features, ctxs, paths)
    if updated:
        mx.async_eval(*updated)


def _step_batch_round(
    rt: Any,
    active: list[_BatchSlot],
    batch_cache: list[Any],
    *,
    effective_depth: int,
    isolate_slot_errors: bool = False,
) -> tuple[list[_BatchSlot], list[_BatchSlot]]:
    """Run one shared-weight speculative (or AR) round across ``active`` slots.

    Returns ``(still_active, newly_finished)``. Mutates ``batch_cache`` in place
    with per-row ragged rollback and filters out any finished/cancelled slots.
    When ``isolate_slot_errors=True``, per-slot sampling/numerical/callback errors
    are captured onto ``slot.slot_error`` and that slot is retired cleanly without
    terminating healthy sibling slots.
    """
    if _batch_can_use_dflash2(rt, active):
        return _step_batch_dflash2_round(
            rt,
            active,
            batch_cache,
            isolate_slot_errors=isolate_slot_errors,
        )
    with attention_phase("decode_verify"):
        return _step_batch_round_body(
            rt,
            active,
            batch_cache,
            effective_depth=effective_depth,
            isolate_slot_errors=isolate_slot_errors,
        )


def _step_batch_round_body(
    rt: Any,
    active: list[_BatchSlot],
    batch_cache: list[Any],
    *,
    effective_depth: int,
    isolate_slot_errors: bool = False,
) -> tuple[list[_BatchSlot], list[_BatchSlot]]:
    if any(slot.dflash2_rounds_run or slot.dflash_history.get("decline") == "missing_batch_taps"
           for slot in active):
        # Earlier rounds ran on DFlash2 without updating bundled DSpark caches;
        # fall back to exact W=1 batched AR instead of reading stale DSpark state.
        effective_depth = 0

    round_started = time.perf_counter()
    B = len(active)
    round_mode = "off" if (rt.drafter is None or effective_depth <= 0) else "mtp"
    for slot in active:
        slot.max_batch_size_observed = max(slot.max_batch_size_observed, B)
        if slot.live_speculation_mode != round_mode:
            slot.set_speculation_mode(round_mode)
    anchors = [slot.tokens[-1] for slot in active]

    # AR-only fallback (e.g. runtime loaded with --no-mtp): batched 1-row step.
    if rt.drafter is None or effective_depth <= 0:
        blocks = mx.array([[a] for a in anchors], dtype=mx.int32)
        use_fast = _use_fast_batch_verify(rt, B, 1)
        vf_start = time.perf_counter()
        if use_fast:
            # Keep new peers' bundled history current as well. They may outlive the tree slots.
            need_history = rt.drafter is not None or any(slot.dflash_ctx is not None for slot in active)
            if rt.drafter is not None:
                materialize_inkling_batch_cache(batch_cache[rt.trunk_entries:])
            logits, features, pending = batch_verify_step(
                rt.model, blocks, batch_cache, capture_ids=rt.model.capture_ids if need_history else ()
            )
        else:
            materialize_inkling_batch_cache(batch_cache)
            logits, features, tapes = rt.verify_batch(blocks, batch_cache)
        V = int(logits.shape[-1])
        ar_greedy: list[int] = []
        ar_topk: list[tuple[int, _BatchSlot]] = []
        ar_full: list[tuple[int, _BatchSlot]] = []
        ar_fallback: list[int] = []
        for idx, slot in enumerate(active):
            if slot.is_greedy and not slot.steer_active:
                ar_greedy.append(idx)
            elif (
                slot.is_standard_sampled
                and 0 < int(slot.sampler.top_k or 0) <= _MAX_SPARSE_TOPK
                and int(slot.sampler.top_k) < V
            ):
                ar_topk.append((idx, slot))
            elif slot.is_standard_sampled:
                ar_full.append((idx, slot))
            else:
                ar_fallback.append(idx)

        to_sync: list[mx.array] = []
        argmax_ar = None
        if ar_greedy:
            argmax_ar = mx.argmax(logits[:, 0], axis=-1)
            to_sync.append(argmax_ar)
        t_ids = t_vals = t_sum_exp = t_bad = None
        if ar_topk:
            t_ids, t_vals, t_sum_exp, t_bad = _extract_gpu_topk_target(logits, ar_topk)
            to_sync.extend((t_ids, t_vals, t_bad))
            if t_sum_exp is not None:
                to_sync.append(t_sum_exp)
        f_drawn = f_bad = None
        if ar_full:
            f_idxs = [b for b, _ in ar_full]
            f_sel = logits[:, 0] if (len(f_idxs) == B and f_idxs == list(range(B))) else logits[mx.array(f_idxs, dtype=mx.int32), 0]
            f_probs, f_bad_raw, f_ambig = _gpu_full_probs_from_logits(
                f_sel, [s.sampler for _, s in ar_full], return_ambiguous=True
            )
            f_bad = mx.logical_or(f_bad_raw, f_ambig)
            f_log_p = mx.where(f_probs > 0.0, mx.log(mx.maximum(f_probs, 1e-45)), -mx.inf)
            f_toks = []
            for i, (_, slot) in enumerate(ar_full):
                seed64 = int(slot.rng.integers(0, (1 << 63) - 1, dtype=np.int64))
                f_toks.append(
                    mx.random.categorical(f_log_p[i : i + 1], key=mx.random.key(seed64)).astype(mx.int32)
                )
            f_drawn = mx.concatenate(f_toks, axis=0)
            to_sync.extend((f_drawn, f_bad))
        if ar_fallback or not to_sync:
            to_sync.append(logits)
        settle_owner_work(*to_sync)
        vf_s = time.perf_counter() - vf_start

        greedy_toks = [int(t) for t in argmax_ar.tolist()] if argmax_ar is not None else None
        t_ids_np = np.asarray(t_ids, dtype=np.int64) if t_ids is not None else None
        t_vals_np = np.asarray(t_vals, dtype=np.float64) if t_vals is not None else None
        t_se_np = np.asarray(t_sum_exp, dtype=np.float64) if t_sum_exp is not None else None
        t_bad_np = np.asarray(t_bad, dtype=bool) if t_bad is not None else None
        ar_topk_pos = {b: i for i, (b, _) in enumerate(ar_topk)}
        f_drawn_list = [int(t) for t in f_drawn.tolist()] if f_drawn is not None else None
        f_bad_list = [bool(x) for x in f_bad.tolist()] if f_bad is not None else None
        ar_full_pos = {b: i for i, (b, _) in enumerate(ar_full)}

        if use_fast:
            batch_commit_step(
                batch_cache,
                features,
                pending,
                [1] * B,
                drafter=rt.drafter if need_history else None,
                trunk_entries=rt.trunk_entries,
            )
        else:
            rt.commit_batch(batch_cache, features, tapes, [1] * B, 1)
        _observe_mixed_round(rt, active, features, [1] * B)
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
            try:
                if idx in ar_topk_pos:
                    ti = ar_topk_pos[idx]
                    dist = (
                        None
                        if t_bad_np[ti, 0]
                        else _sparse_distribution_from_topk_candidates(
                            t_ids_np[ti, 0],
                            t_vals_np[ti, 0],
                            vocab_size=V,
                            config=slot.sampler,
                            sum_exp_full=(float(t_se_np[ti, 0]) if t_se_np is not None else None),
                        )
                    )
                    if dist is not None:
                        tok = sample_from_distribution(dist, slot.rng)
                        slot.observe_emitted(tok)
                    else:
                        tok = slot.draw_exact_fp64(logits[idx, 0], working=slot.tokens)
                elif idx in ar_full_pos:
                    fi = ar_full_pos[idx]
                    if not f_bad_list[fi]:
                        tok = f_drawn_list[fi]
                        slot.observe_emitted(tok)
                    else:
                        tok = slot.draw_exact_fp64(logits[idx, 0], working=slot.tokens)
                elif greedy_toks is not None and slot.is_greedy and not slot.steer_active:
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
            except Exception as slot_exc:
                if not (isolate_slot_errors or slot.isolate_errors):
                    raise
                slot.slot_error = slot_exc
                slot.finished = True
                finished.append(slot)
                continue
            if slot.should_stop():
                slot.finished = True
                finished.append(slot)
            else:
                still_active.append(slot)
                keep_indices.append(idx)
        _retire_rows(rt, active, batch_cache, keep_indices)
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
    draft_state: dict[str, Any] = {
        "row_kind": ["one_hot"] * B,
        "sparse_rows": [],
        "sparse_pos": {},
        "full_rows": [],
        "full_pos": {},
        "sparse_steps": [],
        "sparse_bad_steps": [],
        "full_steps": [],
        "full_bad_steps": [],
    }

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
        copy_override_rows = [
            (b, [int(t) for t in copied[:proposal_k]])
            for b, copied in enumerate(copied_by_row)
            if copied is not None and len(copied) >= proposal_k
        ]
        for b, _ in copy_override_rows:
            draft_modes[b] = "copy"

        select_fn, draft_state = _build_lazy_gpu_draft_selector(
            active, draft_modes, proposal_k
        )
        proposed_arr = rt.drafter.propose_batch(
            rt.model,
            anchor_arr,
            batch_cache[rt.trunk_entries :],
            proposal_k,
            select_tokens=select_fn,
        )
        # Splice any per-row copy-lane overrides lazily without breaking the GPU stream!
        if copy_override_rows:
            rows_cat = [proposed_arr[b : b + 1] for b in range(B)]
            for b, c_toks in copy_override_rows:
                rows_cat[b] = mx.array([c_toks], dtype=mx.int32)
            proposed_arr = mx.concatenate(rows_cat, axis=0)
        blocks = mx.concatenate([anchor_arr[:, None], proposed_arr], axis=1)

    proposal_s = max(0.0, time.perf_counter() - round_started)
    total_width = 1 + proposal_k
    use_fast = _use_fast_batch_verify(rt, B, total_width)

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

    # Classify each slot's target verification lane:
    #   - "greedy": plain greedy -> mx.argmax on GPU (tens of bytes)
    #   - "topk": standard sampled with 0 < top_k <= _MAX_SPARSE_TOPK < V -> compact [N, W, k+4]
    #   - "full_gpu": standard sampled with top_k == 0 or large top_k > _MAX_SPARSE_TOPK
    #   - "fallback": constrained / penalized / logit_bias / repetition_penalty / steering
    V = int(logits.shape[-1])
    target_kind: list[str] = []
    greedy_rows: list[int] = []
    topk_slots: list[tuple[int, _BatchSlot]] = []
    full_gpu_slots: list[tuple[int, _BatchSlot]] = []
    fallback_rows: list[int] = []
    for b, slot in enumerate(active):
        if slot.is_greedy and not slot.steer_active:
            target_kind.append("greedy")
            greedy_rows.append(b)
        elif (
            slot.is_standard_sampled
            and 0 < int(slot.sampler.top_k or 0) <= _MAX_SPARSE_TOPK
            and int(slot.sampler.top_k) < V
        ):
            target_kind.append("topk")
            topk_slots.append((b, slot))
        elif slot.is_standard_sampled:
            target_kind.append("full_gpu")
            full_gpu_slots.append((b, slot))
        else:
            target_kind.append("fallback")
            fallback_rows.append(b)

    # Stack lazy GPU draft outputs if the drafter ran sampled steps.
    has_draft_sparse = len(draft_state["sparse_steps"]) == proposal_k and bool(draft_state["sparse_rows"])
    has_draft_full = len(draft_state["full_steps"]) == proposal_k and bool(draft_state["full_rows"])
    draft_sparse_ids_gpu = (
        mx.stack([s[0] for s in draft_state["sparse_steps"]], axis=1)
        if has_draft_sparse
        else None
    )
    draft_sparse_probs_gpu = (
        mx.stack([s[1] for s in draft_state["sparse_steps"]], axis=1)
        if has_draft_sparse
        else None
    )
    draft_full_gpu = (
        mx.stack(draft_state["full_steps"], axis=1)
        if has_draft_full
        else None
    )

    # Build ALL GPU-side verification reductions lazily BEFORE the single round sync!
    to_sync: list[mx.array] = []

    # Per-slot non-finite draft flag (1D [B] bool carried in the single round sync).
    draft_bad_gpu: mx.array | None = None
    if has_draft_sparse or has_draft_full:
        sparse_bad_any = (
            mx.any(mx.stack(draft_state["sparse_bad_steps"], axis=0), axis=0)
            if has_draft_sparse and len(draft_state["sparse_bad_steps"]) == proposal_k
            else None
        )
        full_bad_any = (
            mx.any(mx.stack(draft_state["full_bad_steps"], axis=0), axis=0)
            if has_draft_full and len(draft_state["full_bad_steps"]) == proposal_k
            else None
        )
        false_1 = mx.array([False], dtype=mx.bool_)
        bad_parts: list[mx.array] = []
        for b in range(B):
            dkind_b = draft_state["row_kind"][b]
            if draft_modes[b] == "copy":
                bad_parts.append(false_1)
            elif dkind_b == "sparse_topk" and sparse_bad_any is not None:
                si = draft_state["sparse_pos"][b]
                bad_parts.append(sparse_bad_any[si : si + 1])
            elif dkind_b == "full_gpu" and full_bad_any is not None:
                fi = draft_state["full_pos"][b]
                bad_parts.append(full_bad_any[fi : fi + 1])
            else:
                bad_parts.append(false_1)
        draft_bad_gpu = mx.concatenate(bad_parts, axis=0)
        to_sync.append(draft_bad_gpu)

    argmax_arr: mx.array | None = None
    if greedy_rows:
        argmax_arr = mx.argmax(logits, axis=-1)
        to_sync.append(argmax_arr)

    topk_ids_gpu = topk_vals_gpu = topk_se_gpu = topk_bad_gpu = None
    topk_pos = {b: i for i, (b, _) in enumerate(topk_slots)}
    if topk_slots:
        topk_ids_gpu, topk_vals_gpu, topk_se_gpu, topk_bad_gpu = _extract_gpu_topk_target(
            logits, topk_slots
        )
        to_sync.extend((topk_ids_gpu, topk_vals_gpu, topk_bad_gpu))
        if topk_se_gpu is not None:
            to_sync.append(topk_se_gpu)

    # Cross-case: top-K target paired with full-vocab GPU draft -> gather ONLY q(d_tok) and
    # q(topk_ids) on GPU so full-vocab draft probs NEVER cross to CPU!
    cross_q_d_gpu: dict[int, mx.array] = {}
    cross_q_cand_gpu: dict[int, mx.array] = {}
    if topk_slots and has_draft_full:
        for ti, (b, _) in enumerate(topk_slots):
            if draft_state["row_kind"][b] == "full_gpu" and draft_modes[b] != "copy":
                fi = draft_state["full_pos"][b]
                q_b = draft_full_gpu[fi]  # [proposal_k, V]
                prop_b = blocks[b, 1 : 1 + proposal_k]  # [proposal_k]
                qd_b = mx.take_along_axis(q_b, prop_b[:, None], axis=-1)[:, 0]
                qc_b = mx.take_along_axis(q_b, topk_ids_gpu[ti, :proposal_k], axis=-1)
                cross_q_d_gpu[b] = qd_b
                cross_q_cand_gpu[b] = qc_b
                to_sync.extend((qd_b, qc_b))

    # Full-vocab GPU verification for standard-sampled top_k == 0 and large top_k slots.
    full_p_d_gpu = full_q_d_gpu = full_drawn_gpu = full_bad_gpu = None
    full_pos = {b: i for i, (b, _) in enumerate(full_gpu_slots)}
    if full_gpu_slots:
        f_idxs = [b for b, _ in full_gpu_slots]
        f_sel = (
            logits
            if (len(f_idxs) == B and f_idxs == list(range(B)))
            else logits[mx.array(f_idxs, dtype=mx.int32)]
        )
        f_probs, full_bad_raw, full_ambig_gpu = _gpu_full_probs_from_logits(
            f_sel, [s.sampler for _, s in full_gpu_slots], return_ambiguous=True
        )
        full_bad_gpu = mx.logical_or(full_bad_raw, full_ambig_gpu)
        p_d_rows = []
        q_d_rows = []
        drawn_rows = []
        v_arange = mx.arange(V, dtype=mx.int32)[None, :]
        for i, (b, slot) in enumerate(full_gpu_slots):
            prop_b = blocks[b, 1 : 1 + proposal_k]  # [proposal_k]
            p_props = f_probs[i, :proposal_k]  # [proposal_k, V]
            p_d_b = mx.take_along_axis(p_props, prop_b[:, None], axis=-1)[:, 0]
            dkind = draft_state["row_kind"][b]
            if draft_modes[b] == "copy" or dkind == "one_hot":
                q_d_b = mx.ones((proposal_k,), dtype=mx.float32)
                res_b = mx.where(v_arange == prop_b[:, None], 0.0, p_props)
            elif dkind == "full_gpu" and has_draft_full:
                q_b = draft_full_gpu[draft_state["full_pos"][b]]
                q_d_b = mx.take_along_axis(q_b, prop_b[:, None], axis=-1)[:, 0]
                res_b = mx.maximum(p_props - q_b, 0.0)
            elif dkind == "sparse_topk" and has_draft_sparse:
                si = draft_state["sparse_pos"][b]
                q_b = mx.put_along_axis(
                    mx.zeros((proposal_k, V), dtype=mx.float32),
                    draft_sparse_ids_gpu[si],
                    draft_sparse_probs_gpu[si],
                    axis=-1,
                )
                q_d_b = mx.take_along_axis(q_b, prop_b[:, None], axis=-1)[:, 0]
                res_b = mx.maximum(p_props - q_b, 0.0)
            else:
                q_d_b = mx.ones((proposal_k,), dtype=mx.float32)
                res_b = mx.where(v_arange == prop_b[:, None], 0.0, p_props)
            res_sum = mx.sum(res_b, axis=-1, keepdims=True)
            safe_res = mx.where(res_sum > 0.0, res_b, p_props)
            draw_probs = mx.concatenate([safe_res, f_probs[i, proposal_k : proposal_k + 1]], axis=0)
            draw_log_p = mx.where(
                draw_probs > 0.0, mx.log(mx.maximum(draw_probs, 1e-45)), -mx.inf
            )
            slot_seed = int(slot.rng.integers(0, (1 << 63) - 1, dtype=np.int64))
            drawn_b = mx.random.categorical(
                draw_log_p, key=mx.random.key(slot_seed)
            ).astype(mx.int32)
            p_d_rows.append(p_d_b)
            q_d_rows.append(q_d_b)
            drawn_rows.append(drawn_b)
        full_p_d_gpu = mx.stack(p_d_rows, axis=0)
        full_q_d_gpu = mx.stack(q_d_rows, axis=0)
        full_drawn_gpu = mx.stack(drawn_rows, axis=0)
        to_sync.extend((full_p_d_gpu, full_q_d_gpu, full_drawn_gpu, full_bad_gpu))

    # Sync compact sparse draft distributions whenever needed by top-K or fallback slots.
    need_host_draft_sparse = has_draft_sparse and any(
        draft_state["row_kind"][b] == "sparse_topk"
        and draft_modes[b] != "copy"
        and target_kind[b] in ("topk", "fallback")
        for b in range(B)
    )
    if need_host_draft_sparse:
        to_sync.extend((draft_sparse_ids_gpu, draft_sparse_probs_gpu))

    # Sync full-vocab draft probs ONLY for rare fallback target rows that had full_gpu drafting.
    fallback_draft_full_gpu: dict[int, mx.array] = {}
    if has_draft_full and fallback_rows:
        for b in fallback_rows:
            if draft_state["row_kind"][b] == "full_gpu" and draft_modes[b] != "copy":
                arr = draft_full_gpu[draft_state["full_pos"][b]]
                fallback_draft_full_gpu[b] = arr
                to_sync.append(arr)

    if fallback_rows:
        to_sync.append(logits)
    if proposals_list is None:
        to_sync.append(blocks)

    # ONE SINGLE GPU SYNC POINT PER ROUND across drafting + verify + sampling!
    settle_owner_work(*to_sync)
    if proposals_list is None:
        proposals_list = [[int(t) for t in row[1:]] for row in blocks.tolist()]
    draft_bad_list = (
        [bool(x) for x in draft_bad_gpu.tolist()] if draft_bad_gpu is not None else None
    )
    argmax_grid = (
        [[int(t) for t in row] for row in argmax_arr.tolist()]
        if argmax_arr is not None
        else None
    )
    topk_ids_np = np.asarray(topk_ids_gpu, dtype=np.int64) if topk_ids_gpu is not None else None
    topk_vals_np = np.asarray(topk_vals_gpu, dtype=np.float64) if topk_vals_gpu is not None else None
    topk_se_np = np.asarray(topk_se_gpu, dtype=np.float64) if topk_se_gpu is not None else None
    topk_bad_np = np.asarray(topk_bad_gpu, dtype=bool) if topk_bad_gpu is not None else None
    draft_s_ids_np = (
        np.asarray(draft_sparse_ids_gpu, dtype=np.int64) if need_host_draft_sparse else None
    )
    draft_s_probs_np = (
        np.asarray(draft_sparse_probs_gpu, dtype=np.float64) if need_host_draft_sparse else None
    )
    cross_q_d_np = {b: np.asarray(a, dtype=np.float64) for b, a in cross_q_d_gpu.items()}
    cross_q_cand_np = {b: np.asarray(a, dtype=np.float64) for b, a in cross_q_cand_gpu.items()}
    full_p_d_np = np.asarray(full_p_d_gpu, dtype=np.float64) if full_p_d_gpu is not None else None
    full_q_d_np = np.asarray(full_q_d_gpu, dtype=np.float64) if full_q_d_gpu is not None else None
    full_drawn_np = np.asarray(full_drawn_gpu, dtype=np.int64) if full_drawn_gpu is not None else None
    full_bad_np = np.asarray(full_bad_gpu, dtype=bool) if full_bad_gpu is not None else None
    fallback_draft_full_np = {
        b: np.asarray(a, dtype=np.float64) for b, a in fallback_draft_full_gpu.items()
    }
    verify_forward_s = max(0.0, time.perf_counter() - verify_started)

    def _draft_dist_for_fallback(
        b_idx: int, pos_idx: int, d_tok_id: int, vocab_sz: int
    ) -> np.ndarray | SparseDistribution:
        dk = draft_state["row_kind"][b_idx]
        if draft_modes[b_idx] == "copy" or dk == "one_hot":
            return SparseDistribution.one_hot(d_tok_id, vocab_sz)
        if dk == "sparse_topk" and has_draft_sparse:
            si_local = draft_state["sparse_pos"][b_idx]
            if draft_s_ids_np is not None and draft_s_probs_np is not None:
                d_ids_r = draft_s_ids_np[si_local, pos_idx]
                d_probs_r = draft_s_probs_np[si_local, pos_idx]
            else:
                d_ids_g = draft_sparse_ids_gpu[si_local, pos_idx]
                d_probs_g = draft_sparse_probs_gpu[si_local, pos_idx]
                settle_owner_work(d_ids_g, d_probs_g)
                d_ids_r = np.asarray(d_ids_g, dtype=np.int64)
                d_probs_r = np.asarray(d_probs_g, dtype=np.float64)
            d_keep_r = d_probs_r > 0.0
            return SparseDistribution(d_ids_r[d_keep_r], d_probs_r[d_keep_r], vocab_sz)
        if dk == "full_gpu" and has_draft_full:
            if b_idx in fallback_draft_full_np:
                return fallback_draft_full_np[b_idx][pos_idx]
            q_row = draft_full_gpu[draft_state["full_pos"][b_idx], pos_idx]
            settle_owner_work(q_row)
            return np.asarray(q_row, dtype=np.float64)
        return SparseDistribution.one_hot(d_tok_id, vocab_sz)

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
        tkind = target_kind[b]
        dkind = draft_state["row_kind"][b]
        has_guard = slot.guard is not None

        try:
            if draft_bad_list is not None and draft_bad_list[b]:
                raise NonFiniteLogitsError(
                    "non-finite logits in batched sampled drafter",
                    vocab_size=V,
                )

            for pos in range(proposal_k):
                if len(slot.tokens) + len(emitted) >= slot.request.max_tokens:
                    stopped_b = True
                    break
                if slot.request.cancel_requested():
                    slot.cancelled = True
                    stopped_b = True
                    break
                working = [*slot.tokens, *emitted] if has_guard else None
                d_tok = guesses[pos]
                overlay = slot.overlay_for(working) if has_guard else None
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
                elif tkind == "topk" and overlay is None:
                    ti = topk_pos[b]
                    target_sp = (
                        None
                        if topk_bad_np[ti, pos]
                        else _sparse_distribution_from_topk_candidates(
                            topk_ids_np[ti, pos],
                            topk_vals_np[ti, pos],
                            vocab_size=V,
                            config=slot.sampler,
                            sum_exp_full=(
                                float(topk_se_np[ti, pos]) if topk_se_np is not None else None
                            ),
                        )
                    )
                    if target_sp is not None:
                        if b in cross_q_d_np:
                            q_map = {
                                int(tid): float(qv)
                                for tid, qv in zip(
                                    topk_ids_np[ti, pos], cross_q_cand_np[b][pos]
                                )
                            }
                            q_on_t = np.array(
                                [q_map.get(int(t), 0.0) for t in target_sp.token_ids],
                                dtype=np.float64,
                            )
                            token, was_accepted = _verify_sparse_target_with_q_subset(
                                target_sp,
                                float(cross_q_d_np[b][pos]),
                                q_on_t,
                                d_tok,
                                slot.rng,
                            )
                        else:
                            if draft_modes[b] == "copy" or dkind != "sparse_topk" or draft_s_ids_np is None:
                                draft_q: np.ndarray | SparseDistribution = SparseDistribution.one_hot(
                                    d_tok, V
                                )
                            else:
                                si = draft_state["sparse_pos"][b]
                                d_ids_row = draft_s_ids_np[si, pos]
                                d_probs_row = draft_s_probs_np[si, pos]
                                d_keep = d_probs_row > 0.0
                                draft_q = SparseDistribution(
                                    d_ids_row[d_keep], d_probs_row[d_keep], V
                                )
                            decision = verify_one_token(target_sp, draft_q, d_tok, slot.rng)
                            token = int(decision.token_id)
                            was_accepted = bool(decision.accepted)
                    else:
                        # Rare tie spillover, FP32 nucleus boundary, or non-finite row -> exact FP64 fallback.
                        target_p = slot.target_distribution(row_logits[pos], working=working)
                        draft_q = _draft_dist_for_fallback(b, pos, d_tok, len(target_p))
                        decision = verify_one_token(target_p, draft_q, d_tok, slot.rng)
                        token = int(decision.token_id)
                        was_accepted = bool(decision.accepted)
                elif tkind == "full_gpu" and overlay is None:
                    fi = full_pos[b]
                    if not full_bad_np[fi, pos]:
                        p_val = float(full_p_d_np[fi, pos])
                        q_val = float(full_q_d_np[fi, pos])
                        if q_val <= 0.0:
                            accept_p = 1.0 if p_val > 0.0 else 0.0
                        else:
                            accept_p = min(1.0, p_val / q_val)
                        if float(slot.rng.random()) <= accept_p:
                            token = d_tok
                            was_accepted = True
                        else:
                            token = int(full_drawn_np[fi, pos])
                            was_accepted = False
                    else:
                        # Non-finite row OR rare FP32 nucleus/cutoff boundary -> exact FP64 recompute.
                        target_p = slot.target_distribution(row_logits[pos], working=working)
                        draft_q = _draft_dist_for_fallback(b, pos, d_tok, len(target_p))
                        decision = verify_one_token(target_p, draft_q, d_tok, slot.rng)
                        token = int(decision.token_id)
                        was_accepted = bool(decision.accepted)
                else:
                    target_p = slot.target_distribution(row_logits[pos], working=working)
                    draft_q = _draft_dist_for_fallback(b, pos, d_tok, len(target_p))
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
                if has_guard:
                    slot.guard.observe(JoinedTokens(slot.tokens, emitted))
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
                working = [*slot.tokens, *emitted] if has_guard else None
                overlay = slot.overlay_for(working) if has_guard else None
                if slot.is_greedy and overlay is None and row_argmax is not None:
                    bonus = row_argmax[proposal_k]
                    slot.observe_emitted(bonus)
                elif tkind == "topk" and overlay is None:
                    ti = topk_pos[b]
                    bonus_sp = (
                        None
                        if topk_bad_np[ti, proposal_k]
                        else _sparse_distribution_from_topk_candidates(
                            topk_ids_np[ti, proposal_k],
                            topk_vals_np[ti, proposal_k],
                            vocab_size=V,
                            config=slot.sampler,
                            sum_exp_full=(
                                float(topk_se_np[ti, proposal_k])
                                if topk_se_np is not None
                                else None
                            ),
                        )
                    )
                    if bonus_sp is not None:
                        bonus = sample_from_distribution(bonus_sp, slot.rng)
                        slot.observe_emitted(bonus)
                    else:
                        bonus = slot.draw_exact_fp64(row_logits[proposal_k], working=working)
                elif tkind == "full_gpu" and overlay is None:
                    if not full_bad_np[full_pos[b], proposal_k]:
                        bonus = int(full_drawn_np[full_pos[b], proposal_k])
                        slot.observe_emitted(bonus)
                    else:
                        bonus = slot.draw_exact_fp64(row_logits[proposal_k], working=working)
                else:
                    bonus = slot.draw_from_logits(row_logits[proposal_k], working=working)
                emitted.append(bonus)
                if slot.repetition is not None:
                    slot.repetition.observe(slot.tokens, emitted)
                if has_guard:
                    slot.guard.observe(JoinedTokens(slot.tokens, emitted))
        except Exception as slot_exc:
            if not (isolate_slot_errors or slot.isolate_errors):
                raise
            slot.slot_error = slot_exc
            slot.finished = True
            emitted_by_row[b] = []
            kept_by_row[b] = 1
            accepted_by_row[b] = 0
            rejected_by_row[b] = 0
            continue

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
    _observe_mixed_round(rt, active, features, kept_by_row)

    round_s = max(0.0, time.perf_counter() - round_started)
    verify_s = max(0.0, time.perf_counter() - verify_started)
    still_active = []
    finished = []
    keep_indices = []
    for b, slot in enumerate(active):
        if slot.slot_error is not None:
            slot.finished = True
            finished.append(slot)
            continue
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

    _retire_rows(rt, active, batch_cache, keep_indices, logits=logits, features=features, kept=kept_by_row)
    return still_active, finished


def _check_decode_round_memory(
    batch_cache: list[Any] | None,
    next_step_tokens: int,
    *,
    pressure_abort_check: Callable[[], bool] | None = None,
    decode_growth_check: Callable[[int], bool | tuple[bool, Any]] | None = None,
    state: Any = None,
) -> None:
    """Honor sustained-pressure abort and reprice global KV bank growth before a decode round.

    Zero overhead on steady-state rounds: checks only a fast boolean for sustained
    pressure and integer capacity bounds on global KV banks; calls the memory
    headroom callback ONLY when at least one global KV bank is about to grow.
    """
    if pressure_abort_check is not None and pressure_abort_check():
        raise MemoryError(
            "insufficient memory: sustained critical memory pressure during batched decode; "
            "aborted before exceeding memory budget"
        )
    growth_bytes = estimate_batch_kv_growth_bytes(batch_cache, next_step_tokens)
    if growth_bytes <= 0:
        return
    if decode_growth_check is not None:
        verdict = decode_growth_check(growth_bytes)
        if isinstance(verdict, tuple):
            ok = bool(verdict[0])
            reason = (
                str(verdict[1].get("reason", "memory_limit"))
                if isinstance(verdict[1], dict)
                else str(verdict[1])
            )
        else:
            ok = bool(verdict)
            reason = "memory_limit"
        if not ok:
            raise MemoryError(
                f"insufficient memory: batched KV bank growth (+{growth_bytes} bytes) "
                f"refused ({reason}) before exceeding memory budget"
            )
        return
    if state is None or bool(getattr(state, "allow_swap", False)):
        return
    caps = getattr(state, "metal_memory_caps", None)
    limit = int(caps.get("memory_limit_bytes") or 0) if isinstance(caps, dict) else 0
    if limit <= 0:
        return
    try:
        active = int(mx.get_active_memory())
    except Exception:
        active = 0
    if active > 0 and (active + growth_bytes) > int(limit * 0.97):
        raise MemoryError(
            f"insufficient memory: batched KV bank growth (+{growth_bytes} bytes) "
            f"would exceed memory budget ({limit} bytes)"
        )


def _prepare_decode_round_memory(
    batch_cache: list[Any] | None,
    next_step_tokens: int,
    *,
    max_remaining_tokens: int = 0,
    pressure_abort_check: Callable[[], bool] | None = None,
    decode_growth_check: Callable[[int], bool | tuple[bool, Any]] | None = None,
    state: Any = None,
) -> int:
    """Enforce sustained-pressure abort + KV growth guard and pre-grow global KV banks
    BEFORE ``_step_batch_round`` whenever a bank is about to grow.

    Zero overhead on steady-state rounds (returns ``0`` with zero callbacks or
    allocations whenever ``estimate_batch_kv_growth_bytes(batch_cache, next_step_tokens) == 0``).
    When a global ``BatchKVCache`` MUST grow (e.g. right after ``merge_inkling_caches``
    where ``cap == max_prompt_len``), price the usual 512-token headroom or just the next
    step on tight hosts. A busy batch can share a larger checked layout across late joins.
    """
    if pressure_abort_check is not None and pressure_abort_check():
        raise MemoryError(
            "insufficient memory: sustained critical memory pressure during batched decode; "
            "aborted before exceeding memory budget"
        )
    step_toks = max(1, int(next_step_tokens))
    min_growth = estimate_batch_kv_growth_bytes(batch_cache, step_toks)
    if min_growth <= 0:
        return 0
    rem = max(0, int(max_remaining_tokens))
    desired_toks = max(step_toks, min(rem + step_toks, 512)) if rem > 0 else step_toks
    # A longer arriving prompt fills the fast bank exactly. Each new capacity
    # needs a fresh verifier for every batch size seen as peers join and leave.
    caps = getattr(state, "metal_memory_caps", None)
    model = getattr(getattr(state, "runtime", None), "model", None)
    if (
        rem >= 1536 and decode_growth_check is not None
        and isinstance(caps, dict) and int(caps.get("total_ram_bytes") or 0) >= (48 << 30)
        and getattr(model, "_mtplx_inkling_batch_tree_verify_site", None) is not None
        and batch_dflash2_enabled() and batch_native_replay_enabled()
    ):
        for bank in batch_cache:
            ends = getattr(bank, "_mtplx_bank_end", ())
            if not 4 <= len(ends) <= MAX_BATCH_DFLASH2_SLOTS:
                continue
            end = max(ends)
            if end != bank.keys.shape[2]:
                continue
            # Reach the next 2K boundary only within two extra 512-row steps.
            extra = -round_up(end + desired_toks, 512) % 2048
            if extra == 0 or extra > 1024:
                break
            aligned = desired_toks + extra
            peak = estimate_batch_kv_growth_bytes(batch_cache, aligned)
            try:
                verdict = decode_growth_check(peak)
            except MemoryError as exc:
                if "pressure_abort" in str(exc):
                    raise
                break
            # The server permits ordinary growth without a live memory reading.
            # Reserve extra rows only on a positive headroom check.
            if isinstance(verdict, tuple):
                ok, detail = verdict
                reason = detail.get("reason") if isinstance(detail, dict) else detail
                if reason == "pressure_abort":
                    raise MemoryError("insufficient memory: batched KV bank growth refused (pressure_abort)")
                if ok and reason == "ok":
                    return pregrow_fast_batch_kv(batch_cache, aligned)
            break
    desired_growth = estimate_batch_kv_growth_bytes(batch_cache, desired_toks)
    approved_toks = desired_toks
    try:
        _check_decode_round_memory(
            batch_cache,
            desired_toks,
            pressure_abort_check=None,
            decode_growth_check=decode_growth_check,
            state=state,
        )
    except MemoryError as exc:
        if desired_growth > min_growth and "pressure_abort" not in str(exc):
            _check_decode_round_memory(
                batch_cache,
                step_toks,
                pressure_abort_check=None,
                decode_growth_check=decode_growth_check,
                state=state,
            )
            approved_toks = step_toks
        else:
            raise
    return pregrow_fast_batch_kv(batch_cache, approved_toks)


def generate_batch(
    rt: Any,
    requests: Sequence[InklingBatchRequest],
    *,
    depth: int | None = None,
    pressure_abort_check: Callable[[], bool] | None = None,
    decode_growth_check: Callable[[int], bool | tuple[bool, Any]] | None = None,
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
    dflash2_rt = getattr(rt, "dflash2", None)
    verify_rows = (
        int(dflash2_rt.max_tree_width)
        if dflash2_rt is not None and batch_dflash2_enabled()
        else (rt.drafter.width if rt.drafter is not None else 1)
    )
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
    try:
        for idx, slot in enumerate(slots):
            slot.defer_prompt_commit = True
            slot.reply_growth_check = decode_growth_check
            _prefill_slot(
                rt,
                slot,
                abort_check=pressure_abort_check,
            )
            if slot.finished:
                slot.flush_prompt_commit(rt)
                results[idx] = slot.finalize(rt, effective_depth=effective_depth)
                slot.cache = None
                slot.dflash_ctx = None
            else:
                active.append(slot)

        if active:
            batch_cache = merge_inkling_caches([slot.cache for slot in active])
            defer_active_commit = len(active) >= 2
            for slot in active:
                slot.cache = None
                if not defer_active_commit:
                    try:
                        slot.flush_prompt_commit(rt)
                    finally:
                        slot._pending_prompt_commit = None
            base_next_step = (
                1 + effective_depth
                if (rt.drafter is not None and effective_depth > 0)
                else 1
            )
            while active:
                round_next_step = (
                    _choose_batch_dflash2_width(rt.dflash2, active)
                    if _batch_can_use_dflash2(rt, active)
                    else base_next_step
                )
                _prepare_decode_round_memory(
                    batch_cache,
                    round_next_step,
                    max_remaining_tokens=max(slot.remaining for slot in active),
                    pressure_abort_check=pressure_abort_check,
                    decode_growth_check=decode_growth_check,
                )
                active, newly_finished = _step_batch_round(
                    rt, active, batch_cache, effective_depth=effective_depth
                )
                for done_slot in newly_finished:
                    done_slot.flush_prompt_commit(rt)
                    results[slot_index[id(done_slot)]] = done_slot.finalize(
                        rt, effective_depth=effective_depth
                    )
                    done_slot.dflash_ctx = None
    finally:
        for slot in slots:
            slot._pending_prompt_commit = None
            slot.cache = None
            slot.dflash_ctx = None

    return [res for res in results if res is not None]


@dataclass
class _ServiceJob:
    request: InklingBatchRequest
    future: Future = field(default_factory=Future)
    created_s: float = field(default_factory=time.perf_counter)
    admitted_s: float | None = None
    resumed: _BatchSlot | None = None


# Set only around a service-owned solo run. A late arrival transfers the
# live slot after a complete round, unwinding the solo lock and trace scopes.
_SOLO_BATCH = ContextVar("inkling_solo_batch", default=None)


class _JoinBatch(Exception):
    def __init__(self, slot, peer):
        self.slot, self.peer = slot, peer


def _yield_inkling_owner(owner):
    if owner is not None and owner.has_higher_priority_pending():
        # The batch owns no lock or sinks. A solo runner has its own outer
        # suspend/resume guard. Only admit one bounded job, never a decoder.
        with owner.preemption_guard(lambda: None):
            if not owner.yield_to_higher_priority(one_batch_prefix="postcommit.stream.final:"):
                owner.yield_to_higher_priority(one_batch_prefix="inkling.vision")


class InklingMTPBatchService:
    """Continuous-batching speculative decode service for Inkling 2 Mini.

    - Lone requests begin on ``request.solo_runner``. A block-drafter slot can
      carry its existing state into a shared round when a peer arrives.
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
        decode_growth_check: Callable[[int], bool | tuple[bool, Any]] | None = None,
    ) -> None:
        self.state = state
        self.decode_batch_max = max(2, int(decode_batch_max))
        self.batch_wait_s = max(0.0, float(batch_wait_s))
        self.depth = depth
        self.auto_schedule = bool(auto_schedule)
        self._admission_check = admission_check
        self._pressure_abort_check = pressure_abort_check
        self._decode_growth_check = decode_growth_check
        self._condition = Condition()
        self._pending: list[_ServiceJob] = []
        self._active_count = 0
        self._active_ids: tuple[str, ...] = ()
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
            pending_ids = [
                job.request.request_id
                for job in self._pending
                if not (job.request.cancel_requested() or job.future.cancelled())
            ]
            return {
                "backend": "inkling2_loop",
                "pending": len(pending_ids),
                "active": int(self._active_count),
                "active_request_ids": list(self._active_ids),
                "pending_request_ids": pending_ids,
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
        try:
            scheduler.submit_foreground(self._pump, batch_key="inkling_mtp_batch.pump")
        except BaseException as exc:
            self._fail_pending(exc)
            raise

    def _cancel_exc(self, req: InklingBatchRequest) -> BaseException:
        if req.cancel_error is not None:
            return req.cancel_error(req)
        return RuntimeError(f"request {req.request_id} cancelled")

    def _can_skip_gather(self, req: InklingBatchRequest) -> bool:
        # Keep explicit waits and the gather window for runners that cannot
        # promote. Peers arriving during the first read can join at its end.
        args = getattr(self.state, "args", None)
        return (
            req.solo_runner is not None
            and not getattr(args, "batch_wait_ms", None)
            and getattr(args, "verify_strategy", None) != "target_prefix"
            and getattr(self.state.runtime, "dflash2", None) is not None
            and batch_dflash2_enabled()
            and req.draft_sampler is None
            and req.constraint is None
            and not (req.sampler.presence_penalty or req.sampler.frequency_penalty)
            and client_controls(req.sampler) in ((), ("min_p",))
        )

    def _pop_pending(self, limit: int, *, wait: bool) -> list[_ServiceJob]:
        cancelled: list[_ServiceJob] = []
        selected: list[_ServiceJob] = []
        with self._condition:
            if self._shutdown:
                return []
            if (
                wait and self.batch_wait_s and 0 < len(self._pending) < limit
                and not self._can_skip_gather(self._pending[0].request)
            ):
                self._condition.wait_for(
                    lambda: len(self._pending) >= limit or self._shutdown, timeout=self.batch_wait_s
                )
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
                "_final_state": res.final_state,
                "_token_times": list(res.token_times),
                "_generation_limits": dict(job.request.generation_limits),
                "finish_reason": res.finish_reason,
            }
        )

    def _late_peer(self, length):
        if not self._pending or (self._pressure_abort_check and self._pressure_abort_check()):
            return None
        with self._condition:
            pending = tuple(self._pending)
        for peer in pending:
            if not peer.future.done() and not peer.request.cancel_requested() and self._can_admit_concurrent(
                [peer], existing_batch_size=1, existing_max_len=length,
            ):
                return peer
        return None

    def _run_solo(self, job: _ServiceJob) -> list[_ServiceJob] | None:
        with self._condition:
            self._solo_runs += 1
            self._active_count = 1
            self._active_ids = (job.request.request_id,)
            self._last_batch_size = 1
            self._batch_histogram[1] += 1
        try:
            if job.request.cancel_requested():
                raise self._cancel_exc(job.request)
            if job.request.solo_runner is not None:
                token = _SOLO_BATCH.set((self, job.request, current_owner_scheduler()))
                try:
                    result = dict(job.request.solo_runner())
                except _JoinBatch as join:
                    # Release the solo generator's references before merging.
                    join.__traceback__ = None
                    promoted, peer = join.slot, join.peer
                else:
                    promoted = None
                finally:
                    _SOLO_BATCH.reset(token)
                if promoted is not None:
                    with self._condition:
                        jobs = [job]
                        if peer in self._pending:
                            self._pending.remove(peer)
                            peer.admitted_s = time.perf_counter()
                            jobs.append(peer)
                    promoted.isolate_errors = True
                    promoted.reply_growth_check = self._decode_growth_check
                    job.resumed = promoted
                    return jobs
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
                self._active_ids = ()

    def _requeue_front(self, jobs: list[_ServiceJob], *, memory: bool = True) -> None:
        if not jobs:
            return
        with self._condition:
            if self._shutdown:
                to_cancel = list(jobs)
            else:
                self._pending = list(jobs) + self._pending
                if memory:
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
        owned_jobs: dict[int, _ServiceJob] = {id(job): job for job in initial_jobs}
        active_pairs: list[tuple[_ServiceJob, _BatchSlot]] = []
        batch_cache: list[Any] | None = None

        def _release_owned(job: _ServiceJob) -> None:
            owned_jobs.pop(id(job), None)

        def _fail_job(job: _ServiceJob, exc: BaseException) -> None:
            try:
                if not job.future.done():
                    job.future.set_exception(exc)
            finally:
                _release_owned(job)

        try:
            rt = self.state.runtime
            effective_depth = _resolve_batch_depth(rt, self.depth)
            tokenizer = getattr(rt, "tokenizer", None)
            default_stops = (
                frozenset(_default_stop_tokens(tokenizer))
                if tokenizer is not None
                else frozenset()
            )
            dflash2_rt = getattr(rt, "dflash2", None)
            verify_rows = (
                int(dflash2_rt.max_tree_width)
                if dflash2_rt is not None and batch_dflash2_enabled()
                else (rt.drafter.width if rt.drafter is not None else 1)
            )
            prompt_indexes = SessionPromptIndexes.for_runtime(rt)

            def build_slots(jobs: list[_ServiceJob]) -> list[tuple[_ServiceJob, _BatchSlot]]:
                built: list[tuple[_ServiceJob, _BatchSlot]] = []
                rows = 0
                for index, job in enumerate(jobs):
                    # Open a pair first. Once decoding, give every ready slot
                    # a round between substantial reads. Count actual suffix
                    # rows so short tool continuations can still join together.
                    if rows >= 512 and len(active_pairs) + len(built) >= 2:
                        self._requeue_front(jobs[index:], memory=False)
                        for waiting in jobs[index:]:
                            _release_owned(waiting)
                        break
                    if job.request.cancel_requested() or job.future.cancelled():
                        job.resumed = None
                        _fail_job(job, self._cancel_exc(job.request))
                        continue
                    if job.resumed is not None:
                        built.append((job, job.resumed))
                        job.resumed = None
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
                    slot.isolate_errors = True
                    slot.defer_prompt_commit = True
                    slot.reply_growth_check = self._decode_growth_check
                    try:
                        _prefill_slot(
                            rt,
                            slot,
                            abort_check=self._pressure_abort_check,
                        )
                    except BaseException as slot_exc:
                        slot._pending_prompt_commit = None
                        slot.cache = None
                        if job.request.cancel_requested() or isinstance(
                            slot_exc, (PostcommitAbort, NonFiniteLogitsError)
                        ):
                            exc_out = (
                                self._cancel_exc(job.request)
                                if job.request.cancel_requested()
                                else slot_exc
                            )
                            _fail_job(job, exc_out)
                            continue
                        raise
                    rows += slot.suffix_tokens
                    if (
                        slot.finished
                        or slot.cancelled
                        or slot.callback_error is not None
                        or slot.slot_error is not None
                        or job.request.cancel_requested()
                    ):
                        try:
                            slot.flush_prompt_commit(rt)
                            if slot.slot_error is not None:
                                _fail_job(job, slot.slot_error)
                            elif slot.callback_error is not None:
                                _fail_job(job, slot.callback_error)
                            elif slot.cancelled or job.request.cancel_requested():
                                _fail_job(job, self._cancel_exc(job.request))
                            else:
                                res = slot.finalize(rt, effective_depth=effective_depth)
                                if slot.callback_error is not None:
                                    _fail_job(job, slot.callback_error)
                                else:
                                    self._publish_result(job, res)
                                    _release_owned(job)
                        except BaseException as done_exc:
                            _fail_job(job, done_exc)
                        finally:
                            slot._pending_prompt_commit = None
                            slot.cache = None
                    else:
                        built.append((job, slot))
                return built

            active_pairs = build_slots(initial_jobs)
            # This list belongs to pump_once too. A second owner of a finished
            # future pins its entire detached reply until the last peer leaves.
            initial_jobs.clear()
            if not active_pairs:
                return
            with self._condition:
                self._batched_runs += 1
                self._active_count = len(active_pairs)
                self._active_ids = tuple(j.request.request_id for j, _ in active_pairs)
            batch_cache = merge_inkling_caches([slot.cache for _, slot in active_pairs])
            defer_active_commit = len(active_pairs) >= 2
            for merged_job, merged_slot in active_pairs:
                merged_slot.cache = None
                if not defer_active_commit:
                    try:
                        merged_slot.flush_prompt_commit(rt)
                    finally:
                        merged_slot._pending_prompt_commit = None
            merged_job = merged_slot = None

            base_next_step = (
                1 + effective_depth
                if (rt.drafter is not None and effective_depth > 0)
                else 1
            )

            owner = current_owner_scheduler()
            first_round = True
            while active_pairs:
                # A retired request's HTTP writer can arrive several rounds later.
                _yield_inkling_owner(owner)
                # Dynamically admit newly arriving requests up to decode_batch_max,
                # pricing the padded batch merge delta before admitting each arrival.
                room = 0 if first_round else self.decode_batch_max - len(active_pairs)
                first_round = False
                if room > 0 and not (
                    self._pressure_abort_check is not None
                    and self._pressure_abort_check()
                ):
                    candidates = self._pop_pending(room, wait=False)
                    if candidates:
                        # Claim ownership IMMEDIATELY upon dequeue (before admission runs)
                        # so an admission exception can never strand callers waiting forever.
                        for cand in candidates:
                            owned_jobs[id(cand)] = cand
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
                            for djob in deferred_arrivals:
                                _release_owned(djob)
                        if admitted_arrivals:
                            new_pairs = build_slots(admitted_arrivals)
                            if new_pairs:
                                new_cache = merge_inkling_caches(
                                    [pair_slot.cache for _, pair_slot in new_pairs]
                                )
                                try:
                                    for _pair_job, pair_slot in new_pairs:
                                        pair_slot.cache = None
                                    extend_inkling_batch_cache(batch_cache, new_cache)
                                finally:
                                    new_cache = None
                                active_pairs.extend(new_pairs)
                                with self._condition:
                                    self._active_count = len(active_pairs)
                                    self._active_ids = tuple(
                                        j.request.request_id for j, _ in active_pairs
                                    )
                        # Drop transient arrival references from this frame so completed
                        # arrivals can be garbage-collected while long slots stay active.
                        candidates = None
                        cand = None
                        admitted_arrivals = None
                        deferred_arrivals = None
                        djob = None
                        new_pairs = None
                        _pair_job = None
                        pair_slot = None

                # Honor sustained-pressure abort, reprice global KV bank growth, and
                # pre-grow global banks BEFORE dispatching the next decode round.
                slots_peek = [slot for _, slot in active_pairs]
                round_next_step = (
                    _choose_batch_dflash2_width(rt.dflash2, slots_peek)
                    if _batch_can_use_dflash2(rt, slots_peek)
                    else base_next_step
                )
                try:
                    _prepare_decode_round_memory(
                        batch_cache,
                        round_next_step,
                        max_remaining_tokens=max(
                            (slot.remaining for _, slot in active_pairs),
                            default=0,
                        ),
                        pressure_abort_check=self._pressure_abort_check,
                        decode_growth_check=self._decode_growth_check,
                        state=self.state,
                    )
                except MemoryError as mem_exc:
                    with self._condition:
                        self._last_error = f"{type(mem_exc).__name__}: {mem_exc}"
                    for active_job, _ in active_pairs:
                        _fail_job(active_job, mem_exc)
                    active_pairs = []
                    break

                B = len(active_pairs)
                with self._condition:
                    self._active_count = B
                    self._last_batch_size = B
                    self._batch_histogram[B] += 1

                job_by_slot = {id(slot): job for job, slot in active_pairs}
                slots_in = slots_peek
                still_active, newly_finished = _step_batch_round(
                    rt,
                    slots_in,
                    batch_cache,
                    effective_depth=effective_depth,
                )
                with self._condition:
                    self._verify_rounds += 1
                    if newly_finished:
                        self._active_count = len(still_active)
                        self._active_ids = tuple(
                            s.request.request_id for s in still_active
                        )
                for done_slot in newly_finished:
                    done_job = job_by_slot[id(done_slot)]
                    try:
                        done_slot.flush_prompt_commit(rt)
                        if done_slot.slot_error is not None:
                            _fail_job(done_job, done_slot.slot_error)
                            continue
                        if done_slot.callback_error is not None:
                            _fail_job(done_job, done_slot.callback_error)
                            continue
                        res = done_slot.finalize(rt, effective_depth=effective_depth)
                        with self._condition:
                            self._accepted_drafts += int(done_slot.accepted)
                            self._rejected_drafts += int(done_slot.rejects)
                        if done_slot.callback_error is not None:
                            _fail_job(done_job, done_slot.callback_error)
                        else:
                            self._publish_result(done_job, res)
                            _release_owned(done_job)
                    except BaseException as done_exc:
                        _fail_job(done_job, done_exc)
                    finally:
                        res = None
                        done_slot.dflash_ctx = None
                active_pairs = [(job_by_slot[id(s)], s) for s in still_active]
                done_slot = None
                done_job = None
                newly_finished = None
                job_by_slot = None
                slots_in = None
                slots_peek = None
                still_active = None
        except BaseException as exc:
            with self._condition:
                self._last_error = f"{type(exc).__name__}: {exc}"
            for job in list(owned_jobs.values()):
                if not job.future.done():
                    job.future.set_exception(exc)
            raise
        finally:
            batch_cache = None
            for _, slot in active_pairs:
                slot._pending_prompt_commit = None
                slot.cache = None
                slot.dflash_ctx = None
            for job in list(owned_jobs.values()):
                if not job.future.done():
                    if job.request.cancel_requested():
                        job.future.set_exception(self._cancel_exc(job.request))
                    else:
                        job.future.set_exception(
                            RuntimeError(
                                f"Inkling batch job {job.request.request_id} ended without result"
                            )
                        )
            owned_jobs.clear()
            with self._condition:
                self._active_count = 0
                self._active_ids = ()

    def _admit_initial(self, jobs: list[_ServiceJob]) -> list[_ServiceJob]:
        admitted, deferred = jobs[:1], []
        try:
            for cand in jobs[1:]:
                if self._can_admit_concurrent(admitted + [cand]):
                    admitted.append(cand)
                else:
                    deferred.append(cand)
        except BaseException as exc:
            with self._condition:
                self._last_error = f"{type(exc).__name__}: {exc}"
            for job in jobs:
                if not job.future.done():
                    job.future.set_exception(exc)
            raise
        self._requeue_front(deferred)
        return admitted

    def pump_once(self, *, wait: bool = False) -> bool:
        jobs = self._pop_pending(self.decode_batch_max, wait=wait)
        if not jobs:
            return False
        if len(jobs) > 1:
            jobs = self._admit_initial(jobs)
        if len(jobs) == 1:
            jobs = self._run_solo(jobs[0])
        if jobs:
            self._run_continuous(jobs)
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
