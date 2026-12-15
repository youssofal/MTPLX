"""Fixed-width Qwen 35B MTP cohort service.

Request threads enqueue independent jobs.  One existing model-owner thread seals
an immutable cohort, selects the narrowest preinstalled fixed-width lane that
fits it (real width 2-3 -> native B3/T2 when installed, otherwise B8/T2), runs
that lane, and closes each future.  A sealed cohort keeps its width for its
lifetime; no request is admitted into an active cohort and no AR route exists
here.

``MTPLX_MTP_BATCH_FORCE_WIDTH`` (default off, read once at construction) pins
lane selection to one installed width for matched A/B measurement — e.g. ``8``
forces small cohorts through the padded B8 graph as the control arm.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Callable, Hashable
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Event, Lock
from typing import Any

from mtplx.a3b_mtp_batch import (
    A3BMTPBatchRequest,
    A3BMTPBatchResult,
    generate_a3b_mtp_batch,
)
from mtplx.decode_timing import decode_rate
from mtplx.sampling import SamplerConfig


class MTPBatchFinalizeOwnership:
    """Coordinate request-thread cancellation with model-owner cleanup."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._owner_jobs = 0
        self._owner_admitted = False
        self._owner_finalized = False
        self._owner_finalize_failed = False
        self._local_claimed = False

    def accept_owner(self) -> bool:
        with self._lock:
            if self._local_claimed:
                return False
            self._owner_jobs += 1
            return True

    def mark_admitted(self) -> bool:
        with self._lock:
            if self._owner_jobs <= 0:
                raise RuntimeError("MTP batch finalize ownership was not accepted")
            if self._local_claimed:
                return False
            self._owner_admitted = True
            return True

    def owner_finished(self, *, finalized: bool) -> None:
        with self._lock:
            if self._owner_jobs <= 0:
                raise RuntimeError("MTP batch finalize ownership was not accepted")
            self._owner_jobs -= 1
            self._owner_finalized = self._owner_finalized or bool(finalized)
            self._owner_finalize_failed = bool(
                self._owner_finalize_failed or (self._owner_admitted and not finalized)
            )

    def claim_cancellation_finalize(self) -> str:
        """Return the truthful cleanup scope for a cancelled MTP request."""

        with self._lock:
            if self._owner_finalize_failed:
                return "cohort_owner_finalize_failed"
            if self._owner_admitted or self._owner_finalized:
                return "cohort_owner_after_decode"
            self._local_claimed = True
            return "not_required_before_admission"


@dataclass(eq=False)
class MTPBatchJob:
    request_id: str
    prompt_ids: list[int]
    max_tokens: int
    sampler: SamplerConfig
    draft_sampler: SamplerConfig
    seed: int
    stop_token_ids: set[int]
    token_callback: Callable[[list[int]], None] | None
    compatibility_key: Hashable
    generation_limits: dict[str, Any]
    solo_runner: Callable[["MTPBatchJob"], dict[str, Any]] | None
    cancel_error: Callable[["MTPBatchJob"], BaseException]
    cancel_event: Event = field(default_factory=Event)
    finalize_ownership: MTPBatchFinalizeOwnership = field(
        default_factory=MTPBatchFinalizeOwnership
    )
    prefill_callback: Callable[[dict[str, Any]], None] | None = None
    request_observability: dict[str, Any] = field(default_factory=dict)
    omit_speculative_bonus: bool = False
    session_id: str | None = None
    # Session-bank hooks (fail-safe accelerators, see A3BMTPBatchRequest).
    session_restore: Callable[[], Any] | None = None
    session_commit: Callable[..., Any] | None = None
    future: Future = field(default_factory=Future, init=False)
    tokens: list[int] = field(default_factory=list, init=False)
    token_times: list[float] = field(default_factory=list, init=False)
    callback_error: BaseException | None = field(default=None, init=False)
    decode_started_s: float | None = field(default=None, init=False)
    created_s: float = field(default_factory=time.perf_counter, init=False)
    admitted_s: float | None = field(default=None, init=False)
    finalize_owner_accepted: bool = field(default=False, init=False)
    finalize_owner_finished: bool = field(default=False, init=False)

    prepare_prompt: Callable[..., Any] | None = None
    capture_final_state: bool = False
    vision_splice: Any = None

    def __post_init__(self) -> None:
        self.prompt_ids = [int(token) for token in self.prompt_ids]
        self.max_tokens = max(1, int(self.max_tokens))
        self.stop_token_ids = {int(token) for token in self.stop_token_ids}
        self.request_observability = dict(self.request_observability)
        self.generation_limits = dict(self.generation_limits)

    def cancel_requested(self) -> bool:
        return self.cancel_event.is_set()

    def emit_token(self, token: int) -> None:
        self.emit_tokens([int(token)])

    def emit_tokens(self, tokens: list[int]) -> None:
        if not tokens or self.cancel_requested():
            return
        self.tokens.extend(tokens)
        self.token_times.extend([time.perf_counter()] * len(tokens))
        visible = [token for token in tokens if token not in self.stop_token_ids]
        if visible and self.token_callback is not None:
            try:
                self.token_callback(visible)
            except Exception as exc:
                self.callback_error = exc
                self.cancel_event.set()
                if not self.future.done():
                    self.future.set_exception(exc)

    def emit_prefill(self, payload: dict[str, Any]) -> None:
        if self.prefill_callback is None:
            return
        try:
            self.prefill_callback(dict(payload))
        except Exception:
            pass

    def mark_decode_started(self) -> None:
        if self.decode_started_s is None:
            self.decode_started_s = time.perf_counter()

    def close_cancelled(self) -> None:
        self.cancel_event.set()
        if not self.future.done():
            self.future.set_exception(self.cancel_error(self))

    def finish_finalize_ownership(self, *, finalized: bool) -> None:
        if not self.finalize_owner_accepted or self.finalize_owner_finished:
            return
        self.finalize_ownership.owner_finished(finalized=finalized)
        self.finalize_owner_finished = True


class MTPBatchGenerationService:
    """Seal and execute independent fixed-width MTP cohorts."""

    def __init__(
        self,
        state: Any,
        *,
        lane: Any,
        lanes: dict[int, Any] | None = None,
        driver: Callable[[Any, list[A3BMTPBatchRequest]], A3BMTPBatchResult] = (
            generate_a3b_mtp_batch
        ),
        batch_wait_s: float = 0.02,
        auto_schedule: bool = True,
        owner_finalize: Callable[[list[MTPBatchJob]], dict[str, Any] | None]
        | None = None,
    ) -> None:
        self.state = state
        self.lane = lane
        # Installed physical widths. ``lane`` stays the primary (widest) lane
        # for compatibility keys, fingerprints, and b1-exact identity; the
        # optional ``lanes`` mapping adds narrower native graphs.
        default_width = int(
            getattr(getattr(lane, "geometry", None), "cohort_slots", 8) or 8
        )
        lane_map = {int(width): entry for width, entry in (lanes or {}).items()}
        lane_map.setdefault(default_width, lane)
        self.lanes = dict(sorted(lane_map.items()))
        self.max_width = max(self.lanes)
        forced_raw = str(
            os.environ.get("MTPLX_MTP_BATCH_FORCE_WIDTH", "") or ""
        ).strip()
        self._forced_width: int | None = None
        if forced_raw:
            try:
                forced = int(forced_raw)
            except ValueError:
                forced = None
            if forced is not None and forced in self.lanes:
                self._forced_width = forced
        self.driver = driver
        self.batch_wait_s = max(0.0, float(batch_wait_s))
        self.auto_schedule = bool(auto_schedule)
        self.owner_finalize = owner_finalize
        self._native_cohort = bool(getattr(lane, "native_programs", ()))
        self._serial_b1_exact = str(getattr(lane, "numerics_profile", "")) == "b1-exact" and not self._native_cohort
        self._run_multiple = (
            self._run_b1_exact_serial if self._serial_b1_exact else self._run_cohort
        )
        self._condition = Condition()
        self._pending: list[MTPBatchJob] = []
        self._active: list[MTPBatchJob] = []
        self._pump_scheduled = False
        self._shutdown = False
        self._last_error: str | None = None
        self._last_real_width = 0
        self._last_route_id: str | None = None
        self._batch_histogram: Counter[int] = Counter()
        self._fixed_width_histogram: Counter[int] = Counter()
        self._target_verify_cycles = 0
        self._accepted_drafts = 0
        self._rejected_drafts = 0
        self._drafted_tokens = 0
        self._solo_runs = 0
        self._native_widths: Counter[int] = Counter()
        self._late_admissions = 0
        self._native_declines: Counter[str] = Counter()
        self._native_phase_routes: dict[str, Counter] = {}
        self._native_phase_features: dict[str, Counter] = {}
        self._native_group_refusals: dict[str, Counter] = {}
        self._native_verify_cut_rounds: Counter[str] = Counter()
        self._native_verify_cut_launches: Counter[str] = Counter()
        self._native_verify_cut_refusals: dict[str, Counter] = {}
        self._last_owner_finalize: dict[str, Any] = {}

    def _lane_for_real_width(self, real_width: int) -> tuple[int, Any]:
        """Select the narrowest installed lane that fits one sealed cohort.

        Phase-1 policy: real width 2-3 uses the native B3 lane when installed;
        4-8 uses B8. The forced-width override (A/B control arm) wins whenever
        the cohort fits its lane. A sealed cohort keeps this width for its
        lifetime — there is no mid-flight demotion.
        """

        width = int(real_width)
        if self._native_cohort:
            return width, self.lane
        if self._forced_width is not None and width <= self._forced_width:
            return self._forced_width, self.lanes[self._forced_width]
        for installed_width in self.lanes:
            if width <= installed_width:
                return installed_width, self.lanes[installed_width]
        widest = max(self.lanes)
        return widest, self.lanes[widest]

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {
                "pending": len(self._pending),
                "active": len(self._active),
                "pump_scheduled": self._pump_scheduled,
                "installed_widths": sorted(self.lanes),
                "forced_width": self._forced_width,
                "last_real_width": self._last_real_width,
                "last_route_id": self._last_route_id,
                "last_error": self._last_error,
                "batch_histogram": {
                    str(width): count
                    for width, count in sorted(self._batch_histogram.items())
                },
                "fixed_width_histogram": {
                    str(width): count
                    for width, count in sorted(self._fixed_width_histogram.items())
                },
                "target_verify_cycles": self._target_verify_cycles,
                "accepted_draft_tokens": self._accepted_drafts,
                "rejected_draft_tokens": self._rejected_drafts,
                "drafted_tokens": self._drafted_tokens,
                "solo_runs": self._solo_runs,
                **({"native_verify_widths": dict(self._native_widths),
                    "native_verify_cut_rounds": dict(self._native_verify_cut_rounds),
                    "native_verify_cut_launches": dict(self._native_verify_cut_launches),
                    "native_verify_cut_refusals": {cut: dict(reasons) for cut, reasons in self._native_verify_cut_refusals.items()},
                    "native_verify_share": (self._native_phase_routes.get("verify", {}).get("native", 0)
                                            / self._target_verify_cycles if self._target_verify_cycles else None),
                    "native_phase_routes": {phase: dict(routes) for phase, routes in self._native_phase_routes.items()},
                    "native_phase_features": {phase: dict(counts) for phase, counts in self._native_phase_features.items()},
                    "native_group_refusals": {phase: dict(counts) for phase, counts in self._native_group_refusals.items()},
                    "admissions_during_decode": self._late_admissions, "native_serial_fallbacks": dict(self._native_declines)} if self._native_cohort else {}),
                "last_owner_finalize": dict(self._last_owner_finalize),
            }

    def submit(self, job: MTPBatchJob) -> Future:
        schedule = False
        with self._condition:
            if self._shutdown:
                job.future.set_exception(RuntimeError("MTP batch service is shut down"))
                return job.future
            if not job.finalize_ownership.accept_owner():
                job.cancel_event.set()
                job.future.set_exception(self._cancelled_exception(job))
                return job.future
            job.finalize_owner_accepted = True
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
            exc = RuntimeError("MTP batch service requires the model-owner scheduler")
            self._fail_pending(exc)
            return
        scheduler.submit_foreground(self._pump, batch_key="mtp_batch.pump")

    def _cancelled_exception(self, job: MTPBatchJob) -> BaseException:
        return job.cancel_error(job)

    def _drain_cancelled_locked(self) -> list[MTPBatchJob]:
        keep: list[MTPBatchJob] = []
        cancelled: list[MTPBatchJob] = []
        for job in self._pending:
            if job.cancel_requested() or job.future.cancelled():
                cancelled.append(job)
            else:
                keep.append(job)
        self._pending = keep
        return cancelled

    def _compatible_pending_locked(self, key: Hashable) -> list[MTPBatchJob]:
        return [
            job
            for job in self._pending
            if job.compatibility_key == key and not job.cancel_requested()
        ][:self.max_width]

    def _seal(self, *, wait: bool) -> list[MTPBatchJob]:
        cancelled: list[MTPBatchJob] = []
        selected: list[MTPBatchJob] = []
        with self._condition:
            if self._shutdown:
                return []
            cancelled.extend(self._drain_cancelled_locked())
            if self._pending:
                key = self._pending[0].compatibility_key
                deadline = time.perf_counter() + (self.batch_wait_s if wait else 0.0)
                selected = self._compatible_pending_locked(key)
                while wait and len(selected) < self.max_width:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._condition.wait(timeout=remaining)
                    cancelled.extend(self._drain_cancelled_locked())
                    if not self._pending:
                        selected = []
                        break
                    selected = self._compatible_pending_locked(key)
                selected_ids = {id(job) for job in selected}
                self._pending = [
                    job for job in self._pending if id(job) not in selected_ids
                ]
                now = time.perf_counter()
                admitted: list[MTPBatchJob] = []
                for job in selected:
                    if job.finalize_ownership.mark_admitted():
                        job.admitted_s = now
                        admitted.append(job)
                    else:
                        cancelled.append(job)
                selected = admitted
                self._active = list(selected)
                self._last_real_width = len(selected)
                if selected:
                    self._batch_histogram[len(selected)] += 1
        if cancelled:
            for job in cancelled:
                # Pending jobs never allocated request-owned MLX state.
                job.finish_finalize_ownership(finalized=False)
                if not job.future.done():
                    job.future.set_exception(self._cancelled_exception(job))
        return selected

    def pump_once(self) -> bool:
        jobs = self._seal(wait=False)
        if not jobs:
            return False
        self._run_sealed(jobs)
        return True

    def _pump(self) -> None:
        try:
            while True:
                jobs = self._seal(wait=True)
                if not jobs:
                    return
                self._run_sealed(jobs)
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

    def _run_sealed(self, jobs: list[MTPBatchJob]) -> None:
        try:
            if self._native_cohort:
                self._run_native(jobs)
            elif len(jobs) == 1:
                self._run_solo(jobs[0])
            else:
                self._run_multiple(jobs)
        except BaseException as exc:
            with self._condition:
                self._last_error = f"{type(exc).__name__}: {exc}"
            for job in jobs:
                if not job.future.done():
                    job.future.set_exception(exc)
        finally:
            with self._condition:
                self._active = []
                self._condition.notify_all()

    def _run_solo(self, job: MTPBatchJob) -> None:
        try:
            if job.cancel_requested():
                raise self._cancelled_exception(job)
            if job.solo_runner is None:
                raise RuntimeError("MTP batch solo request has no solo MTP runner")
            with self._condition:
                self._solo_runs += 1
            result = dict(job.solo_runner(job))
        except BaseException:
            finalized = False
            try:
                self._finalize_on_owner([job])
                finalized = True
            finally:
                job.finish_finalize_ownership(finalized=finalized)
            raise
        result["_mtp_batch_solo"] = True
        if self._serial_b1_exact:
            stats = dict(result.get("stats") or {})
            stats.update(
                {
                    "scheduler_lane": "mtp_batch_b1_exact",
                    "scheduler_policy": "serial_b1_exact",
                    "mtp_batch_numerics": "b1-exact",
                    "mtp_batch_route_id": str(self.lane.route_id),
                    "mtp_batch_real_width": 1,
                    "mtp_batch_fixed_width": 1,
                }
            )
            result["stats"] = stats
        job.finish_finalize_ownership(finalized=True)
        if not job.future.done():
            job.future.set_result(result)

    def _run_b1_exact_serial(self, jobs: list[MTPBatchJob]) -> None:
        """Run a sealed group as unchanged request-local B1 MTP generations."""

        with self._condition:
            self._last_route_id = str(self.lane.route_id)
        for job in jobs:
            try:
                self._run_solo(job)
            except BaseException as exc:
                with self._condition:
                    owner_poisoned = self._shutdown
                if owner_poisoned:
                    raise
                if not job.future.done():
                    job.future.set_exception(exc)

    def _request(self, job, request_id):
        return A3BMTPBatchRequest(
            request_id=request_id,
            prompt_ids=tuple(job.prompt_ids),
            sampler=job.sampler,
            draft_sampler=job.draft_sampler,
            seed=job.seed,
            max_tokens=job.max_tokens,
            stop_token_ids=frozenset(job.stop_token_ids),
            omit_speculative_bonus=job.omit_speculative_bonus,
            on_token=job.emit_token,
            on_tokens=job.emit_tokens,
            on_decode_start=job.mark_decode_started,
            on_terminal=(
                lambda finish_reason, _cycles, job=job: self._close_terminal_job(
                    job,
                    finish_reason=finish_reason,
                )
            ),
            cancelled=job.cancel_requested,
            repetition_stop=bool(
                job.generation_limits.get("uncapped_repetition_stop_enabled")
            ),
            prepare_prompt=job.prepare_prompt,
            capture_final_state=job.capture_final_state,
            vision_splice=job.vision_splice,
            session_restore=job.session_restore,
            session_commit=job.session_commit,
        )

    def _take_native_pending(self, key, places):
        with self._condition:
            cancelled = self._drain_cancelled_locked()
            admit = []
            for job in self._compatible_pending_locked(key)[:places]:
                self._pending.remove(job)
                if not job.finalize_ownership.mark_admitted():
                    cancelled.append(job)
                    continue
                job.admitted_s = time.perf_counter()
                self._active.append(job)
                self._late_admissions += 1
                admit.append(job)
        for job in cancelled:
            job.finish_finalize_ownership(finalized=False)
            if not job.future.done():
                job.future.set_exception(self._cancelled_exception(job))
        return admit

    def _run_native(self, jobs):
        from dataclasses import replace
        from mtplx.batching.mtp_member import member_steps, read_members
        from mtplx.batching.cohort_cache import CohortCacheDeclined
        from mtplx.engine.cohort_qwen35 import run_members
        from mtplx.attention_context import (
            interleave_prefill,
            row_stable_verify_enabled,
            row_stable_verify_required,
        )

        class InterleavedRoundFailure(Exception):
            """Unwind an arriving prefill before disposing of a failed shared decode."""

        programs = {program.phase: program for program in self.lane.native_programs}
        # A public request ID is a client hint and may repeat. The job object owns the live row.
        live = {}
        widths = {}
        reports = {}
        pending = list(jobs)
        serial = []
        started = time.perf_counter()
        cohort_key = jobs[0].compatibility_key

        def finish_report(job):
            measured = widths.pop(job)
            report = reports.pop(job)
            rounds = sum(measured.values())
            report["verify_share"] = report.get("verify", {}).get("native", 0) / rounds if rounds else None
            job.request_observability["native_cohort"] = report
            job.request_observability["native_verify_widths"] = dict(measured)
            return measured

        def count_refusals(destination, refusals):
            for cut, reason in refusals:
                destination.setdefault(cut, Counter())[reason] += 1

        def member_features(job, phase):
            return reports[job].setdefault("features", {}).setdefault(phase, Counter())

        def release_member(job, stream=None):
            live.pop(job, None)
            measured = finish_report(job) if job in widths else {}
            with self._condition:
                self._active.remove(job)
                if stream is not None:
                    self._accepted_drafts += stream.accepted_drafts
                    self._rejected_drafts += stream.rejected_drafts
                    self._drafted_tokens += stream.drafted_tokens
            self._finalize_on_owner([job])
            job.finish_finalize_ownership(finalized=True)
            jobs.remove(job)
            return measured

        def publish_error(job, exc):
            job.request_observability["native_cohort_error_after_tokens"] = len(job.tokens)
            with self._condition:
                self._last_error = f"{type(exc).__name__}: {exc}"
            if not job.future.done():
                job.future.set_exception(exc)

        def fail_member(job, exc):
            if self._shutdown:
                raise exc  # owner cleanup failed; no further request may use it
            release_member(job)
            publish_error(job, exc)

        def fail_round(exc):
            # Only the rows that entered this physical round can have partial
            # GPU writes. Unstarted requests still own their original prompts.
            if self._shutdown:
                raise exc
            for incumbent in tuple(live):
                fail_member(incumbent, exc)

        def advance(job, generator, result=None, *, first=False):
            try:
                step = next(generator) if first else generator.send(result)
                live[job] = generator, step
            except StopIteration as end:
                stream = end.value
                measured = release_member(job, stream)
                try:
                    if stream.finish_reason == "cancelled":
                        self._close_terminal_job(job, finish_reason="cancelled")
                        return
                    peak = max(measured, default=1)
                    self._complete_cohort_job(
                        job, finish_reason=stream.finish_reason, route_id=self.lane.route_id,
                        real_width=peak, fixed_width=peak, target_cycles=stream.cycles,
                        cohort_started_s=job.admitted_s if job.admitted_s is not None else started,
                        row_accepted_drafts=stream.accepted_drafts, row_rejected_drafts=stream.rejected_drafts,
                        drafted_tokens=stream.drafted_tokens,
                        terminal_perf_s=stream.terminal_perf_s, repetition_stop=stream.repetition_stop,
                        final_state=stream.final_state,
                    )
                except Exception as exc:
                    publish_error(job, exc)
            except Exception as exc:
                if isinstance(exc, InterleavedRoundFailure) or (first and isinstance(exc, CohortCacheDeclined)):
                    raise
                fail_member(job, exc)

        def decode_round():
            for phase in (*("draft",) * self.lane.geometry.speculative_depth, "verify", "append"):
                members = list(live.items())
                if not members:
                    return
                if any(step[0] != phase for _, (_, step) in members):
                    raise RuntimeError(f"cohort arrived at different {phase} boundaries")
                program = programs[phase]
                groups = {}
                for job, (_, step) in members:
                    if step[1] is not None:
                        if phase == "verify":
                            key = bool(
                                row_stable_verify_required()
                                or (
                                    job.sampler is not None
                                    and job.sampler.temperature <= 0
                                    and row_stable_verify_enabled()
                                )
                            )
                        else:
                            key = step[1].shape[1]
                        groups.setdefault(key, []).append((job, step))
                outputs = {}
                for group_key, group in groups.items():
                    by_sampler = {}
                    if phase in ("draft", "verify"):
                        for i, (job, step) in enumerate(group):
                            sampler = job.draft_sampler if phase == "draft" else job.sampler
                            by_sampler.setdefault((sampler, step[1].shape[1]), []).append(i)
                    samplers = {key[0] for key in by_sampler}
                    common = next(iter(samplers)) if len(samplers) == 1 else None
                    values = (
                        run_members(program, [step for _, step in group], sampler=common, row_stable=group_key)
                        if phase == "verify"
                        else run_members(program, [step for _, step in group], sampler=common)
                    )
                    with self._condition:
                        routes = self._native_phase_routes.setdefault(phase, Counter())
                        routes[program.last_route] += 1
                        features = self._native_phase_features.setdefault(phase, Counter())
                        if phase == "verify":
                            self._native_verify_cut_rounds.update(program.last_verify_cuts.keys())
                            self._native_verify_cut_launches.update(program.last_verify_cuts)
                            count_refusals(self._native_verify_cut_refusals, program.last_cut_refusals)
                            self._native_widths[len(group)] += 1
                            self._target_verify_cycles += 1
                            self._last_real_width = len(group)
                            self._last_route_id = self.lane.route_id
                        if program.last_grouped:
                            features["grouped_expert_programs"] += 1
                        if program.last_shared_inputs:
                            features["native_shared_input_norm_rounds"] += 1
                        if phase == "verify" and len(group) > 1:
                            features["shared_expert_layers"] += program.last_shared_expert_layers
                            features["independent_expert_layers"] += program.geometry.layers - program.last_shared_expert_layers
                        if program.last_decline:
                            self._native_group_refusals.setdefault(phase, Counter())[program.last_decline] += 1
                    integrated = program.last_support is not None
                    reads = dict(enumerate(program.last_support)) if integrated else {}
                    if by_sampler and not integrated:
                        import mlx.core as mx

                        for (sampler, _width), indices in by_sampler.items():
                            logits = mx.concatenate([values[i][0] for i in indices])
                            support = read_members(logits, sampler)
                            if support is not None:
                                reads.update(zip(indices, support, strict=True))
                    for i, ((job, _), value) in enumerate(zip(group, values, strict=True)):
                        counters = member_features(job, phase)
                        if program.last_shared_inputs:
                            counters["native_shared_input_norm_rounds"] += 1
                        if program.last_decline:
                            reports[job].setdefault("group_refusals", {}).setdefault(phase, Counter())[program.last_decline] += 1
                        if phase in ("draft", "verify"):
                            value = (value, reads.get(i))
                            if phase == "verify":
                                reports[job].setdefault("verify_cut_rounds", Counter()).update(program.last_verify_cuts.keys())
                                reports[job].setdefault("verify_cut_launches", Counter()).update(program.last_verify_cuts)
                                if program.last_cut_refusals:
                                    count_refusals(reports[job].setdefault("verify_cut_refusals", {}), program.last_cut_refusals)
                            counters["shared_support_reads" if i in reads else "member_support_reads"] += 1
                            if integrated:
                                counters["support_reads_in_program"] += 1
                            if phase == "verify" and len(group) > 1:
                                counters["shared_expert_layers"] += program.last_shared_expert_layers
                                counters["independent_expert_layers"] += program.geometry.layers - program.last_shared_expert_layers
                        outputs[job] = (value, program.last_route, program.last_grouped, program.last_indirect, len(group))
                width = len(members)
                for job, (generator, step) in members:
                    counters = reports[job].setdefault(phase, Counter())
                    skipped = "draft_beyond_budget" if phase == "draft" else "rejected_draft_skipped"
                    output, route, grouped, indirect, group_width = outputs.pop(job, (None, skipped, False, 0, width))
                    counters[route] += 1
                    if phase == "verify":
                        widths[job][group_width] += 1
                        if route == "native" and grouped:
                            member_features(job, phase)["native_grouped_rounds"] += 1
                        if indirect:
                            member_features(job, phase)["indirect_expert_dispatches"] += indirect
                    advance(job, generator, output)

        def interleaved_round():
            try:
                decode_round()
            except Exception as exc:
                raise InterleavedRoundFailure() from exc

        def prepare(job):
            if reason := job.request_observability.get("native_cohort_serial_fallback"):
                serial.append(job)
                with self._condition:
                    self._native_declines[reason] += 1
                return
            request = self._request(job, job.request_id)
            widths[job] = Counter()
            reports[job] = {}
            base = request.prepare_prompt or self.lane.prefill_request
            def prefill(ids, **kwargs):
                if live:
                    with interleave_prefill(interleaved_round):
                        return base(ids, prefill_callback=job.emit_prefill, **kwargs)
                return base(ids, prefill_callback=job.emit_prefill, **kwargs)
            generator = member_steps(self.lane, replace(request, prepare_prompt=prefill))
            try:
                advance(job, generator, first=True)
            except CohortCacheDeclined as exc:
                # Only a prefill-time refusal can retry: no token has been emitted.
                # Drain incumbents before executing an unbatchable request on the owner.
                if job.tokens:
                    raise
                reason = str(exc)
                job.request_observability["native_cohort_serial_fallback"] = reason
                if job.vision_splice is not None:
                    job.vision_splice.reset()
                widths.pop(job, None)
                reports.pop(job, None)
                serial.append(job)
                with self._condition:
                    self._native_declines[reason] += 1

        try:
            while pending or live:
                while pending:
                    job = pending.pop(0)
                    try:
                        prepare(job)
                    except InterleavedRoundFailure as failure:
                        fail_round(failure.__cause__)
                        # No token was emitted by this prefill. Start it on fresh
                        # request state after the failed participants have exited.
                        if job.vision_splice is not None:
                            job.vision_splice.reset()
                        job.request_observability["native_cohort_prefill_retried"] = True
                        pending.insert(0, job)
                    except Exception as exc:
                        fail_member(job, exc)
                if live:
                    try:
                        decode_round()
                    except Exception as exc:
                        fail_round(exc)
                if not serial:
                    joined = self._take_native_pending(cohort_key, self.lane.geometry.cohort_slots - len(live))
                    jobs.extend(joined)
                    pending.extend(joined)
            if serial:
                self._run_b1_exact_serial(serial)
                jobs.clear()
        finally:
            if jobs:
                finalized = False
                try:
                    self._finalize_on_owner(jobs)
                    finalized = True
                finally:
                    for job in jobs:
                        job.finish_finalize_ownership(finalized=finalized)

    def _run_cohort(self, jobs: list[MTPBatchJob]) -> None:
        started = time.perf_counter()
        real_width = len(jobs)
        fixed_width, lane = self._lane_for_real_width(real_width)
        successful: list[tuple[MTPBatchJob, str, str, int]] = []
        for job in jobs:
            job.emit_prefill(
                {
                    "phase": "started",
                    "tokens_total": len(job.prompt_ids),
                    "scheduler_lane": "mtp_batch",
                    "request_id": job.request_id,
                }
            )
        requests = [self._request(job, str(row)) for row, job in enumerate(jobs)]
        try:
            result = self.driver(lane, requests)
            streams = list(result.streams)
            with self._condition:
                self._last_route_id = result.route_id
                self._target_verify_cycles += int(result.cycles)
                self._accepted_drafts += int(result.accepted_drafts)
                self._rejected_drafts += int(result.rejected_drafts)
                self._drafted_tokens += sum(stream.drafted_tokens for stream in streams)
                self._fixed_width_histogram.update(
                    {
                        int(width): int(count)
                        for width, count in result.width_histogram.items()
                    }
                )
            for job, stream in zip(jobs, streams, strict=True):
                if job.callback_error is not None:
                    if not job.future.done():
                        job.future.set_exception(job.callback_error)
                    continue
                if stream.finish_reason == "cancelled" or job.cancel_requested():
                    if not job.future.done():
                        job.future.set_exception(self._cancelled_exception(job))
                    continue
                successful.append(
                    (
                        job,
                        stream,
                        result.route_id,
                        result.cycles,
                    )
                )
        finally:
            finalized = False
            try:
                self._finalize_on_owner(jobs)
                finalized = True
            finally:
                for job in jobs:
                    job.finish_finalize_ownership(finalized=finalized)
        for job, stream, route_id, cohort_cycles in successful:
            self._complete_cohort_job(
                job,
                finish_reason=stream.finish_reason,
                route_id=route_id,
                real_width=real_width,
                fixed_width=fixed_width,
                target_cycles=int(stream.cycles) or int(cohort_cycles),
                cohort_started_s=started,
                row_accepted_drafts=int(stream.accepted_drafts),
                row_rejected_drafts=int(stream.rejected_drafts),
                drafted_tokens=stream.drafted_tokens,
                terminal_perf_s=stream.terminal_perf_s,
                repetition_stop=stream.repetition_stop,
            )

    def _finalize_on_owner(self, jobs: list[MTPBatchJob]) -> dict[str, Any]:
        if self.owner_finalize is None:
            return {}
        try:
            receipt = dict(self.owner_finalize(jobs) or {})
        except Exception as exc:
            error = RuntimeError(
                f"MTP batch owner finalize failed: {type(exc).__name__}: {exc}"
            )
            receipt = {"error": str(error)}
            self._poison_owner_finalize(error, receipt)
            raise error from exc

        cleanup = receipt.get("mlx_cache_cleanup")
        if isinstance(cleanup, dict) and cleanup.get("cleared") is False:
            reason = str(cleanup.get("reason") or "cleanup_not_cleared")
            error = RuntimeError(f"MTP batch owner finalize failed: {reason}")
            self._poison_owner_finalize(error, receipt)
            raise error

        with self._condition:
            self._last_owner_finalize = receipt
        return receipt

    def _poison_owner_finalize(
        self,
        error: RuntimeError,
        receipt: dict[str, Any],
    ) -> None:
        with self._condition:
            pending = list(self._pending)
            self._pending.clear()
            self._last_owner_finalize = receipt
            self._last_error = f"{type(error).__name__}: {error}"
            self._shutdown = True
            self._condition.notify_all()
        for job in pending:
            job.finish_finalize_ownership(finalized=False)
            if not job.future.done():
                job.future.set_exception(error)

    def _close_terminal_job(
        self,
        job: MTPBatchJob,
        *,
        finish_reason: str,
    ) -> None:
        if finish_reason == "cancelled" or job.cancel_requested():
            job.close_cancelled()
        # Successful rows are published only after cohort-owner cleanup.  The
        # final result loop uses the driver's authoritative stream metadata.

    def _complete_cohort_job(
        self,
        job: MTPBatchJob,
        *,
        finish_reason: str,
        route_id: str,
        real_width: int,
        target_cycles: int,
        cohort_started_s: float,
        fixed_width: int = 8,
        row_accepted_drafts: int,
        row_rejected_drafts: int,
        drafted_tokens: int,
        terminal_perf_s: float | None = None,
        repetition_stop: Any | None = None,
        final_state: Any = None,
    ) -> None:
        if job.future.done():
            return
        # The driver trimmed its own token list when the repetition guard
        # fired, but job.tokens was fed by on_token BEFORE the trim — apply
        # the same suffix delete here so the response, usage, and token_times
        # all report the trimmed truth. (The repeated tokens already went out
        # on any live stream; wire-vs-usage divergence is the same accepted
        # trade-off as the serial holdback-free fire, generation.py F35 note.
        # A long_cycle stop trims nothing: its trim_start is the row length.)
        if repetition_stop is not None:
            trim_start = max(0, min(len(job.tokens), int(repetition_stop.trim_start)))
            del job.tokens[trim_start:]
            del job.token_times[trim_start:]
        completed_s = time.perf_counter()
        request_elapsed_s = max(0.0, completed_s - job.created_s)
        decode_started_s = job.decode_started_s or cohort_started_s
        # The driver stamps each row's own terminal event; an early finisher's
        # decode window ends there, not at cohort drain. Same perf_counter
        # domain (one process), so the subtraction is valid.
        decode_ended_s = (
            terminal_perf_s
            if terminal_perf_s is not None and terminal_perf_s >= decode_started_s
            else completed_s
        )
        decode_elapsed_s = max(0.0, decode_ended_s - decode_started_s)
        prefill_elapsed_s = max(0.0, decode_started_s - cohort_started_s)
        generation_elapsed_s = max(0.0, completed_s - cohort_started_s)
        completion_tokens = len(job.tokens)
        decode_tok_s = decode_rate(completion_tokens, decode_elapsed_s, initial_tokens=0) or 0.0
        end_to_end_tok_s = (
            completion_tokens / request_elapsed_s if request_elapsed_s > 0 else 0.0
        )
        depth = self.lane.geometry.speculative_depth if self._native_cohort else 1
        policy = "native_ragged_cohort" if self._native_cohort else f"fixed_mtp_batch_width_{int(fixed_width)}"
        stats = {
            "mode": "mtp",
            "generation_mode": "mtp",
            "generated_tokens": completion_tokens,
            "elapsed_s": generation_elapsed_s,
            "decode_elapsed_s": decode_elapsed_s,
            "request_elapsed_s": request_elapsed_s,
            "prompt_eval_time_s": prefill_elapsed_s,
            "prefill_wall_time_s": prefill_elapsed_s,
            "decode_tok_s": decode_tok_s,
            "tok_s": decode_tok_s,
            "end_to_end_tok_s": end_to_end_tok_s,
            "mtp_depth": depth,
            "requested_mtp_depth": depth,
            "speculative_depth": depth,
            "requested_speculative_depth": depth,
            "verify_calls": int(target_cycles),
            "target_verify_cycles": int(target_cycles),
            "scheduler_lane": "mtp_batch",
            "scheduler_mode": "mtp_batch",
            "row_accepted_drafts": row_accepted_drafts,
            "row_rejected_drafts": row_rejected_drafts,
            "accepted_drafts": row_accepted_drafts,
            "rejected_drafts": row_rejected_drafts,
            "drafted_tokens": drafted_tokens,
            "row_terminal_to_cohort_end_s": (
                max(0.0, completed_s - terminal_perf_s)
                if terminal_perf_s is not None
                else None
            ),
            "repetition_stop_triggered": repetition_stop is not None,
            "repetition_stop_reason": (
                str(repetition_stop.reason) if repetition_stop is not None else None
            ),
            "repetition_stop_block_tokens": (
                0 if repetition_stop is None else int(repetition_stop.block_tokens)
            ),
            "repetition_stop_repeats": (
                0 if repetition_stop is None else int(repetition_stop.repeats)
            ),
            "repetition_stop_trimmed_tokens": (
                0 if repetition_stop is None else int(repetition_stop.repeated_tokens)
            ),
            "repetition_stop_raw_tokens": (
                0
                if repetition_stop is None
                else completion_tokens + int(repetition_stop.repeated_tokens)
            ),
            "scheduler_policy": policy,
            "request_id": job.request_id,
            "active_batch_size": real_width,
            "mtp_batch_real_width": real_width,
            "mtp_batch_fixed_width": int(fixed_width),
            "mtp_batch_route_id": route_id,
            "mtp_disabled_reason": None,
            "queue_wait_s": max(0.0, (job.admitted_s or job.created_s) - job.created_s),
            "request_started_s": job.created_s,
            "server_seed": job.seed,
        }
        # Width truth wins over the submit-time observability defaults: the
        # request could not know its sealed width when it was enqueued. The
        # truth goes into the job's observability itself because later
        # envelope stages re-apply request_observability over stats; at width
        # 8 these values equal the defaults, so the shipped payload is
        # unchanged.
        job.request_observability.update(
            {
                "scheduler_policy": policy,
                "mtp_batch_fixed_width": int(fixed_width),
                "mtp_batch_route_id": route_id,
            }
        )
        stats.update(job.request_observability)
        completion_prefill = {
            "phase": "completed",
            "tokens_total": len(job.prompt_ids),
            "tokens_done": len(job.prompt_ids),
            "cached_tokens": 0,
            "new_prefill_tokens": len(job.prompt_ids),
            "elapsed_s": prefill_elapsed_s,
            "prompt_eval_time_s": prefill_elapsed_s,
            "prefill_tok_s": (
                len(job.prompt_ids) / prefill_elapsed_s
                if prefill_elapsed_s > 0.0
                else None
            ),
            "prefill_compute_tok_s": (
                len(job.prompt_ids) / prefill_elapsed_s
                if prefill_elapsed_s > 0.0
                else None
            ),
            "prefill_wall_tok_s": (
                len(job.prompt_ids) / prefill_elapsed_s
                if prefill_elapsed_s > 0.0
                else None
            ),
            "cache_hit": False,
            "scheduler_lane": "mtp_batch",
            "request_id": job.request_id,
        }
        job.future.set_result(
            {
                "request_id": job.request_id,
                "tokens": list(job.tokens),
                "stats": stats,
                "prompt_tokens": len(job.prompt_ids),
                "completion_tokens": completion_tokens,
                "elapsed_s": generation_elapsed_s,
                "request_elapsed_s": request_elapsed_s,
                "tok_s": decode_tok_s,
                "end_to_end_tok_s": end_to_end_tok_s,
                "_final_state": final_state,
                "_token_times": list(job.token_times),
                "_generation_limits": dict(job.generation_limits),
                "_mtp_batch_defer_mlx_finalize": True,
                "_mtp_batch_decode_on_request": True,
                "_mtp_batch_stop_token_ids": sorted(job.stop_token_ids),
                "_mtp_batch_prefill_callback": job.prefill_callback,
                "_mtp_batch_prefill_completion": None if self._native_cohort else completion_prefill,
                "finish_reason": finish_reason,
            }
        )

    def _fail_pending(self, exc: BaseException) -> None:
        with self._condition:
            pending = list(self._pending)
            self._pending.clear()
            self._pump_scheduled = False
            self._last_error = f"{type(exc).__name__}: {exc}"
        for job in pending:
            job.finish_finalize_ownership(finalized=False)
            if not job.future.done():
                job.future.set_exception(exc)

    def shutdown(self, *, timeout_s: float = 30.0) -> None:
        with self._condition:
            self._shutdown = True
            pending = list(self._pending)
            active = list(self._active)
            self._pending.clear()
            for job in [*pending, *active]:
                job.cancel_event.set()
            self._condition.notify_all()
        for job in pending:
            job.finish_finalize_ownership(finalized=False)
            if not job.future.done():
                job.future.set_exception(RuntimeError("MTP batch service is shut down"))
        deadline = time.perf_counter() + max(0.0, float(timeout_s))
        with self._condition:
            while self._active:
                remaining = deadline - time.perf_counter()
                if remaining <= 0.0:
                    raise RuntimeError(
                        "MTP batch owner did not finalize active requests before shutdown"
                    )
                self._condition.wait(timeout=remaining)
