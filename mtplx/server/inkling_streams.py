"""Many requests at once on a backend that generates round by round (Inkling 2 Mini).

Every generation of such a backend is a stream. The request's whole server-side body (``openai._run_generation_steps``:
admission, guards, the session bank's commits, stats) is a Python generator that runs on the model-owner thread, each
in a ``contextvars.Context`` of its own, and yields at the points where the hub decides what runs next:

- ``StreamRound(stream)``: the stream wants one decode round. The hub collects every stream that yielded one and
  advances them together with the backend's one call (``run_round(rt, streams)``), then resumes each body.
- ``StreamFinish(stream)``: the stream is done and its body will finalize next (the final bank commit, stats, the
  request record). Finalizing runs only at the hub's top level, never inside another stream's prompt read.

A lone request is the one-stream case of the same code: its rounds are ``run_round(rt, [stream])``.

Joining while others decode: one prompt read at a time, first come first served. The reader's chunk callback calls
``between_chunks()``, which runs one round of every stream already decoding, so they keep moving between the
reader's chunks; the reader's own chunks stay exactly its solo chunks. How often: while requests are starting (one
read, or several queued back to back: an admission phase), a round runs, at a read's chunk boundary or between two
reads, only when it fits ``read_share`` of the phase's own time, its cost taken from the last rounds of that width
(0.5: the newcomers start at most half again later than with nothing decoding, the decoders get at most a third of
the wall time meanwhile), and always once some decoder has waited ``pause_max_s`` (no decoder stalls longer than
about that plus one chunk or one short read). Cheap rounds (the shared round, a few streams) run at every boundary;
expensive ones (many streams served in turn) every few, and the queue's reads go first between them. First come first
served is also what lets requests that share a long prefix read it once: the second one's admission runs after the
first one's read banked it.

Memory: at most ``cap`` streams are open at once (computed at load from the memory plan by ``stream_cap``; the
receipt says how). A request is admitted before its stream opens; an admission refusal raised while other streams
are live and that would not happen alone (``StreamAdmissionWait``) puts the request back at the head of the queue
until a stream leaves. A request is never refused in the middle of its stream.

The owner thread is handed back between two rounds whenever other owner work is queued (an image encode of another
request, a postcommit), so nothing waits behind the hub for longer than one round.

A backend whose rounds are not shared (Mistral 5 Nano) takes turns here: ``run_round`` gives each stream one round after
the other. Its chats ask ``others_wait`` between two rounds and stay in their own loop while nobody does.

This module imports neither MLX nor the server: the backend's calls are passed in, so it is tested with a fake one.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import threading
import time
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from mtplx.batching.layer_slices import LayerCosts
from mtplx.model_scheduler import PRIORITY_NORMAL

#: The most streams one shared round carries on any Mac (the hub never opens more at once).
STREAM_CEILING = 16
#: The context an extra stream is sized at when the cap is computed: a coding agent's sub-agent holds its system
#: prompt and tools (10K to 15K tokens) and a few turns. The admission prices every real request exactly.
STREAM_FLOOR_TOKENS = 16_384
#: While a prompt is read beside decoding streams, their rounds may take at most this share of the reader's own time
#: (0.5: the reader at most 1.5x as slow as alone; the decoders at most a third of the wall time during the read).
READ_SHARE = 0.5
#: The longest the decoding streams wait for a round while a prompt is read, whatever the share says.
PAUSE_MAX_S = 1.0
#: A backend that can pause between the layers of a prompt chunk does so this often while others decode.
READ_STRETCH_S = 0.2


@dataclass(frozen=True)
class StreamRound:
    """What a body yields when its stream wants one decode round."""

    stream: Any


@dataclass(frozen=True)
class StreamFinish:
    """What a body yields once its stream is done, before it finalizes."""

    stream: Any


class StreamAdmissionWait(Exception):
    """An admission refusal that only company causes: the request waits for a stream to leave."""

    def __init__(self, receipt: dict[str, Any] | None = None) -> None:
        super().__init__("waiting for a live stream to leave")
        self.receipt = dict(receipt or {})


_current_job: contextvars.ContextVar["StreamJob | None"] = contextvars.ContextVar(
    "mtplx_inkling_stream_job", default=None
)


def current_job() -> "StreamJob | None":
    """The stream job whose body is running now (None outside the hub)."""

    return _current_job.get()


@dataclass
class StreamJob:
    """One request in the hub: its body, its future, its own context and its counters."""

    request_id: str
    body_factory: Callable[[], Iterator[Any]]
    cancel_event: threading.Event | None = None
    cancel_error: Callable[[], BaseException] | None = None
    future: Future = field(default_factory=Future)
    created_s: float = field(default_factory=time.perf_counter)
    started_s: float | None = None
    opened_s: float | None = None
    #: When this stream last moved (its first token, then the end of each round it took): what its wait is measured from.
    moved_s: float | None = None
    finished_s: float | None = None
    gen: Iterator[Any] | None = None
    context: contextvars.Context | None = None
    pending: Any = None
    opened: bool = False
    waits: int = 0
    wait_receipt: dict[str, Any] | None = None
    blocked_at_leaves: int | None = None
    reserve: Callable[[], int] | None = None
    rounds: int = 0
    shared_rounds: int = 0
    streams_sum: int = 0
    streams_max: int = 0
    round_s: float = 0.0
    nested_rounds: int = 0
    queue_position: int = 0
    routes: Counter = field(default_factory=Counter)

    def cancelled(self) -> bool:
        return bool(self.cancel_event is not None and self.cancel_event.is_set())

    def receipt(self) -> dict[str, Any]:
        """What this request's record says about the streams it shared rounds with."""

        now = time.perf_counter()
        return {
            "rounds": self.rounds,
            "shared_rounds": self.shared_rounds,
            "mean_streams_per_round": round(self.streams_sum / self.rounds, 3) if self.rounds else None,
            "max_streams_per_round": self.streams_max,
            "rounds_during_other_reads": self.nested_rounds,
            # The engine's own name for each round this stream took (``solo``, ``sequential``, ``shared``): a gate
            # that must see the shared verify asks for ``routes.shared``, one that must see company asks for
            # ``shared_rounds`` (rounds this stream advanced in with at least one other stream, whatever the route).
            "routes": dict(self.routes),
            "round_s": round(self.round_s, 6),
            "round_ms_mean": round(1e3 * self.round_s / self.rounds, 3) if self.rounds else None,
            "queue_wait_s": round((self.started_s or now) - self.created_s, 6),
            "queue_position_at_arrival": self.queue_position,
            "admission_waits": self.waits,
            **({"admission_wait": self.wait_receipt} if self.wait_receipt else {}),
        }


def _owner_ok(scheduler: Any) -> bool:
    is_owner = getattr(scheduler, "is_owner_thread", None)
    return bool(callable(is_owner) and is_owner())


class StreamHub:
    """Drive every stream of one backend on the model-owner thread.

    ``run_round(streams)`` advances each listed stream by one round (the backend's call, bound to its runtime).
    ``is_done(stream)`` says whether a stream stopped. ``lock`` is the server's model lock: held while the hub runs,
    released whenever it hands the owner thread back.
    """

    def __init__(
        self,
        *,
        scheduler: Any,
        run_round: Callable[[list[Any]], Any],
        cap: int,
        cap_receipt: dict[str, Any] | None = None,
        lock: Any | None = None,
        batch_key: str = "inkling.streams",
        clock: Callable[[], float] = time.perf_counter,
        module_slots: tuple[Callable[[], Any], Callable[[Any], None]] | None = None,
        read_share: float | None = READ_SHARE,
        pause_max_s: float = PAUSE_MAX_S,
    ) -> None:
        self.scheduler = scheduler
        # None: a round at every boundary of a read (tests that count boundaries).
        self.read_share = None if read_share is None else max(0.0, float(read_share))
        self.pause_max_s = max(0.0, float(pause_max_s))
        # Process-global slots a body sets for itself (the server's live-decode and route-tape sinks): read before
        # every resume and put back after it, so one body's setting or clearing never reaches another's resume.
        self.module_slots = module_slots
        self.run_round = run_round
        self.cap = max(1, int(cap))
        self.cap_receipt = dict(cap_receipt or {})
        self.lock = lock
        self.batch_key = batch_key
        #: The name /health and the request log give this route.
        self.lane = batch_key.replace(".", "_")
        #: What a layer of a prompt costs here, learned as prompts are read (mtplx.batching.layer_slices).
        self.layer_costs = LayerCosts(s_per_token=2.5e-5)
        self.clock = clock
        self._condition = threading.Condition()
        self._inbox: deque[StreamJob] = deque()
        self._waiting: deque[StreamJob] = deque()
        self._running: list[StreamJob] = []
        self._pump_scheduled = False
        self._shutdown = False
        self._reader: StreamJob | None = None
        self._nested = False
        # The admission phase under way (bodies reading or finishing while others decode, back to back while the queue
        # can open more): when it started and the time its rounds took. A round's cost is predicted per width.
        self._phase_started: float | None = None
        self._phase_rounds_s = 0.0
        self._round_ema_s: dict[int, float] = {}
        self._last_round_end: float | None = None
        self._boundaries = 0
        self._boundaries_skipped = 0
        self._rounds_deferred = 0
        self._max_wait_during_reads_s = 0.0
        self._decoders_waiting_on_read = False
        self._leaves = 0
        self._scan_limit = 32
        self._hol_bypasses = 0
        # Counters for /health.
        self._submitted = 0
        self._finished = 0
        self._failed = 0
        self._cancelled_waiting = 0
        self._admission_waits = 0
        self._handbacks = 0
        self._pumps = 0
        self._streams_histogram: Counter[int] = Counter()
        self._round_s_by_streams: dict[int, float] = {}
        self._nested_calls = 0
        self._nested_round_s = 0.0
        self._max_nested_round_s = 0.0
        self._last_round: dict[str, Any] | None = None
        self._routes: Counter[str] = Counter()
        self._rows_total = 0
        self._last_error: str | None = None
        self._peak_open = 0

    # ------------------------------------------------------------------ request threads

    def submit(
        self,
        body_factory: Callable[[], Iterator[Any]],
        *,
        request_id: str,
        cancel_event: threading.Event | None = None,
        cancel_error: Callable[[], BaseException] | None = None,
    ) -> Future:
        """Queue one request's body; the future resolves with what the body returns (or raises)."""

        job = StreamJob(
            request_id=str(request_id or ""),
            body_factory=body_factory,
            cancel_event=cancel_event,
            cancel_error=cancel_error,
        )
        future = job.future  # a job that failed no longer has it
        schedule = False
        with self._condition:
            if self._shutdown:
                job.future.set_exception(RuntimeError("the stream hub is shut down"))
                return job.future
            job.queue_position = len(self._running) + len(self._waiting) + len(self._inbox)
            self._inbox.append(job)
            self._submitted += 1
            if not self._pump_scheduled:
                self._pump_scheduled = True
                schedule = True
            self._condition.notify_all()
        if schedule:
            self._schedule_pump()
        return future

    def run_inline(self, body: Iterator[Any]) -> Any:
        """Drive one body to its end right here (a caller already on the owner thread): the one-stream case."""

        item = None
        try:
            item = next(body)
            while True:
                if isinstance(item, StreamRound):
                    self.run_round([item.stream])
                item = body.send(None)
        except StopIteration as stop:
            return stop.value

    def shutdown(self) -> None:
        with self._condition:
            self._shutdown = True
            jobs = list(self._inbox) + list(self._waiting)
            self._inbox.clear()
            self._waiting.clear()
        for job in jobs:
            if not job.future.done():
                job.future.set_exception(RuntimeError("the stream hub is shut down"))

    def snapshot(self) -> dict[str, Any]:
        """The /health block: cap and how it was computed, what is open, what shared each round."""

        with self._condition:
            running = list(self._running)
            waiting = len(self._waiting) + len(self._inbox)
            waiting_ids = [job.request_id for job in list(self._waiting) + list(self._inbox)][:32]
            histogram = dict(self._streams_histogram)
            round_s = dict(self._round_s_by_streams)
            routes = dict(self._routes)
            last_round = dict(self._last_round) if self._last_round else None
        return {
            "cap": self.cap,
            "cap_receipt": dict(self.cap_receipt),
            "open": len(running),
            "waiting": waiting,
            # Each open stream: whose, what it is doing, its rounds so far (who shares the hub right now).
            "streams": [
                {
                    "request_id": job.request_id,
                    "state": ("reading" if job is self._reader
                              else "decoding" if isinstance(job.pending, StreamRound)
                              else "finishing" if isinstance(job.pending, StreamFinish) else "running"),
                    "rounds": job.rounds,
                    "shared_rounds": job.shared_rounds,
                    "admission_waits": job.waits,
                }
                for job in running[:32]
            ],
            "waiting_request_ids": waiting_ids,
            "peak_open": self._peak_open,
            "reading": self._reader.request_id if self._reader is not None else None,
            "submitted": self._submitted,
            "finished": self._finished,
            "failed": self._failed,
            "cancelled_waiting": self._cancelled_waiting,
            "admission_waits": self._admission_waits,
            "hol_bypasses": self._hol_bypasses,
            "handbacks": self._handbacks,
            "pumps": self._pumps,
            "streams_per_round": {str(k): v for k, v in sorted(histogram.items())},
            "round_ms_by_streams": {
                str(k): round(1e3 * round_s.get(k, 0.0) / histogram[k], 3) for k in sorted(histogram) if histogram[k]
            },
            "round_routes": routes,
            "rows_total": self._rows_total,
            "rounds_during_reads": self._nested_calls,
            "round_ms_during_reads_max": round(1e3 * self._max_nested_round_s, 3),
            "read_boundaries": self._boundaries,
            "read_boundaries_without_round": self._boundaries_skipped,
            # Rounds put off between two reads so that the next waiting request's read went first (within the share).
            "rounds_deferred_for_reads": self._rounds_deferred,
            # The longest the decoding streams waited for a round while another body ran (a prompt read, a finish).
            "decoder_wait_ms_max": round(1e3 * self._max_wait_during_reads_s, 3),
            "read_share": self.read_share,
            "pause_max_s": self.pause_max_s,
            "last_round": last_round,
            "last_error": self._last_error,
            "reserved_growth_bytes": self.reserved_growth_bytes(),
        }

    def open_count(self) -> int:
        with self._condition:
            return len(self._running)

    def reserved_growth_bytes(self, exclude: StreamJob | None = None) -> int:
        """What the live streams may still grow by (their reserves), for a newcomer's admission."""

        with self._condition:
            running = list(self._running)
        total = 0
        for job in running:
            if job is exclude or job.reserve is None:
                continue
            try:
                total += max(0, int(job.reserve()))
            except Exception:  # noqa: BLE001 - a reserve that cannot answer reserves nothing extra
                continue
        return total

    def has_company(self, job: StreamJob | None) -> bool:
        with self._condition:
            return any(other is not job for other in self._running)

    def others_wait(self, job: StreamJob | None) -> bool:
        """Whether anybody else wants the owner thread now: an open stream, a request that can open, other work."""

        return self.has_company(job) or self._can_open_more() or self._other_owner_work_queued()

    def read_stretch_s(self) -> float:
        """How long a prompt may be read before its forward pauses for the decoding streams; 0 with none."""

        writing = any(job is not self._reader and isinstance(job.pending, StreamRound) for job in self._running)
        return READ_STRETCH_S if writing else 0.0

    # ------------------------------------------------------------------ the owner thread

    def _schedule_pump(self) -> None:
        submit = getattr(self.scheduler, "submit_foreground", None)
        if not callable(submit):
            exc = RuntimeError("the stream hub needs the model-owner scheduler")
            self._fail_queued(exc)
            return
        submit(self._pump, batch_key=self.batch_key)

    def _fail_queued(self, exc: BaseException) -> None:
        with self._condition:
            jobs = list(self._inbox) + list(self._waiting)
            self._inbox.clear()
            self._waiting.clear()
            self._pump_scheduled = False
        for job in jobs:
            if not job.future.done():
                job.future.set_exception(exc)

    def _pump(self) -> None:
        """One owner-thread item: run streams until nothing is left or other owner work is queued."""

        self._pumps += 1
        locked = False
        handback = False
        guard = getattr(self.scheduler, "preemption_guard", None)
        unguard = contextlib.ExitStack()
        try:
            if self.lock is not None:
                self.lock.acquire()
                locked = True
                if callable(guard):
                    unguard.enter_context(guard(self._let_urgent_work_in))
            while True:
                self._take_inbox()
                self._drop_cancelled_waiting()
                started = self._start_next()
                ready = [job for job in self._running if isinstance(job.pending, StreamRound)]
                more = started and self._can_open_more()
                if ready and more and not self._round_fits(ready, self.clock()):
                    # Another request waits to start: its read goes first, and the decoders get their round when
                    # it fits the share of this admission phase, or once one of them has waited the pause bound.
                    self._rounds_deferred += 1
                    ready = []
                if not more:
                    # Nobody else can start now: the admission phase (if any) ends with this round.
                    self._phase_started, self._phase_rounds_s = None, 0.0
                if ready:
                    self._round(ready, nested=False)
                self._finish_ready()
                if not self._running and not self._has_queued():
                    break
                if not started and not ready and not self._finishable():
                    # Every open stream is suspended at a round or a finish after one turn of this loop, so this
                    # cannot happen; if it does, stop instead of spinning, and say so.
                    self._last_error = "stream hub: no open stream could move"
                    self._fail_everything(RuntimeError(self._last_error))
                    break
                if self._other_owner_work_queued():
                    handback = True
                    self._handbacks += 1
                    break
        except BaseException as exc:  # noqa: BLE001 - the hub itself failed: every request in it hears why
            self._last_error = f"{type(exc).__name__}: {exc}"
            self._fail_everything(exc)
            raise
        finally:
            unguard.close()
            if locked:
                self.lock.release()
            schedule = False
            with self._condition:
                if self._shutdown:
                    self._pump_scheduled = False
                elif handback or self._running or self._inbox or (self._waiting and not self._blocked_locked()):
                    schedule = True
                else:
                    self._pump_scheduled = False
            if schedule:
                self._schedule_pump()

    def _let_urgent_work_in(self) -> Callable[[], None]:
        """A prompt read runs a request of higher priority between two chunks: it takes the lock and the slots."""

        saved = self.module_slots[0]() if self.module_slots is not None else None
        self.lock.release()

        def resume() -> None:
            self.lock.acquire()
            if self.module_slots is not None:
                self.module_slots[1](saved)

        return resume

    def _other_owner_work_queued(self) -> bool:
        """Work that runs once the pump hands the owner thread back. Low priority does not: the pump goes first again."""

        pending = getattr(self.scheduler, "foreground_pending", None)
        try:
            return bool(callable(pending) and int(pending(PRIORITY_NORMAL)) > 0)
        except Exception:  # noqa: BLE001
            return False

    def _has_queued(self) -> bool:
        with self._condition:
            return bool(self._inbox or self._waiting)

    def _take_inbox(self) -> None:
        with self._condition:
            while self._inbox:
                self._waiting.append(self._inbox.popleft())

    def _drop_cancelled_waiting(self) -> None:
        with self._condition:
            keep: deque[StreamJob] = deque()
            dropped: list[StreamJob] = []
            for job in self._waiting:
                (dropped if job.cancelled() else keep).append(job)
            self._waiting = keep
            self._cancelled_waiting += len(dropped)
        for job in dropped:
            if not job.future.done():
                job.future.set_exception(
                    job.cancel_error() if job.cancel_error is not None else RuntimeError("request cancelled")
                )

    def _job_blocked_locked(self, job: StreamJob) -> bool:
        return (
            job.blocked_at_leaves is not None
            and job.blocked_at_leaves == self._leaves
            and bool(self._running)
        )

    def _blocked_locked(self) -> bool:
        if self._inbox:
            return False
        if not self._waiting or not self._running:
            return False
        limit = min(len(self._waiting), self._scan_limit)
        for idx in range(limit):
            if not self._job_blocked_locked(self._waiting[idx]):
                return False
        return True

    def _blocked(self) -> bool:
        with self._condition:
            return self._blocked_locked()

    def _finishable(self) -> bool:
        return any(isinstance(job.pending, StreamFinish) for job in self._running)

    def _can_open_more(self) -> bool:
        with self._condition:
            return bool(self._waiting or self._inbox) and len(self._running) < self.cap and not self._blocked_locked()

    def _round_estimate_s(self, width: int) -> float:
        """What a round of ``width`` streams is expected to cost: the recent rounds of that width (or of the widest
        narrower one, which a wider round costs at least), 0 before any round."""

        with self._condition:
            if width in self._round_ema_s:
                return self._round_ema_s[width]
            narrower = [w for w in self._round_ema_s if w < width]
            return self._round_ema_s[max(narrower)] if narrower else 0.0

    def _round_fits(self, ready: list[StreamJob], now: float) -> bool:
        """Whether the decoding streams take a round now, during an admission phase: when the round, at its expected
        cost, keeps the phase's rounds within ``read_share`` of the phase's own time, or when one of them has waited
        ``pause_max_s``. Outside a phase (or with no share) every round runs."""

        if self.read_share is None or self._phase_started is None:
            return True
        moved = [job.moved_s for job in ready if job.moved_s is not None]
        if moved and now - min(moved) >= self.pause_max_s:
            return True
        own = max(0.0, (now - self._phase_started) - self._phase_rounds_s)
        return self._phase_rounds_s + self._round_estimate_s(len(ready)) <= self.read_share * own

    def _start_next(self) -> bool:
        """Open the first eligible queued job if a slot is free (non-HOL bounded scan).

        A large job held on ``StreamAdmissionWait`` at the current ``_leaves``
        epoch does NOT block smaller admissible jobs behind it; the held job
        stays near the head and retries as soon as any running stream leaves.
        """

        with self._condition:
            if not self._waiting or len(self._running) >= self.cap:
                return False
            limit = min(len(self._waiting), self._scan_limit)
            picked_idx: int | None = None
            for idx in range(limit):
                if not self._job_blocked_locked(self._waiting[idx]):
                    picked_idx = idx
                    break
            if picked_idx is None:
                return False
            job = self._waiting[picked_idx]
            del self._waiting[picked_idx]
            if picked_idx > 0:
                self._hol_bypasses += 1
            job.blocked_at_leaves = None
            self._running.append(job)
            self._peak_open = max(self._peak_open, len(self._running))
        if job.started_s is None:
            job.started_s = self.clock()
        try:
            job.gen = job.body_factory()
        except Exception as exc:  # noqa: BLE001 - a body that cannot be built fails its request alone
            self._leave(job, failed=True)
            if not job.future.done():
                job.future.set_exception(exc)
            return True
        job.context = contextvars.copy_context()
        job.context.run(_current_job.set, job)
        self._resume(job, None, reading=True)
        return True

    def _resume(self, job: StreamJob, value: Any, *, reading: bool) -> None:
        """Run ``job``'s body to its next yield (or its end) in its own context. ``reading``: this resume may read a
        prompt (a newcomer's first resume, a finalizing body that retries), so ``between_chunks`` skips this job."""

        previous_reader = self._reader
        if reading:
            self._reader = job
            if any(other is not job and isinstance(other.pending, StreamRound) for other in self._running):
                # Decoders wait while this body runs (a prompt read, a finish): the gap to their next round is a pause,
                # and this body's time is an admission phase's own time (it lasts while the queue can open more).
                self._decoders_waiting_on_read = True
                if self._phase_started is None:
                    self._phase_started, self._phase_rounds_s = self.clock(), 0.0
        saved = self.module_slots[0]() if self.module_slots is not None else None
        try:
            item = job.context.run(job.gen.send, value)
        except StopIteration as stop:
            self._leave(job)
            if not job.future.done():
                job.future.set_result(stop.value)
            return
        except StreamAdmissionWait as wait:
            self._requeue(job, wait)
            return
        except BaseException as exc:  # noqa: BLE001 - one request's failure is that request's only
            self._leave(job, failed=True)
            # The error's traceback holds this frame, and the frame holds the job. A job that still led to the error
            # would keep the body's frames, and the caches in them, until Python's collector runs.
            future, job.future = job.future, Future()
            if not future.done():
                future.set_exception(exc)
            future = None
            if not isinstance(exc, Exception):
                raise
            return
        finally:
            if self.module_slots is not None:
                self.module_slots[1](saved)
            if reading:
                self._reader = previous_reader
        if isinstance(item, StreamRound):
            if not job.opened:
                job.opened = True
                job.opened_s = job.moved_s = self.clock()
            job.pending = item
        elif isinstance(item, StreamFinish):
            job.pending = item
        else:
            self._leave(job, failed=True)
            exc = TypeError(f"a stream body yielded {type(item).__name__}")
            try:
                job.gen.close()
            finally:
                if not job.future.done():
                    job.future.set_exception(exc)

    def _requeue(self, job: StreamJob, wait: StreamAdmissionWait) -> None:
        with self._condition:
            if job in self._running:
                self._running.remove(job)
            job.gen = None
            job.context = None
            job.pending = None
            job.opened = False
            job.waits += 1
            job.wait_receipt = dict(wait.receipt) or None
            self._admission_waits += 1
            # Mark ONLY this job held at the current leaves epoch so smaller
            # admissible jobs behind it can still open (eliminating HOL block).
            job.blocked_at_leaves = self._leaves if self._running else None
            self._waiting.appendleft(job)

    def _leave(self, job: StreamJob, *, failed: bool = False) -> None:
        job.finished_s = self.clock()
        job.pending = None
        with self._condition:
            if job in self._running:
                self._running.remove(job)
            self._leaves += 1
            if failed:
                self._failed += 1
            else:
                self._finished += 1
        job.gen = None
        job.context = None
        # The reserve closes over the stream, and a stream may point back at its job (a Nano chat does): a cycle that
        # keeps the answer's memory until Python's collector runs, which does not see how large MLX's arrays are.
        job.reserve = None

    def _round(self, jobs: list[StreamJob], *, nested: bool) -> None:
        streams = [job.pending.stream for job in jobs]
        for job in jobs:
            job.pending = None
        started = self.clock()
        if self._decoders_waiting_on_read and self._last_round_end is not None:
            self._max_wait_during_reads_s = max(self._max_wait_during_reads_s, started - self._last_round_end)
        if not nested:
            self._decoders_waiting_on_read = False
        try:
            record = self.run_round(streams)
        except BaseException as exc:  # noqa: BLE001 - a call that raised cannot say whose round failed
            for job in jobs:
                self._leave(job, failed=True)
                try:
                    job.gen.close()  # type: ignore[union-attr]
                except BaseException:  # noqa: BLE001
                    pass
                if not job.future.done():
                    job.future.set_exception(exc)
            self._last_error = f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, Exception):
                raise
            return
        ended = self.clock()
        # A stream that was alone until now ran many rounds in this one call: it says what the last one took.
        seconds = getattr(record, "seconds", None) or ended - started
        self._last_round_end = ended
        width = len(streams)
        if self._phase_started is not None:
            self._phase_rounds_s += seconds
        rows = getattr(record, "rows", None)
        route = getattr(record, "route", None)
        with self._condition:
            self._streams_histogram[width] += 1
            self._round_s_by_streams[width] = self._round_s_by_streams.get(width, 0.0) + seconds
            if route:
                self._routes[str(route)] += 1
            if rows is not None:
                self._rows_total += int(rows)
            self._last_round = {"streams": width, "ms": round(1e3 * seconds, 3), "during_read": nested,
                                **({"rows": int(rows)} if rows is not None else {}),
                                **({"route": str(route)} if route else {})}
            previous = self._round_ema_s.get(width)
            self._round_ema_s[width] = seconds if previous is None else 0.5 * previous + 0.5 * seconds
            if nested:
                self._nested_calls += 1
                self._nested_round_s += seconds
                self._max_nested_round_s = max(self._max_nested_round_s, seconds)
        record = getattr(self.scheduler, "record_batch_step", None)
        if callable(record):
            try:
                record(size=width, batch_key=self.batch_key)
            except Exception:  # noqa: BLE001
                pass
        for job in jobs:
            job.moved_s = ended
            job.rounds += 1
            job.streams_sum += width
            job.streams_max = max(job.streams_max, width)
            job.shared_rounds += int(width > 1)
            job.round_s += seconds
            job.nested_rounds += int(nested)
            if route:
                job.routes[str(route)] += 1
        for job in jobs:
            self._resume(job, None, reading=False)

    def _finish_ready(self) -> None:
        for job in [job for job in self._running if isinstance(job.pending, StreamFinish)]:
            job.pending = None
            self._resume(job, None, reading=True)

    def between_chunks(self) -> None:
        """From a reading stream's chunk callback: one round of every stream that is decoding.

        Never raises into the reader (a failure belongs to the streams that failed); never runs finalization or
        another prompt read (those wait for the hub's top level)."""

        if self._nested or not _owner_ok(self.scheduler):
            return
        reader = self._reader
        ready = [job for job in self._running if job is not reader and isinstance(job.pending, StreamRound)]
        if not ready:
            return
        self._boundaries += 1
        if not self._round_fits(ready, self.clock()):
            # The decoders have had their share of this phase and none has waited long: the reader goes on.
            self._boundaries_skipped += 1
            return
        self._nested = True
        try:
            self._round(ready, nested=True)
        except BaseException as exc:  # noqa: BLE001 - recorded; the reader must not be torn down by it
            self._last_error = f"{type(exc).__name__}: {exc}"
        finally:
            self._nested = False

    def _fail_everything(self, exc: BaseException) -> None:
        with self._condition:
            jobs = list(self._running) + list(self._waiting) + list(self._inbox)
            self._running.clear()
            self._waiting.clear()
            self._inbox.clear()
        for job in jobs:
            try:
                if job.gen is not None:
                    job.gen.close()
            except BaseException:  # noqa: BLE001
                pass
            if not job.future.done():
                job.future.set_exception(exc)


# ---------------------------------------------------------------------- the cap at load

def stream_cap(
    *,
    usable_bytes: int,
    weights_bytes: int,
    reserved_bytes: int,
    stream_fixed_bytes: int,
    bytes_per_token: int,
    explicit_cap: int | None = None,
    floor_tokens: int = STREAM_FLOOR_TOKENS,
    ceiling: int = STREAM_CEILING,
) -> tuple[int, dict[str, Any]]:
    """How many streams this Mac holds at once, and the arithmetic, for the startup line and /health.

    The engine's budget less the weights and what the plan keeps for itself (the runtime's transients and the bank
    floor), divided by what one more stream needs at least: its fixed part (rings, bank rounding, checkpoints) and
    ``floor_tokens`` of context. Clamped to 1..``ceiling``; ``explicit_cap`` (``--max-active-requests``) lowers it.
    Every real request is still admitted on its own prompt and answer, with the live streams' reserves.
    """

    room = int(usable_bytes) - int(weights_bytes) - int(reserved_bytes)
    per_stream = max(1, int(stream_fixed_bytes) + int(floor_tokens) * max(0, int(bytes_per_token)))
    fits = max(0, room // per_stream)
    cap = max(1, min(int(ceiling), int(fits)))
    reason = "memory"
    if fits < 1:
        reason = ("memory: less than one more stream's floor beside the weights, so one request at a time "
                  "(a Mac with more memory, or a smaller pack, holds more)")
    elif fits == 1:
        # What would turn sharing on here: room for a second stream's floor beside the first.
        need_gib = max(0, 2 * per_stream - room) / float(1024**3)
        reason = (f"memory: a second stream needs {need_gib:.1f} GiB more beside the weights "
                  "(a Mac with more memory, or a smaller pack)")
    elif fits > ceiling:
        reason = f"ceiling: the shared round carries at most {ceiling} streams"
    if explicit_cap is not None and int(explicit_cap) > 0 and int(explicit_cap) < cap:
        cap = int(explicit_cap)
        reason = "--max-active-requests"
    receipt = {
        "cap": cap,
        "reason": reason,
        "usable_bytes": int(usable_bytes),
        "weights_bytes": int(weights_bytes),
        "reserved_bytes": int(reserved_bytes),
        "room_bytes": int(room),
        "stream_fixed_bytes": int(stream_fixed_bytes),
        "bytes_per_token": int(bytes_per_token),
        "floor_tokens": int(floor_tokens),
        "per_stream_floor_bytes": int(per_stream),
        "streams_that_fit": int(fits),
        "ceiling": int(ceiling),
        "explicit_cap": int(explicit_cap) if explicit_cap else None,
    }
    return cap, receipt


def stream_route_disabled_reason() -> str | None:
    """Why the stream route is off for this process, or None.

    Merged from the stream-engine branch and kept OFF by default until the
    unified V3 scheduler beats its 4-stream worst TTFT baseline (2.9s). Set
    ``MTPLX_INKLING_STREAMS=1`` to opt in explicitly.
    """

    raw = os.environ.get("MTPLX_INKLING_STREAMS")
    if raw is None or not raw.strip():
        return "disabled by default pending V3 scheduler TTFT gate (set MTPLX_INKLING_STREAMS=1 to opt in)"
    lowered = raw.strip().lower()
    if lowered in {"1", "on", "true", "yes"}:
        return None
    return "MTPLX_INKLING_STREAMS=0"


__all__ = [
    "PAUSE_MAX_S",
    "READ_SHARE",
    "STREAM_CEILING",
    "STREAM_FLOOR_TOKENS",
    "StreamAdmissionWait",
    "StreamFinish",
    "StreamHub",
    "StreamJob",
    "StreamRound",
    "current_job",
    "stream_cap",
    "stream_route_disabled_reason",
]
