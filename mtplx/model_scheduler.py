"""Single-owner model work scheduler for MTPLX serving.

The scheduler deliberately runs model work on one thread because MLX stream
state and live cache references are thread-affine on Apple Silicon. It still
keeps request admission explicit: foreground generation has priority over idle
maintenance work such as SessionBank postcommit snapshots.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
from collections import Counter, deque

from . import progress_heartbeat, thread_class
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Condition, Event, Thread, get_ident, local
import time
from typing import Any, Callable, Iterator


LOGGER = logging.getLogger(__name__)
PRIORITY_LOW = -1
PRIORITY_NORMAL = 0
PRIORITY_HIGH = 1
REQUEST_PRIORITY_HEADER = "x-mtplx-priority"
PRIORITY_WARNING_HEADER = "X-MTPLX-Priority-Warning"
_HIGH_PRIORITY_TOKENS = frozenset({"high", "urgent", "interactive", "1"})
_LOW_PRIORITY_TOKENS = frozenset({"low", "background", "batch", "-1"})
_NORMAL_PRIORITY_TOKENS = frozenset({"normal", "default", "standard", "0"})
_NO_PENDING_PRIORITY = -(1 << 30)
_MIN_INTERNAL_PRIORITY = -(1 << 29)
_MAX_INTERNAL_PRIORITY = 1 << 29
_OWNER_SCHEDULER = local()


def _ascii_priority_warning(message: str) -> str:
    """Ensure warning strings are strictly printable ASCII for HTTP headers."""
    safe = message.replace("\r", "\\r").replace("\n", "\\n")
    return safe.encode("ascii", "backslashreplace").decode("ascii")


def _bounded_priority_int_preview(
    rank: int, *, raw: str | None = None, max_len: int = 64
) -> str:
    """Bound numeric previews in priority warning headers (matches string cap)."""
    if raw is not None and len(raw) > max_len:
        return raw[: max_len - 3] + "..."
    try:
        text = str(rank)
    except ValueError:
        sign = "-" if rank < 0 else ""
        return f"{sign}<{rank.bit_length()}-bit int>"
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def _resolve_priority(
    value: Any, *, source: str, bounded: bool = True
) -> tuple[int, str | None]:
    if value is None:
        return PRIORITY_NORMAL, None
    if isinstance(value, bool):
        warning = _ascii_priority_warning(
            f"unrecognized {source} value {ascii(value)}; "
            "expected high, normal, or low (defaulting to normal)"
        )
        LOGGER.warning(warning)
        return PRIORITY_NORMAL, warning
    if isinstance(value, int):
        rank = int(value)
        if bounded:
            if PRIORITY_LOW <= rank <= PRIORITY_HIGH:
                return rank, None
            preview = _bounded_priority_int_preview(rank)
            warning = _ascii_priority_warning(
                f"out-of-range {source} value {preview}; "
                "expected high (1), normal (0), or low (-1) (defaulting to normal)"
            )
            LOGGER.warning(warning)
            return PRIORITY_NORMAL, warning
        return max(_MIN_INTERNAL_PRIORITY, min(_MAX_INTERNAL_PRIORITY, rank)), None
    raw_str = str(value).strip()
    text = raw_str.lower()
    if not text:
        return PRIORITY_NORMAL, None
    if text in _HIGH_PRIORITY_TOKENS:
        return PRIORITY_HIGH, None
    if text in _LOW_PRIORITY_TOKENS:
        return PRIORITY_LOW, None
    if text in _NORMAL_PRIORITY_TOKENS:
        return PRIORITY_NORMAL, None
    try:
        rank = int(text)
    except ValueError:
        preview = raw_str if len(raw_str) <= 64 else raw_str[:61] + "..."
        warning = _ascii_priority_warning(
            f"unrecognized {source} value {ascii(preview)}; "
            "expected high, normal, or low (defaulting to normal)"
        )
        LOGGER.warning(warning)
        return PRIORITY_NORMAL, warning
    if bounded:
        if PRIORITY_LOW <= rank <= PRIORITY_HIGH:
            return rank, None
        preview = _bounded_priority_int_preview(rank, raw=raw_str)
        warning = _ascii_priority_warning(
            f"out-of-range {source} value {preview}; "
            "expected high (1), normal (0), or low (-1) (defaulting to normal)"
        )
        LOGGER.warning(warning)
        return PRIORITY_NORMAL, warning
    return max(_MIN_INTERNAL_PRIORITY, min(_MAX_INTERNAL_PRIORITY, rank)), None


def normalize_priority(value: Any) -> int:
    """Normalize a foreground request priority to an integer rank.

    Higher integers run ahead of lower integers and may preempt a lower-priority
    chunked prefill cleanly at chunk boundaries:
    ``PRIORITY_HIGH`` (1) > ``PRIORITY_NORMAL`` (0) > ``PRIORITY_LOW`` (-1).
    """
    rank, _warning = _resolve_priority(value, source="priority", bounded=False)
    return rank


def _has_priority_value(value: Any) -> bool:
    """Return whether ``value`` is a non-empty priority input without str() on huge ints."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, int):
        return True
    return str(value).strip() != ""


def parse_request_priority_with_warning(
    headers: Any = None, metadata: Any = None
) -> tuple[int, str | None]:
    """Parse ``X-MTPLX-Priority`` (or ``metadata.priority``) and report warnings.

    Returns ``(priority_rank, warning_message)``. Unrecognized or out-of-range
    non-empty values log a warning and fall back to ``PRIORITY_NORMAL``.
    """
    raw: Any = None
    if headers is not None:
        if hasattr(headers, "get"):
            raw = headers.get(REQUEST_PRIORITY_HEADER)
            if raw is None:
                raw = headers.get("X-MTPLX-Priority")
        if raw is None and hasattr(headers, "items"):
            for key, value in headers.items():
                if str(key).strip().lower() == REQUEST_PRIORITY_HEADER:
                    raw = value
                    break
    if _has_priority_value(raw):
        return _resolve_priority(raw, source="X-MTPLX-Priority", bounded=True)
    if metadata is not None and hasattr(metadata, "get"):
        meta_raw = metadata.get("priority")
        if _has_priority_value(meta_raw):
            return _resolve_priority(meta_raw, source="metadata.priority", bounded=True)
    return PRIORITY_NORMAL, None


def parse_request_priority(headers: Any = None, metadata: Any = None) -> int:
    """Parse ``X-MTPLX-Priority`` (case-insensitive) from request headers or metadata."""
    rank, _warning = parse_request_priority_with_warning(headers, metadata)
    return rank


def current_owner_scheduler() -> "ModelWorkScheduler | None":
    """Return the ModelWorkScheduler executing on the current owner thread, if any."""
    return getattr(_OWNER_SCHEDULER, "scheduler", None)


def yield_for_higher_priority_prefill() -> int:
    """Yield at a chunked-prefill boundary if a higher-priority request is waiting.

    Lock-free fast path (one TLS lookup + integer comparison) when no higher-priority
    foreground work is queued. Returns the number of higher-priority items executed.
    """
    scheduler = getattr(_OWNER_SCHEDULER, "scheduler", None)
    if scheduler is None or not scheduler.has_higher_priority_pending():
        return 0
    return scheduler.yield_to_higher_priority()


_PERSISTENCE_PENDING_MIN_BYTES = 512 * 1024**2


def _default_persistence_max_pending_bytes(total_ram_bytes: int | None = None) -> int:
    """1/32 of physical memory (4 GiB on a 128 GB Mac), at least 512 MiB.

    The budget counts only memory the session bank has already let go of
    and a queued job still holds, so it is sized like the memory guard's
    floors (2.5% of RAM to abort, 5% to shed): a backlog alone stays below
    the shed band on every Mac. The author's 4 GiB on 128 GB is the same
    value there, measured flat under his 4-client load.
    """
    if total_ram_bytes is None:
        from .memory_plan import detect_total_ram_bytes

        total_ram_bytes = detect_total_ram_bytes()
    if not total_ram_bytes or int(total_ram_bytes) <= 0:
        return 4 * 1024**3
    return max(_PERSISTENCE_PENDING_MIN_BYTES, int(total_ram_bytes) // 32)


def _persistence_max_pending_bytes_from_env() -> int:
    raw = os.environ.get("MTPLX_PERSISTENCE_MAX_PENDING_BYTES", "").strip()
    if raw.lower() in ("0", "off", "false", "no"):
        return 0
    if not raw:
        return _default_persistence_max_pending_bytes()
    from .cache_bank.cold_tier import parse_size_bytes

    return parse_size_bytes(raw, _default_persistence_max_pending_bytes())


def _pinned_bytes(item: "_WorkItem") -> int:
    """What a queued persistence job holds that nothing else does.

    ``pinned_bytes`` is a byte count, or a callable the session bank gives
    its jobs: the entry's size once the bank no longer holds the entry, 0
    while it does (cancelling that job would free nothing and only lose the
    SSD copy). Read at the moment of the check, never cached.
    """
    value = item.pinned_bytes
    try:
        raw = value() if callable(value) else value
        return max(0, int(raw or 0))
    except Exception:
        return 0


def _release_mlx_thread_state() -> None:
    """Destroy this thread's MLX streams + thread_local compile cache.

    mlx 0.32.1 (ml-explore/mlx#4248) deleted the GIL-safe pre-finalization
    hooks that used to clear the thread_local compile cache, so a worker
    thread exiting during Py_Finalize runs mlx's TLS destructor into
    _Py_Dealloc on a dead interpreter -> SIGSEGV/SIGTRAP (#303). Upstream
    closed #4327/#4347 WONTFIX: mx.clear_streams() at thread end is the
    permanent contract. ONE-WAY for this thread — only ever the LAST mlx
    action, or later evals raise "There is no Stream(cpu, N)".
    """
    try:
        import mlx.core as mx

        clear_streams = getattr(mx, "clear_streams", None)
        if clear_streams is not None:
            clear_streams()
    except Exception:
        pass


@dataclass
class _WorkItem:
    kind: str
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    future: Future
    sequence: int
    batch_key: str | None = None
    queued_at_s: float = field(default_factory=time.monotonic)
    earliest_start_s: float = field(default_factory=time.monotonic)
    coalesce_key: str | None = None
    # What stood in front of this item when it was submitted: the running
    # item (kind, batch key, how long it had been running) and the queue
    # depths. The owner thread publishes it with the queue wait when the
    # item starts (``active_item_receipt``), so a request can say which
    # work its time-to-first-token waited behind.
    submitted_behind: dict[str, Any] | None = None
    pinned_bytes: int | Callable[[], int] = 0
    priority: int = PRIORITY_NORMAL
    bypass_quiet_grace: bool = False


class _KeepaliveTurn:
    """Sentinel `_take_next` returns when the idle keepalive is due."""


_KEEPALIVE = _KeepaliveTurn()


class _OwnerIdleTurn:
    """Sentinel `_take_next` returns once the owner thread has had no work
    for ``owner_idle_grace_s`` after running some: the moment the server
    hands the MLX buffer pool back to macOS (``on_owner_idle``)."""


_OWNER_IDLE = _OwnerIdleTurn()


class _TurnKept:
    """Sentinel `_take_next` returns once a turn is over, its chat kept, and nothing waits
    (``on_turn_kept``)."""


_TURN_KEPT = _TurnKept()


def _batch_key_class(batch_key: str) -> str:
    """Stable telemetry class for a batch key: the prefix before the first ':'.

    Keys like ``postcommit:{session_id}`` carry a per-session suffix that is
    useful as the *active* diagnostic but would grow the started-by counter by
    one entry per session for the daemon's lifetime."""
    return batch_key.split(":", 1)[0]


class ModelWorkScheduler:
    """Priority admission scheduler for the single MLX/model owner thread.

    Three bands: foreground > idle_postcommit > idle_persistence. The
    persistence band exists for durability work (SSD cold encodes) that a
    latency-critical canonical postcommit must never queue behind — the
    2026-08-06 causal probe showed FIFO idle ordering ran 1-2s encodes
    ahead of the postcommit whose entry anchors the NEXT turn's restore,
    degrading every warm agent turn. Persistence eligibility carries a
    QUIET GRACE anchored to the most recent foreground/postcommit
    COMPLETION (not its own submission time — a grace measured at
    submission expires during a long generation and would release cold
    work in the few-ms gap before the server tail submits its
    postcommit). Running work is never preempted. There is deliberately NO
    max-defer bypass: any age-based valve reopens the race for foregrounds
    longer than the valve (the item is already "overdue" at completion and
    would dequeue in the tail gap). Eventual drain means after a real
    quiet window; continuous latency-critical work is allowed to defer
    background durability — foreground load already makes absolute
    eventuality impossible.
    """

    # Capability marker for server wiring: submit_idle_persistence exists.
    SUPPORTS_IDLE_PERSISTENCE = True
    # Capability marker for server wiring: submit_foreground accepts priority=
    # and supports cooperative inter-chunk prefill preemption.
    SUPPORTS_FOREGROUND_PRIORITY = True

    def __init__(
        self,
        *,
        name: str = "mtplx-model",
        idle_grace_s: float | None = None,
        persistence_quiet_grace_s: float = 0.25,
        persistence_max_pending_bytes: int | None = None,
    ) -> None:
        self.name = str(name)
        self.persistence_max_pending_bytes = max(
            0,
            int(
                _persistence_max_pending_bytes_from_env()
                if persistence_max_pending_bytes is None
                else persistence_max_pending_bytes
            ),
        )
        if idle_grace_s is None:
            # A serve request is not one scheduler item: restore and
            # prefill/generate arrive as separate foreground submissions
            # with 100-200 ms of handler python (16k-prompt tokenize)
            # between them. The original 25 ms grace let a pending
            # multi-GB SSD encode START inside that micro-gap; its
            # per-tensor abort fired as soon as the next item queued, but
            # the already-submitted GPU evals still had to drain ahead of
            # the request — a discrete ~0.8 s unattributed prompt-state
            # wall on turns with pending encodes (gate254 y-series +
            # native sample, 2026-08-07). 300 ms outlasts the inter-item
            # gap; idle work is seconds-scale, so the added latency to
            # background durability is noise.
            raw = os.environ.get("MTPLX_SCHEDULER_IDLE_GRACE_S", "").strip()
            try:
                idle_grace_s = float(raw) if raw else 0.3
            except ValueError:
                idle_grace_s = 0.3
        self.idle_grace_s = max(0.0, float(idle_grace_s))
        self.persistence_quiet_grace_s = max(0.0, float(persistence_quiet_grace_s))
        self._condition = Condition()
        self._foreground: deque[_WorkItem] = deque()
        self._idle: deque[_WorkItem] = deque()
        self._persistence: deque[_WorkItem] = deque()
        self._persistence_coalesced = 0
        self._persistence_cancelled = 0
        self._persistence_budget_dropped = 0
        # Idle-pump budget (issue #290): the persistence band is normally
        # reachable only while the idle deque is COMPLETELY empty, so any
        # self-chaining idle_postcommit occupant (each completion enqueues
        # its successor 'idle_grace_s' in the future — the 2.8.2 background
        # warm ladder ran exactly this shape for minutes after the last
        # request) starves durability forever: at every decision point the
        # idle deque is non-empty and every completion re-arms the quiet
        # anchor. The server arms this budget only after it has observed
        # REQUEST-level idleness for several seconds (no in-flight HTTP
        # requests, none recently), which is a window where no foreground
        # tail gap can exist — so an armed pump lets the persistence head
        # bridge the not-yet-ready gaps of a background chain without
        # reopening the 2026-08-06 tail-gap race. A ready idle item still
        # wins, foreground always wins, and any foreground submission
        # disarms the pump immediately.
        self._persistence_pump_budget = 0
        self._persistence_pumped = 0
        self._last_quiet_anchor_s = time.monotonic()
        # Owner idle hook: called on the owner thread, outside the lock,
        # once the owner has had no work for owner_idle_grace_s after
        # running some (a request, a postcommit, an SSD encode). The server
        # returns the MLX buffer pool to macOS there, so the pool the work
        # needed at full size (prefill reuses it within each chunk) is not
        # held while nothing runs. The grace outlasts the 100-200 ms of
        # handler Python between one request's restore and its generation,
        # which arrive as separate items. Keepalive beats are not work.
        self.on_owner_idle: Callable[[], Any] | None = None
        self.owner_idle_grace_s = 1.0
        # The gap between two turns: called on the owner thread once a turn's chat is kept (a
        # "postcommit" item ended, or ``turn_ends_here``) and nothing waits, 30 to 60 ms before an
        # agent's next request is here. The server empties MLX's pool there: no client waits for it.
        self.on_turn_kept: Callable[[], Any] | None = None
        self._turn_is_kept = False
        self._turn_ends_here = False
        self._owner_worked = False
        self._owner_last_done_s = 0.0
        self._owner_idle_turns = 0
        self._owner_idle_errors = 0
        self._owner_idle_last: dict[str, Any] | None = None
        # Idle keepalive (GPU residency): see arm_idle_keepalive.
        self._keepalive_fn: Callable[[], Any] | None = None
        self._keepalive_interval_s = 0.0
        self._keepalive_attentive_s = 0.0
        self._keepalive_attentive_anchor_s = 0.0
        self._last_owner_activity_s = time.monotonic()
        self._keepalive_beats = 0
        self._keepalive_errors = 0
        self._keepalive_consecutive_errors = 0
        self._keepalive_last_error: str | None = None
        self._keepalive_last_beat_s: float | None = None
        self._keepalive_last_duration_s: float | None = None
        self._sequence = 0
        self._shutdown = False
        self._park_on_exit = False
        self._active_kind: str | None = None
        self._owner_thread_id: int | None = None
        self._started = 0
        self._completed = 0
        self._cancelled_before_start = 0
        self._request_cancelled = 0
        self._completed_by_kind: Counter[str] = Counter()
        self._started_by_batch_key: Counter[str] = Counter()
        self._batch_histogram: Counter[int] = Counter()
        # True while the active item has reported real microbatch sizes via
        # record_batch_step — its completion must not also stamp a size-1.
        self._active_self_reported = False
        self._queue_wait_samples_s: deque[float] = deque(maxlen=256)
        self._run_duration_samples_s: deque[float] = deque(maxlen=256)
        self._cancellation_latency_samples_s: deque[float] = deque(maxlen=256)
        self._active_sequence: int | None = None
        self._active_batch_key: str | None = None
        self._active_started_at_s: float | None = None
        self._active_queue_wait_s: float | None = None
        self._active_receipt: dict[str, Any] | None = None
        self._active_priority: int | None = None
        self._highest_pending_fg_priority: int = _NO_PENDING_PRIORITY
        self._preemption_guards: list[Callable[[], Callable[[], None] | None]] = []
        self._preemption_depth: int = 0
        self._prefill_preemptions: int = 0
        self._prefill_preemption_wait_s: float = 0.0
        self.owner_priority: int | None = None
        # The user's agents compile and test while the model writes, and between two rounds the GPU
        # waits for Python: all of it ranks above that work.
        self._thread_class = thread_class.chosen()
        if self._thread_class:
            thread_class.give_every_new_thread(self._thread_class)
        self._thread = Thread(
            target=self._run,
            name=f"{self.name}-owner",
            daemon=True,
        )
        self._thread.start()

    @property
    def owner_thread_id(self) -> int | None:
        return self._owner_thread_id

    def is_owner_thread(self) -> bool:
        return self._owner_thread_id == get_ident()

    def turn_ends_here(self) -> None:
        """The running item is its turn's last: nothing of the answer will be kept."""

        if self.is_owner_thread():
            self._turn_ends_here = True

    def foreground_pending(self, at_least: int = _MIN_INTERNAL_PRIORITY) -> int:
        """How many foreground items of priority ``at_least`` or higher wait."""

        with self._condition:
            return sum(item.priority >= at_least for item in self._foreground)

    def active_item_receipt(self) -> dict[str, Any] | None:
        """The running item's queue wait and what it was submitted behind.

        Only meaningful on the owner thread (the item asking is the one
        running); any other thread gets None.
        """

        if not self.is_owner_thread():
            return None
        with self._condition:
            return dict(self._active_receipt) if self._active_receipt else None

    def _submitted_behind_locked(self) -> dict[str, Any] | None:
        if self._active_kind is None and not (
            self._foreground or self._idle or self._persistence
        ):
            return None
        behind: dict[str, Any] = {
            "ahead_foreground": len(self._foreground),
            "ahead_idle": len(self._idle),
        }
        if self._active_kind is not None:
            behind["running_kind"] = self._active_kind
            behind["running_batch_key"] = (
                _batch_key_class(self._active_batch_key)
                if self._active_batch_key
                else None
            )
            if self._active_started_at_s is not None:
                behind["running_for_s"] = max(
                    0.0, time.monotonic() - self._active_started_at_s
                )
        return behind

    def persistence_pending(self) -> int:
        """Queued (not running) durability items whose rest is over. Cheap:
        for the server's idle pump tick, which must not build the full
        stats() dict."""
        with self._condition:
            return self._persistence_due_locked()

    def _persistence_due_locked(self) -> int:
        by = time.monotonic() + self.idle_grace_s
        return sum(1 for item in self._persistence if item.earliest_start_s <= by)

    def pump_persistence(self, *, budget: int = 1) -> bool:
        """Open up to ``budget`` persistence slots through a busy idle band.

        Issue #290 anti-starvation valve, deliberately NOT age-based (the
        rejected max-defer valve raced the foreground tail gap): the CALLER
        asserts server-level idleness — no in-flight requests and none for
        several seconds — a state in which no latency-critical tail can be
        pending. While armed, the persistence head may run in the gaps
        where the idle deque holds only not-yet-ready items (a chaining
        background occupant); a READY idle item still runs first, the
        completion-anchored quiet grace still applies, and any foreground
        submission disarms the remaining budget before it is admitted.
        Returns True when at least one slot was armed."""
        with self._condition:
            if self._shutdown or not self._persistence:
                return False
            self._persistence_pump_budget = max(
                self._persistence_pump_budget, min(int(budget), 8)
            )
            self._condition.notify_all()
            return True

    def has_foreground_pending(self) -> bool:
        return self.foreground_pending() > 0

    def foreground_pending_or_active(self) -> bool:
        with self._condition:
            return bool(self._foreground) or self._active_kind == "foreground"

    def any_pending_or_active(self) -> bool:
        """True while the owner thread is executing or has queued work of any
        kind (foreground or idle postcommit), but for saves that rest. Used as
        the model-activity signal for the smart-fan stale-lease reconciler."""
        with self._condition:
            return (
                bool(self._foreground)
                or bool(self._idle)
                or self._persistence_due_locked() > 0
                or self._active_kind is not None
            )

    # MARK: idle keepalive

    def arm_idle_keepalive(
        self,
        fn: Callable[[], Any],
        *,
        interval_s: float,
        attentive_s: float,
    ) -> None:
        """Run ``fn`` on the owner thread whenever it has been idle for
        ``interval_s``, for ``attentive_s`` after the last foreground
        completion (and after arming).

        Purpose: keep the process's GPU working set resident between turns.
        macOS drops an idle process's Metal residency ~2.5 s after its last
        command buffer, and re-establishing it costs ~9 ms per GiB on the
        next submit (measured 2026-09-03, M5 Max: 8 GiB set 15 -> 87 ms;
        the 77 GiB Flash-Next weights ~0.75-1.0 s added to every prefill
        that followed >2.5 s of quiet — every chat turn, every agent
        tool-call round trip). A trivially small kernel on the model's queue
        inside that window holds the residency set, so the next request's
        prefill starts warm.

        The beat runs strictly on the owner thread between items, so it can
        never race model work; a foreground submission wakes the loop and
        wins immediately (the beat itself is sub-millisecond). Outside the
        attentive window the loop parks untimed as before — a daemon nobody
        is talking to costs no wakeups.
        """
        with self._condition:
            self._keepalive_fn = fn
            self._keepalive_interval_s = max(0.05, float(interval_s))
            self._keepalive_attentive_s = max(0.0, float(attentive_s))
            now = time.monotonic()
            self._keepalive_attentive_anchor_s = now
            self._last_owner_activity_s = now
            self._keepalive_consecutive_errors = 0
            self._condition.notify_all()

    def disarm_idle_keepalive(self) -> None:
        with self._condition:
            self._keepalive_fn = None
            self._condition.notify_all()

    def beat_within_item(self) -> bool:
        """The keepalive beat from inside a long owner-thread item.

        The loop beats between items and counts any item as GPU activity,
        but an SSD spill or restore is one item of seconds of CPU work with
        no command buffer: it reads a lease's KV as views and copies them
        with the CPU (12 Nov, M5 Max, a 1.5 GiB wired set: after 4 s of that
        work the next full read took 24.7 ms, as after 4 s idle, against
        4.8 ms with one beat a second), so the working set lost its
        residency about 2.5 s into a long conversation's spill (11 s at
        131K) and the next request paid to bring it back. Such an item calls this between its
        units: one beat per interval while the engine is attentive, on the
        owner thread only, nothing otherwise. Returns whether it beat.
        """
        if self._keepalive_fn is None or not self.is_owner_thread():
            return False
        now = time.monotonic()
        # Called once per unit (tens of thousands per spill): the common
        # not-yet-due case reads two floats and takes no lock; the locked
        # check below decides.
        if now < self._last_owner_activity_s + self._keepalive_interval_s:
            return False
        with self._condition:
            due = self._keepalive_due_locked(now)
            if due is None or now < due:
                return False
        self._run_keepalive()
        return True

    def keepalive_state(self) -> dict[str, Any]:
        """Telemetry envelope for /health and the request record."""
        with self._condition:
            return self._keepalive_state_locked(time.monotonic())

    def _keepalive_state_locked(self, now: float) -> dict[str, Any]:
        armed = self._keepalive_fn is not None
        attentive = armed and (
            now - self._keepalive_attentive_anchor_s <= self._keepalive_attentive_s
        )
        return {
            "armed": armed,
            "attentive": attentive,
            "interval_s": self._keepalive_interval_s if armed else None,
            "attentive_s": self._keepalive_attentive_s if armed else None,
            "attentive_remaining_s": (
                max(
                    0.0,
                    self._keepalive_attentive_anchor_s
                    + self._keepalive_attentive_s
                    - now,
                )
                if attentive
                else 0.0
            ),
            "beats": self._keepalive_beats,
            "errors": self._keepalive_errors,
            "last_error": self._keepalive_last_error,
            "last_beat_age_s": (
                max(0.0, now - self._keepalive_last_beat_s)
                if self._keepalive_last_beat_s is not None
                else None
            ),
            "last_beat_duration_s": self._keepalive_last_duration_s,
            # Whether the GPU working set should still be resident right
            # now: the owner thread did something within one interval.
            "warm": armed
            and now - self._last_owner_activity_s <= self._keepalive_interval_s * 1.5,
        }

    def _keepalive_due_locked(self, now: float) -> float | None:
        """Monotonic time of the next beat, or None when no beat is owed."""
        if self._keepalive_fn is None or self._shutdown:
            return None
        if now - self._keepalive_attentive_anchor_s > self._keepalive_attentive_s:
            return None
        return self._last_owner_activity_s + self._keepalive_interval_s

    def _run_owner_idle(self) -> None:
        """Call ``on_owner_idle`` on the owner thread; a hook that raises is
        counted and reported in ``stats()``, never raised into the loop."""

        hook = self.on_owner_idle
        if hook is None:
            return
        started = time.monotonic()
        error: str | None = None
        result: Any = None
        try:
            result = hook()
        except Exception as exc:  # noqa: BLE001 - reported below
            error = f"{type(exc).__name__}: {exc}"
        with self._condition:
            self._owner_idle_turns += 1
            if error is not None:
                self._owner_idle_errors += 1
            self._owner_idle_last = {
                "elapsed_s": round(time.monotonic() - started, 6),
                "error": error,
                "result": dict(result) if isinstance(result, dict) else None,
            }

    def _run_keepalive(self) -> None:
        fn = self._keepalive_fn
        if fn is None:
            return
        started = time.monotonic()
        error: str | None = None
        try:
            fn()
        except BaseException as exc:  # never let a beat take the owner thread down
            error = f"{type(exc).__name__}: {exc}"
        finished = time.monotonic()
        with self._condition:
            self._last_owner_activity_s = finished
            self._keepalive_last_beat_s = finished
            self._keepalive_last_duration_s = finished - started
            if error is None:
                self._keepalive_beats += 1
                self._keepalive_consecutive_errors = 0
            else:
                self._keepalive_errors += 1
                self._keepalive_consecutive_errors += 1
                self._keepalive_last_error = error
                if self._keepalive_consecutive_errors >= 3:
                    # A beat that keeps failing is not keeping anything
                    # warm; stop paying for it rather than loop on errors.
                    self._keepalive_fn = None

    def stats(self) -> dict[str, Any]:
        with self._condition:
            active_run_s = (
                max(0.0, time.monotonic() - self._active_started_at_s)
                if self._active_started_at_s is not None
                else None
            )
            return {
                "owner_idle": {
                    "turns": self._owner_idle_turns,
                    "errors": self._owner_idle_errors,
                    "grace_s": self.owner_idle_grace_s,
                    "last": dict(self._owner_idle_last)
                    if self._owner_idle_last is not None
                    else None,
                },
                "idle_keepalive": self._keepalive_state_locked(time.monotonic()),
                "foreground_pending": len(self._foreground),
                "idle_pending": len(self._idle),
                "persistence_pending": len(self._persistence),
                "persistence_coalesced": self._persistence_coalesced,
                "persistence_cancelled": self._persistence_cancelled,
                "persistence_pending_bytes": self._persistence_pinned_bytes_locked(),
                "persistence_max_pending_bytes": self.persistence_max_pending_bytes,
                "persistence_budget_dropped": self._persistence_budget_dropped,
                "persistence_pump_budget": self._persistence_pump_budget,
                "persistence_pumped": self._persistence_pumped,
                "active_kind": self._active_kind,
                "active_sequence": self._active_sequence,
                "active_batch_key": self._active_batch_key,
                "active_priority": self._active_priority,
                "active_run_s": active_run_s,
                "active_queue_wait_s": self._active_queue_wait_s,
                "prefill_preemptions": self._prefill_preemptions,
                "prefill_preemption_wait_s": round(self._prefill_preemption_wait_s, 6),
                "started": self._started,
                "completed": self._completed,
                "cancelled_before_start": self._cancelled_before_start,
                "request_cancelled": self._request_cancelled,
                "completed_by_kind": dict(self._completed_by_kind),
                "started_by_batch_key": dict(self._started_by_batch_key),
                "batch_histogram": {
                    str(size): count
                    for size, count in sorted(self._batch_histogram.items())
                },
                "queue_wait_s": _sample_summary(self._queue_wait_samples_s),
                "run_duration_s": _sample_summary(self._run_duration_samples_s),
                "cancellation_latency_s": _sample_summary(
                    self._cancellation_latency_samples_s
                ),
                "owner_thread_id": self._owner_thread_id,
                "owner_priority": self.owner_priority,
                "shutdown": self._shutdown,
            }

    def record_request_cancelled(self, *, latency_s: float | None = None) -> None:
        """Record a user-facing cancellation signal.

        The in-flight registry owns the actual cancel event; this method keeps
        the scheduler telemetry envelope complete without coupling the two
        subsystems together.
        """

        with self._condition:
            self._request_cancelled += 1
            if latency_s is not None:
                self._cancellation_latency_samples_s.append(max(0.0, float(latency_s)))

    def record_batch_step(self, *, size: int, batch_key: str | None = None) -> None:
        """Record a model-owner microbatch executed inside a long-lived pump."""

        progress_heartbeat.tick()
        with self._condition:
            self._batch_histogram[max(1, int(size))] += 1
            self._active_self_reported = True
            if batch_key:
                self._started_by_batch_key[_batch_key_class(str(batch_key))] += 1

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        """ThreadPoolExecutor-compatible foreground submit."""
        return self._submit(
            "foreground",
            fn,
            args=args,
            kwargs=kwargs,
            batch_key=None,
            earliest_start_s=time.monotonic(),
        )

    def submit_foreground(
        self,
        fn: Callable[..., Any],
        *args: Any,
        batch_key: str | None = None,
        priority: int = PRIORITY_NORMAL,
        **kwargs: Any,
    ) -> Future:
        return self._submit(
            "foreground",
            fn,
            args=args,
            kwargs=kwargs,
            batch_key=batch_key,
            earliest_start_s=time.monotonic(),
            priority=normalize_priority(priority),
        )

    def has_higher_priority_pending(self) -> bool:
        """Lock-free check: True when a queued foreground item outranks the active one."""
        active = self._active_priority
        return active is not None and self._highest_pending_fg_priority > active

    @contextlib.contextmanager
    def preemption_guard(
        self,
        on_suspend: Callable[[], Callable[[], None] | None],
    ) -> Iterator[None]:
        """Register an owner-thread suspend/resume hook around preemptible work.

        When ``yield_to_higher_priority()`` preempts between prefill chunks, each
        registered ``on_suspend()`` runs LIFO (e.g. releasing a non-reentrant lock
        and clearing per-request module globals) and returns a ``resume()`` callable
        invoked in reverse order before the preempted request continues.
        """
        if not self.is_owner_thread():
            yield
            return
        self._preemption_guards.append(on_suspend)
        try:
            yield
        finally:
            if self._preemption_guards and self._preemption_guards[-1] is on_suspend:
                self._preemption_guards.pop()
            else:
                try:
                    self._preemption_guards.remove(on_suspend)
                except ValueError:
                    pass

    def yield_to_higher_priority(
        self, *, one_batch_prefix: str | None = None, minimum_priority: int | None = None,
    ) -> int:
        """Cooperatively execute higher-priority queued foreground items now.

        Safe to call ONLY on the owner thread at a clean chunk boundary where all
        MLX arrays for the current request's chunk have been evaluated. Returns
        the number of higher-priority items executed. A guarded decode boundary
        may admit just one named class, leaving all other work queued.
        """
        if not self.is_owner_thread() or not self.has_higher_priority_pending():
            return 0
        saved_priority = self._active_priority
        if saved_priority is None:
            return 0
        threshold = saved_priority
        if minimum_priority is not None:
            threshold = max(threshold, minimum_priority - 1)
        if one_batch_prefix is not None and not self._preemption_guards:
            return 0

        # Pop the first non-cancelled higher-priority item BEFORE suspending any
        # guards so already-cancelled requests never trigger a lock handoff.
        first_item: _WorkItem | None = None
        while True:
            with self._condition:
                if one_batch_prefix is not None and (
                    not self._foreground
                    or not (self._foreground[0].batch_key or "").startswith(one_batch_prefix)
                ):
                    return 0
                candidate = self._pop_higher_priority_foreground_locked(threshold)
            if candidate is None:
                return 0
            if candidate.future.set_running_or_notify_cancel():
                first_item = candidate
                break
            with self._condition:
                self._cancelled_before_start += 1
            del candidate

        saved_guards = self._preemption_guards
        self._preemption_guards = []
        resumers: list[Callable[[], None]] = []
        with self._condition:
            saved_active = (
                self._active_kind,
                self._active_sequence,
                self._active_batch_key,
                self._active_started_at_s,
                self._active_queue_wait_s,
                self._active_receipt,
                self._active_self_reported,
                self._active_priority,
            )
        wait_started = time.monotonic()
        ran = 0
        depth_entered = False
        try:
            for guard in reversed(saved_guards):
                resumer = guard()
                if callable(resumer):
                    resumers.append(resumer)
            self._preemption_depth += 1
            depth_entered = True
            next_item: _WorkItem | None = first_item
            first_item = None
            while next_item is not None:
                self._execute_item(
                    next_item,
                    isolated_context=True,
                    already_running=True,
                )
                ran += 1
                del next_item
                next_item = None
                if one_batch_prefix is not None:
                    break
                while True:
                    with self._condition:
                        candidate = self._pop_higher_priority_foreground_locked(
                            threshold
                        )
                    if candidate is None:
                        break
                    if candidate.future.set_running_or_notify_cancel():
                        next_item = candidate
                        break
                    with self._condition:
                        self._cancelled_before_start += 1
                    del candidate
        finally:
            if first_item is not None:
                # A guard raised before first_item could run: fail its future
                # rather than leaving callers blocked forever.
                first_item.future.set_exception(
                    RuntimeError("preemption guard failed before high-priority item started")
                )
                del first_item
            if depth_entered:
                self._preemption_depth = max(0, self._preemption_depth - 1)
            elapsed = max(0.0, time.monotonic() - wait_started)
            with self._condition:
                (
                    self._active_kind,
                    self._active_sequence,
                    self._active_batch_key,
                    self._active_started_at_s,
                    self._active_queue_wait_s,
                    self._active_receipt,
                    self._active_self_reported,
                    self._active_priority,
                ) = saved_active
                self._prefill_preemptions += ran
                self._prefill_preemption_wait_s += elapsed
                self._condition.notify_all()
            self._preemption_guards = saved_guards
            for resume in reversed(resumers):
                resume()
        return ran

    def foreground_busy(self) -> bool:
        """True while a foreground item is queued or running.

        Cooperative signal for idle-band work that runs long inside a single
        work item (SSD cold-tier encode) or off-thread entirely (SSD writer
        file IO): both must stand down while latency-critical traffic is in
        flight. Cheap enough to poll per tensor / per blob write.
        """
        with self._condition:
            return bool(self._foreground) or self._active_kind == "foreground"

    def submit_idle_postcommit(
        self,
        fn: Callable[..., Any],
        *args: Any,
        batch_key: str | None = None,
        **kwargs: Any,
    ) -> Future:
        return self._submit(
            "idle_postcommit",
            fn,
            args=args,
            kwargs=kwargs,
            batch_key=batch_key,
            earliest_start_s=time.monotonic() + self.idle_grace_s,
        )

    def submit_idle_persistence(
        self,
        fn: Callable[..., Any],
        *args: Any,
        batch_key: str | None = None,
        coalesce_key: str | None = None,
        pinned_bytes: int | Callable[[], int] = 0,
        rest_s: float = 0.0,
        **kwargs: Any,
    ) -> Future:
        """Durability work: strictly below idle_postcommit, quiet-grace
        gated from the most recent foreground/postcommit completion. Drains
        after a real quiet window; deliberately no age-based bypass.

        ``rest_s``: the job waits that long first, and holds nothing up
        meanwhile. A newer one under its key takes its place, so the save of
        a chat that goes on is never made. ``hurry_idle_persistence`` ends
        the wait.

        coalesce_key (optional): newest-wins bound on PENDING work. Each
        queued persistence closure can pin GB-scale state (an SSD encode
        job holds its bank entry's snapshot arrays), and under continuous
        latency-critical load the quiet window may not arrive for many
        turns — unbounded pending closures grew active memory ~19% in the
        2026-08-06 product A/B. Submitting with a key cancels-and-releases
        any PENDING item with the same key (a RUNNING item is never
        cancelled), keeping at most one pending closure per key. The
        superseded future is cancelled; different keys drain
        independently."""
        immediate = bool(getattr(fn, "immediate_persistence", False))
        return self._submit(
            "idle_persistence",
            fn,
            args=args,
            kwargs=kwargs,
            batch_key=batch_key,
            earliest_start_s=(
                time.monotonic()
                if immediate
                else time.monotonic() + max(self.idle_grace_s, float(rest_s))
            ),
            coalesce_key=coalesce_key,
            pinned_bytes=pinned_bytes,
            bypass_quiet_grace=immediate,
        )

    def hurry_idle_persistence(
        self, rest_s: float = 0.0, *, coalesce_key: str | None = None
    ) -> None:
        """No queued job rests longer than ``rest_s`` from when it was filed
        (only those under ``coalesce_key``, if given)."""

        with self._condition:
            for item in self._persistence:
                if coalesce_key is None or item.coalesce_key == coalesce_key:
                    item.earliest_start_s = min(
                        item.earliest_start_s, item.queued_at_s + max(self.idle_grace_s, float(rest_s))
                    )
            self._condition.notify_all()

    def cancel_idle_persistence(self, coalesce_key: str) -> int:
        """Drop PENDING persistence work filed under ``coalesce_key``.

        The memory guard releases an idle session's bank entries when a
        request cannot otherwise fit. A queued SSD encode for that session
        holds its entry's snapshot arrays until it runs, so the release
        frees nothing while the closure sits here. Same reach as the
        newest-wins coalescing in ``_submit``: only queued items (a running
        item was popped from the deque and is never cancelled), and removing
        one only means that entry is not written. Entries already on disk are
        untouched: the cold tier writes an entry under a temporary name and
        renames it into place before its manifest row lands, so a cancelled
        job never leaves a partial entry behind.
        """

        if not coalesce_key:
            return 0
        cancelled = 0
        with self._condition:
            for stale in list(self._persistence):
                if stale.coalesce_key == coalesce_key:
                    self._persistence.remove(stale)
                    stale.future.cancel()
                    cancelled += 1
            self._persistence_cancelled += cancelled
            if cancelled:
                self._condition.notify_all()
        return cancelled

    def shutdown(
        self,
        wait: bool = True,
        *,
        cancel_futures: bool = False,
        park: bool = False,
    ) -> None:
        with self._condition:
            self._shutdown = True
            self.hurry_idle_persistence()
            if park:
                # Process is exiting: the owner thread must never
                # pthread_exit (#303 — see _release_mlx_thread_state).
                self._park_on_exit = True
            if cancel_futures:
                for queue in (self._foreground, self._idle, self._persistence):
                    while queue:
                        item = queue.popleft()
                        item.future.cancel()
                self._refresh_fg_priority_locked()
            self._condition.notify_all()
        if wait and not park and self._thread.is_alive():
            self._thread.join()

    def _persistence_pinned_bytes_locked(self) -> int:
        return sum(_pinned_bytes(item) for item in self._persistence)

    def _enforce_persistence_budget_locked(self, *, keep: _WorkItem) -> None:
        """Cancel the oldest queued jobs that hold memory nothing else holds
        until the rest fit the budget. The newest job, the newest charged
        eviction job (so a following zero-byte resident enqueue cannot drop
        it), and jobs that pin nothing are never dropped."""

        budget = self.persistence_max_pending_bytes
        if budget <= 0:
            return
        pinned = [(item, _pinned_bytes(item)) for item in self._persistence]
        total = sum(nbytes for _item, nbytes in pinned)
        newest_charged = next(
            (item for item, nbytes in reversed(pinned) if nbytes > 0),
            None,
        )
        for item, nbytes in pinned:
            if total <= budget:
                return
            if item is keep or item is newest_charged or nbytes <= 0:
                continue
            self._persistence.remove(item)
            total -= nbytes
            item.future.cancel()
            self._persistence_budget_dropped += 1

    def _refresh_fg_priority_locked(self) -> None:
        self._highest_pending_fg_priority = (
            self._foreground[0].priority if self._foreground else _NO_PENDING_PRIORITY
        )

    def _enqueue_foreground_locked(self, item: _WorkItem) -> None:
        if not self._foreground or self._foreground[-1].priority >= item.priority:
            self._foreground.append(item)
        else:
            ordered = list(self._foreground)
            insert_at = len(ordered)
            for idx, existing in enumerate(ordered):
                if existing.priority < item.priority:
                    insert_at = idx
                    break
            ordered.insert(insert_at, item)
            self._foreground = deque(ordered)
        self._refresh_fg_priority_locked()

    def _pop_foreground_locked(self) -> _WorkItem:
        item = self._foreground.popleft()
        self._refresh_fg_priority_locked()
        return item

    def _pop_higher_priority_foreground_locked(
        self, min_exclusive_priority: int
    ) -> _WorkItem | None:
        if self._foreground and self._foreground[0].priority > min_exclusive_priority:
            return self._pop_foreground_locked()
        return None

    def _submit(
        self,
        kind: str,
        fn: Callable[..., Any],
        *,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        batch_key: str | None,
        earliest_start_s: float,
        coalesce_key: str | None = None,
        pinned_bytes: int = 0,
        priority: int = PRIORITY_NORMAL,
        bypass_quiet_grace: bool = False,
    ) -> Future:
        future: Future = Future()
        with self._condition:
            if self._shutdown:
                future.set_exception(RuntimeError("model scheduler is shut down"))
                return future
            if kind == "idle_persistence" and coalesce_key is not None:
                # Newest-wins: cancel-and-release any PENDING same-key item
                # before enqueueing. Only queued items are reachable here — a
                # running item was popped from the deque and is never
                # cancelled. Removing the item drops the closure (and the
                # GB-scale entry it pins); the superseded future cancels so
                # any waiter unblocks.
                for stale in list(self._persistence):
                    if stale.coalesce_key == coalesce_key:
                        self._persistence.remove(stale)
                        stale.future.cancel()
                        self._persistence_coalesced += 1
            self._sequence += 1
            item = _WorkItem(
                kind=kind,
                fn=fn,
                args=args,
                kwargs=kwargs,
                future=future,
                sequence=self._sequence,
                batch_key=batch_key,
                earliest_start_s=earliest_start_s,
                coalesce_key=coalesce_key,
                submitted_behind=self._submitted_behind_locked(),
                pinned_bytes=(
                    pinned_bytes
                    if callable(pinned_bytes)
                    else max(0, int(pinned_bytes or 0))
                ),
                priority=normalize_priority(priority),
                bypass_quiet_grace=bool(bypass_quiet_grace),
            )
            if kind == "foreground":
                # A request is arriving: its tail postcommit is imminent.
                # Any armed idle-pump slot must not survive into that
                # window (issue #290 valve; tail-gap fence intact).
                self._persistence_pump_budget = 0
                self._enqueue_foreground_locked(item)
            elif kind == "idle_persistence":
                self._persistence.append(item)
                self._enforce_persistence_budget_locked(keep=item)
            else:
                self._idle.append(item)
            self._condition.notify_all()
        return future

    def _run(self) -> None:
        try:
            self._run_loop()
        finally:
            _release_mlx_thread_state()
            if self._park_on_exit:
                # Park, never exit: a clean thread exit runs pthread TSD
                # cleanup -> mlx thread_local dtors -> _Py_Dealloc during
                # interpreter finalization (#303). A never-set Event blocks
                # in pthread_cond_wait without re-entering the interpreter.
                Event().wait()

    def _execute_item(
        self,
        item: _WorkItem,
        *,
        isolated_context: bool = False,
        already_running: bool = False,
    ) -> bool:
        if not already_running and not item.future.set_running_or_notify_cancel():
            with self._condition:
                self._cancelled_before_start += 1
            return False
        now = time.monotonic()
        queue_wait_s = max(0.0, now - item.queued_at_s)
        receipt = {"queue_wait_s": queue_wait_s, **(item.submitted_behind or {})}
        # Readable by whoever holds the future once the item finished.
        item.future.queue_receipt = receipt
        with self._condition:
            self._active_kind = item.kind
            self._active_sequence = item.sequence
            self._active_batch_key = item.batch_key
            self._active_started_at_s = now
            self._active_queue_wait_s = queue_wait_s
            self._active_receipt = receipt
            self._active_self_reported = False
            self._active_priority = item.priority if item.kind == "foreground" else None
            self._queue_wait_samples_s.append(queue_wait_s)
            self._started += 1
            self._started_by_batch_key[
                _batch_key_class(item.batch_key) if item.batch_key else "none"
            ] += 1
        succeeded = False
        try:
            if isolated_context:
                result = contextvars.Context().run(item.fn, *item.args, **item.kwargs)
            else:
                result = item.fn(*item.args, **item.kwargs)
            item.future.set_result(result)
            succeeded = True
        except BaseException as exc:
            item.future.set_exception(exc)
        finally:
            # V3 scheduler pumps tick progress_heartbeat strictly after real
            # settled prefill chunks, decode rounds, and postcommit callbacks.
            # Never forge ticks on failed items or idle/parked V3 pump wakes.
            is_v3_pump = isinstance(item.batch_key, str) and (
                item.batch_key == "v3.scheduler"
                or item.batch_key.startswith("v3.scheduler.")
            )
            if succeeded and not is_v3_pump:
                progress_heartbeat.tick()
            run_duration_s = max(0.0, time.monotonic() - now)
            with self._condition:
                self._completed += 1
                self._completed_by_kind[item.kind] += 1
                if item.kind == "foreground" and not self._active_self_reported:
                    # One foreground item that never reported microbatch
                    # sizes is a single-request unit of owner work. Pumps
                    # report their true per-step sizes via
                    # record_batch_step, and idle/persistence bookkeeping
                    # is not a batch at all — stamping [1] for those
                    # polluted the histogram with phantom size-1 batches.
                    self._batch_histogram[1] += 1
                self._run_duration_samples_s.append(run_duration_s)
                # Any owner work is GPU activity: the keepalive clock
                # restarts from here. Only a FOREGROUND completion
                # extends the attentive window — a background warm
                # rung or a postcommit snapshot is not a user talking
                # to the model.
                self._last_owner_activity_s = time.monotonic()
                self._owner_worked = True
                self._owner_last_done_s = self._last_owner_activity_s
                if not str(item.batch_key or "").startswith("warmup"):  # its short steps follow a turn
                    self._turn_is_kept = self._turn_ends_here or str(item.batch_key or "").startswith("postcommit")
                    self._turn_ends_here = False
                if item.kind == "foreground":
                    self._keepalive_attentive_anchor_s = self._last_owner_activity_s
                if item.kind != "idle_persistence":
                    # Foreground AND postcommit completions re-arm the
                    # persistence quiet grace: cold work may only start
                    # after a full quiet window with no latency-critical
                    # completion — closing the race where a
                    # submission-time grace expires during a long
                    # generation and releases cold in the few-ms gap
                    # before the tail postcommit arrives.
                    self._last_quiet_anchor_s = time.monotonic()
                if not isolated_context:
                    self._active_kind = None
                    self._active_sequence = None
                    self._active_batch_key = None
                    self._active_started_at_s = None
                    self._active_queue_wait_s = None
                    self._active_receipt = None
                    self._active_priority = None
                self._condition.notify_all()
        return True

    def _run_loop(self) -> None:
        self._owner_thread_id = get_ident()
        if self._thread_class:
            thread_class.give_this_thread(self._thread_class)
        self.owner_priority = thread_class.priority()
        if self.owner_priority is not None and self.owner_priority < thread_class.ORDINARY:
            LOGGER.warning(
                "macOS runs this process at priority %d, below every ordinary program: whoever started it asked "
                "for that, and beside other work the model writes slowly. A login service needs "
                "ProcessType Interactive in its plist.",
                self.owner_priority,
            )
        _OWNER_SCHEDULER.scheduler = self
        try:
            while True:
                item = self._take_next()
                if item is None:
                    return
                if item is _KEEPALIVE:
                    self._run_keepalive()
                    continue
                if item is _TURN_KEPT:
                    try:
                        self.on_turn_kept()
                    except Exception:
                        LOGGER.exception("work between two turns failed")
                    continue
                if item is _OWNER_IDLE:
                    self._run_owner_idle()
                    continue
                self._execute_item(item)
                # Release the finished item before looping: _take_next can
                # park this frame indefinitely, and a bound local would pin
                # the completed closure (persistence items can reference
                # GB-scale snapshot views) across the entire idle period.
                del item
        finally:
            if getattr(_OWNER_SCHEDULER, "scheduler", None) is self:
                _OWNER_SCHEDULER.scheduler = None

    def _pop_immediate_persistence_locked(
        self, now: float
    ) -> tuple[_WorkItem | None, float | None]:
        """Pop the first ready persistence item that bypasses the quiet grace.

        Runs in its own frame so ``_take_next`` never binds a queued ``_WorkItem``
        local across ``self._condition.wait()``.
        """
        for idx, item in enumerate(self._persistence):
            if not item.bypass_quiet_grace:
                continue
            if now >= item.earliest_start_s:
                del self._persistence[idx]
                return item, None
            return None, item.earliest_start_s
        return None, None

    def _pop_rested_persistence_locked(self, now: float) -> _WorkItem:
        """Pop the oldest persistence item whose rest is over; the caller knows there is one."""

        at = next(i for i, item in enumerate(self._persistence) if item.earliest_start_s <= now)
        item = self._persistence[at]
        del self._persistence[at]
        return item

    def _take_next(self) -> _WorkItem | _KeepaliveTurn | None:
        with self._condition:
            while True:
                if (
                    self._shutdown
                    and not self._foreground
                    and not self._idle
                    and not self._persistence
                ):
                    return None
                if self._foreground:
                    return self._pop_foreground_locked()
                now = time.monotonic()
                wait_until: float | None = None
                if self._idle:
                    if self._idle[0].earliest_start_s - now <= 0:
                        return self._idle.popleft()
                    wait_until = self._idle[0].earliest_start_s
                if self._persistence:
                    imm_item, imm_wait = self._pop_immediate_persistence_locked(now)
                    if imm_item is not None:
                        return imm_item
                    if imm_wait is not None:
                        wait_until = (
                            imm_wait if wait_until is None else min(wait_until, imm_wait)
                        )
                if self._persistence and (
                    not self._idle or self._persistence_pump_budget > 0
                ):
                    # Persistence normally runs only with NO queued
                    # postcommit, after a quiet grace anchored to the last
                    # foreground/postcommit COMPLETION. No age-based bypass:
                    # an item queued during a foreground longer than any
                    # valve would already be "overdue" at completion and
                    # would dequeue in the few-ms gap before the tail
                    # postcommit arrives. The ONE exception is an armed
                    # idle pump (issue #290): the server observed seconds
                    # of request-level idleness — no tail gap can exist —
                    # so the head may bridge the not-yet-ready gaps of a
                    # self-chaining idle occupant (the 2.8.2 warm-ladder
                    # starvation). A READY idle item was already taken
                    # above; foreground submission zeroes the budget.
                    # Peek as a subexpression: binding an item to a local
                    # would keep a superseded one (and its snapshot
                    # closure) pinned by this parked frame until the next
                    # wake, making newest-wins release timing-dependent.
                    # The oldest whose rest is over runs: a chat that rests
                    # for minutes holds up nobody behind it.
                    ready_at = max(
                        min(item.earliest_start_s for item in self._persistence),
                        self._last_quiet_anchor_s + self.persistence_quiet_grace_s,
                    )
                    if now >= ready_at:
                        if self._idle:
                            # Pump-bridged pop: consume one armed slot.
                            self._persistence_pump_budget -= 1
                            self._persistence_pumped += 1
                        return self._pop_rested_persistence_locked(now)
                    if wait_until is None:
                        wait_until = ready_at
                    else:
                        wait_until = min(wait_until, ready_at)
                # Idle keepalive: with no runnable work, the owner thread
                # beats once per interval while the engine is attentive.
                keepalive_at = self._keepalive_due_locked(now)
                if keepalive_at is not None:
                    if now >= keepalive_at:
                        return _KEEPALIVE
                    wait_until = (
                        keepalive_at if wait_until is None else min(wait_until, keepalive_at)
                    )
                if self._turn_is_kept and self.on_turn_kept is not None:
                    self._turn_is_kept = False
                    return _TURN_KEPT
                if self._owner_worked and self.on_owner_idle is not None:
                    idle_at = self._owner_last_done_s + self.owner_idle_grace_s
                    if now >= idle_at:
                        self._owner_worked = False
                        return _OWNER_IDLE
                    wait_until = idle_at if wait_until is None else min(wait_until, idle_at)
                if wait_until is not None:
                    self._condition.wait(timeout=max(0.0, wait_until - now))
                    continue
                self._condition.wait()


def _sample_summary(samples: deque[float]) -> dict[str, float | int | None]:
    values = list(samples)
    if not values:
        return {
            "count": 0,
            "latest": None,
            "min": None,
            "max": None,
            "mean": None,
            "p50": None,
            "p95": None,
        }
    return {
        "count": len(values),
        "latest": values[-1],
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "p50": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
    }


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if pct <= 0:
        return ordered[0]
    if pct >= 100:
        return ordered[-1]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(rank)
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac
