"""Prefix-waiter coalescing coordinator (``mtplx_prefix_waiter``).

When multiple concurrent requests arrive sharing a common uncached prompt
prefix (for example an agent swarm reading the same 32K repository prompt),
``MtplxPrefixWaiter`` coalesces them behind a single leader prefill keyed
strictly by ``(token_prefix_hash, execution_profile_digest,
bank_schema_version, compute_mode, kv_layout)``.

Design guarantees (isolation, lock-free delivery, zero-budget refusal):
- **Cross-mode / cross-schema isolation:** Lossless, S-Mode Standard, S-Mode
  Extreme, distinct KV layouts, legacy bank schemas, and identical tokens with
  different image pixels NEVER coalesce.
- **Zero-budget clean refusal:** A follower (or leader) arriving
  with zero or insufficient remaining admission budget fails immediately with a
  structured ``PrefixWaitRefusal`` — it NEVER joins the waiter queue, NEVER
  holds a decode lane or KV reservation, and NEVER hangs. If a waiting
  follower's budget drops to zero before completion or promotion, it likewise
  receives a structured refusal cleanly.
- **Deadlock-free leader-cancel handoff:** If the leader cancels or fails
  mid-prefill, the next eligible (non-cancelled, nonzero-budget) follower is
  atomically promoted to leader on the SAME flight while all remaining
  followers stay coalesced behind the new leader.
- **Lock-free completion delivery:** Follower notifications, condition signals,
  and callbacks are delivered strictly outside the coordinator lock.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from ..engine.contracts import (
    BANK_SCHEMA_VERSION,
    ComputeMode,
    ExecutionProfile,
    KvLayout,
    parse_compute_mode,
    parse_kv_layout,
)
from .cow_prefix import (
    CowPrefixStore,
    ImmutablePrefixCheckpoint,
    PrefixIdentityKey,
    PrefixLease,
    compute_token_prefix_hash,
)


class PrefixWaitRole(StrEnum):
    LEADER = "leader"
    FOLLOWER = "follower"
    CACHE_HIT = "cache_hit"
    REFUSED = "refused"


class PrefixWaitStatus(StrEnum):
    COMPLETED = "completed"
    PROMOTED_TO_LEADER = "promoted_to_leader"
    CACHE_HIT = "cache_hit"
    CANCELLED = "cancelled"
    REFUSED = "refused"
    TIMEOUT = "timeout"
    FAILED = "failed"
    MISSED_BOUNDARY = "missed_boundary"


class ZeroBudgetRefusalError(RuntimeError):
    """Structured refusal raised when a request has zero remaining admission budget."""

    def __init__(self, refusal: "PrefixWaitRefusal") -> None:
        super().__init__(
            f"prefix waiter refused request {refusal.request_id!r}: {refusal.reason} "
            f"(remaining_budget_bytes={refusal.remaining_budget_bytes}, "
            f"required_bytes={refusal.required_bytes})"
        )
        self.refusal = refusal


@dataclass(frozen=True)
class PrefixWaitKey:
    """Coalescing key strictly isolating profile digest, schema, mode, and layout."""

    token_prefix_hash: str
    execution_profile_digest: str
    bank_schema_version: int = BANK_SCHEMA_VERSION
    compute_mode: ComputeMode = ComputeMode.LOSSLESS
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR
    prefix_tokens: int = 0

    def __post_init__(self) -> None:
        if not str(self.token_prefix_hash or "").strip():
            raise ValueError("token_prefix_hash must be non-empty")
        if not str(self.execution_profile_digest or "").strip():
            raise ValueError("execution_profile_digest must be non-empty")
        if int(self.bank_schema_version) < 1:
            raise ValueError(f"bank_schema_version must be >= 1, got {self.bank_schema_version}")
        if int(self.prefix_tokens) < 0:
            raise ValueError(f"prefix_tokens must be >= 0, got {self.prefix_tokens}")
        object.__setattr__(self, "token_prefix_hash", str(self.token_prefix_hash).strip())
        object.__setattr__(
            self,
            "execution_profile_digest",
            str(self.execution_profile_digest).strip(),
        )
        object.__setattr__(self, "bank_schema_version", int(self.bank_schema_version))
        object.__setattr__(self, "compute_mode", parse_compute_mode(self.compute_mode))
        object.__setattr__(self, "kv_layout", parse_kv_layout(self.kv_layout))
        object.__setattr__(self, "prefix_tokens", int(self.prefix_tokens))

    @classmethod
    def from_identity(cls, identity: PrefixIdentityKey) -> "PrefixWaitKey":
        return cls(
            token_prefix_hash=identity.token_prefix_hash,
            execution_profile_digest=identity.execution_profile_digest,
            bank_schema_version=identity.bank_schema_version,
            compute_mode=identity.compute_mode,
            kv_layout=identity.kv_layout,
            prefix_tokens=identity.prefix_tokens,
        )

    @classmethod
    def from_execution_profile(
        cls,
        profile: ExecutionProfile,
        token_ids: Sequence[int],
        *,
        media_fingerprints: Sequence[str] = (),
        bank_schema_version: int | None = None,
    ) -> "PrefixWaitKey":
        return cls(
            token_prefix_hash=compute_token_prefix_hash(
                token_ids,
                media_fingerprints=media_fingerprints,
            ),
            execution_profile_digest=profile.profile_digest,
            bank_schema_version=(
                int(profile.schema_version)
                if bank_schema_version is None
                else int(bank_schema_version)
            ),
            compute_mode=profile.compute_mode,
            kv_layout=profile.kv_layout,
            prefix_tokens=len(token_ids),
        )

    def to_identity(self) -> PrefixIdentityKey:
        return PrefixIdentityKey(
            token_prefix_hash=self.token_prefix_hash,
            execution_profile_digest=self.execution_profile_digest,
            bank_schema_version=self.bank_schema_version,
            compute_mode=self.compute_mode,
            kv_layout=self.kv_layout,
            prefix_tokens=self.prefix_tokens,
        )

    def flight_key(self) -> tuple[str, str, int, ComputeMode, KvLayout]:
        """Exact in-flight coalescing key (never wildcards profile, mode, layout, or schema)."""
        return (
            self.token_prefix_hash,
            self.execution_profile_digest,
            self.bank_schema_version,
            self.compute_mode,
            self.kv_layout,
        )


@dataclass(frozen=True)
class PrefixWaitRefusal:
    """Structured refusal payload when a follower/leader cannot be admitted."""

    reason: str
    request_id: str
    remaining_budget_bytes: int = 0
    required_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "request_id": self.request_id,
            "remaining_budget_bytes": int(self.remaining_budget_bytes),
            "required_bytes": int(self.required_bytes),
        }


@dataclass(frozen=True)
class PrefixWaitOutcome:
    """Terminal result delivered to a waiting follower (or immediate cache hit/refusal)."""

    status: PrefixWaitStatus
    request_id: str
    key: PrefixWaitKey
    lease: PrefixLease | None = None
    checkpoint: ImmutablePrefixCheckpoint | None = None
    promoted_ticket: "PrefixWaitTicket | None" = None
    refusal: PrefixWaitRefusal | None = None
    error: BaseException | None = None
    waited_s: float = 0.0
    matched_prefix_tokens: int = 0

    def release_lease(self) -> bool:
        if self.lease is None:
            return False
        return self.lease.release()


class PrefixWaitTicket:
    """Handle returned immediately by ``MtplxPrefixWaiter.acquire()``."""

    def __init__(
        self,
        *,
        ticket_id: int,
        request_id: str,
        slot_id: int,
        generation: int,
        key: PrefixWaitKey,
        role: PrefixWaitRole,
        cancel_event: threading.Event,
        created_s: float,
        lease: PrefixLease | None = None,
        checkpoint: ImmutablePrefixCheckpoint | None = None,
        refusal: PrefixWaitRefusal | None = None,
        flight_id: int = 0,
        required_private_bytes: int = 0,
        budget_provider: Callable[[], int] | None = None,
        on_ready: Callable[[PrefixWaitOutcome], None] | None = None,
        owner: "MtplxPrefixWaiter | None" = None,
    ) -> None:
        self.ticket_id = int(ticket_id)
        self.request_id = str(request_id)
        self.slot_id = int(slot_id)
        self.generation = int(generation)
        self.key = key
        self.role = role
        self.cancel_event = cancel_event
        self.created_s = float(created_s)
        self.lease = lease
        self.checkpoint = checkpoint
        self.refusal = refusal
        self.flight_id = int(flight_id)
        self.required_private_bytes = max(0, int(required_private_bytes))
        self._budget_provider = budget_provider
        self._on_ready = on_ready
        self._owner = owner
        self._cond = threading.Condition()
        self._outcome: PrefixWaitOutcome | None = None

        if role == PrefixWaitRole.CACHE_HIT:
            self._outcome = PrefixWaitOutcome(
                status=PrefixWaitStatus.CACHE_HIT,
                request_id=self.request_id,
                key=self.key,
                lease=lease,
                checkpoint=checkpoint or (lease.checkpoint if lease is not None else None),
                waited_s=0.0,
                matched_prefix_tokens=(
                    lease.checkpoint.prefix_tokens
                    if lease is not None
                    else (checkpoint.prefix_tokens if checkpoint is not None else key.prefix_tokens)
                ),
            )
        elif role == PrefixWaitRole.REFUSED:
            self._outcome = PrefixWaitOutcome(
                status=PrefixWaitStatus.REFUSED,
                request_id=self.request_id,
                key=self.key,
                refusal=refusal,
                waited_s=0.0,
            )

    def _deliver(self, outcome: PrefixWaitOutcome) -> bool:
        """Deliver outcome outside the coordinator lock; returns True if first delivery."""
        with self._cond:
            if self._outcome is not None:
                return False
            self._outcome = outcome
            self._cond.notify_all()
        if self._on_ready is not None:
            self._on_ready(outcome)
        return True

    def poll_outcome(self) -> PrefixWaitOutcome | None:
        """Non-blocking outcome check for cooperative single-owner scheduler loops."""
        if self._outcome is None and self.role == PrefixWaitRole.FOLLOWER and self.cancel_event.is_set():
            if self._owner is not None:
                self._owner.cancel_follower(self)
        with self._cond:
            return self._outcome

    def done(self) -> bool:
        return self.poll_outcome() is not None

    def wait(
        self,
        timeout: float | None = None,
        *,
        poll_interval_s: float = 0.01,
    ) -> PrefixWaitOutcome:
        """Wait for follower resolution, waking promptly on completion, promotion, or cancel."""
        if self.role == PrefixWaitRole.LEADER:
            raise RuntimeError("leader ticket owns the prefill; call complete_leader/cancel_leader instead of wait()")
        existing = self.poll_outcome()
        if existing is not None:
            return existing

        deadline = None if timeout is None else (time.monotonic() + max(0.0, float(timeout)))
        step = max(0.001, float(poll_interval_s))
        while True:
            if self.cancel_event.is_set():
                if self._owner is not None:
                    self._owner.cancel_follower(self)
                with self._cond:
                    if self._outcome is not None:
                        return self._outcome
                return PrefixWaitOutcome(
                    status=PrefixWaitStatus.CANCELLED,
                    request_id=self.request_id,
                    key=self.key,
                    waited_s=max(0.0, time.monotonic() - self.created_s),
                )
            with self._cond:
                if self._outcome is not None:
                    return self._outcome
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    wait_s = min(step, rem)
                else:
                    wait_s = step
                self._cond.wait(timeout=wait_s)
                if self._outcome is not None:
                    return self._outcome

        # Timed out waiting for leader: detach cleanly without holding any reservation.
        if self._owner is not None:
            return self._owner._timeout_follower(self)
        return PrefixWaitOutcome(
            status=PrefixWaitStatus.TIMEOUT,
            request_id=self.request_id,
            key=self.key,
            waited_s=max(0.0, time.monotonic() - self.created_s),
        )


@dataclass
class _PrefixFlight:
    flight_id: int
    key: PrefixWaitKey
    leader: PrefixWaitTicket
    followers: deque[PrefixWaitTicket] = field(default_factory=deque)
    started_s: float = field(default_factory=time.monotonic)


class MtplxPrefixWaiter:
    """Coalesces concurrent uncached prompt prefills behind a single leader prefill."""

    def __init__(
        self,
        *,
        cow_store: CowPrefixStore | None = None,
        max_followers_per_prefix: int = 64,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cow_store = cow_store
        self.max_followers_per_prefix = max(1, int(max_followers_per_prefix))
        self._clock = clock
        self._lock = threading.Lock()
        self._next_ticket_id = 1
        self._next_flight_id = 1
        self._flights: dict[tuple[str, str, int, ComputeMode, KvLayout], _PrefixFlight] = {}
        self._shutdown = False

        # Observability counters
        self._leaders_started = 0
        self._followers_coalesced = 0
        self._cache_hits = 0
        self._leader_promotions = 0
        self._leader_cancellations = 0
        self._follower_cancellations = 0
        self._follower_timeouts = 0
        self._zero_budget_refusals = 0
        self._insufficient_budget_refusals = 0
        self._completed_flights = 0
        self._failed_flights = 0
        self._tokens_saved_by_coalescing = 0
        self._cross_mode_separations = 0

    def _next_ticket(self) -> int:
        tid = self._next_ticket_id
        self._next_ticket_id += 1
        return tid

    def _check_budget(
        self,
        *,
        request_id: str,
        remaining_budget_bytes: int | None,
        required_private_bytes: int,
        budget_provider: Callable[[], int] | None,
    ) -> PrefixWaitRefusal | None:
        rem = budget_provider() if budget_provider is not None else remaining_budget_bytes
        if rem is None:
            return None
        rem_int = int(rem)
        req_int = max(0, int(required_private_bytes))
        if rem_int <= 0:
            return PrefixWaitRefusal(
                reason="zero_admission_budget",
                request_id=request_id,
                remaining_budget_bytes=rem_int,
                required_bytes=req_int,
            )
        if req_int > 0 and rem_int < req_int:
            return PrefixWaitRefusal(
                reason="insufficient_admission_budget",
                request_id=request_id,
                remaining_budget_bytes=rem_int,
                required_bytes=req_int,
            )
        return None

    def acquire(
        self,
        key: PrefixWaitKey,
        *,
        request_id: str,
        slot_id: int = 0,
        generation: int = 0,
        remaining_budget_bytes: int | None = None,
        required_private_bytes: int = 0,
        budget_provider: Callable[[], int] | None = None,
        cancel_event: threading.Event | None = None,
        on_ready: Callable[[PrefixWaitOutcome], None] | None = None,
        allow_create_leader: bool = True,
    ) -> PrefixWaitTicket | None:
        """Acquire prefix role: CACHE_HIT, LEADER, FOLLOWER, structured REFUSED, or None.

        When ``allow_create_leader=False``, checks cache hits and active flights
        without creating a new leader flight (returns ``None`` if no flight exists
        yet), allowing the scheduler to verify full physical admission before
        becoming leader.
        """
        ev = cancel_event if cancel_event is not None else threading.Event()
        now = self._clock()
        req_id = str(request_id)

        if ev.is_set():
            return PrefixWaitTicket(
                ticket_id=0,
                request_id=req_id,
                slot_id=slot_id,
                generation=generation,
                key=key,
                role=PrefixWaitRole.REFUSED,
                cancel_event=ev,
                created_s=now,
                refusal=PrefixWaitRefusal(
                    reason="request_cancelled",
                    request_id=req_id,
                    remaining_budget_bytes=int(remaining_budget_bytes or 0),
                    required_bytes=max(0, int(required_private_bytes)),
                ),
                owner=self,
            )

        refusal = self._check_budget(
            request_id=req_id,
            remaining_budget_bytes=remaining_budget_bytes,
            required_private_bytes=required_private_bytes,
            budget_provider=budget_provider,
        )
        if refusal is not None and allow_create_leader:
            with self._lock:
                tid = self._next_ticket()
                if refusal.reason == "zero_admission_budget":
                    self._zero_budget_refusals += 1
                else:
                    self._insufficient_budget_refusals += 1
            return PrefixWaitTicket(
                ticket_id=tid,
                request_id=req_id,
                slot_id=slot_id,
                generation=generation,
                key=key,
                role=PrefixWaitRole.REFUSED,
                cancel_event=ev,
                created_s=now,
                refusal=refusal,
                owner=self,
            )

        with self._lock:
            tid = self._next_ticket()
            if self._shutdown:
                return PrefixWaitTicket(
                    ticket_id=tid,
                    request_id=req_id,
                    slot_id=slot_id,
                    generation=generation,
                    key=key,
                    role=PrefixWaitRole.REFUSED,
                    cancel_event=ev,
                    created_s=now,
                    refusal=PrefixWaitRefusal(
                        reason="shutting_down",
                        request_id=req_id,
                    ),
                    owner=self,
                )

            # Fast path: immutable checkpoint already cached in CowPrefixStore.
            if self.cow_store is not None:
                if refusal is not None and self.cow_store.lookup(key.to_identity()) is not None:
                    if refusal.reason == "zero_admission_budget":
                        self._zero_budget_refusals += 1
                    else:
                        self._insufficient_budget_refusals += 1
                    return PrefixWaitTicket(
                        ticket_id=tid,
                        request_id=req_id,
                        slot_id=slot_id,
                        generation=generation,
                        key=key,
                        role=PrefixWaitRole.REFUSED,
                        cancel_event=ev,
                        created_s=now,
                        refusal=refusal,
                        owner=self,
                    )
                lease = self.cow_store.acquire_lease(
                    key.to_identity(),
                    slot_id=slot_id,
                    generation=generation,
                )
                if lease is not None:
                    self._cache_hits += 1
                    return PrefixWaitTicket(
                        ticket_id=tid,
                        request_id=req_id,
                        slot_id=slot_id,
                        generation=generation,
                        key=key,
                        role=PrefixWaitRole.CACHE_HIT,
                        cancel_event=ev,
                        created_s=now,
                        lease=lease,
                        checkpoint=lease.checkpoint,
                        owner=self,
                    )

            fkey = key.flight_key()
            flight = self._flights.get(fkey)
            if flight is None:
                if not allow_create_leader:
                    return None
                # Track whether a same-token-hash flight is active under another mode/profile.
                if any(k[0] == key.token_prefix_hash for k in self._flights):
                    self._cross_mode_separations += 1
                fid = self._next_flight_id
                self._next_flight_id += 1
                leader_ticket = PrefixWaitTicket(
                    ticket_id=tid,
                    request_id=req_id,
                    slot_id=slot_id,
                    generation=generation,
                    key=key,
                    role=PrefixWaitRole.LEADER,
                    cancel_event=ev,
                    created_s=now,
                    flight_id=fid,
                    required_private_bytes=required_private_bytes,
                    budget_provider=budget_provider,
                    owner=self,
                )
                self._flights[fkey] = _PrefixFlight(
                    flight_id=fid,
                    key=key,
                    leader=leader_ticket,
                    started_s=now,
                )
                self._leaders_started += 1
                return leader_ticket

            # Existing active flight: enforce zero/insufficient budget refusal for followers.
            if refusal is not None:
                if refusal.reason == "zero_admission_budget":
                    self._zero_budget_refusals += 1
                else:
                    self._insufficient_budget_refusals += 1
                return PrefixWaitTicket(
                    ticket_id=tid,
                    request_id=req_id,
                    slot_id=slot_id,
                    generation=generation,
                    key=key,
                    role=PrefixWaitRole.REFUSED,
                    cancel_event=ev,
                    created_s=now,
                    refusal=refusal,
                    owner=self,
                )

            # Existing active flight: join as follower (NO lane or KV reservation held).
            if len(flight.followers) >= self.max_followers_per_prefix:
                return PrefixWaitTicket(
                    ticket_id=tid,
                    request_id=req_id,
                    slot_id=slot_id,
                    generation=generation,
                    key=key,
                    role=PrefixWaitRole.REFUSED,
                    cancel_event=ev,
                    created_s=now,
                    refusal=PrefixWaitRefusal(
                        reason="waiter_queue_full",
                        request_id=req_id,
                        remaining_budget_bytes=int(remaining_budget_bytes or 0),
                        required_bytes=max(0, int(required_private_bytes)),
                    ),
                    owner=self,
                )

            follower_ticket = PrefixWaitTicket(
                ticket_id=tid,
                request_id=req_id,
                slot_id=slot_id,
                generation=generation,
                key=key,
                role=PrefixWaitRole.FOLLOWER,
                cancel_event=ev,
                created_s=now,
                flight_id=flight.flight_id,
                required_private_bytes=required_private_bytes,
                budget_provider=budget_provider,
                on_ready=on_ready,
                owner=self,
            )
            flight.followers.append(follower_ticket)
            self._followers_coalesced += 1
            return follower_ticket

    def flight_has_followers(self, leader_ticket: PrefixWaitTicket | None) -> bool:
        """Return True iff at least one non-cancelled follower is waiting on ``leader_ticket``."""
        if leader_ticket is None or leader_ticket.role != PrefixWaitRole.LEADER:
            return False
        with self._lock:
            fkey = leader_ticket.key.flight_key()
            flight = self._flights.get(fkey)
            if flight is None or flight.leader.ticket_id != leader_ticket.ticket_id:
                return False
            return any(not f.cancel_event.is_set() for f in flight.followers)

    def complete_leader(
        self,
        leader_ticket: PrefixWaitTicket,
        checkpoint: ImmutablePrefixCheckpoint | None = None,
        *,
        page_payloads: Sequence[Any] | None = None,
        page_size_tokens: int = 256,
        aux_snapshot: Mapping[str, Any] | None = None,
        visibility_epoch: int = 0,
        defer_coalesce_credit: bool = False,
        read_key: PrefixWaitKey | None = None,
    ) -> ImmutablePrefixCheckpoint | None:
        """Publish the completed immutable prefix checkpoint and wake coalesced followers.

        ``read_key``: what the leader read, when that is more than the start they met at.
        """
        if leader_ticket.role != PrefixWaitRole.LEADER:
            raise ValueError(f"expected LEADER ticket, got {leader_ticket.role}")

        published = checkpoint
        # Non-COW drivers (e.g. Qwen4 with enable_cow_prefix=False) pass empty
        # ``page_payloads=()`` so completing a leader flight wakes waiting
        # followers without publishing placeholder pages into ``cow_store``.
        if published is None and self.cow_store is not None and page_payloads:
            published = self.cow_store.publish(
                (read_key or leader_ticket.key).to_identity(),
                page_payloads,
                page_size_tokens=page_size_tokens,
                aux_snapshot=aux_snapshot,
                visibility_epoch=visibility_epoch,
            )

        deliveries: list[tuple[PrefixWaitTicket, PrefixWaitOutcome]] = []
        now = self._clock()
        with self._lock:
            fkey = leader_ticket.key.flight_key()
            flight = self._flights.get(fkey)
            if flight is not None and flight.leader.ticket_id == leader_ticket.ticket_id:
                del self._flights[fkey]
                self._completed_flights += 1
                followers = list(flight.followers)
                flight.followers.clear()
            else:
                followers = []

            for follower in followers:
                waited = max(0.0, now - follower.created_s)
                if follower.cancel_event.is_set():
                    self._follower_cancellations += 1
                    deliveries.append(
                        (
                            follower,
                            PrefixWaitOutcome(
                                status=PrefixWaitStatus.CANCELLED,
                                request_id=follower.request_id,
                                key=follower.key,
                                waited_s=waited,
                            ),
                        )
                    )
                    continue

                # Re-verify dynamic budget on wakeup (zero budget refuses cleanly).
                refusal = self._check_budget(
                    request_id=follower.request_id,
                    remaining_budget_bytes=None,
                    required_private_bytes=follower.required_private_bytes,
                    budget_provider=follower._budget_provider,
                )
                if refusal is not None:
                    if refusal.reason == "zero_admission_budget":
                        self._zero_budget_refusals += 1
                    else:
                        self._insufficient_budget_refusals += 1
                    deliveries.append(
                        (
                            follower,
                            PrefixWaitOutcome(
                                status=PrefixWaitStatus.REFUSED,
                                request_id=follower.request_id,
                                key=follower.key,
                                refusal=refusal,
                                waited_s=waited,
                            ),
                        )
                    )
                    continue

                if (
                    published is not None
                    and follower.key.prefix_tokens > 0
                    and published.prefix_tokens < follower.key.prefix_tokens
                ):
                    deliveries.append(
                        (
                            follower,
                            PrefixWaitOutcome(
                                status=PrefixWaitStatus.MISSED_BOUNDARY,
                                request_id=follower.request_id,
                                key=follower.key,
                                checkpoint=published,
                                waited_s=waited,
                                matched_prefix_tokens=published.prefix_tokens,
                            ),
                        )
                    )
                    continue

                lease: PrefixLease | None = None
                if published is not None and self.cow_store is not None:
                    lease = self.cow_store.acquire_lease_for_checkpoint(
                        published,
                        slot_id=follower.slot_id,
                        generation=follower.generation,
                    )
                if published is not None:
                    matched = published.prefix_tokens
                    if not defer_coalesce_credit:
                        self._tokens_saved_by_coalescing += max(0, int(matched))
                else:
                    # Non-COW completions carry no checkpoint yet; credit saved
                    # tokens only when a woken peer actually consumes shared
                    # state via ``record_coalesced_tokens``.
                    raw_matched = (
                        aux_snapshot.get("matched_prefix_tokens")
                        if isinstance(aux_snapshot, Mapping)
                        else None
                    )
                    if isinstance(raw_matched, int) and not isinstance(raw_matched, bool):
                        matched = min(follower.key.prefix_tokens, max(0, raw_matched))
                    else:
                        matched = follower.key.prefix_tokens
                deliveries.append(
                    (
                        follower,
                        PrefixWaitOutcome(
                            status=PrefixWaitStatus.COMPLETED,
                            request_id=follower.request_id,
                            key=follower.key,
                            lease=lease,
                            checkpoint=published,
                            waited_s=waited,
                            matched_prefix_tokens=matched,
                        ),
                    )
                )

        # Deliver outcomes strictly outside self._lock.
        for follower, outcome in deliveries:
            if not follower._deliver(outcome):
                outcome.release_lease()
        return published

    def cancel_leader(
        self,
        leader_ticket: PrefixWaitTicket,
        *,
        reason: str = "leader_cancelled",
    ) -> PrefixWaitTicket | None:
        """Cancel an in-flight leader and atomically promote the next eligible follower."""
        if leader_ticket.role != PrefixWaitRole.LEADER:
            return None
        return self._handoff_leader(leader_ticket, error=None, promote_next=True, cancelled=True)

    def fail_leader(
        self,
        leader_ticket: PrefixWaitTicket,
        error: BaseException,
        *,
        promote_next: bool = True,
    ) -> PrefixWaitTicket | None:
        """Fail an in-flight leader, either promoting the next eligible follower or failing all."""
        if leader_ticket.role != PrefixWaitRole.LEADER:
            return None
        return self._handoff_leader(
            leader_ticket,
            error=error,
            promote_next=promote_next,
            cancelled=False,
        )

    def _handoff_leader(
        self,
        leader_ticket: PrefixWaitTicket,
        *,
        error: BaseException | None,
        promote_next: bool,
        cancelled: bool,
    ) -> PrefixWaitTicket | None:
        deliveries: list[tuple[PrefixWaitTicket, PrefixWaitOutcome]] = []
        promoted_leader: PrefixWaitTicket | None = None
        now = self._clock()

        with self._lock:
            fkey = leader_ticket.key.flight_key()
            flight = self._flights.get(fkey)
            if flight is None or flight.leader.ticket_id != leader_ticket.ticket_id:
                return None

            if cancelled:
                self._leader_cancellations += 1
            else:
                self._failed_flights += 1

            if not promote_next:
                del self._flights[fkey]
                while flight.followers:
                    follower = flight.followers.popleft()
                    deliveries.append(
                        (
                            follower,
                            PrefixWaitOutcome(
                                status=PrefixWaitStatus.FAILED,
                                request_id=follower.request_id,
                                key=follower.key,
                                error=error,
                                waited_s=max(0.0, now - follower.created_s),
                            ),
                        )
                    )
            else:
                while flight.followers:
                    candidate = flight.followers.popleft()
                    waited = max(0.0, now - candidate.created_s)
                    if candidate.cancel_event.is_set():
                        self._follower_cancellations += 1
                        deliveries.append(
                            (
                                candidate,
                                PrefixWaitOutcome(
                                    status=PrefixWaitStatus.CANCELLED,
                                    request_id=candidate.request_id,
                                    key=candidate.key,
                                    waited_s=waited,
                                ),
                            )
                        )
                        continue
                    refusal = self._check_budget(
                        request_id=candidate.request_id,
                        remaining_budget_bytes=None,
                        required_private_bytes=candidate.required_private_bytes,
                        budget_provider=candidate._budget_provider,
                    )
                    if refusal is not None:
                        if refusal.reason == "zero_admission_budget":
                            self._zero_budget_refusals += 1
                        else:
                            self._insufficient_budget_refusals += 1
                        deliveries.append(
                            (
                                candidate,
                                PrefixWaitOutcome(
                                    status=PrefixWaitStatus.REFUSED,
                                    request_id=candidate.request_id,
                                    key=candidate.key,
                                    refusal=refusal,
                                    waited_s=waited,
                                ),
                            )
                        )
                        continue
                    # Promote this eligible follower to leader on the SAME flight!
                    new_tid = self._next_ticket()
                    promoted_leader = PrefixWaitTicket(
                        ticket_id=new_tid,
                        request_id=candidate.request_id,
                        slot_id=candidate.slot_id,
                        generation=candidate.generation,
                        key=candidate.key,
                        role=PrefixWaitRole.LEADER,
                        cancel_event=candidate.cancel_event,
                        created_s=now,
                        flight_id=flight.flight_id,
                        required_private_bytes=candidate.required_private_bytes,
                        budget_provider=candidate._budget_provider,
                        owner=self,
                    )
                    flight.leader = promoted_leader
                    self._leader_promotions += 1
                    deliveries.append(
                        (
                            candidate,
                            PrefixWaitOutcome(
                                status=PrefixWaitStatus.PROMOTED_TO_LEADER,
                                request_id=candidate.request_id,
                                key=candidate.key,
                                promoted_ticket=promoted_leader,
                                waited_s=waited,
                            ),
                        )
                    )
                    break

                if promoted_leader is None:
                    # No eligible followers remained; clean up the flight.
                    del self._flights[fkey]

        # Deliver notifications strictly outside self._lock.
        for ticket, outcome in deliveries:
            if not ticket._deliver(outcome) and outcome.promoted_ticket is not None:
                # Cancellation won between moving the flight and delivering
                # its ticket. No scheduler can ever pick that writer up.
                return self.cancel_leader(outcome.promoted_ticket)
        return promoted_leader

    def cancel_follower(self, follower_ticket: PrefixWaitTicket) -> bool:
        """Detach a cancelled follower cleanly without disrupting leader or peers."""
        if follower_ticket.role != PrefixWaitRole.FOLLOWER:
            return False
        removed = False
        now = self._clock()
        with self._lock:
            flight = self._flights.get(follower_ticket.key.flight_key())
            if flight is not None:
                kept: deque[PrefixWaitTicket] = deque()
                for item in flight.followers:
                    if item.ticket_id == follower_ticket.ticket_id:
                        removed = True
                    else:
                        kept.append(item)
                flight.followers = kept
                if removed:
                    self._follower_cancellations += 1
        if removed or follower_ticket.cancel_event.is_set():
            cancelled = follower_ticket._deliver(
                PrefixWaitOutcome(
                    status=PrefixWaitStatus.CANCELLED,
                    request_id=follower_ticket.request_id,
                    key=follower_ticket.key,
                    waited_s=max(0.0, now - follower_ticket.created_s),
                )
            )
            if not cancelled:
                # Promotion or publication already won but the scheduler
                # removed this follower before consuming its outcome.
                outcome = follower_ticket.poll_outcome()
                if outcome is not None:
                    outcome.release_lease()
                    if outcome.promoted_ticket is not None:
                        self.cancel_leader(outcome.promoted_ticket)
        return removed

    def _timeout_follower(self, follower_ticket: PrefixWaitTicket) -> PrefixWaitOutcome:
        now = self._clock()
        with self._lock:
            flight = self._flights.get(follower_ticket.key.flight_key())
            if flight is not None:
                flight.followers = deque(
                    item for item in flight.followers if item.ticket_id != follower_ticket.ticket_id
                )
            self._follower_timeouts += 1
        outcome = PrefixWaitOutcome(
            status=PrefixWaitStatus.TIMEOUT,
            request_id=follower_ticket.request_id,
            key=follower_ticket.key,
            waited_s=max(0.0, now - follower_ticket.created_s),
        )
        follower_ticket._deliver(outcome)
        return outcome

    def sweep_cancelled_followers(self) -> int:
        """Proactively detach any waiting followers whose cancel_event has fired."""
        cancelled_list: list[PrefixWaitTicket] = []
        now = self._clock()
        with self._lock:
            for flight in self._flights.values():
                kept: deque[PrefixWaitTicket] = deque()
                for item in flight.followers:
                    if item.cancel_event.is_set():
                        cancelled_list.append(item)
                    else:
                        kept.append(item)
                flight.followers = kept
            self._follower_cancellations += len(cancelled_list)
        for item in cancelled_list:
            item._deliver(
                PrefixWaitOutcome(
                    status=PrefixWaitStatus.CANCELLED,
                    request_id=item.request_id,
                    key=item.key,
                    waited_s=max(0.0, now - item.created_s),
                )
            )
        return len(cancelled_list)

    def follower_count(self, key: PrefixWaitKey) -> int:
        with self._lock:
            flight = self._flights.get(key.flight_key())
            return len(flight.followers) if flight is not None else 0

    def record_coalesced_tokens(self, tokens: int) -> None:
        """Credit actual prefix tokens reused by a woken non-COW follower."""
        n = max(0, int(tokens))
        if n > 0:
            with self._lock:
                self._tokens_saved_by_coalescing += n

    def shutdown(self) -> None:
        """Refuse all pending followers cleanly outside locks."""
        deliveries: list[tuple[PrefixWaitTicket, PrefixWaitOutcome]] = []
        now = self._clock()
        with self._lock:
            self._shutdown = True
            flights = list(self._flights.values())
            self._flights.clear()
            for flight in flights:
                for follower in flight.followers:
                    deliveries.append(
                        (
                            follower,
                            PrefixWaitOutcome(
                                status=PrefixWaitStatus.REFUSED,
                                request_id=follower.request_id,
                                key=follower.key,
                                refusal=PrefixWaitRefusal(
                                    reason="shutting_down",
                                    request_id=follower.request_id,
                                ),
                                waited_s=max(0.0, now - follower.created_s),
                            ),
                        )
                    )
        for follower, outcome in deliveries:
            follower._deliver(outcome)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            active_flights = len(self._flights)
            waiting_followers = sum(len(f.followers) for f in self._flights.values())
            return {
                "active_flights": active_flights,
                "waiting_followers": waiting_followers,
                "leaders_started": self._leaders_started,
                "followers_coalesced": self._followers_coalesced,
                "cache_hits": self._cache_hits,
                "leader_promotions": self._leader_promotions,
                "leader_cancellations": self._leader_cancellations,
                "follower_cancellations": self._follower_cancellations,
                "follower_timeouts": self._follower_timeouts,
                "zero_budget_refusals": self._zero_budget_refusals,
                "insufficient_budget_refusals": self._insufficient_budget_refusals,
                "completed_flights": self._completed_flights,
                "failed_flights": self._failed_flights,
                "tokens_saved_by_coalescing": self._tokens_saved_by_coalescing,
                "cross_mode_separations": self._cross_mode_separations,
            }


# MTPLX-native clean-room canonical symbol alias.
mtplx_prefix_waiter = MtplxPrefixWaiter


__all__ = [
    "MtplxPrefixWaiter",
    "PrefixWaitKey",
    "PrefixWaitOutcome",
    "PrefixWaitRefusal",
    "PrefixWaitRole",
    "PrefixWaitStatus",
    "PrefixWaitTicket",
    "ZeroBudgetRefusalError",
    "mtplx_prefix_waiter",
]
