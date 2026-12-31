"""Admission and memory-pressure policy for concurrent batching."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable, NamedTuple

from .state import PresetConfig, RequestPriority, RequestState, preset_config


class MemoryPressure(StrEnum):
    NORMAL = "normal"
    SOFT = "soft"
    HARD = "hard"


class AdmissionStatus(StrEnum):
    ADMIT = "admit"
    WAIT = "wait"
    REJECT = "reject"


@dataclass(frozen=True)
class AdmissionDecision:
    status: AdmissionStatus
    reason: str
    effective_max_active_requests: int
    effective_decode_batch_max: int
    effective_prefill_chunk_tokens: int
    memory_pressure: MemoryPressure

    @property
    def admitted(self) -> bool:
        return self.status == AdmissionStatus.ADMIT

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "reason": self.reason,
            "effective_max_active_requests": self.effective_max_active_requests,
            "effective_decode_batch_max": self.effective_decode_batch_max,
            "effective_prefill_chunk_tokens": self.effective_prefill_chunk_tokens,
            "memory_pressure": self.memory_pressure.value,
        }


@dataclass
class AdmissionPolicy:
    """Conservative request-admission policy for coding-agent UX."""

    preset: PresetConfig
    max_active_requests: int | None = None
    decode_batch_max: int | None = None
    prefill_chunk_tokens: int | None = None

    @classmethod
    def from_preset(cls, name: str) -> "AdmissionPolicy":
        return cls(preset=preset_config(name))

    def classify_memory(
        self,
        *,
        active_memory_bytes: int | None,
        total_memory_bytes: int | None,
    ) -> MemoryPressure:
        if not active_memory_bytes or not total_memory_bytes or total_memory_bytes <= 0:
            return MemoryPressure.NORMAL
        fraction = float(active_memory_bytes) / float(total_memory_bytes)
        if fraction >= self.preset.hard_memory_fraction:
            return MemoryPressure.HARD
        if fraction >= self.preset.soft_memory_fraction:
            return MemoryPressure.SOFT
        return MemoryPressure.NORMAL

    def effective_limits(self, pressure: MemoryPressure) -> tuple[int, int, int]:
        active = int(self.max_active_requests or self.preset.max_active_requests)
        batch = int(self.decode_batch_max or self.preset.decode_batch_max)
        chunk = int(self.prefill_chunk_tokens or self.preset.prefill_chunk_tokens)
        if pressure == MemoryPressure.HARD:
            return 1, 1, max(128, min(chunk, 512))
        if pressure == MemoryPressure.SOFT:
            return max(1, min(active, 2)), max(1, min(batch, 2)), max(256, chunk // 2)
        return max(1, active), max(1, batch), max(128, chunk)

    def decide(
        self,
        request: RequestState,
        *,
        active_count: int,
        active_memory_bytes: int | None = None,
        total_memory_bytes: int | None = None,
    ) -> AdmissionDecision:
        pressure = self.classify_memory(
            active_memory_bytes=active_memory_bytes,
            total_memory_bytes=total_memory_bytes,
        )
        max_active, max_batch, chunk = self.effective_limits(pressure)
        if pressure == MemoryPressure.HARD and request.priority < RequestPriority.FOREGROUND:
            return AdmissionDecision(
                status=AdmissionStatus.WAIT,
                reason="hard_memory_pressure",
                effective_max_active_requests=max_active,
                effective_decode_batch_max=max_batch,
                effective_prefill_chunk_tokens=chunk,
                memory_pressure=pressure,
            )
        if active_count >= max_active:
            return AdmissionDecision(
                status=AdmissionStatus.WAIT,
                reason="active_request_limit",
                effective_max_active_requests=max_active,
                effective_decode_batch_max=max_batch,
                effective_prefill_chunk_tokens=chunk,
                memory_pressure=pressure,
            )
        return AdmissionDecision(
            status=AdmissionStatus.ADMIT,
            reason="admitted",
            effective_max_active_requests=max_active,
            effective_decode_batch_max=max_batch,
            effective_prefill_chunk_tokens=chunk,
            memory_pressure=pressure,
        )


# Qwen4's batched cache has rectangular storage and ragged logical offsets.
# This is an allocation quantum, never an answer limit.
QWEN4_GROWTH_ROWS = 4096
QWEN4_SOLO_GROWTH_ROWS = 16_384
# The shortest answer a request is let in for when memory is nearly gone, as for a chat alone (_ANSWER_ROOM_FLOOR_TOKENS).
QWEN4_SHORT_ANSWER_ROWS = 1024
QWEN4_PAGED_POOL_STEP = 64
QWEN4_AR_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def qwen4_ar_bucket_lanes(n: int) -> int:
    """Compiled bucket width matching ``qwen4_mtp.ar_batch_bucket``."""
    n_i = max(1, int(n))
    for bucket in QWEN4_AR_BATCH_BUCKETS:
        if n_i <= bucket:
            return bucket
    return n_i


def qwen4_slot_native_ar_sampler_eligible(slot: Any) -> bool:
    """True when ``slot`` still has a word to write. The compiled step serves every sampler, penalty and grammar."""
    max_tok = getattr(slot, "max_tokens", None)
    if max_tok is not None:
        tok_gen = int(getattr(slot, "tokens_generated", 0) or 0)
        if int(max_tok) - tok_gen < 1:
            return False
    return True


def qwen4_paged_pool_cap(needed_pages: int, *, min_bucket: int = QWEN4_PAGED_POOL_STEP) -> int:
    """Round paged KV pool capacity up to a bounded 64-page quantum (64, 128, 192, ...).

    Shared single source of truth between ``PagedBatchedQSACache`` and
    ``Qwen4PagedCapacity`` so pool rounding can never overshoot admitted memory
    (replacing powers-of-2 doubling that blew 2,234 live pages up to 4,096).
    """
    n = max(1, int(needed_pages))
    step = max(1, int(min_bucket))
    return ((n + step - 1) // step) * step


def _pool_cap(pages: int) -> int:
    return qwen4_paged_pool_cap(pages) if pages else 0


def qwen4_capacity_rows(needed: int) -> int:
    step = QWEN4_GROWTH_ROWS
    return ((needed + step - 1) // step) * step


def qwen4_batch_rows(needed: int, reserved: int) -> int:
    """Share a physical bucket across cohort changes and compiled verification."""
    if reserved <= 0:
        return needed
    bucket = 2048 if needed <= 2048 else qwen4_capacity_rows(needed)
    return max(needed, min(reserved, bucket))


@dataclass(frozen=True)
class Qwen4BatchCapacity:
    bytes_per_row: int
    fixed_bytes: int
    budget_bytes: int
    context_rows: int
    growth_guard: Callable[[int, Any], bool] | None = None
    layers: int = 1  # a group grows and changes one layer at a time, so only one exists twice

    @classmethod
    def from_plan(
        cls, config: Any, model_config: dict, context: int, *,
        growth_guard: Callable[[int, Any], bool] | None = None,
        ar_cutoff_batch: int | None = None,
        **driver: Callable[..., Any],
    ) -> "Qwen4BatchCapacity | None":
        from ..memory_plan import (
            _qsa_geometry, _qsa_mtp_head_layers, dense_kv_bytes_per_token_from_config,
            qsa_aux_bytes_per_token_from_config,
        )

        geometry = _qsa_geometry(model_config)
        if not geometry or not config.total_kv_budget_bytes:
            return None
        # The live merged cache stores full-width keys, values and indexer
        # buffers even in S-Mode. Include three int32 image coordinates.
        draft_layers = _qsa_mtp_head_layers(model_config, has_mtp=True)
        layers = geometry[0] + draft_layers
        rate = max(
            config.kv_bytes_per_token,
            (dense_kv_bytes_per_token_from_config(model_config) or 0)
            + qsa_aux_bytes_per_token_from_config(model_config, has_mtp=True) + 12 * layers,
        )
        if context <= 0 or rate <= 0:
            return None
        ctx_rows = qwen4_capacity_rows(context + 16)
        if bool(getattr(config, "enable_cow_prefix", False)):
            page_sz = max(4, int(getattr(config, "page_size_tokens", 256) or 256))
            return Qwen4PagedCapacity(
                rate,
                config.fixed_slot_bytes,
                config.total_kv_budget_bytes,
                ctx_rows,
                growth_guard,
                layers,
                page_size_tokens=page_sz,
                draft_layers=draft_layers,
                ar_cutoff_batch=int(ar_cutoff_batch) if ar_cutoff_batch is not None else None,
                **driver,
            )
        return cls(rate, config.fixed_slot_bytes, config.total_kv_budget_bytes,
                   ctx_rows, growth_guard, layers)

    def _effective_batch_lanes(self, slots: list[Any]) -> int:
        """Physical batch lanes including compiled AR bucket padding when depth=0 can run."""
        n = len(slots)
        if n <= 1:
            return n
        # Small B=2..4 cohorts where every slot is speculative (verify_width > 1)
        # run unpadded MTP; B >= 5 or explicit AR (verify_width <= 1) can pad to
        # QWEN4_AR_BATCH_BUCKETS in _ensure_ar_padded_target.
        if n <= 4 and all(int(getattr(s, "verify_width", 1) or 1) > 1 for s in slots):
            return n
        return qwen4_ar_bucket_lanes(n)

    def reserve_rows(self, needed: int) -> int:
        return qwen4_capacity_rows(max(1, int(needed)))

    def saved_room(self, slots: list[Any]) -> int:
        """Only page pools have chats in them that left."""
        return 0

    def slot_reserved_bytes(self, slot: Any) -> int:
        return self.fixed_bytes + self.bytes_per_row * int(getattr(slot, "reserved_tokens", 0) or 0)

    def solo_rows(self, prompt: int, answer: int, held: int = 0) -> int:
        """Cover the solo owner's rows, its next growth step and any larger lease."""
        rows = qwen4_capacity_rows(prompt + answer + 16 + QWEN4_SOLO_GROWTH_ROWS)
        return max(held, min(rows, self.context_rows))

    def detach_peak(self, slots: list[Any], merged: list[Any]) -> int:
        """The old rectangle leaves layer by layer as its rows become private."""
        merged_lanes = self._effective_batch_lanes(merged)
        old = merged_lanes * max((s.reserved_tokens for s in merged), default=0)
        own = sum(s.reserved_tokens for s in merged)
        private = sum(s.reserved_tokens for s in slots) - own
        fixed_lanes = max(len(slots), merged_lanes)
        return (old + private + -(-own // self.layers)) * self.bytes_per_row + fixed_lanes * self.fixed_bytes

    def peak(
        self, slots: list[Any], *, serial: bool = False, serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        """Price the group's rows, plus the one layer that exists twice while it changes."""
        if not slots:
            return 0
        rows = [s.reserved_tokens for s in slots]
        if draining is not None:
            # Peers are compact. Only the owner may grow or publish, one layer at a time.
            live = sum(rows)
            replacement = completion = live + -(-draining.reserved_tokens // self.layers)
            fixed_lanes = len(slots)
        else:
            lanes = self._effective_batch_lanes(slots)
            longest = max(rows)
            live = lanes * longest
            replacement = live + -(-live // self.layers)
            fixed_lanes = lanes
            # The server checks real headroom at every growth boundary.
            # Without that guard pre-fund a complete answer for any owner.
            completion = 0 if self.growth_guard else sum(rows) + max(
                2 * qwen4_capacity_rows(s.prompt_len + s.max_tokens + s.verify_width) - s.reserved_tokens
                for s in slots
            )
        # Only one owner thread can replace a bank at a time. A new drain
        # waits for the solo to return. Unknown callers keep the full fence.
        if serial and not serial_rows:
            replacement += 2 * self.context_rows
        elif serial:
            replacement = max(replacement + serial_rows, live + 2 * serial_rows)
        return max(replacement, completion) * self.bytes_per_row + (fixed_lanes + int(serial)) * self.fixed_bytes

    def transition_peak(
        self,
        before_slots: list[Any],
        after_slots: list[Any],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        """Peak bytes during a cohort membership or layout transition."""
        del before_slots
        return self.peak(
            after_slots,
            serial=serial,
            serial_rows=serial_rows,
            draining=draining,
        )


class HeldPools(NamedTuple):
    """The page pools the driver holds now: their pages, and who writes where."""

    group: int = 0
    beside: int = 0  # the pool of streams that write plainly beside the drafting ones
    draft: int = 0
    streams: tuple[int, ...] = ()
    plain: tuple[int, ...] = ()
    # Only while chats that left live in them: what the first, second or third pool takes for its streams to have
    # so many pages, and whether it grows for them. For the thread that owns the pools.
    room: Callable[[int, int], tuple[int, bool]] | None = None


@dataclass(frozen=True)
class Qwen4PagedCapacity(Qwen4BatchCapacity):
    """What a group costs when its streams share one page pool.

    Two or more streams that run together keep their rows in ``PagedBatchedQSACache``: each pays
    for the pages of its own length, pages they share are paid once, and the pool changes one
    layer at a time. Plain streams beside drafting ones have a pool of their own, and so has the
    draft head's layer, for the history of every stream that drafts. On top come the immutable
    pages of ``CowPrefixStore``, one prefill handoff buffer and each lane's fixed recurrent state.
    A lone stream keeps a bank of its own, or the pool it was left in.

    What a stream reads, waits for or writes makes no difference: it pays for its rows from the
    moment it is let in. Only the driver knows more, and says it through the two callables.
    """

    page_size_tokens: int = 256
    draft_layers: int = 0
    ar_cutoff_batch: int | None = None  # a group this wide writes plainly, all in one pool
    draft_base: Callable[[Any], int] | None = None  # tokens of a stream its draft head does not hold
    held_pools: Callable[[], HeldPools] = HeldPools

    def reserve_rows(self, needed: int) -> int:
        pg = max(4, int(self.page_size_tokens))
        quantum = pg * 4
        return ((max(1, int(needed)) + quantum - 1) // quantum) * quantum

    def _slot_pages(self, slot: Any) -> tuple[set[tuple[int, int]], int, int]:
        pg = max(4, int(self.page_size_tokens))
        prompt_len = max(0, int(getattr(slot, "prompt_len", 0) or 0))
        verify_w = max(1, int(getattr(slot, "verify_width", 1) or 1))
        reserved_toks = max(
            int(getattr(slot, "reserved_tokens", 0) or 0),
            prompt_len + verify_w,
        )
        total_pages = max(1, (reserved_toks + pg - 1) // pg)
        shared_keys: set[tuple[int, int]] = set()
        if not bool(getattr(slot, "is_terminal", False)):
            cow_view = getattr(slot, "cow_view", None)
            lease = getattr(cow_view, "lease", None) if cow_view is not None else None
            if lease is not None and not getattr(lease, "released", True):
                ckpt = lease.checkpoint
                private_map = getattr(cow_view, "_private_pages", None) or {}
                cid = int(ckpt.checkpoint_id)
                for sp in ckpt.pages:
                    if (
                        int(sp.token_count) == pg
                        and int(sp.page_index) not in private_map
                        and (int(sp.page_index) + 1) * pg <= reserved_toks
                    ):
                        shared_keys.add((cid, int(sp.physical_page_id)))
            else:
                meta = getattr(slot, "metadata", None)
                pub = meta.get("_published_cow_checkpoint") if isinstance(meta, dict) else None
                pub_lease = meta.get("_published_cow_lease") if isinstance(meta, dict) else None
                lease_ok = pub_lease is None or not getattr(pub_lease, "released", True)
                if pub is not None and lease_ok:
                    cid = int(pub.checkpoint_id)
                    for sp in pub.pages:
                        if int(sp.token_count) == pg and (int(sp.page_index) + 1) * pg <= reserved_toks:
                            shared_keys.add((cid, int(sp.physical_page_id)))
        private_pages = max(1, total_pages - len(shared_keys))
        return shared_keys, private_pages, total_pages

    @staticmethod
    def _partition_ar_sampler_slots(
        slots: list[Any],
    ) -> tuple[list[Any], list[Any], list[Any]]:
        """Split ``slots`` into ``(merging_slots, eligible_slots, isolated_slots)``.

        When a cohort mixes slots with and without budget, the driver isolates the
        ineligible slots onto private ``B=1`` caches before checking AR cutoffs
        or merging. When all slots are eligible or all are ineligible, no
        sampler split occurs and ``merging_slots`` is ``slots``.
        """
        eligible: list[Any] = []
        ineligible: list[Any] = []
        for s in slots:
            if qwen4_slot_native_ar_sampler_eligible(s):
                eligible.append(s)
            else:
                ineligible.append(s)
        if eligible and ineligible:
            return eligible, eligible, ineligible
        return slots, eligible, []

    def _uses_paged_layout(self, slots: list[Any]) -> tuple[bool, set[tuple[int, int]]]:
        """Two or more streams that run together share one page pool. Also the pages they share."""
        merging_slots, _, _ = self._partition_ar_sampler_slots(slots)
        if len(merging_slots) < 2:
            return False, set()
        seen: set[tuple[int, int]] = set()
        shared: set[tuple[int, int]] = set()
        for s in merging_slots:
            keys, _, _ = self._slot_pages(s)
            shared |= keys & seen
            seen |= keys
        return True, shared

    def _pages(self, slots: list[Any]) -> int:
        """Pages that ``slots`` take in one pool."""
        if not slots:
            return 0
        _, shared_pages, private_pages = self._dedup_rows(slots)
        bpp = max(1, max(4, int(self.page_size_tokens)) // 4)
        n_pad = max(0, self._effective_batch_lanes(slots) - len(slots))
        return shared_pages + private_pages + -(-n_pad // bpp)

    def _paged_pool_cap(self, slots: list[Any]) -> int:
        """Pages of a pool that holds ``slots``, rounded as ``PagedBatchedQSACache`` rounds them."""
        return _pool_cap(self._pages(slots))

    @property
    def pool_page_bytes(self) -> int:
        """One page in every layer of the pool."""
        pg = max(4, int(self.page_size_tokens))
        return self.bytes_per_row * (self.layers - self.draft_layers) * pg // self.layers

    def _drafts(self, slots: list[Any]) -> tuple[list[int], list[int]]:
        """Tokens of draft history each of ``slots`` holds or will: those that can share the draft head's
        pool, and those that wait with their streams, because a group too wide to draft has no such pool."""
        rows = sorted((
            max(0, int(getattr(s, "reserved_tokens", 0) or 0) - (self.draft_base(s) if self.draft_base else 0))
            for s in slots if int(getattr(s, "verify_width", 1) or 1) > 1
        ), reverse=True)
        most = self.ar_cutoff_batch - 1 if self.ar_cutoff_batch and len(slots) >= self.ar_cutoff_batch else len(rows)
        return rows[:most], rows[most:]

    def pool_needs(self, slots: list[Any]) -> tuple[int, int, int]:
        """The pools ``slots`` need: the one the group writes in, the one beside it, and the draft head's."""
        return tuple(map(_pool_cap, self.pool_pages(slots)))

    def pool_pages(self, slots: list[Any]) -> tuple[int, int, int]:
        """Pages ``slots`` take in each of those pools.

        Plain streams write beside drafting ones, in a pool of their own, while at least as many draft.
        """
        merging, _, _ = self._partition_ar_sampler_slots(slots)
        there = self.held_pools().plain
        plain = {
            id(s) for s in merging
            if int(getattr(s, "verify_width", 1) or 1) <= 1 or getattr(s, "slot_id", None) in there
        }
        together = self.ar_cutoff_batch is not None and len(merging) >= self.ar_cutoff_batch
        if not there and (together or 2 * len(plain) > len(merging)):
            plain = set()
        pg = max(4, int(self.page_size_tokens))
        return (
            self._pages([s for s in merging if id(s) not in plain]),
            self._pages([s for s in merging if id(s) in plain]),
            sum(-(-rows // pg) for rows in self._drafts(merging)[0]),
        )

    def saved_room(self, slots: list[Any]) -> int:
        """Bytes a group of ``slots`` takes on top of ``peak``, because chats that left still live in its pools.

        They are no part of ``peak``: each may be dropped, and costs nothing until a stream needs its pages. Then the
        pool grows or they take rows of their own, whichever is less, so ask again once one of them was dropped.
        """
        held = self.held_pools()
        if held.room is None:
            return 0
        pages = self.pool_pages(slots)
        caps, trunk = tuple(map(_pool_cap, pages)), self.layers - self.draft_layers
        lasting = twice = 0
        for at, (now, cap, layers) in enumerate(zip(held, caps, (trunk, trunk, self.draft_layers))):
            more, grows = held.room(at, pages[at])
            lasting += layers * max(0, more - max(0, cap - now))
            if grows:
                twice = max(twice, now + more - max(caps))  # the layer that exists twice is larger than in ``peak``
        return (lasting + twice) * max(4, int(self.page_size_tokens)) * self.bytes_per_row // self.layers

    def _own_rows(self, slots: list[Any]) -> int:
        """Rows of ``slots`` in banks of their own."""
        return sum(self._slot_pages(s)[2] for s in slots) * max(4, int(self.page_size_tokens))

    def _held_rows(self, slots: list[Any]) -> tuple[int, int]:
        """Rows of one layer that ``slots`` hold in all, and those of the largest layer that may have to move.

        A pool keeps the pages of a stream that left until memory is short, and lends none to another pool.
        """
        pg = max(4, int(self.page_size_tokens))
        needs = self.pool_needs(slots)
        group, beside, draft = (max(two) * pg for two in zip(self.held_pools(), needs))
        merging, _, apart = self._partition_ar_sampler_slots(slots)
        rows = group + beside + self._own_rows(apart)
        draft += sum(self._drafts(merging)[1]) + sum(map(sum, self._drafts(apart)))
        return (self.layers - self.draft_layers) * rows + self.draft_layers * draft, max(needs) * pg

    def slot_reserved_bytes(self, slot: Any) -> int:
        pg = max(4, int(self.page_size_tokens))
        _, _, total_pages = self._slot_pages(slot)
        return self.fixed_bytes + self.bytes_per_row * total_pages * pg

    def _dedup_rows(self, slots: list[Any]) -> tuple[int, int, int]:
        pg = max(4, int(self.page_size_tokens))
        _, actually_shared = self._uses_paged_layout(slots)
        _, _, isolated_slots = self._partition_ar_sampler_slots(slots)
        isolated_ids = {id(s) for s in isolated_slots}
        private_pages = 0
        for s in slots:
            s_keys, _, total_pages = self._slot_pages(s)
            shared_here = 0 if id(s) in isolated_ids else len(s_keys & actually_shared)
            private_pages += max(1, total_pages - shared_here)
        shared_pages = len(actually_shared)
        live_rows = (shared_pages + private_pages) * pg
        return live_rows, shared_pages, private_pages

    def _in_pools(self, slots: list[Any]) -> bool:
        """Two or more that run together share a pool, and the last one of a group stays in it."""
        streams = self.held_pools().streams if self.held_pools().group else ()
        return self._uses_paged_layout(slots)[0] or any(getattr(s, "slot_id", None) in streams for s in slots)

    def detach_peak(self, slots: list[Any], merged: list[Any]) -> int:
        """The pool leaves layer by layer as its rows become private."""
        held_now = self.held_pools()
        if not self._in_pools(merged) or not (held_now.group or any(
            isinstance(getattr(s, "metadata", None), dict) and bool(s.metadata.get("_qwen4_paged_cohort"))
            for s in merged
        )):
            return Qwen4BatchCapacity.detach_peak(self, slots, merged)
        here = {id(s) for s in merged}
        parked = [s for s in slots if id(s) not in here and getattr(s, "slot_id", None) not in held_now.plain]
        own = self._own_rows(merged)
        rows = -(-(max(self._held_rows(merged)[0], self.layers * own) + own) // self.layers) + self._own_rows(parked)
        rows += self._dedup_rows(merged)[1] * max(4, int(self.page_size_tokens))
        return rows * self.bytes_per_row + max(len(slots), self._effective_batch_lanes(merged)) * self.fixed_bytes

    def peak(
        self,
        slots: list[Any],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        """What the driver holds: page pools for a group, a bank of its own for a lone stream."""
        if not slots:
            return 0
        if not self._in_pools(slots):
            return Qwen4BatchCapacity.peak(
                self, slots, serial=serial, serial_rows=serial_rows, draining=draining
            )
        pg = max(4, int(self.page_size_tokens))
        shared_pages = self._dedup_rows(slots)[1]
        if draining is not None:
            # Everybody else has rows of its own by then. The pool holds the one that goes on.
            pool = self._paged_pool_cap([draining]) * pg
            live = pool + self._own_rows([s for s in slots if s is not draining])
            replacement = completion = live + shared_pages * pg + -(-pool // self.layers)
            fixed_lanes = len(slots)
        else:
            # The pools, a second copy of the layer being replaced, the CowPrefixStore's
            # immutable pages and one active prefill/handoff buffer.
            held, largest = self._held_rows(slots)
            _, shared = self._uses_paged_layout(slots)
            handoff = max(len(self._slot_pages(s)[0] & shared) for s in slots)
            live = -(-held // self.layers)
            replacement = -(-(held + largest) // self.layers) + (shared_pages + handoff) * pg
            fixed_lanes = self._effective_batch_lanes(slots)
            completion = 0 if self.growth_guard else replacement + 2 * pg * max(
                max(0, -(-(int(s.prompt_len) + int(s.max_tokens) + int(s.verify_width)) // pg) - self._slot_pages(s)[2])
                for s in slots
            )
        if serial and not serial_rows:
            replacement += 2 * self.context_rows
        elif serial:
            replacement = max(replacement + serial_rows, live + 2 * serial_rows)
        return max(replacement, completion) * self.bytes_per_row + (fixed_lanes + int(serial)) * self.fixed_bytes

    def transition_peak(
        self,
        before_slots: list[Any],
        after_slots: list[Any],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        """A stream that joins brings a bank of its own, and the pool takes it over layer by layer."""
        prices = dict(serial=serial, serial_rows=serial_rows, draining=draining)
        after = self.peak(after_slots, **prices)
        if not before_slots or not after_slots or draining is not None:
            return after
        here = {id(s) for s in before_slots}
        joining = sum(self.slot_reserved_bytes(s) for s in after_slots if id(s) not in here)
        larger = max(0, self._held_rows(after_slots)[1] - self._held_rows(before_slots)[1])  # the first layer it takes over
        return max(after, self.peak(before_slots, **prices) + joining + larger * self.bytes_per_row // self.layers)
