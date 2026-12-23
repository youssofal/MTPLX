"""Admission and memory-pressure policy for concurrent batching."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Callable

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
    """True when ``slot`` can run in a native batched AR cohort without sampler isolation.

    Mirrors ``_Qwen4BatchedExecutionDriver._is_gpu_batched_sampleable`` plus the
    remaining-token guard so admission and pre-merge join pricing never count a
    grammar- or penalty-isolated slot toward ``ar_cutoff_batch``.
    """
    if bool(getattr(slot, "has_grammar", False)):
        return False
    meta = getattr(slot, "metadata", None)
    if isinstance(meta, Mapping):
        if meta.get("grammar") is not None:
            return False
        sampler = meta.get("sampler")
        if sampler is not None:
            if float(getattr(sampler, "presence_penalty", 0.0) or 0.0) != 0.0:
                return False
            if float(getattr(sampler, "frequency_penalty", 0.0) or 0.0) != 0.0:
                return False
            if float(getattr(sampler, "repetition_penalty", 1.0) or 1.0) != 1.0:
                return False
            if getattr(sampler, "logit_bias", ()) or ():
                return False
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
        layers = geometry[0] + _qsa_mtp_head_layers(model_config, has_mtp=True)
        rate = max(
            config.kv_bytes_per_token,
            (dense_kv_bytes_per_token_from_config(model_config) or 0)
            + qsa_aux_bytes_per_token_from_config(model_config, has_mtp=True) + 12 * layers,
        )
        if context <= 0 or rate <= 0:
            return None
        ctx_rows = qwen4_capacity_rows(context + 16)
        has_mtp_layers = _qsa_mtp_head_layers(model_config, has_mtp=True) > 0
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
                has_mtp=has_mtp_layers,
                ar_cutoff_batch=int(ar_cutoff_batch) if ar_cutoff_batch is not None else None,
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
            # Peers are compact. Only the owner may grow or publish.
            live = sum(rows)
            replacement = completion = live + draining.reserved_tokens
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


@dataclass(frozen=True)
class Qwen4PagedCapacity(Qwen4BatchCapacity):
    """Storage-matched paged COW capacity model for Qwen4 V3 batches.

    Matches physical driver allocations 1:1:
      - Whenever a cohort can build a rectangular ``BatchedQSACache`` (solo
        ``B = 1``, speculative MTP cohorts with ``verify_width > 1``, or any
        cohort with zero shared immutable pages across ``>= 2`` slots), charges
        full rectangular ``Qwen4BatchCapacity.peak(...)`` storage.
      - When a non-speculative cohort genuinely shares immutable full COW pages
        across ``>= 2`` slots inside ``PagedBatchedQSACache`` (with page-backed
        parked slots), charges unique shared pages once in the active pool,
        replacement pool + bounded growth slack, immutable ``CowPrefixStore``
        pages, one active single-slot prefill/handoff buffer, partial/private
        pages per lane, and fixed recurrent GDN/conv/PLE state per lane.
    """

    page_size_tokens: int = 256
    has_mtp: bool = False
    ar_cutoff_batch: int | None = None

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

        When a cohort mixes sampler-eligible and sampler-ineligible (e.g.
        presence/frequency penalty or grammar) slots, the driver isolates the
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
        """True iff the driver will build or retain ``PagedBatchedQSACache`` for ``slots``."""
        if len(slots) < 2:
            return False, set()
        merging_slots, eligible_slots, _isolated = self._partition_ar_sampler_slots(slots)
        if len(merging_slots) < 2:
            return False, set()
        # Speculative MTP cohorts below the AR cutoff execute on contiguous
        # BatchedQSACache unless already running paged; cohorts at/above
        # ar_cutoff_batch execute paged AR (W=1). Count ONLY sampler-eligible
        # slots (per compatible cohort_key) toward ar_cutoff_batch so an
        # isolated penalty/grammar slot can never unlock a paged AR discount.
        ar_cutoff = self.ar_cutoff_batch
        in_ar_regime = False
        if ar_cutoff is not None and eligible_slots:
            cutoff_n = max(5, int(ar_cutoff))
            by_key: dict[Any, list[Any]] = {}
            for s in eligible_slots:
                by_key.setdefault(getattr(s, "cohort_key", None), []).append(s)
            spec_groups = [
                grp
                for grp in by_key.values()
                if any(int(getattr(s, "verify_width", 1) or 1) > 1 for s in grp)
            ]
            if spec_groups:
                in_ar_regime = all(len(grp) >= cutoff_n for grp in spec_groups)
            else:
                in_ar_regime = len(eligible_slots) >= cutoff_n
        already_paged = any(
            isinstance(getattr(s, "metadata", None), dict)
            and bool(s.metadata.get("_qwen4_paged_cohort"))
            for s in merging_slots
        )
        if (
            self.has_mtp
            and not in_ar_regime
            and not already_paged
            and any(int(getattr(s, "verify_width", 1) or 1) > 1 for s in merging_slots)
        ):
            return False, set()
        key_counts: dict[tuple[int, int], int] = {}
        for s in merging_slots:
            s_keys, _, _ = self._slot_pages(s)
            for k in s_keys:
                key_counts[k] = key_counts.get(k, 0) + 1
        shared = {k for k, cnt in key_counts.items() if cnt >= 2}
        if shared:
            return True, shared
        # Keep an already-paged multi-lane cohort paged across
        # cancellations/shrinks so surviving lanes never rebuild an unfunded rectangle.
        if already_paged:
            return True, set()
        return False, set()

    def _paged_pool_cap(
        self,
        slots: list[Any],
        *,
        shared_pages: int | None = None,
        private_pages: int | None = None,
    ) -> int:
        """Exact physical pool page capacity matching ``PagedBatchedQSACache._bucket_pool_cap``."""
        if shared_pages is None or private_pages is None:
            _, shared_pages, private_pages = self._dedup_rows(slots)
        pg = max(4, int(self.page_size_tokens))
        bpp = max(1, pg // 4)
        bucket_lanes = self._effective_batch_lanes(slots)
        n_pad = max(0, bucket_lanes - len(slots))
        scratch_pages = (n_pad + bpp - 1) // bpp if n_pad > 0 else 0
        return qwen4_paged_pool_cap(shared_pages + private_pages + scratch_pages)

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

    def detach_peak(self, slots: list[Any], merged: list[Any]) -> int:
        """Old active pool/rectangle survives until extracted/parked slots settle."""
        is_paged, actually_shared = self._uses_paged_layout(merged)
        merged_is_paged = any(
            isinstance(getattr(s, "metadata", None), dict)
            and bool(s.metadata.get("_qwen4_paged_cohort"))
            for s in merged
        )
        if not is_paged or not merged_is_paged:
            return Qwen4BatchCapacity.detach_peak(self, slots, merged)
        _, shared_pages, private_pages = self._dedup_rows(merged)
        pg = max(4, int(self.page_size_tokens))
        old_pool_rows = self._paged_pool_cap(
            merged, shared_pages=shared_pages, private_pages=private_pages
        ) * pg
        parked_private_rows = sum(
            max(1, self._slot_pages(s)[2] - len(self._slot_pages(s)[0] & actually_shared)) * pg
            for s in slots
        )
        store_rows = shared_pages * pg
        fixed_lanes = max(len(slots), self._effective_batch_lanes(merged))
        return (old_pool_rows + parked_private_rows + store_rows) * self.bytes_per_row + fixed_lanes * self.fixed_bytes

    def _pre_merge_rectangular_floor(
        self,
        slots: list[Any],
        actually_shared: set[tuple[int, int]],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
        paged_new_rows: int = 0,
    ) -> int:
        """Worst-case rectangular KV + pending prefill peak before a paged merge commits.

        Until the driver physically commits a ``PagedBatchedQSACache``, any
        pairwise-non-sharing subset ``D`` of ``slots`` (``|D| >= 2``) can finish
        prefill ahead of a sharing partner and allocate a rectangular
        ``BatchedQSACache`` while ``slots \\ D`` remain active.
        """
        if draining is not None:
            return Qwen4BatchCapacity.peak(
                self, slots, serial=serial, serial_rows=serial_rows, draining=draining
            )
        unshared: list[Any] = []
        # Partition sharing slots into cliques where every pair shares >= 1 page.
        # Normal prefix checkpoints map 1:1 to checkpoint_id cliques; disjoint
        # page sets land in separate cliques so both can co-enter a rectangle.
        cliques: list[list[tuple[Any, set[tuple[int, int]]]]] = []
        for s in slots:
            eff = self._slot_pages(s)[0] & actually_shared
            if not eff:
                unshared.append(s)
                continue
            placed = False
            for grp in cliques:
                if all(eff & member_keys for _, member_keys in grp):
                    grp.append((s, eff))
                    placed = True
                    break
            if not placed:
                cliques.append([(s, eff)])

        def _row_min_key(item: tuple[Any, set[tuple[int, int]]]) -> int:
            return int(getattr(item[0], "reserved_tokens", 0) or 0)

        def _row_max_key(item: tuple[Any, set[tuple[int, int]]]) -> tuple[int, int]:
            s = item[0]
            return (
                int(getattr(s, "reserved_tokens", 0) or 0),
                int(getattr(s, "prompt_len", 0) or 0) + int(getattr(s, "max_tokens", 0) or 0),
            )

        def _completion_key(item: tuple[Any, set[tuple[int, int]]]) -> int:
            s = item[0]
            full = qwen4_capacity_rows(
                int(getattr(s, "prompt_len", 0) or 0)
                + int(getattr(s, "max_tokens", 0) or 0)
                + int(getattr(s, "verify_width", 1) or 1)
            )
            return 2 * full - int(getattr(s, "reserved_tokens", 0) or 0)

        g_mins = [min(grp, key=_row_min_key) for grp in cliques]
        g_maxs = [max(grp, key=_row_max_key) for grp in cliques]

        # Exact global optimum over choosing <= 1 representative per clique:
        # either an unshared slot anchors max_rows(D) (pick min from every clique)
        # or clique a's max slot anchors max_rows(D) (pick min from every other).
        candidates: list[list[tuple[Any, set[tuple[int, int]]]]] = []
        if unshared:
            candidates.append(list(g_mins))
        for a in range(len(cliques)):
            candidates.append(
                [g_maxs[a]] + [g_mins[i] for i in range(len(cliques)) if i != a]
            )
            if not self.growth_guard:
                g_comp = max(cliques[a], key=_completion_key)
                if g_comp[0] is not g_maxs[a][0]:
                    candidates.append(
                        [g_comp] + [g_mins[i] for i in range(len(cliques)) if i != a]
                    )

        floor = 0
        for picks in candidates:
            rect_slots: list[Any] = list(unshared)
            used_keys: set[tuple[int, int]] = set()
            for s, eff in picks:
                if not (eff & used_keys):
                    rect_slots.append(s)
                    used_keys.update(eff)
            if len(rect_slots) < 2:
                continue
            rect_ids = {id(s) for s in rect_slots}
            remaining = [s for s in slots if id(s) not in rect_ids]
            rect_live = Qwen4BatchCapacity.peak(
                self,
                rect_slots,
                serial=serial,
                serial_rows=serial_rows,
                draining=None,
            )
            rem_bytes = sum(self.slot_reserved_bytes(s) for s in remaining)
            floor = max(floor, rect_live + rem_bytes)
            if paged_new_rows > 0:
                old_rect_lanes = self._effective_batch_lanes(rect_slots)
                old_rect_rows = old_rect_lanes * max(
                    (int(getattr(s, "reserved_tokens", 0) or 0) for s in rect_slots),
                    default=0,
                )
                overlap_rows = old_rect_rows + paged_new_rows
                if serial and not serial_rows:
                    overlap_rows += 2 * self.context_rows
                elif serial:
                    overlap_rows += serial_rows
                fixed_lanes = max(self._effective_batch_lanes(slots), old_rect_lanes)
                overlap_bytes = (
                    overlap_rows * self.bytes_per_row
                    + (fixed_lanes + int(serial)) * self.fixed_bytes
                )
                floor = max(floor, overlap_bytes)
        return floor

    def peak(
        self,
        slots: list[Any],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        """Storage-matched peak: rectangular whenever BatchedQSACache can be built, honest paged otherwise."""
        if not slots:
            return 0
        is_paged, actually_shared = self._uses_paged_layout(slots)
        if not is_paged:
            rect_peak = Qwen4BatchCapacity.peak(
                self, slots, serial=serial, serial_rows=serial_rows, draining=draining
            )
            if draining is None:
                merging_slots, _, isolated_slots = self._partition_ar_sampler_slots(slots)
                if isolated_slots and len(merging_slots) >= 2:
                    split_peak = (
                        Qwen4BatchCapacity.peak(
                            self,
                            merging_slots,
                            serial=serial,
                            serial_rows=serial_rows,
                            draining=None,
                        )
                        + sum(self.slot_reserved_bytes(s) for s in isolated_slots)
                    )
                    rect_peak = max(rect_peak, split_peak)
            return rect_peak
        pg = max(4, int(self.page_size_tokens))
        live_rows, shared_pages, private_pages = self._dedup_rows(slots)
        pool_cap_pages = self._paged_pool_cap(
            slots, shared_pages=shared_pages, private_pages=private_pages
        )
        store_pages = shared_pages
        prefill_handoff_pages = max(
            (len(self._slot_pages(s)[0] & actually_shared) for s in slots),
            default=0,
        )
        paged_new_rows = (
            pool_cap_pages + store_pages + prefill_handoff_pages
        ) * pg
        if draining is not None:
            drain_pages = self._slot_pages(draining)[2]
            replacement = completion = (
                pool_cap_pages + store_pages + drain_pages
            ) * pg
            fixed_lanes = len(slots)
        else:
            # The paged pool (exact 64-page quantum incl. AR scratch), the one layer of it
            # that exists twice while it grows, the CowPrefixStore's immutable pages and
            # one active prefill/handoff buffer.
            replacement = (
                pool_cap_pages
                + -(-pool_cap_pages // self.layers)
                + store_pages
                + prefill_handoff_pages
            ) * pg
            fixed_lanes = self._effective_batch_lanes(slots)
            if self.growth_guard:
                completion = 0
            else:
                max_extra = max(
                    max(
                        0,
                        ((int(s.prompt_len) + int(s.max_tokens) + int(s.verify_width) + pg - 1) // pg)
                        - self._slot_pages(s)[2],
                    )
                    * pg
                    for s in slots
                )
                completion = replacement + 2 * max_extra
        if serial and not serial_rows:
            replacement += 2 * self.context_rows
        elif serial:
            replacement = max(replacement + serial_rows, live_rows + 2 * serial_rows)
        paged_peak = max(replacement, completion) * self.bytes_per_row + (fixed_lanes + int(serial)) * self.fixed_bytes
        already_paged = any(
            isinstance(getattr(s, "metadata", None), dict)
            and bool(s.metadata.get("_qwen4_paged_cohort"))
            for s in slots
        )
        if not already_paged:
            paged_peak = max(
                paged_peak,
                self._pre_merge_rectangular_floor(
                    slots,
                    actually_shared,
                    serial=serial,
                    serial_rows=serial_rows,
                    draining=draining,
                    paged_new_rows=paged_new_rows,
                ),
            )
        return paged_peak

    def transition_peak(
        self,
        before_slots: list[Any],
        after_slots: list[Any],
        *,
        serial: bool = False,
        serial_rows: int = 0,
        draining: Any = None,
    ) -> int:
        """Price steady-state peak plus old/new pool or layout overlap across cohort transitions."""
        after_peak = self.peak(
            after_slots,
            serial=serial,
            serial_rows=serial_rows,
            draining=draining,
        )
        if not before_slots or not after_slots or draining is not None:
            return after_peak
        was_paged, _ = self._uses_paged_layout(before_slots)
        will_be_paged, after_shared = self._uses_paged_layout(after_slots)
        pg = max(4, int(self.page_size_tokens))
        before_lanes = self._effective_batch_lanes(before_slots)
        after_lanes = self._effective_batch_lanes(after_slots)
        fixed_lanes = max(before_lanes, after_lanes)
        if was_paged and will_be_paged:
            _, old_shared, old_priv = self._dedup_rows(before_slots)
            _, new_shared, new_priv = self._dedup_rows(after_slots)
            old_cap = self._paged_pool_cap(
                before_slots, shared_pages=old_shared, private_pages=old_priv
            )
            new_cap = self._paged_pool_cap(
                after_slots, shared_pages=new_shared, private_pages=new_priv
            )
            new_handoff = max(
                (len(self._slot_pages(s)[0] & after_shared) for s in after_slots),
                default=0,
            )
            overlap_rows = (
                old_cap + new_cap + max(old_shared, new_shared) + new_handoff
            ) * pg
        elif not was_paged and will_be_paged:
            old_rows = before_lanes * max(
                (int(getattr(s, "reserved_tokens", 0) or 0) for s in before_slots),
                default=0,
            )
            _, new_shared, new_priv = self._dedup_rows(after_slots)
            new_cap = self._paged_pool_cap(
                after_slots, shared_pages=new_shared, private_pages=new_priv
            )
            new_handoff = max(
                (len(self._slot_pages(s)[0] & after_shared) for s in after_slots),
                default=0,
            )
            overlap_rows = old_rows + (new_cap + new_shared + new_handoff) * pg
        elif was_paged and not will_be_paged:
            _, old_shared, old_priv = self._dedup_rows(before_slots)
            old_cap = self._paged_pool_cap(
                before_slots, shared_pages=old_shared, private_pages=old_priv
            )
            old_rows = (old_cap + old_shared) * pg
            new_rows = after_lanes * max(
                (int(getattr(s, "reserved_tokens", 0) or 0) for s in after_slots),
                default=0,
            )
            overlap_rows = old_rows + new_rows
        else:
            return after_peak
        if serial and not serial_rows:
            overlap_rows += 2 * self.context_rows
        elif serial:
            overlap_rows += serial_rows
        overlap_bytes = (
            overlap_rows * self.bytes_per_row
            + (fixed_lanes + int(serial)) * self.fixed_bytes
        )
        return max(after_peak, overlap_bytes)
