"""Comprehensive concurrency, non-HOL scheduling, COW prefix, and prefix-waiter tests (W2-6).

Exercises:
- Planner-priced lane caps via ``memory_plan.recommended_max_lanes`` (B = 1..16).
- Exact runtime ragged batch widths B = 1, 3, 5, 8, 16 (zero fixed padding buckets).
- Row-budget microbatching (B=16 x W=16 = 256 rows -> bounded <= 64-row microbatches).
- Device-throughput-scaled CB work caps across M1 / M2 / M4 / M4 Max / M5 Max / M5 Ultra.
- Non-HOL admission bypass + chunked-prefill SRPT preemption + DRR anti-starvation
  + 4-stream worst TTFT beating the 2.9s baseline.
- Per-slot / context-local ``RoundContext`` eliminating process-wide env-var hazards
  and guaranteeing S-Mode precision depends strictly on request-local ``request_width``.
- ``mtplx_prefix_waiter`` coalescing, leader-cancel follower promotion (incl. chained
  cancellations), follower cancellation, and Astra A3 zero-budget clean refusal.
- Immutable shared prefix checkpoints + COW private tails + refcounted lease pinning
  + cross-mode (lossless vs smode_std vs smode_extreme), cross-schema, and
  same-token-different-image non-coalescing (Astra B8).
- Self-contained W2-8 ``V3ServerSchedulerAdapter`` + ``StreamHub`` non-HOL regression.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import numpy as np
import pytest

from mtplx.batching import (
    CowPrefixStore,
    CowSlotView,
    MAX_MICROBATCH_ROWS,
    MicrobatchPlan,
    MtplxPrefixWaiter,
    PrefixIdentityKey,
    PrefixIdentityMismatchError,
    PrefixWaitKey,
    PrefixWaitRole,
    PrefixWaitStatus,
    ReadOnlyPrefixPageError,
    RequestPhase,
    RequestPriority,
    RoundContext,
    V3CohortKey,
    V3ContinuousScheduler,
    V3DecodeStepResult,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
    V3ServerSchedulerAdapter,
    V3Slot,
    ZeroBudgetRefusalError,
    compute_token_prefix_hash,
    current_batch_contexts,
    current_prefill_len,
    current_request_width,
    current_round_context,
    device_work_profile_for_chip,
    mtplx_prefix_waiter,
    partition_row_microbatches,
)
from mtplx.engine.contracts import (
    BANK_SCHEMA_VERSION,
    ChipTier,
    ComputeMode,
    ExecutionProfile,
    KvLayout,
    RoundSlotInput,
    RuntimeReceipt,
    StopReason,
    StorageAdmission,
)
from mtplx.memory_plan import GIB, ModelMemoryProfile, recommended_max_lanes
from mtplx.model_scheduler import ModelWorkScheduler
from mtplx.server.inkling_streams import (
    StreamAdmissionWait,
    StreamFinish,
    StreamHub,
    StreamRound,
    current_job,
    stream_route_disabled_reason,
)


# ----------------------------------------------------------- Deterministic Clock & Fake Hooks


class VirtualClock:
    """Deterministic monotonic clock for exact latency / TTFT verification."""

    def __init__(self, start_s: float = 0.0) -> None:
        self.now_s = float(start_s)

    def __call__(self) -> float:
        return self.now_s

    def advance(self, delta_s: float) -> float:
        self.now_s += max(0.0, float(delta_s))
        return self.now_s


class DeterministicV3Hooks:
    """Pure-CPU test hooks verifying RoundContext isolation, batch widths, and timing."""

    def __init__(
        self,
        *,
        clock: VirtualClock | None = None,
        prefill_s_per_1k: float = 0.02,
        decode_s_base: float = 0.012,
        decode_s_per_slot: float = 0.001,
        emit_first_on_prefill_done: bool = False,
        tokens_per_decode_step: int = 1,
        page_size_tokens: int = 256,
        on_prefill_hook: Any = None,
        on_decode_hook: Any = None,
    ) -> None:
        self.clock = clock
        self.prefill_s_per_1k = float(prefill_s_per_1k)
        self.decode_s_base = float(decode_s_base)
        self.decode_s_per_slot = float(decode_s_per_slot)
        self.emit_first_on_prefill_done = bool(emit_first_on_prefill_done)
        self.tokens_per_decode_step = max(1, int(tokens_per_decode_step))
        self.page_size_tokens = max(1, int(page_size_tokens))
        self.on_prefill_hook = on_prefill_hook
        self.on_decode_hook = on_decode_hook

        self.prefill_calls: list[tuple[str, int, int]] = []
        self.decode_microbatches: list[dict[str, Any]] = []
        self.postcommit_calls: list[str] = []
        self.observed_round_contexts: list[RoundContext] = []

    def prefill_chunk(
        self,
        slot: V3Slot,
        *,
        token_budget: int,
        context: RoundContext,
    ) -> V3PrefillStepResult:
        # Verify context-local RoundContext matches slot exactly!
        assert current_round_context() is context
        assert current_prefill_len() == slot.prompt_len
        assert current_request_width() == token_budget
        self.observed_round_contexts.append(context)

        if self.on_prefill_hook is not None:
            self.on_prefill_hook(slot, token_budget, context)

        consumed = min(token_budget, slot.remaining_prefill_tokens)
        self.prefill_calls.append((slot.request_id, consumed, slot.prompt_tokens_done + consumed))
        if self.clock is not None:
            self.clock.advance((consumed / 1024.0) * self.prefill_s_per_1k)

        done_after = slot.prompt_tokens_done + consumed
        done_prefill = done_after >= slot.prompt_len

        payloads = None
        aux_snap = None
        if (
            slot.is_prefix_leader
            and not slot.prefix_published
            and done_after >= slot.shared_prefix_tokens
            and slot.shared_prefix_tokens > 0
        ):
            n_pages = (slot.shared_prefix_tokens + self.page_size_tokens - 1) // self.page_size_tokens
            payloads = [
                np.full((4, 8), fill_value=idx + 1, dtype=np.float32)
                for idx in range(n_pages)
            ]
            aux_snap = {
                "gdn_state": np.arange(16, dtype=np.float32),
                "conv_tail": bytearray(b"\x01\x02\x03\x04"),
            }

        return V3PrefillStepResult(
            tokens_consumed=consumed,
            done_prefill=done_prefill,
            first_token_emitted=done_prefill and self.emit_first_on_prefill_done,
            prefix_page_payloads=payloads,
            prefix_aux_snapshot=aux_snap,
        )

    def decode_microbatch(
        self,
        microbatch: MicrobatchPlan,
        *,
        contexts: tuple[RoundContext, ...],
    ) -> list[V3DecodeStepResult]:
        assert current_batch_contexts() == contexts
        assert len(contexts) == microbatch.batch_size
        assert sum(c.request_width for c in contexts) == microbatch.total_rows
        self.observed_round_contexts.extend(contexts)

        if self.on_decode_hook is not None:
            self.on_decode_hook(microbatch, contexts)

        self.decode_microbatches.append(
            {
                "batch_size": microbatch.batch_size,
                "total_rows": microbatch.total_rows,
                "row_cap": microbatch.row_budget_cap,
                "mb_index": microbatch.microbatch_index,
                "mb_count": microbatch.microbatch_count,
                "request_ids": [s.request_id for s in microbatch.slots],
                "modes": [s.compute_mode.wire_name for s in microbatch.slots],
                "widths": [s.verify_width for s in microbatch.slots],
            }
        )
        if self.clock is not None:
            self.clock.advance(self.decode_s_base + self.decode_s_per_slot * microbatch.batch_size)

        results: list[V3DecodeStepResult] = []
        for slot in microbatch.slots:
            rem = max(0, slot.max_tokens - slot.tokens_generated)
            gen = min(self.tokens_per_decode_step, rem) if slot.max_tokens > 0 else 0
            finished = (slot.tokens_generated + gen) >= slot.max_tokens
            tok_ids = tuple(1000 + slot.slot_id * 100 + slot.tokens_generated + i for i in range(gen))
            results.append(
                V3DecodeStepResult(
                    slot_id=slot.slot_id,
                    generated_tokens=gen,
                    accepted_draft_tokens=max(0, gen - 1),
                    finished=finished,
                    stop_reason=StopReason.MAX_TOKENS if finished else StopReason.NONE,
                    emitted_token_ids=tok_ids,
                )
            )
        return results

    def postcommit(self, slot: V3Slot, *, context: RoundContext) -> None:
        assert current_round_context() is context
        self.postcommit_calls.append(slot.request_id)


def _sample_qwen_profile(
    *,
    compute_mode: ComputeMode = ComputeMode.LOSSLESS,
    kv_layout: KvLayout = KvLayout.TOKEN_MAJOR,
    schema_version: int = BANK_SCHEMA_VERSION,
) -> ExecutionProfile:
    return ExecutionProfile(
        model_type="qwen3_moe",
        hidden_size=2048,
        num_layers=40,
        num_attention_layers=10,
        num_recurrent_layers=30,
        num_attention_heads=16,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=248_320,
        linear_key_heads=16,
        linear_value_heads=32,
        linear_key_dim=128,
        linear_value_dim=128,
        conv_kernel_dim=4,
        num_experts=128,
        experts_per_tok=8,
        compute_mode=compute_mode,
        kv_layout=kv_layout,
        schema_version=schema_version,
    )


def _dense_27b_memory_profile(
    *,
    weights_gib: float = 16.0,
    compute_mode: str = "lossless",
) -> ModelMemoryProfile:
    return ModelMemoryProfile(
        model_weights_bytes=int(weights_gib * GIB),
        config={
            "model_type": "qwen3_5",
            "hidden_size": 5120,
            "num_hidden_layers": 64,
            "full_attention_interval": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248_320,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "mtp_num_hidden_layers": 1,
        },
        compute_mode=compute_mode,
        kv_layout="dim_major_v" if compute_mode == "lossless" else "tiered_rot8",
        has_gdn_undo_snapshot=True,
    )


# ------------------------------------------- 1. Planner-Priced Lane Caps (B=1..16)


def test_planner_priced_lane_cap_scales_by_mac_ram_and_respects_override():
    # Light 9B-class model (~5.5 GiB weights) across RAM tiers
    small_model = ModelMemoryProfile(
        model_weights_bytes=int(5.5 * GIB),
        config={
            "model_type": "qwen3_5",
            "hidden_size": 3072,
            "num_hidden_layers": 32,
            "full_attention_interval": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 151_936,
        },
    )
    # Constrained 16 GB Mac with 32K context -> B = 1 or small cap, never 16!
    heavy_model = _dense_27b_memory_profile(weights_gib=15.5)
    cfg_24g = V3SchedulerConfig.from_memory_plan(
        ram_gb=24,
        model_profile=heavy_model,
        context_len=16_384,
        device_profile=device_work_profile_for_chip("m4"),
    )
    assert cfg_24g.max_lanes == 1
    assert cfg_24g.planner_recommended_lanes <= 1

    # Mid-tier 64 GB Mac -> scales cleanly above 1
    cfg_64g = V3SchedulerConfig.from_memory_plan(
        ram_gb=64,
        model_profile=heavy_model,
        context_len=16_384,
        device_profile=device_work_profile_for_chip("m4_max"),
    )
    assert 2 <= cfg_64g.max_lanes <= 16
    assert cfg_64g.max_lanes == recommended_max_lanes(64, heavy_model, 16_384)

    # High-RAM 256 GB Mac -> scales cleanly all the way to B = 16!
    cfg_256g = V3SchedulerConfig.from_memory_plan(
        ram_gb=256,
        model_profile=small_model,
        context_len=32_768,
        device_profile=device_work_profile_for_chip("m5_ultra"),
    )
    assert cfg_256g.max_lanes == 16
    assert cfg_256g.storage_admission is not None
    assert cfg_256g.storage_admission.admitted is True
    assert cfg_256g.storage_admission.granted_lanes == 16
    # Verify Contract C5 binary ABI round-trip!
    rt_c5 = StorageAdmission.from_abi(cfg_256g.storage_admission.to_abi())
    assert rt_c5.granted_lanes == 16
    assert rt_c5.bank_schema_version == BANK_SCHEMA_VERSION

    # Explicit override can ONLY lower, NEVER raise above planner cap!
    cfg_lowered = V3SchedulerConfig.from_memory_plan(
        ram_gb=256,
        model_profile=small_model,
        context_len=32_768,
        max_lanes_override=5,
    )
    assert cfg_lowered.max_lanes == 5

    cfg_cannot_raise = V3SchedulerConfig.from_memory_plan(
        ram_gb=24,
        model_profile=heavy_model,
        context_len=16_384,
        max_lanes_override=16,
    )
    assert cfg_cannot_raise.max_lanes == 1


# ------------------------------------------- 2. Ragged Runtime Widths B=1,3,5,8,16


@pytest.mark.parametrize("batch_width", [1, 3, 5, 8, 16])
def test_ragged_runtime_batch_widths_zero_fixed_padding_buckets(batch_width: int):
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock)
    cfg = V3SchedulerConfig(
        max_lanes=16,
        device_profile=device_work_profile_for_chip("m5_max"),
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    slots = []
    for i in range(batch_width):
        s = sched.submit(
            V3RequestSpec(
                request_id=f"req-{batch_width}-{i}",
                prompt_ids=[10 + i * 100 + t for t in range(128)],
                max_tokens=4,
                verify_width=4,
                seed=1000 + i,
            )
        )
        slots.append(s)

    sched.run_until_idle()

    # Exact runtime batch width B executed with ZERO padding to {1, 2, 4, 8, 16}!
    assert sched.stats.batch_histogram[batch_width] >= 1
    assert all(mb["batch_size"] <= batch_width for mb in hooks.decode_microbatches)
    # Odd widths 3 and 5 MUST NOT appear padded as 4 or 8!
    if batch_width in (3, 5):
        assert str(batch_width) in sched.snapshot()["stats"]["batch_histogram"]
        assert sched.stats.batch_histogram.get(4 if batch_width == 3 else 8, 0) == 0

    for idx, s in enumerate(slots):
        assert s.phase == RequestPhase.FINISHED
        assert s.tokens_generated == 4
        assert s.rng.seed == 1000 + idx
        assert s.rng.position == 128 + 4

    # Verify C2 RoundSlotInput ABI round-trip on observed decode contexts
    decode_ctxs = [c for c in hooks.observed_round_contexts if c.phase == "decode"]
    assert decode_ctxs
    for ctx in decode_ctxs:
        assert ctx.slot_input is not None
        assert ctx.slot_input.batch_size == ctx.batch_size
        abi = ctx.slot_input.to_abi()
        rebuilt = RoundSlotInput.from_abi(abi)
        assert rebuilt.slot_id == ctx.slot_id
        assert rebuilt.batch_size == ctx.batch_size
        assert rebuilt.width == ctx.request_width


# ------------------------------------------- 3. B=16 x W=16 = 256-Row Microbatching


def test_row_budget_microbatching_256_rows_splits_into_bounded_64_row_chunks():
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock)
    m5_max = device_work_profile_for_chip("m5_max")
    cfg = V3SchedulerConfig(
        max_lanes=16,
        max_rows_per_microbatch=MAX_MICROBATCH_ROWS,
        device_profile=m5_max,
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    # B = 16 active slots, each W = 16 -> 256 total verify rows!
    for i in range(16):
        sched.submit(
            V3RequestSpec(
                request_id=f"tree-{i:02d}",
                prompt_ids=[i * 1000 + t for t in range(64)],
                max_tokens=3,
                verify_width=16,
            )
        )

    sched.run_until_idle()

    # Must NEVER execute a microbatch > 64 rows; peak rows == 64!
    assert sched.stats.peak_microbatch_rows == 64
    assert sched.stats.microbatch_splits >= 1
    assert all(mb["total_rows"] <= 64 for mb in hooks.decode_microbatches)
    # Find the full-cohort round where all 16 slots were ready: 4 microbatches x 4 slots (64 rows each)
    full_round_mbs = [mb for mb in hooks.decode_microbatches if mb["mb_count"] == 4]
    assert len(full_round_mbs) >= 4
    first_4 = full_round_mbs[:4]
    assert sum(mb["total_rows"] for mb in first_4) == 256
    assert all(mb["batch_size"] == 4 and mb["total_rows"] == 64 for mb in first_4)
    assert sched.stats.completed == 16


def test_row_budget_microbatching_ragged_widths_and_m1_tight_cb_slice():
    m1 = device_work_profile_for_chip("m1")
    m5 = device_work_profile_for_chip("m5_max")
    cohort_key = V3CohortKey(model_id="test", execution_profile_digest="digest-a")

    # Ragged widths across 9 slots: sum = 89 rows
    widths = [16, 16, 16, 8, 4, 4, 16, 8, 1]
    slots = [
        V3Slot(
            request_id=f"r-{i}",
            prompt_ids=(1, 2, 3),
            max_tokens=8,
            verify_width=w,
            priority=RequestPriority.NORMAL,
            cohort_key=cohort_key,
            execution_profile_digest="digest-a",
            compute_mode=ComputeMode.LOSSLESS,
            kv_layout=KvLayout.TOKEN_MAJOR,
            bank_schema_version=BANK_SCHEMA_VERSION,
            rng=RoundSlotInput(slot_id=i + 1, generation=1).rng,
            cancel_event=threading.Event(),
            submitted_s=float(i),
            slot_id=i + 1,
            generation=1,
        )
        for i, w in enumerate(widths)
    ]

    m5_plans = partition_row_microbatches(slots, max_rows=64, device_profile=m5)
    assert sum(p.total_rows for p in m5_plans) == sum(widths)
    assert sum(p.batch_size for p in m5_plans) == len(slots)
    assert all(p.total_rows <= 64 for p in m5_plans)
    assert len(m5_plans) == 2  # 16+16+16+8+4+4 = 64, then 16+8+1 = 25

    # On 8-core M1 (max_decode_rows_per_cb = 16), every microbatch stays <= 16 rows!
    m1_plans = partition_row_microbatches(slots, max_rows=64, device_profile=m1)
    assert sum(p.total_rows for p in m1_plans) == sum(widths)
    assert all(p.total_rows <= 16 for p in m1_plans)
    assert len(m1_plans) > len(m5_plans)


# ------------------------------------------- 4. Device-Scaled CB Work Caps


def test_device_scaled_cb_work_caps_monotonic_across_m1_m4_m5_ultra():
    m1 = device_work_profile_for_chip("Apple M1")
    m2 = device_work_profile_for_chip("Apple M2")
    m4 = device_work_profile_for_chip("Apple M4")
    m1_max = device_work_profile_for_chip("Apple M1 Max")
    m4_max = device_work_profile_for_chip("Apple M4 Max")
    m5_max = device_work_profile_for_chip("Apple M5 Max")
    m5_ultra = device_work_profile_for_chip("Apple M5 Ultra")

    assert m1.chip_tier == ChipTier.M1_M2
    assert m4.chip_tier == ChipTier.M3_M4
    assert m5_max.chip_tier == ChipTier.M5_NAX
    assert m5_ultra.chip_tier == ChipTier.M5_NAX

    # Strictly monotonic with chip throughput — NEVER a hardcoded 250M constant!
    assert (
        m1.max_work_units_per_cb
        < m2.max_work_units_per_cb
        < m4.max_work_units_per_cb
        < m1_max.max_work_units_per_cb
        < m4_max.max_work_units_per_cb
        < m5_max.max_work_units_per_cb
        < m5_ultra.max_work_units_per_cb
    )
    assert m1.max_work_units_per_cb < 20_000_000  # 8-core M1 clear of #422 watchdog
    assert m5_ultra.die_count == 2
    assert m5_ultra.min_target_threadgroups >= 160
    assert m5_ultra.max_work_units_per_cb == 2 * m5_max.max_work_units_per_cb

    # At 64K KV depth, M1 8-core automatically shrinks prefill chunk & decode CB rows!
    m1_chunk_64k = m1.prefill_chunk_tokens_for_context(8192, kv_len=65_536)
    m5_chunk_64k = m5_max.prefill_chunk_tokens_for_context(8192, kv_len=65_536)
    ultra_chunk_64k = m5_ultra.prefill_chunk_tokens_for_context(8192, kv_len=65_536)
    assert m1_chunk_64k < m5_chunk_64k <= ultra_chunk_64k
    assert m1_chunk_64k <= 256

    assert m1.effective_decode_row_cap(max_context_tokens=65_536) <= 8
    assert m5_max.effective_decode_row_cap(max_context_tokens=65_536) == 64


# ------------------------------------------- 5. Non-HOL Preemption & Sub-Second TTFT


def test_mixed_1k_and_64k_non_hol_chunked_prefill_preemption():
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock, prefill_s_per_1k=0.04, decode_s_base=0.015)
    cfg = V3SchedulerConfig(
        max_lanes=4,
        device_profile=device_work_profile_for_chip("m5_max"),
        prefill_chunk_tokens=2048,
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    # Start huge 64K prompt first
    long_slot = sched.submit(
        V3RequestSpec(
            request_id="long-64k",
            prompt_ids=list(range(65_536)),
            max_tokens=4,
            verify_width=4,
        )
    )
    # Run 2 steps so 64K prompt is actively mid-prefill (still ~61K tokens remaining)
    sched.step()
    sched.step()
    assert long_slot.phase == RequestPhase.PREFILLING
    assert long_slot.remaining_prefill_tokens > 60_000

    # Now a short 1K interactive prompt arrives!
    short_slot = sched.submit(
        V3RequestSpec(
            request_id="short-1k",
            prompt_ids=list(range(100_000, 101_024)),
            max_tokens=4,
            verify_width=4,
        )
    )

    # Advance until short-1k emits its first token
    while short_slot.first_token_s is None:
        sched.step()

    # Short 1K MUST have preempted 64K and emitted its first token sub-second while 64K still has >50K left!
    assert sched.stats.prefill_preemptions >= 1
    assert short_slot.ttft_s is not None and short_slot.ttft_s < 0.25
    assert long_slot.remaining_prefill_tokens > 50_000

    # Both complete cleanly (DRR anti-starvation guarantees 64K finishes too!)
    sched.run_until_idle()
    assert short_slot.phase == RequestPhase.FINISHED
    assert long_slot.phase == RequestPhase.FINISHED
    assert long_slot.prompt_tokens_done == 65_536
    assert short_slot.prompt_tokens_done == 1024


def test_short_1k_subsecond_ttft_while_three_long_streams_decode():
    clock = VirtualClock()
    # Realistic M5 Max timings: 40ms per 1K prefill, 18ms decode round
    hooks = DeterministicV3Hooks(
        clock=clock,
        prefill_s_per_1k=0.04,
        decode_s_base=0.015,
        decode_s_per_slot=0.001,
    )
    cfg = V3SchedulerConfig(
        max_lanes=8,
        device_profile=device_work_profile_for_chip("m5_max"),
        prefill_chunk_tokens=2048,
        max_decode_pause_s=0.20,
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    # Bring 3 long-context streams into active decoding
    long_slots = [
        sched.submit(
            V3RequestSpec(
                request_id=f"decoder-{i}",
                prompt_ids=[i * 100_000 + t for t in range(4096)],
                max_tokens=40,
                verify_width=4,
            )
        )
        for i in range(3)
    ]
    while any(s.phase != RequestPhase.DECODE_READY for s in long_slots):
        sched.step()
    # Run 3 shared decode rounds across the 3 decoders
    for _ in range(3):
        sched.step()

    # Now a brand-new 1K interactive request arrives while all 3 streams are decoding!
    interactive = sched.submit(
        V3RequestSpec(
            request_id="interactive-1k",
            prompt_ids=[900_000 + t for t in range(1024)],
            max_tokens=5,
            verify_width=4,
        )
    )
    sched.run_until_idle()

    assert interactive.phase == RequestPhase.FINISHED
    assert interactive.ttft_s is not None
    # Sub-second TTFT (< 0.15s simulated, far beating the 2.9s 4-stream baseline!)
    assert interactive.ttft_s < 0.25
    assert sched.stats.max_decode_pause_observed_s <= 0.25
    assert all(s.phase == RequestPhase.FINISHED for s in long_slots)


def test_four_stream_shared_prefix_swarm_beats_2_9s_ttft_gate():
    clock = VirtualClock()
    # 32K repo prompt: 0.03s per 1K = 0.96s for 32K prefill once!
    # Without coalescing, 4 streams x 0.96s = 3.84s (> 2.9s);
    # With mtplx_prefix_waiter + COW, all 4 streams finish TTFT in ~1.05s (<< 2.9s)!
    hooks = DeterministicV3Hooks(
        clock=clock,
        prefill_s_per_1k=0.03,
        decode_s_base=0.015,
        decode_s_per_slot=0.001,
    )
    cfg = V3SchedulerConfig(
        max_lanes=8,
        device_profile=device_work_profile_for_chip("m5_max"),
        prefill_chunk_tokens=2048,
        enable_prefix_coalescing=True,
        enable_cow_prefix=True,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    shared_repo = list(range(32_768))
    slots = [
        sched.submit(
            V3RequestSpec(
                request_id=f"swarm-{i}",
                prompt_ids=shared_repo + [500_000 + i * 1000 + t for t in range(256)],
                shared_prefix_tokens=32_768,
                max_tokens=8,
                verify_width=4,
            )
        )
        for i in range(4)
    ]

    sched.run_until_idle()

    ttfts = [s.ttft_s for s in slots]
    assert all(t is not None for t in ttfts)
    worst_ttft = max(t for t in ttfts if t is not None)
    assert worst_ttft < 1.5  # Decisively beats the 2.9s 4-stream TTFT bar!
    # Verify 3 followers skipped 32,768 tokens each!
    assert sched.prefix_waiter.stats()["leaders_started"] == 1
    assert sched.prefix_waiter.stats()["followers_coalesced"] == 3
    assert sched.stats.prefix_restored_tokens == 3 * 32_768
    assert sched.cow_store.stats()["active_leases"] == 0  # Zero leaked leases!


def test_non_hol_memory_admission_bypass_and_anti_starvation():
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock)
    # Budget = 1000 bytes; holder takes 600, huge needs 800 (won't fit yet),
    # small needs 300 (DOES fit alongside holder!).
    cfg = V3SchedulerConfig(
        max_lanes=4,
        total_kv_budget_bytes=1000,
        enable_prefix_coalescing=False,
        max_hol_bypass_count=3,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    holder = sched.submit(
        V3RequestSpec(
            request_id="holder",
            prompt_ids=[1, 2, 3, 4],
            max_tokens=10,
            explicit_memory_bytes=600,
        )
    )
    huge = sched.submit(
        V3RequestSpec(
            request_id="huge",
            prompt_ids=[10, 20, 30, 40],
            max_tokens=2,
            explicit_memory_bytes=800,
        )
    )
    small = sched.submit(
        V3RequestSpec(
            request_id="small",
            prompt_ids=[50, 60, 70, 80],
            max_tokens=2,
            explicit_memory_bytes=300,
        )
    )

    sched.run_until_idle()

    assert holder.phase == RequestPhase.FINISHED
    assert huge.phase == RequestPhase.FINISHED
    assert small.phase == RequestPhase.FINISHED
    # Small bypassed huge and finished BEFORE huge was even admitted!
    assert sched.stats.hol_bypasses >= 1
    assert small.finished_s is not None and huge.admitted_s is not None
    assert small.finished_s <= huge.admitted_s
    assert sched.remaining_budget_bytes() == 1000  # Zero leaked reservation bytes!


def test_inkling_stream_hub_non_hol_requeue_and_off_by_default(monkeypatch):
    # Legacy stream engine MUST remain OFF by default pending V3 TTFT gate!
    monkeypatch.delenv("MTPLX_INKLING_STREAMS", raising=False)
    off_reason = stream_route_disabled_reason()
    assert off_reason is not None and "disabled by default" in off_reason

    # Verify our StreamHub _requeue fix eliminates HOL blocking when opted in!
    model_sched = ModelWorkScheduler(name="test-non-hol-hub", idle_grace_s=0.0)
    try:
        log: list[tuple[str, str]] = []

        class _FakeStream:
            def __init__(self, name: str, left: int) -> None:
                self.name = name
                self.left = left
                self.done = left <= 0

        def run_round(streams):
            for s in streams:
                s.left -= 1
                s.done = s.left <= 0

        hub = StreamHub(scheduler=model_sched, run_round=run_round, cap=4, read_share=None)

        def make_body(name: str, left: int, *, wait_with_company: bool = False):
            def _gen():
                log.append((name, "try"))
                if wait_with_company and hub.has_company(current_job()):
                    raise StreamAdmissionWait({"reason": "needs_solo_memory"})
                log.append((name, "open"))
                s = _FakeStream(name, left)
                while not s.done:
                    yield StreamRound(s)
                yield StreamFinish(s)
                log.append((name, "done"))
                return name

            return _gen

        release = threading.Event()
        started = threading.Event()

        def hold():
            started.set()
            release.wait(5)

        model_sched.submit_foreground(hold, batch_key="test.hold")
        started.wait(5)

        f_holder = hub.submit(make_body("holder", 10), request_id="holder")
        f_big = hub.submit(make_body("big", 2, wait_with_company=True), request_id="big")
        f_small = hub.submit(make_body("small", 2), request_id="small")
        release.set()

        assert f_small.result(5) == "small"
        assert f_holder.result(5) == "holder"
        assert f_big.result(5) == "big"

        # Small opened and finished BEFORE holder finished (bypassing held big!).
        assert log.index(("small", "open")) < log.index(("holder", "done"))
        assert log.index(("small", "done")) < log.index(("big", "open"))
        assert hub.snapshot()["hol_bypasses"] >= 1
    finally:
        model_sched.shutdown(wait=True)


# ------------------------------------------- 6. Zero Env-Var Hazard & S-Mode Width Law


def test_round_context_eliminates_env_var_prefill_hazard_and_isolates_smode_width(monkeypatch):
    sentinel = "SENTINEL_UNTOUCHED"
    monkeypatch.setenv("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS", sentinel)

    env_observations: list[str | None] = []
    smode_width_observations: list[tuple[str, str, int, int, bool]] = []

    def check_prefill(slot: V3Slot, token_budget: int, ctx: RoundContext) -> None:
        env_observations.append(os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"))
        smode_width_observations.append(
            (
                slot.request_id,
                ctx.phase,
                ctx.smode_precision_width(),
                ctx.microbatch_rows,
                ctx.should_use_smode_int8_prefill(min_width=32),
            )
        )

    def check_decode(mb: MicrobatchPlan, ctxs: tuple[RoundContext, ...]) -> None:
        env_observations.append(os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS"))
        for ctx in ctxs:
            smode_width_observations.append(
                (
                    ctx.request_id,
                    ctx.phase,
                    ctx.smode_precision_width(),
                    ctx.microbatch_rows,
                    ctx.should_use_smode_int8_prefill(min_width=32),
                )
            )

    hooks = DeterministicV3Hooks(on_prefill_hook=check_prefill, on_decode_hook=check_decode)
    smode_profile = _sample_qwen_profile(
        compute_mode=ComputeMode.SMODE_STANDARD,
        kv_layout=KvLayout.TIERED_ROT8,
    )
    cfg = V3SchedulerConfig(
        max_lanes=16,
        execution_profile=smode_profile,
        device_profile=device_work_profile_for_chip("m5_max"),
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)

    # Submit 16 concurrent S-Mode requests with request-local W_i = 4 -> batch M = 64 >= 32!
    for i in range(16):
        plen = 1024 if i % 2 == 0 else 4096
        sched.submit(
            V3RequestSpec(
                request_id=f"smode-{i}",
                prompt_ids=[i * 10_000 + t for t in range(plen)],
                max_tokens=16,
                verify_width=4,
            )
        )

    sched.run_until_idle()

    # Process-wide env var was NEVER modified or cleared!
    assert env_observations and all(v == sentinel for v in env_observations)
    assert os.environ.get("MTPLX_CURRENT_PREFILL_CONTEXT_TOKENS") == sentinel

    # In S-Mode decode, even when concurrent microbatch_rows == 64 >= 32:
    # smode_precision_width() MUST be request-local (4), and INT8 activations MUST be False!
    decode_obs = [obs for obs in smode_width_observations if obs[1] == "decode"]
    assert any(obs[3] == 64 for obs in decode_obs)  # Confirm B=16 x W=4 = 64 ran!
    for _req_id, _phase, req_w, _mb_rows, allow_int8 in decode_obs:
        assert req_w == 4
        assert allow_int8 is False

    # In S-Mode prefill (request_width >= 32), INT8 prefill is enabled!
    prefill_obs = [obs for obs in smode_width_observations if obs[1] == "prefill"]
    assert prefill_obs and all(obs[4] is True for obs in prefill_obs)

    # In Lossless mode, should_use_smode_int8_prefill is ALWAYS False even in prefill!
    lossless_ctx = RoundContext(
        slot_id=1,
        generation=1,
        request_id="lossless",
        phase="prefill",
        prefill_len=2048,
        prefill_done=0,
        request_width=2048,
        compute_mode=ComputeMode.LOSSLESS,
    )
    assert lossless_ctx.should_use_smode_int8_prefill(min_width=32) is False


# ------------------------------------------- 7. Prefix-Waiter Coalescing & Leader Cancel


def test_prefix_waiter_leader_cancel_promotes_next_follower_zero_deadlock():
    store = CowPrefixStore()
    waiter = mtplx_prefix_waiter(cow_store=store)
    profile = _sample_qwen_profile()
    key = PrefixWaitKey.from_execution_profile(profile, list(range(1024)))

    t_leader = waiter.acquire(key, request_id="L1", slot_id=1, remaining_budget_bytes=10_000)
    t_f1 = waiter.acquire(key, request_id="F1", slot_id=2, remaining_budget_bytes=10_000)
    t_f2 = waiter.acquire(key, request_id="F2", slot_id=3, remaining_budget_bytes=10_000)
    t_f3 = waiter.acquire(key, request_id="F3", slot_id=4, remaining_budget_bytes=10_000)

    assert t_leader.role == PrefixWaitRole.LEADER
    assert t_f1.role == PrefixWaitRole.FOLLOWER
    assert t_f2.role == PrefixWaitRole.FOLLOWER
    assert t_f3.role == PrefixWaitRole.FOLLOWER

    outcomes: dict[str, Any] = {}

    def wait_thread(name: str, ticket: Any) -> None:
        outcomes[name] = ticket.wait(timeout=5.0)

    th_f1 = threading.Thread(target=wait_thread, args=("F1", t_f1))
    th_f2 = threading.Thread(target=wait_thread, args=("F2", t_f2))
    th_f3 = threading.Thread(target=wait_thread, args=("F3", t_f3))
    for th in (th_f1, th_f2, th_f3):
        th.start()

    # Cancel L1 -> F1 MUST promote to LEADER while F2 and F3 stay coalesced behind F1!
    promoted_1 = waiter.cancel_leader(t_leader)
    assert promoted_1 is not None and promoted_1.request_id == "F1"
    th_f1.join(timeout=3.0)
    assert not th_f1.is_alive()
    assert outcomes["F1"].status == PrefixWaitStatus.PROMOTED_TO_LEADER
    assert outcomes["F1"].promoted_ticket is promoted_1

    # Chain a SECOND leader cancellation! Cancel F1 -> F2 promotes while F3 stays waiting!
    promoted_2 = waiter.cancel_leader(promoted_1)
    assert promoted_2 is not None and promoted_2.request_id == "F2"
    th_f2.join(timeout=3.0)
    assert not th_f2.is_alive()
    assert outcomes["F2"].status == PrefixWaitStatus.PROMOTED_TO_LEADER
    assert outcomes["F2"].promoted_ticket is promoted_2

    # Now F2 completes the prefix! F3 MUST receive COMPLETED with a valid COW PrefixLease!
    pages = [np.full((2, 4), float(i), dtype=np.float32) for i in range(4)]
    ckpt = waiter.complete_leader(promoted_2, page_payloads=pages, page_size_tokens=256)
    assert ckpt is not None
    th_f3.join(timeout=3.0)
    assert not th_f3.is_alive()
    assert outcomes["F3"].status == PrefixWaitStatus.COMPLETED
    assert outcomes["F3"].lease is not None
    assert outcomes["F3"].matched_prefix_tokens == 1024
    assert ckpt.refcount == 1
    outcomes["F3"].release_lease()
    assert ckpt.refcount == 0

    st = waiter.stats()
    assert st["leader_cancellations"] == 2
    assert st["leader_promotions"] == 2
    assert st["completed_flights"] == 1
    assert st["active_flights"] == 0


def test_scheduler_mid_flight_leader_cancel_hands_off_to_follower():
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock)
    cfg = V3SchedulerConfig(
        max_lanes=4,
        prefill_chunk_tokens=512,
        enable_prefix_coalescing=True,
        enable_cow_prefix=True,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    shared = list(range(2048))
    s_leader = sched.submit(
        V3RequestSpec(request_id="L1", prompt_ids=shared + [9001, 9002], shared_prefix_tokens=2048, max_tokens=3)
    )
    s_f1 = sched.submit(
        V3RequestSpec(request_id="F1", prompt_ids=shared + [9011, 9012], shared_prefix_tokens=2048, max_tokens=3)
    )
    s_f2 = sched.submit(
        V3RequestSpec(request_id="F2", prompt_ids=shared + [9021, 9022], shared_prefix_tokens=2048, max_tokens=3)
    )

    # First step: L1 admitted as leader and prefills 1 chunk (512/2048); F1 & F2 parked as followers
    sched.step()
    assert s_leader.is_prefix_leader is True
    assert s_leader.prompt_tokens_done == 512
    assert sched.snapshot()["prefix_waiting"] == 2

    # Cancel L1 mid-prefill!
    assert sched.cancel("L1") is True
    assert s_leader.phase == RequestPhase.CANCELLED

    # Run scheduler to completion -> F1 takes over as leader, F2 coalesces behind F1, both finish!
    sched.run_until_idle()
    assert s_f1.phase == RequestPhase.FINISHED
    assert s_f2.phase == RequestPhase.FINISHED
    assert s_f1.is_prefix_leader is True
    assert s_f2.prefix_restored_tokens == 2048
    assert sched.prefix_waiter.stats()["leader_promotions"] == 1
    assert sched.cow_store.stats()["active_leases"] == 0


def test_zero_budget_follower_clean_refusal_never_hangs():
    store = CowPrefixStore()
    waiter = MtplxPrefixWaiter(cow_store=store)
    profile = _sample_qwen_profile()
    key = PrefixWaitKey.from_execution_profile(profile, list(range(512)))

    # 1. Direct zero-budget follower refusal on acquire() (Astra A3)
    leader = waiter.acquire(key, request_id="L1", remaining_budget_bytes=4096)
    assert leader.role == PrefixWaitRole.LEADER

    refused_f = waiter.acquire(key, request_id="F-zero", remaining_budget_bytes=0, required_private_bytes=128)
    assert refused_f.role == PrefixWaitRole.REFUSED
    assert refused_f.refusal is not None
    assert refused_f.refusal.reason == "zero_admission_budget"
    assert refused_f.wait(timeout=0.1).status == PrefixWaitStatus.REFUSED
    assert waiter.follower_count(key) == 0  # Never entered waiter queue!

    # 2. Follower whose budget drops to 0 before leader-cancel promotion -> refused & skipped cleanly!
    budget_state = {"f_drop": 4096, "f_ok": 4096}
    t_drop = waiter.acquire(
        key,
        request_id="F-drop",
        budget_provider=lambda: budget_state["f_drop"],
        required_private_bytes=256,
    )
    t_ok = waiter.acquire(
        key,
        request_id="F-ok",
        budget_provider=lambda: budget_state["f_ok"],
        required_private_bytes=256,
    )
    assert t_drop.role == PrefixWaitRole.FOLLOWER
    assert t_ok.role == PrefixWaitRole.FOLLOWER

    # Budget drops to 0 for F-drop right before leader cancels!
    budget_state["f_drop"] = 0
    promoted = waiter.cancel_leader(leader)
    assert promoted is not None and promoted.request_id == "F-ok"
    drop_outcome = t_drop.wait(timeout=1.0)
    assert drop_outcome.status == PrefixWaitStatus.REFUSED
    assert drop_outcome.refusal is not None
    assert drop_outcome.refusal.reason == "zero_admission_budget"
    ok_outcome = t_ok.wait(timeout=1.0)
    assert ok_outcome.status == PrefixWaitStatus.PROMOTED_TO_LEADER
    waiter.complete_leader(promoted, page_payloads=[bytes(256), bytes(256)], page_size_tokens=256)

    # 3. End-to-end scheduler test: leader consumes 100% budget -> follower sees 0 remaining budget -> clean refusal!
    hooks = DeterministicV3Hooks()
    cfg = V3SchedulerConfig(
        max_lanes=4,
        total_kv_budget_bytes=1000,
        kv_bytes_per_token=1,
        prefill_chunk_tokens=256,
        enable_prefix_coalescing=True,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    shared = list(range(512))
    s_l = sched.submit(
        V3RequestSpec(request_id="leader-full", prompt_ids=shared, max_tokens=2, explicit_memory_bytes=1000)
    )
    s_z = sched.submit(
        V3RequestSpec(request_id="follower-zero", prompt_ids=shared, max_tokens=2, explicit_memory_bytes=100)
    )
    sched.run_until_idle()

    assert s_l.phase == RequestPhase.FINISHED
    assert s_z.phase == RequestPhase.FAILED
    assert isinstance(s_z.error, ZeroBudgetRefusalError)
    assert s_z.refusal is not None and s_z.refusal.reason == "zero_admission_budget"
    assert sched.stats.zero_budget_refusals >= 1


# ------------------------------------------- 8. COW Prefix Isolation & Refcount Pinning


def test_cow_prefix_isolation_and_read_only_enforcement():
    store = CowPrefixStore(max_bytes=1024 * 1024)
    profile = _sample_qwen_profile()
    tokens = list(range(512))
    identity = PrefixIdentityKey.from_execution_profile(profile, tokens)

    # Original pages (2 pages x 256 tokens) + mutable recurrent aux state
    orig_page0 = np.arange(32, dtype=np.float32).reshape(4, 8)
    orig_page1 = np.arange(32, 64, dtype=np.float32).reshape(4, 8)
    orig_gdn = np.linspace(1.0, 16.0, 16, dtype=np.float32)

    ckpt = store.publish(
        identity,
        [orig_page0, orig_page1],
        page_size_tokens=256,
        aux_snapshot={"gdn_state": orig_gdn, "conv_tail": bytearray(b"ABCD")},
    )
    # Mutating caller's original source arrays after publish MUST NOT affect checkpoint!
    orig_page0[:] = -999.0
    orig_gdn[:] = -777.0
    assert ckpt.verify_integrity() is True

    # Direct write to SharedPrefixPage MUST raise ReadOnlyPrefixPageError!
    with pytest.raises(ReadOnlyPrefixPageError):
        ckpt.pages[0].write(b"corrupt")
    # Underlying NumPy view MUST be hardware/flag read-only!
    with pytest.raises(ValueError):
        ckpt.pages[0].read()[0, 0] = 12345.0

    # Attach Slot A and Slot B to the SAME immutable checkpoint
    lease_a = store.acquire_lease(identity, slot_id=1, generation=1)
    lease_b = store.acquire_lease(identity, slot_id=2, generation=1)
    assert lease_a is not None and lease_b is not None
    assert ckpt.refcount == 2

    view_a = CowSlotView(
        slot_id=1,
        generation=1,
        execution_profile_digest=profile.profile_digest,
        bank_schema_version=profile.schema_version,
        compute_mode=profile.compute_mode,
        kv_layout=profile.kv_layout,
        lease=lease_a,
        page_id_allocator=store.allocate_private_page_id,
    )
    view_b = CowSlotView(
        slot_id=2,
        generation=1,
        execution_profile_digest=profile.profile_digest,
        bank_schema_version=profile.schema_version,
        compute_mode=profile.compute_mode,
        kv_layout=profile.kv_layout,
        lease=lease_b,
        page_id_allocator=store.allocate_private_page_id,
    )

    # Snapshot Slot B's initial state
    b_page0_before = view_b.read_page(0).copy()
    b_page1_before = view_b.read_page(1).copy()
    b_gdn_before = view_b.aux_state["gdn_state"].copy()
    assert view_a.page_table() == view_b.page_table()

    # Mutate Slot A's shared page 1 via COW + append private tail page 2 + mutate aux_state!
    view_a.snapshot_undo()
    def _corrupt_in_place(arr: np.ndarray) -> np.ndarray:
        arr[:] = 42.0
        return arr

    view_a.write_page(1, _corrupt_in_place)
    view_a.append_tail_tokens(300)  # Creates private page 2 and page 3
    view_a.aux_state["gdn_state"][:] = 999.0
    view_a.aux_state["conv_tail"][0] = 0xFF

    assert view_a.cow_copies_performed == 1
    assert view_a.is_private_page(1) is True
    assert view_a.is_private_page(0) is False
    assert view_a.page_table()[0] == view_b.page_table()[0]  # Untouched page 0 still shared!
    assert view_a.page_table()[1] != view_b.page_table()[1]  # Page 1 COW-forked!

    # Slot B's shared prefix pages AND recurrent aux state MUST be 100% bit-identical!
    assert np.array_equal(view_b.read_page(0), b_page0_before)
    assert np.array_equal(view_b.read_page(1), b_page1_before)
    assert np.array_equal(view_b.aux_state["gdn_state"], b_gdn_before)
    assert bytes(view_b.aux_state["conv_tail"]) == b"ABCD"
    assert view_b.verify_shared_integrity() is True
    assert ckpt.verify_integrity() is True

    # Undo/rollback on Slot A restores exact pre-round tail & aux state cleanly!
    assert view_a.rollback_undo() is True
    assert view_a.total_tokens == 512
    assert np.array_equal(view_a.aux_state["gdn_state"], b_gdn_before)

    # Active leases MUST prevent eviction!
    freed_while_pinned = store.evict_unreferenced()
    assert freed_while_pinned == 0
    assert store.stats()["checkpoints"] == 1
    assert store.stats()["pinned_bytes"] == ckpt.total_bytes

    view_a.close()
    assert ckpt.refcount == 1
    assert store.evict_unreferenced() == 0

    view_b.close()
    assert ckpt.refcount == 0
    freed_after_release = store.evict_unreferenced()
    assert freed_after_release == ckpt.total_bytes
    assert store.stats()["checkpoints"] == 0


# ------------------------------------------- 9. Cross-Mode, Cross-Schema & Image Isolation


def test_cross_mode_cross_schema_and_image_pixel_prefix_non_coalescing():
    lossless_prof = _sample_qwen_profile(
        compute_mode=ComputeMode.LOSSLESS,
        kv_layout=KvLayout.DIM_MAJOR_V,
    )
    smode_std_prof = _sample_qwen_profile(
        compute_mode=ComputeMode.SMODE_STANDARD,
        kv_layout=KvLayout.TIERED_ROT8,
    )
    smode_ext_prof = _sample_qwen_profile(
        compute_mode=ComputeMode.SMODE_EXTREME,
        kv_layout=KvLayout.TIERED_ROT_K5V4,
    )
    tokens = list(range(512))

    # 1. CowPrefixStore strict isolation across compute modes & bank schema versions
    store = CowPrefixStore()
    id_lossless = PrefixIdentityKey.from_execution_profile(lossless_prof, tokens)
    id_smode_std = PrefixIdentityKey.from_execution_profile(smode_std_prof, tokens)
    id_smode_ext = PrefixIdentityKey.from_execution_profile(smode_ext_prof, tokens)
    id_legacy_v2 = PrefixIdentityKey.from_execution_profile(
        lossless_prof,
        tokens,
        bank_schema_version=2,
    )

    store.publish(id_lossless, [bytes(128), bytes(128)], page_size_tokens=256)
    assert store.lookup(id_lossless) is not None
    assert store.lookup(id_smode_std) is None
    assert store.lookup(id_smode_ext) is None
    assert store.lookup(id_legacy_v2) is None
    assert store.stats()["identity_rejections"] == 3

    # Attempting to attach a lossless lease onto an smode_std CowSlotView MUST raise!
    lease_lossless = store.acquire_lease(id_lossless, slot_id=1)
    assert lease_lossless is not None
    with pytest.raises(PrefixIdentityMismatchError):
        CowSlotView(
            slot_id=2,
            generation=1,
            execution_profile_digest=smode_std_prof.profile_digest,
            bank_schema_version=BANK_SCHEMA_VERSION,
            compute_mode=ComputeMode.SMODE_STANDARD,
            kv_layout=KvLayout.TIERED_ROT8,
            lease=lease_lossless,
        )
    lease_lossless.release()

    # 2. Same tokens + different image pixel fingerprints MUST hash distinctly & never coalesce!
    h_img_a = compute_token_prefix_hash(tokens, media_fingerprints=("sha256:image-cat",))
    h_img_b = compute_token_prefix_hash(tokens, media_fingerprints=("sha256:image-dog",))
    assert h_img_a != h_img_b

    # 3. MtplxPrefixWaiter NEVER coalesces lossless and smode_std requests on identical tokens!
    waiter = MtplxPrefixWaiter()
    k_lossless = PrefixWaitKey.from_execution_profile(lossless_prof, tokens)
    k_smode = PrefixWaitKey.from_execution_profile(smode_std_prof, tokens)
    t1 = waiter.acquire(k_lossless, request_id="lossless-req")
    t2 = waiter.acquire(k_smode, request_id="smode-req")
    assert t1.role == PrefixWaitRole.LEADER
    assert t2.role == PrefixWaitRole.LEADER
    assert waiter.stats()["followers_coalesced"] == 0
    assert waiter.stats()["cross_mode_separations"] >= 1

    # 4. V3ContinuousScheduler NEVER coalesces AND NEVER batches lossless + smode_std together!
    hooks = DeterministicV3Hooks()
    cfg = V3SchedulerConfig(max_lanes=8, enable_prefix_coalescing=True)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    s_lossless = sched.submit(
        V3RequestSpec(
            request_id="req-lossless",
            prompt_ids=tokens,
            max_tokens=3,
            execution_profile_digest=lossless_prof.profile_digest,
            compute_mode=ComputeMode.LOSSLESS,
            kv_layout=KvLayout.DIM_MAJOR_V,
        )
    )
    s_smode = sched.submit(
        V3RequestSpec(
            request_id="req-smode",
            prompt_ids=tokens,
            max_tokens=3,
            execution_profile_digest=smode_std_prof.profile_digest,
            compute_mode=ComputeMode.SMODE_STANDARD,
            kv_layout=KvLayout.TIERED_ROT8,
        )
    )
    sched.run_until_idle()
    assert s_lossless.phase == RequestPhase.FINISHED
    assert s_smode.phase == RequestPhase.FINISHED
    assert sched.prefix_waiter.stats()["leaders_started"] == 2
    assert sched.prefix_waiter.stats()["followers_coalesced"] == 0
    # Every decode microbatch must have homogeneous compute_mode (never mixed!)
    for mb in hooks.decode_microbatches:
        assert len(set(mb["modes"])) == 1


# ------------------------------------------- 10. W2-8 Adapter + Multi-Threaded Stress


def test_w2_8_server_scheduler_adapter_multithreaded_stress_and_c6_receipt():
    model_sched = ModelWorkScheduler(name="test-v3-adapter", idle_grace_s=0.0)
    try:
        hooks = DeterministicV3Hooks()
        profile = _sample_qwen_profile()
        mem_profile = _dense_27b_memory_profile(weights_gib=15.0)
        adapter = V3ServerSchedulerAdapter.from_memory_plan(
            ram_gb=256,
            model_profile=mem_profile,
            context_len=16_384,
            hooks=hooks,
            execution_profile=profile,
            device_profile=device_work_profile_for_chip("m5_max"),
            model_scheduler=model_sched,
        )
        assert adapter.max_lanes == 16

        shared_prefix = list(range(1024))
        futures: dict[str, Any] = {}
        cancel_ev = threading.Event()
        barrier = threading.Barrier(12)

        def client_thread(idx: int) -> None:
            barrier.wait(timeout=5.0)
            req_id = f"client-{idx:02d}"
            ev = cancel_ev if idx == 11 else None
            spec = V3RequestSpec(
                request_id=req_id,
                prompt_ids=(
                    shared_prefix + [50_000 + idx * 10 + t for t in range(64)]
                    if idx < 8
                    else [90_000 + idx * 100 + t for t in range(256)]
                ),
                shared_prefix_tokens=1024 if idx < 8 else None,
                max_tokens=5,
                verify_width=4,
                seed=idx,
                cancel_event=ev,
            )
            futures[req_id] = adapter.submit_request(spec)

        # Cancel client-11 immediately before barrier releases
        cancel_ev.set()
        threads = [threading.Thread(target=client_thread, args=(i,)) for i in range(12)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=10.0)

        for idx in range(11):
            slot = futures[f"client-{idx:02d}"].result(timeout=10.0)
            assert slot.phase == RequestPhase.FINISHED
            assert slot.tokens_generated == 5

        with pytest.raises(RuntimeError, match="cancelled"):
            futures["client-11"].result(timeout=5.0)

        health = adapter.health_snapshot()
        assert health["active"] == 0
        assert health["cow_prefix_store"]["active_leases"] == 0
        assert health["storage_admission"]["admitted"] is True

        # Verify Contract C6 RuntimeReceipt + ABI round-trip!
        receipt = adapter.build_runtime_receipt(engine_active=True, engine_version="0.7.0")
        assert receipt.engine_active is True
        assert receipt.total_rounds >= 1
        assert receipt.prefix_restored_tokens > 0
        rt_c6 = RuntimeReceipt.from_abi(receipt.to_abi())
        assert rt_c6.engine_active is True
        assert rt_c6.profile_digest == profile.profile_digest
        assert rt_c6.prefix_restored_tokens == receipt.prefix_restored_tokens

        adapter.shutdown()
    finally:
        model_sched.shutdown(wait=True)


def test_cow_prefix_with_mlx_arrays_cpu_stream():
    mx = pytest.importorskip("mlx.core")
    with mx.stream(mx.cpu):
        store = CowPrefixStore()
        profile = _sample_qwen_profile()
        identity = PrefixIdentityKey.from_execution_profile(profile, list(range(256)))

        k_page = mx.arange(64, dtype=mx.float32).reshape(2, 4, 8)
        v_page = mx.ones((2, 4, 8), dtype=mx.float32) * 3.0
        mx.eval(k_page, v_page)

        ckpt = store.publish(
            identity,
            [{"k": k_page, "v": v_page}],
            page_size_tokens=256,
        )
        assert ckpt.verify_integrity() is True

        lease_a = store.acquire_lease(identity, slot_id=1)
        lease_b = store.acquire_lease(identity, slot_id=2)
        assert lease_a is not None and lease_b is not None

        view_a = CowSlotView(
            slot_id=1,
            generation=1,
            execution_profile_digest=profile.profile_digest,
            lease=lease_a,
        )
        view_b = CowSlotView(
            slot_id=2,
            generation=1,
            execution_profile_digest=profile.profile_digest,
            lease=lease_b,
        )

        # Replace page 0 in Slot A with a modified MLX tensor -> Slot B MUST stay bit-identical!
        mod_k = k_page + 100.0
        mx.eval(mod_k)
        view_a.write_page(0, {"k": mod_k, "v": v_page})

        assert view_a.cow_copies_performed == 1
        b_k = view_b.read_page(0)["k"]
        assert mx.array_equal(b_k, k_page).item() is True
        assert ckpt.verify_integrity() is True
        view_a.close()
        view_b.close()
        assert ckpt.refcount == 0


def test_cow_partial_boundary_page_fork_and_promote_to_checkpoint():
    store = CowPrefixStore()
    profile = _sample_qwen_profile()
    # 300 tokens with page_size=256 -> page 0 (256 full) + page 1 (44 partial boundary)
    tokens = list(range(300))
    identity = PrefixIdentityKey.from_execution_profile(profile, tokens)
    p0 = bytearray(range(256))
    p1 = bytearray([7] * 44 + [0] * 212)
    ckpt = store.publish(identity, [p0, p1], page_size_tokens=256)

    lease_a = store.acquire_lease(identity, slot_id=1)
    lease_b = store.acquire_lease(identity, slot_id=2)
    assert lease_a is not None and lease_b is not None

    view_a = CowSlotView(
        slot_id=1,
        generation=1,
        execution_profile_digest=profile.profile_digest,
        lease=lease_a,
        page_id_allocator=store.allocate_private_page_id,
    )
    view_b = CowSlotView(
        slot_id=2,
        generation=1,
        execution_profile_digest=profile.profile_digest,
        lease=lease_b,
        page_id_allocator=store.allocate_private_page_id,
    )

    # Both append into partial boundary page 1 -> each gets its own COW fork of page 1,
    # while full page 0 stays shared!
    view_a.append_tail_tokens(20)
    view_a.read_page(1)[44:64] = bytes([0xAA] * 20)
    view_b.append_tail_tokens(30)
    view_b.read_page(1)[44:74] = bytes([0xBB] * 30)

    assert view_a.page_table()[0] == view_b.page_table()[0]
    assert view_a.page_table()[1] != view_b.page_table()[1]
    assert view_a.cow_copies_performed == 1
    assert view_b.cow_copies_performed == 1
    assert bytes(view_a.read_page(1)[44:64]) == bytes([0xAA] * 20)
    assert bytes(view_b.read_page(1)[44:74]) == bytes([0xBB] * 30)
    assert ckpt.verify_integrity() is True

    # Promote Slot A's extended 320-token state into a brand-new immutable checkpoint
    extended_ckpt = view_a.promote_to_checkpoint(
        store,
        token_ids=tokens + list(range(5000, 5020)),
        visibility_epoch=2,
    )
    assert extended_ckpt.prefix_tokens == 320
    assert extended_ckpt.verify_integrity() is True
    assert store.stats()["checkpoints"] == 2

    view_a.close()
    view_b.close()
    assert store.stats()["active_leases"] == 0


def test_prefix_leader_exception_and_follower_mid_wait_cancel_recovery():
    clock = VirtualClock()
    failed_once = {"done": False}

    def fail_first_leader(slot: V3Slot, _budget: int, _ctx: RoundContext) -> None:
        if slot.request_id == "L-fail" and not failed_once["done"]:
            failed_once["done"] = True
            raise RuntimeError("transient leader prefill failure")

    hooks = DeterministicV3Hooks(clock=clock, on_prefill_hook=fail_first_leader)
    cfg = V3SchedulerConfig(
        max_lanes=4,
        prefill_chunk_tokens=512,
        enable_prefix_coalescing=True,
        enable_cow_prefix=True,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    shared = list(range(1024))
    s_leader = sched.submit(V3RequestSpec(request_id="L-fail", prompt_ids=shared + [1], shared_prefix_tokens=1024, max_tokens=2))
    s_f1 = sched.submit(V3RequestSpec(request_id="F-cancel", prompt_ids=shared + [2], shared_prefix_tokens=1024, max_tokens=2))
    s_f2 = sched.submit(V3RequestSpec(request_id="F-promote", prompt_ids=shared + [3], shared_prefix_tokens=1024, max_tokens=2))
    s_f3 = sched.submit(V3RequestSpec(request_id="F-ride", prompt_ids=shared + [4], shared_prefix_tokens=1024, max_tokens=2))

    # Cancel F-cancel BEFORE leader fails -> leader failure must skip F-cancel and promote F-promote!
    assert sched.cancel("F-cancel") is True
    sched.run_until_idle()

    assert s_leader.phase == RequestPhase.FAILED
    assert s_f1.phase == RequestPhase.CANCELLED
    assert s_f2.phase == RequestPhase.FINISHED
    assert s_f3.phase == RequestPhase.FINISHED
    assert s_f2.is_prefix_leader is True
    assert s_f3.prefix_restored_tokens == 1024
    assert sched.cow_store.stats()["active_leases"] == 0


def test_burst_of_short_prefills_never_starves_active_decoders_past_pause_bound():
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(
        clock=clock,
        prefill_s_per_1k=0.05,  # 50ms per 1K prefill chunk
        decode_s_base=0.015,
        decode_s_per_slot=0.001,
    )
    cfg = V3SchedulerConfig(
        max_lanes=16,
        max_decode_pause_s=0.20,  # Hard 200ms decode pause bound
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    decoders = [
        sched.submit(
            V3RequestSpec(
                request_id=f"dec-{i}",
                prompt_ids=[i * 10_000 + t for t in range(512)],
                max_tokens=30,
                verify_width=4,
            )
        )
        for i in range(3)
    ]
    while any(s.phase != RequestPhase.DECODE_READY for s in decoders):
        sched.step()
    sched.step()  # Start decoding

    # Inject a sudden burst of 12 short 1K requests (600ms total prefill > 200ms pause bound!)
    for j in range(12):
        sched.submit(
            V3RequestSpec(
                request_id=f"burst-{j:02d}",
                prompt_ids=[500_000 + j * 2000 + t for t in range(1024)],
                max_tokens=4,
                verify_width=4,
            )
        )

    sched.run_until_idle()

    # Active decoders MUST have been interleaved at or right after the 200ms bound (never waiting 600ms)!
    assert sched.stats.max_decode_pause_observed_s <= 0.26
    assert sched.stats.completed == 15


def test_constrained_single_lane_mac_serializes_cleanly_at_b1():
    clock = VirtualClock()
    hooks = DeterministicV3Hooks(clock=clock)
    cfg = V3SchedulerConfig(
        max_lanes=1,
        device_profile=device_work_profile_for_chip("m1"),
        enable_prefix_coalescing=False,
    )
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks, clock=clock)

    slots = [
        sched.submit(
            V3RequestSpec(
                request_id=f"solo-{i}",
                prompt_ids=[i * 1000 + t for t in range(512)],
                max_tokens=3,
                verify_width=4,
            )
        )
        for i in range(3)
    ]
    sched.run_until_idle()

    assert all(s.phase == RequestPhase.FINISHED for s in slots)
    assert sched.stats.peak_active_lanes == 1
    assert set(sched.stats.batch_histogram.keys()) == {1}

