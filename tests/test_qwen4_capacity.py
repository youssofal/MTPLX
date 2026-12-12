"""Qwen4 admission under a long allowed answer, including real prefix pressure."""

import pytest

from mtplx.batching.admission import Qwen4BatchCapacity
from mtplx.batching.v3_scheduler import (
    RequestPhase, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig,
)
from test_w2_concurrency_scheduler import DeterministicV3Hooks


def test_pi_1m_prefix_pressure_preserves_window_and_overlaps_eight_rows():
    # A 1,580-token Pi prompt was refused with only 15,998,087,485 bytes
    # left after two reservations. The follower's suffix quote was 26,967,517,244.
    rate, fixed = 25_718, 135_362_048
    prompt, answer = 1_580, (26_967_517_244 - fixed) // rate
    budget = 69_987_104_055
    cfg = V3SchedulerConfig(
        max_lanes=8, total_kv_budget_bytes=budget, kv_bytes_per_token=rate,
        fixed_slot_bytes=fixed, enable_cow_prefix=False, prefill_chunk_tokens=512,
    )
    model = dict(model_type="qwen4_moe", num_hidden_layers=40, full_attention_interval=4,
                 num_key_value_heads=2, head_dim=256, indexer_n_heads=4, indexer_head_dim=128)
    hooks = DeterministicV3Hooks()
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity.from_plan(cfg, model, 1_048_576)
    assert sched.qwen4_capacity.bytes_per_row > rate
    slots = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[1] * prompt, max_tokens=answer, verify_width=4,
    )) for i in range(8)]
    for _ in range(50):
        sched.step()
        if all(s.tokens_generated for s in slots):
            break
    assert all(s.max_tokens == answer and s.tokens_generated > 0 for s in slots)
    assert hooks.decode_microbatches[-1]["batch_size"] == 8
    assert sched.stats.refused == 0 and sched.remaining_budget_bytes() > 0
    for s in slots:
        sched.cancel(s.request_id)
    sched.run_until_idle()
    assert sched.remaining_budget_bytes() == budget
    impossible = sched.submit(V3RequestSpec(
        request_id="impossible", prompt_ids=[1], max_tokens=budget // rate + 1,
    ))
    sched.step()
    assert impossible.phase == RequestPhase.FAILED and impossible.admitted_s is None


def test_suspended_owner_holds_headroom_until_it_returns():
    hooks = DeterministicV3Hooks()
    hooks.suspended_solo = True
    cfg = V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=25_000, kv_bytes_per_token=1,
                            enable_cow_prefix=False, enable_prefix_coalescing=False)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, 25_000, 8192)
    waiting = sched.submit(V3RequestSpec(request_id="large", prompt_ids=[3] * 6000, max_tokens=8))
    small = sched.submit(V3RequestSpec(request_id="small", prompt_ids=[1], max_tokens=2))
    sched.step()
    assert waiting.phase == RequestPhase.QUEUED and small.admitted_s is not None
    sched.step()
    assert waiting.admission_waits == 1
    hooks.suspended_solo = False
    sched.run_until_idle()
    assert waiting.tokens_generated == 8 and sched.remaining_budget_bytes() == 25_000


@pytest.mark.parametrize("budget,cancel", [(25_000, False), (25_000, True), (50_000, False)])
def test_grow_before_verify_or_pause_at_a_committed_boundary(budget, cancel):
    cfg = V3SchedulerConfig(
        max_lanes=3, total_kv_budget_bytes=budget, kv_bytes_per_token=1,
        enable_prefix_coalescing=False, enable_cow_prefix=False,
    )
    hooks = DeterministicV3Hooks(tokens_per_decode_step=4)
    sched = V3ContinuousScheduler(config=cfg, hooks=hooks)
    sched.qwen4_capacity = Qwen4BatchCapacity(1, 0, budget, 8192)
    slots = [sched.submit(V3RequestSpec(
        request_id=str(i), prompt_ids=[i] * 4089, max_tokens=32, verify_width=4,
    )) for i in range(3)]

    def check(mb, _contexts):
        assert all(s.total_context_tokens + s.verify_width <= s.reserved_tokens for s in mb.slots)
        assert 0 <= sched.snapshot()["reserved_bytes"] <= budget

    hooks.on_decode_hook = check
    for _ in range(100):
        if not sched.has_pending_work():
            break
        assert sched.step()
        if cancel and sched._draining is not None and not any(s.cancel_event.is_set() for s in slots):
            sched.cancel(sched._draining.request_id)
    assert not sched.has_pending_work()
    assert sum(s.phase == RequestPhase.CANCELLED for s in slots) == int(cancel)
    assert all(s.tokens_generated == 32 or s.phase == RequestPhase.CANCELLED for s in slots)
    assert any(s.metadata.get("v3_capacity_drain") for s in slots) == (budget == 25_000)
    assert sched.remaining_budget_bytes() == budget
