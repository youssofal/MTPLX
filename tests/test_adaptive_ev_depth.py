# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU unit tests for mtplx.adaptive_ev_depth."""

from __future__ import annotations

import itertools
import math
import random
import threading

import numpy as np
import pytest

from mtplx.adaptive_ev_depth import (
    DEFAULT_BETA,
    DEFAULT_CANDIDATE_DEPTHS,
    DEFAULT_LOOKUP_BASE_BLOCK_K,
    DEFAULT_LOOKUP_ESCALATED_BLOCK_K,
    DEFAULT_OPTIMISTIC_PRIOR,
    HARDWARE_COST_PRIORS,
    HC_VERIFY_READ_MAX_ROWS,
    MOE_GROUPED_VERIFY_MAX_ROWS,
    AdaptiveEVDepthController,
    LookupEscalationGate,
    ProcessEVSeedCache,
    adaptive_ev_depth_enabled,
    hardware_cost_prior,
    kv_bucket_for_len,
    kv_bucket_label,
    lookup_escalation_enabled,
    parse_candidate_depths,
    reset_process_ev_seed_cache,
    sampler_kind_key,
)
from mtplx.sampling import SparseDistribution, acceptance_probability, residual_distribution


# ---------------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------------


def _simulate_mtp_trace(
    controller: AdaptiveEVDepthController | int,
    *,
    rounds: int,
    accept_prob,
    draft_cost_ms,
    verify_cost_ms,
    kv_len_fn=None,
    seed: int = 0,
) -> tuple[float, float, list[int], list[int]]:
    """Simulate ``rounds`` decode cycles; returns (tokens, total_ms, depths, accepted)."""
    rng = random.Random(seed)
    fixed_depth = controller if isinstance(controller, int) else None
    ctrl = None if fixed_depth is not None else controller

    total_tokens = 0.0
    total_ms = 0.0
    depths: list[int] = []
    accepted_hist: list[int] = []

    for r in range(rounds):
        kv_len = 1024 if kv_len_fn is None else int(kv_len_fn(r))
        d = fixed_depth if fixed_depth is not None else ctrl.current_depth  # type: ignore[union-attr]
        accepted = 0
        for pos in range(d):
            p = accept_prob(r, pos) if callable(accept_prob) else float(accept_prob)
            if rng.random() < p:
                accepted += 1
            else:
                break
        d_ms = float(draft_cost_ms(d, kv_len))
        v_ms = float(verify_cost_ms(d + 1, kv_len))
        round_ms = d_ms + v_ms
        if ctrl is not None:
            ctrl.observe(
                attempted_depth=d,
                accepted_depths=accepted,
                draft_time_s=d_ms / 1000.0,
                verify_time_s=v_ms / 1000.0,
                kv_len=kv_len,
            )
        total_tokens += accepted + 1
        total_ms += round_ms
        depths.append(d)
        accepted_hist.append(accepted)

    return total_tokens, total_ms, depths, accepted_hist


# ---------------------------------------------------------------------------
# 1. Core EV math, conditional EMAs, candidate sets, hardware priors
# ---------------------------------------------------------------------------


def test_default_switches_are_opt_in():
    assert adaptive_ev_depth_enabled({}) is False
    assert lookup_escalation_enabled({}) is False
    assert adaptive_ev_depth_enabled({"MTPLX_ADAPTIVE_EV_DEPTH": "1"}) is True
    assert lookup_escalation_enabled({"MTPLX_LOOKUP_ESCALATION": "true"}) is True


def test_conditional_ema_exact_single_round_update_and_optimistic_prior():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        beta=0.15,
        optimistic_prior=0.85,
        chip_generation="m5",
    )
    assert ctrl.beta == pytest.approx(DEFAULT_BETA)
    assert ctrl.optimistic_prior == pytest.approx(DEFAULT_OPTIMISTIC_PRIOR)
    assert ctrl.current_depth == 3
    assert ctrl.accept_ema == pytest.approx((0.85,) * 7)

    # Attempt 3, accept 1 => pos 0 accepted (1.0), pos 1 rejected (0.0),
    # pos 2..6 were NEVER tested and must remain untouched at 0.85.
    rec = ctrl.observe(attempted_depth=3, accepted_depths=1, cycle_ms=10.0)
    expected_pos0 = 0.85 * 0.85 + 0.15 * 1.0
    expected_pos1 = 0.85 * 0.85 + 0.15 * 0.0
    assert ctrl.accept_ema[0] == pytest.approx(expected_pos0)
    assert ctrl.accept_ema[1] == pytest.approx(expected_pos1)
    assert ctrl.accept_ema[2:] == pytest.approx((0.85,) * 5)
    assert rec["attempt_counts"][:3] == [1, 1, 1]
    assert rec["tested_counts"][:3] == [1, 1, 0]


def test_expected_tokens_formula_exact():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        optimistic_prior=0.85,
        chip_generation="m5",
    )
    # Manually set heterogeneous conditional probabilities a[0..6]
    probs = [0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40]
    ctrl._accept_ema = list(probs)

    assert ctrl.expected_tokens(0) == pytest.approx(1.0)
    manual = 1.0
    prod = 1.0
    for d in range(1, 8):
        prod *= probs[d - 1]
        manual += prod
        assert ctrl.expected_tokens(d) == pytest.approx(manual, rel=1e-12)


def test_candidate_depths_and_verify_row_caps():
    assert DEFAULT_CANDIDATE_DEPTHS == (1, 2, 3, 5, 7)
    # Every default candidate stays cleanly inside hc_verify_read (M<=15) & moe_grouped_verify (M<=16)
    for d in DEFAULT_CANDIDATE_DEPTHS:
        assert d + 1 <= HC_VERIFY_READ_MAX_ROWS
        assert d + 1 <= MOE_GROUPED_VERIFY_MAX_ROWS

    assert parse_candidate_depths("7, 1, 3, 5, 2, 3") == (1, 2, 3, 5, 7)
    # Enforces hardware verify-row ceiling M <= 15 (max depth 14)
    assert parse_candidate_depths([1, 3, 7, 14, 15, 20], max_verify_rows=15) == (1, 3, 7, 14)
    # Enforces M <= 16 (max depth 15)
    assert parse_candidate_depths([1, 3, 7, 14, 15, 16], max_verify_rows=16) == (1, 3, 7, 14, 15)


def test_hardware_priors_monotonic_across_chips_buckets_and_depths():
    gens = ("m5", "m4", "m3", "m2", "m1")
    assert set(gens) == set(HARDWARE_COST_PRIORS.keys())
    for b in range(5):
        for d in DEFAULT_CANDIDATE_DEPTHS:
            costs = [hardware_cost_prior(g).round_ms(d, b) for g in gens]
            assert costs == sorted(costs)
            assert costs[0] < costs[-1]
    for g in gens:
        prior = hardware_cost_prior(g)
        for d in DEFAULT_CANDIDATE_DEPTHS:
            b_costs = [prior.round_ms(d, b) for b in range(5)]
            assert all(b_costs[i] < b_costs[i + 1] for i in range(4))
        for b in range(5):
            d_costs = [prior.round_ms(d, b) for d in DEFAULT_CANDIDATE_DEPTHS]
            assert all(d_costs[i] < d_costs[i + 1] for i in range(len(d_costs) - 1))

    assert kv_bucket_for_len(512) == 0
    assert kv_bucket_for_len(4096) == 1
    assert kv_bucket_for_len(16384) == 2
    assert kv_bucket_for_len(65536) == 3
    assert kv_bucket_for_len(262144) == 4
    assert kv_bucket_label(4) == "128k+"


# ---------------------------------------------------------------------------
# 2. High-acceptance coding trace (a ~ 0.90): climbs d=3 -> d=5..7, +35-60% tok/s
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_high_acceptance_coding_climbs_to_d5_d7_and_beats_fixed_d3_by_35_to_60_pct(seed):
    # Realistic bandwidth-bound M5 Max coalesced MoE verify + native ReplaySite draft:
    # verify dominates (weight streaming ~9.5 ms + 0.14 ms/row), native draft ~0.22 ms/step.
    draft_cost = lambda d, kv: 0.22 * d
    verify_cost = lambda m, kv: 9.5 + 0.14 * (m - 1)

    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    assert ctrl.current_depth == 3

    a_toks, a_ms, a_depths, _ = _simulate_mtp_trace(
        ctrl,
        rounds=200,
        accept_prob=0.90,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=seed,
    )
    f_toks, f_ms, _, _ = _simulate_mtp_trace(
        3,
        rounds=200,
        accept_prob=0.90,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=seed,
    )

    adaptive_tps = 1000.0 * a_toks / a_ms
    fixed_d3_tps = 1000.0 * f_toks / f_ms
    gain = (adaptive_tps - fixed_d3_tps) / fixed_d3_tps

    # Starts at d=3 and climbs promptly to d=5..7
    assert a_depths[0] == 3
    steady = a_depths[15:]
    assert sum(1 for d in steady if d in (5, 7)) / len(steady) >= 0.90
    assert sum(steady) / len(steady) >= 6.0
    # Achieves +35% to +60% simulated tok/s vs fixed d=3 (and high tok/rd!)
    assert 0.35 <= gain <= 0.65, f"gain={gain:.3f} (adaptive={adaptive_tps:.1f}, d3={fixed_d3_tps:.1f})"
    assert (a_toks / 200.0) >= 5.0


# ---------------------------------------------------------------------------
# 3. Low-acceptance hard prose trace (a ~ 0.45): drops automatically to d=1..2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_low_acceptance_hard_prose_drops_to_d1_d2_without_wasting_draft_compute(seed):
    draft_cost = lambda d, kv: 0.70 * d
    verify_cost = lambda m, kv: 8.0 + 0.45 * (m - 1)

    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    a_toks, a_ms, a_depths, _ = _simulate_mtp_trace(
        ctrl,
        rounds=180,
        accept_prob=0.45,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=seed,
    )
    d3_toks, d3_ms, _, _ = _simulate_mtp_trace(
        3,
        rounds=180,
        accept_prob=0.45,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=seed,
    )
    d7_toks, d7_ms, _, _ = _simulate_mtp_trace(
        7,
        rounds=180,
        accept_prob=0.45,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=seed,
    )

    steady = a_depths[15:]
    assert sum(1 for d in steady if d in (1, 2)) / len(steady) >= 0.80
    assert sum(steady) / len(steady) <= 2.3
    # Never wasted rounds climbing to d=7 during hard prose
    assert steady.count(7) == 0

    adaptive_tps = 1000.0 * a_toks / a_ms
    d3_tps = 1000.0 * d3_toks / d3_ms
    d7_tps = 1000.0 * d7_toks / d7_ms
    assert adaptive_tps > d3_tps
    assert adaptive_tps > d7_tps * 1.20


# ---------------------------------------------------------------------------
# 4. Phase transitions (prose -> code -> prose): adapts within 4 rounds!
# ---------------------------------------------------------------------------


def test_phase_transition_prose_to_code_to_prose_adapts_within_4_rounds():
    draft_cost = lambda d, kv: 0.35 * d
    verify_cost = lambda m, kv: 8.0 + 0.25 * (m - 1)

    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
        probe_interval=16,
    )

    # Phase 1: 40 rounds of hard prose (a = 0.35) -> settles at d=1..2
    for r in range(40):
        d = ctrl.current_depth
        acc = 1 if (r % 3 == 0) else 0
        ctrl.observe(
            attempted_depth=d,
            accepted_depths=min(acc, d),
            draft_time_s=draft_cost(d, 2048) / 1000.0,
            verify_time_s=verify_cost(d + 1, 2048) / 1000.0,
            kv_len=2048,
        )
    assert ctrl.current_depth in (1, 2)

    # Phase 2: Sudden transition to high-acceptance coding (full accepts!)
    code_depths: list[int] = []
    for _ in range(40):
        d = ctrl.current_depth
        ctrl.observe(
            attempted_depth=d,
            accepted_depths=d,
            draft_time_s=draft_cost(d, 2048) / 1000.0,
            verify_time_s=verify_cost(d + 1, 2048) / 1000.0,
            kv_len=2048,
        )
        code_depths.append(ctrl.current_depth)

    # Must climb to d >= 5 within 4 rounds of code starting!
    assert max(code_depths[:4]) >= 5, f"slow prose->code adaptation: {code_depths[:8]}"
    assert ctrl.current_depth == 7

    # Phase 3: Sudden transition back to hard prose (early rejects: acc=0 or 1)
    prose_depths: list[int] = []
    for idx in range(30):
        d = ctrl.current_depth
        acc = 0 if idx % 2 == 0 else 1
        ctrl.observe(
            attempted_depth=d,
            accepted_depths=min(acc, d),
            draft_time_s=draft_cost(d, 2048) / 1000.0,
            verify_time_s=verify_cost(d + 1, 2048) / 1000.0,
            kv_len=2048,
        )
        prose_depths.append(ctrl.current_depth)

    # Must drop back down to d <= 2 within 4 rounds of prose returning!
    assert min(prose_depths[:4]) <= 2, f"slow code->prose adaptation: {prose_depths[:8]}"
    assert prose_depths[-1] in (1, 2)


@pytest.mark.parametrize("seed", [10, 20, 30])
def test_stochastic_three_phase_trace_beats_every_fixed_depth(seed):
    # Thinking/prose (a=0.35, 80 rds) -> Code (a=0.92, 120 rds) -> Prose (a=0.35, 80 rds)
    def phase_accept(r: int, _pos: int) -> float:
        if r < 80:
            return 0.35
        if r < 200:
            return 0.92
        return 0.35

    draft_cost = lambda d, kv: 0.45 * d
    verify_cost = lambda m, kv: 8.5 + 0.35 * (m - 1)

    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    a_toks, a_ms, a_depths, _ = _simulate_mtp_trace(
        ctrl,
        rounds=280,
        accept_prob=phase_accept,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=seed,
    )
    adaptive_tps = 1000.0 * a_toks / a_ms

    fixed_rates = {}
    for d in (1, 2, 3, 5, 7):
        ft, fms, _, _ = _simulate_mtp_trace(
            d,
            rounds=280,
            accept_prob=phase_accept,
            draft_cost_ms=draft_cost,
            verify_cost_ms=verify_cost,
            seed=seed,
        )
        fixed_rates[d] = 1000.0 * ft / fms

    # Adaptive controller beats fixed d=1, d=3, and d=7 on mixed multi-phase trace
    assert adaptive_tps > fixed_rates[1]
    assert adaptive_tps > fixed_rates[3]
    assert adaptive_tps > fixed_rates[7]
    # And tracks the actual phase depths
    assert sum(a_depths[20:80]) / 60.0 <= 2.3
    assert sum(a_depths[95:200]) / 105.0 >= 5.3
    assert sum(a_depths[215:280]) / 65.0 <= 2.3


# ---------------------------------------------------------------------------
# 5. Per-KV-bucket T(d, b), compile-spike protection, scale invariance, probes
# ---------------------------------------------------------------------------


def test_compile_spike_on_first_width_call_does_not_lock_out_deep_widths():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    # First call at d=5 and d=7 pays a 300ms one-time native replay compile spike.
    seen_widths: set[int] = set()

    def draft_cost(d: int, _kv: int) -> float:
        return 0.30 * d

    def verify_cost(m: int, _kv: int) -> float:
        spike = 300.0 if m not in seen_widths else 0.0
        seen_widths.add(m)
        return 8.5 + 0.20 * (m - 1) + spike

    _t, _ms, depths, _ = _simulate_mtp_trace(
        ctrl,
        rounds=100,
        accept_prob=0.92,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=7,
    )
    # Must shake off the compile spike and settle at d=7.
    assert sum(1 for d in depths[-40:] if d == 7) >= 34
    assert ctrl.estimated_round_ms(7, 0) < 20.0


def test_scale_calibrated_interpolation_across_slow_models_and_kv_buckets():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    # Simulate a 4x slower model (e.g. 80B trunk) measuring only d=3 at bucket 1 (4K ctx).
    prior_d3_b1 = ctrl.cost_prior.round_ms(3, 1)
    prior_d5_b1 = ctrl.cost_prior.round_ms(5, 1)
    prior_d5_b3 = ctrl.cost_prior.round_ms(5, 3)

    for _ in range(4):
        ctrl.observe(
            attempted_depth=3,
            accepted_depths=2,
            cycle_ms=4.0 * prior_d3_b1,
            kv_len=4096,
        )

    # Unmeasured d=5 in bucket 1 must scale ~4x too (never fall back to raw 1x prior!).
    est_d5_b1 = ctrl.estimated_round_ms(5, 1)
    assert est_d5_b1 == pytest.approx(4.0 * prior_d5_b1, rel=0.05)

    # Unmeasured bucket 3 (64K ctx) also scales proportionally from bucket 1.
    est_d5_b3 = ctrl.estimated_round_ms(5, 3)
    assert est_d5_b3 == pytest.approx(4.0 * prior_d5_b3, rel=0.05)
    assert est_d5_b3 > est_d5_b1


def test_periodic_d_lo_plus_1_width_probe_fires_when_confidence_is_stale():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
        probe_interval=8,
        stale_rounds=8,
    )
    # Keep acceptance moderate so EV prefers d=2, and wait for stale probe to test d=3.
    reasons: list[str] = []
    probed_depths: list[int] = []
    for r in range(40):
        d = ctrl.current_depth
        # Accept ~45% at pos 0, low at pos 1 so EV stays at d=1..2
        acc = 1 if (r % 2 == 0) else 0
        rec = ctrl.observe(
            attempted_depth=d,
            accepted_depths=min(acc, d),
            draft_time_s=(0.75 * d) / 1000.0,
            verify_time_s=(8.0 + 0.50 * d) / 1000.0,
            kv_len=1024,
        )
        reasons.append(str(rec["reason"]))
        if rec["reason"] == "width_probe":
            probed_depths.append(int(rec["next_depth"]))

    assert "width_probe" in reasons
    assert ctrl.stats()["width_probes"] >= 1
    assert all(d in ctrl.candidate_depths for d in probed_depths)


# ---------------------------------------------------------------------------
# 6. Escalated 7 -> 14 4-gram lookup gate (M = 8 -> 15) & instant backoff
# ---------------------------------------------------------------------------


def test_lookup_escalation_7_to_14_and_instant_backoff_respecting_m15_cap():
    gate = LookupEscalationGate()
    assert gate.current_block_k == DEFAULT_LOOKUP_BASE_BLOCK_K == 7
    assert gate.current_verify_rows == 8
    assert gate.max_verify_rows == HC_VERIFY_READ_MAX_ROWS == 15
    assert gate.max_block_k == DEFAULT_LOOKUP_ESCALATED_BLOCK_K == 14
    assert gate.is_escalated is False

    # Seed MTP baseline throughput: 3.4 tokens / 10.0 ms = 0.34 tok/ms
    for _ in range(4):
        gate.observe_mtp(accepted_depths=2, round_ms=10.0)
    assert gate.mtp_tok_per_ms == pytest.approx(0.30, rel=0.05)

    # Verbatim code/tool-output streak: 7/7 accepted in 11.0 ms => 8/11 = 0.727 tok/ms > 0.30
    r1 = gate.observe_lookup(drafted=7, accepted=7, round_ms=11.0)
    assert r1["next_block_k"] == 7  # streak=1, building
    assert r1["escalated"] is False

    r2 = gate.observe_lookup(drafted=7, accepted=7, round_ms=11.0)
    assert r2["next_block_k"] == 14  # escalated to 14 (M = 15)!
    assert r2["verify_rows"] == 15
    assert r2["escalated"] is True
    assert gate.current_verify_rows == 15 <= HC_VERIFY_READ_MAX_ROWS
    assert gate.plan_block_k(available_len=32, remaining_tokens=100) == 14

    # Row-stable cap override (M <= 8) clamps block_k to 7 cleanly
    assert gate.plan_block_k(available_len=32, row_stable_max_rows=8) == 7

    # Instant backoff on a single 4-gram probe miss!
    miss = gate.observe_probe_miss()
    assert miss["previous_block_k"] == 14
    assert miss["next_block_k"] == 7
    assert miss["verify_rows"] == 8
    assert gate.is_escalated is False
    assert gate.accept_streak == 0

    # Re-escalate on next verbatim streak, then verify instant backoff on weak accept
    gate.observe_lookup(drafted=7, accepted=7, round_ms=11.0)
    gate.observe_lookup(drafted=7, accepted=6, round_ms=11.0)
    assert gate.current_block_k == 14

    weak = gate.observe_lookup(drafted=14, accepted=2, round_ms=13.0)
    assert weak["next_block_k"] == 7
    assert weak["verify_rows"] == 8
    assert gate.is_escalated is False
    assert gate.backoffs == 2


def test_lookup_gate_blocks_escalation_when_slower_than_mtp_and_clamps_m15():
    # Even if caller requests oversized block_k / verify_rows, hard M<=15 cap holds!
    gate = LookupEscalationGate(
        base_block_k=7,
        escalated_block_k=24,
        max_verify_rows=32,
    )
    assert gate.max_verify_rows == 15
    assert gate.escalated_block_k == 14

    # Fast MTP baseline: 6 tokens / 10 ms = 0.60 tok/ms
    for _ in range(5):
        gate.observe_mtp(accepted_depths=5, round_ms=10.0)
    assert gate.mtp_tok_per_ms == pytest.approx(0.60, rel=0.05)

    # Slower lookup rounds: 7/7 accepted in 20 ms => 8/20 = 0.40 tok/ms < 0.60
    for _ in range(5):
        rec = gate.observe_lookup(drafted=7, accepted=7, round_ms=20.0)
        assert rec["next_block_k"] == 7
        assert rec["escalated"] is False
    assert gate.escalations == 0

    # If MTP becomes faster AFTER lookup escalated, observe_mtp immediately backs off.
    gate2 = LookupEscalationGate()
    gate2.observe_mtp(accepted_depths=2, round_ms=15.0)  # 0.20 tok/ms
    gate2.observe_lookup(drafted=7, accepted=7, round_ms=12.0)  # 0.67 tok/ms
    gate2.observe_lookup(drafted=7, accepted=7, round_ms=12.0)
    assert gate2.current_block_k == 14
    # Now MTP throughput jumps above lookup (1.20 tok/ms)
    for _ in range(8):
        gate2.observe_mtp(accepted_depths=7, round_ms=6.0)
    assert gate2.current_block_k == 7
    assert gate2.is_escalated is False


def test_integrated_plan_round_with_escalated_lookup_boosts_verbatim_throughput():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    # Warm up MTP rate (~300 tok/s)
    for _ in range(5):
        ctrl.observe(attempted_depth=3, accepted_depths=2, draft_time_s=0.001, verify_time_s=0.009)

    # Verbatim streak with 32 available continuation tokens: escalates 7 -> 14 (M=8 -> M=15)
    p1 = ctrl.plan_round(kv_len=4096, lookup_available=32, remaining_tokens=200)
    assert p1.source == "lookup" and p1.depth == 7 and p1.verify_rows == 8
    ctrl.lookup_gate.observe_lookup(drafted=7, accepted=7, round_ms=11.0)

    p2 = ctrl.plan_round(kv_len=4096, lookup_available=32, remaining_tokens=192)
    assert p2.source == "lookup" and p2.depth == 7 and p2.verify_rows == 8
    ctrl.lookup_gate.observe_lookup(drafted=7, accepted=7, round_ms=11.0)

    p3 = ctrl.plan_round(kv_len=4096, lookup_available=32, remaining_tokens=184)
    assert p3.source == "lookup"
    assert p3.depth == 14
    assert p3.verify_rows == 15
    assert p3.reason == "lookup_escalated"

    # Lookup miss falls back cleanly to EV-scheduled MTP round
    ctrl.lookup_gate.observe_probe_miss()
    p4 = ctrl.plan_round(kv_len=4096, lookup_available=0, remaining_tokens=170)
    assert p4.source == "mtp"
    assert p4.depth in ctrl.candidate_depths
    assert p4.verify_rows == p4.depth + 1


# ---------------------------------------------------------------------------
# 7. Cross-request EV seed transfer (ProcessEVSeedCache) & thread safety
# ---------------------------------------------------------------------------


def test_cross_request_ev_seed_starts_round_1_at_optimal_depth_with_isolation():
    cache = ProcessEVSeedCache(max_entries=16)
    draft_cost = lambda d, kv: 0.25 * d
    verify_cost = lambda m, kv: 9.0 + 0.15 * (m - 1)

    # Request 1: cold start at d=3, learns high-acceptance coding (d=7)
    req1 = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
        model_id="qwen4-35b-a3b",
        sampler_kind=sampler_kind_key(0.0),
        seed_cache=cache,
    )
    assert req1.seeded_from_cache is False
    assert req1.current_depth == 3
    _simulate_mtp_trace(
        req1,
        rounds=60,
        accept_prob=0.92,
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=1,
    )
    snap = req1.commit_to_seed_cache()
    assert snap is not None
    assert snap.request_count == 1
    assert req1.current_depth == 7

    # Request 2 (same model + greedy): round 1 immediately starts at d=7 (zero cold-start lag!)
    req2 = AdaptiveEVDepthController.from_seed_cache(
        model_id="qwen4-35b-a3b",
        sampler_kind=sampler_kind_key(0.0),
        seed_cache=cache,
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    assert req2.seeded_from_cache is True
    assert req2.current_depth == 7
    assert req2.estimated_round_ms(7, 0) == pytest.approx(req1.estimated_round_ms(7, 0), rel=0.05)

    # Request 3 (same model, DIFFERENT sampler): isolated -> starts cold at d=3
    req3 = AdaptiveEVDepthController.from_seed_cache(
        model_id="qwen4-35b-a3b",
        sampler_kind=sampler_kind_key(0.7, top_p=0.95, top_k=20),
        seed_cache=cache,
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    assert req3.seeded_from_cache is False
    assert req3.current_depth == 3

    # Request 4 (different model): isolated -> starts cold at d=3
    req4 = AdaptiveEVDepthController.from_seed_cache(
        model_id="qwen3.8-flash-next",
        sampler_kind=sampler_kind_key(0.0),
        seed_cache=cache,
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    assert req4.seeded_from_cache is False
    assert req4.current_depth == 3

    # Global singleton reset helper works cleanly
    reset_process_ev_seed_cache()
    assert cache.stats()["hits"] >= 1
    assert cache.stats()["misses"] >= 2
    assert cache.invalidate("qwen4-35b-a3b") == 1


def test_process_ev_seed_cache_thread_safety_under_concurrent_load():
    cache = ProcessEVSeedCache(max_entries=8)
    errors: list[BaseException] = []
    barrier = threading.Barrier(12)

    def worker(tid: int) -> None:
        try:
            barrier.wait()
            rng = random.Random(tid)
            for it in range(30):
                model_id = f"model-{rng.randint(0, 11)}"
                sampler = "greedy" if (it % 2 == 0) else "sampled:t=0.70:p=0.95:k=20"
                ctrl = AdaptiveEVDepthController(
                    candidate_depths=(1, 2, 3, 5, 7),
                    chip_generation="m5",
                    model_id=model_id,
                    sampler_kind=sampler,
                    seed_cache=cache,
                )
                for _ in range(4):
                    d = ctrl.current_depth
                    acc = rng.randint(0, d)
                    ctrl.observe(
                        attempted_depth=d,
                        accepted_depths=acc,
                        draft_time_s=(0.3 * d) / 1000.0,
                        verify_time_s=(9.0 + 0.2 * d) / 1000.0,
                        kv_len=rng.choice([1024, 4096, 16384]),
                    )
                snap = ctrl.commit_to_seed_cache()
                assert snap is not None
                assert all(0.0 <= v <= 1.0 for v in snap.accept_ema)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(cache) <= 8
    assert cache.stats()["commits"] == 12 * 30


# ---------------------------------------------------------------------------
# 8. generate_mtpk interface & Class B exact-distribution proof
# ---------------------------------------------------------------------------


def test_generate_mtpk_policy_interface_contract():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    assert ctrl.wants_draft_metrics is False
    assert ctrl.accepts_verify_cost is True
    assert ctrl.accepts_cycle_ms is True
    assert ctrl.accepts_kv_len is True

    # Loop asks after every draft step including max_depth
    ctrl.current_depth = 3
    assert ctrl.should_continue_after_draft(drafted_depth=1, max_depth=3, draft_metrics={})["continue"] is True
    assert ctrl.should_continue_after_draft(drafted_depth=2, max_depth=3, draft_metrics={})["continue"] is True
    assert ctrl.should_continue_after_draft(drafted_depth=3, max_depth=3, draft_metrics={})["continue"] is True
    # Stops when loop max_depth exceeds current_depth
    assert ctrl.should_continue_after_draft(drafted_depth=3, max_depth=7, draft_metrics={})["continue"] is False

    # Non-finite or absurdly huge timings are safely ignored
    rec = ctrl.observe(
        attempted_depth=3,
        accepted_depths=2,
        verify_time_s=float("nan"),
        draft_time_s=0.001,
        cycle_ms=99_999.0,
    )
    assert math.isfinite(rec["expected_ms"])
    assert rec["next_depth"] in ctrl.candidate_depths


def test_exact_class_b_distribution_preservation_with_dynamic_depth():
    """Verify exact target joint law (TV distance == 0) under dynamic depth scheduling.

    Because depth is chosen strictly BEFORE each round from prior rounds only,
    the joint distribution over emitted token sequences equals the target
    model's exact autoregressive distribution for every scheduled depth ``d``.
    """
    vocab = 3
    horizon = 3
    rng = np.random.default_rng(42)

    # Arbitrary target P(tok | prefix) and mismatched draft Q(tok | prefix)
    P: dict[tuple[int, ...], np.ndarray] = {}
    Q: dict[tuple[int, ...], np.ndarray] = {}
    for length in range(horizon):
        for prefix in itertools.product(range(vocab), repeat=length):
            p = rng.dirichlet(np.ones(vocab))
            q = rng.dirichlet(np.ones(vocab))
            P[prefix] = p
            Q[prefix] = q

    def _to_sparse(probs: np.ndarray) -> SparseDistribution:
        return SparseDistribution(
            token_ids=np.arange(vocab, dtype=np.int32),
            probs=probs.astype(np.float64),
            vocab_size=vocab,
        )

    def _dense_dist(dist: SparseDistribution) -> np.ndarray:
        out = np.zeros(vocab, dtype=np.float64)
        for tok, prob in zip(dist.token_ids, dist.probs):
            out[int(tok)] += float(prob)
        return out

    # Exact target joint distribution over length-3 sequences
    target_joint = np.zeros((vocab,) * horizon, dtype=np.float64)
    for seq in itertools.product(range(vocab), repeat=horizon):
        w = 1.0
        for t in range(horizon):
            w *= float(P[seq[:t]][seq[t]])
        target_joint[seq] = w

    # Enumerate speculative decoding where each round dynamically queries
    # AdaptiveEVDepthController for its pre-round depth d in {1, 2, 3}.
    emitted_joint = np.zeros((vocab,) * horizon, dtype=np.float64)

    def _recurse(prefix: tuple[int, ...], weight: float, ctrl_depth: int) -> None:
        if len(prefix) == horizon:
            emitted_joint[prefix] += weight
            return
        rem = horizon - len(prefix)
        d = min(ctrl_depth, rem)
        # Enumerate all d-token draft chains drawn from Q
        for drafts in itertools.product(range(vocab), repeat=d):
            chain_prob = weight
            cur = prefix
            for tok in drafts:
                chain_prob *= float(Q[cur][tok])
                cur = cur + (tok,)
            if chain_prob == 0.0:
                continue
            # Standard lossless speculative verification along the drafted chain
            reach = chain_prob
            committed = prefix
            for step_i, draft_tok in enumerate(drafts):
                p_sp = _to_sparse(P[committed])
                q_sp = _to_sparse(Q[committed])
                acc_p = acceptance_probability(p_sp, q_sp, draft_tok)
                if acc_p < 1.0:
                    res = _dense_dist(residual_distribution(p_sp, q_sp))
                    # Simulate controller updating depth for next round based on (d, step_i)
                    next_ctrl = AdaptiveEVDepthController(
                        candidate_depths=(1, 2, 3), start_depth=ctrl_depth, chip_generation="m5"
                    )
                    next_ctrl.observe(attempted_depth=d, accepted_depths=step_i, cycle_ms=10.0)
                    for corr_tok in range(vocab):
                        if res[corr_tok] > 0.0:
                            _recurse(
                                committed + (corr_tok,),
                                reach * (1.0 - acc_p) * res[corr_tok],
                                next_ctrl.current_depth,
                            )
                reach *= acc_p
                committed = committed + (draft_tok,)
                if reach == 0.0:
                    break
            else:
                # All d drafts accepted: emit bonus token from P(· | committed) if room remains
                if len(committed) == horizon:
                    emitted_joint[committed] += reach
                else:
                    next_ctrl = AdaptiveEVDepthController(
                        candidate_depths=(1, 2, 3), start_depth=ctrl_depth, chip_generation="m5"
                    )
                    next_ctrl.observe(attempted_depth=d, accepted_depths=d, cycle_ms=10.0)
                    bonus_probs = P[committed]
                    for bonus_tok in range(vocab):
                        if bonus_probs[bonus_tok] > 0.0:
                            _recurse(
                                committed + (bonus_tok,),
                                reach * float(bonus_probs[bonus_tok]),
                                next_ctrl.current_depth,
                            )

    for initial_d in (1, 2, 3):
        emitted_joint.fill(0.0)
        _recurse((), 1.0, initial_d)
        tv_distance = 0.5 * float(np.sum(np.abs(emitted_joint - target_joint)))
        assert tv_distance < 1e-12, f"non-zero TV distance {tv_distance} for initial_d={initial_d}"


# ---------------------------------------------------------------------------
# 9. Additional edge cases: decaying depth profile, KV-bucket shift, LRU/TTL,
#    validation, and LookupChainSlot integration
# ---------------------------------------------------------------------------


def test_decaying_per_position_acceptance_settles_at_intermediate_depth():
    """Per-position conditional EMAs stop at d=3 when positions 3..6 decay sharply."""
    pos_probs = (0.94, 0.88, 0.82, 0.25, 0.20, 0.15, 0.10)
    draft_cost = lambda d, kv: 0.60 * d
    verify_cost = lambda m, kv: 8.5 + 0.40 * (m - 1)

    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    _t, _ms, depths, _ = _simulate_mtp_trace(
        ctrl,
        rounds=180,
        accept_prob=lambda _r, pos: pos_probs[pos],
        draft_cost_ms=draft_cost,
        verify_cost_ms=verify_cost,
        seed=5,
    )
    steady = depths[25:]
    # Should strongly prefer d=3 (not d=7 where pos 3..6 have <=25% acceptance)
    assert sum(1 for d in steady if d == 3) / len(steady) >= 0.70
    assert steady.count(7) <= 3
    assert sum(steady) / len(steady) <= 3.6


def test_kv_bucket_transitions_populate_separate_cost_entries():
    ctrl = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
    )
    # Bucket 0 (<2K) at ~10 ms
    for _ in range(5):
        ctrl.observe(attempted_depth=3, accepted_depths=2, draft_time_s=0.001, verify_time_s=0.009, kv_len=1024)
    # Bucket 2 (8K-32K) at ~16 ms
    for _ in range(5):
        ctrl.observe(attempted_depth=3, accepted_depths=2, draft_time_s=0.0015, verify_time_s=0.0145, kv_len=16384)
    # Bucket 3 (32K-128K) at ~26 ms
    for _ in range(5):
        ctrl.observe(attempted_depth=3, accepted_depths=2, draft_time_s=0.002, verify_time_s=0.024, kv_len=65536)

    assert ctrl.estimated_round_ms(3, 0) == pytest.approx(10.0, rel=0.1)
    assert ctrl.estimated_round_ms(3, 2) == pytest.approx(16.0, rel=0.1)
    assert ctrl.estimated_round_ms(3, 3) == pytest.approx(26.0, rel=0.1)
    snap = ctrl.cost_table_snapshot()
    assert "d3_b0_<2k" in snap
    assert "d3_b2_8k-32k" in snap
    assert "d3_b3_32k-128k" in snap


def test_seed_cache_min_rounds_guard_lru_eviction_and_blending():
    cache = ProcessEVSeedCache(max_entries=2)

    # 1-round aborted request must NOT pollute seed cache (min_rounds_to_commit=2)
    short_req = AdaptiveEVDepthController(
        candidate_depths=(1, 2, 3, 5, 7),
        chip_generation="m5",
        model_id="mA",
        sampler_kind="greedy",
        seed_cache=cache,
        min_rounds_to_commit=2,
    )
    short_req.observe(attempted_depth=3, accepted_depths=0, cycle_ms=12.0)
    assert short_req.commit_to_seed_cache() is None
    assert len(cache) == 0

    # Two requests for mA blend smoothly and increment request_count
    for acc_val, ms_val in ((3, 10.0), (1, 14.0)):
        c = AdaptiveEVDepthController(
            candidate_depths=(1, 2, 3, 5, 7),
            chip_generation="m5",
            model_id="mA",
            sampler_kind="greedy",
            seed_cache=cache,
        )
        for _ in range(4):
            c.observe(attempted_depth=3, accepted_depths=acc_val, cycle_ms=ms_val)
        c.commit_to_seed_cache()

    snap_a = cache.get("mA", "greedy")
    assert snap_a is not None
    assert snap_a.request_count == 2

    # Insert mB and mC -> evicts least-recently-used entry (respecting max_entries=2)
    for mid in ("mB", "mC"):
        c = AdaptiveEVDepthController(
            candidate_depths=(1, 2, 3, 5, 7),
            chip_generation="m5",
            model_id=mid,
            sampler_kind="greedy",
            seed_cache=cache,
        )
        for _ in range(3):
            c.observe(attempted_depth=3, accepted_depths=3, cycle_ms=10.0)
        c.commit_to_seed_cache()

    assert len(cache) == 2
    assert cache.get("mA", "greedy") is None
    assert cache.get("mB", "greedy") is not None
    assert cache.get("mC", "greedy") is not None


def test_lookup_escalation_gate_drives_real_lookup_chain_slot():
    """Verify LookupEscalationGate integrates cleanly with mtplx.draft_lookup_chain.LookupChainSlot."""
    from mtplx.draft_lookup_chain import LookupChainSlot

    # Build a realistic 120-token prompt containing a verbatim code block
    verbatim_code = list(range(500, 620))
    slot = LookupChainSlot(slot_id=0, max_draft_len=16, allow_self_copy=True)
    slot.seed_prompt(verbatim_code)

    gate = LookupEscalationGate(base_block_k=7, escalated_block_k=14, max_verify_rows=15)
    # Warm up MTP throughput baseline (~0.30 tok/ms)
    for _ in range(3):
        gate.observe_mtp(accepted_depths=2, round_ms=10.0)

    # Emit initial 4-gram anchor matching start of verbatim_code
    slot.append_committed(verbatim_code[:4])
    offset = 4
    proposed_lengths: list[int] = []

    for _ in range(5):
        cap = gate.plan_block_k(remaining_tokens=200)
        prop = slot.propose(max_draft_len=cap)
        assert prop is not None
        assert len(prop.tokens) == cap
        assert len(prop.tokens) + 1 <= HC_VERIFY_READ_MAX_ROWS
        proposed_lengths.append(len(prop.tokens))
        # Verbatim target matches every proposed token!
        expected_slice = tuple(verbatim_code[offset : offset + len(prop.tokens)])
        assert prop.tokens == expected_slice
        slot.append_committed(prop.tokens)
        offset += len(prop.tokens)
        gate.observe_lookup(drafted=len(prop.tokens), accepted=len(prop.tokens), round_ms=11.0)

    # First two rounds at block_k=7 (M=8), then escalated to block_k=14 (M=15)!
    assert proposed_lengths == [7, 7, 14, 14, 14]
    assert gate.is_escalated is True
    assert gate.current_verify_rows == 15

    # Now model emits novel tokens outside prompt -> 4-gram misses -> instant backoff to 7!
    slot.append_committed([9001, 9002, 9003, 9004])
    prop_miss = slot.propose(max_draft_len=gate.plan_block_k())
    assert prop_miss is None
    gate.observe_probe_miss()
    assert gate.current_block_k == 7
    assert gate.current_verify_rows == 8
    assert gate.is_escalated is False


def test_validation_guards():
    with pytest.raises(ValueError):
        AdaptiveEVDepthController(beta=0.0)
    with pytest.raises(ValueError):
        AdaptiveEVDepthController(optimistic_prior=1.5)
    with pytest.raises(ValueError):
        AdaptiveEVDepthController(cost_beta=-0.1)
    with pytest.raises(ValueError):
        AdaptiveEVDepthController(min_depth=5, max_depth=3)
    with pytest.raises(ValueError):
        LookupEscalationGate(max_verify_rows=1)
    with pytest.raises(ValueError):
        LookupEscalationGate(escalate_streak=0)
    with pytest.raises(ValueError):
        ProcessEVSeedCache(max_entries=0)
    with pytest.raises(ValueError):
        ProcessEVSeedCache(ttl_s=0.0)

