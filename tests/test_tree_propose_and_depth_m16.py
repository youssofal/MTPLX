# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU tests for block-draft M=4..16 depth precedence, clamping, and hysteresis."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from mtplx.block_draft.depth import (
    DEFAULT_LINEAR_WIDTH,
    DEFAULT_MAX_WIDTH,
    ENV_ADAPTIVE_WIDTH,
    ENV_DEPTH_CANDIDATES,
    ENV_DRAFT_WIDTH,
    MIN_DWELL_ROUNDS,
    SUPPORTED_SWEEP_WIDTHS,
    SWITCH_MIN_GAIN,
    AcceptanceEmaWidthSelector,
    CausalDepthController,
    SharedDepthStats,
    default_depth_candidates,
    depth_policy_summary,
    resolve_default_linear_width,
    resolve_explicit_draft_width,
)


@pytest.fixture(scope="module", autouse=True)
def _cpu_default_device():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def test_depth_precedence_clamping_to_16_and_zero_thrash_hysteresis(monkeypatch) -> None:
    assert DEFAULT_MAX_WIDTH == 16
    assert DEFAULT_LINEAR_WIDTH == 4
    assert SUPPORTED_SWEEP_WIDTHS == (4, 6, 8, 12, 16)
    assert MIN_DWELL_ROUNDS == 8
    assert SWITCH_MIN_GAIN >= 0.05

    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)

    # Default linear width stays 4 until GPU ABBA gating flips DEFAULT_LINEAR_WIDTH.
    assert resolve_default_linear_width() == 4
    assert resolve_default_linear_width(16) == 4
    assert resolve_default_linear_width(3) == 3

    # Default ladders up to M=16, clamping block_size > 16 cleanly to 16.
    assert default_depth_candidates(8, fused_round=True) == (4, 8)
    assert default_depth_candidates(8, fused_round=False) == (4, 8)
    assert default_depth_candidates(16, fused_round=True) == (4, 6, 8, 12, 16)
    assert default_depth_candidates(16, fused_round=False) == tuple(range(4, 17))
    assert default_depth_candidates(32, fused_round=True) == (4, 6, 8, 12, 16)

    # Precedence 3: DEPTH_CANDIDATES clamps values > min(block_size, 16).
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4,8,24")
    pol_env = depth_policy_summary(16, fused_round=True)
    assert pol_env["candidates"] == [4, 8, 16]
    assert pol_env["candidate_source"] == "depth_candidates_env"
    assert pol_env["clamped_to_block_size"] is True

    # Precedence 2: ADAPTIVE_WIDTH=1 honors multi-width DEPTH_CANDIDATES, overrides single pin.
    monkeypatch.setenv(ENV_ADAPTIVE_WIDTH, "1")
    pol_am = depth_policy_summary(16, fused_round=True)
    assert pol_am["candidates"] == [4, 8, 16]
    assert pol_am["candidate_source"] == "adaptive_width+depth_candidates_env"
    monkeypatch.setenv(ENV_DEPTH_CANDIDATES, "4")
    pol_as = depth_policy_summary(16, fused_round=True)
    assert pol_as["candidates"] == [4, 6, 8, 12, 16]
    assert pol_as["candidate_source"] == "adaptive_width_env"

    # Precedence 1: MTPLX_BLOCK_DRAFT_WIDTH pins strictly (zero probing / zero re-records).
    for w in SUPPORTED_SWEEP_WIDTHS:
        monkeypatch.setenv(ENV_DRAFT_WIDTH, str(w))
        assert resolve_explicit_draft_width(16) == w
        assert resolve_default_linear_width(16) == w
        assert default_depth_candidates(16, fused_round=True) == (w,)
        assert resolve_explicit_draft_width(8) == min(w, 8)
        ctrl_pin = CausalDepthController(SharedDepthStats(greedy=True), block_size=16, greedy=True)
        assert ctrl_pin.candidates == (w,)
        assert ctrl_pin.propose_width_for(w) == w
        for step in range(40):
            pick, is_p = ctrl_pin.choose_width(
                context_tokens=512, remaining_tokens=200, now_ms=1000.0 + step * 500.0
            )
            assert (pick, is_p) == (w, False)
            ctrl_pin.observe(
                verify_width=pick, accepted=w - 1, round_ms=12.0, context_tokens=512, now_ms=1000.0 + step * 500.0
            )
        assert ctrl_pin.probes_issued == 0
        assert ctrl_pin.width_switches == 0
        sel_pin = AcceptanceEmaWidthSelector(block_size=16)
        assert sel_pin.candidates == (w,)
        assert sel_pin.choose_width(remaining_tokens=200) == w

    monkeypatch.delenv(ENV_DRAFT_WIDTH, raising=False)
    monkeypatch.delenv(ENV_ADAPTIVE_WIDTH, raising=False)
    monkeypatch.delenv(ENV_DEPTH_CANDIDATES, raising=False)

    # Zero-thrash hysteresis on CausalDepthController under oscillating noisy tok/ms (100 rounds).
    shared = SharedDepthStats(base_m4_ms=10.0, per_row_ms=1.5)
    # Seed measured costs so M=4 and M=8 are nearly tied (within ~3%).
    for _ in range(5):
        shared.costs.record(0, 4, 10.0, after_reject=False, now_ms=100.0)
        shared.costs.record(0, 8, 14.2, after_reject=False, now_ms=100.0)
    ctrl = CausalDepthController(shared, block_size=8, candidates=(4, 8), stale_ms=1e9)
    rng = np.random.default_rng(77)
    chosen_history: list[int] = []
    t_ms = 200.0
    for r in range(100):
        w, is_p = ctrl.choose_width(context_tokens=512, remaining_tokens=500, now_ms=t_ms)
        chosen_history.append(w)
        # Oscillating latency & acceptance around the 4 vs 8 indifference frontier.
        jitter = 1.0 + (0.035 if r % 2 == 0 else -0.035) + float(rng.normal(0.0, 0.01))
        base_ms = 10.0 if w == 4 else 14.2
        acc = (2 if w == 4 else 4) if (r % 2 == 0) else (1 if w == 4 else 3)
        ctrl.observe(
            verify_width=w,
            accepted=acc,
            round_ms=base_ms * jitter,
            context_tokens=512,
            is_probe=is_p,
            now_ms=t_ms,
        )
        t_ms += 12.0
    switches = sum(1 for a, b in zip(chosen_history, chosen_history[1:]) if a != b)
    assert switches <= 1, f"CausalDepthController thrashed with {switches} switches"

    # Bad 2-cycle probe recovers to anchor width immediately (not trapped for min_dwell_rounds).
    shared_bad = SharedDepthStats(base_m4_ms=10.0, per_row_ms=2.0)
    ctrl_bad = CausalDepthController(shared_bad, block_size=16, candidates=(4, 6))
    for i in range(20):
        ctrl_bad.observe(verify_width=4, accepted=0, round_ms=10.0, context_tokens=256, now_ms=float(i * 10))
    pw1, ip1 = ctrl_bad.choose_width(context_tokens=256, remaining_tokens=200, now_ms=210.0)
    assert (pw1, ip1) == (6, True)
    ctrl_bad.observe(verify_width=6, accepted=0, round_ms=45.0, context_tokens=256, is_probe=True, now_ms=220.0)
    pw2, ip2 = ctrl_bad.choose_width(context_tokens=256, remaining_tokens=200, now_ms=230.0)
    assert (pw2, ip2) == (6, True)
    ctrl_bad.observe(verify_width=6, accepted=0, round_ms=40.0, context_tokens=256, is_probe=True, now_ms=240.0)
    rec_w, rec_p = ctrl_bad.choose_width(context_tokens=256, remaining_tokens=200, now_ms=250.0)
    assert (rec_w, rec_p) == (4, False)

    # Zero-thrash hysteresis on AcceptanceEmaWidthSelector under noisy alternating rounds.
    sel = AcceptanceEmaWidthSelector(
        block_size=8, candidates=(4, 8), base_m4_ms=10.0, per_row_ms=1.12
    )
    sel_hist: list[int] = []
    for r in range(100):
        w = sel.choose_width(remaining_tokens=500)
        sel_hist.append(w)
        # Alternating acceptance around p_hat ~ 0.72 and +-3.5% ms jitter.
        acc = (3 if w == 4 else 5) if (r % 2 == 0) else (1 if w == 4 else 2)
        base_ms = 10.0 if w == 4 else 14.48
        sel.observe(verify_width=w, accepted=acc, round_ms=base_ms * (1.03 if r % 2 == 0 else 0.97))
    sel_switches = sum(1 for a, b in zip(sel_hist, sel_hist[1:]) if a != b)
    assert sel_switches <= 1, f"AcceptanceEmaWidthSelector thrashed with {sel_switches} switches"

    # Explicit dwell lock verification: immediately after switching 4 -> 16,
    # MIN_DWELL_ROUNDS - 1 consecutive zero-accept rounds still hold; next round drops to 4.
    sel_dwell = AcceptanceEmaWidthSelector(block_size=16, base_m4_ms=10.0, per_row_ms=0.8)
    for _ in range(16):
        sel_dwell.observe(verify_width=4, accepted=3, round_ms=10.0)
    promoted = sel_dwell.choose_width(remaining_tokens=500)
    assert promoted >= 8
    for _ in range(MIN_DWELL_ROUNDS - 1):
        sel_dwell.observe(verify_width=promoted, accepted=0, round_ms=18.0)
        assert sel_dwell.choose_width(remaining_tokens=500) == promoted
    sel_dwell.observe(verify_width=promoted, accepted=0, round_ms=18.0)
    assert sel_dwell.choose_width(remaining_tokens=500) == 4
    assert sel_dwell.switches_suppressed_hysteresis >= MIN_DWELL_ROUNDS - 2


def test_module_hygiene_no_em_dash() -> None:
    root = Path(__file__).resolve().parents[1]
    targets = [
        root / "mtplx" / "block_draft" / "depth.py",
        Path(__file__).resolve(),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"em dash found in {path.name}"
