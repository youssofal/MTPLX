"""Unit tests for mtplx.engine.round_cost.RoundCostTracker."""

from __future__ import annotations

import gc
import json
import math
import os
import stat
import tracemalloc

import pytest

from mtplx.engine.round_cost import (
    KV_BUCKET_LABELS,
    RoundCostTracker,
    kv_bucket_index,
    kv_bucket_label,
)


def test_kv_bucket_boundaries() -> None:
    cases = [
        (0, 0, "<2K"),
        (1, 0, "<2K"),
        (2047, 0, "<2K"),
        (2048, 1, "2K-8K"),
        (4096, 1, "2K-8K"),
        (8191, 1, "2K-8K"),
        (8192, 2, "8K-32K"),
        (16384, 2, "8K-32K"),
        (32767, 2, "8K-32K"),
        (32768, 3, "32K-128K"),
        (65536, 3, "32K-128K"),
        (131071, 3, "32K-128K"),
        (131072, 4, "128K+"),
        (524288, 4, "128K+"),
    ]
    for kv_len, expected_idx, expected_label in cases:
        assert kv_bucket_index(kv_len) == expected_idx
        assert kv_bucket_label(kv_len) == expected_label
    assert KV_BUCKET_LABELS == ("<2K", "2K-8K", "8K-32K", "32K-128K", "128K+")


def test_outlier_immunity_cold_start_and_periodic_spikes() -> None:
    tracker = RoundCostTracker(window_size=32, min_recommend_samples=3)

    # First sample is a massive 10x JIT/cold-start spike, followed by clean 50ms rounds.
    tracker.record(kv_len=1000, depth=3, round_ms=500.0, accepted_tokens=3.0)
    for i in range(25):
        # Inject 10x-20x OS/GC/thermal spikes every 5th round after warmup.
        if i in (7, 13, 19, 20):
            accepted = tracker.record(
                kv_len=1000, depth=3, round_ms=800.0, accepted_tokens=3.0
            )
            assert accepted is False
        else:
            jitter = (i % 3 - 1) * 0.4  # +-0.4 ms benign jitter
            accepted = tracker.record(
                kv_len=1000, depth=3, round_ms=50.0 + jitter, accepted_tokens=3.0
            )
            assert accepted is True

    est = tracker.estimate(kv_len=1000, depth=3)
    assert est is not None
    assert est.rejected_outliers == 4
    assert est.ms_per_round == pytest.approx(50.0, abs=0.6)
    assert est.tokens_per_round == pytest.approx(3.0, abs=1e-6)
    assert est.ms_per_accepted_token == pytest.approx(50.0 / 3.0, abs=0.25)
    assert est.accepted_tokens_per_second == pytest.approx(60.0, abs=1.0)


def test_invalid_inputs_are_rejected_cleanly() -> None:
    tracker = RoundCostTracker(max_round_ms=5000.0)
    assert tracker.record(kv_len=-1, depth=2, round_ms=50.0, accepted_tokens=2.0) is False
    assert tracker.record(kv_len=100, depth=-1, round_ms=50.0, accepted_tokens=2.0) is False
    assert tracker.record(kv_len=100, depth=2, round_ms=0.0, accepted_tokens=2.0) is False
    assert tracker.record(kv_len=100, depth=2, round_ms=-5.0, accepted_tokens=2.0) is False
    assert tracker.record(kv_len=100, depth=2, round_ms=float("nan"), accepted_tokens=2.0) is False
    assert tracker.record(kv_len=100, depth=2, round_ms=float("inf"), accepted_tokens=2.0) is False
    assert tracker.record(kv_len=100, depth=2, round_ms=60_000.0, accepted_tokens=2.0) is False
    assert tracker.record(kv_len=100, depth=2, round_ms=50.0, accepted_tokens=0.0) is False
    assert tracker.record(kv_len=100, depth=2, round_ms=50.0, accepted_tokens=float("nan")) is False
    assert tracker.estimate(kv_len=100, depth=2) is None


def test_bucket_isolation_recommends_different_depths_per_kv_regime() -> None:
    tracker = RoundCostTracker(window_size=16, min_recommend_samples=4)

    # Short context (<2K): D=3 is fastest (3.2 tok / 52 ms = 61.5 tok/s vs D=1: 1.8 / 45 = 40.0 tok/s).
    for _ in range(10):
        tracker.record(kv_len=1024, depth=1, round_ms=45.0, accepted_tokens=1.8)
        tracker.record(kv_len=1024, depth=2, round_ms=48.0, accepted_tokens=2.5)
        tracker.record(kv_len=1024, depth=3, round_ms=52.0, accepted_tokens=3.2)

    # Long context (32K-128K): verify scales steeply so D=1 wins
    # (D=1: 1.8 / 60 ms = 30.0 tok/s vs D=3: 2.5 / 130 ms = 19.2 tok/s).
    for _ in range(10):
        tracker.record(kv_len=65536, depth=1, round_ms=60.0, accepted_tokens=1.8)
        tracker.record(kv_len=65536, depth=2, round_ms=95.0, accepted_tokens=2.2)
        tracker.record(kv_len=65536, depth=3, round_ms=130.0, accepted_tokens=2.5)

    rec_short = tracker.recommend_depth(kv_len=512)
    rec_mid = tracker.recommend_depth(kv_len=16384)
    rec_long = tracker.recommend_depth(kv_len=80000)

    assert rec_short.bucket == "<2K"
    assert rec_short.recommended_depth == 3
    assert rec_short.reason == "optimal_throughput"

    # Unpopulated middle bucket never leaks data from neighbors.
    assert rec_mid.bucket == "8K-32K"
    assert rec_mid.recommended_depth is None
    assert rec_mid.reason == "insufficient_samples"

    assert rec_long.bucket == "32K-128K"
    assert rec_long.recommended_depth == 1
    assert rec_long.reason == "optimal_throughput"


def test_convergence_under_sustained_regime_shift() -> None:
    tracker = RoundCostTracker(
        window_size=12,
        min_filter_samples=5,
        shift_confirm_count=4,
        min_recommend_samples=3,
    )

    # Initial regime: D=3 at 50 ms (60 tok/s) beats D=1 at 45 ms (40 tok/s).
    for _ in range(12):
        tracker.record(kv_len=4096, depth=1, round_ms=45.0, accepted_tokens=1.8)
        tracker.record(kv_len=4096, depth=3, round_ms=50.0, accepted_tokens=3.0)
    assert tracker.recommend_depth(kv_len=4096).recommended_depth == 3

    # Sustained regime shift: D=3 degrades to 120 ms (25 tok/s).
    for _ in range(20):
        tracker.record(kv_len=4096, depth=3, round_ms=120.0, accepted_tokens=3.0)

    est_d3 = tracker.estimate(kv_len=4096, depth=3)
    assert est_d3 is not None
    assert est_d3.ms_per_round == pytest.approx(120.0, abs=1.0)
    assert tracker.recommend_depth(kv_len=4096).recommended_depth == 1

    # Transient 3-sample burst spike after convergence must be completely ignored.
    for _ in range(3):
        assert tracker.record(kv_len=4096, depth=3, round_ms=1500.0, accepted_tokens=3.0) is False
    assert tracker.record(kv_len=4096, depth=3, round_ms=120.0, accepted_tokens=3.0) is True
    est_after_burst = tracker.estimate(kv_len=4096, depth=3)
    assert est_after_burst is not None
    assert est_after_burst.ms_per_round == pytest.approx(120.0, abs=1.0)


def test_hysteresis_and_candidate_depth_filtering() -> None:
    tracker = RoundCostTracker(window_size=16, min_recommend_samples=3)
    # D=2: 2.0 / 50.0 = 40.0 tok/s; D=3: 2.04 / 50.0 = 40.8 tok/s (+2% only)
    for _ in range(8):
        tracker.record(kv_len=1000, depth=2, round_ms=50.0, accepted_tokens=2.0)
        tracker.record(kv_len=1000, depth=3, round_ms=50.0, accepted_tokens=2.04)

    # With 3% hysteresis and current_depth=2, holds at 2.
    rec_hold = tracker.recommend_depth(kv_len=1000, current_depth=2, hysteresis=0.03)
    assert rec_hold.recommended_depth == 2
    assert rec_hold.reason == "hysteresis_hold"

    # With 1% hysteresis, switches to 3.
    rec_switch = tracker.recommend_depth(kv_len=1000, current_depth=2, hysteresis=0.01)
    assert rec_switch.recommended_depth == 3
    assert rec_switch.reason == "optimal_throughput"

    # Candidate filtering limits recommendation set.
    rec_filtered = tracker.recommend_depth(kv_len=1000, candidate_depths=[2])
    assert rec_filtered.recommended_depth == 2


def test_json_roundtrip_and_atomic_persistence(tmp_path) -> None:
    tracker = RoundCostTracker(window_size=16, min_recommend_samples=3)
    for i in range(20):  # wrap ring buffer past window_size=16
        tracker.record(kv_len=1000, depth=2, round_ms=42.0 + (i % 3) * 0.2, accepted_tokens=2.4)
        tracker.record(kv_len=1000, depth=3, round_ms=46.0 + (i % 3) * 0.2, accepted_tokens=3.1)
    # Inject a rejected spike so outlier counter roundtrips too.
    assert tracker.record(kv_len=1000, depth=3, round_ms=900.0, accepted_tokens=3.1) is False

    # JSON string roundtrip preserves exact estimates and recommendation.
    restored = RoundCostTracker.from_json(tracker.to_json())
    for depth in (2, 3):
        e1 = tracker.estimate(kv_len=1000, depth=depth)
        e2 = restored.estimate(kv_len=1000, depth=depth)
        assert e1 is not None and e2 is not None
        assert e2.ms_per_round == pytest.approx(e1.ms_per_round)
        assert e2.tokens_per_round == pytest.approx(e1.tokens_per_round)
        assert e2.rejected_outliers == e1.rejected_outliers
        assert e2.total_recorded == e1.total_recorded
    assert restored.recommend_depth(kv_len=1000).recommended_depth == 3

    # Atomic save + load roundtrip.
    state_file = tmp_path / "round_cost.json"
    assert tracker.save(state_file) is True
    assert list(tmp_path.glob("*.tmp")) == []
    loaded = RoundCostTracker.load(state_file)
    assert loaded.recommend_depth(kv_len=1000).recommended_depth == 3

    # Snapshot is pure JSON primitives.
    snap = loaded.snapshot()
    json.dumps(snap)
    assert snap["buckets"]["<2K"]["recommended_depth"] == 3

    # Corrupt file recovers cleanly to an empty tracker.
    state_file.write_text("{corrupt", encoding="utf-8")
    recovered = RoundCostTracker.load(state_file)
    assert recovered.recommend_depth(kv_len=1000).recommended_depth is None

    # Read-only directory fails gracefully without raising.
    ro_dir = tmp_path / "ro"
    ro_dir.mkdir()
    ro_dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        if not os.access(ro_dir, os.W_OK):
            assert tracker.save(ro_dir / "round_cost.json") is False
    finally:
        ro_dir.chmod(stat.S_IRWXU)


def test_hot_path_bounded_memory_no_container_growth() -> None:
    tracker = RoundCostTracker(initial_depths=(1, 2, 3, 4), window_size=32)
    # Warm up all slots and steady-state call expression before tracing.
    for d in (1, 2, 3, 4):
        for _ in range(32):
            tracker.record(kv_len=1000, depth=d, round_ms=50.0, accepted_tokens=2.5)
    for i in range(16):
        tracker.record(
            kv_len=1000,
            depth=(i % 4) + 1,
            round_ms=50.0 + (i % 5) * 0.1,
            accepted_tokens=2.5,
        )

    gc.collect()
    tracemalloc.start()
    try:
        round_cost_filters = [
            tracemalloc.Filter(True, "*round_cost*"),
            tracemalloc.Filter(False, "*test_round_cost*"),
        ]
        before_snap = tracemalloc.take_snapshot().filter_traces(round_cost_filters)
        for i in range(2000):
            tracker.record(
                kv_len=1000,
                depth=(i % 4) + 1,
                round_ms=50.0 + (i % 5) * 0.1,
                accepted_tokens=2.5,
            )
        after_snap = tracemalloc.take_snapshot().filter_traces(round_cost_filters)
    finally:
        tracemalloc.stop()

    # Ring buffers are pre-allocated fixed arrays: 2000 records must not grow
    # retained heap memory inside round_cost (allow tiny overhead < 4 KiB).
    diff_bytes = sum(
        stat.size_diff for stat in after_snap.compare_to(before_snap, "lineno")
    )
    assert diff_bytes < 4096
    for d in (1, 2, 3, 4):
        est = tracker.estimate(kv_len=1000, depth=d)
        assert est is not None and est.sample_count == 32
