"""A wide Flash-Next read steps down at a chunk boundary instead of being refused.

2026-11-16, 128 GB M5 Max, cold 130K on Optimized Speed: a read forced to 8,192
rows started, then was refused mid-prompt ("the engine held 85.1 GiB and its
next prefill chunk needs 5.2 GiB, past its 90.0 GiB limit"), where 4,096 rows
finished the same read (rows hflash8k-1116-1507/02-candk against 01-cand).
The width is priced again before every chunk with the guard's own per-chunk
reserve, against what the engine holds there, and the read goes on at the
widest rung that fits. With MTPLX_QWEN4_PREFILL_WIDTH_STEPS=0 the plan is
untouched.
"""

from __future__ import annotations

import pytest

from test_prefill_admission_shed import GIB, LIMIT, _state

import mtplx.generation as generation
import mtplx.server.openai as srv
from mtplx.server.prefill_safety import (
    PREFILL_WIDTH_STEPS_ENV,
    make_prefill_width_steps,
    prefill_width_step,
)

PROMPT_TOKENS = 130_061
BODY = PROMPT_TOKENS - 1


@pytest.fixture(autouse=True)
def _served_shape(monkeypatch):
    # The served profiles prefill in chunks; the process footprint is the
    # allocator's own reading here.
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "auto")
    monkeypatch.setattr(srv, "phys_footprint_bytes", lambda *_a, **_k: 0)
    # Never the real allocator: every reading here is made up.
    _readings(monkeypatch, [10 * GIB])


def _price(width: int) -> int:
    """The guard's own per-chunk reserve for a width (no admission price)."""

    return int(
        srv._prefill_chunk_reserve_bytes(
            _state(), prompt_tokens=PROMPT_TOKENS, chunk_tokens=width, priced=None
        )
    )


def _readings(monkeypatch, engine_bytes):
    """The allocator reports ``engine_bytes`` in turn, the last one forever."""

    values = list(engine_bytes)

    def stats():
        value = values.pop(0) if len(values) > 1 else values[0]
        return {"ok": True, "active_memory_bytes": int(value), "cache_memory_bytes": 0}

    monkeypatch.setattr(srv, "_mlx_memory_stats_live", stats)


def _steps(monkeypatch, *, granted=8192, rungs=(8192, 4096)):
    monkeypatch.setenv(PREFILL_WIDTH_STEPS_ENV, "1")
    state = _state()
    guard = srv._PrefillSystemGuard(state, chunk_reserve_bytes=_price(granted))
    steps = make_prefill_width_steps(
        state, prompt_tokens=PROMPT_TOKENS, granted=granted, rungs=list(rungs),
        priced=None, guard=guard,
    )
    return steps, guard


def test_the_real_reserve_grows_with_the_width():
    assert 0 < _price(2048) < _price(4096) < _price(8192)


def test_the_step_is_the_widest_rung_that_fits_and_never_wider_than_now():
    prices = {8192: 5 * GIB, 4096: 3 * GIB, 2048: 2 * GIB}
    limit = 90 * GIB
    assert prefill_width_step([8192, 4096, 2048], 8192, 80 * GIB, limit, prices.get) == 8192
    assert prefill_width_step([8192, 4096, 2048], 8192, 86 * GIB, limit, prices.get) == 4096
    assert prefill_width_step([8192, 4096, 2048], 8192, 87.5 * GIB, limit, prices.get) == 2048
    assert prefill_width_step([8192, 4096, 2048], 8192, 89 * GIB, limit, prices.get) is None
    # A width that stepped down never comes back, however much is free.
    assert prefill_width_step([8192, 4096, 2048], 4096, 10 * GIB, limit, prices.get) == 4096


def test_switched_off_the_plan_is_untouched(monkeypatch):
    monkeypatch.setenv(PREFILL_WIDTH_STEPS_ENV, "0")
    state = _state()
    guard = srv._PrefillSystemGuard(state, chunk_reserve_bytes=_price(8192))
    assert (
        make_prefill_width_steps(
            state, prompt_tokens=PROMPT_TOKENS, granted=8192, rungs=[8192, 4096],
            priced=None, guard=guard,
        )
        is None
    )
    plan = generation._iter_prefill_chunk_spans(BODY, chunk_size=8192)
    assert list(generation._stepped_prefill_spans(plan, None)) == plan
    # An uneven plan (edges, a tail ladder) passes through byte for byte too.
    uneven = [(0, 8192), (8192, 9000), (9000, 17192), (17192, 17256)]
    assert list(generation._stepped_prefill_spans(uneven, None)) == uneven


def test_a_forced_8192_read_steps_down_to_4096_and_finishes(monkeypatch):
    steps, guard = _steps(monkeypatch)
    limit = guard.limit
    assert limit == LIMIT
    fits_8192 = limit - _price(8192) - GIB
    # 8,192 fits for the first nine chunks, then only 4,096 does (the 02-candk
    # read: the engine had grown to where the wide chunk crossed the line).
    tight = limit - _price(4096) - 64 * 2**20
    _readings(monkeypatch, [fits_8192] * 9 + [tight])
    plan = generation._iter_prefill_chunk_spans(BODY, chunk_size=8192)
    spans = list(generation._stepped_prefill_spans(plan, steps))

    # The read is whole and in order.
    assert spans[0][0] == 0 and spans[-1][1] == BODY
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    widths = [end - start for start, end in spans]
    assert widths[:9] == [8192] * 9
    assert max(widths[9:]) == 4096
    # Every edge of the 8,192 plan is still an edge.
    assert {end for _s, end in plan} <= {end for _s, end in spans}

    receipt = steps.receipt
    assert receipt["granted_chunk_tokens"] == 8192
    assert receipt["rungs"] == [8192, 4096, 2048]
    assert receipt["no_rung_fits"] is None
    [step] = receipt["step_downs"]
    assert step["at_token"] == 9 * 8192
    assert (step["from_chunk_tokens"], step["to_chunk_tokens"]) == (8192, 4096)
    assert step["engine_bytes"] == tight and step["limit_bytes"] == limit
    assert step["from_needed_bytes"] == _price(8192)
    assert step["to_needed_bytes"] == _price(4096)
    assert receipt["chunks_by_width"] == {"8192": 9, "4096": len(spans) - 9}
    # The guard's own per-chunk check now reserves the narrower chunk.
    assert guard.chunk_reserve_bytes == _price(4096)
    assert guard.engine_reading() == (tight, limit)


def test_only_the_narrowest_rung_not_fitting_is_left_to_the_guard(monkeypatch):
    steps, guard = _steps(monkeypatch)
    limit = guard.limit
    full = limit - _price(2048) + 2**20
    _readings(monkeypatch, [limit - _price(8192) - GIB, full])
    plan = generation._iter_prefill_chunk_spans(BODY, chunk_size=8192)
    spans = generation._stepped_prefill_spans(plan, steps)
    assert next(spans) == (0, 8192)
    start, end = next(spans)
    assert (start, end - start) == (8192, 2048)
    assert steps.receipt["no_rung_fits"] == {
        "at_token": 8192, "engine_bytes": full, "limit_bytes": limit,
        "needed_bytes": _price(2048),
    }
    # The guard holds the narrowest reserve, so its engine line trips with
    # today's message: engine + reserve past the limit.
    assert guard.chunk_reserve_bytes == _price(2048)
    assert full + guard.chunk_reserve_bytes > limit


def test_a_granted_4096_read_never_widens(monkeypatch):
    steps, guard = _steps(monkeypatch, granted=4096, rungs=(8192, 4096))
    _readings(monkeypatch, [10 * GIB])
    plan = generation._iter_prefill_chunk_spans(BODY, chunk_size=4096)
    spans = list(generation._stepped_prefill_spans(plan, steps))
    assert spans == plan
    assert steps.receipt["rungs"] == [4096, 2048]
    assert steps.receipt["step_downs"] == []


def test_the_pool_is_emptied_and_counted(monkeypatch):
    steps, _guard = _steps(monkeypatch)
    import mlx.core as mx

    held = iter([3 * GIB, 0])
    cleared = []
    monkeypatch.setattr(mx, "get_cache_memory", lambda: next(held))
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(True))
    assert steps.empty_pool() >= 0.0
    assert cleared == [True]
    assert steps.receipt["pool_empties"] == 1
    assert steps.receipt["pool_emptied_bytes"] == 3 * GIB


class _Rows:
    """Stands in for a forward's logits and hidden: slices to itself."""

    def __getitem__(self, _key):
        return self


class _FakeRuntime:
    """The surface the streaming prefill loop reads; records each forward's rows."""

    mtp_enabled = True

    def __init__(self):
        self.diagnostic_counters: dict[str, int] = {}
        self.forward_rows: list[int] = []

    def make_mtp_cache(self):
        return None

    def forward_ar(self, tokens, **_kwargs):
        self.forward_rows.append(int(tokens.shape[1]))
        return _Rows(), _Rows()


def _loop(monkeypatch, steps):
    """Run the real streaming prefill loop over a fake runtime: no forward,
    no eval, no allocator call (every MLX touch is stubbed)."""

    import mlx.core as mx

    monkeypatch.setattr(generation, "_make_target_prefill_cache", lambda rt: [])
    monkeypatch.setattr(generation, "_eval_prefill_chunk", lambda *a, **k: None)
    monkeypatch.setattr(generation, "_eval", lambda *a, **k: None)
    monkeypatch.setattr(generation, "_append_mtp_history", lambda *a, **k: 0.0)
    monkeypatch.setattr(generation, "_maybe_repage_target_prefill_cache", lambda rt, c: 0.0)
    held = {"bytes": 0}
    cleared: list[int] = []
    monkeypatch.setattr(mx, "get_cache_memory", lambda: held["bytes"])
    monkeypatch.setattr(mx, "clear_cache", lambda: cleared.append(1))

    def abort_check() -> bool:
        return False

    abort_check.prefill_width_steps = steps
    rt = _FakeRuntime()
    generation._prefill_committed_mtp_history_streaming(
        rt, list(range(40_001)), abort_check=abort_check, prefill_chunk_size=8192
    )
    return rt.forward_rows, len(cleared)


def test_the_loop_reads_the_stepped_widths_and_empties_the_pool(monkeypatch):
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP", "1")
    prices = {8192: 5 * GIB, 4096: 3 * GIB, 2048: 2 * GIB}
    limit = 90 * GIB
    readings = [80 * GIB, 80 * GIB, 86 * GIB]
    from mtplx.server.prefill_safety import PrefillWidthSteps

    steps = PrefillWidthSteps(
        granted=8192, rungs=[8192, 4096, 2048], price=prices.get,
        reading=lambda: (readings.pop(0) if len(readings) > 1 else readings[0], limit),
    )
    rows, empties = _loop(monkeypatch, steps)
    # 40,000 body rows: two 8,192 chunks, then at most 4,096 to the end,
    # then the final token's own forward.
    assert rows[:2] == [8192, 8192]
    assert max(rows[2:-1]) == 4096 and sum(rows[:-1]) == 40_000
    # The plan's last span (7,232 rows) is cut at 4,096 and keeps its end.
    assert rows[-3:-1] == [4096, 3136]
    assert rows[-1] == 1
    # One pool handback after every chunk's eval, one before decode, and the
    # profile's every-4-chunks synchronize-and-clear is not run on this lane.
    assert empties == len(rows[:-1]) + 1
    assert steps.receipt["pool_empties"] == empties
    assert steps.receipt["chunks_by_width"] == {"8192": 2, "4096": len(rows) - 3}


def test_the_loop_without_steps_runs_the_plan_it_ran_before(monkeypatch):
    monkeypatch.delenv("MTPLX_PREFILL_CHUNK_CACHE_CLEANUP", raising=False)
    rows, empties = _loop(monkeypatch, None)
    plan = generation._iter_prefill_chunk_spans(40_000, chunk_size=8192)
    assert rows[:-1] == [end - start for start, end in plan]
    assert empties == 0


def test_the_granted_width_keeps_the_admissions_own_price(monkeypatch):
    monkeypatch.setenv(PREFILL_WIDTH_STEPS_ENV, "1")
    state = _state()
    guard = srv._PrefillSystemGuard(state, chunk_reserve_bytes=7 * GIB)
    priced = {"prefill_chunk_tokens": 8192, "chunk_bytes": 7 * GIB}
    steps = make_prefill_width_steps(
        state, prompt_tokens=PROMPT_TOKENS, granted=8192, rungs=[8192, 4096],
        priced=priced, guard=guard,
    )
    # The width the admission settled on is priced as the admission priced it
    # (the guard's reserve today); a narrower rung with the guard's own bill.
    assert steps.price(8192) == 7 * GIB
    assert steps.price(4096) == _price(4096)
    # No wide rung granted: no steps.
    assert (
        make_prefill_width_steps(
            state, prompt_tokens=PROMPT_TOKENS, granted=None, rungs=[8192, 4096],
            priced=priced, guard=guard,
        )
        is None
    )
