"""Issue #144: shed cache weight under system memory pressure.

The bank held its full budget while a 64 GB Mac swapped 60 GB. The guard
loop shrinks the bank to half budget on WARNING and empties it on
CRITICAL; `shrink_to_bytes` is the bank-side primitive.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import mtplx.server.openai as srv


class FakeBank:
    def __init__(self, total, max_bytes):
        self.total_nbytes = total
        self.max_bytes = max_bytes
        self.calls = []
        self.protect_active_calls = []

    def shrink_to_bytes(
        self, target, *, reason, protect_active=False, protect_session_ids=None
    ):
        # The real bank's keywords: the trim names the sessions generating.
        self.calls.append((target, reason))
        self.protect_active_calls.append(protect_active)
        evicted = 1 if self.total_nbytes > target else 0
        self.total_nbytes = min(self.total_nbytes, target)
        return evicted


def make_state(bank):
    return SimpleNamespace(
        sessions=SimpleNamespace(bank=bank),
        dashboard=SimpleNamespace(last_memory_pressure_level=0),
    )


def run_one_tick(state, level, monkeypatch):
    monkeypatch.setattr(srv, "_memory_pressure_level", lambda: level)

    async def one_tick():
        task = asyncio.ensure_future(
            srv._memory_pressure_loop(state, interval_s=3600)
        )
        await asyncio.sleep(0.05)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(one_tick())


def test_warning_shrinks_bank_to_half_budget(monkeypatch):
    bank = FakeBank(total=8 << 30, max_bytes=8 << 30)
    state = make_state(bank)
    run_one_tick(state, level=2, monkeypatch=monkeypatch)
    assert bank.calls == [(4 << 30, "memory_pressure_warning")]
    assert state.dashboard.last_memory_pressure_level == 2


def test_critical_empties_bank(monkeypatch):
    bank = FakeBank(total=8 << 30, max_bytes=8 << 30)
    state = make_state(bank)
    run_one_tick(state, level=4, monkeypatch=monkeypatch)
    assert bank.calls == [(0, "memory_pressure_critical")]


def test_normal_level_touches_nothing(monkeypatch):
    bank = FakeBank(total=8 << 30, max_bytes=8 << 30)
    state = make_state(bank)
    run_one_tick(state, level=1, monkeypatch=monkeypatch)
    assert bank.calls == []
    assert state.dashboard.last_memory_pressure_level == 1


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("MTPLX_MEMORY_PRESSURE_GUARD", "0")
    assert not srv._memory_pressure_guard_enabled()
    monkeypatch.delenv("MTPLX_MEMORY_PRESSURE_GUARD")
    assert srv._memory_pressure_guard_enabled()


def test_guard_core_sustained_warning_rearms_after_interval():
    g = srv._MemoryPressureGuard()
    assert g.decide(2, now=1000.0, busy=False) is True  # rising edge acts
    assert g.decide(2, now=1010.0, busy=False) is False  # no per-tick re-trim
    assert g.decide(2, now=1100.0, busy=False) is False  # inside 120s window
    assert g.decide(2, now=1125.0, busy=False) is True  # re-armed


def test_guard_core_warning_defers_while_busy_then_acts():
    g = srv._MemoryPressureGuard()
    assert g.decide(2, now=0.0, busy=True) is False
    assert g.decide(2, now=30.0, busy=True) is False
    assert g.decide(2, now=61.0, busy=True) is True  # defer window expired


def test_guard_core_warning_acts_when_engine_goes_idle():
    g = srv._MemoryPressureGuard()
    assert g.decide(2, now=0.0, busy=True) is False
    assert g.decide(2, now=10.0, busy=False) is True


def test_guard_core_critical_never_defers():
    g = srv._MemoryPressureGuard()
    assert g.decide(4, now=0.0, busy=True) is True


def test_guard_core_flapping_cannot_retrigger_fast():
    g = srv._MemoryPressureGuard()
    assert g.decide(2, now=0.0, busy=False) is True
    assert g.decide(1, now=10.0, busy=False) is False
    assert g.decide(2, now=20.0, busy=False) is False  # edge inside 30s spacing
    assert g.decide(1, now=30.0, busy=False) is False
    assert g.decide(2, now=40.0, busy=False) is True  # edge after spacing


def test_guard_core_escalation_to_critical_acts_immediately():
    g = srv._MemoryPressureGuard()
    assert g.decide(2, now=0.0, busy=False) is True
    assert g.decide(4, now=10.0, busy=True) is True  # 2->4 edge, no spacing gate


def test_guard_core_recovery_clears_pending_action():
    g = srv._MemoryPressureGuard()
    assert g.decide(2, now=0.0, busy=True) is False  # owed, deferred
    assert g.decide(1, now=10.0, busy=False) is False  # recovered: owed cleared
    assert g.decide(1, now=200.0, busy=False) is False


class FakeDynamicBank(FakeBank):
    """FakeBank + the dynamic-ceiling interface (memory governor, #305)."""

    def __init__(self, total, max_bytes, ceiling):
        super().__init__(total, max_bytes)
        self.dynamic_ceiling_fn = lambda: ceiling
        self._ceiling = ceiling

    def effective_max_bytes(self):
        return min(self.max_bytes, self._ceiling)


def test_dynamic_ceiling_enforced_every_tick_even_at_level_normal(monkeypatch):
    # A long-context prefill grows KV for minutes with no put() running;
    # the loop must walk the bank down to the ceiling without waiting for
    # a macOS pressure edge — but with the active session protected: the
    # ceiling reads the working set instantaneously, and a prefill spike
    # must never evict the live session's own prefix chain (93k receipt
    # 2026-08-28: bank walked to 0 mid-request, 54-57 s TTFTs after).
    bank = FakeDynamicBank(total=8 << 30, max_bytes=8 << 30, ceiling=2 << 30)
    state = make_state(bank)
    run_one_tick(state, level=1, monkeypatch=monkeypatch)
    assert bank.calls == [(2 << 30, "dynamic_ceiling")]
    assert bank.protect_active_calls == [True]
    events = list(state.dashboard.memory_guard_events)
    assert events and events[-1]["action"] == "dynamic_ceiling"


def test_dynamic_ceiling_tick_restamps_in_flight_sessions(monkeypatch):
    # The activity pin is otherwise touched only at restore/put, so a turn
    # longer than its 600 s TTL would lose protect_active mid-generation
    # (xhigh turns measured 618-624 s on 2026-08-28). Each tick re-stamps
    # the live requests' sessions before enforcing the ceiling.
    bank = FakeDynamicBank(total=8 << 30, max_bytes=8 << 30, ceiling=2 << 30)
    bank.touched = []
    bank.touch_sessions = lambda ids: bank.touched.extend(ids)
    state = make_state(bank)
    state.dashboard.in_flight = SimpleNamespace(
        session_ids=lambda: ["ses_live"]
    )
    run_one_tick(state, level=1, monkeypatch=monkeypatch)
    assert bank.touched == ["ses_live"]
    assert bank.calls == [(2 << 30, "dynamic_ceiling")]


def test_dynamic_ceiling_within_slack_is_left_alone(monkeypatch):
    # 128 MiB over the ceiling is inside the 256 MiB slack: no churn.
    bank = FakeDynamicBank(
        total=(2 << 30) + (128 << 20), max_bytes=8 << 30, ceiling=2 << 30
    )
    state = make_state(bank)
    run_one_tick(state, level=1, monkeypatch=monkeypatch)
    assert bank.calls == []


def test_allocator_pressure_escalates_before_macos(monkeypatch):
    # macOS says normal, but the allocator sits at 99% of the Metal limit:
    # the guard must act as WARNING now, not minutes into the swap.
    bank = FakeBank(total=8 << 30, max_bytes=8 << 30)
    state = make_state(bank)
    state.metal_memory_caps = {"memory_limit_bytes": 100 << 30}
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {
            "ok": True,
            "active_memory_bytes": 95 << 30,
            "cache_memory_bytes": 4 << 30,
        },
    )
    run_one_tick(state, level=1, monkeypatch=monkeypatch)
    assert bank.calls == [(4 << 30, "memory_pressure_warning")]
    # Real pressure keeps take-anything semantics — no active protection.
    assert bank.protect_active_calls == [False]
    assert state.dashboard.last_memory_pressure_level == 2
    events = list(state.dashboard.memory_guard_events)
    assert events and events[-1]["level_source"] == "allocator"
    # The dashboard carries the attribution every tick (not only on guard
    # actions) so the app banner can name the culprit: engine footprint vs
    # an external process's allocation storm (2026-08-28 A/B receipt).
    assert state.dashboard.last_memory_pressure_source == "allocator"
    assert abs(state.dashboard.last_allocator_fraction - 0.99) < 1e-6


def test_macos_sourced_warning_stamps_external_attribution(monkeypatch):
    bank = FakeBank(total=8 << 30, max_bytes=8 << 30)
    state = make_state(bank)
    state.metal_memory_caps = {"memory_limit_bytes": 100 << 30}
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {
            "ok": True,
            "active_memory_bytes": 10 << 30,
            "cache_memory_bytes": 1 << 30,
        },
    )
    run_one_tick(state, level=2, monkeypatch=monkeypatch)
    assert state.dashboard.last_memory_pressure_level == 2
    # The allocator probe read a genuinely healthy fraction, so the
    # external attribution ("another process") is attested, not assumed.
    assert state.dashboard.last_memory_pressure_source == "macos"


def test_macos_warning_without_allocator_reading_stamps_unknown(monkeypatch):
    # No Metal caps: the allocator probe bails (fraction 0.0). The old
    # code still blamed "macos", and the app copy then asserted the
    # engine footprint was steady with nothing to back it. Now the
    # source is "unknown" and the banner stays neutral.
    bank = FakeBank(total=8 << 30, max_bytes=8 << 30)
    state = make_state(bank)
    run_one_tick(state, level=2, monkeypatch=monkeypatch)
    assert state.dashboard.last_memory_pressure_level == 2
    assert state.dashboard.last_memory_pressure_source == "unknown"


def test_tied_warning_blames_allocator(monkeypatch):
    # macOS WARNING and the allocator at 99% in the same tick: the old
    # strict > kept the "macos" attribution (banner: "another process...
    # the engine's own footprint is steady"), inverting the blame while
    # the engine itself sat at the wall. Ties at WARNING+ now name the
    # allocator.
    bank = FakeBank(total=8 << 30, max_bytes=8 << 30)
    state = make_state(bank)
    state.metal_memory_caps = {"memory_limit_bytes": 100 << 30}
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {
            "ok": True,
            "active_memory_bytes": 95 << 30,
            "cache_memory_bytes": 4 << 30,
        },
    )
    run_one_tick(state, level=2, monkeypatch=monkeypatch)
    assert state.dashboard.last_memory_pressure_level == 2
    assert state.dashboard.last_memory_pressure_source == "allocator"


def test_allocator_pressure_below_threshold_stays_normal():
    state = make_state(FakeBank(total=0, max_bytes=1 << 30))
    state.metal_memory_caps = {"memory_limit_bytes": 100 << 30}
    level, fraction = srv._allocator_pressure_level(state)
    # _mlx_memory_stats_live runs for real here; whatever it reports on a
    # quiet test process is far below 97% of a 100 GiB limit.
    assert level == 1
    assert fraction < 0.97


def test_is_allocation_failure_classifier():
    assert srv._is_allocation_failure(MemoryError("x"))
    assert srv._is_allocation_failure(
        RuntimeError(
            "[metal::malloc] Attempting to allocate 21474836480 bytes which is "
            "greater than the maximum allowed buffer size of 17179869184 bytes."
        )
    )
    assert srv._is_allocation_failure(
        RuntimeError(
            "[METAL] Command buffer execution failed: Insufficient Memory "
            "(kIOGPUCommandBufferCallbackErrorOutOfMemory)"
        )
    )
    assert not srv._is_allocation_failure(RuntimeError("shape mismatch"))
    assert not srv._is_allocation_failure(ValueError("failed to allocate"))


def test_allocation_failure_becomes_shed_plus_507():
    bank = FakeDynamicBank(total=8 << 30, max_bytes=8 << 30, ceiling=8 << 30)
    state = make_state(bank)
    state.memory_plan = SimpleNamespace(
        context_overcommitted=True,
        context_window_resolved=262_144,
        context_window_fit=196_608,
    )
    exc = srv._allocation_failure_http_exception(
        state, RuntimeError("Insufficient Memory")
    )
    assert exc.status_code == 507
    assert "insufficient memory" in str(exc.detail)
    # The advice names the user's own overcommit, not a generic tip.
    assert "196608" in str(exc.detail).replace(",", "")
    # The shed ran: bank asked to drop to half its effective budget.
    assert bank.calls and bank.calls[0] == (4 << 30, "allocation_failure")
    events = list(state.dashboard.memory_guard_events)
    assert events and events[-1]["action"] == "allocation_failure_shed"


# A fabricated entry's first token, one per name. It was ``hash(name) % 1000``:
# a string's hash is salted per process, so about once in 330 runs two of a
# test's three names drew the same number, the bank's table (keyed by token
# ids) held two entries where the test counted three, and the gate of 16
# November read 400 bytes for a live session of 800.
_FIRST_TOKEN = {
    name: number
    for number, name in enumerate(("old", "mid", "new", "live-a", "live-b", "idle-a"), start=1)
}


def test_bank_shrink_to_bytes_evicts_lru_first():
    from mtplx.session_bank import SessionBank

    bank = SessionBank(max_entries=8, max_bytes=1 << 30, per_session_max_bytes=1 << 30)
    # Fabricate three entries with staggered ages via the internal table:
    # shrink must drop the oldest-accessed first.
    from mtplx.session_bank import SessionBankEntry, CacheSnapshot

    def entry(name, last_access, nbytes):
        return SessionBankEntry(
            token_ids=(_FIRST_TOKEN[name], 2, 3),
            token_hash=name,
            model_path="/m",
            mtp_enabled=False,
            hidden_variant=None,
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=None,
            hidden=None,
            cache_ref=None,
            nbytes=nbytes,
            session_id=name,
            last_access_s=last_access,
        )

    # The bank's invariant: entries are keyed by their token_ids tuple.
    # (This test originally used string keys, which made _evict_entry's
    # pop-by-token_ids miss forever — shrink_to_bytes spun allocating
    # eviction-log records until the machine ran out of RAM.)
    fabricated = [
        entry("old", last_access=1.0, nbytes=400),
        entry("mid", last_access=2.0, nbytes=400),
        entry("new", last_access=3.0, nbytes=400),
    ]
    bank._entries = {e.token_ids: e for e in fabricated}
    evicted = bank.shrink_to_bytes(500)
    assert evicted == 2
    assert [e.session_id for e in bank._entries.values()] == ["new"]


def test_bank_shrink_protect_active_never_evicts_the_live_session():
    """Dynamic-ceiling semantics: idle sessions yield, the in-flight
    session's prefix chain survives even when the bank stays above target
    (2026-08-28 receipt: a 93k OpenCode session's own entries were walked
    to 0 bytes mid-request; the next turns re-prefilled for 54-57 s)."""
    import time as _time

    from mtplx.session_bank import CacheSnapshot, SessionBank, SessionBankEntry

    bank = SessionBank(max_entries=8, max_bytes=1 << 30, per_session_max_bytes=1 << 30)

    def entry(name, session, last_access, nbytes):
        return SessionBankEntry(
            token_ids=(_FIRST_TOKEN[name], 2, 3),
            token_hash=name,
            model_path="/m",
            mtp_enabled=False,
            hidden_variant=None,
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=None,
            hidden=None,
            cache_ref=None,
            nbytes=nbytes,
            session_id=session,
            last_access_s=last_access,
        )

    fabricated = [
        entry("live-a", "ses_live", last_access=1.0, nbytes=400),
        entry("live-b", "ses_live", last_access=2.0, nbytes=400),
        entry("idle-a", "ses_idle", last_access=3.0, nbytes=400),
    ]
    bank._entries = {e.token_ids: e for e in fabricated}
    bank._session_last_active = {"ses_live": _time.monotonic()}

    evicted = bank.shrink_to_bytes(0, reason="dynamic_ceiling", protect_active=True)

    # Only the idle session's entry went; the live chain survives above
    # target, so the bank ends over the ceiling by design.
    assert evicted == 1
    remaining = {e.session_id for e in bank._entries.values()}
    assert remaining == {"ses_live"}
    assert bank.total_nbytes == 800

    # Real pressure (protect_active omitted) still takes everything.
    evicted = bank.shrink_to_bytes(0, reason="memory_pressure_critical")
    assert evicted == 2
    assert bank.total_nbytes == 0


_GB = 1_000_000_000
_GIB = 1024**3
_RAM_128_GIB = 128 * _GIB


def _sys_reading(
    *,
    compressor_gb: float,
    available_gb: float = 19.2,
    free_gb: float | None = None,
    wired_gib: float = 80.0,
    at_s: float = 0.0,
    swap_bytes: int = 0,
):
    import mtplx.system_memory as sm

    available = int(round(available_gb * _GB))
    free = available if free_gb is None else min(available, int(round(free_gb * _GB)))
    return sm.SystemMemory(
        available_bytes=available,
        total_bytes=_RAM_128_GIB,
        level_percent=20,
        free_bytes=free,
        file_backed_bytes=max(0, available - free),
        wired_bytes=int(round(wired_gib * _GIB)),
        compressor_bytes=int(round(compressor_gb * _GB)),
        swap_used_bytes=int(swap_bytes),
        monotonic_s=float(at_s),
    )


def _run_ticks(state, readings, monkeypatch, *, on_tick=None):
    import mtplx.system_memory as sm

    monkeypatch.setattr(srv, "_memory_pressure_level", lambda: 1)
    monkeypatch.setattr(srv, "_SYSTEM_SHORT_INTERVAL_S", 0.001)
    idx = {"i": 0}

    def reader():
        i = idx["i"]
        if i >= len(readings):
            raise asyncio.CancelledError()
        idx["i"] = i + 1
        if on_tick is not None:
            on_tick(i)
        return readings[i]

    monkeypatch.setattr(sm, "_reader", reader)

    async def run():
        try:
            await srv._memory_pressure_loop(state, interval_s=0.001)
        except asyncio.CancelledError:
            pass

    asyncio.run(run())
    assert idx["i"] == len(readings)


def test_compressor_runaway_reclaims_above_abort_floor_without_arming_abort(monkeypatch):
    """128 GiB compressor runaway (3.6 -> 44.0 decimal GB, 19.2 GB available):
    promptly reclaims idle caches and MLX pool on active load while sparing
    active sessions, queuing no foreground work, and never arming abort."""
    from pathlib import Path
    import mlx.core as mx

    from mtplx.batching.cow_prefix import CowPrefixStore, PrefixIdentityKey
    from mtplx.engine_session import EngineSessionManager
    from mtplx.session_bank import SessionBank

    pending: dict[str, object] = {}
    tier = SimpleNamespace(
        put_entry=lambda *_a, **_kw: True, is_published=lambda _e: False
    )
    bank = SessionBank(
        cold_tier=tier, max_entries=16, max_bytes=12 * _GIB, per_session_max_bytes=10 * _GIB
    )
    bank.cold_enqueue_dispatch = lambda job: pending.__setitem__(job.coalesce_key, job)
    bank.cold_enqueue_cancel = lambda key: 1 if pending.pop(key, None) is not None else 0
    manager = EngineSessionManager(bank=bank, idle_ttl_s=3600)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)

    def put(sid: str, start: int, gib: int):
        return bank.put(
            runtime=runtime, token_ids=list(range(start, start + 500)), cache=[],
            logits=None, hidden=None, session_id=sid, nbytes_override=gib * _GIB,
        )

    # Orphaned queued persistence from an idle session already budget-evicted.
    orphan = put("orphan", 1, 8)
    busy_entry = put("busy", 10_000, 6)
    idle_entry = put("idle", 20_000, 4)
    assert orphan is not None and orphan.token_ids not in bank._entries
    assert "ssd_cold:orphan" in pending and bank.queued_persistence_bytes == 8 * _GIB

    cow = CowPrefixStore(max_bytes=1 << 30)
    idle_key = PrefixIdentityKey(token_prefix_hash="idle-cow", prefix_tokens=256, execution_profile_digest="p1")
    live_key = PrefixIdentityKey(token_prefix_hash="live-cow", prefix_tokens=256, execution_profile_digest="p1")
    cow.publish(idle_key, [object()], bytes_per_page_override=1024)
    cow.publish(live_key, [object()], bytes_per_page_override=1024)
    lease = cow.acquire_lease(live_key, slot_id=1)
    assert lease is not None

    fg_submits: list[object] = []
    clear_calls: list[bool] = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clear_calls.append(True))
    monkeypatch.setattr(srv, "_engine_busy_signal", lambda _state: True)

    session = manager.get_or_create("busy")
    assert session.try_begin_generation()
    state = SimpleNamespace(
        sessions=manager,
        dashboard=SimpleNamespace(last_memory_pressure_level=0),
        v3_cow_prefix_store=cow,
        model_scheduler=SimpleNamespace(
            _shutdown=False, submit_foreground=lambda *a, **kw: fg_submits.append((a, kw))
        ),
    )
    readings = [
        _sys_reading(compressor_gb=3.6, available_gb=19.2, free_gb=6.0, at_s=0.0),
        *[_sys_reading(compressor_gb=44.0, available_gb=19.2, free_gb=6.0, at_s=10.0 + 2.0 * i) for i in range(4)],
    ]
    try:
        _run_ticks(state, readings, monkeypatch)
    finally:
        session.end_generation()
        lease.release()

    trims = [e for e in getattr(state.dashboard, "memory_guard_events", ()) if e.get("action") == "pressure_trim"]
    assert len(trims) == 1  # existing guard cadence: once on rising edge, no per-tick thrash
    assert trims[0]["level"] == 4 and trims[0]["level_source"] == "system_available"
    assert trims[0]["system_compressor_runaway"] is True
    assert trims[0]["queued_persistence_released_bytes"] == 8 * _GIB
    assert trims[0]["cow_prefix_released_bytes"] == 1024
    assert idle_entry.token_ids not in bank._entries and busy_entry.token_ids in bank._entries
    assert "ssd_cold:orphan" not in pending and "ssd_cold:idle" not in pending and "ssd_cold:busy" in pending
    assert cow.lookup(idle_key) is None and cow.lookup(live_key) is not None
    assert len(clear_calls) == 1 and fg_submits == []
    assert not srv._pressure_abort_requested(state)


def test_healthy_idle_and_quiet_reset_do_not_false_trigger_runaway(monkeypatch):
    import mlx.core as mx

    clear_calls = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clear_calls.append(True))

    # 1. Idle desktop compression from boot (3.6 -> 44.0 GB) never trims and
    # never seeds a false idle baseline for the first active request.
    busy_flag = {"active": False}
    monkeypatch.setattr(srv, "_engine_busy_signal", lambda _state: busy_flag["active"])
    bank = FakeBank(total=8 * _GIB, max_bytes=8 * _GIB)
    state = make_state(bank)
    readings = [
        _sys_reading(compressor_gb=3.6, available_gb=19.2, free_gb=6.0, at_s=0.0),
        _sys_reading(compressor_gb=44.0, available_gb=19.2, free_gb=6.0, at_s=20.0),
        _sys_reading(compressor_gb=44.0, available_gb=19.2, free_gb=6.0, at_s=30.0),
    ]
    _run_ticks(
        state,
        readings,
        monkeypatch,
        on_tick=lambda i: busy_flag.__setitem__("active", i >= 2),
    )
    assert bank.calls == []
    assert clear_calls == []
    assert state.dashboard.last_memory_pressure_level == 1

    # 2. Idle ticks during a >5 min quiet gap must not extend CompressorEpisode's
    # clock: resuming active work at 25.0 GB starts a fresh episode.
    busy_schedule = [True, False, False, True]
    bank2 = FakeBank(total=8 * _GIB, max_bytes=8 * _GIB)
    state2 = make_state(bank2)
    readings2 = [
        _sys_reading(compressor_gb=3.6, available_gb=19.2, free_gb=6.0, at_s=0.0),
        _sys_reading(compressor_gb=12.0, available_gb=19.2, free_gb=6.0, at_s=150.0),
        _sys_reading(compressor_gb=20.0, available_gb=19.2, free_gb=6.0, at_s=290.0),
        _sys_reading(compressor_gb=25.0, available_gb=19.2, free_gb=6.0, at_s=305.0),
    ]
    _run_ticks(
        state2,
        readings2,
        monkeypatch,
        on_tick=lambda i: busy_flag.__setitem__("active", busy_schedule[i]),
    )
    assert bank2.calls == []
    assert clear_calls == []
    assert state2.dashboard.last_memory_pressure_level == 1


def test_sufficient_hold_and_real_abort_unchanged(monkeypatch):
    import mlx.core as mx

    clear_calls = []
    monkeypatch.setattr(mx, "clear_cache", lambda: clear_calls.append(True))
    monkeypatch.setattr(srv, "_engine_busy_signal", lambda _state: True)

    # 1. Sub-runaway growth on a heavy desktop (+14.0 GB < 16 GiB) stays normal.
    bank = FakeBank(total=8 * _GIB, max_bytes=8 * _GIB)
    state = make_state(bank)
    _run_ticks(
        state,
        [
            _sys_reading(compressor_gb=30.0, available_gb=19.2, free_gb=6.0, at_s=0.0),
            _sys_reading(compressor_gb=44.0, available_gb=19.2, free_gb=6.0, at_s=20.0),
        ],
        monkeypatch,
    )
    assert bank.calls == []
    assert clear_calls == []
    assert state.dashboard.last_memory_pressure_level == 1
    assert not srv._pressure_abort_requested(state)

    # 2. Pool-sufficient abort hold below abort floor still suppresses abort.
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {"ok": True, "active_memory_bytes": 50 * _GIB, "cache_memory_bytes": 6 * _GIB},
    )
    state_pool = make_state(FakeBank(total=0, max_bytes=8 * _GIB))
    _run_ticks(
        state_pool,
        [
            _sys_reading(compressor_gb=4.0, available_gb=2.0, free_gb=2.0, wired_gib=80.0, at_s=float(i))
            for i in range(4)
        ],
        monkeypatch,
    )
    assert not srv._pressure_abort_requested(state_pool)

    # 3. Real abort (below abort floor with empty pool) still arms after 3 ticks.
    monkeypatch.setattr(
        srv,
        "_mlx_memory_stats_live",
        lambda: {"ok": True, "active_memory_bytes": 50 * _GIB, "cache_memory_bytes": 0},
    )
    state_abort = make_state(FakeBank(total=0, max_bytes=8 * _GIB))
    _run_ticks(
        state_abort,
        [
            _sys_reading(compressor_gb=4.0, available_gb=2.0, free_gb=2.0, wired_gib=80.0, at_s=float(i))
            for i in range(srv._PRESSURE_ABORT_TICKS)
        ],
        monkeypatch,
    )
    assert srv._pressure_abort_requested(state_abort)

    # 4. Real compressor_full (>=32 GiB compressed, free < abort floor, growing) still arms.
    state_full = make_state(FakeBank(total=0, max_bytes=8 * _GIB))
    _run_ticks(
        state_full,
        [
            _sys_reading(
                compressor_gb=40.0 + 0.5 * i,
                available_gb=19.2,
                free_gb=2.0,
                wired_gib=80.0,
                at_s=float(i),
            )
            for i in range(srv._PRESSURE_ABORT_TICKS + 1)
        ],
        monkeypatch,
    )
    assert srv._pressure_abort_requested(state_full)
