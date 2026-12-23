"""CPU-only regression tests for Wave 2A-5 concurrency scaling unlock (Qwen4-35B B=16..64).

Covers all 4 verified Cell 3C wall-time fixes without touching GPU or loading models:
1. ColdTier SQLite/in-memory GDN boundary index (0 payload.json reads across 150 entries, <5 ms)
   + maybe_prefetch_ssd capacity-first gate, (slot, bank_epoch) negative-probe cache, and <256-tok skip.
2. Physics-based packed multi-request prefill on 64-client Turn-1 & Turn-2 waves with live decoders
   (K >= 4 packed slots/batch, 0 Turn-2 serial B=1 collapse) while keeping B=1 solo, B<=4 stutter
   (p95 <= 80 ms, 0 freezes >= 250 ms), and 24-client warm-restore < 250 ms intact.
3. Physical-footprint PLE headroom gate on finishing-slot COW materialization (immune to macOS
   purgeable available_bytes inflation) + redundant high-B shared-COW skip + B<=4 warm hit intact.
4. moe_grouped_verify staged_nax M=48/64 exact-router retry without loosening Class-C tolerances.
"""

from __future__ import annotations

import builtins
import functools
import sqlite3
import threading
import time
import types
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache

from mtplx.batching.admission import Qwen4PagedCapacity
from mtplx.batching.v3_scheduler import (
    PackedPrefillBatch,
    Qwen4ConcurrentBatchCoordinator,
    V3ContinuousScheduler,
    V3PrefillStepResult,
    V3RequestSpec,
    V3SchedulerConfig,
)
from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.kernels import launch_cuts
from mtplx.kernels import moe_grouped_verify as mgv
from mtplx.server import openai as openai_mod
from mtplx.session_bank import (
    BANK_SCHEMA_VERSION,
    CacheSnapshot,
    SessionBank,
    SessionBankEntry,
    compute_ple_aware_bank_ceiling_bytes,
    token_prefix_hash,
)

GIB = 1024**3
MIB = 1024**2


@pytest.fixture(autouse=True)
def _force_cpu_device() -> Any:
    """Guarantee every test in this module runs strictly on CPU."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _make_recurrent_entry(
    token_ids: tuple[int, ...],
    boundaries: list[int],
    *,
    with_hidden: bool = False,
    mtp_enabled: bool = False,
) -> SessionBankEntry:
    """Synthetic recurrent SessionBankEntry matching Qwen4-35B GDN boundary shape."""
    c_kv = KVCache()
    c_kv.keys = mx.zeros((1, 2, len(token_ids), 8), dtype=mx.float16)
    c_kv.values = mx.zeros((1, 2, len(token_ids), 8), dtype=mx.float16)
    c_kv.offset = len(token_ids)
    c_gdn = ArraysCache(size=2)
    c_gdn[0] = mx.zeros((1, 4, 4), dtype=mx.float16)
    c_gdn[1] = mx.zeros((1, 4, 4), dtype=mx.float16)

    gdn_bounds = []
    for pos in boundaries:
        rec = ArraysCache(size=2)
        rec[0] = mx.zeros((1, 4, 4), dtype=mx.float16)
        rec[1] = mx.zeros((1, 4, 4), dtype=mx.float16)
        snap = CacheSnapshot(states=(None, rec.state), meta_states=(None, rec.meta_state))
        hid = mx.zeros((1, 1, 8), dtype=mx.float16) if with_hidden else None
        gdn_bounds.append((int(pos), snap, hid))

    tok_tuple = tuple(int(t) for t in token_ids)
    mtp_snap = None
    if with_hidden:
        c_mtp = KVCache()
        c_mtp.keys = mx.zeros((1, 2, len(token_ids), 8), dtype=mx.float16)
        c_mtp.values = mx.zeros((1, 2, len(token_ids), 8), dtype=mx.float16)
        c_mtp.offset = len(token_ids)
        mtp_snap = CacheSnapshot(states=(c_mtp.state,), meta_states=(c_mtp.meta_state,))
    return SessionBankEntry(
        token_ids=tok_tuple,
        token_hash=token_prefix_hash(tok_tuple),
        model_path="qwen4-35b",
        mtp_enabled=bool(mtp_enabled),
        hidden_variant=None,
        cache_snapshot=CacheSnapshot(
            states=(c_kv.state, c_gdn.state),
            meta_states=(c_kv.meta_state, c_gdn.meta_state),
        ),
        logits=mx.zeros((1, 1, 16), dtype=mx.float16),
        hidden=mx.zeros((1, 1, 8), dtype=mx.float16) if with_hidden else None,
        mtp_history_snapshot=mtp_snap,
        snapshot_epoch=1,
        mtp_snapshot_epoch=1 if with_hidden else None,
        gdn_boundaries=gdn_bounds,
        has_recurrent=True,
        session_id="bench-agent",
        nbytes=4096,
        bank_schema_version=BANK_SCHEMA_VERSION,
        execution_profile_digest="cpu-test",
        kv_layout="token_major",
        compute_mode="lossless",
    )


def test_w2a5_cold_tier_boundary_index_zero_payload_reads_150_entries_under_5ms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """150 cold entries with GDN boundaries: 0 payload.json opens and < 5 ms per partial lookup."""
    cold_dir = tmp_path / "cold150"
    cold = SessionBankColdTier(
        base_dir=cold_dir,
        mode="on",
        max_bytes=512 * MIB,
        min_prefix_tokens=64,
    )
    shared = tuple(range(1, 301))  # 300 shared tokens
    try:
        # Store 150 distinct cold entries sharing a 300-token prefix with boundaries at [128, 256, 290, 320].
        # All 150 share mtp_enabled=True so every partial scan evaluates ALL 150 manifest rows.
        for i in range(150):
            toks = shared + tuple(10_000 + i * 100 + j for j in range(40))
            entry = _make_recurrent_entry(
                toks, [128, 256, 290, 320], with_hidden=(i % 3 == 0), mtp_enabled=True
            )
            assert cold.put_entry(entry) is True
            if (i + 1) % 32 == 0:
                assert cold.flush(timeout_s=15.0)
        assert cold.flush(timeout_s=15.0)
        assert int(cold.stats().get("entries", 0)) == 150

        # Query with 300 shared tokens + unique suffix and min_tokens=295:
        # every row has CPL=300 >= 295, none has a boundary in [295, 300] (worst-case scan!).
        query_miss = list(shared) + [999_001 + j for j in range(32)]
        # Also test a valid partial hit (boundary 290 in [260, 300]) and hidden-required hit.
        query_hit = list(shared) + [888_001 + j for j in range(32)]

        # Re-open a fresh ColdTier from disk to prove SQLite columns avoid disk payload scans even after restart!
        cold.close(flush=True)
        cold2 = SessionBankColdTier(
            base_dir=cold_dir,
            mode="on",
            max_bytes=512 * MIB,
            min_prefix_tokens=64,
        )
        try:
            payload_opens: list[str] = []
            owner_tid = threading.get_ident()
            real_open = builtins.open
            real_read_text = Path.read_text

            def _spy_open(file: Any, *args: Any, **kwargs: Any):
                if threading.get_ident() == owner_tid and str(file).endswith("payload.json"):
                    payload_opens.append(str(file))
                return real_open(file, *args, **kwargs)

            def _spy_read_text(self_p: Path, *args: Any, **kwargs: Any) -> str:
                if threading.get_ident() == owner_tid and self_p.name == "payload.json":
                    payload_opens.append(str(self_p))
                return real_read_text(self_p, *args, **kwargs)

            monkeypatch.setattr(builtins, "open", _spy_open)
            monkeypatch.setattr(Path, "read_text", _spy_read_text)

            # Wait for background startup orphan sweep so disk/SQLite aren't contended during timing.
            for _ in range(200):
                if not getattr(cold2, "_orphan_cleanup_running", False):
                    break
                time.sleep(0.01)

            # Warm manifest token cache once, then measure worst-case 150-entry partial scan.
            cold2.best_partial_prefix_metadata(
                query_miss,
                min_restore_point=295,
                min_matched_tokens=64,
                block_min_matched_tokens=64,
                model_path="qwen4-35b",
                mtp_enabled=True,
                require_mtp_history=False,
            )
            payload_opens.clear()

            # Measure median of 3 calls to reject single-tick OS jitter while keeping strict < 5 ms gate.
            miss_times_ms: list[float] = []
            for _ in range(3):
                t0 = time.perf_counter()
                miss_meta = cold2.best_partial_prefix_metadata(
                    query_miss,
                    min_restore_point=295,
                    min_matched_tokens=64,
                    block_min_matched_tokens=64,
                    model_path="qwen4-35b",
                    mtp_enabled=True,
                    require_mtp_history=False,
                )
                miss_times_ms.append((time.perf_counter() - t0) * 1000.0)
                assert miss_meta is None
            elapsed_ms = sorted(miss_times_ms)[1]
            assert payload_opens == [], f"Unexpected payload.json opens: {payload_opens[:5]}"
            assert elapsed_ms < 5.0, f"150-entry partial scan took {elapsed_ms:.2f} ms (limit < 5 ms)"

            t1 = time.perf_counter()
            hit_meta = cold2.best_partial_prefix_metadata(
                query_hit,
                min_restore_point=260,
                min_matched_tokens=64,
                block_min_matched_tokens=64,
                model_path="qwen4-35b",
                mtp_enabled=True,
                require_mtp_history=False,
            )
            hit_ms = (time.perf_counter() - t1) * 1000.0
            assert hit_meta is not None
            assert int(hit_meta["restore_point"]) == 290
            assert payload_opens == [], f"Unexpected payload.json opens on hit: {payload_opens[:5]}"
            assert hit_ms < 5.0, f"150-entry partial hit took {hit_ms:.2f} ms (limit < 5 ms)"

            # Verify require_mtp_history filters to entries with hidden boundaries, still 0 opens.
            hid_meta = cold2.best_partial_prefix_metadata(
                query_hit,
                min_restore_point=260,
                min_matched_tokens=64,
                block_min_matched_tokens=64,
                model_path="qwen4-35b",
                mtp_enabled=True,
                require_mtp_history=True,
            )
            assert hid_meta is not None
            assert int(hid_meta["restore_point"]) == 290
            assert payload_opens == []
        finally:
            cold2.close(flush=True)
    finally:
        cold.close(flush=True)


def test_w2a5_cold_tier_legacy_sqlite_migration_and_lazy_backfill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy DBs without boundary columns migrate cleanly, backfill once, then open 0 files."""
    cold_dir = tmp_path / "cold_legacy"
    cold = SessionBankColdTier(
        base_dir=cold_dir,
        mode="on",
        max_bytes=128 * MIB,
        min_prefix_tokens=64,
    )
    shared = tuple(range(1, 301))
    entry = _make_recurrent_entry(shared + tuple(range(500, 540)), [128, 256, 288])
    assert cold.put_entry(entry) is True
    assert cold.flush(timeout_s=10.0)
    cold.close(flush=True)

    # Simulate a legacy manifest.sqlite where the new columns are NULL (as after ALTER TABLE).
    db_path = cold_dir / "manifest.sqlite"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "UPDATE entries SET has_recurrent = NULL, "
            "gdn_boundary_positions_json = NULL, "
            "gdn_boundary_hidden_positions_json = NULL, "
            "payload_mtime_ns = NULL"
        )
        conn.commit()

    cold_mig = SessionBankColdTier(
        base_dir=cold_dir,
        mode="on",
        max_bytes=128 * MIB,
        min_prefix_tokens=64,
    )
    try:
        payload_opens: list[str] = []
        owner_tid = threading.get_ident()
        real_open = builtins.open
        real_read_text = Path.read_text

        def _spy_open(file: Any, *args: Any, **kwargs: Any):
            if threading.get_ident() == owner_tid and str(file).endswith("payload.json"):
                payload_opens.append(str(file))
            return real_open(file, *args, **kwargs)

        def _spy_read_text(self_p: Path, *args: Any, **kwargs: Any) -> str:
            if threading.get_ident() == owner_tid and self_p.name == "payload.json":
                payload_opens.append(str(self_p))
            return real_read_text(self_p, *args, **kwargs)

        monkeypatch.setattr(builtins, "open", _spy_open)
        monkeypatch.setattr(Path, "read_text", _spy_read_text)

        q = list(shared) + [777, 778, 779]
        # First call lazily reads payload.json ONCE and backfills manifest.sqlite.
        meta1 = cold_mig.best_partial_prefix_metadata(
            q,
            min_restore_point=250,
            min_matched_tokens=64,
            block_min_matched_tokens=64,
            model_path="qwen4-35b",
            mtp_enabled=False,
        )
        assert meta1 is not None and int(meta1["restore_point"]) == 288
        assert len(payload_opens) == 1

        # Second call opens 0 payload.json files!
        payload_opens.clear()
        meta2 = cold_mig.best_partial_prefix_metadata(
            q,
            min_restore_point=250,
            min_matched_tokens=64,
            block_min_matched_tokens=64,
            model_path="qwen4-35b",
            mtp_enabled=False,
        )
        assert meta2 is not None and int(meta2["restore_point"]) == 288
        assert payload_opens == []
    finally:
        cold_mig.close(flush=True)


def test_w2a5_maybe_prefetch_ssd_capacity_gate_epoch_neg_cache_and_256_skip(
    tmp_path: Path,
) -> None:
    """maybe_prefetch_ssd gates on inflight BEFORE plan_restore, caches neg probes per epoch, skips <256."""
    cold = SessionBankColdTier(
        base_dir=tmp_path / "cold_prefetch",
        mode="on",
        max_bytes=128 * MIB,
        min_prefix_tokens=64,
    )
    bank = SessionBank(
        max_entries=16,
        max_bytes=64 * MIB,
        cold_tier=cold,
        execution_profile_digest="cpu-test",
        kv_layout="token_major",
        compute_mode="lossless",
    )
    try:
        drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
        drv._lock = threading.Lock()
        drv._prefetch_lock = threading.Lock()
        drv._ssd_prefetch_inflight = {}
        drv._ssd_prefetch_neg_cache = {}
        drv._ssd_prefetch_executor = None
        drv._ssd_prefetch_max_inflight = 2
        drv._ssd_prefetch_timeout_s = 10.0
        drv._ssd_prefetch_event = threading.Event()
        drv.ssd_prefetch_started = 0
        drv.ssd_prefetch_hits = 0
        drv.ssd_prefetch_cancelled = 0
        drv.ssd_prefetch_yields = 0
        drv.ssd_prefetch_timeouts = 0
        drv._active_donor_holds = {}
        drv._active_bank_donor_releases = {}
        drv._active_slot_ids = (99,)
        drv._live_slots = {}
        drv.state = types.SimpleNamespace(
            session_bank=bank,
            runtime=types.SimpleNamespace(model_path="qwen4-35b", mtp_enabled=False),
            v3_scheduler=None,
        )
        drv._has_mtp = lambda _slot=None: False
        drv._session_bank_identity = lambda _slot: {
            "session_id": "s1",
            "hidden_variant": None,
            "template_hash": None,
            "mtp_history_policy": None,
            "draft_head_identity": None,
            "policy_fingerprint": None,
            "kv_layout": "token_major",
        }
        drv._slot_cow_prefix_floor = lambda _slot: 0

        plan_calls: list[dict[str, Any]] = []
        orig_plan_restore = bank.plan_restore

        @functools.wraps(orig_plan_restore)
        def _spy_plan_restore(*args: Any, **kwargs: Any):
            plan_calls.append(dict(kwargs))
            return orig_plan_restore(*args, **kwargs)

        bank.plan_restore = _spy_plan_restore  # type: ignore[method-assign]

        def _mk_slot(sid: int, prompt_len: int, *, gen: int = 1) -> Any:
            return types.SimpleNamespace(
                slot_id=sid,
                generation=gen,
                prompt_ids=tuple(range(1, prompt_len + 1)),
                prompt_len=prompt_len,
                prompt_tokens_done=0,
                is_terminal=False,
                cancel_event=threading.Event(),
                metadata={"generation_kwargs": {"session_bank": bank}},
                cow_view=None,
            )

        # 1) Saturated inflight: MUST NOT call plan_restore() at all!
        fake_t1 = types.SimpleNamespace(done=threading.Event(), cancelled=False, consumed=False, started_s=time.monotonic())
        fake_t2 = types.SimpleNamespace(done=threading.Event(), cancelled=False, consumed=False, started_s=time.monotonic())
        drv._ssd_prefetch_inflight[101] = fake_t1
        drv._ssd_prefetch_inflight[102] = fake_t2
        s_sat = _mk_slot(1, 600)
        res_sat = drv.maybe_prefetch_ssd(s_sat)
        assert res_sat is False
        assert len(plan_calls) == 0, f"plan_restore ran while saturated: {plan_calls}"
        assert drv.slot_has_cached_ssd_negative_probe(s_sat) is False
        drv._ssd_prefetch_inflight.clear()

        # 2) Negative probe caching per (slot_id, bank_epoch):
        s_neg = _mk_slot(2, 600)
        res_1 = drv.maybe_prefetch_ssd(s_neg)
        assert res_1 is False
        assert len(plan_calls) == 1
        assert drv.slot_has_cached_ssd_negative_probe(s_neg) is True

        # Repeating on the same bank epoch MUST NOT call plan_restore again!
        res_2 = drv.maybe_prefetch_ssd(s_neg)
        assert res_2 is False
        assert len(plan_calls) == 1

        # Committing a new cold entry bumps cold_tier.store_generation -> re-probes once!
        epoch_before = bank.cold_tier_epoch
        cold_entry = _make_recurrent_entry(tuple(range(9000, 9300)), [128, 256])
        assert cold.put_entry(cold_entry) is True
        assert cold.flush(timeout_s=10.0)
        assert bank.cold_tier_epoch > epoch_before
        assert drv.slot_has_cached_ssd_negative_probe(s_neg) is False

        res_3 = drv.maybe_prefetch_ssd(s_neg)
        assert res_3 is False
        assert len(plan_calls) == 2
        assert drv.slot_has_cached_ssd_negative_probe(s_neg) is True

        # 3) Remaining after RAM/COW < 256 skips partial SSD scan completely!
        partial_calls: list[int] = []
        orig_partial = cold.best_partial_prefix_metadata

        def _spy_partial(*args: Any, **kwargs: Any):
            partial_calls.append(1)
            return orig_partial(*args, **kwargs)

        cold.best_partial_prefix_metadata = _spy_partial  # type: ignore[method-assign]
        s_short_rem = _mk_slot(3, 600)
        drv._slot_cow_prefix_floor = lambda _slot: 450  # remaining = 150 < 256!
        res_short = drv.maybe_prefetch_ssd(s_short_rem)
        assert res_short is False
        assert partial_calls == [], "Partial SSD search must be skipped when remaining_after_cow < 256"

        # Also prove RAM-bank reuse leaving < 256 tokens skips partial SSD search inside plan_restore()!
        drv._slot_cow_prefix_floor = lambda _slot: 0
        c_ram_kv = KVCache()
        c_ram_kv.keys = mx.zeros((1, 2, 450, 8), dtype=mx.float16)
        c_ram_kv.values = mx.zeros((1, 2, 450, 8), dtype=mx.float16)
        c_ram_kv.offset = 450
        inserted = bank.put(
            runtime=drv.state.runtime,
            token_ids=list(range(1, 451)),
            cache=[c_ram_kv],
            logits=mx.zeros((1, 1, 16), dtype=mx.float16),
            hidden=None,
            session_id="s1",
            kv_layout="token_major",
        )
        assert inserted is not None
        s_ram_short = _mk_slot(4, 600)
        res_ram_short = drv.maybe_prefetch_ssd(s_ram_short)
        assert res_ram_short is False
        assert partial_calls == [], "Partial SSD search must be skipped when remaining_after_ram < 256"
    finally:
        cold.close(flush=True)


def test_w2a5_64_client_turn1_turn2_packs_k_ge_4_while_preserving_b1_b4_and_24lane() -> None:
    """64-client Turn-1 & Turn-2 waves pack K >= 4 with live decoders; B=1/B<=4/B=24 stay safe."""
    import inspect
    from tests import test_v32_n4_scheduler_stutter_and_recovery as n

    test_fn = n.test_wide_16_and_24_client_warm_restore_keeps_decode_gaps_under_235ms
    src = (
        inspect.getsource(test_fn).split("    # Strict < 250 ms")[0]
        + "    return cfg_moe, _WideWarmHooks, _moe35b_prefill_s\n"
    )
    env = dict(vars(n))
    exec(src, env)
    cfg_base, hooks_cls, cost = env[test_fn.__name__]()

    def _run_wave(
        n_clients: int,
        *,
        restore_toks: int,
        suffix: int,
        restore_s: float,
        max_tokens: int = 32,
        verify_width: int = 1,
    ) -> dict[str, Any]:
        clock = n._FakeClock()
        h = hooks_cls(clock, n_clients, verify_width=verify_width)
        cfg = replace(cfg_base, max_lanes=max(n_clients, 24), enable_cow_prefix=False)
        sched = V3ContinuousScheduler(config=cfg, hooks=h, clock=clock)

        packed_sizes: list[int] = []
        live_packed_sizes_ge4_cands: list[int] = []
        serial_calls = 0

        class _Synthetic35B:
            model = types.SimpleNamespace(
                embed_tokens=lambda ids: mx.zeros((*ids.shape, 8)),
                _last_widened=None,
            )

            def make_cache(self):
                return [KVCache(), ArraysCache(size=2)]

            def __call__(self, x: Any, cache: Any, **_kw: Any):
                nonlocal serial_calls
                serial_calls += 1
                start = int(cache[0].offset)
                cache[0].offset += int(x.shape[1])
                clock.advance(cost(int(x.shape[1]), start))
                return mx.zeros((1, int(x.shape[1]), 16))

            def forward_packed_prefill(self, ids: Any, parts: Any, caches: Any, return_hidden: bool):
                packed_sizes.append(len(parts))
                starts = []
                for c, p in zip(caches, parts):
                    starts.append(int(c[0].offset))
                    c[0].offset += int(p.end - p.start)
                clock.advance(cost(len(ids), max(starts)))
                logits = [mx.zeros((1, 1, 16)) if p.is_final_chunk else None for p in parts]
                if return_hidden:
                    return logits, [mx.zeros((1, p.end - p.start, 8)) for p in parts]
                return logits

        model = _Synthetic35B()
        state = types.SimpleNamespace(
            runtime=types.SimpleNamespace(
                model=model,
                model_path="qwen4",
                mtp_enabled=False,
                qwen4_fixed_m4_compiled_verify=False,
            ),
            args=types.SimpleNamespace(
                generation_mode="ar",
                preserve_thinking="on",
                strip_assistant_reasoning_history=False,
            ),
            lock=threading.Lock(),
            sessions=None,
            session_bank=SessionBank(),
            v3_scheduler=types.SimpleNamespace(scheduler=sched),
        )
        drv = openai_mod._Qwen4BatchedExecutionDriver(state, model, model)

        def _fake_restore(*, slot: Any, **_kw: Any):
            if restore_toks <= 0:
                return None, 0
            c = model.make_cache()
            c[0].offset = restore_toks
            clock.advance(restore_s)
            return (
                types.SimpleNamespace(
                    cache=c,
                    logits=None,
                    hidden=None,
                    mtp_history_cache=None,
                    entry=types.SimpleNamespace(gdn_boundaries=(), has_recurrent=False),
                    cache_source="ram",
                    restore_mode="clone",
                ),
                restore_toks,
            )

        drv._restore_v3_best_prefix = _fake_restore
        coord = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=drv.prefill_fn,
            prefill_packed_fn=drv.prefill_packed_fn,
            batched_decode_fn=drv.batched_decode_fn,
            free_slot_state_fn=drv.free_slot_state_fn,
        )
        bridge = object.__new__(openai_mod._ServerV3SchedulerHooks)
        bridge.state = state
        bridge.qwen4_coordinator = coord
        bridge.qwen4_driver = drv

        def _note(slot: Any, res: Any):
            if res.first_token_emitted:
                h.decode_times.setdefault(slot.request_id, []).append(clock.t)
            return res

        def _packed_batch(b: Any):
            r = bridge.prefill_packed_batch(b)
            computing = sum(1 for res in r.values() if int(res.tokens_consumed) > 0)
            if b.has_live_decoders and len(b.slots) >= 4 and computing >= 2:
                live_packed_sizes_ge4_cands.append(computing)
            for sl in b.slots:
                if sl.slot_id in r:
                    _note(sl, r[sl.slot_id])
            return r

        h.prefill_chunk = lambda slot, **kw: _note(slot, bridge.prefill_chunk(slot, **kw))
        h.supports_packed_prefill = bridge.supports_packed_prefill
        h.prefill_packed_batch = _packed_batch

        slots = [
            sched.submit(
                V3RequestSpec(
                    request_id=f"c_{i}",
                    prompt_ids=[42] * max(0, restore_toks) + [200 + i] * suffix,
                    max_tokens=max_tokens,
                    verify_width=verify_width,
                    metadata={
                        "generation_kwargs": {
                            "commit_prompt_prefix_to_bank": False,
                            "commit_final_state_to_bank": False,
                            "capture_final_state": False,
                        }
                    },
                )
            )
            for i in range(n_clients)
        ]
        with patch.object(
            openai_mod, "time", types.SimpleNamespace(perf_counter=clock, monotonic=clock)
        ):
            sched.run_until_idle(max_steps=4000)

        assert all(s.is_terminal and s.error is None and s.tokens_generated == max_tokens for s in slots)
        gaps = [
            (b - a) * 1000.0
            for sl in slots
            for ts in [h.decode_times[sl.request_id]]
            for a, b in zip(ts, ts[1:])
        ]
        gaps_sorted = sorted(gaps)
        p95 = gaps_sorted[min(len(gaps_sorted) - 1, int(0.95 * len(gaps_sorted)))] if gaps_sorted else 0.0
        stats_dict = sched.stats.to_dict()
        return {
            "packed_sizes": packed_sizes,
            "live_packed_sizes_ge4_cands": live_packed_sizes_ge4_cands,
            "serial_calls": serial_calls,
            "packed_batches": sched.stats.packed_prefill_batches,
            "packed_slots_total": sched.stats.packed_prefill_slots_total,
            "stats_dict_slots_total": stats_dict["packed_prefill_slots_total"],
            "drv_packed_batches": drv.packed_prefill_batches,
            "drv_packed_slots_total": drv.packed_prefill_slots_total,
            "max_gap_ms": max(gaps) if gaps else 0.0,
            "p95_gap_ms": p95,
            "freezes_250ms": sum(g >= 250.0 for g in gaps),
        }

    # 1) 64-client Turn-2 wave (13,674 warm + 550 suffix, 5 ms COW restore) with live decoders:
    #    MUST pack K >= 4 live computing slots per PackedPrefillBatch with near-zero serial fallback!
    t2_64 = _run_wave(64, restore_toks=13674, suffix=550, restore_s=0.005, max_tokens=24)
    assert t2_64["packed_batches"] >= 10
    assert t2_64["packed_slots_total"] == t2_64["stats_dict_slots_total"] >= 60
    assert t2_64["drv_packed_batches"] == t2_64["packed_batches"]
    assert t2_64["drv_packed_slots_total"] == t2_64["packed_slots_total"]
    assert sum(1 for k in t2_64["live_packed_sizes_ge4_cands"] if k >= 4) >= 10
    assert t2_64["serial_calls"] <= 4, f"Turn-2 collapsed to serial B=1: {t2_64['serial_calls']} calls"

    # 2) 64-client Turn-2 wave with slow 50 ms RAM-clone restore (triggers restore-yield batching):
    #    Explicitly measure LIVE (has_live_decoders=True) packed spans (never masked by Turn-1 pre-decode!).
    t2_64_slow = _run_wave(64, restore_toks=13674, suffix=550, restore_s=0.050, max_tokens=64)
    assert t2_64_slow["packed_batches"] >= 20
    assert t2_64_slow["packed_slots_total"] >= 80
    assert sum(1 for k in t2_64_slow["live_packed_sizes_ge4_cands"] if k >= 4) >= 15, (
        f"Slow Turn-2 underpacked live calls: {t2_64_slow['live_packed_sizes_ge4_cands']}"
    )
    assert t2_64_slow["serial_calls"] <= 6, f"Slow Turn-2 serial fallback: {t2_64_slow['serial_calls']}"

    # 3) 64-client Turn-1 cold wave (no prior restore, 1,024-token prompts):
    t1_64 = _run_wave(64, restore_toks=0, suffix=1024, restore_s=0.0, max_tokens=16)
    assert t1_64["packed_batches"] >= 10
    assert sum(1 for k in t1_64["live_packed_sizes_ge4_cands"] if k >= 4) >= 10
    assert t1_64["serial_calls"] <= 4

    # 4) Solo B=1 untouched (0 packed batches):
    solo = _run_wave(1, restore_toks=13674, suffix=550, restore_s=0.005, max_tokens=32)
    assert solo["packed_batches"] == 0

    # 5) Low-concurrency B=4 preserves p95 <= 80 ms (64 out) and 0 freezes >= 250 ms (64 & 16 out):
    b4 = _run_wave(4, restore_toks=13674, suffix=550, restore_s=0.050, max_tokens=64)
    assert b4["p95_gap_ms"] <= 80.0, f"B=4 p95 regressed: {b4['p95_gap_ms']:.2f} ms"
    assert b4["freezes_250ms"] == 0, f"B=4 freeze >= 250 ms: max={b4['max_gap_ms']:.2f} ms"
    b4_short = _run_wave(4, restore_toks=13674, suffix=550, restore_s=0.050, max_tokens=16)
    assert b4_short["freezes_250ms"] == 0, f"B=4 short freeze >= 250 ms: max={b4_short['max_gap_ms']:.2f} ms"

    # 6) 24-client warm-restore preserves 0 freezes >= 250 ms AND genuine packed prefill (50 ms & 5 ms):
    b24 = _run_wave(24, restore_toks=13674, suffix=550, restore_s=0.050, max_tokens=64)
    assert b24["freezes_250ms"] == 0, f"B=24 50ms max gap={b24['max_gap_ms']:.2f} ms"
    assert b24["p95_gap_ms"] <= 225.0, f"B=24 50ms p95={b24['p95_gap_ms']:.2f} ms"
    assert b24["packed_batches"] >= 4 and max(b24["packed_sizes"]) >= 2
    b24_fast = _run_wave(24, restore_toks=13674, suffix=550, restore_s=0.005, max_tokens=64)
    assert b24_fast["freezes_250ms"] == 0, f"B=24 5ms max gap={b24_fast['max_gap_ms']:.2f} ms"


def test_w2a5_ple_headroom_gate_uses_physical_footprint_not_available_bytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """COW materialization & bank ceiling gate on phys_footprint + PLE even when available_bytes is high."""
    class _FakeParkedEntry:
        _cow_parked_tail_only = True
        nbytes = 12 * MIB

        def __init__(self, est: int) -> None:
            self._est = est

        def estimated_materialized_nbytes(self) -> int:
            return self._est

    class _FakeBank:
        max_bytes = 20 * GIB
        file_cache_headroom_bytes = 14 * GIB

        def __init__(self, total: int, eff_cap: int, *, has_prefix: bool = False) -> None:
            self.total_nbytes = total
            self._eff_cap = eff_cap
            self._has_prefix = has_prefix
            self.shrink_calls: list[int] = []

        def effective_max_bytes(self) -> int:
            return self._eff_cap

        def has_resident_prefix(self, _toks: Any) -> bool:
            return self._has_prefix

        def shrink_to_bytes(self, target: int, **_kw: Any) -> None:
            self.shrink_calls.append(int(target))

    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    drv.state = types.SimpleNamespace(
        ple_file_cache_headroom_bytes=14 * GIB,
        metal_memory_caps={
            "total_ram_bytes": 128 * GIB,
            "memory_limit_bytes": 112 * GIB,
        },
    )
    drv._live_slots = {i: None for i in range(48)}  # B=48 wave
    drv._active_slot_ids = tuple(range(48))

    # macOS falsely reports 45 GiB available (includes purgeable 11.9 GiB PLE table!),
    # while real process physical footprint is already 78 GiB (past 76.16 GiB PLE ceiling).
    monkeypatch.setattr(
        openai_mod,
        "_read_system_memory",
        lambda: types.SimpleNamespace(available_bytes=45 * GIB, total_bytes=128 * GIB),
    )
    monkeypatch.setattr(openai_mod, "phys_footprint_bytes", lambda: 78 * GIB)

    bank_ok = _FakeBank(total=6 * GIB, eff_cap=20 * GIB, has_prefix=False)
    parked = [_FakeParkedEntry(600 * MIB)]

    # 1) High phys_footprint (78 GiB) MUST skip materialization despite fake 45 GiB available_bytes!
    assert drv._should_materialize_parked_cow_for_bank(parked, bank_ok) is False

    # 2) compute_ple_aware_bank_ceiling_bytes ALSO tightens on high resident_footprint_bytes
    #    despite available_bytes=45 GiB!
    tight_cap = compute_ple_aware_bank_ceiling_bytes(
        20 * GIB,
        bank_total_bytes=10 * GIB,
        ple_headroom_bytes=14 * GIB,
        available_bytes=45 * GIB,
        resident_footprint_bytes=79 * GIB,
        memory_limit_bytes=112 * GIB,
        total_ram_bytes=128 * GIB,
    )
    assert tight_cap < 10 * GIB

    # 3) At B=48 with shared COW prefix ALREADY resident in RAM bank and 72 GiB footprint
    #    (where 8 * 600 MiB = 4.8 GiB wave projection crosses 76.16 GiB ceiling),
    #    skip redundant unshared materialization without touching bank!
    monkeypatch.setattr(openai_mod, "phys_footprint_bytes", lambda: 72 * GIB)
    bank_shared = _FakeBank(total=6 * GIB, eff_cap=20 * GIB, has_prefix=True)
    slot_with_cow = types.SimpleNamespace(
        slot_id=7,
        shared_prefix_tokens=256,
        prompt_ids=tuple(range(1, 401)),
        cow_view=None,
    )
    assert (
        drv._should_materialize_parked_cow_for_bank(
            parked, bank_shared, slot_ref=slot_with_cow
        )
        is False
    )

    # 4) Low concurrency B=4 (live_b < 8) MUST stay completely untouched so warm cache hit >= 95%!
    drv._live_slots = {i: None for i in range(4)}
    drv._active_slot_ids = (0, 1, 2, 3)
    monkeypatch.setattr(openai_mod, "phys_footprint_bytes", lambda: 78 * GIB)
    assert (
        drv._should_materialize_parked_cow_for_bank(
            parked, bank_shared, slot_ref=slot_with_cow
        )
        is True
    )


def test_w2a5_staged_nax_m48_m64_audit_no_tile_or_padding_bug() -> None:
    """Audit receipt: moe_staged_nax geometry/tiling covers M=48/64 cleanly; Lossless tol unchanged."""
    from mtplx.kernels import moe_staged_nax as snax

    for m in (24, 32, 48, 64):
        assert snax.serves(
            m,
            2048,
            512,
            8,
            routed_mode="affine",
            routed_bits=8,
            routed_group=64,
            down_mode="affine",
            down_bits=8,
            down_group=64,
            dtype=mx.bfloat16,
        )
    # Verify Lossless Class-C tolerances remain strict (untouched).
    ref = mx.ones((1, 48, 64), dtype=mx.bfloat16)
    bad = mx.concatenate(
        [
            mx.ones((1, 1, 64), dtype=mx.bfloat16) * mx.array(2.0, dtype=mx.bfloat16),
            mx.ones((1, 47, 64), dtype=mx.bfloat16),
        ],
        axis=1,
    )
    assert mgv._lut4_outputs_close(ref, bad, mx.bfloat16) is not None


def test_w2a5_r1_yielded_dense_cow_handoff_respects_tight_budget_and_advances() -> None:
    """P0 #1: yielded COW restores never retain unfunded dense copies and still advance."""
    from tests.test_v321_w2a4_packed_prefill_cow import _build_r1_cow_scheduler_fixture
    from tests.test_v32_n4_scheduler_stutter_and_recovery import _FakeClock

    sched, drv, bank, cow, shared, spec = _build_r1_cow_scheduler_fixture(
        packed=True, max_lanes=32
    )
    seed = sched.submit(spec("seed", "seed", shared + (87, 92), out=1))
    sched.run_until_idle(max_steps=50)
    assert seed.error is None and cow.stats()["checkpoints"]
    bank.clear()

    sched.qwen4_capacity = replace(
        sched.qwen4_capacity,
        bytes_per_row=384,
        fixed_bytes=128 << 10,
        budget_bytes=64 << 20,
        growth_guard=lambda _p, _s: True,
    )
    leaders = [
        sched.submit(spec(f"active{i}", f"active{i}", shared + (60 + i,) * 8, out=40))
        for i in range(24)
    ]
    sched._admit_waiting()
    sched._run_one_prefill_chunk()
    assert len(sched._decode_ready) == 24
    assert sched.step()
    assert len(sched._decode_ready) == 24

    sched.config = replace(
        sched.config,
        active_decode_min_prefill_chunk_tokens=128,
        active_decode_target_stall_s=0.12,
        prefill_chunk_tokens=2048,
    )
    sched._ewma_prefill_fixed_s = 0.050
    sched._ewma_prefill_s_per_tok = 0.00018
    sched._last_decode_time_s = 0.105

    slots = [
        sched.submit(spec(f"t{i}", f"s{i}", shared + (20 + i,) * 550, out=2))
        for i in range(8)
    ]
    sched._admit_waiting()
    tight_budget = int(sched._reserved_bytes)
    sched.qwen4_capacity = replace(sched.qwen4_capacity, budget_bytes=tight_budget)

    clock = _FakeClock(start=sched.clock())
    sched.clock = clock
    prev_restore = drv._try_restore_qwen4_cow_prefix

    def _timed_restore(**kw: Any) -> Any:
        out = prev_restore(**kw)
        clock.advance(0.050)
        return out

    drv._try_restore_qwen4_cow_prefix = _timed_restore  # type: ignore[method-assign]

    def _retained_dense_rows() -> list[int]:
        rows: list[int] = []
        for c in drv._slot_single_caches.values():
            for entry in c:
                if entry is None:
                    continue
                if bool(getattr(entry, "_cow_parked_tail_only", False)):
                    break
                pages = getattr(entry, "_cow_prefix_pages", None)
                if pages:
                    pg = max(4, int(getattr(pages[0], "page_size", 256) or 256))
                    rows.append(len(pages) * pg)
                    break
        return rows

    with patch.object(
        openai_mod,
        "time",
        types.SimpleNamespace(perf_counter=clock, monotonic=clock, time=time.time),
    ):
        assert sched._choose_next_action() == "prefill"
        assert sched.step()
        step1_dense = _retained_dense_rows()
        assert len(step1_dense) <= 1, f"Yielded restore retained unfunded dense copies: {step1_dense}"
        assert sum(s.warm_restore_yielded for s in slots) == 1

        # Continue stepping until all 8 waiters finish: funded dense copy MUST advance
        # without stalling and total retained extra dense copies must stay funded at every step.
        for _ in range(400):
            if all(s.is_terminal for s in slots):
                break
            sched.step()
            dense_now = _retained_dense_rows()
            active_vals = list(sched._active.values())
            base_peak = (
                sched.qwen4_capacity.peak(active_vals, draining=sched._draining)
                if active_vals
                else 0
            )
            extra_bytes = (
                (sum(dense_now) - max(dense_now)) * int(sched.qwen4_capacity.bytes_per_row)
                if len(dense_now) > 1
                else 0
            )
            assert base_peak + extra_bytes <= tight_budget and int(sched._reserved_bytes) <= tight_budget, (
                f"Unfunded dense copies retained: rows={dense_now} "
                f"base={base_peak} reserved={sched._reserved_bytes} extra={extra_bytes} budget={tight_budget}"
            )
        assert all(s.is_terminal and s.error is None for s in slots)

    for sl in [*leaders, *slots]:
        if not sl.is_terminal:
            sched.cancel(sl.request_id)
    sched.step()
    assert cow.stats()["active_leases"] == 0


def test_w2a5_r1_cold_tier_150_entries_13476_shared_prefix_under_5ms_and_fast_wave(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #2: 150 x 13,674-tok (13,476 shared) cold lookups < 5 ms median & fast 4-slot wave."""
    import statistics
    from array import array
    from mtplx.session_bank import build_bank_policy_fingerprint
    from mtplx.token_prefix import common_prefix_len, common_run_len

    # 1) Exactness checks across array('I'), array('q') (64-bit vision keys), list, tuple, mixed.
    shared_small = list(range(1, 201))
    img_bit = 1 << 62
    for left, right, exp in [
        (array("I", shared_small + [1, 2]), array("I", shared_small + [3, 4]), 200),
        (array("I", shared_small), array("I", shared_small), 200),
        (array("I", [9] + shared_small), array("I", [8] + shared_small), 0),
        (array("q", shared_small + [img_bit | 1]), array("q", shared_small + [img_bit | 2]), 200),
        (array("q", shared_small + [img_bit | 1]), array("I", shared_small + [5]), 200),
        (tuple(shared_small + [1]), array("I", shared_small + [2]), 200),
        (shared_small + [1], shared_small + [2], 200),
    ]:
        assert common_prefix_len(left, right) == exp
    assert common_run_len(array("I", [0, 0] + shared_small + [1]), 2, array("I", [7] + shared_small + [2]), 1) == 200

    # 2) 150 entries x 13,674 tokens (13,476 shared), boundaries [4096, 8192, 12288, 13470, 13674].
    stamp = {
        "bank_schema_version": BANK_SCHEMA_VERSION,
        "execution_profile_digest": "cpu-test",
        "kv_layout": "token_major",
        "compute_mode": "lossless",
    }
    fp = build_bank_policy_fingerprint(None, **stamp)
    shared13k = tuple(range(1, 13_477))
    query13k = shared13k + (44_444,) * 748

    def _open_cold(path: Path) -> SessionBankColdTier:
        ct = SessionBankColdTier(base_dir=path, mode="on", max_bytes=512 * MIB, min_prefix_tokens=64)
        for th in threading.enumerate():
            if th.name == "mtplx-sessionbank-orphan-cleanup":
                th.join(15.0)
        return ct

    def _populate(path: Path, bounds: list[int]) -> SessionBankColdTier:
        ct = _open_cold(path)
        for i in range(150):
            e = _make_recurrent_entry(shared13k + (15_000 + i,) * 198, bounds)
            e.hidden_variant = "post_norm"
            e.mtp_history_policy = "cycle"
            e.policy_fingerprint = fp
            assert ct.put_entry(e) is True
            if (i + 1) % 25 == 0:
                assert ct.flush(timeout_s=15.0)
        assert ct.flush(timeout_s=15.0)
        ct.close(flush=True)
        return _open_cold(path)

    payload_opens: list[str] = []
    owner_tid = threading.get_ident()
    real_open = builtins.open
    real_read_text = Path.read_text

    def _spy_open(file: Any, *args: Any, **kwargs: Any):
        if threading.get_ident() == owner_tid and str(file).endswith("payload.json"):
            payload_opens.append(str(file))
        return real_open(file, *args, **kwargs)

    def _spy_read_text(self_p: Path, *args: Any, **kwargs: Any) -> str:
        if threading.get_ident() == owner_tid and self_p.name == "payload.json":
            payload_opens.append(str(self_p))
        return real_read_text(self_p, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _spy_open)
    monkeypatch.setattr(Path, "read_text", _spy_read_text)

    c1 = _populate(tmp_path / "cold13k_pruned", [4096, 8192, 12288, 13470, 13674])
    try:
        for floor, expected in ((13_471, None), (13_470, 13_470)):
            c1.best_partial_prefix_metadata(
                query13k,
                min_restore_point=floor,
                min_matched_tokens=64,
                block_min_matched_tokens=64,
                model_path="qwen4-35b",
                mtp_enabled=False,
                require_mtp_history=False,
            )
            payload_opens.clear()
            samples: list[float] = []
            for _ in range(7):
                t0 = time.perf_counter()
                res = c1.best_partial_prefix_metadata(
                    query13k,
                    min_restore_point=floor,
                    min_matched_tokens=64,
                    block_min_matched_tokens=64,
                    model_path="qwen4-35b",
                    mtp_enabled=False,
                    require_mtp_history=False,
                )
                samples.append((time.perf_counter() - t0) * 1000.0)
                assert (res or {}).get("restore_point") == expected
            med_ms = statistics.median(samples)
            assert payload_opens == [], f"Unexpected payload.json opens: {payload_opens[:3]}"
            assert med_ms < 5.0, f"150x13,476 lookup floor={floor} took {med_ms:.2f} ms (limit < 5 ms)"

        # 3) 4-slot fresh prefetch wave via real SessionBank.plan_restore + scheduler (< 20 ms total).
        bank = SessionBank(max_entries=64, max_bytes=256 * MIB, cold_tier=c1, **stamp)
        state = types.SimpleNamespace(
            session_bank=bank,
            runtime=types.SimpleNamespace(model_path="qwen4-35b", mtp_enabled=False),
            args=types.SimpleNamespace(generation_mode="ar"),
        )
        drv = openai_mod._Qwen4BatchedExecutionDriver(state, types.SimpleNamespace(), types.SimpleNamespace())
        hooks = Qwen4ConcurrentBatchCoordinator(
            prefill_fn=drv.prefill_fn,
            prefill_packed_fn=drv.prefill_packed_fn,
            batched_decode_fn=drv.batched_decode_fn,
            free_slot_state_fn=drv.free_slot_state_fn,
        )
        sched = V3ContinuousScheduler(
            config=V3SchedulerConfig(max_lanes=32, enable_cow_prefix=True, enable_prefix_coalescing=True),
            hooks=hooks,
        )
        state.v3_scheduler = types.SimpleNamespace(scheduler=sched)
        try:
            payload_opens.clear()
            wave_ms: list[float] = []
            for wave_i in range(3):
                w_slots = [
                    sched.submit(
                        V3RequestSpec(
                            request_id=f"w{wave_i}.{i}",
                            prompt_ids=shared13k + (44_444 + i + wave_i * 100,) * 748,
                            max_tokens=32,
                            metadata={
                                "_cow_pending_prefix_tokens": 13_470,
                                "generation_kwargs": {"session_bank": bank},
                            },
                        )
                    )
                    for i in range(4)
                ]
                sched._admit_waiting()
                t0 = time.perf_counter()
                sched._kick_waiting_ssd_prefetches()
                first_ms = (time.perf_counter() - t0) * 1000.0
                t1 = time.perf_counter()
                sched._kick_waiting_ssd_prefetches()
                repeat_ms = (time.perf_counter() - t1) * 1000.0
                if wave_i > 0:
                    wave_ms.append(first_ms)
                assert repeat_ms < 2.0, f"Repeat kick took {repeat_ms:.2f} ms"
                for sl in w_slots:
                    sched.cancel(sl.request_id)
                sched._drain_pending_slot_releases()
            assert payload_opens == []
            assert min(wave_ms) < 20.0, f"4-slot fresh wave took {wave_ms} ms (limit < 20 ms)"
        finally:
            drv.close_ssd_prefetch()
    finally:
        c1.close(flush=True)

    # 4) Worst-case: all 150 rows have an indexed boundary >= floor (13478 >= 13471)
    #    so ALL 150 must compare 13,476 shared tokens -> still 0 opens & < 5 ms median!
    c2 = _populate(tmp_path / "cold13k_allcompare", [4096, 8192, 12288, 13478, 13674])
    try:
        c2.best_partial_prefix_metadata(
            query13k,
            min_restore_point=13_471,
            min_matched_tokens=64,
            block_min_matched_tokens=64,
            model_path="qwen4-35b",
            mtp_enabled=False,
            require_mtp_history=False,
        )
        payload_opens.clear()
        all_samples: list[float] = []
        for _ in range(7):
            t0 = time.perf_counter()
            miss = c2.best_partial_prefix_metadata(
                query13k,
                min_restore_point=13_471,
                min_matched_tokens=64,
                block_min_matched_tokens=64,
                model_path="qwen4-35b",
                mtp_enabled=False,
                require_mtp_history=False,
            )
            all_samples.append((time.perf_counter() - t0) * 1000.0)
            assert miss is None
        med_all_ms = statistics.median(all_samples)
        assert payload_opens == []
        assert med_all_ms < 5.0, f"All-150 13,476-tok compare took {med_all_ms:.2f} ms (limit < 5 ms)"
    finally:
        c2.close(flush=True)


def test_w2a5_r1_packed_prefill_never_exceeds_total_token_budget_on_unequal_lengths() -> None:
    """P1 #3: finish-shortcut never exceeds batch.total_token_budget on [670, 670, 750, 800]."""
    from tests.test_v321_w2a4_packed_prefill_cow import _build_r1_cow_scheduler_fixture

    sched, drv, _bank, _cow, _shared, _spec = _build_r1_cow_scheduler_fixture(
        packed=True, max_lanes=32
    )
    sched.config = replace(sched.config, prefill_chunk_tokens=2048)
    lens = [670, 670, 750, 800]
    slots = [
        sched.submit(
            V3RequestSpec(
                request_id=f"req{i}",
                prompt_ids=(20 + i,) * n,
                max_tokens=4,
                verify_width=1,
            )
        )
        for i, n in enumerate(lens)
    ]
    sched._admit_waiting()
    orig_fwd = drv.model.forward_packed_prefill
    recorded: list[tuple[list[int], int]] = []

    def _spy_fwd(ids: Any, spans: Any, *args: Any, **kwargs: Any) -> Any:
        widths = [int(s.end - s.start) for s in spans]
        recorded.append((widths, int(len(ids))))
        return orig_fwd(ids, spans, *args, **kwargs)

    drv.model.forward_packed_prefill = _spy_fwd  # type: ignore[method-assign]
    sched._run_one_prefill_chunk()
    assert recorded, "Expected packed prefill call"
    for widths, total_ids in recorded:
        assert sum(widths) == total_ids
        assert sum(widths) <= 2048, f"Packed spans {widths} exceeded 2048 budget ({sum(widths)})"
    for sl in slots:
        sched.cancel(sl.request_id)
    sched.step()


def test_w2a5_r1_recurrent_has_resident_prefix_requires_exact_checkpoint_no_lazy_hydration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 #5: recurrent sibling covers shared_len only with an already-resident checkpoint AT shared_len."""
    bank = SessionBank(max_entries=32, max_bytes=20 * GIB, per_session_max_bytes=20 * GIB)
    shared = tuple(range(520))
    # Longer sibling has checkpoints at [128, 256, 600] - NOT at 520!
    sibling = _make_recurrent_entry(shared + (13,) * 80, [128, 256, 600])
    sibling.nbytes = 15 * GIB
    bank._insert_entry(sibling)

    assert bank.has_resident_prefix(shared) is False
    assert bank.has_resident_prefix(shared[:256]) is True

    # Real _should_materialize_parked_cow_for_bank allows the 600 MiB optional save at 8 lanes
    # because shared (520) is NOT covered by the 128/256/600 sibling.
    drv = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    active = {i: types.SimpleNamespace(prompt_tokens_done=2) for i in range(8)}
    state = types.SimpleNamespace(
        v3_scheduler=types.SimpleNamespace(
            scheduler=types.SimpleNamespace(
                _active=active,
                hooks=types.SimpleNamespace(qwen4_driver=drv),
            )
        ),
        metal_memory_caps={"total_ram_bytes": 128 * GIB, "memory_limit_bytes": 112 * GIB},
    )
    drv.state = state
    drv._live_slots = active
    drv._active_slot_ids = tuple(active)
    drv._active_donor_holds = {}
    drv._active_cache = None
    reserve = openai_mod._apply_ple_file_cache_headroom_to_bank(
        state,
        bank,
        streamed_ple_bytes=int(11.9 * GIB),
        total_ram_bytes=128 * GIB,
        model_weights_bytes=35 * GIB,
    )
    assert reserve == 14 * GIB
    parked = [
        types.SimpleNamespace(
            _cow_parked_tail_only=True,
            estimated_materialized_nbytes=lambda: 600 * MIB,
        )
    ]
    slot = types.SimpleNamespace(
        slot_id=1,
        shared_prefix_tokens=520,
        cow_view=None,
        prompt_ids=shared + (12,) * 80,
        metadata={"session_id": "a"},
    )
    monkeypatch.setattr(
        openai_mod,
        "_read_system_memory",
        lambda: types.SimpleNamespace(available_bytes=45 * GIB, total_bytes=128 * GIB),
    )
    monkeypatch.setattr(openai_mod, "phys_footprint_bytes", lambda: 60 * GIB)
    assert drv._should_materialize_parked_cow_for_bank(parked, bank, slot_ref=slot) is True

    # Adding a checkpoint AT 520 covers shared -> now the 75% bank rule skips the redundant save.
    sibling_exact = _make_recurrent_entry(shared + (14,) * 80, [128, 256, 520, 600])
    sibling_exact.nbytes = 1024
    bank._insert_entry(sibling_exact)
    assert bank.has_resident_prefix(shared) is True
    assert drv._should_materialize_parked_cow_for_bank(parked, bank, slot_ref=slot) is False

    # Pure residency check MUST NOT trigger lazy gdn_boundary_loader hydration!
    bank_lazy = SessionBank(max_entries=16, max_bytes=20 * GIB, per_session_max_bytes=20 * GIB)
    lazy_calls = [0]
    lazy_entry = _make_recurrent_entry(shared + (15,) * 80, [])

    def _loader() -> list[Any]:
        lazy_calls[0] += 1
        return []

    lazy_entry.gdn_boundary_loader = _loader
    bank_lazy._insert_entry(lazy_entry)
    assert bank_lazy.has_resident_prefix(shared) is False
    assert lazy_calls[0] == 0


def test_w2a5_r2_single_slot_image_followup_respects_dense_cow_handoff_budget() -> None:
    """R2 P0 #1: single-slot image follow-ups share the dense COW affordability guard."""
    from mtplx.vision.splice import VisionSplice
    from tests.test_v321_w2a4_packed_prefill_cow import _build_r1_cow_scheduler_fixture
    from tests.test_v32_n4_scheduler_stutter_and_recovery import _FakeClock

    def _retained_dense_rows(drv: Any) -> list[int]:
        rows: list[int] = []
        for c in drv._slot_single_caches.values():
            for entry in c:
                if entry is None:
                    continue
                if bool(getattr(entry, "_cow_parked_tail_only", False)):
                    break
                pages = getattr(entry, "_cow_prefix_pages", None)
                if pages:
                    pg = max(4, int(getattr(pages[0], "page_size", 256) or 256))
                    rows.append(len(pages) * pg)
                    break
        return rows

    for n_decoders, max_lanes in ((16, 24), (24, 32)):
        sched, drv, bank, cow, shared, spec = _build_r1_cow_scheduler_fixture(
            packed=True, max_lanes=max_lanes
        )
        seed = sched.submit(spec("seed", "seed", shared + (87, 92), out=1))
        sched.run_until_idle(max_steps=50)
        assert seed.error is None and cow.stats()["checkpoints"]
        bank.clear()

        sched.qwen4_capacity = replace(
            sched.qwen4_capacity,
            bytes_per_row=384,
            fixed_bytes=128 << 10,
            budget_bytes=64 << 20,
            growth_guard=lambda _p, _s: True,
        )
        leaders = [
            sched.submit(
                spec(f"active{i}", f"active{i}", shared + (60 + i,) * 8, out=40)
            )
            for i in range(n_decoders)
        ]
        sched._admit_waiting()
        sched._run_one_prefill_chunk()
        assert len(sched._decode_ready) == n_decoders
        assert sched.step()
        assert len(sched._decode_ready) == n_decoders

        sched.config = replace(
            sched.config,
            active_decode_min_prefill_chunk_tokens=128,
            active_decode_target_stall_s=0.12,
            prefill_chunk_tokens=2048,
        )
        sched._ewma_prefill_fixed_s = 0.050
        sched._ewma_prefill_s_per_tok = 0.00018
        sched._last_decode_time_s = 0.105

        coord = sched.hooks
        bridge = object.__new__(openai_mod._ServerV3SchedulerHooks)
        bridge.state = drv.state
        bridge.qwen4_coordinator = coord
        bridge.qwen4_driver = drv
        packed_seen_ids: list[list[str]] = []

        class _ServerHooksProxy:
            def __getattr__(self, key: str) -> Any:
                return getattr(coord, key)

            def prefill_chunk(self, *args: Any, **kwargs: Any) -> Any:
                return bridge.prefill_chunk(*args, **kwargs)

            def prefill_packed_batch(self, batch: Any, *args: Any, **kwargs: Any) -> Any:
                packed_seen_ids.append([s.request_id for s in batch.slots])
                return bridge.prefill_packed_batch(batch, *args, **kwargs)

        sched.hooks = _ServerHooksProxy()

        slots = []
        for i in range(8):
            vision = i == 1
            tail = (
                (20 + i,) * 550
                if not vision
                else (20 + i,) * 530 + (250,) * 16 + (16,) * 4
            )
            req = spec(f"t{i}", f"s{i}", shared + tail, out=2)
            req.metadata["tool_append"] = not vision
            req.metadata["request_observability"].update(
                live_frontier_result_turn=True,
                request_message_roles=["user", "assistant", "tool"]
                + (["user"] if vision else []),
                system_prefix_tokens=520,
                request_session_prefix_diagnostic={
                    "exact_prefix_match": False,
                    "matched_prefix_len": 520,
                },
            )
            if vision:
                splice = VisionSplice(
                    image_pad_token_id=250,
                    embeddings=mx.ones((16, 128), dtype=mx.bfloat16),
                    image_digests=(123 + i,),
                    pad_counts=(16,),
                )
                req.metadata["generation_kwargs"]["vision_splice"] = splice
                req = replace(
                    req,
                    has_image_history=True,
                    media_fingerprints=openai_mod._v3_media_fingerprints_for_request(
                        req.metadata["generation_kwargs"],
                        req.metadata["request_observability"],
                        text_only_prefix=True,
                    ),
                )
            slots.append(sched.submit(req))

        sched._admit_waiting()
        tight_budget = int(sched._reserved_bytes)
        sched.qwen4_capacity = replace(sched.qwen4_capacity, budget_bytes=tight_budget)
        clock = _FakeClock(start=sched.clock())
        sched.clock = clock
        prev_restore = drv._try_restore_qwen4_cow_prefix

        def _timed_restore(**kw: Any) -> Any:
            out = prev_restore(**kw)
            clock.advance(0.050)
            return out

        drv._try_restore_qwen4_cow_prefix = _timed_restore  # type: ignore[method-assign]

        with patch.object(
            openai_mod,
            "time",
            types.SimpleNamespace(perf_counter=clock, monotonic=clock, time=time.time),
        ):
            # Step 1: funded text row restores and yields; direct single-slot call on
            # blocked image row MUST defer cleanly without allocating a second dense copy.
            assert sched.step()
            assert len(_retained_dense_rows(drv)) == 1
            assert slots[0].warm_restore_yielded is True
            img_slot = slots[1]
            assert bridge.dense_cow_handoff_fits(img_slot) is False
            direct_res = drv.prefill_fn(
                coord._get_or_alloc_state(img_slot),
                img_slot,
                256,
                types.SimpleNamespace(),
            )
            assert direct_res.cow_handoff_deferred is True
            assert direct_res.tokens_consumed == 0
            assert len(_retained_dense_rows(drv)) == 1
            assert img_slot.warm_restore_yielded is False

            # Zero-copy exact non-MTP hit remains immediately affordable even at 0 margin.
            exact_probe = types.SimpleNamespace(
                slot_id=9999,
                prompt_len=len(shared),
                cow_view=img_slot.cow_view,
                verify_width=1,
                metadata={},
            )
            assert drv.dense_cow_handoff_fits(exact_probe) is True

            # Existing growth_guard denial is also enforced when budget_bytes has headroom.
            saved_cap = sched.qwen4_capacity
            sched.qwen4_capacity = replace(
                saved_cap,
                budget_bytes=tight_budget + (8 << 20),
                growth_guard=lambda _p, _s: False,
            )
            assert drv.dense_cow_handoff_fits(img_slot) is False
            sched.qwen4_capacity = saved_cap

            # Run all 8 waiters (7 text + 1 image follow-up) to completion.
            for _ in range(400):
                if all(s.is_terminal for s in slots):
                    break
                assert sched.step()
                dense_now = _retained_dense_rows(drv)
                active_vals = list(sched._active.values())
                base_peak = (
                    sched.qwen4_capacity.peak(active_vals, draining=sched._draining)
                    if active_vals
                    else 0
                )
                extra_bytes = (
                    (sum(dense_now) - max(dense_now)) * int(sched.qwen4_capacity.bytes_per_row)
                    if len(dense_now) > 1
                    else 0
                )
                if tight_budget - base_peak <= 0:
                    assert len(dense_now) <= 1, f"Zero-margin dense copies > 1: {dense_now}"
                assert base_peak + extra_bytes <= tight_budget and int(sched._reserved_bytes) <= tight_budget, (
                    f"Unfunded dense copies retained: rows={dense_now} "
                    f"base={base_peak} reserved={sched._reserved_bytes} extra={extra_bytes} budget={tight_budget}"
                )

        assert all(s.is_terminal and s.error is None and s.tokens_generated == 2 for s in slots)
        assert slots[1].metadata.get("session_cache_source") == "cow_prefix"
        assert all("t1" not in batch_ids for batch_ids in packed_seen_ids)

        for sl in [*leaders, *slots]:
            if not sl.is_terminal:
                sched.cancel(sl.request_id)
        sched.step()
        assert cow.stats()["active_leases"] == 0


def test_w2a5_r2_cold_tier_retained_data_version_preserves_sqlite_locks_and_visibility(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 P1 #2: retained PRAGMA data_version observer preserves SQLite locks & external visibility."""
    import os
    import sqlite3
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing

    shared = tuple(range(1, 301))
    toks = shared + (777,) * 40
    q_partial = shared + (888,) * 60
    q_exact = toks + (99,)

    def _open_cold(path: Path) -> SessionBankColdTier:
        ct = SessionBankColdTier(
            base_dir=path, mode="on", max_bytes=256 * MIB, min_prefix_tokens=64
        )
        for th in threading.enumerate():
            if th.name == "mtplx-sessionbank-orphan-cleanup":
                th.join(15.0)
        return ct

    def _partial(ct: SessionBankColdTier) -> dict[str, Any] | None:
        return ct.best_partial_prefix_metadata(
            q_partial,
            min_restore_point=250,
            min_matched_tokens=64,
            block_min_matched_tokens=64,
            model_path="qwen4-35b",
            mtp_enabled=False,
            require_mtp_history=False,
        )

    def _exact(ct: SessionBankColdTier) -> dict[str, Any] | None:
        return ct.best_exact_prefix_metadata(
            q_exact,
            model_path="qwen4-35b",
            mtp_enabled=False,
            require_mtp_history=False,
            verify_payload=False,
        )

    def _points(ct: SessionBankColdTier) -> tuple[int | None, int | None]:
        return ((_exact(ct) or {}).get("restore_point"), (_partial(ct) or {}).get("restore_point"))

    ext_hits_code = (
        "import sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1], timeout=0.05)\n"
        "try:\n"
        "    with conn:\n"
        "        conn.execute('UPDATE entries SET hits = hits + 2')\n"
        "    print('committed')\n"
        "except sqlite3.OperationalError as exc:\n"
        "    print('blocked', str(exc))\n"
        "finally:\n"
        "    conn.close()\n"
    )
    ext_model_code = (
        "import sqlite3, sys\n"
        "conn = sqlite3.connect(sys.argv[1])\n"
        "with conn:\n"
        "    conn.execute('UPDATE entries SET model_path = ?', (sys.argv[2],))\n"
        "conn.close()\n"
    )

    # 1) Overlapping local writer + local probe + external writer in BOTH DELETE and WAL modes.
    for arm in (
        "partial_delete",
        "exact_delete",
        "cold_miss_delete",
        "partial_wal",
        "exact_wal",
        "cold_miss_wal",
    ):
        ct = _open_cold(tmp_path / f"lock_{arm}")
        orig_connect = ct._connect
        try:
            entry = _make_recurrent_entry(toks, [128, 256, 288])
            eid = ct.entry_id_for(entry)
            assert ct.put_entry(entry) and ct.flush(timeout_s=12.0)
            db = ct._manifest_path

            def _hits() -> int:
                with closing(orig_connect()) as rconn:
                    return int(rconn.execute("SELECT hits FROM entries").fetchone()[0])

            with closing(orig_connect()) as keep:
                if arm.endswith("_wal"):
                    assert keep.execute("PRAGMA journal_mode=wal").fetchone()[0] == "wal"
                if "cold_miss" not in arm:
                    assert _points(ct) == (340, 288)
                    assert ct._manifest_meta_sig is not None
                assert _hits() == 0

                ready, release = threading.Event(), threading.Event()
                trace_errors: list[str] = []

                def _trace(sql: str) -> None:
                    if sql == "COMMIT":
                        ready.set()
                        if not release.wait(10.0):
                            trace_errors.append("trace timeout")

                def _traced_connect() -> sqlite3.Connection:
                    conn = orig_connect()
                    if threading.current_thread().name.startswith("r2-writer"):
                        conn.set_trace_callback(_trace)
                    return conn

                ct._connect = _traced_connect  # type: ignore[method-assign]
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="r2-writer") as ex:
                    fut = ex.submit(ct.record_accepted_restore, eid)
                    try:
                        assert ready.wait(4.0)
                        if arm.startswith("exact"):
                            assert (_exact(ct) or {}).get("restore_point") == 340
                        else:
                            assert (_partial(ct) or {}).get("restore_point") == 288
                        ext_out = subprocess.run(
                            [sys.executable, "-I", "-S", "-B", "-c", ext_hits_code, str(db)],
                            capture_output=True,
                            text=True,
                            timeout=5.0,
                            check=True,
                        ).stdout.strip()
                        mid_hits = _hits()
                    finally:
                        release.set()
                    fut.result(timeout=5.0)
                    assert not trace_errors
                assert ext_out.startswith("blocked"), f"External writer bypassed lock in {arm}: {ext_out}"
                assert mid_hits == 0
                assert _hits() == 1
                assert keep.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            ct._connect = orig_connect  # type: ignore[method-assign]
            ct.close(flush=True)
            assert ct._manifest_observer_conn is None

    # 2) External cross-process & independent local commits + inode replacement (DELETE & WAL, 0 payload opens).
    payload_opens: list[str] = []
    real_open = builtins.open
    real_read_text = Path.read_text

    def _spy_open(file: Any, *args: Any, **kwargs: Any):
        if str(file).endswith("payload.json"):
            payload_opens.append(str(file))
        return real_open(file, *args, **kwargs)

    def _spy_read_text(self_p: Path, *args: Any, **kwargs: Any) -> str:
        if self_p.name == "payload.json":
            payload_opens.append(str(self_p))
        return real_read_text(self_p, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", _spy_open)
    monkeypatch.setattr(Path, "read_text", _spy_read_text)

    for mode in ("delete", "wal"):
        ct = _open_cold(tmp_path / f"vis_{mode}")
        try:
            assert ct.put_entry(_make_recurrent_entry(toks, [128, 256, 288])) and ct.flush(
                timeout_s=12.0
            )
            db = ct._manifest_path
            with closing(sqlite3.connect(db)) as wc:
                assert wc.execute(f"PRAGMA journal_mode={mode}").fetchone()[0] == mode
                wc.execute("PRAGMA wal_autocheckpoint=0")
                if mode == "wal":
                    wc.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
                assert _points(ct) == (340, 288)
                payload_opens.clear()
                for k in range(4):
                    target_model = ("qwen4-35c", "qwen4-35b")[k % 2]
                    old_sig = ct._manifest_file_signature()
                    st_before = db.stat()
                    if k < 2:
                        subprocess.run(
                            [sys.executable, "-I", "-S", "-B", "-c", ext_model_code, str(db), target_model],
                            timeout=5.0,
                            check=True,
                        )
                    else:
                        wc.execute("UPDATE entries SET model_path = ?", (target_model,))
                        # Uncommitted write stays invisible.
                        assert _points(ct) == ((340, 288) if k % 2 == 0 else (None, None))
                        wc.commit()
                    if mode == "delete":
                        os.utime(db, ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
                    new_sig = ct._manifest_file_signature()
                    assert new_sig != old_sig and new_sig[4] != old_sig[4]
                    assert _points(ct) == ((None, None) if k % 2 == 0 else (340, 288))
                assert payload_opens == []

            # Clean inode replacement resets observer and refreshes metadata with 0 payload opens.
            tmp_db = db.with_name("manifest.sqlite.replacement")
            with closing(sqlite3.connect(db)) as src, closing(sqlite3.connect(tmp_db)) as dst:
                src.backup(dst)
                with dst:
                    dst.execute("UPDATE entries SET model_path = 'replaced-model'")
            old_sig = ct._manifest_file_signature()
            for sidecar in (db.with_name("manifest.sqlite-wal"), db.with_name("manifest.sqlite-shm")):
                if sidecar.exists():
                    sidecar.unlink()
            os.replace(tmp_db, db)
            new_sig = ct._manifest_file_signature()
            assert new_sig != old_sig and new_sig[1] > old_sig[1]
            assert _points(ct) == (None, None)
            assert payload_opens == []
        finally:
            ct.close(flush=True)
            assert ct._manifest_observer_conn is None


def test_w2a5_r3_staggered_admission_accounts_for_retained_extra_dense_cow_copies() -> None:
    """R3 P0: split 4+4 and 8+1 staggered arrivals charge retained extra dense COW copies once."""
    from mtplx.vision.splice import VisionSplice
    from tests.test_v321_w2a4_packed_prefill_cow import _build_r1_cow_scheduler_fixture
    from tests.test_v32_n4_scheduler_stutter_and_recovery import _FakeClock

    def _retained_dense_rows(drv: Any) -> list[int]:
        rows: list[int] = []
        for c in drv._slot_single_caches.values():
            for entry in c:
                if entry is None:
                    continue
                if bool(getattr(entry, "_cow_parked_tail_only", False)):
                    break
                pages = getattr(entry, "_cow_prefix_pages", None)
                if pages:
                    pg = max(4, int(getattr(pages[0], "page_size", 256) or 256))
                    rows.append(len(pages) * pg)
                    break
        return rows

    def _make_followup(
        spec: Any,
        shared: tuple[int, ...],
        idx: int,
        *,
        vision: bool = False,
        req_id: str | None = None,
        out_tokens: int = 2,
    ) -> Any:
        tail = (
            (20 + idx,) * 530 + (250,) * 16 + (16,) * 4
            if vision
            else (20 + idx,) * 550
        )
        rid = req_id or f"t{idx}"
        req = spec(rid, f"s_{rid}", shared + tail, out=out_tokens)
        req.metadata["tool_append"] = not vision
        req.metadata["request_observability"].update(
            live_frontier_result_turn=True,
            request_message_roles=["user", "assistant", "tool"]
            + (["user"] if vision else []),
            system_prefix_tokens=520,
            request_session_prefix_diagnostic={
                "exact_prefix_match": False,
                "matched_prefix_len": 520,
            },
        )
        if vision:
            splice = VisionSplice(
                image_pad_token_id=250,
                embeddings=mx.ones((16, 128), dtype=mx.bfloat16),
                image_digests=(123 + idx,),
                pad_counts=(16,),
            )
            req.metadata["generation_kwargs"]["vision_splice"] = splice
            req = replace(
                req,
                has_image_history=True,
                media_fingerprints=openai_mod._v3_media_fingerprints_for_request(
                    req.metadata["generation_kwargs"],
                    req.metadata["request_observability"],
                    text_only_prefix=True,
                ),
            )
        return req

    def _run_staggered(
        *,
        first: int,
        late_extra: bool,
        max_lanes: int,
        budget: int,
        growth_guard: Any,
        cap_budget_override: int | None = None,
        followup_out: int = 2,
        advance_decode_clock: bool = False,
    ) -> dict[str, Any]:
        sched, drv, bank, cow, shared, spec = _build_r1_cow_scheduler_fixture(
            packed=True, max_lanes=max_lanes
        )
        seed = sched.submit(spec("seed", "seed", shared + (87, 92), out=1))
        sched.run_until_idle(max_steps=50)
        assert seed.error is None and cow.stats()["checkpoints"]
        bank.clear()

        cap_budget = budget if cap_budget_override is None else cap_budget_override
        sched.qwen4_capacity = replace(
            sched.qwen4_capacity,
            bytes_per_row=384,
            fixed_bytes=128 << 10,
            budget_bytes=cap_budget,
            growth_guard=growth_guard,
        )
        sched.config = replace(sched.config, total_kv_budget_bytes=cap_budget)
        leaders = [
            sched.submit(
                spec(f"active{i}", f"active{i}", shared + (60 + i,) * 8, out=40)
            )
            for i in range(16)
        ]
        sched._admit_waiting()
        sched._run_one_prefill_chunk()
        assert len(sched._decode_ready) == 16
        assert sched.step()
        assert len(sched._decode_ready) == 16

        sched.config = replace(
            sched.config,
            active_decode_min_prefill_chunk_tokens=128,
            active_decode_target_stall_s=0.12,
            prefill_chunk_tokens=2048,
        )
        sched._ewma_prefill_fixed_s = 0.050
        sched._ewma_prefill_s_per_tok = 0.00018
        sched._last_decode_time_s = 0.105

        coord = sched.hooks
        bridge = object.__new__(openai_mod._ServerV3SchedulerHooks)
        bridge.state = drv.state
        bridge.qwen4_coordinator = coord
        bridge.qwen4_driver = drv
        packed_seen: list[list[str]] = []
        serial_seen: list[str] = []

        clock = _FakeClock(start=sched.clock())
        sched.clock = clock

        class _ServerHooksProxy:
            def __getattr__(self, key: str) -> Any:
                return getattr(coord, key)

            def dense_cow_handoff_fits(self, slot: Any) -> bool:
                return bridge.dense_cow_handoff_fits(slot)

            def retained_extra_dense_cow_rows(self) -> int:
                return bridge.retained_extra_dense_cow_rows()

            def prefill_chunk(self, slot: Any, *args: Any, **kwargs: Any) -> Any:
                res = bridge.prefill_chunk(slot, *args, **kwargs)
                serial_seen.append(slot.request_id)
                return res

            def prefill_packed_batch(self, batch: Any, *args: Any, **kwargs: Any) -> Any:
                packed_seen.append([s.request_id for s in batch.slots])
                return bridge.prefill_packed_batch(batch, *args, **kwargs)

            def decode_microbatch(self, mb: Any, *args: Any, **kwargs: Any) -> Any:
                out = coord.decode_microbatch(mb, *args, **kwargs)
                if advance_decode_clock:
                    clock.advance(0.105)
                return out

        sched.hooks = _ServerHooksProxy()

        slots = [
            sched.submit(
                _make_followup(
                    spec,
                    shared,
                    i,
                    vision=(i == 1),
                    out_tokens=followup_out,
                )
            )
            for i in range(first)
        ]
        sched._admit_waiting()

        prev_restore = drv._try_restore_qwen4_cow_prefix

        def _timed_restore(**kw: Any) -> Any:
            before = _retained_dense_rows(drv)
            out = prev_restore(**kw)
            assert out is not None
            entry = out[0][1]
            added = (
                0
                if bool(getattr(entry, "_cow_parked_tail_only", False))
                else sum(int(p.page_size) for p in getattr(entry, "_cow_prefix_pages", ()))
            )
            all_rows = [*before, added]
            extra_b = (sum(all_rows) - max(all_rows, default=0)) * 384
            active_now = list(sched._active.values())
            base_now = sched.qwen4_capacity.peak(active_now, draining=sched._draining)
            assert base_now + extra_b <= budget, (
                f"Restore exceeded budget: base={base_now} extra={extra_b} budget={budget}"
            )
            clock.advance(0.050)
            return out

        drv._try_restore_qwen4_cow_prefix = _timed_restore  # type: ignore[method-assign]

        late_id = "late" if late_extra else "t7"
        unfunded_steps = 0
        max_dense_at_zero_margin = 0
        max_packed_width = 0
        admitted_late_step: int | None = None
        done_at_late_admit: int | None = None

        with patch.object(
            openai_mod,
            "time",
            types.SimpleNamespace(perf_counter=clock, monotonic=clock, time=time.time),
        ):
            for step in range(1, 501):
                if step == 2:
                    if late_extra:
                        slots.append(
                            sched.submit(
                                _make_followup(
                                    spec,
                                    shared,
                                    9,
                                    vision=False,
                                    req_id="late",
                                    out_tokens=followup_out,
                                )
                            )
                        )
                    else:
                        for j in range(first, 8):
                            slots.append(
                                sched.submit(
                                    _make_followup(
                                        spec,
                                        shared,
                                        j,
                                        vision=False,
                                        out_tokens=followup_out,
                                    )
                                )
                            )
                assert sched.step(), f"Scheduler stalled at step {step}"
                assert not any(s.error for s in [*leaders, *slots])
                dense_now = _retained_dense_rows(drv)
                extra_rows = (sum(dense_now) - max(dense_now)) if len(dense_now) > 1 else 0
                assert drv.retained_extra_dense_cow_rows() == extra_rows
                assert bridge.retained_extra_dense_cow_rows() == extra_rows
                extra_bytes = extra_rows * int(sched.qwen4_capacity.bytes_per_row)
                active_vals = list(sched._active.values())
                base_peak = (
                    sched.qwen4_capacity.peak(active_vals, draining=sched._draining)
                    if active_vals
                    else 0
                )
                if active_vals and sched.qwen4_capacity._uses_paged_layout(active_vals)[0]:
                    assert int(sched._retained_extra_dense_bytes) == extra_bytes
                    assert int(sched._reserved_bytes) >= base_peak + extra_bytes
                if base_peak + extra_bytes > budget or int(sched._reserved_bytes) > budget:
                    unfunded_steps += 1
                if budget - base_peak == 0:
                    max_dense_at_zero_margin = max(max_dense_at_zero_margin, len(dense_now))
                if admitted_late_step is None and late_id in sched._active:
                    admitted_late_step = step
                    done_at_late_admit = sum(sl.is_terminal for sl in [*leaders, *slots])
                if all(sl.is_terminal for sl in [*leaders, *slots]):
                    break

        assert all(
            sl.phase.name == "FINISHED"
            and sl.prompt_tokens_done == 1070
            and sl.tokens_generated == followup_out
            for sl in slots
        )
        assert all(
            sl.phase.name == "FINISHED" and sl.tokens_generated == 40
            for sl in leaders
        )
        assert all(sl.metadata.get("session_cache_source") == "cow_prefix" for sl in slots)
        assert slots[1].metadata.get("v3_vision_rows") == 16
        assert all("t1" not in ids for ids in packed_seen) and packed_seen
        assert "t1" in serial_seen
        assert not sched.has_pending_work()
        assert cow.stats()["active_leases"] == 0
        assert not drv._slot_single_caches
        max_packed_width = max((len(ids) for ids in packed_seen), default=0)
        return {
            "unfunded_steps": unfunded_steps,
            "max_dense_at_zero_margin": max_dense_at_zero_margin,
            "max_packed_width": max_packed_width,
            "admitted_late_step": admitted_late_step,
            "done_at_late_admit": done_at_late_admit,
        }

    # 1) Split 4 + 4 without growth callback and with R2 growth callback (64 -> 128 page bucket):
    for guard in (None, lambda _p, _s: True):
        r44 = _run_staggered(
            first=4,
            late_extra=False,
            max_lanes=24,
            budget=28_704_768,
            growth_guard=guard,
        )
        assert r44["unfunded_steps"] == 0
        assert r44["max_dense_at_zero_margin"] <= 1
        assert r44["admitted_late_step"] is not None and r44["admitted_late_step"] > 2
        assert r44["max_packed_width"] >= 3

    # 2) Split 8 + 1 crossing 24 -> 32 lane bucket (with and without growth callback):
    for guard in (None, lambda _p, _s: True):
        r81 = _run_staggered(
            first=8,
            late_extra=True,
            max_lanes=32,
            budget=29_753_344,
            growth_guard=guard,
        )
        assert r81["unfunded_steps"] == 0
        assert r81["max_dense_at_zero_margin"] <= 1
        assert r81["admitted_late_step"] is not None and r81["admitted_late_step"] > 2
        assert r81["max_packed_width"] >= 4

    # 3) Live growth_guard denying combined peak + retained extra dense bytes under extra static budget:
    r_guard = _run_staggered(
        first=8,
        late_extra=True,
        max_lanes=32,
        budget=29_753_344,
        cap_budget_override=29_753_344 + (8 << 20),
        growth_guard=lambda peak, _s: peak <= 29_753_344,
        advance_decode_clock=True,
    )
    assert r_guard["unfunded_steps"] == 0
    assert r_guard["admitted_late_step"] is not None and r_guard["admitted_late_step"] > 2

    # 4) Immediate admission as soon as retained extra dense charge drops (while 0 active peers finished):
    r_imm = _run_staggered(
        first=8,
        late_extra=True,
        max_lanes=32,
        budget=29_753_344,
        growth_guard=None,
        followup_out=40,
        advance_decode_clock=True,
    )
    assert r_imm["unfunded_steps"] == 0
    assert r_imm["admitted_late_step"] is not None and r_imm["admitted_late_step"] > 2
    assert r_imm["done_at_late_admit"] == 0, (
        f"Late waiter waited for slot completion instead of extra dense drop: {r_imm}"
    )

    # 5) Exact-hit and parked-tail caches stay exempt from retained_extra_dense_cow_rows().
    drv_unit = object.__new__(openai_mod._Qwen4BatchedExecutionDriver)
    pg_stub = (types.SimpleNamespace(page_size=256), types.SimpleNamespace(page_size=256))
    dense_a = [types.SimpleNamespace(_cow_prefix_pages=pg_stub, _cow_parked_tail_only=False)]
    dense_b = [types.SimpleNamespace(_cow_prefix_pages=pg_stub, _cow_parked_tail_only=False)]
    parked_or_exact = [types.SimpleNamespace(_cow_prefix_pages=pg_stub, _cow_parked_tail_only=True)]
    drv_unit._slot_single_caches = {1: dense_a, 2: parked_or_exact}
    assert drv_unit.retained_extra_dense_cow_rows() == 0
    drv_unit._slot_single_caches[3] = dense_b
    assert drv_unit.retained_extra_dense_cow_rows() == 512
