"""Focused CPU tests for lean host object lifetime bounds (#546).

Verifies that host Python retention stays flat across unbounded anonymous
request streams and HTTP request lifecycles without breaking named session
continuity, busy/in-flight ownership, racing get_or_create(), or SSD restores.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
import mlx.core as mx
import pytest

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot
from mtplx.engine_session import (
    EngineSessionBusy,
    EngineSessionManager,
    _MAX_BANKLESS_ANON_SESSIONS,
)
from mtplx.server import request_spans
from mtplx.session_bank import SessionBank, _shared_len_memo, shared_prefix_len
from mtplx.token_ids import TokenTuple


class _TinyCache:
    def __init__(self, offset: int) -> None:
        self.keys = mx.zeros((1, 1, 4, 2), dtype=mx.float32)
        self.values = mx.zeros((1, 1, 4, 2), dtype=mx.float32)
        self.offset = int(offset)

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.values.nbytes)


def test_prunes_bankless_anon_while_preserving_banked_busy_pending_and_named():
    bank = SessionBank(
        max_entries=4,
        max_bytes=64 * 1024 * 1024,
        per_session_max_bytes=16 * 1024 * 1024,
        idle_ttl_s=3600.0,
        cold_tier=None,
    )
    manager = EngineSessionManager(bank=bank, idle_ttl_s=3600.0)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=False)

    # 4 RAM-bank-backed anonymous sessions.
    backed_ids: list[str] = []
    for i in range(4):
        sid = f"anon-backed-{i:04d}"
        backed_ids.append(sid)
        sess = manager.get_or_create(sid)
        toks = (1000 + i, 2000 + i, 3000 + i)
        sess.commit(prompt_ids=toks[:2], generated_ids=toks[2:], finish_reason="stop")
        entry = bank.put(
            runtime=runtime,
            token_ids=toks,
            cache=[_TinyCache(len(toks))],
            logits=None,
            hidden=None,
            session_id=sid,
            nbytes_override=64,
        )
        assert entry is not None

    # Protected anonymous sessions: in-flight, pending postcommit, active response tail,
    # and active SSD persistence.
    in_flight = manager.get_or_create("anon-inflight")
    assert in_flight.try_begin_generation()
    pending = manager.get_or_create("anon-pending")
    pending.set_pending_postcommit(Future())
    tail_sess = manager.get_or_create("anon-tail")
    tail_event = tail_sess.begin_response_tail()
    persisting_sess = manager.get_or_create("anon-persisting")
    fake_persist_entry = SimpleNamespace(session_id="anon-persisting")
    with bank._persistence_pending_lock:
        bank._persistence_active_refs[id(fake_persist_entry)] = fake_persist_entry

    # 40 named sessions with NO RAM bank entries (never evicted by anon pruning).
    named_sessions = {}
    for i in range(40):
        nsid = f"client-named-{i:03d}"
        ns = manager.get_or_create(nsid)
        ns.commit(prompt_ids=(500 + i, 501 + i), generated_ids=(502 + i,), finish_reason="stop")
        named_sessions[nsid] = ns

    try:
        # Churn 120 bankless anonymous sessions with bank diagnostic metadata.
        for i in range(120):
            sid = f"anon-oneshot-{i:04d}"
            s = manager.get_or_create(sid)
            s.commit(
                prompt_ids=(10_000 + i, 20_000 + i),
                generated_ids=(30_000 + i,),
                finish_reason="stop",
            )
            bank._session_hits[sid] = 1
            bank._record_oversized_skip(sid, (10_000 + i, 20_000 + i), nbytes=999_999_999)
            bank.warn_oversized_snapshot_skip(sid, needed_nbytes=999_999_999)

        # Every RAM-banked, busy, pending, tail, persisting, and named session survives.
        for sid in backed_ids:
            assert manager.peek(sid) is not None
        assert manager.peek("anon-inflight") is in_flight
        assert manager.peek("anon-pending") is pending
        assert manager.peek("anon-tail") is tail_sess
        assert manager.peek("anon-persisting") is persisting_sess
        for nsid, ns in named_sessions.items():
            assert manager.peek(nsid) is ns

        # Bankless idle anon-* count stays tightly bounded, and evicted bank
        # metadata was cleaned up.
        oneshot_live = [
            sid for sid in manager._sessions if sid.startswith("anon-oneshot-")
        ]
        assert len(oneshot_live) <= _MAX_BANKLESS_ANON_SESSIONS + 1
        assert len(bank._session_hits) <= _MAX_BANKLESS_ANON_SESSIONS + 2
        assert len(bank._oversized_skips) <= _MAX_BANKLESS_ANON_SESSIONS + 2
        assert len(bank._oversized_warned_sessions) <= _MAX_BANKLESS_ANON_SESSIONS + 2
    finally:
        in_flight.end_generation()
        tail_sess.end_response_tail(tail_event, {"ok": True})
        with bank._persistence_pending_lock:
            bank._persistence_active_refs.pop(id(fake_persist_entry), None)


def test_pruning_bankless_anon_preserves_ssd_restores_for_anon_and_named(tmp_path):
    cold = SessionBankColdTier(base_dir=tmp_path / "ssd", mode="on", min_prefix_tokens=4)
    try:
        bank = SessionBank(
            max_entries=2,
            max_bytes=64 * 1024 * 1024,
            per_session_max_bytes=16 * 1024 * 1024,
            idle_ttl_s=3600.0,
            cold_tier=cold,
        )
        manager = EngineSessionManager(bank=bank, idle_ttl_s=3600.0)
        runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=False)

        anon_tokens = tuple(range(100, 140))
        named_tokens = tuple(range(200, 240))

        anon_sess = manager.get_or_create("anon-ssd-origin")
        anon_sess.commit(
            prompt_ids=anon_tokens[:-4], generated_ids=anon_tokens[-4:], finish_reason="stop"
        )
        named_sess = manager.get_or_create("named-ssd-origin")
        named_sess.commit(
            prompt_ids=named_tokens[:-4], generated_ids=named_tokens[-4:], finish_reason="stop"
        )

        for sid, toks in (("anon-ssd-origin", anon_tokens), ("named-ssd-origin", named_tokens)):
            entry = bank.put_snapshot(
                runtime=runtime,
                token_ids=list(toks),
                cache_snapshot=CacheSnapshot(states=(), meta_states=()),
                logits=None,
                hidden=None,
                session_id=sid,
                snapshot_epoch=len(toks),
                nbytes_override=128,
            )
            assert entry is not None

        assert cold.flush(timeout_s=10.0) is True
        # Evict RAM copies (simulating LRU/pressure); SSD copies remain on disk.
        bank.clear()
        assert not bank.has_session_entries("anon-ssd-origin")
        assert not bank.has_session_entries("named-ssd-origin")

        # Churn 40 newer bankless anonymous sessions so anon-ssd-origin's Python
        # record is pruned while named-ssd-origin survives.
        for i in range(40):
            s = manager.get_or_create(f"anon-churn-{i:03d}")
            s.commit(prompt_ids=(5000 + i, 5001 + i), generated_ids=(5002 + i,), finish_reason="stop")

        assert manager.peek("anon-ssd-origin") is None
        assert manager.peek("named-ssd-origin") is named_sess
        assert len(manager._sessions) <= _MAX_BANKLESS_ANON_SESSIONS + 2

        # Both SSD entries remain fully restorable from cold tier!
        assert cold.session_stream(
            "anon-ssd-origin", model_path=str(runtime.model_path), prompt=anon_tokens + (999,)
        ) == anon_tokens
        assert bank.session_stream(
            "named-ssd-origin", model_path=str(runtime.model_path), prompt=named_tokens + (999,)
        ) == named_tokens
        shared = bank.shared_streams(
            anon_tokens + (999,),
            model_path=str(runtime.model_path),
            min_shared=16,
        )
        assert anon_tokens in shared
    finally:
        cold.close()


def test_generation_slot_guards_evicted_and_racing_get_or_create_ownership():
    bank = SessionBank(
        max_entries=4,
        max_bytes=64 * 1024 * 1024,
        per_session_max_bytes=16 * 1024 * 1024,
        idle_ttl_s=3600.0,
        cold_tier=None,
    )
    manager = EngineSessionManager(bank=bank, idle_ttl_s=3600.0)

    # Case 1: session evicted between get_or_create() and generation_slot() with no replacer.
    stale_ref = manager.get_or_create("anon-evicted-before-slot")
    for i in range(_MAX_BANKLESS_ANON_SESSIONS + 8):
        manager.get_or_create(f"anon-filler-{i:03d}")
    assert manager.peek("anon-evicted-before-slot") is None

    with manager.generation_slot(stale_ref, source="header.x-mtplx-session-id") as held:
        assert held is stale_ref
        # Re-attached canonically while in flight so a second caller cannot double-own.
        assert manager.peek("anon-evicted-before-slot") is stale_ref
        with pytest.raises(EngineSessionBusy):
            with manager.generation_slot(
                manager.get_or_create("anon-evicted-before-slot"),
                source="header.x-mtplx-session-id",
            ):
                pass

    # Case 2: session evicted AND recreated by another live owner before first thread enters slot.
    detached = manager.get_or_create("anon-replaced-before-slot")
    for i in range(_MAX_BANKLESS_ANON_SESSIONS + 8):
        manager.get_or_create(f"anon-filler2-{i:03d}")
    assert manager.peek("anon-replaced-before-slot") is None

    canonical = manager.get_or_create("anon-replaced-before-slot")
    assert canonical is not detached
    with manager.generation_slot(canonical, source="header.x-mtplx-session-id"):
        with pytest.raises(EngineSessionBusy):
            with manager.generation_slot(detached, source="header.x-mtplx-session-id"):
                pass


def test_concurrent_get_or_create_and_generation_slot_never_orphans_owner():
    bank = SessionBank(
        max_entries=8,
        max_bytes=64 * 1024 * 1024,
        per_session_max_bytes=16 * 1024 * 1024,
        idle_ttl_s=3600.0,
        cold_tier=None,
    )
    manager = EngineSessionManager(bank=bank, idle_ttl_s=3600.0)
    n_threads = 28
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def worker(idx: int) -> None:
        try:
            sid = f"anon-race-{idx:03d}"
            sess = manager.get_or_create(sid)
            barrier.wait(timeout=5.0)
            with manager.generation_slot(sess, source="new") as held:
                assert manager.peek(held.session_id) is held
                assert held.slot_in_use()
                time.sleep(0.01)
                assert manager.peek(held.session_id) is held
        except BaseException as exc:
            with err_lock:
                errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert errors == []
    # Trigger one more creation after all concurrent generations finished.
    manager.get_or_create("anon-after-burst")
    assert len(manager._sessions) <= _MAX_BANKLESS_ANON_SESSIONS + 2


def test_serving_path_stale_sweep_respects_ttl_and_protects_pending():
    manager = EngineSessionManager(idle_ttl_s=10.0)
    old_idle = manager.get_or_create("named-old-idle")
    old_idle.last_access_s = time.time() - 60.0

    old_pending = manager.get_or_create("named-old-pending")
    old_pending.last_access_s = time.time() - 60.0
    old_pending.set_pending_postcommit(Future())

    old_tail = manager.get_or_create("named-old-tail")
    old_tail.last_access_s = time.time() - 60.0
    tail_ev = old_tail.begin_response_tail()

    try:
        manager._last_stale_sweep_s = time.monotonic() - 120.0
        fresh = manager.get_or_create("named-fresh")
        assert manager.peek("named-old-idle") is None
        assert manager.peek("named-old-pending") is old_pending
        assert manager.peek("named-old-tail") is old_tail
        assert manager.peek("named-fresh") is fresh
    finally:
        old_tail.end_response_tail(tail_ev, {"ok": True})


def test_request_spans_closes_clocks_across_nonstream_stream_and_errors():
    request_spans.reset_for_tests()
    app = FastAPI()
    app.add_middleware(request_spans.RequestArrivalClock)

    @app.get("/nonstream")
    async def nonstream(raw_request: Request):
        clk = request_spans.open_clock(
            "req-nonstream",
            arrival=request_spans.arrival_s(raw_request),
            handler_start=time.perf_counter(),
            raw_request=raw_request,
        )
        assert request_spans.clock_for("req-nonstream") is clk
        request_spans.publish(clk, {})
        return {"ok": True}

    @app.get("/stream")
    async def stream(raw_request: Request):
        clk = request_spans.open_clock(
            "req-stream",
            arrival=request_spans.arrival_s(raw_request),
            handler_start=time.perf_counter(),
            raw_request=raw_request,
        )

        async def body():
            assert request_spans.clock_for("req-stream") is clk
            yield b"chunk1\n"
            request_spans.refresh(clk, {})
            yield b"chunk2\n"

        return StreamingResponse(body(), media_type="text/plain")

    @app.get("/fail")
    async def fail(raw_request: Request):
        request_spans.open_clock(
            "req-fail",
            arrival=request_spans.arrival_s(raw_request),
            handler_start=time.perf_counter(),
            raw_request=raw_request,
        )
        raise RuntimeError("boom")

    try:
        client = TestClient(app, raise_server_exceptions=False)
        assert client.get("/nonstream").status_code == 200
        assert request_spans.clock_for("req-nonstream") is None

        resp = client.get("/stream")
        assert resp.status_code == 200
        assert resp.text == "chunk1\nchunk2\n"
        assert request_spans.clock_for("req-stream") is None

        assert client.get("/fail").status_code == 500
        assert request_spans.clock_for("req-fail") is None
        assert len(request_spans._LIVE) == 0
    finally:
        request_spans.reset_for_tests()


def test_session_bank_clear_flushes_metadata_and_shared_prefix_memo():
    bank = SessionBank(max_entries=4, max_bytes=1024 * 1024, per_session_max_bytes=512 * 1024)
    a = TokenTuple((1, 2, 3, 4))
    b = TokenTuple((1, 2, 3, 9))
    assert shared_prefix_len(a, b) == 3
    assert len(_shared_len_memo) >= 1
    bank._session_hits["s1"] = 5
    bank._record_oversized_skip("s1", (1, 2, 3), nbytes=999_999)
    bank.warn_oversized_snapshot_skip("s1", needed_nbytes=999_999)
    bank.clear()
    assert len(_shared_len_memo) == 0
    assert bank._session_hits == {}
    assert bank._oversized_skips == {}
    assert bank._oversized_warned_sessions == set()
    assert bank._session_last_active == {}
