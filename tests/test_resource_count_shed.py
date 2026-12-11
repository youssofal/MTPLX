"""A Metal buffer-count failure is answered by letting go of arrays (#640).

The field report (2.12.2, Flash-Next, Hermes Agent, 51 hours up): every
request failed with ``[metal::malloc] Resource limit (499000) exceeded.``
1,124 times in a row, each followed by the allocation-failure shed with
``bank_entries_evicted: 0`` and ``bank_bytes_after: 7130505904``, until a
restart. MLX refuses a new buffer once 499,000 are alive, whatever memory is
free (the Mac had 98% free), and it has already released its cache of free
buffers before it raises. The shed halved the bank's byte budget, which a
bank under that half (7.1 GB) answers by evicting nothing, then cleared the
allocator cache that was already empty: the next request met the same count.

A count failure now releases the saved state of every conversation that is
not generating (``release_idle_sessions``: the ones already on the SSD first),
never a session in flight, and the 507 says what happened. A byte failure
keeps its byte target. The allocator here is a double that counts the
buffers the bank's entries hold on top of a fixed baseline, the way MLX
counts every live buffer object.
"""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest

import mtplx.server.openai as srv
from mtplx.engine_session import EngineSessionManager
from mtplx.errors import is_allocation_failure, is_resource_count_failure
from mtplx.session_bank import SessionBank
from tests.test_memguard_admission import RUNTIME

GIB = 1024**3
COUNT_ERROR = "[metal::malloc] Resource limit (499000) exceeded."
LIMIT = 499_000
BUFFERS_PER_ENTRY = 750  # a Flash-Next entry: 48 layers' states and 8 checkpoints


class _MetalBuffers:
    """MLX's live-buffer count: weights, the request in flight and anything
    else the engine holds (``baseline``), plus the bank's entries."""

    def __init__(self, *, baseline: int) -> None:
        self.baseline = int(baseline)
        self.entries: list[weakref.ref] = []

    def hold(self, entry) -> None:
        self.entries.append(weakref.ref(entry))

    def live(self) -> int:
        gc.collect()
        alive = sum(1 for ref in self.entries if ref() is not None)
        return self.baseline + BUFFERS_PER_ENTRY * alive

    def allocate(self) -> None:
        """One new buffer, refused at the limit as MLX refuses it."""

        if self.live() >= LIMIT:
            raise RuntimeError(COUNT_ERROR)


def _put(bank, metal, tokens, *, session_id, nbytes) -> tuple[int, ...]:
    entry = bank.put(
        runtime=RUNTIME,
        token_ids=list(tokens),
        cache=[],
        logits=None,
        hidden=None,
        session_id=session_id,
        nbytes_override=int(nbytes),
    )
    assert entry is not None
    metal.hold(entry)
    return entry.token_ids


def _engine(*, idle_sessions: int = 3):
    """The #640 shape: a 16 GiB bank holding 7 GiB, under the byte shed's
    half-budget target, with one conversation generating and the rest idle,
    and the buffer count at the limit."""

    manager = EngineSessionManager(
        bank=SessionBank(max_entries=48, max_bytes=16 * GIB, per_session_max_bytes=16 * GIB),
        idle_ttl_s=3600,
    )
    metal = _MetalBuffers(baseline=0)
    live_key = _put(manager.bank, metal, range(1, 1001), session_id="hermes", nbytes=1 * GIB)
    idle_keys = [
        _put(
            manager.bank,
            metal,
            range(10_000 * (i + 1), 10_000 * (i + 1) + 1000),
            session_id=f"anon-{i}",
            nbytes=2 * GIB,
        )
        for i in range(idle_sessions)
    ]
    metal.baseline = LIMIT - BUFFERS_PER_ENTRY * (1 + idle_sessions)
    assert metal.live() == LIMIT
    generating = manager.get_or_create("hermes")
    assert generating.try_begin_generation()
    state = SimpleNamespace(
        sessions=manager,
        dashboard=SimpleNamespace(),
        memory_plan=None,
        allow_swap=False,
    )
    return state, manager, metal, generating, live_key, idle_keys


def _request(state, metal):
    """What a request does at the wall: its allocation fails and the server
    answers with the allocation-failure 507 (the stream and non-stream
    paths both call ``_allocation_failure_http_exception``)."""

    try:
        metal.allocate()
    except RuntimeError as exc:
        assert is_allocation_failure(exc)
        return srv._allocation_failure_http_exception(state, exc)
    return None


@pytest.fixture(autouse=True)
def _no_mlx_cache(monkeypatch):
    import mlx.core as mx

    monkeypatch.setattr(mx, "clear_cache", lambda: None)


def test_the_count_message_is_told_apart_from_a_memory_one():
    assert is_resource_count_failure(RuntimeError(COUNT_ERROR))
    assert not is_resource_count_failure(
        RuntimeError("[metal::malloc] Attempting to allocate 9 bytes which is "
                     "greater than the maximum allowed buffer size")
    )
    assert not is_resource_count_failure(RuntimeError("Insufficient Memory"))
    assert not is_resource_count_failure(ValueError(COUNT_ERROR))


def test_a_count_failure_releases_the_idle_conversations_and_the_next_request_runs():
    state, manager, metal, generating, live_key, idle_keys = _engine()
    try:
        refused = _request(state, metal)
        assert refused is not None and refused.status_code == 507
        # The next request finds room: the count fell under the limit.
        assert _request(state, metal) is None
        assert metal.live() < LIMIT
    finally:
        generating.end_generation()
    # The conversation generating keeps its state; the idle ones gave theirs.
    assert live_key in manager.bank._entries
    assert not any(key in manager.bank._entries for key in idle_keys)
    shed = state.dashboard.memory_guard_events[-1]
    assert shed["action"] == "resource_count_shed"
    assert shed["released_entries"] == len(idle_keys)
    assert shed["released_sessions"] == ["anon-0", "anon-1", "anon-2"]
    assert shed["bank_entries_after"] == 1


def test_the_507_says_it_is_a_buffer_count_and_not_memory():
    state, _manager, metal, generating, _live, _idle = _engine()
    try:
        refused = _request(state, metal)
    finally:
        generating.end_generation()
    detail = refused.detail
    assert "Resource limit (499000)" in detail
    assert "not a shortage of memory" in detail
    assert "3 idle conversations" in detail
    # The advice for a memory shortfall would send the user the wrong way.
    assert "context-window" not in detail


def test_with_nothing_idle_left_the_507_says_a_restart_recovers():
    state, _manager, metal, generating, _live, _idle = _engine(idle_sessions=0)
    try:
        refused = _request(state, metal)
        # Nothing the engine may release holds the buffers: the next request
        # meets the same count, and the answer says so.
        assert _request(state, metal) is not None
    finally:
        generating.end_generation()
    assert "restart" in refused.detail
    assert state.dashboard.memory_guard_events[-1]["released_entries"] == 0


def test_a_memory_failure_keeps_its_byte_target():
    """A byte shortfall is not a count one: the idle conversations under the
    half-budget target stay, as before."""

    state, manager, _metal, generating, live_key, idle_keys = _engine()
    try:
        refused = srv._allocation_failure_http_exception(
            state, RuntimeError("[metal::malloc] Insufficient Memory")
        )
    finally:
        generating.end_generation()
    assert refused.status_code == 507
    assert all(key in manager.bank._entries for key in idle_keys + [live_key])
    assert state.dashboard.memory_guard_events[-1]["action"] == "allocation_failure_shed"


def test_resource_count_shed_runs_gc_collect_before_clear_cache_to_free_cycles(monkeypatch):
    """Cyclic evicted payloads must be broken by gc.collect() BEFORE mx.clear_cache()
    runs, otherwise Metal buffer refs stay alive across cache clearing."""
    import mlx.core as mx

    class _CyclicBufferHolder:
        def __init__(self) -> None:
            self.self_ref = self

    state, manager, _metal, generating, live_key, idle_keys = _engine(idle_sessions=1)
    idle_entry = manager.bank._entries[idle_keys[0]]
    cyclic = _CyclicBufferHolder()
    idle_entry.cache_ref = cyclic
    cyclic_ref = weakref.ref(cyclic)
    del cyclic

    events: list[str] = []
    alive_at_clear_cache: list[bool] = []
    real_gc_collect = gc.collect

    def tracked_gc_collect(*args, **kwargs):
        events.append("gc.collect")
        return real_gc_collect(*args, **kwargs)

    def tracked_clear_cache():
        events.append("mx.clear_cache")
        alive_at_clear_cache.append(cyclic_ref() is not None)

    monkeypatch.setattr(srv.gc, "collect", tracked_gc_collect)
    monkeypatch.setattr(mx, "clear_cache", tracked_clear_cache)

    try:
        refused = srv._allocation_failure_http_exception(state, RuntimeError(COUNT_ERROR))
    finally:
        generating.end_generation()

    assert refused.status_code == 507
    assert events == ["gc.collect", "mx.clear_cache"]
    assert alive_at_clear_cache == [False]
    assert live_key in manager.bank._entries
    assert idle_keys[0] not in manager.bank._entries


def test_resource_count_shed_evicts_unreferenced_v3_cow_prefixes_and_keeps_active_leases():
    """Idle V3 CoW prefix checkpoints hold Metal KV/SSM buffers outside SessionBank;
    evict unreferenced ones while never touching an active lease (refcount > 0)."""
    from mtplx.batching.cow_prefix import CowPrefixStore, PrefixIdentityKey

    class _BufferPayload:
        pass

    store = CowPrefixStore(max_bytes=1 << 30)
    idle_payload = _BufferPayload()
    leased_payload = _BufferPayload()

    idle_id = PrefixIdentityKey(
        token_prefix_hash="idle-hash",
        prefix_tokens=256,
        execution_profile_digest="prof-1",
    )
    leased_id = PrefixIdentityKey(
        token_prefix_hash="leased-hash",
        prefix_tokens=256,
        execution_profile_digest="prof-1",
    )
    idle_ckpt = store.publish(idle_id, [idle_payload], bytes_per_page_override=1024)
    leased_ckpt = store.publish(leased_id, [leased_payload], bytes_per_page_override=1024)
    idle_ref = weakref.ref(idle_ckpt.pages[0].read())
    leased_ref = weakref.ref(leased_ckpt.pages[0].read())
    lease = store.acquire_lease(leased_id, slot_id=1)
    assert lease is not None
    del idle_payload, leased_payload, idle_ckpt, leased_ckpt

    state, _manager, _metal, generating, _live_key, _idle_keys = _engine(idle_sessions=0)
    state.v3_cow_prefix_store = store
    try:
        refused = srv._allocation_failure_http_exception(state, RuntimeError(COUNT_ERROR))
    finally:
        generating.end_generation()
        lease.release()

    assert refused.status_code == 507
    shed = state.dashboard.memory_guard_events[-1]
    assert shed["cow_prefix_evicted"] == 1
    assert shed["cow_prefix_released_bytes"] == 1024
    assert idle_ref() is None
    assert leased_ref() is not None
    assert store.lookup(idle_id) is None
    assert store.lookup(leased_id) is not None
    assert "idle GPU caches" in refused.detail
    assert "Restart the engine" not in refused.detail


def test_resource_count_shed_releases_vision_embed_cache_and_idle_retrieval_models(monkeypatch):
    """Cached vision embeddings and idle retrieval weights hold Metal buffers too;
    shed idle entries while sparing any retrieval model pinned by an active request."""
    from pathlib import Path
    from mtplx.retrieval import RetrievalRegistry, RetrievalSpec

    monkeypatch.setattr(
        "mtplx.hf_loader.resolve_model_path",
        lambda ref, cache_dir=None: Path("/models") / str(ref).rsplit("/", 1)[-1],
    )
    registry = RetrievalRegistry()
    idle_spec = RetrievalSpec("idle-embed", "org/idle-embed", "embedding")
    busy_spec = RetrievalSpec("busy-embed", "org/busy-embed", "embedding")
    registry.register(idle_spec)
    registry.register(busy_spec)

    with registry._acquire(idle_spec) as idle_backend:
        idle_backend._model = object()
        idle_backend.weight_bytes = 512_000_000

    class _VisionTensor:
        pass

    vision_obj = _VisionTensor()
    vision_ref = weakref.ref(vision_obj)
    with srv._VISION_EMBED_CACHE_LOCK:
        srv._VISION_EMBED_CACHE[("img-sha", 1)] = (vision_obj, 64, (1, 8, 8))
    del vision_obj

    state, _manager, _metal, generating, _live_key, _idle_keys = _engine(idle_sessions=0)
    state.retrieval = registry
    try:
        with registry._acquire(busy_spec) as busy_backend:
            busy_backend._model = object()
            busy_backend.weight_bytes = 256_000_000
            refused = srv._allocation_failure_http_exception(state, RuntimeError(COUNT_ERROR))
            assert busy_backend.loaded is True
    finally:
        generating.end_generation()

    assert refused.status_code == 507
    shed = state.dashboard.memory_guard_events[-1]
    assert shed["vision_cache_evicted"] == 1
    assert shed["retrieval_unloaded"] == 1
    assert shed["retrieval_freed_bytes"] == 512_000_000
    assert idle_backend.loaded is False
    assert vision_ref() is None


def test_anonymous_bank_entries_evict_cleanly_and_prefill_plan_classifies_count_shed():
    """Anonymous (session_id=None) entries must not put 'None' in released_sessions,
    and resource_count_failure evictions classify as CAUSE_FREED_FOR_MEMORY."""
    from mtplx.prefill_plan import CAUSE_FREED_FOR_MEMORY, explain_reread, reread_facts

    state, manager, metal, generating, live_key, idle_keys = _engine(idle_sessions=1)
    anon_key = _put(manager.bank, metal, range(90_000, 91_000), session_id=None, nbytes=1 * GIB)
    try:
        srv._allocation_failure_http_exception(state, RuntimeError(COUNT_ERROR))
    finally:
        generating.end_generation()

    shed = state.dashboard.memory_guard_events[-1]
    assert "None" not in shed["released_sessions"]
    assert shed["released_sessions"] == ["anon-0"]
    assert shed["released_entries"] == 2
    assert anon_key not in manager.bank._entries
    assert live_key in manager.bank._entries

    facts = reread_facts(
        session_bank=manager.bank,
        session_id="anon-0",
        bank_ids=list(range(10_000, 11_000)),
        restore_point=0,
        source="none",
    )
    assert explain_reread(facts, session_served_before=True)["cause"] == CAUSE_FREED_FOR_MEMORY


def test_allocation_failure_shed_also_runs_gc_collect_before_clear_cache(monkeypatch):
    import mlx.core as mx

    state, _manager, _metal, generating, _live_key, _idle_keys = _engine(idle_sessions=1)
    events: list[str] = []
    real_gc_collect = gc.collect

    monkeypatch.setattr(
        srv.gc, "collect", lambda *a, **kw: (events.append("gc.collect"), real_gc_collect(*a, **kw))[1]
    )
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("mx.clear_cache"))
    try:
        receipt = srv._shed_after_allocation_failure(state)
    finally:
        generating.end_generation()

    assert events == ["gc.collect", "mx.clear_cache"]
    assert receipt["cache_cleared"] is True
    assert "gc_collected" in receipt
