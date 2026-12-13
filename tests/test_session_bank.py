from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from mtplx.cache_state import CacheSnapshot
from mtplx.session_bank import SessionBank


class DenseMaterializingCache:
    @property
    def state(self):
        raise RuntimeError("Paged KV cache attempted to materialize active K/V arrays")


class TrimmableLiveCache:
    def __init__(self, offset: int):
        self.offset = offset
        self.trimmed: list[int] = []

    @property
    def state(self):
        raise RuntimeError("Paged KV cache attempted to materialize active K/V arrays")

    def is_trimmable(self) -> bool:
        # Models a real attention KV container; without this the bank's
        # conservative recurrent detection treats it as untrimmable state and
        # boundary-true restores fail closed.
        return True

    def trim(self, n: int) -> int:
        self.trimmed.append(int(n))
        self.offset -= int(n)
        return int(n)


class RuntimeWithCaches:
    model_path = Path("models/example")
    mtp_enabled = True

    def make_cache(self):
        return [TrimmableLiveCache(0)]

    def make_mtp_cache(self):
        return [TrimmableLiveCache(0)]


def test_session_bank_skips_single_oversized_snapshot_before_insert():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)

    entry = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3],
        cache=[],
        logits=None,
        hidden=None,
        session_id="session-1",
        nbytes_override=2048,
    )

    assert entry is None
    assert len(bank) == 0
    assert bank.last_put_nbytes == 2048
    assert bank.last_put_skipped_oversized_snapshot is True
    assert bank.eviction_log[-1]["reason"] == "skipped_oversized_snapshot"


def test_session_bank_skips_dense_materializing_snapshot():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)

    entry = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3],
        cache=[DenseMaterializingCache()],
        logits=None,
        hidden=None,
        session_id="session-1",
    )

    assert entry is None
    assert len(bank) == 0
    assert bank.last_put_skipped_oversized_snapshot is True
    assert bank.eviction_log[-1]["reason"] == "skipped_dense_materializing_snapshot"


def test_session_bank_oversized_prompt_prefix_can_use_live_reference_lease():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = RuntimeWithCaches()
    cache = [TrimmableLiveCache(offset=11)]
    mtp_cache = [TrimmableLiveCache(offset=11)]

    entry = bank.put(
        runtime=runtime,
        token_ids=list(range(10)),
        cache=cache,
        logits="logits",
        hidden="hidden",
        keep_live_ref=True,
        session_id="session-1",
        mtp_history_policy="committed",
        mtp_history_cache_ref=mtp_cache,
        snapshot_epoch=10,
        mtp_snapshot_epoch=10,
        nbytes_override=2048,
    )

    assert entry is not None
    assert entry.live_ref_only is True
    assert entry.cache_ref is cache
    assert entry.mtp_history_cache_ref is mtp_cache
    assert bank.eviction_log[-1]["fallback"] == "live_reference_lease"

    restored = bank.restore(
        runtime,
        list(range(10)),
        mode="reference",
        session_id="session-1",
        mtp_history_policy="committed",
    )

    assert restored is not None
    assert restored.restore_mode == "reference_lease"
    assert restored.cache is cache
    assert restored.mtp_history_cache is mtp_cache
    # The trunk lands at the entry's end, where a clone lands: an identical
    # prompt decodes from the stored logits, so a cache one slot short
    # wrote its first answer token over its last prompt token. The draft
    # history keeps its own convention, one row behind the prefix.
    assert cache[0].offset == 10
    assert mtp_cache[0].offset == 9
    assert entry.cache_ref is None
    assert entry.mtp_history_cache_ref is None


def test_session_bank_clone_restore_can_use_custom_cache_factory():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    custom_cache = ["prefill-layout-cache"]

    entry = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3],
        cache=[],
        logits="logits",
        hidden="hidden",
        session_id="session-1",
        nbytes_override=128,
    )
    assert entry is not None

    restored = bank.restore(
        runtime,
        [1, 2, 3, 4],
        mode="clone",
        cache_factory=lambda: custom_cache,
    )

    assert restored is not None
    assert restored.cache is custom_cache
    assert restored.restore_mode == "clone"


def test_session_bank_live_reference_can_restore_block_prefix_boundary():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = RuntimeWithCaches()
    cache = [TrimmableLiveCache(offset=1199)]
    mtp_cache = [TrimmableLiveCache(offset=1199)]

    entry = bank.put(
        runtime=runtime,
        token_ids=list(range(1200)),
        cache=cache,
        logits="logits",
        hidden="hidden",
        keep_live_ref=True,
        session_id="session-1",
        mtp_history_policy="committed",
        mtp_history_cache_ref=mtp_cache,
        snapshot_epoch=1200,
        mtp_snapshot_epoch=1200,
        nbytes_override=2048,
    )

    assert entry is not None
    assert entry.live_ref_only is True

    restored = bank.restore_entry_prefix_cache(
        runtime,
        entry,
        1024,
        mode="reference",
    )

    assert restored is not None
    restored_cache, restored_mtp_cache, restore_mode, restore_point, boundary_hidden = (
        restored
    )
    assert restored_cache is cache
    assert restored_mtp_cache is mtp_cache
    assert restore_mode == "reference_lease"
    assert restore_point == 1024
    assert boundary_hidden is None
    assert cache[0].offset == 1023
    assert mtp_cache[0].offset == 1023
    assert entry.cache_ref is None
    assert entry.mtp_history_cache_ref is None


def test_session_bank_near_prefix_trims_mtp_history_by_gap_not_absolute_offset():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = RuntimeWithCaches()
    cache = [TrimmableLiveCache(offset=1199)]
    mtp_cache = [TrimmableLiveCache(offset=127)]

    entry = bank.put(
        runtime=runtime,
        token_ids=list(range(1200)),
        cache=cache,
        logits="logits",
        hidden="hidden",
        keep_live_ref=True,
        session_id="session-1",
        mtp_history_policy="last_window",
        mtp_history_cache_ref=mtp_cache,
        snapshot_epoch=1200,
        mtp_snapshot_epoch=1200,
        nbytes_override=2048,
    )

    assert entry is not None

    restored = bank.restore_entry_prefix_cache(
        runtime,
        entry,
        1199,
        mode="reference",
    )

    assert restored is not None
    assert cache[0].trimmed == [1]
    assert mtp_cache[0].trimmed == [1]
    assert cache[0].offset == 1198
    assert mtp_cache[0].offset == 126


def test_session_bank_near_prefix_candidates_only_accept_boundary_drift():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    entry = bank.put(
        runtime=runtime,
        token_ids=list(range(200)),
        cache=[],
        logits=None,
        hidden=None,
        session_id="session-1",
        nbytes_override=128,
    )
    assert entry is not None

    near = list(range(197)) + [10_001, 10_002, 10_003, 10_004]
    far = list(range(120)) + [20_001, 20_002]

    candidates = bank.near_prefix_candidates(
        near,
        max_token_gap=8,
        min_matched_tokens=64,
    )

    assert candidates == [(entry, 197)]
    assert (
        bank.near_prefix_candidates(
            far,
            max_token_gap=8,
            min_matched_tokens=64,
            allow_block_prefix=False,
        )
        == []
    )


def test_session_bank_near_prefix_rejects_prompt_inside_longer_completion():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    entry = bank.put(
        runtime=runtime,
        token_ids=list(range(70)) + [90_001, 90_002],
        cache=[],
        logits=None,
        hidden=None,
        session_id="session-1",
        nbytes_override=128,
    )
    assert entry is not None

    prompt_only = list(range(70))

    assert (
        bank.near_prefix_candidates(
            prompt_only,
            max_token_gap=8,
            min_matched_tokens=64,
            allow_block_prefix=True,
        )
        == []
    )


def test_session_bank_contained_long_prompt_uses_block_prefix_not_answer_tail():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    entry = bank.put(
        runtime=runtime,
        token_ids=list(range(1200)),
        cache=[],
        logits=None,
        hidden=None,
        session_id="session-1",
        nbytes_override=128,
    )
    assert entry is not None

    prompt_inside_completion = list(range(1197))
    candidates = bank.near_prefix_candidates(
        prompt_inside_completion,
        max_token_gap=8,
        min_matched_tokens=64,
        block_size=256,
        block_min_matched_tokens=512,
        allow_block_prefix=True,
    )

    # kvcache-v2: matches are token-exact (no block quantization) for entries
    # that can restore at any offset. A contained prompt restores at its own
    # full length; the trim + seed-forward make that state cold-identical, so
    # the pre-v2 "back off to the last block edge" conservatism is obsolete.
    assert candidates == [(entry, 1197)]
    assert bank.last_prefix_diagnostic is not None
    assert bank.last_prefix_diagnostic["restore_kind"] == "near_boundary"


def test_session_bank_block_prefix_candidates_restore_large_agent_overlap():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    entry = bank.put(
        runtime=runtime,
        token_ids=list(range(1200)),
        cache=[],
        logits=None,
        hidden=None,
        session_id="session-1",
        nbytes_override=128,
    )
    assert entry is not None

    followup = list(range(1050)) + [99_001, 99_002, 99_003]
    candidates = bank.near_prefix_candidates(
        followup,
        max_token_gap=8,
        min_matched_tokens=64,
        block_size=256,
        block_min_matched_tokens=512,
        allow_block_prefix=True,
    )

    # kvcache-v2 token-granularity: the agent follow-up diverges at 1050, so
    # the candidate matches exactly there instead of backing off to 1024.
    assert candidates == [(entry, 1050)]
    assert bank.last_prefix_diagnostic is not None
    assert bank.last_prefix_diagnostic["restore_kind"] == "block_prefix"
    assert bank.last_prefix_diagnostic["new_prefill_tokens"] == len(followup) - 1050


# --- prefix-supersede (2026-07-04 multitask capacity fix) --------------------
# One busy OpenCode conversation banked 13/16 RAM entries (20.6 of 24 GB),
# a third of them strict prefixes of a newer entry; multitasking across
# projects then churned every other project out of RAM. A newer entry that
# extends an older one dominates it for every restore shape, so the bank
# drops the contained entry at put() time.


def test_session_bank_put_supersedes_contained_prefixes():
    bank = SessionBank(max_entries=8, max_bytes=4096, per_session_max_bytes=2048)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)

    short = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3, 4],
        cache=[],
        logits=None,
        hidden=None,
        session_id="round-1",
        nbytes_override=64,
    )
    assert short is not None

    longer = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3, 4, 5, 6],
        cache=[],
        logits=None,
        hidden=None,
        session_id="round-2",
        nbytes_override=64,
    )
    assert longer is not None

    assert len(bank) == 1
    assert bank.longest_prefix([1, 2, 3, 4, 5, 6, 7]) is longer
    assert bank.eviction_log[-1]["reason"] == "superseded_by_longer_prefix"
    assert bank.eviction_log[-1]["prefix_len"] == 4


def test_session_bank_put_keeps_divergent_and_policy_mismatched_entries():
    bank = SessionBank(max_entries=8, max_bytes=4096, per_session_max_bytes=2048)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)

    divergent = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 9, 9],
        cache=[],
        logits=None,
        hidden=None,
        session_id="other-project",
        nbytes_override=64,
    )
    policy_mismatch = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3],
        cache=[],
        logits=None,
        hidden=None,
        session_id="old-policy",
        policy_fingerprint="policy-A",
        nbytes_override=64,
    )
    container = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3, 4, 5],
        cache=[],
        logits=None,
        hidden=None,
        session_id="round-2",
        policy_fingerprint="policy-B",
        nbytes_override=64,
    )

    assert divergent is not None
    assert policy_mismatch is not None
    assert container is not None
    # The divergent prefix is not contained; the contained entry carries a
    # different policy fingerprint and can serve requests the container
    # cannot. Both must survive.
    assert len(bank) == 3


def test_session_bank_recurrent_container_without_boundaries_does_not_supersede():
    bank = SessionBank(max_entries=8, max_bytes=4096, per_session_max_bytes=2048)
    runtime = RuntimeWithCaches()

    class RecurrentCache:
        state = None

        def is_trimmable(self) -> bool:
            return False

    short = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3, 4],
        cache=[RecurrentCache()],
        logits=None,
        hidden=None,
        session_id="round-1",
        nbytes_override=64,
    )
    longer = bank.put(
        runtime=runtime,
        token_ids=[1, 2, 3, 4, 5, 6],
        cache=[RecurrentCache()],
        logits=None,
        hidden=None,
        session_id="round-2",
        nbytes_override=64,
    )

    assert short is not None
    assert longer is not None
    # A recurrent container with no interior boundaries fails closed on
    # sub-prefix restores, so the shorter exact frontier still adds coverage.
    assert len(bank) == 2


def test_eviction_log_is_bounded_for_daemon_lifetime():
    # The log is appended on every eviction/skip forever while health
    # snapshots read only the newest entries: an unbounded list is pure
    # retention on a long-running agent daemon (external review F5).
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    assert bank.eviction_log.maxlen == 256
    for index in range(300):
        bank.put(
            runtime=runtime,
            token_ids=[1, 2, index],
            cache=[],
            logits=None,
            hidden=None,
            session_id=f"session-{index}",
            nbytes_override=2048,
        )
    assert len(bank.eviction_log) == 256
    # Newest entry survives at the tail; the oldest 44 fell off the front.
    assert bank.eviction_log[-1]["reason"] == "skipped_oversized_snapshot"


def test_cross_session_eviction_prefers_idle_sessions_over_active_ones():
    # 2026-07-31 live incident: cross-session LRU pressure evicted a
    # mid-run coding session's warm entry, forcing an 85.6k-token full
    # re-prefill on its next turn. Sessions that touched the bank within
    # the active-pin TTL are eviction-last under cross-session pressure.
    bank = SessionBank(max_entries=8, max_bytes=1000, per_session_max_bytes=1000)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    bank.put(
        runtime=runtime, token_ids=[1, 2, 3], cache=[], logits=None,
        hidden=None, session_id="idle", nbytes_override=400,
    )
    bank.put(
        runtime=runtime, token_ids=[9, 9, 9], cache=[], logits=None,
        hidden=None, session_id="active", nbytes_override=400,
    )
    # The idle session went stale past the TTL; rig last_access so pure LRU
    # would pick the ACTIVE session's entry — the preference must override.
    bank._session_last_active["idle"] -= bank.active_pin_ttl_s + 1.0
    for entry in bank._entries.values():
        entry.last_access_s = 0.0 if entry.session_id == "active" else 1e12
    bank.put(
        runtime=runtime, token_ids=[5, 5, 5], cache=[], logits=None,
        hidden=None, session_id="trigger", nbytes_override=400,
    )
    survivors = {entry.session_id for entry in bank._entries.values()}
    assert survivors == {"active", "trigger"}
    assert bank.eviction_log[-1]["session_id"] == "idle"
    assert bank.eviction_log[-1]["session_active"] is False


def test_active_session_over_its_own_budget_still_self_evicts():
    # Per-session budget enforcement is self-inflicted pressure: an active
    # session exceeding its own cap sheds its oldest entries even while
    # pinned, keeping the newest (protected) snapshot.
    bank = SessionBank(max_entries=8, max_bytes=10_000, per_session_max_bytes=500)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    bank.put(
        runtime=runtime, token_ids=[1, 2], cache=[], logits=None,
        hidden=None, session_id="live", nbytes_override=300,
    )
    bank.put(
        runtime=runtime, token_ids=[7, 7, 7], cache=[], logits=None,
        hidden=None, session_id="live", nbytes_override=300,
    )
    lens = sorted(entry.prefix_len for entry in bank._entries.values())
    assert lens == [3]
    assert bank.eviction_log[-1]["session_id"] == "live"


def test_per_session_entry_retention_bounds_divergent_siblings():
    # 2026-08-01 live leak: divergent same-session tails are not strict
    # prefixes, so supersede never fires and one agent session accumulated
    # 5 near-duplicate multi-GB snapshots. Newest-K retention bounds it.
    bank = SessionBank(max_entries=16, max_bytes=10_000, per_session_max_bytes=10_000)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    for i in range(5):
        bank.put(
            runtime=runtime, token_ids=[7, 7, 100 + i], cache=[], logits=None,
            hidden=None, session_id="agent", nbytes_override=100,
        )
    survivors = sorted(e.token_ids[-1] for e in bank._entries.values())
    assert len(survivors) == bank.per_session_max_entries == 3
    assert 104 in survivors  # newest always kept
    assert bank.eviction_log[-1]["reason"] == "session_entry_retention"
    # Other sessions unaffected by one session's churn.
    bank.put(
        runtime=runtime, token_ids=[9, 9, 9], cache=[], logits=None,
        hidden=None, session_id="other", nbytes_override=100,
    )
    assert sum(1 for e in bank._entries.values() if e.session_id == "other") == 1
    assert sum(1 for e in bank._entries.values() if e.session_id == "agent") == 3


class _RecurrentLayer:
    """Untrimmable GDN-style layer: marks the entry as hybrid/recurrent."""

    state = ()

    def is_trimmable(self) -> bool:
        return False


def _hybrid_runtime():
    return SimpleNamespace(
        model_path=Path("models/example"), mtp_enabled=True,
        make_cache=list, make_mtp_cache=list,
    )


def _put_recurrent(bank, runtime, tokens):
    return bank.put(
        runtime=runtime, token_ids=tokens, cache=[_RecurrentLayer()], logits=None,
        hidden=None, session_id="agent", nbytes_override=10,
        gdn_boundaries=[(48, CacheSnapshot((), ()))],
    )


def _agent_turn_with_retry_lineage(bank, runtime, *, postcommit_lands):
    """Each agent turn is a first pass (lineage A)
    plus a tool-fed retry (lineage B, diverging early). The async postcommit
    restores A's prompt prefix and banks the re-rendered history; the next
    turn's first pass then extends that history."""
    history = list(range(100))
    retry_prev = history[:50] + [900] * 10
    first_pass = history[:80]
    retry = history[:50] + [901] * 12
    for tokens in (retry_prev, first_pass, retry):
        _put_recurrent(bank, runtime, tokens)
    next_first_pass_source = first_pass
    if postcommit_lands:
        with bank.maintenance_reads():
            assert bank.restore(runtime, history[:90], session_id="agent") is not None
        _put_recurrent(bank, runtime, history[:90])
        next_first_pass_source = history[:90]
    restored = bank.restore(runtime, history[:95], session_id="agent")
    assert restored.entry.prefix_len == len(next_first_pass_source)
    _put_recurrent(bank, runtime, history[:95])
    return tuple(retry)


def test_postcommit_restore_keeps_the_retry_lineage_under_retention():
    runtime = _hybrid_runtime()
    for postcommit_lands in (False, True):
        bank = SessionBank(max_entries=16, max_bytes=10_000, per_session_max_bytes=10_000)
        retry = _agent_turn_with_retry_lineage(
            bank, runtime, postcommit_lands=postcommit_lands
        )
        assert bank.per_session_max_entries == 3
        assert retry in bank._entries, f"postcommit_lands={postcommit_lands}"


def test_maintenance_reads_do_not_refresh_recency_but_client_reads_do():
    runtime = _hybrid_runtime()
    bank = SessionBank(max_entries=4, max_bytes=10_000, per_session_max_bytes=10_000)
    entry = _put_recurrent(bank, runtime, list(range(80)))
    stamped = entry.last_access_s
    with bank.maintenance_reads():
        assert bank.restore(runtime, list(range(90)), session_id="agent") is not None
    assert entry.last_access_s == stamped
    assert entry.hits == 1
    assert bank.restore(runtime, list(range(90)), session_id="agent") is not None
    assert entry.last_access_s > stamped


def test_longest_shared_prefix_tokens_sees_entries_that_are_not_exact_prefixes():
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)
    shared = list(range(1, 41))
    # The forced-round shape: prompt + sentinel + completion, then a follow-up
    # prompt that shares the 40-token head but not the sentinel.
    bank.put(
        runtime=runtime,
        token_ids=shared + [901, 902, 903],
        cache=[],
        logits=None,
        hidden=None,
        session_id="agent",
        nbytes_override=16,
    )
    bank.put(
        runtime=runtime,
        token_ids=[7, 8, 9, 10],
        cache=[],
        logits=None,
        hidden=None,
        session_id="other",
        nbytes_override=16,
    )
    follow_up = shared + [501, 502, 503, 504]

    assert bank.longest_prefix(follow_up) is None
    assert bank.longest_shared_prefix_tokens(follow_up) == 40
    assert bank.longest_shared_prefix_tokens(follow_up, session_id="agent") == 40
    assert bank.longest_shared_prefix_tokens(follow_up, session_id="other") == 0
    assert bank.longest_shared_prefix_tokens([7, 8, 9, 99]) == 3
    assert bank.longest_shared_prefix_tokens([]) == 0


def test_session_bank_names_the_oversized_skip_on_the_next_miss():
    # Issue #499 (2026-09-16 repro on a 48 GB plan): a 142k-token turn's
    # snapshot was refused for size and the next turn reported the cold
    # tier's ``ssd_prefix_miss``, which hid the cause. The refusal is the
    # miss reason for that conversation; another conversation is not blamed.
    bank = SessionBank(max_entries=4, max_bytes=1024, per_session_max_bytes=512)
    runtime = RuntimeWithCaches()

    assert (
        bank.put(
            runtime=runtime,
            token_ids=[1, 2, 3],
            cache=[],
            logits=None,
            hidden=None,
            session_id="session-1",
            nbytes_override=2048,
        )
        is None
    )
    assert bank.to_dict()["last_oversized_skip"]["prefix_len"] == 3

    assert bank.restore(runtime, [1, 2, 3, 4], mode="clone", session_id="session-1") is None
    assert bank.last_miss_reason == "oversized_snapshot_skipped"

    assert bank.restore(runtime, [7, 8, 9, 10], mode="clone", session_id="session-1") is None
    assert bank.last_miss_reason != "oversized_snapshot_skipped"


# --- per-session retention decoupled from prefix supersede -------------------


def _hybrid_bank(**kw):
    from mlx_lm.models.cache import ArraysCache, KVCache

    rt = SimpleNamespace(
        model_path=Path("models/hybrid-example"), mtp_enabled=False,
        make_cache=lambda: [KVCache(), ArraysCache(size=2)], make_mtp_cache=lambda: [KVCache()],
    )
    return SessionBank(max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24, **kw), rt


def _put_real_hybrid(
    bank: SessionBank, rt, tokens, marker: float, *,
    session_id: str = "agent", mode: str = "put", age: float | None = None, **kw,
):
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache
    from mtplx.cache_state import snapshot_cache

    kv, rec = KVCache(), ArraysCache(size=2)
    kv.one_copy_store = kw.pop("one_copy", False)
    kv.update_and_fetch(
        mx.full((1, 2, len(tokens), 4), marker, dtype=mx.float16),
        mx.full((1, 2, len(tokens), 4), marker + 0.5, dtype=mx.float16),
    )
    rec[0], rec[1] = mx.full((1, 2, 4), marker), mx.full((1, 2, 4, 4), marker)
    mx.eval(kv.keys, kv.values, rec[0], rec[1])
    cache = [kv, rec]
    common = dict(runtime=rt, token_ids=tokens, logits=mx.full((1, 4), marker), session_id=session_id, **kw)
    if mode == "snapshot":
        entry = bank.put_snapshot(
            cache_snapshot=snapshot_cache(cache), snapshot_epoch=len(tokens), has_recurrent=True, **common,
        )
    elif mode == "pin":
        entry = bank.pin_system_tools_boundary(cache=cache, **common)
    else:
        entry = bank.put(cache=cache, hidden=None, snapshot_epoch=len(tokens), **common)
    if age is not None and entry is not None:
        entry.last_access_s = entry.created_at_s = entry.created_at_s - age
    return entry


def test_recurrent_without_boundaries_caps_durable_put_and_put_snapshot():
    turns = [list(range(1, 1 + 4 * i)) for i in range(1, 7)]
    for mode in ("put", "snapshot"):
        bank, rt = _hybrid_bank()
        assert bank.per_session_max_entries == 3
        other = _put_real_hybrid(bank, rt, list(range(500, 508)), 99.0, session_id="other")
        for idx, toks in enumerate(turns, start=1):
            entry = _put_real_hybrid(bank, rt, toks, float(idx), mode=mode)
            assert entry is not None and entry.has_recurrent and entry.gdn_boundaries == []
            assert sum(e.session_id == "agent" for e in bank._entries.values()) == min(idx, 3)
            assert idx > 3 or tuple(turns[0]) in bank._entries
        assert sorted(e.prefix_len for e in bank._entries.values() if e.session_id == "agent") == [16, 20, 24]
        assert other is not None and [e for e in bank._entries.values() if e.session_id == "other"] == [other]
        assert sum(r["reason"] == "session_entry_retention" for r in bank.eviction_log) == 3
        assert all(r["reason"] != "superseded_by_longer_prefix" for r in bank.eviction_log)
        hit = bank.restore(rt, turns[3], mode="clone", session_id="agent")
        assert hit is not None and hit.entry.prefix_len == 16 and float(hit.cache[1][0][0, 0, 0].item()) == 4.0


def test_recurrent_live_lease_coexists_with_capped_durable_entries():
    bank, rt = _hybrid_bank()
    for turn in range(1, 7):
        prompt = list(range(1, 1 + 4 * turn))
        durable = _put_real_hybrid(bank, rt, prompt, float(turn), keep_live_ref=False)
        assert durable is not None and not durable.live_ref_only
        assert sum(not e.live_ref_only for e in bank._entries.values()) == min(turn, 3)
        assert not any(e.live_ref_only for e in bank._entries.values())
        lease = _put_real_hybrid(
            bank, rt, prompt + [900 + turn, 950 + turn], float(turn) + 0.1, keep_live_ref=True, one_copy=True,
        )
        assert lease is not None and lease.live_ref_only
        assert sum(not e.live_ref_only for e in bank._entries.values()) == min(turn, 3)
        assert [e for e in bank._entries.values() if e.live_ref_only] == [lease]
    alt = _put_real_hybrid(bank, rt, list(range(1, 21)) + [777, 778], 7.0, keep_live_ref=True, one_copy=True)
    assert alt is not None and alt.live_ref_only
    assert sorted(e.prefix_len for e in bank._entries.values() if not e.live_ref_only) == [16, 20, 24]
    assert [e for e in bank._entries.values() if e.live_ref_only] == [alt]


def test_recurrent_retention_protects_new_entry_valid_retry_and_pins():
    turns = [list(range(1, 1 + 4 * i)) for i in range(1, 5)]

    bank_p, rt = _hybrid_bank()
    assert all(_put_real_hybrid(bank_p, rt, t, float(i), age=-10_000.0 - 10.0 * i) is not None for i, t in enumerate(turns[:3], 1))
    assert _put_real_hybrid(bank_p, rt, turns[3], 4.0) is not None
    assert set(bank_p._entries) == {tuple(t) for t in turns[1:]}

    bank_r, _ = _hybrid_bank()
    seeded = [_put_real_hybrid(bank_r, rt, t, float(i), age=40.0 - 10.0 * i) for i, t in enumerate(turns[:3], 1)]
    t2 = seeded[1].last_access_s
    assert bank_r.restore(rt, turns[0], mode="clone", session_id="agent") is not None
    with bank_r.maintenance_reads():
        assert bank_r.restore(rt, turns[1], mode="clone", session_id="agent") is not None
    assert seeded[1].last_access_s == t2 and _put_real_hybrid(bank_r, rt, turns[3], 4.0) is not None
    assert set(bank_r._entries) == {tuple(turns[0]), tuple(turns[2]), tuple(turns[3])}
    assert bank_r.restore(rt, turns[0], mode="clone", session_id="agent") is not None

    pin_toks = [10, 11, 12, 13, 14, 15]
    unpinned = [[200 + i, 210 + i, 220 + i, 230 + i] for i in range(1, 5)]
    for pin_kind in ("preamble", "boundary"):
        bank, _ = _hybrid_bank()
        if pin_kind == "preamble":
            e_pin = _put_real_hybrid(bank, rt, pin_toks, 10.0, mode="pin", age=100.0)
            assert e_pin is not None and e_pin.pinned_preamble
        else:
            e_pin = _put_real_hybrid(bank, rt, pin_toks, 10.0, mode="snapshot", age=100.0, pinned_boundaries=(4,))
            assert e_pin is not None and not e_pin.pinned_preamble and 4 in e_pin.pinned_boundary_positions
        assert all(
            (e := _put_real_hybrid(bank, rt, t, float(i), age=60.0 - 10.0 * i)) is not None and e.gdn_boundaries == []
            for i, t in enumerate(unpinned, 1)
        )
        assert set(bank._entries) == {tuple(pin_toks), tuple(unpinned[-2]), tuple(unpinned[-1])}


def test_recurrent_retention_disabled_cap_and_ssd_restore(monkeypatch, tmp_path):
    from mtplx.cache_bank import SessionBankColdTier

    turns = [list(range(1, 1 + 4 * i)) for i in range(1, 6)]
    monkeypatch.setenv("MTPLX_SESSION_BANK_PER_SESSION_MAX_ENTRIES", "0")
    bank_off, rt = _hybrid_bank()
    assert bank_off.per_session_max_entries == 0
    assert all(_put_real_hybrid(bank_off, rt, t, float(i)) is not None for i, t in enumerate(turns, 1))
    assert len(bank_off) == 5 and all(r["reason"] != "session_entry_retention" for r in bank_off.eviction_log)

    monkeypatch.delenv("MTPLX_SESSION_BANK_PER_SESSION_MAX_ENTRIES", raising=False)
    cold = SessionBankColdTier(base_dir=tmp_path / "ssd-ret", mode="on", min_prefix_tokens=4, block_size=4)
    try:
        bank, _ = _hybrid_bank(cold_tier=cold)
        assert all(_put_real_hybrid(bank, rt, t, float(i), age=60.0 - 10.0 * i) is not None for i, t in enumerate(turns[:4], 1))
        assert cold.flush(timeout_s=5.0) is True
        assert sorted(e.prefix_len for e in bank._entries.values()) == [8, 12, 16]
        ret_ev = [r for r in bank.eviction_log if r["reason"] == "session_entry_retention"]
        assert len(ret_ev) == 1 and ret_ev[0]["persistence_cancelled"] == 0
        hit = bank.restore(rt, turns[0], mode="clone", session_id="agent")
        assert hit is not None and hit.ssd_cache_hit and hit.entry.prefix_len == 4
        assert float(hit.cache[1][0][0, 0, 0].item()) == 1.0
        assert set(bank._entries) == {tuple(turns[0]), tuple(turns[2]), tuple(turns[3])}
    finally:
        cold.close()
