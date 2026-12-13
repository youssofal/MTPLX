from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import CacheSnapshot, snapshot_cache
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


class _OneCopyRealKVCache(KVCache):
    """Real KVCache opting into the one-copy live-lease store."""

    one_copy_store = True


def _real_hybrid_runtime():
    return SimpleNamespace(
        model_path=Path("models/hybrid-example"),
        mtp_enabled=False,
        make_cache=lambda: [KVCache(), ArraysCache(size=2)],
        make_mtp_cache=lambda: [KVCache()],
    )


def _make_real_hybrid_cache(
    length: int, *, marker: float, one_copy: bool = False
) -> list[object]:
    kv = _OneCopyRealKVCache() if one_copy else KVCache()
    keys = mx.full((1, 2, int(length), 4), float(marker), dtype=mx.float16)
    vals = mx.full((1, 2, int(length), 4), float(marker) + 0.5, dtype=mx.float16)
    kv.update_and_fetch(keys, vals)
    rec = ArraysCache(size=2)
    rec[0] = mx.full((1, 2, 4), float(marker), dtype=mx.float32)
    rec[1] = mx.full((1, 2, 4, 4), float(marker), dtype=mx.float32)
    mx.eval(kv.keys, kv.values, rec[0], rec[1])
    return [kv, rec]


def test_recurrent_without_boundaries_enforces_per_session_retention_via_put():
    """Durable recurrent snapshots without rewind points must still enforce
    per_session_max_entries while preserving earlier prompts within the cap."""
    runtime = _real_hybrid_runtime()
    bank = SessionBank(max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    assert bank.per_session_max_entries == 3

    other = bank.put(
        runtime=runtime,
        token_ids=list(range(500, 508)),
        cache=_make_real_hybrid_cache(8, marker=99.0),
        logits=mx.zeros((1, 4), dtype=mx.float32),
        hidden=None,
        keep_live_ref=False,
        session_id="other-agent",
        snapshot_epoch=8,
    )
    assert other is not None

    turns = [list(range(1, 1 + 4 * i)) for i in range(1, 7)]
    entries = []
    for idx, tokens in enumerate(turns, start=1):
        entry = bank.put(
            runtime=runtime,
            token_ids=tokens,
            cache=_make_real_hybrid_cache(len(tokens), marker=float(idx)),
            logits=mx.full((1, 4), float(idx), dtype=mx.float32),
            hidden=None,
            keep_live_ref=False,
            session_id="agent-b",
            snapshot_epoch=len(tokens),
        )
        assert entry is not None
        assert entry.has_recurrent is True
        assert entry.gdn_boundaries == []
        entries.append(entry)
        agent_entries = [
            e for e in bank._entries.values() if e.session_id == "agent-b"
        ]
        if idx <= 3:
            # Within cap: prefix replacement must NOT drop earlier prompts.
            assert len(agent_entries) == idx
            assert tuple(turns[0]) in bank._entries
        else:
            assert len(agent_entries) == 3

    # Exact prefix restore of the newest retained turns still works, while
    # evicted oldest turns were dropped by retention (not supersede).
    agent_lens = sorted(
        e.prefix_len for e in bank._entries.values() if e.session_id == "agent-b"
    )
    assert agent_lens == [16, 20, 24]
    assert [
        e for e in bank._entries.values() if e.session_id == "other-agent"
    ] == [other]
    retention_evictions = [
        rec for rec in bank.eviction_log if rec["reason"] == "session_entry_retention"
    ]
    assert len(retention_evictions) == 3
    assert all(
        rec["reason"] != "superseded_by_longer_prefix" for rec in bank.eviction_log
    )

    restored = bank.restore(runtime, turns[3], mode="clone", session_id="agent-b")
    assert restored is not None
    assert restored.entry.prefix_len == 16
    assert float(restored.cache[1][0][0, 0, 0].item()) == 4.0


def test_recurrent_without_boundaries_enforces_per_session_retention_via_put_snapshot():
    """put_snapshot() with has_recurrent=True and no gdn_boundaries enforces
    per_session_max_entries identically to put()."""
    runtime = _real_hybrid_runtime()
    bank = SessionBank(max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    turns = [list(range(1, 1 + 4 * i)) for i in range(1, 7)]

    for idx, tokens in enumerate(turns, start=1):
        snap = snapshot_cache(_make_real_hybrid_cache(len(tokens), marker=float(idx)))
        entry = bank.put_snapshot(
            runtime=runtime,
            token_ids=tokens,
            cache_snapshot=snap,
            logits=mx.full((1, 4), float(idx), dtype=mx.float32),
            session_id="snap-agent",
            snapshot_epoch=len(tokens),
            has_recurrent=True,
        )
        assert entry is not None
        assert entry.has_recurrent is True
        assert entry.gdn_boundaries == []
        agent_entries = [
            e for e in bank._entries.values() if e.session_id == "snap-agent"
        ]
        assert len(agent_entries) == min(idx, 3)

    assert sorted(e.prefix_len for e in bank._entries.values()) == [16, 20, 24]
    assert sum(
        1 for rec in bank.eviction_log if rec["reason"] == "session_entry_retention"
    ) == 3


def test_live_lease_coexists_with_capped_durable_recurrent_entries_without_extra_scans(
    monkeypatch,
):
    """V3 dual-commit turn shape: durable prompt snapshot + one-copy live lease.
    Durable snapshots cap at 3, the latest live lease coexists and replaces prior
    leases, and live-lease inserts skip supersede and retention scans."""
    runtime = _real_hybrid_runtime()
    bank = SessionBank(max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24)

    supersede_calls = 0
    retention_calls = 0
    orig_supersede = bank._supersede_contained_prefixes
    orig_retention = bank._enforce_session_entry_retention

    def _spy_supersede(tokens):
        nonlocal supersede_calls
        supersede_calls += 1
        return orig_supersede(tokens)

    def _spy_retention(session_id, *, protected_tokens):
        nonlocal retention_calls
        retention_calls += 1
        return orig_retention(session_id, protected_tokens=protected_tokens)

    monkeypatch.setattr(bank, "_supersede_contained_prefixes", _spy_supersede)
    monkeypatch.setattr(bank, "_enforce_session_entry_retention", _spy_retention)

    for turn in range(1, 7):
        prompt_tokens = list(range(1, 1 + 4 * turn))
        final_tokens = prompt_tokens + [900 + turn, 950 + turn]

        durable = bank.put(
            runtime=runtime,
            token_ids=prompt_tokens,
            cache=_make_real_hybrid_cache(len(prompt_tokens), marker=float(turn)),
            logits=mx.full((1, 4), float(turn), dtype=mx.float32),
            hidden=None,
            keep_live_ref=False,
            session_id="v3-agent",
            snapshot_epoch=len(prompt_tokens),
        )
        assert durable is not None and durable.live_ref_only is False
        durable_entries = [e for e in bank._entries.values() if not e.live_ref_only]
        lease_entries = [e for e in bank._entries.values() if e.live_ref_only]
        assert len(durable_entries) == min(turn, 3)
        assert len(lease_entries) == 0

        before_sup = supersede_calls
        before_ret = retention_calls
        lease = bank.put(
            runtime=runtime,
            token_ids=final_tokens,
            cache=_make_real_hybrid_cache(
                len(final_tokens), marker=float(turn) + 0.1, one_copy=True
            ),
            logits=mx.full((1, 4), float(turn), dtype=mx.float32),
            hidden=None,
            keep_live_ref=True,
            session_id="v3-agent",
            snapshot_epoch=len(final_tokens),
        )
        assert lease is not None and lease.live_ref_only is True
        assert supersede_calls == before_sup
        assert retention_calls == before_ret

        durable_entries = [e for e in bank._entries.values() if not e.live_ref_only]
        lease_entries = [e for e in bank._entries.values() if e.live_ref_only]
        assert len(durable_entries) == min(turn, 3)
        assert lease_entries == [lease]

    # A second live lease replaces the first without touching the 3 durable
    # prompts or running extra supersede/retention scans.
    before_sup = supersede_calls
    before_ret = retention_calls
    alt_tokens = list(range(1, 21)) + [777, 778]
    alt_lease = bank.put(
        runtime=runtime,
        token_ids=alt_tokens,
        cache=_make_real_hybrid_cache(len(alt_tokens), marker=7.0, one_copy=True),
        logits=mx.full((1, 4), 7.0, dtype=mx.float32),
        hidden=None,
        keep_live_ref=True,
        session_id="v3-agent",
        snapshot_epoch=len(alt_tokens),
    )
    assert alt_lease is not None and alt_lease.live_ref_only is True
    assert supersede_calls == before_sup
    assert retention_calls == before_ret
    assert sorted(
        e.prefix_len for e in bank._entries.values() if not e.live_ref_only
    ) == [16, 20, 24]
    assert [e for e in bank._entries.values() if e.live_ref_only] == [alt_lease]

    # An oversized live-ref fallback lease also skips supersede/retention scans
    # and replaces the prior lease (while byte-budget eviction handles its size).
    before_sup = supersede_calls
    before_ret = retention_calls
    ov_tokens = list(range(1, 21)) + [888, 889]
    ov_lease = bank.put(
        runtime=runtime,
        token_ids=ov_tokens,
        cache=_make_real_hybrid_cache(len(ov_tokens), marker=8.0),
        logits=mx.full((1, 4), 8.0, dtype=mx.float32),
        hidden=None,
        keep_live_ref=True,
        session_id="v3-agent",
        snapshot_epoch=len(ov_tokens),
        nbytes_override=bank.per_session_max_bytes + 1,
    )
    assert ov_lease is not None and ov_lease.live_ref_only is True
    assert supersede_calls == before_sup
    assert retention_calls == before_ret
    assert [e for e in bank._entries.values() if e.live_ref_only] == [ov_lease]
    assert list(bank._entries.values()) == [ov_lease]


def test_recurrent_retention_preserves_protected_new_entry_valid_retries_and_pin_priority():
    """Retention for recurrent entries without boundaries keeps the newly
    inserted entry protected, honors client-read retry recency over maintenance
    reads, and spares pinned preambles ahead of older unpinned entries."""
    runtime = _real_hybrid_runtime()

    # 1) Protected new entry survives even when existing entries look newer.
    bank_prot = SessionBank(
        max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24
    )
    future = time.time() + 10_000.0
    existing = []
    for idx in range(1, 4):
        toks = list(range(1, 1 + 4 * idx))
        entry = bank_prot.put(
            runtime=runtime,
            token_ids=toks,
            cache=_make_real_hybrid_cache(len(toks), marker=float(idx)),
            logits=mx.zeros((1, 4), dtype=mx.float32),
            hidden=None,
            session_id="prot",
            snapshot_epoch=len(toks),
        )
        assert entry is not None
        entry.last_access_s = future + idx * 10.0
        entry.created_at_s = future + idx * 10.0
        existing.append(entry)
    newest_toks = list(range(1, 17))
    newest = bank_prot.put(
        runtime=runtime,
        token_ids=newest_toks,
        cache=_make_real_hybrid_cache(len(newest_toks), marker=4.0),
        logits=mx.zeros((1, 4), dtype=mx.float32),
        hidden=None,
        session_id="prot",
        snapshot_epoch=len(newest_toks),
    )
    assert newest is not None
    assert tuple(newest_toks) in bank_prot._entries
    assert existing[0].token_ids not in bank_prot._entries
    assert len(bank_prot) == 3

    # 2) Client retry refreshes recency; maintenance read does not.
    bank_retry = SessionBank(
        max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24
    )
    p1 = list(range(1, 5))
    p2 = list(range(1, 9))
    p3 = list(range(1, 13))
    p4 = list(range(1, 17))
    e1 = bank_retry.put(
        runtime=runtime, token_ids=p1, cache=_make_real_hybrid_cache(4, marker=1.0),
        logits=mx.zeros((1, 4), dtype=mx.float32), hidden=None,
        session_id="retry", snapshot_epoch=4,
    )
    e2 = bank_retry.put(
        runtime=runtime, token_ids=p2, cache=_make_real_hybrid_cache(8, marker=2.0),
        logits=mx.zeros((1, 4), dtype=mx.float32), hidden=None,
        session_id="retry", snapshot_epoch=8,
    )
    e3 = bank_retry.put(
        runtime=runtime, token_ids=p3, cache=_make_real_hybrid_cache(12, marker=3.0),
        logits=mx.zeros((1, 4), dtype=mx.float32), hidden=None,
        session_id="retry", snapshot_epoch=12,
    )
    assert e1 is not None and e2 is not None and e3 is not None
    now = time.time()
    e1.last_access_s = now - 30.0
    e2.last_access_s = now - 20.0
    e3.last_access_s = now - 10.0
    # Client retry hits p1 -> refreshes p1.last_access_s past e2/e3.
    retry_hit = bank_retry.restore(runtime, p1, mode="clone", session_id="retry")
    assert retry_hit is not None
    # Maintenance read on p2 must NOT refresh p2.last_access_s.
    with bank_retry.maintenance_reads():
        maint_hit = bank_retry.restore(runtime, p2, mode="clone", session_id="retry")
        assert maint_hit is not None
    assert e2.last_access_s == now - 20.0

    bank_retry.put(
        runtime=runtime, token_ids=p4, cache=_make_real_hybrid_cache(16, marker=4.0),
        logits=mx.zeros((1, 4), dtype=mx.float32), hidden=None,
        session_id="retry", snapshot_epoch=16,
    )
    assert set(bank_retry._entries) == {tuple(p1), tuple(p3), tuple(p4)}
    assert bank_retry.restore(runtime, p1, mode="clone", session_id="retry") is not None

    # 3) Pin priority: oldest pinned preamble survives ahead of newer unpinned turns.
    bank_pin = SessionBank(
        max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24
    )
    sys_toks = [10, 11, 12, 13]
    e_pin = bank_pin.pin_system_tools_boundary(
        runtime=runtime,
        token_ids=sys_toks,
        cache=_make_real_hybrid_cache(len(sys_toks), marker=10.0),
        logits=mx.zeros((1, 4), dtype=mx.float32),
        hidden=None,
        session_id="pinned",
    )
    assert e_pin is not None and e_pin.pinned_preamble is True
    pin_base = time.time() - 100.0
    e_pin.last_access_s = pin_base
    e_pin.created_at_s = pin_base

    unpinned_keys = []
    for idx in range(1, 5):
        toks = [200 + idx, 210 + idx, 220 + idx, 230 + idx]
        e = bank_pin.put(
            runtime=runtime,
            token_ids=toks,
            cache=_make_real_hybrid_cache(len(toks), marker=float(idx)),
            logits=mx.zeros((1, 4), dtype=mx.float32),
            hidden=None,
            session_id="pinned",
            snapshot_epoch=len(toks),
        )
        assert e is not None and e.gdn_boundaries == []
        e.last_access_s = pin_base + 10.0 * idx
        e.created_at_s = pin_base + 10.0 * idx
        unpinned_keys.append(tuple(toks))

    assert len(bank_pin) == 3
    assert tuple(sys_toks) in bank_pin._entries
    assert unpinned_keys[-1] in bank_pin._entries
    assert unpinned_keys[-2] in bank_pin._entries
    assert unpinned_keys[0] not in bank_pin._entries
    assert unpinned_keys[1] not in bank_pin._entries

    # 4) Sole holder of a pinned system+tools boundary (non-preamble) also wins
    #    over older unpinned recurrent entries without boundaries.
    bank_sole = SessionBank(
        max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24
    )
    sole_toks = [30, 31, 32, 33, 34, 35]
    e_sole = bank_sole.put_snapshot(
        runtime=runtime,
        token_ids=sole_toks,
        cache_snapshot=snapshot_cache(_make_real_hybrid_cache(len(sole_toks), marker=30.0)),
        logits=mx.zeros((1, 4), dtype=mx.float32),
        session_id="sole",
        snapshot_epoch=len(sole_toks),
        has_recurrent=True,
        pinned_boundaries=(4,),
    )
    assert e_sole is not None and e_sole.pinned_preamble is False
    assert 4 in e_sole.pinned_boundary_positions
    sole_base = time.time() - 100.0
    e_sole.last_access_s = sole_base
    e_sole.created_at_s = sole_base

    sole_unpinned = []
    for idx in range(1, 5):
        toks = [400 + idx, 410 + idx, 420 + idx, 430 + idx]
        e = bank_sole.put(
            runtime=runtime,
            token_ids=toks,
            cache=_make_real_hybrid_cache(len(toks), marker=float(idx)),
            logits=mx.zeros((1, 4), dtype=mx.float32),
            hidden=None,
            session_id="sole",
            snapshot_epoch=len(toks),
        )
        assert e is not None and e.gdn_boundaries == []
        e.last_access_s = sole_base + 10.0 * idx
        e.created_at_s = sole_base + 10.0 * idx
        sole_unpinned.append(tuple(toks))

    assert len(bank_sole) == 3
    assert tuple(sole_toks) in bank_sole._entries
    assert sole_unpinned[-1] in bank_sole._entries
    assert sole_unpinned[-2] in bank_sole._entries
    assert sole_unpinned[0] not in bank_sole._entries
    assert sole_unpinned[1] not in bank_sole._entries


def test_recurrent_retention_respects_disabled_cap_and_preserves_ssd_cold_tier(
    monkeypatch, tmp_path
):
    """Disabled cap (0) keeps all entries; with cap enabled, RAM-evicted entries
    stay durable on the SSD cold tier and SSD restores also respect the RAM cap."""
    runtime = _real_hybrid_runtime()

    # 1) Disabled cap (0): byte/global budgets govern alone.
    monkeypatch.setenv("MTPLX_SESSION_BANK_PER_SESSION_MAX_ENTRIES", "0")
    bank_off = SessionBank(
        max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24
    )
    assert bank_off.per_session_max_entries == 0
    for idx in range(1, 6):
        toks = list(range(1, 1 + 4 * idx))
        assert (
            bank_off.put(
                runtime=runtime,
                token_ids=toks,
                cache=_make_real_hybrid_cache(len(toks), marker=float(idx)),
                logits=mx.zeros((1, 4), dtype=mx.float32),
                hidden=None,
                session_id="uncapped",
                snapshot_epoch=len(toks),
            )
            is not None
        )
    assert len(bank_off) == 5
    assert all(
        rec["reason"] != "session_entry_retention" for rec in bank_off.eviction_log
    )

    # 2) Enabled cap + real SSD cold tier: evicted entry stays restorable from
    #    SSD, and hydrating it back into RAM keeps the session within cap.
    monkeypatch.delenv("MTPLX_SESSION_BANK_PER_SESSION_MAX_ENTRIES", raising=False)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "ssd-retention",
        mode="on",
        min_prefix_tokens=4,
        block_size=4,
    )
    try:
        bank_ssd = SessionBank(
            max_entries=16,
            max_bytes=1 << 24,
            per_session_max_bytes=1 << 24,
            cold_tier=cold,
        )
        turns = [list(range(1, 1 + 4 * i)) for i in range(1, 5)]
        ssd_base = time.time() - 60.0
        for idx, toks in enumerate(turns, start=1):
            entry = bank_ssd.put(
                runtime=runtime,
                token_ids=toks,
                cache=_make_real_hybrid_cache(len(toks), marker=float(idx)),
                logits=mx.full((1, 4), float(idx), dtype=mx.float32),
                hidden=None,
                session_id="ssd-agent",
                snapshot_epoch=len(toks),
            )
            assert entry is not None
            entry.last_access_s = ssd_base + idx
            entry.created_at_s = ssd_base + idx
        assert cold.flush(timeout_s=5.0) is True
        assert sorted(e.prefix_len for e in bank_ssd._entries.values()) == [8, 12, 16]
        ret_ev = [
            rec
            for rec in bank_ssd.eviction_log
            if rec["reason"] == "session_entry_retention"
        ]
        assert len(ret_ev) == 1
        assert ret_ev[0]["persistence_cancelled"] == 0

        # Exact retry of the retention-evicted turn 1 hits SSD cleanly and
        # re-hydrating into RAM still honors per_session_max_entries == 3.
        ssd_hit = bank_ssd.restore(
            runtime, turns[0], mode="clone", session_id="ssd-agent"
        )
        assert ssd_hit is not None
        assert ssd_hit.ssd_cache_hit is True
        assert ssd_hit.entry.prefix_len == 4
        assert float(ssd_hit.cache[1][0][0, 0, 0].item()) == 1.0
        assert tuple(turns[0]) in bank_ssd._entries
        assert len(bank_ssd) == 3
        assert tuple(turns[1]) not in bank_ssd._entries

        # Deferred SSD queue: retention does not cancel queued persistence and
        # releases the evicted entry's payload once the newer turn coalesced it.
        queued_jobs = []
        bank_async = SessionBank(
            max_entries=16,
            max_bytes=1 << 24,
            per_session_max_bytes=1 << 24,
            cold_tier=cold,
        )
        bank_async.cold_enqueue_dispatch = queued_jobs.append
        first_async = None
        async_base = time.time() - 60.0
        for idx, toks in enumerate(turns, start=1):
            entry = bank_async.put(
                runtime=runtime,
                token_ids=toks,
                cache=_make_real_hybrid_cache(len(toks), marker=float(idx)),
                logits=mx.full((1, 4), float(idx), dtype=mx.float32),
                hidden=None,
                session_id="async-agent",
                snapshot_epoch=len(toks),
            )
            assert entry is not None
            entry.last_access_s = async_base + idx
            entry.created_at_s = async_base + idx
            if idx == 1:
                first_async = entry
        assert len(bank_async) == 3
        assert first_async is not None
        assert first_async.token_ids not in bank_async._entries
        assert first_async.cache_snapshot.states == ()
        assert bank_async.eviction_log[-1]["reason"] == "session_entry_retention"
        assert bank_async.eviction_log[-1]["persistence_cancelled"] == 0
    finally:
        cold.close()
