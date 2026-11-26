"""Resident-duplicate shadowing of cold prefix lookups.

The 2026-08-06 causal probe pair measured 0.66-1.17s of unattributed
prompt-state wall per warm turn: near_prefix_candidates() called the cold
tier's lookup_prefix_boundary() unconditionally, which fully hydrated
(_restore_row) a candidate that then LOST the combined sort to its own
RAM-resident twin. The fix shadows ONLY a serve-equivalent resident
duplicate of the cold metadata candidate — same token hash and stored
length, identity-compatible with the request, snapshot-capable, boundary-
covered, and matching the row's committed-MTP coverage. Raw RAM matches
are never a floor: generation may later reject them, and an ineligible
RAM match must never suppress a valid cold candidate or cold-only
recovery.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from mtplx.cache_state import CacheSnapshot
from mtplx.session_bank import SessionBank
from mtplx.cache_bank import SessionBankColdTier


def _runtime() -> SimpleNamespace:
    return SimpleNamespace(model_path=Path("models/example"), mtp_enabled=True)


# 41-token stored prefix; the prompt shares its first 40 tokens then
# diverges -> matched=40, gap=1: the tiny-gap near-prefix case the live
# receipts showed (matched == prefix_len routes to the EXACT path instead
# and the near-prefix loop rejects it, so a gap-0 fixture would test
# nothing).
PREFIX = list(range(1, 42))
PROMPT = tuple(PREFIX[:40] + [99, 98])
MODEL = str(Path("models/example"))


def _tier(tmp_path) -> SessionBankColdTier:
    return SessionBankColdTier(
        base_dir=tmp_path / "session-bank",
        mode="on",
        min_prefix_tokens=2,
    )


def _bank(cold) -> SessionBank:
    return SessionBank(
        max_entries=8, max_bytes=4096, per_session_max_bytes=4096, cold_tier=cold
    )


def _put(bank: SessionBank, token_ids, *, template_hash=None, mtp_snapshot=None):
    return bank.put_snapshot(
        runtime=_runtime(),
        token_ids=token_ids,
        cache_snapshot=CacheSnapshot(states=(), meta_states=()),
        logits=None,
        hidden=None,
        template_hash=template_hash,
        mtp_history_snapshot=mtp_snapshot,
        snapshot_epoch=len(token_ids),
        nbytes_override=128,
    )


def _spy_restore_row(cold: SessionBankColdTier, monkeypatch) -> list:
    calls: list = []
    original = cold._restore_row

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(cold, "_restore_row", spy)
    return calls


def _candidates(bank: SessionBank, **overrides):
    kwargs = dict(
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path=MODEL,
        mtp_enabled=True,
    )
    kwargs.update(overrides)
    return bank.near_prefix_candidates(PROMPT, **kwargs)


def test_resident_duplicate_shadows_cold_without_hydration(tmp_path, monkeypatch):
    """The measured causal case: the same put resident in RAM and on SSD."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(bank, PREFIX)
        assert cold.flush(timeout_s=5.0) is True
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert matches and matches[0][1] == 40
        assert str(getattr(matches[0][0], "cache_source", "ram") or "ram") == "ram"
        assert calls == [], "resident-duplicate lookup must not hydrate from SSD"
        assert cold.stats().get("prefix_lookups_shadowed_by_ram") == 1
    finally:
        cold.close()


def test_identity_incompatible_higher_ram_match_does_not_shadow_valid_cold(
    tmp_path, monkeypatch
):
    """Regression guard: a raw-higher but request-incompatible RAM entry
    must never floor out the valid SSD candidate."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(bank, PREFIX, template_hash="template-a")
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        # Higher raw match (48 tokens of the prompt region... longer stored
        # prefix), but stored under a DIFFERENT template identity.
        longer = list(range(1, 41)) + [99, 98, 97, 96, 95, 94, 93, 92]
        _put(bank, longer, template_hash="template-other")
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank, template_hash="template-a")
        # The valid SSD candidate must still hydrate and be present.
        assert calls == [1], "valid cold candidate must hydrate despite raw RAM match"
        ssd = [m for m in matches if getattr(m[0], "cache_source", None) == "ssd"]
        assert ssd and ssd[0][1] == 40
        assert not cold.stats().get("prefix_lookups_shadowed_by_ram")
    finally:
        cold.close()


def test_coverage_missing_ram_twin_does_not_shadow_mtp_bearing_cold_row(
    tmp_path, monkeypatch
):
    """Same tokens resident in RAM but WITHOUT committed-MTP history must not
    shadow a cold row that carries it."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(
            bank,
            PREFIX,
            mtp_snapshot=CacheSnapshot(states=(), meta_states=()),
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        # Re-put the SAME tokens RAM-only (tier detached) without MTP history.
        bank.cold_tier = None
        _put(bank, PREFIX)
        bank.cold_tier = cold
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == [1], "mtp-bearing cold row must hydrate past an uncovered twin"
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_epoch_desynced_ram_twin_does_not_shadow_valid_cold(tmp_path, monkeypatch):
    """Regression guard: restore() rejects entries whose MTP snapshot epoch
    desynced from the trunk epoch; such a twin must not shadow the valid
    SSD copy. (put_snapshot forbids creating desync, so mutate the resident
    entry the way a production defect would present.)"""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(bank, PREFIX, mtp_snapshot=CacheSnapshot(states=(), meta_states=()))
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.mtp_snapshot_epoch = int(entry.snapshot_epoch) + 1
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == [1], "desynced twin must not suppress the valid cold row"
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
        assert not cold.stats().get("prefix_lookups_shadowed_by_ram")
    finally:
        cold.close()


def test_recurrent_boundary_below_min_restore_does_not_shadow_valid_cold(
    tmp_path, monkeypatch
):
    """Regression guard: generation rejects a recurrent candidate whose
    achievable boundary is <= min_restore_tokens; such a RAM match must not
    shadow a valid cold candidate."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(bank, PREFIX)  # valid 40-token SSD row
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        # RAM-only recurrent entry: 50 stored tokens sharing 40 with the
        # prompt (gap 10 > tiny limit 8 -> boundary path), only boundary at 8.
        bank.cold_tier = None
        _put(bank, list(range(1, 51)))
        bank.cold_tier = cold
        entry = next(iter(bank._entries.values()))
        entry.has_recurrent = True
        entry.gdn_boundaries = [(8, CacheSnapshot(states=(), meta_states=()), None)]
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank, min_restore_tokens=10)
        assert calls == [1], (
            "achievable-boundary-below-floor RAM match must not suppress cold"
        )
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
        assert not cold.stats().get("prefix_lookups_shadowed_by_ram")
    finally:
        cold.close()


def test_cold_only_recovery_still_hydrates(tmp_path, monkeypatch):
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(bank, PREFIX)
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert matches and matches[0][1] == 40
        assert getattr(matches[0][0], "cache_source", None) == "ssd"
        assert calls == [1]
    finally:
        cold.close()


def test_duck_tier_without_capability_marker_gets_pre_shadow_call(tmp_path):
    seen: list = []

    def legacy_lookup(
        tokens,
        *,
        model_path,
        mtp_enabled,
        hidden_variant=None,
        template_hash=None,
        mtp_history_policy=None,
        draft_head_identity=None,
        policy_fingerprint=None,
        max_token_gap=8,
        min_matched_tokens=64,
        block_size=256,
        block_min_matched_tokens=512,
        allow_block_prefix=True,
    ):
        seen.append(tokens)
        return None

    bank = SessionBank(
        max_entries=8,
        max_bytes=4096,
        per_session_max_bytes=4096,
        cold_tier=SimpleNamespace(lookup_prefix_boundary=legacy_lookup),
    )
    _put(bank, PREFIX)
    matches = _candidates(bank)
    # No capability marker -> the shadow kwarg is never passed (no TypeError,
    # no retry) and RAM still serves.
    assert len(seen) == 1
    assert matches and matches[0][1] == 40


def test_cold_row_at_or_below_the_exact_prefix_floor_is_not_hydrated(
    tmp_path, monkeypatch
):
    """2026-09-03: every warm agent turn hydrated its own SSD twin.

    The caller passes min_restore_tokens = the exact-prefix RAM entry's
    length and rejects every near/block candidate with matched <= that, so
    a cold row matching no more than the floor can never be served through
    this lane. It was still hydrated (0.59-0.66 s of unattributed wall per
    warm turn on the candidate daemon) because the `_cand <= floor` guard
    kept the exact entry out of the RAM bar, which then read 0.
    """
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(bank, PREFIX)  # exact prefix of the prompt below, resident AND on SSD
        assert cold.flush(timeout_s=5.0) is True
        calls = _spy_restore_row(cold, monkeypatch)
        prompt = tuple(PREFIX + [99, 98])  # PREFIX is an exact prefix: the warm-turn shape
        matches = bank.near_prefix_candidates(
            prompt,
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
            min_restore_tokens=len(PREFIX),
        )
        assert calls == [], "a cold row the caller cannot serve must not hydrate"
        assert cold.stats().get("prefix_lookups_not_better_than_ram") == 1
        assert not any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_a_cold_row_strictly_past_the_floor_still_hydrates(tmp_path, monkeypatch):
    """Cold-only recovery past the exact entry is untouched by the floor."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        longer = PREFIX + [99, 98, 97, 96, 95, 94, 93, 92, 91, 90]
        _put(bank, longer)
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()
        bank.cold_tier = None
        _put(bank, PREFIX[:20])  # the exact-prefix RAM entry the caller holds
        bank.cold_tier = cold
        calls = _spy_restore_row(cold, monkeypatch)
        prompt = tuple(PREFIX + [99, 98, 97, 96, 95, 94, 93, 92, 1, 2])
        matches = bank.near_prefix_candidates(
            prompt,
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
            min_restore_tokens=20,
        )
        assert calls == [1], "a strictly-better cold row must still hydrate"
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


class _DummyTrimmableCache:
    def __init__(self, offset: int) -> None:
        self.offset = int(offset)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(int(n), self.offset)
        self.offset -= n
        return n


class _DummyRecurrentCache:
    def __init__(self, state: object = "rec") -> None:
        self.state = state
        self.meta_state = None

    def is_trimmable(self) -> bool:
        return False

    def replace_state(self, value: object) -> None:
        self.state = value


def _hybrid_cache(offset: int) -> list[object]:
    return [_DummyTrimmableCache(offset), _DummyRecurrentCache()]


def _boundary_snap(rec_state: object = "rec") -> CacheSnapshot:
    return CacheSnapshot(states=(None, rec_state), meta_states=(None, None))


def test_live_recurrent_lease_shadows_cold_on_exact_length_repeat(
    tmp_path, monkeypatch
):
    """A healthy one-copy recurrent lease with boundary_logits at the exact
    repeat length serves the repeat in RAM and must not hydrate its SSD twin."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored = list(range(1, 51))
        _put(bank, stored)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = _hybrid_cache(len(stored))
        entry.lease_kv_offset = len(stored)
        entry.gdn_boundaries = [
            (40, _boundary_snap(), None)
        ]
        entry.boundary_logits = (40, "logits")
        calls = _spy_restore_row(cold, monkeypatch)
        matches = bank.near_prefix_candidates(
            tuple(range(1, 41)),
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert calls == [], "live recurrent lease must shadow its SSD twin"
        assert matches and matches[0][1] == 40
        assert str(getattr(matches[0][0], "cache_source", "ram") or "ram") == "ram"
        assert cold.stats().get("prefix_lookups_shadowed_by_ram") == 1
    finally:
        cold.close()


def test_live_recurrent_lease_shadows_cold_on_followup_with_nonempty_suffix(
    tmp_path, monkeypatch
):
    """A follow-up prompt leaves a non-empty suffix after the recurrent boundary
    and needs no boundary_logits, so the live lease shadows its SSD twin."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored = list(range(1, 51))
        _put(bank, stored)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = _hybrid_cache(len(stored))
        entry.lease_kv_offset = len(stored)
        entry.gdn_boundaries = [
            (40, _boundary_snap(), None)
        ]
        entry.boundary_logits = None
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == []
        assert matches and matches[0][1] == 40
        assert str(getattr(matches[0][0], "cache_source", "ram") or "ram") == "ram"
        assert cold.stats().get("prefix_lookups_shadowed_by_ram") == 1
    finally:
        cold.close()


def test_live_recurrent_lease_missing_boundary_logits_on_exact_repeat_does_not_shadow_cold(
    tmp_path, monkeypatch
):
    """A live recurrent lease without boundary_logits at an exact-length repeat
    is declined by generation and must not suppress cold rows — while a sibling
    resident lease that DOES carry boundary_logits still blocks shorter SSD rows."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_50 = list(range(1, 51))
        _put(bank, stored_50)
        assert cold.flush(timeout_s=5.0) is True
        entry_50 = next(iter(bank._entries.values()))
        entry_50.live_ref_only = True
        entry_50.has_recurrent = True
        entry_50.cache_ref = _hybrid_cache(len(stored_50))
        entry_50.lease_kv_offset = len(stored_50)
        entry_50.gdn_boundaries = [
            (40, _boundary_snap(), None)
        ]
        entry_50.boundary_logits = None
        calls = _spy_restore_row(cold, monkeypatch)
        matches = bank.near_prefix_candidates(
            tuple(range(1, 41)),
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert calls == [1], "lease missing boundary_logits must not shadow SSD"
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)

        # Now add a second live recurrent lease (RAM-only) that covers 41 tokens
        # WITH boundary_logits at 41: it outranks the 40-token block-aligned SSD
        # row, so SSD must stay unhydrated even while entry_50 lacks logits at 41.
        bank.cold_tier = None
        stored_45 = list(range(1, 46))
        entry_45 = _put(bank, stored_45)
        assert entry_45 is not None
        entry_45.live_ref_only = True
        entry_45.has_recurrent = True
        entry_45.cache_ref = _hybrid_cache(len(stored_45))
        entry_45.lease_kv_offset = len(stored_45)
        entry_45.gdn_boundaries = [
            (41, _boundary_snap(), None)
        ]
        entry_45.boundary_logits = (41, "logits")
        entry_50.gdn_boundaries = [
            (41, _boundary_snap(), None)
        ]
        bank.cold_tier = cold
        calls.clear()
        matches_with_sibling = bank.near_prefix_candidates(
            tuple(range(1, 42)),
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert calls == [], "valid sibling lease matching 41 > SSD block 40 suppresses SSD"
        # entry_50 lacks boundary_logits at 41 so it must be dropped BEFORE
        # candidate selection (never consuming its live lease); only entry_45 survives.
        assert [m[0] for m in matches_with_sibling] == [entry_45]
        assert not any(
            getattr(m[0], "cache_source", None) == "ssd"
            for m in matches_with_sibling
        )
        assert cold.stats().get("prefix_lookups_not_better_than_ram") == 1
    finally:
        cold.close()


def test_consumed_live_lease_does_not_shadow_cold(tmp_path, monkeypatch):
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored = list(range(1, 51))
        _put(bank, stored)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = None
        entry.gdn_boundaries = [
            (40, CacheSnapshot(states=(), meta_states=()), None)
        ]
        entry.boundary_logits = (40, "logits")
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == [1]
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_advanced_live_lease_without_rewind_anchor_does_not_shadow_cold(
    tmp_path, monkeypatch
):
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored = list(range(1, 51))
        _put(bank, stored)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = [_DummyTrimmableCache(len(stored) + 5)]
        entry.lease_kv_offset = len(stored)
        # Anchor only at 40, missing at entry.prefix_len (50) -> unrewindable.
        entry.gdn_boundaries = [
            (40, CacheSnapshot(states=(), meta_states=()), None)
        ]
        entry.boundary_logits = (40, "logits")
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == [1]
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_non_recurrent_live_lease_stays_fail_open_to_cold(tmp_path, monkeypatch):
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        _put(bank, PREFIX)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = False
        entry.cache_ref = [_DummyTrimmableCache(len(PREFIX))]
        entry.lease_kv_offset = len(PREFIX)
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == [1]
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_unservable_live_lease_payloads_do_not_shadow_cold(tmp_path, monkeypatch):
    """B3 guards: missing boundary_snapshot, missing boundary_hidden under
    committed_required, empty boundary_logits payload, or empty cache_ref=[]
    must never shadow a valid SSD candidate."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_50 = list(range(1, 51))
        entry = bank.put_snapshot(
            runtime=_runtime(),
            token_ids=stored_50,
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=None,
            hidden=None,
            mtp_history_snapshot=CacheSnapshot(states=(), meta_states=()),
            mtp_history_policy="committed",
            snapshot_epoch=len(stored_50),
            nbytes_override=128,
        )
        assert entry is not None
        assert cold.flush(timeout_s=5.0) is True
        entry.live_ref_only = True
        entry.has_recurrent = True
        calls = _spy_restore_row(cold, monkeypatch)

        # 1) boundary_snapshot is None
        entry.cache_ref = [_DummyTrimmableCache(len(stored_50))]
        entry.lease_kv_offset = len(stored_50)
        entry.gdn_boundaries = [(40, None, "hidden")]
        entry.boundary_logits = (40, "logits")
        matches = _candidates(bank, mtp_history_policy="committed")
        assert calls == [1] and any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)

        # 2) boundary_hidden is None when committed_required=True
        calls.clear()
        entry.gdn_boundaries = [(40, CacheSnapshot(states=(), meta_states=()), None)]
        matches = _candidates(bank, mtp_history_policy="committed")
        assert calls == [1] and any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)

        # 3) exact-repeat boundary_logits has None payload
        calls.clear()
        entry.gdn_boundaries = [(40, CacheSnapshot(states=(), meta_states=()), "hidden")]
        entry.boundary_logits = (40, None)
        matches = bank.near_prefix_candidates(
            tuple(range(1, 41)),
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
            mtp_history_policy="committed",
        )
        assert calls == [1] and any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)

        # 4) empty cache_ref=[]
        calls.clear()
        entry.cache_ref = []
        entry.boundary_logits = (40, "logits")
        matches = _candidates(bank, mtp_history_policy="committed")
        assert calls == [1] and any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_sparse_recurrent_live_lease_does_not_shadow_higher_ssd_and_ssd_wins_sort(
    tmp_path, monkeypatch
):
    """A RAM live lease matching 85 raw tokens whose highest recurrent
    checkpoint is only at 20 must NOT shadow an 80-token SSD candidate, and
    the 80-token SSD candidate must outrank the 20-achievable RAM lease."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_90 = list(range(1, 91))
        _put(bank, stored_90)
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        # Put a distinct-hash RAM lease (92 tokens) sharing the first 85 tokens
        # of the prompt, but only able to restore at recurrent boundary 20.
        bank.cold_tier = None
        ram_entry = _put(bank, list(range(1, 91)) + [501, 502])
        assert ram_entry is not None
        ram_entry.live_ref_only = True
        ram_entry.has_recurrent = True
        ram_entry.cache_ref = [_DummyTrimmableCache(92)]
        ram_entry.lease_kv_offset = 92
        ram_entry.gdn_boundaries = [
            (20, CacheSnapshot(states=(), meta_states=()), "hidden"),
        ]
        ram_entry.boundary_logits = (20, "logits")
        bank.cold_tier = cold

        calls = _spy_restore_row(cold, monkeypatch)
        prompt = tuple(list(range(1, 86)) + [999, 998])
        matches = bank.near_prefix_candidates(
            prompt,
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert calls == [1], "sparse 20-achievable RAM lease must not shadow 80-token SSD hit"
        assert matches
        assert getattr(matches[0][0], "cache_source", None) == "ssd"
        assert matches[0][1] >= 80
    finally:
        cold.close()


def test_runtime_validator_rejecting_malformed_snapshot_unshadows_cold(
    tmp_path, monkeypatch
):
    """When runtime.can_restore_session_boundary rejects a RAM snapshot, the
    entry must not shadow SSD."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_50 = list(range(1, 51))
        _put(bank, stored_50)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = _hybrid_cache(50)
        entry.lease_kv_offset = 50
        entry.gdn_boundaries = [
            (40, _boundary_snap(), "hidden"),
        ]
        entry.boundary_logits = (40, "logits")

        validator_calls: list[object] = []

        def reject_boundary(_entry, snap):
            validator_calls.append(snap)
            return False

        validator_runtime = SimpleNamespace(
            model_path=Path("models/example"),
            mtp_enabled=True,
            can_restore_session_boundary=reject_boundary,
            _session_snapshot_matches_prefix=lambda _snap, _n: True,
        )
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank, runtime=validator_runtime)
        assert len(validator_calls) == 1, "validator_runtime must actually be consulted"
        assert calls == [1], "runtime-rejected boundary snapshot must not shadow SSD"
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_live_ref_only_missing_mtp_cache_unshadows_even_when_not_committed(
    tmp_path, monkeypatch
):
    """A live_ref_only entry with mtp_snapshot_epoch set but no MTP cache or
    snapshot fails restore_entry_prefix_cache regardless of committed_required,
    so it must not shadow SSD even when mtp_history_policy is None (non-committed)."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_50 = list(range(1, 51))
        _put(bank, stored_50)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = [_DummyTrimmableCache(50)]
        entry.lease_kv_offset = 50
        entry.gdn_boundaries = [
            (40, CacheSnapshot(states=(), meta_states=()), None),
        ]
        entry.boundary_logits = (40, "logits")
        entry.mtp_snapshot_epoch = 50
        entry.mtp_history_snapshot = None
        entry.mtp_history_cache_ref = None

        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank, mtp_history_policy=None)
        assert calls == [1]
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_malformed_null_boundary_logits_candidate_excluded_from_matches(
    tmp_path, monkeypatch
):
    """Exact-repeat candidate with boundary_logits=(pos, None) must be dropped
    from matches so generation never selects it and crashes on None[:, None]."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_50 = list(range(1, 51))
        _put(bank, stored_50)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = [_DummyTrimmableCache(50)]
        entry.lease_kv_offset = 50
        entry.gdn_boundaries = [
            (40, CacheSnapshot(states=(), meta_states=()), "hidden"),
        ]
        entry.boundary_logits = (40, None)

        calls = _spy_restore_row(cold, monkeypatch)
        matches = bank.near_prefix_candidates(
            tuple(range(1, 41)),
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert calls == [1]
        assert entry not in [m[0] for m in matches]
        assert matches and getattr(matches[0][0], "cache_source", None) == "ssd"
    finally:
        cold.close()


def test_mtp_trim_tokens_respects_mtp_history_snapshot_prefix_len(tmp_path, monkeypatch):
    """mtp_history_snapshot_prefix_len governs MTP trim delta consistently
    between near_prefix_candidates shadow checks and restore_entry_prefix_cache."""
    from mtplx.session_bank import _mtp_trim_tokens_for_entry

    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_50 = list(range(1, 51))
        entry = bank.put_snapshot(
            runtime=_runtime(),
            token_ids=stored_50,
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=None,
            hidden=None,
            mtp_history_snapshot=CacheSnapshot(states=(), meta_states=()),
            mtp_history_policy="committed",
            snapshot_epoch=50,
            nbytes_override=128,
        )
        assert entry is not None
        assert cold.flush(timeout_s=5.0) is True

        # Snapshot span of 39 covers restore_point=40 (needs 39) with 0 trim.
        entry.mtp_history_snapshot_prefix_len = 39
        assert _mtp_trim_tokens_for_entry(entry, 40) == 0
        # Snapshot span of 35 is too short for restore_point=40 -> None (uncovered).
        entry.mtp_history_snapshot_prefix_len = 35
        assert _mtp_trim_tokens_for_entry(entry, 40) is None

        # Because RAM's recorded MTP span is too short for 40, it must not shadow SSD.
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank, mtp_history_policy="committed")
        assert calls == [1]
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
    finally:
        cold.close()


def test_sparse_ram_twin_same_token_hash_does_not_shadow_richer_cold_twin(
    tmp_path, monkeypatch
):
    """When RAM and SSD hold the SAME token_hash, but RAM has shed interior
    recurrent checkpoints down to 20 while SSD still covers 40, RAM must NOT
    shadow the richer SSD twin."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_50 = list(range(1, 51))
        _put(bank, stored_50)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = [_DummyTrimmableCache(50)]
        entry.lease_kv_offset = 50
        entry.gdn_boundaries = [
            (20, CacheSnapshot(states=(), meta_states=()), "hidden"),
        ]
        entry.boundary_logits = (20, "logits")

        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == [1], "sparse RAM twin (achievable 20) must not shadow richer cold twin (40)"
        assert matches and getattr(matches[0][0], "cache_source", None) == "ssd"
    finally:
        cold.close()


def test_recurrent_boundary_layer_mismatch_and_null_state_rejected_before_consuming_lease(
    tmp_path, monkeypatch
):
    """Paired boundary snapshots whose layer count disagrees with the target
    cache or whose recurrent layer state is None must fail closed BEFORE
    consuming entry.cache_ref, mutating KV offsets, or shadowing SSD."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        rt = _runtime()
        stored_50 = list(range(1, 51))
        _put(bank, stored_50)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        entry.live_ref_only = True
        entry.has_recurrent = True

        # 1) Layer-count mismatch (1-layer snapshot for 2-layer hybrid cache):
        cache_ref = _hybrid_cache(50)
        entry.cache_ref = cache_ref
        entry.lease_kv_offset = 50
        entry.gdn_boundaries = [
            (40, CacheSnapshot(states=("only-one",), meta_states=(None,)), None),
        ]
        entry.boundary_logits = (40, "logits")
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank)
        assert calls == [1], "mismatched-layer boundary snapshot must not shadow SSD"
        assert any(getattr(m[0], "cache_source", None) == "ssd" for m in matches)
        assert bank.restore_entry_prefix_cache(rt, entry, 40, mode="reference") is None
        assert bank.last_miss_reason == "no_snapshot_coverage"
        assert entry.cache_ref is cache_ref, "lease must stay intact on layer mismatch"
        assert cache_ref[0].offset == 50, "KV offset must not be mutated on layer mismatch"

        # 2) Recurrent layer has None state:
        calls.clear()
        entry.gdn_boundaries = [
            (40, CacheSnapshot(states=(None, None), meta_states=(None, None)), None),
        ]
        matches = _candidates(bank)
        assert calls == [1], "null recurrent layer state must not shadow SSD"
        assert bank.restore_entry_prefix_cache(rt, entry, 40, mode="reference") is None
        assert bank.last_miss_reason == "no_snapshot_coverage"
        assert entry.cache_ref is cache_ref
        assert cache_ref[0].offset == 50

        # 3) Exact restore() on an advanced lease whose rewind anchor has null recurrent state:
        advanced_cache = _hybrid_cache(55)
        entry.cache_ref = advanced_cache
        entry.lease_kv_offset = 50
        entry.gdn_boundaries = [
            (50, CacheSnapshot(states=(None, None), meta_states=(None, None)), None),
        ]
        bank.cold_tier = None
        assert bank.restore(rt, stored_50, mode="reference") is None
        assert bank.last_miss_reason == "no_snapshot_coverage"
        assert entry.cache_ref is advanced_cache
        assert advanced_cache[0].offset == 55
    finally:
        cold.close()


def test_live_entry_missing_mtp_state_filtered_before_matching_and_lease_consumption(
    tmp_path, monkeypatch
):
    """A live_ref_only entry stamped with mtp_snapshot_epoch but carrying no
    MTP cache/snapshot must be filtered out BEFORE matching and rejected BEFORE
    lazy boundary loading, clearing cache_ref, or trimming KV."""
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        rt = _runtime()
        stored_50 = list(range(1, 51))
        _put(bank, stored_50)
        assert cold.flush(timeout_s=5.0) is True
        entry = next(iter(bank._entries.values()))
        cache_ref = _hybrid_cache(50)
        entry.live_ref_only = True
        entry.has_recurrent = True
        entry.cache_ref = cache_ref
        entry.lease_kv_offset = 50
        entry.mtp_snapshot_epoch = 50
        entry.mtp_history_snapshot = None
        entry.mtp_history_cache_ref = None
        loader_calls: list[int] = []
        entry.gdn_boundaries = []
        entry.gdn_boundary_loader = lambda: (
            loader_calls.append(1) or [(40, _boundary_snap(), None)]
        )

        # Filtered out BEFORE matching in near_prefix_candidates (and does not shadow SSD).
        calls = _spy_restore_row(cold, monkeypatch)
        matches = _candidates(bank, mtp_history_policy=None)
        assert entry not in [m[0] for m in matches]
        assert calls == [1]
        assert loader_calls == []

        # Rejected BEFORE clearing cache_ref, calling loader, or trimming KV in restore_entry_prefix_cache.
        assert bank.restore_entry_prefix_cache(rt, entry, 40, mode="reference") is None
        assert bank.last_miss_reason == "no_snapshot_coverage"
        assert entry.cache_ref is cache_ref
        assert cache_ref[0].offset == 50
        assert loader_calls == []

        # Rejected BEFORE clearing cache_ref or trimming KV in exact restore().
        bank.cold_tier = None
        assert bank.restore(rt, stored_50, mode="reference") is None
        assert bank.last_miss_reason == "no_snapshot_coverage"
        assert entry.cache_ref is cache_ref
        assert cache_ref[0].offset == 50
    finally:
        cold.close()


def test_malformed_null_boundary_logits_filtered_even_with_legacy_boundary_switch_off(
    tmp_path, monkeypatch
):
    """Even with MTPLX_SESSION_BOUNDARY_TRUE_RESTORE=0, a 42-token snapshot
    entry with boundary_logits=(40, None) must be dropped on a 40-token repeat
    so it NEVER wins selection and reaches None[:, None]."""
    monkeypatch.setenv("MTPLX_SESSION_BOUNDARY_TRUE_RESTORE", "0")
    cold = _tier(tmp_path)
    try:
        bank = _bank(cold)
        stored_42 = list(range(1, 43))
        entry = _put(bank, stored_42)
        assert entry is not None
        assert cold.flush(timeout_s=5.0) is True
        entry.live_ref_only = False
        entry.has_recurrent = True
        entry.gdn_boundaries = [(40, _boundary_snap(), "hidden")]
        entry.boundary_logits = (40, None)

        calls = _spy_restore_row(cold, monkeypatch)
        matches = bank.near_prefix_candidates(
            tuple(range(1, 41)),
            max_token_gap=8,
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert entry not in [m[0] for m in matches], (
            "42-token entry with boundary_logits=(40, None) must be dropped even when legacy switch is OFF"
        )
        assert calls == [1]
        assert matches and getattr(matches[0][0], "cache_source", None) == "ssd"
    finally:
        cold.close()


def test_cold_tier_skips_only_shadowed_ssd_row_and_hydrates_better_ssd_row(
    tmp_path, monkeypatch
):
    """When a RAM and SSD twin share a 96-token raw match that only restores at
    32, ColdTier must skip ONLY the shadowed SSD row and continue to hydrate a
    second SSD row that restores at 80."""
    import mlx.core as mx

    class _MXKV:
        def __init__(self, n: int) -> None:
            self.keys = mx.zeros((1, 1, n, 1), dtype=mx.float32)
            self.offset = int(n)

        @property
        def state(self):
            return (self.keys,)

        @state.setter
        def state(self, v):
            (self.keys,) = v
            self.offset = int(self.keys.shape[2])

        @property
        def meta_state(self):
            return (str(self.offset),)

        @meta_state.setter
        def meta_state(self, v):
            self.offset = int(v[0])

        def is_trimmable(self) -> bool:
            return True

        def trim(self, n: int) -> int:
            n = min(int(n), self.offset)
            self.offset -= n
            return n

    class _MXRec:
        def __init__(self, tag: float) -> None:
            self.cache = [mx.array([tag], dtype=mx.float32)]

        @property
        def state(self):
            return self.cache

        @state.setter
        def state(self, v):
            self.cache = list(v)

        @property
        def meta_state(self):
            return ("owned",)

        @meta_state.setter
        def meta_state(self, _v):
            pass

        def is_trimmable(self) -> bool:
            return False

    cold = _tier(tmp_path)
    try:
        bank = SessionBank(
            max_entries=8,
            max_bytes=1024 * 1024,
            per_session_max_bytes=1024 * 1024,
            cold_tier=cold,
        )
        rt = SimpleNamespace(
            model_path=Path("models/example"),
            mtp_enabled=True,
            make_cache=lambda: [_MXKV(0), _MXRec(0.0)],
        )
        # Row 1 (98 tokens sharing 96 raw tokens with prompt, recurrent boundary
        # ONLY at 32): stored in RAM + SSD.
        tokens_96 = list(range(1, 97)) + [777, 778]
        snap_32 = CacheSnapshot(
            states=(None, [mx.array([32.0], dtype=mx.float32)]),
            meta_states=(None, ("owned",)),
        )
        entry_96 = bank.put(
            runtime=rt,
            token_ids=tokens_96,
            cache=[_MXKV(len(tokens_96)), _MXRec(96.0)],
            logits=None,
            hidden=None,
            snapshot_epoch=len(tokens_96),
            gdn_boundaries=[(32, snap_32, None)],
        )
        assert entry_96 is not None
        assert cold.flush(timeout_s=5.0) is True

        # Row 2 (88 tokens sharing 80 with prompt, recurrent boundary at 80):
        # flushed to SSD, then removed from RAM so only SSD holds it.
        tokens_88 = list(range(1, 81)) + list(range(500, 508))
        snap_80 = CacheSnapshot(
            states=(None, [mx.array([80.0], dtype=mx.float32)]),
            meta_states=(None, ("owned",)),
        )
        entry_88 = bank.put(
            runtime=rt,
            token_ids=tokens_88,
            cache=[_MXKV(88), _MXRec(88.0)],
            logits=None,
            hidden=None,
            snapshot_epoch=88,
            gdn_boundaries=[(80, snap_80, None)],
        )
        assert entry_88 is not None
        assert cold.flush(timeout_s=5.0) is True
        hash_96 = entry_96.token_hash
        hash_88 = entry_88.token_hash
        bank._entries.pop(tuple(tokens_88), None)

        hydrated_hashes: list[str] = []
        original_restore = cold._restore_row

        def spy_restore(row, *args, **kwargs):
            hydrated_hashes.append(str(row["token_hash"]))
            return original_restore(row, *args, **kwargs)

        monkeypatch.setattr(cold, "_restore_row", spy_restore)

        prompt = tuple(list(range(1, 97)) + [999, 998])
        matches = bank.near_prefix_candidates(
            prompt,
            min_matched_tokens=4,
            block_size=8,
            block_min_matched_tokens=8,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert hydrated_hashes == [hash_88], (
            f"expected shadowed {hash_96} skipped and {hash_88} hydrated, got {hydrated_hashes}"
        )
        assert matches
        best_entry, best_matched = matches[0]
        assert getattr(best_entry, "cache_source", None) == "ssd"
        assert best_entry.token_hash == hash_88
        assert best_matched == 80
    finally:
        cold.close()


def test_cheap_model_identity_and_floor_gates_skip_lazy_gdn_boundary_loader(tmp_path):
    """Cheap model-identity, committed-MTP, and caller-floor rejection gates
    must short-circuit BEFORE invoking the lazy gdn_boundary_loader."""
    bank = SessionBank(max_entries=8, max_bytes=4096, per_session_max_bytes=4096)
    stored_50 = list(range(1, 51))
    entry = _put(bank, stored_50)
    assert entry is not None
    entry.has_recurrent = True
    entry.gdn_boundaries = []
    loader_calls: list[int] = []

    def spy_loader():
        loader_calls.append(1)
        return [(40, _boundary_snap(), "hidden")]

    entry.gdn_boundary_loader = spy_loader

    # 1) Wrong model_path -> rejected before invoking lazy loader.
    bank.near_prefix_candidates(
        PROMPT,
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path="models/different-model",
        mtp_enabled=True,
    )
    assert loader_calls == []

    # 2) Caller floor >= candidate_len (40 <= 40) -> rejected before invoking lazy loader.
    bank.near_prefix_candidates(
        PROMPT,
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path=MODEL,
        mtp_enabled=True,
        min_restore_tokens=40,
    )
    assert loader_calls == []

    # 3) Committed MTP required while entry has no MTP state -> rejected before lazy loader.
    bank.near_prefix_candidates(
        PROMPT,
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path=MODEL,
        mtp_enabled=True,
        mtp_history_policy="committed",
    )
    assert loader_calls == []

    # 4) Valid identity + floor=0 -> lazy loader IS invoked once.
    bank.near_prefix_candidates(
        PROMPT,
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path=MODEL,
        mtp_enabled=True,
        min_restore_tokens=0,
    )
    assert loader_calls == [1]


def test_cold_lookup_does_not_early_exit_past_higher_exact_checkpoint_96_90_64_to_99(
    tmp_path, monkeypatch
):
    """Exact 96/90/64->99 regression:
    - Row A (RAM + SSD): 98-token entry sharing 96 tokens with prompt (shadowed at 96).
    - Row B (SSD-only): 92-token near-match sharing 90 tokens with prompt (< 96 bar).
    - Row C (SSD-only): 120-token block-match ranked at safe_block=64 (gap=21 > 8)
      whose exact recurrent checkpoint reaches 99 (> 96 RAM bar)!
    lookup_prefix_boundary() MUST NOT stop at Row B (90 < 96) and skip Row C (99)."""
    import mlx.core as mx

    class _MXKV:
        def __init__(self, n: int) -> None:
            self.keys = mx.arange(n, dtype=mx.float32).reshape(1, 1, n, 1)
            self.values = mx.arange(n, dtype=mx.float32).reshape(1, 1, n, 1)
            self.offset = int(n)

        @property
        def state(self):
            return (self.keys, self.values)

        @state.setter
        def state(self, v):
            self.keys, self.values = v
            self.offset = int(self.keys.shape[2])

        @property
        def meta_state(self):
            return (str(self.offset),)

        @meta_state.setter
        def meta_state(self, v):
            self.offset = int(v[0])

        def is_trimmable(self) -> bool:
            return True

        def trim(self, n: int) -> int:
            n = min(int(self.offset), int(n))
            self.offset -= n
            return n

    class _MXRec:
        def __init__(self, tag: float) -> None:
            self.cache = [mx.array([tag], dtype=mx.float32)]

        @property
        def state(self):
            return self.cache

        @state.setter
        def state(self, v):
            self.cache = list(v)

        @property
        def meta_state(self):
            return ("owned",)

        @meta_state.setter
        def meta_state(self, _v):
            pass

        def is_trimmable(self) -> bool:
            return False

    cold = _tier(tmp_path)
    try:
        bank = SessionBank(
            max_entries=16,
            max_bytes=1024 * 1024,
            per_session_max_bytes=1024 * 1024,
            cold_tier=cold,
        )
        rt = SimpleNamespace(
            model_path=Path("models/example"),
            mtp_enabled=True,
            make_cache=lambda: [_MXKV(0), _MXRec(0.0)],
        )

        # Prompt has 100 tokens: [1..100].
        prompt = tuple(range(1, 101))

        # Row A (98 tokens sharing 96 with prompt, boundary at 96): kept in RAM + SSD.
        tokens_a = list(range(1, 97)) + [701, 702]
        snap_96 = CacheSnapshot(
            states=(None, [mx.array([96.0], dtype=mx.float32)]),
            meta_states=(None, ("owned",)),
        )
        entry_a = bank.put(
            runtime=rt,
            token_ids=tokens_a,
            cache=[_MXKV(len(tokens_a)), _MXRec(96.0)],
            logits=None,
            hidden=None,
            snapshot_epoch=len(tokens_a),
            gdn_boundaries=[(96, snap_96, None)],
        )
        assert entry_a is not None
        assert cold.flush(timeout_s=5.0) is True

        # Row B (92 tokens sharing 90 with prompt, near-match gap=2, boundary at 90): SSD-only.
        tokens_b = list(range(1, 91)) + [801, 802]
        snap_90 = CacheSnapshot(
            states=(None, [mx.array([90.0], dtype=mx.float32)]),
            meta_states=(None, ("owned",)),
        )
        entry_b = bank.put(
            runtime=rt,
            token_ids=tokens_b,
            cache=[_MXKV(len(tokens_b)), _MXRec(90.0)],
            logits=None,
            hidden=None,
            snapshot_epoch=len(tokens_b),
            gdn_boundaries=[(90, snap_90, None)],
        )
        assert entry_b is not None
        assert cold.flush(timeout_s=5.0) is True
        bank._entries.pop(tuple(tokens_b), None)

        # Row C (120 tokens sharing 99 with prompt -> gap=21 > 8 -> block_match
        # with safe_block=64 and exact_point=99, checkpoint at 99): SSD-only.
        tokens_c = list(range(1, 100)) + list(range(900, 921))
        snap_99 = CacheSnapshot(
            states=(None, [mx.array([99.0], dtype=mx.float32)]),
            meta_states=(None, ("owned",)),
        )
        entry_c = bank.put(
            runtime=rt,
            token_ids=tokens_c,
            cache=[_MXKV(len(tokens_c)), _MXRec(99.0)],
            logits=None,
            hidden=None,
            snapshot_epoch=len(tokens_c),
            gdn_boundaries=[(64, snap_90, None), (99, snap_99, None)],
        )
        assert entry_c is not None
        assert cold.flush(timeout_s=5.0) is True
        hash_c = entry_c.token_hash
        bank._entries.pop(tuple(tokens_c), None)

        hydrated_hashes: list[str] = []
        original_restore = cold._restore_row

        def spy_restore(row, *args, **kwargs):
            hydrated_hashes.append(str(row["token_hash"]))
            return original_restore(row, *args, **kwargs)

        monkeypatch.setattr(cold, "_restore_row", spy_restore)

        matches = bank.near_prefix_candidates(
            prompt,
            max_token_gap=8,
            min_matched_tokens=4,
            block_size=64,
            block_min_matched_tokens=64,
            allow_block_prefix=True,
            model_path=MODEL,
            mtp_enabled=True,
        )
        assert hydrated_hashes == [hash_c], (
            f"expected Row C ({hash_c}, checkpoint 99) hydrated past shadowed 96 & near 90; got {hydrated_hashes}"
        )
        assert matches
        best_entry, best_matched = matches[0]
        assert getattr(best_entry, "cache_source", None) == "ssd"
        assert best_entry.token_hash == hash_c
        assert best_matched == 99
    finally:
        cold.close()
