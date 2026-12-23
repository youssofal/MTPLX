"""Regression tests for Lane C fixes:
1. Live-reference leases participate in prefix superseding (including across
   anon-* session IDs) and per-session entry retention.
2. Shorter active-pin TTL (60s default) for anon-* sessions, shrink_to_bytes
   deprioritization and over-budget fallback for anon-* entries, and Metal
   cache clearing after >= 256 MiB live-ref eviction.
3. Accurate held_nbytes accounting in run_live_ref_spill, fast block-level
   resume after ColdEncodeInterrupted, and fresh generation-final spill
   scheduling after ssd_spill_lease_advanced.
4. SSD eviction prioritizes dead-model-path foreign entries, then zero-hit
   foreign entries, then used foreign entries, before active-model entries,
   statting each unique model_path at most once.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

import mtplx.session_bank as sb
from mtplx.cache_bank.codec import ColdEncodeInterrupted
from mtplx.cache_bank.cold_tier import ServerIdentity, SessionBankColdTier
from mtplx.cache_state import CacheSnapshot
from mtplx.session_bank import (
    DEFAULT_ACTIVE_SESSION_PIN_TTL_S,
    DEFAULT_ANON_ACTIVE_SESSION_PIN_TTL_S,
    EVICT_LIVE_REF_CLEAR_CACHE_MIN_BYTES,
    SessionBank,
)

GIB = 1 << 30
MIB = 1 << 20
DAY_S = 86400.0


class _LiveKV:
    """Minimal trimmable live KV cache double with explicit byte accounting."""

    def __init__(self, nbytes: int, offset: int = 0, *, one_copy: bool = False) -> None:
        self._nbytes = int(nbytes)
        self.offset = int(offset)
        self.one_copy_store = bool(one_copy)

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def state(self):
        raise RuntimeError("Paged KV cache attempted to materialize active K/V arrays")

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        self.offset -= int(n)
        return int(n)


class _RecurrentLayer:
    state = ()

    def is_trimmable(self) -> bool:
        return False


class _RealBlockKV:
    """Real MLX 4D KV cache leaf with axis-2 blocks for SSD spill tests."""

    def __init__(
        self,
        *,
        seq_len: int = 1024,
        heads: int = 2,
        dim: int = 16,
        seed: int = 1,
        one_copy: bool = True,
    ) -> None:
        rng = np.random.default_rng(seed)
        k = mx.array(rng.standard_normal((1, heads, seq_len, dim)).astype(np.float32)).astype(
            mx.bfloat16
        )
        v = mx.array(rng.standard_normal((1, heads, seq_len, dim)).astype(np.float32)).astype(
            mx.bfloat16
        )
        mx.eval(k, v)
        self.state = (k, v)
        self.meta_state = {"offset": int(seq_len)}
        self.offset = int(seq_len)
        self.one_copy_store = bool(one_copy)

    @property
    def nbytes(self) -> int:
        return int(self.state[0].nbytes + self.state[1].nbytes)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        self.offset -= int(n)
        return int(n)


class _Runtime:
    model_path = Path("models/example")
    mtp_enabled = True

    def make_cache(self):
        return [_LiveKV(0)]

    def make_mtp_cache(self):
        return [_LiveKV(0)]


RUNTIME = _Runtime()


def _released(ref: "weakref.ReferenceType") -> bool:
    gc.collect()
    return ref() is None


def _bits_equal(a: mx.array, b: mx.array) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    view = {2: mx.uint16, 4: mx.uint32}[a.dtype.size]
    return bool(mx.array_equal(a.view(view), b.view(view)).item())


def _put_lease(
    bank: SessionBank,
    tokens,
    *,
    session_id: str,
    nbytes: int = 7 * GIB,
    recurrent: bool = False,
    policy_fingerprint: str | None = "thinking=1;effort=high",
    template_hash: str | None = "tpl-a",
    mtp_cache=None,
    gdn_boundaries=None,
):
    cache = [_LiveKV(nbytes, offset=len(tokens))]
    if recurrent:
        cache.append(_RecurrentLayer())
    entry = bank.put(
        runtime=RUNTIME,
        token_ids=list(tokens),
        cache=cache,
        logits=None,
        hidden=None,
        keep_live_ref=True,
        session_id=session_id,
        template_hash=template_hash,
        policy_fingerprint=policy_fingerprint,
        mtp_history_cache_ref=mtp_cache,
        snapshot_epoch=len(tokens),
        gdn_boundaries=gdn_boundaries,
        nbytes_override=nbytes,
    )
    assert entry is not None and entry.live_ref_only is True
    return entry, cache


# --------------------------------------------------------------------------
# Fix 1: live_ref_only superseding & per-session retention
# --------------------------------------------------------------------------


@pytest.mark.parametrize("recurrent", [False, True], ids=["attention", "hybrid_gdn"])
def test_live_ref_supersedes_shorter_cross_anon_leases_and_releases_refs(recurrent: bool):
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=2 * GIB)

    def _rec_boundary(pos: int):
        snap = CacheSnapshot(
            states=(None, mx.full((1, 4), float(pos), dtype=mx.float16)),
            meta_states=(None, None),
        )
        hidden = mx.full((1, 1, 4), float(pos), dtype=mx.float16)
        return (pos, snap, hidden)

    b1 = [_rec_boundary(10)] if recurrent else None
    # Covered replacement supplies every restore point of e1 (10 and 20) with
    # valid recurrent state and boundary hidden_last plus committed MTP history.
    b2 = [_rec_boundary(10), _rec_boundary(20)] if recurrent else None
    b3 = [_rec_boundary(10), _rec_boundary(20), _rec_boundary(24)] if recurrent else None

    mtp1 = [_LiveKV(64 * MIB, offset=19)]
    e1, c1 = _put_lease(
        bank,
        range(20),
        session_id="anon-f6a3",
        recurrent=recurrent,
        mtp_cache=mtp1,
        gdn_boundaries=b1,
    )
    ref_c1 = weakref.ref(c1[0])
    ref_mtp1 = weakref.ref(mtp1[0])
    del c1, mtp1

    mtp2 = [_LiveKV(64 * MIB, offset=23)]
    e2, c2 = _put_lease(
        bank,
        range(24),
        session_id="anon-4108",
        recurrent=recurrent,
        mtp_cache=mtp2,
        gdn_boundaries=b2,
    )
    ref_c2 = weakref.ref(c2[0])
    ref_mtp2 = weakref.ref(mtp2[0])
    del c2, mtp2

    assert len(bank) == 1
    assert set(bank._entries) == {e2.token_ids}
    assert e1.cache_ref is None and e1.mtp_history_cache_ref is None
    assert _released(ref_c1) and _released(ref_mtp1)
    assert bank.eviction_log[-1]["reason"] == "superseded_by_longer_prefix"
    assert bank.eviction_log[-1]["session_id"] == "anon-f6a3"

    mtp3 = [_LiveKV(64 * MIB, offset=29)]
    e3, _c3 = _put_lease(
        bank,
        range(30),
        session_id="anon-3b27",
        recurrent=recurrent,
        mtp_cache=mtp3,
        gdn_boundaries=b3,
    )
    assert len(bank) == 1
    assert set(bank._entries) == {e3.token_ids}
    assert e2.cache_ref is None and e2.mtp_history_cache_ref is None
    assert _released(ref_c2) and _released(ref_mtp2)
    assert bank.total_nbytes == e3.held_nbytes

    # Certify the surviving covered replacement actually serves a subsequent
    # prefix restore at e2's exact boundary (24) with shifted draft history.
    served: dict = {}
    restored = bank.restore_entry_prefix_cache(
        RUNTIME,
        e3,
        24,
        mode="reference",
        session_id="anon-3b27",
        served_out=served,
        restore_mtp=True,
    )
    assert restored is not None
    r_cache, r_mtp, r_mode, r_point, r_hidden = restored
    assert r_mode == "reference_lease"
    assert r_point == 24
    assert r_mtp is not None and r_mtp[0].offset == 23
    if recurrent:
        assert r_hidden is not None
        assert served["boundary_used"] is True
        assert r_cache[0].offset == 24
    else:
        assert r_cache[0].offset == 23


def test_live_ref_supersede_keeps_policy_mismatched_and_divergent_leases():
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=2 * GIB)
    sidecar, _ = _put_lease(
        bank,
        range(10),
        session_id="anon-side",
        nbytes=3 * GIB,
        policy_fingerprint="thinking=0;effort=off",
    )
    divergent, _ = _put_lease(
        bank,
        [1, 2, 3, 999],
        session_id="anon-div",
        nbytes=3 * GIB,
        policy_fingerprint="thinking=1;effort=high",
    )
    main, _ = _put_lease(
        bank,
        range(20),
        session_id="anon-main",
        nbytes=7 * GIB,
        policy_fingerprint="thinking=1;effort=high",
    )

    assert set(bank._entries) == {sidecar.token_ids, divergent.token_ids, main.token_ids}


def test_live_ref_supersede_does_not_erase_durable_snapshots():
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=2 * GIB)
    durable = bank.put(
        runtime=RUNTIME,
        token_ids=list(range(10)),
        cache=[],
        logits=None,
        hidden=None,
        session_id="named-1",
        template_hash="tpl-a",
        policy_fingerprint="thinking=1;effort=high",
        nbytes_override=128,
    )
    assert durable is not None and durable.live_ref_only is False

    lease, _ = _put_lease(bank, range(16), session_id="anon-ext", nbytes=3 * GIB)
    assert set(bank._entries) == {durable.token_ids, lease.token_ids}


@pytest.mark.parametrize("recurrent", [False, True], ids=["attention", "hybrid_gdn"])
@pytest.mark.parametrize("fork_sid", ["fork-1", "anon-fork"], ids=["named_fork", "anon_fork"])
def test_live_ref_fork_does_not_supersede_named_parent_below_budget(
    recurrent: bool, fork_sid: str
):
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=16 * GIB)
    b_parent = [(10, CacheSnapshot((), ()), None)] if recurrent else None
    b_fork = [(10, CacheSnapshot((), ()), None), (20, CacheSnapshot((), ()), None)] if recurrent else None

    parent, _c_parent = _put_lease(
        bank,
        range(20),
        session_id="named-parent",
        nbytes=3 * GIB,
        recurrent=recurrent,
        gdn_boundaries=b_parent,
    )
    fork, _c_fork = _put_lease(
        bank,
        range(30),
        session_id=fork_sid,
        nbytes=3 * GIB,
        recurrent=recurrent,
        gdn_boundaries=b_fork,
    )
    # A fork's longer live-ref lease must never clobber a different named
    # parent's lease below budget.
    assert set(bank._entries) == {parent.token_ids, fork.token_ids}
    assert parent.cache_ref is not None

    # Same-session extension of named-parent still supersedes its own prefix.
    b_ext = [(10, CacheSnapshot((), ()), None), (25, CacheSnapshot((), ()), None)] if recurrent else None
    ext, _c_ext = _put_lease(
        bank,
        range(25),
        session_id="named-parent",
        nbytes=3 * GIB,
        recurrent=recurrent,
        gdn_boundaries=b_ext,
    )
    assert set(bank._entries) == {ext.token_ids, fork.token_ids}
    assert parent.cache_ref is None

    # Cross-anon-* clone chains still supersede cleanly when covered.
    b_anon2 = (
        [(10, CacheSnapshot((None, mx.zeros((1, 4), dtype=mx.float16)), (None, None)), None)]
        if recurrent
        else None
    )
    anon1, _ = _put_lease(
        bank, range(100, 110), session_id="anon-chain-1", nbytes=2 * GIB, recurrent=recurrent
    )
    anon2, _ = _put_lease(
        bank,
        range(100, 115),
        session_id="anon-chain-2",
        nbytes=2 * GIB,
        recurrent=recurrent,
        gdn_boundaries=b_anon2,
    )
    assert anon1.token_ids not in bank._entries
    assert anon1.cache_ref is None
    assert anon2.token_ids in bank._entries


@pytest.mark.parametrize(
    "same_session", [True, False], ids=["same_session_retire", "cross_anon_supersede"]
)
def test_sole_usable_donor_preserved_without_covering_boundary_and_restores(
    same_session: bool,
):
    """Stage 0 guarantee: inserting a distinct longer recurrent lease without a
    boundary at the shorter lease's end must NOT retire or supersede the sole
    usable donor (neither in same-session retirement nor in cross-anon supersede)."""
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=16 * GIB)
    sid1 = "sess-donor" if same_session else "anon-donor-1"
    sid2 = "sess-donor" if same_session else "anon-donor-2"

    e1, _c1 = _put_lease(
        bank,
        range(16),
        session_id=sid1,
        nbytes=3 * GIB,
        recurrent=True,
        gdn_boundaries=[(8, CacheSnapshot((None, mx.zeros((1, 4))), (None, None)), None)],
    )
    # Distinct 30-token lease with NO recurrent boundary at 16.
    e2, _c2 = _put_lease(
        bank,
        range(30),
        session_id=sid2,
        nbytes=3 * GIB,
        recurrent=True,
        gdn_boundaries=[(8, CacheSnapshot((None, mx.zeros((1, 4))), (None, None)), None)],
    )

    assert e1.token_ids in bank._entries
    assert e2.token_ids in bank._entries
    assert e1.cache_ref is not None

    # Real subsequent restore of the 16-token prefix succeeds via the preserved donor.
    restored = bank.restore(
        RUNTIME,
        list(range(16)) + [999],
        mode="reference",
        session_id=sid1,
        template_hash="tpl-a",
        policy_fingerprint="thinking=1;effort=high",
    )
    assert restored is not None
    assert restored.entry is e1
    assert restored.restore_mode == "reference_lease"


@pytest.mark.parametrize(
    "same_session", [True, False], ids=["same_session_retire", "cross_anon_supersede"]
)
def test_missing_shifted_draft_history_blocks_retirement_and_supersede(
    same_session: bool,
):
    """Stage 0 guarantee: a longer lease missing committed/shifted draft history
    (or boundary hidden_last on hybrid models) cannot retire a shorter donor that
    carries committed MTP history."""
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=16 * GIB)
    sid1 = "sess-mtp" if same_session else "anon-mtp-1"
    sid2 = "sess-mtp" if same_session else "anon-mtp-2"

    mtp1 = [_LiveKV(64 * MIB, offset=19)]
    e1, _c1 = _put_lease(
        bank,
        range(20),
        session_id=sid1,
        nbytes=3 * GIB,
        recurrent=True,
        mtp_cache=mtp1,
    )
    # Longer lease has a boundary at 20, but NO committed MTP history and NO hidden_last.
    e2, _c2 = _put_lease(
        bank,
        range(30),
        session_id=sid2,
        nbytes=3 * GIB,
        recurrent=True,
        mtp_cache=None,
        gdn_boundaries=[(20, CacheSnapshot((None, mx.zeros((1, 4))), (None, None)), None)],
    )
    assert e1.token_ids in bank._entries
    assert e2.token_ids in bank._entries

    # Real subsequent restore requiring committed MTP history succeeds via e1.
    restored = bank.restore(
        RUNTIME,
        list(range(20)) + [500],
        mode="reference",
        session_id=sid1,
        template_hash="tpl-a",
        policy_fingerprint="thinking=1;effort=high",
        require_mtp_history=True,
    )
    assert restored is not None
    assert restored.entry is e1
    assert restored.mtp_history_cache is not None and restored.mtp_history_cache[0].offset == 19


def test_active_borrower_hold_spares_donor_and_retires_cleanly_on_release():
    """Stage 0 guarantee: an active borrower hold spares a donor through
    same-session retirement, supersession, per-session retention, and owner
    reference takes (serving a COW copy while held), and retires the obsolete
    lease once released."""
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=16 * GIB)
    bank.per_session_max_entries = 1

    class _BlockRuntime:
        model_path = RUNTIME.model_path
        mtp_enabled = True

        def make_cache(self):
            class _RestorableKV(_RealBlockKV):
                @property
                def meta_state(self):
                    return {"offset": int(self.offset)}

                @meta_state.setter
                def meta_state(self, val):
                    if isinstance(val, dict) and "offset" in val:
                        self.offset = int(val["offset"])

            kv = _RestorableKV(seq_len=1, heads=2, dim=16, seed=1, one_copy=True)
            kv.offset = 0
            return [kv]

        def make_mtp_cache(self):
            return []

    rt_block = _BlockRuntime()
    c1 = [_RealBlockKV(seq_len=16, heads=2, dim=16, seed=1, one_copy=True)]
    e1 = bank.put(
        runtime=rt_block,
        token_ids=list(range(16)),
        cache=c1,
        logits=None,
        hidden=None,
        keep_live_ref=True,
        session_id="sess-hold",
        template_hash="tpl-a",
        policy_fingerprint="thinking=1;effort=high",
        snapshot_epoch=16,
    )
    assert e1 is not None and e1.live_ref_only is True
    ref_c1 = weakref.ref(c1[0])
    del c1

    release = bank.acquire_donor_hold(e1.token_ids)
    try:
        # Insert a fully covering same-session extension (triggering same-session
        # retirement, supersession, AND retention cap=1).
        c2 = [_RealBlockKV(seq_len=24, heads=2, dim=16, seed=2, one_copy=True)]
        e2 = bank.put(
            runtime=rt_block,
            token_ids=list(range(24)),
            cache=c2,
            logits=None,
            hidden=None,
            keep_live_ref=True,
            session_id="sess-hold",
            template_hash="tpl-a",
            policy_fingerprint="thinking=1;effort=high",
            snapshot_epoch=24,
        )
        assert e2 is not None
        assert e1.token_ids in bank._entries
        assert e2.token_ids in bank._entries
        assert e1.cache_ref is not None
        assert e1.token_ids in bank.protected_donor_keys()

        # Owner reference restore while held serves a COW clone and keeps e1 usable
        # for the waiting borrower!
        owner_restored = bank.restore(
            rt_block,
            list(range(16)) + [777],
            mode="reference",
            session_id="sess-hold",
            template_hash="tpl-a",
            policy_fingerprint="thinking=1;effort=high",
        )
        assert owner_restored is not None and owner_restored.entry is e1
        assert owner_restored.restore_mode == "clone"
        assert e1.cache_ref is not None

        borrower_restored = bank.restore(
            rt_block,
            list(range(16)) + [888],
            mode="clone",
            session_id="borrower-s",
            template_hash="tpl-a",
            policy_fingerprint="thinking=1;effort=high",
        )
        assert borrower_restored is not None and borrower_restored.entry is e1
    finally:
        release()

    # Once the final hold drops, deferred retirement cleans up e1 immediately
    # so obsolete caches never accumulate.
    assert e1.token_ids not in bank._entries
    assert e1.token_ids not in bank.protected_donor_keys()
    del owner_restored, borrower_restored
    assert _released(ref_c1)


def test_per_session_entry_retention_caps_live_ref_entries():
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=2 * GIB)
    bank.per_session_max_entries = 2

    # Populate three live_ref_only leases under one session_id and verify
    # _enforce_session_entry_retention bounds them while protecting protected_tokens.
    leases = []
    refs = []
    for idx in range(3):
        cache = [_LiveKV(GIB, offset=10)]
        refs.append(weakref.ref(cache[0]))
        entry = sb.SessionBankEntry(
            token_ids=(100 + idx, 1, 2),
            token_hash=f"h-{idx}",
            model_path=str(RUNTIME.model_path),
            mtp_enabled=True,
            hidden_variant=None,
            cache_snapshot=CacheSnapshot(states=(), meta_states=()),
            logits=None,
            hidden=None,
            cache_ref=cache,
            live_ref_only=True,
            lease_pinned_nbytes=GIB,
            session_id="sess-cap",
            last_access_s=float(idx + 1),
            created_at_s=float(idx + 1),
        )
        bank._entries[entry.token_ids] = entry
        leases.append(entry)
        del cache

    bank._enforce_session_entry_retention(
        "sess-cap", protected_tokens=leases[0].token_ids
    )
    assert len(bank) == 2
    assert leases[0].token_ids in bank._entries  # protected_tokens kept even though oldest
    assert leases[2].token_ids in bank._entries  # newest kept
    assert leases[1].token_ids not in bank._entries
    assert leases[1].cache_ref is None
    assert _released(refs[1])
    assert bank.eviction_log[-1]["reason"] == "session_entry_retention"


# --------------------------------------------------------------------------
# Fix 2: anon-* 60s active pin TTL, shrink_to_bytes fallback & clear_cache
# --------------------------------------------------------------------------


def test_anon_active_pin_ttl_defaults_to_60s_and_env_override(monkeypatch):
    monkeypatch.delenv("MTPLX_ANON_ACTIVE_SESSION_PIN_TTL_S", raising=False)
    monkeypatch.delenv("MTPLX_SESSION_BANK_ACTIVE_PIN_TTL_S", raising=False)
    bank = SessionBank(max_entries=8, max_bytes=16 * GIB, per_session_max_bytes=8 * GIB)
    assert bank.active_pin_ttl_s == DEFAULT_ACTIVE_SESSION_PIN_TTL_S == 600.0
    assert bank.anon_active_pin_ttl_s == DEFAULT_ANON_ACTIVE_SESSION_PIN_TTL_S == 60.0
    assert bank.to_dict()["anon_active_pin_ttl_s"] == 60.0

    bank._touch_session("named-sess")
    bank._touch_session("anon-ephemeral")
    assert {"named-sess", "anon-ephemeral"} <= bank._active_session_ids()

    # After 65 s, anon-* expires while named stays pinned for 600 s.
    bank._session_last_active["named-sess"] -= 65.0
    bank._session_last_active["anon-ephemeral"] -= 65.0
    active = bank._active_session_ids()
    assert "named-sess" in active
    assert "anon-ephemeral" not in active

    monkeypatch.setenv("MTPLX_ANON_ACTIVE_SESSION_PIN_TTL_S", "15")
    custom = SessionBank(max_entries=8, max_bytes=16 * GIB, per_session_max_bytes=8 * GIB)
    assert custom.anon_active_pin_ttl_s == 15.0
    custom._touch_session("anon-short")
    custom._session_last_active["anon-short"] -= 20.0
    assert "anon-short" not in custom._active_session_ids()


def test_shrink_to_bytes_deprioritizes_anon_and_unsticks_protect_active():
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=2 * GIB)
    named, _ = _put_lease(bank, [1, 1, 1], session_id="named-main", nbytes=3 * GIB)
    anon_old, c_old = _put_lease(bank, [2, 2, 2], session_id="anon-old", nbytes=3 * GIB)
    anon_new, _ = _put_lease(bank, [3, 3, 3], session_id="anon-new", nbytes=3 * GIB)
    anon_keep, _ = _put_lease(bank, [4, 4, 4], session_id="anon-keep", nbytes=3 * GIB)
    ref_old = weakref.ref(c_old[0])
    del c_old

    # Make named the oldest by last_access_s: anon-* must still go first.
    named.last_access_s = 1.0
    anon_old.last_access_s = 10.0
    anon_new.last_access_s = 20.0
    anon_keep.last_access_s = 5.0

    # protect_active=True with all sessions active: must fall back to oldest
    # non-protected anon-* entries instead of stalling with 12 GiB stuck in RAM.
    evicted = bank.shrink_to_bytes(
        6 * GIB,
        reason="dynamic_ceiling",
        protect_active=True,
        protect_session_ids={"anon-keep"},
    )
    assert evicted == 2
    assert {e.session_id for e in bank._entries.values()} == {"named-main", "anon-keep"}
    assert _released(ref_old)

    # With only named-main and keep_sessions remaining, protect_active=True
    # refuses to touch named-main.
    assert (
        bank.shrink_to_bytes(
            0,
            reason="dynamic_ceiling",
            protect_active=True,
            protect_session_ids={"anon-keep"},
        )
        == 0
    )
    assert {e.session_id for e in bank._entries.values()} == {"named-main", "anon-keep"}

    # Under non-protect_active real pressure, active anon-* still evicts ahead
    # of an older active named session.
    evicted2 = bank.shrink_to_bytes(3 * GIB, reason="memory_pressure", protect_active=False)
    assert evicted2 == 1
    assert {e.session_id for e in bank._entries.values()} == {"named-main"}


def test_shrink_to_bytes_prefill_admission_preserves_active_anon_for_write_out():
    bank = SessionBank(max_entries=16, max_bytes=64 * GIB, per_session_max_bytes=2 * GIB)
    _put_lease(bank, [5, 5, 5], session_id="anon-active", nbytes=3 * GIB)
    assert (
        bank.shrink_to_bytes(0, reason="prefill_admission", protect_active=True) == 0
    )
    assert len(bank) == 1


def test_live_ref_eviction_calls_mlx_clear_cache_above_threshold(monkeypatch):
    calls: list[int] = []
    cache_mem = {"bytes": 512 * MIB}
    monkeypatch.setattr(mx, "get_cache_memory", lambda: cache_mem["bytes"])
    monkeypatch.setattr(mx, "clear_cache", lambda: calls.append(1))
    metal = getattr(mx, "metal", None)
    if metal is not None and hasattr(metal, "is_available"):
        monkeypatch.setattr(metal, "is_available", lambda: True)

    # Below 256 MiB threshold -> no clear_cache call.
    bank_small = SessionBank(
        max_entries=8, max_bytes=4 * GIB, per_session_max_bytes=64 * MIB
    )
    _put_lease(
        bank_small,
        [1, 2, 3],
        session_id="anon-small",
        nbytes=EVICT_LIVE_REF_CLEAR_CACHE_MIN_BYTES - MIB,
    )
    assert bank_small.shrink_to_bytes(0) == 1
    assert calls == []

    # >= 256 MiB but MLX cache_memory == 0 (CPU/mock test) -> skipped cleanly.
    cache_mem["bytes"] = 0
    bank_zero = SessionBank(
        max_entries=8, max_bytes=8 * GIB, per_session_max_bytes=64 * MIB
    )
    _put_lease(bank_zero, [1, 2, 3], session_id="anon-big", nbytes=512 * MIB)
    assert bank_zero.shrink_to_bytes(0) == 1
    assert calls == []

    # >= 256 MiB with active MLX cache_memory > 0 -> called for shrink_to_bytes
    # and _evict_if_needed.
    cache_mem["bytes"] = 512 * MIB
    bank = SessionBank(
        max_entries=8, max_bytes=1 * GIB, per_session_max_bytes=64 * MIB
    )
    _put_lease(bank, [1, 2, 3], session_id="anon-a", nbytes=512 * MIB)
    assert bank.shrink_to_bytes(0) == 1
    assert len(calls) == 1

    # A newer state takes over from an older one, under the same tokens or in the
    # same chat: the allocator keeps those rows for the next turn.
    _put_lease(bank, [10, 11, 12], session_id="anon-s1", nbytes=512 * MIB)
    _put_lease(bank, [10, 11, 12, 13], session_id="anon-s2", nbytes=512 * MIB)
    _put_lease(bank, [10, 11, 14, 15], session_id="anon-s2", nbytes=512 * MIB)
    assert [e.token_ids for e in bank._entries.values()] == [(10, 11, 14, 15)]
    assert len(calls) == 1

    # _evict_if_needed freeing >= 256 MiB live-ref lease:
    _put_lease(bank, [20, 21, 22], session_id="anon-b1", nbytes=768 * MIB)
    assert len(calls) == 2


# --------------------------------------------------------------------------
# Fix 3: held_nbytes quota check, interrupted spill resume, lease_advanced
# --------------------------------------------------------------------------


def test_run_live_ref_spill_uses_held_nbytes_for_one_copy_quota_checks(
    tmp_path, monkeypatch
):
    # Hourly write budget smaller than the one-copy lease's held_nbytes:
    # previously nbytes=0 bypassed _admit_hourly completely!
    kv = _RealBlockKV(seq_len=512, heads=2, dim=16, seed=11, one_copy=True)
    assert kv.nbytes > 1024
    monkeypatch.setenv("MTPLX_SSD_WRITE_BUDGET_PER_HOUR", "128")
    cold = SessionBankColdTier(
        base_dir=tmp_path / "quota", mode="on", min_prefix_tokens=2, block_size=256
    )
    try:
        seen_nbytes: list[int] = []
        orig_spill = cold.spill_entry

        def spy_spill(entry, **kwargs):
            seen_nbytes.append(int(getattr(entry, "nbytes", -1)))
            return orig_spill(entry, **kwargs)

        cold.spill_entry = spy_spill  # type: ignore[assignment]
        jobs = []
        bank = SessionBank(
            max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
        )
        bank.cold_enqueue_dispatch = jobs.append

        entry = bank.put(
            runtime=RUNTIME,
            token_ids=list(range(512)),
            cache=[kv],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="s-quota",
            snapshot_epoch=512,
        )
        assert entry is not None and entry.live_ref_only is True
        assert entry.oversized_nbytes == 0
        assert entry.held_nbytes >= kv.nbytes
        assert len(jobs) == 1

        assert jobs[0]() is False
        assert seen_nbytes == [entry.held_nbytes]
        assert cold.stats()["skipped_write_budget"] == 1
        assert cold.stats().get("spill_writes_completed", 0) == 0
    finally:
        cold.close()


def test_interrupted_spill_fast_resumes_existing_blobs_and_recovers_missing_blob(
    tmp_path,
):
    cold = SessionBankColdTier(
        base_dir=tmp_path / "resume", mode="on", min_prefix_tokens=2, block_size=256
    )
    try:
        kv = _RealBlockKV(seq_len=1024, heads=2, dim=16, seed=42, one_copy=True)
        logits = mx.arange(16, dtype=mx.float32).reshape(1, 16)
        hidden = mx.ones((1, 8), dtype=mx.bfloat16)
        bank = SessionBank(max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)
        entry = bank.put(
            runtime=RUNTIME,
            token_ids=list(range(1024)),
            cache=[kv],
            logits=logits,
            hidden=hidden,
            keep_live_ref=True,
            session_id="s-resume",
            template_hash="tpl-r",
            policy_fingerprint="pol-r",
            snapshot_epoch=1024,
        )
        assert entry is not None and entry.live_ref_only is True
        from mtplx.cache_state import snapshot_cache_lazy_hybrid

        view = sb.replace(
            entry,
            cache_snapshot=snapshot_cache_lazy_hybrid(entry.cache_ref),
            nbytes=entry.held_nbytes,
            live_ref_only=False,
            cache_ref=None,
            mtp_history_cache_ref=None,
        )

        # Attempt 1: interrupt after 3 blobs hit disk.
        written_attempt1: list[str] = []
        orig_write_blob = cold._write_blob

        def write_spy_1(digest: str, raw: bytes) -> bool:
            res = orig_write_blob(digest, raw)
            written_attempt1.append(digest)
            return res

        cold._write_blob = write_spy_1  # type: ignore[assignment]
        cold.foreground_busy = lambda: len(written_attempt1) >= 3
        with pytest.raises(ColdEncodeInterrupted):
            cold.spill_entry(view, capabilities=["ar_insert"], raise_on_yield=True)
        assert len(written_attempt1) == 3
        assert cold.stats()["encode_yields_foreground"] == 1
        assert cold.stats().get("spill_writes_completed", 0) == 0
        assert (
            cold.lookup(
                list(range(1024)),
                model_path=str(RUNTIME.model_path),
                mtp_enabled=True,
                template_hash="tpl-r",
                policy_fingerprint="pol-r",
            )
            is None
        )

        # Delete 1 of the 3 blobs to also verify self-healing if orphan cleanup
        # removed a blob between preemption and retry; the other 2 must fast-resume.
        deleted_digest = written_attempt1[0]
        resumed_expected = set(written_attempt1[1:])
        cold._blob_path(deleted_digest).unlink()

        # Attempt 2: foreground clears; already-flushed blobs are NOT rewritten!
        written_attempt2: list[str] = []

        def write_spy_2(digest: str, raw: bytes) -> bool:
            written_attempt2.append(digest)
            return orig_write_blob(digest, raw)

        cold._write_blob = write_spy_2  # type: ignore[assignment]
        cold.foreground_busy = lambda: False
        assert cold.spill_entry(view, capabilities=["ar_insert"], raise_on_yield=True) is True

        # The 2 surviving blobs were skipped without calling _write_blob; the
        # deleted blob was cleanly re-materialized and written.
        assert resumed_expected.isdisjoint(set(written_attempt2))
        assert deleted_digest in written_attempt2

        stats = cold.stats()
        assert stats["spill_writes_completed"] == 1
        assert stats["spill_resumed_blobs"] == 2
        assert stats["spill_resumed_bytes"] > 0

        # Restored tensors are bit-identical to the original KV/logits/hidden.
        record = cold.lookup(
            list(range(1024)),
            model_path=str(RUNTIME.model_path),
            mtp_enabled=True,
            template_hash="tpl-r",
            policy_fingerprint="pol-r",
        )
        assert record is not None
        (rk, rv) = record.cache_snapshot.states[0]
        assert _bits_equal(rk, kv.state[0])
        assert _bits_equal(rv, kv.state[1])
        assert _bits_equal(record.logits, logits)
        assert _bits_equal(record.hidden, hidden)
    finally:
        cold.close()


def test_prompt_spill_lease_advanced_then_generation_final_spills_fresh(tmp_path):
    cold = SessionBankColdTier(
        base_dir=tmp_path / "advance", mode="on", min_prefix_tokens=2, block_size=256
    )
    try:
        jobs = []
        bank = SessionBank(
            max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
        )
        bank.cold_enqueue_dispatch = jobs.append

        kv = _RealBlockKV(seq_len=16, heads=1, dim=8, seed=7, one_copy=True)
        kv.offset = 12
        # Step 1: pre-decode prompt-prefix put on a hybrid cache WITHOUT a
        # prompt-end recurrent anchor schedules gen=1.
        prompt_entry = bank.put(
            runtime=RUNTIME,
            token_ids=list(range(12)),
            cache=[kv, _RecurrentLayer()],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=None,
            keep_live_ref=True,
            session_id="sess-adv",
            template_hash="tpl-a",
            policy_fingerprint="pol-a",
            snapshot_epoch=12,
        )
        assert prompt_entry is not None and prompt_entry.live_ref_only is True
        assert len(jobs) == 1
        gen_after_prompt = bank.persistence_generation("ssd_cold:sess-adv")
        assert gen_after_prompt == 1

        # Step 2: decode advances the live cache in place (+4 tokens) without
        # a prompt-end recurrent anchor -> fails closed with ssd_spill_lease_advanced.
        kv.offset = 16
        assert jobs[0]() is False
        assert bank.eviction_log[-1]["reason"] == "ssd_spill_lease_advanced"
        assert cold.stats().get("spill_writes_completed", 0) == 0

        # Step 3: generation-final commit schedules a fresh spill with bumped gen.
        final_entry = bank.put(
            runtime=RUNTIME,
            token_ids=list(range(16)),
            cache=[kv, _RecurrentLayer()],
            logits=mx.full((1, 8), 2.0, dtype=mx.float16),
            hidden=None,
            keep_live_ref=True,
            session_id="sess-adv",
            template_hash="tpl-a",
            policy_fingerprint="pol-a",
            snapshot_epoch=16,
        )
        assert final_entry is not None and final_entry.live_ref_only is True
        assert len(jobs) == 2
        assert bank.persistence_generation("ssd_cold:sess-adv") == gen_after_prompt + 1

        assert jobs[1]() is True
        assert final_entry.cold_encode_completed_at is not None
        assert cold.stats()["spill_writes_completed"] == 1
        assert cold.is_published(final_entry)
    finally:
        cold.close()


def test_advanced_prompt_lease_rewinds_lazily_and_spills_without_mutating_live_cache(
    tmp_path,
):
    from mlx_lm.models.cache import ArraysCache

    from mtplx.cache_state import snapshot_untrimmable_cache
    from mtplx.models.qwen4_exp import QSACache

    # --- Case 1: Attention-only prompt lease advanced by 7 tokens (e.g. _StopSequenceHit) ---
    cold_attn = SessionBankColdTier(
        base_dir=tmp_path / "adv-attn", mode="on", min_prefix_tokens=2, block_size=256
    )
    try:
        jobs = []
        bank = SessionBank(
            max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold_attn
        )
        bank.cold_enqueue_dispatch = jobs.append

        kv = _RealBlockKV(seq_len=39, heads=2, dim=16, seed=21, one_copy=True)
        full_k_before = mx.array(kv.state[0])
        full_v_before = mx.array(kv.state[1])
        prompt_k_expected = mx.array(kv.state[0][:, :, :32, :])
        prompt_v_expected = mx.array(kv.state[1][:, :, :32, :])
        mx.eval(full_k_before, full_v_before, prompt_k_expected, prompt_v_expected)

        kv.offset = 32
        kv.meta_state = {"offset": 32}
        prompt_entry = bank.put(
            runtime=RUNTIME,
            token_ids=list(range(32)),
            cache=[kv],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-stop-attn",
            template_hash="tpl-s",
            policy_fingerprint="pol-s",
            snapshot_epoch=32,
        )
        assert prompt_entry is not None and prompt_entry.live_ref_only is True
        assert prompt_entry.lease_kv_offset == 32
        assert len(jobs) == 1

        # Decode 7 tokens into live cache, then exit via _StopSequenceHit (no final put).
        kv.offset = 39
        kv.meta_state = {"offset": 39}

        assert jobs[0]() is True
        assert prompt_entry.cold_encode_completed_at is not None
        assert cold_attn.is_published(prompt_entry)
        # Live cache must NOT be mutated in place.
        assert kv.offset == 39
        assert kv.meta_state == {"offset": 39}
        assert _bits_equal(kv.state[0], full_k_before)
        assert _bits_equal(kv.state[1], full_v_before)

        # SSD restore yields the exact 32-token prompt prefix state.
        record = cold_attn.lookup(
            list(range(32)),
            model_path=str(RUNTIME.model_path),
            mtp_enabled=True,
            template_hash="tpl-s",
            policy_fingerprint="pol-s",
        )
        assert record is not None
        rk, rv = record.cache_snapshot.states[0]
        assert tuple(rk.shape) == (1, 2, 32, 16)
        assert tuple(rv.shape) == (1, 2, 32, 16)
        assert _bits_equal(rk, prompt_k_expected)
        assert _bits_equal(rv, prompt_v_expected)
        assert record.cache_snapshot.meta_states[0] == {"offset": 32}
    finally:
        cold_attn.close()

    # --- Case 2: Hybrid recurrent (GDN + QSA) prompt lease + MTP history advanced by 7 tokens ---
    cold_hybrid = SessionBankColdTier(
        base_dir=tmp_path / "adv-hybrid", mode="on", min_prefix_tokens=2, block_size=256
    )
    try:
        def _make_qsa(offset: int, cap: int, seed: int) -> QSACache:
            mx.random.seed(seed)
            q = QSACache(4)
            q.kv.keys = mx.random.normal((1, 2, cap, 16)).astype(mx.bfloat16)
            q.kv.values = mx.random.normal((1, 2, cap, 16)).astype(mx.bfloat16)
            q.kv.offset = offset
            q.raw_keys = mx.random.normal((1, cap, 8)).astype(mx.bfloat16)
            q.pooled = mx.random.normal((1, cap // 4, 8)).astype(mx.bfloat16)
            q.pooled_len = offset // 4
            mx.eval(q.kv.keys, q.kv.values, q.raw_keys, q.pooled)
            return q

        def _make_rec(seed: int) -> ArraysCache:
            mx.random.seed(seed)
            rec = ArraysCache(size=2)
            rec[0] = mx.random.normal((1, 3, 8)).astype(mx.bfloat16)
            rec[1] = mx.random.normal((1, 2, 4, 4)).astype(mx.float32)
            mx.eval(*rec.cache)
            return rec

        trunk = [_make_rec(101), _make_qsa(32, 64, 102)]
        mtp = [_make_qsa(31, 64, 103)]
        prompt_anchor_snap = snapshot_untrimmable_cache(trunk)
        prompt_hidden = mx.ones((1, 1, 8), dtype=mx.bfloat16)
        # Capture exact expected state at prompt end (32 / 31 tokens).
        exp_rec0 = mx.array(trunk[0][0])
        exp_rec1 = mx.array(trunk[0][1])
        exp_k, exp_v, exp_raw, exp_pooled = [mx.array(x) for x in trunk[1].state]
        exp_mk, exp_mv, exp_mraw, exp_mpooled = [mx.array(x) for x in mtp[0].state]
        mx.eval(
            exp_rec0, exp_rec1, exp_k, exp_v, exp_raw, exp_pooled,
            exp_mk, exp_mv, exp_mraw, exp_mpooled,
        )

        hybrid_rt = SimpleNamespace(
            model_path=Path("models/hybrid-example"),
            mtp_enabled=True,
            make_cache=lambda: [ArraysCache(size=2), QSACache(4)],
            make_mtp_cache=lambda: [QSACache(4)],
        )
        jobs = []
        bank = SessionBank(
            max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold_hybrid
        )
        bank.cold_enqueue_dispatch = jobs.append

        prompt_entry = bank.put(
            runtime=hybrid_rt,
            token_ids=list(range(32)),
            cache=trunk,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=prompt_hidden,
            keep_live_ref=True,
            session_id="sess-stop-hybrid",
            template_hash="tpl-h",
            policy_fingerprint="pol-h",
            mtp_history_policy="committed",
            mtp_history_cache_ref=mtp,
            gdn_boundaries=[(32, prompt_anchor_snap, prompt_hidden)],
            snapshot_epoch=32,
            mtp_snapshot_epoch=32,
        )
        assert prompt_entry is not None and prompt_entry.live_ref_only is True
        assert prompt_entry.lease_kv_offset == 32
        assert prompt_entry.lease_mtp_offset == 31
        assert len(jobs) == 1

        # Advance trunk (+7 -> 39) and MTP (+7 -> 38) and mutate live recurrent state.
        mx.random.seed(202)
        new_rows = mx.random.normal((1, 2, 7, 16)).astype(mx.bfloat16)
        trunk[1].kv.update_and_fetch(new_rows, new_rows)
        trunk[1].raw_keys[:, 32:39, :] = mx.full((1, 7, 8), 3.0, dtype=mx.bfloat16)
        trunk[1].pooled[:, 8:9, :] = mx.full((1, 1, 8), 4.0, dtype=mx.bfloat16)
        trunk[1].pooled_len = 9
        trunk[0][0] = mx.full((1, 3, 8), 9.0, dtype=mx.bfloat16)
        trunk[0][1] = mx.full((1, 2, 4, 4), 9.0, dtype=mx.float32)
        mtp[0].kv.update_and_fetch(new_rows, new_rows)
        mtp[0].raw_keys[:, 31:38, :] = mx.full((1, 7, 8), 5.0, dtype=mx.bfloat16)
        mtp[0].pooled[:, 7:9, :] = mx.full((1, 2, 8), 6.0, dtype=mx.bfloat16)
        mtp[0].pooled_len = 9
        mx.eval(
            trunk[0][0], trunk[0][1], trunk[1].kv.keys, trunk[1].kv.values,
            trunk[1].raw_keys, trunk[1].pooled, mtp[0].kv.keys, mtp[0].kv.values,
            mtp[0].raw_keys, mtp[0].pooled,
        )
        post_rec0 = mx.array(trunk[0][0])
        mx.eval(post_rec0)

        assert jobs[0]() is True
        assert cold_hybrid.is_published(prompt_entry)
        # Live caches must stay completely unmutated.
        assert trunk[1].offset == 39
        assert mtp[0].offset == 38
        assert _bits_equal(trunk[0][0], post_rec0)

        # Evict RAM and restore cleanly from SSD into fresh runtime caches.
        bank.clear()
        restored = bank.restore(
            hybrid_rt,
            list(range(32)),
            mode="clone",
            session_id="sess-stop-hybrid",
            template_hash="tpl-h",
            policy_fingerprint="pol-h",
            mtp_history_policy="committed",
        )
        assert restored is not None
        assert restored.ssd_cache_hit is True
        assert _bits_equal(restored.cache[0][0], exp_rec0)
        assert _bits_equal(restored.cache[0][1], exp_rec1)
        assert restored.cache[1].offset == 32
        rk, rv, rraw, rpooled = restored.cache[1].state
        assert _bits_equal(rk, exp_k)
        assert _bits_equal(rv, exp_v)
        assert _bits_equal(rraw, exp_raw)
        assert _bits_equal(rpooled, exp_pooled)
        assert restored.mtp_history_cache is not None
        assert restored.mtp_history_cache[0].offset == 31
        rmk, rmv, rmraw, rmpooled = restored.mtp_history_cache[0].state
        assert _bits_equal(rmk, exp_mk)
        assert _bits_equal(rmv, exp_mv)
        assert _bits_equal(rmraw, exp_mraw)
        assert _bits_equal(rmpooled, exp_mpooled)
    finally:
        cold_hybrid.close()


def test_write_out_before_release_spills_advanced_prompt_lease(tmp_path):
    cold = SessionBankColdTier(
        base_dir=tmp_path / "release-adv", mode="on", min_prefix_tokens=2, block_size=256
    )
    # Idle lane is blocked by foreground traffic; only write_out_before_release can save it.
    cold.foreground_busy = lambda: True
    try:
        pending: dict[str, object] = {}
        bank = SessionBank(
            max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
        )
        bank.cold_enqueue_dispatch = lambda job: pending.__setitem__(job.coalesce_key, job)
        bank.cold_enqueue_cancel = lambda key: 1 if pending.pop(key, None) is not None else 0

        kv = _RealBlockKV(seq_len=39, heads=2, dim=16, seed=33, one_copy=True)
        expected_k = mx.array(kv.state[0][:, :, :32, :])
        expected_v = mx.array(kv.state[1][:, :, :32, :])
        mx.eval(expected_k, expected_v)
        kv.offset = 32
        kv.meta_state = {"offset": 32}

        entry = bank.put(
            runtime=RUNTIME,
            token_ids=list(range(32)),
            cache=[kv],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-classifier",
            template_hash="tpl-c",
            policy_fingerprint="pol-c",
            snapshot_epoch=32,
        )
        assert entry is not None and entry.live_ref_only is True
        assert "ssd_cold:sess-classifier" in pending
        # Simulate 7-token stop-string decode advancing the live cache.
        kv.offset = 39
        kv.meta_state = {"offset": 39}

        receipt = bank.release_sessions(
            None, keep_session_ids={"incoming"}, write_out_before_release=True
        )
        assert receipt["written_out_entries"] == 1
        assert not bank.has_session_entries("sess-classifier")
        assert cold.is_published(entry)
        assert kv.offset == 39

        record = cold.lookup(
            list(range(32)),
            model_path=str(RUNTIME.model_path),
            mtp_enabled=True,
            template_hash="tpl-c",
            policy_fingerprint="pol-c",
        )
        assert record is not None
        rk, rv = record.cache_snapshot.states[0]
        assert tuple(rk.shape) == (1, 2, 32, 16)
        assert _bits_equal(rk, expected_k)
        assert _bits_equal(rv, expected_v)
    finally:
        cold.close()


def test_cross_turn_extending_session_resumes_shared_prefix_blocks_after_interrupt(
    tmp_path,
):
    from mtplx.cache_state import snapshot_cache_lazy_hybrid

    cold = SessionBankColdTier(
        base_dir=tmp_path / "cross-turn", mode="on", min_prefix_tokens=2, block_size=256
    )
    try:
        # Build a 1536-token KV sequence; Turn 1 holds [0:1024], Turn 2 extends to [0:1536].
        full_kv = _RealBlockKV(seq_len=1536, heads=2, dim=16, seed=77, one_copy=True)
        full_k, full_v = full_kv.state

        kv_t1 = _RealBlockKV(seq_len=1024, heads=2, dim=16, seed=1, one_copy=True)
        kv_t1.state = (mx.array(full_k[:, :, :1024, :]), mx.array(full_v[:, :, :1024, :]))
        kv_t1.offset = 1024
        kv_t1.meta_state = {"offset": 1024}
        mx.eval(kv_t1.state[0], kv_t1.state[1])

        bank = SessionBank(max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)
        t1_tokens = list(range(1024))
        t1_boundary = [(512, CacheSnapshot(states=(None,), meta_states=(None,)), None)]
        entry_t1 = bank.put(
            runtime=RUNTIME,
            token_ids=t1_tokens,
            cache=[kv_t1],
            logits=mx.ones((1, 16), dtype=mx.float32),
            hidden=mx.ones((1, 8), dtype=mx.bfloat16),
            keep_live_ref=True,
            session_id="sess-coding",
            template_hash="tpl-x",
            policy_fingerprint="pol-x",
            gdn_boundaries=t1_boundary,
            snapshot_epoch=1024,
        )
        assert entry_t1 is not None
        view_t1 = sb.replace(
            entry_t1,
            cache_snapshot=snapshot_cache_lazy_hybrid(entry_t1.cache_ref),
            nbytes=entry_t1.held_nbytes,
            live_ref_only=False,
            cache_ref=None,
            mtp_history_cache_ref=None,
            created_at_s=1000.0,
        )

        # Turn 1 writes 3 prefix blocks to disk before foreground interrupts it.
        written_t1: list[str] = []
        orig_write_blob = cold._write_blob

        def spy_write_1(digest: str, raw: bytes) -> bool:
            res = orig_write_blob(digest, raw)
            written_t1.append(digest)
            return res

        cold._write_blob = spy_write_1  # type: ignore[assignment]
        cold.foreground_busy = lambda: len(written_t1) >= 3
        with pytest.raises(ColdEncodeInterrupted):
            cold.spill_entry(view_t1, capabilities=["ar_insert"], raise_on_yield=True)
        assert len(written_t1) == 3
        assert cold.stats().get("spill_writes_completed", 0) == 0

        # Turn 2 extends Turn 1 to 1536 tokens -> new entry_id, new created_at_s,
        # new boundaries list!
        t2_tokens = list(range(1536))
        t2_boundaries = [
            (512, CacheSnapshot(states=(None,), meta_states=(None,)), None),
            (1280, CacheSnapshot(states=(None,), meta_states=(None,)), None),
        ]
        entry_t2 = bank.put(
            runtime=RUNTIME,
            token_ids=t2_tokens,
            cache=[full_kv],
            logits=mx.full((1, 16), 2.0, dtype=mx.float32),
            hidden=mx.full((1, 8), 2.0, dtype=mx.bfloat16),
            keep_live_ref=True,
            session_id="sess-coding",
            template_hash="tpl-x",
            policy_fingerprint="pol-x",
            gdn_boundaries=t2_boundaries,
            snapshot_epoch=1536,
        )
        assert entry_t2 is not None
        assert cold.entry_id_for(entry_t2) != cold.entry_id_for(entry_t1)
        view_t2 = sb.replace(
            entry_t2,
            cache_snapshot=snapshot_cache_lazy_hybrid(entry_t2.cache_ref),
            nbytes=entry_t2.held_nbytes,
            live_ref_only=False,
            cache_ref=None,
            mtp_history_cache_ref=None,
            created_at_s=2000.0,
        )

        written_t2: list[str] = []

        def spy_write_2(digest: str, raw: bytes) -> bool:
            written_t2.append(digest)
            return orig_write_blob(digest, raw)

        cold._write_blob = spy_write_2  # type: ignore[assignment]
        cold.foreground_busy = lambda: False
        assert cold.spill_entry(view_t2, capabilities=["ar_insert"], raise_on_yield=True) is True

        # The 3 shared prefix blocks from Turn 1 were resumed without re-writing!
        assert set(written_t1).isdisjoint(set(written_t2))
        stats = cold.stats()
        assert stats["spill_writes_completed"] == 1
        assert stats["spill_resumed_blobs"] == 3
        assert stats["spill_resumed_bytes"] > 0

        # Restored Turn 2 entry is valid and bit-identical across all 1536 tokens.
        record = cold.lookup(
            t2_tokens,
            model_path=str(RUNTIME.model_path),
            mtp_enabled=True,
            template_hash="tpl-x",
            policy_fingerprint="pol-x",
        )
        assert record is not None
        rk, rv = record.cache_snapshot.states[0]
        assert _bits_equal(rk, full_k)
        assert _bits_equal(rv, full_v)

        # Divergent prefix (mutated token 0) must NEVER falsely reuse cached blocks.
        div_kv = _RealBlockKV(seq_len=1536, heads=2, dim=16, seed=99, one_copy=True)
        div_tokens = [999_999, *t2_tokens[1:]]
        entry_div = bank.put(
            runtime=RUNTIME,
            token_ids=div_tokens,
            cache=[div_kv],
            logits=mx.full((1, 16), 3.0, dtype=mx.float32),
            hidden=mx.full((1, 8), 3.0, dtype=mx.bfloat16),
            keep_live_ref=True,
            session_id="sess-divergent",
            template_hash="tpl-x",
            policy_fingerprint="pol-x",
            snapshot_epoch=1536,
        )
        assert entry_div is not None
        view_div = sb.replace(
            entry_div,
            cache_snapshot=snapshot_cache_lazy_hybrid(entry_div.cache_ref),
            nbytes=entry_div.held_nbytes,
            live_ref_only=False,
            cache_ref=None,
            mtp_history_cache_ref=None,
            created_at_s=3000.0,
        )
        assert cold.spill_entry(view_div, capabilities=["ar_insert"], raise_on_yield=True) is True
        assert cold.stats()["spill_resumed_blobs"] == 3  # zero false resumes
        div_record = cold.lookup(
            div_tokens,
            model_path=str(RUNTIME.model_path),
            mtp_enabled=True,
            template_hash="tpl-x",
            policy_fingerprint="pol-x",
        )
        assert div_record is not None
        drk, drv = div_record.cache_snapshot.states[0]
        assert _bits_equal(drk, div_kv.state[0])
        assert _bits_equal(drv, div_kv.state[1])
    finally:
        cold.close()


# --------------------------------------------------------------------------
# Fix 4: Dead-model-path & foreign hits==0 SSD eviction priority
# --------------------------------------------------------------------------


def _seed_cold_entry(
    tier: SessionBankColdTier,
    name: str,
    *,
    model_path: str,
    age_days: float,
    hits: int = 0,
) -> None:
    raw = f"{name}-payload".encode() * 128
    digest = hashlib.sha256(raw).hexdigest()
    entry = SimpleNamespace(
        token_ids=(1, 2, 3),
        nbytes=len(raw),
        model_path=model_path,
        mtp_enabled=False,
        draft_head_identity="draft-a",
        policy_fingerprint="template=tpl-a;draft_head=draft-a",
        snapshot_epoch=0,
        session_id=name,
    )
    metadata = tier._metadata_for_entry(entry, capabilities=(), payload_nbytes=len(raw))
    metadata["entry_id"] = name
    metadata["entry_dir"] = f"entries/{name[:2]}/{name}"
    directory = tier.base_dir / metadata["entry_dir"]
    directory.mkdir(parents=True)
    tier._write_blob(digest, raw)
    (directory / "payload.json").write_text(
        json.dumps({"tensor_blobs": {digest: {"sha256": digest}}}), encoding="utf-8"
    )
    tier._insert_manifest(metadata)
    with tier._connect() as conn:
        conn.execute(
            "UPDATE entries SET last_access_s = ?, hits = ? WHERE entry_id = ?",
            (time.time() - age_days * DAY_S, int(hits), name),
        )
    tier._invalidate_disk_usage_cache()


def _cold_entry_ids(tier: SessionBankColdTier) -> set[str]:
    with tier._connect() as conn:
        return {str(r[0]) for r in conn.execute("SELECT entry_id FROM entries")}


def _cold_entry_bytes(tier: SessionBankColdTier, name: str) -> int:
    with tier._connect() as conn:
        row = conn.execute(
            "SELECT physical_nbytes FROM entries WHERE entry_id = ?", (name,)
        ).fetchone()
    return int(row[0])


def test_ssd_eviction_order_dead_model_path_then_zero_hit_foreign_then_used_foreign_then_own(
    tmp_path,
):
    own_dir = tmp_path / "models" / "active-model"
    other_zero_dir = tmp_path / "models" / "other-zero"
    other_used_dir = tmp_path / "models" / "other-used"
    dead_dir = tmp_path / "outputs" / "deleted-exp" / "Bare-v6"
    for d in (own_dir, other_zero_dir, other_used_dir):
        d.mkdir(parents=True)
    assert not dead_dir.exists()

    identity = ServerIdentity(
        model_path=str(own_dir),
        draft_head_identity="draft-a",
        fingerprint_components={"template": "tpl-a", "draft_head": "draft-a"},
    )
    tier = SessionBankColdTier(
        base_dir=tmp_path / "ssd-prio",
        mode="on",
        server_identity=lambda: identity,
    )
    try:
        # Deliberately make higher-priority victims NEWER than lower-priority ones.
        _seed_cold_entry(tier, "own-old", model_path=str(own_dir), age_days=10, hits=0)
        _seed_cold_entry(tier, "frn-used", model_path=str(other_used_dir), age_days=5, hits=3)
        _seed_cold_entry(tier, "frn-zero", model_path=str(other_zero_dir), age_days=2, hits=0)
        _seed_cold_entry(tier, "dead-path", model_path=str(dead_dir), age_days=0.1, hits=5)
        _seed_cold_entry(tier, "own-new", model_path=str(own_dir), age_days=0.05, hits=1)

        # 1st eviction must take dead-path first despite being newest with hits=5.
        cap = tier._current_bytes() - _cold_entry_bytes(tier, "dead-path")
        assert tier._evict_until_room(0, cap_bytes=cap) is True
        assert _cold_entry_ids(tier) == {"own-old", "frn-used", "frn-zero", "own-new"}

        # 2nd eviction must take foreign hits==0 before foreign hits>0 and own-old.
        cap = tier._current_bytes() - _cold_entry_bytes(tier, "frn-zero")
        assert tier._evict_until_room(0, cap_bytes=cap) is True
        assert _cold_entry_ids(tier) == {"own-old", "frn-used", "own-new"}

        # 3rd eviction must take used foreign before own-old.
        cap = tier._current_bytes() - _cold_entry_bytes(tier, "frn-used")
        assert tier._evict_until_room(0, cap_bytes=cap) is True
        assert _cold_entry_ids(tier) == {"own-old", "own-new"}

        # 4th eviction takes oldest own entry, leaving own-new.
        cap = _cold_entry_bytes(tier, "own-new")
        assert tier._evict_until_room(0, cap_bytes=cap) is True
        assert _cold_entry_ids(tier) == {"own-new"}

        stats = tier.stats()
        assert stats["dead_model_path_entries_evicted"] == 1
        assert stats["foreign_entries_evicted"] == 3
        assert stats["entries_evicted"] == 4
    finally:
        tier.close()


def test_dead_model_path_stats_each_unique_model_path_once(tmp_path, monkeypatch):
    own_dir = tmp_path / "models" / "active"
    alive_foreign = tmp_path / "models" / "alive-foreign"
    dead_foreign = tmp_path / "models" / "deleted-foreign"
    own_dir.mkdir(parents=True)
    alive_foreign.mkdir(parents=True)

    identity = ServerIdentity(
        model_path=str(own_dir),
        draft_head_identity="draft-a",
        fingerprint_components={"template": "tpl-a", "draft_head": "draft-a"},
    )
    tier = SessionBankColdTier(
        base_dir=tmp_path / "ssd-stat",
        mode="on",
        server_identity=lambda: identity,
    )
    try:
        for idx in range(5):
            _seed_cold_entry(
                tier, f"dead-{idx}", model_path=str(dead_foreign), age_days=1 + idx
            )
            _seed_cold_entry(
                tier, f"alive-{idx}", model_path=str(alive_foreign), age_days=1 + idx
            )
        with tier._connect() as conn:
            rows = list(
                conn.execute(
                    "SELECT entry_id, model_path, draft_head_identity, policy_fingerprint "
                    "FROM entries"
                ).fetchall()
            )
        foreign_ids = tier._foreign_entry_ids(rows, identity)
        assert len(foreign_ids) == 10

        exists_calls: list[Path] = []
        orig_exists = Path.exists

        def counting_exists(self_path: Path) -> bool:
            exists_calls.append(self_path)
            return orig_exists(self_path)

        monkeypatch.setattr(Path, "exists", counting_exists)
        dead_ids = tier._dead_model_path_entry_ids(
            rows, foreign_ids=foreign_ids, identity=identity
        )
        assert dead_ids == {f"dead-{idx}" for idx in range(5)}
        # Must stat only the 2 unique foreign model_paths, not 10 rows or blobs.
        assert len(exists_calls) == 2
    finally:
        tier.close()


# --------------------------------------------------------------------------
# Astra R2 regressions: MTP next-token 513 key, cache sizing, reconcile race,
# and ragged multi-layer draft lease rejection
# --------------------------------------------------------------------------


def test_mtp_block_spill_cache_includes_next_token_at_block_end(tmp_path: Path):
    """Astra R2 #1: Changing only token 513 (index 512) changes row 511 of
    mtp_history_snapshot; the block spill cache MUST NOT reuse prompt 1's final
    draft block for prompt 2. Also verifies _block_spill_cache_max >= 131_072."""
    cold = SessionBankColdTier(
        base_dir=tmp_path / "cold-mtp-513",
        mode="on",
        max_bytes=1 << 30,
        min_prefix_tokens=512,
        block_size=256,
    )
    try:
        assert cold._block_spill_cache_max >= 131_072
        bank = SessionBank(max_bytes=1 << 30, per_session_max_bytes=1 << 30, cold_tier=cold)

        prompt1 = list(range(100, 612)) + [777_001]  # len=513; token 513 = 777_001
        prompt2 = list(range(100, 612)) + [888_002]  # len=513; ONLY token 513 changed!

        kv1 = _RealBlockKV(seq_len=513, heads=2, dim=16, seed=11, one_copy=True)
        mtp1 = _RealBlockKV(seq_len=512, heads=2, dim=16, seed=21, one_copy=True)
        entry1 = bank.put(
            runtime=RUNTIME,
            token_ids=prompt1,
            cache=[kv1],
            logits=mx.zeros((1, 16), dtype=mx.float32),
            hidden=mx.zeros((1, 8), dtype=mx.bfloat16),
            keep_live_ref=True,
            session_id="mtp-513-a",
            template_hash="tpl-m",
            policy_fingerprint="pol-m",
            mtp_history_cache_ref=[mtp1],
            snapshot_epoch=513,
            mtp_snapshot_epoch=513,
        )
        assert entry1 is not None
        view1 = sb.replace(
            entry1,
            cache_snapshot=sb.snapshot_cache_lazy_hybrid(entry1.cache_ref),
            mtp_history_snapshot=sb.snapshot_cache_lazy_hybrid(entry1.mtp_history_cache_ref),
            nbytes=entry1.held_nbytes,
            live_ref_only=False,
            cache_ref=None,
            mtp_history_cache_ref=None,
            created_at_s=1000.0,
        )
        assert cold.spill_entry(view1, capabilities=["ar_insert"], raise_on_yield=True) is True

        # Prompt 2 has DIFFERENT MTP values in block [256:512] because token 513 changed.
        kv2 = _RealBlockKV(seq_len=513, heads=2, dim=16, seed=11, one_copy=True)
        mtp2 = _RealBlockKV(seq_len=512, heads=2, dim=16, seed=99, one_copy=True)
        # Keep block [0:256] identical, mutate block [256:512] (row 511 depends on token 513).
        mtp2_k = mx.concatenate([mtp1.state[0][:, :, :256, :], mtp2.state[0][:, :, 256:512, :]], axis=2)
        mtp2_v = mx.concatenate([mtp1.state[1][:, :, :256, :], mtp2.state[1][:, :, 256:512, :]], axis=2)
        mx.eval(mtp2_k, mtp2_v)
        mtp2.state = [mtp2_k, mtp2_v]

        entry2 = bank.put(
            runtime=RUNTIME,
            token_ids=prompt2,
            cache=[kv2],
            logits=mx.zeros((1, 16), dtype=mx.float32),
            hidden=mx.zeros((1, 8), dtype=mx.bfloat16),
            keep_live_ref=True,
            session_id="mtp-513-b",
            template_hash="tpl-m",
            policy_fingerprint="pol-m",
            mtp_history_cache_ref=[mtp2],
            snapshot_epoch=513,
            mtp_snapshot_epoch=513,
        )
        assert entry2 is not None
        view2 = sb.replace(
            entry2,
            cache_snapshot=sb.snapshot_cache_lazy_hybrid(entry2.cache_ref),
            mtp_history_snapshot=sb.snapshot_cache_lazy_hybrid(entry2.mtp_history_cache_ref),
            nbytes=entry2.held_nbytes,
            live_ref_only=False,
            cache_ref=None,
            mtp_history_cache_ref=None,
            created_at_s=2000.0,
        )
        assert cold.spill_entry(view2, capabilities=["ar_insert"], raise_on_yield=True) is True

        rec2 = cold.lookup(
            prompt2,
            model_path=str(RUNTIME.model_path),
            mtp_enabled=True,
            template_hash="tpl-m",
            policy_fingerprint="pol-m",
        )
        assert rec2 is not None and rec2.mtp_history_snapshot is not None
        mk2, mv2 = rec2.mtp_history_snapshot.states[0]
        assert _bits_equal(mk2, mtp2_k)
        assert _bits_equal(mv2, mtp2_v)
        assert not _bits_equal(mk2[:, :, 256:512, :], mtp1.state[0][:, :, 256:512, :])
    finally:
        cold.close()


def test_reconcile_read_manifest_samples_generation_before_scan(tmp_path: Path, monkeypatch):
    """Astra R2 #2: A writer committing mid-manifest scan must leave generation_seen
    at the pre-scan generation so refresh_manifest_if_changed() re-reads before deletion."""
    import threading
    from mtplx.cache_bank import reconcile as rec_mod

    gen = [1]
    manifest_reads = [0]

    def fake_manifest_sets(_base_dir):
        manifest_reads[0] += 1
        if manifest_reads[0] == 1:
            # Simulate a concurrent writer committing a new blob while scan runs.
            gen[0] = 2
            return set(), set()
        return {"entry-new"}, {"blob-new"}

    monkeypatch.setattr(rec_mod, "manifest_sets", fake_manifest_sets)
    ctx = rec_mod._Walk(
        base_dir=tmp_path,
        dry_run=False,
        lock=threading.RLock(),
        protected=None,
        manifest_generation=lambda: gen[0],
        on_yield=None,
        should_stop=None,
        yield_every=1000,
        now=1000.0,
    )
    ctx.read_manifest()
    assert ctx.generation_seen == 1  # pre-scan generation, NOT 2!
    assert "blob-new" not in ctx.blob_hashes
    ctx.refresh_manifest_if_changed()
    assert ctx.generation_seen == 2
    assert "blob-new" in ctx.blob_hashes


def test_ragged_multilayer_draft_lease_fails_closed_on_spill():
    """Astra R2 #3: A 39-row draft lease with layer 0 at 39 rows and layer 1 at 38
    rows must fail _mtp_lease_advance_strict and refuse to spill mismatched lengths."""
    bank = SessionBank(max_bytes=1 << 30, per_session_max_bytes=1 << 30)
    spilled: list[object] = []
    bank.cold_tier = SimpleNamespace(spill_entry=lambda view, **kw: spilled.append(view) or True)

    trunk = [_RealBlockKV(seq_len=40, heads=2, dim=16, seed=1, one_copy=True)]
    mtp_l0 = _RealBlockKV(seq_len=39, heads=2, dim=16, seed=2, one_copy=True)
    mtp_l1 = _RealBlockKV(seq_len=39, heads=2, dim=16, seed=3, one_copy=True)
    entry = bank.put(
        runtime=RUNTIME,
        token_ids=list(range(40)),
        cache=trunk,
        logits=mx.zeros((1, 16), dtype=mx.float32),
        hidden=mx.zeros((1, 8), dtype=mx.bfloat16),
        keep_live_ref=True,
        session_id="ragged-draft",
        mtp_history_cache_ref=[mtp_l0, mtp_l1],
        snapshot_epoch=40,
        mtp_snapshot_epoch=40,
    )
    assert entry is not None
    # Corrupt layer 1 to 38 rows while layer 0 stays at 39 rows.
    mtp_l1.offset = 38
    assert sb._mtp_lease_advance_strict(entry) is None
    assert bank.run_live_ref_spill(entry.token_ids, entry.snapshot_epoch) is False
    assert spilled == []
    assert bank.eviction_log[-1]["reason"] == "ssd_spill_lease_advanced"


def test_stock_kvcache_empty_string_meta_state_rewinds_and_ragged_target_fails_closed():
    """Astra R3 #3 & #4:
    - Stock MLX KVCache uses '' (empty string) for empty meta_state; advancing
      its draft cache from 39 -> 40 rows must rewind cleanly and spill.
    - A 40-token lease with ragged target attention layers (40 and 39 rows)
      must fail _kv_lease_advance_strict and refuse to spill."""
    bank = SessionBank(max_bytes=1 << 30, per_session_max_bytes=1 << 30)
    spilled: list[object] = []
    bank.cold_tier = SimpleNamespace(spill_entry=lambda view, **kw: spilled.append(view) or True)

    # 1) Stock KVCache empty-string meta_state on advanced draft cache (39 -> 40 rows).
    trunk = [_RealBlockKV(seq_len=40, heads=2, dim=16, seed=10, one_copy=True)]
    draft = _RealBlockKV(seq_len=39, heads=2, dim=16, seed=11, one_copy=True)
    draft.meta_state = ""  # stock mlx_lm.models.cache.KVCache empty meta_state!
    entry = bank.put(
        runtime=RUNTIME,
        token_ids=list(range(40)),
        cache=trunk,
        logits=mx.zeros((1, 16), dtype=mx.float32),
        hidden=mx.zeros((1, 8), dtype=mx.bfloat16),
        keep_live_ref=True,
        session_id="stock-kv-empty-str-meta",
        mtp_history_cache_ref=[draft],
        snapshot_epoch=40,
        mtp_snapshot_epoch=40,
    )
    assert entry is not None
    # Advance draft cache by 1 row (39 -> 40).
    extra = mx.zeros((1, 2, 1, 16), dtype=mx.bfloat16)
    draft.state = [
        mx.concatenate([draft.state[0], extra], axis=2),
        mx.concatenate([draft.state[1], extra], axis=2),
    ]
    draft.offset = 40
    mx.eval(*draft.state)
    assert bank.run_live_ref_spill(entry.token_ids, entry.snapshot_epoch) is True
    assert len(spilled) == 1
    assert spilled[0].mtp_history_snapshot.states[0][0].shape[2] == 39
    assert spilled[0].mtp_history_snapshot.meta_states[0] == ""

    # 2) Ragged target attention layers (layer 0 = 40, layer 1 = 39) fail closed.
    spilled.clear()
    tgt0 = _RealBlockKV(seq_len=40, heads=2, dim=16, seed=20, one_copy=True)
    tgt1 = _RealBlockKV(seq_len=40, heads=2, dim=16, seed=21, one_copy=True)
    entry2 = bank.put(
        runtime=RUNTIME,
        token_ids=list(range(100, 140)),
        cache=[tgt0, tgt1],
        logits=mx.zeros((1, 16), dtype=mx.float32),
        hidden=mx.zeros((1, 8), dtype=mx.bfloat16),
        keep_live_ref=True,
        session_id="ragged-target-kv",
        snapshot_epoch=40,
    )
    assert entry2 is not None
    tgt1.offset = 39
    assert sb._kv_lease_advance_strict(entry2) is None
    assert bank.run_live_ref_spill(entry2.token_ids, entry2.snapshot_epoch) is False
    assert spilled == []
    assert bank.eviction_log[-1]["reason"] == "ssd_spill_lease_advanced"
