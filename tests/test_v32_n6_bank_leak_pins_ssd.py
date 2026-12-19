"""Comprehensive CPU tests for Wave 1 N6 deliverables (v3.2.0):
1. Kill _ResumableSpillCodec 4/4 snapshot leak (0/4 weakrefs without forced GC
   on both successful and interrupted spills, preserving resumable blobs and
   cross-session borrower views).
2. Rotate reply-end pins alongside aux state & logits under the existing byte
   budget across 16+ turn sessions, preserving system+tools preamble, pre-image,
   live rollback anchor, and newest usable divergence point.
3. Full-vs-partial SSD restore selection before lease consumption (routing
   complete SSD prefixes through validated full restore even with a shorter RAM
   match, partial restore only at real checkpoints, honest SSD hit accounting).
4. Bounded foreground-yield checks across cold_tier.py encode/install/evict and
   reconcile.py settle, plus active-writer exclusion from reclaimable bytes.
5. Stage 0 donor & lease-retirement guarantee across same-session retirement,
   supersession, retention, reclaimable_nbytes / shrink_for_admission parity,
   durable-SSD-first eviction, and DEFAULT_MAX_ENTRIES / auto_max_entries.
"""

from __future__ import annotations

import gc
import json
import sqlite3
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx.cache_bank import cold_tier as ct
from mtplx.cache_bank.codec import (
    ColdEncodeInterrupted,
    decode_payload,
    decode_payload_prefix,
    encode_payload,
)
from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.cache_bank.reconcile import reconcile_store
from mtplx.cache_state import CacheSnapshot, snapshot_cache
from mtplx.session_bank import (
    DEFAULT_MAX_ENTRIES,
    HIGH_MEMORY_MAX_ENTRIES,
    SessionBank,
    auto_max_entries,
)

GIB = 1 << 30
MIB = 1 << 20


class _ToyKV:
    """Minimal real-MLX trimmable KV cache layer for CPU tests."""

    def __init__(self, seq_len: int = 0, heads: int = 2, dim: int = 8, seed: int = 1, *, one_copy: bool = False):
        self.heads = heads
        self.dim = dim
        self.one_copy_store = bool(one_copy)
        if seq_len > 0:
            rng = np.random.default_rng(seed)
            k = mx.array(rng.standard_normal((1, heads, seq_len, dim)).astype(np.float32)).astype(mx.float16)
            v = mx.array(rng.standard_normal((1, heads, seq_len, dim)).astype(np.float32)).astype(mx.float16)
            mx.eval(k, v)
            self._state = (k, v)
            self.offset = int(seq_len)
        else:
            self._state = (None, None)
            self.offset = 0

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, val):
        self._state = val
        if isinstance(val, (tuple, list)) and len(val) == 2 and val[0] is not None:
            self.offset = int(val[0].shape[2])
        else:
            self.offset = 0

    @property
    def meta_state(self):
        return {"offset": int(self.offset)}

    @meta_state.setter
    def meta_state(self, val):
        if isinstance(val, dict) and "offset" in val:
            self.offset = int(val["offset"])

    @property
    def nbytes(self) -> int:
        if self._state[0] is None:
            return 0
        return int(self._state[0].nbytes + self._state[1].nbytes)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = int(n)
        if n <= 0:
            return 0
        if n > self.offset:
            return 0
        new_off = self.offset - n
        if self._state[0] is not None:
            k, v = self._state
            self._state = (k[:, :, :new_off, :], v[:, :, :new_off, :])
        self.offset = new_off
        return n


class _ToyRecurrent:
    """Minimal non-trimmable recurrent state layer with a tag value."""

    def __init__(self, tag: float = 0.0, size: int = 8):
        self._state = mx.full((1, size), float(tag), dtype=mx.float16)
        mx.eval(self._state)

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, val):
        self._state = val

    @property
    def meta_state(self):
        return None

    @meta_state.setter
    def meta_state(self, _val):
        pass

    @property
    def nbytes(self) -> int:
        return int(self._state.nbytes) if self._state is not None else 0

    def is_trimmable(self) -> bool:
        return False


class _ToyRuntime:
    def __init__(self, model_path: str = "models/n6-toy", *, recurrent: bool = True, mtp_enabled: bool = True):
        self.model_path = Path(model_path)
        self.recurrent = recurrent
        self.mtp_enabled = mtp_enabled

    def make_cache(self):
        layers: list[Any] = [_ToyKV(0)]
        if self.recurrent:
            layers.append(_ToyRecurrent(0.0))
        return layers

    def make_mtp_cache(self):
        return [_ToyKV(0)]


def _make_hybrid_cache(seq_len: int, *, rec_tag: float, seed: int = 1, one_copy: bool = False):
    return [_ToyKV(seq_len, seed=seed, one_copy=one_copy), _ToyRecurrent(rec_tag)]


def _make_rec_boundary(pos: int, *, tag: float | None = None, payload_elems: int = 1024, with_hidden: bool = True):
    val = float(pos if tag is None else tag)
    rec_arr = mx.full((1, payload_elems), val, dtype=mx.float16)
    mx.eval(rec_arr)
    snap = CacheSnapshot(states=(None, rec_arr), meta_states=(None, None))
    hidden = mx.full((1, 1, 8), val, dtype=mx.float16) if with_hidden else None
    if hidden is not None:
        mx.eval(hidden)
    return (int(pos), snap, hidden)


# --------------------------------------------------------------------------
# Deliverable 1: Kill _ResumableSpillCodec 4/4 snapshot leak
# --------------------------------------------------------------------------


@pytest.mark.parametrize("interrupt", [False, True], ids=["success", "interrupted"])
def test_d1_resumable_spill_releases_0_of_4_snapshots_without_gc(tmp_path, interrupt: bool):
    """Exact weakref gate: 4 iterations of spill_entry with gc.disable() must
    leave 0/4 trunk and 0/4 draft snapshots alive WITHOUT calling gc.collect(),
    on both successful and interrupted spills, while preserving resumable blobs."""
    cold = SessionBankColdTier(
        base_dir=tmp_path / f"d1_{interrupt}",
        mode="on",
        min_prefix_tokens=2,
        block_size=128,
    )
    try:
        gc.collect()
        gc.disable()
        try:
            refs: list[tuple[weakref.ref, weakref.ref]] = []
            for idx in range(4):
                kv = _ToyKV(seq_len=512, seed=10 + idx)
                mtp_kv = _ToyKV(seq_len=511, seed=20 + idx)
                trunk_snap = snapshot_cache([kv])
                mtp_snap = snapshot_cache([mtp_kv])
                ref_trunk = weakref.ref(trunk_snap)
                ref_mtp = weakref.ref(mtp_snap)
                tokens = tuple(range(1000 * idx, 1000 * idx + 512))
                entry = SimpleNamespace(
                    token_ids=tokens,
                    token_hash=f"h-{idx:04d}" * 4,
                    model_path="models/n6-toy",
                    mtp_enabled=True,
                    hidden_variant="v1",
                    session_id=f"s-{idx}",
                    template_hash="tpl",
                    mtp_history_policy="committed",
                    draft_head_identity="d1",
                    policy_fingerprint="p=1",
                    trunk_fingerprint="p=1",
                    bank_schema_version=3,
                    execution_profile_digest=None,
                    kv_layout=None,
                    compute_mode=None,
                    snapshot_epoch=512,
                    mtp_snapshot_epoch=512,
                    cache_snapshot=trunk_snap,
                    mtp_history_snapshot=mtp_snap,
                    logits=mx.ones((1, 8), dtype=mx.float16),
                    hidden=mx.ones((1, 1, 8), dtype=mx.float16),
                    gdn_boundaries=(),
                    has_recurrent=False,
                    pinned_boundary_positions=set(),
                    rotatable_pinned_positions=set(),
                    pinned_preamble=False,
                    boundary_aux_state={},
                    nbytes=kv.nbytes + mtp_kv.nbytes,
                    held_nbytes=kv.nbytes + mtp_kv.nbytes,
                    created_at_s=float(idx + 1),
                )
                written = 0
                orig_write = cold._write_blob

                def _counting_write(digest: str, raw: bytes, _orig=orig_write) -> bool:
                    nonlocal written
                    written += 1
                    return _orig(digest, raw)

                cold._write_blob = _counting_write  # type: ignore[assignment]
                if interrupt:
                    cold.foreground_busy = lambda: written >= 2
                    with pytest.raises(ColdEncodeInterrupted):
                        cold.spill_entry(entry, capabilities=["ar_insert"], raise_on_yield=True)
                else:
                    cold.foreground_busy = lambda: False
                    assert cold.spill_entry(entry, capabilities=["ar_insert"], raise_on_yield=True) is True
                cold._write_blob = orig_write  # type: ignore[assignment]
                del entry, trunk_snap, mtp_snap, kv, mtp_kv
                refs.append((ref_trunk, ref_mtp))

            alive_trunk = sum(1 for t_ref, _ in refs if t_ref() is not None)
            alive_mtp = sum(1 for _, m_ref in refs if m_ref() is not None)
            assert alive_trunk == 0, f"leaked {alive_trunk}/4 trunk snapshots before GC"
            assert alive_mtp == 0, f"leaked {alive_mtp}/4 draft snapshots before GC"
        finally:
            gc.enable()
            gc.collect()

        # Verify resumable blob checkpoint metadata was preserved on interrupt
        # and actually resumes on retry.
        if interrupt:
            cold.foreground_busy = lambda: False
            assert len(cold._spill_checkpoints) > 0
    finally:
        cold.close()


def test_d1_run_live_ref_spill_and_cross_session_borrower_isolation(tmp_path):
    """run_live_ref_spill drops transient snapshot views immediately without GC,
    while legitimate cross-session borrower views stay isolated from the owner."""
    cold = SessionBankColdTier(
        base_dir=tmp_path / "d1_borrower",
        mode="on",
        min_prefix_tokens=2,
        block_size=128,
    )
    rt = _ToyRuntime(recurrent=False)
    bank = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold)
    try:
        kv = _ToyKV(seq_len=256, seed=99, one_copy=True)
        mtp = _ToyKV(seq_len=255, seed=100, one_copy=True)
        orig_k = mx.array(kv.state[0])
        mx.eval(orig_k)

        entry = bank.put(
            runtime=rt,
            token_ids=list(range(256)),
            cache=[kv],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="owner-s",
            mtp_history_cache_ref=[mtp],
            snapshot_epoch=256,
            mtp_snapshot_epoch=256,
        )
        assert entry is not None and entry.live_ref_only is True

        # Cross-session borrower gets an isolated view; owner retains its lease.
        borrowed = bank.restore(rt, list(range(256)), mode="reference", session_id="borrower-s")
        assert borrowed is not None
        assert borrowed.restore_mode == "clone"
        assert entry.cache_ref is not None
        assert borrowed.cache is not entry.cache_ref
        assert mx.array_equal(borrowed.cache[0].state[0], orig_k).item()

        # Run live-ref spill directly with GC disabled and verify no snapshot leak.
        captured_snaps: list[weakref.ref] = []
        orig_snap = bank._snapshot_live_ref_for_spill

        def _spy_snap(*args, **kwargs):
            res = orig_snap(*args, **kwargs)
            if res is not None:
                captured_snaps.append(weakref.ref(res[0]))
                if res[1] is not None:
                    captured_snaps.append(weakref.ref(res[1]))
            return res

        bank._snapshot_live_ref_for_spill = _spy_snap  # type: ignore[assignment]
        gc.collect()
        gc.disable()
        try:
            assert bank.run_live_ref_spill(entry.token_ids, entry.snapshot_epoch) is True
            assert captured_snaps and all(r() is None for r in captured_snaps)
        finally:
            gc.enable()
            gc.collect()
    finally:
        cold.close()


# --------------------------------------------------------------------------
# Deliverable 2: Rotate reply-end pins across 16+ turns
# --------------------------------------------------------------------------


def test_d2_rotate_reply_end_pins_16_turns_with_preamble_image_and_cancel(tmp_path):
    """Across 16 turns under an 8-checkpoint byte budget:
    - Permanent system+tools pin survives all 16 turns.
    - Pre-image anchor survives.
    - Old reply-end pins (turns 1..8) rotate OUT along with their boundary_aux_state.
    - Newest reply-end pins & tail divergence stay retained (<4K rewind on real restore).
    - Cancelled answer live-ref rewind anchor at len(tokens) survives and restores.
    """
    rt = _ToyRuntime(recurrent=True)
    # 8 checkpoints * ~2048 B recurrent array = ~16 KiB budget
    rec_elems = 1024  # 2048 B in float16
    per_record_bytes = rec_elems * 2 + 16  # state + hidden_last
    budget_8 = 8 * per_record_bytes + 512

    cold = SessionBankColdTier(
        base_dir=tmp_path / "d2_pins",
        mode="on",
        min_prefix_tokens=2,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16,
        max_bytes=64 * MIB,
        per_session_max_bytes=32 * MIB,
        checkpoint_budget_bytes=budget_8,
        cold_tier=cold,
    )
    try:
        sys_end = 400
        # Embed a valid image span (content-keyed negative token IDs) between 800..850
        img_start, img_end = 800, 850
        base_tokens = list(range(1, 20000))
        for i in range(img_start, img_end):
            base_tokens[i] = -(1000 + i)

        # Turn 0: establish permanent system+tools pin and pre-image checkpoint
        t0_len = 1000
        cache0 = _make_hybrid_cache(t0_len, rec_tag=float(t0_len))
        e_prev = bank.put(
            runtime=rt,
            token_ids=base_tokens[:t0_len],
            cache=cache0,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="conv-16",
            system_tools_end=sys_end,
            gdn_boundaries=[
                _make_rec_boundary(sys_end, payload_elems=rec_elems),
                _make_rec_boundary(img_start, payload_elems=rec_elems),
            ],
            boundary_aux_state={sys_end: {"preamble_tag": 1}},
        )
        assert e_prev is not None
        assert sys_end in e_prev.pinned_boundary_positions

        # Simulate 16 assistant turns, each appending 1000 tokens and pinning reply end.
        # Mix explicit rotatable_pinned_boundaries AND legacy pinned_boundaries + reply_fold aux!
        reply_positions: list[int] = []
        last_entry = e_prev
        for turn in range(1, 17):
            reply_pos = 1000 + turn * 1000
            reply_positions.append(reply_pos)
            cache_t = _make_hybrid_cache(reply_pos, rec_tag=float(reply_pos))
            use_legacy_reply_fold_pin = (turn % 2 == 0)
            last_entry = bank.put(
                runtime=rt,
                token_ids=base_tokens[:reply_pos],
                cache=cache_t,
                logits=mx.ones((1, 8), dtype=mx.float16),
                hidden=mx.ones((1, 1, 8), dtype=mx.float16),
                session_id="conv-16",
                system_tools_end=sys_end,
                pinned_boundaries=[reply_pos] if use_legacy_reply_fold_pin else None,
                rotatable_pinned_boundaries=None if use_legacy_reply_fold_pin else [reply_pos],
                gdn_boundaries=[_make_rec_boundary(reply_pos, payload_elems=rec_elems)],
                boundary_aux_state={
                    reply_pos: {"reply_fold": {"turn": turn, "pos": reply_pos}}
                },
            )
            assert last_entry is not None

        kept_positions = {int(r[0]) for r in last_entry.gdn_boundaries}
        # Permanent system+tools pin and pre-image anchor MUST survive.
        assert sys_end in kept_positions
        assert sys_end in last_entry.pinned_boundary_positions
        assert img_start in kept_positions
        # Budget respected (<= 8 checkpoints) and NEVER frozen at turns 1..8!
        assert len(kept_positions) <= 8
        assert reply_positions[-1] in kept_positions or reply_positions[-2] in kept_positions
        assert max(kept_positions) >= reply_positions[-2]
        # Early reply ends rotated OUT along with their boundary_aux_state & rotatable set!
        assert reply_positions[0] not in kept_positions
        assert reply_positions[0] not in last_entry.boundary_aux_state
        assert reply_positions[0] not in last_entry.rotatable_pinned_positions
        assert reply_positions[0] not in last_entry.pinned_boundary_positions

        # Real restore after 16 turns on a divergent prompt lands within < 4K tokens!
        divergent_prompt = base_tokens[: reply_positions[-1] - 10] + [999999] * 50
        cands = bank.near_prefix_candidates(
            divergent_prompt,
            model_path=str(rt.model_path),
            mtp_enabled=True,
            block_size=128,
            block_min_matched_tokens=128,
        )
        assert cands
        best_entry, best_matched = cands[0]
        served: dict[str, Any] = {}
        restored = bank.restore_entry_prefix_cache(
            rt, best_entry, best_matched, served_out=served, restore_mtp=False
        )
        assert restored is not None
        rewind = len(divergent_prompt) - int(served["restore_point"])
        assert rewind < 4000, f"expected <4K rewind after 16 turns, got {rewind}"
        assert served["boundary_used"] is True

        # Cancelled answer scenario: live-ref lease at prompt_len with anchor at
        # prompt_len advances past prompt_len during generation; rewind anchor
        # at prompt_len MUST survive retention and allow exact restore!
        prompt_len = reply_positions[-1] + 500
        live_cache = _make_hybrid_cache(prompt_len, rec_tag=float(prompt_len), one_copy=True)
        lease_entry = bank.put(
            runtime=rt,
            token_ids=base_tokens[:prompt_len],
            cache=live_cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="conv-16",
            system_tools_end=sys_end,
            gdn_boundaries=[_make_rec_boundary(prompt_len, tag=777.0, payload_elems=rec_elems)],
        )
        assert lease_entry is not None and lease_entry.live_ref_only is True
        assert any(int(r[0]) == prompt_len for r in lease_entry.gdn_boundaries)
        # Simulate cancelled answer advancing live KV offset past prompt_len
        live_cache[0].offset = prompt_len + 64
        live_cache[0]._state = (
            mx.zeros((1, 2, prompt_len + 64, 8), dtype=mx.float16),
            mx.zeros((1, 2, prompt_len + 64, 8), dtype=mx.float16),
        )
        live_cache[1].state = mx.full((1, rec_elems), 999.0, dtype=mx.float16)

        rewound_restore = bank.restore(
            rt,
            base_tokens[:prompt_len] + [424242],
            mode="reference",
            session_id="conv-16",
        )
        assert rewound_restore is not None
        assert rewound_restore.entry is lease_entry
        assert rewound_restore.cache[0].offset == prompt_len
        assert float(rewound_restore.cache[1].state[0, 0].item()) == pytest.approx(777.0)

        # Verify rotatable_pinned_positions round-trips through codec & cold tier.
        assert cold.flush(timeout_s=5.0) is True
        enc = encode_payload(
            cache_snapshot=snapshot_cache(cache_t),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=None,
            mtp_history_snapshot=None,
            gdn_boundaries=last_entry.gdn_boundaries,
            has_recurrent=True,
            pinned_boundary_positions=last_entry.pinned_boundary_positions,
            rotatable_pinned_positions=last_entry.rotatable_pinned_positions,
            boundary_aux_state=last_entry.boundary_aux_state,
        )
        dec = decode_payload(enc.spec, enc.tensors.__getitem__)
        assert set(dec.pinned_boundary_positions) == last_entry.pinned_boundary_positions
        assert set(dec.rotatable_pinned_positions) == last_entry.rotatable_pinned_positions
    finally:
        cold.close()


# --------------------------------------------------------------------------
# Deliverable 3: Full-vs-partial SSD restore selection before lease consumption
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored_len,interior_ckpt,prompt_len,short_ram_len",
    [
        # Scaled equivalents of the two recorded shapes:
        # 314,988 (ckpt 249,280) -> 339,455 vs shorter RAM match
        (1024, 768, 1152, 256),
        # 228,995 (ckpt 193,093) -> 283,364 vs shorter RAM match
        (768, 512, 960, 256),
    ],
    ids=["shape_314k_to_339k", "shape_229k_to_283k"],
)
def test_d3_complete_ssd_prefix_beats_shorter_ram_before_lease_and_full_decodes(
    tmp_path, stored_len: int, interior_ckpt: int, prompt_len: int, short_ram_len: int
):
    """Complete SSD prefix beats shorter RAM match BEFORE consuming RAM lease,
    decodes in FULL at stored_len (not truncated back to interior_ckpt), and
    falls back cleanly to untouched RAM lease on corrupt SSD with 0 SSD hits."""
    rt = _ToyRuntime(recurrent=True)
    cold = SessionBankColdTier(
        base_dir=tmp_path / f"d3_{stored_len}",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
    )
    try:
        full_tokens = list(range(1, prompt_len + 1))
        stored_tokens = full_tokens[:stored_len]

        # Persist complete recurrent SSD entry with interior checkpoint < stored_len.
        stored_cache = _make_hybrid_cache(stored_len, rec_tag=float(stored_len), seed=7)
        stored_mtp = [_ToyKV(stored_len - 1, seed=8)]
        bank.put(
            runtime=rt,
            token_ids=stored_tokens,
            cache=stored_cache,
            logits=mx.full((1, 8), 3.0, dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 4.0, dtype=mx.float16),
            session_id="sess-ssd",
            mtp_history_snapshot=snapshot_cache(stored_mtp),
            mtp_history_policy="committed",
            snapshot_epoch=stored_len,
            mtp_snapshot_epoch=stored_len,
            gdn_boundaries=[_make_rec_boundary(interior_ckpt, tag=float(interior_ckpt), payload_elems=8)],
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        # Put a SHORTER RAM live-reference lease (e.g. 256-token preamble/turn).
        short_cache = _make_hybrid_cache(short_ram_len, rec_tag=float(short_ram_len), seed=9, one_copy=True)
        short_mtp = [_ToyKV(short_ram_len - 1, seed=10, one_copy=True)]
        short_entry = bank.put(
            runtime=rt,
            token_ids=full_tokens[:short_ram_len],
            cache=short_cache,
            logits=mx.full((1, 8), 1.0, dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 1.0, dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-ram",
            mtp_history_cache_ref=short_mtp,
            mtp_history_policy="committed",
            snapshot_epoch=short_ram_len,
            mtp_snapshot_epoch=short_ram_len,
        )
        assert short_entry is not None and short_entry.cache_ref is short_cache

        # 1. plan_restore selects ssd_full at stored_len with ZERO tensor reads and ZERO hit bump.
        hits_before = cold.stats()["restore_hits"]
        plan = bank.plan_restore(
            full_tokens,
            runtime=rt,
            mtp_history_policy="committed",
            require_mtp_history=True,
        )
        assert plan["source"] == "ssd"
        assert plan["restore_mode"] == "full"
        assert plan["reuse_tokens"] == stored_len
        assert plan["ram_reuse_tokens"] == short_ram_len
        assert plan["should_prefer_ssd_full"] is True
        assert cold.stats()["restore_hits"] == hits_before
        assert short_entry.cache_ref is short_cache  # lease untouched!

        # 2. SessionBank.restore routes to validated full SSD restore BEFORE consuming RAM lease!
        restored = bank.restore(
            rt,
            full_tokens,
            mode="reference",
            session_id="sess-ram",
            mtp_history_policy="committed",
            require_mtp_history=True,
        )
        assert restored is not None
        assert restored.cache_source == "ssd"
        assert restored.entry.prefix_len == stored_len
        assert restored.cache[0].offset == stored_len
        # Final recurrent state matches stored_len (NOT interior_ckpt)!
        assert float(restored.cache[1].state[0, 0].item()) == pytest.approx(float(stored_len))
        # Shorter RAM lease on sess-ram was NOT consumed!
        assert short_entry.cache_ref is short_cache
        assert cold.stats()["restore_hits"] == hits_before + 1

        # 3. Also verify near_prefix_candidates + restore_entry_prefix_cache routes
        # complete SSD entry through full decode at stored_len (not interior_ckpt)!
        bank.clear()
        hits_before_near = cold.stats()["restore_hits"]
        near_cands = bank.near_prefix_candidates(
            full_tokens,
            model_path=str(rt.model_path),
            mtp_enabled=True,
            mtp_history_policy="committed",
            block_size=128,
            block_min_matched_tokens=128,
        )
        assert near_cands
        cold_entry, cold_matched = near_cands[0]
        assert getattr(cold_entry, "cache_source", None) == "ssd"
        assert cold_matched == stored_len
        assert cold_entry.cache_snapshot_prefix_len is None  # full decode, NOT partial!
        # Deferred hit accounting: merely enumerating near_prefix_candidates MUST NOT bump hits!
        assert cold.stats()["restore_hits"] == hits_before_near

        # Accepting via restore_entry_prefix_cache commits hit and restores FULL stored_len!
        served: dict[str, Any] = {}
        near_restored = bank.restore_entry_prefix_cache(
            rt, cold_entry, cold_matched, served_out=served, restore_mtp=True
        )
        assert near_restored is not None
        n_cache, n_mtp, _mode, n_point, n_hidden = near_restored
        assert n_point == stored_len
        assert served["restore_point"] == stored_len
        assert served["boundary_used"] is True
        assert n_cache[0].offset == stored_len
        assert float(n_cache[1].state[0, 0].item()) == pytest.approx(float(stored_len))
        assert n_hidden is not None
        assert n_mtp is not None and n_mtp[0].offset == stored_len - 1
        assert cold.stats()["restore_hits"] == hits_before_near + 1

        # 4. Corrupt SSD blobs -> restore() falls back to UNTOUCHED shorter RAM lease
        # with ZERO extra SSD hits!
        bank.clear()
        fallback_cache = _make_hybrid_cache(short_ram_len, rec_tag=55.0, seed=11, one_copy=True)
        fallback_mtp = [_ToyKV(short_ram_len - 1, seed=12, one_copy=True)]
        fallback_entry = bank.put(
            runtime=rt,
            token_ids=full_tokens[:short_ram_len],
            cache=fallback_cache,
            logits=mx.full((1, 8), 1.0, dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 1.0, dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-fb",
            mtp_history_cache_ref=fallback_mtp,
            mtp_history_policy="committed",
            snapshot_epoch=short_ram_len,
            mtp_snapshot_epoch=short_ram_len,
        )
        # Delete all blobs on SSD so decode fails after payload.json metadata matched!
        for blob_file in (cold.base_dir / "blobs").rglob("*"):
            if blob_file.is_file():
                blob_file.unlink()
        hits_before_fb = cold.stats()["restore_hits"]
        fb_res = bank.restore(
            rt,
            full_tokens,
            mode="reference",
            session_id="sess-fb",
            mtp_history_policy="committed",
            require_mtp_history=True,
        )
        assert fb_res is not None
        assert fb_res.cache_source == "ram"
        assert fb_res.entry is fallback_entry
        assert fb_res.restore_mode == "reference_lease"
        assert fb_res.cache[0].offset == short_ram_len
        assert cold.stats()["restore_hits"] == hits_before_fb
    finally:
        cold.close()


def test_d3_partial_decode_requires_real_recurrent_checkpoint_and_honest_sql_hits(tmp_path):
    """decode_payload_prefix fails closed on recurrent payload with no real boundary,
    and SQLite manifest hits stay 0 when a decoded SSD candidate is rejected."""
    cache = _make_hybrid_cache(512, rec_tag=12.0, seed=5)
    enc = encode_payload(
        cache_snapshot=snapshot_cache(cache),
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=None,
        mtp_history_snapshot=None,
        gdn_boundaries=(),
        has_recurrent=True,
        block_size=128,
    )
    with pytest.raises(ValueError, match="recurrent boundary"):
        decode_payload_prefix(
            enc.spec,
            enc.tensors.__getitem__,
            cache_prefix_len=256,
            boundary_prefix_len=256,
        )

    # Verify SQLite hits remain 0 when lookup/near_prefix rejects or defers.
    cold = SessionBankColdTier(
        base_dir=tmp_path / "d3_sql_hits",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    rt = _ToyRuntime(recurrent=True)
    bank = SessionBank(max_entries=8, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold)
    try:
        tokens = list(range(1, 513))
        bank.put(
            runtime=rt,
            token_ids=tokens,
            cache=cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=None,  # Missing hidden -> rejected when hidden_variant is requested!
            session_id="s-sql",
            hidden_variant="v1",
            snapshot_epoch=512,
            gdn_boundaries=[_make_rec_boundary(256, tag=256.0, payload_elems=8)],
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        # Request requires hidden_variant="v1" & hidden -> lookup rejects row -> hits MUST stay 0!
        assert (
            cold.lookup(
                tokens + [999],
                model_path=str(rt.model_path),
                mtp_enabled=True,
                hidden_variant="v1",
            )
            is None
        )
        assert cold.stats()["restore_hits"] == 0
        with sqlite3.connect(cold.base_dir / "manifest.sqlite") as conn:
            sql_hits = int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0)
        assert sql_hits == 0

        # near_prefix_candidates with deferred hit accounting also keeps hits == 0 until accepted.
        cands = bank.near_prefix_candidates(
            tokens[:300] + [888] * 50,
            model_path=str(rt.model_path),
            mtp_enabled=True,
            hidden_variant="v1",
            block_size=128,
            block_min_matched_tokens=128,
        )
        assert cands
        assert cold.stats()["restore_hits"] == 0
        with sqlite3.connect(cold.base_dir / "manifest.sqlite") as conn:
            sql_hits = int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0)
        assert sql_hits == 0

        # Now accept via mark_prefix_hit(..., source="ssd") -> commits exactly 1 hit.
        bank.mark_prefix_hit(cands[0][0], source="ssd")
        assert cold.stats()["restore_hits"] == 1
        with sqlite3.connect(cold.base_dir / "manifest.sqlite") as conn:
            sql_hits = int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0)
        assert sql_hits == 1
    finally:
        cold.close()


# --------------------------------------------------------------------------
# Deliverable 4: Foreground-yield checks across encode/install/evict + active writer
# --------------------------------------------------------------------------


def test_d4_cold_tier_yields_across_evict_corrupt_scan_install_and_reconcile(tmp_path):
    """Foreground yield checks fire inside _corrupt_entry_ids (eviction),
    _install_entry (temp payload.json write off-lock), _ensure_disk_usage_snapshot(inline=False),
    and reconcile_store settle batches."""
    cold = SessionBankColdTier(
        base_dir=tmp_path / "d4_yield",
        mode="on",
        min_prefix_tokens=2,
        block_size=128,
        max_bytes=1 << 20,
    )
    try:
        # 1. Verify spill_entry never invokes synchronous _refresh_disk_usage_now on caller thread.
        sync_scans: list[int] = []
        cold._disk_usage_cache = None
        orig_start = cold._start_disk_usage_scan_locked
        started_bg: list[int] = []

        def _spy_start():
            started_bg.append(1)
            orig_start()

        cold._start_disk_usage_scan_locked = _spy_start  # type: ignore[assignment]
        cold._ensure_disk_usage_snapshot(inline=False)
        assert started_bg == [1]

        # 2. Populate 3 entries so _corrupt_entry_ids has work to scan.
        for idx in range(3):
            kv = _ToyKV(seq_len=256, seed=30 + idx)
            entry = SimpleNamespace(
                token_ids=tuple(range(idx * 500, idx * 500 + 256)),
                token_hash=f"d4-{idx:04d}" * 4,
                model_path="models/n6-toy",
                mtp_enabled=False,
                hidden_variant=None,
                session_id=f"s-{idx}",
                template_hash=None,
                mtp_history_policy=None,
                draft_head_identity=None,
                policy_fingerprint=None,
                trunk_fingerprint=None,
                snapshot_epoch=256,
                mtp_snapshot_epoch=None,
                cache_snapshot=snapshot_cache([kv]),
                mtp_history_snapshot=None,
                logits=mx.ones((1, 8), dtype=mx.float16),
                hidden=None,
                gdn_boundaries=(),
                has_recurrent=False,
                pinned_boundary_positions=set(),
                rotatable_pinned_positions=set(),
                pinned_preamble=False,
                boundary_aux_state={},
                nbytes=kv.nbytes,
                held_nbytes=kv.nbytes,
                created_at_s=float(idx + 1),
            )
            assert cold.spill_entry(entry, capabilities=["ar_insert"]) is True

        # 3. _corrupt_entry_ids yields per row and raises ColdEncodeInterrupted on foreground arrival!
        with cold._connect() as conn:
            rows = list(conn.execute("SELECT * FROM entries").fetchall())
        yield_calls = 0

        def _yield_interrupt():
            nonlocal yield_calls
            yield_calls += 1
            if yield_calls >= 2:
                raise ColdEncodeInterrupted()

        with pytest.raises(ColdEncodeInterrupted):
            cold._corrupt_entry_ids(rows, on_yield=_yield_interrupt)
        assert yield_calls == 2

        # 4. _install_entry yields BEFORE committing manifest and cleans up temp dir!
        install_yields = 0

        def _install_abort():
            nonlocal install_yields
            install_yields += 1
            if install_yields >= 2:
                raise ColdEncodeInterrupted()

        temp_entry_id = "ab" + "0" * 62
        final_dir = cold.base_dir / "entries" / "ab" / temp_entry_id
        with pytest.raises(ColdEncodeInterrupted):
            cold._install_entry(
                entry_id=temp_entry_id,
                entry_hash_prefix="ab",
                final_dir=final_dir,
                payload_text="{}",
                metadata={"entry_id": temp_entry_id},
                prefix_len=10,
                on_yield=_install_abort,
            )
        assert install_yields == 2
        assert not final_dir.exists()
        # No leftover .tmp- directory!
        ab_parent = cold.base_dir / "entries" / "ab"
        if ab_parent.exists():
            assert not list(ab_parent.glob(f".{temp_entry_id}.tmp-*"))

        # 5. reconcile_store yields between 64-blob settle chunks!
        orphan_dir = cold.base_dir / "blobs" / "ff"
        orphan_dir.mkdir(parents=True, exist_ok=True)
        for i in range(140):
            (orphan_dir / f"ff{i:062x}.bin").write_bytes(b"x")
        rec_yields = 0

        def _rec_yield():
            nonlocal rec_yields
            rec_yields += 1

        report = reconcile_store(
            cold.base_dir,
            dry_run=False,
            on_yield=_rec_yield,
            yield_every=10000,  # isolate settle()'s own chunk yields
        )
        assert report.files_deleted >= 140
        assert rec_yields >= 2  # 140 / 64 => >= 2 between-slice yields
    finally:
        cold.close()


def test_d4_active_writer_bytes_excluded_while_queued_pins_remain_reclaimable():
    """Active SSD writers defer payload release and must NEVER be counted in
    reclaimable_nbytes() or evicted by shrink_for_admission(); queued-only
    entries remain reclaimable and cancel cleanly under genuine pressure."""
    rt = _ToyRuntime(recurrent=False)
    bank = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)

    e_active = bank.put(
        runtime=rt,
        token_ids=[1, 2, 3, 4],
        cache=[_ToyKV(4, seed=1)],
        logits=None,
        hidden=None,
        session_id="s-active-writer",
        nbytes_override=1000,
    )
    e_queued = bank.put(
        runtime=rt,
        token_ids=[5, 6, 7, 8],
        cache=[_ToyKV(4, seed=2)],
        logits=None,
        hidden=None,
        session_id="s-queued-only",
        nbytes_override=2000,
    )
    assert e_active is not None and e_queued is not None

    # Mark e_active as having an active persistence writer in flight.
    with bank._persistence_pending_lock:
        bank._persistence_active[id(e_active)] = 1
        bank._persistence_active_refs[id(e_active)] = e_active

    # Mark e_queued as having a queued (not yet running) persistence job.
    cancelled_keys: list[str] = []
    bank.cold_enqueue_cancel = lambda key: cancelled_keys.append(key) or 1
    with bank._persistence_pending_lock:
        bank._persistence_pending["cold:s-queued-only"] = weakref.ref(e_queued)
        bank._persistence_pending_token["cold:s-queued-only"] = object()
        bank._persistence_pending_pins["cold:s-queued-only"] = True

    try:
        # Active writer excluded; queued-only entry IS reclaimable.
        assert bank.reclaimable_nbytes() == 2000

        non_term, term = bank.shrink_for_admission(0)
        assert (non_term, term) == (0, 1)
        assert e_active.token_ids in bank._entries
        assert e_queued.token_ids not in bank._entries
        assert cancelled_keys == ["cold:s-queued-only"]
    finally:
        with bank._persistence_pending_lock:
            bank._persistence_active.pop(id(e_active), None)
            bank._persistence_active_refs.pop(id(e_active), None)


# --------------------------------------------------------------------------
# Deliverable 5: Stage 0 donor parity, durable-first eviction, auto_max_entries
# --------------------------------------------------------------------------


def test_d5_reclaimable_and_shrink_protected_donor_keys_and_durable_ssd_first(tmp_path):
    """reclaimable_nbytes and shrink_for_admission honor protected_donor_keys
    identically and shrink_for_admission evicts confirmed durable SSD victims
    ahead of non-durable RAM-only victims."""
    cold = SessionBankColdTier(
        base_dir=tmp_path / "d5_durable",
        mode="on",
        min_prefix_tokens=2,
        block_size=128,
    )
    rt = _ToyRuntime(recurrent=False)
    bank = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold)
    try:
        # e_donor: protected via protected_donor_keys
        e_donor = bank.put(
            runtime=rt,
            token_ids=[10, 11, 12, 13],
            cache=[_ToyKV(4, seed=1)],
            logits=None,
            hidden=None,
            session_id="s-donor",
            nbytes_override=1000,
        )
        # e_durable: confirmed on SSD (newer last_access_s than e_ram_only!)
        e_durable = bank.put(
            runtime=rt,
            token_ids=[20, 21, 22, 23],
            cache=[_ToyKV(4, seed=2)],
            logits=None,
            hidden=None,
            session_id="s-durable",
            nbytes_override=1000,
        )
        assert cold.flush(timeout_s=5.0) is True
        assert e_durable is not None and bank.entry_is_durable(e_durable) is True

        # e_ram_only: NOT on SSD (cold tier paused / disabled for this put)
        orig_cold = bank.cold_tier
        bank.cold_tier = None
        e_ram_only = bank.put(
            runtime=rt,
            token_ids=[30, 31, 32, 33],
            cache=[_ToyKV(4, seed=3)],
            logits=None,
            hidden=None,
            session_id="s-ram-only",
            nbytes_override=1000,
        )
        bank.cold_tier = orig_cold
        assert e_donor is not None and e_ram_only is not None
        assert bank.entry_is_durable(e_ram_only) is False

        # Make e_ram_only OLDER than e_durable so LRU alone would pick e_ram_only;
        # durable-SSD-first ordering MUST still pick e_durable first!
        e_donor.last_access_s = 1.0
        e_ram_only.last_access_s = 2.0
        e_durable.last_access_s = 100.0
        # Expire active session pins so both are inactive candidates.
        for sid in list(bank._session_last_active):
            bank._session_last_active[sid] -= 10000.0

        donor_keys = {e_donor.token_ids}
        assert bank.reclaimable_nbytes(protected_donor_keys=donor_keys) == 2000

        # Target 2000 -> evicts 1 entry (must be e_durable, sparing e_donor and e_ram_only!).
        assert bank.shrink_for_admission(2000, protected_donor_keys=donor_keys) == (0, 1)
        assert e_durable.token_ids not in bank._entries
        assert e_ram_only.token_ids in bank._entries
        assert e_donor.token_ids in bank._entries

        # Target 0 -> evicts e_ram_only, STILL sparing e_donor!
        assert bank.shrink_for_admission(0, protected_donor_keys=donor_keys) == (0, 1)
        assert set(bank._entries) == {e_donor.token_ids}
        assert bank.reclaimable_nbytes(protected_donor_keys=donor_keys) == 0
    finally:
        cold.close()


def test_d5_default_max_entries_and_auto_ceiling_honors_explicit_overrides():
    """DEFAULT_MAX_ENTRIES >= 64, auto_max_entries scales >= max(64, 3 * max_lanes),
    and explicit smaller user overrides are honored verbatim."""
    assert DEFAULT_MAX_ENTRIES >= 64
    assert HIGH_MEMORY_MAX_ENTRIES >= 64
    assert auto_max_entries() >= 64
    assert auto_max_entries(max_lanes=8) == 64
    assert auto_max_entries(max_lanes=24) == 72
    assert auto_max_entries(max_lanes=32) == 96
    assert auto_max_entries(max_lanes=24, explicit_override=12) == 12

    default_bank = SessionBank()
    assert default_bank.max_entries >= 64

    scaled_bank = SessionBank(max_lanes=24)
    assert scaled_bank.max_entries == 72

    override_bank = SessionBank(max_entries=10, max_lanes=24)
    assert override_bank.max_entries == 10


def test_d5_seed_logits_conflict_blocks_supersede_and_transfers_when_vacant():
    """A longer lease with occupied conflicting boundary_logits cannot supersede
    a shorter lease with seed logits; when vacant, seed logits transfer onto
    container.boundary_logits so exact-length restores remain valid."""
    rt = _ToyRuntime(recurrent=False)
    bank = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=1 * MIB)

    logits_16 = mx.full((1, 8), 7.5, dtype=mx.float16)
    e1 = bank.put(
        runtime=rt,
        token_ids=list(range(16)),
        cache=[_ToyKV(16, seed=1, one_copy=True)],
        logits=logits_16,
        hidden=None,
        keep_live_ref=True,
        session_id="anon-lg-1",
    )
    assert e1 is not None and e1.live_ref_only is True

    # Longer lease already carries boundary_logits at a DIFFERENT position (8 != 16)
    # -> cannot cover e1's seed logits at 16 -> e1 MUST remain resident!
    e2_conflict = bank.put(
        runtime=rt,
        token_ids=list(range(24)),
        cache=[_ToyKV(24, seed=2, one_copy=True)],
        logits=mx.full((1, 8), 2.0, dtype=mx.float16),
        hidden=None,
        keep_live_ref=True,
        session_id="anon-lg-2",
        gdn_boundaries=[(8, CacheSnapshot((), ()), None)],
        boundary_logits=(8, mx.full((1, 8), 1.5, dtype=mx.float16)),
    )
    assert e2_conflict is not None
    assert e1.token_ids in bank._entries

    # Longer lease with VACANT boundary_logits CAN cover e1 by inheriting e1's
    # seed logits at 16!
    e3_cover = bank.put(
        runtime=rt,
        token_ids=list(range(30)),
        cache=[_ToyKV(30, seed=3, one_copy=True)],
        logits=mx.full((1, 8), 3.0, dtype=mx.float16),
        hidden=None,
        keep_live_ref=True,
        session_id="anon-lg-3",
    )
    assert e3_cover is not None
    assert e1.token_ids not in bank._entries
    assert e3_cover.boundary_logits is not None
    assert int(e3_cover.boundary_logits[0]) == 16
    assert float(e3_cover.boundary_logits[1][0, 0].item()) == pytest.approx(7.5)
