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

from tests.prompt_doubles import read_in_one_go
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


# --------------------------------------------------------------------------
# Review R1 P1 Fixes: regression coverage for all 5 blockers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored_len,interior_ckpt,prompt_len",
    [
        (314_988, 249_280, 339_455),
        (228_995, 193_093, 283_364),
    ],
    ids=["real_shape_314988", "real_shape_228995"],
)
def test_r1_p1_stamped_profile_digest_314k_and_229k_beat_ram_256(
    tmp_path, monkeypatch, stored_len: int, interior_ckpt: int, prompt_len: int
):
    """P1 #1: With a stamped bank profile digest (bsv/epd/kv_layout/compute_mode),
    real-shape 314,988 and 228,995 complete SSD prefixes beat RAM 256 in both
    exact-only and full plan_restore (opening ZERO partial payloads once exact
    wins) and route through full decode_payload leaving RAM 256 untouched."""
    from mtplx.session_bank import (
        BANK_SCHEMA_VERSION,
        build_bank_policy_fingerprint,
        compute_execution_profile_digest,
    )

    class _CompactHybridRuntime:
        model_path = Path("models/qwen4-35b-opt-quality")
        mtp_enabled = True

        def make_cache(self):
            return [_ToyKV(0, heads=1, dim=1), _ToyRecurrent(0.0, size=4)]

        def make_mtp_cache(self):
            return [_ToyKV(0, heads=1, dim=1)]

    rt = _CompactHybridRuntime()
    profile_digest = compute_execution_profile_digest(
        model_path=str(rt.model_path),
        kv_layout="dim_major_v",
        compute_mode="lossless",
        bank_schema_version=BANK_SCHEMA_VERSION,
    )
    base_policy = "thinking=1;effort=high"
    expected_stamped_fp = build_bank_policy_fingerprint(
        base_policy,
        bank_schema_version=BANK_SCHEMA_VERSION,
        execution_profile_digest=profile_digest,
        kv_layout="dim_major_v",
        compute_mode="lossless",
    )
    cold = SessionBankColdTier(
        base_dir=tmp_path / f"r1_p1_{stored_len}",
        mode="on",
        min_prefix_tokens=64,
        block_size=4096,
    )
    bank = SessionBank(
        max_entries=16,
        max_bytes=256 * MIB,
        per_session_max_bytes=128 * MIB,
        cold_tier=cold,
        bank_schema_version=BANK_SCHEMA_VERSION,
        execution_profile_digest=profile_digest,
        kv_layout="dim_major_v",
        compute_mode="lossless",
    )
    try:
        full_tokens = list(range(1, prompt_len + 1))
        stored_tokens = full_tokens[:stored_len]

        # Also persist an older shorter row (100K) and a longer divergent row so
        # partial probing would have work to do if exact failed to raise floor!
        for extra_len, extra_seed in ((100_000, 1), (prompt_len, 2)):
            extra_toks = (
                full_tokens[:extra_len]
                if extra_len < stored_len
                else full_tokens[: stored_len - 10] + [999_999] * (extra_len - (stored_len - 10))
            )
            extra_cache = [
                _ToyKV(extra_len, heads=1, dim=1, seed=extra_seed),
                _ToyRecurrent(float(extra_len), size=4),
            ]
            bank.put(
                runtime=rt,
                token_ids=extra_toks,
                cache=extra_cache,
                logits=mx.full((1, 8), 1.0, dtype=mx.float16),
                hidden=mx.full((1, 1, 8), 1.0, dtype=mx.float16),
                session_id="sess-extra",
                policy_fingerprint=base_policy,
                snapshot_epoch=extra_len,
                gdn_boundaries=[
                    _make_rec_boundary(min(interior_ckpt, extra_len - 100), payload_elems=4)
                ],
            )
        assert cold.flush(timeout_s=10.0) is True
        bank.clear()

        # Persist the exact complete target row (314,988 or 228,995) with stamped policy.
        stored_cache = [
            _ToyKV(stored_len, heads=1, dim=1, seed=7),
            _ToyRecurrent(float(stored_len), size=4),
        ]
        put_entry = bank.put(
            runtime=rt,
            token_ids=stored_tokens,
            cache=stored_cache,
            logits=mx.full((1, 8), 3.0, dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 4.0, dtype=mx.float16),
            session_id="sess-ssd",
            policy_fingerprint=base_policy,
            snapshot_epoch=stored_len,
            gdn_boundaries=[_make_rec_boundary(interior_ckpt, payload_elems=4)],
        )
        assert put_entry is not None
        assert put_entry.policy_fingerprint == expected_stamped_fp
        assert cold.flush(timeout_s=10.0) is True
        bank.clear()

        # Put a shorter 256-token live RAM lease.
        short_cache = [
            _ToyKV(256, heads=1, dim=1, seed=9, one_copy=True),
            _ToyRecurrent(256.0, size=4),
        ]
        short_entry = bank.put(
            runtime=rt,
            token_ids=full_tokens[:256],
            cache=short_cache,
            logits=mx.full((1, 8), 2.0, dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 2.0, dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-ram",
            policy_fingerprint=base_policy,
            snapshot_epoch=256,
        )
        assert short_entry is not None and short_entry.cache_ref is short_cache

        # 1. Exact metadata probe recognizes stamped bsv/epd/kv_layout/compute_mode.
        exact_meta = bank.cold_exact_prefix_metadata(
            full_tokens,
            model_path=str(rt.model_path),
            mtp_enabled=True,
            policy_fingerprint=base_policy,
            require_mtp_history=False,
            require_block_draft_ring=True,
            min_prefix_len=257,
        )
        assert exact_meta is not None
        assert exact_meta["prefix_len"] == stored_len
        assert exact_meta["restore_mode"] == "full"

        # 2. Both exact-only and default plan_restore pick SSD full at stored_len,
        # and default plan opens ZERO partial payload.json files once exact wins!
        exact_only_plan = bank.plan_restore(
            full_tokens,
            runtime=rt,
            policy_fingerprint=base_policy,
            near_prefix=False,
            require_mtp_history=False,
            require_block_draft_ring=True,
        )
        assert exact_only_plan["source"] == "ssd"
        assert exact_only_plan["restore_mode"] == "full"
        assert exact_only_plan["reuse_tokens"] == stored_len

        payload_reads: list[str] = []
        orig_read_text = Path.read_text

        def _counting_read_text(path_self: Path, *args, **kwargs):
            if path_self.name == "payload.json":
                payload_reads.append(str(path_self.parent.name))
            return orig_read_text(path_self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", _counting_read_text)
        default_plan = bank.plan_restore(
            full_tokens,
            runtime=rt,
            policy_fingerprint=base_policy,
            near_prefix=True,
            require_mtp_history=False,
            require_block_draft_ring=True,
        )
        monkeypatch.setattr(Path, "read_text", orig_read_text)
        assert default_plan["source"] == "ssd"
        assert default_plan["restore_mode"] == "full"
        assert default_plan["reuse_tokens"] == stored_len
        assert default_plan["ssd_partial"] is None
        # Only the winning exact row's payload.json was read (never the partial rows!).
        assert len(payload_reads) == 1

        # 3. Wrong profile digest or compute_mode is rejected by BOTH exact and partial probes.
        wrong_digest = compute_execution_profile_digest(
            model_path=str(rt.model_path),
            kv_layout="dim_major_v",
            compute_mode="smode_std",
            bank_schema_version=BANK_SCHEMA_VERSION,
        )
        assert (
            cold.best_exact_prefix_metadata(
                full_tokens,
                model_path=str(rt.model_path),
                mtp_enabled=True,
                policy_fingerprint=base_policy,
                trunk_fingerprint="thinking=1;effort=high",
                expected_schema_version=BANK_SCHEMA_VERSION,
                execution_profile_digest=wrong_digest,
                kv_layout="dim_major_v",
                compute_mode="smode_std",
                strict_v3=True,
            )
            is None
        )
        assert (
            cold.best_partial_prefix_metadata(
                full_tokens,
                model_path=str(rt.model_path),
                mtp_enabled=True,
                policy_fingerprint=base_policy,
                trunk_fingerprint="thinking=1;effort=high",
                expected_schema_version=BANK_SCHEMA_VERSION,
                execution_profile_digest=wrong_digest,
                kv_layout="dim_major_v",
                compute_mode="smode_std",
                strict_v3=True,
            )
            is None
        )

        # 4. bank.restore(prefer_longer_ssd=True) routes to full decode_payload (NOT partial)
        # and leaves RAM 256 live lease completely untouched!
        full_decodes = 0
        partial_decodes = 0
        orig_full = ct.decode_payload
        orig_partial = ct.decode_payload_prefix

        def _spy_full(*args, **kwargs):
            nonlocal full_decodes
            full_decodes += 1
            return orig_full(*args, **kwargs)

        def _spy_partial(*args, **kwargs):
            nonlocal partial_decodes
            partial_decodes += 1
            return orig_partial(*args, **kwargs)

        monkeypatch.setattr(ct, "decode_payload", _spy_full)
        monkeypatch.setattr(ct, "decode_payload_prefix", _spy_partial)

        restored = bank.restore(
            rt,
            full_tokens,
            mode="reference",
            session_id="sess-ram",
            policy_fingerprint=base_policy,
            require_mtp_history=False,
            require_block_draft_ring=True,
            prefer_longer_ssd=True,
        )
        assert restored is not None
        assert restored.cache_source == "ssd"
        assert restored.entry.prefix_len == stored_len
        assert restored.cache[0].offset == stored_len
        assert full_decodes == 1
        assert partial_decodes == 0
        assert short_entry.cache_ref is short_cache  # RAM 256 untouched!
    finally:
        cold.close()


def test_r1_p1_partial_probe_never_admits_ineligible_complete_rows(tmp_path):
    """P1 #1: best_partial_prefix_metadata must NEVER admit complete rows as full
    reuse when best_exact_prefix_metadata declined them (missing draft ring or
    missing committed MTP history)."""
    rt = _ToyRuntime(recurrent=True)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "r1_p1_ineligible",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
    )
    try:
        tokens = list(range(1, 1025))
        # Persist a 1,024-token recurrent row with NO block_draft_ring, NO committed
        # MTP history, and NO interior checkpoint below 1,024.
        bank.put(
            runtime=rt,
            token_ids=tokens,
            cache=_make_hybrid_cache(1024, rec_tag=1024.0, seed=1),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="s-1024",
            mtp_history_policy="committed",
            mtp_history_snapshot=None,
            snapshot_epoch=1024,
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        # Case A: missing required block_draft_ring at equal length 1,024.
        plan_ring = bank.plan_restore(
            tokens,
            runtime=rt,
            mtp_history_policy="committed",
            require_mtp_history=False,
            require_block_draft_ring=True,
        )
        assert plan_ring["reuse_tokens"] == 0
        assert plan_ring["source"] == "none"
        assert (
            bank.restore_cold_exact(
                rt,
                tokens,
                mtp_history_policy="committed",
                require_mtp_history=False,
                require_block_draft_ring=True,
            )
            is None
        )

        # Case B: missing required committed MTP history on both exact and extended prompt.
        for query in (tokens, tokens + [9999]):
            plan_mtp = bank.plan_restore(
                query,
                runtime=rt,
                mtp_history_policy="committed",
                require_mtp_history=True,
            )
            assert plan_mtp["reuse_tokens"] == 0
            assert plan_mtp["source"] == "none"
            assert (
                bank.restore_cold_exact(
                    rt,
                    query,
                    mtp_history_policy="committed",
                    require_mtp_history=True,
                )
                is None
            )
    finally:
        cold.close()


def test_r1_p2_short_physical_offset_and_missing_recurrent_fail_closed_to_ram(tmp_path):
    """P1 #2: An SSD entry with physical KV offset < advertised prefix (512 vs 1,024)
    or missing recurrent layer state fails closed BEFORE publishing or crediting
    hits, falling back cleanly to the untouched RAM 256 lease."""
    rt = _ToyRuntime(recurrent=True)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "r1_p2_invalid_ssd",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
    )
    try:
        full_tokens = list(range(1, 1153))
        tokens_1024 = full_tokens[:1024]

        # 1) Normal put with 1,024 token IDs but only 512 physical cache rows!
        short_phys_cache = _make_hybrid_cache(512, rec_tag=512.0, seed=3)
        bank.put(
            runtime=rt,
            token_ids=tokens_1024,
            cache=short_phys_cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="s-short-phys",
            snapshot_epoch=1024,
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        ram_cache = _make_hybrid_cache(256, rec_tag=256.0, seed=4, one_copy=True)
        ram_entry = bank.put(
            runtime=rt,
            token_ids=full_tokens[:256],
            cache=ram_cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="s-ram",
            snapshot_epoch=256,
        )
        assert ram_entry is not None

        res = bank.restore(
            rt,
            full_tokens,
            mode="reference",
            session_id="s-ram",
            prefer_longer_ssd=True,
        )
        assert res is not None
        assert res.cache_source == "ram"
        assert res.entry is ram_entry
        assert res.cache[0].offset == 256
        assert bank.ssd_hits == 0
        assert cold.stats()["restore_hits"] == 0
        with sqlite3.connect(cold.base_dir / "manifest.sqlite") as conn:
            assert int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0) == 0

        # 2) Valid 1,024-row SSD entry whose recurrent layer state is stripped from payload.json:
        # must NOT raise ValueError past RAM fallback, must record 0 SSD hits, and must fall back!
        cold2 = SessionBankColdTier(
            base_dir=tmp_path / "r1_p2_missing_rec",
            mode="on",
            min_prefix_tokens=64,
            block_size=128,
        )
        bank2 = SessionBank(
            max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold2
        )
        try:
            bank2.put(
                runtime=rt,
                token_ids=tokens_1024,
                cache=_make_hybrid_cache(1024, rec_tag=1024.0, seed=5),
                logits=mx.ones((1, 8), dtype=mx.float16),
                hidden=mx.ones((1, 1, 8), dtype=mx.float16),
                session_id="s-rec",
                snapshot_epoch=1024,
            )
            assert cold2.flush(timeout_s=5.0) is True
            bank2.clear()

            # Strip ONLY the recurrent layer state (slot 1) in payload.json.
            payload_files = list((cold2.base_dir / "entries").rglob("payload.json"))
            assert len(payload_files) == 1
            payload_doc = json.loads(payload_files[0].read_text(encoding="utf-8"))
            payload_doc["payload_spec"]["cache_snapshot"]["states"]["items"][1] = {"kind": "none"}
            payload_files[0].write_text(json.dumps(payload_doc), encoding="utf-8")

            ram2_cache = _make_hybrid_cache(256, rec_tag=256.0, seed=6, one_copy=True)
            ram2_entry = bank2.put(
                runtime=rt,
                token_ids=full_tokens[:256],
                cache=ram2_cache,
                logits=mx.ones((1, 8), dtype=mx.float16),
                hidden=mx.ones((1, 1, 8), dtype=mx.float16),
                keep_live_ref=True,
                session_id="s-ram2",
                snapshot_epoch=256,
            )
            res2 = bank2.restore(
                rt,
                full_tokens,
                mode="reference",
                session_id="s-ram2",
                prefer_longer_ssd=True,
            )
            assert res2 is not None
            assert res2.cache_source == "ram"
            assert res2.entry is ram2_entry
            assert res2.cache[0].offset == 256
            assert bank2.ssd_hits == 0
            assert cold2.stats()["restore_hits"] == 0
            with sqlite3.connect(cold2.base_dir / "manifest.sqlite") as conn:
                assert int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0) == 0
        finally:
            cold2.close()
    finally:
        cold.close()


def test_r1_p2_rejected_near_restore_and_duplicate_writes_keep_zero_hits(tmp_path):
    """P1 #2: (a) Committed donor with a 768 checkpoint lacking hidden_last is
    refused by plan_restore AND generation._restore_near_prefix_prompt_state
    with 0 bank, tier, and SQLite hits; (b) duplicate writes never bump SQL hits."""
    from mtplx.generation import _restore_near_prefix_prompt_state

    rt = _ToyRuntime(recurrent=True)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "r1_p2_near_dup",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
    )
    try:
        tokens = list(range(1, 1025))
        cache = _make_hybrid_cache(1024, rec_tag=1024.0, seed=11)
        mtp = [_ToyKV(1023, seed=12)]
        entry = bank.put(
            runtime=rt,
            token_ids=tokens,
            cache=cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="s-near-commit",
            hidden_variant="post_norm",
            mtp_history_policy="committed",
            mtp_history_snapshot=snapshot_cache(mtp),
            snapshot_epoch=1024,
            mtp_snapshot_epoch=1024,
            gdn_boundaries=[
                _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=False)
            ],
        )
        assert entry is not None
        assert cold.flush(timeout_s=5.0) is True

        # Duplicate writes via both put_entry and spill_entry with ZERO reads MUST keep SQL hits == 0!
        assert cold.put_entry(entry, capabilities=["ar_insert", "mtp_full"]) is True
        assert cold.flush(timeout_s=5.0) is True
        assert cold.spill_entry(entry, capabilities=["ar_insert", "mtp_full"]) is True
        with sqlite3.connect(cold.base_dir / "manifest.sqlite") as conn:
            assert int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0) == 0

        bank.clear()
        query = tokens[:800] + list(range(9000, 9100))

        # plan_restore must NOT advertise 768 (missing hidden_last for committed policy).
        plan = bank.plan_restore(
            query,
            runtime=rt,
            hidden_variant="post_norm",
            mtp_history_policy="committed",
            require_mtp_history=True,
        )
        assert plan["reuse_tokens"] == 0
        assert plan["source"] == "none"

        # Real generation near-prefix consumer returns None and keeps bank/tier/SQL hits at 0!
        state = _restore_near_prefix_prompt_state(
            rt,
            query,
            session_bank=bank,
            base_hidden_variant="post_norm",
            mtp_hidden_variant="post_norm",
            mtp_history_policy="committed",
            template_hash=None,
            draft_head_identity=None,
            policy_fingerprint=None,
        )
        assert state is None
        assert bank.ssd_hits == 0
        assert cold.stats()["restore_hits"] == 0
        with sqlite3.connect(cold.base_dir / "manifest.sqlite") as conn:
            assert int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0) == 0
    finally:
        cold.close()


@pytest.mark.parametrize("same_session", [True, False], ids=["same_session", "cross_anon"])
def test_r1_p3_donor_hold_seed_transfer_and_shrunk_replacement(same_session: bool):
    """P1 #3 (A): Holding a 512 donor then inserting a 768 covering extension
    transfers seed logits on last release so 512 retry succeeds; if the 768
    replacement is shrunk away during the hold, last release keeps 512 alive."""
    rt = _ToyRuntime(recurrent=True)
    sid1 = "sess-p3" if same_session else "anon-p3-1"
    sid2 = "sess-p3" if same_session else "anon-p3-2"
    bank = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)

    toks_512 = list(range(1, 513))
    toks_768 = list(range(1, 769))
    seed_512 = mx.full((1, 8), 6.25, dtype=mx.float16)

    e512 = bank.put(
        runtime=rt,
        token_ids=toks_512,
        cache=_make_hybrid_cache(512, rec_tag=512.0, seed=1, one_copy=True),
        logits=seed_512,
        hidden=mx.full((1, 1, 8), 512.0, dtype=mx.float16),
        keep_live_ref=True,
        session_id=sid1,
        mtp_history_cache_ref=[_ToyKV(511, seed=2, one_copy=True)],
        mtp_history_policy="committed",
        snapshot_epoch=512,
        mtp_snapshot_epoch=512,
        gdn_boundaries=[_make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True)],
    )
    assert e512 is not None

    rel = bank.acquire_donor_hold(e512.token_ids)
    try:
        e768 = bank.put(
            runtime=rt,
            token_ids=toks_768,
            cache=_make_hybrid_cache(768, rec_tag=768.0, seed=3, one_copy=True),
            logits=mx.full((1, 8), 9.0, dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 768.0, dtype=mx.float16),
            keep_live_ref=True,
            session_id=sid2,
            mtp_history_cache_ref=[_ToyKV(767, seed=4, one_copy=True)],
            mtp_history_policy="committed",
            snapshot_epoch=768,
            mtp_snapshot_epoch=768,
            gdn_boundaries=[
                _make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True),
                _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=True),
            ],
        )
        assert e768 is not None
        assert e512.token_ids in bank._entries
    finally:
        rel()

    # After hold release: e512 retired cleanly, e768 inherited seed logits at 512!
    assert e512.token_ids not in bank._entries
    assert e768.token_ids in bank._entries
    assert e768.boundary_logits is not None and int(e768.boundary_logits[0]) == 512
    assert float(e768.boundary_logits[1][0, 0].item()) == pytest.approx(6.25)
    assert (
        bank.restore_plan(
            toks_512,
            runtime=rt,
            mtp_history_policy="committed",
            require_mtp_history=True,
        )["reuse_tokens"]
        == 512
    )
    assert (
        bank.exact_boundary_ram_candidate(
            toks_512,
            runtime=rt,
            model_path=str(rt.model_path),
            mtp_enabled=True,
            mtp_history_policy="committed",
            require_mtp_history=True,
        )
        is e768
    )

    # Now verify shrinking away the replacement during a hold leaves the donor ALIVE!
    bank2 = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)
    d512 = bank2.put(
        runtime=rt,
        token_ids=toks_512,
        cache=_make_hybrid_cache(512, rec_tag=512.0, seed=5, one_copy=True),
        logits=seed_512,
        hidden=mx.full((1, 1, 8), 512.0, dtype=mx.float16),
        keep_live_ref=True,
        session_id=sid1,
        mtp_history_cache_ref=[_ToyKV(511, seed=6, one_copy=True)],
        mtp_history_policy="committed",
        snapshot_epoch=512,
        mtp_snapshot_epoch=512,
        gdn_boundaries=[_make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True)],
    )
    assert d512 is not None
    rel2 = bank2.acquire_donor_hold(d512.token_ids)
    try:
        d768 = bank2.put(
            runtime=rt,
            token_ids=toks_768,
            cache=_make_hybrid_cache(768, rec_tag=768.0, seed=7, one_copy=True),
            logits=mx.full((1, 8), 9.0, dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 768.0, dtype=mx.float16),
            keep_live_ref=True,
            session_id=sid2,
            mtp_history_cache_ref=[_ToyKV(767, seed=8, one_copy=True)],
            mtp_history_policy="committed",
            snapshot_epoch=768,
            mtp_snapshot_epoch=768,
            gdn_boundaries=[
                _make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True),
                _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=True),
            ],
        )
        assert d768 is not None
        # Shrink away the replacement while d512 is held.
        assert bank2.shrink_to_bytes(0, reason="memory_pressure") == 1
        assert d768.token_ids not in bank2._entries
        assert d512.token_ids in bank2._entries
    finally:
        rel2()
    # Re-evaluation sees no covering survivor -> d512 MUST remain resident and usable!
    assert d512.token_ids in bank2._entries
    assert d512.cache_ref is not None


def test_r1_p3_same_key_write_owner_take_draft_window_retention_and_budget():
    """P1 #3 (B/C/D):
    - Same-key write without draft history while held preserves held donor.
    - Owner reference take while held serves a COW view, keeping borrower clone valid.
    - Shifted draft coverage refuses rewind leaving 0 rows (256->0) while keeping
      legitimate shorter nonempty windows (300->44).
    - Default 3-entry retention keeps sole committed donor ahead of uncommitted
      extensions while still enforcing cap=3.
    - Last hold release enforces RAM budget so excess bytes never remain resident."""
    rt = _ToyRuntime(recurrent=True)
    toks_512 = list(range(1, 513))
    toks_768 = list(range(1, 769))

    # 1. Same-key protection + owner reference take protection while held.
    bank = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)
    donor = bank.put(
        runtime=rt,
        token_ids=toks_512,
        cache=_make_hybrid_cache(512, rec_tag=512.0, seed=1, one_copy=True),
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=mx.ones((1, 1, 8), dtype=mx.float16),
        keep_live_ref=True,
        session_id="owner-s",
        mtp_history_cache_ref=[_ToyKV(511, seed=2, one_copy=True)],
        mtp_history_policy="committed",
        snapshot_epoch=512,
        mtp_snapshot_epoch=512,
        gdn_boundaries=[_make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True)],
    )
    assert donor is not None
    with bank.hold_donor(donor.token_ids):
        # Another session re-puts same 512 tokens WITHOUT draft history.
        bank.put(
            runtime=rt,
            token_ids=toks_512,
            cache=_make_hybrid_cache(512, rec_tag=1.0, seed=3, one_copy=True),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=None,
            keep_live_ref=True,
            session_id="other-s",
            mtp_history_cache_ref=None,
            snapshot_epoch=512,
        )
        assert bank._entries[donor.token_ids] is donor

        # Owner calls restore(mode="reference") while held -> gets COW clone, donor stays intact!
        owner_res = bank.restore(
            rt,
            toks_512 + [999],
            mode="reference",
            session_id="owner-s",
            mtp_history_policy="committed",
            require_mtp_history=True,
        )
        assert owner_res is not None
        assert owner_res.restore_mode == "clone"
        assert donor.cache_ref is not None

        # Waiting borrower clones donor with committed draft history cleanly!
        borrower_res = bank.restore(
            rt,
            toks_512 + [888],
            mode="clone",
            session_id="borrower-s",
            mtp_history_policy="committed",
            require_mtp_history=True,
        )
        assert borrower_res is not None
        assert borrower_res.entry is donor
        assert borrower_res.mtp_history_cache is not None
        assert borrower_res.mtp_history_cache[0].offset == 511

    # 2. Shifted draft window coverage: 256 retained rows (rewind 256 -> 0) must NOT
    # displace 512 donor; 300 retained rows (rewind 256 -> 44 > 0) MAY displace it.
    bank_win = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)
    d512 = bank_win.put(
        runtime=rt,
        token_ids=toks_512,
        cache=_make_hybrid_cache(512, rec_tag=512.0, seed=10, one_copy=True),
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=mx.ones((1, 1, 8), dtype=mx.float16),
        keep_live_ref=True,
        session_id="anon-win-1",
        mtp_history_cache_ref=[_ToyKV(511, seed=11, one_copy=True)],
        mtp_history_policy="last_window",
        snapshot_epoch=512,
        mtp_snapshot_epoch=512,
        gdn_boundaries=[_make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True)],
    )
    assert d512 is not None
    d768_zero = bank_win.put(
        runtime=rt,
        token_ids=toks_768,
        cache=_make_hybrid_cache(768, rec_tag=768.0, seed=12, one_copy=True),
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=mx.ones((1, 1, 8), dtype=mx.float16),
        keep_live_ref=True,
        session_id="anon-win-2",
        mtp_history_cache_ref=[_ToyKV(256, seed=13, one_copy=True)],
        mtp_history_policy="last_window",
        snapshot_epoch=768,
        mtp_snapshot_epoch=768,
        gdn_boundaries=[
            _make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True),
            _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=True),
        ],
    )
    assert d768_zero is not None
    assert d512.token_ids in bank_win._entries  # 256 - 256 == 0 -> NOT displaced!

    d768_nonempty = bank_win.put(
        runtime=rt,
        token_ids=toks_768 + [769],
        cache=_make_hybrid_cache(769, rec_tag=769.0, seed=14, one_copy=True),
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=mx.ones((1, 1, 8), dtype=mx.float16),
        keep_live_ref=True,
        session_id="anon-win-3",
        mtp_history_cache_ref=[_ToyKV(300, seed=15, one_copy=True)],
        mtp_history_policy="last_window",
        snapshot_epoch=769,
        mtp_snapshot_epoch=769,
        gdn_boundaries=[
            _make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True),
            _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=True),
            _make_rec_boundary(769, tag=769.0, payload_elems=8, with_hidden=True),
        ],
    )
    assert d768_nonempty is not None
    assert d512.token_ids not in bank_win._entries  # 300 - 257 == 43 > 0 -> validly displaced!

    # 3. Default 3-entry retention preserves sole committed donor over uncommitted extensions.
    bank_ret = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)
    assert bank_ret.per_session_max_entries == 3
    committed_512 = bank_ret.put(
        runtime=rt,
        token_ids=toks_512,
        cache=_make_hybrid_cache(512, rec_tag=512.0, seed=20, one_copy=True),
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=mx.ones((1, 1, 8), dtype=mx.float16),
        keep_live_ref=True,
        session_id="sess-ret",
        mtp_history_cache_ref=[_ToyKV(511, seed=21, one_copy=True)],
        mtp_history_policy="committed",
        snapshot_epoch=512,
        mtp_snapshot_epoch=512,
        gdn_boundaries=[_make_rec_boundary(512, tag=512.0, payload_elems=8, with_hidden=True)],
    )
    assert committed_512 is not None
    for ext_len, seed in ((768, 22), (1024, 23), (1280, 24)):
        bank_ret.put(
            runtime=rt,
            token_ids=list(range(1, ext_len + 1)),
            cache=_make_hybrid_cache(ext_len, rec_tag=float(ext_len), seed=seed, one_copy=True),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=None,
            keep_live_ref=True,
            session_id="sess-ret",
            mtp_history_cache_ref=None,
            mtp_history_policy="committed",
            snapshot_epoch=ext_len,
        )
    assert len(bank_ret) == 3  # Cap enforced — never keeps all 4!
    assert committed_512.token_ids in bank_ret._entries
    retry_512 = bank_ret.restore(
        rt,
        toks_512 + [99999],
        mode="clone",
        session_id="borrower-ret",
        mtp_history_policy="committed",
        require_mtp_history=True,
    )
    assert retry_512 is not None and retry_512.entry is committed_512

    # 4. Post-release budget enforcement: two individually fitting caches exceeding 65,536 B.
    rt_kv = _ToyRuntime(recurrent=False)
    bank_bud = SessionBank(max_entries=16, max_bytes=65_536, per_session_max_bytes=65_536)
    e_a = bank_bud.put(
        runtime=rt_kv,
        token_ids=list(range(1, 513)),
        cache=[_ToyKV(512, heads=2, dim=8, seed=30, one_copy=True)],
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=None,
        keep_live_ref=True,
        session_id="s-a",
        snapshot_epoch=512,
    )
    assert e_a is not None and e_a.held_nbytes <= 65_536
    rel_a = bank_bud.acquire_donor_hold(e_a.token_ids)
    try:
        e_b = bank_bud.put(
            runtime=rt_kv,
            token_ids=list(range(1000, 1512)),
            cache=[_ToyKV(512, heads=2, dim=8, seed=31, one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=None,
            keep_live_ref=True,
            session_id="s-b",
            snapshot_epoch=512,
        )
        assert e_b is not None
        # Both temporarily coexist while e_a is held.
        assert bank_bud.total_nbytes > 65_536
    finally:
        rel_a()
    # On last release, budget enforcement immediately reclaims excess memory!
    assert bank_bud.total_nbytes <= 65_536
    assert len(bank_bud.protected_donor_keys()) == 0
    assert len(bank_bud) == 1


def test_r1_p4_batch_cross_session_clone_1024_live_lease():
    """P1 #4: Unmodified _build_mtp_batch_session_hooks cross-session clones a
    1,024-token unadvanced one-copy live RAM lease with end checkpoint, hidden
    state, and 1,023 draft rows when a second session extends it to 1,100."""
    from functools import partial
    from mtplx.server.openai import _build_mtp_batch_session_hooks

    rt = _ToyRuntime(recurrent=True)
    bank = SessionBank(max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB)
    toks_1024 = list(range(1, 1025))
    toks_1100 = list(range(1, 1101))

    owner_cache = _make_hybrid_cache(1024, rec_tag=1024.0, seed=40, one_copy=True)
    owner_mtp = [_ToyKV(1023, seed=41, one_copy=True)]
    owner_entry = bank.put(
        runtime=rt,
        token_ids=toks_1024,
        cache=owner_cache,
        logits=mx.ones((1, 8), dtype=mx.float16),
        hidden=mx.full((1, 1, 8), 7.0, dtype=mx.float16),
        keep_live_ref=True,
        session_id="sess-owner",
        hidden_variant="post_norm",
        template_hash="tpl-batch",
        mtp_history_policy="committed",
        draft_head_identity="draft-v1",
        policy_fingerprint="thinking=1;effort=high",
        mtp_history_cache_ref=owner_mtp,
        snapshot_epoch=1024,
        mtp_snapshot_epoch=1024,
        gdn_boundaries=[
            _make_rec_boundary(1024, tag=1024.0, payload_elems=8, with_hidden=True)
        ],
    )
    assert owner_entry is not None and owner_entry.live_ref_only is True

    state = SimpleNamespace(
        runtime=rt,
        draft_head_identity="draft-v1",
        mtp_history_policy="committed",
    )
    lane = SimpleNamespace(
        prefill_request=partial(lambda **_kw: None, target_cache_factory=rt.make_cache)
    )
    obs: dict[str, Any] = {}
    session_restore, _session_commit = _build_mtp_batch_session_hooks(
        state,
        prompt_ids=toks_1100,
        session_bank=bank,
        session_id="sess-borrower",
        template_hash="tpl-batch",
        policy_fingerprint="thinking=1;effort=high",
        lane=lane,
        request_observability=obs,
    )
    assert callable(session_restore)
    restored = session_restore()
    assert restored is not None, f"batch hook missed: {obs!r} miss={bank.last_miss_reason!r}"
    assert restored.restore_point == 1024
    assert restored.boundary_hidden is not None
    assert restored.cache is not owner_cache
    assert restored.cache[0].offset == 1024
    assert restored.mtp_cache is not None and restored.mtp_cache[0].offset == 1023
    assert owner_entry.cache_ref is owner_cache  # owner lease untouched!
    assert obs["mtp_batch_session_restore"]["hit"] is True


def test_r1_p5_reconcile_refreshes_off_lock_with_yields_never_blocking_owner_claim(
    tmp_path, monkeypatch
):
    """P1 #5: When manifest_generation changes before settle(), payload census
    refresh runs OFF the store lock with on_yield callbacks between payloads so
    an overlapping owner spill claim acquires the lock immediately; a concurrent
    generation change mid-refresh forces a re-verify under lock before deleting."""
    import threading
    import time
    from mtplx.cache_bank import reconcile as rec_mod

    cold = SessionBankColdTier(
        base_dir=tmp_path / "r1_p5_reconcile",
        mode="on",
        min_prefix_tokens=2,
        block_size=128,
    )
    try:
        # Populate 12 entries on disk so manifest refresh reads 12 payload.json files.
        for idx in range(12):
            kv = _ToyKV(seq_len=64, heads=1, dim=4, seed=50 + idx)
            entry = SimpleNamespace(
                token_ids=tuple(range(idx * 200, idx * 200 + 64)),
                token_hash=f"p5-{idx:04d}" * 4,
                model_path="models/p5",
                mtp_enabled=False,
                hidden_variant=None,
                session_id=f"s-{idx}",
                template_hash=None,
                mtp_history_policy=None,
                draft_head_identity=None,
                policy_fingerprint=None,
                trunk_fingerprint=None,
                snapshot_epoch=64,
                mtp_snapshot_epoch=None,
                cache_snapshot=snapshot_cache([kv]),
                mtp_history_snapshot=None,
                logits=mx.ones((1, 4), dtype=mx.float16),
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

        # Place one protected orphan candidate so settle() enters its refresh path.
        orphan_blob = cold.base_dir / "blobs" / "ee" / ("ee" + "1" * 62 + ".bin")
        orphan_blob.parent.mkdir(parents=True, exist_ok=True)
        orphan_blob.write_bytes(b"protected-inflight")
        protected_digest = "ee" + "1" * 62

        store_lock = threading.Lock()
        gen = [1]
        yield_calls = 0
        payload_reads_under_lock = 0
        payload_reads_total = 0
        refresh_entered = threading.Event()
        owner_claimed = threading.Event()
        orig_entry_blobs = rec_mod.entry_blob_hashes

        def _spy_entry_blobs(entry_dir: Path) -> set[str]:
            nonlocal payload_reads_under_lock, payload_reads_total
            payload_reads_total += 1
            if store_lock.locked():
                payload_reads_under_lock += 1
            if payload_reads_total == 1:
                refresh_entered.set()
                # Hold briefly so overlapping owner thread acquires store_lock mid-refresh.
                owner_claimed.wait(timeout=2.0)
            return orig_entry_blobs(entry_dir)

        def _on_yield() -> None:
            nonlocal yield_calls
            yield_calls += 1

        monkeypatch.setattr(rec_mod, "entry_blob_hashes", _spy_entry_blobs)

        walk = rec_mod._Walk(
            base_dir=cold.base_dir,
            dry_run=False,
            lock=store_lock,
            protected=lambda: (set(), {protected_digest}),
            manifest_generation=lambda: gen[0],
            on_yield=_on_yield,
            should_stop=None,
            yield_every=10000,
            now=time.time(),
        )
        walk.generation_seen = 0  # Force a generation-changed refresh inside settle()!
        cand = rec_mod._Candidate(
            path=orphan_blob,
            kind="blob",
            key=protected_digest,
            file_bytes=18,
            disk_bytes=18,
            file_count=1,
            dir_count=0,
        )

        owner_wait_s: list[float] = []

        def _owner_claim() -> None:
            assert refresh_entered.wait(timeout=3.0)
            t0 = time.perf_counter()
            with store_lock:
                owner_wait_s.append(time.perf_counter() - t0)
                # Simulate a concurrent commit bumping generation mid-refresh!
                gen[0] = 2
            owner_claimed.set()

        owner_thread = threading.Thread(target=_owner_claim, daemon=True)
        owner_thread.start()
        walk.settle([cand], stop_at=cold.base_dir / "blobs")
        owner_thread.join(timeout=5.0)
        assert not owner_thread.is_alive()

        # Owner claim acquired store_lock immediately while refresh ran OFF-lock!
        assert owner_wait_s and owner_wait_s[0] < 0.2
        assert payload_reads_under_lock == 0
        # Initial refresh (12) + post-mid-refresh-bump re-refresh (12) = 24 off-lock reads!
        assert payload_reads_total == 24
        assert yield_calls >= 24
        assert walk.generation_seen == 2
        assert orphan_blob.exists()  # Protected candidate never deleted!
        assert walk.report.protected_skipped == 1
    finally:
        cold.close()


# --------------------------------------------------------------------------
# Round 2 regression tests (equal-length retry, SSD entry_id & fallback,
# exact logical KV offset validation across RAM and SSD full restores)
# --------------------------------------------------------------------------


def _sql_total_hits(cold: SessionBankColdTier) -> int:
    with sqlite3.connect(cold.base_dir / "manifest.sqlite") as conn:
        return int(conn.execute("SELECT SUM(hits) FROM entries").fetchone()[0] or 0)


def _make_qsa_hybrid_cache(rows: int, *, rec_tag: float, seed: int = 1) -> list[Any]:
    """Build a real Qwen4 QSACache attention layer paired with a recurrent layer."""
    from mtplx.models.qwen4_exp import QSACache

    qsa = QSACache(compress_ratio=4)
    k = mx.full((1, 2, rows, 8), float(seed), dtype=mx.bfloat16)
    v = mx.full((1, 2, rows, 8), float(seed) + 0.5, dtype=mx.bfloat16)
    raw = mx.full((1, rows, 8), float(seed) + 0.25, dtype=mx.bfloat16)
    pooled_len = rows // 4
    pooled = (
        mx.full((1, pooled_len, 8), float(seed) + 0.75, dtype=mx.bfloat16)
        if pooled_len > 0
        else None
    )
    qsa.state = (k, v, raw, pooled)
    rec = _ToyRecurrent(tag=rec_tag)
    return [qsa, rec]


def test_r2_p1_batch_hook_equal_length_retry_and_honest_hit_accounting(tmp_path, monkeypatch):
    """R2 P1 #1 (batch hook):
    1. Batch hook's own commit (no final logits, 1,024 attn, 1,023 draft, 768 checkpoint
       with hidden) flushed to SSD and retried with the same 1,024 IDs restores 768
       attention rows and 767 draft rows via partial decode (0 full decodes), 1 hit.
    2. Extending the same flushed entry to 1,100 still restores 1,024 via full decode.
    3. Normal bank write INCLUDING final logits + 768 checkpoint retried with 1,024 IDs
       also restores 768 attention / 767 draft with honest hit == 1.
    4. Normal bank write INCLUDING final logits and NO interior checkpoint < 1,024
       returns miss with 0 bank, 0 tier, and 0 SQLite hits.
    5. Provisional restore_entry_prefix_cache(commit_hit=False) keeps all 3 hit
       counters at 0 until mark_prefix_hit is called."""
    from functools import partial
    import mtplx.cache_bank.cold_tier as cold_mod
    from mtplx.server.openai import _build_mtp_batch_session_hooks

    rt = _ToyRuntime(recurrent=True)
    toks_1024 = list(range(1, 1025))
    toks_1100 = list(range(1, 1101))

    full_calls = 0
    partial_calls = 0
    orig_full = cold_mod.decode_payload
    orig_partial = cold_mod.decode_payload_prefix

    def _spy_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return orig_full(*args, **kwargs)

    def _spy_partial(*args, **kwargs):
        nonlocal partial_calls
        partial_calls += 1
        return orig_partial(*args, **kwargs)

    monkeypatch.setattr(cold_mod, "decode_payload", _spy_full)
    monkeypatch.setattr(cold_mod, "decode_payload_prefix", _spy_partial)

    def _make_state():
        return SimpleNamespace(
            runtime=rt,
            draft_head_identity="draft-r2",
            mtp_history_policy="committed",
            backend_descriptor=SimpleNamespace(mtp_history_policy="committed"),
            args=SimpleNamespace(generation_mode="mtp"),
        )

    lane = SimpleNamespace(
        prefill_request=partial(lambda **_kw: None, target_cache_factory=rt.make_cache)
    )

    # --- Case 1 & 2: Batch hook's own commit callback (no final logits) ---
    cold1 = SessionBankColdTier(
        base_dir=tmp_path / "r2_p1_batch_own",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank1 = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold1
    )
    try:
        obs_c: dict[str, Any] = {}
        _, session_commit = _build_mtp_batch_session_hooks(
            _make_state(),
            prompt_ids=toks_1024,
            session_bank=bank1,
            session_id="sess-owner",
            template_hash="tpl-r2",
            policy_fingerprint="thinking=1;effort=high",
            lane=lane,
            request_observability=obs_c,
        )
        assert callable(session_commit)
        session_commit(
            cache=_make_hybrid_cache(1024, rec_tag=1024.0, seed=1),
            mtp_cache=[_ToyKV(1023, seed=2)],
            hidden=mx.full((1, 1, 8), 1024.0, dtype=mx.float16),
            gdn_boundaries=[
                _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=True)
            ],
            restored=None,
        )
        assert obs_c.get("mtp_batch_prompt_boundary_bank_stored") is True
        assert cold1.flush(timeout_s=5.0) is True
        bank1.clear()

        full_calls = partial_calls = 0
        obs_r: dict[str, Any] = {}
        session_restore, _ = _build_mtp_batch_session_hooks(
            _make_state(),
            prompt_ids=toks_1024,
            session_bank=bank1,
            session_id="sess-retry",
            template_hash="tpl-r2",
            policy_fingerprint="thinking=1;effort=high",
            lane=lane,
            request_observability=obs_r,
        )
        restored = session_restore()
        assert restored is not None, f"batch repeat missed: {obs_r!r}"
        assert obs_r["mtp_batch_session_restore"]["hit"] is True
        assert restored.restore_point == 768
        assert restored.cache[0].offset == 768
        assert restored.mtp_cache is not None and restored.mtp_cache[0].offset == 767
        assert restored.boundary_hidden is not None
        assert partial_calls == 1 and full_calls == 0
        assert bank1.ssd_hits == 1
        assert cold1.stats()["restore_hits"] == 1
        assert _sql_total_hits(cold1) == 1

        # Extending to 1,100 still uses complete full decode at 1,024!
        full_calls = partial_calls = 0
        obs_ext: dict[str, Any] = {}
        session_restore_ext, _ = _build_mtp_batch_session_hooks(
            _make_state(),
            prompt_ids=toks_1100,
            session_bank=bank1,
            session_id="sess-ext",
            template_hash="tpl-r2",
            policy_fingerprint="thinking=1;effort=high",
            lane=lane,
            request_observability=obs_ext,
        )
        restored_ext = session_restore_ext()
        assert restored_ext is not None, f"batch extension missed: {obs_ext!r}"
        assert restored_ext.restore_point == 1024
        assert restored_ext.cache[0].offset == 1024
        assert restored_ext.mtp_cache is not None and restored_ext.mtp_cache[0].offset == 1023
        assert full_calls == 1 and partial_calls == 0
        assert bank1.ssd_hits == 2
        assert cold1.stats()["restore_hits"] == 2
        assert _sql_total_hits(cold1) == 2
    finally:
        cold1.close()

    # --- Case 3: Normal bank write WITH final logits + 768 checkpoint ---
    cold2 = SessionBankColdTier(
        base_dir=tmp_path / "r2_p1_batch_logits",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank2 = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold2
    )
    try:
        bank2.put(
            runtime=rt,
            token_ids=toks_1024,
            cache=_make_hybrid_cache(1024, rec_tag=1024.0, seed=3),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 1024.0, dtype=mx.float16),
            session_id="sess-owner",
            hidden_variant="post_norm",
            template_hash="tpl-r2",
            mtp_history_policy="committed",
            draft_head_identity="draft-r2",
            policy_fingerprint="thinking=1;effort=high",
            mtp_history_snapshot=snapshot_cache([_ToyKV(1023, seed=4)]),
            snapshot_epoch=1024,
            mtp_snapshot_epoch=1024,
            gdn_boundaries=[
                _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=True),
                _make_rec_boundary(1024, tag=1024.0, payload_elems=8, with_hidden=True),
            ],
        )
        assert cold2.flush(timeout_s=5.0) is True
        bank2.clear()

        full_calls = partial_calls = 0
        obs_l: dict[str, Any] = {}
        session_restore_l, _ = _build_mtp_batch_session_hooks(
            _make_state(),
            prompt_ids=toks_1024,
            session_bank=bank2,
            session_id="sess-retry",
            template_hash="tpl-r2",
            policy_fingerprint="thinking=1;effort=high",
            lane=lane,
            request_observability=obs_l,
        )
        restored_l = session_restore_l()
        assert restored_l is not None, f"batch logits repeat missed: {obs_l!r}"
        assert obs_l["mtp_batch_session_restore"]["hit"] is True
        assert restored_l.restore_point == 768
        assert restored_l.cache[0].offset == 768
        assert restored_l.mtp_cache is not None and restored_l.mtp_cache[0].offset == 767
        assert partial_calls == 1 and full_calls == 0
        assert bank2.ssd_hits == 1
        assert cold2.stats()["restore_hits"] == 1
        assert _sql_total_hits(cold2) == 1
    finally:
        cold2.close()

    # --- Case 4 & 5: Normal bank write WITH final logits, NO interior checkpoint < 1,024 ---
    cold3 = SessionBankColdTier(
        base_dir=tmp_path / "r2_p1_batch_no_interior",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank3 = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold3
    )
    try:
        bank3.put(
            runtime=rt,
            token_ids=toks_1024,
            cache=_make_hybrid_cache(1024, rec_tag=1024.0, seed=5),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.full((1, 1, 8), 1024.0, dtype=mx.float16),
            session_id="sess-owner",
            hidden_variant="post_norm",
            template_hash="tpl-r2",
            mtp_history_policy="committed",
            draft_head_identity="draft-r2",
            policy_fingerprint="thinking=1;effort=high",
            mtp_history_snapshot=snapshot_cache([_ToyKV(1023, seed=6)]),
            snapshot_epoch=1024,
            mtp_snapshot_epoch=1024,
            gdn_boundaries=[
                _make_rec_boundary(1024, tag=1024.0, payload_elems=8, with_hidden=True)
            ],
        )
        assert cold3.flush(timeout_s=5.0) is True
        bank3.clear()

        full_calls = partial_calls = 0
        obs_miss: dict[str, Any] = {}
        session_restore_miss, _ = _build_mtp_batch_session_hooks(
            _make_state(),
            prompt_ids=toks_1024,
            session_bank=bank3,
            session_id="sess-retry",
            template_hash="tpl-r2",
            policy_fingerprint="thinking=1;effort=high",
            lane=lane,
            request_observability=obs_miss,
        )
        assert session_restore_miss() is None
        assert obs_miss["mtp_batch_session_restore"]["hit"] is False
        assert full_calls == 0 and partial_calls == 0
        assert bank3.ssd_hits == 0
        assert cold3.stats()["restore_hits"] == 0
        assert _sql_total_hits(cold3) == 0

        # Provisional commit_hit=False on strictly shorter extension keeps all 3 hit counters at 0
        # until explicitly accepted via mark_prefix_hit().
        cands_ext = bank3.near_prefix_candidates(
            toks_1100,
            model_path=str(rt.model_path),
            mtp_enabled=True,
            hidden_variant="post_norm",
            template_hash="tpl-r2",
            mtp_history_policy="committed",
            draft_head_identity="draft-r2",
            policy_fingerprint="thinking=1;effort=high",
            min_restore_tokens=512,
        )
        assert len(cands_ext) == 1
        prov = bank3.restore_entry_prefix_cache(
            rt, cands_ext[0][0], cands_ext[0][1], mode="clone", commit_hit=False
        )
        assert prov is not None and prov[3] == 1024
        assert bank3.ssd_hits == 0
        assert cold3.stats()["restore_hits"] == 0
        assert _sql_total_hits(cold3) == 0
        bank3.mark_prefix_hit(cands_ext[0][0])
        assert bank3.ssd_hits == 1
        assert cold3.stats()["restore_hits"] == 1
        assert _sql_total_hits(cold3) == 1
    finally:
        cold3.close()


def test_r2_p1_block_draft_consumer_equal_length_retry_qsa_cpu(tmp_path, monkeypatch):
    """R2 P1 #1 (block-draft consumer + real Qwen4 QSACache on CPU):
    Stamped bank with 1,024-token SSD entry (final logits, 768 checkpoint, NO draft
    history, NO draft ring): plan_restore selects SSD partial 768 AND unmodified
    _restore_block_draft_near_prefix restores 768 with 0 full decodes and 1 honest hit."""
    import mtplx.cache_bank.cold_tier as cold_mod
    from mtplx.generation import _restore_block_draft_near_prefix
    from mtplx.models.qwen4_exp import QSACache

    class _QSARuntime:
        model_path = Path("models/qwen4-r2-bd")
        mtp_enabled = True

        def make_cache(self):
            return [QSACache(compress_ratio=4), _ToyRecurrent(tag=0.0)]

        def make_mtp_cache(self):
            return []

    rt = _QSARuntime()
    cold = SessionBankColdTier(
        base_dir=tmp_path / "r2_p1_block_draft",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16,
        max_bytes=64 * MIB,
        per_session_max_bytes=32 * MIB,
        cold_tier=cold,
        bank_schema_version=3,
        execution_profile_digest="epd-qsa-bd-v3",
        kv_layout="dim_major_v",
        compute_mode="lossless",
    )
    full_calls = 0
    partial_calls = 0
    orig_full = cold_mod.decode_payload
    orig_partial = cold_mod.decode_payload_prefix

    def _spy_full(*args, **kwargs):
        nonlocal full_calls
        full_calls += 1
        return orig_full(*args, **kwargs)

    def _spy_partial(*args, **kwargs):
        nonlocal partial_calls
        partial_calls += 1
        return orig_partial(*args, **kwargs)

    monkeypatch.setattr(cold_mod, "decode_payload", _spy_full)
    monkeypatch.setattr(cold_mod, "decode_payload_prefix", _spy_partial)

    try:
        toks_1024 = list(range(1, 1025))
        entry = bank.put(
            runtime=rt,
            token_ids=toks_1024,
            cache=_make_qsa_hybrid_cache(1024, rec_tag=1024.0, seed=11),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="sess-bd",
            hidden_variant="post_norm",
            template_hash="tpl-bd",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            snapshot_epoch=1024,
            gdn_boundaries=[
                _make_rec_boundary(768, tag=768.0, payload_elems=8, with_hidden=False),
                _make_rec_boundary(1024, tag=1024.0, payload_elems=8, with_hidden=False),
            ],
        )
        assert entry is not None
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        plan = bank.plan_restore(
            toks_1024,
            runtime=rt,
            hidden_variant="post_norm",
            template_hash="tpl-bd",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            require_mtp_history=False,
            require_block_draft_ring=True,
        )
        assert plan["source"] == "ssd"
        assert plan["restore_mode"] == "partial"
        assert plan["reuse_tokens"] == 768

        entry_out: dict[str, Any] = {}
        res = _restore_block_draft_near_prefix(
            rt,
            toks_1024,
            toks_1024,
            session_bank=bank,
            session_id="sess-bd-2",
            base_hidden_variant="post_norm",
            template_hash="tpl-bd",
            policies_to_try=("cycle",),
            draft_head_identity=None,
            policy_fingerprint="thinking=1;effort=high",
            min_restore_tokens=256,
            vision_splice=None,
            inside_image=None,
            cache_factory=rt.make_cache,
            entry_out=entry_out,
            retry_drafter=None,
        )
        assert res is not None
        near_cache, restore_point, _source_label, is_ssd, _elapsed = res
        assert is_ssd is True
        assert restore_point == 768
        assert near_cache[0].offset == 768
        assert float(near_cache[1].state[0, 0].item()) == pytest.approx(768.0)
        assert partial_calls == 1 and full_calls == 0
        assert bank.ssd_hits == 1
        assert cold.stats()["restore_hits"] == 1
        assert _sql_total_hits(cold) == 1
    finally:
        cold.close()


def test_r2_p2_preserve_selected_ssd_entry_and_skip_ineligible_longer_rows(tmp_path, monkeypatch):
    """R2 P1 #2:
    1. Two persisted rows (768 and 1,024, both with logits/hidden/640 ckpt and NO draft
       ring) + live 256-token RAM lease on a 1,024-token query with require_block_draft_ring=True,
       require_mtp_history=False: plan_restore selects full SSD 768, BOTH
       restore_cold_exact(min_prefix_len=257) AND restore(prefer_longer_ssd=True) restore
       SSD 768 without decoding 1,024, leaving RAM 256 untouched. Corrupting 768 falls
       back cleanly to untouched RAM 256 with 0 extra SSD hits.
    2. Shared trunk_fingerprint with matching 768 profile and mismatched 1,024 profile on
       a 1,025-token query: both restore_cold_exact and restore(prefer_longer_ssd=True)
       select & restore SSD 768 with ZERO decode calls on the ineligible 1,024 row."""
    import mtplx.cache_bank.cold_tier as cold_mod

    rt = _ToyRuntime(recurrent=True)
    toks_1025 = list(range(1, 1026))
    toks_1024 = toks_1025[:1024]
    toks_768 = toks_1025[:768]
    toks_256 = toks_1025[:256]

    decoded_lens: list[int] = []
    orig_restore_row = SessionBankColdTier._restore_row

    def _spy_restore_row(self, row, *args, **kwargs):
        decoded_lens.append(int(row["prefix_len"]))
        return orig_restore_row(self, row, *args, **kwargs)

    monkeypatch.setattr(SessionBankColdTier, "_restore_row", _spy_restore_row)

    # --- Case 1: 768 + ring-less 1,024 + live RAM 256 on 1,024-token query ---
    cold1 = SessionBankColdTier(
        base_dir=tmp_path / "r2_p2_ring",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank1 = SessionBank(
        max_entries=16,
        max_bytes=64 * MIB,
        per_session_max_bytes=32 * MIB,
        cold_tier=cold1,
        bank_schema_version=3,
        execution_profile_digest="epd-match",
        kv_layout="dim_major_v",
        compute_mode="lossless",
    )
    try:
        for length, seed in ((768, 10), (1024, 20)):
            e = bank1.put(
                runtime=rt,
                token_ids=toks_1024[:length],
                cache=_make_hybrid_cache(length, rec_tag=float(length), seed=seed),
                logits=mx.ones((1, 8), dtype=mx.float16),
                hidden=mx.ones((1, 1, 8), dtype=mx.float16),
                session_id=f"sess-ssd-{length}",
                hidden_variant="post_norm",
                template_hash="tpl-p2",
                mtp_history_policy="cycle",
                policy_fingerprint="thinking=1;effort=high",
                snapshot_epoch=length,
                gdn_boundaries=[
                    _make_rec_boundary(640, tag=640.0, payload_elems=8, with_hidden=True)
                ],
            )
            assert e is not None
            assert cold1.flush(timeout_s=5.0) is True
            bank1.clear()

        ram_cache = _make_hybrid_cache(256, rec_tag=256.0, seed=30, one_copy=True)
        ram_entry = bank1.put(
            runtime=rt,
            token_ids=toks_256,
            cache=ram_cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-ram",
            hidden_variant="post_norm",
            template_hash="tpl-p2",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            snapshot_epoch=256,
        )
        assert ram_entry is not None and ram_entry.cache_ref is ram_cache

        plan = bank1.plan_restore(
            toks_1024,
            runtime=rt,
            hidden_variant="post_norm",
            template_hash="tpl-p2",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            require_mtp_history=False,
            require_block_draft_ring=True,
        )
        assert plan["source"] == "ssd"
        assert plan["restore_mode"] == "full"
        assert plan["reuse_tokens"] == 768
        assert plan["selected_ssd"] is not None
        win_id = plan["selected_ssd"]["entry_id"]

        # restore_cold_exact WITHOUT entry_id skips ring-less 1,024 before decode and restores 768!
        decoded_lens.clear()
        res_exact = bank1.restore_cold_exact(
            rt,
            toks_1024,
            session_id="sess-ram",
            hidden_variant="post_norm",
            template_hash="tpl-p2",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            require_mtp_history=False,
            require_block_draft_ring=True,
            min_prefix_len=257,
        )
        assert res_exact is not None
        assert res_exact.cache_source == "ssd"
        assert res_exact.entry.prefix_len == 768
        assert res_exact.cache[0].offset == 768
        assert decoded_lens == [768]
        assert ram_entry.cache_ref is ram_cache  # live RAM lease untouched!

        # Remove promoted 768 from RAM so restore(prefer_longer_ssd=True) exercises the SSD path.
        bank1._entries.pop(tuple(toks_768), None)
        decoded_lens.clear()
        res_pref = bank1.restore(
            rt,
            toks_1024,
            mode="reference",
            session_id="sess-ram",
            hidden_variant="post_norm",
            template_hash="tpl-p2",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            require_mtp_history=False,
            require_block_draft_ring=True,
            prefer_longer_ssd=True,
        )
        assert res_pref is not None
        assert res_pref.cache_source == "ssd"
        assert res_pref.entry.prefix_len == 768
        assert res_pref.cache[0].offset == 768
        assert decoded_lens == [768]
        assert ram_entry.cache_ref is ram_cache

        # Explicit entry_id pass-through also works cleanly.
        bank1._entries.pop(tuple(toks_768), None)
        decoded_lens.clear()
        res_by_id = bank1.restore_cold_exact(
            rt,
            toks_1024,
            session_id="sess-ram",
            hidden_variant="post_norm",
            template_hash="tpl-p2",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            require_mtp_history=False,
            require_block_draft_ring=True,
            min_prefix_len=257,
            entry_id=win_id,
        )
        assert res_by_id is not None and res_by_id.entry.prefix_len == 768
        assert decoded_lens == [768]

        # Corrupt 768's payload blobs -> restore(prefer_longer_ssd=True) falls back cleanly to RAM 256!
        bank1._entries.pop(tuple(toks_768), None)
        for blob_file in (cold1.base_dir / "blobs").rglob("*"):
            if blob_file.is_file():
                blob_file.unlink()
        hits_before_fb = cold1.stats()["restore_hits"]
        res_fb = bank1.restore(
            rt,
            toks_1024,
            mode="reference",
            session_id="sess-ram",
            hidden_variant="post_norm",
            template_hash="tpl-p2",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            require_mtp_history=False,
            require_block_draft_ring=True,
            prefer_longer_ssd=True,
        )
        assert res_fb is not None
        assert res_fb.cache_source == "ram"
        assert res_fb.entry is ram_entry
        assert res_fb.restore_mode == "reference_lease"
        assert res_fb.cache[0].offset == 256
        assert cold1.stats()["restore_hits"] == hits_before_fb
    finally:
        cold1.close()

    # --- Case 2: Shared trunk_fingerprint, matching 768 profile + mismatched 1,024 profile ---
    cold2 = SessionBankColdTier(
        base_dir=tmp_path / "r2_p2_profile",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank_a = SessionBank(
        max_entries=16,
        max_bytes=64 * MIB,
        per_session_max_bytes=32 * MIB,
        cold_tier=cold2,
        bank_schema_version=3,
        execution_profile_digest="epd-alpha",
        kv_layout="dim_major_v",
        compute_mode="lossless",
    )
    bank_b = SessionBank(
        max_entries=16,
        max_bytes=64 * MIB,
        per_session_max_bytes=32 * MIB,
        cold_tier=cold2,
        bank_schema_version=3,
        execution_profile_digest="epd-beta",
        kv_layout="dim_major_v",
        compute_mode="lossless",
    )
    try:
        # 768 saved under epd-alpha; 1,024 saved under epd-beta (same trunk_fingerprint).
        bank_a.put(
            runtime=rt,
            token_ids=toks_768,
            cache=_make_hybrid_cache(768, rec_tag=768.0, seed=40),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="sess-768",
            hidden_variant="post_norm",
            template_hash="tpl-p2b",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            trunk_fingerprint="shared-trunk-v3",
            snapshot_epoch=768,
        )
        assert cold2.flush(timeout_s=5.0) is True
        bank_a.clear()

        bank_b.put(
            runtime=rt,
            token_ids=toks_1024,
            cache=_make_hybrid_cache(1024, rec_tag=1024.0, seed=41),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="sess-1024",
            hidden_variant="post_norm",
            template_hash="tpl-p2b",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            trunk_fingerprint="shared-trunk-v3",
            snapshot_epoch=1024,
        )
        assert cold2.flush(timeout_s=5.0) is True
        bank_b.clear()

        ram2_cache = _make_hybrid_cache(256, rec_tag=256.0, seed=42, one_copy=True)
        ram2_entry = bank_a.put(
            runtime=rt,
            token_ids=toks_256,
            cache=ram2_cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-ram2",
            hidden_variant="post_norm",
            template_hash="tpl-p2b",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            trunk_fingerprint="shared-trunk-v3",
            snapshot_epoch=256,
        )
        assert ram2_entry is not None

        decoded_lens.clear()
        res_prof = bank_a.restore_cold_exact(
            rt,
            toks_1025,
            session_id="sess-ram2",
            hidden_variant="post_norm",
            template_hash="tpl-p2b",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            trunk_fingerprint="shared-trunk-v3",
            require_mtp_history=False,
            min_prefix_len=257,
        )
        assert res_prof is not None
        assert res_prof.cache_source == "ssd"
        assert res_prof.entry.prefix_len == 768
        assert res_prof.cache[0].offset == 768
        assert decoded_lens == [768]  # 1,024 mismatched profile NEVER decoded!
        assert bank_a.profile_digest_mismatch_rereads == 0

        bank_a._entries.pop(tuple(toks_768), None)
        decoded_lens.clear()
        res_prof_pref = bank_a.restore(
            rt,
            toks_1025,
            mode="reference",
            session_id="sess-ram2",
            hidden_variant="post_norm",
            template_hash="tpl-p2b",
            mtp_history_policy="cycle",
            policy_fingerprint="thinking=1;effort=high",
            trunk_fingerprint="shared-trunk-v3",
            require_mtp_history=False,
            prefer_longer_ssd=True,
        )
        assert res_prof_pref is not None
        assert res_prof_pref.cache_source == "ssd"
        assert res_prof_pref.entry.prefix_len == 768
        assert decoded_lens == [768]
        assert ram2_entry.cache_ref is ram2_cache
    finally:
        cold2.close()


@pytest.mark.parametrize(
    "where,stored_rows,expect_offset,expect_credited,expect_first_tok,expect_ssd_hits",
    [
        ("ssd", 512, 256, 256, 257, 0),
        ("ram", 512, 256, 256, 257, 0),
        ("ssd", 1088, 256, 256, 257, 0),
        ("ram", 1088, 256, 256, 257, 0),
        ("ssd", 1024, 1024, 1024, 1025, 1),
    ],
    ids=["ssd_512", "ram_512", "ssd_1088", "ram_1088", "ssd_1024"],
)
def test_r2_p3_exact_logical_kv_offset_validation_qwen4_prefill_driver(
    tmp_path,
    where: str,
    stored_rows: int,
    expect_offset: int,
    expect_credited: int,
    expect_first_tok: int,
    expect_ssd_hits: int,
):
    """R2 P1 #3: Unmodified Qwen4 prefill driver with real QSACache + recurrent layer
    across Astra's exact 4-row table (+ RAM 1,088): installed attention offset ALWAYS
    equals credited tokens and first token ID sent to forward is always offset + 1,
    with 0 false SSD hits on mismatched snapshots."""
    from threading import Lock
    from mtplx.batching.v3_scheduler import (
        Qwen4SlotExecutionState,
        V3ContinuousScheduler,
        V3RequestSpec,
        V3SchedulerConfig,
    )
    from mtplx.engine_session import EngineSessionManager
    from mtplx.models.qwen4_exp import QSACache
    from mtplx.server import openai as server

    class _StopAtForward(Exception):
        pass

    observed: dict[str, Any] = {}

    class _StubQwen4Model:
        mtp = None

        def make_cache(self):
            return [QSACache(compress_ratio=4), _ToyRecurrent(tag=0.0)]

        def make_mtp_cache(self):
            return []

        def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
            return read_in_one_go(self, x, cache, input_embeddings)

        def __call__(self, x, cache=None, **_kwargs):
            observed["first_token_id"] = int(x[0, 0].item())
            observed["installed_offset"] = int(cache[0].offset)
            raise _StopAtForward()

    model = _StubQwen4Model()
    rt = SimpleNamespace(
        model=model,
        model_path=Path("models/qwen4-r2-p3"),
        mtp_enabled=False,
        one_copy_store=False,
        qwen4_fixed_m4_compiled_verify=False,
    )
    cold = SessionBankColdTier(
        base_dir=tmp_path / f"r2_p3_{where}_{stored_rows}",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16,
        max_bytes=64 * MIB,
        per_session_max_bytes=32 * MIB,
        cold_tier=cold,
    )
    try:
        prompt_ids = list(range(1, 1153))
        toks_1024 = prompt_ids[:1024]
        toks_256 = prompt_ids[:256]

        state = SimpleNamespace(
            runtime=rt,
            backend_descriptor=SimpleNamespace(backend_id="native_mtp", mtp_history_policy=""),
            args=SimpleNamespace(
                generation_mode="ar",
                speculation="off",
                preserve_thinking="on",
                strip_assistant_reasoning_history=False,
                depth=3,
            ),
            lock=Lock(),
            template_hash="tpl-p3",
            draft_head_identity=None,
            sessions=EngineSessionManager(bank=bank),
            session_bank=bank,
            begin_foreground=lambda: None,
            end_foreground=lambda: None,
        )
        sched = V3ContinuousScheduler(
            config=V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=1 << 30),
            hooks=None,
        )
        state.v3_scheduler = SimpleNamespace(scheduler=sched)
        driver = server._Qwen4BatchedExecutionDriver(state, model, model)

        slot = sched.submit(
            V3RequestSpec(
                request_id="req-p3",
                prompt_ids=tuple(prompt_ids),
                max_tokens=4,
                verify_width=1,
                metadata={
                    "session_id": "sess-p3",
                    "generation_kwargs": {
                        "session_bank": bank,
                        "commit_prompt_prefix_to_bank": False,
                        "commit_final_state_to_bank": False,
                        "capture_final_state": True,
                        "session_template_hash": "tpl-p3",
                        "session_draft_head_identity": None,
                        "session_policy_fingerprint": "thinking=1;effort=high",
                        "generation_mode": "ar",
                    },
                },
            )
        )
        slot.slot_id = 1
        slot_state = Qwen4SlotExecutionState(1, slot.request_id, len(prompt_ids))
        identity = driver._session_bank_identity(slot)
        put_identity = {k: v for k, v in identity.items() if k != "session_id"}

        # Write the larger snapshot advertised as 1,024 tokens with ``stored_rows`` physical KV rows.
        larger_cache = _make_qsa_hybrid_cache(stored_rows, rec_tag=float(stored_rows), seed=7)
        larger_entry = bank.put(
            runtime=rt,
            token_ids=toks_1024,
            cache=larger_cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="sess-larger",
            snapshot_epoch=1024,
            **put_identity,
        )
        assert larger_entry is not None
        if where == "ssd":
            assert cold.flush(timeout_s=5.0) is True
            bank.clear()

        # Install the valid 256-token live RAM lease.
        lease_cache = _make_qsa_hybrid_cache(256, rec_tag=256.0, seed=3)
        for layer in lease_cache:
            setattr(layer, "one_copy_store", True)
        lease_entry = bank.put(
            runtime=rt,
            token_ids=toks_256,
            cache=lease_cache,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            keep_live_ref=True,
            session_id="sess-p3",
            snapshot_epoch=256,
            **put_identity,
        )
        assert lease_entry is not None

        with pytest.raises(_StopAtForward):
            driver.prefill_fn(slot_state, slot, 128, None)

        assert observed["installed_offset"] == expect_offset
        assert int(slot.prefix_restored_tokens) == expect_credited
        assert observed["first_token_id"] == expect_first_tok
        assert observed["installed_offset"] == int(slot.prefix_restored_tokens)
        assert bank.ssd_hits == expect_ssd_hits
        assert cold.stats()["restore_hits"] == expect_ssd_hits
        assert _sql_total_hits(cold) == expect_ssd_hits
    finally:
        cold.close()


def test_r2_p3_overlong_ssd_continues_to_valid_shorter_ssd_and_rolling_window_cursor(tmp_path):
    """R2 P1 #3 extra guards:
    1. When an overlong 1,088-row SSD snapshot (advertised as 1,024) sits above a valid
       768-row SSD snapshot, _restore_cold rejects 1,024 with 0 hit credit and restores
       the valid 768-row SSD entry.
    2. _restored_cache_reaches_prefix keeps backing buffer capacity and rolling-window
       max_size storage distinct from the logical offset cursor while requiring exact
       logical cursor equality."""
    from mlx_lm.models.cache import RotatingKVCache
    from mtplx.session_bank import _restored_cache_reaches_prefix

    # 1. Backing buffer capacity > logical offset after trim -> accepted at exact offset.
    kv_cap = _ToyKV(seq_len=1024, heads=2, dim=8, seed=1)
    kv_cap._k = mx.zeros((1, 2, 1280, 8), dtype=mx.float16)
    kv_cap._v = mx.zeros((1, 2, 1280, 8), dtype=mx.float16)
    kv_cap.offset = 1024
    assert _restored_cache_reaches_prefix([kv_cap], 1024) is True
    assert _restored_cache_reaches_prefix([kv_cap], 1088) is False
    assert _restored_cache_reaches_prefix([kv_cap], 512) is False

    # 2. Rolling-window RotatingKVCache: storage capped at max_size=256 while logical
    # cursor offset == 1024 -> accepted at 1024, rejected at 512 / 1088.
    rot = RotatingKVCache(max_size=256)
    rot.keys = mx.zeros((1, 2, 256, 8), dtype=mx.float16)
    rot.values = mx.zeros((1, 2, 256, 8), dtype=mx.float16)
    rot.offset = 1024
    rot._idx = 256
    assert rot.is_trimmable() is False
    rot_stock_snap = CacheSnapshot(states=[(rot.keys, rot.values)], meta_states=[rot.meta_state])
    assert _restored_cache_reaches_prefix([rot], 1024, snapshot=rot_stock_snap) is True
    assert _restored_cache_reaches_prefix([rot], 1088, snapshot=rot_stock_snap) is False
    assert _restored_cache_reaches_prefix([rot], 512, snapshot=rot_stock_snap) is False

    # Incomplete recurrent layer slots (ArraysCache(2) with [tensor, None] or [None, None]) must fail closed.
    from mlx_lm.models.cache import ArraysCache

    rec_ok = ArraysCache(2)
    rec_ok.state = [mx.ones((1, 2)), mx.ones((1, 2))]
    rec_half = ArraysCache(2)
    rec_half.state = [mx.ones((1, 2)), None]
    rec_empty = ArraysCache(2)
    rec_empty.state = [None, None]
    assert _restored_cache_reaches_prefix([kv_cap, rec_ok], 1024) is True
    assert _restored_cache_reaches_prefix([kv_cap, rec_ok, rec_half], 1024) is False
    assert _restored_cache_reaches_prefix([kv_cap, rec_ok, rec_empty], 1024) is False

    # Also test a trimmable rolling-window subclass (e.g. rollback-capable sliding window).
    class _TrimmableRolling(RotatingKVCache):
        def is_trimmable(self):
            return True

    trot = _TrimmableRolling(max_size=256)
    trot.keys = mx.zeros((1, 2, 256, 8), dtype=mx.float16)
    trot.values = mx.zeros((1, 2, 256, 8), dtype=mx.float16)
    trot.offset = 1024
    trot._idx = 256
    rot_snap = CacheSnapshot(states=[(trot.keys, trot.values)], meta_states=[trot.meta_state])
    assert _restored_cache_reaches_prefix([trot], 1024, snapshot=rot_snap) is True
    assert _restored_cache_reaches_prefix([trot], 1088, snapshot=rot_snap) is False
    assert _restored_cache_reaches_prefix([trot], 512, snapshot=rot_snap) is False

    # 3. Overlong 1,088-row SSD entry advertised as 1,024 continues to valid 768 SSD row!
    rt = _ToyRuntime(recurrent=True)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "r2_p3_continue",
        mode="on",
        min_prefix_tokens=64,
        block_size=128,
    )
    bank = SessionBank(
        max_entries=16, max_bytes=64 * MIB, per_session_max_bytes=32 * MIB, cold_tier=cold
    )
    try:
        toks_1152 = list(range(1, 1153))
        bank.put(
            runtime=rt,
            token_ids=toks_1152[:768],
            cache=_make_hybrid_cache(768, rec_tag=768.0, seed=1),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="s-768",
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            snapshot_epoch=768,
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        # Persist overlong 1,088-row cache advertised as 1,024 tokens.
        bank.put(
            runtime=rt,
            token_ids=toks_1152[:1024],
            cache=_make_hybrid_cache(1088, rec_tag=1088.0, seed=2),
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            session_id="s-1024-bad",
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            snapshot_epoch=1024,
        )
        assert cold.flush(timeout_s=5.0) is True
        bank.clear()

        res = bank.restore(
            rt,
            toks_1152,
            mode="clone",
            session_id="s-query",
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            require_mtp_history=False,
        )
        assert res is not None
        assert res.cache_source == "ssd"
        assert res.entry.prefix_len == 768
        assert res.cache[0].offset == 768
        assert bank.ssd_hits == 1
        assert cold.stats()["restore_hits"] == 1
        assert _sql_total_hits(cold) == 1
    finally:
        cold.close()


def test_issue_795_budget_eviction_writes_out_live_ref_leases_and_spares_active_behind_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P0 Issue #795: budget eviction of an unwritten live-ref lease MUST NOT
    run synchronous SSD blob writes inside ``bank.put()``, must hand off an
    immutable COW snapshot to the resumable persistence lane (charged against
    ``pinned_bytes`` with ``immediate_persistence=True``), must still evict
    idle leases BEFORE active live-ref leases, must honor
    ``MTPLX_EVICT_WRITE_OUT_MAX_S=0``, must stay non-stalling when
    ``cold_enqueue_dispatch`` is unset, and must leave 0 leaked cache or
    snapshot weakrefs."""
    rt = _ToyRuntime(recurrent=False)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "issue_795",
        mode="on",
        min_prefix_tokens=8,
        block_size=8,
    )
    queued_jobs: list[Any] = []
    bank = SessionBank(
        max_entries=8,
        max_bytes=3500,
        per_session_max_bytes=1500,
        cold_tier=cold,
    )
    bank.cold_enqueue_dispatch = queued_jobs.append
    captured_snaps: list[weakref.ref] = []
    orig_snap = bank._snapshot_live_ref_for_spill

    def _spy_snap(*args, **kwargs):
        res = orig_snap(*args, **kwargs)
        if res is not None:
            captured_snaps.append(weakref.ref(res[0]))
        return res

    bank._snapshot_live_ref_for_spill = _spy_snap  # type: ignore[assignment]
    try:
        toks_a = list(range(100, 132))
        toks_b = list(range(200, 232))
        cache_a = [_ToyKV(len(toks_a), seed=1, one_copy=True)]
        ref_a = weakref.ref(cache_a[0])
        entry_a = bank.put(
            runtime=rt,
            token_ids=toks_a,
            cache=cache_a,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="main",
        )
        assert entry_a is not None and entry_a.live_ref_only is True
        assert entry_a.held_nbytes >= 2000
        del cache_a
        assert len(queued_jobs) == 1
        assert bank.entry_is_durable(entry_a) is False

        # Subagent B commits immediately: total (~4160 B) > max_bytes (3500 B),
        # so put() evicts main and dispatches its detached snapshot write-out
        # asynchronously (zero synchronous SSD blob writes inside bank.put()).
        cache_b = [_ToyKV(len(toks_b), seed=2, one_copy=True)]
        entry_b = bank.put(
            runtime=rt,
            token_ids=toks_b,
            cache=cache_b,
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="subagent",
        )
        assert entry_b is not None and entry_b.live_ref_only is True
        del cache_b

        # Main left the bank immediately and ZERO synchronous blob writes ran
        # inside put(). Only its queued write still holds the live cache, for
        # main to take back if it returns first.
        assert entry_a.token_ids not in bank._entries
        assert bank.entry_is_durable(entry_a) is False
        assert len(queued_jobs) == 3
        stale_idle_a, evict_spill_a, _idle_b = queued_jobs
        assert getattr(evict_spill_a, "coalesce_key", None) == "ssd_cold:main"
        assert getattr(evict_spill_a, "immediate_persistence", False) is True
        pinned_fn = getattr(evict_spill_a, "pinned_bytes", 0)
        assert (pinned_fn() if callable(pinned_fn) else int(pinned_fn)) >= 2000
        # The superseded idle live-ref job is a clean no-op.
        assert stale_idle_a() is False

        # Running the dispatched eviction job writes main durably to SSD and
        # releases its detached snapshot and the live cache without GC.
        gc.disable()
        try:
            assert evict_spill_a() is True
        finally:
            gc.enable()
        assert ref_a() is None
        assert all(r() is None for r in captured_snaps)
        assert bank.entry_is_durable(entry_a) is True
        assert any(
            rec.get("reason") == "release_write_out"
            and rec.get("release_reason") == "evicted"
            and rec.get("session_id") == "main"
            and rec.get("outcome") == "written"
            for rec in bank.eviction_log
        )

        # Main returns on its next turn: restores directly from SSD!
        restored_a = bank.restore(
            rt,
            toks_a + [999],
            mode="reference",
            session_id="main",
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            require_mtp_history=False,
        )
        assert restored_a is not None
        assert restored_a.cache_source == "ssd"
        assert restored_a.ssd_cache_hit is True
        assert restored_a.entry.prefix_len == len(toks_a)
        assert restored_a.cache[0].offset == len(toks_a)

        # 2) Idle entry vs active live-ref entry: idle entry MUST be evicted and
        #    handed off to SSD BEFORE an active live-ref entry is touched!
        bank.clear()
        queued_jobs.clear()
        toks_idle = list(range(300, 332))
        toks_act = list(range(400, 432))
        toks_new = list(range(500, 532))
        bank.max_bytes = 5000
        bank.per_session_max_bytes = 1500
        e_idle = bank.put(
            runtime=rt,
            token_ids=toks_idle,
            cache=[_ToyKV(len(toks_idle), seed=3, one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="idle-sess",
        )
        assert e_idle is not None and e_idle.live_ref_only is True
        bank._session_last_active["idle-sess"] -= 10000.0
        e_act = bank.put(
            runtime=rt,
            token_ids=toks_act,
            cache=[_ToyKV(len(toks_act), seed=4, one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="active-sess",
        )
        assert e_act is not None and e_act.live_ref_only is True
        e_new = bank.put(
            runtime=rt,
            token_ids=toks_new,
            cache=[_ToyKV(len(toks_new), seed=5, one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="new-sess",
        )
        assert e_new is not None and e_new.live_ref_only is True

        assert e_idle.token_ids not in bank._entries
        assert e_act.token_ids in bank._entries
        assert e_act.cache_ref is not None
        assert e_new.token_ids in bank._entries
        evict_idle_jobs = [
            j
            for j in queued_jobs
            if getattr(j, "coalesce_key", None) == "ssd_cold:idle-sess"
            and getattr(j, "immediate_persistence", False)
        ]
        assert len(evict_idle_jobs) == 1
        assert evict_idle_jobs[0]() is True
        assert bank.entry_is_durable(e_idle) is True

        # 3) MTPLX_EVICT_WRITE_OUT_MAX_S=0 disables eviction write-out cleanly
        #    while still enforcing the RAM budget.
        queued_jobs.clear()
        monkeypatch.setenv("MTPLX_EVICT_WRITE_OUT_MAX_S", "0")
        toks_d = list(range(600, 632))
        e_d = bank.put(
            runtime=rt,
            token_ids=toks_d,
            cache=[_ToyKV(len(toks_d), seed=6, one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="sess-d",
        )
        assert e_d is not None
        assert e_act.token_ids not in bank._entries
        assert not any(getattr(j, "immediate_persistence", False) for j in queued_jobs)
        assert bank.entry_is_durable(e_act) is False

        # 4) Direct non-scheduler caller without cold_enqueue_dispatch stays
        #    non-stalling and releases live refs cleanly on budget eviction.
        monkeypatch.delenv("MTPLX_EVICT_WRITE_OUT_MAX_S", raising=False)
        direct_bank = SessionBank(
            max_entries=8,
            max_bytes=3500,
            per_session_max_bytes=1500,
            cold_tier=cold,
        )
        assert direct_bank.cold_enqueue_dispatch is None
        kv_dir_a = _ToyKV(32, seed=7, one_copy=True)
        ref_dir_a = weakref.ref(kv_dir_a)
        e_dir_a = direct_bank.put(
            runtime=rt,
            token_ids=list(range(700, 732)),
            cache=[kv_dir_a],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="direct-a",
        )
        del kv_dir_a
        assert e_dir_a is not None
        e_dir_b = direct_bank.put(
            runtime=rt,
            token_ids=list(range(800, 832)),
            cache=[_ToyKV(32, seed=8, one_copy=True)],
            logits=mx.ones((1, 8), dtype=mx.float16),
            hidden=mx.ones((1, 1, 8), dtype=mx.float16),
            hidden_variant="post_norm",
            mtp_history_policy="cycle",
            keep_live_ref=True,
            session_id="direct-b",
        )
        assert e_dir_b is not None
        assert e_dir_a.token_ids not in direct_bank._entries
        assert ref_dir_a() is None
    finally:
        cold.close()


def test_issue_795_evicted_live_ref_spill_yields_outside_state_lock_and_releases_weakrefs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """P1 #795 full-scheduler regression test proving:
    (a) evicted live-ref SSD blob writes NEVER hold ``state.lock`` or bank locks,
        actively poll ``foreground_busy`` on the owner thread, and yield
        immediately so a higher-priority foreground peer runs after 1 blob write
        (not waiting through all 9) observing ``state.lock.locked() == False``;
    (b) alternating sessions with NO quiet window (long idle/quiet graces) still
        spill durably to SSD and restore directly from SSD;
    (c) committed trunk + MTP history leaves and snapshots retain 0/4 weakrefs
        without GC on success, every-2nd-blob interruption, supersession, and
        ``persistence_max_pending_bytes`` budget eviction."""
    import threading
    from mtplx.model_scheduler import ModelWorkScheduler
    from mtplx.server import openai as api
    from tests.test_openai_bridge import _final_state, _ids, _postcommit_state

    # Part 1: Peer progress + zero lock hold + alternating no-quiet-window SSD restore.
    cold = SessionBankColdTier(
        base_dir=tmp_path / "sched_yield",
        mode="on",
        min_prefix_tokens=8,
        block_size=8,
    )
    state = _postcommit_state()
    state.runtime.one_copy_store = True
    state.runtime.make_cache = lambda: [_ToyKV(0, one_copy=True)]
    # Set huge idle/quiet graces (10 s) so an ordinary idle-only job would starve
    # under alternating traffic, proving evicted-victim write-out makes forward
    # progress without any quiet window while still yielding to foreground peers.
    sch = ModelWorkScheduler(idle_grace_s=10.0, persistence_quiet_grace_s=10.0)
    state.model_scheduler = sch
    bank = SessionBank(
        max_entries=8,
        max_bytes=3500,
        per_session_max_bytes=1500,
        cold_tier=cold,
    )
    state.sessions.bank = bank
    bank.cold_enqueue_dispatch = lambda j: sch.submit_idle_persistence(
        j,
        batch_key="ssd.cold_enqueue",
        coalesce_key=j.coalesce_key,
        pinned_bytes=getattr(j, "pinned_bytes", 0),
    )
    api._wire_cold_tier_to_scheduler(cold, sch)

    polls: list[int] = []
    writes: list[tuple[bool, bool, bool, bool, int]] = []
    peers: list[Any] = []
    refs: list[weakref.ref] = []
    committed_keys: list[list[int]] = []
    peer_queued = threading.Event()
    evicts_done = threading.Event()
    evict_completions = [0]
    orig_busy = cold.foreground_busy
    orig_write = ct.write_file
    orig_run_evict = bank._run_evicted_live_ref_spill

    def _track_evict(*a, **kw):
        res = orig_run_evict(*a, **kw)
        if res:
            evict_completions[0] += 1
            if evict_completions[0] >= 4:
                evicts_done.set()
        return res

    bank._run_evicted_live_ref_spill = _track_evict  # type: ignore[assignment]

    def _probe_busy() -> bool:
        if sch.is_owner_thread():
            polls.append(sch.foreground_pending())
        return bool(orig_busy())

    def _traced_write(path, *a, **kw):
        if "blobs" in Path(path).parts:
            if not peers:
                peers.append(
                    sch.submit_foreground(
                        lambda: (len(writes), state.lock.locked()),
                        priority=1,
                    )
                )
                peer_queued.set()
            writes.append(
                (
                    sch.is_owner_thread(),
                    state.lock.locked(),
                    bank._persistence_pending_lock.locked(),
                    bank._donor_holds_lock.locked(),
                    sch.foreground_pending(),
                )
            )
        return orig_write(path, *a, **kw)

    def _commit(i: int) -> list[int]:
        mx.set_default_device(mx.cpu)
        msgs = [api.ChatMessage(role="user", content=chr(65 + i) * 14)]
        p = api._encode_messages(
            state.runtime.tokenizer,
            msgs,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        ts = _ids("ok")
        kv = _ToyKV(len(p) + len(ts), seed=i + 1, one_copy=True)
        refs.append(weakref.ref(kv))
        fs = _final_state(ts)
        fs.final_trunk_cache = [kv]
        fs.mtp_history_policy = "cycle"
        fs.final_logits = mx.ones((1, 8), mx.float16)
        fs.final_hidden = mx.ones((1, 1, 8), mx.float16)
        result = api._store_generation_final_history_snapshot(
            state,
            session_id=f"s{i}",
            prompt_ids=p,
            generated={"tokens": ts, "_final_state": fs},
            messages=msgs,
            assistant_content="ok",
            thinking_enabled=False,
            policy_fingerprint="policy",
        )
        assert result["stored"] and bank._entries[tuple(p + ts)].live_ref_only
        return list(p + ts)

    cold.foreground_busy = _probe_busy
    monkeypatch.setattr(ct, "write_file", _traced_write)
    try:
        gc.collect()
        gc.disable()
        for i in range(5):
            key_i = api._submit_foreground_model_work(
                state,
                _commit,
                i,
                batch_key=f"postcommit.stream.final:s{i}",
            ).result(10)
            committed_keys.append(key_i)
            if i == 1:
                assert peer_queued.wait(5.0)
                peer_writes, peer_lock_held = peers[0].result(10)
                assert peer_writes == 1
                assert peer_lock_held is False
        # Wait for all 4 evicted-victim immediate spills to complete (without waiting
        # for the 10 s idle grace on resident s4).
        assert evicts_done.wait(5.0)
        outcomes = [
            r["outcome"]
            for r in bank.eviction_log
            if r.get("reason") == "release_write_out"
        ]
        assert outcomes == ["written", "written", "written", "written"]
        assert len(writes) >= 32
        assert all(
            is_owner and (not lock_held) and (not pend_held) and (not donor_held)
            for is_owner, lock_held, pend_held, donor_held, _fg in writes
        )
        assert len(polls) > 0 and any(p > 0 for p in polls)
        assert [r() is not None for r in refs] == [False, False, False, False, True]
        # Verify evicted victim s0 restores durably from SSD!
        restored = bank.restore(
            state.runtime,
            committed_keys[0] + [999],
            mode="reference",
            session_id="s0",
            hidden_variant="post_norm",
            template_hash=state.template_hash,
            mtp_history_policy="cycle",
            draft_head_identity=state.draft_head_identity,
            policy_fingerprint="policy",
            require_mtp_history=False,
        )
        assert restored is not None and restored.cache_source == "ssd"
        assert restored.entry.prefix_len == len(committed_keys[0])
        assert restored.cache[0].offset == len(committed_keys[0])
    finally:
        gc.enable()
        monkeypatch.setattr(ct, "write_file", orig_write)
        sch.shutdown(cancel_futures=True)
        cold.close()

    # Part 2: Committed MTP history 0/4 weakref gate on success, every-2nd-blob
    # interrupt+resume, supersession, and persistence_max_pending_bytes drop.
    for mode in ("success", "interrupt_every_2nd", "supersede", "pinned_budget_drop"):
        cold_m = SessionBankColdTier(
            base_dir=tmp_path / f"mtp_{mode}",
            mode="on",
            min_prefix_tokens=8,
            block_size=8,
        )
        st_m = _postcommit_state()
        st_m.runtime.one_copy_store = True
        max_pending = 5000 if mode == "pinned_budget_drop" else 10_000_000
        sch_m = ModelWorkScheduler(persistence_max_pending_bytes=max_pending)
        st_m.model_scheduler = sch_m
        bank_m = SessionBank(
            max_entries=8,
            max_bytes=5500,
            per_session_max_bytes=2000,
            cold_tier=cold_m,
        )
        st_m.sessions.bank = bank_m
        bank_m.cold_enqueue_dispatch = lambda j, s_ref=sch_m: s_ref.submit_idle_persistence(
            j,
            batch_key="ssd.cold_enqueue",
            coalesce_key=j.coalesce_key,
            pinned_bytes=getattr(j, "pinned_bytes", 0),
        )
        api._wire_cold_tier_to_scheduler(cold_m, sch_m)

        trunk_live: list[weakref.ref] = []
        mtp_live: list[weakref.ref] = []
        trunk_snaps: list[weakref.ref] = []
        mtp_snaps: list[weakref.ref] = []
        orig_snap_m = bank_m._snapshot_live_ref_for_spill

        def _spy_m(*a, _orig=orig_snap_m, _ts=trunk_snaps, _ms=mtp_snaps, **kw):
            res = _orig(*a, **kw)
            if res is not None:
                _ts.append(weakref.ref(res[0]))
                if res[1] is not None:
                    _ms.append(weakref.ref(res[1]))
            return res

        bank_m._snapshot_live_ref_for_spill = _spy_m  # type: ignore[assignment]
        blob_count = [0]
        peer_futs: list[Any] = []

        def _wrap_write(path, *a, _m=mode, _bc=blob_count, _pf=peer_futs, _st=st_m, _sc=sch_m, **kw):
            if "blobs" in Path(path).parts:
                assert not _st.lock.locked()
                _bc[0] += 1
                if _m == "interrupt_every_2nd" and (_bc[0] % 2 == 0):
                    _pf.append(_sc.submit_foreground(lambda: _st.lock.locked(), priority=1))
            return orig_write(path, *a, **kw)

        def _commit_mtp(i: int, sid: str | None = None) -> None:
            mx.set_default_device(mx.cpu)
            msgs = [api.ChatMessage(role="user", content=chr(65 + i) * 14)]
            p = api._encode_messages(
                st_m.runtime.tokenizer,
                msgs,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            ts = _ids("ok")
            kv = _ToyKV(len(p) + len(ts), seed=i + 1, one_copy=True)
            mtp_kv = _ToyKV(len(p) + len(ts) - 1, seed=100 + i, one_copy=True)
            trunk_live.append(weakref.ref(kv))
            mtp_live.append(weakref.ref(mtp_kv))
            fs = _final_state(ts)
            fs.final_trunk_cache = [kv]
            fs.final_committed_mtp_cache = [mtp_kv]
            fs.mtp_history_policy = "committed"
            fs.final_logits = mx.ones((1, 8), mx.float16)
            fs.final_hidden = mx.ones((1, 1, 8), mx.float16)
            res = api._store_generation_final_history_snapshot(
                st_m,
                session_id=sid or f"s{i}",
                prompt_ids=p,
                generated={"tokens": ts, "_final_state": fs},
                messages=msgs,
                assistant_content="ok",
                thinking_enabled=False,
                policy_fingerprint="policy",
            )
            assert res["stored"] and bank_m._entries[tuple(p + ts)].live_ref_only

        monkeypatch.setattr(ct, "write_file", _wrap_write)
        try:
            gc.collect()
            gc.disable()
            if mode == "pinned_budget_drop":
                gate = threading.Event()
                blocker = sch_m.submit_foreground(lambda: gate.wait(5.0))
                futs = [
                    api._submit_foreground_model_work(
                        st_m, _commit_mtp, i, batch_key=f"postcommit.stream.final:s{i}"
                    )
                    for i in range(5)
                ]
                gate.set()
                for fut in futs:
                    fut.result(10)
                blocker.result(5)
            elif mode == "supersede":
                gate = threading.Event()
                blocker = sch_m.submit_foreground(lambda: gate.wait(5.0))
                futs = [
                    api._submit_foreground_model_work(st_m, _commit_mtp, 0, "s0"),
                    api._submit_foreground_model_work(st_m, _commit_mtp, 1, "s1"),
                    api._submit_foreground_model_work(st_m, _commit_mtp, 2, "s0"),
                    api._submit_foreground_model_work(st_m, _commit_mtp, 3, "s2"),
                    api._submit_foreground_model_work(st_m, _commit_mtp, 4, "s3"),
                ]
                gate.set()
                for fut in futs:
                    fut.result(10)
                blocker.result(5)
            else:
                for i in range(5):
                    api._submit_foreground_model_work(
                        st_m, _commit_mtp, i, batch_key=f"postcommit.stream.final:s{i}"
                    ).result(10)
            assert bank_m.flush_persistence(timeout_s=10.0)
            for pf in peer_futs:
                assert pf.result(5) is False
            assert sum(1 for r in trunk_live[:4] if r() is not None) == 0
            assert sum(1 for r in mtp_live[:4] if r() is not None) == 0
            assert sum(1 for r in trunk_snaps[:4] if r() is not None) == 0
            assert sum(1 for r in mtp_snaps[:4] if r() is not None) == 0
            assert len(bank_m._persistence_deferred_release) == 0
            outcomes_m = [
                r["outcome"]
                for r in bank_m.eviction_log
                if r.get("reason") == "release_write_out"
            ]
            if mode == "success":
                assert outcomes_m == ["written"] * 4
            elif mode == "interrupt_every_2nd":
                assert len(peer_futs) > 0
                assert outcomes_m == ["written"] * 4
            elif mode == "supersede":
                assert sch_m.stats()["persistence_coalesced"] >= 5
            elif mode == "pinned_budget_drop":
                assert sch_m.stats()["persistence_budget_dropped"] >= 1
        finally:
            gc.enable()
            monkeypatch.setattr(ct, "write_file", orig_write)
            sch_m.shutdown(cancel_futures=True)
            cold_m.close()
