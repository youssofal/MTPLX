"""CPU-only unit tests for Wave 1-D prefix cache upgrades (C2, C3, C7, pinned boundaries).

Covers:
1. C2: Filtered longest-first prefix walk in SessionBank.restore(), restore_plan(),
   and put() prefix_donor inheritance (effort, cache_scope, template, extension_only,
   consumed/invalid lease, image-span safety, V3 header mismatch counters).
2. C3: Split trunk_fingerprint vs MTP / decode-only fingerprint reuse (RAM + SSD),
   including depth 3 -> 2 reuse and MTP-only state reset on draft head / policy change.
3. Pinned system+tools GDN + auxiliary state (conv history + QSA indexer pending keys)
   survival across checkpoint retention, shedding, supersession, and eviction, plus
   clean assistant reply-boundary folding for multi-turn tool loops.
4. C7: Safe async CPU-staged cold_tier background serialization (zero cross-thread
   MLX arrays, byte-identical block slicing, post-put mutation isolation, optional
   zlib compression, foreground yield/pause via Events, legacy DeferredPayload
   rejection, and deterministic flush()/close() shutdown).
"""

from __future__ import annotations

import gc
import threading
import weakref
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx.cache_bank.codec import (
    ColdEncodeInterrupted,
    StagedPayload,
    TreeCodec,
    encode_payload,
    encode_staged_payload,
    stage_payload,
)
from mtplx.cache_bank.cold_tier import (
    DeferredPayload,
    PendingWrite,
    SessionBankColdTier,
    _deferred_encode_enabled,
)
from mtplx.cache_state import (
    CacheSnapshot,
    restore_boundary_aux_state,
    snapshot_boundary_aux_state,
)
from mtplx.session_bank import (
    BANK_SCHEMA_VERSION,
    SESSION_BANK_SHED_BOUNDARIES_ENV,
    CacheMissReason,
    SessionBank,
    derive_trunk_fingerprint,
)
from mtplx.vision.splice import _BANK_KEY_FLAG


@pytest.fixture(autouse=True, scope="module")
def _force_mlx_cpu_device():
    """Keep every MLX tensor allocation and eval strictly on CPU (no Metal/GPU)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _DummyKVLayer:
    """Minimal trimmable QSA-like attention cache layer with pending raw keys."""

    def __init__(
        self,
        *,
        offset: int = 0,
        ratio: int = 4,
        raw_keys: mx.array | None = None,
        position_ids: mx.array | None = None,
        vision_table_end: int = 0,
        conv_history: mx.array | None = None,
    ) -> None:
        self.offset = int(offset)
        self.ratio = int(ratio)
        self.keys = (
            mx.arange(max(1, offset) * 2, dtype=mx.float32).reshape(1, 1, max(1, offset), 2)
            if offset > 0
            else None
        )
        self.raw_keys = raw_keys
        self.position_ids = position_ids
        self._vision_table_end = int(vision_table_end)
        self.conv_history = conv_history
        self.meta_state: dict[str, Any] | None = {"offset": int(offset)}

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        drop = min(int(n), self.offset)
        self.offset -= drop
        if self.keys is not None and self.offset > 0:
            self.keys = self.keys[:, :, : self.offset, :]
        elif self.offset == 0:
            self.keys = None
        if self.raw_keys is not None and int(self.raw_keys.shape[1]) > self.offset:
            self.raw_keys = self.raw_keys[:, : self.offset, :]
        if self.position_ids is not None and int(self.position_ids.shape[1]) > self.offset:
            self.position_ids = self.position_ids[:, : self.offset]
        self.meta_state = {"offset": int(self.offset)}
        return drop

    @property
    def state(self):
        return (self.keys, self.raw_keys)

    @state.setter
    def state(self, val) -> None:
        keys, raw = val
        self.keys = keys
        self.raw_keys = raw
        self.offset = 0 if keys is None else int(keys.shape[2])
        self.meta_state = {"offset": int(self.offset)}

    @property
    def nbytes(self) -> int:
        total = 0
        for arr in (self.keys, self.raw_keys, self.position_ids, self.conv_history):
            if isinstance(arr, mx.array):
                total += int(arr.nbytes)
        return total


class _DummyGDNLayer:
    """Minimal non-trimmable recurrent GDN layer carrying (conv_state, ssm_state)."""

    def __init__(self, marker: float = 0.0) -> None:
        self._state = [
            mx.full((1, 3, 4), float(marker), dtype=mx.float32),
            mx.full((1, 2, 4, 4), float(marker) + 0.5, dtype=mx.float32),
        ]
        self.meta_state = {"marker": float(marker)}

    @property
    def conv_state(self) -> mx.array:
        return self._state[0]

    @property
    def ssm_state(self) -> mx.array:
        return self._state[1]

    def is_trimmable(self) -> bool:
        return False

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, val) -> None:
        self._state = [val[0], val[1]]

    @property
    def nbytes(self) -> int:
        return int(self._state[0].nbytes + self._state[1].nbytes)


class _DummyMTPLayer:
    """Minimal trimmable MTP history cache layer."""

    def __init__(self, marker: float = 0.0, offset: int = 0) -> None:
        self.offset = int(offset)
        self.buf = (
            mx.full((1, 1, offset, 2), float(marker), dtype=mx.float32)
            if offset > 0
            else None
        )
        self.meta_state = {"offset": int(offset)}

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        drop = min(int(n), self.offset)
        self.offset -= drop
        if self.buf is not None and self.offset > 0:
            self.buf = self.buf[:, :, : self.offset, :]
        elif self.offset == 0:
            self.buf = None
        return drop

    @property
    def state(self):
        return self.buf

    @state.setter
    def state(self, val) -> None:
        self.buf = val
        self.offset = 0 if val is None else int(val.shape[2])


class _StubRuntime:
    def __init__(
        self,
        model_path: str = "models/qwen4-test",
        *,
        mtp_enabled: bool = True,
        hybrid: bool = False,
    ) -> None:
        self.model_path = Path(model_path)
        self.mtp_enabled = bool(mtp_enabled)
        self.hybrid = bool(hybrid)

    def make_cache(self) -> list[Any]:
        if self.hybrid:
            return [_DummyKVLayer(offset=0), _DummyGDNLayer(marker=-1.0)]
        return [_DummyKVLayer(offset=0)]

    def make_mtp_cache(self) -> list[Any]:
        return [_DummyMTPLayer(marker=-1.0, offset=0)]


def _assert_no_mlx_arrays(obj: Any) -> None:
    if isinstance(obj, mx.array):
        raise AssertionError("StagedPayload must not retain any mx.array reference")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_mlx_arrays(k)
            _assert_no_mlx_arrays(v)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _assert_no_mlx_arrays(item)
    elif isinstance(obj, StagedPayload):
        _assert_no_mlx_arrays(obj.tree)
        _assert_no_mlx_arrays(obj.buffers)


# ---------------------------------------------------------------------------
# 1. C2: Filtered prefix walk in SessionBank.restore()
# ---------------------------------------------------------------------------


def test_c2_filtered_walk_hits_second_longest_on_effort_mismatch():
    rt = _StubRuntime()
    bank = SessionBank(max_entries=8, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    short_tokens = list(range(1, 21))
    long_tokens = list(range(1, 41))
    prompt = list(range(1, 61))

    short_mtp_snap = CacheSnapshot(
        states=(mx.full((1, 1, len(short_tokens) - 1, 2), 1.0, dtype=mx.float32),),
        meta_states=({"offset": len(short_tokens) - 1},),
    )
    long_mtp_snap = CacheSnapshot(
        states=(mx.full((1, 1, len(long_tokens) - 1, 2), 2.0, dtype=mx.float32),),
        meta_states=({"offset": len(long_tokens) - 1},),
    )

    e_short = bank.put(
        runtime=rt,
        token_ids=short_tokens,
        cache=[_DummyKVLayer(offset=len(short_tokens))],
        logits=mx.ones((1, 4), dtype=mx.float32),
        hidden=mx.full((1, 4), 1.0, dtype=mx.float32),
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="dh-1",
        policy_fingerprint="template=tmpl-1;effort=low;depth=3",
        mtp_history_snapshot=short_mtp_snap,
        snapshot_epoch=len(short_tokens),
        session_id="sess-low",
    )
    e_long = bank.put(
        runtime=rt,
        token_ids=long_tokens,
        cache=[_DummyKVLayer(offset=len(long_tokens))],
        logits=mx.ones((1, 4), dtype=mx.float32) * 2.0,
        hidden=mx.full((1, 4), 2.0, dtype=mx.float32),
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="dh-1",
        policy_fingerprint="template=tmpl-1;effort=high;depth=3",
        mtp_history_snapshot=long_mtp_snap,
        snapshot_epoch=len(long_tokens),
        session_id="sess-high",
    )
    assert e_short is not None and e_long is not None
    # Unfiltered longest_prefix still returns the 40-token entry.
    assert bank.longest_prefix(prompt) is e_long

    # Filtered restore for effort=low MUST skip e_long and hit e_short!
    restored = bank.restore(
        rt,
        prompt,
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="dh-1",
        policy_fingerprint="template=tmpl-1;effort=low;depth=3",
        session_id="sess-low",
    )
    assert restored is not None
    assert restored.entry is e_short
    assert restored.entry.prefix_len == 20
    assert restored.cache[0].offset == 20
    assert bank.last_miss_reason is None
    assert bank.last_prefix_diagnostic is not None
    assert bank.last_prefix_diagnostic["skipped_ram_candidates"] == 1

    # restore_plan() agrees and protects e_short for effort=low.
    plan = bank.restore_plan(
        prompt,
        model_path=str(rt.model_path),
        mtp_enabled=True,
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="committed",
        draft_head_identity="dh-1",
        policy_fingerprint="template=tmpl-1;effort=low;depth=3",
        near_prefix=False,
    )
    assert plan["mode"] == "exact"
    assert plan["source"] is e_short
    assert tuple(short_tokens) in plan["keys"]


def test_c2_filtered_walk_skips_mismatched_scope_extension_only_and_unsafe_image_cut():
    rt = _StubRuntime()
    bank = SessionBank(max_entries=16, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    img_tok_a = _BANK_KEY_FLAG | 101
    img_tok_b = _BANK_KEY_FLAG | 102
    base_text = [1, 2, 3, 4, 5, 6]
    mid_image = base_text + [img_tok_a]  # cuts strictly inside [img_tok_a, img_tok_b]
    full_prompt = base_text + [img_tok_a, img_tok_b, 9, 10]
    scope_mismatch = base_text + [img_tok_a, img_tok_b, 9]

    # Insert longest-first so pure-attention supersede doesn't remove shorter prefixes
    # we want co-resident to test filtered walk ordering.
    e_ext = bank.put(
        runtime=rt,
        token_ids=full_prompt,
        cache=[_DummyKVLayer(offset=len(full_prompt))],
        logits=None,
        hidden=None,
        policy_fingerprint="template=t;cache_scope=ws-a",
        session_id="s-a",
    )
    assert e_ext is not None
    e_ext.extension_only = True
    # Longer prefix belongs to a different cache_scope.
    bank.put(
        runtime=rt,
        token_ids=scope_mismatch,
        cache=[_DummyKVLayer(offset=len(scope_mismatch))],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        policy_fingerprint="template=t;cache_scope=ws-b",
        session_id="s-b",
    )
    # Mid-image prefix matches scope ws-a, but cuts inside image span of full_prompt.
    bank.put(
        runtime=rt,
        token_ids=mid_image,
        cache=[_DummyKVLayer(offset=len(mid_image))],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        policy_fingerprint="template=t;cache_scope=ws-a",
        session_id="s-a",
    )
    e_safe = bank.put(
        runtime=rt,
        token_ids=base_text,
        cache=[_DummyKVLayer(offset=len(base_text))],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        policy_fingerprint="template=t;cache_scope=ws-a",
        session_id="s-a",
    )
    assert e_safe is not None

    restored = bank.restore(
        rt,
        full_prompt,
        policy_fingerprint="template=t;cache_scope=ws-a",
        session_id="s-a",
    )
    assert restored is not None
    assert restored.entry is e_safe
    assert restored.entry.prefix_len == len(base_text)
    assert bank.last_prefix_diagnostic["skipped_ram_candidates"] == 3


def test_c2_filtered_walk_skips_consumed_live_lease_and_unrewound_gdn_lease():
    rt = _StubRuntime(hybrid=True)
    # Bank total budget > per_session_max_bytes so s2's oversized live lease does not
    # force cross-session eviction of s1's durable shorter prefix.
    bank = SessionBank(max_entries=8, max_bytes=1 << 26, per_session_max_bytes=1 << 24)
    p1 = list(range(1, 11))
    p2 = list(range(1, 21))
    p3 = list(range(1, 31))

    e_durable = bank.put(
        runtime=rt,
        token_ids=p1,
        cache=[_DummyKVLayer(offset=10), _DummyGDNLayer(marker=1.0)],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        policy_fingerprint="template=t;effort=high",
        session_id="s1",
    )
    # Simulate an advanced live_ref_only lease with NO GDN rewind anchor at len(p2).
    advanced_cache = [_DummyKVLayer(offset=25), _DummyGDNLayer(marker=2.0)]
    e_bad_lease = bank.put(
        runtime=rt,
        token_ids=p2,
        cache=advanced_cache,
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        keep_live_ref=True,
        nbytes_override=(1 << 24) + 100,
        lease_kv_offset=20,  # cache ran ahead to 25 without a GDN anchor at 20
        policy_fingerprint="template=t;effort=high",
        session_id="s2",
    )
    assert e_bad_lease is not None and e_bad_lease.live_ref_only

    restored = bank.restore(
        rt,
        p3,
        mode="reference",
        policy_fingerprint="template=t;effort=high",
        session_id="s2",
    )
    assert restored is not None
    assert restored.entry is e_durable
    assert float(restored.cache[1].conv_state[0, 0, 0].item()) == 1.0


def test_c2_all_candidates_refused_reports_longest_and_counts_v3_header_once():
    rt = _StubRuntime()
    bank = SessionBank(
        max_entries=8,
        max_bytes=1 << 24,
        per_session_max_bytes=1 << 24,
        bank_schema_version=BANK_SCHEMA_VERSION,
        strict_schema_version=True,
    )
    e1 = bank.put(
        runtime=rt,
        token_ids=[1, 2, 3],
        cache=[_DummyKVLayer(offset=3)],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=None,
        policy_fingerprint="template=t",
    )
    e2 = bank.put(
        runtime=rt,
        token_ids=[1, 2, 3, 4, 5],
        cache=[_DummyKVLayer(offset=5)],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=None,
        policy_fingerprint="template=t",
    )
    assert e1 is not None and e2 is not None
    e1.bank_schema_version = 2
    e2.bank_schema_version = 2

    res = bank.restore(rt, [1, 2, 3, 4, 5, 6], policy_fingerprint="template=t")
    assert res is None
    assert bank.last_miss_reason == CacheMissReason.SCHEMA_VERSION_MISMATCH.value
    assert bank.schema_mismatch_rereads == 1
    assert bank.last_prefix_diagnostic["ram_refused_prefix_len"] == 5


def test_c2_prefix_donor_inheritance_skips_mismatched_longer_entry():
    rt = _StubRuntime(hybrid=True)
    bank = SessionBank(max_entries=8, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    snap_10 = CacheSnapshot(
        states=(None, [mx.full((1, 3, 4), 7.0), mx.full((1, 2, 4, 4), 7.5)]),
        meta_states=(None, {"marker": 7.0}),
    )
    bank.put(
        runtime=rt,
        token_ids=list(range(1, 11)),
        cache=[_DummyKVLayer(offset=10), _DummyGDNLayer(marker=7.0)],
        logits=mx.ones((1, 2)),
        hidden=mx.ones((1, 2)),
        policy_fingerprint="template=t;effort=low",
        gdn_boundaries=[(10, snap_10, mx.ones((1, 2)))],
        pinned_boundaries=(10,),
        session_id="s-low",
    )
    # Longer incompatible entry must NOT block inheritance from effort=low donor.
    bank.put(
        runtime=rt,
        token_ids=list(range(1, 21)),
        cache=[_DummyKVLayer(offset=20), _DummyGDNLayer(marker=99.0)],
        logits=mx.ones((1, 2)),
        hidden=mx.ones((1, 2)),
        policy_fingerprint="template=t;effort=high",
        session_id="s-high",
    )
    e_child = bank.put(
        runtime=rt,
        token_ids=list(range(1, 31)),
        cache=[_DummyKVLayer(offset=30), _DummyGDNLayer(marker=8.0)],
        logits=mx.ones((1, 2)),
        hidden=mx.ones((1, 2)),
        policy_fingerprint="template=t;effort=low",
        session_id="s-low",
    )
    assert e_child is not None
    assert [b[0] for b in e_child.gdn_boundaries] == [10]
    assert 10 in e_child.pinned_boundary_positions


# ---------------------------------------------------------------------------
# 2. C3: Split trunk_fingerprint vs MTP / decode-only fingerprint support
# ---------------------------------------------------------------------------


def test_c3_trunk_kv_reused_when_draft_depth_changes_3_to_2_implicit_and_explicit():
    rt = _StubRuntime(hybrid=True)
    bank = SessionBank(max_entries=8, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    tokens = list(range(10, 30))
    mtp_snap = CacheSnapshot(
        states=(mx.full((1, 1, 19, 2), 4.25, dtype=mx.float32),),
        meta_states=({"offset": 19},),
    )
    fp_d3 = (
        "template=tmpl-q4;thinking=1;generation_mode=mtp;depth=3;"
        "mtp_history_policy=committed;draft_head=dh-v1;"
        'adaptive={"policy":"expected_value"};proposal_cache={"on":true};'
        'online_hidden={"on":false};precision=lossless;qwen4_effort=high'
    )
    fp_d2 = (
        "template=tmpl-q4;thinking=1;generation_mode=mtp;depth=2;"
        "mtp_history_policy=committed;draft_head=dh-v1;"
        'adaptive={"policy":"none"};proposal_cache={"on":false};'
        'online_hidden={"on":true};precision=lossless;qwen4_effort=high'
    )
    trunk_fp = derive_trunk_fingerprint(fp_d3)
    assert trunk_fp == derive_trunk_fingerprint(fp_d2)
    assert "depth=" not in trunk_fp
    assert "draft_head=" not in trunk_fp
    assert "qwen4_effort=high" in trunk_fp
    assert "precision=lossless" in trunk_fp

    entry = bank.put(
        runtime=rt,
        token_ids=tokens,
        cache=[_DummyKVLayer(offset=20), _DummyGDNLayer(marker=3.5)],
        logits=mx.full((1, 4), 9.0, dtype=mx.float32),
        hidden=mx.full((1, 4), 2.5, dtype=mx.float32),
        hidden_variant="post_norm",
        template_hash="tmpl-q4",
        mtp_history_policy="committed",
        draft_head_identity="dh-v1",
        policy_fingerprint=fp_d3,
        trunk_fingerprint=trunk_fp,
        mtp_history_snapshot=mtp_snap,
        snapshot_epoch=20,
        session_id="sess-c3",
    )
    assert entry is not None

    # Implicit fallback (trunk_fingerprint=None): depth 3 -> 2 + decode-only knobs STILL HIT.
    r_implicit = bank.restore(
        rt,
        tokens + [99],
        hidden_variant="post_norm",
        template_hash="tmpl-q4",
        mtp_history_policy="committed",
        draft_head_identity="dh-v1",
        policy_fingerprint=fp_d2,
        session_id="sess-c3",
    )
    assert r_implicit is not None
    assert r_implicit.mtp_state_reset is False
    assert r_implicit.mtp_history_cache is not None
    assert float(r_implicit.cache[1].conv_state[0, 0, 0].item()) == 3.5
    assert float(r_implicit.mtp_history_cache[0].buf[0, 0, 0, 0].item()) == 4.25

    # Explicit trunk_fingerprint with different draft head & mtp policy -> reuses trunk KV, resets MTP!
    r_reset = bank.restore(
        rt,
        tokens + [99],
        hidden_variant="post_norm",
        template_hash="tmpl-q4",
        mtp_history_policy="cycle",
        draft_head_identity="dh-v2",
        policy_fingerprint=fp_d2.replace("draft_head=dh-v1", "draft_head=dh-v2"),
        trunk_fingerprint=trunk_fp,
        session_id="sess-c3",
    )
    assert r_reset is not None
    assert r_reset.mtp_state_reset is True
    assert r_reset.mtp_history_cache is None
    assert r_reset.mtp_history_snapshot is None
    assert r_reset.cache[0].offset == 20
    assert float(r_reset.cache[1].conv_state[0, 0, 0].item()) == 3.5
    assert bank.last_prefix_diagnostic["mtp_state_reset"] is True

    # Without trunk_fingerprint, truly incompatible mtp_history_policy still rejects.
    r_legacy_reject = bank.restore(
        rt,
        tokens + [99],
        hidden_variant="post_norm",
        template_hash="tmpl-q4",
        mtp_history_policy="cycle",
        draft_head_identity="dh-v1",
        policy_fingerprint=fp_d2,
    )
    assert r_legacy_reject is None
    assert bank.last_miss_reason == CacheMissReason.POLICY_MISMATCH.value

    # Effort or precision mismatch rejects even when depth matches.
    r_effort_reject = bank.restore(
        rt,
        tokens + [99],
        hidden_variant="post_norm",
        template_hash="tmpl-q4",
        mtp_history_policy="committed",
        draft_head_identity="dh-v1",
        policy_fingerprint=fp_d3.replace("qwen4_effort=high", "qwen4_effort=low"),
    )
    assert r_effort_reject is None
    assert bank.last_miss_reason == CacheMissReason.POLICY_MISMATCH.value


def test_c3_cold_tier_trunk_fingerprint_reuse_and_mtp_reset(tmp_path):
    rt = _StubRuntime(hybrid=True)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "ssd-c3",
        mode="on",
        min_prefix_tokens=4,
        block_size=8,
    )
    try:
        bank = SessionBank(
            max_entries=8,
            max_bytes=1 << 24,
            per_session_max_bytes=1 << 24,
            cold_tier=cold,
        )
        tokens = list(range(1, 25))
        mtp_snap = CacheSnapshot(
            states=(mx.full((1, 1, 23, 2), 6.0, dtype=mx.float32),),
            meta_states=({"offset": 23},),
        )
        fp_d3 = "template=t1;depth=3;draft_head=dh1;mtp_history_policy=committed;effort=high"
        fp_d2 = "template=t1;depth=2;draft_head=dh1;mtp_history_policy=committed;effort=high"
        trunk_fp = derive_trunk_fingerprint(fp_d3)

        bank.put(
            runtime=rt,
            token_ids=tokens,
            cache=[_DummyKVLayer(offset=24), _DummyGDNLayer(marker=5.0)],
            logits=mx.ones((1, 4), dtype=mx.float32),
            hidden=mx.ones((1, 4), dtype=mx.float32),
            hidden_variant="post_norm",
            template_hash="t1",
            mtp_history_policy="committed",
            draft_head_identity="dh1",
            policy_fingerprint=fp_d3,
            trunk_fingerprint=trunk_fp,
            mtp_history_snapshot=mtp_snap,
            snapshot_epoch=24,
            session_id="s-ssd",
        )
        assert cold.flush(timeout_s=10.0)
        bank.clear()

        # Cold restore with depth=2 hits full trunk + MTP.
        r1 = bank.restore(
            rt,
            tokens + [50],
            hidden_variant="post_norm",
            template_hash="t1",
            mtp_history_policy="committed",
            draft_head_identity="dh1",
            policy_fingerprint=fp_d2,
            trunk_fingerprint=trunk_fp,
        )
        assert r1 is not None and r1.ssd_cache_hit is True
        assert r1.mtp_state_reset is False
        assert r1.mtp_history_cache is not None
        assert float(r1.cache[1].conv_state[0, 0, 0].item()) == 5.0

        bank.clear()
        # Cold restore with different draft head reuses trunk KV and resets MTP!
        r2 = bank.restore(
            rt,
            tokens + [50],
            hidden_variant="post_norm",
            template_hash="t1",
            mtp_history_policy="cycle",
            draft_head_identity="dh2",
            policy_fingerprint="template=t1;depth=2;draft_head=dh2;mtp_history_policy=cycle;effort=high",
            trunk_fingerprint=trunk_fp,
        )
        assert r2 is not None and r2.ssd_cache_hit is True
        assert r2.mtp_state_reset is True
        assert r2.mtp_history_cache is None
        assert r2.mtp_history_snapshot is None
        assert float(r2.cache[1].conv_state[0, 0, 0].item()) == 5.0
    finally:
        cold.close()


# ---------------------------------------------------------------------------
# 3. Pinned system+tools boundary & reply-boundary auxiliary state
# ---------------------------------------------------------------------------


def test_pinned_system_tools_survives_checkpoint_retention_shedding_and_eviction(monkeypatch):
    monkeypatch.setenv(SESSION_BANK_SHED_BOUNDARIES_ENV, "1")
    rt = _StubRuntime(hybrid=True)

    # A. Tight boundary shedding keeps pinned system+tools boundary before unpinned tail/mid records.
    def _b(pos: int, size: int = 64):
        return (pos, CacheSnapshot(states=(mx.zeros((size,), dtype=mx.uint8),), meta_states=(None,)), None)

    shed_bank = SessionBank(max_entries=8, max_bytes=100_000, per_session_max_bytes=400)
    boundaries = [_b(100), _b(200), _b(300), _b(400)]
    kept, total_nbytes, shed = shed_bank._shed_boundaries_to_fit(
        boundaries,
        256 + 4 * 64,
        budget=400,
        pinned_positions={100},
    )
    assert shed == 2
    assert total_nbytes == 256 + 2 * 64
    # Position 100 (pinned system+tools) MUST survive alongside tail-nearest 400!
    assert [r[0] for r in kept] == [100, 400]

    # Unpinned shedding preserves exact legacy tail-nearest order [300, 400].
    kept_unpinned, _, _ = shed_bank._shed_boundaries_to_fit(
        boundaries, 256 + 4 * 64, budget=400
    )
    assert [r[0] for r in kept_unpinned] == [300, 400]

    # B. Tight checkpoint retention budget keeps pinned system+tools position even when crowded out.
    ret_bank = SessionBank(
        max_entries=8,
        max_bytes=1 << 24,
        per_session_max_bytes=1 << 24,
        checkpoint_budget_bytes=2 * 64,
    )
    e_ret = ret_bank.put(
        runtime=rt,
        token_ids=list(range(1, 501)),
        cache=[_DummyKVLayer(offset=500), _DummyGDNLayer(marker=1.0)],
        logits=None,
        hidden=mx.zeros((16,), dtype=mx.uint8),
        gdn_boundaries=[_b(50), _b(150), _b(250), _b(350), _b(436), _b(499)],
        system_tools_end=50,
        session_id="s-ret",
    )
    assert e_ret is not None
    assert 50 in [int(r[0]) for r in e_ret.gdn_boundaries]
    assert 50 in e_ret.pinned_boundary_positions

    # C. Entry eviction (_evict_if_needed + shrink_to_bytes) evicts unpinned turns before pinned preamble.
    evict_bank = SessionBank(max_entries=2, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    sys_tokens = list(range(1, 15))  # length 14 (14 % 4 == 2 unpooled pending keys)
    raw_sys = mx.arange(14 * 4, dtype=mx.float32).reshape(1, 14, 4)
    pos_sys = mx.arange(3 * 14, dtype=mx.int32).reshape(3, 14)
    conv_sys = mx.full((1, 2, 4), 11.0, dtype=mx.float32)
    e_pin = evict_bank.pin_system_tools_boundary(
        runtime=rt,
        token_ids=sys_tokens,
        cache=[
            _DummyKVLayer(
                offset=14,
                ratio=4,
                raw_keys=raw_sys,
                position_ids=pos_sys,
                vision_table_end=10,
                conv_history=conv_sys,
            ),
            _DummyGDNLayer(marker=12.0),
        ],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        session_id="s-pin",
    )
    assert e_pin is not None and e_pin.pinned_preamble is True
    e_pin.last_access_s = 1.0  # Make pinned entry oldest!

    e_u1 = evict_bank.put(
        runtime=rt,
        token_ids=[900, 901, 902, 903],
        cache=[_DummyKVLayer(offset=4), _DummyGDNLayer(marker=1.0)],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        session_id="s-other-1",
    )
    assert e_u1 is not None
    e_u1.last_access_s = 100.0

    # Inserting a 3rd entry over max_entries=2 MUST evict newer unpinned e_u1, keeping older e_pin!
    e_u2 = evict_bank.put(
        runtime=rt,
        token_ids=[800, 801, 802, 803],
        cache=[_DummyKVLayer(offset=4), _DummyGDNLayer(marker=2.0)],
        logits=mx.ones((1, 2), dtype=mx.float32),
        hidden=mx.ones((1, 2), dtype=mx.float32),
        session_id="s-other-2",
    )
    assert e_u2 is not None
    assert tuple(sys_tokens) in evict_bank._entries
    assert (900, 901, 902, 903) not in evict_bank._entries

    # Hard memory pressure (target=0) still evicts pinned entries so RAM ceilings never deadlock.
    evicted = evict_bank.shrink_to_bytes(0)
    assert evicted == 2
    assert len(evict_bank) == 0


def test_reply_boundary_fold_and_compaction_restore_with_aux_state(tmp_path):
    rt = _StubRuntime(hybrid=True)
    cold = SessionBankColdTier(
        base_dir=tmp_path / "ssd-aux",
        mode="on",
        min_prefix_tokens=4,
        block_size=8,
    )
    try:
        bank = SessionBank(
            max_entries=8,
            max_bytes=1 << 24,
            per_session_max_bytes=1 << 24,
            cold_tier=cold,
        )
        # Turn 0: pin system + tools preamble (len=10, 10 % 4 == 2 unpooled pending keys).
        sys_tokens = list(range(100, 110))
        sys_raw = mx.arange(10 * 4, dtype=mx.float32).reshape(1, 10, 4)
        sys_conv = mx.full((1, 2, 4), 3.25, dtype=mx.float32)
        sys_cache = [
            _DummyKVLayer(offset=10, ratio=4, raw_keys=sys_raw, conv_history=sys_conv),
            _DummyGDNLayer(marker=10.0),
        ]
        e_sys = bank.pin_system_tools_boundary(
            runtime=rt,
            token_ids=sys_tokens,
            cache=sys_cache,
            logits=mx.full((1, 4), 1.0, dtype=mx.float32),
            hidden=mx.full((1, 4), 1.5, dtype=mx.float32),
            session_id="agent-1",
            policy_fingerprint="template=chat;effort=high",
        )
        assert e_sys is not None
        assert 10 in e_sys.pinned_boundary_positions
        assert 10 in e_sys.boundary_aux_state

        # Turn 1 end: fold clean assistant reply boundary (len=19, 19 % 4 == 3 pending keys).
        turn1_tokens = sys_tokens + list(range(200, 209))
        reply_raw = mx.arange(19 * 4, dtype=mx.float32).reshape(1, 19, 4) + 100.0
        reply_conv = mx.full((1, 2, 4), 8.75, dtype=mx.float32)
        reply_cache = [
            _DummyKVLayer(offset=19, ratio=4, raw_keys=reply_raw, conv_history=reply_conv),
            _DummyGDNLayer(marker=19.0),
        ]
        e_reply = bank.fold_reply_boundary(
            runtime=rt,
            token_ids=turn1_tokens,
            cache=reply_cache,
            logits=mx.full((1, 4), 2.0, dtype=mx.float32),
            hidden=mx.full((1, 4), 2.5, dtype=mx.float32),
            session_id="agent-1",
            policy_fingerprint="template=chat;effort=high",
        )
        assert e_reply is not None
        # Inherited pinned system+tools boundary (10) AND folded reply boundary (19)!
        assert [int(r[0]) for r in e_reply.gdn_boundaries] == [10, 19]
        assert 10 in e_reply.pinned_boundary_positions
        assert 10 in e_reply.boundary_aux_state
        assert 19 in e_reply.boundary_aux_state

        # Next tool-loop turn extends reply directly -> 0 reply re-prefill + exact aux state!
        next_tool_prompt = turn1_tokens + [301, 302, 303]
        restored = bank.restore(
            rt,
            next_tool_prompt,
            session_id="agent-1",
            policy_fingerprint="template=chat;effort=high",
        )
        assert restored is not None
        assert restored.entry.prefix_len == 19
        assert float(restored.cache[1].conv_state[0, 0, 0].item()) == 19.0
        assert np.array_equal(
            np.array(restored.cache[0].raw_keys[:, 16:19, :]),
            np.array(reply_raw[:, 16:19, :]),
        )
        assert np.array_equal(
            np.array(restored.cache[0].conv_history), np.array(reply_conv)
        )

        # Compaction (/compact): keeps system+tools (10 tokens), replaces history after token 10.
        compacted_prompt = sys_tokens + [777, 778, 779, 780]
        # Corrupt raw_keys inside e_reply's full buffer on [8:10] to prove aux restores pending tail!
        corrupt_raw = mx.zeros((1, 19, 4), dtype=mx.float32)
        e_reply.cache_snapshot = CacheSnapshot(
            states=((e_reply.cache_snapshot.states[0][0], corrupt_raw), e_reply.cache_snapshot.states[1]),
            meta_states=e_reply.cache_snapshot.meta_states,
        )
        prefix_res = bank.restore_entry_prefix_cache(rt, e_reply, len(sys_tokens))
        assert prefix_res is not None
        p_cache, _mtp, _mode, restore_point, _bh = prefix_res
        assert restore_point == 10
        assert float(p_cache[1].conv_state[0, 0, 0].item()) == 10.0
        assert np.array_equal(
            np.array(p_cache[0].raw_keys[:, 8:10, :]),
            np.array(sys_raw[:, 8:10, :]),
        )
        assert np.array_equal(np.array(p_cache[0].conv_history), np.array(sys_conv))

        # Verify SSD cold-tier round-trip preserves pinned boundaries & aux state.
        assert cold.flush(timeout_s=10.0)
        bank.clear()
        ssd_restored = bank.restore(
            rt,
            next_tool_prompt,
            session_id="agent-1",
            policy_fingerprint="template=chat;effort=high",
        )
        assert ssd_restored is not None and ssd_restored.ssd_cache_hit is True
        assert 10 in ssd_restored.entry.pinned_boundary_positions
        assert 19 in ssd_restored.entry.boundary_aux_state
        assert np.array_equal(
            np.array(ssd_restored.cache[0].conv_history), np.array(reply_conv)
        )
        assert np.array_equal(
            np.array(ssd_restored.cache[0].raw_keys[:, 16:19, :]),
            np.array(reply_raw[:, 16:19, :]),
        )
    finally:
        cold.close()


def test_auto_pin_chatml_system_segment_end_and_refuse_image_interior():
    rt = _StubRuntime(hybrid=True)
    bank = SessionBank(max_entries=4, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    im_start = 151644
    # ChatML prompt with system segment length 2048 (>= SYSTEM_SEGMENT_MIN_TOKENS).
    tokens = [im_start] + [42] * 2047 + [im_start] + [99] * 64
    b_sys = (2048, CacheSnapshot(states=(None, [mx.zeros((1, 1)), mx.zeros((1, 1))]), meta_states=(None, None)), None)
    entry = bank.put(
        runtime=rt,
        token_ids=tokens,
        cache=[_DummyKVLayer(offset=len(tokens)), _DummyGDNLayer(marker=1.0)],
        logits=None,
        hidden=None,
        gdn_boundaries=[b_sys],
        session_id="s-chatml",
    )
    assert entry is not None
    assert 2048 in entry.pinned_boundary_positions

    # Refuses pinning strictly inside an image span (Law 1).
    img_tokens = [1, 2, _BANK_KEY_FLAG | 1, _BANK_KEY_FLAG | 2, 3]
    refused = bank.pin_system_tools_boundary(
        runtime=rt,
        token_ids=img_tokens,
        cache=[_DummyKVLayer(offset=5)],
        system_tools_end=3,
    )
    assert refused is None


def test_boundary_aux_state_helpers_roundtrip_without_aliasing():
    raw = mx.arange(7 * 3, dtype=mx.float32).reshape(1, 7, 3)
    layer = _DummyKVLayer(offset=7, ratio=4, raw_keys=raw)
    aux = snapshot_boundary_aux_state([layer], position=7)
    assert 0 in aux
    assert aux[0]["qsa_tail_start"] == 4
    assert aux[0]["qsa_offset"] == 7

    dst = _DummyKVLayer(offset=7, ratio=4, raw_keys=mx.zeros((1, 7, 3), dtype=mx.float32))
    restore_boundary_aux_state([dst], aux)
    assert np.array_equal(np.array(dst.raw_keys[:, 4:7, :]), np.array(raw[:, 4:7, :]))
    # Mutating dst must not mutate captured aux tensor.
    dst.raw_keys[:, 4:7, :] = -999.0
    assert np.array_equal(
        np.array(aux[0]["qsa_pending_raw_keys"]), np.array(raw[:, 4:7, :])
    )


# ---------------------------------------------------------------------------
# 4. C7: Safe async cold_tier background staging
# ---------------------------------------------------------------------------


def test_c7_staged_encode_is_mlx_free_and_byte_identical_to_sync_encode(monkeypatch):
    monkeypatch.delenv("MTPLX_SSD_DEFERRED_ENCODE", raising=False)
    assert _deferred_encode_enabled() is True
    monkeypatch.setenv("MTPLX_SSD_DEFERRED_ENCODE", "0")
    assert _deferred_encode_enabled() is False
    monkeypatch.delenv("MTPLX_SSD_DEFERRED_ENCODE", raising=False)

    rng = np.random.default_rng(1206)
    # Multi-head blocked KV (axis 2 = 40 >= 2 * block_size=8) in bfloat16 & float16,
    # plus single-head blocked KV (outer == 1), plus strided transposed view.
    k_bf16 = mx.array(rng.standard_normal((1, 2, 40, 6)).astype(np.float32)).astype(mx.bfloat16)
    v_f16 = mx.array(rng.standard_normal((1, 1, 40, 6)).astype(np.float16))
    strided = mx.arange(2 * 6 * 4, dtype=mx.float32).reshape(6, 2, 4).transpose(1, 0, 2)
    gdn = mx.array(rng.standard_normal((1, 4, 8, 8)).astype(np.float32))
    logits = mx.array(rng.standard_normal((1, 16)).astype(np.float32))
    hidden = mx.array(rng.standard_normal((1, 8)).astype(np.float32)).astype(mx.bfloat16)
    snap = CacheSnapshot(
        states=((k_bf16, v_f16), (strided, gdn)),
        meta_states=({"offset": 40}, {"kind": "gdn"}),
    )
    mtp_snap = CacheSnapshot(states=(v_f16,), meta_states=({"offset": 40},))
    b_snap = CacheSnapshot(states=(None, (gdn,)), meta_states=(None, None))

    sync_encoded = encode_payload(
        cache_snapshot=snap,
        logits=logits,
        hidden=hidden,
        mtp_history_snapshot=mtp_snap,
        gdn_boundaries=((16, b_snap, hidden),),
        has_recurrent=True,
        block_size=8,
    )
    staged = stage_payload(
        cache_snapshot=snap,
        logits=logits,
        hidden=hidden,
        mtp_history_snapshot=mtp_snap,
        gdn_boundaries=((16, b_snap, hidden),),
        has_recurrent=True,
        block_size=8,
        unit_bytes=128,  # Forces recursive sub-row slicing on multi-head tensors!
    )
    _assert_no_mlx_arrays(staged)
    assert staged.nbytes == sync_encoded.nbytes

    async_encoded = encode_staged_payload(staged, consume=True)
    assert async_encoded.spec == sync_encoded.spec
    assert async_encoded.tensors == sync_encoded.tensors
    assert async_encoded.nbytes == sync_encoded.nbytes
    # consume=True released every raw staged buffer immediately.
    assert all(buf is None for buf in staged.buffers)


def test_c7_recursive_tensor_bytes_bounds_every_unit():
    arr = mx.arange(1 * 2 * 16 * 4, dtype=mx.float32).reshape(1, 2, 16, 4)
    seen_sizes: list[int] = []
    unit_limit = 4 * 4 * 4  # 64 bytes (< 1 head's 256 bytes!)
    codec = TreeCodec(
        unit_bytes=unit_limit,
        on_unit=lambda _kind, _sec, nbytes: seen_sizes.append(nbytes),
    )
    raw = codec._tensor_bytes(arr, list(arr.shape))
    assert seen_sizes and max(seen_sizes) <= unit_limit
    assert raw == np.array(arr).tobytes()


def test_c7_async_cold_tier_roundtrip_mutation_isolation_and_compression(tmp_path):
    for comp in ("none", "zlib"):
        tier = SessionBankColdTier(
            base_dir=tmp_path / f"tier-{comp}",
            mode="on",
            min_prefix_tokens=4,
            block_size=8,
            blob_compression=comp,
        )
        try:
            # Compressible patterned tensor so zlib exercises the compressed branch.
            k_arr = mx.zeros((1, 2, 32, 8), dtype=mx.float32)
            k_arr[:, :, 5, :] = 3.5
            k_expected = np.array(k_arr).copy()
            v_arr = mx.ones((1, 2, 32, 8), dtype=mx.bfloat16)
            v_expected = np.array(v_arr.view(mx.uint16)).copy()
            logits = mx.arange(12, dtype=mx.float32).reshape(1, 12)

            class _Entry:
                token_ids = tuple(range(1, 33))
                model_path = "models/test-c7"
                mtp_enabled = True
                hidden_variant = "post_norm"
                template_hash = "t-c7"
                mtp_history_policy = "cycle"
                draft_head_identity = "dh-c7"
                policy_fingerprint = "template=t-c7;depth=3"
                session_id = "sess-c7"
                snapshot_epoch = 32
                mtp_snapshot_epoch = None
                cache_snapshot = CacheSnapshot(
                    states=((k_arr, v_arr),), meta_states=({"offset": 32},)
                )
                hidden = mx.full((1, 8), 2.0, dtype=mx.float32)
                mtp_history_snapshot = None
                gdn_boundaries = ()
                has_recurrent = False
                nbytes = int(k_arr.nbytes + v_arr.nbytes + logits.nbytes + hidden.nbytes)

            entry = _Entry()
            entry.logits = logits

            # Hold foreground busy during writer step using an Event so mutation runs
            # BEFORE the background worker finishes block-slicing / disk writes.
            hold_writer = threading.Event()
            writer_entered_pause = threading.Event()
            orig_pause = tier._pause_for_foreground

            def _tracked_pause():
                if hold_writer.is_set():
                    writer_entered_pause.set()
                orig_pause()

            tier._pause_for_foreground = _tracked_pause  # type: ignore[method-assign]
            # Stage with foreground idle, then pause writer right before it runs.
            enqueued_busy = {"stage_done": False}
            tier.foreground_busy = lambda: enqueued_busy["stage_done"] and hold_writer.is_set()
            hold_writer.set()
            assert tier.put_entry(entry, capabilities=["ar_insert", "mtp_full"]) is True
            enqueued_busy["stage_done"] = True

            # Mutate the source MLX arrays right after put_entry returns!
            k_arr[:] = -777.0
            v_arr[:] = mx.array(9.0, dtype=mx.bfloat16)
            mx.eval(k_arr, v_arr)

            hold_writer.clear()
            assert tier.flush(timeout_s=10.0) is True
            stats = tier.stats()
            assert stats["writes_staged_async"] == 1
            assert stats["staged_encodes_completed"] == 1
            assert stats["writes_completed"] == 1
            assert stats["writer_backlog_bytes"] == 0
            if comp == "zlib":
                assert stats["compressed_blobs_written"] >= 1
                assert stats["compression_bytes_saved"] > 0

            rec = tier.lookup(
                tuple(range(1, 40)),
                model_path="models/test-c7",
                mtp_enabled=True,
                hidden_variant="post_norm",
                template_hash="t-c7",
                mtp_history_policy="cycle",
                draft_head_identity="dh-c7",
                policy_fingerprint="template=t-c7;depth=3",
            )
            assert rec is not None
            rk, rv = rec.cache_snapshot.states[0]
            assert np.array_equal(np.array(rk), k_expected)
            assert np.array_equal(np.array(rv.view(mx.uint16)), v_expected)
        finally:
            tier.close(flush=True, timeout_s=5.0)


def test_c7_foreground_pause_yield_and_clean_shutdown_no_polling(tmp_path):
    tier = SessionBankColdTier(
        base_dir=tmp_path / "tier-pause",
        mode="on",
        min_prefix_tokens=4,
        block_size=4,
    )
    try:
        busy_event = threading.Event()
        paused_event = threading.Event()
        tier.foreground_busy = busy_event.is_set

        class _Entry:
            token_ids = tuple(range(1, 25))
            model_path = "models/pause"
            mtp_enabled = False
            hidden_variant = None
            template_hash = None
            mtp_history_policy = None
            draft_head_identity = None
            policy_fingerprint = "p"
            session_id = "s-pause"
            snapshot_epoch = 24
            mtp_snapshot_epoch = None
            cache_snapshot = CacheSnapshot(
                states=(mx.ones((1, 2, 24, 4), dtype=mx.float32),),
                meta_states=({"offset": 24},),
            )
            logits = mx.ones((1, 4), dtype=mx.float32)
            hidden = None
            mtp_history_snapshot = None
            gdn_boundaries = ()
            has_recurrent = False
            nbytes = 24 * 2 * 4 * 4 + 16

        # 1. Foreground busy during owner-thread staging aborts immediately & releases backlog.
        busy_event.set()
        with pytest.raises(ColdEncodeInterrupted):
            tier.put_entry(_Entry(), raise_on_yield=True)
        assert tier._pending_bytes == 0
        assert tier.stats()["encode_yields_foreground"] == 1

        # 2. Foreground arrives mid-background-slicing: writer yields cleanly and resumes on clear.
        busy_event.clear()
        orig_pause = tier._pause_for_foreground
        slice_seen = {"n": 0}

        def _pause_and_trip():
            slice_seen["n"] += 1
            if slice_seen["n"] == 2:
                busy_event.set()
                paused_event.set()
            orig_pause()

        tier._pause_for_foreground = _pause_and_trip  # type: ignore[method-assign]
        assert tier.put_entry(_Entry()) is True
        assert paused_event.wait(timeout=5.0), "writer never yielded mid-staged-encode"
        assert tier.stats()["writes_completed"] == 0
        busy_event.clear()
        assert tier.flush(timeout_s=10.0) is True
        stats = tier.stats()
        assert stats["writes_completed"] == 1
        assert stats["staged_encodes_completed"] == 1
        assert stats["writer_foreground_pauses"] >= 1
        assert stats["encode_yields_foreground"] == 1  # unchanged by writer pause
        assert tier._pending_bytes == 0

        # 3. Legacy raw DeferredPayload (live MLX arrays) is STILL rejected.
        legacy_deferred = DeferredPayload(
            cache_snapshot=_Entry.cache_snapshot,
            logits=_Entry.logits,
            hidden=None,
            mtp_history_snapshot=None,
            gdn_boundaries=(),
            has_recurrent=False,
            block_size=4,
        )
        legacy_pending = PendingWrite(
            entry_id="legacy-live-mlx",
            token_ids=(1, 2, 3, 4),
            metadata={"prefix_len": 4, "nbytes": 64},
            payload_spec=None,
            tensors={},
            deferred=legacy_deferred,
            pinned_nbytes=64,
        )
        tier._pending_bytes += 64
        tier._queue.put_nowait(legacy_pending)
        assert tier.flush(timeout_s=5.0) is True
        assert tier.stats()["skipped_deferred_retired"] == 1
        assert tier._pending_bytes == 0

        # 4. Shutdown while writer is paused wakes promptly without hanging or leaking pending bytes.
        shutdown_paused = threading.Event()

        def _pause_forever():
            busy_event.set()
            shutdown_paused.set()
            orig_pause()

        tier._pause_for_foreground = _pause_forever  # type: ignore[method-assign]
        busy_event.clear()
        e2 = _Entry()
        e2.token_ids = tuple(range(100, 124))
        ref_holder = weakref.ref(e2)
        assert tier.put_entry(e2) is True
        del e2
        assert shutdown_paused.wait(timeout=5.0)
        tier.close(timeout_s=5.0)
        gc.collect()
        assert not tier._writer.is_alive()
        assert tier._pending_bytes == 0
        assert tier._queue.unfinished_tasks == 0
        assert ref_holder() is None
        # Subsequent put_entry after close returns False cleanly.
        assert tier.put_entry(_Entry()) is False
    finally:
        tier.close(timeout_s=5.0)
