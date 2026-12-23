"""A partial restore of a recurrent (hybrid GDN) entry lands on a stored
recurrent boundary for EVERY gap, tiny ones included.

Until 2026-09-08 gaps of 1..8 tokens kept the attention-only "tokenizer drift"
tolerance on hybrid entries: the KV was trimmed to matched-1 but the GDN/conv
state stayed at the entry's end, and the caller then re-forwarded token
matched-1 on it -- state from up to eight tokens the new prompt does not
contain plus one token consumed twice (three audits reproduced it with this
probe). Attention-only entries keep the tolerance: there the trim is exact.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.cache_state import snapshot_cache, snapshot_untrimmable_cache
from mtplx.session_bank import SessionBank


class _FakeKV:
    """Trimmable attention KV: offset carried by the keys' seq axis."""

    def __init__(self, offset: int = 0) -> None:
        self.keys = mx.arange(offset, dtype=mx.float32).reshape(1, 1, offset, 1)
        self.offset = int(offset)

    @property
    def state(self):
        return (self.keys,)

    @state.setter
    def state(self, value) -> None:
        (keys,) = value
        self.keys = keys
        self.offset = int(keys.shape[2])

    @property
    def meta_state(self):
        return (str(self.offset),)

    @meta_state.setter
    def meta_state(self, value) -> None:
        self.offset = int(value[0])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(int(self.offset), int(n))
        self.offset -= n
        return n


class _FakeRecurrent:
    """Non-trimmable GDN-style entry: state = [conv, gdn] stamped with the token count."""

    def __init__(self, consumed: int = 0) -> None:
        self.cache = [mx.array([float(consumed)]), mx.array([float(consumed)])]

    @property
    def state(self):
        return self.cache

    @state.setter
    def state(self, value) -> None:
        self.cache = [v for v in value]

    def replace_state(self, value) -> None:
        self.cache = [v for v in value]

    @property
    def meta_state(self):
        return ("owned_recurrent_state", "persistent_eval")

    @meta_state.setter
    def meta_state(self, value) -> None:
        pass

    def is_trimmable(self) -> bool:
        return False


def _runtime(hybrid: bool):
    return SimpleNamespace(
        model_path=Path("hybrid-tiny" if hybrid else "attn-tiny"),
        mtp_enabled=True,
        make_cache=(lambda: [_FakeKV(), _FakeRecurrent()]) if hybrid else (lambda: [_FakeKV()]),
        make_mtp_cache=lambda: [_FakeKV()],
    )


def _entry(bank, rt, *, hybrid: bool, prefix_len: int, boundary_at: int | None):
    live = [_FakeKV(prefix_len), _FakeRecurrent(prefix_len)] if hybrid else [_FakeKV(prefix_len)]
    boundaries = None
    if boundary_at is not None:
        at_boundary = [_FakeKV(boundary_at), _FakeRecurrent(boundary_at)]
        boundaries = [(boundary_at, snapshot_untrimmable_cache(at_boundary), None)]
    return bank.put(
        runtime=rt,
        token_ids=list(range(prefix_len)),
        cache=live,
        logits=mx.zeros((1, 4)),
        hidden=mx.zeros((1, 1, 2)),
        hidden_variant="post_norm",
        mtp_history_policy="committed",
        mtp_history_snapshot=snapshot_cache([_FakeKV(prefix_len - 1)]),
        snapshot_epoch=prefix_len,
        mtp_snapshot_epoch=prefix_len,
        gdn_boundaries=boundaries,
    )


P = 100


@pytest.mark.parametrize("gap", [1, 4, 8, 9, 40])
def test_hybrid_partial_restore_lands_on_the_boundary_for_every_gap(gap):
    rt = _runtime(True)
    bank = SessionBank()
    entry = _entry(bank, rt, hybrid=True, prefix_len=P + gap, boundary_at=P - 2)
    assert entry is not None and entry.has_recurrent
    result = bank.restore_entry_prefix_cache(rt, entry, P, mode="clone")
    assert result is not None
    cache, mtp_cache, _mode, restore_point, _hidden = result
    kv, rec = cache
    assert restore_point == P - 2
    assert kv.offset == P - 2
    # the recurrent state is the boundary's, never the entry's end
    assert float(rec.state[1][0]) == float(P - 2)
    assert mtp_cache[0].offset == P - 3


@pytest.mark.parametrize("gap", [1, 8])
def test_hybrid_partial_restore_without_a_boundary_declines(gap):
    rt = _runtime(True)
    bank = SessionBank()
    entry = _entry(bank, rt, hybrid=True, prefix_len=P + gap, boundary_at=None)
    assert entry is not None and entry.has_recurrent
    assert bank.restore_entry_prefix_cache(rt, entry, P, mode="clone") is None
    assert bank.last_miss_reason == "no_snapshot_coverage"


@pytest.mark.parametrize("gap", [1, 8])
def test_attention_only_partial_restore_keeps_the_exact_trim(gap):
    rt = _runtime(False)
    bank = SessionBank()
    entry = _entry(bank, rt, hybrid=False, prefix_len=P + gap, boundary_at=None)
    assert entry is not None and not entry.has_recurrent
    result = bank.restore_entry_prefix_cache(rt, entry, P, mode="clone")
    assert result is not None
    cache, _mtp, _mode, restore_point, _hidden = result
    assert restore_point == P
    assert cache[0].offset == P - 1  # seed-forward slot: the caller re-runs token P-1


def test_nano_repeated_image_restores_gdp_checkpoint_without_speculative_rollback():
    from mtplx.models.nemochonk import NemoChonkGDPCache
    from mtplx.vision.splice import VisionSplice, vision_bank_key_ids

    def trunk(n=0):
        gdp = NemoChonkGDPCache(
            num_v_heads=1, v_head_dim=1, qk_head_dim=1, conv_dim=3, conv_kernel_size=4,
        )
        gdp.offset = n
        gdp.state = [mx.array([float(n)]), mx.array([-float(n)])]
        return [_FakeKV(n), gdp]  # Attention first to expose a partial trim.

    image = VisionSplice(7, None, image_digests=(123,), pad_counts=(316,))
    prompt = vision_bank_key_ids([1] + [7] * 316 + [2], image)
    tokens = prompt + [3] * 360
    n, end = len(prompt), len(tokens)
    rt = _runtime(True)
    rt.make_cache = trunk
    bank = SessionBank()
    live, draft = trunk(end), [_FakeKV(end - 1)]
    entry = bank.put(
        runtime=rt, token_ids=tokens, cache=live, logits=mx.zeros((1, 4)), hidden=None,
        keep_live_ref=True, mtp_history_cache_ref=draft, mtp_history_snapshot=snapshot_cache(draft),
        gdn_boundaries=[(n, snapshot_untrimmable_cache(trunk(n + 1)), None)],
    )
    assert entry.cache_ref is live and not live[1].is_trimmable()
    # A checkpoint with the wrong cursor must leave every layer and lease intact.
    assert bank.restore_entry_prefix_cache(rt, entry, n, mode="reference") is None
    assert bank.last_miss_reason == "no_snapshot_coverage"
    assert entry.cache_ref is live and live[0].offset == live[1].offset == end
    assert entry.mtp_history_cache_ref is draft and draft[0].offset == end - 1

    entry.gdn_boundaries = [(n, snapshot_untrimmable_cache(trunk(n)), None)]
    for mode in ("clone", "reference"):
        cache, mtp, storage, point, _ = bank.restore_entry_prefix_cache(rt, entry, n, mode=mode)
        assert storage == ("clone" if mode == "clone" else "reference_lease")
        assert point == cache[0].offset == cache[1].offset == n
        assert [float(x[0]) for x in cache[1].state] == [n, -n]
        assert mtp[0].offset == n - 1
        if mode == "clone":
            assert entry.cache_ref is live and live[0].offset == live[1].offset == end
            assert entry.mtp_history_cache_ref is draft and draft[0].offset == end - 1
    # The full snapshot remains available for an exact retry after the lease moved.
    exact = bank.restore(rt, tokens)
    assert exact.cache[0].offset == exact.cache[1].offset == end
    assert exact.mtp_history_cache[0].offset == end - 1


def test_short_draft_snapshot_does_not_consume_shared_trunk():
    rt, bank = _runtime(False), SessionBank()
    live = [_FakeKV(40)]
    owner, borrower = [
        bank.put(
            runtime=rt, token_ids=[token] * 40, cache=live, logits=None, hidden=None,
            keep_live_ref=True, mtp_history_snapshot=snapshot_cache([_FakeKV(3)]),
        )
        for token in (1, 2)
    ]
    assert bank.restore_entry_prefix_cache(rt, borrower, 32, mode="reference") is None
    assert owner.cache_ref is borrower.cache_ref is live and live[0].offset == 40


def test_tensor_offset_kv_cache_materialized_offset_trims_and_unmaterialized_fails_closed():
    """Materialized TensorOffsetKVCache carries an mx.array scalar offset; lease
    trim validation and trimming must support it while keeping unmaterialized /
    short offsets fail-closed without consuming the lease."""
    from mtplx.graphbank import TensorOffsetKVCache
    from mtplx.session_bank import (
        _cache_kv_offset,
        _cache_ref_trimmable_by,
        _cache_ref_trimmable_to,
    )

    def _make_tensor_kv(offset: int, cls=TensorOffsetKVCache):
        cap = max(int(offset), 64)
        return cls(
            mx.zeros((1, 1, cap, 4), dtype=mx.float32),
            mx.zeros((1, 1, cap, 4), dtype=mx.float32),
            int(offset),
        )

    kv_live = _make_tensor_kv(50)
    assert isinstance(kv_live.offset, mx.array)
    assert kv_live._concrete_offset() == 50
    rec_live = _FakeRecurrent(50)
    live_cache = [kv_live, rec_live]
    # _cache_kv_offset intentionally stays None for TensorOffset* adapters.
    assert _cache_kv_offset(live_cache) is None
    assert _cache_ref_trimmable_to(live_cache, 40) is True
    assert _cache_ref_trimmable_to(live_cache, 60) is False
    assert _cache_ref_trimmable_by([kv_live], 10) is True
    assert _cache_ref_trimmable_by([kv_live], 60) is False

    rt = _runtime(True)
    bank = SessionBank()
    at_40 = [_FakeKV(40), _FakeRecurrent(40)]
    boundary_40 = snapshot_untrimmable_cache(at_40)
    entry = bank.put(
        runtime=rt,
        token_ids=list(range(50)),
        cache=live_cache,
        logits=mx.zeros((1, 4)),
        hidden=mx.zeros((1, 1, 2)),
        hidden_variant="post_norm",
        snapshot_epoch=50,
        gdn_boundaries=[(40, boundary_40, None)],
    )
    assert entry is not None
    assert entry.lease_kv_offset is None
    entry.cache_ref = live_cache
    entry.mtp_snapshot_epoch = None
    entry.mtp_history_snapshot = None
    entry.mtp_history_cache_ref = None

    restored = bank.restore_entry_prefix_cache(rt, entry, 40, mode="reference")
    assert restored is not None
    restored_cache, _mtp, restore_mode, restore_point, _hidden = restored
    assert restore_mode == "reference_lease"
    assert restore_point == 40
    assert restored_cache is live_cache
    assert restored_cache[0]._concrete_offset() == 40
    assert float(restored_cache[1].state[1][0]) == 40.0

    # Unmaterialized tracer-like offset (_concrete_offset() -> None) must fail
    # closed with no_snapshot_coverage and leave cache_ref intact.
    class _UnmaterializedTensorKV(TensorOffsetKVCache):
        def _concrete_offset(self):
            return None

    unmat_kv = _make_tensor_kv(50, cls=_UnmaterializedTensorKV)
    unmat_cache = [unmat_kv, _FakeRecurrent(50)]
    assert _cache_ref_trimmable_to(unmat_cache, 40) is False
    entry2 = bank.put(
        runtime=rt,
        token_ids=list(range(100, 150)),
        cache=[_FakeKV(50), _FakeRecurrent(50)],
        logits=mx.zeros((1, 4)),
        hidden=mx.zeros((1, 1, 2)),
        hidden_variant="post_norm",
        snapshot_epoch=50,
        gdn_boundaries=[(40, boundary_40, None)],
    )
    assert entry2 is not None
    entry2.cache_ref = unmat_cache
    entry2.lease_kv_offset = None
    entry2.mtp_snapshot_epoch = None
    entry2.mtp_history_snapshot = None
    entry2.mtp_history_cache_ref = None
    assert bank.restore_entry_prefix_cache(rt, entry2, 40, mode="reference") is None
    assert bank.last_miss_reason == "no_snapshot_coverage"
    assert entry2.cache_ref is unmat_cache


def test_tensor_offset_live_lease_records_materialized_baseline_and_rewinds_both_layers():
    """Banking a live lease containing a materialized TensorOffsetKVCache at
    offset 12 must record baseline 12 (not None) so advancing BOTH KV and
    recurrent to 17 and restoring the 12-token prefix rewinds BOTH to 12."""
    from mtplx.graphbank import TensorOffsetKVCache
    from mtplx.session_bank import _lease_advance

    cap = 64
    kv = TensorOffsetKVCache(
        mx.zeros((1, 1, cap, 4), dtype=mx.float32),
        mx.zeros((1, 1, cap, 4), dtype=mx.float32),
        12,
    )
    rec = _FakeRecurrent(12)
    live_cache = [kv, rec]

    at_12 = [_FakeKV(12), _FakeRecurrent(12)]
    anchor_12 = snapshot_untrimmable_cache(at_12)
    rt = _runtime(True)
    # Force live_ref_only lease banking (oversized relative to per_session_max_bytes).
    bank = SessionBank(max_bytes=1 << 20, per_session_max_bytes=1)
    tokens_12 = list(range(1, 13))
    entry = bank.put(
        runtime=rt,
        token_ids=tokens_12,
        cache=live_cache,
        logits=mx.zeros((1, 4)),
        hidden=mx.zeros((1, 1, 2)),
        hidden_variant="post_norm",
        keep_live_ref=True,
        snapshot_epoch=12,
        gdn_boundaries=[(12, anchor_12, None)],
    )
    assert entry is not None
    assert entry.live_ref_only is True
    assert entry.lease_kv_offset == 12
    assert entry.lease_kv_offset_is_tensor is True
    assert _lease_advance(entry) == 0

    # Advance BOTH KV (12 -> 17) and recurrent (12 -> 17) in place.
    kv.update_and_fetch(
        mx.ones((1, 1, 5, 4), dtype=mx.float32),
        mx.ones((1, 1, 5, 4), dtype=mx.float32),
    )
    rec.replace_state([mx.array([17.0]), mx.array([17.0])])
    assert kv._concrete_offset() == 17
    assert float(rec.state[1][0]) == 17.0
    assert _lease_advance(entry) == 5

    # Restoring the 12-token prefix must rewind BOTH KV and recurrent back to 12!
    restored = bank.restore(
        rt,
        tokens_12,
        hidden_variant="post_norm",
        mode="reference",
    )
    assert restored is not None
    assert restored.restore_mode == "reference_lease"
    assert restored.cache is live_cache
    assert restored.cache[0]._concrete_offset() == 12
    assert float(restored.cache[1].state[0][0]) == 12.0
    assert float(restored.cache[1].state[1][0]) == 12.0

    # Without a recurrent anchor at 12, advancing 12 -> 17 must fail closed
    # without consuming the lease.
    kv2 = TensorOffsetKVCache(
        mx.zeros((1, 1, cap, 4), dtype=mx.float32),
        mx.zeros((1, 1, cap, 4), dtype=mx.float32),
        12,
    )
    rec2 = _FakeRecurrent(12)
    live_cache2 = [kv2, rec2]
    entry2 = bank.put(
        runtime=rt,
        token_ids=list(range(101, 113)),
        cache=live_cache2,
        logits=mx.zeros((1, 4)),
        hidden=mx.zeros((1, 1, 2)),
        hidden_variant="post_norm",
        keep_live_ref=True,
        snapshot_epoch=12,
        gdn_boundaries=None,
    )
    assert entry2 is not None and entry2.lease_kv_offset == 12
    kv2.update_and_fetch(
        mx.ones((1, 1, 5, 4), dtype=mx.float32),
        mx.ones((1, 1, 5, 4), dtype=mx.float32),
    )
    rec2.replace_state([mx.array([17.0]), mx.array([17.0])])
    assert _lease_advance(entry2) == 5
    assert (
        bank.restore(
            rt,
            list(range(101, 113)),
            hidden_variant="post_norm",
            mode="reference",
        )
        is None
    )
    assert bank.last_miss_reason == "no_snapshot_coverage"
    assert entry2.cache_ref is live_cache2


def test_missing_boundary_logits_none_does_not_grant_admission_credit_or_consume_lease():
    """A 42-token recurrent live-lease entry with a boundary at 40 and
    boundary_logits=None queried with a 40-token prompt must NOT get 40 tokens
    of admission credit in restore_plan() and must NOT be selected or have its
    live cache_ref consumed/trimmed."""
    rt = _runtime(True)
    bank = SessionBank(max_bytes=1 << 20, per_session_max_bytes=1)
    tokens_42 = list(range(1, 43))
    prompt_40 = list(range(1, 41))
    live_cache = [_FakeKV(42), _FakeRecurrent(42)]
    at_40 = [_FakeKV(40), _FakeRecurrent(40)]
    boundary_40 = snapshot_untrimmable_cache(at_40)

    entry = bank.put(
        runtime=rt,
        token_ids=tokens_42,
        cache=live_cache,
        logits=mx.zeros((1, 4)),
        hidden=mx.zeros((1, 1, 2)),
        hidden_variant="post_norm",
        keep_live_ref=True,
        snapshot_epoch=42,
        gdn_boundaries=[(40, boundary_40, mx.zeros((1, 1, 2)))],
        boundary_logits=None,
    )
    assert entry is not None
    assert entry.live_ref_only is True
    assert entry.boundary_logits is None
    assert entry.cache_ref is live_cache

    # 1) restore_plan() must grant 0 tokens of admission credit (NOT 40!).
    plan = bank.restore_plan(
        prompt_40,
        model_path=str(rt.model_path),
        mtp_enabled=rt.mtp_enabled,
        hidden_variant="post_norm",
    )
    assert plan["reuse_tokens"] == 0
    assert plan["source"] is None
    assert plan["keys"] == set()

    # 2) near_prefix_candidates() must drop/skip the entry before selection.
    candidates = bank.near_prefix_candidates(
        prompt_40,
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path=str(rt.model_path),
        mtp_enabled=rt.mtp_enabled,
        hidden_variant="post_norm",
    )
    assert candidates == []
    # Live lease was NEVER consumed or trimmed.
    assert entry.cache_ref is live_cache
    assert live_cache[0].offset == 42

    # 3) Once valid boundary_logits are present at 40, both admission plan and
    #    candidate selection recognize the 40-token restore cleanly.
    entry.boundary_logits = (40, mx.zeros((1, 4)))
    plan_ok = bank.restore_plan(
        prompt_40,
        model_path=str(rt.model_path),
        mtp_enabled=rt.mtp_enabled,
        hidden_variant="post_norm",
    )
    assert plan_ok["reuse_tokens"] == 40
    assert plan_ok["source"] is entry
    candidates_ok = bank.near_prefix_candidates(
        prompt_40,
        min_matched_tokens=4,
        block_size=8,
        block_min_matched_tokens=8,
        model_path=str(rt.model_path),
        mtp_enabled=rt.mtp_enabled,
        hidden_variant="post_norm",
    )
    assert len(candidates_ok) == 1
    assert candidates_ok[0][0] is entry
