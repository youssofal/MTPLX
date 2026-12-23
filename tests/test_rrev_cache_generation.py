"""CPU-only regression tests for FIX-3 (R-REV-1 generation/session_bank/cold_tier).

Covers all six R-REV-1 catches:
1. P0: Block-draft near-prefix restore uses physical KV cache offset (63 for a
   64-token attention-only match) while preserving recurrent GDN checkpoints
   that already include their boundary token (64 or interior 48).
2. P1: V3 SessionBank near-prefix lookups share SessionBank's canonical
   profile-stamped identity predicate so valid hits are accepted while true
   profile/attention_quant mismatches remain rejected.
3. P1: _BatchedUniformStream rewind restores bit_generator.state (including
   PCG64 has_uint32/uinteger) and replays consumed FP64 draws instead of
   calling bit_generator.advance().
4. P1: SessionBankColdTier incremental memo preserves full blob descriptors
   (encoding=zlib, stored_nbytes, checksum) across reuse turns.
5. P1: Block-draft bypass records executed_speculation_mode ("mtp"/"ar"),
   increments block_draft_bypass_* decline counters, and logs a loud WARNING.
6. P1: Block-draft receipts report actual prefill forward steps and record +
   warn on compiled-only propose/verify fallbacks with honest stage pcts.
"""

from __future__ import annotations

import functools
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import generation as gen
from mtplx.cache_bank.cold_tier import PendingWrite, SessionBankColdTier
from mtplx.cache_state import CacheSnapshot, snapshot_untrimmable_cache
from mtplx.sampling import SamplerConfig
from mtplx.session_bank import BANK_SCHEMA_VERSION, LEGACY_BANK_SCHEMA_VERSION, SessionBank


@pytest.fixture(autouse=True, scope="module")
def _force_mlx_cpu_device():
    """Keep all MLX allocations strictly on CPU (no GPU / Metal)."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


class _TokenRecordingKVLayer:
    """Trimmable KV layer storing each token id directly so skips/dupes are obvious."""

    def __init__(self, token_ids: list[int] | None = None) -> None:
        toks = list(token_ids or [])
        self.offset = len(toks)
        self.keys = (
            mx.array(toks, dtype=mx.int32).reshape(1, 1, len(toks), 1)
            if toks
            else None
        )
        self.meta_state: dict[str, Any] = {"offset": self.offset}

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        drop = min(int(n), self.offset)
        self.offset -= drop
        if self.keys is not None and self.offset > 0:
            self.keys = self.keys[:, :, : self.offset, :]
        elif self.offset == 0:
            self.keys = None
        self.meta_state = {"offset": self.offset}
        return drop

    def append_tokens(self, suffix: list[int]) -> None:
        if not suffix:
            return
        sfx = mx.array(suffix, dtype=mx.int32).reshape(1, 1, len(suffix), 1)
        self.keys = sfx if self.keys is None else mx.concatenate([self.keys, sfx], axis=2)
        self.offset += len(suffix)
        self.meta_state = {"offset": self.offset}

    def recorded_tokens(self) -> list[int]:
        if self.keys is None or self.offset == 0:
            return []
        return [int(x) for x in np.array(self.keys).reshape(-1).tolist()]

    @property
    def state(self):
        return self.keys

    @state.setter
    def state(self, val) -> None:
        self.keys = val
        self.offset = 0 if val is None else int(val.shape[2])
        self.meta_state = {"offset": self.offset}

    @property
    def nbytes(self) -> int:
        return 0 if self.keys is None else int(self.keys.nbytes)


class _DummyGDNLayer:
    """Non-trimmable recurrent layer tagging which token boundary it consumed."""

    def __init__(self, consumed_tokens: int = 0) -> None:
        self._state = [
            mx.full((1, 2, 2), float(consumed_tokens), dtype=mx.float32),
            mx.full((1, 2, 2, 2), float(consumed_tokens) + 0.5, dtype=mx.float32),
        ]
        self.meta_state = {"consumed_tokens": int(consumed_tokens)}

    def is_trimmable(self) -> bool:
        return False

    @property
    def consumed_marker(self) -> int:
        return int(round(float(np.array(self._state[0]).reshape(-1)[0])))

    @property
    def state(self):
        return self._state

    @state.setter
    def state(self, val) -> None:
        self._state = [val[0], val[1]]

    @property
    def nbytes(self) -> int:
        return int(self._state[0].nbytes + self._state[1].nbytes)


class _StubBankRuntime:
    def __init__(self, model_path: str = "/models/rrev-test", *, hybrid: bool = False) -> None:
        self.model_path = Path(model_path)
        self.mtp_enabled = True
        self.hybrid = bool(hybrid)

    def make_cache(self) -> list[Any]:
        if self.hybrid:
            return [_TokenRecordingKVLayer(), _DummyGDNLayer(0)]
        return [_TokenRecordingKVLayer()]


def _make_bd_result(
    *,
    prompt_tokens: int = 16,
    native_propose: int = 4,
    compiled_propose: int = 0,
    eager_propose: int = 0,
    native_verify: int = 4,
    compiled_verify: int = 0,
    eager_verify: int = 0,
    extra: dict[str, Any] | None = None,
) -> SimpleNamespace:
    total_verify = native_verify + compiled_verify + eager_verify
    return SimpleNamespace(
        tokens=[11, 12],
        text="ok",
        finish_reason="stop",
        prompt_tokens=prompt_tokens,
        generated_tokens=2,
        prefill_s=0.01,
        decode_s=0.02,
        total_s=0.03,
        rounds=total_verify,
        accepted_drafts=1,
        propose_s=0.005,
        verify_s=0.01,
        commit_s=0.001,
        block_size=8,
        head="pairwise",
        quant_bits=4,
        tokens_per_round=2.0,
        accepted_per_round=1.0,
        propose_ms_per_round=1.0,
        verify_ms_per_round=2.0,
        commit_ms_per_round=0.1,
        native_propose_rounds=native_propose,
        compiled_propose_rounds=compiled_propose,
        eager_propose_rounds=eager_propose,
        native_verify_rounds=native_verify,
        compiled_verify_rounds=compiled_verify,
        eager_verify_rounds=eager_verify,
        extra={} if extra is None else dict(extra),
        exactness_class="smode_std",
        vision_active=False,
        rope_delta=None,
        ttft_s=0.01,
        smode_receipt={"mode": "smode_std"},
    )


def _eq_rng_state(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq_rng_state(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


# ---------------------------------------------------------------------------
# 1. P0: Block drafting near-prefix restore offset (attention-only vs hybrid)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("keep_live_ref", (False, True))
def test_p0_block_draft_near_prefix_attention_only_uses_physical_offset_63(
    keep_live_ref: bool,
) -> None:
    rt = _StubBankRuntime(hybrid=False)
    bank = SessionBank(max_entries=8, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    stored_tokens = list(range(100, 170))  # 70 tokens
    edited_prompt = list(range(100, 164)) + [901, 902, 903, 904]  # 64 shared, gap=6

    entry = bank.put(
        runtime=rt,
        token_ids=stored_tokens,
        cache=[_TokenRecordingKVLayer(stored_tokens)],
        logits=mx.ones((1, 4), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        template_hash="tmpl-1",
        mtp_history_policy="cycle",
        draft_head_identity="dh-1",
        policy_fingerprint="template=tmpl-1;attention_quant=exact",
        session_id="sess-attn",
        keep_live_ref=keep_live_ref,
    )
    assert entry is not None

    hit = gen._restore_block_draft_near_prefix(
        rt,
        edited_prompt,
        edited_prompt,
        session_bank=bank,
        session_id="sess-attn",
        base_hidden_variant="post_norm",
        template_hash="tmpl-1",
        policies_to_try=["cycle"],
        draft_head_identity="dh-1",
        policy_fingerprint="template=tmpl-1;attention_quant=exact",
        min_restore_tokens=0,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
    )
    assert hit is not None
    near_cache, restore_point, _source, is_ssd, _elapsed = hit
    assert is_ssd is False
    # 64-token attention-only match trims to 63 KV rows; suffix prefill must resume at 63.
    assert restore_point == 63
    assert near_cache[0].offset == 63

    # Replay suffix prompt_ids[restore_point:] and verify token 63 (id 163) is NOT skipped.
    near_cache[0].append_tokens(edited_prompt[restore_point:])
    assert near_cache[0].recorded_tokens() == edited_prompt


def test_p0_block_draft_near_prefix_attention_only_does_not_burn_lease_at_floor() -> None:
    rt = _StubBankRuntime(hybrid=False)
    bank = SessionBank(max_entries=8, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    stored_tokens = list(range(100, 170))
    edited_prompt = list(range(100, 164)) + [901, 902, 903]  # 64 shared -> 63 physical rows

    live_cache = [_TokenRecordingKVLayer(stored_tokens)]
    entry = bank.put(
        runtime=rt,
        token_ids=stored_tokens,
        cache=live_cache,
        logits=mx.ones((1, 4), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        mtp_history_policy="cycle",
        policy_fingerprint="template=t",
        session_id="sess-lease",
        keep_live_ref=True,
    )
    assert entry is not None
    assert entry.cache_ref is live_cache

    # Exact restore already has 63 rows; 64-token attention match only yields 63 physical rows.
    hit = gen._restore_block_draft_near_prefix(
        rt,
        edited_prompt,
        edited_prompt,
        session_bank=bank,
        session_id="sess-lease",
        base_hidden_variant="post_norm",
        template_hash=None,
        policies_to_try=["cycle"],
        draft_head_identity=None,
        policy_fingerprint="template=t",
        min_restore_tokens=63,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
    )
    assert hit is None
    assert entry.cache_ref is live_cache
    assert live_cache[0].offset == 70


@pytest.mark.parametrize("boundary_pos", (64, 48))
def test_p0_block_draft_near_prefix_hybrid_gdn_preserves_boundary_token(
    boundary_pos: int,
) -> None:
    rt = _StubBankRuntime(hybrid=True)
    bank = SessionBank(max_entries=8, max_bytes=1 << 24, per_session_max_bytes=1 << 24)
    stored_tokens = list(range(200, 270))  # 70 tokens
    edited_prompt = list(range(200, 264)) + [801, 802, 803, 804]  # 64 shared, gap=6

    boundary_cache = [_TokenRecordingKVLayer(stored_tokens[:boundary_pos]), _DummyGDNLayer(boundary_pos)]
    boundary_snap = snapshot_untrimmable_cache(boundary_cache)
    full_cache = [_TokenRecordingKVLayer(stored_tokens), _DummyGDNLayer(70)]

    entry = bank.put(
        runtime=rt,
        token_ids=stored_tokens,
        cache=full_cache,
        logits=mx.ones((1, 4), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        template_hash="tmpl-h",
        mtp_history_policy="cycle",
        draft_head_identity="dh-h",
        policy_fingerprint="template=tmpl-h;attention_quant=exact",
        session_id="sess-hybrid",
        gdn_boundaries=[(boundary_pos, boundary_snap, None)],
    )
    assert entry is not None

    served_probe: dict[str, Any] = {}
    orig_restore = bank.restore_entry_prefix_cache

    @functools.wraps(orig_restore)
    def _spy_restore(*args, **kwargs):
        out = orig_restore(*args, **kwargs)
        if "served_out" in kwargs and isinstance(kwargs["served_out"], dict):
            served_probe.update(kwargs["served_out"])
        return out

    bank.restore_entry_prefix_cache = _spy_restore  # type: ignore[method-assign]

    hit = gen._restore_block_draft_near_prefix(
        rt,
        edited_prompt,
        edited_prompt,
        session_bank=bank,
        session_id="sess-hybrid",
        base_hidden_variant="post_norm",
        template_hash="tmpl-h",
        policies_to_try=["cycle"],
        draft_head_identity="dh-h",
        policy_fingerprint="template=tmpl-h;attention_quant=exact",
        min_restore_tokens=0,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
    )
    assert hit is not None
    near_cache, restore_point, _source, _is_ssd, _elapsed = hit
    assert served_probe["boundary_used"] is True
    assert served_probe["cache_offset"] == boundary_pos
    # Boundary checkpoint already includes token boundary_pos - 1; must NOT rewind by 1.
    assert restore_point == boundary_pos
    assert near_cache[0].offset == boundary_pos
    assert near_cache[1].consumed_marker == boundary_pos

    near_cache[0].append_tokens(edited_prompt[restore_point:])
    assert near_cache[0].recorded_tokens() == edited_prompt


def test_p0_block_draft_near_prefix_duck_typed_bank_without_served_out() -> None:
    stored = list(range(10, 80))
    edited = list(range(10, 74)) + [999, 1000]
    trimmed_cache = [_TokenRecordingKVLayer(stored[:63])]

    class _Entry:
        prefix_len = 70
        has_recurrent = False
        live_ref_only = False
        cache_ref = None
        cache_source = "ram"
        ssd_cache_hit = False
        model_path = "/models/duck"
        hidden_variant = "post_norm"
        template_hash = None
        mtp_history_policy = "cycle"
        draft_head_identity = None
        policy_fingerprint = "p=1"
        mtp_snapshot_epoch = None
        snapshot_epoch = 70

    class _DuckBank:
        def near_prefix_candidates(self, *_a, **_kw):
            return [(_Entry(), 64)]

        def restore_entry_prefix_cache(self, _rt, _entry, _matched, *, mode="clone", cache_factory=None):
            return (trimmed_cache, None, mode, 64, None)

    rt = SimpleNamespace(model_path="/models/duck", mtp_enabled=True)
    hit = gen._restore_block_draft_near_prefix(
        rt,
        edited,
        edited,
        session_bank=_DuckBank(),
        session_id=None,
        base_hidden_variant="post_norm",
        template_hash=None,
        policies_to_try=["cycle"],
        draft_head_identity=None,
        policy_fingerprint="p=1",
        min_restore_tokens=0,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
    )
    assert hit is not None
    near_cache, restore_point, *_ = hit
    assert restore_point == 63
    near_cache[0].append_tokens(edited[restore_point:])
    assert near_cache[0].recorded_tokens() == edited


def test_p0_block_draft_near_prefix_rejects_inconsistent_layer_offsets() -> None:
    edited = list(range(10, 74)) + [999]
    bad_cache = [
        _TokenRecordingKVLayer(list(range(10, 73))),  # 63
        _TokenRecordingKVLayer(list(range(10, 74))),  # 64
    ]

    class _Entry:
        prefix_len = 70
        has_recurrent = False
        live_ref_only = False
        cache_ref = None
        cache_source = "ram"
        ssd_cache_hit = False
        model_path = "/models/bad"
        hidden_variant = "post_norm"
        template_hash = None
        mtp_history_policy = "cycle"
        draft_head_identity = None
        policy_fingerprint = "p=1"
        mtp_snapshot_epoch = None
        snapshot_epoch = 70

    class _BadBank:
        def near_prefix_candidates(self, *_a, **_kw):
            return [(_Entry(), 64)]

        def restore_entry_prefix_cache(self, _rt, _entry, _matched, *, mode="clone", cache_factory=None):
            return (bad_cache, None, mode, 64, None)

    rt = SimpleNamespace(model_path="/models/bad", mtp_enabled=True)
    assert (
        gen._restore_block_draft_near_prefix(
            rt,
            edited,
            edited,
            session_bank=_BadBank(),
            session_id=None,
            base_hidden_variant="post_norm",
            template_hash=None,
            policies_to_try=["cycle"],
            draft_head_identity=None,
            policy_fingerprint="p=1",
            min_restore_tokens=0,
            vision_splice=None,
            inside_image=None,
            cache_factory=None,
        )
        is None
    )


# ---------------------------------------------------------------------------
# 2. P1: V3 profile-stamped SessionBank near-prefix identity parity
# ---------------------------------------------------------------------------


def test_p1_v3_bank_accepts_valid_near_prefix_and_rejects_mismatches() -> None:
    rt = _StubBankRuntime(hybrid=False)
    bank = SessionBank(
        max_entries=8,
        max_bytes=1 << 24,
        per_session_max_bytes=1 << 24,
        bank_schema_version=BANK_SCHEMA_VERSION,
        execution_profile_digest="prof-v3-exact",
        kv_layout="paged_bf16",
        compute_mode="lossless",
    )
    stored_tokens = list(range(1, 71))
    edited_prompt = list(range(1, 65)) + [777, 778, 779]
    raw_fp = "template=t1;attention_quant=exact;depth=3"

    entry = bank.put(
        runtime=rt,
        token_ids=stored_tokens,
        cache=[_TokenRecordingKVLayer(stored_tokens)],
        logits=mx.ones((1, 4), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        template_hash="t1",
        mtp_history_policy="cycle",
        draft_head_identity="dh-1",
        policy_fingerprint=raw_fp,
        session_id="sess-v3",
    )
    assert entry is not None
    # Confirm SessionBank actually stamped the V3 fields onto entry.policy_fingerprint.
    assert entry.policy_fingerprint != raw_fp
    assert "prof-v3-exact" in str(entry.policy_fingerprint)

    # Valid near-prefix hit with unstamped request fingerprint must SUCCEED.
    hit = gen._restore_block_draft_near_prefix(
        rt,
        edited_prompt,
        edited_prompt,
        session_bank=bank,
        session_id="sess-v3",
        base_hidden_variant="post_norm",
        template_hash="t1",
        policies_to_try=["cycle"],
        draft_head_identity="dh-1",
        policy_fingerprint=raw_fp,
        min_restore_tokens=0,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
    )
    assert hit is not None
    assert hit[1] == 63

    # Decode-only key change (depth=3 -> depth=2) stays compatible on the same V3 profile.
    assert gen._entry_matches_restore_lookup(
        entry,
        rt,
        hidden_variant="post_norm",
        template_hash="t1",
        mtp_history_policy="cycle",
        draft_head_identity="dh-1",
        policy_fingerprint="template=t1;attention_quant=exact;depth=2",
        session_bank=bank,
    )

    # Mismatched attention_quant MUST be rejected.
    miss_quant = gen._restore_block_draft_near_prefix(
        rt,
        edited_prompt,
        edited_prompt,
        session_bank=bank,
        session_id="sess-v3",
        base_hidden_variant="post_norm",
        template_hash="t1",
        policies_to_try=["cycle"],
        draft_head_identity="dh-1",
        policy_fingerprint="template=t1;attention_quant=hc-q8;depth=3",
        min_restore_tokens=0,
        vision_splice=None,
        inside_image=None,
        cache_factory=None,
    )
    assert miss_quant is None

    # Mismatched profile digest / kv_layout / compute_mode / schema version MUST be rejected.
    for kwargs in (
        {"execution_profile_digest": "prof-v3-other"},
        {"kv_layout": "paged_q8"},
        {"compute_mode": "smode_std"},
        {"bank_schema_version": LEGACY_BANK_SCHEMA_VERSION},
    ):
        other_bank = SessionBank(
            max_entries=8,
            max_bytes=1 << 24,
            per_session_max_bytes=1 << 24,
            bank_schema_version=kwargs.get("bank_schema_version", BANK_SCHEMA_VERSION),
            execution_profile_digest=kwargs.get("execution_profile_digest", "prof-v3-exact"),
            kv_layout=kwargs.get("kv_layout", "paged_bf16"),
            compute_mode=kwargs.get("compute_mode", "lossless"),
        )
        assert not gen._entry_matches_restore_lookup(
            entry,
            rt,
            hidden_variant="post_norm",
            template_hash="t1",
            mtp_history_policy="cycle",
            draft_head_identity="dh-1",
            policy_fingerprint=raw_fp,
            session_bank=other_bank,
        )


# ---------------------------------------------------------------------------
# 3. P1: Seeded sampling bit-exactness after buffered uniform draws
# ---------------------------------------------------------------------------


def test_p1_batched_uniform_stream_seed_42_preserves_pcg64_halfword() -> None:
    ref = np.random.default_rng(42)
    first_ref = int(ref.integers(0, 2**31 - 1))
    u_ref = float(ref.random())
    state_ref = ref.bit_generator.state
    next_seed_ref = int(ref.integers(0, 2**31 - 1))
    assert next_seed_ref == 1662057957
    assert state_ref["has_uint32"] == 1

    cand = np.random.default_rng(42)
    stream = gen._BatchedUniformStream(cand, block_size=1024)
    assert int(cand.integers(0, 2**31 - 1)) == first_ref
    assert stream.draw() == u_ref
    stream.sync()
    assert _eq_rng_state(cand.bit_generator.state, state_ref)
    assert int(cand.integers(0, 2**31 - 1)) == 1662057957


@pytest.mark.parametrize("bg_cls", (np.random.PCG64, np.random.PCG64DXSM, np.random.Philox))
@pytest.mark.parametrize("consumed", (0, 1, 2, 17, 64))
def test_p1_batched_uniform_stream_sync_and_cross_refill_restore_bit_exact(
    bg_cls: type,
    consumed: int,
) -> None:
    ref = np.random.Generator(bg_cls(42))
    first_int = int(ref.integers(0, 2**31 - 1))
    ref_uniforms = [float(ref.random()) for _ in range(consumed)]
    ref_state = ref.bit_generator.state
    tail_ints_ref = [int(ref.integers(0, 2**31 - 1)) for _ in range(4)]
    tail_floats_ref = [float(ref.random()) for _ in range(4)]

    # 1) sync() rewind
    rng_sync = np.random.Generator(bg_cls(42))
    stream_sync = gen._BatchedUniformStream(rng_sync, block_size=64)
    assert int(rng_sync.integers(0, 2**31 - 1)) == first_int
    got_sync = stream_sync.draw_many(consumed)
    assert got_sync == ref_uniforms
    stream_sync.sync()
    assert _eq_rng_state(rng_sync.bit_generator.state, ref_state)
    assert [int(rng_sync.integers(0, 2**31 - 1)) for _ in range(4)] == tail_ints_ref
    assert [float(rng_sync.random()) for _ in range(4)] == tail_floats_ref

    # 2) restore(checkpoint) across a forced buffer refill
    rng_rst = np.random.Generator(bg_cls(42))
    stream_rst = gen._BatchedUniformStream(rng_rst, block_size=32)
    assert int(rng_rst.integers(0, 2**31 - 1)) == first_int
    assert stream_rst.draw_many(consumed) == ref_uniforms
    ckpt = stream_rst.checkpoint()
    _ = stream_rst.draw_many(100)  # force multiple refills (gen changes)
    stream_rst.restore(ckpt)
    assert _eq_rng_state(rng_rst.bit_generator.state, ref_state)
    assert [int(rng_rst.integers(0, 2**31 - 1)) for _ in range(4)] == tail_ints_ref
    assert [float(rng_rst.random()) for _ in range(4)] == tail_floats_ref


# ---------------------------------------------------------------------------
# 4. P1: Incremental SSD memo preserves zlib compression metadata
# ---------------------------------------------------------------------------


def test_p1_cold_tier_incremental_reuse_preserves_zlib_metadata_and_roundtrips(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MTPLX_SSD_INCREMENTAL_ENCODE", "1")
    tier = SessionBankColdTier(
        base_dir=tmp_path / "cold-zlib-inc",
        mode="on",
        min_prefix_tokens=4,
        block_size=16,
        blob_compression="zlib",
    )
    try:
        caps = ("ar_insert", "mtp_full")

        def _make_entry(tokens: tuple[int, ...], k_tensor: mx.array) -> SimpleNamespace:
            logits = mx.arange(8, dtype=mx.float32).reshape(1, 8)
            hidden = mx.full((1, 8), float(len(tokens)), dtype=mx.float32)
            return SimpleNamespace(
                token_ids=tokens,
                model_path="models/test-zlib-inc",
                mtp_enabled=True,
                hidden_variant="post_norm",
                template_hash="t-z",
                mtp_history_policy="cycle",
                draft_head_identity="dh-z",
                policy_fingerprint="template=t-z",
                session_id="sess-zlib",
                snapshot_epoch=len(tokens),
                mtp_snapshot_epoch=None,
                cache_snapshot=CacheSnapshot(
                    states=((k_tensor,),),
                    meta_states=({"offset": len(tokens)},),
                ),
                logits=logits,
                hidden=hidden,
                mtp_history_snapshot=None,
                gdn_boundaries=(),
                has_recurrent=False,
                nbytes=int(k_tensor.nbytes + logits.nbytes + hidden.nbytes),
            )

        def _assert_byte_exact(
            rec: Any,
            expected_k: np.ndarray,
            expected_logits: np.ndarray,
            expected_hidden: np.ndarray,
        ) -> None:
            assert rec is not None
            got_k = np.array(rec.cache_snapshot.states[0][0])
            assert np.array_equal(got_k, expected_k)
            assert got_k.dtype == expected_k.dtype and got_k.tobytes() == expected_k.tobytes()
            assert rec.logits is not None
            got_logits = np.array(rec.logits)
            assert got_logits.dtype == expected_logits.dtype
            assert got_logits.tobytes() == expected_logits.tobytes()
            assert rec.hidden is not None
            got_hidden = np.array(rec.hidden)
            assert got_hidden.dtype == expected_hidden.dtype
            assert got_hidden.tobytes() == expected_hidden.tobytes()

        # Turn 1: 32 tokens = two 16-token blocks of 4,096 bytes each (hits _encode_tensor_blocks).
        # Each zero-filled 4,096-byte block compresses to ~41 bytes under zlib level=1.
        block_a = mx.zeros((1, 4, 16, 16), dtype=mx.float32)
        block_b = mx.ones((1, 4, 16, 16), dtype=mx.float32)
        assert int(block_a.nbytes) == 4096
        k_t1 = mx.concatenate([block_a, block_b], axis=2)
        k_t1_expected = np.array(k_t1).copy()
        t1_tokens = tuple(range(1, 33))
        e1 = _make_entry(t1_tokens, k_t1)
        e1_logits_expected = np.array(e1.logits).copy()
        e1_hidden_expected = np.array(e1.hidden).copy()
        assert tier.put_entry(e1, capabilities=caps) is True
        assert tier.flush(timeout_s=10.0) is True
        memo_after_t1 = tier._block_memo("sess-zlib")
        assert memo_after_t1
        zlib_descs = [d for d in memo_after_t1.values() if d.get("encoding") == "zlib"]
        assert len(zlib_descs) >= 2, "block memo dropped encoding=zlib"
        assert zlib_descs[0]["nbytes"] == 4096
        assert int(zlib_descs[0]["stored_nbytes"]) < 128

        # Restore turn 1 from SSD: decompresses the initial zlib blocks byte-identically.
        rec1 = tier.lookup(
            t1_tokens + (98,),
            model_path="models/test-zlib-inc",
            mtp_enabled=True,
            hidden_variant="post_norm",
            template_hash="t-z",
            mtp_history_policy="cycle",
            draft_head_identity="dh-z",
            policy_fingerprint="template=t-z",
        )
        _assert_byte_exact(rec1, k_t1_expected, e1_logits_expected, e1_hidden_expected)

        # Turn 2: extends prefix with a third block; first two 4,096-byte blocks are reused via memo.
        tail_block = mx.full((1, 4, 16, 16), 2.25, dtype=mx.float32)
        k_t2 = mx.concatenate([k_t1, tail_block], axis=2)
        k_t2_expected = np.array(k_t2).copy()
        t2_tokens = tuple(range(1, 49))
        e2 = _make_entry(t2_tokens, k_t2)
        e2_logits_expected = np.array(e2.logits).copy()
        e2_hidden_expected = np.array(e2.hidden).copy()
        assert tier.put_entry(e2, capabilities=caps) is True
        assert tier.flush(timeout_s=10.0) is True
        assert tier.stats()["incremental_reused_blobs"] >= 2

        # Verify persisted payload.json for turn 2 retains encoding=zlib & stored_nbytes.
        payload_files = sorted((tmp_path / "cold-zlib-inc" / "entries").rglob("payload.json"))
        assert len(payload_files) >= 2
        for pf in payload_files:
            payload = json.loads(pf.read_text(encoding="utf-8"))
            blobs_4k = [
                b for b in payload["tensor_blobs"].values() if int(b["nbytes"]) == 4096
            ]
            assert blobs_4k
            for b in blobs_4k:
                assert b.get("encoding") == "zlib"
                assert int(b.get("stored_nbytes", 0)) < 128

        # Restore turn 2 from SSD: must decompress the reused blocks bit-identically.
        rec2 = tier.lookup(
            t2_tokens + (99,),
            model_path="models/test-zlib-inc",
            mtp_enabled=True,
            hidden_variant="post_norm",
            template_hash="t-z",
            mtp_history_policy="cycle",
            draft_head_identity="dh-z",
            policy_fingerprint="template=t-z",
        )
        _assert_byte_exact(rec2, k_t2_expected, e2_logits_expected, e2_hidden_expected)

        # Turn 3: chained incremental reuse must ALSO keep encoding=zlib intact.
        tail3 = mx.full((1, 4, 16, 16), -1.5, dtype=mx.float32)
        k_t3 = mx.concatenate([k_t2, tail3], axis=2)
        k_t3_expected = np.array(k_t3).copy()
        t3_tokens = tuple(range(1, 65))
        e3 = _make_entry(t3_tokens, k_t3)
        e3_logits_expected = np.array(e3.logits).copy()
        e3_hidden_expected = np.array(e3.hidden).copy()
        assert tier.put_entry(e3, capabilities=caps) is True
        assert tier.flush(timeout_s=10.0) is True
        assert tier.stats()["incremental_reused_blobs"] >= 5
        payload_files_t3 = sorted((tmp_path / "cold-zlib-inc" / "entries").rglob("payload.json"))
        assert len(payload_files_t3) >= 3
        for pf in payload_files_t3:
            payload = json.loads(pf.read_text(encoding="utf-8"))
            blobs_4k = [
                b for b in payload["tensor_blobs"].values() if int(b["nbytes"]) == 4096
            ]
            assert blobs_4k
            for b in blobs_4k:
                assert b.get("encoding") == "zlib"
                assert int(b.get("stored_nbytes", 0)) < 128
        rec3 = tier.lookup(
            t3_tokens + (100,),
            model_path="models/test-zlib-inc",
            mtp_enabled=True,
            hidden_variant="post_norm",
            template_hash="t-z",
            mtp_history_policy="cycle",
            draft_head_identity="dh-z",
            policy_fingerprint="template=t-z",
        )
        _assert_byte_exact(rec3, k_t3_expected, e3_logits_expected, e3_hidden_expected)

        # _store_block_memo also preserves arbitrary extra descriptor fields (e.g. checksum).
        pending = PendingWrite(
            entry_id="e-extra",
            token_ids=tuple(range(1, 17)),
            metadata={"prefix_len": 16},
            payload_spec={},
            tensors={},
            pinned_nbytes=64,
            fingerprints={"t0": ("k0",)},
            memo_key="sess-extra",
        )
        tier._store_block_memo(
            pending,
            {
                "t0": {
                    "sha256": "deadbeef",
                    "nbytes": 4096,
                    "encoding": "zlib",
                    "stored_nbytes": 41,
                    "checksum": "crc32:12345678",
                }
            },
        )
        assert tier._block_memo("sess-extra")[("k0",)] == {
            "sha256": "deadbeef",
            "nbytes": 4096,
            "encoding": "zlib",
            "stored_nbytes": 41,
            "checksum": "crc32:12345678",
        }
    finally:
        tier.close(flush=True, timeout_s=5.0)


# ---------------------------------------------------------------------------
# 5. P1: Honest executed_speculation_mode & decline warning on bypass
# ---------------------------------------------------------------------------


def test_p1_block_draft_bypass_records_reason_executed_mode_and_warns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import mtplx.block_draft as bd_pkg

    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: None)
    rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    base_kwargs = dict(
        mode="mtp",
        max_tokens=4,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        speculation_mode="block-drafter",
    )

    cases = [
        ({"constraint": object()}, "block_draft_bypass_structured_output", "mtp"),
        ({"first_token_logprobs_top_k": 5}, "block_draft_bypass_logprobs", "mtp"),
        (
            # The block drafter's check applies a client's controls: they turn nothing off.
            {"sampler": SamplerConfig(temperature=1.0, top_p=0.95, top_k=20, repetition_penalty=1.1)},
            "block_draft_no_drafter",
            "mtp",
        ),
        ({"repetition_stop": True}, "block_draft_bypass_repetition_stop", "mtp"),
        # ThinkingGuard runs natively inside generate_block_draft (no thinking_guard bypass).
        ({"thinking_guard": SimpleNamespace(enabled=True)}, "block_draft_no_drafter", "mtp"),
        ({"loop_guard": True}, "block_draft_bypass_loop_guard", "mtp"),
        ({"mode": "ar"}, "block_draft_bypass_ar_mode", "ar"),
        ({}, "block_draft_no_drafter", "mtp"),
    ]
    for overrides, expected_reason, expected_exec in cases:
        bypass: dict[str, str] = {}
        kw = {**base_kwargs, **overrides, "bypass_out": bypass}
        assert gen._maybe_generate_block_draft(rt, [1, 2, 3, 4], **kw) is None
        assert bypass == {
            "reason": expected_reason,
            "requested_speculation_mode": "block-drafter",
            "executed_speculation_mode": expected_exec,
        }

    # Direct caller without bypass_out must emit a loud WARNING on structured-output bypass.
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        assert (
            gen._maybe_generate_block_draft(
                rt, [1, 2, 3, 4], **{**base_kwargs, "constraint": object()}
            )
            is None
        )
    assert len(caplog.records) == 1
    assert "block_draft_bypass_structured_output=1" in caplog.records[0].getMessage()

    # S-Mode auto with loaded block_drafter also records structured-output bypass.
    rt.block_drafter = object()
    auto_bypass: dict[str, str] = {}
    assert (
        gen._maybe_generate_block_draft(
            rt,
            [1, 2, 3, 4],
            **{
                **base_kwargs,
                "speculation_mode": "auto",
                "smode_session": object(),
                "constraint": object(),
                "bypass_out": auto_bypass,
            },
        )
        is None
    )
    assert auto_bypass["reason"] == "block_draft_bypass_structured_output"
    assert auto_bypass["executed_speculation_mode"] == "mtp"


class _ScriptedLoopRuntime:
    """Minimal synthetic CPU runtime compatible with generate_ar & generate_mtpk."""

    def __init__(self, *, vocab: int = 16, hidden: int = 16) -> None:
        self.vocab = vocab
        self.hidden = hidden
        self.model_path = Path("/models/fake-scripted")
        self.mtp_enabled = True
        self.backend_id = "qwen3_5"
        self.model = SimpleNamespace(args=SimpleNamespace(model_type="qwen3_5"))
        self.config = SimpleNamespace(
            model_type="qwen3_5", vocab_size=vocab, hidden_size=hidden
        )
        self.raw_config = {
            "model_type": "qwen3_5",
            "vocab_size": vocab,
            "hidden_size": hidden,
        }
        self.contract = SimpleNamespace(
            concat_order="hidden_then_embed",
            base_hidden_variant="post_norm",
            mtp_hidden_variant="post_norm",
        )
        self.tokenizer = SimpleNamespace(
            eos_token_id=None,
            eos_token_ids=set(),
            pad_token_id=None,
            decode=lambda ids, **_kw: " ".join(str(int(t)) for t in ids),
        )
        self.a3b_compiled_target_prefix_factory = None
        self.a3b_whole_moe_installed = False
        self.qwen4_relaxed_draft_ties = False
        self.mtp_adapter_path = None
        self.diagnostic_counters: dict[str, int] = {}

    def make_cache(self) -> list[Any]:
        return [_TokenRecordingKVLayer()]

    def make_mtp_cache(self) -> None:
        return None

    def embed_tokens(self, input_ids: mx.array) -> mx.array:
        b, seq = int(input_ids.shape[0]), int(input_ids.shape[1])
        return mx.zeros((b, seq, self.hidden), dtype=mx.float32)

    def _one_hot(self, tok: int) -> mx.array:
        arr = np.full((self.vocab,), -10.0, dtype=np.float32)
        arr[int(tok) % self.vocab] = 10.0
        return mx.array(arr)

    def forward_ar(
        self,
        input_ids: mx.array,
        *,
        cache: Any = None,
        return_hidden: bool = False,
        **_kw: Any,
    ):
        ids = [int(x) for x in np.asarray(input_ids).reshape(-1).tolist()]
        cache[0].append_tokens(ids)
        rows = [self._one_hot((tok + 1) % self.vocab) for tok in ids]
        logits = mx.stack(rows, axis=0)[None, :, :]
        if return_hidden:
            return logits, mx.zeros((1, len(ids), self.hidden), dtype=mx.float32)
        return logits

    def forward_ar_capture(
        self,
        input_ids: mx.array,
        *,
        cache: Any = None,
        return_hidden: bool = True,
        **kw: Any,
    ):
        out = self.forward_ar(input_ids, cache=cache, return_hidden=return_hidden, **kw)
        if return_hidden:
            return out[0], out[1], None
        return out, None

    def draft_mtp(
        self, hidden: mx.array, token_ids: mx.array, *, mtp_cache: Any = None, **_kw: Any
    ):
        tok = int(np.asarray(token_ids).reshape(-1)[-1])
        return self._one_hot((tok + 1) % self.vocab)[None, None, :], hidden


def test_p1_generate_ar_reports_executed_mode_decline_and_warns_on_block_draft_bypass(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rt = _ScriptedLoopRuntime()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out = gen.generate_ar(
            rt,
            [1, 2, 3],
            max_tokens=2,
            sampler=SamplerConfig(temperature=0.0),
            seed=0,
            stop_token_ids=set(),
            speculation_mode="block-drafter",
        )
    assert out.stats.requested_speculation_mode == "block-drafter"
    assert out.stats.executed_speculation_mode == "ar"
    assert out.stats.v3_runtime_receipt["requested_speculation_mode"] == "block-drafter"
    assert out.stats.v3_runtime_receipt["executed_speculation_mode"] == "ar"
    assert out.stats.decline_counters == {"block_draft_bypass_ar_mode": 1}
    assert out.stats.top_decline_reason == "block_draft_bypass_ar_mode"
    assert out.stats.v3_runtime_receipt["decline_counters"] == {"block_draft_bypass_ar_mode": 1}
    assert out.stats.v3_runtime_receipt["top_decline_reason"] == "block_draft_bypass_ar_mode"
    assert any("block_draft_bypass_ar_mode=1" in rec.getMessage() for rec in caplog.records)


def test_p1_generate_mtpk_reports_executed_mode_and_decline_on_structured_output_bypass(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class _FakeConstraint:
        completed = False
        stopped = False
        masked_steps = 0
        mask_time_s = 0.0

        def mask_logits_row(self, logits: mx.array) -> mx.array:
            self.masked_steps += 1
            return logits

        def mask_window_logits(self, logits: mx.array, _tokens: list[int]) -> mx.array:
            self.masked_steps += 1
            return logits

        def validate_prefix(self, tokens: list[int]) -> int:
            return len(tokens)

        def advance_many(self, toks: list[int]) -> None:
            if toks:
                self.completed = True
                self.stopped = True

    rt = _ScriptedLoopRuntime()
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out = gen.generate_mtpk(
            rt,
            [1, 2, 3],
            max_tokens=1,
            sampler=SamplerConfig(temperature=0.0),
            seed=0,
            stop_token_ids=set(),
            speculative_depth=2,
            constraint=_FakeConstraint(),
            speculation_mode="block-drafter",
        )
    assert out.stats.requested_speculation_mode == "block-drafter"
    assert out.stats.executed_speculation_mode == "mtp"
    assert out.stats.v3_runtime_receipt["requested_speculation_mode"] == "block-drafter"
    assert out.stats.v3_runtime_receipt["executed_speculation_mode"] == "mtp"
    assert out.stats.decline_counters.get("block_draft_bypass_structured_output") == 1
    assert (
        out.stats.v3_runtime_receipt["decline_counters"].get(
            "block_draft_bypass_structured_output"
        )
        == 1
    )
    assert any(
        "block_draft_bypass_structured_output=1" in rec.getMessage()
        for rec in caplog.records
    )


# ---------------------------------------------------------------------------
# 6. P1: Block-draft receipts report prefill steps & compiled fallbacks
# ---------------------------------------------------------------------------


def test_p1_block_draft_receipt_reports_prefill_steps_and_compiled_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import mtplx.block_draft as bd_pkg

    bd_dir = tmp_path / "bd"
    bd_dir.mkdir()
    (bd_dir / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: bd_dir)
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: SimpleNamespace())

    rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    call_kwargs = dict(
        mode="mtp",
        max_tokens=8,
        sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=object(),
        constraint=None,
        first_token_logprobs_top_k=None,
        speculation_mode="block-drafter",
    )

    # Case A: Cold prompt (2 prefill forward chunks) + compiled-only propose & verify fallback.
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd_result(
            prompt_tokens=64,
            native_propose=1,
            compiled_propose=3,
            eager_propose=0,
            native_verify=2,
            compiled_verify=2,
            eager_verify=0,
            extra={
                "prefill_capture_skip": {"chunks_total": 2},
                "fused_round_native_rounds": 1,
                "verify_width_counts": {"8": 4},
            },
        ),
    )
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out = gen._maybe_generate_block_draft(rt, list(range(64)), **call_kwargs)
    assert out is not None
    st = out.stats
    assert st.requested_speculation_mode == "block-drafter"
    assert st.executed_speculation_mode == "block-drafter"
    assert st.v3_runtime_receipt["executed_speculation_mode"] == "block-drafter"
    assert st.prefill_chunks == 2
    assert st.prefill_total_steps == 2
    assert st.prefill_native_steps == 0
    assert st.prefill_native_pct == 0.0
    assert st.v3_runtime_receipt["prefill_total_steps"] == 2
    assert st.v3_runtime_receipt["prefill_native_steps"] == 0
    assert st.v3_runtime_receipt["prefill_native_pct"] == 0.0
    assert st.draft_native_rounds == 1
    assert st.draft_total_rounds == 4
    assert st.draft_native_pct == 25.0
    assert st.verify_native_rounds == 2
    assert st.verify_total_rounds == 4
    assert st.verify_native_pct == 50.0
    assert st.native_round_pct == 25.0
    assert st.decline_counters == {
        "block_draft_propose_compiled": 3,
        "block_draft_verify_compiled": 2,
    }
    assert st.round_decline_counters == st.decline_counters
    assert st.top_decline_reason == "block_draft_propose_compiled"
    assert st.v3_runtime_receipt["decline_counters"] == st.decline_counters
    assert st.v3_runtime_receipt["top_decline_reason"] == "block_draft_propose_compiled"
    assert len(caplog.records) == 1
    warn_msg = caplog.records[0].getMessage()
    assert "block_draft_propose_compiled=3" in warn_msg
    assert "block_draft_verify_compiled=2" in warn_msg

    # Case B: Zero decode rounds + warm cache hit (chunks_total=0) -> None (never 100.0), no warning.
    caplog.clear()
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd_result(
            prompt_tokens=16,
            native_propose=0,
            compiled_propose=0,
            eager_propose=0,
            native_verify=0,
            compiled_verify=0,
            eager_verify=0,
            extra={"prefill_capture_skip": {"chunks_total": 0}},
        ),
    )
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out_zero = gen._maybe_generate_block_draft(rt, list(range(16)), **call_kwargs)
    assert out_zero is not None
    assert out_zero.stats.prefill_total_steps == 0
    assert out_zero.stats.prefill_native_pct is None
    assert out_zero.stats.draft_native_pct is None
    assert out_zero.stats.verify_native_pct is None
    assert out_zero.stats.native_round_pct is None
    assert out_zero.stats.decline_counters == {}
    assert out_zero.stats.top_decline_reason is None
    assert len(caplog.records) == 0

    # Case C: All-native decode on a cold 1-chunk prompt -> prefill_total_steps=1, no false warning.
    caplog.clear()
    monkeypatch.setattr(
        bd_pkg,
        "generate_block_draft",
        lambda *_a, **_kw: _make_bd_result(
            prompt_tokens=16,
            native_propose=4,
            compiled_propose=0,
            eager_propose=0,
            native_verify=4,
            compiled_verify=0,
            eager_verify=0,
            extra={"prefill_capture_skip": {"chunks_total": 1}},
        ),
    )
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        out_clean = gen._maybe_generate_block_draft(rt, list(range(16)), **call_kwargs)
    assert out_clean is not None
    assert out_clean.stats.prefill_total_steps == 1
    assert out_clean.stats.prefill_native_pct == 0.0
    assert out_clean.stats.native_round_pct == 100.0
    assert out_clean.stats.decline_counters == {}
    assert len(caplog.records) == 0


# ---------------------------------------------------------------------------
# R3-FIX-1 (R2-REV-1) targeted regression tests
# ---------------------------------------------------------------------------


def test_r3_p0_lossless_mtp_warm_gdn_cycle_restore_no_duplicate_boundary_token() -> None:
    """Honor bank_served['boundary_used'] even without boundary_hidden or Inkling flag."""

    class _CountingHybridRuntime(_ScriptedLoopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.forwarded_batches: list[list[int]] = []

        def make_cache(self) -> list[Any]:
            return [_TokenRecordingKVLayer(), _DummyGDNLayer(0)]

        def forward_ar(
            self,
            input_ids: mx.array,
            *,
            cache: Any = None,
            return_hidden: bool = False,
            **_kw: Any,
        ):
            ids = [int(x) for x in np.asarray(input_ids).reshape(-1).tolist()]
            self.forwarded_batches.append(ids)
            cache[0].append_tokens(ids)
            prev = cache[1].consumed_marker
            cache[1] = _DummyGDNLayer(prev + len(ids))
            rows = [self._one_hot((tok + 1) % self.vocab) for tok in ids]
            logits = mx.stack(rows, axis=0)[None, :, :]
            if return_hidden:
                return logits, mx.zeros((1, len(ids), self.hidden), dtype=mx.float32)
            return logits

    rt = _CountingHybridRuntime()
    assert getattr(rt, "session_restore_uses_bank_boundary", False) is False
    bank = SessionBank(max_entries=8, max_bytes=1 << 26, per_session_max_bytes=1 << 26)

    stored_tokens = list(range(1000, 2032))  # 1,032 tokens
    boundary_pos = 1024
    new_prompt = stored_tokens[:boundary_pos] + [9001, 9002, 9003, 9004]  # 1,028 tokens

    boundary_cache = [
        _TokenRecordingKVLayer(stored_tokens[:boundary_pos]),
        _DummyGDNLayer(boundary_pos),
    ]
    boundary_snap = snapshot_untrimmable_cache(boundary_cache)
    full_cache = [_TokenRecordingKVLayer(stored_tokens), _DummyGDNLayer(len(stored_tokens))]

    entry = bank.put(
        runtime=rt,
        token_ids=stored_tokens,
        cache=full_cache,
        logits=mx.ones((1, rt.vocab), dtype=mx.float32),
        hidden=None,
        hidden_variant="post_norm",
        template_hash="tmpl-gdn",
        mtp_history_policy="cycle",
        draft_head_identity="dh-gdn",
        policy_fingerprint="template=tmpl-gdn;attention_quant=exact",
        session_id="sess-gdn-cycle",
        gdn_boundaries=[(boundary_pos, boundary_snap, None)],
    )
    assert entry is not None

    state = gen.restore_or_prefill_prompt_state(
        rt,
        new_prompt,
        base_hidden_variant="post_norm",
        mtp_hidden_variant="post_norm",
        mtp_history_policy="cycle",
        session_bank=bank,
        session_id="sess-gdn-cycle",
        template_hash="tmpl-gdn",
        draft_head_identity="dh-gdn",
        policy_fingerprint="template=tmpl-gdn;attention_quant=exact",
        store_prefix_snapshot=False,
    )
    assert state.cache_hit is True
    assert state.cached_tokens == 1024
    assert state.suffix_tokens == 4
    assert state.restore_served["boundary_restore"] is True
    assert state.restore_served["bank"]["boundary_used"] is True
    # Boundary token 1,023 (id 2023) must NOT be replayed; only the 4 suffix tokens run.
    assert [t for batch in rt.forwarded_batches for t in batch] == [9001, 9002, 9003, 9004]
    assert state.trunk_cache[0].offset == 1028
    assert state.trunk_cache[0].recorded_tokens() == new_prompt
    assert state.trunk_cache[1].consumed_marker == 1028


def test_r3_p1_block_draft_bypasses_penalties_and_detects_cached_drafter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import mtplx.block_draft as bd_pkg

    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: None)
    rt = SimpleNamespace(
        model=SimpleNamespace(),
        config={"model_type": "qwen4_moe"},
        tokenizer=SimpleNamespace(decode=lambda toks: "ok", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    base_kwargs = dict(
        mode="mtp",
        max_tokens=4,
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=None,
        vision_splice=None,
        smode_session=None,
        constraint=None,
        first_token_logprobs_top_k=None,
        speculation_mode="block-drafter",
    )

    # Item 2: non-zero presence_penalty / frequency_penalty now stay on the
    # block-draft lane (unpenalized draft proposal + exact penalized verify),
    # so they proceed past the penalty check (hitting no_drafter here).
    for penalty_kw in (
        {"presence_penalty": 0.5},
        {"presence_penalty": -0.25},
        {"frequency_penalty": 0.4},
        {"frequency_penalty": -0.1},
    ):
        bypass: dict[str, str] = {}
        sampler = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20, **penalty_kw)
        assert (
            gen._maybe_generate_block_draft(
                rt, [1, 2, 3, 4], sampler=sampler, bypass_out=bypass, **base_kwargs
            )
            is None
        )
        assert bypass == {
            "reason": "block_draft_no_drafter",
            "requested_speculation_mode": "block-drafter",
            "executed_speculation_mode": "mtp",
        }

    # Neutral penalties proceed past penalty check (hitting no_drafter here).
    neutral_bypass: dict[str, str] = {}
    assert (
        gen._maybe_generate_block_draft(
            rt,
            [1, 2, 3, 4],
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
            bypass_out=neutral_bypass,
            **base_kwargs,
        )
        is None
    )
    assert neutral_bypass["reason"] == "block_draft_no_drafter"

    # Item 3: automatic S-Mode detects drafters stored in _mtplx_block_drafter_cache.
    rt._mtplx_block_drafter_cache = {("empty",): None}
    empty_bypass: dict[str, str] = {}
    assert (
        gen._maybe_generate_block_draft(
            rt,
            [1, 2, 3, 4],
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
            **{
                **base_kwargs,
                "speculation_mode": "auto",
                "smode_session": object(),
                "constraint": object(),
                "bypass_out": empty_bypass,
            },
        )
        is None
    )
    # Cold and warm S-Mode requests must record request-level bypasses identically.
    assert empty_bypass == {
        "reason": "block_draft_bypass_structured_output",
        "requested_speculation_mode": "auto",
        "executed_speculation_mode": "mtp",
    }

    rt._mtplx_block_drafter_cache = {("cached-path", 4): object()}
    cached_bypass: dict[str, str] = {}
    assert (
        gen._maybe_generate_block_draft(
            rt,
            [1, 2, 3, 4],
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
            **{
                **base_kwargs,
                "speculation_mode": "auto",
                "smode_session": object(),
                "constraint": object(),
                "bypass_out": cached_bypass,
            },
        )
        is None
    )
    assert cached_bypass == {
        "reason": "block_draft_bypass_structured_output",
        "requested_speculation_mode": "auto",
        "executed_speculation_mode": "mtp",
    }

    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        assert (
            gen._maybe_generate_block_draft(
                rt,
                [1, 2, 3, 4],
                sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
                **{
                    **base_kwargs,
                    "speculation_mode": "auto",
                    "smode_session": object(),
                    "constraint": object(),
                },
            )
            is None
        )
    assert any(
        "block_draft_bypass_structured_output=1" in rec.getMessage()
        for rec in caplog.records
    )


def test_r3_p1_inkling_and_gemma_early_returns_stamp_speculation_route(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import mtplx.backends.gemma4_assistant as g4_mod
    import mtplx.models.inkling.generation as ink_mod

    # Inkling: requested block-drafter with presence_penalty falls back to DSpark -> executed "mtp".
    def _fake_ink_dspark(_rt, _prompt_ids, **_kw):
        st = gen.GenerationStats(
            mode="mtp",
            generated_tokens=2,
            elapsed_s=0.1,
            tok_s=20.0,
            inkling_target_draw="device_ratio",
            inkling_draft_sampling={"drafter": "dspark"},
        )
        return gen.GenerationOutput(tokens=[1, 2], text="ok", stats=st)

    monkeypatch.setattr(ink_mod, "generate", _fake_ink_dspark)
    ink_rt = SimpleNamespace(
        backend_id="inkling2_loop",
        mtp_enabled=True,
        dflash2=object(),
        model_path="/models/inkling",
    )
    with caplog.at_level(logging.WARNING, logger=gen._FALLBACK_LOGGER.name):
        ink_out = gen.generate_mtpk(
            ink_rt,
            [1, 2, 3],
            max_tokens=2,
            sampler=SamplerConfig(temperature=1.0, presence_penalty=0.5),
            speculative_depth=3,
            speculation_mode="block-drafter",
        )
    assert ink_out.stats.requested_speculation_mode == "block-drafter"
    assert ink_out.stats.executed_speculation_mode == "mtp"
    assert ink_out.stats.decline_counters == {"block_draft_bypass_penalties": 1}
    assert ink_out.stats.top_decline_reason == "block_draft_bypass_penalties"
    assert ink_out.stats.v3_runtime_receipt["requested_speculation_mode"] == "block-drafter"
    assert ink_out.stats.v3_runtime_receipt["executed_speculation_mode"] == "mtp"
    assert any("block_draft_bypass_penalties=1" in r.getMessage() for r in caplog.records)

    # Inkling: when dflash2 actually ran, executed_speculation_mode is "block-drafter".
    def _fake_ink_dflash2(_rt, _prompt_ids, **_kw):
        st = gen.GenerationStats(
            mode="mtp",
            generated_tokens=2,
            elapsed_s=0.1,
            tok_s=20.0,
            inkling_target_draw="dflash2_tree_verify",
            inkling_draft_sampling={"drafter": "dflash2"},
        )
        return gen.GenerationOutput(tokens=[1, 2], text="ok", stats=st)

    monkeypatch.setattr(ink_mod, "generate", _fake_ink_dflash2)
    ink_bd_out = gen.generate_mtpk(
        ink_rt,
        [1, 2, 3],
        max_tokens=2,
        sampler=SamplerConfig(temperature=1.0),
        speculative_depth=3,
        speculation_mode="block-drafter",
    )
    assert ink_bd_out.stats.requested_speculation_mode == "block-drafter"
    assert ink_bd_out.stats.executed_speculation_mode == "block-drafter"
    assert ink_bd_out.stats.decline_counters == {}

    # Gemma 4 assistant (generate_mtpk) & AR (generate_ar) both stamp routes cleanly.
    def _fake_g4_assist(_rt, _prompt_ids, **_kw):
        st = gen.GenerationStats(mode="mtpk", generated_tokens=2, elapsed_s=0.1, tok_s=20.0)
        return gen.GenerationOutput(tokens=[3, 4], text="ok", stats=st)

    def _fake_g4_ar(_rt, _prompt_ids, **_kw):
        st = gen.GenerationStats(mode="ar", generated_tokens=2, elapsed_s=0.1, tok_s=20.0)
        return gen.GenerationOutput(tokens=[3, 4], text="ok", stats=st)

    monkeypatch.setattr(g4_mod, "generate_gemma4_assistant", _fake_g4_assist)
    monkeypatch.setattr(g4_mod, "generate_gemma4_ar", _fake_g4_ar)
    g4_rt = SimpleNamespace(
        backend_id="gemma4_assistant",
        mtp_enabled=True,
        config=SimpleNamespace(draft_block_size=4),
        model_path="/models/gemma4",
    )
    g4_mtp = gen.generate_mtpk(
        g4_rt,
        [1, 2, 3],
        max_tokens=2,
        sampler=SamplerConfig(temperature=1.0),
        speculative_depth=3,
        speculation_mode="block-drafter",
    )
    assert g4_mtp.stats.requested_speculation_mode == "block-drafter"
    assert g4_mtp.stats.executed_speculation_mode == "mtp"
    assert g4_mtp.stats.decline_counters == {"block_draft_bypass_backend": 1}
    assert g4_mtp.stats.v3_runtime_receipt["executed_speculation_mode"] == "mtp"

    g4_ar = gen.generate_ar(
        g4_rt,
        [1, 2, 3],
        max_tokens=2,
        sampler=SamplerConfig(temperature=1.0),
        speculation_mode="auto",
    )
    assert g4_ar.stats.requested_speculation_mode == "auto"
    assert g4_ar.stats.executed_speculation_mode == "ar"
    assert g4_ar.stats.v3_runtime_receipt["requested_speculation_mode"] == "auto"
    assert g4_ar.stats.v3_runtime_receipt["executed_speculation_mode"] == "ar"


def test_r3_p1_cancelled_block_prefill_reports_completed_chunks_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import mtplx.block_draft as bd_pkg
    from mtplx.block_draft import serve_loop

    # 1) Direct generate_block_draft: cancel after 1x 4,096-tok chunk on a 4,500-tok prompt.
    class _FakeAdapter:
        def __init__(self, *_a, **_kw) -> None:
            self.rope_delta = None
            self.prefill_chunks_total = 0
            self.prefill_chunks_tap_skipped = 0
            self.prefill_chunks_logits_dropped = 0
            self.prefill_tap_rows_captured = 0
            self.prefill_tap_rows_skipped = 0
            self.prefill_tokens_completed = 0

        def prefill(self, prompt_ids, *, abort_check=None, **_kw):
            self.prefill_chunks_total = 1
            self.prefill_chunks_logits_dropped = 1
            self.prefill_chunks_tap_skipped = 1
            self.prefill_tap_rows_skipped = 4096
            self.prefill_tokens_completed = 4096
            if abort_check is not None and abort_check():
                raise serve_loop._BlockDraftAborted()
            raise AssertionError("expected abort_check to trigger cancellation")

    real_adapter_cls = serve_loop.BlockDraftTargetAdapter
    monkeypatch.setattr(serve_loop, "BlockDraftTargetAdapter", _FakeAdapter)
    fake_drafter = SimpleNamespace(
        spec=SimpleNamespace(
            tap_layers=(1,),
            block_size=8,
            drafts_per_block=7,
            context_window=2048,
            head=SimpleNamespace(value="pairwise"),
            vocab_size=32,
            layers=(),
        ),
        quantization_info={"bits": 4},
        _compiled_enabled=False,
    )
    fake_rt = SimpleNamespace(
        model=SimpleNamespace(),
        tokenizer=SimpleNamespace(decode=lambda toks: "", eos_token_id=None, pad_token_id=None),
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        mtp_enabled=True,
        model_path=str(tmp_path),
        diagnostic_counters={},
    )
    bd_res = serve_loop.generate_block_draft(
        fake_rt,
        list(range(4500)),
        drafter_rt=fake_drafter,
        sampler=SamplerConfig(temperature=0.0),
        max_tokens=16,
        abort_check=lambda: True,
    )
    assert bd_res.finish_reason == "cancelled"
    assert bd_res.generated_tokens == 0
    assert bd_res.extra["prefill_cancelled"] is True
    assert bd_res.extra["prefill_total_steps"] == 1
    assert bd_res.extra["prefill_tokens_completed"] == 4096
    assert bd_res.extra["prefill_capture_skip"]["chunks_total"] == 1

    # 2) Exercise real BlockDraftTargetAdapter.prefill chunk accounting on mid-prompt abort.
    adapter = real_adapter_cls.__new__(real_adapter_cls)
    adapter.rt = fake_rt
    adapter.text_model = SimpleNamespace()
    adapter.inner = SimpleNamespace(embed_tokens=lambda x: x)
    adapter.tap_layers = ()
    adapter.tap_capture_mode = "next_attn_hc"
    adapter.vision_splice = None
    adapter.smode_session = None
    adapter._has_ssd_ple = False
    adapter._vision_scope_factory = serve_loop.contextlib.nullcontext
    monkeypatch.setattr(serve_loop, "_make_prefill_cache", lambda *_a, **_kw: [])
    monkeypatch.setattr(serve_loop, "_resolve_prefill_chunk_size", lambda _total: 4096)
    monkeypatch.setattr(
        serve_loop,
        "_forward_prefill_chunk",
        lambda *_a, **_kw: mx.zeros((1, 1, 8), dtype=mx.float32),
    )
    checks = iter([False, True])
    with pytest.raises(serve_loop._BlockDraftAborted):
        adapter.prefill(
            list(range(4500)),
            tail=0,
            reserve_tokens=16,
            abort_check=lambda: next(checks),
        )
    assert adapter.prefill_chunks_total == 1
    assert adapter.prefill_tokens_completed == 4096

    # 3) _maybe_generate_block_draft propagates completed chunks and does NOT mark 4,500 complete.
    bd_dir = tmp_path / "bd-cancel"
    bd_dir.mkdir()
    monkeypatch.setattr(bd_pkg, "resolve_block_drafter_path", lambda _mp: bd_dir)
    monkeypatch.setattr(bd_pkg, "load_or_cached_block_drafter", lambda _rt, _p: fake_drafter)
    monkeypatch.setattr(bd_pkg, "generate_block_draft", lambda *_a, **_kw: bd_res)
    events: list[dict[str, Any]] = []
    out = gen._maybe_generate_block_draft(
        fake_rt,
        list(range(4500)),
        mode="mtp",
        max_tokens=16,
        sampler=SamplerConfig(temperature=0.0),
        seed=0,
        stop_token_ids=set(),
        token_callback=None,
        prefill_callback=events.append,
        vision_splice=None,
        smode_session=object(),
        constraint=None,
        first_token_logprobs_top_k=None,
        speculation_mode="block-drafter",
    )
    assert out is not None
    assert out.finish_reason == "cancelled"
    assert out.stats.prefill_chunks == 1
    assert out.stats.prefill_total_steps == 1
    assert out.stats.prefill_native_pct == 0.0
    assert out.stats.new_prefill_tokens == 4096
    assert out.stats.v3_runtime_receipt["prefill_total_steps"] == 1
    assert [event["phase"] for event in events] == ["started", "cancelled"]
    started, cancelled = events
    assert started["prompt_tokens"] == started["tokens_total"] == 4500
    assert started["tokens_done"] == started["cached_tokens"] == 0
    assert started["new_prefill_tokens"] == 4500
    assert started["elapsed_s"] == 0.0
    assert started["started_s"] == cancelled["started_s"]
    assert cancelled["tokens_done"] == 4096
    assert cancelled["tokens_total"] == 4500
    assert cancelled["new_prefill_tokens"] == 4096
