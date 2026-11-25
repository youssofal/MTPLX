"""Law 1 Vision prefix cache hardening regression tests.

Covers the vision checkpoint / restore gaps across Inkling (WindowCache +
one_copy_store), Qwen3.8 (hybrid GDN + copying store), and Flash-Next
(committed MTP + one_copy_store):
1. Pre-image anchors are protected under tight checkpoint budgets in both
   ``SessionBank.put()`` and ``_inherited_gdn_boundaries()``, while interior
   image boundaries are dropped.
2. RAM and SSD near-prefix / block-prefix matching snaps forward past a
   fully-matched image when block rounding lands inside the image span, and
   never restores inside an image when divergence occurs mid-image or when
   a persisted row carries a stray interior image boundary.
3. End-to-end RAM + SSD multimodal round-trip prefix cache hit and exact
   logits parity on subsequent text and second-image turns.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_lm.models.cache import ArraysCache, KVCache
from test_checkpoint_pre_image import CHUNK, PAD, VOCAB, HybridToy

from mtplx.cache_bank.cold_tier import SessionBankColdTier
from mtplx.cache_state import (
    CacheSnapshot,
    snapshot_cache,
    snapshot_untrimmable_cache,
)
from mtplx.generation import (
    _inherited_gdn_boundaries,
    _resolve_runtime_base_hidden_variant,
    restore_or_prefill_prompt_state,
)
from mtplx.models.inkling.cache import WindowCache
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.session_bank import SessionBank, _near_prefix_candidate_len
from mtplx.vision.splice import (
    _BANK_KEY_FLAG,
    VisionSplice,
    image_key_runs,
    vision_bank_key_ids,
)

SESSION = "vision-hardening"
IMAGE_A = 0x5C4EE45A0F7B1D23
IMAGE_B = 0x2B7E151628AED2A6
PADS = 6


def _runtime(model_name: str = "models/vision-hardening", *, mtp_enabled: bool = True) -> MTPLXRuntime:
    return MTPLXRuntime(
        model=HybridToy(),
        tokenizer=SimpleNamespace(),
        model_path=Path(model_name),
        mtp_enabled=mtp_enabled,
        contract=MTPContract(),
    )


def _splice(*images: tuple[int, int]) -> VisionSplice:
    rows = [
        [float((digest % 9973 + 31 * row + column) % 5) for column in range(VOCAB)]
        for digest, pads in images
        for row in range(pads)
    ]
    return VisionSplice(
        image_pad_token_id=PAD,
        embeddings=mx.array(rows, dtype=mx.float32),
        image_digests=tuple(digest for digest, _pads in images),
        pad_counts=tuple(pads for _digest, pads in images),
    )


def _wait_for_writes(tier: SessionBankColdTier, target: int, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while tier.stats()["writes_completed"] < target:
        assert time.monotonic() < deadline, f"cold tier writer did not reach {target} writes"
        time.sleep(0.02)


def _ssd_entry(
    tokens: list[int],
    *,
    boundaries: tuple[int, ...] = (),
    has_recurrent: bool = True,
    session_id: str = SESSION,
):
    """Minimal entry shape accepted by SessionBankColdTier.put_entry."""
    kv_k = mx.arange(len(tokens) * 4, dtype=mx.float16).reshape(1, 1, len(tokens), 4)
    kv_v = kv_k + 1.0
    if has_recurrent:
        states = [(kv_k, kv_v), mx.full((1, 4), float(len(tokens)), dtype=mx.float16)]
        meta_states = [{"offset": len(tokens)}, None]
        gdn_boundaries = tuple(
            (
                int(pos),
                CacheSnapshot(
                    states=(None, mx.full((1, 4), float(pos), dtype=mx.float16)),
                    meta_states=(None, None),
                ),
                None,
            )
            for pos in boundaries
        )
    else:
        states = [(kv_k, kv_v)]
        meta_states = [{"offset": len(tokens)}]
        gdn_boundaries = ()

    class Entry:
        token_ids = tuple(tokens)
        cache_snapshot = CacheSnapshot(states=states, meta_states=meta_states)
        logits = mx.zeros((1, 8), dtype=mx.float16)
        hidden = mx.zeros((1, 8), dtype=mx.float16)
        mtp_history_snapshot = None
        has_recurrent = False
        token_hash = f"vh-{len(tokens):05d}" * 2
        prefix_len = len(tokens)
        model_path = "model"
        mtp_enabled = False
        hidden_variant = None
        template_hash = None
        mtp_history_policy = None
        draft_head_identity = None
        policy_fingerprint = None

    entry = Entry()
    entry.has_recurrent = bool(has_recurrent)
    entry.gdn_boundaries = gdn_boundaries
    entry.session_id = session_id
    return entry


def test_put_and_inherited_boundaries_protect_pre_image_anchor_under_tight_budget():
    """Tight checkpoint_budget_bytes keeps the pre-image anchor and drops any
    interior image checkpoint in both SessionBank.put() and _inherited_gdn_boundaries()."""
    text_before = [10 + (i % 7) for i in range(44)]
    image = [_BANK_KEY_FLAG | (0xAA00 + i) for i in range(12)]  # [44, 56)
    text_after = [20 + (i % 7) for i in range(64)]
    keyed_tokens = text_before + image + text_after
    assert image_key_runs(keyed_tokens) == [(44, 56)]

    # Build a tiny Inkling-style recurrent + global cache so snapshot_untrimmable_cache
    # captures a real non-trivial recurrent checkpoint.
    window = WindowCache(max_size=8)
    window.update_and_fetch(
        mx.ones((1, 1, 8, 4), dtype=mx.float16),
        mx.ones((1, 1, 8, 4), dtype=mx.float16),
    )
    kv = KVCache()
    kv.update_and_fetch(
        mx.ones((1, 1, len(keyed_tokens), 4), dtype=mx.float16),
        mx.ones((1, 1, len(keyed_tokens), 4), dtype=mx.float16),
    )
    tails = ArraysCache(1)
    tails[0] = mx.ones((1, 3, 4), dtype=mx.float16)
    cache = [window, tails, kv]
    mx.eval(window.keys, window.values, kv.keys, kv.values, tails[0])

    # Create checkpoints including:
    # - early chunks (8, 16, 24, 32)
    # - pre-image checkpoint (40)
    # - stray interior image checkpoint (48, inside [44, 56))
    # - post-image checkpoints (64, 72, 80, 96, 112)
    from mtplx.checkpoint_anchors import record_nbytes

    positions = [8, 16, 24, 32, 40, 48, 64, 72, 80, 96, 112]
    boundaries = [(pos, snapshot_untrimmable_cache(cache), None) for pos in positions]
    one_cp_bytes = int(record_nbytes(boundaries[0]))
    assert one_cp_bytes > 0

    # Budget fits ONLY 3 checkpoints out of 11.
    tight_budget = one_cp_bytes * 3
    rt = SimpleNamespace(
        model_path="tiny-vision-budget",
        mtp_enabled=False,
        make_cache=lambda: [WindowCache(max_size=8), ArraysCache(1), KVCache()],
        make_mtp_cache=lambda: [],
    )
    bank = SessionBank(
        max_bytes=1 << 30,
        per_session_max_bytes=1 << 30,
        checkpoint_budget_bytes=tight_budget,
    )
    entry = bank.put(
        runtime=rt,
        token_ids=keyed_tokens,
        cache=cache,
        logits=mx.zeros((1, 8)),
        hidden=mx.zeros((1, 1, 4)),
        session_id="budget-session",
        gdn_boundaries=boundaries,
        snapshot_epoch=len(keyed_tokens),
    )
    kept_put = [int(rec[0]) for rec in entry.gdn_boundaries]
    assert len(kept_put) <= 3
    assert 48 not in kept_put, f"interior image boundary leaked into put(): {kept_put}"
    assert 40 in kept_put, f"pre-image anchor dropped under tight budget in put(): {kept_put}"

    # Now verify _inherited_gdn_boundaries with a full entry carrying all 11 records
    # also protects pre-image anchor 40 and drops interior boundary 48 under tight budget.
    fake_entry = SimpleNamespace(
        token_ids=tuple(keyed_tokens),
        gdn_boundaries=tuple(boundaries),
    )
    inherited = _inherited_gdn_boundaries(
        fake_entry,
        restore_point=112,
        budget_bytes=tight_budget,
    )
    kept_inherited = [int(rec[0]) for rec in inherited]
    assert len(kept_inherited) <= 3
    assert 48 not in kept_inherited, f"interior image boundary leaked into inherited: {kept_inherited}"
    assert 40 in kept_inherited, f"pre-image anchor dropped in inherited: {kept_inherited}"


@pytest.mark.parametrize("has_recurrent", [True, False], ids=["recurrent", "kv_only"])
def test_ram_near_prefix_block_rounding_inside_fully_matched_image_snaps_past_image(
    has_recurrent: bool,
):
    """When block_aligned_prefix_len(matched, block_size) falls inside a
    fully-matched image span, RAM near-prefix candidate selection snaps forward
    to the clean post-image edge rather than discarding the image."""
    before = [10 + (i % 5) for i in range(14)]
    image = [_BANK_KEY_FLAG | (0xBB00 + i) for i in range(12)]  # [14, 26)
    after = [30 + (i % 5) for i in range(4)]  # [26, 30)
    tail_a = [40 + i for i in range(20)]
    tail_b = [70 + i for i in range(20)]

    stored = tuple(before + image + after + tail_a)
    query = tuple(before + image + after + tail_b)
    # Raw match = 30; block_size = 8 -> block_aligned_prefix_len(30, 8) = 24,
    # which sits strictly inside image [14, 26)!
    entry = SimpleNamespace(
        token_ids=stored,
        has_recurrent=has_recurrent,
        gdn_boundaries=(),
        gdn_boundary_loader=None,
        prefill_end_lengths=(),
    )
    candidate = _near_prefix_candidate_len(
        entry,
        query,
        gap_limit=2,
        min_match=8,
        block=8,
        block_min_match=8,
        allow_block_prefix=True,
    )
    assert candidate is not None
    if has_recurrent:
        # Recurrent entry without boundaries uses safe_block snapped to span_end=26.
        assert candidate == 26
    else:
        # Non-recurrent entry is exact-capable (matched=30, clean past image).
        assert candidate == 30

    # Divergence strictly inside the image (at token 18) must NEVER snap past 14.
    bad_image = [*image[:4], *[_BANK_KEY_FLAG | (0xCC00 + i) for i in range(8)]]
    query_mid_diverge = tuple(before + bad_image + after + tail_b)
    candidate_mid = _near_prefix_candidate_len(
        entry,
        query_mid_diverge,
        gap_limit=2,
        min_match=8,
        block=8,
        block_min_match=8,
        allow_block_prefix=True,
    )
    assert candidate_mid is not None
    assert candidate_mid <= 14


def test_ssd_lookup_snaps_past_fully_matched_image_and_guards_interior_boundaries(tmp_path):
    """SSD lookup_prefix_boundary + _decode_restore_row:
    - Case A: block_aligned_prefix_len lands inside a fully-matched image ->
      snaps forward past the image and restores at a post-image checkpoint.
    - Case B: image lies between block edge and match; a valid post-image
      checkpoint restores past the image, while a stray interior checkpoint
      is skipped cleanly.
    - Case C: divergence mid-image never restores past the image start.
    - Case D: non-recurrent KV-only row restores cleanly past the full image
      and clamps safely outside an image on mid-image divergence.
    """
    # --- Case A: block rounding inside image [400, 1100), block_size=256 ---
    # matched = 1210 -> block_aligned_prefix_len(1210, 256) == 1024 (inside [400, 1100)!)
    before_a = [10 + (7 * i) % 90 for i in range(400)]
    image_a = [_BANK_KEY_FLAG | (0x10000 + i) for i in range(700)]  # [400, 1100)
    after_a = [10 + (3 * i) % 90 for i in range(110)]  # [1100, 1210)
    stored_a = before_a + image_a + after_a + [55] * 200
    query_a = before_a + image_a + after_a + [66] * 200

    tier_a = SessionBankColdTier(base_dir=tmp_path / "case_a", mode="on", min_prefix_tokens=1)
    try:
        # Include checkpoints at 256 (pre-image), 768 (stray interior), 1100 (post-image).
        assert tier_a.put_entry(
            _ssd_entry(stored_a, boundaries=(256, 768, 1100, 1250), has_recurrent=True),
            capabilities=["ar_insert"],
        )
        _wait_for_writes(tier_a, 1)
        hit = tier_a.lookup_prefix_boundary(
            tuple(query_a),
            model_path="model",
            mtp_enabled=False,
            max_token_gap=8,
            min_matched_tokens=64,
            block_size=256,
            block_min_matched_tokens=512,
        )
        assert hit is not None
        assert hit.restore_kind == "block_prefix"
        # Restored past the entire image [400, 1100), not rolled back to 256!
        assert hit.record.cache_snapshot_prefix_len == 1100
        assert hit.matched_tokens >= 1100
    finally:
        tier_a.close()

    # --- Case B: block edge 8192 before image [8200, 8300), valid post-image boundary 8340 ---
    text_b = [10 + (7 * i) % 100 for i in range(8200)]
    image_b = [_BANK_KEY_FLAG | (0x20000 + i) for i in range(100)]  # [8200, 8300)
    stored_b = text_b + image_b + [10 + (3 * i) % 100 for i in range(200)]
    query_b = stored_b[:8350] + [7, 7, 7] + [11] * 60

    tier_b = SessionBankColdTier(base_dir=tmp_path / "case_b", mode="on", min_prefix_tokens=1)
    try:
        # Stray interior checkpoint 8250 AND valid post-image checkpoint 8340.
        assert tier_b.put_entry(
            _ssd_entry(stored_b, boundaries=(4096, 8192, 8250, 8340, len(stored_b) - 32), has_recurrent=True),
            capabilities=["ar_insert"],
        )
        _wait_for_writes(tier_b, 1)
        hit = tier_b.lookup_prefix_boundary(
            tuple(query_b),
            model_path="model",
            mtp_enabled=False,
            max_token_gap=8,
            min_matched_tokens=64,
            block_size=256,
            block_min_matched_tokens=512,
        )
        assert hit is not None
        assert hit.restore_kind == "block_prefix"
        assert hit.record.cache_snapshot_prefix_len == 8340
        assert hit.matched_tokens == 8350
        assert tier_b.stats()["prefix_restores_at_exact_point"] == 1

        # --- Case C: divergence INSIDE image [8200, 8300) at 8240 ---
        altered_image_b = image_b[:40] + [_BANK_KEY_FLAG | (0x30000 + i) for i in range(60)]
        query_c = text_b + altered_image_b + [11] * 100
        hit_c = tier_b.lookup_prefix_boundary(
            tuple(query_c),
            model_path="model",
            mtp_enabled=False,
            max_token_gap=8,
            min_matched_tokens=64,
            block_size=256,
            block_min_matched_tokens=512,
        )
        assert hit_c is not None
        assert hit_c.record.cache_snapshot_prefix_len == 8192
        assert hit_c.matched_tokens == 8192
    finally:
        tier_b.close()

    # --- Case D: non-recurrent KV-only row on SSD ---
    tier_d = SessionBankColdTier(base_dir=tmp_path / "case_d", mode="on", min_prefix_tokens=1)
    try:
        assert tier_d.put_entry(
            _ssd_entry(stored_a, boundaries=(), has_recurrent=False),
            capabilities=["ar_insert"],
        )
        _wait_for_writes(tier_d, 1)
        hit_d = tier_d.lookup_prefix_boundary(
            tuple(query_a),
            model_path="model",
            mtp_enabled=False,
            max_token_gap=8,
            min_matched_tokens=64,
            block_size=256,
            block_min_matched_tokens=512,
        )
        assert hit_d is not None
        assert hit_d.record.cache_snapshot_prefix_len >= 1100
        assert hit_d.record.cache_snapshot_prefix_len <= 1210

        # Mid-image divergence on KV-only row never restores inside [400, 1100).
        altered_a = image_a[:200] + [_BANK_KEY_FLAG | (0x40000 + i) for i in range(500)]
        query_d_bad = before_a + altered_a + after_a + [66] * 200
        hit_d_bad = tier_d.lookup_prefix_boundary(
            tuple(query_d_bad),
            model_path="model",
            mtp_enabled=False,
            max_token_gap=8,
            min_matched_tokens=64,
            block_size=256,
            block_min_matched_tokens=512,
        )
        # Pre-image prefix is only 400 < block_min_matched_tokens(512), so either
        # None or strictly <= 400 — never inside [400, 1100).
        assert hit_d_bad is None or hit_d_bad.record.cache_snapshot_prefix_len <= 400
    finally:
        tier_d.close()


@pytest.mark.parametrize(
    ("policy", "one_copy_env"),
    [
        ("cycle", "0"),       # Qwen3.8 hybrid copying store
        ("committed", "1"),   # Flash-Next committed MTP + one-copy
        ("cycle", "1"),       # Inkling-style one-copy
    ],
    ids=["qwen38_hybrid", "flash_next_committed", "inkling_one_copy"],
)
def test_multimodal_ram_and_ssd_roundtrip_hit_and_logits_parity(
    tmp_path, monkeypatch, policy: str, one_copy_env: str
):
    """End-to-end multimodal prefix cache hit & exact logits parity across both
    RAM and SSD tiers on subsequent text and second-image turns."""
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", str(CHUNK))
    monkeypatch.setenv("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "1")
    monkeypatch.setenv("MTPLX_SESSION_PREFIX_BLOCK_SIZE", "8")
    monkeypatch.setenv("MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS", "8")
    monkeypatch.setenv("MTPLX_GDN_BOUNDARY_MAX", "16")
    monkeypatch.setenv("MTPLX_ONE_COPY", one_copy_env)
    for name in (
        "MTPLX_GDN_BOUNDARY_CAPTURE",
        "MTPLX_MTP_HISTORY_POLICY",
        "MTPLX_SESSION_NEAR_PREFIX_RESTORE",
    ):
        monkeypatch.delenv(name, raising=False)

    before = [(7 * i + 3) % 14 for i in range(43)]  # image A sits at [43, 49)
    after = [(5 * i + 1) % 14 for i in range(24)]
    reply = [(3 * i + 8) % 14 for i in range(20)]
    # Client re-renders assistant reply slightly differently 8 tokens after prompt end.
    resent = [*reply[:8], (reply[8] + 1) % 14, *reply[9:]]
    new_turn = [(11 * i + 2) % 14 for i in range(18)]

    first_prompt = [*before, *([PAD] * PADS), *after]
    images_t1 = [(IMAGE_A, PADS)]

    tier = SessionBankColdTier(
        base_dir=tmp_path / f"ssd_{policy}_{one_copy_env}",
        mode="on",
        min_prefix_tokens=1,
    )
    bank = SessionBank(
        max_bytes=1 << 30,
        per_session_max_bytes=1 << 30,
        cold_tier=tier,
    )
    try:
        rt = _runtime()
        # Turn 1: prefill with screenshot A, anchor prompt end, then commit prompt+reply
        # so it lands in RAM and writes to SSD.
        prompt_state = restore_or_prefill_prompt_state(
            rt,
            list(first_prompt),
            mtp_history_policy=policy,
            session_bank=SessionBank(),
            session_id=SESSION,
            vision_splice=_splice(*images_t1),
            store_prefix_snapshot=False,
        )
        anchor = (
            len(first_prompt),
            snapshot_untrimmable_cache(prompt_state.trunk_cache),
            prompt_state.hidden,
        )
        bank.put(
            runtime=rt,
            token_ids=vision_bank_key_ids(list(first_prompt), _splice(*images_t1)),
            cache=prompt_state.trunk_cache,
            logits=prompt_state.logits,
            hidden=prompt_state.hidden,
            hidden_variant=_resolve_runtime_base_hidden_variant(rt, None),
            session_id=SESSION,
            mtp_history_policy=prompt_state.mtp_history_policy,
            snapshot_epoch=len(first_prompt),
            mtp_snapshot_epoch=(
                len(first_prompt) if prompt_state.committed_mtp_cache is not None else None
            ),
            mtp_history_snapshot=(
                snapshot_cache(prompt_state.committed_mtp_cache)
                if prompt_state.committed_mtp_cache is not None
                else None
            ),
            gdn_boundaries=[*prompt_state.gdn_boundaries, anchor],
        )
        full_t1 = [*first_prompt, *reply]
        full_state = restore_or_prefill_prompt_state(
            rt,
            list(full_t1),
            mtp_history_policy=policy,
            session_bank=None,
            session_id=None,
            vision_splice=_splice(*images_t1),
            store_prefix_snapshot=False,
        )
        bank.put(
            runtime=rt,
            token_ids=vision_bank_key_ids(list(full_t1), _splice(*images_t1)),
            cache=full_state.trunk_cache,
            logits=full_state.logits,
            hidden=full_state.hidden,
            hidden_variant=_resolve_runtime_base_hidden_variant(rt, None),
            session_id=SESSION,
            mtp_history_policy=full_state.mtp_history_policy,
            snapshot_epoch=len(full_t1),
            mtp_snapshot_epoch=(
                len(full_t1) if full_state.committed_mtp_cache is not None else None
            ),
            mtp_history_snapshot=(
                snapshot_cache(full_state.committed_mtp_cache)
                if full_state.committed_mtp_cache is not None
                else None
            ),
        )
        assert bank.flush_persistence(timeout_s=5.0)
        assert tier.stats()["writes_completed"] >= 1

        # Evict RAM completely so Turn 2 MUST restore from SSD!
        bank.clear()
        assert len(bank._entries) == 0

        # Turn 2: subsequent text turn after screenshot A (with re-rendered reply).
        turn2_prompt = [*first_prompt, *resent, *new_turn]
        warm_t2 = restore_or_prefill_prompt_state(
            rt,
            list(turn2_prompt),
            mtp_history_policy=policy,
            session_bank=bank,
            session_id=SESSION,
            vision_splice=_splice(*images_t1),
            store_prefix_snapshot=False,
        )
        cold_t2 = restore_or_prefill_prompt_state(
            rt,
            list(turn2_prompt),
            mtp_history_policy=policy,
            session_bank=None,
            session_id=None,
            vision_splice=_splice(*images_t1),
            store_prefix_snapshot=False,
        )
        # Must restore PAST screenshot A (which ends at index 49), from SSD!
        assert warm_t2.cached_tokens > len(before) + PADS, (
            warm_t2.restore_mode,
            warm_t2.cache_miss_reason,
            warm_t2.cached_tokens,
        )
        assert warm_t2.logits.tolist() == cold_t2.logits.tolist()

        # Commit Turn 2 into RAM and follow with Turn 3 carrying a SECOND screenshot B.
        bank.put(
            runtime=rt,
            token_ids=vision_bank_key_ids(list(turn2_prompt), _splice(*images_t1)),
            cache=warm_t2.trunk_cache,
            logits=warm_t2.logits,
            hidden=warm_t2.hidden,
            hidden_variant=_resolve_runtime_base_hidden_variant(rt, None),
            session_id=SESSION,
            mtp_history_policy=warm_t2.mtp_history_policy,
            snapshot_epoch=len(turn2_prompt),
            mtp_snapshot_epoch=(
                len(turn2_prompt) if warm_t2.committed_mtp_cache is not None else None
            ),
            mtp_history_snapshot=(
                snapshot_cache(warm_t2.committed_mtp_cache)
                if warm_t2.committed_mtp_cache is not None
                else None
            ),
            gdn_boundaries=[
                *warm_t2.gdn_boundaries,
                (
                    len(turn2_prompt),
                    snapshot_untrimmable_cache(warm_t2.trunk_cache),
                    warm_t2.hidden,
                ),
            ],
        )

        turn3_prompt = [*turn2_prompt, *new_turn[:6], *([PAD] * PADS), *new_turn[6:]]
        images_t3 = [(IMAGE_A, PADS), (IMAGE_B, PADS)]
        warm_t3 = restore_or_prefill_prompt_state(
            rt,
            list(turn3_prompt),
            mtp_history_policy=policy,
            session_bank=bank,
            session_id=SESSION,
            vision_splice=_splice(*images_t3),
            store_prefix_snapshot=False,
        )
        cold_t3 = restore_or_prefill_prompt_state(
            rt,
            list(turn3_prompt),
            mtp_history_policy=policy,
            session_bank=None,
            session_id=None,
            vision_splice=_splice(*images_t3),
            store_prefix_snapshot=False,
        )
        assert warm_t3.cached_tokens == len(turn2_prompt)
        assert warm_t3.logits.tolist() == cold_t3.logits.tolist()
    finally:
        tier.close()
