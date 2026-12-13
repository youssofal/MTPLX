"""CPU proofs for Inkling DFlash2 prompt-ring preservation across retired/superseded donors."""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.checkpoint_anchors import record_nbytes
from mtplx.models.inkling import batch_generation as batch, generation
from mtplx.models.inkling.dflash2 import DFlash2Bridge
from mtplx.models.inkling.dflash2.history import (
    DraftPromptBank,
    finish_prefill,
    prompt_bank,
)
from mtplx.models.inkling.dflash2.model import ContextKv
from mtplx.models.inkling.runtime import InklingRuntime
from mtplx.sampling import SamplerConfig
from mtplx.session_bank import SavedDraftRows, token_prefix_hash
from mtplx.server.openai import _generation_final_bank_values
from mtplx.vision.splice import VisionSplice, vision_bank_key_ids


@pytest.fixture(autouse=True)
def _pin_cpu_scoped():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with mx.stream(mx.cpu):
            yield
    finally:
        mx.set_default_device(prev)


def _one_copy_helpers():
    from tests.test_inkling_one_copy_store import RUNTIME, _bank, _conversation

    return RUNTIME, _bank, _conversation


def _tiny_rt(tmp_path, *, window=80, one_copy=True):
    from tests.test_inkling_dflash2_integration_cpu import (
        _TinyInklingRuntime,
        _make_tiny_dflash2_drafter,
        _make_tiny_inkling_model,
    )
    from tests.test_inkling_mtp_batch import _tiny_drafter

    model, cfg = _make_tiny_inkling_model()
    draft, _, _ = _make_tiny_dflash2_drafter(cfg["text_config"], sliding_window=window)
    rt = _TinyInklingRuntime(
        model,
        dflash2=DFlash2Bridge(draft, max_tree_width=4),
        drafter=_tiny_drafter(tmp_path, model),
    )
    rt.backend_id = "inkling2_loop"
    rt.one_copy_store = one_copy
    rt.session_restore_uses_bank_boundary = True
    rt.note_session_restore_decline = InklingRuntime.note_session_restore_decline
    rt.verify_batch = InklingRuntime.verify_batch.__get__(rt)
    rt.commit_batch = InklingRuntime.commit_batch.__get__(rt)
    return rt


def _commit_final(rt, bank, sid, prompt_ids, final_state, tokens, *, splice=None, policy_fp=None):
    key_prompt = vision_bank_key_ids(prompt_ids, splice) if splice is not None else list(prompt_ids)
    assert key_prompt is not None
    answer = list(key_prompt) + list(tokens)
    values = _generation_final_bank_values(
        SimpleNamespace(runtime=rt),
        final_state,
        prompt_ids=key_prompt,
        final_token_ids=answer,
    )
    return bank.put(
        runtime=rt,
        keep_live_ref=True,
        session_id=sid,
        hidden_variant="post_norm",
        mtp_history_policy="cycle",
        policy_fingerprint=policy_fp,
        snapshot_epoch=len(answer),
        **values,
    )


def _solo_gen(rt, prompt_ids, bank, *, session, max_tokens, sampler, seed,
              commit_prompt=True, splice=None, on_tok=None, policy_fp=None,
              store_prefix_snapshot=None):
    return generation.generate(
        rt,
        list(prompt_ids),
        max_tokens=max_tokens,
        sampler=sampler,
        depth=None,
        seed=seed,
        stop_token_ids=frozenset(),
        token_callback=on_tok,
        prefill_callback=None,
        session_bank=bank,
        session_id=session,
        session_restore_mode="reference",
        session_template_hash=None,
        session_draft_head_identity=None,
        session_policy_fingerprint=policy_fp,
        capture_final_state=True,
        commit_prompt_state_to_bank=commit_prompt,
        vision_splice=splice,
        constraint=None,
        abort_check=None,
        first_token_logprobs_top_k=None,
        store_prefix_snapshot=store_prefix_snapshot,
    )


def _append_seq(ctx, rows):
    vals = mx.arange(ctx.logical_len, ctx.logical_len + rows, dtype=mx.float32).reshape(1, 1, rows, 1)
    ctx.append([(vals, -vals)], record_undo=False)


@pytest.mark.parametrize("prompt_len", [561, 563])
def test_wave1_to_wave2_four_stagger_winning_donor_preserves_dflash2_b4(tmp_path, prompt_len):
    """Exact 561 and 563 reproduction: shared prompt, 4 divergent long replies, winning
    longest donor committed after prompt lease retirement, then 4 staggered repeats all
    restore DFlash2 and promote into one shared B4 batch with zero solo stall."""
    _, _bank, _ = _one_copy_helpers()
    rt, bank = _tiny_rt(tmp_path, window=80), _bank()
    state = SimpleNamespace(runtime=rt, args=SimpleNamespace(scheduler_mode="serial"))
    service = batch.InklingMTPBatchService(state, batch_wait_s=0, auto_schedule=False)
    prompt_ids = [i % 89 for i in range(prompt_len)]
    sampler = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)

    def make_req(sid, max_toks, seed, *, on_tok=None, solo_enabled=False):
        req = batch.InklingBatchRequest(
            sid,
            tuple(prompt_ids),
            max_toks,
            sampler,
            seed=seed,
            stop_token_ids=frozenset(),
            session_id=sid,
            session_bank=bank,
            session_restore_mode="reference",
            commit_prompt_state_to_bank=True,
            token_callback=on_tok,
        )
        if solo_enabled:
            def solo():
                res = _solo_gen(
                    rt, prompt_ids, bank, session=sid, max_tokens=max_toks,
                    sampler=sampler, seed=seed, commit_prompt=True, on_tok=on_tok,
                )
                return {"tokens": res.tokens, "stats": res.stats.to_dict(), "_final_state": res.final_state}
            req.solo_runner = solo
        return req

    w1_peers = []
    w1_specs = [("text-1", 100, 11), ("text-2", 85, 22), ("text-0", 85, 22), ("text-3", 120, 33)]

    def submit_w1(_):
        if not w1_peers:
            for sid, mt, sd in w1_specs[1:]:
                w1_peers.append((sid, service.submit(make_req(sid, mt, sd))))

    f1 = service.submit(make_req(*w1_specs[0], on_tok=submit_w1, solo_enabled=True))
    assert service.pump_once()
    w1 = {"text-1": f1.result(), **{sid: f.result() for sid, f in w1_peers}}
    assert w1["text-1"]["tokens"][:20] != w1["text-3"]["tokens"][:20]
    assert w1["text-2"]["tokens"] == w1["text-0"]["tokens"]

    committed = {}
    for sid in ("text-2", "text-0", "text-1", "text-3"):
        committed[sid] = _commit_final(
            rt, bank, sid, prompt_ids, w1[sid]["_final_state"], w1[sid]["tokens"],
        )

    assert bank.longest_prefix(prompt_ids) is None
    e0, e1, e3 = committed["text-0"], committed["text-1"], committed["text-3"]
    assert e3.prefix_len > e1.prefix_len > e0.prefix_len
    for entry in (e0, e1, e3):
        assert prompt_len in entry.boundary_aux_state
        assert entry.prefix_len in entry.boundary_aux_state
    k0 = e0.boundary_aux_state[prompt_len]["block_draft_ring"]["keys"][0]
    k1 = e1.boundary_aux_state[prompt_len]["block_draft_ring"]["keys"][0]
    k3 = e3.boundary_aux_state[prompt_len]["block_draft_ring"]["keys"][0]
    assert k0 is not k3 and np.shares_memory(k0, k3)
    assert k1 is not k3 and np.shares_memory(k1, k3)

    cands = bank.near_prefix_candidates(
        tuple(prompt_ids),
        model_path=str(rt.model_path),
        mtp_enabled=bool(rt.mtp_enabled),
        hidden_variant="post_norm",
        mtp_history_policy="cycle",
        allow_block_prefix=True,
    )
    assert [e.session_id for e, _ in cands[:3]] == ["text-3", "text-1", "text-0"]

    w2_peers = []

    def submit_w2(_):
        if not w2_peers:
            for sid in ("text-3", "text-1", "text-0"):
                w2_peers.append((sid, service.submit(make_req(sid, 12, 512))))

    w2_first = service.submit(make_req("text-2", 12, 512, on_tok=submit_w2, solo_enabled=True))
    assert service.pump_once()
    assert w2_first.done() and all(f.done() for _, f in w2_peers)
    w2 = {"text-2": w2_first.result(), **{sid: f.result() for sid, f in w2_peers}}
    for sid, res in w2.items():
        stats = res["stats"]
        ds = stats["inkling_draft_sampling"]
        hist = ds["history"]
        assert not res.get("_inkling_mtp_batch_solo"), sid
        assert stats["cached_tokens"] == prompt_len, sid
        assert stats["active_batch_size"] == 4, sid
        assert ds["drafter"] == "dflash2", sid
        assert ds["verify_widths"].get(4, 0) > 0, (sid, ds["verify_widths"])
        assert hist["restore"] == "restored", (sid, hist)
        assert hist["restored_rows"] == 80, (sid, hist)
        assert hist["actual"] == "dflash2", (sid, hist)
        assert "decline" not in hist, (sid, hist)
        assert "dflash2_insufficient_rows" not in (stats.get("decline_counters") or {}), sid


def test_deferred_563_to_564_pending_reply_prioritizes_frozen_full_prompt(tmp_path):
    """R1 P1 case: retained 563 checkpoint+ring, 1-token extension to 564 in a batch with
    defer_prompt_commit=True and defer_reply=True finishing with a pending final token
    while a peer still runs. final_snapshot must promote from inherited 563 to the
    verified frozen 564 lease so retiring the 564 lease before final put still restores
    exact 564 on DFlash2."""
    _, _bank, _ = _one_copy_helpers()
    rt, bank = _tiny_rt(tmp_path, window=80), _bank()
    ids_563 = [i % 89 for i in range(563)]
    ids_564 = [*ids_563, 17]
    sampler = SamplerConfig(temperature=0.0)

    seed = _solo_gen(rt, ids_563, bank, session="seed", max_tokens=2, sampler=sampler, seed=11)
    assert seed.stats.session_prompt_prefix_bank_commit["stored"]
    donor_563 = bank.longest_prefix(ids_563)
    assert donor_563 is not None and donor_563.prefix_len == 563
    assert 563 in donor_563.boundary_aux_state

    req_ext = batch.InklingBatchRequest(
        "ext564",
        tuple(ids_564),
        90,
        sampler,
        seed=13,
        session_id="ext564",
        session_bank=bank,
        session_restore_mode="reference",
        commit_prompt_state_to_bank=True,
        defer_reply=True,
        stop_token_ids=frozenset(),
    )
    req_peer = batch.InklingBatchRequest(
        "peer",
        tuple((i + 5) % 83 for i in range(97)),
        115,
        sampler,
        seed=13,
        session_id="peer",
        session_bank=bank,
        commit_prompt_state_to_bank=True,
        defer_reply=False,
        stop_token_ids=frozenset(),
    )
    res_ext, _res_peer = batch.generate_batch(rt, [req_ext, req_peer])
    assert res_ext.stats.cached_tokens == 563 and res_ext.stats.new_prefill_tokens == 1
    assert isinstance(res_ext.final_state, batch._InklingReply)
    assert res_ext.stats.inkling_draft_sampling["history"].get("reply_pending") is True
    # Capture before flush selected inherited 563; flush then published 564.
    assert res_ext.final_state.bank.prompt_anchor is not None
    assert res_ext.final_state.bank.prompt_anchor["end"] == 563
    assert any(int(r[0]) == 564 for r in res_ext.final_state.prompt_gdn_boundaries)

    # Stream writer materializes the deferred reply; must prioritize verified frozen 564.
    materialized, reason = res_ext.final_state.finish_inkling_reply(rt, peers=False)
    assert reason is None and materialized is not None
    ring = materialized.final_block_draft_ring
    assert ring is not None and ring["prompt_anchor"]["end"] == 564

    # Retire/evict the 564 prompt lease before the final reply enters the bank.
    bank.clear()
    final_entry = _commit_final(rt, bank, "ext564", ids_564, materialized, res_ext.tokens)
    assert 564 in final_entry.boundary_aux_state
    assert final_entry.prefix_len in final_entry.boundary_aux_state

    # Next exact 564-token retry restores 564 directly on DFlash2 with matching output.
    retry = _solo_gen(rt, ids_564, bank, session="retry", max_tokens=5, sampler=sampler, seed=13)
    assert retry.stats.cached_tokens == 564 and retry.stats.new_prefill_tokens == 0
    hist = retry.stats.inkling_draft_sampling["history"]
    assert hist["restore"] == "restored" and hist["restored_rows"] == 80 and hist["actual"] == "dflash2"
    assert "decline" not in hist
    assert retry.tokens == res_ext.tokens[:5]


def test_deferred_563_to_564_budget_fallback_and_digest_guard():
    """When checkpoint_budget_bytes cannot fit the 564 frozen ring alongside saved target
    boundaries, final_snapshot falls back cleanly to the surviving 563 anchor (if it fits)
    or omits both rather than displacing target checkpoints, and rejects digest mismatches."""
    RUNTIME, _bank, _conversation = _one_copy_helpers()
    rt = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="budget-564"))
    window = 2048
    ids_563 = [i % 193 for i in range(563)]
    ids_564 = [*ids_563, 7]
    hidden = mx.zeros((1, 8))
    b563 = (563, snapshot_untrimmable_cache(_conversation(563)), hidden)
    b564 = (564, snapshot_untrimmable_cache(_conversation(564)), hidden)
    target_bytes = record_nbytes(b563) + record_nbytes(b564)

    def _setup(budget_bytes):
        bank = _bank()
        ctx_seed = ContextKv(1, 1, 1, window, dtype=mx.float32)
        _append_seq(ctx_seed, 563)
        v_seed = prompt_bank(rt, bank, ctx_seed, 563, {})
        v_seed.put(
            runtime=rt, token_ids=ids_563, cache=_conversation(563), logits=mx.ones((1, 16)),
            hidden=hidden, gdn_boundaries=[b563], keep_live_ref=True, session_id="s0", snapshot_epoch=563,
        )
        ctx = ContextKv(1, 1, 1, window, dtype=mx.float32)
        v = prompt_bank(rt, bank, ctx, 564, {})
        assert v.restore(rt, ids_564, mode="clone", session_id="s1") is not None
        _append_seq(ctx, 1)
        v.freeze()
        v.capture_reply_anchor([b563], max_tokens=2100)
        assert v.prompt_anchor is not None and v.prompt_anchor["end"] == 563
        # Flush prompt commit at 564 while both 563 and 564 survive, then apply tight budget.
        v.put(
            runtime=rt, token_ids=ids_564, cache=_conversation(564), logits=mx.ones((1, 16)),
            hidden=hidden, gdn_boundaries=[b563, b564], keep_live_ref=True, session_id="s1", snapshot_epoch=564,
        )
        assert v.saved_prompt_boundaries is not None
        bank.checkpoint_budget_bytes = budget_bytes
        _append_seq(ctx, 2100)
        return v, [1] * 2100

    ring563_bytes = 2 * 563 * 4
    ring564_bytes = 2 * 564 * 4

    # Fits 563 ring but not 564 ring -> falls back to 563 without exceeding budget.
    v_fb, reply = _setup(target_bytes + ring563_bytes)
    snap_fb = v_fb.final_snapshot(ids_564, None, reply)
    assert snap_fb is not None and snap_fb["prompt_anchor"]["end"] == 563
    assert "prompt_anchors" not in snap_fb

    # Zero slack above target checkpoints -> attaches neither ring.
    v_zero, reply = _setup(target_bytes)
    snap_zero = v_zero.final_snapshot(ids_564, None, reply)
    assert snap_zero is not None and "prompt_anchor" not in snap_zero and "prompt_anchors" not in snap_zero

    # Fits 564 ring only (not both 564 + 563) -> prioritizes 564, drops extra 563.
    v_full, reply = _setup(target_bytes + ring564_bytes)
    snap_full = v_full.final_snapshot(ids_564, None, reply)
    assert snap_full is not None and snap_full["prompt_anchor"]["end"] == 564
    assert "prompt_anchors" not in snap_full

    # Digest mismatch on tampered ids_564 rejects frozen 564.
    tampered = [*ids_563, 99]
    v_bad, reply = _setup(target_bytes + ring564_bytes + ring563_bytes)
    snap_bad = v_bad.final_snapshot(tampered, None, reply)
    assert snap_bad is not None and snap_bad["prompt_anchor"]["end"] == 563


@pytest.mark.parametrize("prompt_len", [561, 563, 2304])
def test_long_gt_2048_multiple_replies_after_second_commit_real_window_2048(prompt_len):
    """Real window=2048 scale covering 561, 563, and wrapped 2304 (>2048) with multiple
    divergent replies >2048 after the second bank commit retires the shared prompt lease."""
    RUNTIME, _bank, _conversation = _one_copy_helpers()
    rt = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="prod-2048"))
    window = 2048
    bank = _bank()
    prompt_ids = [i % 197 for i in range(prompt_len)]
    ctx0 = ContextKv(1, 1, 1, window, dtype=mx.float32)
    _append_seq(ctx0, prompt_len)
    receipt0 = {}
    view0 = prompt_bank(rt, bank, ctx0, prompt_len, receipt0)
    p_cache = _conversation(prompt_len)
    p_snap = snapshot_untrimmable_cache(p_cache)
    hidden = mx.zeros((1, 8))
    p_bounds = [(prompt_len, p_snap, hidden)]
    bank.checkpoint_budget_bytes = 4 * (record_nbytes(p_bounds[0]) + ctx0.nbytes)
    entry_p = view0.put(
        runtime=rt, token_ids=prompt_ids, cache=p_cache, logits=mx.ones((1, 16)),
        hidden=hidden, gdn_boundaries=p_bounds, keep_live_ref=True,
        session_id="owner-0", snapshot_epoch=prompt_len,
    )
    assert receipt0["saved"] and prompt_len in entry_p.boundary_aux_state
    view0.capture_reply_anchor(view0.reply_prompt_boundaries(p_bounds), max_tokens=4096)

    clones = []
    for sid, reply_len, fill in (("owner-1", 2200, 1001), ("owner-2", 2600, 2002)):
        ctx = ContextKv(1, 1, 1, window, dtype=mx.float32)
        rec = {}
        view = prompt_bank(rt, bank, ctx, prompt_len, rec)
        restored = view.restore(rt, prompt_ids, mode="clone", session_id=sid)
        assert restored is not None and rec["restore"] == "restored"
        assert rec["restored_rows"] == min(prompt_len, window)
        view.capture_reply_anchor(p_bounds, max_tokens=4096)
        reply_tokens = [fill + (j % 37) for j in range(reply_len)]
        _append_seq(ctx, reply_len)
        snap = view.final_snapshot(prompt_ids, None, reply_tokens)
        assert snap is not None and snap["prompt_anchor"]["end"] == prompt_len
        clones.append((sid, reply_tokens, snap))

    reply0_tokens = [3003 + (j % 31) for j in range(2400)]
    _append_seq(ctx0, len(reply0_tokens))
    snap0 = view0.final_snapshot(prompt_ids, None, reply0_tokens)
    assert snap0 is not None and snap0["prompt_anchor"]["end"] == prompt_len

    def bank_reply(sid, reply_tokens, ring_snap):
        full_ids = prompt_ids + reply_tokens
        final_state = SimpleNamespace(
            final_trunk_cache=_conversation(len(full_ids)),
            final_logits=mx.ones((1, 16)),
            final_hidden=hidden,
            prompt_boundary_logits=mx.ones((1, 16)),
            prompt_gdn_boundaries=tuple(p_bounds),
            final_block_draft_ring=ring_snap,
        )
        values = _generation_final_bank_values(
            SimpleNamespace(runtime=rt), final_state,
            prompt_ids=prompt_ids, final_token_ids=full_ids,
        )
        return bank.put(
            runtime=rt, keep_live_ref=True, session_id=sid,
            snapshot_epoch=len(full_ids), **values,
        )

    e1 = bank_reply(*clones[0])
    e0 = bank_reply("owner-0", reply0_tokens, snap0)
    assert bank.longest_prefix(prompt_ids) is None
    e2 = bank_reply(*clones[1])

    assert e2.prefix_len > e0.prefix_len > e1.prefix_len
    for e in (e1, e0, e2):
        assert prompt_len in e.boundary_aux_state and e.prefix_len in e.boundary_aux_state
    fresh = ContextKv(1, 1, 1, window, dtype=mx.float32)
    rec = {}
    view = prompt_bank(rt, bank, fresh, prompt_len, rec)
    served = {}
    res = view.restore_entry_prefix_cache(rt, e2, prompt_len, session_id="owner-3", served_out=served)
    assert res is not None and served["cache_offset"] == prompt_len
    assert rec["restore"] == "restored" and rec["restored_rows"] == min(prompt_len, window)
    expected_start = max(0, prompt_len - window)
    k_ord, v_ord, base = fresh.ordered_kv(0)
    assert base == expected_start
    np.testing.assert_array_equal(k_ord.reshape(-1), np.arange(expected_start, prompt_len))
    np.testing.assert_array_equal(v_ord, -k_ord)


@pytest.mark.parametrize("prompt_len", [232, 563])
def test_wrapped_and_short_prompt_end_minus_one_preserves_exact_kv_across_repeats(tmp_path, prompt_len):
    """Covers short (<512) and wrapped (>window) prompts when the prompt lease is skipped
    so the surviving target boundary is prompt_len - 1."""
    _, _bank, _ = _one_copy_helpers()
    rt, bank = _tiny_rt(tmp_path, window=80), _bank()
    ids = [i % 83 for i in range(prompt_len)]
    sampler = SamplerConfig(temperature=0.0)

    cold = _solo_gen(rt, ids, bank, session="a", max_tokens=90, sampler=sampler, seed=7, commit_prompt=False)
    assert bank.longest_prefix(ids) is None
    e1 = _commit_final(rt, bank, "a", ids, cold.final_state, cold.tokens)
    assert set(e1.boundary_aux_state) == {prompt_len - 1, prompt_len + 90}

    repeat1 = _solo_gen(
        rt, ids, bank, session="b", max_tokens=95, sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=0),
        seed=19, commit_prompt=False,
    )
    assert repeat1.stats.cached_tokens == prompt_len - 1 and repeat1.stats.new_prefill_tokens == 1
    h1 = repeat1.stats.inkling_draft_sampling["history"]
    assert h1["restore"] == "restored" and h1["restored_rows"] == 79 and h1["actual"] == "dflash2"
    e2 = _commit_final(rt, bank, "b", ids, repeat1.final_state, repeat1.tokens)
    assert set(e2.boundary_aux_state) == {prompt_len - 1, prompt_len + 95}
    k1 = e1.boundary_aux_state[prompt_len - 1]["block_draft_ring"]["keys"][0]
    k2 = e2.boundary_aux_state[prompt_len - 1]["block_draft_ring"]["keys"][0]
    assert k1 is not k2 and np.shares_memory(k1, k2)

    repeat2 = _solo_gen(rt, ids, bank, session="c", max_tokens=6, sampler=sampler, seed=7, commit_prompt=False)
    assert repeat2.stats.cached_tokens == prompt_len - 1 and repeat2.stats.new_prefill_tokens == 1
    assert repeat2.stats.inkling_draft_sampling["history"]["actual"] == "dflash2"
    assert repeat2.tokens == cold.tokens[:6]


def test_exact_and_changed_media_and_owners_across_retired_prompt_lease(tmp_path):
    """Exact image reuse survives prompt lease retirement; changed image pixels and
    mismatched policy fingerprints never reuse the previous owner's ring or KV."""
    _, _bank, _ = _one_copy_helpers()
    rt, bank = _tiny_rt(tmp_path, window=80), _bank()
    ids = [1, 2, 92, 92, *[i % 79 for i in range(96)]]
    sampler = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)

    def image(digest):
        return VisionSplice(
            92,
            mx.random.normal((2, 64), key=mx.random.key(digest)),
            image_digests=(digest,),
            pad_counts=(2,),
        )

    a = _solo_gen(rt, ids, bank, session="owner-a", max_tokens=90, sampler=sampler, seed=5,
                  splice=image(5), policy_fp="scope-1")
    b = _solo_gen(rt, ids, bank, session="owner-b", max_tokens=105, sampler=sampler, seed=17,
                  splice=image(5), policy_fp="scope-1")
    assert b.stats.cached_tokens == len(ids) and b.stats.inkling_draft_sampling["history"]["actual"] == "dflash2"

    ea = _commit_final(rt, bank, "owner-a", ids, a.final_state, a.tokens, splice=image(5), policy_fp="scope-1")
    assert bank.longest_prefix(vision_bank_key_ids(ids, image(5))) is None
    eb = _commit_final(rt, bank, "owner-b", ids, b.final_state, b.tokens, splice=image(5), policy_fp="scope-1")
    assert len(ids) in eb.boundary_aux_state and len(ids) in ea.boundary_aux_state

    c_same = _solo_gen(rt, ids, bank, session="owner-c", max_tokens=5, sampler=SamplerConfig(temperature=0.0),
                       seed=13, splice=image(5), policy_fp="scope-1")
    assert c_same.stats.cached_tokens == len(ids)
    assert c_same.stats.inkling_draft_sampling["history"]["restore"] == "restored"
    assert c_same.stats.inkling_draft_sampling["history"]["actual"] == "dflash2"
    ref_same = _solo_gen(rt, ids, None, session=None, max_tokens=5, sampler=SamplerConfig(temperature=0.0),
                         seed=13, splice=image(5), commit_prompt=False)
    assert c_same.tokens == ref_same.tokens

    d_changed = _solo_gen(rt, ids, bank, session="owner-d", max_tokens=5, sampler=SamplerConfig(temperature=0.0),
                          seed=13, splice=image(9), policy_fp="scope-1")
    assert d_changed.stats.cached_tokens <= 2
    assert d_changed.stats.inkling_draft_sampling["history"]["restored_rows"] == 0
    ref_changed = _solo_gen(rt, ids, None, session=None, max_tokens=5, sampler=SamplerConfig(temperature=0.0),
                            seed=13, splice=image(9), commit_prompt=False)
    assert d_changed.tokens == ref_changed.tokens
    np.testing.assert_allclose(d_changed.final_state.final_logits, ref_changed.final_state.final_logits, atol=2e-5)

    e_scope = _solo_gen(rt, ids, bank, session="owner-e", max_tokens=5, sampler=SamplerConfig(temperature=0.0),
                        seed=13, splice=image(5), policy_fp="scope-2")
    assert e_scope.stats.cached_tokens == 0
    assert e_scope.stats.inkling_draft_sampling["history"]["restore"] == "cold"


def test_declined_and_poisoned_one_row_561_never_forwarded_and_preserves_bypass(monkeypatch):
    """Reproduces iqAppShortA (561): a declined 1-row prefill never saves a ring, and a
    pre-existing poisoned 1-row donor preserves the insufficient_rows DSpark bypass without
    forwarding the 1-row capture through freeze, put, inherited anchors, or final_snapshot."""
    RUNTIME, _bank, _conversation = _one_copy_helpers()
    rt = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="prod-561"), drafter=object())
    bank = _bank()
    n, window = 561, 2048
    ids = [i % 97 for i in range(n)]
    hidden = mx.zeros((1, 8))

    # 1. Declined 1-row prefill never freezes, saves, or produces a reply snapshot.
    ctx = ContextKv(1, 1, 1, window, dtype=mx.float32)
    ctx.advance_empty(n - 1)
    _append_seq(ctx, 1)
    receipt = {"restore": "missing_snapshot", "restored_rows": 0, "restored_at": n, "restored_bytes": 0}
    view = prompt_bank(rt, bank, ctx, n, receipt)
    out = finish_prefill(rt, ctx, None, n, n, 0, receipt)
    assert out is None and receipt["decline"] == "insufficient_rows" and receipt["actual"] == "dspark"

    view.freeze()
    assert view.frozen is None
    b_n = (n, snapshot_untrimmable_cache(_conversation(n)), hidden)
    view.capture_reply_anchor([b_n], max_tokens=2100)
    assert view.prompt_anchor is None
    entry = view.put(
        runtime=rt, token_ids=ids, cache=_conversation(n), logits=mx.ones((1, 16)),
        hidden=hidden, keep_live_ref=True, session_id="lane-0", snapshot_epoch=n,
    )
    assert entry is not None and receipt["saved"] is False and n not in entry.boundary_aux_state
    _append_seq(ctx, 5)
    assert view.final_snapshot(ids, None, [1, 2, 3, 4, 5]) is None

    # 2. Pre-existing poisoned 1-row donor preserves bypass and is never forwarded on re-bank.
    one_row = SavedDraftRows([mx.ones((1, 1, 1, 1), dtype=mx.float32)])
    poisoned_ring = {
        "version": 1, "family": "inkling_dflash2", "producer_identity": "prod-561",
        "start": n - 1, "end": n, "window": window, "write_idx": 1,
        "token_hash": token_prefix_hash(ids), "keys": one_row, "values": one_row,
    }
    bank.clear()
    poisoned = bank.put(
        runtime=rt, token_ids=ids, cache=_conversation(n), logits=mx.ones((1, 16)),
        hidden=hidden, gdn_boundaries=[b_n], boundary_aux_state={n: {"block_draft_ring": poisoned_ring}},
        keep_live_ref=True, session_id="stale", snapshot_epoch=n,
    )
    assert n in poisoned.boundary_aux_state

    # Exact 561 reference-lease restore hits the 1-row donor -> declines cleanly, DraftPromptBank
    # never populates frozen/inherited_anchors, never passes _RING_KEY on put, and never marks saved.
    ctx_ref = ContextKv(1, 1, 1, window, dtype=mx.float32)
    rec_ref = {}
    v_ref = prompt_bank(rt, bank, ctx_ref, n, rec_ref)
    hit = v_ref.restore(rt, ids, mode="reference", session_id="stale")
    assert hit is not None and rec_ref["restore"] == "restored" and rec_ref["restored_rows"] == 1
    assert finish_prefill(rt, ctx_ref, None, n, n, 0, rec_ref) is None
    assert rec_ref["decline"] == "insufficient_rows" and rec_ref["actual"] == "dspark"
    assert v_ref.frozen is None and not v_ref.inherited_anchors
    put_calls = []
    orig_put = bank.put

    def _spy_put(**kw):
        put_calls.append(dict(kw))
        return orig_put(**kw)

    monkeypatch.setattr(bank, "put", _spy_put)
    rebanked = v_ref.put(
        runtime=rt, token_ids=ids, cache=hit.cache, logits=mx.ones((1, 16)),
        hidden=hidden, gdn_boundaries=[b_n], keep_live_ref=True, session_id="stale", snapshot_epoch=n,
    )
    monkeypatch.undo()
    assert rebanked is not None and rec_ref["saved"] is False and v_ref.saved_prompt_boundaries is None
    assert len(put_calls) == 1 and "boundary_aux_state" not in put_calls[0]

    # Exact Row-12 shape: reply donor at 3000 lacks a 561 ring -> block_prefix_reference_lease at 561
    # declines (stored=1) and re-banking 561 writes NO 1-row ring into the bank.
    bank.clear()
    long_ids = [*ids, *[7] * 2439]
    donor_long = bank.put(
        runtime=rt, token_ids=long_ids, cache=_conversation(len(long_ids)), logits=mx.ones((1, 16)),
        hidden=hidden, gdn_boundaries=[b_n], keep_live_ref=True, session_id="owner-long",
        snapshot_epoch=len(long_ids),
    )
    ctx_r12 = ContextKv(1, 1, 1, window, dtype=mx.float32)
    rec_r12 = {}
    v_r12 = prompt_bank(rt, bank, ctx_r12, n, rec_r12)
    served_r12 = {}
    res_r12 = v_r12.restore_entry_prefix_cache(
        rt, donor_long, n, mode="reference", session_id="owner-long", served_out=served_r12,
    )
    assert res_r12 is not None and served_r12["cache_offset"] == n
    assert rec_r12["restore"] == "missing_snapshot" and rec_r12["restored_rows"] == 0
    ctx_r12.advance_empty(n - 1)
    _append_seq(ctx_r12, 1)
    assert finish_prefill(rt, ctx_r12, None, n, n, 0, rec_r12) is None
    assert rec_r12["decline"] == "insufficient_rows" and rec_r12["actual"] == "dspark"
    rebank_r12 = v_r12.put(
        runtime=rt, token_ids=ids, cache=res_r12[0], logits=mx.ones((1, 16)),
        hidden=hidden, gdn_boundaries=[b_n], keep_live_ref=True, session_id="owner-long", snapshot_epoch=n,
    )
    assert rebank_r12 is not None and rec_r12["saved"] is False and n not in rebank_r12.boundary_aux_state

    # Extended 561 -> 641 (+80 suffix) against poisoned 561 never inherits poisoned 561 into anchors.
    bank.clear()
    bank.put(
        runtime=rt, token_ids=ids, cache=_conversation(n), logits=mx.ones((1, 16)),
        hidden=hidden, gdn_boundaries=[b_n], boundary_aux_state={n: {"block_draft_ring": poisoned_ring}},
        keep_live_ref=True, session_id="stale2", snapshot_epoch=n,
    )
    ids_641 = [*ids, *[5] * 80]
    ctx_ext = ContextKv(1, 1, 1, window, dtype=mx.float32)
    rec_ext = {}
    v_ext = prompt_bank(rt, bank, ctx_ext, len(ids_641), rec_ext)
    assert v_ext.restore(rt, ids_641, mode="clone", session_id="ext") is not None
    assert rec_ext["restored_rows"] == 1 and n not in v_ext.inherited_anchors
    _append_seq(ctx_ext, 80)
    assert finish_prefill(rt, ctx_ext, None, len(ids_641), n, 80, rec_ext) is ctx_ext
    b_641 = (len(ids_641), snapshot_untrimmable_cache(_conversation(len(ids_641))), hidden)
    v_ext.capture_reply_anchor([b_n, b_641], max_tokens=2100)
    _append_seq(ctx_ext, 2100)
    snap_ext = v_ext.final_snapshot(ids_641, None, [9] * 2100)
    assert snap_ext is not None and snap_ext["prompt_anchor"]["end"] == len(ids_641)
    assert "prompt_anchors" not in snap_ext

    # Even with no fallback drafter (no receipt["decline"]), under-filled ctx refuses freeze/final_snapshot.
    rt_no_draft = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="prod-561"), drafter=None)
    ctx_nd = ContextKv(1, 1, 1, window, dtype=mx.float32)
    ctx_nd.advance_empty(n - 1)
    _append_seq(ctx_nd, 1)
    rec_nd = {}
    v_nd = prompt_bank(rt_no_draft, bank, ctx_nd, n, rec_nd)
    assert finish_prefill(rt_no_draft, ctx_nd, None, n, n, 0, rec_nd) is ctx_nd
    v_nd.freeze()
    assert v_nd.frozen is None
    _append_seq(ctx_nd, 10)
    assert v_nd.final_snapshot(ids, None, [1] * 10) is None


def test_wrapped_snapshot_shortening_real_wrap_cursors_signed_zero_and_budget():
    """Exercise genuine wrap cursors write_idx=0, 1, and 37 by appending a final remainder
    < window with distinct row values, plus signed -0.0 preservation, detachment, and budget."""
    RUNTIME, _bank, _conversation = _one_copy_helpers()
    rt = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="wrap-test"))
    window = 80
    for rem in (0, 1, 37):
        bank = _bank()
        total = 2 * window + rem
        ctx = ContextKv(1, 1, 1, window, dtype=mx.float32)
        _append_seq(ctx, 2 * window)
        if rem:
            _append_seq(ctx, rem)
        assert ctx.stored == window and ctx.logical_len == total and ctx.write_idx == rem
        end = total - 1
        snap_rec = (end, snapshot_untrimmable_cache(_conversation(end)), mx.zeros((1, 8)))

        bank.checkpoint_budget_bytes = record_nbytes(snap_rec)
        view_tight = prompt_bank(rt, bank, ctx, total, {})
        view_tight.capture_reply_anchor([snap_rec], max_tokens=200)
        assert view_tight.prompt_anchor is None

        bank.checkpoint_budget_bytes = record_nbytes(snap_rec) + ctx.nbytes
        view = prompt_bank(rt, bank, ctx, total, {})
        view.capture_reply_anchor([snap_rec], max_tokens=200)
        anchor = view.prompt_anchor
        assert anchor is not None and anchor["end"] == end and anchor["write_idx"] == window - 1
        assert anchor["keys"][0].shape == (1, 1, window - 1, 1)
        assert not np.shares_memory(anchor["keys"][0], ctx._keys[0])
        expected = np.arange(total - window, end, dtype=np.float32)
        np.testing.assert_array_equal(np.asarray(anchor["keys"][0]).reshape(-1), expected)
        np.testing.assert_array_equal(np.asarray(anchor["values"][0]).reshape(-1), -expected)

        # Signed -0.0 preservation and mutation isolation across wrapped concatenation.
        ctx_z = ContextKv(1, 1, 1, window, dtype=mx.float32)
        neg = mx.full((1, 1, window, 1), -0.0)
        ctx_z.append([(neg, neg)], record_undo=False)
        if rem:
            neg_rem = mx.full((1, 1, rem, 1), -0.0)
            ctx_z.append([(neg_rem, neg_rem)], record_undo=False)
        assert ctx_z.write_idx == rem
        end_z = ctx_z.logical_len - 1
        rec_z = (end_z, snapshot_untrimmable_cache(_conversation(end_z)), mx.zeros((1, 8)))
        bank.checkpoint_budget_bytes = record_nbytes(rec_z) + ctx_z.nbytes
        vz = prompt_bank(rt, bank, ctx_z, ctx_z.logical_len, {})
        vz.capture_reply_anchor([rec_z], max_tokens=200)
        az = vz.prompt_anchor
        assert az is not None and np.signbit(np.asarray(az["keys"][0])).all()
        ctx_z._keys[0][:] = 3.0
        assert np.signbit(np.asarray(az["keys"][0])).all()


def test_deferred_batch_cold_prefill_updates_prompt_anchor_on_flush(tmp_path):
    """Deferred prompt commit with immediate reply writer (defer_reply=False) refreshes
    the already-built reply ring on flush_prompt_commit without a second copy."""
    _, _bank, _ = _one_copy_helpers()
    rt, bank = _tiny_rt(tmp_path, window=80), _bank()
    ids_a = tuple(i % 83 for i in range(95))
    ids_b = tuple((i + 7) % 83 for i in range(97))
    sampler = SamplerConfig(temperature=0.0)
    reqs = [
        batch.InklingBatchRequest("a", ids_a, 90, sampler, seed=13, session_id="a",
                                  session_bank=bank, stop_token_ids=frozenset()),
        batch.InklingBatchRequest("b", ids_b, 90, sampler, seed=13, session_id="b",
                                  session_bank=bank, stop_token_ids=frozenset()),
    ]
    res_a, _res_b = batch.generate_batch(rt, reqs)
    bank.clear()
    ea = _commit_final(rt, bank, "a", list(ids_a), res_a.final_state, res_a.tokens)
    assert set(ea.boundary_aux_state) == {len(ids_a), len(ids_a) + len(res_a.tokens)}
    retry = _solo_gen(rt, list(ids_a), bank, session="c", max_tokens=5, sampler=sampler, seed=13)
    assert retry.stats.cached_tokens == len(ids_a) and retry.stats.new_prefill_tokens == 0
    assert retry.stats.inkling_draft_sampling["history"]["actual"] == "dflash2"
    assert retry.tokens == res_a.tokens[:5]


def test_multiturn_inherited_prompt_anchor_survives_retired_turn1_donor():
    """Turn 2 extends Turn 1 after Turn 1's reply ring wrapped; when Turn 1 is retired,
    Turn 2's reply keeps Turn 1's validated prompt ring so Turn 3 can fork back to Turn 1."""
    RUNTIME, _bank, _conversation = _one_copy_helpers()
    rt = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="multi-turn"))
    bank, window = _bank(), 2048
    p1_len, r1_len, u2_len, r2_len = 563, 2100, 120, 2200
    p1 = [i % 193 for i in range(p1_len)]
    r1 = [300 + (i % 41) for i in range(r1_len)]
    t1_ids = p1 + r1
    p2 = t1_ids + [600 + (i % 29) for i in range(u2_len)]
    r2 = [900 + (i % 37) for i in range(r2_len)]
    t2_ids = p2 + r2
    hidden = mx.zeros((1, 8))

    ctx1 = ContextKv(1, 1, 1, window, dtype=mx.float32)
    _append_seq(ctx1, p1_len)
    v1 = prompt_bank(rt, bank, ctx1, p1_len, {})
    b563 = (p1_len, snapshot_untrimmable_cache(_conversation(p1_len)), hidden)
    bank.checkpoint_budget_bytes = 8 * (record_nbytes(b563) + ctx1.nbytes)
    v1.capture_reply_anchor([b563], max_tokens=4096)
    _append_seq(ctx1, r1_len)
    snap1 = v1.final_snapshot(p1, None, r1)
    assert snap1 is not None and snap1["prompt_anchor"]["end"] == p1_len
    fs1 = SimpleNamespace(
        final_trunk_cache=_conversation(len(t1_ids)),
        final_logits=mx.ones((1, 16)),
        final_hidden=hidden,
        prompt_boundary_logits=mx.ones((1, 16)),
        prompt_gdn_boundaries=(b563,),
        final_block_draft_ring=snap1,
    )
    vals1 = _generation_final_bank_values(
        SimpleNamespace(runtime=rt), fs1, prompt_ids=p1, final_token_ids=t1_ids,
    )
    e1 = bank.put(runtime=rt, keep_live_ref=True, session_id="s1", snapshot_epoch=len(t1_ids), **vals1)
    assert set(e1.boundary_aux_state) == {p1_len, len(t1_ids)}

    ctx2 = ContextKv(1, 1, 1, window, dtype=mx.float32)
    rec2 = {}
    v2 = prompt_bank(rt, bank, ctx2, len(p2), rec2)
    restored = v2.restore(rt, p2, mode="clone", session_id="s2")
    assert restored is not None and rec2["restore"] == "restored"
    assert set(v2.inherited_anchors) == {p1_len, len(t1_ids)}
    _append_seq(ctx2, u2_len)
    b_t1 = (len(t1_ids), snapshot_untrimmable_cache(_conversation(len(t1_ids))), hidden)
    b_p2 = (len(p2), snapshot_untrimmable_cache(_conversation(len(p2))), hidden)
    p2_bounds = (b563, b_t1, b_p2)
    v2.capture_reply_anchor(p2_bounds, max_tokens=4096)
    _append_seq(ctx2, r2_len)
    snap2 = v2.final_snapshot(p2, None, r2)
    assert snap2 is not None and snap2["prompt_anchor"]["end"] == len(p2)
    assert {a["end"] for a in snap2.get("prompt_anchors", ())} == {p1_len, len(t1_ids)}

    bank.clear()
    fs2 = SimpleNamespace(
        final_trunk_cache=_conversation(len(t2_ids)),
        final_logits=mx.ones((1, 16)),
        final_hidden=hidden,
        prompt_boundary_logits=mx.ones((1, 16)),
        prompt_gdn_boundaries=p2_bounds,
        final_block_draft_ring=snap2,
    )
    vals2 = _generation_final_bank_values(
        SimpleNamespace(runtime=rt), fs2, prompt_ids=p2, final_token_ids=t2_ids,
    )
    e2 = bank.put(runtime=rt, keep_live_ref=True, session_id="s2", snapshot_epoch=len(t2_ids), **vals2)
    assert set(e2.boundary_aux_state) == {p1_len, len(t1_ids), len(p2), len(t2_ids)}

    ctx3 = ContextKv(1, 1, 1, window, dtype=mx.float32)
    rec3 = {}
    v3 = prompt_bank(rt, bank, ctx3, p1_len, rec3)
    served = {}
    res3 = v3.restore_entry_prefix_cache(rt, e2, p1_len, session_id="s3", served_out=served)
    assert res3 is not None and served["cache_offset"] == p1_len
    assert rec3["restore"] == "restored" and rec3["restored_rows"] == p1_len
    k3, v3_arr, base3 = ctx3.ordered_kv(0)
    assert base3 == 0
    np.testing.assert_array_equal(k3.reshape(-1), np.arange(0, p1_len))
    np.testing.assert_array_equal(v3_arr, -k3)


def test_memory_admission_shed_reuses_frozen_without_copy_and_skips_cold_copy(tmp_path):
    """When store_prefix_snapshot=False and commit_prompt_state_to_bank=False (admission shed),
    cold prompts allocate no new anchor copy, while a cloned frozen ring is still shared zero-copy."""
    _, _bank, _ = _one_copy_helpers()
    rt, bank = _tiny_rt(tmp_path, window=80), _bank()
    ids = [i % 83 for i in range(95)]
    sampler = SamplerConfig(temperature=0.0)

    # Cold admission shed -> no prompt anchor copy allocated.
    cold_shed = _solo_gen(
        rt, ids, bank, session="shed-cold", max_tokens=90, sampler=sampler, seed=7,
        commit_prompt=False, store_prefix_snapshot=False,
    )
    assert cold_shed.final_state is not None
    assert "prompt_anchor" not in cold_shed.final_state.final_block_draft_ring

    # Seed prompt lease, then admission-shed clone -> reuses frozen ring zero-copy.
    seed = _solo_gen(rt, ids, bank, session="seed", max_tokens=2, sampler=sampler, seed=7, commit_prompt=True)
    assert seed.stats.session_prompt_prefix_bank_commit["stored"]
    saved_k = bank.longest_prefix(ids).boundary_aux_state[len(ids)]["block_draft_ring"]["keys"][0]
    clone_shed = _solo_gen(
        rt, ids, bank, session="shed-clone", max_tokens=90, sampler=sampler, seed=7,
        commit_prompt=False, store_prefix_snapshot=False,
    )
    anchor = clone_shed.final_state.final_block_draft_ring.get("prompt_anchor")
    assert anchor is not None and anchor["end"] == len(ids)
    assert anchor["keys"][0] is not saved_k and np.shares_memory(anchor["keys"][0], saved_k)
