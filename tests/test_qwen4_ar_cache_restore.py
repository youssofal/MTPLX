"""Focused CPU regressions for Qwen4 AR session-bank identity and restore (#767).

Device selection is scoped to this suite. Reuses the real
tiny Qwen4 TextModel, SessionBank, Qwen4 V3 driver, cancellation callback, and
server admission spy from existing suites.
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import mlx.core as mx

import pytest
from fastapi import HTTPException

from mtplx.batching.v3_scheduler import (
    Qwen4SlotExecutionState, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig,
)
from mtplx.engine_session import EngineSessionManager
from mtplx.generation import generate_ar, generate_mtpk
from mtplx.models.qwen4_exp import QSACache
from mtplx.mtp_patch import MTPContract
from mtplx.one_copy import one_copy_store, one_copy_store_cache
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank
from tests.test_ar_prompt_state_commit import _Tokenizer, _served
from tests.test_one_copy_cancelled_answer import _Cancelled, _cancel_after
from tests.test_prefill_inforward_boundary_capture import _tiny_args
from tests.test_qwen4_batch_retry import _stream
from tests.test_qwen4_vision_concurrency import _images
from tests.test_server_openai import _fake_streaming_session_state

GREEDY = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
TEMPLATE, FINGERPRINT, HEAD_ID, ANSWER_TOKENS = "qwen4-ar-template", "qwen4-ar-policy", "qwen4-mtp-head", 4


@pytest.fixture(scope="module", autouse=True)
def _force_cpu_device():
    with mx.stream(mx.cpu):
        yield


class _CountingQwen4Model:
    """Real tiny Qwen4 TextModel wrapper counting forwards and MTP allocs/history."""

    def __init__(self, inner, *, has_mtp_head: bool = True, allow_mtp_history: bool = False):
        self._inner, self.model = inner, inner.model
        self.forwards, self.history_caches, self.mtp_cache_allocs = [], [], 0
        self._allow_mtp_history = allow_mtp_history
        fn = self._record_history if allow_mtp_history else self._forbid_mtp
        self.mtp = SimpleNamespace(fuse_and_run_history=fn) if has_mtp_head else None

    def _forbid_mtp(self, *_a, **_k):
        raise AssertionError("AR lane must not run MTP history fusion")

    def _record_history(self, hidden, emb, cache):
        self.history_caches.append(cache)
        cache[0].kv.update_and_fetch(hidden[:, None, :, :4], emb[:, None, :, :4])

    def make_cache(self):
        return self._inner.make_cache()

    def make_mtp_cache(self):
        self.mtp_cache_allocs += 1
        return [QSACache(4)] if self._allow_mtp_history else []

    def __call__(self, tokens, cache=None, **kwargs):
        self.forwards.append(int(tokens.shape[1]))
        return self._inner(tokens, cache=cache, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


@pytest.fixture()
def qwen4_cpu_model(monkeypatch):
    import mlx_lm.models.cache as cache_module
    import mtplx.models.qwen4_exp as qwen4_exp

    prev_arrays = qwen4_exp.ArraysCache
    qwen4_exp.ArraysCache = cache_module.ArraysCache
    mx.random.seed(0)
    model = qwen4_exp.TextModel(_tiny_args())
    mx.eval(model.parameters())
    for k, v in (
        ("MTPLX_ONE_COPY", "1"), ("MTPLX_SUSTAINED_PREFILL", "1"), ("MTPLX_PREFILL_CHUNK_SIZE", "48"),
        ("MTPLX_SESSION_PREFIX_BLOCK_SIZE", "8"), ("MTPLX_SESSION_BLOCK_PREFIX_MIN_MATCH_TOKENS", "8"),
        ("MTPLX_SESSION_STORE_ON_PREFILL_MIN_SUFFIX", "64"), ("MTPLX_GDN_BOUNDARY_TAIL_INTERVAL", "16"),
        ("MTPLX_GDN_BOUNDARY_TAIL_MIN_RUNG", "8"), ("MTPLX_GDN_BOUNDARY_TAIL_BACKOFF", "3"),
    ):
        monkeypatch.setenv(k, v)
    for k in (
        "MTPLX_MTP_HISTORY_POLICY", "MTPLX_SPECULATION_MODE", "MTPLX_SESSION_NEAR_PREFIX_RESTORE",
        "MTPLX_SESSION_STORE_ON_PREFILL", "MTPLX_GDN_BOUNDARY_CAPTURE", "MTPLX_GDN_BOUNDARY_MAX",
    ):
        monkeypatch.delenv(k, raising=False)
    yield model
    qwen4_exp.ArraysCache = prev_arrays


def _runtime(model, *, mtp_enabled=True, one_copy=True, allow_mtp_history=False) -> MTPLXRuntime:
    rt = MTPLXRuntime(
        model=_CountingQwen4Model(model, has_mtp_head=mtp_enabled, allow_mtp_history=allow_mtp_history),
        tokenizer=_Tokenizer(), model_path=Path("models/qwen4-ar-test"),
        mtp_enabled=mtp_enabled, contract=MTPContract(),
    )
    rt.one_copy_store = rt.qwen4_fixed_m4_compiled_verify = one_copy
    return rt


def _bank(*, checkpoint_budget_bytes: int | None = None) -> SessionBank:
    return SessionBank(max_entries=32, max_bytes=1 << 28, per_session_max_bytes=1 << 28,
                       checkpoint_budget_bytes=checkpoint_budget_bytes)


def _state_for(rt: MTPLXRuntime, bank: SessionBank, *, generation_mode="ar", speculation="off"):
    return SimpleNamespace(
        runtime=rt, backend_descriptor=SimpleNamespace(backend_id="native_mtp", mtp_history_policy=""),
        args=SimpleNamespace(generation_mode=generation_mode, speculation=speculation,
                             preserve_thinking="on", strip_assistant_reasoning_history=False, depth=3),
        lock=Lock(), template_hash=TEMPLATE, draft_head_identity=HEAD_ID,
        sessions=EngineSessionManager(bank=bank), session_bank=bank,
    )


def _v3_env(rt: MTPLXRuntime, bank: SessionBank, *, generation_mode="ar", speculation="off"):
    state = _state_for(rt, bank, generation_mode=generation_mode, speculation=speculation)
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=1 << 30), hooks=None)
    state.v3_scheduler = SimpleNamespace(scheduler=sched)
    return state, sched, server._Qwen4BatchedExecutionDriver(state, rt.model, rt.model)


def _prompt(length: int, *, salt: int = 0) -> list[int]:
    return [(5 * i + 3 + (i // 7) + salt) % 120 + 1 for i in range(length)]


def _cold_ar(model, prompt: list[int]) -> list[int]:
    return list(generate_ar(_runtime(model, one_copy=False), list(prompt),
                            max_tokens=ANSWER_TOKENS, sampler=GREEDY, seed=0, stop_token_ids=set()).tokens)


def _run_solo_ar(
    rt, state, bank, prompt, *, session_id: str, via_mtpk_spec_off: bool = False,
    commit_prompt: bool = True, commit_final: bool = True, template_hash: str = TEMPLATE,
    policy_fingerprint: str = FINGERPRINT, draft_head_identity: str = HEAD_ID, token_callback=None,
):
    common = dict(
        max_tokens=ANSWER_TOKENS, sampler=GREEDY, seed=0, stop_token_ids=set(),
        session_bank=bank, session_id=session_id, session_restore_mode="reference",
        session_template_hash=template_hash, session_draft_head_identity=draft_head_identity,
        session_policy_fingerprint=policy_fingerprint, capture_final_state=True,
        commit_prompt_state_to_bank=commit_prompt, token_callback=token_callback,
    )
    out = (
        generate_mtpk(rt, list(prompt), draft_sampler=GREEDY, speculative_depth=3,
                      mtp_history_policy="committed", speculation_mode="off", **common)
        if via_mtpk_spec_off else generate_ar(rt, list(prompt), **common)
    )
    entry = None
    if commit_final and out.final_state is not None:
        values = server._generation_final_bank_values(
            state, out.final_state, prompt_ids=list(prompt), final_token_ids=list(prompt) + list(out.tokens),
        )
        token_ids = values.pop("token_ids")
        entry = bank.put(
            runtime=rt, token_ids=token_ids, keep_live_ref=True, session_id=session_id,
            template_hash=template_hash, draft_head_identity=draft_head_identity,
            policy_fingerprint=policy_fingerprint, snapshot_epoch=len(token_ids),
            **values, **server._generation_final_bank_metadata(state, out.final_state, token_count=len(token_ids)),
        )
        assert entry is not None
    return out, entry


def _v3_prefill(sched, drv, bank, sid: int, prompt: list[int], owner: str, *, mode=None, commit_final=True):
    slot = sched.submit(V3RequestSpec(
        request_id=f"v3-{sid}", prompt_ids=tuple(prompt), max_tokens=ANSWER_TOKENS, verify_width=1,
        metadata={"session_id": owner, "generation_kwargs": {
            "session_bank": bank, "commit_prompt_prefix_to_bank": True,
            "commit_final_state_to_bank": commit_final, "capture_final_state": True,
            "session_template_hash": TEMPLATE, "session_draft_head_identity": HEAD_ID,
            "session_policy_fingerprint": FINGERPRINT, "generation_mode": mode,
        }},
    ))
    slot.slot_id = sid
    st = Qwen4SlotExecutionState(sid, f"v3-{sid}", len(prompt))
    step = drv.prefill_fn(st, slot, len(prompt), None)
    assert step.done_prefill and step.first_token_emitted
    return slot, st


def test_one_copy_ar_exact_retries_anon_then_named(qwen4_cpu_model):
    """Solo #767 repro: anon -> named exact retries hit 100% under one-copy with MTP head loaded."""
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    assert one_copy_store(rt) is True and one_copy_store_cache(rt.make_cache()) is True
    state, prompt, expected = _state_for(rt, bank), _prompt(96), _cold_ar(qwen4_cpu_model, _prompt(96))
    for owner, hit, mode, prompt_commit in (
        ("anon-s0", False, "cold", True), ("anon-s0", True, "near_prefix_reference_lease", True),
        ("anon-s0", True, "near_prefix_reference_lease", True), ("named-s1", True, "near_prefix_clone", False),
        ("named-s1", True, "near_prefix_reference_lease", True), ("named-s1", True, "near_prefix_reference_lease", True),
    ):
        before = len(rt.model.forwards)
        out, entry = _run_solo_ar(rt, state, bank, prompt, session_id=owner)
        assert list(out.tokens) == expected and entry.mtp_history_policy == "cycle"
        assert entry.boundary_logits is not None and int(entry.boundary_logits[0]) == len(prompt)
        if not hit:
            assert out.stats.cached_tokens == 0 and out.stats.new_prefill_tokens == len(prompt)
        else:
            assert out.stats.session_cache_hit is True and out.stats.cached_tokens == len(prompt)
            assert out.stats.new_prefill_tokens == 0 and out.stats.session_restore_mode == mode
            assert rt.model.forwards[before:] == [1] * ANSWER_TOKENS
            if not prompt_commit:
                assert out.stats.session_prompt_prefix_bank_commit == {}


@pytest.mark.parametrize("via_mtpk_spec_off", [False, True], ids=["ar_mode", "mtp_spec_off"])
def test_ar_continuation_rewrite_streaming_final_and_real_cancel_retry(qwen4_cpu_model, via_mtpk_spec_off):
    """Continuation, rewritten suffix, streaming final writer, and callback cancel + retry."""
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    state, p1 = _state_for(rt, bank), _prompt(80)
    out1, _ = _run_solo_ar(rt, state, bank, p1, session_id="agent-s", via_mtpk_spec_off=via_mtpk_spec_off)
    assert out1.stats.cached_tokens == 0

    p2 = [*p1, *out1.tokens, *_prompt(16, salt=5)]
    out2, _ = _run_solo_ar(rt, state, bank, p2, session_id="agent-s", via_mtpk_spec_off=via_mtpk_spec_off)
    assert out2.stats.cached_tokens == len(p1) + len(out1.tokens) and out2.stats.new_prefill_tokens == 16
    assert list(out2.tokens) == _cold_ar(qwen4_cpu_model, p2)

    rewritten = [(int(out2.tokens[0]) % 119) + 2, *out2.tokens[1:]]
    p3 = [*p2, *rewritten, *_prompt(12, salt=9)]
    out3, _ = _run_solo_ar(rt, state, bank, p3, session_id="agent-s", via_mtpk_spec_off=via_mtpk_spec_off, commit_final=False)
    assert out3.stats.cached_tokens == len(p2) and out3.stats.new_prefill_tokens == len(rewritten) + 12
    assert list(out3.tokens) == _cold_ar(qwen4_cpu_model, p3)
    assert server._store_generation_final_history_snapshot(
        state, session_id="agent-s", prompt_ids=p3, messages=[], assistant_content="streamed",
        generated={"tokens": list(out3.tokens), "_final_state": out3.final_state},
        thinking_enabled=False, policy_fingerprint=FINGERPRINT, keep_live_ref=True, prompt_vision_splice=None,
    )["prefix_len"] == len(p3) + len(out3.tokens)

    p4 = [*p3, *out3.tokens, *_prompt(10, salt=13)]
    with pytest.raises(_Cancelled):
        _run_solo_ar(rt, state, bank, p4, session_id="agent-s", via_mtpk_spec_off=via_mtpk_spec_off,
                     commit_final=False, token_callback=_cancel_after(2))
    retried, _ = _run_solo_ar(rt, state, bank, p4, session_id="agent-s", via_mtpk_spec_off=via_mtpk_spec_off)
    assert retried.stats.cached_tokens == len(p4) and retried.stats.new_prefill_tokens == 0
    assert list(retried.tokens) == _cold_ar(qwen4_cpu_model, p4)


def test_safe_misses_shifted_token_budget_zero_and_wrong_metadata(qwen4_cpu_model):
    """Shifted tokens, zero budget, wrong metadata, and mismatched prefix never alias."""
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    state, base = _state_for(rt, bank), _prompt(96)
    out_base, _ = _run_solo_ar(rt, state, bank, base, session_id="owner-a")

    shifted0 = [(base[0] % 119) + 2, *base[1:]]
    out_s0, _ = _run_solo_ar(rt, state, bank, shifted0, session_id="o-s0", commit_prompt=False, commit_final=False)
    assert out_s0.stats.cached_tokens == 0 and list(out_s0.tokens) == _cold_ar(qwen4_cpu_model, shifted0)
    shifted_mid = [*base[:50], (base[50] % 119) + 2, *base[51:]]
    out_sm, _ = _run_solo_ar(rt, state, bank, shifted_mid, session_id="o-sm", commit_prompt=False, commit_final=False)
    assert out_sm.stats.cached_tokens <= 50 and list(out_sm.tokens) == _cold_ar(qwen4_cpu_model, shifted_mid)
    for kw in ({"template_hash": "bad"}, {"policy_fingerprint": "bad"}, {"draft_head_identity": "bad"}):
        assert _run_solo_ar(rt, state, bank, base, session_id="o-bad", commit_prompt=False, commit_final=False, **kw)[0].stats.cached_tokens == 0

    mismatched = server._generation_final_bank_values(state, out_base.final_state, prompt_ids=shifted0, final_token_ids=[*base, *out_base.tokens])
    assert "boundary_logits" not in mismatched and "gdn_boundaries" not in mismatched

    zero_bank = _bank(checkpoint_budget_bytes=0)
    zero_state = _state_for(rt, zero_bank)
    z0, ze0 = _run_solo_ar(rt, zero_state, zero_bank, base, session_id="budget-0")
    assert not ze0.gdn_boundaries and ze0.boundary_logits is None
    z1, _ = _run_solo_ar(rt, zero_state, zero_bank, base, session_id="budget-0")
    assert z1.stats.cached_tokens == 0 and list(z1.tokens) == list(z0.tokens)


@pytest.mark.parametrize("server_mode,server_spec", [("ar", "auto"), ("mtp", "off")], ids=["ar_mode", "mtp_spec_off"])
def test_solo_overlap_solo_ar_and_one_copy_exact_replacement(qwen4_cpu_model, server_mode, server_spec):
    """Solo AR -> V3 overlap -> Solo AR preserves suffix-only reads and exact-hit replacement
    boundary logits under one-copy with no alternative prompt entry left in the bank."""
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    state, sched, driver = _v3_env(rt, bank, generation_mode=server_mode, speculation=server_spec)
    assert driver._has_mtp() is False
    req_mode = "mtp" if server_spec == "off" else None

    def _v3_run(sc, drv, bnk, specs, *, commit_final=True):
        pairs = [_v3_prefill(sc, drv, bnk, sid, p, o, mode=req_mode, commit_final=commit_final) for sid, p, o in specs]
        for _ in range(ANSWER_TOKENS - 1):
            slots_t, states_t = tuple(s for s, _ in pairs), tuple(st for _, st in pairs)
            for slot, res in zip(slots_t, drv.batched_decode_fn(states_t, SimpleNamespace(slots=slots_t), (None,) * len(pairs))):
                slot.emitted_tokens.extend(res.emitted_token_ids)
                slot.tokens_generated += res.generated_tokens
                if res.finished:
                    slot.stop_reason = res.stop_reason
        return pairs

    # 1. Extending overlap: Solo AR -> V3 cohort (anon + named) -> return-to-Solo AR under one-copy.
    p_a0, p_b0 = _prompt(84, salt=1), _prompt(80, salt=7)
    solo_a0, _ = _run_solo_ar(rt, state, bank, p_a0, session_id="anon-o0")
    solo_b0, _ = _run_solo_ar(rt, state, bank, p_b0, session_id="named-o1")
    p_a1, p_b1 = [*p_a0, *solo_a0.tokens, *_prompt(10, salt=15)], [*p_b0, *solo_b0.tokens, *_prompt(12, salt=19)]
    before = len(rt.model.forwards)
    (slot_a, st_a), (slot_b, st_b) = _v3_run(sched, driver, bank, [(1, p_a1, "anon-o0"), (2, p_b1, "named-o1")])
    assert rt.model.forwards[before : before + 2] == [10, 12]
    assert slot_a.prefix_restored_tokens == len(p_a0) + len(solo_a0.tokens) and slot_b.prefix_restored_tokens == len(p_b0) + len(solo_b0.tokens)
    assert driver._session_bank_identity(slot_a)["mtp_history_policy"] == "cycle" and driver._session_bank_identity(slot_b)["mtp_history_policy"] == "cycle"
    assert slot_a.metadata.get("qwen4_drafted_tokens", 0) == 0 and slot_b.metadata.get("qwen4_drafted_tokens", 0) == 0
    assert list(slot_a.emitted_tokens) == _cold_ar(qwen4_cpu_model, p_a1) and list(slot_b.emitted_tokens) == _cold_ar(qwen4_cpu_model, p_b1)
    driver.free_slot_state_fn(st_a)
    driver.free_slot_state_fn(st_b)
    for owner, prev_p, prev_ans, salt in (("anon-o0", p_a1, slot_a.emitted_tokens, 21), ("named-o1", p_b1, slot_b.emitted_tokens, 23)):
        p_next = [*prev_p, *prev_ans, *_prompt(8, salt=salt)]
        solo_next, _ = _run_solo_ar(rt, state, bank, p_next, session_id=owner)
        assert solo_next.stats.cached_tokens == len(prev_p) + len(prev_ans) and solo_next.stats.new_prefill_tokens == 8
        assert list(solo_next.tokens) == _cold_ar(qwen4_cpu_model, p_next)

    # 2. Exact V3 AR hit replacing a one-copy prompt lease with ZERO alternative prompt entry left.
    p_ex, exp_ex = _prompt(96, salt=31), _cold_ar(qwen4_cpu_model, _prompt(96, salt=31))
    for idx, (commit_final, zero_budget) in enumerate(((True, False), (False, False), (True, True))):
        rt_e, bank_e = _runtime(qwen4_cpu_model), _bank()
        st_e, sc_e, drv_e = _v3_env(rt_e, bank_e, generation_mode=server_mode, speculation=server_spec)
        with pytest.raises(_Cancelled):
            _run_solo_ar(rt_e, st_e, bank_e, p_ex, session_id="ex-owner", commit_final=False, token_callback=_cancel_after(2))
        assert len(bank_e) == 1
        (slot_ex, ex_st), = _v3_run(sc_e, drv_e, bank_e, [(10 + idx, p_ex, "ex-owner")], commit_final=commit_final)
        assert slot_ex.prefix_restored_tokens == len(p_ex) and list(slot_ex.emitted_tokens) == exp_ex
        assert ex_st.extra.get("prompt_boundary_logits") is not None and ex_st.extra["prompt_boundary_logits"].ndim == 2
        if zero_budget:
            bank_e.checkpoint_budget_bytes = 0
        drv_e.free_slot_state_fn(ex_st)
        if not commit_final:
            assert server._store_generation_final_history_snapshot(
                st_e, session_id="ex-owner", prompt_ids=p_ex, messages=[], assistant_content="ok",
                generated={"tokens": list(slot_ex.emitted_tokens), "_final_state": slot_ex.metadata["_final_state"]},
                thinking_enabled=False, policy_fingerprint=FINGERPRINT, keep_live_ref=True, prompt_vision_splice=None,
            )["stored"] is True
        assert len(bank_e) == 1
        rep = next(iter(bank_e._entries.values()))
        assert rep.prefix_len == len(p_ex) + ANSWER_TOKENS and rep.mtp_history_policy == "cycle"
        if zero_budget:
            assert not rep.gdn_boundaries and rep.boundary_logits is None
        else:
            assert any(int(r[0]) == len(p_ex) for r in rep.gdn_boundaries)
            assert rep.boundary_logits is not None and int(rep.boundary_logits[0]) == len(p_ex)
            solo_back, _ = _run_solo_ar(rt_e, st_e, bank_e, p_ex, session_id="ex-owner")
            assert solo_back.stats.cached_tokens == len(p_ex) and solo_back.stats.new_prefill_tokens == 0 and list(solo_back.tokens) == exp_ex
        assert rt_e.model.mtp_cache_allocs == 0
    assert rt.model.mtp_cache_allocs == 0


def test_v3_mixed_lane_joint_decode_and_wrong_media_control(qwen4_cpu_model):
    """Joint AR + MTP decode keeps AR cycle/trunk-only (zero drafts, zero decode MTP history),
    preserves MTP peer history, honors AR-default MTP override, and rejects changed image keys."""
    rt, bank = _runtime(qwen4_cpu_model, allow_mtp_history=True), _bank()
    _, sched, driver = _v3_env(rt, bank, generation_mode="mtp", speculation="auto")
    p_m, p_a = _prompt(24, salt=3), _prompt(24, salt=9)
    mtp_slot, mtp_st = _v3_prefill(sched, driver, bank, 1, p_m, "mtp-owner", mode=None)
    ar_slot, ar_st = _v3_prefill(sched, driver, bank, 2, p_a, "ar-owner", mode="ar")
    assert driver._session_bank_identity(mtp_slot)["mtp_history_policy"] == "committed"
    assert driver._session_bank_identity(ar_slot)["mtp_history_policy"] == "cycle"
    assert driver._has_mtp(mtp_slot) is True and driver._has_mtp(ar_slot) is False

    mtp_cache_obj = driver._slot_single_mtp_caches[1]
    mtp_off_before = mtp_cache_obj[0].offset
    rt.model.history_caches.clear()
    res_m, res_a = driver.batched_decode_fn((mtp_st, ar_st), SimpleNamespace(slots=(mtp_slot, ar_slot)), (None, None))
    assert res_m.generated_tokens == 1 and res_a.generated_tokens == 1
    assert driver._active_mtp_cache is None and 2 not in driver._slot_single_mtp_caches
    assert rt.model.history_caches == [mtp_cache_obj] and mtp_cache_obj[0].offset == mtp_off_before + 1
    assert ar_slot.metadata.get("qwen4_drafted_tokens", 0) == 0

    ar_slot.emitted_tokens.extend(res_a.emitted_token_ids)
    mtp_slot.emitted_tokens.extend(res_m.emitted_token_ids)
    driver.free_slot_state_fn(ar_st)
    ar_entry = bank.longest_prefix(list(p_a) + list(ar_slot.emitted_tokens))
    assert ar_entry is not None and ar_entry.mtp_history_policy == "cycle" and ar_entry.mtp_history_snapshot is None
    driver.free_slot_state_fn(mtp_st)
    mtp_entry = bank.longest_prefix(list(p_m) + list(mtp_slot.emitted_tokens))
    assert mtp_entry is not None and mtp_entry.mtp_history_policy == "committed" and mtp_entry.mtp_history_snapshot is not None

    _, _, drv_ar = _v3_env(rt, bank, generation_mode="ar", speculation="auto")
    explicit_mtp = SimpleNamespace(slot_id=9, metadata={"session_id": "m9", "generation_kwargs": {"generation_mode": "mtp"}})
    assert drv_ar._has_mtp() is False and drv_ar._has_mtp(ar_slot) is False and drv_ar._has_mtp(explicit_mtp) is True
    assert drv_ar._session_bank_identity(explicit_mtp)["mtp_history_policy"] == "committed"

    with _stream(image=True) as (v_drv, _v_bank, v_prefill, v_ids, v_splice):
        _, v_st = v_prefill(1, v_ids, vision=v_splice, owner="mtp-owner")
        v_drv.free_slot_state_fn(v_st)
        assert v_prefill(3, v_ids, vision=_images(v_ids, (99,)), owner="mtp-owner")[0].prefix_restored_tokens == 0


@pytest.mark.parametrize("server_mode,server_spec,req_mode,env_spec,expect_lane,expect_policy,expect_vw", [
    ("ar", "auto", None, None, "ar", "cycle", 1), ("mtp", "off", None, None, "ar", "cycle", 1),
    ("mtp", "off", "mtp", None, "ar", "cycle", 1), ("mtp", "auto", None, "off", "ar", "cycle", 1),
    ("mtp", "auto", "ar", None, "ar", "cycle", 1), ("ar", "auto", "mtp", None, "mtp", "committed", 4),
    ("mtp", "auto", None, None, "mtp", "committed", 4),
])
def test_server_mode_matrix_admission_v3_and_retokenized_postcommit(
    monkeypatch, server_mode, server_spec, req_mode, env_spec, expect_lane, expect_policy, expect_vw
):
    """Single lane resolution governs HTTP mode, solo admission, V3 verify_width, and postcommit."""
    monkeypatch.delenv("MTPLX_MTP_HISTORY_POLICY", raising=False)
    monkeypatch.delenv("MTPLX_SPECULATION_MODE", raising=False) if env_spec is None else monkeypatch.setenv("MTPLX_SPECULATION_MODE", env_spec)

    def _cfg(*a, **k):
        s = _fake_streaming_session_state(*a, **k)
        s.args.generation_mode, s.args.speculation = server_mode, server_spec
        return s

    st = _cfg()
    assert server._request_generation_mode_for_generation(st, SimpleNamespace(generation_mode=req_mode)) == expect_lane
    assert server._lane_bank_history_policy(st, req_mode) == expect_policy
    with pytest.raises(HTTPException):
        server._request_generation_mode_for_generation(
            SimpleNamespace(args=SimpleNamespace(generation_mode="ar", speculation="off"), runtime=SimpleNamespace(mtp_enabled=False)),
            SimpleNamespace(generation_mode="mtp"),
        )

    monkeypatch.setattr("tests.test_ar_prompt_state_commit._fake_streaming_session_state", _cfg)
    calls = _served(monkeypatch, req_mode if req_mode is not None else server_mode)
    assert calls["admission"]["restore_identity"]["mtp_history_policy"] == expect_policy and expect_lane in calls

    submitted = []
    done_slot = SimpleNamespace(
        slot_id=1, phase=None, stop_reason=None, emitted_tokens=[7], tokens_generated=1,
        prefix_matched_tokens=0, prefix_restored_tokens=0, decode_rounds_run=0, prefill_chunks_run=1,
        admission_waits=0, reserved_tokens=0, accepted_draft_tokens=0, admitted_s=0.0, first_token_s=0.0,
        finished_s=0.0, submitted_s=0.0, metadata={"generated": {"text": "ok", "tokens": [7], "stats": {}}},
    )
    fut = SimpleNamespace(result=lambda timeout=None: done_slot, done=lambda: True)
    v3_state = _cfg()
    v3_state.v3_scheduler = SimpleNamespace(
        model_scheduler=SimpleNamespace(submit_foreground=lambda *a, **k: None),
        submit_request=lambda spec: (submitted.append(spec), fut)[1],
    )
    server._run_v3_scheduler_generation_dispatched(
        v3_state, [1, 2, 3], response_id="req-v3", kwargs={"generation_mode": req_mode, "max_tokens": 4, "depth": 3},
    )
    assert len(submitted) == 1 and submitted[0].verify_width == expect_vw
    assert submitted[0].metadata["generation_kwargs"]["generation_mode"] == expect_lane

    captured_policy: list[str] = []
    monkeypatch.setattr(
        server, "restore_or_prefill_prompt_state",
        lambda _rt, _ids, **kw: (captured_policy.append(kw["mtp_history_policy"]), SimpleNamespace(
            trunk_cache=[], logits=mx.zeros((1, 4)), hidden=mx.zeros((1, 4)),
            committed_mtp_cache=None, restore_mode="cold", prefix_len=0, suffix_tokens=3, gdn_boundaries=(),
        ))[1],
    )
    monkeypatch.setattr(server, "_history_ids_for_postcommit", lambda *a, **k: ([1, 2, 3], None))
    monkeypatch.setattr(server, "one_copy_store", lambda _rt: False)
    retok_state = _cfg()
    retok_state.sessions.bank = SimpleNamespace(
        put=lambda **kw: SimpleNamespace(prefix_len=len(kw["token_ids"]), nbytes=0, held_nbytes=0, token_hash="h"),
        per_session_max_bytes=1 << 26,
    )
    server._store_retokenized_history_snapshot(
        retok_state, session_id="s-retok", messages=[], assistant_content="ok",
        thinking_enabled=False, policy_fingerprint=FINGERPRINT, generation_mode=req_mode,
    )
    assert captured_policy == [expect_policy]
