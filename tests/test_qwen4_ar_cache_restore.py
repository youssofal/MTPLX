"""Focused CPU regressions for Qwen4 AR session-bank identity and restore (#767).

Device selection is scoped to this suite. Reuses the real
tiny Qwen4 TextModel, SessionBank, Qwen4 V3 driver, cancellation callback, and
server admission spy from existing suites.
"""

from __future__ import annotations

from functools import wraps
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import mlx.core as mx

import pytest
from fastapi import HTTPException

from tests.prompt_doubles import read_in_one_go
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

    def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
        return read_in_one_go(self, x, cache, input_embeddings)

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
        begin_foreground=lambda: None, end_foreground=lambda: None,
    )


def _v3_env(rt: MTPLXRuntime, bank: SessionBank, *, generation_mode="ar", speculation="off"):
    state = _state_for(rt, bank, generation_mode=generation_mode, speculation=speculation)
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=4, total_kv_budget_bytes=1 << 30), hooks=None)
    state.v3_scheduler = SimpleNamespace(scheduler=sched)
    return state, sched, server._Qwen4BatchedExecutionDriver(state, rt.model, rt.model)


def _prompt(length: int, *, salt: int = 0) -> list[int]:
    return [(5 * i + 3 + (i // 7) + salt) % 120 + 1 for i in range(length)]


def _cold_ar(model, prompt: list[int], *, max_tokens: int = ANSWER_TOKENS) -> list[int]:
    return list(generate_ar(_runtime(model, one_copy=False), list(prompt),
                            max_tokens=max_tokens, sampler=GREEDY, seed=0, stop_token_ids=set()).tokens)


def _run_solo_ar(
    rt, state, bank, prompt, *, session_id: str, via_mtpk_spec_off: bool = False,
    commit_prompt: bool = True, commit_final: bool = True, template_hash: str = TEMPLATE,
    policy_fingerprint: str = FINGERPRINT, draft_head_identity: str = HEAD_ID, token_callback=None,
    max_tokens: int = ANSWER_TOKENS,
):
    common = dict(
        max_tokens=max_tokens, sampler=GREEDY, seed=0, stop_token_ids=set(),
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


def _v3_prefill(
    sched, drv, bank, sid: int, prompt: list[int], owner: str, *, mode=None, commit_final=True,
    commit_prompt: bool = True, max_tokens: int = ANSWER_TOKENS, template_hash: str = TEMPLATE,
    policy_fingerprint: str = FINGERPRINT, draft_head_identity: str = HEAD_ID, vision_splice=None,
):
    slot = sched.submit(V3RequestSpec(
        request_id=f"v3-{sid}", prompt_ids=tuple(prompt), max_tokens=max_tokens, verify_width=1,
        has_image_history=vision_splice is not None,
        metadata={"session_id": owner, "generation_kwargs": {
            "session_bank": bank, "commit_prompt_prefix_to_bank": commit_prompt,
            "commit_final_state_to_bank": commit_final, "capture_final_state": True,
            "session_template_hash": template_hash, "session_draft_head_identity": draft_head_identity,
            "session_policy_fingerprint": policy_fingerprint, "generation_mode": mode,
            "vision_splice": vision_splice,
        }},
    ))
    slot.slot_id = sid
    st = Qwen4SlotExecutionState(sid, f"v3-{sid}", len(prompt))
    step = drv.prefill_fn(st, slot, len(prompt), None)
    assert step.done_prefill and step.first_token_emitted
    return slot, st


def _v3_decode(drv, pairs, steps: int) -> None:
    slots_t, states_t = tuple(s for s, _ in pairs), tuple(st for _, st in pairs)
    for _ in range(max(0, steps)):
        for slot, res in zip(slots_t, drv.batched_decode_fn(states_t, SimpleNamespace(slots=slots_t), (None,) * len(pairs))):
            slot.emitted_tokens.extend(res.emitted_token_ids)
            slot.tokens_generated += res.generated_tokens
            if res.finished:
                slot.stop_reason = res.stop_reason


def _run_retok(state, monkeypatch, owner: str, hist: list[int], *, mode=None) -> dict:
    monkeypatch.setattr(server, "_history_ids_for_postcommit", lambda *_a, _h=hist, **_k: (_h, None))
    return server._store_retokenized_history_snapshot(
        state, session_id=owner, messages=[], assistant_content="ok",
        thinking_enabled=False, policy_fingerprint=FINGERPRINT, keep_live_ref=True, generation_mode=mode,
    )


def _spy(monkeypatch, obj, attr: str) -> list[int]:
    calls = [0]
    orig = getattr(obj, attr)

    @wraps(orig)
    def _wrapped(*a, **k):
        calls[0] += 1
        return orig(*a, **k)

    monkeypatch.setattr(obj, attr, _wrapped)
    return calls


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
        _v3_decode(drv, pairs, ANSWER_TOKENS - 1)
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
        # An answer's last word is read with the next turn.
        assert solo_next.stats.cached_tokens == len(prev_p) + len(prev_ans) - 1
        assert solo_next.stats.new_prefill_tokens == 8 + 1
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
        rep = bank_e.longest_prefix([*p_ex, *exp_ex])
        assert rep.prefix_len == len(p_ex) + ANSWER_TOKENS - 1 and rep.mtp_history_policy == "cycle"  # its last word waits
        if zero_budget:
            # Without a checkpoint budget the answer's entry cannot serve the prompt again, so the prompt's stays.
            assert sorted(e.prefix_len for e in bank_e._entries.values()) == [len(p_ex), rep.prefix_len]
            assert not rep.gdn_boundaries and rep.boundary_logits is None
        else:
            assert len(bank_e) == 1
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


@pytest.mark.parametrize("server_mode,server_spec", [("ar", "auto"), ("mtp", "off")], ids=["ar_mode", "mtp_spec_off"])
@pytest.mark.parametrize(
    "commit_final,v3_ans,run_retok",
    [(True, 2, True), (True, 3, True), (True, 2, False), (True, 1, True), (False, 2, False)],
    ids=["direct_shorter_retok", "direct_same_len_retok", "direct_shorter_no_retok", "direct_one_tok_short_answer", "deferred_shorter"],
)
def test_v3_ar_overlap_exact_repeat_preserves_solo_return_and_checkpoints(
    qwen4_cpu_model, monkeypatch, server_mode, server_spec, commit_final, v3_ans, run_retok
):
    """Solo AR (3-tok) -> concurrent V3 AR exact repeat (short/same answer, direct or deferred,
    with or without retokenized re-put) -> Solo AR exact return hits 100% with zero cold prefill."""
    solo_ans = 3
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    state, sched, driver = _v3_env(rt, bank, generation_mode=server_mode, speculation=server_spec)
    req_mode = "mtp" if server_spec == "off" else None
    p_a, p_b = _prompt(96, salt=41), _prompt(88, salt=67)
    exp_a, exp_b = _cold_ar(qwen4_cpu_model, p_a, max_tokens=solo_ans), _cold_ar(qwen4_cpu_model, p_b, max_tokens=solo_ans)
    assert len(exp_a) == solo_ans and len(exp_b) == solo_ans and exp_a != exp_b

    solo_a0, e_a = _run_solo_ar(rt, state, bank, p_a, session_id="anon-ov-a", max_tokens=solo_ans)
    solo_b0, e_b = _run_solo_ar(rt, state, bank, p_b, session_id="named-ov-b", max_tokens=solo_ans)
    assert list(solo_a0.tokens) == exp_a and list(solo_b0.tokens) == exp_b and e_a.live_ref_only and e_b.live_ref_only
    orig_anchors_a, orig_anchors_b = sorted(int(r[0]) for r in e_a.gdn_boundaries), sorted(int(r[0]) for r in e_b.gdn_boundaries)
    assert len(p_a) in orig_anchors_a and len(orig_anchors_a) >= 2 and len(p_b) in orig_anchors_b and len(orig_anchors_b) >= 2

    before = len(rt.model.forwards)
    slot_a, st_a = _v3_prefill(sched, driver, bank, 1, p_a, "anon-ov-a", mode=req_mode, commit_final=commit_final, max_tokens=v3_ans)
    slot_b, st_b = _v3_prefill(sched, driver, bank, 2, p_b, "named-ov-b", mode=req_mode, commit_final=commit_final, max_tokens=v3_ans)
    assert len(rt.model.forwards) == before
    for slot, prompt, entry in ((slot_a, p_a, e_a), (slot_b, p_b, e_b)):
        assert slot.prefix_restored_tokens == len(prompt) and slot.metadata["session_cache_hit"] is True
        assert slot.metadata["session_restore_mode"] == "near_prefix_clone"
        assert driver._cache_offset(entry.cache_ref) == len(prompt) + solo_ans

    _v3_decode(driver, ((slot_a, st_a), (slot_b, st_b)), v3_ans - 1)
    assert list(slot_a.emitted_tokens) == exp_a[:v3_ans] and list(slot_b.emitted_tokens) == exp_b[:v3_ans]
    assert rt.model.mtp_cache_allocs == 0

    for slot, st, prompt, owner in ((slot_a, st_a, p_a, "anon-ov-a"), (slot_b, st_b, p_b, "named-ov-b")):
        unread = 1  # an answer's last word is read with the next turn
        driver.free_slot_state_fn(st)
        if not commit_final:
            res = server._store_generation_final_history_snapshot(
                state, session_id=owner, prompt_ids=prompt, messages=[], assistant_content="ok",
                generated={"tokens": list(slot.emitted_tokens), "_final_state": slot.metadata["_final_state"]},
                thinking_enabled=False, policy_fingerprint=FINGERPRINT, keep_live_ref=True, prompt_vision_splice=None,
            )
            assert res["stored"] is True and res["prefix_len"] == len(prompt) + v3_ans - unread
        elif run_retok:
            hist = [*prompt, *slot.emitted_tokens]
            retok = _run_retok(state, monkeypatch, owner, hist, mode=req_mode)
            assert retok["stored"] is True and retok["cache_hit"] is True
            assert retok["cached_tokens"] == len(hist) - unread and retok["suffix_tokens"] == unread

    for prompt, orig_anchors in ((p_a, orig_anchors_a), (p_b, orig_anchors_b)):
        stored = [e for e in bank._entries.values() if len(e.token_ids) > len(prompt) and e.token_ids[:len(prompt)] == tuple(prompt)]
        # A history that is read again is one word longer than what the slot saved when it left.
        assert len(stored) == 1 + (commit_final and run_retok and v3_ans > 1)
        for entry in stored:
            kept_anchors = sorted(int(r[0]) for r in entry.gdn_boundaries)
            assert len(prompt) in kept_anchors and orig_anchors[0] in kept_anchors
            assert entry.boundary_logits is not None and int(entry.boundary_logits[0]) == len(prompt)

    for owner, prompt, expected in (("anon-ov-a", p_a, exp_a), ("named-ov-b", p_b, exp_b)):
        fwds_before = len(rt.model.forwards)
        back, _ = _run_solo_ar(rt, state, bank, prompt, session_id=owner, max_tokens=solo_ans)
        assert back.stats.session_cache_hit is True and back.stats.cached_tokens == len(prompt) and back.stats.new_prefill_tokens == 0
        assert rt.model.forwards[fwds_before:] == [1] * solo_ans and list(back.tokens) == expected


def test_retokenized_extension_and_consumed_lease_handoff_preserve_boundary_logits(qwen4_cpu_model, monkeypatch):
    """Retokenized +1 extension, consumed-lease handoff, wrong-owner isolation, and long-suffix retok."""
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    state, sched, driver = _v3_env(rt, bank, generation_mode="ar", speculation="auto")
    p = _prompt(96, salt=73)
    exp = _cold_ar(qwen4_cpu_model, p, max_tokens=3)
    _run_solo_ar(rt, state, bank, p, session_id="ext-s", max_tokens=3)

    # 1. Direct V3 commit of 2-tok answer followed by +1-token retokenized extension.
    slot, st = _v3_prefill(sched, driver, bank, 1, p, "ext-s", commit_final=True, max_tokens=2)
    _v3_decode(driver, ((slot, st),), 1)
    driver.free_slot_state_fn(st)
    ext_hist = [*p, *slot.emitted_tokens, 7]
    retok = _run_retok(state, monkeypatch, "ext-s", ext_hist)
    assert retok["stored"] is True and retok["prefix_len"] == len(ext_hist)
    ext_entry = bank._entries[tuple(ext_hist)]
    assert ext_entry.live_ref_only is True and ext_entry.boundary_logits is not None and int(ext_entry.boundary_logits[0]) == len(p)

    # Second concurrent V3 repeat hits the retokenized lease cleanly, then solo returns 100%.
    sl2, _ = _v3_prefill(sched, driver, bank, 2, p, "ext-s", commit_final=True, max_tokens=2)
    assert sl2.prefix_restored_tokens == len(p) and sl2.metadata["session_restore_mode"] == "near_prefix_clone"
    driver.release_slot(2)
    back, _ = _run_solo_ar(rt, state, bank, p, session_id="ext-s", max_tokens=3)
    assert back.stats.cached_tokens == len(p) and back.stats.new_prefill_tokens == 0 and list(back.tokens) == exp

    # 2. Consumed longer lease handoff: retokenized shorter history consumes 99-tok lease at 96 -> puts 98-tok lease.
    rt2, bank2 = _runtime(qwen4_cpu_model), _bank()
    state2 = _state_for(rt2, bank2, generation_mode="ar", speculation="auto")
    _, e_orig = _run_solo_ar(rt2, state2, bank2, p, session_id="lease-s", max_tokens=3)
    short_hist = [*p, *exp[:2]]
    # Wrong-owner retokenized commit clones without consuming lease-s's live cache_ref.
    retok_other = _run_retok(state2, monkeypatch, "other-owner", short_hist)
    assert retok_other["stored"] is True and e_orig.cache_ref is not None
    assert bank2._entries[tuple(short_hist)].boundary_logits is not None
    bank2._entries.pop(tuple(short_hist), None)

    retok2 = _run_retok(state2, monkeypatch, "lease-s", short_hist)
    assert retok2["stored"] is True and len(bank2) == 1
    lease_entry = bank2._entries[tuple(short_hist)]
    assert lease_entry.live_ref_only is True and lease_entry.boundary_logits is not None and int(lease_entry.boundary_logits[0]) == len(p)
    back2, _ = _run_solo_ar(rt2, state2, bank2, p, session_id="lease-s", max_tokens=3)
    assert back2.stats.cached_tokens == len(p) and back2.stats.new_prefill_tokens == 0 and list(back2.tokens) == exp

    # 3. Long-suffix retokenization (>= store_on_prefill min_suffix=64) preserves boundary_logits too.
    long_retok_hist = [*p, *_prompt(70, salt=151)]
    retok_long = _run_retok(state2, monkeypatch, "lease-s", long_retok_hist)
    assert retok_long["stored"] is True and retok_long["cached_tokens"] == len(p) and retok_long["suffix_tokens"] == 70
    long_entry = bank2._entries[tuple(long_retok_hist)]
    assert long_entry.boundary_logits is not None and int(long_entry.boundary_logits[0]) == len(p)
    back3, _ = _run_solo_ar(rt2, state2, bank2, p, session_id="lease-s", max_tokens=3)
    assert back3.stats.cached_tokens == len(p) and back3.stats.new_prefill_tokens == 0 and list(back3.tokens) == exp


def test_v3_ar_exact_retry_rules_exact_wins_live_ref_ram_only_vision_and_zero_mtp_cost(qwen4_cpu_model, monkeypatch):
    """Exact-boundary RAM AR retry honors bank rules, expiry, exact-warm precedence,
    live-ref/RAM-only gates, multi-entry fallback, isolation, vision, zero SSD/MTP cost."""
    long_ans = 12
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    state, sched, driver = _v3_env(rt, bank, generation_mode="ar", speculation="auto")
    near_calls = _spy(monkeypatch, bank, "near_prefix_candidates")
    prefix_restore_calls = _spy(monkeypatch, bank, "restore_entry_prefix_cache")
    cold_reads = [0]
    bank.cold_tier = SimpleNamespace(
        get_best_prefix=lambda *a, **k: (cold_reads.__setitem__(0, cold_reads[0] + 1), None)[1],
        get_near_prefix=lambda *a, **k: (cold_reads.__setitem__(0, cold_reads[0] + 1), None)[1],
        put_entry=lambda *a, **k: None,
    )
    id_kw = dict(
        runtime=rt, model_path=str(rt.model_path), mtp_enabled=bool(rt.mtp_enabled),
        hidden_variant="post_norm", template_hash=TEMPLATE, mtp_history_policy="cycle",
        draft_head_identity=HEAD_ID, policy_fingerprint=FINGERPRINT,
        require_mtp_history=False, require_no_mtp_history=True,
    )
    p = _prompt(96, salt=53)
    exp = _cold_ar(qwen4_cpu_model, p, max_tokens=long_ans)

    # 1. Cold prompt: zero near_prefix_candidates, zero prefix clone, zero SSD.
    assert bank.exact_boundary_ram_candidate(_prompt(72, salt=83), **id_kw) is None
    assert cold_reads[0] == 0 and near_calls[0] == 0
    cold_slot, _ = _v3_prefill(sched, driver, bank, 1, _prompt(72, salt=83), "cold-s", commit_final=False)
    assert cold_slot.prefix_restored_tokens == 0 and near_calls[0] == 0 and prefix_restore_calls[0] == 0
    driver.release_slot(1)

    solo, entry = _run_solo_ar(rt, state, bank, p, session_id="iso-owner", max_tokens=long_ans)
    assert list(solo.tokens) == exp and entry.prefix_len == len(p) + long_ans
    near_calls[0] = prefix_restore_calls[0] = cold_reads[0] = 0

    # 2. Extending turn: exact bank.restore handles it; zero near_prefix_candidates or prefix clone.
    p_ext = [*p, *exp, *_prompt(10, salt=91)]
    ext_slot, _ = _v3_prefill(sched, driver, bank, 2, p_ext, "iso-owner", commit_prompt=False, commit_final=False)
    assert ext_slot.prefix_restored_tokens == len(p) + long_ans
    assert near_calls[0] == 0 and prefix_restore_calls[0] == 0 and cold_reads[0] == 0
    driver.release_slot(2)

    # 3. A changed token (start, middle, end): what came before it may be reused, nothing after it, and
    # the answer is a cold read's. Mismatched metadata: nothing is reused.
    for sid, bad_p, shared, kw in (
        (3, [(p[0] % 119) + 2, *p[1:]], 0, {}), (4, [*p[:48], (p[48] % 119) + 2, *p[49:]], 48, {}),
        (5, [*p[:-1], (p[-1] % 119) + 2], len(p) - 1, {}), (6, p, 0, {"template_hash": "other-tpl"}),
        (7, p, 0, {"policy_fingerprint": "other-pol"}), (8, p, 0, {"draft_head_identity": "other-head"}),
    ):
        sl, _ = _v3_prefill(sched, driver, bank, sid, bad_p, "iso-bad", commit_prompt=False, commit_final=False, **kw)
        assert sl.prefix_restored_tokens <= shared
        assert list(sl.emitted_tokens) == _cold_ar(qwen4_cpu_model, bad_p, max_tokens=1)
        driver.release_slot(sid)
    near_calls[0] = prefix_restore_calls[0] = 0

    # 4. Corrupt/missing/wrong-position boundary_logits: the prompt goes on below its end, and the answer is
    # a cold read's. An expired entry is no candidate.
    orig_bl, orig_access = entry.boundary_logits, entry.last_access_s
    for sid, bad_bl in ((9, None), (10, (len(p), None)), (11, (len(p) - 1, orig_bl[1]))):
        entry.boundary_logits = bad_bl
        sl, _ = _v3_prefill(sched, driver, bank, sid, p, "iso-owner", commit_prompt=False, commit_final=False)
        assert sl.prefix_restored_tokens < len(p) and list(sl.emitted_tokens) == exp[:1]
        driver.release_slot(sid)
    entry.boundary_logits = orig_bl
    entry.last_access_s = 0.0
    assert bank.exact_boundary_ram_candidate(p, **id_kw) is None
    entry.last_access_s = orig_access

    # 5. RAM-only & live-ref gates: lazy SSD loader is NEVER invoked; untrimmable live ref is skipped.
    saved_bounds = list(entry.gdn_boundaries)
    loader_calls = [0]
    entry.gdn_boundaries, entry.gdn_boundary_positions = [], (len(p),)
    entry.gdn_boundary_loader = lambda _e: (loader_calls.__setitem__(0, loader_calls[0] + 1), saved_bounds)[1]
    assert bank.exact_boundary_ram_candidate(p, **id_kw) is None and loader_calls[0] == 0
    entry.gdn_boundaries, entry.gdn_boundary_loader = saved_bounds, None

    snap_backup = bank.put(
        runtime=rt, token_ids=[*p, *exp[:-1]], cache=rt.make_cache(), logits=orig_bl[1], hidden=None,
        hidden_variant="post_norm", keep_live_ref=False, session_id="snap-backup",
        template_hash=TEMPLATE, mtp_history_policy="cycle", draft_head_identity=HEAD_ID,
        policy_fingerprint=FINGERPRINT, gdn_boundaries=list(saved_bounds),
        boundary_logits=orig_bl, snapshot_epoch=len(p) + long_ans - 1,
    )
    assert snap_backup is not None and not snap_backup.live_ref_only
    snap_backup.last_access_s = entry.last_access_s - 10.0
    assert bank.exact_boundary_ram_candidate(p, **id_kw) is entry
    orig_lease_off = entry.lease_kv_offset
    qsa_layer = next(l for l in entry.cache_ref if hasattr(l, "kv") and hasattr(l.kv, "offset"))
    orig_kv_off = qsa_layer.kv.offset
    qsa_layer.kv.offset = entry.lease_kv_offset = len(p) - 1
    assert bank.exact_boundary_ram_candidate(p, **id_kw) is snap_backup
    qsa_layer.kv.offset, entry.lease_kv_offset = orig_kv_off, orig_lease_off
    bank._entries.pop(snap_backup.token_ids, None)

    # 6. Exact-warm precedence vs longer entry.
    assert bank.exact_boundary_ram_candidate(p, **id_kw) is entry
    exact_entry = bank.put(
        runtime=rt, token_ids=p, cache=rt.make_cache(), logits=orig_bl[1], hidden=None,
        hidden_variant="post_norm", keep_live_ref=False, session_id="exact-w",
        template_hash=TEMPLATE, mtp_history_policy="cycle", draft_head_identity=HEAD_ID,
        policy_fingerprint=FINGERPRINT, snapshot_epoch=len(p),
    )
    assert exact_entry is not None and bank.exact_boundary_ram_candidate(p, **id_kw) is None
    exact_entry.extension_only = True
    assert bank.exact_boundary_ram_candidate(p, **id_kw) is entry
    bank._entries.pop(tuple(p), None)

    # 7. Zero checkpoint budget: solo entry has no boundary/seed -> V3 misses cleanly.
    z_bank = _bank(checkpoint_budget_bytes=0)
    z_state, z_sched, z_drv = _v3_env(rt, z_bank, generation_mode="ar", speculation="auto")
    _run_solo_ar(rt, z_state, z_bank, p, session_id="z-owner", max_tokens=long_ans)
    z_sl, _ = _v3_prefill(z_sched, z_drv, z_bank, 12, p, "z-owner", commit_prompt=False, commit_final=False)
    assert z_sl.prefix_restored_tokens == 0
    z_drv.release_slot(12)

    # 8. Kill switches honored without new knobs.
    for env_key in ("MTPLX_SESSION_NEAR_PREFIX_RESTORE", "MTPLX_SESSION_BLOCK_PREFIX_RESTORE"):
        monkeypatch.setenv(env_key, "0")
        prefix_restore_calls[0] = 0
        off_sl, _ = _v3_prefill(sched, driver, bank, 16, p, "iso-owner", commit_prompt=False, commit_final=False)
        assert off_sl.prefix_restored_tokens == 0 and prefix_restore_calls[0] == 0
        driver.release_slot(16)
        monkeypatch.delenv(env_key, raising=False)

    # 9. History isolation & zero MTP cost: MTP slots never query AR helper or cycle snapshot; committed entries never serve AR.
    rt_m, bank_m = _runtime(qwen4_cpu_model, allow_mtp_history=True), _bank()
    st_m, sc_m, drv_m = _v3_env(rt_m, bank_m, generation_mode="mtp", speculation="auto")
    _run_solo_ar(rt_m, st_m, bank_m, p, session_id="mix-ar", max_tokens=long_ans)
    m_find = _spy(monkeypatch, bank_m, "exact_boundary_ram_candidate")
    m_snap = _spy(monkeypatch, bank_m, "cycle_boundary_logits_snapshot")
    allocs_before = rt_m.model.mtp_cache_allocs
    ar_on_mtp, ar_st = _v3_prefill(sc_m, drv_m, bank_m, 20, p, "mix-ar", mode="ar", commit_prompt=False, commit_final=False)
    assert ar_on_mtp.prefix_restored_tokens == len(p) and rt_m.model.mtp_cache_allocs == allocs_before
    assert "seed_mtp_at" not in ar_st.extra and m_find[0] == 1
    drv_m.release_slot(20)
    mtp_sl, _ = _v3_prefill(sc_m, drv_m, bank_m, 21, p, "mix-mtp", mode=None, commit_prompt=False, commit_final=False)
    assert mtp_sl.prefix_restored_tokens == 0 and m_find[0] == 1
    drv_m.release_slot(21)

    p_c = _prompt(72, salt=107)
    mtp_slot_c, mtp_st_c = _v3_prefill(sc_m, drv_m, bank_m, 22, p_c, "comm-owner", mode=None, commit_prompt=False, commit_final=False)
    c_cache, c_mtp = drv_m._slot_single_caches[22], drv_m._slot_single_mtp_caches[22]
    from mtplx.cache_state import snapshot_untrimmable_cache
    c_anchor = (len(p_c), snapshot_untrimmable_cache(c_cache), mtp_st_c.extra.get("pending_widened"))
    c_bl = mx.zeros((1, 128), dtype=mx.float32)
    drv_m._decode_single_ar_slot_locked(mtp_st_c, mtp_slot_c)
    comm_entry = bank_m.put(
        runtime=rt_m, token_ids=[*p_c, int(mtp_slot_c.emitted_tokens[0])], cache=c_cache,
        mtp_history_cache_ref=c_mtp, logits=c_bl, hidden=mtp_st_c.extra.get("pending_widened"),
        hidden_variant="post_norm", session_id="comm-owner", template_hash=TEMPLATE,
        mtp_history_policy="committed", draft_head_identity=HEAD_ID, policy_fingerprint=FINGERPRINT,
        gdn_boundaries=[c_anchor], boundary_logits=(len(p_c), c_bl), keep_live_ref=False,
    )
    assert comm_entry is not None and comm_entry.mtp_history_policy == "committed"
    drv_m.release_slot(22)
    allocs_before = rt_m.model.mtp_cache_allocs
    ar_vs_comm, _ = _v3_prefill(sc_m, drv_m, bank_m, 23, p_c, "comm-owner", mode="ar", commit_prompt=False, commit_final=False)
    assert ar_vs_comm.prefix_restored_tokens == 0 and rt_m.model.mtp_cache_allocs == allocs_before
    drv_m.release_slot(23)
    # Committed-mode retokenized postcommit never calls cycle_boundary_logits_snapshot.
    _run_retok(st_m, monkeypatch, "comm-owner", [*p_c, int(mtp_slot_c.emitted_tokens[0])])
    assert m_snap[0] == 0

    # 10. Vision isolation: same image pixels hit on longer cycle entry; changed pixels miss cleanly.
    with _stream(image=True) as (v_drv, v_bank, v_prefill, v_ids, v_splice):
        v_drv.state.args.generation_mode, v_drv.state.args.speculation = "ar", "off"
        v0_slot, v0_st = v_prefill(1, v_ids, vision=v_splice, owner="v-owner")
        v_anchor = (len(v_ids), snapshot_untrimmable_cache(v_drv._slot_single_caches[1]), None)
        v_seed = (mx.arange(8) == v_ids[-1]).astype(mx.float32).reshape(1, -1)
        v_drv.model(mx.array([[2, 3, 4, 5, 6, 7, 1, 2, 3]]), cache=v_drv._slot_single_caches[1])  # what its rounds read
        v0_slot.emitted_tokens.extend([3, 4, 5, 6, 7, 1, 2, 3, 4])
        v0_st.extra["committed_tokens"] = [*v_ids, *v0_slot.emitted_tokens[:-1]]
        v0_st.extra["prompt_gdn_boundaries"], v0_st.extra["prompt_boundary_logits"] = (v_anchor,), v_seed
        v_drv.free_slot_state_fn(v0_st)
        stored = server._store_generation_final_history_snapshot(
            v_drv.state, session_id="v-owner", prompt_ids=v_ids, messages=[], assistant_content="v-ans",
            generated={"tokens": list(v0_slot.emitted_tokens), "_final_state": v0_slot.metadata["_final_state"]},
            thinking_enabled=False, policy_fingerprint="policy", keep_live_ref=True, prompt_vision_splice=v_splice,
        )
        assert stored["stored"] is True and stored["prefix_len"] == len(v_ids) + len(v0_slot.emitted_tokens) - 1
        v_pr = _spy(monkeypatch, v_bank, "restore_entry_prefix_cache")
        calls_pre = len(v_drv.model.calls)
        v_hit, _ = v_prefill(2, v_ids, vision=v_splice, owner="v-owner")
        assert v_hit.prefix_restored_tokens == len(v_ids) and len(v_drv.model.calls) == calls_pre and v_pr[0] == 1 and v_hit.emitted_tokens == [2]
        v_drv.release_slot(2)
        v_miss, _ = v_prefill(3, v_ids, vision=_images(v_ids, (99,)), owner="v-owner")
        assert v_miss.prefix_restored_tokens == 0 and v_pr[0] == 1
        v_drv.release_slot(3)


def test_v3_exact_prompt_entry_without_prompt_gdn_still_preserves_solo_ar_return(qwen4_cpu_model):
    """Exact prompt-only hit lacking len(p) in gdn_boundaries still commits a restorable AR return."""
    rt, bank = _runtime(qwen4_cpu_model), _bank()
    state, sched, driver = _v3_env(rt, bank, generation_mode="ar", speculation="off")
    p = _prompt(64, salt=131)

    sl0, _ = _v3_prefill(sched, driver, bank, 1, p, "exact-p", commit_prompt=True, commit_final=False)
    assert sl0.prefix_restored_tokens == 0
    driver.release_slot(1)
    exact_entry = bank._entries.get(tuple(p))
    assert exact_entry is not None and not exact_entry.gdn_boundaries

    sl1, st1 = _v3_prefill(sched, driver, bank, 2, p, "exact-p", commit_prompt=False, commit_final=True)
    assert sl1.prefix_restored_tokens == len(p)
    driver._decode_single_ar_slot_locked(st1, sl1)
    driver.free_slot_state_fn(st1)
    committed = bank._entries.get(tuple(p + list(sl1.emitted_tokens)))
    assert committed is not None and committed.boundary_logits is not None and int(committed.boundary_logits[0]) == len(p)
    assert any(int(r[0]) == len(p) for r in committed.gdn_boundaries)

    rt.model.forwards.clear()
    solo_ret, _ = _run_solo_ar(rt, state, bank, p, session_id="exact-p", max_tokens=2)
    assert solo_ret.stats.cached_tokens == len(p) and all(l == 1 for l in rt.model.forwards)


def test_newer_prompt_lease_upgrades_inherited_boundary_logits_with_exact_aux_bytes(qwen4_cpu_model):
    """Turn 2's same-cache prompt lease supersedes Turn 1 without global put() inheritance."""
    from mtplx.cache_state import snapshot_untrimmable_cache
    from mtplx.session_bank import _tree_nbytes

    rt, bank = _runtime(qwen4_cpu_model), _bank()
    t1_prompt = _prompt(16, salt=141)
    t1_full = t1_prompt + [5, 6]
    t2_prompt = t1_full + [7, 8, 9, 10]
    t2_full = t2_prompt + [11]

    cache = rt.make_cache()
    mx.eval(rt.model(mx.array([t1_prompt], dtype=mx.int32), cache=cache))
    b1 = (len(t1_prompt), snapshot_untrimmable_cache(cache), None)
    l1 = mx.full((1, 128), 1.0, dtype=mx.float32)
    mx.eval(rt.model(mx.array([t1_full[len(t1_prompt):]], dtype=mx.int32), cache=cache))
    put_id = dict(
        runtime=rt, hidden=None, hidden_variant="post_norm", keep_live_ref=True, session_id="upgrade-s",
        template_hash=TEMPLATE, mtp_history_policy="cycle", draft_head_identity=HEAD_ID, policy_fingerprint=FINGERPRINT,
    )
    e1 = bank.put(token_ids=t1_full, cache=cache, logits=mx.zeros((1, 128), dtype=mx.float32),
                  snapshot_epoch=len(t1_full), gdn_boundaries=[b1], boundary_logits=(len(t1_prompt), l1), **put_id)
    assert e1 is not None and e1.boundary_logits is not None and e1.boundary_logits[0] == len(t1_prompt)

    restored = bank.restore(
        rt, t2_prompt, mode="reference", session_id="upgrade-s", template_hash=TEMPLATE,
        mtp_history_policy="cycle", draft_head_identity=HEAD_ID, policy_fingerprint=FINGERPRINT, require_mtp_history=False,
    )
    assert restored is not None and restored.cache is cache
    mx.eval(rt.model(mx.array([t2_prompt[len(t1_full):]], dtype=mx.int32), cache=cache))
    b2 = (len(t2_prompt), snapshot_untrimmable_cache(cache), None)
    l2 = mx.full((1, 128), 2.0, dtype=mx.float32)
    p2 = bank.put(token_ids=t2_prompt, cache=cache, logits=l2, snapshot_epoch=len(t2_prompt), gdn_boundaries=[b1, b2], **put_id)
    assert p2 is not None and p2.boundary_logits is None  # no global put() smuggling from Turn 1
    mx.eval(rt.model(mx.array([t2_full[len(t2_prompt):]], dtype=mx.int32), cache=cache))
    f2 = bank.put(token_ids=t2_full, cache=cache, logits=mx.zeros((1, 128), dtype=mx.float32),
                  snapshot_epoch=len(t2_full), gdn_boundaries=[b1, b2], **put_id)
    assert f2 is not None and f2.boundary_logits is not None and f2.boundary_logits[0] == len(t2_prompt)
    assert mx.array_equal(f2.boundary_logits[1], l2).item()

    bank_ref, cache_ref = _bank(), rt.make_cache()
    mx.eval(rt.model(mx.array([t2_full], dtype=mx.int32), cache=cache_ref))
    f2_ref = bank_ref.put(
        token_ids=t2_full, cache=cache_ref, logits=mx.zeros((1, 128), dtype=mx.float32),
        snapshot_epoch=len(t2_full), gdn_boundaries=[b1, b2], boundary_logits=(len(t2_prompt), l2), **put_id,
    )
    assert f2_ref is not None and f2.lease_aux_nbytes == f2_ref.lease_aux_nbytes
    assert _tree_nbytes(f2.boundary_logits[1]) == _tree_nbytes(l2)
