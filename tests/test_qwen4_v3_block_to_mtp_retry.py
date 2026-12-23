"""CPU regressions for Qwen4 V3 MTP exact prompt retry across solo block-drafter and mixed cohorts."""

from __future__ import annotations

from contextlib import contextmanager
from threading import Lock
from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.prompt_doubles import read_in_one_go
from mtplx.batching.v3_scheduler import (
    Qwen4SlotExecutionState, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig,
)
from mtplx.block_draft.serve_loop import BLOCK_DRAFT_RING_AUX_KEY, extract_ring_snapshot_from_entry
from mtplx.cache_state import snapshot_untrimmable_cache
from mtplx.engine.contracts import StopReason
from mtplx.engine_session import EngineSessionManager
from mtplx.generation import SamplerConfig, _maybe_generate_block_draft, _restore_block_draft_near_prefix
from mtplx.models.qwen4_exp import BatchedQSACache
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank
from test_qwen4_batch_retry import _Rows
from test_qwen4_vision_concurrency import _images

EOS_ID = 7
FP_RAW = "w=q4;tmpl=t1;mtp_history_policy=committed;draft_head=h1;generation_mode=block_draft"


@pytest.fixture(autouse=True)
def _cpu_only():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        with mx.stream(mx.cpu):
            yield
    finally:
        mx.set_default_device(prev)


class _BatchedRows(_Rows):
    """Real QSACache/BatchedQSACache/ArraysCache model stub supporting MTP verify + EOS."""

    def __init__(self, *, eos_on_input: int | None = None):
        super().__init__()
        self.eos_on_input = eos_on_input
        self.args = SimpleNamespace(eos_id=EOS_ID, vocab_size=8)
        self.model = SimpleNamespace(
            embed_tokens=lambda ids: ids[..., None].astype(mx.float32),
            commit_verified_window_batched=self._commit_verified,
        )

        class _MtpHead:
            fuse_and_run_history = self.history
            fuse_and_run = self._fuse_and_run
            hyper_connection_mixer = staticmethod(lambda w: w)

        self.mtp = _MtpHead()

    def history(self, hidden, embeddings, cache):
        assert hidden.shape == embeddings.shape
        if isinstance(cache[0], BatchedQSACache):
            cache[0].update_kv_batched(hidden[:, None], embeddings[:, None])
        else:
            cache[0].kv.update_and_fetch(hidden[:, None], embeddings[:, None])

    def _fuse_and_run(self, hidden, embeddings, cache):
        self.history(hidden, embeddings, cache)
        return embeddings

    def _head_logits(self, h):
        tok = mx.round(h[..., 0]).astype(mx.int32)
        nxt = (tok % 5) + 1
        if self.eos_on_input is not None:
            nxt = mx.where(tok == int(self.eos_on_input), mx.array(EOS_ID, dtype=mx.int32), nxt)
        return (mx.arange(8, dtype=mx.int32) == nxt[..., None]).astype(mx.float32) * 8.0

    def _set_gdn(self, cache):
        qsa = cache[0]
        if isinstance(qsa, BatchedQSACache):
            offs = mx.array([[o] for o in qsa.offsets], dtype=mx.int32)
            cache[1][0] = offs
            cache[1][1] = mx.broadcast_to(offs[:, :, None, None].astype(mx.float32), (len(qsa.offsets), 1, 2, 2))
        else:
            cache[1][0] = mx.array([[qsa.offset]], dtype=mx.int32)
            cache[1][1] = mx.full((1, 1, 2, 2), float(qsa.offset), dtype=mx.float32)

    def _commit_verified(self, active_cache, snaps, *, keep_tokens_per_slot, verified_tokens):
        del snaps
        active_cache[0].trim_slots([int(verified_tokens) - int(k) for k in keep_tokens_per_slot])
        self._set_gdn(active_cache)
        return True

    def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
        return read_in_one_go(self, x, cache, input_embeddings)

    def __call__(self, x, cache, input_embeddings=None):
        self.calls.append(int(x.shape[1]))
        rows = self.model.embed_tokens(x) if input_embeddings is None else input_embeddings
        self.model._last_widened = rows
        self.history(rows, rows, cache)
        self._set_gdn(cache)
        return self._head_logits(rows)


def _packed_ring(start: int, end: int, *, producer: str = "dflash2-q4") -> dict:
    rows = end - start
    return {
        "version": 1, "start": start, "end": end, "num_layers": 1, "num_kv_heads": 1,
        "head_dim": 4, "window": 2048, "bounded": True, "producer_identity": producer,
        "keys": [mx.ones((1, 1, rows, 4), dtype=mx.float32)],
        "values": [mx.ones((1, 1, rows, 4), dtype=mx.float32) * 2.0],
    }


def _fake_drafter(window: int = 2048, producer: str = "dflash2-q4"):
    return SimpleNamespace(
        spec=SimpleNamespace(num_layers=1, num_kv_heads=1, head_dim=4, context_window=window),
        producer_identity=producer, new_ring=lambda *a, **kw: None,
    )


def _fake_bd_result(prompt_len: int, tokens: list[int], finish_reason: str = "stop"):
    return SimpleNamespace(
        tokens=tokens, text="ok", prompt_tokens=prompt_len, generated_tokens=len(tokens),
        prefill_s=0.001, decode_s=0.001, total_s=0.002, rounds=1, accepted_drafts=0,
        propose_s=0.0, verify_s=0.0, commit_s=0.0, block_size=4, head="independent",
        quant_bits=4, tokens_per_round=1.0, accepted_per_round=0.0,
        propose_ms_per_round=0.0, verify_ms_per_round=0.0, commit_ms_per_round=0.0,
        native_propose_rounds=0, compiled_propose_rounds=0, eager_propose_rounds=0,
        native_verify_rounds=0, compiled_verify_rounds=0, eager_verify_rounds=1,
        extra={}, exactness_class="lossless", vision_active=True, rope_delta=0,
        ttft_s=0.001, smode_receipt=None, finish_reason=finish_reason,
    )


def _call_solo_bd(env, prompt, splice, *, owner, restore_mode="reference", max_tokens=2200, commit_prompt=True, seed=0):
    return _maybe_generate_block_draft(
        env.rt, prompt, mode="mtp", max_tokens=max_tokens, sampler=SamplerConfig(temperature=0.0),
        seed=seed, stop_token_ids={EOS_ID}, token_callback=None, prefill_callback=None,
        vision_splice=splice, smode_session=None, constraint=None, first_token_logprobs_top_k=None,
        session_bank=env.bank, session_id=owner, session_restore_mode=restore_mode,
        session_template_hash="tmpl-q4", session_draft_head_identity="h1",
        session_policy_fingerprint=FP_RAW, mtp_history_policy="committed",
        capture_final_state=True, commit_prompt_state_to_bank=commit_prompt,
        speculation_mode="block-drafter",
    )


def _prompt_with_images(n_prefix: int, digests: tuple[int, ...] = (101, 202), tail: tuple[int, ...] = (2, 3, 4)):
    ids = [1] * n_prefix
    for i, _ in enumerate(digests):
        ids.extend([99, 99, 99, 99, 2 + (i % 3)])
    ids.extend(tail)
    return ids, _images(ids, digests)


@contextmanager
def _env(*, compute_mode: str = "smode_std", eos_on_input: int | None = None):
    model = _BatchedRows(eos_on_input=eos_on_input)
    bank = SessionBank(
        max_bytes=1 << 30, per_session_max_bytes=1 << 29,
        execution_profile_digest=f"epd-{compute_mode}",
        kv_layout="token_major", compute_mode=compute_mode,
    )
    rt = SimpleNamespace(
        model=model, model_path="qwen4-bare", mtp_enabled=True,
        backend_id="qwen4", config={"model_type": "qwen4_moe"},
        contract=SimpleNamespace(base_hidden_variant="post_norm"),
        tokenizer=SimpleNamespace(eos_token_id=EOS_ID, eos_token_ids={EOS_ID}, decode=lambda _t: "ok"),
        diagnostic_counters={},
        make_cache=model.make_cache, make_mtp_cache=model.make_mtp_cache,
        qwen4_fixed_m4_compiled_verify=True,
    )
    state = SimpleNamespace(
        runtime=rt, args=SimpleNamespace(preserve_thinking="on"), lock=Lock(),
        template_hash="tmpl-q4", draft_head_identity="h1",
        sessions=EngineSessionManager(bank=bank), one_copy_enabled=True,
    )
    driver = server._Qwen4BatchedExecutionDriver(state, model, model)
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=8, total_kv_budget_bytes=1 << 30), hooks=None)
    state.v3_scheduler = SimpleNamespace(scheduler=sched)
    base_put = dict(
        runtime=rt, hidden_variant="post_norm", template_hash="tmpl-q4",
        mtp_history_policy="committed", draft_head_identity="h1",
    )

    def prefill(
        sid: int, prompt: list[int], *, owner: str, splice=None, max_tokens: int = 8,
        commit_prompt: bool = True, commit_final: bool = False, policy: str = FP_RAW, verify_width: int = 3,
    ):
        slot = sched.submit(V3RequestSpec(
            request_id=f"req-{sid}", prompt_ids=prompt, max_tokens=max_tokens, has_image_history=bool(splice),
            metadata={"session_id": owner, "generation_kwargs": {
                "session_bank": bank, "commit_prompt_prefix_to_bank": commit_prompt,
                "commit_final_state_to_bank": commit_final, "capture_final_state": True,
                "session_keep_live_ref": True, "session_template_hash": "tmpl-q4",
                "session_draft_head_identity": "h1", "session_policy_fingerprint": policy,
                "stop_token_ids": {EOS_ID}, "vision_splice": splice,
            }},
        ))
        slot.slot_id = sid
        slot.verify_width = verify_width
        st = Qwen4SlotExecutionState(sid, f"req-{sid}", len(prompt))
        res = driver.prefill_fn(st, slot, len(prompt), None)
        assert res.done_prefill
        return slot, st, res

    def step(pairs: list[tuple], *, rounds: int = 1):
        out = []
        for _ in range(rounds):
            slots, states = tuple(sl for sl, _ in pairs), tuple(st for _, st in pairs)
            res = driver.batched_decode_fn(states, SimpleNamespace(slots=slots), (None,) * len(slots))
            for (sl, st), r in zip(pairs, res):
                sl.decode_rounds_run += 1
                sl.emitted_tokens.extend(r.emitted_token_ids)
                sl.tokens_generated += r.generated_tokens
                st.emitted_tokens.extend(r.emitted_token_ids)
                if r.finished:
                    sl.stop_reason = r.stop_reason
            out.append(res)
        return out

    def postcommit(slot, st, prompt, splice, owner, *, policy: str = FP_RAW):
        driver.free_slot_state_fn(st)
        res = server._store_generation_final_history_snapshot(
            state, session_id=owner, prompt_ids=prompt, messages=[], assistant_content="ok",
            generated={"tokens": list(slot.emitted_tokens), "_final_state": slot.metadata["_final_state"]},
            thinking_enabled=False, policy_fingerprint=policy, keep_live_ref=True, prompt_vision_splice=splice,
        )
        assert res["stored"] is True
        frontier = server._session_frontier_ids(prompt, splice)
        state.sessions.get_or_create(owner).commit(
            prompt_ids=frontier, generated_ids=list(slot.emitted_tokens), finish_reason="stop",
        )
        return res, (tuple(frontier) + tuple(slot.emitted_tokens))[: res["prefix_len"]]

    def bank_solo_block(prompt, splice, owner, gen_tokens: list[int], *, ring_at_final: bool = False):
        """Simulate real solo block-drafter one-copy lease handoff (prompt lease -> P+G1 lease)."""
        frontier = server._session_frontier_ids(prompt, splice)
        cache = model.make_cache()
        p_logits = model(mx.array([prompt], dtype=mx.int32), cache=cache)[:, -1, :]
        p_gdn = [(len(prompt), snapshot_untrimmable_cache(cache), None)]
        p_aux = None if ring_at_final else {len(prompt): {BLOCK_DRAFT_RING_AUX_KEY: _packed_ring(0, len(prompt))}}
        p_entry = bank.put(
            **base_put, token_ids=frontier, cache=cache, logits=p_logits, hidden=None, keep_live_ref=True,
            session_id=owner, policy_fingerprint=FP_RAW, snapshot_epoch=len(prompt),
            gdn_boundaries=p_gdn, boundary_aux_state=p_aux,
        )
        assert p_entry is not None and p_entry.live_ref_only
        f_logits = model(mx.array([gen_tokens], dtype=mx.int32), cache=cache)[:, -1, :]
        full_ids = list(frontier) + list(gen_tokens)
        f_aux = {len(full_ids): {BLOCK_DRAFT_RING_AUX_KEY: _packed_ring(0, len(full_ids))}} if ring_at_final else None
        f_entry = bank.put(
            **base_put, token_ids=full_ids, cache=cache, logits=f_logits, hidden=None, keep_live_ref=True,
            session_id=owner, policy_fingerprint=FP_RAW, snapshot_epoch=len(full_ids),
            gdn_boundaries=p_gdn, boundary_aux_state=f_aux,
        )
        assert f_entry is not None and f_entry.live_ref_only and tuple(frontier) not in bank._entries
        state.sessions.get_or_create(owner).commit(prompt_ids=frontier, generated_ids=gen_tokens, finish_reason="stop")
        return f_entry, tuple(full_ids)

    yield SimpleNamespace(
        model=model, bank=bank, rt=rt, state=state, driver=driver, base_put=base_put,
        prefill=prefill, step=step, postcommit=postcommit, bank_solo_block=bank_solo_block,
    )


@pytest.mark.parametrize("compute_mode", ["smode_std", "lossless"])
def test_solo_block_to_shared_exact_twice_and_return_solo_block_stamped_bank(compute_mode, monkeypatch):
    """Full lifecycle on a stamped production SessionBank (S-Mode + Lossless):
    solo block -> shared V3 exact #1 -> shared V3 exact #2 -> solo block return + V3 continuation."""
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))
    with _env(compute_mode=compute_mode) as env:
        owner, peer = "anon-dsh-owner", "anon-pi-peer"
        p_img, s_img = _prompt_with_images(560, (101, 202))
        p_peer, s_peer = _prompt_with_images(520, (303,))

        # Prime warm peer standalone V3 snapshot at len(p_peer).
        peer_prime, peer_prime_st, _ = env.prefill(1, p_peer, owner=peer, splice=s_peer, max_tokens=4)
        env.step([(peer_prime, peer_prime_st)], rounds=2)
        env.postcommit(peer_prime, peer_prime_st, p_peer, s_peer, peer)

        # Turn 1: Solo block-drafter banks P+G1 trunk-only lease (smode_std: ring at P; lossless: final ring trimmed to P).
        solo_entry, _ = env.bank_solo_block(
            p_img, s_img, owner, [5, 1, 2, 3, 4, 5], ring_at_final=(compute_mode == "lossless"),
        )
        assert solo_entry.boundary_logits is not None and int(solo_entry.boundary_logits[0]) == len(p_img)
        assert extract_ring_snapshot_from_entry(solo_entry, len(p_img)) is not None

        # Turn 2: Shared V3 exact #1 beside warm peer (0 prefill fwds, 1 seed round, 0 peer AR).
        fwds_before = len(env.model.calls)
        peer1, peer1_st, _ = env.prefill(2, p_peer, owner=peer, splice=s_peer, max_tokens=10)
        retry1, retry1_st, _ = env.prefill(3, p_img, owner=owner, splice=s_img, max_tokens=6)
        assert len(env.model.calls) == fwds_before
        assert peer1.prefix_restored_tokens == len(p_peer) and "seed_mtp_at" not in peer1_st.extra
        assert peer1.metadata["session_cache_source"] == "ram"
        assert retry1.prefix_restored_tokens == len(p_img)
        assert retry1.metadata["session_cache_source"] == "near_prefix_clone"
        assert retry1_st.extra.get("seed_mtp_at") == len(p_img)
        assert solo_entry.cache_ref[0].offset == len(p_img) + 6  # Owner lease untouched

        ar_before = env.driver.ar_batched_steps
        env.step([(peer1, peer1_st), (retry1, retry1_st)], rounds=1)
        assert env.driver.isolated_ar_slot_steps == 0 and env.driver.ar_batched_steps == ar_before + 1
        assert peer1.metadata["qwen4_drafted_tokens"] > 0 and retry1.metadata["qwen4_drafted_tokens"] == 0
        assert retry1.metadata["v3_mtp_history_start"] == len(p_img) + 1
        while retry1.tokens_generated < 6:
            env.step([(peer1, peer1_st), (retry1, retry1_st)], rounds=1)
        assert env.driver.isolated_ar_slot_steps == 0 and env.driver.ar_batched_steps == ar_before + 1
        assert env.driver._active_slot_ids == (2, 3) and env.driver._active_mtp_cache is not None
        assert retry1.metadata["qwen4_drafted_tokens"] > 0

        # Cold greedy parity check for Turn 2.
        cold_c = env.model.make_cache()
        cold_tok = int(mx.argmax(env.model(mx.array([p_img], dtype=mx.int32), cache=cold_c)[0, -1]).item())
        expected = [cold_tok]
        while len(expected) < 6:
            cold_tok = int(mx.argmax(env.model(mx.array([[cold_tok]], dtype=mx.int32), cache=cold_c)[0, -1]).item())
            expected.append(cold_tok)
        assert list(retry1.emitted_tokens) == expected

        _, e2_key = env.postcommit(retry1, retry1_st, p_img, s_img, owner)
        env.driver.release_slot(2)
        e2 = env.bank._entries[e2_key]
        assert e2.live_ref_only and e2.mtp_history_cache_ref[0].offset == 5  # G-1 < G
        assert extract_ring_snapshot_from_entry(e2, len(p_img)) is not None

        # Turn 3: Shared V3 exact #2 (owner-first schedule: solo owner seed -> warm peer fast-append).
        fwds2 = len(env.model.calls)
        retry2, retry2_st, _ = env.prefill(4, p_img, owner=owner, splice=s_img, max_tokens=5)
        assert retry2.prefix_restored_tokens == len(p_img) and len(env.model.calls) == fwds2
        assert retry2_st.extra.get("seed_mtp_at") == len(p_img)
        assert e2.mtp_history_cache_ref[0].offset == 5
        ar_t3, iso_t3 = env.driver.ar_batched_steps, env.driver.isolated_ar_slot_steps
        # Tick 1: owner arrives first and runs its single AR seed step alone.
        env.step([(retry2, retry2_st)], rounds=1)
        assert env.driver.ar_batched_steps == ar_t3 + 1 and env.driver.isolated_ar_slot_steps == iso_t3
        assert env.driver._active_slot_ids == (4,) and env.driver._active_mtp_cache is None
        assert retry2.metadata["v3_mtp_history_start"] == len(p_img) + 1
        assert retry2.metadata["qwen4_drafted_tokens"] == 0
        assert env.driver._slot_single_mtp_caches[4][0].offset == 0
        assert env.driver._slot_mtp_position_bases[4] == len(p_img)
        # Tick 2: warm peer joins via fast-append; both enter shared MTP immediately (0 extra AR).
        fwds_p2 = len(env.model.calls)
        peer2, peer2_st, _ = env.prefill(7, p_peer, owner=peer, splice=s_peer, max_tokens=10)
        assert peer2.prefix_restored_tokens == len(p_peer) and len(env.model.calls) == fwds_p2
        assert "seed_mtp_at" not in peer2_st.extra
        env.step([(retry2, retry2_st), (peer2, peer2_st)], rounds=1)
        assert env.driver._active_slot_ids == (4, 7) and env.driver._active_mtp_cache is not None
        assert env.driver.ar_batched_steps == ar_t3 + 1 and env.driver.isolated_ar_slot_steps == iso_t3
        assert retry2.metadata["qwen4_drafted_tokens"] > 0 and peer2.metadata["qwen4_drafted_tokens"] > 0
        while retry2.tokens_generated < 5:
            env.step([(retry2, retry2_st), (peer2, peer2_st)], rounds=1)
        assert env.driver.ar_batched_steps == ar_t3 + 1 and list(retry2.emitted_tokens) == expected[:5]
        _, e3_key = env.postcommit(retry2, retry2_st, p_img, s_img, owner)
        env.driver.release_slot(7)
        e3 = env.bank._entries[e3_key]
        # It ended beside a stream that still writes, so its last token waits for the next turn.
        assert e3.prefix_len == len(p_img) + 4 and e3.mtp_history_cache_ref[0].offset == 3
        assert extract_ring_snapshot_from_entry(e3, len(p_img)) is not None

        # Continuation extending E3 on V3 preserves post-seed MTP rows cleanly (clone leaves E3 intact).
        p_cont = list(p_img) + list(retry2.emitted_tokens) + [1, 2]
        cont, _, _ = env.prefill(5, p_cont, owner=owner, splice=_images(p_cont, (101, 202)), max_tokens=4, commit_prompt=False)
        assert cont.prefix_restored_tokens == len(p_img) + 4
        assert env.driver._slot_has_aligned_mtp_locked(5) and env.driver._slot_single_mtp_caches[5][0].offset == 6
        env.driver.release_slot(5)

        # Turn 4 & Turn 5: Repeated solo block-drafter returns emitting >2048 tokens + actual final store!
        # With >2048 generated tokens the sliding final ring starts past P and cannot cover P;
        # the re-banked P lease and final store must preserve only the validated P rows without a second cache.
        drafter = _fake_drafter(window=2048)
        frontier = tuple(server._session_frontier_ids(p_img, s_img))
        monkeypatch.setattr("mtplx.block_draft.resolve_block_drafter_path", lambda _p: "stub-dflash2")
        monkeypatch.setattr("mtplx.block_draft.load_or_cached_block_drafter", lambda *_: drafter)

        def _run_solo_return_over_2048(gen_seed: int):
            gen_toks = [1 + ((gen_seed + i) % 5) for i in range(2100)]
            seen: dict = {}

            def _fake_bd(
                _rt, ids, *, restored_cache, restored_length, restored_logits, restored_ring,
                on_prompt_prefilled, on_prompt_ring_ready, final_state_out, **_kw,
            ):
                seen["restored_length"] = restored_length
                seen["on_prompt_ring_ready"] = on_prompt_ring_ready
                seen["ring_end"] = int(restored_ring["end"])
                assert restored_length == len(ids) and restored_cache is not None
                assert restored_logits is not None and on_prompt_ring_ready is None
                assert restored_cache[0].offset == len(ids)
                if on_prompt_prefilled is not None:
                    on_prompt_prefilled(restored_cache, restored_logits)
                refreshed = env.bank._entries.get(frontier)
                assert refreshed is not None and refreshed.live_ref_only
                refreshed_ring = extract_ring_snapshot_from_entry(refreshed, len(ids))
                assert refreshed_ring is not None and int(refreshed_ring["end"]) == len(ids)
                assert not getattr(env.rt, "_mtplx_block_draft_ring_cache", None)
                f_logits = env.model(mx.array([gen_toks], dtype=mx.int32), cache=restored_cache)[:, -1, :]
                end = len(ids) + len(gen_toks)
                tail_start = end - 2048  # Strictly > len(ids); cannot cover P.
                assert tail_start > len(ids)
                tail_k = mx.ones((1, 1, 2048, 4), dtype=mx.float32)
                tail_v = mx.ones((1, 1, 2048, 4), dtype=mx.float32) * 2.0
                final_ring = SimpleNamespace(
                    keys=[tail_k], values=[tail_v], start=tail_start, end=end,
                    window=2048, bounded=True, _producer_identity=drafter.producer_identity,
                )
                final_state_out.update(trunk_cache=restored_cache, logits=f_logits, ring=final_ring)
                return _fake_bd_result(len(ids), gen_toks)

            monkeypatch.setattr("mtplx.block_draft.generate_block_draft", _fake_bd)
            # Clear runtime ring cache before every solo return so only bank state can satisfy _retry_ring.
            if hasattr(env.rt, "_mtplx_block_draft_ring_cache"):
                env.rt._mtplx_block_draft_ring_cache.clear()
            out = _call_solo_bd(env, p_img, s_img, owner=owner, seed=gen_seed)
            assert out is not None and out.stats.cached_tokens == len(p_img)
            assert seen["restored_length"] == len(p_img) and seen["ring_end"] == len(p_img)
            assert out.final_state is not None and out.final_state.prompt_block_draft_ring is not None
            assert int(out.final_state.prompt_block_draft_ring["end"]) == len(p_img)
            assert int(out.final_state.final_block_draft_ring["start"]) > len(p_img)
            store_res = server._store_generation_final_history_snapshot(
                env.state, session_id=owner, prompt_ids=p_img, messages=[], assistant_content="ok",
                generated={"tokens": gen_toks, "_final_state": out.final_state},
                thinking_enabled=False, policy_fingerprint=FP_RAW, keep_live_ref=True,
                prompt_vision_splice=s_img,
            )
            assert store_res["stored"] is True and store_res["prefix_len"] == len(p_img) + len(gen_toks)
            env.state.sessions.get_or_create(owner).commit(
                prompt_ids=list(frontier), generated_ids=gen_toks, finish_reason="stop",
            )
            e_final = env.bank._entries[frontier + tuple(gen_toks)]
            assert e_final.live_ref_only and frontier not in env.bank._entries
            assert e_final.boundary_logits is not None and int(e_final.boundary_logits[0]) == len(p_img)
            saved_p_ring = extract_ring_snapshot_from_entry(e_final, len(p_img))
            assert saved_p_ring is not None and int(saved_p_ring["end"]) == len(p_img)
            return e_final

        _run_solo_return_over_2048(gen_seed=1)
        _run_solo_return_over_2048(gen_seed=2)

        # Turn 6: After TWO >2048 solo returns + final stores (and empty runtime ring cache),
        # both a third solo return and a shared V3 MTP retry still restore 100% of P.
        env.rt._mtplx_block_draft_ring_cache.clear()
        fwds_v3 = len(env.model.calls)
        retry3, retry3_st, _ = env.prefill(6, p_img, owner=owner, splice=s_img, max_tokens=4)
        assert retry3.prefix_restored_tokens == len(p_img) and len(env.model.calls) == fwds_v3
        assert retry3_st.extra.get("prompt_block_draft_ring") is not None
        env.driver.release_slot(6)

        entry_out: dict = {}
        hit = _restore_block_draft_near_prefix(
            env.rt, p_img, list(frontier),
            session_bank=env.bank, session_id=owner, base_hidden_variant="post_norm",
            template_hash="tmpl-q4", policies_to_try=("committed",), draft_head_identity="h1",
            policy_fingerprint=FP_RAW, min_restore_tokens=0, vision_splice=s_img,
            inside_image=None, cache_factory=env.model.make_cache,
            entry_out=entry_out, retry_drafter=drafter,
        )
        assert hit is not None and hit[1] == len(p_img) and not hit[3] and "near_prefix" in hit[2]
        assert hit[0][0].offset == len(p_img)
        assert entry_out.get("logits") is not None
        assert entry_out.get("ring") is not None and int(entry_out["ring"]["end"]) == len(p_img)


def test_stamped_bank_full_mtp_warm_retry_keeps_draft_and_split_fp_drops_draft(monkeypatch):
    """R1 #1: Real execution_profile_digest must NOT downgrade a valid warm MTP retry to a cold seed;
    only a genuine split-fingerprint draft mismatch drops MTP."""
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))
    with _env(compute_mode="smode_std") as env:
        owner = "warm-mtp-owner"
        p_img, s_img = _prompt_with_images(540, (505,))
        frontier = server._session_frontier_ids(p_img, s_img)
        cache, mtp_c = env.model.make_cache(), env.model.make_mtp_cache()
        logits_p = env.model(mx.array([p_img], dtype=mx.int32), cache=cache)[:, -1, :]
        h_p = mx.contiguous(env.model.model._last_widened[:, -1:, :])
        env.model.history(mx.ones((1, len(p_img) - 1, 1)), mx.ones((1, len(p_img) - 1, 1)), mtp_c)
        gdn_p = [(len(p_img), snapshot_untrimmable_cache(cache), h_p)]
        gen = [5, 1, 2, 3]
        logits_f = env.model(mx.array([gen], dtype=mx.int32), cache=cache)[:, -1, :]
        env.model.history(mx.ones((1, len(gen), 1)), mx.ones((1, len(gen), 1)), mtp_c)
        entry = env.bank.put(
            **env.base_put, token_ids=list(frontier) + gen, cache=cache, logits=logits_f, hidden=h_p,
            keep_live_ref=True, session_id=owner, policy_fingerprint=FP_RAW,
            mtp_history_cache_ref=mtp_c, snapshot_epoch=len(p_img) + len(gen),
            mtp_snapshot_epoch=len(p_img) + len(gen), gdn_boundaries=gdn_p,
            boundary_logits=(len(p_img), logits_p),
        )
        assert entry is not None and "epd=epd-smode_std" in (entry.policy_fingerprint or "")
        env.state.sessions.get_or_create(owner).commit(prompt_ids=frontier, generated_ids=gen, finish_reason="stop")

        fwds = len(env.model.calls)
        slot, st, _ = env.prefill(10, p_img, owner=owner, splice=s_img, max_tokens=6)
        assert slot.prefix_restored_tokens == len(p_img) and len(env.model.calls) == fwds
        assert "seed_mtp_at" not in st.extra
        assert env.driver._slot_has_aligned_mtp_locked(10)
        assert env.driver._slot_single_mtp_caches[10][0].offset == len(p_img) - 1
        env.driver.release_slot(10)

        # Split trunk_fingerprint with mismatched draft_head drops ONLY MTP and seeds cleanly.
        restored = env.driver._restore_prompt_retry(
            Qwen4SlotExecutionState(11, "req-11", len(p_img)), frontier, env.bank,
            session_id=owner, hidden_variant="post_norm", template_hash="tmpl-q4",
            mtp_history_policy="committed", draft_head_identity="h2",
            policy_fingerprint="w=q4;tmpl=t1;mtp_history_policy=committed;draft_head=h2",
            trunk_fingerprint="w=q4;tmpl=t1",
        )
        assert restored is not None and restored.mtp_history_cache is None and restored.hidden is None


def test_two_simultaneous_cold_rejoins_with_one_warm_peer_keep_peer_in_mtp(monkeypatch):
    """2 cold-rejoin seed slots + 1 warm peer must NOT demote the warm peer on Round 1,
    while non-seed permanent AR majorities keep existing merge policy."""
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))
    with _env(compute_mode="smode_std") as env:
        p1, s1 = _prompt_with_images(530, (601,))
        p2, s2 = _prompt_with_images(534, (602,))
        pp, sp = _prompt_with_images(516, (603,))

        p0, p0_st, _ = env.prefill(1, pp, owner="peer", splice=sp, max_tokens=4)
        env.step([(p0, p0_st)], rounds=1)
        env.postcommit(p0, p0_st, pp, sp, "peer")
        env.bank_solo_block(p1, s1, "own-a", [5, 1, 2, 3])
        env.bank_solo_block(p2, s2, "own-b", [5, 1, 2, 3])

        peer, peer_st, _ = env.prefill(2, pp, owner="peer", splice=sp, max_tokens=10)
        r1, r1_st, _ = env.prefill(3, p1, owner="own-a", splice=s1, max_tokens=8)
        r2, r2_st, _ = env.prefill(4, p2, owner="own-b", splice=s2, max_tokens=8)
        assert "seed_mtp_at" not in peer_st.extra
        assert r1_st.extra.get("seed_mtp_at") == len(p1) and r2_st.extra.get("seed_mtp_at") == len(p2)

        ar0 = env.driver.ar_batched_steps
        env.step([(r1, r1_st), (r2, r2_st), (peer, peer_st)], rounds=1)
        # Both seed rounds are one plain step, on rows beside the drafting peer's.
        assert env.driver.isolated_ar_slot_steps == 0 and env.driver.ar_batched_steps == ar0 + 1
        assert peer.metadata["qwen4_drafted_tokens"] > 0
        assert r1.metadata["qwen4_drafted_tokens"] == 0 and r2.metadata["qwen4_drafted_tokens"] == 0
        assert r1.metadata["v3_mtp_history_start"] == len(p1) + 1
        assert r2.metadata["v3_mtp_history_start"] == len(p2) + 1

        env.step([(r1, r1_st), (r2, r2_st), (peer, peer_st)], rounds=1)
        assert env.driver.ar_batched_steps == ar0 + 1 and env.driver._active_mtp_cache is not None
        assert len(env.driver._active_slot_ids) == 3
        assert r1.metadata["qwen4_drafted_tokens"] > 0 and r2.metadata["qwen4_drafted_tokens"] > 0

        # Control: 2 permanent AR slots (vw=1, non-seed) + 1 MTP peer merge via batched AR.
        for sid in (2, 3, 4):
            env.driver.release_slot(sid)
        ar_before, iso_before = env.driver.ar_batched_steps, env.driver.isolated_ar_slot_steps
        a1, a1_st, _ = env.prefill(5, pp, owner="a1", splice=sp, max_tokens=6, verify_width=1)
        a2, a2_st, _ = env.prefill(6, pp, owner="a2", splice=sp, max_tokens=6, verify_width=1)
        m1, m1_st, _ = env.prefill(7, pp, owner="peer", splice=sp, max_tokens=6, verify_width=3)
        env.step([(a1, a1_st), (a2, a2_st), (m1, m1_st)], rounds=1)
        assert env.driver.ar_batched_steps == ar_before + 1 and env.driver.isolated_ar_slot_steps == iso_before


@pytest.mark.parametrize("with_peer", [False, True])
def test_seed_step_eos_never_publishes_zero_row_mtp_and_continuation_seeds(with_peer, monkeypatch):
    """R1 #3: A 1-token natural answer (EOS on seed step) in merged or isolated AR must NOT
    publish a zero-row MTP container, so a follow-up append stays MTP-aligned."""
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))
    with _env(compute_mode="lossless", eos_on_input=5) as env:
        owner = "eos-owner"
        p_img, s_img = _prompt_with_images(524, (701,), tail=(2, 3, 4))
        env.bank_solo_block(p_img, s_img, owner, [5, 1, 2])
        pairs = []
        if with_peer:
            pp, sp = _prompt_with_images(512, (702,), tail=(1, 2))
            peer, peer_st, _ = env.prefill(1, pp, owner="peer", splice=sp, max_tokens=8)
            pairs.append((peer, peer_st))

        slot, st, _ = env.prefill(2, p_img, owner=owner, splice=s_img, max_tokens=8)
        assert slot.prefix_restored_tokens == len(p_img) and st.extra.get("seed_mtp_at") == len(p_img)
        pairs.append((slot, st))

        [step_res] = env.step(pairs, rounds=1)
        assert step_res[-1].finished and step_res[-1].stop_reason == StopReason.EOS
        assert list(slot.emitted_tokens) == [5] and 2 not in env.driver._slot_single_mtp_caches

        _, key = env.postcommit(slot, st, p_img, s_img, owner)
        eos_entry = env.bank._entries[key]
        assert eos_entry.mtp_history_cache_ref is None and eos_entry.mtp_history_snapshot is None
        assert eos_entry.mtp_snapshot_epoch is None

        if with_peer:
            env.driver.release_slot(1)
        p_next = list(p_img) + [5, 1, 2]
        nxt, _, _ = env.prefill(3, p_next, owner=owner, splice=_images(p_next, (701,)), max_tokens=6)
        assert nxt.prefix_restored_tokens == len(p_img) + 1
        assert env.driver._slot_has_aligned_mtp_locked(3) and env.driver._slot_single_mtp_caches[3][0].offset == 1


@pytest.mark.parametrize(
    "case", ["stranger", "changed_image", "cycle_entry", "near_disabled", "block_disabled", "null_bl", "ssd_loader_only"],
)
def test_prompt_retry_negative_controls(case, monkeypatch):
    """Strict owner, vision-key, policy, env kill-switch, malformed boundary, and RAM-only gates."""
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))
    with _env(compute_mode="smode_std") as env:
        owner = "strict-owner"
        p_img, s_img = _prompt_with_images(532, (801, 802))
        solo_entry, _ = env.bank_solo_block(p_img, s_img, owner, [5, 1, 2, 3])
        frontier = server._session_frontier_ids(p_img, s_img)
        loader_calls = 0

        if case == "stranger":
            assert env.driver._restore_prompt_retry(
                Qwen4SlotExecutionState(20, "s", len(p_img)), frontier, env.bank,
                session_id="stranger", hidden_variant="post_norm", template_hash="tmpl-q4",
                mtp_history_policy="committed", draft_head_identity="h1", policy_fingerprint=FP_RAW,
            ) is None
            return
        if case == "changed_image":
            slot, _, _ = env.prefill(21, p_img, owner=owner, splice=_images(p_img, (801, 999)), max_tokens=4)
            assert slot.prefix_restored_tokens == 0
            return
        if case == "cycle_entry":
            solo_entry.mtp_history_policy = "cycle"
        elif case == "near_disabled":
            monkeypatch.setenv("MTPLX_SESSION_NEAR_PREFIX_RESTORE", "0")
        elif case == "block_disabled":
            monkeypatch.setenv("MTPLX_SESSION_BLOCK_PREFIX_RESTORE", "0")
        elif case == "null_bl":
            solo_entry.boundary_logits = (len(p_img), None)
        elif case == "ssd_loader_only":
            solo_entry.gdn_boundaries = []

            def _forbidden_loader(_pos):
                nonlocal loader_calls
                loader_calls += 1
                return []

            solo_entry.gdn_boundary_loader = _forbidden_loader

        fwds = len(env.model.calls)
        slot, _, _ = env.prefill(22, p_img, owner=owner, splice=s_img, max_tokens=4)
        assert slot.prefix_restored_tokens == 0 and len(env.model.calls) > fwds and loader_calls == 0


def test_direct_commit_preserves_ring_and_blocks_zero_row_mtp(monkeypatch):
    """Direct bank commit (commit_final=True) preserves boundaries/ring and drops zero-row MTP on EOS."""
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))
    with _env(compute_mode="smode_std") as env:
        owner = "direct-owner"
        p_img, s_img = _prompt_with_images(528, (901,))
        env.bank_solo_block(p_img, s_img, owner, [5, 1, 2])
        slot, st, _ = env.prefill(30, p_img, owner=owner, splice=s_img, max_tokens=5, commit_final=True)
        assert slot.prefix_restored_tokens == len(p_img)
        while slot.tokens_generated < 5:
            env.step([(slot, st)], rounds=1)
        env.driver.free_slot_state_fn(st)
        key = tuple(server._session_frontier_ids(p_img, s_img)) + tuple(slot.emitted_tokens)
        direct_entry = env.bank._entries[key]
        assert direct_entry.boundary_logits is not None and int(direct_entry.boundary_logits[0]) == len(p_img)
        assert extract_ring_snapshot_from_entry(direct_entry, len(p_img)) is not None
        assert direct_entry.mtp_history_snapshot is not None

    with _env(compute_mode="smode_std", eos_on_input=5) as env:
        owner = "direct-eos-owner"
        p_img, s_img = _prompt_with_images(528, (902,), tail=(2, 3, 4))
        env.bank_solo_block(p_img, s_img, owner, [5, 1, 2])
        slot, st, _ = env.prefill(31, p_img, owner=owner, splice=s_img, max_tokens=5, commit_final=True)
        env.step([(slot, st)], rounds=1)
        env.driver.free_slot_state_fn(st)
        eos_direct = env.bank._entries[tuple(server._session_frontier_ids(p_img, s_img)) + (5,)]
        assert eos_direct.mtp_history_snapshot is None and eos_direct.mtp_snapshot_epoch is None


def test_solo_return_ring_rebank_respects_budget_trim_cancel_and_clone(monkeypatch):
    """Causal guards for solo prompt ring preservation:
    1) trims post-P reply rows before rebanking & survives mid-decode cancel,
    2) honors tight effective_max_bytes without evicting peer or smuggling into final_state,
    3) preserves validated P rows on clone (non-one-copy) >2048 turns + anonymous 8-image retries."""
    drafter = _fake_drafter(window=2048)
    monkeypatch.setattr("mtplx.block_draft.resolve_block_drafter_path", lambda _p: "stub-dflash2")
    monkeypatch.setattr("mtplx.block_draft.load_or_cached_block_drafter", lambda *_: drafter)

    # 1) Trims post-P reply rows (ring_at_final) + survives mid-decode cancel without runtime cache.
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))
    with _env(compute_mode="lossless") as env:
        owner = "trim-cancel-owner"
        p_img, s_img = _prompt_with_images(540, (910, 911))
        frontier = tuple(server._session_frontier_ids(p_img, s_img))
        env.bank_solo_block(p_img, s_img, owner, [5, 1, 2, 3, 4, 5], ring_at_final=True)

        def _cancel_bd(_rt, ids, *, restored_cache, restored_length, restored_logits, on_prompt_prefilled, **_kw):
            assert restored_length == len(ids)
            on_prompt_prefilled(restored_cache, restored_logits)
            return _fake_bd_result(len(ids), [5], finish_reason="cancelled")

        monkeypatch.setattr("mtplx.block_draft.generate_block_draft", _cancel_bd)
        out = _call_solo_bd(env, p_img, s_img, owner=owner, max_tokens=16)
        assert out is not None and out.stats.cached_tokens == len(p_img) and out.final_state is None
        saved = extract_ring_snapshot_from_entry(env.bank._entries[frontier], len(p_img))
        assert saved is not None and int(saved["end"]) == len(p_img)
        assert int(saved["keys"][0].shape[2]) == len(p_img) - int(saved["start"])
        assert not getattr(env.rt, "_mtplx_block_draft_ring_cache", None)

    # 2) Tight effective_max_bytes gate refuses ring attach without evicting peer or smuggling into final_state.
    with _env(compute_mode="smode_std") as env:
        owner = "tight-owner"
        p_img, s_img = _prompt_with_images(540, (920,))
        frontier = tuple(server._session_frontier_ids(p_img, s_img))
        solo_e, _ = env.bank_solo_block(p_img, s_img, owner, [5, 1, 2, 3])
        peer_cache = env.model.make_cache()
        peer_logits = env.model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=peer_cache)[:, -1, :]
        assert env.bank.put(
            **env.base_put, token_ids=[1, 2, 3, 4], cache=peer_cache, logits=peer_logits, hidden=None,
            keep_live_ref=False, session_id="peer-keep", policy_fingerprint=FP_RAW, snapshot_epoch=4,
        ) is not None
        ring_aux = solo_e.boundary_aux_state[len(p_img)][BLOCK_DRAFT_RING_AUX_KEY]
        ring_bytes = sum(int(a.nbytes) for a in (*ring_aux["keys"], *ring_aux["values"]))
        env.bank.max_bytes = env.bank.total_nbytes - ring_bytes + 16

        def _tight_bd(_rt, ids, *, restored_cache, restored_length, restored_logits, on_prompt_prefilled, final_state_out, **_kw):
            assert restored_length == len(ids)
            on_prompt_prefilled(restored_cache, restored_logits)
            f_logits = env.model(mx.array([[2, 3]], dtype=mx.int32), cache=restored_cache)[:, -1, :]
            final_state_out.update(trunk_cache=restored_cache, logits=f_logits, ring=None)
            return _fake_bd_result(len(ids), [2, 3])

        monkeypatch.setattr("mtplx.block_draft.generate_block_draft", _tight_bd)
        out = _call_solo_bd(env, p_img, s_img, owner=owner, max_tokens=16)
        assert out is not None and out.stats.cached_tokens == len(p_img)
        assert (1, 2, 3, 4) in env.bank._entries  # Peer NOT evicted for optional ring.
        assert extract_ring_snapshot_from_entry(env.bank._entries[frontier], len(p_img)) is None
        assert env.bank.total_nbytes <= env.bank.effective_max_bytes()
        assert out.final_state is not None and out.final_state.prompt_block_draft_ring is None

    # 3) Clone (non-one-copy) >2048 solo return + anonymous 8-image solo return survive donor eviction.
    monkeypatch.setenv("MTPLX_ONE_COPY", "0")
    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda _c: False)
    with _env(compute_mode="smode_std") as env:
        p8, s8 = _prompt_with_images(520, (1, 2, 3, 4, 5, 6, 7, 8))
        f8 = tuple(server._session_frontier_ids(p8, s8))
        cache = env.model.make_cache()
        p_logits = env.model(mx.array([p8], dtype=mx.int32), cache=cache)[:, -1, :]
        p_gdn = [(len(p8), snapshot_untrimmable_cache(cache), None)]
        f_logits = env.model(mx.array([[5, 1, 2]], dtype=mx.int32), cache=cache)[:, -1, :]
        donor = env.bank.put(
            **env.base_put, token_ids=list(f8) + [5, 1, 2], cache=cache, logits=f_logits, hidden=None,
            keep_live_ref=False, session_id=None, policy_fingerprint=FP_RAW, snapshot_epoch=len(p8) + 3,
            gdn_boundaries=p_gdn, boundary_logits=(len(p8), p_logits),
            boundary_aux_state={len(p8): {BLOCK_DRAFT_RING_AUX_KEY: _packed_ring(0, len(p8))}},
        )
        assert donor is not None and not donor.live_ref_only
        gen_2100 = [2] * 2100

        def _clone_bd(_rt, ids, *, restored_cache, restored_length, on_prompt_prefilled, final_state_out, **_kw):
            assert restored_length == len(ids) and on_prompt_prefilled is None
            fl = env.model(mx.array([gen_2100], dtype=mx.int32), cache=restored_cache)[:, -1, :]
            end = len(ids) + len(gen_2100)
            tail = mx.ones((1, 1, 2048, 4), dtype=mx.float32)
            ring = SimpleNamespace(
                keys=[tail], values=[tail], start=end - 2048, end=end,
                window=2048, bounded=True, _producer_identity=drafter.producer_identity,
            )
            final_state_out.update(trunk_cache=restored_cache, logits=fl, ring=ring)
            return _fake_bd_result(len(ids), gen_2100)

        monkeypatch.setattr("mtplx.block_draft.generate_block_draft", _clone_bd)
        out = _call_solo_bd(env, p8, s8, owner=None, restore_mode="clone", commit_prompt=False)
        assert out is not None and out.stats.cached_tokens == len(p8)
        assert out.final_state is not None and out.final_state.prompt_block_draft_ring is not None
        vals = server._generation_final_bank_values(
            env.state, out.final_state, prompt_ids=list(f8), final_token_ids=list(f8) + gen_2100,
        )
        toks = vals.pop("token_ids")
        assert env.bank.put(
            **env.base_put, token_ids=toks, keep_live_ref=False, session_id=None,
            policy_fingerprint=FP_RAW, snapshot_epoch=len(toks), **vals,
        ) is not None
        env.bank._entries.pop(donor.token_ids, None)
        env.rt._mtplx_block_draft_ring_cache.clear()
        entry_out: dict = {}
        hit = _restore_block_draft_near_prefix(
            env.rt, p8, list(f8), session_bank=env.bank, session_id=None, base_hidden_variant="post_norm",
            template_hash="tmpl-q4", policies_to_try=("committed",), draft_head_identity="h1",
            policy_fingerprint=FP_RAW, min_restore_tokens=0, vision_splice=s8, inside_image=None,
            cache_factory=env.model.make_cache, entry_out=entry_out, retry_drafter=drafter,
        )
        assert hit is not None and hit[1] == len(p8) and entry_out.get("ring") is not None


def test_fast_append_private_mtp_guards_and_zero_extract_expense(monkeypatch):
    """Owner-first fast-append merges _active_mtp_cache only when every private MTP history is
    proven aligned without extracting active tensors, keeps steady-state ticks free, and stays
    safe across mixed, unaligned, empty, switched-AR, and cancelled histories."""
    import mtplx.models.qwen4_exp as qwen4_exp

    monkeypatch.setattr("mtplx.one_copy.one_copy_store_cache", lambda cache: bool(cache))

    def _setup_seeded_owner_and_peer(env, *, peer_has_mtp: bool = True):
        p_img, s_img = _prompt_with_images(530, (951,))
        p_peer, s_peer = _prompt_with_images(516, (952,))
        env.bank_solo_block(p_img, s_img, "own", [5, 1, 2, 3])
        p0, p0_st, _ = env.prefill(1, p_peer, owner="peer", splice=s_peer, max_tokens=4)
        env.step([(p0, p0_st)], rounds=1)
        env.postcommit(p0, p0_st, p_peer, s_peer, "peer")
        own, own_st, _ = env.prefill(2, p_img, owner="own", splice=s_img, max_tokens=8)
        env.step([(own, own_st)], rounds=1)  # Solo AR seed -> _active_mtp_cache is None, aligned private MTP
        assert env.driver._active_slot_ids == (2,) and env.driver._active_mtp_cache is None
        peer, peer_st, _ = env.prefill(3, p_peer, owner="peer", splice=s_peer, max_tokens=8)
        if not peer_has_mtp:
            env.driver._slot_single_mtp_caches.pop(3, None)
        return own, own_st, peer, peer_st, len(p_img), len(p_peer)

    # 1) Valid aligned owner-first fast-append merges without extract_qwen4_slot_cache,
    # and steady-state same-IDs ticks skip _cohort_has_mtp completely.
    orig_extract = qwen4_exp.extract_qwen4_slot_cache
    orig_merge = qwen4_exp.merge_qwen4_caches
    with _env(compute_mode="smode_std") as env:
        _, _, _, _, _, p_len = _setup_seeded_owner_and_peer(env)
        extracts = []
        monkeypatch.setattr(qwen4_exp, "extract_qwen4_slot_cache", lambda *a, **kw: (extracts.append(1), orig_extract(*a, **kw))[1])
        env.driver._sync_active_cohort((2, 3))
        monkeypatch.setattr(qwen4_exp, "extract_qwen4_slot_cache", orig_extract)
        assert extracts == [] and env.driver._active_slot_ids == (2, 3)
        assert env.driver._active_mtp_cache is not None
        assert env.driver._active_mtp_cache[0].offsets == [0, p_len - 1]
        checks = []
        orig_has = env.driver._cohort_has_mtp
        monkeypatch.setattr(env.driver, "_cohort_has_mtp", lambda *a, **kw: (checks.append(1), orig_has(*a, **kw))[1])
        env.driver._sync_active_cohort((2, 3))
        assert checks == []

    # 2) Mixed / unaligned / empty / switched-AR / cancelled histories refuse merge with 0 merge allocs.
    for case in (
        "mixed", "unaligned_owner", "unaligned_peer", "tag_mismatch",
        "empty_mtp", "empty_trunk", "switched_ar", "cancelled", "cancel_event", "memory_stop",
    ):
        with _env(compute_mode="smode_std") as env:
            own, _, peer, _, p_img_len, _ = _setup_seeded_owner_and_peer(env, peer_has_mtp=(case != "mixed"))
            if case == "unaligned_owner":
                env.driver._slot_mtp_position_bases.pop(2, None)
                env.driver._tag_mtp_position_base(env.driver._slot_single_mtp_caches[2], 0)
            elif case == "unaligned_peer":
                env.driver._slot_single_mtp_caches[3][0].kv.offset -= 1
            elif case == "tag_mismatch":
                env.driver._tag_mtp_position_base(env.driver._slot_single_mtp_caches[2], p_img_len - 1)
            elif case == "empty_mtp":
                env.driver._slot_single_mtp_caches[2] = []
            elif case == "empty_trunk":
                env.driver._active_cache[0].offsets[0] = 0
                env.driver._slot_mtp_position_bases.pop(2, None)
                env.driver._tag_mtp_position_base(env.driver._slot_single_mtp_caches[2], 0)
            elif case == "switched_ar":
                peer.metadata["generation_kwargs"]["generation_mode"] = "ar"
            elif case == "cancelled":
                own.stop_reason = StopReason.CANCELLED
            elif case == "cancel_event":
                own.cancel_event.set()
            elif case == "memory_stop":
                own.metadata["memory_stop"] = True

            merges = []
            monkeypatch.setattr(qwen4_exp, "merge_qwen4_caches", lambda *a, **kw: (merges.append(1), orig_merge(*a, **kw))[1])
            env.driver._sync_active_cohort((2, 3))
            monkeypatch.setattr(qwen4_exp, "merge_qwen4_caches", orig_merge)
            assert merges == [] and env.driver._active_mtp_cache is None, case
            if case in ("mixed", "switched_ar", "unaligned_peer"):
                assert 2 in env.driver._slot_single_mtp_caches and env.driver._slot_mtp_position_bases.get(2) == p_img_len
                if case in ("switched_ar", "unaligned_peer"):
                    assert 3 not in env.driver._slot_single_mtp_caches
            else:
                assert 3 in env.driver._slot_single_mtp_caches and 2 not in env.driver._slot_single_mtp_caches
            # After releasing cancelled owner, surviving warm peer recovers active MTP cleanly.
            if case == "cancelled":
                env.driver.release_slot(2)
                env.driver._sync_active_cohort((3,))
                assert env.driver._active_mtp_cache is not None and env.driver._active_slot_ids == (3,)
