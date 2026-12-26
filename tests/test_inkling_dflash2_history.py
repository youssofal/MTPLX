"""CPU proofs for paired target and projected draft cache checkpoints."""

from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.cache_bank import SessionBankColdTier
from mtplx.cache_state import snapshot_cache
from mtplx.models.inkling import batch_generation as batch, generation
from mtplx.models.inkling.dflash2 import DFlash2Bridge
from mtplx.models.inkling.dflash2.history import prompt_bank
from mtplx.models.inkling.dflash2.model import ContextKv
from mtplx.models.inkling.dflash2.tree import TreeCalib
from mtplx.models.inkling.runtime import InklingRuntime
from mtplx.sampling import SamplerConfig
from mtplx.session_bank import SessionBank
from mtplx.server.openai import _generation_final_bank_values
from mtplx.vision.splice import VisionSplice, vision_bank_key_ids
from tests.test_inkling_dflash2_integration_cpu import (
    _StubBundledDrafter, _TinyInklingRuntime, _make_tiny_dflash2_drafter, _make_tiny_inkling_model,
)
from tests.test_inkling_one_copy_store import RUNTIME, _bank, _conversation


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _tiny():
    model, cfg = _make_tiny_inkling_model()
    draft, _, _ = _make_tiny_dflash2_drafter(cfg["text_config"], sliding_window=80)
    rt = _TinyInklingRuntime(model, dflash2=DFlash2Bridge(draft, max_tree_width=4),
                            drafter=_StubBundledDrafter())
    rt.backend_id = "inkling2_loop"
    rt.one_copy_store = rt.session_restore_uses_bank_boundary = True
    rt.note_session_restore_decline = InklingRuntime.note_session_restore_decline
    return rt


def _generate(rt, ids, bank=None, *, splice=None, session="a", **changes):
    kwargs = dict(
        max_tokens=5, sampler=SamplerConfig(temperature=0), depth=None, seed=13,
        stop_token_ids=set(), token_callback=None, prefill_callback=None,
        session_bank=bank, session_id=session, session_restore_mode="reference",
        session_template_hash=None, session_draft_head_identity=None,
        session_policy_fingerprint=None, capture_final_state=True,
        commit_prompt_state_to_bank=True, vision_splice=splice, constraint=None,
        abort_check=None, first_token_logprobs_top_k=None, store_prefix_snapshot=False,
    )
    kwargs.update(changes)
    return generation.generate(rt, ids, **kwargs)


def test_prompt_reply_fork_and_final_pending_token():
    rt, bank = _tiny(), _bank()
    ids = [i % 89 for i in range(95)]
    cold = _generate(rt, ids, bank)
    assert cold.stats.session_prompt_prefix_bank_commit["stored"]
    final = cold.final_state
    answer = ids + cold.tokens
    saved = bank.longest_prefix(ids).boundary_aux_state[len(ids)]["block_draft_ring"]["keys"][0]
    assert final.final_block_draft_ring["end"] == final.final_trunk_cache[0].offset == len(answer)
    state = SimpleNamespace(runtime=rt)
    values = _generation_final_bank_values(state, final, prompt_ids=ids, final_token_ids=answer)
    entry = bank.put(runtime=rt, keep_live_ref=True, session_id="a", hidden_variant="post_norm",
                     mtp_history_policy="cycle", snapshot_epoch=len(answer), **values)
    assert set(entry.boundary_aux_state) == {len(ids), len(answer)}
    inherited = entry.boundary_aux_state[len(ids)]["block_draft_ring"]["keys"][0]
    assert saved is not inherited and np.shares_memory(saved, inherited)
    repeat = _generate(rt, ids, bank, session="child")
    assert repeat.stats.cached_tokens == len(ids)
    assert repeat.stats.inkling_draft_sampling["history"]["restored_rows"] == 80
    assert repeat.tokens == cold.tokens
    np.testing.assert_array_equal(repeat.final_state.final_logits, final.final_logits)
    for x, y in zip(repeat.final_state.final_block_draft_ring["keys"], final.final_block_draft_ring["keys"]):
        np.testing.assert_array_equal(x, y)
    more = _generate(rt, answer + [3], bank)
    assert more.stats.cached_tokens == len(answer)
    assert more.stats.inkling_target_draw == "dflash2_tree_verify"
    assert more.stats.inkling_draft_sampling["history"]["restored_at"] == len(answer)
    assert more.tokens == _generate(rt, answer + [3]).tokens


@pytest.mark.parametrize("reply_len, needs_anchor", [(5, False), (17, True), (81, True)])
def test_short_prompt_fork_after_reply(reply_len, needs_anchor):
    rt, bank = _tiny(), _bank()
    ids = list(range(69))
    # Plain chat skips the separate prompt lease. Only the reply is published.
    cold = _generate(rt, ids, bank, max_tokens=reply_len, store_prefix_snapshot=None,
                     commit_prompt_state_to_bank=False)
    assert len(cold.tokens) == reply_len and bank.longest_prefix(ids) is None
    answer = ids + cold.tokens
    values = _generation_final_bank_values(SimpleNamespace(runtime=rt), cold.final_state,
                                           prompt_ids=ids, final_token_ids=answer)
    entry = bank.put(runtime=rt, keep_live_ref=True, session_id="a", hidden_variant="post_norm",
                     mtp_history_policy="cycle", snapshot_epoch=len(answer), **values)
    retry = _generate(rt, ids, bank, session="child", commit_prompt_state_to_bank=False)
    assert retry.stats.cached_tokens == 68 and retry.stats.new_prefill_tokens == 1
    history = retry.stats.inkling_draft_sampling["history"]
    assert history["actual"] == "dflash2" and history["restored_rows"] == 68
    assert retry.stats.draft_total_rounds and retry.tokens == cold.tokens[:5]
    assert set(entry.boundary_aux_state) == ({68, len(answer)} if needs_anchor else {len(answer)})


def test_frozen_rows_share_only_saved_storage_and_keep_signed_zero():
    rt = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="test"))
    bank, n = _bank(), 16
    ctx = ContextKv(1, 1, 1, n, dtype=mx.float32)
    zero = mx.full((1, 1, n, 1), -0.0)
    ctx.append([(zero, zero)], record_undo=False)
    ids = list(range(n))
    args = dict(runtime=rt, token_ids=ids, logits=mx.ones((1, 16)), hidden=None,
                keep_live_ref=True, session_id="a", snapshot_epoch=n)
    other = {n: {"unrelated": [mx.ones((1,))]}}
    view = prompt_bank(rt, bank, ctx, n, {})
    entry = view.put(cache=_conversation(n), boundary_aux_state=other, **args)
    assert set(other[n]) == {"unrelated"}
    aux = entry.boundary_aux_state[n]
    saved = aux["block_draft_ring"]["keys"][0]
    assert not np.shares_memory(saved, ctx._keys[0])
    assert not np.shares_memory(other[n]["unrelated"][0], aux["unrelated"][0])
    assert np.signbit(np.asarray(saved)).all()

    fresh = ContextKv(1, 1, 1, n, dtype=mx.float32)
    view = prompt_bank(rt, bank, fresh, n, {})
    restored = view.restore(rt, ids, mode="reference", session_id="a")
    assert restored.restore_mode == "reference_lease"
    assert not np.shares_memory(saved, fresh._keys[0])
    second = view.put(cache=restored.cache, **args)
    reused = second.boundary_aux_state[n]["block_draft_ring"]["keys"][0]
    assert saved is not reused and np.shares_memory(saved, reused)
    fresh._keys[0][:] = 1
    saved[:] = 2
    assert np.signbit(np.asarray(reused)).all()


def test_long_restore_on_media_keys_and_ssd(tmp_path):
    n, window = 16370, 128
    ids = [1] * (n - 3) + [3, 3, 1]
    def keyed(digest):
        media = VisionSplice(3, mx.ones((2, 4)), image_digests=(digest,), pad_counts=(2,))
        return vision_bank_key_ids(ids, media)

    def ring():
        return ContextKv(1, 1, 1, window, dtype=mx.float32)

    def append(ctx, rows):
        values = mx.arange(ctx.logical_len, ctx.logical_len + rows, dtype=mx.float32).reshape(1, 1, rows, 1)
        ctx.append([(values, -values)], record_undo=False)

    rt = SimpleNamespace(**vars(RUNTIME), dflash2=SimpleNamespace(history_identity="weights-a"))
    bank, ctx = _bank(), ring()
    append(ctx, n - 7)
    append(ctx, 7)
    view = prompt_bank(rt, bank, ctx, n, {})
    view.freeze()
    append(ctx, 31)  # The private batch tail advanced before a cancelled slot published.
    cache = _conversation(n)
    entry = view.put(runtime=rt, token_ids=keyed(12), cache=cache, logits=mx.ones((1, 16)),
                     hidden=None, keep_live_ref=True, session_id="a", snapshot_epoch=n)
    assert entry.lease_aux_nbytes >= ctx.nbytes
    cold = SessionBankColdTier(base_dir=tmp_path / "ssd", mode="on", min_prefix_tokens=2)
    try:
        disk = SessionBank(max_bytes=1 << 28, per_session_max_bytes=1 << 28, cold_tier=cold)
        disk.put_snapshot(runtime=rt, token_ids=keyed(12), cache_snapshot=snapshot_cache(cache),
                          logits=entry.logits, hidden=None, snapshot_epoch=n,
                          boundary_aux_state=entry.boundary_aux_state)
        assert cold.flush(timeout_s=5)
        disk.clear()
        # A longer tool prompt restores the SSD entry as a donor. Its frozen
        # storage should already be shareable before an exact re-publication.
        from mtplx.session_bank import _clone_boundary_aux
        partial = prompt_bank(rt, disk, ring(), n + 1, {}).restore(rt, keyed(12) + [4])
        assert partial.ssd_cache_hit
        donor = partial.entry.boundary_aux_state[n]
        copied = _clone_boundary_aux(donor)
        old, new = (a["block_draft_ring"]["keys"][0] for a in (donor, copied))
        assert old is not new and np.shares_memory(old, new)
        disk.clear()
        restored = ring()
        view = prompt_bank(rt, disk, restored, n, {})
        hit = view.restore(rt, keyed(12))
        assert hit.ssd_cache_hit
        assert restored.logical_len == n and restored.write_idx == 7
        np.testing.assert_array_equal(restored.ordered_kv(0)[0].reshape(-1), np.arange(n - window, n))
        live = view.put(runtime=rt, token_ids=keyed(12), cache=hit.cache, logits=entry.logits,
                        hidden=None, keep_live_ref=True, session_id="a", snapshot_epoch=n)
        original = hit.entry.boundary_aux_state[n]["block_draft_ring"]["keys"][0]
        saved = live.boundary_aux_state[n]["block_draft_ring"]["keys"][0]
        assert saved is not original and np.shares_memory(saved, original)
        assert not np.shares_memory(saved, restored._keys[0])
    finally:
        cold.close()
    for delta in (0, 1, 16, 17, 63, 64, window):
        fresh, receipt = ring(), {}
        view = prompt_bank(rt, bank, fresh, n + delta, receipt)
        assert view.restore(rt, keyed(12) + [1] * delta, mode="clone") is not None
        assert fresh.stored == (window if delta < window else 0)
        assert fresh.write_idx == (7 if delta < window else 0)
        if delta == window:
            fresh.advance_empty(n)
        append(fresh, delta)
        k, v, start = fresh.ordered_kv(0)
        assert start == n + delta - window
        np.testing.assert_array_equal(k.reshape(-1), np.arange(start, n + delta))
        np.testing.assert_array_equal(v, -k)
    assert view.restore(rt, keyed(13), mode="clone") is None
    payload = entry.boundary_aux_state[n]["block_draft_ring"]
    for key, wrong in (("end", n + 1), ("window", 32), ("write_idx", window),
                       ("producer_identity", "weights-b"),
                       ("token_hash", "other"), ("keys", [mx.zeros(k.shape, dtype=mx.float16)])):
        original = payload[key]
        payload[key] = wrong
        fresh = ring()
        assert prompt_bank(rt, bank, fresh, n, {}).restore(rt, keyed(12)) is not None
        assert not fresh.stored
        payload[key] = original


def test_deferred_batch_restores_private_prompt_windows():
    rt, bank = _tiny(), _bank()
    requests = [
        batch.InklingBatchRequest(str(i), tuple((j + i) % 89 for j in range(83 + i)), 4,
                                  SamplerConfig(temperature=0), session_id=str(i), session_bank=bank,
                                  stop_token_ids=frozenset())
        for i in range(2)
    ]
    cold = batch.generate_batch(rt, requests)
    warm = batch.generate_batch(rt, requests)
    for first, second, req in zip(cold, warm, requests):
        assert first.tokens == second.tokens
        assert sum(first.stats.prefill_forwards["rows"]) == len(req.prompt_ids)
        assert first.stats.prefill_total_steps == len(first.stats.prefill_forwards["rows"])
        assert first.stats.prefill_native_steps == 0
        assert second.stats.prefill_total_steps == 0 and second.stats.prefill_native_pct is None
        assert second.stats.cached_tokens == len(req.prompt_ids)
        assert second.stats.inkling_draft_sampling["history"]["restored_rows"] == 80
        assert second.stats.inkling_draft_sampling["drafter"] == "dflash2"


def test_hidden_seed_precedes_prompt_save_and_deferred_freeze(monkeypatch):
    rt, bank = _tiny(), _bank()
    # A runtime returning the final taps without feeding the streaming observer.
    for module in (generation, batch):
        monkeypatch.setattr(module, "observe_dflash2_prefill", lambda *a, **kw: nullcontext())
    solo = _generate(rt, [3], bank, max_tokens=1, capture_final_state=False)
    req = batch.InklingBatchRequest("b", (4,), 1, SamplerConfig(temperature=0),
                                    session_id="b", session_bank=bank)
    grouped, = batch.generate_batch(rt, [req])
    for result in (solo, grouped):
        history = result.stats.inkling_draft_sampling["history"]
        assert history["stored"] == 1 and history["saved"]


def test_peer_keeps_bundled_draft_after_missing_taps(tmp_path, monkeypatch):
    from tests.test_inkling_mtp_batch import _tiny_drafter

    monkeypatch.setenv("MTPLX_INKLING_BATCH_FAST_VERIFY", "force")
    rt = _tiny()
    rt.drafter = _tiny_drafter(tmp_path, rt.model)
    active = []
    for i, limit in enumerate((2, 4)):
        req = batch.InklingBatchRequest(str(i), (1, 2, 3 + i), limit, SamplerConfig(temperature=0))
        slot = batch._BatchSlot(req, stop_tokens=frozenset())
        batch._prefill_slot(rt, slot)
        active.append(slot)
    active[1].dflash_ctx = None
    batch._observe_mixed_round(rt, active, [], [1, 1])
    assert active[0].dflash_history["decline"] == "missing_batch_taps"
    cache = batch.merge_inkling_caches([slot.cache for slot in active])
    survivors, finished = batch._step_batch_round(rt, active, cache, effective_depth=2)
    assert survivors == active[1:] and finished == active[:1]
    assert all(kv.offset.tolist() == [4] for kv in cache[rt.trunk_entries:-1])


def test_interrupted_turn_and_mixed_round_advance_only_the_kept_rows(monkeypatch):
    rt, bank = _tiny(), _bank()
    ids = [i % 71 for i in range(87)]
    streamed = []
    interrupted = _generate(rt, ids, bank, token_callback=streamed.extend,
                            abort_check=lambda: len(streamed) > 1)
    assert interrupted.tokens == streamed
    retry = _generate(rt, ids, bank)
    assert retry.stats.inkling_draft_sampling["history"]["restored_rows"] == 80
    assert retry.tokens == _generate(rt, ids).tokens

    ctx = rt.dflash2.make_context()
    ctx.advance_empty(88)
    slots = [SimpleNamespace(dflash_ctx=None), SimpleNamespace(dflash_ctx=ctx)]
    features = [mx.random.normal((2, 4, 64), key=mx.random.key(i)) for i in rt.dflash2.capture_ids]
    submitted = set()
    submit = mx.async_eval
    def record(*arrays):
        submitted.update(map(id, arrays))
        submit(*arrays)
    monkeypatch.setattr(mx, "async_eval", record)
    batch._observe_mixed_round(rt, slots, features, [1, 2])
    assert all(id(a) in submitted for a in ctx._keys + ctx._values)
    reference = rt.dflash2.make_context()
    reference.advance_empty(88)
    rt.dflash2.observe_committed([f[1:, :2] for f in features], reference)
    assert ctx.logical_len == 90
    for layer in range(ctx.num_layers):
        for a, b in zip(ctx.ordered_kv(layer)[:2], reference.ordered_kv(layer)[:2]):
            np.testing.assert_allclose(a, b, atol=1e-6)


def test_late_cancel_commits_anchor_once_and_never_streams_the_verified_tail(monkeypatch):
    rt, bank = _tiny(), _bank()
    ids = list(range(35))
    original = rt.dflash2_verifier.verify
    cancelled = False
    def cancel_in_verify(*args, **kwargs):
        nonlocal cancelled
        result = original(*args, **kwargs)
        cancelled = True
        return result
    monkeypatch.setattr(rt.dflash2_verifier, "verify", cancel_in_verify)
    streamed = []
    result = _generate(rt, ids, bank, token_callback=streamed.extend, abort_check=lambda: cancelled)
    assert len(result.tokens) == 1 and result.tokens == streamed
    assert result.stats.context_copy_accepted_tokens == 0
    final = result.final_state
    assert final.final_block_draft_ring["end"] == final.final_trunk_cache[0].offset == len(ids) + 1
    assert final.final_hidden.shape[1] == 1


def test_real_image_restore_and_changed_pixels():
    rt, bank = _tiny(), _bank()
    ids = [1, 2, 92, 92] + list(range(81))
    def image(digest):
        return VisionSplice(92, mx.random.normal((2, 64), key=mx.random.key(digest)),
                            image_digests=(digest,), pad_counts=(2,))
    cold = _generate(rt, ids, bank, splice=image(5))
    repeat = _generate(rt, ids, bank, splice=image(5))
    assert repeat.tokens == cold.tokens
    assert repeat.stats.inkling_draft_sampling["history"]["restored_rows"] == 80
    changed = _generate(rt, ids, bank, splice=image(7))
    assert changed.stats.cached_tokens <= 2
    assert changed.stats.inkling_draft_sampling["history"]["restored_rows"] == 0
    reference = _generate(rt, ids, splice=image(7))
    np.testing.assert_array_equal(changed.final_state.final_logits, reference.final_state.final_logits)


def test_retokenized_image_tool_history_advances_once_and_restores(monkeypatch):
    from mtplx.server import openai
    from tests.test_one_copy_postcommit import _state

    rt, bank = _tiny(), _bank()
    state = _state(bank, one_copy=True)
    state.runtime = rt
    state.backend_descriptor = SimpleNamespace(backend_id=rt.backend_id, mtp_history_policy="cycle")
    state.template_hash = state.draft_head_identity = None
    ids = [1, 2, 92, 92, *range(81)]
    def image():
        return VisionSplice(92, mx.ones((2, 64)), image_digests=(83,), pad_counts=(2,))

    _generate(rt, ids, bank, splice=image(), session_policy_fingerprint="fp")
    history = ids + [41, 42, 43]
    monkeypatch.setattr(openai, "_history_ids_for_postcommit", lambda *a, **kw: (history, image()))
    calls = []
    forward = rt.forward_ar
    def count(tokens, **kw):
        calls.extend(tokens.reshape(-1).tolist())
        return forward(tokens, **kw)
    monkeypatch.setattr(rt, "forward_ar", count)
    receipt = openai._store_retokenized_history_snapshot(
        state, session_id="a", messages=[], assistant_content="edited", thinking_enabled=True,
        policy_fingerprint="fp",
    )
    assert receipt["stored"] and receipt["mode"] == "retokenized_history"
    assert receipt["inkling_draft_history"]["saved"]
    assert receipt["inkling_draft_history"]["restored_at"] == len(ids)
    assert calls == history[len(ids):]
    result = _generate(rt, history + [12], bank, splice=image(), session_policy_fingerprint="fp")
    assert result.stats.cached_tokens == len(history)
    assert result.stats.inkling_draft_sampling["history"]["restored_rows"] == 80
    assert result.tokens == _generate(rt, history + [12], splice=image()).tokens


def test_service_replies_keep_ragged_target_and_draft_state_after_filter(tmp_path, monkeypatch):
    from mtplx.models.inkling.model import temporal_order_kv
    from mtplx.server import openai
    from tests.test_inkling_mtp_batch import _tiny_drafter
    from tests.test_one_copy_postcommit import _state

    rt, bank = _tiny(), _bank()
    rt.drafter = _tiny_drafter(tmp_path, rt.model)
    state = _state(bank, one_copy=True)
    state.runtime = rt
    state.backend_descriptor = SimpleNamespace(backend_id=rt.backend_id, mtp_history_policy="cycle")
    state.template_hash = state.draft_head_identity = None
    service = batch.InklingMTPBatchService(state, batch_wait_s=0, auto_schedule=False)
    prompts = [[1, 2, 92, 92, *range(79)], [4, *range(89)]]
    def image(i):
        if i == 0:
            return VisionSplice(92, mx.ones((2, 64)), image_digests=(8,), pad_counts=(2,))

    def rows(cache):
        return temporal_order_kv(cache) if hasattr(cache, "max_size") else cache.state

    futures = [service.submit(batch.InklingBatchRequest(
        str(i), tuple(ids), n, SamplerConfig(temperature=0), session_bank=bank, session_id=str(i),
        session_policy_fingerprint="fp", vision_splice=image(i), stop_token_ids=frozenset(),
    )) for i, (ids, n) in enumerate(zip(prompts, (4, 8)))]
    assert service.pump_once()
    for i, (future, ids) in enumerate(zip(futures, prompts)):
        generated = future.result(timeout=1)
        final = generated["_final_state"]
        answer = ids + generated["tokens"]
        assert final and final.safe_to_commit
        assert generated["stats"]["inkling_draft_sampling"]["history"]["reply_rows"] == 80
        assert final.final_block_draft_ring["end"] == len(answer)
        assert all(getattr(c, "offset", len(answer)) == len(answer) for c in final.final_trunk_cache)
        cold = _generate(rt, ids, _bank(), splice=image(i), max_tokens=len(generated["tokens"]))
        assert cold.tokens == generated["tokens"]
        np.testing.assert_allclose(final.final_logits, cold.final_state.final_logits, atol=2e-5)
        for got, want in zip(final.final_trunk_cache[rt.trunk_entries:],
                             cold.final_state.final_trunk_cache[rt.trunk_entries:], strict=True):
            for a, b in zip(rows(got), rows(want), strict=True):
                np.testing.assert_allclose(a, b, atol=2e-5)
        monkeypatch.setattr(openai, "_history_ids_for_postcommit", lambda *a, **kw: (answer, image(i)))
        stored = openai._store_generation_final_history_snapshot(
            state, session_id=str(i), prompt_ids=ids, generated=generated, messages=[],
            assistant_content="tool", thinking_enabled=True, policy_fingerprint="fp", prompt_vision_splice=image(i),
        )
        assert stored["stored"] and stored["mode"] == "generation_final_exact"
        warm = _generate(rt, answer + [17], bank, session=str(i), splice=image(i), session_policy_fingerprint="fp")
        assert warm.stats.cached_tokens == len(answer) and warm.stats.new_prefill_tokens == 1
        assert warm.stats.inkling_draft_sampling["history"]["restored_rows"] == 80
        assert warm.tokens == _generate(rt, answer + [17], splice=image(i)).tokens


def test_cancelled_batch_returns_consumed_lease_without_reply():
    rt, bank, stop = _tiny(), _bank(), Event()
    ids = list(range(82))
    cold = _generate(rt, ids, bank)
    seen = []
    def cancel(tokens):
        seen.extend(tokens)
        if len(seen) > 1:
            stop.set()
    requests = [
        batch.InklingBatchRequest("a", tuple(ids), 5, SamplerConfig(temperature=0), cancel_event=stop,
                                  session_bank=bank, session_id="a", session_restore_mode="reference",
                                  token_callback=cancel, stop_token_ids=frozenset()),
        batch.InklingBatchRequest("b", (4, 5, 6), 6, SamplerConfig(temperature=0),
                                  session_bank=bank, session_id="b", stop_token_ids=frozenset()),
    ]
    cancelled, peer = batch.generate_batch(rt, requests)
    assert cancelled.finish_reason == "cancelled" and cancelled.final_state is None
    assert peer.final_state and peer.final_state.safe_to_commit
    retry = _generate(rt, ids, bank)
    assert retry.tokens == cold.tokens and retry.stats.cached_tokens == len(ids)
    assert retry.stats.inkling_draft_sampling["history"]["restored_rows"] == 80


def test_finished_row_memory_refusal_keeps_prompt_and_exposes_decline():
    rt, bank = _tiny(), _bank()
    req = batch.InklingBatchRequest("a", (1, 2, 3), 2, SamplerConfig(temperature=0),
                                    session_bank=bank, session_id="a", stop_token_ids=frozenset())
    slot = batch._BatchSlot(req, stop_tokens=frozenset())
    slot.reply_growth_check = lambda n: n == 0
    batch._prefill_slot(rt, slot)
    cache = batch.merge_inkling_caches([slot.cache])
    slot.cache = None
    batch._step_batch_round(rt, [slot], cache, effective_depth=2)
    result = slot.finalize(rt, effective_depth=2)
    assert result.final_state is None and result.stats.session_prompt_prefix_bank_commit["stored"]
    assert result.stats.decline_counters["dflash2_reply_memory_limit"] == 1


def test_prefill_steps_count_actual_cold_and_warm_forwards_and_exclude_peer_work(monkeypatch):
    from mtplx.engine.sites import prefill_step_totals
    from mtplx.generation import prefill_boundary_hook
    from mtplx.models.inkling.fast.routes import count

    rt, bank = _tiny(), _bank()
    monkeypatch.setenv("MTPLX_SUSTAINED_PREFILL", "1")
    monkeypatch.setenv("MTPLX_PREFILL_CHUNK_SIZE", "16")
    forwards, yields = [], []
    original = rt.forward_ar
    def traced(tokens, **kwargs):
        forwards.append(tokens.shape[-1])
        return original(tokens, **kwargs)
    def peer():
        yields.append(len(forwards))
        count("engine.native.w1")
        count("decode.w1")
    monkeypatch.setattr(rt, "forward_ar", traced)
    ids = [i % 89 for i in range(98)]
    total = 0
    before = prefill_step_totals()
    with prefill_boundary_hook(peer):
        for added in (None, 0, 17, 16, 1):
            if added:
                ids.extend([2] * added)
            forwards.clear()
            result = _generate(rt, ids, bank, max_tokens=1, capture_final_state=False)
            stats = result.stats
            assert stats.prefill_forwards.get("rows", []) == forwards
            assert sum(forwards) == stats.new_prefill_tokens
            assert stats.prefill_total_steps == len(forwards)
            if forwards:
                assert stats.prefill_native_steps == stats.prefill_native_pct == 0
                assert stats.decline_counters["inkling_prefill_non_native"] == len(forwards)
            else:
                assert added == 0 and stats.prefill_native_pct is None
            total += len(forwards)
    assert len(yields) > 1
    assert prefill_step_totals() == (before[0], before[1] + total)


def test_tool_tail_publishes_before_unrelated_peer_drains():
    from mtplx.engine_session import EngineSession
    from mtplx.model_scheduler import ModelWorkScheduler
    from mtplx.server import openai

    owner = ModelWorkScheduler(name="inkling-tool-tail")
    state = SimpleNamespace(model_scheduler=owner)
    service = batch.InklingMTPBatchService(state, batch_wait_s=0, auto_schedule=False)
    session = EngineSession("tool")
    order = []

    def submit(name, count):
        return service.submit(batch.InklingBatchRequest(
            name, tuple(range(82)), count, SamplerConfig(temperature=0), stop_token_ids=frozenset(),
        ))

    def enqueue_writer(done):
        tail = session.begin_response_tail()
        assert not session.wait_for_response_tail(0)["finished"]

        def publish():
            assert owner.is_owner_thread()
            order.append("published")
            session.end_response_tail(tail, {"stored": True})
            def encode():
                order.append("image")
                submit("continuation", 2).add_done_callback(continued)

            owner.submit_foreground(encode, batch_key="inkling.vision", priority=2)

        def continued(_):
            order.append("continued")
            owner.submit_foreground(lambda: order.append("other"), batch_key="chat.stream", priority=1)

        owner.submit_foreground(publish, batch_key="postcommit.stream.final:tool",
                                priority=openai._stream_final_commit_priority(done.result()["stats"]))

    def pump():
        with mx.stream(mx.cpu):
            state.runtime = _tiny()
            service._pump()

    try:
        tool, peer = submit("tool", 3), submit("peer", 18)
        tool.add_done_callback(enqueue_writer)
        peer.add_done_callback(lambda _: order.append("peer"))
        owner.submit_foreground(pump).result(timeout=10)
        owner.submit_foreground(lambda: None).result(timeout=3)
        assert len(tool.result()["tokens"]) == 3 and len(peer.result()["tokens"]) == 18
        assert order == ["published", "image", "continued", "peer", "other"]
    finally:
        owner.shutdown(wait=True, cancel_futures=True)


def test_late_images_keep_order_across_a_tool_turn_and_changed_pixels():
    rt, bank = _tiny(), _bank()
    service = batch.InklingMTPBatchService(SimpleNamespace(runtime=rt), batch_wait_s=0, auto_schedule=False)
    images, arrivals = [], []
    ids = [1, 92, 92, *range(27), 92, *range(66)]

    def media(last):
        rows = mx.concatenate([mx.random.normal((n, 64), key=mx.random.key(d))
                               for n, d in ((2, 12), (1, last))])
        return VisionSplice(92, rows, image_digests=(12, last), pad_counts=(2, 1))

    def submit(name, prompt, count, **kw):
        return service.submit(batch.InklingBatchRequest(
            name, tuple(prompt), count, SamplerConfig(temperature=0), stop_token_ids=frozenset(), **kw,
        ))

    def arrive(_):
        if not arrivals:
            image = media(23)
            images.append(image)
            arrivals.append(submit("image", ids, 4, session_id="a", session_bank=bank, vision_splice=image))

    peer = submit("text", list(range(81)), 18, token_callback=arrive)
    first = submit("first", list(range(87)), 9)
    assert service.pump_once()
    assert len(first.result()["tokens"]) == 9 and len(peer.result()["tokens"]) == 18
    reply = arrivals[0].result()
    assert reply["stats"]["active_batch_size"] == 3
    assert reply["stats"]["inkling_draft_sampling"]["drafter"] == "dflash2"
    solo = _generate(rt, ids, splice=media(23), max_tokens=4)
    assert reply["tokens"] == solo.tokens
    np.testing.assert_allclose(reply["_final_state"].final_logits, solo.final_state.final_logits, atol=2e-5)
    assert images[0].remaining() == 0
    # A tool continuation restores the two old images and reads just the third.
    more = ids + [5, 92, 7]
    splice = VisionSplice(92, mx.concatenate([images[0].embeddings, mx.ones((1, 64))]),
                          image_digests=(12, 23, 42), pad_counts=(2, 1, 1))
    continuation = submit("tool", more, 3, session_id="a", session_bank=bank, vision_splice=splice)
    changed = submit("different", ids, 3, session_id="b", session_bank=bank, vision_splice=media(34))
    assert service.pump_once()
    assert continuation.result()["stats"]["cached_tokens"] == len(ids)
    assert splice.remaining() == 0
    assert changed.result()["stats"]["cached_tokens"] <= ids.index(92, 3)
    assert changed.result()["tokens"] == _generate(rt, ids, splice=media(34), max_tokens=3).tokens


def test_vision_reply_checks_order_without_replaying_the_tower(monkeypatch):
    from mtplx.server import openai
    from tests.test_one_copy_postcommit import _state

    state = _state(_bank(), one_copy=False)
    state.runtime = _tiny()
    pixels = [b"left", b"right"]
    keys = tuple(map(openai._image_content_digest, pixels))
    splice = VisionSplice(92, mx.ones((3, 64)), cursor=3, image_digests=keys, pad_counts=(2, 1))
    monkeypatch.setattr(openai, "_prepare_chat_image_parts", lambda *a: ([], pixels))
    monkeypatch.setattr(openai, "_postcommit_next_turn_prefix_ids", lambda *a, **kw: [1, 92, 2, 92, 3])
    monkeypatch.setattr(openai, "_materialize_vision_splice", lambda *a, **kw: pytest.fail("second tower pass"))
    args = dict(messages=[], assistant_content="ok", assistant_tool_calls=None, thinking_enabled=False,
                served_inkling_splice=splice)
    ids, observed = openai._history_ids_for_postcommit(state, **args)
    assert ids == [1, 92, 92, 2, 92, 3] and observed is splice and splice.cursor == 3
    pixels.reverse()
    assert openai._history_ids_for_postcommit(state, **args) == ([], None)


def test_synthetic_warmup_keeps_hardware_costs_without_training_the_next_turn():
    rt = _tiny()
    bridge = rt.dflash2
    bridge.budget.calibrate_from_buckets({4: 12., 8: 16.})
    bridge.budget._stall_cooldown = 1
    args = dict(sampler=SamplerConfig(temperature=1., top_p=1., top_k=0), max_tokens=12)
    warm = _generate(rt, list(range(45)), warmup=True, **args)
    assert warm.stats.draft_total_rounds > 0
    assert bridge.drafter.draft_replay_stats()["eager_rounds"] > 0
    assert bridge.budget.calibrated_buckets == {4: 12., 8: 16.}
    assert bridge.budget._stall_cooldown == 1 and not bridge.budget.choices
    assert bridge.calib.updates == 0
    real = _generate(rt, list(range(45)), **args)
    assert real.tokens == warm.tokens
    assert bridge.calib.updates > 0 and bridge.budget.choices


@pytest.mark.parametrize("solo_rounds", [0, 1])
def test_promotion_only_inherits_calibration_after_a_solo_round(solo_rounds):
    rt = _tiny()
    rt.dflash2.calib.observe(.2, 1, True)  # A previous turn or startup warmup.
    sampler = SamplerConfig(temperature=1., top_p=1., top_k=0)
    req = batch.InklingBatchRequest("lead", tuple(range(45)), 12, sampler, seed=13)
    peers = iter([None] * solo_rounds + [object()])
    service = SimpleNamespace(_late_peer=lambda length: next(peers))
    token = batch._SOLO_BATCH.set((service, req, None))
    try:
        with pytest.raises(batch._JoinBatch) as promoted:
            _generate(rt, list(req.prompt_ids), max_tokens=req.max_tokens, sampler=sampler)
    finally:
        batch._SOLO_BATCH.reset(token)
    slot = promoted.value.slot
    assert slot.rounds == solo_rounds
    expected = rt.dflash2.calib if solo_rounds else TreeCalib()
    assert slot.dflash_calib is not rt.dflash2.calib
    assert slot.dflash_calib.updates == expected.updates
    assert slot.dflash_calib.slope == expected.slope
    np.testing.assert_array_equal(slot.dflash_calib.intercepts, expected.intercepts)


@pytest.mark.parametrize("image_first", [False, True])
def test_lone_decoder_adopts_late_peer_without_rereading_either_prompt(image_first, monkeypatch):
    rt, bank = _tiny(), _bank()
    state = SimpleNamespace(runtime=rt, args=SimpleNamespace(scheduler_mode="serial"))
    service = batch.InklingMTPBatchService(state, batch_wait_s=0, auto_schedule=False)
    state.inkling_mtp_batch_service = service
    from mtplx.server import openai

    monkeypatch.setattr(openai, "_dashboard_in_flight_count", lambda _: 1)
    prompts = [[3, 92, 92] + list(range(86)), [6] + list(range(89))]
    if not image_first:
        prompts.reverse()
    def image(i):
        if 92 in prompts[i]:
            return VisionSplice(92, mx.ones((2, 64)), image_digests=(7,), pad_counts=(2,))

    seen, late, prefills = [[], []], [], []
    restore = generation.restore_or_prefill_prompt_state
    def counted(rt, ids, **kwargs):
        prefills.append(tuple(ids))
        return restore(rt, ids, **kwargs)

    def request(i):
        def emit(tokens):
            seen[i].extend(tokens)
            if i == 0 and len(seen[0]) >= 3 and not late:
                late.append(service.submit(request(1)))

        req = batch.InklingBatchRequest(str(i), tuple(prompts[i]), (18, 5)[i], SamplerConfig(temperature=0),
                                        seed=13, token_callback=emit, stop_token_ids=frozenset(),
                                        session_id=str(i), session_bank=bank, vision_splice=image(i))
        def solo():
            result = _generate(rt, prompts[i], bank, session=str(i), max_tokens=req.max_tokens,
                               splice=req.vision_splice, token_callback=emit)
            return {"tokens": result.tokens, "stats": result.stats.to_dict()}
        req.solo_runner = solo
        return req

    with monkeypatch.context() as patch:
        for module in (generation, batch):
            patch.setattr(module, "restore_or_prefill_prompt_state", counted)
        first = service.submit(request(0))
        assert service.pump_once()
        assert first.done() and late[0].done()
    assert prefills == list(map(tuple, prompts))
    for i, future in enumerate([first, *late]):
        answer = future.result()
        assert answer["stats"]["active_batch_size"] == 2
        assert answer["stats"]["inkling_draft_sampling"]["verify_widths"][2] > 0
        assert answer["stats"]["verify_total_rounds"] == answer["stats"]["verify_calls"]
        solo = _generate(rt, prompts[i], splice=image(i), max_tokens=(18, 5)[i])
        assert seen[i] == answer["tokens"] == solo.tokens
        np.testing.assert_allclose(answer["_final_state"].final_logits, solo.final_state.final_logits, atol=2e-5)
    assert openai._use_live_inkling_mtp_batch(state, effective_mode="mtp", kwargs={}) == (True, True)


def test_short_exact_restore_requires_every_available_projected_row():
    from mtplx.models.inkling.dflash2.history import finish_prefill

    rt = _tiny()
    for count in (10, 50):
        receipt = {}
        ctx = ContextKv(1, 1, 1, 80, dtype=mx.float32)
        ctx.advance_empty(50 - count)
        ones = mx.ones((1, 1, count, 1))
        ctx.append([(ones, ones)], record_undo=False)
        served = finish_prefill(rt, ctx, None, 50, 50, 0, receipt)
        if count == 50:
            assert served is ctx
        else:
            assert served is None and receipt["decline"] == "insufficient_rows"


def test_unknown_prompt_width_cannot_claim_a_one_row_replay():
    from mtplx.generation import _prefill_boundary
    from mtplx.models.inkling.dflash2.history import measure_prefill
    from mtplx.models.inkling.fast.routes import count

    with measure_prefill(None, None) as (progress, steps):
        count("engine.native.w1")
        count("decode.w1")
        _prefill_boundary()
        count("engine.native.w1")
        count("decode.w1")
        progress({"phase": "completed", "new_prefill_tokens": 513})
    assert steps == [(None, False), (1, True)]


def test_a_prompt_step_counts_when_our_kernels_served_it_and_nothing_fell_back():
    from mtplx.models.inkling.attention import _note_route
    from mtplx.models.inkling.dflash2.history import measure_prefill
    from mtplx.models.inkling.fast.prompt_experts import _count

    by_rule = ("prompt_glue.gate.mlx.rows", "prompt_stage.window.stock.short_prompt", "prompt_projection.router.mlx.differs")
    pieces = {  # what the kernels of one step said, and whether it counts
        ("prompt_stage.window.selected", *by_rule): True,
        ("prompt_stage.window.selected", "prompt.stock.threadgroup"): False,
        ("prompt_stage.full.selected", "prompt_glue.heads.mlx.a_new_reason"): False,
        by_rule: False,  # nothing of ours
    }
    with measure_prefill(None, None) as (progress, steps):
        for said in pieces:
            for name in said:
                _note_route(name)
            progress({"phase": "chunk", "chunk_size": 512})
        _note_route(by_rule[1])  # a short prompt: the library's attention, our experts
        _count("nvfp4.mapped.bfloat16")
        progress({"phase": "chunk", "chunk_size": 40})
    assert steps == [*((512, native) for native in pieces.values()), (40, True)]


@pytest.mark.parametrize("why", ["thread-group limit", "first use"])
def test_a_prompt_step_whose_experts_fell_back_does_not_count(monkeypatch, why):
    """The largest part of a step: a launch above this GPU's thread-group limit (#706), or one its first use refused."""
    from mtplx.models.inkling import expert_fusion as fusion
    from mtplx.models.inkling.attention import _note_route
    from mtplx.models.inkling.dflash2.history import measure_prefill

    block = SimpleNamespace(
        gate_up=SimpleNamespace(mode="nvfp4"), fusion=fusion.FusionState(fusion.ProofCache(None, None)))
    if why == "thread-group limit":
        def refused(*_args, **_how):
            raise fusion.launch_limits.GroupRefused("a launch of the experts", 1024, 704, "M1")

        monkeypatch.setattr(fusion, "_experts_forward", refused)
    else:
        monkeypatch.setattr(fusion, "unserved", lambda *_a, **_k: "grouped_rows")
        monkeypatch.setattr(fusion, "prompt_unserved", lambda *_a, **_k: None)
        monkeypatch.setattr(fusion, "_decide", lambda _state, _block, flat, _linear, stock, _variant, **_k: (
            None, "mismatch: 3 bits", stock(flat), None))
    with measure_prefill(None, None) as (progress, steps):
        for experts in (lambda: fusion.experts_forward(block, mx.zeros((1, 512, 8)), None, lambda x: x, prompt=True),
                        lambda: block.fusion.record(fusion._key("nvfp4", 512, "prompt_fast.fused"))):
            _note_route("prompt_stage.window.selected")  # the attention is ours in both steps
            experts()
            progress({"phase": "chunk", "chunk_size": 512})
    assert steps == [(512, False), (512, True)]


def test_a_mac_without_tensor_units_is_a_rule_and_a_missing_header_is_not(monkeypatch):
    from mtplx.models.inkling.dflash2.history import _BY_RULE
    from mtplx.models.inkling.fast import prompt_gemm

    x, matrix = mx.zeros((512, 64), mx.bfloat16), mx.zeros((64, 64), mx.bfloat16)
    for why, by_rule in ("no_tensor_units", True), ("headers", False):
        monkeypatch.setattr(prompt_gemm, "available", lambda why=why: (False, why))
        assert prompt_gemm._unserved(x, [matrix, matrix]) == why and (why in _BY_RULE) is by_rule


def test_cold_group_advances_between_long_prompt_reads():
    rt, bank = _tiny(), _bank()
    service = batch.InklingMTPBatchService(SimpleNamespace(runtime=rt), batch_wait_s=0, auto_schedule=False)
    events, futures = [], []
    for i in range(4):
        ids = (i, *[j % 81 for j in range(512)])
        futures.append(service.submit(batch.InklingBatchRequest(
            str(i), ids, 14, SamplerConfig(temperature=0), stop_token_ids=frozenset(),
            session_bank=bank, session_id=str(i), token_callback=lambda _, i=i: events.append(i),
        )))
    assert service.pump_once()
    assert events.index(2) > events.index(0, 1)
    assert 0 in events[events.index(2):events.index(3)]
    assert all(f.result()["stats"]["active_batch_size"] == 4 for f in futures)
    assert not service.snapshot()["admission_deferred"]


def test_aligned_reply_is_private_and_only_an_unpadded_last_bank_can_move():
    def entry(width):
        keys = mx.full((width, 1, batch.BANK_STEP, 2), -0.0)
        return SimpleNamespace(keys=keys, values=mx.ones_like(keys), _mtplx_bank_start=[0] * width,
                               _mtplx_bank_end=[batch.BANK_STEP] * width,
                               _mtplx_offset_list=[batch.BANK_STEP] * width)

    shared = entry(2)
    solo, = batch._reply_cache([shared], 1, batch.BANK_STEP)
    assert solo.step == batch.BANK_STEP
    assert not np.shares_memory(solo.keys, shared.keys)
    assert not np.shares_memory(solo.values, shared.values)
    assert np.signbit(np.asarray(solo.keys)).all()
    last = entry(1)
    keys, values = last.keys, last.values
    moved, = batch._reply_cache([last], 0, batch.BANK_STEP, transfer=True)
    assert moved.keys is keys and moved.values is values
    assert last.keys is None and last.values is None
    padded = entry(1)
    padded._mtplx_bank_start = [1]
    padded._mtplx_offset_list = [batch.BANK_STEP - 1]
    unpadded, = batch._reply_cache([padded], 0, batch.BANK_STEP, transfer=True)
    assert unpadded.offset == batch.BANK_STEP - 1
    assert not np.shares_memory(unpadded.keys, padded.keys)


def test_cancellation_at_reply_admission_avoids_the_private_tail(monkeypatch):
    rt, bank, stop = _tiny(), _bank(), Event()
    request = batch.InklingBatchRequest("a", (1, 2, 3), 2, SamplerConfig(temperature=0),
                                        session_bank=bank, session_id="a", cancel_event=stop)
    slot = batch._BatchSlot(request, stop_tokens=frozenset())
    batch._prefill_slot(rt, slot)
    slot.reply_growth_check = lambda _: stop.set() or True
    cache = batch.merge_inkling_caches([slot.cache])
    slot.cache = None
    monkeypatch.setattr(batch, "_reply_cache", lambda *a, **kw: pytest.fail("cancelled row detached"))
    batch._step_batch_round(rt, [slot], cache, effective_depth=2)
    assert slot.finalize(rt, effective_depth=2).final_state is None


def test_bundled_history_joins_the_tree_commit_before_a_mixed_round(tmp_path, monkeypatch):
    from tests.test_inkling_mtp_batch import _tiny_drafter

    rt, bank = _tiny(), _bank()
    rt.drafter = _tiny_drafter(tmp_path, rt.model)
    rt.verify_batch = InklingRuntime.verify_batch.__get__(rt)
    rt.commit_batch = InklingRuntime.commit_batch.__get__(rt)
    active = []
    for i in range(2):
        req = batch.InklingBatchRequest(str(i), tuple(range(26 + i)), 12, SamplerConfig(temperature=0),
                                        session_id=str(i), session_bank=bank)
        slot = batch._BatchSlot(req, stop_tokens=frozenset())
        batch._prefill_slot(rt, slot)
        active.append(slot)
    cache = batch.merge_inkling_caches([slot.cache for slot in active])
    commit = batch.batch_tree_commit_step

    def observe(*args, **kwargs):
        submitted = set(map(id, kwargs.get("extra_async_arrays", ())))
        for kv in cache[rt.trunk_entries:-1]:
            assert {id(kv.keys), id(kv.values)} <= submitted
        assert id(cache[-1][0]) in submitted
        commit(*args, **kwargs)

    monkeypatch.setattr(batch, "batch_tree_commit_step", observe)
    active, finished = batch._step_batch_round(rt, active, cache, effective_depth=1)
    assert not finished
    active[1].dflash_ctx = None
    active, finished = batch._step_batch_round(rt, active, cache, effective_depth=1)
    assert not finished
    ends = [len(s.prompt_ids) + len(s.tokens) - 1 for s in active]
    assert active[0].dflash_ctx.logical_len == ends[0]
    assert all(kv.offset.tolist() == ends for kv in cache[rt.trunk_entries:-1])


@pytest.mark.parametrize("late", [False, True])
def test_departure_does_not_pin_an_initial_or_promoted_result_until_drain(late):
    import gc
    import weakref

    rt, bank = _tiny(), _bank()
    service = batch.InklingMTPBatchService(SimpleNamespace(runtime=rt), batch_wait_s=0, auto_schedule=False)
    published, seen = [], []
    def watch(_):
        if published and not seen:
            gc.collect()
            seen.append(published[0]() is None)

    def add_peer(_):
        if not peer:
            peer.append(service.submit(batch.InklingBatchRequest(
                "peer", tuple(range(83)), 18, SamplerConfig(temperature=0), stop_token_ids=frozenset(),
                token_callback=watch,
            )))

    peer = []
    ids = list(range(81))
    def solo():
        result = _generate(rt, ids, bank, max_tokens=4, token_callback=add_peer)
        return {"tokens": result.tokens, "stats": result.stats.to_dict()}

    service.submit(batch.InklingBatchRequest(
        "a", tuple(ids), 4, SamplerConfig(temperature=0), session_bank=bank, session_id="a",
        stop_token_ids=frozenset(), solo_runner=solo,
    )).add_done_callback(lambda done: published.append(weakref.ref(done)))
    if not late:
        add_peer(None)
    assert service.pump_once()
    assert len(peer[0].result(timeout=1)["tokens"]) == 18
    assert seen == [True]


def test_projected_rows_cost_checkpoint_bytes_without_changing_the_hidden_payload():
    from mtplx.cache_state import snapshot_untrimmable_cache
    from mtplx.checkpoint_anchors import record_nbytes
    from mtplx.session_bank import SavedDraftRows

    bank = _bank()
    hidden = mx.zeros((1, 8))
    records = [(p, snapshot_untrimmable_cache(_conversation(p)), hidden) for p in (12, 20, 28)]
    rows = SavedDraftRows([mx.ones((1, 1, 12, 16))])
    ring = {"family": "inkling_dflash2", "keys": rows, "values": rows}
    aux = {p: {"block_draft_ring": ring} for p, _, _ in records}
    bank.checkpoint_budget_bytes = sum(map(record_nbytes, records))
    entry = bank.put(runtime=RUNTIME, token_ids=list(range(36)), cache=_conversation(36),
                     logits=mx.ones((1, 16)), hidden=hidden, gdn_boundaries=records,
                     boundary_aux_state=aux, session_id="a", snapshot_epoch=36, keep_live_ref=True)
    assert entry.gdn_boundaries and all(h.shape == hidden.shape for _, _, h in entry.gdn_boundaries)
    assert set(entry.boundary_aux_state) == {p for p, _, _ in entry.gdn_boundaries}
    used = sum(record_nbytes(r) + 2 * rows[0].nbytes for r in entry.gdn_boundaries)
    assert used <= bank.checkpoint_budget_bytes
