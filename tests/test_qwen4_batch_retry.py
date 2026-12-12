"""CPU regression for the stream's deferred commit of a short Qwen4 V3 turn."""

from threading import Lock
from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.batching.v3_scheduler import (
    Qwen4SlotExecutionState, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig,
)
from mtplx.engine_session import EngineSessionManager
from mtplx.models.qwen4_exp import ArraysCache, QSACache
from mtplx.server import openai as server
from mtplx.session_bank import SessionBank
from test_qwen4_vision_concurrency import _images


class _Rows:
    """Track target, recurrent and shifted draft positions without a model."""

    def __init__(self):
        self.calls = []
        self.model = SimpleNamespace(embed_tokens=lambda ids: ids[..., None].astype(mx.bfloat16))
        self.mtp = SimpleNamespace(fuse_and_run_history=self.history)

    def make_cache(self):
        return [QSACache(4), ArraysCache(size=2)]

    def make_mtp_cache(self):
        return [QSACache(4)]

    def history(self, hidden, embeddings, cache):
        assert hidden.shape == embeddings.shape
        kv = cache[0].kv
        kv.update_and_fetch(hidden[:, None], embeddings[:, None])

    def __call__(self, x, cache, input_embeddings=None):
        self.calls.append(x.shape[1])
        rows = self.model.embed_tokens(x) if input_embeddings is None else input_embeddings
        self.model._last_widened = rows
        self.history(rows, rows, cache)
        cache[1][0] = mx.array([[cache[0].offset]])
        cache[1][1] = mx.full((1, 1, 2, 2), float(cache[0].offset))
        return (mx.arange(8) == x[..., None]).astype(mx.float32)


@pytest.mark.parametrize("image,budget", [(False, None), (True, None), (False, 0)])
def test_short_stream_repeat_restores_prompt_and_preserves_answer(image, budget):
    with mx.stream(mx.cpu):
        model = _Rows()
        bank = SessionBank(checkpoint_budget_bytes=budget)
        state = SimpleNamespace(
            runtime=SimpleNamespace(model=model, model_path="qwen4", mtp_enabled=True,
                                    qwen4_fixed_m4_compiled_verify=True),
            args=SimpleNamespace(preserve_thinking="on"), lock=Lock(),
            template_hash="template", draft_head_identity="head", sessions=EngineSessionManager(bank=bank),
        )
        driver = server._Qwen4BatchedExecutionDriver(state, model, model)
        sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=4), hooks=None)
        ids = [1] * 229 + ([99] * 4 if image else [4] * 4) + [2]
        splice = _images(ids, (42,)) if image else None

        def prefill(sid, prompt, vision=splice, policy="policy", owner="owner"):
            publish = server._commit_prompt_prefix_for_request(state, prompt_ids=prompt, tools_active=False)
            assert publish is False
            slot = sched.submit(V3RequestSpec(
                request_id=str(sid), prompt_ids=prompt, max_tokens=4, has_image_history=bool(vision),
                metadata={"session_id": owner, "generation_kwargs": {
                    "session_bank": bank, "commit_prompt_prefix_to_bank": publish,
                    "commit_final_state_to_bank": False, "session_keep_live_ref": True,
                    "session_template_hash": "template", "session_draft_head_identity": "head",
                    "session_policy_fingerprint": policy, "vision_splice": vision,
                }},
            ))
            slot.slot_id = sid
            st = Qwen4SlotExecutionState(sid, str(sid), len(prompt))
            step = driver.prefill_fn(st, slot, len(prompt), None)
            assert step.done_prefill and step.first_token_emitted
            return slot, st

        first, peer = prefill(1, ids), prefill(2, ids, owner="peer")
        assert len(bank) == 0 and model.calls == [234, 234]
        driver._sync_active_cohort((1, 2))
        driver._active_cache[1][1][:] = -1
        driver._retain_cohort((), park=True)
        frontier = server._session_frontier_ids(ids, splice)
        for slot, st in (first, peer):
            owner = slot.metadata["session_id"]
            assert slot.emitted_tokens == [2]
            slot.emitted_tokens.extend([3, 4, 5])
            driver.free_slot_state_fn(st)
            result = server._store_generation_final_history_snapshot(
                state, session_id=owner, prompt_ids=ids, messages=[], assistant_content="answer",
                generated={"tokens": slot.emitted_tokens, "_final_state": slot.metadata["_final_state"]},
                thinking_enabled=False, policy_fingerprint="policy", prompt_vision_splice=splice,
            )
            assert result["stored"] and result["prefix_len"] == len(ids) + 4
            state.sessions.get_or_create(owner).commit(
                prompt_ids=frontier, generated_ids=slot.emitted_tokens, finish_reason="stop",
            )

        # The bank deduplicates identical answers. Both sessions accepted
        # the same tokens, so the first may clone but never take the second's lease.
        entry = bank.longest_prefix(frontier + [2, 3, 4, 5])
        assert len(bank) == 1 and entry.session_id == "peer"
        repeat, restored = prefill(3, ids)
        if budget == 0:
            assert not entry.gdn_boundaries and entry.boundary_logits is None
            assert repeat.prefix_restored_tokens == 0 and model.calls[-1] == len(ids)
        else:
            assert repeat.prefix_restored_tokens == len(ids), repeat.metadata.get("cache_miss_reason")
            assert repeat.emitted_tokens == [2] and model.calls == [234, 234, 4, 4]
            assert mx.all(driver._slot_single_caches[3][1][1] == len(ids)).item()
            assert restored.extra["pending_widened"].item() == 2
            assert driver._slot_has_aligned_mtp_locked(3)
            assert driver._slot_single_mtp_caches[3][0].offset == len(ids) - 1
        assert entry.cache_ref[0].offset == len(ids) + 4
        extended = ids + [2, 3, 4, 5, 6, 7]
        follow, _ = prefill(4, extended, _images(extended, (42,)) if image else None)
        assert follow.prefix_restored_tokens == len(ids) + 4 and model.calls[-1] == 2
        assert driver._slot_has_aligned_mtp_locked(4)
        new, _ = prefill(5, ids, owner="new")
        assert new.prefix_restored_tokens == 0 and model.calls[-1] == len(ids)
        changed, _ = prefill(6, ids, _images(ids, (43,))) if image else prefill(6, ids, policy="other")
        assert changed.prefix_restored_tokens == 0 and model.calls[-1] == len(ids)
