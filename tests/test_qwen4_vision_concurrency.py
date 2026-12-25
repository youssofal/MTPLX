"""CPU checks for concurrent Qwen4 image prefill, cache identities and ragged rotation."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from tests.prompt_doubles import read_in_one_go
from mtplx.attention_context import vision_rope, vision_rope_state
from mtplx.batching.v3_scheduler import (
    Qwen4SlotExecutionState, V3ContinuousScheduler, V3RequestSpec, V3SchedulerConfig,
)
from mtplx.models.qwen4_exp import BatchedQSACache, QSACache, QSAIndexer, TextArgs
from mtplx.server.openai import _Qwen4BatchedExecutionDriver, _Qwen4ConcurrencyGate
from mtplx.vision.mrope import build_mrope_positions
from mtplx.vision.splice import VisionSplice, vision_bank_key_ids


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _images(ids, digests):
    grids = [(1, 4, 4)] * len(digests)
    table, delta = build_mrope_positions(
        ids, image_token_id=99, image_grids=grids, spatial_merge_size=2,
    )
    values = [digest + i for digest in digests for i in range(4)]
    return VisionSplice(
        99, mx.array(values, dtype=mx.float32)[:, None], image_digests=digests,
        pad_counts=(4,) * len(digests), image_grids=tuple(grids),
        mrope_table=mx.array(table), mrope_delta=delta,
    )


def test_late_image_joins_an_active_solo_and_solo_recovers(monkeypatch):
    monkeypatch.setenv("MTPLX_QWEN4_COHORT_WAIT_MS", "0")
    gate = _Qwen4ConcurrencyGate()
    adapter = SimpleNamespace(max_lanes=4)
    state = SimpleNamespace()
    kwargs = {"vision_splice": _images([1, 99, 99, 99, 99] * 10, tuple(range(10)))}
    assert not gate.enter_if_concurrent(state, adapter, kwargs)
    gate.enter_solo()
    assert gate.enter_if_concurrent(state, adapter, kwargs)
    gate.leave_v3()
    gate.leave_solo()
    assert not gate.enter_if_concurrent(state, adapter, kwargs)


@pytest.mark.parametrize("window", [0, 3])
def test_interleaved_vision_prefill_uses_private_rows_in_trunk_and_shifted_history(window):
    seen = {}

    class Probe:
        def __init__(self):
            self.model = SimpleNamespace(embed_tokens=lambda x: x.astype(mx.float32)[:, :, None])
            self.mtp = SimpleNamespace(fuse_and_run_history=self.history)

        def make_cache(self):
            return [SimpleNamespace(offset=0, ratio=4, values=[])]

        make_mtp_cache = make_cache

        def history(self, hidden, embeddings, cache):
            assert hidden.shape[1] == embeddings.shape[1]
            assert vision_rope_state() is None
            cache[0].values.extend(embeddings[0, :, 0].tolist())
            cache[0].offset += embeddings.shape[1]

        def read_steps(self, x, cache, *, input_embeddings=None, emit_logits=True):
            return read_in_one_go(self, x, cache, input_embeddings)

        def __call__(self, x, *, cache, input_embeddings=None):
            emb = self.model.embed_tokens(x) if input_embeddings is None else input_embeddings
            assert vision_rope_state()[0] is cache[0]._mtplx_vision_rope[0]
            cache[0].values.extend(emb[0, :, 0].tolist())
            cache[0].offset += x.shape[1]
            self.model._last_widened = emb
            return mx.zeros((*x.shape, 4))

    model = Probe()
    driver = _Qwen4BatchedExecutionDriver(SimpleNamespace(runtime=SimpleNamespace(model=model)), model, model)
    sched = V3ContinuousScheduler(config=V3SchedulerConfig(max_lanes=2), hooks=None)
    ids = [1, 99, 99, 99, 99, 2, 99, 99, 99, 99, 3]

    def restore(runtime, keys, **kwargs):
        assert kwargs["mode"] == "clone" and not kwargs["require_mtp_history"]
        assert list(keys) == vision_bank_key_ids(ids, seen[2][2])
        return SimpleNamespace(
            entry=SimpleNamespace(prefix_len=5), mtp_history_cache=None, hidden=None,
            cache=[SimpleNamespace(offset=5, ratio=4, values=[1, 20, 21, 22, 23])],
        )

    for sid in (1, 2):
        splice = _images(ids, (sid * 10, sid * 100))
        bank = None if sid == 1 else SimpleNamespace(restore=restore)
        slot = sched.submit(V3RequestSpec(
            request_id=str(sid), prompt_ids=ids, has_image_history=True, max_tokens=2,
            metadata={"generation_kwargs": {
                "vision_splice": splice, "stop_token_ids": set(), "session_bank": bank,
            }},
        ))
        slot.slot_id = sid
        seen[sid] = (slot, Qwen4SlotExecutionState(sid, str(sid), len(ids)), splice)
        seen[sid][1].extra["_mtp_window_tokens"] = window

    for _ in range(4):
        for slot, state, _splice in seen.values():
            if slot.remaining_prefill_tokens == 0:
                continue
            result = driver.prefill_fn(state, slot, 3, None)
            slot.prompt_tokens_done += result.tokens_consumed
            assert vision_rope_state() is None
    for sid, (slot, state, splice) in seen.items():
        expected = [1, *range(sid * 10, sid * 10 + 4), 2, *range(sid * 100, sid * 100 + 4), 3]
        assert driver._slot_single_caches[sid][0].values == expected
        assert slot.prefix_restored_tokens == (0 if sid == 1 else 5)
        history = expected[slot.prefix_restored_tokens + 1:]
        assert driver._slot_single_mtp_caches[sid][0].values == history[-window:]
        assert driver._slot_has_aligned_mtp_locked(sid)
        assert slot.metadata["v3_vision_rows"] == 8 and splice.cursor == 0
        assert state.extra["vision"].keys == vision_bank_key_ids(ids, splice)
        assert slot.rope_delta == -4


def test_mixed_image_positions_survive_join_rollback_and_shrink():
    from test_qwen4_vision_mrope import _tiny_attention

    attention = _tiny_attention()
    image = _images([1, 2, 99, 99, 99, 99, 3], (42,))
    x = mx.random.normal((1, 8, 128), key=mx.random.key(13))
    text, photo = QSACache(4), QSACache(4)
    attention(x[:, :4], text)
    photo._mtplx_vision_rope = (image.mrope_table, image.mrope_delta)
    with vision_rope(*photo._mtplx_vision_rope):
        attention(x[:, :7], photo)
    cache = BatchedQSACache.from_single_caches([text]).append_single_caches([photo])
    assert cache.rope_delta.tolist() == [0, -2]
    both = attention(mx.broadcast_to(x[:, 7:], (2, 1, 128)), cache)
    with vision_rope(*photo._mtplx_vision_rope):
        solo = attention(x[:, 7:], photo)
    assert mx.allclose(both[1:2], solo, rtol=1e-5, atol=1e-5).item()
    assert mx.allclose(both[0:1], attention(x[:, 7:], text), rtol=1e-5, atol=1e-5).item()
    cache.trim_slots([0, 1])
    assert cache.offsets == [5, 7]
    assert cache.drop_slots([0]).rope_delta is None
    assert cache.drop_slots([1]).extract_slot(0)._mtplx_vision_rope[1] == -2

    # The pooled block beginning at row four starts inside the image.
    indexer = QSAIndexer(TextArgs(
        hidden_size=32, head_dim=32, indexer_head_dim=32, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_compress_ratio=4,
        rope_parameters={"mrope_section": [2, 1, 1], "partial_rotary_factor": .25},
    ))
    cache.raw_keys = mx.random.normal((2, 8, 32), key=mx.random.key(14))
    cache.pooled = mx.zeros((2, 2, 32))
    cache.pooled_lens = [1, 1]
    pooled = indexer._extend_pooled_batched(cache, [6, 8])
    with vision_rope(*photo._mtplx_vision_rope):
        ref = indexer._pool_keys_eager(cache.raw_keys[1:, 4:8], 1, 2)
    assert mx.array_equal(pooled[1:, 1:2], ref).item()
