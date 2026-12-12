"""Synthetic CPU checks for the prompt graph, cache installation and served counters."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from mtplx.engine.site import compare_outputs
from mtplx.models.inkling.cache import WindowCache
from mtplx.models.inkling.dflash2.history import measure_prefill
from mtplx.models.inkling.fast import prompt_glue, prompt_replay as replay
from mtplx.models.inkling.fast.decoder import FastDecoder
from mtplx.models.inkling.fast.routes import count
from mtplx.models.inkling.runtime import observe_dflash2_prefill
from mtplx.vision.splice import VisionSplice, spliced_chunk_embeddings
from tests.test_inkling_dflash2_history import _tiny
from tests.test_inkling_mtp_batch import _tiny_drafter


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _all_rows(cache, ctx):
    arrays = [row for entry in cache for row in entry.state if row is not None]
    return arrays + [x[:, :, :ctx.stored] for x in (*ctx._keys, *ctx._values)]


def _cpu_record(rt, ids, cache, embeddings, captures, emit):
    layout = replay._layout(rt.model, cache, ids.shape[1])
    assert layout is not None
    pos, (held, cursor), cap = layout
    record = SimpleNamespace(native=False, kind="record", reason="recording")

    def begin(geometry, inputs, **kwargs):
        source = ids if embeddings is None else embeddings
        assert inputs[0] is source
        assert inputs[1].item() == pos
        assert prompt_glue._offset_input(inputs[1]) is inputs[1]
        assert inputs[3].tolist() == [ids.shape[1], pos + ids.shape[1]]
        return record

    def finish(outputs):
        mx.eval(*outputs)
        record.outputs = outputs

    record.finish = finish
    record.abandon = lambda *args: None
    site = SimpleNamespace(plan=lambda *args, **kwargs: True, begin=begin)
    assert replay._begin(site, rt.model, ids, cache, embeddings, captures, emit,
                         pos, held, cursor, cap) is None
    return record.outputs


@pytest.mark.parametrize("prefix,rows,image,emit", [(29, 18, False, True), (83, 24, True, False)])
def test_whole_prompt_graph_matches_runtime_and_both_histories(tmp_path, monkeypatch, prefix, rows, image, emit):
    rt = _tiny()
    rt.drafter = _tiny_drafter(tmp_path, rt.model)
    rt.fast = FastDecoder(rt)
    inputs = mx.array([[i % 79 for i in range(prefix)]])
    caches = [rt.make_cache(), rt.make_cache()]
    contexts = [rt.dflash2.make_context() for _ in caches]
    for cache, ctx in zip(caches, contexts):
        with observe_dflash2_prefill(ctx):
            rt.forward_ar(inputs, cache=cache, logits_keep=1)
            rt.forward_ar(mx.array([[4]]), cache=cache, logits_keep=1)
        mx.eval(*_all_rows(cache, ctx))
    ids = mx.array([[6, 92, 92] + [4] * (rows - 3)])
    embeddings = None
    if image:
        splice = VisionSplice(92, mx.full((2, 64), -0.5), image_digests=(78,), pad_counts=(2,))
        embeddings = spliced_chunk_embeddings(rt.embed_tokens, ids, splice)
        assert splice.remaining() == 0
    kwargs = dict(return_hidden=True, emit_logits=emit, logits_keep=1, input_embeddings=embeddings)
    ref, target = caches
    with observe_dflash2_prefill(contexts[0]):
        expected = rt.forward_ar(ids, cache=ref, **kwargs)
    trunk = target[:rt.trunk_entries]
    before = replay._state(trunk)
    captured = _cpu_record(rt, ids, trunk, embeddings, rt.model.capture_ids, emit)
    assert all(a is b for a, b in zip(before, replay._state(trunk), strict=True))
    # The engine compares these outputs against the actual prompt, down to the unused bank suffix.
    features = mx.split(expected[1], len(rt.model.capture_ids), axis=-1)
    assert compare_outputs(captured, replay.outputs(expected[0], features, ref[:rt.trunk_entries])) is None
    # Inject the CPU graph's results at the native ticket boundary to test installation only.
    ticket = SimpleNamespace(native=True, outputs=captured, finish=lambda _: None)
    monkeypatch.setattr(rt.fast, "prompt_ticket", lambda *args: ticket)
    with measure_prefill(contexts[1], None) as (progress, steps), observe_dflash2_prefill(contexts[1]):
        actual = rt.forward_ar(ids, cache=target, **kwargs)
        progress({"phase": "chunk", "chunk_size": rows})
    assert steps == [(rows, True)]
    assert (actual[0] is None) == (not emit)
    assert compare_outputs([x for x in actual if x is not None], [x for x in expected if x is not None]) is None
    assert [c.meta_state for c in ref] == [c.meta_state for c in target]
    assert all(ctx.logical_len == prefix + rows + 1 for ctx in contexts)
    assert contexts[0].write_idx == contexts[1].write_idx
    assert compare_outputs(_all_rows(ref, contexts[0]), _all_rows(target, contexts[1])) is None


def test_prompt_accounting_requires_one_matching_whole_replay():
    with measure_prefill(None, None) as (progress, steps):
        for event in ("engine.native.w18", "prefill.mlx.recording", "prefill.mlx.verifying",
                      "prefill.native.w24", "prefill.native.w18"):
            count("prefill.multi")
            count(event)
            progress({"phase": "chunk", "chunk_size": 18})
        count("prefill.multi", 2)
        count("prefill.native.w18")
        progress({"phase": "chunk", "chunk_size": 18})
    assert steps == [(18, False)] * 4 + [(18, True), (18, False)]


def test_decline_cold_short_skewed_and_overflowing_banks():
    rt = _tiny()
    cache = rt.model.make_cache()
    assert replay._layout(rt.model, cache, 18) is None
    rt.forward_ar(mx.array([[3] * 23]), cache=cache, logits_keep=1)
    assert replay._layout(rt.model, cache, 18) is not None
    assert replay._layout(rt.model, cache, replay.BANK_STEP) is None
    kv = next(entry for entry in cache if isinstance(entry, WindowCache))
    kv._idx -= 1
    assert replay._layout(rt.model, cache, 18) is None
