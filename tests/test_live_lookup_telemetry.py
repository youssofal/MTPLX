"""The live figures of an answer: a copied round, then ordinary drafting. On the processor only."""

import time

import copied_walk
import mlx.core as mx
from test_v3_hotloop_zero_fallback import _TinyScriptedRuntime

from mtplx import generation
from mtplx.sampling import SamplerConfig


def test_the_live_figures_tell_a_copied_round(monkeypatch):
    monkeypatch.delenv("MTPLX_DECODE_TRACE_JSONL", raising=False)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "off")
    monkeypatch.delenv("MTPLX_CONTEXT_COPY", raising=False)
    copied_walk.once(monkeypatch, [6, 7, 8])
    samples = []
    monkeypatch.setattr(generation, "_LIVE_DECODE_SINK", samples.append)
    started = time.time()
    with mx.stream(mx.cpu):
        out = generation.generate_mtpk(
            _TinyScriptedRuntime(vocab=32),
            [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4],
            max_tokens=9,
            sampler=SamplerConfig(temperature=0.0),
            speculative_depth=2,
            verify_strategy="batched",
            stop_token_ids=set(),
        )

    first, last = samples[0], samples[-1]
    assert started <= first["engine_sample_ts"] <= last["engine_sample_ts"] <= time.time()
    assert first["verify_calls"] == 1 and first["generated_tokens"] < last["generated_tokens"] == len(out.tokens)
    # A copied round is counted when the next one begins.
    assert last["lookup_rounds"] == out.stats.context_copy_rounds == 1
    assert last["lookup_accepted_tokens"] == out.stats.context_copy_accepted_tokens == 3
    assert last["draft_native_rounds"] == out.stats.draft_native_rounds
    assert last["verify_native_rounds"] == out.stats.verify_native_rounds
