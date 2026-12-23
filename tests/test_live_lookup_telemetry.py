"""CPU-only regression for a lookup round followed by ordinary drafting."""

import time

import mlx.core as mx
from test_v3_hotloop_zero_fallback import _TinyScriptedRuntime

from mtplx import generation
from mtplx.sampling import SamplerConfig


def test_lookup_publishes_before_normal_drafting(monkeypatch):
    monkeypatch.delenv("MTPLX_DECODE_TRACE_JSONL", raising=False)
    monkeypatch.setenv("MTPLX_COMPILED_VERIFY", "off")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    monkeypatch.setenv("MTPLX_LOOKUP_CHAIN", "1")
    samples = []
    monkeypatch.setattr(generation, "_LIVE_DECODE_SINK", samples.append)
    # The first primary completes a match. After 6, 7, 8 the prompt
    # diverges from the scripted continuation, so normal drafts resume.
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
    assert first["verify_calls"] == first["lookup_rounds"] == 1
    assert first["lookup_accepted_tokens"] == 3
    assert first["generated_tokens"] < last["generated_tokens"] == len(out.tokens)
    assert last["verify_calls"] > first["verify_calls"]
    assert last["lookup_rounds"] == out.stats.v3_lookup_chain["rounds"]
    assert last["lookup_accepted_tokens"] == out.stats.v3_lookup_chain["accepted_tokens"]
    assert last["draft_native_rounds"] == out.stats.draft_native_rounds
    assert last["verify_native_rounds"] == out.stats.verify_native_rounds
