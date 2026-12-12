# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Solo prompt substitutions preserve width pins and neural accounting."""

from types import SimpleNamespace

from mtplx import block_draft, generation
from mtplx.block_draft.serve_loop import _PromptCopy
from mtplx.sampling import SamplerConfig
from test_block_draft_memory_lease import _make_fake_bd_result, _make_stub_runtime


def test_only_a_live_full_match_can_widen():
    attempts = []

    class Index:
        def __init__(self, prompt):
            assert prompt == tuple(range(100))

        def block(self, tokens, width, limit, support):
            attempts.append(width)
            if len(tokens) == 24 or (len(tokens) == 22 and width == 8):
                return None  # Prompt boundary, only the short block fits.
            return width

    lane = _PromptCopy(Index, limit=120, support=20, shadow=False, allow_wide=True)

    def choose(n, remaining=100):
        return lane.propose(range(100), list(range(n)), 4, remaining)

    assert not lane.stats()["context_copy_active"]
    assert choose(10) == 4
    lane.record(4, 3, 4, "native", 10)
    assert choose(14) == 8
    lane.record(8, 7, 8, "native", 14)
    assert choose(22) == 4 and attempts[-2:] == [8, 4]
    lane.record(4, 1, 2, "native", 22)
    assert choose(24) is None and choose(34) == 4
    lane.record(4, 3, 4, "native", 34)
    assert choose(38, remaining=7) == 4
    lane.allow_wide = False
    lane.record(4, 3, 4, "native", 38)
    assert choose(42) == 4
    lane.record(4, 3, 1, "native", 42)  # Stop within a verified block.
    stats = lane.stats(streamed=True)
    assert stats["context_copy_accepted_tokens"] == 18
    assert stats["context_copy_accepted_blocks"] == 4
    rows = stats["context_copy_verify_rows"]
    assert rows["width_8_promotions"] == 1
    assert rows["verifier_accepted_tokens"] == 20 and rows["callback_tokens"] == 18
    assert rows["first_correction"] == 23
    assert rows["first_miss_after_copy"] == 24 and rows["first_resumed_copy"] == 34


def test_copy_only_is_not_a_neural_replay(monkeypatch):
    lane = _PromptCopy(None, limit=120, support=20, shadow=False, allow_wide=True)
    lane.record(4, 3, 4, "native", 0)
    result = _make_fake_bd_result(20, tokens=[1, 2, 3, 4], extra={"prompt_copy": lane.stats()})
    result.native_verify_rounds = 1
    result.eager_verify_rounds = 0
    monkeypatch.setattr(block_draft, "resolve_block_drafter_path", lambda p: "/fake/drafter")
    monkeypatch.setattr(block_draft, "load_or_cached_block_drafter", lambda *a: SimpleNamespace())
    monkeypatch.setattr(block_draft, "generate_block_draft", lambda *a, **kw: result)
    stats = generation._maybe_generate_block_draft(
        _make_stub_runtime(one_copy=False), list(range(20)), mode="mtp",
        sampler=SamplerConfig(temperature=0.0), max_tokens=32, seed=42, stop_token_ids=set(),
        token_callback=None, prefill_callback=None, vision_splice=None, smode_session=None,
        constraint=None, first_token_logprobs_top_k=None, speculation_mode="block-drafter",
    ).stats
    assert stats.context_copy_rounds == stats.verify_native_rounds == 1
    assert stats.native_rounds == stats.draft_total_rounds == 0
    assert stats.draft_native_pct is stats.native_round_pct is None
    assert stats.verify_native_pct == 100.0


def test_copy_observation_preserves_wrapped_ring_and_kept_prefixes():
    import mlx.core as mx

    from mtplx.block_draft.runtime import FastBlockDrafterRuntime
    from test_block_draft_quant_and_tree import _make_drafter, _SyntheticTargetHead

    drafter = FastBlockDrafterRuntime(
        _make_drafter(window=32), _SyntheticTargetHead(), native_enabled=False, compiled_enabled=True
    )
    lane = _PromptCopy(None, limit=120, support=20, shadow=False, allow_wide=True)
    expected = drafter.new_ring(headroom=8)
    actual = expected.clone()
    for keep in (8, 8, 8, 8, 2, 4, 8):
        taps = mx.random.normal((8, 256)).astype(mx.bfloat16)
        position = expected.end
        lane.defer(drafter, actual, taps, position, keep)
        drafter.observe(expected, taps[:keep], position=position, sync=True)
    lane.flush(drafter, actual)
    assert (actual.start, actual.end) == (expected.start, expected.end) == (14, 46)
    assert lane.observed_rows == 46 and lane.compiled_observe == 2 and not lane.pending
    assert drafter.observe_eager == 0
    for a, b in zip(actual.keys + actual.values, expected.keys + expected.values, strict=True):
        assert mx.array_equal(a, b).item()
