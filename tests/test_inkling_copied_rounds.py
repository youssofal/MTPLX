# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Copied text in Inkling's rounds: a line of copied words in place of the drafter's tree, broken anywhere, and the answer
stays the same. On the processor, with a tiny real model where the state counts and scripted ones where the words do."""

from collections import Counter
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.generation import PromptState
from mtplx.models.inkling import generation
from mtplx.models.inkling.batch_generation import _make_root_only_tree
from mtplx.models.inkling.copy_draft import PromptCopy
from mtplx.models.inkling.dflash2.tree import splice_copy_chain, verify_tree
from mtplx.sampling import SamplerConfig
from tests import test_inkling_dflash2_integration_cpu as tiny
from tests.test_inkling_dflash2_history import _bank, _generate, _tiny


@pytest.fixture(autouse=True)
def on_the_processor(monkeypatch):
    for key in ("MTPLX_CONTEXT_COPY", "MTPLX_CONTEXT_COPY_BATCHED"):
        monkeypatch.delenv(key, raising=False)
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


def test_a_line_of_copied_words_of_any_length_and_break_leaves_the_answer_and_the_chat_as_they_were(monkeypatch):
    config = tiny._make_tiny_inkling_config()
    config["text_config"]["sliding_window_size"] = 48  # the rounds go around its end several times
    monkeypatch.setattr(tiny, "_make_tiny_inkling_config", lambda: config)
    rt, prompt = _tiny(), [i % 89 for i in range(40)]
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    alone = _generate(rt, prompt, _bank(), max_tokens=150)
    monkeypatch.delenv("MTPLX_CONTEXT_COPY")
    script = [(7, 7), (0, 0), (31, 31), (31, 0), (0, 0), (15, 9), (7, 6), (31, 17), (0, 0), (3, 3), (7, 1)]
    left = list(script)

    def forced(self, tokens, remaining, constraint=None):
        words, right = left.pop(0) if left else (0, 0)
        self._way = "alone" if words else None
        if not words:
            return None
        block = list(alone.tokens[len(tokens) : len(tokens) + words])
        if right < words:
            block[right] = (block[right] + 1) % 89
        return block

    monkeypatch.setattr(PromptCopy, "propose", forced)
    monkeypatch.setattr(PromptCopy, "beside", lambda *_, **__: None)
    copied = _generate(rt, prompt, _bank(), max_tokens=150)
    assert not left and copied.tokens == alone.tokens
    stats = copied.stats
    assert stats.context_copy_rounds == sum(w > 0 for w, _ in script)
    assert stats.context_copy_accepted_tokens == sum(right for _, right in script)
    assert stats.context_copy_verify_rows == {"4": 1, "8": 3, "16": 1, "32": 3}
    assert stats.inkling_draft_sampling["copy"]["alone"]["committed"] == stats.context_copy_accepted_tokens
    for a, b in zip(alone.final_state.final_trunk_cache, copied.final_state.final_trunk_cache):
        assert getattr(a, "offset", None) == getattr(b, "offset", None)
        for x, y in zip(a.state, b.state):
            if isinstance(x, mx.array):
                np.testing.assert_allclose(np.array(x.astype(mx.float32)), np.array(y.astype(mx.float32)), atol=1e-4)
    for x, y in zip(alone.final_state.final_block_draft_ring["keys"], copied.final_state.final_block_draft_ring["keys"]):
        np.testing.assert_allclose(np.asarray(x, np.float32), np.asarray(y, np.float32), atol=1e-4)


def test_a_copied_word_stands_with_the_models_own_odds():
    """By counting: whatever was copied, each word that comes out follows its row, and a full copy brings one word more."""

    rows = np.log(np.array([[0.6, 0.3, 0.1, 1e-9], [0.2, 0.5, 0.3, 1e-9], [0.25, 0.25, 0.5, 1e-9]], dtype=np.float32))
    line = splice_copy_chain(_make_root_only_tree(3), [0, 1], max_width=32)
    assert line.width == 3 and line.node_is_copy.tolist() == [False, True, True]
    rng, n = np.random.default_rng(5), 12_000
    seen = [Counter(), Counter(), Counter()]
    for _ in range(n):
        out = verify_tree(line, rows, temperature=1.0, rng=rng)
        words = list(out.emitted_tokens)
        assert out.path_rows == list(range(len(words)))
        seen[0][words[0]] += 1
        if words[0] == 0:
            seen[1][words[1]] += 1
            if words[1] == 1:
                seen[2][words[2]] += 1
    for counts, row, near in zip(seen, np.exp(rows), (0.016, 0.02, 0.03)):
        total = sum(counts.values())
        assert max(abs(counts[w] / total - row[w]) for w in range(3)) < near


def scripted(target, vocab=64):
    """The loop without the block drafter over a model that writes ``target``; its own drafts are never right."""

    class Runtime:
        trunk_entries, model = 1, None

        def __init__(self):
            self.checks = []
            self.drafter = SimpleNamespace(width=8, propose=lambda model, anchor, cache, count, select_token=None: mx.array([vocab - 1] * count, dtype=mx.int32))
            self.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda s: vocab - 2, decode=lambda ids: " ".join(map(str, ids)), eos_token_id=vocab - 2)

        def row(self, written):
            row = [-12.0] * vocab
            row[target[written] if written < len(target) else vocab - 2] = 12.0
            return mx.array(row, dtype=mx.float32)

        def verify(self, block, cache):
            self.checks.append(len(block))
            at = cache[0][0]
            cache[0][0] = at + len(block)
            return mx.stack([self.row(at + i) for i in range(len(block))]), [mx.zeros((1, len(block), 4))], None

        def commit(self, cache, features, tapes, kept, total):
            cache[0][0] -= total - kept

        def forward_ar(self, ids, cache, **kwargs):
            at = cache[0][0]
            cache[0][0] = at + 1
            return self.row(at)[None, None], mx.zeros((1, 1, 4))

    return Runtime()


def answer(monkeypatch, target, prompt, copying=True, temperature=0.0, stop=None, constraint=None):
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", str(int(copying)))
    monkeypatch.setattr(generation, "restore_or_prefill_prompt_state", lambda rt, ids, **_: PromptState(
        [[1], []], rt.row(0)[None, None], mx.zeros((1, 1, 1)), None, tuple(ids), 0.0, suffix_tokens=len(ids)))
    rt = scripted(target)
    out = generation.generate(
        rt, prompt, max_tokens=len(target), sampler=SamplerConfig(temperature=temperature, top_p=1.0, top_k=0), seed=11, depth=3, stop_token_ids=stop,
        token_callback=None, prefill_callback=None, session_bank=None, session_id=None, session_restore_mode="clone", session_template_hash=None,
        session_draft_head_identity=None, session_policy_fingerprint=None, capture_final_state=False, commit_prompt_state_to_bank=False, vision_splice=None,
        constraint=constraint, abort_check=None, first_token_logprobs_top_k=None, store_prefix_snapshot=False)
    return out, rt.checks


ROW = list(range(10, 34))
REPEATS = [40, *ROW, 41, *ROW, 42, *ROW, 43]


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("prompt", [[1, 2], [5, *ROW, 6, *ROW, 7]])
def test_text_of_the_chat_and_of_the_answer_itself_is_copied(monkeypatch, prompt, temperature):
    without, plain = answer(monkeypatch, REPEATS, prompt, copying=False, temperature=temperature)
    out, checks = answer(monkeypatch, REPEATS, prompt, temperature=temperature)
    assert out.tokens == without.tokens == REPEATS
    assert out.stats.context_copy_rounds >= 2 and out.stats.context_copy_accepted_tokens >= 24
    assert len(checks) < 0.75 * len(plain)
    assert out.stats.context_copy_rounds + sum(out.stats.context_copy_declines.values()) == out.stats.verify_calls


@pytest.mark.parametrize("stop", range(20, 34, 3))
def test_a_copied_line_ends_at_a_stop_token(monkeypatch, stop):
    out, _ = answer(monkeypatch, REPEATS, [1, 2, *ROW, 50, *ROW], stop={stop})
    assert out.tokens == REPEATS[: REPEATS.index(stop) + 1] and out.finish_reason == "stop"


def test_a_copy_never_runs_into_a_picture_or_what_a_grammar_forbids():
    prompt = [*range(20, 60), 8, 8, 8, *range(60, 80)]
    lane = PromptCopy(prompt, rungs={8: 0.5}, image_pad=8, steady=True)
    for at in (1, 2):  # two ordinary rounds first
        assert lane.propose(prompt[: 4 * at], 100) is None
        lane.observe(0, 0, 4 * at, 0.01)
    assert lane.propose(prompt[:16], 100) == prompt[16:23]
    lane.observe(7, 7, 24, 0.01)
    assert lane.propose(prompt[:36], 100) is None and lane.beside(15) in (None, prompt[36:40])
    rule = SimpleNamespace(validate_prefix=lambda words: min(len(words), 3))
    assert lane.propose(prompt[:20], 100, rule) is None


def test_switched_off_it_looks_at_nothing(monkeypatch):
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "0")
    lane = PromptCopy(list(range(40)), rungs={8: 0.5})
    assert lane.propose(list(range(12)), 100) is None and lane.shared(list(range(12)), 100) is None and lane.beside(7) is None
    told = lane.finish(list(range(12)))
    assert told["context_copy_active"] is False and told["context_copy_disabled_reason"] == "disabled_by_setting" and told["context_copy_probes"] == 0


def test_public_receipts_expose_copy_declines_and_distinguish_active_kv_from_ssd_snapshots():
    from mtplx.server.openai import (
        _health_inkling_cache_payload,
        _metrics_envelope,
        _public_mtplx_stats,
    )

    stats = {
        "context_copy_rounds": 2,
        "context_copy_declines": {"no_round_of_its_own": 3},
        "context_copy_limits": {"verify_geometry": 2},
        "context_copy_verify_rows": {"8": 2},
        "context_copy_timing_s": {
            "index_build_or_extend": 0.001,
            "copy_rounds": 0.04,
            "ordinary_rounds": 0.03,
        },
        "context_copy_index_reused_tokens": 41,
        "context_copy_suspended": True,
        "context_copy_backoff_tokens": 128,
        "inkling_output_ids_sha256": "a" * 64,
        "ssd_cached_tokens": 41,
        "ssd_cache_hit": True,
        "ssd_restore_s": 0.07,
        "ssd_suffix_tokens": 0,
        "cache_source": "ssd",
    }
    request = _metrics_envelope(
        stats=stats,
        prompt_tokens=41,
        completion_tokens=5,
        request_elapsed_s=0.15,
        token_times=[],
        request_started_s=0,
        lock_wait_time_s=0,
        session_id="a",
        session_cache_hit=True,
        cache_miss_reason=None,
        session_restore_mode="ssd_clone",
        mtp_depth=7,
        generation_limits={},
    )
    public = _public_mtplx_stats({"stats": stats})
    for key in stats:
        assert request[key] == stats[key] and public[key] == stats[key]
    state = SimpleNamespace(
        runtime=SimpleNamespace(backend_id="inkling2_loop"),
        session_bank_cold_tier=object(),
    )
    capabilities = _health_inkling_cache_payload(state)["inkling_cache"]
    assert capabilities["ssd_session_snapshots_enabled"] is True
    assert capabilities["active_ssd_kv"] is capabilities["active_paged_kv"] is False
    assert capabilities["active_kv_quantization"] == "off"
    state.session_bank_cold_tier = None
    assert not _health_inkling_cache_payload(state)["inkling_cache"][
        "ssd_session_snapshots_enabled"
    ]
