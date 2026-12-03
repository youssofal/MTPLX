"""The dense hybrid's recursive draft, verify and reject path against the shared sampler oracle."""

import json
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from compact_proposal_law import IDS, NATIVE, PROMPT, check_draws, continuation, logits, reference
from mtplx.frspec_draft import _full_vocab_head
from mtplx.generation import generate_mtpk
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig
from tests.a3b_tiny_synth import tiny_model_with_draft_head


def _dense_runtime(path, target, draft, dtype):
    model = tiny_model_with_draft_head(path, dense=True, vocab_size=len(target), tie_word_embeddings=False)
    model.set_dtype(dtype)
    text = model.language_model
    target_row = mx.array(target).astype(dtype)
    proposal_row = mx.array(draft[IDS]).astype(dtype)
    # Hold the law fixed while the model produces hidden, recurrent and KV state.
    text.lm_head = lambda hidden: mx.broadcast_to(target_row, (*hidden.shape[:-1], target_row.size))
    compact = _full_vocab_head(
        lambda hidden: mx.broadcast_to(proposal_row, (*hidden.shape[:-1], proposal_row.size)),
        mx.array(IDS, dtype=mx.int32), len(target),
    )
    text._mtplx_draft_lm_head = text._mtplx_frspec_draft_head = compact
    text._mtplx_frspec_ids, text._mtplx_frspec_full_vocab = compact._ids, len(target)
    rt = MTPLXRuntime(model, SimpleNamespace(decode=lambda ids, **kw: str(ids)), path, True, MTPContract(),
                     sampled_draft_chain_default=True)
    rt.qwen4_relaxed_draft_ties = True
    return rt


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_disjoint_dense_drafts_are_rejected_with_exact_committed_state(tmp_path, monkeypatch, dtype):
    rt = _dense_runtime(tmp_path, *logits(disjoint=True), dtype)
    results = []
    for queued in (False, True):
        monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", str(int(queued)))
        result = continuation(rt, 17, length=18, final_state=True)
        assert result.stats.rejected_drafts and sum(result.stats.accepted_by_depth) == 0
        assert bool(result.stats.sampled_draft_chain_rounds) == queued
        assert set(result.tokens).isdisjoint(IDS)
        assert result.final_state.safe_to_commit
        results.append(result)
    assert results[0].tokens == results[1].tokens
    for attr in ("final_trunk_cache", "final_committed_mtp_cache"):
        left, right = (getattr(r.final_state, attr) for r in results)
        for a, b in zip(left, right):
            for x, y in zip(a.state, b.state):
                assert bool(mx.array_equal(x, y).item())

    greedy = generate_mtpk(rt, PROMPT, max_tokens=18,
                           sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                           speculative_depth=3, stop_token_ids=set(), verify_strategy="capture_commit")
    assert list(greedy.tokens) == [int(np.argmax(logits(disjoint=True)[0]))] * 18


@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("queued", [False, True], ids=["serial", "queued"])
def test_dense_native_sampler_preserves_the_full_target_law(tmp_path, monkeypatch, dtype, queued):
    monkeypatch.setenv("MTPLX_QWEN4_SAMPLED_DRAFT_CHAIN", str(int(queued)))
    target, draft = logits()
    rt = _dense_runtime(tmp_path, target, draft, dtype)
    expected = reference(np.asarray(mx.array(target).astype(dtype).astype(mx.float32)), np.arange(len(target)), NATIVE)
    row = check_draws(lambda seed: continuation(rt, seed), expected, 512, queued=queued)
    print("DENSE_COMPACT_LAW " + json.dumps(row))
