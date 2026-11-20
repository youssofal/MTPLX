"""Reusable end-to-end speculative sampling checks. The reference uses only NumPy."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from mtplx.frspec_draft import _full_vocab_head
from mtplx.generation import generate_mtpk
from mtplx.mtp_patch import MTPContract
from mtplx.runtime import MTPLXRuntime
from mtplx.sampling import SamplerConfig


NATIVE = SamplerConfig(temperature=0.6, top_k=20, top_p=0.95)
PROMPT = [3]
IDS = np.sort(np.random.default_rng(122).choice(96, 48, replace=False))


def reference(logits, ids, sampler=NATIVE):
    """Normalized full-domain law from the selected logits, with nucleus mass before top-k renormalization."""
    scores = np.asarray(logits, dtype=np.float64)[ids] / sampler.temperature
    order = np.lexsort((ids, -scores))
    mass = np.exp(scores - scores.max())
    mass /= mass.sum()
    selected = order[:sampler.top_k]
    before = np.r_[0.0, np.cumsum(mass[selected][:-1])]
    if 0 < sampler.top_p < 1:
        selected = selected[before < sampler.top_p]
    result = np.zeros(len(logits), dtype=np.float64)
    result[ids[selected]] = mass[selected] / mass[selected].sum()
    return result


def logits(disjoint=False):
    rng = np.random.default_rng(174)
    target = rng.normal(0, 0.65, 96).astype(np.float32)
    draft = target + rng.normal(0, 0.45, 96).astype(np.float32)
    if disjoint:
        target[IDS] = -np.inf
    return target, draft


def runtime(target, draft, ids=IDS, *, dtype=mx.float16, track_cache=False):
    """Real compact projection and serial/queued read surfaces on fixed conditional logits.

    The first token has the same target law as the second for every history.
    Optional KV leaves hold the input token itself so every trim is observable.
    """
    from mlx_lm.models.cache import KVCache

    target = mx.array(target).astype(dtype)
    compact = mx.take(mx.array(draft).astype(dtype), mx.array(ids), axis=0)
    head = _full_vocab_head(lambda x: mx.broadcast_to(compact, (*x.shape, len(ids))),
                            mx.array(ids, mx.int32), target.size)
    mx.eval(target, compact)

    class TokenCache(KVCache):
        def __init__(self):
            super().__init__()
            self.trimmed = []

        def trim(self, count):
            self.trimmed.append(count)
            return super().trim(count)

    class Model:
        mtp = SimpleNamespace(_mtplx_lora_targets=[])
        _mtplx_frspec_draft_head = _mtplx_draft_lm_head = head
        _mtplx_uses_configured_draft_head = True
        _mtplx_frspec_ids = head._ids
        _mtplx_frspec_full_vocab = target.size

        def make_cache(self):
            return [TokenCache()] if track_cache else []

        make_mtp_cache = make_cache

        @staticmethod
        def append(cache, tokens):
            if cache:
                leaf = tokens.reshape(1, 1, -1, 1).astype(mx.float32)
                cache[0].update_and_fetch(leaf, leaf)

        def __call__(self, tokens, *, cache=None, return_hidden=False, **kwargs):
            self.append(cache, tokens)
            scores = mx.broadcast_to(target, (*tokens.shape, target.size))
            hidden = mx.zeros((*tokens.shape, 2))
            return (scores, hidden) if return_hidden else scores

        def mtp_forward(self, hidden_states, next_token_ids, *, mtp_cache=None, return_hidden=False, **kwargs):
            self.append(mtp_cache, next_token_ids)
            scores = head(next_token_ids)
            hidden = mx.zeros((*next_token_ids.shape, 2))
            return (scores, hidden) if return_hidden else scores

        def mtp_update_cache(self, hidden_states, next_token_ids, mtp_cache=None, **kwargs):
            self.append(mtp_cache, next_token_ids)
            return hidden_states

    model = Model()
    rt = MTPLXRuntime(model=model, tokenizer=SimpleNamespace(decode=lambda tokens, **kw: str(tokens)),
                      model_path=Path("compact-fixture"), mtp_enabled=True, contract=MTPContract())
    rt.qwen4_relaxed_draft_ties = True

    def capture(tokens, *, cache=None, return_hidden=False, **kwargs):
        result = model(tokens, cache=cache, return_hidden=return_hidden)
        return (*result, {}) if return_hidden else (result, {})

    rt.forward_ar_capture = capture
    return rt


def continuation(rt, seed, *, length=2, final_state=False):
    return generate_mtpk(rt, PROMPT, max_tokens=length, sampler=NATIVE, seed=seed,
                         speculative_depth=3, stop_token_ids=set(), mtp_history_policy="committed",
                         verify_strategy="capture_commit", capture_final_state=final_state)


def check_draws(generate, expected, count, *, queued, first_seed=0):
    """Run independent two-token continuations through the caller's generation path.

    Pearson's statistic uses every nonzero target bin. The critical value is
    the conservative chi-square upper bound for a one-in-a-million tail.
    """
    observed = np.zeros(len(expected), np.int64)
    accepted = rejected = rounds = 0
    for seed in range(first_seed, first_seed + count):
        result = generate(seed)
        assert len(result.tokens) == 2 and result.stats.verify_calls == 1
        observed[result.tokens[1]] += 1
        accepted += sum(result.stats.accepted_by_depth or [])
        rejected += result.stats.rejected_drafts
        rounds += result.stats.sampled_draft_chain_rounds
    assert 0 < accepted < count and rejected == count - accepted
    assert rounds == (count if queued else 0)
    return assess(observed, expected, count, accepted, rejected, rounds, first_seed)


def assess(observed, expected, count, accepted, rejected, rounds, first_seed):
    """Score a complete stream or the pooled bins of non-overlapping seed ranges."""
    observed = np.asarray(observed, dtype=np.int64)
    assert observed.sum() == count
    support = expected > 0
    assert observed[~support].sum() == 0
    means = expected[support] * count
    assert means.min() >= 5
    statistic = float(np.sum((observed[support] - means) ** 2 / means))
    df = int(support.sum()) - 1
    tail = math.log(1e6)
    critical = df + 2 * math.sqrt(df * tail) + 2 * tail
    row = dict(draws=count, seed_start=first_seed, chi_square=statistic, df=df, critical=critical,
               queued_rounds=rounds, accepted=accepted, rejected=rejected, counts=observed.tolist())
    assert statistic <= critical, row
    return row
