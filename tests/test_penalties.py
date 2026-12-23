"""Production-parity presence/frequency penalty tests.

Encodes the OpenAI-faithful semantics (see the implementation spec):
additive on raw logits before temperature, completion-token counts only,
clamped to [-2, 2], default 0.0 = exact no-op (preserves MTP exactness).

RED until penalties are implemented: `SamplerConfig` does not yet accept
`presence_penalty`/`frequency_penalty`, and `distribution_from_logits` does not
yet accept `token_counts`.
"""

from __future__ import annotations

from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest

import mtplx.generation as gen
from mtplx.fast_sampling import apply_penalties_mlx, sparse_distribution_from_mlx_logits
from mtplx.generation import generate_ar, generate_mtpk
from mtplx.sampling import SamplerConfig, apply_penalties, distribution_from_logits
from tests.test_generation_sustained import AcceptingTinyMTPModel, TinyModel, _runtime


def _mtpk(model, **kw):
    return generate_mtpk(
        _runtime(model, mtp_enabled=True), [0],
        speculative_depth=3, mtp_history_policy="committed",
        verify_strategy="batched", stop_token_ids=set(), **kw,
    )


def test_presence_penalty_demotes_a_seen_token():
    # Token 0 leads token 1 by exactly 1.0. It has appeared in the completion,
    # so a presence_penalty of 2.0 (one-off) must drop its logit 5.0 -> 3.0,
    # below token 1's 4.0, flipping the argmax. No temperature/top-p/top-k
    # distortion (temperature=1.0, top_p=1.0, top_k=0).
    logits = np.array([5.0, 4.0, 0.0, 0.0])
    counts = {0: 3}  # token 0 appeared 3x; presence is a flat one-off regardless of count
    cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, presence_penalty=2.0)
    probs = distribution_from_logits(logits, cfg, token_counts=counts)
    assert int(np.argmax(probs)) == 1


def test_frequency_penalty_scales_with_count():
    # frequency_penalty is linear in the count: 0.5 * 4 = 2.0 -> token 0: 5.0 -> 3.0
    # < token 1's 4.0. (A count of 1 at 0.5 would be only -0.5 and NOT flip it,
    # which is what distinguishes frequency from presence.)
    logits = np.array([5.0, 4.0, 0.0, 0.0])
    cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, frequency_penalty=0.5)
    assert int(np.argmax(distribution_from_logits(logits, cfg, token_counts={0: 4}))) == 1
    # count too small to flip -> token 0 still wins (proves it's count-scaled, not flat)
    assert int(np.argmax(distribution_from_logits(logits, cfg, token_counts={0: 1}))) == 0


def test_zero_penalties_are_byte_identical_to_baseline():
    # Default 0.0 penalties must be an EXACT no-op vs the current sampler, even
    # when token_counts is supplied. This is the exactness-preservation guarantee
    # that keeps MTP byte-identical to today when the knobs are unset.
    logits = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    base = distribution_from_logits(logits, SamplerConfig(temperature=0.7, top_p=0.9, top_k=3))
    withp = distribution_from_logits(
        logits,
        SamplerConfig(temperature=0.7, top_p=0.9, top_k=3, presence_penalty=0.0, frequency_penalty=0.0),
        token_counts={0: 3, 1: 2},
    )
    assert np.array_equal(base, withp)


def test_penalties_clamped_to_openai_range():
    # Out-of-range penalties clamp to [-2, 2] (OpenAI range). With clamping,
    # presence_penalty=100 becomes 2.0: token 0 (5.0) -> 3.0, still > token 1 (2.0),
    # so token 0 keeps winning. Without clamping it would crater to -95 and flip.
    logits = np.array([5.0, 2.0])
    cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, presence_penalty=100.0)
    assert int(np.argmax(distribution_from_logits(logits, cfg, token_counts={0: 1}))) == 0


def test_apply_penalties_mlx_matches_numpy_reference():
    # On-device MLX penalty must produce the same penalized logits as the NumPy
    # reference, so the runtime hot path and the reference path stay in lockstep.
    raw = [5.0, 4.0, 3.0, 1.0, 0.0]
    counts = {0: 3, 2: 1}
    ref = apply_penalties(np.array(raw), counts, presence_penalty=1.5, frequency_penalty=0.5)
    mlx_out = apply_penalties_mlx(mx.array(raw, dtype=mx.float32), counts,
                                  presence_penalty=1.5, frequency_penalty=0.5)
    mx.eval(mlx_out)
    assert np.allclose(np.asarray(mlx_out), ref, atol=1e-5)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("presence,frequency", [(0.01, 0.0), (0.05, 0.0), (0.0, 0.05), (0.3, 0.0)])
def test_a_small_penalty_breaks_a_tie_on_a_16_bit_row(dtype, presence, frequency):
    # At 16.875 a BF16 step is 0.125: taken off the 16-bit row, 0.05 vanished,
    # the seen token kept the tie, and one agent picked another word than the
    # same agent in a group, whose rows were already 32-bit.
    row = mx.array([16.875, 16.875, 3.0, -2.0], dtype=dtype)
    penalized = apply_penalties_mlx(row, {0: 1}, presence, frequency)
    np.testing.assert_allclose(
        np.asarray(penalized.astype(mx.float32)),
        [16.875 - presence - frequency, 16.875, 3.0, -2.0],
        rtol=0,
        atol=2e-6,
    )
    cfg = SamplerConfig(
        temperature=0.0, top_p=1.0, top_k=20, presence_penalty=presence, frequency_penalty=frequency
    )
    token, _ = gen._sample_from_logits(row, cfg, np.random.default_rng(0), token_counts={0: 1})
    assert token == 1
    # The sampled read of the same row has the probabilities of the 64-bit reference.
    warm = replace(cfg, temperature=1.0)
    got = sparse_distribution_from_mlx_logits(row, warm, token_counts={0: 1}).to_dense()
    want = distribution_from_logits(np.array([16.875, 16.875, 3.0, -2.0]), warm, token_counts={0: 1})
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)


def test_apply_penalties_mlx_zero_is_exact_noop_identity():
    logits = mx.array([5.0, 4.0, 0.0], dtype=mx.float32)
    # both penalties 0 -> same object back (no scatter, no copy) => exactness
    assert apply_penalties_mlx(logits, {0: 9}, 0.0, 0.0) is logits
    # no counts -> also a no-op
    assert apply_penalties_mlx(logits, None, 2.0, 2.0) is logits


def test_sparse_distribution_from_mlx_logits_applies_penalty_before_filtering():
    # The MLX sparse builder (the runtime hot path) must penalize raw logits
    # before temperature/top-k/top-p. frequency 2.0 (clamp) * count 4 = 8 craters
    # token 0 (5.0 -> -3.0) below token 1 (4.0), flipping the distribution argmax.
    logits = mx.array([5.0, 4.0, 0.0, 0.0], dtype=mx.float32)
    cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=20, frequency_penalty=2.0)
    base = sparse_distribution_from_mlx_logits(logits, cfg)
    pen = sparse_distribution_from_mlx_logits(logits, cfg, token_counts={0: 4})
    assert int(np.argmax(base.to_dense())) == 0
    assert int(np.argmax(pen.to_dense())) == 1


def test_generate_mtpk_applies_presence_penalty_greedy_per_position():
    # The fake target emits constant [0,1,0,0] -> unpenalized greedy output is all
    # 1s (the existing suite asserts [1,1,1,1]). With presence_penalty=1.5 each
    # newly-seen token is demoted, so the per-position argmax walks 1 -> 0 -> 2 -> 3.
    out = _mtpk(
        AcceptingTinyMTPModel(),
        max_tokens=4,
        sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=20, presence_penalty=1.5),
    )
    assert out.tokens == [1, 0, 2, 3]


def test_generate_mtpk_zero_penalty_is_unchanged():
    cfg = dict(temperature=0.6, top_p=0.95, top_k=20)
    base = _mtpk(AcceptingTinyMTPModel(), max_tokens=5, sampler=SamplerConfig(**cfg))
    withz = _mtpk(
        AcceptingTinyMTPModel(), max_tokens=5,
        sampler=SamplerConfig(**cfg, presence_penalty=0.0, frequency_penalty=0.0),
    )
    assert withz.tokens == base.tokens


def test_generate_mtpk_matches_generate_ar_with_penalty_per_position():
    # SC7: native-MTP decode with per-position penalties is token-for-token
    # identical to sequential AR decode with the same penalty + seed. This is the
    # definition of "per-position / identical-to-sequential-decode".
    cfg = SamplerConfig(temperature=0.0, top_p=1.0, top_k=20, presence_penalty=1.5)
    mtp = _mtpk(AcceptingTinyMTPModel(), max_tokens=6, sampler=cfg)
    ar = generate_ar(
        _runtime(TinyModel(), mtp_enabled=True), [0],
        max_tokens=6, sampler=cfg, stop_token_ids=set(),
    )
    assert mtp.tokens == ar.tokens
    assert len(mtp.tokens) == 6
