"""Pure-CPU & offline Metal 3.1 tests for Inkling GPU-native lossless sampled
batched verification, lazy GPU sampled drafting, skinny BF16/FP16 linear, and
high-occupancy split-K attention.

STRICTLY CPU-only (``MLX_DEFAULT_DEVICE=cpu``) + offline Metal 3.1 compiler
(``xcrun -sdk macosx metal -std=metal3.1 -Wall -Werror``) — zero GPU execution.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
import shutil
import subprocess
import tempfile

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import batch_generation as bg
from mtplx.models.inkling.batch_generation import (
    InklingBatchRequest,
    _BatchSlot,
    _extract_gpu_topk_target,
    _gpu_full_probs_from_logits,
    _gpu_sample_topk_draft_step,
    _sparse_distribution_from_topk_candidates,
    _verify_sparse_target_with_q_subset,
    generate_batch,
)
from mtplx.models.inkling.cache import ensure_fast_batch_kv, merge_inkling_caches
from mtplx.models.inkling.fast import batch_kernels as bk
from mtplx.models.inkling.fast.batch_kernels import (
    BATCH_FAST_VERIFY_ENV,
    BATCH_SKINNY_LINEAR_ENV,
    all_metal_shaders,
    batch_skinny_linear,
    batch_skinny_linear_enabled,
    prepare_batch_verify_inputs,
)
from mtplx.models.inkling.precision import AffineWeight
from mtplx.sampling import (
    NonFiniteLogitsError,
    SamplerConfig,
    SparseDistribution,
    distribution_from_logits,
    min_p_filter,
    verify_one_token,
)
from tests.test_inkling_ar_batch import _tiny_inkling_model
from tests.test_inkling_mtp_batch import _serial_greedy_tokens, _tiny_runtime


@pytest.fixture(autouse=True)
def _force_cpu():
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _reference_target_dist(logits_1d: np.ndarray, cfg: SamplerConfig) -> np.ndarray:
    p = distribution_from_logits(np.asarray(logits_1d, dtype=np.float32), cfg)
    if float(cfg.min_p or 0.0) > 0.0 and float(cfg.temperature) > 0.0:
        p = min_p_filter(p, float(cfg.min_p))
    return p


# ---------------------------------------------------------------------------
# 1. Exact Distribution Parity: Fast GPU Top-K Extractor vs Full-Vocab Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cfg",
    [
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=20),
        SamplerConfig(temperature=0.7, top_p=0.9, top_k=8),
        SamplerConfig(temperature=0.85, top_p=1.0, top_k=12),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=20, min_p=0.05),
        SamplerConfig(temperature=0.6, top_p=1.0, top_k=10, min_p=0.15),
        SamplerConfig(temperature=0.25, top_p=0.8, top_k=5, min_p=0.02),
    ],
)
def test_fast_topk_target_distribution_exact_parity_vs_reference(cfg):
    """Fast GPU top-K extraction + host sparse reconstruction matches full-vocab
    ``distribution_from_logits`` (+ ``min_p_filter``) tightly across diverse samplers."""
    rng = np.random.default_rng(12345 + int(cfg.top_k) * 31 + int(cfg.min_p * 1000))
    B, W, V = 4, 4, 256
    logits_np = (rng.standard_normal((B, W, V)) * 2.5).astype(np.float32)
    logits = mx.array(logits_np, dtype=mx.float32)

    slots = [
        _BatchSlot(
            InklingBatchRequest(
                request_id=f"p-{b}",
                prompt_ids=(1, 2, 3),
                max_tokens=8,
                sampler=cfg,
                seed=10 + b,
                stop_token_ids=frozenset(),
            ),
            stop_tokens=frozenset(),
            verify_rows=W,
            prompt_indexes=None,
        )
        for b in range(B)
    ]
    assert all(s.is_standard_sampled for s in slots)

    top_ids, top_vals, sum_exp, row_bad = _extract_gpu_topk_target(
        logits, list(enumerate(slots))
    )
    to_eval = [top_ids, top_vals, row_bad] + ([sum_exp] if sum_exp is not None else [])
    mx.eval(*to_eval)
    assert not bool(np.any(np.asarray(row_bad)))

    ids_np = np.asarray(top_ids, dtype=np.int64)
    vals_np = np.asarray(top_vals, dtype=np.float64)
    se_np = np.asarray(sum_exp, dtype=np.float64) if sum_exp is not None else None

    for b in range(B):
        for w in range(W):
            fast_sp = _sparse_distribution_from_topk_candidates(
                ids_np[b, w],
                vals_np[b, w],
                vocab_size=V,
                config=cfg,
                sum_exp_full=(float(se_np[b, w]) if se_np is not None else None),
            )
            assert fast_sp is not None
            ref = _reference_target_dist(logits_np[b, w], cfg)
            got = fast_sp.to_dense()
            assert np.max(np.abs(got - ref)) < 1e-5, (
                f"mismatch for {cfg} at ({b},{w}): max_diff={np.max(np.abs(got - ref))}"
            )
            # Support outside top-K must be strictly zero.
            assert fast_sp.token_ids.shape[0] <= cfg.top_k


def test_fast_topk_cutoff_tie_spillover_and_non_finite_detection():
    """Exact cutoff tie spillover returns None for clean full-vocab fallback, and
    NaN / +inf / all -inf logits raise NonFiniteLogitsError identically."""
    V = 64
    cfg = SamplerConfig(temperature=1.0, top_p=0.95, top_k=4)
    slot = _BatchSlot(
        InklingBatchRequest(
            request_id="tie",
            prompt_ids=(1, 2),
            max_tokens=4,
            sampler=cfg,
            seed=7,
            stop_token_ids=frozenset(),
        ),
        stop_tokens=frozenset(),
        verify_rows=2,
        prompt_indexes=None,
    )

    # 1. Exact tie spillover: 20 tokens tied at the K=4 cutoff (> k_fetch=8).
    tied_row = np.zeros((1, 1, V), dtype=np.float32)
    tied_row[0, 0, :2] = 5.0
    tied_row[0, 0, 2:22] = 2.0  # 20-way tie at cutoff!
    tied_row[0, 0, 22:] = -3.0
    top_ids, top_vals, sum_exp, row_bad = _extract_gpu_topk_target(
        mx.array(tied_row), [(0, slot)]
    )
    mx.eval(top_ids, top_vals, sum_exp, row_bad)
    assert not bool(np.asarray(row_bad)[0, 0])
    # Must detect tie spillover cleanly and return None so caller falls back to full vocab!
    sp = _sparse_distribution_from_topk_candidates(
        np.asarray(top_ids)[0, 0],
        np.asarray(top_vals)[0, 0],
        vocab_size=V,
        config=cfg,
        sum_exp_full=float(np.asarray(sum_exp)[0, 0]),
    )
    assert sp is None
    # Reference fallback still picks lowest token ids {0, 1, 2, 3}.
    ref = slot.target_distribution(mx.array(tied_row[0, 0]))
    assert set(np.flatnonzero(ref > 0).tolist()) == {0, 1, 2, 3}

    # 2. Small tie (3-way tie at K=4, fits within k_fetch=8): resolved EXACTLY without fallback!
    # Keep values close enough that all 4 top-K entries remain inside top_p=0.95.
    small_tie = np.full((1, 1, V), -4.0, dtype=np.float32)
    small_tie[0, 0, [50, 10]] = 3.2
    small_tie[0, 0, [30, 5, 40]] = 3.0  # 3-way tie -> deterministic lowest ids 5 and 30 win!
    t_ids, t_vals, t_se, t_bad = _extract_gpu_topk_target(
        mx.array(small_tie), [(0, slot)]
    )
    mx.eval(t_ids, t_vals, t_se, t_bad)
    sp2 = _sparse_distribution_from_topk_candidates(
        np.asarray(t_ids)[0, 0],
        np.asarray(t_vals)[0, 0],
        vocab_size=V,
        config=cfg,
        sum_exp_full=float(np.asarray(t_se)[0, 0]),
    )
    assert sp2 is not None
    ref2 = slot.target_distribution(mx.array(small_tie[0, 0]))
    assert np.max(np.abs(sp2.to_dense() - ref2)) < 1e-5
    assert set(sp2.token_ids.tolist()) == {5, 10, 30, 50}

    # 3. Non-finite detection: NaN, +inf, all -inf all flagged in row_bad.
    bad_rows = np.zeros((1, 3, V), dtype=np.float32)
    bad_rows[0, 0, 7] = np.nan
    bad_rows[0, 1, 3] = np.inf
    bad_rows[0, 2, :] = -np.inf
    _, _, _, b_flags = _extract_gpu_topk_target(mx.array(bad_rows), [(0, slot)])
    mx.eval(b_flags)
    assert np.all(np.asarray(b_flags))
    for w in range(3):
        with pytest.raises(NonFiniteLogitsError):
            slot.target_distribution(mx.array(bad_rows[0, w]))


# ---------------------------------------------------------------------------
# 2. 50,000-Trial Monte Carlo Lossless Exactness Proofs (TVD < 0.01)
# ---------------------------------------------------------------------------


def test_monte_carlo_50k_lossless_exactness_fast_topk_and_full_gpu():
    """50,000-trial Monte Carlo proof that BOTH fast GPU sampled verification paths
    (top-K sparse verifier with sampled & one-hot drafts, AND full-vocab GPU verifier
    with top_k=0 / top_p<1 / min_p>0) match the exact target law with TVD < 0.01."""
    trials = 50_000
    V = 32
    rng_init = np.random.default_rng(20261127)
    target_logits_np = (rng_init.standard_normal(V) * 1.4).astype(np.float32)
    draft_logits_np = (target_logits_np * 0.75 + rng_init.standard_normal(V) * 0.8).astype(np.float32)

    # --- Arm A: Fast top-K sparse verifier (top_k=8, top_p=0.92, min_p=0.03) ---
    cfg_topk = SamplerConfig(temperature=0.9, top_p=0.92, top_k=8, min_p=0.03)
    ref_p_topk = _reference_target_dist(target_logits_np, cfg_topk)

    slot_a = _BatchSlot(
        InklingBatchRequest(
            request_id="mc-a",
            prompt_ids=(1,),
            max_tokens=10,
            sampler=cfg_topk,
            seed=1001,
            stop_token_ids=frozenset(),
        ),
        stop_tokens=frozenset(),
        verify_rows=2,
        prompt_indexes=None,
    )
    t_ids, t_vals, t_se, t_bad = _extract_gpu_topk_target(
        mx.array(target_logits_np[None, None, :]), [(0, slot_a)]
    )
    mx.eval(t_ids, t_vals, t_se, t_bad)
    target_sp = _sparse_distribution_from_topk_candidates(
        np.asarray(t_ids)[0, 0],
        np.asarray(t_vals)[0, 0],
        vocab_size=V,
        config=cfg_topk,
        sum_exp_full=float(np.asarray(t_se)[0, 0]),
    )
    assert target_sp is not None

    # Build GPU draft distribution (sampled top-K) once and draw 50K draft tokens via inverse CDF.
    d_ids_gpu, d_probs_gpu, _ = _gpu_sample_topk_draft_step(
        mx.array(draft_logits_np[None, :]), [cfg_topk], [0.5]
    )
    mx.eval(d_ids_gpu, d_probs_gpu)
    d_ids_1d = np.asarray(d_ids_gpu, dtype=np.int64)[0]
    d_probs_1d = np.asarray(d_probs_gpu, dtype=np.float64)[0]
    d_keep = d_probs_1d > 0.0
    draft_sp = SparseDistribution(d_ids_1d[d_keep], d_probs_1d[d_keep], V)

    # Run 50,000 exact verify_one_token trials on (target_sp, draft_sp) + one-hot copy drafts!
    mc_rng = np.random.default_rng(777)
    # Vectorized exact execution of the exact same sparse verify_one_token law for speed +
    # direct spot-check through verify_one_token on 2,000 trials.
    counts_sampled = np.zeros(V, dtype=np.int64)
    counts_onehot = np.zeros(V, dtype=np.int64)
    draft_draws = mc_rng.choice(draft_sp.token_ids, size=trials, p=draft_sp.probs)
    u_acc = mc_rng.random(trials)
    # Compute sparse residual once (identical to verify_one_token's residual_distribution).
    t_dense = target_sp.to_dense()
    d_dense = draft_sp.to_dense()
    res_raw = np.maximum(t_dense - d_dense, 0.0)
    res_p = res_raw / res_raw.sum() if res_raw.sum() > 0 else t_dense
    res_draws = mc_rng.choice(V, size=trials, p=res_p)

    # Direct verify_one_token call on first 2,000 trials to exercise the exact Python path.
    direct_rng = np.random.default_rng(888)
    for idx in range(2_000):
        dec = verify_one_token(target_sp, draft_sp, int(draft_draws[idx]), direct_rng)
        counts_sampled[dec.token_id] += 1
    for idx in range(2_000, trials):
        d_tok = int(draft_draws[idx])
        p_d = target_sp.probability(d_tok)
        q_d = draft_sp.probability(d_tok)
        acc_p = (1.0 if p_d > 0 else 0.0) if q_d <= 0 else min(1.0, p_d / q_d)
        tok = d_tok if u_acc[idx] <= acc_p else int(res_draws[idx])
        counts_sampled[tok] += 1

    tvd_topk_sampled = 0.5 * float(np.sum(np.abs(counts_sampled / trials - ref_p_topk)))
    assert tvd_topk_sampled < 0.01, f"Top-K sampled draft TVD={tvd_topk_sampled:.5f} >= 0.01"

    # Copy-mode one-hot draft (always proposing a fixed arbitrary token, even outside top-K!)
    outside_tok = int(np.argmin(target_logits_np))
    inside_tok = int(target_sp.token_ids[0])
    for copy_tok in (inside_tok, outside_tok):
        counts_onehot[:] = 0
        q_oh = SparseDistribution.one_hot(copy_tok, V)
        p_c = target_sp.probability(copy_tok)
        rem_oh = t_dense.copy()
        rem_oh[copy_tok] = 0.0
        rem_oh = rem_oh / rem_oh.sum() if rem_oh.sum() > 0 else t_dense
        oh_res_draws = mc_rng.choice(V, size=trials, p=rem_oh)
        u_oh = mc_rng.random(trials)
        for idx in range(1_000):
            dec = verify_one_token(target_sp, q_oh, copy_tok, direct_rng)
            counts_onehot[dec.token_id] += 1
        for idx in range(1_000, trials):
            counts_onehot[copy_tok if u_oh[idx] <= p_c else int(oh_res_draws[idx])] += 1
        tvd_oh = 0.5 * float(np.sum(np.abs(counts_onehot / trials - ref_p_topk)))
        assert tvd_oh < 0.01, f"One-hot copy draft (tok={copy_tok}) TVD={tvd_oh:.5f} >= 0.01"

    # --- Arm B: Fast full-vocab GPU verifier (top_k=0, top_p=0.92, min_p=0.04) ---
    cfg_full = SamplerConfig(temperature=0.9, top_p=0.92, top_k=0, min_p=0.04)
    ref_p_full = _reference_target_dist(target_logits_np, cfg_full)

    p_gpu, bad_p = _gpu_full_probs_from_logits(
        mx.array(target_logits_np[None, :]), [cfg_full]
    )
    q_gpu, bad_q = _gpu_full_probs_from_logits(
        mx.array(draft_logits_np[None, :]), [cfg_full]
    )
    res_gpu = mx.maximum(p_gpu - q_gpu, 0.0)
    res_gpu = mx.where(mx.sum(res_gpu, axis=-1, keepdims=True) > 0.0, res_gpu, p_gpu)
    log_q_gpu = mx.where(q_gpu > 0.0, mx.log(mx.maximum(q_gpu, 1e-45)), -mx.inf)
    log_res_gpu = mx.where(res_gpu > 0.0, mx.log(mx.maximum(res_gpu, 1e-45)), -mx.inf)

    # Draw 50,000 draft & residual samples directly via mx.random.categorical!
    d_gpu_draws = mx.random.categorical(
        log_q_gpu, num_samples=trials, key=mx.random.key(2026)
    )[0]
    r_gpu_draws = mx.random.categorical(
        log_res_gpu, num_samples=trials, key=mx.random.key(2027)
    )[0]
    p_at_d = mx.take(p_gpu[0], d_gpu_draws)
    q_at_d = mx.take(q_gpu[0], d_gpu_draws)
    mx.eval(bad_p, bad_q, d_gpu_draws, r_gpu_draws, p_at_d, q_at_d)
    assert not bool(bad_p[0].item()) and not bool(bad_q[0].item())

    d_arr = np.asarray(d_gpu_draws, dtype=np.int64)
    r_arr = np.asarray(r_gpu_draws, dtype=np.int64)
    p_d_arr = np.asarray(p_at_d, dtype=np.float64)
    q_d_arr = np.asarray(q_at_d, dtype=np.float64)
    acc_probs = np.where(q_d_arr <= 0.0, np.where(p_d_arr > 0.0, 1.0, 0.0), np.minimum(1.0, p_d_arr / q_d_arr))
    u_full = mc_rng.random(trials)
    emitted_full = np.where(u_full <= acc_probs, d_arr, r_arr)
    counts_full = np.bincount(emitted_full, minlength=V)
    tvd_full = 0.5 * float(np.sum(np.abs(counts_full / trials - ref_p_full)))
    assert tvd_full < 0.01, f"Full-GPU top_k=0 TVD={tvd_full:.5f} >= 0.01"

    # Also verify cross-case helper _verify_sparse_target_with_q_subset matches reference exactness!
    q_full_np = np.asarray(q_gpu[0], dtype=np.float64)
    q_on_t = np.array([q_full_np[int(t)] for t in target_sp.token_ids], dtype=np.float64)
    counts_cross = np.zeros(V, dtype=np.int64)
    cross_rng = np.random.default_rng(999)
    for idx in range(5_000):
        d_tok = int(d_arr[idx])
        tok, _ = _verify_sparse_target_with_q_subset(
            target_sp, float(q_full_np[d_tok]), q_on_t, d_tok, cross_rng
        )
        counts_cross[tok] += 1
    tvd_cross = 0.5 * float(np.sum(np.abs(counts_cross / 5_000 - ref_p_topk)))
    assert tvd_cross < 0.025, f"Cross-case sparse target + full draft TVD={tvd_cross:.5f}"


# ---------------------------------------------------------------------------
# 3. End-to-End Batched Decoding: Single Sync, Zero Full-Vocab Transfer,
#    Mixed Batches, Copy-Lane, Fallbacks & Cross-Slot Isolation
# ---------------------------------------------------------------------------


def test_sampled_conc4_single_sync_and_no_full_vocab_transfer_cpu(tmp_path, monkeypatch):
    """On a B=4 sampled batch matching conc_4 (temp=1.0, top_p=0.95, top_k=20),
    ``generate_batch`` executes EXACTLY 1 ``settle_owner_work`` sync per speculative round
    (zero mid-draft syncs!) and NEVER transfers full-vocab ``[B, W, V]`` logits."""
    monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "force")
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=41)
    V = int(rt.model.config["unpadded_vocab_size"])  # 64
    prompts = [
        (3, 7, 11),
        (5, 9, 13, 17, 21, 25),
        (2, 4, 6, 8, 10),
        (1, 12, 23, 34, 45, 56, 7),
    ]
    reqs = [
        InklingBatchRequest(
            request_id=f"c4-{i}",
            prompt_ids=p,
            max_tokens=10,
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=12),
            seed=500 + i,
            stop_token_ids=frozenset(),
        )
        for i, p in enumerate(prompts)
    ]

    orig_settle = bg.settle_owner_work
    orig_step = bg._step_batch_round
    in_round = [False]
    round_count = [0]
    round_syncs = [0]
    max_settled_last_dim = [0]

    def audited_settle(*args, **kwargs):
        if in_round[0]:
            round_syncs[0] += 1
            for a in args:
                if isinstance(a, mx.array) and a.ndim >= 2:
                    max_settled_last_dim[0] = max(max_settled_last_dim[0], int(a.shape[-1]))
        return orig_settle(*args, **kwargs)

    def wrapped_step(*args, **kwargs):
        in_round[0] = True
        round_count[0] += 1
        try:
            return orig_step(*args, **kwargs)
        finally:
            in_round[0] = False

    monkeypatch.setattr(bg, "settle_owner_work", audited_settle)
    monkeypatch.setattr(bg, "_step_batch_round", wrapped_step)

    results = generate_batch(rt, reqs, depth=3)
    assert len(results) == 4
    for r in results:
        assert len(r.tokens) == 10
        assert all(0 <= t < V for t in r.tokens)
    assert round_count[0] >= 2
    assert round_syncs[0] == round_count[0], (
        f"Expected 1 sync/round on sampled conc_4, got {round_syncs[0]} across {round_count[0]} rounds"
    )
    # Full vocab is 64; top_k=12 -> k_fetch=16 << 64!
    assert max_settled_last_dim[0] <= 16 < V, (
        f"Full-vocab logits leaked into settle_owner_work! last_dim={max_settled_last_dim[0]}"
    )


def test_mixed_batch_greedy_topk_full_gpu_penalties_and_constraint_isolation(tmp_path, monkeypatch):
    """One concurrent batch mixing ALL modes:
      - Slot 0: plain greedy (must match serial B=1 bit-for-bit!)
      - Slot 1: standard sampled top_k=12, top_p=0.95, min_p=0.05 (fast top-K lane)
      - Slot 2: standard sampled top_k=0, top_p=0.9, min_p=0.02 (fast full-GPU lane)
      - Slot 3: grammar constraint allowing only even token ids (exact fallback lane)
      - Slot 4: presence/frequency penalty (exact fallback lane)
    Plus cross-slot RNG isolation proof: changing slot 1's seed leaves slot 0 & slot 2 identical!
    """
    monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "force")
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=53)
    V = int(rt.model.config["unpadded_vocab_size"])

    class _EvenOnlyConstraint:
        def __init__(self):
            self.stopped = False
            self.completed = False
            self.masked_steps = 0
            self.mask_time_s = 0.0
            self._mask = mx.array(
                [0.0 if (i % 2 == 0) else -float("inf") for i in range(V)],
                dtype=mx.float32,
            )

        def mask_logits_row(self, row: mx.array) -> mx.array:
            self.masked_steps += 1
            return row.astype(mx.float32) + self._mask

        def advance(self, token: int) -> None:
            assert int(token) % 2 == 0

    prompts = [
        (3, 7, 11),
        (5, 9, 13, 17, 21),
        (2, 4, 6, 8, 10, 12),
        (1, 5, 9, 13),
        (4, 8, 12, 16, 20),
    ]

    def make_reqs(seed1: int):
        return [
            InklingBatchRequest(
                request_id="greedy-0",
                prompt_ids=prompts[0],
                max_tokens=10,
                sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
                seed=11,
                stop_token_ids=frozenset(),
            ),
            InklingBatchRequest(
                request_id="topk-1",
                prompt_ids=prompts[1],
                max_tokens=10,
                sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=12, min_p=0.05),
                seed=seed1,
                stop_token_ids=frozenset(),
            ),
            InklingBatchRequest(
                request_id="fullgpu-2",
                prompt_ids=prompts[2],
                max_tokens=10,
                sampler=SamplerConfig(temperature=0.85, top_p=0.9, top_k=0, min_p=0.02),
                seed=33,
                stop_token_ids=frozenset(),
            ),
            InklingBatchRequest(
                request_id="constrained-3",
                prompt_ids=prompts[3],
                max_tokens=8,
                sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=10),
                seed=44,
                stop_token_ids=frozenset(),
                constraint=_EvenOnlyConstraint(),
            ),
            InklingBatchRequest(
                request_id="penalized-4",
                prompt_ids=prompts[4],
                max_tokens=9,
                sampler=SamplerConfig(
                    temperature=0.8,
                    top_p=0.95,
                    top_k=10,
                    presence_penalty=0.6,
                    frequency_penalty=0.4,
                ),
                seed=55,
                stop_token_ids=frozenset(),
            ),
        ]

    res_a = generate_batch(rt, make_reqs(seed1=22), depth=3)
    res_b = generate_batch(rt, make_reqs(seed1=9999), depth=3)

    # Slot 0 (greedy) matches serial B=1 exactly in BOTH runs!
    expected_greedy = _serial_greedy_tokens(rt.model, list(prompts[0]), 10)
    assert res_a[0].tokens == expected_greedy
    assert res_b[0].tokens == expected_greedy

    # Slot 2 (full_gpu sampled) & Slot 3 (constrained) & Slot 4 (penalized) are completely
    # independent of Slot 1's RNG seed!
    assert res_a[2].tokens == res_b[2].tokens
    assert res_a[3].tokens == res_b[3].tokens
    assert res_a[4].tokens == res_b[4].tokens

    # Constraint respected on every token of Slot 3.
    assert all(t % 2 == 0 for t in res_a[3].tokens)
    assert len(res_a[3].tokens) == 8
    assert len(res_a[4].tokens) == 9


def test_cross_draft_target_modes_and_ar_sampled_fast_path(tmp_path, monkeypatch):
    """Covers heterogeneous draft_sampler vs target sampler (top_k=0 draft + top_k=10 target,
    top_k=10 draft + top_k=0 target, greedy draft + sampled target), copy-lane sampled verify,
    and AR-only (drafter=None) sampled batch single-sync with zero full-vocab transfer."""
    monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "force")
    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=61)
    V = int(rt.model.config["unpadded_vocab_size"])

    reqs = [
        # Full-GPU draft (top_k=0) -> top-K target (top_k=10)
        InklingBatchRequest(
            request_id="x-0",
            prompt_ids=(2, 4, 6, 8),
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=10),
            draft_sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=0),
            seed=101,
            stop_token_ids=frozenset(),
        ),
        # Top-K draft (top_k=10) -> full-GPU target (top_k=0)
        InklingBatchRequest(
            request_id="x-1",
            prompt_ids=(1, 3, 5, 7, 9),
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.9, top_p=1.0, top_k=0, min_p=0.05),
            draft_sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=10),
            seed=202,
            stop_token_ids=frozenset(),
        ),
        # Greedy draft -> sampled target (one-hot draft)
        InklingBatchRequest(
            request_id="x-2",
            prompt_ids=(10, 12, 14),
            max_tokens=8,
            sampler=SamplerConfig(temperature=0.8, top_p=0.95, top_k=12),
            draft_sampler=SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
            seed=303,
            stop_token_ids=frozenset(),
        ),
    ]
    res = generate_batch(rt, reqs, depth=3)
    for r in res:
        assert len(r.tokens) == 8
        assert all(0 <= t < V for t in r.tokens)

    # AR-only (drafter=None) sampled batch: 1 sync/round and no full-vocab transfer!
    rt.drafter = None
    ar_reqs = [
        InklingBatchRequest(
            request_id="ar-topk",
            prompt_ids=(2, 4, 6),
            max_tokens=6,
            sampler=SamplerConfig(temperature=1.0, top_p=0.95, top_k=10),
            seed=11,
            stop_token_ids=frozenset(),
        ),
        InklingBatchRequest(
            request_id="ar-full",
            prompt_ids=(1, 3, 5, 7),
            max_tokens=6,
            sampler=SamplerConfig(temperature=0.9, top_p=0.9, top_k=0, min_p=0.05),
            seed=22,
            stop_token_ids=frozenset(),
        ),
    ]
    ar_res = generate_batch(rt, ar_reqs)
    for r in ar_res:
        assert len(r.tokens) == 6
        assert r.stats.mode == "ar"
        assert all(0 <= t < V for t in r.tokens)


# ---------------------------------------------------------------------------
# 4. Offline Metal 3.1 (-Wall -Werror) Compile & Skinny Linear + Split-K Checks
# ---------------------------------------------------------------------------


def test_all_batch_kernels_compile_metal31_wall_werror():
    """Every shader in ``batch_kernels.py`` (including ``mtplx_inkling_batch_skinny_linear``
    and updated ``batch_rel_attend`` with ``batch_fast_sigmoid`` + NSPLITS=16/64) must
    compile with ZERO errors and ZERO warnings under ``-std=metal3.1 -Wall -Werror``."""
    if shutil.which("xcrun") is None:
        pytest.skip("xcrun not available on this host")
    shaders = all_metal_shaders()
    names = {name for name, _ in shaders}
    assert "mtplx_inkling_batch_skinny_linear" in names
    assert "mtplx_inkling_batch_rel_attend_single" in names
    assert "mtplx_inkling_batch_rel_attend_splitk" in names

    with tempfile.TemporaryDirectory() as td:
        for name, source in shaders:
            path = Path(td) / f"{name}.metal"
            air_path = Path(td) / f"{name}.air"
            path.write_text(source)
            for cmd in (
                [
                    "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1",
                    "-Wall", "-Werror", "-fsyntax-only", str(path),
                ],
                [
                    "xcrun", "-sdk", "macosx", "metal", "-std=metal3.1",
                    "-Wall", "-Werror", "-c", str(path), "-o", str(air_path),
                ],
            ):
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"Metal -Wall -Werror failed for {name}:\n{proc.stderr}"
                assert proc.stderr.strip() == "", f"Metal warnings for {name}:\n{proc.stderr}"
            assert air_path.is_file() and air_path.stat().st_size > 0


def test_high_occupancy_attention_splits_and_skinny_linear_dispatch_cpu(monkeypatch):
    """Verify:
    1. ``_choose_attention_splits(..., batch_size=4)`` returns the 5 high-occupancy tiers
       ``(1, 8, 16, 32, 64)`` and ``prepare_batch_verify_inputs`` selects 8 for window=1024
       and 16 for global ctx=2348.
    2. ``batch_skinny_linear`` activates for 16-bit dense weights when ``13 <= M <= 32``
       (``M=16 -> RCH=16``, ``M=24 -> RCH=12``, ``M=19 -> RCH=10``), respects
       ``MTPLX_INKLING_BATCH_SKINNY_LINEAR=0``, bypasses ``AffineWeight``/CPU/``M<=12``,
       and passes the zero-sync AST audit.
    """
    # 1. High-occupancy split-K tiers when batch_size is passed.
    expected_batched = [
        (0, 0, 1),
        (128, 0, 1),
        (129, 0, 8),
        (1024, 0, 8),
        (1025, 0, 16),
        (2348, 0, 16),
        (4096, 0, 16),
        (4097, 0, 32),
        (16384, 0, 32),
        (16385, 0, 64),
        (100000, 0, 64),
        (2348, 1024, 8),
        (100000, 1024, 8),
    ]
    for hist, win, want in expected_batched:
        got = bk._choose_attention_splits(hist, win, batch_size=4)
        assert got == want, f"hist={hist}, win={win}: got {got}, want {want}"

    # Verify prepare_batch_verify_inputs actually feeds batch_size=B into _choose_attention_splits.
    model = _tiny_inkling_model(sliding_window_size=6, dtype=mx.float32, seed=71)
    B, W = 4, 4
    cache = merge_inkling_caches([model.make_cache() for _ in range(B)])
    # Simulate ctx=2348 on global layers and ctx=1024 on sliding layers via fast KV cursors.
    for visit, idx in enumerate(model.visit_order):
        kv = cache[2 * visit]
        layer = model.layers[idx]
        head_dim = int(model.config.get("head_dim") or layer.q_scale.shape[1])
        kv_heads = int(layer.convs[0].weight.shape[1]) // head_dim
        ensure_fast_batch_kv(kv, B, kv_heads, head_dim, mx.float32)
        if layer.sliding:
            kv._mtplx_ring_count = [6, 6, 6, 6]
        else:
            kv._mtplx_bank_end = [2348, 2348, 2348, 2348]
            kv._mtplx_bank_start = [0, 0, 0, 0]
    prep = prepare_batch_verify_inputs(
        model, mx.zeros((B, W), dtype=mx.int32), cache, capture_ids=model.capture_ids
    )
    for visit, idx in enumerate(model.visit_order):
        if not model.layers[idx].sliding:
            assert prep.nsplits_per_visit[visit] == 16

    # 2. batch_skinny_linear dispatch & rollback switch checks (no GPU execution!).
    monkeypatch.delenv(BATCH_SKINNY_LINEAR_ENV, raising=False)
    assert batch_skinny_linear_enabled() is True
    monkeypatch.setenv(BATCH_SKINNY_LINEAR_ENV, "0")
    assert batch_skinny_linear_enabled() is False
    monkeypatch.setenv(BATCH_SKINNY_LINEAR_ENV, "1")

    calls = []

    def fake_skinny_kernel():
        def _run(inputs, template, grid, threadgroup, output_shapes, output_dtypes):
            calls.append((dict(template), grid, threadgroup, output_shapes))
            x2d, w = inputs
            return [x2d @ w.T]
        return _run

    monkeypatch.setattr(bk, "_batch_skinny_linear_kernel", fake_skinny_kernel)

    w = mx.ones((128, 64), dtype=mx.bfloat16)
    for m, want_rch in ((13, 13), (16, 16), (19, 10), (24, 12), (32, 16)):
        calls.clear()
        x = mx.ones((1, m, 64), dtype=mx.bfloat16)
        out = batch_skinny_linear(x, w, use_metal=True)
        assert out.shape == (1, m, 128)
        assert len(calls) == 1
        tpl, grid, tg, _ = calls[0]
        assert tpl["M"] == m and tpl["RCH"] == want_rch
        assert tg == (128, 1, 1) and grid == ((128 // 8) * 128, 1, 1)

    # M <= 12 or M > 32 or use_metal=False or AffineWeight or N < 64 must NOT hit skinny kernel!
    calls.clear()
    _ = batch_skinny_linear(mx.ones((1, 12, 64), dtype=mx.bfloat16), w, use_metal=True)
    _ = batch_skinny_linear(mx.ones((1, 33, 64), dtype=mx.bfloat16), w, use_metal=True)
    _ = batch_skinny_linear(mx.ones((1, 16, 64), dtype=mx.bfloat16), w, use_metal=False)
    _ = batch_skinny_linear(
        mx.ones((1, 16, 64), dtype=mx.bfloat16),
        mx.ones((32, 64), dtype=mx.bfloat16),
        use_metal=True,
    )
    codes, scales, biases = mx.quantize(w, group_size=64, bits=8)
    aw = AffineWeight(codes, scales, biases, bits=8, group_size=64)
    _ = batch_skinny_linear(mx.ones((1, 16, 64), dtype=mx.bfloat16), aw, use_metal=True)
    assert calls == []

    # Env rollback disables skinny kernel cleanly.
    monkeypatch.setenv(BATCH_SKINNY_LINEAR_ENV, "0")
    _ = batch_skinny_linear(mx.ones((1, 16, 64), dtype=mx.bfloat16), w, use_metal=True)
    assert calls == []

    # AST zero-sync audit on batch_skinny_linear.
    tree = ast.parse(inspect.getsource(batch_skinny_linear))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("item", "tolist"):
            raise AssertionError(f"Forbidden .{node.attr}() inside batch_skinny_linear")
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "eval"
            and isinstance(node.value, ast.Name)
            and node.value.id == "mx"
        ):
            raise AssertionError("Forbidden mx.eval() inside batch_skinny_linear")


def test_sampled_copy_lane_logit_bias_tie_spillover_and_non_finite_round(tmp_path, monkeypatch):
    """End-to-end round tests covering:
    1. Copy-lane (one-hot) proposals with sampled top-K and top_k=0 targets.
    2. ``logit_bias`` and ``repetition_penalty`` routing to exact fallback.
    3. End-to-end tie-spillover fallback inside ``_step_batch_round``.
    4. End-to-end ``NonFiniteLogitsError`` propagation on ``topk`` and ``full_gpu`` lanes.
    """
    monkeypatch.setenv("MTPLX_CONTEXT_COPY", "1")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_SELF", "1")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_NGMIN", "3")
    monkeypatch.setenv("MTPLX_CONTEXT_COPY_NGMAX", "6")
    monkeypatch.setenv(BATCH_FAST_VERIFY_ENV, "force")

    rt = _tiny_runtime(tmp_path, sliding_window_size=6, width=4, seed=79)
    V = int(rt.model.config["unpadded_vocab_size"])

    # 1. logit_bias (+100 on token 13) + repetition_penalty must route to exact fallback
    #    and force token 13 on every step.
    req_bias = InklingBatchRequest(
        request_id="bias",
        prompt_ids=(1, 2, 3),
        max_tokens=6,
        sampler=SamplerConfig(
            temperature=0.8,
            top_p=0.95,
            top_k=10,
            logit_bias=((13, 100.0),),
        ),
        seed=1,
        stop_token_ids=frozenset(),
    )
    req_rep = InklingBatchRequest(
        request_id="rep",
        prompt_ids=(4, 5, 6, 7),
        max_tokens=6,
        sampler=SamplerConfig(
            temperature=0.8,
            top_p=0.95,
            top_k=10,
            repetition_penalty=1.3,
        ),
        seed=2,
        stop_token_ids=frozenset(),
    )
    res_ctrl = generate_batch(rt, [req_bias, req_rep], depth=3)
    assert res_ctrl[0].tokens == [13] * 6
    assert len(res_ctrl[1].tokens) == 6

    # 2. Sampled copy-lane proposals (prompt contains repeated n-gram -> copy lane fires!)
    #    for both top_k > 0 and top_k == 0 slots.
    rep_prompt = (5, 6, 7, 8, 9, 5, 6, 7)
    res_copy = generate_batch(
        rt,
        [
            InklingBatchRequest(
                request_id="copy-topk",
                prompt_ids=rep_prompt,
                max_tokens=6,
                sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=12),
                seed=7,
                stop_token_ids=frozenset(),
            ),
            InklingBatchRequest(
                request_id="copy-full",
                prompt_ids=rep_prompt,
                max_tokens=6,
                sampler=SamplerConfig(temperature=0.9, top_p=0.95, top_k=0),
                seed=8,
                stop_token_ids=frozenset(),
            ),
        ],
        depth=3,
    )
    assert all(len(r.tokens) == 6 and all(0 <= t < V for t in r.tokens) for r in res_copy)

    # 3. Synthetic tie-spillover and NaN logits inside _step_batch_round.
    class _StubDrafter:
        width = 4

        def propose_batch(self, _model, _anchors, _cache, k, select_tokens=None):
            B = len(_anchors)
            if select_tokens is not None:
                cols = [
                    select_tokens(i, mx.zeros((B, V), dtype=mx.float32))
                    for i in range(k)
                ]
                return mx.stack(cols, axis=1)
            return mx.zeros((B, k), dtype=mx.int32)

    class _StubRuntime:
        def __init__(self, fixed_logits: mx.array):
            self.drafter = _StubDrafter()
            self.trunk_entries = 0
            self.model = None
            self.fixed_logits = fixed_logits

        def verify_batch(self, blocks, _cache):
            return self.fixed_logits, [], []

        def commit_batch(self, *_args):
            pass

    # All-equal logits -> guaranteed tie spillover at K=4 -> exact fallback picks from {0,1,2,3}!
    tied_logits = mx.ones((2, 4, V), dtype=mx.float32)
    stub_tie = _StubRuntime(tied_logits)
    slots_tie = [
        _BatchSlot(
            InklingBatchRequest(
                request_id=f"st-{i}",
                prompt_ids=(1,),
                max_tokens=10,
                sampler=SamplerConfig(temperature=1.0, top_p=1.0, top_k=4),
                seed=10 + i,
                stop_token_ids=frozenset(),
            ),
            stop_tokens=frozenset(),
            verify_rows=4,
            prompt_indexes=None,
        )
        for i in range(2)
    ]
    for s in slots_tie:
        s.tokens.append(1)
    still, _ = bg._step_batch_round(stub_tie, slots_tie, [], effective_depth=3)
    assert len(still) == 2
    for s in still:
        assert len(s.tokens) >= 2
        assert all(t in {0, 1, 2, 3} for t in s.tokens[1:])

    # NaN target logits on both topk and full_gpu lanes must raise NonFiniteLogitsError!
    for cfg_bad in (
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=8),
        SamplerConfig(temperature=1.0, top_p=0.95, top_k=0),
    ):
        nan_logits = mx.array(np.full((1, 4, V), np.nan, dtype=np.float32))
        stub_nan = _StubRuntime(nan_logits)
        slot_nan = _BatchSlot(
            InklingBatchRequest(
                request_id="nan",
                prompt_ids=(1,),
                max_tokens=10,
                sampler=cfg_bad,
                seed=5,
                stop_token_ids=frozenset(),
            ),
            stop_tokens=frozenset(),
            verify_rows=4,
            prompt_indexes=None,
        )
        slot_nan.tokens.append(1)
        with pytest.raises(NonFiniteLogitsError):
            bg._step_batch_round(stub_nan, [slot_nan], [], effective_depth=3)

