"""Live M5 Max Metal GPU Statistical & Parity Proof Suite for Wave 2-5.

Covers:
1. Counter-based Philox-4x32-10 Metal GPU PRNG bit-parity & uniformity.
2. Batch-size (B=1, 3, 8) and speculative round-width (W=1, 4, 8) invariance.
3. Full GPU sampler controls (greedy, temperature, top-k, top-p, min-p,
   repetition/presence/frequency penalties, logit_bias, per-row C2 grammar
   bitmask, and hard NonFiniteLogitsError fault checks).
4. Two-fork equal-length tree commit proof (exact C4 DecisionCommitABI
   ``path_row_indices`` vs broken scalar count) and unbiased pre-draw proposal
   selection enforcement.
5. Class B exact distribution chi-square proofs (20,000-30,000+ live Metal GPU
   draws) over skewed, multi-modal, multi-child without-replacement trees, and
   grammar-masked targets — plus negative controls catching truncated residual
   support and post-hoc biased proposal selection.
6. Founder-approved opt-in S-Mode Extreme relaxed speculative acceptance
   (strictly forbidden in LOSSLESS & SMODE_STANDARD; higher tok/rd + exact
   positive analytic-vs-empirical KL receipt + KL ceiling + grammar safety in
   SMODE_EXTREME).
7. Clean-room MTPLX Block Drafter GPU smoke, native save/load, tree proposal
   building, C2/C4 verification parity, and Law 4 clean-room scan.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
import re

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx.block_draft import (
    SUPPORTED_BACKBONES,
    BlockDrafter,
    BlockProposal,
    ProposalHead,
    build_block_draft_tree,
    load_block_drafter,
    save_block_drafter,
    spec_from_config,
    verify_block_proposal,
)
from mtplx.engine.contracts import (
    LAW_FLAG_FULL_TARGET_RESIDUAL,
    LAW_FLAG_POINT_MASS_COPY,
    LAW_FLAG_SELECTED_BEFORE_DRAW,
    MAX_PATH_ROWS,
    ComputeMode,
    DecisionCommit,
    DecisionCommitABI,
    ProposalSource,
    RngCounter,
    RoundSlotInput,
    StopReason,
)
from mtplx.engine.v3_verifier import (
    ProposalLawViolationError,
    RelaxedAcceptancePolicy,
    SpeculativeTree,
    V3SpeculativeVerifier,
    commit_state_by_path,
    select_proposal_strategy,
)
import mtplx.fast_sampling as fs
from mtplx.sampling import (
    NonFiniteLogitsError,
    SamplerConfig,
    SparseDistribution,
    apply_penalties,
    distribution_from_logits,
    min_p_filter,
)
from tests.metal_source import module_source


# ---------------------------------------------------------------------------
# Pure-math exact Pearson chi-square p-value helper (no scipy dependency)
# ---------------------------------------------------------------------------


def chi_square_sf(chi2: float, df: int) -> float:
    """Exact upper-tail survival function P(Chi^2_df >= chi2) = Q(df/2, chi2/2)."""
    if df <= 0:
        raise ValueError(f"df must be positive, got {df}")
    if chi2 <= 0.0:
        return 1.0
    a = 0.5 * float(df)
    x = 0.5 * float(chi2)
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Series for lower regularized gamma P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-14:
                break
        p_lower = total * math.exp(log_pref)
        return max(0.0, min(1.0, 1.0 - p_lower))
    # Lentz continued fraction for upper regularized gamma Q(a, x)
    b = x + 1.0 - a
    c = 1e30
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def pearson_chi_square(
    counts: np.ndarray, expected_probs: np.ndarray
) -> tuple[float, int, float]:
    """Compute Pearson (chi2, df, p_value) over categories with positive expected mass."""
    obs = np.asarray(counts, dtype=np.float64)
    probs = np.asarray(expected_probs, dtype=np.float64)
    n_total = float(obs.sum())
    assert n_total > 0.0
    probs = probs / probs.sum()
    active = probs > 0.0
    # Zero-probability categories must have strictly zero observed counts!
    assert int(obs[~active].sum()) == 0, f"out-of-support draws observed: {obs[~active]}"
    exp = n_total * probs[active]
    chi2 = float(np.sum(((obs[active] - exp) ** 2) / exp))
    df = int(np.count_nonzero(active)) - 1
    return chi2, df, chi_square_sf(chi2, df)


# ---------------------------------------------------------------------------
# 1. Real Metal GPU Device & Counter-Based Philox-4x32-10 Parity
# ---------------------------------------------------------------------------


def test_metal_gpu_device_and_chi_square_math():
    assert mx.default_device().type == mx.DeviceType.gpu, (
        f"Expected live Metal GPU device, got {mx.default_device()}"
    )
    # Sanity-check exact chi-square SF against known reference quantiles.
    assert abs(chi_square_sf(3.84145882, 1) - 0.05) < 1e-6
    assert abs(chi_square_sf(2.0 * math.log(20.0), 2) - 0.05) < 1e-12
    assert abs(chi_square_sf(18.30703805, 10) - 0.05) < 1e-6


def test_philox_gpu_matches_numpy_scalar_and_uniformity():
    seeds = np.array([0, 1, 42, (1 << 32) - 1, (1 << 63) + 1234567, 0xCAFEBABE12345678], dtype=np.uint64)
    positions = np.array([0, 1, 77, (1 << 32) + 9, (1 << 48) + 3, 999999999], dtype=np.uint64)
    draws = np.array([0, 1, 2, 5, 17, 1024], dtype=np.uint32)
    substreams = np.array([0, 0, 1, 2, 0x424C4B44, 0xFFFFFFFF], dtype=np.uint32)

    gpu_u32 = fs.philox_u32x4_gpu(seeds, positions, draws, substreams=substreams)
    gpu_u = fs.philox_uniform_f32_gpu(seeds, positions, draws, substreams=substreams)
    mx.eval(gpu_u32, gpu_u)

    ref_u32 = fs.philox_u32x4_np(seeds, positions, draws, substreams=substreams)
    assert np.array_equal(np.asarray(gpu_u32), ref_u32)

    gpu_u_np = np.asarray(gpu_u, dtype=np.float32)
    assert np.all((gpu_u_np >= 0.0) & (gpu_u_np < 1.0))
    for i in range(len(seeds)):
        sc = fs.philox_uniform_f32_scalar(
            int(seeds[i]), int(positions[i]), int(draws[i]), int(substreams[i])
        )
        assert np.float32(sc) == gpu_u_np[i]

    # Uniformity chi-square over 32,768 live Metal GPU Philox draws into 16 bins.
    n_draws = 32_768
    u_big = fs.philox_uniform_f32_gpu(
        mx.full((n_draws,), 20261203, dtype=mx.uint64),
        mx.arange(n_draws, dtype=mx.uint64),
        mx.zeros((n_draws,), dtype=mx.uint32),
    )
    mx.eval(u_big)
    u_np = np.asarray(u_big, dtype=np.float32)
    assert np.all((u_np >= 0.0) & (u_np < 1.0))
    bins = np.floor(u_np * 16.0).astype(np.int64)
    counts = np.bincount(bins, minlength=16)
    chi2, df, p_val = pearson_chi_square(counts, np.full(16, 1.0 / 16.0))
    print(f"[Philox GPU uniformity] N={n_draws} chi2={chi2:.3f} df={df} p={p_val:.4f}")
    assert p_val > 0.01


# ---------------------------------------------------------------------------
# 2. Batch-Size (B=1, 3, 8) & Speculative Round-Width (W=1, 4, 8) Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    [
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        SamplerConfig(temperature=1.0, top_p=1.0, top_k=0),
        SamplerConfig(temperature=0.8, top_p=0.92, top_k=20, min_p=0.03),
        SamplerConfig(
            temperature=0.9,
            top_p=0.95,
            top_k=32,
            min_p=0.02,
            repetition_penalty=1.18,
            presence_penalty=0.35,
            frequency_penalty=0.25,
            logit_bias=((5, 1.25), (17, -2.0)),
        ),
    ],
)
def test_gpu_sampler_batch_and_round_shape_invariance(config: SamplerConfig):
    """Exact bit-identical GPU draws & probs across B in {1, 3, 8} and W in {1, 4, 8}."""
    rng = np.random.default_rng(2026)
    vocab = 193  # intentionally non-multiple of 32 and 256
    target_row = rng.normal(size=(vocab,)).astype(np.float32) * 2.0
    # Inject exact ties on two top logits to stress deterministic tie-break.
    target_row[11] = 4.25
    target_row[73] = 4.25
    target_mask = np.zeros((vocab,), dtype=bool)
    target_mask[np.arange(0, vocab, 3)] = True
    target_mask[[5, 11, 17, 73]] = True
    target_seed = 7777777
    target_pos = 142
    target_draw = 3
    target_seen = [5, 11, 17, 73, 100]
    target_counts = {5: 2, 11: 1, 73: 3}

    # Reference solo B=1, W=1 draw
    bm_solo = fs.pack_grammar_bitmask(target_mask[None, :])
    probs_ref, sup_ref = fs.shape_target_probs_gpu(
        mx.array(target_row[None, :]),
        config,
        grammar_bitmask=bm_solo,
        seen_token_ids=[target_seen],
        completion_token_counts=[target_counts],
    )
    tok_ref = fs.sample_from_logits_counter_gpu(
        mx.array(target_row[None, :]),
        config,
        seeds=mx.array([target_seed], dtype=mx.uint64),
        positions=mx.array([target_pos], dtype=mx.uint64),
        draws=mx.array([target_draw], dtype=mx.uint32),
        grammar_bitmask=bm_solo,
        seen_token_ids=[target_seen],
        completion_token_counts=[target_counts],
    )
    mx.eval(probs_ref, sup_ref, tok_ref)
    probs_ref_np = np.asarray(probs_ref)[0]
    sup_ref_val = int(np.asarray(sup_ref)[0])
    tok_ref_val = int(np.asarray(tok_ref)[0])

    # Place exact same slot at varying positions inside (B, W) GPU batches.
    for b_size in (1, 3, 8):
        for w_size in (1, 4, 8):
            logits_bw = rng.normal(size=(b_size, w_size, vocab)).astype(np.float32) * 2.0
            masks_bw = np.ones((b_size, w_size, vocab), dtype=bool)
            seeds_bw = rng.integers(1, 1_000_000, size=(b_size, w_size), dtype=np.uint64)
            pos_bw = rng.integers(1, 10_000, size=(b_size, w_size), dtype=np.uint64)
            draws_bw = rng.integers(0, 16, size=(b_size, w_size), dtype=np.uint32)
            seen_bw = [[1, 2]] * (b_size * w_size)
            counts_bw: list[dict[int, int]] = [{1: 1}] * (b_size * w_size)

            slot_b = b_size // 2
            slot_w = w_size // 2
            flat_idx = slot_b * w_size + slot_w
            logits_bw[slot_b, slot_w] = target_row
            masks_bw[slot_b, slot_w] = target_mask
            seeds_bw[slot_b, slot_w] = target_seed
            pos_bw[slot_b, slot_w] = target_pos
            draws_bw[slot_b, slot_w] = target_draw
            seen_bw[flat_idx] = target_seen
            counts_bw[flat_idx] = target_counts

            bm_bw = fs.pack_grammar_bitmask(masks_bw)
            probs_bw, sup_bw = fs.shape_target_probs_gpu(
                mx.array(logits_bw),
                config,
                grammar_bitmask=bm_bw,
                seen_token_ids=seen_bw,
                completion_token_counts=counts_bw,
            )
            toks_bw = fs.sample_from_logits_counter_gpu(
                mx.array(logits_bw),
                config,
                seeds=mx.array(seeds_bw, dtype=mx.uint64),
                positions=mx.array(pos_bw, dtype=mx.uint64),
                draws=mx.array(draws_bw, dtype=mx.uint32),
                grammar_bitmask=bm_bw,
                seen_token_ids=seen_bw,
                completion_token_counts=counts_bw,
            )
            mx.eval(probs_bw, sup_bw, toks_bw)
            got_probs = np.asarray(probs_bw)[slot_b, slot_w]
            got_sup = int(np.asarray(sup_bw)[slot_b, slot_w])
            got_tok = int(np.asarray(toks_bw)[slot_b, slot_w])
            assert np.array_equal(got_probs, probs_ref_np), f"prob drift at B={b_size}, W={w_size}"
            assert got_sup == sup_ref_val, f"support drift at B={b_size}, W={w_size}"
            assert got_tok == tok_ref_val, f"token drift at B={b_size}, W={w_size}"


def test_verifier_batch_and_width_invariance_gpu():
    """Same (seed, pos) yields bit-identical DecisionCommitABI across B=1,3,8 and W=1,4,8."""
    rng = np.random.default_rng(31415)
    vocab = 64
    cfg = SamplerConfig(temperature=0.85, top_p=0.95, top_k=16, min_p=0.01)
    verifier = V3SpeculativeVerifier(compute_mode=ComputeMode.LOSSLESS)

    # Build a 4-row target slot (depth 3 chain) with deterministic draft distributions.
    slot_logits_8 = rng.normal(size=(8, vocab)).astype(np.float32) * 1.5
    # Force high rejection at row 1 (draft proposes token 0 with prob 0.99, target strongly dislikes 0)
    slot_logits_8[1, 0] = -12.0
    slot_logits_8[1, 7] = 6.0

    draft_toks_full = [3, 0, 5, 8, 9, 10, 11]
    q_list_full = [
        SparseDistribution(np.array([3, 4]), np.array([0.8, 0.2]), vocab),
        SparseDistribution(np.array([0, 1]), np.array([0.99, 0.01]), vocab),
        SparseDistribution(np.array([5, 6]), np.array([0.7, 0.3]), vocab),
        SparseDistribution(np.array([8, 9]), np.array([0.6, 0.4]), vocab),
        SparseDistribution(np.array([9, 10]), np.array([0.6, 0.4]), vocab),
        SparseDistribution(np.array([10, 11]), np.array([0.6, 0.4]), vocab),
        SparseDistribution(np.array([11, 12]), np.array([0.6, 0.4]), vocab),
    ]
    slot_base = RoundSlotInput(
        slot_id=4,
        generation=9,
        committed_base_offset=100,
        rng=RngCounter(seed=987654321, position=55, draw=0),
        sampled=True,
    )

    # 1. Pure AR W=1 invariance across B=1, 3, 8
    tree_w1 = SpeculativeTree.from_chain(2, [], proposal_source=ProposalSource.NONE)
    solo_w1 = verifier.verify_batch([tree_w1], [mx.array(slot_logits_8[:1])], [slot_base], cfg)[0]
    for b_size in (3, 8):
        trees_b = []
        logits_b = []
        slots_b = []
        target_slot_pos = b_size - 1
        for i in range(b_size):
            if i == target_slot_pos:
                trees_b.append(tree_w1)
                logits_b.append(mx.array(slot_logits_8[:1]))
                slots_b.append(slot_base)
            else:
                trees_b.append(SpeculativeTree.from_chain(1, [], proposal_source=ProposalSource.NONE))
                logits_b.append(mx.array(rng.normal(size=(1, vocab)).astype(np.float32)))
                slots_b.append(
                    RoundSlotInput(slot_id=i, generation=1, rng=RngCounter(seed=i + 1, position=i, draw=0))
                )
        res_b = verifier.verify_batch(trees_b, logits_b, slots_b, cfg)[target_slot_pos]
        assert bytes(res_b.commit_abi) == bytes(solo_w1.commit_abi)
        assert res_b.emitted_tokens == solo_w1.emitted_tokens

    # 2. Speculative W=4 vs W=8 invariance across B=1, 3, 8 (rejection happens by row 1)
    tree_w4 = SpeculativeTree.from_chain(
        2, draft_toks_full[:3], proposal_source=ProposalSource.MTP_CHAIN, draft_distributions=q_list_full[:3]
    )
    tree_w8 = SpeculativeTree.from_chain(
        2, draft_toks_full[:7], proposal_source=ProposalSource.MTP_CHAIN, draft_distributions=q_list_full[:7]
    )
    ref_w4 = verifier.verify_batch([tree_w4], [mx.array(slot_logits_8[:4])], [slot_base], cfg)[0]
    ref_w8 = verifier.verify_batch([tree_w8], [mx.array(slot_logits_8[:8])], [slot_base], cfg)[0]
    assert ref_w4.emitted_tokens == ref_w8.emitted_tokens
    assert ref_w4.commit.path_row_indices == ref_w8.commit.path_row_indices
    assert ref_w4.commit.bonus_token_id == ref_w8.commit.bonus_token_id
    assert ref_w4.commit.rng_draw_advance == ref_w8.commit.rng_draw_advance
    assert ref_w4.commit.rng_position_after == ref_w8.commit.rng_position_after

    for b_size in (3, 8):
        for tree_t, w_len in ((tree_w4, 4), (tree_w8, 8)):
            trees_b = []
            logits_b = []
            slots_b = []
            target_idx = b_size // 2
            for i in range(b_size):
                if i == target_idx:
                    trees_b.append(tree_t)
                    logits_b.append(mx.array(slot_logits_8[:w_len]))
                    slots_b.append(slot_base)
                else:
                    trees_b.append(tree_w4)
                    logits_b.append(mx.array(rng.normal(size=(4, vocab)).astype(np.float32)))
                    slots_b.append(
                        RoundSlotInput(slot_id=i + 10, generation=2, rng=RngCounter(seed=i + 100, position=i * 5, draw=0))
                    )
            got = verifier.verify_batch(trees_b, logits_b, slots_b, cfg)[target_idx]
            expected = ref_w4 if w_len == 4 else ref_w8
            assert bytes(got.commit_abi) == bytes(expected.commit_abi)
            assert got.emitted_tokens == expected.emitted_tokens


# ---------------------------------------------------------------------------
# 3. Full GPU Sampler Controls Parity & Hard Non-Finite Fault Checks
# ---------------------------------------------------------------------------


def test_gpu_sampler_all_controls_parity_and_faults():
    rng = np.random.default_rng(77)
    vocab = 97
    raw_logits = rng.normal(size=(3, vocab)).astype(np.float32) * 2.2
    top_val = float(raw_logits[0].max()) + 5.0
    raw_logits[0, 12] = top_val
    raw_logits[0, 44] = top_val  # exact tie -> id 12 must win unmasked in greedy

    unmasked_greedy = fs.sample_from_logits_counter_gpu(
        mx.array(raw_logits),
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        seeds=0,
        positions=0,
    )
    mx.eval(unmasked_greedy)
    assert int(np.asarray(unmasked_greedy)[0]) == 12

    # Greedy tie-break + grammar mask
    bm_mask = np.ones((3, vocab), dtype=bool)
    bm_mask[0, 12] = False  # disallow 12 -> 44 must win now!
    bm = fs.pack_grammar_bitmask(bm_mask)
    greedy_ids = fs.sample_from_logits_counter_gpu(
        mx.array(raw_logits),
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        seeds=0,
        positions=0,
        grammar_bitmask=bm,
    )
    mx.eval(greedy_ids)
    assert int(np.asarray(greedy_ids)[0]) == 44

    # Repetition penalty applied ONCE per unique seen token + presence/frequency + logit_bias + min_p
    cfg = SamplerConfig(
        temperature=0.75,
        top_p=0.9,
        top_k=15,
        min_p=0.05,
        repetition_penalty=1.3,
        presence_penalty=0.4,
        frequency_penalty=0.2,
        logit_bias=((3, 1.5), (9, -1.0)),
    )
    seen = [3, 3, 3, 9, 15]  # token 3 repeated 3x must still be divided by 1.3 ONLY ONCE
    counts = {3: 2, 15: 1}
    probs_gpu, _ = fs.shape_target_probs_gpu(
        mx.array(raw_logits[:1]),
        cfg,
        seen_token_ids=[seen],
        completion_token_counts=[counts],
    )
    mx.eval(probs_gpu)
    # Build exact host reference
    ref_row = raw_logits[0].astype(np.float64).copy()
    ref_row[3] += 1.5
    ref_row[9] -= 1.0
    for tok in set(seen):
        ref_row[tok] = ref_row[tok] / 1.3 if ref_row[tok] > 0 else ref_row[tok] * 1.3
    ref_row = apply_penalties(ref_row, counts, cfg.presence_penalty, cfg.frequency_penalty)
    ref_probs = min_p_filter(distribution_from_logits(ref_row, cfg), cfg.min_p)
    np.testing.assert_allclose(np.asarray(probs_gpu)[0], ref_probs, atol=1e-5, rtol=1e-4)

    # Non-finite rows (NaN, +inf, all -inf via empty grammar mask) MUST raise NonFiniteLogitsError
    nan_row = mx.array([[float("nan"), 1.0, 2.0, 0.5]], dtype=mx.float32)
    with pytest.raises(NonFiniteLogitsError):
        fs.shape_target_probs_gpu(nan_row, SamplerConfig(temperature=1.0, top_p=1.0, top_k=0))
    with pytest.raises(NonFiniteLogitsError):
        fs.argmax_deterministic_gpu(nan_row)

    pos_inf_row = mx.array([[float("inf"), 1.0, 2.0, 0.5]], dtype=mx.float32)
    with pytest.raises(NonFiniteLogitsError):
        fs.shape_target_probs_gpu(pos_inf_row, SamplerConfig(temperature=1.0, top_p=1.0, top_k=0))

    empty_bm = fs.pack_grammar_bitmask(np.zeros((1, 4), dtype=bool))
    with pytest.raises(NonFiniteLogitsError):
        fs.shape_target_probs_gpu(
            mx.array([[1.0, 2.0, 3.0, 4.0]], dtype=mx.float32),
            SamplerConfig(temperature=1.0, top_p=1.0, top_k=0),
            grammar_bitmask=empty_bm,
        )


# ---------------------------------------------------------------------------
# 4. Tree Commit Proof & Unbiased Proposal Selection Rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_two_fork_equal_length_tree_commits_exact_path_row_indices(temperature: float):
    """2-fork tree with equal-length siblings proves path_row_indices beats scalar count."""
    vocab = 32
    # Tree layout (width=5):
    #   row 0: anchor=1 (parent=-1, depth=0)
    #   Branch A (length 2): row 1: tok=10 (parent=0, depth=1) -> row 2: tok=11 (parent=1, depth=2)
    #   Branch B (length 2): row 3: tok=20 (parent=0, depth=1) -> row 4: tok=21 (parent=3, depth=2)
    tree = SpeculativeTree.from_edges(
        tokens=[1, 10, 11, 20, 21],
        parents=[-1, 0, 1, 0, 3],
        proposal_source=ProposalSource.MTP_TREE,
        parent_draft_ids={
            0: np.array([10, 20], dtype=np.int64),
            1: np.array([11, 12], dtype=np.int64),
            3: np.array([21, 22], dtype=np.int64),
        },
        parent_draft_probs={
            0: np.array([0.5, 0.5], dtype=np.float64),
            1: np.array([0.8, 0.2], dtype=np.float64),
            3: np.array([0.8, 0.2], dtype=np.float64),
        },
        selected_before_draw=True,
        temperature=temperature,
    )
    # Target puts overwhelming probability on Branch B: row 0 -> 20, row 3 -> 21, row 4 -> 22
    logits = np.full((5, vocab), -30.0, dtype=np.float32)
    logits[0, 20] = 20.0
    logits[1, 11] = 20.0  # Branch A decoy (never reached!)
    logits[2, 12] = 20.0
    logits[3, 21] = 20.0
    logits[4, 22] = 20.0

    slot = RoundSlotInput(
        slot_id=7,
        generation=42,
        committed_base_offset=50,
        rng=RngCounter(seed=101, position=12, draw=0),
        sampled=(temperature > 0.0),
    )
    verifier = V3SpeculativeVerifier(compute_mode=ComputeMode.LOSSLESS)
    res = verifier.verify_tree(
        tree,
        mx.array(logits),
        slot,
        SamplerConfig(temperature=temperature, top_p=1.0, top_k=0),
        commit_epoch=19,
    )

    # Exact Branch B rows committed: (0, 3, 4), NOT scalar-count (0, 1, 2)!
    assert res.commit.path_row_indices == (0, 3, 4)
    assert res.accepted_tokens == (20, 21)
    assert res.emitted_tokens == (20, 21, 22)
    assert res.commit.consumed_input_count == 3
    assert res.commit.emitted_output_count == 3
    assert res.commit.accepted_draft_count == 2
    assert res.commit.bonus_token_id == 22
    assert res.commit.pending_input_token_id == 22
    assert res.commit.committed_offset_after == 53
    assert res.commit.rng_position_after == 15
    assert res.commit.stop_reason == StopReason.NONE
    assert res.commit.epochs.all_synced and res.commit.epochs.kv == 19
    assert res.relaxed_receipt.measured_kl_nats == 0.0

    # Verify binary C4 DecisionCommitABI (192 bytes) round-trip
    abi = res.commit_abi
    assert ctypes.sizeof(abi) == 192
    assert int(abi.path_len) == 3
    assert [int(abi.path_row_indices[i]) for i in range(3)] == [0, 3, 4]
    assert int(abi.path_row_indices[3]) == -1
    assert int(abi.proposal_source) == int(ProposalSource.MTP_TREE)
    assert bool(int(abi.law_flags) & LAW_FLAG_SELECTED_BEFORE_DRAW)
    assert bool(int(abi.law_flags) & LAW_FLAG_FULL_TARGET_RESIDUAL)
    assert DecisionCommit.from_abi(abi) == res.commit

    # Prove state gather by path_row_indices picks Branch B states, whereas scalar [:3] corrupts state!
    fake_kv_rows = mx.arange(5 * 4, dtype=mx.float32).reshape(5, 4)
    committed_kv = commit_state_by_path(fake_kv_rows, abi)
    naive_scalar_kv = fake_kv_rows[: res.commit.consumed_input_count]
    mx.eval(committed_kv, naive_scalar_kv)
    expected_branch_b = np.array([[0, 1, 2, 3], [12, 13, 14, 15], [16, 17, 18, 19]], dtype=np.float32)
    assert np.array_equal(np.asarray(committed_kv), expected_branch_b)
    assert not np.array_equal(np.asarray(naive_scalar_kv), expected_branch_b)


def test_unbiased_proposal_selection_and_stop_boundaries():
    # Pre-draw selection sets selected_before_draw=True for every strategy.
    assert select_proposal_strategy(has_lookup_hit=True).source == ProposalSource.LOOKUP_COPY
    assert select_proposal_strategy(has_lookup_hit=True).point_mass_copy is True
    assert select_proposal_strategy(has_block_drafter=True).source == ProposalSource.BLOCK_DRAFT
    assert select_proposal_strategy(has_mtp=True, tree_enabled=False).source == ProposalSource.MTP_CHAIN
    assert select_proposal_strategy(has_mtp=True, tree_enabled=True).source == ProposalSource.MTP_TREE

    # Post-hoc selected_before_draw=False MUST be rejected in LOSSLESS & SMODE_STANDARD.
    biased_tree = SpeculativeTree.from_chain(
        0, [1], proposal_source=ProposalSource.MTP_CHAIN, is_copy=True, selected_before_draw=False
    )
    logits = mx.zeros((2, 8), dtype=mx.float32)
    slot = RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=1, position=0, draw=0))
    for mode in (ComputeMode.LOSSLESS, ComputeMode.SMODE_STANDARD):
        with pytest.raises(ProposalLawViolationError, match="selected before drawing"):
            V3SpeculativeVerifier(compute_mode=mode).verify_tree(
                biased_tree, logits, slot, SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)
            )

    # Stop token on accepted draft halts cleanly without emitting bonus token.
    eos_id = 7
    tree_eos = SpeculativeTree.from_chain(1, [eos_id, 5], proposal_source=ProposalSource.LOOKUP_COPY, is_copy=True)
    l_eos = np.full((3, 16), -20.0, dtype=np.float32)
    l_eos[0, eos_id] = 10.0
    l_eos[1, 5] = 10.0
    l_eos[2, 6] = 10.0
    res_eos = V3SpeculativeVerifier().verify_tree(
        tree_eos,
        mx.array(l_eos),
        slot,
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        stop_token_ids=frozenset({eos_id}),
    )
    assert res_eos.emitted_tokens == (eos_id,)
    assert res_eos.commit.stop_reason == StopReason.EOS
    assert res_eos.commit.bonus_token_id is None
    assert res_eos.commit.pending_input_token_id is None
    assert bool(int(res_eos.commit_abi.law_flags) & LAW_FLAG_POINT_MASS_COPY)

    # omit_bonus leaves last accepted draft as pending_input_token_id and keeps path_rows[:-1].
    res_omit = V3SpeculativeVerifier().verify_tree(
        tree_eos,
        mx.array(l_eos),
        slot,
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        omit_bonus=True,
    )
    assert res_omit.accepted_tokens == (eos_id, 5)
    assert res_omit.emitted_tokens == (eos_id, 5)
    assert res_omit.commit.path_row_indices == (0, 1)
    assert res_omit.commit.consumed_input_count == 2
    assert res_omit.commit.bonus_token_id is None
    assert res_omit.commit.pending_input_token_id == 5

    # Cancelled round commits nothing and flags undo_required.
    res_cancel = V3SpeculativeVerifier().verify_tree(
        tree_eos,
        mx.array(l_eos),
        slot,
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0),
        cancelled=True,
    )
    assert res_cancel.commit.stop_reason == StopReason.CANCELLED
    assert res_cancel.commit.path_row_indices == ()
    assert res_cancel.commit.undo_required is True

    # Per-branch repetition penalty isolation: Branch A token 4 must NOT penalize Branch B!
    tree_rep = SpeculativeTree.from_edges(
        tokens=[0, 4, 5, 6, 4],
        parents=[-1, 0, 1, 0, 3],
        proposal_source=ProposalSource.MTP_TREE,
        node_is_copy=[False, True, True, True, True],
    )
    # At row 3 (parent of row 4), token 4 has logit 2.0 and token 7 has logit 1.5.
    # If Branch A's token 4 leaked into Branch B, 2.0 / 2.0 = 1.0 < 1.5 -> would pick 7 instead of 4!
    l_rep = np.full((5, 10), -10.0, dtype=np.float32)
    l_rep[0, 6] = 5.0  # pick Branch B (row 3)
    l_rep[3, 4] = 2.0
    l_rep[3, 7] = 1.5
    l_rep[4, 8] = 5.0
    res_rep = V3SpeculativeVerifier().verify_tree(
        tree_rep,
        mx.array(l_rep),
        slot,
        SamplerConfig(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=2.0),
        seen_token_ids=[0],
    )
    assert res_rep.commit.path_row_indices == (0, 3, 4)
    assert res_rep.emitted_tokens == (6, 4, 8)


# ---------------------------------------------------------------------------
# 5. Exact Distribution Chi-Square Proofs (20,000-30,000+ Live GPU Draws!)
# ---------------------------------------------------------------------------


def test_chi_square_full_support_residual_skewed_and_multimodal_gpu():
    """30,000 live Metal GPU draws confirm exact p_target marginal + catch proposal-bias bugs."""
    n_trials = 30_000
    positions = mx.arange(n_trials, dtype=mx.uint64)

    # Case A: Skewed long-tail target (V=12); draft only covers {0, 1, 2} (0 mass on 3..11).
    p_skew = np.array(
        [0.30, 0.18, 0.12, 0.08, 0.07, 0.06, 0.05, 0.04, 0.035, 0.03, 0.02, 0.015],
        dtype=np.float64,
    )
    p_skew /= p_skew.sum()
    q_skew_ids = np.array([0, 1, 2], dtype=np.int32)
    q_skew_probs = np.array([0.55, 0.30, 0.15], dtype=np.float32)

    pt_a = mx.broadcast_to(mx.array(p_skew.astype(np.float32))[None, :], (n_trials, 12))
    pd_a = mx.broadcast_to(
        fs.dense_draft_probs_gpu(12, mx.array(q_skew_ids[None, :]), mx.array(q_skew_probs[None, :])),
        (n_trials, 12),
    )
    draft_a = fs.sample_categorical_counter_gpu(pd_a, 1111, positions, 0, substreams=1)
    _, emitted_a, _ = fs.rejection_sample_step_gpu(pt_a, pd_a, draft_a, 1111, positions, 0, substreams=0)
    mx.eval(emitted_a)
    counts_a = np.bincount(np.asarray(emitted_a, dtype=np.int64), minlength=12)
    chi2_a, df_a, pval_a = pearson_chi_square(counts_a, p_skew)
    max_err_a = float(np.max(np.abs(counts_a / n_trials - p_skew)))
    print(f"[Chi2 Skewed V=12] N={n_trials} chi2={chi2_a:.3f} df={df_a} p={pval_a:.4f} max_err={max_err_a:.5f}")
    assert pval_a > 0.01
    assert max_err_a < 0.01

    # Case B: Multi-modal target (V=16) with 3 modes; draft peaks ONLY on Mode A {0..3}.
    p_mm = np.array(
        [0.14, 0.12, 0.04, 0.02, 0.01, 0.01, 0.02, 0.15, 0.13, 0.02, 0.01, 0.01, 0.02, 0.12, 0.10, 0.08],
        dtype=np.float64,
    )
    p_mm /= p_mm.sum()
    q_mm_ids = np.array([0, 1, 2, 3], dtype=np.int32)
    q_mm_probs = np.array([0.45, 0.35, 0.12, 0.08], dtype=np.float32)

    pt_b = mx.broadcast_to(mx.array(p_mm.astype(np.float32))[None, :], (n_trials, 16))
    pd_b = mx.broadcast_to(
        fs.dense_draft_probs_gpu(16, mx.array(q_mm_ids[None, :]), mx.array(q_mm_probs[None, :])),
        (n_trials, 16),
    )
    draft_b = fs.sample_categorical_counter_gpu(pd_b, 2222, positions, 0, substreams=1)
    _, emitted_b, _ = fs.rejection_sample_step_gpu(pt_b, pd_b, draft_b, 2222, positions, 0, substreams=0)
    mx.eval(emitted_b)
    counts_b = np.bincount(np.asarray(emitted_b, dtype=np.int64), minlength=16)
    chi2_b, df_b, pval_b = pearson_chi_square(counts_b, p_mm)
    max_err_b = float(np.max(np.abs(counts_b / n_trials - p_mm)))
    print(f"[Chi2 Multi-modal V=16] N={n_trials} chi2={chi2_b:.3f} df={df_b} p={pval_b:.4f} max_err={max_err_b:.5f}")
    assert pval_b > 0.01
    assert max_err_b < 0.01

    # Negative Control 1 (residual support): Truncating residual support to draft top-k {0..3} MUST FAIL!
    pt_b_truncated = pt_b * mx.array(
        np.array([1, 1, 1, 1] + [0] * 12, dtype=np.float32)[None, :]
    )
    bad_res = fs.sample_residual_counter_gpu(pt_b_truncated, pd_b, 2222, positions, 1, substreams=0)
    acc_b, _, _ = fs.rejection_sample_step_gpu(pt_b, pd_b, draft_b, 2222, positions, 0, substreams=0)
    bad_emitted = mx.where(acc_b, draft_b, bad_res)
    mx.eval(bad_emitted)
    bad_counts = np.bincount(np.asarray(bad_emitted, dtype=np.int64), minlength=16)
    chi2_bad, _, pval_bad = pearson_chi_square(bad_counts, p_mm)
    print(f"[NegCtrl Truncated Residual] chi2={chi2_bad:.1f} p={pval_bad:.3e}")
    assert pval_bad < 1e-10

    # Negative Control 2 (post-hoc selection counterexample): draw two fair binary proposals,
    # pick max(x1, x2) post-hoc, and verify as if uniform -> emits 1 with prob 3/4 instead of 1/2!
    p_unif = mx.broadcast_to(mx.array([[0.5, 0.5]], dtype=mx.float32), (n_trials, 2))
    d1 = fs.sample_categorical_counter_gpu(p_unif, 3333, positions, 0, substreams=1)
    d2 = fs.sample_categorical_counter_gpu(p_unif, 3333, positions, 1, substreams=1)
    biased_draft = mx.maximum(d1, d2)
    _, biased_out, _ = fs.rejection_sample_step_gpu(p_unif, p_unif, biased_draft, 3333, positions, 0, substreams=0)
    mx.eval(biased_out)
    biased_counts = np.bincount(np.asarray(biased_out, dtype=np.int64), minlength=2)
    p1_emp = float(biased_counts[1]) / n_trials
    chi2_bias, _, pval_bias = pearson_chi_square(biased_counts, np.array([0.5, 0.5]))
    print(f"[NegCtrl Proposal-Bias Best-of-Two] P_emp(1)={p1_emp:.4f} (expected 0.50) chi2={chi2_bias:.1f} p={pval_bias:.3e}")
    assert abs(p1_emp - 0.75) < 0.015
    assert pval_bias < 1e-10


def test_chi_square_multi_child_tree_and_grammar_masked_gpu():
    """24,000 live Metal GPU draws verify multi-child without-replacement + copy + grammar mask."""
    n_trials = 24_000
    vocab = 10
    rng = np.random.default_rng(505)
    raw_logits = np.array([2.2, 1.9, 1.5, 1.2, 0.8, 0.5, 2.8, -0.2, 1.7, 0.1], dtype=np.float32)
    # Disallow tokens 6 (highest raw logit!) and 2 via C2 grammar bitmask.
    allowed = np.ones((1, vocab), dtype=bool)
    allowed[0, [2, 6]] = False
    bm = fs.pack_grammar_bitmask(allowed)
    cfg = SamplerConfig(temperature=0.9, top_p=0.95, top_k=0, min_p=0.05)

    p_target_mx, _ = fs.shape_target_probs_gpu(mx.array(raw_logits[None, :]), cfg, grammar_bitmask=bm)
    mx.eval(p_target_mx)
    p_target = np.asarray(p_target_mx, dtype=np.float64)[0]
    assert p_target[2] == 0.0 and p_target[6] == 0.0

    # Mixed multi-child tree at root 0:
    #   child 1: deterministic LOOKUP_COPY point mass on token 0
    #   child 2 & child 3: two stochastic siblings drawn without replacement from q_base
    #                      over {0, 1, 3, 6, 8} (note: includes forbidden token 6 to prove
    #                      grammar-masked target rejects it cleanly!).
    q_base_dense = np.array([0.25, 0.30, 0.0, 0.15, 0.0, 0.0, 0.20, 0.0, 0.10, 0.0], dtype=np.float64)
    q_base_mx = mx.broadcast_to(mx.array(q_base_dense.astype(np.float32))[None, :], (n_trials, vocab))
    positions = mx.arange(n_trials, dtype=mx.uint64)

    # Draw stochastic child 2 from q_base, then child 3 without replacement from q_base \ {x2} on GPU!
    x2_gpu = fs.sample_categorical_counter_gpu(q_base_mx, 8080, positions, 0, substreams=1)
    mx.eval(x2_gpu)
    x2_np = np.asarray(x2_gpu, dtype=np.int32)
    # Build masked q_base \ {x2} on GPU
    q_after_x2 = q_base_mx.at[mx.arange(n_trials, dtype=mx.int32), x2_gpu].multiply(0.0)
    q_after_x2 = q_after_x2 / mx.sum(q_after_x2, axis=-1, keepdims=True)
    x3_gpu = fs.sample_categorical_counter_gpu(q_after_x2, 8080, positions, 1, substreams=1)

    # Exact 3-child sequential verification on GPU:
    # Step 1: deterministic copy child x1 = 0 (q1 = delta_0)
    pt_batch = mx.broadcast_to(p_target_mx, (n_trials, vocab))
    q1_batch = mx.broadcast_to(
        mx.array(np.eye(vocab, dtype=np.float32)[0:1]), (n_trials, vocab)
    )
    x1_gpu = mx.zeros((n_trials,), dtype=mx.int32)
    acc1, _, _ = fs.rejection_sample_step_gpu(pt_batch, q1_batch, x1_gpu, 8080, positions, 0)
    diff1 = mx.maximum(pt_batch - q1_batch, mx.array(0.0, dtype=mx.float32))
    p_rem1 = diff1 / mx.sum(diff1, axis=-1, keepdims=True)

    # Step 2: stochastic child x2 (q2 = q_base)
    acc2, _, _ = fs.rejection_sample_step_gpu(p_rem1, q_base_mx, x2_gpu, 8080, positions, 1)
    diff2 = mx.maximum(p_rem1 - q_base_mx, mx.array(0.0, dtype=mx.float32))
    z2 = mx.sum(diff2, axis=-1, keepdims=True)
    p_rem2 = mx.where(z2 > 0.0, diff2 / mx.maximum(z2, mx.array(1e-30, dtype=mx.float32)), p_rem1)

    # Step 3: stochastic child x3 (q3 = q_after_x2) + full-support residual draw on reject
    acc3, out3, _ = fs.rejection_sample_step_gpu(p_rem2, q_after_x2, x3_gpu, 8080, positions, 2)
    emitted = mx.where(acc1, x1_gpu, mx.where(acc2, x2_gpu, out3))
    mx.eval(emitted)

    counts = np.bincount(np.asarray(emitted, dtype=np.int64), minlength=vocab)
    assert counts[2] == 0 and counts[6] == 0, "grammar-forbidden token emitted!"
    chi2, df, p_val = pearson_chi_square(counts, p_target)
    max_err = float(np.max(np.abs(counts / n_trials - p_target)))
    print(f"[Chi2 Multi-Child Mixed Tree + Grammar] N={n_trials} chi2={chi2:.3f} df={df} p={p_val:.4f} max_err={max_err:.5f}")
    assert p_val > 0.01
    assert max_err < 0.01

    # Also cross-check V3SpeculativeVerifier.verify_tree directly on 200 trials of the same tree!
    verifier = V3SpeculativeVerifier(compute_mode=ComputeMode.LOSSLESS)
    x3_np = np.asarray(x3_gpu, dtype=np.int32)
    emitted_gpu_np = np.asarray(emitted, dtype=np.int32)
    logits_4 = mx.broadcast_to(mx.array(raw_logits[None, :]), (4, vocab))
    bm_4 = mx.broadcast_to(bm, (4, bm.shape[-1]))
    for idx in range(200):
        tree = SpeculativeTree.from_edges(
            tokens=[0, 0, int(x2_np[idx]), int(x3_np[idx])],
            parents=[-1, 0, 0, 0],
            proposal_source=ProposalSource.MIXED,
            parent_draft_dense={0: q_base_dense},
            node_is_copy=[False, True, False, False],
        )
        slot = RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=8080, position=idx, draw=0))
        res = verifier.verify_tree(tree, logits_4, slot, cfg, grammar_bitmask=bm_4)
        # First emitted token must respect grammar strictly.
        assert res.emitted_tokens[0] not in (2, 6)
        assert res.relaxed_receipt.measured_kl_nats == 0.0


# ---------------------------------------------------------------------------
# 6. Opt-In S-Mode Extreme Relaxed Speculative Acceptance (Founder T4)
# ---------------------------------------------------------------------------


def test_relaxed_acceptance_strictly_disabled_in_lossless_and_standard():
    for mode in (ComputeMode.LOSSLESS, ComputeMode.SMODE_STANDARD):
        for policy in (
            RelaxedAcceptancePolicy.ratio(0.5),
            RelaxedAcceptancePolicy.log_margin(1.0),
            RelaxedAcceptancePolicy.hybrid(0.5, 1.0),
        ):
            with pytest.raises(ProposalLawViolationError, match="strictly forbidden"):
                V3SpeculativeVerifier(compute_mode=mode, relaxed_policy=policy)

        # Disabled policy works cleanly and records 0.0 KL
        v = V3SpeculativeVerifier(compute_mode=mode, relaxed_policy=RelaxedAcceptancePolicy.disabled())
        tree = SpeculativeTree.from_chain(0, [1, 2], proposal_source=ProposalSource.LOOKUP_COPY, is_copy=True)
        logits = mx.array([[0.5, 0.4, 0.1, 0.0], [0.1, 0.2, 0.5, 0.2], [0.2, 0.3, 0.3, 0.2]], dtype=mx.float32)
        slot = RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=42, position=0, draw=0))
        res = v.verify_tree(tree, logits, slot, SamplerConfig(temperature=1.0, top_p=1.0, top_k=0))
        assert res.relaxed_receipt.policy_active is False
        assert res.relaxed_receipt.measured_kl_nats == 0.0
        assert res.relaxed_receipt.relaxed_accepts == 0


def test_smode_extreme_relaxed_acceptance_speedup_exact_kl_and_grammar_safety_gpu():
    """S-Mode Extreme increases tok/rd with exact analytic-vs-empirical KL receipt & grammar safety."""
    vocab = 12
    # Construct a realistic mildly-misaligned draft vs target (typical QSA / quantized draft head):
    # Target & draft agree closely on top modes, draft mildly over-weights 0 & 1, AND draft has a
    # hallucinated mode at token 10 that S-Mode Extreme MUST still reject!
    target_logits_row = np.array([2.0, 1.85, 1.6, 1.1, 0.7, 0.4, 0.2, 0.0, -0.3, -0.5, -1.2, -1.0], dtype=np.float32)
    draft_logits_row = np.array([2.45, 2.20, 1.1, 0.8, 0.4, 0.2, 0.0, -0.2, -0.5, -0.7, 1.65, -1.2], dtype=np.float32)
    cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)

    p_mx, _ = fs.shape_target_probs_gpu(mx.array(target_logits_row[None, :]), cfg)
    q_mx, _ = fs.shape_target_probs_gpu(mx.array(draft_logits_row[None, :]), cfg)
    mx.eval(p_mx, q_mx)
    p_np = np.asarray(p_mx, dtype=np.float64)[0]
    q_np = np.asarray(q_mx, dtype=np.float64)[0]

    v_lossless = V3SpeculativeVerifier(compute_mode=ComputeMode.LOSSLESS)
    v_ext_ratio = V3SpeculativeVerifier(
        compute_mode=ComputeMode.SMODE_EXTREME,
        relaxed_policy=RelaxedAcceptancePolicy.ratio(tau=0.55),
    )
    v_ext_margin = V3SpeculativeVerifier(
        compute_mode=ComputeMode.SMODE_EXTREME,
        relaxed_policy=RelaxedAcceptancePolicy.log_margin(delta=0.5),
    )
    v_ext_clamped = V3SpeculativeVerifier(
        compute_mode=ComputeMode.SMODE_EXTREME,
        relaxed_policy=RelaxedAcceptancePolicy.ratio(tau=0.55, max_round_kl=0.02),
    )

    # Multi-round comparison over 300 rounds of width-5 chains
    n_rounds = 300
    depth = 4
    logits_chain = mx.broadcast_to(mx.array(target_logits_row[None, :]), (depth + 1, vocab))
    q_batch = mx.broadcast_to(q_mx, (n_rounds * depth, vocab))
    draft_mat = fs.sample_categorical_counter_gpu(
        q_batch,
        mx.full((n_rounds * depth,), 9001, dtype=mx.uint64),
        mx.arange(n_rounds * depth, dtype=mx.uint64),
        mx.zeros((n_rounds * depth,), dtype=mx.uint32),
        substreams=1,
    )
    mx.eval(draft_mat)
    draft_ids_np = np.asarray(draft_mat, dtype=np.int32).reshape(n_rounds, depth)

    emitted_lossless = 0
    emitted_ratio = 0
    emitted_margin = 0
    kl_ratio_sum = 0.0
    kl_margin_sum = 0.0
    relaxed_accepts_ratio = 0
    relaxed_accepts_margin = 0
    clamps_seen = 0

    for r in range(n_rounds):
        tree = SpeculativeTree.from_chain(
            0,
            draft_ids_np[r].tolist(),
            proposal_source=ProposalSource.MTP_CHAIN,
            draft_distributions=[q_np] * depth,
        )
        slot = RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=9001, position=r * 8, draw=0))
        r_lo = v_lossless.verify_tree(tree, logits_chain, slot, cfg)
        r_ra = v_ext_ratio.verify_tree(tree, logits_chain, slot, cfg)
        r_ma = v_ext_margin.verify_tree(tree, logits_chain, slot, cfg)
        r_cl = v_ext_clamped.verify_tree(tree, logits_chain, slot, cfg)

        assert r_lo.relaxed_receipt.measured_kl_nats == 0.0
        assert r_cl.relaxed_receipt.measured_kl_nats <= 0.02 + 1e-12
        emitted_lossless += r_lo.commit.emitted_output_count
        emitted_ratio += r_ra.commit.emitted_output_count
        emitted_margin += r_ma.commit.emitted_output_count
        kl_ratio_sum += r_ra.relaxed_receipt.measured_kl_nats
        kl_margin_sum += r_ma.relaxed_receipt.measured_kl_nats
        relaxed_accepts_ratio += r_ra.relaxed_receipt.relaxed_accepts
        relaxed_accepts_margin += r_ma.relaxed_receipt.relaxed_accepts
        clamps_seen += r_cl.relaxed_receipt.kl_budget_clamps

    tok_rd_lossless = emitted_lossless / n_rounds
    tok_rd_ratio = emitted_ratio / n_rounds
    tok_rd_margin = emitted_margin / n_rounds
    mean_kl_ratio = kl_ratio_sum / n_rounds
    mean_kl_margin = kl_margin_sum / n_rounds
    print(
        f"[S-Mode Extreme] tok/rd: lossless={tok_rd_lossless:.3f}, "
        f"ratio(tau=0.55)={tok_rd_ratio:.3f} (mean_round_kl={mean_kl_ratio:.5f} nats, rel_acc={relaxed_accepts_ratio}), "
        f"margin(delta=0.5)={tok_rd_margin:.3f} (mean_round_kl={mean_kl_margin:.5f} nats, rel_acc={relaxed_accepts_margin}), "
        f"kl_clamps={clamps_seen}"
    )
    assert tok_rd_ratio > tok_rd_lossless
    assert tok_rd_margin > tok_rd_lossless
    assert mean_kl_ratio > 0.0 and relaxed_accepts_ratio > 0
    assert mean_kl_margin > 0.0 and relaxed_accepts_margin > 0
    assert clamps_seen > 0

    # Analytic KL vs Empirical Monte Carlo KL proof over 25,000 live GPU draws!
    n_mc = 25_000
    pos_mc = mx.arange(n_mc, dtype=mx.uint64)
    q_mc = mx.broadcast_to(q_mx, (n_mc, vocab))
    p_mc = mx.broadcast_to(p_mx, (n_mc, vocab))
    d_mc = fs.sample_categorical_counter_gpu(q_mc, 4444, pos_mc, 0, substreams=1)
    # Relaxed acceptance rule tau=0.55 on GPU
    ratio_vec = np.minimum(1.0, p_np / q_np)
    alpha_rel_vec = np.where((p_np / q_np) >= 0.55, 1.0, ratio_vec).astype(np.float32)
    alpha_tok = mx.take(mx.array(alpha_rel_vec), d_mc)
    u_mc = fs.philox_uniform_f32_gpu(mx.full((n_mc,), 4444, dtype=mx.uint64), pos_mc, mx.zeros((n_mc,), dtype=mx.uint32))
    res_mc = fs.sample_residual_counter_gpu(p_mc, q_mc, 4444, pos_mc, 1)
    out_mc = mx.where(u_mc < alpha_tok, d_mc, res_mc)
    mx.eval(out_mc)
    emp_probs = np.bincount(np.asarray(out_mc, dtype=np.int64), minlength=vocab) / float(n_mc)
    nz = emp_probs > 0.0
    emp_kl = float(np.sum(emp_probs[nz] * np.log(emp_probs[nz] / p_np[nz])))

    # Get receipt's analytic 1-step KL from V3SpeculativeVerifier
    one_step_tree = SpeculativeTree.from_chain(0, [0], proposal_source=ProposalSource.MTP_CHAIN, draft_distributions=[q_np])
    one_res = v_ext_ratio.verify_tree(
        one_step_tree,
        mx.broadcast_to(mx.array(target_logits_row[None, :]), (2, vocab)),
        RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=4444, position=0, draw=0)),
        cfg,
    )
    analytic_kl = one_res.relaxed_receipt.per_step_kl_nats[0]
    print(f"[S-Mode Extreme Analytic vs Empirical KL] analytic={analytic_kl:.5f} nats, empirical={emp_kl:.5f} nats")
    assert analytic_kl > 0.0
    assert abs(emp_kl - analytic_kl) < 0.005

    # Grammar safety: even aggressive S-Mode Extreme MUST NEVER accept a grammar-forbidden token!
    bm_mask = np.ones((2, vocab), dtype=bool)
    bm_mask[:, 0] = False  # forbid token 0
    bm_gpu = fs.pack_grammar_bitmask(bm_mask)
    v_ext_agg = V3SpeculativeVerifier(
        compute_mode=ComputeMode.SMODE_EXTREME,
        relaxed_policy=RelaxedAcceptancePolicy.hybrid(tau=0.01, delta=10.0),
    )
    tree_forbid = SpeculativeTree.from_chain(1, [0], proposal_source=ProposalSource.LOOKUP_COPY, is_copy=True)
    res_forbid = v_ext_agg.verify_tree(
        tree_forbid,
        mx.broadcast_to(mx.array(target_logits_row[None, :]), (2, vocab)),
        RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=7, position=0, draw=0)),
        cfg,
        grammar_bitmask=bm_gpu,
    )
    assert res_forbid.commit.accepted_draft_count == 0
    assert 0 not in res_forbid.emitted_tokens

    # Greedy S-Mode Extreme log-margin: prefers exact 0-KL sibling when present,
    # relaxed-accepts near-argmax within delta with exact positive KL, rejects far-off draft.
    greedy_cfg = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
    v_ext_greedy = V3SpeculativeVerifier(
        compute_mode=ComputeMode.SMODE_EXTREME,
        relaxed_policy=RelaxedAcceptancePolicy.log_margin(delta=0.4),
    )
    # Two children at root: child 1 (tok=1, gap=0.15 <= 0.4) and child 2 (tok=0, exact argmax, gap=0.0).
    # Must choose exact child 2 (row 2) with 0.0 KL!
    tree_exact_sib = SpeculativeTree.from_edges(
        tokens=[5, 1, 0],
        parents=[-1, 0, 0],
        proposal_source=ProposalSource.MTP_TREE,
        node_is_copy=[False, True, True],
    )
    l_g = np.full((3, vocab), -10.0, dtype=np.float32)
    l_g[0, 0] = 5.0
    l_g[0, 1] = 4.85
    l_g[2, 3] = 5.0
    res_g_exact = v_ext_greedy.verify_tree(
        tree_exact_sib,
        mx.array(l_g),
        RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=1, position=0, draw=0)),
        greedy_cfg,
    )
    assert res_g_exact.commit.path_row_indices == (0, 2)
    assert res_g_exact.relaxed_receipt.measured_kl_nats == 0.0
    assert res_g_exact.relaxed_receipt.exact_accepts == 1

    # Chain with near-argmax draft (gap=0.15 <= 0.4) followed by far-off draft (gap=2.0 > 0.4):
    tree_g_rel = SpeculativeTree.from_chain(5, [1, 7], proposal_source=ProposalSource.MTP_CHAIN, is_copy=True)
    l_g2 = np.full((3, vocab), -10.0, dtype=np.float32)
    l_g2[0, 0] = 5.0
    l_g2[0, 1] = 4.85  # gap 0.15 -> relaxed accept!
    l_g2[1, 2] = 5.0
    l_g2[1, 7] = 3.0   # gap 2.0 > 0.4 -> reject, emit argmax 2!
    res_g_rel = v_ext_greedy.verify_tree(
        tree_g_rel,
        mx.array(l_g2),
        RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=1, position=0, draw=0)),
        greedy_cfg,
    )
    assert res_g_rel.commit.path_row_indices == (0, 1)
    assert res_g_rel.emitted_tokens == (1, 2)
    assert res_g_rel.relaxed_receipt.relaxed_accepts == 1
    assert abs(res_g_rel.relaxed_receipt.measured_kl_nats - 0.15) < 1e-4


def test_qwen_scale_248k_vocab_gpu_batch_invariance():
    """Real Qwen 248,320-token vocabulary Metal GPU smoke & B=1 vs B=4 bit-invariance."""
    vocab = 248_320
    rng = np.random.default_rng(248320)
    row0 = rng.normal(size=(vocab,)).astype(np.float32) * 1.8
    row0[123456] = 11.0
    row0[248319] = 10.8
    row0[0] = 10.6
    # Allow half the vocab + specific high-id tokens via C2 packed bitmask
    allowed = np.ones((vocab,), dtype=bool)
    allowed[0] = False  # disallow token 0
    bm1 = fs.pack_grammar_bitmask(allowed[None, :])
    cfg = SamplerConfig(temperature=1.0, top_p=0.95, top_k=20, min_p=0.01)

    p1, sup1 = fs.shape_target_probs_gpu(mx.array(row0[None, :]), cfg, grammar_bitmask=bm1)
    t1 = fs.sample_categorical_counter_gpu(p1, 4242, 77, 0)
    # Full-support residual against draft mass concentrated on token 123456
    pd1 = fs.dense_draft_probs_gpu(vocab, mx.array([[123456]], dtype=mx.int32), mx.array([[1.0]], dtype=mx.float32))
    r1 = fs.sample_residual_counter_gpu(p1, pd1, 4242, 77, 1)
    mx.eval(p1, sup1, t1, r1)

    # Now embed exact same row in a B=4 batch on Metal GPU!
    batch_logits = rng.normal(size=(4, vocab)).astype(np.float32)
    batch_logits[2] = row0
    bm4 = fs.pack_grammar_bitmask(np.broadcast_to(allowed[None, :], (4, vocab)))
    p4, sup4 = fs.shape_target_probs_gpu(mx.array(batch_logits), cfg, grammar_bitmask=bm4)
    t4 = fs.sample_categorical_counter_gpu(
        p4,
        mx.array([1, 2, 4242, 4], dtype=mx.uint64),
        mx.array([1, 2, 77, 4], dtype=mx.uint64),
        mx.zeros((4,), dtype=mx.uint32),
    )
    pd4 = fs.dense_draft_probs_gpu(
        vocab,
        mx.array([[1], [2], [123456], [4]], dtype=mx.int32),
        mx.ones((4, 1), dtype=mx.float32),
    )
    r4 = fs.sample_residual_counter_gpu(
        p4,
        pd4,
        mx.array([1, 2, 4242, 4], dtype=mx.uint64),
        mx.array([1, 2, 77, 4], dtype=mx.uint64),
        mx.ones((4,), dtype=mx.uint32),
    )
    mx.eval(p4, sup4, t4, r4)

    assert np.array_equal(np.asarray(p4)[2], np.asarray(p1)[0])
    assert int(np.asarray(sup4)[2]) == int(np.asarray(sup1)[0])
    assert int(np.asarray(t4)[2]) == int(np.asarray(t1)[0])
    assert int(np.asarray(r4)[2]) == int(np.asarray(r1)[0])
    assert int(np.asarray(t1)[0]) != 0
    assert int(np.asarray(r1)[0]) != 123456 and int(np.asarray(r1)[0]) != 0


# ---------------------------------------------------------------------------
# 7. Clean-Room MTPLX Block Drafter GPU Smoke, Save/Load, & Tree Parity
# ---------------------------------------------------------------------------


class _SyntheticTargetHead:
    """Tiny synthetic Metal GPU target model & head for block-drafter tests."""

    def __init__(self, vocab: int = 32, hidden: int = 64, seed: int = 19):
        mx.random.seed(seed)
        self.vocab = vocab
        self.hidden = hidden
        self.embed_table = mx.random.normal((vocab, hidden)) * 0.35
        self.head_weight = mx.random.normal((vocab, hidden)) * 0.35
        self.proj_step = mx.random.normal((hidden, hidden)) * 0.25
        mx.eval(self.embed_table, self.head_weight, self.proj_step)

    def embed(self, ids: mx.array) -> mx.array:
        return self.embed_table[ids]

    def logits(self, rows: mx.array) -> mx.array:
        return rows.astype(mx.float32) @ self.head_weight.T

    def rows(self, ids: mx.array) -> mx.array:
        return self.head_weight[ids].astype(mx.float32)

    def tree_verify_logits(self, tree: SpeculativeTree, state_vec: mx.array) -> mx.array:
        """Deterministic causal tree forward: node hidden depends only on its path to root."""
        h_nodes: list[mx.array] = []
        for u in range(tree.width):
            parent = tree.parents[u]
            prev_h = state_vec if parent < 0 else h_nodes[parent]
            tok_e = self.embed_table[tree.tokens[u]]
            h_u = mx.tanh(prev_h @ self.proj_step + tok_e)
            h_nodes.append(h_u)
        stacked = mx.stack(h_nodes, axis=0)
        return self.logits(stacked)


def _make_tiny_drafter_config(head: str, *, model_type: str = "mtplx_block_drafter", vocab: int = 32) -> dict:
    draft: dict = {"block_size": 4, "mask_token_id": vocab - 1, "target_layer_ids": [0, 2]}
    cfg: dict = {
        "model_type": model_type,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": vocab,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": 8,
        "block_drafting": draft,
    }
    if head == "pairwise":
        cfg["is_causal"] = False
        draft.update(selector_top_k=4, selector_rank=8, conv_kernel_size=2, conv_group_size=16)
    elif head == "code_bridge":
        cfg["is_causal"] = True
        draft.update(
            selected_prefix_code_bridge={"code_size": 16, "rank": 8, "eps": 1e-6},
            selected_prefix_feature_writes=True,
            selected_prefix_feature_write_mode="independent",
            selected_prefix_terminal=False,
            selected_prefix_decode_mode="serial",
            selected_prefix_feature_layers=[1, 2],
            selected_prefix_last_write_refine={"kind": "exact_sender", "version": 1, "head_topk": 4},
        )
        cfg["code_bridge_second_pass"] = {"mode": "serial_table", "first_exact": 1, "head_topk": 4}
    return cfg


@pytest.mark.parametrize("head", ["independent", "pairwise", "code_bridge"])
def test_block_drafter_gpu_native_save_load_and_c4_tree_verify(tmp_path: Path, head: str):
    """Live Metal GPU test: all 3 block-drafter heads, MTPLX save/load, tree verify & greedy parity."""
    vocab = 32
    mx.random.seed(123)
    spec = spec_from_config(_make_tiny_drafter_config(head, model_type="mtplx_block_drafter", vocab=vocab))
    drafter = BlockDrafter(spec)
    params = [(n, mx.random.normal(v.shape) * 0.2) for n, v in tree_flatten(drafter.parameters())]
    drafter.update(tree_unflatten(params))
    if head == "code_bridge":
        drafter.update(tree_unflatten([(n, v.astype(mx.bfloat16)) for n, v in tree_flatten(drafter.parameters())]))
    mx.eval(drafter.parameters())

    # Save and reload in clean-room MTPLX native format (zero foreign repo layout required).
    ckpt_dir = tmp_path / f"mtplx_drafter_{head}"
    save_block_drafter(drafter, ckpt_dir, model_type="mtplx_block_drafter")
    reloaded = load_block_drafter(ckpt_dir)
    for (n1, v1), (n2, v2) in zip(
        tree_flatten(drafter.parameters()), tree_flatten(reloaded.parameters()), strict=True
    ):
        assert n1 == n2
        assert np.array_equal(np.asarray(v1.astype(mx.float32)), np.asarray(v2.astype(mx.float32)))

    # Also verify Qwen4 Dense / MoE backbones are supported by spec_from_config.
    for mt in ("qwen4", "qwen4_moe", "qwen3_5"):
        assert mt in SUPPORTED_BACKBONES
        assert spec_from_config(_make_tiny_drafter_config(head, model_type=mt, vocab=vocab)).head is spec.head

    target = _SyntheticTargetHead(vocab=vocab, hidden=64, seed=42)
    ring = reloaded.new_ring()
    # Empty-ring propose smoke (0 committed context positions!)
    empty_prop = reloaded.propose(ring, anchor=3, target=target, candidates=4)
    assert empty_prop.candidates.shape == (3, 4)
    assert np.isfinite(empty_prop.transitions).all()

    # Observe committed prompt taps, build branch_factor=2 tree, verify via V3SpeculativeVerifier (C2 -> C4).
    reloaded.observe(ring, mx.random.normal((5, 128)), position=0)
    prop = reloaded.propose(ring, anchor=3, target=target, candidates=4)
    slot = RoundSlotInput(
        slot_id=2,
        generation=1,
        committed_base_offset=5,
        rng=RngCounter(seed=555, position=5, draw=0),
        sampled=True,
    )
    state0 = mx.zeros((64,), dtype=mx.float32)
    tree, res = verify_block_proposal(
        prop,
        anchor_token=3,
        target_logits_fn=lambda t: target.tree_verify_logits(t, state0),
        slot_input=slot,
        sampler_config=SamplerConfig(temperature=0.9, top_p=0.95, top_k=12),
        branch_factor=2,
        commit_epoch=7,
    )
    assert tree.proposal_source == ProposalSource.BLOCK_DRAFT
    assert tree.selected_before_draw is True
    assert tree.width > 4  # branching tree has > single-chain width!
    assert res.commit.proposal_law.source == ProposalSource.BLOCK_DRAFT
    assert int(res.commit_abi.proposal_source) == int(ProposalSource.BLOCK_DRAFT)
    assert res.commit.path_row_indices[0] == 0
    assert len(res.emitted_tokens) == res.commit.emitted_output_count >= 1
    assert DecisionCommit.from_abi(res.commit_abi) == res.commit

    # Observe tree-verified path rows into ContextRing via observe_path!
    fake_tree_taps = mx.random.normal((tree.width, 128))
    reloaded.observe_path(ring, fake_tree_taps, res.commit.path_row_indices, position=5)
    assert ring.end == 5 + len(res.commit.path_row_indices)

    # Exact greedy parity over 10 tokens against plain autoregressive decode!
    state_spec = mx.zeros((64,), dtype=mx.float32)
    state_ar = mx.zeros((64,), dtype=mx.float32)
    anchor_spec = 3
    anchor_ar = 3
    spec_tokens: list[int] = []
    ar_tokens: list[int] = []
    ring_g = reloaded.new_ring()
    reloaded.observe(ring_g, mx.random.normal((4, 128)), position=0)
    greedy_cfg = SamplerConfig(temperature=0.0, top_p=1.0, top_k=0)
    pos_cursor = 4
    while len(spec_tokens) < 10:
        p_g = reloaded.propose(ring_g, anchor=anchor_spec, target=target, candidates=4)
        sl = RoundSlotInput(slot_id=0, generation=1, committed_base_offset=pos_cursor, rng=RngCounter(seed=1, position=pos_cursor, draw=0))
        t_g, r_g = verify_block_proposal(
            p_g,
            anchor_token=anchor_spec,
            target_logits_fn=lambda t: target.tree_verify_logits(t, state_spec),
            slot_input=sl,
            sampler_config=greedy_cfg,
            branch_factor=2,
        )
        # Advance target state strictly along committed path_row_indices!
        for row_idx in r_g.commit.path_row_indices:
            state_spec = mx.tanh(state_spec @ target.proj_step + target.embed_table[t_g.tokens[row_idx]])
        reloaded.observe_path(ring_g, mx.zeros((t_g.width, 128)), r_g.commit.path_row_indices, position=pos_cursor)
        pos_cursor += r_g.commit.consumed_input_count
        spec_tokens.extend(r_g.emitted_tokens)
        assert r_g.commit.pending_input_token_id is not None
        anchor_spec = r_g.commit.pending_input_token_id

    for _ in range(len(spec_tokens)):
        state_ar = mx.tanh(state_ar @ target.proj_step + target.embed_table[anchor_ar])
        next_tok = int(mx.argmax(target.logits(state_ar[None, :])[0]).item())
        ar_tokens.append(next_tok)
        anchor_ar = next_tok
    assert spec_tokens == ar_tokens


def test_block_drafter_tree_class_b_marginal_chi_square_gpu():
    """Verify multi-child BlockProposal trees via V3SpeculativeVerifier match exact target marginal."""
    vocab = 8
    n_trials = 2_500
    # Synthetic BlockProposal with K=4 candidates (strict subset of vocab=8 -> tests full-support residual!)
    candidates = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int64)
    transitions = np.zeros((2, 4, 4), dtype=np.float32)
    transitions[0, :, :] = np.array([1.8, 1.2, 0.4, -0.5], dtype=np.float32)
    transitions[1, :, :] = np.array([0.5, 1.5, 0.8, 0.1], dtype=np.float32)
    proposal = BlockProposal(candidates=candidates, transitions=transitions, nucleus=False, vocab_size=vocab)

    # Target puts heavy mass OUTSIDE draft candidates {4, 5, 6, 7}!
    target_logits_row = np.array([1.0, 0.8, 0.3, -0.2, 1.4, 1.1, 0.9, 0.5], dtype=np.float32)
    cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0)
    p_ref_mx, _ = fs.shape_target_probs_gpu(mx.array(target_logits_row[None, :]), cfg)
    mx.eval(p_ref_mx)
    p_ref = np.asarray(p_ref_mx, dtype=np.float64)[0]

    verifier = V3SpeculativeVerifier(compute_mode=ComputeMode.LOSSLESS)
    first_tok_counts = np.zeros(vocab, dtype=np.int64)
    for idx in range(n_trials):
        slot = RoundSlotInput(slot_id=0, generation=1, rng=RngCounter(seed=202605, position=idx, draw=0))
        tree = build_block_draft_tree(proposal, anchor_token=0, sampler=cfg, rng=slot.rng, branch_factor=2, max_nodes=7)
        logits_w = mx.broadcast_to(mx.array(target_logits_row[None, :]), (tree.width, vocab))
        res = verifier.verify_tree(tree, logits_w, slot, cfg)
        first_tok_counts[res.emitted_tokens[0]] += 1

    chi2, df, p_val = pearson_chi_square(first_tok_counts, p_ref)
    print(f"[Chi2 BlockDrafter Tree branch=2] N={n_trials} chi2={chi2:.3f} df={df} p={p_val:.4f}")
    assert p_val > 0.01


def test_law4_clean_room_no_competitor_names_in_owned_files():
    """Law 4 audit: zero competitor names or foreign block-drafter repos in W2-5 owned files."""
    repo_root = Path(__file__).resolve().parent.parent
    owned = [
        repo_root / "mtplx" / "fast_sampling.py",
        repo_root / "mtplx" / "engine" / "v3_verifier.py",
        *sorted((repo_root / "mtplx" / "block_draft").glob("*.py")),
    ]
    forbidden = re.compile(
        r"\b(vllm|sglang|llama\.cpp|mlx[-_]serve|omlx|splash|uzu|dflash\d*|eagle\d*|medusa|lmstudio|z-lab|tensorfold)\b",
        re.IGNORECASE,
    )
    hits: list[str] = []
    for path in owned:
        text = module_source(path)
        for lineno, line in enumerate(text.splitlines(), 1):
            match = forbidden.search(line)
            if match:
                hits.append(f"{path.name}:{lineno}: {match.group(0)!r} in {line.strip()}")
    assert not hits, "Law 4 violations found:\n" + "\n".join(hits)
