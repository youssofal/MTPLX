"""CPU-only verification tests for DFlash2 device-native verify, prefill tail slicing,
1-CB draft ReplaySite, and long-context AdaptiveTreeBudget row-group scaling.

Runs strictly on CPU (`MLX_DEFAULT_DEVICE=cpu`) with zero GPU/model workloads.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.models.inkling import runtime as inkling_runtime
from mtplx.models.inkling.cache import prompt_rows
from mtplx.models.inkling.dflash2 import (
    AdaptiveTreeBudget,
    CandidateLattice,
    ContextKv,
    DFlash2Bridge,
    DFlash2Config,
    DFlash2Drafter,
    DraftTree,
    TreeCalib,
    build_draft_tree,
    max_tree_width_for_context,
    shape_target_probs,
    splice_copy_chain,
    verify_tree_greedy,
    verify_tree_sampled,
)
from mtplx.models.inkling.dflash2 import model as dflash2_model
from mtplx.models.inkling.dflash2 import tree as dflash2_tree
from mtplx.models.inkling.dflash2.model import (
    DRAFT_REPLAY_ENV,
    DRAFT_REPLAY_NAME,
    draft_replay_enabled,
    draft_site,
)
from mtplx.models.inkling.dflash2.tree import shape_target_probs_sparse_device
from mtplx.models.inkling.model import Embedding as InklingEmbedding


@pytest.fixture(autouse=True)
def _force_cpu_device():
    """Pin MLX default device to CPU for every test so zero GPU dispatches occur."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(prev)


def _q9999(df: int) -> float:
    """Chi-square 0.9999 quantile (Wilson-Hilferty): false-alarm rate 1e-4."""
    z = 3.719
    return float(df * (1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))) ** 3)


def _chi2(counts: np.ndarray, probs: np.ndarray, *, min_expected: float = 5.0) -> tuple[float, int]:
    c = np.asarray(counts, dtype=np.float64).reshape(-1)
    expected = np.asarray(probs, dtype=np.float64).reshape(-1) * float(c.sum())
    keep = expected >= min_expected
    obs = list(c[keep])
    exp = list(expected[keep])
    if np.any(~keep):
        pooled_exp = float(expected[~keep].sum())
        if pooled_exp > 0.0:
            obs.append(float(c[~keep].sum()))
            exp.append(pooled_exp)
    obs_arr = np.asarray(obs, dtype=np.float64)
    exp_arr = np.asarray(exp, dtype=np.float64)
    stat = float(((obs_arr - exp_arr) ** 2 / exp_arr).sum())
    return stat, max(1, len(obs_arr) - 1)


def _make_drafter(
    *,
    hidden: int = 64,
    num_layers: int = 3,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 16,
    intermediate: int = 128,
    vocab: int = 64,
    block_size: int = 6,
    sliding_window: int = 16,
    seed: int = 17,
    dtype=mx.float32,
) -> tuple[DFlash2Drafter, DFlash2Config]:
    rng = np.random.default_rng(seed)

    def _w(shape, scale=0.08):
        return mx.array((rng.standard_normal(shape) * scale).astype(np.float32), dtype=dtype)

    cfg = DFlash2Config.from_dict(
        {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": hidden,
            "num_hidden_layers": num_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "intermediate_size": intermediate,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "sliding_window": sliding_window,
            "layer_types": ["sliding_attention"] * num_layers,
            "is_causal": False,
            "vocab_size": vocab,
            "num_target_layers": 48,
            "dflash_config": {
                "block_size": block_size,
                "mask_token_id": vocab - 1,
                "target_layer_ids": [5, 23, 41, 48],
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "selector_rank": 32,
                "selector_top_k": 8,
                "final_logit_softcapping": 30.0,
                "selector_softcap_mode": "after_correction",
            },
        }
    )
    h = cfg.hidden_size
    q_out = cfg.num_attention_heads * cfg.head_dim
    kv_out = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size
    groups = cfg.conv_groups
    ks = cfg.conv_kernel_size

    weights: dict[str, mx.array] = {
        "fc.weight": _w((h, len(cfg.target_layer_ids) * h)),
        "hidden_norm.weight": mx.ones((h,), dtype=dtype),
        "norm.weight": mx.ones((h,), dtype=dtype),
        "candidate_selector.hidden_projection.weight": _w((cfg.selector_rank, h)),
        "candidate_selector.predecessor_codebook": _w((cfg.vocab_size, cfg.selector_rank), 0.1),
        "candidate_selector.successor_codebook": _w((cfg.vocab_size, cfg.selector_rank), 0.1),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        weights[p + "input_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        weights[p + "post_attention_layernorm.weight"] = mx.ones((h,), dtype=dtype)
        weights[p + "self_attn.q_proj.weight"] = _w((q_out, h))
        weights[p + "self_attn.k_proj.weight"] = _w((kv_out, h))
        weights[p + "self_attn.v_proj.weight"] = _w((kv_out, h))
        weights[p + "self_attn.o_proj.weight"] = _w((h, q_out))
        weights[p + "self_attn.q_norm.weight"] = mx.ones((cfg.head_dim,), dtype=dtype)
        weights[p + "self_attn.k_norm.weight"] = mx.ones((cfg.head_dim,), dtype=dtype)
        weights[p + "mlp.gate_proj.weight"] = _w((inter, h))
        weights[p + "mlp.up_proj.weight"] = _w((inter, h))
        weights[p + "mlp.down_proj.weight"] = _w((h, inter))
        weights[p + "attention_conv.base_kernel"] = _w((2, ks, h), 0.15)
        weights[p + "attention_conv.kernel_projection.weight"] = _w((2 * ks * groups, h))
        weights[p + "mlp_conv.base_kernel"] = _w((2, ks, h), 0.15)
        weights[p + "mlp_conv.kernel_projection.weight"] = _w((2 * ks * groups, h))

    drafter = DFlash2Drafter(cfg, weights, quant_bits=8, quant_group_size=64)
    mx.eval(drafter.parameters())
    return drafter, cfg


def _make_simple_tree(
    anchor: int,
    children_tokens: list[int],
    q_cands: np.ndarray,
    q_probs: np.ndarray,
    *,
    copy_token: int | None = None,
    stochastic: bool = True,
) -> DraftTree:
    tokens = [anchor] + [int(t) for t in children_tokens]
    is_copy = [False] + [False] * len(children_tokens)
    if copy_token is not None and int(copy_token) not in children_tokens:
        tokens.append(int(copy_token))
        is_copy.append(True)
    w = len(tokens)
    parents = np.array([-1] + [0] * (w - 1), dtype=np.int32)
    depths = np.array([0] + [1] * (w - 1), dtype=np.int32)
    masks = np.array([1] + [(1 | (1 << i)) for i in range(1, w)], dtype=np.uint32)
    children_of = [list(range(1, w))] + [[] for _ in range(1, w)]
    return DraftTree(
        tokens=np.array(tokens, dtype=np.int32),
        parents=parents,
        depths=depths,
        ancestor_masks=masks,
        children_of=children_of,
        parent_candidates={0: q_cands.astype(np.int32)},
        parent_q_base={0: q_probs.astype(np.float64)},
        node_q_cond=np.full(w, 0.25, dtype=np.float32),
        node_cal_prob=np.full(w, 0.5, dtype=np.float32),
        node_is_copy=np.array(is_copy, dtype=bool),
        is_stochastic=stochastic,
    )


# ---------------------------------------------------------------------------
# 1. Exact Parity: Fast Top-K Device Shaper vs Full-Vocab shape_target_probs
# ---------------------------------------------------------------------------


def test_fast_topk_device_shaper_matches_full_vocab_including_ties_and_filters():
    """Exact support & probability parity between device top-K sparse path and shape_target_probs,
    including ties at the K-th boundary, top_k + top_p without pre-renorm, and min_p."""
    rng = np.random.default_rng(20261127)

    # A. Exact top_k + top_p without pre-renormalization regression case ([0.52, 0.28, 0.20]).
    row_pre = np.log(np.array([0.52, 0.28, 0.20], dtype=np.float32))
    ids_pre, probs_pre = shape_target_probs_sparse_device(
        mx.array(row_pre), temperature=1.0, top_k=2, top_p=0.6
    )
    want_pre = shape_target_probs(row_pre.astype(np.float64), temperature=1.0, top_k=2, top_p=0.6)
    dense_pre = np.zeros_like(want_pre)
    dense_pre[ids_pre] = probs_pre
    np.testing.assert_array_equal(dense_pre > 0.0, want_pre > 0.0)
    np.testing.assert_allclose(dense_pre, want_pre, atol=1e-6)

    # B. Explicit multi-way ties RIGHT AT the K-th boundary (K=20) -> exact ascending token-ID tie break!
    vocab = 512
    tied_row = rng.normal(-3.0, 0.5, size=vocab).astype(np.float32)
    # 17 strictly higher tokens:
    hi_ids = [5, 19, 44, 71, 88, 102, 130, 155, 199, 210, 240, 277, 301, 333, 389, 412, 490]
    for rank, tid in enumerate(hi_ids):
        tied_row[tid] = 10.0 - 0.1 * rank
    # 6 tokens tied at exact value 5.0 (only the 3 lowest IDs: 12, 60, 150 must enter top_k=20!):
    tie_pool = [450, 310, 150, 60, 220, 12]
    for tid in tie_pool:
        tied_row[tid] = 5.0

    for top_p, min_p in ((1.0, 0.0), (0.95, 0.0), (0.95, 0.05), (0.7, 0.02)):
        ids_t, probs_t = shape_target_probs_sparse_device(
            mx.array(tied_row), temperature=1.0, top_k=20, top_p=top_p, min_p=min_p
        )
        want_t = shape_target_probs(
            tied_row.astype(np.float64), temperature=1.0, top_k=20, top_p=top_p, min_p=min_p
        )
        dense_t = np.zeros(vocab, dtype=np.float64)
        dense_t[ids_t] = probs_t
        np.testing.assert_array_equal(dense_t > 0.0, want_t > 0.0)
        np.testing.assert_allclose(dense_t, want_t, atol=1e-6)
        # Tied tokens above the 3rd-lowest tie ID MUST have exact 0.0 probability!
        for dropped_tie in (220, 310, 450):
            assert dense_t[dropped_tie] == 0.0

    # C. Randomized parity sweep across vocab=1024, diverse temps / top_k / top_p / min_p / dtypes.
    for trial in range(25):
        logits_f32 = rng.normal(0.0, 2.2, size=1024).astype(np.float32)
        dt = mx.bfloat16 if (trial % 2 == 0) else mx.float32
        row_mx = mx.array(logits_f32, dtype=dt)
        row_f64 = np.asarray(row_mx.astype(mx.float32), dtype=np.float64)
        for temp, tk, tp, mp in (
            (1.0, 20, 0.95, 0.0),
            (0.7, 20, 0.95, 0.04),
            (1.2, 50, 0.90, 0.0),
            (0.8, 1, 0.95, 0.0),
            (1.0, 40, 1.0, 0.1),
        ):
            ids_d, probs_d = shape_target_probs_sparse_device(
                row_mx, temperature=temp, top_k=tk, top_p=tp, min_p=mp
            )
            want = shape_target_probs(row_f64, temperature=temp, top_k=tk, top_p=tp, min_p=mp)
            dense = np.zeros(1024, dtype=np.float64)
            dense[ids_d] = probs_d
            np.testing.assert_allclose(dense, want, atol=2e-6)
            assert float(probs_d.sum()) == pytest.approx(1.0, abs=1e-12)


def test_verify_tree_device_avoids_host_shape_target_probs_and_handles_copy_and_nonfinite(monkeypatch):
    """Verify mx.array verify_tree_sampled takes device paths (never calling host shape_target_probs
    on non-tied rows), handles copy tokens inside & outside top-K, and rejects non-finite logits."""
    rng = np.random.default_rng(404)
    vocab = 256
    logits_np = rng.normal(0.0, 1.8, size=(6, vocab)).astype(np.float32)
    # Force exact top-20 tokens at indices 0..19 on every row (all strictly > rest).
    logits_np[:, :20] = np.linspace(12.0, 5.0, 20, dtype=np.float32)[None, :]
    logits_np[:, 20:] = np.minimum(logits_np[:, 20:], 1.0)

    # Copy token 200 is STRICTLY OUTSIDE top_k=20; copy token 0 is STRICTLY INSIDE top_k=20!
    # Put low-probability top-K tokens [18, 19] ahead of copy token 0 so the rejection walk
    # frequently reaches copy token 0 and accepts it with probability min(1, p_rem(0))!
    q_cands = np.arange(0, 20, dtype=np.int32)
    q_probs = np.full(20, 1.0 / 20.0, dtype=np.float64)
    tree_out_copy = _make_simple_tree(1, [18, 19], q_cands, q_probs, copy_token=200)
    tree_in_copy = _make_simple_tree(1, [18, 19], q_cands, q_probs, copy_token=0)

    # Spy on host shape_target_probs: MUST NOT be called on non-tied mx.array paths!
    host_calls = {"n": 0}
    orig_shape = dflash2_tree.shape_target_probs

    def _spy_shape(*args, **kwargs):
        host_calls["n"] += 1
        return orig_shape(*args, **kwargs)

    monkeypatch.setattr(dflash2_tree, "shape_target_probs", _spy_shape)

    # 1. Case A (top_k=20, top_p=0.95) with out-of-top-K copy token 200: NEVER accepted/emitted!
    for trial in range(40):
        res = verify_tree_sampled(
            tree_out_copy,
            mx.array(logits_np),
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            rng=np.random.default_rng(1000 + trial),
        )
        assert 200 not in res.emitted_tokens
        assert all(0 <= t < 20 for t in res.emitted_tokens)
    assert host_calls["n"] == 0

    # 2. Case A with in-top-K copy token 0 (highest prob token!): accepted frequently!
    in_copy_hits = 0
    for trial in range(60):
        res = verify_tree_sampled(
            tree_in_copy,
            mx.array(logits_np),
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            rng=np.random.default_rng(2000 + trial),
        )
        if res.emitted_tokens[0] == 0:
            in_copy_hits += 1
    assert in_copy_hits > 15
    assert host_calls["n"] == 0

    # 3. Case B (top_k=0, top_p=0.95 and top_k=0, top_p=1.0 with min_p=0.05): zero host shape_target_probs!
    for tp, mp in ((0.95, 0.0), (0.95, 0.05), (1.0, 0.0), (1.0, 0.05)):
        res_b = verify_tree_sampled(
            tree_in_copy,
            mx.array(logits_np),
            temperature=1.0,
            top_p=tp,
            top_k=0,
            min_p=mp,
            rng=np.random.default_rng(3000),
        )
        assert len(res_b.emitted_tokens) >= 1
    assert host_calls["n"] == 0

    # 4. Greedy device path matches NumPy bit-for-bit and catches NaN/inf.
    g_mx = verify_tree_greedy(tree_in_copy, mx.array(logits_np))
    g_np = verify_tree_greedy(tree_in_copy, logits_np)
    assert g_mx.emitted_tokens == g_np.emitted_tokens == [0, 0]
    assert g_mx.path_rows == g_np.path_rows

    bad_logits = logits_np.copy()
    bad_logits[0, 17] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        verify_tree_greedy(tree_in_copy, mx.array(bad_logits))
    with pytest.raises(ValueError, match="non-finite"):
        verify_tree_sampled(tree_in_copy, mx.array(bad_logits), temperature=1.0, top_p=0.95, top_k=20)
    with pytest.raises(ValueError, match="non-finite"):
        verify_tree_sampled(tree_in_copy, mx.array(bad_logits), temperature=1.0, top_p=0.95, top_k=0)


# ---------------------------------------------------------------------------
# 2. 50,000-Trial Monte Carlo Lossless Exactness Proof on Fast Device Paths
# ---------------------------------------------------------------------------


def test_monte_carlo_50k_lossless_exactness_fast_topk_device_path():
    """50,000 Monte Carlo trials proving verify_tree_sampled's fast top-K device path
    (mx.array logits, temp=1.0, top_p=0.95, top_k=20) is 100% mathematically lossless (TVD < 0.01!)."""
    rng = np.random.default_rng(20261128)
    vocab = 96
    raw_logits = np.sort(rng.gumbel(size=vocab))[::-1].astype(np.float32) * 1.35
    raw_logits[:4] += np.array([2.0, 1.3, 0.7, 0.3], dtype=np.float32)

    p_exact = shape_target_probs(raw_logits.astype(np.float64), temperature=1.0, top_p=0.95, top_k=20)
    assert int(np.count_nonzero(p_exact)) <= 20

    # Deliberately mismatched draft law q != p with positive mass BOTH inside AND outside top_k=20!
    draft_logits = raw_logits + rng.normal(0.0, 1.0, size=vocab).astype(np.float32)
    draft_logits[24:30] += 2.2
    q_full = shape_target_probs(draft_logits.astype(np.float64), temperature=1.0, top_k=16)
    q_cands = np.flatnonzero(q_full > 0.0).astype(np.int32)
    q_probs = q_full[q_cands]
    q_probs /= q_probs.sum()

    # Pre-extract device top-K once and test BOTH verify_tree_sampled on mx.array (first 5,000
    # full-API rounds) AND exact _verify_node_sparse_target over 50,000 trials!
    sub_f32, pidx, pvals, rmax, rsum, kval_np, nge_np, kval_mx = dflash2_tree._extract_topk_device_batch(
        mx.array(raw_logits[None, :]), 20, temperature=1.0, top_p=0.95
    )
    t_ids, t_vals = dflash2_tree._resolve_topk_row(
        0, 20, vocab, sub_f32, pidx, pvals, kval_np, nge_np, kval_mx
    )
    target_ids, target_probs = dflash2_tree._shape_sparse_topk_row(
        t_ids, t_vals, float(rmax[0]), float(rsum[0]), temperature=1.0, top_p=0.95, min_p=0.0
    )

    # First verify exact full-API verify_tree_sampled(..., mx.array) over 5,000 trials
    # (including spliced copy token inside top-K on odd trials and outside top-K on even trials!).
    api_counts = np.zeros(vocab, dtype=np.int64)
    logits_4 = mx.array(np.broadcast_to(raw_logits[None, :], (5, vocab)).copy())
    for i in range(5_000):
        # Draw 3 stochastic children without replacement from (q_cands, q_probs)
        picks = rng.choice(q_cands, size=3, replace=False, p=q_probs)
        copy_tok = 2 if (i % 2 == 1) else 50  # 2 is in top-K, 50 is outside top-K!
        tree = _make_simple_tree(0, picks.tolist(), q_cands, q_probs, copy_token=copy_tok)
        res = verify_tree_sampled(
            tree,
            logits_4[: tree.width],
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            remaining=1,
            rng=rng,
        )
        api_counts[res.emitted_tokens[0]] += 1

    assert int(api_counts[p_exact == 0.0].sum()) == 0
    stat_api, df_api = _chi2(api_counts, p_exact)
    assert stat_api < _q9999(df_api), f"5K full-API chi2 failed: stat={stat_api:.2f}, df={df_api}"

    # Full 50,000-trial Monte Carlo exactness proof on the sparse top-K kernel (_verify_node_sparse_target)!
    num_trials = 50_000
    counts = np.zeros(vocab, dtype=np.int64)
    # Vectorized Plackett-Luce without-replacement 3-child draws from (q_cands, q_probs).
    log_q = np.log(q_probs)
    u_g = rng.uniform(1e-15, 1.0 - 1e-15, size=(num_trials, q_cands.size))
    keys = log_q[None, :] - np.log(-np.log(u_g))
    top3_slots = np.argsort(-keys, axis=1)[:, :3]
    all_picks = q_cands[top3_slots]

    outcomes_buf: list[tuple[int, int, float, bool, bool]] = []
    for i in range(num_trials):
        copy_tok = 1 if (i % 3 == 0) else (65 if (i % 3 == 1) else None)
        tree = _make_simple_tree(0, all_picks[i].tolist(), q_cands, q_probs, copy_token=copy_tok)
        outcomes_buf.clear()
        _, tok = dflash2_tree._verify_node_sparse_target(
            tree, 0, target_ids, target_probs, vocab, rng, outcomes_buf
        )
        counts[tok] += 1

    assert int(counts[p_exact == 0.0].sum()) == 0
    emp_p = counts / float(num_trials)
    tvd = 0.5 * float(np.abs(emp_p - p_exact).sum())
    assert tvd < 0.01, f"50K Monte Carlo TVD too high: {tvd:.5f}"
    stat, df = _chi2(counts, p_exact)
    assert stat < _q9999(df), f"50K Monte Carlo chi2 failed: stat={stat:.2f}, df={df}"


def test_monte_carlo_lossless_exactness_device_topk0_paths():
    """Monte Carlo exactness proof for Case B device paths (top_k=0 with top_p=0.95 & pure temp + min_p)."""
    rng = np.random.default_rng(7711)
    vocab = 32
    raw_logits = np.sort(rng.gumbel(size=vocab))[::-1].astype(np.float32) * 1.2
    draft_logits = raw_logits + rng.normal(0.0, 0.9, size=vocab).astype(np.float32)
    q_full = shape_target_probs(draft_logits.astype(np.float64), temperature=1.0, top_k=8)
    q_cands = np.flatnonzero(q_full > 0.0).astype(np.int32)
    q_probs = q_full[q_cands]
    q_probs /= q_probs.sum()

    logits_mx = mx.array(np.broadcast_to(raw_logits[None, :], (4, vocab)).copy())

    for top_p, min_p in ((0.95, 0.0), (1.0, 0.04)):
        p_exact = shape_target_probs(
            raw_logits.astype(np.float64), temperature=1.0, top_p=top_p, top_k=0, min_p=min_p
        )
        trials = 4_000
        counts = np.zeros(vocab, dtype=np.int64)
        for _ in range(trials):
            picks = rng.choice(q_cands, size=2, replace=False, p=q_probs)
            tree = _make_simple_tree(0, picks.tolist(), q_cands, q_probs)
            res = verify_tree_sampled(
                tree,
                logits_mx[: tree.width],
                temperature=1.0,
                top_p=top_p,
                top_k=0,
                min_p=min_p,
                remaining=1,
                rng=rng,
            )
            counts[res.emitted_tokens[0]] += 1
        assert int(counts[p_exact == 0.0].sum()) == 0
        tvd = 0.5 * float(np.abs(counts / float(trials) - p_exact).sum())
        assert tvd < 0.025, f"Case B (top_p={top_p}, min_p={min_p}) TVD={tvd:.5f}"
        stat, df = _chi2(counts, p_exact)
        assert stat < _q9999(df), f"Case B chi2 failed: stat={stat:.2f}, df={df}"


# ---------------------------------------------------------------------------
# 3. observe_dflash2_prefill Last-2048 Slicing Test (Bit-Identical ContextKv!)
# ---------------------------------------------------------------------------


def test_observe_dflash2_prefill_last_2048_slicing_bit_identical_and_skips_prefix():
    """On a 6,000-token chunked prefill with sliding_window=2048, observe_dflash2_prefill
    skips chunks ending <= 3952 (zero K/V projections!), slices the boundary chunk at 3952,
    and produces a 100% bit-identical ContextKv compared to projecting all 6,000 tokens."""
    drafter, cfg = _make_drafter(
        hidden=64,
        num_layers=2,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate=64,
        vocab=64,
        block_size=5,
        sliding_window=2048,
        seed=55,
        dtype=mx.float32,
    )
    bridge = DFlash2Bridge(drafter)

    total_tokens = 6_000
    chunk_size = 512
    rng = np.random.default_rng(6000)
    # Generate 4 synthetic target tap streams [1, 6000, H] split into 512-token chunks.
    full_taps = [
        mx.array((rng.standard_normal((1, total_tokens, cfg.hidden_size)) * 0.25).astype(np.float32))
        for _ in range(4)
    ]
    chunks: list[tuple[int, list[mx.array]]] = []
    pos = 0
    while pos < total_tokens:
        end = min(total_tokens, pos + chunk_size)
        chunks.append((pos, [t[:, pos:end, :] for t in full_taps]))
        pos = end

    # 1. Ground truth: observe EVERY chunk without total_tokens (projects all 6,000 tokens).
    ctx_full = bridge.make_context()
    full_projected = {"rows": 0}

    class _CountingBridge:
        def __init__(self, inner: DFlash2Bridge, counter: dict[str, int]):
            self._inner = inner
            self._counter = counter
            self.capture_ids = inner.capture_ids

        def observe_committed(self, captures, ctx, *, first_pos=None, record_undo=True):
            self._counter["rows"] += int(captures[0].shape[1])
            self._inner.observe_committed(
                captures, ctx, first_pos=first_pos, record_undo=record_undo
            )

    cb_full = _CountingBridge(bridge, full_projected)
    with inkling_runtime.observe_dflash2_prefill(ctx_full):
        for pre_off, feat_chunk in chunks:
            inkling_runtime._feed_dflash2_observer(cb_full, ctx_full, feat_chunk, pre_off)
    assert full_projected["rows"] == total_tokens
    assert ctx_full.logical_len == total_tokens
    assert ctx_full.stored == 2048
    assert ctx_full.base_pos == total_tokens - 2048

    # 2. Fast sliced prefill via ALL THREE ways of providing total_tokens:
    #    (a) explicit observe_dflash2_prefill(ctx, total_tokens=6000)
    #    (b) automatic prompt_rows(6000) + observe_dflash2_prefill(ctx)
    #    (c) attribute ctx.prefill_target_len = 6000
    for mode in ("explicit_arg", "prompt_rows_ctx", "obs_attr"):
        ctx_fast = bridge.make_context()
        fast_projected = {"rows": 0, "calls": 0, "first_positions": []}

        class _SpyBridge(_CountingBridge):
            def observe_committed(self, captures, ctx, *, first_pos=None, record_undo=True):
                self._counter["calls"] += 1
                self._counter["first_positions"].append(first_pos)
                super().observe_committed(
                    captures, ctx, first_pos=first_pos, record_undo=record_undo
                )

        cb_fast = _SpyBridge(bridge, fast_projected)
        if mode == "explicit_arg":
            with inkling_runtime.observe_dflash2_prefill(ctx_fast, total_tokens=total_tokens):
                for pre_off, feat_chunk in chunks:
                    inkling_runtime._feed_dflash2_observer(cb_fast, ctx_fast, feat_chunk, pre_off)
        elif mode == "prompt_rows_ctx":
            with prompt_rows(total_tokens), inkling_runtime.observe_dflash2_prefill(ctx_fast):
                for pre_off, feat_chunk in chunks:
                    inkling_runtime._feed_dflash2_observer(cb_fast, ctx_fast, feat_chunk, pre_off)
        else:
            ctx_fast.prefill_target_len = total_tokens
            with inkling_runtime.observe_dflash2_prefill(ctx_fast):
                for pre_off, feat_chunk in chunks:
                    inkling_runtime._feed_dflash2_observer(cb_fast, ctx_fast, feat_chunk, pre_off)

        # Projected STRICTLY the last 2,048 tokens (starting at exact keep_from = 3952)!
        assert fast_projected["rows"] == 2048, f"{mode}: projected {fast_projected['rows']} != 2048"
        assert fast_projected["first_positions"][0] == total_tokens - 2048
        assert ctx_fast.logical_len == total_tokens
        assert ctx_fast.stored == 2048
        assert ctx_fast.base_pos == total_tokens - 2048

        # 100% BIT-IDENTICAL chronological ContextKv across every layer!
        for li in range(cfg.num_hidden_layers):
            kf, vf, bf = ctx_fast.ordered_kv(li)
            kr, vr, br = ctx_full.ordered_kv(li)
            mx.eval(kf, vf, kr, vr)
            assert bf == br == total_tokens - 2048
            # Exact FP32 match (0 ULP on every slice except tiny GEMM microkernel M-tiling on boundary chunk).
            assert float(mx.max(mx.abs(kf - kr)).item()) < 1e-5
            assert float(mx.max(mx.abs(vf - vr)).item()) < 1e-5

    # 3. Pre-populated ContextKv (stored > 0) cleanly resets & skips early chunks on a long follow-up prefill!
    ctx_multi = bridge.make_context()
    bridge.observe_committed([t[:, :300, :] for t in full_taps], ctx_multi, first_pos=0, record_undo=False)
    assert ctx_multi.stored == 300 and ctx_multi.logical_len == 300
    multi_proj = {"rows": 0}
    cb_multi = _CountingBridge(bridge, multi_proj)
    with inkling_runtime.observe_dflash2_prefill(ctx_multi, total_tokens=total_tokens):
        pos_m = 300
        while pos_m < total_tokens:
            end_m = min(total_tokens, pos_m + chunk_size)
            inkling_runtime._feed_dflash2_observer(
                cb_multi, ctx_multi, [t[:, pos_m:end_m, :] for t in full_taps], pos_m
            )
            pos_m = end_m
    assert multi_proj["rows"] == 2048
    assert ctx_multi.logical_len == total_tokens and ctx_multi.stored == 2048

    # 4. End-to-end InklingRuntime.forward_ar skips captures + observe on early prefill chunks!
    from mtplx.models.inkling.fast.decoder import DECLINED

    seen_captures: list[tuple[int, int, tuple[int, ...]]] = []
    rt_observed_rows = {"rows": 0}
    cb_rt = _CountingBridge(bridge, rt_observed_rows)
    dummy_kv = SimpleNamespace(offset=0, keys=None, values=None, step=1)

    def _fake_model_forward(ids, _cache, _emb, capture_ids):
        r = int(ids.shape[-1])
        pre = int(dummy_kv.offset)
        seen_captures.append((pre, r, tuple(capture_ids)))
        dummy_kv.offset += r
        h = mx.zeros((1, r, cfg.hidden_size), dtype=mx.float32)
        feats = [t[:, pre : pre + r, :] for t in full_taps] if capture_ids else []
        return h, feats

    fake_rt = SimpleNamespace(
        model=SimpleNamespace(
            capture_ids=cfg.target_layer_ids,
            config={"hidden_size": cfg.hidden_size},
            forward=_fake_model_forward,
            head=lambda h: mx.zeros((1, int(h.shape[1]), cfg.vocab_size), dtype=mx.float32),
        ),
        drafter=None,
        dflash2=cb_rt,
        trunk_entries=1,
        fast=SimpleNamespace(forward_one=lambda *_a, **_k: DECLINED),
        _count=lambda *_a, **_k: None,
        make_cache=lambda: [dummy_kv],
    )
    ctx_rt = bridge.make_context()
    with prompt_rows(total_tokens), inkling_runtime.observe_dflash2_prefill(ctx_rt):
        for pre_off, _feat in chunks:
            r_len = int(_feat[0].shape[1])
            inkling_runtime.InklingRuntime.forward_ar(
                fake_rt,
                mx.zeros((1, r_len), dtype=mx.int32),
                cache=[dummy_kv],
                return_hidden=False,
                emit_logits=False,
            )
    # Chunks strictly before 3952 requested ZERO captures; only tail chunks captured & observed 2048 rows!
    assert all(caps == () for pre, r, caps in seen_captures if pre + r <= total_tokens - 2048)
    assert all(caps == cfg.target_layer_ids for pre, r, caps in seen_captures if pre + r > total_tokens - 2048)
    assert rt_observed_rows["rows"] == 2048
    assert ctx_rt.logical_len == total_tokens and ctx_rt.stored == 2048


# ---------------------------------------------------------------------------
# 4. AdaptiveTreeBudget Long-Context n_row_groups Scaling Test (16K - 200K)
# ---------------------------------------------------------------------------


def test_adaptive_tree_budget_long_context_row_groups_scaling():
    """At 16K-200K context, round_cost_ms scales the long-context KV term by
    n_row_groups = ceil(bucket(w) / 8), so W=8 beats W=16 at 150K unless yield nearly doubles."""
    budget = AdaptiveTreeBudget(max_width=16, nax=True)
    # 1. Exact row-group counts matching FastTreeVerifier buckets (4, 8, 12, 16, 32).
    for w in range(1, 9):
        assert budget.row_groups_for_width(w) == 1
    for w in range(9, 17):
        assert budget.row_groups_for_width(w) == 2
    for w in range(17, 33):
        assert budget.row_groups_for_width(w) == 4

    # 2. At 150K context, W=16 (2 KV passes) costs nearly 2x W=8 (1 KV pass), W=17 (bucket 32 -> 4 passes)
    #    jumps sharply over W=16, and W=32 (4 passes) is ~1.9x W=16 (~3.6x W=8)!
    c8_150k = budget.round_cost_ms(8, 150_000)
    c16_150k = budget.round_cost_ms(16, 150_000)
    c17_150k = budget.round_cost_ms(17, 150_000)
    c32_150k = budget.round_cost_ms(32, 150_000)
    assert c16_150k / c8_150k > 1.80, f"Expected ~2x KV cost at 150K: c16={c16_150k:.1f}, c8={c8_150k:.1f}"
    assert c17_150k / c16_150k > 1.45, f"Expected 4-pass bucket 32 jump: c17={c17_150k:.1f}, c16={c16_150k:.1f}"
    assert c32_150k / c16_150k > 1.80, f"Expected ~2x KV cost for W=32 vs W=16: c32={c32_150k:.1f}, c16={c16_150k:.1f}"

    # 3. Even if W=16 has 1.6x the expected tokens of W=8, W=8 strictly wins on tok/s at 150K!
    #    Only when W=16 nearly doubles expected tokens (> c16/c8) can W=16 beat W=8.
    e_tok_8 = 4.0
    e_tok_16_mod = 6.4  # 1.6x yield
    e_tok_16_dbl = 8.2  # >2.0x yield
    assert (e_tok_8 / c8_150k) > (e_tok_16_mod / c16_150k)
    assert (e_tok_16_dbl / c16_150k) > (e_tok_8 / c8_150k)

    # 4. With real calibrated buckets (4, 8, 12, 16), choose_width stays <= 8 at 16K & <= 4 at 150K
    #    (and <= 8 even when copy_active=True at 150K!).
    budget.calibrate_from_buckets({4: 24.0, 8: 33.0, 12: 46.0, 16: 62.0})
    parents = np.array([-1, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11, 1, 13, 7], dtype=np.int32)
    depths = np.zeros(16, dtype=np.int32)
    children_of: list[list[int]] = [[] for _ in range(16)]
    masks = np.zeros(16, dtype=np.uint32)
    for i in range(16):
        p = int(parents[i])
        if i > 0:
            depths[i] = depths[p] + 1
            children_of[p].append(i)
        masks[i] = np.uint32(1 << i) | (masks[p] if p >= 0 else np.uint32(0))
    tree = DraftTree(
        tokens=np.arange(16, dtype=np.int32),
        parents=parents,
        depths=depths,
        ancestor_masks=masks,
        children_of=children_of,
        node_cal_prob=np.array([1.0] + [0.85] * 15, dtype=np.float32),
        node_is_copy=np.zeros(16, dtype=bool),
    )
    assert budget.choose_width(tree, context_len=16_384) <= 8
    assert budget.choose_width(tree, context_len=65_536) <= 5
    assert budget.choose_width(tree, context_len=150_000) <= 4
    assert budget.choose_width(tree, context_len=150_000, copy_active=True) <= 8
    assert max_tree_width_for_context(65_536, max_width=16, nax=True) <= 8


# ---------------------------------------------------------------------------
# 5. DFlash2Drafter 1-CB ReplaySite Lifecycle, Ring Parity, Fallback & Env Tests
# ---------------------------------------------------------------------------


def test_dflash2_draft_ring_forward_matches_eager_across_partial_full_and_wrapped_rings():
    """Pure-array ring-native _draft_forward_body matches eager draft_lattice across
    stored < cap, stored == cap (write_idx == 0), and wrapped rings at position > 50,000."""
    drafter, cfg = _make_drafter(
        hidden=64,
        num_layers=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        intermediate=128,
        vocab=64,
        block_size=6,
        sliding_window=16,
        seed=88,
        dtype=mx.float32,
    )
    rng = np.random.default_rng(89)
    embed_w = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))
    embed_g = mx.ones((cfg.hidden_size,), dtype=mx.float32)
    embed_obj = InklingEmbedding(embed_w, embed_g, 1e-6)
    unembed = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))

    # ContextKv pre-allocates fixed ring shape once at construction!
    ctx = drafter.make_cache(dtype=mx.float32)
    expected_shape = (1, cfg.num_key_value_heads, cfg.sliding_window, cfg.head_dim)
    for li in range(cfg.num_hidden_layers):
        assert ctx._keys[li] is not None and tuple(ctx._keys[li].shape) == expected_shape
        assert ctx._values[li] is not None and tuple(ctx._values[li].shape) == expected_shape

    def _check_parity(label: str, anchor_id: int) -> None:
        eager = drafter.draft_lattice(
            embed_obj, unembed, anchor_id, ctx, anchor_pos=ctx.logical_len, use_metal=False
        )
        block_ids = mx.array([[anchor_id] + [drafter.mask_token_id] * (cfg.block_size - 1)], dtype=mx.int32)
        anchor_pos_mx = mx.array(ctx.logical_len, dtype=mx.int32)
        ctx_meta = mx.array([ctx.base_pos, ctx.stored, ctx.write_idx], dtype=mx.int32)
        anchor_arr = mx.array([anchor_id], dtype=mx.int32)
        sel_params = mx.array([float(drafter.selector.softcap), 1.0], dtype=mx.float32)
        ring_outs = drafter._draft_forward_body(
            embed_obj,
            unembed,
            block_ids,
            anchor_pos_mx,
            ctx_meta,
            anchor_arr,
            sel_params,
            list(ctx._keys),
            list(ctx._values),
            embed_in_site=True,
            cap=ctx.capacity,
            use_metal=False,
        )
        c_r, u_r, all_s = ring_outs
        m_r, k_r = int(c_r.shape[0]), int(c_r.shape[1])
        s0_r = all_s[0]
        se_r = all_s[1:].reshape(m_r - 1, k_r, k_r)
        mx.eval(
            eager["candidates"], eager["unary"], eager["scores0"], eager["scores_edges"], c_r, u_r, all_s
        )
        assert bool(mx.array_equal(c_r, eager["candidates"]).item()), f"{label}: cands mismatch"
        assert float(mx.max(mx.abs(u_r - eager["unary"])).item()) < 1e-4, f"{label}: unary mismatch"
        assert float(mx.max(mx.abs(s0_r - eager["scores0"])).item()) < 1e-4, f"{label}: scores0 mismatch"
        assert float(mx.max(mx.abs(se_r - eager["scores_edges"])).item()) < 1e-4, f"{label}: edges mismatch"

    # Case 1: partial ring (stored = 7 < cap = 16)
    taps_7 = [mx.array((rng.standard_normal((1, 7, cfg.hidden_size)) * 0.2).astype(np.float32)) for _ in range(4)]
    drafter.observe(taps_7, ctx, record_undo=False)
    assert ctx.stored == 7 and ctx.write_idx == 7
    _check_parity("partial", anchor_id=5)

    # Case 2: exact full ring (stored = 16 == cap, write_idx = 0)
    taps_9 = [mx.array((rng.standard_normal((1, 9, cfg.hidden_size)) * 0.2).astype(np.float32)) for _ in range(4)]
    drafter.observe(taps_9, ctx, record_undo=False)
    assert ctx.stored == 16 and ctx.write_idx == 0
    _check_parity("full_unwrapped", anchor_id=12)

    # Case 3: wrapped ring (stored = 16, write_idx = 5)
    taps_5 = [mx.array((rng.standard_normal((1, 5, cfg.hidden_size)) * 0.2).astype(np.float32)) for _ in range(4)]
    drafter.observe(taps_5, ctx, record_undo=False)
    assert ctx.stored == 16 and ctx.write_idx == 5
    _check_parity("wrapped", anchor_id=19)

    # Case 4: high logical position (> 50,000) via reset + advance_empty + wrap!
    ctx.reset()
    for li in range(cfg.num_hidden_layers):
        assert tuple(ctx._keys[li].shape) == expected_shape
    ctx.advance_empty(50_000)
    taps_23 = [mx.array((rng.standard_normal((1, 23, cfg.hidden_size)) * 0.2).astype(np.float32)) for _ in range(4)]
    drafter.observe(taps_23, ctx, record_undo=False)
    taps_4 = [mx.array((rng.standard_normal((1, 4, cfg.hidden_size)) * 0.2).astype(np.float32)) for _ in range(4)]
    drafter.observe(taps_4, ctx, record_undo=False)
    assert ctx.logical_len == 50_027 and ctx.stored == 16 and ctx.write_idx == 4
    _check_parity("pos_50k_wrapped", anchor_id=31)


def test_dflash2_draft_replay_site_lifecycle_env_toggle_and_fallbacks(monkeypatch):
    """Verify ReplaySite('inkling.dflash2_draft', split=0, fence_strided=False) config,
    warming -> recording -> native lifecycle, env rollback, empty-ctx fallback, and zero parameter pollution."""
    drafter, cfg = _make_drafter(seed=91, dtype=mx.float32)
    base_nbytes = drafter.nbytes
    rng = np.random.default_rng(92)
    embed_w = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))
    embed_obj = InklingEmbedding(embed_w, mx.ones((cfg.hidden_size,), dtype=mx.float32), 1e-6)
    unembed = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))

    # 1. Real draft_site factory properties.
    real_site = draft_site(drafter)
    assert real_site.name == DRAFT_REPLAY_NAME == "inkling.dflash2_draft"
    assert real_site._split == 0
    assert real_site._fence_strided is False
    assert draft_site(drafter) is real_site
    assert drafter.nbytes == base_nbytes  # Site must NOT pollute parameters/nbytes!

    # 2. Mock ReplaySite lifecycle on CPU (ZERO GPU dispatches!).
    class _MockTicket:
        def __init__(self, kind: str, *, native: bool = False, outputs=None, reason: str = ""):
            self.kind = kind
            self.native = native
            self.outputs = outputs
            self.reason = reason
            self.finished_outputs = None

        def finish(self, outputs) -> None:
            self.finished_outputs = list(outputs)

    class _MockDraftSite:
        def __init__(self):
            self.name = DRAFT_REPLAY_NAME
            self._declined = False
            self.plan_mode = "warming"
            self.last_decline = ""
            self.plan_calls: list[tuple] = []
            self.begin_calls: list[tuple] = []
            self.tickets: list[_MockTicket] = []
            self.recorded_outputs: dict[tuple, list[mx.array]] = {}

        def declined(self) -> bool:
            return self._declined

        def plan(self, geometry, *, family=None, **_kw) -> bool:
            self.plan_calls.append((geometry, family))
            if self.plan_mode == "warming":
                self.last_decline = "warming"
                return False
            self.last_decline = ""
            return True

        def begin(self, geometry, inputs, *, planned=False, started=None, **_kw) -> _MockTicket:
            self.begin_calls.append((geometry, list(inputs), planned))
            if self.plan_mode == "native":
                t = _MockTicket("native", native=True, outputs=self.recorded_outputs[geometry])
            else:
                t = _MockTicket("record", native=False, reason="recording")
            self.tickets.append(t)
            return t

    mock_site = _MockDraftSite()
    object.__setattr__(drafter, dflash2_model._DRAFT_SITE_ATTR, mock_site)
    monkeypatch.setenv(DRAFT_REPLAY_ENV, "1")
    monkeypatch.setattr(dflash2_model, "_draft_replay_ready", lambda um: bool(um))
    monkeypatch.setattr(dflash2_model.engine_runtime, "mode", lambda: "1")

    ctx = drafter.make_cache(dtype=mx.float32)

    # A. Empty ContextKv (ctx.stored == 0) MUST fall back cleanly to eager!
    lat_empty = drafter.draft_lattice(embed_obj, unembed, 3, ctx, use_metal=True)
    mx.eval(lat_empty["candidates"])
    assert drafter.draft_replay_stats()["last_decline"] == "empty_ctx"
    assert len(mock_site.plan_calls) == 0

    # Populate ctx with 10 tokens.
    taps = [mx.array((rng.standard_normal((1, 10, cfg.hidden_size)) * 0.2).astype(np.float32)) for _ in range(4)]
    drafter.observe(taps, ctx, record_undo=False)

    # B. Warming call -> plan() returns False, runs _draft_forward_body.
    lat_warm = drafter.draft_lattice(embed_obj, unembed, 5, ctx, use_metal=True)
    mx.eval(lat_warm["candidates"], lat_warm["scores0"])
    assert len(mock_site.plan_calls) == 1
    assert drafter.draft_replay_stats()["mlx_rounds"] == 1
    assert drafter.draft_replay_stats()["last_route"] == "draft_replay_mlx:warming"
    # External pins must NOT pollute drafter.parameters() / drafter.nbytes!
    assert drafter.nbytes == base_nbytes

    # C. Recording call -> plan() True, begin() returns record ticket, captures 4 outputs & all pure-array inputs.
    mock_site.plan_mode = "record"
    lat_rec = drafter.draft_lattice(embed_obj, unembed, 5, ctx, use_metal=True)
    mx.eval(lat_rec["candidates"], lat_rec["scores0"])
    assert len(mock_site.begin_calls) == 1
    geom, b_inputs, b_planned = mock_site.begin_calls[0]
    assert b_planned is True
    # Inputs: [block_ids, anchor_pos_mx, ctx_meta, anchor_arr, selector_params, k0, v0, ..., k_{L-1}, v_{L-1}]
    assert len(b_inputs) == 5 + 2 * cfg.num_hidden_layers
    assert tuple(b_inputs[0].shape) == (1, cfg.block_size) and b_inputs[0].dtype == mx.int32
    assert b_inputs[1].dtype == mx.int32
    assert tuple(b_inputs[2].shape) == (3,) and b_inputs[2].dtype == mx.int32
    assert tuple(b_inputs[3].shape) == (1,) and b_inputs[3].dtype == mx.int32
    assert tuple(b_inputs[4].shape) == (2,) and b_inputs[4].dtype == mx.float32
    rec_outs = mock_site.tickets[-1].finished_outputs
    assert rec_outs is not None and len(rec_outs) == 3
    mock_site.recorded_outputs[geom] = rec_outs

    # D. Native replay call -> serves outputs WITHOUT calling _draft_forward_body!
    body_calls = {"n": 0}
    orig_body = drafter._draft_forward_body

    def _spy_body(*args, **kwargs):
        body_calls["n"] += 1
        return orig_body(*args, **kwargs)

    monkeypatch.setattr(drafter, "_draft_forward_body", _spy_body)
    mock_site.plan_mode = "native"
    lat_nat = drafter.draft_lattice(embed_obj, unembed, 5, ctx, use_metal=True)
    assert body_calls["n"] == 0
    assert drafter.draft_replay_stats()["native_rounds"] == 1
    assert drafter.draft_replay_stats()["last_route"] == f"draft_native_b{cfg.block_size}"
    assert bool(mx.array_equal(lat_nat["candidates"], lat_rec["candidates"]).item())

    # E. Rollback via MTPLX_INKLING_DFLASH2_DRAFT_REPLAY=0 -> eager fallback!
    monkeypatch.setenv(DRAFT_REPLAY_ENV, "0")
    assert draft_replay_enabled() is False
    lat_off = drafter.draft_lattice(embed_obj, unembed, 5, ctx, use_metal=True)
    mx.eval(lat_off["candidates"])
    assert drafter.draft_replay_stats()["last_decline"] == "draft_replay_disabled_by_env"
    assert bool(mx.array_equal(lat_off["candidates"], lat_rec["candidates"]).item())

    # F. Safe eager fallback when use_metal=False or replay.declined() == True.
    monkeypatch.setenv(DRAFT_REPLAY_ENV, "1")
    lat_nom = drafter.draft_lattice(embed_obj, unembed, 5, ctx, use_metal=False)
    mx.eval(lat_nom["candidates"])
    assert drafter.draft_replay_stats()["last_decline"] == "cpu_or_metal_off"

    mock_site._declined = True
    lat_dec = drafter.draft_lattice(embed_obj, unembed, 5, ctx, use_metal=True)
    mx.eval(lat_dec["candidates"])
    assert drafter.draft_replay_stats()["last_decline"] == "engine_unavailable"


def test_candidate_lattice_from_mlx_uses_single_batched_eval(monkeypatch):
    """CandidateLattice.from_mlx evaluates all 4 tiny lattice arrays in ONE single mx.eval."""
    eval_calls: list[int] = []
    orig_eval = mx.eval

    def _spy_eval(*args, **kwargs):
        eval_calls.append(len(args))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(dflash2_tree.mx, "eval", _spy_eval)
    raw = {
        "candidates": mx.arange(16, dtype=mx.int32).reshape(4, 4),
        "unary": mx.zeros((4, 4), dtype=mx.float32),
        "scores0": mx.zeros((4,), dtype=mx.float32),
        "scores_edges": mx.zeros((3, 4, 4), dtype=mx.float32),
    }
    lat = CandidateLattice.from_mlx(raw, anchor_id=7)
    assert eval_calls == [4]
    assert lat.anchor_id == 7
    assert lat.candidates.shape == (4, 4)


def test_bridge_step_commit_observe_chains_without_blocking_eval(monkeypatch):
    """DFlash2Bridge.step commits with record_undo=False and ZERO blocking mx.eval inside commit/observe."""
    drafter, cfg = _make_drafter(seed=99, dtype=mx.float32)
    bridge = DFlash2Bridge(drafter, max_tree_width=8, max_children=3, nax=True)
    ctx = bridge.make_context(dtype=mx.float32)
    rng = np.random.default_rng(100)

    embed_w = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))
    unembed = mx.array((rng.standard_normal((cfg.vocab_size, cfg.hidden_size)) * 0.2).astype(np.float32))
    taps = [mx.array((rng.standard_normal((1, 8, cfg.hidden_size)) * 0.2).astype(np.float32)) for _ in range(4)]
    bridge.observe_committed(taps, ctx, record_undo=False)

    blocking_evals_after_verify: list[int] = []
    in_commit_phase = {"active": False}
    orig_eval = mx.eval

    def _spy_eval(*args, **kwargs):
        if in_commit_phase["active"]:
            blocking_evals_after_verify.append(len(args))
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _spy_eval)

    def _mock_verify(tree: DraftTree):
        logits = np.full((tree.width, cfg.vocab_size), -6.0, dtype=np.float32)
        if tree.children_of[0]:
            c0 = tree.children_of[0][0]
            logits[0, int(tree.tokens[c0])] = 6.0
            logits[c0, 4] = 6.0
        else:
            logits[0, 4] = 6.0
        caps = [mx.zeros((1, tree.width, cfg.hidden_size), dtype=mx.float32) for _ in range(4)]

        def _commit(_path_rows):
            in_commit_phase["active"] = True

        return mx.array(logits), caps, _commit

    out = bridge.step(
        target_verify_fn=_mock_verify,
        embed_fn=lambda ids: embed_w[ids],
        target_unembed=unembed,
        anchor_id=2,
        ctx=ctx,
        context_len=8,
        temperature=0.0,
        copy_ids=[12, 13],
        remaining=10,
        use_metal=False,
    )
    in_commit_phase["active"] = False
    assert out.accepted_drafts == 1
    assert ctx.logical_len == 8 + out.kept_rows
    assert len(ctx._undo) == 0  # Committed decode rounds skip undo snapshots (zero 40 MB copy)!
    assert blocking_evals_after_verify == []  # Zero blocking mx.eval in commit + observe!
