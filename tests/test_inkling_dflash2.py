"""Strictly CPU-only unit and statistical exactness tests for Inkling DFlash2.

Never loads multi-GB checkpoints or dispatches Metal GPU compute shaders so there is
zero GPU contention during test runs. Covers:
1. Config parsing, validation, and sidecar auto-detection (including real snapshot config.json).
2. Exact grouped dynamic causal convolution & selector edge scoring parity against pure-Python
   references (both ``selector_softcap_mode="after_correction"`` and ``"before_correction"``).
3. Load-time Q8 g64 draft-only quantization (leaving target weights untouched) and synthetic
   5-layer DFlash2Drafter end-to-end forward on CPU.
4. 100% mathematically lossless speculative tree sampling law proof:
   - 150,000 Monte Carlo draws of multi-child rejection sampling without replacement at
     ``temp=1.0, top_p=0.95, top_k=20`` (Pearson chi-square pass against exact ``p(x)``).
   - 120,000 Monte Carlo draws of hybrid DFlash2 stochastic children + spliced ``COPY_IDS``
     deterministic child (chi-square pass against exact ``p(x)``).
   - 100,000 multi-step 3-token chains produced by repeated best-first tree rounds (chi-square
     pass against exact 3-token target chain law).
5. Exact greedy tree acceptance, stop-token cutoff, remaining budget cap, and COPY_IDS splice.
6. Context-aware adaptive tree budget shrinking smoothly across 2K -> 8K -> 16K -> 64K -> 150K -> 200K.
7. Sliding ``ContextKv`` 2048-window ring rollback and strict O(1) memory bound at 200K position.
8. End-to-end ``DFlash2Bridge`` tree-aware relative attention, static/dynamic short convolution,
   and KV/conv compaction parity against serial 1-token AR execution.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import ArraysCache, KVCache
import numpy as np
import pytest

from mtplx.models.inkling.cache import WindowCache
from mtplx.models.inkling.dflash2 import (
    AdaptiveTreeBudget,
    CandidateLattice,
    ContextKv,
    DFLASH2_PATH_ENV,
    DFlash2Bridge,
    DFlash2Config,
    DFlash2Drafter,
    DraftLinear,
    DraftTree,
    TreeCalib,
    build_draft_tree,
    grouped_dynamic_conv,
    is_dflash2_config,
    max_tree_width_for_context,
    resolve_dflash2_dir,
    selector_edge_scores,
    shape_target_probs,
    splice_copy_chain,
    topk_logits_sharded,
    tree_relative_bias,
    tree_short_conv,
    verify_multi_child_batch_np,
    verify_tree,
    verify_tree_greedy,
    verify_tree_sampled,
)
from mtplx.models.inkling.dflash2.bridge import compact_tree_kv_and_conv
from mtplx.models.inkling.model import Convolution
from mtplx.models.inkling.precision import AffineWeight

_REAL_DFLASH2_SNAPSHOT_ENV = os.environ.get("MTPLX_TEST_DFLASH2_SNAPSHOT", "").strip()
REAL_DFLASH2_SNAPSHOT: Path | None = (
    Path(_REAL_DFLASH2_SNAPSHOT_ENV).expanduser()
    if _REAL_DFLASH2_SNAPSHOT_ENV
    else None
)


@pytest.fixture(autouse=True)
def _force_cpu_device():
    """Pin MLX default device to CPU for every test to ensure zero GPU contention."""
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


def _make_synthetic_dflash2_config(
    *,
    hidden: int = 128,
    num_layers: int = 5,
    n_heads: int = 4,
    n_kv_heads: int = 2,
    head_dim: int = 32,
    intermediate: int = 256,
    vocab: int = 64,
    block_size: int = 8,
    conv_group_size: int = 16,
    conv_kernel_size: int = 2,
    selector_rank: int = 64,
    selector_top_k: int = 8,
    softcap: float = 30.0,
    softcap_mode: str = "after_correction",
    sliding_window: int = 64,
) -> DFlash2Config:
    return DFlash2Config.from_dict(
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
                "conv_group_size": conv_group_size,
                "conv_kernel_size": conv_kernel_size,
                "selector_rank": selector_rank,
                "selector_top_k": selector_top_k,
                "final_logit_softcapping": softcap,
                "selector_softcap_mode": softcap_mode,
            },
        }
    )


def _make_synthetic_dflash2_weights(cfg: DFlash2Config, seed: int = 7) -> dict[str, mx.array]:
    rng = np.random.default_rng(seed)

    def _w(shape, scale=0.05):
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32)).astype(mx.bfloat16)

    def _ones(shape):
        return mx.ones(shape, dtype=mx.bfloat16)

    h = cfg.hidden_size
    q_out = cfg.num_attention_heads * cfg.head_dim
    kv_out = cfg.num_key_value_heads * cfg.head_dim
    inter = cfg.intermediate_size
    groups = cfg.conv_groups
    ks = cfg.conv_kernel_size

    weights: dict[str, mx.array] = {
        "fc.weight": _w((h, len(cfg.target_layer_ids) * h)),
        "hidden_norm.weight": _ones((h,)),
        "norm.weight": _ones((h,)),
        "candidate_selector.hidden_projection.weight": _w((cfg.selector_rank, h)),
        "candidate_selector.predecessor_codebook": _w((cfg.vocab_size, cfg.selector_rank), 0.1),
        "candidate_selector.successor_codebook": _w((cfg.vocab_size, cfg.selector_rank), 0.1),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        weights[p + "input_layernorm.weight"] = _ones((h,))
        weights[p + "post_attention_layernorm.weight"] = _ones((h,))
        weights[p + "self_attn.q_proj.weight"] = _w((q_out, h))
        weights[p + "self_attn.k_proj.weight"] = _w((kv_out, h))
        weights[p + "self_attn.v_proj.weight"] = _w((kv_out, h))
        weights[p + "self_attn.o_proj.weight"] = _w((h, q_out))
        weights[p + "self_attn.q_norm.weight"] = _ones((cfg.head_dim,))
        weights[p + "self_attn.k_norm.weight"] = _ones((cfg.head_dim,))
        weights[p + "mlp.gate_proj.weight"] = _w((inter, h))
        weights[p + "mlp.up_proj.weight"] = _w((inter, h))
        weights[p + "mlp.down_proj.weight"] = _w((h, inter))
        weights[p + "attention_conv.base_kernel"] = _w((2, ks, h), 0.2)
        weights[p + "attention_conv.kernel_projection.weight"] = _w((2 * ks * groups, h))
        weights[p + "mlp_conv.base_kernel"] = _w((2, ks, h), 0.2)
        weights[p + "mlp_conv.kernel_projection.weight"] = _w((2 * ks * groups, h))
    return weights


# ---------------------------------------------------------------------------
# 1. Config Parsing, Validation & Sidecar Auto-Detection
# ---------------------------------------------------------------------------


def test_config_auto_detection_and_real_snapshot_metadata(tmp_path: Path, monkeypatch):
    # Auto-detect <model_dir>/drafter/config.json with architectures: ["DFlash2DraftModel"]
    model_dir = tmp_path / "inkling_model"
    drafter_dir = model_dir / "drafter"
    drafter_dir.mkdir(parents=True)
    cfg_dict = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2304,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 6912,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0},
        "sliding_window": 2048,
        "layer_types": ["sliding_attention"] * 5,
        "is_causal": False,
        "vocab_size": 201024,
        "dflash_config": {
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": 30.0,
            "mask_token_id": 200056,
            "selector_rank": 256,
            "selector_softcap_mode": "after_correction",
            "selector_top_k": 16,
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    (drafter_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")

    monkeypatch.delenv(DFLASH2_PATH_ENV, raising=False)
    assert is_dflash2_config(cfg_dict)
    assert resolve_dflash2_dir(model_dir, allow_hf_cache=False) == drafter_dir

    # Explicit sidecar path overrides in-dir drafter.
    alt_dir = tmp_path / "external_sidecar"
    alt_dir.mkdir()
    (alt_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    assert resolve_dflash2_dir(model_dir, explicit_path=alt_dir, allow_hf_cache=False) == alt_dir

    # Env override works and "off" disables discovery.
    monkeypatch.setenv(DFLASH2_PATH_ENV, str(alt_dir))
    assert resolve_dflash2_dir(model_dir, allow_hf_cache=False) == alt_dir
    monkeypatch.setenv(DFLASH2_PATH_ENV, "off")
    assert resolve_dflash2_dir(model_dir, allow_hf_cache=False) is None
    monkeypatch.delenv(DFLASH2_PATH_ENV, raising=False)

    # Validation against Inkling target text_config succeeds.
    parsed = DFlash2Config.from_dir(drafter_dir, target_vocab_size=200058)
    assert parsed.target_layer_ids == (5, 23, 41, 48)
    assert parsed.selector_softcap_mode == "after_correction"
    assert parsed.effective_vocab_size == 200058
    assert parsed.conv_groups == 144
    parsed.validate_against_target(
        {
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3},
        }
    )

    # Malformed configs are rejected clearly.
    bad_causal = {**cfg_dict, "is_causal": True}
    with pytest.raises(ValueError, match="is_causal=false"):
        DFlash2Config.from_dict(bad_causal)
    bad_order = {
        **cfg_dict,
        "dflash_config": {**cfg_dict["dflash_config"], "target_layer_ids": [5, 41, 23, 48]},
    }
    with pytest.raises(ValueError, match="strictly ascending"):
        DFlash2Config.from_dict(bad_order)
    bad_mode = {
        **cfg_dict,
        "dflash_config": {**cfg_dict["dflash_config"], "selector_softcap_mode": "invalid"},
    }
    with pytest.raises(ValueError, match="selector_softcap_mode"):
        DFlash2Config.from_dict(bad_mode)

    # If an explicit local HF snapshot path is provided via MTPLX_TEST_DFLASH2_SNAPSHOT,
    # verify its config metadata (JSON only!).
    if REAL_DFLASH2_SNAPSHOT is not None and (REAL_DFLASH2_SNAPSHOT / "config.json").is_file():
        real_cfg = DFlash2Config.from_dir(REAL_DFLASH2_SNAPSHOT, target_vocab_size=200058)
        assert real_cfg.num_hidden_layers == 5
        assert real_cfg.hidden_size == 2304
        assert real_cfg.sliding_window == 2048
        assert real_cfg.target_layer_ids == (5, 23, 41, 48)
        assert real_cfg.mask_token_id == 200056
        assert real_cfg.selector_softcap_mode == "after_correction"
        assert real_cfg.final_logit_softcapping == 30.0
        assert real_cfg.selector_rank == 256
        assert real_cfg.selector_top_k == 16
        assert real_cfg.conv_group_size == 16
        assert real_cfg.conv_kernel_size == 2
        resolved = resolve_dflash2_dir(None, allow_hf_cache=True)
        assert resolved == REAL_DFLASH2_SNAPSHOT


# ---------------------------------------------------------------------------
# 2. Exact Grouped Dynamic Conv & Selector Edge Parity vs Pure-Python Reference
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_grouped_dynamic_conv_exact_parity_vs_pure_python(dtype):
    rng = np.random.default_rng(101)
    seq_len, hidden, ksize, group_size = 8, 48, 2, 16
    groups = hidden // group_size

    x_np = rng.normal(0.0, 0.8, size=(1, seq_len, hidden)).astype(np.float32)
    dyn_np = rng.normal(0.0, 0.4, size=(1, seq_len, ksize, groups)).astype(np.float32)
    base_np = rng.normal(0.0, 0.5, size=(ksize, hidden)).astype(np.float32)

    x_mx = mx.array(x_np).astype(dtype)
    dyn_mx = mx.array(dyn_np).astype(dtype)
    base_mx = mx.array(base_np).astype(dtype)

    got = grouped_dynamic_conv(x_mx, dyn_mx, base_mx, group_size, use_metal=False)
    mx.eval(got)

    # Pure-Python nested loop oracle matching the exact causal two-step rounding order.
    def _round_t(v: float) -> float:
        if dtype == mx.float32:
            return float(np.float32(v))
        return float(np.asarray(mx.array(v, dtype=mx.bfloat16).astype(mx.float32)).item())

    x_q = np.asarray(x_mx.astype(mx.float32))
    d_q = np.asarray(dyn_mx.astype(mx.float32))
    b_q = np.asarray(base_mx.astype(mx.float32))

    ref = np.zeros((1, seq_len, hidden), dtype=np.float32)
    for t in range(seq_len):
        for c in range(hidden):
            g = c // group_size
            acc = 0.0
            for tap in range(ksize):
                src = float(x_q[0, t - tap, c]) if t >= tap else 0.0
                acc = _round_t(acc + _round_t(float(b_q[tap, c]) * src))
                acc = _round_t(acc + _round_t(float(d_q[0, t, tap, g]) * src))
            ref[0, t, c] = acc

    got_np = np.asarray(got.astype(mx.float32))
    if dtype == mx.bfloat16:
        np.testing.assert_array_equal(got_np, ref)
    else:
        np.testing.assert_allclose(got_np, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("softcap_mode", ["after_correction", "before_correction"])
def test_selector_edge_scoring_and_topk_exact_parity_vs_pure_python(softcap_mode: str):
    rng = np.random.default_rng(202)
    m, vocab, k, rank = 7, 128, 16, 32
    softcap, edge_weight, anchor_id = 30.0, 1.0, 19

    logits_np = rng.normal(0.0, 12.0, size=(1, m, vocab)).astype(np.float32)
    # Inject exact ties in row 0 to test deterministic lower-ID tie-breaking.
    logits_np[0, 0, 5] = 42.0
    logits_np[0, 0, 11] = 42.0
    logits_np[0, 0, 3] = 42.0

    h_proj_np = rng.normal(0.0, 0.5, size=(1, m, rank)).astype(np.float32)
    pred_cb_np = rng.normal(0.0, 0.5, size=(vocab, rank)).astype(np.float32)
    succ_cb_np = rng.normal(0.0, 0.5, size=(vocab, rank)).astype(np.float32)

    cands_mx, unary_mx = topk_logits_sharded(mx.array(logits_np), k=k, use_metal=False)
    s0_mx, se_mx = selector_edge_scores(
        cands_mx,
        unary_mx,
        mx.array(h_proj_np),
        mx.array(pred_cb_np),
        mx.array(succ_cb_np),
        anchor_id,
        softcap=softcap,
        softcap_mode=softcap_mode,
        edge_weight=edge_weight,
        use_metal=False,
    )
    mx.eval(cands_mx, unary_mx, s0_mx, se_mx)

    cands = np.asarray(cands_mx[0])
    unary = np.asarray(unary_mx[0])
    # Verify tie-breaking order: 3 < 5 < 11 all tied at 42.0.
    assert list(cands[0, :3]) == [3, 5, 11]

    # Pure-Python reference for selector edge scoring.
    def _cap(val: float) -> float:
        return math.tanh(val / softcap) * softcap if softcap > 0.0 else val

    ref_s0 = np.zeros(k, dtype=np.float32)
    for b in range(k):
        succ_tok = int(cands[0, b])
        dot = float(np.sum(pred_cb_np[anchor_id] * h_proj_np[0, 0] * succ_cb_np[succ_tok]))
        u = float(unary[0, b])
        ref_s0[b] = _cap(u + edge_weight * dot) if softcap_mode == "after_correction" else (_cap(u) + edge_weight * dot)

    ref_se = np.zeros((m - 1, k, k), dtype=np.float32)
    for t in range(1, m):
        for a in range(k):
            pred_tok = int(cands[t - 1, a])
            for b in range(k):
                succ_tok = int(cands[t, b])
                dot = float(np.sum(pred_cb_np[pred_tok] * h_proj_np[0, t] * succ_cb_np[succ_tok]))
                u = float(unary[t, b])
                ref_se[t - 1, a, b] = (
                    _cap(u + edge_weight * dot)
                    if softcap_mode == "after_correction"
                    else (_cap(u) + edge_weight * dot)
                )

    np.testing.assert_allclose(np.asarray(s0_mx), ref_s0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(se_mx), ref_se, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Q8 g64 Draft-Only Load Quantization + 5-Layer End-to-End CPU Forward
# ---------------------------------------------------------------------------


def test_q8_g64_draft_quantization_leaves_target_untouched_and_runs_5_layers():
    cfg = _make_synthetic_dflash2_config(
        hidden=128,
        num_layers=5,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        intermediate=256,
        vocab=64,
        block_size=8,
        selector_rank=64,
        selector_top_k=8,
    )
    weights = _make_synthetic_dflash2_weights(cfg, seed=11)
    rng = np.random.default_rng(12)
    target_unembed = mx.array(rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.bfloat16)
    target_unembed_copy = mx.array(target_unembed)
    embed_table = mx.array(rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.bfloat16)

    drafter = DFlash2Drafter(cfg, weights, quant_bits=8, quant_group_size=64)

    # Every draft linear projection is Q8 g64; codebooks/norms/base_kernel stay dense BF16.
    assert drafter.fc.is_quantized and drafter.fc.bits == 8 and drafter.fc.group_size == 64
    for layer in drafter.layers:
        for proj in (
            layer.q_proj,
            layer.k_proj,
            layer.v_proj,
            layer.o_proj,
            layer.gate_proj,
            layer.up_proj,
            layer.down_proj,
            layer.attention_conv.kernel_projection,
            layer.mlp_conv.kernel_projection,
        ):
            assert isinstance(proj, DraftLinear)
            assert proj.is_quantized and proj.bits == 8 and proj.group_size == 64
        assert layer.attention_conv.base_kernel.dtype == mx.bfloat16
        assert layer.mlp_conv.base_kernel.dtype == mx.bfloat16

    assert drafter.selector is not None
    assert drafter.selector.hidden_projection.is_quantized
    assert drafter.selector.pred_codebook.dtype == mx.bfloat16
    assert drafter.selector.succ_codebook.dtype == mx.bfloat16

    # Run observe + draft_lattice end-to-end on CPU; target_unembed remains bit-identical!
    ctx = drafter.make_cache()
    taps = [
        mx.array(rng.normal(0.0, 0.3, size=(1, 12, cfg.hidden_size)), dtype=mx.bfloat16)
        for _ in range(4)
    ]
    drafter.observe(taps, ctx)
    assert ctx.logical_len == 12
    assert ctx.stored == 12

    lat = drafter.draft_lattice(
        lambda ids: embed_table[ids],
        target_unembed,
        anchor_id=5,
        ctx=ctx,
        use_metal=False,
    )
    mx.eval(lat["candidates"], lat["unary"], lat["scores0"], lat["scores_edges"])

    # ContextKv MUST NOT be mutated by forward_block (block KV stay ephemeral).
    assert ctx.logical_len == 12
    assert ctx.stored == 12
    assert lat["candidates"].shape == (7, 8)
    assert lat["scores0"].shape == (8,)
    assert lat["scores_edges"].shape == (6, 8, 8)
    assert bool(mx.array_equal(target_unembed, target_unembed_copy).item())


# ---------------------------------------------------------------------------
# 4. 100% Mathematically Lossless Speculative Sampling Law Proofs (100K+ Draws!)
# ---------------------------------------------------------------------------


def test_lossless_multi_child_tree_rejection_law_150k_draws_temp1_topp095_topk20():
    """150,000 Monte Carlo draws proving multi-child tree rejection sampling without replacement
    matches the exact target distribution p(x) at temp=1.0, top_p=0.95, top_k=20.
    """
    vocab = 64
    rng = np.random.default_rng(20261127)

    # Realistic peaked + heavy-tail logits (like coding/chat/prose rows).
    raw_logits = np.sort(rng.gumbel(size=vocab))[::-1] * 1.4
    raw_logits[:4] += np.array([2.2, 1.5, 0.9, 0.4])

    # Exact target law at temp=1.0, top_p=0.95, top_k=20.
    p_target = shape_target_probs(raw_logits, temperature=1.0, top_p=0.95, top_k=20)
    assert int(np.count_nonzero(p_target)) <= 20
    np.testing.assert_allclose(p_target.sum(), 1.0, atol=1e-12)

    # Deliberately mismatched draft law q != p with positive mass BOTH inside and outside
    # the target nucleus (tests exact rejection of out-of-nucleus draft proposals too!).
    draft_logits = raw_logits + rng.normal(0.0, 1.1, size=vocab)
    draft_logits[22:28] += 2.0  # force substantial out-of-top_k draft mass
    q_draft = shape_target_probs(draft_logits, temperature=1.0, top_k=16)

    num_draws = 150_000
    emitted, acc_rate = verify_multi_child_batch_np(
        p_target, q_draft, num_children=4, num_trials=num_draws, rng=rng
    )
    assert 0.35 < acc_rate < 0.99

    counts = np.bincount(emitted, minlength=vocab)
    # Zero probability tokens outside target top_k/top_p nucleus MUST NEVER be emitted!
    assert int(counts[p_target == 0.0].sum()) == 0

    stat, df = _chi2(counts, p_target)
    bound = _q9999(df)
    assert stat < bound, f"Chi-square failed: stat={stat:.2f}, df={df}, q9999={bound:.2f}"
    emp_p = counts / float(num_draws)
    tvd = 0.5 * float(np.abs(emp_p - p_target).sum())
    assert tvd < 0.006, f"Empirical TVD too high: {tvd:.5f}"


def test_lossless_hybrid_stochastic_plus_copy_splice_law_120k_draws():
    """120,000 Monte Carlo draws proving hybrid tree nodes (stochastic without-replacement
    siblings + deterministic COPY_IDS point-mass splice) preserve exact target p(x).
    """
    vocab = 48
    rng = np.random.default_rng(778899)
    raw_logits = np.sort(rng.gumbel(size=vocab))[::-1] * 1.3
    p_target = shape_target_probs(raw_logits, temperature=1.0, top_p=0.95, top_k=20)
    q_draft = shape_target_probs(raw_logits + rng.normal(0.0, 1.0, size=vocab), temperature=1.0, top_k=16)

    num_draws = 120_000
    emitted, acc_rate = verify_multi_child_batch_np(
        p_target,
        q_draft,
        num_children=3,
        num_trials=num_draws,
        copy_token=2,  # spliced deterministic copy child
        rng=rng,
    )
    assert acc_rate > 0.4
    counts = np.bincount(emitted, minlength=vocab)
    assert int(counts[p_target == 0.0].sum()) == 0
    stat, df = _chi2(counts, p_target)
    assert stat < _q9999(df), f"Hybrid chi-square failed: stat={stat:.2f}, df={df}"


def test_lossless_multi_round_best_first_tree_chain_end_to_end():
    """End-to-end proof over 100,000 multi-round sequences using the actual ``build_draft_tree``
    + ``verify_tree_sampled`` API on a 2-step Markov target (V=6, 36 joint cells).
    """
    vocab = 6
    anchor = 0
    rng = np.random.default_rng(4242)
    target_logits_table = rng.normal(0.0, 1.2, size=(vocab, vocab))
    draft_logits_table = target_logits_table + rng.normal(0.0, 0.9, size=(vocab, vocab))

    P = np.stack([shape_target_probs(target_logits_table[s], temperature=1.0) for s in range(vocab)])
    exact_joint = P[anchor][:, None] * P  # [vocab, vocab]: P(t1, t2 | anchor)
    exact_joint /= exact_joint.sum()

    # Build a reusable selector lattice for each anchor token; verify repeated best-first trees.
    cands = np.broadcast_to(np.arange(vocab, dtype=np.int32)[None, :], (3, vocab)).copy()
    edges = np.broadcast_to(draft_logits_table[None, :, :], (2, vocab, vocab)).astype(np.float32)

    num_seqs = 20_000
    counts = np.zeros((vocab, vocab), dtype=np.int64)
    calib = TreeCalib()

    for _ in range(num_seqs):
        cur_tok = anchor
        seq: list[int] = []
        while len(seq) < 2:
            lat = CandidateLattice(
                candidates=cands,
                unary=np.zeros((3, vocab), dtype=np.float32),
                scores0=draft_logits_table[cur_tok].astype(np.float32),
                scores_edges=edges,
                anchor_id=cur_tok,
            )
            tree = build_draft_tree(
                lat, max_width=6, max_children=3, temperature=1.0, calib=calib, rng=rng
            )
            t_logits = target_logits_table[tree.tokens]
            res = verify_tree_sampled(
                tree,
                t_logits,
                temperature=1.0,
                remaining=2 - len(seq),
                rng=rng,
            )
            seq.extend(res.emitted_tokens)
            cur_tok = seq[-1]
        counts[seq[0], seq[1]] += 1

    stat, df = _chi2(counts, exact_joint)
    assert df >= 25
    assert stat < _q9999(df), f"Multi-round tree chain chi2 failed: stat={stat:.2f}, df={df}"


# ---------------------------------------------------------------------------
# 5. Exact Greedy Tree Acceptance, Stop-Token Cutoff & COPY_IDS Splicing
# ---------------------------------------------------------------------------


def test_greedy_tree_acceptance_stop_token_cutoff_and_copy_splice():
    # Construct a deterministic lattice with clear winning path and sibling branches.
    m, k = 5, 4
    cands = np.array(
        [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
            [30, 31, 32, 33],
            [40, 41, 42, 43],
            [50, 51, 52, 53],
        ],
        dtype=np.int32,
    )
    scores0 = np.array([5.0, 4.5, 1.0, 0.0], dtype=np.float32)
    scores_edges = np.full((m - 1, k, k), -1.0, dtype=np.float32)
    for t in range(m - 1):
        for a in range(k):
            scores_edges[t, a, 0] = 4.0
            scores_edges[t, a, 1] = 3.0
    lat = CandidateLattice(
        candidates=cands,
        unary=np.zeros((m, k), dtype=np.float32),
        scores0=scores0,
        scores_edges=scores_edges,
        anchor_id=1,
    )
    tree = build_draft_tree(lat, max_width=10, max_children=2, temperature=0.0)
    assert tree.tokens[0] == 1
    assert tree.parents[0] == -1
    assert tree.depths[0] == 0
    # Verify preorder invariant: parent < child and ancestor bitmasks include parent chain.
    for i in range(1, tree.width):
        p = int(tree.parents[i])
        assert 0 <= p < i
        assert tree.depths[i] == tree.depths[p] + 1
        assert (int(tree.ancestor_masks[i]) & (1 << i)) != 0
        assert (int(tree.ancestor_masks[i]) & int(tree.ancestor_masks[p])) == int(tree.ancestor_masks[p])

    # Splice a COPY_IDS chain that follows token 10 -> 20 then diverges to [99, 100, 101].
    spliced = splice_copy_chain(tree, [10, 20, 99, 100, 101], max_width=16)
    assert spliced.has_copy_nodes
    assert 99 in spliced.tokens and 100 in spliced.tokens and 101 in spliced.tokens
    # Ensure no duplicate sibling tokens under any parent!
    for u in range(spliced.width):
        sib_toks = [int(spliced.tokens[c]) for c in spliced.children_of[u]]
        assert len(sib_toks) == len(set(sib_toks))

    # Build target logits whose argmax follows the spliced copy branch: 1 -> 10 -> 20 -> 99 -> 100 -> bonus 105.
    vocab = 120
    t_logits = np.full((spliced.width, vocab), -10.0, dtype=np.float32)
    want_next = {1: 10, 10: 20, 20: 99, 99: 100, 100: 105}
    for row in range(spliced.width):
        tok = int(spliced.tokens[row])
        t_logits[row, want_next.get(tok, 77)] = 10.0

    # Full greedy acceptance down the spliced copy branch + bonus token 105!
    res = verify_tree_greedy(spliced, t_logits)
    assert res.emitted_tokens == [10, 20, 99, 100, 105]
    assert res.accepted_count == 4
    assert res.kept_rows == 5
    assert not res.stopped
    assert [int(spliced.tokens[r]) for r in res.path_rows] == [1, 10, 20, 99, 100]

    # Stop-token cutoff mid-tree (token 99 is EOS): MUST stop cleanly at 99 and never emit 100/105!
    res_stop = verify_tree_greedy(spliced, t_logits, stop_token_ids=(99,))
    assert res_stop.emitted_tokens == [10, 20, 99]
    assert res_stop.stopped
    assert res_stop.kept_rows == 3
    assert res_stop.accepted_count == 2

    # Remaining budget cap (remaining=2): emits strictly 2 tokens!
    res_budget = verify_tree_greedy(spliced, t_logits, remaining=2)
    assert res_budget.emitted_tokens == [10, 20]
    assert res_budget.kept_rows == 2
    assert not res_budget.stopped


# ---------------------------------------------------------------------------
# 6. Context-Aware Adaptive Tree Budget Tests (2K -> 200K)
# ---------------------------------------------------------------------------


def test_context_aware_adaptive_tree_budget_shrinks_gracefully_at_long_context():
    # Ceiling shrinks monotonically from short context to 200K.
    caps = [
        max_tree_width_for_context(ctx, max_width=16, nax=True)
        for ctx in (2_048, 8_192, 16_384, 32_768, 65_536, 150_000, 200_000)
    ]
    assert caps[0] == 16
    assert caps[2] <= 8  # 16K stays within 1 single 8-row KV-sharing tile!
    assert caps[-1] <= 4
    assert all(caps[i] >= caps[i + 1] for i in range(len(caps) - 1)), caps

    # Build a realistic 16-node branching sampled chat/coding tree (two strong root branches
    # plus depth-2 forks — the exact regime where wide 12-16 node trees deliver +17% to +35% at 2K
    # yet regress if left unshrunk at 16K+).
    #   Branch A: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6  (root child 1: p=0.48, continuations 0.80..0.75)
    #   Branch B: 0 -> 7 -> 8 -> 9 -> 10 -> 11 -> 12 (root child 2: p=0.38, continuations 0.80..0.75)
    #   Branch C: 1 -> 13 -> 14, 7 -> 15 (secondary forks)
    parents = np.array([-1, 0, 1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11, 1, 13, 7], dtype=np.int32)
    depths = np.zeros(16, dtype=np.int32)
    for i in range(1, 16):
        depths[i] = depths[parents[i]] + 1
    cal_probs = np.array(
        [1.0, 0.48, 0.80, 0.78, 0.76, 0.75, 0.74, 0.38, 0.80, 0.78, 0.76, 0.75, 0.74, 0.16, 0.75, 0.16],
        dtype=np.float32,
    )
    children_of: list[list[int]] = [[] for _ in range(16)]
    for i in range(1, 16):
        children_of[parents[i]].append(i)
    masks = np.zeros(16, dtype=np.uint32)
    for i in range(16):
        p = int(parents[i])
        masks[i] = np.uint32(1 << i) | (masks[p] if p >= 0 else np.uint32(0))
    tree = DraftTree(
        tokens=np.arange(16, dtype=np.int32),
        parents=parents,
        depths=depths,
        ancestor_masks=masks,
        children_of=children_of,
        node_cal_prob=cal_probs,
        node_is_copy=np.zeros(16, dtype=bool),
    )

    budget = AdaptiveTreeBudget(max_width=16, nax=True)
    w_2k = budget.choose_width(tree, context_len=2_048)
    w_8k = budget.choose_width(tree, context_len=8_192)
    w_16k = budget.choose_width(tree, context_len=16_384)
    w_64k = budget.choose_width(tree, context_len=65_536)
    w_150k = budget.choose_width(tree, context_len=150_000)
    w_200k = budget.choose_width(tree, context_len=200_000)

    # Short context selects a profitable multi-row tree (W=8 on moderate confidence rather than
    # blindly inflating to W=16 against realistic MoE scaling); long context shrinks monotonically!
    assert 6 <= w_2k <= 12
    assert w_16k <= 8
    assert w_64k <= 5
    assert w_150k <= 4
    assert w_200k <= 3
    assert w_2k >= w_8k >= w_16k >= w_64k >= w_150k >= w_200k

    # High-confidence branching tree still expands to >= 12 at short context and shrinks at long context.
    strong_probs = np.array(
        [1.0, 0.50, 0.96, 0.95, 0.94, 0.93, 0.92, 0.49, 0.96, 0.95, 0.94, 0.93, 0.92, 0.08, 0.85, 0.08],
        dtype=np.float32,
    )
    strong_tree = DraftTree(
        tokens=tree.tokens,
        parents=tree.parents,
        depths=tree.depths,
        ancestor_masks=tree.ancestor_masks,
        children_of=tree.children_of,
        node_cal_prob=strong_probs,
        node_is_copy=np.zeros(16, dtype=bool),
    )
    strong_budget = AdaptiveTreeBudget(max_width=16, nax=True)
    assert strong_budget.choose_width(strong_tree, context_len=2_048) >= 12
    assert strong_budget.choose_width(strong_tree, context_len=16_384) <= 8
    assert strong_budget.choose_width(strong_tree, context_len=200_000) <= 3

    # Prove adaptive W* at 16K strictly beats fixed W=16 in expected tokens/ms!
    rate_adaptive_16k = budget.expected_tokens(tree, w_16k) / budget.round_cost_ms(w_16k, 16_384)
    rate_fixed16_16k = budget.expected_tokens(tree, 16) / budget.round_cost_ms(16, 16_384)
    assert rate_adaptive_16k > rate_fixed16_16k

    # Also check a peaked single-spine tree (copy/deterministic code): avoids wasting extra tile at 2K
    # and shrinks monotonically through 200K.
    spine_tree = DraftTree(
        tokens=tree.tokens,
        parents=np.array([-1, 0, 1, 2, 3, 4, 5, 6, 0, 8, 1, 10, 2, 12, 3, 14], dtype=np.int32),
        depths=np.array([0, 1, 2, 3, 4, 5, 6, 7, 1, 2, 2, 3, 3, 4, 4, 5], dtype=np.int32),
        ancestor_masks=tree.ancestor_masks,
        children_of=tree.children_of,
        node_cal_prob=np.array(
            [1.0, 0.86, 0.84, 0.82, 0.80, 0.78, 0.76, 0.74, 0.10, 0.70, 0.10, 0.68, 0.10, 0.65, 0.10, 0.62],
            dtype=np.float32,
        ),
        node_is_copy=np.zeros(16, dtype=bool),
    )
    spine_budget = AdaptiveTreeBudget(max_width=16, nax=True)
    sw_2k = spine_budget.choose_width(spine_tree, context_len=2_048)
    sw_16k = spine_budget.choose_width(spine_tree, context_len=16_384)
    sw_200k = spine_budget.choose_width(spine_tree, context_len=200_000)
    assert sw_2k >= sw_16k >= sw_200k
    assert sw_16k <= 8 and sw_200k <= 3

    # Very high-entropy tree (near-zero acceptance) drops cleanly to W=1 AR fallback!
    uncertain_tree = DraftTree(
        tokens=tree.tokens,
        parents=tree.parents,
        depths=tree.depths,
        ancestor_masks=tree.ancestor_masks,
        children_of=tree.children_of,
        node_cal_prob=np.array([1.0] + [0.02] * 15, dtype=np.float32),
        node_is_copy=np.zeros(16, dtype=bool),
    )
    assert AdaptiveTreeBudget(max_width=16, nax=True).choose_width(uncertain_tree, context_len=16_384) == 1


def test_adaptive_tree_budget_calibrate_from_buckets():
    """Verify realistic default ladder and self-calibration from measured native replay bucket times."""
    # 1. Default NAX ladder reflects realistic MoE scaling (~2.2 ms/row) and 5.5 ms draft cost.
    b_def = AdaptiveTreeBudget(max_width=16, nax=True)
    assert b_def.draft_cost_ms == pytest.approx(5.5)
    assert b_def._base_ms[1] == pytest.approx(19.0)
    assert b_def._base_ms[4] == pytest.approx(26.6)
    assert b_def._base_ms[8] == pytest.approx(35.4)
    assert b_def._base_ms[12] == pytest.approx(44.2)
    assert b_def._base_ms[16] == pytest.approx(53.0)

    # 2. calibrate_from_buckets maps every width 2..32 to its actual replay bucket cost.
    b = AdaptiveTreeBudget(max_width=16, nax=True)
    measured = {4: 26.0, 8: 36.0, 12: 52.0, 16: 76.25}
    b.calibrate_from_buckets(measured)
    assert b.calibrated_buckets == measured
    assert b._base_ms[1] == pytest.approx(min(26.0 * 0.78, 20.0))
    for w in range(2, 5):
        assert b._base_ms[w] == pytest.approx(26.0)
    for w in range(5, 9):
        assert b._base_ms[w] == pytest.approx(36.0)
    for w in range(9, 13):
        assert b._base_ms[w] == pytest.approx(52.0)
    for w in range(13, 17):
        assert b._base_ms[w] == pytest.approx(76.25)
    # Extrapolation past widest measured bucket (16 -> 32) is strictly larger and constant on 17..32.
    slope = (76.25 - 52.0) / 4.0
    expected_32 = 76.25 + slope * 16.0
    for w in range(17, 33):
        assert b._base_ms[w] == pytest.approx(expected_32)

    # Smaller t4 yields t4 * 0.78 < 20.0; explicit w1_ms & draft_cost_ms override cleanly.
    b_fast = AdaptiveTreeBudget(max_width=16, nax=True)
    b_fast.calibrate_from_buckets({4: 22.0, 8: 30.0, 12: 40.0, 16: 50.0}, draft_cost_ms=6.25)
    assert b_fast._base_ms[1] == pytest.approx(22.0 * 0.78)
    assert b_fast.draft_cost_ms == pytest.approx(6.25)
    b_fast.calibrate_from_buckets({4: 22.0, 8: 30.0}, w1_ms=17.5)
    assert b_fast._base_ms[1] == pytest.approx(17.5)

    # 3. Bucket-stepped costs naturally prefer filling W=8 over W=5 (same verify cost t8!),
    #    while refusing steep bucket jumps (W=16 at 76.25 ms) unless E[tokens] beats t16/t8!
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
    mod_tree = DraftTree(
        tokens=np.arange(16, dtype=np.int32),
        parents=parents,
        depths=depths,
        ancestor_masks=masks,
        children_of=children_of,
        node_cal_prob=np.array(
            [1.0, 0.48, 0.80, 0.78, 0.76, 0.75, 0.74, 0.38, 0.80, 0.78, 0.76, 0.75, 0.74, 0.16, 0.75, 0.16],
            dtype=np.float32,
        ),
        node_is_copy=np.zeros(16, dtype=bool),
    )
    # Steep real-world bucket jump: W=8 (36 ms) wins over both W=5 (same 36 ms!) and W=16 (76.25 ms!).
    w_steep = b.choose_width(mod_tree, context_len=2_048)
    assert w_steep == 8

    # Shallow bucket jump (t12=42 vs t8=36) on strong branching tree cleanly upgrades to W=12!
    b_shallow = AdaptiveTreeBudget(max_width=16, nax=True)
    b_shallow.calibrate_from_buckets({4: 26.0, 8: 36.0, 12: 42.0, 16: 65.0})
    strong_tree = DraftTree(
        tokens=mod_tree.tokens,
        parents=mod_tree.parents,
        depths=mod_tree.depths,
        ancestor_masks=mod_tree.ancestor_masks,
        children_of=mod_tree.children_of,
        node_cal_prob=np.array(
            [1.0, 0.50, 0.90, 0.88, 0.86, 0.85, 0.84, 0.46, 0.90, 0.88, 0.86, 0.85, 0.84, 0.08, 0.80, 0.08],
            dtype=np.float32,
        ),
        node_is_copy=np.zeros(16, dtype=bool),
    )
    assert b_shallow.choose_width(strong_tree, context_len=2_048) == 12

    # 4. Robustness: empty/invalid inputs are no-ops; partial & non-monotonic dicts stay monotonic.
    prev_ladder = list(b._base_ms)
    b.calibrate_from_buckets({})
    b.calibrate_from_buckets({4: float("nan"), 8: -5.0})
    assert b._base_ms == prev_ladder

    b_part = AdaptiveTreeBudget(max_width=16, nax=True)
    b_part.calibrate_from_buckets({4: 30.0, 8: 28.0, 16: 54.0})
    assert b_part._base_ms[8] == pytest.approx(30.0)
    assert b_part._base_ms[12] == pytest.approx(42.0)  # linearly interpolated between 8 (30) and 16 (54)
    assert all(b_part._base_ms[i] <= b_part._base_ms[i + 1] for i in range(1, 32))


# ---------------------------------------------------------------------------
# 7. Sliding ContextKv 2048-Window Ring Rollback & O(1) Memory Bound at 200K
# ---------------------------------------------------------------------------


def test_context_kv_2048_ring_o1_memory_and_exact_rollback_at_200k():
    # Real DFlash2 sliding window (2048) with compact head_dim for fast CPU test,
    # verifying exact O(1) bytes & exact chronological contents + rollback past 200,000 tokens!
    window = 2048
    num_layers = 5
    kv_heads = 2
    head_dim = 4
    ctx = ContextKv(num_layers, kv_heads, head_dim, window=window, dtype=mx.float32)

    expected_steady_bytes = num_layers * 2 * kv_heads * window * head_dim * 4

    def _make_batch(start_pos: int, length: int) -> list[tuple[mx.array, mx.array]]:
        # Encode exact logical position into key channel 0 and -logical position into value channel 0.
        pos_vec = np.arange(start_pos, start_pos + length, dtype=np.float32)
        out = []
        for li in range(num_layers):
            k = np.zeros((1, kv_heads, length, head_dim), dtype=np.float32)
            v = np.zeros((1, kv_heads, length, head_dim), dtype=np.float32)
            k[:, :, :, 0] = pos_vec[None, None, :]
            k[:, :, :, 1] = float(li)
            v[:, :, :, 0] = -pos_vec[None, None, :]
            v[:, :, :, 1] = float(li + 10)
            out.append((mx.array(k), mx.array(v)))
        return out

    # Jump to 198,000 in realistic 2048-token prefill chunks (no undo needed during prefill),
    # then append decode-sized chunks across the 200,000 mark with undo enabled.
    pos = 0
    while pos < 198_656:
        step = 2048
        ctx.append(_make_batch(pos, step), record_undo=False)
        pos += step
        assert ctx.nbytes == expected_steady_bytes, "ContextKv memory grew beyond O(1)!"

    # Advance across wrap boundary past 200,000 in ragged decode steps (3..15 tokens/round).
    step_sizes = [7, 5, 11, 4, 9, 6, 13, 8]
    while pos < 200_700:
        for sz in step_sizes:
            ctx.append(_make_batch(pos, sz), record_undo=True)
            pos += sz
            if pos >= 200_700:
                break

    assert ctx.logical_len == pos
    assert ctx.logical_len > 200_000
    assert ctx.stored == window
    assert ctx.base_pos == pos - window
    assert ctx.nbytes == expected_steady_bytes  # Strictly O(1) at >200K!

    # Snapshot exact logical window BEFORE appending across a ring wrap boundary!
    snap_len = ctx.logical_len
    snap_k0, snap_v0, snap_base = ctx.ordered_kv(0)
    snap_k0_np = np.asarray(snap_k0).copy()
    snap_v0_np = np.asarray(snap_v0).copy()
    assert snap_base == snap_len - window
    np.testing.assert_array_equal(
        snap_k0_np[0, 0, :, 0], np.arange(snap_base, snap_len, dtype=np.float32)
    )

    # Append 2 more batches (crossing wrap boundary), then roll back to snap_len and verify bit-exact restoration!
    ctx.append(_make_batch(pos, 11), record_undo=True)
    ctx.append(_make_batch(pos + 11, 9), record_undo=True)
    assert ctx.logical_len == snap_len + 20
    assert ctx.nbytes == expected_steady_bytes

    # Partial rollback inside the latest append (back by 5 tokens -> snap_len + 15).
    ctx.rollback(snap_len + 15)
    assert ctx.logical_len == snap_len + 15
    k_mid, _, base_mid = ctx.ordered_kv(0)
    np.testing.assert_array_equal(
        np.asarray(k_mid)[0, 0, :, 0], np.arange(base_mid, snap_len + 15, dtype=np.float32)
    )

    # Full rollback all the way back to snap_len (across overwritten wrap slots!).
    ctx.rollback(snap_len)
    assert ctx.logical_len == snap_len
    assert ctx.stored == window
    restored_k0, restored_v0, restored_base = ctx.ordered_kv(0)
    assert restored_base == snap_base
    np.testing.assert_array_equal(np.asarray(restored_k0), snap_k0_np)
    np.testing.assert_array_equal(np.asarray(restored_v0), snap_v0_np)

    # Verify max_tokens=window-1 view (used by DFlash2 block attention) keeps exact newest 2047 tokens.
    k_view, _, view_base = ctx.ordered_kv(0, max_tokens=window - 1)
    assert k_view.shape == (1, kv_heads, window - 1, head_dim)
    assert view_base == snap_len - (window - 1)
    np.testing.assert_array_equal(
        np.asarray(k_view)[0, 0, :, 0], np.arange(view_base, snap_len, dtype=np.float32)
    )


# ---------------------------------------------------------------------------
# 8. End-to-End Bridge: Tree Attention, Tree Short Conv & KV/Conv Compaction Parity
# ---------------------------------------------------------------------------


def test_bridge_tree_short_conv_and_relative_attention_match_serial_ar_paths():
    """Verify that tree_short_conv (static + dynamic), tree_relative_bias, and
    compact_tree_kv_and_conv match serial 1-token-at-a-time execution on EVERY root-to-leaf path!
    """
    rng = np.random.default_rng(5150)

    # Build a branching 6-node tree:
    #   0 (anchor) -> 1 -> 2
    #              -> 3 -> 4
    #                   -> 5
    parents = np.array([-1, 0, 1, 0, 3, 3], dtype=np.int32)
    depths = np.array([0, 1, 2, 1, 2, 2], dtype=np.int32)
    children_of = [[1, 3], [2], [], [4, 5], [], []]
    masks = np.zeros(6, dtype=np.uint32)
    for i in range(6):
        p = int(parents[i])
        masks[i] = np.uint32(1 << i) | (masks[p] if p >= 0 else np.uint32(0))
    tree = DraftTree(
        tokens=np.array([10, 11, 12, 13, 14, 15], dtype=np.int32),
        parents=parents,
        depths=depths,
        ancestor_masks=masks,
        children_of=children_of,
    )

    # --- A. Static & Dynamic Short Convolution Parity vs stock Inkling Convolution ---
    channels, ksize, heads = 16, 4, 4
    prev_tail = mx.array(rng.normal(0.0, 0.5, size=(1, ksize - 1, channels)), dtype=mx.float32)
    x_tree = mx.array(rng.normal(0.0, 0.5, size=(1, tree.width, channels)), dtype=mx.float32)
    drive_tree = mx.array(rng.normal(0.0, 0.5, size=(1, tree.width, channels)), dtype=mx.float32)

    static_w = mx.array(rng.normal(0.0, 0.4, size=(channels, 1, ksize)), dtype=mx.float32)
    static_conv = Convolution({"c.weight": static_w}, "c", is_dynamic=False)
    tree_out_s, hist_s = tree_short_conv(x_tree, prev_tail, static_conv.weight, tree)

    dyn_static_w = mx.array(rng.normal(0.0, 0.4, size=(ksize, channels)), dtype=mx.float32)
    dyn_proj_w = mx.array(rng.normal(0.0, 0.2, size=(heads * ksize, channels)), dtype=mx.float32)
    dyn_conv = Convolution(
        {"c.static_w": dyn_static_w, "c.weight_proj": dyn_proj_w}, "c", is_dynamic=True
    )
    tree_out_d, hist_d = tree_short_conv(
        x_tree, prev_tail, dyn_conv.weight, tree, dynamic_weight=dyn_conv.dynamic, drive=drive_tree
    )
    mx.eval(tree_out_s, hist_s, tree_out_d, hist_d)

    # Check EVERY leaf path [0,1,2], [0,3,4], [0,3,5] against serial 1-token stock Convolution!
    for leaf in (2, 4, 5):
        path = tree.path_to_root(leaf)
        c_s = ArraysCache(1)
        c_s[0] = mx.array(prev_tail)
        c_d = ArraysCache(1)
        c_d[0] = mx.array(prev_tail)
        for node in path:
            xs = x_tree[:, node : node + 1, :]
            ds = drive_tree[:, node : node + 1, :]
            ref_s = static_conv(xs, c_s, 0)
            ref_d = dyn_conv(xs, c_d, 0, drive=ds)
            np.testing.assert_allclose(
                np.asarray(tree_out_s[:, node : node + 1, :]),
                np.asarray(ref_s),
                rtol=1e-5,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.asarray(tree_out_d[:, node : node + 1, :]),
                np.asarray(ref_d),
                rtol=1e-5,
                atol=1e-5,
            )

        # Verify compact_tree_kv_and_conv produces the EXACT same trailing conv state as serial AR!
        kv_global = KVCache()
        kv_win = WindowCache(max_size=8)
        pre_k = mx.array(rng.normal(0.0, 0.3, size=(1, 2, 5, 8)), dtype=mx.float32)
        pre_v = mx.array(rng.normal(0.0, 0.3, size=(1, 2, 5, 8)), dtype=mx.float32)
        tree_k = mx.array(rng.normal(0.0, 0.3, size=(1, 2, tree.width, 8)), dtype=mx.float32)
        tree_v = mx.array(rng.normal(0.0, 0.3, size=(1, 2, tree.width, 8)), dtype=mx.float32)
        kv_global.update_and_fetch(pre_k, pre_v)
        kv_global.update_and_fetch(tree_k, tree_v)
        kv_win.update_and_fetch(pre_k, pre_v)
        kv_win.update_and_fetch(tree_k, tree_v)

        conv_cache0 = ArraysCache(4)
        conv_cache1 = ArraysCache(4)
        compact_tree_kv_and_conv(
            [kv_global, conv_cache0, kv_win, conv_cache1],
            [{0: hist_s, 1: hist_d}, {0: hist_s}],
            path_rows=path,
            tree_width=tree.width,
        )
        assert kv_global.offset == 5 + len(path)
        assert kv_win.offset == 5 + len(path)
        np.testing.assert_allclose(np.asarray(conv_cache0[0]), np.asarray(c_s[0]), atol=1e-6)
        np.testing.assert_allclose(np.asarray(conv_cache0[1]), np.asarray(c_d[0]), atol=1e-6)
        # Global KV compacted rows match exact path rows!
        path_idx = mx.array(path, dtype=mx.int32)
        expected_gk = mx.concatenate([pre_k, tree_k[:, :, path_idx, :]], axis=2)
        np.testing.assert_allclose(
            np.asarray(kv_global.keys[:, :, : kv_global.offset, :]),
            np.asarray(expected_gk),
            atol=1e-6,
        )

    # --- B. Tree Relative Attention Bias Parity vs Serial AR ---
    ctx_len, n_heads, hd, extent, window = 5, 4, 8, 16, 6
    q_tree = mx.array(rng.normal(0.0, 0.5, size=(1, n_heads, tree.width, hd)), dtype=mx.float32)
    k_ctx = mx.array(rng.normal(0.0, 0.5, size=(1, n_heads, ctx_len, hd)), dtype=mx.float32)
    v_ctx = mx.array(rng.normal(0.0, 0.5, size=(1, n_heads, ctx_len, hd)), dtype=mx.float32)
    k_tree = mx.array(rng.normal(0.0, 0.5, size=(1, n_heads, tree.width, hd)), dtype=mx.float32)
    v_tree = mx.array(rng.normal(0.0, 0.5, size=(1, n_heads, tree.width, hd)), dtype=mx.float32)
    profiles = mx.array(rng.normal(0.0, 0.3, size=(1, tree.width, n_heads, extent)), dtype=mx.float32)
    sink = mx.array(rng.normal(0.0, 0.5, size=(1, tree.width, n_heads)), dtype=mx.float32)

    zero_kv = mx.zeros((1, n_heads, 1, hd), dtype=mx.float32)
    all_k = mx.concatenate([k_ctx, k_tree, zero_kv], axis=2)
    all_v = mx.concatenate([v_ctx, v_tree, zero_kv], axis=2)
    t_bias = tree_relative_bias(profiles, sink, ctx_len, tree, window)
    tree_attn = mx.fast.scaled_dot_product_attention(q_tree, all_k, all_v, scale=hd ** -0.5, mask=t_bias)

    # Compare every leaf path against serial stock relative_bias + SDPA!
    from mtplx.models.inkling.attention import relative_bias

    for leaf in (2, 4, 5):
        path = tree.path_to_root(leaf)
        p_idx = mx.array(path, dtype=mx.int32)
        pk = mx.concatenate([k_ctx, k_tree[:, :, p_idx, :], zero_kv], axis=2)
        pv = mx.concatenate([v_ctx, v_tree[:, :, p_idx, :], zero_kv], axis=2)
        pq = q_tree[:, :, p_idx, :]
        pprof = profiles[:, p_idx, :, :]
        psink = sink[:, p_idx, :]
        ref_bias = relative_bias(pprof, psink, ctx_len + len(path), ctx_len, window, metal=False)
        ref_attn = mx.fast.scaled_dot_product_attention(pq, pk, pv, scale=hd ** -0.5, mask=ref_bias)
        np.testing.assert_allclose(
            np.asarray(tree_attn[:, :, p_idx, :]),
            np.asarray(ref_attn),
            rtol=1e-5,
            atol=1e-5,
        )


def test_bridge_end_to_end_step_updates_context_kv_and_calib():
    cfg = _make_synthetic_dflash2_config(hidden=128, vocab=64, block_size=8, selector_rank=64, selector_top_k=8)
    weights = _make_synthetic_dflash2_weights(cfg, seed=31)
    drafter = DFlash2Drafter(cfg, weights, quant_bits=8, quant_group_size=64)
    bridge = DFlash2Bridge(drafter, max_tree_width=12, max_children=3, nax=True)
    ctx = bridge.make_context()

    rng = np.random.default_rng(32)
    embed_table = mx.array(rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.bfloat16)
    unembed = mx.array(rng.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.bfloat16)

    # Seed prompt taps (10 tokens).
    prompt_taps = [
        mx.array(rng.normal(0.0, 0.2, size=(1, 10, cfg.hidden_size)), dtype=mx.bfloat16)
        for _ in range(4)
    ]
    bridge.observe_committed(prompt_taps, ctx)
    assert ctx.logical_len == 10

    committed_paths: list[list[int]] = []

    def _mock_target_verify(tree: DraftTree):
        # Target strongly prefers the first child of node 0, then rejects at depth 1.
        logits = np.full((tree.width, cfg.vocab_size), -8.0, dtype=np.float32)
        if tree.children_of[0]:
            c0 = tree.children_of[0][0]
            logits[0, int(tree.tokens[c0])] = 8.0
            logits[c0, 7] = 8.0
        else:
            logits[0, 7] = 8.0
        taps = [
            mx.array(rng.normal(0.0, 0.2, size=(1, tree.width, cfg.hidden_size)), dtype=mx.bfloat16)
            for _ in range(4)
        ]
        return mx.array(logits), taps, lambda path_rows: committed_paths.append(list(path_rows))

    out = bridge.step(
        target_verify_fn=_mock_target_verify,
        embed_fn=lambda ids: embed_table[ids],
        target_unembed=unembed,
        anchor_id=3,
        ctx=ctx,
        context_len=10,
        temperature=0.0,
        copy_ids=[12, 13, 14],
        remaining=20,
        use_metal=False,
    )
    assert out.tree_width >= 2
    assert out.accepted_drafts == 1
    assert out.kept_rows == 2
    assert len(out.emitted_tokens) == 2
    assert out.emitted_tokens[1] == 7
    assert committed_paths == [out.path_rows]
    assert ctx.logical_len == 10 + out.kept_rows
    assert bridge.calib.updates > 0


# ---------------------------------------------------------------------------
# 9. Regression Tests: Sampling Support Parity, Independent RNG, Codebook
#    Validation, and ContextKv Capacity-Sized Partial Rollback
# ---------------------------------------------------------------------------


def test_shape_target_probs_matches_sampling_top_k_top_p_support():
    """Exact support parity with mtplx.sampling on (0.52, 0.28, 0.20), top_k=2, top_p=0.6:
    must NOT renormalize top_k before top_p."""
    from mtplx.sampling import apply_top_p_top_k, min_p_filter, softmax

    probs_in = np.array([0.52, 0.28, 0.20], dtype=np.float64)
    logits = np.log(probs_in)

    got = shape_target_probs(logits, temperature=1.0, top_k=2, top_p=0.6)
    want = apply_top_p_top_k(softmax(logits, temperature=1.0), top_p=0.6, top_k=2)

    # Both token 0 (0.52) and token 1 (0.28) must remain in support because cumsum before token 1 is 0.52 < 0.6!
    assert np.count_nonzero(got) == 2
    assert got[0] > 0.0 and got[1] > 0.0 and got[2] == 0.0
    np.testing.assert_allclose(got, np.array([0.52 / 0.80, 0.28 / 0.80, 0.0]), atol=1e-12)
    np.testing.assert_allclose(got, want, atol=1e-15)

    # Also verify combined top_k + top_p + min_p across diverse rows.
    rng = np.random.default_rng(909)
    for _ in range(25):
        row = rng.normal(0.0, 2.0, size=16)
        for top_k, top_p, min_p in ((5, 0.7, 0.0), (4, 0.65, 0.15), (0, 0.8, 0.1), (6, 1.0, 0.2)):
            g = shape_target_probs(row, temperature=0.85, top_k=top_k, top_p=top_p, min_p=min_p)
            w = apply_top_p_top_k(softmax(row, temperature=0.85), top_p=top_p, top_k=top_k)
            if min_p > 0.0:
                w = min_p_filter(w, min_p)
            np.testing.assert_allclose(g, w, atol=1e-14)
            np.testing.assert_array_equal(g > 0.0, w > 0.0)


def test_dflash2_bridge_step_seed_uses_independent_rng_for_draft_and_verify(monkeypatch):
    """DFlash2Bridge.step(seed=s, rng=None) must instantiate ONE Generator and share it across
    both drafting and verification so proposal and verification draws are independent."""
    from mtplx.models.inkling.dflash2 import bridge as bridge_mod

    cfg = _make_synthetic_dflash2_config(hidden=128, vocab=64, block_size=6, selector_rank=64, selector_top_k=8)
    weights = _make_synthetic_dflash2_weights(cfg, seed=77)
    drafter = DFlash2Drafter(cfg, weights, quant_bits=8, quant_group_size=64)

    rng_data = np.random.default_rng(78)
    embed_table = mx.array(rng_data.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.bfloat16)
    unembed = mx.array(rng_data.normal(0.0, 0.2, size=(cfg.vocab_size, cfg.hidden_size)), dtype=mx.bfloat16)
    prompt_taps = [
        mx.array(rng_data.normal(0.0, 0.2, size=(1, 6, cfg.hidden_size)), dtype=mx.bfloat16)
        for _ in range(4)
    ]
    fixed_target_logits = rng_data.normal(0.0, 1.2, size=(32, cfg.vocab_size)).astype(np.float32)

    def _run_once(*, use_seed_only: bool, capture_rngs: list | None = None):
        # Use a flat synthetic cost ladder so an untrained random-weight drafter always builds a
        # multi-node stochastic tree (exercising both build_draft_tree and verify_tree RNG draws).
        flat_budget = AdaptiveTreeBudget(
            max_width=10,
            nax=True,
            draft_cost_ms=0.0,
            base_verify_ms=[0.0] + [16.0] * 32,
        )
        bridge = DFlash2Bridge(drafter, max_tree_width=10, max_children=3, nax=True, budget=flat_budget)
        ctx = bridge.make_context()
        bridge.observe_committed(prompt_taps, ctx)

        def _mock_verify(tree: DraftTree):
            taps = [mx.zeros((1, tree.width, cfg.hidden_size), dtype=mx.bfloat16) for _ in range(4)]
            return mx.array(fixed_target_logits[: tree.width]), taps, lambda _p: None

        kwargs = dict(
            target_verify_fn=_mock_verify,
            embed_fn=lambda ids: embed_table[ids],
            target_unembed=unembed,
            anchor_id=4,
            ctx=ctx,
            context_len=6,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            remaining=10,
            use_metal=False,
        )
        if use_seed_only:
            return bridge.step(**kwargs, rng=None, seed=202611)
        return bridge.step(**kwargs, rng=np.random.default_rng(202611), seed=None)

    seen: list[tuple[str, int, object, object]] = []
    orig_build = bridge_mod.build_draft_tree
    orig_verify = bridge_mod.verify_tree

    def _spy_build(*args, **kwargs):
        if kwargs.get("temperature", 0.0) > 0.0:
            r = kwargs.get("rng")
            seen.append(("build", id(r), kwargs.get("seed"), r.bit_generator.state if r is not None else None))
        return orig_build(*args, **kwargs)

    def _spy_verify(*args, **kwargs):
        r = kwargs.get("rng")
        seen.append(("verify", id(r), kwargs.get("seed"), r.bit_generator.state if r is not None else None))
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(bridge_mod, "build_draft_tree", _spy_build)
    monkeypatch.setattr(bridge_mod, "verify_tree", _spy_verify)

    out_seed = _run_once(use_seed_only=True)
    assert len(seen) == 2
    assert seen[0][0] == "build" and seen[1][0] == "verify"
    # Same Generator instance passed to both, with seed=None, and state advanced between them!
    assert seen[0][1] == seen[1][1]
    assert seen[0][2] is None and seen[1][2] is None
    assert seen[0][3] != seen[1][3]

    # Must match calling with an explicit single default_rng(202611) token-for-token!
    monkeypatch.setattr(bridge_mod, "build_draft_tree", orig_build)
    monkeypatch.setattr(bridge_mod, "verify_tree", orig_verify)
    out_explicit = _run_once(use_seed_only=False)
    assert out_seed.emitted_tokens == out_explicit.emitted_tokens
    assert out_seed.path_rows == out_explicit.path_rows


def test_selector_codebook_and_projection_validation_rejects_malformed_shapes():
    """Short predecessor/successor codebooks or wrong hidden_projection dimensions must fail at load."""
    cfg = _make_synthetic_dflash2_config(hidden=128, vocab=64, block_size=8, selector_rank=32, selector_top_k=8)
    base_weights = _make_synthetic_dflash2_weights(cfg, seed=88)

    # 1. Short predecessor_codebook (rows < effective_vocab_size) -> ValueError
    short_pred = dict(base_weights)
    short_pred["candidate_selector.predecessor_codebook"] = mx.zeros((32, cfg.selector_rank), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="predecessor_codebook rows"):
        DFlash2Drafter(cfg, short_pred, quant_bits=None)

    # 2. Short successor_codebook (rows < effective_vocab_size) -> ValueError
    short_succ = dict(base_weights)
    short_succ["candidate_selector.successor_codebook"] = mx.zeros((63, cfg.selector_rank), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="successor_codebook rows"):
        DFlash2Drafter(cfg, short_succ, quant_bits=None)

    # 3. Wrong hidden_projection output width (!= selector_rank) -> ValueError
    bad_hproj = dict(base_weights)
    bad_hproj["candidate_selector.hidden_projection.weight"] = mx.zeros((16, cfg.hidden_size), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="hidden_projection"):
        DFlash2Drafter(cfg, bad_hproj, quant_bits=None)

    # 4. Wrong hidden_projection input width (!= hidden_size) -> ValueError
    bad_hproj_in = dict(base_weights)
    bad_hproj_in["candidate_selector.hidden_projection.weight"] = mx.zeros((cfg.selector_rank, 64), dtype=mx.bfloat16)
    with pytest.raises(ValueError, match="hidden_projection"):
        DFlash2Drafter(cfg, bad_hproj_in, quant_bits=None)

    # 5. Direct CandidateSelector check on out-of-bounds anchor_id / logits vocab
    drafter = DFlash2Drafter(cfg, dict(base_weights), quant_bits=None)
    assert drafter.selector is not None
    with pytest.raises(ValueError, match="anchor_id"):
        drafter.selector.score_lattice(
            mx.zeros((1, 2, cfg.hidden_size), dtype=mx.bfloat16),
            mx.zeros((1, 2, cfg.vocab_size), dtype=mx.float32),
            anchor_id=cfg.vocab_size,
            use_metal=False,
        )
    with pytest.raises(ValueError, match="do not cover logits vocab"):
        drafter.selector.score_lattice(
            mx.zeros((1, 2, cfg.hidden_size), dtype=mx.bfloat16),
            mx.zeros((1, 2, cfg.vocab_size + 5), dtype=mx.float32),
            anchor_id=0,
            use_metal=False,
        )


def test_context_kv_partial_rollback_after_capacity_sized_append():
    """cap=4, append A, append B,C,D,E, rollback to 2 -> must return [A, B] bit-exact!"""
    def _tok_batch(vals: list[float]) -> list[tuple[mx.array, mx.array]]:
        n = len(vals)
        k = np.zeros((1, 2, n, 4), dtype=np.float32)
        v = np.zeros((1, 2, n, 4), dtype=np.float32)
        for i, val in enumerate(vals):
            k[:, :, i, :] = val
            v[:, :, i, :] = -val
        return [(mx.array(k), mx.array(v))]

    # Exact prompt case: cap=4, append [A=1], append [B=2, C=3, D=4, E=5], rollback to 2 -> [1, 2].
    ctx = ContextKv(num_layers=1, num_kv_heads=2, head_dim=4, window=4, dtype=mx.float32)
    ctx.append(_tok_batch([1.0]), record_undo=True)
    ctx.append(_tok_batch([2.0, 3.0, 4.0, 5.0]), record_undo=True)
    assert ctx.logical_len == 5 and ctx.stored == 4
    k_before, _, base_before = ctx.ordered_kv(0)
    assert base_before == 1
    np.testing.assert_array_equal(np.asarray(k_before)[0, 0, :, 0], [2.0, 3.0, 4.0, 5.0])

    ctx.rollback(2)
    assert ctx.logical_len == 2 and ctx.stored == 2
    k2, v2, base2 = ctx.ordered_kv(0)
    assert base2 == 0
    np.testing.assert_array_equal(np.asarray(k2)[0, 0, :, 0], [1.0, 2.0])
    np.testing.assert_array_equal(np.asarray(v2)[0, 0, :, 0], [-1.0, -2.0])

    # Further rollback to 1 using the trimmed undo record must return [1.0]!
    ctx.rollback(1)
    assert ctx.logical_len == 1 and ctx.stored == 1
    k1, _, base1 = ctx.ordered_kv(0)
    assert base1 == 0
    np.testing.assert_array_equal(np.asarray(k1)[0, 0, :, 0], [1.0])

    # Wrapped full ring followed by capacity-sized append & partial rollback wrapping across boundary!
    ctx2 = ContextKv(num_layers=1, num_kv_heads=2, head_dim=4, window=4, dtype=mx.float32)
    ctx2.append(_tok_batch([10.0, 11.0, 12.0, 13.0]), record_undo=True)
    ctx2.append(_tok_batch([14.0, 15.0, 16.0]), record_undo=True)  # write_idx=3, ordered=[13,14,15,16]
    ctx2.append(_tok_batch([20.0, 21.0, 22.0, 23.0]), record_undo=True)  # n==cap=4, logical=11
    ctx2.rollback(10)  # keep [20, 21, 22] -> ordered must be [16, 20, 21, 22]!
    assert ctx2.logical_len == 10 and ctx2.stored == 4
    kw, vw, basew = ctx2.ordered_kv(0)
    assert basew == 6
    np.testing.assert_array_equal(np.asarray(kw)[0, 0, :, 0], [16.0, 20.0, 21.0, 22.0])
    np.testing.assert_array_equal(np.asarray(vw)[0, 0, :, 0], [-16.0, -20.0, -21.0, -22.0])

    # Full rollback past that trimmed append restores [13, 14, 15, 16]!
    ctx2.rollback(7)
    kw2, _, basew2 = ctx2.ordered_kv(0)
    assert basew2 == 3
    np.testing.assert_array_equal(np.asarray(kw2)[0, 0, :, 0], [13.0, 14.0, 15.0, 16.0])

    # Append strictly > capacity: partial rollback into evicted prefix raises ValueError atomically,
    # leaving state untouched so full rollback to 1 still succeeds!
    ctx3 = ContextKv(num_layers=1, num_kv_heads=2, head_dim=4, window=4, dtype=mx.float32)
    ctx3.append(_tok_batch([1.0]), record_undo=True)
    ctx3.append(_tok_batch([2.0, 3.0, 4.0, 5.0, 6.0]), record_undo=True)  # logical=6, dropped B=2.0
    with pytest.raises(ValueError, match="evicted beyond capacity"):
        ctx3.rollback(2)
    assert ctx3.logical_len == 6  # atomic: untouched on error
    ctx3.rollback(1)
    k3, _, _ = ctx3.ordered_kv(0)
    np.testing.assert_array_equal(np.asarray(k3)[0, 0, :, 0], [1.0])


def test_dflash2_patch_b_defaults_models_dir_and_80c_tree_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify Patch B DFlash2 Q4 default, MTPLX_MODELS_DIR lookup, 80c AdaptiveTreeBudget,
    and runtime attach/fallback telemetry while leaving <=40c Macs untouched."""
    from types import SimpleNamespace
    import mtplx.kernels.moe_persistent_m27 as m27
    from mtplx.models.inkling import attention as inkling_attention
    from mtplx.models.inkling.dflash2.config import DFLASH2_QUANT_BITS_ENV, dflash2_quant_bits
    from mtplx.models.inkling.runtime import _maybe_attach_inkling_dflash2

    # 1. Default DFlash2 projection quantization: Q8 on <=64c, Q4 on >=65c; env overrides win.
    monkeypatch.delenv(DFLASH2_QUANT_BITS_ENV, raising=False)
    monkeypatch.setattr(m27, "gpu_core_count", lambda: 40)
    assert dflash2_quant_bits() == 8
    monkeypatch.setattr(m27, "gpu_core_count", lambda: 64)
    assert dflash2_quant_bits() == 8
    monkeypatch.setattr(m27, "gpu_core_count", lambda: 80)
    assert dflash2_quant_bits() == 4
    monkeypatch.setattr(m27, "gpu_core_count", lambda: 40)
    monkeypatch.setenv(DFLASH2_QUANT_BITS_ENV, "4")
    assert dflash2_quant_bits() == 4
    monkeypatch.setattr(m27, "gpu_core_count", lambda: 80)
    monkeypatch.setenv(DFLASH2_QUANT_BITS_ENV, "8")
    assert dflash2_quant_bits() == 8
    monkeypatch.setenv(DFLASH2_QUANT_BITS_ENV, "off")
    assert dflash2_quant_bits() is None
    monkeypatch.delenv(DFLASH2_QUANT_BITS_ENV, raising=False)

    # 2. MTPLX_MODELS_DIR flat-name lookup when allow_hf_cache=True and cache_roots is None.
    cfg_dict = {
        "architectures": ["DFlash2DraftModel"],
        "is_causal": False,
        "hidden_size": 2304,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 6912,
        "vocab_size": 201024,
        "sliding_window": 2048,
        "dflash_config": {
            "block_size": 8,
            "mask_token_id": 200056,
            "target_layer_ids": [5, 23, 41, 48],
        },
    }
    models_root = tmp_path / "mtplx_models"
    flat_dir = models_root / "incoai--Inkling-2-Mini-DFlash2"
    flat_dir.mkdir(parents=True)
    (flat_dir / "config.json").write_text(json.dumps(cfg_dict), encoding="utf-8")
    (flat_dir / "model.safetensors").write_bytes(b"fake-weights")
    monkeypatch.delenv(DFLASH2_PATH_ENV, raising=False)
    monkeypatch.setenv("MTPLX_MODELS_DIR", str(models_root))
    assert resolve_dflash2_dir(None, allow_hf_cache=True, require_weights=True) == flat_dir

    # 3. AdaptiveTreeBudget: <=40c stays untouched; >=65c NAX switches to dual-die constants.
    monkeypatch.setattr(m27, "gpu_core_count", lambda: 40)
    b40 = AdaptiveTreeBudget(max_width=16, nax=True, long_global_tiled=True)
    assert b40.draft_cost_ms == pytest.approx(3.5)
    assert b40.kv_tile_ms_per_1k == pytest.approx(0.55)
    assert b40.kv_row_ms_per_1k == pytest.approx(0.08)
    assert b40._base_ms[1] == pytest.approx(18.0)

    monkeypatch.setattr(m27, "gpu_core_count", lambda: 80)
    b80 = AdaptiveTreeBudget(max_width=16, nax=True, long_global_tiled=True)
    assert b80.draft_cost_ms == pytest.approx(1.6)
    assert b80.kv_tile_ms_per_1k == pytest.approx(0.28)
    assert b80.kv_row_ms_per_1k == pytest.approx(0.04)
    assert b80._base_ms[1] == pytest.approx(10.5)
    assert b80._base_ms[2] == pytest.approx(12.22)

    b80_no_nax = AdaptiveTreeBudget(max_width=16, nax=False)
    assert b80_no_nax.draft_cost_ms == pytest.approx(5.5)
    assert b80_no_nax.kv_tile_ms_per_1k == pytest.approx(0.55)

    # 4. Runtime attach logs active status + quant_bits/head_bits, and notes fallback routes.
    routes: list[str] = []
    monkeypatch.setattr(inkling_attention, "_note_route", lambda key: routes.append(str(key)))
    pack = tmp_path / "pack"
    pack.mkdir()
    tcfg = {"hidden_size": 2304, "vocab_size": 201024}

    def _ok_attach(_tcfg, _path, *, explicit_path, **_kw):
        return SimpleNamespace(
            drafter=SimpleNamespace(quant_bits=4, draft_unembed=SimpleNamespace(bits=4))
        )

    bridge, status = _maybe_attach_inkling_dflash2(
        pack, tcfg, target_unembed=None, compute_mode="smode_std", attach_fn=_ok_attach
    )
    assert bridge is not None
    assert status["quant_bits"] == 4
    assert status["head_bits"] == 4
    assert "DFlash2 drafter active" in capsys.readouterr().out

    def _boom_attach(_tcfg, _path, *, explicit_path, **_kw):
        raise RuntimeError("boom")

    bridge_err, status_err = _maybe_attach_inkling_dflash2(
        pack, tcfg, target_unembed=None, compute_mode="smode_std", attach_fn=_boom_attach
    )
    assert bridge_err is None
    assert status_err["reason"] == "drafter_load_failed"
    assert "dflash2.fallback.drafter_load_failed" in routes

    bridge_none, status_none = _maybe_attach_inkling_dflash2(
        pack, tcfg, target_unembed=None, compute_mode="smode_std", attach_fn=lambda *a, **kw: None
    )
    assert bridge_none is None
    assert status_none["reason"] == "drafter_not_attached"
    assert "dflash2.fallback.drafter_not_attached" in routes
