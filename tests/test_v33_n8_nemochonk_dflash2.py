"""Tests for the 3-item NemoChonk-Nano DFlash2 block-drafter architecture support.

Covers:
1. conv_kernel_size=4 (spec parsing, reference _GatedConv, Metal gated_conv_causal)
2. no_rope_layers=[4] (spec parsing, reference _ContextAttention, Metal qkv/kv_split_norm_rope)
3. tap_mode="block_readout" (spec parsing, round-trip serialization, NemoChonk target taps)
4. Zero regression on Qwen4/Inkling conv_kernel_size=2 configs
5. End-to-end NemoChonk target + 5L Nano-style DFlash2 drafter reference vs FastBlockDrafterRuntime parity
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx.block_draft import BlockDrafter, DrafterSpecError, ProposalHead, TargetHead, spec_from_config
from mtplx.block_draft.kernels import (
    gated_conv_causal,
    kv_split_norm_rope,
    metal_propose_kernels_available,
    qkv_split_norm_rope,
)
from mtplx.block_draft.model import _GatedConv
from mtplx.block_draft.runtime import FastBlockDrafterRuntime
from mtplx.models.nemochonk import Model, ModelArgs


def _nano_dflash2_config(
    *,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
    vocab_size: int = 128,
    num_target_layers: int = 40,
    target_layer_ids: list[int] | None = None,
    sliding_window: int = 16,
    block_size: int = 4,
) -> dict:
    return {
        "model_type": "nemochonk",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        "num_hidden_layers": 5,
        "num_target_layers": num_target_layers,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "sliding_window": sliding_window,
        "is_causal": False,
        "dflash_config": {
            "block_size": block_size,
            "mask_token_id": vocab_size - 1,
            "target_layer_ids": target_layer_ids or [0, 10, 19, 29, 39],
            "selector_top_k": 4,
            "selector_rank": 8,
            "conv_kernel_size": 4,
            "conv_group_size": 16,
            "no_rope_layers": [4],
            "tap_mode": "block_readout",
        },
    }


def _rms_norm_np(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    w64 = w.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    return (x64 * inv) * w64


def test_nano_dflash2_spec_parsing_and_roundtrip() -> None:
    cfg = _nano_dflash2_config()
    spec = spec_from_config(cfg)

    assert spec.head is ProposalHead.PAIRWISE
    assert spec.conv_kernel == 4
    assert spec.conv_group == 16
    assert spec.tap_mode == "block_readout"
    assert spec.tap_layers == (0, 10, 19, 29, 39)
    assert [i for i, layer in enumerate(spec.layers) if not layer.use_rope] == [4]
    assert [layer.use_rope for layer in spec.layers] == [True, True, True, True, False]
    assert [layer.window for layer in spec.layers] == [16, 16, 16, 16, None]

    # Round-trip serialization preserves all 3 Nano fields.
    serialized = spec.to_config_dict()
    assert serialized["no_rope_layers"] == [4]
    dcfg = serialized["block_drafting"]
    assert dcfg["conv_kernel_size"] == 4
    assert dcfg["tap_mode"] == "block_readout"
    spec2 = spec_from_config(serialized)
    assert spec2 == spec

    # Validation errors on invalid no_rope_layers, tap_mode, or conv_kernel_size.
    bad_rope = _nano_dflash2_config()
    bad_rope["dflash_config"]["no_rope_layers"] = [5]
    with pytest.raises(DrafterSpecError, match="no_rope_layers"):
        spec_from_config(bad_rope)

    bad_tap = _nano_dflash2_config()
    bad_tap["dflash_config"]["tap_mode"] = "unknown_mode"
    with pytest.raises(DrafterSpecError, match="tap_mode"):
        spec_from_config(bad_tap)

    bad_k = _nano_dflash2_config()
    bad_k["dflash_config"]["conv_kernel_size"] = 3
    with pytest.raises(DrafterSpecError, match="two-tap or four-tap convolutions"):
        spec_from_config(bad_k)


def test_qwen4_inkling_spec_zero_regression_serialization() -> None:
    qwen_cfg = {
        "model_type": "qwen3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "num_hidden_layers": 2,
        "num_target_layers": 4,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": 6,
        "is_causal": False,
        "dflash_config": {
            "block_size": 4,
            "mask_token_id": 127,
            "target_layer_ids": [0, 2],
            "selector_top_k": 4,
            "selector_rank": 8,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
        },
    }
    spec = spec_from_config(qwen_cfg)
    assert spec.conv_kernel == 2
    assert spec.tap_mode is None
    assert all(layer.use_rope for layer in spec.layers)
    serialized = spec.to_config_dict()
    assert "no_rope_layers" not in serialized
    assert "tap_mode" not in serialized["block_drafting"]


def test_dflash2_conv_k4_and_nope_layer_metal_kernel_parity() -> None:
    assert metal_propose_kernels_available(128, mx.bfloat16)

    # 1. Conv kernel=4 parity: Metal gated_conv_causal vs reference _GatedConv.
    mx.random.seed(13)
    width, group, kernel, b_len = 64, 16, 4, 8
    conv = _GatedConv(width, kernel, group)
    conv.update(
        tree_unflatten(
            [(k, (mx.random.normal(v.shape) * 0.2).astype(mx.bfloat16)) for k, v in tree_flatten(conv.parameters())]
        )
    )
    x = (mx.random.normal((1, b_len, width)) * 0.4).astype(mx.bfloat16)
    res = (mx.random.normal((1, b_len, width)) * 0.4).astype(mx.bfloat16)
    mx.eval(conv.parameters(), x, res)

    k_dyn = conv.kernels(x)
    for side in (0, 1):
        ref_no_res = conv.convolve(x, k_dyn, side)
        got_no_res = gated_conv_causal(
            x, conv.base, k_dyn, side=side, kernel_size=kernel, group_size=group
        )
        got_with_res = gated_conv_causal(
            x, conv.base, k_dyn, side=side, kernel_size=kernel, group_size=group, residual=res
        )
        mx.eval(ref_no_res, got_no_res, got_with_res)

        np.testing.assert_allclose(
            np.array(got_no_res.astype(mx.float32)),
            np.array(ref_no_res.astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )
        np.testing.assert_allclose(
            np.array(got_with_res.astype(mx.float32)),
            np.array((res + ref_no_res).astype(mx.float32)),
            atol=2e-2,
            rtol=2e-2,
        )

    # 2. use_rope=False parity in qkv_split_norm_rope and kv_split_norm_rope (position invariant!).
    rng = np.random.default_rng(77)
    hq, hkv, d, b = 4, 2, 128, 6
    qkv_np = rng.normal(0.0, 0.5, size=(1, b, (hq + 2 * hkv) * d)).astype(np.float32)
    qw_np = (1.0 + rng.normal(0.0, 0.1, size=(d,))).astype(np.float32)
    kw_np = (1.0 + rng.normal(0.0, 0.1, size=(d,))).astype(np.float32)

    qkv = mx.array(qkv_np, dtype=mx.bfloat16)
    qw = mx.array(qw_np, dtype=mx.bfloat16)
    kw = mx.array(kw_np, dtype=mx.bfloat16)

    q0, k0, v0 = qkv_split_norm_rope(
        qkv, qw, kw, mx.array([0], dtype=mx.int32),
        num_heads=hq, num_kv_heads=hkv, head_dim=d, rms_eps=1e-5, rope_base=1e6, use_rope=False,
    )
    q512, k512, v512 = qkv_split_norm_rope(
        qkv, qw, kw, mx.array([512], dtype=mx.int32),
        num_heads=hq, num_kv_heads=hkv, head_dim=d, rms_eps=1e-5, rope_base=1e6, use_rope=False,
    )
    q_rot, k_rot, _ = qkv_split_norm_rope(
        qkv, qw, kw, mx.array([512], dtype=mx.int32),
        num_heads=hq, num_kv_heads=hkv, head_dim=d, rms_eps=1e-5, rope_base=1e6, use_rope=True,
    )
    mx.eval(q0, k0, v0, q512, k512, v512, q_rot, k_rot)

    # Position-invariant when use_rope=False.
    np.testing.assert_array_equal(np.array(q0.astype(mx.float32)), np.array(q512.astype(mx.float32)))
    np.testing.assert_array_equal(np.array(k0.astype(mx.float32)), np.array(k512.astype(mx.float32)))
    # Distinct from RoPE-enabled at pos=512.
    assert np.max(np.abs(np.array(q512.astype(mx.float32)) - np.array(q_rot.astype(mx.float32)))) > 0.1

    # Exact FP64 RMSNorm parity without rotation.
    qkv_bf = np.array(qkv.astype(mx.float32), dtype=np.float64)[0]
    q_in = qkv_bf[:, : hq * d].reshape(b, hq, d)
    k_in = qkv_bf[:, hq * d : (hq + hkv) * d].reshape(b, hkv, d)
    v_in = qkv_bf[:, (hq + hkv) * d :].reshape(b, hkv, d)
    exp_q = _rms_norm_np(q_in, np.array(qw.astype(mx.float32)), 1e-5)
    exp_k = _rms_norm_np(k_in, np.array(kw.astype(mx.float32)), 1e-5)
    np.testing.assert_allclose(np.array(q0.astype(mx.float32))[0], exp_q, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.array(k0.astype(mx.float32))[0], exp_k, atol=2e-2, rtol=2e-2)
    np.testing.assert_allclose(np.array(v0.astype(mx.float32))[0], v_in, atol=1e-5, rtol=1e-5)

    # Same check for kv_split_norm_rope(use_rope=False).
    kv_bf = qkv[:, :, hq * d :]
    kv_k0, kv_v0 = kv_split_norm_rope(
        kv_bf, kw, mx.array([0], dtype=mx.int32),
        num_kv_heads=hkv, head_dim=d, rms_eps=1e-5, rope_base=1e6, use_rope=False,
    )
    kv_k512, kv_v512 = kv_split_norm_rope(
        kv_bf, kw, mx.array([512], dtype=mx.int32),
        num_kv_heads=hkv, head_dim=d, rms_eps=1e-5, rope_base=1e6, use_rope=False,
    )
    mx.eval(kv_k0, kv_v0, kv_k512, kv_v512)
    np.testing.assert_array_equal(np.array(kv_k0.astype(mx.float32)), np.array(kv_k512.astype(mx.float32)))
    np.testing.assert_allclose(
        np.array(kv_k0.astype(mx.float32))[0].transpose(1, 0, 2),
        exp_k,
        atol=2e-2,
        rtol=2e-2,
    )


def test_dflash2_nano_3_item_end_to_end_with_fast_runtime_and_nemochonk_target() -> None:
    # Build synthetic NemoChonk target (5 blocks: M-, M, *E, ME, M-) and tap blocks [0, 2, 4]
    # using tap_mode="block_readout", feeding a 5L Nano-style DFlash2 drafter
    # (conv_kernel_size=4, no_rope_layers=[4], tap_mode="block_readout", head_dim=128).
    hidden = 128
    vocab = 192
    tap_ids = [0, 2, 4]

    target_args = ModelArgs(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=256,
        hybrid_layer_pattern="M-M*EMEM-",
        gdp_n_qk_heads=2,
        gdp_n_v_heads=4,
        gdp_qk_head_dim=32,
        gdp_v_head_dim=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=64,
        dsa_index_n_heads=2,
        dsa_index_head_dim=64,
        dsa_topk=4,
        moe_num_experts=4,
        moe_num_experts_per_tok=2,
        moe_latent_dim=64,
        moe_expert_hidden_dim=128,
        moe_experts_format="dense",
        mtp_num_layers=0,
    )
    mx.random.seed(51)
    target = Model(target_args)
    target.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * 0.06).astype(mx.bfloat16) if v.ndim >= 2 else v)
                for k, v in tree_flatten(target.parameters())
            ]
        )
    )
    mx.eval(target.parameters())

    dflash_cfg = _nano_dflash2_config(
        hidden_size=hidden,
        intermediate_size=256,
        num_heads=2,
        num_kv_heads=1,
        head_dim=128,
        vocab_size=vocab,
        num_target_layers=5,
        target_layer_ids=tap_ids,
        sliding_window=16,
        block_size=4,
    )
    spec = spec_from_config(dflash_cfg)
    drafter = BlockDrafter(spec)
    drafter.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16))
                for k, v in tree_flatten(drafter.parameters())
            ]
        )
    )
    mx.eval(drafter.parameters())

    # Confirm layer 4 is NoPE while layers 0..3 have RoPE.
    assert [l.self_attn.use_rope for l in drafter.layers] == [True, True, True, True, False]

    # Collect target block_readout taps for a 6-token prompt.
    prompt = mx.array([[4, 9, 14, 19, 24, 29]], dtype=mx.int32)
    t_cache = target.make_cache()
    taps: dict[int, mx.array | None] = {idx: None for idx in tap_ids}
    _ = target(prompt, cache=t_cache, taps=taps, tap_mode=spec.tap_mode)
    concat_taps = mx.concatenate(
        [taps[idx][0].astype(mx.bfloat16) for idx in tap_ids], axis=-1
    )
    mx.eval(concat_taps)

    target_head = TargetHead(target)
    anchor_id = 33

    # Reference BlockDrafter path.
    ctx_ref = drafter.new_ring()
    drafter.observe(ctx_ref, concat_taps, 0)
    ref_prop = drafter.propose(ctx_ref, anchor_id, target_head)

    # FastBlockDrafterRuntime path (Metal kernels with conv_kernel=4 + layer 4 use_rope=False).
    fast_rt = FastBlockDrafterRuntime(drafter, target_head)
    fast_ring = fast_rt.new_ring()
    fast_rt.observe(fast_ring, concat_taps, 0)
    fast_prop = fast_rt.propose(fast_ring, anchor_id)

    np.testing.assert_array_equal(
        np.sort(fast_prop.candidates, axis=-1),
        np.sort(ref_prop.candidates, axis=-1),
    )
    # Match transitions aligned by candidate ID order.
    for row in range(ref_prop.candidates.shape[0]):
        ref_map = {int(c): j for j, c in enumerate(ref_prop.candidates[row])}
        fast_map = {int(c): j for j, c in enumerate(fast_prop.candidates[row])}
        assert set(ref_map.keys()) == set(fast_map.keys())
        for cid in ref_map:
            if row == 0:
                np.testing.assert_allclose(
                    fast_prop.transitions[row, 0, fast_map[cid]],
                    ref_prop.transitions[row, 0, ref_map[cid]],
                    atol=5e-2,
                    rtol=5e-2,
                )
            else:
                prev_ref = {int(c): j for j, c in enumerate(ref_prop.candidates[row - 1])}
                prev_fast = {int(c): j for j, c in enumerate(fast_prop.candidates[row - 1])}
                for sid in prev_ref:
                    np.testing.assert_allclose(
                        fast_prop.transitions[row, prev_fast[sid], fast_map[cid]],
                        ref_prop.transitions[row, prev_ref[sid], ref_map[cid]],
                        atol=5e-2,
                        rtol=5e-2,
                    )


def test_block_draft_target_adapter_nemochonk_verify_partial_rollback_and_next_token() -> None:
    """Real BlockDraftTargetAdapter prefill -> verify -> partial rejection -> next token on Nano."""
    from types import SimpleNamespace
    from mtplx.block_draft.chain import Sampler
    from mtplx.block_draft.serve_loop import BlockDraftTargetAdapter

    args = ModelArgs(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        hybrid_layer_pattern="M-*E",
        gdp_n_qk_heads=2,
        gdp_n_v_heads=4,
        gdp_qk_head_dim=16,
        gdp_v_head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        dsa_index_n_heads=2,
        dsa_index_head_dim=32,
        dsa_topk=4,
        moe_num_experts=4,
        moe_num_experts_per_tok=2,
        moe_latent_dim=32,
        moe_expert_hidden_dim=64,
        moe_experts_format="dense",
        mtp_num_layers=0,
    )
    mx.random.seed(131)
    model = Model(args)
    model.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * 0.08).astype(v.dtype) if v.ndim >= 2 else v)
                for k, v in tree_flatten(model.parameters())
            ]
        )
    )
    mx.eval(model.parameters())

    rt = SimpleNamespace(model=model, make_cache=model.make_cache)
    adapter = BlockDraftTargetAdapter(
        rt,
        tap_layers=[0, 1],
        block_size=4,
        compiled_verify=False,
        native_verify=False,
    )
    assert adapter.is_nemochonk is True
    assert adapter.tap_mode == "block_readout"

    prompt = [1, 2, 3, 4]
    last_logits, prompt_taps = adapter.prefill(prompt, tail=4, reserve_tokens=16)
    mx.eval(last_logits, prompt_taps)
    assert last_logits.shape == (args.vocab_size,)
    assert prompt_taps.shape == (4, 2 * args.hidden_size)
    assert adapter.length == 4

    # Verify a 4-token candidate block with Nano native sampler (min_p=0.005, top_k=0)
    # and partially reject (keep=2 of 4), then advance one next token!
    nano_sampler = Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    step = adapter.verify([3, 5, 7, 11], sampler=nano_sampler, committed_tokens=4)
    assert step.logits.shape == (4, args.vocab_size)
    assert step.logits.dtype == mx.float32
    assert step.taps.shape == (4, 2 * args.hidden_size)
    assert step.read_plan is None  # min_p=0.005 must not bypass through step_read

    adapter.commit(2, committed_tokens=4)
    assert adapter.length == 6
    assert adapter.cache[0].offset == 6
    assert adapter.cache[1].offset == 6

    next_step = adapter.verify([9], sampler=nano_sampler, committed_tokens=6)
    adapter.commit(1, committed_tokens=6)
    assert adapter.length == 7

    # Exact parity against clean single-shot forward on [1, 2, 3, 4, 3, 5, 9]!
    clean_cache = model.make_cache()
    clean_logits = model(mx.array([[1, 2, 3, 4, 3, 5, 9]], dtype=mx.int32), cache=clean_cache)
    mx.eval(next_step.logits, clean_logits)
    np.testing.assert_allclose(
        np.array(next_step.logits[0]),
        np.array(clean_logits[0, -1]),
        atol=5e-3,
        rtol=5e-3,
    )


def test_native_min_p_0005_preserved_across_sampling_and_block_draft() -> None:
    """Verify min_p=0.005 filters logits [0, -6] -> [1.0, 0.0] end-to-end."""
    from mtplx.block_draft.chain import (
        Sampler,
        batched_target_distributions,
        target_rows,
    )
    from mtplx.block_draft.serve_loop import (
        VerifyStepResult,
        _accept_verify_step,
        _sample_single_row,
        _to_sampler,
        _to_sampler_config,
    )
    from mtplx.sampling import SamplerConfig, SparseDistribution, distribution_from_logits

    cfg = SamplerConfig(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    s = _to_sampler(cfg)
    assert s.min_p == pytest.approx(0.005)
    assert _to_sampler_config(s).min_p == pytest.approx(0.005)

    # 1. sampling.distribution_from_logits([0, -6], T=1, top_p=1, top_k=0, min_p=0.005) == [1.0, 0.0].
    logits_np = np.array([0.0, -6.0], dtype=np.float32)
    probs = distribution_from_logits(logits_np, cfg)
    np.testing.assert_allclose(probs, np.array([1.0, 0.0], dtype=np.float64), atol=0.0)

    # 2. block_draft.chain.target_rows & batched_target_distributions with top_k=2, min_p=0.005.
    logits_mx = mx.array([[0.0, -6.0]], dtype=mx.float32)
    s_k2 = Sampler(temperature=1.0, top_p=1.0, top_k=2, min_p=0.005)
    rows = target_rows(logits_mx, s_k2)
    assert len(rows) == 1
    assert rows[0].probability(0) == pytest.approx(1.0)
    assert rows[0].probability(1) == pytest.approx(0.0)

    b_ids, b_probs = batched_target_distributions(logits_mx, s_k2)
    mx.eval(b_ids, b_probs)
    b_map = {int(i): float(p) for i, p in zip(b_ids[0].tolist(), b_probs[0].tolist())}
    assert b_map[0] == pytest.approx(1.0)
    assert b_map[1] == pytest.approx(0.0)

    # 3. _sample_single_row & _accept_verify_step never pick filtered token 1 across 200 draws.
    rng = np.random.default_rng(2026)
    for _ in range(200):
        assert _sample_single_row(logits_mx[0], s, rng) == 0

    step = VerifyStepResult(
        logits=mx.array([[0.0, -6.0], [0.0, -6.0]], dtype=mx.float32),
        taps=mx.zeros((2, 4), dtype=mx.float32),
        route="eager",
    )
    q_rows = [SparseDistribution(np.array([0, 1]), np.array([0.5, 0.5]), 2)]
    outcome = _accept_verify_step([1], q_rows, step, s, rng)
    # Token 1 has p(1)=0.0 under min_p=0.005, so draft [1] MUST be rejected with accept_prob=0.0 and replaced by 0!
    assert outcome.accepted == 0
    assert outcome.next_token == 0
    assert outcome.accept_probabilities == (0.0,)
