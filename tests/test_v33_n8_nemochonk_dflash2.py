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
    assert step.route == "eager"
    assert next_step.route == "eager"
    assert adapter.eager_verify_rounds == 2
    assert adapter.compiled_verify_rounds == 0
    assert adapter.native_verify_rounds == 0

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


def test_block_draft_nemochonk_compiled_and_native_verify_parity_and_min_p_on_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Nano compiled/native DFlash2 verify parity across keep=0..4 and on-device min_p=0.005."""
    from types import SimpleNamespace
    from mtplx.block_draft.chain import Sampler
    from mtplx.block_draft import serve_loop as sl
    from mtplx.block_draft.serve_loop import (
        BlockDraftTargetAdapter,
        VerifyStepResult,
        _accept_verify_step,
        _nemochonk_on_device_accept,
        _sample_single_row,
        generate_block_draft,
    )
    from mtplx.sampling import SparseDistribution

    # Guard against any fallback to the CPU's sampler on the Nano hot path.
    def _forbid_host_distribution(*_args, **_kwargs):
        raise AssertionError("Nano default sampler must stay on-device without NumPy logits copy")

    monkeypatch.setattr("mtplx.generation._distribution_from_mlx_logits", _forbid_host_distribution)

    # 1. On-device min_p=0.005 filtering for [0.0, -6.0] -> [1.0, 0.0] with zero host fallback.
    nano_sampler = Sampler(temperature=1.0, top_p=1.0, top_k=0, min_p=0.005)
    logits_mx = mx.array([[0.0, -6.0], [0.0, -6.0]], dtype=mx.float32)
    rng = np.random.default_rng(2026)
    for _ in range(32):
        assert _sample_single_row(logits_mx[0], nano_sampler, rng) == 0
    step_probe = VerifyStepResult(
        logits=logits_mx,
        taps=mx.zeros((2, 4), dtype=mx.float32),
        route="compiled",
    )
    q_rows_probe = [SparseDistribution(np.array([0, 1]), np.array([0.5, 0.5]), 2)]
    outcome_probe = _accept_verify_step([1], q_rows_probe, step_probe, nano_sampler, rng)
    assert outcome_probe.accepted == 0
    assert outcome_probe.next_token == 0
    assert outcome_probe.accept_probabilities == (0.0,)

    dec_mx, alpha_mx, ok_mx = _nemochonk_on_device_accept(
        logits_mx,
        mx.array([1], dtype=mx.int32),
        mx.array([[0, 1]], dtype=mx.int32),
        mx.array([[0.5, 0.5]], dtype=mx.float32),
        nano_sampler,
        mx.array([0.5], dtype=mx.float32),
        mx.array([0.5], dtype=mx.float32),
    )
    mx.eval(dec_mx, alpha_mx, ok_mx)
    assert bool(ok_mx.item()) is True
    assert [int(x) for x in dec_mx.tolist()] == [0, 0]
    assert float(alpha_mx[0].item()) == pytest.approx(0.0)

    # 2. Build tiny Nano model (M-*E: layer 0 GDP, layer 1 DSA+MoE) for keep=0..4 parity.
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

    prompt = [1, 2, 3, 4]
    block = [3, 5, 7, 11]
    q_ids_mx = mx.array([[5, 6, 7, 8], [7, 8, 9, 10], [11, 12, 13, 14]], dtype=mx.int32)
    q_probs_mx = mx.full((3, 4), 0.25, dtype=mx.float32)
    u_acc_mx = mx.array([0.3, 0.4, 0.5], dtype=mx.float32)
    u_smp_mx = mx.array([0.2], dtype=mx.float32)

    # 2a. Unmocked CPU compiled verify + fused on-device min_p=0.005 accept across keep=0..4.
    for keep in range(5):
        rt = SimpleNamespace(model=model, make_cache=model.make_cache)
        adapter = BlockDraftTargetAdapter(rt, tap_layers=[0, 1], block_size=4)
        assert adapter.is_nemochonk is True
        adapter.prefill(prompt, tail=4, reserve_tokens=16)
        assert adapter._can_compile_verify is True
        assert adapter.cache[1].tensor_offset_active is True

        step = adapter.verify(
            block,
            sampler=nano_sampler,
            committed_tokens=4,
            q_ids=q_ids_mx,
            q_probs=q_probs_mx,
            u_accept=u_acc_mx,
            u_sample=u_smp_mx,
            accept_vocab_size=args.vocab_size,
        )
        assert step.route == "compiled"
        assert step.read_plan is None
        assert step.fused_accept_decision is not None
        assert step.fused_accept_ok is not None and bool(step.fused_accept_ok.item()) is True
        assert adapter.compiled_verify_rounds == 1
        assert adapter.eager_verify_rounds == 0

        adapter.commit(keep, committed_tokens=4)
        assert adapter.length == 4 + keep
        assert adapter.cache[0].offset == 4 + keep
        assert adapter.cache[1].offset == 4 + keep
        assert adapter.cache[0].ssm_snapshots is None
        assert adapter.cache[0].conv_history is None

        next_step = adapter.verify([9], sampler=nano_sampler, committed_tokens=4 + keep)
        assert next_step.route == "compiled"
        adapter.commit(1, committed_tokens=4 + keep)
        assert adapter.length == 5 + keep
        assert adapter.eager_verify_rounds == 0

        seq = [*prompt, *block[:keep], 9]
        clean_logits = model(mx.array([seq], dtype=mx.int32), cache=model.make_cache())
        mx.eval(next_step.logits, clean_logits)
        np.testing.assert_allclose(
            np.array(next_step.logits[0]),
            np.array(clean_logits[0, -1]),
            atol=5e-3,
            rtol=5e-3,
        )

    # 2b. Native ReplaySite contract across keep=0..4: native_verify_rounds > 0, eager == 0.
    class _MockNativeTicket:
        def __init__(self, *, native: bool, outputs: Any = None, kind: str = "replay") -> None:
            self.native = native
            self.outputs = outputs
            self.kind = kind
            self.finished = False

        def finish(self, _outputs: Any) -> None:
            self.finished = True

        def abandon(self, *_args: Any) -> None:
            raise AssertionError("ReplaySite ticket unexpectedly abandoned")

    class _MockNativeSite:
        def __init__(self, adapter_ref: list[BlockDraftTargetAdapter]) -> None:
            self._adapter_ref = adapter_ref
            self.seen_windows: list[Any] = []
            self.native_hits = 0
            self.plan_calls = 0

        def declined(self) -> bool:
            return False

        def quiet_start(self, _committed: int, _family: Any) -> bool:
            return False

        def plan(self, _geometry: Any, *, quiet: bool = False, family: Any = None) -> bool:
            self.plan_calls += 1
            return True

        def begin(
            self,
            _geometry: Any,
            inputs: list[mx.array],
            *,
            windows: Any = None,
            **_kwargs: Any,
        ) -> _MockNativeTicket:
            self.seen_windows.append(windows)
            adp = self._adapter_ref[0]
            # Execute the recorded compiled program directly on the fresh inputs,
            # verifying every state input, rollback output, and DSA window contract.
            width_now = int(inputs[0].shape[1])
            prog_fn = None
            prog_host = None
            for k_prog, (c_fn, c_host) in adp._compiled_programs.items():
                if int(k_prog[0]) == width_now:
                    prog_fn, prog_host = c_fn, c_host
            assert prog_fn is not None and prog_host is not None
            sl._clear_shadow_refs(adp._shadow, adp._state_plan)
            prog_host["active_shadow"] = adp._shadow
            try:
                outs = prog_fn(*inputs)
            finally:
                prog_host["active_shadow"] = None
                sl._clear_shadow_refs(adp._shadow, adp._state_plan)
            mx.eval(*outs)
            self.native_hits += 1
            return _MockNativeTicket(native=True, outputs=outs, kind="native")

    monkeypatch.setattr(sl, "_gpu_native_verify_device_ready", lambda: True)
    for keep in range(5):
        adp_holder: list[BlockDraftTargetAdapter] = []
        mock_site = _MockNativeSite(adp_holder)
        rt_nat = SimpleNamespace(
            model=model,
            make_cache=model.make_cache,
            _mtplx_block_draft_verify_site=mock_site,
        )
        adp = BlockDraftTargetAdapter(
            rt_nat, tap_layers=[0, 1], block_size=4, verify_quiet=False
        )
        adp_holder.append(adp)
        adp.prefill(prompt, tail=4, reserve_tokens=16)
        assert adp._can_compile_verify is True
        assert adp._verify_site is mock_site

        # Round 1 traces compiled program & populates capture_schema; keep=0 rewinds to prompt.
        s_warm = adp.verify(
            block,
            sampler=nano_sampler,
            committed_tokens=4,
            q_ids=q_ids_mx,
            q_probs=q_probs_mx,
            u_accept=u_acc_mx,
            u_sample=u_smp_mx,
            accept_vocab_size=args.vocab_size,
        )
        assert s_warm.route == "compiled"
        adp.commit(0, committed_tokens=4)

        # Round 2 enters native ReplaySite route!
        s_nat = adp.verify(
            block,
            sampler=nano_sampler,
            committed_tokens=4,
            q_ids=q_ids_mx,
            q_probs=q_probs_mx,
            u_accept=u_acc_mx,
            u_sample=u_smp_mx,
            accept_vocab_size=args.vocab_size,
        )
        assert s_nat.route == "native"
        assert adp.native_verify_rounds == 1
        assert adp.eager_verify_rounds == 0
        assert mock_site.native_hits == 1
        # Confirm DSA state windows cover both kv_cache and idx_k_cache on axis 1.
        dsa_windows = mock_site.seen_windows[-1]
        assert dsa_windows and len(dsa_windows) == 2
        assert all(w[1] == 1 and w[3] == 4 for w in dsa_windows)

        adp.commit(keep, committed_tokens=4)
        assert adp.length == 4 + keep
        assert adp.cache[0].offset == 4 + keep
        assert adp.cache[1].offset == 4 + keep

        # Verify next token and compare logits against clean single-shot forward.
        s_next = adp.verify([9], sampler=nano_sampler, committed_tokens=4 + keep)
        adp.commit(1, committed_tokens=4 + keep)
        assert adp.eager_verify_rounds == 0

        seq = [*prompt, *block[:keep], 9]
        clean_logits = model(mx.array([seq], dtype=mx.int32), cache=model.make_cache())
        mx.eval(s_next.logits, clean_logits)
        np.testing.assert_allclose(
            np.array(s_next.logits[0]),
            np.array(clean_logits[0, -1]),
            atol=5e-3,
            rtol=5e-3,
        )

    # 3. End-to-end generate_block_draft on Nano default sampler (compiled + fused on-device accept, 0 eager).
    monkeypatch.setattr(sl, "_gpu_native_verify_device_ready", lambda: False)
    dflash_cfg = _nano_dflash2_config(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_heads=2,
        num_kv_heads=1,
        head_dim=32,
        vocab_size=args.vocab_size,
        num_target_layers=2,
        target_layer_ids=[0, 1],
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

    rt_e2e = SimpleNamespace(model=model, make_cache=model.make_cache)
    drafter_rt = FastBlockDrafterRuntime(drafter, TargetHead(model))
    final_state: dict = {}
    res = generate_block_draft(
        rt_e2e,
        prompt,
        drafter_rt=drafter_rt,
        sampler=nano_sampler,
        max_tokens=10,
        seed=42,
        stop_token_ids=frozenset(),
        capture_final_state=True,
        final_state_out=final_state,
    )
    assert len(res.tokens) == 10
    assert res.rounds > 0
    assert res.compiled_verify_rounds == res.rounds
    assert res.eager_verify_rounds == 0
    assert res.extra["fused_sampled_accept_rounds"] == res.rounds
    assert res.extra["batched_accept_rounds"] == res.rounds
    demoted = final_state.get("trunk_cache")
    assert demoted is not None and len(demoted) == 2
    kept = len(prompt) + len(res.tokens) - 1  # the last token stays unread
    assert demoted[0].offset == kept
    assert demoted[1].offset == kept
    assert demoted[1].tensor_offset_active is False
    assert final_state.get("ring") is not None
    assert final_state["ring"].end == kept


def test_nemochonk_fused_observe_boundary_preserves_full_layer_prefix() -> None:
    """P1 within #2: straddling 4,096 full-layer capacity never overwrites committed history."""
    from mlx.utils import tree_flatten, tree_unflatten

    from tests.test_v33_n8_nemochonk_model import _init_random_model, _tiny_args

    model = _init_random_model(_tiny_args(hybrid_layer_pattern="M-*E"), seed=131)
    spec = spec_from_config(
        _nano_dflash2_config(
            num_heads=2,
            num_kv_heads=1,
            head_dim=32,
            vocab_size=192,
            num_target_layers=2,
            target_layer_ids=[0, 1],
            sliding_window=4096,
            block_size=16,
        )
    )
    dr = BlockDrafter(spec)
    dr.update(
        tree_unflatten(
            [
                (k, (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16))
                for k, v in tree_flatten(dr.parameters())
            ]
        )
    )
    mx.eval(dr.parameters())
    drafter_rt = FastBlockDrafterRuntime(dr, TargetHead(model))

    # 512 prompt + 8192 answer allowance -> capacities (4112, 4112, 4112, 4112, 4096).
    ring = drafter_rt.new_ring(
        initial_capacity=min(512 + 8192 + 16, max(4096, 512 + 2048)),
        headroom=16,
    )
    assert ring.layer_capacities == (4112, 4112, 4112, 4112, 4096)
    assert ring.unbounded_capacity == 4096
    assert ring.capacity == 4096
    assert ring.fits_fused_observe(4080, 16) is True
    assert ring.fits_fused_observe(4090, 16) is False

    mx.random.seed(24)
    drafter_rt.observe(ring, mx.random.normal((4090, 128)).astype(mx.bfloat16), 0, sync=True)
    prev = mx.random.normal((16, 128)).astype(mx.bfloat16)
    clean = ring.clone()
    drafter_rt.observe(clean, prev[:1], 4090, sync=True)

    # 1. Fused chain path at 4090 + 16 with 1 row kept must fall back cleanly with 0 changed rows.
    ring_chain = ring.clone()
    ring_chain.end = 4091
    kw = dict(
        greedy=False,
        uniforms=mx.full((15,), 0.49),
        sampler_params=mx.array([1.0, 1.0, 0.0, 0.005]),
        candidates=64,
    )
    _, _, _, q = drafter_rt.propose_with_observe_chain(ring_chain, prev, 4090, 65, **kw)
    _, _, _, q0 = drafter_rt.propose_chain(clean, 65, **kw)
    for lhs, rhs in ((ring_chain.keys, clean.keys), (ring_chain.values, clean.values)):
        changed = [
            int(mx.sum(mx.any(x[:, :, :4090] != y[:, :, :4090], axis=-1)).item())
            for x, y in zip(lhs, rhs)
        ]
        assert changed == [0, 0, 0, 0, 0]
    assert float(mx.max(mx.abs(q - q0)).item()) == 0.0

    # 2. Non-chain propose_with_observe at the same 4090 + 16 boundary also preserves prefix rows.
    ring_plain = ring.clone()
    ring_plain.end = 4091
    prop_fused = drafter_rt.propose_with_observe(ring_plain, prev, 4090, 65, candidates=64)
    prop_clean = drafter_rt.propose(clean, 65, candidates=64)
    for lhs, rhs in ((ring_plain.keys, clean.keys), (ring_plain.values, clean.values)):
        changed = [
            int(mx.sum(mx.any(x[:, :, :4090] != y[:, :, :4090], axis=-1)).item())
            for x, y in zip(lhs, rhs)
        ]
        assert changed == [0, 0, 0, 0, 0]
    np.testing.assert_array_equal(prop_fused.candidates, prop_clean.candidates)
    np.testing.assert_allclose(prop_fused.transitions, prop_clean.transitions, atol=0.0, rtol=0.0)

    # 3. Partially accepted block crossing 4096 (keep=10 -> end=4100) grows only layer 4 to 8192.
    ring_grow = ring.clone()
    clean_grow = ring.clone()
    drafter_rt.observe(clean_grow, prev[:10], 4090, sync=True)
    ring_grow.end = 4100
    _, _, _, qg = drafter_rt.propose_with_observe_chain(ring_grow, prev, 4090, 65, **kw)
    _, _, _, qg0 = drafter_rt.propose_chain(clean_grow, 65, **kw)
    assert ring_grow.layer_capacities == (4112, 4112, 4112, 4112, 8192)
    assert ring_grow.capacity == 8192
    assert ring_grow.fits_fused_observe(4100, 16) is True
    for lhs, rhs in ((ring_grow.keys, clean_grow.keys), (ring_grow.values, clean_grow.values)):
        changed = [
            int(mx.sum(mx.any(x[:, :, :4090] != y[:, :, :4090], axis=-1)).item())
            for x, y in zip(lhs, rhs)
        ]
        assert changed == [0, 0, 0, 0, 0]
    assert float(mx.max(mx.abs(qg - qg0)).item()) == 0.0
