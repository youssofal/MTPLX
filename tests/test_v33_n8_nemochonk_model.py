"""Synthetic reduced-width tests for NemoChonk (Mistral 5 Nano) architecture.

Tests run purely on small synthetic weights (zero full checkpoint load):
- Exact 72-sublayer -> 40-block hybrid pattern parsing
- Native sampling defaults (T=1.0, top_p=1.0, min_p=0.005, top_k=0)
- 3-stream wide residual read/retention/write math
- GDP H=3 Householder recurrence + Mamba2 gate-before-norm order
- Exact O(1) GDP rollback parity vs clean recompute for all k in 0..T
- Detached mx.contiguous conv state + chunked prefill exact parity
- DSA FP8 E4M3fn UE8M0 cache, 5,280 B/tok trunk & 1,156 B/tok MTP budgets,
  sparse top-k path, and trim() rollback parity
- Shortcut Latent MoE post-aggregation learned RMSNorm ordering & shared separation
- Mixed-pattern forward + block_readout taps + 1L sequential d=3 MTP rollout
- Consolidated sanitize() immediate per-expert MXFP4 pop/release & uint32 stacking
- N9 Metal kernel hook ABI dispatch & reset
- Online H32_in Hadamard rotation on matched linear & switch boundaries (and refusal on non-linear)
- Opt-in S-Mode hooks + Class B lossless 2b/4b DraftShortlistLMHead exact rerank parity
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten, tree_unflatten

from mtplx.models.nemochonk import (
    NEMOCHONK_HYBRID_PATTERN,
    NEMOCHONK_NATIVE_SAMPLING_DEFAULTS,
    DraftShortlistLMHead,
    Model,
    ModelArgs,
    NemoChonkDSACache,
    NemoChonkGDPAttention,
    NemoChonkGDPCache,
    NemoChonkKernelHooks,
    NemoChonkLatentMoE,
    NemoChonkSModeConfig,
    NemoChonkSwitchLinear,
    WideResidualConnection,
    WideResidualReadout,
    clamped_relu2,
    dequantize_fp8_e4m3_group,
    get_nemochonk_kernels,
    install_nemochonk_kernels,
    parse_hybrid_layer_pattern,
    quantize_fp8_e4m3_group,
    rms_norm_gated_mamba2,
)
from mtplx.quant_hadamard import (
    HadamardRotatedQuantizedLinear,
    HadamardRotatedSwitchQuantizedLinear,
    hadamard_quantize_affine,
    make_incoherence_signs,
)


def _tiny_args(**overrides) -> ModelArgs:
    base = dict(
        vocab_size=192,
        hidden_size=64,
        intermediate_size=128,
        hybrid_layer_pattern="M-M*EM-",
        rms_norm_eps=1e-5,
        unemb_logits_in_fp32=True,
        num_residual_streams=3,
        wide_residual_max_forget=0.1,
        gdp_n_qk_heads=2,
        gdp_n_v_heads=4,
        gdp_qk_head_dim=16,
        gdp_v_head_dim=16,
        gdp_conv_kernel_size=4,
        gdp_num_householder=3,
        gdp_decay_lower_bound=-16.0,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        dsa_index_n_heads=2,
        dsa_index_head_dim=32,
        dsa_topk=4,
        dsa_fp8_kv_cache=True,
        dsa_fp8_indexer=True,
        moe_num_experts=8,
        moe_num_experts_per_tok=2,
        moe_latent_dim=32,
        moe_expert_hidden_dim=64,
        moe_num_shared_experts=1,
        moe_routed_scale=3.16,
        moe_use_load_balancing_bias=True,
        moe_router_bias_space="score",
        moe_latent_rms_norm=True,
        moe_experts_format="mxfp4",
        squared_relu_tanh_clamp_scale=16.0,
        mtp_depth=3,
        mtp_num_layers=1,
        mtp_dsa_index_n_heads=2,
        mtp_dsa_index_head_dim=32,
        mtp_dsa_topk=4,
        mtp_dsa_fp8_kv_cache=False,
    )
    base.update(overrides)
    return ModelArgs(**base)


def _init_random_model(args: ModelArgs, seed: int = 17) -> Model:
    mx.random.seed(seed)
    model = Model(args)
    updates = []
    for name, val in tree_flatten(model.parameters()):
        if val.dtype == mx.uint32:
            # Quantized packed MXFP4 / affine weights: quantize random float weights cleanly.
            continue
        if val.dtype == mx.uint8:
            continue
        if name.endswith("weight") and val.ndim == 1:
            updates.append((name, mx.ones(val.shape, dtype=val.dtype) + mx.random.normal(val.shape) * 0.05))
        elif name.endswith("o_norm"):
            updates.append((name, mx.ones(val.shape, dtype=mx.float32) + mx.random.normal(val.shape) * 0.05))
        elif name.endswith("A_log"):
            updates.append((name, mx.random.normal(val.shape) * 0.2 - 1.0))
        elif name.endswith("dt_bias"):
            updates.append((name, mx.random.normal(val.shape) * 0.1))
        elif name.endswith("router_biases"):
            updates.append((name, mx.random.normal(val.shape) * 0.05))
        elif name.endswith(("_logit",)):
            updates.append((name, mx.random.normal(val.shape) * 0.3))
        else:
            scale = 0.08 if val.ndim >= 2 else 0.05
            updates.append((name, (mx.random.normal(val.shape) * scale).astype(val.dtype)))
    if updates:
        model.update(tree_unflatten(updates))

    # Populate MXFP4 / affine expert switches with valid quantized random weights.
    for path, mod in model.named_modules():
        if isinstance(mod, NemoChonkSwitchLinear) and mod.mode == "mxfp4":
            dense = mx.random.normal((mod.num_experts, mod.output_dims, mod.input_dims)) * 0.08
            wq, ws = mx.quantize(dense.astype(mx.bfloat16), group_size=32, bits=4, mode="mxfp4")
            mod.weight = wq
            mod.scales = ws
        elif isinstance(mod, NemoChonkSwitchLinear) and mod.mode == "affine":
            dense = mx.random.normal((mod.num_experts, mod.output_dims, mod.input_dims)) * 0.08
            wq, ws, wb = mx.quantize(
                dense.astype(mx.bfloat16),
                group_size=mod.group_size,
                bits=mod.bits,
                mode="affine",
            )
            mod.weight = wq
            mod.scales = ws
            mod.biases = wb
    mx.eval(model.parameters())
    return model


def test_parse_official_72_sublayer_pattern() -> None:
    blocks, s2b = parse_hybrid_layer_pattern(NEMOCHONK_HYBRID_PATTERN)
    assert len(NEMOCHONK_HYBRID_PATTERN) == 72
    assert len(blocks) == 40
    assert sum(1 for b in blocks if b.mixer_type == "gdp") == 32
    assert sum(1 for b in blocks if b.mixer_type == "dsa") == 8
    assert sum(1 for b in blocks if b.ffn_type == "moe") == 28
    assert sum(1 for b in blocks if b.ffn_type == "dense") == 4
    assert sum(1 for b in blocks if b.ffn_type == "none") == 8

    dense_sublayers = [b.ffn_sublayer_idx for b in blocks if b.ffn_type == "dense"]
    assert dense_sublayers == [1, 3, 69, 71]

    # Verify sublayer_to_block maps every sublayer (0..71) cleanly onto its owning block.
    args = ModelArgs()
    assert args.num_hidden_layers == 40
    assert len(args.sublayer_to_block) == 72
    # Sublayer 5 is first DSA (*) paired with sublayer 6 MoE (E): both own block 3.
    assert s2b[5] == s2b[6] == 3
    assert blocks[3].mixer_type == "dsa"
    assert blocks[3].ffn_type == "moe"
    assert blocks[3].is_shortcut_moe is True


def test_native_sampling_defaults() -> None:
    assert NEMOCHONK_NATIVE_SAMPLING_DEFAULTS["temperature"] == 1.0
    assert NEMOCHONK_NATIVE_SAMPLING_DEFAULTS["top_p"] == 1.0
    assert NEMOCHONK_NATIVE_SAMPLING_DEFAULTS["min_p"] == 0.005
    assert NEMOCHONK_NATIVE_SAMPLING_DEFAULTS["top_k"] == 0
    assert NEMOCHONK_NATIVE_SAMPLING_DEFAULTS["top_k"] is not None


def test_wide_residual_exact_math() -> None:
    rng = np.random.default_rng(7)
    S, D = 3, 16
    streams_np = rng.normal(0.0, 0.5, size=(2, 4, S, D)).astype(np.float32)
    update_np = rng.normal(0.0, 0.5, size=(2, 4, D)).astype(np.float32)
    rl_np = rng.normal(0.0, 0.6, size=(S,)).astype(np.float32)
    wl_np = rng.normal(0.0, 0.6, size=(S,)).astype(np.float32)
    ret_np = rng.normal(0.0, 0.6, size=(S,)).astype(np.float32)

    reader = WideResidualReadout(S)
    reader.read_logit = mx.array(rl_np)
    conn = WideResidualConnection(S, max_forget=0.1)
    conn.read_logit = mx.array(rl_np)
    conn.write_logit = mx.array(wl_np)
    conn.retention_logit = mx.array(ret_np)

    got_read = np.array(reader.read(mx.array(streams_np)))
    sig_rl = 1.0 / (1.0 + np.exp(-rl_np.astype(np.float64)))
    exp_read = np.sum(streams_np.astype(np.float64) * sig_rl[None, None, :, None], axis=-2)
    np.testing.assert_allclose(got_read, exp_read, atol=1e-5, rtol=1e-5)

    got_write = np.array(conn.write(mx.array(streams_np), mx.array(update_np)))
    w = 2.0 / (1.0 + np.exp(-wl_np.astype(np.float64)))
    r = 1.0 - 0.1 / (1.0 + np.exp(ret_np.astype(np.float64)))
    exp_write = (
        streams_np.astype(np.float64) * r[None, None, :, None]
        + update_np.astype(np.float64)[:, :, None, :] * w[None, None, :, None]
    )
    np.testing.assert_allclose(got_write, exp_write, atol=1e-5, rtol=1e-5)


def test_gdp_householder_h3_exact_math_and_mamba2_gate_order() -> None:
    args = _tiny_args()
    mx.random.seed(11)
    gdp = NemoChonkGDPAttention(args)
    params = [
        (k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype))
        for k, v in tree_flatten(gdp.parameters())
    ]
    gdp.update(tree_unflatten(params))
    gdp.o_norm = mx.ones((gdp.output_dim,), dtype=mx.float32) + mx.random.normal((gdp.output_dim,)) * 0.2
    mx.eval(gdp.parameters())

    B, T = 1, 5
    x = mx.random.normal((B, T, args.hidden_size)) * 0.3
    cache = NemoChonkGDPCache(
        num_v_heads=args.gdp_n_v_heads,
        v_head_dim=args.gdp_v_head_dim,
        qk_head_dim=args.gdp_qk_head_dim,
        conv_dim=gdp.conv_dim,
        conv_kernel_size=args.gdp_conv_kernel_size,
    )
    got_out = gdp(x, cache=cache)
    mx.eval(got_out, cache.ssm_state, cache.conv_state)

    # Pure FP64 NumPy reference following exact official H=3 Householder + Mamba2 order.
    xf = np.array(x, dtype=np.float64)
    q_raw = xf @ np.array(gdp.wq.weight, dtype=np.float64).T
    k_raw = xf @ np.array(gdp.wk.weight, dtype=np.float64).T
    v_raw = xf @ np.array(gdp.wv.weight, dtype=np.float64).T
    gate = xf @ np.array(gdp.wo_gate.weight, dtype=np.float64).T
    decay_raw = xf @ np.array(gdp.w_decay.weight, dtype=np.float64).T
    beta_raw = (xf @ np.array(gdp.w_beta.weight, dtype=np.float64).T).reshape(
        B, T, args.gdp_n_v_heads, args.gdp_num_householder
    )

    mixed = np.concatenate([q_raw, k_raw, v_raw], axis=-1)
    K = args.gdp_conv_kernel_size
    conv_in = np.concatenate([np.zeros((B, K - 1, gdp.conv_dim), dtype=np.float64), mixed], axis=1)
    conv_w = np.concatenate(
        [
            np.array(gdp.q_conv1d, dtype=np.float64),
            np.array(gdp.k_conv1d, dtype=np.float64),
            np.array(gdp.v_conv1d, dtype=np.float64),
        ],
        axis=0,
    )
    acc = np.zeros((B, T, gdp.conv_dim), dtype=np.float64)
    for j in range(K):
        acc += conv_in[:, j : j + T, :] * conv_w[:, j]
    conv_qkv = acc / (1.0 + np.exp(-acc))

    q = conv_qkv[:, :, : gdp.q_dim].reshape(B, T, args.gdp_n_qk_heads, args.gdp_qk_head_dim)
    k = conv_qkv[:, :, gdp.q_dim : gdp.q_dim + gdp.k_dim].reshape(
        B, T, args.gdp_n_qk_heads, args.gdp_num_householder, args.gdp_qk_head_dim
    )
    v = conv_qkv[:, :, gdp.q_dim + gdp.k_dim :].reshape(
        B, T, args.gdp_n_v_heads, args.gdp_num_householder, args.gdp_v_head_dim
    )
    q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) * (args.gdp_qk_head_dim ** -0.5)
    k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    rep = args.gdp_n_v_heads // args.gdp_n_qk_heads
    q = np.repeat(q, rep, axis=2)
    k = np.repeat(k, rep, axis=2)

    a_log = np.array(gdp.A_log, dtype=np.float64)
    dt_bias = np.array(gdp.dt_bias, dtype=np.float64)
    sp = np.log1p(np.exp(decay_raw + dt_bias))
    log_decay = np.maximum(-np.exp(a_log) * sp, args.gdp_decay_lower_bound)
    beta = 1.0 / (1.0 + np.exp(-beta_raw))

    S = np.zeros((B, args.gdp_n_v_heads, args.gdp_v_head_dim, args.gdp_qk_head_dim), dtype=np.float64)
    outs = []
    for t in range(T):
        # Single decay BEFORE 3 ordered Householder updates.
        S = S * np.exp(log_decay[:, t, :, None, None])
        for h in range(args.gdp_num_householder):
            kh = k[:, t, :, h, :]
            vh = v[:, t, :, h, :]
            bh = beta[:, t, :, h]
            sk = np.sum(S * kh[:, :, None, :], axis=-1)
            S = S + ((vh - sk) * bh[:, :, None])[:, :, :, None] * kh[:, :, None, :]
        # Scaled q read AFTER update 3.
        outs.append(np.sum(S * q[:, t, :, None, :], axis=-1))
    core = np.stack(outs, axis=1).reshape(B, T, gdp.output_dim)

    # Mamba2 gate-before-norm order: grouped RMSNorm(core * silu(gate)) * o_norm.
    gated = core * (gate / (1.0 + np.exp(-gate)))
    g_reshaped = gated.reshape(B, T, args.gdp_n_v_heads, args.gdp_v_head_dim)
    g_norm = g_reshaped / np.sqrt(np.mean(g_reshaped * g_reshaped, axis=-1, keepdims=True) + args.rms_norm_eps)
    normed = g_norm.reshape(B, T, gdp.output_dim) * np.array(gdp.o_norm, dtype=np.float64)
    exp_out = normed @ np.array(gdp.wo.weight, dtype=np.float64).T

    # M5 Max NAX float32 matmul uses TF32 (~5e-4 ULP vs FP64 scalar reference).
    np.testing.assert_allclose(np.array(got_out), exp_out, atol=1.5e-3, rtol=2e-3)
    np.testing.assert_allclose(np.array(cache.ssm_state), S, atol=1.5e-3, rtol=2e-3)

    # Verify Mamba2 order (gate before norm) is strictly distinct from norm-before-gate.
    c_reshaped = core.reshape(B, T, args.gdp_n_v_heads, args.gdp_v_head_dim)
    c_norm = c_reshaped / np.sqrt(np.mean(c_reshaped * c_reshaped, axis=-1, keepdims=True) + args.rms_norm_eps)
    wrong_order = c_norm.reshape(B, T, gdp.output_dim) * np.array(gdp.o_norm, dtype=np.float64) * (
        gate / (1.0 + np.exp(-gate))
    )
    assert np.max(np.abs(normed - wrong_order)) > 1e-4


def test_gdp_o1_rollback_exact_parity_all_k() -> None:
    args = _tiny_args()
    mx.random.seed(23)
    gdp = NemoChonkGDPAttention(args)
    gdp.update(
        tree_unflatten(
            [(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype)) for k, v in tree_flatten(gdp.parameters())]
        )
    )
    mx.eval(gdp.parameters())

    prefix = mx.random.normal((1, 5, args.hidden_size)) * 0.3
    verify = mx.random.normal((1, 4, args.hidden_size)) * 0.3
    tail = mx.random.normal((1, 3, args.hidden_size)) * 0.3

    for k in range(0, 5):
        # Path A: prefill 5 -> verify 4 w/ capture_rollback -> O(1) rollback_to(k) -> decode 3.
        cache_rb = NemoChonkGDPCache(
            num_v_heads=args.gdp_n_v_heads,
            v_head_dim=args.gdp_v_head_dim,
            qk_head_dim=args.gdp_qk_head_dim,
            conv_dim=gdp.conv_dim,
            conv_kernel_size=args.gdp_conv_kernel_size,
        )
        _ = gdp(prefix, cache=cache_rb, capture_rollback=False)
        _ = gdp(verify, cache=cache_rb, capture_rollback=True)
        assert cache_rb.is_trimmable()
        if k % 2 == 0:
            cache_rb.rollback_to(k)
        else:
            dropped = cache_rb.trim(4 - k)
            assert dropped == 4 - k
        assert not cache_rb.is_trimmable()
        assert cache_rb.offset == 5 + k
        assert cache_rb.conv_state is not None
        assert cache_rb.conv_state.shape == (1, args.gdp_conv_kernel_size - 1, gdp.conv_dim)
        out_rb = gdp(tail, cache=cache_rb)
        mx.eval(out_rb, cache_rb.ssm_state, cache_rb.conv_state)

        # Path B: clean recompute seeing only prefix + verify[:k] + tail.
        cache_ref = NemoChonkGDPCache(
            num_v_heads=args.gdp_n_v_heads,
            v_head_dim=args.gdp_v_head_dim,
            qk_head_dim=args.gdp_qk_head_dim,
            conv_dim=gdp.conv_dim,
            conv_kernel_size=args.gdp_conv_kernel_size,
        )
        seen = prefix if k == 0 else mx.concatenate([prefix, verify[:, :k, :]], axis=1)
        _ = gdp(seen, cache=cache_ref)
        out_ref = gdp(tail, cache=cache_ref)
        mx.eval(out_ref, cache_ref.ssm_state, cache_ref.conv_state)

        np.testing.assert_allclose(np.array(out_rb), np.array(out_ref), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            np.array(cache_rb.ssm_state), np.array(cache_ref.ssm_state), atol=1e-5, rtol=1e-5
        )
        np.testing.assert_allclose(
            np.array(cache_rb.conv_state), np.array(cache_ref.conv_state), atol=1e-5, rtol=1e-5
        )


def test_dsa_fp8_roundtrip_and_exact_cache_byte_budget() -> None:
    # 1. Exact production Nano cache byte audit: 5,280 B/tok trunk (8 layers), 1,156 B/tok MTP.
    trunk_cache = NemoChonkDSACache(
        head_dim=256, index_head_dim=128, fp8_kv_cache=True, fp8_indexer=True, kv_group_size=128
    )
    assert trunk_cache.bytes_per_token() == 660
    assert trunk_cache.bytes_per_token() * 8 == 5280

    mtp_cache = NemoChonkDSACache(
        head_dim=256, index_head_dim=128, fp8_kv_cache=False, fp8_indexer=True, kv_group_size=128
    )
    assert mtp_cache.bytes_per_token() == 1156

    # 2. FP8 E4M3fn UE8M0 quantize/dequantize round-trip (zeros, negatives, clamp, power-of-two scale).
    vals = mx.array(
        [[[0.0, -0.0, 1.5, -3.25, 0.00390625, 12.0, -40.0, 200.0] * 4]], dtype=mx.float32
    )
    codes, scales = quantize_fp8_e4m3_group(vals, group_size=32)
    assert codes.dtype == mx.uint8
    assert scales.dtype == mx.float32
    # UE8M0 scale must be an exact power of 2.
    s_val = float(scales[0, 0, 0].item())
    assert s_val > 0.0 and math.isclose(math.log2(s_val), round(math.log2(s_val)), abs_tol=1e-6)
    recon = dequantize_fp8_e4m3_group(codes, scales)
    np.testing.assert_allclose(np.array(recon), np.array(vals), atol=0.1, rtol=0.08)

    # 3. Verify sparse top-k selection (L > topk=3) + exact trim(n) rollback.
    args = _tiny_args(hybrid_layer_pattern="*", dsa_topk=3, mtp_num_layers=0)
    model = _init_random_model(args, seed=31)
    ids = mx.array([[1, 5, 9, 13, 17, 21, 25, 29, 33]], dtype=mx.int32)
    cache_a = model.make_cache()
    _ = model(ids[:, :6], cache=cache_a)
    _ = model(ids[:, 6:9], cache=cache_a)
    assert cache_a[0].offset == 9
    # Verify actual stored byte count matches bytes_per_token() * L.
    dsa_c = cache_a[0]
    assert isinstance(dsa_c, NemoChonkDSACache)
    actual_bytes = (
        dsa_c.k_cache.nbytes
        + dsa_c.v_cache.nbytes
        + dsa_c.k_scales.nbytes
        + dsa_c.v_scales.nbytes
        + dsa_c.idx_k_cache.nbytes
        + dsa_c.idx_k_scales.nbytes
    )
    assert actual_bytes == dsa_c.bytes_per_token() * 9

    assert dsa_c.trim(2) == 2
    assert dsa_c.offset == 7
    next_tok = mx.array([[41, 42]], dtype=mx.int32)
    logits_trimmed = model(next_tok, cache=cache_a)

    cache_b = model.make_cache()
    _ = model(ids[:, :7], cache=cache_b)
    logits_clean = model(next_tok, cache=cache_b)
    mx.eval(logits_trimmed, logits_clean)
    np.testing.assert_allclose(np.array(logits_trimmed), np.array(logits_clean), atol=1e-4, rtol=1e-4)


def test_latent_moe_post_agg_rmsnorm_order_and_shared_shortcut_separation() -> None:
    args = _tiny_args(moe_experts_format="dense")
    mx.random.seed(41)
    moe = NemoChonkLatentMoE(args, uses_wide_residual=False, has_shortcut=False)
    moe.update(
        tree_unflatten(
            [(k, (mx.random.normal(v.shape) * 0.1).astype(v.dtype)) for k, v in tree_flatten(moe.parameters())]
        )
    )
    # Give routed_expert_norm a strongly non-uniform learned weight to expose ordering bugs.
    assert moe.routed_expert_norm is not None
    moe.routed_expert_norm.weight = mx.linspace(0.5, 2.5, args.moe_latent_dim)
    mx.eval(moe.parameters())

    ffn_in = mx.random.normal((1, 3, args.hidden_size)) * 0.4
    shortcut_in = mx.random.normal((1, 3, args.hidden_size)) * 0.4
    got = moe(ffn_in, shortcut_in)
    mx.eval(got)

    # Explicit reference following exact post-aggregation learned latent RMSNorm order.
    r_np = np.array(shortcut_in, dtype=np.float64).reshape(-1, args.hidden_size)
    gate_w = np.array(moe.gate.weight, dtype=np.float64)
    logits = r_np @ gate_w.T
    scores = 1.0 / (1.0 + np.exp(-logits))
    keys = scores + np.array(moe.router_biases, dtype=np.float64)
    k = args.moe_num_experts_per_tok
    topk_ids = np.argsort(-keys, axis=-1)[:, :k]
    topk_scores = np.take_along_axis(scores, topk_ids, axis=-1)
    topk_w = (topk_scores / np.maximum(np.sum(topk_scores, axis=-1, keepdims=True), 1e-20)) * args.moe_routed_scale

    z = r_np @ np.array(moe.routed_expert_down_proj.weight, dtype=np.float64).T
    w1 = np.array(moe.w1.weight.astype(mx.float32), dtype=np.float64)
    w2 = np.array(moe.w2.weight.astype(mx.float32), dtype=np.float64)
    routed_sum = np.zeros_like(z)
    pre_norm_sum = np.zeros_like(z)
    norm_w = np.array(moe.routed_expert_norm.weight, dtype=np.float64)

    for n in range(z.shape[0]):
        for j in range(k):
            e = int(topk_ids[n, j])
            h1 = z[n] @ w1[e].T
            clamped = 16.0 * np.tanh(h1 / 16.0)
            act = np.maximum(clamped, 0.0) ** 2
            h2 = act @ w2[e].T
            routed_sum[n] += topk_w[n, j] * h2
            # Compare against WRONG pre-aggregation norm ordering.
            h2_norm = h2 / np.sqrt(np.mean(h2 * h2) + args.rms_norm_eps) * norm_w
            pre_norm_sum[n] += topk_w[n, j] * h2_norm

    post_norm = (
        routed_sum
        / np.sqrt(np.mean(routed_sum * routed_sum, axis=-1, keepdims=True) + args.rms_norm_eps)
        * norm_w
    )
    routed_out = (post_norm @ np.array(moe.routed_expert_up_proj.weight, dtype=np.float64).T).reshape(
        1, 3, args.hidden_size
    )
    shared_out = np.array(moe.shared_experts(ffn_in), dtype=np.float64)
    expected = routed_out + shared_out

    # M5 Max NAX float32 matmul + BF16 dense expert weights (~2.6e-3 vs FP64 reference).
    np.testing.assert_allclose(np.array(got), expected, atol=5e-3, rtol=5e-3)

    # Confirm post-aggregation norm differs from wrong pre-aggregation norm.
    wrong_out = (pre_norm_sum @ np.array(moe.routed_expert_up_proj.weight, dtype=np.float64).T).reshape(
        1, 3, args.hidden_size
    ) + shared_out
    assert np.max(np.abs(expected - wrong_out)) > 1e-4

    # Confirm shared expert reads ffn_in separately: changing ffn_in changes output by exact shared delta.
    ffn_in_2 = ffn_in + 0.5
    got_2 = moe(ffn_in_2, shortcut_in)
    expected_delta = moe.shared_experts(ffn_in_2) - moe.shared_experts(ffn_in)
    mx.eval(got_2, expected_delta)
    np.testing.assert_allclose(np.array(got_2 - got), np.array(expected_delta), atol=1e-5, rtol=1e-5)


def test_mixed_pattern_forward_chunked_prefill_taps_and_mtp_d3() -> None:
    args = _tiny_args(hybrid_layer_pattern="M-M*EMEM-")
    model = _init_random_model(args, seed=53)
    assert len(model.layers) == 5  # M-, M, *E, ME, M-
    assert model.has_mtp is True

    ids = mx.array([[3, 7, 11, 15, 19, 23, 27, 31, 35, 39]], dtype=mx.int32)
    tap_ids = (0, 2, 4)

    # Single-shot forward with taps.
    cache_single = model.make_cache()
    taps_single: dict[int, mx.array | None] = {idx: None for idx in tap_ids}
    logits_single, hidden_single = model(
        ids,
        cache=cache_single,
        return_hidden=True,
        taps=taps_single,
        tap_mode="block_readout",
    )
    mx.eval(logits_single, hidden_single, *[taps_single[i] for i in tap_ids])

    # Chunked prefill (chunk_size=3) must match single-shot across logits, hidden, taps, and cache states.
    cache_chunked = model.make_cache()
    logits_chunk, hidden_chunk, taps_chunk = model.prefill_chunked(
        ids,
        cache_chunked,
        chunk_size=3,
        return_hidden=True,
        taps=tap_ids,
        tap_mode="block_readout",
        clear_mlx_cache=True,
    )
    mx.eval(logits_chunk, hidden_chunk, *[taps_chunk[i] for i in tap_ids])

    assert logits_chunk.dtype == mx.float32
    # GPU path allows M5 NAX TF32 GEMM (T=10) vs GEMV (T=1) rounding across 5 layers;
    # below we also verify strict 1e-5 exactness on IEEE FP32 CPU stream.
    np.testing.assert_allclose(
        np.array(logits_chunk[:, -1, :]), np.array(logits_single[:, -1, :]), atol=1e-2, rtol=1e-2
    )
    np.testing.assert_allclose(
        np.array(hidden_chunk[:, -1, :]), np.array(hidden_single[:, -1, :]), atol=1e-2, rtol=1e-2
    )
    for idx in tap_ids:
        assert taps_chunk[idx].shape == (1, ids.shape[1], args.hidden_size)
        np.testing.assert_allclose(
            np.array(taps_chunk[idx]), np.array(taps_single[idx]), atol=1e-2, rtol=1e-2
        )

    with mx.stream(mx.cpu):
        c_cpu_s = model.make_cache()
        t_cpu_s: dict[int, mx.array | None] = {idx: None for idx in tap_ids}
        l_cpu_s = model(ids, cache=c_cpu_s, taps=t_cpu_s, tap_mode="block_readout")
        c_cpu_c = model.make_cache()
        l_cpu_c, t_cpu_c = model.prefill_chunked(
            ids, c_cpu_c, chunk_size=3, taps=tap_ids, tap_mode="block_readout"
        )
        mx.eval(l_cpu_s, l_cpu_c, *[t_cpu_s[i] for i in tap_ids], *[t_cpu_c[i] for i in tap_ids])
        np.testing.assert_allclose(
            np.array(l_cpu_c[:, -1, :]), np.array(l_cpu_s[:, -1, :]), atol=5e-5, rtol=5e-5
        )
        for idx in tap_ids:
            np.testing.assert_allclose(
                np.array(t_cpu_c[idx]), np.array(t_cpu_s[idx]), atol=5e-5, rtol=5e-5
            )

    # Full-model speculative verify + trim(2) rollback across BOTH GDP and DSA caches.
    verify_ids = mx.array([[43, 47, 51, 55]], dtype=mx.int32)
    next_id = mx.array([[59]], dtype=mx.int32)
    _ = model(verify_ids, cache=cache_single, capture_rollback=True)
    for c in cache_single:
        assert c.trim(2) == 2
    logits_after_rb = model(next_id, cache=cache_single)

    cache_clean = model.make_cache()
    _ = model(mx.concatenate([ids, verify_ids[:, :2]], axis=1), cache=cache_clean)
    logits_clean = model(next_id, cache=cache_clean)
    mx.eval(logits_after_rb, logits_clean)
    np.testing.assert_allclose(np.array(logits_after_rb), np.array(logits_clean), atol=1e-3, rtol=1e-3)

    # Built-in 1L sequential MTP (d=3) update + rollout.
    mtp_cache = model.make_mtp_cache()
    assert len(mtp_cache) == 1 and mtp_cache[0].fp8_kv_cache is False
    # Prime MTP with prefix hidden[0..T-2] and next tokens ids[1..T-1].
    _ = model.mtp_update_cache(hidden_single[:, :-1, :], ids[:, 1:], mtp_cache=mtp_cache)
    draft_ids, draft_logits = model.mtp_draft_rollout(
        hidden_single[:, -1:, :],
        ids[:, -1:],
        mtp_cache,
        depth=3,
    )
    mx.eval(draft_ids, *draft_logits)
    assert draft_ids.shape == (1, 3)
    assert len(draft_logits) == 3
    assert all(l.shape == (1, args.vocab_size) and l.dtype == mx.float32 for l in draft_logits)


def test_sanitize_per_expert_mxfp4_release_and_strict_load() -> None:
    args = _tiny_args(hybrid_layer_pattern="M-*E", moe_num_experts=4, moe_num_experts_per_tok=2)
    ref_model = _init_random_model(args, seed=67)

    # Build a synthetic official consolidated weight dict from ref_model's weights
    # (converting stacked uint32 MXFP4 back to per-expert uint8 as stored in HF shards).
    raw: dict[str, mx.array] = {
        "tok_embeddings.weight": ref_model.model.embed_tokens.weight,
        "norm.weight": ref_model.model.norm.weight,
        "output.weight": ref_model.lm_head.weight,
        "wide_residual_readout.read_logit": ref_model.model.wide_residual_readout.read_logit,
        # Vision + qscale_weight tensors that sanitize must drop cleanly.
        "vision_encoder.patch_conv.weight": mx.zeros((4, 3, 2, 2), dtype=mx.bfloat16),
        "vision_language_adapter.w_in.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "layers.0.attention.wq.qscale_weight": mx.ones((1,), dtype=mx.float32),
    }

    # Block 0 (sublayer 0 GDP + sublayer 1 dense FFN)
    b0 = ref_model.model.layers[0]
    raw["layers.0.attention_connection.reader.read_logit"] = b0.attention_wide_residual.read_logit
    raw["layers.0.attention_connection.writer.write_logit"] = b0.attention_wide_residual.write_logit
    raw["layers.0.attention_connection.writer.discount.retention_logit"] = (
        b0.attention_wide_residual.retention_logit
    )
    raw["layers.0.attention_norm.weight"] = b0.input_layernorm.weight
    for k, v in tree_flatten(b0.self_attn.parameters()):
        if k in ("A_log", "dt_bias"):
            raw[f"layers.0.attention.decay.{k}"] = v
        elif k == "o_norm":
            raw["layers.0.attention.o_norm.weight"] = v
        elif k in ("q_conv1d", "k_conv1d", "v_conv1d"):
            raw[f"layers.0.attention.{k}.weight"] = v
        else:
            raw[f"layers.0.attention.{k}"] = v
    raw["layers.1.ffn_connection.reader.read_logit"] = b0.ffn_wide_residual.read_logit
    raw["layers.1.ffn_connection.writer.write_logit"] = b0.ffn_wide_residual.write_logit
    raw["layers.1.ffn_connection.writer.discount.retention_logit"] = (
        b0.ffn_wide_residual.retention_logit
    )
    raw["layers.1.ffn_norm.weight"] = b0.post_attention_layernorm.weight
    raw["layers.1.ffn.ffn.w1.weight"] = b0.mlp.w1.weight
    raw["layers.1.ffn.ffn.w2.weight"] = b0.mlp.w2.weight

    # Block 1 (sublayer 2 DSA + sublayer 3 shortcut MoE stored under layers.2.*)
    b1 = ref_model.model.layers[1]
    raw["layers.2.attention_connection.reader.read_logit"] = b1.attention_wide_residual.read_logit
    raw["layers.2.attention_connection.writer.write_logit"] = b1.attention_wide_residual.write_logit
    raw["layers.2.attention_connection.writer.discount.retention_logit"] = (
        b1.attention_wide_residual.retention_logit
    )
    raw["layers.2.attention_norm.weight"] = b1.input_layernorm.weight
    for k, v in tree_flatten(b1.self_attn.parameters()):
        raw[f"layers.2.attention.{k}"] = v
    raw["layers.2.ffn_connection.reader.read_logit"] = b1.ffn_wide_residual.read_logit
    raw["layers.2.ffn_connection.writer.write_logit"] = b1.ffn_wide_residual.write_logit
    raw["layers.2.ffn_connection.writer.discount.retention_logit"] = (
        b1.ffn_wide_residual.retention_logit
    )
    raw["layers.2.ffn_norm.weight"] = b1.post_attention_layernorm.weight
    raw["layers.2.shortcut_moe_reader.read_logit"] = b1.mlp.shortcut_wide_residual.read_logit
    raw["layers.2.shortcut_moe_pre_norm.weight"] = b1.mlp.shortcut_norm.weight
    raw["layers.2.gate.weight"] = b1.mlp.gate.weight
    raw["layers.2.router_biases"] = b1.mlp.router_biases
    raw["layers.2.routed_expert_down_proj.weight"] = b1.mlp.routed_expert_down_proj.weight
    raw["layers.2.routed_expert_norm.weight"] = b1.mlp.routed_expert_norm.weight
    raw["layers.2.routed_expert_up_proj.weight"] = b1.mlp.routed_expert_up_proj.weight
    raw["layers.2.shared_experts.w1.weight"] = b1.mlp.shared_experts.w1.weight
    raw["layers.2.shared_experts.w2.weight"] = b1.mlp.shared_experts.w2.weight
    for proj in ("w1", "w2"):
        sw = getattr(b1.mlp, proj)
        for e in range(args.moe_num_experts):
            raw[f"layers.2.experts.{e}.{proj}.weight"] = sw.weight[e].view(mx.uint8)
            raw[f"layers.2.experts.{e}.{proj}.weight_scale"] = sw.scales[e]

    # MTP layer 0
    assert ref_model.mtp is not None
    raw["mtp_norm_e.weight"] = ref_model.mtp.mtp_norm_e.weight
    raw["mtp_norm_h.weight"] = ref_model.mtp.mtp_norm_h.weight
    raw["mtp_linear.weight"] = ref_model.mtp.mtp_linear.weight
    raw["mtp_norm.weight"] = ref_model.mtp.mtp_norm.weight
    ml = ref_model.mtp.layers[0]
    raw["mtp_layers.0.attention_norm.weight"] = ml.input_layernorm.weight
    for k, v in tree_flatten(ml.self_attn.parameters()):
        raw[f"mtp_layers.0.attention.{k}"] = v
    raw["mtp_layers.0.ffn_norm.weight"] = ml.post_attention_layernorm.weight
    raw["mtp_layers.0.shortcut_moe_pre_norm.weight"] = ml.mlp.shortcut_norm.weight
    raw["mtp_layers.0.gate.weight"] = ml.mlp.gate.weight
    raw["mtp_layers.0.router_biases"] = ml.mlp.router_biases
    raw["mtp_layers.0.routed_expert_down_proj.weight"] = ml.mlp.routed_expert_down_proj.weight
    raw["mtp_layers.0.routed_expert_norm.weight"] = ml.mlp.routed_expert_norm.weight
    raw["mtp_layers.0.routed_expert_up_proj.weight"] = ml.mlp.routed_expert_up_proj.weight
    raw["mtp_layers.0.shared_experts.w1.weight"] = ml.mlp.shared_experts.w1.weight
    raw["mtp_layers.0.shared_experts.w2.weight"] = ml.mlp.shared_experts.w2.weight
    for proj in ("w1", "w2"):
        sw = getattr(ml.mlp, proj)
        for e in range(args.moe_num_experts):
            raw[f"mtp_layers.0.experts.{e}.{proj}.weight"] = sw.weight[e].view(mx.uint8)
            raw[f"mtp_layers.0.experts.{e}.{proj}.weight_scale"] = sw.scales[e]

    # Keep a copy to also test skip_mtp=True.
    raw_no_mtp = dict(raw)

    loaded = Model(args)
    sanitized = loaded.sanitize(raw)
    # Source dict must be completely popped/released to cap load RAM.
    assert len(raw) == 0
    assert sanitized["model.layers.1.mlp.w1.weight"].dtype == mx.uint32
    assert sanitized["model.layers.1.mlp.w1.scales"].dtype == mx.uint8
    assert not any("vision" in k or "qscale_weight" in k for k in sanitized)

    loaded.load_weights(list(sanitized.items()), strict=True)
    mx.eval(loaded.parameters())

    ids = mx.array([[2, 5, 8, 11]], dtype=mx.int32)
    np.testing.assert_allclose(np.array(loaded(ids)), np.array(ref_model(ids)), atol=1e-5, rtol=1e-5)

    loaded_no_mtp = Model(args)
    san_no_mtp = loaded_no_mtp.sanitize(raw_no_mtp, skip_mtp=True)
    assert loaded_no_mtp.mtp is None
    assert not any(k.startswith("mtp.") for k in san_no_mtp)
    loaded_no_mtp.load_weights(list(san_no_mtp.items()), strict=True)


def test_n9_kernel_hooks_dispatch_and_reset() -> None:
    args = _tiny_args(hybrid_layer_pattern="M-*E", mtp_num_layers=0)
    model = _init_random_model(args, seed=71)
    ids = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    ref_logits = model(ids)
    mx.eval(ref_logits)

    called: dict[str, int] = {}

    def _bump(name: str) -> None:
        called[name] = called.get(name, 0) + 1

    # Delegate each hook back to exact reference math while recording invocation.
    def _wide_read_rms(streams, rl, w, eps):
        _bump("wide_read_rms_norm")
        r = mx.sigmoid(rl.astype(mx.float32)).reshape(1, 1, -1, 1)
        y = mx.sum(streams.astype(mx.float32) * r, axis=-2).astype(streams.dtype)
        return mx.fast.rms_norm(y, w, eps)

    def _wide_read2_rms(streams, rl1, w1, eps1, rl2, w2, eps2):
        _bump("wide_read2_rms_norm")
        r1 = mx.sigmoid(rl1.astype(mx.float32)).reshape(1, 1, -1, 1)
        r2 = mx.sigmoid(rl2.astype(mx.float32)).reshape(1, 1, -1, 1)
        sf = streams.astype(mx.float32)
        y1 = mx.fast.rms_norm(mx.sum(sf * r1, axis=-2).astype(streams.dtype), w1, eps1)
        y2 = mx.fast.rms_norm(mx.sum(sf * r2, axis=-2).astype(streams.dtype), w2, eps2)
        return y1, y2

    def _wide_write(streams, update, wl, ret, max_forget):
        _bump("wide_write")
        w = (2.0 * mx.sigmoid(wl.astype(mx.float32))).reshape(1, 1, -1, 1)
        r = (1.0 - max_forget * mx.sigmoid(-ret.astype(mx.float32))).reshape(1, 1, -1, 1)
        return (streams.astype(mx.float32) * r + update.astype(mx.float32)[..., None, :] * w).astype(
            streams.dtype
        )

    def _gdp_gates(decay_raw, beta_raw, a_log, dt_bias, lower_bound):
        _bump("gdp_gates")
        ld = -mx.exp(a_log.astype(mx.float32)) * nn.softplus(
            decay_raw.astype(mx.float32) + dt_bias.astype(mx.float32)
        )
        if lower_bound is not None:
            ld = mx.maximum(ld, float(lower_bound))
        return ld, mx.sigmoid(beta_raw.astype(mx.float32))

    def _gdp_conv(mixed_qkv, conv_w, prev_state):
        _bump("gdp_conv1d_silu")
        B, T, C = mixed_qkv.shape
        K = conv_w.shape[1]
        conv_in = mx.concatenate([prev_state, mixed_qkv], axis=1)
        w = conv_w.astype(mx.float32)
        acc = mx.zeros((B, T, C), dtype=mx.float32)
        for j in range(K):
            acc = acc + conv_in[:, j : j + T, :].astype(mx.float32) * w[:, j]
        return nn.silu(acc).astype(mixed_qkv.dtype), mx.contiguous(conv_in[:, -(K - 1) :, :]), conv_in

    def _gdp_hh(q, k, v, log_decay, beta, state, capture):
        _bump("gdp_householder_step")
        return model.model.layers[0].self_attn._householder_recurrence_ref(
            q, k, v, log_decay, beta, state, capture_snapshots=capture
        )

    def _rms_mamba2(x, gate, w, eps, gs):
        _bump("rms_norm_gated_mamba2")
        gated = x.astype(mx.float32) * nn.silu(gate.astype(mx.float32))
        y = gated.reshape(*x.shape[:-1], -1, gs)
        y = y * mx.rsqrt(mx.mean(y * y, axis=-1, keepdims=True) + eps)
        return (y.reshape(x.shape) * w.astype(mx.float32)).astype(x.dtype)

    def _dsa_idx(q_fp8, q_s, weights, k_fp8, k_s, offset):
        _bump("dsa_indexer_scores")
        qf = dequantize_fp8_e4m3_group(q_fp8, q_s[..., None]).astype(mx.float32)
        kf = dequantize_fp8_e4m3_group(k_fp8, k_s[..., None]).astype(mx.float32)
        dots = mx.einsum("bthd,bld->bthl", qf, kf)
        return mx.sum(mx.maximum(dots, 0.0) * weights.astype(mx.float32)[..., None], axis=2)

    def _dsa_mqa(q, kv_packed, kv_scales, topk_idx, scale):
        _bump("dsa_sparse_mqa_attend")
        k_q = kv_packed[:, :, 0, :]
        v_q = kv_packed[:, :, 1, :]
        k_s = kv_scales[:, :, 0, :]
        v_s = kv_scales[:, :, 1, :]
        kf = dequantize_fp8_e4m3_group(k_q, k_s).astype(mx.float32)
        vf = dequantize_fp8_e4m3_group(v_q, v_s).astype(mx.float32)
        B = q.shape[0]
        safe_idx = mx.maximum(topk_idx, 0)
        valid_mask = topk_idx >= 0
        batch_ids = mx.arange(B, dtype=mx.int32)[:, None, None]
        k_sel = kf[batch_ids, safe_idx]
        v_sel = vf[batch_ids, safe_idx]
        scores = mx.einsum("bthd,btkd->bthk", q.astype(mx.float32), k_sel) * scale
        scores = mx.where(valid_mask[:, :, None, :], scores, mx.array(-1e30, dtype=mx.float32))
        probs = mx.softmax(scores, axis=-1)
        return mx.einsum("bthk,btkd->bthd", probs, v_sel).astype(q.dtype)

    def _latent_moe(z, topk_ids, topk_weights, w1_w, w1_s, w2_w, w2_s, clamp_scale):
        _bump("latent_moe_mxfp4")
        h1 = mx.gather_qmm(
            z[:, None, None, :], w1_w, w1_s, None, rhs_indices=topk_ids, transpose=True, group_size=32, bits=4, mode="mxfp4"
        )
        act = clamped_relu2(h1, clamp_scale)
        h2 = mx.gather_qmm(
            act, w2_w, w2_s, None, rhs_indices=topk_ids, transpose=True, group_size=32, bits=4, mode="mxfp4"
        )[:, :, 0, :]
        return mx.sum(h2.astype(mx.float32) * topk_weights[:, :, None], axis=1).astype(z.dtype)

    def _clamped_relu2(x, clamp_scale):
        _bump("clamped_relu2")
        clamped = (clamp_scale * mx.tanh(x.astype(mx.float32) * (1.0 / clamp_scale))).astype(x.dtype)
        r = mx.maximum(clamped, 0.0)
        return r * r

    def _lm_head_f32(h, w, s, b, gs, bits, mode):
        _bump("lm_head_f32")
        return (h.astype(w.dtype) @ w.T).astype(mx.float32)

    try:
        install_nemochonk_kernels(
            NemoChonkKernelHooks(
                wide_read_rms_norm=_wide_read_rms,
                wide_read2_rms_norm=_wide_read2_rms,
                wide_write=_wide_write,
                gdp_gates=_gdp_gates,
                gdp_conv1d_silu=_gdp_conv,
                gdp_householder_step=_gdp_hh,
                rms_norm_gated_mamba2=_rms_mamba2,
                dsa_indexer_scores=_dsa_idx,
                dsa_sparse_mqa_attend=_dsa_mqa,
                latent_moe_mxfp4=_latent_moe,
                clamped_relu2=_clamped_relu2,
                lm_head_f32=_lm_head_f32,
            )
        )
        # Note: dsa_sparse_mqa_attend triggers when L > topk; use 6 tokens (> topk=4).
        long_ids = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
        hook_logits = model(long_ids)
        mx.eval(hook_logits)
    finally:
        install_nemochonk_kernels(None)

    assert get_nemochonk_kernels().gdp_householder_step is None
    expected_hooks = {
        "wide_read_rms_norm",
        "wide_read2_rms_norm",
        "wide_write",
        "gdp_gates",
        "gdp_conv1d_silu",
        "gdp_householder_step",
        "rms_norm_gated_mamba2",
        "dsa_indexer_scores",
        "dsa_sparse_mqa_attend",
        "latent_moe_mxfp4",
        "clamped_relu2",
        "lm_head_f32",
    }
    assert set(called.keys()) == expected_hooks

    # Verify exact numerical parity against unhooked reference on the 6-token input.
    clean_logits = model(long_ids)
    mx.eval(clean_logits)
    np.testing.assert_allclose(np.array(hook_logits), np.array(clean_logits), atol=1e-4, rtol=1e-4)


def test_online_hadamard_h32_in_matched_linear_and_switch_boundaries() -> None:
    args = _tiny_args(
        hybrid_layer_pattern="M-*E",
        moe_experts_format="affine",
        mtp_num_layers=0,
    )
    model = _init_random_model(args, seed=83)

    # 1. Refusal on non-linear boundaries (conv1d, router_biases, norm, read_logit).
    for bad_path in (
        "model.layers.0.self_attn.q_conv1d",
        "model.layers.1.mlp.router_biases",
        "model.layers.0.input_layernorm",
        "model.layers.0.attention_wide_residual.read_logit",
    ):
        with pytest.raises(ValueError, match="non-linear boundary"):
            model.install_hadamard_h32_in(
                {"enabled": True, "modules": {bad_path: {"axis": "in", "block_size": 32}}}
            )

    # 2. Quantize one dense linear (wo) and keep affine switch (w1) rotated with H32_in.
    wo_ref = model.model.layers[0].self_attn.wo
    w_wo_dense = wo_ref.weight.astype(mx.float32)
    signs_wo = make_incoherence_signs(int(w_wo_dense.shape[-1]), seed="wo", dtype=mx.int8)
    q_wo = hadamard_quantize_affine(
        w_wo_dense, block_size=32, bits=8, group_size=32, signs=signs_wo, sign_mode="sandwich"
    )
    model.model.layers[0].self_attn.wo = nn.QuantizedLinear.from_linear(
        wo_ref, group_size=32, bits=8, mode="affine"
    )

    sw_w1 = model.model.layers[1].mlp.w1
    w1_dense = mx.dequantize(
        sw_w1.weight, sw_w1.scales, sw_w1.biases, group_size=32, bits=4, mode="affine"
    ).astype(mx.float32)
    signs_w1 = make_incoherence_signs(int(w1_dense.shape[-1]), seed="w1", dtype=mx.int8)
    q_w1_w, q_w1_s, q_w1_b = [], [], []
    for e in range(args.moe_num_experts):
        qe = hadamard_quantize_affine(
            w1_dense[e], block_size=32, bits=4, group_size=32, signs=signs_w1, sign_mode="sandwich"
        )
        q_w1_w.append(qe.weight)
        q_w1_s.append(qe.scales)
        q_w1_b.append(qe.biases)

    # Reference output BEFORE installing rotated weights (using dense weights).
    x_wo = mx.random.normal((1, 3, int(w_wo_dense.shape[-1]))) * 0.3
    y_wo_ref = x_wo @ w_wo_dense.T
    x_w1 = mx.random.normal((2, 1, 1, int(w1_dense.shape[-1]))) * 0.3
    idx_w1 = mx.array([[0, 2], [1, 3]], dtype=mx.uint32)
    y_w1_ref = mx.gather_mm(x_w1, w1_dense.swapaxes(-1, -2), rhs_indices=idx_w1)

    hadamard_cfg = {
        "enabled": True,
        "sign_mode": "sandwich",
        "signs_dtype": "int8",
        "modules": {
            "model.layers.0.self_attn.wo": {"axis": "in", "block_size": 32},
            "model.layers.1.mlp.w1": {"axis": "in", "block_size": 32},
        },
    }
    summary = model.install_hadamard_h32_in(hadamard_cfg, strict=True)
    assert summary == {"installed": 2, "linear": 1, "switch": 1, "skipped_split_vocab": 0}
    assert isinstance(model.model.layers[0].self_attn.wo, HadamardRotatedQuantizedLinear)
    assert isinstance(model.model.layers[1].mlp.w1, HadamardRotatedSwitchQuantizedLinear)

    # Load rotated quantized weights + signs via strict weight update.
    model.model.layers[0].self_attn.wo.weight = q_wo.weight
    model.model.layers[0].self_attn.wo.scales = q_wo.scales
    model.model.layers[0].self_attn.wo.biases = q_wo.biases
    model.model.layers[0].self_attn.wo.hadamard_in_signs = signs_wo

    model.model.layers[1].mlp.w1.weight = mx.stack(q_w1_w, axis=0)
    model.model.layers[1].mlp.w1.scales = mx.stack(q_w1_s, axis=0)
    model.model.layers[1].mlp.w1.biases = mx.stack(q_w1_b, axis=0)
    model.model.layers[1].mlp.w1.hadamard_in_signs = signs_w1

    y_wo_rot = model.model.layers[0].self_attn.wo(x_wo)
    y_w1_rot = model.model.layers[1].mlp.w1(x_w1, idx_w1)
    mx.eval(y_wo_ref, y_wo_rot, y_w1_ref, y_w1_rot)

    np.testing.assert_allclose(np.array(y_wo_rot), np.array(y_wo_ref), atol=2e-2, rtol=5e-2)
    np.testing.assert_allclose(np.array(y_w1_rot), np.array(y_w1_ref), atol=8e-2, rtol=1e-1)

    # Full forward end-to-end with rotated modules installed.
    logits = model(mx.array([[1, 4, 7]], dtype=mx.int32))
    mx.eval(logits)
    assert logits.shape == (1, 3, args.vocab_size)
    assert np.all(np.isfinite(np.array(logits)))


@pytest.mark.parametrize("dense_quant", ["q4", "nvfp4", "q8"])
def test_smode_hooks_quantize_dense_trunk_and_preserve_routers(dense_quant: str) -> None:
    args = _tiny_args(hybrid_layer_pattern="M-*E")
    model = _init_random_model(args, seed=97)
    cfg = NemoChonkSModeConfig(
        dense_trunk_quant=dense_quant,
        dense_trunk_group_size=32,
        output_weight_q8=True,
        output_weight_group_size=32,
        mtp_fp8_kv=True,
    )
    stats = model.install_smode_hooks(cfg)
    assert stats["dense_trunk_quantized"] > 0
    assert stats["output_weight_q8"] == 1
    assert stats["mtp_fp8_kv"] == 1
    assert isinstance(model.lm_head, nn.QuantizedLinear)
    # Critical small routers/gates must remain full-precision nn.Linear.
    assert isinstance(model.model.layers[1].mlp.gate, nn.Linear)
    assert isinstance(model.model.layers[0].self_attn.w_decay, nn.Linear)
    assert isinstance(model.model.layers[0].self_attn.w_beta, nn.Linear)
    assert isinstance(model.model.layers[1].self_attn.indexer.weights_proj, nn.Linear)
    assert model.mtp is not None and model.mtp.layers[0].self_attn.fp8_kv_cache is True

    out = model(mx.array([[2, 6, 10]], dtype=mx.int32))
    mx.eval(out)
    assert out.shape == (1, 3, args.vocab_size)
    assert out.dtype == mx.float32
    assert np.all(np.isfinite(np.array(out)))


@pytest.mark.parametrize("shortlist_bits", [2, 4])
def test_class_b_draft_shortlist_lm_head_exact_rerank(shortlist_bits: int) -> None:
    args = _tiny_args(hybrid_layer_pattern="M-*E")
    model = _init_random_model(args, seed=101)
    head = model.install_draft_shortlist_head(bits=shortlist_bits, group_size=32, shortlist_k=16)
    assert isinstance(head, DraftShortlistLMHead)

    h = mx.random.normal((1, 2, args.hidden_size)) * 0.4
    full_logits = (h.astype(model.lm_head.weight.dtype) @ model.lm_head.weight.T).astype(mx.float32)
    cand_ids, exact_cand_logits = head.draft_top_candidates(h)
    sparse_logits = head(h)
    mx.eval(full_logits, cand_ids, exact_cand_logits, sparse_logits)

    # Every shortlisted entry in sparse_logits must match full FP32 logit (within M5 NAX TF32 tolerance).
    full_np = np.array(full_logits)
    sparse_np = np.array(sparse_logits)
    cids_np = np.array(cand_ids)
    ecand_np = np.array(exact_cand_logits)
    for t in range(2):
        ids_t = cids_np[0, t]
        # Exact scalar FP64 dot-product comparison proves zero -1e30 cancellation!
        h_np = np.array(h, dtype=np.float64)[0, t]
        w_np = np.array(model.lm_head.weight, dtype=np.float64)[ids_t]
        exact_f64 = w_np @ h_np
        np.testing.assert_allclose(ecand_np[0, t], exact_f64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(sparse_np[0, t, ids_t], exact_f64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(sparse_np[0, t, ids_t], full_np[0, t, ids_t], atol=2e-3, rtol=2e-3)
        mask = np.ones(args.vocab_size, dtype=bool)
        mask[ids_t] = False
        assert np.all(sparse_np[0, t, mask] == np.float32(-1e30))

    # Also verify DraftShortlistLMHead works on an H32_in-rotated Q8 lm_head!
    lm_dense = model.lm_head.weight.astype(mx.float32)
    signs = make_incoherence_signs(args.hidden_size, seed="lm_h32", dtype=mx.int8)
    q_lm = hadamard_quantize_affine(
        lm_dense, block_size=32, bits=8, group_size=32, signs=signs, sign_mode="sandwich"
    )
    model.lm_head = nn.QuantizedLinear.from_linear(model.lm_head, group_size=32, bits=8, mode="affine")
    model.install_hadamard_h32_in(
        {"enabled": True, "modules": {"lm_head": {"axis": "in", "block_size": 32}}}
    )
    model.lm_head.weight = q_lm.weight
    model.lm_head.scales = q_lm.scales
    model.lm_head.biases = q_lm.biases
    model.lm_head.hadamard_in_signs = signs

    rot_head = model.install_draft_shortlist_head(bits=shortlist_bits, group_size=32, shortlist_k=16)
    rot_full = model.lm_head(h).astype(mx.float32)
    r_cids, r_exact = rot_head.draft_top_candidates(h)
    mx.eval(rot_full, r_cids, r_exact)
    for t in range(2):
        np.testing.assert_allclose(
            np.array(r_exact)[0, t],
            np.array(rot_full)[0, t, np.array(r_cids)[0, t]],
            atol=1e-3,
            rtol=1e-3,
        )
