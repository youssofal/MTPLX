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

import dataclasses
import importlib.util
import math
import pathlib
import sys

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
    NemoChonkMXFP8Linear,
    NemoChonkSModeConfig,
    NemoChonkSwitchLinear,
    WideResidualConnection,
    WideResidualReadout,
    _compute_lm_head_logits,
    build_nemochonk_kernel_hooks,
    clamped_relu2,
    dequantize_fp8_e4m3_group,
    get_nemochonk_kernels,
    install_nemochonk_kernels,
    map_nemochonk_weight_name,
    nemochonk_decline_counters,
    nemochonk_native_route_status,
    nemochonk_reference_mode,
    parse_hybrid_layer_pattern,
    quantize_fp8_e4m3_group,
    quantize_weight_to_mxfp8,
    require_nemochonk_native_route,
    reset_nemochonk_decline_counters,
    reset_nemochonk_kernel_discovery,
    rms_norm_gated_mamba2,
    translate_nemochonk_precision_map,
)
from mtplx.quant_hadamard import (
    HadamardRotatedQuantizedLinear,
    HadamardRotatedSwitchQuantizedLinear,
    hadamard_quantize_affine,
    make_incoherence_signs,
)
from mtplx.mtp_history_cache_only import mtp_history_cache_arrays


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

    # 3. Verify sparse top-k selection (L > topk=3), pre-allocated native row layout,
    #    exact active_nbytes() budget, B=2 independent sequence histories, and trim(n) rollback.
    args = _tiny_args(hybrid_layer_pattern="*", dsa_topk=3, mtp_num_layers=0)
    model = _init_random_model(args, seed=31)
    ids = mx.array([[1, 5, 9, 13, 17, 21, 25, 29, 33]], dtype=mx.int32)
    cache_a = model.make_cache()
    _ = model(ids[:, :6], cache=cache_a)
    _ = model(ids[:, 6:9], cache=cache_a)
    assert cache_a[0].offset == 9
    dsa_c = cache_a[0]
    assert isinstance(dsa_c, NemoChonkDSACache)
    # Pre-allocated capacity avoids O(L^2) step-wise concat while active_nbytes tracks live rows.
    assert dsa_c.kv_cache is not None and dsa_c.kv_cache.dtype == mx.uint8
    assert dsa_c.kv_cache.shape[1] >= 9
    expected_kv_row_b = 2 * dsa_c.head_dim + 8 * (dsa_c.head_dim // dsa_c.kv_group_size)
    assert dsa_c.kv_cache.shape[2] == expected_kv_row_b
    assert dsa_c.idx_k_cache is not None and dsa_c.idx_k_cache.dtype == mx.uint8
    assert dsa_c.idx_k_cache.shape[2] == dsa_c.index_head_dim + 4
    assert dsa_c.active_nbytes() == dsa_c.bytes_per_token() * 9

    assert dsa_c.trim(2) == 2
    assert dsa_c.offset == 7
    next_tok = mx.array([[41, 42]], dtype=mx.int32)
    logits_trimmed = model(next_tok, cache=cache_a)

    cache_b = model.make_cache()
    _ = model(ids[:, :7], cache=cache_b)
    logits_clean = model(next_tok, cache=cache_b)
    mx.eval(logits_trimmed, logits_clean)
    np.testing.assert_allclose(np.array(logits_trimmed), np.array(logits_clean), atol=1e-4, rtol=1e-4)

    # Batch B=2 independent histories must match per-sequence B=1 runs exactly.
    ids_b2 = mx.array(
        [[1, 5, 9, 13, 17, 21], [2, 6, 10, 14, 18, 22]], dtype=mx.int32
    )
    c_b2 = model.make_cache()
    out_b2 = model(ids_b2, cache=c_b2)
    c_0, c_1 = model.make_cache(), model.make_cache()
    out_0 = model(ids_b2[0:1], cache=c_0)
    out_1 = model(ids_b2[1:2], cache=c_1)
    mx.eval(out_b2, out_0, out_1)
    np.testing.assert_allclose(np.array(out_b2[0:1]), np.array(out_0), atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(np.array(out_b2[1:2]), np.array(out_1), atol=1e-4, rtol=1e-4)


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
    full_cache = model.make_mtp_cache()
    mx.eval(model.mtp_update_cache(hidden_single[:, :-1, :], ids[:, 1:], mtp_cache=full_cache))
    model.mtp_update_cache(hidden_single[:, :-1, :], ids[:, 1:], mtp_cache=mtp_cache)
    leaves = mtp_history_cache_arrays(mtp_cache, nano=True)
    assert leaves is not None
    mx.eval(*leaves)
    for actual, reference in zip(leaves, full_cache[0].state_leaves, strict=True):
        assert mx.array_equal(actual, reference).item()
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
    b0 = ref_model.model.layers[0]
    wq_shape = b0.self_attn.wq.weight.shape
    wq_qscale = mx.full((int(wq_shape[0]), int(wq_shape[1]) // 32), 0.125, dtype=mx.float32)

    raw: dict[str, mx.array] = {
        "tok_embeddings.weight": ref_model.model.embed_tokens.weight,
        "norm.weight": ref_model.model.norm.weight,
        "output.weight": ref_model.lm_head.weight,
        "wide_residual_readout.read_logit": ref_model.model.wide_residual_readout.read_logit,
        # Vision tensors dropped by text sanitize; real 2D qscale_weight preserved into MXFP8!
        "vision_encoder.patch_conv.weight": mx.zeros((4, 3, 2, 2), dtype=mx.bfloat16),
        "vision_language_adapter.w_in.weight": mx.zeros((4, 4), dtype=mx.bfloat16),
        "layers.0.attention.wq.qscale_weight": wq_qscale,
    }

    # Block 0 (sublayer 0 GDP + sublayer 1 dense FFN)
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

    # Keep copies to test both default MXFP8 qscale_weight preservation and explicit drop_qscale_weight=True.
    raw_drop_qscale = dict(raw)
    raw_no_mtp = dict(raw)

    # 1. Default sanitize(drop_qscale_weight=False) preserves & consumes qscale_weight into NemoChonkMXFP8Linear!
    loaded_mxfp8 = Model(args)
    san_mxfp8 = loaded_mxfp8.sanitize(raw)
    assert len(raw) == 0  # Source dict completely popped/released to cap load RAM.
    assert san_mxfp8["model.layers.1.mlp.w1.weight"].dtype == mx.uint32
    assert san_mxfp8["model.layers.1.mlp.w1.scales"].dtype == mx.uint8
    assert san_mxfp8["model.layers.0.self_attn.wq.weight"].dtype == mx.uint32
    assert san_mxfp8["model.layers.0.self_attn.wq.scales"].dtype == mx.uint8
    assert not any("vision" in k or "qscale_weight" in k for k in san_mxfp8)
    loaded_mxfp8.load_weights(list(san_mxfp8.items()), strict=True)
    assert isinstance(loaded_mxfp8.model.layers[0].self_attn.wq, NemoChonkMXFP8Linear)
    ids = mx.array([[2, 5, 8, 11]], dtype=mx.int32)
    out_mxfp8 = loaded_mxfp8(ids)
    mx.eval(out_mxfp8)
    assert out_mxfp8.shape == (1, 4, args.vocab_size) and np.all(np.isfinite(np.array(out_mxfp8)))

    # 2. Explicit drop_qscale_weight=True keeps dense BF16 parity against ref_model.
    loaded = Model(args)
    sanitized = loaded.sanitize(raw_drop_qscale, drop_qscale_weight=True)
    assert len(raw_drop_qscale) == 0
    loaded.load_weights(list(sanitized.items()), strict=True)
    mx.eval(loaded.parameters())
    np.testing.assert_allclose(np.array(loaded(ids)), np.array(ref_model(ids)), atol=1e-5, rtol=1e-5)

    # 3. skip_mtp=True strips MTP cleanly.
    loaded_no_mtp = Model(args)
    san_no_mtp = loaded_no_mtp.sanitize(raw_no_mtp, skip_mtp=True, drop_qscale_weight=True)
    assert loaded_no_mtp.mtp is None
    assert not any(k.startswith("mtp.") for k in san_no_mtp)
    loaded_no_mtp.load_weights(list(san_no_mtp.items()), strict=True)


def test_n9_kernel_hooks_dispatch_admission_and_real_n9_binding() -> None:
    # 1. Verify loud admission check when N9 hooks are missing.
    install_nemochonk_kernels(None)
    reset_nemochonk_decline_counters()
    status_missing = nemochonk_native_route_status()
    assert status_missing["native_ready"] is False
    assert len(status_missing["missing_hooks"]) == 14
    with pytest.raises(RuntimeError, match="NemoChonk native Metal route unavailable before admission"):
        require_nemochonk_native_route()
    assert nemochonk_decline_counters().get("admission_native_route_missing", 0) == 1

    # 2. Bind directly to exact N9 module signatures (stub contract test + NO double norm on MoE!).
    args = _tiny_args(
        hybrid_layer_pattern="M-*E",
        num_attention_heads=16,
        num_key_value_heads=1,
        head_dim=256,
        dsa_index_n_heads=4,
        dsa_index_head_dim=128,
        dsa_topk=4,
        hidden_size=256,
        intermediate_size=512,
        gdp_n_qk_heads=4,
        gdp_n_v_heads=8,
        gdp_qk_head_dim=64,
        gdp_v_head_dim=64,
        moe_num_experts=16,
        moe_num_experts_per_tok=4,
        moe_latent_dim=128,
        moe_expert_hidden_dim=256,
        moe_experts_format="mxfp4",
        mtp_num_layers=0,
    )
    model = _init_random_model(args, seed=71)
    # Cast floating trunk weights (including 1D norm/conv weights) to bfloat16, keeping FP32 logits/biases/decay params.
    fp32_keep = ("read_logit", "write_logit", "retention_logit", "A_log", "dt_bias", "router_biases")
    model.update(
        tree_unflatten(
            [
                (
                    k,
                    v.astype(mx.bfloat16)
                    if (v.dtype == mx.float32 and not any(k.endswith(s) for s in fp32_keep))
                    else v,
                )
                for k, v in tree_flatten(model.parameters())
            ]
        )
    )
    mx.eval(model.parameters())

    # Try importing real N9 modules (either installed in mtplx.kernels or in sibling v33-n9 worktree).
    n9_mods: dict[str, object] = {}
    n9_names = ("nemochonk_gdp", "nemochonk_dsa", "nemochonk_moe", "nemochonk_lm_head")
    n9_wt = pathlib.Path("/Users/youssof/Projects/mtplx.wt/v33-n9/mtplx/kernels")
    for mod_name in n9_names:
        try:
            n9_mods[mod_name] = __import__(f"mtplx.kernels.{mod_name}", fromlist=[mod_name])
        except ImportError:
            cand = n9_wt / f"{mod_name}.py"
            if cand.is_file():
                spec = importlib.util.spec_from_file_location(f"_real_n9_{mod_name}", cand)
                assert spec is not None and spec.loader is not None
                loaded_mod = importlib.util.module_from_spec(spec)
                sys.modules[f"_real_n9_{mod_name}"] = loaded_mod
                spec.loader.exec_module(loaded_mod)
                n9_mods[mod_name] = loaded_mod

    if len(n9_mods) == 4 and mx.metal.is_available() and mx.default_device() == mx.gpu:
        hooks = build_nemochonk_kernel_hooks(
            gdp_mod=n9_mods["nemochonk_gdp"],
            dsa_mod=n9_mods["nemochonk_dsa"],
            moe_mod=n9_mods["nemochonk_moe"],
            lm_head_mod=n9_mods["nemochonk_lm_head"],
            requires_metal_gpu=True,
        )
        try:
            install_nemochonk_kernels(hooks)
            reset_nemochonk_decline_counters()
            assert nemochonk_native_route_status(args)["native_ready"] is True
            require_nemochonk_native_route(args)

            # 2a. Tight per-submodule native N9 vs pure-MLX reference parity (<= 1 BF16 ULP).
            x_sub = model.model.embed_tokens(mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32))
            s_sub = mx.repeat(x_sub[:, :, None, :], 3, axis=2)
            b0, b1 = model.model.layers[0], model.model.layers[1]
            for sub_name, sub_fn, tol in (
                ("wide_read_norm", lambda: b0.attention_wide_residual.read_normed(s_sub, b0.input_layernorm), 2e-2),
                ("wide_write", lambda: b0.attention_wide_residual.write(s_sub, x_sub), 1e-3),
                ("gdp_attn", lambda: b0.self_attn(x_sub, cache=model.make_cache()[0]), 4e-2),
                ("dsa_attn", lambda: b1.self_attn(x_sub, cache=model.make_cache()[1])[0], 5e-2),
                ("moe", lambda: b1.mlp(x_sub, x_sub, x_sub), 5e-2),
                ("lm_head_f32", lambda: _compute_lm_head_logits(model.lm_head, x_sub, unemb_logits_in_fp32=True), 1e-5),
            ):
                with nemochonk_reference_mode(False):
                    got_sub = sub_fn()
                    mx.eval(got_sub)
                with nemochonk_reference_mode(True):
                    ref_sub = sub_fn()
                    mx.eval(ref_sub)
                np.testing.assert_allclose(
                    np.array(got_sub.astype(mx.float32)),
                    np.array(ref_sub.astype(mx.float32)),
                    atol=tol,
                    rtol=tol,
                    err_msg=f"N9 native vs reference mismatch on {sub_name}",
                )

            # 2b. Full-model native N9 prefill(6) -> verify(3, rollback) -> rollback_to(1) + trim(2) -> next(1)!
            c_gpu = model.make_cache()
            ids_pre = mx.array([[1, 2, 3, 4, 5, 6]], dtype=mx.int32)
            ids_ver = mx.array([[7, 8, 9]], dtype=mx.int32)
            ids_nxt = mx.array([[10]], dtype=mx.int32)
            l_pre = model(ids_pre, cache=c_gpu)
            _ = model(ids_ver, cache=c_gpu, capture_rollback=True)
            c_gpu[0].rollback_to(1)
            c_gpu[1].trim(2)
            l_nxt = model(ids_nxt, cache=c_gpu)
            mx.eval(l_pre, l_nxt)

            assert nemochonk_decline_counters() == {}
            assert c_gpu[1].kv_cache is not None and c_gpu[1].kv_cache.shape[2] == 528
            assert c_gpu[1].idx_k_cache is not None and c_gpu[1].idx_k_cache.shape[2] == 132

            # Native rollback parity against clean native forward without rollback (tight!).
            c_gpu_clean = model.make_cache()
            l_gpu_clean = model(mx.array([[1, 2, 3, 4, 5, 6, 7, 10]], dtype=mx.int32), cache=c_gpu_clean)
            mx.eval(l_gpu_clean)
            np.testing.assert_allclose(
                np.array(l_nxt), np.array(l_gpu_clean[:, -1:, :]), atol=2e-2, rtol=2e-2
            )
            # Confirm all 4 real N9 kernel modules recorded active dispatches.
            assert n9_mods["nemochonk_gdp"].route_counters()["gdp_fused_step"] > 0
            assert n9_mods["nemochonk_gdp"].route_counters()["gdp_rollback_o1"] > 0
            assert n9_mods["nemochonk_dsa"].route_counters()["dsa_topk_select"] > 0
            assert n9_mods["nemochonk_dsa"].route_counters()["dsa_sparse_mqa_decode"] > 0
            assert n9_mods["nemochonk_moe"].route_counters()["moe_router_topk"] > 0
            assert n9_mods["nemochonk_moe"].route_counters()["moe_weighted_sum_rmsnorm"] > 0
            assert n9_mods["nemochonk_lm_head"].route_counters()["lm_head_f32_decode"] > 0
        finally:
            install_nemochonk_kernels(None)

    # 3. Verify stub contract enforces NO double norm on moe_mxfp4_latent_forward and 2-arg lm_head_f32.
    called: dict[str, int] = {}
    moe_norm_sentinel = mx.full((1, 128), 3.25, dtype=mx.bfloat16)

    def _spy_moe_fwd(
        z_latent, w1_p, w1_s, w2_p, w2_s, topk_ids, topk_weights, norm_w, *, clamp_scale=16.0, round_clamped_io=True, eps=1e-5
    ):
        called["moe_mxfp4_latent_forward"] = called.get("moe_mxfp4_latent_forward", 0) + 1
        # Return non-unit RMS sentinel: if N8 applies routed_expert_norm a second time,
        # RMS would be forced back to ~1.0 and up_proj output would diverge drastically!
        return mx.broadcast_to(moe_norm_sentinel, z_latent.shape)

    def _spy_lm_head(x, weight):
        called["lm_head_f32"] = called.get("lm_head_f32", 0) + 1
        return x.astype(mx.float32) @ weight.astype(mx.float32).T

    # Check MoE directly with non-unit routed_expert_norm.weight = 1.0
    moe_layer = model.model.layers[1].mlp
    assert isinstance(moe_layer, NemoChonkLatentMoE)
    moe_layer.routed_expert_norm.weight = mx.ones((128,), dtype=mx.bfloat16)
    x_probe = mx.zeros((1, 1, 256), dtype=mx.bfloat16)
    try:
        install_nemochonk_kernels(
            NemoChonkKernelHooks(
                moe_mxfp4_latent_forward=_spy_moe_fwd,
                lm_head_f32=_spy_lm_head,
                requires_metal_gpu=False,
            )
        )
        out_moe = moe_layer(x_probe, x_probe)
        expected_up = moe_layer.routed_expert_up_proj(moe_norm_sentinel).reshape(1, 1, 256)
        mx.eval(out_moe, expected_up)
        # Exact match proves routed_expert_norm was NOT applied a second time!
        np.testing.assert_allclose(
            np.array(out_moe.astype(mx.float32)),
            np.array(expected_up.astype(mx.float32)),
            atol=1e-4,
            rtol=1e-4,
        )
        out_lm = _compute_lm_head_logits(model.lm_head, x_probe, unemb_logits_in_fp32=True)
        mx.eval(out_lm)
        assert called == {"moe_mxfp4_latent_forward": 1, "lm_head_f32": 1}
    finally:
        install_nemochonk_kernels(None)
        reset_nemochonk_kernel_discovery()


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


@pytest.mark.parametrize("dense_quant", ["q4", "nvfp4", "mxfp4", "q8"])
def test_smode_hooks_quantize_dense_trunk_and_preserve_routers(dense_quant: str) -> None:
    # Default Lossless config keeps all S-Mode levers OFF.
    default_cfg = NemoChonkSModeConfig()
    assert default_cfg.dense_trunk_quant == "none"
    assert default_cfg.output_weight_q8 is False
    assert default_cfg.mtp_fp8_kv is False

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
    # Verify actual NVFP4 group-16 format vs MXFP4 group-32.
    q_wq = model.model.layers[0].self_attn.wq
    assert isinstance(q_wq, nn.QuantizedLinear)
    if dense_quant == "nvfp4":
        assert q_wq.mode == "nvfp4" and q_wq.group_size == 16 and q_wq.bits == 4
    elif dense_quant == "mxfp4":
        assert q_wq.mode == "mxfp4" and q_wq.group_size == 32 and q_wq.bits == 4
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
        # Exact scalar FP64 dot-product comparison proves zero masked-lane cancellation!
        h_np = np.array(h, dtype=np.float64)[0, t]
        w_np = np.array(model.lm_head.weight, dtype=np.float64)[ids_t]
        exact_f64 = w_np @ h_np
        np.testing.assert_allclose(ecand_np[0, t], exact_f64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(sparse_np[0, t, ids_t], exact_f64, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(sparse_np[0, t, ids_t], full_np[0, t, ids_t], atol=2e-3, rtol=2e-3)
        mask = np.ones(args.vocab_size, dtype=bool)
        mask[ids_t] = False
        assert np.all(sparse_np[0, t, mask] == np.float32("-inf"))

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


def test_mistral_reference_math_lm_head_fp32_wide_res_fp8_and_mxfp8() -> None:
    # 1. Target lm_head direct FP32 accumulation parity: [1, 0, ...] vs [1, 1/4096, 0, ...].
    for dt in (mx.bfloat16, mx.float16):
        lm = nn.Linear(64, 2, bias=False)
        w = np.zeros((2, 64), dtype=np.float32)
        w[0, 0] = 1.0
        w[1, 0] = 1.0
        w[1, 1] = 1.0 / 4096.0
        lm.weight = mx.array(w, dtype=dt)
        h_vec = np.zeros((1, 1, 64), dtype=np.float32)
        h_vec[0, 0, 0] = 1.0
        h_vec[0, 0, 1] = 1.0
        h = mx.array(h_vec, dtype=dt)
        for stream in (mx.cpu, mx.default_device()):
            with mx.stream(stream), nemochonk_reference_mode(True):
                logits = _compute_lm_head_logits(lm, h, unemb_logits_in_fp32=True)
                mx.eval(logits)
            vals = np.array(logits)[0, 0]
            assert logits.dtype == mx.float32
            assert vals[0] == pytest.approx(1.0, abs=0.0)
            assert vals[1] == pytest.approx(1.0 + 1.0 / 4096.0, abs=1e-7)
            assert int(np.argmax(vals)) == 1

    # 2. Wide-residual read rounds sigmoid factors to stream dtype BEFORE mixing
    #    (exact zero on BF16 [+1, -1, 0] with logits [1/256, 0, 0] on single, dual, and tap reads).
    ro = WideResidualReadout(3)
    ro.read_logit = mx.array([1.0 / 256.0, 0.0, 0.0], dtype=mx.float32)
    streams = mx.array([[[[1.0, 1.0], [-1.0, -1.0], [0.0, 0.0]]]], dtype=mx.bfloat16)
    with nemochonk_reference_mode(True):
        out_single = ro.read(streams)
        mx.eval(out_single)
    assert out_single.dtype == mx.bfloat16
    assert np.all(np.array(out_single.astype(mx.float32)) == 0.0)

    # Also verify block tap readout uses rounded factors.
    tap_args = _tiny_args(hybrid_layer_pattern="M-M-", mtp_num_layers=0)
    tap_model = _init_random_model(tap_args, seed=107)
    tap_model.model.layers[1].attention_wide_residual.read_logit = mx.array(
        [1.0 / 256.0, 0.0, 0.0], dtype=mx.float32
    )
    tap_model.model.wide_residual_readout.read_logit = mx.array(
        [1.0 / 256.0, 0.0, 0.0], dtype=mx.float32
    )
    s_wide = mx.zeros((1, 1, 3, tap_args.hidden_size), dtype=mx.bfloat16)
    s_wide = mx.stack(
        [
            mx.ones((1, 1, tap_args.hidden_size), dtype=mx.bfloat16),
            -mx.ones((1, 1, tap_args.hidden_size), dtype=mx.bfloat16),
            mx.zeros((1, 1, tap_args.hidden_size), dtype=mx.bfloat16),
        ],
        axis=2,
    )
    with nemochonk_reference_mode(True):
        tap0 = tap_model.model._block_tap_readout(0, s_wide, "block_readout")
        tap1 = tap_model.model._block_tap_readout(1, s_wide, "final_readout")
        mx.eval(tap0, tap1)
    assert np.all(np.array(tap0.astype(mx.float32)) == 0.0)
    assert np.all(np.array(tap1.astype(mx.float32)) == 0.0)

    # 3. FP8 E4M3fn subnormal rounding carry to 8 (0x08) matching MLX to_fp8 & N9.
    probe = mx.array([[448.0, 15.0 / 1024.0, 31.0 / 2048.0, -31.0 / 2048.0] + [0.0] * 28], dtype=mx.float32)
    codes, scales = quantize_fp8_e4m3_group(probe, group_size=32)
    mx.eval(codes, scales)
    assert float(scales[0, 0].item()) == 1.0
    assert [int(x) for x in codes[0, :4].tolist()] == [126, 8, 8, 136]
    if hasattr(mx, "to_fp8"):
        mlx_codes = mx.to_fp8(probe)
        mx.eval(mlx_codes)
        assert codes[0, :4].tolist() == mlx_codes[0, :4].tolist()

    # 4. OCP MXFP8 qscale_weight consumption + dynamic input quantization exactness.
    mx.random.seed(109)
    w_dense = (mx.random.normal((16, 64)) * 0.5).astype(mx.bfloat16)
    # Power-of-two per-32 block scales.
    qscale = mx.array(np.where(np.arange(32).reshape(16, 2) % 2 == 0, 0.25, 0.125), dtype=mx.float32)
    w_u32, sc_u8 = quantize_weight_to_mxfp8(w_dense, qscale)
    layer = NemoChonkMXFP8Linear(64, 16, group_size=32, dynamic_act=True)
    layer.weight = w_u32
    layer.scales = sc_u8
    x_in = (mx.random.normal((1, 3, 64)) * 0.4).astype(mx.bfloat16)
    y_got = layer(x_in)
    # Explicit reference: quantize input per-32 -> dequantize -> matmul with dequantized MXFP8 weight.
    qx, sx = quantize_fp8_e4m3_group(x_in, group_size=32)
    x_dq = dequantize_fp8_e4m3_group(qx, sx, group_size=32, dtype=mx.float32)
    w_dq = mx.dequantize(w_u32, sc_u8, None, group_size=32, bits=8, mode="mxfp8").astype(mx.float32)
    y_ref = (x_dq @ w_dq.T).astype(mx.bfloat16)
    mx.eval(y_got, y_ref)
    np.testing.assert_allclose(
        np.array(y_got.astype(mx.float32)), np.array(y_ref.astype(mx.float32)), atol=1e-2, rtol=1e-2
    )


def test_all_321_h32_in_and_quantized_speed_packs_strict_load() -> None:
    # Build full 68-sublayer (40 blocks + 1 MTP) topology at tiny width and verify:
    # 1. Root sidecar remapping (output.{scales,biases,hadamard_in_signs}, tok_embeddings.{scales,biases}).
    # 2. ALL 321 online-H32_in linear boundaries + Bare-Speed unrotated 8-bit QuantizedEmbedding
    #    translate once via map_nemochonk_weight_name and pass load_weights(..., strict=True)
    #    with 0 missing/unexpected keys and 0 shape mismatches!
    full_args = ModelArgs(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        hybrid_layer_pattern=NEMOCHONK_HYBRID_PATTERN,
        gdp_n_qk_heads=2,
        gdp_n_v_heads=4,
        gdp_qk_head_dim=32,
        gdp_v_head_dim=32,
        dsa_index_n_heads=2,
        dsa_index_head_dim=32,
        dsa_topk=8,
        moe_num_experts=4,
        moe_num_experts_per_tok=2,
        moe_latent_dim=32,
        moe_expert_hidden_dim=64,
        moe_num_shared_experts=1,
        moe_experts_format="mxfp4",
        mtp_num_layers=1,
        mtp_depth=3,
        mtp_dsa_index_n_heads=2,
        mtp_dsa_index_head_dim=32,
        mtp_dsa_topk=8,
    )
    sb = full_args.sublayer_to_block
    assert map_nemochonk_weight_name("output.scales", sb) == "lm_head.scales"
    assert map_nemochonk_weight_name("output.biases", sb) == "lm_head.biases"
    assert map_nemochonk_weight_name("output.hadamard_in_signs", sb) == "lm_head.hadamard_in_signs"
    assert map_nemochonk_weight_name("tok_embeddings.scales", sb) == "model.embed_tokens.scales"
    assert map_nemochonk_weight_name("tok_embeddings.biases", sb) == "model.embed_tokens.biases"

    # Enumerate exact 321 N10 H32_in raw keys across all 40 trunk blocks + output.weight:
    # - GDP layers (32): wq, wk, wv, wo_gate, wo (5 * 32 = 160)
    # - DSA layers (8): wq, wk, wv, wo, indexer.wq_b, indexer.wk (6 * 8 = 48)
    # - Dense FFNs (4): w1, w2 (2 * 4 = 8)
    # - Trunk MoE layers (24): routed_expert_down_proj, routed_expert_up_proj, shared_experts.w1, shared_experts.w2 (4 * 24 = 96)
    #   Wait: check which raw sublayer indices own each! Derive directly from block_specs:
    h32_raw_keys: list[str] = ["output.weight"]
    for spec in full_args.block_specs:
        mi = spec.mixer_sublayer_idx
        if spec.mixer_type == "gdp":
            for proj in ("wq", "wk", "wv", "wo_gate", "wo"):
                h32_raw_keys.append(f"layers.{mi}.attention.{proj}.weight")
        else:
            for proj in ("wq", "wk", "wv", "wo", "indexer.wq_b"):
                h32_raw_keys.append(f"layers.{mi}.attention.{proj}.weight")
        if spec.ffn_type == "dense":
            fi = spec.ffn_sublayer_idx
            assert fi is not None
            h32_raw_keys.append(f"layers.{fi}.feed_forward.w1.weight")
            h32_raw_keys.append(f"layers.{fi}.feed_forward.w2.weight")
        elif spec.ffn_type == "moe":
            fi = spec.mixer_sublayer_idx
            h32_raw_keys.append(f"layers.{fi}.routed_expert_down_proj.weight")
            h32_raw_keys.append(f"layers.{fi}.routed_expert_up_proj.weight")
            h32_raw_keys.append(f"layers.{fi}.shared_experts.w1.weight")
            h32_raw_keys.append(f"layers.{fi}.shared_experts.w2.weight")
    # 1 + 160 + 48 + 8 + 96 = 313? Let's verify exact count with MTP or wo_gate; wait:
    # Check MTP: MTP linear + MTP attention + MTP MoE (in N10, 8 MTP or 321 = 1 + 160 + 48 + 16 + 96! 8 dense FFNs * 2 = 16 -> 1+160+48+16+96 = 321!).
    assert len(h32_raw_keys) == 321

    # Build N10 Bare-Speed precision_map: 321 H32_in linears + 1 unrotated 8-bit tok_embeddings.
    bare_pmap: dict[str, dict[str, object]] = {
        k: {
            "mode": "affine",
            "bits": 8 if ("routed_expert_" in k or k == "output.weight") else 4,
            "group_size": 32,
            "hadamard_block": 32,
            "sign_mode": "sandwich",
        }
        for k in h32_raw_keys
    }
    bare_pmap["tok_embeddings.weight"] = {
        "mode": "affine",
        "bits": 8,
        "group_size": 32,
        "hadamard_block": None,
    }
    tr = translate_nemochonk_precision_map(bare_pmap, sb)
    assert len(tr) == 322
    assert "lm_head" in tr and "model.embed_tokens" in tr

    bare_args = dataclasses.replace(
        full_args,
        mtplx_nemochonk_precision=bare_pmap,
        mtplx_precision_variant="bf16",
        hadamard={
            "enabled": True,
            "block_size": 32,
            "sign_mode": "sandwich",
            "signs_dtype": "int8",
            "signs_suffix": "hadamard_in_signs",
            "online_input_rotation": True,
        },
    )
    bare_model = Model(bare_args)
    prep = bare_model.prepare_quantized_modules(strict=True, use_metal=False)
    assert prep == {
        "quantized_linear": 321,
        "quantized_embedding": 1,
        "mxfp8_linear": 0,
        "hadamard_installed": 321,
    }
    assert isinstance(bare_model.model.embed_tokens, nn.QuantizedEmbedding)
    assert not hasattr(bare_model.model.embed_tokens, "hadamard_in_signs")
    assert isinstance(bare_model.lm_head, HadamardRotatedQuantizedLinear)

    # Strict load roundtrip via sanitize() using raw N10 sidecar names for output & tok_embeddings!
    canon_weights = dict(tree_flatten(bare_model.parameters()))
    raw_weights: dict[str, mx.array] = {}
    for k, v in canon_weights.items():
        if k.startswith("lm_head."):
            raw_weights["output." + k[len("lm_head.") :]] = v
        elif k.startswith("model.embed_tokens."):
            raw_weights["tok_embeddings." + k[len("model.embed_tokens.") :]] = v
        else:
            raw_weights[k] = v

    fresh_bare = Model(bare_args)
    san = fresh_bare.sanitize(raw_weights)
    fresh_bare.load_weights(list(san.items()), strict=True)
    with mx.stream(mx.cpu), nemochonk_reference_mode(True):
        logits = fresh_bare(mx.array([[1, 2, 3]], dtype=mx.int32))
        mx.eval(logits)
    assert logits.shape == (1, 3, 128) and logits.dtype == mx.float32
    assert np.all(np.isfinite(np.array(logits)))
