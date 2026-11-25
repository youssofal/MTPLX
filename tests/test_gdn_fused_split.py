"""GPU bit-exactness tests for Qwen3-Next fused GDN projection splitting (issue #678).

`mlx_lm.models.qwen3_next.Qwen3NextGatedDeltaNet` fuses input projections into
`in_proj_qkvz` and `in_proj_ba` interleaved per key-head group, whereas
`mtplx.gdn_capture` expects the split `in_proj_qkv`, `in_proj_z`, `in_proj_b`,
and `in_proj_a` layout.

These tests verify Class-A 0.0 ULP (`mx.array_equal`) GPU bit-exactness of the
lossless row-permutation split across both quantized (4-bit / 8-bit affine and
MXFP4 / MXFP8 where available) and dense (`bfloat16` / `float16` / `float32`)
`Qwen3NextGatedDeltaNet` modules, at both single-token decode (S=1) and
multi-token MTP verify (S=4), for raw projections and full GDN forward+capture.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_next import ModelArgs, Qwen3NextGatedDeltaNet

from mtplx.gdn_capture import (
    _ensure_split_gdn_projections,
    _gdn_input_projections,
    gdn_forward_with_capture,
)


def _tiny_qwen3_next_args(
    *,
    hidden_size: int = 256,
    num_k_heads: int = 4,
    num_v_heads: int = 8,
    head_k_dim: int = 32,
    head_v_dim: int = 32,
) -> ModelArgs:
    return ModelArgs(
        model_type="qwen3_next",
        hidden_size=hidden_size,
        num_hidden_layers=2,
        intermediate_size=512,
        num_attention_heads=4,
        linear_num_value_heads=num_v_heads,
        linear_num_key_heads=num_k_heads,
        linear_key_head_dim=head_k_dim,
        linear_value_head_dim=head_v_dim,
        linear_conv_kernel_dim=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=128,
        decoder_sparse_step=1,
        moe_intermediate_size=128,
        num_experts_per_tok=2,
        num_experts=4,
        shared_expert_intermediate_size=128,
        norm_topk_prob=True,
        full_attention_interval=4,
        partial_rotary_factor=0.25,
        rope_theta=10000.0,
        mlp_only_layers=[],
        max_position_embeddings=1024,
        head_dim=32,
    )


def _make_gdn(
    *,
    dtype,
    quant: tuple[int, int, str] | None = None,
    seed: int = 42,
    num_k_heads: int = 4,
    num_v_heads: int = 8,
    head_k_dim: int = 32,
    head_v_dim: int = 32,
) -> Qwen3NextGatedDeltaNet:
    mx.random.seed(seed)
    gdn = Qwen3NextGatedDeltaNet(
        _tiny_qwen3_next_args(
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
        )
    )
    for name in ("in_proj_qkvz", "in_proj_ba", "out_proj"):
        lin = getattr(gdn, name)
        lin.weight = (mx.random.normal(lin.weight.shape) * 0.05).astype(dtype)
        if quant is not None:
            bits, group_size, mode = quant
            setattr(
                gdn,
                name,
                nn.QuantizedLinear.from_linear(
                    lin, group_size=group_size, bits=bits, mode=mode
                ),
            )
    gdn.conv1d.weight = (mx.random.normal(gdn.conv1d.weight.shape) * 0.05).astype(dtype)
    gdn.norm.weight = mx.ones_like(gdn.norm.weight).astype(dtype)
    mx.eval(gdn.parameters())
    return gdn


def _reference_fused_projections(gdn: Qwen3NextGatedDeltaNet, x: mx.array):
    B, S, _ = x.shape
    q, k, v, z, b, a = gdn.fix_query_key_value_ordering(
        gdn.in_proj_qkvz(x), gdn.in_proj_ba(x)
    )
    qkv = mx.concatenate(
        [q.reshape(B, S, -1), k.reshape(B, S, -1), v.reshape(B, S, -1)], axis=-1
    )
    return qkv, z.reshape(B, S, -1), b, a


@pytest.mark.parametrize(
    "quant",
    [
        None,
        (4, 64, "affine"),
        (8, 64, "affine"),
        (4, 32, "mxfp4"),
        (8, 32, "mxfp8"),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [1, 4])
def test_gpu_split_projections_bit_exact_against_fused_qwen3_next(
    quant, dtype, seq_len
):
    """Split projections on Metal GPU must be 0.0 ULP (`mx.array_equal`)
    identical to original fused `Qwen3NextGatedDeltaNet` projections."""
    if not mx.metal.is_available():
        pytest.skip("requires Metal GPU")

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        gdn = _make_gdn(dtype=dtype, quant=quant, seed=101 + seq_len)
        assert not hasattr(gdn, "in_proj_qkv")
        assert hasattr(gdn, "in_proj_qkvz") and hasattr(gdn, "in_proj_ba")

        x = (mx.random.normal((1, seq_len, 256)) * 0.5).astype(dtype)
        mx.eval(x)

        qkv_ref, z_ref, b_ref, a_ref = _reference_fused_projections(gdn, x)
        qkv_got, z_got, b_got, a_got = _gdn_input_projections(gdn, x)
        mx.eval(qkv_ref, z_ref, b_ref, a_ref, qkv_got, z_got, b_got, a_got)

        assert mx.array_equal(qkv_got, qkv_ref).item()
        assert mx.array_equal(z_got, z_ref).item()
        assert mx.array_equal(b_got, b_ref).item()
        assert mx.array_equal(a_got, a_ref).item()

        # Fused projections stay attached so stock AR forward keeps working.
        assert hasattr(gdn, "in_proj_qkvz") and hasattr(gdn, "in_proj_ba")
        # Idempotent: already adapted.
        assert _ensure_split_gdn_projections(gdn) is False
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("quant", [None, (4, 64, "affine"), (8, 64, "affine")])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_gpu_gdn_forward_with_capture_bit_exact_against_original_qwen3_next(
    quant, dtype
):
    """Full `gdn_forward_with_capture` on a fused `Qwen3NextGatedDeltaNet`
    produces bit-identical outputs and recurrent/conv caches to the original
    fused `Qwen3NextGatedDeltaNet.__call__` on Metal GPU."""
    if not mx.metal.is_available():
        pytest.skip("requires Metal GPU")

    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        # Exercise asymmetric head dims and non-trivial r = nv // nk (r = 3)
        gdn = _make_gdn(
            dtype=dtype,
            quant=quant,
            seed=2026,
            num_k_heads=2,
            num_v_heads=6,
            head_k_dim=32,
            head_v_dim=64,
        )

        # Warm up both caches with an identical 3-token prefix, then verify a 4-token draft
        x_pre = (mx.random.normal((1, 3, 256)) * 0.4).astype(dtype)
        x_ver = (mx.random.normal((1, 4, 256)) * 0.4).astype(dtype)
        mx.eval(x_pre, x_ver)

        ref_cache = ArraysCache(2)
        cap_cache = ArraysCache(2)

        # Run original fused module on prefix (S=3) + multi-token verify (S=4) + single-token step (S=1)
        x_step = (mx.random.normal((1, 1, 256)) * 0.4).astype(dtype)
        mx.eval(x_step)

        ref_pre = gdn(x_pre, cache=ref_cache)
        ref_ver = gdn(x_ver, cache=ref_cache)
        ref_step = gdn(x_step, cache=ref_cache)
        mx.eval(ref_pre, ref_ver, ref_step, ref_cache[0], ref_cache[1])

        # Run capture path (adapts fused projections on first call, ON by default)
        cap_pre, _ = gdn_forward_with_capture(
            gdn, x_pre, cache=cap_cache, capture_backend="stock"
        )
        cap_ver, captures = gdn_forward_with_capture(
            gdn, x_ver, cache=cap_cache, capture_backend="stock"
        )
        cap_step, _ = gdn_forward_with_capture(
            gdn, x_step, cache=cap_cache, capture_backend="stock"
        )
        mx.eval(
            cap_pre,
            cap_ver,
            cap_step,
            cap_cache[0],
            cap_cache[1],
            captures["conv_states"],
            captures["states"],
        )

        assert mx.array_equal(cap_pre, ref_pre).item()
        assert mx.array_equal(cap_ver, ref_ver).item()
        assert mx.array_equal(cap_step, ref_step).item()
        assert mx.array_equal(cap_cache[0], ref_cache[0]).item()
        assert mx.array_equal(cap_cache[1], ref_cache[1]).item()
        assert captures["conv_states"].shape[1] == 4
        assert captures["states"].shape[1] == 4
    finally:
        mx.set_default_device(prev)


@pytest.mark.parametrize("fuse_mode", ["1", "all"])
def test_gpu_split_projections_compatible_with_fuse_env_modes(monkeypatch, fuse_mode):
    """Adapted quantized `Qwen3NextGatedDeltaNet` also stays bit-exact when
    `MTPLX_FUSE_GDN_PROJECTIONS` re-fuses the split layers."""
    if not mx.metal.is_available():
        pytest.skip("requires Metal GPU")

    monkeypatch.setenv("MTPLX_FUSE_GDN_PROJECTIONS", fuse_mode)
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        gdn = _make_gdn(dtype=mx.bfloat16, quant=(4, 64, "affine"), seed=77)
        x = (mx.random.normal((1, 4, 256)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)

        qkv_ref, z_ref, b_ref, a_ref = _reference_fused_projections(gdn, x)
        qkv_got, z_got, b_got, a_got = _gdn_input_projections(gdn, x)
        mx.eval(qkv_ref, z_ref, b_ref, a_ref, qkv_got, z_got, b_got, a_got)

        assert mx.array_equal(qkv_got, qkv_ref).item()
        assert mx.array_equal(z_got, z_ref).item()
        assert mx.array_equal(b_got, b_ref).item()
        assert mx.array_equal(a_got, a_ref).item()
    finally:
        mx.set_default_device(prev)


def test_split_gdn_projections_preserves_optional_linear_bias_and_rejects_bad_shape():
    """Dense projections with an optional bias slice cleanly; mismatched row
    counts raise a clear ValueError rather than silently scrambling heads."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        gdn = _make_gdn(dtype=mx.float32, quant=None, seed=55)
        gdn.in_proj_qkvz.bias = mx.arange(
            gdn.in_proj_qkvz.weight.shape[0], dtype=mx.float32
        )
        gdn.in_proj_ba.bias = mx.arange(
            gdn.in_proj_ba.weight.shape[0], dtype=mx.float32
        )
        x = mx.random.normal((1, 2, 256), dtype=mx.float32)
        mx.eval(x, gdn.in_proj_qkvz.bias, gdn.in_proj_ba.bias)

        qkv_ref, z_ref, b_ref, a_ref = _reference_fused_projections(gdn, x)
        qkv_got, z_got, b_got, a_got = _gdn_input_projections(gdn, x)
        mx.eval(qkv_ref, z_ref, b_ref, a_ref, qkv_got, z_got, b_got, a_got)

        assert mx.allclose(qkv_got, qkv_ref, atol=1e-5).item()
        assert mx.allclose(z_got, z_ref, atol=1e-5).item()
        assert mx.allclose(b_got, b_ref, atol=1e-5).item()
        assert mx.allclose(a_got, a_ref, atol=1e-5).item()

        bad = _make_gdn(dtype=mx.float32, quant=None, seed=56)
        bad.head_k_dim = 64  # mismatches in_proj_qkvz rows
        with pytest.raises(ValueError, match="in_proj_qkvz row count mismatch"):
            _ensure_split_gdn_projections(bad)
    finally:
        mx.set_default_device(prev)
