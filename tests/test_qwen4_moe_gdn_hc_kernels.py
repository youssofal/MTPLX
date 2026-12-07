"""Numeric parity for parameterized GDN + HC kernels on Flash-Next and Qwen4-35B-A3B.

Verifies all four kernels (`gdn_step_fused`, `gdn_conv_norm` single-row and
verify-width rows, `gdn_prefill_prework`, and `hc_prefill`) against stock MLX
references on Metal at both:
  - Flash-Next geometry:    conv_dim=10240, key_dim=2048, Hv=48, hidden=2560, lowrank=320
  - Qwen4-35B-A3B geometry: conv_dim=8192,  key_dim=2048, Hv=32, hidden=2048, lowrank=256
in both BF16 and FP16, with M1/M2-safe threadgroup sizes (TG <= 256).
"""

from __future__ import annotations

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx_lm.models.gated_delta import gated_delta_update

from mtplx.kernels import (
    gdn_conv_norm,
    gdn_prefill_prework,
    gdn_step_fused,
    hc_prefill,
)
from mtplx.models.qwen4_exp import GatedResidual, SigmoidRMSNormGated

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device().type != mx.DeviceType.gpu,
    reason="Metal GPU required",
)

_GDN_GEOMETRIES = [
    pytest.param(10240, 2048, 48, id="flash_next"),
    pytest.param(8192, 2048, 32, id="qwen4_35b_a3b"),
]

_HC_GEOMETRIES = [
    pytest.param(4, 2560, 320, id="flash_next"),
    pytest.param(4, 2048, 256, id="qwen4_35b_a3b"),
]

_DTYPES = [
    pytest.param(mx.bfloat16, id="bf16"),
    pytest.param(mx.float16, id="fp16"),
]


def _bits(arr: mx.array) -> np.ndarray:
    mx.eval(arr)
    return np.array(arr.view(mx.uint16))


def _max_abs(a: mx.array, b: mx.array) -> float:
    return mx.abs(a.astype(mx.float32) - b.astype(mx.float32)).max().item()


def _l2norm_ref(x: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    return (xf * mx.rsqrt((xf * xf).sum(-1, keepdims=True) + 1e-6)).astype(x.dtype)


def _eager_conv_norm(
    qkv: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    *,
    key_dim: int,
    num_v_heads: int,
    head_dim: int = 128,
):
    """Stock MLX eager chain: concat -> depthwise conv1d -> silu -> split -> l2norm."""
    batch, seq_len, conv_dim = qkv.shape
    num_k_heads = key_dim // head_dim
    stream = mx.concatenate([conv_state, qkv], axis=1)
    new_state = mx.contiguous(stream[:, -3:, :])
    conv_out = nn.silu(mx.conv1d(stream, conv_w, groups=conv_dim))
    q_raw, k_raw, v_raw = mx.split(conv_out, [key_dim, 2 * key_dim], axis=-1)
    q = (head_dim**-0.5) * _l2norm_ref(
        q_raw.reshape(batch, seq_len, num_k_heads, head_dim)
    )
    k = _l2norm_ref(k_raw.reshape(batch, seq_len, num_k_heads, head_dim))
    v = v_raw.reshape(batch, seq_len, num_v_heads, head_dim)
    return q, k, v, new_state


def _eager_gdn_step(
    qkv_row: mx.array,
    z_row: mx.array,
    a_row: mx.array,
    b_row: mx.array,
    conv_state: mx.array,
    conv_w: mx.array,
    a_log: mx.array,
    dt_bias: mx.array,
    delta_state: mx.array,
    norm_w: mx.array,
    *,
    key_dim: int,
    num_v_heads: int,
    head_dim: int = 128,
):
    """Stock MLX eager chain for one GDN decode step."""
    conv_dim = int(qkv_row.shape[-1])
    q, k, v, new_conv = _eager_conv_norm(
        qkv_row.reshape(1, 1, conv_dim),
        conv_state.reshape(1, 3, conv_dim),
        conv_w,
        key_dim=key_dim,
        num_v_heads=num_v_heads,
        head_dim=head_dim,
    )
    out, new_delta = gated_delta_update(
        q,
        k,
        v,
        a_row.reshape(1, 1, num_v_heads),
        b_row.reshape(1, 1, num_v_heads),
        a_log,
        dt_bias,
        delta_state.reshape(1, num_v_heads, head_dim, head_dim),
        None,
        use_kernel=False,
    )
    norm = SigmoidRMSNormGated(head_dim, eps=1e-6)
    norm.weight = norm_w
    y = norm(out, z_row.reshape(1, 1, num_v_heads, head_dim))
    return (
        y.reshape(num_v_heads * head_dim),
        new_conv.reshape(3, conv_dim),
        new_delta.reshape(num_v_heads, head_dim, head_dim),
    )


@pytest.mark.parametrize(("conv_dim", "key_dim", "num_v_heads"), _GDN_GEOMETRIES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_gdn_step_fused_parity(conv_dim, key_dim, num_v_heads, dtype):
    mx.random.seed(101 + conv_dim)
    head_dim = 128
    v_dim = num_v_heads * head_dim
    conv_w = (mx.random.normal((conv_dim, 4, 1)) * 0.3).astype(dtype)
    a_log = (mx.random.normal((num_v_heads,)) * 0.5).astype(mx.float32)
    dt_bias = (mx.random.normal((num_v_heads,)) * 0.5).astype(mx.float32)
    norm_w = (1.0 + 0.2 * mx.random.normal((head_dim,))).astype(dtype)

    ref_conv = (mx.random.normal((3, conv_dim)) * 0.5).astype(dtype)
    ref_delta = (mx.random.normal((num_v_heads, head_dim, head_dim)) * 0.1).astype(
        mx.float32
    )
    fus_conv = ref_conv
    fus_delta = ref_delta

    tol_y = 5e-2 if dtype == mx.bfloat16 else 8e-3
    tol_dstate = 5e-3 if dtype == mx.bfloat16 else 2e-3

    # Run two sequential steps so rolled conv_state and updated delta_state are exercised.
    for _step in range(2):
        qkv_row = (mx.random.normal((conv_dim,)) * 0.5).astype(dtype)
        z_row = (mx.random.normal((v_dim,)) * 0.5).astype(dtype)
        a_row = (mx.random.normal((num_v_heads,)) * 0.5).astype(dtype)
        b_row = (mx.random.normal((num_v_heads,)) * 0.5).astype(dtype)

        ref_y, ref_conv, ref_delta = _eager_gdn_step(
            qkv_row,
            z_row,
            a_row,
            b_row,
            ref_conv,
            conv_w,
            a_log,
            dt_bias,
            ref_delta,
            norm_w,
            key_dim=key_dim,
            num_v_heads=num_v_heads,
        )
        fus_y, fus_conv, fus_delta = gdn_step_fused.fused_gdn_step(
            qkv_row,
            z_row,
            a_row,
            b_row,
            fus_conv,
            conv_w,
            a_log,
            dt_bias,
            fus_delta,
            norm_w,
        )
        mx.eval(ref_y, ref_conv, ref_delta, fus_y, fus_conv, fus_delta)

        assert fus_y.shape == (v_dim,)
        assert fus_y.dtype == dtype
        assert fus_conv.shape == (3, conv_dim)
        assert fus_delta.shape == (num_v_heads, head_dim, head_dim)
        assert fus_delta.dtype == mx.float32

        assert _max_abs(fus_conv, ref_conv) == 0.0
        assert _max_abs(fus_delta, ref_delta) < tol_dstate
        assert _max_abs(fus_y, ref_y) < tol_y


@pytest.mark.parametrize(("conv_dim", "key_dim", "num_v_heads"), _GDN_GEOMETRIES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_gdn_conv_norm_single_row_parity(conv_dim, key_dim, num_v_heads, dtype):
    assert gdn_conv_norm._DEFAULT_TG <= 256
    assert gdn_conv_norm.device_supports_gdn_conv_norm(conv_dim, key_dim)

    mx.random.seed(202 + conv_dim)
    v_dim = num_v_heads * 128
    qkv_row = (mx.random.normal((conv_dim,)) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((3, conv_dim)) * 0.5).astype(dtype)
    conv_w = (mx.random.normal((conv_dim, 4, 1)) * 0.3).astype(dtype)

    ref_q, ref_k, ref_v, ref_state = _eager_conv_norm(
        qkv_row.reshape(1, 1, conv_dim),
        conv_state.reshape(1, 3, conv_dim),
        conv_w,
        key_dim=key_dim,
        num_v_heads=num_v_heads,
    )
    fus_q, fus_k, fus_v, fus_state = gdn_conv_norm.fused_gdn_conv_norm(
        qkv_row, conv_state, conv_w, key_dim=key_dim, num_v_heads=num_v_heads
    )
    mx.eval(ref_q, ref_k, ref_v, ref_state, fus_q, fus_k, fus_v, fus_state)

    assert fus_q.shape == (key_dim,)
    assert fus_k.shape == (key_dim,)
    assert fus_v.shape == (v_dim,)
    assert fus_state.shape == (3, conv_dim)
    assert all(t.dtype == dtype for t in (fus_q, fus_k, fus_v, fus_state))

    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert _max_abs(fus_state, ref_state.reshape(3, conv_dim)) == 0.0
    assert _max_abs(fus_q, ref_q.reshape(key_dim)) < tol
    assert _max_abs(fus_k, ref_k.reshape(key_dim)) < tol
    assert _max_abs(fus_v, ref_v.reshape(v_dim)) < tol


@pytest.mark.parametrize(("conv_dim", "key_dim", "num_v_heads"), _GDN_GEOMETRIES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("s_rows", [2, 6])
def test_gdn_conv_norm_rows_parity(conv_dim, key_dim, num_v_heads, dtype, s_rows):
    assert gdn_conv_norm.device_supports_gdn_conv_norm_rows(conv_dim, key_dim)

    mx.random.seed(303 + conv_dim + s_rows)
    v_dim = num_v_heads * 128
    qkv_rows = (mx.random.normal((s_rows, conv_dim)) * 0.5).astype(dtype)
    conv_state = (mx.random.normal((3, conv_dim)) * 0.5).astype(dtype)
    conv_w = (mx.random.normal((conv_dim, 4, 1)) * 0.3).astype(dtype)

    ref_q, ref_k, ref_v, ref_state = _eager_conv_norm(
        qkv_rows.reshape(1, s_rows, conv_dim),
        conv_state.reshape(1, 3, conv_dim),
        conv_w,
        key_dim=key_dim,
        num_v_heads=num_v_heads,
    )
    fus_q, fus_k, fus_v, fus_state = gdn_conv_norm.fused_gdn_conv_norm_rows(
        qkv_rows, conv_state, conv_w, key_dim=key_dim, num_v_heads=num_v_heads
    )
    mx.eval(ref_q, ref_k, ref_v, ref_state, fus_q, fus_k, fus_v, fus_state)

    assert fus_q.shape == (s_rows, key_dim)
    assert fus_k.shape == (s_rows, key_dim)
    assert fus_v.shape == (s_rows, v_dim)
    assert fus_state.shape == (3, conv_dim)
    assert all(t.dtype == dtype for t in (fus_q, fus_k, fus_v, fus_state))

    tol = 2e-2 if dtype == mx.bfloat16 else 4e-3
    assert _max_abs(fus_state, ref_state.reshape(3, conv_dim)) == 0.0
    assert _max_abs(fus_q, ref_q.reshape(s_rows, key_dim)) < tol
    assert _max_abs(fus_k, ref_k.reshape(s_rows, key_dim)) < tol
    assert _max_abs(fus_v, ref_v.reshape(s_rows, v_dim)) < tol


@pytest.mark.parametrize(("conv_dim", "key_dim", "num_v_heads"), _GDN_GEOMETRIES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("seq_len", [37, 128])
def test_gdn_prefill_prework_bit_exact_parity(
    conv_dim, key_dim, num_v_heads, dtype, seq_len
):
    mx.random.seed(404 + conv_dim + seq_len)
    v_dim = num_v_heads * 128
    in_proj_width = conv_dim + v_dim + 2 * num_v_heads
    in_proj_out = (mx.random.normal((1, seq_len, in_proj_width)) * 1.5).astype(dtype)
    qkv = in_proj_out[..., :conv_dim]  # non-contiguous strided view as in the model
    conv_state = (mx.random.normal((1, 3, conv_dim)) * 1.5).astype(dtype)
    conv_w = (mx.random.normal((conv_dim, 4, 1)) * 0.4).astype(dtype)

    assert gdn_prefill_prework.prework_eligible(
        qkv, conv_state, conv_w, key_dim=key_dim
    )
    got_q, got_k, got_v = gdn_prefill_prework.gdn_prefill_prework(
        qkv, conv_state, conv_w, 128**-0.5, key_dim=key_dim
    )
    ref_q, ref_k, ref_v, _ = _eager_conv_norm(
        qkv, conv_state, conv_w, key_dim=key_dim, num_v_heads=num_v_heads
    )
    mx.eval(got_q, got_k, got_v, ref_q, ref_k, ref_v)

    for got, ref in ((got_q, ref_q), (got_k, ref_k), (got_v, ref_v)):
        assert got.shape == ref.shape
        assert got.dtype == dtype
        assert np.array_equal(_bits(got), _bits(ref))


def test_gdn_prefill_prework_rejects_unsupported_geometry():
    qkv = mx.zeros((1, 64, 4096), dtype=mx.bfloat16)
    cs = mx.zeros((1, 3, 4096), dtype=mx.bfloat16)
    cw = mx.zeros((4096, 4, 1), dtype=mx.bfloat16)
    assert not gdn_prefill_prework.prework_eligible(qkv, cs, cw)


@pytest.mark.parametrize(("hc_count", "hidden_size", "lowrank"), _HC_GEOMETRIES)
@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("combine", [False, True])
def test_hc_prefill_read_bit_exact_parity(
    hc_count, hidden_size, lowrank, dtype, combine
):
    assert hc_prefill._norm_tg(hidden_size) <= 256

    mx.random.seed(505 + hidden_size)
    rows = 65
    width = hc_count * hidden_size
    assert hc_prefill._geometry((1, rows, width), hc_count, hidden_size) == rows

    owner = GatedResidual(
        SimpleNamespace(
            hc_count=hc_count,
            hidden_size=hidden_size,
            hc_lowrank=lowrank,
            rms_norm_eps=1e-6,
        ),
        use_combine=combine,
    )
    owner.set_dtype(dtype)
    x = (mx.random.normal((1, rows, width)) * 2.5).astype(dtype)

    # Stock MLX eager reference chain
    normed = owner.hc_norm(x)
    mix = nn.silu(owner.input_mix_weight_down(normed) / owner.hc_count)
    up = mx.sigmoid(owner.input_mix_weight_up(mix))
    ref_mixed = mx.mean(
        up.reshape(1, rows, hc_count, hidden_size)
        * normed.reshape(1, rows, hc_count, hidden_size),
        axis=-2,
    )

    got = hc_prefill.hc_prefill_read(owner, x)
    assert got is not None

    if combine:
        ref_inject = 2.0 * mx.sigmoid(
            owner.block_inject_weight(normed) / owner.hc_count
        )
        got_mixed, got_hyper, got_inject = got
        assert got_hyper is x
        mx.eval(got_mixed, got_inject, ref_mixed, ref_inject)
        assert got_mixed.dtype == dtype
        assert got_inject.dtype == dtype
        assert np.array_equal(_bits(got_mixed), _bits(ref_mixed))
        assert np.array_equal(_bits(got_inject), _bits(ref_inject))
    else:
        mx.eval(got, ref_mixed)
        assert got.dtype == dtype
        assert np.array_equal(_bits(got), _bits(ref_mixed))


def test_hc_prefill_geometry_cache_and_bounds():
    assert hc_prefill._geometry((1, 32, 8192), 4, 2048) == 32
    assert hc_prefill._geometry((2, 4096, 8192), 4, 2048) == 8192
    assert hc_prefill._geometry((1, 31, 8192), 4, 2048) is None
    assert hc_prefill._geometry((1, 32, 8191), 4, 2048) is None
    assert hc_prefill._geometry((1, 32, 8192), 4, 2560) is None
    assert hc_prefill._kernels(4, 2048) is hc_prefill._kernels(4, 2048)
    assert hc_prefill._kernels(4, 2560) is not hc_prefill._kernels(4, 2048)
