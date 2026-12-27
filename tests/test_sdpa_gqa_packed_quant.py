"""Exactness tests for the dequant-in-flight q8/q4 packed GQA kernel.

Contract: identical math to (dequantize_symmetric -> fp32 attention) on the
same quantized rows. The comparator is the bf16 packed kernel run on the
dequantized rows — same topology, so the quant kernel must land at least as
close to the fp32 reference (it skips the bf16 round-trip the comparator pays).
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from mtplx.kv_quant import dequantize_symmetric, quantize_symmetric  # noqa: E402
from mtplx.kernels.sdpa_gqa_packed import sdpa_gqa_packed_tail  # noqa: E402
from mtplx.kernels.sdpa_gqa_packed_quant import (  # noqa: E402
    sdpa_gqa_packed_tail_quant,
)

METAL = mx.metal.is_available()

HQ, HK, D = 24, 4, 256
SCALE = D**-0.5


def _ref_tail_causal(q, k, v, scale):
    qf = q.astype(mx.float32)
    kf = mx.repeat(k.astype(mx.float32), qf.shape[1] // k.shape[1], axis=1)
    vf = mx.repeat(v.astype(mx.float32), qf.shape[1] // v.shape[1], axis=1)
    n_kv = kf.shape[2]
    q_len = qf.shape[2]
    scores = (qf * scale) @ kf.transpose(0, 1, 3, 2)
    q_pos = mx.arange(n_kv - q_len, n_kv)[:, None]
    k_pos = mx.arange(n_kv)[None, :]
    mask = (k_pos <= q_pos)[None, None]
    scores = mx.where(mask, scores, mx.full(scores.shape, -1e30))
    return mx.softmax(scores, axis=-1) @ vf


@pytest.mark.skipif(not METAL, reason="requires Metal")
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("q_len", [1, 2, 4, 5, 8])
@pytest.mark.parametrize("offset", [515, 2051])
def test_quant_matches_dequantized_fp32_reference(bits, q_len, offset):
    mx.random.seed(offset * 100 + q_len * 10 + bits)
    capacity = offset + 173
    q = mx.random.normal((1, HQ, q_len, D)).astype(mx.bfloat16)
    keys = mx.random.normal((1, HK, capacity, D)).astype(mx.bfloat16)
    values = mx.random.normal((1, HK, capacity, D)).astype(mx.bfloat16)
    mx.eval(q, keys, values)

    k_q, k_scale = quantize_symmetric(keys, bits=bits)
    v_q, v_scale = quantize_symmetric(values, bits=bits)
    mx.eval(k_q, k_scale, v_q, v_scale)

    # The ground truth the kernel must reproduce: fp32 attention over the
    # DEQUANTIZED rows (the quantization error itself is the quality lane's
    # business, not the kernel's).
    k_deq = dequantize_symmetric(k_q, k_scale, bits=bits, head_dim=D)
    v_deq = dequantize_symmetric(v_q, v_scale, bits=bits, head_dim=D)
    ref = _ref_tail_causal(q, k_deq[..., :offset, :], v_deq[..., :offset, :], SCALE)

    out = sdpa_gqa_packed_tail_quant(
        queries=q,
        k_q=k_q,
        k_scale=k_scale,
        v_q=v_q,
        v_scale=v_scale,
        offset=offset,
        scale=SCALE,
        bits=bits,
    )
    assert out is not None, "quant kernel bailed"
    my_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref)).item())

    if q_len >= 2:
        # Same-topology comparator: bf16 kernel on the dequantized rows pays
        # an extra bf16 round-trip; the quant kernel must not do worse.
        k_bf = k_deq.astype(mx.bfloat16)
        v_bf = v_deq.astype(mx.bfloat16)
        mx.eval(k_bf, v_bf)
        comp = sdpa_gqa_packed_tail(
            queries=q, keys=k_bf, values=v_bf, offset=offset, scale=SCALE
        )
        assert comp is not None
        comp_diff = float(mx.max(mx.abs(comp.astype(mx.float32) - ref)).item())
        assert my_diff <= comp_diff + 1e-3, (my_diff, comp_diff)
    else:
        assert my_diff < 2e-2, my_diff


@pytest.mark.skipif(not METAL, reason="requires Metal")
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("q_len", [1, 4, 5])
def test_quant_matches_dequantized_fp32_reference_d64_d128(head_dim, bits, q_len):
    offset = 515
    mx.random.seed(head_dim * 100 + q_len * 10 + bits)
    capacity = offset + 173
    scale = head_dim**-0.5
    q = mx.random.normal((1, HQ, q_len, head_dim)).astype(mx.bfloat16)
    keys = mx.random.normal((1, HK, capacity, head_dim)).astype(mx.bfloat16)
    values = mx.random.normal((1, HK, capacity, head_dim)).astype(mx.bfloat16)
    mx.eval(q, keys, values)

    k_q, k_scale = quantize_symmetric(keys, bits=bits)
    v_q, v_scale = quantize_symmetric(values, bits=bits)
    mx.eval(k_q, k_scale, v_q, v_scale)

    k_deq = dequantize_symmetric(k_q, k_scale, bits=bits, head_dim=head_dim)
    v_deq = dequantize_symmetric(v_q, v_scale, bits=bits, head_dim=head_dim)
    ref = _ref_tail_causal(q, k_deq[..., :offset, :], v_deq[..., :offset, :], scale)

    out = sdpa_gqa_packed_tail_quant(
        queries=q,
        k_q=k_q,
        k_scale=k_scale,
        v_q=v_q,
        v_scale=v_scale,
        offset=offset,
        scale=scale,
        bits=bits,
    )
    assert out is not None, f"quant kernel bailed at D={head_dim} bits={bits}"
    my_diff = float(mx.max(mx.abs(out.astype(mx.float32) - ref)).item())
    assert my_diff < 2e-2, (head_dim, bits, q_len, my_diff)


@pytest.mark.skipif(not METAL, reason="requires Metal")
def test_quant_contract_bails():
    q = mx.random.normal((1, HQ, 4, D)).astype(mx.bfloat16)
    keys = mx.random.normal((1, HK, 600, D)).astype(mx.bfloat16)
    k_q, k_scale = quantize_symmetric(keys, bits=8)
    # wrong bits
    assert sdpa_gqa_packed_tail_quant(
        queries=q, k_q=k_q, k_scale=k_scale, v_q=k_q, v_scale=k_scale,
        offset=500, scale=SCALE, bits=2,
    ) is None
    # scale dtype contract
    assert sdpa_gqa_packed_tail_quant(
        queries=q, k_q=k_q, k_scale=k_scale.astype(mx.float16), v_q=k_q,
        v_scale=k_scale, offset=500, scale=SCALE, bits=8,
    ) is None


def _as_pages(x: mx.array, block_size: int) -> mx.array:
    _, hk, cap, width = (int(v) for v in x.shape)
    return mx.contiguous(x[0].transpose(1, 0, 2)).reshape(
        cap // block_size, block_size, hk, width
    )


@pytest.mark.skipif(not METAL, reason="requires Metal")
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("head_dim", [64, 128, 256])
@pytest.mark.parametrize("q_len", [1, 4, 8])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_token_major_paged_is_bit_exact_with_head_major(bits, head_dim, q_len, dtype):
    offset, block_size = 515, 16
    capacity = ((offset + 173 + block_size - 1) // block_size) * block_size
    scale = head_dim**-0.5
    mx.random.seed(head_dim * 100 + q_len * 10 + bits + int(dtype == mx.float16))
    q = mx.random.normal((1, HQ, q_len, head_dim)).astype(dtype)
    k_q, k_s = quantize_symmetric(mx.random.normal((1, HK, capacity, head_dim)).astype(dtype), bits=bits)
    v_q, v_s = quantize_symmetric(mx.random.normal((1, HK, capacity, head_dim)).astype(dtype), bits=bits)
    kp, vp, ksp, vsp = (_as_pages(t, block_size) for t in (k_q, v_q, k_s, v_s))
    mx.eval(q, k_q, k_s, v_q, v_s, kp, vp, ksp, vsp)

    ref = sdpa_gqa_packed_tail_quant(
        queries=q, k_q=k_q, k_scale=k_s, v_q=v_q, v_scale=v_s,
        offset=offset, scale=scale, bits=bits,
    )
    got = sdpa_gqa_packed_tail_quant(
        queries=q, k_q=kp, k_scale=ksp, v_q=vp, v_scale=vsp,
        offset=offset, scale=scale, bits=bits, token_major=True,
    )
    assert ref is not None and got is not None and got.dtype == dtype
    mx.eval(ref, got)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0


@pytest.mark.skipif(not METAL, reason="requires Metal")
def test_token_major_paged_3d_scales_compile_constant_space_and_bounds():
    # 3D scales + mx.compile with array offset + max_offset.
    offset, block_size, capacity = 1024, 16, 1152
    mx.random.seed(1024)
    q = mx.random.normal((1, HQ, 4, D)).astype(mx.bfloat16)
    k_q, k_s = quantize_symmetric(mx.random.normal((1, HK, capacity, D)).astype(mx.bfloat16), bits=4)
    v_q, v_s = quantize_symmetric(mx.random.normal((1, HK, capacity, D)).astype(mx.bfloat16), bits=4)
    kp, vp, ksp, vsp = (_as_pages(t, block_size) for t in (k_q, v_q, k_s, v_s))
    mx.eval(q, k_q, k_s, v_q, v_s, kp, vp, ksp, vsp)
    ref = sdpa_gqa_packed_tail_quant(
        queries=q, k_q=k_q, k_scale=k_s, v_q=v_q, v_scale=v_s,
        offset=offset, scale=SCALE, bits=4, max_offset=offset,
    )
    out_3d = sdpa_gqa_packed_tail_quant(
        queries=q, k_q=kp, k_scale=ksp[..., 0], v_q=vp, v_scale=vsp[..., 0],
        offset=offset, scale=SCALE, bits=4, max_offset=offset, token_major=True,
    )
    compiled = mx.compile(
        lambda qq, off: sdpa_gqa_packed_tail_quant(
            queries=qq, k_q=kp, k_scale=ksp, v_q=vp, v_scale=vsp,
            offset=off, scale=SCALE, bits=4, max_offset=offset, token_major=True,
        )
    )(q, mx.array(offset, dtype=mx.int32))
    mx.eval(ref, out_3d, compiled)
    assert float(mx.max(mx.abs(out_3d.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0
    assert float(mx.max(mx.abs(compiled.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0

    # Tiny <8-element scales (Metal constant address space).
    tq = mx.random.normal((1, 2, 1, 64)).astype(mx.bfloat16)
    tk_q, tk_s = quantize_symmetric(mx.random.normal((1, 1, 4, 64)).astype(mx.bfloat16), bits=4)
    tv_q, tv_s = quantize_symmetric(mx.random.normal((1, 1, 4, 64)).astype(mx.bfloat16), bits=4)
    t_ref = sdpa_gqa_packed_tail_quant(
        queries=tq, k_q=tk_q, k_scale=tk_s, v_q=tv_q, v_scale=tv_s, offset=4, scale=0.125, bits=4,
    )
    t_got = sdpa_gqa_packed_tail_quant(
        queries=tq, k_q=_as_pages(tk_q, 4), k_scale=_as_pages(tk_s, 4),
        v_q=_as_pages(tv_q, 4), v_scale=_as_pages(tv_s, 4),
        offset=4, scale=0.125, bits=4, token_major=True,
    )
    mx.eval(t_ref, t_got)
    assert float(mx.max(mx.abs(t_got.astype(mx.float32) - t_ref.astype(mx.float32))).item()) == 0.0

    # Layout mismatch, int overflow bail, and eager array overflow ValueError.
    assert sdpa_gqa_packed_tail_quant(
        queries=q, k_q=kp, k_scale=ksp, v_q=vp[:2], v_scale=vsp,
        offset=32, scale=SCALE, bits=4, token_major=True,
    ) is None
    assert sdpa_gqa_packed_tail_quant(
        queries=q, k_q=kp, k_scale=ksp, v_q=vp, v_scale=vsp,
        offset=capacity + 1, scale=SCALE, bits=4, token_major=True,
    ) is None
    with pytest.raises(ValueError, match="past the KV buffers"):
        sdpa_gqa_packed_tail_quant(
            queries=q, k_q=kp, k_scale=ksp, v_q=vp, v_scale=vsp,
            offset=mx.array(capacity + 1, dtype=mx.int32), scale=SCALE, bits=4, token_major=True,
        )
