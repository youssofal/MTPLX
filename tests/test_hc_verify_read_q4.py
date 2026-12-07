# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-row (M=1..15) 4-bit affine 2-launch hyper-connection verify read tests.

Run under the GPU lock:
    PYTHONPATH=$(pwd) python3 /Users/youssof/Projects/MTPLX-release/mtplx/outputs/v3-plan-20261203/run_with_gpu_lock.py \
        /Users/youssof/Projects/MTPLX-release/mtplx/.venv/bin/python -m pytest -v -s tests/test_hc_verify_read_q4.py

All tests use synthetic weights/tensors only (zero real checkpoint loads).
"""

from __future__ import annotations

import io
import time
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
import numpy as np
import pytest

from mtplx.kernels.hc_verify_read_q4 import (
    DEFAULT_GROUP_SIZE,
    ENV,
    GROUP_SIZE_ENV,
    bind_model_hc_q4,
    collect_q4_verify_packs,
    hc_final_mix_q4,
    hc_verify_q4_enabled,
    hc_verify_q4_group_size,
    hc_verify_q4_supported,
    hc_verify_read_q4,
    prepare_q4_verify_pack,
    unbind_model_hc_q4,
)
from mtplx.kernels.hc_verify_read_q8 import hc_verify_read_q8
from mtplx.models.qwen4_exp import GatedResidual

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="Metal GPU required for hc_verify_read_q4 kernels",
)

QWEN4_35B = SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=1e-6)
FLASH_NEXT = SimpleNamespace(hc_count=4, hidden_size=2560, hc_lowrank=320, rms_norm_eps=1e-6)


def _make_module(
    args: SimpleNamespace,
    *,
    dtype: mx.Dtype = mx.bfloat16,
    combine: bool = True,
    seed: int = 0,
) -> GatedResidual:
    module = GatedResidual(args, use_combine=combine)
    hcd = args.hc_count * args.hidden_size
    keys = mx.random.split(mx.random.key(seed), 4)
    module.hc_norm.weight = (1.0 + 0.05 * mx.random.normal((hcd,), key=keys[0])).astype(dtype)
    module.input_mix_weight_down.weight = (
        0.02 * mx.random.normal((args.hc_lowrank, hcd), key=keys[1])
    ).astype(dtype)
    module.input_mix_weight_up.weight = (
        0.02 * mx.random.normal((hcd, args.hc_lowrank), key=keys[2])
    ).astype(dtype)
    if combine:
        module.block_inject_weight.weight = (
            0.02 * mx.random.normal((args.hc_count, hcd), key=keys[3])
        ).astype(dtype)
    mx.eval(module.parameters())
    return module


def _make_inputs(
    args: SimpleNamespace,
    rows: int,
    *,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 1,
    rank3: bool = True,
):
    keys = mx.random.split(mx.random.key(seed), 3)
    hcd = args.hc_count * args.hidden_size
    lead = (1, rows) if rank3 else (rows,)
    x = (1.5 * mx.random.normal((*lead, hcd), key=keys[0])).astype(dtype)
    block = (1.0 * mx.random.normal((*lead, args.hidden_size), key=keys[1])).astype(dtype)
    gates = mx.random.uniform(0.0, 2.0, (*lead, args.hc_count), key=keys[2]).astype(dtype)
    mx.eval(x, block, gates)
    return x, block, gates


def _stock_gated_residual(
    module: GatedResidual,
    hyper: mx.array,
    pending: tuple[mx.array, mx.array] | None = None,
):
    """Exact stock BF16/FP16 GatedResidual reference."""
    x = hyper
    if pending is not None:
        block_out, p_inj = pending
        x = x + (block_out[..., None, :] * p_inj[..., :, None]).reshape(*x.shape)
    normed = module.hc_norm(x)
    down = module.input_mix_weight_down(normed) / module.hc_count
    small = down * mx.sigmoid(down)
    up = mx.sigmoid(module.input_mix_weight_up(small))
    up = up.reshape(*up.shape[:-1], module.hc_count, module.hidden_size)
    grouped = normed.reshape(*normed.shape[:-1], module.hc_count, module.hidden_size)
    mixed = mx.mean(up * grouped, axis=-2)
    if "block_inject_weight" not in module:
        return mixed
    inject = 2.0 * mx.sigmoid(module.block_inject_weight(normed) / module.hc_count)
    return mixed, x, inject


def _dequant_fp32_reference(
    pack: tuple,
    norm_w: mx.array,
    hyper: mx.array,
    *,
    hc: int,
    hidden: int,
    lowrank: int,
    group_size: int,
    eps: float = 1e-6,
    pending: tuple[mx.array, mx.array] | None = None,
    has_inject: bool = True,
):
    """Exact FP32 reference evaluated on the SAME dequantized 4-bit affine pack."""
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    w1 = mx.dequantize(w1_q, w1_s, w1_b, group_size=group_size, bits=4).astype(mx.float32)
    w2 = mx.dequantize(w2_q, w2_s, w2_b, group_size=group_size, bits=4).astype(mx.float32)
    x = hyper
    if pending is not None:
        block_out, p_inj = pending
        x = x + (block_out[..., None, :] * p_inj[..., :, None]).reshape(*x.shape)
    lead = x.shape[:-1]
    rows = x.size // (hc * hidden)
    x2 = x.reshape(rows, hc, hidden).astype(mx.float32)
    inv_rms = mx.rsqrt(mx.mean(x2 * x2, axis=-1, keepdims=True) + eps)
    normed = (x2 * inv_rms).reshape(rows, hc * hidden) * norm_w.astype(mx.float32)
    z1 = (normed @ w1.T) / float(hc)
    small = z1[:, :lowrank] * mx.sigmoid(z1[:, :lowrank])
    gates = mx.sigmoid(small @ w2.T).reshape(rows, hc, hidden)
    mixed = mx.mean(gates * normed.reshape(rows, hc, hidden), axis=1).reshape(*lead, hidden)
    if not has_inject:
        return mixed
    inject = (2.0 * mx.sigmoid(z1[:, lowrank : lowrank + hc])).reshape(*lead, hc)
    return mixed, x, inject


def _error_metrics(got: mx.array, ref: mx.array) -> tuple[float, float, float]:
    """Return (max_abs, rms, cos_sim) in float64."""
    a = np.asarray(got.astype(mx.float32), dtype=np.float64).reshape(-1)
    b = np.asarray(ref.astype(mx.float32), dtype=np.float64).reshape(-1)
    diff = a - b
    max_abs = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff * diff)))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cos_sim = float(np.dot(a, b) / denom) if denom > 0.0 else 1.0
    return max_abs, rms, cos_sim


def _bits(a: mx.array) -> np.ndarray:
    return np.asarray(mx.view(a, mx.uint16))


def _count_metal_kernels(*outputs: mx.array) -> int:
    buf = io.StringIO()
    mx.export_to_dot(buf, *outputs)
    return buf.getvalue().count("CustomKernel")


class _SyntheticLayer(nn.Module):
    def __init__(self, args: SimpleNamespace, seed: int):
        super().__init__()
        self.attn_hyper_connection = _make_module(args, combine=True, seed=seed)
        self.mlp_hyper_connection = _make_module(args, combine=True, seed=seed + 1)


class _SyntheticInner(nn.Module):
    def __init__(self, args: SimpleNamespace, n_layers: int = 2):
        super().__init__()
        self.layers = [_SyntheticLayer(args, seed=3000 + i * 10) for i in range(n_layers)]
        self.hyper_connection_mixer = _make_module(args, combine=False, seed=3999)


class _SyntheticModel(nn.Module):
    def __init__(self, args: SimpleNamespace, n_layers: int = 2):
        super().__init__()
        self.model = _SyntheticInner(args, n_layers=n_layers)


# ---------------------------------------------------------------------------
# 1. Env defaults, support predicate, pack invariants & 2-launch dispatch count
# ---------------------------------------------------------------------------


def test_env_defaults_off_and_group_size_parsing(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(GROUP_SIZE_ENV, raising=False)
    assert not hc_verify_q4_enabled()
    assert hc_verify_q4_group_size() == DEFAULT_GROUP_SIZE

    monkeypatch.setenv(ENV, "1")
    assert hc_verify_q4_enabled()

    monkeypatch.setenv(GROUP_SIZE_ENV, "32")
    assert hc_verify_q4_group_size() == 32
    monkeypatch.setenv(GROUP_SIZE_ENV, "64")
    assert hc_verify_q4_group_size() == 64

    monkeypatch.setenv(GROUP_SIZE_ENV, "128")
    with pytest.raises(ValueError, match="Unsupported Q4 group_size"):
        hc_verify_q4_group_size()

    monkeypatch.setenv(GROUP_SIZE_ENV, "not_an_int")
    with pytest.raises(ValueError, match="Invalid"):
        hc_verify_q4_group_size()


def test_support_predicate_contract():
    for gs in (32, 64):
        for rows in (1, 2, 3, 4, 8, 9, 15):
            for dtype in (mx.bfloat16, mx.float16):
                assert hc_verify_q4_supported(4, 2048, 256, rows, dtype, group_size=gs)
                assert hc_verify_q4_supported(4, 2560, 320, rows, dtype, group_size=gs)

    # Group-32 admits multiples of 32 that are not multiples of 64
    assert hc_verify_q4_supported(2, 1024, 96, 4, mx.bfloat16, group_size=32)
    assert not hc_verify_q4_supported(2, 1024, 96, 4, mx.bfloat16, group_size=64)
    assert hc_verify_q4_supported(8, 4096, 512, 4, mx.float16, group_size=64)

    # Unsupported boundaries
    assert not hc_verify_q4_supported(4, 2048, 256, 0, mx.bfloat16, group_size=64)
    assert hc_verify_q4_supported(4, 2048, 256, 16, mx.bfloat16, group_size=64)
    assert not hc_verify_q4_supported(4, 2048, 256, 17, mx.bfloat16, group_size=64)
    assert not hc_verify_q4_supported(3, 2048, 256, 4, mx.bfloat16, group_size=64)
    assert not hc_verify_q4_supported(16, 2048, 256, 4, mx.bfloat16, group_size=64)
    assert not hc_verify_q4_supported(4, 2048, 256, 4, mx.bfloat16, group_size=128)
    assert not hc_verify_q4_supported(4, 2048, 256, 4, mx.float32, group_size=64)


@pytest.mark.parametrize("group_size", [32, 64], ids=["gs32", "gs64"])
def test_pack_layout_bandwidth_reduction_and_bf16_preservation(group_size):
    module = _make_module(QWEN4_35B, seed=17)
    down_before = _bits(module.input_mix_weight_down.weight).copy()
    up_before = _bits(module.input_mix_weight_up.weight).copy()
    inj_before = _bits(module.block_inject_weight.weight).copy()

    pack = prepare_q4_verify_pack(module, group_size=group_size)
    assert len(pack) == 6
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack

    # Original BF16 weights stay bit-identical for prefill
    np.testing.assert_array_equal(_bits(module.input_mix_weight_down.weight), down_before)
    np.testing.assert_array_equal(_bits(module.input_mix_weight_up.weight), up_before)
    np.testing.assert_array_equal(_bits(module.block_inject_weight.weight), inj_before)

    assert tuple(w1_q.shape) == (260, 8192 // 8) and w1_q.dtype == mx.uint32
    assert tuple(w1_s.shape) == (260, 8192 // group_size) and w1_s.dtype == mx.bfloat16
    assert tuple(w1_b.shape) == (260, 8192 // group_size) and w1_b.dtype == mx.bfloat16
    assert tuple(w2_q.shape) == (8192, 256 // 8) and w2_q.dtype == mx.uint32
    assert tuple(w2_s.shape) == (8192, 256 // group_size) and w2_s.dtype == mx.bfloat16
    assert tuple(w2_b.shape) == (8192, 256 // group_size) and w2_b.dtype == mx.bfloat16

    pack_bytes = sum(int(t.nbytes) for t in pack)
    round_mb_80 = (pack_bytes * 80) / 1e6
    if group_size == 64:
        assert 188.0 <= round_mb_80 <= 193.0
    else:
        assert 209.0 <= round_mb_80 <= 214.0


@pytest.mark.parametrize("group_size", [32, 64], ids=["gs32", "gs64"])
@pytest.mark.parametrize("pending", [False, True], ids=["no_pending", "with_pending"])
def test_exact_2launch_dispatch_count_q4(group_size, pending):
    module = _make_module(QWEN4_35B, combine=True, seed=31)
    mixer = _make_module(QWEN4_35B, combine=False, seed=32)
    pack = prepare_q4_verify_pack(module, group_size=group_size)
    pm = prepare_q4_verify_pack(mixer, group_size=group_size)
    x, block, gates = _make_inputs(QWEN4_35B, rows=4, seed=33)

    outs = hc_verify_read_q4(
        x, module.hc_norm.weight, pack,
        hc=4, hidden=2048, lowrank=256, eps=1e-6,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    assert _count_metal_kernels(*outs) == 2

    fm = hc_final_mix_q4(
        x, mixer.hc_norm.weight, pm,
        hc=4, hidden=2048, lowrank=256, eps=1e-6,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    assert _count_metal_kernels(fm) == 2
    mx.eval(*outs, fm)


# ---------------------------------------------------------------------------
# 2. Numerical parity vs FP32 4-bit dequant oracle & BF16 stock GatedResidual
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [32, 64], ids=["gs32", "gs64"])
@pytest.mark.parametrize(
    "args",
    [QWEN4_35B, FLASH_NEXT],
    ids=["qwen4_35b_4x2048x256", "flash_next_4x2560x320"],
)
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8, 9, 15])
@pytest.mark.parametrize("pending", [False, True], ids=["no_pending", "with_pending"])
def test_verify_read_q4_matches_dequant_oracle_and_bf16_stock(group_size, args, rows, pending):
    module = _make_module(args, dtype=mx.bfloat16, combine=True, seed=100 + group_size + rows + int(pending))
    pack = prepare_q4_verify_pack(module, group_size=group_size)
    x, block, gates = _make_inputs(args, rows, dtype=mx.bfloat16, seed=200 + group_size + rows + int(pending))

    ref_mixed, ref_stream, ref_inject = _stock_gated_residual(
        module, x, pending=(block, gates) if pending else None
    )
    dq_mixed, dq_stream, dq_inject = _dequant_fp32_reference(
        pack,
        module.hc_norm.weight,
        x,
        hc=args.hc_count,
        hidden=args.hidden_size,
        lowrank=args.hc_lowrank,
        group_size=group_size,
        eps=args.rms_norm_eps,
        pending=(block, gates) if pending else None,
        has_inject=True,
    )
    got_mixed, got_stream, got_inject = hc_verify_read_q4(
        x,
        module.hc_norm.weight,
        pack,
        hc=args.hc_count,
        hidden=args.hidden_size,
        lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    mx.eval(
        ref_mixed, ref_stream, ref_inject,
        dq_mixed, dq_stream, dq_inject,
        got_mixed, got_stream, got_inject,
    )

    assert tuple(got_mixed.shape) == tuple(ref_mixed.shape)
    assert tuple(got_stream.shape) == tuple(ref_stream.shape)
    assert tuple(got_inject.shape) == tuple(ref_inject.shape)
    assert got_mixed.dtype == mx.bfloat16
    assert got_stream.dtype == mx.bfloat16
    assert got_inject.dtype == mx.bfloat16

    if not pending:
        assert got_stream is x
    else:
        np.testing.assert_array_equal(_bits(got_stream), _bits(ref_stream))

    # Gate 1: exact match to FP32 reference on the SAME 4-bit affine pack (BF16 output rounding floor)
    dq_m_max, dq_m_rms, dq_m_cos = _error_metrics(got_mixed, dq_mixed)
    dq_i_max, dq_i_rms, dq_i_cos = _error_metrics(got_inject, dq_inject)
    assert dq_m_rms < 5e-3 and dq_m_cos > 0.99998, f"Q4 dequant mixed rms={dq_m_rms}, max={dq_m_max}, cos={dq_m_cos}"
    assert dq_i_rms < 8e-3 and dq_i_cos > 0.9999, f"Q4 dequant inject rms={dq_i_rms}, max={dq_i_max}, cos={dq_i_cos}"

    # Gate 2: high fidelity vs unquantized BF16 stock GatedResidual
    m_max, m_rms, m_cos = _error_metrics(got_mixed, ref_mixed)
    i_max, i_rms, i_cos = _error_metrics(got_inject, ref_inject)
    assert m_cos > 0.9999 and m_rms < 1e-2, f"Q4 vs BF16 mixed rms={m_rms}, max={m_max}, cos={m_cos}"
    assert i_cos > 0.998 and i_rms < 5e-2, f"Q4 vs BF16 inject rms={i_rms}, max={i_max}, cos={i_cos}"


@pytest.mark.parametrize("group_size", [32, 64], ids=["gs32", "gs64"])
@pytest.mark.parametrize(
    "args",
    [QWEN4_35B, FLASH_NEXT],
    ids=["qwen4_35b_4x2048x256", "flash_next_4x2560x320"],
)
@pytest.mark.parametrize("rows", [1, 4, 8, 15])
@pytest.mark.parametrize("pending", [False, True], ids=["no_pending", "with_pending"])
def test_final_mix_q4_matches_dequant_oracle(group_size, args, rows, pending):
    mixer = _make_module(args, dtype=mx.bfloat16, combine=False, seed=350 + group_size + rows + int(pending))
    pack = prepare_q4_verify_pack(mixer, group_size=group_size)
    assert int(pack[0].shape[0]) == args.hc_lowrank

    x, block, gates = _make_inputs(args, rows, dtype=mx.bfloat16, seed=450 + group_size + rows + int(pending))
    dq_mixed = _dequant_fp32_reference(
        pack,
        mixer.hc_norm.weight,
        x,
        hc=args.hc_count,
        hidden=args.hidden_size,
        lowrank=args.hc_lowrank,
        group_size=group_size,
        eps=args.rms_norm_eps,
        pending=(block, gates) if pending else None,
        has_inject=False,
    )
    got_mixed = hc_final_mix_q4(
        x,
        mixer.hc_norm.weight,
        pack,
        hc=args.hc_count,
        hidden=args.hidden_size,
        lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    mx.eval(dq_mixed, got_mixed)
    assert tuple(got_mixed.shape) == tuple(dq_mixed.shape)
    m_max, m_rms, m_cos = _error_metrics(got_mixed, dq_mixed)
    assert m_rms < 5e-3 and m_cos > 0.99998, f"final_mix_q4 rms={m_rms}, max={m_max}, cos={m_cos}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "hc,hidden,lowrank,group_size",
    [
        (2, 1024, 96, 32),   # odd NG_up=3 with gs=32 (exercises lpc=2)
        (2, 1536, 128, 64),  # HC=2, gs=64
        (8, 1024, 256, 32),  # HC=8 (256 threads/TG), gs=32
        (4, 2048, 256, 64),  # Qwen4-35B, gs=64
        (4, 2560, 320, 32),  # Flash-Next, gs=32
        (2, 8256, 64, 64),   # wide stream D > 8192
    ],
)
def test_general_geometries_and_dtypes_q4(dtype, hc, hidden, lowrank, group_size):
    args = SimpleNamespace(hc_count=hc, hidden_size=hidden, hc_lowrank=lowrank, rms_norm_eps=1e-6)
    module = _make_module(args, dtype=dtype, combine=True, seed=550 + hc + lowrank + group_size)
    pack = prepare_q4_verify_pack(module, group_size=group_size)
    x, block, gates = _make_inputs(args, rows=4, dtype=dtype, seed=650 + hc, rank3=False)

    dq_mixed, dq_stream, dq_inject = _dequant_fp32_reference(
        pack, module.hc_norm.weight, x,
        hc=hc, hidden=hidden, lowrank=lowrank, group_size=group_size,
        eps=args.rms_norm_eps, pending=(block, gates), has_inject=True,
    )
    got_mixed, got_stream, got_inject = hc_verify_read_q4(
        x, module.hc_norm.weight, pack,
        hc=hc, hidden=hidden, lowrank=lowrank, eps=args.rms_norm_eps,
        group_size=group_size,
        pending_block_out=block, pending_inject=gates,
    )
    mx.eval(dq_mixed, dq_stream, dq_inject, got_mixed, got_stream, got_inject)
    np.testing.assert_array_equal(_bits(got_stream), _bits(dq_stream))
    _, m_rms, m_cos = _error_metrics(got_mixed, dq_mixed)
    _, i_rms, i_cos = _error_metrics(got_inject, dq_inject)
    assert m_rms < 5e-3 and m_cos > 0.99998
    assert i_rms < 8e-3 and i_cos > 0.9999


# ---------------------------------------------------------------------------
# 3. bind_model_hc_q4 helper & ReplaySite pinning contract
# ---------------------------------------------------------------------------


def test_bind_model_hc_q4_off_by_default_and_materializes_when_enabled(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    monkeypatch.delenv(GROUP_SIZE_ENV, raising=False)
    model = _SyntheticModel(QWEN4_35B, n_layers=2)
    params_before = {k for k, _ in tree_flatten(model.parameters())}

    # OFF by default — leaves model untouched
    res_off = bind_model_hc_q4(model)
    assert res_off["installed"] is False
    assert res_off["modules"] == 0
    assert res_off["packed_arrays"] == []
    assert collect_q4_verify_packs(model) == []

    # Enable via MTPLX_QWEN4_HC_VERIFY_Q4=1
    monkeypatch.setenv(ENV, "1")
    res_on = bind_model_hc_q4(model, group_size=64)
    assert res_on["installed"] is True
    assert res_on["modules"] == 5  # 2 layers * (attn + mlp) + 1 final mixer
    assert res_on["group_size"] == 64
    assert len(res_on["packed_arrays"]) == 5 * 6
    assert res_on["bytes"] > 0

    # Does not pollute model.parameters()
    params_after = {k for k, _ in tree_flatten(model.parameters())}
    assert params_after == params_before

    # ReplaySite collection returns the exact materialized buffers
    collected = collect_q4_verify_packs(model)
    assert len(collected) == 5 * 6
    for arr in collected:
        assert arr.nbytes > 0

    # Re-binding with group_size=32 re-packs cleanly
    res_32 = bind_model_hc_q4(model, group_size=32, force=True)
    assert res_32["installed"] is True
    assert res_32["modules"] == 5
    assert res_32["group_size"] == 32
    assert res_32["bytes"] > res_on["bytes"]

    # Clean unbind
    removed = unbind_model_hc_q4(model)
    assert removed == 5
    assert collect_q4_verify_packs(model) == []


# ---------------------------------------------------------------------------
# 4. mx.compile replay parity & validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("group_size", [32, 64], ids=["gs32", "gs64"])
@pytest.mark.parametrize("args", [QWEN4_35B, FLASH_NEXT], ids=["qwen4_35b", "flash_next"])
@pytest.mark.parametrize("rows", [1, 4, 8, 15])
def test_compiled_execution_matches_eager_bit_for_bit_q4(group_size, args, rows):
    mod1 = _make_module(args, dtype=mx.bfloat16, combine=True, seed=810 + group_size + rows)
    mod2 = _make_module(args, dtype=mx.bfloat16, combine=True, seed=860 + group_size + rows)
    mixer = _make_module(args, dtype=mx.bfloat16, combine=False, seed=895 + group_size + rows)
    p1 = prepare_q4_verify_pack(mod1, group_size=group_size)
    p2 = prepare_q4_verify_pack(mod2, group_size=group_size)
    pm = prepare_q4_verify_pack(mixer, group_size=group_size)

    def chain(h, b0, j0):
        m1, s1, j1 = hc_verify_read_q4(
            h, mod1.hc_norm.weight, p1,
            hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
            eps=args.rms_norm_eps,
        )
        m2, s2, j2 = hc_verify_read_q4(
            s1, mod2.hc_norm.weight, p2,
            hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
            eps=args.rms_norm_eps,
            pending_block_out=m1 + b0, pending_inject=j1,
        )
        mf = hc_final_mix_q4(
            s2, mixer.hc_norm.weight, pm,
            hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
            eps=args.rms_norm_eps,
            pending_block_out=m2, pending_inject=j2 + j0 * 0.0,
        )
        return mf, s2, j2

    compiled_chain = mx.compile(chain)

    for rep in range(2):
        x, block, gates = _make_inputs(args, rows, dtype=mx.bfloat16, seed=910 + rep * 17 + rows)
        e_out = chain(x, block, gates)
        c_out = compiled_chain(x, block, gates)
        mx.eval(*e_out, *c_out)
        for a, b in zip(e_out, c_out):
            np.testing.assert_array_equal(_bits(a), _bits(b))


def test_validation_errors_q4():
    module = _make_module(QWEN4_35B, seed=99)
    pack = prepare_q4_verify_pack(module, group_size=64)
    x, block, gates = _make_inputs(QWEN4_35B, rows=4, seed=101)

    # hc_final_mix_q4 accepts a full pack and matches hc_verify_read_q4 bit-for-bit
    full_mixed, _, _ = hc_verify_read_q4(
        x, module.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256,
    )
    final_mixed = hc_final_mix_q4(
        x, module.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256,
    )
    mx.eval(full_mixed, final_mixed)
    np.testing.assert_array_equal(_bits(full_mixed), _bits(final_mixed))

    with pytest.raises(ValueError, match="both be provided"):
        hc_verify_read_q4(
            x, module.hc_norm.weight, pack,
            hc=4, hidden=2048, lowrank=256, pending_block_out=block,
        )
    with pytest.raises(ValueError, match="does not match pack group_size"):
        hc_verify_read_q4(
            x, module.hc_norm.weight, pack,
            hc=4, hidden=2048, lowrank=256, group_size=32,
        )
    x_over = mx.concatenate([x, x, x, x, x[:, :1]], axis=1)  # 17 rows > MAX_ROWS=16
    mx.eval(x_over)
    with pytest.raises(ValueError, match="unsupported"):
        hc_verify_read_q4(
            x_over, module.hc_norm.weight, pack,
            hc=4, hidden=2048, lowrank=256,
        )


# ---------------------------------------------------------------------------
# 5. Synthetic accuracy report + 81x microbenchmark:
#    Q8 3-launch vs Q8 2-launch vs Q4(gs=32) 2-launch vs Q4(gs=64) 2-launch
# ---------------------------------------------------------------------------


def run_microbench_81_q8_vs_q4(
    hc: int = 4,
    hidden: int = 2048,
    lowrank: int = 256,
    rows: int = 4,
    n_reads: int = 81,
    warmup: int = 4,
    iters: int = 12,
) -> dict[str, float]:
    """Compare 81x chained reads: Q8-3L (243L) vs Q8-2L (162L) vs Q4-2L gs32/gs64 (162L)."""
    hcd = hc * hidden
    dtype = mx.bfloat16

    q8_layers = []
    q4_32_layers = []
    q4_64_layers = []
    for i in range(n_reads):
        ks = mx.random.split(mx.random.key(6000 + i), 4)
        gamma = (1.0 + 0.05 * mx.random.normal((hcd,), key=ks[0])).astype(dtype)
        wd = (0.02 * mx.random.normal((lowrank, hcd), key=ks[1])).astype(dtype)
        wu = (0.02 * mx.random.normal((hcd, lowrank), key=ks[2])).astype(dtype)
        wi = (0.02 * mx.random.normal((hc, hcd), key=ks[3])).astype(dtype)
        w1 = mx.concatenate([wd, wi], axis=0)
        p8 = tuple(mx.contiguous(t) for t in (*mx.quantize(w1, group_size=64, bits=8), *mx.quantize(wu, group_size=64, bits=8)))
        p4_32 = tuple(mx.contiguous(t) for t in (*mx.quantize(w1, group_size=32, bits=4), *mx.quantize(wu, group_size=32, bits=4)))
        p4_64 = tuple(mx.contiguous(t) for t in (*mx.quantize(w1, group_size=64, bits=4), *mx.quantize(wu, group_size=64, bits=4)))
        q8_layers.append((gamma, p8))
        q4_32_layers.append((gamma, p4_32))
        q4_64_layers.append((gamma, p4_64))

    x0 = (1.5 * mx.random.normal((rows, hcd))).astype(dtype)
    b0 = (1.0 * mx.random.normal((rows, hidden))).astype(dtype)
    j0 = mx.random.uniform(0.0, 2.0, (rows, hc)).astype(dtype)
    mx.eval(
        x0, b0, j0,
        *[t for g, p in q8_layers for t in (g, *p)],
        *[t for _, p in q4_32_layers for t in p],
        *[t for _, p in q4_64_layers for t in p],
    )

    def _run_q8(reps: int, use_2launch: bool):
        x, b, j = x0, b0, j0
        out = b0
        for _ in range(reps):
            for idx, (gamma, pack) in enumerate(q8_layers):
                out, x, j = hc_verify_read_q8(
                    x, gamma, pack,
                    hc=hc, hidden=hidden, lowrank=lowrank, eps=1e-6,
                    pending_block_out=b if idx > 0 else None,
                    pending_inject=j if idx > 0 else None,
                    use_2launch=use_2launch,
                )
                b = out
        return out, x, j

    def _run_q4(reps: int, layers_q4):
        x, b, j = x0, b0, j0
        out = b0
        for _ in range(reps):
            for idx, (gamma, pack) in enumerate(layers_q4):
                out, x, j = hc_verify_read_q4(
                    x, gamma, pack,
                    hc=hc, hidden=hidden, lowrank=lowrank, eps=1e-6,
                    pending_block_out=b if idx > 0 else None,
                    pending_inject=j if idx > 0 else None,
                )
                b = out
        return out, x, j

    def _measure(fn_builder):
        c1 = mx.compile(lambda: fn_builder(1))
        c4 = mx.compile(lambda: fn_builder(4))
        for _ in range(warmup):
            mx.eval(*c1())
            mx.eval(*c4())
        t1, t4 = [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            mx.eval(*c1())
            t1.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            mx.eval(*c4())
            t4.append((time.perf_counter() - t0) * 1000.0)
        t1.sort()
        t4.sort()
        wall_ms = t1[len(t1) // 2]
        gpu_ms = (t4[len(t4) // 2] - wall_ms) / 3.0
        return wall_ms, gpu_ms

    q8_3l_wall, q8_3l_gpu = _measure(lambda r: _run_q8(r, False))
    q8_2l_wall, q8_2l_gpu = _measure(lambda r: _run_q8(r, True))
    q4_32_wall, q4_32_gpu = _measure(lambda r: _run_q4(r, q4_32_layers))
    q4_64_wall, q4_64_gpu = _measure(lambda r: _run_q4(r, q4_64_layers))

    bytes_q8 = n_reads * (
        ((lowrank + hc) * hcd + 2 * (lowrank + hc) * (hcd // 64) * 2)
        + (hcd * lowrank + 2 * hcd * (lowrank // 64) * 2)
    )
    bytes_q4_32 = n_reads * (
        ((lowrank + hc) * (hcd // 2) + 2 * (lowrank + hc) * (hcd // 32) * 2)
        + (hcd * (lowrank // 2) + 2 * hcd * (lowrank // 32) * 2)
    )
    bytes_q4_64 = n_reads * (
        ((lowrank + hc) * (hcd // 2) + 2 * (lowrank + hc) * (hcd // 64) * 2)
        + (hcd * (lowrank // 2) + 2 * hcd * (lowrank // 64) * 2)
    )
    return {
        "q8_mb": bytes_q8 / 1e6,
        "q4_32_mb": bytes_q4_32 / 1e6,
        "q4_64_mb": bytes_q4_64 / 1e6,
        "q8_3l_wall_ms": q8_3l_wall,
        "q8_2l_wall_ms": q8_2l_wall,
        "q4_32_wall_ms": q4_32_wall,
        "q4_64_wall_ms": q4_64_wall,
        "q8_3l_gpu_ms": q8_3l_gpu,
        "q8_2l_gpu_ms": q8_2l_gpu,
        "q4_32_gpu_ms": q4_32_gpu,
        "q4_64_gpu_ms": q4_64_gpu,
        "launches_3l": n_reads * 3,
        "launches_2l": n_reads * 2,
    }


def test_microbench_81_reads_q8_3l_vs_q8_2l_vs_q4_2l():
    res = run_microbench_81_q8_vs_q4(hc=4, hidden=2048, lowrank=256, rows=4, n_reads=81, warmup=3, iters=10)
    print(
        f"\n[HC 81x M=4 (4,2048,256)] "
        f"launches: {res['launches_3l']} -> {res['launches_2l']} (-{res['launches_3l'] - res['launches_2l']}) | "
        f"DRAM: Q8={res['q8_mb']:.1f}MB -> Q4(gs32)={res['q4_32_mb']:.1f}MB / Q4(gs64)={res['q4_64_mb']:.1f}MB "
        f"(-{res['q8_mb'] - res['q4_64_mb']:.1f}MB) | "
        f"GPU: Q8-3L={res['q8_3l_gpu_ms']:.3f}ms | Q8-2L={res['q8_2l_gpu_ms']:.3f}ms | "
        f"Q4-2L(gs32)={res['q4_32_gpu_ms']:.3f}ms | Q4-2L(gs64)={res['q4_64_gpu_ms']:.3f}ms"
    )
    assert res["q4_64_mb"] < res["q8_mb"] * 0.55
    assert res["q4_32_mb"] < res["q8_mb"] * 0.60


if __name__ == "__main__":
    for label, geom in [("Qwen4-35B-A3B", (4, 2048, 256)), ("Flash-Next", (4, 2560, 320))]:
        r = run_microbench_81_q8_vs_q4(*geom, rows=4, n_reads=81, warmup=5, iters=20)
        print(
            f"{label} {geom} M=4 81x: "
            f"Q8-3L={r['q8_mb']:.1f}MB 243L ({r['q8_3l_gpu_ms']:.3f}ms GPU / {r['q8_3l_wall_ms']:.3f}ms wall) | "
            f"Q8-2L={r['q8_mb']:.1f}MB 162L ({r['q8_2l_gpu_ms']:.3f}ms GPU / {r['q8_2l_wall_ms']:.3f}ms wall) | "
            f"Q4-gs32-2L={r['q4_32_mb']:.1f}MB 162L ({r['q4_32_gpu_ms']:.3f}ms GPU / {r['q4_32_wall_ms']:.3f}ms wall) | "
            f"Q4-gs64-2L={r['q4_64_mb']:.1f}MB 162L ({r['q4_64_gpu_ms']:.3f}ms GPU / {r['q4_64_wall_ms']:.3f}ms wall)"
        )
