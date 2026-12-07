# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-row (M=1..15) 8-bit affine hyper-connection verify read tests.

Run under the GPU lock:
    PYTHONPATH=$(pwd) python3 /Users/youssof/Projects/MTPLX-release/mtplx/outputs/v3-plan-20261203/run_with_gpu_lock.py \
        /Users/youssof/Projects/MTPLX-release/mtplx/.venv/bin/python -m pytest -v -s tests/test_hc_verify_read_q8.py

All tests use synthetic weights/tensors only (zero real checkpoint loads).
"""

from __future__ import annotations

import io
import time
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mtplx.kernels import hc_verify_read
from mtplx.kernels.hc_verify_read_q8 import (
    ENV_2LAUNCH,
    hc_final_mix_q8,
    hc_verify_q8_2launch_enabled,
    hc_verify_q8_supported,
    hc_verify_read_q8,
    prepare_q8_verify_pack,
)
from mtplx.kernels.hyper_connection_v3 import prepare_v3_pack
from mtplx.models.qwen4_exp import GatedResidual

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(),
    reason="Metal GPU required for hc_verify_read_q8 kernels",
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
    """Exact stock BF16/FP16 GatedResidual reference (independent of any fused flags)."""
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
    eps: float = 1e-6,
    pending: tuple[mx.array, mx.array] | None = None,
    has_inject: bool = True,
):
    """Exact FP32 reference evaluated on the SAME dequantized 8-bit affine pack."""
    w1_q, w1_s, w1_b, w2_q, w2_s, w2_b = pack
    w1 = mx.dequantize(w1_q, w1_s, w1_b, group_size=64, bits=8).astype(mx.float32)
    w2 = mx.dequantize(w2_q, w2_s, w2_b, group_size=64, bits=8).astype(mx.float32)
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
    """Count Metal CustomKernel primitives in the unevaluated MLX graph."""
    buf = io.StringIO()
    mx.export_to_dot(buf, *outputs)
    return buf.getvalue().count("CustomKernel")


# ---------------------------------------------------------------------------
# 1. Support predicate, pack invariants & exact 2-launch dispatch count
# ---------------------------------------------------------------------------


def test_support_predicate_contract():
    # Primary target geometries across full M=1..15 range
    for rows in (1, 2, 3, 4, 8, 9, 15):
        for dtype in (mx.bfloat16, mx.float16):
            assert hc_verify_q8_supported(4, 2048, 256, rows, dtype)
            assert hc_verify_q8_supported(4, 2560, 320, rows, dtype)
    # Other supported HC counts and multiples of 64
    assert hc_verify_q8_supported(2, 1536, 64, 4, mx.bfloat16)
    assert hc_verify_q8_supported(8, 4096, 512, 4, mx.float16)
    assert hc_verify_q8_supported(4, 5120, 640, 1, mx.bfloat16)

    # Unsupported boundaries
    assert not hc_verify_q8_supported(4, 2048, 256, 0, mx.bfloat16)
    assert hc_verify_q8_supported(4, 2048, 256, 16, mx.bfloat16)
    assert not hc_verify_q8_supported(4, 2048, 256, 17, mx.bfloat16)
    assert not hc_verify_q8_supported(3, 2048, 256, 4, mx.bfloat16)
    assert not hc_verify_q8_supported(16, 2048, 256, 4, mx.bfloat16)
    assert not hc_verify_q8_supported(4, 2080, 256, 4, mx.bfloat16)
    assert not hc_verify_q8_supported(4, 2048, 288, 4, mx.bfloat16)
    assert not hc_verify_q8_supported(4, 2048, 256, 4, mx.float32)


def test_pack_keeps_bf16_weights_untouched_and_matches_v3_layout():
    module = _make_module(QWEN4_35B, seed=7)
    down_before = _bits(module.input_mix_weight_down.weight).copy()
    up_before = _bits(module.input_mix_weight_up.weight).copy()
    inj_before = _bits(module.block_inject_weight.weight).copy()

    pack = prepare_q8_verify_pack(module)
    v3_pack = prepare_v3_pack(module)

    assert len(pack) == 6
    # Original BF16 module weights remain completely untouched for prefill
    np.testing.assert_array_equal(_bits(module.input_mix_weight_down.weight), down_before)
    np.testing.assert_array_equal(_bits(module.input_mix_weight_up.weight), up_before)
    np.testing.assert_array_equal(_bits(module.block_inject_weight.weight), inj_before)
    assert module.input_mix_weight_down.weight.dtype == mx.bfloat16

    # Bit-identical 6-tuple layout to hyper_connection_v3.prepare_v3_pack
    for a, b in zip(pack, v3_pack):
        assert tuple(a.shape) == tuple(b.shape)
        assert a.dtype == b.dtype
        assert bool(mx.array_equal(a, b).item())


@pytest.mark.parametrize("args", [QWEN4_35B, FLASH_NEXT], ids=["qwen4_35b", "flash_next"])
@pytest.mark.parametrize("pending", [False, True], ids=["no_pending", "with_pending"])
def test_exact_2launch_vs_3launch_dispatch_count(args, pending, monkeypatch):
    monkeypatch.delenv(ENV_2LAUNCH, raising=False)
    assert hc_verify_q8_2launch_enabled()

    module = _make_module(args, dtype=mx.bfloat16, combine=True, seed=11)
    mixer = _make_module(args, dtype=mx.bfloat16, combine=False, seed=12)
    pack = prepare_q8_verify_pack(module)
    pm = prepare_q8_verify_pack(mixer)
    x, block, gates = _make_inputs(args, rows=4, dtype=mx.bfloat16, seed=13)

    # Default path emits exactly 2 Metal dispatches (regular + final mixer)
    outs_2l = hc_verify_read_q8(
        x, module.hc_norm.weight, pack,
        hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    assert _count_metal_kernels(*outs_2l) == 2

    fm_2l = hc_final_mix_q8(
        x, mixer.hc_norm.weight, pm,
        hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    assert _count_metal_kernels(fm_2l) == 2

    # Rollback switch MTPLX_QWEN4_HC_VERIFY_Q8_2LAUNCH=0 cleanly restores 3-launch
    monkeypatch.setenv(ENV_2LAUNCH, "0")
    assert not hc_verify_q8_2launch_enabled()
    outs_3l = hc_verify_read_q8(
        x, module.hc_norm.weight, pack,
        hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    assert _count_metal_kernels(*outs_3l) == 3

    fm_3l = hc_final_mix_q8(
        x, mixer.hc_norm.weight, pm,
        hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
    )
    assert _count_metal_kernels(fm_3l) == 3
    mx.eval(*outs_2l, *outs_3l, fm_2l, fm_3l)


def test_81_read_chain_cuts_243_to_162_launches():
    """Verify full 81-read Qwen4-35B chain emits exactly 162 Metal launches (vs 243)."""
    module = _make_module(QWEN4_35B, dtype=mx.bfloat16, combine=True, seed=21)
    mixer = _make_module(QWEN4_35B, dtype=mx.bfloat16, combine=False, seed=22)
    pack = prepare_q8_verify_pack(module)
    pm = prepare_q8_verify_pack(mixer)
    x, b, j = _make_inputs(QWEN4_35B, rows=4, dtype=mx.bfloat16, seed=23)

    def _trace(use_2launch: bool):
        h, blk, inj = x, b, j
        for idx in range(80):
            blk, h, inj = hc_verify_read_q8(
                h, module.hc_norm.weight, pack,
                hc=4, hidden=2048, lowrank=256, eps=1e-6,
                pending_block_out=blk if idx > 0 else None,
                pending_inject=inj if idx > 0 else None,
                use_2launch=use_2launch,
            )
        final = hc_final_mix_q8(
            h, mixer.hc_norm.weight, pm,
            hc=4, hidden=2048, lowrank=256, eps=1e-6,
            pending_block_out=blk, pending_inject=inj,
            use_2launch=use_2launch,
        )
        return final, h, inj

    outs_2l = _trace(True)
    outs_3l = _trace(False)
    assert _count_metal_kernels(*outs_2l) == 162
    assert _count_metal_kernels(*outs_3l) == 243
    mx.eval(*outs_2l, *outs_3l)


# ---------------------------------------------------------------------------
# 2. Numerical parity: 2-launch Q8 vs 3-launch Q8, BF16 stock, and FP32 oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [QWEN4_35B, FLASH_NEXT],
    ids=["qwen4_35b_4x2048x256", "flash_next_4x2560x320"],
)
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8, 9, 15])
@pytest.mark.parametrize("pending", [False, True], ids=["no_pending", "with_pending"])
def test_verify_read_q8_matches_3launch_bf16_stock_and_dequant_oracle(args, rows, pending):
    module = _make_module(args, dtype=mx.bfloat16, combine=True, seed=100 + rows + int(pending))
    pack = prepare_q8_verify_pack(module)
    x, block, gates = _make_inputs(args, rows, dtype=mx.bfloat16, seed=200 + rows + int(pending))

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
        eps=args.rms_norm_eps,
        pending=(block, gates) if pending else None,
        has_inject=True,
    )
    q8_3l_mixed, q8_3l_stream, q8_3l_inject = hc_verify_read_q8(
        x,
        module.hc_norm.weight,
        pack,
        hc=args.hc_count,
        hidden=args.hidden_size,
        lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
        use_2launch=False,
    )
    got_mixed, got_stream, got_inject = hc_verify_read_q8(
        x,
        module.hc_norm.weight,
        pack,
        hc=args.hc_count,
        hidden=args.hidden_size,
        lowrank=args.hc_lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block if pending else None,
        pending_inject=gates if pending else None,
        use_2launch=True,
    )
    mx.eval(
        ref_mixed, ref_stream, ref_inject,
        dq_mixed, dq_stream, dq_inject,
        q8_3l_mixed, q8_3l_stream, q8_3l_inject,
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
        # Fused residual write must be bit-identical to stock two-step 16-bit write & 3-launch
        np.testing.assert_array_equal(_bits(got_stream), _bits(ref_stream))
        np.testing.assert_array_equal(_bits(got_stream), _bits(q8_3l_stream))

    # Gate 0: 2-launch Q8 vs 3-launch Q8 parity (cos_sim >= 0.99999)
    q3_m_max, q3_m_rms, q3_m_cos = _error_metrics(got_mixed, q8_3l_mixed)
    q3_i_max, q3_i_rms, q3_i_cos = _error_metrics(got_inject, q8_3l_inject)
    assert q3_m_cos >= 0.99999, f"2L vs 3L mixed cos={q3_m_cos}, rms={q3_m_rms}, max={q3_m_max}"
    assert q3_i_cos >= 0.99999, f"2L vs 3L inject cos={q3_i_cos}, rms={q3_i_rms}, max={q3_i_max}"

    # Gate 1: exact match to FP32 reference on the SAME 8-bit pack (bf16 rounding floor only)
    dq_m_max, dq_m_rms, dq_m_cos = _error_metrics(got_mixed, dq_mixed)
    dq_i_max, dq_i_rms, dq_i_cos = _error_metrics(got_inject, dq_inject)
    assert dq_m_rms < 5e-3 and dq_m_cos > 0.99999, f"dequant mixed rms={dq_m_rms}, max={dq_m_max}, cos={dq_m_cos}"
    assert dq_i_rms < 5e-3 and dq_i_cos > 0.99999, f"dequant inject rms={dq_i_rms}, max={dq_i_max}, cos={dq_i_cos}"

    # Gate 2: quantization-floor match vs exact BF16 stock GatedResidual
    m_max, m_rms, m_cos = _error_metrics(got_mixed, ref_mixed)
    i_max, i_rms, i_cos = _error_metrics(got_inject, ref_inject)
    assert m_rms < 5e-3 and m_cos > 0.9999, f"bf16 mixed rms={m_rms}, max={m_max}, cos={m_cos}"
    i_rms_tol = 5e-3 if got_inject.size >= 16 else 8e-3
    assert i_rms < i_rms_tol and i_max <= 0.015625 and i_cos > 0.9999, (
        f"bf16 inject rms={i_rms}, max={i_max}, cos={i_cos}"
    )


@pytest.mark.parametrize(
    "args",
    [QWEN4_35B, FLASH_NEXT],
    ids=["qwen4_35b_4x2048x256", "flash_next_4x2560x320"],
)
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 8, 9, 15])
@pytest.mark.parametrize("pending", [False, True], ids=["no_pending", "with_pending"])
def test_final_mix_q8_matches_bf16_stock(args, rows, pending):
    mixer = _make_module(args, dtype=mx.bfloat16, combine=False, seed=300 + rows + int(pending))
    pack = prepare_q8_verify_pack(mixer)
    assert int(pack[0].shape[0]) == args.hc_lowrank

    x, block, gates = _make_inputs(args, rows, dtype=mx.bfloat16, seed=400 + rows + int(pending))
    ref_mixed = _stock_gated_residual(mixer, x, pending=(block, gates) if pending else None)
    got_mixed = hc_final_mix_q8(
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
    mx.eval(ref_mixed, got_mixed)
    assert tuple(got_mixed.shape) == tuple(ref_mixed.shape)
    m_max, m_rms, m_cos = _error_metrics(got_mixed, ref_mixed)
    assert m_rms < 5e-3 and m_cos > 0.9999, f"final_mix rms={m_rms}, max={m_max}, cos={m_cos}"


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(
    "hc,hidden,lowrank",
    [
        (2, 1024, 64),   # NG_up = 1
        (2, 1536, 128),  # NG_up = 2
        (8, 1024, 256),  # HC=8 (256 threads/TG)
        (4, 2048, 256),  # Qwen4-35B
        (4, 2560, 320),  # Flash-Next (NG_up = 5)
    ],
)
def test_general_geometries_and_dtypes(dtype, hc, hidden, lowrank):
    args = SimpleNamespace(hc_count=hc, hidden_size=hidden, hc_lowrank=lowrank, rms_norm_eps=1e-6)
    module = _make_module(args, dtype=dtype, combine=True, seed=500 + hc + lowrank)
    pack = prepare_q8_verify_pack(module)
    x, block, gates = _make_inputs(args, rows=4, dtype=dtype, seed=600 + hc, rank3=False)

    ref_mixed, ref_stream, ref_inject = _stock_gated_residual(module, x, pending=(block, gates))
    got_3l_mixed, _, got_3l_inject = hc_verify_read_q8(
        x, module.hc_norm.weight, pack,
        hc=hc, hidden=hidden, lowrank=lowrank, eps=args.rms_norm_eps,
        pending_block_out=block, pending_inject=gates, use_2launch=False,
    )
    got_mixed, got_stream, got_inject = hc_verify_read_q8(
        x,
        module.hc_norm.weight,
        pack,
        hc=hc,
        hidden=hidden,
        lowrank=lowrank,
        eps=args.rms_norm_eps,
        pending_block_out=block,
        pending_inject=gates,
        use_2launch=True,
    )
    mx.eval(
        ref_mixed, ref_stream, ref_inject,
        got_3l_mixed, got_3l_inject,
        got_mixed, got_stream, got_inject,
    )
    np.testing.assert_array_equal(_bits(got_stream), _bits(ref_stream))
    _, _, q3_m_cos = _error_metrics(got_mixed, got_3l_mixed)
    _, _, q3_i_cos = _error_metrics(got_inject, got_3l_inject)
    assert q3_m_cos >= 0.99999 and q3_i_cos >= 0.99999
    m_max, m_rms, m_cos = _error_metrics(got_mixed, ref_mixed)
    i_max, i_rms, i_cos = _error_metrics(got_inject, ref_inject)
    assert m_rms < 5e-3 and m_cos > 0.9999, f"({hc},{hidden},{lowrank}) {dtype} mixed rms={m_rms}, max={m_max}, cos={m_cos}"
    i_rms_tol = 5e-3 if (dtype == mx.float16 or got_inject.size >= 16) else 8e-3
    assert i_rms < i_rms_tol and i_max <= 0.015625 and i_cos > 0.9999, (
        f"({hc},{hidden},{lowrank}) {dtype} inject rms={i_rms}, max={i_max}, cos={i_cos}"
    )


def test_wide_stream_norm_path():
    # hidden > 8192 exercises both 2-launch wide stream and 3-launch two-pass norm
    args = SimpleNamespace(hc_count=2, hidden_size=8256, hc_lowrank=64, rms_norm_eps=1e-5)
    module = _make_module(args, dtype=mx.bfloat16, combine=True, seed=707)
    pack = prepare_q8_verify_pack(module)
    x, block, gates = _make_inputs(args, rows=3, dtype=mx.bfloat16, seed=708, rank3=False)

    ref_mixed, ref_stream, ref_inject = _stock_gated_residual(module, x, pending=(block, gates))
    for use_2launch in (True, False):
        got_mixed, got_stream, got_inject = hc_verify_read_q8(
            x,
            module.hc_norm.weight,
            pack,
            hc=args.hc_count,
            hidden=args.hidden_size,
            lowrank=args.hc_lowrank,
            eps=args.rms_norm_eps,
            pending_block_out=block,
            pending_inject=gates,
            use_2launch=use_2launch,
        )
        mx.eval(ref_mixed, ref_stream, ref_inject, got_mixed, got_stream, got_inject)
        np.testing.assert_array_equal(_bits(got_stream), _bits(ref_stream))
        _, m_rms, m_cos = _error_metrics(got_mixed, ref_mixed)
        _, i_rms, i_cos = _error_metrics(got_inject, ref_inject)
        assert m_rms < 5e-3 and m_cos > 0.9999
        assert i_rms < 5e-3 and i_cos > 0.9999


# ---------------------------------------------------------------------------
# 3. mx.compile / native replay execution parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("args", [QWEN4_35B, FLASH_NEXT], ids=["qwen4_35b", "flash_next"])
@pytest.mark.parametrize("rows", [1, 2, 4, 8, 15])
def test_compiled_execution_matches_eager_bit_for_bit(args, rows):
    mod1 = _make_module(args, dtype=mx.bfloat16, combine=True, seed=800 + rows)
    mod2 = _make_module(args, dtype=mx.bfloat16, combine=True, seed=850 + rows)
    mixer = _make_module(args, dtype=mx.bfloat16, combine=False, seed=890 + rows)
    p1 = prepare_q8_verify_pack(mod1)
    p2 = prepare_q8_verify_pack(mod2)
    pm = prepare_q8_verify_pack(mixer)

    def chain(h, b0, j0):
        m1, s1, j1 = hc_verify_read_q8(
            h, mod1.hc_norm.weight, p1,
            hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
            eps=args.rms_norm_eps,
        )
        m2, s2, j2 = hc_verify_read_q8(
            s1, mod2.hc_norm.weight, p2,
            hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
            eps=args.rms_norm_eps,
            pending_block_out=m1 + b0, pending_inject=j1,
        )
        mf = hc_final_mix_q8(
            s2, mixer.hc_norm.weight, pm,
            hc=args.hc_count, hidden=args.hidden_size, lowrank=args.hc_lowrank,
            eps=args.rms_norm_eps,
            pending_block_out=m2, pending_inject=j2 + j0 * 0.0,
        )
        return mf, s2, j2

    compiled_chain = mx.compile(chain)

    # Replay compiled graph twice on distinct inputs (matches verify replay contract)
    for rep in range(2):
        x, block, gates = _make_inputs(args, rows, dtype=mx.bfloat16, seed=900 + rep * 17 + rows)
        e_out = chain(x, block, gates)
        c_out = compiled_chain(x, block, gates)
        mx.eval(*e_out, *c_out)
        for a, b in zip(e_out, c_out):
            np.testing.assert_array_equal(_bits(a), _bits(b))


def test_validation_errors():
    module = _make_module(QWEN4_35B, seed=99)
    pack = prepare_q8_verify_pack(module)
    x, block, gates = _make_inputs(QWEN4_35B, rows=4, seed=101)

    # hc_final_mix_q8 also accepts a full [R+HC, HCD] pack and matches hc_verify_read_q8 bit-for-bit
    full_mixed, _, _ = hc_verify_read_q8(
        x, module.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256,
    )
    final_mixed = hc_final_mix_q8(
        x, module.hc_norm.weight, pack, hc=4, hidden=2048, lowrank=256,
    )
    mx.eval(full_mixed, final_mixed)
    np.testing.assert_array_equal(_bits(full_mixed), _bits(final_mixed))

    with pytest.raises(ValueError, match="both be provided"):
        hc_verify_read_q8(
            x, module.hc_norm.weight, pack,
            hc=4, hidden=2048, lowrank=256, pending_block_out=block,
        )
    x_over = mx.concatenate([x, x, x, x, x[:, :1]], axis=1)  # 17 rows > MAX_ROWS=16
    mx.eval(x_over)
    with pytest.raises(ValueError, match="unsupported"):
        hc_verify_read_q8(
            x_over, module.hc_norm.weight, pack,
            hc=4, hidden=2048, lowrank=256,
        )


# ---------------------------------------------------------------------------
# 4. Synthetic 81-read microbenchmark (Q8 2-launch vs Q8 3-launch vs BF16)
# ---------------------------------------------------------------------------


def run_microbench_81_reads(
    hc: int = 4,
    hidden: int = 2048,
    lowrank: int = 256,
    rows: int = 4,
    n_reads: int = 81,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, float]:
    """Compare 81x chained verify reads: Q8 2-launch vs Q8 3-launch vs BF16."""
    hcd = hc * hidden
    dtype = mx.bfloat16
    sig = hc_verify_read.sigmoid_table(dtype)

    bf16_layers = []
    q8_layers = []
    for i in range(n_reads):
        ks = mx.random.split(mx.random.key(5000 + i), 4)
        gamma = (1.0 + 0.05 * mx.random.normal((hcd,), key=ks[0])).astype(dtype)
        wd = (0.02 * mx.random.normal((lowrank, hcd), key=ks[1])).astype(dtype)
        wu = (0.02 * mx.random.normal((hcd, lowrank), key=ks[2])).astype(dtype)
        wi = (0.02 * mx.random.normal((hc, hcd), key=ks[3])).astype(dtype)
        bf16_layers.append((gamma, wd, wu, wi))
        w1 = mx.concatenate([wd, wi], axis=0)
        w1_q, w1_s, w1_b = mx.quantize(w1, group_size=64, bits=8)
        w2_q, w2_s, w2_b = mx.quantize(wu, group_size=64, bits=8)
        pack = tuple(mx.contiguous(t) for t in (w1_q, w1_s, w1_b, w2_q, w2_s, w2_b))
        q8_layers.append((gamma, pack))

    x0 = mx.random.normal((rows, hcd)).astype(dtype)
    b0 = mx.random.normal((rows, hidden)).astype(dtype)
    j0 = mx.random.uniform(0.0, 2.0, (rows, hc)).astype(dtype)
    mx.eval(
        x0, b0, j0,
        *[t for layer in bf16_layers for t in layer],
        *[t for g, p in q8_layers for t in (g, *p)],
    )

    def _run_bf16(reps: int):
        x, b, j = x0, b0, j0
        out = None
        for _ in range(reps):
            for idx, (gamma, wd, wu, wi) in enumerate(bf16_layers):
                out, x, j = hc_verify_read.read_rows(
                    x, gamma, wd, wu, wi,
                    b if idx > 0 else None,
                    j if idx > 0 else None,
                    hc=hc, eps=1e-6, sigmoid=sig,
                )
                b = out
        return out, x, j

    def _run_q8(reps: int, use_2launch: bool):
        x, b, j = x0, b0, j0
        out = None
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
        pure_gpu_ms = (t4[len(t4) // 2] - wall_ms) / 3.0
        return wall_ms, pure_gpu_ms

    bf16_wall_ms, bf16_gpu_ms = _measure(_run_bf16)
    q8_3l_wall_ms, q8_3l_gpu_ms = _measure(lambda r: _run_q8(r, False))
    q8_2l_wall_ms, q8_2l_gpu_ms = _measure(lambda r: _run_q8(r, True))

    bytes_bf16 = n_reads * ((lowrank + hc) * hcd + hcd * lowrank) * 2
    bytes_q8 = n_reads * (
        ((lowrank + hc) * hcd + 2 * (lowrank + hc) * (hcd // 64) * 2)
        + (hcd * lowrank + 2 * hcd * (lowrank // 64) * 2)
    )
    return {
        "bf16_mb": bytes_bf16 / 1e6,
        "q8_mb": bytes_q8 / 1e6,
        "bf16_wall_ms": bf16_wall_ms,
        "q8_3l_wall_ms": q8_3l_wall_ms,
        "q8_2l_wall_ms": q8_2l_wall_ms,
        "bf16_gpu_ms": bf16_gpu_ms,
        "q8_3l_gpu_ms": q8_3l_gpu_ms,
        "q8_2l_gpu_ms": q8_2l_gpu_ms,
        "launches_3l": n_reads * 3,
        "launches_2l": n_reads * 2,
        "q8_3l_eff_gbs": (bytes_q8 / 1e9) / (q8_3l_gpu_ms / 1e3),
        "q8_2l_eff_gbs": (bytes_q8 / 1e9) / (q8_2l_gpu_ms / 1e3),
        "speedup_2l_vs_bf16": bf16_gpu_ms / q8_2l_gpu_ms,
    }


def test_microbench_81_reads_q8_2launch_vs_3launch_vs_bf16():
    res = run_microbench_81_reads(hc=4, hidden=2048, lowrank=256, rows=4, n_reads=81, warmup=3, iters=10)
    print(
        f"\n[hc_verify_read_q8 81x M=4 (4,2048,256)] "
        f"launches: {res['launches_3l']} -> {res['launches_2l']} (-{res['launches_3l'] - res['launches_2l']}) | "
        f"DRAM: {res['bf16_mb']:.1f} MB -> {res['q8_mb']:.1f} MB | "
        f"GPU: BF16={res['bf16_gpu_ms']:.3f} ms -> Q8-3L={res['q8_3l_gpu_ms']:.3f} ms -> "
        f"Q8-2L={res['q8_2l_gpu_ms']:.3f} ms ({res['speedup_2l_vs_bf16']:.2f}x vs BF16, "
        f"Q8-2L eff={res['q8_2l_eff_gbs']:.1f} GB/s)"
    )
    assert res["q8_mb"] < res["bf16_mb"] * 0.55
    assert res["q8_2l_gpu_ms"] < res["bf16_gpu_ms"]


if __name__ == "__main__":
    for label, geom in [("Qwen4-35B-A3B", (4, 2048, 256)), ("Flash-Next", (4, 2560, 320))]:
        r = run_microbench_81_reads(*geom, rows=4, n_reads=81, warmup=5, iters=20)
        print(
            f"{label} {geom} M=4 81x: "
            f"BF16={r['bf16_mb']:.1f}MB ({r['bf16_gpu_ms']:.3f}ms) | "
            f"Q8-3L={r['q8_mb']:.1f}MB 243L ({r['q8_3l_gpu_ms']:.3f}ms, {r['q8_3l_eff_gbs']:.1f} GB/s) | "
            f"Q8-2L={r['q8_mb']:.1f}MB 162L ({r['q8_2l_gpu_ms']:.3f}ms, {r['q8_2l_eff_gbs']:.1f} GB/s, "
            f"{r['speedup_2l_vs_bf16']:.2f}x vs BF16)"
        )
