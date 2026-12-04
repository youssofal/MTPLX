# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for 3-launch M5 NAX Hyper-Connection prefill (mtplx/kernels/hc_prefill_nax.py)."""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import hc_prefill, hc_prefill_nax, prefill_hc_read
from mtplx.models.qwen4_exp import GatedResidual, TextArgs


def _diff_metrics(got: mx.array, want: mx.array) -> tuple[float, float, float]:
    gf = np.asarray(got.astype(mx.float32)).reshape(-1)
    wf = np.asarray(want.astype(mx.float32)).reshape(-1)
    assert np.isfinite(gf).all(), "output contains non-finite values"
    diff = np.abs(gf - wf)
    denom = float(np.linalg.norm(gf) * np.linalg.norm(wf))
    cos = float(np.dot(gf, wf) / denom) if denom > 0.0 else 1.0
    return float(diff.max()), float(diff.mean()), cos


def _make_dense_tensors(
    rows: int,
    hidden: int,
    rank: int,
    *,
    hc: int = 4,
    batch: int = 1,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 0,
    with_inject: bool = True,
    with_pending: bool = False,
):
    mx.random.seed(seed)
    width = hc * hidden
    lead = (batch, rows) if batch >= 1 else (rows,)
    x = (mx.random.normal((*lead, width)) * 0.5).astype(dtype)
    nw = (mx.random.normal((width,)) * 0.2 + 1.0).astype(dtype)
    dw = (mx.random.normal((rank, width)) * (width**-0.5)).astype(dtype)
    uw = (mx.random.normal((width, rank)) * (rank**-0.5)).astype(dtype)
    iw = (mx.random.normal((hc, width)) * (width**-0.5)).astype(dtype) if with_inject else None
    pending = None
    if with_pending:
        blk = (mx.random.normal((*lead, hidden)) * 0.3).astype(dtype)
        pinj = (mx.random.uniform(0.1, 1.9, shape=(*lead, hc))).astype(dtype)
        pending = (blk, pinj)
    to_eval = [x, nw, dw, uw]
    if iw is not None:
        to_eval.append(iw)
    if pending is not None:
        to_eval.extend(pending)
    mx.eval(*to_eval)
    return x, nw, dw, uw, iw, pending


# ---------------------------------------------------------------------------
# Admission, Env Switch, and Non-NAX Fallback Contracts
# ---------------------------------------------------------------------------


def test_env_switch_and_fallback_toggle(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(hc_prefill_nax.ENV_SWITCH, raising=False)
    assert hc_prefill_nax.enabled() is True

    monkeypatch.setenv(hc_prefill_nax.ENV_SWITCH, "0")
    assert hc_prefill_nax.enabled() is False
    assert hc_prefill_nax.available() is False

    monkeypatch.setenv(hc_prefill_nax.ENV_SWITCH, "1")
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert hc_prefill_nax.available() is False


def test_unsupported_shapes_decline_cleanly() -> None:
    x = mx.zeros((1, 32, 4 * 100), dtype=mx.bfloat16)  # hidden=100 not multiple of 32
    nw = mx.ones((400,), dtype=mx.bfloat16)
    dw = mx.zeros((64, 400), dtype=mx.bfloat16)
    uw = mx.zeros((400, 64), dtype=mx.bfloat16)
    assert not hc_prefill_nax.supported(x, nw, dw, uw, check_device=False)

    x_f32 = mx.zeros((1, 32, 4 * 2048), dtype=mx.float32)
    nw_f32 = mx.ones((4 * 2048,), dtype=mx.float32)
    dw_f32 = mx.zeros((256, 4 * 2048), dtype=mx.float32)
    uw_f32 = mx.zeros((4 * 2048, 256), dtype=mx.float32)
    assert not hc_prefill_nax.supported(x_f32, nw_f32, dw_f32, uw_f32, check_device=False)


# ---------------------------------------------------------------------------
# M5 NAX GPU Numerical Parity & Coverage Tests
# ---------------------------------------------------------------------------

_NEEDS_NAX = pytest.mark.skipif(
    not hc_prefill_nax.available(),
    reason="3-launch NAX HC prefill requires Apple M5+ tensor units on Metal GPU",
)


@_NEEDS_NAX
@pytest.mark.parametrize(
    "label,hidden,rank",
    [
        ("qwen4_35b_a3b", 2048, 256),
        ("flash_next", 2560, 320),
        ("qwen4_dense", 5120, 640),
    ],
)
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_dense_geometries_parity(label: str, hidden: int, rank: int, dtype: mx.Dtype) -> None:
    x, nw, dw, uw, iw, _ = _make_dense_tensors(
        128, hidden, rank, dtype=dtype, seed=101 + hidden
    )
    m_ref, s_ref, i_ref = hc_prefill_nax.hc_prefill_reference(x, nw, dw, uw, iw)
    m_nax, s_nax, i_nax = hc_prefill_nax.hc_prefill_nax(
        x, nw, dw, uw, iw, allow_fallback=False
    )
    mx.eval(m_ref, s_ref, i_ref, m_nax, s_nax, i_nax)

    assert tuple(m_nax.shape) == tuple(m_ref.shape)
    assert tuple(i_nax.shape) == tuple(i_ref.shape)
    assert m_nax.dtype == dtype and i_nax.dtype == dtype

    m_max, m_mean, m_cos = _diff_metrics(m_nax, m_ref)
    i_max, i_mean, i_cos = _diff_metrics(i_nax, i_ref)

    max_bound = 8e-3 if dtype == mx.bfloat16 else 2e-3
    assert m_max <= max_bound, f"{label} {dtype} mixed max={m_max}"
    assert m_mean <= 2e-4, f"{label} {dtype} mixed mean={m_mean}"
    assert m_cos >= 0.99999, f"{label} {dtype} mixed cos={m_cos}"
    assert i_max <= max_bound, f"{label} {dtype} inject max={i_max}"
    assert i_mean <= 2e-4, f"{label} {dtype} inject mean={i_mean}"
    assert i_cos >= 0.99999, f"{label} {dtype} inject cos={i_cos}"


@_NEEDS_NAX
@pytest.mark.parametrize("rows", [13, 16, 17, 33, 64, 65, 73, 512, 2048, 4096, 8192])
def test_sequence_lengths_16_to_8192(rows: int) -> None:
    hidden, rank = 2048, 256
    x, nw, dw, uw, iw, _ = _make_dense_tensors(rows, hidden, rank, dtype=mx.bfloat16, seed=rows)
    m_ref, _, i_ref = hc_prefill_nax.hc_prefill_reference(x, nw, dw, uw, iw)
    m_nax, _, i_nax = hc_prefill_nax.hc_prefill_nax(x, nw, dw, uw, iw, allow_fallback=False)
    mx.eval(m_ref, i_ref, m_nax, i_nax)

    m_max, m_mean, m_cos = _diff_metrics(m_nax, m_ref)
    i_max, _, i_cos = _diff_metrics(i_nax, i_ref)
    assert m_max <= 1.6e-2 and m_mean <= 2e-4 and m_cos >= 0.99999, (rows, m_max, m_mean, m_cos)
    assert i_max <= 1.6e-2 and i_cos >= 0.99999, (rows, i_max, i_cos)


@_NEEDS_NAX
@pytest.mark.parametrize("with_inject", [True, False])
@pytest.mark.parametrize("with_pending", [True, False])
@pytest.mark.parametrize("batch", [1, 2])
def test_pending_write_combine_and_batch(
    with_inject: bool, with_pending: bool, batch: int
) -> None:
    x, nw, dw, uw, iw, pending = _make_dense_tensors(
        97,
        2048,
        256,
        batch=batch,
        dtype=mx.bfloat16,
        seed=500 + int(with_inject) * 10 + int(with_pending) * 3 + batch,
        with_inject=with_inject,
        with_pending=with_pending,
    )
    ref = hc_prefill_nax.hc_prefill_reference(x, nw, dw, uw, iw, pending=pending)
    got = hc_prefill_nax.hc_prefill_nax(
        x, nw, dw, uw, iw, pending=pending, allow_fallback=False
    )
    if with_inject:
        m_ref, s_ref, i_ref = ref
        m_got, s_got, i_got = got
        mx.eval(m_ref, s_ref, i_ref, m_got, s_got, i_got)
        assert mx.array_equal(s_got.view(mx.uint16), s_ref.view(mx.uint16)).item()
        m_max, m_mean, m_cos = _diff_metrics(m_got, m_ref)
        i_max, _, i_cos = _diff_metrics(i_got, i_ref)
        assert m_max <= 1.6e-2 and m_mean <= 2e-4 and m_cos >= 0.99999
        assert i_max <= 1.6e-2 and i_cos >= 0.99999
    else:
        mx.eval(ref, got)
        m_max, m_mean, m_cos = _diff_metrics(got, ref)
        assert m_max <= 1.6e-2 and m_mean <= 2e-4 and m_cos >= 0.99999


@_NEEDS_NAX
@pytest.mark.parametrize(
    "hidden,rank,bits,group_size",
    [
        (2048, 256, 8, 64),
        (2048, 256, 4, 64),
        (2048, 256, 4, 32),
        (2560, 320, 8, 64),
        (2560, 320, 4, 32),
        (5120, 640, 8, 64),
    ],
)
def test_quantized_hc_weights_q8_q4(
    hidden: int, rank: int, bits: int, group_size: int
) -> None:
    dtype = mx.bfloat16
    x, nw, dw_f, uw_f, iw_f, pending = _make_dense_tensors(
        130, hidden, rank, dtype=dtype, seed=700 + bits * 10 + group_size, with_pending=True
    )
    dq = hc_prefill_nax.QuantWeight(
        *mx.quantize(dw_f, group_size=group_size, bits=bits),
        bits=bits,
        group_size=group_size,
    )
    uq = hc_prefill_nax.QuantWeight(
        *mx.quantize(uw_f, group_size=group_size, bits=bits),
        bits=bits,
        group_size=group_size,
    )
    iq = hc_prefill_nax.QuantWeight(
        *mx.quantize(iw_f, group_size=group_size, bits=bits),
        bits=bits,
        group_size=group_size,
    )
    mx.eval(
        dq.weight, dq.scales, dq.biases,
        uq.weight, uq.scales, uq.biases,
        iq.weight, iq.scales, iq.biases,
    )

    m_ref, s_ref, i_ref = hc_prefill_nax.hc_prefill_reference(
        x, nw, dq, uq, iq, pending=pending
    )
    m_got, s_got, i_got = hc_prefill_nax.hc_prefill_nax(
        x, nw, dq, uq, iq, pending=pending, allow_fallback=False
    )
    mx.eval(m_ref, s_ref, i_ref, m_got, s_got, i_got)

    assert mx.array_equal(s_got.view(mx.uint16), s_ref.view(mx.uint16)).item()
    m_max, m_mean, m_cos = _diff_metrics(m_got, m_ref)
    i_max, i_mean, i_cos = _diff_metrics(i_got, i_ref)
    assert m_max <= 2e-2 and m_mean <= 5e-4 and m_cos >= 0.9999, (m_max, m_mean, m_cos)
    assert i_max <= 3e-2 and i_mean <= 1e-3 and i_cos >= 0.9999, (i_max, i_mean, i_cos)


@_NEEDS_NAX
def test_gated_residual_owner_parity_vs_hc_prefill_and_prefill_hc_read() -> None:
    for hidden, rank in ((2048, 256), (2560, 320)):
        args = TextArgs(hidden_size=hidden, hc_count=4, hc_lowrank=rank)
        owner = GatedResidual(args, use_combine=True)
        owner.hc_norm.weight = owner.hc_norm.weight.astype(mx.bfloat16)
        owner.input_mix_weight_down.weight = owner.input_mix_weight_down.weight.astype(mx.bfloat16)
        owner.input_mix_weight_up.weight = owner.input_mix_weight_up.weight.astype(mx.bfloat16)
        owner.block_inject_weight.weight = owner.block_inject_weight.weight.astype(mx.bfloat16)
        mx.eval(owner.parameters())

        mx.random.seed(1234 + hidden)
        x = (mx.random.normal((1, 256, 4 * hidden)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)

        m_hcp, s_hcp, i_hcp = hc_prefill.hc_prefill_read(owner, x)
        m_phcr, s_phcr, i_phcr = prefill_hc_read._on_load_read(owner, x, None, False, False)
        res = hc_prefill_nax.hc_prefill_nax_read(owner, x)
        assert res is not None
        m_nax, s_nax, i_nax = res
        mx.eval(m_hcp, s_hcp, i_hcp, m_phcr, s_phcr, i_phcr, m_nax, s_nax, i_nax)

        for ref_name, m_ref, i_ref in (
            ("hc_prefill", m_hcp, i_hcp),
            ("prefill_hc_read", m_phcr, i_phcr),
        ):
            m_max, m_mean, m_cos = _diff_metrics(m_nax, m_ref)
            i_max, i_mean, i_cos = _diff_metrics(i_nax, i_ref)
            assert m_max <= 1.6e-2 and m_mean <= 2e-4 and m_cos >= 0.99999, (
                hidden, ref_name, m_max, m_mean, m_cos
            )
            assert i_max <= 1.6e-2 and i_mean <= 2e-4 and i_cos >= 0.99999, (
                hidden, ref_name, i_max, i_mean, i_cos
            )


def test_m1_m4_non_nax_fallback_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """When M1-M4 fallback is forced, hc_prefill_nax cleanly runs the reference fallback."""
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    before = hc_prefill_nax.stats()["fallback_calls"]
    x, nw, dw, uw, iw, _ = _make_dense_tensors(32, 2048, 256, dtype=mx.bfloat16, seed=99)
    m_ref, s_ref, i_ref = hc_prefill_nax.hc_prefill_reference(x, nw, dw, uw, iw)
    m_fb, s_fb, i_fb = hc_prefill_nax.hc_prefill_nax(x, nw, dw, uw, iw, allow_fallback=True)
    mx.eval(m_ref, s_ref, i_ref, m_fb, s_fb, i_fb)

    assert hc_prefill_nax.stats()["fallback_calls"] == before + 1
    assert mx.array_equal(m_fb.view(mx.uint16), m_ref.view(mx.uint16)).item()
    assert mx.array_equal(i_fb.view(mx.uint16), i_ref.view(mx.uint16)).item()
    with pytest.raises(ValueError):
        hc_prefill_nax.hc_prefill_nax(x, nw, dw, uw, iw, allow_fallback=False)
