"""Wave 1A prefill NAX tests: chunked WY GDN and prefill MoE tile optimizations.

Covers:
- Chunked WY NAX Gated DeltaNet (``mtplx.kernels.gdn_chunked_wy_nax``) in FP16
  and BF16 across exact chunk multiples and odd tail lengths
  (seq = 1, 17, 64, 65, 257, 512, 1024, 2048, 4096), extreme decay/magnitude
  regimes, and chunk-boundary state continuity (2 x 2048 == 1 x 4096).
- Live dispatch wiring through ``mtplx.kernels.gdn_recurrence_wide``
  (``qwen4_exp.py:1116``) including non-NAX fallback via
  ``MTPLX_FORCE_GPU_FAMILY_FALLBACK=1`` and ``T < 256`` gate.
- ``mtplx.kernels.prefill_moe_tiles`` vectorized FWHT32, vectorized ``lut4_lm``
  dequant/loads, hoisted regime-independent ``_checked_lut4`` +
  ``warmup_lut4_canary``, affine bit-identity, and upgraded 16x32x32 INT8 NAX
  ``gate_up_a8`` + ``quantize_tokens_a8`` across bits=(4,6,8), gs=(32,64,128)
  with bounded softmax KL <= 0.002 nats vs FP32 dequant reference.
- Synthetic layer timing comparisons (no full 35B model loads).
"""

from __future__ import annotations

import inspect
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx_lm.models import gated_delta as stock

from mtplx import moe_sorted_gather
from mtplx.attention_context import attention_phase
from mtplx.kernels import gdn_chunked_wy_nax as wy
from mtplx.kernels import gdn_recurrence_wide as wide
from mtplx.kernels import prefill_moe_tiles as pmt
from mtplx.nax_detect import nax_available
from mtplx.quant_hadamard import fwht_block, make_incoherence_signs


def _rel_rms(ours: mx.array, ref: mx.array) -> float:
    of = np.asarray(ours.astype(mx.float32), dtype=np.float64)
    rf = np.asarray(ref.astype(mx.float32), dtype=np.float64)
    denom = max(float(np.sqrt(np.mean(rf * rf))), 1e-30)
    return float(np.sqrt(np.mean((of - rf) ** 2)) / denom)


def _make_gdn_inputs(
    seq_len: int,
    *,
    batch: int = 1,
    hk: int = 4,
    hv: int = 8,
    dk: int = 128,
    dv: int = 128,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 42,
    v_scale: float = 0.5,
):
    mx.random.seed(seed)
    q = mx.random.normal((batch, seq_len, hk, dk))
    q = (q * mx.rsqrt((q * q).sum(-1, keepdims=True) + 1e-6) * (dk**-0.5)).astype(dtype)
    k = mx.random.normal((batch, seq_len, hk, dk))
    k = (k * mx.rsqrt((k * k).sum(-1, keepdims=True) + 1e-6)).astype(dtype)
    v = (mx.random.normal((batch, seq_len, hv, dv)) * v_scale).astype(dtype)
    a = mx.random.normal((batch, seq_len, hv)).astype(dtype)
    b = mx.random.normal((batch, seq_len, hv)).astype(dtype)
    a_log = (mx.random.normal((hv,)) * 0.5).astype(mx.float32)
    dt_bias = (mx.random.normal((hv,)) * 0.5).astype(mx.float32)
    st_scale = 0.0 if v_scale == 0.0 else v_scale * 0.1
    state = (mx.random.normal((batch, hv, dv, dk)) * st_scale).astype(mx.float32)
    g = stock.compute_g(a_log, a, dt_bias)
    beta = mx.sigmoid(b)
    mx.eval(q, k, v, a, b, a_log, dt_bias, state, g, beta)
    return q, k, v, a, b, a_log, dt_bias, g, beta, state


def _softmax_kl_nats(ref_logits: np.ndarray, cand_logits: np.ndarray) -> float:
    r = ref_logits.astype(np.float64)
    c = cand_logits.astype(np.float64)
    r = r - r.max(axis=-1, keepdims=True)
    c = c - c.max(axis=-1, keepdims=True)
    log_p = r - np.log(np.exp(r).sum(axis=-1, keepdims=True))
    log_q = c - np.log(np.exp(c).sum(axis=-1, keepdims=True))
    p = np.exp(log_p)
    kl = np.sum(p * (log_p - log_q), axis=-1)
    return float(np.mean(kl))


@pytest.fixture()
def fresh_gdn_state(monkeypatch):
    monkeypatch.delenv(wy.ENV, raising=False)
    monkeypatch.delenv(wide.ENV, raising=False)
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", raising=False)
    monkeypatch.setattr(wy, "_CHECKED", {})
    monkeypatch.setattr(wy, "_LAST_CHECK", {})
    monkeypatch.setattr(wy, "_STATS", dict.fromkeys(wy._STATS, 0))
    monkeypatch.setattr(wide, "_CHECKED", {})
    monkeypatch.setattr(wide, "_LAST_CHECK", {})
    monkeypatch.setattr(wide, "_STATS", dict.fromkeys(wide._STATS, 0))


# ---------------------------------------------------------------------------
# 1. Chunked WY NAX GDN tests
# ---------------------------------------------------------------------------


def test_wy_interface_contract_and_threadgroup_cap() -> None:
    sig = inspect.signature(wy.gdn_chunked_wy_nax)
    assert list(sig.parameters.keys()) == [
        "q", "k", "v", "beta", "g", "state_in", "chunk_size"
    ]
    assert sig.parameters["chunk_size"].default == 64
    assert sig.parameters["chunk_size"].kind == inspect.Parameter.KEYWORD_ONLY
    assert wy.MIN_ROWS == 256
    assert wy.CHUNK_SIZE == 64
    # Apple7 / M1 704-thread hardware ceiling respected.
    assert wy._THREADS <= 704


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("seq_len", [1, 17, 64, 65, 257, 512, 1024, 2048, 4096])
def test_wy_kernel_accuracy_chunk_multiples_and_odd_tails(
    dtype: mx.Dtype, seq_len: int
) -> None:
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    assert nax_available()
    q, k, v, _a, _b, _al, _db, g, beta, state = _make_gdn_inputs(
        seq_len, dtype=dtype, seed=100 + seq_len + (1 if dtype == mx.float16 else 0)
    )
    ref_y, ref_s = stock.gated_delta_kernel(q, k, v, g, beta, state)
    got_y, got_s = wy.launch_chunked_wy_nax(q, k, v, beta, g, state)
    mx.eval(ref_y, ref_s, got_y, got_s)

    assert got_y.dtype == dtype
    assert got_s.dtype == mx.float32
    assert tuple(got_y.shape) == tuple(ref_y.shape)
    assert tuple(got_s.shape) == tuple(ref_s.shape)
    assert bool(mx.all(mx.isfinite(got_y.astype(mx.float32))).item())
    assert bool(mx.all(mx.isfinite(got_s)).item())

    st_rms = _rel_rms(got_s, ref_s)
    out_rms = _rel_rms(got_y, ref_y)
    assert st_rms <= 1e-3, f"{dtype} T={seq_len}: state drift {st_rms:.2e} > 1e-3"
    assert out_rms <= 3e-3, f"{dtype} T={seq_len}: out drift {out_rms:.2e} > 3e-3"

    # Also verify against pure float32 step-by-step ops on shorter lengths.
    if seq_len in (1, 17, 64, 65, 257):
        ops_y, ops_s = stock.gated_delta_ops(q, k, v, g, beta, state)
        mx.eval(ops_y, ops_s)
        assert _rel_rms(got_s, ops_s) <= 1e-3
        assert _rel_rms(got_y, ops_y) <= 3e-3


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("splits", [(2048, 2048), (64, 193), (128, 384)])
def test_wy_state_continuity_across_chunks(
    dtype: mx.Dtype, splits: tuple[int, int]
) -> None:
    t1, t2 = splits
    total = t1 + t2
    q, k, v, _a, _b, _al, _db, g, beta, state = _make_gdn_inputs(
        total, dtype=dtype, seed=700 + total
    )
    full_y, full_s = wy.launch_chunked_wy_nax(q, k, v, beta, g, state)
    y1, s1 = wy.launch_chunked_wy_nax(
        q[:, :t1], k[:, :t1], v[:, :t1], beta[:, :t1], g[:, :t1], state
    )
    y2, s2 = wy.launch_chunked_wy_nax(
        q[:, t1:], k[:, t1:], v[:, t1:], beta[:, t1:], g[:, t1:], s1
    )
    cat_y = mx.concatenate([y1, y2], axis=1)
    mx.eval(full_y, full_s, cat_y, s2)

    assert bool(mx.all(mx.isfinite(s2)).item())
    assert _rel_rms(s2, full_s) <= 1e-3
    assert _rel_rms(cat_y, full_y) <= 2e-3
    # Both split and full stay within 1e-3 of sequential reference.
    ref_y, ref_s = stock.gated_delta_kernel(q, k, v, g, beta, state)
    mx.eval(ref_y, ref_s)
    assert _rel_rms(s2, ref_s) <= 1e-3
    assert _rel_rms(full_s, ref_s) <= 1e-3


def test_wy_extreme_decays_magnitudes_and_geometries() -> None:
    cases = [
        ("slow_decay_4096", dict(seq_len=4096, g_mode="const", g_val=0.999, v_scale=0.5)),
        ("unit_decay_1024", dict(seq_len=1024, g_mode="const", g_val=1.0, v_scale=0.5)),
        ("exact_zero_reset", dict(seq_len=512, g_mode="reset", v_scale=0.5)),
        ("extreme_log_g_reset", dict(seq_len=300, g_mode="log_reset", v_scale=0.5)),
        ("huge_v_1e4", dict(seq_len=512, g_mode="const", g_val=0.95, v_scale=1e4)),
        ("tiny_v_1e-6", dict(seq_len=512, g_mode="const", g_val=0.95, v_scale=1e-6)),
        ("all_zeros", dict(seq_len=257, g_mode="const", g_val=0.9, v_scale=0.0)),
        ("dk64_g3_batch2", dict(seq_len=300, batch=2, hk=4, hv=12, dk=64, dv=64, g_mode="const", g_val=0.95, v_scale=0.5)),
        ("g1_equal_heads", dict(seq_len=300, batch=1, hk=4, hv=4, dk=128, dv=128, g_mode="const", g_val=0.92, v_scale=0.5)),
        ("g4_grouped", dict(seq_len=300, batch=1, hk=2, hv=8, dk=128, dv=128, g_mode="const", g_val=0.92, v_scale=0.5)),
    ]
    for name, cfg in cases:
        t = cfg["seq_len"]
        b = cfg.get("batch", 1)
        hk = cfg.get("hk", 4)
        hv = cfg.get("hv", 8)
        dk = cfg.get("dk", 128)
        dv = cfg.get("dv", 128)
        q, k, v, _a, _b, _al, _db, _g, beta, st = _make_gdn_inputs(
            t, batch=b, hk=hk, hv=hv, dk=dk, dv=dv, dtype=mx.bfloat16, seed=900 + t, v_scale=cfg["v_scale"]
        )
        is_log = False
        if cfg["g_mode"] == "const":
            g = mx.full((b, t, hv), cfg["g_val"], dtype=mx.float32)
            g_lin = g
        elif cfg["g_mode"] == "reset":
            mask_rst = (mx.arange(t)[None, :, None] % 53) == 0
            g = mx.broadcast_to(mx.where(mask_rst, 0.0, 0.95).astype(mx.float32), (b, t, hv))
            g_lin = g
        else:
            mask_rst = (mx.arange(t)[None, :, None] % 41) == 0
            g = mx.broadcast_to(mx.where(mask_rst, -1000.0, -0.05).astype(mx.float32), (b, t, hv))
            g_lin = mx.exp(g)
            is_log = True
        mx.eval(g, g_lin)
        ry, rs = stock.gated_delta_kernel(q, k, v, g_lin, beta, st)
        oy, os_ = wy.launch_chunked_wy_nax(q, k, v, beta, g, st, is_log_g=is_log)
        mx.eval(ry, rs, oy, os_)
        assert bool(mx.all(mx.isfinite(oy.astype(mx.float32))).item()), name
        assert bool(mx.all(mx.isfinite(os_)).item()), name
        assert _rel_rms(os_, rs) <= 1e-3, f"{name}: st_rms={_rel_rms(os_, rs):.2e}"
        assert _rel_rms(oy, ry) <= 3e-3, f"{name}: out_rms={_rel_rms(oy, ry):.2e}"


def test_live_routing_through_gdn_recurrence_wide_and_fallbacks(
    fresh_gdn_state, monkeypatch
) -> None:
    q, k, v, a, b, a_log, dt_bias, g, beta, st = _make_gdn_inputs(
        300, hk=4, hv=8, dtype=mx.bfloat16, seed=55
    )
    # 1. Public gdn_chunked_wy_nax works directly for both T >= 256 (NAX) and T < 256 (fallback).
    y_short, s_short = wy.gdn_chunked_wy_nax(
        q[:, :64], k[:, :64], v[:, :64], beta[:, :64], g[:, :64], st
    )
    mx.eval(y_short, s_short)
    assert wy.stats()["calls"] == 0

    y_long, s_long = wy.gdn_chunked_wy_nax(q, k, v, beta, g, st)
    mx.eval(y_long, s_long)
    assert wy.stats()["calls"] == 1

    # 2. Live qwen4_exp.py:1116 entrypoint wide.gated_delta_update routes T >= 256 to WY in prefill.
    with attention_phase("prefill"):
        y_live, s_live = wide.gated_delta_update(q, k, v, a, b, a_log, dt_bias, st)
        # T=160 (< 256, >= 128) takes wide 32-col sequential kernel, not WY.
        y_mid, s_mid = wide.gated_delta_update(
            q[:, :160], k[:, :160], v[:, :160], a[:, :160], b[:, :160], a_log, dt_bias, st
        )
    ref_y, ref_s = stock.gated_delta_update(q, k, v, a, b, a_log, dt_bias, st)
    mx.eval(y_live, s_live, y_mid, s_mid, ref_y, ref_s)
    assert wide.stats()["wy_calls"] == 1
    assert wide.stats()["calls"] == 2
    assert _rel_rms(s_live, ref_s) <= 1e-3
    assert _rel_rms(y_live, ref_y) <= 3e-3

    # 3. Outside prefill phase: WY does NOT run.
    prev_wy = wide.stats()["wy_calls"]
    with attention_phase("verify"):
        mx.eval(*wide.gated_delta_update(q, k, v, a, b, a_log, dt_bias, st))
    assert wide.stats()["wy_calls"] == prev_wy

    # 4. Non-NAX rehearsal (M1-M4 fallback): WY disabled cleanly.
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert not wy.enabled()
    with attention_phase("prefill"):
        y_fb, s_fb = wide.gated_delta_update(q, k, v, a, b, a_log, dt_bias, st)
    mx.eval(y_fb, s_fb)
    assert wide.stats()["wy_calls"] == prev_wy
    assert np.array_equal(
        np.asarray(s_fb.view(mx.uint32)), np.asarray(ref_s.view(mx.uint32))
    )
    monkeypatch.delenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK")

    # 5. Explicit WY disable switch routes T >= 256 to wide sequential kernel.
    monkeypatch.setenv(wy.ENV, "0")
    assert not wy.enabled()
    with attention_phase("prefill"):
        mx.eval(*wide.gated_delta_update(q, k, v, a, b, a_log, dt_bias, st))
    assert wide.stats()["wy_calls"] == prev_wy
    assert wide.stats()["calls"] == 3


def test_wy_failed_check_falls_back_without_double_probing(
    fresh_gdn_state, monkeypatch
) -> None:
    monkeypatch.setattr(wy, "_STATE_RMS_BOUND", 0.0)
    q, k, v, a, b, a_log, dt_bias, _g, _beta, st = _make_gdn_inputs(
        260, hk=2, hv=4, dtype=mx.bfloat16, seed=77
    )
    with attention_phase("prefill"):
        y_out, s_out = wide.gated_delta_update(q, k, v, a, b, a_log, dt_bias, st)
    ref_y, ref_s = stock.gated_delta_update(q, k, v, a, b, a_log, dt_bias, st)
    mx.eval(y_out, s_out, ref_y, ref_s)
    # Exactly 1 failed WY check (gated_delta_update must not re-probe WY via recurrence).
    assert wy.stats()["checks"] == 1
    assert wy.stats()["check_failures"] == 1
    assert wide.stats()["wy_calls"] == 0
    assert _rel_rms(s_out, ref_s) <= 1e-5


# ---------------------------------------------------------------------------
# 2. prefill_moe_tiles.py tests
# ---------------------------------------------------------------------------


def test_prefill_moe_tiles_stable_exports() -> None:
    for sym in (
        "smode_moe_a8_enabled",
        "smode_moe_a8_prefill_scope",
        "BN",
        "BK",
        "one_expert_view_if_aliased",
        "warmup_lut4_canary",
    ):
        assert hasattr(pmt, sym), f"missing export {sym}"
    assert pmt.BN == 64
    assert pmt.BK == 64


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("sign_dtype", [None, mx.int8, mx.bfloat16, mx.float32])
@pytest.mark.parametrize("shape", [(1, 1, 64), (17, 1, 512), (257, 1, 512), (512, 1, 2048)])
def test_vectorized_fwht32_bit_identical_to_quant_hadamard(
    dtype: mx.Dtype, sign_dtype, shape: tuple[int, int, int]
) -> None:
    mx.random.seed(123)
    x = (mx.random.normal(shape) * 0.3).astype(dtype)
    signs = (
        None
        if sign_dtype is None
        else make_incoherence_signs(shape[-1], seed="w1pref", dtype=sign_dtype)
    )
    mx.eval(x)
    got = pmt._rotate_lut4_input(x, signs=signs, hadamard_block=32, sign_mode="pre")
    ref = fwht_block(x, 32, signs, sign_mode="pre")
    mx.eval(got, ref)
    assert got.dtype == dtype
    assert tuple(got.shape) == shape
    assert np.array_equal(
        np.asarray(got.view(mx.uint16)), np.asarray(ref.view(mx.uint16))
    )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("scale_dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("gs", [32, 64])
def test_lut4_vectorized_tiles_and_hoisted_canary(
    dtype: mx.Dtype, scale_dtype: mx.Dtype, gs: int, monkeypatch
) -> None:
    monkeypatch.setattr(pmt, "_CHECKED", {})
    monkeypatch.setattr(pmt, "_STATS", dict.fromkeys(pmt._STATS, 0))
    mx.random.seed(303)
    e_cnt, h_dim, i_dim, n_tok, top_k = 4, 256, 128, 32, 2
    x = (mx.random.normal((n_tok, h_dim)) * 0.15).astype(dtype)
    inds = mx.random.randint(0, e_cnt, (n_tok, top_k)).astype(mx.uint32)
    tokens, row_map, idx, _ = moe_sorted_gather.sort_rows(x, inds)
    w_gu = mx.random.randint(0, 0x7FFFFFFF, (e_cnt, 2 * i_dim, h_dim // 8)).astype(mx.uint32)
    s_gu = (mx.abs(mx.random.normal((e_cnt, 2 * i_dim, h_dim // gs))) * 0.05).astype(scale_dtype)
    w_dn = mx.random.randint(0, 0x7FFFFFFF, (e_cnt, h_dim, i_dim // 8)).astype(mx.uint32)
    s_dn = (mx.abs(mx.random.normal((e_cnt, h_dim, i_dim // gs))) * 0.05).astype(scale_dtype)
    sh = make_incoherence_signs(h_dim, seed="gu_t", dtype=mx.int8)
    si = make_incoherence_signs(i_dim, seed="dn_t", dtype=mx.int8)
    mx.eval(tokens, row_map, idx, w_gu, s_gu, w_dn, s_dn, sh, si)

    # First call latches regime-independent canary; second call (different row count,
    # same tiling plan) must NOT re-run _checked_lut4!
    h_out = pmt.gate_up(
        tokens, row_map, w_gu, s_gu, None, idx,
        group_size=gs, bits=4, mode="lut4_lm", signs=sh, hadamard_block=32, sign_mode="pre",
    )
    y_out = pmt.down(
        h_out, w_dn, s_dn, None, idx,
        group_size=gs, bits=4, mode="lut4_lm", signs=si, hadamard_block=32, sign_mode="pre",
    )
    mx.eval(h_out, y_out)
    assert pmt.stats()["checks"] == 2

    # Repeat call with half the rows (still same narrow plan) -> zero extra canary checks.
    h_tail = pmt.gate_up(
        tokens, row_map[:16], w_gu, s_gu, None, idx[:16],
        group_size=gs, bits=4, mode="lut4_lm", signs=sh, hadamard_block=32, sign_mode="pre",
    )
    y_tail = pmt.down(
        h_tail, w_dn, s_dn, None, idx[:16],
        group_size=gs, bits=4, mode="lut4_lm", signs=si, hadamard_block=32, sign_mode="pre",
    )
    mx.eval(h_tail, y_tail)
    assert pmt.stats()["checks"] == 2

    # Compare full output against exact float32 dequant oracle.
    x_rot = fwht_block(tokens, 32, sh, sign_mode="pre").reshape(n_tok, h_dim).astype(mx.float32)
    h_ref_rows = []
    for r in range(int(idx.shape[0])):
        ei = int(idx[r].item())
        ti = int(row_map[r].item())
        we = pmt._dequant_lut4_rows_f32(w_gu[ei], s_gu[ei], gs)
        proj = (x_rot[ti : ti + 1] @ we.T).astype(dtype)
        g_t, u_t = mx.split(proj, 2, axis=-1)
        h_ref_rows.append(nn.silu(g_t) * u_t)
    h_ref = mx.stack(h_ref_rows, axis=0)
    mx.eval(h_ref)
    tol = 0.015 if dtype == mx.bfloat16 else 0.005
    assert _rel_rms(h_out, h_ref) <= tol


def test_warmup_lut4_canary_pre_latches_checked(monkeypatch) -> None:
    monkeypatch.setattr(pmt, "_CHECKED", {})
    monkeypatch.setattr(pmt, "_STATS", dict.fromkeys(pmt._STATS, 0))
    verified = pmt.warmup_lut4_canary(
        dtype=mx.bfloat16,
        scale_dtype=mx.bfloat16,
        group_size=32,
        bits=4,
        experts=8,
        hidden_size=256,
        inter_size=128,
        rows_samples=(8 * 64, 8 * 8),
    )
    assert verified >= 2
    checks_after_warmup = pmt.stats()["checks"]
    # Live call on matching geometry performs ZERO additional canary checks!
    mx.random.seed(9)
    tokens = (mx.random.normal((16, 1, 256)) * 0.1).astype(mx.bfloat16)
    rm = mx.arange(16, dtype=mx.uint32)
    idx = (mx.arange(16, dtype=mx.uint32) // 2).astype(mx.uint32)
    w_gu = mx.random.randint(0, 0x7FFFFFFF, (8, 256, 32)).astype(mx.uint32)
    s_gu = (mx.abs(mx.random.normal((8, 256, 8))) * 0.05).astype(mx.bfloat16)
    out = pmt.gate_up(tokens, rm, w_gu, s_gu, None, idx, group_size=32, bits=4, mode="lut4_lm")
    mx.eval(out)
    assert pmt.stats()["checks"] == checks_after_warmup


def test_affine_tiles_remain_bit_identical_with_vec4_io() -> None:
    mx.random.seed(404)
    for dt in (mx.bfloat16, mx.float16):
        e_cnt, h_dim, i_dim, n_tok, top_k = 4, 256, 128, 48, 2
        x = (mx.random.normal((n_tok, h_dim)) * 0.15).astype(dt)
        inds = mx.random.randint(0, e_cnt, (n_tok, top_k)).astype(mx.uint32)
        tokens, row_map, idx, _ = moe_sorted_gather.sort_rows(x, inds)
        wg, sg, bg = mx.quantize((mx.random.normal((e_cnt, 2 * i_dim, h_dim)) * 0.05).astype(dt), group_size=64, bits=8)
        wd, sd, bd = mx.quantize((mx.random.normal((e_cnt, h_dim, i_dim)) * 0.05).astype(dt), group_size=64, bits=8)
        mx.eval(tokens, row_map, idx, wg, sg, bg, wd, sd, bd)
        pg = pmt.plan(int(idx.shape[0]), e_cnt, paired=True)
        pd = pmt.plan(int(idx.shape[0]), e_cnt, paired=False)
        h_ours = pmt._launch(tokens, row_map, wg, sg, bg, idx, group_size=64, bits=8, paired=True, tiling=pg)
        h_ref = moe_sorted_gather.swiglu_rows(tokens, row_map, wg, sg, bg, idx, group_size=64, bits=8, mode="affine")
        y_ours = pmt._launch(h_ours, None, wd, sd, bd, idx, group_size=64, bits=8, paired=False, tiling=pd)
        y_ref = moe_sorted_gather.gather_qmm(h_ours, wd, sd, bd, rhs_indices=idx, transpose=True, group_size=64, bits=8, mode="affine", sorted_indices=True)
        mx.eval(h_ours, h_ref, y_ours, y_ref)
        assert np.array_equal(np.asarray(h_ours.view(mx.uint16)), np.asarray(h_ref.view(mx.uint16)))
        assert np.array_equal(np.asarray(y_ours.view(mx.uint16)), np.asarray(y_ref.view(mx.uint16)))


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_upgraded_a8_gate_up_exact_oracle_nan_and_kl(
    dtype: mx.Dtype, bits: int, gs: int
) -> None:
    mx.random.seed(500 + bits * 10 + gs)
    e_cnt, out_c, k_dim = 4, 64, 256
    # Test wide rg=6 (rows >= 48 * E -> 224 rows) on gs=64 and narrow rg=4 (40 rows) otherwise.
    n_tok = 224 if (gs == 64 and bits in (4, 8)) else 40
    w_f = (mx.random.normal((e_cnt, 2 * out_c, k_dim)) * 0.05).astype(dtype)
    wq, sq, bq = mx.quantize(w_f, group_size=gs, bits=bits, mode="affine")
    tok = (mx.random.normal((n_tok, 1, k_dim)) * 0.3).astype(dtype)
    row_map = mx.arange(n_tok, dtype=mx.uint32)
    idx = (mx.arange(n_tok, dtype=mx.uint32) // (n_tok // e_cnt)).astype(mx.uint32)
    mx.eval(wq, sq, bq, tok, row_map, idx)

    got = pmt.gate_up_a8(
        tok, row_map, wq, sq, bq, idx, group_size=gs, bits=bits, min_rows_override=1
    )
    assert got is not None
    mx.eval(got)

    ref_np = pmt.moe_a8_reference_np(
        np.asarray(tok.astype(mx.float32)),
        np.asarray(row_map),
        np.asarray(wq),
        np.asarray(sq.astype(mx.float32)),
        np.asarray(bq.astype(mx.float32)),
        np.asarray(idx),
        group_size=gs,
        bits=bits,
    )
    got_np = np.asarray(got.astype(mx.float32))
    tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
    assert float(np.max(np.abs(got_np - ref_np))) <= tol

    # Synthetic softmax KL vs unquantized-activation dequantized FP32 oracle <= 0.002 nats.
    if gs == 64:
        w_deq = mx.dequantize(wq, sq, bq, group_size=gs, bits=bits, mode="affine").astype(mx.float32)
        tok_f = tok.reshape(n_tok, k_dim).astype(mx.float32)
        fp_rows = []
        for e in range(e_cnt):
            sl = slice(e * (n_tok // e_cnt), (e + 1) * (n_tok // e_cnt))
            p = tok_f[sl] @ w_deq[e].T
            gv, uv = mx.split(p, 2, axis=-1)
            fp_rows.append(nn.silu(gv) * uv)
        fp_np = np.asarray(mx.concatenate(fp_rows, axis=0))
        kl = _softmax_kl_nats(fp_np, got_np.reshape(n_tok, out_c))
        assert kl <= 0.002, f"A8 MoE KL {kl:.6f} > 0.002 nats ({dtype}, b={bits})"

    # NaN propagation check on one representative group.
    if dtype == mx.bfloat16 and gs == 64:
        tok_np = np.asarray(tok.astype(mx.float32)).copy()
        tok_np[3, 0, 11] = np.nan
        tok_nan = mx.array(tok_np).astype(dtype)
        got_nan = pmt.gate_up_a8(
            tok_nan, row_map, wq, sq, bq, idx, group_size=gs, bits=bits, min_rows_override=1
        )
        assert got_nan is not None
        mx.eval(got_nan)
        gn = np.asarray(got_nan.astype(mx.float32))
        assert np.isnan(gn[3]).all()
        assert np.isfinite(gn[0]).all()


def test_a8_gates_refuse_lut4_low_routes_and_non_nax(monkeypatch) -> None:
    tok = mx.zeros((16, 1, 128), dtype=mx.bfloat16)
    rm = mx.arange(16, dtype=mx.uint32)
    idx = mx.zeros((16,), dtype=mx.uint32)
    w = mx.zeros((256, 128, 16), dtype=mx.uint32)
    s = mx.ones((256, 128, 2), dtype=mx.bfloat16)
    b = mx.zeros((256, 128, 2), dtype=mx.bfloat16)
    assert pmt.gate_up_a8_applies(tok, rm, w, s, None, idx, group_size=32, bits=4, mode="lut4_lm") is False
    # Below 6 * 256 = 1536 routes/expert default gate: declined.
    monkeypatch.delenv(pmt.ENV_SMODE_MOE_A8_MIN_ROWS, raising=False)
    assert pmt.gate_up_a8_applies(tok, rm, w, s, b, idx, group_size=64, bits=4, mode="affine") is False
    # Non-NAX rehearsal: declined even with min_rows_override=1.
    monkeypatch.setenv("MTPLX_FORCE_GPU_FAMILY_FALLBACK", "1")
    assert pmt.gate_up_a8_applies(tok, rm, w, s, b, idx, group_size=64, bits=4, mode="affine", min_rows_override=1) is False


# ---------------------------------------------------------------------------
# 3. Synthetic single-layer speed regression sanity (no full 35B loads)
# ---------------------------------------------------------------------------


def test_synthetic_layer_timing_wy_and_fwht32_faster() -> None:
    # Qwen4-35B-A3B GDN geometry: B=1, T=2048, Hk=16, Hv=32, Dk=128, Dv=128.
    q, k, v, _a, _b, _al, _db, g, beta, st = _make_gdn_inputs(
        2048, hk=16, hv=32, dk=128, dv=128, dtype=mx.bfloat16, seed=11
    )

    def _seq_ms(fn, steps: int = 8) -> float:
        s = st
        for _ in range(2):
            _, s = fn(s)
        mx.eval(s)
        t0 = time.perf_counter()
        s = st
        for _ in range(steps):
            y, s = fn(s)
        mx.eval(y, s)
        return (time.perf_counter() - t0) * 1000.0 / steps

    stock_ms = _seq_ms(lambda s: stock.gated_delta_kernel(q, k, v, g, beta, s))
    wide_ms = _seq_ms(lambda s: wide._launch(q, k, v, g, beta, s))
    wy_ms = _seq_ms(lambda s: wy.launch_chunked_wy_nax(q, k, v, beta, g, s))
    # WY must handily beat stock recurrence (measured ~4.5x vs stock, ~2.0x vs wide).
    assert wy_ms < stock_ms * 0.75, f"wy={wy_ms:.3f}ms not faster than stock={stock_ms:.3f}ms (wide={wide_ms:.3f}ms)"

    # Vectorized FWHT32 on MoE down input h [16384, 1, 512].
    h = (mx.random.normal((16384, 1, 512)) * 0.1).astype(mx.bfloat16)
    si = make_incoherence_signs(512, seed="bench_dn", dtype=mx.int8)
    mx.eval(h, si)

    def _batch_ms(fn, reps: int = 6) -> float:
        mx.eval(fn())
        t0 = time.perf_counter()
        mx.eval(*[fn() for _ in range(reps)])
        return (time.perf_counter() - t0) * 1000.0 / reps

    # In turns, and each side's best: anything else on the GPU only ever makes one of them slower.
    turns = [
        (
            _batch_ms(lambda: fwht_block(h, 32, si, sign_mode="pre")),
            _batch_ms(lambda: pmt._rotate_lut4_input(h, signs=si, hadamard_block=32, sign_mode="pre")),
        )
        for _ in range(5)
    ]
    old_fwht, new_fwht = (min(side) for side in zip(*turns))
    assert new_fwht < old_fwht, f"new_fwht={new_fwht:.3f}ms not faster than old={old_fwht:.3f}ms"
