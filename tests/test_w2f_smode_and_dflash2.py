# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests (plus Stage 3A ``--gpu-verify`` hook) for S-Mode & block-drafter levers.

Covers all 6 levers strictly on CPU with zero skips under ``pytest -rs``:
1. ``nax_verify_qmm`` & ``skinny_nax_qmm`` extended ``M = 2..16`` verify bounds,
   narrow ``8x16`` tile selection on Apple11/M6+, threadgroup ceiling ``<= 704``,
   and A/B env overrides (default lossless ``skinny_nax_qmm`` kept at ``M >= 9``).
2. ``hc_verify_read_q4`` S-Mode enablement across ALL Qwen4 trunks including
   2048-wide ``qwen4_moe`` (35B) and 2560-wide ``qwen4_exp`` (Flash-Next),
   group_size=64, BF16 & FP16 siblings, while default lossless stays untouched
   (preserving W1-A removal of ``MTPLX_QWEN4_HC_VERIFY_Q8`` from default lossless).
3. ``family_settings.smode_env_stamp`` (dense W4A8 toggle, MoE A8 toggle,
   QSA rot8 toggle, HC Q4 toggle, ``kv_quant=q8`` hook) + pure-CPU NumPy oracle
   verifying Q4 (``-8`` + ``8*Ra``), Q6 (direct unsigned ``[0..63]``), and Q8
   (``XOR 0x80`` + ``128*Ra``) MoE A8 prefill integer identities + SwiGLU + NaN
   preservation + safe ``w[:1]`` one-expert view alias binding.
4. ``v3_qsa_index`` opt-in S-Mode ``QsaRot8Mirror`` wiring, inclusive causal
   block mask parity with ``qsa_oracle_fp32``, incremental adapter sync/reset,
   and long-context rotated INT8 KV hook (``kv_quant='q8'``).
5. Block-drafter next-layer HC tap capture (``next_attn_hc`` vs opt-in
   ``stream_mean``), sliding-window prefill capture skip + interior logit drop
   + ``spec.py`` implicit ``use_sliding_window=True`` inference + ``model.py``
   KV prefix skip, and batched GPU/CPU stochastic accept statistical & exact
   parity against ``accept_chain``.
6. Clean-room shared-cost causal verify depth controller (``M = 4..12``):
   free +1 unverified-row labeling on full accept, 4 exponential context buckets
   with nearest-bucket seeding, steady-state ``clean`` vs ``after_reject`` EMA
   cost split + rollback penalty + spike damping + transition-cycle discard,
   ``(after_full, pos)``-conditioned hierarchical acceptance, and targeted
   stale/plausible probing.

Run GPU parity verification in Stage 3A (never during CPU-only lanes):
  .venv/bin/python tests/test_w2f_smode_and_dflash2.py --gpu-verify
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

if os.environ.get("MLX_DEFAULT_DEVICE", "").strip().lower() == "cpu":
    mx.set_default_device(mx.cpu)

from mtplx import nax_detect
from mtplx.backends import family_settings as fs
from mtplx.block_draft.chain import (
    Sampler,
    accept_chain,
    batched_stochastic_accept,
    batched_stochastic_accept_from_step_read,
    batched_target_distributions,
    target_rows,
)
from mtplx.block_draft.depth import (
    CausalDepthController,
    ConditionedAcceptanceRates,
    ContextCostTable,
    SharedDepthStats,
    causal_depth_controller_enabled,
    context_bucket,
    default_depth_candidates,
    extra_probe_row_enabled,
    get_shared_depth_stats,
)
from mtplx.block_draft.model import BlockDrafter, ContextRing, TargetHead
from mtplx.block_draft.probe import WidenedTargetSession, reduce_widened_tap
from mtplx.block_draft import serve_loop as bd_serve_loop
from mtplx.block_draft.serve_loop import (
    DEFAULT_ROUND_SPLIT,
    ROUND_SPLIT_ENV,
    BlockDraftTargetAdapter,
    _ensure_round_spin_lead,
    _estimate_smode_q4_pack_bytes,
    _resolve_round_split,
    _round_site,
)
from mtplx.block_draft.spec import (
    BlockDrafterSpec,
    LayerAttention,
    ProposalHead,
    spec_from_config,
)
from mtplx.kernels import hc_verify_read_q4 as hc_q4
from mtplx.kernels import moe_sorted_gather_nax as moe_nax
from mtplx.kernels import nax_verify_qmm as nvq
from mtplx.kernels import prefill_moe_tiles as pmt
from mtplx.kernels import skinny_nax_qmm as snq
from mtplx.kernels import v3_qsa_index as qsa_v3
from mtplx.sampling import SparseDistribution


class _SpecArr:
    def __init__(self, shape: tuple[int, ...], dtype) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        total = 1
        for d in self.shape:
            total *= int(d)
        self.size = total


# ---------------------------------------------------------------------------
# Lever 1: NAX verify M = 2..16 bounds, narrow 8x16 tiles, skinny_nax_qmm
# ---------------------------------------------------------------------------


def test_nax_verify_qmm_covers_m2_to_m16_and_narrow_tiles(monkeypatch) -> None:
    monkeypatch.setattr(nvq, "nax_verify_enabled", lambda: True)
    monkeypatch.delenv(nvq.ENV_NAX_MIN_ROWS, raising=False)
    monkeypatch.delenv(nvq.ENV_NAX_MAX_ROWS, raising=False)
    monkeypatch.delenv(nvq.ENV_NAX_MIN_N, raising=False)
    monkeypatch.delenv(nvq.ENV_NAX_NARROW_TILES, raising=False)

    assert nvq.MIN_NAX_ROWS == 2
    assert nvq.MAX_NAX_ROWS == 16
    assert nvq.resolved_min_rows() == 2
    assert nvq.resolved_max_rows() == 16

    k, n = 2048, 8192
    w4 = _SpecArr((n, k // 8), mx.uint32)
    s4 = _SpecArr((n, k // 64), mx.bfloat16)
    b4 = _SpecArr((n, k // 64), mx.bfloat16)

    for m in range(2, 17):
        x = _SpecArr((1, m, k), mx.bfloat16)
        assert nvq.nax_q4_supported(x, w4, s4, b4, group_size=64, bits=4) is True
        assert nvq.nax_a8_verify_supported(x, w4, s4, b4, group_size=64, bits=4) is True

    # M=1 and M=17 stay outside verify band.
    assert nvq.nax_q4_supported(_SpecArr((1, k), mx.bfloat16), w4, s4, b4) is False
    assert nvq.nax_q4_supported(_SpecArr((17, k), mx.bfloat16), w4, s4, b4) is False

    # W8A8 affine verify eligibility across group sizes 32, 64, 128 and FP16.
    for gs in (32, 64, 128):
        w8 = _SpecArr((n, k // 4), mx.uint32)
        s8 = _SpecArr((n, k // gs), mx.float16)
        b8 = _SpecArr((n, k // gs), mx.float16)
        assert nvq.nax_a8_verify_supported(
            _SpecArr((4, k), mx.float16), w8, s8, b8, group_size=gs, bits=8
        ) is True

    # Stage 3A ablation override restores legacy M=5..12 window cleanly.
    monkeypatch.setenv(nvq.ENV_NAX_MIN_ROWS, "5")
    monkeypatch.setenv(nvq.ENV_NAX_MAX_ROWS, "12")
    assert nvq.nax_q4_supported(_SpecArr((4, k), mx.bfloat16), w4, s4, b4) is False
    assert nvq.nax_q4_supported(_SpecArr((5, k), mx.bfloat16), w4, s4, b4) is True
    assert nvq.nax_q4_supported(_SpecArr((13, k), mx.bfloat16), w4, s4, b4) is False

    # Tile selection: Apple7 <= 704 threads everywhere, BM=8 for M<=8, narrow 8x16 on M6+.
    for m in range(2, 17):
        for width in (512, 2048, 8192, 12352, 248320):
            for narrow in (False, True):
                bm, n_sgs, sg_n, sk = nvq._select_q4_tile(m, width, 4096, narrow_tiles=narrow)
                assert bm == (8 if m <= 8 else 16)
                assert n_sgs * 32 <= 704
                assert sg_n in (16, 32)
                assert sk >= 1
    assert nvq._select_q4_tile(4, 248320, 2048, narrow_tiles=False) == (8, 2, 32, 1)
    assert nvq._select_q4_tile(4, 248320, 2048, narrow_tiles=True) == (8, 4, 16, 1)

    # Architecture parser for Apple10 (M5) vs Apple11 (M6).
    monkeypatch.setattr(nax_detect, "nax_available", lambda: True)
    assert nvq.nax_narrow_tile_available("applegpu_g17s") is False
    assert nvq.nax_narrow_tile_available("applegpu_g18s") is True
    assert nvq.nax_narrow_tile_available("applegpu_g18p") is False
    assert nvq.nax_narrow_tile_available("applegpu_g19p") is True
    monkeypatch.setattr(nax_detect, "nax_available", lambda: False)
    assert nvq.nax_narrow_tile_available("applegpu_g18s") is False


def test_skinny_nax_qmm_smode_reaches_m2_while_lossless_keeps_m9(monkeypatch) -> None:
    monkeypatch.delenv(snq.ENV, raising=False)
    monkeypatch.delenv(snq.ENV_MIN_ROWS, raising=False)
    monkeypatch.setattr(snq, "available", lambda: True)

    n, k = 128, 128
    codes = _SpecArr((n, (k * 4) // 32), mx.uint32)
    scales = _SpecArr((n, k // 64), mx.bfloat16)
    biases = _SpecArr((n, k // 64), mx.bfloat16)

    # Lossless default remains strictly M >= 9 (zero regression on default lane).
    assert snq.resolved_min_rows() == 9
    assert snq.applies(_SpecArr((4, k), mx.bfloat16), codes, scales, biases, bits=4, group_size=64) is False
    assert snq.applies(_SpecArr((9, k), mx.bfloat16), codes, scales, biases, bits=4, group_size=64) is True

    # Inside opt-in S-Mode verify scope, M=2..8 (including odd M=3,5,7) are admitted safely.
    with nvq.smode_nax_verify_scope(True):
        assert snq.resolved_min_rows() == 2
        for m in (2, 3, 4, 5, 7, 8, 13, 16):
            assert snq.applies(
                _SpecArr((m, k), mx.bfloat16), codes, scales, biases, bits=4, group_size=64
            ) is True
            _grid, tg, tpl = snq._launch_spec(m, n, k, mx.bfloat16, 4, 64)
            assert tg[0] <= 704
            tmap = dict(tpl)
            assert tmap["BM"] == 16
            assert tmap["ALIGNED_M"] is (m == 16)
        assert snq.applies(_SpecArr((1, k), mx.bfloat16), codes, scales, biases, bits=4, group_size=64) is False

    # Scope exits cleanly back to lossless M >= 9.
    assert snq.resolved_min_rows() == 9


# ---------------------------------------------------------------------------
# Lever 2 & 3A: HC_VERIFY_Q4 on qwen4_moe + smode_env_stamp + lossless isolation
# ---------------------------------------------------------------------------


def test_hc_verify_q4_smode_supports_35b_and_flash_next_bf16_and_fp16(monkeypatch) -> None:
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    for dt in (mx.bfloat16, mx.float16):
        for rows in (1, 2, 4, 8, 12, 15):
            # Qwen4-35B-A3B (qwen4_moe): hc=4, D=2048, R=256, g=64
            assert hc_q4.hc_verify_q4_supported(4, 2048, 256, rows, dt, group_size=64) is True
            # Flash-Next (qwen4_exp): hc=4, D=2560, R=320, g=64
            assert hc_q4.hc_verify_q4_supported(4, 2560, 320, rows, dt, group_size=64) is True
        assert hc_q4._up_lanes_per_col_q4(256, 64) == 4
        assert hc_q4._up_lanes_per_col_q4(320, 64) == 4

    monkeypatch.delenv(hc_q4.ENV, raising=False)
    monkeypatch.delenv(hc_q4.SMODE_ENV, raising=False)
    assert hc_q4.hc_verify_q4_enabled() is False  # Default lossless stays OFF
    assert hc_q4.hc_verify_q4_smode_enabled() is True  # S-Mode ON by default
    monkeypatch.setenv(hc_q4.ENV, "0")
    assert hc_q4.hc_verify_q4_smode_enabled() is False


def test_estimate_smode_q4_pack_bytes_includes_2048_wide_hc_and_respects_toggle(monkeypatch) -> None:
    monkeypatch.delenv(hc_q4.ENV, raising=False)
    monkeypatch.delenv(hc_q4.SMODE_ENV, raising=False)
    down = SimpleNamespace(weight=mx.zeros((256, 8192), dtype=mx.bfloat16))
    up = SimpleNamespace(weight=mx.zeros((8192, 256), dtype=mx.bfloat16))
    inj = SimpleNamespace(weight=mx.zeros((4, 8192), dtype=mx.bfloat16))
    hc_mod = SimpleNamespace(
        hidden_size=2048,
        input_mix_weight_down=down,
        input_mix_weight_up=up,
        block_inject_weight=inj,
    )
    layer = SimpleNamespace(attn_hyper_connection=hc_mod, mlp_hyper_connection=None)
    inner = SimpleNamespace(args=SimpleNamespace(hidden_size=2048), layers=[layer], hyper_connection_mixer=None)
    text = SimpleNamespace(model=inner, lm_head=None)

    est_on = _estimate_smode_q4_pack_bytes(text)
    assert est_on > 0
    monkeypatch.setenv(hc_q4.ENV, "0")
    assert _estimate_smode_q4_pack_bytes(text) == 0


def test_smode_env_stamp_preserves_lossless_w1a_and_enables_qwen4_moe_levers() -> None:
    # W1-A preservation: default lossless stamp NEVER stamps HC_VERIFY_Q8 or S-Mode keys.
    for fam in ("qwen4_moe", "qwen4_exp", "qwen4"):
        lossless = fs.fast_lane_env_stamp(fam, capabilities=(fs.TENSOR_UNIT_GPU,))
        assert "MTPLX_QWEN4_HC_VERIFY_Q8" not in lossless
        assert "MTPLX_QWEN4_HC_VERIFY_Q4" not in lossless
        assert fs.ENV_SMODE_DENSE_W4A8 not in lossless
        assert fs.ENV_SMODE_MOE_A8_PREFILL not in lossless
        assert fs.ENV_SMODE_QSA_ROT8 not in lossless
        assert fs.smode_env_stamp(fam, compute_mode="lossless", capabilities=(fs.TENSOR_UNIT_GPU,)) == {}
        assert fs.smode_hc_verify_q4_enabled(fam, compute_mode="lossless") is False
        assert fs.smode_dense_w4a8_enabled(compute_mode="lossless") is False

    # S-Mode Standard defaults to HC_VERIFY_Q8 + Q4_VERIFY_PACKS=0 (preserving calibrated
    # 8-bit lm_head/attn/shared weights; 4.1x-5.6x lower decode KL than Q4).
    for fam in ("qwen4_moe", "qwen4_exp"):
        st = fs.smode_env_stamp(
            fam, compute_mode="smode_std", capabilities=(fs.TENSOR_UNIT_GPU,), env={}
        )
        assert st["MTPLX_QWEN4_HC_VERIFY_Q8"] == "1"
        assert "MTPLX_QWEN4_HC_VERIFY_Q4" not in st
        assert st["MTPLX_SMODE_Q4_VERIFY_PACKS"] == "0"
        assert st["MTPLX_SMODE_DENSE_W4A8"] == "1"
        assert st["MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX"] == "1"
        assert st["MTPLX_SMODE_PREFILL_W4A8_MIN_PROMPT_LEN"] == "2048"
        assert st["MTPLX_SMODE_MOE_A8_PREFILL"] == "0"
        assert st["MTPLX_SMODE_QSA_ROT8"] == "1"
        assert "MTPLX_NAX_VERIFY_INT8" not in st
        assert st["MTPLX_QSA_NAX_SPLIT_VERIFY"] == "1"
        assert st["MTPLX_NAX_VERIFY_MIN_ROWS"] == "2"
        assert st["MTPLX_NAX_VERIFY_MAX_ROWS"] == "16"
        assert st["MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH"] == "1"
        assert st["MTPLX_BLOCK_DRAFTER_COMPACT_HEAD"] == "1"
        assert st["MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP"] == "0"
        assert st["MTPLX_BLOCK_DRAFTER_BATCHED_ACCEPT"] == "1"
        assert "MTPLX_SMODE_KV_QUANT" not in st
        if fam == "qwen4_moe":
            assert st["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4,8"
            st_non_nax = fs.smode_env_stamp(
                fam, compute_mode="smode_std", capabilities=(), env={}
            )
            assert st_non_nax["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4"
            st_dense = fs.smode_env_stamp(
                "qwen3_8", compute_mode="smode_std", capabilities=(fs.TENSOR_UNIT_GPU,), env={}
            )
            assert st_dense["MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES"] == "4"
        st_q4 = fs.smode_env_stamp(
            fam,
            compute_mode="smode_std",
            capabilities=(fs.TENSOR_UNIT_GPU,),
            attention_quant="hc-q4",
            env={"MTPLX_SMODE_Q4_VERIFY_PACKS": "1", "MTPLX_NAX_VERIFY_INT8": "1"},
        )
        assert st_q4["MTPLX_QWEN4_HC_VERIFY_Q4"] == "1"
        assert st_q4["MTPLX_QWEN4_HC_VERIFY_Q4_GROUP_SIZE"] == "64"
        assert st_q4["MTPLX_SMODE_Q4_VERIFY_PACKS"] == "1"
        assert st_q4["MTPLX_NAX_VERIFY_INT8"] == "1"
        assert "MTPLX_QWEN4_HC_VERIFY_Q8" not in st_q4

    # Every individual lever disables cleanly for Stage 3A ablation.
    off_env = {
        "MTPLX_QWEN4_HC_VERIFY_Q4": "0",
        "MTPLX_SMODE_DENSE_W4A8": "0",
        "MTPLX_SMODE_MOE_A8_PREFILL": "0",
        "MTPLX_SMODE_QSA_ROT8": "0",
        "MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH": "0",
    }
    st_off = fs.smode_env_stamp(
        "qwen4_moe", compute_mode="smode_std", capabilities=(fs.TENSOR_UNIT_GPU,), env=off_env
    )
    for k in off_env:
        assert k not in st_off
    assert "MTPLX_SMODE_PREFILL_W4A8_FORCE_NAX" not in st_off

    # Explicit attention_quant=exact suppresses HC Q4 even inside S-Mode.
    assert fs.smode_hc_verify_q4_enabled("qwen4_moe", compute_mode="smode_std", attention_quant="exact") is False

    # Explicit kv_quant=q8 hook stamps MTPLX_SMODE_KV_QUANT=q8 strictly in S-Mode.
    st_kv = fs.smode_env_stamp("qwen4_moe", compute_mode="smode_std", kv_quant="q8", env={})
    assert st_kv["MTPLX_SMODE_KV_QUANT"] == "q8"


# ---------------------------------------------------------------------------
# Lever 3B: Q4/Q6/Q8 MoE A8 Prefill XOR 0x80 + 128*Ra oracle & w[:1] binding
# ---------------------------------------------------------------------------


def _pack_affine_np(u_codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack unsigned integer codes ``[..., K]`` LSB-first into ``uint32``."""
    lead = u_codes.shape[:-1]
    k = u_codes.shape[-1]
    flat = u_codes.reshape(-1, k).astype(np.uint32)
    if bits == 4:
        g = flat.reshape(flat.shape[0], k // 8, 8)
        words = np.zeros(g.shape[:2], dtype=np.uint32)
        for i in range(8):
            words |= (g[..., i] & np.uint32(0xF)) << np.uint32(4 * i)
        return words.reshape(*lead, k // 8)
    if bits == 6:
        t = flat.reshape(flat.shape[0], k // 4, 4).astype(np.uint8)
        b0 = (t[..., 0] & 0x3F) | ((t[..., 1] & 0x03) << 6)
        b1 = ((t[..., 1] >> 2) & 0x0F) | ((t[..., 2] & 0x0F) << 4)
        b2 = ((t[..., 2] >> 4) & 0x03) | ((t[..., 3] & 0x3F) << 2)
        raw = np.stack([b0, b1, b2], axis=-1).reshape(flat.shape[0], (k * 3) // 4)
        return np.ascontiguousarray(raw).view(np.uint32).reshape(*lead, (k * 3) // 16)
    if bits == 8:
        raw = flat.astype(np.uint8)
        return np.ascontiguousarray(raw).view(np.uint32).reshape(*lead, k // 4)
    raise ValueError(bits)


@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("gs", [32, 64, 128])
def test_moe_a8_integer_recentering_matches_dequant_oracle(bits: int, gs: int) -> None:
    rng = np.random.default_rng(100 + bits * 10 + gs)
    n_tok, k, experts, out_c = 6, 128, 3, 16
    tokens = (rng.standard_normal((n_tok, 1, k)) * 0.5).astype(np.float32)
    max_code = (1 << bits) - 1
    u_all = rng.integers(0, max_code + 1, size=(experts, 2 * out_c, k), dtype=np.int32)
    w_u32 = _pack_affine_np(u_all, bits)
    scales = (rng.uniform(0.01, 0.08, size=(experts, 2 * out_c, k // gs))).astype(np.float32)
    biases = (
        -0.5 * max_code * scales
        + rng.uniform(-0.2, 0.2, size=(experts, 2 * out_c, k // gs))
    ).astype(np.float32)
    row_map = np.array([0, 2, 5, 1, 3, 4, 0, 5], dtype=np.uint32)
    idx = np.array([0, 0, 0, 1, 1, 2, 2, 2], dtype=np.uint32)

    got = pmt.moe_a8_reference_np(
        tokens, row_map, w_u32, scales, biases, idx, group_size=gs, bits=bits
    )

    # Exact float64 oracle on the SAME symmetrically INT8-quantized activations x_hat = sa * qa
    # proves XOR 0x80 + 128*Ra (Q8), direct unsigned (Q6), and -8 + 8*Ra (Q4) are algebraically exact!
    xg = tokens[:, 0, :].reshape(n_tok, k // gs, gs)
    gmax = np.abs(xg).max(axis=-1, keepdims=True)
    sa = np.where(gmax > 0, gmax / 127.0, 0.0).astype(np.float32)
    inv = np.where(gmax > 0, 127.0 / np.where(gmax > 0, gmax, 1.0), 0.0)
    x_hat = (
        np.clip(np.rint(xg * inv), -127.0, 127.0).astype(np.float64) * sa.astype(np.float64)
    ).reshape(n_tok, k)

    w_deq = (
        u_all.reshape(experts, 2 * out_c, k // gs, gs).astype(np.float64)
        * scales.astype(np.float64)[..., None]
        + biases.astype(np.float64)[..., None]
    ).reshape(experts, 2 * out_c, k)
    ref = np.zeros_like(got, dtype=np.float64)
    for r in range(len(idx)):
        e = int(idx[r])
        t = int(row_map[r])
        proj = w_deq[e] @ x_hat[t]
        g_v, u_v = proj[:out_c], proj[out_c:]
        ref[r, 0] = (g_v / (1.0 + np.exp(-np.clip(g_v, -700.0, 700.0)))) * u_v

    # Exact integer recentering identity: (u - z_w) @ qa + z_w * sum(qa) == u @ qa (zero error).
    qa_i64 = np.clip(np.rint(xg * inv), -127.0, 127.0).astype(np.int64)
    ra_i64 = qa_i64.sum(axis=-1)
    unpacked = pmt._unpack_affine_u32_np(w_u32, bits=bits, k=k).reshape(experts, 2 * out_c, k // gs, gs)
    np.testing.assert_array_equal(unpacked, u_all.reshape(experts, 2 * out_c, k // gs, gs))
    if bits == 4:
        w_s, zw = unpacked.astype(np.int64) - 8, 8
    elif bits == 6:
        w_s, zw = unpacked.astype(np.int64), 0
    else:
        w_s, zw = (unpacked.astype(np.uint8) ^ np.uint8(0x80)).view(np.int8).astype(np.int64), 128
    assert int(w_s.min()) >= -128 and int(w_s.max()) <= 127
    recentered_dot = np.einsum("eogd,tgd->etog", w_s, qa_i64) + zw * ra_i64[None, :, None, :]
    direct_dot = np.einsum("eogd,tgd->etog", unpacked.astype(np.int64), qa_i64)
    np.testing.assert_array_equal(recentered_dot, direct_dot)

    # End-to-end FP32 SwiGLU matches float64 dequant oracle within FP32 accumulation rounding.
    np.testing.assert_allclose(got, ref.astype(np.float32), rtol=2e-4, atol=2e-4)

    # Also verify exactness of XOR 0x80 for ALL 256 unsigned bytes (Q8).
    if bits == 8 and gs == 64:
        all_u8 = np.arange(256, dtype=np.uint8)
        signed = (all_u8 ^ np.uint8(0x80)).view(np.int8).astype(np.int32)
        np.testing.assert_array_equal(signed + 128, all_u8.astype(np.int32))

    # NaN preservation check.
    tok_nan = tokens.copy()
    tok_nan[2, 0, 7] = np.nan
    got_nan = pmt.moe_a8_reference_np(
        tok_nan, row_map, w_u32, scales, biases, idx, group_size=gs, bits=bits
    )
    assert np.isnan(got_nan[1]).all()  # row_map[1] == 2
    assert np.isfinite(got_nan[0]).all()


def test_smode_moe_a8_scope_and_one_expert_view_binding(monkeypatch) -> None:
    monkeypatch.delenv(pmt.ENV_SMODE_MOE_A8, raising=False)
    monkeypatch.delenv(pmt.ENV_ONE_EXPERT_VIEW, raising=False)
    monkeypatch.delenv("MTL_SHADER_VALIDATION", raising=False)
    monkeypatch.delenv("METAL_DEVICE_WRAPPER_TYPE", raising=False)
    monkeypatch.delenv("MTL_DEBUG_LAYER", raising=False)

    assert pmt.smode_moe_a8_enabled() is False
    with pmt.smode_moe_a8_prefill_scope(True):
        assert pmt.smode_moe_a8_enabled() is True
        monkeypatch.setenv(pmt.ENV_SMODE_MOE_A8, "0")
        assert pmt.smode_moe_a8_enabled() is False
        monkeypatch.delenv(pmt.ENV_SMODE_MOE_A8, raising=False)
    assert pmt.smode_moe_a8_enabled() is False

    # moe_sorted_gather_nax.gather_rows_qmm_a8 refuses outside S-Mode.
    assert moe_nax.gather_rows_qmm_a8(
        mx.zeros((2, 1, 64), dtype=mx.bfloat16),
        mx.zeros((2,), dtype=mx.uint32),
        mx.zeros((2, 64, 8), dtype=mx.uint32),
        mx.zeros((2, 64, 1), dtype=mx.bfloat16),
        mx.zeros((2, 64, 1), dtype=mx.bfloat16),
        mx.zeros((2,), dtype=mx.uint32),
        group_size=64,
        bits=4,
    ) is None

    # One-expert w[:1] view binding verifies offset-0 aliasing and shuts off under Metal validation.
    w = mx.arange(4 * 32, dtype=mx.uint32).reshape(4, 32)
    mx.eval(w)
    # Disabled by default in lossless.
    v_off, owner_off = pmt.one_expert_view_if_aliased(w, min_bytes=64)
    assert v_off.shape == (4, 32) and owner_off is w
    # Enabled with force=True aliases offset 0 and reports 1/E bytes.
    v_on, owner_on = pmt.one_expert_view_if_aliased(w, force=True, min_bytes=64)
    assert v_on.shape == (1, 32) and owner_on is w
    assert v_on.nbytes == w.nbytes // 4
    assert np.asarray(v_on).__array_interface__["data"][0] == np.asarray(w).__array_interface__["data"][0]
    # Metal shader validation forces full-bank binding.
    monkeypatch.setenv("MTL_SHADER_VALIDATION", "1")
    v_val, _ = pmt.one_expert_view_if_aliased(w, force=True, min_bytes=64)
    assert v_val.shape == (4, 32)


# ---------------------------------------------------------------------------
# Lever 4: v3_qsa_index QsaRot8Mirror wiring & rotated INT8 KV hook
# ---------------------------------------------------------------------------


def test_v3_qsa_rot8_scope_causal_mask_and_kv_hook(monkeypatch) -> None:
    monkeypatch.delenv(qsa_v3.ENV_SMODE_QSA_ROT8, raising=False)
    monkeypatch.delenv(qsa_v3.ENV_SMODE_KV_QUANT, raising=False)
    assert qsa_v3.smode_qsa_rot8_enabled() is False

    # Lossless mode keeps rotated INT8 KV hook OFF.
    hook_ll = qsa_v3.resolve_smode_rot8_kv_hook(prompt_len=131072, kv_quant="q8", compute_mode="lossless")
    assert hook_ll["enabled"] is False
    assert hook_ll["mode"] == "dense"

    with qsa_v3.smode_qsa_rot8_scope(True, kv_quant="q8"):
        assert qsa_v3.smode_qsa_rot8_enabled() is True
        hook = qsa_v3.resolve_smode_rot8_kv_hook(prompt_len=32768)
        assert hook["enabled"] is True
        assert hook["mode"] == "rot_int8"
        assert hook["bits"] == 8
        assert hook["group_size"] == 32
        called = []
        fake_sess = SimpleNamespace(maybe_convert_cache_to_tiered_rot_kv=lambda c: called.append(len(c)))
        assert hook["apply_to_cache"]([1, 2, 3], smode_session=fake_sess) is True
        assert called == [3]

        monkeypatch.setenv(qsa_v3.ENV_SMODE_QSA_ROT8, "0")
        assert qsa_v3.smode_qsa_rot8_enabled() is False
        monkeypatch.delenv(qsa_v3.ENV_SMODE_QSA_ROT8, raising=False)
    assert qsa_v3.smode_qsa_rot8_enabled() is False

    # Inclusive causal_max_block matches exact (qpos + 1) // ratio - 1 clamped to logical_blocks.
    cmb = qsa_v3.qsa_rot8_causal_max_blocks(
        6, pos_start=0, compress_ratio=4, logical_blocks=10
    )
    mx.eval(cmb)
    assert cmb.tolist() == [-1, -1, -1, 0, 0, 0]
    cmb2 = qsa_v3.qsa_rot8_causal_max_blocks(
        4, pos_start=14, compress_ratio=4, logical_blocks=3
    )
    mx.eval(cmb2)
    assert cmb2.tolist() == [2, 2, 2, 2]

    # Fake mirror exercises QsaRot8IndexAdapter incremental sync, rewind reset, and score padding.
    class _FakeMirror:
        def __init__(self, _prof, *, head_dim: int) -> None:
            self.head_dim = head_dim
            self.rows: list[np.ndarray] = []

        @property
        def num_blocks(self) -> int:
            return sum(r.shape[0] for r in self.rows)

        @property
        def memory_bytes(self) -> int:
            return self.num_blocks * (self.head_dim + (self.head_dim // 32) * 2)

        def append(self, keys: mx.array) -> None:
            self.rows.append(np.asarray(keys[0], dtype=np.float32))

        def score(self, q, *, causal_max_block, apply_tie_break=True, use_int8_dot=False):
            s = int(q.shape[1])
            n = self.num_blocks
            out = np.ones((s, n), dtype=np.float32)
            cmb_np = np.asarray(causal_max_block)
            for r in range(s):
                for b in range(n):
                    if b > int(cmb_np[r]):
                        out[r, b] = -np.inf
            return mx.array(out, dtype=mx.float32)

    adapter = qsa_v3.QsaRot8IndexAdapter(head_dim=128)
    adapter._mirror = _FakeMirror(None, head_dim=128)
    pooled = mx.zeros((1, 8, 128), dtype=mx.float32)
    assert adapter.sync_from_pooled(pooled, logical_blocks=4) == 4
    assert adapter.appends == 1
    assert adapter.sync_from_pooled(pooled, logical_blocks=6) == 6
    assert adapter.appends == 2
    scores = adapter.score(
        mx.zeros((1, 2, 4, 128), dtype=mx.float32),
        pos_start=11,
        compress_ratio=4,
        logical_blocks=6,
        output_blocks=8,
        use_int8_dot=False,
    )
    mx.eval(scores)
    assert scores.shape == (2, 8)
    # pos=11 -> valid blocks 0,1,2; pos=12 -> valid blocks 0,1,2; columns 6,7 padded -inf.
    sc_np = np.asarray(scores)
    assert np.all(sc_np[:, :3] == 1.0)
    assert np.all(np.isneginf(sc_np[:, 3:]))


# ---------------------------------------------------------------------------
# Lever 5: Next-layer HC tap, sliding-window capture skip, batched stochastic accept
# ---------------------------------------------------------------------------


def test_widened_tap_defaults_to_next_attn_hc_and_supports_stream_mean() -> None:
    next_calls = []

    def _next_hc(x):
        next_calls.append(tuple(x.shape))
        return (mx.full((*x.shape[:-1], 4), 7.0, dtype=x.dtype), x, None)

    def _final_hc(x):
        return mx.full((*x.shape[:-1], 4), 9.0, dtype=x.dtype)

    inner = SimpleNamespace(
        args=SimpleNamespace(hidden_size=4),
        layers=[
            SimpleNamespace(attn_hyper_connection=lambda x: (_next_hc(x))),
            SimpleNamespace(attn_hyper_connection=_next_hc),
        ],
        hyper_connection_mixer=_final_hc,
    )
    widened = mx.array([[[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]]], dtype=mx.float32)
    out_next = reduce_widened_tap(inner, 0, widened, hidden_size=4)
    mx.eval(out_next)
    assert next_calls == [(1, 1, 8)]
    np.testing.assert_allclose(np.asarray(out_next), 7.0)

    out_term = reduce_widened_tap(inner, 1, widened, hidden_size=4)
    mx.eval(out_term)
    np.testing.assert_allclose(np.asarray(out_term), 9.0)

    out_mean = reduce_widened_tap(inner, 0, widened, hidden_size=4, mode="stream_mean")
    mx.eval(out_mean)
    np.testing.assert_allclose(np.asarray(out_mean), [[[3.0, 4.0, 5.0, 6.0]]])

    # Already-reduced tap passes straight through (zero extra HC read).
    reduced = mx.ones((1, 2, 4), dtype=mx.float32) * 3.5
    assert reduce_widened_tap(inner, 0, reduced, hidden_size=4) is reduced

    # WidenedTargetSession sets _reduced=True for direct next-layer HC tap reuse.
    sess = WidenedTargetSession(SimpleNamespace(model=inner), lambda: [])
    assert sess._make_tap_dict([7, 15, 39]) == {7: None, 15: None, 39: None, "_reduced": True}


def test_sliding_window_spec_inference_and_prefill_capture_skip(monkeypatch) -> None:
    raw_cfg = {
        "model_type": "qwen4_moe",
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "vocab_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "num_hidden_layers": 2,
        "use_sliding_window": True,
        "sliding_window": 2048,
        "block_size": 8,
        "dflash_config": {"mask_token_id": 1, "target_layer_ids": [0, 1]},
    }
    spec = spec_from_config(raw_cfg)
    assert spec.all_sliding is True
    assert spec.all_causal is True
    assert spec.context_window == 2048

    # Exercise BlockDraftTargetAdapter.prefill chunk skip + interior logit drop.
    calls: list[tuple[int, bool, bool]] = []

    class _FakeInner:
        def __init__(self) -> None:
            self.embed_tokens = SimpleNamespace(weight=mx.zeros((32, 4), dtype=mx.float32))
            self.layers = [SimpleNamespace(is_linear=False), SimpleNamespace(is_linear=False)]

    class _FakeTextModel:
        def __init__(self) -> None:
            self.args = SimpleNamespace(hidden_size=4, vocab_size=32, hc_count=1)
            self.model = _FakeInner()

        def make_cache(self):
            return []

        def __call__(self, chunk_ids, *, cache=None, taps=None, emit_logits=True, logits_keep=1):
            n = int(chunk_ids.shape[1])
            calls.append((n, taps is not None, bool(emit_logits)))
            if taps is not None:
                for k in list(taps):
                    if isinstance(k, int):
                        taps[k] = mx.ones((1, n, 4), dtype=mx.float32) * float(k + 1)
            return mx.zeros((1, 1, 32), dtype=mx.float32) if emit_logits else None

    monkeypatch.setattr("mtplx.block_draft.serve_loop._resolve_prefill_chunk_size", lambda _n: 4)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_PREFILL_CAPTURE_SKIP", raising=False)
    rt = SimpleNamespace(model=_FakeTextModel())
    adapter = BlockDraftTargetAdapter(
        rt, tap_layers=(0, 1), block_size=8, compiled_verify=False, native_verify=False
    )
    prompt = list(range(16))
    last_logits, prompt_taps = adapter.prefill(prompt, tail=6, reserve_tokens=8)
    mx.eval(last_logits, prompt_taps)
    # 4 chunks of 4 tokens: [0..4), [4..8) skipped; [8..12) slices [2:]; [12..16) full + logits.
    assert calls == [
        (4, False, False),
        (4, False, False),
        (4, True, False),
        (4, True, True),
    ]
    assert prompt_taps.shape == (6, 8)
    assert adapter.prefill_chunks_total == 4
    assert adapter.prefill_chunks_tap_skipped == 2
    assert adapter.prefill_chunks_logits_dropped == 3
    assert adapter.prefill_tap_rows_skipped == 10
    assert adapter.prefill_tap_rows_captured == 6


def test_model_propose_kv_prefix_skip_matches_untrimmed() -> None:
    spec = BlockDrafterSpec(
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        num_kv_heads=1,
        head_dim=8,
        vocab_size=32,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        block_size=4,
        mask_token_id=0,
        tap_layers=(0,),
        target_layers=1,
        layers=(
            LayerAttention(window=4, causal=True),
            LayerAttention(window=None, causal=False),
        ),
        head=ProposalHead.INDEPENDENT,
    )
    drafter = BlockDrafter(spec)
    ring = ContextRing(num_layers=2, capacity=None)
    taps = mx.random.normal((10, 16), key=mx.random.key(7))
    drafter.observe(ring, taps, position=0)
    # Mask helper slices cleanly when ctx_skip drops out-of-window leading keys.
    m_full = drafter._mask(0, ring, position=10, ctx_skip=0)
    m_skip = drafter._mask(0, ring, position=10, ctx_skip=7)
    mx.eval(m_full, m_skip)
    assert m_full.shape == (4, 14)
    assert m_skip.shape == (4, 7)
    np.testing.assert_array_equal(np.asarray(m_full)[:, :7], False)
    np.testing.assert_array_equal(np.asarray(m_full)[:, 7:], np.asarray(m_skip))


def test_batched_stochastic_accept_matches_exact_target_distribution() -> None:
    sampler = Sampler(temperature=1.0, top_p=0.95, top_k=8)
    rng = np.random.default_rng(123)
    vocab = 16
    drafts_n = 4
    logits = mx.array(rng.standard_normal((drafts_n + 1, vocab)).astype(np.float32))

    # Compare batched_target_distributions with target_rows row by row.
    p_ids, p_probs = batched_target_distributions(logits, sampler)
    ref_rows = target_rows(logits, sampler)
    mx.eval(p_ids, p_probs)
    for r in range(drafts_n + 1):
        nz = np.asarray(p_probs[r]) > 0.0
        got_ids = np.asarray(p_ids[r])[nz]
        got_p = np.asarray(p_probs[r])[nz]
        np.testing.assert_array_equal(got_ids, ref_rows[r].token_ids)
        np.testing.assert_allclose(got_p, ref_rows[r].probs, rtol=1e-5, atol=1e-6)

    # Exact acceptance probability and deterministic draw agreement with accept_chain.
    q_ids_np = np.tile(np.arange(8, dtype=np.int32)[None, :], (drafts_n, 1))
    q_raw = rng.uniform(0.05, 1.0, size=(drafts_n, 8)).astype(np.float32)
    q_probs_np = q_raw / q_raw.sum(axis=-1, keepdims=True)
    draft_ids_np = np.array([0, 2, 5, 7], dtype=np.int32)
    q_sparse = [SparseDistribution(q_ids_np[r], q_probs_np[r], vocab) for r in range(drafts_n)]

    # 1) Guaranteed full accept (u_accept = 0, wait only where p_t > 0): construct full-overlap p.
    p_ids_full = mx.array(np.tile(np.arange(8, dtype=np.int32)[None, :], (drafts_n + 1, 1)))
    p_probs_full = mx.array(np.full((drafts_n + 1, 8), 0.125, dtype=np.float32))
    dec_full, alpha_full = batched_stochastic_accept(
        mx.array(draft_ids_np),
        mx.array(q_ids_np),
        mx.array(q_probs_np),
        p_ids_full,
        p_probs_full,
        mx.zeros((drafts_n,), dtype=mx.float32),
        mx.array([0.6], dtype=mx.float32),
        use_metal=False,
    )
    mx.eval(dec_full, alpha_full)
    assert int(dec_full[0].item()) == drafts_n
    assert int(dec_full[1].item()) == 4  # 4*0.125=0.5 <= 0.6 < 0.625

    # 2) Chi-square / L1 distribution exactness check at row 0 (Class B proof!).
    p0 = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04], dtype=np.float32)
    q0 = np.array([0.10, 0.50, 0.15, 0.05, 0.15, 0.05], dtype=np.float32)
    ids6 = np.arange(6, dtype=np.int32)
    counts = np.zeros(6, dtype=np.int64)
    trials = 4000
    p_ids_1 = mx.array(np.stack([ids6, ids6], axis=0))
    p_pr_1 = mx.array(np.stack([p0, p0], axis=0))
    q_ids_1 = mx.array(ids6[None, :])
    q_pr_1 = mx.array(q0[None, :])
    d_draws = rng.choice(6, size=trials, p=q0).astype(np.int32)
    ua_draws = rng.random(trials).astype(np.float32)
    us_draws = rng.random(trials).astype(np.float32)
    d_mx = mx.array(d_draws)
    ua_mx = mx.array(ua_draws)
    us_mx = mx.array(us_draws)
    chunk = 256
    for start in range(0, trials, chunk):
        end = min(trials, start + chunk)
        decs = [
            batched_stochastic_accept(
                d_mx[t : t + 1],
                q_ids_1,
                q_pr_1,
                p_ids_1,
                p_pr_1,
                ua_mx[t : t + 1],
                us_mx[t : t + 1],
                use_metal=False,
            )[0]
            for t in range(start, end)
        ]
        stacked = mx.stack(decs, axis=0)
        mx.eval(stacked)
        dec_np = np.asarray(stacked)
        acc_mask = dec_np[:, 0] == 1
        emitted = np.where(acc_mask, d_draws[start:end], dec_np[:, 1])
        counts += np.bincount(emitted, minlength=6)
    emp = counts / float(trials)
    assert float(np.max(np.abs(emp - p0))) < 0.025, (emp, p0)

    # 3) step_read wrapper flags non-finite values and cutoff ties safely.
    k = 8
    top_vals = mx.zeros((drafts_n + 1, k), dtype=mx.float32)
    reach_ok = mx.zeros((drafts_n + 1,), dtype=mx.int32)
    res_ok = batched_stochastic_accept_from_step_read(
        mx.array(draft_ids_np),
        mx.array(q_ids_np),
        mx.array(q_probs_np),
        (p_ids_full, top_vals, p_probs_full, reach_ok),
        (k, 1.0, True),
        sampler,
        mx.zeros((drafts_n,), dtype=mx.float32),
        mx.array([0.2], dtype=mx.float32),
        vocab_size=vocab,
        use_metal=False,
    )
    assert res_ok is not None
    mx.eval(res_ok[0], res_ok[2])
    assert bool(res_ok[2].item()) is True

    bad_vals = mx.array(np.full((drafts_n + 1, k), np.nan, dtype=np.float32))
    res_bad = batched_stochastic_accept_from_step_read(
        mx.array(draft_ids_np),
        mx.array(q_ids_np),
        mx.array(q_probs_np),
        (p_ids_full, bad_vals, p_probs_full, reach_ok),
        (k, 1.0, True),
        sampler,
        mx.zeros((drafts_n,), dtype=mx.float32),
        mx.array([0.2], dtype=mx.float32),
        vocab_size=vocab,
        use_metal=False,
    )
    assert res_bad is not None
    mx.eval(res_bad[2])
    assert bool(res_bad[2].item()) is False


# ---------------------------------------------------------------------------
# Lever 6: Shared-cost causal DFlash2 verify depth controller (M = 4..12)
# ---------------------------------------------------------------------------


def test_causal_depth_controller_buckets_free_label_and_probing(monkeypatch) -> None:
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_CAUSAL_DEPTH", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_EXTRA_PROBE_ROW", raising=False)
    monkeypatch.delenv("MTPLX_BLOCK_DRAFTER_DEPTH_CANDIDATES", raising=False)

    assert causal_depth_controller_enabled() is True
    assert extra_probe_row_enabled() is True

    # 4 exponential context buckets: [0..4K), [4K..16K), [16K..64K), [64K+).
    assert context_bucket(0) == 0
    assert context_bucket(4095) == 0
    assert context_bucket(4096) == 1
    assert context_bucket(16383) == 1
    assert context_bucket(16384) == 2
    assert context_bucket(65535) == 2
    assert context_bucket(65536) == 3
    assert context_bucket(262144) == 3

    assert default_depth_candidates(8, fused_round=True) == (4, 8)
    assert default_depth_candidates(8, fused_round=False) == (4, 8)
    assert default_depth_candidates(16, fused_round=True) == (4, 6, 8, 12, 16)
    assert default_depth_candidates(16, fused_round=False) == tuple(range(4, 17))

    # Nearest-bucket seeding + clean vs after_reject rollback EMA + spike damping.
    costs = ContextCostTable()
    costs.record(0, 4, 10.0, after_reject=False, now_ms=100.0)
    costs.record(0, 4, 10.0, after_reject=False, now_ms=120.0)
    costs.record(0, 4, 40.0, after_reject=False, now_ms=140.0)  # huge spike -> damped to 12.0 ms
    clean_after_spike = costs.estimate_clean_ms(0, 4)
    assert clean_after_spike < 15.0
    costs.record(0, 4, clean_after_spike + 3.0, after_reject=True, now_ms=160.0)
    assert costs.rollback_ms > 0.0
    # Unvisited bucket 2 seeds from bucket 0 automatically.
    assert abs(costs.estimate_clean_ms(2, 4) - costs.estimate_clean_ms(0, 4)) < 1e-6

    # Conditioned acceptance + free +1 unverified-row labeling across requests (greedy only; R-REV-4).
    rt = SimpleNamespace()
    shared = get_shared_depth_stats(rt, mode_tag="smode", block_size=16, greedy=True)
    ctrl = CausalDepthController(shared, block_size=16, candidates=(4, 6, 8, 12))
    assert ctrl.propose_width_for(4) == 5
    assert ctrl.propose_width_for(12) == 13
    assert ctrl.propose_width_for(16) == 16

    # Feed high-acceptance steady-state M=4 rounds with matching extra draft token (pos=3).
    t_ms = 1000.0
    for i in range(24):
        match = ctrl.observe(
            verify_width=4,
            accepted=3,  # full accept of d=3 drafts!
            round_ms=10.0,
            context_tokens=512,
            extra_draft_token=42,
            emitted_token=42,
            record_cost=True,
            now_ms=t_ms,
        )
        assert match is True
        t_ms += 10.0
    assert ctrl.extra_row_labels == 24
    assert ctrl.extra_row_hits == 24
    assert shared.accept.count(True, 3) >= 20  # pos=3 labeled for FREE without verifying M=5!

    # Transition cycle discarding: switching 4 -> 8 does NOT pollute bucket cost.
    s_before, _ = shared.costs.sample_info(0, 8)
    ctrl.observe(
        verify_width=8, accepted=7, round_ms=99.0, context_tokens=512, record_cost=True, now_ms=t_ms
    )
    s_after, _ = shared.costs.sample_info(0, 8)
    assert s_after == s_before
    assert ctrl.transition_cycles_skipped == 1

    # On a second request sharing stats, high acceptance promotes width > 4 immediately (no warmup!).
    shared.costs.record(0, 12, 16.0, after_reject=False, now_ms=t_ms)
    ctrl2 = CausalDepthController(shared, block_size=16, candidates=(4, 6, 8, 12))
    w_pick, _ = ctrl2.choose_width(context_tokens=512, remaining_tokens=200, now_ms=t_ms + 50.0)
    assert w_pick > 4

    # Under low acceptance (with measured costs), controller drops cleanly back down to M=4.
    shared_lo = SharedDepthStats(base_m4_ms=10.0, per_row_ms=2.0)
    ctrl_lo = CausalDepthController(shared_lo, block_size=16, candidates=(4, 6, 8, 12))
    for w_m, c_m in ((6, 14.0), (8, 18.0), (12, 26.0)):
        for _ in range(3):
            shared_lo.costs.record(0, w_m, c_m, after_reject=False, now_ms=t_ms)
    for _ in range(30):
        ctrl_lo.observe(
            verify_width=4, accepted=0, round_ms=10.0, context_tokens=200, record_cost=True, now_ms=t_ms
        )
        t_ms += 10.0
    sc_lo = ctrl_lo.scores(context_tokens=200)
    assert max(sc_lo, key=sc_lo.__getitem__) == 4
    w_lo, is_p_lo = ctrl_lo.choose_width(context_tokens=200, remaining_tokens=200, now_ms=t_ms)
    assert (w_lo, is_p_lo) == (4, False)
    # Even with unmeasured wider widths, once pos=0 is near zero (e.g. 80 rejections), no useless probe fires.
    shared_dead = SharedDepthStats(base_m4_ms=10.0, per_row_ms=2.0)
    ctrl_dead = CausalDepthController(shared_dead, block_size=16, candidates=(4, 6, 8, 12))
    for _ in range(80):
        ctrl_dead.observe(
            verify_width=4, accepted=0, round_ms=10.0, context_tokens=200, record_cost=True, now_ms=t_ms
        )
        t_ms += 10.0
    assert ctrl_dead.choose_width(context_tokens=200, remaining_tokens=200, now_ms=t_ms) == (4, False)
    # Tail cap always selects smallest candidate when remaining <= 4.
    assert ctrl2.choose_width(context_tokens=512, remaining_tokens=3)[0] == 4

    # 2-cycle steady-state probe: transition cycle discarded, second cycle records sample.
    shared_pr = SharedDepthStats(base_m4_ms=10.0, per_row_ms=2.0)
    ctrl_pr = CausalDepthController(shared_pr, block_size=16, candidates=(4, 6))
    for _ in range(20):
        ctrl_pr.observe(
            verify_width=4, accepted=0, round_ms=10.0, context_tokens=256, record_cost=True, now_ms=t_ms
        )
        t_ms += 10.0
    # After 20 rejections, best_w is 4, yet unmeasured M=6 still has >1.5% optimistic gain -> probed!
    p_w1, is_p1 = ctrl_pr.choose_width(context_tokens=256, remaining_tokens=200, now_ms=t_ms)
    assert (p_w1, is_p1) == (6, True)
    ctrl_pr.observe(
        verify_width=p_w1, accepted=1, round_ms=50.0, context_tokens=256, record_cost=True, is_probe=is_p1, now_ms=t_ms
    )
    assert shared_pr.costs.sample_info(0, 6)[0] == 0  # transition cycle discarded!
    t_ms += 10.0
    p_w2, is_p2 = ctrl_pr.choose_width(context_tokens=256, remaining_tokens=200, now_ms=t_ms)
    assert (p_w2, is_p2) == (6, True)
    ctrl_pr.observe(
        verify_width=p_w2, accepted=1, round_ms=11.5, context_tokens=256, record_cost=True, is_probe=is_p2, now_ms=t_ms
    )
    assert shared_pr.costs.sample_info(0, 6)[0] == 1  # steady-state probe sample recorded!
    assert abs(shared_pr.costs.estimate_clean_ms(0, 6) - 11.5) < 1e-6

    summary = ctrl.summary(context_tokens=512)
    assert summary["enabled"] is True
    assert summary["extra_row_labels"] == 24
    assert summary["context_bucket"] == 0


def test_block_draft_round_site_split_defaults_overrides_and_spin_lead(monkeypatch) -> None:
    monkeypatch.setattr(bd_serve_loop, "load_early", lambda: None)
    monkeypatch.setattr(bd_serve_loop._engine_runtime, "_ENGINE", None)
    monkeypatch.delenv(ROUND_SPLIT_ENV, raising=False)
    monkeypatch.delenv("MTPLX_SPIN_LEAD_US", raising=False)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_SPIN_US", raising=False)
    monkeypatch.delenv("MTPLX_NATIVE_ENGINE_FAST_STEP", raising=False)

    assert ROUND_SPLIT_ENV == "MTPLX_BLOCK_DRAFT_ROUND_SPLIT"
    assert DEFAULT_ROUND_SPLIT == 128

    fake_dr = SimpleNamespace(pinned_arrays=lambda: [], live_pinned_arrays=lambda: [])

    # Default split=128 with MTPLX_*={} and empty/whitespace values.
    for val in (None, "", "   "):
        if val is None:
            monkeypatch.delenv(ROUND_SPLIT_ENV, raising=False)
        else:
            monkeypatch.setenv(ROUND_SPLIT_ENV, val)
        assert _resolve_round_split() == 128
        site = _round_site(SimpleNamespace(), fake_dr, is_widened=True)
        assert site._split == 128

    # Valid non-negative env overrides (0 disables splitting; 256 sets 256-launch CBs).
    for raw, expected in (("0", 0), ("128", 128), ("256", 256), (" 64 ", 64)):
        monkeypatch.setenv(ROUND_SPLIT_ENV, raw)
        assert _resolve_round_split() == expected
        site = _round_site(SimpleNamespace(), fake_dr, is_widened=True)
        assert site._split == expected

    # Invalid, negative, or int32-overflowing values fail safe to 128.
    for bad in ("-1", "-128", "abc", "12.5", "none", "nan", "true", "9999999999999"):
        monkeypatch.setenv(ROUND_SPLIT_ENV, bad)
        assert _resolve_round_split() == 128
        site = _round_site(SimpleNamespace(), fake_dr, is_widened=True)
        assert site._split == 128

    # Spin-lead configures once a native engine exists (never creates one eagerly on CPU).
    class _FakeEngine:
        def __init__(self, initial_us: int = 0) -> None:
            self._us = initial_us
            self.calls: list[int] = []

        def spin_lead_us(self) -> int:
            return self._us

        def set_spin_lead_us(self, us: int) -> int:
            self._us = int(us)
            self.calls.append(self._us)
            return self._us

    monkeypatch.delenv(ROUND_SPLIT_ENV, raising=False)
    rt = SimpleNamespace()
    site_cached = _round_site(rt, fake_dr, is_widened=True)
    assert site_cached._engine is None

    eng = _FakeEngine()
    site_cached._engine = eng
    assert _round_site(rt, fake_dr, is_widened=True) is site_cached
    expected_spin = bd_serve_loop._engine_runtime.DEFAULT_QWEN4_SPIN_LEAD_US
    assert eng.spin_lead_us() == expected_spin
    assert eng.calls == [expected_spin]
    assert getattr(eng, "_mtplx_qwen4_spin_configured", False) is True

    # Already-configured engine is a fast no-op on subsequent rounds.
    _ensure_round_spin_lead(site_cached)
    assert eng.calls == [expected_spin]

    # Explicit MTPLX_SPIN_LEAD_US=0 is respected.
    monkeypatch.setenv("MTPLX_SPIN_LEAD_US", "0")
    eng_zero = _FakeEngine(initial_us=expected_spin)
    site_zero = _round_site(SimpleNamespace(), fake_dr, is_widened=True)
    site_zero._engine = eng_zero
    _ensure_round_spin_lead(site_zero)
    assert eng_zero.spin_lead_us() == 0
    assert eng_zero.calls == [0]


# ---------------------------------------------------------------------------
# Stage 3A GPU Verification Hook (invoked explicitly via --gpu-verify)
# ---------------------------------------------------------------------------


def run_gpu_verify() -> dict[str, object]:
    """Run live Metal GPU parity checks on M5+ NAX (Stage 3A coordinator only)."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("GPU verification requires default Metal GPU device")
    results: dict[str, object] = {"nax_available": bool(nax_detect.nax_available())}

    if nvq.nax_verify_enabled():
        errs_q4: dict[str, float] = {}
        errs_a8: dict[str, float] = {}
        k, n = 2048, 8192
        w_f = (mx.random.normal((n, k), key=mx.random.key(11)) * 0.05).astype(mx.bfloat16)
        w4, s4, b4 = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
        w8, s8, b8 = mx.quantize(w_f, group_size=64, bits=8, mode="affine")
        mx.eval(w4, s4, b4, w8, s8, b8)
        for m in (2, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16):
            x = (mx.random.normal((1, m, k), key=mx.random.key(100 + m)) * 0.25).astype(mx.bfloat16)
            got = nvq.nax_q4_matmul(x, w4, s4, b4, group_size=64)
            ref = mx.quantized_matmul(x, w4, s4, b4, transpose=True, group_size=64, bits=4)
            mx.eval(got, ref)
            errs_q4[f"m{m}"] = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
            got8 = nvq.nax_a8_verify_matmul(x, w8, s8, b8, group_size=64, bits=8)
            ref8 = mx.quantized_matmul(x, w8, s8, b8, transpose=True, group_size=64, bits=8)
            mx.eval(got8, ref8)
            errs_a8[f"m{m}_w8"] = float(mx.max(mx.abs(got8.astype(mx.float32) - ref8.astype(mx.float32))).item())
        results["nax_q4_max_err"] = errs_q4
        results["nax_w8a8_max_err"] = errs_a8

    if nax_detect.nax_available():
        moe_errs: dict[str, float] = {}
        for bits in (4, 6, 8):
            for dt in (mx.bfloat16, mx.float16):
                e_cnt, out_c, k_dim, n_tok = 4, 64, 128, 32
                w_f = (mx.random.normal((e_cnt, 2 * out_c, k_dim), key=mx.random.key(bits)) * 0.05).astype(dt)
                wq, sq, bq = mx.quantize(w_f, group_size=64, bits=bits, mode="affine")
                tok = (mx.random.normal((n_tok, 1, k_dim), key=mx.random.key(200 + bits)) * 0.3).astype(dt)
                row_map = mx.arange(n_tok, dtype=mx.uint32)
                idx = (mx.arange(n_tok, dtype=mx.uint32) // (n_tok // e_cnt)).astype(mx.uint32)
                mx.eval(wq, sq, bq, tok, row_map, idx)
                got = pmt.gate_up_a8(
                    tok, row_map, wq, sq, bq, idx, group_size=64, bits=bits, min_rows_override=1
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
                    group_size=64,
                    bits=bits,
                )
                err = float(np.max(np.abs(np.asarray(got.astype(mx.float32)) - ref_np)))
                moe_errs[f"b{bits}_{dt}"] = err
        results["moe_a8_max_err_vs_oracle"] = moe_errs

    # Metal batched_sparse_accept parity vs pure-MLX path.
    rng = np.random.default_rng(7)
    d_n, w_n = 7, 20
    ids = np.tile(np.arange(w_n, dtype=np.int32)[None, :], (d_n + 1, 1))
    pr = rng.uniform(0.01, 1.0, size=(d_n + 1, w_n)).astype(np.float32)
    pr /= pr.sum(axis=-1, keepdims=True)
    qr = rng.uniform(0.01, 1.0, size=(d_n, w_n)).astype(np.float32)
    qr /= qr.sum(axis=-1, keepdims=True)
    d_ids = mx.array(rng.integers(0, w_n, size=(d_n,), dtype=np.int32))
    ua = mx.array(rng.random(d_n).astype(np.float32))
    us = mx.array(rng.random(1).astype(np.float32))
    dm, am = batched_stochastic_accept(
        d_ids, mx.array(ids[:d_n]), mx.array(qr), mx.array(ids), mx.array(pr), ua, us, use_metal=True
    )
    dc, ac = batched_stochastic_accept(
        d_ids, mx.array(ids[:d_n]), mx.array(qr), mx.array(ids), mx.array(pr), ua, us, use_metal=False
    )
    mx.eval(dm, am, dc, ac)
    assert dm.tolist() == dc.tolist(), (dm.tolist(), dc.tolist())
    results["batched_sparse_accept_match"] = True
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-verify", action="store_true", help="Run live Metal GPU parity checks")
    ns = parser.parse_args()
    if ns.gpu_verify:
        print(json.dumps(run_gpu_verify(), indent=2))
        sys.exit(0)
    raise SystemExit(pytest.main(["-rs", __file__]))
