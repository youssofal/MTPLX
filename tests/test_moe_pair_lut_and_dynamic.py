# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU parity tests for B1 pair-LUT / hoisted loads and B2 dynamic work-stealing MoE."""

from __future__ import annotations

import base64
from pathlib import Path
import re
import subprocess
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mtplx import nax_detect
from mtplx.kernels import moe_grouped_verify as _mgv
from mtplx.kernels import moe_staged_nax as _snax
from mtplx.kernels.nax_verify_qmm import smode_nax_verify_scope
from tests.metal_source import module_source

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _REPO_ROOT / "mtplx" / "kernels" / "moe_staged_nax.py"
_THIS_PATH = Path(__file__).resolve()


def _compile_metal(source: str, std: str) -> tuple[int, str]:
    proc = subprocess.run(
        [
            "xcrun",
            "-sdk",
            "macosx",
            "metal",
            f"-std={std}",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-x",
            "metal",
            "-c",
            "-",
            "-o",
            "/dev/null",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=30.0,
        check=False,
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _build_csr(
    expert_ids: np.ndarray, *, reverse_within_expert: bool = False, inject_empty_hole: bool = False
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    m, tk = expert_ids.shape
    pairs = m * tk
    buckets: dict[int, list[int]] = {}
    for p_idx, eid in enumerate(expert_ids.reshape(pairs).tolist()):
        buckets.setdefault(int(eid), []).append(p_idx)
    uniq = sorted(buckets.keys())
    u_arr = np.zeros((pairs,), dtype=np.uint32)
    off_arr = np.zeros((pairs + 1,), dtype=np.uint32)
    pidx_arr = np.zeros((pairs,), dtype=np.uint32)
    cur = 0
    g_out = 0
    for idx, eid in enumerate(uniq):
        if inject_empty_hole and idx == 1 and len(uniq) + 1 <= pairs:
            u_arr[g_out] = np.uint32(0)
            off_arr[g_out] = np.uint32(cur)
            g_out += 1
        u_arr[g_out] = np.uint32(eid)
        off_arr[g_out] = np.uint32(cur)
        ps = list(reversed(buckets[eid])) if reverse_within_expert else buckets[eid]
        for p in ps:
            pidx_arr[cur] = np.uint32(p)
            cur += 1
        g_out += 1
    for g in range(g_out, pairs + 1):
        off_arr[g] = np.uint32(cur)
    return (
        mx.array(u_arr, dtype=mx.uint32),
        mx.array(off_arr, dtype=mx.uint32),
        mx.array(pidx_arr, dtype=mx.uint32),
        mx.array(np.array([g_out], dtype=np.uint32), dtype=mx.uint32),
    )


def _pack_lm4(rng: np.random.Generator, e: int, n: int, k: int, sc_dt: Any) -> tuple[mx.array, mx.array]:
    w = rng.integers(0, 1 << 32, size=(e, n, k // 8), dtype=np.uint32)
    s = rng.uniform(0.02, 0.22, size=(e, n, k // 32)).astype(np.float32)
    return mx.array(w, dtype=mx.uint32), mx.array(s).astype(sc_dt)


def _pack_affine(
    rng: np.random.Generator, e: int, n: int, k: int, *, bits: int, gs: int, sc_dt: Any
) -> tuple[mx.array, mx.array, mx.array]:
    w = rng.integers(0, 1 << 32, size=(e, n, (k * bits) // 32), dtype=np.uint32)
    s_hi = 0.02 if bits == 8 else 0.15
    s = rng.uniform(0.002, s_hi, size=(e, n, k // gs)).astype(np.float32)
    b = -s * float((1 << (bits - 1)) - 0.5)
    return mx.array(w, dtype=mx.uint32), mx.array(s).astype(sc_dt), mx.array(b).astype(sc_dt)


def _dequant_lm4_f32(w_u32: mx.array, scales: mx.array) -> np.ndarray:
    lut = np.array(_snax.LM4_LUT16_EXACT, dtype=np.float16).astype(np.float32)
    w = np.array(w_u32, dtype=np.uint32)
    nibs = np.stack([(w >> (4 * i)) & 15 for i in range(8)], axis=-1)
    vals = lut[nibs].reshape(*w.shape[:-1], w.shape[-1] * 8)
    sc = np.array(scales.astype(mx.float16).astype(mx.float32))
    ng = sc.shape[-1]
    return (vals.reshape(*w.shape[:-1], ng, 32) * sc[..., None]).reshape(*vals.shape)


def _dequant_affine_f32(w_u32: mx.array, scales: mx.array, biases: mx.array, *, bits: int, gs: int) -> np.ndarray:
    w = np.array(w_u32, dtype=np.uint32)
    per = 32 // bits
    mask = (1 << bits) - 1
    qs = np.stack([(w >> (bits * i)) & mask for i in range(per)], axis=-1).astype(np.float32)
    qs = qs.reshape(*w.shape[:-1], w.shape[-1] * per)
    sc = np.array(scales.astype(mx.float32))
    bi = np.array(biases.astype(mx.float32))
    ng = sc.shape[-1]
    return (qs.reshape(*w.shape[:-1], ng, gs) * sc[..., None] + bi[..., None]).reshape(*qs.shape)


def _silu_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return np.where(x64 < -88.0, 0.0, x64 / (1.0 + np.exp(-np.clip(x64, -88.0, 88.0))))


def _fwht32_f32(x: np.ndarray, signs: np.ndarray | None = None) -> np.ndarray:
    y = x.astype(np.float32).copy()
    if signs is not None:
        y *= signs.astype(np.float32)
    lead = y.shape[:-1]
    k = y.shape[-1]
    y = y.reshape(*lead, k // 32, 32)
    stride = 1
    while stride < 32:
        y = y.reshape(*lead, k // 32, 32 // (2 * stride), 2, stride)
        l_part = y[..., 0, :]
        r_part = y[..., 1, :]
        y = np.stack([l_part + r_part, l_part - r_part], axis=-2).reshape(*lead, k // 32, 32)
        stride *= 2
    return (y.reshape(*lead, k) * (1.0 / np.sqrt(32.0))).astype(np.float32)


def _logit_kl_f64(ref: np.ndarray, cand: np.ndarray, proj: np.ndarray) -> float:
    """Mean row-wise KL(softmax(ref @ proj) || softmax(cand @ proj)) in float64 nats."""

    r_flat = ref.reshape(-1, proj.shape[0]).astype(np.float64)
    c_flat = cand.reshape(-1, proj.shape[0]).astype(np.float64)
    rms = np.maximum(np.sqrt(np.mean(r_flat * r_flat, axis=-1, keepdims=True)), 1e-6)
    lr = (r_flat / rms) @ proj
    lc = (c_flat / rms) @ proj
    lr -= lr.max(axis=-1, keepdims=True)
    lc -= lc.max(axis=-1, keepdims=True)
    lr -= np.log(np.exp(lr).sum(axis=-1, keepdims=True))
    lc -= np.log(np.exp(lc).sum(axis=-1, keepdims=True))
    p = np.exp(lr)
    return float(np.mean(np.sum(p * (lr - lc), axis=-1)))


# ---------------------------------------------------------------------------
# Offline CPU contract, pair-LUT math, Metal 3.1/4.0 compile & hygiene tests
# ---------------------------------------------------------------------------


def test_pair_lut_exact_bit_patterns_and_tg_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _snax.LM4_PAIR_LUT_BYTES == 1024
    assert _snax.DOWN_FUSED_SLOT_MAX_PAIRS == 128
    assert _snax.MOE_THREADS == 128 <= _snax.MAX_M1_THREADS == 704

    lut16 = np.array(_snax.LM4_LUT16_EXACT, dtype=np.float16)
    lut16_bits = lut16.view(np.uint16)
    pair_table = np.empty((256, 2), dtype=np.float16)
    for b in range(256):
        pair_table[b, 0] = lut16[b & 0xF]
        pair_table[b, 1] = lut16[b >> 4]
    pair_bits = pair_table.view(np.uint16)
    for b in range(256):
        assert pair_bits[b, 0] == lut16_bits[b & 0xF]
        assert pair_bits[b, 1] == lut16_bits[b >> 4]

    # Exact total SRAM including pair LUT + dynamic slot_acc / LPT snake metadata stays <= 18 KiB.
    for m4 in (False, True):
        assert _snax.tg_memory_bytes("gate_up_glu", metal4=m4, mode="lut4_lm") <= _snax.MAX_TG_BYTES
        assert _snax.tg_memory_bytes("down", metal4=m4, mode="lut4_lm") <= _snax.MAX_TG_BYTES
        for r in range(_snax.MIN_ROWS, _snax.DOWN_FUSED_MAX_ROWS + 1):
            for tk in (1, 4, 8, 16):
                if r * tk > _snax.DOWN_FUSED_MAX_PAIRS:
                    continue
                for mode in ("lut4_lm", "affine"):
                    tb = _snax.tg_memory_bytes("down_fused", metal4=m4, rows=r, mode=mode, top_k=tk)
                    assert tb <= _snax.MAX_TG_BYTES, f"exceeded 18 KiB: m4={m4} r={r} tk={tk} {mode} -> {tb}"

    # Verify M=16, K=8 fits slot_acc (8192 + 8192 + 1024 + 128 + 8 = 17544 <= 18432).
    assert _snax.tg_memory_bytes("down_fused", metal4=True, rows=16, mode="lut4_lm", top_k=8) == 17544
    # Verify M=8, K=8 fits slot_acc (8192 + 4096 + 1024 + 64 + 8 = 13384 <= 18432).
    assert _snax.tg_memory_bytes("down_fused", metal4=True, rows=8, mode="lut4_lm", top_k=8) == 13384

    # NAX fallback guard disables staged NAX on non-Apple10 GPUs.
    monkeypatch.setenv(nax_detect.FORCE_FALLBACK_ENV, "1")
    assert _snax.available() is False
    assert _snax.enabled(smode=True) is False


@pytest.mark.parametrize("std", ["metal3.1", "metal4.0"])
@pytest.mark.parametrize(
    "label,src,expect_pair_lut,expect_slot,expect_span",
    [
        (
            "gu_m8_lm4_bf16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, rows=8, mode="lut4_lm", bits=4, group_size=32,
                x_dtype=mx.bfloat16, out_h32=True, has_out_h32_signs=True, use_indirect=True,
            ),
            True, False, False,
        ),
        (
            "gu_m12_lm4_fp16",
            _snax.standalone_gate_up_glu_metal(
                2048, 512, 8, rows=12, mode="lut4_lm", bits=4, group_size=32,
                x_dtype=mx.float16, out_h32=True, has_out_h32_signs=True,
            ),
            True, False, True,
        ),
        (
            "gu_m16_aff8_bf16",
            _snax.standalone_gate_up_glu_metal(
                2560, 640, 8, rows=16, mode="affine", bits=8, group_size=64,
                x_dtype=mx.bfloat16,
            ),
            False, False, True,
        ),
        (
            "dn_m8_lm4_fp16",
            _snax.standalone_down_metal(
                2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, out_dtype=mx.float32, use_indirect=True,
            ),
            True, False, False,
        ),
        (
            "dnf_m6_lm4_bf16_k8",
            _snax.standalone_down_fused_metal(
                6, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, out_dtype=mx.bfloat16,
            ),
            True, True, False,
        ),
        (
            "dnf_m8_lm4_fp16_k8",
            _snax.standalone_down_fused_metal(
                8, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, score_dtype=mx.float16, out_dtype=mx.float16,
                shared_y_dtype=mx.float16,
            ),
            True, True, False,
        ),
        (
            "dnf_m16_lm4_bf16_k8_slot",
            _snax.standalone_down_fused_metal(
                16, 2048, 512, 8, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, out_dtype=mx.bfloat16,
            ),
            True, True, False,
        ),
        (
            "dnf_m16_lm4_bf16_k16_lpt",
            _snax.standalone_down_fused_metal(
                16, 2048, 512, 16, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, out_dtype=mx.bfloat16,
            ),
            True, False, False,
        ),
        (
            "dnf_m8_aff8_bf16_k8",
            _snax.standalone_down_fused_metal(
                8, 2560, 640, 8, mode="affine", bits=8, group_size=64,
                h_dtype=mx.bfloat16, out_dtype=mx.bfloat16,
            ),
            False, True, False,
        ),
        (
            "dnf_m6_lm4_tail_k192_tk1",
            _snax.standalone_down_fused_metal(
                6, 128, 192, 1, mode="lut4_lm", bits=4, group_size=32,
                h_dtype=mx.float16, out_dtype=mx.float16, score_dtype=mx.float16,
                shared_y_dtype=None, has_residual=False,
            ),
            True, True, False,
        ),
    ],
)
def test_offline_metal31_and_40_compile_and_structure(
    std: str, label: str, src: str, expect_pair_lut: bool, expect_slot: bool, expect_span: bool
) -> None:
    rc, diag = _compile_metal(src, std)
    assert rc == 0, f"{label} ({std}) compile failed:\n{diag}"
    assert ("lm4_pair_lut[256]" in src) == expect_pair_lut
    if expect_pair_lut:
        assert "mtplx_init_lm4_pair_lut(" in src
        assert "as_type<uchar4>(" in src
    if label.startswith("dnf_"):
        assert "mtplx_bucket_sort_desc_sg0(" in src
        assert ("atomic_fetch_add_explicit(&work_cursor" in src) == expect_slot
        assert ("slot_acc[" in src) == expect_slot
        assert ("out_acc[" in src) != expect_slot
    if label.startswith("gu_"):
        assert ("r_span <= 8u" in src) == expect_span


def test_source_hygiene_no_rival_names_or_em_dash() -> None:
    forbidden = [
        base64.b64decode(t).decode("ascii")
        for t in (
            "bWx4LXNlcnZl", "bWx4X3NlcnZl", "b21seA==", "c3BsYXNo",
            "dXp1", "bWx4ZmFzdA==", "bGxhbWEuY3Bw", "dmxseA==",
        )
    ]
    for path in (_MODULE_PATH, _THIS_PATH):
        txt = module_source(path)
        assert "\u2014" not in txt, f"em dash found in {path.name}"
        low = txt.lower()
        for tok in forbidden:
            assert re.search(rf"\b{re.escape(tok)}\b", low) is None, f"forbidden token in {path.name}"
        assert ("thermal" + "forge") not in low


# ---------------------------------------------------------------------------
# GPU correctness, adversarial straggler, narrow-span, determinism & KL tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_gpu_pair_lut_and_dynamic_work_stealing_parity_and_kl() -> None:
    assert mx.metal.is_available(), "Metal GPU required"
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(202612089)
        h_dim, i_dim, e_cnt, tk, hc = 256, 256, 32, 8, 4
        proj_h = (rng.standard_normal((h_dim, 128)) / np.sqrt(h_dim)).astype(np.float64)
        proj_i = (rng.standard_normal((i_dim, 128)) / np.sqrt(i_dim)).astype(np.float64)

        for dt in (mx.bfloat16, mx.float16):
            gu_w, gu_s = _pack_lm4(rng, e_cnt, 2 * i_dim, h_dim, dt)
            dn4_w, dn4_s = _pack_lm4(rng, e_cnt, h_dim, i_dim, dt)
            dn8_w, dn8_s, dn8_b = _pack_affine(rng, e_cnt, h_dim, i_dim, bits=8, gs=64, sc_dt=dt)
            signs_i = mx.array(rng.choice(np.array([-1, 1], dtype=np.int8), size=(i_dim,)), dtype=mx.int8)
            gu_f32 = _dequant_lm4_f32(gu_w, gu_s)
            dn4_f32 = _dequant_lm4_f32(dn4_w, dn4_s)
            dn8_f32 = _dequant_affine_f32(dn8_w, dn8_s, dn8_b, bits=8, gs=64)
            signs_np = np.array(signs_i)

            for m in (4, 6, 8, 12, 16):
                # Zipf/coding routing covering cnt=1..min(m, 8) + adversarial all-g%4==0 heavy experts at m=8.
                pool = rng.choice(e_cnt, size=min(e_cnt, max(tk + 4, m * 2 + 6)), replace=False)
                ranks = np.arange(1, len(pool) + 1, dtype=np.float64)
                probs = 1.0 / np.power(ranks, 0.85)
                probs /= probs.sum()
                eids = np.array([rng.choice(pool, size=tk, replace=False, p=probs) for _ in range(m)], dtype=np.int32)
                if m == 8:
                    # Force experts 0 and 4 (both land at g%4==0 when 1,2,3 are present) to have cnt=8 & cnt=6.
                    for r in range(8):
                        if 0 not in eids[r]:
                            eids[r, 0] = 0
                    for r in range(6):
                        if 4 not in eids[r]:
                            eids[r, 1] = 4
                ue, po, pi, nu = _build_csr(
                    eids,
                    reverse_within_expert=(m in (12, 16)),
                    inject_empty_hole=(m == 6),
                )
                xr_np = (rng.standard_normal((m, h_dim)) * 0.35).astype(np.float32)
                xr_f16 = mx.array(xr_np).astype(mx.float16)
                xr_dt = mx.array(xr_np).astype(dt)
                sc_np = rng.uniform(0.05, 0.30, size=(m, tk)).astype(np.float32)
                sc_np /= sc_np.sum(axis=-1, keepdims=True)
                scores = mx.array(sc_np, dtype=dt)
                sy = mx.array((rng.standard_normal((m, h_dim)) * 0.2).astype(np.float32)).astype(dt)
                hy = mx.array((rng.standard_normal((1, m, hc * h_dim)) * 0.2).astype(np.float32)).astype(dt)
                inj = mx.array((rng.standard_normal((1, m, hc)) * 0.5).astype(np.float32)).astype(dt)

                # 1. GateUp + SwiGLU + inline out_h32 vs exact FP32 reference.
                hg_got = _snax.moe_staged_nax_gate_up_glu(
                    xr_f16, _mgv.one_expert_view(gu_w), _mgv.one_expert_view(gu_s), None,
                    ue, po, pi, nu, top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
                    out_h32=True, out_h32_signs=signs_i, out_dtype=mx.float16,
                )
                # 2. Dynamic work-stealing down_fused (lut4_lm) vs exact FP32 reference + 5x determinism.
                df_runs = [
                    _snax.moe_staged_nax_down_fused(
                        hg_got,
                        _mgv.one_expert_view(dn4_w) if i == 0 else dn4_w,
                        _mgv.one_expert_view(dn4_s) if i == 0 else dn4_s,
                        None, ue, po, pi, nu, scores,
                        shared_y=sy, hyper=hy, inject=inj,
                        rows=m, top_k=tk, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32, out_dtype=dt,
                    )
                    for i in range(5)
                ]
                # 3. Indirect down (lut4_lm FP32) + reduce parity.
                db4 = _snax.moe_staged_nax_down(
                    hg_got, dn4_w, dn4_s, None, ue, po, pi, nu, scores,
                    rows=m, top_k=tk, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32,
                    out_dtype=mx.float32, accumulate="grouped_buf",
                )
                red4 = _mgv.reduce_precomputed_shared_residual(db4, scores, sy, hy, inj, out_dtype=dt)
                # 4. Dynamic work-stealing down_fused (mix8: aff8/g64 down) + FP32 down_buf parity.
                hg_dt = hg_got.astype(dt)
                df8 = _snax.moe_staged_nax_down_fused(
                    hg_dt, _mgv.one_expert_view(dn8_w), _mgv.one_expert_view(dn8_s), _mgv.one_expert_view(dn8_b),
                    ue, po, pi, nu, scores,
                    shared_y=sy, hyper=hy, inject=inj,
                    rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64, out_dtype=dt,
                )
                db8 = _snax.moe_staged_nax_down(
                    hg_dt, dn8_w, dn8_s, dn8_b, ue, po, pi, nu, scores,
                    rows=m, top_k=tk, hidden=h_dim, mode="affine", bits=8, group_size=64,
                    out_dtype=mx.float32, accumulate="grouped_buf",
                )
                red8 = _mgv.reduce_precomputed_shared_residual(db8, scores, sy, hy, inj, out_dtype=dt)
                mx.eval(hg_got, *df_runs, red4, df8, red8)

                # Exact run-to-run & [:1] view bit determinism under dynamic work-stealing.
                b0 = np.array(mx.view(df_runs[0], mx.uint16))
                for i in range(1, 5):
                    assert np.array_equal(b0, np.array(mx.view(df_runs[i], mx.uint16))), (
                        f"down_fused non-deterministic at m={m} dt={dt} run={i}"
                    )

                # Build exact FP32 GateUp reference using the CSR order.
                xr_in = np.array(xr_f16.astype(mx.float32))
                po_np = np.array(po); pi_np = np.array(pi); ue_np = np.array(ue); nu_v = int(np.array(nu)[0])
                hg_ref = np.zeros((m * tk, i_dim), dtype=np.float32)
                for g in range(nu_v):
                    beg, end = int(po_np[g]), int(po_np[g + 1])
                    if beg == end:
                        continue
                    eid = int(ue_np[g])
                    wg = gu_f32[eid, :i_dim, :]
                    wu = gu_f32[eid, i_dim:, :]
                    for pos in range(beg, end):
                        r = int(pi_np[pos]) // tk
                        gv = xr_in[r] @ wg.T
                        uv = xr_in[r] @ wu.T
                        hg_ref[pos] = _fwht32_f32((_silu_f64(gv) * uv).astype(np.float32), signs_np)

                hg_got_np = np.array(hg_got.astype(mx.float32))
                assert float(np.max(np.abs(hg_got_np - hg_ref))) < 0.03
                assert _logit_kl_f64(hg_ref, hg_got_np, proj_i) < 1e-5

                # Exact FP32 Down + combine + shared + HC residual reference.
                hg_in = hg_got_np
                sc_f32 = np.array(scores.astype(mx.float32)).reshape(m * tk)
                acc4 = np.zeros((m, h_dim), dtype=np.float32)
                acc8 = np.zeros((m, h_dim), dtype=np.float32)
                hg_dt_np = np.array(hg_dt.astype(mx.float32))
                for g in range(nu_v):
                    beg, end = int(po_np[g]), int(po_np[g + 1])
                    if beg == end:
                        continue
                    eid = int(ue_np[g])
                    for pos in range(beg, end):
                        p = int(pi_np[pos]); r = p // tk
                        acc4[r] += sc_f32[p] * (hg_in[pos] @ dn4_f32[eid].T)
                        acc8[r] += sc_f32[p] * (hg_dt_np[pos] @ dn8_f32[eid].T)
                sy_np = np.array(sy.astype(mx.float32))
                hy_np = np.array(hy.astype(mx.float32)).reshape(m, hc, h_dim)
                inj_np = np.array(inj.astype(mx.float32)).reshape(m, hc, 1)
                ref4 = hy_np + (acc4 + sy_np)[:, None, :] * inj_np
                ref8 = hy_np + (acc8 + sy_np)[:, None, :] * inj_np
                got4_np = np.array(df_runs[0].astype(mx.float32)).reshape(m, hc, h_dim)
                red4_np = np.array(red4.astype(mx.float32)).reshape(m, hc, h_dim)
                got8_np = np.array(df8.astype(mx.float32)).reshape(m, hc, h_dim)
                red8_np = np.array(red8.astype(mx.float32)).reshape(m, hc, h_dim)

                eps = (2.0 ** -7) if dt == mx.bfloat16 else (2.0 ** -10)
                tol4 = max(0.025 if dt == mx.bfloat16 else 0.008, 1.5 * eps * float(np.max(np.abs(ref4))))
                tol8 = max(0.025 if dt == mx.bfloat16 else 0.008, 1.5 * eps * float(np.max(np.abs(ref8))))
                d4_red = float(np.max(np.abs(got4_np - red4_np)))
                d8_red = float(np.max(np.abs(got8_np - red8_np)))
                ulp4 = eps * max(1.0, float(np.max(np.abs(ref4))))
                ulp8 = eps * max(1.0, float(np.max(np.abs(ref8))))
                assert float(np.max(np.abs(got4_np - ref4))) < tol4
                assert d4_red <= ulp4, f"lm4 down_fused vs down_f32+reduce: {d4_red} > 1 ULP ({ulp4}) dt={dt} m={m}"
                assert _logit_kl_f64(ref4, got4_np, proj_h) < 1e-5
                assert float(np.max(np.abs(got8_np - ref8))) < tol8
                assert d8_red <= ulp8, f"aff8 down_fused vs down_f32+reduce: {d8_red} > 1 ULP ({ulp8}) dt={dt} m={m}"
                rel8 = float(np.linalg.norm(got8_np - ref8) / max(np.linalg.norm(ref8), 1e-6))
                assert rel8 < (0.006 if dt == mx.bfloat16 else 0.0015)
                assert _logit_kl_f64(ref8, got8_np, proj_h) < 1e-5

                # Also test GateUp with native dt (BF16 x_rot -> dv_b16_tg_f16_f32 path).
                if dt == mx.bfloat16 and m in (8, 12):
                    hg_bf = _snax.moe_staged_nax_gate_up_glu(
                        xr_dt, gu_w, gu_s, None, ue, po, pi, nu,
                        top_k=tk, inter=i_dim, mode="lut4_lm", bits=4, group_size=32,
                        out_h32=False, out_dtype=mx.bfloat16,
                    )
                    mx.eval(hg_bf)
                    assert np.all(np.isfinite(np.array(hg_bf.astype(mx.float32))))
    finally:
        mx.set_default_device(prev)


@pytest.mark.gpu
def test_gpu_edge_cases_narrow_span_lpt256_duplicates_and_clamp() -> None:
    """Verify M=16 narrow-vs-wide row span, pairs=256 LPT snake, duplicate experts, nu>pairs clamp, M=1 forward."""

    assert mx.metal.is_available(), "Metal GPU required"
    prev = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        rng = np.random.default_rng(202612090)
        h_dim, i_dim, e_cnt = 128, 128, 32

        # 1. M=16 GateUp: expert 0 hits contiguous rows [4,6,8,11] (r_span=8 -> narrow <8u> tile),
        #    expert 1 hits rows [0,5,15] (r_span=16 -> full <16u> tile), unsorted pair_indices!
        m, tk = 16, 4
        eids = np.full((m, tk), 2, dtype=np.int32)
        for r in range(m):
            eids[r] = np.array([2 + (r % 5), 8 + (r % 5), 14 + (r % 5), 20 + (r % 5)], dtype=np.int32)
        for r in (4, 6, 8, 11):
            eids[r, 0] = 0
        for r in (0, 5, 15):
            eids[r, 1] = 1
        ue, po, pi, nu = _build_csr(eids, reverse_within_expert=True)
        gw, gs = _pack_lm4(rng, e_cnt, 2 * i_dim, h_dim, mx.float16)
        xr = mx.array((rng.standard_normal((m, h_dim)) * 0.3).astype(np.float32)).astype(mx.float16)
        got_span = _snax.moe_staged_nax_gate_up_glu(
            xr, gw, gs, None, ue, po, pi, nu, top_k=tk, inter=i_dim,
            mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.float16,
        )
        got_col = _snax.moe_staged_nax_gate_up_glu(
            xr, gw, gs, None, ue, po, pi, nu, top_k=tk, inter=i_dim,
            mode="lut4_lm", bits=4, group_size=32, column_max_rows=16, out_dtype=mx.float16,
        )
        mx.eval(got_span, got_col)
        assert float(np.max(np.abs(np.array(got_span.astype(mx.float32)) - np.array(got_col.astype(mx.float32))))) < 0.01

        # 2. pairs=256 (M=16, K=16 > DOWN_FUSED_SLOT_MAX_PAIRS) exercises LPT snake out_acc path.
        eids_256 = np.array([rng.choice(e_cnt, size=16, replace=False) for _ in range(16)], dtype=np.int32)
        ue2, po2, pi2, nu2 = _build_csr(eids_256)
        dw, ds = _pack_lm4(rng, e_cnt, h_dim, i_dim, mx.float16)
        hg2 = mx.array((rng.standard_normal((256, i_dim)) * 0.2).astype(np.float32)).astype(mx.float16)
        sc2 = mx.array(np.full((16, 16), 1.0 / 16.0, dtype=np.float32), dtype=mx.bfloat16)
        got_lpt1 = _snax.moe_staged_nax_down_fused(
            hg2, dw, ds, None, ue2, po2, pi2, nu2, sc2,
            rows=16, top_k=16, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.bfloat16,
        )
        got_lpt2 = _snax.moe_staged_nax_down_fused(
            hg2, dw, ds, None, ue2, po2, pi2, nu2, sc2,
            rows=16, top_k=16, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.bfloat16,
        )
        db2 = _snax.moe_staged_nax_down(
            hg2, dw, ds, None, ue2, po2, pi2, nu2, sc2,
            rows=16, top_k=16, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.float32,
        )
        ref_lpt = _mgv.reduce_precomputed_shared_residual(db2, sc2, out_dtype=mx.bfloat16)
        mx.eval(got_lpt1, got_lpt2, ref_lpt)
        assert np.array_equal(np.array(mx.view(got_lpt1, mx.uint16)), np.array(mx.view(got_lpt2, mx.uint16)))
        assert float(np.max(np.abs(np.array(got_lpt1.astype(mx.float32)) - np.array(ref_lpt.astype(mx.float32))))) < 0.02

        # 3. Same-row duplicate experts in slot_acc path (M=6, K=4 => P=24 <= 128) + bit determinism.
        eids_dup = np.array([[3, 3, 3, 7]] * 6, dtype=np.int32)
        ued, pod, pid, nud = _build_csr(eids_dup)
        hgd = mx.array((rng.standard_normal((24, i_dim)) * 0.25).astype(np.float32)).astype(mx.float16)
        scd = mx.array(rng.uniform(0.1, 0.4, size=(6, 4)).astype(np.float32), dtype=mx.float16)
        got_dup = _snax.moe_staged_nax_down_fused(
            hgd, dw, ds, None, ued, pod, pid, nud, scd,
            rows=6, top_k=4, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.float16,
        )
        dbd = _snax.moe_staged_nax_down(
            hgd, dw, ds, None, ued, pod, pid, nud, scd,
            rows=6, top_k=4, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.float32,
        )
        ref_dup = _mgv.reduce_precomputed_shared_residual(dbd, scd, out_dtype=mx.float16)
        mx.eval(got_dup, ref_dup)
        assert float(np.max(np.abs(np.array(got_dup.astype(mx.float32)) - np.array(ref_dup.astype(mx.float32))))) < 0.005

        # 4. num_unique > pairs clamp safety (must not read/write OOB work_order).
        nu_huge = mx.array([999], dtype=mx.uint32)
        got_clamp = _snax.moe_staged_nax_down_fused(
            hgd, dw, ds, None, ued, pod, pid, nu_huge, scd,
            rows=6, top_k=4, hidden=h_dim, mode="lut4_lm", bits=4, group_size=32, out_dtype=mx.float16,
        )
        mx.eval(got_clamp)
        assert np.array_equal(np.array(mx.view(got_clamp, mx.uint16)), np.array(mx.view(got_dup, mx.uint16)))

        # 5. M=1 stays cleanly below MIN_ROWS without raising or engaging NAX, and FP16 x_rot clamps +-65504.
        assert _snax.serves(
            1, 2048, 512, 8, routed_mode="lut4_lm", routed_bits=4, routed_group=32,
            down_mode="lut4_lm", down_bits=4, down_group=32, dtype=mx.bfloat16,
        ) is False
        big = np.full((2, 64), 20000.0, dtype=np.float32)
        big[1, :32] = -20000.0
        big[0, 32] = np.nan
        rot_out = _snax.fwht32_prerotate_rows(mx.array(big, dtype=mx.bfloat16), out_dtype=mx.float16)
        mx.eval(rot_out)
        rot_np = np.array(rot_out.astype(mx.float32))
        assert rot_np[0, 0] == 65504.0 and rot_np[1, 0] == -65504.0
        assert np.all(np.isnan(rot_np[0, 32:64]))

        # 6. End-to-end M=1,4,6,8,12,16 via moe_grouped_verify.forward sanity check (smode on).
        from tests.test_moe_staged_nax import _make_tiny_moe_block
        blk = _make_tiny_moe_block(
            rng, hidden=128, inter=128, shared_inter=64, num_experts=16, top_k=4,
            routed_mode="lut4_lm", routed_bits=4, routed_group=32,
            down_mode="lut4_lm", down_bits=4, down_group=32, dtype=mx.bfloat16,
        )
        rep = _mgv.install([blk], rows=(1, 4, 6, 8, 12, 16), down_mode="auto")
        assert rep["bound"] == 1
        for m_chk in (1, 4, 6, 8, 12, 16):
            x_in = mx.array((rng.standard_normal((1, m_chk, 128)) * 0.3).astype(np.float32)).astype(mx.bfloat16)
            with smode_nax_verify_scope(True):
                y_auto = _mgv.forward(blk, x_in, down_mode="auto")
            y_fused = _mgv.forward(blk, x_in, down_mode="fused")
            mx.eval(y_auto, y_fused)
            assert float(np.max(np.abs(np.array(y_auto.astype(mx.float32)) - np.array(y_fused.astype(mx.float32))))) < 0.05
    finally:
        mx.set_default_device(prev)
