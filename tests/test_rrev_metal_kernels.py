# Copyright 2026 MTPLX Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-only and offline Metal-compile regression tests for R-REV-4 kernel fixes.

Covers all 12 P0/P1 findings without loading GPU models or calling live ThermalForge:
  1. Persistent MoE pipeline forward-progress & residency gate (deadlock guard).
  2. Persistent MoE per-dispatch zeroed sync buffers (no cross-dispatch race).
  3. Class A QSA rows_attend proof-to-serving parity & split-K BF16 dot rounding.
  4. mHC Q8 shortcut honors _PROBING and requires installed context/width proof.
  5. Pre-quantized Q8 mHC refuses silent re-quantization of dense block_inject_weight.
  6. Pending Q8 mHC matches two-step 16-bit rounding between stored & normalized residual.
  7. S-Mode prefill one-expert view binding rejects strided slices & stale weakrefs.
  8. S-Mode QsaRot8Mirror syncs incrementally on tensor-valued logical_blocks growth.
  9. S-Mode rotated INT8 uses build_smode_profile and logs loud decline warnings.
 10. Single-pass QSA verify token_lists bounds partial causal tail by min(qpos+1, logical_kv_len).
 11. Sampled DFlash2 depth controller disables biased +1 token-equality labels.
 12. Fixed-cache and compiled MTP selectors apply the 8,192-token draft window past 131,072.
"""

from __future__ import annotations

import gc
import inspect
import logging
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import numpy as np
import pytest

from mtplx.block_draft.depth import (
    CausalDepthController,
    SharedDepthStats,
    get_shared_depth_stats,
)
from mtplx.engine.contracts import ComputeMode
from mtplx.kernels import (
    hc_verify_read,
    hc_verify_read_q8,
    moe_persistent_m27 as m27,
    prefill_moe_tiles as pmt,
    qsa_nax_split_verify as qsv,
    qsa_rows_attend as qra,
    qsa_verify_select as qvs,
    v3_qsa_index as qsa_v3,
)
from mtplx.models import qwen4_exp as q4

ROOT = Path(__file__).resolve().parents[1]

_EDITED_SOURCE_FILES = (
    "mtplx/kernels/moe_persistent_m27.py",
    "mtplx/kernels/qsa_rows_attend.py",
    "mtplx/kernels/qsa_nax_split_verify.py",
    "mtplx/kernels/hc_verify_read.py",
    "mtplx/kernels/hc_verify_read_q8.py",
    "mtplx/kernels/prefill_moe_tiles.py",
    "mtplx/kernels/v3_qsa_index.py",
    "mtplx/kernels/qsa_verify_select.py",
    "mtplx/block_draft/depth.py",
    "mtplx/models/qwen4_exp.py",
    "tests/test_rrev_metal_kernels.py",
)

# Split tokens so literal source scans remain clean-room compliant.
_DISALLOWED_NAME_PARTS = (
    ("mlx", "-", "serve"),
    ("mlx", "_", "serve"),
    ("o", "mlx"),
    ("spl", "ash"),
    ("u", "zu"),
    ("mir", "ai"),
    ("mlx", "fast"),
)


@pytest.fixture(autouse=True)
def _cpu_device_and_clean_state(monkeypatch: pytest.MonkeyPatch):
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("MTPLX_THERMALFORGE_FORBID_LIVE", "1")
    for var in (
        m27.PERSISTENT_ENV,
        m27.PERSISTENT_EMULATED_ENV,
        hc_verify_read_q8.ENV_OPT_IN,
        pmt.ENV_ONE_EXPERT_VIEW,
        "MTL_SHADER_VALIDATION",
        "METAL_DEVICE_WRAPPER_TYPE",
        "MTL_DEBUG_LAYER",
        qsa_v3.ENV_SMODE_QSA_ROT8,
        "MTPLX_QWEN4_MTP_ATTN_WINDOW",
        "MTPLX_QWEN4_MTP_ATTN_WINDOW_MIN_CONTEXT",
    ):
        monkeypatch.delenv(var, raising=False)
    m27.reset_decline_counters()
    qra.reset_decline_counters()
    qsa_v3.reset_route_counters()
    hc_verify_read.reset_for_tests()
    try:
        yield
    finally:
        hc_verify_read.reset_for_tests()
        m27.reset_decline_counters()
        qra.reset_decline_counters()
        qsa_v3.reset_route_counters()
        qra._NAX_SPLIT_PROVED = False
        mx.set_default_device(prev)


def _compile_metal_syntax(source: str, *, std: str) -> None:
    cmd = [
        "xcrun",
        "-sdk",
        "macosx",
        "metal",
        f"-std={std}",
        "-fsyntax-only",
        "-x",
        "metal",
        "-",
    ]
    proc = subprocess.run(cmd, input=source, text=True, capture_output=True, timeout=30, check=False)
    assert proc.returncode == 0, f"Metal {std} compile failed:\n{(proc.stderr or proc.stdout)[:3000]}"


def _wrap_kernel(header: str, sig: str, body: str, name: str = "test_k") -> str:
    return f"{header}\nkernel void {name}(\n{sig}\n) {{\n{body}\n}}\n"


# ---------------------------------------------------------------------------
# Finding 1 & 2: Persistent MoE deadlock guard & fresh sync buffer per dispatch
# ---------------------------------------------------------------------------


def test_rrev4_01_persistent_moe_residency_and_forward_progress_guard(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    assert m27.persistent_moe_enabled() is False
    assert m27.pipeline_forward_progress_verified() is False
    assert m27.query_recommended_persistent_threadgroups(None) is None
    assert m27.query_recommended_persistent_threadgroups(0) is None

    # Default OFF even when all hardware flags and residency are supplied.
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=True,
            pipeline_forward_progress=True,
            recommended_tgs=64,
        )
        is False
    )

    monkeypatch.setenv(m27.PERSISTENT_ENV, "1")
    # Descriptor selectors alone are insufficient without concrete pipeline confirmation.
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=True,
        )
        is False
    )
    assert m27.decline_counters().get("pipeline_forward_progress_unverified", 0) == 1
    assert any("moe_persistent_m27 declined" in r.message for r in caplog.records)

    # Verified forward progress still requires positive recommended_tgs.
    for bad_rec in (None, 0, -8):
        assert (
            m27.persistent_moe_available(
                2048,
                512,
                256,
                8,
                rows=4,
                macos_version="27.0.1",
                architecture="applegpu_g18s",
                has_descriptor_selectors=True,
                pipeline_forward_progress=True,
                recommended_tgs=bad_rec,
            )
            is False
        )
    assert m27.decline_counters().get("recommended_residency_missing", 0) == 3

    # Over-resident worker count is rejected cleanly.
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=True,
            pipeline_forward_progress=True,
            recommended_tgs=64,
            workers=65,
        )
        is False
    )
    assert m27.decline_counters().get("workers_exceed_residency", 0) == 1

    # Verified pipeline + workers <= recommended_tgs is admitted.
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g18s",
            has_descriptor_selectors=True,
            pipeline_forward_progress=True,
            recommended_tgs=64,
            workers=64,
        )
        is True
    )

    # Emulated mode stays off in serving unless manual_spike=True, and caps workers <= gpu_cores.
    monkeypatch.setenv(m27.PERSISTENT_EMULATED_ENV, "1")
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g17s",
            has_descriptor_selectors=True,
            cores=40,
        )
        is False
    )
    assert m27.decline_counters().get("emulated_requires_manual_spike", 0) == 1
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g17s",
            has_descriptor_selectors=True,
            cores=40,
            manual_spike=True,
            workers=40,
        )
        is True
    )
    assert (
        m27.persistent_moe_available(
            2048,
            512,
            256,
            8,
            rows=4,
            macos_version="27.0.1",
            architecture="applegpu_g17s",
            has_descriptor_selectors=True,
            cores=40,
            manual_spike=True,
            workers=41,
        )
        is False
    )
    assert m27.decline_counters().get("emulated_workers_exceed_cap", 0) == 1

    assert m27.persistent_worker_count(40, emulated=True) == 40
    assert m27.persistent_worker_count(40, recommended_tgs=24, emulated=True) == 24
    with pytest.raises(ValueError, match="positive"):
        m27.persistent_worker_count(40, recommended_tgs=0)

    # forward_tensors fails closed before building any kernel when residency/FP is missing.
    x = mx.zeros((4, 64), dtype=mx.bfloat16)
    dummy_pack = (
        mx.zeros((32, 8), dtype=mx.uint32),
        mx.zeros((32, 1), dtype=mx.bfloat16),
        mx.zeros((32, 1), dtype=mx.bfloat16),
    )
    silu = mx.zeros((65536,), dtype=mx.bfloat16)
    with pytest.raises(RuntimeError, match="refusing to launch"):
        m27.forward_tensors(x, dummy_pack, dummy_pack, dummy_pack, silu, num_experts=32, top_k=8, inter=64)
    with pytest.raises(RuntimeError, match="exceeds pipeline residency limit"):
        m27.forward_tensors(
            x,
            dummy_pack,
            dummy_pack,
            dummy_pack,
            silu,
            num_experts=32,
            top_k=8,
            inter=64,
            pipeline_forward_progress=True,
            recommended_tgs=16,
            workers=32,
        )
    monkeypatch.setattr(m27, "gpu_core_count", lambda: 40)
    with pytest.raises(RuntimeError, match="exceeds conservative cap"):
        m27.forward_tensors(
            x,
            dummy_pack,
            dummy_pack,
            dummy_pack,
            silu,
            num_experts=32,
            top_k=8,
            inter=64,
            manual_spike=True,
            workers=41,
        )


def test_rrev4_02_persistent_moe_fresh_sync_buffer_per_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(m27, "_SYNC_BUFFERS")
    layout = m27.persistent_sync_layout(rows=4, top_k=8, num_experts=256, inter=512, has_shared=False)
    b1 = m27._get_sync_buffer(layout.sync_total_u32)
    b2 = m27._get_sync_buffer(layout.sync_total_u32)
    assert b1 is not b2
    p1 = int(np.asarray(b1).__array_interface__["data"][0])
    p2 = int(np.asarray(b2).__array_interface__["data"][0])
    assert p1 != p2
    assert np.all(np.asarray(b1) == 0)
    assert np.all(np.asarray(b2) == 0)

    captured_sync: list[mx.array] = []
    captured_grids: list[tuple[int, int, int]] = []

    def _fake_kernel(*_a, **_kw):
        def _call(*, inputs, grid, threadgroup, output_shapes, output_dtypes):
            captured_sync.append(inputs[11])
            captured_grids.append(grid)
            return (
                mx.zeros(output_shapes[0], dtype=output_dtypes[0]),
                mx.zeros(output_shapes[1], dtype=output_dtypes[1]),
            )

        return _call

    monkeypatch.setattr(m27, "_persistent_moe_kernel", _fake_kernel)
    x = mx.zeros((4, 64), dtype=mx.bfloat16)
    dummy_pack = (
        mx.zeros((32, 8), dtype=mx.uint32),
        mx.zeros((32, 1), dtype=mx.bfloat16),
        mx.zeros((32, 1), dtype=mx.bfloat16),
    )
    silu = mx.zeros((65536,), dtype=mx.bfloat16)
    for _ in range(2):
        m27.forward_tensors(
            x,
            dummy_pack,
            dummy_pack,
            dummy_pack,
            silu,
            num_experts=32,
            top_k=8,
            inter=64,
            pipeline_forward_progress=True,
            recommended_tgs=24,
        )
    assert len(captured_sync) == 2
    assert captured_sync[0] is not captured_sync[1]
    sp0 = int(np.asarray(captured_sync[0]).__array_interface__["data"][0])
    sp1 = int(np.asarray(captured_sync[1]).__array_interface__["data"][0])
    assert sp0 != sp1
    assert captured_grids == [(24 * m27.PERSISTENT_THREADS, 1, 1)] * 2


# ---------------------------------------------------------------------------
# Finding 3: Class A QSA split-K proof parity & BF16 dot-product rounding
# ---------------------------------------------------------------------------


def test_rrev4_03_qsa_rows_attend_proof_matches_serving_and_bf16_rounding(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    check_src = inspect.getsource(qra.check)
    assert "use_nax_split=False" not in check_src
    assert "use_nax_split=use_nax_split" in check_src

    # Verify BF16 intermediate dot rounding math for (256, 257), scale=1/16, values=(0, 1).
    q = mx.ones((1, 8, 2, 256), dtype=mx.bfloat16)
    k_np = np.zeros((1, 2, 8, 256), dtype=np.float32)
    k_np[:, :, 0, :] = 1.0  # dot = 256
    k_np[:, :, 1, :] = 1.0
    k_np[:, :, 1, 0] = 2.0  # dot = 257 -> bfloat16(257) == 256
    v_np = np.zeros((1, 2, 8, 256), dtype=np.float32)
    v_np[:, :, 1, :] = 1.0
    bk = mx.array(k_np).astype(mx.bfloat16)
    bv = mx.array(v_np).astype(mx.bfloat16)
    idx_np = np.zeros((2, 8), dtype=np.int32)
    idx_np[:, 1] = 1
    ok_np = np.zeros((2, 8), dtype=bool)
    ok_np[:, 0] = True
    ok_np[:, 1] = True
    tidx = mx.array(idx_np)
    tok = mx.array(ok_np)
    ref = qra.stock_attention(q, bk, bv, tidx, tok, 1.0 / 16.0)
    mx.eval(ref)
    assert np.all(np.asarray(ref.astype(mx.float32)) == 0.5)

    # Confirm split-K Pass 1 source rounds MODE == 1 raw scores to T before scaling.
    assert "if constexpr (MODE == 1)" in qsv._PASS1_SOURCE
    assert "raw_score = float(static_cast<T>(raw_score));" in qsv._PASS1_SOURCE

    # Simulate _probe() when split-K returns stale unrounded 0.515625: must decline split-K
    # loudly and keep exact Class A 4-launch serving.
    monkeypatch.setattr(qra, "_library_templates", lambda *a, **k: ("// ok", None))
    monkeypatch.setattr(qsv, "available", lambda: True)
    monkeypatch.setattr(qsv, "serves_tokens", lambda *a, **k: True)
    split_calls = []

    def _bad_split(qq, kk, vv, ti, to, *, scale):
        split_calls.append(True)
        return mx.full(qq.shape, 0.515625, dtype=qq.dtype)

    monkeypatch.setattr(qsv, "qsa_nax_split_verify_tokens", _bad_split)
    monkeypatch.setattr(
        qra,
        "scores",
        lambda qq, kk, ti: mx.matmul(
            qq.reshape(1, int(kk.shape[1]), int(qq.shape[1]) // int(kk.shape[1]), int(qq.shape[2]), 1, int(qq.shape[3])),
            mx.take(kk, ti, axis=2).swapaxes(-1, -2).reshape(
                1, int(kk.shape[1]), 1, int(qq.shape[2]), int(qq.shape[3]), int(ti.shape[1])
            ),
        ).squeeze(-2),
    )
    monkeypatch.setattr(
        qra,
        "values",
        lambda probs, vv, ti, *, heads, dtype: mx.matmul(
            probs.astype(dtype)[..., None, :],
            mx.take(vv, ti, axis=2).reshape(
                1, int(vv.shape[1]), 1, int(ti.shape[0]), int(ti.shape[1]), int(vv.shape[3])
            ),
        )
        .squeeze(-2)
        .reshape(1, heads, int(ti.shape[0]), int(vv.shape[3])),
    )

    # check() exercises split-K when _NAX_SPLIT_PROVED is True (no bypass!).
    qra._NAX_SPLIT_PROVED = True
    assert qra._check_bf16_dot_rounding() is not None
    assert len(split_calls) == 1

    # Full _probe() runs canary + rejects bad split-K + approves exact 4-launch path.
    monkeypatch.setattr(qra, "check", lambda **kw: None if not qra.nax_split_proved() else "diff")
    assert qra._probe() is None
    assert qra.nax_split_proved() is False
    assert qra.decline_counters().get("nax_split_not_bit_exact", 0) == 1
    assert any("declined split-K NAX verify" in r.message for r in caplog.records)

    # When _NAX_SPLIT_PROVED is False, serving does NOT dispatch to split-K.
    calls_before = len(split_calls)
    out_exact = qra.attention(q, bk, bv, tidx, tok, 1.0 / 16.0)
    mx.eval(out_exact)
    assert len(split_calls) == calls_before
    assert np.all(np.asarray(out_exact.astype(mx.float32)) == 0.5)


# ---------------------------------------------------------------------------
# Finding 4, 5 & 6: mHC Q8 probe gate, prequant inject guard, pending rounding
# ---------------------------------------------------------------------------


def _make_qlinear(rows: int, cols: int, dtype: mx.Dtype, seed: int) -> SimpleNamespace:
    w = (mx.random.normal((rows, cols), key=mx.random.key(seed)) * 0.25).astype(dtype)
    q, s, b = mx.quantize(w, group_size=64, bits=8, mode="affine")
    mx.eval(q, s, b)
    return SimpleNamespace(weight=q, scales=s, biases=b, bias=None, bits=8, group_size=64, mode="affine")


class _FakeHCMod:
    def __init__(self, *, q_inject: bool, dtype: mx.Dtype = mx.bfloat16) -> None:
        self.hc_count = 4
        self.hidden_size = 128
        hcd = 4 * 128
        self.hc_norm = SimpleNamespace(weight=mx.ones((hcd,), dtype=dtype), group_size=128, eps=1e-6)
        self.input_mix_weight_down = _make_qlinear(64, hcd, dtype, 10)
        self.input_mix_weight_up = _make_qlinear(hcd, 64, dtype, 20)
        if q_inject:
            self.block_inject_weight = _make_qlinear(4, hcd, dtype, 30)
        else:
            iw_np = np.zeros((4, hcd), dtype=np.float32)
            iw_np[:, 0] = 1.0
            iw_np[:, 1] = 0.00099945  # would round to 0 under 8-bit group_size=64 quantization
            self.block_inject_weight = SimpleNamespace(weight=mx.array(iw_np).astype(dtype), bias=None)

    def __contains__(self, key: object) -> bool:
        return key in {"hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"}


def test_rrev4_04_hc_q8_honors_probing_and_requires_installed_proof(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _FakeHCMod(q_inject=True)
    mod._q8_verify_pack = hc_verify_read_q8.prepare_q8_verify_pack(mod, check_device=False)
    hyper = mx.zeros((1, 4, 512), dtype=mx.bfloat16)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)

    # With installed=False, eager verify 4-row MUST be rejected.
    assert hc_verify_read._STATE["installed"] is False
    assert (
        q4.GatedResidual._verify_rows_read_applies(
            mod, hyper, None, hc_verify_read.EAGER_VERIFY, 4
        )
        is False
    )
    assert (
        q4.GatedResidual._verify_rows_read_applies(
            mod, hyper, None, hc_verify_read.COMPILED, 4
        )
        is False
    )

    # Installed strictly for COMPILED width (4,): admits COMPILED 4, rejects EAGER_VERIFY 4 & COMPILED 8.
    hc_verify_read._STATE.update(
        installed=True,
        prequant_q8=True,
        rows=(4,),
        eager_rows={},
        dtype=mx.bfloat16,
        geometry=(4, 128, 64),
    )
    assert (
        q4.GatedResidual._verify_rows_read_applies(
            mod, hyper, None, hc_verify_read.COMPILED, 4
        )
        is True
    )
    assert (
        q4.GatedResidual._verify_rows_read_applies(
            mod, hyper, None, hc_verify_read.EAGER_VERIFY, 4
        )
        is False
    )
    assert (
        q4.GatedResidual._verify_rows_read_applies(
            mod, mx.zeros((1, 8, 512), dtype=mx.bfloat16), None, hc_verify_read.COMPILED, 8
        )
        is False
    )

    # During _PROBING, BOTH Q8 and Q4 MUST return False so _stock_read measures stock chain.
    hc_verify_read._PROBING[0] = True
    try:
        assert hc_verify_read.is_probing() is True
        assert (
            q4.GatedResidual._verify_rows_read_applies(
                mod, hyper, None, hc_verify_read.COMPILED, 4
            )
            is False
        )
        from mtplx.kernels import hc_verify_read_q4

        mod._q4_verify_pack = ("dummy",)
        mod._q4_verify_group_size = 64
        monkeypatch.setattr(hc_verify_read_q4, "hc_verify_q4_enabled", lambda: True)
        monkeypatch.setattr(hc_verify_read_q4, "hc_verify_q4_supported", lambda *a, **k: True)
        assert (
            q4.GatedResidual._verify_rows_read_applies(
                mod, hyper, None, hc_verify_read.COMPILED, 4
            )
            is False
        )
    finally:
        hc_verify_read._PROBING[0] = False


def test_rrev4_05_hc_q8_prequant_refuses_silent_dense_inject_requant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mixed_mod = _FakeHCMod(q_inject=False, dtype=mx.bfloat16)
    # Default lossless route: dense BF16 block_inject_weight must NOT be silently re-quantized.
    assert hc_verify_read_q8.hc_verify_q8_requant_enabled() is False
    assert hc_verify_read_q8.is_prequantized_q8_g64_module(mixed_mod) is False
    assert hc_verify_read._prequant_q8_dtypes_match(mixed_mod, mx.bfloat16) is False
    with pytest.raises(ValueError, match="refuses to silently re-quantize dense inject"):
        hc_verify_read_q8.prepare_q8_verify_pack(mixed_mod, check_device=False)

    # True checkpoint-native Q8 (down, up, AND inject all 8b/g64) succeeds losslessly.
    full_q8 = _FakeHCMod(q_inject=True, dtype=mx.bfloat16)
    assert hc_verify_read_q8.is_prequantized_q8_g64_module(full_q8) is True
    assert hc_verify_read._prequant_q8_dtypes_match(full_q8, mx.bfloat16) is True
    pack = hc_verify_read_q8.prepare_q8_verify_pack(full_q8, check_device=False)
    assert np.array_equal(np.asarray(pack[0][64:]), np.asarray(full_q8.block_inject_weight.weight))

    # Explicit opt-in MTPLX_QWEN4_HC_VERIFY_Q8=1 unlocks mixed re-quantization.
    monkeypatch.setenv(hc_verify_read_q8.ENV_OPT_IN, "1")
    assert hc_verify_read_q8.hc_verify_q8_requant_enabled() is True
    assert hc_verify_read_q8.is_prequantized_q8_g64_module(mixed_mod) is True
    pack_opt = hc_verify_read_q8.prepare_q8_verify_pack(mixed_mod, check_device=False)
    assert tuple(pack_opt[0].shape) == (68, 128)


def test_rrev4_06_hc_q8_pending_residual_matches_stored_rounding() -> None:
    # Exact counterexample: BF16 x=-1, b=129/128, inj=127/128.
    x = mx.array([-1.0], dtype=mx.bfloat16)
    b = mx.array([129.0 / 128.0], dtype=mx.bfloat16)
    inj = mx.array([127.0 / 128.0], dtype=mx.bfloat16)
    two_step = x + (b * inj)
    fma_f32 = b.astype(mx.float32) * inj.astype(mx.float32) + x.astype(mx.float32)
    mx.eval(two_step, fma_f32)
    assert float(two_step.astype(mx.float32).item()) == 0.0
    assert float(fma_f32.item()) == pytest.approx(-1.0 / 16384.0)

    # Both the GEMV/RMSNorm consumer and deferred residual writer call hc_pending_add4.
    assert "hc_pending_add4(" in hc_verify_read_q8._HEADER
    assert hc_verify_read_q8._FUSED_L1_SOURCE.count("hc_pending_add4(") == 6
    assert "fma(float4(as_type<vec<T, 4>>(b0" not in hc_verify_read_q8._FUSED_L1_SOURCE
    assert "fma(float4(as_type<vec<T, 4>>(b1" not in hc_verify_read_q8._FUSED_L1_SOURCE


# ---------------------------------------------------------------------------
# Finding 7: S-Mode prefill one-expert view check rejects strided slices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [mx.uint32, mx.float16, mx.bfloat16])
def test_rrev4_07_prefill_moe_one_expert_view_rejects_strided_slices(dtype: mx.Dtype) -> None:
    pmt._ALIAS_VERIFIED_IDS.clear()
    contig = mx.zeros((4, 8, 16), dtype=dtype)
    mx.eval(contig)
    v_ok, owner_ok = pmt.one_expert_view_if_aliased(contig, force=True, min_bytes=64)
    assert v_ok.shape == (1, 8, 16)
    assert owner_ok is contig

    # Fused gate/up bank (4, 16, 16): gate slice starts at offset 0, but expert 1 is 2x away!
    fused = mx.zeros((4, 16, 16), dtype=dtype)
    mx.eval(fused)
    gate = fused[:, :8, :]
    up = fused[:, 8:, :]
    col = fused[:, :, :8]
    every_other = fused[::2]
    transposed = contig.swapaxes(1, 2)
    bcast = mx.broadcast_to(contig[:1], (4, 8, 16))
    for bad in (gate, up, col, every_other, transposed, bcast):
        got_v, got_owner = pmt.one_expert_view_if_aliased(bad, force=True, min_bytes=64)
        assert got_v is bad and got_owner is bad

    # Inner dim == 1 gate slice (4, 1, 16) from (4, 2, 16): stride[0] is still 2 * expert_bytes!
    fused_1 = mx.zeros((4, 2, 16), dtype=dtype)
    mx.eval(fused_1)
    gate_1 = fused_1[:, :1, :]
    gv1, go1 = pmt.one_expert_view_if_aliased(gate_1, force=True, min_bytes=32)
    assert gv1 is gate_1 and go1 is gate_1

    # Weakref cache safety across GC.
    del contig, v_ok, owner_ok
    gc.collect()
    gate2 = fused[:, :8, :]
    gv2, go2 = pmt.one_expert_view_if_aliased(gate2, force=True, min_bytes=64)
    assert gv2 is gate2 and go2 is gate2


# ---------------------------------------------------------------------------
# Finding 8 & 9: QsaRot8Mirror incremental sync & build_smode_profile import
# ---------------------------------------------------------------------------


class _DotFakeMirror:
    """CPU fake mirror scoring exact sum_h relu(q . k) to test incremental sync."""

    def __init__(self, head_dim: int) -> None:
        self.head_dim = head_dim
        self.rows = np.zeros((0, head_dim), dtype=np.float32)

    @property
    def num_blocks(self) -> int:
        return int(self.rows.shape[0])

    @property
    def memory_bytes(self) -> int:
        return int(self.num_blocks * self.head_dim)

    def reset(self) -> None:
        self.rows = np.zeros((0, self.head_dim), dtype=np.float32)

    def append(self, keys: mx.array) -> None:
        arr = np.asarray(keys[0].astype(mx.float32))
        self.rows = np.concatenate([self.rows, arr], axis=0)

    def score(self, q, *, causal_max_block, apply_tie_break=True, use_int8_dot=False):
        q_np = np.asarray(q[0].astype(mx.float32))  # [S, H, D]
        dots = np.einsum("shd,nd->shn", q_np, self.rows)
        sc = np.maximum(dots, 0.0).sum(axis=1)  # [S, N]
        cmb_np = np.asarray(causal_max_block)
        for r in range(sc.shape[0]):
            for b in range(sc.shape[1]):
                if b > int(cmb_np[r]):
                    sc[r, b] = -np.inf
        return mx.array(sc.astype(np.float32))


def test_rrev4_08_qsa_rot8_mirror_incremental_sync_with_tensor_logical_len() -> None:
    d_dim = 128
    cap = 540
    pooled_np = np.zeros((1, cap, d_dim), dtype=np.float32)
    pooled_np[0, :512, 0] = 1.0
    q = mx.zeros((1, 1, 1, d_dim), dtype=mx.float32)
    q_np = np.zeros((1, 1, 1, d_dim), dtype=np.float32)
    q_np[0, 0, 0, 0] = 1.0
    q = mx.array(q_np)

    adapter = qsa_v3.QsaRot8IndexAdapter(head_dim=d_dim)
    adapter._mirror = _DotFakeMirror(d_dim)

    # First call with tensor-valued logical_blocks = 512: must NOT mirror unused capacity 512..539.
    pooled = mx.array(pooled_np)
    s1 = qsa_v3.qsa_score_rot8(
        q,
        pooled,
        pos_start=mx.array(2047, dtype=mx.int32),
        compress_ratio=4,
        logical_blocks=mx.array(512, dtype=mx.int32),
        rot8_mirror=adapter,
        use_int8_dot=False,
    )
    mx.eval(s1)
    assert adapter.committed_blocks == 512
    assert adapter.num_blocks == 512
    assert adapter.appends == 1
    assert np.isneginf(float(np.asarray(s1)[0, 512]))

    # Cache grows 512 -> 513 with new block scoring 45.27.
    pooled_np[0, 512, 0] = 45.27
    pooled2 = mx.array(pooled_np)
    s2 = qsa_v3.qsa_score_rot8(
        q,
        pooled2,
        pos_start=mx.array(2051, dtype=mx.int32),
        compress_ratio=4,
        logical_blocks=mx.array(513, dtype=mx.int32),
        rot8_mirror=adapter,
        use_int8_dot=False,
    )
    mx.eval(s2)
    assert adapter.committed_blocks == 513
    assert adapter.num_blocks == 513
    assert adapter.appends == 2
    assert float(np.asarray(s2)[0, 512]) == pytest.approx(45.27, rel=1e-5)

    # Raw mirror also updates incrementally on tensor growth and handles rewind.
    raw_mirror = _DotFakeMirror(d_dim)
    qsa_v3.qsa_score_rot8(
        q,
        pooled,
        pos_start=mx.array(2047, dtype=mx.int32),
        compress_ratio=4,
        logical_blocks=mx.array(512, dtype=mx.int32),
        rot8_mirror=raw_mirror,
        use_int8_dot=False,
    )
    assert raw_mirror.num_blocks == 512
    sr2 = qsa_v3.qsa_score_rot8(
        q,
        pooled2,
        pos_start=mx.array(2051, dtype=mx.int32),
        compress_ratio=4,
        logical_blocks=mx.array(513, dtype=mx.int32),
        rot8_mirror=raw_mirror,
        use_int8_dot=False,
    )
    mx.eval(sr2)
    assert raw_mirror.num_blocks == 513
    assert float(np.asarray(sr2)[0, 512]) == pytest.approx(45.27, rel=1e-5)
    # Rewind 513 -> 510 resets and re-syncs cleanly.
    qsa_v3.qsa_score_rot8(
        q,
        pooled2,
        pos_start=mx.array(2039, dtype=mx.int32),
        compress_ratio=4,
        logical_blocks=mx.array(510, dtype=mx.int32),
        rot8_mirror=raw_mirror,
        use_int8_dot=False,
    )
    assert raw_mirror.num_blocks == 510

    # Zero logical_blocks returns all -inf safely without crashing empty mirror.
    s0 = qsa_v3.qsa_score_rot8(
        q,
        pooled2,
        pos_start=0,
        compress_ratio=4,
        logical_blocks=mx.array(0, dtype=mx.int32),
        rot8_mirror=raw_mirror,
        use_int8_dot=False,
    )
    mx.eval(s0)
    assert np.all(np.isneginf(np.asarray(s0)))

    # Traced tensor inside compiled step refuses stale mirroring cleanly.
    with patch("mtplx.compile_state.in_compiled_step_body", return_value=True):
        with pytest.raises(RuntimeError, match="non-traced"):
            qsa_v3.qsa_score_rot8(
                q,
                pooled2,
                pos_start=mx.array(2051, dtype=mx.int32),
                compress_ratio=4,
                logical_blocks=mx.array(513, dtype=mx.int32),
                rot8_mirror=adapter,
                use_int8_dot=False,
            )


def test_rrev4_09_qsa_rot8_default_profile_builds_and_logs_loud_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    prof = qsa_v3._default_rot8_profile(model_type="qwen4_moe", indexer_n_heads=4)
    assert prof.compute_mode == ComputeMode.SMODE_STANDARD
    assert prof.qsa_index_mode == "rot_int8"

    adapter = qsa_v3.QsaRot8IndexAdapter(head_dim=128, model_type="qwen4_exp", indexer_n_heads=4)
    mirror = adapter._ensure_mirror()
    assert mirror.head_dim == 128
    assert mirror.num_blocks == 0

    # Fallback on exception must bump counters AND emit a loud warning (Law 2).
    q = mx.zeros((1, 1, 4, 128), dtype=mx.float16)
    pooled = mx.zeros((1, 16, 128), dtype=mx.float16)
    monkeypatch.setattr(qsa_v3, "qsa_v3_supported", lambda *a, **k: True)
    monkeypatch.setattr(qsa_v3, "smode_qsa_rot8_supported", lambda *a, **k: True)
    monkeypatch.setattr(
        qsa_v3,
        "qsa_score_rot8",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom_rot8")),
    )
    monkeypatch.setattr(
        qsa_v3,
        "_score_decode_vec_kernel",
        lambda: (lambda **kw: (mx.zeros((1, 16), dtype=mx.float32),)),
    )
    out = qsa_v3.qsa_score_v3(q, pooled, pos_start=63, compress_ratio=4, use_rot8=True)
    mx.eval(out)
    rc = qsa_v3.route_counters()
    assert rc["score_rot8_fallback"] == 1
    assert rc["capability_declined"] == 1
    assert any("boom_rot8" in r.message for r in caplog.records)


# ---------------------------------------------------------------------------
# Finding 10: Single-pass QSA verify token list preserves partial causal tail
# ---------------------------------------------------------------------------


def test_rrev4_10_qsa_verify_select_single_pass_preserves_partial_causal_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = qvs._SINGLE_PASS_SELECT_SOURCE
    assert "tok < int(nb) * RATIO" not in src
    assert "metal::min(int64_t(qpos) + 1, int64_t(logical_kv_len))" in src
    assert "const int tail_blk = metal::min(vis_i, int(kv_blocks));" in src

    # Exact formula oracle on partial tail cases (ratio=4).
    def _tail_slots(qpos: int, logical_kv_len: int, ratio: int = 4) -> list[tuple[int, bool]]:
        vis_i = (qpos + 1) // ratio if qpos >= 0 else 0
        kv_blocks = logical_kv_len // ratio
        tail_blk = min(vis_i, kv_blocks)
        tail_end = min(qpos + 1, logical_kv_len)
        out = []
        for wi in range(ratio):
            tok = tail_blk * ratio + wi
            ok = (tok >= 0) and (tok < tail_end)
            out.append((tok if ok else 0, ok))
        return out

    # 512 complete blocks (0..2047) and query position 2050 -> tokens 2048, 2049, 2050 MUST be visible!
    assert _tail_slots(2050, 2051) == [(2048, True), (2049, True), (2050, True), (0, False)]
    # Clamped by logical_kv_len = 2050 -> 2048, 2049 visible; 2050 masked.
    assert _tail_slots(2050, 2050) == [(2048, True), (2049, True), (0, False), (0, False)]
    # Exact block boundary qpos = 2047 -> no partial tail.
    assert _tail_slots(2047, 2048) == [(0, False)] * 4
    # Query beyond logical_kv_len still preserves the real partial tail block 512.
    assert _tail_slots(2054, 2051) == [(2048, True), (2049, True), (2050, True), (0, False)]

    # Verify Python wrapper packs 2-element meta = [active_nb, logical_kv_len].
    metas: list[list[int]] = []
    monkeypatch.setattr(qvs, "single_pass_supported", lambda *a, **k: True)
    monkeypatch.setattr(
        qvs,
        "_single_pass_select_kernel",
        lambda *a, **k: (
            lambda *, inputs, output_shapes, output_dtypes, **_kw: (
                metas.append(np.asarray(inputs[4]).tolist())
                or tuple(mx.zeros(sh, dtype=dt) for sh, dt in zip(output_shapes, output_dtypes))
            )
        ),
    )
    q = mx.zeros((1, 2, 4, 128), dtype=mx.bfloat16)
    pooled = mx.zeros((1, 512, 128), dtype=mx.bfloat16)
    div = mx.array([1.0], dtype=mx.float32)
    qvs.single_pass_select_rows(q, pooled, 2050, div, ratio=4, topk=512, mode="token_lists")
    qvs.single_pass_select_rows(
        q, pooled, 2050, div, ratio=4, topk=512, logical_kv_len=2051, mode="token_lists"
    )
    qvs.single_pass_select_rows(
        q,
        pooled,
        2050,
        div,
        ratio=4,
        topk=512,
        logical_kv_len=mx.array(2050, dtype=mx.int32),
        mode="token_lists",
    )
    assert metas == [[512, 0xFFFFFFFF], [512, 2051], [512, 2050]]


# ---------------------------------------------------------------------------
# Finding 11: Sampled DFlash2 depth controller avoids biased +1 equality labels
# ---------------------------------------------------------------------------


def test_rrev4_11_dflash2_depth_controller_sampled_uniform20_no_inversion() -> None:
    rt = SimpleNamespace()
    shared_sampled = get_shared_depth_stats(rt, mode_tag="smode", block_size=8, greedy=False)
    shared_greedy = get_shared_depth_stats(rt, mode_tag="smode", block_size=8, greedy=True)
    assert shared_sampled.greedy is False
    assert shared_greedy.greedy is True

    # Identical Uniform(20) target & drafter: speculative accept = 100%, independent match = 5%.
    shared_sampled.costs.record(0, 4, 10.0, after_reject=False, now_ms=1.0)
    shared_sampled.costs.record(0, 8, 15.0, after_reject=False, now_ms=2.0)
    ctrl = CausalDepthController(shared_sampled, block_size=8, candidates=(4, 8))
    assert ctrl.propose_width_for(4) == 4  # never wastes extra unverified draft row when sampled

    rng = np.random.default_rng(7)
    t_ms = 10.0
    for _ in range(100):
        extra = int(rng.integers(0, 20))
        emitted = int(rng.integers(0, 20))
        res = ctrl.observe(
            verify_width=4,
            accepted=3,
            round_ms=10.0,
            context_tokens=512,
            extra_draft_token=extra,
            emitted_token=emitted,
            temperature=1.0,
            record_cost=True,
            now_ms=t_ms,
        )
        assert res is None
        t_ms += 10.0
    assert ctrl.extra_row_labels == 0
    assert shared_sampled.accept.count(True, 3) == 0
    # Must prefer M=8 (not inverted to M=4 by bogus 5% collision rate!).
    scores = ctrl.scores(context_tokens=512)
    assert scores[8] > scores[4]
    w_pick, _ = ctrl.choose_width(context_tokens=512, remaining_tokens=200, now_ms=t_ms)
    assert w_pick == 8

    # Importance-ratio label min(1, p(x)/q(x)) = 1.0 IS accepted for sampled decoding.
    for _ in range(25):
        res_r = ctrl.observe(
            verify_width=4,
            accepted=3,
            round_ms=10.0,
            context_tokens=512,
            extra_accept_prob=1.0,
            temperature=1.0,
            record_cost=False,
            now_ms=t_ms,
        )
        assert res_r is None
    assert ctrl.extra_row_labels == 25
    assert shared_sampled.accept.prob(True, 3) > 0.90

    # Greedy (temperature == 0.0) retains free +1 token-equality labeling.
    ctrl_g = CausalDepthController(shared_greedy, block_size=8, candidates=(4, 8))
    assert ctrl_g.propose_width_for(4) == 5
    assert (
        ctrl_g.observe(
            verify_width=4,
            accepted=3,
            round_ms=10.0,
            context_tokens=512,
            extra_draft_token=11,
            emitted_token=11,
            temperature=0.0,
            now_ms=t_ms,
        )
        is True
    )
    assert (
        ctrl_g.observe(
            verify_width=4,
            accepted=3,
            round_ms=10.0,
            context_tokens=512,
            extra_draft_token=11,
            emitted_token=12,
            temperature=0.0,
            now_ms=t_ms + 10.0,
        )
        is False
    )
    assert ctrl_g.extra_row_labels == 2
    assert ctrl_g.extra_row_hits == 1

    # SharedDepthStats defaults fail-closed (greedy=False).
    assert SharedDepthStats().greedy is False


# ---------------------------------------------------------------------------
# Finding 12: Fixed-cache & compiled MTP apply 8,192-token window past 131,072
# ---------------------------------------------------------------------------


class _FakeFixedKV:
    def __init__(self, keys: mx.array, values: mx.array, offset: mx.array) -> None:
        self.keys = keys
        self.values = values
        self.offset = offset
        self.step = 4

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        s = int(k.shape[2])
        pos = self.offset.reshape(()).astype(mx.int32)
        idx = pos + mx.arange(s, dtype=mx.int32)
        self.keys = self.keys.at[:, :, idx, :].add(k - self.keys[:, :, idx, :])
        self.values = self.values.at[:, :, idx, :].add(v - self.values[:, :, idx, :])
        self.offset = pos + mx.array(s, dtype=mx.int32)
        return self.keys, self.values


class _FakeFixedQSACache:
    fixed_capacity = True
    fixed_rows_gather = False

    def __init__(self, cap: int, n_kv: int, hd: int, idx_hd: int, ratio: int, offset: int) -> None:
        self.ratio = ratio
        self.indexer_budget = 8
        self._last_write_rows = 0
        self.kv = _FakeFixedKV(
            mx.zeros((1, n_kv, cap, hd), dtype=mx.float32),
            mx.zeros((1, n_kv, cap, hd), dtype=mx.float32),
            mx.array(offset, dtype=mx.int32),
        )
        self.raw_keys = mx.zeros((1, cap, idx_hd), dtype=mx.float32)
        self.pooled = mx.zeros((1, cap // ratio, idx_hd), dtype=mx.float32)
        self.pooled_len = offset // ratio
        self.raw_writes = 0

    @property
    def offset(self) -> mx.array:
        return self.kv.offset

    @property
    def rope_offset(self) -> mx.array:
        return self.kv.offset

    def attention_capacity(self, _rows: int) -> int:
        return int(self.raw_keys.shape[1])

    def attention_kv(self, keys: mx.array, values: mx.array, _rows: int):
        return keys, values

    def selector_pooled(self, pooled: mx.array, _rows: int) -> mx.array:
        return pooled

    def write_raw(self, k: mx.array) -> None:
        s = int(k.shape[1])
        pos = self.offset.reshape(()).astype(mx.int32)
        idx = pos + mx.arange(s, dtype=mx.int32)
        self.raw_keys = self.raw_keys.at[:, idx, :].add(k - self.raw_keys[:, idx, :])
        self.raw_writes += 1

    def pooled_f32_view(self, nb: int) -> mx.array:
        return self.pooled[:, :nb, :].astype(mx.float32).swapaxes(-1, -2)[:, None, :, :]


def test_rrev4_12_mtp_attention_window_fixed_and_compiled_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = q4.TextArgs(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=8,
        indexer_compress_ratio=4,
        partial_rotary_factor=0.25,
        rms_norm_eps=1e-6,
    )
    attn = q4.Attention(args)
    attn.eval()
    mx.eval(attn.parameters())

    cap = 32
    base_k = mx.random.normal((1, 2, cap, 32), key=mx.random.key(41)) * 0.2
    base_v = mx.random.normal((1, 2, cap, 32), key=mx.random.key(42)) * 0.2
    base_raw = mx.random.normal((1, cap, 32), key=mx.random.key(43)) * 0.2
    base_pool = mx.random.normal((1, cap // 4, 32), key=mx.random.key(44)) * 0.2
    x1 = mx.random.normal((1, 1, 64), key=mx.random.key(45)) * 0.2
    x4 = mx.random.normal((1, 4, 64), key=mx.random.key(46)) * 0.2
    mx.eval(base_k, base_v, base_raw, base_pool, x1, x4)

    def _make_fixed(off: int, *, poison_old_end: int = 0, poison_future_start: int | None = None):
        c = _FakeFixedQSACache(cap, 2, 32, 32, 4, off)
        k_np = np.array(base_k)
        v_np = np.array(base_v)
        if poison_old_end > 0:
            k_np[:, :, :poison_old_end, :] = 50.0
            v_np[:, :, :poison_old_end, :] = -50.0
        if poison_future_start is not None:
            k_np[:, :, poison_future_start:, :] = 75.0
            v_np[:, :, poison_future_start:, :] = -75.0
        c.kv.keys = mx.array(k_np)
        c.kv.values = mx.array(v_np)
        c.raw_keys = mx.array(np.array(base_raw))
        c.pooled = mx.array(np.array(base_pool))
        return c

    # 1) Eager fixed cache above min_context (offset=24 -> T=25 > 16, window=8 -> [17:25]).
    #    Verify _select_eager is skipped while raw_keys still updates!
    select_calls = 0
    orig_select = attn.indexer._select_eager

    def _counting_select(*a, **kw):
        nonlocal select_calls
        select_calls += 1
        return orig_select(*a, **kw)

    monkeypatch.setattr(attn.indexer, "_select_eager", _counting_select)
    c_clean = _make_fixed(24)
    c_pois = _make_fixed(24, poison_old_end=17, poison_future_start=25)
    with q4.mtp_attention_window_scope(min_context=16, window_tokens=8):
        out_clean = attn(x1, c_clean)
        out_pois = attn(x1, c_pois)
    mx.eval(out_clean, out_pois)
    assert select_calls == 0
    assert c_clean.raw_writes == 1 and c_pois.raw_writes == 1
    assert bool(mx.array_equal(out_clean, out_pois).item())

    # 2) Below min_context (offset=10 -> T=11 <= 16): NOT windowed.
    c_lo_clean = _make_fixed(10)
    c_lo_pois = _make_fixed(10, poison_old_end=3)
    with q4.mtp_attention_window_scope(min_context=16, window_tokens=8):
        o_lo_c = attn(x1, c_lo_clean)
        o_lo_p = attn(x1, c_lo_pois)
    mx.eval(o_lo_c, o_lo_p)
    assert select_calls == 2
    assert not bool(mx.array_equal(o_lo_c, o_lo_p).item())

    # 3) Trunk (outside mtp_attention_window_scope) at offset=24: NOT windowed!
    c_tr_clean = _make_fixed(24)
    c_tr_pois = _make_fixed(24, poison_old_end=17)
    o_tr_c = attn(x1, c_tr_clean)
    o_tr_p = attn(x1, c_tr_pois)
    mx.eval(o_tr_c, o_tr_p)
    assert not bool(mx.array_equal(o_tr_c, o_tr_p).item())

    # 4) Traced/compiled fixed cache inside in_compiled_step_body() (S=1 and S=4, plus early T<win).
    select_before = select_calls
    with patch.object(q4, "in_compiled_step_body", return_value=True):
        with q4.mtp_attention_window_scope(min_context=16, window_tokens=8):
            ct1 = _make_fixed(24)
            ct1_p = _make_fixed(24, poison_old_end=17, poison_future_start=25)
            ot1 = attn(x1, ct1)
            ot1_p = attn(x1, ct1_p)
            ct4 = _make_fixed(24)
            ct4_p = _make_fixed(24, poison_old_end=20, poison_future_start=28)
            ot4 = attn(x4, ct4)
            ot4_p = attn(x4, ct4_p)
            # Early offset=2 (T=3 < win=8): future slots [3:] MUST stay masked out!
            cte = _make_fixed(2)
            cte_p = _make_fixed(2, poison_future_start=3)
            ote = attn(x1, cte)
            ote_p = attn(x1, cte_p)
    mx.eval(ot1, ot1_p, ot4, ot4_p, ote, ote_p)
    assert select_calls == select_before
    assert bool(mx.array_equal(ot1, ot1_p).item())
    assert bool(mx.array_equal(ot4, ot4_p).item())
    assert bool(mx.array_equal(ote, ote_p).item())
    # Traced window output agrees closely with eager window output.
    np.testing.assert_allclose(np.asarray(ot1), np.asarray(out_clean), rtol=1e-5, atol=1e-6)

    # 5) Compiled non-fixed indexer selects "update_only" and returns ("mtp_window", start).
    with q4.mtp_attention_window_scope():
        assert attn.indexer._compiled_mode(decode=True, rows=1, total=131_073, last_nb=32_768) == "update_only"
        assert attn.indexer._compiled_mode(decode=True, rows=1, total=131_072, last_nb=32_768) != "update_only"

    compiled_modes_seen: list[str] = []
    monkeypatch.setattr(attn.indexer, "_compiled_route_supported", lambda *a, **k: True)
    monkeypatch.setattr(
        attn.indexer,
        "_call_rows_compiled",
        lambda *a, mode, **k: (compiled_modes_seen.append(mode) or None),
    )
    non_fixed_cache = q4.QSACache(4)
    non_fixed_cache.kv.offset = 131_072
    with q4.mtp_attention_window_scope():
        sel = attn.indexer._call_rows(x1, 131_072, non_fixed_cache, None, decode=True)
    assert compiled_modes_seen == ["update_only"]
    assert sel == ("mtp_window", 131_073 - 8_192)


# ---------------------------------------------------------------------------
# Offline Metal compile checks & Law 4 / em-dash hygiene
# ---------------------------------------------------------------------------


def test_rrev4_metal_offline_compile_and_hygiene() -> None:
    # 1. qsa_nax_split_verify pass 1 (metal4.0, MODE=0/1/2, BF16 & FP16).
    for t_name, gqa, mode, nsplit in (
        ("bfloat", 8, 1, 32),
        ("half", 12, 1, 16),
        ("half", 12, 0, 16),
        ("bfloat", 12, 2, 32),
    ):
        hdr = (
            qsv._PASS1_HEADER
            + f"using T = {t_name};\n"
            + f"constant constexpr int GQA = {gqa};\n"
            + f"constant constexpr int MODE = {mode};\n"
            + f"constant constexpr int NSPLIT = {nsplit};\n"
            + "constant constexpr uint SCALE_LOG2_BITS = 0x3db8aa3bu;\n"
        )
        sig = (
            f"const device {t_name}* q [[buffer(0)]],\n"
            f"const device {t_name}* k [[buffer(1)]],\n"
            f"const device {t_name}* v [[buffer(2)]],\n"
            "const device int* idx_buf [[buffer(3)]],\n"
            "const device bool* idx_valid [[buffer(4)]],\n"
            "const device int* params [[buffer(5)]],\n"
            "device float* pacc [[buffer(6)]],\n"
            "device float* pml [[buffer(7)]],\n"
            "const constant int* q_shape [[buffer(8)]],\n"
            "const constant int64_t* q_strides [[buffer(9)]],\n"
            "const constant int* k_shape [[buffer(10)]],\n"
            "const constant int64_t* k_strides [[buffer(11)]],\n"
            "const constant int64_t* v_strides [[buffer(12)]],\n"
            "const constant int* idx_buf_shape [[buffer(13)]],\n"
            "const constant int64_t* idx_buf_strides [[buffer(14)]],\n"
            "const constant int64_t* idx_valid_strides [[buffer(15)]],\n"
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
        )
        _compile_metal_syntax(_wrap_kernel(hdr, sig, qsv._PASS1_SOURCE), std="metal4.0")

    # 2. hc_verify_read_q8 fused L1 pending (metal3.1, BF16 & FP16).
    for t_name in ("bfloat", "half"):
        hdr = (
            hc_verify_read_q8._HEADER
            + f"using T = {t_name};\n"
            + "constant constexpr int HC = 4;\nconstant constexpr int D = 2048;\n"
            + "constant constexpr int K = 8192;\nconstant constexpr int NG = 128;\n"
            + "constant constexpr int LOWRANK = 256;\nconstant constexpr int N_TOTAL = 260;\n"
            + "constant constexpr int ROWS = 4;\nconstant constexpr float INV_HC = 0.25f;\n"
            + "constant constexpr float NORM_EPS = 1e-6f;\n"
            + "#define NR 2\n#define HC_PENDING 1\n#define HC_HAS_INJECT 1\n"
        )
        sig = (
            f"const device {t_name}* x [[buffer(0)]],\n"
            f"const device {t_name}* gamma [[buffer(1)]],\n"
            "const device uint32_t* w1_q [[buffer(2)]],\n"
            f"const device {t_name}* w1_s [[buffer(3)]],\n"
            f"const device {t_name}* w1_b [[buffer(4)]],\n"
            f"const device {t_name}* block_out [[buffer(5)]],\n"
            f"const device {t_name}* inject_in [[buffer(6)]],\n"
            f"device {t_name}* small_out [[buffer(7)]],\n"
            f"device {t_name}* inject_out [[buffer(8)]],\n"
            "device float* inv_rms_out [[buffer(9)]],\n"
            f"device {t_name}* written [[buffer(10)]],\n"
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
        )
        _compile_metal_syntax(_wrap_kernel(hdr, sig, hc_verify_read_q8._FUSED_L1_SOURCE), std="metal3.1")

    # 3. qsa_verify_select single-pass (metal3.1, OUT_MODE=0/1/2).
    for m_idx, m_out in (
        (0, "device int* block_ids [[buffer(5)]],\ndevice bool* block_valid [[buffer(6)]],\n"),
        (1, "device int* token_idx [[buffer(5)]],\ndevice bool* token_ok [[buffer(6)]],\n"),
        (2, "device bool* dense_mask [[buffer(5)]],\n"),
    ):
        hdr = (
            qvs._RADIX_COMMON_HEADER
            + qvs._header(4, 4, 512, 0, False)
            + "using QT = bfloat;\nusing KT = bfloat;\n"
            + "#define D_DIM 128u\n#define TG_SIZE 512u\n#define NUM_SG 16u\n#define PER 32u\n"
            + f"#define STAGE_IQ 1\n#define OUT_MODE {m_idx}\n#define APPLY_TIE 1\n#define PREFER_LOWER_TIE false\n"
        )
        sig = (
            "const device bfloat* q [[buffer(0)]],\n"
            "const device bfloat* pooled [[buffer(1)]],\n"
            "const device int* pos [[buffer(2)]],\n"
            "const device float* divisor [[buffer(3)]],\n"
            "const device uint* meta [[buffer(4)]],\n"
            + m_out
            + "const constant int* pooled_shape [[buffer(7)]],\n"
            "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],\n"
            "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],\n"
            "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],\n"
            "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
        )
        _compile_metal_syntax(_wrap_kernel(hdr, sig, qvs._SINGLE_PASS_SELECT_SOURCE), std="metal3.1")

    # 4. moe_persistent_m27 standalone (metal4.0, BF16 & FP16).
    for dt in (mx.bfloat16, mx.float16):
        tu = m27.persistent_moe_standalone_metal(
            rows=4,
            hidden=2048,
            inter=512,
            num_experts=256,
            top_k=8,
            workers=40,
            dtype=dt,
        )
        _compile_metal_syntax(tu, std="metal4.0")

    # 5. Clean-room check: zero competitor names in all edited files + this test file.
    patterns = [
        re.compile(r"\b" + re.escape("".join(parts)) + r"\b", re.IGNORECASE)
        for parts in _DISALLOWED_NAME_PARTS
    ]
    hits: list[str] = []
    for rel in _EDITED_SOURCE_FILES:
        text = (ROOT / rel).read_text(encoding="utf-8")
        for idx, line in enumerate(text.splitlines(), 1):
            for rx in patterns:
                if rx.search(line):
                    hits.append(f"{rel}:{idx}")
    assert not hits, f"Disallowed competitor name(s): {hits}"
    # Zero em dashes (U+2014) in new test file.
    assert "\u2014" not in (ROOT / "tests/test_rrev_metal_kernels.py").read_text(encoding="utf-8")
